// Tensor-core decode attention on a Q8_0 or Q4_0 K/V cache, heads of 128 or 256 (sm_80 .. sm_89). See fattn-q8-tc.cuh.
//
// A block takes a run of cells of one KV head in tiles of 16 KB of F16 (32 cells of 256 or 64 of 128) and serves every query row of that head (query
// heads x tokens), so each cell leaves the memory once per launch. Four warps stand for groups of 16 rows; with fewer than four groups the warps of a
// group share its work: the cells of the tile for S = Q K^T, the columns for O += P V, with the weights P handed over in shared memory. That halves or
// quarters the sums a thread has to hold, and no partial result has to be merged inside the block.
// On the ring of a sliding window (ggml_cuda_fattn_window) a block looks at the masks first and the blocks share the tiles that hold a visible cell.
// Staging and products overlap: V of a tile arrives while S is computed, K of the next tile while O is.

#include "fattn-q8-tc.cuh"
#include "ggml-defaults.h"
#include "ggml-fa-mask.h"
#include "ggml-inkrel.h"

#include <algorithm>
#include <atomic>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace {

struct fq8_params {
    const char * Q; int64_t nbq1, nbq2, nbq3;
    const char * K; int64_t nbk1, nbk2, nbk3;
    const char * V; int64_t nbv1, nbv2, nbv3;
    const char * M; int64_t nbm1, nbm2, nbm3;
    int ne32, ne33;
    int mask_al4;
    int window; // share out the tiles with a visible cell only
    int n_kv, T, g, H, Hkv, n_cta, R_pad;
    float scale;
    float logit_softcap;
    float  * Op; // [S][Hkv][n_cta][R_pad][D]
    float2 * Mp; // [S][Hkv][n_cta][R_pad]: maximum, sum
};

static __device__ __forceinline__ void fq8_mma(float (&c)[4], const uint32_t a0, const uint32_t a1,
        const uint32_t a2, const uint32_t a3, const uint32_t b0, const uint32_t b1) {
#ifdef AMPERE_MMA_AVAILABLE
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    GGML_UNUSED_VARS(c, a0, a1, a2, a3, b0, b1);
    NO_DEVICE_CODE;
#endif
}

static __device__ __forceinline__ void fq8_ldm_x4(uint32_t & r0, uint32_t & r1, uint32_t & r2, uint32_t & r3,
        const uint32_t saddr) {
#ifdef AMPERE_MMA_AVAILABLE
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(saddr));
#else
    GGML_UNUSED_VARS(r0, r1, r2, r3, saddr);
    NO_DEVICE_CODE;
#endif
}

static __device__ __forceinline__ void fq8_ldm_x4_trans(uint32_t & r0, uint32_t & r1, uint32_t & r2, uint32_t & r3,
        const uint32_t saddr) {
#ifdef AMPERE_MMA_AVAILABLE
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(saddr));
#else
    GGML_UNUSED_VARS(r0, r1, r2, r3, saddr);
    NO_DEVICE_CODE;
#endif
}

static __device__ __forceinline__ void fq8_cp_commit() {
#ifdef CP_ASYNC_AVAILABLE
    asm volatile("cp.async.commit_group;" ::: "memory");
#endif
}

static __device__ __forceinline__ void fq8_cp_wait0() {
#ifdef CP_ASYNC_AVAILABLE
    asm volatile("cp.async.wait_group 0;" ::: "memory");
#endif
}

static __device__ __forceinline__ uint32_t fq8_h2u(const float x, const float y) {
    const half2 h = __floats2half2_rn(x, y);
    return *reinterpret_cast<const uint32_t *>(&h);
}

static __device__ __forceinline__ void fq8_i8x4_h2(const uint32_t q, half2 & h0, half2 & h1) {
    const uint32_t u  = q ^ 0x80808080u;
    const uint32_t r0 = __byte_perm(u, 0x00000064u, 0x4140);
    const uint32_t r1 = __byte_perm(u, 0x00000064u, 0x4342);
    constexpr uint32_t BIAS = 0x64806480u; // 1024 + 128 = 1152.0 in FP16
    h0 = __hsub2(*reinterpret_cast<const half2 *>(&r0), *reinterpret_cast<const half2 *>(&BIAS));
    h1 = __hsub2(*reinterpret_cast<const half2 *>(&r1), *reinterpret_cast<const half2 *>(&BIAS));
}

constexpr int FQ8_WARPS   = 4;
constexpr int FQ8_MAX_CTA = 128; // per KV head
constexpr int FQ8_VIS     = 16;  // words of the list of visible tiles, a bit per tile

template <int D, int NG, bool Q4>
struct fq8_layout {
    static constexpr int NP    = FQ8_WARPS/NG;    // warps of a group of query rows
    static constexpr int KT    = 8192/D;           // cells of a tile
    static constexpr int NB    = KT/8/NP;          // products of 8 cells per warp
    static constexpr int NO    = D/8/NP;           // products of 8 columns per warp
    static constexpr int BLK   = Q4 ? 18 : 34;     // bytes of 32 values
    static constexpr int ROW   = BLK*(D/32);       // bytes of a head of one cell
    static constexpr int CP    = ROW % 16 ? 8 : 16;
    static constexpr int ROW_F = 2*D;
    static constexpr int RAW   = KT*ROW_F;         // offsets in shared memory: tile as F16, tile as it is, weights, a value per row and warp
    static constexpr int P     = RAW + KT*ROW;
    static constexpr int MX    = P + NG*16*KT*2;
    static constexpr int VIS   = MX + FQ8_WARPS*16*4;
    static constexpr int SMEM  = VIS + FQ8_VIS*4;
    static constexpr int PER_SM = NG == 4 ? 2 : 3; // blocks per SM: 64K registers
};

template <int CP>
static __device__ __forceinline__ void fq8_cp(const uint32_t saddr, const void * gaddr) {
#ifdef CP_ASYNC_AVAILABLE
    if constexpr (CP == 16) {
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(saddr), "l"(gaddr) : "memory");
    } else {
        asm volatile("cp.async.ca.shared.global [%0], [%1], 8;"  :: "r"(saddr), "l"(gaddr) : "memory");
    }
#else
    GGML_UNUSED_VARS(saddr, gaddr);
    NO_DEVICE_CODE;
#endif
}

template <typename L>
static __device__ __forceinline__ void fq8_stage(const uint32_t raw_s, const char * __restrict__ src, const int64_t nb1, const int k0, const int n_kv, const int tid) {
    constexpr int N = L::ROW/L::CP;
#pragma unroll
    for (int i = 0; i < (L::KT*N + FQ8_WARPS*32 - 1)/(FQ8_WARPS*32); ++i) {
        const int idx = i*FQ8_WARPS*32 + tid;
        if (idx < L::KT*N) {
            const int row = idx/N;
            const int key = min(k0 + row, n_kv - 1);
            fq8_cp<L::CP>(raw_s + (uint32_t) idx*L::CP, src + (int64_t) key*nb1 + (idx - row*N)*L::CP);
        }
    }
    fq8_cp_commit();
}

static __device__ __forceinline__ void fq8_i8(const uint32_t q, const half2 d, half2 * out) {
    half2 a, b;
    fq8_i8x4_h2(q, a, b);
    out[0] = __hmul2(d, a);
    out[1] = __hmul2(d, b);
}

// the tile in shared memory from blocks to F16. Eight values lie at (j ^ (row & 7)): the eight rows an ldmatrix takes are in different banks
template <int D, bool Q4, typename L>
static __device__ __forceinline__ void fq8_unpack(char * __restrict__ kv, const char * __restrict__ raw, const int tid) {
#pragma unroll
    for (int i = 0; i < L::KT*(D/32)/(FQ8_WARPS*32); ++i) {
        const int    n   = i*FQ8_WARPS*32 + tid;
        const int    row = n/(D/32);
        const int    blk = n%(D/32);
        const char * b   = raw + row*L::ROW + blk*L::BLK;
        const half2  d   = __half2half2(*(const half *) b);
        char *       dst = kv + row*L::ROW_F;
        if constexpr (!Q4) {
            // the values start two bytes behind the scale: words of the row for odd blocks, half a word off for even ones
            const bool       odd = blk & 1;
            const uint32_t * w   = (const uint32_t *) (b + (odd ? 2 : 0));
            uint32_t prev = w[0];
#pragma unroll
            for (int g = 0; g < 4; ++g) {
                half2 out[4];
                uint32_t q0, q1;
                if (odd) {
                    q0 = g == 0 ? prev : w[2*g];
                    q1 = w[2*g + 1];
                } else {
                    const uint32_t x = w[2*g + 1];
                    const uint32_t y = w[2*g + 2];
                    q0 = __funnelshift_r(prev, x, 16);
                    q1 = __funnelshift_r(x, y, 16);
                    prev = y;
                }
                fq8_i8(q0, d, out);
                fq8_i8(q1, d, out + 2);
                *(uint4 *) (dst + ((4*blk + g) ^ (row & 7))*16) = *(const uint4 *) out;
            }
        } else {
            const uint8_t * q = (const uint8_t *) (b + 2);
#pragma unroll
            for (int g = 0; g < 2; ++g) {
                half2 lo[4], hi[4];
#pragma unroll
                for (int s = 0; s < 4; ++s) {
                    const uint32_t x = q[8*g + 2*s];
                    const uint32_t y = q[8*g + 2*s + 1];
                    lo[s] = __hmul2(d, __floats2half2_rn((float) ((int) (x & 15) - 8), (float) ((int) (y & 15) - 8)));
                    hi[s] = __hmul2(d, __floats2half2_rn((float) ((int) (x >> 4) - 8), (float) ((int) (y >> 4) - 8)));
                }
                *(uint4 *) (dst + ((4*blk + g)     ^ (row & 7))*16) = *(const uint4 *) lo;
                *(uint4 *) (dst + ((4*blk + 2 + g) ^ (row & 7))*16) = *(const uint4 *) hi;
            }
        }
    }
}

// The tiles of a KV head a block works on, in order
struct fq8_tiles {
    const uint32_t * vis; // null: every tile
    uint32_t bits;
    int      next, word;

    __device__ __forceinline__ int take() {
        if (!vis) {
            return next++;
        }
        while (bits == 0) {
            bits = vis[++word];
        }
        const int t = 32*word + __ffs(bits) - 1;
        bits &= bits - 1;
        return t;
    }
};

// Finds the tiles with a cell that one of the T query tokens sees (rows of the mask nb1 apart, aligned to 16 bytes, n_kv a multiple of KT) and leaves a
// bit per tile in vis. Returns their number
template <int KT>
static __device__ __forceinline__ int fq8_visible(uint32_t * __restrict__ vis, const char * __restrict__ m, const int64_t nb1, const int T, const int NT, const int tid) {
    for (int w = tid >> 5; 32*w < NT; w += FQ8_WARPS) {
        const int t = 32*w + (tid & 31);
        uint32_t  x = 0;
        if (t < NT) {
            for (int j = 0; j < T; ++j) {
                const uint4 * c = (const uint4 *) (m + j*nb1) + t*(KT/8);
                uint4 v[KT/8];
#pragma unroll
                for (int i = 0; i < KT/8; ++i) {
                    v[i] = c[i];
                }
#pragma unroll
                for (int i = 0; i < KT/8; ++i) { // -infinity is 0xfc00
                    x |= (v[i].x ^ 0xfc00fc00u) | (v[i].y ^ 0xfc00fc00u) | (v[i].z ^ 0xfc00fc00u) | (v[i].w ^ 0xfc00fc00u);
                }
            }
        }
        const uint32_t b = __ballot_sync(0xffffffffu, x != 0);
        if ((tid & 31) == 0) {
            vis[w] = b;
        }
    }
    __syncthreads();
    int n = 0;
    for (int w = 0; 32*w < NT; ++w) {
        n += __popc(vis[w]);
    }
    return n;
}

template <int D, int NG, bool Q4>
static __global__ void __launch_bounds__(FQ8_WARPS*32, (fq8_layout<D, NG, Q4>::PER_SM))
k_fattn_q8_tc_decode(const fq8_params p) {
#if defined(AMPERE_MMA_AVAILABLE) && defined(CP_ASYNC_AVAILABLE)
    using L = fq8_layout<D, NG, Q4>;
    extern __shared__ __align__(16) char smem[];
    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int qg   = warp%NG; // query rows 16*qg ..
    const int part = warp/NG; // share of the group's work
    const int c    = lane & 3;
    const int ln   = lane >> 2;
    const int m    = lane >> 3;
    const int m8   = lane & 7;
    const int kvh  = blockIdx.y;
    const int seq  = blockIdx.z;
    const int R    = p.g*p.T;
    const int row[2] = { 16*qg + ln, 16*qg + ln + 8 };

    // query fragments, dims 16s + 2c and 16s + 2c + 8 of both rows. Rows that do not exist are zero
    uint32_t     qa[D/16][4];
    const half * mrow[2];
    const char * Mseq = p.M + (int64_t) (seq%p.ne33)*p.nbm3;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const bool live = row[i] < R;
        const int  r    = live ? row[i] : R - 1;
        const int  tok  = r/p.g;
        const int  h    = kvh*p.g + r%p.g;
        const float * q = (const float *) (p.Q + seq*p.nbq3 + (int64_t) tok*p.nbq1 + (int64_t) h*p.nbq2);
        mrow[i] = (const half *) (Mseq + (int64_t) (h%p.ne32)*p.nbm2 + (int64_t) tok*p.nbm1);
#pragma unroll
        for (int s = 0; s < D/16; ++s) {
            float2 a = make_float2(0.0f, 0.0f);
            float2 b = make_float2(0.0f, 0.0f);
            if (live) {
                a = *(const float2 *) (q + 16*s + 2*c);
                b = *(const float2 *) (q + 16*s + 8 + 2*c);
            }
            qa[s][i]     = fq8_h2u(a.x*p.scale, a.y*p.scale);
            qa[s][i + 2] = fq8_h2u(b.x*p.scale, b.y*p.scale);
        }
    }

    const char *   Kh    = p.K + seq*p.nbk3 + kvh*p.nbk2;
    const char *   Vh    = p.V + seq*p.nbv3 + kvh*p.nbv2;
    const uint32_t kv_s  = (uint32_t) __cvta_generic_to_shared(smem);
    const uint32_t raw_s = kv_s + L::RAW;
    const uint32_t p_s   = kv_s + L::P + (uint32_t) (qg*16*L::KT*2);
    half2 *        pw    = (half2 *) (smem + L::P + qg*16*L::KT*2);
    float *        mw    = (float *) (smem + L::MX); // [warp][16]

    int       NT  = (p.n_kv + L::KT - 1)/L::KT;
    uint32_t * vis = p.window ? (uint32_t *) (smem + L::VIS) : nullptr;
    if (vis) {
        NT = fq8_visible<L::KT>(vis, Mseq, p.nbm1, p.T, NT, tid);
    }
    const int t_start = (int) ((int64_t) blockIdx.x*NT/p.n_cta);
    const int t_end   = (int) ((int64_t) (blockIdx.x + 1)*NT/p.n_cta);
    fq8_tiles tiles = { vis, 0u, t_start, 0 };
    if (vis && t_start < t_end) {
        int skip = t_start;
        tiles.bits = vis[0];
        for (int n; skip >= (n = __popc(tiles.bits)); skip -= n) {
            tiles.bits = vis[++tiles.word];
        }
        for (; skip > 0; --skip) {
            tiles.bits &= tiles.bits - 1;
        }
    }
    int k0_next = t_start < t_end ? L::KT*tiles.take() : 0;

    float O[L::NO][4] = {};
    float mx[2] = { -INFINITY, -INFINITY };
    float sm[2] = { 0.0f, 0.0f };

    bool staged = false; // K of tile t is on its way
    for (int t = t_start; t < t_end; ++t) {
        const int k0  = k0_next;
        k0_next = t + 1 < t_end ? L::KT*tiles.take() : 0;
        const int kw0 = k0 + 8*L::NB*part;

        float2 mk[L::NB][2];
        bool   live = false;
#pragma unroll
        for (int nb = 0; nb < L::NB; ++nb) {
            const int key = kw0 + 8*nb + 2*c;
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                if (p.mask_al4 && key + 1 < p.n_kv) {
                    mk[nb][i] = __half22float2(*(const half2 *) (mrow[i] + key));
                } else {
                    mk[nb][i].x = key     < p.n_kv ? __half2float(mrow[i][key])     : -INFINITY;
                    mk[nb][i].y = key + 1 < p.n_kv ? __half2float(mrow[i][key + 1]) : -INFINITY;
                }
                live = live || (row[i] < R && (mk[nb][i].x > -INFINITY || mk[nb][i].y > -INFINITY));
            }
        }
        if (!staged) {
            fq8_stage<L>(raw_s, Kh, p.nbk1, k0, p.n_kv, tid);
        }
        fq8_cp_wait0();
        staged = false;
        if (!__syncthreads_or(live)) { // nobody sees a cell of this tile
            continue;
        }
        fq8_unpack<D, Q4, L>(smem, smem + L::RAW, tid);
        __syncthreads();
        fq8_stage<L>(raw_s, Vh, p.nbv1, k0, p.n_kv, tid);

        // ---- S = Q K^T for the warp's cells
        float S[L::NB][4] = {};
#pragma unroll
        for (int nb = 0; nb < L::NB; ++nb) {
            const uint32_t cell = 8*(L::NB*part + nb) + m8;
#pragma unroll
            for (int h = 0; h < D/32; ++h) {
                uint32_t b0, b1, b2, b3;
                fq8_ldm_x4(b0, b1, b2, b3, kv_s + cell*L::ROW_F + (uint32_t) ((4*h + m) ^ m8)*16u);
                fq8_mma(S[nb], qa[2*h][0],     qa[2*h][1],     qa[2*h][2],     qa[2*h][3],     b0, b1);
                fq8_mma(S[nb], qa[2*h + 1][0], qa[2*h + 1][1], qa[2*h + 1][2], qa[2*h + 1][3], b2, b3);
            }
        }
        if (p.logit_softcap != 0.0f) {
            const float cap  = p.logit_softcap;
            const float icap = 1.0f/cap;
#pragma unroll
            for (int nb = 0; nb < L::NB; ++nb) {
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    S[nb][k] = cap*tanhf(S[nb][k]*icap);
                }
            }
        }
        float hi[2] = { mx[0], mx[1] };
#pragma unroll
        for (int nb = 0; nb < L::NB; ++nb) {
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                S[nb][2*i]     += mk[nb][i].x;
                S[nb][2*i + 1] += mk[nb][i].y;
                hi[i] = fmaxf(hi[i], fmaxf(S[nb][2*i], S[nb][2*i + 1]));
            }
        }
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            hi[i] = fmaxf(hi[i], __shfl_xor_sync(0xffffffffu, hi[i], 1));
            hi[i] = fmaxf(hi[i], __shfl_xor_sync(0xffffffffu, hi[i], 2));
            if (L::NP > 1 && c == 0) {
                mw[warp*16 + ln + 8*i] = hi[i];
            }
        }
        fq8_cp_wait0();
        __syncthreads();

        // ---- V to F16, weights to shared memory
        fq8_unpack<D, Q4, L>(smem, smem + L::RAW, tid);
        if constexpr (L::NP > 1) { // one maximum for all warps of the group: their columns are parts of the same rows
#pragma unroll
            for (int i = 0; i < 2; ++i) {
#pragma unroll
                for (int l = 0; l < L::NP; ++l) {
                    hi[i] = fmaxf(hi[i], mw[(qg + l*NG)*16 + ln + 8*i]);
                }
            }
        }
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const float mu = hi[i] == -INFINITY ? 0.0f : hi[i];
            if (hi[i] > mx[i]) {
                const float f = __expf(mx[i] - mu);
                sm[i] *= f;
#pragma unroll
                for (int n = 0; n < L::NO; ++n) {
                    O[n][2*i]     *= f;
                    O[n][2*i + 1] *= f;
                }
                mx[i] = hi[i];
            }
#pragma unroll
            for (int nb = 0; nb < L::NB; ++nb) {
                const float a = __expf(S[nb][2*i]     - mu);
                const float b = __expf(S[nb][2*i + 1] - mu);
                sm[i] += a + b;
                pw[(ln + 8*i)*(L::KT/2) + 4*(L::NB*part + nb) + c] = __floats2half2_rn(a, b);
            }
        }
        __syncthreads();
        if (t + 1 < t_end) {
            fq8_stage<L>(raw_s, Kh, p.nbk1, k0_next, p.n_kv, tid);
            staged = true;
        }

        // ---- O += P V for the warp's columns
#pragma unroll
        for (int a = 0; a < L::KT/16; ++a) {
            uint32_t p0, p1, p2, p3;
            fq8_ldm_x4(p0, p1, p2, p3, p_s + (uint32_t) ((8*(m & 1) + m8)*L::KT + 16*a + 8*(m >> 1))*2u);
            const uint32_t cell = 16*a + 8*(m & 1) + m8;
#pragma unroll
            for (int n = 0; n < L::NO/2; ++n) {
                const int j = part*L::NO + 2*n + (m >> 1);
                uint32_t b0, b1, b2, b3;
                fq8_ldm_x4_trans(b0, b1, b2, b3, kv_s + cell*L::ROW_F + (uint32_t) (j ^ m8)*16u);
                fq8_mma(O[2*n],     p0, p1, p2, p3, b0, b1);
                fq8_mma(O[2*n + 1], p0, p1, p2, p3, b2, b3);
            }
        }
    }
    if (staged) {
        fq8_cp_wait0();
    }
    __syncthreads();

#pragma unroll
    for (int i = 0; i < 2; ++i) {
        sm[i] += __shfl_xor_sync(0xffffffffu, sm[i], 1);
        sm[i] += __shfl_xor_sync(0xffffffffu, sm[i], 2);
        if (c == 0) {
            mw[warp*16 + ln + 8*i] = sm[i];
        }
    }
    __syncthreads();
    const int64_t base = ((int64_t) (seq*p.Hkv + kvh)*p.n_cta + blockIdx.x)*p.R_pad;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        if (row[i] >= R) {
            continue;
        }
        float * o = p.Op + (base + row[i])*D + part*L::NO*8 + 2*c;
#pragma unroll
        for (int n = 0; n < L::NO; ++n) {
            *(float2 *) (o + 8*n) = make_float2(O[n][2*i], O[n][2*i + 1]);
        }
        if (part == 0 && c == 0) {
            float s = 0.0f;
#pragma unroll
            for (int l = 0; l < L::NP; ++l) {
                s += mw[(qg + l*NG)*16 + ln + 8*i];
            }
            p.Mp[base + row[i]] = make_float2(mx[i], s);
        }
    }
#else
    GGML_UNUSED(p);
    NO_DEVICE_CODE;
#endif
}

// The blocks of a KV head added up, one block per query row. Four warps (twice four for 256 values) share the partial results, and a warp asks for
// eight of them before it adds the first
constexpr int FQ8_SHARES = 4;

template <int D>
static __global__ void __launch_bounds__(FQ8_SHARES*D/4, 2)
k_fattn_q8_tc_combine(const fq8_params p, const float * __restrict__ sinks, char * __restrict__ dst, const int64_t nbd1, const int64_t nbd2, const int64_t nbd3) {
    constexpr int W = FQ8_SHARES*D/128;
    constexpr int B = 8;
    static_assert(FQ8_MAX_CTA <= FQ8_SHARES*D/4, "one thread per partial result");
    const int tid   = threadIdx.x;
    const int warp  = tid >> 5;
    const int share = tid/(D/4);
    const int d4    = tid%(D/4);
    const int h     = blockIdx.x%p.H;
    const int j     = blockIdx.x/p.H;
    const int seq   = blockIdx.y;
    const int64_t  base = (int64_t) (seq*p.Hkv + h/p.g)*p.n_cta*p.R_pad + j*p.g + h%p.g;
    const float4 * src  = (const float4 *) (p.Op + base*D) + d4;
    const int64_t  step = (int64_t) p.R_pad*(D/4);

    float4 v[B];
#pragma unroll
    for (int i = 0; i < B; ++i) {
        const int u = share + i*FQ8_SHARES;
        v[i] = u < p.n_cta ? src[u*step] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }

    // factors that bring every block to the maximum of all of them
    __shared__ float  f[FQ8_MAX_CTA];
    __shared__ float2 part[W]; // maximum, then sum per warp
    const float2 w = tid < p.n_cta ? p.Mp[base + (int64_t) tid*p.R_pad] : make_float2(-INFINITY, 0.0f);
    float M = w.x;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        M = fmaxf(M, __shfl_xor_sync(0xffffffffu, M, off));
    }
    if ((tid & 31) == 0) {
        part[warp].x = M;
    }
    __syncthreads();
#pragma unroll
    for (int i = 0; i < W; ++i) {
        M = fmaxf(M, part[i].x);
    }
    const float sink = sinks ? sinks[h] : -INFINITY;
    M = fmaxf(M, sink);
    const float e = w.x == -INFINITY ? 0.0f : __expf(w.x - M);
    if (tid < p.n_cta) {
        f[tid] = e;
    }
    float s = e*w.y;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        s += __shfl_xor_sync(0xffffffffu, s, off);
    }
    if ((tid & 31) == 0) {
        part[warp].y = s;
    }
    __syncthreads();
    float sum = sink == -INFINITY ? 0.0f : __expf(sink - M);
#pragma unroll
    for (int i = 0; i < W; ++i) {
        sum += part[i].y;
    }

    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int u0 = share; u0 < p.n_cta; u0 += B*FQ8_SHARES) {
        if (u0 != share) {
#pragma unroll
            for (int i = 0; i < B; ++i) {
                const int u = u0 + i*FQ8_SHARES;
                v[i] = u < p.n_cta ? src[u*step] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
        }
#pragma unroll
        for (int i = 0; i < B; ++i) {
            const int   u = u0 + i*FQ8_SHARES;
            const float x = u < p.n_cta ? f[u] : 0.0f;
            acc.x += x*v[i].x;
            acc.y += x*v[i].y;
            acc.z += x*v[i].z;
            acc.w += x*v[i].w;
        }
    }
    __shared__ float4 out[FQ8_SHARES][D/4];
    out[share][d4] = acc;
    __syncthreads();
    if (share != 0) {
        return;
    }
#pragma unroll
    for (int i = 1; i < FQ8_SHARES; ++i) {
        const float4 y = out[i][d4];
        acc.x += y.x;
        acc.y += y.y;
        acc.z += y.z;
        acc.w += y.w;
    }
    const float inv = sum > 0.0f ? 1.0f/sum : 0.0f;
    ((float4 *) (dst + seq*nbd3 + j*nbd2 + h*nbd1))[d4] = make_float4(acc.x*inv, acc.y*inv, acc.z*inv, acc.w*inv);
}

template <int D, int NG, bool Q4>
static void fq8_launch(ggml_backend_cuda_context & ctx, fq8_params p, const int S, const float * sinks, char * dst, const size_t * nbd) {
    using L = fq8_layout<D, NG, Q4>;
    const int nsm = ggml_cuda_info().devices[ctx.device].nsm;
    const int NT  = (p.n_kv + L::KT - 1)/L::KT;
    p.n_cta = std::min({ std::max(1, nsm*L::PER_SM/std::max(1, S*p.Hkv)), std::max(1, NT/2), FQ8_MAX_CTA });
    p.R_pad = std::min(16*NG, (p.g*p.T + 7)/8*8);
    p.window = p.window && p.n_kv % L::KT == 0 && NT >= 32 && NT <= 32*FQ8_VIS;
    ggml_cuda_pool_alloc<float>  Op(ctx.pool(), (size_t) S*p.Hkv*p.n_cta*p.R_pad*D);
    ggml_cuda_pool_alloc<float2> Mp(ctx.pool(), (size_t) S*p.Hkv*p.n_cta*p.R_pad);
    p.Op = Op.get();
    p.Mp = Mp.get();
    k_fattn_q8_tc_decode<D, NG, Q4><<<dim3(p.n_cta, p.Hkv, S), FQ8_WARPS*32, L::SMEM, ctx.stream()>>>(p);
    CUDA_CHECK(cudaGetLastError());
    k_fattn_q8_tc_combine<D><<<dim3(p.H*p.T, S), FQ8_SHARES*D/4, 0, ctx.stream()>>>(p, sinks, dst, nbd[1], nbd[2], nbd[3]);
    CUDA_CHECK(cudaGetLastError());
}

template <int D, bool Q4>
static void fq8_run(ggml_backend_cuda_context & ctx, const fq8_params & p, const int S, const float * sinks, char * dst, const size_t * nbd) {
    const int R = p.g*p.T;
    if (R <= 16) {
        fq8_launch<D, 1, Q4>(ctx, p, S, sinks, dst, nbd);
    } else if (R <= 32) {
        fq8_launch<D, 2, Q4>(ctx, p, S, sinks, dst, nbd);
    } else {
        fq8_launch<D, 4, Q4>(ctx, p, S, sinks, dst, nbd);
    }
}

// measured on Ampere only: newer cards take it with an explicit GGML_CUDA_FATTN_Q8_TC=1
static bool fq8_enabled(const int cc) {
    static const int mode = [] {
        const char * e = getenv("GGML_CUDA_FATTN_Q8_TC");
        return !e || !*e ? (ggml_defaults_legacy() ? 0 : -1) : (atoi(e) != 0 ? 1 : 0);
    }();
    return mode > 0 || (mode < 0 && cc >= 800 && cc < 890);
}

static bool fq8_al(const void * ptr, const int64_t a, const int64_t b, const int64_t c, const int64_t n) {
    return (reinterpret_cast<uintptr_t>(ptr) % n) == 0 && a % n == 0 && b % n == 0 && c % n == 0;
}

} // namespace

bool ggml_cuda_fattn_window(const ggml_tensor * mask, const int64_t n_kv) {
    static const bool on = [] {
        const char * e = getenv("GGML_CUDA_FATTN_WINDOW");
        return e && *e ? atoi(e) != 0 : !ggml_defaults_legacy();
    }();
    const int64_t n = on ? ggml_kq_mask_window(mask) : 0;
    return n > 0 && n_kv >= n + std::max<int64_t>(n/4, 256);
}

bool ggml_cuda_fattn_q8_tc_takes(const int device, const ggml_tensor * dst) {
    const int cc = ggml_cuda_info().devices[device].cc;
    constexpr int smem = std::max(fq8_layout<128, 4, false>::SMEM, fq8_layout<256, 4, false>::SMEM);
    if (!fq8_enabled(cc) || !GGML_CUDA_CC_IS_NVIDIA(cc) || !ampere_mma_available(cc) || !cp_async_available(cc) ||
            (size_t) smem > ggml_cuda_info().devices[device].smpbo) {
        return false;
    }
    if (ggml_flash_attn_ext_get_lse(dst) != nullptr || ggml_flash_attn_ext_is_inkrel(dst)) {
        return false;
    }
    // Decline any extra sources (SJ-KVaRN body/desc, LSA means/blocks/recall, kv_rows/LSE) or extended op params.
    for (int i = 5; i < GGML_MAX_SRC; ++i) {
        if (dst->src[i] != nullptr) {
            return false;
        }
    }
    for (int i = 4; i < (int) (GGML_MAX_OP_PARAMS / sizeof(int32_t)); ++i) {
        if (ggml_get_op_params_i32(dst, i) != 0) {
            return false;
        }
    }
    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * V    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];
    const ggml_tensor * snk  = dst->src[4];
    if (!Q || !K || !V || !mask || dst->type != GGML_TYPE_F32 || Q->type != GGML_TYPE_F32 ||
            mask->type != GGML_TYPE_F16) {
        return false;
    }
    if (snk && (snk->type != GGML_TYPE_F32 || snk->nb[0] != sizeof(float) || snk->ne[0] != Q->ne[2])) {
        return false;
    }
    const bool is_q8 = K->type == GGML_TYPE_Q8_0 && V->type == GGML_TYPE_Q8_0;
    const bool is_q4 = K->type == GGML_TYPE_Q4_0 && V->type == GGML_TYPE_Q4_0;
    if (!is_q8 && !is_q4) {
        return false;
    }
    const int64_t D = Q->ne[0];
    if ((D != 128 && D != 256) || K->ne[0] != D || V->ne[0] != D) {
        return false;
    }
    if (K->ne[1] < 1 || K->ne[1] > INT_MAX || K->ne[1] != V->ne[1] ||
            K->ne[2] < 1 || K->ne[2] > 65535 || K->ne[2] != V->ne[2] ||
            Q->ne[1] < 1 || Q->ne[1] > 32 ||
            Q->ne[2] < 1 || Q->ne[2] > INT_MAX || Q->ne[2] % K->ne[2] != 0 ||
            Q->ne[3] < 1 || Q->ne[3] > 65535 || K->ne[3] != Q->ne[3] || V->ne[3] != Q->ne[3]) {
        return false;
    }
    if (dst->ne[0] != D || dst->ne[1] != Q->ne[2] || dst->ne[2] != Q->ne[1] || dst->ne[3] != Q->ne[3]) {
        return false;
    }
    float max_bias;
    memcpy(&max_bias, (const float *) dst->op_params + 1, sizeof(float));
    if (max_bias != 0.0f) {
        return false;
    }
    const int64_t g64 = Q->ne[2] / K->ne[2];
    if (g64*Q->ne[1] > 64) {
        return false; // a block holds 64 query rows; past that the verify kernel (fattn-q8-verify.cu, heads of 128) is faster than reading the cache twice
    }
    if (D == 256 && Q->ne[1] > 2 && Q->ne[1] <= 4 && g64*Q->ne[1] > 16 && K->ne[1] > 4096) {
        return false; // the vector kernel takes four tokens in one pass and wins here, 410 against 504 us at 98K cells and 4 KV heads x 6 on a stock RTX 3090
    }
    if (mask->ne[0] < K->ne[1] || mask->ne[1] < Q->ne[1] || mask->ne[2] < 1 || mask->ne[3] < 1 ||
            Q->ne[2] % mask->ne[2] != 0 || Q->ne[3] % mask->ne[3] != 0) {
        return false;
    }
    const uintptr_t kv_al = D == 256 ? 16 : 8; // the rows of a head of 256 leave the memory 16 bytes at a time
    if (!fq8_al(Q->data, Q->nb[1], Q->nb[2], Q->nb[3], 16) || Q->nb[0] != sizeof(float) ||
            !fq8_al(K->data, K->nb[1], K->nb[2], K->nb[3], kv_al) || K->nb[0] != ggml_type_size(K->type) ||
            !fq8_al(V->data, V->nb[1], V->nb[2], V->nb[3], kv_al) || V->nb[0] != ggml_type_size(V->type) ||
            !fq8_al(dst->data, dst->nb[1], dst->nb[2], dst->nb[3], 16) || dst->nb[0] != sizeof(float) ||
            mask->nb[0] != sizeof(half)) {
        return false;
    }
    return true;
}

bool ggml_cuda_fattn_q8_tc_try(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    if (!ggml_cuda_fattn_q8_tc_takes(ctx.device, dst)) {
        return false;
    }
    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * V    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];
    const ggml_tensor * snk  = dst->src[4];
    float scale, softcap;
    memcpy(&scale,   (const float *) dst->op_params + 0, sizeof(float));
    memcpy(&softcap, (const float *) dst->op_params + 2, sizeof(float));
    const bool    is_q4 = K->type == GGML_TYPE_Q4_0;
    const int64_t D     = Q->ne[0];
    const int T    = (int) Q->ne[1];
    const int H    = (int) Q->ne[2];
    const int Hkv  = (int) K->ne[2];
    const int S    = (int) Q->ne[3];
    const int g    = H/Hkv;
    const int n_kv = (int) K->ne[1];

    fq8_params p{};
    p.Q = (const char *) Q->data;    p.nbq1 = Q->nb[1];    p.nbq2 = Q->nb[2];    p.nbq3 = Q->nb[3];
    p.K = (const char *) K->data;    p.nbk1 = K->nb[1];    p.nbk2 = K->nb[2];    p.nbk3 = K->nb[3];
    p.V = (const char *) V->data;    p.nbv1 = V->nb[1];    p.nbv2 = V->nb[2];    p.nbv3 = V->nb[3];
    p.M = (const char *) mask->data; p.nbm1 = mask->nb[1]; p.nbm2 = mask->nb[2]; p.nbm3 = mask->nb[3];
    p.ne32 = (int) mask->ne[2];
    p.ne33 = (int) mask->ne[3];
    p.mask_al4 = fq8_al(mask->data, mask->nb[1], mask->nb[2], mask->nb[3], 4);
    p.window = ggml_cuda_fattn_window(mask, n_kv) && mask->ne[2] == 1 && fq8_al(mask->data, mask->nb[1], mask->nb[2], mask->nb[3], 16);
    p.n_kv = n_kv;
    p.T    = T;
    p.g    = g;
    p.H    = H;
    p.Hkv  = Hkv;
    p.scale         = scale;
    p.logit_softcap = softcap;
    const float * sinks = snk ? (const float *) snk->data : nullptr;
    char        * out   = (char *) dst->data;
    if (D == 256) {
        is_q4 ? fq8_run<256, true>(ctx, p, S, sinks, out, dst->nb) : fq8_run<256, false>(ctx, p, S, sinks, out, dst->nb);
    } else {
        is_q4 ? fq8_run<128, true>(ctx, p, S, sinks, out, dst->nb) : fq8_run<128, false>(ctx, p, S, sinks, out, dst->nb);
    }
    static std::atomic_flag logged_window = ATOMIC_FLAG_INIT;
    if (p.window && !logged_window.test_and_set(std::memory_order_relaxed)) {
        GGML_LOG_WARN("[FATTN_WINDOW] decode attention on the ring of a sliding window reads the tiles with visible cells only (first: heads of %d, %d cells, %d queries); GGML_CUDA_FATTN_WINDOW=0 turns it off\n",
                (int) D, n_kv, T);
    }
    static std::atomic_flag logged = ATOMIC_FLAG_INIT;
    if (!logged.test_and_set(std::memory_order_relaxed)) {
        GGML_LOG_WARN("[FATTN_Q8_TC] tensor-core decode attention on a %s K/V cache (first: heads of %d, %d KV heads x %d, %d cells, %d queries); GGML_CUDA_FATTN_Q8_TC=0 turns it off\n",
                ggml_type_name(K->type), (int) D, Hkv, g, n_kv, T);
    }
    return true;
}
