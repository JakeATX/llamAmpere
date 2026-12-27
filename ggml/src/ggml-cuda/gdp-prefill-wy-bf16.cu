// Split-BF16 Tensor Core chunked WY prefill for GGML_OP_GDP_NET (D=128, R=3, chunks of 16 tokens = 48 micro-steps).
//
// Per chunk, with dp[e][s] = prod_{t=s..e} exp(decay_t) (1 when s > e), Stage 1 builds
//   A[m][j]  = beta_m dp[m/3][j/3+1] (k_m . k_j)                j < m
//   P[t][j]  = dp[t][j/3+1] (q_t . k_j)                          j <= 3t+2
//   Tinv     = (I + A)^-1                                        three 16x16 diagonal inverses plus off-diagonal blocks
//   C_W      = Tinv (-beta dp[m/3][0] K),  B_U = Tinv (beta V)   delta    = B_U + C_W S
//   C_O      = scale (dp[t][0] Q + P C_W), B_O = scale P B_U     output   = B_O + C_O S
// and stores [e_row C_W ; C_O] pre-split into m16n8k16 A fragments plus the [e_row B_U ; B_O] bias, where
// e_row[m] = dp[nv-1][m/3+1]. Stage 2 then runs the chunk recurrence S <- dp[nv-1][0] S + K^T (e_row delta)
// with the state slice held in MMA accumulators. All decay factors are products of exp(decay), never exp of
// a difference, so arbitrarily negative gates underflow to 0 instead of producing inf * 0.

#include "gdp-prefill-wy-bf16.cuh"
#include "gdp-prefill-wy.cuh"

#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)

bool ggml_cuda_gdp_prefill_wy_bf16_try(ggml_backend_cuda_context & ctx, ggml_tensor * dst, int mode) {
    GGML_UNUSED_VARS(ctx, dst, mode);
    return false;
}

#else // NVIDIA CUDA

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>

namespace {

constexpr int BW_D    = 128;
constexpr int BW_R    = 3;
constexpr int BW_CT   = 16;
constexpr int BW_M    = BW_CT * BW_R;
constexpr int BW_LDK  = BW_D + 8; // stage 1 K/Q row stride: conflict-free float2 fragment reads
constexpr int BW_LDA  = 56;       // stage 1 A/P/Tinv row stride
constexpr int BW_LDK2 = BW_D + 4; // stage 2 K row stride: conflict-free transposed A fragment reads

// Per-chunk workspace in uint4 units: coefficient fragments hi[4][8][32] and lo[4][8][32] (row tile, D k-step, lane),
// bias float4[DV/16][4][2][32] (column tile, row tile, n-tile, lane), then the chunk end decay in the .x of one slot.
template <int DV>
struct bw_ws {
    static constexpr int64_t HI    = 0;
    static constexpr int64_t LO    = 4 * 8 * 32;
    static constexpr int64_t BIAS  = 2 * 4 * 8 * 32;
    static constexpr int64_t E0    = BIAS + (DV / 16) * 4 * 2 * 32;
    static constexpr int64_t CHUNK = E0 + 1;
};

template <int DV>
struct bw_s1_smem {
    float k[BW_M][BW_LDK];   // K, then -beta dp K, then C_W
    float v[BW_M][DV + 4];   // beta V, then B_U
    float q[BW_CT][BW_LDK];
    float a[BW_M][BW_LDA];
    float p[BW_CT][BW_LDA];
    float t[BW_M][BW_LDA];   // Tinv (block lower triangular)
    float y[3][16][17];
    float dp[BW_CT][BW_CT + 1];
    float beta[BW_M];
};

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE

static __device__ __forceinline__ void bw_split(const float x0, const float x1, uint32_t & hi, uint32_t & lo) {
    const __nv_bfloat162 h  = __floats2bfloat162_rn(x0, x1);
    const float2         hf = __bfloat1622float2(h);
    const __nv_bfloat162 l  = __floats2bfloat162_rn(x0 - hf.x, x1 - hf.y);
    hi = reinterpret_cast<const uint32_t &>(h);
    lo = reinterpret_cast<const uint32_t &>(l);
}

static __device__ __forceinline__ void bw_mma(float (&d)[4], const uint32_t (&a)[4], const uint32_t b0, const uint32_t b1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// d += a*b with both operands split; the cross terms go first so the large hi*hi term is added last.
template <int MODE>
static __device__ __forceinline__ void bw_mma_split(float (&d)[4], const uint32_t (&ah)[4], const uint32_t (&al)[4],
        const uint32_t bh0, const uint32_t bh1, const uint32_t bl0, const uint32_t bl1) {
    if constexpr (MODE == 2) {
        bw_mma(d, al, bl0, bl1);
    }
    bw_mma(d, al, bh0, bh1);
    bw_mma(d, ah, bl0, bl1);
    bw_mma(d, ah, bh0, bh1);
}

// A fragment (16 rows x 16 k) from a row-major FP32 tile.
static __device__ __forceinline__ void bw_frag_a(const float * x, const int ld, const int lane, uint32_t (&hi)[4], uint32_t (&lo)[4]) {
    const int g = lane >> 2;
    const int t = (lane & 3) * 2;
    const float2 v0 = *reinterpret_cast<const float2 *>(x + g * ld + t);
    const float2 v1 = *reinterpret_cast<const float2 *>(x + (g + 8) * ld + t);
    const float2 v2 = *reinterpret_cast<const float2 *>(x + g * ld + t + 8);
    const float2 v3 = *reinterpret_cast<const float2 *>(x + (g + 8) * ld + t + 8);
    bw_split(v0.x, v0.y, hi[0], lo[0]);
    bw_split(v1.x, v1.y, hi[1], lo[1]);
    bw_split(v2.x, v2.y, hi[2], lo[2]);
    bw_split(v3.x, v3.y, hi[3], lo[3]);
}

// B fragment (16 k x 8 n) from an FP32 tile stored [n][k] row-major.
static __device__ __forceinline__ void bw_frag_b_nk(const float * x, const int ld, const int lane, uint32_t (&hi)[2], uint32_t (&lo)[2]) {
    const int g = lane >> 2;
    const int t = (lane & 3) * 2;
    const float2 v0 = *reinterpret_cast<const float2 *>(x + g * ld + t);
    const float2 v1 = *reinterpret_cast<const float2 *>(x + g * ld + t + 8);
    bw_split(v0.x, v0.y, hi[0], lo[0]);
    bw_split(v1.x, v1.y, hi[1], lo[1]);
}

// B fragment (16 k x 8 n) from an FP32 tile stored [k][n] row-major.
static __device__ __forceinline__ void bw_frag_b_kn(const float * x, const int ld, const int lane, uint32_t (&hi)[2], uint32_t (&lo)[2]) {
    const int g = lane >> 2;
    const int t = (lane & 3) * 2;
    bw_split(x[t * ld + g],       x[(t + 1) * ld + g], hi[0], lo[0]);
    bw_split(x[(t + 8) * ld + g], x[(t + 9) * ld + g], hi[1], lo[1]);
}

// Word offset of the 16-byte half `chunk` of bf16 row `row` in a [rows][16] tile; the XOR keeps both the
// ldmatrix row reads and the accumulator pair writes free of bank conflicts.
static __device__ __forceinline__ int bw_swz(const int row, const int chunk) {
    return row * 8 + ((chunk ^ ((row >> 2) & 1)) << 2);
}

static __device__ __forceinline__ void bw_ldsm_x4_t(uint32_t (&r)[4], const uint32_t * p) {
    const uint32_t s = (uint32_t) __cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];"
        : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(s) : "memory");
}

static __device__ __forceinline__ void bw_cp_async_16(void * smem, const void * src, const int src_bytes) {
    const uint32_t s = (uint32_t) __cvta_generic_to_shared(smem);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" : : "r"(s), "l"(src), "r"(src_bytes) : "memory");
}

static __device__ __forceinline__ void bw_cp_async_commit() {
    asm volatile("cp.async.commit_group;" : : : "memory");
}

static __device__ __forceinline__ void bw_cp_async_wait_all() {
    asm volatile("cp.async.wait_group 0;" : : : "memory");
}

#endif // __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE

// grid (n_ch, H, S), block (32, 8); one CTA per chunk.
template <int MODE, int DV>
static __global__ void __launch_bounds__(256, 1) k_gdp_wy_bf16_stage1(
        const float * __restrict__ q,
        const float * __restrict__ k,
        const float * __restrict__ v,
        const float * __restrict__ beta,
        const float * __restrict__ decay,
        uint4       * __restrict__ ws,
        const int64_t H, const int64_t T, const int64_t t_end, const int64_t chunk0, const int n_ch,
        const int64_t sq1, const int64_t sq2,
        const int64_t sk1, const int64_t sk2, const int64_t sk3,
        const int64_t sv1, const int64_t sv2, const int64_t sv3,
        const float scale) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE
    static_assert(DV % 64 == 0, "each of the 8 warps owns DV/64 value n-tiles");
    constexpr int NTV = DV / 64;
    using W = bw_ws<DV>;

    extern __shared__ __align__(16) unsigned char bw_s1_raw[];
    bw_s1_smem<DV> & sm = *reinterpret_cast<bw_s1_smem<DV> *>(bw_s1_raw);

    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int tid  = warp * 32 + lane;
    const int h    = blockIdx.y;
    const int seq  = blockIdx.z;
    const int g    = lane >> 2;
    const int t2   = (lane & 3) * 2;

    const int64_t tb = (chunk0 + blockIdx.x) * BW_CT;
    const int     nv = (int) min((int64_t) BW_CT, t_end - tb);
    const int64_t n0 = (int64_t) seq * T + tb;

    uint4 * wsc = ws + (((int64_t) seq * H + h) * n_ch + blockIdx.x) * W::CHUNK;

    // Loads; rows of tokens past nv are zero, which leaves them inert through every product below.
    for (int i = tid; i < BW_M * (BW_D / 4); i += 256) {
        const int m  = i / (BW_D / 4);
        const int c4 = i % (BW_D / 4);
        const int dt = m / BW_R;
        const int a  = m - dt * BW_R;
        float4 x = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (dt < nv) {
            x = *reinterpret_cast<const float4 *>(k + (n0 + dt) * sk3 + a * sk2 + h * sk1 + 4 * c4);
        }
        *reinterpret_cast<float4 *>(&sm.k[m][4 * c4]) = x;
    }
    for (int i = tid; i < BW_CT * (BW_D / 4); i += 256) {
        const int dt = i / (BW_D / 4);
        const int c4 = i % (BW_D / 4);
        float4 x = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (dt < nv) {
            x = *reinterpret_cast<const float4 *>(q + (n0 + dt) * sq2 + h * sq1 + 4 * c4);
        }
        *reinterpret_cast<float4 *>(&sm.q[dt][4 * c4]) = x;
    }
    for (int i = tid; i < BW_M * (DV / 4); i += 256) {
        const int m  = i / (DV / 4);
        const int c4 = i % (DV / 4);
        const int dt = m / BW_R;
        const int a  = m - dt * BW_R;
        float4 x = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (dt < nv) {
            const float b = beta[((n0 + dt) * BW_R + a) * H + h];
            x = *reinterpret_cast<const float4 *>(v + (n0 + dt) * sv3 + a * sv2 + h * sv1 + 4 * c4);
            x.x *= b; x.y *= b; x.z *= b; x.w *= b;
        }
        *reinterpret_cast<float4 *>(&sm.v[m][4 * c4]) = x;
    }
    if (tid < BW_M) {
        const int dt = tid / BW_R;
        const int a  = tid - dt * BW_R;
        sm.beta[tid] = dt < nv ? beta[((n0 + dt) * BW_R + a) * H + h] : 0.0f;
    }
    if (warp == 0) {
        const float eg = lane < nv ? expf(decay[(n0 + lane) * H + h]) : 1.0f;
        float prod = 1.0f;
#pragma unroll
        for (int s = BW_CT - 1; s >= 0; --s) {
            const float x = __shfl_sync(0xffffffffu, eg, s);
            if (s <= lane) {
                prod *= x;
            }
            if (lane < BW_CT) {
                sm.dp[lane][s] = s <= lane ? prod : 1.0f;
            }
        }
        if (lane < BW_CT) {
            sm.dp[lane][BW_CT] = 1.0f;
        }
    }
    __syncthreads();

    // Gram tiles (row tile mt, n-tiles 0..2mt+1, i.e. the diagonal block and everything left of it) and P tiles.
    for (int tile = warp; tile < 18; tile += 8) {
        const bool is_p = tile >= 12;
        int row0;
        int col0;
        if (is_p) {
            row0 = 0;
            col0 = 8 * (tile - 12);
        } else if (tile < 2) {
            row0 = 0;
            col0 = 8 * tile;
        } else if (tile < 6) {
            row0 = 16;
            col0 = 8 * (tile - 2);
        } else {
            row0 = 32;
            col0 = 8 * (tile - 6);
        }
        const float * xa = is_p ? &sm.q[0][0] : &sm.k[row0][0];
        const float * xb = &sm.k[col0][0];

        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int ks = 0; ks < BW_D / 16; ++ks) {
            uint32_t ah[4], al[4], bh[2], bl[2];
            bw_frag_a(xa + 16 * ks, BW_LDK, lane, ah, al);
            bw_frag_b_nk(xb + 16 * ks, BW_LDK, lane, bh, bl);
            bw_mma_split<MODE>(acc, ah, al, bh[0], bh[1], bl[0], bl[1]);
        }
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const int r = row0 + g + 8 * (e >> 1);
            const int c = col0 + t2 + (e & 1);
            if (is_p) {
                sm.p[r][c] = c <= BW_R * r + 2 ? sm.dp[r][c / BW_R + 1] * acc[e] : 0.0f;
            } else {
                sm.a[r][c] = c < r ? sm.beta[r] * sm.dp[r / BW_R][c / BW_R + 1] * acc[e] : 0.0f;
            }
        }
    }
    __syncthreads();

    // K <- -beta dp[m/3][0] K (right-hand side of the C_W solve), and the three diagonal inverses: thread (r, c) owns
    // X_b[r][c]; sweeping pivots p from 15 down, X_b[r][p] is final when broadcast and feeds the columns c < p.
    for (int i = tid; i < BW_M * (BW_D / 4); i += 256) {
        const int m  = i / (BW_D / 4);
        const int c4 = i % (BW_D / 4);
        const float f = -sm.beta[m] * sm.dp[m / BW_R][0];
        float4 x = *reinterpret_cast<const float4 *>(&sm.k[m][4 * c4]);
        x.x *= f; x.y *= f; x.z *= f; x.w *= f;
        *reinterpret_cast<float4 *>(&sm.k[m][4 * c4]) = x;
    }
    {
        const int r = tid >> 4;
        const int c = tid & 15;
        float acc[3] = {0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int p = 15; p >= 1; --p) {
#pragma unroll
            for (int b = 0; b < 3; ++b) {
                const float cand = c == r ? 1.0f : (c < r ? -acc[b] : 0.0f);
                const float xp   = __shfl_sync(0xffffffffu, cand, p, 16);
                if (c < p) {
                    acc[b] += xp * sm.a[16 * b + p][16 * b + c];
                }
            }
        }
#pragma unroll
        for (int b = 0; b < 3; ++b) {
            sm.t[16 * b + r][16 * b + c] = c == r ? 1.0f : (c < r ? -acc[b] : 0.0f);
        }
    }
    __syncthreads();

    // Off-diagonal blocks: T10 = -X1 A10 X0, T21 = -X2 A21 X1, T20 = -X2 A20 X0 - X2 A21 T10.
    {
        const int r = tid >> 4;
        const int c = tid & 15;
        float p1 = 0.0f;
        float p2 = 0.0f;
        float p3 = 0.0f;
#pragma unroll
        for (int p = 0; p < 16; ++p) {
            p1 += sm.t[32 + r][32 + p] * sm.a[32 + p][16 + c];
            p2 += sm.t[16 + r][16 + p] * sm.a[16 + p][c];
            p3 += sm.a[32 + r][p]      * sm.t[p][c];
        }
        sm.y[0][r][c] = p1; // X2 A21
        sm.y[1][r][c] = p2; // X1 A10
        sm.y[2][r][c] = p3; // A20 X0
        __syncthreads();

        float t10 = 0.0f;
        float t21 = 0.0f;
        float rr  = 0.0f;
#pragma unroll
        for (int p = 0; p < 16; ++p) {
            t10 += sm.y[1][r][p] * sm.t[p][c];
            t21 += sm.y[0][r][p] * sm.t[16 + p][16 + c];
            rr  += sm.t[32 + r][32 + p] * sm.y[2][p][c];
        }
        sm.t[16 + r][c]      = -t10;
        sm.t[32 + r][16 + c] = -t21;
        __syncthreads();

        float t20 = rr;
#pragma unroll
        for (int p = 0; p < 16; ++p) {
            t20 += sm.y[0][r][p] * sm.t[16 + p][c];
        }
        sm.t[32 + r][c] = -t20;
        __syncthreads();
    }

    // C_W = Tinv K', B_U = Tinv V'. Warp w owns D columns 16w..16w+15 (one A fragment k-step of the packed
    // coefficients) and value n-tiles w*NTV.., so the in-place overwrite and the P products below only touch
    // columns this warp owns. Descending row tiles keep the rows still to be read intact.
    const int nl = nv - 1;
#pragma unroll
    for (int mt = 2; mt >= 0; --mt) {
        float acc[2 + NTV][4];
#pragma unroll
        for (int j = 0; j < 2 + NTV; ++j) {
            acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.0f;
        }
#pragma unroll
        for (int kt = 0; kt <= mt; ++kt) {
            uint32_t ah[4], al[4];
            bw_frag_a(&sm.t[16 * mt][16 * kt], BW_LDA, lane, ah, al);
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                uint32_t bh[2], bl[2];
                bw_frag_b_kn(&sm.k[16 * kt][16 * warp + 8 * j], BW_LDK, lane, bh, bl);
                bw_mma_split<MODE>(acc[j], ah, al, bh[0], bh[1], bl[0], bl[1]);
            }
#pragma unroll
            for (int i = 0; i < NTV; ++i) {
                uint32_t bh[2], bl[2];
                bw_frag_b_kn(&sm.v[16 * kt][8 * (warp * NTV + i)], DV + 4, lane, bh, bl);
                bw_mma_split<MODE>(acc[2 + i], ah, al, bh[0], bh[1], bl[0], bl[1]);
            }
        }
        __syncwarp();

        const int   r0  = 16 * mt + g;
        const float er0 = sm.dp[nl][r0 / BW_R + 1];
        const float er1 = sm.dp[nl][(r0 + 8) / BW_R + 1];
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int c = 16 * warp + 8 * j + t2;
            *reinterpret_cast<float2 *>(&sm.k[r0][c])     = make_float2(acc[j][0], acc[j][1]);
            *reinterpret_cast<float2 *>(&sm.k[r0 + 8][c]) = make_float2(acc[j][2], acc[j][3]);
        }
        uint4 fh;
        uint4 fl;
        bw_split(er0 * acc[0][0], er0 * acc[0][1], fh.x, fl.x);
        bw_split(er1 * acc[0][2], er1 * acc[0][3], fh.y, fl.y);
        bw_split(er0 * acc[1][0], er0 * acc[1][1], fh.z, fl.z);
        bw_split(er1 * acc[1][2], er1 * acc[1][3], fh.w, fl.w);
        wsc[W::HI + (mt * 8 + warp) * 32 + lane] = fh;
        wsc[W::LO + (mt * 8 + warp) * 32 + lane] = fl;
#pragma unroll
        for (int i = 0; i < NTV; ++i) {
            const int ntv = warp * NTV + i;
            const int c   = 8 * ntv + t2;
            *reinterpret_cast<float2 *>(&sm.v[r0][c])     = make_float2(acc[2 + i][0], acc[2 + i][1]);
            *reinterpret_cast<float2 *>(&sm.v[r0 + 8][c]) = make_float2(acc[2 + i][2], acc[2 + i][3]);
            reinterpret_cast<float4 *>(wsc + W::BIAS)[(((ntv >> 1) * 4 + mt) * 2 + (ntv & 1)) * 32 + lane] =
                make_float4(er0 * acc[2 + i][0], er0 * acc[2 + i][1], er1 * acc[2 + i][2], er1 * acc[2 + i][3]);
        }
        __syncwarp();
    }

    // C_O = scale (dp[t][0] Q + P C_W) and B_O = scale P B_U (row tile 3), from this warp's own columns.
    {
        float acc[2 + NTV][4];
#pragma unroll
        for (int j = 0; j < 2 + NTV; ++j) {
            acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.0f;
        }
#pragma unroll
        for (int kt = 0; kt < 3; ++kt) {
            uint32_t ah[4], al[4];
            bw_frag_a(&sm.p[0][16 * kt], BW_LDA, lane, ah, al);
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                uint32_t bh[2], bl[2];
                bw_frag_b_kn(&sm.k[16 * kt][16 * warp + 8 * j], BW_LDK, lane, bh, bl);
                bw_mma_split<MODE>(acc[j], ah, al, bh[0], bh[1], bl[0], bl[1]);
            }
#pragma unroll
            for (int i = 0; i < NTV; ++i) {
                uint32_t bh[2], bl[2];
                bw_frag_b_kn(&sm.v[16 * kt][8 * (warp * NTV + i)], DV + 4, lane, bh, bl);
                bw_mma_split<MODE>(acc[2 + i], ah, al, bh[0], bh[1], bl[0], bl[1]);
            }
        }

        const float d0 = sm.dp[g][0];
        const float d1 = sm.dp[g + 8][0];
        float o[2][4];
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int c = 16 * warp + 8 * j + t2;
            o[j][0] = scale * (acc[j][0] + d0 * sm.q[g][c]);
            o[j][1] = scale * (acc[j][1] + d0 * sm.q[g][c + 1]);
            o[j][2] = scale * (acc[j][2] + d1 * sm.q[g + 8][c]);
            o[j][3] = scale * (acc[j][3] + d1 * sm.q[g + 8][c + 1]);
        }
        uint4 fh;
        uint4 fl;
        bw_split(o[0][0], o[0][1], fh.x, fl.x);
        bw_split(o[0][2], o[0][3], fh.y, fl.y);
        bw_split(o[1][0], o[1][1], fh.z, fl.z);
        bw_split(o[1][2], o[1][3], fh.w, fl.w);
        wsc[W::HI + (3 * 8 + warp) * 32 + lane] = fh;
        wsc[W::LO + (3 * 8 + warp) * 32 + lane] = fl;
#pragma unroll
        for (int i = 0; i < NTV; ++i) {
            const int ntv = warp * NTV + i;
            reinterpret_cast<float4 *>(wsc + W::BIAS)[(((ntv >> 1) * 4 + 3) * 2 + (ntv & 1)) * 32 + lane] =
                make_float4(scale * acc[2 + i][0], scale * acc[2 + i][1], scale * acc[2 + i][2], scale * acc[2 + i][3]);
        }
    }
    if (tid == 0) {
        wsc[W::E0] = make_uint4(__float_as_uint(sm.dp[nl][0]), 0u, 0u, 0u);
    }
#else
    NO_DEVICE_CODE;
    GGML_UNUSED_VARS(q, k, v, beta, decay, ws, H, T, t_end, chunk0, n_ch, sq1, sq2, sk1, sk2, sk3, sv1, sv2, sv3, scale);
#endif
}

// grid (DV/16, H, S), block (32, 4). The CTA carries the [128, 16] state slice of its 16 value columns through
// all chunks of the wave; warp w holds D rows 32w..32w+31 in accumulator layout and computes row tile w of
// x = bias + [C_W'; C_O] S (tiles 0..2 are e_row-scaled deltas, tile 3 is the output).
// state_in and state_out may alias: each CTA reads its slice once before writing it once.
template <int MODE, int DV>
static __global__ void __launch_bounds__(128, 2) k_gdp_wy_bf16_stage2(
        const uint4 * __restrict__ ws,
        const float * __restrict__ k,
        const float * state_in,
        float       * state_out,
        float       * __restrict__ attn,
        const int64_t H, const int64_t T, const int64_t t_end, const int64_t chunk0, const int n_ch,
        const int64_t sk1, const int64_t sk2, const int64_t sk3) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE
    using W = bw_ws<DV>;

    __shared__ __align__(16) float    s_k[BW_M][BW_LDK2];
    __shared__ __align__(16) uint32_t s_sh[BW_D * 8];
    __shared__ __align__(16) uint32_t s_sl[BW_D * 8];
    __shared__ __align__(16) uint32_t s_dh[BW_M * 8];
    __shared__ __align__(16) uint32_t s_dl[BW_M * 8];

    const int lane  = threadIdx.x;
    const int warp  = threadIdx.y;
    const int tid   = warp * 32 + lane;
    const int ctile = blockIdx.x;
    const int h     = blockIdx.y;
    const int seq   = blockIdx.z;
    const int g     = lane >> 2;
    const int t4    = lane & 3;
    const int t2    = t4 * 2;
    const int64_t head = (int64_t) seq * H + h;

    // st[i][j]: D rows 32w + 16i + {g, g+8}, value columns 16 ctile + 8j + {t2, t2+1}.
    float st[2][2][4];
    {
        const float * sp = state_in + head * BW_D * DV;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int d = 32 * warp + 16 * i + g;
                const int c = 16 * ctile + 8 * j + t2;
                st[i][j][0] = sp[(int64_t) c * BW_D + d];
                st[i][j][1] = sp[(int64_t) (c + 1) * BW_D + d];
                st[i][j][2] = sp[(int64_t) c * BW_D + d + 8];
                st[i][j][3] = sp[(int64_t) (c + 1) * BW_D + d + 8];
            }
        }
    }

    const uint4 * wsh = ws + head * n_ch * W::CHUNK;
    uint4  cfh[8];
    uint4  cfl[8];
    float4 bs[2];
    float  e0n;
    {
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            cfh[ks] = wsh[W::HI + (warp * 8 + ks) * 32 + lane];
            cfl[ks] = wsh[W::LO + (warp * 8 + ks) * 32 + lane];
        }
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            bs[j] = reinterpret_cast<const float4 *>(wsh + W::BIAS)[((ctile * 4 + warp) * 2 + j) * 32 + lane];
        }
        e0n = __uint_as_float(wsh[W::E0].x);
    }

    for (int ci = 0; ci < n_ch; ++ci) {
        const int64_t tb = (chunk0 + ci) * BW_CT;
        const int     nv = (int) min((int64_t) BW_CT, t_end - tb);
        const int64_t n0 = (int64_t) seq * T + tb;
        const float   e0 = e0n;

#pragma unroll
        for (int i = 0; i < 2; ++i) {
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int d = 32 * warp + 16 * i + g;
                bw_split(st[i][j][0], st[i][j][1], s_sh[bw_swz(d, j) + t4],     s_sl[bw_swz(d, j) + t4]);
                bw_split(st[i][j][2], st[i][j][3], s_sh[bw_swz(d + 8, j) + t4], s_sl[bw_swz(d + 8, j) + t4]);
            }
        }
        __syncthreads();

        // K rows of this chunk land while the coefficient product runs; rows past nv are zero-filled.
        for (int i = tid; i < BW_M * (BW_D / 4); i += 128) {
            const int m  = i / (BW_D / 4);
            const int c4 = i % (BW_D / 4);
            const int dt = m / BW_R;
            const int a  = m - dt * BW_R;
            const bool ok = dt < nv;
            const float * src = ok ? k + (n0 + dt) * sk3 + a * sk2 + h * sk1 + 4 * c4 : k;
            bw_cp_async_16(&s_k[m][4 * c4], src, ok ? 16 : 0);
        }
        bw_cp_async_commit();

        float x[2][4];
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            x[j][0] = bs[j].x;
            x[j][1] = bs[j].y;
            x[j][2] = bs[j].z;
            x[j][3] = bs[j].w;
        }
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            uint32_t bh[4], bl[4];
            const int row = 16 * ks + (lane & 15);
            bw_ldsm_x4_t(bh, s_sh + bw_swz(row, lane >> 4));
            bw_ldsm_x4_t(bl, s_sl + bw_swz(row, lane >> 4));
            const uint32_t ah[4] = {cfh[ks].x, cfh[ks].y, cfh[ks].z, cfh[ks].w};
            const uint32_t al[4] = {cfl[ks].x, cfl[ks].y, cfl[ks].z, cfl[ks].w};
            bw_mma_split<MODE>(x[0], ah, al, bh[0], bh[1], bl[0], bl[1]);
            bw_mma_split<MODE>(x[1], ah, al, bh[2], bh[3], bl[2], bl[3]);
        }

        if (ci + 1 < n_ch) {
            const uint4 * wn = wsh + (int64_t) (ci + 1) * W::CHUNK;
#pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                cfh[ks] = wn[W::HI + (warp * 8 + ks) * 32 + lane];
                cfl[ks] = wn[W::LO + (warp * 8 + ks) * 32 + lane];
            }
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                bs[j] = reinterpret_cast<const float4 *>(wn + W::BIAS)[((ctile * 4 + warp) * 2 + j) * 32 + lane];
            }
            e0n = __uint_as_float(wn[W::E0].x);
        }

        if (warp < 3) {
            const int m = 16 * warp + g;
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                bw_split(x[j][0], x[j][1], s_dh[bw_swz(m, j) + t4],     s_dl[bw_swz(m, j) + t4]);
                bw_split(x[j][2], x[j][3], s_dh[bw_swz(m + 8, j) + t4], s_dl[bw_swz(m + 8, j) + t4]);
            }
        } else {
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int c = 16 * ctile + 8 * j + t2;
                if (g < nv) {
                    *reinterpret_cast<float2 *>(attn + ((n0 + g) * H + h) * DV + c) = make_float2(x[j][0], x[j][1]);
                }
                if (g + 8 < nv) {
                    *reinterpret_cast<float2 *>(attn + ((n0 + g + 8) * H + h) * DV + c) = make_float2(x[j][2], x[j][3]);
                }
            }
        }
        bw_cp_async_wait_all();
        __syncthreads();

#pragma unroll
        for (int i = 0; i < 2; ++i) {
#pragma unroll
            for (int j = 0; j < 2; ++j) {
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    st[i][j][e] *= e0;
                }
            }
        }
#pragma unroll
        for (int kt = 0; kt < 3; ++kt) {
            uint32_t dh[4], dl[4];
            const int row = 16 * kt + (lane & 15);
            bw_ldsm_x4_t(dh, s_dh + bw_swz(row, lane >> 4));
            bw_ldsm_x4_t(dl, s_dl + bw_swz(row, lane >> 4));
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int d = 32 * warp + 16 * i + g;
                const int m = 16 * kt + t2;
                uint32_t ah[4], al[4];
                bw_split(s_k[m][d],         s_k[m + 1][d],         ah[0], al[0]);
                bw_split(s_k[m][d + 8],     s_k[m + 1][d + 8],     ah[1], al[1]);
                bw_split(s_k[m + 8][d],     s_k[m + 9][d],         ah[2], al[2]);
                bw_split(s_k[m + 8][d + 8], s_k[m + 9][d + 8],     ah[3], al[3]);
                bw_mma_split<MODE>(st[i][0], ah, al, dh[0], dh[1], dl[0], dl[1]);
                bw_mma_split<MODE>(st[i][1], ah, al, dh[2], dh[3], dl[2], dl[3]);
            }
        }
    }

    {
        float * sp = state_out + head * BW_D * DV;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int d = 32 * warp + 16 * i + g;
                const int c = 16 * ctile + 8 * j + t2;
                sp[(int64_t) c * BW_D + d]           = st[i][j][0];
                sp[(int64_t) (c + 1) * BW_D + d]     = st[i][j][1];
                sp[(int64_t) c * BW_D + d + 8]       = st[i][j][2];
                sp[(int64_t) (c + 1) * BW_D + d + 8] = st[i][j][3];
            }
        }
    }
#else
    NO_DEVICE_CODE;
    GGML_UNUSED_VARS(ws, k, state_in, state_out, attn, H, T, t_end, chunk0, n_ch, sk1, sk2, sk3);
#endif
}

static bool bw_aligned16(const ggml_tensor * t, const int n_strides) {
    if (((uintptr_t) t->data & 15u) != 0u || t->nb[0] != sizeof(float)) {
        return false;
    }
    for (int i = 1; i <= n_strides; ++i) {
        if (t->nb[i] % 16 != 0) {
            return false;
        }
    }
    return true;
}

template <int MODE, int DV>
static void bw_run(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const int64_t t_end, const bool has_tail) {
    using W = bw_ws<DV>;

    const ggml_tensor * q     = dst->src[0];
    const ggml_tensor * k     = dst->src[1];
    const ggml_tensor * v     = dst->src[2];
    const ggml_tensor * beta  = dst->src[3];
    const ggml_tensor * decay = dst->src[4];
    const ggml_tensor * st_in = dst->src[5];

    const int64_t H      = q->ne[1];
    const int64_t N      = q->ne[2];
    const int64_t S      = st_in->ne[3];
    const int64_t T      = N / S;
    const int     n_snap = ggml_get_op_params_i32(dst, 0);

    const int64_t n_chunks = (t_end + BW_CT - 1) / BW_CT;

    // One wave of Stage 1 output lives in the pool between the two launches; size it to a fixed budget.
    const size_t  vram   = ggml_cuda_info().devices[ctx.device].total_vram;
    const int64_t budget = vram >= (20ull << 30) ? (48ll << 20) : vram >= (10ull << 30) ? (32ll << 20) : (16ll << 20);
    const int64_t col_bytes = W::CHUNK * (int64_t) sizeof(uint4) * H * S;
    int64_t wave = std::max<int64_t>(1, std::min<int64_t>(64, budget / col_bytes));
    if (const char * we = std::getenv("GGML_CUDA_GDP_WY_WAVE"); we != nullptr && we[0] != '\0') {
        const int wv = std::atoi(we);
        if (wv > 0) {
            wave = wv;
        }
    }
    wave = std::min<int64_t>(wave, n_chunks);

    static std::atomic<bool> logged{false};
    if (!logged.exchange(true, std::memory_order_relaxed)) {
        GGML_LOG_INFO("[GDP-WY-BF16] split-BF16 WY GDP prefill engaged (mode=%d, H=%lld, T=%lld, S=%lld, DV=%d, n_snap=%d, chunks=%lld, wave=%lld, tail=%lld)\n",
                MODE, (long long) H, (long long) T, (long long) S, DV, n_snap,
                (long long) n_chunks, (long long) wave, (long long) (T - t_end));
    }

    constexpr size_t smem1 = sizeof(bw_s1_smem<DV>);
    const void * stage1_fn = (const void *) k_gdp_wy_bf16_stage1<MODE, DV>;
    CUDA_SET_SHARED_MEMORY_LIMIT(stage1_fn, smem1);

    cudaStream_t stream = ctx.stream();
    constexpr int es = sizeof(float);
    const int64_t sq1 = q->nb[1] / es, sq2 = q->nb[2] / es;
    const int64_t sk1 = k->nb[1] / es, sk2 = k->nb[2] / es, sk3 = k->nb[3] / es;
    const int64_t sv1 = v->nb[1] / es, sv2 = v->nb[2] / es, sv3 = v->nb[3] / es;
    const float   scale = 1.0f / sqrtf((float) BW_D);

    ggml_cuda_pool_alloc<uint4> ws(ctx.pool(), (size_t) (S * H * wave * W::CHUNK));

    const int64_t n_waves = (n_chunks + wave - 1) / wave;
    ggml_cuda_pool_alloc<float> st_buf(ctx.pool());
    if (n_waves > 1 || has_tail || n_snap < 1) {
        st_buf.alloc((size_t) BW_D * DV * H * S);
    }

    float * dst_f   = (float *) dst->data;
    float * snap0_d = dst_f + (size_t) DV * H * N;
    const float * cur_in = (const float *) st_in->data;

    for (int64_t c0 = 0; c0 < n_chunks; c0 += wave) {
        const int  n_ch   = (int) std::min<int64_t>(wave, n_chunks - c0);
        const bool last_w = c0 + n_ch >= n_chunks;
        float * cur_out = (last_w && !has_tail && n_snap >= 1) ? snap0_d : st_buf.get();

        k_gdp_wy_bf16_stage1<MODE, DV><<<dim3((unsigned) n_ch, (unsigned) H, (unsigned) S), dim3(32, 8), smem1, stream>>>(
                (const float *) q->data, (const float *) k->data, (const float *) v->data,
                (const float *) beta->data, (const float *) decay->data,
                ws.get(), H, T, t_end, c0, n_ch,
                sq1, sq2, sk1, sk2, sk3, sv1, sv2, sv3, scale);
        CUDA_CHECK(cudaGetLastError());

        k_gdp_wy_bf16_stage2<MODE, DV><<<dim3((unsigned) (DV / 16), (unsigned) H, (unsigned) S), dim3(32, 4), 0, stream>>>(
                ws.get(), (const float *) k->data, cur_in, cur_out, dst_f,
                H, T, t_end, c0, n_ch, sk1, sk2, sk3);
        CUDA_CHECK(cudaGetLastError());

        cur_in = cur_out;
    }

    if (has_tail) {
        ggml_cuda_gdp_wy_launch_tail(ctx, dst, cur_in, t_end);
    }
}

} // namespace

bool ggml_cuda_gdp_prefill_wy_bf16_try(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const int mode) {
    if (mode != 1 && mode != 2) {
        return false;
    }
    const auto & dev = ggml_cuda_info().devices[ctx.device];
    if (dev.cc < GGML_CUDA_CC_AMPERE || ggml_cuda_highest_compiled_arch(dev.cc) < GGML_CUDA_CC_AMPERE) {
        return false;
    }

    const ggml_tensor * q     = dst->src[0];
    const ggml_tensor * k     = dst->src[1];
    const ggml_tensor * v     = dst->src[2];
    const ggml_tensor * beta  = dst->src[3];
    const ggml_tensor * decay = dst->src[4];
    const ggml_tensor * st_in = dst->src[5];

    if (dst->src[6] != nullptr) {
        return false;
    }
    for (const ggml_tensor * t : {q, k, v, beta, decay, st_in, (const ggml_tensor *) dst}) {
        if (t->type != GGML_TYPE_F32) {
            return false;
        }
    }
    const int64_t DV = v->ne[0];
    if (q->ne[0] != BW_D || k->ne[0] != BW_D || k->ne[2] != BW_R || v->ne[2] != BW_R || (DV != 64 && DV != 128)) {
        return false;
    }
    if (!bw_aligned16(q, 2) || !bw_aligned16(k, 3) || !bw_aligned16(v, 3) || ((uintptr_t) dst->data & 15u) != 0u) {
        return false;
    }

    const int64_t N      = q->ne[2];
    const int64_t S      = st_in->ne[3];
    const int64_t T      = N / S;
    const int     n_snap = ggml_get_op_params_i32(dst, 0);

    // n_snap <= 1: the WY pass covers every token (a partial last chunk included) and writes the final state.
    // n_snap > 1: it stops at a chunk boundary before the snapshot window and the sequential tail takes over.
    const int64_t t_end    = n_snap <= 1 ? T : ((T - n_snap) / BW_CT) * BW_CT;
    const bool    has_tail = t_end < T;
    if (t_end < BW_CT) {
        return false;
    }
    if (has_tail && DV != 64) {
        return false; // the tail kernel is DV=64 only
    }
    if ((DV == 64 ? sizeof(bw_s1_smem<64>) : sizeof(bw_s1_smem<128>)) > dev.smpbo) {
        return false;
    }

    if (DV == 64) {
        mode == 2 ? bw_run<2, 64>(ctx, dst, t_end, has_tail) : bw_run<1, 64>(ctx, dst, t_end, has_tail);
    } else {
        mode == 2 ? bw_run<2, 128>(ctx, dst, t_end, has_tail) : bw_run<1, 128>(ctx, dst, t_end, has_tail);
    }
    return true;
}

#endif // NVIDIA CUDA
