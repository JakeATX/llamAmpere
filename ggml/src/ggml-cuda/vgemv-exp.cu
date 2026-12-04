// Grouped Ampere (sm_86+) verify-window routed-expert GEMV for IQ4_XS and Q4_K (GGML_CUDA_VGEMV_EXP=1).
// Each unique expert in the window (T = 1..8) is loaded once via warp-ballot deduplication:
//   - m == 1 routes for an expert: vectorized 16-byte-load dp4a path (loads issued before LUT/dp4a/FMA)
//   - m >= 2 routes for an expert: int8 tensor cores (mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32)
// Activations are quantized on the fly from F32 into bank-conflict-free shared memory (eliminating separate
// quantize_q8_1 launches and global activation round-trips). Zero host syncs -> CUDA graph capture safe.

#include "vgemv-exp.cuh"
#include "unary.cuh"

#include <atomic>
#include <climits>
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace {

static std::atomic<int64_t> g_vgemv_exp_launches{0};

static bool vgemv_exp_enabled() {
    static const bool enabled = [] {
        const char * env = getenv("GGML_CUDA_VGEMV_EXP");
        const bool on = (env != nullptr && atoi(env) != 0);
        if (on) {
            GGML_LOG_WARN("[VGEMV] experts: iq4_xs/q4_k grouped tc+dp4a T=1..8\n");
        }
        return on;
    }();
    return enabled;
}

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

// Non-linear 4-bit codebook bytes from ggml-common.h (kvalues_iq4nl) packed into 4 little-endian words:
//   {-127, -104, -83, -65}, {-49, -35, -22, -10}, {1, 13, 25, 38}, {53, 69, 89, 113}
static constexpr uint32_t VGEMV_IQ4NL_W0 = 0xBFAD9881u;
static constexpr uint32_t VGEMV_IQ4NL_W1 = 0xF6EADDCFu;
static constexpr uint32_t VGEMV_IQ4NL_W2 = 0x26190D01u;
static constexpr uint32_t VGEMV_IQ4NL_W3 = 0x71594535u;

static constexpr int VGEMV_EMPTY_EXPERT = -2147483647 - 1;

static __device__ __forceinline__ void vgemv_mma_s8_m16n8k32(
        int (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    GGML_UNUSED_VARS(d, a0, a1, a2, a3, b0, b1);
    NO_DEVICE_CODE;
#endif
}

// Expand 4 packed IQ4_XS bytes (8 nibbles) into two 4x int8 words:
//   .x = {lut(lo0), lut(lo1), lut(lo2), lut(lo3)} (elements 0..3)
//   .y = {lut(hi0), lut(hi1), lut(hi2), lut(hi3)} (elements 16..19)
static __device__ __forceinline__ uint2 vgemv_iq4nl_lut8(uint32_t q4) {
    const uint32_t sel = 0x32103210u | ((q4 & 0x88888888u) >> 1);
    const uint32_t l0  = __byte_perm(VGEMV_IQ4NL_W0, VGEMV_IQ4NL_W1, q4);
    const uint32_t h0  = __byte_perm(VGEMV_IQ4NL_W2, VGEMV_IQ4NL_W3, q4);
    const uint32_t t0  = __byte_perm(l0, h0, sel);
    const uint32_t l1  = __byte_perm(VGEMV_IQ4NL_W0, VGEMV_IQ4NL_W1, q4 >> 16);
    const uint32_t h1  = __byte_perm(VGEMV_IQ4NL_W2, VGEMV_IQ4NL_W3, q4 >> 16);
    const uint32_t t1  = __byte_perm(l1, h1, sel >> 16);
    return make_uint2(__byte_perm(t0, t1, 0x6420), __byte_perm(t0, t1, 0x7531));
}

// Realign a 4-lane (t = 0..3) 64-bit load of 32 contiguous bytes into two 32-bit words per lane:
//   out_lo = word t of bytes [0..15]
//   out_hi = word t of bytes [16..31]
static __device__ __forceinline__ void vgemv_realign32_4t(
        uint2 p, int g, int t, uint32_t & out_lo, uint32_t & out_hi) {
    const int base4  = g << 2;
    const int src_lo = base4 + (t >> 1);
    const int src_hi = base4 + 2 + (t >> 1);
    const uint32_t xl = __shfl_sync(0xFFFFFFFFu, p.x, src_lo);
    const uint32_t yl = __shfl_sync(0xFFFFFFFFu, p.y, src_lo);
    const uint32_t xh = __shfl_sync(0xFFFFFFFFu, p.x, src_hi);
    const uint32_t yh = __shfl_sync(0xFFFFFFFFu, p.y, src_hi);
    out_lo = (t & 1) ? yl : xl;
    out_hi = (t & 1) ? yh : xh;
}

static __device__ __forceinline__ int vgemv_iq4xs_scale(uint2 hdr, int b) {
    const uint32_t lo = (hdr.y >> (4 * b)) & 0xFu;
    const uint32_t hi = (hdr.x >> (16 + 2 * b)) & 0x3u;
    return (int)(lo | (hi << 4)) - 32;
}

static __device__ __forceinline__ float vgemv_half_lo(uint32_t word) {
    return __half2float(__ushort_as_half((uint16_t)(word & 0xFFFFu)));
}

static __device__ __forceinline__ float2 vgemv_half2_word(uint32_t word) {
    half2 h;
    memcpy(&h, &word, sizeof(h));
    return __half22float2(h);
}

static __device__ __forceinline__ int vgemv_byte(uint32_t v, int k) {
    return (int)((v >> (8 * k)) & 0xFFu);
}

// Quantize m F32 activation vectors for K slice [k_start, k_start + nb_q8*32) into SMEM.
// SMEM layout uses a 1-bit word XOR on routes c >= 4 so m16n8k32 B-fragment loads across g=0..7 hit 32 distinct banks,
// while route c == 0 stays linear for 16-byte uint4 loads on the m == 1 dp4a path.
template <int NWARPS, int MAX_M, int K_TILE_BLKS, bool NEED_SUM>
static __device__ __forceinline__ void vgemv_stage_q8_smem(
        const float * __restrict__ src1,
        const int * __restrict__ s_tok,
        const int * __restrict__ s_rk,
        int m,
        int k_start,
        int nb_q8,
        int nchannels_y,
        int64_t stride_channel_y,
        int64_t stride_col_y,
        uint32_t (&s_xq)[K_TILE_BLKS][MAX_M][8],
        float (&s_d)[K_TILE_BLKS][MAX_M],
        float * s_s_flat,
        int warp,
        int lane) {
    const int total_blks = m * nb_q8;
    for (int idx = warp; idx < total_blks; idx += NWARPS) {
        const int c   = idx / nb_q8;
        const int b   = idx - c * nb_q8;
        const int tok = s_tok[c];
        const int ch  = s_rk[c] % nchannels_y;
        const float * x_ptr = src1 + (int64_t) tok * stride_col_y + (int64_t) ch * stride_channel_y + k_start + b * 32;
        const float xi = __ldg(x_ptr + lane);

        float amax = fabsf(xi);
        amax = warp_reduce_max<32>(amax);
        const float d = amax / 127.0f;
        int qi = 0;
        if (amax > 0.0f) {
            qi = __float2int_rn(xi / d);
            qi = max(-127, min(127, qi));
        }

        const uint32_t b0 = (uint32_t)(uint8_t)(int8_t) qi;
        const uint32_t b1 = __shfl_down_sync(0xFFFFFFFFu, b0, 1);
        const uint32_t b2 = __shfl_down_sync(0xFFFFFFFFu, b0, 2);
        const uint32_t b3 = __shfl_down_sync(0xFFFFFFFFu, b0, 3);
        if ((lane & 3) == 0) {
            const uint32_t packed = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
            const int w_idx = (lane >> 2) ^ ((c & 4) ? 4 : 0);
            s_xq[b][c][w_idx] = packed;
        }

        if constexpr (NEED_SUM) {
            const int qsum = warp_reduce_sum<32>(qi);
            if (lane == 0) {
                s_d[b][c] = d;
                s_s_flat[b * MAX_M + c] = d * (float) qsum;
            }
        } else {
            GGML_UNUSED(s_s_flat);
            if (lane == 0) {
                s_d[b][c] = d;
            }
        }
    }
}

// Compute one IQ4_XS 32-weight sub-block dot product (4 packed bytes -> 8 int8 LUT -> 8 dp4a) against route 0 in SMEM.
static __device__ __forceinline__ float vgemv_iq4xs_subblk_dot_m1(
        uint32_t q0, uint32_t q1, uint32_t q2, uint32_t q3,
        uint2 hdr,
        const uint32_t (&xq)[8],
        float d8,
        int b) {
    const uint2 v0 = vgemv_iq4nl_lut8(q0);
    const uint2 v1 = vgemv_iq4nl_lut8(q1);
    const uint2 v2 = vgemv_iq4nl_lut8(q2);
    const uint2 v3 = vgemv_iq4nl_lut8(q3);

    int sumi = 0;
    sumi = ggml_cuda_dp4a((int) v0.x, (int) xq[0], sumi);
    sumi = ggml_cuda_dp4a((int) v1.x, (int) xq[1], sumi);
    sumi = ggml_cuda_dp4a((int) v2.x, (int) xq[2], sumi);
    sumi = ggml_cuda_dp4a((int) v3.x, (int) xq[3], sumi);
    sumi = ggml_cuda_dp4a((int) v0.y, (int) xq[4], sumi);
    sumi = ggml_cuda_dp4a((int) v1.y, (int) xq[5], sumi);
    sumi = ggml_cuda_dp4a((int) v2.y, (int) xq[6], sumi);
    sumi = ggml_cuda_dp4a((int) v3.y, (int) xq[7], sumi);

    const int ls = vgemv_iq4xs_scale(hdr, b);
    return (vgemv_half_lo(hdr.x) * d8) * (float)(sumi * ls);
}

// Process one IQ4_XS super-block for 16 rows (r0 = g, r1 = g + 8) against m in [2..MAX_M] columns using m16n8k32.
// Issues all weight loads (headers + 64-bit qs loads) before any LUT or tensor-core instructions.
template <int MAX_M, int K_TILE_BLKS>
static __device__ __forceinline__ void vgemv_iq4xs_sb_tc(
        const char * __restrict__ w0_sb,
        const char * __restrict__ w1_sb,
        bool v0,
        bool v1,
        int sb_local,
        int m,
        const uint32_t (&s_xq)[K_TILE_BLKS][MAX_M][8],
        const float (&s_d)[K_TILE_BLKS][MAX_M],
        int g,
        int t,
        float (&acc)[4]) {
    const uint2 h0 = v0 ? __ldg((const uint2 *) w0_sb) : make_uint2(0u, 0u);
    const uint2 h1 = v1 ? __ldg((const uint2 *) w1_sb) : make_uint2(0u, 0u);

    uint2 p0[4], p1[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        p0[j] = v0 ? __ldg((const uint2 *)(w0_sb + 8 + 32 * j) + t) : make_uint2(0u, 0u);
        p1[j] = v1 ? __ldg((const uint2 *)(w1_sb + 8 + 32 * j) + t) : make_uint2(0u, 0u);
    }

    const bool has_g  = (g < m);
    const bool has_c0 = (2 * t < m);
    const bool has_c1 = (2 * t + 1 < m);
    const int  g_idx  = has_g  ? g           : 0;
    const int  c0_idx = has_c0 ? (2 * t)     : 0;
    const int  c1_idx = has_c1 ? (2 * t + 1) : 0;
    const int  w0_idx = t ^ ((g_idx & 4) ? 4 : 0);
    const int  w1_idx = (4 + t) ^ ((g_idx & 4) ? 4 : 0);

    float sd[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        uint32_t r0_even, r0_odd, r1_even, r1_odd;
        vgemv_realign32_4t(p0[j], g, t, r0_even, r0_odd);
        vgemv_realign32_4t(p1[j], g, t, r1_even, r1_odd);

#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int b     = 2 * j + p;
            const int sb_b  = sb_local * 8 + b;
            const uint2 a_0 = vgemv_iq4nl_lut8(p == 0 ? r0_even : r0_odd);
            const uint2 a_1 = vgemv_iq4nl_lut8(p == 0 ? r1_even : r1_odd);
            const uint32_t b0 = has_g ? s_xq[sb_b][g_idx][w0_idx] : 0u;
            const uint32_t b1 = has_g ? s_xq[sb_b][g_idx][w1_idx] : 0u;

            int cc[4] = {0, 0, 0, 0};
            vgemv_mma_s8_m16n8k32(cc, a_0.x, a_1.x, a_0.y, a_1.y, b0, b1);

            const float ls0 = v0 ? (float) vgemv_iq4xs_scale(h0, b) : 0.0f;
            const float ls1 = v1 ? (float) vgemv_iq4xs_scale(h1, b) : 0.0f;
            const float d8_0 = has_c0 ? s_d[sb_b][c0_idx] : 0.0f;
            const float d8_1 = has_c1 ? s_d[sb_b][c1_idx] : 0.0f;

            sd[0] = fmaf((float) cc[0], ls0 * d8_0, sd[0]);
            sd[1] = fmaf((float) cc[1], ls0 * d8_1, sd[1]);
            sd[2] = fmaf((float) cc[2], ls1 * d8_0, sd[2]);
            sd[3] = fmaf((float) cc[3], ls1 * d8_1, sd[3]);
        }
    }

    const float d0 = v0 ? vgemv_half_lo(h0.x) : 0.0f;
    const float d1 = v1 ? vgemv_half_lo(h1.x) : 0.0f;
    acc[0] = fmaf(d0, sd[0], acc[0]);
    acc[1] = fmaf(d0, sd[1], acc[1]);
    acc[2] = fmaf(d1, sd[2], acc[2]);
    acc[3] = fmaf(d1, sd[3], acc[3]);
}

// ============================================================================
// Kernel 1: IQ4_XS routed experts (fused gate+up+GLU and standalone MUL_MAT_ID)
//   - NWARPS = 8 (256 threads/CTA), ROWS_PER_CTA = 16, K_TILE = 2048 (8 sbs)
//   - m == 1: each warp owns 2 complete rows across K (4 x 8-lane sub-groups);
//             16-byte LDG.E.128 super-block-pair loader when 16B-aligned.
//   - m >= 2: 8 warps split K super-blocks on 16-row m16n8k32 int8 tensor cores.
// ============================================================================
template <bool FUSED_GLU, int MAX_M>
__launch_bounds__(256, 2)
static __global__ void vgemv_exp_iq4xs_kernel(
        const char * __restrict__ vx_up,
        const char * __restrict__ vx_gate,
        const float * __restrict__ src1,
        const int32_t * __restrict__ ids,
        float * __restrict__ dst,
        const int nsb,
        const int nrows_x,
        const int n_ids,
        const int n_tokens,
        const int nchannels_y,
        const int ids_stride,
        const size_t stride_row_bytes,
        const size_t stride_exp_bytes,
        const int64_t stride_channel_y,
        const int64_t stride_col_y,
        const int64_t stride_channel_dst,
        const int64_t stride_col_dst,
        const ggml_glu_op glu_op,
        const float glu_limit,
        const bool aligned16) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE
    constexpr int NWARPS       = 8;
    constexpr int ROWS_PER_CTA = 16;
    constexpr int TILE_SB      = 8;
    constexpr int K_TILE_BLKS  = TILE_SB * 8; // 64 q8_1 blocks = 2048 elements

    const int lane = (int) threadIdx.x;
    const int warp = (int) threadIdx.y;
    const int tid  = warp * 32 + lane;
    const int row0 = (int) blockIdx.x * ROWS_PER_CTA;
    const int q    = (int) blockIdx.y;
    const int routes = n_ids * n_tokens;

    const int r0 = lane;
    const int r1 = lane + 32;
    const int e0 = (r0 < routes) ? ids[(r0 / n_ids) * ids_stride + (r0 % n_ids)] : VGEMV_EMPTY_EXPERT;
    const int e1 = (r1 < routes) ? ids[(r1 / n_ids) * ids_stride + (r1 % n_ids)] : VGEMV_EMPTY_EXPERT;
    const int me = __shfl_sync(0xFFFFFFFFu, (q < 32) ? e0 : e1, q & 31);
    const uint64_t mask = (uint64_t) __ballot_sync(0xFFFFFFFFu, e0 == me) |
                          ((uint64_t) __ballot_sync(0xFFFFFFFFu, e1 == me) << 32);

    if ((mask & ((1ULL << q) - 1ULL)) != 0ULL) {
        return;
    }

    if (me < 0) {
        for (int r = tid; r < ROWS_PER_CTA; r += NWARPS * 32) {
            const int row = row0 + r;
            if (row < nrows_x) {
                uint64_t rem = mask;
                while (rem != 0ULL) {
                    const int rt = __ffsll((long long) rem) - 1;
                    rem &= rem - 1ULL;
                    const int tok = rt / n_ids;
                    const int rk  = rt - tok * n_ids;
                    dst[(int64_t) rk * stride_channel_dst + (int64_t) tok * stride_col_dst + row] = 0.0f;
                }
            }
        }
        return;
    }

    __shared__ int s_tok[MAX_M];
    __shared__ int s_rk[MAX_M];
    union __align__(16) iq4xs_smem_t {
        struct {
            uint32_t xq[K_TILE_BLKS][MAX_M][8];
            float    d[K_TILE_BLKS][MAX_M];
        } act;
        struct {
            float up[NWARPS][ROWS_PER_CTA][MAX_M];
            float gate[FUSED_GLU ? NWARPS : 1][ROWS_PER_CTA][MAX_M];
        } red;
    };
    __shared__ iq4xs_smem_t smem;

    const char * w_up_exp   = vx_up + (size_t) me * stride_exp_bytes;
    [[maybe_unused]] const char * w_gate_exp = FUSED_GLU ? (vx_gate + (size_t) me * stride_exp_bytes) : nullptr;

    uint64_t left = mask;
    while (left != 0ULL) {
        int m = 0;
        uint64_t chunk_rem = left;
#pragma unroll
        for (int c = 0; c < MAX_M; ++c) {
            if (chunk_rem != 0ULL) {
                const int rt = __ffsll((long long) chunk_rem) - 1;
                chunk_rem &= chunk_rem - 1ULL;
                if (tid == 0) {
                    const int tok = rt / n_ids;
                    s_tok[c] = tok;
                    s_rk[c]  = rt - tok * n_ids;
                }
                ++m;
            }
        }
        left = chunk_rem;
        __syncthreads();

        if (m == 1) {
            // Single-token expert: each warp owns 2 complete rows across K (4 x 8-lane sub-groups).
            const int kquad = lane >> 3; // 0..3 -> super-block pair 2*kquad, 2*kquad+1
            const int l8    = lane & 7;  // 0..7 -> sub-block b inside each super-block
            const int r_base = row0 + warp * 2;

            float acc_u[2] = {0.0f, 0.0f};
            [[maybe_unused]] float acc_g[2] = {0.0f, 0.0f};

            for (int sb0 = 0; sb0 < nsb; sb0 += TILE_SB) {
                const int sb_here = min(TILE_SB, nsb - sb0);
                vgemv_stage_q8_smem<NWARPS, MAX_M, K_TILE_BLKS, false>(
                        src1, s_tok, s_rk, 1, sb0 * 256, sb_here * 8,
                        nchannels_y, stride_channel_y, stride_col_y,
                        smem.act.xq, smem.act.d, nullptr, warp, lane);
                __syncthreads();

                const int sb_a = 2 * kquad;
                const int sb_b = sb_a + 1;
                const bool has_a    = (sb_a < sb_here);
                const bool has_pair = (sb_b < sb_here);

#pragma unroll
                for (int ri = 0; ri < 2; ++ri) {
                    const int row = r_base + ri;
                    const bool valid_row = (row < nrows_x);
                    const char * rp_u = w_up_exp + (size_t) row * stride_row_bytes;
                    [[maybe_unused]] const char * rp_g = FUSED_GLU ? (w_gate_exp + (size_t) row * stride_row_bytes) : nullptr;

                    if (aligned16 && has_pair) {
                        const uint4 * p16_u = (const uint4 *)(rp_u + (size_t)(sb0 + sb_a) * 136u);
                        const uint4 u_u  = valid_row ? __ldg(p16_u + l8)     : make_uint4(0u, 0u, 0u, 0u);
                        const uint4 v_u  = valid_row ? __ldg(p16_u + 9 + l8) : make_uint4(0u, 0u, 0u, 0u);
                        const uint4 u8_u = (valid_row && l8 == 7) ? __ldg(p16_u + 8) : make_uint4(0u, 0u, 0u, 0u);

                        [[maybe_unused]] uint4 u_g = make_uint4(0u, 0u, 0u, 0u);
                        [[maybe_unused]] uint4 v_g = make_uint4(0u, 0u, 0u, 0u);
                        [[maybe_unused]] uint4 u8_g = make_uint4(0u, 0u, 0u, 0u);
                        if constexpr (FUSED_GLU) {
                            const uint4 * p16_g = (const uint4 *)(rp_g + (size_t)(sb0 + sb_a) * 136u);
                            u_g  = valid_row ? __ldg(p16_g + l8)     : make_uint4(0u, 0u, 0u, 0u);
                            v_g  = valid_row ? __ldg(p16_g + 9 + l8) : make_uint4(0u, 0u, 0u, 0u);
                            u8_g = (valid_row && l8 == 7) ? __ldg(p16_g + 8) : make_uint4(0u, 0u, 0u, 0u);
                        }

                        // Load SMEM activations for sb_a and sb_b once and share across up + gate.
                        const int blk_a = sb_a * 8 + l8;
                        const int blk_b = sb_b * 8 + l8;
                        uint32_t xqa[8], xqb[8];
                        {
                            const uint4 x0 = *(const uint4 *) &smem.act.xq[blk_a][0][0];
                            const uint4 x1 = *(const uint4 *) &smem.act.xq[blk_a][0][4];
                            xqa[0] = x0.x; xqa[1] = x0.y; xqa[2] = x0.z; xqa[3] = x0.w;
                            xqa[4] = x1.x; xqa[5] = x1.y; xqa[6] = x1.z; xqa[7] = x1.w;
                        }
                        {
                            const uint4 x0 = *(const uint4 *) &smem.act.xq[blk_b][0][0];
                            const uint4 x1 = *(const uint4 *) &smem.act.xq[blk_b][0][4];
                            xqb[0] = x0.x; xqb[1] = x0.y; xqb[2] = x0.z; xqb[3] = x0.w;
                            xqb[4] = x1.x; xqb[5] = x1.y; xqb[6] = x1.z; xqb[7] = x1.w;
                        }
                        const float da = smem.act.d[blk_a][0];
                        const float db = smem.act.d[blk_b][0];

                        // Realign up pair via 8-lane sub-group shuffle (uniform across all 8 lanes of kquad).
                        const uint32_t sub_mask = 0xFFu << (kquad * 8);
                        const uint32_t nx_u = __shfl_down_sync(sub_mask, u_u.x, 1, 8);
                        const uint32_t ny_u = __shfl_down_sync(sub_mask, u_u.y, 1, 8);
                        const uint2 h0_u = make_uint2(__shfl_sync(sub_mask, u_u.x, 0, 8),
                                                      __shfl_sync(sub_mask, u_u.y, 0, 8));
                        const uint2 h1_u = make_uint2(__shfl_sync(sub_mask, u8_u.z, 7, 8),
                                                      __shfl_sync(sub_mask, u8_u.w, 7, 8));
                        if (valid_row) {
                            acc_u[ri] += vgemv_iq4xs_subblk_dot_m1(
                                    u_u.z, u_u.w, (l8 == 7) ? u8_u.x : nx_u, (l8 == 7) ? u8_u.y : ny_u,
                                    h0_u, xqa, da, l8);
                            acc_u[ri] += vgemv_iq4xs_subblk_dot_m1(
                                    v_u.x, v_u.y, v_u.z, v_u.w,
                                    h1_u, xqb, db, l8);
                        }

                        if constexpr (FUSED_GLU) {
                            const uint32_t nx_g = __shfl_down_sync(sub_mask, u_g.x, 1, 8);
                            const uint32_t ny_g = __shfl_down_sync(sub_mask, u_g.y, 1, 8);
                            const uint2 h0_g = make_uint2(__shfl_sync(sub_mask, u_g.x, 0, 8),
                                                          __shfl_sync(sub_mask, u_g.y, 0, 8));
                            const uint2 h1_g = make_uint2(__shfl_sync(sub_mask, u8_g.z, 7, 8),
                                                          __shfl_sync(sub_mask, u8_g.w, 7, 8));
                            if (valid_row) {
                                acc_g[ri] += vgemv_iq4xs_subblk_dot_m1(
                                        u_g.z, u_g.w, (l8 == 7) ? u8_g.x : nx_g, (l8 == 7) ? u8_g.y : ny_g,
                                        h0_g, xqa, da, l8);
                                acc_g[ri] += vgemv_iq4xs_subblk_dot_m1(
                                        v_g.x, v_g.y, v_g.z, v_g.w,
                                        h1_g, xqb, db, l8);
                            }
                        }
                    } else if (valid_row && has_a) {
                        // General 8-byte-aligned fallback (odd nsb tail or 8B-only aligned tensor).
                        const int sbs = has_pair ? 2 : 1;
                        for (int p = 0; p < sbs; ++p) {
                            const int sb_loc = sb_a + p;
                            const char * bu = rp_u + (size_t)(sb0 + sb_loc) * 136u;
                            const uint2 hu  = __ldg((const uint2 *) bu);
                            const uint2 q0u = __ldg((const uint2 *)(bu + 8) + 2 * l8);
                            const uint2 q1u = __ldg((const uint2 *)(bu + 8) + 2 * l8 + 1);

                            [[maybe_unused]] uint2 hg = make_uint2(0u, 0u);
                            [[maybe_unused]] uint2 q0g = make_uint2(0u, 0u);
                            [[maybe_unused]] uint2 q1g = make_uint2(0u, 0u);
                            if constexpr (FUSED_GLU) {
                                const char * bg = rp_g + (size_t)(sb0 + sb_loc) * 136u;
                                hg  = __ldg((const uint2 *) bg);
                                q0g = __ldg((const uint2 *)(bg + 8) + 2 * l8);
                                q1g = __ldg((const uint2 *)(bg + 8) + 2 * l8 + 1);
                            }

                            const int blk_idx = sb_loc * 8 + l8;
                            uint32_t xq[8];
                            const uint4 x0 = *(const uint4 *) &smem.act.xq[blk_idx][0][0];
                            const uint4 x1 = *(const uint4 *) &smem.act.xq[blk_idx][0][4];
                            xq[0] = x0.x; xq[1] = x0.y; xq[2] = x0.z; xq[3] = x0.w;
                            xq[4] = x1.x; xq[5] = x1.y; xq[6] = x1.z; xq[7] = x1.w;
                            const float d8 = smem.act.d[blk_idx][0];

                            acc_u[ri] += vgemv_iq4xs_subblk_dot_m1(q0u.x, q0u.y, q1u.x, q1u.y, hu, xq, d8, l8);
                            if constexpr (FUSED_GLU) {
                                acc_g[ri] += vgemv_iq4xs_subblk_dot_m1(q0g.x, q0g.y, q1g.x, q1g.y, hg, xq, d8, l8);
                            }
                        }
                    }
                }

                if (sb0 + TILE_SB < nsb) {
                    __syncthreads();
                }
            }

            const int tok0 = s_tok[0];
            const int rk0  = s_rk[0];
            float * out_ptr = dst + (int64_t) rk0 * stride_channel_dst + (int64_t) tok0 * stride_col_dst;
#pragma unroll
            for (int ri = 0; ri < 2; ++ri) {
                const float su = warp_reduce_sum<32>(acc_u[ri]);
                const float sg = FUSED_GLU ? warp_reduce_sum<32>(acc_g[ri]) : 0.0f;
                const int row = r_base + ri;
                if (lane == 0 && row < nrows_x) {
                    out_ptr[row] = FUSED_GLU ? ggml_cuda_op_glu_single(glu_op, sg, su, glu_limit) : su;
                }
            }
        } else {
            if constexpr (MAX_M > 1) {
                // Multi-token shared expert (m in [2..MAX_M]): 8 warps split K super-blocks using m16n8k32 INT8 TC.
                const int g = lane >> 2; // 0..7
                const int t = lane & 3;  // 0..3
                const bool v0 = (row0 + g)     < nrows_x;
                const bool v1 = (row0 + g + 8) < nrows_x;

                const char * wu0 = w_up_exp + (size_t)(row0 + g)     * stride_row_bytes;
                const char * wu1 = w_up_exp + (size_t)(row0 + g + 8) * stride_row_bytes;
                [[maybe_unused]] const char * wg0 = FUSED_GLU ? (w_gate_exp + (size_t)(row0 + g)     * stride_row_bytes) : nullptr;
                [[maybe_unused]] const char * wg1 = FUSED_GLU ? (w_gate_exp + (size_t)(row0 + g + 8) * stride_row_bytes) : nullptr;

                float acc_u[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                [[maybe_unused]] float acc_g[4] = {0.0f, 0.0f, 0.0f, 0.0f};

                for (int sb0 = 0; sb0 < nsb; sb0 += TILE_SB) {
                    const int sb_here = min(TILE_SB, nsb - sb0);
                    vgemv_stage_q8_smem<NWARPS, MAX_M, K_TILE_BLKS, false>(
                            src1, s_tok, s_rk, m, sb0 * 256, sb_here * 8,
                            nchannels_y, stride_channel_y, stride_col_y,
                            smem.act.xq, smem.act.d, nullptr, warp, lane);
                    __syncthreads();

                    if (warp < sb_here) {
                        const size_t sb_off = (size_t)(sb0 + warp) * 136u;
                        vgemv_iq4xs_sb_tc<MAX_M, K_TILE_BLKS>(
                                wu0 + sb_off, wu1 + sb_off, v0, v1, warp, m,
                                smem.act.xq, smem.act.d, g, t, acc_u);
                        if constexpr (FUSED_GLU) {
                            vgemv_iq4xs_sb_tc<MAX_M, K_TILE_BLKS>(
                                    wg0 + sb_off, wg1 + sb_off, v0, v1, warp, m,
                                    smem.act.xq, smem.act.d, g, t, acc_g);
                        }
                    }

                    if (sb0 + TILE_SB < nsb) {
                        __syncthreads();
                    }
                }

                // Activation SMEM is dead; reuse unioned SMEM for 8-warp reduction.
                __syncthreads();
                if (2 * t < m) {
                    smem.red.up[warp][g][2 * t]     = acc_u[0];
                    smem.red.up[warp][g + 8][2 * t] = acc_u[2];
                    if constexpr (FUSED_GLU) {
                        smem.red.gate[warp][g][2 * t]     = acc_g[0];
                        smem.red.gate[warp][g + 8][2 * t] = acc_g[2];
                    }
                }
                if (2 * t + 1 < m) {
                    smem.red.up[warp][g][2 * t + 1]     = acc_u[1];
                    smem.red.up[warp][g + 8][2 * t + 1] = acc_u[3];
                    if constexpr (FUSED_GLU) {
                        smem.red.gate[warp][g][2 * t + 1]     = acc_g[1];
                        smem.red.gate[warp][g + 8][2 * t + 1] = acc_g[3];
                    }
                }
                __syncthreads();

                const int total_out = ROWS_PER_CTA * m;
                for (int idx = tid; idx < total_out; idx += NWARPS * 32) {
                    const int r   = idx / m;
                    const int c   = idx - r * m;
                    const int row = row0 + r;
                    if (row < nrows_x) {
                        float su = 0.0f;
                        float sg = 0.0f;
#pragma unroll
                        for (int w = 0; w < NWARPS; ++w) {
                            su += smem.red.up[w][r][c];
                            if constexpr (FUSED_GLU) {
                                sg += smem.red.gate[w][r][c];
                            }
                        }
                        const float val = FUSED_GLU ? ggml_cuda_op_glu_single(glu_op, sg, su, glu_limit) : su;
                        dst[(int64_t) s_rk[c] * stride_channel_dst + (int64_t) s_tok[c] * stride_col_dst + row] = val;
                    }
                }
            }
        }

        if (left != 0ULL) {
            __syncthreads();
        }
    }
#else
    GGML_UNUSED_VARS(vx_up, vx_gate, src1, ids, dst, nsb, nrows_x, n_ids, n_tokens, nchannels_y, ids_stride,
                     stride_row_bytes, stride_exp_bytes, stride_channel_y, stride_col_y,
                     stride_channel_dst, stride_col_dst, glu_op, glu_limit, aligned16);
    NO_DEVICE_CODE;
#endif
}

// Compute one Q4_K super-block contribution for route 0 in SMEM on a 16-lane sub-warp (kh = 0..1, l8 = 0..7).
// hdr and qv were loaded via 16-byte LDG.E.128 prior to entering.
template <int MAX_M, int K_TILE_BLKS>
static __device__ __forceinline__ float vgemv_q4k_sb_dp4a_m1(
        uint4 hdr,
        uint4 qv,
        bool valid_sb,
        int kh,
        int l8,
        const uint32_t (&s_xq)[K_TILE_BLKS][MAX_M][8],
        const float (&s_d)[K_TILE_BLKS][MAX_M],
        const float (&s_s)[K_TILE_BLKS][MAX_M]) {
    const int j    = l8 >> 1; // 0..3 -> sub-block pair (2*j, 2*j + 1)
    const int half = l8 & 1;  // 0: elements 0..15, 1: elements 16..31
    const int b_lo = kh * 8 + 2 * j;
    const int b_hi = b_lo + 1;

    uint4 x_lo = make_uint4(0u, 0u, 0u, 0u);
    uint4 x_hi = make_uint4(0u, 0u, 0u, 0u);
    if (valid_sb) {
        x_lo = *(const uint4 *) &s_xq[b_lo][0][half * 4];
        x_hi = *(const uint4 *) &s_xq[b_hi][0][half * 4];
    }

    int sum_lo = 0;
    int sum_hi = 0;
    sum_lo = ggml_cuda_dp4a((int)(qv.x & 0x0F0F0F0Fu), (int) x_lo.x, sum_lo);
    sum_lo = ggml_cuda_dp4a((int)(qv.y & 0x0F0F0F0Fu), (int) x_lo.y, sum_lo);
    sum_lo = ggml_cuda_dp4a((int)(qv.z & 0x0F0F0F0Fu), (int) x_lo.z, sum_lo);
    sum_lo = ggml_cuda_dp4a((int)(qv.w & 0x0F0F0F0Fu), (int) x_lo.w, sum_lo);

    sum_hi = ggml_cuda_dp4a((int)((qv.x >> 4) & 0x0F0F0F0Fu), (int) x_hi.x, sum_hi);
    sum_hi = ggml_cuda_dp4a((int)((qv.y >> 4) & 0x0F0F0F0Fu), (int) x_hi.y, sum_hi);
    sum_hi = ggml_cuda_dp4a((int)((qv.z >> 4) & 0x0F0F0F0Fu), (int) x_hi.z, sum_hi);
    sum_hi = ggml_cuda_dp4a((int)((qv.w >> 4) & 0x0F0F0F0Fu), (int) x_hi.w, sum_hi);

    // Exact 32-element sub-block integer sum across half=0 and half=1 (warp-converged).
    sum_lo += __shfl_xor_sync(0xFFFFFFFFu, sum_lo, 1);
    sum_hi += __shfl_xor_sync(0xFFFFFFFFu, sum_hi, 1);

    if (half == 0 && valid_sb) {
        const uint32_t u0 = hdr.y, u1 = hdr.z, u2 = hdr.w;
        const uint32_t sc_w = (j < 2) ? (u0 & 0x3F3F3F3Fu) : ((u2 & 0x0F0F0F0Fu) | ((u0 >> 2) & 0x30303030u));
        const uint32_t mn_w = (j < 2) ? (u1 & 0x3F3F3F3Fu) : (((u2 >> 4) & 0x0F0F0F0Fu) | ((u1 >> 2) & 0x30303030u));
        const int sh = (j & 1) * 16;
        const float sc_lo = (float)((sc_w >> sh) & 0xFFu);
        const float sc_hi = (float)((sc_w >> (sh + 8)) & 0xFFu);
        const float mn_lo = (float)((mn_w >> sh) & 0xFFu);
        const float mn_hi = (float)((mn_w >> (sh + 8)) & 0xFFu);

        const float2 dm = vgemv_half2_word(hdr.x);
        const float prod_d = (float) sum_lo * (sc_lo * s_d[b_lo][0]) +
                             (float) sum_hi * (sc_hi * s_d[b_hi][0]);
        const float prod_m = mn_lo * s_s[b_lo][0] + mn_hi * s_s[b_hi][0];
        return dm.x * prod_d - dm.y * prod_m;
    }
    return 0.0f;
}

// Process one Q4_K super-block for 16 rows (r0 = g, r1 = g + 8) against m in [2..MAX_M] columns using m16n8k32.
// Issues all weight loads (16-byte headers + 64-bit qs loads) before any unpack or tensor-core instructions.
template <int MAX_M, int K_TILE_BLKS>
static __device__ __forceinline__ void vgemv_q4k_sb_tc(
        const char * __restrict__ w0_sb,
        const char * __restrict__ w1_sb,
        bool v0,
        bool v1,
        int sb_local,
        int m,
        const uint32_t (&s_xq)[K_TILE_BLKS][MAX_M][8],
        const float (&s_d)[K_TILE_BLKS][MAX_M],
        const float (&s_s)[K_TILE_BLKS][MAX_M],
        int g,
        int t,
        float (&acc)[4]) {
    const uint4 h0 = v0 ? __ldg((const uint4 *) w0_sb) : make_uint4(0u, 0u, 0u, 0u);
    const uint4 h1 = v1 ? __ldg((const uint4 *) w1_sb) : make_uint4(0u, 0u, 0u, 0u);

    uint2 p0[4], p1[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        p0[j] = v0 ? __ldg((const uint2 *)(w0_sb + 16 + 32 * j) + t) : make_uint2(0u, 0u);
        p1[j] = v1 ? __ldg((const uint2 *)(w1_sb + 16 + 32 * j) + t) : make_uint2(0u, 0u);
    }

    const uint32_t sc0_lo = h0.y & 0x3F3F3F3Fu;
    const uint32_t mn0_lo = h0.z & 0x3F3F3F3Fu;
    const uint32_t sc0_hi = (h0.w & 0x0F0F0F0Fu) | ((h0.y >> 2) & 0x30303030u);
    const uint32_t mn0_hi = ((h0.w >> 4) & 0x0F0F0F0Fu) | ((h0.z >> 2) & 0x30303030u);

    const uint32_t sc1_lo = h1.y & 0x3F3F3F3Fu;
    const uint32_t mn1_lo = h1.z & 0x3F3F3F3Fu;
    const uint32_t sc1_hi = (h1.w & 0x0F0F0F0Fu) | ((h1.y >> 2) & 0x30303030u);
    const uint32_t mn1_hi = ((h1.w >> 4) & 0x0F0F0F0Fu) | ((h1.z >> 2) & 0x30303030u);

    const bool has_g  = (g < m);
    const bool has_c0 = (2 * t < m);
    const bool has_c1 = (2 * t + 1 < m);
    const int  g_idx  = has_g  ? g           : 0;
    const int  c0_idx = has_c0 ? (2 * t)     : 0;
    const int  c1_idx = has_c1 ? (2 * t + 1) : 0;
    const int  w0_idx = t ^ ((g_idx & 4) ? 4 : 0);
    const int  w1_idx = (4 + t) ^ ((g_idx & 4) ? 4 : 0);

    float sd[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float sm[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        uint32_t r0_lo, r0_hi, r1_lo, r1_hi;
        vgemv_realign32_4t(p0[j], g, t, r0_lo, r0_hi);
        vgemv_realign32_4t(p1[j], g, t, r1_lo, r1_hi);

#pragma unroll
        for (int hi = 0; hi < 2; ++hi) {
            const int b    = 2 * j + hi;
            const int sb_b = sb_local * 8 + b;
            const int sh   = 4 * hi;

            const uint32_t a0 = (r0_lo >> sh) & 0x0F0F0F0Fu;
            const uint32_t a2 = (r0_hi >> sh) & 0x0F0F0F0Fu;
            const uint32_t a1 = (r1_lo >> sh) & 0x0F0F0F0Fu;
            const uint32_t a3 = (r1_hi >> sh) & 0x0F0F0F0Fu;

            const uint32_t b0 = has_g ? s_xq[sb_b][g_idx][w0_idx] : 0u;
            const uint32_t b1 = has_g ? s_xq[sb_b][g_idx][w1_idx] : 0u;

            int cc[4] = {0, 0, 0, 0};
            vgemv_mma_s8_m16n8k32(cc, a0, a1, a2, a3, b0, b1);

            const float sc0 = (float) vgemv_byte(b < 4 ? sc0_lo : sc0_hi, b & 3);
            const float mn0 = (float) vgemv_byte(b < 4 ? mn0_lo : mn0_hi, b & 3);
            const float sc1 = (float) vgemv_byte(b < 4 ? sc1_lo : sc1_hi, b & 3);
            const float mn1 = (float) vgemv_byte(b < 4 ? mn1_lo : mn1_hi, b & 3);

            const float d8_0 = has_c0 ? s_d[sb_b][c0_idx] : 0.0f;
            const float d8_1 = has_c1 ? s_d[sb_b][c1_idx] : 0.0f;
            const float s8_0 = has_c0 ? s_s[sb_b][c0_idx] : 0.0f;
            const float s8_1 = has_c1 ? s_s[sb_b][c1_idx] : 0.0f;

            sd[0] = fmaf((float) cc[0], sc0 * d8_0, sd[0]);
            sd[1] = fmaf((float) cc[1], sc0 * d8_1, sd[1]);
            sd[2] = fmaf((float) cc[2], sc1 * d8_0, sd[2]);
            sd[3] = fmaf((float) cc[3], sc1 * d8_1, sd[3]);

            sm[0] = fmaf(mn0, s8_0, sm[0]);
            sm[1] = fmaf(mn0, s8_1, sm[1]);
            sm[2] = fmaf(mn1, s8_0, sm[2]);
            sm[3] = fmaf(mn1, s8_1, sm[3]);
        }
    }

    const float2 dm0 = v0 ? vgemv_half2_word(h0.x) : make_float2(0.0f, 0.0f);
    const float2 dm1 = v1 ? vgemv_half2_word(h1.x) : make_float2(0.0f, 0.0f);
    acc[0] += dm0.x * sd[0] - dm0.y * sm[0];
    acc[1] += dm0.x * sd[1] - dm0.y * sm[1];
    acc[2] += dm1.x * sd[2] - dm1.y * sm[2];
    acc[3] += dm1.x * sd[3] - dm1.y * sm[3];
}

// ============================================================================
// Kernel 2: Q4_K routed experts (down projection and general MUL_MAT_ID)
//   - NWARPS = 4 (128 threads/CTA), ROWS_PER_CTA = 32, K_TILE = 512 (2 sbs)
//   - m == 1: each warp owns 8 rows (16 lanes/row -> 2 rows/iter x 4 iters,
//             prefetched 2 rows per sub-warp via 16-byte LDG.E.128 before dp4a).
//   - m >= 2: 2 x 16-row tiles x 2 K-warps using m16n8k32 int8 tensor cores.
// ============================================================================
template <bool FUSED_GLU, int MAX_M>
__launch_bounds__(128, 4)
static __global__ void vgemv_exp_q4k_kernel(
        const char * __restrict__ vx_up,
        const char * __restrict__ vx_gate,
        const float * __restrict__ src1,
        const int32_t * __restrict__ ids,
        float * __restrict__ dst,
        const int nsb,
        const int nrows_x,
        const int n_ids,
        const int n_tokens,
        const int nchannels_y,
        const int ids_stride,
        const size_t stride_row_bytes,
        const size_t stride_exp_bytes,
        const int64_t stride_channel_y,
        const int64_t stride_col_y,
        const int64_t stride_channel_dst,
        const int64_t stride_col_dst,
        const ggml_glu_op glu_op,
        const float glu_limit) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE
    constexpr int NWARPS       = 4;
    constexpr int ROWS_PER_CTA = 32;
    constexpr int TILE_SB      = 2;
    constexpr int K_TILE_BLKS  = TILE_SB * 8; // 16 q8_1 blocks = 512 elements

    const int lane   = (int) threadIdx.x;
    const int warp   = (int) threadIdx.y;
    const int tid    = warp * 32 + lane;
    const int row0   = (int) blockIdx.x * ROWS_PER_CTA;
    const int q      = (int) blockIdx.y;
    const int routes = n_ids * n_tokens;

    const int r0 = lane;
    const int r1 = lane + 32;
    const int e0 = (r0 < routes) ? ids[(r0 / n_ids) * ids_stride + (r0 % n_ids)] : VGEMV_EMPTY_EXPERT;
    const int e1 = (r1 < routes) ? ids[(r1 / n_ids) * ids_stride + (r1 % n_ids)] : VGEMV_EMPTY_EXPERT;
    const int me = __shfl_sync(0xFFFFFFFFu, (q < 32) ? e0 : e1, q & 31);
    const uint64_t mask = (uint64_t) __ballot_sync(0xFFFFFFFFu, e0 == me) |
                          ((uint64_t) __ballot_sync(0xFFFFFFFFu, e1 == me) << 32);

    if ((mask & ((1ULL << q) - 1ULL)) != 0ULL) {
        return;
    }

    if (me < 0) {
        for (int r = tid; r < ROWS_PER_CTA; r += NWARPS * 32) {
            const int row = row0 + r;
            if (row < nrows_x) {
                uint64_t rem = mask;
                while (rem != 0ULL) {
                    const int rt = __ffsll((long long) rem) - 1;
                    rem &= rem - 1ULL;
                    const int tok = rt / n_ids;
                    const int rk  = rt - tok * n_ids;
                    dst[(int64_t) rk * stride_channel_dst + (int64_t) tok * stride_col_dst + row] = 0.0f;
                }
            }
        }
        return;
    }

    __shared__ int s_tok[MAX_M];
    __shared__ int s_rk[MAX_M];
    union __align__(16) q4k_smem_t {
        struct {
            uint32_t xq[K_TILE_BLKS][MAX_M][8];
            float    d[K_TILE_BLKS][MAX_M];
            float    s[K_TILE_BLKS][MAX_M];
        } act;
        struct {
            float up[2][ROWS_PER_CTA][MAX_M];
            float gate[FUSED_GLU ? 2 : 1][ROWS_PER_CTA][MAX_M];
        } red;
    };
    __shared__ q4k_smem_t smem;

    const char * w_up_exp   = vx_up + (size_t) me * stride_exp_bytes;
    [[maybe_unused]] const char * w_gate_exp = FUSED_GLU ? (vx_gate + (size_t) me * stride_exp_bytes) : nullptr;

    uint64_t left = mask;
    while (left != 0ULL) {
        int m = 0;
        uint64_t chunk_rem = left;
#pragma unroll
        for (int c = 0; c < MAX_M; ++c) {
            if (chunk_rem != 0ULL) {
                const int rt = __ffsll((long long) chunk_rem) - 1;
                chunk_rem &= chunk_rem - 1ULL;
                if (tid == 0) {
                    const int tok = rt / n_ids;
                    s_tok[c] = tok;
                    s_rk[c]  = rt - tok * n_ids;
                }
                ++m;
            }
        }
        left = chunk_rem;
        __syncthreads();

        if (m == 1) {
            // Single-token expert: 16 lanes/row (kh = 0..1 super-blocks, l8 = 0..7 16-byte chunks),
            // 2 rows simultaneously per warp x 4 steps = 8 rows/warp (32 rows/CTA).
            const int r_sub = lane >> 4;        // 0 or 1
            const int kh    = (lane >> 3) & 1;  // 0 or 1
            const int l8    = lane & 7;         // 0..7
            const int r_base = row0 + warp * 8 + r_sub;

            float acc_u[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            [[maybe_unused]] float acc_g[4] = {0.0f, 0.0f, 0.0f, 0.0f};

            for (int sb0 = 0; sb0 < nsb; sb0 += TILE_SB) {
                const int sb_here = min(TILE_SB, nsb - sb0);
                vgemv_stage_q8_smem<NWARPS, MAX_M, K_TILE_BLKS, true>(
                        src1, s_tok, s_rk, 1, sb0 * 256, sb_here * 8,
                        nchannels_y, stride_channel_y, stride_col_y,
                        smem.act.xq, smem.act.d, &smem.act.s[0][0], warp, lane);
                __syncthreads();

                const bool has_sb = (kh < sb_here);

                if constexpr (!FUSED_GLU) {
                    // Issue 16-byte loads for 2 rows per sub-warp (4 LDG.E.128) before dp4a.
#pragma unroll
                    for (int pair = 0; pair < 2; ++pair) {
                        const int i0 = 2 * pair;
                        const int i1 = i0 + 1;
                        const int row_a = r_base + i0 * 2;
                        const int row_b = r_base + i1 * 2;
                        const bool va = has_sb && (row_a < nrows_x);
                        const bool vb = has_sb && (row_b < nrows_x);

                        const char * ba = w_up_exp + (size_t) row_a * stride_row_bytes + (size_t)(sb0 + kh) * 144u;
                        const char * bb = w_up_exp + (size_t) row_b * stride_row_bytes + (size_t)(sb0 + kh) * 144u;

                        const uint4 ha = va ? __ldg((const uint4 *) ba) : make_uint4(0u, 0u, 0u, 0u);
                        const uint4 qa = va ? __ldg((const uint4 *)(ba + 16) + l8) : make_uint4(0u, 0u, 0u, 0u);
                        const uint4 hb = vb ? __ldg((const uint4 *) bb) : make_uint4(0u, 0u, 0u, 0u);
                        const uint4 qb = vb ? __ldg((const uint4 *)(bb + 16) + l8) : make_uint4(0u, 0u, 0u, 0u);

                        acc_u[i0] += vgemv_q4k_sb_dp4a_m1<MAX_M, K_TILE_BLKS>(
                                ha, qa, va, kh, l8, smem.act.xq, smem.act.d, smem.act.s);
                        acc_u[i1] += vgemv_q4k_sb_dp4a_m1<MAX_M, K_TILE_BLKS>(
                                hb, qb, vb, kh, l8, smem.act.xq, smem.act.d, smem.act.s);
                    }
                } else {
                    // Fused gate+up: issue up + gate 16-byte loads (4 LDG.E.128) for each row before dp4a.
#pragma unroll
                    for (int ri = 0; ri < 4; ++ri) {
                        const int row = r_base + ri * 2;
                        const bool vr = has_sb && (row < nrows_x);
                        const char * bu = w_up_exp   + (size_t) row * stride_row_bytes + (size_t)(sb0 + kh) * 144u;
                        const char * bg = w_gate_exp + (size_t) row * stride_row_bytes + (size_t)(sb0 + kh) * 144u;

                        const uint4 hu = vr ? __ldg((const uint4 *) bu) : make_uint4(0u, 0u, 0u, 0u);
                        const uint4 qu = vr ? __ldg((const uint4 *)(bu + 16) + l8) : make_uint4(0u, 0u, 0u, 0u);
                        const uint4 hg = vr ? __ldg((const uint4 *) bg) : make_uint4(0u, 0u, 0u, 0u);
                        const uint4 qg = vr ? __ldg((const uint4 *)(bg + 16) + l8) : make_uint4(0u, 0u, 0u, 0u);

                        acc_u[ri] += vgemv_q4k_sb_dp4a_m1<MAX_M, K_TILE_BLKS>(
                                hu, qu, vr, kh, l8, smem.act.xq, smem.act.d, smem.act.s);
                        acc_g[ri] += vgemv_q4k_sb_dp4a_m1<MAX_M, K_TILE_BLKS>(
                                hg, qg, vr, kh, l8, smem.act.xq, smem.act.d, smem.act.s);
                    }
                }

                if (sb0 + TILE_SB < nsb) {
                    __syncthreads();
                }
            }

            const int tok0 = s_tok[0];
            const int rk0  = s_rk[0];
            float * out_ptr = dst + (int64_t) rk0 * stride_channel_dst + (int64_t) tok0 * stride_col_dst;
#pragma unroll
            for (int ri = 0; ri < 4; ++ri) {
                float su = acc_u[ri];
                su += __shfl_xor_sync(0xFFFFFFFFu, su, 2);
                su += __shfl_xor_sync(0xFFFFFFFFu, su, 4);
                su += __shfl_xor_sync(0xFFFFFFFFu, su, 8);
                float sg = 0.0f;
                if constexpr (FUSED_GLU) {
                    sg = acc_g[ri];
                    sg += __shfl_xor_sync(0xFFFFFFFFu, sg, 2);
                    sg += __shfl_xor_sync(0xFFFFFFFFu, sg, 4);
                    sg += __shfl_xor_sync(0xFFFFFFFFu, sg, 8);
                }
                const int row = r_base + ri * 2;
                if ((lane & 15) == 0 && row < nrows_x) {
                    out_ptr[row] = FUSED_GLU ? ggml_cuda_op_glu_single(glu_op, sg, su, glu_limit) : su;
                }
            }
        } else {
            if constexpr (MAX_M > 1) {
                // Multi-token shared expert (m in [2..MAX_M]): 2 x 16-row tiles x 2 K-warps on m16n8k32 INT8 TC.
                const int tile     = warp >> 1; // 0 or 1
                const int kw       = warp & 1;  // 0 or 1
                const int g        = lane >> 2; // 0..7
                const int t        = lane & 3;  // 0..3
                const int row_tile = row0 + tile * 16;
                const bool v0      = (row_tile + g)     < nrows_x;
                const bool v1      = (row_tile + g + 8) < nrows_x;

                const char * wu0 = w_up_exp + (size_t)(row_tile + g)     * stride_row_bytes;
                const char * wu1 = w_up_exp + (size_t)(row_tile + g + 8) * stride_row_bytes;
                [[maybe_unused]] const char * wg0 = FUSED_GLU ? (w_gate_exp + (size_t)(row_tile + g)     * stride_row_bytes) : nullptr;
                [[maybe_unused]] const char * wg1 = FUSED_GLU ? (w_gate_exp + (size_t)(row_tile + g + 8) * stride_row_bytes) : nullptr;

                float acc_u[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                [[maybe_unused]] float acc_g[4] = {0.0f, 0.0f, 0.0f, 0.0f};

                for (int sb0 = 0; sb0 < nsb; sb0 += TILE_SB) {
                    const int sb_here = min(TILE_SB, nsb - sb0);
                    vgemv_stage_q8_smem<NWARPS, MAX_M, K_TILE_BLKS, true>(
                            src1, s_tok, s_rk, m, sb0 * 256, sb_here * 8,
                            nchannels_y, stride_channel_y, stride_col_y,
                            smem.act.xq, smem.act.d, &smem.act.s[0][0], warp, lane);
                    __syncthreads();

                    if (kw < sb_here) {
                        const size_t sb_off = (size_t)(sb0 + kw) * 144u;
                        vgemv_q4k_sb_tc<MAX_M, K_TILE_BLKS>(
                                wu0 + sb_off, wu1 + sb_off, v0, v1, kw, m,
                                smem.act.xq, smem.act.d, smem.act.s, g, t, acc_u);
                        if constexpr (FUSED_GLU) {
                            vgemv_q4k_sb_tc<MAX_M, K_TILE_BLKS>(
                                    wg0 + sb_off, wg1 + sb_off, v0, v1, kw, m,
                                    smem.act.xq, smem.act.d, smem.act.s, g, t, acc_g);
                        }
                    }

                    if (sb0 + TILE_SB < nsb) {
                        __syncthreads();
                    }
                }

                // Activation SMEM is dead; reuse unioned SMEM for 2-warp reduction.
                __syncthreads();
                const int r_loc = tile * 16 + g;
                if (2 * t < m) {
                    smem.red.up[kw][r_loc][2 * t]     = acc_u[0];
                    smem.red.up[kw][r_loc + 8][2 * t] = acc_u[2];
                    if constexpr (FUSED_GLU) {
                        smem.red.gate[kw][r_loc][2 * t]     = acc_g[0];
                        smem.red.gate[kw][r_loc + 8][2 * t] = acc_g[2];
                    }
                }
                if (2 * t + 1 < m) {
                    smem.red.up[kw][r_loc][2 * t + 1]     = acc_u[1];
                    smem.red.up[kw][r_loc + 8][2 * t + 1] = acc_u[3];
                    if constexpr (FUSED_GLU) {
                        smem.red.gate[kw][r_loc][2 * t + 1]     = acc_g[1];
                        smem.red.gate[kw][r_loc + 8][2 * t + 1] = acc_g[3];
                    }
                }
                __syncthreads();

                const int total_out = ROWS_PER_CTA * m;
                for (int idx = tid; idx < total_out; idx += NWARPS * 32) {
                    const int r   = idx / m;
                    const int c   = idx - r * m;
                    const int row = row0 + r;
                    if (row < nrows_x) {
                        const float su = smem.red.up[0][r][c] + smem.red.up[1][r][c];
                        const float sg = FUSED_GLU ? (smem.red.gate[0][r][c] + smem.red.gate[1][r][c]) : 0.0f;
                        const float val = FUSED_GLU ? ggml_cuda_op_glu_single(glu_op, sg, su, glu_limit) : su;
                        dst[(int64_t) s_rk[c] * stride_channel_dst + (int64_t) s_tok[c] * stride_col_dst + row] = val;
                    }
                }
            }
        }

        if (left != 0ULL) {
            __syncthreads();
        }
    }
#else
    GGML_UNUSED_VARS(vx_up, vx_gate, src1, ids, dst, nsb, nrows_x, n_ids, n_tokens, nchannels_y, ids_stride,
                     stride_row_bytes, stride_exp_bytes, stride_channel_y, stride_col_y,
                     stride_channel_dst, stride_col_dst, glu_op, glu_limit);
    NO_DEVICE_CODE;
#endif
}

template <bool FUSED_GLU>
static void vgemv_launch_iq4xs(
        const char * vx_up, const char * vx_gate, const float * src1, const int32_t * ids, float * dst,
        int nsb, int nrows_x, int n_ids, int n_tokens, int nchannels_y, int ids_stride,
        size_t stride_row_bytes, size_t stride_exp_bytes,
        int64_t stride_channel_y, int64_t stride_col_y,
        int64_t stride_channel_dst, int64_t stride_col_dst,
        ggml_glu_op glu_op, float glu_limit, bool aligned16, cudaStream_t stream) {
    const dim3 grid((uint32_t)((nrows_x + 15) / 16), (uint32_t)(n_ids * n_tokens), 1);
    const dim3 block(32, 8, 1);
    if (n_tokens == 1) {
        vgemv_exp_iq4xs_kernel<FUSED_GLU, 1><<<grid, block, 0, stream>>>(
                vx_up, vx_gate, src1, ids, dst, nsb, nrows_x, n_ids, n_tokens, nchannels_y, ids_stride,
                stride_row_bytes, stride_exp_bytes, stride_channel_y, stride_col_y,
                stride_channel_dst, stride_col_dst, glu_op, glu_limit, aligned16);
    } else if (n_tokens <= 4) {
        vgemv_exp_iq4xs_kernel<FUSED_GLU, 4><<<grid, block, 0, stream>>>(
                vx_up, vx_gate, src1, ids, dst, nsb, nrows_x, n_ids, n_tokens, nchannels_y, ids_stride,
                stride_row_bytes, stride_exp_bytes, stride_channel_y, stride_col_y,
                stride_channel_dst, stride_col_dst, glu_op, glu_limit, aligned16);
    } else {
        vgemv_exp_iq4xs_kernel<FUSED_GLU, 8><<<grid, block, 0, stream>>>(
                vx_up, vx_gate, src1, ids, dst, nsb, nrows_x, n_ids, n_tokens, nchannels_y, ids_stride,
                stride_row_bytes, stride_exp_bytes, stride_channel_y, stride_col_y,
                stride_channel_dst, stride_col_dst, glu_op, glu_limit, aligned16);
    }
    CUDA_CHECK(cudaGetLastError());
}

template <bool FUSED_GLU>
static void vgemv_launch_q4k(
        const char * vx_up, const char * vx_gate, const float * src1, const int32_t * ids, float * dst,
        int nsb, int nrows_x, int n_ids, int n_tokens, int nchannels_y, int ids_stride,
        size_t stride_row_bytes, size_t stride_exp_bytes,
        int64_t stride_channel_y, int64_t stride_col_y,
        int64_t stride_channel_dst, int64_t stride_col_dst,
        ggml_glu_op glu_op, float glu_limit, cudaStream_t stream) {
    const dim3 grid((uint32_t)((nrows_x + 31) / 32), (uint32_t)(n_ids * n_tokens), 1);
    const dim3 block(32, 4, 1);
    if (n_tokens == 1) {
        vgemv_exp_q4k_kernel<FUSED_GLU, 1><<<grid, block, 0, stream>>>(
                vx_up, vx_gate, src1, ids, dst, nsb, nrows_x, n_ids, n_tokens, nchannels_y, ids_stride,
                stride_row_bytes, stride_exp_bytes, stride_channel_y, stride_col_y,
                stride_channel_dst, stride_col_dst, glu_op, glu_limit);
    } else if (n_tokens <= 4) {
        vgemv_exp_q4k_kernel<FUSED_GLU, 4><<<grid, block, 0, stream>>>(
                vx_up, vx_gate, src1, ids, dst, nsb, nrows_x, n_ids, n_tokens, nchannels_y, ids_stride,
                stride_row_bytes, stride_exp_bytes, stride_channel_y, stride_col_y,
                stride_channel_dst, stride_col_dst, glu_op, glu_limit);
    } else {
        vgemv_exp_q4k_kernel<FUSED_GLU, 8><<<grid, block, 0, stream>>>(
                vx_up, vx_gate, src1, ids, dst, nsb, nrows_x, n_ids, n_tokens, nchannels_y, ids_stride,
                stride_row_bytes, stride_exp_bytes, stride_channel_y, stride_col_y,
                stride_channel_dst, stride_col_dst, glu_op, glu_limit);
    }
    CUDA_CHECK(cudaGetLastError());
}

#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

} // namespace

int64_t ggml_cuda_vgemv_exp_count() {
    return g_vgemv_exp_launches.load(std::memory_order_relaxed);
}

bool ggml_cuda_vgemv_exp_try(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        const ggml_tensor * ids,
        ggml_tensor * dst,
        const ggml_cuda_mm_fusion_args_host * fusion) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    if (!vgemv_exp_enabled() || ids == nullptr) {
        return false;
    }

    const ggml_type wtype = src0->type;
    if (wtype != GGML_TYPE_IQ4_XS && wtype != GGML_TYPE_Q4_K) {
        return false;
    }

    const int cc        = ggml_cuda_info().devices[ctx.device].cc;
    const int warp_size = ggml_cuda_info().devices[ctx.device].warp_size;
    if (!GGML_CUDA_CC_IS_NVIDIA(cc) || cc < GGML_CUDA_CC_AMPERE || warp_size != 32) {
        return false;
    }

    if (src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 || ids->type != GGML_TYPE_I32) {
        return false;
    }

    const int64_t ne00 = src0->ne[0];
    const int64_t ne01 = src0->ne[1];
    const int64_t ne02 = src0->ne[2];
    const int64_t ne11 = src1->ne[1];
    const int64_t ne1  = dst->ne[1]; // n_ids
    const int64_t ne2  = dst->ne[2]; // n_tokens

    if (src0->ne[3] != 1 || src1->ne[3] != 1 || dst->ne[3] != 1 ||
            ne00 <= 0 || (ne00 % QK_K) != 0 || ne00 > INT_MAX || src1->ne[0] != ne00 ||
            ne01 <= 0 || ne01 > INT_MAX || dst->ne[0] != ne01 ||
            ne02 <= 0 || ne02 > INT_MAX ||
            ne2 < 1 || ne2 > 8 || src1->ne[2] != ne2 ||
            ne1 < 1 || ne1 * ne2 > 64 || ids->ne[0] != ne1 || ids->ne[1] != ne2 ||
            ne11 < 1 || ne11 > ne1) {
        return false;
    }

    // Indexed-row shortlist (nrows_x == 1) is handled by mul_mat_vec_q_indexed_rows.
    if (ne01 == 1) {
        return false;
    }

    const size_t ts0       = ggml_type_size(wtype);
    const size_t min_align = (wtype == GGML_TYPE_Q4_K) ? 16u : 8u;
    if (src0->nb[0] != ts0 || (src0->nb[1] % min_align) != 0 || (src0->nb[2] % min_align) != 0 ||
            ((uintptr_t) src0->data % min_align) != 0 ||
            src1->nb[0] != sizeof(float) || (src1->nb[1] % sizeof(float)) != 0 || (src1->nb[2] % sizeof(float)) != 0 ||
            ((uintptr_t) src1->data % sizeof(float)) != 0 ||
            dst->nb[0]  != sizeof(float) || (dst->nb[1]  % sizeof(float)) != 0 || (dst->nb[2]  % sizeof(float)) != 0 ||
            ((uintptr_t) dst->data % sizeof(float)) != 0 ||
            ids->nb[0]  != sizeof(int32_t) || (ids->nb[1] % sizeof(int32_t)) != 0 ||
            ((uintptr_t) ids->data % sizeof(int32_t)) != 0) {
        return false;
    }

    const char * vx_gate = nullptr;
    ggml_glu_op  glu_op  = GGML_GLU_OP_SWIGLU;
    float        glu_lim = 0.0f;
    bool         fused   = false;
    if (fusion != nullptr) {
        if (fusion->x_bias != nullptr || fusion->gate_bias != nullptr ||
                fusion->x_scale != nullptr || fusion->gate_scale != nullptr ||
                fusion->shared_up != nullptr || fusion->shared_gate != nullptr || fusion->shared_dst != nullptr) {
            return false;
        }
        if (fusion->gate != nullptr) {
            if (fusion->gate->type != wtype || !ggml_are_same_stride(fusion->gate, src0) ||
                    ((uintptr_t) fusion->gate->data % min_align) != 0) {
                return false;
            }
            vx_gate = (const char *) fusion->gate->data;
            glu_op  = fusion->glu_op;
            glu_lim = fusion->glu_limit;
            fused   = true;
        }
    }

    const int     nsb                = (int)(ne00 / QK_K);
    const int     nrows_x            = (int) ne01;
    const int     n_ids              = (int) ne1;
    const int     n_tokens           = (int) ne2;
    const int     nchannels_y        = (int) ne11;
    const int     ids_stride         = (int)(ids->nb[1] / sizeof(int32_t));
    const size_t  stride_row_bytes   = src0->nb[1];
    const size_t  stride_exp_bytes   = src0->nb[2];
    const int64_t stride_channel_y   = (int64_t)(src1->nb[1] / sizeof(float));
    const int64_t stride_col_y       = (int64_t)(src1->nb[2] / sizeof(float));
    const int64_t stride_channel_dst = (int64_t)(dst->nb[1]  / sizeof(float));
    const int64_t stride_col_dst     = (int64_t)(dst->nb[2]  / sizeof(float));

    const char *    vx_up  = (const char *)    src0->data;
    const float *   src1_d = (const float *)   src1->data;
    const int32_t * ids_d  = (const int32_t *) ids->data;
    float *         dst_d  = (float *)         dst->data;
    cudaStream_t    stream = ctx.stream();

    if (wtype == GGML_TYPE_IQ4_XS) {
        const bool aligned16 = (((uintptr_t) vx_up & 15u) == 0u) &&
                               (!fused || (((uintptr_t) vx_gate & 15u) == 0u)) &&
                               ((stride_row_bytes & 15u) == 0u) &&
                               ((stride_exp_bytes & 15u) == 0u);
        if (fused) {
            vgemv_launch_iq4xs<true>(
                    vx_up, vx_gate, src1_d, ids_d, dst_d,
                    nsb, nrows_x, n_ids, n_tokens, nchannels_y, ids_stride,
                    stride_row_bytes, stride_exp_bytes, stride_channel_y, stride_col_y,
                    stride_channel_dst, stride_col_dst, glu_op, glu_lim, aligned16, stream);
        } else {
            vgemv_launch_iq4xs<false>(
                    vx_up, nullptr, src1_d, ids_d, dst_d,
                    nsb, nrows_x, n_ids, n_tokens, nchannels_y, ids_stride,
                    stride_row_bytes, stride_exp_bytes, stride_channel_y, stride_col_y,
                    stride_channel_dst, stride_col_dst, glu_op, glu_lim, aligned16, stream);
        }
    } else {
        if (fused) {
            vgemv_launch_q4k<true>(
                    vx_up, vx_gate, src1_d, ids_d, dst_d,
                    nsb, nrows_x, n_ids, n_tokens, nchannels_y, ids_stride,
                    stride_row_bytes, stride_exp_bytes, stride_channel_y, stride_col_y,
                    stride_channel_dst, stride_col_dst, glu_op, glu_lim, stream);
        } else {
            vgemv_launch_q4k<false>(
                    vx_up, nullptr, src1_d, ids_d, dst_d,
                    nsb, nrows_x, n_ids, n_tokens, nchannels_y, ids_stride,
                    stride_row_bytes, stride_exp_bytes, stride_channel_y, stride_col_y,
                    stride_channel_dst, stride_col_dst, glu_op, glu_lim, stream);
        }
    }

    g_vgemv_exp_launches.fetch_add(1, std::memory_order_relaxed);
    return true;
#else
    GGML_UNUSED_VARS(ctx, src0, src1, ids, dst, fusion);
    return false;
#endif
}
