// Ampere (sm_80 / sm_86) BM=128 Wide-K SMEM-LUT NVFP4 MoE Prefill GEMM (KF=64, IMMA.16832.S8).
#include "nvfp4-pf-bm128w.cuh"
#include "nvfp4-pf-fast.cuh"

#include <atomic>
#include <cstdlib>

bool ggml_cuda_nvfp4_pf_bm128w_enabled() {
    static const bool on = [] {
        if (!ggml_cuda_nvfp4_moe_pf_fast_enabled()) {
            return false;
        }
        const char * e = getenv("GGML_CUDA_NVFP4_PF_BM128W");
        return !e || !*e || atoi(e) != 0;
    }();
    return on;
}

static int nvfp4_pf_bm128w_bn_override() {
    static const int ov = [] {
        const char * e = getenv("GGML_CUDA_NVFP4_PF_BM128W_BN");
        if (!e || !*e) {
            return 0;
        }
        const int v = atoi(e);
        return (v == 32 || v == 64 || v == 128) ? v : 0;
    }();
    return ov;
}

static bool nvfp4_pf_bm128w_s256_bn128() {
    static const bool on = [] {
        const char * e = getenv("GGML_CUDA_NVFP4_PF_BM128W_S256");
        return e && *e && atoi(e) != 0;
    }();
    return on;
}

int ggml_cuda_nvfp4_pf_bm128w_pick_bn(const int64_t n_expert, const int64_t n_pairs) {
    const int ov = nvfp4_pf_bm128w_bn_override();
    if (ov != 0) {
        if (ov == 32 && (n_expert + (n_pairs + 31) / 32) <= 65535) {
            return 32;
        }
        if (ov == 64 && (n_expert + (n_pairs + 63) / 64) <= 65535) {
            return 64;
        }
        if (ov == 128) {
            return 128;
        }
    }
    const int ov_fast = ggml_cuda_nvfp4_moe_pf_fast_bn_override();
    if (ov_fast == 64 && (n_expert + (n_pairs + 63) / 64) <= 65535) {
        return 64;
    }
    if (ov_fast == 128) {
        return 128;
    }
    // BN=32 for low routes/expert (T=64..256), BN=64 for medium (T=340..512), BN=128 for large (T=1024..4096)
    if (n_pairs < 20 * n_expert && (n_expert + (n_pairs + 31) / 32) <= 65535) {
        return 32;
    }
    if (n_pairs < 64 * n_expert && (n_expert + (n_pairs + 63) / 64) <= 65535) {
        return 64;
    }
    return 128;
}

bool ggml_cuda_nvfp4_pf_bm128w_can_run(
        const int KF, const int bn, const void * w, const int64_t stride_blk, const int64_t nb02, const int K) {
    if (KF != 64 || (bn != 32 && bn != 64 && bn != 128)) {
        return false;
    }
    if (K <= 0 || (K & 127) != 0 || stride_blk <= 0 || stride_blk >= 400000 || (stride_blk & 1) != 0) {
        return false;
    }
    return (((uintptr_t) w & 7u) == 0u) && ((nb02 & 7) == 0);
}

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
#include "nk-pf-lut.cuh"

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
#define NVFP4_BM128W_NO_SM80 1
#endif

static __device__ __forceinline__ void bm_cp16(void * s, const void * g, const bool pred) {
#ifdef NVFP4_BM128W_NO_SM80
    *(uint4 *) s = pred ? *(const uint4 *) g : make_uint4(0, 0, 0, 0);
#else
    const unsigned sa = (unsigned) __cvta_generic_to_shared(s);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(sa), "l"(g), "r"(pred ? 16 : 0) : "memory");
#endif
}

static __device__ __forceinline__ void bm_cp8(void * s, const void * g, const bool pred) {
#ifdef NVFP4_BM128W_NO_SM80
    *(uint2 *) s = pred ? *(const uint2 *) g : make_uint2(0, 0);
#else
    const unsigned sa = (unsigned) __cvta_generic_to_shared(s);
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;\n" :: "r"(sa), "l"(g), "r"(pred ? 8 : 0) : "memory");
#endif
}

static __device__ __forceinline__ void bm_cp4(void * s, const void * g, const bool pred) {
#ifdef NVFP4_BM128W_NO_SM80
    *(uint32_t *) s = pred ? *(const uint32_t *) g : 0u;
#else
    const unsigned sa = (unsigned) __cvta_generic_to_shared(s);
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" :: "r"(sa), "l"(g), "r"(pred ? 4 : 0) : "memory");
#endif
}

static __device__ __forceinline__ void bm_commit() {
#ifndef NVFP4_BM128W_NO_SM80
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

template <int N>
static __device__ __forceinline__ void bm_wait() {
#ifndef NVFP4_BM128W_NO_SM80
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
#endif
}

static __device__ __forceinline__ void bm_ldm_x4(
        uint32_t & r0, uint32_t & r1, uint32_t & r2, uint32_t & r3, const void * ptr) {
#ifdef NVFP4_BM128W_NO_SM80
    r0 = r1 = r2 = r3 = 0u;
    (void) ptr;
#else
    const unsigned sa = (unsigned) __cvta_generic_to_shared(ptr);
    asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(sa));
#endif
}

static __device__ __forceinline__ void bm_mma(
        int (&d)[4], const uint32_t (&a)[4], const uint32_t b0, const uint32_t b1, const int (&c)[4]) {
#ifdef NVFP4_BM128W_NO_SM80
    (void) d; (void) a; (void) b0; (void) b1; (void) c;
#else
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1),
          "r"(c[0]), "r"(c[1]), "r"(c[2]), "r"(c[3]));
#endif
}

static __device__ __forceinline__ float bm_i2f_biased(const int x) {
    return __fsub_rn(__int_as_float(x), 12582912.0f);
}

static __device__ __forceinline__ int2 bm_dec8(
        const uint32_t q4, const uint32_t l0, const uint32_t l1, const uint32_t l2, const uint32_t l3) {
    const uint32_t idx = q4 & 0x77777777u;
    const uint32_t sel = 0x32103210u | ((q4 & 0x88888888u) >> 1);
    const uint32_t m0  = __byte_perm(__byte_perm(l0, l1, idx), __byte_perm(l2, l3, idx), sel);
    const uint32_t m1  = __byte_perm(__byte_perm(l0, l1, idx >> 16), __byte_perm(l2, l3, idx >> 16), sel >> 16);
    return make_int2((int) __byte_perm(m0, m1, 0x6420u), (int) __byte_perm(m0, m1, 0x7531u));
}

// Compact SMEM LUT: lut[578] (4,624 B) + em[128] (128 B) = 4,752 B (16B-aligned).
// wsc[128] (512 B) is read via __ldg from L1 only for FP32 drain after all IMMAs finish (off critical path).
static constexpr int BM_SMEM_LUT_BYTES = 578 * 8 + 128; // 4,752 B

static __device__ __forceinline__ void bm_load_smem_lut(uint8_t * dst_lut, const int tid) {
    // 578 * 8 = 4,624 B = 289 uint4s
    const uint4 * src_l = (const uint4 *) g_nk_pf_blob.lut;
    uint4 * dst_l       = (uint4 *) dst_lut;
    dst_l[tid] = __ldg(&src_l[tid]);
    if (tid < 289 - 256) {
        dst_l[tid + 256] = __ldg(&src_l[tid + 256]);
    }
    // em[128] = 128 B = 8 uint4s (placed at dst_lut + 4624)
    if (tid < 8) {
        const uint4 * src_e = (const uint4 *) g_nk_pf_blob.em;
        uint4 * dst_e       = (uint4 *) (dst_lut + 578 * 8);
        dst_e[tid] = __ldg(&src_e[tid]);
    }
}

// Direct-register SMEM-LUT 4-SHFL.BFLY NVFP4 -> int8 decoder (0 adec SMEM, 0 STS, 0 bar64, 0 ULP vs NK_PF_MM<KF=64>)
static __device__ __forceinline__ void bm_decode_row64_smem(
        const uint8_t * __restrict__ raw36,
        const int t,
        const uint2 * __restrict__ s_lut,
        const uint8_t * __restrict__ s_em,
        uint32_t & o0, uint32_t & o1, uint32_t & o2, uint32_t & o3,
        float & dw_out) {
    const uint32_t d_mine  = *(const uint32_t *) raw36;
    const uint32_t q0_mine = *(const uint32_t *) (raw36 + 4 + t * 8);
    const uint32_t q1_mine = *(const uint32_t *) (raw36 + 8 + t * 8);

    const uint32_t x7f  = d_mine ^ 0x7F7F7F7Fu;
    const uint32_t is7f = (~(((x7f & 0x7F7F7F7Fu) + 0x7F7F7F7Fu) | x7f)) & 0x80808080u;
    const uint32_t m4   = (d_mine & 0x7F7F7F7Fu) & ~(is7f - (is7f >> 7));
    const uint32_t s_u  = (m4 >> (t << 3)) & 0xFFu;

    const uint32_t b0  = m4 & 0xFFu;
    const uint32_t b1  = (m4 >> 8) & 0xFFu;
    const uint32_t b2  = (m4 >> 16) & 0xFFu;
    const uint32_t b3  = m4 >> 24;
    const uint32_t m_u = max(max(b0, b1), max(b2, b3));

    dw_out = __uint_as_float(__ldg(&g_nk_pf_blob.wsc[m_u]));

    const uint32_t em_m  = (uint32_t) s_em[m_u];
    const uint32_t em_s  = (uint32_t) s_em[s_u];
    const uint32_t d_exp = (em_m >> 3) - (em_s >> 3);
    const uint32_t idx   = (s_u == 0u || d_exp > 8u) ? 576u : ((d_exp << 6) | ((em_s & 7u) << 3) | (em_m & 7u));
    const uint2    l01   = s_lut[idx];
    const uint32_t l0    = l01.x;
    const uint32_t l1    = l01.y;
    const uint32_t l2    = (0x80808080u - l0) ^ 0x80808080u;
    const uint32_t l3    = (0x80808080u - l1) ^ 0x80808080u;

    const int2 w0 = bm_dec8(q0_mine, l0, l1, l2, l3);
    const int2 w1 = bm_dec8(q1_mine, l0, l1, l2, l3);

    const uint32_t v0 = (uint32_t) w0.x;
    const uint32_t v1 = (uint32_t) w1.x;
    const uint32_t v2 = (uint32_t) w0.y;
    const uint32_t v3 = (uint32_t) w1.y;

    const int p = t & 1;
    const uint32_t x0 = __shfl_xor_sync(0xffffffffu, p ? v0 : v1, 1);
    const uint32_t x1 = __shfl_xor_sync(0xffffffffu, p ? v2 : v3, 1);
    const uint32_t u0 = p ? x0 : v0;
    const uint32_t u1 = p ? v1 : x0;
    const uint32_t u2 = p ? x1 : v2;
    const uint32_t u3 = p ? v3 : x1;

    const int q = (t >> 1) & 1;
    const uint32_t y0 = __shfl_xor_sync(0xffffffffu, q ? u0 : u2, 2);
    const uint32_t y1 = __shfl_xor_sync(0xffffffffu, q ? u1 : u3, 2);
    o0 = q ? y0 : u0;
    o1 = q ? y1 : u1;
    o2 = q ? u2 : y0;
    o3 = q ? u3 : y1;
}

template <int BN, int BK_W, int W_STAGES>
static constexpr int bm128w_smem_bytes() {
    // BM=128, BK_X=64 (2 stages), zero static SMEM:
    //   BN=32,  BK_W=256, W_STAGES=2: 36,864 +  4,352 + 4,752 = 45,968 B (2 CTAs/SM -> 92.0 KB <= 99 KB)
    //   BN=64,  BK_W=256, W_STAGES=2: 36,864 +  8,704 + 4,752 = 50,320 B (2 CTAs/SM -> 98.5 KB <= 99 KB)
    //   BN=128, BK_W=128, W_STAGES=2: 18,432 + 17,408 + 4,752 = 40,592 B (2 CTAs/SM -> 79.3 KB <= 99 KB)
    //   BN=128, BK_W=256, W_STAGES=1: 18,432 + 17,408 + 4,752 = 40,592 B (2 CTAs/SM -> 79.3 KB <= 99 KB)
    constexpr int W_ROW_B = (BK_W == 256) ? 144 : 72;
    constexpr int W_SB    = 128 * W_ROW_B;
    constexpr int X_SB    = BN * 64 + BN * 4;
    return W_STAGES * W_SB + 2 * X_SB + BM_SMEM_LUT_BYTES;
}

// Unified BM=128 (M_WARPS=8, N_WARPS=1) SMEM-LUT Wide-K IMMA.16832.S8 Kernel:
//   - Zero redundant decode across warps (each warp owns 16 rows x all BN cols)
//   - Zero static SMEM (srow read once in prologue; scol read in epilogue via __ldg)
//   - Zero adec/wsc SMEM, zero STS in K-loop, zero bar.sync 64
template <int BN, int BK_W, int W_STAGES, bool W_CP16, int MINB>
static __global__ void __launch_bounds__(256, MINB) k_nvfp4_pf_bm128w(
        const char * __restrict__ w_base, const int64_t stride_blk,
        const int8_t * __restrict__ xq, const float * __restrict__ xs,
        float * __restrict__ y, const int64_t ldy,
        const int M, const int K,
        const nk_pf_map map, const float * __restrict__ s_exp) {
    static_assert(BN == 32 || BN == 64 || BN == 128, "BN must be 32, 64, or 128");
    static_assert((BK_W == 256 && (W_STAGES == 1 || W_STAGES == 2)) || (BK_W == 128 && W_STAGES == 2),
                  "supported BK_W / W_STAGES");
    static_assert(!W_CP16 || BK_W == 256, "W_CP16 requires BK_W=256 (144 B/row)");

    constexpr int BM      = 128;
    constexpr int W_ROW_B = (BK_W == 256) ? 144 : 72;
    constexpr int W_SB    = BM * W_ROW_B;
    constexpr int XQ_SB   = BN * 64;
    constexpr int XS_SB   = BN * 4;
    constexpr int X_SB    = XQ_SB + XS_SB;
    constexpr int NTI     = BN / 8;  // 4, 8, or 16
    constexpr int NPAIRS  = NTI / 2; // 2, 4, or 8

    extern __shared__ __align__(16) uint8_t smem_bm[];

    if ((int) blockIdx.y >= map.hdr[1]) {
        return;
    }

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;  // 0..7 (each warp owns 16 rows = 1 M-slab!)
    const int lane = tid & 31;
    const int g    = lane >> 2; // 0..7
    const int t    = lane & 3;  // 0..3

    const int act    = map.tiles[2 * blockIdx.y];
    const int toff   = map.tiles[2 * blockIdx.y + 1];
    const int off    = map.off[act];
    const int nt_rem = min(BN, map.off[act + 1] - off - toff);
    const int e      = map.exps[act];
    const char * W   = w_base + (int64_t) e * map.nb02;
    const float es   = s_exp ? s_exp[e] : 1.0f;

    uint8_t * const w_buf0  = smem_bm;
    uint8_t * const x_buf0  = smem_bm + W_STAGES * W_SB;
    uint8_t * const lut_mem = x_buf0 + 2 * X_SB;
    const uint2   * const s_lut = (const uint2 *) lut_mem;
    const uint8_t * const s_em  = lut_mem + 578 * 8;

    // Load compact SMEM LUT once per CTA (overlaps prologue pointer setup)
    bm_load_smem_lut(lut_mem, tid);

    const int nk64      = K >> 6; // even (K % 128 == 0)
    const int nk128     = K >> 7;
    const int n_slabs   = M >> 4;
    const int m_blk     = (int) blockIdx.x * BM;
    const int my_slab   = (int) blockIdx.x * 8 + warp;
    const bool slab_ok  = my_slab < n_slabs;
    const int64_t row_bytes = stride_blk * 36;

    // Coalesced W loader (#pragma unroll 1 prevents hoisting pointers across K-loop -> 0 spills!)
    auto load_w = [&](const int kw, const int w_slot, const bool half_tail) {
        uint8_t * dst_w = w_buf0 + w_slot * W_SB;
        const int64_t k_byte = (int64_t) kw * W_ROW_B;
        if constexpr (BK_W == 256) {
            if constexpr (W_CP16) {
                (void) half_tail;
                // 128 rows x 9 x 16B = 1,152 cp.async.cg.16 (5 passes of 256 threads)
#pragma unroll 1
                for (int r = 0; r < 5; ++r) {
                    const int i = tid + r * 256;
                    if (i < 1152) {
                        const int s_row = i / 9;
                        const int c16   = i - s_row * 9;
                        const int g_row = m_blk + s_row;
                        const bool ok   = g_row < M;
                        const char * src = ok ? (W + (int64_t) g_row * row_bytes + k_byte + c16 * 16) : (W + k_byte);
                        bm_cp16(dst_w + s_row * 144 + c16 * 16, src, ok);
                    }
                }
            } else {
                if (!half_tail) {
                    // 128 rows x 18 x 8B = 2,304 cp.async.ca.8 (exact 9 passes of 256 threads)
#pragma unroll 1
                    for (int r = 0; r < 9; ++r) {
                        const int i     = tid + r * 256;
                        const int s_row = i / 18;
                        const int c8    = i - s_row * 18;
                        const int g_row = m_blk + s_row;
                        const bool ok   = g_row < M;
                        const char * src = ok ? (W + (int64_t) g_row * row_bytes + k_byte + c8 * 8) : (W + k_byte);
                        bm_cp8(dst_w + s_row * 144 + c8 * 8, src, ok);
                    }
                } else {
                    // K % 256 == 128 final tail: 128 rows x 9 x 8B = 1,152 cp.async.ca.8 (stride 144 B)
#pragma unroll 1
                    for (int r = 0; r < 5; ++r) {
                        const int i = tid + r * 256;
                        if (i < 1152) {
                            const int s_row = i / 9;
                            const int c8    = i - s_row * 9;
                            const int g_row = m_blk + s_row;
                            const bool ok   = g_row < M;
                            const char * src = ok ? (W + (int64_t) g_row * row_bytes + k_byte + c8 * 8) : (W + k_byte);
                            bm_cp8(dst_w + s_row * 144 + c8 * 8, src, ok);
                        }
                    }
                }
            }
        } else {
            (void) half_tail;
            // BK_W == 128: 128 rows x 9 x 8B = 1,152 cp.async.ca.8 (5 passes of 256 threads)
#pragma unroll 1
            for (int r = 0; r < 5; ++r) {
                const int i = tid + r * 256;
                if (i < 1152) {
                    const int s_row = i / 9;
                    const int c8    = i - s_row * 9;
                    const int g_row = m_blk + s_row;
                    const bool ok   = g_row < M;
                    const char * src = ok ? (W + (int64_t) g_row * row_bytes + k_byte + c8 * 8) : (W + k_byte);
                    bm_cp8(dst_w + s_row * 72 + c8 * 8, src, ok);
                }
            }
        }
    };

    // Precompute X load state directly from map.rows (saves 512 B SMEM; XOR-swizzled for 0 bank conflicts on ldmatrix)
    const int c0_x   = tid >> 2; // 0..63
    const int p0_x   = tid & 3;  // 0..3
    const int xq_off = c0_x * 64 + (p0_x ^ ((c0_x >> 1) & 3)) * 16;
    const bool ok_x0 = (c0_x < BN) && (c0_x < nt_rem);
    const int8_t * xq_src0 = ok_x0 ? (xq + (int64_t) map.rows[off + toff + c0_x] * K + p0_x * 16) : xq;

    constexpr bool X_TWO_PASS = (BN == 128);
    const bool ok_x1 = X_TWO_PASS && ((c0_x + 64) < nt_rem);
    const int8_t * xq_src1 = ok_x1 ? (xq + (int64_t) map.rows[off + toff + c0_x + 64] * K + p0_x * 16) : xq;

    const bool has_xs = tid < BN;
    const bool ok_xs  = has_xs && (tid < nt_rem);
    const float * xs_src = ok_xs ? (xs + (int64_t) map.rows[off + toff + tid] * nk64) : xs;

    auto load_x = [&](const int kb, const int x_slot) {
        uint8_t * dst_x = x_buf0 + x_slot * X_SB;
        const int64_t k64 = (int64_t) kb * 64;
        if constexpr (BN == 32) {
            if (c0_x < 32) {
                bm_cp16(dst_x + xq_off, xq_src0 + k64, ok_x0);
            }
        } else {
            bm_cp16(dst_x + xq_off, xq_src0 + k64, ok_x0);
            if constexpr (X_TWO_PASS) {
                bm_cp16(dst_x + xq_off + 4096, xq_src1 + k64, ok_x1);
            }
        }
        if (has_xs) {
            float * sxd = (float *) (dst_x + XQ_SB);
            bm_cp4(sxd + tid, xs_src + kb, ok_xs);
        }
    };

    float acc[NTI][4];
#pragma unroll
    for (int ni = 0; ni < NTI; ++ni) {
        acc[ni][0] = 0.0f;
        acc[ni][1] = 0.0f;
        acc[ni][2] = 0.0f;
        acc[ni][3] = 0.0f;
    }

    const int r0_off = (warp * 16 + g) * W_ROW_B;
    const int r1_off = r0_off + 8 * W_ROW_B;

    const int u_ld   = lane >> 4;
    const int p_bit  = (lane >> 3) & 1;
    const int l7     = lane & 7;
    const int c_ld0  = u_ld * 8 + l7;
    const int c_sw0  = (c_ld0 >> 1) & 3;
    int ldm_b0       = c_ld0 * 64 + ((0 + p_bit) ^ c_sw0) * 16;
    int ldm_b1       = c_ld0 * 64 + ((2 + p_bit) ^ c_sw0) * 16;
#ifndef NVFP4_BM128W_NO_SM80
    asm("" : "+r"(ldm_b0), "+r"(ldm_b1));
#endif
    const int bias[4] = { 0x4B400000, 0x4B400000, 0x4B400000, 0x4B400000 };

    auto compute_k64 = [&](const uint8_t * st_w_blk36, const uint8_t * st_x, const float * sxd) {
        uint32_t a0[4], a1[4];
        float dw0, dw1;
        bm_decode_row64_smem(st_w_blk36 + r0_off, t, s_lut, s_em, a0[0], a0[2], a1[0], a1[2], dw0);
        bm_decode_row64_smem(st_w_blk36 + r1_off, t, s_lut, s_em, a0[1], a0[3], a1[1], a1[3], dw1);

#pragma unroll
        for (int pr = 0; pr < NPAIRS; ++pr) {
            const int c_base = pr * 16;
            if (c_base < nt_rem) {
                const uint8_t * sx_p = st_x + pr * 1024;
                int p0[4], p1[4];
                uint32_t b0, b1, b2, b3;

                bm_ldm_x4(b0, b1, b2, b3, sx_p + ldm_b0);
                bm_mma(p0, a0, b0, b1, bias);
                bm_mma(p1, a0, b2, b3, bias);

                bm_ldm_x4(b0, b1, b2, b3, sx_p + ldm_b1);
                bm_mma(p0, a1, b0, b1, p0);
                bm_mma(p1, a1, b2, b3, p1);

                const int ni0 = pr * 2;
                const int ni1 = ni0 + 1;
                const float2 dx0 = *(const float2 *) (sxd + c_base + 2 * t);
                const float2 dx1 = *(const float2 *) (sxd + c_base + 8 + 2 * t);

                acc[ni0][0] = fmaf(bm_i2f_biased(p0[0]), dw0 * dx0.x, acc[ni0][0]);
                acc[ni0][1] = fmaf(bm_i2f_biased(p0[1]), dw0 * dx0.y, acc[ni0][1]);
                acc[ni0][2] = fmaf(bm_i2f_biased(p0[2]), dw1 * dx0.x, acc[ni0][2]);
                acc[ni0][3] = fmaf(bm_i2f_biased(p0[3]), dw1 * dx0.y, acc[ni0][3]);

                acc[ni1][0] = fmaf(bm_i2f_biased(p1[0]), dw0 * dx1.x, acc[ni1][0]);
                acc[ni1][1] = fmaf(bm_i2f_biased(p1[1]), dw0 * dx1.y, acc[ni1][1]);
                acc[ni1][2] = fmaf(bm_i2f_biased(p1[2]), dw1 * dx1.x, acc[ni1][2]);
                acc[ni1][3] = fmaf(bm_i2f_biased(p1[3]), dw1 * dx1.y, acc[ni1][3]);
            }
        }
    };

    // Prologue: load W[0] + X[0] (and sync SMEM LUT load at the same __syncthreads!)
    load_w(0, 0, nk128 == 1);
    load_x(0, 0);
    bm_commit();
    bm_wait<0>();
    __syncthreads();

    if constexpr (BK_W == 256 && W_STAGES == 2) {
        // Double-buffered BK_W=256 (loaded at sub64==2 -> 100% overlapped with sub64=2 & sub64=3!)
        for (int kb = 0; kb < nk64; ++kb) {
            const int x_slot = kb & 1;
            const int w_slot = (kb >> 2) & 1;
            const int sub64  = kb & 3;
            bool w_in_flight = false;

            if (kb + 1 < nk64) {
                load_x(kb + 1, x_slot ^ 1);
                bm_commit();
                if (sub64 == 2 && (kb + 2) < nk64) {
                    const int next_kw = (kb >> 2) + 1;
                    load_w(next_kw, w_slot ^ 1, (kb + 4) >= nk64);
                    bm_commit();
                    w_in_flight = true;
                }
            }

            if (slab_ok) {
                const uint8_t * st_w = w_buf0 + w_slot * W_SB + sub64 * 36;
                const uint8_t * st_x = x_buf0 + x_slot * X_SB;
                const float   * sxd  = (const float *) (st_x + XQ_SB);
                compute_k64(st_w, st_x, sxd);
            }

            if (kb + 1 < nk64) {
                if (w_in_flight) {
                    bm_wait<1>();
                } else {
                    bm_wait<0>();
                }
                __syncthreads();
            }
        }
    } else if constexpr (BK_W == 128 && W_STAGES == 2) {
        // Double-buffered BK_W=128 (loaded at sub64==0 -> 100% overlapped with sub64=0 & sub64=1!)
        for (int kb = 0; kb < nk64; ++kb) {
            const int x_slot = kb & 1;
            const int w_slot = (kb >> 1) & 1;
            const int sub64  = kb & 1;
            bool w_in_flight = false;

            if (kb + 1 < nk64) {
                load_x(kb + 1, x_slot ^ 1);
                bm_commit();
                if (sub64 == 0 && (kb + 2) < nk64) {
                    const int next_kw = (kb >> 1) + 1;
                    load_w(next_kw, w_slot ^ 1, false);
                    bm_commit();
                    w_in_flight = true;
                }
            }

            if (slab_ok) {
                const uint8_t * st_w = w_buf0 + w_slot * W_SB + sub64 * 36;
                const uint8_t * st_x = x_buf0 + x_slot * X_SB;
                const float   * sxd  = (const float *) (st_x + XQ_SB);
                compute_k64(st_w, st_x, sxd);
            }

            if (kb + 1 < nk64) {
                if (w_in_flight) {
                    bm_wait<1>();
                } else {
                    bm_wait<0>();
                }
                __syncthreads();
            }
        }
    } else {
        // Single-stage BK_W=256 (144 B/row cp.async.cg.16) + 2-stage X (BN=128 opt-in diag)
        for (int kb = 0; kb < nk64; ++kb) {
            const int x_slot = kb & 1;
            const int sub64  = kb & 3;

            if (kb + 1 < nk64) {
                load_x(kb + 1, x_slot ^ 1);
                bm_commit();
            }

            if (slab_ok) {
                const uint8_t * st_w = w_buf0 + sub64 * 36;
                const uint8_t * st_x = x_buf0 + x_slot * X_SB;
                const float   * sxd  = (const float *) (st_x + XQ_SB);
                compute_k64(st_w, st_x, sxd);
            }

            if (kb + 1 < nk64) {
                if (sub64 == 3) {
                    // All warps finished reading w_buf0 -> load next BK_W=256 block into w_buf0
                    __syncthreads();
                    const int next_kw = (kb >> 2) + 1;
                    load_w(next_kw, 0, (kb + 3) >= nk64);
                    bm_commit();
                }
                bm_wait<0>();
                __syncthreads();
            }
        }
    }

    if (!slab_ok) {
        return;
    }

    const int r0_g = m_blk + warp * 16 + g;
    const int r1_g = r0_g + 8;
    const bool scaled = s_exp != nullptr;
    const int * cols_base = map.cols + off + toff;
#pragma unroll
    for (int pr = 0; pr < NPAIRS; ++pr) {
        const int c_base = pr * 16;
        if (c_base >= nt_rem) {
            break;
        }
#pragma unroll
        for (int u = 0; u < 2; ++u) {
            const int c0 = c_base + u * 8 + 2 * t;
            const int c1 = c0 + 1;
            const int ni = pr * 2 + u;
            if (c0 < nt_rem) {
                float * yc = y + (int64_t) __ldg(&cols_base[c0]) * ldy;
                yc[r0_g] = scaled ? acc[ni][0] * es : acc[ni][0];
                yc[r1_g] = scaled ? acc[ni][2] * es : acc[ni][2];
            }
            if (c1 < nt_rem) {
                float * yc = y + (int64_t) __ldg(&cols_base[c1]) * ldy;
                yc[r0_g] = scaled ? acc[ni][1] * es : acc[ni][1];
                yc[r1_g] = scaled ? acc[ni][3] * es : acc[ni][3];
            }
        }
    }
}

template <int BN, int BK_W, int W_STAGES, bool W_CP16, int MINB>
static void nvfp4_pf_bm128w_launch_cfg(
        const char * w, const int64_t stride_blk,
        const int8_t * xq, const float * xs,
        float * y, const int M, const int K,
        const nk_pf_map & map, const int max_tiles,
        const float * s_exp, const int device, cudaStream_t stream) {
    constexpr int smem = bm128w_smem_bytes<BN, BK_W, W_STAGES>();
    static_assert(smem <= 50688, "NVFP4_PF_BM128W: SMEM exceeds 2-CTA/SM budget on 100 KB sm_86");

    static std::atomic<uint64_t> smem_cfg_set{0};
    const uint64_t dev_bit = (device >= 0 && device < 64) ? (uint64_t(1) << device) : 0;
    if (dev_bit && (smem_cfg_set.load(std::memory_order_relaxed) & dev_bit) == 0) {
        const cudaError_t e1 = cudaFuncSetAttribute(
            k_nvfp4_pf_bm128w<BN, BK_W, W_STAGES, W_CP16, MINB>,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            smem);
        const cudaError_t e2 = cudaFuncSetAttribute(
            k_nvfp4_pf_bm128w<BN, BK_W, W_STAGES, W_CP16, MINB>,
            cudaFuncAttributePreferredSharedMemoryCarveout,
            cudaSharedmemCarveoutMaxShared);
        if (e1 == cudaSuccess && e2 == cudaSuccess) {
            smem_cfg_set.fetch_or(dev_bit, std::memory_order_relaxed);
        } else {
            (void) cudaGetLastError();
        }
    }

    const dim3 grid((unsigned) ((M + 127) / 128), (unsigned) max_tiles);
    k_nvfp4_pf_bm128w<BN, BK_W, W_STAGES, W_CP16, MINB><<<grid, 256, smem, stream>>>(
        w, stride_blk, xq, xs, y, M, M, K, map, s_exp);
}

void ggml_cuda_nvfp4_pf_bm128w_launch(
        const int bn,
        const char * w, const int64_t stride_blk,
        const int8_t * xq, const float * xs,
        float * y, const int M, const int K,
        const nk_pf_map & map, const int max_tiles,
        const float * s_exp, const int device, cudaStream_t stream) {
    ggml_cuda_nvfp4_pf_fast_inc_count();
    const bool cp16 = ((K & 255) == 0) && ((stride_blk & 3) == 0) &&
                      (((uintptr_t) w & 15u) == 0u) && ((map.nb02 & 15) == 0);
    const bool s256 = (bn == 128) && nvfp4_pf_bm128w_s256_bn128();

    static std::atomic<int> logged{0};
    if (logged.exchange(1) == 0) {
        GGML_LOG_WARN("[NVFP4_PF_BM128W] active: IMMA.16832.S8 KF=64 BM=128 SMEM-LUT BN=%d BK_W=%d W_CP16=%d M=%d K=%d max_tiles=%d\n",
            bn, (bn == 128 && !s256) ? 128 : 256, cp16 ? 1 : 0, M, K, max_tiles);
    }

    if (bn == 32) {
        if (cp16) {
            nvfp4_pf_bm128w_launch_cfg<32, 256, 2, true,  2>(w, stride_blk, xq, xs, y, M, K, map, max_tiles, s_exp, device, stream);
        } else {
            nvfp4_pf_bm128w_launch_cfg<32, 256, 2, false, 2>(w, stride_blk, xq, xs, y, M, K, map, max_tiles, s_exp, device, stream);
        }
    } else if (bn == 64) {
        if (cp16) {
            nvfp4_pf_bm128w_launch_cfg<64, 256, 2, true,  2>(w, stride_blk, xq, xs, y, M, K, map, max_tiles, s_exp, device, stream);
        } else {
            nvfp4_pf_bm128w_launch_cfg<64, 256, 2, false, 2>(w, stride_blk, xq, xs, y, M, K, map, max_tiles, s_exp, device, stream);
        }
    } else {
        if (s256) {
            if (cp16) {
                nvfp4_pf_bm128w_launch_cfg<128, 256, 1, true,  2>(w, stride_blk, xq, xs, y, M, K, map, max_tiles, s_exp, device, stream);
            } else {
                nvfp4_pf_bm128w_launch_cfg<128, 256, 1, false, 2>(w, stride_blk, xq, xs, y, M, K, map, max_tiles, s_exp, device, stream);
            }
        } else {
            nvfp4_pf_bm128w_launch_cfg<128, 128, 2, false, 2>(w, stride_blk, xq, xs, y, M, K, map, max_tiles, s_exp, device, stream);
        }
    }
}

#else

void ggml_cuda_nvfp4_pf_bm128w_launch(
        int, const char *, int64_t, const int8_t *, const float *,
        float *, int, int, const nk_pf_map &, int, const float *, int, cudaStream_t) {
}

#endif
