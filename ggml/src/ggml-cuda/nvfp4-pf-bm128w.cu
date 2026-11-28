// Ampere (sm_80 / sm_86) 4x2 BM=128 Wide-K (BK_W=256) SMEM-LUT NVFP4 MoE Prefill GEMM (KF=64, IMMA.16832.S8).
#include "nvfp4-pf-bm128w.cuh"
#include "nvfp4-pf-fast.cuh"

#include <atomic>
#include <cstdlib>

static std::atomic<int64_t> g_nvfp4_pf_bm128w_launches{0};

bool ggml_cuda_nvfp4_pf_bm128w_enabled() {
    static const bool on = [] {
        if (!ggml_cuda_nvfp4_moe_pf_fast_enabled()) {
            return false;
        }
        // Default OFF until verified strictly faster / not-slower against shipped BM128W=0 on 6-seed ABBA gate.
        const char * e = getenv("GGML_CUDA_NVFP4_PF_BM128W");
        return e && *e && atoi(e) != 0;
    }();
    return on;
}

int64_t ggml_cuda_nvfp4_pf_bm128w_count() {
    return g_nvfp4_pf_bm128w_launches.load(std::memory_order_relaxed);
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
        const int KF, const int bn, const void * w, const int64_t stride_blk, const int64_t nb02, const int K,
        const int64_t n_expert, const int64_t n_pairs) {
    if (KF != 64 || (bn != 32 && bn != 64 && bn != 128)) {
        return false;
    }
    if (K <= 0 || (K & 127) != 0 || stride_blk <= 0 || stride_blk >= 400000 || (stride_blk & 1) != 0) {
        return false;
    }
    if ((((uintptr_t) w & 7u) != 0u) || ((nb02 & 7) != 0)) {
        return false;
    }
    const bool cp16 = ((K & 255) == 0) && ((stride_blk & 3) == 0) &&
                      (((uintptr_t) w & 15u) == 0u) && ((nb02 & 15) == 0);
    // For BN < 128 (T < 1024), require 16B cp.async.cg.16 alignment (K%256==0, e.g. gate_up);
    // K%256==128 (e.g. down) stays on shipped FAST coop128 (2-stage 8B W).
    if (bn < 128) {
        return cp16;
    }
    // For BN == 128 without 16B alignment (down, K%256==128), only run up to T<=1024 (n_pairs <= 64*n_expert)
    // where BM128W beats NK_PF_MM (-1.3%..-4.4%); larger T>=2048 cleanly stays on NK_PF_MM.
    if (!cp16 && n_pairs > 64 * n_expert) {
        return false;
    }
    return true;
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

static __device__ __forceinline__ void bm_bar64(const int mw) {
#ifdef NVFP4_BM128W_NO_SM80
    (void) mw;
    __syncthreads();
#else
    asm volatile("bar.sync %0, 64;\n" :: "r"(mw + 1) : "memory");
#endif
}

static __device__ __forceinline__ void bm_ldm_x4(
        uint32_t & r0, uint32_t & r1, uint32_t & r2, uint32_t & r3, const void * ptr) {
#ifdef NVFP4_BM128W_NO_SM80
    r0 = r1 = r2 = r3 = 0u;
    (void) ptr;
#else
    const unsigned sa = (unsigned) __cvta_generic_to_shared(ptr);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(sa));
#endif
}

static __device__ __forceinline__ void bm_mma_init(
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

static __device__ __forceinline__ void bm_mma(
        int (&d)[4], const uint32_t (&a)[4], const uint32_t b0, const uint32_t b1) {
#ifdef NVFP4_BM128W_NO_SM80
    (void) d; (void) a; (void) b0; (void) b1;
#else
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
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

// Cooperative 4x2 warp-pair decode for one 16-row slab of one 64-weight NVFP4 block from SMEM.
// Pure SMEM LUT (lut + wsc + em all in SMEM -> 0 __ldg in K-loop), 0 SHFL.BFLY, 0-bank-conflict XOR-swizzled STS.32.
// Bit-for-bit identical (0 ULP) to nk_pf_decode_slab<64, true>.
static __device__ __forceinline__ void bm_decode_slab_4x2(
        const uint8_t * __restrict__ raw36,
        const int nw, const int g, const int t,
        const int s_mine_shift, const int q_off, const int adec_wr_u32,
        uint32_t * __restrict__ adec_root_u32, float * __restrict__ wsc_slab,
        const uint2 * __restrict__ s_lut, const float * __restrict__ s_wsc, const uint8_t * __restrict__ s_em) {
    // Strictly 4B-aligned LDS.32 (144 % 4 == 0, 36 % 4 == 0, q_off in {4,12,20,28})
    const uint32_t d_mine  = *(const uint32_t *) raw36;
    const uint32_t q0_mine = *(const uint32_t *) (raw36 + q_off);
    const uint32_t q1_mine = *(const uint32_t *) (raw36 + q_off + 4);

    const uint32_t x7f  = d_mine ^ 0x7F7F7F7Fu;
    const uint32_t is7f = (~(((x7f & 0x7F7F7F7Fu) + 0x7F7F7F7Fu) | x7f)) & 0x80808080u;
    const uint32_t m4   = (d_mine & 0x7F7F7F7Fu) & ~(is7f - (is7f >> 7));
    const uint32_t s_u  = (m4 >> s_mine_shift) & 0xFFu;

    const uint32_t b0  = m4 & 0xFFu;
    const uint32_t b1  = (m4 >> 8) & 0xFFu;
    const uint32_t b2  = (m4 >> 16) & 0xFFu;
    const uint32_t b3  = m4 >> 24;
    const uint32_t m_u = max(max(b0, b1), max(b2, b3));

    if (nw == 0 && t < 2) {
        wsc_slab[g + t * 8] = s_wsc[m_u];
    }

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

    adec_root_u32[adec_wr_u32]      = (uint32_t) w0.x;
    adec_root_u32[adec_wr_u32 ^ 4]  = (uint32_t) w1.x;
    adec_root_u32[adec_wr_u32 ^ 8]  = (uint32_t) w0.y;
    adec_root_u32[adec_wr_u32 ^ 12] = (uint32_t) w1.y;
}

template <int BN, int X_STAGES>
static constexpr int bm128w_smem_bytes() {
    // 1-stage W (BK_W=256, 128 x 144 B = 18,432 B) + X_STAGES * X_SB + 1-stage adec (8,192 B)
    // + 1-stage wsc (512 B) + nk_pf_lut_blob (5,264 B), 0 static SMEM:
    //   BN=32,  X_STAGES=3: 18,432 +  6,528 + 8,192 + 512 + 5,264 = 38,928 B (<= 50,176 B -> 2 CTAs/SM)
    //   BN=64,  X_STAGES=3: 18,432 + 13,056 + 8,192 + 512 + 5,264 = 45,456 B (<= 50,176 B -> 2 CTAs/SM)
    //   BN=128, X_STAGES=2: 18,432 + 17,408 + 8,192 + 512 + 5,264 = 49,808 B (<= 50,176 B -> 2 CTAs/SM)
    constexpr int W_SB   = 128 * 144;
    constexpr int X_SB   = BN * 64 + BN * 4;
    constexpr int ADEC_B = 8192;
    constexpr int WSC_B  = 512;
    return W_SB + X_STAGES * X_SB + ADEC_B + WSC_B + (int) sizeof(nk_pf_lut_blob);
}

// Unified 4x2 BM=128 Wide-K (BK_W=256) SMEM-LUT IMMA.16832.S8 Kernel:
//   - 4x2 warps (mw=0..3, nw=0..1): halves X SMEM reads (256 vs 512 txns/CTA at BN=128), 0 SHFL.BFLY
//   - 100% overlapped BK_W=256 W load at sub64==3 (decoded into adec before __syncthreads -> W loads during IMMA)
//   - 3-stage distance-2 X ring for BN=32/64; 2-stage X for BN=128
//   - Zero static SMEM, zero __ldg in K-loop, 2 CTAs/SM on sm_86
template <int BN, int X_STAGES, bool W_CP16, int MINB>
static __global__ void __launch_bounds__(256, MINB) k_nvfp4_pf_bm128w(
        const char * __restrict__ w_base, const int64_t stride_blk,
        const int8_t * __restrict__ xq, const float * __restrict__ xs,
        float * __restrict__ y, const int64_t ldy,
        const int M, const int K,
        const nk_pf_map map, const float * __restrict__ s_exp) {
    static_assert(BN == 32 || BN == 64 || BN == 128, "BN must be 32, 64, or 128");
    static_assert(X_STAGES == 2 || X_STAGES == 3, "X_STAGES must be 2 or 3");

    constexpr int BM      = 128;
    constexpr int W_ROW_B = 144;
    constexpr int W_SB    = BM * W_ROW_B;   // 18,432 B
    constexpr int XQ_SB   = BN * 64;
    constexpr int XS_SB   = BN * 4;
    constexpr int X_SB    = XQ_SB + XS_SB;
    constexpr int ADEC_B  = 8192;
    constexpr int WSC_B   = 512;
    constexpr int WN      = BN / 2;         // 16, 32, or 64
    constexpr int NTI     = WN / 8;         // 2, 4, or 8
    constexpr int NPAIRS  = NTI / 2;        // 1, 2, or 4

    extern __shared__ __align__(16) uint8_t smem_bm[];

    if ((int) blockIdx.y >= map.hdr[1]) {
        return;
    }

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;  // 0..7
    const int mw   = warp >> 1; // 0..3 (each pair owns 2 M-slabs = 32 rows)
    const int nw   = warp & 1;  // 0..1 (interleaved 16-col groups)
    const int lane = tid & 31;
    const int g    = lane >> 2; // 0..7
    const int t    = lane & 3;  // 0..3

    const int act  = map.tiles[2 * blockIdx.y];
    const int toff = map.tiles[2 * blockIdx.y + 1];
    const int off  = map.off[act];
    const int nt   = min(BN, map.off[act + 1] - off - toff);
    const int e    = map.exps[act];
    const char * W = w_base + (int64_t) e * map.nb02;

    uint8_t * const w_buf0   = smem_bm;
    uint8_t * const x_buf0   = w_buf0 + W_SB;
    uint8_t * const adec_mem = x_buf0 + X_STAGES * X_SB;
    uint8_t * const wsc_mem  = adec_mem + ADEC_B;
    uint8_t * const lut_mem  = wsc_mem  + WSC_B;

    // Load full nk_pf_lut_blob (lut[578] + wsc[128] + em[128] = 5,264 B = 329 uint4s) into SMEM once per CTA
    {
        const uint4 * tbl_src = (const uint4 *) &g_nk_pf_blob;
        uint4 * tbl_dst       = (uint4 *) lut_mem;
        tbl_dst[tid] = __ldg(&tbl_src[tid]);
        if (tid < (int) (sizeof(nk_pf_lut_blob) / 16) - 256) {
            tbl_dst[tid + 256] = __ldg(&tbl_src[tid + 256]);
        }
    }
    const nk_pf_lut_blob * const s_blob = (const nk_pf_lut_blob *) lut_mem;
    const uint2   * const s_lut = s_blob->lut;
    const float   * const s_wsc = (const float *) s_blob->wsc;
    const uint8_t * const s_em  = s_blob->em;

    uint32_t * const adec_root_u32 = (uint32_t *) adec_mem;
    uint4    * const adec_base     = (uint4 *) adec_mem + mw * 128;
    float    * const wsc_base      = (float *) wsc_mem + mw * 32;

    const int nk64      = K >> 6; // even (K % 128 == 0 -> nk64 >= 2)
    const int nk128     = K >> 7;
    const int n_slabs   = M >> 4;
    const int m_blk     = (int) blockIdx.x * BM;
    const int slab0     = (int) blockIdx.x * 8 + mw * 2;
    const int slab1     = slab0 + 1;
    const bool slab_ok0 = slab0 < n_slabs;
    const bool slab_ok1 = slab1 < n_slabs;
    const int64_t row_bytes = stride_blk * 36;

    // Coalesced BK_W=256 (144 B/row) W loader (#pragma unroll 1 prevents ptr hoisting across K-loop -> 0 spills)
    auto load_w = [&](const int kw, const bool half_tail) {
        const int64_t k_byte = (int64_t) kw * W_ROW_B;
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
                    bm_cp16(w_buf0 + s_row * 144 + c16 * 16, src, ok);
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
                    bm_cp8(w_buf0 + s_row * 144 + c8 * 8, src, ok);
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
                        bm_cp8(w_buf0 + s_row * 144 + c8 * 8, src, ok);
                    }
                }
            }
        }
    };

    // Precompute X load state directly from map.rows (XOR-swizzled for 0 bank conflicts on ldmatrix.x4)
    const int c0_x   = tid >> 2; // 0..63
    const int p0_x   = tid & 3;  // 0..3
    const int xq_off = c0_x * 64 + (p0_x ^ ((c0_x >> 1) & 3)) * 16;
    const bool ok_x0 = (c0_x < BN) && (c0_x < nt);
    const int8_t * xq_src0 = ok_x0 ? (xq + (int64_t) map.rows[off + toff + c0_x] * K + p0_x * 16) : xq;

    constexpr bool X_TWO_PASS = (BN == 128);
    const bool ok_x1 = X_TWO_PASS && ((c0_x + 64) < nt);
    const int8_t * xq_src1 = ok_x1 ? (xq + (int64_t) map.rows[off + toff + c0_x + 64] * K + p0_x * 16) : xq;

    const bool has_xs = tid < BN;
    const bool ok_xs  = has_xs && (tid < nt);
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

    float acc[2][NTI][4];
#pragma unroll
    for (int ms = 0; ms < 2; ++ms) {
#pragma unroll
        for (int ni = 0; ni < NTI; ++ni) {
            acc[ms][ni][0] = 0.0f;
            acc[ms][ni][1] = 0.0f;
            acc[ms][ni][2] = 0.0f;
            acc[ms][ni][3] = 0.0f;
        }
    }

    // Hoisted 4x2 decode and MMA indices (identical layout to k_nk_pf_mm<64>)
    const int w_r0_off     = (mw * 32 + g + ((t & 1) ? 8 : 0)) * W_ROW_B;
    int s_mine_shift       = 8 * (2 * nw + (t >> 1));
    int adec_wr0_base      = (mw * 128 + nw * 32) * 4 + (g * 4 + (g >> 1)) * 4 + t;
    const int lane_sw      = g * 4 + (t ^ (g >> 1));
#ifndef NVFP4_BM128W_NO_SM80
    asm("" : "+r"(s_mine_shift), "+r"(adec_wr0_base));
#endif
    const int q_off = 4 + s_mine_shift;

    // Zero adec1 once for odd-slab tail (slab_ok0 && !slab_ok1) so IMMA on slab1 never reads uninitialized SMEM
    if (slab_ok0 && !slab_ok1) {
        (adec_base + 64)[nw * 32 + lane_sw] = make_uint4(0, 0, 0, 0);
    }

    const int u_ld    = lane >> 4;
    const int l7      = lane & 7;
    const int p_bit   = (lane >> 3) & 1;
    const int c_ld0   = nw * 16 + u_ld * 8 + l7;
    const int c_sw0   = (c_ld0 >> 1) & 3;
    int ldm_off0      = c_ld0 * 64 + (p_bit ^ c_sw0) * 16;
    int ldm_off1      = c_ld0 * 64 + ((2 + p_bit) ^ c_sw0) * 16;
#ifndef NVFP4_BM128W_NO_SM80
    asm("" : "+r"(ldm_off0), "+r"(ldm_off1));
#endif
    const int bias[4] = { 0x4B400000, 0x4B400000, 0x4B400000, 0x4B400000 };

    auto decode_w_sub = [&](const int sub64) {
        if (slab_ok0) {
            const uint8_t * raw_sub = w_buf0 + sub64 * 36;
            bm_decode_slab_4x2(raw_sub + w_r0_off, nw, g, t, s_mine_shift, q_off, adec_wr0_base,
                adec_root_u32, wsc_base, s_lut, s_wsc, s_em);
            if (slab_ok1) {
                bm_decode_slab_4x2(raw_sub + w_r0_off + 16 * W_ROW_B, nw, g, t, s_mine_shift, q_off, adec_wr0_base + 256,
                    adec_root_u32, wsc_base + 16, s_lut, s_wsc, s_em);
            }
        }
    };

    auto compute_k64 = [&](const int x_slot) {
        if (!slab_ok0) {
            return;
        }
        const uint8_t * st    = x_buf0 + x_slot * X_SB;
        const float   * sx    = (const float *) (st + XQ_SB);
        const uint4   * adec0 = adec_base;
        const uint4   * adec1 = adec_base + 64;

        const float dw00 = wsc_base[g];
        const float dw01 = wsc_base[g + 8];
        const float dw10 = slab_ok1 ? wsc_base[16 + g] : 0.0f;
        const float dw11 = slab_ok1 ? wsc_base[16 + g + 8] : 0.0f;

#pragma unroll
        for (int pair_idx = 0; pair_idx < NPAIRS; ++pair_idx) {
            const int c_base = (pair_idx * 2 + nw) * 16;
            if (c_base < nt) {
                int pacc0[2][4];
                int pacc1[2][4];
                const uint8_t * st_pair = st + pair_idx * 2048;

                // j = 0 (first 32 K elements)
                {
                    uint32_t b00, b01, b10, b11;
                    bm_ldm_x4(b00, b01, b10, b11, st_pair + ldm_off0);

                    const uint4 av0 = adec0[lane_sw];
                    const uint32_t a0[4] = { av0.x, av0.y, av0.z, av0.w };
                    bm_mma_init(pacc0[0], a0, b00, b01, bias);
                    bm_mma_init(pacc0[1], a0, b10, b11, bias);

                    const uint4 av1 = adec1[lane_sw];
                    const uint32_t a1[4] = { av1.x, av1.y, av1.z, av1.w };
                    bm_mma_init(pacc1[0], a1, b00, b01, bias);
                    bm_mma_init(pacc1[1], a1, b10, b11, bias);
                }

                // j = 1 (second 32 K elements)
                {
                    uint32_t b00, b01, b10, b11;
                    bm_ldm_x4(b00, b01, b10, b11, st_pair + ldm_off1);

                    const uint4 av0 = adec0[32 + lane_sw];
                    const uint32_t a0[4] = { av0.x, av0.y, av0.z, av0.w };
                    bm_mma(pacc0[0], a0, b00, b01);
                    bm_mma(pacc0[1], a0, b10, b11);

                    const uint4 av1 = adec1[32 + lane_sw];
                    const uint32_t a1[4] = { av1.x, av1.y, av1.z, av1.w };
                    bm_mma(pacc1[0], a1, b00, b01);
                    bm_mma(pacc1[1], a1, b10, b11);
                }

#pragma unroll
                for (int u = 0; u < 2; ++u) {
                    const int sx_i   = (nw * 16 + 2 * t) + pair_idx * 32 + u * 8;
                    const float2 dx  = *(const float2 *) (sx + sx_i);
                    const int ni     = pair_idx * 2 + u;
                    acc[0][ni][0] = fmaf(bm_i2f_biased(pacc0[u][0]), dw00 * dx.x, acc[0][ni][0]);
                    acc[0][ni][1] = fmaf(bm_i2f_biased(pacc0[u][1]), dw00 * dx.y, acc[0][ni][1]);
                    acc[0][ni][2] = fmaf(bm_i2f_biased(pacc0[u][2]), dw01 * dx.x, acc[0][ni][2]);
                    acc[0][ni][3] = fmaf(bm_i2f_biased(pacc0[u][3]), dw01 * dx.y, acc[0][ni][3]);
                    acc[1][ni][0] = fmaf(bm_i2f_biased(pacc1[u][0]), dw10 * dx.x, acc[1][ni][0]);
                    acc[1][ni][1] = fmaf(bm_i2f_biased(pacc1[u][1]), dw10 * dx.y, acc[1][ni][1]);
                    acc[1][ni][2] = fmaf(bm_i2f_biased(pacc1[u][2]), dw11 * dx.x, acc[1][ni][2]);
                    acc[1][ni][3] = fmaf(bm_i2f_biased(pacc1[u][3]), dw11 * dx.y, acc[1][ni][3]);
                }
            }
        }
    };

    if constexpr (X_STAGES == 3) {
        // Prologue: group 0 = {W[0], X[0]}, group 1 = {X[1]} (nk64 >= 2 guaranteed)
        load_w(0, nk128 == 1);
        load_x(0, 0);
        bm_commit();
        load_x(1, 1);
        bm_commit();
        bm_wait<1>();
        __syncthreads();

        int cur_slot = 0;
        int nxt_slot = 2;
        for (int kb = 0; kb < nk64; ++kb) {
            const int sub64 = kb & 3;
            if (sub64 == 3 && (kb + 1 < nk64)) {
                // Decode W[sub64=3] into adec/wsc, sync CTA (replaces bar64 + frees w_buf0),
                // then overlap next BK_W=256 W load + X[kb+2] load with full sub64=3 IMMA compute!
                decode_w_sub(3);
                __syncthreads();

                const int next_kw = (kb >> 2) + 1;
                load_w(next_kw, (kb + 3) >= nk64);
                bm_commit();
                if (kb + 2 < nk64) {
                    load_x(kb + 2, nxt_slot);
                    bm_commit();
                }

                compute_k64(cur_slot);

                if (kb + 2 < nk64) {
                    bm_wait<1>();
                } else {
                    bm_wait<0>();
                }
                __syncthreads();
            } else {
                if (kb + 2 < nk64) {
                    load_x(kb + 2, nxt_slot);
                    bm_commit();
                }

                decode_w_sub(sub64);
                if (slab_ok0) {
                    bm_bar64(mw);
                }

                compute_k64(cur_slot);

                if (kb + 1 < nk64) {
                    if (kb + 2 < nk64) {
                        bm_wait<1>();
                    } else {
                        bm_wait<0>();
                    }
                    __syncthreads();
                }
            }
            cur_slot = (cur_slot == 2) ? 0 : (cur_slot + 1);
            nxt_slot = (nxt_slot == 2) ? 0 : (nxt_slot + 1);
        }
    } else {
        // X_STAGES == 2 (BN=128): prologue loads W[0] + X[0]
        load_w(0, nk128 == 1);
        load_x(0, 0);
        bm_commit();
        bm_wait<0>();
        __syncthreads();

        for (int kb = 0; kb < nk64; ++kb) {
            const int x_slot = kb & 1;
            const int sub64  = kb & 3;
            if (sub64 == 3 && (kb + 1 < nk64)) {
                // Decode W[sub64=3] into adec/wsc, sync CTA (replaces bar64 + frees w_buf0),
                // then overlap next BK_W=256 W load + X[kb+1] load with full sub64=3 IMMA compute!
                decode_w_sub(3);
                __syncthreads();

                const int next_kw = (kb >> 2) + 1;
                load_x(kb + 1, x_slot ^ 1);
                load_w(next_kw, (kb + 3) >= nk64);
                bm_commit();

                compute_k64(x_slot);

                bm_wait<0>();
                __syncthreads();
            } else {
                if (kb + 1 < nk64) {
                    load_x(kb + 1, x_slot ^ 1);
                    bm_commit();
                }

                decode_w_sub(sub64);
                if (slab_ok0) {
                    bm_bar64(mw);
                }

                compute_k64(x_slot);

                if (kb + 1 < nk64) {
                    bm_wait<0>();
                    __syncthreads();
                }
            }
        }
    }

    if (!slab_ok0 || nw * 16 >= nt) {
        return;
    }

    // Recompute epilogue scalars after K-loop so none stay live across K-loop (0 stack spills at BN=128)
    const int ep_act  = map.tiles[2 * blockIdx.y];
    const int ep_toff = map.tiles[2 * blockIdx.y + 1];
    const int ep_off  = map.off[ep_act];
    const float es    = s_exp ? s_exp[map.exps[ep_act]] : 1.0f;
    const int ep_s0   = (int) blockIdx.x * 8 + mw * 2;
    const int r0_0    = ep_s0 * 16 + g;
    const int r1_0    = r0_0 + 8;
    const int r0_1    = (ep_s0 + 1) * 16 + g;
    const int r1_1    = r0_1 + 8;
    const bool scaled = s_exp != nullptr;
    const int * cols_base = map.cols + ep_off + ep_toff;
#pragma unroll
    for (int pair_idx = 0; pair_idx < NPAIRS; ++pair_idx) {
        const int c_base = (pair_idx * 2 + nw) * 16;
        if (c_base >= nt) {
            break;
        }
#pragma unroll
        for (int u = 0; u < 2; ++u) {
            const int c0 = c_base + u * 8 + 2 * t;
            const int c1 = c0 + 1;
            const int ni = pair_idx * 2 + u;
            if (c0 < nt) {
                float * yc = y + (int64_t) __ldg(&cols_base[c0]) * ldy;
                yc[r0_0] = scaled ? acc[0][ni][0] * es : acc[0][ni][0];
                yc[r1_0] = scaled ? acc[0][ni][2] * es : acc[0][ni][2];
                if (slab_ok1) {
                    yc[r0_1] = scaled ? acc[1][ni][0] * es : acc[1][ni][0];
                    yc[r1_1] = scaled ? acc[1][ni][2] * es : acc[1][ni][2];
                }
            }
            if (c1 < nt) {
                float * yc = y + (int64_t) __ldg(&cols_base[c1]) * ldy;
                yc[r0_0] = scaled ? acc[0][ni][1] * es : acc[0][ni][1];
                yc[r1_0] = scaled ? acc[0][ni][3] * es : acc[0][ni][3];
                if (slab_ok1) {
                    yc[r0_1] = scaled ? acc[1][ni][1] * es : acc[1][ni][1];
                    yc[r1_1] = scaled ? acc[1][ni][3] * es : acc[1][ni][3];
                }
            }
        }
    }
}

template <int BN, int X_STAGES, bool W_CP16, int MINB>
static void nvfp4_pf_bm128w_launch_cfg(
        const char * w, const int64_t stride_blk,
        const int8_t * xq, const float * xs,
        float * y, const int M, const int K,
        const nk_pf_map & map, const int max_tiles,
        const float * s_exp, const int device, cudaStream_t stream) {
    constexpr int smem = bm128w_smem_bytes<BN, X_STAGES>();
    // Exact sm_86 2-CTA/SM budget: 1 KB SMEM rounding + 1 KB driver per-CTA reserve <= 100 KB (max 50,176 B)
    static_assert(2 * (((smem + 1023) / 1024) * 1024 + 1024) <= 102400,
                  "NVFP4_PF_BM128W: SMEM exceeds 2-CTA/SM budget on 100 KB sm_86 (max 50,176 B)");

    static std::atomic<uint64_t> smem_cfg_set{0};
    const uint64_t dev_bit = (device >= 0 && device < 64) ? (uint64_t(1) << device) : 0;
    if (dev_bit && (smem_cfg_set.load(std::memory_order_relaxed) & dev_bit) == 0) {
        const cudaError_t e1 = cudaFuncSetAttribute(
            k_nvfp4_pf_bm128w<BN, X_STAGES, W_CP16, MINB>,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            smem);
        const cudaError_t e2 = cudaFuncSetAttribute(
            k_nvfp4_pf_bm128w<BN, X_STAGES, W_CP16, MINB>,
            cudaFuncAttributePreferredSharedMemoryCarveout,
            cudaSharedmemCarveoutMaxShared);
        int blocks_per_sm = -1;
        const cudaError_t e3 = cudaOccupancyMaxActiveBlocksPerMultiprocessor(
            &blocks_per_sm,
            k_nvfp4_pf_bm128w<BN, X_STAGES, W_CP16, MINB>,
            256,
            smem);
        if (e1 == cudaSuccess && e2 == cudaSuccess) {
            smem_cfg_set.fetch_or(dev_bit, std::memory_order_relaxed);
        } else {
            (void) cudaGetLastError();
        }
        if (e3 != cudaSuccess) {
            (void) cudaGetLastError();
        }
        GGML_LOG_WARN("[NVFP4_PF_BM128W] active: 4x2 IMMA.16832.S8 KF=64 BM=128 BN=%d BK_W=256 X_ST=%d W_CP16=%d smem=%d blocks_per_sm=%d M=%d K=%d max_tiles=%d\n",
            BN, X_STAGES, W_CP16 ? 1 : 0, smem, blocks_per_sm, M, K, max_tiles);
    }

    const dim3 grid((unsigned) ((M + 127) / 128), (unsigned) max_tiles);
    k_nvfp4_pf_bm128w<BN, X_STAGES, W_CP16, MINB><<<grid, 256, smem, stream>>>(
        w, stride_blk, xq, xs, y, M, M, K, map, s_exp);
}

void ggml_cuda_nvfp4_pf_bm128w_launch(
        const int bn,
        const char * w, const int64_t stride_blk,
        const int8_t * xq, const float * xs,
        float * y, const int M, const int K,
        const nk_pf_map & map, const int max_tiles,
        const float * s_exp, const int device, cudaStream_t stream) {
    g_nvfp4_pf_bm128w_launches.fetch_add(1, std::memory_order_relaxed);
    const bool cp16 = ((K & 255) == 0) && ((stride_blk & 3) == 0) &&
                      (((uintptr_t) w & 15u) == 0u) && ((map.nb02 & 15) == 0);

    if (bn == 32) {
        GGML_ASSERT(cp16);
        nvfp4_pf_bm128w_launch_cfg<32, 3, true, 2>(w, stride_blk, xq, xs, y, M, K, map, max_tiles, s_exp, device, stream);
    } else if (bn == 64) {
        GGML_ASSERT(cp16);
        nvfp4_pf_bm128w_launch_cfg<64, 3, true, 2>(w, stride_blk, xq, xs, y, M, K, map, max_tiles, s_exp, device, stream);
    } else {
        if (cp16) {
            nvfp4_pf_bm128w_launch_cfg<128, 2, true,  2>(w, stride_blk, xq, xs, y, M, K, map, max_tiles, s_exp, device, stream);
        } else {
            nvfp4_pf_bm128w_launch_cfg<128, 2, false, 2>(w, stride_blk, xq, xs, y, M, K, map, max_tiles, s_exp, device, stream);
        }
    }
}

#else

void ggml_cuda_nvfp4_pf_bm128w_launch(
        int, const char *, int64_t, const int8_t *, const float *,
        float *, int, int, const nk_pf_map &, int, const float *, int, cudaStream_t) {
}

#endif
