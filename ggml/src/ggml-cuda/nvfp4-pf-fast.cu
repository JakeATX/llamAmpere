// Fast Ampere (sm_80 / sm_86) NVFP4 MoE prefill GEMM (BM=128, BK=128, BN=32|64, STAGES=2).
// Clean-room direct-register decode with coalesced cp.async.ca 8B weights + cp.async.cg 16B Xq + ldmatrix.x4.

#include "nvfp4-pf-fast.cuh"

#include <atomic>
#include <cstdlib>
#include <cstdint>

static std::atomic<int64_t> g_nvfp4_pf_fast_launches{0};

bool ggml_cuda_nvfp4_moe_pf_fast_enabled() {
    static const bool en = []() {
        const char * e = getenv("GGML_CUDA_NVFP4_MOE_PF_FAST");
        return !(e && *e && atoi(e) == 0);
    }();
    return en;
}

bool ggml_cuda_nvfp4_moe_pf_fast_fuse_situ_enabled() {
    static const bool en = []() {
        if (!ggml_cuda_nvfp4_moe_pf_fast_enabled()) {
            return false;
        }
        const char * e = getenv("GGML_CUDA_NVFP4_MOE_PF_FAST_FUSE_SITU");
        return !(e && *e && atoi(e) == 0);
    }();
    return en;
}

int ggml_cuda_nvfp4_moe_pf_fast_bn_override() {
    static const int v = []() {
        const char * e = getenv("GGML_CUDA_NVFP4_MOE_PF_FAST_BN");
        if (!e || !*e) {
            return 0;
        }
        const int b = atoi(e);
        return (b == 32 || b == 64 || b == 128) ? b : 0;
    }();
    return v;
}

int ggml_cuda_nvfp4pf_min_tok() {
    return ggml_cuda_nvfp4_moe_pf_fast_enabled() ? 64 : 512;
}

int ggml_cuda_nvfp4pf_pick_bn(int64_t n_expert, int64_t n_pairs, bool use_fast) {
    if (!use_fast) {
        return n_pairs < 64 * n_expert ? 64 : 128;
    }
    const int ov = ggml_cuda_nvfp4_moe_pf_fast_bn_override();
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
    // Small-batch / low pairs-per-expert (< 32 pairs/expert): BN=32 (3 CTAs/SM, eliminates T=64..511 waste)
    if (n_pairs < 32 * n_expert && (n_expert + (n_pairs + 31) / 32) <= 65535) {
        return 32;
    }
    // Medium/large prefill (32..191 pairs/expert, covers T=512..2048 on 128e top-8): BN=64 (BM=128, BK=128, 2 CTAs/SM)
    if (n_pairs < 192 * n_expert && (n_expert + (n_pairs + 63) / 64) <= 65535) {
        return 64;
    }
    return 128;
}

int64_t ggml_cuda_nvfp4_pf_fast_count() {
    return g_nvfp4_pf_fast_launches.load(std::memory_order_relaxed);
}

bool ggml_cuda_nvfp4_pf_fast_can_run(int bn, const void * w, int64_t stride_blk, int64_t nb02) {
    return (bn == 32 || bn == 64) &&
           (stride_blk & 1) == 0 &&
           ((uintptr_t) w & 7u) == 0u &&
           (nb02 & 7) == 0;
}

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

#include "nk-pf-lut.cuh"
#include "inkglue.cuh"

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
#define NVFP4_PF_FAST_NO_SM80 1
#endif

static __device__ __forceinline__ void nvfp4_pf_cp16(void * s, const void * g, const bool pred) {
#ifdef NVFP4_PF_FAST_NO_SM80
    *(int4 *) s = pred ? *(const int4 *) g : make_int4(0, 0, 0, 0);
#else
    const unsigned sa = (unsigned) __cvta_generic_to_shared(s);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(sa), "l"(g), "r"(pred ? 16 : 0) : "memory");
#endif
}

static __device__ __forceinline__ void nvfp4_pf_cp8(void * s, const void * g, const bool pred) {
#ifdef NVFP4_PF_FAST_NO_SM80
    *(uint2 *) s = pred ? *(const uint2 *) g : make_uint2(0u, 0u);
#else
    const unsigned sa = (unsigned) __cvta_generic_to_shared(s);
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;\n" :: "r"(sa), "l"(g), "r"(pred ? 8 : 0) : "memory");
#endif
}

static __device__ __forceinline__ void nvfp4_pf_cp4(void * s, const void * g, const bool pred) {
#ifdef NVFP4_PF_FAST_NO_SM80
    *(float *) s = pred ? *(const float *) g : 0.0f;
#else
    const unsigned sa = (unsigned) __cvta_generic_to_shared(s);
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" :: "r"(sa), "l"(g), "r"(pred ? 4 : 0) : "memory");
#endif
}

static __device__ __forceinline__ void nvfp4_pf_commit() {
#ifndef NVFP4_PF_FAST_NO_SM80
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

template <int N>
static __device__ __forceinline__ void nvfp4_pf_wait() {
#ifndef NVFP4_PF_FAST_NO_SM80
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
#endif
}

static __device__ __forceinline__ void nvfp4_pf_ldmatrix_x4(
        uint32_t & r0, uint32_t & r1, uint32_t & r2, uint32_t & r3, const void * s) {
#ifdef NVFP4_PF_FAST_NO_SM80
    (void) s;
    r0 = r1 = r2 = r3 = 0u;
    __trap();
#else
    const unsigned sa = (unsigned) __cvta_generic_to_shared(s);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(sa));
#endif
}

static __device__ __forceinline__ void nvfp4_pf_mma_init(
        int (&d)[4], const uint32_t (&a)[4], const uint32_t b0, const uint32_t b1, const int (&c)[4]) {
#ifdef NVFP4_PF_FAST_NO_SM80
    (void) d; (void) a; (void) b0; (void) b1; (void) c;
    __trap();
#else
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1),
          "r"(c[0]), "r"(c[1]), "r"(c[2]), "r"(c[3]));
#endif
}

static __device__ __forceinline__ void nvfp4_pf_mma(
        int (&d)[4], const uint32_t (&a)[4], const uint32_t b0, const uint32_t b1) {
#ifdef NVFP4_PF_FAST_NO_SM80
    (void) d; (void) a; (void) b0; (void) b1;
    __trap();
#else
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#endif
}

static __device__ __forceinline__ float nvfp4_pf_i2f_biased(const int x_biased) {
    return __fsub_rn(__int_as_float(x_biased), 12582912.0f);
}

static __device__ __forceinline__ int nvfp4_pf_f2i(const float x) {
    return __float_as_int(__fadd_rn(x, 12582912.0f)) - 0x4B400000;
}

// SWAR 0x7F -> 0 (NaN scale -> 0) and strip bit 7 on all 4 UE4M3 scale bytes
static __device__ __forceinline__ uint32_t nvfp4_pf_clean_d(const uint32_t d) {
    const uint32_t x7f  = d ^ 0x7F7F7F7Fu;
    const uint32_t is7f = (~(((x7f & 0x7F7F7F7Fu) + 0x7F7F7F7Fu) | x7f)) & 0x80808080u;
    return (d & 0x7F7F7F7Fu) & ~(is7f - (is7f >> 7));
}

// Lookup exact positive int8 E2M1 table (l0, l1) for one UE4M3 sub-scale s_u relative to max m_u
static __device__ __forceinline__ uint2 nvfp4_pf_lut_lookup(
        const uint32_t em_m, const uint32_t s_u,
        const uint2 * __restrict__ s_lut, const uint8_t * __restrict__ s_em) {
    const uint32_t em_s  = (uint32_t) s_em[s_u];
    const uint32_t d_exp = (em_m >> 3) - (em_s >> 3);
    const uint32_t idx   = (s_u == 0u || d_exp > 8u) ? 576u : ((d_exp << 6) | ((em_s & 7u) << 3) | (em_m & 7u));
    return s_lut[idx];
}

// Decode 4 E2M1 nibbles (low nibbles if hi_shift == 0, high nibbles if hi_shift == 4) into 4 packed int8s (3 PRMTs)
static __device__ __forceinline__ uint32_t nvfp4_pf_dec4(
        const uint32_t q4, const uint32_t hi_shift, const uint32_t l0, const uint32_t l1) {
    const uint32_t q   = q4 >> hi_shift;
    const uint32_t b0  = q & 0x0F0F0F0Fu;
    const uint32_t b1  = b0 | (b0 >> 4);
    const uint32_t p   = __byte_perm(b1, 0u, 0x4420u);
    const uint32_t pos = __byte_perm(l0, l1, p & 0x7777u);
    const uint32_t neg = (0x80808080u - pos) ^ 0x80808080u;
    const uint32_t sel = 0x3210u | ((p & 0x8888u) >> 1);
    return __byte_perm(pos, neg, sel);
}

// Parallel warp-scan device routing for <= 512 experts (replaces serial tid==0 loop in k_nvfp4pf_route)
static __global__ void __launch_bounds__(256) k_nvfp4_pf_route_fast(
        const char * __restrict__ ids, const int64_t ids_nb0, const int64_t ids_nb1,
        const int n_used, const int n_tok, const int ne11, const int n_expert, const int bn,
        const int max_tiles, int * __restrict__ work, float * __restrict__ y, const int m,
        int8_t * __restrict__ out_xq, float * __restrict__ out_xs) {
    __shared__ int cnt[512];
    __shared__ int pos[512];
    __shared__ int wc[8];
    __shared__ int wa[8];
    __shared__ int wt[8];

    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int64_t n_pairs = (int64_t) n_used * n_tok;

    int * hdr   = work;
    int * exps  = work + 2;
    int * off   = exps + n_expert;
    int * rows  = off + n_expert + 1;
    int * cols  = rows + n_pairs;
    int * tiles = cols + n_pairs;

    auto id_of = [&](const int64_t p) {
        return *(const int32_t *) (ids + (p % n_used) * ids_nb0 + (p / n_used) * ids_nb1);
    };

    if (tid < n_expert) {
        cnt[tid] = 0;
    }
    if (tid + 256 < n_expert) {
        cnt[tid + 256] = 0;
    }
    __syncthreads();

    for (int64_t p = tid; p < n_pairs; p += 256) {
        const int e = id_of(p);
        if (e >= 0 && e < n_expert) {
            atomicAdd(&cnt[e], 1);
        }
    }
    __syncthreads();

    // Parallel block scan: 2 experts per thread (covers up to 512 experts)
    const int e0 = 2 * tid;
    const int e1 = e0 + 1;
    const int c0 = e0 < n_expert ? cnt[e0] : 0;
    const int c1 = e1 < n_expert ? cnt[e1] : 0;
    const int a0 = c0 > 0 ? 1 : 0;
    const int a1 = c1 > 0 ? 1 : 0;
    const int t0 = c0 > 0 ? (c0 + bn - 1) / bn : 0;
    const int t1 = c1 > 0 ? (c1 + bn - 1) / bn : 0;

    const int sc = c0 + c1;
    const int sa = a0 + a1;
    const int st = t0 + t1;
    int ic = sc, ia = sa, it = st;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        const int oc = __shfl_up_sync(0xffffffffu, ic, d);
        const int oa = __shfl_up_sync(0xffffffffu, ia, d);
        const int ot = __shfl_up_sync(0xffffffffu, it, d);
        if (lane >= d) {
            ic += oc;
            ia += oa;
            it += ot;
        }
    }
    if (lane == 31) {
        wc[warp] = ic;
        wa[warp] = ia;
        wt[warp] = it;
    }
    __syncthreads();

    if (warp == 0) {
        int vc = lane < 8 ? wc[lane] : 0;
        int va = lane < 8 ? wa[lane] : 0;
        int vt = lane < 8 ? wt[lane] : 0;
        const int vc0 = vc, va0 = va, vt0 = vt;
#pragma unroll
        for (int d = 1; d < 8; d <<= 1) {
            const int oc = __shfl_up_sync(0xffffffffu, vc, d);
            const int oa = __shfl_up_sync(0xffffffffu, va, d);
            const int ot = __shfl_up_sync(0xffffffffu, vt, d);
            if (lane >= d) {
                vc += oc;
                va += oa;
                vt += ot;
            }
        }
        if (lane < 8) {
            wc[lane] = vc - vc0;
            wa[lane] = va - va0;
            wt[lane] = vt - vt0;
        }
    }
    __syncthreads();

    const int pc0 = (ic - sc) + wc[warp];
    const int pa0 = (ia - sa) + wa[warp];
    const int pt0 = (it - st) + wt[warp];
    const int pc1 = pc0 + c0;
    const int pa1 = pa0 + a0;
    const int pt1 = pt0 + t0;

    if (e0 < n_expert) {
        pos[e0] = c0 > 0 ? pc0 : -1;
        if (c0 > 0) {
            exps[pa0] = e0;
            off[pa0]  = pc0;
            for (int k = 0; k < t0; ++k) {
                if (pt0 + k < max_tiles) {
                    tiles[2 * (pt0 + k) + 0] = pa0;
                    tiles[2 * (pt0 + k) + 1] = k * bn;
                }
            }
        }
    }
    if (e1 < n_expert) {
        pos[e1] = c1 > 0 ? pc1 : -1;
        if (c1 > 0) {
            exps[pa1] = e1;
            off[pa1]  = pc1;
            for (int k = 0; k < t1; ++k) {
                if (pt1 + k < max_tiles) {
                    tiles[2 * (pt1 + k) + 0] = pa1;
                    tiles[2 * (pt1 + k) + 1] = k * bn;
                }
            }
        }
    }
    if (tid == 255) {
        const int tot_c = pc1 + c1;
        const int tot_a = pa1 + a1;
        const int tot_t = pt1 + t1;
        off[tot_a] = tot_c;
        hdr[0]     = tot_a;
        hdr[1]     = min(tot_t, max_tiles);
    }
    __syncthreads();

    const int nb_out = m >> 6;
    for (int64_t p = tid; p < n_pairs; p += 256) {
        const int e = id_of(p);
        if (e >= 0 && e < n_expert) {
            const int i = atomicAdd(&pos[e], 1);
            rows[i] = (int) (p / n_used) * ne11 + (int) (p % n_used) % ne11;
            cols[i] = (int) p;
        } else {
            for (int r = 0; r < m; ++r) {
                y[p * m + r] = 0.0f;
            }
            if (out_xq && out_xs) {
                for (int r = 0; r < m; ++r) {
                    out_xq[p * m + r] = 0;
                }
                for (int kb = 0; kb < nb_out; ++kb) {
                    out_xs[p * nb_out + kb] = 0.0f;
                }
            }
        }
    }
}

// Per-stage SMEM bytes for BM=128, BK=128, BN=32|64:
//   W  : 128 rows * 72 B (2 consecutive 36B NVFP4 blocks) = 9,216 B
//   Xq : BN * 128 B (XOR-swizzled)
//   Xs : BN * (128 / KF) * 4 B
template <int KF, int BN>
static constexpr __host__ __device__ int nvfp4_pf_fast_stage_bytes() {
    return 128 * 72 + BN * 128 + BN * (128 / KF) * 4;
}

template <int KF, int BN>
static constexpr __host__ __device__ int nvfp4_pf_fast_smem_bytes() {
    return 2 * nvfp4_pf_fast_stage_bytes<KF, BN>() + (int) sizeof(nk_pf_lut_blob);
}

// BM=128, BK=128, BN=32|64, STAGES=2, 8 warps (1 warp per 16-row slab), direct-register decode.
// Bit-exact with k_nvfp4pf_mm / k_nk_pf_mm for both KF=64 and KF=32, both SITU=false and SITU=true.
// When EMIT_XQ=true (requires KF=64, SITU=true, M%128==0): epilogue writes coalesced F32 act AND quantized
// int8 (out_xq) + f32 scales (out_xs) for the 64 consecutive rows owned by this CTA (== 1 KF=64 block!).
template <int KF, int BN, bool SITU = false, bool EMIT_XQ = false, int MINB = ((BN == 32 && !EMIT_XQ) ? 3 : 2)>
static __global__ void __launch_bounds__(256, MINB) k_nvfp4_pf_fast(
        const char * __restrict__ w_all, const int64_t stride_blk,
        const int8_t * __restrict__ xq, const float * __restrict__ xs,
        float * __restrict__ y, const int64_t ldy,
        int8_t * __restrict__ out_xq, float * __restrict__ out_xs,
        const int M, const int K, const nk_pf_map map,
        const float * __restrict__ s_exp, const float s_all,
        const ink_situ_params situ = {}) {
    static_assert(KF == 32 || KF == 64, "NVFP4_PF_FAST: KF must be 32 or 64");
    static_assert(BN == 32 || BN == 64, "NVFP4_PF_FAST: BN must be 32 or 64");
    static_assert(!EMIT_XQ || (SITU && KF == 64), "NVFP4_PF_FAST: EMIT_XQ requires SITU && KF == 64");

    constexpr int NTI    = BN / 8;         // 4 (BN=32) or 8 (BN=64)
    constexpr int NPAIRS = BN / 16;        // 2 (BN=32) or 4 (BN=64)
    constexpr int SUBS   = 128 / KF;       // 2 (KF=64) or 4 (KF=32)
    constexpr int W_B    = 128 * 72;       // 9,216 B
    constexpr int X_B    = BN * 128;       // 4,096 or 8,192 B
    constexpr int STAGE  = nvfp4_pf_fast_stage_bytes<KF, BN>();

    extern __shared__ __align__(16) uint8_t smem_fast[];
    __shared__ int   scol[BN];
    __shared__ float s_oscale;

    if ((int) blockIdx.y >= map.hdr[1]) {
        return; // CTA-uniform, before any barrier
    }

    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int g    = lane >> 2;
    const int t    = lane & 3;
    const int nk   = K >> 7;               // K % 128 == 0 guarantees nk >= 1
    const int nbx  = K / KF;

    const int act  = map.tiles[2 * blockIdx.y + 0];
    const int toff = map.tiles[2 * blockIdx.y + 1];
    const int off  = map.off[act];
    const int nt   = min(BN, map.off[act + 1] - off - toff);
    const int e    = map.exps[act];
    const char * W = w_all + (int64_t) e * map.nb02;
    if (tid == 0) {
        s_oscale = s_exp ? s_exp[e] * s_all : s_all;
    }

    if (tid < BN) {
        scol[tid] = tid < nt ? map.cols[off + toff + tid] : 0;
    }

    // Load 5,264 B LUT+wsc+em blob into SMEM once per CTA
    {
        uint8_t * tbl_smem = smem_fast + 2 * STAGE;
        const uint4 * tbl_src = (const uint4 *) &g_nk_pf_blob;
        uint4 * tbl_dst = (uint4 *) tbl_smem;
        tbl_dst[tid] = __ldg(&tbl_src[tid]);
        if (tid < (int) (sizeof(nk_pf_lut_blob) / 16) - 256) {
            tbl_dst[tid + 256] = __ldg(&tbl_src[tid + 256]);
        }
    }
    __syncthreads();

    // Precompute loop-invariant weight load addresses (4x cp.async.ca 8B + 1 tail cp.async.ca 8B)
    const int64_t row_bytes = stride_blk * 36;
    const int n_slabs = M >> 4;
    const int F       = M >> 1;
    const int s0_w    = tid >> 3;          // 0..31
    const int w8_off  = (tid & 7) * 8;     // 0, 8, ..., 56

    int grow0_w;
    int grow_tail;
    int64_t w_iter_step;
    if constexpr (SITU) {
        const int w_id0  = s0_w >> 4;      // 0 or 1
        const int r_in0  = s0_w & 15;
        const int sl0    = (int) blockIdx.x * 8 + w_id0;
        grow0_w          = (r_in0 < 8) ? (sl0 * 8 + r_in0) : (F + sl0 * 8 + (r_in0 - 8));
        w_iter_step      = 16 * row_bytes; // +32 local rows == +2 slabs == +16 gate/up rows
        const int wt_id  = tid >> 4;
        const int rt_in  = tid & 15;
        const int slt    = (int) blockIdx.x * 8 + wt_id;
        grow_tail        = (rt_in < 8) ? (slt * 8 + rt_in) : (F + slt * 8 + (rt_in - 8));
    } else {
        grow0_w     = (int) blockIdx.x * 128 + s0_w;
        w_iter_step = 32 * row_bytes;
        grow_tail   = (int) blockIdx.x * 128 + tid;
    }

    const int sl_base_w = (int) blockIdx.x * 8 + (s0_w >> 4);
    uint32_t w_ok_mask = 0u;
#pragma unroll
    for (int r_it = 0; r_it < 4; ++r_it) {
        const bool ok = SITU ? ((sl_base_w + r_it * 2) < n_slabs) : ((grow0_w + r_it * 32) < M);
        if (ok) {
            w_ok_mask |= (1u << r_it);
        }
    }
    const bool ok_wtail = (tid < 128) && (SITU ? (((int) blockIdx.x * 8 + (tid >> 4)) < n_slabs) : (grow_tail < M));
    const char * w_ptr0    = W + (int64_t) grow0_w * row_bytes + w8_off;
    const char * w_ptrtail = ok_wtail ? (W + (int64_t) grow_tail * row_bytes + 64) : W;
    const int sw_off0      = s0_w * 72 + w8_off;

    // Precompute loop-invariant Xq / Xs load pointers (1 or 2 cp.async.cg 16B + <=1 cp.async.ca 4B)
    const int c0_x   = tid >> 3;           // 0..31
    const int p0_x   = tid & 7;            // 0..7
    const int xq_off = c0_x * 128 + (p0_x ^ (c0_x & 7)) * 16;
    const bool ok_x0 = c0_x < nt;
    const int8_t * xq_src0 = ok_x0 ? (xq + (int64_t) map.rows[off + toff + c0_x] * K + p0_x * 16) : xq;
    const bool ok_x1 = (BN == 64) && ((c0_x + 32) < nt);
    const int8_t * xq_src1 = xq;
    if constexpr (BN == 64) {
        if (ok_x1) {
            xq_src1 = xq + (int64_t) map.rows[off + toff + c0_x + 32] * K + p0_x * 16;
        }
    }

    const bool has_xs = tid < BN * SUBS;
    const int c_xs    = tid / SUBS;
    const int sb_xs   = tid % SUBS;
    const bool ok_xs  = has_xs && (c_xs < nt);
    const float * xs_src = ok_xs ? (xs + (int64_t) map.rows[off + toff + c_xs] * nbx + sb_xs) : xs;

    auto load_stage = [&](const int kc, const int slot) {
        uint8_t * st  = smem_fast + slot * STAGE;
        const int64_t kc72 = (int64_t) kc * 72;
#pragma unroll
        for (int r_it = 0; r_it < 4; ++r_it) {
            const bool ok = ((w_ok_mask >> r_it) & 1u) != 0u;
            nvfp4_pf_cp8(st + sw_off0 + r_it * 32 * 72,
                         ok ? (w_ptr0 + r_it * w_iter_step + kc72) : W, ok);
        }
        if (tid < 128) {
            nvfp4_pf_cp8(st + tid * 72 + 64, ok_wtail ? (w_ptrtail + kc72) : W, ok_wtail);
        }
        uint8_t * sx = st + W_B;
        nvfp4_pf_cp16(sx + xq_off, xq_src0 + (int64_t) kc * 128, ok_x0);
        if constexpr (BN == 64) {
            nvfp4_pf_cp16(sx + xq_off + 4096, xq_src1 + (int64_t) kc * 128, ok_x1);
        }
        if (has_xs) {
            float * sxd = (float *) (sx + X_B);
            nvfp4_pf_cp4(sxd + sb_xs * BN + c_xs, xs_src + (int64_t) kc * SUBS, ok_xs);
        }
    };

    float acc[NTI][4];
#pragma unroll
    for (int i = 0; i < NTI; ++i) {
        acc[i][0] = 0.0f;
        acc[i][1] = 0.0f;
        acc[i][2] = 0.0f;
        acc[i][3] = 0.0f;
    }

    // Prologue: load kc = 0 into slot 0
    load_stage(0, 0);
    nvfp4_pf_commit();

    const int slab     = (int) blockIdx.x * 8 + warp;
    const bool slab_ok = slab < n_slabs;
    const uint32_t hi_shift = (uint32_t) ((t >> 1) * 4);
    const int q_boff        = 4 + (t & 1) * 4;
    const int sw_r0_off     = (warp * 16 + g) * 72;

    // Precompute single loop-invariant ldmatrix.x4 base offset for j = 0; j = 1..3 are exact XORs (^32, ^64, ^96)
    const int u_ld     = lane >> 4;
    const int l7       = lane & 7;
    const int p_bit    = (lane >> 3) & 1;
    const int ldm_off0 = (u_ld * 8 + l7) * 128 + (p_bit ^ l7) * 16;
    const int bias[4]  = { 0x4B400000, 0x4B400000, 0x4B400000, 0x4B400000 };

    for (int kc = 0; kc < nk; ++kc) {
        nvfp4_pf_wait<0>();
        __syncthreads();
        if (kc + 1 < nk) {
            load_stage(kc + 1, (kc + 1) & 1);
            nvfp4_pf_commit();
        }

        if (slab_ok) {
            const uint8_t * st  = smem_fast + (kc & 1) * STAGE;
            const uint8_t * sx  = st + W_B;
            const float   * sxd = (const float *) (sx + X_B);
            const uint8_t * tbl_smem = smem_fast + 2 * STAGE;
            const uint2   * s_lut = (const uint2 *) tbl_smem;
            const float   * s_wsc = (const float *) (tbl_smem + 578 * sizeof(uint2));
            const uint8_t * s_em  = tbl_smem + 578 * sizeof(uint2) + 128 * sizeof(uint32_t);

            // Process 2 consecutive 64-weight NVFP4 blocks in exact order kb = 2*kc, 2*kc + 1
#pragma unroll
            for (int blk = 0; blk < 2; ++blk) {
                const uint8_t * sw0 = st + sw_r0_off + blk * 36;
                const uint8_t * sw1 = st + sw_r0_off + 8 * 72 + blk * 36;
                const uint32_t m4_0 = nvfp4_pf_clean_d(*(const uint32_t *) sw0);
                const uint32_t m4_1 = nvfp4_pf_clean_d(*(const uint32_t *) sw1);

                const uint32_t s0_0 = m4_0 & 0xFFu;
                const uint32_t s0_1 = (m4_0 >> 8) & 0xFFu;
                const uint32_t s0_2 = (m4_0 >> 16) & 0xFFu;
                const uint32_t s0_3 = m4_0 >> 24;
                const uint32_t s1_0 = m4_1 & 0xFFu;
                const uint32_t s1_1 = (m4_1 >> 8) & 0xFFu;
                const uint32_t s1_2 = (m4_1 >> 16) & 0xFFu;
                const uint32_t s1_3 = m4_1 >> 24;

                if constexpr (KF == 64) {
                    const uint32_t m_u0 = max(max(s0_0, s0_1), max(s0_2, s0_3));
                    const uint32_t m_u1 = max(max(s1_0, s1_1), max(s1_2, s1_3));
                    const float    dw0  = s_wsc[m_u0];
                    const float    dw1  = s_wsc[m_u1];
                    const uint32_t em_m0 = (uint32_t) s_em[m_u0];
                    const uint32_t em_m1 = (uint32_t) s_em[m_u1];

                    uint32_t a0[4], a1[4];
                    {
                        const uint2 l00 = nvfp4_pf_lut_lookup(em_m0, s0_0, s_lut, s_em);
                        const uint2 l10 = nvfp4_pf_lut_lookup(em_m1, s1_0, s_lut, s_em);
                        a0[0] = nvfp4_pf_dec4(*(const uint32_t *) (sw0 + q_boff),     hi_shift, l00.x, l00.y);
                        a0[1] = nvfp4_pf_dec4(*(const uint32_t *) (sw1 + q_boff),     hi_shift, l10.x, l10.y);
                        const uint2 l01 = nvfp4_pf_lut_lookup(em_m0, s0_1, s_lut, s_em);
                        const uint2 l11 = nvfp4_pf_lut_lookup(em_m1, s1_1, s_lut, s_em);
                        a0[2] = nvfp4_pf_dec4(*(const uint32_t *) (sw0 + q_boff + 8), hi_shift, l01.x, l01.y);
                        a0[3] = nvfp4_pf_dec4(*(const uint32_t *) (sw1 + q_boff + 8), hi_shift, l11.x, l11.y);
                    }
                    {
                        const uint2 l02 = nvfp4_pf_lut_lookup(em_m0, s0_2, s_lut, s_em);
                        const uint2 l12 = nvfp4_pf_lut_lookup(em_m1, s1_2, s_lut, s_em);
                        a1[0] = nvfp4_pf_dec4(*(const uint32_t *) (sw0 + q_boff + 16), hi_shift, l02.x, l02.y);
                        a1[1] = nvfp4_pf_dec4(*(const uint32_t *) (sw1 + q_boff + 16), hi_shift, l12.x, l12.y);
                        const uint2 l03 = nvfp4_pf_lut_lookup(em_m0, s0_3, s_lut, s_em);
                        const uint2 l13 = nvfp4_pf_lut_lookup(em_m1, s1_3, s_lut, s_em);
                        a1[2] = nvfp4_pf_dec4(*(const uint32_t *) (sw0 + q_boff + 24), hi_shift, l03.x, l03.y);
                        a1[3] = nvfp4_pf_dec4(*(const uint32_t *) (sw1 + q_boff + 24), hi_shift, l13.x, l13.y);
                    }

#pragma unroll
                    for (int pair_idx = 0; pair_idx < NPAIRS; ++pair_idx) {
                        if (pair_idx * 16 >= nt) {
                            break;
                        }
                        const uint8_t * sx_pair = sx + pair_idx * 2048;
                        int p0[4], p1[4];
                        uint32_t b00, b01, b10, b11;
                        nvfp4_pf_ldmatrix_x4(b00, b01, b10, b11, sx_pair + (ldm_off0 ^ (blk * 64)));
                        nvfp4_pf_mma_init(p0, a0, b00, b01, bias);
                        nvfp4_pf_mma_init(p1, a0, b10, b11, bias);
                        nvfp4_pf_ldmatrix_x4(b00, b01, b10, b11, sx_pair + (ldm_off0 ^ (blk * 64 + 32)));
                        nvfp4_pf_mma(p0, a1, b00, b01);
                        nvfp4_pf_mma(p1, a1, b10, b11);

                        const int c0 = pair_idx * 16 + 2 * t;
                        const float2 dx0 = *(const float2 *) (sxd + blk * BN + c0);
                        const float2 dx1 = *(const float2 *) (sxd + blk * BN + c0 + 8);
                        const int ni0 = pair_idx * 2;
                        const int ni1 = ni0 + 1;
                        acc[ni0][0] = fmaf(nvfp4_pf_i2f_biased(p0[0]), dw0 * dx0.x, acc[ni0][0]);
                        acc[ni0][1] = fmaf(nvfp4_pf_i2f_biased(p0[1]), dw0 * dx0.y, acc[ni0][1]);
                        acc[ni0][2] = fmaf(nvfp4_pf_i2f_biased(p0[2]), dw1 * dx0.x, acc[ni0][2]);
                        acc[ni0][3] = fmaf(nvfp4_pf_i2f_biased(p0[3]), dw1 * dx0.y, acc[ni0][3]);
                        acc[ni1][0] = fmaf(nvfp4_pf_i2f_biased(p1[0]), dw0 * dx1.x, acc[ni1][0]);
                        acc[ni1][1] = fmaf(nvfp4_pf_i2f_biased(p1[1]), dw0 * dx1.y, acc[ni1][1]);
                        acc[ni1][2] = fmaf(nvfp4_pf_i2f_biased(p1[2]), dw1 * dx1.x, acc[ni1][2]);
                        acc[ni1][3] = fmaf(nvfp4_pf_i2f_biased(p1[3]), dw1 * dx1.y, acc[ni1][3]);
                    }
                } else {
                    // KF == 32: 2 halves per 64-weight block
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        const uint32_t sa0 = h == 0 ? s0_0 : s0_2;
                        const uint32_t sb0 = h == 0 ? s0_1 : s0_3;
                        const uint32_t sa1 = h == 0 ? s1_0 : s1_2;
                        const uint32_t sb1 = h == 0 ? s1_1 : s1_3;
                        const uint32_t m_u0 = max(sa0, sb0);
                        const uint32_t m_u1 = max(sa1, sb1);
                        const float    dw0  = s_wsc[m_u0];
                        const float    dw1  = s_wsc[m_u1];
                        const uint32_t em_m0 = (uint32_t) s_em[m_u0];
                        const uint32_t em_m1 = (uint32_t) s_em[m_u1];

                        const uint2 l0a = nvfp4_pf_lut_lookup(em_m0, sa0, s_lut, s_em);
                        const uint2 l1a = nvfp4_pf_lut_lookup(em_m1, sa1, s_lut, s_em);
                        const uint2 l0b = nvfp4_pf_lut_lookup(em_m0, sb0, s_lut, s_em);
                        const uint2 l1b = nvfp4_pf_lut_lookup(em_m1, sb1, s_lut, s_em);
                        uint32_t a[4];
                        a[0] = nvfp4_pf_dec4(*(const uint32_t *) (sw0 + q_boff + h * 16),     hi_shift, l0a.x, l0a.y);
                        a[1] = nvfp4_pf_dec4(*(const uint32_t *) (sw1 + q_boff + h * 16),     hi_shift, l1a.x, l1a.y);
                        a[2] = nvfp4_pf_dec4(*(const uint32_t *) (sw0 + q_boff + h * 16 + 8), hi_shift, l0b.x, l0b.y);
                        a[3] = nvfp4_pf_dec4(*(const uint32_t *) (sw1 + q_boff + h * 16 + 8), hi_shift, l1b.x, l1b.y);

                        const int sb_idx = blk * 2 + h;
#pragma unroll
                        for (int pair_idx = 0; pair_idx < NPAIRS; ++pair_idx) {
                            if (pair_idx * 16 >= nt) {
                                break;
                            }
                            const uint8_t * sx_pair = sx + pair_idx * 2048;
                            int p0[4], p1[4];
                            uint32_t b00, b01, b10, b11;
                            nvfp4_pf_ldmatrix_x4(b00, b01, b10, b11, sx_pair + (ldm_off0 ^ (sb_idx * 32)));
                            nvfp4_pf_mma_init(p0, a, b00, b01, bias);
                            nvfp4_pf_mma_init(p1, a, b10, b11, bias);

                            const int c0 = pair_idx * 16 + 2 * t;
                            const float2 dx0 = *(const float2 *) (sxd + sb_idx * BN + c0);
                            const float2 dx1 = *(const float2 *) (sxd + sb_idx * BN + c0 + 8);
                            const int ni0 = pair_idx * 2;
                            const int ni1 = ni0 + 1;
                            acc[ni0][0] = fmaf(nvfp4_pf_i2f_biased(p0[0]), dw0 * dx0.x, acc[ni0][0]);
                            acc[ni0][1] = fmaf(nvfp4_pf_i2f_biased(p0[1]), dw0 * dx0.y, acc[ni0][1]);
                            acc[ni0][2] = fmaf(nvfp4_pf_i2f_biased(p0[2]), dw1 * dx0.x, acc[ni0][2]);
                            acc[ni0][3] = fmaf(nvfp4_pf_i2f_biased(p0[3]), dw1 * dx0.y, acc[ni0][3]);
                            acc[ni1][0] = fmaf(nvfp4_pf_i2f_biased(p1[0]), dw0 * dx1.x, acc[ni1][0]);
                            acc[ni1][1] = fmaf(nvfp4_pf_i2f_biased(p1[1]), dw0 * dx1.y, acc[ni1][1]);
                            acc[ni1][2] = fmaf(nvfp4_pf_i2f_biased(p1[2]), dw1 * dx1.x, acc[ni1][2]);
                            acc[ni1][3] = fmaf(nvfp4_pf_i2f_biased(p1[3]), dw1 * dx1.y, acc[ni1][3]);
                        }
                    }
                }
            }
        }
    }
    nvfp4_pf_wait<0>();

    const bool  scaled = (s_exp != nullptr) || (s_all != 1.0f);
    const float oscale = s_oscale;

    if constexpr (EMIT_XQ) {
        // M % 128 == 0 guaranteed by launcher -> all 8 warps have slab_ok == true; all 64 rows [bx*64..bx*64+63] live here!
        __syncthreads();
        constexpr int EPI_STRIDE = 68; // 68 floats (272 B): 16B aligned, conflict-free across cols
        float * epi = (float *) smem_fast;

#pragma unroll
        for (int i = 0; i < NTI; ++i) {
            const int c_base = i * 8 + 2 * t;
#pragma unroll
            for (int q = 0; q < 2; ++q) {
                const int c = c_base + q;
                if (c < nt) {
                    const float gv = scaled ? __fmul_rn(acc[i][q], oscale)     : acc[i][q];
                    const float uv = scaled ? __fmul_rn(acc[i][q + 2], oscale) : acc[i][q + 2];
                    epi[c * EPI_STRIDE + warp * 8 + g] = ink_situ_elem(gv, uv, situ);
                }
            }
        }
        __syncthreads();

        const int row_off = (int) blockIdx.x * 64;
        const int nb_out  = F >> 6;
        for (int c = warp; c < nt; c += 8) {
            const int col = scol[c];
            const float v0 = epi[c * EPI_STRIDE + 2 * lane];
            const float v1 = epi[c * EPI_STRIDE + 2 * lane + 1];
            *(float2 *) (y + (int64_t) col * ldy + row_off + 2 * lane) = make_float2(v0, v1);

            bool bad = !isfinite(v0) || !isfinite(v1);
            const float a0 = isfinite(v0) ? v0 : 0.0f;
            const float a1 = isfinite(v1) ? v1 : 0.0f;
            float amax = fmaxf(fabsf(a0), fabsf(a1));
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o, 32));
            }
            bad = __any_sync(0xffffffffu, bad);
            const bool  ok  = amax >= 1e-30f;
            const float inv = ok ? 127.0f / amax : 0.0f;
            const int8_t q0 = (int8_t) max(-127, min(127, nvfp4_pf_f2i(a0 * inv)));
            const int8_t q1 = (int8_t) max(-127, min(127, nvfp4_pf_f2i(a1 * inv)));
            const uint16_t q01 = (uint16_t) ((uint8_t) q0) | ((uint16_t) ((uint8_t) q1) << 8);
            *(uint16_t *) (out_xq + (int64_t) col * F + row_off + 2 * lane) = q01;
            if (lane == 0) {
                out_xs[(int64_t) col * nb_out + blockIdx.x] =
                    bad ? __int_as_float(0x7fc00000) : ok ? amax * (1.0f / 127.0f) : 0.0f;
            }
        }
        return;
    }

    if (!slab_ok) {
        return;
    }
    const int r0 = SITU ? (slab * 8 + g) : (slab * 16 + g);
    const int r1 = r0 + 8;

#pragma unroll
    for (int i = 0; i < NTI; ++i) {
        const int c = i * 8 + 2 * t;
#pragma unroll
        for (int q = 0; q < 2; ++q) {
            if (c + q < nt) {
                float * yc = y + (int64_t) scol[c + q] * ldy;
                if constexpr (SITU) {
                    const float gv = scaled ? __fmul_rn(acc[i][q], oscale)     : acc[i][q];
                    const float uv = scaled ? __fmul_rn(acc[i][q + 2], oscale) : acc[i][q + 2];
                    yc[r0] = ink_situ_elem(gv, uv, situ);
                } else {
                    yc[r0] = scaled ? acc[i][q] * oscale     : acc[i][q];
                    yc[r1] = scaled ? acc[i][q + 2] * oscale : acc[i][q + 2];
                }
            }
        }
    }
}

template <int KF, int BN, bool SITU, bool EMIT_XQ>
static void nvfp4_pf_fast_launch_impl(
        const char * w, const int64_t stride_blk,
        const int8_t * xq, const float * xs,
        float * y, int8_t * out_xq, float * out_xs,
        const int M, const int K,
        const nk_pf_map & map, const int max_tiles,
        const float * s_exp, const int device, cudaStream_t stream,
        const ink_situ_params & situ = {}) {
    constexpr int smem = nvfp4_pf_fast_smem_bytes<KF, BN>();
    constexpr int MINB = ((BN == 32 && !EMIT_XQ) ? 3 : 2);
    static_assert(smem + BN * (int) sizeof(int) <= (BN == 32 ? 34 * 1024 : 50 * 1024),
        "NVFP4_PF_FAST: SMEM exceeds target occupancy budget on 100 KB Ampere SMEM");

    static std::atomic<uint64_t> smem_cfg_set{0};
    const uint64_t dev_bit = (device >= 0 && device < 64) ? (uint64_t(1) << device) : 0;
    if (dev_bit && (smem_cfg_set.load(std::memory_order_relaxed) & dev_bit) == 0) {
        const cudaError_t err1 = cudaFuncSetAttribute(
            k_nvfp4_pf_fast<KF, BN, SITU, EMIT_XQ, MINB>,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            smem);
        const cudaError_t err2 = cudaFuncSetAttribute(
            k_nvfp4_pf_fast<KF, BN, SITU, EMIT_XQ, MINB>,
            cudaFuncAttributePreferredSharedMemoryCarveout,
            cudaSharedmemCarveoutMaxShared);
        if (err1 == cudaSuccess && err2 == cudaSuccess) {
            smem_cfg_set.fetch_or(dev_bit, std::memory_order_relaxed);
        } else {
            (void) cudaGetLastError();
        }
    }

    const dim3 grid((unsigned) ((M + 127) / 128), (unsigned) max_tiles);
    k_nvfp4_pf_fast<KF, BN, SITU, EMIT_XQ, MINB><<<grid, 256, smem, stream>>>(
        w, stride_blk, xq, xs, y, SITU ? M / 2 : M, out_xq, out_xs,
        M, K, map, s_exp, 1.0f, situ);
}

void ggml_cuda_nvfp4_pf_fast_route(
        const char * ids, const int64_t ids_nb0, const int64_t ids_nb1,
        const int n_used, const int n_tok, const int ne11, const int n_expert, const int bn, const int max_tiles,
        int * work, float * y, const int m,
        int8_t * out_xq, float * out_xs, cudaStream_t stream) {
    k_nvfp4_pf_route_fast<<<1, 256, 0, stream>>>(
        ids, ids_nb0, ids_nb1, n_used, n_tok, ne11, n_expert, bn, max_tiles,
        work, y, m, out_xq, out_xs);
}

void ggml_cuda_nvfp4_pf_fast_launch(
        const int KF, const int bn,
        const char * w, const int64_t stride_blk,
        const int8_t * xq, const float * xs,
        float * y, const int M, const int K,
        const nk_pf_map & map, const int max_tiles,
        const float * s_exp, const int device, cudaStream_t stream) {
    g_nvfp4_pf_fast_launches.fetch_add(1, std::memory_order_relaxed);
    static std::atomic<int> logged{0};
    if (logged.exchange(1) == 0) {
        GGML_LOG_WARN("[NVFP4_PF_FAST] active: KF=%d BN=%d BM=128 BK=128 STAGES=2 M=%d K=%d max_tiles=%d\n",
            KF, bn, M, K, max_tiles);
    }
    if (KF == 64) {
        if (bn == 32) {
            nvfp4_pf_fast_launch_impl<64, 32, false, false>(
                w, stride_blk, xq, xs, y, nullptr, nullptr, M, K, map, max_tiles, s_exp, device, stream);
        } else {
            nvfp4_pf_fast_launch_impl<64, 64, false, false>(
                w, stride_blk, xq, xs, y, nullptr, nullptr, M, K, map, max_tiles, s_exp, device, stream);
        }
    } else {
        if (bn == 32) {
            nvfp4_pf_fast_launch_impl<32, 32, false, false>(
                w, stride_blk, xq, xs, y, nullptr, nullptr, M, K, map, max_tiles, s_exp, device, stream);
        } else {
            nvfp4_pf_fast_launch_impl<32, 64, false, false>(
                w, stride_blk, xq, xs, y, nullptr, nullptr, M, K, map, max_tiles, s_exp, device, stream);
        }
    }
}

void ggml_cuda_nvfp4_pf_fast_launch_situ(
        const int KF, const int bn,
        const char * w, const int64_t stride_blk,
        const int8_t * xq, const float * xs,
        float * y, int8_t * out_xq, float * out_xs,
        const int M, const int K,
        const nk_pf_map & map, const int max_tiles,
        const float * s_exp, const ink_situ_params & situ, const int device, cudaStream_t stream) {
    g_nvfp4_pf_fast_launches.fetch_add(1, std::memory_order_relaxed);
    const bool emit_xq = (KF == 64) && (out_xq != nullptr) && (out_xs != nullptr) && (M % 128 == 0);
    if (emit_xq) {
        if (bn == 32) {
            nvfp4_pf_fast_launch_impl<64, 32, true, true>(
                w, stride_blk, xq, xs, y, out_xq, out_xs, M, K, map, max_tiles, s_exp, device, stream, situ);
        } else {
            nvfp4_pf_fast_launch_impl<64, 64, true, true>(
                w, stride_blk, xq, xs, y, out_xq, out_xs, M, K, map, max_tiles, s_exp, device, stream, situ);
        }
    } else if (KF == 64) {
        if (bn == 32) {
            nvfp4_pf_fast_launch_impl<64, 32, true, false>(
                w, stride_blk, xq, xs, y, nullptr, nullptr, M, K, map, max_tiles, s_exp, device, stream, situ);
        } else {
            nvfp4_pf_fast_launch_impl<64, 64, true, false>(
                w, stride_blk, xq, xs, y, nullptr, nullptr, M, K, map, max_tiles, s_exp, device, stream, situ);
        }
    } else {
        if (bn == 32) {
            nvfp4_pf_fast_launch_impl<32, 32, true, false>(
                w, stride_blk, xq, xs, y, nullptr, nullptr, M, K, map, max_tiles, s_exp, device, stream, situ);
        } else {
            nvfp4_pf_fast_launch_impl<32, 64, true, false>(
                w, stride_blk, xq, xs, y, nullptr, nullptr, M, K, map, max_tiles, s_exp, device, stream, situ);
        }
    }
}

#else

void ggml_cuda_nvfp4_pf_fast_route(
        const char *, int64_t, int64_t, int, int, int, int, int, int, int *, float *, int,
        int8_t *, float *, cudaStream_t) {
}

void ggml_cuda_nvfp4_pf_fast_launch(
        int, int, const char *, int64_t, const int8_t *, const float *,
        float *, int, int, const nk_pf_map &, int, const float *, int, cudaStream_t) {
}

void ggml_cuda_nvfp4_pf_fast_launch_situ(
        int, int, const char *, int64_t, const int8_t *, const float *,
        float *, int8_t *, float *, int, int, const nk_pf_map &, int,
        const float *, const ink_situ_params &, int, cudaStream_t) {
}

#endif
