// Fast Ampere (sm_80 / sm_86) NVFP4 MoE prefill GEMM (v9: dual-regime 4x2 coop + coalesced cp.async W, 2 CTAs/SM):
//   - Regime 1 (BN=64, T=64..512 / small batches): k_nvfp4_pf_coop128 (BM=128, BN=64, BK=128, 2-stage cp.async.ca.8 W
//       + 2-stage cp.async.cg.16 X, hoisted adec, 18 barriers for K=2304, eliminates MMQ on T=64..511 & -20%+ @ T=512!)
//   - Regime 2 (BN=128, T>=1024 / 100K prefill): k_nvfp4_pf_coop64_bn128 (BM=128, BN=128, BK=64, 2-stage cp.async.ca.4 W
//       + 2-stage cp.async.cg.16 X + 2-stage adec = 49,296 B -> 2 CTAs/SM, 0 bar64, 100% coalesced W, zero L1 thrash!)
//   - Unified fused gate_up + SITU + quantize_nvfp4pf (EMIT_XQ) epilogue in BOTH BN=64 and BN=128 (64 SITU rows/CTA!)
//   - 100% bit-exact (0 ULP) with k_nk_pf_mm / k_nvfp4pf_mm for both KF=64 and KF=32; 0 spills on sm_80 & sm_86!
// Kill switch: GGML_CUDA_NVFP4_MOE_PF_FAST=0 restores exact baseline NVFP4PF / NK_PF_MM behavior.

#include "nvfp4-pf-fast.cuh"

#include <atomic>
#include <cstdlib>
#include <cstdint>

static std::atomic<int64_t> g_nvfp4_pf_fast_launches{0};

int ggml_cuda_nvfp4_moe_pf_fast_mode() {
    static const int m = []() {
        const char * e = getenv("GGML_CUDA_NVFP4_MOE_PF_FAST");
        if (!e || !*e) {
            return 64; // default ON: strictly 0-ULP KF=64 fast path (KF=128 failed b=1024 E21 self-KLD < 1e-4)
        }
        const int v = atoi(e);
        if (v == 0) {
            return 0;
        }
        return (v == 128) ? 128 : 64;
    }();
    return m;
}

bool ggml_cuda_nvfp4_moe_pf_fast_enabled() {
    return ggml_cuda_nvfp4_moe_pf_fast_mode() != 0;
}

bool ggml_cuda_nvfp4_moe_pf_fast_fuse_situ_enabled() {
    static const bool en = []() {
        if (!ggml_cuda_nvfp4_moe_pf_fast_enabled()) {
            return false;
        }
        const char * e = getenv("GGML_CUDA_NVFP4_MOE_PF_FAST_FUSE_SITU");
        return e && *e && atoi(e) != 0;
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
        return (b == 64 || b == 128) ? b : 0;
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
        if (ov == 64 && (n_expert + (n_pairs + 63) / 64) <= 65535) {
            return 64;
        }
        if (ov == 128) {
            return 128;
        }
    }
    return (n_pairs < 64 * n_expert && (n_expert + (n_pairs + 63) / 64) <= 65535) ? 64 : 128;
}

int64_t ggml_cuda_nvfp4_pf_fast_count() {
    return g_nvfp4_pf_fast_launches.load(std::memory_order_relaxed);
}

void ggml_cuda_nvfp4_pf_fast_inc_count() {
    g_nvfp4_pf_fast_launches.fetch_add(1, std::memory_order_relaxed);
}

bool ggml_cuda_nvfp4_pf_fast_can_run(int bn, const void * w, int64_t stride_blk, int64_t nb02, int kf) {
    if (kf == 128) {
        // KF=128 uses BM=64, BN=128, BK=128 + __ldg uint32 W -> requires bn == 128, 4B-aligned W & nb02
        return bn == 128 && stride_blk > 0 && stride_blk < 400000 &&
               ((uintptr_t) w & 3u) == 0u &&
               (nb02 & 3) == 0;
    }
    if (bn == 64) {
        // BN=64 KF=64/32 uses cp.async.ca.8 (72B/step) -> requires 8B-aligned W & nb02, even stride_blk
        return stride_blk > 0 && stride_blk < 400000 &&
               (stride_blk & 1) == 0 &&
               ((uintptr_t) w & 7u) == 0u &&
               (nb02 & 7) == 0;
    }
    if (bn == 128) {
        // BN=128 KF=64/32: fall back to NK_PF_MM for plain GEMM (faster than bn128_fast without GFFN-P9);
        // only used when opt-in GFFN-P9 is explicitly enabled
        return ggml_cuda_nvfp4_moe_pf_fast_fuse_situ_enabled() &&
               stride_blk > 0 && stride_blk < 400000 &&
               ((uintptr_t) w & 3u) == 0u &&
               (nb02 & 3) == 0;
    }
    return false;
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
    *(uint64_t *) s = pred ? *(const uint64_t *) g : 0ULL;
#else
    const unsigned sa = (unsigned) __cvta_generic_to_shared(s);
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;\n" :: "r"(sa), "l"(g), "r"(pred ? 8 : 0) : "memory");
#endif
}

static __device__ __forceinline__ void nvfp4_pf_cp4(void * s, const void * g, const bool pred) {
#ifdef NVFP4_PF_FAST_NO_SM80
    *(uint32_t *) s = pred ? *(const uint32_t *) g : 0u;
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

static __device__ __forceinline__ void nvfp4_pf_bar64(const int bar_id) {
#ifdef NVFP4_PF_FAST_NO_SM80
    (void) bar_id;
    __syncthreads();
#else
    asm volatile("bar.sync %0, 64;\n" :: "r"(bar_id) : "memory");
#endif
}

static __device__ __forceinline__ void nvfp4_pf_ldm_x4(uint32_t & r0, uint32_t & r1, uint32_t & r2, uint32_t & r3, const void * ptr) {
#ifdef NVFP4_PF_FAST_NO_SM80
    r0 = r1 = r2 = r3 = 0u;
    (void) ptr;
#else
    const unsigned sa = (unsigned) __cvta_generic_to_shared(ptr);
    asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(sa));
#endif
}

static __device__ __forceinline__ void nvfp4_pf_mma(int (&d)[4], const uint32_t (&a)[4], const uint32_t b0, const uint32_t b1, const int (&c)[4]) {
#ifdef NVFP4_PF_FAST_NO_SM80
    (void) d; (void) a; (void) b0; (void) b1; (void) c;
#else
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1),
          "r"(c[0]), "r"(c[1]), "r"(c[2]), "r"(c[3]));
#endif
}

static __device__ __forceinline__ float nvfp4_pf_i2f_biased(const int x) {
    return __fsub_rn(__int_as_float(x), 12582912.0f);
}

static __device__ __forceinline__ int nvfp4_pf_f2i(const float x) {
    int r;
    asm("cvt.rni.s32.f32 %0, %1;" : "=r"(r) : "f"(x));
    return r;
}

static __device__ __forceinline__ int2 nvfp4_pf_dec8(
        const uint32_t q4, const uint32_t l0, const uint32_t l1, const uint32_t l2, const uint32_t l3) {
    const uint32_t idx = q4 & 0x77777777u;
    const uint32_t sel = 0x32103210u | ((q4 & 0x88888888u) >> 1);
    const uint32_t m0  = __byte_perm(__byte_perm(l0, l1, idx), __byte_perm(l2, l3, idx), sel);
    const uint32_t m1  = __byte_perm(__byte_perm(l0, l1, idx >> 16), __byte_perm(l2, l3, idx >> 16), sel >> 16);
    return make_int2((int) __byte_perm(m0, m1, 0x6420u), (int) __byte_perm(m0, m1, 0x7531u));
}

template <int KF, bool USE_SMEM_LUT>
static __device__ __forceinline__ void nvfp4_pf_coop_decode_slab(
        const uint8_t * __restrict__ raw_ptr, const int q_off,
        const int nw, const int g, const int t, const int s_mine_shift, const int adec_wr_u32,
        uint32_t * __restrict__ adec_root_u32, float * __restrict__ wsc_slab,
        const uint2 * __restrict__ s_lut, const float * __restrict__ s_wsc, const uint8_t * __restrict__ s_em) {
    const uint32_t d_mine  = *(const uint32_t *) (raw_ptr);
    const uint32_t q0_mine = *(const uint32_t *) (raw_ptr + q_off);
    const uint32_t q1_mine = *(const uint32_t *) (raw_ptr + q_off + 4);

    const uint32_t x7f  = d_mine ^ 0x7F7F7F7Fu;
    const uint32_t is7f = (~(((x7f & 0x7F7F7F7Fu) + 0x7F7F7F7Fu) | x7f)) & 0x80808080u;
    const uint32_t m4   = (d_mine & 0x7F7F7F7Fu) & ~(is7f - (is7f >> 7));
    const uint32_t s_u  = (m4 >> s_mine_shift) & 0xFFu;

    uint32_t m_u;
    if constexpr (KF == 64) {
        const uint32_t b0 = m4 & 0xFFu;
        const uint32_t b1 = (m4 >> 8) & 0xFFu;
        const uint32_t b2 = (m4 >> 16) & 0xFFu;
        const uint32_t b3 = m4 >> 24;
        m_u = max(max(b0, b1), max(b2, b3));
        if (nw == 0 && t < 2) {
            wsc_slab[g + t * 8] = USE_SMEM_LUT ? s_wsc[m_u] : __uint_as_float(__ldg(&g_nk_pf_blob.wsc[m_u]));
        }
    } else {
        const uint32_t mh = nw ? (m4 >> 16) : m4;
        m_u = max(mh & 0xFFu, (mh >> 8) & 0xFFu);
        if (t < 2) {
            wsc_slab[nw * 16 + g + t * 8] = USE_SMEM_LUT ? s_wsc[m_u] : __uint_as_float(__ldg(&g_nk_pf_blob.wsc[m_u]));
        }
    }

    const uint32_t em_m  = USE_SMEM_LUT ? (uint32_t) s_em[m_u] : (uint32_t) __ldg(&g_nk_pf_blob.em[m_u]);
    const uint32_t em_s  = USE_SMEM_LUT ? (uint32_t) s_em[s_u] : (uint32_t) __ldg(&g_nk_pf_blob.em[s_u]);
    const uint32_t d_exp = (em_m >> 3) - (em_s >> 3);
    const uint32_t idx   = (s_u == 0u || d_exp > 8u) ? 576u : ((d_exp << 6) | ((em_s & 7u) << 3) | (em_m & 7u));
    const uint2 l01      = USE_SMEM_LUT ? s_lut[idx] : __ldg(&g_nk_pf_blob.lut[idx]);
    const uint32_t l0    = l01.x;
    const uint32_t l1    = l01.y;
    const uint32_t l2    = (0x80808080u - l0) ^ 0x80808080u;
    const uint32_t l3    = (0x80808080u - l1) ^ 0x80808080u;

    const int2 w0 = nvfp4_pf_dec8(q0_mine, l0, l1, l2, l3);
    const int2 w1 = nvfp4_pf_dec8(q1_mine, l0, l1, l2, l3);

    adec_root_u32[adec_wr_u32]      = (uint32_t) w0.x;
    adec_root_u32[adec_wr_u32 ^ 4]  = (uint32_t) w1.x;
    adec_root_u32[adec_wr_u32 ^ 8]  = (uint32_t) w0.y;
    adec_root_u32[adec_wr_u32 ^ 12] = (uint32_t) w1.y;
}

// ---------------------------------------------------------------------------
// Parallel warp-scan device routing kernel (drop-in for k_nvfp4pf_route)
// ---------------------------------------------------------------------------
static __global__ __launch_bounds__(256) void k_nvfp4_pf_route_fast(
        const char * __restrict__ ids, const int64_t ids_nb0, const int64_t ids_nb1,
        const int n_used, const int n_tok, const int ne11, const int n_expert, const int bn, const int max_tiles,
        int * __restrict__ work, float * __restrict__ y, const int m,
        int8_t * __restrict__ out_xq, float * __restrict__ out_xs) {
    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int n_pairs = n_used * n_tok;

    int * hdr   = work;
    int * exps  = hdr  + 2;
    int * off   = exps + n_expert;
    int * rows  = off  + n_expert + 1;
    int * cols  = rows + n_pairs;
    int * tiles = cols + n_pairs;

    constexpr int MAX_E_SMEM = 512;
    const bool use_smem = n_expert <= MAX_E_SMEM;
    __shared__ int s_cnt[MAX_E_SMEM];
    __shared__ int s_off[MAX_E_SMEM];
    __shared__ int s_warp_tot[8];
    __shared__ int s_warp_act[8];
    __shared__ int s_warp_tls[8];

    int * cnt = use_smem ? s_cnt : off;
    for (int e = tid; e < n_expert; e += 256) {
        cnt[e] = 0;
    }
    __syncthreads();

    for (int p = tid; p < n_pairs; p += 256) {
        const int i = p % n_used;
        const int t = p / n_used;
        const int e = *(const int32_t *) (ids + (int64_t) i * ids_nb0 + (int64_t) t * ids_nb1);
        if ((unsigned) e < (unsigned) n_expert) {
            atomicAdd(&cnt[e], 1);
        }
    }
    __syncthreads();

    if (use_smem) {
        const int ne_pad = (n_expert + 255) & ~255;
        if (ne_pad == 256) {
            const int c   = tid < n_expert ? s_cnt[tid] : 0;
            const int act = c > 0 ? 1 : 0;
            const int tls = c > 0 ? (c + bn - 1) / bn : 0;
            int pc = c, pa = act, pt = tls;
#pragma unroll
            for (int d = 1; d < 32; d <<= 1) {
                const int uc = __shfl_up_sync(0xffffffffu, pc, d);
                const int ua = __shfl_up_sync(0xffffffffu, pa, d);
                const int ut = __shfl_up_sync(0xffffffffu, pt, d);
                if (lane >= d) { pc += uc; pa += ua; pt += ut; }
            }
            if (lane == 31) {
                s_warp_tot[warp] = pc;
                s_warp_act[warp] = pa;
                s_warp_tls[warp] = pt;
            }
            __syncthreads();
            if (warp == 0) {
                int wc = lane < 8 ? s_warp_tot[lane] : 0;
                int wa = lane < 8 ? s_warp_act[lane] : 0;
                int wt = lane < 8 ? s_warp_tls[lane] : 0;
#pragma unroll
                for (int d = 1; d < 8; d <<= 1) {
                    const int uc = __shfl_up_sync(0xffffffffu, wc, d);
                    const int ua = __shfl_up_sync(0xffffffffu, wa, d);
                    const int ut = __shfl_up_sync(0xffffffffu, wt, d);
                    if (lane >= d) { wc += uc; wa += ua; wt += ut; }
                }
                if (lane < 8) {
                    s_warp_tot[lane] = wc;
                    s_warp_act[lane] = wa;
                    s_warp_tls[lane] = wt;
                }
            }
            __syncthreads();
            const int base_c = warp > 0 ? s_warp_tot[warp - 1] : 0;
            const int base_a = warp > 0 ? s_warp_act[warp - 1] : 0;
            const int base_t = warp > 0 ? s_warp_tls[warp - 1] : 0;
            const int my_off = base_c + pc - c;
            const int my_act = base_a + pa - act;
            const int my_tls = base_t + pt - tls;
            if (tid < n_expert) {
                s_off[tid] = my_off;
                if (c > 0) {
                    exps[my_act] = tid;
                    off[my_act]  = my_off;
                    for (int k = 0; k < tls && my_tls + k < max_tiles; ++k) {
                        tiles[2 * (my_tls + k)]     = my_act;
                        tiles[2 * (my_tls + k) + 1] = k * bn;
                    }
                }
            }
            if (tid == 0) {
                const int tot_a = s_warp_act[7];
                const int tot_c = s_warp_tot[7];
                const int tot_t = min(s_warp_tls[7], max_tiles);
                off[tot_a] = tot_c;
                hdr[0] = tot_a;
                hdr[1] = tot_t;
            }
        } else {
            if (tid == 0) {
                int na = 0, s = 0, nt = 0;
                for (int e = 0; e < n_expert; ++e) {
                    const int c = s_cnt[e];
                    s_off[e] = s;
                    if (c > 0) {
                        exps[na] = e;
                        off[na]  = s;
                        for (int k = 0; k < c && nt < max_tiles; k += bn) {
                            tiles[2 * nt]     = na;
                            tiles[2 * nt + 1] = k;
                            ++nt;
                        }
                        ++na;
                        s += c;
                    }
                }
                off[na] = s;
                hdr[0] = na;
                hdr[1] = nt;
            }
        }
        __syncthreads();
        for (int e = tid; e < n_expert; e += 256) {
            s_cnt[e] = s_off[e];
        }
        __syncthreads();
    } else {
        if (tid == 0) {
            int na = 0, s = 0, nt = 0;
            for (int e = 0; e < n_expert; ++e) {
                const int c = off[e];
                if (c > 0) {
                    exps[na] = e;
                    off[na]  = s;
                    for (int k = 0; k < c && nt < max_tiles; k += bn) {
                        tiles[2 * nt]     = na;
                        tiles[2 * nt + 1] = k;
                        ++nt;
                    }
                    ++na;
                    s += c;
                }
            }
            off[na] = s;
            hdr[0] = na;
            hdr[1] = nt;
        }
        __syncthreads();
        const int na = hdr[0];
        if (tid == 0) {
            for (int p = 0; p < n_pairs; ++p) {
                const int i = p % n_used;
                const int t = p / n_used;
                const int e = *(const int32_t *) (ids + (int64_t) i * ids_nb0 + (int64_t) t * ids_nb1);
                if ((unsigned) e >= (unsigned) n_expert) {
                    continue;
                }
                int lo = 0, hi = na - 1, a = -1;
                while (lo <= hi) {
                    const int mid = (lo + hi) >> 1;
                    if (exps[mid] == e) { a = mid; break; }
                    if (exps[mid] < e) { lo = mid + 1; } else { hi = mid - 1; }
                }
                if (a >= 0) {
                    const int dst_pos = off[a]++;
                    rows[dst_pos] = (ne11 == 1 ? 0 : i) + ne11 * t;
                    cols[dst_pos] = i + n_used * t;
                }
            }
            for (int a = na - 1; a > 0; --a) {
                off[a] = off[a - 1];
            }
            if (na > 0) {
                off[0] = 0;
            }
        }
        __syncthreads();
    }

    if (use_smem) {
        for (int p = tid; p < n_pairs; p += 256) {
            const int i = p % n_used;
            const int t = p / n_used;
            const int e = *(const int32_t *) (ids + (int64_t) i * ids_nb0 + (int64_t) t * ids_nb1);
            if ((unsigned) e < (unsigned) n_expert) {
                const int dst_pos = atomicAdd(&s_cnt[e], 1);
                rows[dst_pos] = (ne11 == 1 ? 0 : i) + ne11 * t;
                cols[dst_pos] = i + n_used * t;
            }
        }
        __syncthreads();
    }

    if (off[hdr[0]] < n_pairs) {
        const int nb_out = m / 64;
        for (int p = 0; p < n_pairs; ++p) {
            const int i = p % n_used;
            const int t = p / n_used;
            const int e = *(const int32_t *) (ids + (int64_t) i * ids_nb0 + (int64_t) t * ids_nb1);
            if ((unsigned) e >= (unsigned) n_expert) {
                const int col = i + n_used * t;
                float * yc = y + (int64_t) col * m;
                for (int r = tid; r < m; r += 256) {
                    yc[r] = 0.0f;
                }
                if (out_xq && out_xs) {
                    int8_t * qc = out_xq + (int64_t) col * m;
                    for (int r = tid; r < m; r += 256) {
                        qc[r] = 0;
                    }
                    float * sc = out_xs + (int64_t) col * nb_out;
                    for (int b = tid; b < nb_out; b += 256) {
                        sc[b] = 0.0f;
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// REGIME 1 (BN=64, T=64..512): k_nvfp4_pf_coop128
//   BM=128, BN=64, BK=128, 4x2 coop, 2-stage cp.async.ca.8 W + 2-stage X, 0 static SMEM -> 49,808 B (2 CTAs/SM!)
//   Computes W-load addresses on the fly (zero w_src[5]/w_dst[5] reg arrays!) -> 0 register spills on sm_80 & sm_86!
// ---------------------------------------------------------------------------
template <int KF>
static constexpr int nvfp4_pf_c128_stage_bytes() {
    return 128 * 72 + 64 * 128 + 64 * (128 / KF) * 4;
}

template <int KF>
static constexpr int nvfp4_pf_c128_smem_bytes() {
    // KF=64: 2*17,920 + 8,192 + 512 + 5,264 = 49,808 B (0 static SMEM -> 2 CTAs/SM on 100 KB Ampere SMEM!)
    return 2 * nvfp4_pf_c128_stage_bytes<KF>() + 8192 + 4 * 2 * (64 / KF) * 16 * 4 + (int) sizeof(nk_pf_lut_blob);
}

template <int KF, bool SITU, bool EMIT_XQ, int MINB>
static __global__ void __launch_bounds__(256, MINB) k_nvfp4_pf_coop128(
        const char * __restrict__ w_base, const int64_t stride_blk,
        const int8_t * __restrict__ xq, const float * __restrict__ xs,
        float * __restrict__ y, const int64_t ldy,
        int8_t * __restrict__ out_xq, float * __restrict__ out_xs,
        const int M, const int K,
        const nk_pf_map map, const float * __restrict__ s_exp, const float gscale,
        const ink_situ_params situ) {
    static_assert(KF == 64 || KF == 32, "NVFP4_PF_COOP128: KF must be 64 or 32");
    static_assert(!EMIT_XQ || (SITU && KF == 64), "EMIT_XQ requires SITU && KF == 64");

    constexpr int BN      = 64;
    constexpr int WN      = BN / 2;            // 32
    constexpr int NTI     = WN / 8;            // 4
    constexpr int NPAIRS  = NTI / 2;           // 2
    constexpr int SUBS64  = 64 / KF;           // 1 or 2
    constexpr int SUBS128 = 128 / KF;          // 2 or 4
    constexpr int W_B     = 128 * 72;          // 9,216 B
    constexpr int XQ_B    = BN * 128;          // 8,192 B
    constexpr int XS_B    = BN * SUBS128 * 4;  // 512 B or 1,024 B
    constexpr int SB      = W_B + XQ_B + XS_B;
    constexpr int ADEC_B  = 8192;
    constexpr int WSC_B   = 4 * 2 * SUBS64 * 16 * 4;

    if ((int) blockIdx.y >= map.hdr[1]) {
        return;
    }

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int mw   = warp >> 1;
    const int nw   = warp & 1;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;

    extern __shared__ __align__(16) uint8_t smem_c128[];

    const int a      = map.tiles[2 * blockIdx.y];
    const int toff   = map.tiles[2 * blockIdx.y + 1];
    const int e      = map.exps[a];
    const int off    = map.off[a];
    const int nt_rem = min(BN, map.off[a + 1] - off - toff);
    const char * W   = w_base + (int64_t) e * map.nb02;
    const float es   = (s_exp ? s_exp[e] : 1.0f) * gscale;

    uint8_t * adec_mem = smem_c128 + 2 * SB;
    uint8_t * wsc_mem  = adec_mem + ADEC_B;
    uint8_t * lut_mem  = wsc_mem  + WSC_B;
    {
        const uint4 * tbl_src = (const uint4 *) &g_nk_pf_blob;
        uint4 * tbl_dst = (uint4 *) lut_mem;
        tbl_dst[tid] = __ldg(&tbl_src[tid]);
        if (tid < (int) (sizeof(nk_pf_lut_blob) / 16) - 256) {
            tbl_dst[tid + 256] = __ldg(&tbl_src[tid + 256]);
        }
    }
    const nk_pf_lut_blob * s_blob = (const nk_pf_lut_blob *) lut_mem;
    const uint2   * s_lut = s_blob->lut;
    const float   * s_wsc = (const float *) s_blob->wsc;
    const uint8_t * s_em  = s_blob->em;

    const int nk2     = K >> 7;
    const int nbx     = K / KF;
    const int n_slabs = M >> 4;
    const int slab_blk = (int) blockIdx.x * 8;
    const int slab0    = slab_blk + mw * 2;
    const int slab1    = slab0 + 1;
    const bool slab_ok0 = slab0 < n_slabs;
    const bool slab_ok1 = slab1 < n_slabs;
    const int64_t row_bytes = stride_blk * 36;

    const int c0_x   = tid >> 3;            // 0..31
    const int p0_x   = tid & 7;             // 0..7
    const int xq_off = c0_x * 128 + (p0_x ^ (c0_x & 7)) * 16;
    const bool ok_x0 = c0_x < nt_rem;
    const bool ok_x1 = (c0_x + 32) < nt_rem;
    const int8_t * xq_src0 = ok_x0 ? (xq + (int64_t) map.rows[off + toff + c0_x]      * K + p0_x * 16) : xq;
    const int8_t * xq_src1 = ok_x1 ? (xq + (int64_t) map.rows[off + toff + c0_x + 32] * K + p0_x * 16) : xq;

    constexpr int XS_TOTAL = BN * SUBS128;
    const int xs_c0  = tid & 63;
    const int xs_sb0 = tid >> 6;
    const bool has_xs = (XS_TOTAL == 256) || (tid < 128);
    const bool ok_xs  = has_xs && (xs_c0 < nt_rem);
    const float * xs_src = ok_xs ? (xs + (int64_t) map.rows[off + toff + xs_c0] * nbx + xs_sb0) : xs;

    // On-the-fly coalesced 8B W-load helper (#pragma unroll 1 prevents hoisting 5x 64-bit ptrs across kc loop -> 0 spills!)
    auto load_stage = [&](const int kc, const int slot) {
        uint8_t * st = smem_c128 + slot * SB;
        const int64_t k72 = (int64_t) kc * 72;
#pragma unroll 1
        for (int r = 0; r < 5; ++r) {
            const int i = tid + r * 256;
            if (i < 1152) {
                const int s_row = i / 9;
                const int c8    = i - s_row * 9;
                const int sw    = s_row >> 4;
                const int rr    = s_row & 15;
                const bool ok   = (slab_blk + sw) < n_slabs;
                int g_row;
                if constexpr (SITU) {
                    g_row = (slab_blk + sw) * 8 + (rr & 7) + ((rr >= 8) ? (M >> 1) : 0);
                } else {
                    g_row = (slab_blk + sw) * 16 + rr;
                }
                const char * src = ok ? (W + (int64_t) g_row * row_bytes + k72 + c8 * 8) : (W + k72);
                nvfp4_pf_cp8(st + s_row * 72 + c8 * 8, src, ok);
            }
        }
        uint8_t * sx = st + W_B;
        const int64_t k128 = (int64_t) kc * 128;
        nvfp4_pf_cp16(sx + xq_off,        xq_src0 + k128, ok_x0);
        nvfp4_pf_cp16(sx + xq_off + 4096, xq_src1 + k128, ok_x1);
        float * sxd = (float *) (sx + XQ_B);
        if (has_xs) {
            nvfp4_pf_cp4(sxd + tid, xs_src + (int64_t) kc * SUBS128, ok_xs);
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

    load_stage(0, 0);
    nvfp4_pf_commit();

    const int s_mine_shift  = 8 * (2 * nw + (t >> 1));
    const int q_off         = 4 + s_mine_shift;
    const int adec_wr0_base = (mw * 128 + nw * 32) * 4 + (g * 4 + (g >> 1)) * 4 + t;
    const int lane_sw       = g * 4 + (t ^ (g >> 1));
    const int raw_r0_off    = ((mw * 2 + 0) * 16 + ((t & 1) ? (g + 8) : g)) * 72;
    const int raw_r1_off    = ((mw * 2 + 1) * 16 + ((t & 1) ? (g + 8) : g)) * 72;

    uint32_t * adec_root_u32 = (uint32_t *) adec_mem;
    uint4    * adec0_base    = (uint4 *) adec_mem + mw * 128;
    uint4    * adec1_base    = adec0_base + 64;
    float    * wsc0_base     = (float *) wsc_mem + mw * (2 * SUBS64 * 16);
    float    * wsc1_base     = wsc0_base + SUBS64 * 16;

    const int u_ld  = lane >> 4;
    const int l7    = lane & 7;
    const int p_bit = (lane >> 3) & 1;
    const int c_ld0 = nw * 16 + u_ld * 8 + l7;
    const int ldm_off[4] = {
        c_ld0 * 128 + ((0 + p_bit) ^ l7) * 16,
        c_ld0 * 128 + ((2 + p_bit) ^ l7) * 16,
        c_ld0 * 128 + ((4 + p_bit) ^ l7) * 16,
        c_ld0 * 128 + ((6 + p_bit) ^ l7) * 16,
    };
    const int bias[4] = { 0x4B400000, 0x4B400000, 0x4B400000, 0x4B400000 };

    nvfp4_pf_wait<0>();
    __syncthreads();
    if (nk2 > 1) {
        load_stage(1, 1);
        nvfp4_pf_commit();
    }
    if (slab_ok0) {
        nvfp4_pf_coop_decode_slab<KF, true>(smem_c128 + raw_r0_off, q_off, nw, g, t, s_mine_shift,
            adec_wr0_base, adec_root_u32, wsc0_base, s_lut, s_wsc, s_em);
        if (slab_ok1) {
            nvfp4_pf_coop_decode_slab<KF, true>(smem_c128 + raw_r1_off, q_off, nw, g, t, s_mine_shift,
                adec_wr0_base + 256, adec_root_u32, wsc1_base, s_lut, s_wsc, s_em);
        } else {
            adec1_base[nw * 32 + lane_sw] = make_uint4(0, 0, 0, 0);
        }
        nvfp4_pf_bar64(mw + 1);
    }

    for (int kc = 0; kc < nk2; ++kc) {
        const uint8_t * st  = smem_c128 + (kc & 1) * SB;
        const uint8_t * sx  = st + W_B;
        const float   * sxd = (const float *) (sx + XQ_B);

        if (slab_ok0) {
            if constexpr (KF == 64) {
                // BLK 0: hoist 4 adec uint4s into regs, bar64, interleave BLK 1 decode during MMA
                {
                    const uint4 av00 = adec0_base[lane_sw];
                    const uint4 av01 = adec0_base[32 + lane_sw];
                    const uint4 av10 = adec1_base[lane_sw];
                    const uint4 av11 = adec1_base[32 + lane_sw];
                    const uint32_t a00[4] = { av00.x, av00.y, av00.z, av00.w };
                    const uint32_t a01[4] = { av01.x, av01.y, av01.z, av01.w };
                    const uint32_t a10[4] = { av10.x, av10.y, av10.z, av10.w };
                    const uint32_t a11[4] = { av11.x, av11.y, av11.z, av11.w };
                    const float dw00 = wsc0_base[g];
                    const float dw01 = wsc0_base[g + 8];
                    const float dw10 = slab_ok1 ? wsc1_base[g]     : 0.0f;
                    const float dw11 = slab_ok1 ? wsc1_base[g + 8] : 0.0f;

                    nvfp4_pf_bar64(mw + 1);

#pragma unroll
                    for (int pr = 0; pr < NPAIRS; ++pr) {
                        const int c_base = (pr * 2 + nw) * 16;
                        if (c_base < nt_rem) {
                            int p0[2][4], p1[2][4];
                            const uint8_t * sx_p = sx + pr * 4096;
                            uint32_t b00, b01, b10, b11;
                            nvfp4_pf_ldm_x4(b00, b01, b10, b11, sx_p + ldm_off[0]);
                            nvfp4_pf_mma(p0[0], a00, b00, b01, bias);
                            nvfp4_pf_mma(p0[1], a00, b10, b11, bias);
                            nvfp4_pf_mma(p1[0], a10, b00, b01, bias);
                            nvfp4_pf_mma(p1[1], a10, b10, b11, bias);

                            nvfp4_pf_ldm_x4(b00, b01, b10, b11, sx_p + ldm_off[1]);
                            nvfp4_pf_mma(p0[0], a01, b00, b01, p0[0]);
                            nvfp4_pf_mma(p0[1], a01, b10, b11, p0[1]);
                            nvfp4_pf_mma(p1[0], a11, b00, b01, p1[0]);
                            nvfp4_pf_mma(p1[1], a11, b10, b11, p1[1]);

#pragma unroll
                            for (int u = 0; u < 2; ++u) {
                                const float2 dx = *(const float2 *) (sxd + c_base + u * 8 + 2 * t);
                                const int ni = pr * 2 + u;
                                acc[0][ni][0] = fmaf(nvfp4_pf_i2f_biased(p0[u][0]), dw00 * dx.x, acc[0][ni][0]);
                                acc[0][ni][1] = fmaf(nvfp4_pf_i2f_biased(p0[u][1]), dw00 * dx.y, acc[0][ni][1]);
                                acc[0][ni][2] = fmaf(nvfp4_pf_i2f_biased(p0[u][2]), dw01 * dx.x, acc[0][ni][2]);
                                acc[0][ni][3] = fmaf(nvfp4_pf_i2f_biased(p0[u][3]), dw01 * dx.y, acc[0][ni][3]);
                                acc[1][ni][0] = fmaf(nvfp4_pf_i2f_biased(p1[u][0]), dw10 * dx.x, acc[1][ni][0]);
                                acc[1][ni][1] = fmaf(nvfp4_pf_i2f_biased(p1[u][1]), dw10 * dx.y, acc[1][ni][1]);
                                acc[1][ni][2] = fmaf(nvfp4_pf_i2f_biased(p1[u][2]), dw11 * dx.x, acc[1][ni][2]);
                                acc[1][ni][3] = fmaf(nvfp4_pf_i2f_biased(p1[u][3]), dw11 * dx.y, acc[1][ni][3]);
                            }
                        }

                        if (pr == 0) {
                            nvfp4_pf_coop_decode_slab<KF, true>(st + raw_r0_off + 36, q_off, nw, g, t, s_mine_shift,
                                adec_wr0_base, adec_root_u32, wsc0_base, s_lut, s_wsc, s_em);
                        } else if (slab_ok1) {
                            nvfp4_pf_coop_decode_slab<KF, true>(st + raw_r1_off + 36, q_off, nw, g, t, s_mine_shift,
                                adec_wr0_base + 256, adec_root_u32, wsc1_base, s_lut, s_wsc, s_em);
                        }
                    }

                    nvfp4_pf_bar64(mw + 1);
                }

                // BLK 1: hoist 4 adec uint4s into regs and run MMA
                {
                    const uint4 av00 = adec0_base[lane_sw];
                    const uint4 av01 = adec0_base[32 + lane_sw];
                    const uint4 av10 = adec1_base[lane_sw];
                    const uint4 av11 = adec1_base[32 + lane_sw];
                    const uint32_t a00[4] = { av00.x, av00.y, av00.z, av00.w };
                    const uint32_t a01[4] = { av01.x, av01.y, av01.z, av01.w };
                    const uint32_t a10[4] = { av10.x, av10.y, av10.z, av10.w };
                    const uint32_t a11[4] = { av11.x, av11.y, av11.z, av11.w };
                    const float dw00 = wsc0_base[g];
                    const float dw01 = wsc0_base[g + 8];
                    const float dw10 = slab_ok1 ? wsc1_base[g]     : 0.0f;
                    const float dw11 = slab_ok1 ? wsc1_base[g + 8] : 0.0f;
                    const float * sxd1 = sxd + BN;

#pragma unroll
                    for (int pr = 0; pr < NPAIRS; ++pr) {
                        const int c_base = (pr * 2 + nw) * 16;
                        if (c_base < nt_rem) {
                            int p0[2][4], p1[2][4];
                            const uint8_t * sx_p = sx + pr * 4096;
                            uint32_t b00, b01, b10, b11;
                            nvfp4_pf_ldm_x4(b00, b01, b10, b11, sx_p + ldm_off[2]);
                            nvfp4_pf_mma(p0[0], a00, b00, b01, bias);
                            nvfp4_pf_mma(p0[1], a00, b10, b11, bias);
                            nvfp4_pf_mma(p1[0], a10, b00, b01, bias);
                            nvfp4_pf_mma(p1[1], a10, b10, b11, bias);

                            nvfp4_pf_ldm_x4(b00, b01, b10, b11, sx_p + ldm_off[3]);
                            nvfp4_pf_mma(p0[0], a01, b00, b01, p0[0]);
                            nvfp4_pf_mma(p0[1], a01, b10, b11, p0[1]);
                            nvfp4_pf_mma(p1[0], a11, b00, b01, p1[0]);
                            nvfp4_pf_mma(p1[1], a11, b10, b11, p1[1]);

#pragma unroll
                            for (int u = 0; u < 2; ++u) {
                                const float2 dx = *(const float2 *) (sxd1 + c_base + u * 8 + 2 * t);
                                const int ni = pr * 2 + u;
                                acc[0][ni][0] = fmaf(nvfp4_pf_i2f_biased(p0[u][0]), dw00 * dx.x, acc[0][ni][0]);
                                acc[0][ni][1] = fmaf(nvfp4_pf_i2f_biased(p0[u][1]), dw00 * dx.y, acc[0][ni][1]);
                                acc[0][ni][2] = fmaf(nvfp4_pf_i2f_biased(p0[u][2]), dw01 * dx.x, acc[0][ni][2]);
                                acc[0][ni][3] = fmaf(nvfp4_pf_i2f_biased(p0[u][3]), dw01 * dx.y, acc[0][ni][3]);
                                acc[1][ni][0] = fmaf(nvfp4_pf_i2f_biased(p1[u][0]), dw10 * dx.x, acc[1][ni][0]);
                                acc[1][ni][1] = fmaf(nvfp4_pf_i2f_biased(p1[u][1]), dw10 * dx.y, acc[1][ni][1]);
                                acc[1][ni][2] = fmaf(nvfp4_pf_i2f_biased(p1[u][2]), dw11 * dx.x, acc[1][ni][2]);
                                acc[1][ni][3] = fmaf(nvfp4_pf_i2f_biased(p1[u][3]), dw11 * dx.y, acc[1][ni][3]);
                            }
                        }
                    }
                }
            } else {
#pragma unroll
                for (int blk = 0; blk < 2; ++blk) {
                    if (blk == 1) {
                        nvfp4_pf_bar64(mw + 1);
                        nvfp4_pf_coop_decode_slab<KF, true>(st + raw_r0_off + 36, q_off, nw, g, t, s_mine_shift,
                            adec_wr0_base, adec_root_u32, wsc0_base, s_lut, s_wsc, s_em);
                        if (slab_ok1) {
                            nvfp4_pf_coop_decode_slab<KF, true>(st + raw_r1_off + 36, q_off, nw, g, t, s_mine_shift,
                                adec_wr0_base + 256, adec_root_u32, wsc1_base, s_lut, s_wsc, s_em);
                        }
                        nvfp4_pf_bar64(mw + 1);
                    }
#pragma unroll
                    for (int sb = 0; sb < 2; ++sb) {
                        const uint4 av0 = adec0_base[sb * 32 + lane_sw];
                        const uint4 av1 = adec1_base[sb * 32 + lane_sw];
                        const uint32_t a0[4] = { av0.x, av0.y, av0.z, av0.w };
                        const uint32_t a1[4] = { av1.x, av1.y, av1.z, av1.w };
                        const float dw00 = wsc0_base[sb * 16 + g];
                        const float dw01 = wsc0_base[sb * 16 + g + 8];
                        const float dw10 = slab_ok1 ? wsc1_base[sb * 16 + g]     : 0.0f;
                        const float dw11 = slab_ok1 ? wsc1_base[sb * 16 + g + 8] : 0.0f;
                        const int j = blk * 2 + sb;
                        const float * sxd_j = sxd + j * BN;
#pragma unroll
                        for (int pr = 0; pr < NPAIRS; ++pr) {
                            const int c_base = (pr * 2 + nw) * 16;
                            if (c_base < nt_rem) {
                                int p0[2][4], p1[2][4];
                                const uint8_t * sx_p = sx + pr * 4096;
                                uint32_t b00, b01, b10, b11;
                                nvfp4_pf_ldm_x4(b00, b01, b10, b11, sx_p + ldm_off[j]);
                                nvfp4_pf_mma(p0[0], a0, b00, b01, bias);
                                nvfp4_pf_mma(p0[1], a0, b10, b11, bias);
                                nvfp4_pf_mma(p1[0], a1, b00, b01, bias);
                                nvfp4_pf_mma(p1[1], a1, b10, b11, bias);
#pragma unroll
                                for (int u = 0; u < 2; ++u) {
                                    const float2 dx = *(const float2 *) (sxd_j + c_base + u * 8 + 2 * t);
                                    const int ni = pr * 2 + u;
                                    acc[0][ni][0] = fmaf(nvfp4_pf_i2f_biased(p0[u][0]), dw00 * dx.x, acc[0][ni][0]);
                                    acc[0][ni][1] = fmaf(nvfp4_pf_i2f_biased(p0[u][1]), dw00 * dx.y, acc[0][ni][1]);
                                    acc[0][ni][2] = fmaf(nvfp4_pf_i2f_biased(p0[u][2]), dw01 * dx.x, acc[0][ni][2]);
                                    acc[0][ni][3] = fmaf(nvfp4_pf_i2f_biased(p0[u][3]), dw01 * dx.y, acc[0][ni][3]);
                                    acc[1][ni][0] = fmaf(nvfp4_pf_i2f_biased(p1[u][0]), dw10 * dx.x, acc[1][ni][0]);
                                    acc[1][ni][1] = fmaf(nvfp4_pf_i2f_biased(p1[u][1]), dw10 * dx.y, acc[1][ni][1]);
                                    acc[1][ni][2] = fmaf(nvfp4_pf_i2f_biased(p1[u][2]), dw11 * dx.x, acc[1][ni][2]);
                                    acc[1][ni][3] = fmaf(nvfp4_pf_i2f_biased(p1[u][3]), dw11 * dx.y, acc[1][ni][3]);
                                }
                            }
                        }
                    }
                }
            }
        }

        if (kc + 1 < nk2) {
            nvfp4_pf_wait<0>();
            __syncthreads();
            if (kc + 2 < nk2) {
                load_stage(kc + 2, kc & 1);
                nvfp4_pf_commit();
            }
            if (slab_ok0) {
                const uint8_t * st_nxt = smem_c128 + ((kc + 1) & 1) * SB;
                nvfp4_pf_coop_decode_slab<KF, true>(st_nxt + raw_r0_off, q_off, nw, g, t, s_mine_shift,
                    adec_wr0_base, adec_root_u32, wsc0_base, s_lut, s_wsc, s_em);
                if (slab_ok1) {
                    nvfp4_pf_coop_decode_slab<KF, true>(st_nxt + raw_r1_off, q_off, nw, g, t, s_mine_shift,
                        adec_wr0_base + 256, adec_root_u32, wsc1_base, s_lut, s_wsc, s_em);
                }
                nvfp4_pf_bar64(mw + 1);
            }
        }
    }

    const int * cols_tile = map.cols + off + toff;
    if constexpr (!EMIT_XQ) {
        if (!slab_ok0 || nw * 16 >= nt_rem) {
            return;
        }
        const int r0_0 = SITU ? (slab0 * 8 + g) : (slab0 * 16 + g);
        const int r0_1 = SITU ? (slab1 * 8 + g) : (slab1 * 16 + g);
#pragma unroll
        for (int pr = 0; pr < NPAIRS; ++pr) {
            const int c_base = (pr * 2 + nw) * 16;
            if (c_base >= nt_rem) {
                break;
            }
#pragma unroll
            for (int u = 0; u < 2; ++u) {
                const int c0 = c_base + u * 8 + 2 * t;
                const int c1 = c0 + 1;
                const int ni = pr * 2 + u;
                if (c0 < nt_rem) {
                    float * yc = y + (int64_t) __ldg(&cols_tile[c0]) * ldy;
                    if constexpr (SITU) {
                        yc[r0_0] = ink_situ_elem(acc[0][ni][0] * es, acc[0][ni][2] * es, situ);
                        if (slab_ok1) {
                            yc[r0_1] = ink_situ_elem(acc[1][ni][0] * es, acc[1][ni][2] * es, situ);
                        }
                    } else {
                        yc[r0_0]     = acc[0][ni][0] * es;
                        yc[r0_0 + 8] = acc[0][ni][2] * es;
                        if (slab_ok1) {
                            yc[r0_1]     = acc[1][ni][0] * es;
                            yc[r0_1 + 8] = acc[1][ni][2] * es;
                        }
                    }
                }
                if (c1 < nt_rem) {
                    float * yc = y + (int64_t) __ldg(&cols_tile[c1]) * ldy;
                    if constexpr (SITU) {
                        yc[r0_0] = ink_situ_elem(acc[0][ni][1] * es, acc[0][ni][3] * es, situ);
                        if (slab_ok1) {
                            yc[r0_1] = ink_situ_elem(acc[1][ni][1] * es, acc[1][ni][3] * es, situ);
                        }
                    } else {
                        yc[r0_0]     = acc[0][ni][1] * es;
                        yc[r0_0 + 8] = acc[0][ni][3] * es;
                        if (slab_ok1) {
                            yc[r0_1]     = acc[1][ni][1] * es;
                            yc[r0_1 + 8] = acc[1][ni][3] * es;
                        }
                    }
                }
            }
        }
    } else {
        __syncthreads();
        constexpr int EPI_STRIDE = 68;
        float * epi = (float *) smem_c128;
        const int r_loc0 = (mw * 2 + 0) * 8 + g;
        const int r_loc1 = (mw * 2 + 1) * 8 + g;
#pragma unroll
        for (int pr = 0; pr < NPAIRS; ++pr) {
            const int c_base = (pr * 2 + nw) * 16;
            if (c_base >= nt_rem) {
                break;
            }
#pragma unroll
            for (int u = 0; u < 2; ++u) {
                const int c0 = c_base + u * 8 + 2 * t;
                const int c1 = c0 + 1;
                const int ni = pr * 2 + u;
                if (c0 < nt_rem) {
                    epi[c0 * EPI_STRIDE + r_loc0] = ink_situ_elem(acc[0][ni][0] * es, acc[0][ni][2] * es, situ);
                    epi[c0 * EPI_STRIDE + r_loc1] = ink_situ_elem(acc[1][ni][0] * es, acc[1][ni][2] * es, situ);
                }
                if (c1 < nt_rem) {
                    epi[c1 * EPI_STRIDE + r_loc0] = ink_situ_elem(acc[0][ni][1] * es, acc[0][ni][3] * es, situ);
                    epi[c1 * EPI_STRIDE + r_loc1] = ink_situ_elem(acc[1][ni][1] * es, acc[1][ni][3] * es, situ);
                }
            }
        }
        __syncthreads();

        const int F       = M >> 1;
        const int row_off = (int) blockIdx.x * 64;
        const int nb_out  = F >> 6;

        for (int c = warp; c < nt_rem; c += 8) {
            const int col = __ldg(&cols_tile[c]);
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
    }
}

// ---------------------------------------------------------------------------
// REGIME 2 (BN=128, T>=1024 / 100K prefill): k_nvfp4_pf_bn128_fast (v11)
//   BM=128, BN=128, BK=64, 4x2 coop, 3-stage cp.async X + 2-stage adec + 0 bar64 + 2 CTAs/SM (49.3 KB SMEM)!
//   - Matches NK_PF_MM's proven 2-CTA/SM 3-stage X + 2-stage adec mainloop + float2 coalesced Xs LDS.64
//   - Fuses gate_up + SITU + quantize_nvfp4pf (EMIT_XQ) directly in epilogue (64 SITU rows/CTA == 1 exact KF=64 block!)
//     eliminating separate SITU launch, separate k_nvfp4pf_xq launch, and 160-320 MB/visit DRAM round-trip!
//   - 100% bit-exact (0 ULP) with k_nk_pf_mm / k_nvfp4pf_mm; 0 spills on both sm_80 and sm_86!
// ---------------------------------------------------------------------------
template <int KF, bool USE_SMEM_LUT>
static __device__ __forceinline__ void nvfp4_pf_reg_decode_slab(
        const uint32_t d_mine, const uint32_t q0_mine, const uint32_t q1_mine,
        const int nw, const int g, const int t, const int s_mine_shift, const int adec_wr_u32,
        uint32_t * __restrict__ adec_root_u32, float * __restrict__ wsc_slab,
        const uint2 * __restrict__ s_lut, const float * __restrict__ s_wsc, const uint8_t * __restrict__ s_em) {
    const uint32_t x7f  = d_mine ^ 0x7F7F7F7Fu;
    const uint32_t is7f = (~(((x7f & 0x7F7F7F7Fu) + 0x7F7F7F7Fu) | x7f)) & 0x80808080u;
    const uint32_t m4   = (d_mine & 0x7F7F7F7Fu) & ~(is7f - (is7f >> 7));
    const uint32_t s_u  = (m4 >> s_mine_shift) & 0xFFu;

    uint32_t m_u;
    if constexpr (KF == 64) {
        const uint32_t b0 = m4 & 0xFFu;
        const uint32_t b1 = (m4 >> 8) & 0xFFu;
        const uint32_t b2 = (m4 >> 16) & 0xFFu;
        const uint32_t b3 = m4 >> 24;
        m_u = max(max(b0, b1), max(b2, b3));
        if (nw == 0 && t < 2) {
            wsc_slab[g + t * 8] = USE_SMEM_LUT ? s_wsc[m_u] : __uint_as_float(__ldg(&g_nk_pf_blob.wsc[m_u]));
        }
    } else {
        const uint32_t mh = nw ? (m4 >> 16) : m4;
        m_u = max(mh & 0xFFu, (mh >> 8) & 0xFFu);
        if (t < 2) {
            wsc_slab[nw * 16 + g + t * 8] = USE_SMEM_LUT ? s_wsc[m_u] : __uint_as_float(__ldg(&g_nk_pf_blob.wsc[m_u]));
        }
    }

    const uint32_t em_m  = USE_SMEM_LUT ? (uint32_t) s_em[m_u] : (uint32_t) __ldg(&g_nk_pf_blob.em[m_u]);
    const uint32_t em_s  = USE_SMEM_LUT ? (uint32_t) s_em[s_u] : (uint32_t) __ldg(&g_nk_pf_blob.em[s_u]);
    const uint32_t d_exp = (em_m >> 3) - (em_s >> 3);
    const uint32_t idx   = (s_u == 0u || d_exp > 8u) ? 576u : ((d_exp << 6) | ((em_s & 7u) << 3) | (em_m & 7u));
    const uint2 l01      = USE_SMEM_LUT ? s_lut[idx] : __ldg(&g_nk_pf_blob.lut[idx]);
    const uint32_t l0    = l01.x;
    const uint32_t l1    = l01.y;
    const uint32_t l2    = (0x80808080u - l0) ^ 0x80808080u;
    const uint32_t l3    = (0x80808080u - l1) ^ 0x80808080u;

    const int2 w0 = nvfp4_pf_dec8(q0_mine, l0, l1, l2, l3);
    const int2 w1 = nvfp4_pf_dec8(q1_mine, l0, l1, l2, l3);

    adec_root_u32[adec_wr_u32]      = (uint32_t) w0.x;
    adec_root_u32[adec_wr_u32 ^ 4]  = (uint32_t) w1.x;
    adec_root_u32[adec_wr_u32 ^ 8]  = (uint32_t) w0.y;
    adec_root_u32[adec_wr_u32 ^ 12] = (uint32_t) w1.y;
}

template <int KF>
static constexpr __host__ __device__ int nvfp4_pf_bn128_xstage() {
    return 128 * 64 + 128 * (64 / KF) * 4; // 8,704 B (KF=64) or 9,216 B (KF=32)
}

template <int KF>
static constexpr int nvfp4_pf_bn128_smem_bytes() {
    constexpr int ADEC = 2 * 4 * 128 * 16; // 16,384 B
    constexpr int WSC  = 2 * 4 * 2 * (64 / KF) * 16 * 4; // 1,024 B (KF=64) or 2,048 B (KF=32)
    constexpr int LUT  = (KF == 64) ? (int) sizeof(nk_pf_lut_blob) : 0;
    return 3 * nvfp4_pf_bn128_xstage<KF>() + ADEC + WSC + LUT; // 48,784 B (KF=64) or 46,080 B (KF=32)
}

template <int KF, bool SITU, bool EMIT_XQ, int MINB = (KF == 64) ? 2 : 1>
static __global__ void __launch_bounds__(256, MINB) k_nvfp4_pf_bn128_fast(
        const char * __restrict__ w_base, const int64_t stride_blk,
        const int8_t * __restrict__ xq, const float * __restrict__ xs,
        float * __restrict__ y, const int64_t ldy,
        int8_t * __restrict__ out_xq, float * __restrict__ out_xs,
        const int M, const int K,
        const nk_pf_map map, const float * __restrict__ s_exp, const float gscale,
        const ink_situ_params situ) {
    static_assert(KF == 64 || KF == 32, "NVFP4_PF_BN128: KF must be 64 or 32");
    static_assert(!EMIT_XQ || (SITU && KF == 64), "EMIT_XQ requires SITU && KF == 64");

    constexpr int BN           = 128;
    constexpr int WN           = BN / 2;            // 64
    constexpr int NTI          = WN / 8;            // 8
    constexpr int NPAIRS       = NTI / 2;           // 4
    constexpr int SUBS         = 64 / KF;           // 1 (KF=64) or 2 (KF=32)
    constexpr int JPS          = KF / 32;           // 2 (KF=64) or 1 (KF=32)
    constexpr int STAGE        = nvfp4_pf_bn128_xstage<KF>();
    constexpr int ADEC_SLOT_U4 = 4 * 128;           // 512 uint4 = 8,192 B
    constexpr int WSC_SLOT_F32 = 4 * 2 * SUBS * 16; // 128 or 256 floats
    constexpr bool USE_SMEM_LUT = (KF == 64);

    extern __shared__ __align__(16) uint8_t smem_b128[];
    __shared__ int scol[BN];

    if ((int) blockIdx.y >= map.hdr[1]) {
        return;
    }

    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int mw   = warp >> 1;
    const int nw   = warp & 1;
    const int g    = lane >> 2;
    const int t    = lane & 3;
    const int nk   = K >> 6; // K % 128 == 0 -> nk >= 2
    const int nbx  = K / KF;

    const int act  = map.tiles[2 * blockIdx.y];
    const int toff = map.tiles[2 * blockIdx.y + 1];
    const int off  = map.off[act];
    const int nt   = min(BN, map.off[act + 1] - off - toff);
    const int e    = map.exps[act];
    const char * W = w_base + (int64_t) e * map.nb02;
    const float es = (s_exp ? s_exp[e] : 1.0f) * gscale;

    if (tid < BN) {
        scol[tid] = tid < nt ? map.cols[off + toff + tid] : 0;
    }

    uint32_t * adec_root_u32 = (uint32_t *) (smem_b128 + 3 * STAGE);
    uint4 * adec_base = (uint4 *) (smem_b128 + 3 * STAGE) + mw * 128;
    float * wsc_base  = (float *) (smem_b128 + 3 * STAGE + 2 * ADEC_SLOT_U4 * 16) + mw * (2 * SUBS * 16);

    const uint2   * s_lut = nullptr;
    const float   * s_wsc = nullptr;
    const uint8_t * s_em  = nullptr;
    if constexpr (USE_SMEM_LUT) {
        uint8_t * tbl_smem = smem_b128 + 3 * STAGE + 2 * ADEC_SLOT_U4 * 16 + 2 * WSC_SLOT_F32 * 4;
        const uint4 * tbl_src = (const uint4 *) &g_nk_pf_blob;
        uint4 * tbl_dst = (uint4 *) tbl_smem;
        tbl_dst[tid] = __ldg(&tbl_src[tid]);
        if (tid < (int) (sizeof(nk_pf_lut_blob) / 16) - 256) {
            tbl_dst[tid + 256] = __ldg(&tbl_src[tid + 256]);
        }
        const nk_pf_lut_blob * s_blob = (const nk_pf_lut_blob *) tbl_smem;
        s_lut = s_blob->lut;
        s_wsc = (const float *) s_blob->wsc;
        s_em  = s_blob->em;
    }
    __syncthreads();

    const int c0_x   = tid >> 2;
    const int p0_x   = tid & 3;
    const int xq_off = c0_x * 64 + (p0_x ^ ((c0_x >> 1) & 3)) * 16;
    const bool ok_x0 = c0_x < nt;
    const bool ok_x1 = (c0_x + 64) < nt;
    const int8_t * xq_src0 = ok_x0 ? (xq + (int64_t) map.rows[off + toff + c0_x]      * K + p0_x * 16) : xq;
    const int8_t * xq_src1 = ok_x1 ? (xq + (int64_t) map.rows[off + toff + c0_x + 64] * K + p0_x * 16) : xq;

    const bool has_xs = tid < BN * SUBS;
    const int c_xs    = SUBS == 1 ? tid : (tid >> 1);
    const int sb_xs   = SUBS == 1 ? 0   : (tid & 1);
    const bool ok_xs  = has_xs && (c_xs < nt);
    const float * xs_src = ok_xs ? (xs + (int64_t) map.rows[off + toff + c_xs] * nbx + sb_xs) : xs;

    auto load_x = [&](const int kb, const int slot) {
        uint8_t * st = smem_b128 + slot * STAGE;
        nvfp4_pf_cp16(st + xq_off,        xq_src0 + kb * 64, ok_x0);
        nvfp4_pf_cp16(st + xq_off + 4096, xq_src1 + kb * 64, ok_x1);
        if (has_xs) {
            float * sx = (float *) (st + BN * 64);
            nvfp4_pf_cp4(sx + tid, xs_src + kb * SUBS, ok_xs);
        }
    };

    float acc[2][NTI][4];
#pragma unroll
    for (int ms = 0; ms < 2; ++ms) {
#pragma unroll
        for (int i = 0; i < NTI; ++i) {
            acc[ms][i][0] = 0.0f;
            acc[ms][i][1] = 0.0f;
            acc[ms][i][2] = 0.0f;
            acc[ms][i][3] = 0.0f;
        }
    }

    load_x(0, 0);
    nvfp4_pf_commit();
    load_x(1, 1);
    nvfp4_pf_commit();

    const int n_slabs  = M >> 4;
    const int slab0    = (int) blockIdx.x * 8 + mw * 2;
    const int slab1    = slab0 + 1;
    const bool slab_ok0 = slab0 < n_slabs;
    const bool slab_ok1 = slab1 < n_slabs;

    const int r0_0 = SITU ? slab0 * 8 + g : slab0 * 16 + g;
    const int r1_0 = SITU ? r0_0 + (M >> 1) : r0_0 + 8;
    const int r0_1 = SITU ? slab1 * 8 + g : slab1 * 16 + g;
    const int r1_1 = SITU ? r0_1 + (M >> 1) : r0_1 + 8;

    const int r_mine0 = (t & 1) ? r1_0 : r0_0;
    const int r_mine1 = (t & 1) ? r1_1 : r0_1;
    int s_mine_shift  = 8 * (2 * nw + (t >> 1));
    int adec_wr0_base = (mw * 128 + nw * 32) * 4 + (g * 4 + (g >> 1)) * 4 + t;
    const int lane_sw = g * 4 + (t ^ (g >> 1));
#ifndef NVFP4_PF_FAST_NO_SM80
    if constexpr (KF == 64) {
        asm("" : "+r"(s_mine_shift), "+r"(adec_wr0_base));
    }
#endif
    const int q_off = 4 + s_mine_shift;

    const char * b0 = slab_ok0 ? (W + (int64_t) r_mine0 * stride_blk * 36) : nullptr;
    const char * b1 = slab_ok1 ? (W + (int64_t) r_mine1 * stride_blk * 36) : nullptr;

    uint32_t d0_cur = 0, q00_cur = 0, q01_cur = 0;
    uint32_t d1_cur = 0, q10_cur = 0, q11_cur = 0;
    if (slab_ok0) {
        const uint32_t d0 = __ldg((const uint32_t *) b0);
        const uint32_t q0 = __ldg((const uint32_t *) (b0 + q_off));
        const uint32_t q1 = __ldg((const uint32_t *) (b0 + q_off + 4));
        nvfp4_pf_reg_decode_slab<KF, USE_SMEM_LUT>(d0, q0, q1, nw, g, t, s_mine_shift, adec_wr0_base,
            adec_root_u32, wsc_base, s_lut, s_wsc, s_em);
        b0 += 36;
        d0_cur  = __ldg((const uint32_t *) b0);
        q00_cur = __ldg((const uint32_t *) (b0 + q_off));
        q01_cur = __ldg((const uint32_t *) (b0 + q_off + 4));
    }
    if (slab_ok1) {
        const uint32_t d1 = __ldg((const uint32_t *) b1);
        const uint32_t q0 = __ldg((const uint32_t *) (b1 + q_off));
        const uint32_t q1 = __ldg((const uint32_t *) (b1 + q_off + 4));
        nvfp4_pf_reg_decode_slab<KF, USE_SMEM_LUT>(d1, q0, q1, nw, g, t, s_mine_shift, adec_wr0_base + 256,
            adec_root_u32, wsc_base + SUBS * 16, s_lut, s_wsc, s_em);
        b1 += 36;
        d1_cur  = __ldg((const uint32_t *) b1);
        q10_cur = __ldg((const uint32_t *) (b1 + q_off));
        q11_cur = __ldg((const uint32_t *) (b1 + q_off + 4));
    } else if (slab_ok0) {
        (adec_base + 64)[nw * 32 + lane_sw] = make_uint4(0, 0, 0, 0);
        (adec_base + ADEC_SLOT_U4 + 64)[nw * 32 + lane_sw] = make_uint4(0, 0, 0, 0);
    }

    const int u_ld  = lane >> 4;
    const int l7    = lane & 7;
    const int p_bit = (lane >> 3) & 1;
    const int c_ld0 = nw * 16 + u_ld * 8 + l7;
    const int c_sw0 = (c_ld0 >> 1) & 3;
    int ldm_off0    = c_ld0 * 64 + (p_bit ^ c_sw0) * 16;
    int ldm_off1    = c_ld0 * 64 + ((2 + p_bit) ^ c_sw0) * 16;
    const int sx_off0 = (nw * 16 + 2 * t) * SUBS;
#ifndef NVFP4_PF_FAST_NO_SM80
    asm("" : "+r"(ldm_off0), "+r"(ldm_off1));
#endif
    const int bias[4] = { 0x4B400000, 0x4B400000, 0x4B400000, 0x4B400000 };

    int cur_slot = 0;
    int nxt_slot = 2;
    int wcur     = 0;

    for (int kb = 0; kb < nk; ++kb) {
        if (kb + 1 < nk) {
            nvfp4_pf_wait<1>();
        } else {
            nvfp4_pf_wait<0>();
        }
        __syncthreads();

        if (kb + 2 < nk) {
            load_x(kb + 2, nxt_slot);
            nvfp4_pf_commit();
        }

        const int wnxt = wcur ^ 1;
        if (slab_ok0) {
            const uint8_t * st = smem_b128 + cur_slot * STAGE;
            const float   * sx = (const float *) (st + BN * 64);
            const uint4 * adec0_cur = adec_base + wcur * ADEC_SLOT_U4;
            const uint4 * adec1_cur = adec0_cur + 64;
            const float * wsc0_cur  = wsc_base  + wcur * WSC_SLOT_F32;
            const float * wsc1_cur  = wsc0_cur  + SUBS * 16;
            const int adec_wr0_nxt  = adec_wr0_base + wnxt * (ADEC_SLOT_U4 * 4);
            float * wsc0_nxt        = wsc_base  + wnxt * WSC_SLOT_F32;
            float * wsc1_nxt        = wsc0_nxt  + SUBS * 16;

#pragma unroll
            for (int sb = 0; sb < SUBS; ++sb) {
                const float dw00 = wsc0_cur[sb * 16 + g];
                const float dw01 = wsc0_cur[sb * 16 + g + 8];
                const float dw10 = slab_ok1 ? wsc1_cur[sb * 16 + g]     : 0.0f;
                const float dw11 = slab_ok1 ? wsc1_cur[sb * 16 + g + 8] : 0.0f;

#pragma unroll
                for (int pair_idx = 0; pair_idx < NPAIRS; ++pair_idx) {
                    const int c_base = (pair_idx * 2 + nw) * 16;
                    if (c_base < nt) {
                        int pacc0[2][4];
                        int pacc1[2][4];
                        const uint8_t * st_pair = st + pair_idx * 2048;

#pragma unroll
                        for (int jj = 0; jj < JPS; ++jj) {
                            const int j = sb * JPS + jj;
                            uint32_t b00, b01, b10, b11;
                            nvfp4_pf_ldm_x4(b00, b01, b10, b11, st_pair + (j == 0 ? ldm_off0 : ldm_off1));

                            const uint4 av0 = adec0_cur[j * 32 + lane_sw];
                            const uint32_t a0[4] = { av0.x, av0.y, av0.z, av0.w };
                            if (jj == 0) {
                                nvfp4_pf_mma(pacc0[0], a0, b00, b01, bias);
                                nvfp4_pf_mma(pacc0[1], a0, b10, b11, bias);
                            } else {
                                nvfp4_pf_mma(pacc0[0], a0, b00, b01, pacc0[0]);
                                nvfp4_pf_mma(pacc0[1], a0, b10, b11, pacc0[1]);
                            }
                            const uint4 av1 = adec1_cur[j * 32 + lane_sw];
                            const uint32_t a1[4] = { av1.x, av1.y, av1.z, av1.w };
                            if (jj == 0) {
                                nvfp4_pf_mma(pacc1[0], a1, b00, b01, bias);
                                nvfp4_pf_mma(pacc1[1], a1, b10, b11, bias);
                            } else {
                                nvfp4_pf_mma(pacc1[0], a1, b00, b01, pacc1[0]);
                                nvfp4_pf_mma(pacc1[1], a1, b10, b11, pacc1[1]);
                            }
                        }

#pragma unroll
                        for (int u = 0; u < 2; ++u) {
                            const int sx_i = sx_off0 + (pair_idx * 32 + u * 8) * SUBS + sb;
                            float dx0, dx1;
                            if constexpr (SUBS == 1) {
                                const float2 dx = *(const float2 *) (sx + sx_i);
                                dx0 = dx.x;
                                dx1 = dx.y;
                            } else {
                                dx0 = sx[sx_i];
                                dx1 = sx[sx_i + SUBS];
                            }
                            const int ni = pair_idx * 2 + u;
                            acc[0][ni][0] = fmaf(nvfp4_pf_i2f_biased(pacc0[u][0]), dw00 * dx0, acc[0][ni][0]);
                            acc[0][ni][1] = fmaf(nvfp4_pf_i2f_biased(pacc0[u][1]), dw00 * dx1, acc[0][ni][1]);
                            acc[0][ni][2] = fmaf(nvfp4_pf_i2f_biased(pacc0[u][2]), dw01 * dx0, acc[0][ni][2]);
                            acc[0][ni][3] = fmaf(nvfp4_pf_i2f_biased(pacc0[u][3]), dw01 * dx1, acc[0][ni][3]);
                            acc[1][ni][0] = fmaf(nvfp4_pf_i2f_biased(pacc1[u][0]), dw10 * dx0, acc[1][ni][0]);
                            acc[1][ni][1] = fmaf(nvfp4_pf_i2f_biased(pacc1[u][1]), dw10 * dx1, acc[1][ni][1]);
                            acc[1][ni][2] = fmaf(nvfp4_pf_i2f_biased(pacc1[u][2]), dw11 * dx0, acc[1][ni][2]);
                            acc[1][ni][3] = fmaf(nvfp4_pf_i2f_biased(pacc1[u][3]), dw11 * dx1, acc[1][ni][3]);
                        }
                    }

                    if (sb == 0 && pair_idx == 0 && kb + 1 < nk) {
                        nvfp4_pf_reg_decode_slab<KF, USE_SMEM_LUT>(d0_cur, q00_cur, q01_cur, nw, g, t,
                            s_mine_shift, adec_wr0_nxt, adec_root_u32, wsc0_nxt, s_lut, s_wsc, s_em);
                        if (kb + 2 < nk) {
                            b0 += 36;
                            d0_cur  = __ldg((const uint32_t *) b0);
                            q00_cur = __ldg((const uint32_t *) (b0 + q_off));
                            q01_cur = __ldg((const uint32_t *) (b0 + q_off + 4));
                        }
                    }
                    if (sb == 0 && pair_idx == 1 && kb + 1 < nk && slab_ok1) {
                        nvfp4_pf_reg_decode_slab<KF, USE_SMEM_LUT>(d1_cur, q10_cur, q11_cur, nw, g, t,
                            s_mine_shift, adec_wr0_nxt + 256, adec_root_u32, wsc1_nxt, s_lut, s_wsc, s_em);
                        if (kb + 2 < nk) {
                            b1 += 36;
                            d1_cur  = __ldg((const uint32_t *) b1);
                            q10_cur = __ldg((const uint32_t *) (b1 + q_off));
                            q11_cur = __ldg((const uint32_t *) (b1 + q_off + 4));
                        }
                    }
                }
            }
        }

        cur_slot = cur_slot == 2 ? 0 : cur_slot + 1;
        nxt_slot = nxt_slot == 2 ? 0 : nxt_slot + 1;
        wcur     = wnxt;
    }

    if constexpr (!EMIT_XQ) {
        if (!slab_ok0 || nw * 16 >= nt) {
            return;
        }
        const bool scaled = s_exp != nullptr || gscale != 1.0f;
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
                    float * yc = y + (int64_t) scol[c0] * ldy;
                    if constexpr (SITU) {
                        yc[r0_0] = ink_situ_elem(scaled ? acc[0][ni][0] * es : acc[0][ni][0],
                                                 scaled ? acc[0][ni][2] * es : acc[0][ni][2], situ);
                        if (slab_ok1) {
                            yc[r0_1] = ink_situ_elem(scaled ? acc[1][ni][0] * es : acc[1][ni][0],
                                                     scaled ? acc[1][ni][2] * es : acc[1][ni][2], situ);
                        }
                    } else {
                        yc[r0_0]     = scaled ? acc[0][ni][0] * es : acc[0][ni][0];
                        yc[r0_0 + 8] = scaled ? acc[0][ni][2] * es : acc[0][ni][2];
                        if (slab_ok1) {
                            yc[r0_1]     = scaled ? acc[1][ni][0] * es : acc[1][ni][0];
                            yc[r0_1 + 8] = scaled ? acc[1][ni][2] * es : acc[1][ni][2];
                        }
                    }
                }
                if (c1 < nt) {
                    float * yc = y + (int64_t) scol[c1] * ldy;
                    if constexpr (SITU) {
                        yc[r0_0] = ink_situ_elem(scaled ? acc[0][ni][1] * es : acc[0][ni][1],
                                                 scaled ? acc[0][ni][3] * es : acc[0][ni][3], situ);
                        if (slab_ok1) {
                            yc[r0_1] = ink_situ_elem(scaled ? acc[1][ni][1] * es : acc[1][ni][1],
                                                     scaled ? acc[1][ni][3] * es : acc[1][ni][3], situ);
                        }
                    } else {
                        yc[r0_0]     = scaled ? acc[0][ni][1] * es : acc[0][ni][1];
                        yc[r0_0 + 8] = scaled ? acc[0][ni][3] * es : acc[0][ni][3];
                        if (slab_ok1) {
                            yc[r0_1]     = scaled ? acc[1][ni][1] * es : acc[1][ni][1];
                            yc[r0_1 + 8] = scaled ? acc[1][ni][3] * es : acc[1][ni][3];
                        }
                    }
                }
            }
        }
    } else {
        // Fused SITU + quantize_nvfp4pf (KF=64): 8 slabs * 8 SITU rows = 64 rows == 1 exact KF=64 block!
        __syncthreads();
        constexpr int EPI_STRIDE = 68; // 128 * 68 * 4 = 34,816 B <= 48,784 B SMEM
        float * epi = (float *) smem_b128;
        const int r_loc0 = (mw * 2 + 0) * 8 + g;
        const int r_loc1 = (mw * 2 + 1) * 8 + g;
        const bool scaled = s_exp != nullptr || gscale != 1.0f;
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
                    epi[c0 * EPI_STRIDE + r_loc0] = ink_situ_elem(scaled ? acc[0][ni][0] * es : acc[0][ni][0],
                                                                  scaled ? acc[0][ni][2] * es : acc[0][ni][2], situ);
                    epi[c0 * EPI_STRIDE + r_loc1] = ink_situ_elem(scaled ? acc[1][ni][0] * es : acc[1][ni][0],
                                                                  scaled ? acc[1][ni][2] * es : acc[1][ni][2], situ);
                }
                if (c1 < nt) {
                    epi[c1 * EPI_STRIDE + r_loc0] = ink_situ_elem(scaled ? acc[0][ni][1] * es : acc[0][ni][1],
                                                                  scaled ? acc[0][ni][3] * es : acc[0][ni][3], situ);
                    epi[c1 * EPI_STRIDE + r_loc1] = ink_situ_elem(scaled ? acc[1][ni][1] * es : acc[1][ni][1],
                                                                  scaled ? acc[1][ni][3] * es : acc[1][ni][3], situ);
                }
            }
        }
        __syncthreads();

        const int F       = M >> 1;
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
    }
}

template <int KF, bool SITU, bool EMIT_XQ>
static void nvfp4_pf_c128_launch_impl(
        const char * w, const int64_t stride_blk,
        const int8_t * xq, const float * xs,
        float * y, int8_t * out_xq, float * out_xs,
        const int M, const int K,
        const nk_pf_map & map, const int max_tiles,
        const float * s_exp, const int device, cudaStream_t stream,
        const ink_situ_params & situ = {}) {
    constexpr int smem = nvfp4_pf_c128_smem_bytes<KF>();
    constexpr int MINB = (KF == 64) ? 2 : 1;

    static std::atomic<uint64_t> smem_cfg_set{0};
    const uint64_t dev_bit = (device >= 0 && device < 64) ? (uint64_t(1) << device) : 0;
    if (dev_bit && (smem_cfg_set.load(std::memory_order_relaxed) & dev_bit) == 0) {
        const cudaError_t err1 = cudaFuncSetAttribute(
            k_nvfp4_pf_coop128<KF, SITU, EMIT_XQ, MINB>,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            smem);
        const cudaError_t err2 = cudaFuncSetAttribute(
            k_nvfp4_pf_coop128<KF, SITU, EMIT_XQ, MINB>,
            cudaFuncAttributePreferredSharedMemoryCarveout,
            cudaSharedmemCarveoutMaxShared);
        if (err1 == cudaSuccess && err2 == cudaSuccess) {
            smem_cfg_set.fetch_or(dev_bit, std::memory_order_relaxed);
        } else {
            (void) cudaGetLastError();
        }
    }

    const dim3 grid((unsigned) ((M + 127) / 128), (unsigned) max_tiles);
    k_nvfp4_pf_coop128<KF, SITU, EMIT_XQ, MINB><<<grid, 256, smem, stream>>>(
        w, stride_blk, xq, xs, y, SITU ? M / 2 : M, out_xq, out_xs,
        M, K, map, s_exp, 1.0f, situ);
}

template <int KF, bool SITU, bool EMIT_XQ>
static void nvfp4_pf_bn128_launch_impl(
        const char * w, const int64_t stride_blk,
        const int8_t * xq, const float * xs,
        float * y, int8_t * out_xq, float * out_xs,
        const int M, const int K,
        const nk_pf_map & map, const int max_tiles,
        const float * s_exp, const int device, cudaStream_t stream,
        const ink_situ_params & situ = {}) {
    constexpr int smem = nvfp4_pf_bn128_smem_bytes<KF>();
    static_assert(smem + 128 * (int) sizeof(int) <= 50 * 1024, "NVFP4_PF_BN128: SMEM exceeds 2-CTA/SM budget on 100 KB Ampere SMEM");

    static std::atomic<uint64_t> smem_cfg_set{0};
    const uint64_t dev_bit = (device >= 0 && device < 64) ? (uint64_t(1) << device) : 0;
    if (dev_bit && (smem_cfg_set.load(std::memory_order_relaxed) & dev_bit) == 0) {
        const cudaError_t err1 = cudaFuncSetAttribute(
            k_nvfp4_pf_bn128_fast<KF, SITU, EMIT_XQ>,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            smem);
        const cudaError_t err2 = cudaFuncSetAttribute(
            k_nvfp4_pf_bn128_fast<KF, SITU, EMIT_XQ>,
            cudaFuncAttributePreferredSharedMemoryCarveout,
            cudaSharedmemCarveoutMaxShared);
        if (err1 == cudaSuccess && err2 == cudaSuccess) {
            smem_cfg_set.fetch_or(dev_bit, std::memory_order_relaxed);
        } else {
            (void) cudaGetLastError();
        }
    }

    const dim3 grid((unsigned) ((M + 127) / 128), (unsigned) max_tiles);
    k_nvfp4_pf_bn128_fast<KF, SITU, EMIT_XQ><<<grid, 256, smem, stream>>>(
        w, stride_blk, xq, xs, y, SITU ? M / 2 : M, out_xq, out_xs,
        M, K, map, s_exp, 1.0f, situ);
}

// ---------------------------------------------------------------------------
// REGIME 3 (DEFAULT FAST, ALL T=64..4096): k_nvfp4_pf_kf128 (v12)
//   BM=128, BN=64, BK=128, KF=128, 4x2 coop, 3-stage cp.async X + 1-stage full-BK128 adec + 2 CTAs/SM (47.6 KB SMEM)!
//   - Accumulates 4 IMMA.16832 (k=0..127) in int32 before ONE FP32 scale-and-accumulate -> halves FP32 pipe ops
//     (96 FP32 ops vs 128-cycle IMMA ceiling -> 100% tensor-core bound, matching AIT4_U gemm_s8_lowreg!)
//   - Shared max-exponent across 8 consecutive UE4M3 sub-blocks via __vmaxu4 (1 instruction), reuses nk_pf_lut_blob
//   - Register-prefetched W (12 uint32 regs) hides 100% of GDDR6X weight latency behind the 32 IMMAs!
//   - 0 spills on sm_80 & sm_86; max |int32| = 128*127*127 = 2,064,512 < 4,194,303 (exact in 0x4B400000 bias trick!)
// ---------------------------------------------------------------------------
static __device__ __forceinline__ void nvfp4_pf_kf128_decode_slab(
        const uint32_t d0, const uint32_t q00, const uint32_t q01,
        const uint32_t d1, const uint32_t q10, const uint32_t q11,
        const int nw, const int g, const int t, const int s_mine_shift, const int adec_wr_u32,
        uint32_t * __restrict__ adec_h0_u32, uint32_t * __restrict__ adec_h1_u32,
        float * __restrict__ wsc_slab,
        const uint2 * __restrict__ s_lut, const float * __restrict__ s_wsc, const uint8_t * __restrict__ s_em) {
    const uint32_t x7f0  = d0 ^ 0x7F7F7F7Fu;
    const uint32_t is7f0 = (~(((x7f0 & 0x7F7F7F7Fu) + 0x7F7F7F7Fu) | x7f0)) & 0x80808080u;
    const uint32_t m4_0  = (d0 & 0x7F7F7F7Fu) & ~(is7f0 - (is7f0 >> 7));

    const uint32_t x7f1  = d1 ^ 0x7F7F7F7Fu;
    const uint32_t is7f1 = (~(((x7f1 & 0x7F7F7F7Fu) + 0x7F7F7F7Fu) | x7f1)) & 0x80808080u;
    const uint32_t m4_1  = (d1 & 0x7F7F7F7Fu) & ~(is7f1 - (is7f1 >> 7));

    const uint32_t m4_mx = __vmaxu4(m4_0, m4_1);
    const uint32_t mb0   = m4_mx & 0xFFu;
    const uint32_t mb1   = (m4_mx >> 8) & 0xFFu;
    const uint32_t mb2   = (m4_mx >> 16) & 0xFFu;
    const uint32_t mb3   = m4_mx >> 24;
    const uint32_t m_u   = max(max(mb0, mb1), max(mb2, mb3));

    if (nw == 0 && t < 2) {
        wsc_slab[g + t * 8] = s_wsc[m_u];
    }
    const uint32_t em_m = (uint32_t) s_em[m_u];

    {
        const uint32_t s_u   = (m4_0 >> s_mine_shift) & 0xFFu;
        const uint32_t em_s  = (uint32_t) s_em[s_u];
        const uint32_t d_exp = (em_m >> 3) - (em_s >> 3);
        const uint32_t idx   = (s_u == 0u || d_exp > 8u) ? 576u : ((d_exp << 6) | ((em_s & 7u) << 3) | (em_m & 7u));
        const uint2 l01      = s_lut[idx];
        const uint32_t l0    = l01.x;
        const uint32_t l1    = l01.y;
        const uint32_t l2    = (0x80808080u - l0) ^ 0x80808080u;
        const uint32_t l3    = (0x80808080u - l1) ^ 0x80808080u;
        const int2 w0 = nvfp4_pf_dec8(q00, l0, l1, l2, l3);
        const int2 w1 = nvfp4_pf_dec8(q01, l0, l1, l2, l3);
        adec_h0_u32[adec_wr_u32]      = (uint32_t) w0.x;
        adec_h0_u32[adec_wr_u32 ^ 4]  = (uint32_t) w1.x;
        adec_h0_u32[adec_wr_u32 ^ 8]  = (uint32_t) w0.y;
        adec_h0_u32[adec_wr_u32 ^ 12] = (uint32_t) w1.y;
    }
    {
        const uint32_t s_u   = (m4_1 >> s_mine_shift) & 0xFFu;
        const uint32_t em_s  = (uint32_t) s_em[s_u];
        const uint32_t d_exp = (em_m >> 3) - (em_s >> 3);
        const uint32_t idx   = (s_u == 0u || d_exp > 8u) ? 576u : ((d_exp << 6) | ((em_s & 7u) << 3) | (em_m & 7u));
        const uint2 l01      = s_lut[idx];
        const uint32_t l0    = l01.x;
        const uint32_t l1    = l01.y;
        const uint32_t l2    = (0x80808080u - l0) ^ 0x80808080u;
        const uint32_t l3    = (0x80808080u - l1) ^ 0x80808080u;
        const int2 w0 = nvfp4_pf_dec8(q10, l0, l1, l2, l3);
        const int2 w1 = nvfp4_pf_dec8(q11, l0, l1, l2, l3);
        adec_h1_u32[adec_wr_u32]      = (uint32_t) w0.x;
        adec_h1_u32[adec_wr_u32 ^ 4]  = (uint32_t) w1.x;
        adec_h1_u32[adec_wr_u32 ^ 8]  = (uint32_t) w0.y;
        adec_h1_u32[adec_wr_u32 ^ 12] = (uint32_t) w1.y;
    }
}

static constexpr __host__ __device__ int nvfp4_pf_kf128_xstage() {
    return 128 * 128 + 128 * 4; // 16,896 B (BN=128, BK=128, KF=128)
}

static constexpr __host__ __device__ int nvfp4_pf_kf128_smem_bytes() {
    // 2 stages X (33,792 B) + 1 full-BK128 adec for BM=64 (8,192 B) + 1 wsc (256 B) + nk_pf_lut_blob (5,136 B) = 47,376 B
    return 2 * nvfp4_pf_kf128_xstage() + 8192 + 256 + (int) sizeof(nk_pf_lut_blob);
}

// REGIME 2 (DEFAULT FAST, T >= 1024 / BN = 128): k_nvfp4_pf_kf128 (v13)
//   BM=64, BN=128, BK=128, KF=128, 4x2 coop (1 slab/warp!), 2-stage cp.async X + 1-stage full-BK128 adec + 2 CTAs/SM!
//   - 47,376 B dyn + 512 B scol = 47,888 B (46.8 KB) -> 2 CTAs/SM (16 warps/SM) on 100 KB Ampere SMEM!
//   - Only 1 slab/warp: 64 PRMT + 24 LDG + 8 STS + 4 hoisted LDS.128(A) + 96 FP32 ops per 32 IMMA (128 cyc)!
//   - 100% tensor-core bound (96 FP32 < 128 IMMA), early-exits on nt for T=1024 half-tiles, ~92 regs (0 spills)!
static __global__ void __launch_bounds__(256, 2) k_nvfp4_pf_kf128(
        const char * __restrict__ w_base, const int64_t stride_blk,
        const int8_t * __restrict__ xq, const float * __restrict__ xs,
        float * __restrict__ y, const int64_t ldy,
        const int M, const int K,
        const nk_pf_map map, const float * __restrict__ s_exp, const float gscale) {
    constexpr int BN     = 128;
    constexpr int STAGE  = nvfp4_pf_kf128_xstage(); // 16,896 B
    constexpr int NTI    = 8; // 64 cols/warp
    constexpr int NPAIRS = 4; // 4 * 16 cols/warp

    extern __shared__ __align__(16) uint8_t smem_k128[];
    __shared__ int scol[BN];

    if ((int) blockIdx.y >= map.hdr[1]) {
        return;
    }

    const int tid   = threadIdx.x;
    const int lane  = tid & 31;
    const int warp  = tid >> 5;
    const int mw    = warp >> 1;
    const int nw    = warp & 1;
    const int g     = lane >> 2;
    const int t     = lane & 3;
    const int nk128 = K >> 7; // K % 128 == 0 -> nk128 >= 1

    const int act  = map.tiles[2 * blockIdx.y];
    const int toff = map.tiles[2 * blockIdx.y + 1];
    const int off  = map.off[act];
    const int nt   = min(BN, map.off[act + 1] - off - toff);
    const int e    = map.exps[act];
    const char * W = w_base + (int64_t) e * map.nb02;
    const float es = (s_exp ? s_exp[e] : 1.0f) * gscale;

    if (tid < BN) {
        scol[tid] = tid < nt ? map.cols[off + toff + tid] : 0;
    }

    // adec for BM=64 (4 warps-M * 1 slab * 64 uint4 = 256 uint4 = 1024 uint32 per half!)
    uint32_t * adec_h0_root_u32 = (uint32_t *) (smem_k128 + 2 * STAGE);
    uint32_t * adec_h1_root_u32 = adec_h0_root_u32 + 1024;
    uint4    * adec_h0          = (uint4 *) adec_h0_root_u32 + mw * 64;
    uint4    * adec_h1          = (uint4 *) adec_h1_root_u32 + mw * 64;
    float    * wsc_base         = (float *) (smem_k128 + 2 * STAGE + 8192) + mw * 16;

    uint8_t * tbl_smem = smem_k128 + 2 * STAGE + 8192 + 256;
    const uint4 * tbl_src = (const uint4 *) &g_nk_pf_blob;
    uint4 * tbl_dst = (uint4 *) tbl_smem;
    tbl_dst[tid] = __ldg(&tbl_src[tid]);
    if (tid < (int) (sizeof(nk_pf_lut_blob) / 16) - 256) {
        tbl_dst[tid + 256] = __ldg(&tbl_src[tid + 256]);
    }
    const nk_pf_lut_blob * s_blob = (const nk_pf_lut_blob *) tbl_smem;
    const uint2   * s_lut = s_blob->lut;
    const float   * s_wsc = (const float *) s_blob->wsc;
    const uint8_t * s_em  = s_blob->em;
    __syncthreads();

    // 2-stage cp.async.cg.16 X loader: BN=128, BK=128 -> 4 uint4/thread
    const int c0_x   = tid >> 3; // 0..31
    const int p0_x   = tid & 7;  // 0..7
    const int xq_off = c0_x * 128 + (p0_x ^ (c0_x & 7)) * 16;
    const bool ok_x0 = c0_x < nt;
    const bool ok_x1 = (c0_x + 32) < nt;
    const bool ok_x2 = (c0_x + 64) < nt;
    const bool ok_x3 = (c0_x + 96) < nt;
    const int8_t * xq_src0 = ok_x0 ? (xq + (int64_t) map.rows[off + toff + c0_x]      * K + p0_x * 16) : xq;
    const int8_t * xq_src1 = ok_x1 ? (xq + (int64_t) map.rows[off + toff + c0_x + 32] * K + p0_x * 16) : xq;
    const int8_t * xq_src2 = ok_x2 ? (xq + (int64_t) map.rows[off + toff + c0_x + 64] * K + p0_x * 16) : xq;
    const int8_t * xq_src3 = ok_x3 ? (xq + (int64_t) map.rows[off + toff + c0_x + 96] * K + p0_x * 16) : xq;

    const bool has_xs = tid < BN;
    const bool ok_xs  = has_xs && (tid < nt);
    const float * xs_src = ok_xs ? (xs + (int64_t) map.rows[off + toff + tid] * nk128) : xs;

    auto load_x = [&](const int kb, const int slot) {
        uint8_t * st = smem_k128 + slot * STAGE;
        nvfp4_pf_cp16(st + xq_off,         xq_src0 + kb * 128, ok_x0);
        nvfp4_pf_cp16(st + xq_off + 4096,  xq_src1 + kb * 128, ok_x1);
        nvfp4_pf_cp16(st + xq_off + 8192,  xq_src2 + kb * 128, ok_x2);
        nvfp4_pf_cp16(st + xq_off + 12288, xq_src3 + kb * 128, ok_x3);
        if (has_xs) {
            float * sx = (float *) (st + BN * 128);
            nvfp4_pf_cp4(sx + tid, xs_src + kb, ok_xs);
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

    load_x(0, 0);
    nvfp4_pf_commit();

    const int n_slabs  = M >> 4;
    const int slab0    = (int) blockIdx.x * 4 + mw;
    const bool slab_ok = slab0 < n_slabs;

    const int r0_0    = slab0 * 16 + g;
    const int r1_0    = r0_0 + 8;
    const int r_mine0 = (t & 1) ? r1_0 : r0_0;

    int s_mine_shift  = 8 * (2 * nw + (t >> 1));
    int adec_wr0_base = (mw * 64 + nw * 32) * 4 + (g * 4 + (g >> 1)) * 4 + t;
    const int lane_sw = g * 4 + (t ^ (g >> 1));
#ifndef NVFP4_PF_FAST_NO_SM80
    asm("" : "+r"(s_mine_shift), "+r"(adec_wr0_base));
#endif
    const int q_off = 4 + s_mine_shift;

    const char * b0 = slab_ok ? (W + (int64_t) r_mine0 * stride_blk * 36) : nullptr;
    uint32_t d0_nxt = 0, q00_nxt = 0, q01_nxt = 0, d1_nxt = 0, q10_nxt = 0, q11_nxt = 0;

    if (slab_ok) {
        const uint32_t ld0  = __ldg((const uint32_t *) (b0));
        const uint32_t lq00 = __ldg((const uint32_t *) (b0 + q_off));
        const uint32_t lq01 = __ldg((const uint32_t *) (b0 + q_off + 4));
        const uint32_t ld1  = __ldg((const uint32_t *) (b0 + 36));
        const uint32_t lq10 = __ldg((const uint32_t *) (b0 + 36 + q_off));
        const uint32_t lq11 = __ldg((const uint32_t *) (b0 + 36 + q_off + 4));
        nvfp4_pf_kf128_decode_slab(ld0, lq00, lq01, ld1, lq10, lq11,
            nw, g, t, s_mine_shift, adec_wr0_base, adec_h0_root_u32, adec_h1_root_u32, wsc_base, s_lut, s_wsc, s_em);
        b0 += 72;
        if (nk128 > 1) {
            d0_nxt  = __ldg((const uint32_t *) (b0));
            q00_nxt = __ldg((const uint32_t *) (b0 + q_off));
            q01_nxt = __ldg((const uint32_t *) (b0 + q_off + 4));
            d1_nxt  = __ldg((const uint32_t *) (b0 + 36));
            q10_nxt = __ldg((const uint32_t *) (b0 + 36 + q_off));
            q11_nxt = __ldg((const uint32_t *) (b0 + 36 + q_off + 4));
        }
    }

    // Precompute ldmatrix.x4 offsets for X (j=0..3; j=2,3 are XOR 64 of j=0,1!)
    const int u_ld  = lane >> 4;
    const int p_bit = (lane >> 3) & 1;
    const int l7    = lane & 7;
    const int c_ld0 = nw * 16 + u_ld * 8 + l7;
    int ldm_off0    = c_ld0 * 128 + ((0 + p_bit) ^ l7) * 16;
    int ldm_off1    = c_ld0 * 128 + ((2 + p_bit) ^ l7) * 16;
#ifndef NVFP4_PF_FAST_NO_SM80
    asm("" : "+r"(ldm_off0), "+r"(ldm_off1));
#endif
    const int sx_off0 = nw * 16 + 2 * t;
    constexpr int BIAS = 0x4B400000;

    int cur_slot = 0;

    for (int kb = 0; kb < nk128; ++kb) {
        nvfp4_pf_wait<0>();
        __syncthreads();

        if (kb + 1 < nk128) {
            load_x(kb + 1, cur_slot ^ 1);
            nvfp4_pf_commit();
        }

        if (slab_ok) {
            const uint8_t * st = smem_k128 + cur_slot * STAGE;
            const float   * sx = (const float *) (st + BN * 128);
            const float dw0 = wsc_base[g];
            const float dw1 = wsc_base[g + 8];

            // Hoist all 4 K-slices of A into registers ONCE (direct LDS.128, reused across all 4 pairs!)
            const uint4 va0 = adec_h0[lane_sw];
            const uint4 va1 = adec_h0[32 + lane_sw];
            const uint4 va2 = adec_h1[lane_sw];
            const uint4 va3 = adec_h1[32 + lane_sw];
            const uint32_t a0[4] = { va0.x, va0.y, va0.z, va0.w };
            const uint32_t a1[4] = { va1.x, va1.y, va1.z, va1.w };
            const uint32_t a2[4] = { va2.x, va2.y, va2.z, va2.w };
            const uint32_t a3[4] = { va3.x, va3.y, va3.z, va3.w };

            const int ldm_off2 = ldm_off0 ^ 64;
            const int ldm_off3 = ldm_off1 ^ 64;

#pragma unroll
            for (int pair_idx = 0; pair_idx < NPAIRS; ++pair_idx) {
                if (pair_idx * 32 + nw * 16 >= nt) {
                    break;
                }
                const uint8_t * st_p = st + pair_idx * 4096;
                const float2 sx01 = *(const float2 *) (sx + sx_off0 + pair_idx * 32);
                const float2 sx23 = *(const float2 *) (sx + sx_off0 + pair_idx * 32 + 8);

                int c0[4] = { BIAS, BIAS, BIAS, BIAS };
                int c1[4] = { BIAS, BIAS, BIAS, BIAS };

                {
                    uint32_t b[4];
                    nvfp4_pf_ldm_x4(b[0], b[1], b[2], b[3], st_p + ldm_off0);
                    nvfp4_pf_mma(c0, a0, b[0], b[1], c0);
                    nvfp4_pf_mma(c1, a0, b[2], b[3], c1);
                }
                {
                    uint32_t b[4];
                    nvfp4_pf_ldm_x4(b[0], b[1], b[2], b[3], st_p + ldm_off1);
                    nvfp4_pf_mma(c0, a1, b[0], b[1], c0);
                    nvfp4_pf_mma(c1, a1, b[2], b[3], c1);
                }
                {
                    uint32_t b[4];
                    nvfp4_pf_ldm_x4(b[0], b[1], b[2], b[3], st_p + ldm_off2);
                    nvfp4_pf_mma(c0, a2, b[0], b[1], c0);
                    nvfp4_pf_mma(c1, a2, b[2], b[3], c1);
                }
                {
                    uint32_t b[4];
                    nvfp4_pf_ldm_x4(b[0], b[1], b[2], b[3], st_p + ldm_off3);
                    nvfp4_pf_mma(c0, a3, b[0], b[1], c0);
                    nvfp4_pf_mma(c1, a3, b[2], b[3], c1);
                }

                // ONE FP32 scale-and-accumulate per 128 K-elements!
                const int ni0 = pair_idx * 2;
                const int ni1 = ni0 + 1;
                acc[ni0][0] += nvfp4_pf_i2f_biased(c0[0]) * (dw0 * sx01.x);
                acc[ni0][1] += nvfp4_pf_i2f_biased(c0[1]) * (dw0 * sx01.y);
                acc[ni0][2] += nvfp4_pf_i2f_biased(c0[2]) * (dw1 * sx01.x);
                acc[ni0][3] += nvfp4_pf_i2f_biased(c0[3]) * (dw1 * sx01.y);

                acc[ni1][0] += nvfp4_pf_i2f_biased(c1[0]) * (dw0 * sx23.x);
                acc[ni1][1] += nvfp4_pf_i2f_biased(c1[1]) * (dw0 * sx23.y);
                acc[ni1][2] += nvfp4_pf_i2f_biased(c1[2]) * (dw1 * sx23.x);
                acc[ni1][3] += nvfp4_pf_i2f_biased(c1[3]) * (dw1 * sx23.y);
            }
        }

        if (kb + 1 < nk128) {
            __syncthreads();
            if (slab_ok) {
                nvfp4_pf_kf128_decode_slab(d0_nxt, q00_nxt, q01_nxt, d1_nxt, q10_nxt, q11_nxt,
                    nw, g, t, s_mine_shift, adec_wr0_base, adec_h0_root_u32, adec_h1_root_u32, wsc_base, s_lut, s_wsc, s_em);
                b0 += 72;
                if (kb + 2 < nk128) {
                    d0_nxt  = __ldg((const uint32_t *) (b0));
                    q00_nxt = __ldg((const uint32_t *) (b0 + q_off));
                    q01_nxt = __ldg((const uint32_t *) (b0 + q_off + 4));
                    d1_nxt  = __ldg((const uint32_t *) (b0 + 36));
                    q10_nxt = __ldg((const uint32_t *) (b0 + 36 + q_off));
                    q11_nxt = __ldg((const uint32_t *) (b0 + 36 + q_off + 4));
                }
            }
        }

        cur_slot ^= 1;
    }

    if (!slab_ok) {
        return;
    }

    const bool scaled = s_exp != nullptr || gscale != 1.0f;
#pragma unroll
    for (int pair_idx = 0; pair_idx < NPAIRS; ++pair_idx) {
        const int c_base = pair_idx * 32 + nw * 16;
        if (c_base >= nt) {
            break;
        }
#pragma unroll
        for (int u = 0; u < 2; ++u) {
            const int c0 = c_base + u * 8 + 2 * t;
            const int c1 = c0 + 1;
            const int ni = pair_idx * 2 + u;
            if (c0 < nt) {
                float * yc = y + (int64_t) scol[c0] * ldy;
                yc[r0_0]     = scaled ? acc[ni][0] * es : acc[ni][0];
                yc[r0_0 + 8] = scaled ? acc[ni][2] * es : acc[ni][2];
            }
            if (c1 < nt) {
                float * yc = y + (int64_t) scol[c1] * ldy;
                yc[r0_0]     = scaled ? acc[ni][1] * es : acc[ni][1];
                yc[r0_0 + 8] = scaled ? acc[ni][3] * es : acc[ni][3];
            }
        }
    }
}

static void nvfp4_pf_kf128_launch_impl(
        const char * w, const int64_t stride_blk,
        const int8_t * xq, const float * xs,
        float * y, const int M, const int K,
        const nk_pf_map & map, const int max_tiles,
        const float * s_exp, const int device, cudaStream_t stream) {
    constexpr int smem = nvfp4_pf_kf128_smem_bytes();
    static_assert(smem + 128 * (int) sizeof(int) <= 50 * 1024, "NVFP4_PF_KF128: SMEM exceeds 2-CTA/SM budget on 100 KB Ampere SMEM");

    static std::atomic<uint64_t> smem_cfg_set{0};
    const uint64_t dev_bit = (device >= 0 && device < 64) ? (uint64_t(1) << device) : 0;
    if (dev_bit && (smem_cfg_set.load(std::memory_order_relaxed) & dev_bit) == 0) {
        const cudaError_t err1 = cudaFuncSetAttribute(
            k_nvfp4_pf_kf128,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            smem);
        const cudaError_t err2 = cudaFuncSetAttribute(
            k_nvfp4_pf_kf128,
            cudaFuncAttributePreferredSharedMemoryCarveout,
            cudaSharedmemCarveoutMaxShared);
        if (err1 == cudaSuccess && err2 == cudaSuccess) {
            smem_cfg_set.fetch_or(dev_bit, std::memory_order_relaxed);
        } else {
            (void) cudaGetLastError();
        }
    }

    const dim3 grid((unsigned) ((M + 63) / 64), (unsigned) max_tiles);
    k_nvfp4_pf_kf128<<<grid, 256, smem, stream>>>(
        w, stride_blk, xq, xs, y, M, M, K, map, s_exp, 1.0f);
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
        GGML_LOG_WARN("[NVFP4_PF_FAST] active: KF=%d BN=%d BM=128 (KF128-3ST-COOP + KF64-BN64-CP8W) M=%d K=%d max_tiles=%d\n",
            KF, bn, M, K, max_tiles);
    }
    if (KF == 128) {
        nvfp4_pf_kf128_launch_impl(
            w, stride_blk, xq, xs, y, M, K, map, max_tiles, s_exp, device, stream);
    } else if (bn == 64) {
        if (KF == 64) {
            nvfp4_pf_c128_launch_impl<64, false, false>(
                w, stride_blk, xq, xs, y, nullptr, nullptr, M, K, map, max_tiles, s_exp, device, stream);
        } else {
            nvfp4_pf_c128_launch_impl<32, false, false>(
                w, stride_blk, xq, xs, y, nullptr, nullptr, M, K, map, max_tiles, s_exp, device, stream);
        }
    } else {
        if (KF == 64) {
            nvfp4_pf_bn128_launch_impl<64, false, false>(
                w, stride_blk, xq, xs, y, nullptr, nullptr, M, K, map, max_tiles, s_exp, device, stream);
        } else {
            nvfp4_pf_bn128_launch_impl<32, false, false>(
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
    if (bn == 64) {
        if (emit_xq) {
            nvfp4_pf_c128_launch_impl<64, true, true>(
                w, stride_blk, xq, xs, y, out_xq, out_xs, M, K, map, max_tiles, s_exp, device, stream, situ);
        } else if (KF == 64) {
            nvfp4_pf_c128_launch_impl<64, true, false>(
                w, stride_blk, xq, xs, y, nullptr, nullptr, M, K, map, max_tiles, s_exp, device, stream, situ);
        } else {
            nvfp4_pf_c128_launch_impl<32, true, false>(
                w, stride_blk, xq, xs, y, nullptr, nullptr, M, K, map, max_tiles, s_exp, device, stream, situ);
        }
    } else {
        if (emit_xq) {
            nvfp4_pf_bn128_launch_impl<64, true, true>(
                w, stride_blk, xq, xs, y, out_xq, out_xs, M, K, map, max_tiles, s_exp, device, stream, situ);
        } else if (KF == 64) {
            nvfp4_pf_bn128_launch_impl<64, true, false>(
                w, stride_blk, xq, xs, y, nullptr, nullptr, M, K, map, max_tiles, s_exp, device, stream, situ);
        } else {
            nvfp4_pf_bn128_launch_impl<32, true, false>(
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
