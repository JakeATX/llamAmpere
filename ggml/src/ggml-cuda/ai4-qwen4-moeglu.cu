// [Q4_AI4_MOE_GLU] SM 8.0+ (Ampere) fused AI+ routed-expert gate + up + SwiGLU (+ optional H256 int8
// activation prep into ctx.ai_prep_cache for down_exps). Standalone CUDA TU (zero edits to ai4.cu).
#include "ai4-qwen4-moeglu.cuh"
#include "ctx-slots.cuh"
#include "ai4-kern.cuh"
#include "ai4-mm.cuh"
#include "ait5a16.cuh"
#include "ggml-impl.h"
#include "wstable.cuh"

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <cstring>

bool ggml_cuda_q4_ai4_moeglu_enabled() {
    static const bool on = [] {
        const char * e = getenv("GGML_CUDA_Q4_AI4_MOE_GLU");
        return e != nullptr && atoi(e) != 0;
    }();
    return on;
}

#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)

int ggml_cuda_try_fuse_q4_ai4_moeglu(ggml_backend_cuda_context *, const ggml_cgraph *, int, q4_ai4_moeglu_is_local_fn) {
    return 0;
}

#else

namespace ai4_q4_moeglu {

using rq4::cp_async16;
using rq4::cp_async_commit;
using rq4::cp_async_wait;
using rq4::mma_s8;
using rq4::magic_i2f;

static constexpr int MAX_ROUTES      = 64;
static constexpr int MAX_ROUTES_WIDE = 256;
static constexpr int MAX_HB          = 8;     // supports M <= 2048 for fused H256 epilogue
static constexpr int CNT_SLOTS       = 16;
static constexpr int CNT_STRIDE      = MAX_ROUTES * MAX_HB;
static __device__ unsigned int moeglu_arrive[CNT_SLOTS * CNT_STRIDE];

static bool q4_mu_wide_enabled() {
    static const bool on = [] {
        const char * e = std::getenv("GGML_CUDA_Q4_MU_WIDE");
        if (e == nullptr || e[0] == '\0') {
            return true;
        }
        return std::atoi(e) != 0;
    }();
    return on;
}

static int moeglu_cnt_slot(const ggml_backend_cuda_context & ctx) {
    static ggml_cuda_slot_table & slots = *new ggml_cuda_slot_table("moeglu_cnt_slot", CNT_SLOTS);
    return slots.get(&ctx);
}

static bool ai_prep_cache_on() {
    static const bool on = [] {
        const char * k = getenv("LLAMA_KAIFUSE");
        const char * p = getenv("GGML_CUDA_AI_PREP_CACHE");
        return (!k || atoi(k) != 0) && (!p || atoi(p) != 0);
    }();
    return on;
}

static bool moeglu_type_ok(ggml_type t) {
    return t == GGML_TYPE_AIT5_U || t == GGML_TYPE_AIT4_U || t == GGML_TYPE_AIT3_U || t == GGML_TYPE_AIT2_U ||
           t == GGML_TYPE_AIT4_U2_512 || t == GGML_TYPE_AIT3_U2_512 || t == GGML_TYPE_AIT2_U2_512;
}

template <int LAY>
constexpr __host__ __device__ int stage_bytes() {
    // CHB tiles (16-B aligned) + 32 B weight scales (16 fp16) + 32 B act scales (8 fp32)
    return ai4k::ch_bytes<LAY>() + 64;
}

template <int LAY, int WARPS>
constexpr __host__ __device__ int moeglu_smem_bytes() {
    constexpr int ring_b = WARPS * 2 * stage_bytes<LAY>();
    // 2 tensors (gate + up) x (WARPS - 1) warps x 4 floats x 32 lanes
    constexpr int red_b  = 2 * (WARPS - 1) * 4 * 32 * 4;
    return ring_b > red_b ? ring_b : red_b;
}

template <uint32_t MULT>
static __device__ __forceinline__ uint32_t lv1_u(const uint32_t s) {
    return ai4k::dp4a_u32(s * MULT, 0x40404040u, 128u - 32768u);
}

static __device__ __forceinline__ uint32_t pack4_b1(
        const uint32_t r0, const uint32_t r1, const uint32_t r2, const uint32_t r3) {
    return __byte_perm(__byte_perm(r0, r1, 0x0051), __byte_perm(r2, r3, 0x0051), 0x5410);
}

template <uint32_t MULT>
static __device__ __forceinline__ void levels8_k4(
        const uint32_t w, const uint32_t wp, uint32_t & lo, uint32_t & hi) {
    const uint32_t f20 = __funnelshift_r(w, wp, 20);
    const uint32_t w4  = w >> 4;
    const uint32_t s0  = __byte_perm(f20, 0u, 0x4421);
    const uint32_t s1  = __byte_perm(w, wp, 0x0043) & 0xFFFFu;
    const uint32_t s2  = f20 & 0xFFFFu;
    const uint32_t s3  = w >> 16;
    const uint32_t s4  = __byte_perm(w4, 0u, 0x4421);
    const uint32_t s5  = __byte_perm(w,  0u, 0x4421);
    const uint32_t s6  = w4 & 0xFFFFu;
    const uint32_t s7  = w  & 0xFFFFu;
    lo = pack4_b1(lv1_u<MULT>(s0), lv1_u<MULT>(s1), lv1_u<MULT>(s2), lv1_u<MULT>(s3));
    hi = pack4_b1(lv1_u<MULT>(s4), lv1_u<MULT>(s5), lv1_u<MULT>(s6), lv1_u<MULT>(s7));
}

static __device__ __forceinline__ ai4k::k5win k3_row_win(int R) {
    int s = 24 * R - 13;
    if (s < 0) {
        s += 384;
    }
    ai4k::k5win r;
    r.w0 = s >> 5;
    r.sh = s & 31;
    r.w1 = (r.w0 + 1 == 12) ? 0 : (r.w0 + 1);
    return r;
}

template <uint32_t MULT>
static __device__ __forceinline__ void levels8_k3(
        const uint32_t * __restrict__ tile, int w0_idx, int w1_idx, int sh,
        uint32_t & lo, uint32_t & hi) {
    const uint32_t w0    = tile[w0_idx];
    const uint32_t w1    = tile[w1_idx];
    const uint32_t f_top = __funnelshift_l(w1, w0, sh);
    const uint32_t f_bot = (sh == 27) ? w1 : __funnelshift_l(w1, w0, sh + 5);
    lo = ai4k::levels4_kr<3, MULT>(f_top >> 7);
    hi = ai4k::levels4_kr<3, MULT>(f_bot);
}

template <uint32_t MULT>
static __device__ __forceinline__ void levels8_k2(
        const uint32_t * __restrict__ tile, int w0_idx, int w1_idx, int sh,
        uint32_t & lo, uint32_t & hi) {
    const uint32_t w0 = tile[w0_idx];
    const uint32_t w1 = tile[w1_idx];
    const uint32_t f  = __funnelshift_l(w1, w0, sh);
    lo = ai4k::levels4_kr<2, MULT>(f >> 8);
    hi = ai4k::levels4_kr<2, MULT>(f);
}

template <uint32_t MULT>
static __device__ __forceinline__ void levels8_k5(
        const uint32_t * __restrict__ tile, int w0_idx, int w1_idx, int w2_idx, int sh0, int sh1,
        uint32_t & lo, uint32_t & hi) {
    const uint32_t u0 = tile[w0_idx];
    const uint32_t u1 = tile[w1_idx];
    const uint32_t u2 = tile[w2_idx];
    const uint32_t f0 = __funnelshift_l(u1, u0, sh0);
    const uint32_t v0 = (sh0 < 12) ? u0 : u1;
    const uint32_t v1 = (sh0 < 12) ? u1 : u2;
    const uint32_t f1 = __funnelshift_l(v1, v0, sh1);
    lo = ai4k::levels4_k5<MULT>(f0);
    hi = ai4k::levels4_k5<MULT>(f1);
}

static __device__ __forceinline__ float eval_swiglu(const float g, const float u) {
    return u * (g / (1.0f + expf(-g)));
}

static int q4f_moeglu_fast_env() {
    static const int mode = []() -> int {
        const char * e = std::getenv("GGML_CUDA_Q4F_MOEGLU_FAST");
        if (e == nullptr || e[0] == '\0') {
            return 0;
        }
        const int v = std::atoi(e);
        return (v == 1 || v == 2) ? v : 0;
    }();
    return mode;
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
static __device__ __forceinline__ uint64_t l2_evict_first() {
    uint64_t pol;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
    return pol;
}

static __device__ __forceinline__ void cp_async16_ef(void * dst, const void * src, uint64_t pol) {
    const uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(dst));
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    (void) pol;
    asm volatile(
        "cp.async.cg.shared.global [%0], [%1], 16;\n"
        :: "r"(smem_addr), "l"(src) : "memory");
#else
    asm volatile(
        "cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;\n"
        :: "r"(smem_addr), "l"(src), "l"(pol) : "memory");
#endif
}

static __device__ __forceinline__ void mma_s8_magic(
        int (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1, int magic) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(magic));
}

static __device__ __forceinline__ void mma_s8_acc(
        int (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
#endif

// Fused direct-grouped gate + up + SwiGLU kernel (4 warps/CTA, 2-stage interleaved gate/up cp.async ring).
// Grid = (M / 16 slabs, n_used * n_tok).
// When FUSE_AIPREP is true, the 16th slab CTA arriving for (own, hb = slab >> 4) rotates & quantizes
// the 256-col H256 block of Y_glu directly into (ai_q, ai_s) for downstream down_exps.
template <int LAY, int XSH, bool FUSE_AIPREP, int KT = 0, int MAX_WORDS = 2>
static __global__ void __launch_bounds__(128, 4) k_q4_ai4_moeglu(
        const uint8_t * __restrict__ W_gate,
        const uint8_t * __restrict__ W_up,
        const int8_t  * __restrict__ Xq,
        const float   * __restrict__ Xs,
        float         * __restrict__ Y_glu,
        int8_t        * __restrict__ ai_q,
        float         * __restrict__ ai_s,
        int cnt_off,
        int M, int Kr,
        const int64_t nb02,
        const char * __restrict__ ids_ptr,
        int64_t ids_nb0, int64_t ids_nb1,
        int n_used, int n_expert, int ne11) {
    static_assert(LAY == ai4k::LAY_AIT5_U || LAY == ai4k::LAY_AIT4_U || LAY == ai4k::LAY_AIT3_U || LAY == ai4k::LAY_AIT2_U ||
                  LAY == ai4k::LAY_AIT4_U2_512 || LAY == ai4k::LAY_AIT3_U2_512 || LAY == ai4k::LAY_AIT2_U2_512,
                  "unit or U2_512 layout");
    constexpr int WARPS = 4;

    const int lane   = threadIdx.x & 31;
    const int warp   = threadIdx.x >> 5;
    const int slab   = (int) blockIdx.x;
    const int own    = (int) blockIdx.y;
    const int routes = (int) gridDim.y; // n_used * n_tok <= 64

    const bool pow2_used = (n_used & (n_used - 1)) == 0;
    const int  used_sh   = __ffs(n_used) - 1;
    const int  used_mask = n_used - 1;
    const bool contig_ids = (ids_nb0 == (int64_t) sizeof(int32_t)) &&
                            (ids_nb1 == (int64_t) n_used * (int64_t) sizeof(int32_t));
    auto read_id = [&](int r) -> int {
        if (contig_ids) {
            return ((const int32_t *) ids_ptr)[r];
        }
        const int tok_r = pow2_used ? (r >> used_sh) : (r / n_used);
        const int u_r   = pow2_used ? (r & used_mask) : (r - tok_r * n_used);
        return *(const int32_t *) (ids_ptr + u_r * ids_nb0 + tok_r * ids_nb1);
    };

    const int e = read_id(own);
    if (e < 0 || e >= n_expert) {
        if (threadIdx.x < 16) {
            Y_glu[(int64_t) own * M + slab * 16 + threadIdx.x] = 0.0f;
        }
        if constexpr (FUSE_AIPREP) {
            __shared__ unsigned int last_inv;
            const int hb    = slab >> 4;
            const int n_hb  = M / RQ4_HB;
            const int c_idx = own * n_hb + hb;
            __threadfence();
            __syncthreads();
            if (threadIdx.x == 0) {
                unsigned int * cnt = moeglu_arrive + cnt_off;
                const unsigned int old = atomicAdd(&cnt[c_idx], 1u);
                last_inv = (old == 15u);
                if (old == 15u) {
                    cnt[c_idx] = 0u;
                }
            }
            __syncthreads();
            if (last_inv && warp == 0) {
                __threadfence();
                float v[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
                rq4::quantize_act_regs<false, false, false>(v, hb, ai_q, ai_s, M, own);
            }
        }
        return;
    }

    uint32_t m[MAX_WORDS];
#pragma unroll
    for (int w = 0; w < MAX_WORDS; ++w) {
        const int r = w * 32 + lane;
        const int id_w = (r < routes) ? read_id(r) : -1;
        m[w] = __ballot_sync(0xffffffffu, (r < routes) && (id_w == e));
    }

    const int own_w         = own >> 5;
    const uint32_t own_mask = (1u << (own & 31)) - 1u;
    int before = 0;
#pragma unroll
    for (int w = 0; w < MAX_WORDS; ++w) {
        const uint32_t prior_w = (w < own_w) ? m[w] : ((w == own_w) ? (m[w] & own_mask) : 0u);
        before += __popc(prior_w);
    }
    if ((before & 7) != 0) {
        return;
    }

    constexpr int CHB = ai4k::ch_bytes<LAY>();
    constexpr int UB  = ai4k::u_bytes<LAY>();
    constexpr bool IS_V2 = ai4k::lay_v2<LAY>();
    constexpr int64_t BLK_STEP = IS_V2 ? (int64_t) ai4k::v2_block_bytes<LAY>() : (int64_t) WARPS * UB;
    constexpr int ST  = stage_bytes<LAY>();
    constexpr int CHP = CHB / 16;
    constexpr int KR  = ai4k::lay_rate<LAY>();
    constexpr int TW  = 4 * KR;
    constexpr uint32_t MULT = ai4k::lay_mul<LAY>();

    extern __shared__ __align__(16) uint8_t smem[];
    __shared__ int s_wcols[8];
    uint8_t * ring = smem + warp * 2 * ST;
    int * wcols = (int *) ring;
    const uint32_t lower = (1u << lane) - 1u;
    int N = 0;
#pragma unroll
    for (int w = 0; w < MAX_WORDS; ++w) {
        const uint32_t fw = (w < own_w) ? 0u : ((w == own_w) ? (m[w] & ~own_mask) : m[w]);
        if (N < 8 && fw != 0u) {
            if (fw & (1u << lane)) {
                const int idx = N + __popc(fw & lower);
                if (idx < 8) {
                    const int col = w * 32 + lane;
                    wcols[idx] = col;
                    if (warp == 0) {
                        s_wcols[idx] = col;
                    }
                }
            }
            N += __popc(fw);
        }
    }
    if (N > 8) {
        N = 8;
    }
    __syncwarp();

    const int K    = KT > 0 ? KT : Kr;
    const int nk   = K / 128;
    const int xsn  = K >> (7 + XSH);
    const int g    = lane >> 2;
    const int t    = lane & 3;
    const int hi_t = t >> 1;

    auto route_to_xrow = [&](int r) -> int {
        if (ne11 == n_used) {
            return r;
        }
        if (ne11 == 1) {
            return pow2_used ? (r >> used_sh) : (r / n_used);
        }
        const int tok_r = pow2_used ? (r >> used_sh) : (r / n_used);
        const int u_r   = pow2_used ? (r & used_mask) : (r - tok_r * n_used);
        return tok_r * ne11 + (u_r % ne11);
    };

    const bool has_n  = (g < N);
    const int xrow_g  = has_n ? route_to_xrow(wcols[g]) : 0;
    const int tl      = (t & 1) * 2 + hi_t;
    const int8_t * xr_pf = Xq + (int64_t) xrow_g * K + (int64_t) warp * 128 + tl * 32;

    const int sn      = lane - 8;
    const bool s_live = (lane >= 8 && lane < 16 && sn < N);
    const int xrow_s  = s_live ? route_to_xrow(wcols[sn]) : 0;
    const float * xsr = s_live ? (Xs + (int64_t) xrow_s * xsn) : Xs;

    const int c_out = 2 * t;
    const int col0_i = (warp == 0 && c_out < N)     ? wcols[c_out]     : 0;
    const int col1_i = (warp == 0 && c_out + 1 < N) ? wcols[c_out + 1] : 0;
    const uint32_t ep = (uint32_t) col0_i | ((uint32_t) col1_i << 8) | ((uint32_t) N << 16);
    __syncwarp();

    const int64_t slab_off = (int64_t) e * nb02 + (int64_t) slab * ai4k::slab_bytes_l<LAY>(K);
    const uint8_t * wg_pf = W_gate + slab_off + (IS_V2 ? 0 : (int64_t) warp * UB);
    const uint8_t * wu_pf = W_up   + slab_off + (IS_V2 ? 0 : (int64_t) warp * UB);
    constexpr bool EXACT_NMY = (KT > 0) && ((KT / 128) % WARPS == 0);
    const int nmy = EXACT_NMY ? (KT / (128 * WARPS)) : ((nk - warp + WARPS - 1) / WARPS);

    const int gp = (g + 15) & 15;
    int w_a0 = 0, w_a1 = 0, w_a2 = 0, w_b0 = 0, w_b1 = 0, w_b2 = 0, w_sh = 0, w_sh1 = 0;
    if constexpr (KR == 5) {
        const ai4k::k5win wa0 = ai4k::k5_win(g, 0);
        const ai4k::k5win wa1 = ai4k::k5_win(g, 1);
        w_a0  = wa0.w0;
        w_a1  = wa0.w1;
        w_a2  = wa1.w1;
        w_b0  = (wa0.w0 + 10 >= 20) ? (wa0.w0 - 10) : (wa0.w0 + 10);
        w_b1  = (wa0.w1 + 10 >= 20) ? (wa0.w1 - 10) : (wa0.w1 + 10);
        w_b2  = (wa1.w1 + 10 >= 20) ? (wa1.w1 - 10) : (wa1.w1 + 10);
        w_sh  = wa0.sh;
        w_sh1 = (wa0.sh < 12) ? (wa0.sh + 20) : (wa0.sh - 12);
    } else if constexpr (KR == 3) {
        const ai4k::k5win wa = k3_row_win(g);
        w_a0 = wa.w0;
        w_a1 = wa.w1;
        w_b0 = (wa.w0 + 6 >= 12) ? (wa.w0 - 6) : (wa.w0 + 6);
        w_b1 = (wa.w1 + 6 >= 12) ? (wa.w1 - 6) : (wa.w1 + 6);
        w_sh = wa.sh;
    } else if constexpr (KR == 2) {
        const ai4k::k5win wa = ai4k::kr_win<2>(g, 1);
        w_a0 = wa.w0;
        w_a1 = wa.w1;
        w_b0 = (wa.w0 + 4) & 7;
        w_b1 = (wa.w1 + 4) & 7;
        w_sh = wa.sh;
    }
    (void) gp; (void) w_a0; (void) w_a1; (void) w_a2; (void) w_b0; (void) w_b1; (void) w_b2; (void) w_sh; (void) w_sh1;

    auto load_chunk = [&](const uint8_t * uptr, int kc, int slot, bool load_xsc) {
        uint8_t * st = ring + slot * ST;
        const uint8_t * tiles = uptr + ai4k::U_SC + (IS_V2 ? (int64_t) warp * CHB : 0);
#pragma unroll
        for (int r = 0; r < (CHP + 31) / 32; ++r) {
            if (CHP % 32 == 0 || lane + 32 * r < CHP) {
                cp_async16(st + r * 512 + lane * 16, tiles + r * 512 + lane * 16, true);
            }
        }
        const bool is_wsc = (lane < 8);
        const bool is_xsc = load_xsc && (lane >= 8 && lane < 16);
        const void * src  = is_wsc ? (const void *) (uptr + lane * 4)
                                   : (s_live ? (const void *) (xsr + (kc >> XSH)) : (const void *) xsr);
        ai4k::cp_async4_guard(st + CHB + lane * 4, src, is_wsc || (load_xsc && s_live), is_wsc || is_xsc);
    };

    auto ldx = [&](const int8_t * xp, uint4 & v0, uint4 & v1) {
        if (has_n) {
            const uint4 * src = (const uint4 *) xp;
            v0 = __ldg(src);
            v1 = __ldg(src + 1);
        } else {
            v0 = make_uint4(0, 0, 0, 0);
            v1 = make_uint4(0, 0, 0, 0);
        }
    };

    auto mma_chunk = [&](const uint8_t * st, const uint4 & x0, const uint4 & x1,
                         const float dx0, const float dx1, float (&acc)[4]) {
        const uint32_t * tw_base = (const uint32_t *) st + t * TW;
        const half * sdw = (const half *) (st + CHB);
        const float d0 = __half2float(sdw[g]);
        const float d1 = __half2float(sdw[g + 8]);

        int p[4] = { 0, 0, 0, 0 };
        int q[4] = { 0, 0, 0, 0 };
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t * tile = tw_base + (4 * j) * TW;
            uint32_t a[4];
            if constexpr (KR == 5) {
                levels8_k5<MULT>(tile, w_a0, w_a1, w_a2, w_sh, w_sh1, a[0], a[2]);
                levels8_k5<MULT>(tile, w_b0, w_b1, w_b2, w_sh, w_sh1, a[1], a[3]);
            } else if constexpr (KR == 4) {
                levels8_k4<MULT>(tile[g],     tile[gp],    a[0], a[2]);
                levels8_k4<MULT>(tile[g + 8], tile[g + 7], a[1], a[3]);
            } else if constexpr (KR == 3) {
                levels8_k3<MULT>(tile, w_a0, w_a1, w_sh, a[0], a[2]);
                levels8_k3<MULT>(tile, w_b0, w_b1, w_sh, a[1], a[3]);
            } else {
                levels8_k2<MULT>(tile, w_a0, w_a1, w_sh, a[0], a[2]);
                levels8_k2<MULT>(tile, w_b0, w_b1, w_sh, a[1], a[3]);
            }

            const uint32_t ev = (j == 0) ? x0.x : (j == 1) ? x0.z : (j == 2) ? x1.x : x1.z;
            const uint32_t od = (j == 0) ? x0.y : (j == 1) ? x0.w : (j == 2) ? x1.y : x1.w;
            const uint32_t sj = __shfl_xor_sync(0xffffffffu, hi_t ? ev : od, 2);
            const uint32_t b0 = hi_t ? sj : ev;
            const uint32_t b1 = hi_t ? od : sj;
            if (j < 2) {
                mma_s8(p, a, b0, b1);
            } else {
                mma_s8(q, a, b0, b1);
            }
        }
        acc[0] += magic_i2f(p[0] + q[0]) * (d0 * dx0);
        acc[1] += magic_i2f(p[1] + q[1]) * (d0 * dx1);
        acc[2] += magic_i2f(p[2] + q[2]) * (d1 * dx0);
        acc[3] += magic_i2f(p[3] + q[3]) * (d1 * dx1);
    };

    float acc_g[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    float acc_u[4] = { 0.0f, 0.0f, 0.0f, 0.0f };

    if (EXACT_NMY || nmy > 0) {
        int kc = warp;
        load_chunk(wg_pf, kc, 0, true);
        cp_async_commit();
        wg_pf += BLK_STEP;

        uint4 nx0, nx1;
        ldx(xr_pf, nx0, nx1);
        xr_pf += (int64_t) WARPS * 128;

#pragma unroll 1
        for (int i = 0; i < nmy; ++i) {
            // Issue up[i] into slot 1 while waiting for gate[i] in slot 0
            load_chunk(wu_pf, kc, 1, false);
            cp_async_commit();
            wu_pf += BLK_STEP;
            cp_async_wait<1>();
            __syncwarp();

            const uint4 x0 = nx0;
            const uint4 x1 = nx1;
            const float * sdx = (const float *) (ring + CHB + 32);
            const float dx0 = sdx[2 * t];
            const float dx1 = sdx[2 * t + 1];

            mma_chunk(ring, x0, x1, dx0, dx1, acc_g);
            __syncwarp();

            kc += WARPS;
            if (i + 1 < nmy) {
                load_chunk(wg_pf, kc, 0, true);
                cp_async_commit();
                wg_pf += BLK_STEP;
                cp_async_wait<1>();
                __syncwarp();
                ldx(xr_pf, nx0, nx1);
                xr_pf += (int64_t) WARPS * 128;
            } else {
                cp_async_wait<0>();
                __syncwarp();
            }

            mma_chunk(ring + ST, x0, x1, dx0, dx1, acc_u);
            __syncwarp();
        }
    }

    // Alias dead cp.async ring for split-K reduction (exact warp 1..WARPS-1 ascending sum order)
    __syncthreads();
    const int N_ep = (int) ((ep >> 16) & 0xFFu);
    float * red = (float *) smem;
    constexpr int RED_STRIDE = (WARPS - 1) * 4 * 32;
    if (warp > 0 && c_out < N_ep) {
        red[((warp - 1) * 4 + 0) * 32 + lane] = acc_g[0];
        red[((warp - 1) * 4 + 2) * 32 + lane] = acc_g[2];
        red[RED_STRIDE + ((warp - 1) * 4 + 0) * 32 + lane] = acc_u[0];
        red[RED_STRIDE + ((warp - 1) * 4 + 2) * 32 + lane] = acc_u[2];
        if (c_out + 1 < N_ep) {
            red[((warp - 1) * 4 + 1) * 32 + lane] = acc_g[1];
            red[((warp - 1) * 4 + 3) * 32 + lane] = acc_g[3];
            red[RED_STRIDE + ((warp - 1) * 4 + 1) * 32 + lane] = acc_u[1];
            red[RED_STRIDE + ((warp - 1) * 4 + 3) * 32 + lane] = acc_u[3];
        }
    }
    __syncthreads();

    if (warp == 0 && c_out < N_ep) {
#pragma unroll
        for (int w = 0; w < WARPS - 1; ++w) {
            acc_g[0] += red[(w * 4 + 0) * 32 + lane];
            acc_g[2] += red[(w * 4 + 2) * 32 + lane];
            acc_u[0] += red[RED_STRIDE + (w * 4 + 0) * 32 + lane];
            acc_u[2] += red[RED_STRIDE + (w * 4 + 2) * 32 + lane];
            if (c_out + 1 < N_ep) {
                acc_g[1] += red[(w * 4 + 1) * 32 + lane];
                acc_g[3] += red[(w * 4 + 3) * 32 + lane];
                acc_u[1] += red[RED_STRIDE + (w * 4 + 1) * 32 + lane];
                acc_u[3] += red[RED_STRIDE + (w * 4 + 3) * 32 + lane];
            }
        }
        const int col0 = (int) (ep & 0xFFu);
        const int col1 = (int) ((ep >> 8) & 0xFFu);
        const int r = slab * 16 + g;
        Y_glu[(int64_t) col0 * M + r]     = eval_swiglu(acc_g[0], acc_u[0]);
        Y_glu[(int64_t) col0 * M + r + 8] = eval_swiglu(acc_g[2], acc_u[2]);
        if (c_out + 1 < N_ep) {
            Y_glu[(int64_t) col1 * M + r]     = eval_swiglu(acc_g[1], acc_u[1]);
            Y_glu[(int64_t) col1 * M + r + 8] = eval_swiglu(acc_g[3], acc_u[3]);
        }
    }

    if constexpr (FUSE_AIPREP) {
        __shared__ unsigned int last_s;
        const int hb    = slab >> 4;
        const int n_hb  = M / RQ4_HB;
        const int c_idx = own * n_hb + hb;
        __threadfence();
        __syncthreads();
        if (threadIdx.x == 0) {
            unsigned int * cnt = moeglu_arrive + cnt_off;
            const unsigned int old = atomicAdd(&cnt[c_idx], 1u);
            last_s = (old == 15u);
            if (old == 15u) {
                cnt[c_idx] = 0u;
            }
        }
        __syncthreads();
        if (last_s) {
            __threadfence();
            for (int idx = warp; idx < N_ep; idx += WARPS) {
                const int col = s_wcols[idx];
                const float * row = Y_glu + (int64_t) col * M + hb * RQ4_HB;
                const float4 a0 = __ldcg((const float4 *) (row + lane * 8 + 0));
                const float4 a1 = __ldcg((const float4 *) (row + lane * 8 + 4));
                float v[8] = { a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w };
                rq4::quantize_act_regs<false, false, false>(v, hb, ai_q, ai_s, M, col);
            }
        }
    }
}

// [Q4F-MOEGLU-FAST] Opt-in fast K=2048 gate+up+SwiGLU routed-expert kernel (GGML_CUDA_Q4F_MOEGLU_FAST=1|2,
// default off; 0-ULP bit-exact to k_q4_ai4_moeglu<LAY, 1, false, 2048>):
// - __launch_bounds__(128, 8) -> REG<=64 (8 CTAs/SM = +33% occupancy over stock REG=79/80 6 CTAs/SM)
// - Host-specialized strided/contiguous-id fast prologue (FAST_MODE 1|2, 0 software divisions)
// - Pre-shuffles B fragments ONCE per K-chunk for both gate & up (halves SHFL.XOR + eliminates 12 SELs)
// - Single p[4] accumulator via mma_s8_magic + mma_s8_acc (-4 regs, -24 insns/iter, 0-ULP exact)
// - Optional L2::evict_first on expert weights (mode=2) to keep shared Xq hot in L2
template <int LAY, int FAST_MODE, bool L2_EF, int MAX_WORDS = 2>
static __global__ void __launch_bounds__(128, 8) k_q4f_ai4_moeglu_fast(
        const uint8_t * __restrict__ W_gate,
        const uint8_t * __restrict__ W_up,
        const int8_t  * __restrict__ Xq,
        const float   * __restrict__ Xs,
        float         * __restrict__ Y_glu,
        int M,
        const int64_t nb02,
        const int32_t * __restrict__ ids,
        int ids_s1, int n_used, int n_expert) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    static_assert(LAY == ai4k::LAY_AIT5_U || LAY == ai4k::LAY_AIT4_U || LAY == ai4k::LAY_AIT3_U || LAY == ai4k::LAY_AIT2_U ||
                  LAY == ai4k::LAY_AIT4_U2_512 || LAY == ai4k::LAY_AIT3_U2_512 || LAY == ai4k::LAY_AIT2_U2_512,
                  "unit or U2_512 layout");
    static_assert(FAST_MODE == 1 || FAST_MODE == 2, "fast route mode");
    constexpr int WARPS = 4;
    constexpr int K     = 2048;
    constexpr int NMY   = K / (128 * WARPS); // 4
    constexpr int XSN   = K >> 8;            // 8 (XSH=1)

    const int lane      = threadIdx.x & 31;
    const int warp      = threadIdx.x >> 5;
    const int slab      = (int) blockIdx.x;
    const int own       = (int) blockIdx.y;
    const int routes    = (int) gridDim.y; // n_used * n_tok <= 64
    const int used_sh   = __ffs(n_used) - 1;
    const int used_mask = n_used - 1;
    auto read_id = [&](int r) -> int {
        return ids[(int64_t) (r >> used_sh) * ids_s1 + (r & used_mask)];
    };

    const int e = read_id(own);
    if (e < 0 || e >= n_expert) {
        if (threadIdx.x < 16) {
            Y_glu[(int64_t) own * M + slab * 16 + threadIdx.x] = 0.0f;
        }
        return;
    }

    uint32_t m[MAX_WORDS];
#pragma unroll
    for (int w = 0; w < MAX_WORDS; ++w) {
        const int r = w * 32 + lane;
        const int id_w = (r < routes) ? read_id(r) : -1;
        m[w] = __ballot_sync(0xffffffffu, (r < routes) && (id_w == e));
    }

    const int own_w         = own >> 5;
    const uint32_t own_mask = (1u << (own & 31)) - 1u;
    int before = 0;
#pragma unroll
    for (int w = 0; w < MAX_WORDS; ++w) {
        const uint32_t prior_w = (w < own_w) ? m[w] : ((w == own_w) ? (m[w] & own_mask) : 0u);
        before += __popc(prior_w);
    }
    if ((before & 7) != 0) {
        return;
    }

    constexpr int CHB = ai4k::ch_bytes<LAY>();
    constexpr int UB  = ai4k::u_bytes<LAY>();
    constexpr bool IS_V2 = ai4k::lay_v2<LAY>();
    constexpr int64_t BLK_STEP = IS_V2 ? (int64_t) ai4k::v2_block_bytes<LAY>() : (int64_t) WARPS * UB;
    constexpr int ST  = stage_bytes<LAY>();
    constexpr int CHP = CHB / 16;
    constexpr int KR  = ai4k::lay_rate<LAY>();
    constexpr int TW  = 4 * KR;
    constexpr uint32_t MULT = ai4k::lay_mul<LAY>();

    extern __shared__ __align__(16) uint8_t smem[];
    uint8_t * ring = smem + warp * 2 * ST;
    int * wcols = (int *) ring;
    const uint32_t lower = (1u << lane) - 1u;
    int N = 0;
#pragma unroll
    for (int w = 0; w < MAX_WORDS; ++w) {
        const uint32_t fw = (w < own_w) ? 0u : ((w == own_w) ? (m[w] & ~own_mask) : m[w]);
        if (N < 8 && fw != 0u) {
            if (fw & (1u << lane)) {
                const int idx = N + __popc(fw & lower);
                if (idx < 8) {
                    wcols[idx] = w * 32 + lane;
                }
            }
            N += __popc(fw);
        }
    }
    if (N > 8) {
        N = 8;
    }
    __syncwarp();

    const int g    = lane >> 2;
    const int t    = lane & 3;
    const int hi_t = t >> 1;

    auto route_to_xrow = [&](int r) -> int {
        if constexpr (FAST_MODE == 1) {
            return r;
        } else {
            return r >> used_sh;
        }
    };

    const bool has_n     = (g < N);
    const int xrow_g     = has_n ? route_to_xrow(wcols[g]) : 0;
    const int tl         = (t & 1) * 2 + hi_t;
    const int8_t * xr_pf = Xq + (int64_t) xrow_g * K + (int64_t) warp * 128 + tl * 32;

    const int sn         = lane - 8;
    const bool s_live    = (lane >= 8 && lane < 16 && sn < N);
    const int xrow_s     = s_live ? route_to_xrow(wcols[sn]) : 0;
    const float * xsr_pf = s_live ? (Xs + (int64_t) xrow_s * XSN + (warp >> 1)) : Xs;

    const int c_out  = 2 * t;
    const int col0_i = (warp == 0 && c_out < N)     ? wcols[c_out]     : 0;
    const int col1_i = (warp == 0 && c_out + 1 < N) ? wcols[c_out + 1] : 0;
    const uint32_t ep = (uint32_t) col0_i | ((uint32_t) col1_i << 8) | ((uint32_t) N << 16);
    __syncwarp();

    const int64_t slab_off = (int64_t) e * nb02 + (int64_t) slab * ai4k::slab_bytes_l<LAY>(K);
    const uint8_t * wg_pf = W_gate + slab_off + (IS_V2 ? 0 : (int64_t) warp * UB);
    const uint8_t * wu_pf = W_up   + slab_off + (IS_V2 ? 0 : (int64_t) warp * UB);

    const int gp = (g + 15) & 15;
    uint32_t w_pack = 0u;
    if constexpr (KR == 5) {
        const ai4k::k5win wa0 = ai4k::k5_win(g, 0);
        const ai4k::k5win wa1 = ai4k::k5_win(g, 1);
        w_pack = (uint32_t) wa0.w0 | ((uint32_t) wa0.w1 << 8) | ((uint32_t) wa1.w1 << 16) | ((uint32_t) wa0.sh << 24);
        asm("" : "+r"(w_pack));
    } else if constexpr (KR == 3) {
        const ai4k::k5win wa = k3_row_win(g);
        const int wb0 = (wa.w0 + 6 >= 12) ? (wa.w0 - 6) : (wa.w0 + 6);
        const int wb1 = (wa.w1 + 6 >= 12) ? (wa.w1 - 6) : (wa.w1 + 6);
        w_pack = (uint32_t) wa.w0 | ((uint32_t) wa.w1 << 4) |
                 ((uint32_t) wb0 << 8) | ((uint32_t) wb1 << 12) | ((uint32_t) wa.sh << 16);
        asm("" : "+r"(w_pack));
    } else if constexpr (KR == 2) {
        const ai4k::k5win wa = ai4k::kr_win<2>(g, 1);
        const int wb0 = (wa.w0 + 4) & 7;
        const int wb1 = (wa.w1 + 4) & 7;
        w_pack = (uint32_t) wa.w0 | ((uint32_t) wa.w1 << 4) |
                 ((uint32_t) wb0 << 8) | ((uint32_t) wb1 << 12) | ((uint32_t) wa.sh << 16);
        asm("" : "+r"(w_pack));
    }
    (void) gp; (void) w_pack;

    const uint64_t pol = L2_EF ? l2_evict_first() : 0ull;

    auto load_chunk = [&](const uint8_t * uptr, int slot, bool load_xsc) {
        uint8_t * st = ring + slot * ST;
        const uint8_t * tiles = uptr + ai4k::U_SC + (IS_V2 ? (int64_t) warp * CHB : 0);
#pragma unroll
        for (int r = 0; r < (CHP + 31) / 32; ++r) {
            if (CHP % 32 == 0 || lane + 32 * r < CHP) {
                if constexpr (L2_EF) {
                    cp_async16_ef(st + r * 512 + lane * 16, tiles + r * 512 + lane * 16, pol);
                } else {
                    cp_async16(st + r * 512 + lane * 16, tiles + r * 512 + lane * 16, true);
                }
            }
        }
        const bool is_wsc = (lane < 8);
        const bool is_xsc = load_xsc && (lane >= 8 && lane < 16);
        const void * src  = is_wsc ? (const void *) (uptr + lane * 4) : (const void *) xsr_pf;
        ai4k::cp_async4_guard(st + CHB + lane * 4, src, is_wsc || (load_xsc && s_live), is_wsc || is_xsc);
    };

    auto ldx = [&](const int8_t * xp, uint4 & v0, uint4 & v1) {
        if (has_n) {
            const uint4 * src = (const uint4 *) xp;
            v0 = __ldg(src);
            v1 = __ldg(src + 1);
        } else {
            v0 = make_uint4(0, 0, 0, 0);
            v1 = make_uint4(0, 0, 0, 0);
        }
    };

    constexpr int   MAGIC_I2F = 0x4B400000;
    constexpr float MAGIC_SUB = 12582912.0f;

    auto mma_chunk = [&](const uint8_t * st, const uint4 & bx0, const uint4 & bx1,
                         const float dx0, const float dx1, float (&acc)[4]) {
        const uint32_t * tw_base = (const uint32_t *) st + t * TW;
        const half * sdw = (const half *) (st + CHB);
        const float d0 = __half2float(sdw[g]);
        const float d1 = __half2float(sdw[g + 8]);

        int p[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t * tile = tw_base + (4 * j) * TW;
            uint32_t a[4];
            if constexpr (KR == 5) {
                const int wa0 = (int) (w_pack & 0xFFu);
                const int wa1 = (int) ((w_pack >> 8) & 0xFFu);
                const int wa2 = (int) ((w_pack >> 16) & 0xFFu);
                const int sh0 = (int) (w_pack >> 24);
                const int sh1 = (sh0 + 20) & 31;
                const int wb0 = (wa0 >= 10) ? (wa0 - 10) : (wa0 + 10);
                const int wb1 = (wa1 >= 10) ? (wa1 - 10) : (wa1 + 10);
                const int wb2 = (wa2 >= 10) ? (wa2 - 10) : (wa2 + 10);
                levels8_k5<MULT>(tile, wa0, wa1, wa2, sh0, sh1, a[0], a[2]);
                levels8_k5<MULT>(tile, wb0, wb1, wb2, sh0, sh1, a[1], a[3]);
            } else if constexpr (KR == 4) {
                levels8_k4<MULT>(tile[g],     tile[gp],    a[0], a[2]);
                levels8_k4<MULT>(tile[g + 8], tile[g + 7], a[1], a[3]);
            } else if constexpr (KR == 3) {
                const int w_a0 = (int) (w_pack & 0xFu);
                const int w_a1 = (int) ((w_pack >> 4) & 0xFu);
                const int w_b0 = (int) ((w_pack >> 8) & 0xFu);
                const int w_b1 = (int) ((w_pack >> 12) & 0xFu);
                const int w_sh = (int) (w_pack >> 16);
                levels8_k3<MULT>(tile, w_a0, w_a1, w_sh, a[0], a[2]);
                levels8_k3<MULT>(tile, w_b0, w_b1, w_sh, a[1], a[3]);
            } else {
                const int w_a0 = (int) (w_pack & 0xFu);
                const int w_a1 = (int) ((w_pack >> 4) & 0xFu);
                const int w_b0 = (int) ((w_pack >> 8) & 0xFu);
                const int w_b1 = (int) ((w_pack >> 12) & 0xFu);
                const int w_sh = (int) (w_pack >> 16);
                levels8_k2<MULT>(tile, w_a0, w_a1, w_sh, a[0], a[2]);
                levels8_k2<MULT>(tile, w_b0, w_b1, w_sh, a[1], a[3]);
            }

            const uint32_t b0 = (j == 0) ? bx0.x : (j == 1) ? bx0.z : (j == 2) ? bx1.x : bx1.z;
            const uint32_t b1 = (j == 0) ? bx0.y : (j == 1) ? bx0.w : (j == 2) ? bx1.y : bx1.w;
            if (j == 0) {
                mma_s8_magic(p, a, b0, b1, MAGIC_I2F);
            } else {
                mma_s8_acc(p, a, b0, b1);
            }
        }
        acc[0] += (__int_as_float(p[0]) - MAGIC_SUB) * (d0 * dx0);
        acc[1] += (__int_as_float(p[1]) - MAGIC_SUB) * (d0 * dx1);
        acc[2] += (__int_as_float(p[2]) - MAGIC_SUB) * (d1 * dx0);
        acc[3] += (__int_as_float(p[3]) - MAGIC_SUB) * (d1 * dx1);
    };

    float acc_g[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    float acc_u[4] = { 0.0f, 0.0f, 0.0f, 0.0f };

    load_chunk(wg_pf, 0, true);
    cp_async_commit();
    wg_pf += BLK_STEP;
    xsr_pf += 2;

    uint4 nx0, nx1;
    ldx(xr_pf, nx0, nx1);
    xr_pf += (int64_t) WARPS * 128;

#pragma unroll 1
    for (int i = 0; i < NMY; ++i) {
        load_chunk(wu_pf, 1, false);
        cp_async_commit();
        wu_pf += BLK_STEP;
        cp_async_wait<1>();
        __syncwarp();

        // Pre-shuffle B fragments ONCE for both gate[i] and up[i]
        uint4 bx0, bx1;
        {
            const uint32_t s0 = __shfl_xor_sync(0xffffffffu, hi_t ? nx0.x : nx0.y, 2);
            bx0.x = hi_t ? s0 : nx0.x;
            bx0.y = hi_t ? nx0.y : s0;
            const uint32_t s1 = __shfl_xor_sync(0xffffffffu, hi_t ? nx0.z : nx0.w, 2);
            bx0.z = hi_t ? s1 : nx0.z;
            bx0.w = hi_t ? nx0.w : s1;
            const uint32_t s2 = __shfl_xor_sync(0xffffffffu, hi_t ? nx1.x : nx1.y, 2);
            bx1.x = hi_t ? s2 : nx1.x;
            bx1.y = hi_t ? nx1.y : s2;
            const uint32_t s3 = __shfl_xor_sync(0xffffffffu, hi_t ? nx1.z : nx1.w, 2);
            bx1.z = hi_t ? s3 : nx1.z;
            bx1.w = hi_t ? nx1.w : s3;
        }
        const float * sdx = (const float *) (ring + CHB + 32);
        const float dx0 = sdx[2 * t];
        const float dx1 = sdx[2 * t + 1];

        mma_chunk(ring, bx0, bx1, dx0, dx1, acc_g);
        __syncwarp();

        if (i + 1 < NMY) {
            load_chunk(wg_pf, 0, true);
            cp_async_commit();
            wg_pf += BLK_STEP;
            xsr_pf += 2;
            cp_async_wait<1>();
            __syncwarp();
            ldx(xr_pf, nx0, nx1);
            xr_pf += (int64_t) WARPS * 128;
        } else {
            cp_async_wait<0>();
            __syncwarp();
        }

        mma_chunk(ring + ST, bx0, bx1, dx0, dx1, acc_u);
        __syncwarp();
    }

    __syncthreads();
    const int N_ep = (int) ((ep >> 16) & 0xFFu);
    float * red = (float *) smem;
    constexpr int RED_STRIDE = (WARPS - 1) * 4 * 32;
    if (warp > 0 && c_out < N_ep) {
        red[((warp - 1) * 4 + 0) * 32 + lane] = acc_g[0];
        red[((warp - 1) * 4 + 2) * 32 + lane] = acc_g[2];
        red[RED_STRIDE + ((warp - 1) * 4 + 0) * 32 + lane] = acc_u[0];
        red[RED_STRIDE + ((warp - 1) * 4 + 2) * 32 + lane] = acc_u[2];
        if (c_out + 1 < N_ep) {
            red[((warp - 1) * 4 + 1) * 32 + lane] = acc_g[1];
            red[((warp - 1) * 4 + 3) * 32 + lane] = acc_g[3];
            red[RED_STRIDE + ((warp - 1) * 4 + 1) * 32 + lane] = acc_u[1];
            red[RED_STRIDE + ((warp - 1) * 4 + 3) * 32 + lane] = acc_u[3];
        }
    }
    __syncthreads();

    if (warp == 0 && c_out < N_ep) {
#pragma unroll
        for (int w = 0; w < WARPS - 1; ++w) {
            acc_g[0] += red[(w * 4 + 0) * 32 + lane];
            acc_g[2] += red[(w * 4 + 2) * 32 + lane];
            acc_u[0] += red[RED_STRIDE + (w * 4 + 0) * 32 + lane];
            acc_u[2] += red[RED_STRIDE + (w * 4 + 2) * 32 + lane];
            if (c_out + 1 < N_ep) {
                acc_g[1] += red[(w * 4 + 1) * 32 + lane];
                acc_g[3] += red[(w * 4 + 3) * 32 + lane];
                acc_u[1] += red[RED_STRIDE + (w * 4 + 1) * 32 + lane];
                acc_u[3] += red[RED_STRIDE + (w * 4 + 3) * 32 + lane];
            }
        }
        const int col0 = (int) (ep & 0xFFu);
        const int col1 = (int) ((ep >> 8) & 0xFFu);
        const int r = slab * 16 + g;
        Y_glu[(int64_t) col0 * M + r]     = eval_swiglu(acc_g[0], acc_u[0]);
        Y_glu[(int64_t) col0 * M + r + 8] = eval_swiglu(acc_g[2], acc_u[2]);
        if (c_out + 1 < N_ep) {
            Y_glu[(int64_t) col1 * M + r]     = eval_swiglu(acc_g[1], acc_u[1]);
            Y_glu[(int64_t) col1 * M + r + 8] = eval_swiglu(acc_g[3], acc_u[3]);
        }
    }
#else
    (void) W_gate; (void) W_up; (void) Xq; (void) Xs; (void) Y_glu; (void) M; (void) nb02;
    (void) ids; (void) ids_s1; (void) n_used; (void) n_expert;
    __trap();
#endif
}

template <int LAY, int XSH, bool FUSE_AIPREP>
static void launch_moeglu(
        const uint8_t * W_gate, const uint8_t * W_up,
        const int8_t * Xq, const float * Xs,
        float * Y_glu, int8_t * ai_q, float * ai_s, int cnt_off,
        int M, int K, int64_t nb02,
        const char * ids_ptr, int64_t ids_nb0, int64_t ids_nb1,
        int n_used, int n_tok, int n_expert, int ne11,
        cudaStream_t stream) {
    constexpr int smem = moeglu_smem_bytes<LAY, 4>();
    const int routes = n_used * n_tok;
    const dim3 grid(M / 16, routes);
    auto dispatch_words = [&](auto mw_tag) {
        constexpr int MW = decltype(mw_tag)::value;
        if constexpr (XSH == 1 && !FUSE_AIPREP) {
            const int fast_m = q4f_moeglu_fast_env();
            const bool pow2_used = (n_used > 0) && ((n_used & (n_used - 1)) == 0);
            if (fast_m != 0 && K == 2048 && pow2_used &&
                    ids_nb0 == (int64_t) sizeof(int32_t) &&
                    ids_nb1 >= 0 && (ids_nb1 % (int64_t) sizeof(int32_t)) == 0 &&
                    (ids_nb1 / (int64_t) sizeof(int32_t)) <= INT32_MAX) {
                const int ids_s1 = (int) (ids_nb1 / (int64_t) sizeof(int32_t));
                const int fmode = (ne11 == n_used) ? 1 : ((ne11 == 1) ? 2 : 0);
                if (fmode != 0) {
                    if constexpr (MW > 2) {
                        static std::atomic<int> logged_wide{-1};
                        if (ggml_log_once(logged_wide)) {
                            GGML_LOG_WARN("[Q4_MU_WIDE] MOEGLU_FAST engaged (mw=%d mode=%d fast=%d M=%d K=%d n_used=%d n_tok=%d routes=%d)\n",
                                          MW, fast_m, fmode, M, K, n_used, n_tok, routes);
                        }
                    } else {
                        static std::atomic<int> logged{-1};
                        if (ggml_log_once(logged)) {
                            GGML_LOG_WARN("[Q4F-MOEGLU-FAST] engaged (mode=%d fast=%d M=%d K=%d n_used=%d n_tok=%d ids_s1=%d)\n",
                                          fast_m, fmode, M, K, n_used, n_tok, ids_s1);
                        }
                    }
                    const int32_t * ids32 = (const int32_t *) ids_ptr;
                    auto run_fast = [&](auto mw_t, auto fm_tag, auto ef_tag) {
                        constexpr int MW_FAST = decltype(mw_t)::value;
                        constexpr int FM = decltype(fm_tag)::value;
                        constexpr bool EF = decltype(ef_tag)::value;
                        k_q4f_ai4_moeglu_fast<LAY, FM, EF, MW_FAST><<<grid, 128, smem, stream>>>(
                            W_gate, W_up, Xq, Xs, Y_glu, M, nb02, ids32, ids_s1, n_used, n_expert);
                    };
                    if (fast_m == 2) {
                        if (fmode == 2) run_fast(mw_tag, std::integral_constant<int, 2>{}, std::true_type{});
                        else            run_fast(mw_tag, std::integral_constant<int, 1>{}, std::true_type{});
                    } else {
                        if (fmode == 2) run_fast(mw_tag, std::integral_constant<int, 2>{}, std::false_type{});
                        else            run_fast(mw_tag, std::integral_constant<int, 1>{}, std::false_type{});
                    }
                    CUDA_CHECK(cudaGetLastError());
                    return;
                }
            }
        }
        if (K == 2048) {
            k_q4_ai4_moeglu<LAY, XSH, FUSE_AIPREP, 2048, MW><<<grid, 128, smem, stream>>>(
                W_gate, W_up, Xq, Xs, Y_glu, ai_q, ai_s, cnt_off, M, K, nb02,
                ids_ptr, ids_nb0, ids_nb1, n_used, n_expert, ne11);
        } else {
            k_q4_ai4_moeglu<LAY, XSH, FUSE_AIPREP, 0, MW><<<grid, 128, smem, stream>>>(
                W_gate, W_up, Xq, Xs, Y_glu, ai_q, ai_s, cnt_off, M, K, nb02,
                ids_ptr, ids_nb0, ids_nb1, n_used, n_expert, ne11);
        }
        CUDA_CHECK(cudaGetLastError());
    };
    if (routes <= 64) {
        dispatch_words(std::integral_constant<int, 2>{});
    } else if (routes <= 128) {
        dispatch_words(std::integral_constant<int, 4>{});
    } else {
        dispatch_words(std::integral_constant<int, 8>{});
    }
}

static bool ranges_overlap(const ggml_tensor * a, const ggml_tensor * b) {
    const uintptr_t a0 = (uintptr_t) a->data;
    const uintptr_t b0 = (uintptr_t) b->data;
    return a0 < b0 + ggml_nbytes(b) && b0 < a0 + ggml_nbytes(a);
}

static bool reserve_ai_prep_entry(
        ggml_backend_cuda_context & ctx, const ggml_tensor * key, int64_t N, int K, int xsh,
        int8_t * & q, float * & s, const void * avoid_ptr = nullptr) {
    static constexpr size_t CACHE_BYTES = 256u << 10;
    const size_t ns    = (size_t) N * (K >> (7 + xsh));
    const size_t q_off = GGML_PAD(ns * sizeof(float), 256);
    const size_t bytes = q_off + (size_t) N * K;
    if (bytes > CACHE_BYTES) {
        return false;
    }
    const int layout = xsh; // AI4_PREP_PLAIN == 0
    auto & pc = ctx.ai_prep_cache;
    ggml_backend_cuda_context::ai_prep_entry * e = nullptr;
    for (auto & c : pc.entries) {
        if (avoid_ptr != nullptr && c.ptr == avoid_ptr) {
            continue;
        }
        if (c.epoch == ctx.graph_epoch && c.src1 == key && c.data == key->data && c.n_rows == N && c.k == K &&
                c.layout == layout && c.dev == ctx.device) {
            e = &c;
            break;
        }
    }
    if (e == nullptr) {
        for (auto & c : pc.entries) {
            if (avoid_ptr != nullptr && c.ptr == avoid_ptr) {
                continue;
            }
            if (c.epoch != ctx.graph_epoch) {
                e = &c;
                break;
            }
            if (e == nullptr || c.last_use < e->last_use) {
                e = &c;
            }
        }
    }
    if (e == nullptr) {
        return false;
    }
    if (e->ptr == nullptr || e->dev != ctx.device || e->cap < bytes) {
        if (e->ptr != nullptr) {
            pc.retired.push_back({ e->ptr, e->cap, e->dev });
        }
        const size_t alloc_sz = std::max(CACHE_BYTES, bytes);
        CUDA_CHECK(ggml_cuda_device_malloc((void **) &e->ptr, alloc_sz, ctx.device));
        e->cap = alloc_sz;
        e->dev = ctx.device;
    }
    e->src1     = key;
    e->data     = key->data;
    e->epoch    = ctx.graph_epoch;
    e->n_rows   = N;
    e->k        = K;
    e->layout   = layout;
    e->last_use = ++pc.tick;
    s = (float *) e->ptr;
    q = (int8_t *) (e->ptr + q_off);
    return true;
}

static bool lookup_ai_prep_entry(
        ggml_backend_cuda_context & ctx, const ggml_tensor * key, int64_t N, int K, int xsh,
        const int8_t * & q, const float * & s) {
    if (key == nullptr || !ai_prep_cache_on() || ctx.scratch_borrowed || ctx.curr_stream_no != 0) {
        return false;
    }
    const size_t ns    = (size_t) N * (K >> (7 + xsh));
    const size_t q_off = GGML_PAD(ns * sizeof(float), 256);
    const size_t bytes = q_off + (size_t) N * K;
    const int layout   = xsh; // AI4_PREP_PLAIN == 0
    const bool alias   = (key->op == GGML_OP_RESHAPE || key->op == GGML_OP_VIEW) && key->src[0] != nullptr &&
                         key->src[0]->data == key->data && ggml_is_contiguous(key) && ggml_is_contiguous(key->src[0]);
    auto & pc = ctx.ai_prep_cache;
    for (auto & c : pc.entries) {
        const bool km = (c.src1 == key) || (alias && c.src1 == key->src[0]);
        if (c.epoch == ctx.graph_epoch && km && c.data == key->data && c.n_rows == N && c.k == K &&
                c.layout == layout && c.dev == ctx.device && c.ptr != nullptr && c.cap >= bytes) {
            c.last_use = ++pc.tick;
            ctx.fusion_stats.ai_prep_hits++;
            s = (const float *) c.ptr;
            q = (const int8_t *) (c.ptr + q_off);
            return true;
        }
    }
    return false;
}

// Standalone plain H256/H128 quantize fallback when input x was not pre-quantized in ai_prep_cache.
static __global__ void k_q4_moeglu_quant_x256(
        const float * __restrict__ X, int8_t * __restrict__ q, float * __restrict__ s, int K, int N) {
    const int tok = (int) blockIdx.y;
    const int hb  = (int) blockIdx.x * 4 + (int) (threadIdx.x >> 5);
    if (tok >= N || hb >= (K >> 8)) {
        return;
    }
    const int lane = threadIdx.x & 31;
    const float * row = X + (int64_t) tok * K + hb * RQ4_HB;
    const float4 a0 = ((const float4 *) row)[lane * 2 + 0];
    const float4 a1 = ((const float4 *) row)[lane * 2 + 1];
    float v[8] = { a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w };
    rq4::quantize_act_regs<false, false, false>(v, hb, q, s, K, tok);
}

static __global__ void k_q4_moeglu_quant_x128(
        const float * __restrict__ X, int8_t * __restrict__ q, float * __restrict__ s, int K, int N) {
    const int tok = (int) blockIdx.y;
    const int cb  = (int) blockIdx.x * 8 + (int) (threadIdx.x >> 4);
    const bool live = (tok < N) && (cb < (K >> 7));
    const int l = threadIdx.x & 15;
    float v[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
    if (live) {
        const float * row = X + (int64_t) tok * K + cb * 128;
        const float4 a0 = ((const float4 *) row)[l * 2 + 0];
        const float4 a1 = ((const float4 *) row)[l * 2 + 1];
        v[0] = a0.x; v[1] = a0.y; v[2] = a0.z; v[3] = a0.w;
        v[4] = a1.x; v[5] = a1.y; v[6] = a1.z; v[7] = a1.w;
    }
    ai4k::quantize_act128_regs<false, false, false>(v, live, l, cb, q, s, K, tok);
}

} // namespace ai4_q4_moeglu

int ggml_cuda_try_fuse_q4_ai4_moeglu(
        ggml_backend_cuda_context * ctx,
        const ggml_cgraph * cgraph,
        int i,
        q4_ai4_moeglu_is_local_fn is_local) {
    if (!ggml_cuda_q4_ai4_moeglu_enabled() || cgraph == nullptr || i < 0 || i + 2 >= cgraph->n_nodes) {
        return 0;
    }
    ggml_tensor * n0  = cgraph->nodes[i];
    ggml_tensor * n1  = cgraph->nodes[i + 1];
    ggml_tensor * glu = cgraph->nodes[i + 2];
    if (n0->op != GGML_OP_MUL_MAT_ID || n1->op != GGML_OP_MUL_MAT_ID || glu->op != GGML_OP_GLU) {
        return 0;
    }
    if (ggml_get_glu_op(glu) != GGML_GLU_OP_SWIGLU || glu->src[0] == nullptr || glu->src[1] == nullptr) {
        return 0;
    }
    if (ggml_get_op_params_i32(glu, 1) != 0) {
        return 0;
    }
    ggml_tensor * gate_n = glu->src[0];
    ggml_tensor * up_n   = glu->src[1];
    if (!((gate_n == n0 && up_n == n1) || (gate_n == n1 && up_n == n0))) {
        return 0;
    }
    const ggml_tensor * w_gate = gate_n->src[0];
    const ggml_tensor * w_up   = up_n->src[0];
    const ggml_tensor * x      = gate_n->src[1];
    const ggml_tensor * ids    = gate_n->src[2];
    if (!w_gate || !w_up || !x || !ids || up_n->src[1] != x || up_n->src[2] != ids) {
        return 0;
    }
    if (!ai4_q4_moeglu::moeglu_type_ok(w_gate->type) || w_up->type != w_gate->type) {
        return 0;
    }
    if (w_gate->type == GGML_TYPE_AIT5_U && ggml_cuda_ait5a16_id_enabled()) {
        return 0;
    }
    if (!ggml_are_same_shape(w_gate, w_up) || !ggml_are_same_stride(w_gate, w_up) ||
            !ggml_is_contiguous(w_gate) || !ggml_is_contiguous(w_up) ||
            w_gate->ne[3] != 1 || x->ne[3] != 1 || ids->ne[2] != 1 || ids->ne[3] != 1) {
        return 0;
    }
    const int64_t K        = w_gate->ne[0];
    const int64_t M        = w_gate->ne[1];
    const int64_t n_expert = w_gate->ne[2];
    const int64_t n_used   = ids->ne[0];
    const int64_t n_tok    = ids->ne[1];
    const int64_t ne11     = x->ne[1];
    const int64_t max_tok    = ai4_q4_moeglu::q4_mu_wide_enabled() ? 32 : 8;
    const int64_t max_routes = ai4_q4_moeglu::q4_mu_wide_enabled() ? ai4_q4_moeglu::MAX_ROUTES_WIDE : ai4_q4_moeglu::MAX_ROUTES;
    if (K <= 0 || (K & 127) != 0 || (ggml_ai4v2_rate(w_gate->type) != 0 && (K % 512) != 0) ||
            M <= 0 || (M & 15) != 0 || n_expert <= 0 ||
            n_tok < 1 || n_tok > max_tok || n_used < 1 || n_used > 32 ||
            n_used * n_tok > max_routes ||
            x->type != GGML_TYPE_F32 || !ggml_is_contiguous(x) || x->ne[0] != K || x->ne[2] != n_tok ||
            (ne11 != 1 && ne11 != n_used) || ids->type != GGML_TYPE_I32 ||
            glu->type != GGML_TYPE_F32 || !ggml_is_contiguous(glu) ||
            glu->ne[0] != M || glu->ne[1] != n_used || glu->ne[2] != n_tok || glu->ne[3] != 1) {
        return 0;
    }
    // Refuse if either intermediate gate_n or up_n is marked as a graph output or has any reader outside glu
    // (use_counts checks the full graph even when cgraph is a shortened fork/join slice).
    if ((n0->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 || (n1->flags & GGML_TENSOR_FLAG_OUTPUT) != 0) {
        return 0;
    }
    if (ggml_node_get_use_count(cgraph, i) != 1 || ggml_node_get_use_count(cgraph, i + 1) != 1) {
        return 0;
    }
    for (int j = i + 3; j < cgraph->n_nodes; ++j) {
        const ggml_tensor * nd = cgraph->nodes[j];
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            if (nd->src[s] == gate_n || nd->src[s] == up_n) {
                return 0;
            }
        }
    }
    // Structural match only (graph_optimize alloc-dep registration).
    if (ctx == nullptr) {
        return 2;
    }

    const int cc = ggml_cuda_info().devices[ctx->device].cc;
    if (!GGML_CUDA_CC_IS_NVIDIA(cc) || cc < GGML_CUDA_CC_AMPERE ||
            ctx->curr_stream_no != 0 || ctx->scratch_borrowed ||
            !ctx->stream_context().concurrent_events.empty() ||
            ggml_cuda_wstable_has(GGML_CUDA_WSTABLE_DENSE_AI)) {
        return 0;
    }
    if (is_local == nullptr || !is_local(*ctx, w_gate) || !is_local(*ctx, w_up) ||
            !is_local(*ctx, x) || !is_local(*ctx, ids) || !is_local(*ctx, glu)) {
        return 0;
    }
    if (!w_gate->data || !w_up->data || !x->data || !ids->data || !glu->data ||
            ((uintptr_t) x->data & 15) != 0 || ((uintptr_t) glu->data & 15) != 0) {
        return 0;
    }
    if (ai4_q4_moeglu::ranges_overlap(glu, w_gate) || ai4_q4_moeglu::ranges_overlap(glu, w_up) ||
            ai4_q4_moeglu::ranges_overlap(glu, x) || ai4_q4_moeglu::ranges_overlap(glu, ids)) {
        return 0;
    }

    const int xsh_in = (K % 256 == 0) ? 1 : 0;
    const int64_t n_xrows = ne11 * n_tok;
    const int8_t * xq = nullptr;
    const float  * xs = nullptr;
    ggml_cuda_pool_alloc<int8_t> qa(ctx->pool());
    ggml_cuda_pool_alloc<float>  sa(ctx->pool());
    if (!ai4_q4_moeglu::lookup_ai_prep_entry(*ctx, x, n_xrows, (int) K, xsh_in, xq, xs)) {
        int8_t * qp = nullptr;
        float  * sp = nullptr;
        if (ai4_q4_moeglu::ai_prep_cache_on() && ai4_q4_moeglu::reserve_ai_prep_entry(*ctx, x, n_xrows, (int) K, xsh_in, qp, sp)) {
            xq = qp;
            xs = sp;
        } else {
            const size_t ns = (size_t) n_xrows * (K >> (7 + xsh_in));
            qa.alloc((size_t) n_xrows * K);
            sa.alloc(ns);
            qp = qa.get();
            sp = sa.get();
            xq = qp;
            xs = sp;
        }
        if (xsh_in) {
            const dim3 qg((unsigned) (((K / RQ4_HB) + 3) / 4), (unsigned) n_xrows);
            ai4_q4_moeglu::k_q4_moeglu_quant_x256<<<qg, 128, 0, ctx->stream()>>>(
                (const float *) x->data, qp, sp, (int) K, (int) n_xrows);
        } else {
            const dim3 qg((unsigned) (((K / 128) + 7) / 8), (unsigned) n_xrows);
            ai4_q4_moeglu::k_q4_moeglu_quant_x128<<<qg, 128, 0, ctx->stream()>>>(
                (const float *) x->data, qp, sp, (int) K, (int) n_xrows);
        }
        CUDA_CHECK(cudaGetLastError());
        ctx->fusion_stats.ai_prep_runs++;
    }

    // Optional fused H256 int8 epilogue for downstream down_exps MUL_MAT_ID (M % 256 == 0, n_routes <= 32).
    const int64_t n_routes = n_used * n_tok;
    int8_t * ai_q = nullptr;
    float  * ai_s = nullptr;
    int cnt_off   = 0;
    bool fuse_out = false;
    if (ggml_cuda_ai_fuse_act_enabled() && ai4_q4_moeglu::ai_prep_cache_on() &&
            M % RQ4_HB == 0 && (M / RQ4_HB) <= ai4_q4_moeglu::MAX_HB && n_routes <= 32) {
        const int end = std::min(cgraph->n_nodes, i + 3 + 16);
        bool has_ai_down = false;
        for (int j = i + 3; j < end; ++j) {
            const ggml_tensor * nd = cgraph->nodes[j];
            if (nd->op == GGML_OP_MUL_MAT_ID && nd->src[1] == glu && nd->src[0] != nullptr) {
                const ggml_tensor * wd = nd->src[0];
                if (wd->type == GGML_TYPE_AIT5_U && ggml_cuda_ait5a16_id_enabled()) {
                    continue;
                }
                if (is_local(*ctx, wd) && ggml_cuda_ai_prep_variant_for(*ctx, nd) == 0) {
                    has_ai_down = true;
                    break;
                }
            }
            if (nd->op != GGML_OP_NONE && nd->op != GGML_OP_RESHAPE && nd->op != GGML_OP_VIEW &&
                    nd->data != nullptr && ai4_q4_moeglu::ranges_overlap(nd, glu)) {
                break;
            }
        }
        if (has_ai_down) {
            const int slot = ai4_q4_moeglu::moeglu_cnt_slot(*ctx);
            if (slot >= 0 && ai4_q4_moeglu::reserve_ai_prep_entry(*ctx, glu, n_routes, (int) M, 1, ai_q, ai_s, xs)) {
                cnt_off  = slot * ai4_q4_moeglu::CNT_STRIDE;
                fuse_out = true;
                ctx->fusion_stats.ai_prep_runs++;
            }
        }
    }

    auto dispatch = [&](auto lay_tag) {
        constexpr int LAY = decltype(lay_tag)::value;
        if (xsh_in) {
            if (fuse_out) {
                ai4_q4_moeglu::launch_moeglu<LAY, 1, true>(
                    (const uint8_t *) w_gate->data, (const uint8_t *) w_up->data,
                    xq, xs, (float *) glu->data, ai_q, ai_s, cnt_off,
                    (int) M, (int) K, w_gate->nb[2],
                    (const char *) ids->data, ids->nb[0], ids->nb[1],
                    (int) n_used, (int) n_tok, (int) n_expert, (int) ne11, ctx->stream());
            } else {
                ai4_q4_moeglu::launch_moeglu<LAY, 1, false>(
                    (const uint8_t *) w_gate->data, (const uint8_t *) w_up->data,
                    xq, xs, (float *) glu->data, nullptr, nullptr, 0,
                    (int) M, (int) K, w_gate->nb[2],
                    (const char *) ids->data, ids->nb[0], ids->nb[1],
                    (int) n_used, (int) n_tok, (int) n_expert, (int) ne11, ctx->stream());
            }
        } else if constexpr (!ai4k::lay_v2<LAY>()) {
            if (fuse_out) {
                ai4_q4_moeglu::launch_moeglu<LAY, 0, true>(
                    (const uint8_t *) w_gate->data, (const uint8_t *) w_up->data,
                    xq, xs, (float *) glu->data, ai_q, ai_s, cnt_off,
                    (int) M, (int) K, w_gate->nb[2],
                    (const char *) ids->data, ids->nb[0], ids->nb[1],
                    (int) n_used, (int) n_tok, (int) n_expert, (int) ne11, ctx->stream());
            } else {
                ai4_q4_moeglu::launch_moeglu<LAY, 0, false>(
                    (const uint8_t *) w_gate->data, (const uint8_t *) w_up->data,
                    xq, xs, (float *) glu->data, nullptr, nullptr, 0,
                    (int) M, (int) K, w_gate->nb[2],
                    (const char *) ids->data, ids->nb[0], ids->nb[1],
                    (int) n_used, (int) n_tok, (int) n_expert, (int) ne11, ctx->stream());
            }
        }
    };

    if (w_gate->type == GGML_TYPE_AIT5_U) {
        dispatch(std::integral_constant<int, ai4k::LAY_AIT5_U>{});
    } else if (w_gate->type == GGML_TYPE_AIT4_U) {
        dispatch(std::integral_constant<int, ai4k::LAY_AIT4_U>{});
    } else if (w_gate->type == GGML_TYPE_AIT3_U) {
        dispatch(std::integral_constant<int, ai4k::LAY_AIT3_U>{});
    } else if (w_gate->type == GGML_TYPE_AIT2_U) {
        dispatch(std::integral_constant<int, ai4k::LAY_AIT2_U>{});
    } else if (w_gate->type == GGML_TYPE_AIT4_U2_512) {
        dispatch(std::integral_constant<int, ai4k::LAY_AIT4_U2_512>{});
    } else if (w_gate->type == GGML_TYPE_AIT3_U2_512) {
        dispatch(std::integral_constant<int, ai4k::LAY_AIT3_U2_512>{});
    } else {
        dispatch(std::integral_constant<int, ai4k::LAY_AIT2_U2_512>{});
    }

    static std::atomic<bool> logged{false};
    if (!logged.load(std::memory_order_relaxed) && !logged.exchange(true, std::memory_order_relaxed)) {
        GGML_LOG_INFO("[Q4_AI4_MOE_GLU] engaged (type=%s, K=%lld, M=%lld, n_used=%lld, T=%lld, fuse_out=%d)\n",
                ggml_type_name(w_gate->type), (long long) K, (long long) M,
                (long long) n_used, (long long) n_tok, fuse_out ? 1 : 0);
    }
    return 2;
}

#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
