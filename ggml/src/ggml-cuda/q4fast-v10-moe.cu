// [Q4_V10_FAST] Standalone Ampere SM 8.0+ fast MoE kernels for v1.0 formats (AIF35_V3, AIF25_V3, AIT*_U2_512)
// and B2 hot/cold 2-bucket graph fusions. Zero edits to common.cuh; minimal hooks in dispatch files.
#include "q4fast-v10-moe.cuh"
#include "q4fast-v10-moe-match.h"
#include "ggml-aif35v3.h"
#include "ggml-aif25v3.h"
#include "ggml-backend-impl.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>

namespace {

static bool q4_v10_master_enabled() {
    static const bool on = []() -> bool {
        const char * e = std::getenv("GGML_CUDA_Q4_V10_FAST");
        return e != nullptr && e[0] != '\0' && std::atoi(e) != 0;
    }();
    return on;
}

static bool q4_v10_sub_enabled(const char * name) {
    const char * e = std::getenv(name);
    if (e != nullptr && e[0] != '\0') {
        return std::atoi(e) != 0;
    }
    return q4_v10_master_enabled();
}

} // namespace

bool ggml_cuda_q4_v10_u2_dgroup_enabled() {
    static const bool on = q4_v10_sub_enabled("GGML_CUDA_Q4_V10_U2_DGROUP");
    return on;
}

bool ggml_cuda_q4_v10_aif35_dgroup_enabled() {
    static const bool on = q4_v10_sub_enabled("GGML_CUDA_Q4_V10_AIF35_DGROUP");
    return on;
}

bool ggml_cuda_q4_v10_aif_moeglu_enabled() {
    static const bool on = q4_v10_sub_enabled("GGML_CUDA_Q4_V10_AIF_MOEGLU");
    return on;
}

bool ggml_cuda_q4_v10_b2_fuse_enabled() {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    return false;   // [ASTRA 7] the HIP/MUSA add-reduce stub aborts; never enable the B2 ADD fusion there
#else
    static const bool on = q4_v10_sub_enabled("GGML_CUDA_Q4_V10_B2_FUSE");
    return on;
#endif
}

bool ggml_cuda_match_q4_v10_b2_remap(
        const ggml_cgraph     * cgraph,
        int                     i,
        q4_v10_b2_remap_match & match) {
    q4_v10_b2_remap_info info{};
    if (!q4_v10_match_b2_remap_graph(cgraph, i, info)) {
        return false;
    }
    match.ids_in     = info.ids_in;
    match.map_f32    = info.map_f32;
    match.dst        = info.dst;
    match.n_expert   = info.n_expert;
    match.node_count = info.node_count;
    return true;
}

#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)

bool ggml_cuda_q4_v10_u2_512_dgroup_try(
        ggml_backend_cuda_context &, const ggml_tensor *, const ggml_tensor *,
        const int8_t *, const float *, float *,
        int, int, int, int, int, int, bool) {
    return false;
}

bool ggml_cuda_q4_v10_aif_dgroup_try(
        ggml_backend_cuda_context &, const ggml_tensor *,
        const int8_t *, const float2 *, const ggml_tensor *, ggml_tensor *,
        int, int, int, int, int, int) {
    return false;
}

int ggml_cuda_try_fuse_q4_v10_aif_moeglu(
        ggml_backend_cuda_context *, const ggml_cgraph *, int, q4_v10_is_local_fn) {
    return 0;
}

int ggml_cuda_try_fuse_q4_v10_b2_remap(
        ggml_backend_cuda_context *, const ggml_cgraph *, int, q4_v10_is_local_fn) {
    return 0;
}

void ggml_cuda_op_q4_v10_b2_add_reduce(
        ggml_backend_cuda_context &, const ggml_tensor *, const ggml_tensor *,
        const ggml_tensor *, ggml_tensor *, const ggml_tensor *, const ggml_tensor *) {
    GGML_ABORT("ggml_cuda_op_q4_v10_b2_add_reduce requires NVIDIA CUDA");
}

#else // NVIDIA CUDA

namespace q4_v10 {

using rq4::cp_async16;
using rq4::cp_async_commit;
using rq4::cp_async_wait;
using rq4::mma_s8;
using rq4::magic_i2f;

static bool ranges_overlap(const ggml_tensor * a, const ggml_tensor * b) {
    const uintptr_t a0 = (uintptr_t) a->data;
    const uintptr_t b0 = (uintptr_t) b->data;
    return a0 < b0 + ggml_nbytes(b) && b0 < a0 + ggml_nbytes(a);
}

static bool aif_prep_cache_on() {
    static const bool on = []() -> bool {
        const char * k = std::getenv("LLAMA_KAIFUSE");
        const char * p = std::getenv("GGML_CUDA_AI_PREP_CACHE");
        return (!k || !*k || std::atoi(k) != 0) && (!p || !*p || std::atoi(p) != 0);
    }();
    return on;
}

// =================================================================================================
// Shared Ampere PTX & Decoder Helpers (U2_512 + AIF35_V3 + AIF25_V3)
// =================================================================================================
static constexpr uint32_t AIF35_MUL_A = AIF35_V3_IH4_MUL_A;
static constexpr uint32_t AIF35_MUL_B = AIF35_V3_IH4_MUL_B;
static constexpr float    AIF35_NBIAS = -AIF35_V3_IH4_BIAS; // -30.0f
static constexpr int      AIF35_CHB   = AIF35_V3_CHUNK_BYTES; // 896
static constexpr int      AIF35_SCB   = AIF35_V3_SCALE_BYTES; // 32
static constexpr int      AIF35_BLKB  = AIF35_SCB + 2 * AIF35_CHB; // 1824
static constexpr uint32_t AIF35_ROW8  = 8u * AIF35_V3_ROW_CHUNK_BYTES; // 448

static constexpr uint32_t AIF25_MUL   = 0x87D8D12Du;
static constexpr float    AIF25_NBIAS = -22.5f;
static constexpr int      AIF25_CHB   = 640;
static constexpr int      AIF25_SCB   = 32;
static constexpr int      AIF25_BLKB  = AIF25_SCB + 2 * AIF25_CHB; // 1312
static constexpr uint32_t AIF25_ROW8  = 320u;

__constant__ static const uint32_t c_aif_sign_bits[8] = {
    0x9e3779b9u, 0x7f4a7c15u, 0xf39cc060u, 0x5ced2a1bu,
    0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au
};

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800

static __device__ __forceinline__ uint32_t prmt_u32(uint32_t a, uint32_t b, uint32_t sel) {
    uint32_t d;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(sel));
    return d;
}

static __device__ __forceinline__ uint32_t lop3_or_and_bc(uint32_t a, uint32_t b, uint32_t c) {
    uint32_t d;
    asm("lop3.b32 %0, %1, %2, %3, 0xF8;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
    return d;
}

static __device__ __forceinline__ uint32_t lds_u32(uint32_t addr) {
    uint32_t v;
    asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(addr) : "memory");
    return v;
}

static __device__ __forceinline__ void cp_async_ca16(uint32_t sm_addr, const void * src_gmem) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" :: "r"(sm_addr), "l"(src_gmem) : "memory");
}

static __device__ __forceinline__ void mma_m16n8k32_s8(
        int (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1)
        : "memory");
}

static __device__ __forceinline__ float eval_swiglu(const float g, const float u) {
    return u * (g / (1.0f + expf(-g)));
}

// --- U2_512 trellis decoders (exact match to ai4-u2-512-moe.cu / ai4-exp-dgroup.cu) ---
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

// --- AIF35_V3 (IH4-4b) and AIF25_V3 (IH3-4b) quad decoders ---
static __device__ __forceinline__ uint32_t decode_quad_ih4(uint32_t s0, uint32_t s1) {
    const uint32_t a0  = s0 * AIF35_MUL_A;
    const uint32_t b0  = s0 * AIF35_MUL_B;
    const uint32_t a1  = s1 * AIF35_MUL_A;
    const uint32_t b1  = s1 * AIF35_MUL_B;
    const uint32_t ab0 = prmt_u32(a0, b0, 0x7632u);
    const uint32_t ab1 = prmt_u32(a1, b1, 0x7632u);
    const uint32_t n0  = (ab0 & 0x0F0F0F0Fu) + ((ab0 >> 4) & 0x0F0F0F0Fu);
    const uint32_t n1  = (ab1 & 0x0F0F0F0Fu) + ((ab1 >> 4) & 0x0F0F0F0Fu);
    return prmt_u32(n0, n1, 0x6420u) + prmt_u32(n0, n1, 0x7531u);
}

static __device__ __forceinline__ uint32_t decode_window_1q_35(uint32_t f) {
    return decode_quad_ih4(f & 0xFFFFu, (f >> 7) & 0xFFFFu);
}

static __device__ __forceinline__ uint32_t decode_quad_ih3(uint32_t s0, uint32_t s1) {
    const uint32_t p0 = s0 * AIF25_MUL;
    const uint32_t p1 = s1 * AIF25_MUL;
    const uint32_t X  = prmt_u32(p0, p1, 0x6723u);
    const uint32_t B1 = prmt_u32(p0, p1, 0x5511u);
    const uint32_t g0 = B1 & 0x000F000Fu;
    const uint32_t g  = lop3_or_and_bc(g0, B1 >> 4, 0x0F000F00u);
    const uint32_t f0 =  X       & 0x0F0F0F0Fu;
    const uint32_t f1 = (X >> 4) & 0x0F0F0F0Fu;
    return f0 + f1 + g;
}

static __device__ __forceinline__ void decode_window_2q_25(uint32_t f, uint32_t & q01, uint32_t & q23) {
    const uint32_t s0 =  f        & 0xFFFFu;
    const uint32_t s1 = (f >>  5) & 0xFFFFu;
    const uint32_t s2 = (f >> 10) & 0xFFFFu;
    const uint32_t s3 = (f >> 15) & 0xFFFFu;
    q01 = decode_quad_ih3(s0, s1);
    q23 = decode_quad_ih3(s2, s3);
}

// Compute one 128-K chunk of AIF35_V3 or AIF25_V3 IMMA.16832.S8 from SMEM ring slot
template <bool IS_35>
static __device__ __forceinline__ void aif_imma_chunk(
        uint32_t sm_wa, uint32_t sm_we, uint32_t off, uint32_t sh0,
        const uint4 & xb_lo, const uint4 & xb_hi,
        const float2 & ds0, const float2 & ds1,
        float wsc0, float wsc1,
        float (&acc)[4]) {
    int c[4] = { 0, 0, 0, 0 };
    uint32_t fa[4];
    if constexpr (IS_35) {
        const uint32_t a0 = lds_u32(sm_wa + off),       b0 = lds_u32(sm_wa + off + 4u);
        const uint32_t c0 = lds_u32(sm_wa + off + 8u),  d0 = lds_u32(sm_wa + off + 12u);
        const uint32_t e0 = lds_u32(sm_we + off);
        const uint32_t u0_0 = __funnelshift_r(a0, b0, sh0);
        const uint32_t u1_0 = __funnelshift_r(b0, c0, sh0);
        const uint32_t u2_0 = __funnelshift_r(c0, d0, sh0);
        const uint32_t u3_0 = __funnelshift_r(d0, e0, sh0);

        const uint32_t a1 = lds_u32(sm_wa + off + AIF35_ROW8),       b1 = lds_u32(sm_wa + off + AIF35_ROW8 + 4u);
        const uint32_t c1 = lds_u32(sm_wa + off + AIF35_ROW8 + 8u),  d1 = lds_u32(sm_wa + off + AIF35_ROW8 + 12u);
        const uint32_t e1 = lds_u32(sm_we + off + AIF35_ROW8);
        const uint32_t u0_1 = __funnelshift_r(a1, b1, sh0);
        const uint32_t u1_1 = __funnelshift_r(b1, c1, sh0);
        const uint32_t u2_1 = __funnelshift_r(c1, d1, sh0);
        const uint32_t u3_1 = __funnelshift_r(d1, e1, sh0);

        fa[0] = decode_window_1q_35(u0_0);
        fa[2] = decode_window_1q_35(__funnelshift_r(u0_0, u1_0, 14u));
        fa[1] = decode_window_1q_35(u0_1);
        fa[3] = decode_window_1q_35(__funnelshift_r(u0_1, u1_1, 14u));
        mma_m16n8k32_s8(c, fa, xb_lo.x, xb_lo.y);

        fa[0] = decode_window_1q_35(__funnelshift_r(u0_0, u1_0, 28u));
        fa[2] = decode_window_1q_35(__funnelshift_r(u1_0, u2_0, 10u));
        fa[1] = decode_window_1q_35(__funnelshift_r(u0_1, u1_1, 28u));
        fa[3] = decode_window_1q_35(__funnelshift_r(u1_1, u2_1, 10u));
        mma_m16n8k32_s8(c, fa, xb_lo.z, xb_lo.w);

        fa[0] = decode_window_1q_35(__funnelshift_r(u1_0, u2_0, 24u));
        fa[2] = decode_window_1q_35(__funnelshift_r(u2_0, u3_0,  6u));
        fa[1] = decode_window_1q_35(__funnelshift_r(u1_1, u2_1, 24u));
        fa[3] = decode_window_1q_35(__funnelshift_r(u2_1, u3_1,  6u));
        mma_m16n8k32_s8(c, fa, xb_hi.x, xb_hi.y);

        fa[0] = decode_window_1q_35(__funnelshift_r(u2_0, u3_0, 20u));
        fa[2] = decode_window_1q_35(u3_0 >> 2u);
        fa[1] = decode_window_1q_35(__funnelshift_r(u2_1, u3_1, 20u));
        fa[3] = decode_window_1q_35(u3_1 >> 2u);
        mma_m16n8k32_s8(c, fa, xb_hi.z, xb_hi.w);

        acc[0] += wsc0 * __fmaf_rn(ds0.y, AIF35_NBIAS, (float) c[0] * ds0.x);
        acc[1] += wsc0 * __fmaf_rn(ds1.y, AIF35_NBIAS, (float) c[1] * ds1.x);
        acc[2] += wsc1 * __fmaf_rn(ds0.y, AIF35_NBIAS, (float) c[2] * ds0.x);
        acc[3] += wsc1 * __fmaf_rn(ds1.y, AIF35_NBIAS, (float) c[3] * ds1.x);
    } else {
        const uint32_t a0 = lds_u32(sm_wa + off),       b0 = lds_u32(sm_wa + off + 4u);
        const uint32_t c0 = lds_u32(sm_wa + off + 8u),  d0 = lds_u32(sm_we + off);
        const uint32_t u0_0 = __funnelshift_r(a0, b0, sh0);
        const uint32_t u1_0 = __funnelshift_r(b0, c0, sh0);
        const uint32_t u2_0 = __funnelshift_r(c0, d0, sh0);

        const uint32_t a1 = lds_u32(sm_wa + off + AIF25_ROW8),       b1 = lds_u32(sm_wa + off + AIF25_ROW8 + 4u);
        const uint32_t c1 = lds_u32(sm_wa + off + AIF25_ROW8 + 8u),  d1 = lds_u32(sm_we + off + AIF25_ROW8);
        const uint32_t u0_1 = __funnelshift_r(a1, b1, sh0);
        const uint32_t u1_1 = __funnelshift_r(b1, c1, sh0);
        const uint32_t u2_1 = __funnelshift_r(c1, d1, sh0);

        decode_window_2q_25(u0_0, fa[0], fa[2]);
        decode_window_2q_25(u0_1, fa[1], fa[3]);
        mma_m16n8k32_s8(c, fa, xb_lo.x, xb_lo.y);

        decode_window_2q_25(__funnelshift_r(u0_0, u1_0, 20u), fa[0], fa[2]);
        decode_window_2q_25(__funnelshift_r(u0_1, u1_1, 20u), fa[1], fa[3]);
        mma_m16n8k32_s8(c, fa, xb_lo.z, xb_lo.w);

        decode_window_2q_25(__funnelshift_r(u1_0, u2_0, 8u), fa[0], fa[2]);
        decode_window_2q_25(__funnelshift_r(u1_1, u2_1, 8u), fa[1], fa[3]);
        mma_m16n8k32_s8(c, fa, xb_hi.x, xb_hi.y);

        decode_window_2q_25(__funnelshift_r(u1_0, u2_0, 28u), fa[0], fa[2]);
        decode_window_2q_25(__funnelshift_r(u1_1, u2_1, 28u), fa[1], fa[3]);
        mma_m16n8k32_s8(c, fa, xb_hi.z, xb_hi.w);

        acc[0] += wsc0 * __fmaf_rn(ds0.y, AIF25_NBIAS, (float) c[0] * ds0.x);
        acc[1] += wsc0 * __fmaf_rn(ds1.y, AIF25_NBIAS, (float) c[1] * ds1.x);
        acc[2] += wsc1 * __fmaf_rn(ds0.y, AIF25_NBIAS, (float) c[2] * ds0.x);
        acc[3] += wsc1 * __fmaf_rn(ds1.y, AIF25_NBIAS, (float) c[3] * ds1.x);
    }
}

static __device__ __forceinline__ int8_t quant_i8_clamp(float v) {
    int q = __float2int_rn(v);
    q = max(-127, min(127, q));
    return (int8_t) q;
}

static __device__ __forceinline__ int32_t pack4_i8(int8_t a, int8_t b, int8_t c, int8_t d) {
    return (int32_t) (
        ((uint32_t) (uint8_t) a) |
        ((uint32_t) (uint8_t) b << 8) |
        ((uint32_t) (uint8_t) c << 16) |
        ((uint32_t) (uint8_t) d << 24));
}

static __device__ __forceinline__ void warp_fwht_256(float * v, int lane) {
#pragma unroll
    for (int i = 0; i < 8; i += 2) {
        const float a = v[i], b = v[i + 1];
        v[i] = a + b; v[i + 1] = a - b;
    }
#pragma unroll
    for (int i = 0; i < 8; i += 4) {
        const float a0 = v[i],     b0 = v[i + 2];
        const float a1 = v[i + 1], b1 = v[i + 3];
        v[i] = a0 + b0; v[i + 2] = a0 - b0;
        v[i + 1] = a1 + b1; v[i + 3] = a1 - b1;
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float a = v[i], b = v[i + 4];
        v[i] = a + b; v[i + 4] = a - b;
    }
#pragma unroll
    for (int mask = 1; mask < 32; mask <<= 1) {
        const bool hi = (lane & mask) != 0;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float other = __shfl_xor_sync(0xffffffffu, v[i], mask);
            v[i] = other + (hi ? -v[i] : v[i]);
        }
    }
}

#endif // __CUDA_ARCH__ >= 800

// Shared H256 WHT + Q8_1 prep kernel (bit-exact match to aif35v3/aif25v3 prep_q8_1<256>).
static __global__ void __launch_bounds__(32, 16)
k_q4_v10_aif_prep_q8_1_256(
        const float * __restrict__ X_f32,
        int8_t      * __restrict__ X_q8,
        float2      * __restrict__ X_ds,
        int K, int ne11, int ne12, int N_rows,
        int64_t s11, int64_t s12, int64_t s13) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int lane = threadIdx.x & 31;
    const int blk  = (int) blockIdx.x;
    const int nblk = K >> 8;
    if (blk >= nblk) return;
    const int nch = K >> 7;
    for (int row = (int) blockIdx.y; row < N_rows; row += (int) gridDim.y) {
        const int i11 = row % ne11;
        const int rem = row / ne11;
        const int i12 = rem % ne12;
        const int i13 = rem / ne12;
        const float * xp = X_f32 + (int64_t) i11 * s11 + (int64_t) i12 * s12 + (int64_t) i13 * s13 + (int64_t) blk * 256;
        const bool aligned16 = ((((uintptr_t) xp) & 15u) == 0u);
        const uint32_t sw = c_aif_sign_bits[lane >> 2] >> ((lane & 3) * 8);
        const float4 f4a = aligned16
            ? __ldg((const float4 *) (xp + 8 * lane + 0))
            : make_float4(__ldg(xp + 8 * lane + 0), __ldg(xp + 8 * lane + 1),
                          __ldg(xp + 8 * lane + 2), __ldg(xp + 8 * lane + 3));
        const float4 f4b = aligned16
            ? __ldg((const float4 *) (xp + 8 * lane + 4))
            : make_float4(__ldg(xp + 8 * lane + 4), __ldg(xp + 8 * lane + 5),
                          __ldg(xp + 8 * lane + 6), __ldg(xp + 8 * lane + 7));
        float v[8];
        v[0] = (sw &   1u) ? -f4a.x : f4a.x;
        v[1] = (sw &   2u) ? -f4a.y : f4a.y;
        v[2] = (sw &   4u) ? -f4a.z : f4a.z;
        v[3] = (sw &   8u) ? -f4a.w : f4a.w;
        v[4] = (sw &  16u) ? -f4b.x : f4b.x;
        v[5] = (sw &  32u) ? -f4b.y : f4b.y;
        v[6] = (sw &  64u) ? -f4b.z : f4b.z;
        v[7] = (sw & 128u) ? -f4b.w : f4b.w;
        warp_fwht_256(v, lane);
        constexpr float norm = 0.0625f;
#pragma unroll
        for (int i = 0; i < 8; ++i) v[i] *= norm;

        float amax = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) amax = fmaxf(amax, fabsf(v[i]));
#pragma unroll
        for (int o = 8; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o, 16));
        const float dx = amax * (1.0f / 127.0f);
        const float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        int8_t q[8];
        int32_t sum_q = 0;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            q[i] = quant_i8_clamp(v[i] * id);
            sum_q += (int32_t) q[i];
        }
        const int ch = blk * 2 + (lane >> 4);
        const int kh = (lane & 15) >> 1;
        const int t0 = (lane & 1) << 1;
        int32_t * dst_ch = (int32_t *) (X_q8 + (int64_t) row * K + (int64_t) ch * 128);
        dst_ch[(t0 << 3) | kh]       = pack4_i8(q[0], q[1], q[2], q[3]);
        dst_ch[((t0 | 1) << 3) | kh] = pack4_i8(q[4], q[5], q[6], q[7]);
#pragma unroll
        for (int o = 8; o > 0; o >>= 1) sum_q += __shfl_xor_sync(0xffffffffu, sum_q, o, 16);
        if ((lane & 15) == 0) {
            X_ds[(int64_t) row * nch + ch] = make_float2(dx, (float) sum_q * dx);
        }
    }
#else
    GGML_UNUSED(X_f32); GGML_UNUSED(X_q8); GGML_UNUSED(X_ds);
    GGML_UNUSED(K); GGML_UNUSED(ne11); GGML_UNUSED(ne12); GGML_UNUSED(N_rows);
    GGML_UNUSED(s11); GGML_UNUSED(s12); GGML_UNUSED(s13);
#endif
}

static void prep_aif_q8_1_cached_256(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src1,
        int K, int ne11, int ne12, int N_rows,
        int64_t s11, int64_t s12, int64_t s13,
        ggml_cuda_pool_alloc<int8_t> & qa,
        ggml_cuda_pool_alloc<float2> & dsa,
        int8_t * & q_out,
        float2 * & ds_out) {
    const int nch      = K >> 7;
    const size_t ds_b  = GGML_PAD((size_t) N_rows * (size_t) nch * sizeof(float2), 256);
    const size_t bytes = ds_b + (size_t) N_rows * (size_t) K;
    const int layout   = 1 | (5 << 1); // exact shared layout 11 with aif35v3.cu / aif25v3.cu
    const bool cacheable = aif_prep_cache_on() &&
                           src1 != nullptr && ggml_is_contiguous(src1) &&
                           !ctx.scratch_borrowed && ctx.curr_stream_no == 0 &&
                           N_rows > 0 && N_rows <= 32 && bytes <= (1u << 20);
    if (cacheable) {
        const bool alias = (src1->op == GGML_OP_RESHAPE || src1->op == GGML_OP_VIEW) &&
                           src1->src[0] != nullptr && src1->src[0]->data == src1->data &&
                           ggml_is_contiguous(src1->src[0]);
        auto & pc = ctx.ai_prep_cache;
        ggml_backend_cuda_context::ai_prep_entry * e = nullptr;
        for (auto & c : pc.entries) {
            const bool key_match = (c.src1 == src1) || (alias && c.src1 == src1->src[0]);
            if (c.epoch == ctx.graph_epoch && key_match && c.data == src1->data &&
                    c.n_rows == N_rows && c.k == K && c.layout == layout &&
                    c.dev == ctx.device && c.ptr != nullptr && c.cap >= bytes) {
                e = &c;
                break;
            }
        }
        if (e != nullptr) {
            e->last_use = ++pc.tick;
            ctx.fusion_stats.ai_prep_hits++;
            ds_out = reinterpret_cast<float2 *>(e->ptr);
            q_out  = reinterpret_cast<int8_t *>(e->ptr + ds_b);
            return;
        }
        e = &pc.entries[0];
        for (auto & c : pc.entries) {
            if (c.epoch != ctx.graph_epoch) {
                e = &c;
                break;
            }
            if (c.last_use < e->last_use) {
                e = &c;
            }
        }
        if (e->ptr == nullptr || e->dev != ctx.device || e->cap < bytes) {
            if (e->ptr != nullptr) {
                pc.retired.push_back({ e->ptr, e->cap, e->dev });
            }
            const size_t alloc_sz = std::max<size_t>(256u << 10, bytes);
            CUDA_CHECK(ggml_cuda_device_malloc((void **) &e->ptr, alloc_sz, ctx.device));
            e->cap = alloc_sz;
            e->dev = ctx.device;
        }
        e->src1     = src1;
        e->data     = src1->data;
        e->epoch    = ctx.graph_epoch;
        e->n_rows   = N_rows;
        e->k        = K;
        e->layout   = layout;
        e->last_use = ++pc.tick;
        ds_out = reinterpret_cast<float2 *>(e->ptr);
        q_out  = reinterpret_cast<int8_t *>(e->ptr + ds_b);
        const dim3 grid((unsigned) (K >> 8), (unsigned) std::min(N_rows, 65535));
        k_q4_v10_aif_prep_q8_1_256<<<grid, 32, 0, ctx.stream()>>>(
            (const float *) src1->data, q_out, ds_out, K, ne11, ne12, N_rows, s11, s12, s13);
        ctx.fusion_stats.ai_prep_runs++;
        return;
    }

    qa.alloc((size_t) N_rows * (size_t) K);
    dsa.alloc((size_t) N_rows * (size_t) nch);
    q_out  = qa.get();
    ds_out = dsa.get();
    const dim3 grid((unsigned) (K >> 8), (unsigned) std::min(N_rows, 65535));
    k_q4_v10_aif_prep_q8_1_256<<<grid, 32, 0, ctx.stream()>>>(
        (const float *) src1->data, q_out, ds_out, K, ne11, ne12, N_rows, s11, s12, s13);
}

// =================================================================================================
// KERNEL 1: [Q4_V10_U2_DGROUP] No-Split-K Direct-Grouped K=512 MoE Kernel for AIT{2,3,4}_U2_512
// Each warp owns a full 16-row slab across all 4 chunks of the 512-K block (zero __syncthreads,
// 1 weight-scale load per slab, 2 chunks in flight via cp.async, 0-ULP bit-exact to k_ai4_u2_512_decode_id).
// =================================================================================================
template <int LAY, int WARPS, int MINB, int FAST_MODE, int MAX_WORDS>
static __global__ void __launch_bounds__(WARPS * 32, MINB)
k_q4_v10_u2_512_dgroup_nosplit_s8(
        const uint8_t * __restrict__ W,
        const int8_t  * __restrict__ Xq,
        const float   * __restrict__ Xs,
        float         * __restrict__ Y,
        int64_t ldy, int64_t nb02,
        const int32_t * __restrict__ ids,
        int ids_s1, int n_used, int n_expert, bool direct_zero) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    static_assert(LAY == ai4k::LAY_AIT2_U2_512 || LAY == ai4k::LAY_AIT3_U2_512 || LAY == ai4k::LAY_AIT4_U2_512,
                  "U2_512 layout");
    static_assert(WARPS == 4, "WARPS=4");
    static_assert(FAST_MODE == 1 || FAST_MODE == 2, "fast route mode");

    const int lane      = threadIdx.x & 31;
    const int warp      = threadIdx.x >> 5;
    const int slab      = (int) blockIdx.x * WARPS + warp;
    const int own       = (int) blockIdx.y;
    const int routes    = (int) gridDim.y;
    const int used_sh   = __ffs(n_used) - 1;
    const int used_mask = n_used - 1;
    auto read_id = [&](int r) -> int {
        return ids[(int64_t) (r >> used_sh) * ids_s1 + (r & used_mask)];
    };

    const int e = read_id(own);
    if (e < 0 || e >= n_expert) {
        if (direct_zero && lane < 16) {
            Y[(int64_t) own * ldy + slab * 16 + lane] = 0.0f;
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

    constexpr int CHB  = ai4k::ch_bytes<LAY>();
    constexpr int V2B  = ai4k::v2_block_bytes<LAY>();
    constexpr int CHP  = CHB / 16;
    constexpr int KR   = ai4k::lay_rate<LAY>();
    constexpr int TW   = 4 * KR;
    constexpr uint32_t MULT = ai4k::lay_mul<LAY>();
    constexpr int KT   = 512;

    extern __shared__ __align__(16) uint8_t smem[];
    uint8_t * ring = smem + warp * 2 * CHB;
    int * wcols    = (int *) ring;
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
    const int8_t * xr_pf = Xq + (int64_t) xrow_g * KT + tl * 32;

    const int c_out   = 2 * t;
    const int col0_i  = (c_out < N)     ? wcols[c_out]     : 0;
    const int col1_i  = (c_out + 1 < N) ? wcols[c_out + 1] : 0;
    const int xr0     = (c_out < N)     ? route_to_xrow(col0_i) : 0;
    const int xr1     = (c_out + 1 < N) ? route_to_xrow(col1_i) : 0;
    const float dx0_lo = (c_out < N)     ? __ldg(&Xs[(int64_t) xr0 * 2 + 0]) : 0.0f;
    const float dx1_lo = (c_out + 1 < N) ? __ldg(&Xs[(int64_t) xr1 * 2 + 0]) : 0.0f;
    const float dx0_hi = (c_out < N)     ? __ldg(&Xs[(int64_t) xr0 * 2 + 1]) : 0.0f;
    const float dx1_hi = (c_out + 1 < N) ? __ldg(&Xs[(int64_t) xr1 * 2 + 1]) : 0.0f;
    const uint32_t ep  = (uint32_t) col0_i | ((uint32_t) col1_i << 8) | ((uint32_t) N << 16);
    __syncwarp();

    const uint8_t * bptr = W + (int64_t) e * nb02 + (int64_t) slab * V2B;
    const half * sdw     = (const half *) bptr;
    const float d0       = __half2float(__ldg(&sdw[g]));
    const float d1       = __half2float(__ldg(&sdw[g + 8]));

    const int gp = (g + 15) & 15;
    int w_a0 = 0, w_a1 = 0, w_b0 = 0, w_b1 = 0, w_sh = 0;
    if constexpr (KR == 3) {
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
    (void) gp; (void) w_a0; (void) w_a1; (void) w_b0; (void) w_b1; (void) w_sh;

    const uint8_t * tiles_base = bptr + ai4k::U_SC;
    auto load_chunk = [&](int kc, int slot) {
        uint8_t * st = ring + slot * CHB;
        const uint8_t * tiles = tiles_base + (int64_t) kc * CHB;
#pragma unroll
        for (int r = 0; r < (CHP + 31) / 32; ++r) {
            if (CHP % 32 == 0 || lane + 32 * r < CHP) {
                cp_async16(st + r * 512 + lane * 16, tiles + r * 512 + lane * 16, true);
            }
        }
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

    // Keep 2 K-chunks in flight from cycle 1
    load_chunk(0, 0);
    cp_async_commit();
    load_chunk(1, 1);
    cp_async_commit();

    uint4 nx0, nx1;
    ldx(xr_pf, nx0, nx1);
    xr_pf += 128;

    float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };

    auto compute_slot = [&](int i, int slot) {
        const uint8_t * st = ring + slot * CHB;
        const uint32_t * tw_base = (const uint32_t *) st + t * TW;

        const uint4 x0 = nx0;
        const uint4 x1 = nx1;
        if (i + 1 < 4) {
            ldx(xr_pf, nx0, nx1);
            xr_pf += 128;
        }

        const float dx0 = (i < 2) ? dx0_lo : dx0_hi;
        const float dx1 = (i < 2) ? dx1_lo : dx1_hi;

        int p[4] = { 0, 0, 0, 0 };
        int q[4] = { 0, 0, 0, 0 };
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t * tile = tw_base + (4 * j) * TW;
            uint32_t a[4];
            if constexpr (KR == 4) {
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

        const float s00 = __fmul_rn(d0, dx0);
        const float s01 = __fmul_rn(d0, dx1);
        const float s10 = __fmul_rn(d1, dx0);
        const float s11 = __fmul_rn(d1, dx1);
        acc[0] = __fadd_rn(acc[0], __fmul_rn(magic_i2f(p[0] + q[0]), s00));
        acc[1] = __fadd_rn(acc[1], __fmul_rn(magic_i2f(p[1] + q[1]), s01));
        acc[2] = __fadd_rn(acc[2], __fmul_rn(magic_i2f(p[2] + q[2]), s10));
        acc[3] = __fadd_rn(acc[3], __fmul_rn(magic_i2f(p[3] + q[3]), s11));
    };

    // Unrolled 4-chunk pipeline (kc = 0, 1, 2, 3)
    cp_async_wait<1>();
    __syncwarp();
    compute_slot(0, 0);
    __syncwarp();
    load_chunk(2, 0);
    cp_async_commit();

    cp_async_wait<1>();
    __syncwarp();
    compute_slot(1, 1);
    __syncwarp();
    load_chunk(3, 1);
    cp_async_commit();

    cp_async_wait<1>();
    __syncwarp();
    compute_slot(2, 0);

    cp_async_wait<0>();
    __syncwarp();
    compute_slot(3, 1);

    const int N_ep = (int) ((ep >> 16) & 0xFFu);
    if (c_out < N_ep) {
        const int col0 = (int) (ep & 0xFFu);
        const int r    = slab * 16 + g;
        Y[(int64_t) col0 * ldy + r]     = acc[0];
        Y[(int64_t) col0 * ldy + r + 8] = acc[2];
        if (c_out + 1 < N_ep) {
            const int col1 = (int) ((ep >> 8) & 0xFFu);
            Y[(int64_t) col1 * ldy + r]     = acc[1];
            Y[(int64_t) col1 * ldy + r + 8] = acc[3];
        }
    }
#else
    GGML_UNUSED(W); GGML_UNUSED(Xq); GGML_UNUSED(Xs); GGML_UNUSED(Y);
    GGML_UNUSED(ldy); GGML_UNUSED(nb02); GGML_UNUSED(ids); GGML_UNUSED(ids_s1);
    GGML_UNUSED(n_used); GGML_UNUSED(n_expert); GGML_UNUSED(direct_zero);
#endif
}

template <int LAY, int FAST_MODE>
static void launch_u2_512_nosplit(
        const uint8_t * W, const int8_t * xq, const float * xs, float * Y,
        int M, int64_t nb02, const int32_t * ids, int ids_s1,
        int n_used, int n_tok, int n_expert, bool direct_zero, cudaStream_t stream) {
    constexpr int WARPS = 4;
    constexpr int smem  = WARPS * 2 * ai4k::ch_bytes<LAY>();
    const int routes    = n_used * n_tok;
    const dim3 grid((unsigned) (M / (16 * WARPS)), (unsigned) routes);
    if (routes <= 64) {
        k_q4_v10_u2_512_dgroup_nosplit_s8<LAY, WARPS, 8, FAST_MODE, 2><<<grid, WARPS * 32, smem, stream>>>(
            W, xq, xs, Y, M, nb02, ids, ids_s1, n_used, n_expert, direct_zero);
    } else if (routes <= 128) {
        k_q4_v10_u2_512_dgroup_nosplit_s8<LAY, WARPS, 8, FAST_MODE, 4><<<grid, WARPS * 32, smem, stream>>>(
            W, xq, xs, Y, M, nb02, ids, ids_s1, n_used, n_expert, direct_zero);
    } else {
        k_q4_v10_u2_512_dgroup_nosplit_s8<LAY, WARPS, 8, FAST_MODE, 8><<<grid, WARPS * 32, smem, stream>>>(
            W, xq, xs, Y, M, nb02, ids, ids_s1, n_used, n_expert, direct_zero);
    }
}

// =================================================================================================
// KERNEL 2A: [Q4_V10_AIF35_DGROUP] No-Split-K Direct-Grouped K=512 MoE Kernel for AIF35_V3 / AIF25_V3
// 4 warps/CTA = 64 rows/CTA, each warp owns a full 16-row slab across all 4 chunks (zero __syncthreads,
// 2 chunks in flight via cp.async, covers T=1..32 / routes <= 256, native id < 0 zeroing).
// =================================================================================================
template <bool IS_35, int FAST_MODE, int MAX_WORDS>
static __global__ void __launch_bounds__(128, 6)
k_q4_v10_aif_dgroup_nosplit_s8(
        const uint8_t * __restrict__ W_slab,
        const int8_t  * __restrict__ X_q8,
        const float2  * __restrict__ X_ds,
        const int32_t * __restrict__ ids,
        float         * __restrict__ Y,
        int M, int n_exp, int n_used, int ids_s1, int64_t exp_stride) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    static_assert(FAST_MODE == 1 || FAST_MODE == 2, "fast route mode");
    constexpr int WARPS  = 4;
    constexpr int CHB    = IS_35 ? AIF35_CHB  : AIF25_CHB;
    constexpr int SCB    = IS_35 ? AIF35_SCB  : AIF25_SCB;
    constexpr int BLKB   = IS_35 ? AIF35_BLKB : AIF25_BLKB;
    constexpr int KT     = 512;
    constexpr int NCH    = 4;

    const int lane      = threadIdx.x & 31;
    const int warp      = threadIdx.x >> 5;
    const int slab      = (int) blockIdx.x * WARPS + warp;
    const int own       = (int) blockIdx.y;
    const int routes    = (int) gridDim.y;
    const int used_sh   = __ffs(n_used) - 1;
    const int used_mask = n_used - 1;
    auto read_id = [&](int r) -> int {
        return ids[(int64_t) (r >> used_sh) * ids_s1 + (r & used_mask)];
    };

    const int e = read_id(own);
    if (e < 0 || e >= n_exp) {
        if (lane < 16) {
            Y[(int64_t) own * M + slab * 16 + lane] = 0.0f;
        }
        return;
    }

    uint32_t m[MAX_WORDS];
#pragma unroll
    for (int w = 0; w < MAX_WORDS; ++w) {
        const int r    = w * 32 + lane;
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

    extern __shared__ __align__(16) uint8_t smem[];
    uint8_t * ring = smem + warp * 2 * CHB;
    int * wcols    = (int *) ring;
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

    const int g = lane >> 2;
    const int t = lane & 3;

    auto route_to_xrow = [&](int r) -> int {
        if constexpr (FAST_MODE == 1) {
            return r;
        } else {
            return r >> used_sh;
        }
    };

    const bool has_row   = (g < N);
    const int c_out      = 2 * t;
    const bool live_r0   = (c_out < N);
    const bool live_r1   = (c_out + 1 < N);
    const int act_b      = has_row ? route_to_xrow(wcols[g]) : 0;
    const int col0_i     = live_r0 ? wcols[c_out] : 0;
    const int col1_i     = live_r1 ? wcols[c_out + 1] : 0;
    const int act_c0     = live_r0 ? route_to_xrow(col0_i) : 0;
    const int act_c1     = live_r1 ? route_to_xrow(col1_i) : 0;
    const uint32_t ep    = (uint32_t) col0_i | ((uint32_t) col1_i << 8) | ((uint32_t) N << 16);
    __syncwarp();

    const int8_t * xb_cur   = X_q8 + (int64_t) act_b * KT + t * 32;
    const float2 * xds0_cur = X_ds + (int64_t) act_c0 * NCH;
    const float2 * xds1_cur = X_ds + (int64_t) act_c1 * NCH;

    const uint8_t * my_slab = W_slab + (int64_t) e * exp_stride + (int64_t) slab * (2 * BLKB);
    const half * sp0 = reinterpret_cast<const half *>(my_slab);
    const half * sp1 = reinterpret_cast<const half *>(my_slab + BLKB);
    const float wsc0_b0 = __half2float(__ldg(&sp0[g]));
    const float wsc1_b0 = __half2float(__ldg(&sp0[g + 8]));
    const float wsc0_b1 = __half2float(__ldg(&sp1[g]));
    const float wsc1_b1 = __half2float(__ldg(&sp1[g + 8]));

    const uint32_t sh0  = (uint32_t) (t & 1) << 4;
    const uint32_t sm_r = __cvta_generic_to_shared(ring);
    const uint32_t sm_cp0 = sm_r + (uint32_t) lane * 16u;
    const uint32_t sm_cp1 = sm_r + 512u + (uint32_t) lane * 16u;

    uint32_t sm_wa, sm_we;
    if constexpr (IS_35) {
        const int w_base = (t * 7) >> 1;
        const int w4_idx = (w_base + 4 >= 14) ? (w_base + 4 - 14) : (w_base + 4);
        sm_wa = sm_r + (uint32_t) (g * 56 + w_base * 4);
        sm_we = sm_r + (uint32_t) (g * 56 + w4_idx * 4);
    } else {
        const int w_base = (t * 5) >> 1;
        const int w3_idx = (w_base + 3 == 10) ? 0 : (w_base + 3);
        sm_wa = sm_r + (uint32_t) (g * 40 + w_base * 4);
        sm_we = sm_r + (uint32_t) (g * 40 + w3_idx * 4);
    }

    const bool extra_cp = IS_35 ? (lane < 24) : (lane < 8);
    auto issue_chunk = [&](int ch, int slot) {
        const uint32_t soff = (uint32_t) slot * (uint32_t) CHB;
        const uint8_t * pp  = my_slab + (int64_t) (ch >> 1) * BLKB + SCB + (int64_t) (ch & 1) * CHB;
        cp_async_ca16(sm_cp0 + soff, pp + lane * 16);
        if (extra_cp) {
            cp_async_ca16(sm_cp1 + soff, pp + 512 + lane * 16);
        }
        cp_async_commit();
    };

    issue_chunk(0, 0);
    issue_chunk(1, 1);

    float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };

    auto compute_ch = [&](int ch, int slot) {
        const uint4  xb_lo = has_row ? __ldg(reinterpret_cast<const uint4 *>(xb_cur + (int64_t) ch * 128 +  0)) : make_uint4(0u, 0u, 0u, 0u);
        const uint4  xb_hi = has_row ? __ldg(reinterpret_cast<const uint4 *>(xb_cur + (int64_t) ch * 128 + 16)) : make_uint4(0u, 0u, 0u, 0u);
        const float2 ds0   = live_r0 ? __ldg(&xds0_cur[ch]) : make_float2(0.0f, 0.0f);
        const float2 ds1   = live_r1 ? __ldg(&xds1_cur[ch]) : make_float2(0.0f, 0.0f);
        const float wsc0   = (ch < 2) ? wsc0_b0 : wsc0_b1;
        const float wsc1   = (ch < 2) ? wsc1_b0 : wsc1_b1;
        aif_imma_chunk<IS_35>(sm_wa, sm_we, (uint32_t) slot * (uint32_t) CHB, sh0, xb_lo, xb_hi, ds0, ds1, wsc0, wsc1, acc);
    };

    cp_async_wait<1>();
    __syncwarp();
    compute_ch(0, 0);
    __syncwarp();
    issue_chunk(2, 0);

    cp_async_wait<1>();
    __syncwarp();
    compute_ch(1, 1);
    __syncwarp();
    issue_chunk(3, 1);

    cp_async_wait<1>();
    __syncwarp();
    compute_ch(2, 0);

    cp_async_wait<0>();
    __syncwarp();
    compute_ch(3, 1);

    const int N_ep = (int) ((ep >> 16) & 0xFFu);
    if (c_out < N_ep) {
        const int col0 = (int) (ep & 0xFFu);
        const int r    = slab * 16 + g;
        Y[(int64_t) col0 * M + r]     = acc[0];
        Y[(int64_t) col0 * M + r + 8] = acc[2];
        if (c_out + 1 < N_ep) {
            const int col1 = (int) ((ep >> 8) & 0xFFu);
            Y[(int64_t) col1 * M + r]     = acc[1];
            Y[(int64_t) col1 * M + r + 8] = acc[3];
        }
    }
#else
    GGML_UNUSED(W_slab); GGML_UNUSED(X_q8); GGML_UNUSED(X_ds); GGML_UNUSED(ids);
    GGML_UNUSED(Y); GGML_UNUSED(M); GGML_UNUSED(n_exp); GGML_UNUSED(n_used);
    GGML_UNUSED(ids_s1); GGML_UNUSED(exp_stride);
#endif
}

// =================================================================================================
// KERNEL 2B: [Q4_V10_AIF35_DGROUP] 4-Warp Direct-Grouped Split-K Kernel for K != 512 (T=1..32, routes <= 256)
// Eliminates WARPS=3 branchy SpanStepper and eliminates launch_moe_bucket at T=6..32.
// =================================================================================================
template <bool IS_35, int FAST_MODE, int MAX_WORDS>
static __global__ void __launch_bounds__(128, 6)
k_q4_v10_aif_dgroup_wide_s8(
        const uint8_t * __restrict__ W_slab,
        const int8_t  * __restrict__ X_q8,
        const float2  * __restrict__ X_ds,
        const int32_t * __restrict__ ids,
        float         * __restrict__ Y,
        int M, int K, int n_exp, int n_used, int ids_s1, int64_t exp_stride) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    static_assert(FAST_MODE == 1 || FAST_MODE == 2, "fast route mode");
    constexpr int WARPS = 4;
    constexpr int CHB   = IS_35 ? AIF35_CHB  : AIF25_CHB;
    constexpr int SCB   = IS_35 ? AIF35_SCB  : AIF25_SCB;
    constexpr int BLKB  = IS_35 ? AIF35_BLKB : AIF25_BLKB;

    const int lane      = threadIdx.x & 31;
    const int warp      = threadIdx.x >> 5;
    const int slab      = (int) blockIdx.x;
    const int own       = (int) blockIdx.y;
    const int routes    = (int) gridDim.y;
    const int used_sh   = __ffs(n_used) - 1;
    const int used_mask = n_used - 1;
    auto read_id = [&](int r) -> int {
        return ids[(int64_t) (r >> used_sh) * ids_s1 + (r & used_mask)];
    };

    const int e = read_id(own);
    if (e < 0 || e >= n_exp) {
        if (threadIdx.x < 16) {
            Y[(int64_t) own * M + slab * 16 + threadIdx.x] = 0.0f;
        }
        return;
    }

    uint32_t m[MAX_WORDS];
#pragma unroll
    for (int w = 0; w < MAX_WORDS; ++w) {
        const int r    = w * 32 + lane;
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

    extern __shared__ __align__(16) uint8_t smem[];
    uint8_t * ring = smem + warp * 2 * CHB;
    int * wcols    = (int *) ring;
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

    const int g = lane >> 2;
    const int t = lane & 3;
    auto route_to_xrow = [&](int r) -> int {
        if constexpr (FAST_MODE == 1) return r;
        else                          return r >> used_sh;
    };

    const bool has_row = (g < N);
    const int c_out    = 2 * t;
    const bool live_r0 = (c_out < N);
    const bool live_r1 = (c_out + 1 < N);
    const int act_b    = has_row ? route_to_xrow(wcols[g]) : 0;
    const int col0_i   = live_r0 ? wcols[c_out] : 0;
    const int col1_i   = live_r1 ? wcols[c_out + 1] : 0;
    const int act_c0   = live_r0 ? route_to_xrow(col0_i) : 0;
    const int act_c1   = live_r1 ? route_to_xrow(col1_i) : 0;
    const uint32_t ep  = (uint32_t) col0_i | ((uint32_t) col1_i << 8) | ((uint32_t) N << 16);
    __syncwarp();

    const int nch = K >> 7;
    const int nmy = (nch > warp) ? ((nch - warp + WARPS - 1) / WARPS) : 0;
    const int64_t slab_stride = (int64_t) (nch >> 1) * BLKB;
    const uint8_t * my_slab   = W_slab + (int64_t) e * exp_stride + (int64_t) slab * slab_stride;

    // WARPS=4 is a multiple of SC_N=2 -> constant sub = warp & 1, constant stride = 2 * BLKB!
    const uint8_t * blk_cp = my_slab + (int64_t) (warp >> 1) * BLKB;
    const uint8_t * blk_sc = blk_cp;
    const int sub_off      = SCB + (warp & 1) * CHB;

    const int8_t * xb_cur   = X_q8 + (int64_t) act_b * K + (int64_t) warp * 128 + t * 32;
    const float2 * xds0_cur = X_ds + (int64_t) act_c0 * nch + warp;
    const float2 * xds1_cur = X_ds + (int64_t) act_c1 * nch + warp;

    const uint32_t sh0    = (uint32_t) (t & 1) << 4;
    const uint32_t sm_r   = __cvta_generic_to_shared(ring);
    const uint32_t sm_cp0 = sm_r + (uint32_t) lane * 16u;
    const uint32_t sm_cp1 = sm_r + 512u + (uint32_t) lane * 16u;
    uint32_t sm_wa, sm_we;
    if constexpr (IS_35) {
        const int w_base = (t * 7) >> 1;
        const int w4_idx = (w_base + 4 >= 14) ? (w_base + 4 - 14) : (w_base + 4);
        sm_wa = sm_r + (uint32_t) (g * 56 + w_base * 4);
        sm_we = sm_r + (uint32_t) (g * 56 + w4_idx * 4);
    } else {
        const int w_base = (t * 5) >> 1;
        const int w3_idx = (w_base + 3 == 10) ? 0 : (w_base + 3);
        sm_wa = sm_r + (uint32_t) (g * 40 + w_base * 4);
        sm_we = sm_r + (uint32_t) (g * 40 + w3_idx * 4);
    }

    const bool extra_cp = IS_35 ? (lane < 24) : (lane < 8);
    auto issue_ptr = [&](const uint8_t * bptr, int slot) {
        const uint32_t soff = (uint32_t) slot * (uint32_t) CHB;
        const uint8_t * pp  = bptr + sub_off;
        cp_async_ca16(sm_cp0 + soff, pp + lane * 16);
        if (extra_cp) cp_async_ca16(sm_cp1 + soff, pp + 512 + lane * 16);
        cp_async_commit();
    };

    if (nmy > 0) {
        issue_ptr(blk_cp, 0);
        blk_cp += 2 * BLKB;
    }

    float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
#pragma unroll 1
    for (int i = 0; i < nmy; ++i) {
        const int slot = i & 1;
        const uint4  xb_lo = has_row ? __ldg(reinterpret_cast<const uint4 *>(xb_cur +  0)) : make_uint4(0u, 0u, 0u, 0u);
        const uint4  xb_hi = has_row ? __ldg(reinterpret_cast<const uint4 *>(xb_cur + 16)) : make_uint4(0u, 0u, 0u, 0u);
        const float2 ds0   = live_r0 ? __ldg(xds0_cur) : make_float2(0.0f, 0.0f);
        const float2 ds1   = live_r1 ? __ldg(xds1_cur) : make_float2(0.0f, 0.0f);
        const half * sp    = reinterpret_cast<const half *>(blk_sc);
        const float wsc0   = __half2float(__ldg(&sp[g]));
        const float wsc1   = __half2float(__ldg(&sp[g + 8]));

        cp_async_wait<0>();
        __syncwarp();
        if (i + 1 < nmy) {
            issue_ptr(blk_cp, slot ^ 1);
            blk_cp += 2 * BLKB;
        }
        xb_cur   += (int64_t) WARPS * 128;
        xds0_cur += WARPS;
        xds1_cur += WARPS;
        blk_sc   += 2 * BLKB;

        aif_imma_chunk<IS_35>(sm_wa, sm_we, (uint32_t) slot * (uint32_t) CHB, sh0, xb_lo, xb_hi, ds0, ds1, wsc0, wsc1, acc);
    }

    __syncthreads();
    const int N_ep = (int) ((ep >> 16) & 0xFFu);
    float * red    = (float *) smem;
    if (warp > 0 && c_out < N_ep) {
        red[((warp - 1) * 4 + 0) * 32 + lane] = acc[0];
        red[((warp - 1) * 4 + 2) * 32 + lane] = acc[2];
        if (c_out + 1 < N_ep) {
            red[((warp - 1) * 4 + 1) * 32 + lane] = acc[1];
            red[((warp - 1) * 4 + 3) * 32 + lane] = acc[3];
        }
    }
    __syncthreads();

    if (warp == 0 && c_out < N_ep) {
#pragma unroll
        for (int w = 0; w < WARPS - 1; ++w) {
            acc[0] += red[(w * 4 + 0) * 32 + lane];
            acc[2] += red[(w * 4 + 2) * 32 + lane];
            if (c_out + 1 < N_ep) {
                acc[1] += red[(w * 4 + 1) * 32 + lane];
                acc[3] += red[(w * 4 + 3) * 32 + lane];
            }
        }
        const int col0 = (int) (ep & 0xFFu);
        const int r    = slab * 16 + g;
        Y[(int64_t) col0 * M + r]     = acc[0];
        Y[(int64_t) col0 * M + r + 8] = acc[2];
        if (c_out + 1 < N_ep) {
            const int col1 = (int) ((ep >> 8) & 0xFFu);
            Y[(int64_t) col1 * M + r]     = acc[1];
            Y[(int64_t) col1 * M + r + 8] = acc[3];
        }
    }
#else
    GGML_UNUSED(W_slab); GGML_UNUSED(X_q8); GGML_UNUSED(X_ds); GGML_UNUSED(ids);
    GGML_UNUSED(Y); GGML_UNUSED(M); GGML_UNUSED(K); GGML_UNUSED(n_exp);
    GGML_UNUSED(n_used); GGML_UNUSED(ids_s1); GGML_UNUSED(exp_stride);
#endif
}

// =================================================================================================
// KERNEL 3: [Q4_V10_AIF_MOEGLU] Fused Routed-Expert Gate + Up + SwiGLU for AIF35_V3 / AIF25_V3
// 4 warps/CTA, ping-pong cp.async (slot 0 = gate, slot 1 = up), single X_q8/X_ds read per chunk,
// register SwiGLU epilogue, covers T=1..32 / routes <= 256, native id < 0 zeroing.
// =================================================================================================
template <bool IS_35, int FAST_MODE, int MAX_WORDS>
static __global__ void __launch_bounds__(128, 6)
k_q4_v10_aif_moeglu(
        const uint8_t * __restrict__ W_gate,
        const uint8_t * __restrict__ W_up,
        const int8_t  * __restrict__ X_q8,
        const float2  * __restrict__ X_ds,
        float         * __restrict__ Y_glu,
        int M, int K, int64_t nb02,
        const int32_t * __restrict__ ids,
        int ids_s1, int n_used, int n_expert) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    static_assert(FAST_MODE == 1 || FAST_MODE == 2, "fast route mode");
    constexpr int WARPS = 4;
    constexpr int CHB   = IS_35 ? AIF35_CHB  : AIF25_CHB;
    constexpr int SCB   = IS_35 ? AIF35_SCB  : AIF25_SCB;
    constexpr int BLKB  = IS_35 ? AIF35_BLKB : AIF25_BLKB;

    const int lane      = threadIdx.x & 31;
    const int warp      = threadIdx.x >> 5;
    const int slab      = (int) blockIdx.x;
    const int own       = (int) blockIdx.y;
    const int routes    = (int) gridDim.y;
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
        const int r    = w * 32 + lane;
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

    extern __shared__ __align__(16) uint8_t smem[];
    uint8_t * ring = smem + warp * 2 * CHB;
    int * wcols    = (int *) ring;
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

    const int g = lane >> 2;
    const int t = lane & 3;
    auto route_to_xrow = [&](int r) -> int {
        if constexpr (FAST_MODE == 1) return r;
        else                          return r >> used_sh;
    };

    const bool has_row = (g < N);
    const int c_out    = 2 * t;
    const bool live_r0 = (c_out < N);
    const bool live_r1 = (c_out + 1 < N);
    const int act_b    = has_row ? route_to_xrow(wcols[g]) : 0;
    const int col0_i   = live_r0 ? wcols[c_out] : 0;
    const int col1_i   = live_r1 ? wcols[c_out + 1] : 0;
    const int act_c0   = live_r0 ? route_to_xrow(col0_i) : 0;
    const int act_c1   = live_r1 ? route_to_xrow(col1_i) : 0;
    const uint32_t ep  = (uint32_t) col0_i | ((uint32_t) col1_i << 8) | ((uint32_t) N << 16);
    __syncwarp();

    const int nch             = K >> 7;
    const int nmy             = (nch > warp) ? ((nch - warp + WARPS - 1) / WARPS) : 0;
    const int64_t slab_stride = (int64_t) (nch >> 1) * BLKB;
    const int64_t slab_off    = (int64_t) e * nb02 + (int64_t) slab * slab_stride + (int64_t) (warp >> 1) * BLKB;
    const uint8_t * wg_blk    = W_gate + slab_off;
    const uint8_t * wu_blk    = W_up   + slab_off;
    const int sub_off         = SCB + (warp & 1) * CHB;

    const int8_t * xb_cur   = X_q8 + (int64_t) act_b * K + (int64_t) warp * 128 + t * 32;
    const float2 * xds0_cur = X_ds + (int64_t) act_c0 * nch + warp;
    const float2 * xds1_cur = X_ds + (int64_t) act_c1 * nch + warp;

    const uint32_t sh0    = (uint32_t) (t & 1) << 4;
    const uint32_t sm_r   = __cvta_generic_to_shared(ring);
    const uint32_t sm_cp0 = sm_r + (uint32_t) lane * 16u;
    const uint32_t sm_cp1 = sm_r + 512u + (uint32_t) lane * 16u;
    uint32_t sm_wa, sm_we;
    if constexpr (IS_35) {
        const int w_base = (t * 7) >> 1;
        const int w4_idx = (w_base + 4 >= 14) ? (w_base + 4 - 14) : (w_base + 4);
        sm_wa = sm_r + (uint32_t) (g * 56 + w_base * 4);
        sm_we = sm_r + (uint32_t) (g * 56 + w4_idx * 4);
    } else {
        const int w_base = (t * 5) >> 1;
        const int w3_idx = (w_base + 3 == 10) ? 0 : (w_base + 3);
        sm_wa = sm_r + (uint32_t) (g * 40 + w_base * 4);
        sm_we = sm_r + (uint32_t) (g * 40 + w3_idx * 4);
    }

    const bool extra_cp = IS_35 ? (lane < 24) : (lane < 8);
    auto issue_blk = [&](const uint8_t * bptr, int slot) {
        const uint32_t soff = (uint32_t) slot * (uint32_t) CHB;
        const uint8_t * pp  = bptr + sub_off;
        cp_async_ca16(sm_cp0 + soff, pp + lane * 16);
        if (extra_cp) cp_async_ca16(sm_cp1 + soff, pp + 512 + lane * 16);
        cp_async_commit();
    };

    float acc_g[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    float acc_u[4] = { 0.0f, 0.0f, 0.0f, 0.0f };

    if (nmy > 0) {
        issue_blk(wg_blk, 0);
    }

#pragma unroll 1
    for (int i = 0; i < nmy; ++i) {
        issue_blk(wu_blk, 1);

        const uint4  xb_lo = has_row ? __ldg(reinterpret_cast<const uint4 *>(xb_cur +  0)) : make_uint4(0u, 0u, 0u, 0u);
        const uint4  xb_hi = has_row ? __ldg(reinterpret_cast<const uint4 *>(xb_cur + 16)) : make_uint4(0u, 0u, 0u, 0u);
        const float2 ds0   = live_r0 ? __ldg(xds0_cur) : make_float2(0.0f, 0.0f);
        const float2 ds1   = live_r1 ? __ldg(xds1_cur) : make_float2(0.0f, 0.0f);
        const half * sp_g  = reinterpret_cast<const half *>(wg_blk);
        const float wsc_g0 = __half2float(__ldg(&sp_g[g]));
        const float wsc_g1 = __half2float(__ldg(&sp_g[g + 8]));
        const half * sp_u  = reinterpret_cast<const half *>(wu_blk);
        const float wsc_u0 = __half2float(__ldg(&sp_u[g]));
        const float wsc_u1 = __half2float(__ldg(&sp_u[g + 8]));

        cp_async_wait<1>();
        __syncwarp();
        aif_imma_chunk<IS_35>(sm_wa, sm_we, 0u, sh0, xb_lo, xb_hi, ds0, ds1, wsc_g0, wsc_g1, acc_g);
        __syncwarp();

        wg_blk += 2 * BLKB;
        wu_blk += 2 * BLKB;
        xb_cur   += (int64_t) WARPS * 128;
        xds0_cur += WARPS;
        xds1_cur += WARPS;

        if (i + 1 < nmy) {
            issue_blk(wg_blk, 0);
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncwarp();
        aif_imma_chunk<IS_35>(sm_wa, sm_we, (uint32_t) CHB, sh0, xb_lo, xb_hi, ds0, ds1, wsc_u0, wsc_u1, acc_u);
        __syncwarp();
    }

    __syncthreads();
    const int N_ep = (int) ((ep >> 16) & 0xFFu);
    float * red    = (float *) smem;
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
        const int r    = slab * 16 + g;
        Y_glu[(int64_t) col0 * M + r]     = eval_swiglu(acc_g[0], acc_u[0]);
        Y_glu[(int64_t) col0 * M + r + 8] = eval_swiglu(acc_g[2], acc_u[2]);
        if (c_out + 1 < N_ep) {
            const int col1 = (int) ((ep >> 8) & 0xFFu);
            Y_glu[(int64_t) col1 * M + r]     = eval_swiglu(acc_g[1], acc_u[1]);
            Y_glu[(int64_t) col1 * M + r + 8] = eval_swiglu(acc_g[3], acc_u[3]);
        }
    }
#else
    GGML_UNUSED(W_gate); GGML_UNUSED(W_up); GGML_UNUSED(X_q8); GGML_UNUSED(X_ds);
    GGML_UNUSED(Y_glu); GGML_UNUSED(M); GGML_UNUSED(K); GGML_UNUSED(nb02);
    GGML_UNUSED(ids); GGML_UNUSED(ids_s1); GGML_UNUSED(n_used); GGML_UNUSED(n_expert);
#endif
}

// =================================================================================================
// KERNEL 4A: [Q4_V10_B2_REMAP] Single-Launch Bit-Exact B2 ID Remap (replaces 11/13-node remap chain)
// Supports both contiguous ids (ids_s1 == 0) and strided router VIEW ids (ids_s1 > 0, fusing ggml_cont).
// =================================================================================================
static __global__ void k_q4_v10_b2_remap_ids(
        const int32_t * __restrict__ ids_in,
        const float   * __restrict__ map_f32,
        int32_t       * __restrict__ dst,
        int n_elems, int n_expert, int map_len, int n_used, int ids_s1) {
    const int idx = (int) blockIdx.x * (int) blockDim.x + (int) threadIdx.x;
    if (idx >= n_elems) {
        return;
    }
    int32_t id;
    if (ids_s1 == 0 || ids_s1 == n_used) {
        id = ids_in[idx];
    } else {
        const int tok = idx / n_used;
        const int u   = idx - tok * n_used;
        id = ids_in[(int64_t) tok * ids_s1 + u];
    }
    const int32_t safe = (id >= 0 && id < n_expert) ? id : (map_len > n_expert ? n_expert : -1);
    dst[idx] = (safe >= 0) ? (int32_t) map_f32[safe] : -1;
}

// =================================================================================================
// KERNEL 4B: [Q4_V10_B2_ADD_REDUCE] Fused ADD(hot, cold) + Weighted Expert Sum (+ Optional Combine)
// Eliminates ggml_add launch and full [n_embd, n_used, n_tok] F32 intermediate round-trip.
// Vectorized float4 path saturates HBM bandwidth during 100K prefill (ub=4096).
// =================================================================================================
static __global__ void k_q4_v10_b2_add_reduce_f32_vec4(
        const float4 * __restrict__ hot,
        const float4 * __restrict__ cold,
        const float  * __restrict__ weights,
        float4       * __restrict__ dst,
        int64_t n_embd4, int n_used) {
    const int64_t token = blockIdx.x;
    const int64_t col   = (int64_t) blockIdx.y * blockDim.x + threadIdx.x;
    if (col >= n_embd4) {
        return;
    }
    const uint64_t first = (uint64_t) token * (uint64_t) n_used;
    const float4 h0 = hot[first * n_embd4 + col];
    const float4 c0 = cold[first * n_embd4 + col];
    const float  w0 = weights[first];
    float4 sum = make_float4(
        __fmul_rn(__fadd_rn(h0.x, c0.x), w0),
        __fmul_rn(__fadd_rn(h0.y, c0.y), w0),
        __fmul_rn(__fadd_rn(h0.z, c0.z), w0),
        __fmul_rn(__fadd_rn(h0.w, c0.w), w0));
    for (int e = 1; e < n_used; ++e) {
        const uint64_t row = first + (uint64_t) e;
        const float4 h = hot[row * n_embd4 + col];
        const float4 c = cold[row * n_embd4 + col];
        const float  w = weights[row];
        sum.x = __fadd_rn(sum.x, __fmul_rn(__fadd_rn(h.x, c.x), w));
        sum.y = __fadd_rn(sum.y, __fmul_rn(__fadd_rn(h.y, c.y), w));
        sum.z = __fadd_rn(sum.z, __fmul_rn(__fadd_rn(h.z, c.z), w));
        sum.w = __fadd_rn(sum.w, __fmul_rn(__fadd_rn(h.w, c.w), w));
    }
    dst[token * n_embd4 + col] = sum;
}

static __global__ void k_q4_v10_b2_add_combine_f32_vec4(
        const float4 * __restrict__ hot,
        const float4 * __restrict__ cold,
        const float  * __restrict__ weights,
        const float  * __restrict__ gate_logit, int64_t s_gate,
        const float4 * shexp, int64_t s_shexp4,
        float4       * dst,   int64_t s_dst4,
        int64_t n_embd4, int n_used) {
    const int64_t token = blockIdx.x;
    const int64_t col   = (int64_t) blockIdx.y * blockDim.x + threadIdx.x;
    if (col >= n_embd4) {
        return;
    }
    const uint64_t first = (uint64_t) token * (uint64_t) n_used;
    const float4 h0 = hot[first * n_embd4 + col];
    const float4 c0 = cold[first * n_embd4 + col];
    const float  w0 = weights[first];
    float4 sum = make_float4(
        __fmul_rn(__fadd_rn(h0.x, c0.x), w0),
        __fmul_rn(__fadd_rn(h0.y, c0.y), w0),
        __fmul_rn(__fadd_rn(h0.z, c0.z), w0),
        __fmul_rn(__fadd_rn(h0.w, c0.w), w0));
    for (int e = 1; e < n_used; ++e) {
        const uint64_t row = first + (uint64_t) e;
        const float4 h = hot[row * n_embd4 + col];
        const float4 c = cold[row * n_embd4 + col];
        const float  w = weights[row];
        sum.x = __fadd_rn(sum.x, __fmul_rn(__fadd_rn(h.x, c.x), w));
        sum.y = __fadd_rn(sum.y, __fmul_rn(__fadd_rn(h.y, c.y), w));
        sum.z = __fadd_rn(sum.z, __fmul_rn(__fadd_rn(h.z, c.z), w));
        sum.w = __fadd_rn(sum.w, __fmul_rn(__fadd_rn(h.w, c.w), w));
    }
    const float  sg = 1.0f / (1.0f + expf(-gate_logit[token * s_gate]));
    const float4 sh = shexp[token * s_shexp4 + col];
    dst[token * s_dst4 + col] = make_float4(
        __fadd_rn(sum.x, __fmul_rn(sh.x, sg)),
        __fadd_rn(sum.y, __fmul_rn(sh.y, sg)),
        __fadd_rn(sum.z, __fmul_rn(sh.z, sg)),
        __fadd_rn(sum.w, __fmul_rn(sh.w, sg)));
}
static __global__ void k_q4_v10_b2_add_reduce_f32(
        const float * __restrict__ hot,
        const float * __restrict__ cold,
        const float * __restrict__ weights,
        float       * __restrict__ dst,
        int64_t n_embd, int n_used) {
    const int64_t token = blockIdx.x;
    const int64_t col   = (int64_t) blockIdx.y * blockDim.x + threadIdx.x;
    if (col >= n_embd) {
        return;
    }
    const uint64_t first = (uint64_t) token * (uint64_t) n_used;
    float sum = __fmul_rn(__fadd_rn(hot[first * n_embd + col], cold[first * n_embd + col]), weights[first]);
    for (int e = 1; e < n_used; ++e) {
        const uint64_t row = first + (uint64_t) e;
        sum = __fadd_rn(sum, __fmul_rn(__fadd_rn(hot[row * n_embd + col], cold[row * n_embd + col]), weights[row]));
    }
    dst[token * n_embd + col] = sum;
}

static __global__ void k_q4_v10_b2_add_combine_f32(
        const float * __restrict__ hot,
        const float * __restrict__ cold,
        const float * __restrict__ weights,
        const float * __restrict__ gate_logit, int64_t s_gate,
        const float * shexp, int64_t s_shexp,
        float       * dst,   int64_t s_dst,
        int64_t n_embd, int n_used) {
    const int64_t token = blockIdx.x;
    const int64_t col   = (int64_t) blockIdx.y * blockDim.x + threadIdx.x;
    if (col >= n_embd) {
        return;
    }
    const uint64_t first = (uint64_t) token * (uint64_t) n_used;
    float sum = __fmul_rn(__fadd_rn(hot[first * n_embd + col], cold[first * n_embd + col]), weights[first]);
    for (int e = 1; e < n_used; ++e) {
        const uint64_t row = first + (uint64_t) e;
        sum = __fadd_rn(sum, __fmul_rn(__fadd_rn(hot[row * n_embd + col], cold[row * n_embd + col]), weights[row]));
    }
    const float sg    = 1.0f / (1.0f + expf(-gate_logit[token * s_gate]));
    const float gated = __fmul_rn(shexp[token * s_shexp + col], sg);
    dst[token * s_dst + col] = __fadd_rn(sum, gated);
}

// Probe kernel: compiled for every arch in the build, so the image the runtime picks for it is the image the real kernels get.
static __global__ void k_q4_v10_arch_probe(int * p) {
    if (p) { *p = 0; }
}

} // namespace q4_v10

// [ASTRA FIX7] True when the executable image selected for THIS device carries the sm_80+ kernel bodies. Cached per device; the first query
// must not happen during graph capture (then the fused path declines for that capture and asks again later). A device that fails is reported once.
static bool q4_v10_exec_image_ok(ggml_backend_cuda_context & ctx) {
    static std::atomic<int> state[GGML_CUDA_MAX_DEVICES];   // 0 unknown, 1 ok, 2 not usable
    const int device = ctx.device;
    const int st = state[device].load(std::memory_order_acquire);
    if (st != 0) {
        return st == 1;
    }
    const int cc = ggml_cuda_info().devices[device].cc;
    if (!GGML_CUDA_CC_IS_NVIDIA(cc) || !ampere_mma_available(cc)) {
        state[device].store(2, std::memory_order_release);
        return false;
    }
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(ctx.stream(), &cap) != cudaSuccess || cap != cudaStreamCaptureStatusNone) {
        return false;
    }
    ggml_cuda_set_device(device);
    cudaFuncAttributes attr{};
    const bool ok = cudaFuncGetAttributes(&attr, (const void *) q4_v10::k_q4_v10_arch_probe) == cudaSuccess && q4_v10_image_ptx_ok(attr.ptxVersion);
    state[device].store(ok ? 1 : 2, std::memory_order_release);
    if (!ok) {
        fprintf(stderr, "[q4_v10] device %d: the selected kernel image is compiled from PTX %d (< 80); the V10 AIF/U2 MoE paths are disabled on this device (build with an sm_80+ target for it)\n",
                device, (int) attr.ptxVersion);
    }
    return ok;
}

// =================================================================================================
// Public Dispatch Entry Points
// =================================================================================================

bool ggml_cuda_q4_v10_u2_512_dgroup_try(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor         * src0,
        const ggml_tensor         * ids,
        const int8_t              * xq,
        const float               * xs,
        float                     * y_out,
        int M, int K, int n_tok, int n_used, int ne11, int n_expert,
        bool has_y_into) {
    if (!ggml_cuda_q4_v10_u2_dgroup_enabled()) {
        return false;
    }
    const ggml_type t = src0->type;
    if (t != GGML_TYPE_AIT2_U2_512 && t != GGML_TYPE_AIT3_U2_512 && t != GGML_TYPE_AIT4_U2_512) {
        return false;
    }
    if (K != 512 || M <= 0 || (M % 64) != 0 || n_tok < 1 || n_tok > 32 ||
            n_used <= 0 || (n_used & (n_used - 1)) != 0 || (int64_t) n_used * n_tok > 256 ||
            n_expert <= 0 || (ne11 != n_used && ne11 != 1) ||
            (((uintptr_t) src0->data | (uintptr_t) src0->nb[2]) & 15u) != 0u) {
        return false;
    }
    if (ids->nb[0] != sizeof(int32_t) ||
            (ids->nb[1] % sizeof(int32_t)) != 0 ||
            (ids->nb[1] / sizeof(int32_t)) > (size_t) INT32_MAX) {
        return false;
    }
    if (!q4_v10_exec_image_ok(ctx)) {   // [ASTRA FIX7] executable-image arch, not just the physical cc / highest compiled arch
        return false;
    }
    const int ids_s1 = (int) (ids->nb[1] / (int64_t) sizeof(int32_t));
    const int fmode  = (ne11 == n_used) ? 1 : 2;
    if (n_tok > 8) {
        static std::atomic<int> logged_wide{-1};
        if (ggml_log_once(logged_wide)) {
            GGML_LOG_WARN("[Q4_V10_U2_DGROUP_WIDE] ENGAGED: no-split-K K=512 (type=%s fast=%d M=%d n_used=%d n_tok=%d routes=%d ids_s1=%d)\n",
                          ggml_type_name(t), fmode, M, n_used, n_tok, n_used * n_tok, ids_s1);
        }
    } else {
        static std::atomic<int> logged{-1};
        if (ggml_log_once(logged)) {
            GGML_LOG_WARN("[Q4_V10_U2_DGROUP] ENGAGED: no-split-K K=512 (type=%s warps=4 fast=%d M=%d n_used=%d n_tok=%d ids_s1=%d)\n",
                          ggml_type_name(t), fmode, M, n_used, n_tok, ids_s1);
        }
    }

    const uint8_t * W      = (const uint8_t *) src0->data;
    const int32_t * ids32  = (const int32_t *) ids->data;
    cudaStream_t stream    = ctx.stream();
    const bool direct_zero = !has_y_into;

    auto run_lay = [&](auto lay_tag) {
        constexpr int LAY = decltype(lay_tag)::value;
        if (fmode == 1) {
            q4_v10::launch_u2_512_nosplit<LAY, 1>(W, xq, xs, y_out, M, src0->nb[2], ids32, ids_s1, n_used, n_tok, n_expert, direct_zero, stream);
        } else {
            q4_v10::launch_u2_512_nosplit<LAY, 2>(W, xq, xs, y_out, M, src0->nb[2], ids32, ids_s1, n_used, n_tok, n_expert, direct_zero, stream);
        }
    };
    if (t == GGML_TYPE_AIT4_U2_512) {
        run_lay(std::integral_constant<int, ai4k::LAY_AIT4_U2_512>{});
    } else if (t == GGML_TYPE_AIT3_U2_512) {
        run_lay(std::integral_constant<int, ai4k::LAY_AIT3_U2_512>{});
    } else {
        run_lay(std::integral_constant<int, ai4k::LAY_AIT2_U2_512>{});
    }
    return true;
}

bool ggml_cuda_q4_v10_aif_dgroup_try(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor         * src0,
        const int8_t              * x_q8,
        const float2              * x_ds,
        const ggml_tensor         * ids,
        ggml_tensor               * dst,
        int M, int K, int n_exp, int n_ids, int n_tok, int ne11) {
    if (!ggml_cuda_q4_v10_aif35_dgroup_enabled()) {
        return false;
    }
    const ggml_type t = src0->type;
    if (t != GGML_TYPE_AIF35_V3 && t != GGML_TYPE_AIF25_V3) {
        return false;
    }
    const int64_t routes64 = (int64_t) n_ids * (int64_t) n_tok;
    if (M <= 0 || (M % 16) != 0 || K <= 0 || (K % 256) != 0 || n_exp <= 0 ||
            n_tok < 1 || n_tok > 32 || n_ids <= 0 || (n_ids & (n_ids - 1)) != 0 ||
            routes64 <= 0 || routes64 > 256 || (ne11 != n_ids && ne11 != 1)) {
        return false;
    }
    if (!ggml_is_contiguous(dst) || dst->type != GGML_TYPE_F32 ||
            dst->ne[0] != M || dst->ne[1] != n_ids || dst->ne[2] != n_tok || dst->ne[3] != 1 ||
            (((uintptr_t) src0->data | (uintptr_t) src0->nb[2]) & 15u) != 0u ||
            ids->type != GGML_TYPE_I32 ||
            ids->nb[0] != sizeof(int32_t) ||
            (ids->nb[1] % sizeof(int32_t)) != 0 ||
            (ids->nb[1] / sizeof(int32_t)) > (size_t) INT32_MAX) {
        return false;
    }
    if (!q4_v10_exec_image_ok(ctx)) {   // [ASTRA 6 / FIX7] the device bodies are compiled out below sm_80: test the image the runtime selected for this device
        return false;
    }

    const int ids_s1       = (int) (ids->nb[1] / (int64_t) sizeof(int32_t));
    const int routes       = (int) routes64;
    const int fmode        = (ne11 == n_ids) ? 1 : 2;
    const uint8_t * W      = (const uint8_t *) src0->data;
    const int32_t * ids32  = (const int32_t *) ids->data;
    float * Y              = (float *) dst->data;
    const int64_t exp_str  = (int64_t) src0->nb[2];
    cudaStream_t stream    = ctx.stream();
    const bool is_35       = (t == GGML_TYPE_AIF35_V3);
    const size_t chb       = is_35 ? (size_t) q4_v10::AIF35_CHB : (size_t) q4_v10::AIF25_CHB;

    if (K == 512 && (M % 64) == 0) {
        static std::atomic<int> logged_ns{-1};
        if (ggml_log_once(logged_ns)) {
            GGML_LOG_WARN("[Q4_V10_AIF35_DGROUP] ENGAGED: no-split-K K=512 (type=%s warps=4 fast=%d M=%d n_used=%d n_tok=%d routes=%d ids_s1=%d)\n",
                          ggml_type_name(t), fmode, M, n_ids, n_tok, routes, ids_s1);
        }
        const dim3 grid((unsigned) (M / 64), (unsigned) routes);
        const size_t smem = 4u * 2u * chb;
        auto dispatch_ns = [&](auto is35_tag, auto fm_tag) {
            constexpr bool B35 = decltype(is35_tag)::value;
            constexpr int  FM  = decltype(fm_tag)::value;
            if (routes <= 64) {
                q4_v10::k_q4_v10_aif_dgroup_nosplit_s8<B35, FM, 2><<<grid, 128, smem, stream>>>(W, x_q8, x_ds, ids32, Y, M, n_exp, n_ids, ids_s1, exp_str);
            } else if (routes <= 128) {
                q4_v10::k_q4_v10_aif_dgroup_nosplit_s8<B35, FM, 4><<<grid, 128, smem, stream>>>(W, x_q8, x_ds, ids32, Y, M, n_exp, n_ids, ids_s1, exp_str);
            } else {
                q4_v10::k_q4_v10_aif_dgroup_nosplit_s8<B35, FM, 8><<<grid, 128, smem, stream>>>(W, x_q8, x_ds, ids32, Y, M, n_exp, n_ids, ids_s1, exp_str);
            }
        };
        if (is_35) {
            if (fmode == 1) dispatch_ns(std::true_type{},  std::integral_constant<int, 1>{});
            else            dispatch_ns(std::true_type{},  std::integral_constant<int, 2>{});
        } else {
            if (fmode == 1) dispatch_ns(std::false_type{}, std::integral_constant<int, 1>{});
            else            dispatch_ns(std::false_type{}, std::integral_constant<int, 2>{});
        }
        return true;
    }

    // K != 512 (e.g. K=2048 when MOEGLU is off or non-GLU): WARPS=4 direct-grouped T=1..32
    static std::atomic<int> logged_wide{-1};
    if (ggml_log_once(logged_wide)) {
        GGML_LOG_WARN("[Q4_V10_AIF35_DGROUP_WIDE] ENGAGED: warps=4 direct-grouped (type=%s fast=%d M=%d K=%d n_used=%d n_tok=%d routes=%d ids_s1=%d)\n",
                      ggml_type_name(t), fmode, M, K, n_ids, n_tok, routes, ids_s1);
    }
    const dim3 grid((unsigned) (M / 16), (unsigned) routes);
    const size_t smem = std::max<size_t>(4u * 2u * chb, 3u * 4u * 32u * sizeof(float));
    auto dispatch_w = [&](auto is35_tag, auto fm_tag) {
        constexpr bool B35 = decltype(is35_tag)::value;
        constexpr int  FM  = decltype(fm_tag)::value;
        if (routes <= 64) {
            q4_v10::k_q4_v10_aif_dgroup_wide_s8<B35, FM, 2><<<grid, 128, smem, stream>>>(W, x_q8, x_ds, ids32, Y, M, K, n_exp, n_ids, ids_s1, exp_str);
        } else if (routes <= 128) {
            q4_v10::k_q4_v10_aif_dgroup_wide_s8<B35, FM, 4><<<grid, 128, smem, stream>>>(W, x_q8, x_ds, ids32, Y, M, K, n_exp, n_ids, ids_s1, exp_str);
        } else {
            q4_v10::k_q4_v10_aif_dgroup_wide_s8<B35, FM, 8><<<grid, 128, smem, stream>>>(W, x_q8, x_ds, ids32, Y, M, K, n_exp, n_ids, ids_s1, exp_str);
        }
    };
    if (is_35) {
        if (fmode == 1) dispatch_w(std::true_type{},  std::integral_constant<int, 1>{});
        else            dispatch_w(std::true_type{},  std::integral_constant<int, 2>{});
    } else {
        if (fmode == 1) dispatch_w(std::false_type{}, std::integral_constant<int, 1>{});
        else            dispatch_w(std::false_type{}, std::integral_constant<int, 2>{});
    }
    return true;
}

int ggml_cuda_try_fuse_q4_v10_aif_moeglu(
        ggml_backend_cuda_context * ctx,
        const ggml_cgraph         * cgraph,
        int                         i,
        q4_v10_is_local_fn          is_local) {
    if (!ggml_cuda_q4_v10_aif_moeglu_enabled()) {
        return 0;
    }
    q4_v10_aif_moeglu_match m{};
    if (!q4_v10_match_aif_moeglu(cgraph, i, m)) {
        return 0;
    }
    if (ctx == nullptr) {
        return 2;
    }
    if (!q4_v10_exec_image_ok(*ctx) ||   // [ASTRA 6 / FIX7] see above
            ctx->curr_stream_no != 0 || ctx->scratch_borrowed ||
            !ctx->stream_context().concurrent_events.empty()) {
        return 0;
    }
    if (is_local == nullptr || !is_local(*ctx, m.w_gate) || !is_local(*ctx, m.w_up) ||
            !is_local(*ctx, m.x) || !is_local(*ctx, m.ids) || !is_local(*ctx, m.glu)) {
        return 0;
    }
    if (!m.w_gate->data || !m.w_up->data || !m.x->data || !m.ids->data || !m.glu->data ||
            ((uintptr_t) m.w_gate->data & 15) != 0 || ((uintptr_t) m.w_up->data & 15) != 0 ||
            (m.w_gate->nb[2] & 15) != 0) {
        return 0;
    }
    if (q4_v10::ranges_overlap(m.glu, m.w_gate) || q4_v10::ranges_overlap(m.glu, m.w_up) ||
            q4_v10::ranges_overlap(m.glu, m.x) || q4_v10::ranges_overlap(m.glu, m.ids)) {
        return 0;
    }

    const int act_cols = (int) (m.ne11 * m.n_tok);
    const int64_t s11  = m.x->nb[1] / (int64_t) sizeof(float);
    const int64_t s12  = m.x->nb[2] / (int64_t) sizeof(float);
    const int64_t s13  = m.x->nb[3] / (int64_t) sizeof(float);

    ggml_cuda_pool_alloc<int8_t> qa(ctx->pool());
    ggml_cuda_pool_alloc<float2> dsa(ctx->pool());
    int8_t * x_q8 = nullptr;
    float2 * x_ds = nullptr;
    q4_v10::prep_aif_q8_1_cached_256(*ctx, m.x, (int) m.K, (int) m.ne11, (int) m.n_tok, act_cols, s11, s12, s13, qa, dsa, x_q8, x_ds);

    const int routes      = (int) (m.n_used * m.n_tok);
    const int fmode       = (m.ne11 == m.n_used) ? 1 : 2;
    const bool is_35      = (m.w_gate->type == GGML_TYPE_AIF35_V3);
    const size_t chb      = is_35 ? (size_t) q4_v10::AIF35_CHB : (size_t) q4_v10::AIF25_CHB;
    const size_t smem     = std::max<size_t>(4u * 2u * chb, 2u * 3u * 4u * 32u * sizeof(float));
    const dim3 grid((unsigned) (m.M / 16), (unsigned) routes);
    cudaStream_t stream   = ctx->stream();
    const uint8_t * Wg    = (const uint8_t *) m.w_gate->data;
    const uint8_t * Wu    = (const uint8_t *) m.w_up->data;
    float * Yg            = (float *) m.glu->data;
    const int32_t * ids32 = (const int32_t *) m.ids->data;

    static std::atomic<int> logged[2] = { {-1}, {-1} };
    if (ggml_log_once(logged[is_35 ? 1 : 0])) {
        GGML_LOG_WARN("[Q4_V10_AIF_MOEGLU] ENGAGED (type=%s K=%lld M=%lld n_used=%lld T=%lld routes=%d ids_s1=%d)\n",
                      ggml_type_name(m.w_gate->type), (long long) m.K, (long long) m.M,
                      (long long) m.n_used, (long long) m.n_tok, routes, m.ids_s1);
    }

    auto dispatch = [&](auto is35_tag, auto fm_tag) {
        constexpr bool B35 = decltype(is35_tag)::value;
        constexpr int  FM  = decltype(fm_tag)::value;
        if (routes <= 64) {
            q4_v10::k_q4_v10_aif_moeglu<B35, FM, 2><<<grid, 128, smem, stream>>>(Wg, Wu, x_q8, x_ds, Yg, (int) m.M, (int) m.K, m.w_gate->nb[2], ids32, m.ids_s1, (int) m.n_used, (int) m.n_expert);
        } else if (routes <= 128) {
            q4_v10::k_q4_v10_aif_moeglu<B35, FM, 4><<<grid, 128, smem, stream>>>(Wg, Wu, x_q8, x_ds, Yg, (int) m.M, (int) m.K, m.w_gate->nb[2], ids32, m.ids_s1, (int) m.n_used, (int) m.n_expert);
        } else {
            q4_v10::k_q4_v10_aif_moeglu<B35, FM, 8><<<grid, 128, smem, stream>>>(Wg, Wu, x_q8, x_ds, Yg, (int) m.M, (int) m.K, m.w_gate->nb[2], ids32, m.ids_s1, (int) m.n_used, (int) m.n_expert);
        }
    };
    if (is_35) {
        if (fmode == 1) dispatch(std::true_type{},  std::integral_constant<int, 1>{});
        else            dispatch(std::true_type{},  std::integral_constant<int, 2>{});
    } else {
        if (fmode == 1) dispatch(std::false_type{}, std::integral_constant<int, 1>{});
        else            dispatch(std::false_type{}, std::integral_constant<int, 2>{});
    }
    CUDA_CHECK(cudaGetLastError());
    return 2;
}

int ggml_cuda_try_fuse_q4_v10_b2_remap(
        ggml_backend_cuda_context * ctx,
        const ggml_cgraph         * cgraph,
        int                         i,
        q4_v10_is_local_fn          is_local) {
    if (!ggml_cuda_q4_v10_b2_fuse_enabled()) {
        return 0;
    }
    q4_v10_b2_remap_info info{};
    if (!q4_v10_match_b2_remap_graph(cgraph, i, info)) {
        return 0;
    }
    if (ctx == nullptr) {
        return info.node_count - 1;
    }
    if (!ctx->stream_context().concurrent_events.empty()) {
        return 0;
    }
    if (is_local == nullptr || !is_local(*ctx, info.ids_in) ||
            !is_local(*ctx, info.map_f32) || !is_local(*ctx, info.dst)) {
        return 0;
    }
    if (!info.ids_in->data || !info.map_f32->data || !info.dst->data) {
        return 0;
    }
    if (q4_v10::ranges_overlap(info.dst, info.ids_in) || q4_v10::ranges_overlap(info.dst, info.map_f32)) {
        return 0;
    }

    const int64_t n_elems64 = ggml_nelements(info.dst);
    if (n_elems64 <= 0 || n_elems64 > INT32_MAX) {
        return 0;
    }
    const int n_elems = (int) n_elems64;
    const int map_len = (int) info.map_f32->ne[1];
    const int blocks  = (n_elems + 255) / 256;

    static std::atomic<int> logged{-1};
    if (ggml_log_once(logged)) {
        GGML_LOG_WARN("[Q4_V10_B2_REMAP] ENGAGED: fused %d-node remap -> 1 launch (n_elems=%d n_expert=%lld map_len=%d ids_s1=%d)\n",
                      info.node_count, n_elems, (long long) info.n_expert, map_len, info.ids_s1);
    }

    q4_v10::k_q4_v10_b2_remap_ids<<<blocks, 256, 0, ctx->stream()>>>(
        (const int32_t *) info.ids_in->data,
        (const float *) info.map_f32->data,
        (int32_t *) info.dst->data,
        n_elems, (int) info.n_expert, map_len, info.n_used, info.ids_s1);
    CUDA_CHECK(cudaGetLastError());
    return info.node_count - 1;
}

void ggml_cuda_op_q4_v10_b2_add_reduce(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor         * hot,
        const ggml_tensor         * cold,
        const ggml_tensor         * weights,
        ggml_tensor               * dst,
        const ggml_tensor         * gate_logit,
        const ggml_tensor         * shexp) {
    GGML_ASSERT(hot->type == GGML_TYPE_F32 && cold->type == GGML_TYPE_F32);
    GGML_ASSERT(weights->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32);
    GGML_ASSERT(ggml_is_contiguous(hot) && ggml_is_contiguous(cold) && ggml_is_contiguous(weights));

    const int64_t n_embd   = hot->ne[0];
    const int     n_used   = (int) hot->ne[1];
    const int64_t n_tokens = hot->ne[2] * hot->ne[3];
    const bool is_combine  = (gate_logit != nullptr && shexp != nullptr);
    const bool vec4_base   = (n_embd % 4) == 0 &&
        (((uintptr_t) hot->data | (uintptr_t) cold->data | (uintptr_t) dst->data) & 15u) == 0u;

    static std::atomic<int> logged[2] = { {-1}, {-1} };
    if (ggml_log_once(logged[is_combine ? 1 : 0])) {
        GGML_LOG_WARN("[Q4_V10_B2_ADD_REDUCE] ENGAGED: fused hot+cold add+reduce (combine=%d vec4=%d n_embd=%lld n_used=%d n_tokens=%lld)\n",
                      is_combine ? 1 : 0, vec4_base ? 1 : 0, (long long) n_embd, n_used, (long long) n_tokens);
    }

    if (is_combine) {
        const int64_t s_gate  = (int64_t) (gate_logit->nb[1] / sizeof(float));
        const int64_t s_shexp = (int64_t) (shexp->nb[1] / sizeof(float));
        const int64_t s_dst   = (int64_t) (dst->nb[1] / sizeof(float));
        const bool vec4_c = vec4_base && (((uintptr_t) shexp->data) & 15u) == 0u &&
            (s_shexp % 4) == 0 && (s_dst % 4) == 0;
        if (vec4_c) {
            const int64_t n_embd4 = n_embd / 4;
            const dim3 blocks((unsigned) n_tokens, (unsigned) ((n_embd4 + 255) / 256), 1);
            q4_v10::k_q4_v10_b2_add_combine_f32_vec4<<<blocks, 256, 0, ctx.stream()>>>(
                (const float4 *) hot->data, (const float4 *) cold->data, (const float *) weights->data,
                (const float *) gate_logit->data, s_gate,
                (const float4 *) shexp->data, s_shexp / 4,
                (float4 *) dst->data, s_dst / 4,
                n_embd4, n_used);
        } else {
            const dim3 blocks((unsigned) n_tokens, (unsigned) ((n_embd + 255) / 256), 1);
            q4_v10::k_q4_v10_b2_add_combine_f32<<<blocks, 256, 0, ctx.stream()>>>(
                (const float *) hot->data, (const float *) cold->data, (const float *) weights->data,
                (const float *) gate_logit->data, s_gate,
                (const float *) shexp->data, s_shexp,
                (float *) dst->data, s_dst,
                n_embd, n_used);
        }
    } else {
        GGML_ASSERT(ggml_is_contiguous(dst));
        if (vec4_base) {
            const int64_t n_embd4 = n_embd / 4;
            const dim3 blocks((unsigned) n_tokens, (unsigned) ((n_embd4 + 255) / 256), 1);
            q4_v10::k_q4_v10_b2_add_reduce_f32_vec4<<<blocks, 256, 0, ctx.stream()>>>(
                (const float4 *) hot->data, (const float4 *) cold->data, (const float *) weights->data,
                (float4 *) dst->data, n_embd4, n_used);
        } else {
            const dim3 blocks((unsigned) n_tokens, (unsigned) ((n_embd + 255) / 256), 1);
            q4_v10::k_q4_v10_b2_add_reduce_f32<<<blocks, 256, 0, ctx.stream()>>>(
                (const float *) hot->data, (const float *) cold->data, (const float *) weights->data,
                (float *) dst->data, n_embd, n_used);
        }
    }
    CUDA_CHECK(cudaGetLastError());
}

#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
