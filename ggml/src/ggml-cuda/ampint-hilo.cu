// AmpInt HiLo v1 Ampere kernels: within-tensor high/low row split over the H256 AmpereInt formats.
//
// Formats (16-row slabs, K % 512 == 0, one 16 x 512 block = BLK bytes per slab):
//   AI65NL       6784 B (4 x 1696 B mirrored 128-K units, FP16 d[16] per unit, LUT pair codes, s8 x s8)
//   AIT5V_U2_512 5152 B (coarse + fine vernier trellis, u8 x s8, factored centre 118)
//   AIT4_U2_512  4128 B, AIT3_U2_512 3104 B, AIT2_U2_512 2080 B (d[16] + 4 x 16 tiles of 16 x 8, 1MAD levels, s8 x s8)
//
// All five share the H256 activation basis, so X is prepared once (k_hilo_prep_q8, the same math as
// k_ait5v_prep_q8) and both tiers run in one launch: CTAs [0, hi_ctas) take hi slabs, the rest lo slabs, each
// format body is a separate inline function over one shared memory buffer, and the epilogue scatters through
// row_perm (packed -> logical, -1 = padded row, not written).
//
// Kernels: t1 (N = 1 dense, and MoE with one token: grid.y = route), vf (N = 2..16 dense, and MoE with several
// tokens: grid.y = expert, routes gathered on the device by k_hilo_route_sort), pf (N > 16 dense, 64 x 128 tiles).

#include "common.cuh"
#include "ampint-hilo.cuh"
#include "ggml-ait5v.h"
#include "../ggml-ai65nl-lut.inc"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <vector>

static int hilo_fmt(enum ggml_type type) {
    switch (type) {
        case GGML_TYPE_AI65NL:       return 0;
        case GGML_TYPE_AIT5V_U2_512: return 1;
        case GGML_TYPE_AIT4V_U2_512: return 2;
        case GGML_TYPE_AIT4_U2_512:  return 3;
        case GGML_TYPE_AIT3_U2_512:  return 4;
        case GGML_TYPE_AIT2_U2_512:  return 5;
        default:                     return -1;
    }
}

static int64_t hilo_blk_bytes(int fmt) {
    static const int64_t b[6] = { 6784, 5152, 4128, 4128, 3104, 2080 };
    return fmt >= 0 && fmt < 6 ? b[fmt] : 0;
}

bool ggml_cuda_ampint_hilo_format_supported(enum ggml_type type) {
    return hilo_fmt(type) >= 0;
}

bool ggml_cuda_ampint_hilo_pair_supported(enum ggml_type type_hi, enum ggml_type type_lo) {
    return hilo_fmt(type_hi) >= 0 && hilo_fmt(type_lo) >= 0;
}

bool ggml_cuda_ampint_hilo_id_needs_sync(int cc) {
    (void) cc;
    return false;
}

bool amp_hilo_invert_perm(const int32_t * row_perm, int64_t M_packed, int64_t M_logical, int32_t * inv_perm) {
    if (row_perm == nullptr || inv_perm == nullptr || M_logical <= 0 || M_logical > M_packed) {
        return false;
    }
    for (int64_t r = 0; r < M_logical; ++r) {
        inv_perm[r] = -1;
    }
    bool ok = true;
    int64_t n_sentinel = 0;
    for (int64_t p = 0; p < M_packed; ++p) {
        const int32_t r = row_perm[p];
        if (r == -1) {
            ++n_sentinel;
        } else if (r < 0 || r >= M_logical || inv_perm[r] != -1) {
            ok = false;
        } else {
            inv_perm[r] = (int32_t) p;
        }
    }
    return ok && n_sentinel == M_packed - M_logical;
}

static size_t hilo_align256(size_t n) {
    return (n + 255u) & ~(size_t) 255u;
}

// upper bound of the route tiles: one partial tile per bucket plus the full ones
static int64_t hilo_max_tiles(int64_t n_expert, int64_t routes) {
    return routes / 128 + n_expert + 1;
}

size_t ggml_cuda_ampint_hilo_id_scratch_bytes(int64_t n_expert, int64_t n_used, int64_t n_tok) {
    if (n_tok <= 1) {
        return 0;
    }
    const int64_t routes = n_used * n_tok;
    return hilo_align256((size_t) (n_expert + 2) * sizeof(int32_t)) + hilo_align256((size_t) routes * sizeof(int32_t)) +
           (size_t) (1 + 3 * hilo_max_tiles(n_expert, routes)) * sizeof(int32_t);
}

#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)

bool ggml_cuda_ampint_hilo_supported(const ggml_tensor *, const ggml_tensor *, const ggml_tensor *, const ggml_tensor *,
        const ggml_tensor *, const ggml_tensor *, int) {
    return false;
}

bool ggml_cuda_ampint_hilo_op_supported(const ggml_tensor *, int) {
    return false;
}

bool ggml_cuda_ampint_hilo_kernel_info(enum ggml_type, enum ggml_type, int, int *, int *, int *) {
    return false;
}

void ggml_cuda_ampint_hilo_prep_q8(const float *, int64_t, int64_t, int8_t *, float *, float *, cudaStream_t) {
    GGML_ABORT("AmpInt HiLo CUDA kernels require NVIDIA SM >= 8.0");
}

void ggml_cuda_ampint_hilo_mul_mat_raw(enum ggml_type, const void *, int64_t, enum ggml_type, const void *, int64_t,
        const int32_t *, const int8_t *, const float *, const float *, float *, int64_t, int64_t, int64_t, cudaStream_t) {
    GGML_ABORT("AmpInt HiLo CUDA kernels require NVIDIA SM >= 8.0");
}

void ggml_cuda_ampint_hilo_mul_mat_id_raw(enum ggml_type, const void *, int64_t, int64_t, enum ggml_type, const void *,
        int64_t, int64_t, const int32_t *, int64_t, int64_t, const int32_t *, int64_t, int64_t, int64_t, int64_t, int64_t,
        int64_t, const int8_t *, const float *, const float *, float *, int64_t, int64_t, int64_t, void *, cudaStream_t) {
    GGML_ABORT("AmpInt HiLo CUDA kernels require NVIDIA SM >= 8.0");
}

void ggml_cuda_ampint_hilo_mul_mat(ggml_backend_cuda_context &, const ggml_tensor *, const ggml_tensor *, const ggml_tensor *,
        const ggml_tensor *, ggml_tensor *, int32_t, int32_t) {
    GGML_ABORT("AmpInt HiLo CUDA kernels require NVIDIA SM >= 8.0");
}

void ggml_cuda_ampint_hilo_mul_mat_id(ggml_backend_cuda_context &, const ggml_tensor *, const ggml_tensor *, const ggml_tensor *,
        const ggml_tensor *, const ggml_tensor *, ggml_tensor *, int32_t, int32_t) {
    GGML_ABORT("AmpInt HiLo CUDA kernels require NVIDIA SM >= 8.0");
}

void ggml_cuda_op_mul_mat_hilo(ggml_backend_cuda_context &, ggml_tensor *) {
    GGML_ABORT("AmpInt HiLo CUDA kernels require NVIDIA SM >= 8.0");
}

void ggml_cuda_op_mul_mat_hilo_id(ggml_backend_cuda_context &, ggml_tensor *) {
    GGML_ABORT("AmpInt HiLo CUDA kernels require NVIDIA SM >= 8.0");
}

#else // NVIDIA CUDA

namespace amp_hilo {

constexpr int F_AI65NL = 0;
constexpr int F_AIT5V  = 1;
constexpr int F_AIT4V  = 2;
constexpr int F_AIT4   = 3;
constexpr int F_AIT3   = 4;
constexpr int F_AIT2   = 5;

constexpr int AI65_UNIT   = 1696;
constexpr int AI65_D_EVEN = 1664; // even unit: [208 words | d[16]], odd unit: [d[16] | 208 words]
constexpr int AI65_W_ODD  = 32;
constexpr int LUT_BYTES   = 4096;

constexpr int V5_CW_OFF   = 32;   // AIT5V: d[16] | coarse 16 x 32 u32 | fine 16 x 48 u32 (AIT4V: 16 x 32 u32)
constexpr int V5_FW_OFF   = 2080;

template <int F> constexpr __host__ __device__ bool is_aitv() {
    return F == F_AIT5V || F == F_AIT4V;
}
template <int F> constexpr __host__ __device__ float aitv_neg_c() {
    return F == F_AIT5V ? -AIT5V_CENTRE : -AIT4V_CENTRE;
}
template <int F> constexpr __host__ __device__ int blk_bytes() {
    return F == F_AI65NL ? 6784 : F == F_AIT5V ? 5152 : (F == F_AIT4V || F == F_AIT4) ? 4128 : F == F_AIT3 ? 3104 : 2080;
}
template <int F> constexpr __host__ __device__ int ait_kr() {
    return F == F_AIT4 ? 4 : F == F_AIT3 ? 3 : 2;
}
template <int F> constexpr __host__ __device__ uint32_t ait_mul() {
    return F == F_AIT4 ? 0xAA73876Bu : F == F_AIT3 ? 0x87D8D12Du : 0xC3CCD12Du;
}
constexpr __host__ __device__ int cmax(int a, int b) {
    return a > b ? a : b;
}
// vf shared memory: LUT (AI65NL only) + 2-stage block ring
template <int F> constexpr __host__ __device__ int vf_smem() {
    return 2 * blk_bytes<F>() + (F == F_AI65NL ? LUT_BYTES : 0);
}
// t1 shared memory: AI65NL streams its weights straight into registers and keeps only the LUT
template <int F> constexpr __host__ __device__ int t1_smem() {
    return F == F_AI65NL ? LUT_BYTES : 2 * blk_bytes<F>();
}
// ring depth of a t1 body in a BYTES buffer: the lighter tier of a mixed pair uses the other tier's slack
template <int F, int BYTES> constexpr __host__ __device__ int t1_stages() {
    return BYTES / blk_bytes<F>() >= 4 ? 4 : BYTES / blk_bytes<F>() >= 3 ? 3 : 2;
}

static_assert(blk_bytes<F_AI65NL>() == 4 * AI65_UNIT, "AI65NL block");
static_assert(blk_bytes<F_AIT4>() == 32 + 4 * 256 * 4 && blk_bytes<F_AIT3>() == 32 + 4 * 256 * 3 &&
              blk_bytes<F_AIT2>() == 32 + 4 * 256 * 2, "AIT U2_512 block");

__constant__ static const uint32_t c_sign_bits[8] = {
    0x9e3779b9u, 0x7f4a7c15u, 0xf39cc060u, 0x5ced2a1bu,
    0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au
};
__constant__ static const uint32_t c_k0[4] = { AIT5V_K0_0, AIT5V_K0_1, AIT5V_K0_2, AIT5V_K0_3 };
__constant__ static const uint32_t c_k1[4] = { AIT5V_K1_0, AIT5V_K1_1, AIT5V_K1_2, AIT5V_K1_3 };

static __device__ __align__(16) const uint16_t d_ai65_lut[2048] = AI65NL_PAIR_LUT_U16_INIT;

struct hilo_tier {
    const uint8_t * W;
    int64_t slab_bytes;
    int64_t nb02;
    int     slabs;
    int     perm_off;   // packed row index of this tier's row 0 (also the logical row when perm == nullptr)
};

struct hilo_params {
    hilo_tier hi;
    hilo_tier lo;
    int hi_ctas;
    const int32_t * perm;
    int64_t perm_stride;
    const int8_t * Xq;
    const float  * Xd;
    const float  * Xs;
    float * Y;
    int64_t ldy;
    int64_t ldy2;
    int N;
    int K;
    int M_logical;
    // MoE
    const int32_t * ids;
    int64_t ids_nb0;
    int64_t ids_nb1;
    int n_used;
    int ne11;
    int n_expert;
    const int32_t * route_off;   // [n_expert + 2]: routes of expert e at route_list[off[e] .. off[e+1]), e = n_expert: skipped
    const int32_t * route_list;
    const int32_t * route_tiles; // [0] = tile count, then (expert, first, count) per tile of <= 128 routes of one expert
};

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800

static __device__ __forceinline__ uint32_t ptx_prmt(uint32_t a, uint32_t b, uint32_t sel) {
    uint32_t d;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(sel));
    return d;
}

static __device__ __forceinline__ void cp_async_cg16(uint32_t sm_addr, const void * src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(sm_addr), "l"(src) : "memory");
}

static __device__ __forceinline__ void cp_async_ca16(uint32_t sm_addr, const void * src) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" :: "r"(sm_addr), "l"(src) : "memory");
}

static __device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;" ::: "memory");
}

template <int N>
static __device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory");
}

static __device__ __forceinline__ uint32_t ldg_na_u32(const uint32_t * p) {
    uint32_t v;
    asm("ld.global.nc.L1::no_allocate.b32 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
}

static __device__ __forceinline__ uint16_t ldg_na_u16(const uint16_t * p) {
    uint16_t v;
    asm("ld.global.nc.L1::no_allocate.b16 %0, [%1];" : "=h"(v) : "l"(p));
    return v;
}

static __device__ __forceinline__ int dp4a_u8s8(uint32_t a_u8, uint32_t b_s8, int acc) {
    int out;
    asm("dp4a.u32.s32 %0, %1, %2, %3;" : "=r"(out) : "r"(a_u8), "r"(b_s8), "r"(acc));
    return out;
}

static __device__ __forceinline__ int dp4a_s8s8(uint32_t a, uint32_t b, int acc) {
    return __dp4a((int) a, (int) b, acc);
}

template <bool U8>
static __device__ __forceinline__ void mma_k32(int (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    if constexpr (U8) {
        asm volatile(
            "mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
            : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
            : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
    } else {
        asm volatile(
            "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
            : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
            : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
    }
}

// cooperative 16 B cp.async copy of BYTES (multiple of 16) from global to shared memory
template <int BYTES, int NTHREADS>
static __device__ __forceinline__ void stage_cg(uint8_t * dst, const uint8_t * src, int tid) {
    const uint32_t base = (uint32_t) __cvta_generic_to_shared(dst);
#pragma unroll
    for (int i = tid; i < BYTES / 16; i += NTHREADS) {
        cp_async_cg16(base + (uint32_t) (i * 16), src + (size_t) i * 16u);
    }
}

// S-stage t1 block ring, one cp.async group per block (empty groups past the end keep the wait count uniform)
template <int BLK, int S>
static __device__ __forceinline__ void ring_prologue(uint8_t * ring, const uint8_t * slab, int n_blk, int tid) {
#pragma unroll
    for (int s = 0; s < S - 1; ++s) {
        if (s < n_blk) {
            stage_cg<BLK, 128>(ring + s * BLK, slab + (int64_t) s * BLK, tid);
        }
        cp_async_commit();
    }
}

// buffer of block blk (in slot); issues block blk + S - 1 into the slot every warp finished with at blk - 1
template <int BLK, int S>
static __device__ __forceinline__ const uint8_t * ring_next(
        uint8_t * ring, const uint8_t * slab, int n_blk, int blk, int & slot, int tid) {
    cp_async_wait<S - 2>();
    __syncthreads();
    int ws = slot + S - 1;
    ws -= ws >= S ? S : 0;
    if (blk + S - 1 < n_blk) {
        stage_cg<BLK, 128>(ring + ws * BLK, slab + (int64_t) (blk + S - 1) * BLK, tid);
    }
    cp_async_commit();
    const uint8_t * cur = ring + slot * BLK;
    slot = slot + 1 == S ? 0 : slot + 1;
    return cur;
}

template <int NTHREADS>
static __device__ __forceinline__ void stage_lut(uint16_t * s_lut, int tid) {
    const uint32_t base = (uint32_t) __cvta_generic_to_shared(s_lut);
#pragma unroll
    for (int i = tid; i < LUT_BYTES / 16; i += NTHREADS) {
        cp_async_ca16(base + (uint32_t) (i * 16), reinterpret_cast<const uint8_t *>(d_ai65_lut) + (size_t) i * 16u);
    }
}

// ---- AIT5V decode (F_BITS = 3, native u8) ----

static __device__ __forceinline__ uint32_t v5_q4(
        uint32_t w_prev, uint32_t w_cur, uint32_t lane_perm, uint32_t k0, uint32_t k1, uint32_t fine_sh3) {
    const uint32_t st = ptx_prmt(w_prev, w_cur, lane_perm);
    const uint32_t a  = st * k0;
    const uint32_t b  = st * k1;
    const uint32_t qa = a - 15u * ((a >> 4) & 0x0F0F0F0Fu);
    const uint32_t qb = b - 15u * ((b >> 4) & 0x0F0F0F0Fu);
    return (qa + qb) * 3u + fine_sh3;
}

static __device__ __forceinline__ void v5_fine_pair(
        uint32_t p0, uint32_t p1, uint32_t p2, int t, uint32_t & f_lo_sh3, uint32_t & f_hi_sh3) {
    const int sh2 = t << 1;
    f_lo_sh3 = (((p0 >> sh2) & 0x03030303u) << 3) | (((p2 >> t) & 0x01010101u) << 5);
    f_hi_sh3 = (((p1 >> sh2) & 0x03030303u) << 3) | (((p2 >> (t + 4)) & 0x01010101u) << 5);
}

static __device__ __forceinline__ void v4_fine_pair(
        uint32_t p0, uint32_t p1, int t, uint32_t & f_lo_sh4, uint32_t & f_hi_sh4) {
    const int sh2 = t << 1;
    f_lo_sh4 = ((p0 >> sh2) & 0x03030303u) << 4;
    f_hi_sh4 = ((p1 >> sh2) & 0x03030303u) << 4;
}

// ---- AIT k (1MAD trellis) levels: ((bytesum(state * MULT) + 2) >> 2) - 128 as s8 ----

template <int KR, uint32_t MULT>
static __device__ __forceinline__ uint32_t levels4_kr(const uint32_t f) {
    const uint32_t s0 = (f >> (3 * KR)) & 0xFFFFu;
    const uint32_t s1 = (f >> (2 * KR)) & 0xFFFFu;
    const uint32_t s2 = (f >> KR) & 0xFFFFu;
    const uint32_t s3 = f & 0xFFFFu;
    constexpr uint32_t C = 128u - 32768u;
    const uint32_t r0 = __dp4a(s0 * MULT, 0x40404040u, C);
    const uint32_t r1 = __dp4a(s1 * MULT, 0x40404040u, C);
    const uint32_t r2 = __dp4a(s2 * MULT, 0x40404040u, C);
    const uint32_t r3 = __dp4a(s3 * MULT, 0x40404040u, C);
    return __byte_perm(__byte_perm(r0, r1, 0x0051), __byte_perm(r2, r3, 0x0051), 0x5410);
}

// rate 2: the 8 levels of one tile row from the 32-bit window ending at its last symbol
template <uint32_t MULT>
static __device__ __forceinline__ void levels8_k2(const uint32_t f, uint32_t & lo, uint32_t & hi) {
    const uint32_t v = f >> 2, w = f >> 4, x = f >> 6;
    const uint32_t s0 = __byte_perm(x, 0u, 0x4421), s1 = __byte_perm(w, 0u, 0x4421);
    const uint32_t s2 = __byte_perm(v, 0u, 0x4421), s3 = __byte_perm(f, 0u, 0x4421);
    const uint32_t s4 = x & 0xFFFFu, s5 = w & 0xFFFFu, s6 = v & 0xFFFFu, s7 = f & 0xFFFFu;
    constexpr uint32_t C = 128u - 32768u;
    const uint32_t r0 = __dp4a(s0 * MULT, 0x40404040u, C);
    const uint32_t r1 = __dp4a(s1 * MULT, 0x40404040u, C);
    const uint32_t r2 = __dp4a(s2 * MULT, 0x40404040u, C);
    const uint32_t r3 = __dp4a(s3 * MULT, 0x40404040u, C);
    const uint32_t r4 = __dp4a(s4 * MULT, 0x40404040u, C);
    const uint32_t r5 = __dp4a(s5 * MULT, 0x40404040u, C);
    const uint32_t r6 = __dp4a(s6 * MULT, 0x40404040u, C);
    const uint32_t r7 = __dp4a(s7 * MULT, 0x40404040u, C);
    lo = __byte_perm(__byte_perm(r0, r1, 0x0051), __byte_perm(r2, r3, 0x0051), 0x5410);
    hi = __byte_perm(__byte_perm(r4, r5, 0x0051), __byte_perm(r6, r7, 0x0051), 0x5410);
}

// Window of symbols 8R + 4h .. 8R + 4h + 3 of a rate-KR tile (MSB-first, tail-biting over 128 KR bits): the 32 stream
// bits ending at the last of them = words w0 (high part) and w1 at bit offset sh.
struct tile_win {
    int w0, w1, sh;
};

template <int KR>
static __device__ __forceinline__ tile_win make_win(int R, int h) {
    int s = KR * (8 * R + 4 * h + 4) - 32;
    s += s < 0 ? 128 * KR : 0;
    tile_win r;
    r.w0 = s >> 5;
    r.sh = s & 31;
    r.w1 = r.w0 + 1 == 4 * KR ? 0 : r.w0 + 1;
    return r;
}

static __device__ __forceinline__ uint32_t win_fetch(const uint32_t * tw, const tile_win & w) {
    return __funnelshift_l(tw[w.w1], tw[w.w0], w.sh);
}

// ---- AI65NL: 4 s8 weights from 26 code bits (two 13-bit pair codes, LSB-first) ----

static __device__ __forceinline__ uint32_t ai65_quad(const uint32_t bits26, const uint16_t * __restrict__ s_lut) {
    const uint32_t p01   = (uint32_t) s_lut[bits26 & 0x7FFu];
    const uint32_t p23   = (uint32_t) s_lut[(bits26 >> 13) & 0x7FFu];
    const uint32_t p0123 = __byte_perm(p01, p23, 0x5410u);
    const uint32_t s4    = ((bits26 >> 11) & 0x3u) | ((bits26 >> 22) & 0xCu);
    const uint32_t add4  = (s4 * 0x00204081u) & 0x01010101u;
    return (p0123 ^ (add4 * 255u)) + add4;
}

// code bits of quad Q (0..15) of one row half: wr = word 0 of the row (words strided by 16 rows)
static __device__ __forceinline__ uint32_t ai65_bits(const uint32_t * wr, int Q) {
    const int bit = Q * 26;
    const int wi  = bit >> 5;
    const uint32_t lo = wr[wi * 16];
    const uint32_t hi = wr[min(wi + 1, 12) * 16];
    return __funnelshift_r(lo, hi, bit & 31);
}

// =================================================================================================================
// N = 1 slab bodies (128 threads). Return the warp's partial of row (lane & 15), valid in lanes 0..15.
// AIT bodies: S-stage ring in shared memory. AI65NL: each warp streams its 128-K unit straight into registers
// (lane = (half h, row m), 13 words strided by 16 rows, one block of software prefetch), only the LUT is shared.
// =================================================================================================================

// 13 code words + FP16 scale of the warp's unit: wp = word 0 of (h, m), dp = d[m]
static __device__ __forceinline__ void ai65_ldg_unit(
        const uint32_t * __restrict__ wp, const uint16_t * __restrict__ dp, uint32_t (&w)[13], uint16_t & d) {
    d = ldg_na_u16(dp);
#pragma unroll
    for (int i = 0; i < 13; ++i) {
        w[i] = ldg_na_u32(wp + i * 16);
    }
}

static __device__ __forceinline__ float ai65_t1_dot(
        const uint32_t (&w)[13], uint16_t d_bits, const int8_t * __restrict__ xq_u, float xd,
        const uint16_t * __restrict__ s_lut, float acc) {
    const uint4 * xp = reinterpret_cast<const uint4 *>(xq_u);
    const uint4 x0 = __ldg(xp + 0), x1 = __ldg(xp + 1), x2 = __ldg(xp + 2), x3 = __ldg(xp + 3);
    const uint32_t xv[16] = { x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w,
                              x2.x, x2.y, x2.z, x2.w, x3.x, x3.y, x3.z, x3.w };
    int ai = 0;
#pragma unroll
    for (int q = 0; q < 16; ++q) {
        const int bit = q * 26;
        const int wi  = bit >> 5;
        const uint32_t b26 = __funnelshift_r(w[wi], w[min(wi + 1, 12)], bit & 31);
        ai = dp4a_s8s8(ai65_quad(b26, s_lut), xv[q], ai);
    }
    return fmaf((float) ai, __half2float(__ushort_as_half(d_bits)) * xd, acc);
}

template <int F, int SMEM>
static __device__ __forceinline__ float t1_body(
        const uint8_t * __restrict__ slab, int n_blk,
        const int8_t * __restrict__ xq, const float * __restrict__ xd, const float * __restrict__ xs,
        uint8_t * __restrict__ smem, int tid) {
    constexpr int BLK = blk_bytes<F>();
    const int warp = tid >> 5;
    const int lane = tid & 31;
    float acc = 0.0f;

    if constexpr (is_aitv<F>()) {
        constexpr int S = t1_stages<F, SMEM>();
        constexpr int FW_STRIDE = F == F_AIT5V ? 48 : 32;
        constexpr int FW_GRP    = F == F_AIT5V ? 3 : 2;
        const int row  = lane & 15;
        const int half = lane >> 4;
        uint8_t * ring = smem;
        const uint32_t k0_0 = c_k0[0], k0_1 = c_k0[1], k0_2 = c_k0[2], k0_3 = c_k0[3];
        const uint32_t k1_0 = c_k1[0], k1_1 = c_k1[1], k1_2 = c_k1[2], k1_3 = c_k1[3];
        const int g_base = half * 8 + warp * 2;

        ring_prologue<BLK, S>(ring, slab, n_blk, tid);
        int slot = 0;
        for (int blk = 0; blk < n_blk; ++blk) {
            const uint8_t  * cur  = ring_next<BLK, S>(ring, slab, n_blk, blk, slot, tid);
            const uint32_t * cw   = reinterpret_cast<const uint32_t *>(cur + V5_CW_OFF) + row * 32;
            const uint32_t * fw   = reinterpret_cast<const uint32_t *>(cur + V5_FW_OFF) + row * FW_STRIDE;
            const uint32_t * xq_h = reinterpret_cast<const uint32_t *>(xq + blk * 512 + half * 256);

            int dp0 = 0, dp1 = 0;
            uint32_t w_prev = cw[(g_base * 2 - 1) & 31];
#pragma unroll
            for (int j_loc = 0; j_loc < 2; ++j_loc) {
                const int j   = warp * 2 + j_loc;
                const int grp = g_base + j_loc;
                const uint32_t w0 = cw[grp * 2 + 0];
                const uint32_t w1 = cw[grp * 2 + 1];
                const uint32_t p0 = fw[grp * FW_GRP + 0];
                const uint32_t p1 = fw[grp * FW_GRP + 1];
                const uint32_t p2 = F == F_AIT5V ? fw[grp * FW_GRP + 2] : 0u;
                const uint4 xv0 = __ldg(reinterpret_cast<const uint4 *>(xq_h + j * 8 + 0));
                const uint4 xv1 = __ldg(reinterpret_cast<const uint4 *>(xq_h + j * 8 + 4));
                uint32_t fl, fh;
                if constexpr (F == F_AIT5V) { v5_fine_pair(p0, p1, p2, 0, fl, fh); } else { v4_fine_pair(p0, p1, 0, fl, fh); }
                dp0 = dp4a_u8s8(v5_q4(w_prev, w0, 0x1234u, k0_0, k1_0, fl), xv0.x, dp0);
                dp1 = dp4a_u8s8(v5_q4(w0,     w1, 0x1234u, k0_0, k1_0, fh), xv1.x, dp1);
                if constexpr (F == F_AIT5V) { v5_fine_pair(p0, p1, p2, 1, fl, fh); } else { v4_fine_pair(p0, p1, 1, fl, fh); }
                dp0 = dp4a_u8s8(v5_q4(w_prev, w0, 0x2345u, k0_1, k1_1, fl), xv0.y, dp0);
                dp1 = dp4a_u8s8(v5_q4(w0,     w1, 0x2345u, k0_1, k1_1, fh), xv1.y, dp1);
                if constexpr (F == F_AIT5V) { v5_fine_pair(p0, p1, p2, 2, fl, fh); } else { v4_fine_pair(p0, p1, 2, fl, fh); }
                dp0 = dp4a_u8s8(v5_q4(w_prev, w0, 0x3456u, k0_2, k1_2, fl), xv0.z, dp0);
                dp1 = dp4a_u8s8(v5_q4(w0,     w1, 0x3456u, k0_2, k1_2, fh), xv1.z, dp1);
                if constexpr (F == F_AIT5V) { v5_fine_pair(p0, p1, p2, 3, fl, fh); } else { v4_fine_pair(p0, p1, 3, fl, fh); }
                dp0 = dp4a_u8s8(v5_q4(w_prev, w0, 0x4567u, k0_3, k1_3, fl), xv0.w, dp0);
                dp1 = dp4a_u8s8(v5_q4(w0,     w1, 0x4567u, k0_3, k1_3, fh), xv1.w, dp1);
                w_prev = w1;
            }
            const int h_idx    = blk * 2 + half;
            const float c_corr = (warp == 0) ? (__ldg(xs + h_idx) * aitv_neg_c<F>()) : 0.0f;
            const float part   = fmaf((float) (dp0 + dp1), __ldg(xd + h_idx), c_corr);
            const float other  = __shfl_xor_sync(0xFFFFFFFFu, part, 16);
            if (half == 0) {
                const __half * sd = reinterpret_cast<const __half *>(cur);
                acc = fmaf(__half2float(sd[row]), part + other, acc);
            }
        }
        return acc;
    } else if constexpr (F == F_AI65NL) {
        constexpr int64_t W_BLK = BLK / 4;   // words per block
        constexpr int64_t D_BLK = BLK / 2;   // halves per block
        const int h = lane >> 4;
        const int m = lane & 15;
        const int odd = warp & 1;
        uint16_t * s_lut = reinterpret_cast<uint16_t *>(smem);
        const uint8_t  * unit = slab + warp * AI65_UNIT;
        const uint32_t * wp   = reinterpret_cast<const uint32_t *>(unit + (odd ? AI65_W_ODD : 0)) + h * 208 + m;
        const uint16_t * dp   = reinterpret_cast<const uint16_t *>(unit + (odd ? 0 : AI65_D_EVEN)) + m;
        const int8_t   * xq_u = xq + warp * 128 + h * 64;
        const float    * xd_u = xd + (warp >> 1);
        (void) xs;

        uint32_t wa[13], wb[13];
        uint16_t da = 0, db = 0;
        if (n_blk > 0) {
            ai65_ldg_unit(wp, dp, wa, da);
        }
        stage_lut<128>(s_lut, tid);
        cp_async_commit();
        cp_async_wait<0>();
        __syncthreads();

        for (int blk = 0; blk < n_blk; blk += 2) {
            const bool has_b = blk + 1 < n_blk;
            if (has_b) {
                ai65_ldg_unit(wp + (blk + 1) * W_BLK, dp + (blk + 1) * D_BLK, wb, db);
            }
            acc = ai65_t1_dot(wa, da, xq_u + blk * 512, __ldg(xd_u + blk * 2), s_lut, acc);
            if (has_b) {
                if (blk + 2 < n_blk) {
                    ai65_ldg_unit(wp + (blk + 2) * W_BLK, dp + (blk + 2) * D_BLK, wa, da);
                }
                acc = ai65_t1_dot(wb, db, xq_u + (blk + 1) * 512, __ldg(xd_u + (blk + 1) * 2), s_lut, acc);
            }
        }
        acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 16);
        return acc;
    } else {
        constexpr int S       = t1_stages<F, SMEM>();
        constexpr int KR      = ait_kr<F>();
        constexpr uint32_t MU = ait_mul<F>();
        constexpr int CHB     = 256 * KR;   // bytes of one 128-K chunk (16 tiles)
        constexpr int TW      = 4 * KR;     // words per tile
        const int row = lane & 15;
        const int par = lane >> 4;
        const tile_win wa = make_win<KR>(row, KR == 2 ? 1 : 0);
        const tile_win wb = make_win<KR>(row, 1);
        uint8_t * ring = smem;
        (void) xs;

        ring_prologue<BLK, S>(ring, slab, n_blk, tid);
        int slot = 0;
        for (int blk = 0; blk < n_blk; ++blk) {
            const uint8_t  * cur = ring_next<BLK, S>(ring, slab, n_blk, blk, slot, tid);
            const float d = __half2float(reinterpret_cast<const __half *>(cur)[row]);
            const uint32_t * ch = reinterpret_cast<const uint32_t *>(cur + 32 + warp * CHB);
            const uint32_t * xw = reinterpret_cast<const uint32_t *>(xq + blk * 512 + warp * 128);
            int dp = 0;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int ct = 2 * i + par;
                const uint32_t * tw = ch + ct * TW;
                const uint2 xv = __ldg(reinterpret_cast<const uint2 *>(xw + 2 * ct));
                uint32_t lo, hi;
                if constexpr (KR == 2) {
                    levels8_k2<MU>(win_fetch(tw, wa), lo, hi);
                } else {
                    lo = levels4_kr<KR, MU>(win_fetch(tw, wa));
                    hi = levels4_kr<KR, MU>(win_fetch(tw, wb));
                }
                dp = dp4a_s8s8(lo, xv.x, dp);
                dp = dp4a_s8s8(hi, xv.y, dp);
            }
            acc = fmaf((float) dp, d * __ldg(xd + blk * 2 + (warp >> 1)), acc);
        }
        acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 16);
        return acc;
    }
}

// =================================================================================================================
// N = 2..16 slab bodies (128 threads, m16n8k32 IMMA). xr_b[nt] = Xq row of B column (nt * 8 + g), xr_c[nt][i] = Xq row
// of C column (nt * 8 + 2t + i), -1 = no column. acc[nt][0..3] = rows g / g + 8, columns 2t / 2t + 1 (warp partial).
// =================================================================================================================

template <int NT>
static __device__ __forceinline__ void load_b(
        const int8_t * __restrict__ Xq, const int (&xr_b)[NT], int nt, int64_t K, int k_off, int t,
        uint32_t & b0, uint32_t & b1) {
    b0 = 0u;
    b1 = 0u;
    if (xr_b[nt] >= 0) {
        const uint32_t * xp = reinterpret_cast<const uint32_t *>(Xq + (int64_t) xr_b[nt] * K + k_off);
        b0 = __ldg(xp + t);
        b1 = __ldg(xp + 4 + t);
    }
}

template <int F, int NT>
static __device__ __forceinline__ void vf_body(
        const uint8_t * __restrict__ slab, int n_blk, int K,
        const int8_t * __restrict__ Xq, const float * __restrict__ Xd, const float * __restrict__ Xs,
        const int (&xr_b)[NT], const int (&xr_c)[NT][2],
        uint8_t * __restrict__ smem, int tid, float (&acc)[NT][4]) {
    constexpr int BLK = blk_bytes<F>();
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;
    const int n_h256 = K >> 8;

#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        acc[nt][0] = 0.0f; acc[nt][1] = 0.0f; acc[nt][2] = 0.0f; acc[nt][3] = 0.0f;
    }

    uint8_t  * ring  = smem + (F == F_AI65NL ? LUT_BYTES : 0);
    uint16_t * s_lut = reinterpret_cast<uint16_t *>(smem);
    if constexpr (F == F_AI65NL) {
        stage_lut<128>(s_lut, tid);
    }
    stage_cg<BLK, 128>(ring, slab, tid);
    cp_async_commit();

    // per-lane constants
    const int h256 = warp >> 1;
    const int sub  = warp & 1;
    uint32_t k0_t = 0, k1_t = 0, perm_t = 0;
    if constexpr (is_aitv<F>()) {
        k0_t   = c_k0[t];
        k1_t   = c_k1[t];
        perm_t = 0x1234u + 0x1111u * (uint32_t) t;
    }
    constexpr int KR = ait_kr<F>();
    tile_win wa = {0, 0, 0}, wb = {0, 0, 0};
    if constexpr (F >= F_AIT4) {
        wa = make_win<KR>(g,     t & 1);
        wb = make_win<KR>(g + 8, t & 1);
    }

    for (int blk = 0; blk < n_blk; ++blk) {
        const int st = blk & 1;
        cp_async_wait<0>();
        __syncthreads();
        if (blk + 1 < n_blk) {
            stage_cg<BLK, 128>(ring + (st ^ 1) * BLK, slab + (int64_t) (blk + 1) * BLK, tid);
            cp_async_commit();
        }
        const uint8_t * cur = ring + st * BLK;

        int c_int[NT][4];
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            c_int[nt][0] = 0; c_int[nt][1] = 0; c_int[nt][2] = 0; c_int[nt][3] = 0;
        }
        float d_lo, d_hi;

        if constexpr (is_aitv<F>()) {
            constexpr int FW_STRIDE = F == F_AIT5V ? 48 : 32;
            constexpr int FW_GRP    = F == F_AIT5V ? 3 : 2;
            const __half   * sd  = reinterpret_cast<const __half *>(cur);
            const uint32_t * cw0 = reinterpret_cast<const uint32_t *>(cur + V5_CW_OFF) + g * 32;
            const uint32_t * cw1 = cw0 + 8 * 32;
            const uint32_t * fw0 = reinterpret_cast<const uint32_t *>(cur + V5_FW_OFF) + g * FW_STRIDE;
            const uint32_t * fw1 = fw0 + 8 * FW_STRIDE;
            d_lo = __half2float(sd[g]);
            d_hi = __half2float(sd[g + 8]);
            const int g_base = h256 * 8 + sub * 4;
            uint32_t wp0 = cw0[(g_base * 2 - 1) & 31];
            uint32_t wp1 = cw1[(g_base * 2 - 1) & 31];
#pragma unroll 2
            for (int j_loc = 0; j_loc < 4; ++j_loc) {
                const int grp = g_base + j_loc;
                const uint32_t w0_a = cw0[grp * 2 + 0], w0_b = cw0[grp * 2 + 1];
                const uint32_t w1_a = cw1[grp * 2 + 0], w1_b = cw1[grp * 2 + 1];
                uint32_t f0_lo, f0_hi, f1_lo, f1_hi;
                if constexpr (F == F_AIT5V) {
                    v5_fine_pair(fw0[grp * 3 + 0], fw0[grp * 3 + 1], fw0[grp * 3 + 2], t, f0_lo, f0_hi);
                    v5_fine_pair(fw1[grp * 3 + 0], fw1[grp * 3 + 1], fw1[grp * 3 + 2], t, f1_lo, f1_hi);
                } else {
                    v4_fine_pair(fw0[grp * FW_GRP + 0], fw0[grp * FW_GRP + 1], t, f0_lo, f0_hi);
                    v4_fine_pair(fw1[grp * FW_GRP + 0], fw1[grp * FW_GRP + 1], t, f1_lo, f1_hi);
                }
                uint32_t a[4];
                a[0] = v5_q4(wp0,  w0_a, perm_t, k0_t, k1_t, f0_lo);
                a[1] = v5_q4(wp1,  w1_a, perm_t, k0_t, k1_t, f1_lo);
                a[2] = v5_q4(w0_a, w0_b, perm_t, k0_t, k1_t, f0_hi);
                a[3] = v5_q4(w1_a, w1_b, perm_t, k0_t, k1_t, f1_hi);
                wp0 = w0_b;
                wp1 = w1_b;
                const int k_off = blk * 512 + grp * 32;
#pragma unroll
                for (int nt = 0; nt < NT; ++nt) {
                    uint32_t b0, b1;
                    load_b<NT>(Xq, xr_b, nt, K, k_off, t, b0, b1);
                    mma_k32<true>(c_int[nt], a, b0, b1);
                }
            }
        } else if constexpr (F == F_AI65NL) {
            const int odd = warp & 1;
            const uint8_t  * unit  = cur + warp * AI65_UNIT;
            const uint32_t * wbase = reinterpret_cast<const uint32_t *>(unit + (odd ? AI65_W_ODD : 0));
            const __half   * sd    = reinterpret_cast<const __half *>(unit + (odd ? 0 : AI65_D_EVEN));
            d_lo = __half2float(sd[g]);
            d_hi = __half2float(sd[g + 8]);
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const uint32_t * wr_lo = wbase + h * 208 + g;
                const uint32_t * wr_hi = wr_lo + 8;
#pragma unroll
                for (int s = 0; s < 2; ++s) {
                    const int qa = s * 8 + t;
                    const int qb = qa + 4;
                    uint32_t a[4];
                    a[0] = ai65_quad(ai65_bits(wr_lo, qa), s_lut);
                    a[1] = ai65_quad(ai65_bits(wr_hi, qa), s_lut);
                    a[2] = ai65_quad(ai65_bits(wr_lo, qb), s_lut);
                    a[3] = ai65_quad(ai65_bits(wr_hi, qb), s_lut);
                    const int k_off = blk * 512 + warp * 128 + h * 64 + s * 32;
#pragma unroll
                    for (int nt = 0; nt < NT; ++nt) {
                        uint32_t b0, b1;
                        load_b<NT>(Xq, xr_b, nt, K, k_off, t, b0, b1);
                        mma_k32<false>(c_int[nt], a, b0, b1);
                    }
                }
            }
        } else {
            constexpr uint32_t MU = ait_mul<F>();
            constexpr int CHB = 256 * KR;
            constexpr int TW  = 4 * KR;
            const __half   * sd = reinterpret_cast<const __half *>(cur);
            const uint32_t * ch = reinterpret_cast<const uint32_t *>(cur + 32 + warp * CHB);
            d_lo = __half2float(sd[g]);
            d_hi = __half2float(sd[g + 8]);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint32_t * ta = ch + (4 * j + (t >> 1)) * TW;
                const uint32_t * tb = ta + 2 * TW;
                uint32_t a[4];
                a[0] = levels4_kr<KR, MU>(win_fetch(ta, wa));
                a[1] = levels4_kr<KR, MU>(win_fetch(ta, wb));
                a[2] = levels4_kr<KR, MU>(win_fetch(tb, wa));
                a[3] = levels4_kr<KR, MU>(win_fetch(tb, wb));
                const int k_off = blk * 512 + warp * 128 + j * 32;
#pragma unroll
                for (int nt = 0; nt < NT; ++nt) {
                    uint32_t b0, b1;
                    load_b<NT>(Xq, xr_b, nt, K, k_off, t, b0, b1);
                    mma_k32<false>(c_int[nt], a, b0, b1);
                }
            }
        }

        // flush this block's integer sums: AIT5V per H256 half (h256 of this warp), others per 128-K chunk of this warp
        const int h_idx = blk * 2 + h256;
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int xr = xr_c[nt][i];
                if (xr >= 0) {
                    const float xdv = __ldg(Xd + (int64_t) xr * n_h256 + h_idx);
                    if constexpr (is_aitv<F>()) {
                        const float cc = (sub == 0) ? (__ldg(Xs + (int64_t) xr * n_h256 + h_idx) * aitv_neg_c<F>()) : 0.0f;
                        acc[nt][i]     = fmaf(d_lo, fmaf((float) c_int[nt][i],     xdv, cc), acc[nt][i]);
                        acc[nt][i + 2] = fmaf(d_hi, fmaf((float) c_int[nt][i + 2], xdv, cc), acc[nt][i + 2]);
                    } else {
                        acc[nt][i]     = fmaf(d_lo, (float) c_int[nt][i]     * xdv, acc[nt][i]);
                        acc[nt][i + 2] = fmaf(d_hi, (float) c_int[nt][i + 2] * xdv, acc[nt][i + 2]);
                    }
                }
            }
        }
    }
}

// =================================================================================================================
// N > 16 tile body: BM = 64 (4 slabs) x BN = 128 x BK = 64, 256 threads (8 warps = 2 x 4), cooperative weight decode
// into s_A, double-buffered cp.async activations in s_B.
// =================================================================================================================

template <int F>
static __device__ __forceinline__ void pf_decode_w(
        const uint8_t * __restrict__ W, int64_t slab_bytes, int slab0, int slabs, int blk, int ck, int tid,
        uint32_t (*s_A)[20], const uint16_t * __restrict__ s_lut) {
    constexpr int BLK = blk_bytes<F>();
    if constexpr (is_aitv<F>()) {
        constexpr int FW_STRIDE = F == F_AIT5V ? 48 : 32;
        constexpr int FW_GRP    = F == F_AIT5V ? 3 : 2;
        const int step_loc = tid & 15;
        const int j_sub    = step_loc >> 3;
        const int m8       = step_loc & 7;
        const int t4       = m8 & 3;
        const int hi_half  = m8 >> 2;
        const int grp      = ck * 2 + j_sub;
        const int w_idx    = grp * 2 + hi_half;
        const int wp_idx   = (w_idx - 1) & 31;
        const uint32_t k0  = c_k0[t4];
        const uint32_t k1  = c_k1[t4];
        const uint32_t prm = 0x1234u + 0x1111u * (uint32_t) t4;
        const int sr       = (tid >> 4) & 15;
#pragma unroll
        for (int s_idx = 0; s_idx < 4; ++s_idx) {
            const int sc = min(slab0 + s_idx, slabs - 1);
            const uint8_t  * bp = W + (int64_t) sc * slab_bytes + (int64_t) blk * BLK;
            const uint32_t * cw = reinterpret_cast<const uint32_t *>(bp + V5_CW_OFF) + sr * 32;
            const uint32_t * fw = reinterpret_cast<const uint32_t *>(bp + V5_FW_OFF) + sr * FW_STRIDE + grp * FW_GRP;
            const uint32_t w_cur = __ldg(cw + w_idx);
            const uint32_t w_prv = __ldg(cw + wp_idx);
            const uint32_t lo_w  = __ldg(fw + hi_half);
            uint32_t f_term;
            if constexpr (F == F_AIT5V) {
                const uint32_t p2 = __ldg(fw + 2);
                f_term = (((lo_w >> (t4 << 1)) & 0x03030303u) << 3) | (((p2 >> m8) & 0x01010101u) << 5);
            } else {
                f_term = ((lo_w >> (t4 << 1)) & 0x03030303u) << 4;
            }
            s_A[s_idx * 16 + sr][step_loc] = v5_q4(w_prv, w_cur, prm, k0, k1, f_term);
        }
    } else if constexpr (F == F_AI65NL) {
        const int sr  = tid & 15;
        const int Q   = tid >> 4;
        const int u   = ck >> 1;
        const int hh  = ck & 1;
        const int bit = Q * 26;
        const int wi  = bit >> 5;
        const int wj  = min(wi + 1, 12);
        const int64_t w_off = (int64_t) blk * BLK + u * AI65_UNIT + ((u & 1) ? AI65_W_ODD : 0);
#pragma unroll
        for (int s_idx = 0; s_idx < 4; ++s_idx) {
            const int sc = min(slab0 + s_idx, slabs - 1);
            const uint32_t * wr = reinterpret_cast<const uint32_t *>(W + (int64_t) sc * slab_bytes + w_off) + hh * 208 + sr;
            const uint32_t lo = __ldg(wr + wi * 16);
            const uint32_t hi = __ldg(wr + wj * 16);
            s_A[s_idx * 16 + sr][Q] = ai65_quad(__funnelshift_r(lo, hi, bit & 31), s_lut);
        }
    } else {
        constexpr int KR      = ait_kr<F>();
        constexpr uint32_t MU = ait_mul<F>();
        constexpr int CHB     = 256 * KR;
        constexpr int TW      = 4 * KR;
        const int sr   = tid & 15;
        const int wd   = tid >> 4;
        const int tile = (ck & 1) * 8 + (wd >> 1);
        const tile_win w = make_win<KR>(sr, wd & 1);
        const int64_t t_off = (int64_t) blk * BLK + 32 + (ck >> 1) * CHB + tile * TW * 4;
#pragma unroll
        for (int s_idx = 0; s_idx < 4; ++s_idx) {
            const int sc = min(slab0 + s_idx, slabs - 1);
            const uint32_t * tw = reinterpret_cast<const uint32_t *>(W + (int64_t) sc * slab_bytes + t_off);
            const uint32_t f = __funnelshift_l(__ldg(tw + w.w1), __ldg(tw + w.w0), w.sh);
            s_A[s_idx * 16 + sr][wd] = levels4_kr<KR, MU>(f);
        }
    }
}

// Loop nest blk (512 K) -> u (scale / integer-flush unit: one H256 half, or one 128-K AI65NL unit) -> BK = 64 step.
// The unit's 64 row scales are loaded into a register before the step loop and stored to s_D after the first step's
// barrier, when every warp has finished the previous unit's flush; they are read after that step's second barrier.
// MOE: columns map through s_xrow / s_yoff (routes of one expert), else column c is Xq row / Y column col0 + c.
template <int F, bool MOE>
static __device__ __forceinline__ void pf_body(
        const hilo_params & p, const uint8_t * __restrict__ W, int64_t slab_bytes, int slabs, int perm_off, int cta, int col0,
        const int32_t * __restrict__ perm, const int * s_xrow, const int64_t * s_yoff,
        uint32_t (*s_A)[20], uint32_t (*s_B)[128][20], float * s_D, int * s_perm, uint16_t * s_lut) {
    constexpr int NTILES = 4;
    constexpr int BLK    = blk_bytes<F>();
    constexpr int NU     = F == F_AI65NL ? 4 : 2;   // units per 512-K block
    constexpr int CKU    = 8 / NU;                  // BK = 64 steps per unit
    constexpr bool U8    = is_aitv<F>();

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm   = warp >> 2;
    const int wn   = warp & 3;
    const int g    = lane >> 2;
    const int t    = lane & 3;

    const int K        = p.K;
    const int slab0    = cta * 4;
    const int col_base = wn * 32;
    const int m_base   = wm * 32;
    const int n_blk    = K >> 9;
    const int n_h256   = K >> 8;
    const int8_t * __restrict__ Xq = p.Xq;
    const int n_cols = p.N - col0;

    auto xrow = [&](int c) -> int {
        if constexpr (MOE) {
            return s_xrow[c];
        } else {
            return c < n_cols ? col0 + c : -1;
        }
    };

    if (tid < 64) {
        const int sl = slab0 + (tid >> 4);
        const int pk = perm_off + sl * 16 + (tid & 15);
        s_perm[tid] = sl < slabs ? (perm ? __ldg(perm + pk) : pk) : -1;
    }
    if constexpr (F == F_AI65NL) {
        stage_lut<256>(s_lut, tid);
        cp_async_commit();
        cp_async_wait<0>();
        __syncthreads();
    }

    // row scales of this thread's s_D entry (tid & 63)
    const __half * d_src = reinterpret_cast<const __half *>(
        W + (int64_t) min(slab0 + ((tid >> 4) & 3), slabs - 1) * slab_bytes) + (tid & 15);

    float acc[2][NTILES][4];
#pragma unroll
    for (int ms = 0; ms < 2; ++ms) {
#pragma unroll
        for (int nt = 0; nt < NTILES; ++nt) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                acc[ms][nt][i] = 0.0f;
            }
        }
    }

    auto load_xq_bk64 = [&](int buf, int k_off) {
        const int tok_a = tid >> 2;
        const int u4_i  = tid & 3;
        const int tok_b = tok_a + 64;
        const int gt_a  = xrow(tok_a);
        const int gt_b  = xrow(tok_b);
        if (gt_a >= 0) {
            cp_async_cg16((uint32_t) __cvta_generic_to_shared(&s_B[buf][tok_a][u4_i * 4]), Xq + (int64_t) gt_a * K + k_off + u4_i * 16);
        } else {
            *reinterpret_cast<uint4 *>(&s_B[buf][tok_a][u4_i * 4]) = make_uint4(0u, 0u, 0u, 0u);
        }
        if (gt_b >= 0) {
            cp_async_cg16((uint32_t) __cvta_generic_to_shared(&s_B[buf][tok_b][u4_i * 4]), Xq + (int64_t) gt_b * K + k_off + u4_i * 16);
        } else {
            *reinterpret_cast<uint4 *>(&s_B[buf][tok_b][u4_i * 4]) = make_uint4(0u, 0u, 0u, 0u);
        }
    };

    int b_stage = 0;
    load_xq_bk64(0, 0);
    cp_async_commit();

#pragma unroll 1
    for (int blk = 0; blk < n_blk; ++blk) {
#pragma unroll 1
        for (int u = 0; u < NU; ++u) {
            int d_off = blk * (BLK / 2);
            if constexpr (F == F_AI65NL) {
                d_off += (u * AI65_UNIT + ((u & 1) ? 0 : AI65_D_EVEN)) / 2;
            }
            const float d_reg = __half2float(__ldg(d_src + d_off));

            int c_int[2][NTILES][4];
#pragma unroll
            for (int ms = 0; ms < 2; ++ms) {
#pragma unroll
                for (int nt = 0; nt < NTILES; ++nt) {
                    c_int[ms][nt][0] = 0; c_int[ms][nt][1] = 0; c_int[ms][nt][2] = 0; c_int[ms][nt][3] = 0;
                }
            }

#pragma unroll 1
            for (int cc = 0; cc < CKU; ++cc) {
                const int ck = u * CKU + cc;
                pf_decode_w<F>(W, slab_bytes, slab0, slabs, blk, ck, tid, s_A, s_lut);

                const int k_nxt = blk * 512 + ck * 64 + 64;
                if (k_nxt < K) {
                    load_xq_bk64(b_stage ^ 1, k_nxt);
                    cp_async_commit();
                    cp_async_wait<1>();
                } else {
                    cp_async_wait<0>();
                }
                __syncthreads();
                if (cc == 0 && tid < 64) {
                    s_D[tid] = d_reg;
                }

#pragma unroll
                for (int k32 = 0; k32 < 2; ++k32) {
                    const int ku = k32 * 8;
                    uint32_t a0[4], a1[4];
                    a0[0] = s_A[m_base + g][ku + t];
                    a0[1] = s_A[m_base + g + 8][ku + t];
                    a0[2] = s_A[m_base + g][ku + 4 + t];
                    a0[3] = s_A[m_base + g + 8][ku + 4 + t];
                    a1[0] = s_A[m_base + 16 + g][ku + t];
                    a1[1] = s_A[m_base + 16 + g + 8][ku + t];
                    a1[2] = s_A[m_base + 16 + g][ku + 4 + t];
                    a1[3] = s_A[m_base + 16 + g + 8][ku + 4 + t];
#pragma unroll
                    for (int nt = 0; nt < NTILES; ++nt) {
                        const int tok_loc = wn * 32 + nt * 8 + g;
                        const uint32_t b0 = s_B[b_stage][tok_loc][ku + t];
                        const uint32_t b1 = s_B[b_stage][tok_loc][ku + 4 + t];
                        mma_k32<U8>(c_int[0][nt], a0, b0, b1);
                        mma_k32<U8>(c_int[1][nt], a1, b0, b1);
                    }
                }
                __syncthreads();
                b_stage ^= 1;
            }

            const int h_idx = blk * 2 + (F == F_AI65NL ? (u >> 1) : u);
            const float d0_lo = s_D[m_base + g];
            const float d0_hi = s_D[m_base + g + 8];
            const float d1_lo = s_D[m_base + 16 + g];
            const float d1_hi = s_D[m_base + 16 + g + 8];
#pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) {
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    const int xr = xrow(col_base + nt * 8 + 2 * t + i);
                    if (xr >= 0) {
                        const float xdv = __ldg(p.Xd + (int64_t) xr * n_h256 + h_idx);
                        if constexpr (U8) {
                            const float xsv = __ldg(p.Xs + (int64_t) xr * n_h256 + h_idx) * aitv_neg_c<F>();
                            acc[0][nt][i]     = fmaf(d0_lo, fmaf((float) c_int[0][nt][i],     xdv, xsv), acc[0][nt][i]);
                            acc[0][nt][i + 2] = fmaf(d0_hi, fmaf((float) c_int[0][nt][i + 2], xdv, xsv), acc[0][nt][i + 2]);
                            acc[1][nt][i]     = fmaf(d1_lo, fmaf((float) c_int[1][nt][i],     xdv, xsv), acc[1][nt][i]);
                            acc[1][nt][i + 2] = fmaf(d1_hi, fmaf((float) c_int[1][nt][i + 2], xdv, xsv), acc[1][nt][i + 2]);
                        } else {
                            acc[0][nt][i]     = fmaf(d0_lo, (float) c_int[0][nt][i]     * xdv, acc[0][nt][i]);
                            acc[0][nt][i + 2] = fmaf(d0_hi, (float) c_int[0][nt][i + 2] * xdv, acc[0][nt][i + 2]);
                            acc[1][nt][i]     = fmaf(d1_lo, (float) c_int[1][nt][i]     * xdv, acc[1][nt][i]);
                            acc[1][nt][i + 2] = fmaf(d1_hi, (float) c_int[1][nt][i + 2] * xdv, acc[1][nt][i + 2]);
                        }
                    }
                }
            }
        }
    }

#pragma unroll
    for (int ms = 0; ms < 2; ++ms) {
        const int r_lo = s_perm[m_base + ms * 16 + g];
        const int r_hi = s_perm[m_base + ms * 16 + g + 8];
#pragma unroll
        for (int nt = 0; nt < NTILES; ++nt) {
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int col = col_base + nt * 8 + 2 * t + i;
                if (xrow(col) >= 0) {
                    float * yc = p.Y + (MOE ? s_yoff[col] : (int64_t) (col0 + col) * p.ldy);
                    if (r_lo >= 0) yc[r_lo] = acc[ms][nt][i];
                    if (r_hi >= 0) yc[r_hi] = acc[ms][nt][i + 2];
                }
            }
        }
    }
}

#endif // __CUDA_ARCH__ >= 800

// =================================================================================================================
// Kernels
// =================================================================================================================

static __global__ void __launch_bounds__(128) k_hilo_prep_q8(
        const float * __restrict__ X, int8_t * __restrict__ Xq, float * __restrict__ Xd, float * __restrict__ Xs,
        int64_t N, int64_t K) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t n_h256 = K >> 8;
    const int64_t job = (int64_t) blockIdx.x * 4 + warp;
    if (job >= N * n_h256) {
        return;
    }
    const int64_t tok = job / n_h256;
    const int64_t hb  = job % n_h256;

    const float * xp = X + tok * K + (hb << 8) + (lane << 3);
    const float4 f0 = __ldg(reinterpret_cast<const float4 *>(xp));
    const float4 f1 = __ldg(reinterpret_cast<const float4 *>(xp + 4));

    const uint32_t sw = c_sign_bits[lane >> 2];
    const int sb = (lane & 3) << 3;
    constexpr float nrm = 0.0625f;

    float v[8];
    v[0] = f0.x * (((sw >> (sb + 0)) & 1u) ? -nrm : nrm);
    v[1] = f0.y * (((sw >> (sb + 1)) & 1u) ? -nrm : nrm);
    v[2] = f0.z * (((sw >> (sb + 2)) & 1u) ? -nrm : nrm);
    v[3] = f0.w * (((sw >> (sb + 3)) & 1u) ? -nrm : nrm);
    v[4] = f1.x * (((sw >> (sb + 4)) & 1u) ? -nrm : nrm);
    v[5] = f1.y * (((sw >> (sb + 5)) & 1u) ? -nrm : nrm);
    v[6] = f1.z * (((sw >> (sb + 6)) & 1u) ? -nrm : nrm);
    v[7] = f1.w * (((sw >> (sb + 7)) & 1u) ? -nrm : nrm);

    float t0, t1;
    t0 = v[0] + v[1]; t1 = v[0] - v[1]; v[0] = t0; v[1] = t1;
    t0 = v[2] + v[3]; t1 = v[2] - v[3]; v[2] = t0; v[3] = t1;
    t0 = v[4] + v[5]; t1 = v[4] - v[5]; v[4] = t0; v[5] = t1;
    t0 = v[6] + v[7]; t1 = v[6] - v[7]; v[6] = t0; v[7] = t1;
    t0 = v[0] + v[2]; t1 = v[0] - v[2]; v[0] = t0; v[2] = t1;
    t0 = v[1] + v[3]; t1 = v[1] - v[3]; v[1] = t0; v[3] = t1;
    t0 = v[4] + v[6]; t1 = v[4] - v[6]; v[4] = t0; v[6] = t1;
    t0 = v[5] + v[7]; t1 = v[5] - v[7]; v[5] = t0; v[7] = t1;
    t0 = v[0] + v[4]; t1 = v[0] - v[4]; v[0] = t0; v[4] = t1;
    t0 = v[1] + v[5]; t1 = v[1] - v[5]; v[1] = t0; v[5] = t1;
    t0 = v[2] + v[6]; t1 = v[2] - v[6]; v[2] = t0; v[6] = t1;
    t0 = v[3] + v[7]; t1 = v[3] - v[7]; v[3] = t0; v[7] = t1;

#pragma unroll
    for (int mask = 1; mask <= 16; mask <<= 1) {
        const bool hi = (lane & mask) != 0;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const float o = __shfl_xor_sync(0xFFFFFFFFu, v[k], mask);
            v[k] = hi ? (o - v[k]) : (v[k] + o);
        }
    }

    float amax = fmaxf(
        fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3]))),
        fmaxf(fmaxf(fabsf(v[4]), fabsf(v[5])), fmaxf(fabsf(v[6]), fabsf(v[7]))));
#pragma unroll
    for (int mask = 16; mask >= 1; mask >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, mask));
    }

    const float d_x   = amax * (1.0f / 127.0f);
    const float inv_s = (amax > 0.0f) ? (127.0f / amax) : 0.0f;

    int q[8];
    int sum_q = 0;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        q[k] = max(-127, min(127, __float2int_rn(v[k] * inv_s)));
        sum_q += q[k];
    }

    const uint32_t p0 =
          ((uint32_t)(uint8_t)(int8_t) q[0])
        | (((uint32_t)(uint8_t)(int8_t) q[1]) << 8)
        | (((uint32_t)(uint8_t)(int8_t) q[2]) << 16)
        | (((uint32_t)(uint8_t)(int8_t) q[3]) << 24);
    const uint32_t p1 =
          ((uint32_t)(uint8_t)(int8_t) q[4])
        | (((uint32_t)(uint8_t)(int8_t) q[5]) << 8)
        | (((uint32_t)(uint8_t)(int8_t) q[6]) << 16)
        | (((uint32_t)(uint8_t)(int8_t) q[7]) << 24);

    *reinterpret_cast<uint2 *>(Xq + tok * K + (hb << 8) + (lane << 3)) = make_uint2(p0, p1);

#pragma unroll
    for (int mask = 16; mask >= 1; mask >>= 1) {
        sum_q += __shfl_xor_sync(0xFFFFFFFFu, sum_q, mask);
    }
    if (lane == 0) {
        Xd[job] = d_x;
        Xs[job] = (float) sum_q * d_x;
    }
}

// grid.x = hi slabs + lo slabs, grid.y = routes (MoE, one token) or 1
template <int FH, int FL>
static __global__ void __launch_bounds__(128, 6) k_hilo_t1(const hilo_params p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int SMEM = cmax(t1_smem<FH>(), t1_smem<FL>());
    __shared__ __align__(16) uint8_t smem[SMEM];

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const bool is_lo = (int) blockIdx.x >= p.hi_ctas;
    const int slab   = is_lo ? (int) blockIdx.x - p.hi_ctas : (int) blockIdx.x;
    const uint8_t * W        = is_lo ? p.lo.W          : p.hi.W;
    const int64_t slab_bytes = is_lo ? p.lo.slab_bytes : p.hi.slab_bytes;
    const int perm_off       = is_lo ? p.lo.perm_off   : p.hi.perm_off;

    int64_t xrow = 0;
    int64_t yoff = 0;
    const int32_t * perm = p.perm;
    if (p.ids != nullptr) {
        const int route = blockIdx.y;
        const int tok   = route / p.n_used;
        const int slot  = route - tok * p.n_used;
        const int32_t eid = *reinterpret_cast<const int32_t *>(
            reinterpret_cast<const char *>(p.ids) + (int64_t) slot * p.ids_nb0 + (int64_t) tok * p.ids_nb1);
        yoff = (int64_t) slot * p.ldy + (int64_t) tok * p.ldy2;
        if (eid < 0 || eid >= p.n_expert) {
            if (tid < 16) {
                const int lr = perm_off + slab * 16 + tid;
                if (lr < p.M_logical) {
                    p.Y[yoff + lr] = 0.0f;
                }
            }
            return;
        }
        W   += (int64_t) eid * (is_lo ? p.lo.nb02 : p.hi.nb02);
        xrow = p.ne11 == 1 ? tok : (int64_t) tok * p.ne11 + slot;
        if (perm != nullptr) {
            perm += (int64_t) eid * p.perm_stride;
        }
    }

    const int K = p.K;
    const int n_blk = K >> 9;
    const uint8_t * slab_ptr = W + (int64_t) slab * slab_bytes;
    const int8_t * xq = p.Xq + xrow * K;
    const float  * xd = p.Xd + xrow * (K >> 8);
    const float  * xs = p.Xs + xrow * (K >> 8);

    float part;
    if constexpr (FH == FL) {
        part = t1_body<FH, SMEM>(slab_ptr, n_blk, xq, xd, xs, smem, tid);
    } else {
        if (!is_lo) {
            part = t1_body<FH, SMEM>(slab_ptr, n_blk, xq, xd, xs, smem, tid);
        } else {
            part = t1_body<FL, SMEM>(slab_ptr, n_blk, xq, xd, xs, smem, tid);
        }
    }

    __syncthreads();
    float * s_red = reinterpret_cast<float *>(smem);
    if (lane < 16) {
        s_red[warp * 16 + lane] = part;
    }
    __syncthreads();
    if (tid < 16) {
        const float v = s_red[tid] + s_red[16 + tid] + s_red[32 + tid] + s_red[48 + tid];
        const int pk = perm_off + slab * 16 + tid;
        const int dst_r = perm != nullptr ? __ldg(perm + pk) : pk;
        if (dst_r >= 0) {
            p.Y[yoff + dst_r] = v;
        }
    }
#else
    (void) p;
    NO_DEVICE_CODE;
#endif
}

// grid.x = hi slabs + lo slabs; grid.y = 1 (dense, N <= 8 * NT) or n_expert + 1 (MoE routes gathered per expert,
// y = n_expert holds the skipped routes)
template <int FH, int FL, int NT>
static __global__ void __launch_bounds__(128, 5) k_hilo_vf(const hilo_params p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __shared__ __align__(16) uint8_t smem[cmax(cmax(vf_smem<FH>(), vf_smem<FL>()), 4 * NT * 128 * 4)];
    __shared__ int     s_xrow[16];
    __shared__ int64_t s_yoff[16];

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;
    const bool is_lo = (int) blockIdx.x >= p.hi_ctas;
    const int slab   = is_lo ? (int) blockIdx.x - p.hi_ctas : (int) blockIdx.x;
    const uint8_t * W        = is_lo ? p.lo.W          : p.hi.W;
    const int64_t slab_bytes = is_lo ? p.lo.slab_bytes : p.hi.slab_bytes;
    const int perm_off       = is_lo ? p.lo.perm_off   : p.hi.perm_off;
    const bool grouped = p.route_off != nullptr;

    int e = 0;
    int r_begin = 0;
    int total = p.N;
    const int32_t * perm = p.perm;
    if (grouped) {
        e       = blockIdx.y;
        r_begin = p.route_off[e];
        total   = p.route_off[e + 1] - r_begin;
        if (total <= 0) {
            return;
        }
        if (e >= p.n_expert) {
            for (int i = tid; i < total * 16; i += 128) {
                const int route = p.route_list[r_begin + (i >> 4)];
                const int tok   = route / p.n_used;
                const int slot  = route - tok * p.n_used;
                const int lr    = perm_off + slab * 16 + (i & 15);
                if (lr < p.M_logical) {
                    p.Y[(int64_t) slot * p.ldy + (int64_t) tok * p.ldy2 + lr] = 0.0f;
                }
            }
            return;
        }
        W += (int64_t) e * (is_lo ? p.lo.nb02 : p.hi.nb02);
        if (perm != nullptr) {
            perm += (int64_t) e * p.perm_stride;
        }
    }
    const uint8_t * slab_ptr = W + (int64_t) slab * slab_bytes;
    const int n_blk = p.K >> 9;

    for (int b0 = 0; b0 < total; b0 += 8 * NT) {
        const int nb = min(8 * NT, total - b0);
        if (tid < 16) {
            int xr = -1;
            int64_t yo = 0;
            if (tid < nb) {
                if (grouped) {
                    const int route = p.route_list[r_begin + b0 + tid];
                    const int tok   = route / p.n_used;
                    const int slot  = route - tok * p.n_used;
                    xr = p.ne11 == 1 ? tok : tok * p.ne11 + slot;
                    yo = (int64_t) slot * p.ldy + (int64_t) tok * p.ldy2;
                } else {
                    xr = b0 + tid;
                    yo = (int64_t) (b0 + tid) * p.ldy;
                }
            }
            s_xrow[tid] = xr;
            s_yoff[tid] = yo;
        }
        __syncthreads();

        int xr_b[NT];
        int xr_c[NT][2];
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            xr_b[nt]    = s_xrow[nt * 8 + g];
            xr_c[nt][0] = s_xrow[nt * 8 + 2 * t];
            xr_c[nt][1] = s_xrow[nt * 8 + 2 * t + 1];
        }

        float acc[NT][4];
        if constexpr (FH == FL) {
            vf_body<FH, NT>(slab_ptr, n_blk, p.K, p.Xq, p.Xd, p.Xs, xr_b, xr_c, smem, tid, acc);
        } else {
            if (!is_lo) {
                vf_body<FH, NT>(slab_ptr, n_blk, p.K, p.Xq, p.Xd, p.Xs, xr_b, xr_c, smem, tid, acc);
            } else {
                vf_body<FL, NT>(slab_ptr, n_blk, p.K, p.Xq, p.Xd, p.Xs, xr_b, xr_c, smem, tid, acc);
            }
        }

        __syncthreads();
        float * s_red = reinterpret_cast<float *>(smem);
        constexpr int W_STRIDE = NT * 128;
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                s_red[warp * W_STRIDE + nt * 128 + lane * 4 + i] = acc[nt][i];
            }
        }
        __syncthreads();
        if (warp == 0) {
            const int pk = perm_off + slab * 16 + g;
            const int dst_lo = perm != nullptr ? __ldg(perm + pk)     : pk;
            const int dst_hi = perm != nullptr ? __ldg(perm + pk + 8) : pk + 8;
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                const int base = nt * 128 + lane * 4;
                float r[4];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    r[i] = s_red[base + i] + s_red[W_STRIDE + base + i] + s_red[2 * W_STRIDE + base + i] + s_red[3 * W_STRIDE + base + i];
                }
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    const int col = nt * 8 + 2 * t + i;
                    if (s_xrow[col] >= 0) {
                        float * yc = p.Y + s_yoff[col];
                        if (dst_lo >= 0) yc[dst_lo] = r[i];
                        if (dst_hi >= 0) yc[dst_hi] = r[i + 2];
                    }
                }
            }
        }
        __syncthreads();
    }
#else
    (void) p;
    NO_DEVICE_CODE;
#endif
}

// grid.x = ceil(hi slabs / 4) + ceil(lo slabs / 4); grid.y = ceil(N / 128) (dense) or the tile bound of route_tiles (MOE)
template <int FH, int FL, bool MOE>
static __global__ void __launch_bounds__(256, 2) k_hilo_pf(const hilo_params p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr bool HAS_LUT = FH == F_AI65NL || FL == F_AI65NL;
    __shared__ __align__(16) uint32_t s_A[64][20];
    __shared__ __align__(16) uint32_t s_B[2][128][20];
    __shared__ float   s_D[64];
    __shared__ int     s_perm[64];
    __shared__ int     s_xrow[MOE ? 128 : 1];
    __shared__ int64_t s_yoff[MOE ? 128 : 1];
    __shared__ __align__(16) uint16_t s_lut[HAS_LUT ? 2048 : 8];

    const int tid    = threadIdx.x;
    const bool is_lo = (int) blockIdx.x >= p.hi_ctas;
    const int cta    = is_lo ? (int) blockIdx.x - p.hi_ctas : (int) blockIdx.x;
    const uint8_t * W        = is_lo ? p.lo.W          : p.hi.W;
    const int64_t slab_bytes = is_lo ? p.lo.slab_bytes : p.hi.slab_bytes;
    const int slabs          = is_lo ? p.lo.slabs      : p.hi.slabs;
    const int perm_off       = is_lo ? p.lo.perm_off   : p.hi.perm_off;
    const int32_t * perm     = p.perm;
    int col0 = 0;

    if constexpr (MOE) {
        const int tile = blockIdx.y;
        if (tile >= p.route_tiles[0]) {
            return;
        }
        const int e     = p.route_tiles[1 + 3 * tile];
        const int first = p.route_tiles[2 + 3 * tile];
        const int cnt   = p.route_tiles[3 + 3 * tile];
        if (e >= p.n_expert) {
            for (int i = tid; i < cnt * 64; i += 256) {
                const int route = p.route_list[first + (i >> 6)];
                const int tok   = route / p.n_used;
                const int slot  = route - tok * p.n_used;
                const int sl    = cta * 4 + ((i >> 4) & 3);
                const int lr    = perm_off + sl * 16 + (i & 15);
                if (sl < slabs && lr < p.M_logical) {
                    p.Y[(int64_t) slot * p.ldy + (int64_t) tok * p.ldy2 + lr] = 0.0f;
                }
            }
            return;
        }
        W += (int64_t) e * (is_lo ? p.lo.nb02 : p.hi.nb02);
        if (perm != nullptr) {
            perm += (int64_t) e * p.perm_stride;
        }
        if (tid < 128) {
            int xr = -1;
            int64_t yo = 0;
            if (tid < cnt) {
                const int route = p.route_list[first + tid];
                const int tok   = route / p.n_used;
                const int slot  = route - tok * p.n_used;
                xr = p.ne11 == 1 ? tok : tok * p.ne11 + slot;
                yo = (int64_t) slot * p.ldy + (int64_t) tok * p.ldy2;
            }
            s_xrow[tid] = xr;
            s_yoff[tid] = yo;
        }
        __syncthreads();
    } else {
        col0 = blockIdx.y * 128;
    }

    if constexpr (FH == FL) {
        pf_body<FH, MOE>(p, W, slab_bytes, slabs, perm_off, cta, col0, perm, s_xrow, s_yoff, s_A, s_B, s_D, s_perm, s_lut);
    } else {
        if (!is_lo) {
            pf_body<FH, MOE>(p, W, slab_bytes, slabs, perm_off, cta, col0, perm, s_xrow, s_yoff, s_A, s_B, s_D, s_perm, s_lut);
        } else {
            pf_body<FL, MOE>(p, W, slab_bytes, slabs, perm_off, cta, col0, perm, s_xrow, s_yoff, s_A, s_B, s_D, s_perm, s_lut);
        }
    }
#else
    (void) p;
    NO_DEVICE_CODE;
#endif
}

// One CTA: bucket the routes by expert (route = tok * n_used + slot) into off[n_expert + 2] / list[routes] and cut each
// bucket into tiles of <= 128 routes (tiles[0] = count, then expert, first, count), without host sync. Bucket n_expert
// collects skipped routes (id < 0 or >= n_expert). Order inside a bucket is arbitrary; every route is computed
// independently, so the result does not depend on it.
static __global__ void __launch_bounds__(1024) k_hilo_route_sort(
        const int32_t * __restrict__ ids, int64_t ids_nb0, int64_t ids_nb1, int n_used, int routes, int n_expert,
        int32_t * __restrict__ off, int32_t * __restrict__ list, int32_t * __restrict__ tiles) {
    extern __shared__ int s_mem[];
    int * s_cnt  = s_mem;                  // n_expert + 1
    int * s_fill = s_mem + (n_expert + 1); // n_expert + 1
    __shared__ int s_warp[32];
    const int tid = threadIdx.x;
    const int nb  = n_expert + 1;

    for (int i = tid; i < nb; i += blockDim.x) {
        s_cnt[i] = 0;
    }
    __syncthreads();
    for (int r = tid; r < routes; r += blockDim.x) {
        const int tok  = r / n_used;
        const int slot = r - tok * n_used;
        int e = *reinterpret_cast<const int32_t *>(reinterpret_cast<const char *>(ids) + (int64_t) slot * ids_nb0 + (int64_t) tok * ids_nb1);
        e = (e < 0 || e >= n_expert) ? n_expert : e;
        atomicAdd(&s_cnt[e], 1);
    }
    __syncthreads();

    // exclusive scan of s_cnt[0..nb) in chunks of blockDim.x
    int carry = 0;
    for (int base = 0; base < nb; base += blockDim.x) {
        const int i = base + tid;
        const int v = i < nb ? s_cnt[i] : 0;
        int x = v;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int y = __shfl_up_sync(0xFFFFFFFFu, x, o);
            if ((tid & 31) >= o) {
                x += y;
            }
        }
        if ((tid & 31) == 31) {
            s_warp[tid >> 5] = x;
        }
        __syncthreads();
        if (tid < 32) {
            const int nw = (int) blockDim.x >> 5;
            int w = tid < nw ? s_warp[tid] : 0;
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const int y = __shfl_up_sync(0xFFFFFFFFu, w, o);
                if (tid >= o) {
                    w += y;
                }
            }
            s_warp[tid] = w;
        }
        __syncthreads();
        const int incl = x + ((tid >> 5) > 0 ? s_warp[(tid >> 5) - 1] : 0);
        if (i < nb) {
            const int ex = carry + incl - v;
            off[i]    = ex;
            s_fill[i] = ex;
        }
        const int chunk_total = s_warp[((int) blockDim.x >> 5) - 1];
        __syncthreads();
        carry += chunk_total;
    }
    if (tid == 0) {
        off[nb] = carry;
        int nt = 0;
        for (int e = 0; e < nb; ++e) {
            const int c = s_cnt[e];
            const int o = off[e];
            for (int s = 0; s < c; s += 128) {
                tiles[1 + 3 * nt] = e;
                tiles[2 + 3 * nt] = o + s;
                tiles[3 + 3 * nt] = min(128, c - s);
                ++nt;
            }
        }
        tiles[0] = nt;
    }
    __syncthreads();

    for (int r = tid; r < routes; r += blockDim.x) {
        const int tok  = r / n_used;
        const int slot = r - tok * n_used;
        int e = *reinterpret_cast<const int32_t *>(reinterpret_cast<const char *>(ids) + (int64_t) slot * ids_nb0 + (int64_t) tok * ids_nb1);
        e = (e < 0 || e >= n_expert) ? n_expert : e;
        list[atomicAdd(&s_fill[e], 1)] = r;
    }
}

// ---- host dispatch ----

enum hilo_kind { KIND_T1 = 0, KIND_VF1 = 1, KIND_VF2 = 2, KIND_PF = 3, KIND_PF_ID = 4, KIND_COUNT = 5 };

typedef void (*hilo_kern_t)(const hilo_params);

template <int FA, int FB>
static hilo_kern_t pair_kernel(int kind) {
    switch (kind) {
        case KIND_T1:  return k_hilo_t1<FA, FB>;
        case KIND_VF1: return k_hilo_vf<FA, FB, 1>;
        case KIND_VF2: return k_hilo_vf<FA, FB, 2>;
        case KIND_PF:  return k_hilo_pf<FA, FB, false>;
        default:       return k_hilo_pf<FA, FB, true>;
    }
}

// canonical pairs fa <= fb: 6 single-format + 15 mixed instantiations cover all 36 ordered pairs
static hilo_kern_t select_kernel(int fa, int fb, int kind) {
#define HILO_PAIR(A, B) case (A) * 6 + (B): return pair_kernel<A, B>(kind);
    switch (fa * 6 + fb) {
        HILO_PAIR(0, 0) HILO_PAIR(0, 1) HILO_PAIR(0, 2) HILO_PAIR(0, 3) HILO_PAIR(0, 4) HILO_PAIR(0, 5)
        HILO_PAIR(1, 1) HILO_PAIR(1, 2) HILO_PAIR(1, 3) HILO_PAIR(1, 4) HILO_PAIR(1, 5)
        HILO_PAIR(2, 2) HILO_PAIR(2, 3) HILO_PAIR(2, 4) HILO_PAIR(2, 5)
        HILO_PAIR(3, 3) HILO_PAIR(3, 4) HILO_PAIR(3, 5)
        HILO_PAIR(4, 4) HILO_PAIR(4, 5)
        HILO_PAIR(5, 5)
        default: break;
    }
#undef HILO_PAIR
    GGML_ABORT("ampint-hilo: unsupported format pair %d/%d", fa, fb);
}

static int kind_threads(int kind) {
    return kind >= KIND_PF ? 256 : 128;
}

// Smallest shared memory carveout that keeps the kernel's maximum CTAs/SM, set once per kernel and device. The rest of
// the 128 KiB stays L1 for the __ldg weight / activation reads: a max-shared split leaves sm_86 only 28 KiB of L1, a
// default split can fit fewer CTAs. The driver rounds the percentage up to the next supported capacity.
static void hilo_set_carveout(int fa, int fb, int kind, hilo_kern_t kern) {
    static std::atomic<uint32_t> done[36 * KIND_COUNT];
    const int dev = ggml_cuda_get_device();
    const uint32_t bit = 1u << ((unsigned) dev & 31u);
    std::atomic<uint32_t> & d = done[(fa * 6 + fb) * KIND_COUNT + kind];
    if ((d.load(std::memory_order_acquire) & bit) != 0u) {
        return;
    }
    const void * fn = reinterpret_cast<const void *>(kern);
    const int nt = kind_threads(kind);
    CUDA_CHECK(cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, (int) cudaSharedmemCarveoutMaxShared));
    cudaFuncAttributes attr;
    CUDA_CHECK(cudaFuncGetAttributes(&attr, fn));
    int ctas_max = 0;
    int smem_sm  = 0;
    int reserved = 0;
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&ctas_max, kern, nt, 0));
    CUDA_CHECK(cudaDeviceGetAttribute(&smem_sm, cudaDevAttrMaxSharedMemoryPerMultiprocessor, dev));
    CUDA_CHECK(cudaDeviceGetAttribute(&reserved, cudaDevAttrReservedSharedMemoryPerBlock, dev));
    const int64_t need = (int64_t) ctas_max * ((int64_t) attr.sharedSizeBytes + reserved);
    if (smem_sm > 0 && need < smem_sm) {
        const int pct = (int) ((need * 100 + smem_sm - 1) / smem_sm);
        CUDA_CHECK(cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, pct));
        int ctas = 0;
        CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&ctas, kern, nt, 0));
        if (ctas < ctas_max) {
            CUDA_CHECK(cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout,
                    (int) cudaSharedmemCarveoutMaxShared));
        }
    }
    d.fetch_or(bit, std::memory_order_release);
}

static void dispatch_pair(int fa, int fb, hilo_params p, int kind, int grid_y, cudaStream_t stream) {
    const hilo_kern_t kern = select_kernel(fa, fb, kind);
    hilo_set_carveout(fa, fb, kind, kern);
    const int hs = p.hi.slabs;
    const int ls = p.lo.slabs;
    int grid_x = hs + ls;
    p.hi_ctas = hs;
    if (kind >= KIND_PF) {
        p.hi_ctas = (hs + 3) / 4;
        grid_x = p.hi_ctas + (ls + 3) / 4;
    }
    kern<<<dim3(grid_x, grid_y), kind_threads(kind), 0, stream>>>(p);
    CUDA_CHECK(cudaGetLastError());
}

struct tier_in {
    int fmt;
    const uint8_t * W;
    int64_t M;
    int64_t nb02;
    int64_t perm_off;
};

// Fills p.hi / p.lo in canonical order (fmt of p.hi <= fmt of p.lo). An empty tier collapses the launch to the
// single-format instantiation. Returns false when both tiers are empty.
static bool hilo_canon(tier_in hi, tier_in lo, int64_t K, hilo_params & p, int & fa, int & fb) {
    if (hi.M <= 0 && lo.M <= 0) {
        return false;
    }
    if (hi.M <= 0) {
        std::swap(hi, lo);
    }
    if (lo.M > 0 && hi.fmt > lo.fmt) {
        std::swap(hi, lo);
    }
    fa = hi.fmt;
    fb = lo.M > 0 ? lo.fmt : hi.fmt;
    p.hi.W          = hi.W;
    p.hi.slab_bytes = (K / 512) * hilo_blk_bytes(hi.fmt);
    p.hi.nb02       = hi.nb02;
    p.hi.slabs      = (int) (hi.M / 16);
    p.hi.perm_off   = (int) hi.perm_off;
    if (lo.M > 0) {
        p.lo.W          = lo.W;
        p.lo.slab_bytes = (K / 512) * hilo_blk_bytes(lo.fmt);
        p.lo.nb02       = lo.nb02;
        p.lo.slabs      = (int) (lo.M / 16);
        p.lo.perm_off   = (int) lo.perm_off;
    } else {
        p.lo = p.hi;
        p.lo.slabs = 0;
    }
    return true;
}

} // namespace amp_hilo

bool ggml_cuda_ampint_hilo_kernel_info(enum ggml_type type_hi, enum ggml_type type_lo, int kind,
        int * n_regs, int * smem_bytes, int * ctas_per_sm) {
    using namespace amp_hilo;
    int fa = hilo_fmt(type_hi);
    int fb = hilo_fmt(type_lo);
    if (fa < 0 || fb < 0 || kind < 0 || kind >= KIND_COUNT) {
        return false;
    }
    if (fa > fb) {
        std::swap(fa, fb);
    }
    const hilo_kern_t kern = select_kernel(fa, fb, kind);
    hilo_set_carveout(fa, fb, kind, kern);
    cudaFuncAttributes attr;
    CUDA_CHECK(cudaFuncGetAttributes(&attr, reinterpret_cast<const void *>(kern)));
    int ctas = 0;
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&ctas, kern, kind_threads(kind), 0));
    *n_regs      = attr.numRegs;
    *smem_bytes  = (int) attr.sharedSizeBytes;
    *ctas_per_sm = ctas;
    return true;
}

void ggml_cuda_ampint_hilo_prep_q8(
        const float * X, int64_t N, int64_t K,
        int8_t * Xq, float * Xd, float * Xs,
        cudaStream_t stream) {
    GGML_ASSERT(K % 256 == 0);
    const int64_t jobs = N * (K >> 8);
    if (jobs <= 0) {
        return;
    }
    const int grid = (int) ((jobs + 3) / 4);
    amp_hilo::k_hilo_prep_q8<<<grid, 128, 0, stream>>>(X, Xq, Xd, Xs, N, K);
    CUDA_CHECK(cudaGetLastError());
}

void ggml_cuda_ampint_hilo_mul_mat_raw(
        enum ggml_type type_hi, const void * W_hi, int64_t M_hi,
        enum ggml_type type_lo, const void * W_lo, int64_t M_lo,
        const int32_t * row_perm,
        const int8_t * Xq, const float * Xd, const float * Xs,
        float * Y, int64_t N, int64_t K, int64_t ldy,
        cudaStream_t stream) {
    using namespace amp_hilo;
    GGML_ASSERT(K > 0 && K % 512 == 0 && M_hi % 16 == 0 && M_lo % 16 == 0);
    GGML_ASSERT(M_hi <= 0 || hilo_fmt(type_hi) >= 0);
    GGML_ASSERT(M_lo <= 0 || hilo_fmt(type_lo) >= 0);
    if (N <= 0) {
        return;
    }
    hilo_params p = {};
    int fa = 0, fb = 0;
    const tier_in hi = { hilo_fmt(type_hi), static_cast<const uint8_t *>(W_hi), M_hi, 0, 0 };
    const tier_in lo = { hilo_fmt(type_lo), static_cast<const uint8_t *>(W_lo), M_lo, 0, M_hi };
    if (!hilo_canon(hi, lo, K, p, fa, fb)) {
        return;
    }
    p.perm = row_perm;
    p.Xq = Xq; p.Xd = Xd; p.Xs = Xs;
    p.Y = Y;
    p.ldy = ldy;
    p.K = (int) K;
    p.M_logical = (int) (M_hi + M_lo);

    // N > 65535 * 128 would overflow grid.y of the tile kernel; split the columns
    const int64_t n_step = (int64_t) 65535 * 128;
    for (int64_t n0 = 0; n0 < N; n0 += n_step) {
        const int64_t nc = std::min(N - n0, n_step);
        hilo_params pc = p;
        pc.N  = (int) nc;
        pc.Xq = Xq + n0 * K;
        pc.Xd = Xd + n0 * (K >> 8);
        pc.Xs = Xs + n0 * (K >> 8);
        pc.Y  = Y + n0 * ldy;
        const int kind = nc == 1 ? KIND_T1 : nc <= 8 ? KIND_VF1 : nc <= 16 ? KIND_VF2 : KIND_PF;
        dispatch_pair(fa, fb, pc, kind, kind == KIND_PF ? (int) ((nc + 127) / 128) : 1, stream);
    }
}

void ggml_cuda_ampint_hilo_mul_mat_id_raw(
        enum ggml_type type_hi, const void * W_hi, int64_t M_hi, int64_t nb02_hi,
        enum ggml_type type_lo, const void * W_lo, int64_t M_lo, int64_t nb02_lo,
        const int32_t * row_perm, int64_t perm_stride, int64_t M_logical,
        const int32_t * ids, int64_t ids_nb0, int64_t ids_nb1,
        int64_t n_expert, int64_t n_used, int64_t n_tok, int64_t ne11,
        const int8_t * Xq, const float * Xd, const float * Xs,
        float * Y, int64_t ldy1, int64_t ldy2, int64_t K,
        void * scratch, cudaStream_t stream) {
    using namespace amp_hilo;
    GGML_ASSERT(K > 0 && K % 512 == 0 && M_hi % 16 == 0 && M_lo % 16 == 0);
    GGML_ASSERT(M_hi <= 0 || hilo_fmt(type_hi) >= 0);
    GGML_ASSERT(M_lo <= 0 || hilo_fmt(type_lo) >= 0);
    GGML_ASSERT(n_expert >= 1 && n_expert < 1024 && n_used >= 1 && (ne11 == 1 || ne11 == n_used));
    const int64_t routes = n_used * n_tok;
    if (routes <= 0) {
        return;
    }
    hilo_params p = {};
    int fa = 0, fb = 0;
    const tier_in hi = { hilo_fmt(type_hi), static_cast<const uint8_t *>(W_hi), M_hi, nb02_hi, 0 };
    const tier_in lo = { hilo_fmt(type_lo), static_cast<const uint8_t *>(W_lo), M_lo, nb02_lo, M_hi };
    if (!hilo_canon(hi, lo, K, p, fa, fb)) {
        return;
    }
    p.perm        = row_perm;
    p.perm_stride = row_perm != nullptr ? perm_stride : 0;
    p.Xq = Xq; p.Xd = Xd; p.Xs = Xs;
    p.Y    = Y;
    p.ldy  = ldy1;
    p.ldy2 = ldy2;
    p.K    = (int) K;
    p.M_logical = (int) (M_logical > 0 ? M_logical : M_hi + M_lo);
    p.ids     = ids;
    p.ids_nb0 = ids_nb0;
    p.ids_nb1 = ids_nb1;
    p.n_used   = (int) n_used;
    p.ne11     = (int) ne11;
    p.n_expert = (int) n_expert;

    if (n_tok == 1 && routes <= 65535) {
        dispatch_pair(fa, fb, p, KIND_T1, (int) routes, stream);
        return;
    }

    GGML_ASSERT(scratch != nullptr);
    uint8_t * scr  = static_cast<uint8_t *>(scratch);
    int32_t * off  = reinterpret_cast<int32_t *>(scr);
    int32_t * list = reinterpret_cast<int32_t *>(scr + hilo_align256((size_t) (n_expert + 2) * sizeof(int32_t)));
    int32_t * tiles = reinterpret_cast<int32_t *>(reinterpret_cast<uint8_t *>(list) + hilo_align256((size_t) routes * sizeof(int32_t)));
    const size_t sort_smem = 2 * (size_t) (n_expert + 1) * sizeof(int);
    k_hilo_route_sort<<<1, 1024, sort_smem, stream>>>(ids, ids_nb0, ids_nb1, (int) n_used, (int) routes, (int) n_expert, off, list, tiles);
    CUDA_CHECK(cudaGetLastError());

    p.ids        = nullptr;
    p.route_list = list;
    p.N          = 0;
    // > 16 routes per expert on average: 64 x 128 tiles read each weight once per 128 routes instead of once per 16
    if (routes > 16 * n_expert) {
        const int64_t max_tiles = hilo_max_tiles(n_expert, routes);
        GGML_ASSERT(max_tiles <= 65535);
        p.route_tiles = tiles;
        dispatch_pair(fa, fb, p, KIND_PF_ID, (int) max_tiles, stream);
    } else {
        p.route_off = off;
        dispatch_pair(fa, fb, p, KIND_VF2, (int) n_expert + 1, stream);
    }
}

// ---- ggml tensor entry points ----

static bool hilo_tensor_ok(const ggml_tensor * w, int64_t K) {
    return w != nullptr && hilo_fmt(w->type) >= 0 && w->ne[0] == K && w->ne[1] >= 0 && w->ne[1] % 16 == 0 &&
           w->ne[3] == 1 && ggml_is_contiguous(w);
}

bool ggml_cuda_ampint_hilo_supported(
        const ggml_tensor * w_hi, const ggml_tensor * w_lo, const ggml_tensor * x,
        const ggml_tensor * row_perm, const ggml_tensor * ids, const ggml_tensor * dst, int cc) {
    if (!GGML_CUDA_CC_IS_NVIDIA(cc) || cc < GGML_CUDA_CC_AMPERE) {
        return false;
    }
    if (w_hi == nullptr || w_lo == nullptr || x == nullptr || dst == nullptr) {
        return false;
    }
    const int64_t K = w_hi->ne[0];
    if (K <= 0 || K % 512 != 0 || K > INT32_MAX || !hilo_tensor_ok(w_hi, K) || !hilo_tensor_ok(w_lo, K)) {
        return false;
    }
    if (x->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 || x->ne[0] != K || !ggml_is_contiguous(x) ||
        !ggml_is_contiguous(dst)) {
        return false;
    }
    const int64_t M_packed  = w_hi->ne[1] + w_lo->ne[1];
    const int64_t M_logical = dst->ne[0];
    if (M_packed <= 0 || M_packed > INT32_MAX || M_logical <= 0 || M_logical > M_packed || M_packed - M_logical >= 16) {
        return false;
    }
    if (row_perm != nullptr) {
        if (row_perm->type != GGML_TYPE_I32 || row_perm->ne[0] != M_packed || row_perm->ne[2] != 1 ||
            row_perm->ne[3] != 1 || !ggml_is_contiguous(row_perm)) {
            return false;
        }
    } else if (M_logical != M_packed) {
        return false;
    }
    if (ids == nullptr) {
        if (w_hi->ne[2] != 1 || w_lo->ne[2] != 1 || (row_perm != nullptr && row_perm->ne[1] != 1)) {
            return false;
        }
        return dst->ne[1] == x->ne[1] && dst->ne[2] == x->ne[2] && dst->ne[3] == x->ne[3];
    }
    const int64_t E = w_hi->ne[2];
    if (ids->type != GGML_TYPE_I32 || w_lo->ne[2] != E || E < 1 || E >= 1024) {
        return false;
    }
    if (row_perm != nullptr && row_perm->ne[1] != 1 && row_perm->ne[1] != E) {
        return false;
    }
    const int64_t n_used = ids->ne[0];
    const int64_t n_tok  = ids->ne[1];
    if (n_used < 1 || (x->ne[1] != 1 && x->ne[1] != n_used) || x->ne[2] != n_tok || x->ne[3] != 1) {
        return false;
    }
    if (n_used * n_tok > INT32_MAX) {
        return false;
    }
    return dst->ne[1] == n_used && dst->ne[2] == n_tok && dst->ne[3] == 1;
}

bool ggml_cuda_ampint_hilo_op_supported(const ggml_tensor * dst, int cc) {
    if (dst == nullptr) {
        return false;
    }
    if (dst->op == GGML_OP_MUL_MAT_HILO_ID || dst->src[4] != nullptr) {
        return ggml_cuda_ampint_hilo_supported(dst->src[0], dst->src[1], dst->src[2], dst->src[4], dst->src[3], dst, cc);
    }
    return ggml_cuda_ampint_hilo_supported(dst->src[0], dst->src[1], dst->src[2], dst->src[3], nullptr, dst, cc);
}

struct hilo_act {
    int8_t * xq;
    float  * xd;
    float  * xs;
};

static hilo_act hilo_act_carve(uint8_t * base, int64_t n_rows, int64_t K) {
    const size_t xq_b = (size_t) n_rows * (size_t) K;
    const size_t xd_b = (size_t) n_rows * (size_t) (K >> 8) * sizeof(float);
    hilo_act a;
    a.xq = reinterpret_cast<int8_t *>(base);
    a.xd = reinterpret_cast<float *>(base + ((xq_b + 255u) & ~(size_t) 255u));
    a.xs = reinterpret_cast<float *>(reinterpret_cast<uint8_t *>(a.xd) + ((xd_b + 255u) & ~(size_t) 255u));
    return a;
}

static size_t hilo_act_bytes(int64_t n_rows, int64_t K) {
    const size_t xq_b = (size_t) n_rows * (size_t) K;
    const size_t xd_b = (size_t) n_rows * (size_t) (K >> 8) * sizeof(float);
    return ((xq_b + 255u) & ~(size_t) 255u) + 2u * ((xd_b + 255u) & ~(size_t) 255u);
}

void ggml_cuda_ampint_hilo_mul_mat(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * w_hi, const ggml_tensor * w_lo, const ggml_tensor * x, const ggml_tensor * row_perm,
        ggml_tensor * dst, int32_t m_logical, int32_t flags) {
    (void) flags;
    const int64_t K = w_hi->ne[0];
    const int64_t N = x->ne[1] * x->ne[2] * x->ne[3];
    GGML_ASSERT(m_logical <= 0 || m_logical == dst->ne[0]);
    if (N <= 0) {
        return;
    }
    cudaStream_t stream = ctx.stream();
    ggml_cuda_pool_alloc<uint8_t> tmp(ctx.pool(), hilo_act_bytes(N, K));
    const hilo_act a = hilo_act_carve(tmp.get(), N, K);
    ggml_cuda_ampint_hilo_prep_q8(static_cast<const float *>(x->data), N, K, a.xq, a.xd, a.xs, stream);
    ggml_cuda_ampint_hilo_mul_mat_raw(
        w_hi->type, w_hi->data, w_hi->ne[1],
        w_lo->type, w_lo->data, w_lo->ne[1],
        row_perm != nullptr ? static_cast<const int32_t *>(row_perm->data) : nullptr,
        a.xq, a.xd, a.xs,
        static_cast<float *>(dst->data), N, K, dst->nb[1] / sizeof(float), stream);
}

void ggml_cuda_ampint_hilo_mul_mat_id(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * w_hi, const ggml_tensor * w_lo, const ggml_tensor * x, const ggml_tensor * ids,
        const ggml_tensor * row_perm, ggml_tensor * dst, int32_t m_logical, int32_t flags) {
    (void) flags;
    const int64_t K        = w_hi->ne[0];
    const int64_t M_packed = w_hi->ne[1] + w_lo->ne[1];
    const int64_t n_expert = w_hi->ne[2];
    const int64_t ne11     = x->ne[1];
    const int64_t n_used   = ids->ne[0];
    const int64_t n_tok    = ids->ne[1];
    const int64_t n_in     = ne11 * n_tok;
    GGML_ASSERT(m_logical <= 0 || m_logical == dst->ne[0]);
    if (n_in <= 0) {
        return;
    }
    cudaStream_t stream = ctx.stream();
    const size_t act_b = hilo_act_bytes(n_in, K);
    const size_t scr_b = ggml_cuda_ampint_hilo_id_scratch_bytes(n_expert, n_used, n_tok);
    ggml_cuda_pool_alloc<uint8_t> tmp(ctx.pool(), act_b + scr_b);
    const hilo_act a = hilo_act_carve(tmp.get(), n_in, K);
    ggml_cuda_ampint_hilo_prep_q8(static_cast<const float *>(x->data), n_in, K, a.xq, a.xd, a.xs, stream);

    const bool per_expert_perm = row_perm != nullptr && row_perm->ne[1] > 1;
    ggml_cuda_ampint_hilo_mul_mat_id_raw(
        w_hi->type, w_hi->data, w_hi->ne[1], w_hi->nb[2],
        w_lo->type, w_lo->data, w_lo->ne[1], w_lo->nb[2],
        row_perm != nullptr ? static_cast<const int32_t *>(row_perm->data) : nullptr,
        per_expert_perm ? M_packed : 0, dst->ne[0],
        static_cast<const int32_t *>(ids->data), ids->nb[0], ids->nb[1],
        n_expert, n_used, n_tok, ne11,
        a.xq, a.xd, a.xs,
        static_cast<float *>(dst->data), dst->nb[1] / sizeof(float), dst->nb[2] / sizeof(float), K,
        scr_b > 0 ? tmp.get() + act_b : nullptr, stream);
}

void ggml_cuda_op_mul_mat_hilo(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const int32_t m_logical = ggml_get_op_params_i32(dst, 0);
    const int32_t flags     = ggml_get_op_params_i32(dst, 1);
    ggml_cuda_ampint_hilo_mul_mat(ctx, dst->src[0], dst->src[1], dst->src[2], dst->src[3], dst, m_logical, flags);
}

void ggml_cuda_op_mul_mat_hilo_id(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const int32_t m_logical = ggml_get_op_params_i32(dst, 0);
    const int32_t flags     = ggml_get_op_params_i32(dst, 1);
    ggml_cuda_ampint_hilo_mul_mat_id(ctx, dst->src[0], dst->src[1], dst->src[2], dst->src[3], dst->src[4], dst, m_logical, flags);
}

#endif // NVIDIA CUDA
