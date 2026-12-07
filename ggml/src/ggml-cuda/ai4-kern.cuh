// AI+ unit-layout fast path: trellis decode straight into s8 m16n8k32 A fragments, on track B's W4A8 skeleton (rq4.cuh: the
// activation kernel, IMMA, cp.async, magic_i2f epilogue). Format: ggml/src/ggml-ai4.h. No ggml dependencies.
//
// Decode of one A register at rate 4 (4 weights = 4 consecutive symbols of one row of one 16x8 tile):
//   f      = (t odd)  ? word[r]                         (columns 4..7: states at shifts 12, 8, 4, 0 of word[r])
//            (t even) ? (word[r-1]:word[r]) >> 16       (columns 0..3: shifts 28..16 of the 64-bit pair)
//   s_b    = (f >> (12 - 4b)) & 0xFFFF                   b = 0..3 (byte b of the register = column 4(t&1) + b)
//   r_b    = dp4a(s_b * MULT, 0x40404040, 128 - 32768): byte 1 of r_b = ((bytesum + 2) >> 2) - 128 as s8
//            (MULT = lay_mul: the per-rate AI+ trellis constant)
//   A      = byte 1 of r_0..r_3 (3 PRMT)
// = 17 instructions per 4 weights (8 IMAD/DP4A, 9 ALU). The A fragment of IMMA j for lane (g, t) is rows g / g+8 of
// tiles 4j + (t>>1) (a[0], a[1]) and 4j + 2 + (t>>1) (a[2], a[3]) of the current 128-wide chunk; levels are the
// weights in units of the group scale, so out_mul = 1 and |level| <= 128 keeps magic_i2f exact (128*128*127 < 2^22).
//
// Kernels:
//   gemm  (N > 8): CTA = 128 rows (8 slabs) x BN tokens, 8 warps, one slab per warp (each A fragment decoded once per
//                  CTA), 3-stage cp.async pipeline of the slab chunk tiles + scale headers + activation tile.
//   mmv   (N <= 8): block = one slab, 4 warps split the K chunks; per-warp cp.async ring of tiles + activations +
//                  scales; 4 IMMAs per chunk; shared-memory reduction.
//
// Template knobs shared by both kernels:
//   LAY = LAY_AITk_U (k = 2..5): units of 16 x 128 ([d 16][16 tiles x 4k words]: 544 / 800 / 1056 / 1312 B);
//                     chunk kc at kc*unit_bytes + 32, scale = d[r]; a slab is K/128 units. Rate 4 uses the direct window
//                     decode above, rate 5 k5_win, rates 2 and 3 the generic window decode (kr_win)
//   XSH = 1: one activation scale per (token, 256 K) (rq4::quantize_act, H256), XSH = 0: per (token, 128 K) (quantize_act128, H128)
//   ID  = true: MUL_MAT_ID; the grid's y index selects an (active expert, token tile) from idmap (built by ai4k::ids_helper),
//         weights = W + expert*nb02, token c of the tile reads Xq row rows[c] and writes Y column cols[c]. Experts that no
//         token selects are never read.

#pragma once

#include "rq4.cuh"
#include "l2-hints.cuh"
#include "unary.cuh"
#include "../ggml-ait.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>

// attribute-call check usable from both the ggml backend and the standalone bench
#define CUDA_CHECK_AI4K(x) do { const cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
    fprintf(stderr, "ai4k: %s failed: %s\n", #x, cudaGetErrorString(e_)); abort(); } } while (0)

namespace ai4k {

constexpr int LAY_AIT5_U = 11;   // rate-5 units of 16 x 128 ([d 16][16 tiles x 20 words], 1312 B)
constexpr int LAY_AIT2_U = 12;   // rate-2 units ([d 16][16 tiles x 8 words], 544 B)
constexpr int LAY_AIT3_U = 13;   // rate-3 units ([d 16][16 tiles x 12 words], 800 B)
constexpr int LAY_AIT4_U = 14;   // rate-4 units ([d 16][16 tiles x 16 words], 1056 B)
constexpr int LAY_AIT2P_U = 15;  // AIT2_U bytes, AIT2P pair-table levels (ggml-ai4.h); no trellis constant
constexpr int LAY_AIT2_U2 = 16;  // AIT2_U levels, one fp16 scale per row per 640 K: block = [d 16][5 chunks x 16 tiles x 8 words] (ggml.h AIT2_U2)
constexpr int LAY_AIT3_U2 = 17;  // AIT3_U levels, same block shape (rate 3)
constexpr int LAY_AIT4_U2 = 18;  // AIT4_U levels, same block shape (rate 4)
constexpr int LAY_AIT2_U2_512 = 19;  // AIT2_U2 with one scale per row per 512 K: block = [d 16][4 chunks x 16 tiles x 8 words] (ggml.h AIT2_U2_512)
constexpr int LAY_AIT3_U2_512 = 20;  // AIT3_U2 with the same 4-chunk block shape (rate 3)
constexpr int LAY_AIT4_U2_512 = 21;  // AIT4_U2 with the same 4-chunk block shape (rate 4)

// mmv-ID columns per block: lanes g = 0..7 of the mmv kernel each own one token column
constexpr int MMV_ID_BN = 8;

struct idmap {
    const int * hdr;     // [0] = active experts, [1] = token tiles
    const int * exps;    // active expert ids
    const int * off;     // [active + 1] pair offsets per active expert
    const int * rows;    // pair -> Xq row
    const int * cols;    // pair -> Y column
    const int * tiles;   // per token tile: active index, first pair of the tile (relative to off)
    int64_t     nb02;    // bytes per expert
    const char * direct_ids = nullptr;
    const float * direct_map = nullptr; // logical expert -> bank slot
    int direct_map_size = 0;
    int64_t direct_nb0 = 0, direct_nb1 = 0;
    int direct_n_used = 0, direct_ne11 = 0, direct_n_expert = 0;
    const float * direct_x = nullptr;
    bool direct_zero = false;
    // fork AIPFIX D (direct ids only): expert e's weights at table[e] (expert-cache slots) instead of W + e*nb02;
    // with a filter, blocks whose expert has filter[e] != filter_val write nothing (cache hit / miss passes)
    const void * const * table = nullptr;
    const uint8_t * filter = nullptr;
    int filter_val = 0;
    // fork AIPFIX D4 (direct ids + table only): a second projection (gate beside up) in the upper half of grid x,
    // its own slot table, filter and output
    const void * const * table2 = nullptr;
    const uint8_t * filter2 = nullptr;
    float * y2 = nullptr;
    // fork AIPFIX D6 (with table2): fused SwiGLU. glu[o] = silu(glu_gate[o]) * glu_up[o] for each 16-row slice once
    // both projections of its route are stored. glu_prev / glu_prev2 = the earlier (hit) pass's filters of the table /
    // table2 projection (val 1), nullptr in the hit pass itself. mmvr resolves glu_pfilter / glu_prev to the partner's.
    float * glu = nullptr;
    const float * glu_up = nullptr;
    const float * glu_gate = nullptr;
    const uint8_t * glu_prev = nullptr;
    const uint8_t * glu_prev2 = nullptr;
    const uint8_t * glu_pfilter = nullptr;
    // fork AIPFIX: no grouped launch for this call (the routes of one expert stay in their own blocks)
    bool no_group = false;
    // fork AIPTAB lean: grouped slab-per-warp launches with exactly one route per expert decode AIT2_U2 with the
    // full-sum level rule (one IMAD + one DP4A per weight, no level packing, no IMMA); GGML_MOE_BANK_LEAN=1
    bool lean = false;
    // fork INKPF3: GEMM-ID token tiles narrower than BN skip the MMA groups of 32 columns that hold no token (those
    // columns are never stored, so the stored outputs are bit-identical). GGML_CUDA_AI4_TAIL_SKIP=0 = off.
    bool tail_skip = false;
    // [L2HINT] mmv: weight tiles loaded with L2 evict-first (GGML_CUDA_L2_HINTS & 2); set by launch_mmv
    bool l2_ef = false;
};

// fork AIPFIX D6: arrivals per (route column, 16-row slice) when both projections of a route are stored by the same
// launch; the second arrival writes the slice and resets it to 0. Hit passes (filter_val 1) count in bank 0, miss
// passes in bank 1, and every block clears its tile in the other bank, so a launch whose filters changed under it
// (one partner counted, the other did not) leaves nothing for the next one: the miss pass that always follows a hit
// pass clears bank 0 over the same routes, and each hit pass clears bank 1 before its miss pass.
static constexpr int GLU_PAIR_TILES = 65536;
static __device__ unsigned int g_ai4k_glu_count[2*GLU_PAIR_TILES];

using rq4::cp_async16;
using rq4::cp_async4;
using rq4::cp_async_commit;
using rq4::cp_async_wait;
using rq4::mma_s8;
using rq4::magic_i2f;

static __device__ __forceinline__ void cp_async8(void * smem, const void * gmem, bool pred) {
    const uint32_t dst = (uint32_t) __cvta_generic_to_shared(smem);
    const int size = pred ? 8 : 0;
#ifdef RQ4_PRE_AMPERE
    __trap(); (void) dst; (void) size;
#else
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;\n" :: "r"(dst), "l"(gmem), "r"(size));
#endif
}

// Separate participation from zero filling without divergent C++ control flow.
static __device__ __forceinline__ void cp_async4_guard(void * smem, const void * gmem, bool live, bool participate) {
    const uint32_t dst = (uint32_t) __cvta_generic_to_shared(smem);
    const int size = live ? 4 : 0;
#ifdef RQ4_PRE_AMPERE
    __trap(); (void) dst; (void) size; (void) participate;
#else
    asm volatile("{ .reg .pred p; setp.ne.b32 p, %3, 0; @p cp.async.ca.shared.global [%0], [%1], 4, %2; }\n"
                 :: "r"(dst), "l"(gmem), "r"(size), "r"((int) participate));
#endif
}

constexpr int CH_BYTES  = 1024;   // rate-4 tile words of one 128-wide chunk of one slab (16 tiles x 64 B)
constexpr int U_BYTES   = 1056;   // rate-4 unit: 16 rows x 128 K
constexpr int U_SC      = 32;     // fp16 d[16]

// symbol rate of a layout (bits per weight in the tile stream) and its trellis constant
template <int LAY> constexpr __host__ __device__ int lay_rate() {
    static_assert(LAY == LAY_AIT2_U || LAY == LAY_AIT2P_U || LAY == LAY_AIT3_U || LAY == LAY_AIT4_U || LAY == LAY_AIT5_U ||
                  LAY == LAY_AIT2_U2 || LAY == LAY_AIT3_U2 || LAY == LAY_AIT4_U2 ||
                  LAY == LAY_AIT2_U2_512 || LAY == LAY_AIT3_U2_512 || LAY == LAY_AIT4_U2_512, "ai4k layout");
    return LAY == LAY_AIT5_U ? 5 : LAY == LAY_AIT2_U || LAY == LAY_AIT2P_U || LAY == LAY_AIT2_U2 || LAY == LAY_AIT2_U2_512 ? 2 :
           LAY == LAY_AIT3_U || LAY == LAY_AIT3_U2 || LAY == LAY_AIT3_U2_512 ? 3 : 4;
}
template <int LAY> constexpr __host__ __device__ bool lay_pair() { return LAY == LAY_AIT2P_U; }
// row-scale layouts: one scale header per 5 chunks (640 K) or per 4 chunks (512 K, the _512 layouts) instead of one per chunk
template <int LAY> constexpr __host__ __device__ bool lay_v2() {
    return LAY == LAY_AIT2_U2 || LAY == LAY_AIT3_U2 || LAY == LAY_AIT4_U2 || LAY == LAY_AIT2_U2_512 || LAY == LAY_AIT3_U2_512 ||
           LAY == LAY_AIT4_U2_512;
}
template <int LAY> constexpr __host__ __device__ uint32_t lay_mul() {
    static_assert(LAY == LAY_AIT2_U || LAY == LAY_AIT3_U || LAY == LAY_AIT4_U || LAY == LAY_AIT5_U || lay_v2<LAY>(), "ai4k layout");
    return LAY == LAY_AIT2_U || LAY == LAY_AIT2_U2 || LAY == LAY_AIT2_U2_512 ? 0xC3CCD12Du :
           LAY == LAY_AIT3_U || LAY == LAY_AIT3_U2 || LAY == LAY_AIT3_U2_512 ? 0x87D8D12Du : 0xAA73876Bu;
}
template <int LAY> constexpr __host__ __device__ bool lay_k5()  { return lay_rate<LAY>() == 5; }

// per-layout chunk tile bytes (16 tiles x 16k bytes = 256k), unit bytes and slab bytes
template <int LAY> constexpr __host__ __device__ int ch_bytes() { return 256*lay_rate<LAY>(); }
template <int LAY> constexpr __host__ __device__ int u_bytes()  { return ch_bytes<LAY>() + U_SC; }
static_assert(ch_bytes<LAY_AIT4_U>() == CH_BYTES && u_bytes<LAY_AIT4_U>() == U_BYTES && u_bytes<LAY_AIT5_U>() == 1312 &&
              u_bytes<LAY_AIT2_U>() == 544 && u_bytes<LAY_AIT2P_U>() == 544 && u_bytes<LAY_AIT3_U>() == 800, "ai4k layout sizes");
constexpr int V2_CHUNKS = 5;   // 128-K chunks per row-scale block of the 640 K layouts
// 128-K chunks per row-scale block of a layout: 5 (640 K), or 4 for the 512 K siblings
template <int LAY> constexpr __host__ __device__ int v2_chunks() {
    return LAY == LAY_AIT2_U2_512 || LAY == LAY_AIT3_U2_512 || LAY == LAY_AIT4_U2_512 ? 4 : V2_CHUNKS;
}
template <int LAY> constexpr __host__ __device__ int v2_block_bytes() { return U_SC + v2_chunks<LAY>()*ch_bytes<LAY>(); }
static_assert(v2_block_bytes<LAY_AIT4_U2>() == 5152 && lay_mul<LAY_AIT4_U2>() == 0xAA73876Bu,
              "4-bit row-scale layout");
static_assert(v2_block_bytes<LAY_AIT2_U2>() == 2592 && v2_block_bytes<LAY_AIT3_U2>() == 3872 &&
              v2_block_bytes<LAY_AIT2_U2_512>() == 2080 && v2_block_bytes<LAY_AIT3_U2_512>() == 3104 &&
              lay_mul<LAY_AIT2_U2_512>() == lay_mul<LAY_AIT2_U2>() && lay_mul<LAY_AIT3_U2_512>() == lay_mul<LAY_AIT3_U2>() &&
              lay_rate<LAY_AIT2_U2_512>() == 2 && lay_rate<LAY_AIT3_U2_512>() == 3 &&
              v2_block_bytes<LAY_AIT4_U2_512>() == 4128 && lay_rate<LAY_AIT4_U2_512>() == 4 &&
              lay_mul<LAY_AIT4_U2_512>() == lay_mul<LAY_AIT4_U2>(), "row-scale layout sizes and constants");
template <int LAY> static __host__ __device__ __forceinline__ int64_t slab_bytes_l(int K) {
    if constexpr (lay_v2<LAY>()) { return (int64_t) (K/(128*v2_chunks<LAY>()))*v2_block_bytes<LAY>(); }
    else { return (int64_t) (K/128)*u_bytes<LAY>(); }
}

// byte offset of chunk kc's 16 tiles inside a slab
template <int LAY>
static __device__ __forceinline__ int64_t chunk_off(int kc) {
    if constexpr (lay_v2<LAY>()) { return (int64_t) (kc/v2_chunks<LAY>())*v2_block_bytes<LAY>() + U_SC + (int64_t) (kc % v2_chunks<LAY>())*ch_bytes<LAY>(); }
    else { return (int64_t) kc*u_bytes<LAY>() + U_SC; }
}

// byte offset of chunk kc's scale header inside a slab
template <int LAY>
static __device__ __forceinline__ int64_t sc_off(int kc) {
    if constexpr (lay_v2<LAY>()) { return (int64_t) (kc/v2_chunks<LAY>())*v2_block_bytes<LAY>(); }
    else { return (int64_t) kc*u_bytes<LAY>(); }
}

static __device__ __forceinline__ uint32_t dp4a_u32(uint32_t a, uint32_t b, uint32_t c) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610
    return __dp4a(a, b, c);
#else
    return c + (a & 0xffu) * (b & 0xffu)
             + ((a >> 8) & 0xffu) * ((b >> 8) & 0xffu)
             + ((a >> 16) & 0xffu) * ((b >> 16) & 0xffu)
             + ((a >> 24) & 0xffu) * ((b >> 24) & 0xffu);
#endif
}

// four s8 levels from the states at shifts 12, 8, 4, 0 of f (byte 0 = shift 12)
template <uint32_t MULT>
static __device__ __forceinline__ uint32_t levels4(const uint32_t f) {
    const uint32_t g4 = f >> 4;
    const uint32_t s0 = __byte_perm(g4, 0u, 0x4421);
    const uint32_t s1 = __byte_perm(f,  0u, 0x4421);
    const uint32_t s2 = g4 & 0xFFFFu;
    const uint32_t s3 = f  & 0xFFFFu;
    // all three operands are uint32_t on purpose: the unsigned __dp4a overload (u8 x u8 bytes, mod 2^32 sum) is what
    // makes byte 1 of r = ((bytesum + 2) >> 2) - 128 (byte 0 of C is 0, so nothing borrows into byte 1)
    constexpr uint32_t C = 128u - 32768u;
    const uint32_t r0 = dp4a_u32(s0*MULT, 0x40404040u, C);
    const uint32_t r1 = dp4a_u32(s1*MULT, 0x40404040u, C);
    const uint32_t r2 = dp4a_u32(s2*MULT, 0x40404040u, C);
    const uint32_t r3 = dp4a_u32(s3*MULT, 0x40404040u, C);
    const uint32_t lo = __byte_perm(r0, r1, 0x0051);
    const uint32_t hi = __byte_perm(r2, r3, 0x0051);
    return __byte_perm(lo, hi, 0x5410);
}

// A registers of IMMA j from the 16 tiles (16 words each) of one slab chunk in shared memory
template <uint32_t MULT>
static __device__ __forceinline__ void a_regs_smem(const uint32_t * __restrict__ tw, int j, int g, int t, uint32_t (&a)[4]) {
    const int sh = (t & 1) ? 0 : 16;
    const uint32_t * ta = tw + (4*j + (t >> 1))*16;
    const uint32_t * tb = ta + 2*16;
    const int gp = (g + 15) & 15;   // row g - 1 (tail-biting: row 15 for g = 0)
    a[0] = levels4<MULT>(__funnelshift_r(ta[g],     ta[gp],    sh));
    a[1] = levels4<MULT>(__funnelshift_r(ta[g + 8], ta[g + 7], sh));
    a[2] = levels4<MULT>(__funnelshift_r(tb[g],     tb[gp],    sh));
    a[3] = levels4<MULT>(__funnelshift_r(tb[g + 8], tb[g + 7], sh));
}

// rate 5: four s8 levels from the states at shifts 15, 10, 5, 0 of the 32-bit stream window f (byte 0 = shift 15)
template <uint32_t MULT>
static __device__ __forceinline__ uint32_t levels4_k5(const uint32_t f) {
    const uint32_t s0 = (f >> 15) & 0xFFFFu;
    const uint32_t s1 = (f >> 10) & 0xFFFFu;
    const uint32_t s2 = (f >>  5) & 0xFFFFu;
    const uint32_t s3 =  f        & 0xFFFFu;
    constexpr uint32_t C = 128u - 32768u;
    const uint32_t r0 = dp4a_u32(s0*MULT, 0x40404040u, C);
    const uint32_t r1 = dp4a_u32(s1*MULT, 0x40404040u, C);
    const uint32_t r2 = dp4a_u32(s2*MULT, 0x40404040u, C);
    const uint32_t r3 = dp4a_u32(s3*MULT, 0x40404040u, C);
    const uint32_t lo = __byte_perm(r0, r1, 0x0051);
    const uint32_t hi = __byte_perm(r2, r3, 0x0051);
    return __byte_perm(lo, hi, 0x5410);
}

// Window of the 4 symbols n0..n0+3 (n0 = 8R + 4h: row R, columns 4h..4h+3) of a rate-5 tile: the 32 stream bits
// [5*n0 - 12, 5*n0 + 20) (mod 640, tail-biting) = words w0 (high part) and w1 at bit offset sh. Per lane constant.
struct k5win { int w0, w1, sh; };
static __device__ __forceinline__ k5win k5_win(int R, int h) {
    int s = 40*R + 20*h - 12;
    s += s < 0 ? 640 : 0;
    k5win r;
    r.w0 = s >> 5; r.sh = s & 31; r.w1 = r.w0 + 1 == 20 ? 0 : r.w0 + 1;
    return r;
}
template <int LAY>
static __device__ __forceinline__ void a_regs_smem_k5(const uint32_t * __restrict__ tw, int j, int t, const k5win & wa, const k5win & wb,
                                                      uint32_t (&a)[4]) {
    const uint32_t * ta = tw + (4*j + (t >> 1))*20;
    const uint32_t * tb = ta + 2*20;
    a[0] = levels4_k5<lay_mul<LAY>()>(__funnelshift_l(ta[wa.w1], ta[wa.w0], wa.sh));
    a[1] = levels4_k5<lay_mul<LAY>()>(__funnelshift_l(ta[wb.w1], ta[wb.w0], wb.sh));
    a[2] = levels4_k5<lay_mul<LAY>()>(__funnelshift_l(tb[wa.w1], tb[wa.w0], wa.sh));
    a[3] = levels4_k5<lay_mul<LAY>()>(__funnelshift_l(tb[wb.w1], tb[wb.w0], wb.sh));
}

// Any rate KR <= 5 (used for k = 2, 3): the window of the 4 symbols n0..n0+3 (n0 = 8R + 4h) is the 32 stream bits that end
// at the end of symbol n0 + 3, [KR*(n0 + 4) - 32, KR*(n0 + 4)) (mod 128 KR, tail-biting); state of symbol n0 + b =
// bits KR*(3 - b) .. +15 of it (16 + 3 KR <= 32 bits). For KR = 4 this is the a_regs_smem window, for KR = 5 k5_win.
template <int KR>
static __device__ __forceinline__ k5win kr_win(int R, int h) {
    static_assert(KR >= 1 && KR <= 5, "window rate");
    int s = KR*(8*R + 4*h + 4) - 32;
    s += s < 0 ? 128*KR : 0;
    k5win r;
    r.w0 = s >> 5; r.sh = s & 31; r.w1 = r.w0 + 1 == 4*KR ? 0 : r.w0 + 1;
    return r;
}
template <int KR, uint32_t MULT>
static __device__ __forceinline__ uint32_t levels4_kr(const uint32_t f) {
    const uint32_t s0 = (f >> (3*KR)) & 0xFFFFu;
    const uint32_t s1 = (f >> (2*KR)) & 0xFFFFu;
    const uint32_t s2 = (f >>    KR ) & 0xFFFFu;
    const uint32_t s3 =  f            & 0xFFFFu;
    constexpr uint32_t C = 128u - 32768u;
    const uint32_t r0 = dp4a_u32(s0*MULT, 0x40404040u, C);
    const uint32_t r1 = dp4a_u32(s1*MULT, 0x40404040u, C);
    const uint32_t r2 = dp4a_u32(s2*MULT, 0x40404040u, C);
    const uint32_t r3 = dp4a_u32(s3*MULT, 0x40404040u, C);
    const uint32_t lo = __byte_perm(r0, r1, 0x0051);
    const uint32_t hi = __byte_perm(r2, r3, 0x0051);
    return __byte_perm(lo, hi, 0x5410);
}
template <int KR, uint32_t MULT>
static __device__ __forceinline__ void a_regs_smem_kr(const uint32_t * __restrict__ tw, int j, int t, const k5win & wa, const k5win & wb,
                                                      uint32_t (&a)[4]) {
    const uint32_t * ta = tw + (4*j + (t >> 1))*(4*KR);
    const uint32_t * tb = ta + 2*(4*KR);
    a[0] = levels4_kr<KR, MULT>(__funnelshift_l(ta[wa.w1], ta[wa.w0], wa.sh));
    a[1] = levels4_kr<KR, MULT>(__funnelshift_l(ta[wb.w1], ta[wb.w0], wb.sh));
    a[2] = levels4_kr<KR, MULT>(__funnelshift_l(tb[wa.w1], tb[wa.w0], wa.sh));
    a[3] = levels4_kr<KR, MULT>(__funnelshift_l(tb[wb.w1], tb[wb.w0], wb.sh));
}

// AIT2P_U pair table: the 1024 entries of ait2p_tab as u16 (low byte = even weight), 2 KB of static shared memory per
// block that decodes the pair layout. Pair window w = the 20 stream bits ending at the pair's last bit (any read whose
// low 20 bits are the window); entry = ((w (w + 1)) >> 10) & 1023, byte address = 2 entry.
// 32 identical copies in global memory: blocks of one wave all read the table at the same instant, so each block reads
// copy (linear block id & 31) to spread those reads over different L2 lines.
#define PAIR_TAB_COPIES 32
static __device__ __align__(16) const int8_t pair_tab_g[PAIR_TAB_COPIES][2048] = {
#define PT1 AIT2P_TAB_INIT
    PT1, PT1, PT1, PT1, PT1, PT1, PT1, PT1, PT1, PT1, PT1, PT1, PT1, PT1, PT1, PT1,
    PT1, PT1, PT1, PT1, PT1, PT1, PT1, PT1, PT1, PT1, PT1, PT1, PT1, PT1, PT1, PT1 };
static __device__ __forceinline__ const int8_t * pair_tab_src() {
    return pair_tab_g[(blockIdx.x + blockIdx.y*gridDim.x) & (PAIR_TAB_COPIES - 1)];
}
static __shared__ __align__(16) uint32_t pair_tab_s[512];
static __device__ __forceinline__ void pair_tab_fill(int tid, int nthreads) {
    for (int i = tid; i < 512; i += nthreads) {
        pair_tab_s[i] = ((const uint32_t *) pair_tab_src())[i];
    }
}
// Same table via cp.async (128 x 16 B): issued before the first weight stages so the copy overlaps their latency; visible
// after cp_async_wait of the issuing group plus a block barrier.
static __device__ __forceinline__ void pair_tab_async(int tid, int nthreads) {
    for (int i = tid; i < 128; i += nthreads) {
        cp_async16((uint8_t *) pair_tab_s + i*16, (const uint8_t *) pair_tab_src() + i*16, true);
    }
}
static __device__ __forceinline__ uint32_t pair_lv(const uint32_t w) {
    const uint32_t h = w*w + w;
    return *(const uint16_t *) ((const uint8_t *) pair_tab_s + ((h >> 9) & 0x7FEu));
}
// levels of the 4 symbols of a 4-symbol k = 2 window f (32 bits ending at the 4th symbol): pairs f >> 4 and f
static __device__ __forceinline__ uint32_t pair_levels4(const uint32_t f) {
    return pair_lv(f >> 4) | (pair_lv(f) << 16);
}
// levels of the 8 symbols of an 8-symbol k = 2 row window f (32 bits ending at the 8th symbol)
static __device__ __forceinline__ void pair_levels8(const uint32_t f, uint32_t & lo, uint32_t & hi) {
    lo = pair_lv(f >> 12) | (pair_lv(f >> 8) << 16);
    hi = pair_lv(f >> 4)  | (pair_lv(f) << 16);
}

// per-layout window (per lane constant) and A-register decode
template <int LAY>
static __device__ __forceinline__ k5win lay_win(int R, int h) {
    if constexpr (lay_rate<LAY>() == 5) { return k5_win(R, h); }
    else if constexpr (lay_rate<LAY>() == 4) { return k5win{0, 0, 0}; }
    else { return kr_win<lay_rate<LAY>()>(R, h); }
}
template <int LAY>
static __device__ __forceinline__ void a_regs_lay(const uint32_t * __restrict__ tw, int j, int g, int t, const k5win & wa, const k5win & wb,
                                                  uint32_t (&a)[4]) {
    if constexpr (lay_pair<LAY>()) {
        const uint32_t * ta = tw + (4*j + (t >> 1))*8;
        const uint32_t * tb = ta + 16;
        a[0] = pair_levels4(__funnelshift_l(ta[wa.w1], ta[wa.w0], wa.sh));
        a[1] = pair_levels4(__funnelshift_l(ta[wb.w1], ta[wb.w0], wb.sh));
        a[2] = pair_levels4(__funnelshift_l(tb[wa.w1], tb[wa.w0], wa.sh));
        a[3] = pair_levels4(__funnelshift_l(tb[wb.w1], tb[wb.w0], wb.sh));
    }
    else if constexpr (lay_rate<LAY>() == 5) { a_regs_smem_k5<LAY>(tw, j, t, wa, wb, a); }
    else if constexpr (lay_rate<LAY>() == 4) { a_regs_smem<lay_mul<LAY>()>(tw, j, g, t, a); }
    else { a_regs_smem_kr<lay_rate<LAY>(), lay_mul<LAY>()>(tw, j, t, wa, wb, a); }
}

// Whole-row rate-2 decoder is defined with the register-streaming kernels below.
template <uint32_t MULT>
static __device__ __forceinline__ void levels8_k2(uint32_t f, uint32_t & lo, uint32_t & hi);

// ---------------------------------------------------------------------------------------------
// GEMM (N > 8). Y[n*ldy + m] = sum_k W[m][k] x[n][k]; M % 16 == 0 (slabs past M are zero-filled and not stored),
// K % 128 == 0, any N.

constexpr int GEMM_BM      = 128;
constexpr int GEMM_SLABS   = GEMM_BM/16;
constexpr int GEMM_THREADS = 256;
constexpr int X_STRIDE     = RQ4_CHUNK + 16;
constexpr int GSC_BYTES    = 64;   // per slab and stage: the unit scales d[16] (32 B) in a 64 B slot

template <int BN, int LAY = LAY_AIT4_U, int M_SLABS = GEMM_SLABS, bool PREDECODED = false, bool X8 = false, bool XOR_X = false>
constexpr __host__ __device__ int gemm_stage_bytes() {
    return M_SLABS*((PREDECODED ? 2048 : ch_bytes<LAY>()) + GSC_BYTES) + BN*(XOR_X ? RQ4_CHUNK : X8 ? RQ4_CHUNK + 8 : PREDECODED ? RQ4_CHUNK : X_STRIDE) + BN*4;
}

template <int BN, int STAGES, int NTB, int LAY, int XSH, bool ID, int N_WARPS = 1, int M_SLABS = GEMM_SLABS, bool PREDECODED = false, int MINB = 1, bool STREAM_A = false, bool J_MAJOR = false, bool X8 = false, bool WHOLE = false, bool SPLIT = false, bool SWAP8 = false, bool FIXED_LOAD = false, bool XPERM = false, bool XOR_X = false>
static __global__ void __launch_bounds__(M_SLABS*N_WARPS*32, MINB) gemm(
        const uint8_t * __restrict__ W, const int8_t * __restrict__ Xq, const float * __restrict__ Xs,
        float * __restrict__ Y, int64_t ldy, int M, int N, int K, const idmap idm, const int8_t * __restrict__ decoded_weights, int split_k) {
    constexpr int GEMM_SLABS = M_SLABS;
    constexpr int GEMM_THREADS = M_SLABS*N_WARPS*32;
    constexpr int NTI = BN/(8*N_WARPS);
    static_assert(BN % (8*N_WARPS) == 0 && 4 % N_WARPS == 0, "warp tile");
    static_assert(NTI % NTB == 0, "NTB");
    static_assert(!PREDECODED || (!ID && N_WARPS == 1), "predecoded dense tile");
    static_assert(!STREAM_A || (!PREDECODED && N_WARPS > 1), "stream decoded fragments");
    static_assert(!J_MAJOR || (!PREDECODED && N_WARPS == 1), "fragment-first decode");
    static_assert(!X8 || J_MAJOR, "eight-byte activation fragments");
    static_assert(!XOR_X || (J_MAJOR && !X8 && !WHOLE && !PREDECODED && !ID), "compact XOR activation scratch");
    static_assert(!XPERM || (WHOLE && !ID), "permuted dense activation scratch");
    static_assert(!WHOLE || (X8 && lay_rate<LAY>() == 2), "whole-row dense decode");
    static_assert(!SPLIT || !ID, "dense split K");
    static_assert(!SWAP8 || (J_MAJOR && !X8 && !WHOLE && !ID), "swapped dense activation halves");
    constexpr int SB  = gemm_stage_bytes<BN, LAY, M_SLABS, PREDECODED, X8, XOR_X>();
    constexpr int CHB = PREDECODED ? 2048 : ch_bytes<LAY>();
    constexpr int XS = XOR_X ? RQ4_CHUNK : X8 ? RQ4_CHUNK + 8 : PREDECODED ? RQ4_CHUNK : X_STRIDE;
    constexpr int CHP = CHB/16;   // 16-B pieces per slab chunk
    constexpr int WSB = GEMM_SLABS*(CHB + GSC_BYTES);

    extern __shared__ __align__(16) uint8_t smem[];
    __shared__ int srow[ID ? BN : 1];
    __shared__ int scol[ID ? BN : 1];

    const int tid  = threadIdx.x;
    const int lane = tid & 31, warp = tid >> 5;
    const int g = lane >> 2, t = lane & 3;
    const int mw = warp/N_WARPS, nw = warp % N_WARPS;
    const int slab0 = blockIdx.x*GEMM_SLABS;
    const int nslab = M/16;
    int n0 = blockIdx.y*BN;
    const int nk = K/RQ4_CHUNK;
    const int kc_begin = SPLIT ? blockIdx.z*((nk + split_k - 1)/split_k) : 0;
    const int kc_end = SPLIT ? min(nk, kc_begin + (nk + split_k - 1)/split_k) : nk;
    if constexpr (SPLIT) Y += (int64_t) blockIdx.z*ldy*N;
    const int XSN = K >> (7 + XSH);
    const int64_t sbytes = slab_bytes_l<LAY>(K);

    if constexpr (ID) {
        if ((int) blockIdx.y >= idm.hdr[1]) {
            return;
        }
        const int a  = idm.tiles[2*blockIdx.y];
        const int o  = idm.off[a];
        const int nt = idm.tiles[2*blockIdx.y + 1];
        W += (int64_t) idm.exps[a]*idm.nb02;
        N  = idm.off[a + 1] - o - nt;   // tokens of this tile = min(BN, N)
        n0 = 0;
        for (int i = tid; i < BN; i += GEMM_THREADS) {
            srow[i] = i < N ? idm.rows[o + nt + i] : 0;
            scol[i] = i < N ? idm.cols[o + nt + i] : 0;
        }
        __syncthreads();
    }
    if constexpr (lay_pair<LAY>()) {
        pair_tab_fill(tid, GEMM_THREADS);   // visible after the first stage barrier
    }
    auto xrow = [&](int c) -> int64_t { if constexpr (ID) { return srow[c]; } else { return n0 + c; } };

    auto load_stage = [&](int kc) {
        uint8_t * st = smem + (kc % STAGES)*SB;
        const int64_t coff = chunk_off<LAY>(kc);
        // weights: 8 slabs x 64 x 16 B of chunk tiles
        auto load_weight = [&](int i) {
            const int  s  = i / CHP, p = i % CHP;
            const bool ok = slab0 + s < nslab;
            const uint8_t * src;
            if constexpr (PREDECODED) {
                src = (const uint8_t *) decoded_weights + (ok ? (int64_t) (slab0 + s)*K*16 + (int64_t) kc*2048 + p*16 : 0);
            } else {
                src = W + (ok ? (int64_t) (slab0 + s)*sbytes + coff + p*16 : 0);
            }
            cp_async16(st + s*CHB + p*16, src, ok);
        };
        if constexpr (FIXED_LOAD) {
#pragma unroll
            for (int r = 0; r < (GEMM_SLABS*CHP + GEMM_THREADS - 1)/GEMM_THREADS; ++r) {
                const int i = tid + r*GEMM_THREADS;
                if (GEMM_SLABS*CHP % GEMM_THREADS == 0 || i < GEMM_SLABS*CHP) load_weight(i);
            }
        } else {
            for (int i = tid; i < GEMM_SLABS*CHP; i += GEMM_THREADS) load_weight(i);
        }
        // scales: per slab the unit's d[16] (32 B)
        if constexpr (ID && (lay_rate<LAY>() == 2 || lay_rate<LAY>() == 3)) {
            if (tid < GEMM_SLABS*2) {
                const int s = tid >> 1, p = tid & 1;
                const bool ok = slab0 + s < nslab;
                const uint8_t * src = W + (ok ? (int64_t) (slab0 + s)*sbytes + sc_off<LAY>(kc) + p*16 : 0);
                cp_async16(st + GEMM_SLABS*CHB + s*GSC_BYTES + p*16, src, ok);
            }
        } else if (tid < GEMM_SLABS*8) {
            const int  s  = tid >> 3, w = tid & 7;
            const bool ok = slab0 + s < nslab;
            const uint8_t * src = W + (ok ? (int64_t) (slab0 + s)*sbytes + sc_off<LAY>(kc) + w*4 : 0);
            cp_async4(st + GEMM_SLABS*CHB + s*GSC_BYTES + w*4, src, ok);
        }
        uint8_t * sx  = st + WSB;
        float   * sxd = (float *) (sx + BN*XS);
        auto load_activation = [&](int i) {
            constexpr int PIECES = X8 ? 16 : 8;
            const int c = i/PIECES, p = i % PIECES;
            const bool ok = n0 + c < N;
            const int8_t * src = Xq + (ok ? xrow(c) : 0)*K + kc*RQ4_CHUNK + p*(X8 ? 8 : 16);
            if constexpr (X8) {
                cp_async8(sx + c*XS + p*8, src, ok);
            } else {
                const int xp = (PREDECODED || XOR_X) ? p ^ (c & 7) : p;
                cp_async16(sx + c*XS + xp*16, src, ok);
            }
        };
        constexpr int XPIECES = BN*(X8 ? 16 : 8);
        if constexpr (FIXED_LOAD) {
#pragma unroll
            for (int r = 0; r < (XPIECES + GEMM_THREADS - 1)/GEMM_THREADS; ++r) {
                const int i = tid + r*GEMM_THREADS;
                if (XPIECES % GEMM_THREADS == 0 || i < XPIECES) load_activation(i);
            }
#pragma unroll
            for (int r = 0; r < (BN + GEMM_THREADS - 1)/GEMM_THREADS; ++r) {
                const int i = tid + r*GEMM_THREADS;
                if (BN % GEMM_THREADS == 0 || i < BN) {
                    const bool ok = n0 + i < N;
                    cp_async4(sxd + i, Xs + (ok ? xrow(i) : 0)*XSN + (kc >> XSH), ok);
                }
            }
        } else {
            for (int i = tid; i < XPIECES; i += GEMM_THREADS) load_activation(i);
            for (int i = tid; i < BN; i += GEMM_THREADS) {
                const bool ok = n0 + i < N;
                cp_async4(sxd + i, Xs + (ok ? xrow(i) : 0)*XSN + (kc >> XSH), ok);
            }
        }
    };

    const k5win k5a = lay_win<LAY>(g, t & 1), k5b = lay_win<LAY>(g + 8, t & 1);
    (void) k5a; (void) k5b;

    float acc[NTI][4];
#pragma unroll
    for (int nt = 0; nt < NTI; ++nt)
#pragma unroll
        for (int i = 0; i < 4; ++i) acc[nt][i] = 0.0f;

#pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
        if (kc_begin + s < kc_end) {
            load_stage(kc_begin + s);
        }
        cp_async_commit();
    }

    for (int kc = kc_begin; kc < kc_end; ++kc) {
        cp_async_wait<STAGES - 2>();
        __syncthreads();
        if (kc + STAGES - 1 < kc_end) {
            load_stage(kc + STAGES - 1);
        }
        cp_async_commit();

        const uint8_t  * st  = smem + (kc % STAGES)*SB;
        const uint32_t * tw  = (const uint32_t *) (st + mw*CHB);
        const half     * sd  = (const half *) (st + GEMM_SLABS*CHB + mw*GSC_BYTES);
        const uint8_t  * sx  = st + WSB;
        const float    * sxd = (const float *) (sx + BN*XS);

        if constexpr (J_MAJOR) {
            int p[NTI][4] = {};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                uint32_t a[4];
                if constexpr (WHOLE) {
                    const k5win pa = kr_win<2>(g, 1), pb = kr_win<2>(g + 8, 1);
                    const uint32_t * tile = tw + (4*j + t)*8;
                    levels8_k2<lay_mul<LAY>()>(__funnelshift_l(tile[pa.w1], tile[pa.w0], pa.sh), a[0], a[2]);
                    levels8_k2<lay_mul<LAY>()>(__funnelshift_l(tile[pb.w1], tile[pb.w0], pb.sh), a[1], a[3]);
                } else {
                    a_regs_lay<LAY>(tw, j, g, t, k5a, k5b, a);
                }
#pragma unroll
                for (int nt = 0; nt < NTI; ++nt) {
                    const int c = nt*8 + g;
                    if constexpr (WHOLE && !XPERM) {
                        const uint8_t * x = sx + c*XS + 64*(t & 1) + 4*(t >> 1) + j*8;
                        mma_s8(p[nt], a, *(const uint32_t *) x, *(const uint32_t *) (x + 32));
                    } else {
                        const int o = t*32 + (j ^ (SWAP8 ? ((c >> 1) & 1) : 0))*8;
                        const int xo = XOR_X ? ((o/16) ^ (c & 7))*16 + (o & 15) : o;
                        const uint2 x = *(const uint2 *) (sx + c*XS + xo);
                        mma_s8(p[nt], a, x.x, x.y);
                    }
                }
            }
            const float d0 = __half2float(sd[g]);
            const float d1 = __half2float(sd[g + 8]);
#pragma unroll
            for (int nt = 0; nt < NTI; ++nt) {
                const float dx0 = sxd[nt*8 + 2*t];
                const float dx1 = sxd[nt*8 + 2*t + 1];
                acc[nt][0] += magic_i2f(p[nt][0]) * (d0*dx0);
                acc[nt][1] += magic_i2f(p[nt][1]) * (d0*dx1);
                acc[nt][2] += magic_i2f(p[nt][2]) * (d1*dx0);
                acc[nt][3] += magic_i2f(p[nt][3]) * (d1*dx1);
            }
        } else {
            uint32_t a[STREAM_A ? 1 : 4][4];
            if constexpr (PREDECODED) {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const uint4 v = ((const uint4 *) tw)[j*32 + lane];
                    a[j][0] = v.x;
                    a[j][1] = v.y;
                    a[j][2] = v.z;
                    a[j][3] = v.w;
                }
            } else if constexpr (N_WARPS == 1) {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    a_regs_lay<LAY>(tw, j, g, t, k5a, k5b, a[j]);
                }
            } else {
                // Each N warp decodes part of A. All N warps reuse the same exact s8 fragments.
                uint32_t * decoded = (uint32_t *) (smem + STAGES*SB) + mw*4*4*32;
#pragma unroll
                for (int j = 0; j < 4/N_WARPS; ++j) {
                    const int aj = j*N_WARPS + nw;
                    uint32_t v[4];
                    a_regs_lay<LAY>(tw, aj, g, t, k5a, k5b, v);
#pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        decoded[(aj*4 + r)*32 + lane] = v[r];
                    }
                }
                __syncthreads();
                if constexpr (!STREAM_A) {
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
#pragma unroll
                        for (int r = 0; r < 4; ++r) {
                            a[j][r] = decoded[(j*4 + r)*32 + lane];
                        }
                    }
                }
            }
            const float d0 = __half2float(sd[g]);
            const float d1 = __half2float(sd[g + 8]);

#pragma unroll
            for (int nb = 0; nb < NTI; nb += NTB) {
                if constexpr (ID) {
                    if (idm.tail_skip && (nw*NTI + nb)*8 >= N) {
                        continue;   // warp-uniform (block-uniform at N_WARPS=1): this tile has no token in columns [(nw*NTI + nb)*8, +NTB*8)
                    }
                }
                uint4 xf[NTB][2];
                float dx[NTB][2];
#pragma unroll
                for (int u = 0; u < NTB; ++u) {
                    const int c = (nw*NTI + nb + u)*8 + g;
                    const int p0 = PREDECODED ? (2*t) ^ (c & 7) : 2*t;
                    const int p1 = PREDECODED ? (2*t + 1) ^ (c & 7) : 2*t + 1;
                    xf[u][0] = *(const uint4 *) (sx + c*XS + p0*16);
                    xf[u][1] = *(const uint4 *) (sx + c*XS + p1*16);
                    dx[u][0] = sxd[(nw*NTI + nb + u)*8 + 2*t + 0];
                    dx[u][1] = sxd[(nw*NTI + nb + u)*8 + 2*t + 1];
                }
                int p[NTB][4];
#pragma unroll
                for (int u = 0; u < NTB; ++u)
#pragma unroll
                    for (int i = 0; i < 4; ++i) p[u][i] = 0;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    if constexpr (STREAM_A) {
                        const uint32_t * decoded = (const uint32_t *) (smem + STAGES*SB) + mw*4*4*32;
#pragma unroll
                        for (int r = 0; r < 4; ++r) {
                            a[0][r] = decoded[(j*4 + r)*32 + lane];
                        }
                    }
#pragma unroll
                    for (int u = 0; u < NTB; ++u) {
                        const uint4 & xv = xf[u][j >> 1];
                        mma_s8(p[u], a[STREAM_A ? 0 : j], (j & 1) ? xv.z : xv.x, (j & 1) ? xv.w : xv.y);
                    }
                }
#pragma unroll
                for (int u = 0; u < NTB; ++u) {
                    acc[nb + u][0] += magic_i2f(p[u][0]) * (d0*dx[u][0]);
                    acc[nb + u][1] += magic_i2f(p[u][1]) * (d0*dx[u][1]);
                    acc[nb + u][2] += magic_i2f(p[u][2]) * (d1*dx[u][0]);
                    acc[nb + u][3] += magic_i2f(p[u][3]) * (d1*dx[u][1]);
                }
            }
        }
    }
    cp_async_wait<0>();

    if (slab0 + mw >= nslab) {
        return;
    }
    const int r = (slab0 + mw)*16 + g;
    auto ycol = [&](int c) -> int64_t { if constexpr (ID) { return scol[c]; } else { return n0 + c; } };
#pragma unroll
    for (int nt = 0; nt < NTI; ++nt) {
        const int c = (nw*NTI + nt)*8 + 2*t;
        if (n0 + c < N) {
            const int64_t y = ycol(c);
            Y[y*ldy + r]           = acc[nt][0];
            Y[y*ldy + r + 8]       = acc[nt][2];
        }
        if (n0 + c + 1 < N) {
            const int64_t y = ycol(c + 1);
            Y[y*ldy + r]     = acc[nt][1];
            Y[y*ldy + r + 8] = acc[nt][3];
        }
    }
}

// ID = true: grid.y = max_tiles (an upper bound of the idmap's token tiles; blocks past hdr[1] exit), N unused
template <int BN, int STAGES = 3, int NTB = 4, int LAY = LAY_AIT4_U, int XSH = 1, bool ID = false, int N_WARPS = 1, int M_SLABS = GEMM_SLABS, bool PREDECODED = false, int MINB = 1, bool STREAM_A = false, bool J_MAJOR = false, bool X8 = false, bool WHOLE = false, bool SPLIT = false, bool SWAP8 = false, bool FIXED_LOAD = false, bool XPERM = false, bool XOR_X = false>
void launch_gemm(const uint8_t * W, const int8_t * Xq, const float * Xs, float * Y, int64_t ldy,
                        int M, int N, int K, cudaStream_t stream, const idmap & idm = idmap{}, int max_tiles = 0, const int8_t * decoded_weights = nullptr, int split_k = 1) {
    constexpr int decoded = N_WARPS > 1 ? M_SLABS*4*4*32*4 : 0;
    constexpr int smem = STAGES*gemm_stage_bytes<BN, LAY, M_SLABS, PREDECODED, X8, XOR_X>() + decoded;
    static bool attr_set[64] = {};
    int dev = 0;
    CUDA_CHECK_AI4K(cudaGetDevice(&dev));
    if (!attr_set[dev & 63]) {
        CUDA_CHECK_AI4K(cudaFuncSetAttribute(gemm<BN, STAGES, NTB, LAY, XSH, ID, N_WARPS, M_SLABS, PREDECODED, MINB, STREAM_A, J_MAJOR, X8, WHOLE, SPLIT, SWAP8, FIXED_LOAD, XPERM, XOR_X>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
        attr_set[dev & 63] = true;
    }
    const dim3 grid((M/16 + M_SLABS - 1)/M_SLABS, ID ? max_tiles : (N + BN - 1)/BN, SPLIT ? split_k : 1);
    static const bool report = getenv("GGML_CUDA_AI23_RESOURCE") && atoi(getenv("GGML_CUDA_AI23_RESOURCE"));
    static bool reported[64] = {};
    if (report && !reported[dev & 63]) {
        cudaFuncAttributes attr;
        int blocks = 0, reserved = 0, sm_shared = 0;
        CUDA_CHECK_AI4K(cudaFuncGetAttributes(&attr, gemm<BN, STAGES, NTB, LAY, XSH, ID, N_WARPS, M_SLABS, PREDECODED, MINB, STREAM_A, J_MAJOR, X8, WHOLE, SPLIT, SWAP8, FIXED_LOAD, XPERM, XOR_X>));
        CUDA_CHECK_AI4K(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, gemm<BN, STAGES, NTB, LAY, XSH, ID, N_WARPS, M_SLABS, PREDECODED, MINB, STREAM_A, J_MAJOR, X8, WHOLE, SPLIT, SWAP8, FIXED_LOAD, XPERM, XOR_X>, M_SLABS*N_WARPS*32, smem));
        CUDA_CHECK_AI4K(cudaDeviceGetAttribute(&reserved, cudaDevAttrReservedSharedMemoryPerBlock, dev));
        CUDA_CHECK_AI4K(cudaDeviceGetAttribute(&sm_shared, cudaDevAttrMaxSharedMemoryPerMultiprocessor, dev));
        fprintf(stderr, "AI23 resource BN=%d ST=%d LAY=%d NW=%d MS=%d MINB=%d J=%d X8=%d WHOLE=%d SPLIT=%d SWAP8=%d FIXED_LOAD=%d XPERM=%d XOR_X=%d REG=%d STATIC_SHARED=%zu DYNAMIC_SHARED=%d RESERVED_SHARED=%d SM_SHARED=%d LOCAL=%zu ACTIVE_BLOCKS=%d GRID=%u,%u,%u\n",
                BN, STAGES, LAY, N_WARPS, M_SLABS, MINB, J_MAJOR, X8, WHOLE, SPLIT, SWAP8, FIXED_LOAD, XPERM, XOR_X, attr.numRegs, attr.sharedSizeBytes, smem, reserved, sm_shared, attr.localSizeBytes, blocks, grid.x, grid.y, grid.z);
        reported[dev & 63] = true;
    }
    gemm<BN, STAGES, NTB, LAY, XSH, ID, N_WARPS, M_SLABS, PREDECODED, MINB, STREAM_A, J_MAJOR, X8, WHOLE, SPLIT, SWAP8, FIXED_LOAD, XPERM, XOR_X><<<grid, M_SLABS*N_WARPS*32, smem, stream>>>(W, Xq, Xs, Y, ldy, M, N, K, idm, decoded_weights, split_k);
}

// Split-K partials keep float accumulation; only the final sum order changes.
// [L2HINT] discard (GGML_CUDA_L2_HINTS & 1): a full warp of 32 consecutive i reads exactly one 128 B line of each split
// when partial is 128 B aligned and size % 32 == 0; lane 0 then drops those lines from L2 without write-back (the
// partials are dead pool scratch). Any other warp, or another alignment, discards nothing.
static __global__ void split_k_reduce(const float * partial, float * Y, int64_t size, int splits, bool discard = false) {
    const int64_t i = (int64_t) blockIdx.x*blockDim.x + threadIdx.x;
    if (i < size) {
        float sum = partial[i];
        for (int s = 1; s < splits; ++s) sum += partial[(int64_t) s*size + i];
        Y[i] = sum;
    }
    if (discard) {
        const int64_t i0 = i & ~(int64_t) 31;
        if (((uintptr_t) partial & 127) == 0 && (size & 31) == 0 && i0 + 32 <= size) {
            __syncwarp();
            if ((threadIdx.x & 31) == 0) {
                for (int s = 0; s < splits; ++s) {
                    ggml_cuda_l2_discard_range(partial + (int64_t) s*size + i0, 128, 0, 1);
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Decode / verify (N <= 8). Block = one slab (16 rows), MMV_WARPS warps take chunks warp, warp + MMV_WARPS, ...
// Per warp a cp.async ring of STAGES stages; a stage holds the chunk's 16 tiles (1 KB), the 16 rows' scale pair words
// (64 B), the 8 tokens' activation scales (32 B) and, with XREG = false, the activation tile in the lane's own fragment
// order (lane l: token l/4, bytes (l%4)*32..+31 of the chunk -> [h][lane][16 B], 1 KB). With XREG = true (default)
// each lane reads its own 32 activation bytes with ld.global.nc one chunk ahead into registers instead: the stage
// shrinks to 1120 B, so twice as many blocks fit per SM (fewer partial waves at M = 5120 / 6144).

constexpr int MMV_WARPS = 4;
// GGML_CUDA_AI4_MMV_WARPS (2, 4, 8) and GGML_CUDA_AI4_MMV_MINB (2, 4, 6, 8) select other
// instances of the stages-2 register kernel. Unset stays at 4 warps and 6 min blocks.
// 8 warps with min blocks 8 does not fit sm_86 launch_bounds (48 warps / 1536 threads per SM)
// and is not instantiated. Stages 3/4 and the shared-memory activation path stay on this default.

template <bool XREG, int LAY = LAY_AIT4_U>
constexpr __host__ __device__ int mmv_stage_bytes() { return ch_bytes<LAY>() + 64 + 32 + (XREG ? 0 : 1024); }

template <int STAGES, bool XREG, int LAY = LAY_AIT4_U, int WARPS = MMV_WARPS>
constexpr __host__ __device__ int mmv_smem_bytes() { return WARPS*STAGES*mmv_stage_bytes<XREG, LAY>(); }

// [INKDENSE] the mmv body with the slab passed in: mmv uses blockIdx.x, mmv_grp a block's slab within its group member
template <int STAGES, int MINB, bool XREG, int LAY, int XSH, bool ID, int WARPS>
static __device__ __forceinline__ void mmv_body(
        const uint8_t * __restrict__ W, const int8_t * __restrict__ Xq, const float * __restrict__ Xs,
        float * __restrict__ Y, int64_t ldy, int M, int N, int K, const idmap & idm, const int slab) {
    constexpr int MMV_WARPS = WARPS;   // body below is written against this name
    static_assert(WARPS >= 2, "ai4 mmv needs at least 2 warps");
    static_assert(WARPS * 32 <= 1024, "ai4 mmv block");
    static_assert(WARPS * MINB <= 48, "ai4 mmv launch_bounds warps");
    static_assert(WARPS * 32 * MINB <= 1536, "ai4 mmv launch_bounds threads");
    constexpr int ST  = mmv_stage_bytes<XREG, LAY>();
    constexpr int CHB = ch_bytes<LAY>();
    constexpr int OSC = CHB + (XREG ? 0 : 1024);   // offset of the scale words in a stage
    extern __shared__ __align__(16) uint8_t smem[];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int g = lane >> 2, t = lane & 3;
    const int nk = K/RQ4_CHUNK;
    const int XSN = K >> (7 + XSH);
    const int * prow = nullptr;
    const int * pcol = nullptr;
    if constexpr (lay_pair<LAY>()) {
        pair_tab_fill(threadIdx.x, WARPS*32);
        __syncthreads();
    }
    if constexpr (ID) {
        // grid.y = token tile of MMV_ID_BN pairs (ids_helper with bn = MMV_ID_BN); the tile's pairs are the columns. With
        // distinct expert ids per token (top-k routing) every expert has <= n_tok <= 8 pairs, so tile = active expert.
        // Duplicate ids give an expert more than 8 pairs; its extra tiles are further blocks instead of unwritten columns.
        if ((int) blockIdx.y >= idm.hdr[1]) {
            return;
        }
        const int a  = idm.tiles[2*blockIdx.y];
        const int o  = idm.off[a] + idm.tiles[2*blockIdx.y + 1];
        N    = min(MMV_ID_BN, idm.off[a + 1] - o);
        W   += (int64_t) idm.exps[a]*idm.nb02;
        prow = idm.rows + o;
        pcol = idm.cols + o;
    }
    auto xrow = [&](int c) -> int64_t { if constexpr (ID) { return prow[c]; } else { return c; } };
    const uint8_t * ws = W + (int64_t) slab*slab_bytes_l<LAY>(K);
    const k5win k5a = lay_win<LAY>(g, t & 1), k5b = lay_win<LAY>(g + 8, t & 1);
    (void) k5a; (void) k5b;
    uint8_t * ring = smem + warp*STAGES*ST;

    const bool has_n = g < N;
    const int8_t * xr = Xq + (has_n ? xrow(g) : 0)*K + t*32;
    // activation scale pointer of the token this lane loads (lanes 16..23 load tokens 0..7)
    const float * xsr = Xs + ((lane >= 16 && lane < 24 && lane - 16 < N) ? xrow(lane - 16) : 0)*XSN;

    const int nmy = (nk - warp + MMV_WARPS - 1)/MMV_WARPS;   // chunks of this warp (unequal when nk % 4 != 0, e.g. K = 640)
    const bool     l2_ef  = idm.l2_ef;   // [L2HINT] uniform per launch
    const uint64_t l2_pol = l2_ef ? ggml_cuda_l2_policy_evict_first() : 0;

    auto load = [&](int i) {
        const int kc = warp + i*MMV_WARPS;
        uint8_t * st = ring + (i % STAGES)*ST;
        const uint8_t * tiles = ws + chunk_off<LAY>(kc);
        // CHB/16 pieces of 16 B: 32 (k = 2), 48 (k = 3), 64 (k = 4), 80 (k = 5)
        constexpr int CHP = CHB/16;
#pragma unroll
        for (int r = 0; r < (CHP + 31)/32; ++r) {
            if (CHP % 32 == 0 || lane + 32*r < CHP) {
                if (l2_ef) {
                    ggml_cuda_cp_async16_policy(st + r*512 + lane*16, tiles + r*512 + lane*16, l2_pol);
                } else {
                    cp_async16(st + r*512 + lane*16, tiles + r*512 + lane*16, true);
                }
            }
        }
        if constexpr (!XREG) {
            const int8_t * xc = xr + (int64_t) kc*RQ4_CHUNK;
            cp_async16(st + CHB + lane*16,       has_n ? (const void *) xc        : (const void *) Xq, has_n);
            cp_async16(st + CHB + 512 + lane*16, has_n ? (const void *) (xc + 16) : (const void *) Xq, has_n);
        }
        if (lane < 16) {
            // the unit's d[16]: 8 words
            if (lane < 8) {
                cp_async4(st + OSC + lane*4, ws + sc_off<LAY>(kc) + lane*4, true);
            }
        } else if (lane < 24) {
            const int n = lane - 16;
            const bool ok = n < N;
            cp_async4(st + OSC + 64 + n*4, ok ? (const void *) (xsr + (kc >> XSH)) : (const void *) Xs, ok);
        }
    };
    auto ldx = [&](int i, uint4 & v0, uint4 & v1) {
        if (has_n && i < nmy) {
            const uint4 * src = (const uint4 *) (xr + (int64_t) (warp + i*MMV_WARPS)*RQ4_CHUNK);
            v0 = __ldg(src);
            v1 = __ldg(src + 1);
        } else {
            v0 = make_uint4(0, 0, 0, 0);
            v1 = v0;
        }
    };

#pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
        if (s < nmy) {
            load(s);
        }
        cp_async_commit();
    }
    uint4 nx0, nx1;
    if constexpr (XREG) {
        ldx(0, nx0, nx1);
    }

    float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    for (int i = 0; i < nmy; ++i) {
        cp_async_wait<STAGES - 2>();
        __syncwarp();
        if (i + STAGES - 1 < nmy) {
            load(i + STAGES - 1);
        }
        cp_async_commit();

        const int kc = warp + i*MMV_WARPS;
        const uint8_t * st = ring + (i % STAGES)*ST;
        const uint32_t * tw = (const uint32_t *) st;
        uint4 x0, x1;
        if constexpr (XREG) {
            x0 = nx0; x1 = nx1;
            ldx(i + 1, nx0, nx1);
        } else {
            x0 = *(const uint4 *) (st + CHB + lane*16);
            x1 = *(const uint4 *) (st + CHB + 512 + lane*16);
        }
        const half * sdw = (const half *) (st + OSC);
        const float * sdx = (const float *) (st + OSC + 64);
        const float d0  = __half2float(sdw[g]);
        const float d1  = __half2float(sdw[g + 8]);
        const float dx0 = sdx[2*t], dx1 = sdx[2*t + 1];

        // two independent IMMA chains (j = 0, 1 and j = 2, 3), summed exactly in int32 (|sum| <= 128*128*128)
        int p[4] = { 0, 0, 0, 0 };
        int q[4] = { 0, 0, 0, 0 };
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            uint32_t a[4];
            a_regs_lay<LAY>(tw, j, g, t, k5a, k5b, a);
            const uint4 & xv = j < 2 ? x0 : x1;
            if (j < 2) {
                mma_s8(p, a, (j & 1) ? xv.z : xv.x, (j & 1) ? xv.w : xv.y);
            } else {
                mma_s8(q, a, (j & 1) ? xv.z : xv.x, (j & 1) ? xv.w : xv.y);
            }
        }
        acc[0] += magic_i2f(p[0] + q[0]) * (d0*dx0);
        acc[1] += magic_i2f(p[1] + q[1]) * (d0*dx1);
        acc[2] += magic_i2f(p[2] + q[2]) * (d1*dx0);
        acc[3] += magic_i2f(p[3] + q[3]) * (d1*dx1);
    }
    cp_async_wait<0>();

    __shared__ float red[MMV_WARPS - 1][4][32];
    if (warp > 0) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            red[warp - 1][i][lane] = acc[i];
        }
    }
    __syncthreads();
    if (warp == 0) {
#pragma unroll
        for (int w = 0; w < MMV_WARPS - 1; ++w) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                acc[i] += red[w][i][lane];
            }
        }
        const int r = slab*16 + g;
        const int c = 2*t;
        auto ycol = [&](int cc) -> int64_t { if constexpr (ID) { return pcol[cc]; } else { return cc; } };
        if (c < N) {
            const int64_t y = ycol(c);
            Y[y*ldy + r]           = acc[0];
            Y[y*ldy + r + 8]       = acc[2];
        }
        if (c + 1 < N) {
            const int64_t y = ycol(c + 1);
            Y[y*ldy + r]     = acc[1];
            Y[y*ldy + r + 8] = acc[3];
        }
    }
    (void) M;
}

template <int STAGES, int MINB, bool XREG, int LAY, int XSH, bool ID, int WARPS = MMV_WARPS>
static __global__ void __launch_bounds__(WARPS*32, MINB) mmv(
        const uint8_t * __restrict__ W, const int8_t * __restrict__ Xq, const float * __restrict__ Xs,
        float * __restrict__ Y, int64_t ldy, int M, int N, int K, const idmap idm) {
    mmv_body<STAGES, MINB, XREG, LAY, XSH, ID, WARPS>(W, Xq, Xs, Y, ldy, M, N, K, idm, blockIdx.x);
}

// [INKDENSE] grouped dense mmv: up to MMV_GRP_MAX products of one layout and K that read the same activations
// (Inkling q / gate / rel / k / v of one visit) in one launch. Block b runs member s = the last with s0[s] <= b, slab
// b - s0[s]: the same per-slab arithmetic as one mmv launch per member, so the outputs are bitwise equal.
constexpr int MMV_GRP_MAX = 8;
struct mmv_group {
    const uint8_t * W[MMV_GRP_MAX];
    float *         Y[MMV_GRP_MAX];
    int             M[MMV_GRP_MAX];
    int             s0[MMV_GRP_MAX + 1];   // first block of each member; s0[n] = total blocks
    int             n;
    bool            l2_ef = false;         // [L2HINT] set by launch_mmv_grp
};

template <int STAGES, int MINB, bool XREG, int LAY, int XSH, int WARPS = MMV_WARPS>
static __global__ void __launch_bounds__(WARPS*32, MINB) mmv_grp(
        const mmv_group grp, const int8_t * __restrict__ Xq, const float * __restrict__ Xs, int N, int K) {
    const int b = blockIdx.x;
    int s = 0;
#pragma unroll
    for (int j = 1; j < MMV_GRP_MAX; ++j) {
        if (j < grp.n && b >= grp.s0[j]) {
            s = j;
        }
    }
    idmap idm{};
    idm.l2_ef = grp.l2_ef;
    mmv_body<STAGES, MINB, XREG, LAY, XSH, false, WARPS>(grp.W[s], Xq, Xs, grp.Y[s], grp.M[s], grp.M[s], N, K, idm,
                                                         b - grp.s0[s]);
}

template <int STAGES = 2, int MINB = 6, bool XREG = true, int LAY = LAY_AIT4_U, int XSH = 1, int WARPS = MMV_WARPS>
static void launch_mmv_grp(const mmv_group & grp, const int8_t * Xq, const float * Xs, int N, int K, cudaStream_t stream) {
    constexpr int smem = mmv_smem_bytes<STAGES, XREG, LAY, WARPS>();
    static bool attr_set[64] = {};
    int dev = 0;
    CUDA_CHECK_AI4K(cudaGetDevice(&dev));
    if (!attr_set[dev & 63]) {
        CUDA_CHECK_AI4K(cudaFuncSetAttribute(mmv_grp<STAGES, MINB, XREG, LAY, XSH, WARPS>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
        attr_set[dev & 63] = true;
    }
    if (ggml_cuda_l2_weight_ef_on()) {
        ggml_cuda_l2_count(GGML_CUDA_L2S_MMV_GRP, N);
        mmv_group g2 = grp;
        g2.l2_ef = true;
        mmv_grp<STAGES, MINB, XREG, LAY, XSH, WARPS><<<grp.s0[grp.n], WARPS*32, smem, stream>>>(g2, Xq, Xs, N, K);
        return;
    }
    mmv_grp<STAGES, MINB, XREG, LAY, XSH, WARPS><<<grp.s0[grp.n], WARPS*32, smem, stream>>>(grp, Xq, Xs, N, K);
}

// ID = true: grid.y = max_experts = an upper bound of the token tiles (ids_max_tiles with bn = MMV_ID_BN; blocks past
// hdr[1] exit); idm must come from ids_helper with bn = MMV_ID_BN; N unused
template <int STAGES = 3, int MINB = 6, bool XREG = true, int LAY = LAY_AIT4_U, int XSH = 1, bool ID = false, int WARPS = MMV_WARPS>
void launch_mmv(const uint8_t * W, const int8_t * Xq, const float * Xs, float * Y, int64_t ldy,
                       int M, int N, int K, cudaStream_t stream, const idmap & idm = idmap{}, int max_experts = 1) {
    constexpr int smem = mmv_smem_bytes<STAGES, XREG, LAY, WARPS>();
    static bool attr_set[64] = {};
    int dev = 0;
    CUDA_CHECK_AI4K(cudaGetDevice(&dev));
    if (!attr_set[dev & 63]) {
        CUDA_CHECK_AI4K(cudaFuncSetAttribute(mmv<STAGES, MINB, XREG, LAY, XSH, ID, WARPS>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
        attr_set[dev & 63] = true;
    }
    const dim3 grid(M/16, ID ? max_experts : 1);
    if (ggml_cuda_l2_weight_ef_on()) { // [L2HINT]
        ggml_cuda_l2_count(GGML_CUDA_L2S_MMV, ID ? 1 : N); // ID: the routed decode GEMV (N unused)
        idmap idm2 = idm;
        idm2.l2_ef = true;
        mmv<STAGES, MINB, XREG, LAY, XSH, ID, WARPS><<<grid, WARPS*32, smem, stream>>>(W, Xq, Xs, Y, ldy, M, N, K, idm2);
        return;
    }
    mmv<STAGES, MINB, XREG, LAY, XSH, ID, WARPS><<<grid, WARPS*32, smem, stream>>>(W, Xq, Xs, Y, ldy, M, N, K, idm);
}

// FEWPORT port 2 (GGML_CUDA_AI4_MMV_CG=1, ai4.cu): mmv with CG column groups of 8 tokens (CG = 2: 9..16, 3: 17..24). The block
// still owns one slab and its warps split the K chunks; each A fragment is decoded once and multiplied with CG B fragments
// (tokens 8 cg + g), so the weights are read once for all N columns with no K-split planes and no reduce launch. Stage =
// chunk tiles + the 16 rows' scale words (64 B) + the 8 CG tokens' activation scales (32 CG B). Exact int32 per chunk as
// mmv / gemm; the float order is mmv's (chunk order per warp, then warps 0..WARPS-1 in shared memory), so 9..24-token
// outputs differ from the gemm / MIDT path by fp32 order only. Repeats are bitwise equal (no atomics). Dense only (no ID).
template <int CG, int LAY>
constexpr __host__ __device__ int mmv_cg_stage_bytes() { return ch_bytes<LAY>() + 64 + 32*CG; }

template <int CG, int STAGES, int MINB, int LAY, int XSH, int WARPS>
static __global__ void __launch_bounds__(WARPS*32, MINB) mmv_cg(
        const uint8_t * __restrict__ W, const int8_t * __restrict__ Xq, const float * __restrict__ Xs,
        float * __restrict__ Y, int64_t ldy, int M, int N, int K) {
    static_assert(CG >= 2 && CG <= 3, "ai4 mmv_cg: 2 or 3 column groups");
    static_assert(WARPS >= 2 && WARPS*32*MINB <= 1536, "ai4 mmv_cg launch bounds");
    constexpr int ST  = mmv_cg_stage_bytes<CG, LAY>();
    constexpr int CHB = ch_bytes<LAY>();
    constexpr int OSC = CHB;   // scale words of a stage
    static_assert(ST % 16 == 0, "stage alignment");
    extern __shared__ __align__(16) uint8_t smem[];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int g = lane >> 2, t = lane & 3;
    const int slab = blockIdx.x;
    const int nk = K/RQ4_CHUNK;
    const int XSN = K >> (7 + XSH);
    if constexpr (lay_pair<LAY>()) {
        pair_tab_fill(threadIdx.x, WARPS*32);
        __syncthreads();
    }
    const uint8_t * ws = W + (int64_t) slab*slab_bytes_l<LAY>(K);
    const k5win k5a = lay_win<LAY>(g, t & 1), k5b = lay_win<LAY>(g + 8, t & 1);
    (void) k5a; (void) k5b;
    uint8_t * ring = smem + warp*STAGES*ST;

    bool has_n[CG];
    const int8_t * xr[CG];
#pragma unroll
    for (int cg = 0; cg < CG; ++cg) {
        has_n[cg] = 8*cg + g < N;
        xr[cg] = Xq + (int64_t) (has_n[cg] ? 8*cg + g : 0)*K + t*32;
    }
    // activation scale of the token this lane loads: lanes 8 .. 8 + 8 CG - 1 load tokens 0 .. 8 CG - 1 (lanes 0..7: the d words)
    const int sn = lane - 8;
    const bool s_ok = sn >= 0 && sn < 8*CG && sn < N;
    const float * xsr = Xs + (int64_t) (s_ok ? sn : 0)*XSN;

    const int nmy = (nk - warp + WARPS - 1)/WARPS;

    auto load = [&](int i) {
        const int kc = warp + i*WARPS;
        uint8_t * st = ring + (i % STAGES)*ST;
        const uint8_t * tiles = ws + chunk_off<LAY>(kc);
        constexpr int CHP = CHB/16;
#pragma unroll
        for (int r = 0; r < (CHP + 31)/32; ++r) {
            if (CHP % 32 == 0 || lane + 32*r < CHP) {
                cp_async16(st + r*512 + lane*16, tiles + r*512 + lane*16, true);
            }
        }
        if (lane < 8) {
            cp_async4(st + OSC + lane*4, ws + sc_off<LAY>(kc) + lane*4, true);
        } else if (sn < 8*CG) {
            cp_async4(st + OSC + 64 + sn*4, s_ok ? (const void *) (xsr + (kc >> XSH)) : (const void *) Xs, s_ok);
        }
    };
    auto ldx = [&](int i, uint4 (&v0)[CG], uint4 (&v1)[CG]) {
#pragma unroll
        for (int cg = 0; cg < CG; ++cg) {
            if (has_n[cg] && i < nmy) {
                const uint4 * src = (const uint4 *) (xr[cg] + (int64_t) (warp + i*WARPS)*RQ4_CHUNK);
                v0[cg] = __ldg(src);
                v1[cg] = __ldg(src + 1);
            } else {
                v0[cg] = make_uint4(0, 0, 0, 0);
                v1[cg] = v0[cg];
            }
        }
    };

#pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
        if (s < nmy) {
            load(s);
        }
        cp_async_commit();
    }
    uint4 nx0[CG], nx1[CG];
    ldx(0, nx0, nx1);

    float acc[CG][4];
#pragma unroll
    for (int cg = 0; cg < CG; ++cg) {
        acc[cg][0] = acc[cg][1] = acc[cg][2] = acc[cg][3] = 0.0f;
    }
    for (int i = 0; i < nmy; ++i) {
        cp_async_wait<STAGES - 2>();
        __syncwarp();
        if (i + STAGES - 1 < nmy) {
            load(i + STAGES - 1);
        }
        cp_async_commit();

        const uint8_t * st = ring + (i % STAGES)*ST;
        const uint32_t * tw = (const uint32_t *) st;
        uint4 x0[CG], x1[CG];
#pragma unroll
        for (int cg = 0; cg < CG; ++cg) {
            x0[cg] = nx0[cg]; x1[cg] = nx1[cg];
        }
        ldx(i + 1, nx0, nx1);
        const half * sdw = (const half *) (st + OSC);
        const float * sdx = (const float *) (st + OSC + 64);
        const float d0  = __half2float(sdw[g]);
        const float d1  = __half2float(sdw[g + 8]);

        // per column group the two IMMA chains of mmv (j = 0, 1 and j = 2, 3), summed exactly in int32
        int p[CG][4], q[CG][4];
#pragma unroll
        for (int cg = 0; cg < CG; ++cg) {
            p[cg][0] = p[cg][1] = p[cg][2] = p[cg][3] = 0;
            q[cg][0] = q[cg][1] = q[cg][2] = q[cg][3] = 0;
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            uint32_t a[4];
            a_regs_lay<LAY>(tw, j, g, t, k5a, k5b, a);
#pragma unroll
            for (int cg = 0; cg < CG; ++cg) {
                const uint4 & xv = j < 2 ? x0[cg] : x1[cg];
                if (j < 2) {
                    mma_s8(p[cg], a, (j & 1) ? xv.z : xv.x, (j & 1) ? xv.w : xv.y);
                } else {
                    mma_s8(q[cg], a, (j & 1) ? xv.z : xv.x, (j & 1) ? xv.w : xv.y);
                }
            }
        }
#pragma unroll
        for (int cg = 0; cg < CG; ++cg) {
            const float dx0 = sdx[8*cg + 2*t], dx1 = sdx[8*cg + 2*t + 1];
            acc[cg][0] += magic_i2f(p[cg][0] + q[cg][0]) * (d0*dx0);
            acc[cg][1] += magic_i2f(p[cg][1] + q[cg][1]) * (d0*dx1);
            acc[cg][2] += magic_i2f(p[cg][2] + q[cg][2]) * (d1*dx0);
            acc[cg][3] += magic_i2f(p[cg][3] + q[cg][3]) * (d1*dx1);
        }
    }
    cp_async_wait<0>();

    __shared__ float red[WARPS - 1][CG*4][32];
    if (warp > 0) {
#pragma unroll
        for (int cg = 0; cg < CG; ++cg) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                red[warp - 1][4*cg + i][lane] = acc[cg][i];
            }
        }
    }
    __syncthreads();
    if (warp == 0) {
#pragma unroll
        for (int w = 0; w < WARPS - 1; ++w) {
#pragma unroll
            for (int cg = 0; cg < CG; ++cg) {
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    acc[cg][i] += red[w][4*cg + i][lane];
                }
            }
        }
        const int r = slab*16 + g;
#pragma unroll
        for (int cg = 0; cg < CG; ++cg) {
            const int c = 8*cg + 2*t;
            if (c < N) {
                Y[(int64_t) c*ldy + r]     = acc[cg][0];
                Y[(int64_t) c*ldy + r + 8] = acc[cg][2];
            }
            if (c + 1 < N) {
                Y[(int64_t) (c + 1)*ldy + r]     = acc[cg][1];
                Y[(int64_t) (c + 1)*ldy + r + 8] = acc[cg][3];
            }
        }
    }
    (void) M;
}

template <int CG, int STAGES = 2, int MINB = 4, int LAY = LAY_AIT4_U, int XSH = 1, int WARPS = MMV_WARPS>
static void launch_mmv_cg(const uint8_t * W, const int8_t * Xq, const float * Xs, float * Y, int64_t ldy,
                          int M, int N, int K, cudaStream_t stream) {
    constexpr int smem = WARPS*STAGES*mmv_cg_stage_bytes<CG, LAY>();
    static bool attr_set[64] = {};
    int dev = 0;
    CUDA_CHECK_AI4K(cudaGetDevice(&dev));
    if (!attr_set[dev & 63]) {
        CUDA_CHECK_AI4K(cudaFuncSetAttribute(mmv_cg<CG, STAGES, MINB, LAY, XSH, WARPS>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
        attr_set[dev & 63] = true;
    }
    mmv_cg<CG, STAGES, MINB, LAY, XSH, WARPS><<<dim3(M/16), WARPS*32, smem, stream>>>(W, Xq, Xs, Y, ldy, M, N, K);
}

// ---------------------------------------------------------------------------------------------
// mmvr (N <= 8, rates 2 and 3, GGML_CUDA_AI23_MMVR): the mmv kernel with the per-chunk overhead taken out of the loop.
//   - the loop is unrolled by STAGES, so every shared-memory stage offset is an immediate, and the global tile / scale /
//     activation pointers advance by compile-time strides (no per-chunk 64-bit offset math, no register copies of the
//     activation double buffer, no zero fill of out-of-range activations: lanes past N read token 0 and are not stored);
//   - KT > 0 is the row length K at compile time (0 = runtime K);
//   - rate 2 (PERM): lane (g, t) decodes whole tile rows: IMMA j uses tile 4j + t, rows g and g + 8, columns 0..3 (a[0], a[1])
//     and 4..7 (a[2], a[3]). One 32-bit window per row holds all 8 states (shifts 14, 12, .., 0), so 8 weights cost
//     3 SHF + 8 LOP3/PRMT extracts + 8 IMAD + 8 DP4A + 6 PRMT + 1 SHF + 2 LDS instead of 2 x (4 + 3 + 4 + 4 + 3 + 1 + 2).
//     The activations follow: B register h of IMMA j for lane t' is word 2j + (t' >> 1) of the fragment block of lane
//     2(t' & 1) + h (8 four-byte loads per chunk instead of 2 sixteen-byte ones).
//   - rate 3 keeps the mmv fragment mapping (two 4-symbol windows per row).

template <uint32_t MULT>
static __device__ __forceinline__ void levels8_k2(const uint32_t f, uint32_t & lo, uint32_t & hi) {
    const uint32_t v = f >> 2, w = f >> 4, x = f >> 6;
    const uint32_t s0 = __byte_perm(x, 0u, 0x4421), s1 = __byte_perm(w, 0u, 0x4421);
    const uint32_t s2 = __byte_perm(v, 0u, 0x4421), s3 = __byte_perm(f, 0u, 0x4421);
    const uint32_t s4 = x & 0xFFFFu, s5 = w & 0xFFFFu, s6 = v & 0xFFFFu, s7 = f & 0xFFFFu;
    constexpr uint32_t C = 128u - 32768u;
    const uint32_t r0 = dp4a_u32(s0*MULT, 0x40404040u, C);
    const uint32_t r1 = dp4a_u32(s1*MULT, 0x40404040u, C);
    const uint32_t r2 = dp4a_u32(s2*MULT, 0x40404040u, C);
    const uint32_t r3 = dp4a_u32(s3*MULT, 0x40404040u, C);
    const uint32_t r4 = dp4a_u32(s4*MULT, 0x40404040u, C);
    const uint32_t r5 = dp4a_u32(s5*MULT, 0x40404040u, C);
    const uint32_t r6 = dp4a_u32(s6*MULT, 0x40404040u, C);
    const uint32_t r7 = dp4a_u32(s7*MULT, 0x40404040u, C);
    lo = __byte_perm(__byte_perm(r0, r1, 0x0051), __byte_perm(r2, r3, 0x0051), 0x5410);
    hi = __byte_perm(__byte_perm(r4, r5, 0x0051), __byte_perm(r6, r7, 0x0051), 0x5410);
}

template <int XSH, bool PERM>
static __device__ __forceinline__ void ai23_quant_frag(const float * x, int chunk_half, uint32_t (&xv)[8], float & d) {
    const int lane = threadIdx.x & 31;
    const int l = lane & (XSH ? 31 : 15);
    const float4 u0 = ((const float4 *) x)[2*l];
    const float4 u1 = ((const float4 *) x)[2*l + 1];
    float v[8] = {u0.x, u0.y, u0.z, u0.w, u1.x, u1.y, u1.z, u1.w};
    const uint32_t sw = rq4::d_sign_bits[l >> 2] >> ((l & 3)*8);
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        if ((sw >> e) & 1) v[e] = -v[e];
    }
#pragma unroll
    for (int h = 1; h < 8; h <<= 1) {
#pragma unroll
        for (int i = 0; i < 8; i += 2*h) {
#pragma unroll
            for (int j = i; j < i + h; ++j) {
                const float a = v[j], b = v[j + h];
                v[j] = a + b; v[j + h] = a - b;
            }
        }
    }
#pragma unroll
    for (int m = 1; m < (XSH ? 32 : 16); m <<= 1) {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const float o = __shfl_xor_sync(0xffffffff, v[e], m);
            v[e] = (l & m) ? (o - v[e]) : (v[e] + o);
        }
    }
    float amax = 0.0f;
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        v[e] *= XSH ? 1.0f/16.0f : 0.08838834764831845f;
        amax = fmaxf(amax, fabsf(v[e]));
    }
#pragma unroll
    for (int m = XSH ? 16 : 8; m > 0; m >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, m));
    }
    d = amax/127.0f;
    const float id = amax > 0.0f ? 127.0f/amax : 0.0f;
    uint32_t w[2] = {0, 0};
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        const int qi = __float2int_rn(v[e]*id);
        w[e >> 2] |= ((uint32_t) (qi & 0xff)) << ((e & 3)*8);
    }
    const int t = lane & 3;
    const int half = XSH ? chunk_half*16 : 0;
    if constexpr (PERM) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            xv[j] = __shfl_sync(0xffffffff, w[0], half + 4*j + t);
            xv[j + 4] = __shfl_sync(0xffffffff, w[1], half + 4*j + t);
        }
    } else {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int source = half + 2*i + (t >> 1);
            const uint32_t lo = __shfl_sync(0xffffffff, w[0], source);
            const uint32_t hi = __shfl_sync(0xffffffff, w[1], source);
            xv[i] = (t & 1) ? hi : lo;
        }
    }
}

// byte offset of a warp's c-th chunk from its first chunk (tiles and scale header advance together)
template <int LAY, int WARPS>
constexpr __host__ __device__ int64_t mmvr_toff(int c) { return (int64_t) c*WARPS*u_bytes<LAY>(); }
template <int LAY, int WARPS>
constexpr __host__ __device__ int64_t mmvr_soff(int c) { return (int64_t) c*WARPS*u_bytes<LAY>(); }

struct mmvr_group {
    int n;
    int rows[MMV_ID_BN];
    int cols[MMV_ID_BN];
};

static __device__ __forceinline__ int dp4a_us(uint32_t a, uint32_t b, int c) {
    int r;
    asm("dp4a.u32.s32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(c));
    return r;
}

template <int LAY, int XSH, bool ID, int KT, int STAGES = 2, int WARPS = 4, int MINB = 6, bool DIRECT = false, bool FUSED_X = false, int SPLITS = 1, int LOOP_UNROLL = 1, bool SINGLE_N = false, bool SPW = false, bool GROUPED = false, bool FD8 = false>
static __device__ __forceinline__ void mmvr_body(
        const uint8_t * __restrict__ W, const int8_t * __restrict__ Xq, const float * __restrict__ Xs,
        float * __restrict__ Y, int64_t ldy, int M, int N, int Kr, const idmap idm,
        const mmvr_group * group = nullptr, int bx = -1, int slab_ov = -1) {
    static_assert(!SINGLE_N || !ID || DIRECT, "single-column dense or direct scope");
    constexpr int KR = lay_rate<LAY>();
    static_assert(SPLITS == 1 || (!ID && WARPS == 4 && (KT == 5120 || KT == 17408)), "small split scope");
    static_assert(!FUSED_X || DIRECT, "fused activation needs direct ids");
    static_assert(KR == 2 || KR == 3 || KR == 4, "mmvr: rates 2, 3 and 4");
    static_assert(!SPW || (ID && DIRECT && SPLITS == 1 && !FUSED_X), "slab-per-warp scope");
    static_assert(!GROUPED || ((SPW || (ID && DIRECT)) && !SINGLE_N), "grouped scope: slab-per-warp or split-K");
    constexpr int CW = SPW ? 1 : WARPS;
    static_assert(STAGES % 2 == 0, "mmvr: even stages (activation double buffer)");
    static_assert(WARPS >= 2 && (WARPS & (WARPS - 1)) == 0 && WARPS <= 16, "mmvr warps");
    // FD8 (GGML_CUDA_AI4_FD, rate 4): the rate-2 whole-row lane map (PERM) with one 4-bit tile row per word: row r's
    // columns 4..7 are word r (states at shifts 12..0) and columns 0..3 the half-word pair (r - 1, r), so 8 states cost
    // 2 LDS + 1 PRMT instead of 4 LDS + 2 SHF. MMA rows stay g / g + 8. Same integers per chunk: same bits.
    static_assert(!FD8 || (KR == 4 && ID && DIRECT && !FUSED_X && !GROUPED && !lay_pair<LAY>()), "FD8 scope: 4-bit direct experts");
    constexpr bool PERM = KR == 2 || FD8;
    constexpr int  CHB  = ch_bytes<LAY>();
    constexpr int  ST   = mmv_stage_bytes<true, LAY>();
    constexpr int  OSC  = CHB;
    constexpr int  TW   = 4*KR;                 // words per tile
    const int K = KT > 0 ? KT : Kr;
    extern __shared__ __align__(16) uint8_t smem[];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int g = lane >> 2, t = lane & 3;
    // bx overrides the slab block index (paired launches stack two projections along x).
    const int bxi = bx >= 0 ? bx : (int) blockIdx.x;
    // slab_ov >= 0: the caller picks this warp's slab (paired-warp launches give two warps one slab).
    const int slab = SPW ? (slab_ov >= 0 ? slab_ov : bxi*WARPS + warp) : bxi;
    // Pair layouts: slabs past M keep running the table copy and its barrier (no work), so the block barrier is uniform.
    bool dead = false;
    if constexpr (SPW) {
        dead = slab >= M/16;
        if (dead && !lay_pair<LAY>()) {
            return;
        }
    }
    if constexpr (DIRECT && !GROUPED) {
        if (idm.glu && !dead && (SPW ? lane == 0 : threadIdx.x == 0)) {
            const int64_t col = (int64_t) blockIdx.z*idm.direct_n_used + blockIdx.y;
            g_ai4k_glu_count[(idm.filter_val ? GLU_PAIR_TILES : 0) + col*(M/16) + slab] = 0;
        }
    }
    const int nk = K/RQ4_CHUNK;
    const int XSN = K >> (7 + XSH);
    const int * prow = nullptr;
    const int * pcol = nullptr;
    int direct_row = 0;
    int direct_e = -1;
    if constexpr (DIRECT) {
        static_assert(ID, "mmvr direct ids");
        const int u = blockIdx.y;
        const int tok = blockIdx.z;
        const int native = *(const int *) (idm.direct_ids + u*idm.direct_nb0 + tok*idm.direct_nb1);
        const int e = idm.direct_map ?
                (native >= 0 && native < idm.direct_map_size ? (int) idm.direct_map[native] : -1) : native;
        if (e < 0 || e >= idm.direct_n_expert) {
            // dead pair-layout slabs (slab >= M/16) stay alive only for the table barrier; they own no output rows
            if (idm.direct_zero && !dead && (SPW ? lane < 16 : threadIdx.x < 16)) {
                const int64_t col = (int64_t) tok*idm.direct_n_used + u;
                Y[col*ldy + slab*16 + (SPW ? lane : (int) threadIdx.x)] = 0.0f;
            }
            return;
        }
        if (idm.filter && idm.filter[e] != idm.filter_val) {
            return;
        }
        direct_e = e;
        W = idm.table ? (const uint8_t *) idm.table[e] : W + (int64_t) e*idm.nb02;
        direct_row = tok*idm.direct_ne11 + (idm.direct_ne11 == 1 ? 0 : u);
        if constexpr (GROUPED) {
            N = group->n;
            prow = group->rows;
            pcol = group->cols;
        } else {
            N = 1;
        }
    } else if constexpr (ID) {
        if ((int) blockIdx.y >= idm.hdr[1]) {
            return;
        }
        const int a  = idm.tiles[2*blockIdx.y];
        const int o  = idm.off[a] + idm.tiles[2*blockIdx.y + 1];
        N    = min(MMV_ID_BN, idm.off[a + 1] - o);
        W   += (int64_t) idm.exps[a]*idm.nb02;
        prow = idm.rows + o;
        pcol = idm.cols + o;
    }
    auto xrow = [&](int c) -> int64_t {
        if constexpr (GROUPED) { return prow[c]; }
        else if constexpr (DIRECT) { return direct_row; }
        else if constexpr (ID) { return prow[c]; }
        else { return c; }
    };
    const int kw = SPW ? 0 : warp;
    const uint8_t * ws = W + (int64_t) slab*slab_bytes_l<LAY>(K);
    // first chunk of this warp
    const uint8_t * gt = ws;   // slab base; tiles and scale header of chunk gk come from chunk_off / sc_off (row-scale layouts share one header per 5 chunks)
    const uint8_t * gs = ws;
    int gk = kw;               // absolute chunk index of this warp's current base chunk
    uint8_t * ring = smem + warp*STAGES*ST;

    const bool has_n = g < N;
    bool lean = false;
    if constexpr (SPW && GROUPED && lay_v2<LAY>() && KR == 2) {
        lean = idm.lean && N == 1;
    }
    const int8_t * xr = Xq + (has_n ? xrow(g) : xrow(0))*K + kw*RQ4_CHUNK + (PERM ? 64*(t & 1) + 4*(t >> 1) : t*32);
    const float * xf = FUSED_X ? idm.direct_x + (int64_t) direct_row*K + (warp >> XSH)*(128 << XSH) : nullptr;
    const int  ns = lane - 16;
    const bool sok = lane >= 16 && lane < 24 && ns < N;
    const float * xsr = Xs + (sok ? xrow(ns) : 0)*XSN + (kw >> XSH);
    constexpr int XS_STEP = WARPS >> XSH;       // scale index stride per chunk of a warp (WARPS even)

    // Split boundaries are whole chunk pairs per warp.
    const int group_begin = SPLITS > 1 ? ((KT/(RQ4_CHUNK*WARPS*2))*(int) blockIdx.z/SPLITS)*2 : 0;
    const int group_end = SPLITS > 1 ? ((KT/(RQ4_CHUNK*WARPS*2))*((int) blockIdx.z + 1)/SPLITS)*2 : 0;
    const int nmy = SPW ? (dead ? 0 : nk) : SPLITS > 1 ? group_end - group_begin :
                   KT > 0 && (KT/RQ4_CHUNK) % WARPS == 0 ? KT/(RQ4_CHUNK*WARPS) :
                   KT > 0 ? KT/(RQ4_CHUNK*WARPS) + (warp < (KT/RQ4_CHUNK) % WARPS) :
                            (nk - warp + WARPS - 1)/WARPS;
    if constexpr (SPLITS > 1) {
        gk += group_begin*WARPS;
        xr += (int64_t) group_begin*WARPS*RQ4_CHUNK;
        xsr += group_begin*XS_STEP;
        Y += (int64_t) blockIdx.z*M*N;
    }

    // load the chunk c chunks past the current base into stage s
    auto load = [&](const uint8_t * bt, const uint8_t * bs, const float * bx, int c, int s) {
        uint8_t * st = ring + s*ST;
        const uint8_t * tiles = bt + chunk_off<LAY>(gk + c*CW);
        constexpr int CHP = CHB/16;
#pragma unroll
        for (int r = 0; r < (CHP + 31)/32; ++r) {
            if (CHP % 32 == 0 || lane + 32*r < CHP) {
                cp_async16(st + r*512 + lane*16, tiles + r*512 + lane*16, true);
            }
        }
        const bool weight_scale = lane < 8;
        const bool activation_scale = !FUSED_X && lane >= 16 && lane < 24;
        const void * src = weight_scale ? (const void *) (bs + sc_off<LAY>(gk + c*CW) + lane*4)
                                       : sok ? (const void *) (bx + (SPW ? (c >> XSH) : c*XS_STEP)) : (const void *) Xs;
        cp_async4_guard(st + OSC + lane*4, src, weight_scale || sok, weight_scale || activation_scale);
    };
    // activations of chunk c past the base: PERM = 8 words (h0[j] = b0 of IMMA j, h1[j] = b1), else 2 x 16 B
    auto ldx = [&](const int8_t * bx, int c, uint32_t (&xv)[8], float & d) {
        if constexpr (FUSED_X) {
            ai23_quant_frag<XSH, PERM>(xf + c*WARPS*RQ4_CHUNK, warp & 1, xv, d);
            return;
        }
        d = 0.0f;
        const int8_t * p = bx + (int64_t) c*CW*RQ4_CHUNK;
        if constexpr (PERM) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                xv[j]     = __ldg((const uint32_t *) (p + 8*j));
                xv[4 + j] = __ldg((const uint32_t *) (p + 32 + 8*j));
            }
        } else {
            const uint4 v0 = __ldg((const uint4 *) p);
            const uint4 v1 = __ldg((const uint4 *) p + 1);
            xv[0] = v0.x; xv[1] = v0.y; xv[2] = v0.z; xv[3] = v0.w;
            xv[4] = v1.x; xv[5] = v1.y; xv[6] = v1.z; xv[7] = v1.w;
        }
    };

    // lane-constant row windows (rate 2: tile 4j + t, rows g and g + 8; rate 3: the mmv windows)
    const k5win wa = PERM ? kr_win<KR>(g, 1) : kr_win<KR>(g, t & 1);
    const k5win wb = PERM ? kr_win<KR>(g + 8, 1) : kr_win<KR>(g + 8, t & 1);
    const uint32_t * tl = (const uint32_t *) ring + (PERM ? t*TW : (t >> 1)*TW);

    float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    auto compute = [&](int s, const uint32_t (&xv)[8], float act_scale) {
        const uint8_t * st = ring + s*ST;
        const uint32_t * tw = tl + s*(ST/4);
        if constexpr (SPW && GROUPED && lay_v2<LAY>() && KR == 2) {
            if (lean) {
                // full-sum rule: w = (bytesum(state*MULT) - 510)/4, so a.w = (sum a*bytesum - 510*sum a)/4
                constexpr uint32_t MU = lay_mul<LAY>();
                int u0 = 0, u1 = 0, sa = 0;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const uint32_t * ta = tw + 4*j*TW;
                    const uint32_t f0 = __funnelshift_l(ta[wa.w1], ta[wa.w0], wa.sh);
                    const uint32_t f1 = __funnelshift_l(ta[wb.w1], ta[wb.w0], wb.sh);
                    const uint32_t b0 = xv[j], b1 = xv[4 + j];
                    sa = ggml_cuda_dp4a((int) b0, 0x01010101, sa);
                    sa = ggml_cuda_dp4a((int) b1, 0x01010101, sa);
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const uint32_t rep = __byte_perm(i < 4 ? b0 : b1, 0u, (i & 3)*0x1111);
                        u0 = dp4a_us(((f0 >> (14 - 2*i)) & 0xFFFFu)*MU, rep, u0);
                        u1 = dp4a_us(((f1 >> (14 - 2*i)) & 0xFFFFu)*MU, rep, u1);
                    }
                }
                const half  * sdw = (const half *) (st + OSC);
                const float * sdx = (const float *) (st + OSC + 64);
                const float dx = sdx[0]*0.25f;
                acc[0] += (float) (u0 - 510*sa) * (__half2float(sdw[g])*dx);
                acc[2] += (float) (u1 - 510*sa) * (__half2float(sdw[g + 8])*dx);
                return;
            }
        }
        int p[4] = { 0, 0, 0, 0 };
        int q[4] = { 0, 0, 0, 0 };
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            uint32_t a[4];
            uint32_t b0, b1;
            if constexpr (FD8) {
                const uint32_t * ta = tw + 4*j*TW;
                const uint32_t x0 = ta[g],     y0 = ta[(g + 15) & 15];
                const uint32_t x1 = ta[g + 8], y1 = ta[g + 7];
                a[0] = levels4<lay_mul<LAY>()>(__byte_perm(x0, y0, 0x5432));   // row g, columns 0..3: (y0:x0) >> 16
                a[2] = levels4<lay_mul<LAY>()>(x0);                            // row g, columns 4..7
                a[1] = levels4<lay_mul<LAY>()>(__byte_perm(x1, y1, 0x5432));   // row g + 8
                a[3] = levels4<lay_mul<LAY>()>(x1);
                b0 = xv[j]; b1 = xv[4 + j];
            } else if constexpr (PERM) {
                const uint32_t * ta = tw + 4*j*TW;
                const uint32_t f0 = __funnelshift_l(ta[wa.w1], ta[wa.w0], wa.sh);
                const uint32_t f1 = __funnelshift_l(ta[wb.w1], ta[wb.w0], wb.sh);
                if constexpr (lay_pair<LAY>()) {
                    pair_levels8(f0, a[0], a[2]);
                    pair_levels8(f1, a[1], a[3]);
                } else {
                    levels8_k2<lay_mul<LAY>()>(f0, a[0], a[2]);
                    levels8_k2<lay_mul<LAY>()>(f1, a[1], a[3]);
                }
                b0 = xv[j]; b1 = xv[4 + j];
            } else {
                const uint32_t * ta = tw + 4*j*TW;
                const uint32_t * tb = ta + 2*TW;
                const uint32_t f0 = __funnelshift_l(ta[wa.w1], ta[wa.w0], wa.sh);
                const uint32_t f1 = __funnelshift_l(ta[wb.w1], ta[wb.w0], wb.sh);
                const uint32_t f2 = __funnelshift_l(tb[wa.w1], tb[wa.w0], wa.sh);
                const uint32_t f3 = __funnelshift_l(tb[wb.w1], tb[wb.w0], wb.sh);
                a[0] = levels4_kr<KR, lay_mul<LAY>()>(f0);
                a[1] = levels4_kr<KR, lay_mul<LAY>()>(f1);
                a[2] = levels4_kr<KR, lay_mul<LAY>()>(f2);
                a[3] = levels4_kr<KR, lay_mul<LAY>()>(f3);
                b0 = xv[2*j]; b1 = xv[2*j + 1];
            }
            if (j < 2) {
                mma_s8(p, a, b0, b1);
            } else {
                mma_s8(q, a, b0, b1);
            }
        }
        const half  * sdw = (const half *) (st + OSC);
        const float * sdx = (const float *) (st + OSC + 64);
        const float d0  = __half2float(sdw[g]);
        const float d1  = __half2float(sdw[g + 8]);
        const float dx0 = FUSED_X ? act_scale : sdx[2*t];
        if constexpr (SINGLE_N) {
            acc[0] += magic_i2f(p[0] + q[0]) * (d0*dx0);
            acc[2] += magic_i2f(p[2] + q[2]) * (d1*dx0);
        } else {
            const float dx1 = FUSED_X ? act_scale : sdx[2*t + 1];
            acc[0] += magic_i2f(p[0] + q[0]) * (d0*dx0);
            acc[1] += magic_i2f(p[1] + q[1]) * (d0*dx1);
            acc[2] += magic_i2f(p[2] + q[2]) * (d1*dx0);
            acc[3] += magic_i2f(p[3] + q[3]) * (d1*dx1);
        }
    };

    if constexpr (lay_pair<LAY>()) {
        pair_tab_async(threadIdx.x, WARPS*32);   // first commit group with stage 0
    }
#pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
        if (s < nmy) {
            load(gt, gs, xsr, s, s);
        }
        cp_async_commit();
    }
    uint32_t xa[8], xb[8];
    float da = 0.0f, db = 0.0f;
    if (nmy > 0) {
        ldx(xr, 0, xa, da);
    }
    if constexpr (lay_pair<LAY>()) {
        cp_async_wait<STAGES - 2>();
        __syncthreads();
        if (dead) {
            return;
        }
    }

    // The short five-chunk down projection has a known maximum trip count even when warps have unequal tails.
    auto step = [&](int i0) {
#pragma unroll
        for (int s = 0; s < STAGES; ++s) {
            if (i0 + s < nmy) {
                cp_async_wait<STAGES - 2>();
                __syncwarp();
                if (i0 + s + STAGES - 1 < nmy) {
                    load(gt, gs, xsr, s + STAGES - 1, (s + STAGES - 1) % STAGES);
                }
                cp_async_commit();
                if (i0 + s + 1 < nmy) {
                    ldx(xr, s + 1, (s & 1) ? xa : xb, (s & 1) ? da : db);
                }
                compute(s, (s & 1) ? xb : xa, (s & 1) ? db : da);
            }
        }
        gk  += STAGES*CW;
        xsr += SPW ? (STAGES >> XSH) : STAGES*XS_STEP;
        xr  += (int64_t) STAGES*CW*RQ4_CHUNK;
        if constexpr (FUSED_X) xf += STAGES*WARPS*RQ4_CHUNK;
    };
    if constexpr (LOOP_UNROLL > 1) {
#pragma unroll LOOP_UNROLL
        for (int i0 = 0; i0 < (SPLITS > 1 ? nmy : KT > 0 ? (KT/RQ4_CHUNK + CW - 1)/CW : nmy); i0 += STAGES) {
            step(i0);
        }
    } else {
        for (int i0 = 0; i0 < (SPLITS > 1 ? nmy : KT > 0 ? (KT/RQ4_CHUNK + CW - 1)/CW : nmy); i0 += STAGES) {
            step(i0);
        }
    }
    cp_async_wait<0>();

    if constexpr (SPW) {
        const int r = slab*16 + g;
        if constexpr (GROUPED && lay_v2<LAY>() && KR == 2) {
            if (lean) {
                acc[0] += __shfl_xor_sync(0xffffffffu, acc[0], 1);
                acc[0] += __shfl_xor_sync(0xffffffffu, acc[0], 2);
                acc[2] += __shfl_xor_sync(0xffffffffu, acc[2], 1);
                acc[2] += __shfl_xor_sync(0xffffffffu, acc[2], 2);
            }
        }
        if constexpr (GROUPED) {
            // Each MMA column retains the direct SPW K order; only its input/output row changes.
            const int c = 2*t;
            if (c < N) {
                Y[(int64_t) pcol[c]*ldy + r]     = acc[0];
                Y[(int64_t) pcol[c]*ldy + r + 8] = acc[2];
            }
            if (c + 1 < N) {
                Y[(int64_t) pcol[c + 1]*ldy + r]     = acc[1];
                Y[(int64_t) pcol[c + 1]*ldy + r + 8] = acc[3];
            }
        } else if (t == 0) {
            const int64_t col = (int64_t) blockIdx.z*idm.direct_n_used + blockIdx.y;
            Y[col*ldy + r]     = acc[0];
            Y[col*ldy + r + 8] = acc[2];
        }
    } else {
        constexpr bool compact = SINGLE_N && DIRECT;
        __shared__ float red[WARPS - 1][SINGLE_N ? 2 : 4][compact ? 8 : 32];
        const int red_lane = compact ? g : lane;
        if (warp > 0 && (!compact || t == 0)) {
    #pragma unroll
            for (int i = 0; i < (SINGLE_N ? 2 : 4); ++i) {
                red[warp - 1][i][red_lane] = acc[SINGLE_N ? 2*i : i];
            }
        }
        __syncthreads();
        if (warp == 0 && (!compact || t == 0)) {
    #pragma unroll
            for (int w = 0; w < WARPS - 1; ++w) {
    #pragma unroll
                for (int i = 0; i < (SINGLE_N ? 2 : 4); ++i) {
                    acc[SINGLE_N ? 2*i : i] += red[w][i][red_lane];
                }
            }
            const int r = slab*16 + g;
            const int c = 2*t;
            auto ycol = [&](int cc) -> int64_t {
                if constexpr (GROUPED) { return pcol[cc]; }
                else if constexpr (DIRECT) { return blockIdx.z*idm.direct_n_used + blockIdx.y; }
                else if constexpr (ID) { return pcol[cc]; }
                else { return cc; }
            };
            if (c < (SINGLE_N ? 1 : N)) {
                const int64_t y = ycol(c);
                Y[y*ldy + r]     = acc[0];
                Y[y*ldy + r + 8] = acc[2];
            }
            if constexpr (!SINGLE_N) {
                if (c + 1 < N) {
                    const int64_t y = ycol(c + 1);
                    Y[y*ldy + r]     = acc[1];
                    Y[y*ldy + r + 8] = acc[3];
                }
            }
        }
    }
    if constexpr (DIRECT) {
        // fork AIPFIX D6: the warp that stored this slab finishes the route's SwiGLU slice when its partner
        // projection is stored too: in this launch (count, second arrival writes) or by the earlier hit pass.
        // D7: a grouped block does this for each of its columns.
        if (idm.glu && (SPW || warp == 0)) {
            __threadfence();
            __syncwarp();
          for (int k = 0; k < (GROUPED ? N : 1); ++k) {
            const int64_t col = GROUPED ? (int64_t) pcol[k] : (int64_t) blockIdx.z*idm.direct_n_used + blockIdx.y;
            int go = 0;
            if (lane == 0) {
                if (!idm.glu_pfilter || idm.glu_pfilter[direct_e] == idm.filter_val) {
                    unsigned int * count = &g_ai4k_glu_count[(idm.filter_val ? 0 : GLU_PAIR_TILES) + col*(M/16) + slab];
                    if (atomicAdd(count, 1u) == 1u) {
                        *count = 0;
                        __threadfence();    // acquire side: the partner fenced its stores before its arrival
                        go = 1;
                    }
                } else if (idm.glu_prev && idm.glu_prev[direct_e] == 1) {
                    go = 1;
                }
            }
            go = __shfl_sync(0xffffffff, go, 0);
            __syncwarp();
            if (go && lane < 16) {
                const int64_t o = col*ldy + slab*16 + lane;
                idm.glu[o] = ggml_cuda_op_silu_single(__ldcg(idm.glu_gate + o)) * __ldcg(idm.glu_up + o);
            }
          }
        }
    }
    (void) M;
}

template <int LAY, int XSH, bool ID, int KT, int STAGES = 2, int WARPS = 4, int MINB = 6, bool DIRECT = false, bool FUSED_X = false, int SPLITS = 1, int LOOP_UNROLL = 1, bool SINGLE_N = false, bool SPW = false, bool FD8 = false>
static __global__ void __launch_bounds__(WARPS*32, MINB) mmvr(
        const uint8_t * W, const int8_t * Xq, const float * Xs,
        float * Y, int64_t ldy, int M, int N, int K, const idmap idm) {
    if constexpr (DIRECT) {
        if (idm.table2) {
            const int half = (int) gridDim.x/2;
            const bool second = (int) blockIdx.x >= half;
            idmap m = idm;
            m.table = second ? idm.table2 : idm.table;
            m.filter = second ? idm.filter2 : idm.filter;
            m.glu_pfilter = second ? idm.filter : idm.filter2;
            m.glu_prev = second ? idm.glu_prev : idm.glu_prev2;
            mmvr_body<LAY, XSH, ID, KT, STAGES, WARPS, MINB, DIRECT, FUSED_X, SPLITS, LOOP_UNROLL, SINGLE_N, SPW, false, FD8>(
                    W, Xq, Xs, second ? idm.y2 : Y, ldy, M, N, K, m, nullptr, (int) blockIdx.x - (second ? half : 0));
            return;
        }
    }
    mmvr_body<LAY, XSH, ID, KT, STAGES, WARPS, MINB, DIRECT, FUSED_X, SPLITS, LOOP_UNROLL, SINGLE_N, SPW, false, FD8>(W, Xq, Xs, Y, ldy, M, N, K, idm);
}

template <int LAY, int XSH, bool ID, int KT, int STAGES = 2, int WARPS = 4, int MINB = 6, bool DIRECT = false, bool FUSED_X = false, int SPLITS = 1, int LOOP_UNROLL = 1, bool SINGLE_N = false, bool SPW = false, bool FD8 = false>
void launch_mmvr(const uint8_t * W, const int8_t * Xq, const float * Xs, float * Y, int64_t ldy,
                        int M, int N, int K, cudaStream_t stream, const idmap & idm = idmap{}, int max_experts = 1) {
    constexpr int smem = WARPS*STAGES*mmv_stage_bytes<true, LAY>();
    static bool attr_set[64] = {};
    int dev = 0;
    CUDA_CHECK_AI4K(cudaGetDevice(&dev));
    if (!attr_set[dev & 63]) {
        CUDA_CHECK_AI4K(cudaFuncSetAttribute(mmvr<LAY, XSH, ID, KT, STAGES, WARPS, MINB, DIRECT, FUSED_X, SPLITS, LOOP_UNROLL, SINGLE_N, SPW, FD8>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
        attr_set[dev & 63] = true;
    }
    // Direct routing has one slot and token per block; separate dimensions avoid device-side integer division.
    const dim3 grid((SPW ? (M/16 + WARPS - 1)/WARPS : M/16)*(DIRECT && idm.table2 ? 2 : 1),
                    DIRECT ? idm.direct_n_used : ID ? max_experts : 1,
                    DIRECT ? max_experts/idm.direct_n_used : SPLITS);
    static const bool report = getenv("GGML_CUDA_AI23_RESOURCE") && atoi(getenv("GGML_CUDA_AI23_RESOURCE"));
    static bool reported[64] = {};
    if (report && !reported[dev & 63]) {
        cudaFuncAttributes attr;
        int blocks = 0, reserved = 0, sm_shared = 0;
        CUDA_CHECK_AI4K(cudaFuncGetAttributes(&attr, mmvr<LAY, XSH, ID, KT, STAGES, WARPS, MINB, DIRECT, FUSED_X, SPLITS, LOOP_UNROLL, SINGLE_N, SPW, FD8>));
        CUDA_CHECK_AI4K(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, mmvr<LAY, XSH, ID, KT, STAGES, WARPS, MINB, DIRECT, FUSED_X, SPLITS, LOOP_UNROLL, SINGLE_N, SPW, FD8>, WARPS*32, smem));
        CUDA_CHECK_AI4K(cudaDeviceGetAttribute(&reserved, cudaDevAttrReservedSharedMemoryPerBlock, dev));
        CUDA_CHECK_AI4K(cudaDeviceGetAttribute(&sm_shared, cudaDevAttrMaxSharedMemoryPerMultiprocessor, dev));
        fprintf(stderr, "AI23 MMVR resource LAY=%d XSH=%d ID=%d KT=%d ST=%d WARPS=%d MINB=%d DIRECT=%d FUSED_X=%d SPLITS=%d UNROLL=%d SINGLE_N=%d SPW=%d FD8=%d REG=%d STATIC_SHARED=%zu DYNAMIC_SHARED=%d RESERVED_SHARED=%d SM_SHARED=%d LOCAL=%zu ACTIVE_BLOCKS=%d GRID=%u,%u,%u\n",
                LAY, XSH, ID, KT, STAGES, WARPS, MINB, DIRECT, FUSED_X, SPLITS, LOOP_UNROLL, SINGLE_N, SPW, FD8,
                attr.numRegs, attr.sharedSizeBytes, smem, reserved, sm_shared, attr.localSizeBytes, blocks, grid.x, grid.y, grid.z);
        reported[dev & 63] = true;
    }
    mmvr<LAY, XSH, ID, KT, STAGES, WARPS, MINB, DIRECT, FUSED_X, SPLITS, LOOP_UNROLL, SINGLE_N, SPW, FD8><<<grid, WARPS*32, smem, stream>>>(W, Xq, Xs, Y, ldy, M, N, K, idm);
}

// ---------------------------------------------------------------------------------------------
// Activations for H128 tensors (AI+ units with K % 256 != 0): rotate each 128 block by (1/sqrt(128)) H128 D (D = the first 128
// sign bits), int8-quantize with one fp32 scale per (token, 128 K) at s[tok*(K/128) + block], bytes in the same fragment
// order as rq4::quantize_act inside a 128 chunk. One half-warp per (token, 128 block); 4 warps = 8 blocks per CTA.
// quantize_act128_regs: the rotate + quantize + store of quantize_act128_body for the 8 values v (elements cb*128 + l*8 + e of
// row tok) a lane already holds; a producer kernel that computes those values may call it in place of the load (INKSITUQ).
template <bool SWAP8 = false, bool XPERM = false, bool LINEAR = false>
static __device__ __forceinline__ void quantize_act128_regs(float (&v)[8], const bool live, const int l, const int cb,
        int8_t * __restrict__ q, float * __restrict__ s, int K, int tok) {
    const uint32_t sw = rq4::d_sign_bits[l >> 2] >> ((l & 3)*8);
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        if ((sw >> e) & 1) {
            v[e] = -v[e];
        }
    }
#pragma unroll
    for (int h = 1; h < 8; h <<= 1) {
#pragma unroll
        for (int i = 0; i < 8; i += 2*h) {
#pragma unroll
            for (int j = i; j < i + h; ++j) {
                const float a = v[j], b = v[j + h];
                v[j] = a + b; v[j + h] = a - b;
            }
        }
    }
#pragma unroll
    for (int m = 1; m < 16; m <<= 1) {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const float o = __shfl_xor_sync(0xffffffff, v[e], m);
            v[e] = (l & m) ? (o - v[e]) : (v[e] + o);
        }
    }
    float amax = 0.0f;
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        v[e] *= 0.08838834764831845f;   // 1/sqrt(128)
        amax = fmaxf(amax, fabsf(v[e]));
    }
#pragma unroll
    for (int m = 8; m > 0; m >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, m));
    }
    if (!live) {
        return;
    }
    const float d  = amax/127.0f;
    const float id = amax > 0.0f ? 127.0f/amax : 0.0f;
    uint32_t w[2] = { 0, 0 };
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        const int qi = __float2int_rn(v[e]*id);
        w[e >> 2] |= ((uint32_t) (qi & 0xff)) << ((e & 3)*8);
    }
    const int j  = l >> 2;
    const int h  = (l & 3) >> 1;
    const int t0 = (l & 1)*2;
    static_assert(!SWAP8 || !XPERM, "exclusive activation scratch layouts");
    static_assert(!LINEAR || (!SWAP8 && !XPERM), "linear activation scratch excludes permutations");
    if constexpr (LINEAR) {
        *(uint2 *) (q + (int64_t) tok*K + cb*128 + l*8) = make_uint2(w[0], w[1]);
    } else if constexpr (XPERM) {
        int8_t * qr = q + (int64_t) tok*K + cb*128 + h*64 + (t0 >> 1)*32 + j*8;
        *(uint2 *) qr = make_uint2(w[0], w[1]);
    } else {
    int8_t * qr = q + (int64_t) tok*K + cb*128 + (j ^ (SWAP8 ? ((tok >> 1) & 1) : 0))*8 + h*4;
    *(uint32_t *) (qr + (t0 + 0)*32) = w[0];
    *(uint32_t *) (qr + (t0 + 1)*32) = w[1];
    }
    if (l == 0) {
        s[(int64_t) tok*(K/128) + cb] = d;
    }
}

template <bool SWAP8 = false, bool XPERM = false, bool LINEAR = false>
static __device__ __forceinline__ void quantize_act128_body(
        const float * __restrict__ x, int64_t sx, int8_t * __restrict__ q, float * __restrict__ s, int K, int N,
        int bx, int tok) {
    const int lane = threadIdx.x & 31;
    const int l    = lane & 15;
    const int cb   = (bx*4 + (threadIdx.x >> 5))*2 + (lane >> 4);
    const bool live = cb*128 < K && tok < N;   // the whole warp runs the shuffles; dead half-warps only skip I/O
    float v[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };
    if (live) {
        const float * xr = x + (int64_t) tok*sx + cb*128 + l*8;
        const float4 u0 = *(const float4 *) xr;
        const float4 u1 = *(const float4 *) (xr + 4);
        v[0] = u0.x; v[1] = u0.y; v[2] = u0.z; v[3] = u0.w; v[4] = u1.x; v[5] = u1.y; v[6] = u1.z; v[7] = u1.w;
    }
    quantize_act128_regs<SWAP8, XPERM, LINEAR>(v, live, l, cb, q, s, K, tok);
}

template <bool SWAP8 = false, bool XPERM = false, bool LINEAR = false>
static __global__ void __launch_bounds__(128) quantize_act128(
        const float * __restrict__ x, int64_t sx, int8_t * __restrict__ q, float * __restrict__ s, int K, int N) {
    quantize_act128_body<SWAP8, XPERM, LINEAR>(x, sx, q, s, K, N, blockIdx.x, blockIdx.y);
}

template <bool SWAP8 = false, bool XPERM = false, bool LINEAR = false>
static void launch_quantize_act128(const float * x, int64_t sx, int8_t * q, float * s, int K, int N, cudaStream_t stream) {
    const dim3 grid((K/128 + 7)/8, N);
    quantize_act128<SWAP8, XPERM, LINEAR><<<grid, 128, 0, stream>>>(x, sx, q, s, K, N);
}

// ---------------------------------------------------------------------------------------------
// MUL_MAT_ID routing (one CTA of 1024 threads). ids: int32 [n_used, n_tok] with byte strides ids_nb0/ids_nb1; pair
// (slot u, token t) reads Xq row t*ne11 + u % ne11 and writes Y column t*n_used + u. Output (int buffer, layout of
// ids_helper_ints): hdr[2] = { active experts, token tiles }, exps[n_expert], off[n_expert + 1], rows[n_pairs],
// cols[n_pairs], tiles[2*max_tiles] (BN-wide tiles per active expert; bn = 0 skips them). Pair order inside an expert
// is not fixed (shared atomics), but every column is computed on its own, so results do not depend on it.
constexpr int IDS_THREADS = 1024;
constexpr int IDS_MAX_EXPERT = 32768;

static __host__ __device__ inline int64_t ids_helper_ints(int n_expert, int64_t n_pairs, int max_tiles) {
    return 2 + n_expert + (n_expert + 1) + 2*n_pairs + 2*(int64_t) max_tiles;
}

static __host__ inline int ids_max_tiles(int n_expert, int64_t n_pairs, int bn, bool tight = false) {
    if (bn <= 0) {
        return 0;
    }
    const int64_t active = std::min<int64_t>(n_expert, n_pairs);
    // fork: each active expert consumes one pair before another full tile can be added.
    return (int) (active + (tight ? n_pairs - active : n_pairs)/bn);
}

template <bool AGG>
static __device__ __forceinline__ int ids_reserve(int * cnt, int e) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700 && !defined(GGML_USE_HIP)
    if constexpr (AGG) {
        const unsigned peers = __match_any_sync(__activemask(), e);
        const int lane = threadIdx.x & 31;
        const int leader = __ffs(peers) - 1;
        int base = 0;
        if (lane == leader) {
            base = atomicAdd(cnt + e, __popc(peers));
        }
        base = __shfl_sync(peers, base, leader);
        return base + __popc(peers & ((1u << lane) - 1));
    }
#endif
    return atomicAdd(cnt + e, 1);
}

template <bool AGG = false, int THREADS = IDS_THREADS>
static __global__ void __launch_bounds__(THREADS) ids_helper(
        const char * __restrict__ ids, int64_t ids_nb0, int64_t ids_nb1, int n_used, int n_tok, int ne11,
        int n_expert, int bn, int max_tiles, int * __restrict__ out, float * __restrict__ zero_y = nullptr, int zero_m = 0) {
    static_assert(THREADS == 256 || THREADS == IDS_THREADS, "routing block size");
    constexpr int CHUNK = 4 * THREADS;
    __shared__ int cnt[CHUNK];
    __shared__ int wsum[2][32];
    __shared__ int wst[32];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int64_t n_pairs = (int64_t) n_used*n_tok;
    int * hdr   = out;
    int * exps  = hdr + 2;
    int * off   = exps + n_expert;
    int * rows  = off + n_expert + 1;
    int * cols  = rows + n_pairs;
    int * tiles = cols + n_pairs;

    int acc_c = 0, acc_a = 0, acc_t = 0;
    for (int e0 = 0; e0 < n_expert; e0 += CHUNK) {
        const int chunk_n = min(CHUNK, n_expert - e0);
        for (int le = tid; le < chunk_n; le += THREADS) {
            cnt[le] = 0;
        }
        __syncthreads();
        for (int64_t p = tid; p < n_pairs; p += THREADS) {
            const int u = (int) (p % n_used), t = (int) (p / n_used);
            const int e = *(const int *) (ids + u*ids_nb0 + t*ids_nb1);
            if (e >= e0 && e < e0 + chunk_n) {
                ids_reserve<AGG>(cnt, e - e0);
            }
        }
        __syncthreads();
        // block scan over this chunk's experts (4 consecutive per thread): pair offsets, active index, tile offsets
        int c[4], a[4], tl[4];
        int sc = 0, sa = 0, st = 0;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int le = tid*4 + i;
            c[i]  = le < chunk_n ? cnt[le] : 0;
            a[i]  = c[i] > 0;
            tl[i] = bn > 0 ? (c[i] + bn - 1)/bn : 0;
            sc += c[i]; sa += a[i]; st += tl[i];
        }
        // tiles can reach max_tiles (up to 65535), so scan (pairs, active, tiles) in separate warp lanes
        int ic = sc, ia = sa, it = st;
#pragma unroll
        for (int m = 1; m < 32; m <<= 1) {
            const int oc = __shfl_up_sync(0xffffffff, ic, m);
            const int oa = __shfl_up_sync(0xffffffff, ia, m);
            const int ot = __shfl_up_sync(0xffffffff, it, m);
            if (lane >= m) { ic += oc; ia += oa; it += ot; }
        }
        if (lane == 31) { wsum[0][warp] = ic; wsum[1][warp] = ia; wst[warp] = it; }
        __syncthreads();
        if (warp == 0) {
            int vc = lane < THREADS/32 ? wsum[0][lane] : 0;
            int va = lane < THREADS/32 ? wsum[1][lane] : 0;
            int vt = lane < THREADS/32 ? wst[lane] : 0;
#pragma unroll
            for (int m = 1; m < 32; m <<= 1) {
                const int oc = __shfl_up_sync(0xffffffff, vc, m);
                const int oa = __shfl_up_sync(0xffffffff, va, m);
                const int ot = __shfl_up_sync(0xffffffff, vt, m);
                if (lane >= m) { vc += oc; va += oa; vt += ot; }
            }
            wsum[0][lane] = vc; wsum[1][lane] = va; wst[lane] = vt;
        }
        __syncthreads();
        int bc = acc_c + ic - sc + (warp > 0 ? wsum[0][warp - 1] : 0); // exclusive global offset of thread's first expert
        int ba = acc_a + ia - sa + (warp > 0 ? wsum[1][warp - 1] : 0);
        int bt = acc_t + it - st + (warp > 0 ? wst[warp - 1] : 0);
        const int chunk_c = wsum[0][31];
        const int chunk_a = wsum[1][31];
        const int chunk_t = wst[31];
        __syncthreads();   // everyone has read wsum before cnt is reused as the scatter cursor
        if (chunk_c > 0) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int le = tid*4 + i;
                const int e = e0 + le;
                if (le < chunk_n) {
                    cnt[le] = bc;   // scatter cursor
                }
                if (a[i]) {
                    exps[ba] = e;
                    off[ba]  = bc;
                    for (int j = 0; j < tl[i] && bt + j < max_tiles; ++j) {
                        tiles[2*(bt + j)]     = ba;
                        tiles[2*(bt + j) + 1] = j*bn;
                    }
                }
                bc += c[i]; ba += a[i]; bt += tl[i];
            }
            __syncthreads();
            for (int64_t p = tid; p < n_pairs; p += THREADS) {
                const int u = (int) (p % n_used), t = (int) (p / n_used);
                const int e = *(const int *) (ids + u*ids_nb0 + t*ids_nb1);
                if (e >= e0 && e < e0 + chunk_n) {
                    const int k = ids_reserve<AGG>(cnt, e - e0);
                    rows[k] = t*ne11 + u % ne11;
                    cols[k] = t*n_used + u;
                }
            }
            __syncthreads();
        }
        acc_c += chunk_c;
        acc_a += chunk_a;
        acc_t += chunk_t;
    }
    if (tid == 0) {
        hdr[0] = acc_a;
        hdr[1] = acc_t < max_tiles ? acc_t : max_tiles;
        off[acc_a] = acc_c;
    }
    __syncthreads();
    // fork: prompt pairs use separate warps so the full block need not scan every id.
    if (zero_y != nullptr && n_tok > 8) {
        for (int64_t p = warp; p < n_pairs; p += THREADS/32) {
            int e = 0;
            if (lane == 0) {
                const int u = (int) (p % n_used), t = (int) (p / n_used);
                e = *(const int *) (ids + u*ids_nb0 + t*ids_nb1);
            }
            e = __shfl_sync(0xffffffff, e, 0);
            if (e < 0 || e >= n_expert) {
                float * y = zero_y + p*zero_m;
                for (int i = lane; i < zero_m; i += 32) {
                    y[i] = 0.0f;
                }
            }
        }
    } else if (zero_y != nullptr) {
        for (int64_t p = 0; p < n_pairs; ++p) {
            const int u = (int) (p % n_used), t = (int) (p / n_used);
            const int e = *(const int *) (ids + u*ids_nb0 + t*ids_nb1);
            if (e < 0 || e >= n_expert) {
                float * y = zero_y + ((int64_t) t*n_used + u)*zero_m;
                for (int i = tid; i < zero_m; i += THREADS) {
                    y[i] = 0.0f;
                }
            }
        }
    }
}

static idmap launch_ids_helper(const void * ids, int64_t ids_nb0, int64_t ids_nb1, int n_used, int n_tok, int ne11,
                               int n_expert, int bn, int max_tiles, int64_t nb02, int * out, cudaStream_t stream,
                               float * zero_y = nullptr, int zero_m = 0, bool aggregate = false, bool compact = false) {
    if (compact && n_expert <= 4*256) {
        if (aggregate) {
            ids_helper<true, 256><<<1, 256, 0, stream>>>((const char *) ids, ids_nb0, ids_nb1, n_used, n_tok, ne11, n_expert, bn, max_tiles, out, zero_y, zero_m);
        } else {
            ids_helper<false, 256><<<1, 256, 0, stream>>>((const char *) ids, ids_nb0, ids_nb1, n_used, n_tok, ne11, n_expert, bn, max_tiles, out, zero_y, zero_m);
        }
    } else if (aggregate) {
        ids_helper<true><<<1, IDS_THREADS, 0, stream>>>((const char *) ids, ids_nb0, ids_nb1, n_used, n_tok, ne11, n_expert, bn, max_tiles, out,
                                                       zero_y, zero_m);
    } else {
        ids_helper<false><<<1, IDS_THREADS, 0, stream>>>((const char *) ids, ids_nb0, ids_nb1, n_used, n_tok, ne11, n_expert, bn, max_tiles, out,
                                                        zero_y, zero_m);
    }
    const int64_t n_pairs = (int64_t) n_used*n_tok;
    idmap m;
    m.hdr   = out;
    m.exps  = out + 2;
    m.off   = m.exps + n_expert;
    m.rows  = m.off + n_expert + 1;
    m.cols  = m.rows + n_pairs;
    m.tiles = m.cols + n_pairs;
    m.nb02  = nb02;
    return m;
}

} // namespace ai4k
