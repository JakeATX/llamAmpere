// Fast Ampere (sm_80/86/89) K=128 exponent-shift-folded MXFP4 -> INT8 prefill GEMM.
//
// Design:
//   - Consumes D1_128 Q8_1 activations (1 fp32 scale per 128 elements in block_q8_1_mmq) produced by
//     quantize[_scatter]_mmq_q8_1_d128_cuda.
//   - Streams raw 17-byte block_mxfp4 rows (4 blocks = 68 bytes = 17 x 4B per K=128 step, padded to
//     80 bytes/row in SMEM for 0-bank-conflict reads) and 144-byte block_q8_1_mmq columns via
//     zero-division coalesced multi-stage cp.async (3-stage @ BN=128/32, 2-stage @ BN=64 with 2 CTAs/SM).
//   - Warp layout: 8x1 warps (BM=128, 8 warps x 16 rows/warp): every warp unpacks its 16x128 weights
//     ONCE per K=128 step directly from SMEM into m16n8k32 A-fragments (0 unpacked-int8 SMEM round-trip)
//     and reuses them across all active N-subtiles (2-wide j pairing for 2x TC ILP). All 8 warps stay
//     active even on partial MoE tiles (n_valid < BN) with zero wasted compute.
//   - Exactness & overflow safety:
//       * Fast path (warp_fast: all rows in the warp tile have e_min >= 2, e_max <= 254, e_max - e_min <= 3):
//         kvalues_mxfp4[nib] << (e_s - e_min) fits in [-96, +96] <= 127 (100% bit-exact in int8, 0 rounding,
//         single common scale 2^(e_min - 128)). Accumulates 4 consecutive m16n8k32 IMMA ops (K=128) in int32
//         seeded with 0x4B400000 (max |acc| = 128*96*127 = 1,560,576 < 2^22), draining ONCE per K=128 via
//         exact magic_i2f (0 I2FP instructions).
//       * Exact slow path (any row in the warp tile has e_min < 2, e_max > 254, or e_max - e_min > 3):
//         uses unshifted kvalues_mxfp4 in [-12, +12] and drains each K=32 sub-block with its exact
//         ggml_cuda_e8m0_to_fp32(e_s)*0.5f scale (0 overflow, 0 silent truncation on extreme spreads / e=0).
//   - 2D L2-aware CTA swizzle (GROUP_M=16) across both dense MUL_MAT and MoE MUL_MAT_ID.
//   - Kill switch: GGML_CUDA_MXFP4_K128=0 (default ON).

#include "mxfp4-k128.cuh"

#include <atomic>
#include <climits>
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace {

constexpr int   MX4_BM          = 128;
constexpr int   MX4_NTHREADS    = 256;
constexpr int   MX4_X_ROW_BYTES = 80;                    // 68 B raw (4 x 17 B) + 12 B pad = 20 words -> 0 SMEM bank conflicts
constexpr int   MX4_Y_COL_BYTES = sizeof(block_q8_1_mmq); // 144 B = 36 words -> 0 SMEM bank conflicts for ldmatrix.x4
constexpr int   MX4_MAGIC_INT   = 0x4B400000;            // 1.5 * 2^23
constexpr float MX4_MAGIC_FLT   = 12582912.0f;
constexpr int   MX4_GROUP_M     = 16;

static_assert(sizeof(block_mxfp4) == 17, "mxfp4-k128 assumes 17-byte block_mxfp4");
static_assert(sizeof(block_q8_1_mmq) == 144, "mxfp4-k128 assumes 144-byte block_q8_1_mmq");

template <int BN> static constexpr __host__ __device__ int mx4_nstages()    { return BN == 64 ? 2 : 3; }
template <int BN> static constexpr __host__ __device__ int mx4_occupancy()  { return BN == 128 ? 1 : 2; }
template <int BN> static constexpr __host__ __device__ int mx4_stage_bytes() {
    return MX4_BM * MX4_X_ROW_BYTES + BN * MX4_Y_COL_BYTES;
}
template <int BN> static constexpr __host__ __device__ int mx4_smem_bytes() {
    return mx4_nstages<BN>() * mx4_stage_bytes<BN>() + BN * int(sizeof(int));
}

static int mx4_env_int(const char * name, const int def) {
    const char * e = getenv(name);
    return e ? atoi(e) : def;
}

static int mx4_forced_bn() {
    static const int v = [] {
        const int b = mx4_env_int("GGML_CUDA_MXFP4_K128_BN", 0);
        return (b == 32 || b == 64 || b == 128) ? b : 0;
    }();
    return v;
}

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

template <int BYTES>
static __device__ __forceinline__ void mx4_cp_async(void * dst, const void * src, const bool valid) {
#if __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE
    const uint32_t addr = __cvta_generic_to_shared(dst);
    if constexpr (BYTES == 16) {
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(addr), "l"(src), "r"(valid ? 16 : 0) : "memory");
    } else if constexpr (BYTES == 4) {
        asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;" :: "r"(addr), "l"(src), "r"(valid ? 4 : 0) : "memory");
    }
#else
    GGML_UNUSED_VARS(dst, src, valid);
#endif
}

static __device__ __forceinline__ void mx4_cp_commit() {
#if __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE
    asm volatile("cp.async.commit_group;" ::: "memory");
#endif
}

// Decode 4 bytes (8 E2M1 nibbles) into packed int8x4 low-nibble (.x) and high-nibble (.y) values in [-12, +12].
static __device__ __forceinline__ int2 mx4_unpack_e2m1_i8(const uint32_t q4) {
    constexpr uint32_t t0 = 0x03020100u;
    constexpr uint32_t t1 = 0x0C080604u;
    constexpr uint32_t t2 = 0xFDFEFF00u;
    constexpr uint32_t t3 = 0xF4F8FAFCu;
    const uint32_t idx = q4 & 0x77777777u;
    const uint32_t sel = 0x32103210u | ((q4 & 0x88888888u) >> 1);
    const uint32_t lo0 = __byte_perm(t0, t1, idx);
    const uint32_t hi0 = __byte_perm(t2, t3, idx);
    const uint32_t lo1 = __byte_perm(t0, t1, idx >> 16);
    const uint32_t hi1 = __byte_perm(t2, t3, idx >> 16);
    const uint32_t m0  = __byte_perm(lo0, hi0, sel);
    const uint32_t m1  = __byte_perm(lo1, hi1, sel >> 16);
    return make_int2(
        static_cast<int>(__byte_perm(m0, m1, 0x6420u)),
        static_cast<int>(__byte_perm(m0, m1, 0x7531u)));
}

// Exact bit-parallel signed int8x4 left shift by shift in {0, 1, 2, 3} for values in [-12, +12] (2 ops for mask).
static __device__ __forceinline__ int mx4_shl_i8x4(const int v, const uint32_t shift) {
    const uint32_t mask = (0xFFu >> shift) * 0x01010101u;
    return static_cast<int>((static_cast<uint32_t>(v) & mask) << shift);
}

static __device__ __forceinline__ void mx4_ldmatrix_b_addr(int (&r)[4], const uint32_t smem_addr) {
#if __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
        : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(smem_addr));
#else
    GGML_UNUSED_VARS(r, smem_addr);
#endif
}

static __device__ __forceinline__ void mx4_mma_acc(
        int (&d)[4], const int (&a)[4], const int b0, const int b1) {
#if __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
    GGML_UNUSED_VARS(d, a, b0, b1);
#endif
}

static __device__ __forceinline__ void mx4_mma_seed(
        int (&d)[4], const int (&a)[4], const int b0, const int b1) {
#if __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %10, %10, %10};"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(MX4_MAGIC_INT));
#else
    GGML_UNUSED_VARS(d, a, b0, b1);
#endif
}

// Zero-division coalesced K=128 stage loader:
//   - X: 16 threads/row copy bytes 0..63 (64B coalesced per half-warp, 8 unrolled steps -> 128 rows),
//        plus threads 0..127 copy word 16 (bytes 64..67). Zero /17 or %17.
//   - Y: 8 threads/col copy 16B chunks 0..7 (128B full cacheline per 8 threads, BN/32 steps),
//        plus threads 0..n_load-1 copy chunk 8. Zero /9 or %9.
template <int BN>
static __device__ __forceinline__ void mx4_load_stage(
        char * stage, const char * x_base, const block_q8_1_mmq * y_base,
        const int kk, const int m0, const int m, const int col_low, const int n_valid, const int n_load,
        const int64_t row_bytes, const int64_t stride_y) {
    const int tid = threadIdx.x;
    const int xc  = tid & 15;   // 0..15 (4-byte word index in 0..63)
    const int xr0 = tid >> 4;   // 0..15 (row within 16-row strip)
    const char * xk = x_base + int64_t(kk) * 68;

#pragma unroll
    for (int rbase = 0; rbase < MX4_BM; rbase += 16) {
        const int row = rbase + xr0;
        const int rg  = min(m0 + row, m - 1);
        mx4_cp_async<4>(stage + row * MX4_X_ROW_BYTES + xc * 4, xk + int64_t(rg) * row_bytes + xc * 4, true);
    }
    if (tid < MX4_BM) {
        const int rg = min(m0 + tid, m - 1);
        mx4_cp_async<4>(stage + tid * MX4_X_ROW_BYTES + 64, xk + int64_t(rg) * row_bytes + 64, true);
    }

    char * ys = stage + MX4_BM * MX4_X_ROW_BYTES;
    const block_q8_1_mmq * yk = y_base + int64_t(kk) * stride_y + col_low;
    const int yc   = tid & 7;  // 0..7 (16-byte chunk in 0..127)
    const int ycol = tid >> 3; // 0..31 (column within 32-col strip)

#pragma unroll
    for (int cbase = 0; cbase < BN; cbase += 32) {
        const int col = cbase + ycol;
        if (col < n_load) {
            const int cg = min(col, n_valid - 1);
            const char * src = reinterpret_cast<const char *>(yk + cg) + yc * 16;
            mx4_cp_async<16>(ys + col * MX4_Y_COL_BYTES + yc * 16, src, col < n_valid);
        }
    }
    if (tid < n_load) {
        const int cg = min(tid, n_valid - 1);
        const char * src = reinterpret_cast<const char *>(yk + cg) + 128;
        mx4_cp_async<16>(ys + tid * MX4_Y_COL_BYTES + 128, src, tid < n_valid);
    }
    mx4_cp_commit();
}

// Helper: unpack one 16-row warp tile (rows row_base + lane/4 and row_base + 8 + lane/4) from SMEM into A[4][4],
// returning fast-path flag and scales (dA0, dA1 for fast path; e0[4], e1[4] for slow path).
static __device__ __forceinline__ bool mx4_unpack_16rows(
        const char * xs, const int row_base, const int lane,
        int (&A)[4][4], float & dA0, float & dA1, uint32_t (&e0)[4], uint32_t (&e1)[4]) {
    const int r0       = row_base + (lane >> 2);
    const int r1       = r0 + 8;
    const int c        = lane & 3;
    const int lane_q0  = lane & ~3;
    const int lane_nxt = lane_q0 | ((c + 1) & 3);

    const uint32_t * wp0 = reinterpret_cast<const uint32_t *>(xs + r0 * MX4_X_ROW_BYTES);
    const uint32_t u0_0 = wp0[0  + c];
    const uint32_t u0_1 = wp0[4  + c];
    const uint32_t u0_2 = wp0[8  + c];
    const uint32_t u0_3 = wp0[12 + c];
    const uint32_t u0_4 = wp0[16];

    const uint32_t * wp1 = reinterpret_cast<const uint32_t *>(xs + r1 * MX4_X_ROW_BYTES);
    const uint32_t u1_0 = wp1[0  + c];
    const uint32_t u1_1 = wp1[4  + c];
    const uint32_t u1_2 = wp1[8  + c];
    const uint32_t u1_3 = wp1[12 + c];
    const uint32_t u1_4 = wp1[16];

    const uint32_t e0_w0 = __shfl_sync(0xFFFFFFFFu, u0_0, lane_q0);
    const uint32_t e0_w1 = __shfl_sync(0xFFFFFFFFu, u0_1, lane_q0);
    const uint32_t e0_w2 = __shfl_sync(0xFFFFFFFFu, u0_2, lane_q0);
    const uint32_t e0_w3 = __shfl_sync(0xFFFFFFFFu, u0_3, lane_q0);

    const uint32_t e1_w0 = __shfl_sync(0xFFFFFFFFu, u1_0, lane_q0);
    const uint32_t e1_w1 = __shfl_sync(0xFFFFFFFFu, u1_1, lane_q0);
    const uint32_t e1_w2 = __shfl_sync(0xFFFFFFFFu, u1_2, lane_q0);
    const uint32_t e1_w3 = __shfl_sync(0xFFFFFFFFu, u1_3, lane_q0);

    const uint32_t sh0_0 = __shfl_sync(0xFFFFFFFFu, u0_0, lane_nxt);
    const uint32_t sh0_1 = __shfl_sync(0xFFFFFFFFu, u0_1, lane_nxt);
    const uint32_t sh0_2 = __shfl_sync(0xFFFFFFFFu, u0_2, lane_nxt);
    const uint32_t sh0_3 = __shfl_sync(0xFFFFFFFFu, u0_3, lane_nxt);

    const uint32_t sh1_0 = __shfl_sync(0xFFFFFFFFu, u1_0, lane_nxt);
    const uint32_t sh1_1 = __shfl_sync(0xFFFFFFFFu, u1_1, lane_nxt);
    const uint32_t sh1_2 = __shfl_sync(0xFFFFFFFFu, u1_2, lane_nxt);
    const uint32_t sh1_3 = __shfl_sync(0xFFFFFFFFu, u1_3, lane_nxt);

    const uint32_t q0_arr[4] = {
        __byte_perm(u0_0, (c < 3) ? sh0_0 : e0_w1, 0x4321u),
        __byte_perm(u0_1, (c < 3) ? sh0_1 : e0_w2, 0x5432u),
        __byte_perm(u0_2, (c < 3) ? sh0_2 : e0_w3, 0x6543u),
        (c < 3) ? sh0_3 : u0_4
    };
    const uint32_t q1_arr[4] = {
        __byte_perm(u1_0, (c < 3) ? sh1_0 : e1_w1, 0x4321u),
        __byte_perm(u1_1, (c < 3) ? sh1_1 : e1_w2, 0x5432u),
        __byte_perm(u1_2, (c < 3) ? sh1_2 : e1_w3, 0x6543u),
        (c < 3) ? sh1_3 : u1_4
    };

    e0[0] = (e0_w0 >>  0) & 0xFFu;
    e0[1] = (e0_w1 >>  8) & 0xFFu;
    e0[2] = (e0_w2 >> 16) & 0xFFu;
    e0[3] = (e0_w3 >> 24) & 0xFFu;

    e1[0] = (e1_w0 >>  0) & 0xFFu;
    e1[1] = (e1_w1 >>  8) & 0xFFu;
    e1[2] = (e1_w2 >> 16) & 0xFFu;
    e1[3] = (e1_w3 >> 24) & 0xFFu;

    const uint32_t e0_min = min(min(e0[0], e0[1]), min(e0[2], e0[3]));
    const uint32_t e0_max = max(max(e0[0], e0[1]), max(e0[2], e0[3]));
    const uint32_t e1_min = min(min(e1[0], e1[1]), min(e1[2], e1[3]));
    const uint32_t e1_max = max(max(e1[0], e1[1]), max(e1[2], e1[3]));

    const bool fast_ok = (e0_min >= 2u && e0_max <= 254u && (e0_max - e0_min) <= 3u) &&
                         (e1_min >= 2u && e1_max <= 254u && (e1_max - e1_min) <= 3u);
    const bool warp_fast = __all_sync(0xFFFFFFFFu, fast_ok);

#pragma unroll
    for (int sub = 0; sub < 4; ++sub) {
        const int2 v0 = mx4_unpack_e2m1_i8(q0_arr[sub]);
        const int2 v1 = mx4_unpack_e2m1_i8(q1_arr[sub]);
        A[sub][0] = v0.x;
        A[sub][1] = v1.x;
        A[sub][2] = v0.y;
        A[sub][3] = v1.y;
    }

    if (warp_fast) {
#pragma unroll
        for (int sub = 0; sub < 4; ++sub) {
            const uint32_t s0 = e0[sub] - e0_min;
            const uint32_t s1 = e1[sub] - e1_min;
            A[sub][0] = mx4_shl_i8x4(A[sub][0], s0);
            A[sub][2] = mx4_shl_i8x4(A[sub][2], s0);
            A[sub][1] = mx4_shl_i8x4(A[sub][1], s1);
            A[sub][3] = mx4_shl_i8x4(A[sub][3], s1);
        }
        dA0 = __uint_as_float((e0_min - 1u) << 23);
        dA1 = __uint_as_float((e1_min - 1u) << 23);
    } else {
        dA0 = 0.0f;
        dA1 = 0.0f;
    }
    return warp_fast;
}

// 8x1 warp K=128 step (16 rows x up to BN cols per warp). Used for MoE (HAS_IDS) and BN=32/64.
template <int BN>
static __device__ __forceinline__ void mx4_kstep_8x1(
        const char * xs, const char * ys, const int warp, const int lane, const int n_valid,
        float (&acc)[BN / 8][4]) {
    constexpr int NJ = BN / 8;
    const int c = lane & 3;

    int A[4][4];
    float dA0, dA1;
    uint32_t e0[4], e1[4];
    const bool warp_fast = mx4_unpack_16rows(xs, warp * 16, lane, A, dA0, dA1, e0, e1);

    // Precompute base SMEM addresses for ldmatrix.x4 (sp=0 and sp=2) and dB loads outside the j loop.
    const uint32_t b0_base = __cvta_generic_to_shared(
        ys + (lane & 7) * MX4_Y_COL_BYTES + 16 + (lane >> 4) * 32 + (((lane >> 3) & 1) * 16));
    const uint32_t b1_base = b0_base + 64u;
    const char *   db_base = ys + (2 * c) * MX4_Y_COL_BYTES;
    constexpr uint32_t J_STRIDE_B = 8u * MX4_Y_COL_BYTES; // 1152 bytes per 8 columns

    if (warp_fast) {
#pragma unroll
        for (int j = 0; j < NJ; j += 2) {
            if ((j + 1) * 8 < n_valid) {
                int ba0[4], bb0[4], ba1[4], bb1[4];
                mx4_ldmatrix_b_addr(ba0, b0_base + uint32_t(j) * J_STRIDE_B);
                mx4_ldmatrix_b_addr(bb0, b0_base + uint32_t(j + 1) * J_STRIDE_B);

                int Ca[4], Cb[4];
                mx4_mma_seed(Ca, A[0], ba0[0], ba0[1]);
                mx4_mma_seed(Cb, A[0], bb0[0], bb0[1]);
                mx4_mma_acc(Ca, A[1], ba0[2], ba0[3]);
                mx4_mma_acc(Cb, A[1], bb0[2], bb0[3]);

                mx4_ldmatrix_b_addr(ba1, b1_base + uint32_t(j) * J_STRIDE_B);
                mx4_ldmatrix_b_addr(bb1, b1_base + uint32_t(j + 1) * J_STRIDE_B);

                mx4_mma_acc(Ca, A[2], ba1[0], ba1[1]);
                mx4_mma_acc(Cb, A[2], bb1[0], bb1[1]);
                mx4_mma_acc(Ca, A[3], ba1[2], ba1[3]);
                mx4_mma_acc(Cb, A[3], bb1[2], bb1[3]);

                const float dBa0 = *reinterpret_cast<const float *>(db_base + j * int(J_STRIDE_B));
                const float dBa1 = *reinterpret_cast<const float *>(db_base + j * int(J_STRIDE_B) + MX4_Y_COL_BYTES);
                const float dBb0 = *reinterpret_cast<const float *>(db_base + (j + 1) * int(J_STRIDE_B));
                const float dBb1 = *reinterpret_cast<const float *>(db_base + (j + 1) * int(J_STRIDE_B) + MX4_Y_COL_BYTES);

                const float fa0 = __fsub_rn(__int_as_float(Ca[0]), MX4_MAGIC_FLT);
                const float fa1 = __fsub_rn(__int_as_float(Ca[1]), MX4_MAGIC_FLT);
                const float fa2 = __fsub_rn(__int_as_float(Ca[2]), MX4_MAGIC_FLT);
                const float fa3 = __fsub_rn(__int_as_float(Ca[3]), MX4_MAGIC_FLT);
                acc[j][0] = __fmaf_rn(__fmul_rn(fa0, dA0), dBa0, acc[j][0]);
                acc[j][1] = __fmaf_rn(__fmul_rn(fa1, dA0), dBa1, acc[j][1]);
                acc[j][2] = __fmaf_rn(__fmul_rn(fa2, dA1), dBa0, acc[j][2]);
                acc[j][3] = __fmaf_rn(__fmul_rn(fa3, dA1), dBa1, acc[j][3]);

                const float fb0 = __fsub_rn(__int_as_float(Cb[0]), MX4_MAGIC_FLT);
                const float fb1 = __fsub_rn(__int_as_float(Cb[1]), MX4_MAGIC_FLT);
                const float fb2 = __fsub_rn(__int_as_float(Cb[2]), MX4_MAGIC_FLT);
                const float fb3 = __fsub_rn(__int_as_float(Cb[3]), MX4_MAGIC_FLT);
                acc[j + 1][0] = __fmaf_rn(__fmul_rn(fb0, dA0), dBb0, acc[j + 1][0]);
                acc[j + 1][1] = __fmaf_rn(__fmul_rn(fb1, dA0), dBb1, acc[j + 1][1]);
                acc[j + 1][2] = __fmaf_rn(__fmul_rn(fb2, dA1), dBb0, acc[j + 1][2]);
                acc[j + 1][3] = __fmaf_rn(__fmul_rn(fb3, dA1), dBb1, acc[j + 1][3]);
            } else if (j * 8 < n_valid) {
                int ba0[4], ba1[4];
                mx4_ldmatrix_b_addr(ba0, b0_base + uint32_t(j) * J_STRIDE_B);
                mx4_ldmatrix_b_addr(ba1, b1_base + uint32_t(j) * J_STRIDE_B);

                int Ca[4];
                mx4_mma_seed(Ca, A[0], ba0[0], ba0[1]);
                mx4_mma_acc(Ca, A[1], ba0[2], ba0[3]);
                mx4_mma_acc(Ca, A[2], ba1[0], ba1[1]);
                mx4_mma_acc(Ca, A[3], ba1[2], ba1[3]);

                const float dBa0 = *reinterpret_cast<const float *>(db_base + j * int(J_STRIDE_B));
                const float dBa1 = *reinterpret_cast<const float *>(db_base + j * int(J_STRIDE_B) + MX4_Y_COL_BYTES);

                const float fa0 = __fsub_rn(__int_as_float(Ca[0]), MX4_MAGIC_FLT);
                const float fa1 = __fsub_rn(__int_as_float(Ca[1]), MX4_MAGIC_FLT);
                const float fa2 = __fsub_rn(__int_as_float(Ca[2]), MX4_MAGIC_FLT);
                const float fa3 = __fsub_rn(__int_as_float(Ca[3]), MX4_MAGIC_FLT);
                acc[j][0] = __fmaf_rn(__fmul_rn(fa0, dA0), dBa0, acc[j][0]);
                acc[j][1] = __fmaf_rn(__fmul_rn(fa1, dA0), dBa1, acc[j][1]);
                acc[j][2] = __fmaf_rn(__fmul_rn(fa2, dA1), dBa0, acc[j][2]);
                acc[j][3] = __fmaf_rn(__fmul_rn(fa3, dA1), dBa1, acc[j][3]);
            }
        }
    } else {
        float dA0_s[4], dA1_s[4];
#pragma unroll
        for (int sub = 0; sub < 4; ++sub) {
            dA0_s[sub] = ggml_cuda_e8m0_to_fp32(static_cast<uint8_t>(e0[sub])) * 0.5f;
            dA1_s[sub] = ggml_cuda_e8m0_to_fp32(static_cast<uint8_t>(e1[sub])) * 0.5f;
        }
#pragma unroll
        for (int j = 0; j < NJ; ++j) {
            if (j * 8 < n_valid) {
                int b0[4], b1[4];
                mx4_ldmatrix_b_addr(b0, b0_base + uint32_t(j) * J_STRIDE_B);
                mx4_ldmatrix_b_addr(b1, b1_base + uint32_t(j) * J_STRIDE_B);

                const float dB0 = *reinterpret_cast<const float *>(db_base + j * int(J_STRIDE_B));
                const float dB1 = *reinterpret_cast<const float *>(db_base + j * int(J_STRIDE_B) + MX4_Y_COL_BYTES);
#pragma unroll
                for (int sub = 0; sub < 4; ++sub) {
                    const int b_lo = (sub < 2) ? b0[2 * sub]     : b1[2 * (sub - 2)];
                    const int b_hi = (sub < 2) ? b0[2 * sub + 1] : b1[2 * (sub - 2) + 1];
                    int C[4];
                    mx4_mma_seed(C, A[sub], b_lo, b_hi);
                    const float f0 = __fsub_rn(__int_as_float(C[0]), MX4_MAGIC_FLT);
                    const float f1 = __fsub_rn(__int_as_float(C[1]), MX4_MAGIC_FLT);
                    const float f2 = __fsub_rn(__int_as_float(C[2]), MX4_MAGIC_FLT);
                    const float f3 = __fsub_rn(__int_as_float(C[3]), MX4_MAGIC_FLT);
                    acc[j][0] = __fmaf_rn(__fmul_rn(f0, dA0_s[sub]), dB0, acc[j][0]);
                    acc[j][1] = __fmaf_rn(__fmul_rn(f1, dA0_s[sub]), dB1, acc[j][1]);
                    acc[j][2] = __fmaf_rn(__fmul_rn(f2, dA1_s[sub]), dB0, acc[j][2]);
                    acc[j][3] = __fmaf_rn(__fmul_rn(f3, dA1_s[sub]), dB1, acc[j][3]);
                }
            }
        }
    }
}

template <int BN, bool HAS_IDS>
__launch_bounds__(MX4_NTHREADS, mx4_occupancy<BN>())
static __global__ void k_mxfp4_k128(
        const char * __restrict__ x, const int * __restrict__ y,
        const int32_t * __restrict__ ids_dst, const ggml_cuda_mm_id_tile_spec * __restrict__ tile_spec,
        float * __restrict__ dst,
        const int m, const int ncols_dst, const int ksteps,
        const int64_t row_bytes, const int64_t stride_channel_x_bytes, const int64_t stride_sample_x_bytes,
        const int64_t stride_y, const int64_t stride_channel_y_ints, const int64_t stride_sample_y_ints,
        const int64_t stride_col_dst, const int64_t stride_channel_dst, const int64_t stride_sample_dst,
        const int nti, const int ntj, const int nchannels_y, const int channel_ratio, const int sample_ratio) {
#if __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE
    constexpr int NST = mx4_nstages<BN>();
    constexpr int SB  = mx4_stage_bytes<BN>();
    constexpr int NJ  = BN / 8;

    extern __shared__ __align__(16) char smem_raw[];
    int * ids_dst_shared = reinterpret_cast<int *>(smem_raw + NST * SB);

    // 2D L2-aware CTA swizzle: GROUP_M=16 M-tiles inner, jt outer.
    const int linear_id    = blockIdx.x;
    const int num_in_group = MX4_GROUP_M * ntj;
    const int group_id     = linear_id / num_in_group;
    const int first_m      = group_id * MX4_GROUP_M;
    const int group_size_m = min(nti - first_m, MX4_GROUP_M);
    const int in_group     = linear_id % num_in_group;
    const int it           = first_m + (in_group % group_size_m);
    const int jt           = in_group / group_size_m;

    const int m0 = it * MX4_BM;

    int col_low  = jt * BN;
    int col_high = min(col_low + BN, ncols_dst);
    int zt       = 0;
    int wt       = 0;

    if constexpr (HAS_IDS) {
        const ggml_cuda_mm_id_tile_spec tsj = tile_spec[jt];
        zt       = tsj.expert;
        col_low  = tsj.col_low;
        col_high = tsj.col_high;
        if (col_low >= col_high) {
            return;
        }
    } else {
        wt = blockIdx.z / nchannels_y;
        zt = blockIdx.z % nchannels_y;
        if (col_low >= col_high) {
            return;
        }
    }

    const int n_valid = col_high - col_low;
    const int n_load  = min(BN, (n_valid + 7) & ~7);

    if constexpr (HAS_IDS) {
        if (threadIdx.x < n_valid) {
            ids_dst_shared[threadIdx.x] = ids_dst[col_low + threadIdx.x];
        }
    }

    const char * x_base;
    const block_q8_1_mmq * y_base;
    float * dst_base;
    if constexpr (HAS_IDS) {
        x_base   = x + int64_t(zt) * stride_channel_x_bytes;
        y_base   = reinterpret_cast<const block_q8_1_mmq *>(y);
        dst_base = dst;
    } else {
        const int x_ch = zt / channel_ratio;
        const int x_sm = wt / sample_ratio;
        x_base   = x + int64_t(x_sm) * stride_sample_x_bytes + int64_t(x_ch) * stride_channel_x_bytes;
        y_base   = reinterpret_cast<const block_q8_1_mmq *>(y + int64_t(wt) * stride_sample_y_ints + int64_t(zt) * stride_channel_y_ints);
        dst_base = dst + int64_t(wt) * stride_sample_dst + int64_t(zt) * stride_channel_dst;
    }

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int q    = lane & 3;

    // Prologue: enqueue NST - 1 async stages.
#pragma unroll
    for (int p = 0; p < NST - 1; ++p) {
        if (p < ksteps) {
            mx4_load_stage<BN>(smem_raw + p * SB, x_base, y_base, p, m0, m, col_low, n_valid, n_load, row_bytes, stride_y);
        } else {
            mx4_cp_commit();
        }
    }

    float acc[NJ][4];
#pragma unroll
    for (int j = 0; j < NJ; ++j) {
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            acc[j][l] = 0.0f;
        }
    }
#pragma unroll 1
    for (int k = 0; k < ksteps; ++k) {
        asm volatile("cp.async.wait_group %0;" :: "n"(NST - 2) : "memory");
        __syncthreads();
        const int next = k + NST - 1;
        if (next < ksteps) {
            mx4_load_stage<BN>(smem_raw + (next % NST) * SB, x_base, y_base, next, m0, m, col_low, n_valid, n_load, row_bytes, stride_y);
        } else {
            mx4_cp_commit();
        }
        const char * xs = smem_raw + (k % NST) * SB;
        const char * ys = xs + MX4_BM * MX4_X_ROW_BYTES;
        mx4_kstep_8x1<BN>(xs, ys, warp, lane, n_valid, acc);
    }
    asm volatile("cp.async.wait_all;" ::: "memory");

    const int row0 = m0 + warp * 16 + (lane >> 2);
#pragma unroll
    for (int j = 0; j < NJ; ++j) {
        if (j * 8 < n_valid) {
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                const int row = row0 + (l >> 1) * 8;
                const int cl  = j * 8 + 2 * q + (l & 1);
                if (row < m && cl < n_valid) {
                    if constexpr (HAS_IDS) {
                        const int dst_col = ids_dst_shared[cl];
                        dst_base[int64_t(dst_col) * stride_col_dst + row] = acc[j][l];
                    } else {
                        dst_base[int64_t(col_low + cl) * stride_col_dst + row] = acc[j][l];
                    }
                }
            }
        }
    }
#else
    GGML_UNUSED_VARS(x, y, ids_dst, tile_spec, dst, m, ncols_dst, ksteps,
                     row_bytes, stride_channel_x_bytes, stride_sample_x_bytes,
                     stride_y, stride_channel_y_ints, stride_sample_y_ints,
                     stride_col_dst, stride_channel_dst, stride_sample_dst,
                     nti, ntj, nchannels_y, channel_ratio, sample_ratio);
    NO_DEVICE_CODE;
#endif
}

template <int BN, bool HAS_IDS>
static void mx4_launch(const mmq_args & args, cudaStream_t stream) {
    constexpr int smem = mx4_smem_bytes<BN>();
    CUDA_SET_SHARED_MEMORY_LIMIT((k_mxfp4_k128<BN, HAS_IDS>), smem);

    const int nti  = int((args.nrows_x + MX4_BM - 1) / MX4_BM);
    const int ntj  = HAS_IDS ? int(args.ntj) : int((args.ncols_dst + BN - 1) / BN);
    const int ntzw = HAS_IDS ? 1 : int(args.nchannels_y * args.nsamples_y);

    const int channel_ratio = HAS_IDS ? 1 : int(args.nchannels_y / args.nchannels_x);
    const int sample_ratio  = HAS_IDS ? 1 : int(args.nsamples_y  / args.nsamples_x);

    const dim3 grid(uint32_t(nti * ntj), 1, uint32_t(ntzw));
    k_mxfp4_k128<BN, HAS_IDS><<<grid, MX4_NTHREADS, smem, stream>>>(
        args.x, args.y, args.ids_dst, args.tile_spec, args.dst,
        int(args.nrows_x), int(args.ncols_dst), int(args.ncols_x / 128),
        int64_t(args.stride_row_x) * int64_t(sizeof(block_mxfp4)),
        int64_t(args.stride_channel_x) * int64_t(sizeof(block_mxfp4)),
        int64_t(args.stride_sample_x)  * int64_t(sizeof(block_mxfp4)),
        args.ncols_y, args.stride_channel_y, args.stride_sample_y,
        args.nrows_dst, args.stride_channel_dst, args.stride_sample_dst,
        nti, ntj, int(args.nchannels_y), channel_ratio, sample_ratio);
    CUDA_CHECK(cudaGetLastError());
}

static int mx4_pick_bn_dense(const int64_t m, const int64_t n, const int64_t ntzw, const int nsm, const size_t smpbo) {
    if (const int f = mx4_forced_bn(); f != 0) {
        const size_t smem = f == 128 ? mx4_smem_bytes<128>() : f == 64 ? mx4_smem_bytes<64>() : mx4_smem_bytes<32>();
        if (smem <= smpbo) {
            return f;
        }
    }
    const int64_t nti = (m + MX4_BM - 1) / MX4_BM;
    const int64_t tiles128 = nti * ((n + 127) / 128) * ntzw;
    const int64_t tiles64  = nti * ((n +  63) /  64) * ntzw;
    // Prefer BN=64 (2 CTAs/SM, 16 warps/SM) for medium grids; BN=128 (3-stage cp.async, 16x A-reuse)
    // once there are enough tiles (>= 2 full waves) to amortize 1 CTA/SM and dominate large T.
    if (mx4_smem_bytes<128>() <= smpbo && n >= 2048 && tiles128 >= 2 * nsm) {
        return 128;
    }
    if (mx4_smem_bytes<64>() <= smpbo && tiles64 >= std::max<int64_t>(1, nsm / 2)) {
        return 64;
    }
    return mx4_smem_bytes<32>() <= smpbo ? 32 : (mx4_smem_bytes<64>() <= smpbo ? 64 : 128);
}

static int mx4_pick_bn_moe(const int J_best, const size_t smpbo) {
    int bn = (J_best <= 32) ? 32 : (J_best <= 64 ? 64 : 128);
    if (const int f = mx4_forced_bn(); f >= J_best) {
        bn = f;
    }
    const size_t smem = bn == 128 ? mx4_smem_bytes<128>() : bn == 64 ? mx4_smem_bytes<64>() : mx4_smem_bytes<32>();
    return smem <= smpbo ? bn : 0;
}

#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

} // namespace

bool ggml_cuda_mxfp4_k128_enabled() {
    static const bool enabled = [] {
        const char * e = getenv("GGML_CUDA_MXFP4_K128");
        return e == nullptr || atoi(e) != 0;
    }();
    return enabled;
}

bool ggml_cuda_mxfp4_k128_wants_d128(
        const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids,
        const bool convrot, const ggml_tensor * paired_src0, const ggml_cuda_mm_fusion_args_host * fusion,
        const int cc, const size_t smpbo, const ggml_prec prec_src1) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    if (!ggml_cuda_mxfp4_k128_enabled() || src0->type != GGML_TYPE_MXFP4 ||
            convrot || paired_src0 != nullptr || fusion != nullptr || prec_src1 != GGML_PREC_Q8) {
        return false;
    }
    if (!GGML_CUDA_CC_IS_NVIDIA(cc) || !ampere_mma_available(cc)) {
        return false;
    }
    if (smpbo < mx4_smem_bytes<128>()) {
        return false;
    }

    const int64_t ne00 = src0->ne[0];
    const int64_t ne01 = src0->ne[1];
    const int64_t ne02 = src0->ne[2];
    const int64_t ne03 = src0->ne[3];
    const int64_t ne11 = src1->ne[1];
    const int64_t ne12 = src1->ne[2];
    const int64_t ne13 = src1->ne[3];

    if (ne00 <= 0 || (ne00 % 128) != 0 || (ne00 / 128) > INT_MAX ||
            ne01 <= 0 || ne01 > INT_MAX - MX4_BM) {
        return false;
    }
    if (reinterpret_cast<uintptr_t>(src0->data) % 4 != 0) {
        return false;
    }

    const size_t ts0 = ggml_type_size(GGML_TYPE_MXFP4);
    const int64_t s01 = src0->nb[1] / ts0;
    const int64_t s02 = src0->nb[2] / ts0;
    const int64_t s03 = src0->nb[3] / ts0;
    if (s01 < ne00 / QK_MXFP4 || (s01 % 4) != 0 || (s02 % 4) != 0 || (s03 % 4) != 0) {
        return false;
    }

    const int64_t nti = (ne01 + MX4_BM - 1) / MX4_BM;
    if (ids != nullptr) {
        const int64_t ne_get_rows = ne12 * ids->ne[0];
        if (ne_get_rows <= 0 || ne_get_rows > INT_MAX || ne13 != 1) {
            return false;
        }
        const int64_t max_ntj = std::max(ne_get_rows + ne02, ne02 * ((ne12 + 7) / 8));
        if (nti > INT_MAX / std::max<int64_t>(1, max_ntj)) {
            return false;
        }
    } else {
        if (ne11 <= 0 || ne11 > INT_MAX || ne12 * ne13 > 65535 ||
                (ne12 % ne02) != 0 || (ne13 % ne03) != 0) {
            return false;
        }
        const int64_t max_ntj = (ne11 + 31) / 32;
        if (nti > INT_MAX / std::max<int64_t>(1, max_ntj)) {
            return false;
        }
    }
    return true;
#else
    GGML_UNUSED_VARS(src0, src1, ids, convrot, paired_src0, fusion, cc, smpbo, prec_src1);
    return false;
#endif
}

void ggml_cuda_mul_mat_q_mxfp4_k128(
        ggml_backend_cuda_context & ctx, const mmq_args & args, cudaStream_t stream) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    GGML_UNUSED(ctx);
    const auto & dev = ggml_cuda_info().devices[ggml_cuda_get_device()];
    const bool has_ids = args.ids_dst != nullptr;
    const int bn = has_ids
        ? mx4_pick_bn_moe(args.J_best, dev.smpbo)
        : mx4_pick_bn_dense(args.nrows_x, args.ncols_dst, args.nchannels_y * args.nsamples_y, dev.nsm, dev.smpbo);
    GGML_ASSERT(bn == 32 || bn == 64 || bn == 128);

    static std::atomic<bool> logged{false};
    if (!logged.exchange(true, std::memory_order_relaxed)) {
        GGML_LOG_INFO("%s: GGML_CUDA_MXFP4_K128 ENGAGED (ids=%d m=%lld n=%lld k=%lld bn=%d)\n",
                      __func__, int(has_ids), (long long) args.nrows_x, (long long) args.ncols_dst,
                      (long long) args.ncols_x, bn);
    }

    if (has_ids) {
        switch (bn) {
            case 128: mx4_launch<128, true>(args, stream); break;
            case 64:  mx4_launch<64,  true>(args, stream); break;
            default:  mx4_launch<32,  true>(args, stream); break;
        }
    } else {
        switch (bn) {
            case 128: mx4_launch<128, false>(args, stream); break;
            case 64:  mx4_launch<64,  false>(args, stream); break;
            default:  mx4_launch<32,  false>(args, stream); break;
        }
    }
#else
    GGML_UNUSED_VARS(ctx, args, stream);
    GGML_ABORT("MXFP4 K128 requires Ampere CUDA");
#endif
}
