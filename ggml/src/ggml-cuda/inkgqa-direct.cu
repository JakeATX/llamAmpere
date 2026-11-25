// [INKGQA-4] Direct 4/4 SJ-KVaRN tile loader for the packed D128 prefill route (see inkgqa-direct.cuh).
//
// Block = 16 warps (512 threads, 1 CTA/SM, warp-specialized):
//   - Warps 0..11 (12 consumer warps): 1 packed head = 2 KV heads of D=128 = 6 q heads x BM=32 query rows (RW=2).
//     Warp w serves KV half = w/6, q head within KV group = (w%6)/2, row sub-block = w%2 (rows 16*(w%2)..+16).
//     Q slice kk=0 stays in 4 regs (qf0[4]); slices kk=1..7 live in Q_smem (43,008 B) so consumer peak regs stay
//     under 128/thread (zero local spills under __launch_bounds__(512, 1)).
//   - Warps 12..15 (4 producer warps, 1 per SM sub-partition): cp.async double-buffered raw 4/4 K and V records
//     (raw_smem[2], 5,184 B each), decode into tmp_smem (16 rows x 132 half2, bank-conflict free), run the exact
//     256-point Hadamard butterfly (sj_kvarn_rot256_row8) and pack f16 halves into single-buffered K_smem and V_smem.
// Split K/V ping-pong via named barriers (1..5): while consumers run QK MMA + softmax on K_smem, producers decode V
// into V_smem; while consumers run PV MMA on V_smem, producers decode the next tile's K into K_smem.
// Numerics: exact match to k_ink_sj_d128_expand + inkgqa_fa<RW, GQ_PLAIN> (same decode, butterfly, f16 rounding,
// tile lists, key split, MMA order, softmax and combine).

#include "inkgqa-direct.cuh"
#include "fattn-common.cuh"
#include "fattn-mma-f16.cuh"

#include <algorithm>
#include <atomic>
#include <climits>
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace {

constexpr int   DGQ_D        = 128;
constexpr int   DGQ_BN       = 32;                   // keys per tile
constexpr int   DGQ_LD       = DGQ_D + 8;            // shared KV row stride in halves (272 B, conflict-free ldmatrix)
constexpr int   DGQ_G        = 3;                    // q heads per 128-wide KV head
constexpr int   DGQ_RW       = 2;                    // row warps per q head per CTA
constexpr int   DGQ_BM       = 16 * DGQ_RW;          // 32 query rows per CTA
constexpr int   DGQ_CWARPS   = 2 * DGQ_G * DGQ_RW;   // 12 consumer warps (384 threads)
constexpr int   DGQ_PWARPS   = 4;                    // 4 producer warps (128 threads)
constexpr int   DGQ_NWARPS   = DGQ_CWARPS + DGQ_PWARPS;
constexpr int   DGQ_NTHREADS = DGQ_NWARPS * WARP_SIZE; // 512
constexpr int   DGQ_PTHREADS = DGQ_PWARPS * WARP_SIZE; // 128
constexpr int   DGQ_TMP_LD2  = 132;                  // tmp_smem row stride in half2 (528 B = 4 mod 32 banks)
constexpr int   DGQ_Q_SLICES = 7;                    // Q kk=1..7 in shared memory; kk=0 in registers
constexpr float DGQ_LOG2E    = 1.4426950408889634f;
constexpr uint32_t DGQ_WHOLE = 1u << 30;

// Raw staging slot offsets (16-byte aligned; slot 0 holds K, slot 1 holds V).
constexpr uint32_t DGQ_RAW_STRIP   = 2048;           // 16 rows x 256 x 4b payload
constexpr uint32_t DGQ_RAW_K_TOK   = 4096;           // 2 strips x 32 B
constexpr uint32_t DGQ_RAW_K_SCALE = 4160;           // 512 B (32 chunks, swizzled)
constexpr uint32_t DGQ_RAW_K_ZERO  = 4672;           // 512 B (32 chunks, swizzled)
constexpr uint32_t DGQ_RAW_V_SCALE = 4096;           // 2 strips x 32 B
constexpr uint32_t DGQ_RAW_V_ZERO  = 4160;           // 2 strips x 32 B
constexpr uint32_t DGQ_RAW_V_CH    = 4224;           // 512 B (32 chunks, swizzled)
constexpr uint32_t DGQ_RAW_SLOT    = 5184;           // max(5184 K, 4736 V), multiple of 16

// Dynamic shared memory layout (all offsets 16-byte aligned).
constexpr size_t DGQ_SMEM_K_BYTES   = (size_t) 2 * DGQ_BN * DGQ_LD * sizeof(half);               // 17,408 B
constexpr size_t DGQ_SMEM_V_BYTES   = (size_t) 2 * DGQ_BN * DGQ_LD * sizeof(half);               // 17,408 B
constexpr size_t DGQ_SMEM_Q_BYTES   = (size_t) DGQ_Q_SLICES * DGQ_CWARPS * WARP_SIZE * 16;       // 43,008 B
constexpr size_t DGQ_SMEM_TMP_BYTES = (size_t) 16 * DGQ_TMP_LD2 * sizeof(half2);                 //  8,448 B
constexpr size_t DGQ_SMEM_RAW_BYTES = (size_t) 2 * DGQ_RAW_SLOT;                                 // 10,368 B
constexpr size_t DGQ_OFF_K          = 0;
constexpr size_t DGQ_OFF_V          = DGQ_OFF_K   + DGQ_SMEM_K_BYTES;                            // 17,408
constexpr size_t DGQ_OFF_Q          = DGQ_OFF_V   + DGQ_SMEM_V_BYTES;                            // 34,816
constexpr size_t DGQ_OFF_TMP        = DGQ_OFF_Q   + DGQ_SMEM_Q_BYTES;                            // 77,824
constexpr size_t DGQ_OFF_RAW        = DGQ_OFF_TMP + DGQ_SMEM_TMP_BYTES;                          // 86,272
constexpr size_t DGQ_SMEM_BYTES     = DGQ_OFF_RAW + DGQ_SMEM_RAW_BYTES;                          // 96,640 B

// Named PTX barriers (avoid barrier 0 used by __syncthreads).
constexpr int DGQ_BAR_K_READY = 1;
constexpr int DGQ_BAR_K_FREE  = 2;
constexpr int DGQ_BAR_V_READY = 3;
constexpr int DGQ_BAR_V_FREE  = 4;
constexpr int DGQ_BAR_PROD    = 5;

struct dgq_params {
    const char *    K;
    const char *    V;
    const char *    body;
    const int32_t * desc;
    size_t k_row_stride, k_head_stride;
    size_t v_row_stride, v_head_stride;
    const float *   Q;            // [H_sub][T][128] f32 contiguous for this sub-group
    const half *    M;            // f16 broadcast mask, halves per query row (or nullptr)
    int64_t         m_t;
    int             m_al4;
    const uint32_t * mp;          // one-bit packed mask, words per query row (or nullptr)
    int64_t         mp_t;
    const float *   sinks;        // [H_sub] per q head, or nullptr
    float *         O;            // [T][H_total][128] f32 base of the full job output
    float *         lse;          // [T][H_total] natural log base, or nullptr
    float *         part_o;       // split > 1: [split][T][H_sub][128]
    float2 *        part_ml;      // split > 1: [split][T][H_sub] (max in log2 units, sum)
    const uint32_t * tiles;       // [n_rb_ref][NT]
    const int32_t * n_tiles;      // [n_rb_ref]
    int head0;                    // first packed head of this sub-group (in cache space)
    int h_off;                    // first q head offset of this sub-group inside job.O / job.lse
    int H_sub;                    // q heads in this sub-group (6 * G_sub)
    int H_total;                  // total q heads in job.O / job.lse (6 * job.n_packed)
    int NT, T, n_kv, split;
    int rb_shift;                 // 1 when tile lists use BM=64 (default), 0 when BM=32
    float scale;
};

static __device__ __forceinline__ int dgq_swz_k(const int q) {
    return q ^ ((q >> 3) << 1);
}

static __device__ __forceinline__ int dgq_swz_v(const int q) {
    return q ^ ((q >> 3) & 3);
}

static __device__ __forceinline__ uint32_t dgq_h2u(const float x, const float y) {
#ifdef FP16_AVAILABLE
    const half2 h = __floats2half2_rn(x, y);
    uint32_t u;
    memcpy(&u, &h, sizeof(u));
    return u;
#else
    GGML_UNUSED_VARS(x, y);
    NO_DEVICE_CODE;
    return 0u;
#endif
}

static __device__ __forceinline__ void dgq_mma(float (&c)[4], const uint32_t (&a)[4], const uint32_t b0, const uint32_t b1) {
#if defined(AMPERE_MMA_AVAILABLE) && defined(CP_ASYNC_AVAILABLE)
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
    GGML_UNUSED_VARS(c, a, b0, b1);
    NO_DEVICE_CODE;
#endif
}

static __device__ __forceinline__ void dgq_ldsm4(uint32_t & r0, uint32_t & r1, uint32_t & r2, uint32_t & r3, const half * p) {
#if defined(AMPERE_MMA_AVAILABLE) && defined(CP_ASYNC_AVAILABLE)
    const uint32_t a = (uint32_t) __cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a));
#else
    GGML_UNUSED_VARS(r0, r1, r2, r3, p);
    NO_DEVICE_CODE;
#endif
}

static __device__ __forceinline__ void dgq_ldsm4_t(uint32_t & r0, uint32_t & r1, uint32_t & r2, uint32_t & r3, const half * p) {
#if defined(AMPERE_MMA_AVAILABLE) && defined(CP_ASYNC_AVAILABLE)
    const uint32_t a = (uint32_t) __cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a));
#else
    GGML_UNUSED_VARS(r0, r1, r2, r3, p);
    NO_DEVICE_CODE;
#endif
}

static __device__ __forceinline__ void dgq_cp16(const uint32_t dst_s, const void * src) {
#if defined(AMPERE_MMA_AVAILABLE) && defined(CP_ASYNC_AVAILABLE)
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst_s), "l"(src) : "memory");
#else
    GGML_UNUSED_VARS(dst_s, src);
    NO_DEVICE_CODE;
#endif
}

static __device__ __forceinline__ void dgq_cp_commit() {
#if defined(AMPERE_MMA_AVAILABLE) && defined(CP_ASYNC_AVAILABLE)
    asm volatile("cp.async.commit_group;" ::: "memory");
#else
    NO_DEVICE_CODE;
#endif
}

template <int N>
static __device__ __forceinline__ void dgq_cp_wait() {
#if defined(AMPERE_MMA_AVAILABLE) && defined(CP_ASYNC_AVAILABLE)
    asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory");
#else
    NO_DEVICE_CODE;
#endif
}

template <int BAR, int NTHREADS>
static __device__ __forceinline__ void dgq_bar_sync() {
#if defined(AMPERE_MMA_AVAILABLE) && defined(CP_ASYNC_AVAILABLE)
    asm volatile("bar.sync %0, %1;" :: "n"(BAR), "n"(NTHREADS) : "memory");
#else
    NO_DEVICE_CODE;
#endif
}

template <int BAR, int NTHREADS>
static __device__ __forceinline__ void dgq_bar_arrive() {
#if defined(AMPERE_MMA_AVAILABLE) && defined(CP_ASYNC_AVAILABLE)
    asm volatile("bar.arrive %0, %1;" :: "n"(BAR), "n"(NTHREADS) : "memory");
#else
    NO_DEVICE_CODE;
#endif
}

// Same tile classification as inkgqa.cu (dead = 0, partial = 1, all-zero = 2).
template <int BM>
static __global__ void inkgqa_direct_tile_flags(const half * __restrict__ M, const int64_t m_t,
        const uint32_t * __restrict__ MP, const int64_t mp_t, const int T, const int n_kv, const int NT,
        uint8_t * __restrict__ flags) {
    const int tile = blockIdx.x;
    const int rb   = blockIdx.y;
    bool any  = false;
    bool all0 = (tile + 1) * DGQ_BN <= n_kv;
    for (int e = threadIdx.x; e < BM * DGQ_BN; e += blockDim.x) {
        const int row = rb * BM + e / DGQ_BN;
        const int key = tile * DGQ_BN + e % DGQ_BN;
        if (row < T && key < n_kv) {
            const float v = MP ? (((MP[(int64_t) row * mp_t + key / 32] >> (key % 32)) & 1u) ? 0.0f : -INFINITY)
                               : __half2float(M[(int64_t) row * m_t + key]);
            any  |= v != -INFINITY;
            all0 &= v == 0.0f;
        }
    }
    any  = __syncthreads_or(any);
    all0 = __syncthreads_and(all0);
    if (threadIdx.x == 0) {
        flags[(int64_t) rb * NT + tile] = any ? (all0 ? 2 : 1) : 0;
    }
}

// Live tile list per row block in ascending order (| DGQ_WHOLE), matching inkgqa.cu.
static __global__ void inkgqa_direct_tile_lists(const uint8_t * __restrict__ flags, const int NT,
        uint32_t * __restrict__ tiles, int32_t * __restrict__ n_tiles) {
    const int rb   = blockIdx.x;
    const int lane = threadIdx.x;
    int cnt = 0;
    for (int t0 = 0; t0 < NT; t0 += WARP_SIZE) {
        const int t = t0 + lane;
        const int f = t < NT ? flags[(int64_t) rb * NT + t] : 0;
        const unsigned bal = __ballot_sync(0xFFFFFFFF, f != 0);
        if (f) {
            tiles[(int64_t) rb * NT + cnt + __popc(bal & ((1u << lane) - 1))] = (uint32_t) t | (f == 2 ? DGQ_WHOLE : 0u);
        }
        cnt += __popc(bal);
    }
    if (lane == 0) {
        n_tiles[rb] = cnt;
    }
}

static __device__ __forceinline__ void dgq_row_final(const dgq_params & p, const int h, float M, float L,
        float & f, float & lse_out) {
    float Ls = L, Ms = M, sa = 1.0f;
    if (p.sinks) {
        const float s2 = p.sinks[h] * DGQ_LOG2E;
        const float M2 = fmaxf(Ms, s2);
        sa = Ms == -INFINITY ? 0.0f : exp2f(Ms - M2);
        Ls = Ls * sa + exp2f(s2 - M2);
        Ms = M2;
    }
    f = Ls > 0.0f ? sa / Ls : 0.0f;
    lse_out = Ls > 0.0f ? (Ms + log2f(Ls)) / DGQ_LOG2E : -INFINITY;
}

static __global__ void __launch_bounds__(DGQ_NTHREADS, 1) inkgqa_direct_fa(const dgq_params p) {
#if defined(AMPERE_MMA_AVAILABLE) && defined(CP_ASYNC_AVAILABLE)
    extern __shared__ __align__(16) char smem[];
    half  * K_smem   = reinterpret_cast<half *>(smem + DGQ_OFF_K);
    half  * V_smem   = reinterpret_cast<half *>(smem + DGQ_OFF_V);
    uint4 * Q_smem   = reinterpret_cast<uint4 *>(smem + DGQ_OFF_Q);
    half2 * tmp_smem = reinterpret_cast<half2 *>(smem + DGQ_OFF_TMP);
    char  * raw_k    = smem + DGQ_OFF_RAW;
    char  * raw_v    = smem + DGQ_OFF_RAW + DGQ_RAW_SLOT;

    const int tid    = threadIdx.x;
    const int warp   = tid / WARP_SIZE;
    const int lane   = tid % WARP_SIZE;
    const int rb32   = blockIdx.x;
    const int ph_loc = blockIdx.y;
    const int z      = blockIdx.z;

    const int rb_ref = rb32 >> p.rb_shift;
    const uint32_t * tl = p.tiles + (int64_t) rb_ref * p.NT;
    const int cnt = p.n_tiles[rb_ref];
    const int it0 = (int) (((int64_t) cnt * z) / p.split);
    const int it1 = (int) (((int64_t) cnt * (z + 1)) / p.split);

    if (warp >= DGQ_CWARPS) {
        // Producer warps 12..15 (128 threads): cp.async raw records, decode, 256-pt butterfly, write K_smem / V_smem.
        if (it0 >= it1) {
            return;
        }
        const int pw   = warp - DGQ_CWARPS; // 0..3
        const int ptid = pw * WARP_SIZE + lane;
        const int head = p.head0 + ph_loc;
        const fattn_sj_kvarn_ctx kv = fattn_sj_kvarn_make_ctx(
            p.body, p.desc, head, 256, 4, 4, p.k_head_stride, p.v_head_stride);
        const int visible_end = p.desc[GGML_SJKVARN_DESC_N];
        const uint32_t raw_k_s = (uint32_t) __cvta_generic_to_shared(raw_k);
        const uint32_t raw_v_s = (uint32_t) __cvta_generic_to_shared(raw_v);

        auto issue_raw_k = [&](const int k0) {
            const int p0_0 = k0;
            const int p0_1 = k0 + 16;
            const bool b0 = p0_0 >= kv.S && p0_0 < kv.B;
            const bool b1 = p0_1 >= kv.S && p0_1 < kv.B;
            int g0 = 0, sl0 = 0, g1 = 0, sl1 = 0;
            const char * rec0 = nullptr;
            const char * rec1 = nullptr;
            if (b0) {
                const int off0 = p0_0 - kv.S;
                g0   = off0 / kv.G;
                sl0  = (off0 - g0 * kv.G) >> 4;
                rec0 = fattn_sj_kvarn_rec(kv, g0);
                dgq_cp16(raw_k_s + 16 * ptid, rec0 + (size_t) sl0 * DGQ_RAW_STRIP + 16 * ptid);
            }
            if (b1) {
                const int off1 = p0_1 - kv.S;
                g1   = off1 / kv.G;
                sl1  = (off1 - g1 * kv.G) >> 4;
                rec1 = (b0 && g1 == g0) ? rec0 : fattn_sj_kvarn_rec(kv, g1);
                dgq_cp16(raw_k_s + DGQ_RAW_STRIP + 16 * ptid, rec1 + (size_t) sl1 * DGQ_RAW_STRIP + 16 * ptid);
            }
            if (ptid < 2) {
                if (b0) {
                    dgq_cp16(raw_k_s + DGQ_RAW_K_TOK + 16 * ptid, rec0 + kv.k_tok + sl0 * 32 + 16 * ptid);
                }
            } else if (ptid < 4) {
                if (b1) {
                    const int q = ptid - 2;
                    dgq_cp16(raw_k_s + DGQ_RAW_K_TOK + 32 + 16 * q, rec1 + kv.k_tok + sl1 * 32 + 16 * q);
                }
            } else if (ptid < 36) {
                if (b0 || b1) {
                    const int q = ptid - 4;
                    const char * rm = b0 ? rec0 : rec1;
                    dgq_cp16(raw_k_s + DGQ_RAW_K_SCALE + 16 * dgq_swz_k(q), rm + kv.k_scale + 16 * q);
                }
            } else if (ptid < 68) {
                if (b0 || b1) {
                    const int q = ptid - 36;
                    const char * rm = b0 ? rec0 : rec1;
                    dgq_cp16(raw_k_s + DGQ_RAW_K_ZERO + 16 * dgq_swz_k(q), rm + kv.k_zero + 16 * q);
                }
            }
        };

        auto issue_raw_v = [&](const int k0) {
            const int p0_0 = k0;
            const int p0_1 = k0 + 16;
            const bool b0 = p0_0 >= kv.S && p0_0 < kv.B;
            const bool b1 = p0_1 >= kv.S && p0_1 < kv.B;
            int g0 = 0, sl0 = 0, g1 = 0, sl1 = 0;
            const char * rec0 = nullptr;
            const char * rec1 = nullptr;
            if (b0) {
                const int off0 = p0_0 - kv.S;
                g0   = off0 / kv.G;
                sl0  = (off0 - g0 * kv.G) >> 4;
                rec0 = fattn_sj_kvarn_rec(kv, g0);
                dgq_cp16(raw_v_s + 16 * ptid, rec0 + kv.v_payload + (size_t) sl0 * DGQ_RAW_STRIP + 16 * ptid);
            }
            if (b1) {
                const int off1 = p0_1 - kv.S;
                g1   = off1 / kv.G;
                sl1  = (off1 - g1 * kv.G) >> 4;
                rec1 = (b0 && g1 == g0) ? rec0 : fattn_sj_kvarn_rec(kv, g1);
                dgq_cp16(raw_v_s + DGQ_RAW_STRIP + 16 * ptid, rec1 + kv.v_payload + (size_t) sl1 * DGQ_RAW_STRIP + 16 * ptid);
            }
            if (ptid < 2) {
                if (b0) {
                    dgq_cp16(raw_v_s + DGQ_RAW_V_SCALE + 16 * ptid, rec0 + kv.v_scale + sl0 * 32 + 16 * ptid);
                }
            } else if (ptid < 4) {
                if (b1) {
                    const int q = ptid - 2;
                    dgq_cp16(raw_v_s + DGQ_RAW_V_SCALE + 32 + 16 * q, rec1 + kv.v_scale + sl1 * 32 + 16 * q);
                }
            } else if (ptid < 6) {
                if (b0) {
                    const int q = ptid - 4;
                    dgq_cp16(raw_v_s + DGQ_RAW_V_ZERO + 16 * q, rec0 + kv.v_zero + sl0 * 32 + 16 * q);
                }
            } else if (ptid < 8) {
                if (b1) {
                    const int q = ptid - 6;
                    dgq_cp16(raw_v_s + DGQ_RAW_V_ZERO + 32 + 16 * q, rec1 + kv.v_zero + sl1 * 32 + 16 * q);
                }
            } else if (ptid < 40) {
                if (b0 || b1) {
                    const int q = ptid - 8;
                    const char * rm = b0 ? rec0 : rec1;
                    dgq_cp16(raw_v_s + DGQ_RAW_V_CH + 16 * dgq_swz_v(q), rm + kv.v_ch + 16 * q);
                }
            }
        };

        auto decode_ring = [&](const int p0, const bool is_v) {
            const char * base = (is_v ? p.V : p.K) + (size_t) head * (is_v ? p.v_head_stride : p.k_head_stride);
            const size_t rstride = is_v ? p.v_row_stride : p.k_row_stride;
            const int kv_type = is_v ? kv.type_v : kv.type_k;
            const float tq6_mag = kv_type == GGML_TYPE_TQ6_0 ? TQ6_CENTROIDS[32 + lane] : 0.0f;
            const int col = ptid; // 0..127 half2 pairs
            for (int r = 0; r < 16; ++r) {
                const int pos = p0 + r;
                half2 val = make_half2(0.0f, 0.0f);
                if (pos < visible_end) {
                    const int row = pos < kv.S ? pos : kv.S + (pos - kv.S) % kv.cap;
                    const bool f16_sink = pos < kv.S && kv.sink_type == GGML_TYPE_F16;
                    const char * rp = f16_sink ? fattn_sj_kvarn_sink_row(base, kv, rstride, row, is_v)
                                               : base + (size_t) row * rstride;
                    val = fattn_sj_kvarn_ring_pair_warp(rp, col, f16_sink ? GGML_TYPE_F16 : kv_type, tq6_mag);
                }
                tmp_smem[r * DGQ_TMP_LD2 + col] = val;
            }
        };

        auto decode_body_k = [&](const int s, const int p0, const bool staged_meta) {
            const uint32_t * payload = reinterpret_cast<const uint32_t *>(raw_k + (size_t) s * DGQ_RAW_STRIP);
            const half * kt = reinterpret_cast<const half *>(raw_k + DGQ_RAW_K_TOK + (size_t) s * 32);
            const int tt0 = lane >> 2;
            const half2 tok0 = __half2half2(kt[tt0]);
            const half2 tok1 = __half2half2(kt[tt0 + 8]);
            const char * rec_fb = staged_meta ? nullptr : fattn_sj_kvarn_rec(kv, (p0 - kv.S) / kv.G);
#pragma unroll
            for (int c = pw; c < 16; c += DGQ_PWARPS) {
                half2 ks[2], kz[2];
                uint2 us, uz;
                if (staged_meta) {
                    const int q = 8 * (lane & 3) + (c >> 1);
                    const int off = 16 * dgq_swz_k(q) + 8 * (c & 1);
                    us = *reinterpret_cast<const uint2 *>(raw_k + DGQ_RAW_K_SCALE + off);
                    uz = *reinterpret_cast<const uint2 *>(raw_k + DGQ_RAW_K_ZERO  + off);
                } else {
                    const int moff = 2 * ((lane & 3) * 64 + c * 4);
                    us = __ldg(reinterpret_cast<const uint2 *>(rec_fb + kv.k_scale + moff));
                    uz = __ldg(reinterpret_cast<const uint2 *>(rec_fb + kv.k_zero  + moff));
                }
                memcpy(ks, &us, 8);
                memcpy(kz, &uz, 8);
                const uint32_t w = payload[c * WARP_SIZE + lane];
                half2 q4[4];
                fattn_sj_kvarn_decode_word(w, q4);
#pragma unroll
                for (int l = 0; l < 4; ++l) {
                    const int row = tt0 + (l & 1) * 8;
                    const int col = c * 8 + (l >> 1) * 4 + (lane & 3);
                    tmp_smem[row * DGQ_TMP_LD2 + col] =
                        __hmul2(__hfma2(q4[l], ks[l >> 1], kz[l >> 1]), (l & 1) ? tok1 : tok0);
                }
            }
        };

        auto decode_body_v = [&](const int s, const int p0, const bool staged_meta) {
            const uint32_t * payload = reinterpret_cast<const uint32_t *>(raw_v + (size_t) s * DGQ_RAW_STRIP);
            const half2 * vs_p = reinterpret_cast<const half2 *>(raw_v + DGQ_RAW_V_SCALE + (size_t) s * 32);
            const half2 * vz_p = reinterpret_cast<const half2 *>(raw_v + DGQ_RAW_V_ZERO  + (size_t) s * 32);
            const int pidx = lane & 3;
            const half2 vs0 = vs_p[pidx], vs1 = vs_p[pidx + 4];
            const half2 vz0 = vz_p[pidx], vz1 = vz_p[pidx + 4];
            const char * rec_fb = staged_meta ? nullptr : fattn_sj_kvarn_rec(kv, (p0 - kv.S) / kv.G);
#pragma unroll
            for (int c = pw; c < 16; c += DGQ_PWARPS) {
                uint32_t u;
                if (staged_meta) {
                    const int q = 4 * (lane >> 2) + (c >> 2);
                    u = *reinterpret_cast<const uint32_t *>(raw_v + DGQ_RAW_V_CH + 16 * dgq_swz_v(q) + 4 * (c & 3));
                } else {
                    const int moff = 2 * ((lane >> 2) * 32 + c * 2);
                    u = __ldg(reinterpret_cast<const uint32_t *>(rec_fb + kv.v_ch + moff));
                }
                const half2 vch  = fattn_sj_kvarn_u32_as_half2(u);
                const half2 vch0 = __low2half2(vch), vch1 = __high2half2(vch);
                const uint32_t w = payload[c * WARP_SIZE + lane];
                half2 q4[4];
                fattn_sj_kvarn_decode_word(w, q4);
#pragma unroll
                for (int l = 0; l < 4; ++l) {
                    const half2 v = __hmul2(__hfma2(q4[l], (l >> 1) ? vs1 : vs0, (l >> 1) ? vz1 : vz0),
                                            (l & 1) ? vch1 : vch0);
                    uint32_t vu;
                    memcpy(&vu, &v, sizeof(vu));
                    // Pair adjacent channel lanes (lane ^ 4) to write full half2 rows without bank conflicts.
                    const uint32_t vp = __shfl_xor_sync(0xFFFFFFFF, vu, 4);
                    const uint32_t packed = (lane & 4) ? __byte_perm(vp, vu, 0x7632) : __byte_perm(vu, vp, 0x5410);
                    const int row = (l >> 1) * 8 + 2 * (lane & 3) + ((lane >> 2) & 1);
                    const int col = c * 8 + (l & 1) * 4 + (lane >> 3);
                    tmp_smem[row * DGQ_TMP_LD2 + col] = fattn_sj_kvarn_u32_as_half2(packed);
                }
            }
        };

        auto unrotate_strip = [&](half * dst_kv, const int s) {
            const int half_l = lane >> 4;
            half2 * dst_plane = reinterpret_cast<half2 *>(dst_kv + half_l * (DGQ_BN * DGQ_LD)) +
                (s * 16) * (DGQ_LD / 2) + 4 * (lane & 15);
#pragma unroll
            for (int r = pw; r < 16; r += DGQ_PWARPS) {
                const uint4 in4 = *reinterpret_cast<const uint4 *>(tmp_smem + r * DGQ_TMP_LD2 + 4 * lane);
                const half2 * h2 = reinterpret_cast<const half2 *>(&in4);
                float x[8];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 f = __half22float2(h2[j]);
                    x[2 * j]     = f.x;
                    x[2 * j + 1] = f.y;
                }
                sj_kvarn_rot256_row8(x, lane);
                uint4 out4;
                half2 * o2 = reinterpret_cast<half2 *>(&out4);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    o2[j] = __floats2half2_rn(x[2 * j], x[2 * j + 1]);
                }
                *reinterpret_cast<uint4 *>(dst_plane + r * (DGQ_LD / 2)) = out4;
            }
        };

        issue_raw_k((int) (tl[it0] & ~DGQ_WHOLE) * DGQ_BN);
        dgq_cp_commit();

        for (int it = it0; it < it1; ++it) {
            const int k0 = (int) (tl[it] & ~DGQ_WHOLE) * DGQ_BN;
            const bool b0 = k0 >= kv.S && k0 < kv.B;
            const bool b1 = (k0 + 16) >= kv.S && (k0 + 16) < kv.B;
            const bool same_g = !b0 || ((k0 - kv.S) / kv.G == (k0 + 16 - kv.S) / kv.G);

            // Stage V(it) into raw_v while waiting on K(it) in raw_k.
            issue_raw_v(k0);
            dgq_cp_commit();
            dgq_cp_wait<1>();
            dgq_bar_sync<DGQ_BAR_PROD, DGQ_PTHREADS>();

            if (it > it0) {
                dgq_bar_sync<DGQ_BAR_K_FREE, DGQ_NTHREADS>();
            }
            if (b0) { decode_body_k(0, k0, true); } else { decode_ring(k0, false); }
            dgq_bar_sync<DGQ_BAR_PROD, DGQ_PTHREADS>();
            unrotate_strip(K_smem, 0);
            dgq_bar_sync<DGQ_BAR_PROD, DGQ_PTHREADS>();

            if (b1) { decode_body_k(1, k0 + 16, same_g); } else { decode_ring(k0 + 16, false); }
            dgq_bar_sync<DGQ_BAR_PROD, DGQ_PTHREADS>();
            unrotate_strip(K_smem, 1);
            dgq_bar_sync<DGQ_BAR_PROD, DGQ_PTHREADS>();
            dgq_bar_arrive<DGQ_BAR_K_READY, DGQ_NTHREADS>();

            // raw_k is now free: stage K(it + 1) while waiting on V(it) in raw_v.
            if (it + 1 < it1) {
                issue_raw_k((int) (tl[it + 1] & ~DGQ_WHOLE) * DGQ_BN);
                dgq_cp_commit();
                dgq_cp_wait<1>();
            } else {
                dgq_cp_wait<0>();
            }
            dgq_bar_sync<DGQ_BAR_PROD, DGQ_PTHREADS>();

            if (it > it0) {
                dgq_bar_sync<DGQ_BAR_V_FREE, DGQ_NTHREADS>();
            }
            if (b0) { decode_body_v(0, k0, true); } else { decode_ring(k0, true); }
            dgq_bar_sync<DGQ_BAR_PROD, DGQ_PTHREADS>();
            unrotate_strip(V_smem, 0);
            dgq_bar_sync<DGQ_BAR_PROD, DGQ_PTHREADS>();

            if (b1) { decode_body_v(1, k0 + 16, same_g); } else { decode_ring(k0 + 16, true); }
            dgq_bar_sync<DGQ_BAR_PROD, DGQ_PTHREADS>();
            unrotate_strip(V_smem, 1);
            dgq_bar_sync<DGQ_BAR_PROD, DGQ_PTHREADS>();
            dgq_bar_arrive<DGQ_BAR_V_READY, DGQ_NTHREADS>();
        }
        return;
    }

    // Consumer warps 0..11 (384 threads): exact INKGQA m16n8k16 + online softmax math.
    const int gr     = lane / 4;
    const int tq     = lane % 4;
    const int half_w = warp / (DGQ_G * DGQ_RW);            // 0 or 1
    const int c_w    = (warp % (DGQ_G * DGQ_RW)) / DGQ_RW; // 0, 1, 2
    const int r_w    = warp % DGQ_RW;                      // 0 or 1
    const int h      = (2 * ph_loc + half_w) * DGQ_G + c_w;

    const int  ia  = rb32 * DGQ_BM + r_w * 16 + gr;
    const int  ib  = ia + 8;
    const bool va_ = ia < p.T;
    const bool vb_ = ib < p.T;
    const int  ta  = va_ ? ia : p.T - 1;
    const int  tb  = vb_ ? ib : p.T - 1;

    // Pre-scaled f16 Q fragments: kk=0 in qf0[4], kk=1..7 in Q_smem.
    uint32_t qf0[4];
    {
        const float * qa = p.Q + ((int64_t) h * p.T + ta) * DGQ_D;
        const float * qb = p.Q + ((int64_t) h * p.T + tb) * DGQ_D;
#pragma unroll
        for (int kk = 0; kk < DGQ_D / 16; ++kk) {
            const int d = kk * 16 + 2 * tq;
            const float2 a0 = va_ ? *reinterpret_cast<const float2 *>(qa + d)     : make_float2(0.0f, 0.0f);
            const float2 b0 = vb_ ? *reinterpret_cast<const float2 *>(qb + d)     : make_float2(0.0f, 0.0f);
            const float2 a1 = va_ ? *reinterpret_cast<const float2 *>(qa + d + 8) : make_float2(0.0f, 0.0f);
            const float2 b1 = vb_ ? *reinterpret_cast<const float2 *>(qb + d + 8) : make_float2(0.0f, 0.0f);
            uint4 qv;
            qv.x = dgq_h2u(a0.x * p.scale, a0.y * p.scale);
            qv.y = dgq_h2u(b0.x * p.scale, b0.y * p.scale);
            qv.z = dgq_h2u(a1.x * p.scale, a1.y * p.scale);
            qv.w = dgq_h2u(b1.x * p.scale, b1.y * p.scale);
            if (kk == 0) {
                qf0[0] = qv.x; qf0[1] = qv.y; qf0[2] = qv.z; qf0[3] = qv.w;
            } else {
                Q_smem[((kk - 1) * DGQ_CWARPS + warp) * WARP_SIZE + lane] = qv;
            }
        }
    }

    float o[DGQ_D / 8][4];
#pragma unroll
    for (int j = 0; j < DGQ_D / 8; ++j) {
        o[j][0] = o[j][1] = o[j][2] = o[j][3] = 0.0f;
    }
    float ma = -INFINITY, mb = -INFINITY, la = 0.0f, lb = 0.0f;

    const half * K_plane = K_smem + half_w * (DGQ_BN * DGQ_LD);
    const half * V_plane = V_smem + half_w * (DGQ_BN * DGQ_LD);
    const half * kr_base = K_plane + (lane & 7) * DGQ_LD + (lane >> 3) * 8;
    const half * mra = p.M ? p.M + (int64_t) ta * p.m_t : nullptr;
    const half * mrb = p.M ? p.M + (int64_t) tb * p.m_t : nullptr;

    for (int it = it0; it < it1; ++it) {
        const uint32_t e = tl[it];
        const int  k0    = (int) (e & ~DGQ_WHOLE) * DGQ_BN;
        const bool whole = (e & DGQ_WHOLE) != 0;

        // Compact visibility check before QK MMA (keeps peak register count low).
        uint32_t mwa = 0u, mwb = 0u;
        bool any = false;
        if (whole) {
            any = va_ || vb_;
        } else if (p.mp) {
            mwa = va_ ? p.mp[(int64_t) ta * p.mp_t + (k0 >> 5)] : 0u;
            mwb = vb_ ? p.mp[(int64_t) tb * p.mp_t + (k0 >> 5)] : 0u;
            any = (mwa | mwb) != 0u;
        } else {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int c = k0 + 8 * j + 2 * tq;
                if (p.m_al4) {
                    const float2 xa = va_ ? __half22float2(*reinterpret_cast<const half2 *>(mra + c))
                                          : make_float2(-INFINITY, -INFINITY);
                    const float2 xb = vb_ ? __half22float2(*reinterpret_cast<const half2 *>(mrb + c))
                                          : make_float2(-INFINITY, -INFINITY);
                    any |= xa.x != -INFINITY || xa.y != -INFINITY || xb.x != -INFINITY || xb.y != -INFINITY;
                } else {
                    const float xa0 = va_ ? __half2float(mra[c])     : -INFINITY;
                    const float xa1 = va_ ? __half2float(mra[c + 1]) : -INFINITY;
                    const float xb0 = vb_ ? __half2float(mrb[c])     : -INFINITY;
                    const float xb1 = vb_ ? __half2float(mrb[c + 1]) : -INFINITY;
                    any |= xa0 != -INFINITY || xa1 != -INFINITY || xb0 != -INFINITY || xb1 != -INFINITY;
                }
            }
        }
        any = __any_sync(0xFFFFFFFF, any);

        dgq_bar_sync<DGQ_BAR_K_READY, DGQ_NTHREADS>();

        float s[4][4];
        if (any) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                s[j][0] = s[j][1] = s[j][2] = s[j][3] = 0.0f;
            }
            // kk = 0 (qf0 in regs) and kk = 1 (Q_smem slice 0).
            {
                const uint4 q1 = Q_smem[warp * WARP_SIZE + lane];
                const uint32_t a1[4] = {q1.x, q1.y, q1.z, q1.w};
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    uint32_t b0, b1, b2, b3;
                    dgq_ldsm4(b0, b1, b2, b3, kr_base + 8 * j * DGQ_LD);
                    dgq_mma(s[j], qf0, b0, b1);
                    dgq_mma(s[j], a1,  b2, b3);
                }
            }
            // Keep kk = 2, 4, 6 rolled so ptxas never hoists all Q_smem slices into live registers at once.
#pragma unroll 1
            for (int kk = 2; kk < DGQ_D / 16; kk += 2) {
                const uint4 q0 = Q_smem[((kk - 1) * DGQ_CWARPS + warp) * WARP_SIZE + lane];
                const uint4 q1 = Q_smem[(kk * DGQ_CWARPS + warp) * WARP_SIZE + lane];
                const uint32_t a0[4] = {q0.x, q0.y, q0.z, q0.w};
                const uint32_t a1[4] = {q1.x, q1.y, q1.z, q1.w};
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    uint32_t b0, b1, b2, b3;
                    dgq_ldsm4(b0, b1, b2, b3, kr_base + 8 * j * DGQ_LD + kk * 16);
                    dgq_mma(s[j], a0, b0, b1);
                    dgq_mma(s[j], a1, b2, b3);
                }
            }
        }

        if (it + 1 < it1) {
            dgq_bar_arrive<DGQ_BAR_K_FREE, DGQ_NTHREADS>();
        }

        uint32_t pa[DGQ_BN / 16][4];
        if (any) {
            float mxa = -INFINITY, mxb = -INFINITY;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 xa, xb;
                if (whole) {
                    xa = va_ ? make_float2(0.0f, 0.0f) : make_float2(-INFINITY, -INFINITY);
                    xb = vb_ ? make_float2(0.0f, 0.0f) : make_float2(-INFINITY, -INFINITY);
                } else if (p.mp) {
                    const int sh = 8 * j + 2 * tq;
                    xa.x = ((mwa >> sh) & 1u)       ? 0.0f : -INFINITY;
                    xa.y = ((mwa >> (sh + 1)) & 1u) ? 0.0f : -INFINITY;
                    xb.x = ((mwb >> sh) & 1u)       ? 0.0f : -INFINITY;
                    xb.y = ((mwb >> (sh + 1)) & 1u) ? 0.0f : -INFINITY;
                } else {
                    const int c = k0 + 8 * j + 2 * tq;
                    if (p.m_al4) {
                        xa = va_ ? __half22float2(*reinterpret_cast<const half2 *>(mra + c))
                                 : make_float2(-INFINITY, -INFINITY);
                        xb = vb_ ? __half22float2(*reinterpret_cast<const half2 *>(mrb + c))
                                 : make_float2(-INFINITY, -INFINITY);
                    } else {
                        xa = va_ ? make_float2(__half2float(mra[c]), __half2float(mra[c + 1]))
                                 : make_float2(-INFINITY, -INFINITY);
                        xb = vb_ ? make_float2(__half2float(mrb[c]), __half2float(mrb[c + 1]))
                                 : make_float2(-INFINITY, -INFINITY);
                    }
                }
                s[j][0] = (s[j][0] + xa.x) * DGQ_LOG2E;
                s[j][1] = (s[j][1] + xa.y) * DGQ_LOG2E;
                s[j][2] = (s[j][2] + xb.x) * DGQ_LOG2E;
                s[j][3] = (s[j][3] + xb.y) * DGQ_LOG2E;
                mxa = fmaxf(mxa, s[j][0]);
                mxa = fmaxf(mxa, s[j][1]);
                mxb = fmaxf(mxb, s[j][2]);
                mxb = fmaxf(mxb, s[j][3]);
            }
            mxa = fmaxf(mxa, __shfl_xor_sync(0xFFFFFFFF, mxa, 1));
            mxa = fmaxf(mxa, __shfl_xor_sync(0xFFFFFFFF, mxa, 2));
            mxb = fmaxf(mxb, __shfl_xor_sync(0xFFFFFFFF, mxb, 1));
            mxb = fmaxf(mxb, __shfl_xor_sync(0xFFFFFFFF, mxb, 2));
            const float mna = fmaxf(ma, mxa);
            const float mnb = fmaxf(mb, mxb);
            const float ca  = mna == -INFINITY ? 1.0f : exp2f(ma - mna);
            const float cb  = mnb == -INFINITY ? 1.0f : exp2f(mb - mnb);
            const float ua  = mna == -INFINITY ? 0.0f : mna;
            const float ub  = mnb == -INFINITY ? 0.0f : mnb;
            ma = mna;
            mb = mnb;
            la *= ca;
            lb *= cb;
#pragma unroll
            for (int j = 0; j < DGQ_D / 8; ++j) {
                o[j][0] *= ca; o[j][1] *= ca;
                o[j][2] *= cb; o[j][3] *= cb;
            }
#pragma unroll
            for (int kk = 0; kk < DGQ_BN / 16; ++kk) {
                const float p00 = exp2f(s[2 * kk][0] - ua),     p01 = exp2f(s[2 * kk][1] - ua);
                const float p02 = exp2f(s[2 * kk][2] - ub),     p03 = exp2f(s[2 * kk][3] - ub);
                const float p10 = exp2f(s[2 * kk + 1][0] - ua), p11 = exp2f(s[2 * kk + 1][1] - ua);
                const float p12 = exp2f(s[2 * kk + 1][2] - ub), p13 = exp2f(s[2 * kk + 1][3] - ub);
                la += p00 + p01 + p10 + p11;
                lb += p02 + p03 + p12 + p13;
                pa[kk][0] = dgq_h2u(p00, p01);
                pa[kk][1] = dgq_h2u(p02, p03);
                pa[kk][2] = dgq_h2u(p10, p11);
                pa[kk][3] = dgq_h2u(p12, p13);
            }
        }

        dgq_bar_sync<DGQ_BAR_V_READY, DGQ_NTHREADS>();

        if (any) {
#pragma unroll
            for (int kk = 0; kk < DGQ_BN / 16; ++kk) {
                const half * vr = V_plane + (16 * kk + (lane & 7) + ((lane >> 3) & 1) * 8) * DGQ_LD + (lane >> 4) * 8;
#pragma unroll
                for (int j = 0; j < DGQ_D / 8; j += 2) {
                    uint32_t b0, b1, b2, b3;
                    dgq_ldsm4_t(b0, b1, b2, b3, vr + 8 * j);
                    dgq_mma(o[j],     pa[kk], b0, b1);
                    dgq_mma(o[j + 1], pa[kk], b2, b3);
                }
            }
        }

        if (it + 1 < it1) {
            dgq_bar_arrive<DGQ_BAR_V_FREE, DGQ_NTHREADS>();
        }
    }

    la += __shfl_xor_sync(0xFFFFFFFF, la, 1);
    la += __shfl_xor_sync(0xFFFFFFFF, la, 2);
    lb += __shfl_xor_sync(0xFFFFFFFF, lb, 1);
    lb += __shfl_xor_sync(0xFFFFFFFF, lb, 2);

#pragma unroll
    for (int i = 0; i < 2; ++i) {
        if (!(i == 0 ? va_ : vb_)) {
            continue;
        }
        const int t = i == 0 ? ia : ib;
        if (p.split > 1) {
            const int64_t row = ((int64_t) z * p.T + t) * p.H_sub + h;
            float * po = p.part_o + row * DGQ_D;
#pragma unroll
            for (int j = 0; j < DGQ_D / 8; ++j) {
                *reinterpret_cast<float2 *>(po + 8 * j + 2 * tq) = make_float2(o[j][2 * i], o[j][2 * i + 1]);
            }
            if (tq == 0) {
                p.part_ml[row] = make_float2(i == 0 ? ma : mb, i == 0 ? la : lb);
            }
            continue;
        }
        float f, lse;
        dgq_row_final(p, h, i == 0 ? ma : mb, i == 0 ? la : lb, f, lse);
        const int64_t dst_row = (int64_t) t * p.H_total + p.h_off + h;
        float * out = p.O + dst_row * DGQ_D;
#pragma unroll
        for (int j = 0; j < DGQ_D / 8; ++j) {
            const int d = 8 * j + 2 * tq;
            *reinterpret_cast<float2 *>(out + d) = make_float2(o[j][2 * i] * f, o[j][2 * i + 1] * f);
        }
        if (p.lse && tq == 0) {
            p.lse[dst_row] = lse;
        }
    }
#else
    GGML_UNUSED(p);
    NO_DEVICE_CODE;
#endif
}

// Merge key splits: one warp per (row, head), 4 dims per lane, matching inkgqa_combine.
static __global__ void inkgqa_direct_combine(const dgq_params p) {
    const int64_t row = (int64_t) blockIdx.x * blockDim.y + threadIdx.y; // t * H_sub + h
    if (row >= (int64_t) p.T * p.H_sub) {
        return;
    }
    const int lane = threadIdx.x;
    const int t = (int) (row / p.H_sub);
    const int h = (int) (row % p.H_sub);
    const int64_t plane = (int64_t) p.T * p.H_sub;
    float M = -INFINITY;
    for (int z = 0; z < p.split; ++z) {
        M = fmaxf(M, p.part_ml[z * plane + row].x);
    }
    float L = 0.0f;
    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (M != -INFINITY) {
        for (int z = 0; z < p.split; ++z) {
            const float2 ml = p.part_ml[z * plane + row];
            if (ml.x == -INFINITY) {
                continue;
            }
            const float w = exp2f(ml.x - M);
            L += w * ml.y;
            const float4 v = reinterpret_cast<const float4 *>(p.part_o + (z * plane + row) * DGQ_D)[lane];
            acc.x += w * v.x; acc.y += w * v.y; acc.z += w * v.z; acc.w += w * v.w;
        }
    }
    float f, lse;
    dgq_row_final(p, h, M, L, f, lse);
    const int64_t dst_row = (int64_t) t * p.H_total + p.h_off + h;
    reinterpret_cast<float4 *>(p.O + dst_row * DGQ_D)[lane] = make_float4(acc.x * f, acc.y * f, acc.z * f, acc.w * f);
    if (p.lse && lane == 0) {
        p.lse[dst_row] = lse;
    }
}

static int dgq_env_int(const char * name) {
    const char * e = getenv(name);
    return e && *e ? atoi(e) : 0;
}

} // namespace

bool ggml_cuda_inkgqa_direct_supported(const int device, const int g, const int T, const int n_kv,
        const bool mask_packed, const bool has_lse, const bool has_sinks) {
    GGML_UNUSED_VARS(mask_packed, has_lse, has_sinks);
    if (device < 0 || device >= GGML_CUDA_MAX_DEVICES) {
        return false;
    }
    const auto & dev = ggml_cuda_info().devices[device];
    if (!GGML_CUDA_CC_IS_NVIDIA(dev.cc) || !ampere_mma_available(dev.cc) || !cp_async_available(dev.cc)) {
        return false;
    }
    if (g != DGQ_G || T < 64 || (T + DGQ_BM - 1) / DGQ_BM > 65535 || n_kv <= 0 || n_kv % 256 != 0 || n_kv > INT32_MAX / 2) {
        return false;
    }
    if (ggml_cuda_fattn_sj_live_records != nullptr || ggml_cuda_fattn_sj_live_force) {
        return false;
    }
    if (dev.smpbo < DGQ_SMEM_BYTES) {
        return false;
    }
    return true;
}

void ggml_cuda_inkgqa_direct_run(ggml_backend_cuda_context & ctx, const ink_gqa_direct_job & job) {
    GGML_ASSERT(ggml_cuda_inkgqa_direct_supported(ctx.device, job.g, job.T, job.n_kv,
            job.mask && ggml_flash_attn_ext_mask_packed(job.mask), job.lse != nullptr, job.sinks != nullptr));
    GGML_ASSERT(job.n_packed >= 1 && job.n_packed <= 32767 && job.mask != nullptr);
    GGML_ASSERT(((uintptr_t) job.body & 15) == 0);

    cudaStream_t stream = ctx.stream();
    const int nsm = ggml_cuda_info().devices[ctx.device].nsm;
    static const int rw_env    = dgq_env_int("GGML_CUDA_INKGQA_RW");
    static const int split_env = dgq_env_int("GGML_CUDA_INKGQA_SPLIT");

    // Match inkgqa.cu's tile-list row block height (BM=64 default, BM=32 if RW=2) for exact split boundaries.
    const int RW_ref   = rw_env == 2 || rw_env == 4 ? rw_env : 4;
    const int BM_ref   = 16 * RW_ref;
    const int n_rb_ref = (job.T + BM_ref - 1) / BM_ref;
    const int n_rb32   = (job.T + DGQ_BM - 1) / DGQ_BM;
    const int NT       = (job.n_kv + DGQ_BN - 1) / DGQ_BN;

    dgq_params p;
    memset(&p, 0, sizeof(p));
    p.K = job.K; p.V = job.V; p.body = job.body; p.desc = job.desc;
    p.k_row_stride = job.k_row_stride; p.k_head_stride = job.k_head_stride;
    p.v_row_stride = job.v_row_stride; p.v_head_stride = job.v_head_stride;
    if (ggml_flash_attn_ext_mask_packed(job.mask)) {
        GGML_ASSERT(job.mask->nb[0] == sizeof(uint32_t) && job.mask->nb[1] % sizeof(uint32_t) == 0);
        p.mp   = (const uint32_t *) job.mask->data;
        p.mp_t = job.mask->nb[1] / sizeof(uint32_t);
    } else {
        GGML_ASSERT(job.mask->type == GGML_TYPE_F16 && job.mask->nb[0] == sizeof(half) && job.mask->nb[1] % sizeof(half) == 0);
        p.M     = (const half *) job.mask->data;
        p.m_t   = job.mask->nb[1] / sizeof(half);
        p.m_al4 = (reinterpret_cast<uintptr_t>(job.mask->data) % 4) == 0 && job.mask->nb[1] % 4 == 0;
    }
    p.O        = job.O;
    p.lse      = job.lse;
    p.H_total  = 2 * DGQ_G * job.n_packed;
    p.NT       = NT;
    p.T        = job.T;
    p.n_kv     = job.n_kv;
    p.rb_shift = RW_ref == 4 ? 1 : 0;
    p.scale    = job.scale;

    ggml_cuda_pool_alloc<uint32_t> tiles(ctx.pool(), (size_t) n_rb_ref * NT + n_rb_ref);
    ggml_cuda_pool_alloc<uint8_t>  flags(ctx.pool(), (size_t) n_rb_ref * NT);
    p.tiles   = tiles.get();
    p.n_tiles = reinterpret_cast<const int32_t *>(tiles.get() + (size_t) n_rb_ref * NT);

    if (RW_ref == 4) {
        inkgqa_direct_tile_flags<64><<<dim3(NT, n_rb_ref), 256, 0, stream>>>(
            p.M, p.m_t, p.mp, p.mp_t, p.T, p.n_kv, NT, flags.get());
    } else {
        inkgqa_direct_tile_flags<32><<<dim3(NT, n_rb_ref), 256, 0, stream>>>(
            p.M, p.m_t, p.mp, p.mp_t, p.T, p.n_kv, NT, flags.get());
    }
    CUDA_CHECK(cudaGetLastError());
    inkgqa_direct_tile_lists<<<n_rb_ref, WARP_SIZE, 0, stream>>>(
        flags.get(), NT, tiles.get(), reinterpret_cast<int32_t *>(tiles.get() + (size_t) n_rb_ref * NT));
    CUDA_CHECK(cudaGetLastError());

    // job is one reference group (Gc = job.n_packed packed heads, Hkv = 2 * Gc 128-wide KV heads) from inksjd128.cu;
    // compute split with the exact inkgqa.cu gq_run formula so partial sums and combine order are bit-identical.
    const int Hkv = 2 * job.n_packed;
    int split = split_env > 0 ? split_env
                              : (int) ((3 * nsm + (int64_t) Hkv * n_rb_ref - 1) / ((int64_t) Hkv * n_rb_ref));
    split = std::max(1, std::min({split, 16, std::max(1, NT / 8)}));
    p.split = split;

    // Size part_cap so the full reference group's partials fit (no tighter than inkgqa.cu's gq_run).
    int G_sub = job.n_packed;
    if (split > 1) {
        const size_t per_packed = (size_t) split * job.T * (2 * DGQ_G) * DGQ_D * sizeof(float);
        const size_t ref_part_bytes = (size_t) job.n_packed * per_packed;
        const size_t part_cap = std::max<size_t>(size_t(24) << 20, ref_part_bytes);
        G_sub = (int) std::max<size_t>(1, std::min<size_t>(job.n_packed, part_cap / per_packed));
    }

    ggml_cuda_pool_alloc<float>  part_o(ctx.pool());
    ggml_cuda_pool_alloc<float2> part_ml(ctx.pool());
    if (split > 1) {
        const int H_sub_max = 2 * DGQ_G * G_sub;
        p.part_o  = part_o.alloc((size_t) split * job.T * H_sub_max * DGQ_D);
        p.part_ml = part_ml.alloc((size_t) split * job.T * H_sub_max);
    }

#if !defined(GGML_USE_HIP)
    static bool smem_set[GGML_CUDA_MAX_DEVICES] = {false};
    if (!smem_set[ctx.device]) {
        CUDA_CHECK(cudaFuncSetAttribute(inkgqa_direct_fa, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) DGQ_SMEM_BYTES));
        smem_set[ctx.device] = true;
    }
#endif

    static std::atomic<uint64_t> direct_launches{0};
    for (int ph = 0; ph < job.n_packed; ph += G_sub) {
        const int Gc = std::min(G_sub, job.n_packed - ph);
        const int h_off = 2 * DGQ_G * ph;
        p.head0 = job.head0 + ph;
        p.h_off = h_off;
        p.H_sub = 2 * DGQ_G * Gc;
        p.Q     = job.Q + (size_t) h_off * job.T * DGQ_D;
        p.sinks = job.sinks ? job.sinks + h_off : nullptr;

        inkgqa_direct_fa<<<dim3((unsigned) n_rb32, (unsigned) Gc, (unsigned) split), DGQ_NTHREADS, DGQ_SMEM_BYTES, stream>>>(p);
        CUDA_CHECK(cudaGetLastError());

        if (split > 1) {
            const int64_t rows = (int64_t) job.T * p.H_sub;
            inkgqa_direct_combine<<<(unsigned) ((rows + 7) / 8), dim3(WARP_SIZE, 8), 0, stream>>>(p);
            CUDA_CHECK(cudaGetLastError());
        }

        const uint64_t launches = direct_launches.fetch_add(1, std::memory_order_relaxed) + 1;
        if ((launches & (launches - 1)) == 0) {
            GGML_LOG_WARN("[INKGQA] direct 4/4 tile loader ENGAGED (launches %llu, T %d, n_kv %d, packed heads %d, split %d, BM %d)\n",
                (unsigned long long) launches, job.T, job.n_kv, Gc, split, DGQ_BM);
        }
    }
}
