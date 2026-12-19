// =================================================================================================
// LLAMA_NANO_MMID2: High-Bandwidth Ampere (sm_80+) Routed-Expert MUL_MAT_ID Decode Kernels
//   Target types: GGML_TYPE_MXFP4, GGML_TYPE_AIF25_V3 (SPAN=256), GGML_TYPE_AIF25_V3_128 (SPAN=128)
//   Target widths: N = 1 (plain decode) and N = 2..8 (speculative / multi-token draft batches)
//   Default OFF (LLAMA_NANO_MMID2=1 enables); flag-off behavior is 100% byte-identical to stock.
//   CUDA-graph capture safe: zero host sync, zero global scratch allocations, zero mallocs.
// =================================================================================================

#include "nano-mmid2.cuh"
#include "nano-mmid2-common.h"
#include "ggml-backend-impl.h"

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace {

static std::atomic<uint64_t> g_nano_mmid2_fires[NANO_MMID2_NUM_FIRES] = {
    {0}, {0}, {0}, {0}, {0}, {0}, {0}, {0}
};
static std::atomic<int>      g_nano_mmid2_force{0}; // 0 = env, 1 = force on, -1 = force off
static std::atomic<uint32_t> g_nano_mmid2_logged_mask{0};

static bool nano_mmid2_env_master() {
    static const bool on = nano_mmid2_parse_bool_env(std::getenv("LLAMA_NANO_MMID2"), false);
    return on;
}

static bool nano_mmid2_env_mxfp4() {
    static const bool on = nano_mmid2_parse_bool_env(std::getenv("LLAMA_NANO_MMID2_MXFP4"), true);
    return on;
}

static bool nano_mmid2_env_aif25() {
    static const bool on = nano_mmid2_parse_bool_env(std::getenv("LLAMA_NANO_MMID2_AIF25"), true);
    return on;
}

static bool nano_mmid2_aif25_global_on() {
    static const bool on = nano_mmid2_parse_bool_env(std::getenv("GGML_CUDA_AIF25_V3"), true);
    return on;
}

// Fail-closed compile-time arch guard: verify the binary actually embeds sm_80+ code.
static bool nano_mmid2_compiled_ampere_ok() {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    return false;
#elif defined(__CUDA_ARCH_LIST__)
    static constexpr int arches[] = { __CUDA_ARCH_LIST__ };
    for (int a : arches) {
        if (a >= 800) {
            return true;
        }
    }
    return false;
#else
    return false;
#endif
}

static nano_mmid2_desc nano_mmid2_make_desc(const ggml_tensor * dst) {
    nano_mmid2_desc d = {};
    if (dst == nullptr || dst->op != GGML_OP_MUL_MAT_ID) {
        return d;
    }
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    const ggml_tensor * ids  = dst->src[2];
    if (src0 == nullptr || src1 == nullptr || ids == nullptr) {
        return d;
    }
    d.wtype     = src0->type;
    d.xtype     = src1->type;
    d.ytype     = dst->type;
    d.itype     = ids->type;
    d.K         = src0->ne[0];
    d.M         = src0->ne[1];
    d.n_exp     = src0->ne[2];
    d.ne03      = src0->ne[3];
    d.ne10      = src1->ne[0];
    d.ne11      = src1->ne[1];
    d.ne12      = src1->ne[2];
    d.ne13      = src1->ne[3];
    d.n_ids     = ids->ne[0];
    d.n_tok     = ids->ne[1];
    d.ne0       = dst->ne[0];
    d.ne1       = dst->ne[1];
    d.ne2       = dst->ne[2];
    d.ne3       = dst->ne[3];
    d.w_nb0     = src0->nb[0];
    d.w_nb1     = src0->nb[1];
    d.w_nb2     = src0->nb[2];
    d.x_nb0     = src1->nb[0];
    d.x_nb1     = src1->nb[1];
    d.x_nb2     = src1->nb[2];
    d.y_nb0     = dst->nb[0];
    d.y_nb1     = dst->nb[1];
    d.y_nb2     = dst->nb[2];
    d.i_nb0     = ids->nb[0];
    d.i_nb1     = ids->nb[1];
    d.w_addr    = reinterpret_cast<uintptr_t>(src0->data);
    d.w_is_host = (src0->buffer != nullptr && ggml_backend_buffer_is_host(src0->buffer));
    d.has_src3  = (dst->src[3] != nullptr);
    return d;
}

static nano_mmid2_policy nano_mmid2_current_policy() {
    const int force = g_nano_mmid2_force.load(std::memory_order_relaxed);
    if (force > 0) {
        return { true, true, nano_mmid2_aif25_global_on() };
    }
    return {
        nano_mmid2_env_mxfp4(),
        nano_mmid2_env_aif25(),
        nano_mmid2_aif25_global_on(),
    };
}

static void nano_mmid2_log_once(int device, const ggml_tensor * src0, int n_ids, int n_tok) {
    if (device < 0 || device >= 32) {
        return;
    }
    const uint32_t bit = 1u << (unsigned) device;
    if ((g_nano_mmid2_logged_mask.fetch_or(bit, std::memory_order_relaxed) & bit) == 0u) {
        fprintf(stderr,
                "[NANO-MMID2] ENGAGED device %d: first routed MUL_MAT_ID type=%s M=%lld K=%lld n_exp=%lld n_ids=%d n_tok=%d\n",
                device, ggml_type_name(src0->type),
                (long long) src0->ne[1], (long long) src0->ne[0], (long long) src0->ne[2],
                n_ids, n_tok);
    }
}

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

// Capture-safe per-instantiation shared memory carveout initializer.
// Skips cudaFuncSetAttribute while the stream is capturing so graph capture is never disturbed.
[[maybe_unused]]
static void nano_mmid2_set_carveout_once(
        std::atomic<uint32_t> & dev_mask, int device, const void * fn, int carveout, cudaStream_t stream) {
    if (device < 0 || device >= 32) {
        return;
    }
    const uint32_t bit = 1u << (unsigned) device;
    if ((dev_mask.load(std::memory_order_acquire) & bit) != 0u) {
        return;
    }
#if CUDART_VERSION >= 10000
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cap) != cudaSuccess) {
        (void) cudaGetLastError();
        return;
    }
    if (cap != cudaStreamCaptureStatusNone) {
        return;
    }
#else
    (void) stream;
#endif
    cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, carveout);
    (void) cudaGetLastError();
    dev_mask.fetch_or(bit, std::memory_order_release);
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800

static __device__ __forceinline__ uint64_t nano_l2_evict_first() {
    uint64_t p;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
    return p;
}

static __device__ __forceinline__ void nano_cp_async_cg16_ef(uint32_t sm_addr, const void * src_gmem, uint64_t policy) {
    asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;"
        :: "r"(sm_addr), "l"(src_gmem), "l"(policy) : "memory");
}

static __device__ __forceinline__ void nano_cp_async_commit() {
    asm volatile("cp.async.commit_group;" ::: "memory");
}

template <int N>
static __device__ __forceinline__ void nano_cp_async_wait() {
    asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory");
}

[[maybe_unused]]
static __device__ __forceinline__ void nano_warpsync_all() {
    asm volatile("bar.warp.sync 0xffffffff;" ::: "memory");
}

// 6-PRMT register-constant MXFP4 E2M1 decoder matching swizzled Q8_1 activations:
//   .x = [lut(lo0), lut(hi0), lut(lo1), lut(hi1)]
//   .y = [lut(lo2), lut(hi2), lut(lo3), lut(hi3)]
static __device__ __forceinline__ int2 nano_mxfp4_decode_interleaved(uint32_t q4) {
    const uint32_t sel = 0x32103210u | ((q4 & 0x88888888u) >> 1);
    const uint32_t l0  = __byte_perm(NANO_MXFP4_LUT_W0, NANO_MXFP4_LUT_W1, q4);
    const uint32_t h0  = __byte_perm(NANO_MXFP4_LUT_W2, NANO_MXFP4_LUT_W3, q4);
    const uint32_t l1  = __byte_perm(NANO_MXFP4_LUT_W0, NANO_MXFP4_LUT_W1, q4 >> 16);
    const uint32_t h1  = __byte_perm(NANO_MXFP4_LUT_W2, NANO_MXFP4_LUT_W3, q4 >> 16);
    return make_int2((int) __byte_perm(l0, h0, sel), (int) __byte_perm(l1, h1, sel >> 16));
}

// Branchless 4-byte-aligned SMEM extraction for half of a 17-byte block_mxfp4.
// Caller guarantees sb_u32 is 4-byte aligned and has at least 4 bytes of padding past the strip end.
static __device__ __forceinline__ void nano_mxfp4_extract_half(
        const uint32_t * __restrict__ sb_u32, int local_blk, int half_idx,
        uint8_t & e_out, uint32_t & q4_0_out, uint32_t & q4_1_out) {
    const int off_b = local_blk * NANO_MXFP4_BLK_BYTES;
    const int w_e   = off_b >> 2;
    const int r_e   = off_b & 3;
    e_out = (uint8_t) ((sb_u32[w_e] >> (r_e * 8)) & 0xFFu);

    const int off_q = off_b + 1 + 8 * half_idx;
    const int w_q   = off_q >> 2;
    const uint32_t sh_q = (uint32_t) ((off_q & 3) * 8);
    const uint32_t u0 = sb_u32[w_q + 0];
    const uint32_t u1 = sb_u32[w_q + 1];
    const uint32_t u2 = sb_u32[w_q + 2];
    q4_0_out = __funnelshift_r(u0, u1, sh_q);
    q4_1_out = __funnelshift_r(u1, u2, sh_q);
}

// Inline single-warp Q8_1 quantization into swizzled SMEM layout (bit-exact to quantize_q8_1_elem<false>).
static __device__ __forceinline__ void nano_quantize_q8_1_swizzled_warp(
        const float * __restrict__ x_blk, int8_t * __restrict__ s_qs, half * __restrict__ s_d, int lane) {
    const float xi = __ldg(x_blk + lane);
    float amax = fabsf(xi);
    amax = warp_reduce_max<32>(amax);
    const float  d = amax / 127.0f;
    const int8_t q = (amax == 0.0f) ? (int8_t) 0 : (int8_t) roundf(xi / d);
    s_qs[2 * (lane & 15) + (lane >> 4)] = q;
    if (lane == 0) {
        *s_d = __float2half_rn(d);
    }
}

static __device__ __forceinline__ int32_t nano_read_exp(
        const int32_t * __restrict__ ids, int route_idx, int n_ids, int ids_stride, bool ids_contig) {
    if (ids_contig) {
        return __ldg(ids + route_idx);
    }
    const int s = route_idx % n_ids;
    const int t = route_idx / n_ids;
    return __ldg(ids + (int64_t) t * ids_stride + s);
}

// Warp-ballot leader check over [0, r0) for n_routes <= 128.
// Returns true iff no earlier route < r0 shares expert `eid`.
static __device__ __forceinline__ bool nano_is_route_leader(
        const int32_t * __restrict__ ids, int r0, int32_t eid,
        int n_ids, int ids_stride, bool ids_contig, int lane) {
    for (int base = 0; base < r0; base += 32) {
        const int j = base + lane;
        const bool dup = (j < r0) && (nano_read_exp(ids, j, n_ids, ids_stride, ids_contig) == eid);
        if (__any_sync(0xffffffffu, dup)) {
            return false;
        }
    }
    return true;
}

// Warp-0 parallel ballot collection of all routes in [r0, n_routes) matching `eid` (n_routes <= 128).
static __device__ __forceinline__ int nano_collect_matching_routes(
        const int32_t * __restrict__ ids, int r0, int n_routes, int32_t eid,
        int n_ids, int ids_stride, bool ids_contig, int lane, int * __restrict__ s_routes) {
    int acc = 0;
    for (int base = r0; base < n_routes; base += 32) {
        const int j = base + lane;
        const bool hit = (j < n_routes) && (nano_read_exp(ids, j, n_ids, ids_stride, ids_contig) == eid);
        const uint32_t mask = __ballot_sync(0xffffffffu, hit);
        if (hit) {
            const int pos = acc + __popc(mask & ((1u << lane) - 1u));
            s_routes[pos] = j;
        }
        acc += __popc(mask);
    }
    return acc;
}

#endif // __CUDA_ARCH__ >= 800

// =================================================================================================
// LEVER 1: MXFP4 Small-K Routed-Expert Kernel (K % 256 == 0, nb < 64, even M)
//   - Specializes NB_CONST == 24 (K=768 UP): 100%-active paired-row warp compute, 32 rows/CTA
//     (4 double-buffered 8-row cp.async.cg.16 strips = 3,264 B/strip)
//   - General NB_CONST == 0 (nb in {8,16,32,40,48,56}): 16 rows/CTA (4 x 4-row strips)
//   - Single launch (inline swizzled Q8_1 quantization), 6-PRMT register-constant E2M1 LUT
//   - 0-ULP bit-exact to mul_mat_vec_q (N=1) and mul_mat_vec_q_moe (N=2..7), and serves N=8 directly
// =================================================================================================
template <int NB_CONST, bool MULTI_TOK>
__global__ void __launch_bounds__(128, MULTI_TOK ? 6 : 8)
k_nano_mxfp4_small(
        const uint8_t * __restrict__ W,
        const float   * __restrict__ X,
        const int32_t * __restrict__ ids,
        float         * __restrict__ Y,
        int M, int nb_arg, int n_exp, int n_ids, int n_tok, int ne11,
        int64_t w_nb2, int64_t x_s1, int64_t x_s2,
        int64_t y_s1, int64_t y_s2, int ids_stride) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int NWARPS     = 4;
    constexpr int FC         = MULTI_TOK ? 4 : 1;
    constexpr int ROWS_BATCH = (NB_CONST == 24) ? 8 : 4;
    constexpr int NBATCHES   = 4;
    constexpr int ROWS_CTA   = ROWS_BATCH * NBATCHES; // 32 for K=768, 16 for general small-K
    constexpr int MAX_NB     = (NB_CONST > 0) ? NB_CONST : 56;
    constexpr int STRIP_MAXB = (NB_CONST == 24) ? (8 * 24 * NANO_MXFP4_BLK_BYTES) : (4 * 56 * NANO_MXFP4_BLK_BYTES);
    constexpr int STRIP_PAD  = STRIP_MAXB + 16; // +16B guard so branchless funnelshift u2 stays in SMEM

    const int nb         = (NB_CONST > 0) ? NB_CONST : nb_arg;
    const int row0       = (int) blockIdx.x * ROWS_CTA;
    const int r0         = (int) blockIdx.y;
    const int n_routes   = n_ids * n_tok;
    if (row0 >= M || r0 >= n_routes) {
        return;
    }

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const bool ids_contig = (ids_stride == n_ids);

    const int32_t eid = nano_read_exp(ids, r0, n_ids, ids_stride, ids_contig);

    // Invalid/skipped route check MUST happen before deduplication so every skipped slot zeroes its own dst rows.
    if (eid < 0 || eid >= n_exp) {
        const int s0 = r0 % n_ids;
        const int t0 = r0 / n_ids;
        float * y_dst = Y + (int64_t) s0 * y_s1 + (int64_t) t0 * y_s2 + row0;
        for (int r = tid; r < ROWS_CTA && (row0 + r) < M; r += NWARPS * 32) {
            y_dst[r] = 0.0f;
        }
        return;
    }

    if (!nano_is_route_leader(ids, r0, eid, n_ids, ids_stride, ids_contig, lane)) {
        return;
    }

    __shared__ __align__(16) uint8_t       s_w[2][STRIP_PAD];
    __shared__ __align__(16) int8_t        s_xq[FC][MAX_NB][32];
    __shared__               half          s_xd[FC][MAX_NB];
    __shared__               int           s_routes[NANO_MMID2_MAX_ROUTES];
    __shared__               const float * s_xptrs[FC];
    __shared__               int64_t       s_yoff[FC];
    __shared__               int           s_total_m;

    if (warp == 0) {
        const int cnt = nano_collect_matching_routes(ids, r0, n_routes, eid, n_ids, ids_stride, ids_contig, lane, s_routes);
        if (lane == 0) {
            s_total_m = cnt;
        }
    }
    __syncthreads();

    const int total_m   = s_total_m;
    const int K         = nb * NANO_MXFP4_QK;
    const int row_bytes = nb * NANO_MXFP4_BLK_BYTES;
    const uint8_t * exp_base = W + (int64_t) eid * w_nb2 + (int64_t) row0 * row_bytes;
    const uint64_t l2_pol    = nano_l2_evict_first();

    const int rows_cta_eff = min(ROWS_CTA, M - row0);
    const int n_batches    = (rows_cta_eff + ROWS_BATCH - 1) / ROWS_BATCH;

    const uint32_t sm_w0 = static_cast<uint32_t>(__cvta_generic_to_shared(&s_w[0][0]));
    const uint32_t sm_w1 = static_cast<uint32_t>(__cvta_generic_to_shared(&s_w[1][0]));

    auto issue_batch = [&](int b_idx, uint32_t sm_base) {
        const int r_off  = b_idx * ROWS_BATCH;
        const int r_cnt  = min(ROWS_BATCH, rows_cta_eff - r_off);
        const int nbytes = r_cnt * row_bytes; // always a multiple of 16 (even r_cnt, row_bytes % 8 == 0)
        const uint8_t * gsrc = exp_base + (int64_t) r_off * row_bytes;
        for (int off = tid * 16; off < nbytes; off += (NWARPS * 32) * 16) {
            nano_cp_async_cg16_ef(sm_base + (uint32_t) off, gsrc + off, l2_pol);
        }
        nano_cp_async_commit();
    };

    for (int done = 0; done < total_m; done += FC) {
        const int nc = min(FC, total_m - done);

        // Publish active route pointers in SMEM (uniform across CTA -> 0 stack, saves 16 regs/thread)
        if (tid < nc) {
            const int rt     = s_routes[done + tid];
            const int rs     = rt % n_ids;
            const int rt_tok = rt / n_ids;
            s_yoff[tid]  = (int64_t) rs * y_s1 + (int64_t) rt_tok * y_s2;
            s_xptrs[tid] = X + (int64_t) (rs % ne11) * x_s1 + (int64_t) rt_tok * x_s2;
        }
        __syncthreads();

        // Inline swizzled Q8_1 quantization of nc * nb blocks across all 4 warps
        const int total_qblks = nc * nb;
        for (int qb = warp; qb < total_qblks; qb += NWARPS) {
            const int j   = qb / nb;
            const int blk = qb - j * nb;
            nano_quantize_q8_1_swizzled_warp(s_xptrs[j] + (int64_t) blk * 32, s_xq[j][blk], &s_xd[j][blk], lane);
        }

        // Overlap batch 0 weight fetch with quantization sync
        issue_batch(0, sm_w0);

        for (int b = 0; b < n_batches; ++b) {
            const int slot = b & 1;
            const uint32_t nxt_sm = (slot == 0) ? sm_w1 : sm_w0;
            if (b + 1 < n_batches) {
                issue_batch(b + 1, nxt_sm);
                nano_cp_async_wait<1>();
            } else {
                nano_cp_async_wait<0>();
            }
            __syncthreads();

            const int r_off = b * ROWS_BATCH;
            const int r_cnt = min(ROWS_BATCH, rows_cta_eff - r_off);
            const uint8_t * sb = &s_w[slot][0];

            if constexpr (NB_CONST == 24) {
                // 4 warps x 2 rows/warp = 8 rows per batch; 100% active lanes across all 24 blocks!
                const int lrA = warp * 2;
                if (lrA < r_cnt) {
                    const uint32_t * wA = reinterpret_cast<const uint32_t *>(sb + lrA * (24 * NANO_MXFP4_BLK_BYTES));
                    const uint32_t * wB = reinterpret_cast<const uint32_t *>(sb + (lrA + 1) * (24 * NANO_MXFP4_BLK_BYTES));
                    const int b_lo     = lane >> 1; // 0..15
                    const int half_idx = lane & 1;  // 0 or 1

                    float tA0[FC];
                    float tB0[FC];
                    float tTail[FC];

                    // Stage 0: row A blocks 0..15 (32 active lanes)
                    {
                        uint8_t e; uint32_t q0, q1;
                        nano_mxfp4_extract_half(wA, b_lo, half_idx, e, q0, q1);
                        const int2 v0 = nano_mxfp4_decode_interleaved(q0);
                        const int2 v1 = nano_mxfp4_decode_interleaved(q1);
                        const float de = ggml_cuda_e8m0_to_fp32(e) * 0.5f;
#pragma unroll
                        for (int j = 0; j < FC; ++j) {
                            if (j < nc) {
                                const int4 x4 = *reinterpret_cast<const int4 *>(s_xq[j][b_lo] + half_idx * 16);
                                int sumi = ggml_cuda_dp4a(v0.x, x4.x, 0);
                                sumi     = ggml_cuda_dp4a(v0.y, x4.y, sumi);
                                sumi     = ggml_cuda_dp4a(v1.x, x4.z, sumi);
                                sumi     = ggml_cuda_dp4a(v1.y, x4.w, sumi);
                                const float d = de * __half2float(s_xd[j][b_lo]);
                                tA0[j] = d * sumi;
                            }
                        }
                    }

                    // Stage 1: row B blocks 0..15 (32 active lanes)
                    {
                        uint8_t e; uint32_t q0, q1;
                        nano_mxfp4_extract_half(wB, b_lo, half_idx, e, q0, q1);
                        const int2 v0 = nano_mxfp4_decode_interleaved(q0);
                        const int2 v1 = nano_mxfp4_decode_interleaved(q1);
                        const float de = ggml_cuda_e8m0_to_fp32(e) * 0.5f;
#pragma unroll
                        for (int j = 0; j < FC; ++j) {
                            if (j < nc) {
                                const int4 x4 = *reinterpret_cast<const int4 *>(s_xq[j][b_lo] + half_idx * 16);
                                int sumi = ggml_cuda_dp4a(v0.x, x4.x, 0);
                                sumi     = ggml_cuda_dp4a(v0.y, x4.y, sumi);
                                sumi     = ggml_cuda_dp4a(v1.x, x4.z, sumi);
                                sumi     = ggml_cuda_dp4a(v1.y, x4.w, sumi);
                                const float d = de * __half2float(s_xd[j][b_lo]);
                                tB0[j] = d * sumi;
                            }
                        }
                    }

                    // Stage 2: lanes 0..15 compute row A blocks 16..23; lanes 16..31 compute row B blocks 16..23
                    {
                        const uint32_t * w_tail = (lane < 16) ? wA : wB;
                        const int b_hi = 16 + ((lane & 15) >> 1);
                        uint8_t e; uint32_t q0, q1;
                        nano_mxfp4_extract_half(w_tail, b_hi, half_idx, e, q0, q1);
                        const int2 v0 = nano_mxfp4_decode_interleaved(q0);
                        const int2 v1 = nano_mxfp4_decode_interleaved(q1);
                        const float de = ggml_cuda_e8m0_to_fp32(e) * 0.5f;
#pragma unroll
                        for (int j = 0; j < FC; ++j) {
                            if (j < nc) {
                                const int4 x4 = *reinterpret_cast<const int4 *>(s_xq[j][b_hi] + half_idx * 16);
                                int sumi = ggml_cuda_dp4a(v0.x, x4.x, 0);
                                sumi     = ggml_cuda_dp4a(v0.y, x4.y, sumi);
                                sumi     = ggml_cuda_dp4a(v1.x, x4.z, sumi);
                                sumi     = ggml_cuda_dp4a(v1.y, x4.w, sumi);
                                const float d = de * __half2float(s_xd[j][b_hi]);
                                tTail[j] = d * sumi;
                            }
                        }
                    }

                    // Align row B tail from lanes 16..31 into lanes 0..15 and reproduce exact mul_mat_vec_q / moe sum tree
                    const int g_rowA = row0 + r_off + lrA;
#pragma unroll
                    for (int j = 0; j < FC; ++j) {
                        if (j < nc) {
                            const float tB1 = __shfl_xor_sync(0xffffffffu, tTail[j], 16);
                            float sA = (lane < 16) ? (tA0[j] + tTail[j]) : tA0[j];
                            float sB = (lane < 16) ? (tB0[j] + tB1)      : tB0[j];
                            sA = warp_reduce_sum<32>(sA);
                            sB = warp_reduce_sum<32>(sB);
                            if (lane == 0) {
                                Y[s_yoff[j] + g_rowA]     = sA;
                                Y[s_yoff[j] + g_rowA + 1] = sB;
                            }
                        }
                    }
                }
            } else {
                // General small-K (nb in {8, 16, 32, 40, 48, 56}): 4 warps x 1 row/warp = 4 rows per batch
                const int lr = warp;
                if (lr < r_cnt) {
                    const uint32_t * wR = reinterpret_cast<const uint32_t *>(sb + lr * row_bytes);
                    const int half_idx = lane & 1;
                    float acc[FC];
#pragma unroll
                    for (int j = 0; j < FC; ++j) {
                        acc[j] = 0.0f;
                    }
                    for (int k0 = 0; k0 < nb; k0 += 16) {
                        const int blk = k0 + (lane >> 1);
                        if (blk < nb) {
                            uint8_t e; uint32_t q0, q1;
                            nano_mxfp4_extract_half(wR, blk, half_idx, e, q0, q1);
                            const int2 v0 = nano_mxfp4_decode_interleaved(q0);
                            const int2 v1 = nano_mxfp4_decode_interleaved(q1);
                            const float de = ggml_cuda_e8m0_to_fp32(e) * 0.5f;
#pragma unroll
                            for (int j = 0; j < FC; ++j) {
                                if (j < nc) {
                                    const int4 x4 = *reinterpret_cast<const int4 *>(s_xq[j][blk] + half_idx * 16);
                                    int sumi = ggml_cuda_dp4a(v0.x, x4.x, 0);
                                    sumi     = ggml_cuda_dp4a(v0.y, x4.y, sumi);
                                    sumi     = ggml_cuda_dp4a(v1.x, x4.z, sumi);
                                    sumi     = ggml_cuda_dp4a(v1.y, x4.w, sumi);
                                    const float d = de * __half2float(s_xd[j][blk]);
                                    acc[j] += d * sumi;
                                }
                            }
                        }
                    }
                    const int g_row = row0 + r_off + lr;
#pragma unroll
                    for (int j = 0; j < FC; ++j) {
                        if (j < nc) {
                            const float sum = warp_reduce_sum<32>(acc[j]);
                            if (lane == 0) {
                                Y[s_yoff[j] + g_row] = sum;
                            }
                        }
                    }
                }
            }

            // Ensure all warps finish reading s_w[slot] before a later iteration overwrites it
            if (b + 2 < n_batches) {
                __syncthreads();
            }
        }
        if (done + FC < total_m) {
            __syncthreads();
        }
    }
    (void) K;
#else
    (void) W; (void) X; (void) ids; (void) Y;
    (void) M; (void) nb_arg; (void) n_exp; (void) n_ids; (void) n_tok; (void) ne11;
    (void) w_nb2; (void) x_s1; (void) x_s2; (void) y_s1; (void) y_s2; (void) ids_stride;
#endif
}

static bool nano_mmid2_launch_mxfp4_small(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        const ggml_tensor * ids,
        ggml_tensor * dst,
        bool multi_tok) {
    const int K        = (int) src0->ne[0];
    const int M        = (int) src0->ne[1];
    const int n_exp    = (int) src0->ne[2];
    const int n_ids    = (int) ids->ne[0];
    const int n_tok    = (int) ids->ne[1];
    const int ne11     = (int) src1->ne[1];
    const int nb       = K / NANO_MXFP4_QK;
    const int n_routes = n_ids * n_tok;

    const int64_t w_nb2   = (int64_t) src0->nb[2];
    const int64_t x_s1    = (int64_t) (src1->nb[1] / sizeof(float));
    const int64_t x_s2    = (int64_t) (src1->nb[2] / sizeof(float));
    const int64_t y_s1    = (int64_t) (dst->nb[1] / sizeof(float));
    const int64_t y_s2    = (int64_t) (dst->nb[2] / sizeof(float));
    const int ids_stride  = (int) (ids->nb[1] / sizeof(int32_t));
    cudaStream_t stream   = ctx.stream();

    if (nb == 24) {
        const dim3 grid((unsigned) ((M + 31) / 32), (unsigned) n_routes);
        if (multi_tok) {
            static std::atomic<uint32_t> co{0};
            nano_mmid2_set_carveout_once(co, ctx.device, (const void *) k_nano_mxfp4_small<24, true>,
                                         (int) cudaSharedmemCarveoutMaxShared, stream);
            k_nano_mxfp4_small<24, true><<<grid, 128, 0, stream>>>(
                (const uint8_t *) src0->data, (const float *) src1->data, (const int32_t *) ids->data,
                (float *) dst->data, M, nb, n_exp, n_ids, n_tok, ne11, w_nb2, x_s1, x_s2, y_s1, y_s2, ids_stride);
        } else {
            static std::atomic<uint32_t> co{0};
            nano_mmid2_set_carveout_once(co, ctx.device, (const void *) k_nano_mxfp4_small<24, false>,
                                         (int) cudaSharedmemCarveoutMaxShared, stream);
            k_nano_mxfp4_small<24, false><<<grid, 128, 0, stream>>>(
                (const uint8_t *) src0->data, (const float *) src1->data, (const int32_t *) ids->data,
                (float *) dst->data, M, nb, n_exp, n_ids, n_tok, ne11, w_nb2, x_s1, x_s2, y_s1, y_s2, ids_stride);
        }
    } else {
        const dim3 grid((unsigned) ((M + 15) / 16), (unsigned) n_routes);
        if (multi_tok) {
            static std::atomic<uint32_t> co{0};
            nano_mmid2_set_carveout_once(co, ctx.device, (const void *) k_nano_mxfp4_small<0, true>,
                                         (int) cudaSharedmemCarveoutMaxShared, stream);
            k_nano_mxfp4_small<0, true><<<grid, 128, 0, stream>>>(
                (const uint8_t *) src0->data, (const float *) src1->data, (const int32_t *) ids->data,
                (float *) dst->data, M, nb, n_exp, n_ids, n_tok, ne11, w_nb2, x_s1, x_s2, y_s1, y_s2, ids_stride);
        } else {
            static std::atomic<uint32_t> co{0};
            nano_mmid2_set_carveout_once(co, ctx.device, (const void *) k_nano_mxfp4_small<0, false>,
                                         (int) cudaSharedmemCarveoutMaxShared, stream);
            k_nano_mxfp4_small<0, false><<<grid, 128, 0, stream>>>(
                (const uint8_t *) src0->data, (const float *) src1->data, (const int32_t *) ids->data,
                (float *) dst->data, M, nb, n_exp, n_ids, n_tok, ne11, w_nb2, x_s1, x_s2, y_s1, y_s2, ids_stride);
        }
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}

// =================================================================================================
// LEVER 2: MXFP4 Large-K Routed-Expert Kernels (K >= 2048, K % 512 == 0, nb >= 64, any M)
//   - N = 1 (k_nano_mxfp4_large_t1): 4-warp cooperative-K across 8 rows/CTA, continuous
//     double-buffered 64-block (1,088 B = 68 x 16B) cp.async.cg.16 + L2::evict_first, inline
//     swizzled Q8_1 (128-block K-chunks -> 7.9 KB SMEM -> up to 12 CTAs/SM = 48 warps/SM),
//     0-ULP bit-exact to mul_mat_vec_q<GGML_TYPE_MXFP4, 1, small_k=false>.
//   - N = 2..8 (k_nano_mxfp4_large_tn): 4-warp ballot-dedup (n_routes <= 128), 2 rows/warp (8/CTA),
//     per-warp independent double-buffered 32-block (544 B = 34 x 16B) cp.async.cg.16,
//     decode-once across FC=4 routes/pass, 0-ULP bit-exact to mul_mat_vec_q_moe (and serves N=8).
// =================================================================================================
__global__ void __launch_bounds__(128, 8)
k_nano_mxfp4_large_t1(
        const uint8_t * __restrict__ W,
        const float   * __restrict__ X,
        const int32_t * __restrict__ ids,
        float         * __restrict__ Y,
        int M, int nb, int n_exp, int n_ids, int ne11,
        int64_t w_nb2, int64_t x_s1, int64_t y_s1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int NWARPS   = 4;
    constexpr int R_CTA    = 8;
    constexpr int K_CHUNK  = 128; // 128 blocks = 4096 elements -> 1 single chunk for Nano DOWN
    constexpr int STRIP_B  = 64 * NANO_MXFP4_BLK_BYTES; // 1,088 B = 68 x 16B
    constexpr int STRIP_P  = STRIP_B + 16;              // 1,104 B (+16B SMEM guard)

    const int row0 = (int) blockIdx.x * R_CTA;
    const int r0   = (int) blockIdx.y;
    if (row0 >= M || r0 >= n_ids) {
        return;
    }

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int32_t eid = __ldg(ids + r0);

    // Invalid/skipped route check BEFORE deduplication
    if (eid < 0 || eid >= n_exp) {
        float * y_dst = Y + (int64_t) r0 * y_s1 + row0;
        if (tid < R_CTA && (row0 + tid) < M) {
            y_dst[tid] = 0.0f;
        }
        return;
    }

    if (!nano_is_route_leader(ids, r0, eid, n_ids, n_ids, true, lane)) {
        return;
    }

    __shared__ __align__(16) union {
        uint8_t w[2][STRIP_P];
        float   red[NWARPS - 1][R_CTA][32]; // 3,072 B (max of 2,208 B and 3,072 B)
    } u;
    __shared__ __align__(16) int8_t s_xq[K_CHUNK][32]; // 4,096 B
    __shared__               half   s_xd[K_CHUNK];     //   256 B
    __shared__               int    s_routes[NANO_MMID2_MAX_ROUTES];
    __shared__               int    s_total_m;

    if (warp == 0) {
        const int cnt = nano_collect_matching_routes(ids, r0, n_ids, eid, n_ids, n_ids, true, lane, s_routes);
        if (lane == 0) {
            s_total_m = cnt;
        }
    }
    __syncthreads();

    const int total_m   = s_total_m;
    const int row_bytes = nb * NANO_MXFP4_BLK_BYTES;
    const int rows_eff  = min(R_CTA, M - row0);
    const uint8_t * exp_base = W + (int64_t) eid * w_nb2 + (int64_t) row0 * row_bytes;
    const uint64_t l2_pol    = nano_l2_evict_first();

    const uint32_t sm_w0 = static_cast<uint32_t>(__cvta_generic_to_shared(&u.w[0][0]));
    const uint32_t sm_w1 = static_cast<uint32_t>(__cvta_generic_to_shared(&u.w[1][0]));
    const int half_idx   = lane & 1;
    const int w_blk_off  = warp * 16 + (lane >> 1); // 0..63 within each 64-block strip

    for (int m_idx = 0; m_idx < total_m; ++m_idx) {
        const int rt = s_routes[m_idx];
        const float * x_ptr = X + (int64_t) (rt % ne11) * x_s1;
        float * y_dst       = Y + (int64_t) rt * y_s1 + row0;

        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;

        for (int k_chunk = 0; k_chunk < nb; k_chunk += K_CHUNK) {
            const int cblks     = min(K_CHUNK, nb - k_chunk);
            const int n_kstrips = (cblks + 63) >> 6; // 1 or 2
            const int n_total   = rows_eff * n_kstrips;

            // Inline swizzled Q8_1 quantization of cblks blocks across all 4 warps
            for (int blk = warp; blk < cblks; blk += NWARPS) {
                nano_quantize_q8_1_swizzled_warp(
                    x_ptr + (int64_t) (k_chunk + blk) * 32, s_xq[blk], &s_xd[blk], lane);
            }

            auto issue_strip = [&](int s_idx, uint32_t sm_base) {
                const int r_i   = (n_kstrips == 2) ? (s_idx >> 1) : s_idx;
                const int ks_i  = (n_kstrips == 2) ? (s_idx & 1)  : 0;
                const int k_off = k_chunk + ks_i * 64;
                const int sblks = min(64, nb - k_off);
                const int nbytes = sblks * NANO_MXFP4_BLK_BYTES; // sblks % 16 == 0 -> nbytes % 16 == 0
                const uint8_t * gsrc = exp_base + (int64_t) r_i * row_bytes + (int64_t) k_off * NANO_MXFP4_BLK_BYTES;
                if (tid * 16 < nbytes) {
                    nano_cp_async_cg16_ef(sm_base + (uint32_t) (tid * 16), gsrc + tid * 16, l2_pol);
                }
                nano_cp_async_commit();
            };

            issue_strip(0, sm_w0);

            for (int s = 0; s < n_total; ++s) {
                const int slot = s & 1;
                const uint32_t nxt_sm = (slot == 0) ? sm_w1 : sm_w0;
                if (s + 1 < n_total) {
                    issue_strip(s + 1, nxt_sm);
                    nano_cp_async_wait<1>();
                } else {
                    nano_cp_async_wait<0>();
                }
                __syncthreads();

                const int r_i   = (n_kstrips == 2) ? (s >> 1) : s;
                const int ks_i  = (n_kstrips == 2) ? (s & 1)  : 0;
                const int sblks = min(64, cblks - ks_i * 64);

                if (w_blk_off < sblks) {
                    const uint32_t * sb_u32 = reinterpret_cast<const uint32_t *>(&u.w[slot][0]);
                    uint8_t e; uint32_t q0, q1;
                    nano_mxfp4_extract_half(sb_u32, w_blk_off, half_idx, e, q0, q1);
                    const int2 v0 = nano_mxfp4_decode_interleaved(q0);
                    const int2 v1 = nano_mxfp4_decode_interleaved(q1);
                    const int x_idx = ks_i * 64 + w_blk_off;
                    const int4 x4 = *reinterpret_cast<const int4 *>(s_xq[x_idx] + half_idx * 16);
                    int sumi = ggml_cuda_dp4a(v0.x, x4.x, 0);
                    sumi     = ggml_cuda_dp4a(v0.y, x4.y, sumi);
                    sumi     = ggml_cuda_dp4a(v1.x, x4.z, sumi);
                    sumi     = ggml_cuda_dp4a(v1.y, x4.w, sumi);
                    const float d = ggml_cuda_e8m0_to_fp32(e) * 0.5f * __half2float(s_xd[x_idx]);
                    const float prod = d * sumi;
                    switch (r_i) {
                        case 0: a0 += prod; break;
                        case 1: a1 += prod; break;
                        case 2: a2 += prod; break;
                        case 3: a3 += prod; break;
                        case 4: a4 += prod; break;
                        case 5: a5 += prod; break;
                        case 6: a6 += prod; break;
                        default: a7 += prod; break;
                    }
                }

                if (s + 2 < n_total) {
                    __syncthreads();
                }
            }
            if (k_chunk + K_CHUNK < nb) {
                __syncthreads();
            }
        }

        // Exact mul_mat_vec_q per-lane cross-warp reduction: (((w0 + w1) + w2) + w3) -> warp_reduce_sum<32>
        __syncthreads();
        if (warp > 0) {
            const int wi = warp - 1;
            u.red[wi][0][lane] = a0; u.red[wi][1][lane] = a1;
            u.red[wi][2][lane] = a2; u.red[wi][3][lane] = a3;
            u.red[wi][4][lane] = a4; u.red[wi][5][lane] = a5;
            u.red[wi][6][lane] = a6; u.red[wi][7][lane] = a7;
        }
        __syncthreads();

        if (warp == 0) {
            auto finish_row = [&](int r_i, float v) {
                if (r_i < rows_eff) {
                    v += u.red[0][r_i][lane];
                    v += u.red[1][r_i][lane];
                    v += u.red[2][r_i][lane];
                    v = warp_reduce_sum<32>(v);
                    if (lane == 0) {
                        y_dst[r_i] = v;
                    }
                }
            };
            finish_row(0, a0); finish_row(1, a1); finish_row(2, a2); finish_row(3, a3);
            finish_row(4, a4); finish_row(5, a5); finish_row(6, a6); finish_row(7, a7);
        }

        if (m_idx + 1 < total_m) {
            __syncthreads();
        }
    }
#else
    (void) W; (void) X; (void) ids; (void) Y;
    (void) M; (void) nb; (void) n_exp; (void) n_ids; (void) ne11;
    (void) w_nb2; (void) x_s1; (void) y_s1;
#endif
}

__global__ void __launch_bounds__(128, 6)
k_nano_mxfp4_large_tn(
        const uint8_t * __restrict__ W,
        const float   * __restrict__ X,
        const int32_t * __restrict__ ids,
        float         * __restrict__ Y,
        int M, int nb, int n_exp, int n_ids, int n_tok, int ne11,
        int64_t w_nb2, int64_t x_s1, int64_t x_s2,
        int64_t y_s1, int64_t y_s2, int ids_stride) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int NWARPS  = 4;
    constexpr int R_CTA   = 8;  // 2 rows per warp
    constexpr int FC      = 4;
    constexpr int K_CHUNK = 32; // 32 blocks = 544 B = 34 x 16B per warp
    constexpr int W_PAD   = K_CHUNK * NANO_MXFP4_BLK_BYTES + 16; // 560 B

    const int row0     = (int) blockIdx.x * R_CTA;
    const int r0       = (int) blockIdx.y;
    const int n_routes = n_ids * n_tok;
    if (row0 >= M || r0 >= n_routes) {
        return;
    }

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const bool ids_contig = (ids_stride == n_ids);
    const int32_t eid = nano_read_exp(ids, r0, n_ids, ids_stride, ids_contig);

    // Invalid/skipped route check BEFORE deduplication
    if (eid < 0 || eid >= n_exp) {
        const int s0 = r0 % n_ids;
        const int t0 = r0 / n_ids;
        float * y_dst = Y + (int64_t) s0 * y_s1 + (int64_t) t0 * y_s2 + row0;
        if (tid < R_CTA && (row0 + tid) < M) {
            y_dst[tid] = 0.0f;
        }
        return;
    }

    if (!nano_is_route_leader(ids, r0, eid, n_ids, ids_stride, ids_contig, lane)) {
        return;
    }

    __shared__ __align__(16) uint8_t       s_w[NWARPS][2][W_PAD];      // 4,480 B
    __shared__ __align__(16) int8_t        s_xq[FC][K_CHUNK][32];      // 4,096 B
    __shared__               half          s_xd[FC][K_CHUNK];          //   256 B
    __shared__               int           s_routes[NANO_MMID2_MAX_ROUTES];
    __shared__               const float * s_xptrs[FC];
    __shared__               int64_t       s_yoff[FC];
    __shared__               int           s_total_m;

    if (warp == 0) {
        const int cnt = nano_collect_matching_routes(ids, r0, n_routes, eid, n_ids, ids_stride, ids_contig, lane, s_routes);
        if (lane == 0) {
            s_total_m = cnt;
        }
    }
    __syncthreads();

    const int total_m   = s_total_m;
    const int row_bytes = nb * NANO_MXFP4_BLK_BYTES;
    const int g_rowA    = row0 + warp * 2;
    const int g_rowB    = g_rowA + 1;
    const bool has_A    = (g_rowA < M);
    const bool has_B    = (g_rowB < M);
    const uint8_t * w_rowA = W + (int64_t) eid * w_nb2 + (int64_t) g_rowA * row_bytes;
    const uint8_t * w_rowB = w_rowA + row_bytes;
    const uint64_t l2_pol  = nano_l2_evict_first();

    const uint32_t sm_w0 = static_cast<uint32_t>(__cvta_generic_to_shared(&s_w[warp][0][0]));
    const uint32_t sm_w1 = static_cast<uint32_t>(__cvta_generic_to_shared(&s_w[warp][1][0]));
    const int b_lo       = lane >> 1; // 0..15
    const int half_idx   = lane & 1;

    auto warp_cp_chunk = [&](uint32_t sm_base, const uint8_t * gsrc, int nbytes) {
        // nbytes is 272 (17x16B) or 544 (34x16B): 1 or 2 warp-coalesced cp.async.cg.16 instructions
        if (lane * 16 < nbytes) {
            nano_cp_async_cg16_ef(sm_base + (uint32_t) (lane * 16), gsrc + lane * 16, l2_pol);
        }
        if ((lane + 32) * 16 < nbytes) {
            nano_cp_async_cg16_ef(sm_base + (uint32_t) ((lane + 32) * 16), gsrc + (lane + 32) * 16, l2_pol);
        }
        nano_cp_async_commit();
    };

    for (int done = 0; done < total_m; done += FC) {
        const int nc = min(FC, total_m - done);

        if (tid < nc) {
            const int rt     = s_routes[done + tid];
            const int rs     = rt % n_ids;
            const int rt_tok = rt / n_ids;
            s_yoff[tid]  = (int64_t) rs * y_s1 + (int64_t) rt_tok * y_s2;
            s_xptrs[tid] = X + (int64_t) (rs % ne11) * x_s1 + (int64_t) rt_tok * x_s2;
        }
        __syncthreads();

        float accA[FC];
        float accB[FC];
#pragma unroll
        for (int j = 0; j < FC; ++j) {
            accA[j] = 0.0f;
            accB[j] = 0.0f;
        }

        for (int k0 = 0; k0 < nb; k0 += K_CHUNK) {
            const int cblks  = min(K_CHUNK, nb - k0);
            const int cbytes = cblks * NANO_MXFP4_BLK_BYTES; // 272 or 544 bytes

            const int total_qblks = nc * cblks;
            for (int qb = warp; qb < total_qblks; qb += NWARPS) {
                const int j   = qb / cblks;
                const int blk = qb - j * cblks;
                nano_quantize_q8_1_swizzled_warp(
                    s_xptrs[j] + (int64_t) (k0 + blk) * 32, s_xq[j][blk], &s_xd[j][blk], lane);
            }

            // Warp-independent double-buffered cp.async for rowA and rowB (overlap with __syncthreads)
            if (has_A) {
                warp_cp_chunk(sm_w0, w_rowA + (int64_t) k0 * NANO_MXFP4_BLK_BYTES, cbytes);
            }
            if (has_B) {
                warp_cp_chunk(sm_w1, w_rowB + (int64_t) k0 * NANO_MXFP4_BLK_BYTES, cbytes);
            }
            __syncthreads();

            auto eval_row_chunk = [&](const uint32_t * sb_u32, float (&acc)[FC]) {
                // Sub-chunk 0 (blocks 0..15)
                {
                    uint8_t e; uint32_t q0, q1;
                    nano_mxfp4_extract_half(sb_u32, b_lo, half_idx, e, q0, q1);
                    const int2 v0 = nano_mxfp4_decode_interleaved(q0);
                    const int2 v1 = nano_mxfp4_decode_interleaved(q1);
                    const float de = ggml_cuda_e8m0_to_fp32(e) * 0.5f;
#pragma unroll
                    for (int j = 0; j < FC; ++j) {
                        if (j < nc) {
                            const int4 x4 = *reinterpret_cast<const int4 *>(s_xq[j][b_lo] + half_idx * 16);
                            int sumi = ggml_cuda_dp4a(v0.x, x4.x, 0);
                            sumi     = ggml_cuda_dp4a(v0.y, x4.y, sumi);
                            sumi     = ggml_cuda_dp4a(v1.x, x4.z, sumi);
                            sumi     = ggml_cuda_dp4a(v1.y, x4.w, sumi);
                            acc[j] += (de * __half2float(s_xd[j][b_lo])) * sumi;
                        }
                    }
                }
                // Sub-chunk 1 (blocks 16..31) when cblks == 32
                if (cblks > 16) {
                    const int b_hi = 16 + b_lo;
                    uint8_t e; uint32_t q0, q1;
                    nano_mxfp4_extract_half(sb_u32, b_hi, half_idx, e, q0, q1);
                    const int2 v0 = nano_mxfp4_decode_interleaved(q0);
                    const int2 v1 = nano_mxfp4_decode_interleaved(q1);
                    const float de = ggml_cuda_e8m0_to_fp32(e) * 0.5f;
#pragma unroll
                    for (int j = 0; j < FC; ++j) {
                        if (j < nc) {
                            const int4 x4 = *reinterpret_cast<const int4 *>(s_xq[j][b_hi] + half_idx * 16);
                            int sumi = ggml_cuda_dp4a(v0.x, x4.x, 0);
                            sumi     = ggml_cuda_dp4a(v0.y, x4.y, sumi);
                            sumi     = ggml_cuda_dp4a(v1.x, x4.z, sumi);
                            sumi     = ggml_cuda_dp4a(v1.y, x4.w, sumi);
                            acc[j] += (de * __half2float(s_xd[j][b_hi])) * sumi;
                        }
                    }
                }
            };

            if (has_A) {
                if (has_B) {
                    nano_cp_async_wait<1>();
                } else {
                    nano_cp_async_wait<0>();
                }
                nano_warpsync_all();
                eval_row_chunk(reinterpret_cast<const uint32_t *>(&s_w[warp][0][0]), accA);
            }
            if (has_B) {
                nano_cp_async_wait<0>();
                nano_warpsync_all();
                eval_row_chunk(reinterpret_cast<const uint32_t *>(&s_w[warp][1][0]), accB);
            }

            if (k0 + K_CHUNK < nb) {
                __syncthreads();
            }
        }

        if (has_A) {
#pragma unroll
            for (int j = 0; j < FC; ++j) {
                if (j < nc) {
                    const float sum = warp_reduce_sum<32>(accA[j]);
                    if (lane == 0) {
                        Y[s_yoff[j] + g_rowA] = sum;
                    }
                }
            }
        }
        if (has_B) {
#pragma unroll
            for (int j = 0; j < FC; ++j) {
                if (j < nc) {
                    const float sum = warp_reduce_sum<32>(accB[j]);
                    if (lane == 0) {
                        Y[s_yoff[j] + g_rowB] = sum;
                    }
                }
            }
        }

        if (done + FC < total_m) {
            __syncthreads();
        }
    }
#else
    (void) W; (void) X; (void) ids; (void) Y;
    (void) M; (void) nb; (void) n_exp; (void) n_ids; (void) n_tok; (void) ne11;
    (void) w_nb2; (void) x_s1; (void) x_s2; (void) y_s1; (void) y_s2; (void) ids_stride;
#endif
}

static bool nano_mmid2_launch_mxfp4_large(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        const ggml_tensor * ids,
        ggml_tensor * dst,
        bool multi_tok) {
    const int K        = (int) src0->ne[0];
    const int M        = (int) src0->ne[1];
    const int n_exp    = (int) src0->ne[2];
    const int n_ids    = (int) ids->ne[0];
    const int n_tok    = (int) ids->ne[1];
    const int ne11     = (int) src1->ne[1];
    const int nb       = K / NANO_MXFP4_QK;
    const int n_routes = n_ids * n_tok;

    const int64_t w_nb2   = (int64_t) src0->nb[2];
    const int64_t x_s1    = (int64_t) (src1->nb[1] / sizeof(float));
    const int64_t x_s2    = (int64_t) (src1->nb[2] / sizeof(float));
    const int64_t y_s1    = (int64_t) (dst->nb[1] / sizeof(float));
    const int64_t y_s2    = (int64_t) (dst->nb[2] / sizeof(float));
    const int ids_stride  = (int) (ids->nb[1] / sizeof(int32_t));
    cudaStream_t stream   = ctx.stream();

    const dim3 grid((unsigned) ((M + 7) / 8), (unsigned) n_routes);
    if (multi_tok) {
        static std::atomic<uint32_t> co{0};
        nano_mmid2_set_carveout_once(co, ctx.device, (const void *) k_nano_mxfp4_large_tn,
                                     (int) cudaSharedmemCarveoutMaxShared, stream);
        k_nano_mxfp4_large_tn<<<grid, 128, 0, stream>>>(
            (const uint8_t *) src0->data, (const float *) src1->data, (const int32_t *) ids->data,
            (float *) dst->data, M, nb, n_exp, n_ids, n_tok, ne11, w_nb2, x_s1, x_s2, y_s1, y_s2, ids_stride);
    } else {
        static std::atomic<uint32_t> co{0};
        nano_mmid2_set_carveout_once(co, ctx.device, (const void *) k_nano_mxfp4_large_t1,
                                     (int) cudaSharedmemCarveoutMaxShared, stream);
        k_nano_mxfp4_large_t1<<<grid, 128, 0, stream>>>(
            (const uint8_t *) src0->data, (const float *) src1->data, (const int32_t *) ids->data,
            (float *) dst->data, M, nb, n_exp, n_ids, ne11, w_nb2, x_s1, y_s1);
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}

static bool nano_mmid2_launch_aif25_small(ggml_backend_cuda_context &, const ggml_tensor *, const ggml_tensor *, const ggml_tensor *, ggml_tensor *, bool) {
    return false;
}

static bool nano_mmid2_launch_aif25_large(ggml_backend_cuda_context &, const ggml_tensor *, const ggml_tensor *, const ggml_tensor *, ggml_tensor *, bool) {
    return false;
}

#endif // !GGML_USE_HIP && !GGML_USE_MUSA

} // namespace

bool ggml_cuda_nano_mmid2_enabled(void) {
    const int force = g_nano_mmid2_force.load(std::memory_order_relaxed);
    if (force != 0) {
        return force > 0;
    }
    return nano_mmid2_env_master();
}

bool ggml_cuda_nano_mmid2_supported(const ggml_tensor * dst, int cc) {
    if (!ggml_cuda_nano_mmid2_enabled()) {
        return false;
    }
    if (!GGML_CUDA_CC_IS_NVIDIA(cc) || cc < GGML_CUDA_CC_AMPERE || !nano_mmid2_compiled_ampere_ok()) {
        return false;
    }
    const nano_mmid2_desc d = nano_mmid2_make_desc(dst);
    return nano_mmid2_classify(d, nano_mmid2_current_policy(), /*require_nonnull_data=*/false) != NANO_MMID2_ROUTE_NONE;
}

bool ggml_cuda_nano_mmid2_try(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    (void) ctx;
    (void) dst;
    return false;
#else
    if (!ggml_cuda_nano_mmid2_enabled()) {
        return false;
    }
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (!GGML_CUDA_CC_IS_NVIDIA(cc) || cc < GGML_CUDA_CC_AMPERE || !nano_mmid2_compiled_ampere_ok()) {
        return false;
    }
    const nano_mmid2_desc d = nano_mmid2_make_desc(dst);
    const nano_mmid2_route route = nano_mmid2_classify(d, nano_mmid2_current_policy(), /*require_nonnull_data=*/true);
    if (route == NANO_MMID2_ROUTE_NONE) {
        return false;
    }

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    const ggml_tensor * ids  = dst->src[2];
    if (src1->data == nullptr || ids->data == nullptr || dst->data == nullptr) {
        return false;
    }

    bool launched = false;
    switch (route) {
        case NANO_MMID2_ROUTE_MXFP4_SMALL_T1:
            launched = nano_mmid2_launch_mxfp4_small(ctx, src0, src1, ids, dst, false);
            break;
        case NANO_MMID2_ROUTE_MXFP4_SMALL_TN:
            launched = nano_mmid2_launch_mxfp4_small(ctx, src0, src1, ids, dst, true);
            break;
        case NANO_MMID2_ROUTE_MXFP4_LARGE_T1:
            launched = nano_mmid2_launch_mxfp4_large(ctx, src0, src1, ids, dst, false);
            break;
        case NANO_MMID2_ROUTE_MXFP4_LARGE_TN:
            launched = nano_mmid2_launch_mxfp4_large(ctx, src0, src1, ids, dst, true);
            break;
        case NANO_MMID2_ROUTE_AIF25_SMALL_T1:
            launched = nano_mmid2_launch_aif25_small(ctx, src0, src1, ids, dst, false);
            break;
        case NANO_MMID2_ROUTE_AIF25_SMALL_TN:
            launched = nano_mmid2_launch_aif25_small(ctx, src0, src1, ids, dst, true);
            break;
        case NANO_MMID2_ROUTE_AIF25_LARGE_T1:
            launched = nano_mmid2_launch_aif25_large(ctx, src0, src1, ids, dst, false);
            break;
        case NANO_MMID2_ROUTE_AIF25_LARGE_TN:
            launched = nano_mmid2_launch_aif25_large(ctx, src0, src1, ids, dst, true);
            break;
        default:
            return false;
    }
    if (launched) {
        const int idx = (int) route - 1;
        g_nano_mmid2_fires[idx].fetch_add(1, std::memory_order_relaxed);
        nano_mmid2_log_once(ctx.device, src0, (int) ids->ne[0], (int) ids->ne[1]);
    }
    return launched;
#endif
}

extern "C" {

uint64_t ggml_cuda_nano_mmid2_fire_count(int which) {
    if (which == -1) {
        uint64_t sum = 0;
        for (int i = 0; i < NANO_MMID2_NUM_FIRES; ++i) {
            sum += g_nano_mmid2_fires[i].load(std::memory_order_relaxed);
        }
        return sum;
    }
    if (which < 0 || which >= NANO_MMID2_NUM_FIRES) {
        return 0;
    }
    return g_nano_mmid2_fires[which].load(std::memory_order_relaxed);
}

void ggml_cuda_nano_mmid2_reset_fire_count(void) {
    for (int i = 0; i < NANO_MMID2_NUM_FIRES; ++i) {
        g_nano_mmid2_fires[i].store(0, std::memory_order_relaxed);
    }
}

void ggml_cuda_nano_mmid2_set_force(int mode) {
    g_nano_mmid2_force.store(mode, std::memory_order_relaxed);
}

} // extern "C"
