#include "nano-mxfp4-fast.cuh"
#include "nano-mmid2-common.h"

#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace nmxf4 {

static constexpr int QK          = 32;
static constexpr int BLK_BYTES   = 17;  // sizeof(block_mxfp4)
static constexpr int NB_768      = 24;  // 768 / 32
static constexpr int ROW_BYTES   = NB_768 * BLK_BYTES; // 408 B
static constexpr int PAIR_BYTES  = 2 * ROW_BYTES;      // 816 B = 51 x 16 B
[[maybe_unused]] static constexpr int PAIR_PAD    = PAIR_BYTES + 16;    // 832 B (+16 B guard for branchless u32 extraction)
static constexpr int MAX_TOK     = 8;
static constexpr int MAX_ROUTES  = NANO_MMID2_MAX_ROUTES; // 128

// Packed E2M1 magnitude LUTs matching nano-mmid2.cu (0-ULP bit-exact)
[[maybe_unused]] static constexpr uint32_t LUT_W0 = 0x03020100u; // +{0, 1, 2, 3}
[[maybe_unused]] static constexpr uint32_t LUT_W1 = 0x0c080604u; // +{4, 6, 8, 12}
[[maybe_unused]] static constexpr uint32_t LUT_W2 = 0xfdfeff00u; // -{0, 1, 2, 3}
[[maybe_unused]] static constexpr uint32_t LUT_W3 = 0xf4f8fafcu; // -{4, 6, 8, 12}

static bool is_legacy_defaults() {
    const char * e = std::getenv("LLAMA_DEFAULTS");
    return e != nullptr && std::strcmp(e, "legacy") == 0;
}

static bool env_on_default(const char * name) {
    const char * e = std::getenv(name);
    if (e != nullptr && e[0] != '\0') {
        return std::atoi(e) != 0;
    }
    return !is_legacy_defaults();
}

static bool up_preq_enabled() {
    static const bool on = env_on_default("GGML_CUDA_NANO_MXFP4_UP_PREQ");
    return on;
}

static void set_carveout_once(
        std::atomic<uint32_t> & mask, int device, const void * fn, int carveout, cudaStream_t stream) {
    const uint32_t bit = (device >= 0 && device < 32) ? (1u << device) : 0u;
    if (bit != 0u && (mask.load(std::memory_order_relaxed) & bit) != 0u) {
        return;
    }
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cap_st) == cudaSuccess && cap_st != cudaStreamCaptureStatusNone) {
        return;
    }
    (void) cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, carveout);
#else
    (void) fn; (void) carveout; (void) stream;
#endif
    if (bit != 0u) {
        mask.fetch_or(bit, std::memory_order_relaxed);
    }
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800

static __device__ __forceinline__ uint64_t l2_evict_first() {
    uint64_t p;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
    return p;
}

static __device__ __forceinline__ void cp_async_cg16_ef(uint32_t sm_addr, const void * src_gmem, uint64_t policy) {
    asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;"
        :: "r"(sm_addr), "l"(src_gmem), "l"(policy) : "memory");
}

static __device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;" ::: "memory");
}

template <int N>
static __device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory");
}

static __device__ __forceinline__ int2 decode_interleaved(uint32_t q4) {
    const uint32_t sel = 0x32103210u | ((q4 & 0x88888888u) >> 1);
    const uint32_t l0  = __byte_perm(LUT_W0, LUT_W1, q4);
    const uint32_t h0  = __byte_perm(LUT_W2, LUT_W3, q4);
    const uint32_t l1  = __byte_perm(LUT_W0, LUT_W1, q4 >> 16);
    const uint32_t h1  = __byte_perm(LUT_W2, LUT_W3, q4 >> 16);
    return make_int2((int) __byte_perm(l0, h0, sel), (int) __byte_perm(l1, h1, sel >> 16));
}

static __device__ __forceinline__ void extract_half(
        const uint32_t * __restrict__ sb_u32, int local_blk, int half_idx,
        uint8_t & e_out, uint32_t & q4_0_out, uint32_t & q4_1_out) {
    const int off_b = local_blk * BLK_BYTES;
    const int w_e   = off_b >> 2;
    const int r_e   = off_b & 3;
    e_out = (uint8_t) ((sb_u32[w_e] >> (r_e * 8)) & 0xFFu);

    const int off_q = off_b + 1 + 8 * half_idx;
    const int w_q   = off_q >> 2;
    const uint32_t sh_q = (uint32_t) ((off_q & 3) * 8);
    const uint32_t u0 = sb_u32[w_q + 0];
    const uint32_t u1 = sb_u32[w_q + 1];
    const uint32_t u2 = sb_u32[(off_q + 7) >> 2];
    q4_0_out = __funnelshift_r(u0, u1, sh_q);
    q4_1_out = __funnelshift_r(u1, u2, sh_q);
}

static __device__ __forceinline__ int32_t read_exp(
        const int32_t * __restrict__ ids, int route_idx, int n_ids, int ids_stride, bool ids_contig) {
    if (ids_contig) {
        return __ldg(ids + route_idx);
    }
    const int s = route_idx % n_ids;
    const int t = route_idx / n_ids;
    return __ldg(ids + (int64_t) t * ids_stride + s);
}

static __device__ __forceinline__ bool is_route_leader(
        const int32_t * __restrict__ ids, int r0, int32_t eid,
        int n_ids, int ids_stride, bool ids_contig, int lane) {
    for (int base = 0; base < r0; base += 32) {
        const int j = base + lane;
        const bool dup = (j < r0) && (read_exp(ids, j, n_ids, ids_stride, ids_contig) == eid);
        if (__any_sync(0xffffffffu, dup)) {
            return false;
        }
    }
    return true;
}

static __device__ __forceinline__ int collect_matching_routes(
        const int32_t * __restrict__ ids, int r0, int n_routes, int32_t eid,
        int n_ids, int ids_stride, bool ids_contig, int lane, int * __restrict__ s_routes) {
    int acc = 0;
    for (int base = r0; base < n_routes; base += 32) {
        const int j = base + lane;
        const bool hit = (j < n_routes) && (read_exp(ids, j, n_ids, ids_stride, ids_contig) == eid);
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

// Pre-quantize <= 8 input rows of K=768 (24 blocks of 32 floats) into swizzled Q8_1 layout.
// Bit-exact to nano_quantize_q8_1_swizzled_warp in nano-mmid2.cu.
__global__ void __launch_bounds__(128, 8)
k_nano_mxfp4_preq_768(
        const float * __restrict__ X,
        int8_t      * __restrict__ Xq,
        half        * __restrict__ Xd,
        int n_tok,
        int64_t x_s2) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int tok = (int) blockIdx.x;
    if (tok >= n_tok) {
        return;
    }
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const float * x_row  = X  + (int64_t) tok * x_s2;
    int8_t      * xq_row = Xq + (int64_t) tok * (NB_768 * QK);
    half        * xd_row = Xd + (int64_t) tok * NB_768;

    const int sw_off = 2 * (lane & 15) + (lane >> 4);
#pragma unroll
    for (int blk = warp; blk < NB_768; blk += 4) {
        const float xi = __ldg(x_row + blk * QK + lane);
        float amax = fabsf(xi);
        amax = warp_reduce_max<32>(amax);
        const float  d = amax / 127.0f;
        const int8_t q = (amax == 0.0f) ? (int8_t) 0 : (int8_t) roundf(xi / d);
        xq_row[blk * QK + sw_off] = q;
        if (lane == 0) {
            xd_row[blk] = __float2half_rn(d);
        }
    }
#else
    (void) X; (void) Xq; (void) Xd; (void) n_tok; (void) x_s2;
#endif
}

// Per-warp independent double-buffered 2-row cp.async.cg.16 routed MXFP4 UP kernel (K=768, M%2==0).
// ZERO inline quantization, ZERO __syncthreads() in the row compute loop, ~7.3 KB SMEM -> up to 12 CTAs/SM.
// 0-ULP bit-exact to k_nano_mxfp4_small<24, MULTI_TOK>.
template <bool MULTI_TOK>
__global__ void __launch_bounds__(128, 8)
k_nano_mxfp4_up_preq_tn(
        const uint8_t * __restrict__ W,
        const int8_t  * __restrict__ Xq,
        const half    * __restrict__ Xd,
        const int32_t * __restrict__ ids,
        float         * __restrict__ Y,
        int M, int n_exp, int n_ids, int n_tok,
        int64_t w_nb2, int64_t y_s1, int64_t y_s2, int ids_stride) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int NWARPS         = 4;
    constexpr int FC             = MULTI_TOK ? 4 : 1;
    constexpr int PAIRS_PER_WARP = 4;                  // 8 rows/warp = 32 rows/CTA
    constexpr int ROWS_PER_WARP  = PAIRS_PER_WARP * 2; // 8
    constexpr int ROWS_CTA       = NWARPS * ROWS_PER_WARP; // 32

    const int row0     = (int) blockIdx.x * ROWS_CTA;
    const int r0       = (int) blockIdx.y;
    const int n_routes = n_ids * n_tok;
    if (row0 >= M || r0 >= n_routes) {
        return;
    }

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const bool ids_contig = (ids_stride == n_ids);

    const int32_t eid = read_exp(ids, r0, n_ids, ids_stride, ids_contig);

    // Invalid/skipped route check BEFORE deduplication so every skipped slot zeroes its own dst rows.
    if (eid < 0 || eid >= n_exp) {
        const int s0 = r0 % n_ids;
        const int t0 = r0 / n_ids;
        float * y_dst = Y + (int64_t) s0 * y_s1 + (int64_t) t0 * y_s2 + row0;
        if (tid < ROWS_CTA && (row0 + tid) < M) {
            y_dst[tid] = 0.0f;
        }
        return;
    }

    if (!is_route_leader(ids, r0, eid, n_ids, ids_stride, ids_contig, lane)) {
        return;
    }

    __shared__ __align__(16) uint8_t s_w[NWARPS][2][PAIR_PAD]; // 6,656 B (each warp owns s_w[warp][0..1])
    __shared__               int     s_routes[MAX_ROUTES];     //   512 B
    __shared__               int     s_tok[FC];                //    16 B
    __shared__               int64_t s_yoff[FC];               //    32 B
    __shared__               int     s_total_m;

    if (warp == 0) {
        const int cnt = collect_matching_routes(ids, r0, n_routes, eid, n_ids, ids_stride, ids_contig, lane, s_routes);
        if (lane == 0) {
            s_total_m = cnt;
        }
    }
    __syncthreads();

    const int total_m = s_total_m;
    const int w_row0  = row0 + warp * ROWS_PER_WARP;
    const int n_pairs = (w_row0 < M) ? min(PAIRS_PER_WARP, (M - w_row0) >> 1) : 0;

    const uint8_t * exp_base = W + (int64_t) eid * w_nb2 + (int64_t) min(w_row0, M - 2) * ROW_BYTES;
    const uint64_t  l2_pol   = l2_evict_first();
    const uint32_t  sm_w0    = static_cast<uint32_t>(__cvta_generic_to_shared(&s_w[warp][0][0]));
    const uint32_t  sm_w1    = static_cast<uint32_t>(__cvta_generic_to_shared(&s_w[warp][1][0]));

    const int b_lo     = lane >> 1;                // 0..15
    const int b_hi     = 16 + ((lane & 15) >> 1);  // 16..23
    const int half_idx = lane & 1;                 // 0 or 1
    const int q_lo_off = b_lo * QK + half_idx * 16;
    const int q_hi_off = b_hi * QK + half_idx * 16;

    // Issue 2 rows (816 B = 51 x 16 B) on this warp only — zero CTA barriers in compute loop!
    auto issue_pair = [&](int p_idx, uint32_t sm_dst) {
        const uint8_t * gsrc = exp_base + (int64_t) p_idx * PAIR_BYTES;
        cp_async_cg16_ef(sm_dst + (uint32_t) (lane * 16), gsrc + lane * 16, l2_pol);
        if (lane < 19) {
            const uint32_t off2 = (uint32_t) ((lane + 32) * 16);
            cp_async_cg16_ef(sm_dst + off2, gsrc + off2, l2_pol);
        }
        cp_async_commit();
    };

    for (int done = 0; done < total_m; done += FC) {
        const int nc = min(FC, total_m - done);

        if (tid < nc) {
            const int rt     = s_routes[done + tid];
            const int rs     = rt % n_ids;
            const int rt_tok = rt / n_ids;
            s_tok[tid]  = rt_tok;
            s_yoff[tid] = (int64_t) rs * y_s1 + (int64_t) rt_tok * y_s2;
        }
        __syncthreads();

        if (n_pairs > 0) {
            issue_pair(0, sm_w0);

            for (int p = 0; p < n_pairs; ++p) {
                const int      slot   = p & 1;
                const uint32_t nxt_sm = (slot == 0) ? sm_w1 : sm_w0;
                if (p + 1 < n_pairs) {
                    issue_pair(p + 1, nxt_sm);
                    cp_async_wait<1>();
                } else {
                    cp_async_wait<0>();
                }
                __syncwarp();

                const uint32_t * wA = reinterpret_cast<const uint32_t *>(&s_w[warp][slot][0]);
                const uint32_t * wB = reinterpret_cast<const uint32_t *>(&s_w[warp][slot][ROW_BYTES]);

                float tA0[FC];
                float tB0[FC];

                // Stage 0: row A blocks 0..15 (all 32 lanes active)
                {
                    uint8_t e; uint32_t q0, q1;
                    extract_half(wA, b_lo, half_idx, e, q0, q1);
                    const int2  v0 = decode_interleaved(q0);
                    const int2  v1 = decode_interleaved(q1);
                    const float de = ggml_cuda_e8m0_to_fp32(e) * 0.5f;
#pragma unroll
                    for (int j = 0; j < FC; ++j) {
                        if (j < nc) {
                            const int rt_tok = s_tok[j];
                            const int4 x4 = __ldg(reinterpret_cast<const int4 *>(Xq + (int64_t) rt_tok * (NB_768 * QK) + q_lo_off));
                            int sumi = ggml_cuda_dp4a(v0.x, x4.x, 0);
                            sumi     = ggml_cuda_dp4a(v0.y, x4.y, sumi);
                            sumi     = ggml_cuda_dp4a(v1.x, x4.z, sumi);
                            sumi     = ggml_cuda_dp4a(v1.y, x4.w, sumi);
                            const float d = de * __half2float(__ldg(Xd + (int64_t) rt_tok * NB_768 + b_lo));
                            tA0[j] = __fmaf_rn(d, (float) sumi, 0.0f);
                        }
                    }
                }

                // Stage 1: row B blocks 0..15 (all 32 lanes active)
                {
                    uint8_t e; uint32_t q0, q1;
                    extract_half(wB, b_lo, half_idx, e, q0, q1);
                    const int2  v0 = decode_interleaved(q0);
                    const int2  v1 = decode_interleaved(q1);
                    const float de = ggml_cuda_e8m0_to_fp32(e) * 0.5f;
#pragma unroll
                    for (int j = 0; j < FC; ++j) {
                        if (j < nc) {
                            const int rt_tok = s_tok[j];
                            const int4 x4 = __ldg(reinterpret_cast<const int4 *>(Xq + (int64_t) rt_tok * (NB_768 * QK) + q_lo_off));
                            int sumi = ggml_cuda_dp4a(v0.x, x4.x, 0);
                            sumi     = ggml_cuda_dp4a(v0.y, x4.y, sumi);
                            sumi     = ggml_cuda_dp4a(v1.x, x4.z, sumi);
                            sumi     = ggml_cuda_dp4a(v1.y, x4.w, sumi);
                            const float d = de * __half2float(__ldg(Xd + (int64_t) rt_tok * NB_768 + b_lo));
                            tB0[j] = __fmaf_rn(d, (float) sumi, 0.0f);
                        }
                    }
                }

                // Stage 2: lanes 0..15 compute row A blocks 16..23; lanes 16..31 compute row B blocks 16..23.
                // Exact same FMA/FADD order as k_nano_mxfp4_small<24, MULTI_TOK>.
                {
                    const uint32_t * w_tail = (lane < 16) ? wA : wB;
                    uint8_t e; uint32_t q0, q1;
                    extract_half(w_tail, b_hi, half_idx, e, q0, q1);
                    const int2  v0 = decode_interleaved(q0);
                    const int2  v1 = decode_interleaved(q1);
                    const float de = ggml_cuda_e8m0_to_fp32(e) * 0.5f;
#pragma unroll
                    for (int j = 0; j < FC; ++j) {
                        if (j < nc) {
                            const int rt_tok = s_tok[j];
                            const int4 x4 = __ldg(reinterpret_cast<const int4 *>(Xq + (int64_t) rt_tok * (NB_768 * QK) + q_hi_off));
                            int sumi = ggml_cuda_dp4a(v0.x, x4.x, 0);
                            sumi     = ggml_cuda_dp4a(v0.y, x4.y, sumi);
                            sumi     = ggml_cuda_dp4a(v1.x, x4.z, sumi);
                            sumi     = ggml_cuda_dp4a(v1.y, x4.w, sumi);
                            const float d = de * __half2float(__ldg(Xd + (int64_t) rt_tok * NB_768 + b_hi));
                            if constexpr (MULTI_TOK) {
                                const float fsumi = (float) sumi;
                                const float dB1   = __shfl_xor_sync(0xffffffffu, d,     16);
                                const float fB1   = __shfl_xor_sync(0xffffffffu, fsumi, 16);
                                if (lane < 16) {
                                    tA0[j] = __fmaf_rn(d,   fsumi, tA0[j]);
                                    tB0[j] = __fmaf_rn(dB1, fB1,   tB0[j]);
                                }
                            } else {
                                const float prod = __fmaf_rn(d, (float) sumi, 0.0f);
                                const float pB1  = __shfl_xor_sync(0xffffffffu, prod, 16);
                                if (lane < 16) {
                                    tA0[j] = __fadd_rn(tA0[j], prod);
                                    tB0[j] = __fadd_rn(tB0[j], pB1);
                                }
                            }
                        }
                    }
                }

                const int g_rowA = w_row0 + 2 * p;
#pragma unroll
                for (int j = 0; j < FC; ++j) {
                    if (j < nc) {
                        const float sA = warp_reduce_sum<32>(tA0[j]);
                        const float sB = warp_reduce_sum<32>(tB0[j]);
                        if (lane == 0) {
                            const int64_t yo = s_yoff[j];
                            Y[yo + g_rowA]     = sA;
                            Y[yo + g_rowA + 1] = sB;
                        }
                    }
                }
                __syncwarp();
            }
        }
        if (done + FC < total_m) {
            __syncthreads();
        }
    }
#else
    (void) W; (void) Xq; (void) Xd; (void) ids; (void) Y;
    (void) M; (void) n_exp; (void) n_ids; (void) n_tok;
    (void) w_nb2; (void) y_s1; (void) y_s2; (void) ids_stride;
#endif
}

} // namespace nmxf4

bool ggml_cuda_nano_mxfp4_up_preq_try(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        const ggml_tensor * ids,
        ggml_tensor * dst,
        bool multi_tok) {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    (void) ctx; (void) src0; (void) src1; (void) ids; (void) dst; (void) multi_tok;
    return false;
#else
    if (!nmxf4::up_preq_enabled()) {
        return false;
    }
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (!GGML_CUDA_CC_IS_NVIDIA(cc) || cc < GGML_CUDA_CC_AMPERE) {
        return false;
    }
    if (!src0 || !src1 || !ids || !dst ||
            src0->type != GGML_TYPE_MXFP4 || src1->type != GGML_TYPE_F32 ||
            ids->type != GGML_TYPE_I32 || dst->type != GGML_TYPE_F32) {
        return false;
    }
    if (!ggml_is_contiguous(src0) || !ggml_is_contiguous(dst) ||
            src1->nb[0] != sizeof(float) || ids->nb[0] != sizeof(int32_t) ||
            src0->ne[3] != 1 || src1->ne[3] != 1 || ids->ne[2] != 1 || ids->ne[3] != 1 || dst->ne[3] != 1) {
        return false;
    }
    const int K     = (int) src0->ne[0];
    const int M     = (int) src0->ne[1];
    const int n_exp = (int) src0->ne[2];
    const int n_ids = (int) ids->ne[0];
    const int n_tok = (int) ids->ne[1];
    const int ne11  = (int) src1->ne[1];
    if (K != 768 || M <= 0 || (M & 1) != 0 || n_exp <= 0 ||
            n_ids <= 0 || n_tok <= 0 || n_tok > nmxf4::MAX_TOK || ne11 != 1 ||
            (int64_t) n_ids * (int64_t) n_tok > nmxf4::MAX_ROUTES) {
        return false;
    }

    const int64_t w_nb2      = (int64_t) src0->nb[2];
    const int64_t x_s2       = (int64_t) (src1->nb[2] / sizeof(float));
    const int64_t y_s1       = (int64_t) (dst->nb[1] / sizeof(float));
    const int64_t y_s2       = (int64_t) (dst->nb[2] / sizeof(float));
    const int     ids_stride = (int) (ids->nb[1] / sizeof(int32_t));
    const int     n_routes   = n_ids * n_tok;
    cudaStream_t  stream     = ctx.stream();

    // Allocate tiny pre-quantized scratch (<= 6.5 KB for n_tok <= 8)
    ggml_cuda_pool_alloc<int8_t> qa(ctx.pool(), (size_t) n_tok * nmxf4::NB_768 * nmxf4::QK);
    ggml_cuda_pool_alloc<half>   da(ctx.pool(), (size_t) n_tok * nmxf4::NB_768);

    nmxf4::k_nano_mxfp4_preq_768<<<(unsigned) n_tok, 128, 0, stream>>>(
        (const float *) src1->data, qa.get(), da.get(), n_tok, x_s2);

    const dim3 grid((unsigned) ((M + 31) / 32), (unsigned) n_routes);
    if (multi_tok) {
        static std::atomic<uint32_t> co{0};
        nmxf4::set_carveout_once(co, ctx.device, (const void *) nmxf4::k_nano_mxfp4_up_preq_tn<true>,
                                 (int) cudaSharedmemCarveoutMaxShared, stream);
        nmxf4::k_nano_mxfp4_up_preq_tn<true><<<grid, 128, 0, stream>>>(
            (const uint8_t *) src0->data, qa.get(), da.get(), (const int32_t *) ids->data, (float *) dst->data,
            M, n_exp, n_ids, n_tok, w_nb2, y_s1, y_s2, ids_stride);
    } else {
        static std::atomic<uint32_t> co{0};
        nmxf4::set_carveout_once(co, ctx.device, (const void *) nmxf4::k_nano_mxfp4_up_preq_tn<false>,
                                 (int) cudaSharedmemCarveoutMaxShared, stream);
        nmxf4::k_nano_mxfp4_up_preq_tn<false><<<grid, 128, 0, stream>>>(
            (const uint8_t *) src0->data, qa.get(), da.get(), (const int32_t *) ids->data, (float *) dst->data,
            M, n_exp, n_ids, n_tok, w_nb2, y_s1, y_s2, ids_stride);
    }
    CUDA_CHECK(cudaGetLastError());

    static std::atomic<bool> logged{false};
    if (!logged.exchange(true, std::memory_order_relaxed)) {
        GGML_LOG_INFO("nano-mxfp4-fast: pre-quantized zero-CTA-sync MXFP4 UP ENGAGED (M=%d K=%d n_ids=%d n_tok=%d multi=%d)\n",
                      M, K, n_ids, n_tok, (int) multi_tok);
    }
    return true;
#endif
}
