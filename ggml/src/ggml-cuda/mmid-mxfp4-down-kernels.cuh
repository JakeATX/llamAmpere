#pragma once

// Device primitives and CUDA kernels for LLAMA_NANO_MMID_DOWN (sm_86 large-K MXFP4 MUL_MAT_ID).
// Included by mmid-mxfp4-down.cu and standalone CUDA identity/perf harness tests/test-mmid-mxfp4-down-cuda.cu.

#include "mmid-mxfp4-down-common.h"
#include "common.cuh"

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

namespace mmid_mxfp4_down {

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800

static __device__ __forceinline__ uint64_t l2_evict_first() {
    uint64_t p;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
    return p;
}

static __device__ __forceinline__ void cp_async_cg16(uint32_t sm_addr, const void * src_gmem) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
        :: "r"(sm_addr), "l"(src_gmem) : "memory");
}

static __device__ __forceinline__ void cp_async_cg16_ef(
        uint32_t sm_addr, const void * src_gmem, uint64_t policy) {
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

static __device__ __forceinline__ void warpsync_all() {
    asm volatile("bar.warp.sync 0xffffffff;" ::: "memory");
}

static __device__ __forceinline__ int2 decode_interleaved(uint32_t q4) {
    const uint32_t sel = 0x32103210u | ((q4 & 0x88888888u) >> 1);
    const uint32_t l0  = __byte_perm(MMID_MXFP4_DOWN_LUT_W0, MMID_MXFP4_DOWN_LUT_W1, q4);
    const uint32_t h0  = __byte_perm(MMID_MXFP4_DOWN_LUT_W2, MMID_MXFP4_DOWN_LUT_W3, q4);
    const uint32_t l1  = __byte_perm(MMID_MXFP4_DOWN_LUT_W0, MMID_MXFP4_DOWN_LUT_W1, q4 >> 16);
    const uint32_t h1  = __byte_perm(MMID_MXFP4_DOWN_LUT_W2, MMID_MXFP4_DOWN_LUT_W3, q4 >> 16);
    return make_int2((int) __byte_perm(l0, h0, sel), (int) __byte_perm(l1, h1, sel >> 16));
}

// Branchless 4B-aligned SMEM extraction of half of a 17-byte block_mxfp4.
// Strictly in-bounds within [0, cblks * 17) for cblks in {16, 32}.
static __device__ __forceinline__ void extract_half(
        const uint32_t * __restrict__ sb_u32, int local_blk, int half_idx,
        uint8_t & e_out, uint32_t & q4_0_out, uint32_t & q4_1_out) {
    const int off_b = local_blk * MMID_MXFP4_DOWN_BLK_BYTES;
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

// Warp-coalesced 16B async copy of 16 or 32 MXFP4 blocks (272 B = 17x16B or 544 B = 34x16B).
// Uses L2::evict_first on the final pass of an expert (streams weights without polluting L2);
// uses normal L2 caching when another pass over the same expert will follow immediately.
static __device__ __forceinline__ void warp_cp_row(
        uint32_t sm_base, const uint8_t * __restrict__ gsrc, int nbytes, int lane, bool evict_first, uint64_t l2_pol) {
    const int off0 = lane * 16;
    if (off0 < nbytes) {
        if (evict_first) {
            cp_async_cg16_ef(sm_base + (uint32_t) off0, gsrc + off0, l2_pol);
        } else {
            cp_async_cg16(sm_base + (uint32_t) off0, gsrc + off0);
        }
    }
    const int off1 = (lane + 32) * 16;
    if (off1 < nbytes) {
        if (evict_first) {
            cp_async_cg16_ef(sm_base + (uint32_t) off1, gsrc + off1, l2_pol);
        } else {
            cp_async_cg16(sm_base + (uint32_t) off1, gsrc + off1);
        }
    }
}

template <int NC>
static __device__ __forceinline__ void eval_group(
        const uint8_t * __restrict__ w_rowA,
        bool has_B,
        bool evict_first,
        const int8_t * __restrict__ q8_qs,
        const half   * __restrict__ q8_d,
        float        * __restrict__ Y,
        const int    * __restrict__ s_routes,
        uint8_t (&s_w_warp)[2][2][32 * MMID_MXFP4_DOWN_BLK_BYTES],
        int done, int nb, int row_bytes, int g_rowA, int g_rowB,
        int n_ids, int ne11, int64_t y_s1, int64_t y_s2,
        int lane) {
    constexpr int K_CHUNK = 32;
    constexpr uint32_t W_STR_U = 32u * (uint32_t) MMID_MXFP4_DOWN_BLK_BYTES; // 544 B
    const int b_lo     = lane >> 1; // 0..15
    const int half_idx = lane & 1;  // 0 or 1

    // Compact 32-bit block offsets (xvec * nb <= 128 * 512 = 65536) save 20 regs/thread vs 64-bit ptrs.
    int x_blk_off[NC];
#pragma unroll
    for (int j = 0; j < NC; ++j) {
        const int rt   = s_routes[done + j];
        const int xvec = (ne11 == 1) ? (rt / n_ids) : rt;
        x_blk_off[j]   = xvec * nb;
    }

    float accA[NC];
    float accB[NC];
#pragma unroll
    for (int j = 0; j < NC; ++j) {
        accA[j] = 0.0f;
        accB[j] = 0.0f;
    }

    const uint32_t sm_base = static_cast<uint32_t>(__cvta_generic_to_shared(&s_w_warp[0][0][0]));

    auto issue_pair = [&](int k_off, int stage) {
        const uint64_t l2_pol = l2_evict_first();
        const int cblks  = min(K_CHUNK, nb - k_off);
        const int nbytes = cblks * MMID_MXFP4_DOWN_BLK_BYTES; // 272 or 544
        const int64_t boff = (int64_t) k_off * MMID_MXFP4_DOWN_BLK_BYTES;
        const uint32_t sm_a = sm_base + (uint32_t) stage * (2u * W_STR_U);
        warp_cp_row(sm_a, w_rowA + boff, nbytes, lane, evict_first, l2_pol);
        if (has_B) {
            warp_cp_row(sm_a + W_STR_U, w_rowA + row_bytes + boff, nbytes, lane, evict_first, l2_pol);
        }
        cp_async_commit();
    };

    // Prologue: issue first (rowA, rowB) 32-block strip pair into stage 0
    issue_pair(0, 0);

    for (int k0 = 0; k0 < nb; k0 += K_CHUNK) {
        const int cur   = (k0 >> 5) & 1;
        const int cblks = min(K_CHUNK, nb - k0);

        if (k0 + K_CHUNK < nb) {
            issue_pair(k0 + K_CHUNK, cur ^ 1);
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        warpsync_all();

        const uint32_t * sbA = reinterpret_cast<const uint32_t *>(&s_w_warp[cur][0][0]);
        const uint32_t * sbB = reinterpret_cast<const uint32_t *>(&s_w_warp[cur][1][0]);

        auto eval_sub16 = [&](int local_blk) {
            const int g_blk = k0 + local_blk;
            if constexpr (NC == 1) {
                const int   bidx = x_blk_off[0] + g_blk;
                const int4  x4   = __ldg(reinterpret_cast<const int4 *>(q8_qs + (int64_t) bidx * 32 + half_idx * 16));
                const float xd   = __half2float(__ldg(q8_d + bidx));
                {
                    uint8_t e; uint32_t q0, q1;
                    extract_half(sbA, local_blk, half_idx, e, q0, q1);
                    const int2 v0 = decode_interleaved(q0);
                    const int2 v1 = decode_interleaved(q1);
                    int sumi = ggml_cuda_dp4a(v0.x, x4.x, 0);
                    sumi     = ggml_cuda_dp4a(v0.y, x4.y, sumi);
                    sumi     = ggml_cuda_dp4a(v1.x, x4.z, sumi);
                    sumi     = ggml_cuda_dp4a(v1.y, x4.w, sumi);
                    const float d = (ggml_cuda_e8m0_to_fp32(e) * 0.5f) * xd;
                    accA[0] = __fmaf_rn(d, (float) sumi, accA[0]);
                }
                if (has_B) {
                    uint8_t e; uint32_t q0, q1;
                    extract_half(sbB, local_blk, half_idx, e, q0, q1);
                    const int2 v0 = decode_interleaved(q0);
                    const int2 v1 = decode_interleaved(q1);
                    int sumi = ggml_cuda_dp4a(v0.x, x4.x, 0);
                    sumi     = ggml_cuda_dp4a(v0.y, x4.y, sumi);
                    sumi     = ggml_cuda_dp4a(v1.x, x4.z, sumi);
                    sumi     = ggml_cuda_dp4a(v1.y, x4.w, sumi);
                    const float d = (ggml_cuda_e8m0_to_fp32(e) * 0.5f) * xd;
                    accB[0] = __fmaf_rn(d, (float) sumi, accB[0]);
                }
            } else {
                {
                    uint8_t e; uint32_t q0, q1;
                    extract_half(sbA, local_blk, half_idx, e, q0, q1);
                    const int2  v0 = decode_interleaved(q0);
                    const int2  v1 = decode_interleaved(q1);
                    const float de = ggml_cuda_e8m0_to_fp32(e) * 0.5f;
#pragma unroll
                    for (int j = 0; j < NC; ++j) {
                        const int   bidx = x_blk_off[j] + g_blk;
                        const int4  x4   = __ldg(reinterpret_cast<const int4 *>(q8_qs + (int64_t) bidx * 32 + half_idx * 16));
                        const float xd   = __half2float(__ldg(q8_d + bidx));
                        int sumi = ggml_cuda_dp4a(v0.x, x4.x, 0);
                        sumi     = ggml_cuda_dp4a(v0.y, x4.y, sumi);
                        sumi     = ggml_cuda_dp4a(v1.x, x4.z, sumi);
                        sumi     = ggml_cuda_dp4a(v1.y, x4.w, sumi);
                        accA[j] = __fmaf_rn(de * xd, (float) sumi, accA[j]);
                    }
                }
                if (has_B) {
                    uint8_t e; uint32_t q0, q1;
                    extract_half(sbB, local_blk, half_idx, e, q0, q1);
                    const int2  v0 = decode_interleaved(q0);
                    const int2  v1 = decode_interleaved(q1);
                    const float de = ggml_cuda_e8m0_to_fp32(e) * 0.5f;
#pragma unroll
                    for (int j = 0; j < NC; ++j) {
                        const int   bidx = x_blk_off[j] + g_blk;
                        const int4  x4   = __ldg(reinterpret_cast<const int4 *>(q8_qs + (int64_t) bidx * 32 + half_idx * 16));
                        const float xd   = __half2float(__ldg(q8_d + bidx));
                        int sumi = ggml_cuda_dp4a(v0.x, x4.x, 0);
                        sumi     = ggml_cuda_dp4a(v0.y, x4.y, sumi);
                        sumi     = ggml_cuda_dp4a(v1.x, x4.z, sumi);
                        sumi     = ggml_cuda_dp4a(v1.y, x4.w, sumi);
                        accB[j] = __fmaf_rn(de * xd, (float) sumi, accB[j]);
                    }
                }
            }
        };

        eval_sub16(b_lo);
        if (cblks > 16) {
            eval_sub16(16 + b_lo);
        }

        if (k0 + 2 * K_CHUNK < nb) {
            warpsync_all();
        }
    }

#pragma unroll
    for (int j = 0; j < NC; ++j) {
        const float sA = warp_reduce_sum<32>(accA[j]);
        const float sB = has_B ? warp_reduce_sum<32>(accB[j]) : 0.0f;
        if (lane == 0) {
            const int rt     = s_routes[done + j];
            const int rs     = rt % n_ids;
            const int rt_tok = rt / n_ids;
            const int64_t y_off = (int64_t) rt_tok * y_s2 + (int64_t) rs * y_s1;
            Y[y_off + g_rowA] = sA;
            if (has_B) {
                Y[y_off + g_rowB] = sB;
            }
        }
    }
}

#endif // __CUDA_ARCH__ >= 800

// Launch 1: Active-only 1-shot swizzled SoA Q8_1 activation quantizer.
static __global__ void __launch_bounds__(256, 4)
k_quant_q8_1(
        const float   * __restrict__ X,
        const int32_t * __restrict__ ids,
        int8_t        * __restrict__ q8_qs,
        half          * __restrict__ q8_d,
        int nb, int n_exp, int n_ids, int ne11,
        int64_t x_s1, int64_t x_s2, int ids_stride) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int xvec = (int) blockIdx.y;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int blk  = (int) blockIdx.x * 8 + warp;
    if (blk >= nb) {
        return;
    }

    const float * x_row = nullptr;
    if (ne11 == 1) {
        x_row = X + (int64_t) xvec * x_s2;
    } else {
        const bool ids_contig = (ids_stride == n_ids);
        const int32_t eid = read_exp(ids, xvec, n_ids, ids_stride, ids_contig);
        if (eid < 0 || eid >= n_exp) {
            return;
        }
        const int rs = xvec % n_ids;
        const int rt = xvec / n_ids;
        x_row = X + (int64_t) rt * x_s2 + (int64_t) rs * x_s1;
    }

    const float xi = __ldg(x_row + (int64_t) blk * 32 + lane);
    float amax = fabsf(xi);
    amax = warp_reduce_max<32>(amax);
    const float  d = amax / 127.0f;
    const int8_t q = (amax == 0.0f) ? (int8_t) 0 : (int8_t) roundf(xi / d);

    const uint32_t q_u8      = (uint32_t) (uint8_t) q;
    const uint32_t q_hi      = __shfl_xor_sync(0xffffffffu, q_u8, 16);
    const uint32_t pair      = q_u8 | (q_hi << 8);
    const uint32_t pair_next = __shfl_down_sync(0xffffffffu, pair, 1);
    const uint32_t word      = pair | (pair_next << 16);
    if ((lane & 17) == 0) {
        uint32_t * dst_u32 = reinterpret_cast<uint32_t *>(q8_qs + ((int64_t) xvec * nb + blk) * 32);
        dst_u32[lane >> 1] = word;
    }
    if (lane == 0) {
        q8_d[(int64_t) xvec * nb + blk] = __float2half_rn(d);
    }
#else
    (void) X; (void) ids; (void) q8_qs; (void) q8_d;
    (void) nb; (void) n_exp; (void) n_ids; (void) ne11;
    (void) x_s1; (void) x_s2; (void) ids_stride;
#endif
}

// Launch 2: Deduplicated double-buffered cp.async.cg.16 MXFP4 large-K GEMV.
template <int MAX_FC>
__global__ void __launch_bounds__(128, MAX_FC <= 2 ? 8 : 6)
k_gemv(
        const uint8_t * __restrict__ W,
        const int8_t  * __restrict__ q8_qs,
        const half    * __restrict__ q8_d,
        const int32_t * __restrict__ ids,
        float         * __restrict__ Y,
        int M, int nb, int n_exp, int n_ids, int n_tok, int ne11,
        int64_t w_nb2, int64_t y_s1, int64_t y_s2, int ids_stride) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int NWARPS = 4;
    constexpr int R_CTA  = 8;
    constexpr int W_STR  = 32 * MMID_MXFP4_DOWN_BLK_BYTES; // 544 B = 34 x 16B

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
    const int32_t eid = read_exp(ids, r0, n_ids, ids_stride, ids_contig);

    if (eid < 0 || eid >= n_exp) {
        if (tid < R_CTA && (row0 + tid) < M) {
            const int s0 = r0 % n_ids;
            const int t0 = r0 / n_ids;
            Y[(int64_t) t0 * y_s2 + (int64_t) s0 * y_s1 + row0 + tid] = 0.0f;
        }
        return;
    }

    if (!is_route_leader(ids, r0, eid, n_ids, ids_stride, ids_contig, lane)) {
        return;
    }

    __shared__ __align__(16) uint8_t s_w[NWARPS][2][2][W_STR]; // 8,704 B
    __shared__               int     s_routes[MMID_MXFP4_DOWN_MAX_ROUTES];
    __shared__               int     s_total_m;

    if (warp == 0) {
        const int cnt = collect_matching_routes(
            ids, r0, n_routes, eid, n_ids, ids_stride, ids_contig, lane, s_routes);
        if (lane == 0) {
            s_total_m = cnt;
        }
    }
    __syncthreads();

    const int g_rowA = row0 + warp * 2;
    if (g_rowA >= M) {
        return;
    }
    const int  g_rowB    = g_rowA + 1;
    const bool has_B     = (g_rowB < M);
    const int  total_m   = s_total_m;
    const int  row_bytes = nb * MMID_MXFP4_DOWN_BLK_BYTES;
    const uint8_t * w_rowA = W + (int64_t) eid * w_nb2 + (int64_t) g_rowA * row_bytes;

    for (int done = 0; done < total_m; done += MAX_FC) {
        const int  nc          = min(MAX_FC, total_m - done);
        const bool evict_first = (done + MAX_FC >= total_m);
        if (nc == 1) {
            eval_group<1>(
                w_rowA, has_B, evict_first, q8_qs, q8_d, Y, s_routes, s_w[warp],
                done, nb, row_bytes, g_rowA, g_rowB, n_ids, ne11, y_s1, y_s2, lane);
        } else if constexpr (MAX_FC >= 2) {
            if (nc == 2) {
                eval_group<2>(
                    w_rowA, has_B, evict_first, q8_qs, q8_d, Y, s_routes, s_w[warp],
                    done, nb, row_bytes, g_rowA, g_rowB, n_ids, ne11, y_s1, y_s2, lane);
            } else if constexpr (MAX_FC >= 3) {
                if (nc == 3) {
                    eval_group<3>(
                        w_rowA, has_B, evict_first, q8_qs, q8_d, Y, s_routes, s_w[warp],
                        done, nb, row_bytes, g_rowA, g_rowB, n_ids, ne11, y_s1, y_s2, lane);
                } else if constexpr (MAX_FC >= 4) {
                    eval_group<4>(
                        w_rowA, has_B, evict_first, q8_qs, q8_d, Y, s_routes, s_w[warp],
                        done, nb, row_bytes, g_rowA, g_rowB, n_ids, ne11, y_s1, y_s2, lane);
                }
            }
        }
        if (!evict_first) {
            warpsync_all();
        }
    }
#else
    (void) W; (void) q8_qs; (void) q8_d; (void) ids; (void) Y;
    (void) M; (void) nb; (void) n_exp; (void) n_ids; (void) n_tok; (void) ne11;
    (void) w_nb2; (void) y_s1; (void) y_s2; (void) ids_stride;
#endif
}

} // namespace mmid_mxfp4_down

#endif // !GGML_USE_HIP && !GGML_USE_MUSA
