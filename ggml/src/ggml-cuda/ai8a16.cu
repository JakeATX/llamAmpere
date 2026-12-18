#include "ai8a16.cuh"
#include "ai8-coop128.cuh"
#include "ai8h-common.cuh"
#include "path-log.cuh"
#include "unary.cuh"
#include "ggml-backend-impl.h"

#include <atomic>
#include <cstdlib>
#include <type_traits>

namespace {

static std::atomic<uint64_t> g_ai8h_a16_fire[5] = { {0}, {0}, {0}, {0}, {0} }; // 0=dense, 1=id, 2=ref, 3=group, 4=swiglu

static inline bool a16_env_on(const char * name, bool default_on) {
    const char * v = std::getenv(name);
    if (!v || !*v) return default_on;
    return std::atoi(v) != 0;
}

static inline int a16_clamp_t(const char * v) {
    const int n = std::atoi(v);
    return (n < 1) ? 1 : (n > 8 ? 8 : n);
}

static inline int a16_env_dense_max_t() {
    if (const char * v = std::getenv("GGML_CUDA_AI8H_A16_DENSE_MAXT"); v && *v) {
        return a16_clamp_t(v);
    }
    if (const char * v = std::getenv("GGML_CUDA_AI8H_A16_MAXT"); v && *v) {
        return a16_clamp_t(v);
    }
    return 1; // Dense T>=2 routes straight to coop128 TILE_32x16 IMMA Tensor Cores
}

static inline int a16_env_id_max_t() {
    if (const char * v = std::getenv("GGML_CUDA_AI8H_A16_ID_MAXT"); v && *v) {
        return a16_clamp_t(v);
    }
    if (const char * v = std::getenv("GGML_CUDA_AI8H_A16_MAXT"); v && *v) {
        return a16_clamp_t(v);
    }
    return 8; // MoE T=1..8 uses ballot-dedup inline AI8A16_ID
}

// Zero-SMEM coalesced LDG.128 decode kernel for GGML_TYPE_AI8H.
// Each thread owns RW rows (RW=4: full 16-row slab per CTA; RW=2: half-slab = 8 rows per CTA)
// and one k16 chunk (k16 = lane >> 2 in 0..7) covering all 128 elements of a unit in parallel:
//   - Lanes 0..3 load q[0][r..r+3] = 64 B contiguous (2 L2 sectors, 100% coalesced)
//   - All 32 lanes together load 512 B per LDG.128, issuing RW LDG.128 back-to-back per unit
//   - Each float4 activation load is reused across all RW rows (4x reuse at RW=4)
//   - KW warps per CTA split n_units along K for full SM saturation on small/medium M
template <int RW, int KW, int T>
__global__ void __launch_bounds__(32 * KW, (KW == 4 && T == 1) ? 8 : 4)
k_ai8a16_dense(
        const void *  __restrict__ w_data,
        const float * __restrict__ x_rot,
        float *       __restrict__ y_out,
        int M,
        int K) {
    static_assert(RW == 2 || RW == 4, "RW must be 2 or 4");
    static_assert(KW == 1 || KW == 2 || KW == 4, "KW must be 1, 2, or 4");
    constexpr int ROWS_PER_CTA = RW * 4;

    const int slab_g = (RW == 4) ? (int) blockIdx.x : ((int) blockIdx.x >> 1);
    const int r_base = (RW == 4) ? 0 : (((int) blockIdx.x & 1) * 8);
    if (slab_g * 16 + r_base >= M) {
        return;
    }

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r_in = lane & 3;
    const int k16  = lane >> 2; // 0..7

    const int n_units = K >> 7;
    const size_t slab_bytes = (size_t) n_units * AI8H_UNIT_BYTES;
    const uint8_t * slab_ptr = (const uint8_t *) w_data + (size_t) slab_g * slab_bytes;

    float acc[RW][T];
#pragma unroll
    for (int r = 0; r < RW; ++r) {
#pragma unroll
        for (int t = 0; t < T; ++t) {
            acc[r][t] = 0.0f;
        }
    }

    constexpr int UNROLL_U = (T <= 4) ? 2 : 1;
#pragma unroll UNROLL_U
    for (int u = warp; u < n_units; u += KW) {
        const uint8_t * unit = slab_ptr + (size_t) u * AI8H_UNIT_BYTES;

        const int sh = 16 + ((k16 >> 1) << 2);
        float d[RW];
#pragma unroll
        for (int r = 0; r < RW; ++r) {
            d[r] = ai8h_decode_d_mul_m(__ldg(((const uint32_t *) unit) + (r_base + r * 4 + r_in)), sh);
        }

        uint4 wq[RW];
        const uint8_t * q_k16 = unit + AI8H_SCALE_BYTES + (size_t) k16 * 256;
#pragma unroll
        for (int r = 0; r < RW; ++r) {
            wq[r] = __ldg((const uint4 *) (q_k16 + (size_t) (r_base + r * 4 + r_in) * 16));
        }

        const float * xp_u = x_rot + (size_t) (u * 128 + k16 * 16);
        constexpr int UNROLL_P = (T <= 6) ? 4 : 1;
#pragma unroll UNROLL_P
        for (int p = 0; p < 4; ++p) {
            float4 xf[T];
#pragma unroll
            for (int t = 0; t < T; ++t) {
                xf[t] = __ldg((const float4 *) (xp_u + p * 4 + (size_t) t * K));
            }
#pragma unroll
            for (int r = 0; r < RW; ++r) {
                const uint32_t qw = (p == 0) ? wq[r].x : (p == 1) ? wq[r].y : (p == 2) ? wq[r].z : wq[r].w;
                float wf[4];
                ai8h_cvt4(qw, wf);
#pragma unroll
                for (int t = 0; t < T; ++t) {
                    float dot = wf[0] * xf[t].x;
                    dot = fmaf(wf[1], xf[t].y, dot);
                    dot = fmaf(wf[2], xf[t].z, dot);
                    dot = fmaf(wf[3], xf[t].w, dot);
                    acc[r][t] = fmaf(d[r], dot, acc[r][t]);
                }
            }
        }
    }

    // Apply 1/16 sub-scale factor once after K-loop and reduce across k16 = 0..7 (lanes strided by 4, 8, 16)
#pragma unroll
    for (int r = 0; r < RW; ++r) {
#pragma unroll
        for (int t = 0; t < T; ++t) {
            float s = acc[r][t] * 0.0625f;
            s += __shfl_xor_sync(0xffffffffu, s, 4);
            s += __shfl_xor_sync(0xffffffffu, s, 8);
            s += __shfl_xor_sync(0xffffffffu, s, 16);
            acc[r][t] = s;
        }
    }

    if constexpr (KW == 1) {
        if (k16 == 0) {
#pragma unroll
            for (int r = 0; r < RW; ++r) {
                const int row_out = slab_g * 16 + r_base + r * 4 + r_in;
                if (row_out < M) {
#pragma unroll
                    for (int t = 0; t < T; ++t) {
                        y_out[(size_t) t * M + row_out] = acc[r][t];
                    }
                }
            }
        }
    } else {
        __shared__ float red[KW][ROWS_PER_CTA][T];
        if (k16 == 0) {
#pragma unroll
            for (int r = 0; r < RW; ++r) {
#pragma unroll
                for (int t = 0; t < T; ++t) {
                    red[warp][r * 4 + r_in][t] = acc[r][t];
                }
            }
        }
        __syncthreads();
        if (warp == 0) {
            for (int idx = lane; idx < ROWS_PER_CTA * T; idx += 32) {
                const int rr = idx / T;
                const int tt = idx % T;
                const int row_out = slab_g * 16 + r_base + rr;
                if (row_out < M) {
                    float sum = red[0][rr][tt];
#pragma unroll
                    for (int w = 1; w < KW; ++w) {
                        sum += red[w][rr][tt];
                    }
                    y_out[(size_t) tt * M + row_out] = sum;
                }
            }
        }
    }
}

// Huge-M dense decode (e.g. lm_head 248320x2304): W_CTA=4 independent warps/CTA,
// each warp owns 1 full 16-row slab (RW=4) or half-slab (RW=2), ZERO SMEM, ZERO __syncthreads().
// Avoids the SM 8.6 16-CTA/SM hardware cap so occupancy reaches 32-48 warps/SM.
template <int RW, int W_CTA, int T>
__global__ void __launch_bounds__(32 * W_CTA, (T == 1) ? 8 : 4)
k_ai8a16_dense_multi(
        const void *  __restrict__ w_data,
        const float * __restrict__ x_rot,
        float *       __restrict__ y_out,
        int M,
        int K) {
    static_assert(RW == 2 || RW == 4, "RW must be 2 or 4");
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int unit_id = (int) blockIdx.x * W_CTA + warp;
    const int slab_g  = (RW == 4) ? unit_id : (unit_id >> 1);
    const int r_base  = (RW == 4) ? 0 : ((unit_id & 1) * 8);
    if (slab_g * 16 + r_base >= M) {
        return;
    }

    const int r_in = lane & 3;
    const int k16  = lane >> 2;
    const int n_units = K >> 7;
    const size_t slab_bytes = (size_t) n_units * AI8H_UNIT_BYTES;
    const uint8_t * slab_ptr = (const uint8_t *) w_data + (size_t) slab_g * slab_bytes;

    float acc[RW][T];
#pragma unroll
    for (int r = 0; r < RW; ++r) {
#pragma unroll
        for (int t = 0; t < T; ++t) {
            acc[r][t] = 0.0f;
        }
    }

    constexpr int UNROLL_U = (T <= 4) ? 2 : 1;
#pragma unroll UNROLL_U
    for (int u = 0; u < n_units; ++u) {
        const uint8_t * unit = slab_ptr + (size_t) u * AI8H_UNIT_BYTES;

        const int sh = 16 + ((k16 >> 1) << 2);
        float d[RW];
#pragma unroll
        for (int r = 0; r < RW; ++r) {
            d[r] = ai8h_decode_d_mul_m(__ldg(((const uint32_t *) unit) + (r_base + r * 4 + r_in)), sh);
        }

        uint4 wq[RW];
        const uint8_t * q_k16 = unit + AI8H_SCALE_BYTES + (size_t) k16 * 256;
#pragma unroll
        for (int r = 0; r < RW; ++r) {
            wq[r] = __ldg((const uint4 *) (q_k16 + (size_t) (r_base + r * 4 + r_in) * 16));
        }

        const float * xp_u = x_rot + (size_t) (u * 128 + k16 * 16);
        constexpr int UNROLL_P = (T <= 6) ? 4 : 1;
#pragma unroll UNROLL_P
        for (int p = 0; p < 4; ++p) {
            float4 xf[T];
#pragma unroll
            for (int t = 0; t < T; ++t) {
                xf[t] = __ldg((const float4 *) (xp_u + p * 4 + (size_t) t * K));
            }
#pragma unroll
            for (int r = 0; r < RW; ++r) {
                const uint32_t qw = (p == 0) ? wq[r].x : (p == 1) ? wq[r].y : (p == 2) ? wq[r].z : wq[r].w;
                float wf[4];
                ai8h_cvt4(qw, wf);
#pragma unroll
                for (int t = 0; t < T; ++t) {
                    float dot = wf[0] * xf[t].x;
                    dot = fmaf(wf[1], xf[t].y, dot);
                    dot = fmaf(wf[2], xf[t].z, dot);
                    dot = fmaf(wf[3], xf[t].w, dot);
                    acc[r][t] = fmaf(d[r], dot, acc[r][t]);
                }
            }
        }
    }

#pragma unroll
    for (int r = 0; r < RW; ++r) {
#pragma unroll
        for (int t = 0; t < T; ++t) {
            float s = acc[r][t] * 0.0625f;
            s += __shfl_xor_sync(0xffffffffu, s, 4);
            s += __shfl_xor_sync(0xffffffffu, s, 8);
            s += __shfl_xor_sync(0xffffffffu, s, 16);
            if (k16 == 0) {
                const int row_out = slab_g * 16 + r_base + r * 4 + r_in;
                if (row_out < M) {
                    y_out[(size_t) t * M + row_out] = s;
                }
            }
        }
    }
}

template <int BATCH>
static __device__ __forceinline__ void ai8a16_id_slab_batch(
        const uint8_t * slab_ptr,
        const float * x_rot,
        const int * s_act,
        float * y_out,
        const int64_t * s_y,
        int done,
        int cnt,
        int lane,
        int n_units,
        int K,
        int slab_g,
        int M) {
    const int r_in = lane & 3;
    const int k16  = lane >> 2;

    int act_col[BATCH];
#pragma unroll
    for (int b = 0; b < BATCH; ++b) {
        act_col[b] = s_act[done + (b < cnt ? b : 0)];
    }

    float acc[4][BATCH];
#pragma unroll
    for (int r = 0; r < 4; ++r) {
#pragma unroll
        for (int b = 0; b < BATCH; ++b) {
            acc[r][b] = 0.0f;
        }
    }

#pragma unroll 1
    for (int u = 0; u < n_units; ++u) {
        const uint8_t * unit = slab_ptr + (size_t) u * AI8H_UNIT_BYTES;

        const int sh = 16 + ((k16 >> 1) << 2);
        float d[4];
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            d[r] = ai8h_decode_d_mul_m(__ldg(((const uint32_t *) unit) + (r * 4 + r_in)), sh);
        }

        uint4 wq[4];
        const uint8_t * q_k16 = unit + AI8H_SCALE_BYTES + (size_t) k16 * 256;
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            wq[r] = __ldg((const uint4 *) (q_k16 + (size_t) (r * 4 + r_in) * 16));
        }

        const int x_base = u * 128 + k16 * 16;
        constexpr int UNROLL_P = (BATCH <= 2) ? 4 : 1;
#pragma unroll UNROLL_P
        for (int p = 0; p < 4; ++p) {
            float4 xf[BATCH];
#pragma unroll
            for (int b = 0; b < BATCH; ++b) {
                xf[b] = __ldg((const float4 *) (x_rot + (size_t) act_col[b] * K + x_base + p * 4));
            }
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const uint32_t qw = (p == 0) ? wq[r].x : (p == 1) ? wq[r].y : (p == 2) ? wq[r].z : wq[r].w;
                float wf[4];
                ai8h_cvt4(qw, wf);
#pragma unroll
                for (int b = 0; b < BATCH; ++b) {
                    float dot = wf[0] * xf[b].x;
                    dot = fmaf(wf[1], xf[b].y, dot);
                    dot = fmaf(wf[2], xf[b].z, dot);
                    dot = fmaf(wf[3], xf[b].w, dot);
                    acc[r][b] = fmaf(d[r], dot, acc[r][b]);
                }
            }
        }
    }

#pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int row_out = slab_g * 16 + r * 4 + r_in;
#pragma unroll
        for (int b = 0; b < BATCH; ++b) {
            float s = acc[r][b] * 0.0625f;
            s += __shfl_xor_sync(0xffffffffu, s, 4);
            s += __shfl_xor_sync(0xffffffffu, s, 8);
            s += __shfl_xor_sync(0xffffffffu, s, 16);
            if (k16 == 0 && b < cnt && row_out < M) {
                y_out[s_y[done + b] + row_out] = s;
            }
        }
    }
}

template <int WARPS>
__global__ void __launch_bounds__(32 * WARPS, WARPS <= 2 ? 10 : 5)
k_ai8a16_id(
        const void *  __restrict__ w_base,
        const float * __restrict__ x_rot,
        const char *  __restrict__ ids,
        float *       __restrict__ y_out,
        int M,
        int K,
        int n_exp,
        int n_ids,
        int n_tok,
        int ne11,
        int64_t w_exp_stride_bytes,
        int64_t ids_nb0,
        int64_t ids_nb1,
        int64_t y_nb1_f32,
        int64_t y_nb2_f32) {
    constexpr int MAX_MATCH = 64;
    __shared__ int s_act[MAX_MATCH];
    __shared__ int64_t s_y[MAX_MATCH];
    __shared__ int s_cnt;

    const int tid    = threadIdx.x;
    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    const int slab_g = blockIdx.x * WARPS + warp;
    const int r0     = blockIdx.y;
    const int n_routes = n_ids * n_tok;

    if (r0 >= n_routes) {
        return;
    }

    const int s0 = r0 % n_ids;
    const int t0 = r0 / n_ids;
    const int32_t exp = *(const int32_t *) (ids + (int64_t) s0 * ids_nb0 + (int64_t) t0 * ids_nb1);

    // Invalid / masked expert slot (-1): zero outputs for this route directly and return.
    if (exp < 0 || exp >= n_exp) {
        const int r = lane & 15;
        const int h = lane >> 4;
        const int row_out = slab_g * 16 + r;
        if (row_out < M && h == 0) {
            y_out[(int64_t) s0 * y_nb1_f32 + (int64_t) t0 * y_nb2_f32 + row_out] = 0.0f;
        }
        return;
    }

    auto read_exp = [&](int route_idx) -> int32_t {
        const int ss = route_idx % n_ids;
        const int tt = route_idx / n_ids;
        return *(const int32_t *) (ids + (int64_t) ss * ids_nb0 + (int64_t) tt * ids_nb1);
    };

    // Ballot deduplication: only the first route hitting expert `exp` computes weights for all matching routes.
    for (int base = 0; base < r0; base += 32) {
        const int j = base + lane;
        const bool dup = (j < r0) && (read_exp(j) == exp);
        if (__any_sync(0xffffffffu, dup)) {
            return;
        }
    }

    const int n_units       = K >> 7;
    const size_t slab_bytes = (size_t) n_units * AI8H_UNIT_BYTES;
    const uint8_t * slab_ptr = (const uint8_t *) w_base + (size_t) exp * w_exp_stride_bytes + (size_t) slab_g * slab_bytes;
    const bool valid_slab   = (slab_g * 16) < M;

    // Process matching routes in chunks of up to MAX_MATCH (normally 1 pass since n_routes <= 64).
    for (int scan_base = r0; scan_base < n_routes; scan_base += MAX_MATCH) {
        if (tid == 0) {
            s_cnt = 0;
        }
        __syncthreads();

        if (warp == 0) {
            for (int off = 0; off < MAX_MATCH && (scan_base + off) < n_routes; off += 32) {
                const int j = scan_base + off + lane;
                const bool hit = (j < n_routes) && (j < scan_base + MAX_MATCH) && (read_exp(j) == exp);
                const uint32_t mask = __ballot_sync(0xffffffffu, hit);
                const int cnt_chunk = __popc(mask);
                if (hit) {
                    const int pos = s_cnt + __popc(mask & ((1u << lane) - 1u));
                    const int ss = j % n_ids;
                    const int tt = j / n_ids;
                    s_act[pos] = tt * ne11 + (ss % ne11);
                    s_y[pos]   = (int64_t) ss * y_nb1_f32 + (int64_t) tt * y_nb2_f32;
                }
                if (lane == 0) {
                    s_cnt += cnt_chunk;
                }
                __syncwarp();
            }
        }
        __syncthreads();

        if (valid_slab) {
            const int total_m = s_cnt;
            for (int done = 0; done < total_m; done += 4) {
                const int cnt = min(4, total_m - done);
                if (cnt == 1) {
                    ai8a16_id_slab_batch<1>(slab_ptr, x_rot, s_act, y_out, s_y, done, cnt, lane, n_units, K, slab_g, M);
                } else if (cnt == 2) {
                    ai8a16_id_slab_batch<2>(slab_ptr, x_rot, s_act, y_out, s_y, done, cnt, lane, n_units, K, slab_g, M);
                } else {
                    ai8a16_id_slab_batch<4>(slab_ptr, x_rot, s_act, y_out, s_y, done, cnt, lane, n_units, K, slab_g, M);
                }
            }
        }
        __syncthreads();
    }
}

// Baseline reference CUDA kernels (used when kill switches GGML_CUDA_AI8H_* are set to 0).
__global__ void k_ai8h_ref_dense(
        const void *  __restrict__ w_data,
        const float * __restrict__ x_rot,
        float *       __restrict__ y_out,
        int M,
        int K,
        int N) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    const int col = blockIdx.y;
    if (row >= M || col >= N) {
        return;
    }

    const int slab_g = row >> 4;
    const int r      = row & 15;
    const int n_units = K >> 7;
    const uint8_t * slab_ptr = (const uint8_t *) w_data + (size_t) slab_g * n_units * AI8H_UNIT_BYTES;
    const float * xp = x_rot + (size_t) col * K;

    float sum = 0.0f;
    for (int u = 0; u < n_units; ++u) {
        const uint8_t * unit = slab_ptr + (size_t) u * AI8H_UNIT_BYTES;
        const uint32_t ds = ((const uint32_t *) unit)[r];
        const float d_top = __half2float(__ushort_as_half((uint16_t) (ds & 0xFFFFu)));
        if (d_top == 0.0f) {
            continue;
        }
        for (int j = 0; j < 4; ++j) {
            const float d_sub = d_top * ((float) (((ds >> (16 + 4 * j)) & 0xFu) + 1u) * 0.0625f);
            float sacc = 0.0f;
            for (int sub = 0; sub < 2; ++sub) {
                const int k16 = j * 2 + sub;
                const int8_t * qp = (const int8_t *) (unit + AI8H_SCALE_BYTES + ((size_t) k16 * 16 + r) * 16);
                const float * xk  = xp + u * 128 + k16 * 16;
                for (int k_in = 0; k_in < 16; ++k_in) {
                    sacc += (float) qp[k_in] * xk[k_in];
                }
            }
            sum += d_sub * sacc;
        }
    }
    y_out[(size_t) col * M + row] = sum;
}

__global__ void k_ai8h_ref_id(
        const void *  __restrict__ w_base,
        const float * __restrict__ x_rot,
        const char *  __restrict__ ids,
        float *       __restrict__ y_out,
        int M,
        int K,
        int n_exp,
        int n_ids,
        int n_tok,
        int ne11,
        int64_t w_exp_stride_bytes,
        int64_t ids_nb0,
        int64_t ids_nb1,
        int64_t y_nb1_f32,
        int64_t y_nb2_f32) {
    const int row   = blockIdx.x * blockDim.x + threadIdx.x;
    const int route = blockIdx.y;
    if (row >= M || route >= n_ids * n_tok) {
        return;
    }

    const int s = route % n_ids;
    const int t = route / n_ids;
    const int32_t exp = *(const int32_t *) (ids + (int64_t) s * ids_nb0 + (int64_t) t * ids_nb1);
    float * yp = y_out + (int64_t) s * y_nb1_f32 + (int64_t) t * y_nb2_f32;
    if (exp < 0 || exp >= n_exp) {
        yp[row] = 0.0f;
        return;
    }

    const int slab_g  = row >> 4;
    const int r       = row & 15;
    const int n_units = K >> 7;
    const uint8_t * slab_ptr =
        (const uint8_t *) w_base + (size_t) exp * w_exp_stride_bytes + (size_t) slab_g * n_units * AI8H_UNIT_BYTES;
    const int act_col = t * ne11 + (s % ne11);
    const float * xp  = x_rot + (size_t) act_col * K;

    float sum = 0.0f;
    for (int u = 0; u < n_units; ++u) {
        const uint8_t * unit = slab_ptr + (size_t) u * AI8H_UNIT_BYTES;
        const uint32_t ds = ((const uint32_t *) unit)[r];
        const float d_top = __half2float(__ushort_as_half((uint16_t) (ds & 0xFFFFu)));
        if (d_top == 0.0f) {
            continue;
        }
        for (int j = 0; j < 4; ++j) {
            const float d_sub = d_top * ((float) (((ds >> (16 + 4 * j)) & 0xFu) + 1u) * 0.0625f);
            float sacc = 0.0f;
            for (int sub = 0; sub < 2; ++sub) {
                const int k16 = j * 2 + sub;
                const int8_t * qp = (const int8_t *) (unit + AI8H_SCALE_BYTES + ((size_t) k16 * 16 + r) * 16);
                const float * xk  = xp + u * 128 + k16 * 16;
                for (int k_in = 0; k_in < 16; ++k_in) {
                    sacc += (float) qp[k_in] * xk[k_in];
                }
            }
            sum += d_sub * sacc;
        }
    }
    yp[row] = sum;
}

// Host-precomputed per-token activation base offsets (in floats) for T <= 8, supporting arbitrary 3D/4D strides
// without integer divisions/modulos inside decode kernels.
struct Ai8hTokOff {
    int64_t o[8];
};

template <int RW, int RB, int SU, int P, int T_OFF, int T_CNT, int T_TOT>
static __device__ __forceinline__ void ai8a16_dot_quad_inline(
        const float (&d)[RW],
        const uint4 (&wq)[RW],
        const float (&xv)[T_CNT][RB / 32],
        int k16,
        float (&acc)[RW][T_TOT]) {
    float4 xf[T_CNT];
#pragma unroll
    for (int c = 0; c < T_CNT; ++c) {
        xf[c] = ai8h_shfl_xrot_quad<RB, SU, P>(xv[c], k16);
    }
#pragma unroll
    for (int r = 0; r < RW; ++r) {
        const uint32_t qw = (P == 0) ? wq[r].x : (P == 1) ? wq[r].y : (P == 2) ? wq[r].z : wq[r].w;
        float wf[4];
        ai8h_cvt4(qw, wf);
#pragma unroll
        for (int c = 0; c < T_CNT; ++c) {
            float dot = wf[0] * xf[c].x;
            dot = fmaf(wf[1], xf[c].y, dot);
            dot = fmaf(wf[2], xf[c].z, dot);
            dot = fmaf(wf[3], xf[c].w, dot);
            acc[r][T_OFF + c] = fmaf(d[r], dot, acc[r][T_OFF + c]);
        }
    }
}

template <int RW, int RB, int SU, int T_OFF, int T_CNT, int T_TOT>
static __device__ __forceinline__ void ai8a16_dot_unit_inline(
        const float (&d)[RW],
        const uint4 (&wq)[RW],
        const float (&xv)[T_CNT][RB / 32],
        int k16,
        float (&acc)[RW][T_TOT]) {
    ai8a16_dot_quad_inline<RW, RB, SU, 0, T_OFF, T_CNT, T_TOT>(d, wq, xv, k16, acc);
    ai8a16_dot_quad_inline<RW, RB, SU, 1, T_OFF, T_CNT, T_TOT>(d, wq, xv, k16, acc);
    ai8a16_dot_quad_inline<RW, RB, SU, 2, T_OFF, T_CNT, T_TOT>(d, wq, xv, k16, acc);
    ai8a16_dot_quad_inline<RW, RB, SU, 3, T_OFF, T_CNT, T_TOT>(d, wq, xv, k16, acc);
}

template <int RW>
static __device__ __forceinline__ void ai8a16_load_unit(
        const uint8_t * unit,
        int r_base,
        int r_in,
        int k16,
        float (&d)[RW],
        uint4 (&wq)[RW]) {
    const int sh = 16 + ((k16 >> 1) << 2);
#pragma unroll
    for (int r = 0; r < RW; ++r) {
        d[r] = ai8h_decode_d_mul_m(__ldg(((const uint32_t *) unit) + (r_base + r * 4 + r_in)), sh);
    }
    const uint8_t * q_k16 = unit + AI8H_SCALE_BYTES + (size_t) k16 * 256;
#pragma unroll
    for (int r = 0; r < RW; ++r) {
        wq[r] = __ldg((const uint4 *) (q_k16 + (size_t) (r_base + r * 4 + r_in) * 16));
    }
}

template <int RW, int RB, int T>
static __device__ __forceinline__ void ai8a16_process_block_inline(
        const uint8_t * slab_ptr,
        const float *   x_src,
        const Ai8hTokOff & x_off,
        int b,
        int r_base,
        int r_in,
        int k16,
        int lane,
        uint32_t sw,
        float (&acc)[RW][T]) {
    constexpr int UPS = RB / 128; // 1 or 2
    constexpr int VPT = RB / 32;  // 4 or 8
    const size_t x_b_off = (size_t) b * RB;
    const uint8_t * unit0 = slab_ptr + (size_t) (b * UPS + 0) * AI8H_UNIT_BYTES;

    if constexpr (T <= 4 || (RB == 128 && T <= 6)) {
        float xv[T][VPT];
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const float * xp = x_src + ((T == 1) ? 0 : x_off.o[t]) + x_b_off;
            ai8h_load_sign_fwht<RB>(xp, sw, xv[t], lane);
        }
        {
            float d0[RW];
            uint4 wq0[RW];
            ai8a16_load_unit<RW>(unit0, r_base, r_in, k16, d0, wq0);
            ai8a16_dot_unit_inline<RW, RB, 0, 0, T, T>(d0, wq0, xv, k16, acc);
        }
        if constexpr (RB == 256) {
            float d1[RW];
            uint4 wq1[RW];
            ai8a16_load_unit<RW>(unit0 + AI8H_UNIT_BYTES, r_base, r_in, k16, d1, wq1);
            ai8a16_dot_unit_inline<RW, RB, 1, 0, T, T>(d1, wq1, xv, k16, acc);
        }
    } else if constexpr (RB == 128) {
        // RB == 128, T in 7..8: load unit0 once, process tokens in two halves of <=4 -> 0 stack spills
        float d0[RW];
        uint4 wq0[RW];
        ai8a16_load_unit<RW>(unit0, r_base, r_in, k16, d0, wq0);
        {
            float xv[4][VPT];
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                ai8h_load_sign_fwht<RB>(x_src + x_off.o[c] + x_b_off, sw, xv[c], lane);
            }
            ai8a16_dot_unit_inline<RW, RB, 0, 0, 4, T>(d0, wq0, xv, k16, acc);
        }
        {
            constexpr int T1 = T - 4;
            float xv[T1][VPT];
#pragma unroll
            for (int c = 0; c < T1; ++c) {
                ai8h_load_sign_fwht<RB>(x_src + x_off.o[4 + c] + x_b_off, sw, xv[c], lane);
            }
            ai8a16_dot_unit_inline<RW, RB, 0, 4, T1, T>(d0, wq0, xv, k16, acc);
        }
    } else {
        // RB == 256, T in 5..8: load unit0 + unit1 once from HBM, stream 1 token at a time in 8 regs -> 0 stack spills
        float d0[RW], d1[RW];
        uint4 wq0[RW], wq1[RW];
        ai8a16_load_unit<RW>(unit0,                   r_base, r_in, k16, d0, wq0);
        ai8a16_load_unit<RW>(unit0 + AI8H_UNIT_BYTES, r_base, r_in, k16, d1, wq1);

        auto run_one = [&](auto tag_t) {
            constexpr int TI = decltype(tag_t)::value;
            float xv[1][VPT];
            ai8h_load_sign_fwht<RB>(x_src + x_off.o[TI] + x_b_off, sw, xv[0], lane);
            ai8a16_dot_unit_inline<RW, RB, 0, TI, 1, T>(d0, wq0, xv, k16, acc);
            ai8a16_dot_unit_inline<RW, RB, 1, TI, 1, T>(d1, wq1, xv, k16, acc);
        };
        run_one(std::integral_constant<int, 0>{});
        run_one(std::integral_constant<int, 1>{});
        run_one(std::integral_constant<int, 2>{});
        run_one(std::integral_constant<int, 3>{});
        run_one(std::integral_constant<int, 4>{});
        if constexpr (T >= 6) run_one(std::integral_constant<int, 5>{});
        if constexpr (T >= 7) run_one(std::integral_constant<int, 6>{});
        if constexpr (T >= 8) run_one(std::integral_constant<int, 7>{});
    }
}

// Zero-SMEM inline-FWHT dense decode kernel: rotates X in registers via warp shuffles (0 extra kernel launch, 0 global Xrot).
template <int RW, int KW, int RB, int T>
__global__ void __launch_bounds__(32 * KW, (T == 1) ? ((KW == 4) ? 8 : (KW == 3 ? 10 : 12)) : 4)
k_ai8a16_dense_inline(
        const void *  __restrict__ w_data,
        const float * __restrict__ x_src,
        float *       __restrict__ y_out,
        int M,
        int K,
        Ai8hTokOff x_off) {
    static_assert(RW == 1 || RW == 2 || RW == 4, "RW must be 1, 2, or 4");
    static_assert(KW == 1 || KW == 2 || KW == 3 || KW == 4, "KW must be 1, 2, 3, or 4");
    static_assert(RB == 128 || RB == 256, "RB must be 128 or 256");
    constexpr int ROWS_PER_CTA = RW * 4;
    constexpr float NORM = (RB == 256) ? (0.0625f * 0.0625f) : (0.08838834764831844f * 0.0625f);

    const int slab_g = (RW == 4) ? (int) blockIdx.x : ((RW == 2) ? ((int) blockIdx.x >> 1) : ((int) blockIdx.x >> 2));
    const int r_base = (RW == 4) ? 0 : ((RW == 2) ? (((int) blockIdx.x & 1) * 8) : (((int) blockIdx.x & 3) * 4));
    if (slab_g * 16 + r_base >= M) {
        return;
    }

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r_in = lane & 3;
    const int k16  = lane >> 2;
    const uint32_t sw = ai8h_lane_sign_word<RB>(lane);

    const int n_units  = K >> 7;
    const int n_blocks = (RB == 256) ? (K >> 8) : n_units;
    const size_t slab_bytes = (size_t) n_units * AI8H_UNIT_BYTES;
    const uint8_t * slab_ptr = (const uint8_t *) w_data + (size_t) slab_g * slab_bytes;

    float acc[RW][T];
#pragma unroll
    for (int r = 0; r < RW; ++r) {
#pragma unroll
        for (int t = 0; t < T; ++t) {
            acc[r][t] = 0.0f;
        }
    }

#pragma unroll 1
    for (int b = warp; b < n_blocks; b += KW) {
        ai8a16_process_block_inline<RW, RB, T>(slab_ptr, x_src, x_off, b, r_base, r_in, k16, lane, sw, acc);
    }

    // Apply FWHT normalization once after K-loop and reduce across k16 = 0..7
#pragma unroll
    for (int r = 0; r < RW; ++r) {
#pragma unroll
        for (int t = 0; t < T; ++t) {
            float s = acc[r][t] * NORM;
            s += __shfl_xor_sync(0xffffffffu, s, 4);
            s += __shfl_xor_sync(0xffffffffu, s, 8);
            s += __shfl_xor_sync(0xffffffffu, s, 16);
            acc[r][t] = s;
        }
    }

    if constexpr (KW == 1) {
        if (k16 == 0) {
#pragma unroll
            for (int r = 0; r < RW; ++r) {
                const int row_out = slab_g * 16 + r_base + r * 4 + r_in;
                if (row_out < M) {
#pragma unroll
                    for (int t = 0; t < T; ++t) {
                        y_out[(size_t) t * M + row_out] = acc[r][t];
                    }
                }
            }
        }
    } else {
        __shared__ float red[KW][ROWS_PER_CTA][T];
        if (k16 == 0) {
#pragma unroll
            for (int r = 0; r < RW; ++r) {
#pragma unroll
                for (int t = 0; t < T; ++t) {
                    red[warp][r * 4 + r_in][t] = acc[r][t];
                }
            }
        }
        __syncthreads();
        if (warp == 0) {
            for (int idx = lane; idx < ROWS_PER_CTA * T; idx += 32) {
                const int rr = idx / T;
                const int tt = idx % T;
                const int row_out = slab_g * 16 + r_base + rr;
                if (row_out < M) {
                    float sum = red[0][rr][tt];
#pragma unroll
                    for (int w = 1; w < KW; ++w) {
                        sum += red[w][rr][tt];
                    }
                    y_out[(size_t) tt * M + row_out] = sum;
                }
            }
        }
    }
}

// Huge-M inline-FWHT dense decode (e.g. lm_head 248320x2304): W_CTA=4 independent warps/CTA, ZERO SMEM, ZERO __syncthreads().
template <int RW, int W_CTA, int RB, int T>
__global__ void __launch_bounds__(32 * W_CTA, (T == 1) ? 8 : 4)
k_ai8a16_dense_multi_inline(
        const void *  __restrict__ w_data,
        const float * __restrict__ x_src,
        float *       __restrict__ y_out,
        int M,
        int K,
        Ai8hTokOff x_off) {
    static_assert(RW == 2 || RW == 4, "RW must be 2 or 4");
    static_assert(RB == 128 || RB == 256, "RB must be 128 or 256");
    constexpr float NORM = (RB == 256) ? (0.0625f * 0.0625f) : (0.08838834764831844f * 0.0625f);

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int unit_id = (int) blockIdx.x * W_CTA + warp;
    const int slab_g  = (RW == 4) ? unit_id : (unit_id >> 1);
    const int r_base  = (RW == 4) ? 0 : ((unit_id & 1) * 8);
    if (slab_g * 16 + r_base >= M) {
        return;
    }

    const int r_in = lane & 3;
    const int k16  = lane >> 2;
    const uint32_t sw = ai8h_lane_sign_word<RB>(lane);

    const int n_units  = K >> 7;
    const int n_blocks = (RB == 256) ? (K >> 8) : n_units;
    const size_t slab_bytes = (size_t) n_units * AI8H_UNIT_BYTES;
    const uint8_t * slab_ptr = (const uint8_t *) w_data + (size_t) slab_g * slab_bytes;

    float acc[RW][T];
#pragma unroll
    for (int r = 0; r < RW; ++r) {
#pragma unroll
        for (int t = 0; t < T; ++t) {
            acc[r][t] = 0.0f;
        }
    }

#pragma unroll 1
    for (int b = 0; b < n_blocks; ++b) {
        ai8a16_process_block_inline<RW, RB, T>(slab_ptr, x_src, x_off, b, r_base, r_in, k16, lane, sw, acc);
    }

#pragma unroll
    for (int r = 0; r < RW; ++r) {
#pragma unroll
        for (int t = 0; t < T; ++t) {
            float s = acc[r][t] * NORM;
            s += __shfl_xor_sync(0xffffffffu, s, 4);
            s += __shfl_xor_sync(0xffffffffu, s, 8);
            s += __shfl_xor_sync(0xffffffffu, s, 16);
            if (k16 == 0) {
                const int row_out = slab_g * 16 + r_base + r * 4 + r_in;
                if (row_out < M) {
                    y_out[(size_t) t * M + row_out] = s;
                }
            }
        }
    }
}

template <int RB, int BATCH>
static __device__ __forceinline__ void ai8a16_id_slab_batch_inline(
        const uint8_t * slab_ptr,
        const float * x_src,
        const int * s_act,
        float * y_out,
        const int64_t * s_y,
        int done,
        int cnt,
        int lane,
        int n_blocks,
        int ne11,
        int64_t s11,
        int64_t s12,
        int slab_g,
        int M) {
    constexpr int UPS = RB / 128;
    constexpr int VPT = RB / 32;
    constexpr float NORM = (RB == 256) ? (0.0625f * 0.0625f) : (0.08838834764831844f * 0.0625f);

    const int r_in = lane & 3;
    const int k16  = lane >> 2;
    const uint32_t sw = ai8h_lane_sign_word<RB>(lane);

    const float * x_ptrs[BATCH];
#pragma unroll
    for (int b = 0; b < BATCH; ++b) {
        const int ac  = s_act[done + (b < cnt ? b : 0)];
        const int i11 = ac % ne11;
        const int tt  = ac / ne11;
        x_ptrs[b] = x_src + (int64_t) i11 * s11 + (int64_t) tt * s12;
    }

    float acc[4][BATCH];
#pragma unroll
    for (int r = 0; r < 4; ++r) {
#pragma unroll
        for (int b = 0; b < BATCH; ++b) {
            acc[r][b] = 0.0f;
        }
    }

#pragma unroll 1
    for (int blk = 0; blk < n_blocks; ++blk) {
        const size_t x_b_off = (size_t) blk * RB;
        const uint8_t * unit0 = slab_ptr + (size_t) (blk * UPS) * AI8H_UNIT_BYTES;

        if constexpr (BATCH <= 2 || RB == 128) {
            float xv[BATCH][VPT];
#pragma unroll
            for (int b = 0; b < BATCH; ++b) {
                ai8h_load_sign_fwht<RB>(x_ptrs[b] + x_b_off, sw, xv[b], lane);
            }
            {
                float d0[4];
                uint4 wq0[4];
                ai8a16_load_unit<4>(unit0, 0, r_in, k16, d0, wq0);
                ai8a16_dot_unit_inline<4, RB, 0, 0, BATCH, BATCH>(d0, wq0, xv, k16, acc);
            }
            if constexpr (RB == 256) {
                float d1[4];
                uint4 wq1[4];
                ai8a16_load_unit<4>(unit0 + AI8H_UNIT_BYTES, 0, r_in, k16, d1, wq1);
                ai8a16_dot_unit_inline<4, RB, 1, 0, BATCH, BATCH>(d1, wq1, xv, k16, acc);
            }
        }
    }

#pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int row_out = slab_g * 16 + r * 4 + r_in;
#pragma unroll
        for (int b = 0; b < BATCH; ++b) {
            float s = acc[r][b] * NORM;
            s += __shfl_xor_sync(0xffffffffu, s, 4);
            s += __shfl_xor_sync(0xffffffffu, s, 8);
            s += __shfl_xor_sync(0xffffffffu, s, 16);
            if (k16 == 0 && b < cnt && row_out < M) {
                y_out[s_y[done + b] + row_out] = s;
            }
        }
    }
}

template <int WARPS, int RB>
__global__ void __launch_bounds__(32 * WARPS, WARPS <= 2 ? 8 : 4)
k_ai8a16_id_inline(
        const void *  __restrict__ w_base,
        const float * __restrict__ x_src,
        const char *  __restrict__ ids,
        float *       __restrict__ y_out,
        int M,
        int K,
        int n_exp,
        int n_ids,
        int n_tok,
        int ne11,
        int64_t s11,
        int64_t s12,
        int64_t w_exp_stride_bytes,
        int64_t ids_nb0,
        int64_t ids_nb1,
        int64_t y_nb1_f32,
        int64_t y_nb2_f32) {
    constexpr int MAX_MATCH = 64;
    __shared__ int s_act[MAX_MATCH];
    __shared__ int64_t s_y[MAX_MATCH];
    __shared__ int s_cnt;

    const int tid    = threadIdx.x;
    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    const int slab_g = blockIdx.x * WARPS + warp;
    const int r0     = blockIdx.y;
    const int n_routes = n_ids * n_tok;

    if (r0 >= n_routes) {
        return;
    }

    const int s0 = r0 % n_ids;
    const int t0 = r0 / n_ids;
    const int32_t exp = *(const int32_t *) (ids + (int64_t) s0 * ids_nb0 + (int64_t) t0 * ids_nb1);

    if (exp < 0 || exp >= n_exp) {
        const int r = lane & 15;
        const int h = lane >> 4;
        const int row_out = slab_g * 16 + r;
        if (row_out < M && h == 0) {
            y_out[(int64_t) s0 * y_nb1_f32 + (int64_t) t0 * y_nb2_f32 + row_out] = 0.0f;
        }
        return;
    }

    auto read_exp = [&](int route_idx) -> int32_t {
        const int ss = route_idx % n_ids;
        const int tt = route_idx / n_ids;
        return *(const int32_t *) (ids + (int64_t) ss * ids_nb0 + (int64_t) tt * ids_nb1);
    };

    for (int base = 0; base < r0; base += 32) {
        const int j = base + lane;
        const bool dup = (j < r0) && (read_exp(j) == exp);
        if (__any_sync(0xffffffffu, dup)) {
            return;
        }
    }

    const int n_units       = K >> 7;
    const int n_blocks      = (RB == 256) ? (K >> 8) : n_units;
    const size_t slab_bytes = (size_t) n_units * AI8H_UNIT_BYTES;
    const uint8_t * slab_ptr = (const uint8_t *) w_base + (size_t) exp * w_exp_stride_bytes + (size_t) slab_g * slab_bytes;
    const bool valid_slab   = (slab_g * 16) < M;

    for (int scan_base = r0; scan_base < n_routes; scan_base += MAX_MATCH) {
        if (tid == 0) {
            s_cnt = 0;
        }
        __syncthreads();

        if (warp == 0) {
            for (int off = 0; off < MAX_MATCH && (scan_base + off) < n_routes; off += 32) {
                const int j = scan_base + off + lane;
                const bool hit = (j < n_routes) && (j < scan_base + MAX_MATCH) && (read_exp(j) == exp);
                const uint32_t mask = __ballot_sync(0xffffffffu, hit);
                const int cnt_chunk = __popc(mask);
                if (hit) {
                    const int pos = s_cnt + __popc(mask & ((1u << lane) - 1u));
                    const int ss = j % n_ids;
                    const int tt = j / n_ids;
                    s_act[pos] = tt * ne11 + (ss % ne11);
                    s_y[pos]   = (int64_t) ss * y_nb1_f32 + (int64_t) tt * y_nb2_f32;
                }
                if (lane == 0) {
                    s_cnt += cnt_chunk;
                }
                __syncwarp();
            }
        }
        __syncthreads();

        if (valid_slab) {
            const int total_m = s_cnt;
            if constexpr (RB == 128) {
                for (int done = 0; done < total_m; done += 4) {
                    const int cnt = min(4, total_m - done);
                    if (cnt == 1) {
                        ai8a16_id_slab_batch_inline<128, 1>(slab_ptr, x_src, s_act, y_out, s_y, done, cnt, lane, n_blocks, ne11, s11, s12, slab_g, M);
                    } else if (cnt == 2) {
                        ai8a16_id_slab_batch_inline<128, 2>(slab_ptr, x_src, s_act, y_out, s_y, done, cnt, lane, n_blocks, ne11, s11, s12, slab_g, M);
                    } else {
                        ai8a16_id_slab_batch_inline<128, 4>(slab_ptr, x_src, s_act, y_out, s_y, done, cnt, lane, n_blocks, ne11, s11, s12, slab_g, M);
                    }
                }
            } else {
                // RB == 256: step in chunks of <=2 so unit0 and unit1 are never simultaneously live (STACK:0)
                for (int done = 0; done < total_m; done += 2) {
                    const int cnt = min(2, total_m - done);
                    if (cnt == 1) {
                        ai8a16_id_slab_batch_inline<256, 1>(slab_ptr, x_src, s_act, y_out, s_y, done, cnt, lane, n_blocks, ne11, s11, s12, slab_g, M);
                    } else {
                        ai8a16_id_slab_batch_inline<256, 2>(slab_ptr, x_src, s_act, y_out, s_y, done, cnt, lane, n_blocks, ne11, s11, s12, slab_g, M);
                    }
                }
            }
        }
        __syncthreads();
    }
}

// T=1 fused inline-FWHT gate + up + SwiGLU kernel: loads and FWHT-rotates X once in registers
// and feeds both W_gate and W_up (2x FWHT reuse -> 8 weight rows per FWHT at RW=4), then applies
// silu(gate) * up in registers and writes only the final M floats (eliminates 2 kernel launches
// and all intermediate gate/up global traffic per FFN layer).
template <int RW, int KW, int RB>
__global__ void __launch_bounds__(32 * KW, (KW == 4) ? 4 : (KW == 3 ? 6 : 8))
k_ai8a16_dense_swiglu_inline(
        const void *  __restrict__ w_gate,
        const void *  __restrict__ w_up,
        const float * __restrict__ x_src,
        float *       __restrict__ y_out,
        int M,
        int K) {
    static_assert(RW == 1 || RW == 2 || RW == 4, "RW must be 1, 2, or 4");
    static_assert(KW == 1 || KW == 2 || KW == 3 || KW == 4, "KW must be 1, 2, 3, or 4");
    static_assert(RB == 128 || RB == 256, "RB must be 128 or 256");
    constexpr int ROWS_PER_CTA = RW * 4;
    constexpr int UPS = RB / 128;
    constexpr int VPT = RB / 32;
    constexpr float NORM = (RB == 256) ? (0.0625f * 0.0625f) : (0.08838834764831844f * 0.0625f);

    const int slab_g = (RW == 4) ? (int) blockIdx.x : ((RW == 2) ? ((int) blockIdx.x >> 1) : ((int) blockIdx.x >> 2));
    const int r_base = (RW == 4) ? 0 : ((RW == 2) ? (((int) blockIdx.x & 1) * 8) : (((int) blockIdx.x & 3) * 4));
    if (slab_g * 16 + r_base >= M) {
        return;
    }

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r_in = lane & 3;
    const int k16  = lane >> 2;
    const uint32_t sw = ai8h_lane_sign_word<RB>(lane);

    const int n_units  = K >> 7;
    const int n_blocks = (RB == 256) ? (K >> 8) : n_units;
    const size_t slab_bytes = (size_t) n_units * AI8H_UNIT_BYTES;
    const uint8_t * slab_g_ptr = (const uint8_t *) w_gate + (size_t) slab_g * slab_bytes;
    const uint8_t * slab_u_ptr = (const uint8_t *) w_up   + (size_t) slab_g * slab_bytes;

    float acc_g[RW][1];
    float acc_u[RW][1];
#pragma unroll
    for (int r = 0; r < RW; ++r) {
        acc_g[r][0] = 0.0f;
        acc_u[r][0] = 0.0f;
    }

#pragma unroll 1
    for (int b = warp; b < n_blocks; b += KW) {
        float xv[1][VPT];
        ai8h_load_sign_fwht<RB>(x_src + (size_t) b * RB, sw, xv[0], lane);

        const size_t u0_off = (size_t) (b * UPS) * AI8H_UNIT_BYTES;
        {
            float d[RW];
            uint4 wq[RW];
            ai8a16_load_unit<RW>(slab_g_ptr + u0_off, r_base, r_in, k16, d, wq);
            ai8a16_dot_unit_inline<RW, RB, 0, 0, 1, 1>(d, wq, xv, k16, acc_g);
            ai8a16_load_unit<RW>(slab_u_ptr + u0_off, r_base, r_in, k16, d, wq);
            ai8a16_dot_unit_inline<RW, RB, 0, 0, 1, 1>(d, wq, xv, k16, acc_u);
        }
        if constexpr (RB == 256) {
            const size_t u1_off = u0_off + AI8H_UNIT_BYTES;
            float d[RW];
            uint4 wq[RW];
            ai8a16_load_unit<RW>(slab_g_ptr + u1_off, r_base, r_in, k16, d, wq);
            ai8a16_dot_unit_inline<RW, RB, 1, 0, 1, 1>(d, wq, xv, k16, acc_g);
            ai8a16_load_unit<RW>(slab_u_ptr + u1_off, r_base, r_in, k16, d, wq);
            ai8a16_dot_unit_inline<RW, RB, 1, 0, 1, 1>(d, wq, xv, k16, acc_u);
        }
    }

#pragma unroll
    for (int r = 0; r < RW; ++r) {
        float sg = acc_g[r][0] * NORM;
        sg += __shfl_xor_sync(0xffffffffu, sg, 4);
        sg += __shfl_xor_sync(0xffffffffu, sg, 8);
        sg += __shfl_xor_sync(0xffffffffu, sg, 16);
        acc_g[r][0] = sg;

        float su = acc_u[r][0] * NORM;
        su += __shfl_xor_sync(0xffffffffu, su, 4);
        su += __shfl_xor_sync(0xffffffffu, su, 8);
        su += __shfl_xor_sync(0xffffffffu, su, 16);
        acc_u[r][0] = su;
    }

    if constexpr (KW == 1) {
        if (k16 == 0) {
#pragma unroll
            for (int r = 0; r < RW; ++r) {
                const int row_out = slab_g * 16 + r_base + r * 4 + r_in;
                if (row_out < M) {
                    y_out[row_out] = ggml_cuda_op_silu_single(acc_g[r][0]) * acc_u[r][0];
                }
            }
        }
    } else {
        __shared__ float red_g[KW][ROWS_PER_CTA];
        __shared__ float red_u[KW][ROWS_PER_CTA];
        if (k16 == 0) {
#pragma unroll
            for (int r = 0; r < RW; ++r) {
                red_g[warp][r * 4 + r_in] = acc_g[r][0];
                red_u[warp][r * 4 + r_in] = acc_u[r][0];
            }
        }
        __syncthreads();
        if (warp == 0 && lane < ROWS_PER_CTA) {
            const int row_out = slab_g * 16 + r_base + lane;
            if (row_out < M) {
                float sg = red_g[0][lane];
                float su = red_u[0][lane];
#pragma unroll
                for (int w = 1; w < KW; ++w) {
                    sg += red_g[w][lane];
                    su += red_u[w][lane];
                }
                y_out[row_out] = ggml_cuda_op_silu_single(sg) * su;
            }
        }
    }
}

// T=1 grouped inline-FWHT dense decode kernel: executes 2..8 back-to-back AI8H MUL_MATs
// sharing one f32 activation vector x_src in a single CTA grid (saves kernel launches and
// eliminates small-M wave tails on Q/K/V and QKV/Gate/Alpha/Beta projections).
static constexpr int AI8H_MAX_GROUP = 8;

struct Ai8hGroupArgs {
    const void * w[AI8H_MAX_GROUP];
    float *      y[AI8H_MAX_GROUP];
    int          M[AI8H_MAX_GROUP];
    uint32_t     blk_end[AI8H_MAX_GROUP];
    int          n;
};

template <int RW, int KW, int RB>
__global__ void __launch_bounds__(32 * KW, (KW == 4) ? 6 : (KW == 3 ? 8 : 12))
k_ai8a16_dense_group_inline(
        Ai8hGroupArgs a,
        const float * __restrict__ x_src,
        int K) {
    static_assert(RW == 1 || RW == 2 || RW == 4, "RW must be 1, 2, or 4");
    static_assert(KW == 2 || KW == 3 || KW == 4, "KW must be 2, 3, or 4");
    static_assert(RB == 128 || RB == 256, "RB must be 128 or 256");
    constexpr int ROWS_PER_CTA = RW * 4;
    constexpr float NORM = (RB == 256) ? (0.0625f * 0.0625f) : (0.08838834764831844f * 0.0625f);

    const uint32_t b_global = blockIdx.x;
    int k = 0;
    uint32_t b0 = 0;
    while (k < a.n - 1 && b_global >= a.blk_end[k]) {
        b0 = a.blk_end[k];
        ++k;
    }
    const int local_blk = (int) (b_global - b0);
    const int slab_g = (RW == 4) ? local_blk : ((RW == 2) ? (local_blk >> 1) : (local_blk >> 2));
    const int r_base = (RW == 4) ? 0 : ((RW == 2) ? ((local_blk & 1) * 8) : ((local_blk & 3) * 4));
    const int M = a.M[k];
    if (slab_g * 16 + r_base >= M) {
        return;
    }

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r_in = lane & 3;
    const int k16  = lane >> 2;
    const uint32_t sw = ai8h_lane_sign_word<RB>(lane);

    const int n_units  = K >> 7;
    const int n_blocks = (RB == 256) ? (K >> 8) : n_units;
    const size_t slab_bytes = (size_t) n_units * AI8H_UNIT_BYTES;
    const uint8_t * slab_ptr = (const uint8_t *) a.w[k] + (size_t) slab_g * slab_bytes;

    float acc[RW][1];
#pragma unroll
    for (int r = 0; r < RW; ++r) {
        acc[r][0] = 0.0f;
    }

    Ai8hTokOff zero_off{};
#pragma unroll 1
    for (int b = warp; b < n_blocks; b += KW) {
        ai8a16_process_block_inline<RW, RB, 1>(slab_ptr, x_src, zero_off, b, r_base, r_in, k16, lane, sw, acc);
    }

#pragma unroll
    for (int r = 0; r < RW; ++r) {
        float s = acc[r][0] * NORM;
        s += __shfl_xor_sync(0xffffffffu, s, 4);
        s += __shfl_xor_sync(0xffffffffu, s, 8);
        s += __shfl_xor_sync(0xffffffffu, s, 16);
        acc[r][0] = s;
    }

    __shared__ float red[KW][ROWS_PER_CTA];
    if (k16 == 0) {
#pragma unroll
        for (int r = 0; r < RW; ++r) {
            red[warp][r * 4 + r_in] = acc[r][0];
        }
    }
    __syncthreads();
    if (warp == 0 && lane < ROWS_PER_CTA) {
        const int row_out = slab_g * 16 + r_base + lane;
        if (row_out < M) {
            float sum = red[0][lane];
#pragma unroll
            for (int w = 1; w < KW; ++w) {
                sum += red[w][lane];
            }
            a.y[k][row_out] = sum;
        }
    }
}

template <int RB, int T>
static void launch_a16_dense_inline_T(
        const void * w,
        const float * x_src,
        float * y,
        int M,
        int K,
        Ai8hTokOff x_off,
        cudaStream_t stream) {
    const int ng = M >> 4;
    const int n_blocks = (RB == 256) ? (K >> 8) : (K >> 7);

    if constexpr (T == 1) {
        if (ng >= 2048) {
            constexpr int W_CTA = 4;
            k_ai8a16_dense_multi_inline<4, W_CTA, RB, 1><<<(ng + W_CTA - 1) / W_CTA, 32 * W_CTA, 0, stream>>>(w, x_src, y, M, K, x_off);
            return;
        }
        if (ng >= 256) {
            if ((n_blocks & 3) == 0 && n_blocks >= 8) {
                k_ai8a16_dense_inline<4, 4, RB, 1><<<ng, 128, 0, stream>>>(w, x_src, y, M, K, x_off);
            } else if (n_blocks >= 4 && (n_blocks & 1) == 0) {
                if (ng >= 512) {
                    k_ai8a16_dense_inline<4, 2, RB, 1><<<ng, 64, 0, stream>>>(w, x_src, y, M, K, x_off);
                } else {
                    k_ai8a16_dense_inline<2, 2, RB, 1><<<ng * 2, 64, 0, stream>>>(w, x_src, y, M, K, x_off);
                }
            } else if (n_blocks >= 6 && (n_blocks % 3) == 0) {
                if (ng >= 384) {
                    k_ai8a16_dense_inline<4, 3, RB, 1><<<ng, 96, 0, stream>>>(w, x_src, y, M, K, x_off);
                } else {
                    k_ai8a16_dense_inline<2, 3, RB, 1><<<ng * 2, 96, 0, stream>>>(w, x_src, y, M, K, x_off);
                }
            } else if (n_blocks >= 8) {
                k_ai8a16_dense_inline<4, 4, RB, 1><<<ng, 128, 0, stream>>>(w, x_src, y, M, K, x_off);
            } else {
                k_ai8a16_dense_inline<2, 4, RB, 1><<<ng * 2, 128, 0, stream>>>(w, x_src, y, M, K, x_off);
            }
            return;
        }
        // Small/medium M (ng < 256): match KW exactly to n_blocks to avoid warp K-tail imbalance
        if ((n_blocks & 3) == 0 && n_blocks >= 8) {
            k_ai8a16_dense_inline<2, 4, RB, 1><<<ng * 2, 128, 0, stream>>>(w, x_src, y, M, K, x_off);
        } else if (n_blocks >= 6 && (n_blocks % 3) == 0 && (n_blocks & 1) != 0) {
            k_ai8a16_dense_inline<1, 3, RB, 1><<<ng * 4, 96, 0, stream>>>(w, x_src, y, M, K, x_off);
        } else if (n_blocks >= 4 && (n_blocks & 1) == 0) {
            k_ai8a16_dense_inline<1, 2, RB, 1><<<ng * 4, 64, 0, stream>>>(w, x_src, y, M, K, x_off);
        } else if (n_blocks >= 4) {
            k_ai8a16_dense_inline<2, 4, RB, 1><<<ng * 2, 128, 0, stream>>>(w, x_src, y, M, K, x_off);
        } else {
            k_ai8a16_dense_multi_inline<2, 4, RB, 1><<<(ng * 2 + 3) / 4, 128, 0, stream>>>(w, x_src, y, M, K, x_off);
        }
        return;
    }

    // Fallback T >= 2 (only when GGML_CUDA_AI8H_A16_DENSE_MAXT > 1)
    constexpr int RW_LARGE = ((RB == 256 && T <= 3) || (RB == 128 && T <= 6)) ? 4 : 2;
    if (ng >= 2048) {
        constexpr int W_CTA = 4;
        const int n_warps = (RW_LARGE == 4) ? ng : (ng * 2);
        k_ai8a16_dense_multi_inline<RW_LARGE, W_CTA, RB, T><<<(n_warps + W_CTA - 1) / W_CTA, 32 * W_CTA, 0, stream>>>(w, x_src, y, M, K, x_off);
    } else if (ng >= 256 && n_blocks >= 8) {
        if constexpr (RB == 256) {
            if (n_blocks < 12 && (n_blocks & 3) != 0) {
                k_ai8a16_dense_inline<2, 2, RB, T><<<ng * 2, 64, 0, stream>>>(w, x_src, y, M, K, x_off);
                return;
            }
        }
        const int n_ctas = (RW_LARGE == 4) ? ng : (ng * 2);
        k_ai8a16_dense_inline<RW_LARGE, 4, RB, T><<<n_ctas, 128, 0, stream>>>(w, x_src, y, M, K, x_off);
    } else if (n_blocks >= 4) {
        k_ai8a16_dense_inline<2, 4, RB, T><<<ng * 2, 128, 0, stream>>>(w, x_src, y, M, K, x_off);
    } else {
        k_ai8a16_dense_multi_inline<2, 4, RB, T><<<(ng * 2 + 3) / 4, 128, 0, stream>>>(w, x_src, y, M, K, x_off);
    }
}

template <int RB>
static void launch_a16_dense_swiglu_inline(
        const void * w_gate,
        const void * w_up,
        const float * x_src,
        float * y,
        int M,
        int K,
        cudaStream_t stream) {
    const int ng = M >> 4;
    const int n_blocks = (RB == 256) ? (K >> 8) : (K >> 7);
    if (ng >= 256) {
        if ((n_blocks & 3) == 0 && n_blocks >= 8) {
            k_ai8a16_dense_swiglu_inline<4, 4, RB><<<ng, 128, 0, stream>>>(w_gate, w_up, x_src, y, M, K);
        } else if (n_blocks >= 4 && (n_blocks & 1) == 0) {
            if (ng >= 512) {
                k_ai8a16_dense_swiglu_inline<4, 2, RB><<<ng, 64, 0, stream>>>(w_gate, w_up, x_src, y, M, K);
            } else {
                k_ai8a16_dense_swiglu_inline<2, 2, RB><<<ng * 2, 64, 0, stream>>>(w_gate, w_up, x_src, y, M, K);
            }
        } else if (n_blocks >= 6 && (n_blocks % 3) == 0) {
            if (ng >= 384) {
                k_ai8a16_dense_swiglu_inline<4, 3, RB><<<ng, 96, 0, stream>>>(w_gate, w_up, x_src, y, M, K);
            } else {
                k_ai8a16_dense_swiglu_inline<2, 3, RB><<<ng * 2, 96, 0, stream>>>(w_gate, w_up, x_src, y, M, K);
            }
        } else {
            k_ai8a16_dense_swiglu_inline<4, 4, RB><<<ng, 128, 0, stream>>>(w_gate, w_up, x_src, y, M, K);
        }
    } else if ((n_blocks & 3) == 0 && n_blocks >= 8) {
        k_ai8a16_dense_swiglu_inline<2, 4, RB><<<ng * 2, 128, 0, stream>>>(w_gate, w_up, x_src, y, M, K);
    } else if (n_blocks >= 6 && (n_blocks % 3) == 0 && (n_blocks & 1) != 0) {
        k_ai8a16_dense_swiglu_inline<1, 3, RB><<<ng * 4, 96, 0, stream>>>(w_gate, w_up, x_src, y, M, K);
    } else if (n_blocks >= 4 && (n_blocks & 1) == 0) {
        k_ai8a16_dense_swiglu_inline<1, 2, RB><<<ng * 4, 64, 0, stream>>>(w_gate, w_up, x_src, y, M, K);
    } else if (n_blocks >= 2) {
        k_ai8a16_dense_swiglu_inline<2, 2, RB><<<ng * 2, 64, 0, stream>>>(w_gate, w_up, x_src, y, M, K);
    } else {
        k_ai8a16_dense_swiglu_inline<2, 1, RB><<<ng * 2, 32, 0, stream>>>(w_gate, w_up, x_src, y, M, K);
    }
}

template <int RW, int KW, int RB>
static void launch_a16_group_cfg(Ai8hGroupArgs & a, const float * x_src, int K, cudaStream_t stream) {
    constexpr int PER_SLAB_CTAS = 4 / RW;
    uint32_t blk = 0;
    for (int k = 0; k < a.n; ++k) {
        blk += (uint32_t) ((a.M[k] >> 4) * PER_SLAB_CTAS);
        a.blk_end[k] = blk;
    }
    k_ai8a16_dense_group_inline<RW, KW, RB><<<blk, 32 * KW, 0, stream>>>(a, x_src, K);
}

template <int RB>
static void launch_a16_dense_group_inline(Ai8hGroupArgs & a, const float * x_src, int K, int total_ng, cudaStream_t stream) {
    const int n_blocks = (RB == 256) ? (K >> 8) : (K >> 7);
    if (total_ng >= 256) {
        if ((n_blocks & 3) == 0 && n_blocks >= 8) {
            launch_a16_group_cfg<4, 4, RB>(a, x_src, K, stream);
        } else if (n_blocks >= 4 && (n_blocks & 1) == 0) {
            if (total_ng >= 512) {
                launch_a16_group_cfg<4, 2, RB>(a, x_src, K, stream);
            } else {
                launch_a16_group_cfg<2, 2, RB>(a, x_src, K, stream);
            }
        } else if (n_blocks >= 6 && (n_blocks % 3) == 0) {
            if (total_ng >= 384) {
                launch_a16_group_cfg<4, 3, RB>(a, x_src, K, stream);
            } else {
                launch_a16_group_cfg<2, 3, RB>(a, x_src, K, stream);
            }
        } else {
            launch_a16_group_cfg<4, 4, RB>(a, x_src, K, stream);
        }
    } else if ((n_blocks & 3) == 0 && n_blocks >= 8) {
        launch_a16_group_cfg<2, 4, RB>(a, x_src, K, stream);
    } else if (n_blocks >= 6 && (n_blocks % 3) == 0 && (n_blocks & 1) != 0) {
        launch_a16_group_cfg<1, 3, RB>(a, x_src, K, stream);
    } else if (n_blocks >= 4 && (n_blocks & 1) == 0) {
        launch_a16_group_cfg<1, 2, RB>(a, x_src, K, stream);
    } else {
        launch_a16_group_cfg<2, 2, RB>(a, x_src, K, stream);
    }
}

template <int T>
static void launch_a16_dense_T(const void * w, const float * xrot, float * y, int M, int K, cudaStream_t stream) {
    const int ng = M >> 4;
    const int n_units = K >> 7;
    constexpr int RW_LARGE = (T <= 6) ? 4 : 2;
    if (ng >= 2048) {
        // Huge M (e.g. lm_head 248320x2304): 4 independent warps/CTA, 0 SMEM, 32-48 warps/SM.
        constexpr int W_CTA = 4;
        const int n_warps = (RW_LARGE == 4) ? ng : (ng * 2);
        k_ai8a16_dense_multi<RW_LARGE, W_CTA, T><<<(n_warps + W_CTA - 1) / W_CTA, 32 * W_CTA, 0, stream>>>(w, xrot, y, M, K);
    } else if (ng >= 256 && n_units >= 8) {
        // Medium/large M (e.g. 8192x8192): KW=4 warps splitting K -> 2048-4096 warps (25-48 warps/SM).
        const int n_ctas = (RW_LARGE == 4) ? ng : (ng * 2);
        k_ai8a16_dense<RW_LARGE, 4, T><<<n_ctas, 128, 0, stream>>>(w, xrot, y, M, K);
    } else if (n_units >= 8) {
        // Small M (e.g. 2304x2304): half-slab (8 rows/CTA) with KW=4 warps splitting K -> 1152 warps (14 warps/SM).
        k_ai8a16_dense<2, 4, T><<<ng * 2, 128, 0, stream>>>(w, xrot, y, M, K);
    } else {
        k_ai8a16_dense_multi<2, 4, T><<<(ng * 2 + 3) / 4, 128, 0, stream>>>(w, xrot, y, M, K);
    }
}

} // namespace

bool ggml_cuda_ai8h_supported(const ggml_tensor * op, int cc) {
    if (!GGML_CUDA_CC_IS_NVIDIA(cc) || cc < GGML_CUDA_CC_AMPERE) {
        return false;
    }
    const ggml_tensor * a = op->src[0];
    const ggml_tensor * b = op->src[1];
    if (a->type != GGML_TYPE_AI8H || b->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32) {
        return false;
    }
    if (a->nb[0] != ggml_element_size(a) || b->nb[0] != sizeof(float) || op->nb[0] != sizeof(float)) {
        return false;
    }
    if (!ggml_is_contiguous(op)) {
        return false;
    }
    if (a->ne[0] <= 0 || (a->ne[0] % 128) != 0 || a->ne[1] <= 0 || (a->ne[1] % 16) != 0 || a->ne[3] != 1) {
        return false;
    }
    if (a->nb[1] != ggml_row_size(GGML_TYPE_AI8H, a->ne[0])) {
        return false;
    }
    if (op->op == GGML_OP_MUL_MAT) {
        return a->ne[2] == 1;
    }
    if (op->op == GGML_OP_MUL_MAT_ID) {
        return op->src[2] && op->src[2]->type == GGML_TYPE_I32;
    }
    return false;
}

bool ggml_cuda_ai8h_id_needs_sync(int cc, enum ggml_type type) {
    (void) cc;
    (void) type;
    return false; // Both AI8A16_ID, AI8_COOP128_ID, and ref zero invalid (-1) routes directly
}

bool ggml_cuda_ai8h_group_enabled(void) {
    return a16_env_on("GGML_CUDA_AI8H_GROUP", true);
}

bool ggml_cuda_ai8h_swiglu_enabled(void) {
    return a16_env_on("GGML_CUDA_AI8H_SWIGLU", true);
}

bool ggml_cuda_ai8a16_swiglu(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * gate_w,
        const ggml_tensor * up_w,
        const ggml_tensor * src1,
        ggml_tensor * dst) {
    if (!ggml_cuda_ai8h_swiglu_enabled() || !a16_env_on("GGML_CUDA_AI8H_A16", true) ||
            !a16_env_on("GGML_CUDA_AI8H_INLINE_WHT", true)) {
        return false;
    }
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (!GGML_CUDA_CC_IS_NVIDIA(cc) || cc < GGML_CUDA_CC_AMPERE) {
        return false;
    }
    if (!gate_w || !up_w || !src1 || !dst) {
        return false;
    }
    if (gate_w->type != GGML_TYPE_AI8H || up_w->type != GGML_TYPE_AI8H ||
            src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return false;
    }
    if (src1->ne[1] != 1 || src1->ne[2] != 1 || src1->ne[3] != 1 ||
            dst->ne[1] != 1 || dst->ne[2] != 1 || dst->ne[3] != 1 ||
            !ggml_is_contiguous(src1) || !ggml_is_contiguous(dst)) {
        return false;
    }
    const int K = (int) gate_w->ne[0];
    const int M = (int) gate_w->ne[1];
    if (K <= 0 || (K % 128) != 0 || M <= 0 || (M % 16) != 0 ||
            up_w->ne[0] != K || up_w->ne[1] != M || src1->ne[0] != K || dst->ne[0] != M ||
            gate_w->ne[2] != 1 || gate_w->ne[3] != 1 || up_w->ne[2] != 1 || up_w->ne[3] != 1) {
        return false;
    }
    const size_t expected_nb1 = ggml_row_size(GGML_TYPE_AI8H, K);
    if (gate_w->nb[0] != ggml_element_size(gate_w) || up_w->nb[0] != ggml_element_size(up_w) ||
            gate_w->nb[1] != expected_nb1 || up_w->nb[1] != expected_nb1) {
        return false;
    }

    cudaStream_t stream = ctx.stream();
    if ((K % 256) == 0) {
        launch_a16_dense_swiglu_inline<256>(gate_w->data, up_w->data, (const float *) src1->data, (float *) dst->data, M, K, stream);
    } else {
        launch_a16_dense_swiglu_inline<128>(gate_w->data, up_w->data, (const float *) src1->data, (float *) dst->data, M, K, stream);
    }
    g_ai8h_a16_fire[4].fetch_add(1, std::memory_order_relaxed);
    return true;
}

bool ggml_cuda_ai8a16_group(
        ggml_backend_cuda_context & ctx,
        ggml_tensor * const * dsts,
        int n) {
    if (!ggml_cuda_ai8h_group_enabled() || !a16_env_on("GGML_CUDA_AI8H_A16", true) ||
            !a16_env_on("GGML_CUDA_AI8H_INLINE_WHT", true) || n < 2 || n > AI8H_MAX_GROUP) {
        return false;
    }
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (!GGML_CUDA_CC_IS_NVIDIA(cc) || cc < GGML_CUDA_CC_AMPERE) {
        return false;
    }
    const ggml_tensor * src1 = dsts[0]->src[1];
    if (!src1 || src1->type != GGML_TYPE_F32 || src1->ne[1] != 1 || src1->ne[2] != 1 || src1->ne[3] != 1 ||
            !ggml_is_contiguous(src1)) {
        return false;
    }
    const int K = (int) dsts[0]->src[0]->ne[0];
    if (K <= 0 || (K % 128) != 0 || src1->ne[0] != K) {
        return false;
    }
    const size_t expected_nb1 = ggml_row_size(GGML_TYPE_AI8H, K);
    Ai8hGroupArgs a{};
    a.n = n;
    int total_ng = 0;
    for (int k = 0; k < n; ++k) {
        const ggml_tensor * d = dsts[k];
        const ggml_tensor * w = d->src[0];
        if (!w || d->src[1] != src1 || w->type != GGML_TYPE_AI8H || d->type != GGML_TYPE_F32 ||
                w->ne[0] != K || w->ne[1] <= 0 || (w->ne[1] % 16) != 0 || w->ne[2] != 1 || w->ne[3] != 1 ||
                w->nb[0] != ggml_element_size(w) || w->nb[1] != expected_nb1 ||
                d->ne[0] != w->ne[1] || d->ne[1] != 1 || d->ne[2] != 1 || d->ne[3] != 1 ||
                !ggml_is_contiguous(d)) {
            return false;
        }
        a.w[k] = w->data;
        a.y[k] = (float *) d->data;
        a.M[k] = (int) w->ne[1];
        total_ng += a.M[k] >> 4;
    }

    cudaStream_t stream = ctx.stream();
    if ((K % 256) == 0) {
        launch_a16_dense_group_inline<256>(a, (const float *) src1->data, K, total_ng, stream);
    } else {
        launch_a16_dense_group_inline<128>(a, (const float *) src1->data, K, total_ng, stream);
    }
    g_ai8h_a16_fire[3].fetch_add(1, std::memory_order_relaxed);
    return true;
}

void ggml_cuda_op_mul_mat_ai8h(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        ggml_tensor * dst) {
    const int M = (int) src0->ne[1];
    const int K = (int) src0->ne[0];
    const int N = (int) (src1->ne[1] * src1->ne[2] * src1->ne[3]);
    const int max_t = a16_env_dense_max_t();

    if (N > max_t && ggml_cuda_ai8_coop128_mul_mat(ctx, src0, src1, dst)) {
        GGML_CUDA_PATH_FAM("ai8h-coop128", "mul_mat", src0, N);   // KLM-TYPECOV
        return;
    }

    cudaStream_t stream = ctx.stream();
    const int64_t s11 = src1->nb[1] / (int64_t) sizeof(float);
    const int64_t s12 = src1->nb[2] / (int64_t) sizeof(float);
    const int64_t s13 = src1->nb[3] / (int64_t) sizeof(float);

    if (a16_env_on("GGML_CUDA_AI8H_A16", true) && N >= 1 && N <= max_t) {
        // Use inline-WHT everywhere it keeps RW=4 or matches RW=2 with 0 spills:
        // T=1..4 (all shapes, full RW=4), T=5..8 for small/medium M (ng<256, e.g. 2304x2304), RB=128, and T=7..8.
        // For T=5..6 on large M (ng>=256, RB=256, e.g. 8192x8192 / lm_head), separate Xrot keeps RW=4 (0 spills)
        // which outweighs the ~3 us Xrot launch on 100-700 us matmuls.
        const bool prefer_sep_rw4 = (N == 5 || N == 6) && ((M >> 4) >= 256) && ((K % 256) == 0);
        if (a16_env_on("GGML_CUDA_AI8H_INLINE_WHT", true) && !prefer_sep_rw4) {
            Ai8hTokOff x_off{};
            const int ne11 = (int) src1->ne[1];
            const int ne12 = (int) src1->ne[2];
            for (int t = 0; t < N; ++t) {
                const int i11 = t % ne11;
                const int rem = t / ne11;
                const int i12 = rem % ne12;
                const int i13 = rem / ne12;
                x_off.o[t] = (int64_t) i11 * s11 + (int64_t) i12 * s12 + (int64_t) i13 * s13;
            }
            if ((K % 256) == 0) {
                switch (N) {
                    case 1: launch_a16_dense_inline_T<256, 1>(src0->data, (const float *) src1->data, (float *) dst->data, M, K, x_off, stream); break;
                    case 2: launch_a16_dense_inline_T<256, 2>(src0->data, (const float *) src1->data, (float *) dst->data, M, K, x_off, stream); break;
                    case 3: launch_a16_dense_inline_T<256, 3>(src0->data, (const float *) src1->data, (float *) dst->data, M, K, x_off, stream); break;
                    case 4: launch_a16_dense_inline_T<256, 4>(src0->data, (const float *) src1->data, (float *) dst->data, M, K, x_off, stream); break;
                    case 5: launch_a16_dense_inline_T<256, 5>(src0->data, (const float *) src1->data, (float *) dst->data, M, K, x_off, stream); break;
                    case 6: launch_a16_dense_inline_T<256, 6>(src0->data, (const float *) src1->data, (float *) dst->data, M, K, x_off, stream); break;
                    case 7: launch_a16_dense_inline_T<256, 7>(src0->data, (const float *) src1->data, (float *) dst->data, M, K, x_off, stream); break;
                    case 8: launch_a16_dense_inline_T<256, 8>(src0->data, (const float *) src1->data, (float *) dst->data, M, K, x_off, stream); break;
                    default: break;
                }
            } else {
                switch (N) {
                    case 1: launch_a16_dense_inline_T<128, 1>(src0->data, (const float *) src1->data, (float *) dst->data, M, K, x_off, stream); break;
                    case 2: launch_a16_dense_inline_T<128, 2>(src0->data, (const float *) src1->data, (float *) dst->data, M, K, x_off, stream); break;
                    case 3: launch_a16_dense_inline_T<128, 3>(src0->data, (const float *) src1->data, (float *) dst->data, M, K, x_off, stream); break;
                    case 4: launch_a16_dense_inline_T<128, 4>(src0->data, (const float *) src1->data, (float *) dst->data, M, K, x_off, stream); break;
                    case 5: launch_a16_dense_inline_T<128, 5>(src0->data, (const float *) src1->data, (float *) dst->data, M, K, x_off, stream); break;
                    case 6: launch_a16_dense_inline_T<128, 6>(src0->data, (const float *) src1->data, (float *) dst->data, M, K, x_off, stream); break;
                    case 7: launch_a16_dense_inline_T<128, 7>(src0->data, (const float *) src1->data, (float *) dst->data, M, K, x_off, stream); break;
                    case 8: launch_a16_dense_inline_T<128, 8>(src0->data, (const float *) src1->data, (float *) dst->data, M, K, x_off, stream); break;
                    default: break;
                }
            }
            GGML_CUDA_PATH_FAM("ai8h-a16", "mul_mat", src0, N);   // KLM-TYPECOV
            g_ai8h_a16_fire[0].fetch_add(1, std::memory_order_relaxed);
            return;
        }

        ggml_cuda_pool_alloc<float> x_rot(ctx.pool(), (size_t) N * K);
        ai8h_launch_rotate_fp32(
            (const float *) src1->data, x_rot.get(), K,
            (int) src1->ne[1], (int) src1->ne[2], N, s11, s12, s13, stream);
        switch (N) {
            case 1: launch_a16_dense_T<1>(src0->data, x_rot.get(), (float *) dst->data, M, K, stream); break;
            case 2: launch_a16_dense_T<2>(src0->data, x_rot.get(), (float *) dst->data, M, K, stream); break;
            case 3: launch_a16_dense_T<3>(src0->data, x_rot.get(), (float *) dst->data, M, K, stream); break;
            case 4: launch_a16_dense_T<4>(src0->data, x_rot.get(), (float *) dst->data, M, K, stream); break;
            case 5: launch_a16_dense_T<5>(src0->data, x_rot.get(), (float *) dst->data, M, K, stream); break;
            case 6: launch_a16_dense_T<6>(src0->data, x_rot.get(), (float *) dst->data, M, K, stream); break;
            case 7: launch_a16_dense_T<7>(src0->data, x_rot.get(), (float *) dst->data, M, K, stream); break;
            case 8: launch_a16_dense_T<8>(src0->data, x_rot.get(), (float *) dst->data, M, K, stream); break;
            default: break;
        }
        GGML_CUDA_PATH_FAM("ai8h-a16", "mul_mat", src0, N);   // KLM-TYPECOV
        g_ai8h_a16_fire[0].fetch_add(1, std::memory_order_relaxed);
        return;
    }

    // Reference fallback when GGML_CUDA_AI8H_A16=0 (or N > max_t with COOP128=0)
    ggml_cuda_pool_alloc<float> x_rot(ctx.pool(), (size_t) N * K);
    ai8h_launch_rotate_fp32(
        (const float *) src1->data, x_rot.get(), K,
        (int) src1->ne[1], (int) src1->ne[2], N, s11, s12, s13, stream);
    k_ai8h_ref_dense<<<dim3((M + 127) / 128, N), 128, 0, stream>>>(
        src0->data, x_rot.get(), (float *) dst->data, M, K, N);
    GGML_CUDA_PATH_FAM("ai8h-ref", "mul_mat", src0, N);   // KLM-TYPECOV: reference kernel (GGML_CUDA_AI8H_A16=0 or N > max_t with COOP128=0)
    g_ai8h_a16_fire[2].fetch_add(1, std::memory_order_relaxed);
}

void ggml_cuda_op_mul_mat_id_ai8h(
        ggml_backend_cuda_context & ctx,
        ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    const ggml_tensor * ids  = dst->src[2];

    const int K     = (int) src0->ne[0];
    const int M     = (int) src0->ne[1];
    const int n_exp = (int) src0->ne[2];
    const int n_ids = (int) ids->ne[0];
    const int n_tok = (int) ids->ne[1];
    const int ne11  = (int) src1->ne[1];
    const int max_t = a16_env_id_max_t();

    if (n_tok > max_t && ggml_cuda_ai8_coop128_mul_mat_id(ctx, dst)) {
        GGML_CUDA_PATH_FAM("ai8h-coop128", "mul_mat_id", src0, n_tok);   // KLM-TYPECOV
        return;
    }

    const int act_cols = ne11 * n_tok;
    const int n_routes = n_ids * n_tok;
    cudaStream_t stream = ctx.stream();
    const int64_t s11 = src1->nb[1] / (int64_t) sizeof(float);
    const int64_t s12 = src1->nb[2] / (int64_t) sizeof(float);
    const int64_t s13 = src1->nb[3] / (int64_t) sizeof(float);

    const int64_t y_nb1_f32 = (int64_t) (dst->nb[1] / sizeof(float));
    const int64_t y_nb2_f32 = (int64_t) (dst->nb[2] / sizeof(float));

    if (a16_env_on("GGML_CUDA_AI8H_A16_ID", true) && n_tok >= 1 && n_tok <= max_t) {
        const int ng = M >> 4;
        if (a16_env_on("GGML_CUDA_AI8H_INLINE_WHT", true)) {
            if ((K % 256) == 0) {
                if (ng <= 256) {
                    constexpr int W = 2;
                    k_ai8a16_id_inline<W, 256><<<dim3((ng + W - 1) / W, n_routes), 32 * W, 0, stream>>>(
                        src0->data, (const float *) src1->data, (const char *) ids->data, (float *) dst->data,
                        M, K, n_exp, n_ids, n_tok, ne11, s11, s12, (int64_t) src0->nb[2],
                        ids->nb[0], ids->nb[1], y_nb1_f32, y_nb2_f32);
                } else {
                    constexpr int W = 4;
                    k_ai8a16_id_inline<W, 256><<<dim3((ng + W - 1) / W, n_routes), 32 * W, 0, stream>>>(
                        src0->data, (const float *) src1->data, (const char *) ids->data, (float *) dst->data,
                        M, K, n_exp, n_ids, n_tok, ne11, s11, s12, (int64_t) src0->nb[2],
                        ids->nb[0], ids->nb[1], y_nb1_f32, y_nb2_f32);
                }
            } else {
                if (ng <= 256) {
                    constexpr int W = 2;
                    k_ai8a16_id_inline<W, 128><<<dim3((ng + W - 1) / W, n_routes), 32 * W, 0, stream>>>(
                        src0->data, (const float *) src1->data, (const char *) ids->data, (float *) dst->data,
                        M, K, n_exp, n_ids, n_tok, ne11, s11, s12, (int64_t) src0->nb[2],
                        ids->nb[0], ids->nb[1], y_nb1_f32, y_nb2_f32);
                } else {
                    constexpr int W = 4;
                    k_ai8a16_id_inline<W, 128><<<dim3((ng + W - 1) / W, n_routes), 32 * W, 0, stream>>>(
                        src0->data, (const float *) src1->data, (const char *) ids->data, (float *) dst->data,
                        M, K, n_exp, n_ids, n_tok, ne11, s11, s12, (int64_t) src0->nb[2],
                        ids->nb[0], ids->nb[1], y_nb1_f32, y_nb2_f32);
                }
            }
            GGML_CUDA_PATH_FAM("ai8h-a16", "mul_mat_id", src0, n_tok);   // KLM-TYPECOV
            g_ai8h_a16_fire[1].fetch_add(1, std::memory_order_relaxed);
            return;
        }

        ggml_cuda_pool_alloc<float> x_rot(ctx.pool(), (size_t) act_cols * K);
        ai8h_launch_rotate_fp32(
            (const float *) src1->data, x_rot.get(), K,
            ne11, n_tok, act_cols, s11, s12, s13, stream);
        if (ng <= 256) {
            constexpr int W = 2;
            k_ai8a16_id<W><<<dim3((ng + W - 1) / W, n_routes), 32 * W, 0, stream>>>(
                src0->data, x_rot.get(), (const char *) ids->data, (float *) dst->data,
                M, K, n_exp, n_ids, n_tok, ne11, (int64_t) src0->nb[2],
                ids->nb[0], ids->nb[1], y_nb1_f32, y_nb2_f32);
        } else {
            constexpr int W = 4;
            k_ai8a16_id<W><<<dim3((ng + W - 1) / W, n_routes), 32 * W, 0, stream>>>(
                src0->data, x_rot.get(), (const char *) ids->data, (float *) dst->data,
                M, K, n_exp, n_ids, n_tok, ne11, (int64_t) src0->nb[2],
                ids->nb[0], ids->nb[1], y_nb1_f32, y_nb2_f32);
        }
        GGML_CUDA_PATH_FAM("ai8h-a16", "mul_mat_id", src0, n_tok);   // KLM-TYPECOV
        g_ai8h_a16_fire[1].fetch_add(1, std::memory_order_relaxed);
        return;
    }

    // Reference fallback when GGML_CUDA_AI8H_A16_ID=0 (or n_tok > max_t with COOP128=0)
    ggml_cuda_pool_alloc<float> x_rot(ctx.pool(), (size_t) act_cols * K);
    ai8h_launch_rotate_fp32(
        (const float *) src1->data, x_rot.get(), K,
        ne11, n_tok, act_cols, s11, s12, s13, stream);
    k_ai8h_ref_id<<<dim3((M + 127) / 128, n_routes), 128, 0, stream>>>(
        src0->data, x_rot.get(), (const char *) ids->data, (float *) dst->data,
        M, K, n_exp, n_ids, n_tok, ne11, (int64_t) src0->nb[2],
        ids->nb[0], ids->nb[1], y_nb1_f32, y_nb2_f32);
    GGML_CUDA_PATH_FAM("ai8h-ref", "mul_mat_id", src0, n_tok);   // KLM-TYPECOV: reference kernel (GGML_CUDA_AI8H_A16_ID=0 or n_tok > max_t with COOP128=0)
    g_ai8h_a16_fire[2].fetch_add(1, std::memory_order_relaxed);
}

uint64_t ggml_cuda_ai8a16_fire_count(int which) {
    if (which < 0 || which >= 5) return 0;
    return g_ai8h_a16_fire[which].load(std::memory_order_relaxed);
}

void ggml_cuda_ai8a16_reset_fire_count(void) {
    for (int i = 0; i < 5; ++i) {
        g_ai8h_a16_fire[i].store(0, std::memory_order_relaxed);
    }
}

void * ggml_cuda_ai8h_backend_stream(ggml_backend_t backend) {
    if (!backend || !backend->context) {
        return nullptr;
    }
    ggml_backend_cuda_context * ctx = (ggml_backend_cuda_context *) backend->context;
    return (void *) ctx->stream();
}
