// [Q4P-MOEG] Device-hit-list grouped MoE GEMV + combine for UD-IQ4_XS (IQ4_XS gate/up + Q4_K down)
// at T = 1..8 on Ampere (sm_86+). Controlled by GGML_CUDA_Q4P_MOEG=1|check (default off).
//
// Format split (strict): IQ4_XS gate/up (fused & unfused) + Q4_K down (unfused) ONLY.
// Keeps the exact per-block inner dot product and column layout of IQ4_XS / Q4_K MMVQ so outputs are
// 0-ULP bit-identical to base CUDA at T = 1..8 (verifiable on GPU via GGML_CUDA_Q4P_MOEG=check).

#include "moeg-q4p.cuh"
#include "cp-async.cuh"
#include "ggml-impl.h"
#include "hc-fused.cuh"
#include "inkglue.cuh"
#include "mmvq.cuh"
#include "quantize.cuh"
#include "unary.cuh"
#include "vecdotq.cuh"

#include <atomic>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <type_traits>
#include <unordered_map>

static_assert(sizeof(block_iq4_xs) == 136, "moeg-q4p: unexpected block_iq4_xs size");
static_assert(sizeof(block_q4_K)   == 144, "moeg-q4p: unexpected block_q4_K size");
static_assert(QK_K == 256 && QK8_1 == 32, "moeg-q4p: unexpected quant block size");

static constexpr int Q4P_MOEG_MAX_T       = 8;
static constexpr int Q4P_MOEG_MAX_ROUTES  = 64;  // n_ids * n_tokens <= 64
static constexpr int Q4P_MOEG_CHUNK       = 4;   // member routes processed per weight pass
static constexpr int Q4P_MOEG_CNT_SLOTS   = 16;
static constexpr int Q4P_MOEG_MAX_QBLOCKS = 64;  // F <= 2048 -> 64 q8_1 blocks
static constexpr int Q4P_MOEG_MAX_DNTILES = 512; // nrows_dn <= 8192 (k512) or 2048 (gen)

static std::atomic<int64_t> g_q4p_moeg_count{0};
static std::atomic<int64_t> g_q4p_moeg_chain_count{0};
static std::atomic<int64_t> g_q4p_moeg_mmid_count{0};
static std::atomic<int64_t> g_q4p_moeg_shexp_count{0};

static thread_local bool g_q4p_moeg_in_check = false;

int ggml_cuda_q4p_moeg_mode() {
    static const int mode = []() -> int {
        const char * e = std::getenv("GGML_CUDA_Q4P_MOEG");
        if (e == nullptr || e[0] == '\0') {
            return 0;
        }
        if (std::strcmp(e, "check") == 0) {
            return 2;
        }
        return std::atoi(e) != 0 ? 1 : 0;
    }();
    return mode;
}

static bool q4p_moeg_fuse_q8_enabled() {
    static const bool on = []() -> bool {
        const char * e = std::getenv("GGML_CUDA_Q4P_MOEG_FUSE_Q8");
        return e == nullptr || std::atoi(e) != 0;
    }();
    return on;
}

static bool q4p_moeg_shexp_gate_env() {
    static const bool on = []() -> bool {
        const char * e = std::getenv("GGML_CUDA_SHEXP_GATE");
        return e == nullptr || std::atoi(e) != 0;
    }();
    return on;
}

int64_t ggml_cuda_q4p_moeg_count()       { return g_q4p_moeg_count.load(std::memory_order_relaxed); }
int64_t ggml_cuda_q4p_moeg_chain_count() { return g_q4p_moeg_chain_count.load(std::memory_order_relaxed); }
int64_t ggml_cuda_q4p_moeg_mmid_count()  { return g_q4p_moeg_mmid_count.load(std::memory_order_relaxed); }
int64_t ggml_cuda_q4p_moeg_shexp_count() { return g_q4p_moeg_shexp_count.load(std::memory_order_relaxed); }

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

// Per-context static device arrival counters (reset to 0 by last CTA before kernel exit; CUDA-graph replay safe).
static __device__ unsigned int q4p_moeg_q_arrive[Q4P_MOEG_CNT_SLOTS * Q4P_MOEG_MAX_ROUTES * Q4P_MOEG_MAX_QBLOCKS];
static __device__ unsigned int q4p_moeg_dn_arrive[Q4P_MOEG_CNT_SLOTS * Q4P_MOEG_MAX_DNTILES];

static int q4p_moeg_cnt_slot(const ggml_backend_cuda_context & ctx) {
    static std::mutex mtx;
    static std::unordered_map<const ggml_backend_cuda_context *, int> slots;
    std::lock_guard<std::mutex> lock(mtx);
    auto it = slots.find(&ctx);
    if (it != slots.end()) {
        return it->second;
    }
    if ((int) slots.size() >= Q4P_MOEG_CNT_SLOTS) {
        return -1;
    }
    const int slot = (int) slots.size();
    slots.emplace(&ctx, slot);
    return slot;
}

// Compact device-memory hit list (560 B): populated once per layer from ids, reused by gate+up and down.
struct alignas(16) q4p_moeg_hitlist {
    int32_t  n_unique;
    int32_t  n_routes;
    int32_t  expert_id[Q4P_MOEG_MAX_ROUTES];
    uint64_t neg_mask;
    uint8_t  member_start[Q4P_MOEG_MAX_ROUTES];
    uint8_t  member_count[Q4P_MOEG_MAX_ROUTES];
    uint8_t  member_t[Q4P_MOEG_MAX_ROUTES];
    uint8_t  member_k[Q4P_MOEG_MAX_ROUTES];
    float    shexp_sg[Q4P_MOEG_MAX_T];
};

struct q4p_moeg_gu_args {
    const q4p_moeg_hitlist * hit;
    const char *             vx;
    const char *             vgate;
    const block_q8_1 *       vy;
    const float *            x_bias;
    const float *            gate_bias;
    float *                  dst;
    block_q8_1 *             act_q8;
    int                      cnt_slot;
    int                      n_qblocks;
    int                      act_q8_stride_row;
    ggml_glu_op              glu_op;
    float                    glu_limit;
    int                      ncols_x;
    int                      nrows_x;
    int                      n_ids;
    int                      n_tokens;
    uint3                    n_ids_fd;
    uint3                    nchannels_y_fd;
    int                      blocks_per_row;
    int64_t                  stride_row_bytes;
    int64_t                  stride_exp_bytes;
    int                      stride_col_y;
    int                      stride_channel_y;
    int64_t                  stride_col_dst;
    int64_t                  stride_channel_dst;
};

struct q4p_moeg_dn_args {
    const q4p_moeg_hitlist * hit;
    const char *             vx;
    const block_q8_1 *       vy;
    float *                  dn_out;
    const float *            rw;
    const float *            shexp_x;
    float *                  comb_dst;
    int                      cnt_slot;
    int                      ncols_x;
    int                      nrows_x;
    int                      n_ids;
    int                      n_tokens;
    uint3                    n_ids_fd;
    uint3                    nchannels_y_fd;
    int                      blocks_per_row;
    int64_t                  stride_row_bytes;
    int64_t                  stride_exp_bytes;
    int                      stride_col_y;
    int                      stride_channel_y;
    int64_t                  stride_col_dst;
    int64_t                  stride_channel_dst;
    int64_t                  rw_s1;
    int64_t                  rw_s2;
    int64_t                  shexp_x_s1;
    int64_t                  comb_dst_s1;
};

// -----------------------------------------------------------------------------
// Launch 1: Compact unique-expert hit list + optional x->q8_1 quantize + optional shexp_gate dot/sigmoid
// -----------------------------------------------------------------------------

template <bool SWIZZLE_IQ4>
__launch_bounds__(256, 2)
static __global__ void k_q4p_moeg_prep(
        const int32_t * __restrict__ ids,
        const int                    n_ids,
        const int                    n_tokens,
        const uint3                  n_ids_fd,
        const int64_t                ids_stride,
        q4p_moeg_hitlist * __restrict__ hit,
        const float * __restrict__   x_f32,
        void * __restrict__          x_q8,
        const int64_t                ne10,
        const int64_t                s11,
        const int64_t                s12,
        const int64_t                ne10_padded,
        const int                    nchannels_y,
        const int                    n_q8_ctas,
        const float * __restrict__   w_shg,
        const float * __restrict__   y_shg,
        const int64_t                y_shg_s1,
        const int                    K_shg) {
    const int tid = (int) threadIdx.x;
    const int bx  = (int) blockIdx.x;

    // CTA 0: compact unique valid experts & packed (t, k) member lists into hitlist (1 warp).
    if (bx == 0) {
        if (tid >= 32) {
            return;
        }
        const int lane   = tid;
        const int routes = n_ids * n_tokens;

        __shared__ int32_t  s_e[Q4P_MOEG_MAX_ROUTES];
        __shared__ uint8_t  s_t[Q4P_MOEG_MAX_ROUTES];
        __shared__ uint8_t  s_k[Q4P_MOEG_MAX_ROUTES];
        __shared__ int32_t  s_uid[Q4P_MOEG_MAX_ROUTES];
        __shared__ uint64_t s_umask[Q4P_MOEG_MAX_ROUTES];
        __shared__ uint8_t  s_cnt[Q4P_MOEG_MAX_ROUTES];
        __shared__ uint8_t  s_start[Q4P_MOEG_MAX_ROUTES];

        const int r0 = lane;
        const int r1 = lane + 32;
        const uint2 tk0 = fast_div_modulo((uint32_t) r0, n_ids_fd);
        const uint2 tk1 = fast_div_modulo((uint32_t) r1, n_ids_fd);
        const int e0 = (r0 < routes) ? ids[(int64_t) tk0.x * ids_stride + tk0.y] : -2;
        const int e1 = (r1 < routes) ? ids[(int64_t) tk1.x * ids_stride + tk1.y] : -2;

        s_e[r0] = e0;
        s_e[r1] = e1;
        s_t[r0] = (uint8_t) tk0.x;
        s_k[r0] = (uint8_t) tk0.y;
        s_t[r1] = (uint8_t) tk1.x;
        s_k[r1] = (uint8_t) tk1.y;
        __syncwarp();

        const uint64_t neg =
            (uint64_t) __ballot_sync(0xffffffffu, r0 < routes && e0 < 0) |
            ((uint64_t) __ballot_sync(0xffffffffu, r1 < routes && e1 < 0) << 32);

        bool first0 = (r0 < routes && e0 >= 0);
        if (first0) {
            for (int p = 0; p < r0; ++p) {
                if (s_e[p] == e0) {
                    first0 = false;
                    break;
                }
            }
        }
        uint64_t mask0 = 0ull;
        if (first0) {
            for (int q = r0; q < routes; ++q) {
                if (s_e[q] == e0) {
                    mask0 |= (1ull << q);
                }
            }
        }

        bool first1 = (r1 < routes && e1 >= 0);
        if (first1) {
            for (int p = 0; p < r1; ++p) {
                if (s_e[p] == e1) {
                    first1 = false;
                    break;
                }
            }
        }
        uint64_t mask1 = 0ull;
        if (first1) {
            for (int q = r1; q < routes; ++q) {
                if (s_e[q] == e1) {
                    mask1 |= (1ull << q);
                }
            }
        }

        const uint32_t b0 = __ballot_sync(0xffffffffu, first0);
        const uint32_t b1 = __ballot_sync(0xffffffffu, first1);
        const int n0       = __popc(b0);
        const int n_unique = n0 + __popc(b1);

        if (first0) {
            const int u = __popc(b0 & ((1u << lane) - 1u));
            s_uid[u]   = e0;
            s_umask[u] = mask0;
        }
        if (first1) {
            const int u = n0 + __popc(b1 & ((1u << lane) - 1u));
            s_uid[u]   = e1;
            s_umask[u] = mask1;
        }
        __syncwarp();

        if (lane < n_unique) {
            s_cnt[lane] = (uint8_t) __popcll((long long) s_umask[lane]);
        }
        if (lane + 32 < n_unique) {
            s_cnt[lane + 32] = (uint8_t) __popcll((long long) s_umask[lane + 32]);
        }
        __syncwarp();

        if (lane == 0) {
            int acc = 0;
            for (int u = 0; u < n_unique; ++u) {
                s_start[u] = (uint8_t) acc;
                acc += (int) s_cnt[u];
            }
            hit->n_unique = n_unique;
            hit->n_routes = routes;
            hit->neg_mask = neg;
        }
        __syncwarp();

        auto write_unique = [&](const int u) {
            if (u < n_unique) {
                hit->expert_id[u]    = s_uid[u];
                hit->member_start[u] = s_start[u];
                hit->member_count[u] = s_cnt[u];
                uint64_t m = s_umask[u];
                int pos = (int) s_start[u];
                while (m != 0ull) {
                    const int r = __ffsll((long long) m) - 1;
                    m &= m - 1ull;
                    hit->member_t[pos] = s_t[r];
                    hit->member_k[pos] = s_k[r];
                    ++pos;
                }
            }
        };
        write_unique(lane);
        write_unique(lane + 32);
        return;
    }

    // CTAs 1 .. n_q8_ctas: quantize x_f32 -> x_q8 (exact quantize_q8_1_elem<SWIZZLE_IQ4> bytes).
    if (bx <= n_q8_ctas) {
        const int q_cta = bx - 1;
        const int n_blk_per_row = (int) (ne10_padded / 256);
        const int row_idx = q_cta / n_blk_per_row;
        const int blk_x   = q_cta - row_idx * n_blk_per_row;
        const int i1      = row_idx % nchannels_y;
        const int i2      = row_idx / nchannels_y;
        const int64_t i0  = (int64_t) blk_x * 256 + tid;
        const int64_t i_cont = ((int64_t) i2 * nchannels_y + i1) * ne10_padded + i0;
        const int64_t src    = (i0 < ne10) ? ((int64_t) i2 * s12 + (int64_t) i1 * s11 + i0) : -1;
        quantize_q8_1_elem<SWIZZLE_IQ4>(x_f32, x_q8, i_cont, src);
        return;
    }

    // Optional CTAs 1 + n_q8_ctas .. + n_tokens - 1: exact shexp_gate_kernel dot + sigmoid.
    if (w_shg != nullptr) {
        const int t = bx - 1 - n_q8_ctas;
        if (t >= n_tokens) {
            return;
        }
        const float * yt = y_shg + (int64_t) t * y_shg_s1;
        float s = 0.0f;
        for (int k = tid; k < K_shg; k += 256) {
            s += w_shg[k] * yt[k];
        }
        s = warp_reduce_sum<32>(s);
        __shared__ float buf_shg[8];
        if ((tid & 31) == 0) {
            buf_shg[tid >> 5] = s;
        }
        __syncthreads();
        if (tid == 0) {
            float sum = 0.0f;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                sum += buf_shg[i];
            }
            hit->shexp_sg[t] = 1.0f / (1.0f + expf(-sum));
        }
    }
}

#if defined(CP_ASYNC_AVAILABLE)

// -----------------------------------------------------------------------------
// Shared device helpers (exact 0-ULP match to vecdotq.cuh, mul_mat_vec_q, mul_mat_vec_q_moe, k_ink_moe_wsum)
// -----------------------------------------------------------------------------

static __device__ __forceinline__ float q4p_moeg_gu_epilogue(
        float result,
        float gate_value,
        const bool use_gate,
        const q4p_moeg_gu_args & a,
        const int me,
        const int row) {
    const int64_t bias_idx = (int64_t) me * a.stride_channel_dst + row;
    if (a.x_bias) {
        result += a.x_bias[bias_idx];
    }
    if (use_gate) {
        if (a.gate_bias) {
            gate_value += a.gate_bias[bias_idx];
        }
        switch (a.glu_op) {
            case GGML_GLU_OP_SWIGLU:
                result *= ggml_cuda_op_silu_single(gate_value);
                break;
            case GGML_GLU_OP_GEGLU:
                result *= ggml_cuda_op_gelu_single(gate_value);
                break;
            case GGML_GLU_OP_SWIGLU_OAI:
                result = ggml_cuda_op_swiglu_oai_single(gate_value, result);
                break;
            case GGML_GLU_OP_SWIGLU_CLAMP:
                result = ggml_cuda_op_swiglu_clamp_single(gate_value, result, a.glu_limit);
                break;
            default:
                result = result * gate_value;
                break;
        }
    }
    return result;
}

// Decode one block_iq4_xs sub-block (32 weights) ONCE from SMEM and accumulate across M member tokens.
// IS_T1 == true matches mul_mat_vec_q (nwarps=4: __fadd_rn(__fmul_rn(d, s))) bit-for-bit;
// IS_T1 == false matches mul_mat_vec_q_moe (1-warp loop: += d * s) bit-for-bit.
template <int M, bool IS_T1>
static __device__ __forceinline__ void q4p_moeg_iq4xs_acc_sub(
        const block_iq4_xs * __restrict__ bq4,
        const block_q8_1 * __restrict__ vy,
        const int (&y_off)[M],
        const int kby,
        const int sub,
        float (&acc)[M]) {
    const uint2 hdr = *(const uint2 *) bq4;
    const float d_w = __half2float(bq4->d);
    const int ls = (int) (((hdr.y >> (4 * sub)) & 0x0Fu) | (((hdr.x >> (16 + 2 * sub)) & 0x03u) << 4));
    const int ls_m32 = ls - 32;

    const uint2 qs0 = *(const uint2 *) (bq4->qs + 16 * sub + 0);
    const uint2 qs1 = *(const uint2 *) (bq4->qs + 16 * sub + 8);
    const int q4[4] = { (int) qs0.x, (int) qs0.y, (int) qs1.x, (int) qs1.y };

    int sumi[M];
#pragma unroll
    for (int c = 0; c < M; ++c) {
        sumi[c] = 0;
    }

#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int2 v = get_int_from_table_16_interleaved(q4[j], kvalues_iq4nl);
#pragma unroll
        for (int c = 0; c < M; ++c) {
            const block_q8_1 * bq8 = vy + y_off[c] + kby + sub;
            const int u0 = __ldg((const int *) bq8->qs + 2 * j + 0);
            const int u1 = __ldg((const int *) bq8->qs + 2 * j + 1);
            sumi[c] = ggml_cuda_dp4a(v.x, u0, sumi[c]);
            sumi[c] = ggml_cuda_dp4a(v.y, u1, sumi[c]);
        }
    }

#pragma unroll
    for (int c = 0; c < M; ++c) {
        const block_q8_1 * bq8 = vy + y_off[c] + kby + sub;
        const int s = sumi[c] * ls_m32;
        const float d = d_w * __low2float(__ldg(&bq8->ds));
        if constexpr (IS_T1) {
            acc[c] = __fadd_rn(acc[c], __fmul_rn(d, (float) s));
        } else {
            acc[c] += d * (float) s;
        }
    }
}

// Zero negative-id routes for a [cta_row0, cta_row0 + ROWS_PER_CTA) slice (and optional act_q8 block).
template <int ROWS_PER_CTA, bool ZERO_ACT_Q8>
static __device__ __forceinline__ void q4p_moeg_zero_neg_gu(
        const q4p_moeg_gu_args & a,
        const int cta_row0,
        const int tid) {
    uint64_t neg = a.hit->neg_mask;
    while (neg != 0ull) {
        const int r = __ffsll((long long) neg) - 1;
        neg &= neg - 1ull;
        const uint2 tk = fast_div_modulo((uint32_t) r, a.n_ids_fd);
        const int t = (int) tk.x;
        const int k = (int) tk.y;
        float * d = a.dst + (int64_t) k * a.stride_channel_dst + (int64_t) t * a.stride_col_dst + cta_row0;
        for (int i = tid; i < ROWS_PER_CTA; i += 128) {
            if (cta_row0 + i < a.nrows_x) {
                d[i] = 0.0f;
            }
        }
        if constexpr (ZERO_ACT_Q8) {
            constexpr int CTAS_PER_QBLK = 32 / ROWS_PER_CTA;
            if (((int) blockIdx.x & (CTAS_PER_QBLK - 1)) == 0) {
                const int qblk = (int) blockIdx.x / CTAS_PER_QBLK;
                if (tid < 32 && qblk < a.n_qblocks) {
                    block_q8_1 * qb = a.act_q8 + ((int64_t) t * a.n_ids + k) * a.act_q8_stride_row + qblk;
                    qb->qs[tid] = 0;
                    if (tid == 0) {
                        qb->ds = make_half2(0.0f, 0.0f);
                    }
                }
            }
        }
    }
}

// Fused last-CTA act_q8 quantization epilogue (32 rows -> 1 block_q8_1, exact quantize_q8_1_elem<false> math).
template <int CTAS_PER_QBLK>
static __device__ __forceinline__ void q4p_moeg_fuse_act_q8_epilogue(
        const q4p_moeg_gu_args & a,
        const int u,
        const int m_start,
        const int m_cnt,
        const int tid,
        const int warp,
        const int lane) {
    __syncthreads();
    const int qblk = (int) blockIdx.x / CTAS_PER_QBLK;
    __shared__ int s_is_last;
    if (tid == 0) {
        __threadfence();
        const int cnt_idx = (a.cnt_slot * Q4P_MOEG_MAX_ROUTES + u) * Q4P_MOEG_MAX_QBLOCKS + qblk;
        const unsigned int prev = atomicAdd(&q4p_moeg_q_arrive[cnt_idx], 1u);
        if (prev == (unsigned int) (CTAS_PER_QBLK - 1)) {
            atomicExch(&q4p_moeg_q_arrive[cnt_idx], 0u);
            s_is_last = 1;
        } else {
            s_is_last = 0;
        }
    }
    __syncthreads();
    if (!s_is_last) {
        return;
    }

    const int row_base = qblk * 32;
    for (int c = warp; c < m_cnt; c += 4) {
        const int t = (int) __ldg(&a.hit->member_t[m_start + c]);
        const int k = (int) __ldg(&a.hit->member_k[m_start + c]);
        const float * src_row = a.dst + (int64_t) k * a.stride_channel_dst + (int64_t) t * a.stride_col_dst + row_base;
        const float xi = __ldcg(src_row + lane);
        const float amax = warp_reduce_max<32>(fabsf(xi));
        const float d = amax / 127.0f;
        const int8_t q = (amax == 0.0f) ? 0 : (int8_t) roundf(xi / d);
        block_q8_1 * dst_blk = a.act_q8 + ((int64_t) t * a.n_ids + k) * a.act_q8_stride_row + qblk;
        dst_blk->qs[lane] = q;
        const float sum = warp_reduce_sum<32>((float) q);
        if (lane == 0) {
            dst_blk->ds = make_half2(d, d * sum);
        }
    }
}

// -----------------------------------------------------------------------------
// Launch 2 (Fast Path): IQ4_XS K == 2048 grouped gate+up (+ SwiGLU + optional fused act_q8)
// 4 warps (128 threads), 1 warp per row, 8 rows/CTA processed as 2 stages of 4 contiguous rows.
// Each 4-row stage = 4 * 1,088 B = 4,352 B = 34 exact 128-byte cache lines (272 * 16 B).
// Zero cross-warp s_part SMEM, all 4 warps active on reductions/epilogue, 100% bit-identical at T=1..8.
// -----------------------------------------------------------------------------

template <int M, bool USE_GATE, bool IS_T1>
static __device__ __forceinline__ void q4p_moeg_iq4xs_k2048_run(
        const q4p_moeg_gu_args & a,
        const char * vx_e,
        const char * vgate_e,
        const int me,
        const int cta_row0,
        const int m_start,
        const int tid,
        const int warp,
        const int lane,
        char (&buf)[2][4 * 8 * sizeof(block_iq4_xs)]) {
    constexpr int ROW_BYTES = 8 * (int) sizeof(block_iq4_xs); // 1088 B = 68 * 16 B

    int     y_off[M];
    uint8_t col_k[M];
    uint8_t col_t[M];
#pragma unroll
    for (int c = 0; c < M; ++c) {
        const int t = (int) __ldg(&a.hit->member_t[m_start + c]);
        const int k = (int) __ldg(&a.hit->member_k[m_start + c]);
        const uint32_t cy = fastmodulo((uint32_t) k, a.nchannels_y_fd);
        y_off[c] = (int) ((int64_t) cy * a.stride_channel_y + (int64_t) t * a.stride_col_y);
        col_k[c] = (uint8_t) k;
        col_t[c] = (uint8_t) t;
    }

    const int blk0 = lane >> 3;      // 0..3
    const int blk1 = 4 + blk0;       // 4..7
    const int sub  = lane & 7;       // 0..7
    const int kby0 = blk0 * 8;
    const int kby1 = blk1 * 8;

    auto load_4rows = [&](const int stage, const char * base, const int rb) {
        const unsigned int dst_s = ggml_cuda_cvta_generic_to_shared(buf[stage]);
        const char * src = base + (int64_t) rb * ROW_BYTES;
        if (rb + 4 <= a.nrows_x) {
            cp_async_cg_16<128>(dst_s + 16 * tid,         src + 16 * tid);
            cp_async_cg_16<128>(dst_s + 16 * (tid + 128), src + 16 * (tid + 128));
            if (tid < 16) {
                cp_async_cg_16<128>(dst_s + 16 * (tid + 256), src + 16 * (tid + 256));
            }
        } else if (rb < a.nrows_x) {
            const int n_chunks = (a.nrows_x - rb) * 68;
            for (int idx = tid; idx < n_chunks; idx += 128) {
                cp_async_cg_16<128>(dst_s + 16 * idx, src + 16 * idx);
            }
        }
        cp_async_commit_group();
    };

    auto compute_row = [&](const char * stage_buf, const int row) -> float {
        float out_lane = 0.0f;
        if (row < a.nrows_x) {
            float acc[M];
#pragma unroll
            for (int c = 0; c < M; ++c) {
                acc[c] = 0.0f;
            }
            const block_iq4_xs * row_s = (const block_iq4_xs *) (stage_buf + warp * ROW_BYTES);
            q4p_moeg_iq4xs_acc_sub<M, IS_T1>(row_s + blk0, a.vy, y_off, kby0, sub, acc);
            q4p_moeg_iq4xs_acc_sub<M, IS_T1>(row_s + blk1, a.vy, y_off, kby1, sub, acc);
#pragma unroll
            for (int c = 0; c < M; ++c) {
                const float s = warp_reduce_sum<32>(acc[c]);
                if (lane == c) {
                    out_lane = s;
                }
            }
        }
        return out_lane;
    };

    auto store_row = [&](const int row, const float up_v, const float gate_v) {
        if (row < a.nrows_x && lane < M) {
            const float out_v = q4p_moeg_gu_epilogue(up_v, gate_v, USE_GATE, a, me, row);
            int k_out = 0;
            int t_out = 0;
#pragma unroll
            for (int c = 0; c < M; ++c) {
                if (lane == c) {
                    k_out = (int) col_k[c];
                    t_out = (int) col_t[c];
                }
            }
            a.dst[(int64_t) k_out * a.stride_channel_dst + (int64_t) t_out * a.stride_col_dst + row] = out_v;
        }
    };

    const bool has_p1 = (cta_row0 + 4 < a.nrows_x);

    if constexpr (USE_GATE) {
        // Pass 0: rows cta_row0 .. cta_row0 + 3
        load_4rows(0, vx_e, cta_row0);
        load_4rows(1, vgate_e, cta_row0);
        cp_async_wait_group<1>();
        __syncthreads();

        const int row0 = cta_row0 + warp;
        const float up0 = compute_row(buf[0], row0);

        cp_async_wait_group<0>();
        __syncthreads();

        if (has_p1) {
            load_4rows(0, vx_e, cta_row0 + 4);
        }

        const float gate0 = compute_row(buf[1], row0);
        store_row(row0, up0, gate0);

        if (has_p1) {
            // Ensure all warps finish reading buf[1] before loading gate(4..7) into buf[1].
            __syncthreads();
            load_4rows(1, vgate_e, cta_row0 + 4);
            cp_async_wait_group<1>();
            __syncthreads();

            const int row1 = cta_row0 + 4 + warp;
            const float up1 = compute_row(buf[0], row1);

            cp_async_wait_group<0>();
            __syncthreads();

            const float gate1 = compute_row(buf[1], row1);
            store_row(row1, up1, gate1);
        }
    } else {
        load_4rows(0, vx_e, cta_row0);
        if (has_p1) {
            load_4rows(1, vx_e, cta_row0 + 4);
            cp_async_wait_group<1>();
        } else {
            cp_async_wait_group<0>();
        }
        __syncthreads();

        const int row0 = cta_row0 + warp;
        store_row(row0, compute_row(buf[0], row0), 0.0f);

        if (has_p1) {
            cp_async_wait_group<0>();
            __syncthreads();
            const int row1 = cta_row0 + 4 + warp;
            store_row(row1, compute_row(buf[1], row1), 0.0f);
        }
    }
}

#endif // defined(CP_ASYNC_AVAILABLE)

template <bool USE_GATE, bool IS_T1, bool FUSE_ACT_Q8>
__launch_bounds__(128, 4)
static __global__ void k_q4p_moeg_iq4xs_k2048(const q4p_moeg_gu_args a) {
#if defined(CP_ASYNC_AVAILABLE)
    const int warp = (int) threadIdx.y;
    const int lane = (int) threadIdx.x;
    const int tid  = warp * 32 + lane;
    const int cta_row0 = (int) blockIdx.x * 8;
    if (cta_row0 >= a.nrows_x) {
        return;
    }

    const int u = (int) blockIdx.y;
    if (u == 0 && a.hit->neg_mask != 0ull) {
        q4p_moeg_zero_neg_gu<8, FUSE_ACT_Q8>(a, cta_row0, tid);
    }
    if (u >= a.hit->n_unique) {
        return;
    }

    __shared__ __align__(16) char buf[2][4 * 8 * sizeof(block_iq4_xs)];

    const int me      = (int) __ldg(&a.hit->expert_id[u]);
    const int m_start = (int) __ldg(&a.hit->member_start[u]);
    const int m_cnt   = (int) __ldg(&a.hit->member_count[u]);

    const char * vx_e    = a.vx + (int64_t) me * a.stride_exp_bytes;
    const char * vgate_e = USE_GATE ? (a.vgate + (int64_t) me * a.stride_exp_bytes) : nullptr;

    for (int c0 = 0; c0 < m_cnt; c0 += Q4P_MOEG_CHUNK) {
        if (c0 > 0) {
            __syncthreads();
        }
        const int rem = m_cnt - c0;
        const int m   = rem < Q4P_MOEG_CHUNK ? rem : Q4P_MOEG_CHUNK;
        switch (m) {
            case 1: q4p_moeg_iq4xs_k2048_run<1, USE_GATE, IS_T1>(a, vx_e, vgate_e, me, cta_row0, m_start + c0, tid, warp, lane, buf); break;
            case 2: q4p_moeg_iq4xs_k2048_run<2, USE_GATE, IS_T1>(a, vx_e, vgate_e, me, cta_row0, m_start + c0, tid, warp, lane, buf); break;
            case 3: q4p_moeg_iq4xs_k2048_run<3, USE_GATE, IS_T1>(a, vx_e, vgate_e, me, cta_row0, m_start + c0, tid, warp, lane, buf); break;
            case 4: q4p_moeg_iq4xs_k2048_run<4, USE_GATE, IS_T1>(a, vx_e, vgate_e, me, cta_row0, m_start + c0, tid, warp, lane, buf); break;
            default: break;
        }
    }

    if constexpr (FUSE_ACT_Q8) {
        q4p_moeg_fuse_act_q8_epilogue<4>(a, u, m_start, m_cnt, tid, warp, lane);
    }
#else
    GGML_UNUSED(a);
    NO_DEVICE_CODE;
#endif
}

// -----------------------------------------------------------------------------
// Launch 2 (General Path): IQ4_XS K % 512 == 0 (4 warps x 1 row/warp, 4-block K chunks)
// -----------------------------------------------------------------------------

#if defined(CP_ASYNC_AVAILABLE)

template <int M, bool IS_T1>
static __device__ __forceinline__ float q4p_moeg_iq4xs_gen_mat(
        const q4p_moeg_gu_args & a,
        const char * mat_e,
        const int cta_row0,
        const int (&y_off)[M],
        const int tid,
        const int warp,
        const int lane,
        char (&buf)[2][4 * 4 * sizeof(block_iq4_xs)]) {
    constexpr int BLOCK_BYTES  = (int) sizeof(block_iq4_xs); // 136 B
    constexpr int ROW_STRIDE_S = 4 * BLOCK_BYTES;            // 544 B = 34 * 16 B
    const int nchunks      = (a.blocks_per_row + 3) / 4;
    const int blk_in_chunk = lane >> 3;
    const int sub          = lane & 7;

    auto load_chunk = [&](const int stage, const int c_idx) {
        const int kb0  = c_idx * 4;
        const int nblk = (a.blocks_per_row - kb0 < 4) ? (a.blocks_per_row - kb0) : 4; // 2 or 4
        const int row_chunks   = (nblk * BLOCK_BYTES) / 16; // 17 or 34
        const int total_chunks = 4 * row_chunks;            // 68 or 136
        const unsigned int dst_s = ggml_cuda_cvta_generic_to_shared(buf[stage]);
        for (int idx = tid; idx < total_chunks; idx += 128) {
            const int ir  = idx / row_chunks;
            const int ic  = idx - ir * row_chunks;
            const int row = (cta_row0 + ir < a.nrows_x) ? (cta_row0 + ir) : (a.nrows_x - 1);
            const char * src = mat_e + (int64_t) row * a.stride_row_bytes + (int64_t) kb0 * BLOCK_BYTES + ic * 16;
            cp_async_cg_16<128>(dst_s + ir * ROW_STRIDE_S + ic * 16, src);
        }
        cp_async_commit_group();
    };

    float acc[M];
#pragma unroll
    for (int c = 0; c < M; ++c) {
        acc[c] = 0.0f;
    }

    load_chunk(0, 0);
    for (int ci = 0; ci < nchunks; ++ci) {
        const int cur = ci & 1;
        const int nxt = cur ^ 1;
        const bool has_next = (ci + 1 < nchunks);
        if (has_next) {
            load_chunk(nxt, ci + 1);
            cp_async_wait_group<1>();
        } else {
            cp_async_wait_group<0>();
        }
        __syncthreads();

        const int kb0  = ci * 4;
        const int nblk = (a.blocks_per_row - kb0 < 4) ? (a.blocks_per_row - kb0) : 4;
        if (cta_row0 + warp < a.nrows_x && blk_in_chunk < nblk) {
            const block_iq4_xs * bq = (const block_iq4_xs *) (buf[cur] + warp * ROW_STRIDE_S) + blk_in_chunk;
            q4p_moeg_iq4xs_acc_sub<M, IS_T1>(bq, a.vy, y_off, (kb0 + blk_in_chunk) * 8, sub, acc);
        }
        if (has_next) {
            __syncthreads();
        }
    }

    float out_lane = 0.0f;
    if (cta_row0 + warp < a.nrows_x) {
#pragma unroll
        for (int c = 0; c < M; ++c) {
            const float s = warp_reduce_sum<32>(acc[c]);
            if (lane == c) {
                out_lane = s;
            }
        }
    }
    return out_lane;
}

template <int M, bool USE_GATE, bool IS_T1>
static __device__ __forceinline__ void q4p_moeg_iq4xs_gen_run(
        const q4p_moeg_gu_args & a,
        const char * vx_e,
        const char * vgate_e,
        const int me,
        const int cta_row0,
        const int m_start,
        const int tid,
        const int warp,
        const int lane,
        char (&buf)[2][4 * 4 * sizeof(block_iq4_xs)]) {
    int     y_off[M];
    uint8_t col_k[M];
    uint8_t col_t[M];
#pragma unroll
    for (int c = 0; c < M; ++c) {
        const int t = (int) __ldg(&a.hit->member_t[m_start + c]);
        const int k = (int) __ldg(&a.hit->member_k[m_start + c]);
        const uint32_t cy = fastmodulo((uint32_t) k, a.nchannels_y_fd);
        y_off[c] = (int) ((int64_t) cy * a.stride_channel_y + (int64_t) t * a.stride_col_y);
        col_k[c] = (uint8_t) k;
        col_t[c] = (uint8_t) t;
    }

    const float up_val = q4p_moeg_iq4xs_gen_mat<M, IS_T1>(a, vx_e, cta_row0, y_off, tid, warp, lane, buf);
    float gate_val = 0.0f;
    if constexpr (USE_GATE) {
        __syncthreads();
        gate_val = q4p_moeg_iq4xs_gen_mat<M, IS_T1>(a, vgate_e, cta_row0, y_off, tid, warp, lane, buf);
    }
    const int row = cta_row0 + warp;
    if (lane < M && row < a.nrows_x) {
        const float out_v = q4p_moeg_gu_epilogue(up_val, gate_val, USE_GATE, a, me, row);
        int k_out = 0;
        int t_out = 0;
#pragma unroll
        for (int c = 0; c < M; ++c) {
            if (lane == c) {
                k_out = (int) col_k[c];
                t_out = (int) col_t[c];
            }
        }
        a.dst[(int64_t) k_out * a.stride_channel_dst + (int64_t) t_out * a.stride_col_dst + row] = out_v;
    }
}

#endif // defined(CP_ASYNC_AVAILABLE)

template <bool USE_GATE, bool IS_T1, bool FUSE_ACT_Q8>
__launch_bounds__(128, 4)
static __global__ void k_q4p_moeg_iq4xs_gen(const q4p_moeg_gu_args a) {
#if defined(CP_ASYNC_AVAILABLE)
    const int warp = (int) threadIdx.y;
    const int lane = (int) threadIdx.x;
    const int tid  = warp * 32 + lane;
    const int cta_row0 = (int) blockIdx.x * 4;
    if (cta_row0 >= a.nrows_x) {
        return;
    }

    const int u = (int) blockIdx.y;
    if (u == 0 && a.hit->neg_mask != 0ull) {
        q4p_moeg_zero_neg_gu<4, FUSE_ACT_Q8>(a, cta_row0, tid);
    }
    if (u >= a.hit->n_unique) {
        return;
    }

    __shared__ __align__(16) char buf[2][4 * 4 * sizeof(block_iq4_xs)];

    const int me      = (int) __ldg(&a.hit->expert_id[u]);
    const int m_start = (int) __ldg(&a.hit->member_start[u]);
    const int m_cnt   = (int) __ldg(&a.hit->member_count[u]);

    const char * vx_e    = a.vx + (int64_t) me * a.stride_exp_bytes;
    const char * vgate_e = USE_GATE ? (a.vgate + (int64_t) me * a.stride_exp_bytes) : nullptr;

    for (int c0 = 0; c0 < m_cnt; c0 += Q4P_MOEG_CHUNK) {
        if (c0 > 0) {
            __syncthreads();
        }
        const int rem = m_cnt - c0;
        const int m   = rem < Q4P_MOEG_CHUNK ? rem : Q4P_MOEG_CHUNK;
        switch (m) {
            case 1: q4p_moeg_iq4xs_gen_run<1, USE_GATE, IS_T1>(a, vx_e, vgate_e, me, cta_row0, m_start + c0, tid, warp, lane, buf); break;
            case 2: q4p_moeg_iq4xs_gen_run<2, USE_GATE, IS_T1>(a, vx_e, vgate_e, me, cta_row0, m_start + c0, tid, warp, lane, buf); break;
            case 3: q4p_moeg_iq4xs_gen_run<3, USE_GATE, IS_T1>(a, vx_e, vgate_e, me, cta_row0, m_start + c0, tid, warp, lane, buf); break;
            case 4: q4p_moeg_iq4xs_gen_run<4, USE_GATE, IS_T1>(a, vx_e, vgate_e, me, cta_row0, m_start + c0, tid, warp, lane, buf); break;
            default: break;
        }
    }

    if constexpr (FUSE_ACT_Q8) {
        q4p_moeg_fuse_act_q8_epilogue<8>(a, u, m_start, m_cnt, tid, warp, lane);
    }
#else
    GGML_UNUSED(a);
    NO_DEVICE_CODE;
#endif
}

// -----------------------------------------------------------------------------
// Launch 4: Grouped Q4_K down GEMV + optional last-CTA weighted combine (+ optional shexp_gate add)
// -----------------------------------------------------------------------------

#if defined(CP_ASYNC_AVAILABLE)

struct q4p_k4_x {
    int   u[4];
    float d8[2];
    int   su[2];
};

struct q4p_k4_w {
    int    v0[2];
    int    v1[2];
    int    sc[2];
    int    m[2];
    float2 dm;
};

static __device__ __forceinline__ q4p_k4_x q4p_k4_xload(
        const block_q8_1 * __restrict__ bq8_base,
        const int bq8_offset,
        const int q4_lane) {
    q4p_k4_x r;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const block_q8_1 * bq8i = bq8_base + bq8_offset + i;
        r.d8[i] = __low2float(__ldg(&bq8i->ds));
        const int * q8 = (const int *) bq8i->qs + q4_lane;
        r.u[2 * i + 0] = __ldg(q8 + 0);
        r.u[2 * i + 1] = __ldg(q8 + 4);
        r.su[i] = ggml_cuda_dp4a(0x01010101, r.u[2 * i + 1], ggml_cuda_dp4a(0x01010101, r.u[2 * i + 0], 0));
    }
    return r;
}

static __device__ __forceinline__ q4p_k4_w q4p_k4_wload(
        const void * __restrict__ blk_s,
        const int bq8_offset,
        const int q4_lane) {
    q4p_k4_w r;
    const block_q4_K * bq = (const block_q4_K *) blk_s;
    const int * q4 = (const int *) (bq->qs + 16 * bq8_offset + 4 * q4_lane);
    const int v0 = q4[0];
    const int v1 = q4[4];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        r.v0[i] = (v0 >> (4 * i)) & 0x0F0F0F0F;
        r.v1[i] = (v1 >> (4 * i)) & 0x0F0F0F0F;
    }
    const uint16_t * scales = (const uint16_t *) bq->scales;
    const int j  = bq8_offset >> 1;
    const int jm = j & 1;
    const uint32_t s0 = scales[jm + 0];
    const uint32_t s2 = scales[jm + 2];
    const uint32_t s4 = scales[jm + 4];
    const uint32_t hi = (uint32_t) -(int32_t) (j >= 2);
    const uint16_t a0 = (uint16_t) (((s0 & 0x3f3fu) & ~hi) | ((((s4 >> 0) & 0x0f0fu) | ((s0 & 0xc0c0u) >> 2)) & hi));
    const uint16_t a1 = (uint16_t) (((s2 & 0x3f3fu) & ~hi) | ((((s4 >> 4) & 0x0f0fu) | ((s2 & 0xc0c0u) >> 2)) & hi));
    r.sc[0] = (int) (a0 & 0xFFu);
    r.sc[1] = (int) (a0 >> 8);
    r.m[0]  = (int) (a1 & 0xFFu);
    r.m[1]  = (int) (a1 >> 8);
    r.dm    = __half22float2(bq->dm);
    return r;
}

static __device__ __forceinline__ float q4p_k4_dot(const q4p_k4_w & w, const q4p_k4_x & x) {
    float sumf_d = 0.0f;
    float sumf_m = 0.0f;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int dot1 = ggml_cuda_dp4a(w.v1[i], x.u[2 * i + 1], ggml_cuda_dp4a(w.v0[i], x.u[2 * i + 0], 0));
        sumf_d += x.d8[i] * (dot1 * w.sc[i]);
        sumf_m += x.d8[i] * (x.su[i] * w.m[i]);
    }
    return w.dm.x * sumf_d - w.dm.y * sumf_m;
}

template <int N_USED_MAX>
static __device__ __forceinline__ float q4p_moeg_wsum_butterfly(float (&r)[N_USED_MAX]) {
#pragma unroll
    for (int off = N_USED_MAX / 2; off > 0; off >>= 1) {
#pragma unroll
        for (int l = 0; l < off; ++l) {
            r[l] = r[l] + r[l + off];
        }
    }
    return r[0];
}

template <int ROWS_PER_CTA>
static __device__ __forceinline__ void q4p_moeg_zero_neg_dn(
        const q4p_moeg_dn_args & a,
        const int cta_row0,
        const int tid) {
    uint64_t neg = a.hit->neg_mask;
    while (neg != 0ull) {
        const int r = __ffsll((long long) neg) - 1;
        neg &= neg - 1ull;
        const uint2 tk = fast_div_modulo((uint32_t) r, a.n_ids_fd);
        float * d = a.dn_out + (int64_t) tk.y * a.stride_channel_dst + (int64_t) tk.x * a.stride_col_dst + cta_row0;
        for (int i = tid; i < ROWS_PER_CTA; i += 128) {
            if (cta_row0 + i < a.nrows_x) {
                d[i] = 0.0f;
            }
        }
    }
}

// Last-CTA L2-coherent weighted combine (+ optional shexp_gate residual add).
// Exact 0-ULP match to k_ink_moe_wsum_coalesced (+ shexp_gate_kernel).
template <int ROWS_PER_CTA>
static __device__ __forceinline__ void q4p_moeg_dn_combine_write(
        const q4p_moeg_dn_args & a,
        const int cta_row0,
        const int tid,
        const bool all_zero) {
    static_assert(ROWS_PER_CTA == 16 || ROWS_PER_CTA == 4, "expected 16 or 4 rows/CTA");
    const int t     = (ROWS_PER_CTA == 16) ? (tid >> 4) : (tid >> 2);
    const int r_loc = (ROWS_PER_CTA == 16) ? (tid & 15) : (tid & 3);
    const int row   = cta_row0 + r_loc;
    if (t >= a.n_tokens || row >= a.nrows_x) {
        return;
    }

    float sum_v = 0.0f;
    if (!all_zero) {
        if (a.n_ids <= 8) {
            float rv[8];
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                if (k < a.n_ids) {
                    const float ev = __ldcg(a.dn_out + (int64_t) k * a.stride_channel_dst + (int64_t) t * a.stride_col_dst + row);
                    const float wv = __ldg(a.rw + (int64_t) t * a.rw_s2 + (int64_t) k * a.rw_s1);
                    rv[k] = 0.0f + __fmul_rn(ev, wv);
                } else {
                    rv[k] = 0.0f;
                }
            }
            sum_v = q4p_moeg_wsum_butterfly<8>(rv);
        } else {
            float rv[32];
#pragma unroll
            for (int k = 0; k < 32; ++k) {
                if (k < a.n_ids) {
                    const float ev = __ldcg(a.dn_out + (int64_t) k * a.stride_channel_dst + (int64_t) t * a.stride_col_dst + row);
                    const float wv = __ldg(a.rw + (int64_t) t * a.rw_s2 + (int64_t) k * a.rw_s1);
                    rv[k] = 0.0f + __fmul_rn(ev, wv);
                } else {
                    rv[k] = 0.0f;
                }
            }
            sum_v = q4p_moeg_wsum_butterfly<32>(rv);
        }
    }

    if (a.shexp_x != nullptr) {
        const float sg = __ldg(&a.hit->shexp_sg[t]);
        const float sx = __ldg(a.shexp_x + (int64_t) t * a.shexp_x_s1 + row);
        sum_v = __fadd_rn(sum_v, __fmul_rn(sx, sg));
    }
    a.comb_dst[(int64_t) t * a.comb_dst_s1 + row] = sum_v;
}

template <int M>
static __device__ __forceinline__ void q4p_moeg_q4k_k512_run(
        const q4p_moeg_dn_args & a,
        const char * vx_e,
        const int cta_row0,
        const int m_start,
        const int tid,
        const int warp,
        const int lane,
        char (&buf)[4][4 * 2 * sizeof(block_q4_K)]) {
    constexpr int BLOCK_BYTES  = (int) sizeof(block_q4_K); // 144 B
    constexpr int ROW_BYTES    = 2 * BLOCK_BYTES;          // 288 B = 18 * 16 B
    constexpr int ROW_CHUNKS   = ROW_BYTES / 16;           // 18
    constexpr int STAGE_CHUNKS = 4 * ROW_CHUNKS;           // 72 (9 exact 128B cache lines)

    int     y_off[M];
    uint8_t col_k[M];
    uint8_t col_t[M];
#pragma unroll
    for (int c = 0; c < M; ++c) {
        const int t = (int) __ldg(&a.hit->member_t[m_start + c]);
        const int k = (int) __ldg(&a.hit->member_k[m_start + c]);
        const uint32_t cy = fastmodulo((uint32_t) k, a.nchannels_y_fd);
        y_off[c] = (int) ((int64_t) cy * a.stride_channel_y + (int64_t) t * a.stride_col_y);
        col_k[c] = (uint8_t) k;
        col_t[c] = (uint8_t) t;
    }

    const int kbx        = lane >> 4;           // 0 or 1
    const int iqs_half   = lane & 15;           // 0..15
    const int bq8_offset = 2 * (iqs_half >> 2); // 0, 2, 4, 6
    const int q4_lane    = iqs_half & 3;        // 0..3
    const int kby        = kbx * 8;             // 0 or 8

    auto load_stage = [&](const int s) {
        const int rb = cta_row0 + 4 * s;
        if (rb < a.nrows_x) {
            const unsigned int dst_s = ggml_cuda_cvta_generic_to_shared(buf[s]);
            if (rb + 4 <= a.nrows_x) {
                if (tid < STAGE_CHUNKS) {
                    cp_async_cg_16<128>(dst_s + 16 * tid, vx_e + (int64_t) rb * ROW_BYTES + 16 * tid);
                }
            } else {
                if (tid < STAGE_CHUNKS) {
                    const int ir  = tid / ROW_CHUNKS;
                    const int ic  = tid - ir * ROW_CHUNKS;
                    const int row = (rb + ir < a.nrows_x) ? (rb + ir) : (a.nrows_x - 1);
                    cp_async_cg_16<128>(dst_s + 16 * tid, vx_e + (int64_t) row * ROW_BYTES + 16 * ic);
                }
            }
        }
        cp_async_commit_group();
    };

    load_stage(0);
    load_stage(1);

    [[maybe_unused]] q4p_k4_x x_pre[(M <= 2) ? M : 1];

#pragma unroll
    for (int s = 0; s < 4; ++s) {
        if (s == 0) {
            load_stage(2);
            cp_async_wait_group<2>();
        } else if (s == 1) {
            load_stage(3);
            cp_async_wait_group<2>();
        } else if (s == 2) {
            cp_async_wait_group<1>();
        } else {
            cp_async_wait_group<0>();
        }
        __syncthreads();

        if constexpr (M <= 2) if (s == 0) {
#pragma unroll
            for (int c = 0; c < M; ++c) {
                x_pre[c] = q4p_k4_xload(a.vy + y_off[c] + kby, bq8_offset, q4_lane);
            }
        }

        const int row = cta_row0 + 4 * s + warp;
        if (row < a.nrows_x) {
            const char * blk_s = buf[s] + warp * ROW_BYTES + kbx * BLOCK_BYTES;
            const q4p_k4_w w = q4p_k4_wload(blk_s, bq8_offset, q4_lane);

            float out_lane = 0.0f;
#pragma unroll
            for (int c = 0; c < M; ++c) {
                float v;
                if constexpr (M <= 2) {
                    v = 0.0f + q4p_k4_dot(w, x_pre[c]);
                } else {
                    const q4p_k4_x xv = q4p_k4_xload(a.vy + y_off[c] + kby, bq8_offset, q4_lane);
                    v = 0.0f + q4p_k4_dot(w, xv);
                }
                const float red = warp_reduce_sum<32>(v);
                if (lane == c) {
                    out_lane = red;
                }
            }
            if (lane < M) {
                int k_out = 0;
                int t_out = 0;
#pragma unroll
                for (int c = 0; c < M; ++c) {
                    if (lane == c) {
                        k_out = (int) col_k[c];
                        t_out = (int) col_t[c];
                    }
                }
                a.dn_out[(int64_t) k_out * a.stride_channel_dst + (int64_t) t_out * a.stride_col_dst + row] = out_lane;
            }
        }
    }
}

#endif // defined(CP_ASYNC_AVAILABLE)

template <bool WRITE_COMBINE>
__launch_bounds__(128, 4)
static __global__ void k_q4p_moeg_q4k_k512(const q4p_moeg_dn_args a) {
#if defined(CP_ASYNC_AVAILABLE)
    const int warp = (int) threadIdx.y;
    const int lane = (int) threadIdx.x;
    const int tid  = warp * 32 + lane;
    const int tile = (int) blockIdx.x;
    const int cta_row0 = tile * 16;
    if (cta_row0 >= a.nrows_x) {
        return;
    }

    const int u = (int) blockIdx.y;
    const int n_unique = a.hit->n_unique;
    if (u == 0 && a.hit->neg_mask != 0ull) {
        q4p_moeg_zero_neg_dn<16>(a, cta_row0, tid);
    }
    if (n_unique == 0) {
        if constexpr (WRITE_COMBINE) {
            if (u == 0) {
                q4p_moeg_dn_combine_write<16>(a, cta_row0, tid, true);
            }
        }
        return;
    }
    if (u >= n_unique) {
        return;
    }

    __shared__ __align__(16) char buf[4][4 * 2 * sizeof(block_q4_K)];

    const int me      = (int) __ldg(&a.hit->expert_id[u]);
    const int m_start = (int) __ldg(&a.hit->member_start[u]);
    const int m_cnt   = (int) __ldg(&a.hit->member_count[u]);

    const char * vx_e = a.vx + (int64_t) me * a.stride_exp_bytes;

    for (int c0 = 0; c0 < m_cnt; c0 += Q4P_MOEG_CHUNK) {
        if (c0 > 0) {
            __syncthreads();
        }
        const int rem = m_cnt - c0;
        const int m   = rem < Q4P_MOEG_CHUNK ? rem : Q4P_MOEG_CHUNK;
        switch (m) {
            case 1: q4p_moeg_q4k_k512_run<1>(a, vx_e, cta_row0, m_start + c0, tid, warp, lane, buf); break;
            case 2: q4p_moeg_q4k_k512_run<2>(a, vx_e, cta_row0, m_start + c0, tid, warp, lane, buf); break;
            case 3: q4p_moeg_q4k_k512_run<3>(a, vx_e, cta_row0, m_start + c0, tid, warp, lane, buf); break;
            case 4: q4p_moeg_q4k_k512_run<4>(a, vx_e, cta_row0, m_start + c0, tid, warp, lane, buf); break;
            default: break;
        }
    }

    if constexpr (WRITE_COMBINE) {
        __syncthreads();
        __shared__ int s_is_last;
        if (tid == 0) {
            __threadfence();
            const int cnt_idx = a.cnt_slot * Q4P_MOEG_MAX_DNTILES + tile;
            const unsigned int prev = atomicAdd(&q4p_moeg_dn_arrive[cnt_idx], 1u);
            if (prev == (unsigned int) (n_unique - 1)) {
                atomicExch(&q4p_moeg_dn_arrive[cnt_idx], 0u);
                s_is_last = 1;
            } else {
                s_is_last = 0;
            }
        }
        __syncthreads();
        if (s_is_last) {
            q4p_moeg_dn_combine_write<16>(a, cta_row0, tid, false);
        }
    }
#else
    GGML_UNUSED(a);
    NO_DEVICE_CODE;
#endif
}

// -----------------------------------------------------------------------------
// Launch 4 (General Path): Q4_K K % 256 == 0 (4 warps x 1 row/warp, 2-block K chunks)
// -----------------------------------------------------------------------------

#if defined(CP_ASYNC_AVAILABLE)

template <int M, bool IS_T1>
static __device__ __forceinline__ void q4p_moeg_q4k_gen_run(
        const q4p_moeg_dn_args & a,
        const char * vx_e,
        const int cta_row0,
        const int m_start,
        const int tid,
        const int warp,
        const int lane,
        char (&buf)[2][4 * 2 * sizeof(block_q4_K)]) {
    constexpr int BLOCK_BYTES  = (int) sizeof(block_q4_K); // 144 B
    constexpr int ROW_STRIDE_S = 2 * BLOCK_BYTES;          // 288 B

    int     y_off[M];
    uint8_t col_k[M];
    uint8_t col_t[M];
#pragma unroll
    for (int c = 0; c < M; ++c) {
        const int t = (int) __ldg(&a.hit->member_t[m_start + c]);
        const int k = (int) __ldg(&a.hit->member_k[m_start + c]);
        const uint32_t cy = fastmodulo((uint32_t) k, a.nchannels_y_fd);
        y_off[c] = (int) ((int64_t) cy * a.stride_channel_y + (int64_t) t * a.stride_col_y);
        col_k[c] = (uint8_t) k;
        col_t[c] = (uint8_t) t;
    }

    const int nchunks      = (a.blocks_per_row + 1) / 2;
    const int blk_in_chunk = lane >> 4;           // 0 or 1
    const int iqs_half     = lane & 15;           // 0..15
    const int bq8_offset   = 2 * (iqs_half >> 2); // 0, 2, 4, 6
    const int q4_lane      = iqs_half & 3;        // 0..3

    auto load_chunk = [&](const int stage, const int c_idx) {
        const int kb0  = c_idx * 2;
        const int nblk = (a.blocks_per_row - kb0 < 2) ? (a.blocks_per_row - kb0) : 2;
        const int row_chunks   = (nblk * BLOCK_BYTES) / 16; // 9 or 18
        const int total_chunks = 4 * row_chunks;            // 36 or 72 (<= 128)
        const unsigned int dst_s = ggml_cuda_cvta_generic_to_shared(buf[stage]);
        if (tid < total_chunks) {
            const int ir  = tid / row_chunks;
            const int ic  = tid - ir * row_chunks;
            const int row = (cta_row0 + ir < a.nrows_x) ? (cta_row0 + ir) : (a.nrows_x - 1);
            const char * src = vx_e + (int64_t) row * a.stride_row_bytes + (int64_t) kb0 * BLOCK_BYTES + ic * 16;
            cp_async_cg_16<128>(dst_s + ir * ROW_STRIDE_S + ic * 16, src);
        }
        cp_async_commit_group();
    };

    float acc[M];
#pragma unroll
    for (int c = 0; c < M; ++c) {
        acc[c] = 0.0f;
    }

    load_chunk(0, 0);
    for (int ci = 0; ci < nchunks; ++ci) {
        const int cur = ci & 1;
        const int nxt = cur ^ 1;
        const bool has_next = (ci + 1 < nchunks);
        if (has_next) {
            load_chunk(nxt, ci + 1);
            cp_async_wait_group<1>();
        } else {
            cp_async_wait_group<0>();
        }
        __syncthreads();

        const int kb0  = ci * 2;
        const int nblk = (a.blocks_per_row - kb0 < 2) ? (a.blocks_per_row - kb0) : 2;
        if (cta_row0 + warp < a.nrows_x && blk_in_chunk < nblk) {
            const char * blk_s = buf[cur] + warp * ROW_STRIDE_S + blk_in_chunk * BLOCK_BYTES;
            const q4p_k4_w w = q4p_k4_wload(blk_s, bq8_offset, q4_lane);
            const int kby = (kb0 + blk_in_chunk) * 8;
#pragma unroll
            for (int c = 0; c < M; ++c) {
                const q4p_k4_x xv = q4p_k4_xload(a.vy + y_off[c] + kby, bq8_offset, q4_lane);
                const float dv = q4p_k4_dot(w, xv);
                if constexpr (IS_T1) {
                    acc[c] = __fadd_rn(acc[c], dv);
                } else {
                    acc[c] += dv;
                }
            }
        }
        if (has_next) {
            __syncthreads();
        }
    }

    const int row = cta_row0 + warp;
    if (row < a.nrows_x) {
        float out_lane = 0.0f;
#pragma unroll
        for (int c = 0; c < M; ++c) {
            const float s = warp_reduce_sum<32>(acc[c]);
            if (lane == c) {
                out_lane = s;
            }
        }
        if (lane < M) {
            int k_out = 0;
            int t_out = 0;
#pragma unroll
            for (int c = 0; c < M; ++c) {
                if (lane == c) {
                    k_out = (int) col_k[c];
                    t_out = (int) col_t[c];
                }
            }
            a.dn_out[(int64_t) k_out * a.stride_channel_dst + (int64_t) t_out * a.stride_col_dst + row] = out_lane;
        }
    }
}

#endif // defined(CP_ASYNC_AVAILABLE)

template <bool IS_T1, bool WRITE_COMBINE>
__launch_bounds__(128, 4)
static __global__ void k_q4p_moeg_q4k_gen(const q4p_moeg_dn_args a) {
#if defined(CP_ASYNC_AVAILABLE)
    const int warp = (int) threadIdx.y;
    const int lane = (int) threadIdx.x;
    const int tid  = warp * 32 + lane;
    const int tile = (int) blockIdx.x;
    const int cta_row0 = tile * 4;
    if (cta_row0 >= a.nrows_x) {
        return;
    }

    const int u = (int) blockIdx.y;
    const int n_unique = a.hit->n_unique;
    if (u == 0 && a.hit->neg_mask != 0ull) {
        q4p_moeg_zero_neg_dn<4>(a, cta_row0, tid);
    }
    if (n_unique == 0) {
        if constexpr (WRITE_COMBINE) {
            if (u == 0) {
                q4p_moeg_dn_combine_write<4>(a, cta_row0, tid, true);
            }
        }
        return;
    }
    if (u >= n_unique) {
        return;
    }

    __shared__ __align__(16) char buf[2][4 * 2 * sizeof(block_q4_K)];

    const int me      = (int) __ldg(&a.hit->expert_id[u]);
    const int m_start = (int) __ldg(&a.hit->member_start[u]);
    const int m_cnt   = (int) __ldg(&a.hit->member_count[u]);

    const char * vx_e = a.vx + (int64_t) me * a.stride_exp_bytes;

    for (int c0 = 0; c0 < m_cnt; c0 += Q4P_MOEG_CHUNK) {
        if (c0 > 0) {
            __syncthreads();
        }
        const int rem = m_cnt - c0;
        const int m   = rem < Q4P_MOEG_CHUNK ? rem : Q4P_MOEG_CHUNK;
        switch (m) {
            case 1: q4p_moeg_q4k_gen_run<1, IS_T1>(a, vx_e, cta_row0, m_start + c0, tid, warp, lane, buf); break;
            case 2: q4p_moeg_q4k_gen_run<2, IS_T1>(a, vx_e, cta_row0, m_start + c0, tid, warp, lane, buf); break;
            case 3: q4p_moeg_q4k_gen_run<3, IS_T1>(a, vx_e, cta_row0, m_start + c0, tid, warp, lane, buf); break;
            case 4: q4p_moeg_q4k_gen_run<4, IS_T1>(a, vx_e, cta_row0, m_start + c0, tid, warp, lane, buf); break;
            default: break;
        }
    }

    if constexpr (WRITE_COMBINE) {
        __syncthreads();
        __shared__ int s_is_last;
        if (tid == 0) {
            __threadfence();
            const int cnt_idx = a.cnt_slot * Q4P_MOEG_MAX_DNTILES + tile;
            const unsigned int prev = atomicAdd(&q4p_moeg_dn_arrive[cnt_idx], 1u);
            if (prev == (unsigned int) (n_unique - 1)) {
                atomicExch(&q4p_moeg_dn_arrive[cnt_idx], 0u);
                s_is_last = 1;
            } else {
                s_is_last = 0;
            }
        }
        __syncthreads();
        if (s_is_last) {
            q4p_moeg_dn_combine_write<4>(a, cta_row0, tid, false);
        }
    }
#else
    GGML_UNUSED(a);
    NO_DEVICE_CODE;
#endif
}

// -----------------------------------------------------------------------------
// On-GPU bit-exact trap kernels (=check mode)
// -----------------------------------------------------------------------------

static __global__ void k_q4p_moeg_ref_glu(
        const float * __restrict__ gu,
        float * __restrict__ dst,
        const int64_t F,
        const int64_t n_ids,
        const int64_t n_tokens,
        const int64_t gu_s1,
        const int64_t gu_s2,
        const int64_t gate_off_elems,
        const int64_t up_off_elems,
        const ggml_glu_op glu_op,
        const float glu_limit) {
    const int64_t total = F * n_ids * n_tokens;
    const int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) {
        return;
    }
    const int64_t r = idx % F;
    const int64_t q = idx / F;
    const int64_t k = q % n_ids;
    const int64_t t = q / n_ids;
    const int64_t base = t * gu_s2 + k * gu_s1 + r;
    const float gv = gu[base + gate_off_elems];
    const float uv = gu[base + up_off_elems];
    float res = uv;
    switch (glu_op) {
        case GGML_GLU_OP_SWIGLU:       res *= ggml_cuda_op_silu_single(gv); break;
        case GGML_GLU_OP_GEGLU:        res *= ggml_cuda_op_gelu_single(gv); break;
        case GGML_GLU_OP_SWIGLU_OAI:   res  = ggml_cuda_op_swiglu_oai_single(gv, res); break;
        case GGML_GLU_OP_SWIGLU_CLAMP: res  = ggml_cuda_op_swiglu_clamp_single(gv, res, glu_limit); break;
        default:                       res  = res * gv; break;
    }
    dst[idx] = res;
}

static __global__ void k_q4p_moeg_bits_check(
        const uint32_t * ref,
        const uint32_t * actual,
        const int nrows,
        const int nchannels,
        const int ncols,
        const int64_t stride_channel_dst,
        const int64_t stride_col_dst) {
    const int64_t total = (int64_t) nrows * nchannels * ncols;
    const int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) {
        return;
    }
    const int r = (int) (idx % nrows);
    const int64_t q = idx / nrows;
    const int k = (int) (q % nchannels);
    const int t = (int) (q / nchannels);
    const int64_t off_ref = (int64_t) k * stride_channel_dst + (int64_t) t * stride_col_dst + r;
    const int64_t off_act = ((int64_t) t * nchannels + k) * nrows + r;
    if (ref[off_ref] != actual[off_act]) {
        printf("[Q4P-MOEG] mmid bit mismatch at (r=%d, k=%d, t=%d): ref=0x%08x actual=0x%08x\n",
               r, k, t, ref[off_ref], actual[off_act]);
        asm volatile("trap;");
    }
}

static __global__ void k_q4p_moeg_bits_check_2d(
        const uint32_t * ref,
        const uint32_t * actual,
        const int nrows,
        const int ncols,
        const int64_t s1_ref,
        const int64_t s1_act) {
    const int64_t total = (int64_t) nrows * ncols;
    const int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) {
        return;
    }
    const int r = (int) (idx % nrows);
    const int t = (int) (idx / nrows);
    const uint32_t vr = ref[(int64_t) t * s1_ref + r];
    const uint32_t va = actual[(int64_t) t * s1_act + r];
    if (vr != va) {
        printf("[Q4P-MOEG] chain bit mismatch at (r=%d, t=%d): ref=0x%08x actual=0x%08x\n", r, t, vr, va);
        asm volatile("trap;");
    }
}

// -----------------------------------------------------------------------------
// Launch dispatch helpers
// -----------------------------------------------------------------------------

static void q4p_moeg_launch_prep(
        const int32_t * ids,
        const int n_ids,
        const int n_tokens,
        const int64_t ids_stride,
        q4p_moeg_hitlist * hit,
        const float * x_f32,
        void * x_q8,
        const bool swizzle_iq4,
        const int64_t ne10,
        const int64_t s11,
        const int64_t s12,
        const int64_t ne10_padded,
        const int nchannels_y,
        const float * w_shg,
        const float * y_shg,
        const int64_t y_shg_s1,
        const int K_shg,
        cudaStream_t stream) {
    const int n_q8_ctas  = (x_f32 != nullptr && x_q8 != nullptr) ? (int) ((ne10_padded / 256) * nchannels_y * n_tokens) : 0;
    const int n_shg_ctas = (w_shg != nullptr) ? n_tokens : 0;
    const dim3 grid((unsigned) (1 + n_q8_ctas + n_shg_ctas), 1, 1);
    const dim3 block(256, 1, 1);
    const uint3 n_ids_fd = init_fastdiv_values((uint32_t) n_ids);

    if (swizzle_iq4) {
        k_q4p_moeg_prep<true><<<grid, block, 0, stream>>>(
            ids, n_ids, n_tokens, n_ids_fd, ids_stride, hit,
            x_f32, x_q8, ne10, s11, s12, ne10_padded, nchannels_y, n_q8_ctas,
            w_shg, y_shg, y_shg_s1, K_shg);
    } else {
        k_q4p_moeg_prep<false><<<grid, block, 0, stream>>>(
            ids, n_ids, n_tokens, n_ids_fd, ids_stride, hit,
            x_f32, x_q8, ne10, s11, s12, ne10_padded, nchannels_y, n_q8_ctas,
            w_shg, y_shg, y_shg_s1, K_shg);
    }
    CUDA_CHECK(cudaGetLastError());
}

static void q4p_moeg_launch_iq4xs(
        const q4p_moeg_gu_args & a,
        const bool use_gate,
        const bool is_t1,
        const bool fuse_act_q8,
        cudaStream_t stream) {
    const int routes = a.n_ids * a.n_tokens;
    const dim3 block(32, 4, 1);
    const bool fast_k2048 = (a.ncols_x == 2048) && (a.stride_row_bytes == 8 * (int64_t) sizeof(block_iq4_xs));

    if (fast_k2048) {
        const dim3 grid((unsigned) ((a.nrows_x + 7) / 8), (unsigned) routes, 1);
        if (use_gate) {
            if (is_t1) {
                if (fuse_act_q8) { k_q4p_moeg_iq4xs_k2048<true,  true,  true ><<<grid, block, 0, stream>>>(a); }
                else             { k_q4p_moeg_iq4xs_k2048<true,  true,  false><<<grid, block, 0, stream>>>(a); }
            } else {
                if (fuse_act_q8) { k_q4p_moeg_iq4xs_k2048<true,  false, true ><<<grid, block, 0, stream>>>(a); }
                else             { k_q4p_moeg_iq4xs_k2048<true,  false, false><<<grid, block, 0, stream>>>(a); }
            }
        } else {
            if (is_t1) { k_q4p_moeg_iq4xs_k2048<false, true,  false><<<grid, block, 0, stream>>>(a); }
            else       { k_q4p_moeg_iq4xs_k2048<false, false, false><<<grid, block, 0, stream>>>(a); }
        }
    } else {
        const dim3 grid((unsigned) ((a.nrows_x + 3) / 4), (unsigned) routes, 1);
        if (use_gate) {
            if (is_t1) {
                if (fuse_act_q8) { k_q4p_moeg_iq4xs_gen<true,  true,  true ><<<grid, block, 0, stream>>>(a); }
                else             { k_q4p_moeg_iq4xs_gen<true,  true,  false><<<grid, block, 0, stream>>>(a); }
            } else {
                if (fuse_act_q8) { k_q4p_moeg_iq4xs_gen<true,  false, true ><<<grid, block, 0, stream>>>(a); }
                else             { k_q4p_moeg_iq4xs_gen<true,  false, false><<<grid, block, 0, stream>>>(a); }
            }
        } else {
            if (is_t1) { k_q4p_moeg_iq4xs_gen<false, true,  false><<<grid, block, 0, stream>>>(a); }
            else       { k_q4p_moeg_iq4xs_gen<false, false, false><<<grid, block, 0, stream>>>(a); }
        }
    }
    CUDA_CHECK(cudaGetLastError());
}

static void q4p_moeg_launch_q4k(
        const q4p_moeg_dn_args & a,
        const bool is_t1,
        const bool write_combine,
        cudaStream_t stream) {
    const int routes = a.n_ids * a.n_tokens;
    const dim3 block(32, 4, 1);
    const bool fast_k512 = (a.ncols_x == 512) && (a.stride_row_bytes == 2 * (int64_t) sizeof(block_q4_K));

    if (fast_k512) {
        const dim3 grid((unsigned) ((a.nrows_x + 15) / 16), (unsigned) routes, 1);
        if (write_combine) {
            k_q4p_moeg_q4k_k512<true ><<<grid, block, 0, stream>>>(a);
        } else {
            k_q4p_moeg_q4k_k512<false><<<grid, block, 0, stream>>>(a);
        }
    } else {
        const dim3 grid((unsigned) ((a.nrows_x + 3) / 4), (unsigned) routes, 1);
        if (is_t1) {
            if (write_combine) { k_q4p_moeg_q4k_gen<true,  true ><<<grid, block, 0, stream>>>(a); }
            else               { k_q4p_moeg_q4k_gen<true,  false><<<grid, block, 0, stream>>>(a); }
        } else {
            if (write_combine) { k_q4p_moeg_q4k_gen<false, true ><<<grid, block, 0, stream>>>(a); }
            else               { k_q4p_moeg_q4k_gen<false, false><<<grid, block, 0, stream>>>(a); }
        }
    }
    CUDA_CHECK(cudaGetLastError());
}

static bool q4p_moeg_device_ok(const ggml_backend_cuda_context & ctx) {
    const auto & dev = ggml_cuda_info().devices[ctx.device];
    return GGML_CUDA_CC_IS_NVIDIA(dev.cc) && dev.cc >= GGML_CUDA_CC_AMPERE && dev.warp_size == 32;
}

static bool q4p_moeg_overlap(const ggml_tensor * a, const ggml_tensor * b) {
    if (a == nullptr || b == nullptr || a->data == nullptr || b->data == nullptr) {
        return false;
    }
    const char * ap = (const char *) a->data;
    const char * bp = (const char *) b->data;
    return ap < bp + ggml_nbytes(b) && bp < ap + ggml_nbytes(a);
}

static bool q4p_moeg_perm_is_1023(const ggml_tensor * p) {
    if (p == nullptr || p->op != GGML_OP_PERMUTE) {
        return false;
    }
    const int32_t * ax = (const int32_t *) p->op_params;
    return ax[0] == 1 && ax[1] == 0 && ax[2] == 2 && ax[3] == 3;
}

static bool q4p_moeg_glu_op_ok(const ggml_tensor * glu) {
    if (glu == nullptr || glu->op != GGML_OP_GLU) {
        return false;
    }
    if (ggml_get_op_params_i32(glu, 1) != 0) {
        return false; // swapped
    }
    const ggml_glu_op op = ggml_get_glu_op(glu);
    return op == GGML_GLU_OP_SWIGLU || op == GGML_GLU_OP_GEGLU ||
           op == GGML_GLU_OP_SWIGLU_OAI || op == GGML_GLU_OP_SWIGLU_CLAMP;
}

static bool q4p_moeg_bad_padding_clear(const ggml_tensor * w) {
    if (w == nullptr || w->buffer == nullptr) {
        return false;
    }
    return ggml_backend_buffer_get_usage(w->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE &&
           ggml_nbytes(w) != ggml_backend_buffer_get_alloc_size(w->buffer, w) &&
           w->view_src != nullptr;
}

// -----------------------------------------------------------------------------
// Full-chain structural matcher (shared by try_fuse and add_alloc_deps)
// -----------------------------------------------------------------------------

struct q4p_moeg_chain_match {
    bool                 merged_gu = false;
    const ggml_tensor *  w_up      = nullptr;
    const ggml_tensor *  w_gate    = nullptr;
    size_t               w_up_off  = 0;
    size_t               w_gate_off = 0;
    const ggml_tensor *  w_down    = nullptr;
    const ggml_tensor *  x         = nullptr;
    const ggml_tensor *  ids       = nullptr;
    ggml_tensor *        glu       = nullptr;
    ggml_tensor *        down      = nullptr;
    const ggml_tensor *  rw        = nullptr;
    ggml_tensor *        sum       = nullptr;
    ggml_tensor *        moe_out   = nullptr; // RESHAPE(sum) if present
    // Optional shexp_gate tail: MUL_MAT(w_shg, y_shg) -> SIGMOID -> MUL(shexp_x, sig) -> ADD(moe_out, gated)
    const ggml_tensor *  w_shg     = nullptr;
    const ggml_tensor *  y_shg     = nullptr;
    const ggml_tensor *  shexp_x   = nullptr;
    ggml_tensor *        shg_add   = nullptr;
    ggml_tensor *        final_out = nullptr;
    int                  end_idx   = -1;
    // Reference nodes for =check mode
    ggml_tensor *        up_node   = nullptr;
    ggml_tensor *        gate_node = nullptr;
    ggml_tensor *        gu_node   = nullptr;
    ggml_tensor *        v_gate    = nullptr;
    ggml_tensor *        v_up      = nullptr;
};

static bool q4p_moeg_internal_uses_ok(
        const ggml_cgraph * cgraph,
        const int start_idx,
        const int end_idx,
        const ggml_tensor * final_out,
        const ggml_tensor * alias_out = nullptr) {
    // Every node in [start_idx, end_idx] except final_out (and an optional zero-offset view alias like sum->moe_out)
    // must not be flagged OUTPUT and must not be read by any node outside [start_idx, end_idx].
    for (int k = start_idx; k <= end_idx; ++k) {
        const ggml_tensor * t = cgraph->nodes[k];
        if (t == final_out || (alias_out != nullptr && t == alias_out)) {
            continue;
        }
        if ((t->flags & GGML_TENSOR_FLAG_OUTPUT) != 0) {
            return false;
        }
    }
    for (int k = end_idx + 1; k < cgraph->n_nodes; ++k) {
        const ggml_tensor * n = cgraph->nodes[k];
        if (n->op == GGML_OP_NONE) {
            continue;
        }
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            const ggml_tensor * src = n->src[s];
            if (src == nullptr) {
                continue;
            }
            for (int m = start_idx; m <= end_idx; ++m) {
                const ggml_tensor * inner = cgraph->nodes[m];
                if (inner == final_out || (alias_out != nullptr && inner == alias_out)) {
                    continue;
                }
                if (src == inner || src->view_src == inner) {
                    return false;
                }
            }
        }
    }
    return true;
}

static bool q4p_moeg_match_chain_structural(
        const ggml_cgraph * cgraph,
        const int i,
        q4p_moeg_is_view_fn is_view_or_noop,
        q4p_moeg_chain_match & m) {
    m = q4p_moeg_chain_match{};
    if (i < 0 || i + 3 >= cgraph->n_nodes) {
        return false;
    }
    ggml_tensor * n0 = cgraph->nodes[i];
    if (n0->op != GGML_OP_MUL_MAT_ID || n0->src[0] == nullptr || n0->src[1] == nullptr || n0->src[2] == nullptr) {
        return false;
    }
    if (n0->src[0]->type != GGML_TYPE_IQ4_XS || n0->src[1]->type != GGML_TYPE_F32 || n0->type != GGML_TYPE_F32) {
        return false;
    }
    // Strict O(1) T = 1..8 guard (prefill fast-reject).
    const int64_t n_tokens = n0->ne[2];
    const int64_t n_ids    = n0->ne[1];
    if (n_tokens < 1 || n_tokens > Q4P_MOEG_MAX_T || n_ids < 1 || n_ids > 32 || n_ids * n_tokens > Q4P_MOEG_MAX_ROUTES) {
        return false;
    }
    if (n0->ne[3] != 1 || n0->src[0]->ne[3] != 1 || n0->src[1]->ne[3] != 1) {
        return false;
    }

    int after_glu = -1;

    // Variant 1: separate MUL_MAT_ID(gate), MUL_MAT_ID(up), GLU
    if (i + 3 < cgraph->n_nodes &&
            cgraph->nodes[i + 1]->op == GGML_OP_MUL_MAT_ID &&
            cgraph->nodes[i + 2]->op == GGML_OP_GLU) {
        ggml_tensor * n1  = cgraph->nodes[i + 1];
        ggml_tensor * glu = cgraph->nodes[i + 2];
        if (q4p_moeg_glu_op_ok(glu) &&
                ((glu->src[0] == n0 && glu->src[1] == n1) || (glu->src[0] == n1 && glu->src[1] == n0))) {
            ggml_tensor * gate_n = glu->src[0];
            ggml_tensor * up_n   = glu->src[1];
            if (up_n->src[0]->type == GGML_TYPE_IQ4_XS && gate_n->src[0]->type == GGML_TYPE_IQ4_XS &&
                    ggml_are_same_shape(up_n->src[0], gate_n->src[0]) &&
                    ggml_are_same_stride(up_n->src[0], gate_n->src[0]) &&
                    up_n->src[1] == gate_n->src[1] && up_n->src[2] == gate_n->src[2]) {
                m.merged_gu  = false;
                m.w_up       = up_n->src[0];
                m.w_gate     = gate_n->src[0];
                m.w_up_off   = 0;
                m.w_gate_off = 0;
                m.x          = up_n->src[1];
                m.ids        = up_n->src[2];
                m.glu        = glu;
                m.up_node    = up_n;
                m.gate_node  = gate_n;
                after_glu    = i + 2;
            }
        }
    }

    // Variant 2: merged MUL_MAT_ID(gate_up) -> VIEW(gate) -> VIEW(up) -> GLU
    if (after_glu < 0 && i + 4 < cgraph->n_nodes &&
            cgraph->nodes[i + 1]->op == GGML_OP_VIEW &&
            cgraph->nodes[i + 2]->op == GGML_OP_VIEW &&
            cgraph->nodes[i + 3]->op == GGML_OP_GLU) {
        ggml_tensor * v0  = cgraph->nodes[i + 1];
        ggml_tensor * v1  = cgraph->nodes[i + 2];
        ggml_tensor * glu = cgraph->nodes[i + 3];
        if (q4p_moeg_glu_op_ok(glu) &&
                ((glu->src[0] == v0 && glu->src[1] == v1) || (glu->src[0] == v1 && glu->src[1] == v0))) {
            ggml_tensor * vg = glu->src[0];
            ggml_tensor * vu = glu->src[1];
            const int64_t F = n0->ne[0] / 2;
            if ((n0->ne[0] % 2) == 0 && F > 0 &&
                    vg->view_src == n0 && vu->view_src == n0 &&
                    vg->ne[0] == F && vu->ne[0] == F &&
                    vg->ne[1] == n_ids && vu->ne[1] == n_ids &&
                    vg->ne[2] == n_tokens && vu->ne[2] == n_tokens &&
                    vg->nb[1] == n0->nb[1] && vu->nb[1] == n0->nb[1] &&
                    vg->nb[2] == n0->nb[2] && vu->nb[2] == n0->nb[2] &&
                    ((vg->view_offs == 0 && vu->view_offs == (size_t) F * sizeof(float)) ||
                     (vu->view_offs == 0 && vg->view_offs == (size_t) F * sizeof(float)))) {
                m.merged_gu  = true;
                m.w_up       = n0->src[0];
                m.w_gate     = n0->src[0];
                m.w_gate_off = (vg->view_offs == 0) ? 0 : (size_t) F * n0->src[0]->nb[1];
                m.w_up_off   = (vu->view_offs == 0) ? 0 : (size_t) F * n0->src[0]->nb[1];
                m.x          = n0->src[1];
                m.ids        = n0->src[2];
                m.glu        = glu;
                m.gu_node    = n0;
                m.v_gate     = vg;
                m.v_up       = vu;
                after_glu    = i + 3;
            }
        }
    }

    if (after_glu < 0 || after_glu + 1 >= cgraph->n_nodes) {
        return false;
    }

    // Must be immediately followed by Q4_K down MUL_MAT_ID reading glu and same ids.
    ggml_tensor * down = cgraph->nodes[after_glu + 1];
    if (down->op != GGML_OP_MUL_MAT_ID ||
            down->src[0] == nullptr || down->src[0]->type != GGML_TYPE_Q4_K ||
            down->src[1] != m.glu || down->src[2] != m.ids ||
            down->type != GGML_TYPE_F32 || down->ne[3] != 1 || down->src[0]->ne[3] != 1) {
        return false;
    }
    if (!ggml_is_contiguous(m.glu) || !ggml_is_contiguous(down)) {
        return false;
    }

    const int64_t K_gu = m.w_up->ne[0];
    const int64_t F    = m.glu->ne[0];
    const int64_t K_dn = down->src[0]->ne[0];
    const int64_t N_dn = down->src[0]->ne[1];
    if (K_gu <= 0 || K_gu % (2 * QK_K) != 0 || K_gu > INT_MAX ||
            F <= 0 || F > INT_MAX || K_dn != F || K_dn % QK_K != 0 ||
            N_dn <= 0 || N_dn > INT_MAX) {
        return false;
    }
    if (n_tokens == 1 && (K_gu > 4096 || K_dn > 2048)) {
        return false; // 0-ULP T=1 nwarps=4 parity bound
    }
    if (m.x->ne[1] < 1 || m.x->ne[1] > n_ids || m.x->ne[2] != n_tokens ||
            m.ids->type != GGML_TYPE_I32 || m.ids->ne[0] != n_ids || m.ids->ne[1] != n_tokens) {
        return false;
    }
    const int64_t ids_stride = m.ids->nb[1] / (int64_t) ggml_type_size(m.ids->type);
    if (ids_stride < n_ids || ids_stride > INT_MAX / n_tokens) {
        return false;
    }

    m.w_down    = down->src[0];
    m.down      = down;
    m.final_out = down;
    m.end_idx   = after_glu + 1;

    // Optional weighted combine: MUL(down, rw) -> PERMUTE(1,0,2,3) -> CONT -> SUM_ROWS
    const int dn_tiles_fast = (K_dn == 512 && m.w_down->nb[1] == 2 * sizeof(block_q4_K))
        ? (int) ((N_dn + 15) / 16)
        : (int) ((N_dn + 3) / 4);
    if (dn_tiles_fast <= Q4P_MOEG_MAX_DNTILES && after_glu + 5 < cgraph->n_nodes) {
        ggml_tensor * wmul = cgraph->nodes[after_glu + 2];
        if (wmul->op == GGML_OP_MUL && wmul->type == GGML_TYPE_F32 && ggml_is_contiguous(wmul) &&
                wmul->ne[3] == 1 && wmul->src[0] == down && wmul->src[1] != nullptr &&
                ggml_are_same_shape(wmul, down)) {
            const ggml_tensor * rw = wmul->src[1];
            if (rw->type == GGML_TYPE_F32 && rw->nb[0] == sizeof(float) &&
                    rw->ne[0] == 1 && rw->ne[1] == n_ids && rw->ne[2] == n_tokens && rw->ne[3] == 1 &&
                    rw->nb[1] % sizeof(float) == 0 && rw->nb[2] % sizeof(float) == 0) {
                // Scan past PERMUTE / CONT to SUM_ROWS (matches ggml_cuda_try_fuse_ink_moe_wsum).
                for (int j = after_glu + 3; j < cgraph->n_nodes && j <= after_glu + 7; ++j) {
                    ggml_tensor * sum = cgraph->nodes[j];
                    if (sum->op != GGML_OP_SUM_ROWS) {
                        continue;
                    }
                    ggml_tensor * cont = sum->src[0];
                    if (cont == nullptr || cont->op != GGML_OP_CONT || cont->type != GGML_TYPE_F32) {
                        break;
                    }
                    ggml_tensor * perm = cont->src[0];
                    if (!q4p_moeg_perm_is_1023(perm) || perm->src[0] != wmul ||
                            cont->ne[0] != n_ids || cont->ne[1] != N_dn || cont->ne[2] != n_tokens ||
                            !ggml_is_contiguous(sum) || sum->type != GGML_TYPE_F32) {
                        break;
                    }
                    // Verify every node in (after_glu + 2 .. j) is part of {wmul, perm, cont, sum} or view.
                    bool clean = true;
                    for (int k = after_glu + 2; k <= j; ++k) {
                        const ggml_tensor * tk = cgraph->nodes[k];
                        if (tk != wmul && tk != perm && tk != cont && tk != sum && !is_view_or_noop(tk)) {
                            clean = false;
                            break;
                        }
                    }
                    if (!clean) {
                        break;
                    }
                    if (q4p_moeg_internal_uses_ok(cgraph, i, j, sum)) {
                        m.rw        = rw;
                        m.sum       = sum;
                        m.final_out = sum;
                        m.end_idx   = j;

                        // Check optional trailing RESHAPE(sum, N_dn, T) + shexp_gate (only when visible before [VSHX] join).
                        if (j + 1 < cgraph->n_nodes && cgraph->nodes[j + 1]->op == GGML_OP_RESHAPE &&
                                cgraph->nodes[j + 1]->src[0] == sum &&
                                cgraph->nodes[j + 1]->ne[0] == N_dn && cgraph->nodes[j + 1]->ne[1] == n_tokens &&
                                cgraph->nodes[j + 1]->ne[2] == 1 && cgraph->nodes[j + 1]->ne[3] == 1) {
                            ggml_tensor * moe_out = cgraph->nodes[j + 1];
                            m.moe_out = moe_out;
                            if (q4p_moeg_shexp_gate_env() && j + 5 < cgraph->n_nodes) {
                                ggml_tensor * shg_mm  = cgraph->nodes[j + 2];
                                ggml_tensor * shg_sig = cgraph->nodes[j + 3];
                                ggml_tensor * shg_mul = cgraph->nodes[j + 4];
                                ggml_tensor * shg_add = cgraph->nodes[j + 5];
                                if (shg_mm->op == GGML_OP_MUL_MAT &&
                                        shg_mm->src[0] != nullptr && shg_mm->src[0]->type == GGML_TYPE_F32 &&
                                        shg_mm->src[0]->ne[1] == 1 &&
                                        shg_mm->src[1] != nullptr && shg_mm->src[1]->ne[1] == n_tokens &&
                                        shg_sig->op == GGML_OP_UNARY &&
                                        ggml_get_unary_op(shg_sig) == GGML_UNARY_OP_SIGMOID &&
                                        shg_sig->src[0] == shg_mm &&
                                        shg_sig->ne[0] == 1 && shg_sig->ne[1] == n_tokens &&
                                        shg_mul->op == GGML_OP_MUL && shg_mul->src[1] == shg_sig &&
                                        shg_add->op == GGML_OP_ADD &&
                                        ((shg_add->src[0] == moe_out && shg_add->src[1] == shg_mul) ||
                                         (shg_add->src[1] == moe_out && shg_add->src[0] == shg_mul))) {
                                    const ggml_tensor * sx = shg_mul->src[0];
                                    if (ggml_cuda_shexp_gate_supported(shg_mm->src[0], shg_mm->src[1], sx, moe_out, shg_add) &&
                                            q4p_moeg_internal_uses_ok(cgraph, i, j + 5, shg_add)) {
                                        m.w_shg     = shg_mm->src[0];
                                        m.y_shg     = shg_mm->src[1];
                                        m.shexp_x   = sx;
                                        m.shg_add   = shg_add;
                                        m.final_out = shg_add;
                                        m.end_idx   = j + 5;
                                    }
                                }
                            }
                        }
                    }
                    break;
                }
            }
        }
    }

    // If combine did not match, still verify internal uses for gate+up+glu+down alone.
    if (m.sum == nullptr) {
        if (!q4p_moeg_internal_uses_ok(cgraph, i, m.end_idx, m.down)) {
            return false;
        }
    }
    return true;
}

#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

// -----------------------------------------------------------------------------
// Public API: Standalone MUL_MAT_ID grouped dispatch (called from mmvq.cu)
// -----------------------------------------------------------------------------

bool ggml_cuda_q4p_moeg_try_mmid(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        const ggml_tensor * ids,
        ggml_tensor * dst,
        const ggml_cuda_mm_fusion_args_host * fusion,
        float * check_out) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    const int mode = ggml_cuda_q4p_moeg_mode();
    if (mode == 0 || g_q4p_moeg_in_check || ids == nullptr) {
        return false;
    }
    if (!q4p_moeg_device_ok(ctx)) {
        return false;
    }
    const ggml_type type = src0->type;
    // Strict format split: IQ4_XS (gate/up fused & unfused) and Q4_K (down unfused only).
    if (type != GGML_TYPE_IQ4_XS && type != GGML_TYPE_Q4_K) {
        return false;
    }
    const bool has_fusion = fusion != nullptr && (fusion->gate != nullptr || fusion->x_bias != nullptr ||
            fusion->gate_bias != nullptr || fusion->x_scale != nullptr || fusion->gate_scale != nullptr ||
            fusion->shared_up != nullptr);
    if (type == GGML_TYPE_Q4_K && has_fusion) {
        return false; // Q4_K_XL fused gate/up belongs to G4
    }
    if (fusion != nullptr && (fusion->shared_up != nullptr || fusion->x_scale != nullptr || fusion->gate_scale != nullptr)) {
        return false;
    }

    const int64_t ncols_x       = src0->ne[0];
    const int64_t nrows_x       = src0->ne[1];
    const int64_t nchannels_x   = src0->ne[2];
    const int64_t nsamples_x    = src0->ne[3];
    const int64_t nchannels_y   = src1->ne[1];
    const int64_t ncols_dst     = dst->ne[2];
    const int64_t nchannels_dst = dst->ne[1];
    const int64_t nsamples_dst  = dst->ne[3];

    if (nsamples_x != 1 || nsamples_dst != 1 || src1->ne[3] != 1) {
        return false;
    }
    if (ncols_dst < 1 || ncols_dst > Q4P_MOEG_MAX_T ||
            nchannels_dst < 1 || nchannels_dst * ncols_dst > Q4P_MOEG_MAX_ROUTES) {
        return false;
    }
    if (nchannels_x < 1 || nchannels_y < 1 || nchannels_y > nchannels_dst) {
        return false;
    }
    if (ncols_x <= 0 || ncols_x % QK_K != 0 || ncols_x > INT_MAX || nrows_x <= 0 || nrows_x > INT_MAX) {
        return false;
    }
    const int64_t blocks_per_row = ncols_x / QK_K;
    if (type == GGML_TYPE_IQ4_XS && (blocks_per_row % 2 != 0)) {
        return false;
    }
    // 0-ULP T=1 nwarps=4 parity bound
    if (ncols_dst == 1) {
        if (type == GGML_TYPE_IQ4_XS && ncols_x > 4096) {
            return false;
        }
        if (type == GGML_TYPE_Q4_K && ncols_x > 2048) {
            return false;
        }
    }

    const int64_t ids_stride = ids->nb[1] / (int64_t) ggml_type_size(ids->type);
    if (ids_stride < nchannels_dst || ids_stride > INT_MAX / ncols_dst) {
        return false;
    }

    const int64_t bs = (int64_t) ggml_type_size(type);
    const int64_t stride_row_bytes = (int64_t) src0->nb[1];
    const int64_t stride_exp_bytes = (int64_t) src0->nb[2];
    if (((uintptr_t) src0->data % 16) != 0 ||
            (fusion != nullptr && fusion->gate != nullptr && ((uintptr_t) fusion->gate->data % 16) != 0) ||
            (stride_row_bytes % 16) != 0 ||
            (stride_exp_bytes % 16) != 0 ||
            (stride_row_bytes % bs) != 0 ||
            (stride_exp_bytes % bs) != 0) {
        return false;
    }

    const int64_t ne10        = src1->ne[0];
    const int64_t ne10_padded = GGML_PAD(ne10, MATRIX_ROW_PADDING);
    const int64_t s11_q8      = ne10_padded / QK8_1;
    const int64_t s12_q8      = nchannels_y * s11_q8;
    if ((nchannels_y - 1) * s11_q8 + (ncols_dst - 1) * s12_q8 + (ncols_x / QK8_1) > INT_MAX) {
        return false;
    }

    const size_t q8_bytes = (size_t) (ncols_dst * nchannels_y * ne10_padded) * sizeof(block_q8_1) / QK8_1;
    ggml_cuda_pool_alloc<q4p_moeg_hitlist> hit_alloc(ctx.pool(), 1);
    ggml_cuda_pool_alloc<char> q8_alloc(ctx.pool(), q8_bytes);

    cudaStream_t stream = ctx.stream();
    const int64_t s11_f32 = (int64_t) (src1->nb[1] / sizeof(float));
    const int64_t s12_f32 = (int64_t) (src1->nb[2] / sizeof(float));

    // Launch 1: compact hit list + quantize src1 -> q8_1 in parallel.
    q4p_moeg_launch_prep(
        (const int32_t *) ids->data, (int) nchannels_dst, (int) ncols_dst, ids_stride,
        hit_alloc.ptr, (const float *) src1->data, q8_alloc.ptr,
        /*swizzle_iq4=*/type == GGML_TYPE_IQ4_XS,
        ne10, s11_f32, s12_f32, ne10_padded, (int) nchannels_y,
        nullptr, nullptr, 0, 0, stream);

    float * const out_ptr = (check_out != nullptr) ? check_out : (float *) dst->data;
    const int64_t s_ch_dst  = (check_out != nullptr) ? nrows_x : (int64_t) (dst->nb[1] / sizeof(float));
    const int64_t s_col_dst = (check_out != nullptr) ? (nrows_x * nchannels_dst) : (int64_t) (dst->nb[2] / sizeof(float));

    // Launch 2: grouped GEMV over hit list.
    if (type == GGML_TYPE_IQ4_XS) {
        q4p_moeg_gu_args a{};
        a.hit                = hit_alloc.ptr;
        a.vx                 = (const char *) src0->data;
        a.vgate              = (fusion != nullptr && fusion->gate != nullptr) ? (const char *) fusion->gate->data : nullptr;
        a.vy                 = (const block_q8_1 *) q8_alloc.ptr;
        a.x_bias             = (fusion != nullptr && fusion->x_bias != nullptr) ? (const float *) fusion->x_bias->data : nullptr;
        a.gate_bias          = (fusion != nullptr && fusion->gate_bias != nullptr) ? (const float *) fusion->gate_bias->data : nullptr;
        a.dst                = out_ptr;
        a.act_q8             = nullptr;
        a.cnt_slot           = 0;
        a.n_qblocks          = 0;
        a.act_q8_stride_row  = 0;
        a.glu_op             = fusion != nullptr ? fusion->glu_op : GGML_GLU_OP_SWIGLU;
        a.glu_limit          = fusion != nullptr ? fusion->glu_limit : 0.0f;
        a.ncols_x            = (int) ncols_x;
        a.nrows_x            = (int) nrows_x;
        a.n_ids              = (int) nchannels_dst;
        a.n_tokens           = (int) ncols_dst;
        a.n_ids_fd           = init_fastdiv_values((uint32_t) nchannels_dst);
        a.nchannels_y_fd     = init_fastdiv_values((uint32_t) nchannels_y);
        a.blocks_per_row     = (int) blocks_per_row;
        a.stride_row_bytes   = stride_row_bytes;
        a.stride_exp_bytes   = stride_exp_bytes;
        a.stride_col_y       = (int) s12_q8;
        a.stride_channel_y   = (int) s11_q8;
        a.stride_col_dst     = s_col_dst;
        a.stride_channel_dst = s_ch_dst;

        q4p_moeg_launch_iq4xs(a, /*use_gate=*/a.vgate != nullptr, /*is_t1=*/ncols_dst == 1, /*fuse_act_q8=*/false, stream);
    } else {
        q4p_moeg_dn_args a{};
        a.hit                = hit_alloc.ptr;
        a.vx                 = (const char *) src0->data;
        a.vy                 = (const block_q8_1 *) q8_alloc.ptr;
        a.dn_out             = out_ptr;
        a.rw                 = nullptr;
        a.shexp_x            = nullptr;
        a.comb_dst           = nullptr;
        a.cnt_slot           = 0;
        a.ncols_x            = (int) ncols_x;
        a.nrows_x            = (int) nrows_x;
        a.n_ids              = (int) nchannels_dst;
        a.n_tokens           = (int) ncols_dst;
        a.n_ids_fd           = init_fastdiv_values((uint32_t) nchannels_dst);
        a.nchannels_y_fd     = init_fastdiv_values((uint32_t) nchannels_y);
        a.blocks_per_row     = (int) blocks_per_row;
        a.stride_row_bytes   = stride_row_bytes;
        a.stride_exp_bytes   = stride_exp_bytes;
        a.stride_col_y       = (int) s12_q8;
        a.stride_channel_y   = (int) s11_q8;
        a.stride_col_dst     = s_col_dst;
        a.stride_channel_dst = s_ch_dst;

        q4p_moeg_launch_q4k(a, /*is_t1=*/ncols_dst == 1, /*write_combine=*/false, stream);
    }

    g_q4p_moeg_count.fetch_add(1, std::memory_order_relaxed);
    g_q4p_moeg_mmid_count.fetch_add(1, std::memory_order_relaxed);
    return true;
#else
    GGML_UNUSED_VARS(ctx, src0, src1, ids, dst, fusion, check_out);
    return false;
#endif
}

void ggml_cuda_q4p_moeg_bits_check(
        const float * ref,
        const float * actual,
        const int64_t nrows,
        const int64_t nchannels,
        const int64_t ncols,
        const int64_t stride_channel_dst,
        const int64_t stride_col_dst,
        cudaStream_t stream) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    const int64_t total = nrows * nchannels * ncols;
    if (total <= 0) {
        return;
    }
    const dim3 grid((unsigned) ((total + 255) / 256), 1, 1);
    const dim3 block(256, 1, 1);
    k_q4p_moeg_bits_check<<<grid, block, 0, stream>>>(
        (const uint32_t *) ref, (const uint32_t *) actual,
        (int) nrows, (int) nchannels, (int) ncols, stride_channel_dst, stride_col_dst);
    CUDA_CHECK(cudaGetLastError());
#else
    GGML_UNUSED_VARS(ref, actual, nrows, nchannels, ncols, stride_channel_dst, stride_col_dst, stream);
#endif
}

// -----------------------------------------------------------------------------
// Public API: Full Routed-Expert Chain Fusion (called from ggml_cuda_try_fuse)
// -----------------------------------------------------------------------------

int ggml_cuda_try_fuse_q4p_moeg(
        ggml_backend_cuda_context & ctx,
        const ggml_cgraph * cgraph,
        const int node_idx,
        q4p_moeg_is_view_fn is_view_or_noop,
        q4p_moeg_is_local_fn is_local,
        q4p_moeg_moe_cache_fn moe_cache_supports) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    const int mode = ggml_cuda_q4p_moeg_mode();
    if (mode == 0 || g_q4p_moeg_in_check) {
        return -1;
    }
    if (!ctx.stream_context().concurrent_events.empty() || !q4p_moeg_device_ok(ctx)) {
        return -1;
    }

    q4p_moeg_chain_match m;
    if (!q4p_moeg_match_chain_structural(cgraph, node_idx, is_view_or_noop, m)) {
        return -1;
    }

    // Refuse moe-cache device-table tensors, rotated weights, or bad compute-buffer padding.
    if (moe_cache_supports != nullptr) {
        if (m.merged_gu) {
            if (moe_cache_supports(m.gu_node, ctx.device)) {
                return -1;
            }
        } else {
            if (moe_cache_supports(m.up_node, ctx.device) || moe_cache_supports(m.gate_node, ctx.device)) {
                return -1;
            }
        }
        if (moe_cache_supports(m.down, ctx.device)) {
            return -1;
        }
    }
    if (q4p_moeg_bad_padding_clear(m.w_up) || q4p_moeg_bad_padding_clear(m.w_gate) || q4p_moeg_bad_padding_clear(m.w_down)) {
        return -1;
    }

    // All tensors must reside on this CUDA device.
    const ggml_tensor * check_local[] = {
        m.w_up, m.w_gate, m.w_down, m.x, m.ids, m.glu, m.down,
        m.rw, m.sum, m.w_shg, m.y_shg, m.shexp_x, m.shg_add
    };
    for (const ggml_tensor * t : check_local) {
        if (t != nullptr && !is_local(ctx, t)) {
            return -1;
        }
    }

    // 16-byte alignment checks for cp.async.cg.16.
    const char * vx_up_ptr   = (const char *) m.w_up->data   + m.w_up_off;
    const char * vx_gate_ptr = (const char *) m.w_gate->data + m.w_gate_off;
    const char * vx_dn_ptr   = (const char *) m.w_down->data;
    if (((uintptr_t) vx_up_ptr % 16) != 0 || ((uintptr_t) vx_gate_ptr % 16) != 0 || ((uintptr_t) vx_dn_ptr % 16) != 0 ||
            (m.w_up->nb[1] % 16) != 0 || (m.w_up->nb[2] % 16) != 0 ||
            (m.w_down->nb[1] % 16) != 0 || (m.w_down->nb[2] % 16) != 0) {
        return -1;
    }

    // Check buffer overlap between live inputs, internal scratch (glu/down), and final_out.
    const ggml_tensor * live_inputs[] = { m.w_up, m.w_gate, m.w_down, m.x, m.ids, m.rw, m.w_shg, m.y_shg };
    for (const ggml_tensor * rd : live_inputs) {
        if (rd == nullptr) {
            continue;
        }
        if (q4p_moeg_overlap(m.glu, rd) || q4p_moeg_overlap(m.down, rd) || q4p_moeg_overlap(m.final_out, rd)) {
            return -1;
        }
    }
    if (q4p_moeg_overlap(m.glu, m.down)) {
        return -1;
    }
    if (m.final_out != m.down && (q4p_moeg_overlap(m.final_out, m.glu) || q4p_moeg_overlap(m.final_out, m.down))) {
        return -1;
    }
    if (m.shexp_x != nullptr) {
        if (q4p_moeg_overlap(m.glu, m.shexp_x) || q4p_moeg_overlap(m.down, m.shexp_x)) {
            return -1;
        }
        // In-place add (final_out == shexp_x with same stride) is safe because each thread reads shexp_x[t, row] once.
        if (q4p_moeg_overlap(m.final_out, m.shexp_x) &&
                !(m.final_out->data == m.shexp_x->data && ggml_are_same_stride(m.final_out, m.shexp_x))) {
            return -1;
        }
    }

    const int64_t K_gu     = m.w_up->ne[0];
    const int64_t F        = m.glu->ne[0];
    const int64_t N_dn     = m.w_down->ne[1];
    const int64_t n_ids    = m.down->ne[1];
    const int64_t n_tokens = m.down->ne[2];
    const int64_t nch_y_gu = m.x->ne[1];
    const int64_t ids_s1   = (int64_t) (m.ids->nb[1] / ggml_type_size(m.ids->type));

    const int64_t K_gu_pad = GGML_PAD(K_gu, MATRIX_ROW_PADDING);
    const int64_t F_pad    = GGML_PAD(F, MATRIX_ROW_PADDING);
    const int64_t s11_gu   = K_gu_pad / QK8_1;
    const int64_t s12_gu   = nch_y_gu * s11_gu;
    const int64_t s11_dn   = F_pad / QK8_1;
    const int64_t s12_dn   = n_ids * s11_dn;
    if ((nch_y_gu - 1) * s11_gu + (n_tokens - 1) * s12_gu + (K_gu / QK8_1) > INT_MAX ||
            (n_ids - 1) * s11_dn + (n_tokens - 1) * s12_dn + (F / QK8_1) > INT_MAX) {
        return -1;
    }

    const bool write_combine = (m.sum != nullptr);
    const bool want_fuse_q8  = q4p_moeg_fuse_q8_enabled() && (F == F_pad) && ((F / QK8_1) <= Q4P_MOEG_MAX_QBLOCKS);
    const int  cnt_slot      = (write_combine || want_fuse_q8) ? q4p_moeg_cnt_slot(ctx) : 0;
    if (write_combine && cnt_slot < 0) {
        return -1;
    }
    const bool fuse_act_q8 = want_fuse_q8 && (cnt_slot >= 0);

    cudaStream_t stream = ctx.stream();

    // Check-mode snapshot of shexp_x before any in-place write.
    ggml_cuda_pool_alloc<char> shexp_snap(ctx.pool());
    if (mode == 2 && m.shexp_x != nullptr && m.final_out->data == m.shexp_x->data) {
        const size_t nb_sx = ggml_nbytes(m.shexp_x);
        shexp_snap.alloc(nb_sx);
        CUDA_CHECK(cudaMemcpyAsync(shexp_snap.ptr, m.shexp_x->data, nb_sx, cudaMemcpyDeviceToDevice, stream));
    }

    // Clear compute-buffer padding on weights if test weights live in a COMPUTE buffer.
    auto maybe_clear_pad = [&](const ggml_tensor * w) {
        if (w->buffer != nullptr && ggml_backend_buffer_get_usage(w->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE) {
            const size_t sz_data  = ggml_nbytes(w);
            const size_t sz_alloc = ggml_backend_buffer_get_alloc_size(w->buffer, w);
            if (sz_alloc > sz_data) {
                CUDA_CHECK(cudaMemsetAsync((char *) w->data + sz_data, 0, sz_alloc - sz_data, stream));
            }
        }
    };
    maybe_clear_pad(m.w_up);
    if (m.w_gate != m.w_up) {
        maybe_clear_pad(m.w_gate);
    }
    maybe_clear_pad(m.w_down);

    // Pool scratch: hitlist + x_q8 (IQ4_XS-swizzled) + act_q8 (Q4_K layout).
    const size_t x_q8_bytes   = (size_t) (n_tokens * nch_y_gu * K_gu_pad) * sizeof(block_q8_1) / QK8_1;
    const size_t act_q8_bytes = (size_t) (n_tokens * n_ids * F_pad)       * sizeof(block_q8_1) / QK8_1;

    // Optional q8_cache hit for x (e.g., when GGML_CUDA_HC_UP_Q8=1 pre-quantized cur for IQ4_XS).
    const ggml_tensor * q8_key = (m.x->view_src != nullptr && m.x->view_offs == 0 &&
        ggml_nelements(m.x->view_src) == ggml_nelements(m.x)) ? m.x->view_src : m.x;
    char * x_q8_cached = (nch_y_gu == 1 && ggml_is_contiguous(m.x) && ggml_cuda_q8_cacheable(ctx, x_q8_bytes))
        ? ggml_cuda_q8_cache_lookup(ctx, q8_key, GGML_TYPE_IQ4_XS, x_q8_bytes, K_gu_pad)
        : nullptr;

    ggml_cuda_pool_alloc<q4p_moeg_hitlist> hit_alloc(ctx.pool(), 1);
    ggml_cuda_pool_alloc<char> x_q8_alloc(ctx.pool());
    ggml_cuda_pool_alloc<char> act_q8_alloc(ctx.pool(), act_q8_bytes);

    char * x_q8_ptr = x_q8_cached;
    if (x_q8_ptr == nullptr) {
        x_q8_ptr = x_q8_alloc.alloc(x_q8_bytes);
    }

    // Launch 1: hit list + x -> x_q8 (unless cached) + optional shexp_gate dot/sigmoid.
    q4p_moeg_launch_prep(
        (const int32_t *) m.ids->data, (int) n_ids, (int) n_tokens, ids_s1,
        hit_alloc.ptr,
        (x_q8_cached == nullptr) ? (const float *) m.x->data : nullptr,
        x_q8_ptr,
        /*swizzle_iq4=*/true,
        K_gu, (int64_t) (m.x->nb[1] / sizeof(float)), (int64_t) (m.x->nb[2] / sizeof(float)),
        K_gu_pad, (int) nch_y_gu,
        m.w_shg != nullptr ? (const float *) m.w_shg->data : nullptr,
        m.y_shg != nullptr ? (const float *) m.y_shg->data : nullptr,
        m.y_shg != nullptr ? (int64_t) (m.y_shg->nb[1] / sizeof(float)) : 0,
        m.w_shg != nullptr ? (int) m.w_shg->ne[0] : 0,
        stream);

    // Launch 2: grouped IQ4_XS gate+up + GLU (+ optional fused 4-CTA act_q8 epilogue).
    q4p_moeg_gu_args gu_a{};
    gu_a.hit                = hit_alloc.ptr;
    gu_a.vx                 = vx_up_ptr;
    gu_a.vgate              = vx_gate_ptr;
    gu_a.vy                 = (const block_q8_1 *) x_q8_ptr;
    gu_a.x_bias             = nullptr;
    gu_a.gate_bias          = nullptr;
    gu_a.dst                = (float *) m.glu->data;
    gu_a.act_q8             = fuse_act_q8 ? (block_q8_1 *) act_q8_alloc.ptr : nullptr;
    gu_a.cnt_slot           = cnt_slot;
    gu_a.n_qblocks          = (int) (F / QK8_1);
    gu_a.act_q8_stride_row  = (int) s11_dn;
    gu_a.glu_op             = ggml_get_glu_op(m.glu);
    gu_a.glu_limit          = ggml_get_op_params_f32(m.glu, 3);
    gu_a.ncols_x            = (int) K_gu;
    gu_a.nrows_x            = (int) F;
    gu_a.n_ids              = (int) n_ids;
    gu_a.n_tokens           = (int) n_tokens;
    gu_a.n_ids_fd           = init_fastdiv_values((uint32_t) n_ids);
    gu_a.nchannels_y_fd     = init_fastdiv_values((uint32_t) nch_y_gu);
    gu_a.blocks_per_row     = (int) (K_gu / QK_K);
    gu_a.stride_row_bytes   = (int64_t) m.w_up->nb[1];
    gu_a.stride_exp_bytes   = (int64_t) m.w_up->nb[2];
    gu_a.stride_col_y       = (int) s12_gu;
    gu_a.stride_channel_y   = (int) s11_gu;
    gu_a.stride_col_dst     = (int64_t) (m.glu->nb[2] / sizeof(float));
    gu_a.stride_channel_dst = (int64_t) (m.glu->nb[1] / sizeof(float));

    q4p_moeg_launch_iq4xs(gu_a, /*use_gate=*/true, /*is_t1=*/n_tokens == 1, fuse_act_q8, stream);

    // Optional Launch 3 (only if fused act_q8 epilogue is disabled or F % MATRIX_ROW_PADDING != 0):
    if (!fuse_act_q8) {
        quantize_row_q8_1_cuda(
            (const float *) m.glu->data, nullptr, act_q8_alloc.ptr, GGML_TYPE_Q4_K,
            F, (int64_t) (m.glu->nb[1] / sizeof(float)), (int64_t) (m.glu->nb[2] / sizeof(float)),
            (int64_t) (m.glu->nb[3] / sizeof(float)), F_pad, n_ids, n_tokens, 1, stream);
    }

    // Launch 4 (or 3): grouped Q4_K down + optional last-CTA weighted combine (+ optional shexp_gate add).
    q4p_moeg_dn_args dn_a{};
    dn_a.hit                = hit_alloc.ptr;
    dn_a.vx                 = vx_dn_ptr;
    dn_a.vy                 = (const block_q8_1 *) act_q8_alloc.ptr;
    dn_a.dn_out             = (float *) m.down->data;
    dn_a.rw                 = m.rw != nullptr ? (const float *) m.rw->data : nullptr;
    dn_a.shexp_x            = m.shexp_x != nullptr ? (const float *) m.shexp_x->data : nullptr;
    dn_a.comb_dst           = write_combine ? (float *) m.final_out->data : nullptr;
    dn_a.cnt_slot           = cnt_slot;
    dn_a.ncols_x            = (int) F;
    dn_a.nrows_x            = (int) N_dn;
    dn_a.n_ids              = (int) n_ids;
    dn_a.n_tokens           = (int) n_tokens;
    dn_a.n_ids_fd           = init_fastdiv_values((uint32_t) n_ids);
    dn_a.nchannels_y_fd     = init_fastdiv_values((uint32_t) n_ids);
    dn_a.blocks_per_row     = (int) (F / QK_K);
    dn_a.stride_row_bytes   = (int64_t) m.w_down->nb[1];
    dn_a.stride_exp_bytes   = (int64_t) m.w_down->nb[2];
    dn_a.stride_col_y       = (int) s12_dn;
    dn_a.stride_channel_y   = (int) s11_dn;
    dn_a.stride_col_dst     = (int64_t) (m.down->nb[2] / sizeof(float));
    dn_a.stride_channel_dst = (int64_t) (m.down->nb[1] / sizeof(float));
    dn_a.rw_s1              = m.rw != nullptr ? (int64_t) (m.rw->nb[1] / sizeof(float)) : 0;
    dn_a.rw_s2              = m.rw != nullptr ? (int64_t) (m.rw->nb[2] / sizeof(float)) : 0;
    dn_a.shexp_x_s1         = m.shexp_x != nullptr ? (int64_t) (m.shexp_x->nb[1] / sizeof(float)) : 0;
    dn_a.comb_dst_s1        = (m.shg_add != nullptr)
        ? (int64_t) (m.shg_add->nb[1] / sizeof(float))
        : (write_combine ? N_dn : 0);

    q4p_moeg_launch_q4k(dn_a, /*is_t1=*/n_tokens == 1, write_combine, stream);

    // =check mode: run the exact unmodified base CUDA ops into pool scratch and trap on any 1-bit diff.
    if (mode == 2) {
        const size_t out_bytes = ggml_nbytes(m.final_out);
        ggml_cuda_pool_alloc<char> moeg_snap(ctx.pool(), out_bytes);
        CUDA_CHECK(cudaMemcpyAsync(moeg_snap.ptr, m.final_out->data, out_bytes, cudaMemcpyDeviceToDevice, stream));

        ggml_cuda_pool_alloc<char> ref_glu_buf(ctx.pool(), ggml_nbytes(m.glu));
        ggml_cuda_pool_alloc<char> ref_dn_buf(ctx.pool(), ggml_nbytes(m.down));
        ggml_tensor ref_glu  = *m.glu;  ref_glu.data  = ref_glu_buf.ptr;
        ggml_tensor ref_down = *m.down; ref_down.data = ref_dn_buf.ptr;

        g_q4p_moeg_in_check = true;
        {
            if (m.merged_gu) {
                ggml_cuda_pool_alloc<char> ref_gu_buf(ctx.pool(), ggml_nbytes(m.gu_node));
                ggml_tensor ref_gu = *m.gu_node;
                ref_gu.data = ref_gu_buf.ptr;
                ggml_cuda_mul_mat_vec_q(ctx, m.w_up, m.x, m.ids, &ref_gu, nullptr);
                const int64_t total_glu = F * n_ids * n_tokens;
                const dim3 g_glu((unsigned) ((total_glu + 255) / 256), 1, 1);
                k_q4p_moeg_ref_glu<<<g_glu, 256, 0, stream>>>(
                    (const float *) ref_gu_buf.ptr, (float *) ref_glu_buf.ptr,
                    F, n_ids, n_tokens,
                    (int64_t) (ref_gu.nb[1] / sizeof(float)),
                    (int64_t) (ref_gu.nb[2] / sizeof(float)),
                    (int64_t) (m.v_gate->view_offs / sizeof(float)),
                    (int64_t) (m.v_up->view_offs / sizeof(float)),
                    ggml_get_glu_op(m.glu), ggml_get_op_params_f32(m.glu, 3));
                CUDA_CHECK(cudaGetLastError());
            } else {
                ggml_cuda_mm_fusion_args_host fargs{};
                fargs.gate      = m.w_gate;
                fargs.glu_op    = ggml_get_glu_op(m.glu);
                fargs.glu_limit = ggml_get_op_params_f32(m.glu, 3);
                ggml_cuda_mul_mat_vec_q(ctx, m.w_up, m.x, m.ids, &ref_glu, &fargs);
            }
            ggml_cuda_mul_mat_vec_q(ctx, m.w_down, &ref_glu, m.ids, &ref_down, nullptr);
        }
        g_q4p_moeg_in_check = false;

        if (!write_combine) {
            const dim3 g((unsigned) ((N_dn * n_ids * n_tokens + 255) / 256), 1, 1);
            k_q4p_moeg_bits_check<<<g, 256, 0, stream>>>(
                (const uint32_t *) ref_dn_buf.ptr, (const uint32_t *) moeg_snap.ptr,
                (int) N_dn, (int) n_ids, (int) n_tokens,
                (int64_t) (ref_down.nb[1] / sizeof(float)), (int64_t) (ref_down.nb[2] / sizeof(float)));
        } else {
            ggml_cuda_pool_alloc<char> ref_sum_buf(ctx.pool(), ggml_nbytes(m.sum));
            ggml_tensor ref_sum = *m.sum; ref_sum.data = ref_sum_buf.ptr;
            ggml_cuda_ink_moe_wsum(ctx, &ref_down, m.rw, &ref_sum);

            if (m.shg_add != nullptr) {
                ggml_cuda_pool_alloc<char> ref_out_buf(ctx.pool(), out_bytes);
                ggml_tensor ref_out = *m.shg_add; ref_out.data = ref_out_buf.ptr;
                ggml_tensor ref_moe = *m.moe_out; ref_moe.data = ref_sum_buf.ptr;
                ggml_tensor ref_sx  = *m.shexp_x;
                if (shexp_snap.ptr != nullptr) {
                    ref_sx.data = shexp_snap.ptr;
                }
                ggml_cuda_shexp_gate(ctx, m.w_shg, m.y_shg, &ref_sx, &ref_moe, &ref_out);
                const int64_t s1_out = (int64_t) (m.shg_add->nb[1] / sizeof(float));
                const dim3 g((unsigned) ((N_dn * n_tokens + 255) / 256), 1, 1);
                k_q4p_moeg_bits_check_2d<<<g, 256, 0, stream>>>(
                    (const uint32_t *) ref_out_buf.ptr, (const uint32_t *) moeg_snap.ptr,
                    (int) N_dn, (int) n_tokens, s1_out, s1_out);
            } else {
                const dim3 g((unsigned) ((N_dn * n_tokens + 255) / 256), 1, 1);
                k_q4p_moeg_bits_check_2d<<<g, 256, 0, stream>>>(
                    (const uint32_t *) ref_sum_buf.ptr, (const uint32_t *) moeg_snap.ptr,
                    (int) N_dn, (int) n_tokens, N_dn, N_dn);
            }
        }
        CUDA_CHECK(cudaGetLastError());
    }

    g_q4p_moeg_count.fetch_add(1, std::memory_order_relaxed);
    g_q4p_moeg_chain_count.fetch_add(1, std::memory_order_relaxed);
    if (m.shg_add != nullptr) {
        g_q4p_moeg_shexp_count.fetch_add(1, std::memory_order_relaxed);
    }
    return m.end_idx - node_idx;
#else
    GGML_UNUSED_VARS(ctx, cgraph, node_idx, is_view_or_noop, is_local, moe_cache_supports);
    return -1;
#endif
}

void ggml_cuda_q4p_moeg_add_alloc_deps(
        const ggml_cgraph * cgraph,
        void * user_data,
        q4p_moeg_add_alloc_dep_fn add_alloc_dep,
        q4p_moeg_is_view_fn is_view_or_noop) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    if (ggml_cuda_q4p_moeg_mode() == 0 || add_alloc_dep == nullptr) {
        return;
    }
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        const ggml_tensor * n0 = cgraph->nodes[i];
        if (n0->op != GGML_OP_MUL_MAT_ID || n0->src[0] == nullptr || n0->src[0]->type != GGML_TYPE_IQ4_XS) {
            continue;
        }
        // Strict O(1) prefill fast-reject: zero alloc deps at T > 8.
        if (n0->ne[2] < 1 || n0->ne[2] > Q4P_MOEG_MAX_T) {
            continue;
        }
        q4p_moeg_chain_match m;
        if (!q4p_moeg_match_chain_structural(cgraph, i, is_view_or_noop, m)) {
            continue;
        }
        ggml_tensor * out = m.final_out;
        auto keep = [&](const ggml_tensor * t) {
            if (t != nullptr && t != out && t->data == nullptr) {
                add_alloc_dep(user_data, const_cast<ggml_tensor *>(t), out);
            }
        };
        keep(m.x);
        keep(m.ids);
        keep(m.glu);
        keep(m.down);
        keep(m.rw);
        keep(m.w_shg);
        keep(m.y_shg);
        keep(m.shexp_x);
        i = m.end_idx;
    }
#else
    GGML_UNUSED_VARS(cgraph, user_data, add_alloc_dep, is_view_or_noop);
#endif
}
