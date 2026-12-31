#include "q4p-mu.cuh"
#include "q4p-mu-lid.cuh"
#include "qsa-topk-fattn.cuh"
#include "top-k-ampere.cuh"

#include <atomic>
#include <climits>
#include <cstdlib>
#include <cstring>

static bool q4p_mu_env_is_on(const char * v) {
    if (v == nullptr || v[0] == '\0') {
        return false;
    }
    if (strcmp(v, "0") == 0 || strcmp(v, "off") == 0 || strcmp(v, "OFF") == 0 ||
        strcmp(v, "false") == 0 || strcmp(v, "FALSE") == 0 || strcmp(v, "no") == 0 || strcmp(v, "NO") == 0) {
        return false;
    }
    return true;
}

bool ggml_cuda_q4p_mu_enabled() {
    static const bool enabled = [] {
        const char * e = getenv("GGML_CUDA_Q4P_MU");
        if (e != nullptr && e[0] != '\0') {
            return q4p_mu_env_is_on(e);
        }
        const char * alt = getenv("LLAMA_Q4P_MU");
        return q4p_mu_env_is_on(alt);
    }();
    return enabled;
}

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

static __device__ __forceinline__ float q4p_mu_widen_f16(const float v) {
    return !(fabsf(v) <= 65504.0f) ? v : __half2float(__float2half(v));
}

// =================================================================================================
// 1. Direct-gather, range-aware exact multi-user lightning indexer (n_embd=128, n_head=4, mrange)
// =================================================================================================
// Matches lightning_indexer_kernel_exact<128, 4> bit-for-bit:
//  - K values widened through half (for F16 cache rows, __half2float is already exact)
//  - Exact sequential e = 0..127 fmaf(k, q, acc) order
//  - Exact h = 0..3 score += fmaxf(acc[h], 0.0f) * w[h] order
//  - Dead tokens whose [lo, hi) does not intersect [start_kv, start_kv + 64) write -INFINITY and
//    are skipped; tiles with 0 live tokens perform zero K reads.
template <ggml_type TYPE_K>
static __global__ void __launch_bounds__(256, 4) q4p_mu_lightning_indexer_exact_kernel(
        const float * __restrict__   Q,
        const char * __restrict__    K,
        const int32_t * __restrict__ K_rows,
        const float * __restrict__   W,
        const int32_t * __restrict__ M,
        float * __restrict__         dst,
        const int64_t                n_batch,
        const int64_t                n_kv,
        const size_t                 nb1,
        const size_t                 nbq1,
        const size_t                 nbq2,
        const size_t                 nbk2,
        const size_t                 nbw1,
        const size_t                 nbm1) {
    constexpr int K_TILE = 64;
    constexpr int T_TILE = 16;
    constexpr int N_EMBD = 128;
    constexpr int N_HEAD = 4;
    constexpr int CHUNK  = 16;

    const int     tid         = threadIdx.x;
    const int     tx          = tid & 63; // key index within tile (0..63)
    const int     ty          = tid >> 6; // token group (0..3)
    const int64_t start_kv    = (int64_t) blockIdx.x * K_TILE;
    const int64_t start_batch = (int64_t) blockIdx.y * T_TILE;
    const int     t_count     = (int) min((int64_t) T_TILE, n_batch - start_batch);

    __shared__ int32_t s_lo[T_TILE];
    __shared__ int32_t s_hi[T_TILE];
    __shared__ int32_t s_live_t[T_TILE];
    __shared__ int32_t s_dead_t[T_TILE];
    __shared__ int32_t s_n_live;
    __shared__ int32_t s_n_dead;
    __shared__ int32_t s_rows[K_TILE];
    __shared__ float   w_s[T_TILE][N_HEAD];
    // Stride 66 avoids bank conflicts on both cooperative K stores (stride-4 dim) and tx reads.
    __shared__ float   k_s[CHUNK][K_TILE + 2];
    __shared__ float   q_s[T_TILE][N_HEAD][CHUNK];

    if (tid < t_count) {
        const int32_t * mr = (const int32_t *) ((const char *) M + (start_batch + tid) * nbm1);
        s_lo[tid] = mr[0];
        s_hi[tid] = mr[1];
    }
    if (tid < t_count * N_HEAD) {
        const int lt = tid >> 2;
        const int h  = tid & 3;
        w_s[lt][h] = ((const float *) ((const char *) W + (start_batch + lt) * nbw1))[h];
    }
    if (K_rows != nullptr && tid < K_TILE) {
        const int64_t i_kv = start_kv + tid;
        s_rows[tid] = i_kv < n_kv ? K_rows[i_kv] : -1;
    }
    __syncthreads();

    if (tid == 0) {
        int nl = 0;
        int nd = 0;
        const int64_t tile_hi = start_kv + K_TILE;
        for (int lt = 0; lt < t_count; ++lt) {
            const int64_t lo = s_lo[lt];
            const int64_t hi = s_hi[lt];
            if (lo < hi && hi > start_kv && lo < tile_hi) {
                s_live_t[nl++] = lt;
            } else {
                s_dead_t[nd++] = lt;
            }
        }
        s_n_live = nl;
        s_n_dead = nd;
    }
    __syncthreads();

    const int64_t my_kv  = start_kv + tx;
    const int     n_dead = s_n_dead;
    if (my_kv < n_kv) {
        for (int di = ty; di < n_dead; di += 4) {
            const int64_t t = start_batch + s_dead_t[di];
            ((float *) ((char *) dst + t * nb1))[my_kv] = -INFINITY;
        }
    }

    const int n_live = s_n_live;
    if (n_live == 0) {
        return;
    }

    float acc[4][N_HEAD];
#pragma unroll
    for (int slot = 0; slot < 4; ++slot) {
#pragma unroll
        for (int h = 0; h < N_HEAD; ++h) {
            acc[slot][h] = 0.0f;
        }
    }

    const int     k_idx = tid >> 2;
    const int     c4    = (tid & 3) * 4;
    const int64_t kv_i  = start_kv + k_idx;

    for (int e0 = 0; e0 < N_EMBD; e0 += CHUNK) {
        if (e0 > 0) {
            __syncthreads();
        }

        float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
        if (kv_i < n_kv) {
            if constexpr (TYPE_K == GGML_TYPE_F16) {
                const int64_t row_i = K_rows != nullptr ? (int64_t) s_rows[k_idx] : kv_i;
                const half2 * h2p   = (const half2 *) (K + row_i * nbk2 + (size_t) (e0 + c4) * sizeof(half));
                const half2   h0    = h2p[0];
                const half2   h1    = h2p[1];
                v0 = __low2float(h0);
                v1 = __high2float(h0);
                v2 = __low2float(h1);
                v3 = __high2float(h1);
            } else if constexpr (TYPE_K == GGML_TYPE_Q8_0) {
                const int64_t      row_i = K_rows != nullptr ? (int64_t) s_rows[k_idx] : kv_i;
                const block_q8_0 * b     = ((const block_q8_0 *) (K + row_i * nbk2)) + (e0 >> 5);
                const float        d     = __half2float(b->d);
                const int          q0    = (e0 & 16) + c4;
                v0 = q4p_mu_widen_f16((float) b->qs[q0 + 0] * d);
                v1 = q4p_mu_widen_f16((float) b->qs[q0 + 1] * d);
                v2 = q4p_mu_widen_f16((float) b->qs[q0 + 2] * d);
                v3 = q4p_mu_widen_f16((float) b->qs[q0 + 3] * d);
            } else {
                const float4 kv = *(const float4 *) (K + kv_i * nbk2 + (size_t) (e0 + c4) * sizeof(float));
                v0 = q4p_mu_widen_f16(kv.x);
                v1 = q4p_mu_widen_f16(kv.y);
                v2 = q4p_mu_widen_f16(kv.z);
                v3 = q4p_mu_widen_f16(kv.w);
            }
        }
        k_s[c4 + 0][k_idx] = v0;
        k_s[c4 + 1][k_idx] = v1;
        k_s[c4 + 2][k_idx] = v2;
        k_s[c4 + 3][k_idx] = v3;

        if (tid < n_live * 16) {
            const int     li  = tid >> 4;
            const int     h   = (tid >> 2) & 3;
            const int     qc4 = (tid & 3) * 4;
            const int64_t t   = start_batch + s_live_t[li];
            const float4  qv  = *(const float4 *) ((const char *) Q + t * nbq2 + h * nbq1 + (size_t) (e0 + qc4) * sizeof(float));
            q_s[li][h][qc4 + 0] = qv.x;
            q_s[li][h][qc4 + 1] = qv.y;
            q_s[li][h][qc4 + 2] = qv.z;
            q_s[li][h][qc4 + 3] = qv.w;
        }
        __syncthreads();

#pragma unroll 4
        for (int e = 0; e < CHUNK; ++e) {
            const float kv = k_s[e][tx];
#pragma unroll
            for (int slot = 0; slot < 4; ++slot) {
                const int li = ty + slot * 4;
                if (li < n_live) {
                    acc[slot][0] = fmaf(kv, q_s[li][0][e], acc[slot][0]);
                    acc[slot][1] = fmaf(kv, q_s[li][1][e], acc[slot][1]);
                    acc[slot][2] = fmaf(kv, q_s[li][2][e], acc[slot][2]);
                    acc[slot][3] = fmaf(kv, q_s[li][3][e], acc[slot][3]);
                }
            }
        }
    }

    if (my_kv < n_kv) {
#pragma unroll
        for (int slot = 0; slot < 4; ++slot) {
            const int li = ty + slot * 4;
            if (li < n_live) {
                const int     lt = s_live_t[li];
                const int64_t t  = start_batch + lt;
                float score = 0.0f;
#pragma unroll
                for (int h = 0; h < N_HEAD; ++h) {
                    score += fmaxf(acc[slot][h], 0.0f) * w_s[lt][h];
                }
                const bool in_range = (my_kv >= (int64_t) s_lo[lt]) && (my_kv < (int64_t) s_hi[lt]);
                ((float *) ((char *) dst + t * nb1))[my_kv] = in_range ? (score + 0.0f) : -INFINITY;
            }
        }
    }
}

bool ggml_cuda_q4p_mu_lightning_indexer_can_run(
        int                 cc,
        const ggml_tensor * lid,
        ggml_type           eff_k_type) {
    if (!ggml_cuda_q4p_mu_enabled() || !GGML_CUDA_CC_IS_NVIDIA(cc) || lid == nullptr) {
        return false;
    }
    // Respect explicit diagnostic or reduced-precision indexer overrides.
    // Note: q4p_mu intentionally keeps priority for multi-user n_tok in [8..64] when
    // GGML_CUDA_LID_SPLIT16 is unset (default-ON in lightning-indexer.cu); an explicit
    // GGML_CUDA_LID_SPLIT16=1 overrides q4p_mu.
    static const bool lid_override = [] {
        const char * wmma    = getenv("GGML_CUDA_LID_WMMA");
        const char * split16 = getenv("GGML_CUDA_LID_SPLIT16");
        const char * exact   = getenv("GGML_CUDA_LID_EXACT");
        return (wmma != nullptr && wmma[0] == '1') ||
               (split16 != nullptr && atoi(split16) > 0) ||
               (exact != nullptr && atoi(exact) == 2);
    }();
    if (lid_override) {
        return false;
    }
    if (lid->op != GGML_OP_LIGHTNING_INDEXER || lid->type != GGML_TYPE_F32) {
        return false;
    }
    // a WHT-128 rotated Q8_0 pool needs the rotated query; this scorer reads q as is
    if ((lid->op_params[0] & 1) != 0) {
        return false;
    }
    const ggml_tensor * q = lid->src[0];
    const ggml_tensor * k = lid->src[1];
    const ggml_tensor * w = lid->src[2];
    const ggml_tensor * m = lid->src[3];
    if (q == nullptr || k == nullptr || w == nullptr || m == nullptr) {
        return false;
    }
    if (q->type != GGML_TYPE_F32 || k->type != GGML_TYPE_F32 || w->type != GGML_TYPE_F32) {
        return false;
    }
    if (q->ne[0] != 128 || q->ne[1] != 4 || q->ne[2] < 8 || q->ne[2] > 64 || q->ne[3] != 1) {
        return false;
    }
    if (k->ne[0] != 128 || k->ne[1] != 1 || k->ne[3] != 1) {
        return false;
    }
    if (m->type != GGML_TYPE_I32 || m->ne[0] != 2 || m->ne[1] != q->ne[2] || m->ne[2] != 1 || m->ne[3] != 1) {
        return false;
    }
    if (q->nb[0] != sizeof(float) || (q->nb[1] % 16) != 0 || (q->nb[2] % 16) != 0 ||
        w->nb[0] != sizeof(float) || lid->nb[0] != sizeof(float) || m->nb[0] != sizeof(int32_t)) {
        return false;
    }
    if (eff_k_type != GGML_TYPE_F16 && eff_k_type != GGML_TYPE_Q8_0 && eff_k_type != GGML_TYPE_F32) {
        return false;
    }
    if (eff_k_type == GGML_TYPE_F32 && (k->nb[0] != sizeof(float) || (k->nb[2] % 16) != 0)) {
        return false;
    }
    return true;
}

bool ggml_cuda_q4p_mu_lightning_indexer_try(
        ggml_backend_cuda_context &                   ctx,
        ggml_tensor *                                 dst,
        ggml_backend_cuda_context::lid_gather_entry * gather_e) {
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    const ggml_tensor * q = dst->src[0];
    const ggml_tensor * k = dst->src[1];
    const ggml_tensor * w = dst->src[2];
    const ggml_tensor * m = dst->src[3];
    const ggml_type eff_k_type = gather_e != nullptr ? gather_e->cache_type : k->type;

    if (!ggml_cuda_q4p_mu_lightning_indexer_can_run(cc, dst, eff_k_type)) {
        return false;
    }

    const int64_t n_batch = q->ne[2];
    const int64_t n_kv    = k->ne[2];

    const char *    k_ptr  = gather_e != nullptr ? gather_e->base       : (const char *) k->data;
    const size_t    nbk2   = gather_e != nullptr ? gather_e->row_stride : k->nb[2];
    const int32_t * k_rows = gather_e != nullptr ? gather_e->rows       : nullptr;

    if (gather_e != nullptr) {
        GGML_ASSERT(!gather_e->used);
        gather_e->used = true;
    }

    if (n_kv <= 0) {
        return true;
    }

    static std::atomic<bool> logged_idx{false};
    if (!logged_idx.exchange(true, std::memory_order_relaxed)) {
        GGML_LOG_INFO("[Q4P_MU] range-aware multi-user exact lightning indexer engaged (n_batch=%lld, n_kv=%lld, k_type=%s, direct_gather=%d)\n",
            (long long) n_batch, (long long) n_kv, ggml_type_name(eff_k_type), gather_e != nullptr ? 1 : 0);
    }

    const dim3 grid((unsigned) ((n_kv + 63) / 64), (unsigned) ((n_batch + 15) / 16), 1);
    const dim3 block(256, 1, 1);

    if (eff_k_type == GGML_TYPE_F16) {
        const int fast_mode = ggml_cuda_q4p_mu_lid_fast_mode();
        if (fast_mode > 0 && ggml_cuda_q4p_mu_lid_fast_f16_launch(
                (const float *) q->data, k_ptr, k_rows, (const float *) w->data, (const int32_t *) m->data,
                (float *) dst->data, n_batch, n_kv, dst->nb[1], q->nb[1], q->nb[2], nbk2, w->nb[1], m->nb[1], ctx.stream())) {
            static std::atomic<bool> logged_fast{false};
            if (!logged_fast.exchange(true, std::memory_order_relaxed)) {
                GGML_LOG_INFO("[Q4P_MU_LID_FAST] engaged (mode=%d, n_batch=%lld, n_kv=%lld, direct_gather=%d)\n",
                    fast_mode, (long long) n_batch, (long long) n_kv, gather_e != nullptr ? 1 : 0);
            }
            if (fast_mode == 2) {
                const size_t ref_elems = (size_t) n_batch * (size_t) n_kv;
                ggml_cuda_pool_alloc<float> ref_buf(ctx.pool(), ref_elems);
                const size_t ref_nb1 = (size_t) n_kv * sizeof(float);
                q4p_mu_lightning_indexer_exact_kernel<GGML_TYPE_F16><<<grid, block, 0, ctx.stream()>>>(
                    (const float *) q->data, k_ptr, k_rows, (const float *) w->data, (const int32_t *) m->data,
                    ref_buf.get(), n_batch, n_kv, ref_nb1, q->nb[1], q->nb[2], nbk2, w->nb[1], m->nb[1]);
                CUDA_CHECK(cudaGetLastError());
                ggml_cuda_q4p_mu_lid_fast_check(ref_buf.get(), (const char *) dst->data, n_batch, n_kv, dst->nb[1], ctx.stream());
            }
            return true;
        }
        q4p_mu_lightning_indexer_exact_kernel<GGML_TYPE_F16><<<grid, block, 0, ctx.stream()>>>(
            (const float *) q->data, k_ptr, k_rows, (const float *) w->data, (const int32_t *) m->data,
            (float *) dst->data, n_batch, n_kv, dst->nb[1], q->nb[1], q->nb[2], nbk2, w->nb[1], m->nb[1]);
    } else if (eff_k_type == GGML_TYPE_Q8_0) {
        q4p_mu_lightning_indexer_exact_kernel<GGML_TYPE_Q8_0><<<grid, block, 0, ctx.stream()>>>(
            (const float *) q->data, k_ptr, k_rows, (const float *) w->data, (const int32_t *) m->data,
            (float *) dst->data, n_batch, n_kv, dst->nb[1], q->nb[1], q->nb[2], nbk2, w->nb[1], m->nb[1]);
    } else {
        q4p_mu_lightning_indexer_exact_kernel<GGML_TYPE_F32><<<grid, block, 0, ctx.stream()>>>(
            (const float *) q->data, k_ptr, nullptr, (const float *) w->data, (const int32_t *) m->data,
            (float *) dst->data, n_batch, n_kv, dst->nb[1], q->nb[1], q->nb[2], nbk2, w->nb[1], m->nb[1]);
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}

// =================================================================================================
// 2. Range-aware Ampere register/streaming exact top-k for pooled indexer scores
// =================================================================================================
// For score = LIGHTNING_INDEXER(..., pool_mask) where pool_mask is I32 [2, nrows] = [lo, hi), every
// score outside [lo, hi) is guaranteed to be -INFINITY (ord_key == 0x007fffffu).
// When span = hi - lo <= 32768 (e.g. 3 users x 100K -> n_pool = 75,776, span = 25,000 per user),
// each CTA selects strictly over [lo, hi) in 1 register pass instead of 5 streaming passes over all
// 75,776 columns. Handles n_gt_ninf < k (short prompts / all-masked / NaN inside [lo, hi)) with
// exact ascending prefix + mid + suffix emission so output is 100% bit-identical to topk_ampere.
template <int W>
static __device__ __forceinline__ void q4p_mu_warp_scan3(
        int w_gt, int w_eq, int w_nan,
        int * s_warp, int * s_eq, int * s_nan, int * s_tot,
        int & tot_gt, int & tot_eq, int & tot_nan) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if (lane == 0) {
        s_warp[warp] = w_gt;
        s_eq[warp]   = w_eq;
        s_nan[warp]  = w_nan;
    }
    __syncthreads();
    if (warp == 0) {
        int g = lane < W ? s_warp[lane] : 0;
        int e = lane < W ? s_eq[lane]   : 0;
        int n = lane < W ? s_nan[lane]  : 0;
        const int gv = g;
        const int ev = e;
        const int nv = n;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int yg = __shfl_up_sync(0xffffffffu, g, o);
            const int ye = __shfl_up_sync(0xffffffffu, e, o);
            const int yn = __shfl_up_sync(0xffffffffu, n, o);
            if (lane >= o) {
                g += yg;
                e += ye;
                n += yn;
            }
        }
        if (lane < W) {
            s_warp[lane] = g - gv;
            s_eq[lane]   = e - ev;
            s_nan[lane]  = n - nv;
        }
        if (lane == W - 1) {
            s_tot[0] = g;
            s_tot[1] = e;
            s_tot[2] = n;
        }
    }
    __syncthreads();
    tot_gt  = s_tot[0];
    tot_eq  = s_tot[1];
    tot_nan = s_tot[2];
}

template <int BLOCK, int BINS>
static __global__ void __launch_bounds__(BLOCK, 1) q4p_mu_range_topk_kernel(
        const float * __restrict__   src,
        const int32_t * __restrict__ mask,
        int * __restrict__           dst,
        const int                    ncols,
        const int                    k,
        const size_t                 nbm1) {
    constexpr int      W         = BLOCK / 32;
    constexpr int      BPT       = BINS / BLOCK;
    constexpr int      REG_KEYS  = 48;
    constexpr int      SMEM_KEYS = 16;
    constexpr int      MAX_REG   = BLOCK * (REG_KEYS + SMEM_KEYS); // 32768
    constexpr uint32_t KEY_NINF  = 0x007fffffu;                    // ~0xff800000u == topk_ampere_ord_key(-INFINITY)
    static_assert(BLOCK == 512 && BINS == 2048 && BPT == 4, "bad block/bins");

    extern __shared__ uint32_t smem[];
    int *      hist    = (int *) smem;
    int *      s_warp  = hist + BINS;       // W ints
    int *      s_eq    = s_warp + W;        // W ints
    int *      s_nan   = s_eq + W;          // W ints
    uint32_t * s_digit = (uint32_t *) (s_nan + W);
    int *      s_rank  = (int *) (s_digit + 1);
    int *      s_tot   = s_rank + 1;        // 3 ints: tot_gt, tot_eq, tot_nan
    int *      s_done  = s_tot + 3;         // 1 int
    uint32_t * s_keys2 = (uint32_t *) (s_done + 1);

    const int     tid    = threadIdx.x;
    const int     lane   = tid & 31;
    const int     warp   = tid >> 5;
    const int     row_id = blockIdx.x;
    const float * row    = src + (size_t) row_id * ncols;
    int *         out    = dst + (size_t) row_id * k;

    const int32_t * mr = (const int32_t *) ((const char *) mask + (size_t) row_id * nbm1);
    const int lo = max(0, min(ncols, (int) mr[0]));
    const int hi = max(lo, min(ncols, (int) mr[1]));
    const int span = hi - lo;

    if (k == ncols || span == 0) {
        for (int i = tid; i < k; i += BLOCK) {
            out[i] = i;
        }
        return;
    }

    const int seg    = (((span + W - 1) / W) + 31) & ~31;
    const int c0     = min(span, warp * seg);
    const int c1     = min(span, c0 + seg);
    const int c_base = c0 + lane;
    const int n_mine = (c1 > c_base) ? ((c1 - c_base + 31) >> 5) : 0;

    const unsigned lt = (1u << lane) - 1u;

    if (span <= MAX_REG) {
        // --- Register-cached single-pass path (span <= 32768) ---
        uint32_t keys[REG_KEYS];
        uint32_t lmin = 0xffffffffu;
        uint32_t lmax = 0u;
        int w_gt  = 0;
        int w_eq  = 0;
        int w_nan = 0;

#pragma unroll
        for (int j = 0; j < REG_KEYS; ++j) {
            const bool     in  = j < n_mine;
            const uint32_t key = in ? topk_ampere_ord_key(row[lo + c_base + 32 * j]) : 0u;
            keys[j] = key;
            if (in) {
                lmin = min(lmin, key);
                lmax = max(lmax, key);
            }
            w_gt  += __popc(__ballot_sync(0xffffffffu, in && key > KEY_NINF));
            w_eq  += __popc(__ballot_sync(0xffffffffu, in && key == KEY_NINF));
            w_nan += __popc(__ballot_sync(0xffffffffu, in && key == 0u));
        }
        const bool has_smem_keys = c1 > c0 + 32 * REG_KEYS;
        if (has_smem_keys) {
#pragma unroll 1
            for (int sj = 0; sj < SMEM_KEYS; ++sj) {
                const int      j   = REG_KEYS + sj;
                const bool     in  = j < n_mine;
                const uint32_t key = in ? topk_ampere_ord_key(row[lo + c_base + 32 * j]) : 0u;
                s_keys2[sj * BLOCK + tid] = key;
                if (in) {
                    lmin = min(lmin, key);
                    lmax = max(lmax, key);
                }
                w_gt  += __popc(__ballot_sync(0xffffffffu, in && key > KEY_NINF));
                w_eq  += __popc(__ballot_sync(0xffffffffu, in && key == KEY_NINF));
                w_nan += __popc(__ballot_sync(0xffffffffu, in && key == 0u));
            }
        }

        int tot_gt = 0, tot_eq = 0, tot_nan = 0;
        q4p_mu_warp_scan3<W>(w_gt, w_eq, w_nan, s_warp, s_eq, s_nan, s_tot, tot_gt, tot_eq, tot_nan);

        if (tot_gt < k) {
            const int need_ninf     = k - tot_gt;
            const int take_pre      = min(lo, need_ninf);
            const int rem1          = need_ninf - take_pre;
            const int take_mid_ninf = min(tot_eq, rem1);
            const int rem2          = rem1 - take_mid_ninf;
            const int take_suf      = min(ncols - hi, rem2);
            const int need_nan      = rem2 - take_suf;

            for (int i = tid; i < take_pre; i += BLOCK) {
                out[i] = i;
            }

            int gt_off  = s_warp[warp];
            int eq_off  = s_eq[warp];
            int nan_off = s_nan[warp];
#pragma unroll
            for (int j = 0; j < REG_KEYS; ++j) {
                const bool     in       = j < n_mine;
                const uint32_t key      = keys[j];
                const bool     is_gt    = in && key > KEY_NINF;
                const bool     is_eq    = in && key == KEY_NINF;
                const bool     is_nan   = in && key == 0u;
                const unsigned bg       = __ballot_sync(0xffffffffu, is_gt);
                const unsigned be       = __ballot_sync(0xffffffffu, is_eq);
                const unsigned bn       = __ballot_sync(0xffffffffu, is_nan);
                const bool     keep_eq  = is_eq  && (eq_off  + __popc(be & lt) < take_mid_ninf);
                const bool     keep_nan = is_nan && (nan_off + __popc(bn & lt) < need_nan);
                const unsigned bs       = bg | __ballot_sync(0xffffffffu, keep_eq) | __ballot_sync(0xffffffffu, keep_nan);
                if (is_gt || keep_eq || keep_nan) {
                    const int pos = take_pre + gt_off + min(eq_off, take_mid_ninf) + min(nan_off, need_nan) + __popc(bs & lt);
                    out[pos] = lo + c_base + 32 * j;
                }
                gt_off  += __popc(bg);
                eq_off  += __popc(be);
                nan_off += __popc(bn);
            }
            if (has_smem_keys) {
#pragma unroll 1
                for (int sj = 0; sj < SMEM_KEYS; ++sj) {
                    const int      j        = REG_KEYS + sj;
                    const bool     in       = j < n_mine;
                    const uint32_t key      = in ? s_keys2[sj * BLOCK + tid] : 0u;
                    const bool     is_gt    = in && key > KEY_NINF;
                    const bool     is_eq    = in && key == KEY_NINF;
                    const bool     is_nan   = in && key == 0u;
                    const unsigned bg       = __ballot_sync(0xffffffffu, is_gt);
                    const unsigned be       = __ballot_sync(0xffffffffu, is_eq);
                    const unsigned bn       = __ballot_sync(0xffffffffu, is_nan);
                    const bool     keep_eq  = is_eq  && (eq_off  + __popc(be & lt) < take_mid_ninf);
                    const bool     keep_nan = is_nan && (nan_off + __popc(bn & lt) < need_nan);
                    const unsigned bs       = bg | __ballot_sync(0xffffffffu, keep_eq) | __ballot_sync(0xffffffffu, keep_nan);
                    if (is_gt || keep_eq || keep_nan) {
                        const int pos = take_pre + gt_off + min(eq_off, take_mid_ninf) + min(nan_off, need_nan) + __popc(bs & lt);
                        out[pos] = lo + c_base + 32 * j;
                    }
                    gt_off  += __popc(bg);
                    eq_off  += __popc(be);
                    nan_off += __popc(bn);
                }
            }

            const int suf_off = take_pre + tot_gt + take_mid_ninf + need_nan;
            for (int i = tid; i < take_suf; i += BLOCK) {
                out[suf_off + i] = hi + i;
            }
            return;
        }

        // tot_gt >= k: all top-k elements lie strictly inside [lo, hi) with key > KEY_NINF.
        if (topk_ampere_check_uniform<BLOCK>(lmin, lmax, (uint32_t *) s_warp, (uint32_t *) s_eq)) {
            for (int i = tid; i < k; i += BLOCK) {
                out[i] = lo + i;
            }
            return;
        }

        uint32_t prefix = 0u;
        uint32_t pmask  = 0u;
        int      rank   = k;

        for (int pass = 0; pass < 3; ++pass) {
            const int      shift = pass == 0 ? 21 : (pass == 1 ? 10 : 0);
            const uint32_t dmask = pass == 2 ? 0x3ffu : 0x7ffu;

            for (int i = tid; i < BINS; i += BLOCK) {
                hist[i] = 0;
            }
            __syncthreads();

#pragma unroll
            for (int j = 0; j < REG_KEYS; ++j) {
                const bool     in    = j < n_mine;
                const uint32_t key   = keys[j];
                const bool     valid = in && ((key & pmask) == prefix);
                const uint32_t bin   = valid ? ((key >> shift) & dmask) : 0xffffffffu;
#if (!defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 700)
                const uint32_t peers = __match_any_sync(0xffffffffu, bin);
                if (valid && lane == __ffs((int) peers) - 1) {
                    atomicAdd(&hist[bin], __popc(peers));
                }
#else
                if (valid) {
                    atomicAdd(&hist[bin], 1);
                }
#endif
            }
            if (has_smem_keys) {
#pragma unroll 1
                for (int sj = 0; sj < SMEM_KEYS; ++sj) {
                    const int      j     = REG_KEYS + sj;
                    const bool     in    = j < n_mine;
                    const uint32_t key   = in ? s_keys2[sj * BLOCK + tid] : 0u;
                    const bool     valid = in && ((key & pmask) == prefix);
                    const uint32_t bin   = valid ? ((key >> shift) & dmask) : 0xffffffffu;
#if (!defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 700)
                    const uint32_t peers = __match_any_sync(0xffffffffu, bin);
                    if (valid && lane == __ffs((int) peers) - 1) {
                        atomicAdd(&hist[bin], __popc(peers));
                    }
#else
                    if (valid) {
                        atomicAdd(&hist[bin], 1);
                    }
#endif
                }
            }
            __syncthreads();

            int own = 0;
#pragma unroll
            for (int j = 0; j < BPT; ++j) {
                own += hist[BINS - 1 - BPT * tid - j];
            }
            int total;
            int above = topk_ampere_scan_excl<BLOCK>(own, s_warp, &total);
            if (tid == 0) {
                *s_done = 0;
            }
            __syncthreads();
#pragma unroll
            for (int j = 0; j < BPT; ++j) {
                const int b = BINS - 1 - BPT * tid - j;
                const int h = hist[b];
                if (above < rank && above + h >= rank) {
                    *s_digit = (uint32_t) b;
                    *s_rank  = rank - above;
                    *s_done  = (h == rank - above) ? 1 : 0;
                }
                above += h;
            }
            __syncthreads();
            prefix |= (*s_digit) << shift;
            pmask  |= dmask << shift;
            rank    = *s_rank;
            const int done = *s_done;
            __syncthreads();
            if (done) {
                break;
            }
        }

        int n_gt = 0;
        int n_eq = 0;
#pragma unroll
        for (int j = 0; j < REG_KEYS; ++j) {
            const bool     in = j < n_mine;
            const uint32_t mk = keys[j] & pmask;
            n_gt += __popc(__ballot_sync(0xffffffffu, in && mk > prefix));
            n_eq += __popc(__ballot_sync(0xffffffffu, in && mk == prefix));
        }
        if (has_smem_keys) {
#pragma unroll 1
            for (int sj = 0; sj < SMEM_KEYS; ++sj) {
                const int      j  = REG_KEYS + sj;
                const bool     in = j < n_mine;
                const uint32_t mk = (in ? s_keys2[sj * BLOCK + tid] : 0u) & pmask;
                n_gt += __popc(__ballot_sync(0xffffffffu, in && mk > prefix));
                n_eq += __popc(__ballot_sync(0xffffffffu, in && mk == prefix));
            }
        }

        int dummy_gt = 0, dummy_eq = 0, dummy_nan = 0;
        q4p_mu_warp_scan3<W>(n_gt, n_eq, 0, s_warp, s_eq, s_nan, s_tot, dummy_gt, dummy_eq, dummy_nan);

        int gt_off = s_warp[warp];
        int eq_off = s_eq[warp];
        int gt_rem = n_gt;
#pragma unroll
        for (int j = 0; j < REG_KEYS; ++j) {
            if (gt_rem == 0 && eq_off >= rank) {
                break;
            }
            const bool     in      = j < n_mine;
            const uint32_t mk      = keys[j] & pmask;
            const bool     is_gt   = in && mk > prefix;
            const bool     is_eq   = in && mk == prefix;
            const unsigned bg      = __ballot_sync(0xffffffffu, is_gt);
            const unsigned be      = __ballot_sync(0xffffffffu, is_eq);
            const bool     keep_eq = is_eq && (eq_off + __popc(be & lt) < rank);
            const unsigned bs      = bg | __ballot_sync(0xffffffffu, keep_eq);
            if (is_gt || keep_eq) {
                out[gt_off + min(eq_off, rank) + __popc(bs & lt)] = lo + c_base + 32 * j;
            }
            const int cnt_gt = __popc(bg);
            gt_off += cnt_gt;
            gt_rem -= cnt_gt;
            eq_off += __popc(be);
        }
        if (has_smem_keys && (gt_rem > 0 || eq_off < rank)) {
#pragma unroll 1
            for (int sj = 0; sj < SMEM_KEYS && (gt_rem > 0 || eq_off < rank); ++sj) {
                const int      j       = REG_KEYS + sj;
                const bool     in      = j < n_mine;
                const uint32_t mk      = (in ? s_keys2[sj * BLOCK + tid] : 0u) & pmask;
                const bool     is_gt   = in && mk > prefix;
                const bool     is_eq   = in && mk == prefix;
                const unsigned bg      = __ballot_sync(0xffffffffu, is_gt);
                const unsigned be      = __ballot_sync(0xffffffffu, is_eq);
                const bool     keep_eq = is_eq && (eq_off + __popc(be & lt) < rank);
                const unsigned bs      = bg | __ballot_sync(0xffffffffu, keep_eq);
                if (is_gt || keep_eq) {
                    out[gt_off + min(eq_off, rank) + __popc(bs & lt)] = lo + c_base + 32 * j;
                }
                const int cnt_gt = __popc(bg);
                gt_off += cnt_gt;
                gt_rem -= cnt_gt;
                eq_off += __popc(be);
            }
        }
        return;
    }

    // --- Streaming path restricted to [lo, hi) (span > 32768) ---
    uint32_t lmin = 0xffffffffu;
    uint32_t lmax = 0u;
    int w_gt  = 0;
    int w_eq  = 0;
    int w_nan = 0;

    for (int i = tid; i < BINS; i += BLOCK) {
        hist[i] = 0;
    }
    __syncthreads();

    for (int c = c0 + lane; c - lane < c1; c += 32) {
        const bool     in  = c < c1;
        const uint32_t key = in ? topk_ampere_ord_key(row[lo + c]) : 0u;
        if (in) {
            lmin = min(lmin, key);
            lmax = max(lmax, key);
        }
        w_gt  += __popc(__ballot_sync(0xffffffffu, in && key > KEY_NINF));
        w_eq  += __popc(__ballot_sync(0xffffffffu, in && key == KEY_NINF));
        w_nan += __popc(__ballot_sync(0xffffffffu, in && key == 0u));
        const uint32_t bin = in ? ((key >> 21) & 0x7ffu) : 0xffffffffu;
#if (!defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 700)
        const uint32_t peers = __match_any_sync(0xffffffffu, bin);
        if (in && lane == __ffs((int) peers) - 1) {
            atomicAdd(&hist[bin], __popc(peers));
        }
#else
        if (in) {
            atomicAdd(&hist[bin], 1);
        }
#endif
    }

    int tot_gt = 0, tot_eq = 0, tot_nan = 0;
    q4p_mu_warp_scan3<W>(w_gt, w_eq, w_nan, s_warp, s_eq, s_nan, s_tot, tot_gt, tot_eq, tot_nan);

    if (tot_gt < k) {
        const int need_ninf     = k - tot_gt;
        const int take_pre      = min(lo, need_ninf);
        const int rem1          = need_ninf - take_pre;
        const int take_mid_ninf = min(tot_eq, rem1);
        const int rem2          = rem1 - take_mid_ninf;
        const int take_suf      = min(ncols - hi, rem2);
        const int need_nan      = rem2 - take_suf;

        for (int i = tid; i < take_pre; i += BLOCK) {
            out[i] = i;
        }

        int gt_off  = s_warp[warp];
        int eq_off  = s_eq[warp];
        int nan_off = s_nan[warp];
        for (int c = c0 + lane; c - lane < c1; c += 32) {
            const bool     in       = c < c1;
            const uint32_t key      = in ? topk_ampere_ord_key(row[lo + c]) : 0u;
            const bool     is_gt    = in && key > KEY_NINF;
            const bool     is_eq    = in && key == KEY_NINF;
            const bool     is_nan   = in && key == 0u;
            const unsigned bg       = __ballot_sync(0xffffffffu, is_gt);
            const unsigned be       = __ballot_sync(0xffffffffu, is_eq);
            const unsigned bn       = __ballot_sync(0xffffffffu, is_nan);
            const bool     keep_eq  = is_eq  && (eq_off  + __popc(be & lt) < take_mid_ninf);
            const bool     keep_nan = is_nan && (nan_off + __popc(bn & lt) < need_nan);
            const unsigned bs       = bg | __ballot_sync(0xffffffffu, keep_eq) | __ballot_sync(0xffffffffu, keep_nan);
            if (is_gt || keep_eq || keep_nan) {
                const int pos = take_pre + gt_off + min(eq_off, take_mid_ninf) + min(nan_off, need_nan) + __popc(bs & lt);
                out[pos] = lo + c;
            }
            gt_off  += __popc(bg);
            eq_off  += __popc(be);
            nan_off += __popc(bn);
        }

        const int suf_off = take_pre + tot_gt + take_mid_ninf + need_nan;
        for (int i = tid; i < take_suf; i += BLOCK) {
            out[suf_off + i] = hi + i;
        }
        return;
    }

    if (topk_ampere_check_uniform<BLOCK>(lmin, lmax, (uint32_t *) s_warp, (uint32_t *) s_eq)) {
        for (int i = tid; i < k; i += BLOCK) {
            out[i] = lo + i;
        }
        return;
    }

    uint32_t prefix = 0u;
    uint32_t pmask  = 0u;
    int      rank   = k;

    for (int pass = 0; pass < 3; ++pass) {
        const int      shift = pass == 0 ? 21 : (pass == 1 ? 10 : 0);
        const uint32_t dmask = pass == 2 ? 0x3ffu : 0x7ffu;

        if (pass > 0) {
            for (int i = tid; i < BINS; i += BLOCK) {
                hist[i] = 0;
            }
            __syncthreads();
            for (int c = c0 + lane; c - lane < c1; c += 32) {
                const bool     in    = c < c1;
                const uint32_t key   = in ? topk_ampere_ord_key(row[lo + c]) : 0u;
                const bool     valid = in && ((key & pmask) == prefix);
                const uint32_t bin   = valid ? ((key >> shift) & dmask) : 0xffffffffu;
#if (!defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 700)
                const uint32_t peers = __match_any_sync(0xffffffffu, bin);
                if (valid && lane == __ffs((int) peers) - 1) {
                    atomicAdd(&hist[bin], __popc(peers));
                }
#else
                if (valid) {
                    atomicAdd(&hist[bin], 1);
                }
#endif
            }
            __syncthreads();
        }

        int own = 0;
#pragma unroll
        for (int j = 0; j < BPT; ++j) {
            own += hist[BINS - 1 - BPT * tid - j];
        }
        int total;
        int above = topk_ampere_scan_excl<BLOCK>(own, s_warp, &total);
        if (tid == 0) {
            *s_done = 0;
        }
        __syncthreads();
#pragma unroll
        for (int j = 0; j < BPT; ++j) {
            const int b = BINS - 1 - BPT * tid - j;
            const int h = hist[b];
            if (above < rank && above + h >= rank) {
                *s_digit = (uint32_t) b;
                *s_rank  = rank - above;
                *s_done  = (h == rank - above) ? 1 : 0;
            }
            above += h;
        }
        __syncthreads();
        prefix |= (*s_digit) << shift;
        pmask  |= dmask << shift;
        rank    = *s_rank;
        const int done = *s_done;
        __syncthreads();
        if (done) {
            break;
        }
    }

    int n_gt = 0;
    int n_eq = 0;
    for (int c = c0 + lane; c - lane < c1; c += 32) {
        const bool     in = c < c1;
        const uint32_t mk = in ? (topk_ampere_ord_key(row[lo + c]) & pmask) : 0u;
        n_gt += __popc(__ballot_sync(0xffffffffu, in && mk > prefix));
        n_eq += __popc(__ballot_sync(0xffffffffu, in && mk == prefix));
    }

    int dummy_gt = 0, dummy_eq = 0, dummy_nan = 0;
    q4p_mu_warp_scan3<W>(n_gt, n_eq, 0, s_warp, s_eq, s_nan, s_tot, dummy_gt, dummy_eq, dummy_nan);

    int gt_off = s_warp[warp];
    int eq_off = s_eq[warp];
    int gt_rem = n_gt;
    for (int c = c0 + lane; c - lane < c1 && (gt_rem > 0 || eq_off < rank); c += 32) {
        const bool     in      = c < c1;
        const uint32_t mk      = in ? (topk_ampere_ord_key(row[lo + c]) & pmask) : 0u;
        const bool     is_gt   = in && mk > prefix;
        const bool     is_eq   = in && mk == prefix;
        const unsigned bg      = __ballot_sync(0xffffffffu, is_gt);
        const unsigned be      = __ballot_sync(0xffffffffu, is_eq);
        const bool     keep_eq = is_eq && (eq_off + __popc(be & lt) < rank);
        const unsigned bs      = bg | __ballot_sync(0xffffffffu, keep_eq);
        if (is_gt || keep_eq) {
            out[gt_off + min(eq_off, rank) + __popc(bs & lt)] = lo + c;
        }
        const int cnt_gt = __popc(bg);
        gt_off += cnt_gt;
        gt_rem -= cnt_gt;
        eq_off += __popc(be);
    }
}

bool ggml_cuda_q4p_mu_top_k_try(
        ggml_backend_cuda_context & ctx,
        ggml_tensor *               dst) {
    if (!ggml_cuda_q4p_mu_enabled() || dst == nullptr || dst->src[0] == nullptr) {
        return false;
    }
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    if (!GGML_CUDA_CC_IS_NVIDIA(cc)) {
        return false;
    }

    const ggml_tensor * src0  = dst->src[0];
    const int64_t       ncols = src0->ne[0];
    const int64_t       nrows = ggml_nrows(src0);
    const int64_t       k     = dst->ne[0];

    if (src0->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_I32 ||
        !ggml_is_contiguous(src0) || !ggml_is_contiguous(dst) ||
        ncols <= 0 || k <= 0 || k > ncols || ncols > INT_MAX || nrows <= 0 || nrows > 65535) {
        return false;
    }

    // (2a) Range-aware top-k for pooled QSA lightning-indexer scores when ncols > 32768
    // (or any multi-user range-masked indexer score where [lo, hi) skips dead users' pools).
    // GGML_CUDA_Q4P_MU_TOPK=0 (set by the base): this part keeps the TOPK_AMPERE tie order, not the default route's
    static const bool range_topk = [] {
        const char * e = getenv("GGML_CUDA_Q4P_MU_TOPK");
        return e == nullptr || strcmp(e, "0") != 0;
    }();
    if (range_topk && src0->op == GGML_OP_LIGHTNING_INDEXER && src0->view_src == nullptr &&
        src0->ne[1] == nrows && src0->ne[2] == 1 && src0->ne[3] == 1 &&
        ncols > 8192 && src0->src[3] != nullptr) {
        const ggml_tensor * mask = src0->src[3];
        const bool mask_immutable = mask->op == GGML_OP_NONE ||
            (mask->op == GGML_OP_VIEW && mask->view_src != nullptr && mask->view_src->op == GGML_OP_NONE);
        if (mask_immutable && mask->type == GGML_TYPE_I32 && mask->data != nullptr &&
            mask->ne[0] == 2 && mask->ne[1] == nrows && mask->ne[2] == 1 && mask->ne[3] == 1 &&
            mask->nb[0] == sizeof(int32_t)) {
            static std::atomic<bool> logged_rtopk{false};
            if (!logged_rtopk.exchange(true, std::memory_order_relaxed)) {
                GGML_LOG_INFO("[Q4P_MU] range-aware Ampere top-k engaged (ncols=%lld, nrows=%lld, k=%lld)\n",
                    (long long) ncols, (long long) nrows, (long long) k);
            }
            constexpr int BLOCK     = 512;
            constexpr int BINS      = 2048;
            constexpr int W         = BLOCK / 32;
            constexpr int SMEM_KEYS = 16;
            const size_t smem_bytes = ((size_t) BINS + 3 * (size_t) W + 6 + (size_t) SMEM_KEYS * (size_t) BLOCK) * sizeof(uint32_t);
            q4p_mu_range_topk_kernel<BLOCK, BINS><<<(unsigned) nrows, BLOCK, smem_bytes, ctx.stream()>>>(
                (const float *) src0->data, (const int32_t *) mask->data, (int *) dst->data,
                (int) ncols, (int) k, mask->nb[1]);
            CUDA_CHECK(cudaGetLastError());
            return true;
        }
    }

    // (2b) Multi-CTA exact radix split for wide vocab logits (ncols > 32768, 1 <= k <= 64).
    if (ncols > 32768 && k >= 1 && k <= 64) {
        return ggml_cuda_q4p_top_k_split_try(
            ctx.pool(), (const float *) src0->data, (int *) dst->data, ncols, nrows, k, ctx.stream(), /*force=*/ true);
    }

    return false;
}

#else // GGML_USE_HIP || GGML_USE_MUSA

bool ggml_cuda_q4p_mu_lightning_indexer_can_run(int, const ggml_tensor *, ggml_type) {
    return false;
}

bool ggml_cuda_q4p_mu_lightning_indexer_try(
        ggml_backend_cuda_context &, ggml_tensor *, ggml_backend_cuda_context::lid_gather_entry *) {
    return false;
}

bool ggml_cuda_q4p_mu_top_k_try(ggml_backend_cuda_context &, ggml_tensor *) {
    return false;
}

#endif
