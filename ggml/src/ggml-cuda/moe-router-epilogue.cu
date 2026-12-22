#include "moe-router-epilogue.cuh"
#include "common.cuh"

#include <atomic>
#include <cfloat>
#include <cmath>

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
#define ROUTER_EPILOGUE_REDUX 1
#else
#define ROUTER_EPILOGUE_REDUX 0
#endif

// IEEE-754 float -> order-preserving uint32 key for sm_80 warp reductions.
// -0.0f and +0.0f (and subnormals under FTZ) share key 0x80000000u.
// -INFINITY maps to 0x007FFFFFu (> 0u), so key 0u is strictly below every valid score.
// Callers sanitize NaN to -FLT_MAX before calling.
static __device__ __forceinline__ unsigned int router_epilogue_order_key(const float v) {
    const unsigned int u = (v == 0.0f) ? 0u : __float_as_uint(v);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

// Single-block fused sigmoid-MoE router epilogue: grid=(1,1,1), block=(WARP_SIZE, n_rows, 1).
// Warp r = threadIdx.y owns token row r; lane = threadIdx.x owns experts lane + i*WARP_SIZE.
// All warps load all logits and scalar inputs before __syncthreads(), so ids/weights may safely alias logits.
// When HAS_PROTECT is true (only instantiated with HAS_PRIOR == true):
//   - Slots k in [0, protect_r) are chosen from UNBIASED scores (`unb[]`) with lower-id tie-breaking.
//   - Slots k in [protect_r, n_used) are chosen from remaining alive experts using BIASED scores (`sel[]`).
//   - `alive` guarantees strict deduplication across protected and tail slots.
//   - Combination weights ALWAYS come from untouched unbiased sigmoid probabilities (`prob[]`).
template <int MAX_E, bool HAS_BIAS, bool HAS_PRIOR, bool HAS_PROTECT>
static __global__ void __launch_bounds__(GGML_CUDA_ROUTER_EPILOGUE_MAX_ROWS * WARP_SIZE, 1)
k_moe_router_epilogue(const float *              logits,
                      const float * __restrict__ bias,
                      const float * __restrict__ prior_b,
                      const float * __restrict__ prior_scale,
                      const float * __restrict__ prot_sel,
                      int32_t *                  ids,
                      float *                    weights,
                      const int                  n_expert,
                      const int                  n_used,
                      const int                  ids_stride,
                      const int                  protect_top_low,
                      const int                  protect_top_high,
                      const bool                 bias_on_logits,
                      const bool                 with_norm,
                      const bool                 norm_eps,
                      const bool                 has_scale,
                      const float                clamp_min,
                      const float                clamp_max,
                      const float                scale_val) {
    constexpr int EPT = (MAX_E + WARP_SIZE - 1) / WARP_SIZE;
    static_assert(EPT >= 1 && EPT <= 16, "EPT must be in [1, 16]");
    static_assert(!HAS_PROTECT || HAS_PRIOR, "HAS_PROTECT requires HAS_PRIOR");

    const int lane = threadIdx.x;
    const int row  = threadIdx.y;

    ggml_cuda_pdl_sync();

    const float * row_logits = logits + (int64_t) row * n_expert;
    float p_scale = 0.0f;
    if constexpr (HAS_PRIOR) {
        p_scale = *prior_scale;
    }
    int protect_r = 0;
    if constexpr (HAS_PROTECT) {
        const int raw_r = (prot_sel != nullptr && *prot_sel >= 0.5f) ? protect_top_high : protect_top_low;
        protect_r = raw_r < 0 ? 0 : (raw_r > n_used ? n_used : raw_r);
    }

    float    prob[EPT];
    float    sel[EPT];
    float    unb[HAS_PROTECT ? EPT : 1];
    uint32_t alive = 0u;

#pragma unroll
    for (int i = 0; i < EPT; ++i) {
        const int e = lane + i * WARP_SIZE;
        if (e < n_expert) {
            alive |= (1u << i);
            const float lg = row_logits[e];
            // Step 2 unbiased sigmoid weight (matches unary.cu op_sigmoid)
            const float pr = 1.0f / (1.0f + expf(-lg));
            prob[i] = pr;

            // Step 1 selection score (exact non-FMA add/mul order matching unfused graph)
            float sc = (HAS_BIAS && bias_on_logits) ? lg : pr;
            if constexpr (HAS_BIAS) {
                sc = __fadd_rn(sc, bias[e]);
            }
            if constexpr (HAS_PROTECT) {
                unb[i] = isnan(sc) ? -FLT_MAX : sc;
            }
            if constexpr (HAS_PRIOR) {
                const float bonus = (p_scale == 0.0f) ? 0.0f : __fmul_rn(prior_b[e], p_scale);
                sc = __fadd_rn(sc, bonus);
            }
            if (isnan(sc)) {
                sc = -FLT_MAX;
            }
            sel[i] = sc;
        } else {
            prob[i] = 0.0f;
            sel[i]  = -INFINITY;
            if constexpr (HAS_PROTECT) {
                unb[i] = -INFINITY;
            }
        }
    }

    // All warps have finished reading logits and scalar inputs; safe to write ids/weights even when aliasing logits.
    __syncthreads();
    ggml_cuda_pdl_lc();

    int32_t lane_id = 0;
    float   lane_w  = 0.0f;

    for (int k = 0; k < n_used; ++k) {
        const bool use_unbiased = HAS_PROTECT && (k < protect_r);
        bool  has_cand = false;
        float best_s   = -INFINITY;
        float best_w   = 0.0f;
        int   best_e   = 0x7FFFFFFF;

#pragma unroll
        for (int i = 0; i < EPT; ++i) {
            if (alive & (1u << i)) {
                const float sc = use_unbiased ? unb[HAS_PROTECT ? i : 0] : sel[i];
                if (!has_cand || sc > best_s) {
                    has_cand = true;
                    best_s   = sc;
                    best_w   = prob[i];
                    best_e   = lane + i * WARP_SIZE;
                }
            }
        }

        int   win_e;
        float win_w;
#if ROUTER_EPILOGUE_REDUX
        {
            const unsigned int key  = has_cand ? router_epilogue_order_key(best_s) : 0u;
            const unsigned int kmax = __reduce_max_sync(0xFFFFFFFFu, key);
            win_e = (int) __reduce_min_sync(0xFFFFFFFFu, key == kmax ? (unsigned int) best_e : 0xFFFFFFFFu);
            win_w = __shfl_sync(0xFFFFFFFFu, best_w, win_e & (WARP_SIZE - 1), WARP_SIZE);
        }
#else
        {
            int   cur_a = has_cand ? 1 : 0;
            float cur_s = best_s;
            float cur_w = best_w;
            int   cur_e = best_e;
#pragma unroll
            for (int mask = WARP_SIZE / 2; mask > 0; mask >>= 1) {
                const int   oa = __shfl_xor_sync(0xFFFFFFFFu, cur_a, mask, WARP_SIZE);
                const float os = __shfl_xor_sync(0xFFFFFFFFu, cur_s, mask, WARP_SIZE);
                const float ow = __shfl_xor_sync(0xFFFFFFFFu, cur_w, mask, WARP_SIZE);
                const int   oe = __shfl_xor_sync(0xFFFFFFFFu, cur_e, mask, WARP_SIZE);
                if (oa && (!cur_a || os > cur_s || (os == cur_s && oe < cur_e))) {
                    cur_a = oa;
                    cur_s = os;
                    cur_w = ow;
                    cur_e = oe;
                }
            }
            win_e = cur_e;
            win_w = cur_w;
        }
#endif

        if ((win_e & (WARP_SIZE - 1)) == lane) {
            alive &= ~(1u << (win_e / WARP_SIZE));
        }
        if (lane == k) {
            lane_id = win_e;
            lane_w  = win_w;
        }
    }

    if (with_norm) {
        // Reproduce reduce_rows_f32's exact 32-lane butterfly sum order (0.0f + w[k] for k < n_used, else 0.0f)
        float sum = __fadd_rn(0.0f, lane < n_used ? lane_w : 0.0f);
        sum = warp_reduce_sum(sum);

        const float denom = norm_eps ? __fadd_rn(sum, clamp_min) : fminf(fmaxf(sum, clamp_min), clamp_max);
        if (lane < n_used) {
            lane_w = lane_w / denom;
        }
    }

    if (has_scale && lane < n_used) {
        lane_w = lane_w * scale_val;
    }

    if (lane < n_used) {
        ids[(int64_t) row * ids_stride + lane] = lane_id;
        weights[(int64_t) row * n_used + lane] = lane_w;
    }
}

template <int MAX_E>
static void launch_router_epilogue_e(ggml_backend_cuda_context &             ctx,
                                     const ggml_cuda_router_epilogue_match & m) {
    const int n_expert   = (int) m.logits->ne[0];
    const int n_rows     = (int) m.logits->ne[1];
    const int n_used     = (int) m.ids->ne[0];
    const int ids_stride = (int) (m.ids->nb[1] / sizeof(int32_t));

    const float * logits_d      = (const float *) m.logits->data;
    const float * bias_d        = m.bias        ? (const float *) m.bias->data        : nullptr;
    const float * prior_b_d     = m.prior_b     ? (const float *) m.prior_b->data     : nullptr;
    const float * prior_scale_d = m.prior_scale ? (const float *) m.prior_scale->data : nullptr;
    const float * prot_sel_d    = m.prot_sel    ? (const float *) m.prot_sel->data    : nullptr;
    int32_t *     ids_d         = (int32_t *) m.ids->data;
    float *       weights_d     = (float *)   m.weights->data;

    const ggml_cuda_kernel_launch_params lp(dim3(1, 1, 1), dim3(WARP_SIZE, (unsigned) n_rows, 1), 0, ctx.stream());

    const bool has_bias    = bias_d != nullptr;
    const bool has_prior   = prior_b_d != nullptr;
    const bool has_protect = has_prior && (m.protect_top_low > 0 || m.protect_top_high > 0);

    if (has_bias && has_prior && has_protect) {
        ggml_cuda_kernel_launch(k_moe_router_epilogue<MAX_E, true, true, true>, lp,
            logits_d, bias_d, prior_b_d, prior_scale_d, prot_sel_d, ids_d, weights_d,
            n_expert, n_used, ids_stride, m.protect_top_low, m.protect_top_high,
            m.bias_on_logits, m.with_norm, m.norm_eps, m.has_scale,
            m.clamp_min, m.clamp_max, m.scale_val);
    } else if (has_bias && has_prior) {
        ggml_cuda_kernel_launch(k_moe_router_epilogue<MAX_E, true, true, false>, lp,
            logits_d, bias_d, prior_b_d, prior_scale_d, nullptr, ids_d, weights_d,
            n_expert, n_used, ids_stride, 0, 0,
            m.bias_on_logits, m.with_norm, m.norm_eps, m.has_scale,
            m.clamp_min, m.clamp_max, m.scale_val);
    } else if (has_bias) {
        ggml_cuda_kernel_launch(k_moe_router_epilogue<MAX_E, true, false, false>, lp,
            logits_d, bias_d, nullptr, nullptr, nullptr, ids_d, weights_d,
            n_expert, n_used, ids_stride, 0, 0,
            m.bias_on_logits, m.with_norm, m.norm_eps, m.has_scale,
            m.clamp_min, m.clamp_max, m.scale_val);
    } else if (has_prior && has_protect) {
        ggml_cuda_kernel_launch(k_moe_router_epilogue<MAX_E, false, true, true>, lp,
            logits_d, nullptr, prior_b_d, prior_scale_d, prot_sel_d, ids_d, weights_d,
            n_expert, n_used, ids_stride, m.protect_top_low, m.protect_top_high,
            false, m.with_norm, m.norm_eps, m.has_scale,
            m.clamp_min, m.clamp_max, m.scale_val);
    } else if (has_prior) {
        ggml_cuda_kernel_launch(k_moe_router_epilogue<MAX_E, false, true, false>, lp,
            logits_d, nullptr, prior_b_d, prior_scale_d, nullptr, ids_d, weights_d,
            n_expert, n_used, ids_stride, 0, 0,
            false, m.with_norm, m.norm_eps, m.has_scale,
            m.clamp_min, m.clamp_max, m.scale_val);
    } else {
        ggml_cuda_kernel_launch(k_moe_router_epilogue<MAX_E, false, false, false>, lp,
            logits_d, nullptr, nullptr, nullptr, nullptr, ids_d, weights_d,
            n_expert, n_used, ids_stride, 0, 0,
            false, m.with_norm, m.norm_eps, m.has_scale,
            m.clamp_min, m.clamp_max, m.scale_val);
    }
}

void ggml_cuda_op_router_epilogue(ggml_backend_cuda_context & ctx, const ggml_cuda_router_epilogue_match & m) {
    const int n_expert = (int) m.logits->ne[0];
    if (n_expert <= 32) {
        launch_router_epilogue_e<32>(ctx, m);
    } else if (n_expert <= 64) {
        launch_router_epilogue_e<64>(ctx, m);
    } else if (n_expert <= 128) {
        launch_router_epilogue_e<128>(ctx, m);
    } else if (n_expert <= 256) {
        launch_router_epilogue_e<256>(ctx, m);
    } else {
        GGML_ASSERT(n_expert <= GGML_CUDA_ROUTER_EPILOGUE_MAX_EXPERTS);
        launch_router_epilogue_e<512>(ctx, m);
    }

    static std::atomic<bool> logged{false};
    if (!logged.exchange(true)) {
        GGML_LOG_INFO("%s: GGML_CUDA_ROUTER_EPILOGUE_FUSE engaged: E=%lld K=%lld T=%lld bias=%d(%s) cache_prior=%d protect=%d/%d(%s) norm=%d(%s) scale=%d\n",
                      __func__,
                      (long long) m.logits->ne[0],
                      (long long) m.ids->ne[0],
                      (long long) m.logits->ne[1],
                      m.bias != nullptr ? 1 : 0,
                      m.bias_on_logits ? "logit" : "score",
                      m.prior_b != nullptr ? 1 : 0,
                      m.protect_top_low,
                      m.protect_top_high,
                      m.prot_sel != nullptr ? "dyn" : (m.protect_top_low > 0 ? "static" : "off"),
                      m.with_norm ? 1 : 0,
                      m.norm_eps ? "eps" : "clamp",
                      m.has_scale ? 1 : 0);
    }
}
