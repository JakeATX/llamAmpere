#include "ink-pfconv.cuh"

#include <atomic>

static constexpr int INK_PFCONV_BLOCK_C = 128;
static constexpr int INK_PFCONV_TILE_T  = 32;

static std::atomic<int64_t> g_ink_pfconv_count{0};

int64_t ggml_cuda_ink_pfconv_count() {
    return g_ink_pfconv_count.load(std::memory_order_relaxed);
}

// Prompt-width fused Inkling 2 short convolution (n_conv = 4, n_seqs = 1, non-ragged, no-leaf).
// Grid: x covers channels in coalesced 128-thread stripes (4 warps); y covers token tiles of 32 rows.
// Each thread keeps a 4-register sliding window (x0..x3) and its 4 static conv weights (w0..w3).
// Rounding matches the unfused CUDA graph op-for-op:
//   - static 4-tap conv: ssm_conv_long_token_f32 order (FMUL + 3x FFMA + FADD 0.0f)
//   - dynamic lag terms: separate __fmul_rn and __fadd_rn in lag order (no cross-op FMA contraction)
//   - residual + scale:  separate __fadd_rn(cur, out), then __fmaf_rn(v, scale, bias) (scale_f32 / elem_chain)
// The final token-tile row (blockIdx.y == gridDim.y - 1) writes the conv state store once per channel.
template <bool HAS_DYN, bool PACKED_STD_LAGS>
__launch_bounds__(INK_PFCONV_BLOCK_C, 8)
static __global__ void k_ink_pfconv(const ink_pfconv_args a) {
    const int c = (int) (blockIdx.x * INK_PFCONV_BLOCK_C + threadIdx.x);
    if (c >= a.C) {
        return;
    }

    const int64_t C64   = (int64_t) a.C;
    const int64_t t0    = (int64_t) blockIdx.y * INK_PFCONV_TILE_T;
    const int64_t t_end = (t0 + INK_PFCONV_TILE_T < (int64_t) a.T) ? (t0 + INK_PFCONV_TILE_T) : (int64_t) a.T;

    const float * wp = a.w + (int64_t) c * a.w_s1;
    const float w0 = wp[0];
    const float w1 = wp[1];
    const float w2 = wp[2];
    const float w3 = wp[3];

    float x0, x1, x2;
    if (t0 >= 3) {
        const float * prev = a.cur + (t0 - 3) * C64 + c;
        x0 = prev[0];
        x1 = prev[C64];
        x2 = prev[2 * C64];
    } else {
        // INK_PFCONV_TILE_T == 32 >= 3, so t0 < 3 only occurs at blockIdx.y == 0 (t0 == 0).
        const float * pp = a.past + (int64_t) c * a.past_s1;
        x0 = pp[0];
        x1 = pp[1];
        x2 = pp[2];
    }

    const int64_t h = HAS_DYN ? (int64_t) (c / a.hs) : 0;
    const float * tp_packed = (HAS_DYN && PACKED_STD_LAGS)
        ? (a.tap[0] + h * a.tap_s1[0] + t0 * a.tap_s2[0])
        : nullptr;

    const float * cur_p = a.cur + t0 * C64 + c;
    float       * res_p = a.res + t0 * C64 + c;

    for (int64_t t = t0; t < t_end; ++t) {
        const float x3 = *cur_p;

        // Match ssm_conv_long_token_f32 (ssm-conv.cu) accumulation order and rounding.
        float v = 0.0f;
        v += x0 * w0;
        v += x1 * w1;
        v += x2 * w2;
        v += x3 * w3;
        v = __fadd_rn(v, 0.0f);

        if (HAS_DYN) {
            if (PACKED_STD_LAGS) {
                v = __fadd_rn(v, __fmul_rn(x3, tp_packed[0]));
                v = __fadd_rn(v, __fmul_rn(x2, tp_packed[1]));
                v = __fadd_rn(v, __fmul_rn(x1, tp_packed[2]));
                v = __fadd_rn(v, __fmul_rn(x0, tp_packed[3]));
                tp_packed += a.tap_s2[0];
            } else {
                #pragma unroll
                for (int k = 0; k < INK_PFCONV_MAX_TERMS; ++k) {
                    if (k < a.n_terms) {
                        const int   col = a.col[k];
                        const float xc  = (col == 0) ? x0 : (col == 1) ? x1 : (col == 2) ? x2 : x3;
                        const float tp  = a.tap[k][t * a.tap_s2[k] + h * a.tap_s1[k]];
                        v = __fadd_rn(v, __fmul_rn(xc, tp));
                    }
                }
            }
        }

        // Separate ADD(cur, out) then SCALE(v, scale, bias) as in binbcast / scale_f32 / elem_chain.
        v = __fadd_rn(x3, v);
        v = a.scale * v + a.bias;
        *res_p = v;

        cur_p += C64;
        res_p += C64;

        x0 = x1;
        x1 = x2;
        x2 = x3;
    }

    if (blockIdx.y == gridDim.y - 1 && a.store_kind != INK_PFCONV_STORE_NONE) {
        auto load_cat = [&](int64_t idx) -> float {
            return (idx < 3) ? a.past[(int64_t) c * a.past_s1 + idx]
                             : a.cur[(idx - 3) * C64 + c];
        };

        if (a.store_kind == INK_PFCONV_STORE_SET_ROWS) {
            #pragma unroll 1
            for (int slot = 0; slot < a.sr_kw; ++slot) {
                float * dst = a.sr_dst + (int64_t) slot * a.sr_slot_s + (int64_t) c * a.sr_ch_s;
                const int64_t base = (int64_t) a.T - slot;
                dst[0] = load_cat(base + 0);
                dst[1] = load_cat(base + 1);
                dst[2] = load_cat(base + 2);
            }
        } else if (a.store_kind == INK_PFCONV_STORE_SPAN_CPY) {
            float * dst = a.sp_dst + (int64_t) c * a.sp_ch_s;
            if (a.sp_ncols == 3 && a.sp_col0 == a.T) {
                dst[0] = x0;
                dst[1] = x1;
                dst[2] = x2;
            } else {
                #pragma unroll 1
                for (int j = 0; j < a.sp_ncols; ++j) {
                    dst[j] = load_cat((int64_t) a.sp_col0 + j);
                }
            }
        } else if (a.store_kind == INK_PFCONV_STORE_MULTI_CPY) {
            #pragma unroll 1
            for (int k = 0; k < a.n_store; ++k) {
                float * dst = a.st_dst[k] + (int64_t) c * a.st_ch_s[k];
                const int64_t base = (int64_t) a.st_col[k];
                dst[0] = load_cat(base + 0);
                dst[1] = load_cat(base + 1);
                dst[2] = load_cat(base + 2);
            }
        }
    }
}

void ggml_cuda_ink_pfconv(ggml_backend_cuda_context & ctx, const ink_pfconv_args & args) {
    GGML_ASSERT(args.C > 0 && args.T > 0);

    static std::atomic<bool> logged{false};
    if (!logged.exchange(true, std::memory_order_relaxed)) {
        GGML_LOG_WARN("[INK-PFCONV] prompt-width fused short conv ENGAGED (T %d, C %d)\n", args.T, args.C);
    }

    const dim3 block(INK_PFCONV_BLOCK_C, 1, 1);
    const dim3 grid(
        (unsigned) ((args.C + INK_PFCONV_BLOCK_C - 1) / INK_PFCONV_BLOCK_C),
        (unsigned) ((args.T + INK_PFCONV_TILE_T  - 1) / INK_PFCONV_TILE_T),
        1
    );
    cudaStream_t stream = ctx.stream();

    if (args.n_terms == 0) {
        k_ink_pfconv<false, false><<<grid, block, 0, stream>>>(args);
    } else {
        const bool packed_std =
            args.n_terms == 4 &&
            args.col[0] == 3 && args.col[1] == 2 && args.col[2] == 1 && args.col[3] == 0 &&
            args.tap[1] == args.tap[0] + 1 &&
            args.tap[2] == args.tap[0] + 2 &&
            args.tap[3] == args.tap[0] + 3 &&
            args.tap_s1[1] == args.tap_s1[0] && args.tap_s1[2] == args.tap_s1[0] && args.tap_s1[3] == args.tap_s1[0] &&
            args.tap_s2[1] == args.tap_s2[0] && args.tap_s2[2] == args.tap_s2[0] && args.tap_s2[3] == args.tap_s2[0];
        if (packed_std) {
            k_ink_pfconv<true, true><<<grid, block, 0, stream>>>(args);
        } else {
            k_ink_pfconv<true, false><<<grid, block, 0, stream>>>(args);
        }
    }

    CUDA_CHECK(cudaGetLastError());
    g_ink_pfconv_count.fetch_add(1, std::memory_order_relaxed);
}
