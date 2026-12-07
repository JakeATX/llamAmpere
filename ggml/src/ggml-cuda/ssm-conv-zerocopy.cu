// Zero-copy prefill recurrent ssm_conv1d + fused SiLU + fused GDN Q/K RMSNorm+Scale
// (GGML_CUDA_SSM_CONV_ZEROCOPY=1 default ON, =0 disables all Commit 2 hooks).
//
// Eliminates:
//   1. concat_dim0_tile (reads the 3 history tokens directly from conv_state + strided xnew view)
//   2. Separate ssm_conv_long_token_f32 + SiLU pass
//   3. Separate Q/K rms_norm_rows_f32 + scale passes (fuses exact 128-dim block_reduce SUM + rsqrtf + factor)
//   4. Dead Q/K writes into mixed when mixed is only consumed by q_view, k_view, and V-channel views
//
// Bit-exact 0-ULP arithmetic match with ssm_conv_long_token_f32<true> + rms_norm_rows_f32<scale>.

#include "ssm-conv-zerocopy.cuh"
#include "common.cuh"
#include "unary.cuh"

#include <atomic>
#include <cstdlib>

bool ggml_cuda_ssm_conv_zerocopy_enabled() {
    static const bool on = [] {
        const char * e = std::getenv("GGML_CUDA_SSM_CONV_ZEROCOPY");
        return e == nullptr || std::atoi(e) != 0;
    }();
    return on;
}

namespace {

// Each CTA owns one complete 128-channel Q head, K head, or V segment across TT tokens.
// Uses a 4-register sliding window (x0, x1, x2 -> x3) for minimal register pressure (~24 regs, STACK:0, max occupancy).
// Token-tile 0 (blockIdx.z == 0) writes all planned conv-state snapshot windows bit-identically.
template <int TT, bool WRITE_QK_MIXED, bool SPAN>
static __global__ void ssm_conv_norm_prefill_f32(
        const ggml_cuda_conv_ring_args args,
        const float * __restrict__ weights,
        float       * __restrict__ mixed,
        float       * __restrict__ q_out,
        float       * __restrict__ k_out,
        const int channels,
        const int heads,
        const int64_t n_t,
        const float eps,
        const float factor) {
    constexpr int d_conv = 4;
    constexpr int n_keep = d_conv - 1;

    const int     lane    = threadIdx.x; // 0..127
    const int     seq     = blockIdx.x;
    const int     segment = blockIdx.y;  // 0 .. channels/128 - 1
    const int64_t t0      = (int64_t) blockIdx.z * TT;
    const int64_t t_end   = min(t0 + (int64_t) TT, n_t);
    const int     channel = segment * 128 + lane;

    const float * xs = (const float *) ((const char *) args.state + (int64_t) seq * args.state_nb2 + (int64_t) channel * args.state_nb1);
    const char  * xn = (const char *) args.x + (int64_t) seq * args.x_nb2 + (int64_t) channel * args.x_nb1;

    const auto in = [&](const int64_t idx) -> float {
        return idx < n_keep ? xs[idx] : *(const float *) (xn + (idx - n_keep) * args.x_nb0);
    };

    // Write rollback / cache state windows once per (seq, channel) in tile 0.
    // All window destinations are verified non-overlapping with state/x by ggml_cuda_conv_ring_check.
    if (blockIdx.z == 0) {
#pragma unroll
        for (int k = 0; k < GGML_CUDA_CONV_RING_MAX_WIN; ++k) {
            if (k < args.n_win) {
                const ggml_cuda_conv_ring_window & win = args.win[k];
                const int64_t row = win.rows != nullptr ? (int64_t) win.rows[seq] : (int64_t) seq;
                if constexpr (SPAN) {
                    float * out = win.dst + row * win.row_stride + (int64_t) channel * win.ch_stride;
                    for (int j = 0; j < win.n_cols; ++j) {
                        out[j] = in((int64_t) win.s_idx + j);
                    }
                } else {
                    float * out = win.dst + row * win.row_stride + (int64_t) channel * n_keep;
#pragma unroll
                    for (int j = 0; j < n_keep; ++j) {
                        out[j] = in((int64_t) win.s_idx + j);
                    }
                }
            }
        }
    }

    // Coalesced float4 load of the 4 conv1d taps for this channel
    float w0, w1, w2, w3;
    if ((((uintptr_t) weights) & 15u) == 0u) {
        const float4 wv = *reinterpret_cast<const float4 *>(weights + (int64_t) channel * 4);
        w0 = wv.x; w1 = wv.y; w2 = wv.z; w3 = wv.w;
    } else {
        const float * wp = weights + (int64_t) channel * 4;
        w0 = wp[0]; w1 = wp[1]; w2 = wp[2]; w3 = wp[3];
    }

    // Prime the 3-element sliding window for token t0
    float x0 = in(t0 + 0);
    float x1 = in(t0 + 1);
    float x2 = in(t0 + 2);

    const bool is_qk = segment < 2 * heads;
    const int64_t seq_base_mixed = (int64_t) seq * n_t * channels + channel;

    if (is_qk) {
        __shared__ float partial[32];
        float * qk_dst = (segment < heads ? q_out : k_out)
            + ((int64_t) seq * n_t * heads + (segment % heads)) * 128 + lane;
        const int64_t qk_tok_stride = (int64_t) heads * 128;

        for (int64_t t = t0; t < t_end; ++t) {
            const float x3 = in(t + 3);
            float val = 0.0f;
            val += x0 * w0;
            val += x1 * w1;
            val += x2 * w2;
            val += x3 * w3;
            val += 0.0f;
            val = ggml_cuda_op_silu_single(val);

            x0 = x1;
            x1 = x2;
            x2 = x3;

            if constexpr (WRITE_QK_MIXED) {
                mixed[seq_base_mixed + t * channels] = val;
            }

            // Exact match with RMS_NORM -> SCALE (retains eps and two multiplies)
            const float sum  = block_reduce<block_reduce_method::SUM, 128>(val * val, partial);
            const float mean = sum / 128.0f;
            const float norm = rsqrtf(mean + eps);
            qk_dst[t * qk_tok_stride] = factor * (norm * val);
            __syncthreads();
        }
    } else {
        // V channels: pure streaming conv1d + SiLU with zero reductions and zero barriers!
        for (int64_t t = t0; t < t_end; ++t) {
            const float x3 = in(t + 3);
            float val = 0.0f;
            val += x0 * w0;
            val += x1 * w1;
            val += x2 * w2;
            val += x3 * w3;
            val += 0.0f;
            val = ggml_cuda_op_silu_single(val);

            x0 = x1;
            x1 = x2;
            x2 = x3;

            mixed[seq_base_mixed + t * channels] = val;
        }
    }
}

} // namespace

bool ggml_cuda_op_ssm_conv_norm_prefill(
        ggml_backend_cuda_context & ctx,
        ggml_tensor * conv,
        ggml_tensor * mixed,
        ggml_tensor * q,
        ggml_tensor * k,
        float eps,
        bool write_qk_mixed) {
    if (ggml_get_op_params_i32(conv, 0) != 0) {
        return false;
    }
    for (auto & entry : ctx.conv_rings) {
        if (entry.conv != conv) {
            continue;
        }
        constexpr int TT = 64;
        const int64_t ch    = conv->ne[0];
        const int64_t n_t   = conv->ne[1];
        const int64_t n_s   = conv->ne[2];
        const int64_t gy    = ch / 128;
        const int64_t gz    = (n_t + TT - 1) / TT;
        if (gy < 1 || gy > 65535 || gz < 1 || gz > 65535 || n_s < 1 || n_s > 65535) {
            return false;
        }
        const int     heads = (int) q->ne[1];
        const float   fac   = 1.0f / sqrtf(128.0f);
        const bool    span  = entry.args.has_span && ggml_cuda_conv_span_enabled();

        const dim3 grid((unsigned) n_s, (unsigned) gy, (unsigned) gz);
        const dim3 block(128, 1, 1);
        cudaStream_t stream = ctx.stream();

        if (write_qk_mixed) {
            if (span) {
                ssm_conv_norm_prefill_f32<TT, true, true><<<grid, block, 0, stream>>>(
                    entry.args, (const float *) conv->src[1]->data, (float *) mixed->data,
                    (float *) q->data, (float *) k->data, (int) ch, heads, n_t, eps, fac);
            } else {
                ssm_conv_norm_prefill_f32<TT, true, false><<<grid, block, 0, stream>>>(
                    entry.args, (const float *) conv->src[1]->data, (float *) mixed->data,
                    (float *) q->data, (float *) k->data, (int) ch, heads, n_t, eps, fac);
            }
        } else {
            if (span) {
                ssm_conv_norm_prefill_f32<TT, false, true><<<grid, block, 0, stream>>>(
                    entry.args, (const float *) conv->src[1]->data, (float *) mixed->data,
                    (float *) q->data, (float *) k->data, (int) ch, heads, n_t, eps, fac);
            } else {
                ssm_conv_norm_prefill_f32<TT, false, false><<<grid, block, 0, stream>>>(
                    entry.args, (const float *) conv->src[1]->data, (float *) mixed->data,
                    (float *) q->data, (float *) k->data, (int) ch, heads, n_t, eps, fac);
            }
        }
        CUDA_CHECK(cudaGetLastError());
        entry.used = true;
        ctx.fusion_stats.conv_ring++;

        static std::atomic<bool> logged{false};
        if (!logged.exchange(true)) {
            GGML_LOG_INFO("[SSM-CONV-ZC] prefill zero-copy conv1d+SiLU+QK-norm engaged (ch=%lld, T=%lld, heads=%d, write_qk_mixed=%d)\n",
                (long long) ch, (long long) n_t, heads, write_qk_mixed ? 1 : 0);
        }
        return true;
    }
    return false;
}
