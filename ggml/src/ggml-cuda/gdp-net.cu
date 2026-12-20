// [M5-GDP] Fused GDP linear attention for Mistral 5 Nano: three delta-rule updates per token on a true 128 x 64 state.
//
// The unfused graph pads the state to 128 x 128 and runs ggml_gated_delta_net three times per token (half the state is
// zeros; the state is read and written three times). Here a warp keeps NC columns of the state in registers for the
// whole token run (a column = one value dim j, 128 key elements spread over the 32 lanes, 4 per lane) and applies the
// three updates in one go. Columns are independent (the Gram of the three k vectors does not depend on j), so there is
// no cross-warp traffic in the recurrence; a CTA is (head, sequence, column group) and the per-token inputs (q, 3 k,
// 3 v, 3 beta, decay) are staged in shared memory a tile of tokens at a time and shared by its warps.
//
// Three paths (same kernel, different tiles / widths), chosen from T = tokens per sequence:
//   decode  T == 1     TILE 1,  2 warps x 2 columns  (many small CTAs: the state read / write is the cost)
//   draft   2 <= T <= 8 TILE 8, 4 warps x 4 columns (one tile = the whole draft, snapshots per token)
//   prefill T > 8      TILE 16, 4 warps x 4 columns (state stays in registers for the entire run)
//
// Two arithmetic variants:
//   rank3 = 0 (default)  the updates in the exact unfused CUDA kernel order (ggml-cuda/gated_delta_net.cu:
//                        gated_delta_net_cuda / ilp / r16 / khshare): dot product on the un-decayed state,
//                        g_val = exp(decay) on update 0 and 1.0f on updates 1..R-1, delta = (v - g_val * kv) * b,
//                        s = g_val * s + k * delta. This matches LLAMA_M5_GDP_FUSED=0 with GGML_CUDA_GDN_CHUNKED=0
//                        (note: with default GGML_CUDA_GDN_CHUNKED=1, the unfused padded path switches to the FP16
//                        chunked tensor-core kernel once 3*T >= 64, i.e. T >= 22, which is not bit-identical to F32).
//   rank3 = 1            GGML_CUDA_GDP_RANK3=1: one rank-3 update. All dot products of the token (S^T k_a, S^T q and the
//                        k_a.k_b / k_a.q Gram terms) are reduced together from the OLD state, then
//                          u_a = beta_a (v_a - d S^T k_a - sum_{b<a} (k_b.k_a) u_b),  S' = d S + sum_a k_a u_a^T,
//                          out = (d S^T q + sum_a (k_a.q) u_a) / sqrt(D).
//                        Equal in exact arithmetic (tests/gdp_net_ref.py); it changes the rounding, so it has its own
//                        off switch and is off until a speed + KLD gate says otherwise.
//
// UNCOMPILED: written without nvcc access (build is arranged by the coordinator).

// tests/gdp-net-host-emu.cpp includes this file with GDP_NET_HOST_EMU defined to run the kernel body on the host.
#ifndef GDP_NET_HOST_EMU
#include "gdp-net.cuh"
#include "gdp-tapefold.cuh"
#endif

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

static constexpr int GDP_D  = 128; // key width
static constexpr int GDP_DV = 64;  // value width
static constexpr int GDP_R  = 3;   // updates per token

// sum over the 32 lanes, every lane gets the result; N independent chains interleaved at each butterfly stage
template <int N>
static __device__ __forceinline__ void gdp_reduce(float (&x)[N]) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
#pragma unroll
        for (int c = 0; c < N; ++c) {
            x[c] += __shfl_xor_sync(0xffffffff, x[c], off, 32);
        }
    }
}

template <int NW, int NC, int TILE, bool RANK3>
__global__ void __launch_bounds__(32 * NW)
gdp_net_cuda(const float *   __restrict__ q,
             const float *   __restrict__ k,
             const float *   __restrict__ v,
             const float *   __restrict__ beta,
             const float *   __restrict__ decay,
             const float *   __restrict__ state_in,
             const int32_t * __restrict__ lens,
             float *         __restrict__ dst,
             const int64_t H, const int64_t N, const int64_t T, const int64_t n_seqs, const int n_snap,
             const int64_t sq1, const int64_t sq2,
             const int64_t sk1, const int64_t sk2, const int64_t sk3,
             const int64_t sv1, const int64_t sv2, const int64_t sv3,
             const float scale) {
    constexpr int D    = GDP_D;
    constexpr int DV   = GDP_DV;
    constexpr int R    = GDP_R;
    constexpr int COLS = NW * NC;     // columns per CTA
    constexpr int RPL  = D / 32;      // state rows per lane
    static_assert(DV % COLS == 0, "column groups must tile the value width");

    const int     h      = blockIdx.x;
    const int     seq    = blockIdx.y;
    const int     lane   = threadIdx.x;
    const int     w      = threadIdx.y;
    const int     tid    = w * 32 + lane;
    const int     nthr   = NW * 32;
    const int     cbase  = blockIdx.z * COLS;      // first column of the CTA
    const int     col0   = cbase + w * NC;         // first column of this warp
    const int64_t head   = (int64_t) seq * H + h;  // the (sequence, head) state block

    int len = lens != nullptr ? (int) lens[seq] : (int) T;
    len = max(0, min(len, (int) T));

    float * attn  = dst;                            // [DV, H, N]
    float * snaps = dst + DV * H * N;               // n_snap slots of D*DV*H*n_seqs
    const int64_t slot_stride = (int64_t) D * DV * H * n_seqs;

    // the state: s[c][r] = S[r*32 + lane][col0 + c]; row j of the stored state is column j of S, contiguous over the key index
    float s[NC][RPL];
    {
        const float * sp = state_in + head * D * DV + (int64_t) col0 * D;
#pragma unroll
        for (int c = 0; c < NC; ++c) {
#pragma unroll
            for (int r = 0; r < RPL; ++r) {
                s[c][r] = sp[c * D + r * 32 + lane];
            }
        }
    }

    __shared__ float s_q[TILE * D];
    __shared__ float s_k[TILE * R * D];
    __shared__ float s_v[TILE * R * COLS];
    __shared__ float s_b[TILE * R];
    __shared__ float s_d[TILE];                     // exp(decay)
    __shared__ float s_g[RANK3 ? TILE * 3 : 1];     // k0.k1, k0.k2, k1.k2
    __shared__ float s_kq[RANK3 ? TILE * 3 : 1];    // k_a . q

    for (int t0 = 0; t0 < len; t0 += TILE) {
        const int     nt = min(TILE, len - t0);
        const int64_t n0 = (int64_t) seq * T + t0;  // first token of the tile

        // ---- stage the tile's inputs (all threads of the CTA) ----
        for (int i = tid; i < nt * D; i += nthr) {
            const int tt = i / D;
            s_q[i] = q[(n0 + tt) * sq2 + h * sq1 + (i - tt * D)];
        }
        for (int i = tid; i < nt * R * D; i += nthr) {
            const int tt = i / (R * D);
            const int a  = (i - tt * R * D) / D;
            const int e  = i - (tt * R + a) * D;
            s_k[i] = k[(n0 + tt) * sk3 + a * sk2 + h * sk1 + e];
        }
        for (int i = tid; i < nt * R * COLS; i += nthr) {
            const int tt = i / (R * COLS);
            const int a  = (i - tt * R * COLS) / COLS;
            const int j  = i - (tt * R + a) * COLS;
            s_v[i] = v[(n0 + tt) * sv3 + a * sv2 + h * sv1 + cbase + j];
        }
        for (int i = tid; i < nt * R; i += nthr) {
            const int tt = i / R;
            const int a  = i - tt * R;
            s_b[i] = beta[((n0 + tt) * R + a) * H + h];
        }
        for (int tt = tid; tt < nt; tt += nthr) {
            s_d[tt] = expf(decay[(n0 + tt) * H + h]);
        }
        __syncthreads();

        // ---- rank-3 only: the token's k.k and k.q dot products, once per CTA instead of once per warp ----
        if constexpr (RANK3) {
            for (int tt = w; tt < nt; tt += NW) {
                float g[6] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
                for (int r = 0; r < RPL; ++r) {
                    const int   i  = r * 32 + lane;
                    const float k0 = s_k[(tt * R + 0) * D + i];
                    const float k1 = s_k[(tt * R + 1) * D + i];
                    const float k2 = s_k[(tt * R + 2) * D + i];
                    const float qq = s_q[tt * D + i];
                    g[0] += k0 * k1;
                    g[1] += k0 * k2;
                    g[2] += k1 * k2;
                    g[3] += k0 * qq;
                    g[4] += k1 * qq;
                    g[5] += k2 * qq;
                }
                gdp_reduce<6>(g);
                if (lane == 0) {
#pragma unroll
                    for (int x = 0; x < 3; ++x) {
                        s_g [tt * 3 + x] = g[x];
                        s_kq[tt * 3 + x] = g[3 + x];
                    }
                }
            }
            __syncthreads();
        }

        // ---- the tokens of the tile ----
        for (int tt = 0; tt < nt; ++tt) {
            float kr[R][RPL];
            float qr[RPL];
#pragma unroll
            for (int r = 0; r < RPL; ++r) {
                qr[r] = s_q[tt * D + r * 32 + lane];
#pragma unroll
                for (int a = 0; a < R; ++a) {
                    kr[a][r] = s_k[(tt * R + a) * D + r * 32 + lane];
                }
            }
            const float dg = s_d[tt];
            float attn_c[NC];

            if constexpr (!RANK3) {
                // fold decay into delta and the state update to match ggml-cuda/gated_delta_net.cu
                // (gated_delta_net_cuda / ilp / r16 / khshare): g_val = exp(decay) on update 0, 1.0f on updates 1..R-1
#pragma unroll
                for (int c = 0; c < NC; ++c) {
                    attn_c[c] = 0.0f;
                }
#pragma unroll
                for (int a = 0; a < R; ++a) {
                    const float g_val = (a == 0) ? dg : 1.0f;
                    float kv[NC];
#pragma unroll
                    for (int c = 0; c < NC; ++c) {
                        kv[c] = 0.0f;
#pragma unroll
                        for (int r = 0; r < RPL; ++r) {
                            kv[c] += s[c][r] * kr[a][r];
                        }
                    }
                    gdp_reduce<NC>(kv);
                    const float b = s_b[tt * R + a];
#pragma unroll
                    for (int c = 0; c < NC; ++c) {
                        const float delta = (s_v[(tt * R + a) * COLS + w * NC + c] - g_val * kv[c]) * b;
#pragma unroll
                        for (int r = 0; r < RPL; ++r) {
                            s[c][r] = g_val * s[c][r] + kr[a][r] * delta;
                            if (a == R - 1) {
                                attn_c[c] += s[c][r] * qr[r];
                            }
                        }
                    }
                }
                gdp_reduce<NC>(attn_c);
            } else {
                // one pass over the old state: S^T k_a (a = 0..2) and S^T q for every column, in one reduction
                float red[(R + 1) * NC];
#pragma unroll
                for (int c = 0; c < NC; ++c) {
#pragma unroll
                    for (int a = 0; a <= R; ++a) {
                        red[a * NC + c] = 0.0f;
                    }
#pragma unroll
                    for (int r = 0; r < RPL; ++r) {
#pragma unroll
                        for (int a = 0; a < R; ++a) {
                            red[a * NC + c] += s[c][r] * kr[a][r];
                        }
                        red[R * NC + c] += s[c][r] * qr[r];
                    }
                }
                gdp_reduce<(R + 1) * NC>(red);

                const float g01 = s_g[tt * 3 + 0], g02 = s_g[tt * 3 + 1], g12 = s_g[tt * 3 + 2];
                const float kq0 = s_kq[tt * 3 + 0], kq1 = s_kq[tt * 3 + 1], kq2 = s_kq[tt * 3 + 2];
                const float b0  = s_b[tt * R + 0],  b1  = s_b[tt * R + 1],  b2  = s_b[tt * R + 2];
#pragma unroll
                for (int c = 0; c < NC; ++c) {
                    const int   j  = w * NC + c;
                    const float u0 = (s_v[(tt * R + 0) * COLS + j] - dg * red[0 * NC + c]) * b0;
                    const float u1 = (s_v[(tt * R + 1) * COLS + j] - dg * red[1 * NC + c] - g01 * u0) * b1;
                    const float u2 = (s_v[(tt * R + 2) * COLS + j] - dg * red[2 * NC + c] - g02 * u0 - g12 * u1) * b2;
                    attn_c[c] = dg * red[R * NC + c] + kq0 * u0 + kq1 * u1 + kq2 * u2;
#pragma unroll
                    for (int r = 0; r < RPL; ++r) {
                        s[c][r] = dg * s[c][r] + kr[0][r] * u0 + kr[1][r] * u1 + kr[2][r] * u2;
                    }
                }
            }

            const int64_t n = n0 + tt;
            if (lane == 0) {
#pragma unroll
                for (int c = 0; c < NC; ++c) {
                    attn[n * H * DV + (int64_t) h * DV + col0 + c] = attn_c[c] * scale;
                }
            }

            // rollback snapshot: slot 0 = the state after the sequence's last token, slot s = s tokens back
            const int slot = len - 1 - (t0 + tt);
            if (slot < n_snap) {
                float * sp = snaps + (int64_t) slot * slot_stride + head * D * DV + (int64_t) col0 * D;
#pragma unroll
                for (int c = 0; c < NC; ++c) {
#pragma unroll
                    for (int r = 0; r < RPL; ++r) {
                        sp[c * D + r * 32 + lane] = s[c][r];
                    }
                }
            }
        }
        __syncthreads(); // the next tile overwrites the staged inputs
    }

    if (len == 0) { // nothing ran: slot 0 is still the (unchanged) state
        float * sp = snaps + head * D * DV + (int64_t) col0 * D;
#pragma unroll
        for (int c = 0; c < NC; ++c) {
#pragma unroll
            for (int r = 0; r < RPL; ++r) {
                sp[c * D + r * 32 + lane] = s[c][r];
            }
        }
    }
    if (lane == 0) { // padded tokens of a sequence shorter than T read as zero
        for (int tp = len; tp < (int) T; ++tp) {
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                attn[((int64_t) seq * T + tp) * H * DV + (int64_t) h * DV + col0 + c] = 0.0f;
            }
        }
    }
}

#ifndef GDP_NET_HOST_EMU
static bool gdp_rank3_env() {
    static const bool on = [] {
        const char * e = std::getenv("GGML_CUDA_GDP_RANK3");
        return e != nullptr && e[0] != '\0' && std::atoi(e) != 0;
    }();
    return on;
}

// per device and arithmetic: launch calls accepted, kept separate for eager enqueues, graph captures, and unknown capture state
// (submission counts only, not proof of execution)
static std::atomic<uint64_t> g_gdp_eager[GGML_CUDA_MAX_DEVICES][2];
static std::atomic<uint64_t> g_gdp_captures[GGML_CUDA_MAX_DEVICES][2];
static std::atomic<uint64_t> g_gdp_cap_unknown[GGML_CUDA_MAX_DEVICES][2];

uint64_t ggml_cuda_gdp_net_dispatch_count(int device, bool rank3) {
    if (device < 0 || device >= GGML_CUDA_MAX_DEVICES) {
        return 0;
    }
    const int idx = rank3 ? 1 : 0;
    return g_gdp_eager[device][idx].load(std::memory_order_relaxed) +
           g_gdp_captures[device][idx].load(std::memory_order_relaxed) +
           g_gdp_cap_unknown[device][idx].load(std::memory_order_relaxed);
}

bool ggml_cuda_gdp_net_supported(const ggml_tensor * op) {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    GGML_UNUSED(op);
    return false; // 32-lane warps assumed
#else
    if (op != nullptr && op->op == GGML_OP_GDP_NET &&
            ggml_get_op_params_i32(op, 1) == GGML_GDP_MODE_TAPEFOLD) {
        return ggml_cuda_gdp_tapefold_supported(op);
    }
    // the shared validator: types, shapes, strides (multiples of 4 bytes), lens size, n_snap and T limits, result size.
    // T <= GGML_GDP_MAX_TOKENS_PER_SEQ (2^20) there keeps every int token counter and tile step in this kernel in range.
    if (!ggml_gdp_net_valid(op)) {
        return false;
    }
    return op->src[0]->ne[0] == GDP_D && op->src[2]->ne[0] == GDP_DV && op->src[1]->ne[2] == GDP_R;
#endif
}

template <int NW, int NC, int TILE, bool RANK3>
static void gdp_launch(ggml_backend_cuda_context & ctx, const ggml_tensor * dst, const char * path) {
    const ggml_tensor * q = dst->src[0];
    const ggml_tensor * k = dst->src[1];
    const ggml_tensor * v = dst->src[2];

    const int64_t H = q->ne[1];
    const int64_t N = q->ne[2];
    const int64_t S = dst->src[5]->ne[3];
    const int64_t T = N / S;
    const int     n_snap = ggml_get_op_params_i32(dst, 0);

    constexpr int es = sizeof(float);
    const dim3 grid((unsigned) H, (unsigned) S, GDP_DV / (NW * NC));
    const dim3 block(32, NW);

    gdp_net_cuda<NW, NC, TILE, RANK3><<<grid, block, 0, ctx.stream()>>>(
        (const float *) q->data, (const float *) k->data, (const float *) v->data,
        (const float *) dst->src[3]->data, (const float *) dst->src[4]->data,
        (const float *) dst->src[5]->data,
        dst->src[6] ? (const int32_t *) dst->src[6]->data : nullptr,
        (float *) dst->data,
        H, N, T, S, n_snap,
        q->nb[1] / es, q->nb[2] / es,
        k->nb[1] / es, k->nb[2] / es, k->nb[3] / es,
        v->nb[1] / es, v->nb[2] / es, v->nb[3] / es,
        1.0f / sqrtf((float) GDP_D));
    CUDA_CHECK(cudaGetLastError());

    // after the launch call was accepted: count eager enqueues, graph captures, and unknown capture-status queries
    // separately (submission counts only, not proof of execution), and print once per device, arithmetic and mode.
    const int dev = ctx.device;
    if (dev >= 0 && dev < GGML_CUDA_MAX_DEVICES) {
        cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
        const cudaError_t cap_err = cudaStreamIsCapturing(ctx.stream(), &cap);
        const int idx = RANK3 ? 1 : 0;
        static std::atomic<uint32_t> printed[GGML_CUDA_MAX_DEVICES]; // bits 0/1: eager, 2/3: capture, 4/5: unknown
        if (cap_err != cudaSuccess) {
            cudaGetLastError();
            g_gdp_cap_unknown[dev][idx].fetch_add(1, std::memory_order_relaxed);
            const uint32_t bit = 1u << (4 + idx);
            if ((printed[dev].fetch_or(bit, std::memory_order_relaxed) & bit) == 0) {
                fprintf(stderr, "[M5-GDP] gdp_net CUDA: launch accepted on device %d (capture status unknown: %s): path=%s arithmetic=%s\n",
                        dev, cudaGetErrorString(cap_err), path, RANK3 ? "rank3" : "sequential");
            }
        } else if (cap != cudaStreamCaptureStatusNone) {
            g_gdp_captures[dev][idx].fetch_add(1, std::memory_order_relaxed);
            const uint32_t bit = 1u << (2 + idx);
            if ((printed[dev].fetch_or(bit, std::memory_order_relaxed) & bit) == 0) {
                fprintf(stderr, "[M5-GDP] gdp_net CUDA: kernel captured into a CUDA graph on device %d (not yet executed): path=%s arithmetic=%s\n",
                        dev, path, RANK3 ? "rank3" : "sequential");
            }
        } else {
            g_gdp_eager[dev][idx].fetch_add(1, std::memory_order_relaxed);
            const uint32_t bit = 1u << idx;
            if ((printed[dev].fetch_or(bit, std::memory_order_relaxed) & bit) == 0) {
                fprintf(stderr, "[M5-GDP] fused gdp_net CUDA engaged on device %d: kernel enqueued, path=%s arithmetic=%s "
                                "(GGML_CUDA_GDP_RANK3=1 selects the one-pass rank-3 arithmetic, off by default)\n",
                        dev, path, RANK3 ? "rank3" : "sequential");
            }
        }
    }
}

void ggml_cuda_gdp_net(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    GGML_ASSERT(ggml_cuda_gdp_net_supported(dst));

    if (ggml_get_op_params_i32(dst, 1) == GGML_GDP_MODE_TAPEFOLD) {
        ggml_cuda_gdp_tapefold(ctx, dst);
        return;
    }

    const int64_t T     = dst->src[0]->ne[2] / dst->src[5]->ne[3];
    const bool    rank3 = gdp_rank3_env();

    if (T == 1) {
        rank3 ? gdp_launch<2, 2, 1, true >(ctx, dst, "decode") : gdp_launch<2, 2, 1, false>(ctx, dst, "decode");
    } else if (T <= 8) {
        rank3 ? gdp_launch<4, 4, 8, true >(ctx, dst, "draft")  : gdp_launch<4, 4, 8, false>(ctx, dst, "draft");
    } else {
        rank3 ? gdp_launch<4, 4, 16, true>(ctx, dst, "prefill") : gdp_launch<4, 4, 16, false>(ctx, dst, "prefill");
    }
}

#endif // GDP_NET_HOST_EMU
