// Clean-room deferred tape-folding + single-kernel SMEM-fused GDP linear attention (Ampere sm_86).
//
// Design:
//   - Committed recurrent state (S_commit: 128 x 64 per head) and committed conv1d window (R_commit: 3 taps)
//     are never overwritten by unverified speculative tokens.
//   - Verify step t (1 <= T <= 8) records each token's compact inputs (raw_q[128], raw_k[384], raw_v[192],
//     activated beta[3], clamped log-decay[1] = 708 floats/head/token) into a ping-pong tape bank.
//   - On step t+1 (or an explicit T=0 flush), a single 8-warp (256-thread) CTA per (head, seq):
//       1. Loads S_commit into registers (8 columns/warp x 4 key rows/lane = 32 regs/thread) and R_commit +
//          conv1d weights into static SMEM (~25.0 KiB total, 0 bank conflicts).
//       2. Folds ONLY the accepted pending_len (0..max_tape) tokens from tape_in_bank through conv1d+SiLU+
//          k-L2Norm and the 3-update sequential GDP recurrence in registers.
//       3. Writes updated S_commit' and R_commit' ONCE to the committed cache rows (0 state snapshots, 0 rollback).
//       4. Runs conv1d+SiLU + q/k-L2Norm + beta/decay gates + 3-update GDP recurrence + gated per-head RMSNorm
//          for all cur_len (0..T <= 8) current tokens in registers/SMEM, writing dst and tape_out_bank.
//
// tests/test-gdp-tapefold-cpu.cpp includes this file with GDP_TAPEFOLD_HOST_EMU defined to test the exact
// kernel body on host.
#ifndef GDP_TAPEFOLD_HOST_EMU
#include "gdp-tapefold.cuh"
#endif

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

static constexpr int GDP_TF_D          = 128; // key dim
static constexpr int GDP_TF_DV         = 64;  // value dim
static constexpr int GDP_TF_R          = 3;   // delta updates per token
static constexpr int GDP_TF_KCONV      = 4;   // causal conv1d width
static constexpr int GDP_TF_C_HEAD     = GDP_TF_D + GDP_TF_R * (GDP_TF_D + GDP_TF_DV); // 704
static constexpr int GDP_TF_TAPE_HEAD  = GDP_TF_C_HEAD + GDP_TF_R + 1;                 // 708
static constexpr int GDP_TF_NW         = 8;   // warps per CTA (256 threads)
static constexpr int GDP_TF_NC         = 8;   // value columns per warp (8 * 8 = 64 = DV)
static constexpr int GDP_TF_RPL        = 4;   // key rows per lane (32 * 4 = 128 = D)

template <int N>
static __device__ __forceinline__ void gdp_tf_warp_sum(float (&x)[N]) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
#pragma unroll
        for (int c = 0; c < N; ++c) {
            x[c] += __shfl_xor_sync(0xffffffff, x[c], off, 32);
        }
    }
}

static __device__ __forceinline__ float gdp_tf_warp_sum1(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffff, v, off, 32);
    }
    return v;
}

static __device__ __forceinline__ float gdp_tf_silu(float x) {
    return x / (1.0f + expf(-x));
}

static __device__ __forceinline__ float gdp_tf_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

static __device__ __forceinline__ float gdp_tf_softplus(float x) {
    return (x > 20.0f) ? x : logf(1.0f + expf(x));
}

// Map local per-head channel ch in [0, 704) to global conv channel in [0, H * 704).
// Matches nemochonk.cpp concatenation order: q [D, H], k [D, H, R] (update-major), v [Dv, H, R] (update-major).
static __device__ __forceinline__ int gdp_tf_global_ch(int h, int H, int ch) {
    if (ch < GDP_TF_D) {
        return h * GDP_TF_D + ch;
    }
    if (ch < GDP_TF_D + GDP_TF_R * GDP_TF_D) {
        const int rem = ch - GDP_TF_D;
        const int a   = rem >> 7;
        const int e   = rem & 127;
        return H * GDP_TF_D + (a * H + h) * GDP_TF_D + e;
    }
    const int rem = ch - (GDP_TF_D + GDP_TF_R * GDP_TF_D);
    const int a   = rem >> 6;
    const int j   = rem & 63;
    return (1 + GDP_TF_R) * H * GDP_TF_D + (a * H + h) * GDP_TF_DV + j;
}

// Warp-level L2 normalization over 128 elements in place (matches build_gdn_l2_norm: rms_norm(x, eps/128) / sqrt(128)).
static __device__ __forceinline__ void gdp_tf_warp_l2_norm_128(float * vec, int lane, float l2_eps) {
    float v[GDP_TF_RPL];
    float sq = 0.0f;
#pragma unroll
    for (int r = 0; r < GDP_TF_RPL; ++r) {
        v[r] = vec[r * 32 + lane];
        sq += v[r] * v[r];
    }
    sq = gdp_tf_warp_sum1(sq);
    const float inv_n     = 1.0f / (float) GDP_TF_D;
    const float inv_sqrtN = 1.0f / sqrtf((float) GDP_TF_D);
    const float scale     = rsqrtf(sq * inv_n + l2_eps * inv_n) * inv_sqrtN;
#pragma unroll
    for (int r = 0; r < GDP_TF_RPL; ++r) {
        vec[r * 32 + lane] = v[r] * scale;
    }
}

template <bool AllowTree>
__global__ void __launch_bounds__(32 * GDP_TF_NW)
gdp_tapefold_cuda_impl(
        float *       __restrict__ state,       // [D*Dv*H, mem_size], row stride = state_stride floats
        float *       __restrict__ conv_state,  // [3*C_conv, mem_size], row stride = conv_stride floats
        float *       __restrict__ tape,        // [2*max_tape*H*708, mem_size], row stride = tape_stride floats
        const float * __restrict__ conv_w,      // [4, C_conv]
        const int32_t * __restrict__ ctrl,      // [8, S]
        const float * __restrict__ lparams,     // [Dv*H + 2*H] = {ssm_norm[Dv*H], dt_b[H], ssm_a[H]} (NULL if T==0)
        const float * __restrict__ raw_q,       // [D*H, N]       (NULL if T==0)
        const float * __restrict__ raw_k,       // [D*H*R, N]     (NULL if T==0)
        const float * __restrict__ raw_v,       // [Dv*H*R, N]    (NULL if T==0)
        const float * __restrict__ raw_beta,    // [H*R, N]       (NULL if T==0)
        const float * __restrict__ raw_alpha,   // [H, N]         (NULL if T==0)
        const float * __restrict__ raw_wg,      // [Dv*H, N]      (NULL if T==0)
        float *       __restrict__ dst,         // [Dv*H, N] (or [1] if T==0)
        const int     H,
        const int     T,
        const int     max_tape,
        const int     mem_size,
        const int64_t state_stride,
        const int64_t conv_stride,
        const int64_t tape_stride,
        const float   l2_eps,
        const float   rms_eps,
        const float   decay_min) {
    constexpr int D         = GDP_TF_D;
    constexpr int DV        = GDP_TF_DV;
    constexpr int R         = GDP_TF_R;
    constexpr int C_HEAD    = GDP_TF_C_HEAD;
    constexpr int TAPE_HEAD = GDP_TF_TAPE_HEAD;
    constexpr int NW        = GDP_TF_NW;
    constexpr int NC        = GDP_TF_NC;
    constexpr int RPL       = GDP_TF_RPL;
    constexpr int NTHR      = 32 * NW;

    const int h    = blockIdx.x;
    const int seq  = blockIdx.y;
    const int lane = threadIdx.x;
    const int w    = threadIdx.y;
    const int tid  = w * 32 + lane;
    const int col0 = w * NC;

    // Decode & bounds-check per-sequence control record
    const int32_t * c_row      = ctrl + (int64_t) seq * GGML_GDP_TF_CTRL_STRIDE;
    const int cell_id          = (int) c_row[0];
    const int pending_len_raw  = (int) c_row[1];
    const int cur_len          = (int) c_row[2];
    const int tape_in_bank     = (int) c_row[3];
    const int tape_out_bank    = (int) c_row[4];
    const int flags            = (int) c_row[5];
    const int src_cell_id      = (int) c_row[6];
    const uint32_t tree_ctrl   = AllowTree ? (uint32_t) c_row[7] : 0u;

    if (cell_id < 0 || cell_id >= mem_size) {
        return;
    }
    if (src_cell_id < -1 || src_cell_id >= mem_size) {
        return;
    }
    if (pending_len_raw < 0 || pending_len_raw > max_tape) {
        return;
    }
    if (cur_len < 0 || cur_len > T || cur_len > max_tape) {
        return;
    }
    if ((tape_in_bank & ~1) != 0 || (tape_out_bank & ~1) != 0) {
        return;
    }

    const int eff_pending = (src_cell_id < 0) ? 0 : pending_len_raw;
    uint32_t pending_mask = 0u;
    bool has_tree_parent  = false;
    if constexpr (AllowTree) {
        const uint32_t valid_tape_mask = (max_tape >= 32) ? 0xFFFFFFFFu : ((1u << max_tape) - 1u);
        const uint32_t raw_pending_mask = (src_cell_id < 0) ? 0u : (tree_ctrl & GGML_GDP_TF_TREE_MASK_BITS);
        if ((raw_pending_mask & ~valid_tape_mask) != 0u) {
            return;
        }
        has_tree_parent = (tree_ctrl & GGML_GDP_TF_TREE_PARENT_BIT) != 0u;
        if (has_tree_parent) {
            if (cur_len > 8) {
                return;
            }
            for (int tt = 1; tt < cur_len; ++tt) {
                const int p_tt = (int) ((tree_ctrl >> (GGML_GDP_TF_TREE_PARENT_SH + (tt - 1) * 3)) & 7u);
                if (p_tt != tt - 1 && p_tt != 0) {
                    return;
                }
            }
        }
        pending_mask = (raw_pending_mask != 0u)
            ? raw_pending_mask
            : (eff_pending > 0 ? ((1u << eff_pending) - 1u) : 0u);
    }

    const bool commit_cur  = (flags & GGML_GDP_TF_FLAG_COMMIT_CUR) != 0;
    const bool write_tape  = (flags & GGML_GDP_TF_FLAG_WRITE_TAPE) != 0 && !commit_cur;
    if constexpr (AllowTree) {
        if (commit_cur && has_tree_parent) {
            return; // commit_cur would commit the last tree column's state; tree mode requires deferred tape
        }
    }

    // Fast exit when nothing to fold, nothing to run, and cell is already in place
    const bool has_pending = AllowTree ? (pending_mask != 0u) : (eff_pending > 0);
    if (!has_pending && cur_len == 0 && src_cell_id == cell_id) {
        if (T > 0 && lane == 0) {
            for (int tp = 0; tp < T; ++tp) {
                const int64_t n = (int64_t) seq * T + tp;
#pragma unroll
                for (int c = 0; c < NC; ++c) {
                    dst[n * (int64_t) H * DV + (int64_t) h * DV + col0 + c] = 0.0f;
                }
            }
        }
        return;
    }

    // Static SMEM layout: 25,616 B total (< 48 KiB, zero bank conflicts)
    __shared__ float s_ring[4][C_HEAD];       // 11,264 B
    __shared__ float s_cw[GDP_TF_KCONV][C_HEAD]; // 11,264 B
    __shared__ float s_q[D];                  //    512 B
    __shared__ float s_k[R * D];              //  1,536 B
    __shared__ float s_v[R * DV];             //    768 B
    __shared__ float s_out[DV];               //    256 B
    __shared__ float s_b[R];                  //     12 B
    __shared__ float s_dg;                    //      4 B

    // 1. Load committed state S_commit into registers (32 regs/thread)
    float s[NC][RPL];
    if (src_cell_id < 0) {
#pragma unroll
        for (int c = 0; c < NC; ++c) {
#pragma unroll
            for (int r = 0; r < RPL; ++r) {
                s[c][r] = 0.0f;
            }
        }
    } else {
        const float * sp_in = state + (int64_t) src_cell_id * state_stride
                            + (int64_t) h * D * DV + (int64_t) col0 * D;
#pragma unroll
        for (int c = 0; c < NC; ++c) {
#pragma unroll
            for (int r = 0; r < RPL; ++r) {
                s[c][r] = sp_in[c * D + r * 32 + lane];
            }
        }
    }

    // 2. Stage conv1d weights and committed 3-tap conv history R_commit into SMEM
    const float * rp_in = (src_cell_id >= 0) ? (conv_state + (int64_t) src_cell_id * conv_stride) : nullptr;
    for (int ch = tid; ch < C_HEAD; ch += NTHR) {
        const int gch = gdp_tf_global_ch(h, H, ch);
        const float * cw = conv_w + (int64_t) gch * GDP_TF_KCONV;
        s_cw[0][ch] = cw[0];
        s_cw[1][ch] = cw[1];
        s_cw[2][ch] = cw[2];
        s_cw[3][ch] = cw[3];
        if (rp_in != nullptr) {
            const float * rs = rp_in + (int64_t) gch * 3;
            s_ring[0][ch] = rs[0];
            s_ring[1][ch] = rs[1];
            s_ring[2][ch] = rs[2];
        } else {
            s_ring[0][ch] = 0.0f;
            s_ring[1][ch] = 0.0f;
            s_ring[2][ch] = 0.0f;
        }
    }
    __syncthreads();

    int win_pos = 3;

    // 3. Phase 1: Fold accepted pending tokens (contiguous 0..eff_pending-1, or sparse pending_mask) into register state & conv ring
    const float * tape_in_base = has_pending
        ? (tape + (int64_t) src_cell_id * tape_stride + (int64_t) tape_in_bank * max_tape * H * TAPE_HEAD)
        : nullptr;

    const int p_end = AllowTree ? max_tape : eff_pending;
    for (int p = 0; p < p_end; ++p) {
        if constexpr (AllowTree) {
            if ((pending_mask & (1u << p)) == 0u) {
                continue;
            }
        }
        const float * tp = tape_in_base + ((int64_t) p * H + h) * TAPE_HEAD;
        const int slot3 = win_pos & 3;
        const int slot2 = (win_pos - 1) & 3;
        const int slot1 = (win_pos - 2) & 3;
        const int slot0 = (win_pos - 3) & 3;

        for (int ch = tid; ch < C_HEAD; ch += NTHR) {
            const float x3 = tp[ch];
            s_ring[slot3][ch] = x3;
            if (ch >= D) {
                const float acc = s_ring[slot0][ch] * s_cw[0][ch]
                                + s_ring[slot1][ch] * s_cw[1][ch]
                                + s_ring[slot2][ch] * s_cw[2][ch]
                                + x3                * s_cw[3][ch];
                const float y = gdp_tf_silu(acc);
                if (ch < D + R * D) {
                    s_k[ch - D] = y;
                } else {
                    s_v[ch - (D + R * D)] = y;
                }
            }
        }
        if (tid < R) {
            s_b[tid] = tp[C_HEAD + tid];
        }
        if (tid == R) {
            s_dg = expf(tp[C_HEAD + R]);
        }
        __syncthreads();

        // Parallel warp L2Norm on k_0, k_1, k_2 (warps 0, 1, 2)
        if (w < R) {
            gdp_tf_warp_l2_norm_128(s_k + w * D, lane, l2_eps);
        }
        __syncthreads();

        // Sequential 3-update GDP recurrence in registers (exact folded-decay order)
        const float dg = s_dg;
#pragma unroll
        for (int a = 0; a < R; ++a) {
            const float g_val = (a == 0) ? dg : 1.0f;
            float kr[RPL];
#pragma unroll
            for (int r = 0; r < RPL; ++r) {
                kr[r] = s_k[a * D + r * 32 + lane];
            }
            float kv[NC];
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                kv[c] = 0.0f;
#pragma unroll
                for (int r = 0; r < RPL; ++r) {
                    kv[c] += s[c][r] * kr[r];
                }
            }
            gdp_tf_warp_sum<NC>(kv);
            const float b = s_b[a];
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                const float delta = (s_v[a * DV + col0 + c] - g_val * kv[c]) * b;
#pragma unroll
                for (int r = 0; r < RPL; ++r) {
                    s[c][r] = g_val * s[c][r] + kr[r] * delta;
                }
            }
        }

        ++win_pos;
        __syncthreads();
    }

    // Phase 2: Commit updated S_commit' and R_commit' ONCE before speculative verify tokens
    if (!commit_cur && (has_pending || src_cell_id < 0 || cell_id != src_cell_id)) {
        float * sp_out = state + (int64_t) cell_id * state_stride
                       + (int64_t) h * D * DV + (int64_t) col0 * D;
#pragma unroll
        for (int c = 0; c < NC; ++c) {
#pragma unroll
            for (int r = 0; r < RPL; ++r) {
                sp_out[c * D + r * 32 + lane] = s[c][r];
            }
        }
        float * rp_out = conv_state + (int64_t) cell_id * conv_stride;
        const int c0 = (win_pos - 3) & 3;
        const int c1 = (win_pos - 2) & 3;
        const int c2 = (win_pos - 1) & 3;
        for (int ch = tid; ch < C_HEAD; ch += NTHR) {
            const int gch = gdp_tf_global_ch(h, H, ch);
            float * rd = rp_out + (int64_t) gch * 3;
            rd[0] = s_ring[c0][ch];
            rd[1] = s_ring[c1][ch];
            rd[2] = s_ring[c2][ch];
        }
    }

    // Flush-only (T == 0) finishes here
    if (T == 0) {
        return;
    }

    // 5. Phase 3: Run current cur_len verify/decode tokens in SMEM + registers
    const float q_scale = 1.0f / sqrtf((float) D);
    float * tape_out_base = write_tape
        ? (tape + (int64_t) cell_id * tape_stride + (int64_t) tape_out_bank * max_tape * H * TAPE_HEAD)
        : nullptr;

    bool root_replay  = false;
    bool replayed_cur = false;
    for (int tt = 0; tt < cur_len; ) {
        if constexpr (AllowTree) {
            // 1-branch tree support: when parent[tt] == 0 for tt > 1 (e.g. sibling childB in [root, A, B] or
            // [root, A, A2, B]), reload S_commit'/R_commit' from cell_id and replay root token 0 through this
            // exact same loop body (0 extra VRAM, 0 extra SMEM, 0 duplicate recurrence, bit-identical FMA order).
            if (has_tree_parent && tt > 1 && !root_replay && !replayed_cur &&
                    (int) ((tree_ctrl >> (GGML_GDP_TF_TREE_PARENT_SH + (tt - 1) * 3)) & 7u) == 0) {
                const float * sp_base = state + (int64_t) cell_id * state_stride
                                      + (int64_t) h * D * DV + (int64_t) col0 * D;
#pragma unroll
                for (int c = 0; c < NC; ++c) {
#pragma unroll
                    for (int r = 0; r < RPL; ++r) {
                        s[c][r] = sp_base[c * D + r * 32 + lane];
                    }
                }
                const float * rp_base = conv_state + (int64_t) cell_id * conv_stride;
                for (int ch = tid; ch < C_HEAD; ch += NTHR) {
                    const int gch = gdp_tf_global_ch(h, H, ch);
                    const float * rs = rp_base + (int64_t) gch * 3;
                    s_ring[0][ch] = rs[0];
                    s_ring[1][ch] = rs[1];
                    s_ring[2][ch] = rs[2];
                }
                win_pos = 3;
                __syncthreads();
                root_replay  = true;
                replayed_cur = true;
            }
        }

        const int64_t n = (int64_t) seq * T + ((AllowTree && root_replay) ? 0 : tt);
        float * tp_out  = (!(AllowTree && root_replay) && write_tape)
            ? (tape_out_base + ((int64_t) tt * H + h) * TAPE_HEAD)
            : nullptr;

        const int slot3 = win_pos & 3;
        const int slot2 = (win_pos - 1) & 3;
        const int slot1 = (win_pos - 2) & 3;
        const int slot0 = (win_pos - 3) & 3;

        // Gather raw_q, raw_k, raw_v directly (0 concat), record tape, run conv1d + SiLU
        for (int ch = tid; ch < C_HEAD; ch += NTHR) {
            float x3;
            if (ch < D) {
                x3 = raw_q[n * (int64_t) H * D + (int64_t) h * D + ch];
            } else if (ch < D + R * D) {
                const int rem = ch - D;
                const int a   = rem >> 7;
                const int e   = rem & 127;
                x3 = raw_k[n * (int64_t) R * H * D + ((int64_t) a * H + h) * D + e];
            } else {
                const int rem = ch - (D + R * D);
                const int a   = rem >> 6;
                const int j   = rem & 63;
                x3 = raw_v[n * (int64_t) R * H * DV + ((int64_t) a * H + h) * DV + j];
            }
            s_ring[slot3][ch] = x3;
            if (tp_out != nullptr) {
                tp_out[ch] = x3;
            }
            const float acc = s_ring[slot0][ch] * s_cw[0][ch]
                            + s_ring[slot1][ch] * s_cw[1][ch]
                            + s_ring[slot2][ch] * s_cw[2][ch]
                            + x3                * s_cw[3][ch];
            const float y = gdp_tf_silu(acc);
            if (ch < D) {
                s_q[ch] = y;
            } else if (ch < D + R * D) {
                s_k[ch - D] = y;
            } else {
                s_v[ch - (D + R * D)] = y;
            }
        }

        // Compute beta = sigmoid(raw_beta) and decay = clamp(softplus(raw_alpha + dt_b) * ssm_a, decay_min, 0)
        if (tid < R) {
            const float bv = gdp_tf_sigmoid(raw_beta[(n * R + tid) * H + h]);
            s_b[tid] = bv;
            if (tp_out != nullptr) {
                tp_out[C_HEAD + tid] = bv;
            }
        }
        if (tid == R) {
            const float dt_b  = lparams[(int64_t) DV * H + h];
            const float ssm_a = lparams[(int64_t) DV * H + H + h];
            const float sp    = gdp_tf_softplus(raw_alpha[n * H + h] + dt_b);
            float g_val       = sp * ssm_a;
            if (decay_min < 0.0f) {
                g_val = fminf(fmaxf(g_val, decay_min), 0.0f);
            }
            s_dg = expf(g_val);
            if (tp_out != nullptr) {
                tp_out[C_HEAD + R] = g_val;
            }
        }
        __syncthreads();

        // Parallel warp L2Norm on q (warp 0) and k_0..2 (warps 1..3)
        if (w == 0) {
            gdp_tf_warp_l2_norm_128(s_q, lane, l2_eps);
        } else if (w <= R) {
            gdp_tf_warp_l2_norm_128(s_k + (w - 1) * D, lane, l2_eps);
        }
        __syncthreads();

        // Sequential 3-update GDP recurrence + q readout on final update (exact folded-decay order)
        const float dg = s_dg;
        float attn_c[NC];
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            attn_c[c] = 0.0f;
        }
#pragma unroll
        for (int a = 0; a < R; ++a) {
            const float g_val = (a == 0) ? dg : 1.0f;
            float kr[RPL];
#pragma unroll
            for (int r = 0; r < RPL; ++r) {
                kr[r] = s_k[a * D + r * 32 + lane];
            }
            float kv[NC];
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                kv[c] = 0.0f;
#pragma unroll
                for (int r = 0; r < RPL; ++r) {
                    kv[c] += s[c][r] * kr[r];
                }
            }
            gdp_tf_warp_sum<NC>(kv);
            const float b = s_b[a];
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                const float delta = (s_v[a * DV + col0 + c] - g_val * kv[c]) * b;
#pragma unroll
                for (int r = 0; r < RPL; ++r) {
                    s[c][r] = g_val * s[c][r] + kr[r] * delta;
                    if (a == R - 1) {
                        attn_c[c] += s[c][r] * s_q[r * 32 + lane];
                    }
                }
            }
        }
        gdp_tf_warp_sum<NC>(attn_c);

        // Apply output gate + per-head RMSNorm + write dst (skipped during root replay)
        if (!(AllowTree && root_replay)) {
            if (lane == 0) {
                const float * wg_h = raw_wg + n * (int64_t) H * DV + (int64_t) h * DV + col0;
#pragma unroll
                for (int c = 0; c < NC; ++c) {
                    s_out[col0 + c] = (attn_c[c] * q_scale) * gdp_tf_silu(wg_h[c]);
                }
            }
            __syncthreads();

            if (w == 0) {
                const float v0 = s_out[lane];
                const float v1 = s_out[lane + 32];
                const float sq = gdp_tf_warp_sum1(v0 * v0 + v1 * v1);
                const float inv_rms = rsqrtf(sq * (1.0f / (float) DV) + rms_eps);
                const float * sn = lparams + (int64_t) h * DV;
                float * out_h    = dst + n * (int64_t) H * DV + (int64_t) h * DV;
                out_h[lane]      = v0 * inv_rms * sn[lane];
                out_h[lane + 32] = v1 * inv_rms * sn[lane + 32];
            }
        }

        ++win_pos;
        __syncthreads();
        if constexpr (AllowTree) {
            if (root_replay) {
                root_replay = false;
            } else {
                ++tt;
                replayed_cur = false;
            }
        } else {
            ++tt;
        }
    }

    // 6. Optional direct commit (plain decode / non-speculative path)
    if (commit_cur) {
        float * sp_out = state + (int64_t) cell_id * state_stride
                       + (int64_t) h * D * DV + (int64_t) col0 * D;
#pragma unroll
        for (int c = 0; c < NC; ++c) {
#pragma unroll
            for (int r = 0; r < RPL; ++r) {
                sp_out[c * D + r * 32 + lane] = s[c][r];
            }
        }
        float * rp_out = conv_state + (int64_t) cell_id * conv_stride;
        const int c0 = (win_pos - 3) & 3;
        const int c1 = (win_pos - 2) & 3;
        const int c2 = (win_pos - 1) & 3;
        for (int ch = tid; ch < C_HEAD; ch += NTHR) {
            const int gch = gdp_tf_global_ch(h, H, ch);
            float * rd = rp_out + (int64_t) gch * 3;
            rd[0] = s_ring[c0][ch];
            rd[1] = s_ring[c1][ch];
            rd[2] = s_ring[c2][ch];
        }
    }

    // 7. Zero padded output rows for ragged sequences shorter than T
    if (lane == 0 && cur_len < T) {
        for (int tp = cur_len; tp < T; ++tp) {
            const int64_t n = (int64_t) seq * T + tp;
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                dst[n * (int64_t) H * DV + (int64_t) h * DV + col0 + c] = 0.0f;
            }
        }
    }
}

#ifdef GDP_TAPEFOLD_HOST_EMU
static void gdp_tapefold_cuda(
        float * state, float * conv_state, float * tape, const float * conv_w,
        const int32_t * ctrl, const float * lparams,
        const float * raw_q, const float * raw_k, const float * raw_v,
        const float * raw_beta, const float * raw_alpha, const float * raw_wg,
        float * dst, int H, int T, int max_tape, int mem_size,
        int64_t state_stride, int64_t conv_stride, int64_t tape_stride,
        float l2_eps, float rms_eps, float decay_min) {
    gdp_tapefold_cuda_impl<true>(
        state, conv_state, tape, conv_w, ctrl, lparams,
        raw_q, raw_k, raw_v, raw_beta, raw_alpha, raw_wg, dst,
        H, T, max_tape, mem_size, state_stride, conv_stride, tape_stride,
        l2_eps, rms_eps, decay_min);
}
#else

static bool gdp_tf_tree_enabled() {
    static const bool on = [] {
        const char * e = std::getenv("LLAMA_NANO_HYBRID_TREE");
        return e != nullptr && std::atoi(e) != 0;
    }();
    return on;
}

static std::atomic<uint64_t> g_gdp_tf_eager[GGML_CUDA_MAX_DEVICES];
static std::atomic<uint64_t> g_gdp_tf_captures[GGML_CUDA_MAX_DEVICES];
static std::atomic<uint64_t> g_gdp_tf_cap_unknown[GGML_CUDA_MAX_DEVICES];

uint64_t ggml_cuda_gdp_tapefold_dispatch_count(int device) {
    if (device < 0 || device >= GGML_CUDA_MAX_DEVICES) {
        return 0;
    }
    return g_gdp_tf_eager[device].load(std::memory_order_relaxed) +
           g_gdp_tf_captures[device].load(std::memory_order_relaxed) +
           g_gdp_tf_cap_unknown[device].load(std::memory_order_relaxed);
}

bool ggml_cuda_gdp_tapefold_supported(const ggml_tensor * op) {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    GGML_UNUSED(op);
    return false; // 32-lane warps assumed
#else
    if (!ggml_gdp_net_valid(op) || ggml_get_op_params_i32(op, 1) != GGML_GDP_MODE_TAPEFOLD) {
        return false;
    }
    const int32_t D  = ggml_get_op_params_i32(op, 3);
    const int32_t Dv = ggml_get_op_params_i32(op, 4);
    const int32_t R  = ggml_get_op_params_i32(op, 5);
    return D == GDP_TF_D && Dv == GDP_TF_DV && R == GDP_TF_R &&
           op->src[3]->ne[0] == GDP_TF_KCONV;
#endif
}

void ggml_cuda_gdp_tapefold(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    GGML_ASSERT(ggml_cuda_gdp_tapefold_supported(dst));

    const int max_tape   = ggml_get_op_params_i32(dst, 0);
    const int H          = ggml_get_op_params_i32(dst, 2);
    const int T          = ggml_get_op_params_i32(dst, 6);
    const float l2_eps   = ggml_get_op_params_f32(dst, 7);
    const float rms_eps  = ggml_get_op_params_f32(dst, 8);
    const float dec_min  = ggml_get_op_params_f32(dst, 9);

    const ggml_tensor * t_state = dst->src[0];
    const ggml_tensor * t_conv  = dst->src[1];
    const ggml_tensor * t_tape  = dst->src[2];
    const ggml_tensor * t_cw    = dst->src[3];
    const ggml_tensor * t_ctrl  = dst->src[4];

    const int S        = (int) t_ctrl->ne[1];
    const int mem_size = (int) t_state->ne[1];

    constexpr size_t es = sizeof(float);
    const int64_t state_stride = (int64_t) (t_state->nb[1] / es);
    const int64_t conv_stride  = (int64_t) (t_conv->nb[1]  / es);
    const int64_t tape_stride  = (int64_t) (t_tape->nb[1]  / es);

    const dim3 grid((unsigned) H, (unsigned) S, 1);
    const dim3 block(32, GDP_TF_NW);

    if (gdp_tf_tree_enabled()) {
        gdp_tapefold_cuda_impl<true><<<grid, block, 0, ctx.stream()>>>(
            (float *) t_state->data,
            (float *) t_conv->data,
            (float *) t_tape->data,
            (const float *) t_cw->data,
            (const int32_t *) t_ctrl->data,
            dst->src[5]  ? (const float *) dst->src[5]->data  : nullptr,
            dst->src[6]  ? (const float *) dst->src[6]->data  : nullptr,
            dst->src[7]  ? (const float *) dst->src[7]->data  : nullptr,
            dst->src[8]  ? (const float *) dst->src[8]->data  : nullptr,
            dst->src[9]  ? (const float *) dst->src[9]->data  : nullptr,
            dst->src[10] ? (const float *) dst->src[10]->data : nullptr,
            dst->src[11] ? (const float *) dst->src[11]->data : nullptr,
            (float *) dst->data,
            H, T, max_tape, mem_size,
            state_stride, conv_stride, tape_stride,
            l2_eps, rms_eps, dec_min);
    } else {
        gdp_tapefold_cuda_impl<false><<<grid, block, 0, ctx.stream()>>>(
            (float *) t_state->data,
            (float *) t_conv->data,
            (float *) t_tape->data,
            (const float *) t_cw->data,
            (const int32_t *) t_ctrl->data,
            dst->src[5]  ? (const float *) dst->src[5]->data  : nullptr,
            dst->src[6]  ? (const float *) dst->src[6]->data  : nullptr,
            dst->src[7]  ? (const float *) dst->src[7]->data  : nullptr,
            dst->src[8]  ? (const float *) dst->src[8]->data  : nullptr,
            dst->src[9]  ? (const float *) dst->src[9]->data  : nullptr,
            dst->src[10] ? (const float *) dst->src[10]->data : nullptr,
            dst->src[11] ? (const float *) dst->src[11]->data : nullptr,
            (float *) dst->data,
            H, T, max_tape, mem_size,
            state_stride, conv_stride, tape_stride,
            l2_eps, rms_eps, dec_min);
    }
    CUDA_CHECK(cudaGetLastError());

    const int dev = ctx.device;
    if (dev >= 0 && dev < GGML_CUDA_MAX_DEVICES) {
        cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
        const cudaError_t cap_err = cudaStreamIsCapturing(ctx.stream(), &cap);
        static std::atomic<uint32_t> printed[GGML_CUDA_MAX_DEVICES]; // bit 0: eager, 1: capture, 2: unknown
        if (cap_err != cudaSuccess) {
            cudaGetLastError();
            g_gdp_tf_cap_unknown[dev].fetch_add(1, std::memory_order_relaxed);
            if ((printed[dev].fetch_or(4u, std::memory_order_relaxed) & 4u) == 0) {
                fprintf(stderr, "[GDP-TAPEFOLD] CUDA launch accepted on device %d (capture status unknown: %s): T=%d H=%d\n",
                        dev, cudaGetErrorString(cap_err), T, H);
            }
        } else if (cap != cudaStreamCaptureStatusNone) {
            g_gdp_tf_captures[dev].fetch_add(1, std::memory_order_relaxed);
            if ((printed[dev].fetch_or(2u, std::memory_order_relaxed) & 2u) == 0) {
                fprintf(stderr, "[GDP-TAPEFOLD] CUDA kernel captured into CUDA graph on device %d: T=%d H=%d\n",
                        dev, T, H);
            }
        } else {
            g_gdp_tf_eager[dev].fetch_add(1, std::memory_order_relaxed);
            if ((printed[dev].fetch_or(1u, std::memory_order_relaxed) & 1u) == 0) {
                fprintf(stderr, "[GDP-TAPEFOLD] CUDA kernel engaged on device %d: T=%d H=%d (deferred tape-fold + SMEM fused)\n",
                        dev, T, H);
            }
        }
    }
}

#endif // GDP_TAPEFOLD_HOST_EMU
