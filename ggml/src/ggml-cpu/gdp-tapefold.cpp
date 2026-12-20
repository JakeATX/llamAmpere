#include "gdp-tapefold.h"

#include "ggml-cpu-impl.h"
#include "ggml-impl.h"
#include "ops.h"

#include <algorithm>
#include <cmath>
#include <cstring>

static inline float tf_cpu_silu(float x) {
    return x / (1.0f + expf(-x));
}

static inline float tf_cpu_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

static inline float tf_cpu_softplus(float x) {
    return (x > 20.0f) ? x : logf(1.0f + expf(x));
}

static inline int64_t tf_cpu_global_ch(int64_t h, int64_t H, int64_t D, int64_t Dv, int64_t R, int64_t ch) {
    if (ch < D) {
        return h * D + ch;
    }
    if (ch < D + R * D) {
        const int64_t rem = ch - D;
        const int64_t a   = rem / D;
        const int64_t e   = rem % D;
        return H * D + (a * H + h) * D + e;
    }
    const int64_t rem = ch - (D + R * D);
    const int64_t a   = rem / Dv;
    const int64_t j   = rem % Dv;
    return (1 + R) * H * D + (a * H + h) * Dv + j;
}

static inline void tf_cpu_l2_norm(float * v, int64_t n, float l2_eps) {
    float sq = 0.0f;
    for (int64_t i = 0; i < n; ++i) {
        sq += v[i] * v[i];
    }
    const float inv_n     = 1.0f / (float) n;
    const float inv_sqrtN = 1.0f / sqrtf((float) n);
    const float scale     = (1.0f / sqrtf(sq * inv_n + l2_eps * inv_n)) * inv_sqrtN;
    for (int64_t i = 0; i < n; ++i) {
        v[i] *= scale;
    }
}

// Per-thread scratch floats:
//   state [Dv * D] + ring [K_conv * C_head] + q [D] + k [R * D] + v [R * Dv] + out [Dv] + slack
static int64_t gdp_tapefold_work_floats(const ggml_tensor * dst) {
    const int64_t D      = ggml_get_op_params_i32(dst, 3);
    const int64_t Dv     = ggml_get_op_params_i32(dst, 4);
    const int64_t R      = ggml_get_op_params_i32(dst, 5);
    const int64_t K_conv = dst->src[3]->ne[0];
    const int64_t C_head = D + R * (D + Dv);
    return D * Dv + K_conv * C_head + D + R * D + R * Dv + Dv + 4 * CACHE_LINE_SIZE_F32;
}

bool ggml_cpu_gdp_tapefold_supports(const struct ggml_tensor * dst) {
    return ggml_gdp_net_valid(dst) && ggml_get_op_params_i32(dst, 1) == GGML_GDP_MODE_TAPEFOLD;
}

size_t ggml_cpu_gdp_tapefold_work_size(const struct ggml_tensor * dst, int n_threads) {
    GGML_ASSERT(ggml_cpu_gdp_tapefold_supports(dst));
    return (size_t) gdp_tapefold_work_floats(dst) * sizeof(float) * (size_t) n_threads;
}

void ggml_cpu_gdp_tapefold_compute(const struct ggml_compute_params * params, struct ggml_tensor * dst) {
    GGML_ASSERT(ggml_cpu_gdp_tapefold_supports(dst));

    const int64_t max_tape = ggml_get_op_params_i32(dst, 0);
    const int64_t H        = ggml_get_op_params_i32(dst, 2);
    const int64_t D        = ggml_get_op_params_i32(dst, 3);
    const int64_t Dv       = ggml_get_op_params_i32(dst, 4);
    const int64_t R        = ggml_get_op_params_i32(dst, 5);
    const int64_t T        = ggml_get_op_params_i32(dst, 6);
    const float   l2_eps   = ggml_get_op_params_f32(dst, 7);
    const float   rms_eps  = ggml_get_op_params_f32(dst, 8);
    const float   dec_min  = ggml_get_op_params_f32(dst, 9);

    const ggml_tensor * t_state = dst->src[0];
    const ggml_tensor * t_conv  = dst->src[1];
    const ggml_tensor * t_tape  = dst->src[2];
    const ggml_tensor * t_cw    = dst->src[3];
    const ggml_tensor * t_ctrl  = dst->src[4];

    const int64_t K_conv    = t_cw->ne[0];
    const int64_t K_hist    = K_conv - 1;
    const int64_t C_head    = D + R * (D + Dv);
    const int64_t tape_head = C_head + R + 1;
    const int64_t S         = t_ctrl->ne[1];
    const int64_t mem_size  = t_state->ne[1];

    const int64_t state_stride = (int64_t) (t_state->nb[1] / sizeof(float));
    const int64_t conv_stride  = (int64_t) (t_conv->nb[1]  / sizeof(float));
    const int64_t tape_stride  = (int64_t) (t_tape->nb[1]  / sizeof(float));

    float *         g_state = (float *) t_state->data;
    float *         g_conv  = (float *) t_conv->data;
    float *         g_tape  = (float *) t_tape->data;
    const float *   conv_w  = (const float *) t_cw->data;
    const int32_t * ctrl    = (const int32_t *) t_ctrl->data;
    const float *   lparams = dst->src[5]  ? (const float *) dst->src[5]->data  : nullptr;
    const float *   raw_q   = dst->src[6]  ? (const float *) dst->src[6]->data  : nullptr;
    const float *   raw_k   = dst->src[7]  ? (const float *) dst->src[7]->data  : nullptr;
    const float *   raw_v   = dst->src[8]  ? (const float *) dst->src[8]->data  : nullptr;
    const float *   raw_b   = dst->src[9]  ? (const float *) dst->src[9]->data  : nullptr;
    const float *   raw_a   = dst->src[10] ? (const float *) dst->src[10]->data : nullptr;
    const float *   raw_wg  = dst->src[11] ? (const float *) dst->src[11]->data : nullptr;
    float *         out_dst = (float *) dst->data;

    const int64_t work_stride = gdp_tapefold_work_floats(dst);
    float * base = (float *) params->wdata + (int64_t) params->ith * work_stride + CACHE_LINE_SIZE_F32;
    float * s_buf    = base;
    float * ring_buf = s_buf    + D * Dv;
    float * q_buf    = ring_buf + K_conv * C_head;
    float * k_buf    = q_buf    + D;
    float * v_buf    = k_buf    + R * D;
    float * o_buf    = v_buf    + R * Dv;

    const float q_scale = 1.0f / sqrtf((float) D);

    const int64_t nr  = H * S;
    const int64_t dr  = (nr + params->nth - 1) / params->nth;
    const int64_t ir0 = dr * params->ith;
    const int64_t ir1 = std::min(ir0 + dr, nr);

    for (int64_t ir = ir0; ir < ir1; ++ir) {
        const int64_t h   = ir % H;
        const int64_t seq = ir / H;

        const int32_t * c_row      = ctrl + seq * GGML_GDP_TF_CTRL_STRIDE;
        const int64_t cell_id      = c_row[0];
        const int64_t pending_raw  = c_row[1];
        const int64_t cur_len      = c_row[2];
        const int64_t tape_in_b    = c_row[3];
        const int64_t tape_out_b   = c_row[4];
        const int32_t flags        = c_row[5];
        const int64_t src_cell_id  = c_row[6];
        const uint32_t tree_ctrl   = (uint32_t) c_row[7];

        if (cell_id < 0 || cell_id >= mem_size ||
            src_cell_id < -1 || src_cell_id >= mem_size ||
            pending_raw < 0 || pending_raw > max_tape ||
            cur_len < 0 || cur_len > T || cur_len > max_tape ||
            (tape_in_b & ~1) != 0 || (tape_out_b & ~1) != 0) {
            continue;
        }

        const uint32_t valid_tape_mask = (max_tape >= 32) ? 0xFFFFFFFFu : ((1u << max_tape) - 1u);
        const uint32_t raw_pending_mask = (src_cell_id < 0) ? 0u : (tree_ctrl & GGML_GDP_TF_TREE_MASK_BITS);
        if ((raw_pending_mask & ~valid_tape_mask) != 0u) {
            continue;
        }
        const bool has_tree_parent = (tree_ctrl & GGML_GDP_TF_TREE_PARENT_BIT) != 0u;
        if (has_tree_parent) {
            bool ok = (cur_len <= 8);
            for (int64_t tt = 1; ok && tt < cur_len; ++tt) {
                const int p_tt = (int) ((tree_ctrl >> (GGML_GDP_TF_TREE_PARENT_SH + (tt - 1) * 3)) & 7u);
                if (p_tt != tt - 1 && p_tt != 0) {
                    ok = false;
                }
            }
            if (!ok) {
                continue;
            }
        }

        const int64_t  eff_pending  = (src_cell_id < 0) ? 0 : pending_raw;
        const uint32_t pending_mask = (raw_pending_mask != 0u)
            ? raw_pending_mask
            : (eff_pending > 0 ? ((1u << eff_pending) - 1u) : 0u);
        const bool     commit_cur   = (flags & GGML_GDP_TF_FLAG_COMMIT_CUR) != 0;
        const bool     write_tape   = (flags & GGML_GDP_TF_FLAG_WRITE_TAPE) != 0 && !commit_cur;
        if (commit_cur && has_tree_parent) {
            continue; // commit_cur would commit the last tree column's state; tree mode requires deferred tape
        }

        if (pending_mask == 0u && cur_len == 0 && src_cell_id == cell_id) {
            for (int64_t tp = 0; tp < T; ++tp) {
                memset(out_dst + ((seq * T + tp) * H + h) * Dv, 0, (size_t) Dv * sizeof(float));
            }
            continue;
        }

        // Load S_commit
        if (src_cell_id < 0) {
            memset(s_buf, 0, (size_t) (D * Dv) * sizeof(float));
        } else {
            memcpy(s_buf, g_state + src_cell_id * state_stride + h * D * Dv, (size_t) (D * Dv) * sizeof(float));
        }

        // Load R_commit into ring slots [0..K_hist-1]
        if (src_cell_id < 0) {
            memset(ring_buf, 0, (size_t) (K_hist * C_head) * sizeof(float));
        } else {
            const float * rp_in = g_conv + src_cell_id * conv_stride;
            for (int64_t ch = 0; ch < C_head; ++ch) {
                const int64_t gch = tf_cpu_global_ch(h, H, D, Dv, R, ch);
                const float * rs  = rp_in + gch * K_hist;
                for (int64_t tap = 0; tap < K_hist; ++tap) {
                    ring_buf[tap * C_head + ch] = rs[tap];
                }
            }
        }
        int64_t win_pos = K_hist;

        auto commit_state = [&]() {
            memcpy(g_state + cell_id * state_stride + h * D * Dv, s_buf, (size_t) (D * Dv) * sizeof(float));
            float * rp_out = g_conv + cell_id * conv_stride;
            for (int64_t ch = 0; ch < C_head; ++ch) {
                const int64_t gch = tf_cpu_global_ch(h, H, D, Dv, R, ch);
                float * rd = rp_out + gch * K_hist;
                for (int64_t tap = 0; tap < K_hist; ++tap) {
                    const int64_t slot = (win_pos - K_hist + tap) % K_conv;
                    rd[tap] = ring_buf[slot * C_head + ch];
                }
            }
        };

        auto run_recurrence = [&](const float * b_vec, float dg, bool want_out) {
            for (int64_t a = 0; a < R; ++a) {
                const float g_val = (a == 0) ? dg : 1.0f;
                const float * k_a = k_buf + a * D;
                const float * v_a = v_buf + a * Dv;
                const float   ba  = b_vec[a];
                for (int64_t j = 0; j < Dv; ++j) {
                    float * col = s_buf + j * D;
                    float kv = 0.0f;
                    for (int64_t i = 0; i < D; ++i) {
                        kv += col[i] * k_a[i];
                    }
                    const float delta = (v_a[j] - g_val * kv) * ba;
                    float ao = 0.0f;
                    for (int64_t i = 0; i < D; ++i) {
                        col[i] = g_val * col[i] + k_a[i] * delta;
                        if (want_out && a == R - 1) {
                            ao += col[i] * q_buf[i];
                        }
                    }
                    if (want_out && a == R - 1) {
                        o_buf[j] = ao;
                    }
                }
            }
        };

        // Phase 1: Fold accepted pending tokens (contiguous or sparse pending_mask) from tape_in_bank
        const float * tape_in_base = (pending_mask != 0u)
            ? (g_tape + src_cell_id * tape_stride + tape_in_b * max_tape * H * tape_head)
            : nullptr;

        for (int64_t p = 0; p < max_tape; ++p) {
            if ((pending_mask & (1u << p)) == 0u) {
                continue;
            }
            const float * tp = tape_in_base + (p * H + h) * tape_head;
            const int64_t slot_new = win_pos % K_conv;

            for (int64_t ch = 0; ch < C_head; ++ch) {
                const float x_new = tp[ch];
                ring_buf[slot_new * C_head + ch] = x_new;
                if (ch >= D) {
                    const int64_t gch = tf_cpu_global_ch(h, H, D, Dv, R, ch);
                    const float * cw  = conv_w + gch * K_conv;
                    float acc = 0.0f;
                    for (int64_t tap = 0; tap < K_conv; ++tap) {
                        const int64_t sl = (win_pos - K_hist + tap) % K_conv;
                        acc += ring_buf[sl * C_head + ch] * cw[tap];
                    }
                    const float y = tf_cpu_silu(acc);
                    if (ch < D + R * D) {
                        k_buf[ch - D] = y;
                    } else {
                        v_buf[ch - (D + R * D)] = y;
                    }
                }
            }
            for (int64_t a = 0; a < R; ++a) {
                tf_cpu_l2_norm(k_buf + a * D, D, l2_eps);
            }
            const float dg = expf(tp[C_head + R]);
            run_recurrence(tp + C_head, dg, /*want_out=*/false);
            ++win_pos;
        }

        // Phase 2: Commit updated S_commit' and R_commit'
        if (!commit_cur && (pending_mask != 0u || src_cell_id < 0 || cell_id != src_cell_id)) {
            commit_state();
        }
        if (T == 0) {
            continue;
        }

        // Phase 3: Verify / decode cur_len tokens
        float * tape_out_base = write_tape
            ? (g_tape + cell_id * tape_stride + tape_out_b * max_tape * H * tape_head)
            : nullptr;

        for (int64_t tt = 0; tt < cur_len; ++tt) {
            if (has_tree_parent && tt > 1 &&
                    (int) ((tree_ctrl >> (GGML_GDP_TF_TREE_PARENT_SH + (tt - 1) * 3)) & 7u) == 0) {
                memcpy(s_buf, g_state + cell_id * state_stride + h * D * Dv, (size_t) (D * Dv) * sizeof(float));
                const float * rp_base = g_conv + cell_id * conv_stride;
                for (int64_t ch = 0; ch < C_head; ++ch) {
                    const int64_t gch = tf_cpu_global_ch(h, H, D, Dv, R, ch);
                    const float * rs  = rp_base + gch * K_hist;
                    for (int64_t tap = 0; tap < K_hist; ++tap) {
                        ring_buf[tap * C_head + ch] = rs[tap];
                    }
                }
                win_pos = K_hist;

                const int64_t n0 = seq * T;
                const int64_t slot0 = win_pos % K_conv;
                for (int64_t ch = 0; ch < C_head; ++ch) {
                    float x_new;
                    if (ch < D) {
                        x_new = raw_q[n0 * H * D + h * D + ch];
                    } else if (ch < D + R * D) {
                        const int64_t rem = ch - D;
                        const int64_t a   = rem / D;
                        const int64_t e   = rem % D;
                        x_new = raw_k[n0 * R * H * D + (a * H + h) * D + e];
                    } else {
                        const int64_t rem = ch - (D + R * D);
                        const int64_t a   = rem / Dv;
                        const int64_t j   = rem % Dv;
                        x_new = raw_v[n0 * R * H * Dv + (a * H + h) * Dv + j];
                    }
                    ring_buf[slot0 * C_head + ch] = x_new;
                    if (ch >= D) {
                        const int64_t gch = tf_cpu_global_ch(h, H, D, Dv, R, ch);
                        const float * cw  = conv_w + gch * K_conv;
                        float acc = 0.0f;
                        for (int64_t tap = 0; tap < K_conv; ++tap) {
                            const int64_t sl = (win_pos - K_hist + tap) % K_conv;
                            acc += ring_buf[sl * C_head + ch] * cw[tap];
                        }
                        const float y = tf_cpu_silu(acc);
                        if (ch < D + R * D) {
                            k_buf[ch - D] = y;
                        } else {
                            v_buf[ch - (D + R * D)] = y;
                        }
                    }
                }
                float b0[16];
                for (int64_t a = 0; a < R; ++a) {
                    b0[a] = tf_cpu_sigmoid(raw_b[(n0 * R + a) * H + h]);
                }
                const float dt_b  = lparams[Dv * H + h];
                const float ssm_a = lparams[Dv * H + H + h];
                float g0 = tf_cpu_softplus(raw_a[n0 * H + h] + dt_b) * ssm_a;
                if (dec_min < 0.0f) {
                    g0 = std::min(std::max(g0, dec_min), 0.0f);
                }
                for (int64_t a = 0; a < R; ++a) {
                    tf_cpu_l2_norm(k_buf + a * D, D, l2_eps);
                }
                run_recurrence(b0, expf(g0), /*want_out=*/false);
                ++win_pos;
            }

            const int64_t n = seq * T + tt;
            float * tp_out  = write_tape ? (tape_out_base + (tt * H + h) * tape_head) : nullptr;
            const int64_t slot_new = win_pos % K_conv;

            for (int64_t ch = 0; ch < C_head; ++ch) {
                float x_new;
                if (ch < D) {
                    x_new = raw_q[n * H * D + h * D + ch];
                } else if (ch < D + R * D) {
                    const int64_t rem = ch - D;
                    const int64_t a   = rem / D;
                    const int64_t e   = rem % D;
                    x_new = raw_k[n * R * H * D + (a * H + h) * D + e];
                } else {
                    const int64_t rem = ch - (D + R * D);
                    const int64_t a   = rem / Dv;
                    const int64_t j   = rem % Dv;
                    x_new = raw_v[n * R * H * Dv + (a * H + h) * Dv + j];
                }
                ring_buf[slot_new * C_head + ch] = x_new;
                if (tp_out != nullptr) {
                    tp_out[ch] = x_new;
                }
                const int64_t gch = tf_cpu_global_ch(h, H, D, Dv, R, ch);
                const float * cw  = conv_w + gch * K_conv;
                float acc = 0.0f;
                for (int64_t tap = 0; tap < K_conv; ++tap) {
                    const int64_t sl = (win_pos - K_hist + tap) % K_conv;
                    acc += ring_buf[sl * C_head + ch] * cw[tap];
                }
                const float y = tf_cpu_silu(acc);
                if (ch < D) {
                    q_buf[ch] = y;
                } else if (ch < D + R * D) {
                    k_buf[ch - D] = y;
                } else {
                    v_buf[ch - (D + R * D)] = y;
                }
            }

            float b_vec[16];
            for (int64_t a = 0; a < R; ++a) {
                b_vec[a] = tf_cpu_sigmoid(raw_b[(n * R + a) * H + h]);
                if (tp_out != nullptr) {
                    tp_out[C_head + a] = b_vec[a];
                }
            }
            const float dt_b  = lparams[Dv * H + h];
            const float ssm_a = lparams[Dv * H + H + h];
            float g_val = tf_cpu_softplus(raw_a[n * H + h] + dt_b) * ssm_a;
            if (dec_min < 0.0f) {
                g_val = std::min(std::max(g_val, dec_min), 0.0f);
            }
            if (tp_out != nullptr) {
                tp_out[C_head + R] = g_val;
            }
            const float dg = expf(g_val);

            tf_cpu_l2_norm(q_buf, D, l2_eps);
            for (int64_t a = 0; a < R; ++a) {
                tf_cpu_l2_norm(k_buf + a * D, D, l2_eps);
            }

            run_recurrence(b_vec, dg, /*want_out=*/true);

            // Output gate + per-head RMSNorm + ssm_norm scale
            const float * wg_h = raw_wg + n * H * Dv + h * Dv;
            const float * sn   = lparams + h * Dv;
            float sq = 0.0f;
            for (int64_t j = 0; j < Dv; ++j) {
                o_buf[j] = (o_buf[j] * q_scale) * tf_cpu_silu(wg_h[j]);
                sq += o_buf[j] * o_buf[j];
            }
            const float inv_rms = 1.0f / sqrtf(sq / (float) Dv + rms_eps);
            float * dst_h = out_dst + n * H * Dv + h * Dv;
            for (int64_t j = 0; j < Dv; ++j) {
                dst_h[j] = o_buf[j] * inv_rms * sn[j];
            }
            ++win_pos;
        }

        if (commit_cur) {
            commit_state();
        }
        for (int64_t tp = cur_len; tp < T; ++tp) {
            memset(out_dst + ((seq * T + tp) * H + h) * Dv, 0, (size_t) Dv * sizeof(float));
        }
    }
}
