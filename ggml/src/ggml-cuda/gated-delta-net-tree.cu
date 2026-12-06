#include "gated-delta-net-tree.cuh"
#include "ggml-tree1seq.h"

#include <atomic>
#include <cinttypes>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <mutex>

namespace {

struct ggml_cuda_tree1seq_err_slot {
    std::mutex         mu;
    std::atomic<bool>  armed{false};
    volatile int32_t * host = nullptr;
    int32_t *          dev  = nullptr;
    bool               init = false;
};

ggml_cuda_tree1seq_err_slot & ggml_cuda_tree1seq_err_for(int device) {
    static ggml_cuda_tree1seq_err_slot slots[GGML_CUDA_MAX_DEVICES];
    return slots[device];
}

int32_t * ggml_cuda_tree1seq_err_dev(int device, bool capturing) {
    if (device < 0 || device >= GGML_CUDA_MAX_DEVICES) {
        return nullptr;
    }
    auto & s = ggml_cuda_tree1seq_err_for(device);
    std::lock_guard<std::mutex> lock(s.mu);
    if (!s.init && !capturing) {
        s.init = true;
        int32_t * h = nullptr;
        int32_t * d = nullptr;
        if (cudaHostAlloc((void **) &h, sizeof(int32_t), cudaHostAllocMapped | cudaHostAllocPortable) == cudaSuccess &&
                cudaHostGetDevicePointer((void **) &d, h, 0) == cudaSuccess) {
            *h = 0;
            s.host = h;
            s.dev  = d;
            s.armed.store(true, std::memory_order_release);
        } else {
            (void) cudaGetLastError();
            if (h != nullptr) {
                (void) cudaFreeHost(h);
            }
        }
    }
    return s.dev;
}

} // namespace

bool ggml_cuda_tree1seq_check_error(int device) {
    if (device < 0 || device >= GGML_CUDA_MAX_DEVICES) {
        return false;
    }
    auto & s = ggml_cuda_tree1seq_err_for(device);
    if (!s.armed.load(std::memory_order_acquire)) {
        return false;
    }
    std::lock_guard<std::mutex> lock(s.mu);
    if (s.host == nullptr) {
        return false;
    }
    const int32_t v = *s.host;
    if (v != 0) {
        *s.host = 0;
        return true;
    }
    return false;
}

// TREE1SEQ N1: per-column parent-indexed GDN recurrence kernel.
//
// Each block owns 4 value columns (4 warps) of one (head, seq); each warp holds
// one full S_v-element state column in registers (s_shard[S_v / warp_size]).
// Active parent states that still have unvisited children are cached in a
// bank-conflict-free shared-memory slot table smem_stack[MAX_LIVE][4][S_v]
// (~20 KiB at S_v = 128, MAX_LIVE = 10, fitting default 48 KiB static smem).
// Chain edges (parent[c] == prev_col) keep the state in registers with zero
// smem traffic; leaf columns never write to smem.
template <int S_v, bool KDA, bool emit_ingredients_t>
static __global__ void __launch_bounds__((ggml_cuda_get_physical_warp_size() < S_v ? ggml_cuda_get_physical_warp_size() : S_v) * 4, 2)
gated_delta_net_tree_cuda(
        const float *   q,
        const float *   k,
        const float *   v,
        const float *   g,
        const float *   beta,
        const float *   curr_state,
        const int32_t * tree_parent,
        float *         dst,
        float *         state_f,
        int64_t         H,
        int64_t         n_tokens,
        int64_t         n_seqs,
        int             n_cols,
        int64_t         sq1,
        int64_t         sq2,
        int64_t         sq3,
        int64_t         sv1,
        int64_t         sv2,
        int64_t         sv3,
        int64_t         sg1,
        int64_t         sg2,
        int64_t         sg3,
        int64_t         sb1,
        int64_t         sb2,
        int64_t         sb3,
        const uint3     neqk1_magic,
        const uint3     rq3_magic,
        float           scale,
        int64_t         state_slot_stride,
        int             K,
        int             ingr_w,
        int64_t         ingr_region,
        const float *   prefix,
        const float *   prefix_w,
        int64_t         prefix_w_s1,
        int64_t         prefix_s1,
        int             prefix_n,
        int             prefix_ingr_w,
        int             prefix_off_b,
        int32_t *       err_flag) {
    const uint32_t h_idx    = blockIdx.x;
    const uint32_t sequence = blockIdx.y;
    const int      lane     = threadIdx.x;
    const int      warp_id  = threadIdx.y;
    const int      col      = blockIdx.z * blockDim.y + warp_id;

    const uint32_t iq1 = fastmodulo(h_idx, neqk1_magic);
    const uint32_t iq3 = fastdiv(sequence, rq3_magic);

    constexpr int warp_size = ggml_cuda_get_physical_warp_size() < S_v ? ggml_cuda_get_physical_warp_size() : S_v;
    static_assert(S_v % warp_size == 0, "S_v must be a multiple of warp_size");
    constexpr int rows_per_lane = S_v / warp_size;

    // Shared memory only (no dynamic local arrays -> 0 bytes local memory / 0 spills).
    __shared__ float  smem_stack[GGML_TREE1SEQ_MAX_LIVE][4][S_v];
    __shared__ int8_t smem_save_slot[GGML_TREE1SEQ_MAX_COLS];
    __shared__ int8_t smem_load_slot[GGML_TREE1SEQ_MAX_COLS];
    __shared__ int8_t smem_rem[GGML_TREE1SEQ_MAX_COLS];
    __shared__ int8_t smem_slot_col[GGML_TREE1SEQ_MAX_LIVE];
    __shared__ int    smem_plan_err;

    ggml_cuda_pdl_sync();

    if (lane == 0 && warp_id == 0) {
        int plan_err = (n_cols < 1 || n_cols > GGML_TREE1SEQ_MAX_COLS || tree_parent[0] != -1) ? 1 : 0;
        if (plan_err == 0) {
            for (int c = 0; c < n_cols; ++c) {
                smem_rem[c] = 0;
            }
            for (int s = 0; s < GGML_TREE1SEQ_MAX_LIVE; ++s) {
                smem_slot_col[s] = -1;
            }
            for (int c = 1; c < n_cols; ++c) {
                const int p = tree_parent[c];
                if (p < 0 || p >= c) {
                    plan_err = 1;
                    break;
                }
                smem_rem[p]++;
            }
        }
        if (plan_err == 0) {
            int prev_col = -1;
            for (int c = 0; c < n_cols; ++c) {
                const int p = tree_parent[c];
                int8_t sv = -1;
                int8_t ld = -1;
                if (p == prev_col) {
                    if (prev_col >= 0) {
                        smem_rem[prev_col]--;
                        if (smem_rem[prev_col] > 0) {
                            for (int s = 0; s < GGML_TREE1SEQ_MAX_LIVE; ++s) {
                                if (smem_slot_col[s] < 0) {
                                    smem_slot_col[s] = (int8_t) prev_col;
                                    sv = (int8_t) s;
                                    break;
                                }
                            }
                            if (sv < 0) {
                                plan_err = 1;
                                break;
                            }
                        }
                    }
                } else {
                    if (prev_col >= 0 && smem_rem[prev_col] > 0) {
                        for (int s = 0; s < GGML_TREE1SEQ_MAX_LIVE; ++s) {
                            if (smem_slot_col[s] < 0) {
                                smem_slot_col[s] = (int8_t) prev_col;
                                sv = (int8_t) s;
                                break;
                            }
                        }
                        if (sv < 0) {
                            plan_err = 1;
                            break;
                        }
                    }
                    for (int s = 0; s < GGML_TREE1SEQ_MAX_LIVE; ++s) {
                        if ((int) smem_slot_col[s] == p) {
                            ld = (int8_t) s;
                            smem_rem[p]--;
                            if (smem_rem[p] == 0) {
                                smem_slot_col[s] = -1;
                            }
                            break;
                        }
                    }
                    if (ld < 0) {
                        plan_err = 1;
                        break;
                    }
                }
                smem_save_slot[c] = sv;
                smem_load_slot[c] = ld;
                prev_col = c;
            }
        }
        smem_plan_err = plan_err;
        if (plan_err != 0 && blockIdx.x == 0 && blockIdx.y == 0 && blockIdx.z == 0 && err_flag != nullptr) {
            *err_flag = 1;
            __threadfence_system();
        }
    }
    __syncthreads();

    if (smem_plan_err != 0) {
        const float qnan = NAN;
        if (lane == 0) {
            float * ad = dst + (sequence * n_tokens * H + h_idx) * S_v;
            for (int t = 0; t < (int) n_tokens; ++t) {
                ad[t * (S_v * H) + col] = qnan;
            }
        }
        if constexpr (emit_ingredients_t) {
            float * final_slot = state_f + ingr_region + (sequence * H + h_idx) * S_v * S_v;
#pragma unroll
            for (int r = 0; r < rows_per_lane; ++r) {
                final_slot[col * S_v + r * warp_size + lane] = qnan;
            }
        } else if (K >= 1) {
            float * snap0 = state_f + (sequence * H + h_idx) * S_v * S_v + col * S_v;
#pragma unroll
            for (int r = 0; r < rows_per_lane; ++r) {
                snap0[r * warp_size + lane] = qnan;
            }
        }
        return;
    }

    float * attn_data = dst + (sequence * n_tokens * H + h_idx) * S_v;
    const int64_t state_in_offset = (sequence * H + h_idx) * S_v * S_v;
    const int64_t state_out_e     = emit_ingredients_t
        ? (sequence * H + h_idx) * (int64_t) ingr_w
        : (sequence * H + h_idx) * S_v * S_v;

    float s_shard[rows_per_lane];
    const float * s_in = curr_state + state_in_offset + col * S_v;
#pragma unroll
    for (int r = 0; r < rows_per_lane; ++r) {
        s_shard[r] = s_in[r * warp_size + lane];
    }

    const int n_prefix = emit_ingredients_t ? prefix_n : 0;
    const int t_tree0  = (int) n_tokens - n_cols;

    for (int t = -n_prefix; t < (int) n_tokens; ++t) {
        if constexpr (emit_ingredients_t) {
            if (t == 0 && n_prefix > 0 && n_tokens <= K) {
                float * ckpt_slot = state_f + ingr_region + S_v * S_v * H * n_seqs +
                                    (sequence * H + h_idx) * S_v * S_v;
#pragma unroll
                for (int r = 0; r < rows_per_lane; ++r) {
                    ckpt_slot[col * S_v + r * warp_size + lane] = s_shard[r];
                }
            }
        }

        if (t >= t_tree0) {
            const int c  = t - t_tree0;
            const int sv = (int) smem_save_slot[c];
            const int ld = (int) smem_load_slot[c];
            if (sv >= 0) {
#pragma unroll
                for (int r = 0; r < rows_per_lane; ++r) {
                    smem_stack[sv][warp_id][r * warp_size + lane] = s_shard[r];
                }
            }
            if (ld >= 0) {
#pragma unroll
                for (int r = 0; r < rows_per_lane; ++r) {
                    s_shard[r] = smem_stack[ld][warp_id][r * warp_size + lane];
                }
            }
        }

        const float * q_t;
        const float * k_t;
        const float * v_t;
        const float * beta_t;
        const float * g_t;
        float         w_t = 1.0f;
        if (t < 0) {
            w_t = prefix_w[sequence * prefix_w_s1 + t + n_prefix];
            if (w_t == 0.0f) {
                continue;
            }
            const float * slot = prefix + sequence * prefix_s1 +
                (int64_t) (t + n_prefix) * prefix_ingr_w * H + h_idx * prefix_ingr_w;
            q_t    = slot;
            k_t    = slot;
            v_t    = slot + S_v;
            g_t    = slot + 2 * S_v;
            beta_t = slot + prefix_off_b;
        } else {
            q_t    = q    + iq3 * sq3 + t * sq2 + iq1 * sq1;
            k_t    = k    + iq3 * sq3 + t * sq2 + iq1 * sq1;
            v_t    = v    + sequence * sv3 + t * sv2 + h_idx * sv1;
            g_t    = g    + sequence * sg3 + t * sg2 + h_idx * sg1;
            beta_t = beta + sequence * sb3 + t * sb2 + h_idx * sb1;
        }

        const float beta_val = t < 0 ? (*beta_t * w_t) : *beta_t;

        float k_reg[rows_per_lane];
        float q_reg[rows_per_lane];
#pragma unroll
        for (int r = 0; r < rows_per_lane; ++r) {
            const int i = r * warp_size + lane;
            k_reg[r] = k_t[i];
            q_reg[r] = q_t[i];
        }

        if constexpr (!KDA) {
            const float g_val = expf(t < 0 ? (*g_t * w_t) : *g_t);

            float kv_shard = 0.0f;
#pragma unroll
            for (int r = 0; r < rows_per_lane; ++r) {
                kv_shard += s_shard[r] * k_reg[r];
            }
            const float kv_col    = warp_reduce_sum<warp_size>(kv_shard);
            const float delta_col = (v_t[col] - g_val * kv_col) * beta_val;

            float attn_partial = 0.0f;
#pragma unroll
            for (int r = 0; r < rows_per_lane; ++r) {
                s_shard[r] = g_val * s_shard[r] + k_reg[r] * delta_col;
                if (t >= 0) {
                    attn_partial += s_shard[r] * q_reg[r];
                }
            }
            if (t >= 0) {
                const float attn_col = warp_reduce_sum<warp_size>(attn_partial);
                if (lane == 0) {
                    attn_data[col] = attn_col * scale;
                }
            }
        } else {
            float eg_reg[rows_per_lane];
            float kv_shard = 0.0f;
#pragma unroll
            for (int r = 0; r < rows_per_lane; ++r) {
                const int i = r * warp_size + lane;
                eg_reg[r] = expf(t < 0 ? (g_t[i] * w_t) : g_t[i]);
                kv_shard += eg_reg[r] * s_shard[r] * k_reg[r];
            }
            const float kv_col    = warp_reduce_sum<warp_size>(kv_shard);
            const float delta_col = (v_t[col] - kv_col) * beta_val;

            float attn_partial = 0.0f;
#pragma unroll
            for (int r = 0; r < rows_per_lane; ++r) {
                s_shard[r] = eg_reg[r] * s_shard[r] + k_reg[r] * delta_col;
                if (t >= 0) {
                    attn_partial += s_shard[r] * q_reg[r];
                }
            }
            if (t >= 0) {
                const float attn_col = warp_reduce_sum<warp_size>(attn_partial);
                if (lane == 0) {
                    attn_data[col] = attn_col * scale;
                }
            }
        }

        if (t < 0) {
            continue;
        }
        attn_data += S_v * H;

        const int target_slot = emit_ingredients_t ? (t - ((int) n_tokens - K)) : ((int) n_tokens - 1 - t);
        if (target_slot >= 0 && target_slot < K) {
            if constexpr (emit_ingredients_t) {
                float * ingr_slot = state_f + state_out_e + (int64_t) target_slot * state_slot_stride;
                const bool compact = ingr_w != 4 * S_v;
                if (col == 0) {
#pragma unroll
                    for (int r = 0; r < rows_per_lane; ++r) {
                        const int i  = r * warp_size + lane;
                        ingr_slot[i] = k_reg[r];
                        if constexpr (KDA) {
                            ingr_slot[2 * S_v + i] = g_t[i];
                        } else if (!compact) {
                            ingr_slot[2 * S_v + i] = *g_t;
                        }
                        if (!compact) {
                            ingr_slot[3 * S_v + i] = beta_val;
                        }
                    }
                    if (compact && lane == 0) {
                        if constexpr (!KDA) {
                            ingr_slot[2 * S_v] = *g_t;
                        }
                        ingr_slot[2 * S_v + (KDA ? S_v : 1)] = beta_val;
                    }
                }
                if (lane == 0) {
                    ingr_slot[S_v + col] = v_t[col];
                }
            } else {
                float * snap_slot = state_f + state_out_e + (int64_t) target_slot * state_slot_stride + col * S_v;
#pragma unroll
                for (int r = 0; r < rows_per_lane; ++r) {
                    snap_slot[r * warp_size + lane] = s_shard[r];
                }
            }
        }

        if constexpr (emit_ingredients_t) {
            const int t_ckpt = (int) n_tokens - K - 1;
            if (t_ckpt >= 0 && t == t_ckpt) {
                float * ckpt_slot = state_f + ingr_region + S_v * S_v * H * n_seqs +
                                    (sequence * H + h_idx) * S_v * S_v;
#pragma unroll
                for (int r = 0; r < rows_per_lane; ++r) {
                    ckpt_slot[col * S_v + r * warp_size + lane] = s_shard[r];
                }
            }
        }
    }

    if constexpr (emit_ingredients_t) {
        float * final_slot = state_f + ingr_region + (sequence * H + h_idx) * S_v * S_v;
#pragma unroll
        for (int r = 0; r < rows_per_lane; ++r) {
            final_slot[col * S_v + r * warp_size + lane] = s_shard[r];
        }
    }
}

template <int S_v, bool KDA, bool emit_ingredients_t>
static void launch_gated_delta_net_tree_inst(
        const float * q_d, const float * k_d, const float * v_d,
        const float * g_d, const float * b_d, const float * s_d,
        const int32_t * parent_d, float * dst_d, float * state_d,
        int64_t H, int64_t n_tokens, int64_t n_seqs, int n_cols,
        int64_t sq1, int64_t sq2, int64_t sq3,
        int64_t sv1, int64_t sv2, int64_t sv3,
        int64_t sg1, int64_t sg2, int64_t sg3,
        int64_t sb1, int64_t sb2, int64_t sb3,
        int64_t neqk1, int64_t rq3, float scale,
        int64_t state_slot_stride, int K, int ingr_w, int64_t ingr_region,
        const float * prefix, const float * prefix_w, int64_t prefix_w_s1,
        int64_t prefix_s1, int prefix_n, int prefix_ingr_w, int prefix_off_b,
        int32_t * err_flag, cudaStream_t stream) {
    const int dev_warp  = ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size;
    const int warp_size = dev_warp < S_v ? dev_warp : S_v;
    constexpr int n_warps = 4;
    static_assert(S_v % n_warps == 0, "S_v must be divisible by n_warps");

    const dim3 grid_dims((unsigned int) H, (unsigned int) n_seqs, (unsigned int) (S_v / n_warps));
    const dim3 block_dims((unsigned int) warp_size, (unsigned int) n_warps, 1u);

    gated_delta_net_tree_cuda<S_v, KDA, emit_ingredients_t><<<grid_dims, block_dims, 0, stream>>>(
        q_d, k_d, v_d, g_d, b_d, s_d, parent_d, dst_d, state_d,
        H, n_tokens, n_seqs, n_cols,
        sq1, sq2, sq3, sv1, sv2, sv3, sg1, sg2, sg3, sb1, sb2, sb3,
        init_fastdiv_values((uint32_t) neqk1), init_fastdiv_values((uint32_t) rq3),
        scale, state_slot_stride, K, ingr_w, ingr_region,
        prefix, prefix_w, prefix_w_s1, prefix_s1, prefix_n, prefix_ingr_w, prefix_off_b, err_flag);
    CUDA_CHECK(cudaGetLastError());
}

bool ggml_cuda_op_gated_delta_net_tree(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src_q      = dst->src[0];
    const ggml_tensor * src_k      = dst->src[1];
    const ggml_tensor * src_v      = dst->src[2];
    const ggml_tensor * src_g      = dst->src[3];
    const ggml_tensor * src_beta   = dst->src[4];
    const ggml_tensor * src_state  = dst->src[5];
    const ggml_tensor * src_parent = ggml_gated_delta_net_get_tree_parent(dst);

    GGML_ASSERT(src_parent != nullptr && src_parent->data != nullptr);
    GGML_ASSERT(src_parent->type == GGML_TYPE_I32 && ggml_is_contiguous(src_parent));

    const int64_t S_v      = src_v->ne[0];
    const int64_t H        = src_v->ne[1];
    const int64_t n_tokens = src_v->ne[2];
    const int64_t n_seqs   = src_v->ne[3];
    const int     n_cols   = (int) src_parent->ne[0];

    if (n_cols < 1 || n_cols > GGML_TREE1SEQ_MAX_COLS || n_cols > n_tokens) {
        GGML_LOG_ERROR("%s: invalid n_cols=%d (n_tokens=%" PRId64 "); refusing launch\n", __func__, n_cols, n_tokens);
        return false;
    }
    GGML_ASSERT(src_q->ne[1] == src_k->ne[1]);
    GGML_ASSERT(src_q->ne[3] > 0 && n_seqs >= src_q->ne[3] && n_seqs % src_q->ne[3] == 0);
    GGML_ASSERT(src_k->ne[3] == src_q->ne[3]);

    const bool kda = (src_g->ne[0] == S_v);
    GGML_ASSERT(ggml_is_contiguous_rows(src_q));
    GGML_ASSERT(ggml_is_contiguous_rows(src_k));
    GGML_ASSERT(ggml_is_contiguous_rows(src_v));
    GGML_ASSERT(ggml_are_same_stride(src_q, src_k));
    GGML_ASSERT(src_g->ne[0] == 1 || kda);
    GGML_ASSERT(ggml_is_contiguous(src_g));
    GGML_ASSERT(ggml_is_contiguous(src_beta));
    GGML_ASSERT(ggml_is_contiguous(src_state));

    const int64_t sq1 = (int64_t) (src_q->nb[1] / sizeof(float));
    const int64_t sq2 = (int64_t) (src_q->nb[2] / sizeof(float));
    const int64_t sq3 = (int64_t) (src_q->nb[3] / sizeof(float));
    const int64_t sv1 = (int64_t) (src_v->nb[1] / sizeof(float));
    const int64_t sv2 = (int64_t) (src_v->nb[2] / sizeof(float));
    const int64_t sv3 = (int64_t) (src_v->nb[3] / sizeof(float));
    const int64_t sg1 = (int64_t) (src_g->nb[1] / sizeof(float));
    const int64_t sg2 = (int64_t) (src_g->nb[2] / sizeof(float));
    const int64_t sg3 = (int64_t) (src_g->nb[3] / sizeof(float));
    const int64_t sb1 = (int64_t) (src_beta->nb[1] / sizeof(float));
    const int64_t sb2 = (int64_t) (src_beta->nb[2] / sizeof(float));
    const int64_t sb3 = (int64_t) (src_beta->nb[3] / sizeof(float));

    const int64_t neqk1 = src_q->ne[1];
    const int64_t rq3   = n_seqs / src_q->ne[3];
    const float   scale = 1.0f / sqrtf((float) S_v);

    const int  K         = ggml_get_op_params_i32(dst, 0);
    const int  emit_mode = ggml_get_op_params_i32(dst, 1);
    const bool emit_ingr = (emit_mode != 0);
    GGML_ASSERT(K >= 1 && emit_mode >= 0 && emit_mode <= 2);

    const int     ingr_w      = emit_ingr ? (int) ggml_gated_delta_net_ingr_width(S_v, src_g->ne[0], emit_mode) : 0;
    const int64_t ingr_region = emit_ingr ? ggml_gated_delta_net_ingr_region(S_v, src_g->ne[0], H, n_seqs, K, emit_mode) : 0;

    float * dst_d   = (float *) dst->data;
    float * state_d = dst_d + S_v * H * n_tokens * n_seqs;
    const int64_t state_slot_stride = emit_ingr ? (ingr_w * H * n_seqs) : (S_v * S_v * H * n_seqs);

    const float * prefix        = nullptr;
    const float * prefix_w      = nullptr;
    int64_t       prefix_w_s1   = 0;
    int64_t       prefix_s1     = 0;
    int           prefix_n      = ggml_get_op_params_i32(dst, 2);
    int           prefix_ingr_w = 0;
    int           prefix_off_b  = 0;
    if (prefix_n > 0) {
        const ggml_tensor * ring = dst->src[6];
        const ggml_tensor * w    = dst->src[7];
        GGML_ASSERT(emit_ingr && ring != nullptr && w != nullptr);
        GGML_ASSERT(ring->nb[0] == sizeof(float) && ggml_is_contiguous(w));
        const int pmode = ggml_get_op_params_i32(dst, 3);
        prefix        = (const float *) ring->data;
        prefix_w      = (const float *) w->data;
        prefix_w_s1   = w->ne[1] > 1 ? w->ne[0] : 0;
        prefix_s1     = (int64_t) (ring->nb[1] / sizeof(float));
        prefix_ingr_w = (int) ggml_gated_delta_net_ingr_width(S_v, src_g->ne[0], pmode);
        prefix_off_b  = pmode == 1 ? 3 * (int) S_v : 2 * (int) S_v + (int) src_g->ne[0];
    }

    const float *   q_d      = (const float *) src_q->data;
    const float *   k_d      = (const float *) src_k->data;
    const float *   v_d      = (const float *) src_v->data;
    const float *   g_d      = (const float *) src_g->data;
    const float *   b_d      = (const float *) src_beta->data;
    const float *   s_d      = (const float *) src_state->data;
    const int32_t * parent_d = (const int32_t *) src_parent->data;
    cudaStream_t    stream   = ctx.stream();

    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    (void) cudaStreamIsCapturing(stream, &cap_status);
    const bool capturing = cap_status != cudaStreamCaptureStatusNone;

    struct tree1seq_plan_cache {
        int             device = -1;
        uint64_t        epoch  = 0;
        const int32_t * ptr    = nullptr;
        int             n_cols = 0;
        bool            valid  = false;
    };
    static thread_local tree1seq_plan_cache plan_cache;

    const bool can_cache = ctx.graph_epoch != 0 && src_parent->op == GGML_OP_NONE;
    if (can_cache && plan_cache.device == ctx.device && plan_cache.epoch == ctx.graph_epoch &&
            plan_cache.ptr == parent_d && plan_cache.n_cols == n_cols) {
        if (!plan_cache.valid) {
            return false;
        }
    } else {
        int32_t h_parent[GGML_TREE1SEQ_MAX_COLS];
        bool have_host = false;
        if (src_parent->buffer != nullptr && ggml_backend_buffer_is_host(src_parent->buffer)) {
            memcpy(h_parent, parent_d, (size_t) n_cols * sizeof(int32_t));
            have_host = true;
        } else if (!capturing) {
            CUDA_CHECK(cudaMemcpyAsync(h_parent, parent_d, (size_t) n_cols * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
            have_host = true;
        }
        if (have_host) {
            const bool plan_ok = ggml_tree1seq_plan_slots(h_parent, n_cols, GGML_TREE1SEQ_MAX_LIVE, nullptr, nullptr);
            if (can_cache) {
                plan_cache = { ctx.device, ctx.graph_epoch, parent_d, n_cols, plan_ok };
            }
            if (!plan_ok) {
                GGML_LOG_ERROR("%s: tree topology invalid or requires > %d live states (n_cols=%d); refusing launch\n",
                        __func__, GGML_TREE1SEQ_MAX_LIVE, n_cols);
                return false;
            }
        }
    }

    int32_t * err_flag_d = ggml_cuda_tree1seq_err_dev(ctx.device, capturing);

#define GDN_TREE_CALL(SV_, KDA_, EMIT_) \
    launch_gated_delta_net_tree_inst<SV_, KDA_, EMIT_>( \
        q_d, k_d, v_d, g_d, b_d, s_d, parent_d, dst_d, state_d, \
        H, n_tokens, n_seqs, n_cols, \
        sq1, sq2, sq3, sv1, sv2, sv3, sg1, sg2, sg3, sb1, sb2, sb3, \
        neqk1, rq3, scale, state_slot_stride, K, ingr_w, ingr_region, \
        prefix, prefix_w, prefix_w_s1, prefix_s1, prefix_n, prefix_ingr_w, prefix_off_b, err_flag_d, stream)

#define GDN_TREE_DISPATCH_SV(SV_) \
    do { \
        if (kda) { \
            if (emit_ingr) { GDN_TREE_CALL(SV_, true,  true);  } \
            else           { GDN_TREE_CALL(SV_, true,  false); } \
        } else { \
            if (emit_ingr) { GDN_TREE_CALL(SV_, false, true);  } \
            else           { GDN_TREE_CALL(SV_, false, false); } \
        } \
    } while (0)

    switch (S_v) {
        case 16:  GDN_TREE_DISPATCH_SV(16);  break;
        case 32:  GDN_TREE_DISPATCH_SV(32);  break;
        case 64:  GDN_TREE_DISPATCH_SV(64);  break;
        case 128: GDN_TREE_DISPATCH_SV(128); break;
        default:  GGML_ABORT("gated_delta_net_tree: unsupported S_v=%" PRId64, S_v);
    }

#undef GDN_TREE_DISPATCH_SV
#undef GDN_TREE_CALL
    return true;
}
