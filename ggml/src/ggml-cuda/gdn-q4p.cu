// [Q4P-GDNR] Opt-in Ampere GDN recurrence (+ fused output gated-RMS-norm) for T = 1..8
// (GGML_CUDA_Q4P_GDNR=1|check, default off; 0-ULP bit-identical to gated_delta_net_cuda + rms_norm_rows_f32).

#include "gdn-q4p.cuh"
#include "ctx-slots.cuh"
#include "convert.cuh"
#include "gated_delta_net_v16.cuh"
#include "ggml-impl.h"
#include "ggml-tree1seq.h"
#include "norm.cuh"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <type_traits>
#include <vector>

static constexpr int Q4P_GDNR_MAX_T     = 8;
static constexpr int Q4P_GDNR_CNT_SLOTS = 16;
static constexpr int Q4P_GDNR_MAX_HEADS = 256;

static __device__ unsigned int q4p_gdnr_arrive[Q4P_GDNR_CNT_SLOTS * Q4P_GDNR_MAX_HEADS];

static std::atomic<int64_t> g_q4p_gdnr_count{0};
static std::atomic<int64_t> g_q4p_gdnr_norm_count{0};

static int q4f_gdn_norm_mode_env() {
    static const int mode = []() -> int {
        const char * e = std::getenv("GGML_CUDA_Q4F_GDN_NORM");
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

int ggml_cuda_q4p_gdnr_mode() {
    static const int mode = []() -> int {
        const char * e = std::getenv("GGML_CUDA_Q4P_GDNR");
        if (e != nullptr && e[0] != '\0') {
            if (std::strcmp(e, "check") == 0) {
                return 2;
            }
            return std::atoi(e) != 0 ? 1 : 0;
        }
        return q4f_gdn_norm_mode_env();
    }();
    return mode;
}

static int q4p_gdnr_cols_env() {
    static const int cols = []() -> int {
        const char * e = std::getenv("GGML_CUDA_Q4P_GDNR_COLS");
        if (e != nullptr && e[0] != '\0') {
            const int v = std::atoi(e);
            if (v == 1 || v == 2 || v == 4) {
                return v;
            }
        }
        return q4f_gdn_norm_mode_env() != 0 ? 4 : 1;
    }();
    return cols;
}

static bool q4p_gdnr_warpsum4_env() {
    static const bool on = []() -> bool {
        const char * e = std::getenv("GGML_CUDA_Q4_GDN_WARPSUM4");
        if (e == nullptr || e[0] == '\0') {
            return true;
        }
        if (e[0] == '0' && e[1] == '\0') {
            return false;
        }
        std::string w(e);
        for (char & c : w) {
            c = (char) std::tolower((unsigned char) c);
        }
        return !(w == "0" || w == "off" || w == "false" || w == "no");
    }();
    return on;
}

int64_t ggml_cuda_q4p_gdnr_count() {
    return g_q4p_gdnr_count.load(std::memory_order_relaxed);
}

int64_t ggml_cuda_q4p_gdnr_norm_count() {
    return g_q4p_gdnr_norm_count.load(std::memory_order_relaxed);
}

int ggml_cuda_q4p_gdnr_cnt_slot(const ggml_backend_cuda_context & ctx) {
    static ggml_cuda_slot_table & slots = *new ggml_cuda_slot_table("ggml_cuda_q4p_gdnr_cnt_slot", Q4P_GDNR_CNT_SLOTS);
    return slots.get(&ctx);
}

// ============================================================================
// Device helpers (coalesced cache-streaming state I/O + exact norm reduction)
// ============================================================================

static __device__ __forceinline__ float q4p_gdnr_ldcs(const float * p) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && defined(__CUDA_ARCH__)
    return __ldcs(p);
#else
    return *p;
#endif
}

static __device__ __forceinline__ void q4p_gdnr_stcs(float * p, float v) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && defined(__CUDA_ARCH__)
    __stcs(p, v);
#else
    *p = v;
#endif
}

static __device__ __forceinline__ float q4p_gdnr_ldcg(const float * p) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && defined(__CUDA_ARCH__)
    return __ldcg(p);
#else
    return *p;
#endif
}

static __device__ __forceinline__ float q4p_gdnr_ldg(const float * p) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && defined(__CUDA_ARCH__)
    return __ldg(p);
#else
    return *p;
#endif
}

template <typename state_t>
static __device__ __forceinline__ void q4p_gdnr_store_state_col(
        void * state, const int64_t col_base_e, const float (&shard)[4], const int lane) {
    if constexpr (std::is_same_v<state_t, float>) {
        float * dst_f = (float *) state + col_base_e;
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            q4p_gdnr_stcs(dst_f + r * 32 + lane, shard[r]);
        }
    } else if constexpr (std::is_same_v<state_t, block_q8_0>) {
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const float x    = shard[r];
            const float amax = warp_reduce_max<QK8_0>(fabsf(x));
            const float d    = amax / ((1 << 7) - 1);
            const float id   = d ? 1.0f / d : 0.0f;
            block_q8_0 * b   = (block_q8_0 *) state + (col_base_e + r * 32) / QK8_0;
            b->qs[lane]      = roundf(x * id);
            if (lane == 0) {
                b->d = d;
            }
        }
    } else {
        state_t * dst_s = (state_t *) state + col_base_e;
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            dst_s[r * 32 + lane] = ggml_cuda_cast<state_t>(shard[r]);
        }
    }
}

// Bit-exact 4-way XOR butterfly reducing NC=4 columns across warp quarters (6 shuffles vs 20),
// matching lane == 0's 5-level XOR butterfly IEEE-754 tree order identically.
static __device__ __forceinline__ float q4p_gdnr_warpsum4_quarter(const float (&v)[4], const int lane) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && defined(__CUDA_ARCH__)
    const bool  hi16 = (lane & 16) != 0;
    const float m0   = hi16 ? v[2] : v[0];
    const float m1   = hi16 ? v[3] : v[1];
    const float p0   = __shfl_xor_sync(0xffffffffu, hi16 ? v[0] : v[2], 16, 32);
    const float p1   = __shfl_xor_sync(0xffffffffu, hi16 ? v[1] : v[3], 16, 32);
    const float k0   = hi16 ? (p0 + m0) : (m0 + p0);
    const float k1   = hi16 ? (p1 + m1) : (m1 + p1);
    const bool  odd8 = (lane & 8) != 0;
    const float km   = odd8 ? k1 : k0;
    const float kp   = __shfl_xor_sync(0xffffffffu, odd8 ? k0 : k1, 8, 32);
    float       val  = odd8 ? (kp + km) : (km + kp);
    val += __shfl_xor_sync(0xffffffffu, val, 4, 32);
    val += __shfl_xor_sync(0xffffffffu, val, 2, 32);
    val += __shfl_xor_sync(0xffffffffu, val, 1, 32);
    return val;
#else
    GGML_UNUSED_VARS(v, lane);
    return 0.0f;
#endif
}

// Bit-exact 2-way XOR butterfly reducing NC=2 columns across warp halves (5 shuffles vs 10).
static __device__ __forceinline__ float q4p_gdnr_warpsum2_half(const float (&v)[2], const int lane) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && defined(__CUDA_ARCH__)
    const bool  hi16 = (lane & 16) != 0;
    const float m    = hi16 ? v[1] : v[0];
    const float p    = __shfl_xor_sync(0xffffffffu, hi16 ? v[0] : v[1], 16, 32);
    float       val  = hi16 ? (p + m) : (m + p);
    val += __shfl_xor_sync(0xffffffffu, val, 8, 32);
    val += __shfl_xor_sync(0xffffffffu, val, 4, 32);
    val += __shfl_xor_sync(0xffffffffu, val, 2, 32);
    val += __shfl_xor_sync(0xffffffffu, val, 1, 32);
    return val;
#else
    GGML_UNUSED_VARS(v, lane);
    return 0.0f;
#endif
}

template <int NC, int NW, bool keep_rs_t, bool emit_ingredients_t, typename state_t, bool record_ingr_t, int NORM_MODE, bool warpsum4_t>
__global__ void __launch_bounds__(32 * NW, NC >= 4 ? 2 : 4)
q4p_gdnr_kernel(
        const float * __restrict__ q,
        const float * __restrict__ k,
        const float * __restrict__ v,
        const float * __restrict__ g,
        const float * __restrict__ beta,
        const float *              curr_state,
        float *                    dst,
        void *                     state,
        int64_t                    H,
        int64_t                    n_tokens,
        int64_t                    n_seqs,
        int64_t                    sq1,
        int64_t                    sq2,
        int64_t                    sq3,
        int64_t                    sv1,
        int64_t                    sv2,
        int64_t                    sv3,
        int64_t                    sb1,
        int64_t                    sb2,
        int64_t                    sb3,
        const uint3                neqk1_magic,
        const uint3                rq3_magic,
        float                      scale,
        int64_t                    state_slot_stride,
        int                        K,
        const int32_t *            slot_rows,
        int                        ingr_w,
        int64_t                    ingr_region,
        const ggml_cuda_gated_delta_net_state_src state_src,
        const float * __restrict__ norm_mul,
        const float *              norm_gate,
        float *                    norm_dst,
        int64_t                    gate_s1,
        int64_t                    gate_s2,
        int64_t                    gate_s3,
        float                      norm_eps,
        int                        norm_cnt_slot) {
    static_assert(!emit_ingredients_t || (keep_rs_t && std::is_same_v<state_t, float>),
                  "emit_mode 1/2 writes F32 only");
    static_assert(NORM_MODE == 0 || NORM_MODE == 1 || NORM_MODE == 2, "invalid NORM_MODE");
    constexpr int S_v = 128;

    if constexpr (NORM_MODE == 0) {
        GGML_UNUSED_VARS(norm_mul, norm_gate, norm_dst, gate_s1, gate_s2, gate_s3, norm_eps, norm_cnt_slot);
    }

    const uint32_t h_idx    = blockIdx.x;
    const uint32_t sequence = blockIdx.y;
    const int      lane     = threadIdx.x;
    const int      col0     = (blockIdx.z * NW + threadIdx.y) * NC;

    const uint32_t iq1 = fastmodulo(h_idx, neqk1_magic);
    const uint32_t iq3 = fastdiv(sequence, rq3_magic);

    const int64_t state_in_offset = ((int64_t) sequence * H + h_idx) * S_v * S_v;
    const int64_t state_out_e     = emit_ingredients_t
        ? ((int64_t) sequence * H + h_idx) * (int64_t) ingr_w
        : state_in_offset;
    if constexpr (emit_ingredients_t && !record_ingr_t) {
        GGML_UNUSED_VARS(state_out_e, state_slot_stride, ingr_w);
    }
    float * const state_f   = (float *) state;
    float *       attn_data = dst + ((int64_t) sequence * n_tokens * H + h_idx) * S_v;

    float s_shard[NC][4];

    ggml_cuda_pdl_sync();
    float * fin_dst = state_src.final_dst;
    float * ckp_dst = state_src.ckpt_dst;
    if constexpr (emit_ingredients_t) {
        if (state_src.guard_in_place && gdn_direct_rows_conflict(curr_state, state_src, n_seqs, H * S_v * S_v)) {
            fin_dst = nullptr;
            ckp_dst = nullptr;
        }
    }

    const float * s_in = curr_state + (state_src.rows != nullptr
        ? (int64_t) state_src.rows[sequence] * state_src.row_stride + (int64_t) h_idx * S_v * S_v
        : state_in_offset) + (int64_t) col0 * S_v;
#pragma unroll
    for (int c = 0; c < NC; ++c) {
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            s_shard[c][r] = q4p_gdnr_ldcs(s_in + (int64_t) c * S_v + r * 32 + lane);
        }
    }

    const float * q_base = q + (int64_t) iq3 * sq3 + (int64_t) iq1 * sq1;
    const float * k_base = k + (int64_t) iq3 * sq3 + (int64_t) iq1 * sq1;
    const float * v_base = v + (int64_t) sequence * sv3 + (int64_t) h_idx * sv1 + col0;
    const float * b_base = beta + (int64_t) sequence * sb3 + (int64_t) h_idx * sb1;
    const float * g_base = g    + (int64_t) sequence * sb3 + (int64_t) h_idx * sb1;

    const int n_prefix = emit_ingredients_t ? state_src.prefix_n : 0;
    for (int t = -n_prefix; t < (int) n_tokens; ++t) {
        if constexpr (emit_ingredients_t) {
            if (t == 0 && n_prefix > 0 && n_tokens <= K) {
                float * ckpt_slot = (ckp_dst ? ckp_dst : state_f + ingr_region + (int64_t) S_v * S_v * H * n_seqs) +
                    ((int64_t) sequence * H + h_idx) * S_v * S_v;
#pragma unroll
                for (int c = 0; c < NC; ++c) {
#pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        q4p_gdnr_stcs(ckpt_slot + (int64_t) (col0 + c) * S_v + r * 32 + lane, s_shard[c][r]);
                    }
                }
            }
        }

        const float * q_t = q_base;
        const float * k_t;
        const float * v_t;
        float         g_raw;
        float         beta_val;
        if constexpr (emit_ingredients_t) {
            if (t < 0) {
                const float w_t = state_src.prefix_w[(int64_t) sequence * state_src.prefix_w_s1 + t + n_prefix];
                if (w_t == 0.0f) {
                    continue;
                }
                const float * slot = state_src.prefix + (int64_t) sequence * state_src.prefix_s1 +
                    (int64_t) (t + n_prefix) * state_src.prefix_ingr_w * H + (int64_t) h_idx * state_src.prefix_ingr_w;
                k_t      = slot;
                v_t      = slot + S_v + col0;
                g_raw    = slot[2 * S_v] * w_t;
                beta_val = slot[state_src.prefix_off_b] * w_t;
            } else {
                q_t      = q_base + (int64_t) t * sq2;
                k_t      = k_base + (int64_t) t * sq2;
                v_t      = v_base + (int64_t) t * sv2;
                g_raw    = q4p_gdnr_ldg(g_base + (int64_t) t * sb2);
                beta_val = q4p_gdnr_ldg(b_base + (int64_t) t * sb2);
            }
        } else {
            q_t      = q_base + (int64_t) t * sq2;
            k_t      = k_base + (int64_t) t * sq2;
            v_t      = v_base + (int64_t) t * sv2;
            g_raw    = q4p_gdnr_ldg(g_base + (int64_t) t * sb2);
            beta_val = q4p_gdnr_ldg(b_base + (int64_t) t * sb2);
        }

        const float g_val = expf(g_raw);

        float k_reg[4];
        float q_reg[4];
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int i = r * 32 + lane;
            k_reg[r] = q4p_gdnr_ldg(k_t + i);
            q_reg[r] = (!emit_ingredients_t || t >= 0) ? q4p_gdnr_ldg(q_t + i) : 0.0f;
        }
        float v_val[NC];
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            v_val[c] = q4p_gdnr_ldg(v_t + c);
        }

        // kv[col] = sum_i S[i][col] * k[i] (exact per-lane FMA order + bit-exact XOR butterfly)
        float kv_col[NC];
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            float acc = 0.0f;
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                acc += s_shard[c][r] * k_reg[r];
            }
            kv_col[c] = acc;
        }
        if constexpr (warpsum4_t && NC == 4) {
            const float kv_q = q4p_gdnr_warpsum4_quarter(kv_col, lane);
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                kv_col[c] = __shfl_sync(0xffffffffu, kv_q, c * 8, 32);
            }
        } else if constexpr (warpsum4_t && NC == 2) {
            const float kv_h = q4p_gdnr_warpsum2_half(kv_col, lane);
#pragma unroll
            for (int c = 0; c < 2; ++c) {
                kv_col[c] = __shfl_sync(0xffffffffu, kv_h, c * 16, 32);
            }
        } else {
#pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
#pragma unroll
                for (int c = 0; c < NC; ++c) {
                    kv_col[c] += __shfl_xor_sync(0xffffffff, kv_col[c], offset, 32);
                }
            }
        }

        // state update + attn[col] = sum_i S[i][col] * q[i]
        float attn_col[NC];
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const float delta_col = (v_val[c] - g_val * kv_col[c]) * beta_val;
            float acc = 0.0f;
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                s_shard[c][r] = g_val * s_shard[c][r] + k_reg[r] * delta_col;
                if (!emit_ingredients_t || t >= 0) {
                    acc += s_shard[c][r] * q_reg[r];
                }
            }
            attn_col[c] = acc;
        }

        if constexpr (emit_ingredients_t) {
            if (t < 0) {
                continue;
            }
        }

        if constexpr (warpsum4_t && NC == 4) {
            const float attn_q = q4p_gdnr_warpsum4_quarter(attn_col, lane);
            if ((lane & 7) == 0) {
                attn_data[col0 + (lane >> 3)] = attn_q * scale;
            }
        } else if constexpr (warpsum4_t && NC == 2) {
            const float attn_h = q4p_gdnr_warpsum2_half(attn_col, lane);
            if ((lane & 15) == 0) {
                attn_data[col0 + (lane >> 4)] = attn_h * scale;
            }
        } else {
#pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
#pragma unroll
                for (int c = 0; c < NC; ++c) {
                    attn_col[c] += __shfl_xor_sync(0xffffffff, attn_col[c], offset, 32);
                }
            }

            if (lane == 0) {
#pragma unroll
                for (int c = 0; c < NC; ++c) {
                    attn_data[col0 + c] = attn_col[c] * scale;
                }
            }
        }
        attn_data += (int64_t) S_v * H;

        if constexpr (keep_rs_t) {
            if constexpr (!emit_ingredients_t || record_ingr_t) {
                const int target_slot = emit_ingredients_t ? (t - ((int) n_tokens - K)) : ((int) n_tokens - 1 - t);
                if (target_slot >= 0 && target_slot < K) {
                    if constexpr (emit_ingredients_t) {
                        float * ingr_slot = state_src.ingr_dst
                            ? state_src.ingr_dst + ((int64_t) sequence * K + target_slot) * ingr_w * H + (int64_t) h_idx * ingr_w
                            : state_f + state_out_e + (int64_t) target_slot * state_slot_stride;
                        const bool compact = ingr_w != 4 * S_v;
                        if (col0 == 0) {
#pragma unroll
                            for (int r = 0; r < 4; ++r) {
                                const int i = r * 32 + lane;
                                ingr_slot[i] = k_reg[r];
                                if (!compact) {
                                    ingr_slot[2 * S_v + i] = g_raw;
                                    ingr_slot[3 * S_v + i] = beta_val;
                                }
                            }
                            if (compact && lane == 0) {
                                ingr_slot[2 * S_v]     = g_raw;
                                ingr_slot[2 * S_v + 1] = beta_val;
                            }
                        }
                        if (lane == 0) {
#pragma unroll
                            for (int c = 0; c < NC; ++c) {
                                ingr_slot[S_v + col0 + c] = v_val[c];
                            }
                        }
                    } else {
                        const int64_t snap_e = slot_rows == nullptr
                            ? state_out_e + (int64_t) target_slot * state_slot_stride
                            : (int64_t) slot_rows[(int64_t) target_slot * n_seqs + sequence] * (H * S_v * S_v) + (int64_t) h_idx * S_v * S_v;
#pragma unroll
                        for (int c = 0; c < NC; ++c) {
                            q4p_gdnr_store_state_col<state_t>(state, snap_e + (int64_t) (col0 + c) * S_v, s_shard[c], lane);
                        }
                    }
                }
            }

            if constexpr (emit_ingredients_t) {
                const int t_ckpt = (int) n_tokens - K - 1;
                if (t_ckpt >= 0 && t == t_ckpt) {
                    float * ckpt_slot = (ckp_dst ? ckp_dst : state_f + ingr_region + (int64_t) S_v * S_v * H * n_seqs) +
                        ((int64_t) sequence * H + h_idx) * S_v * S_v;
#pragma unroll
                    for (int c = 0; c < NC; ++c) {
#pragma unroll
                        for (int r = 0; r < 4; ++r) {
                            q4p_gdnr_stcs(ckpt_slot + (int64_t) (col0 + c) * S_v + r * 32 + lane, s_shard[c][r]);
                        }
                    }
                }
            }
        }
    }

    if constexpr (emit_ingredients_t) {
        float * final_slot = slot_rows != nullptr
            ? state_f + (int64_t) slot_rows[sequence] * (H * S_v * S_v) + (int64_t) h_idx * S_v * S_v
            : (fin_dst ? fin_dst : state_f + ingr_region) + ((int64_t) sequence * H + h_idx) * S_v * S_v;
        if (!state_src.no_final) {
#pragma unroll
            for (int c = 0; c < NC; ++c) {
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    q4p_gdnr_stcs(final_slot + (int64_t) (col0 + c) * S_v + r * 32 + lane, s_shard[c][r]);
                }
            }
        }
    } else if constexpr (!keep_rs_t) {
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            q4p_gdnr_store_state_col<state_t>(state, state_out_e + (int64_t) (col0 + c) * S_v, s_shard[c], lane);
        }
    }

    // Fused output gated-RMS-norm epilogue: last CTA of each (sequence, h_idx) reads attn_out hot from L2
    // via __ldcg and reproduces rms_norm_rows_f32<RMS_ROWS_MUL_GATE[_SILU]> bit-for-bit across NW warps.
    if constexpr (NORM_MODE != 0) {
        __shared__ bool s_is_last;
        __threadfence();
        __syncthreads();
        if (threadIdx.x == 0 && threadIdx.y == 0) {
            unsigned int * cnt = &q4p_gdnr_arrive[norm_cnt_slot * Q4P_GDNR_MAX_HEADS + (int) sequence * (int) H + (int) h_idx];
            const unsigned int arrived = atomicAdd(cnt, 1u) + 1u;
            const bool last = (arrived == gridDim.z);
            if (last) {
                atomicExch(cnt, 0u);
            }
            s_is_last = last;
        }
        __syncthreads();
        if (s_is_last) {
            __threadfence();
            for (int t = (int) threadIdx.y; t < (int) n_tokens; t += NW) {
                const int64_t row_idx = ((int64_t) sequence * n_tokens + t) * H + h_idx;
                const float * x_row   = dst + row_idx * S_v;
                const float * g_row   = norm_gate + (int64_t) sequence * gate_s3 + (int64_t) t * gate_s2 + (int64_t) h_idx * gate_s1;
                float *       o_row   = norm_dst + row_idx * S_v;

                float xv[4];
                float part[4];
#pragma unroll
                for (int w = 0; w < 4; ++w) {
                    const int col = w * 32 + lane;
                    xv[w] = q4p_gdnr_ldcg(x_row + col);
                    float tmp = 0.0f;
                    tmp += xv[w] * xv[w];
                    part[w] = warp_reduce_sum<32>(tmp);
                }
                float tmp = 0.0f;
#pragma unroll
                for (int w = 0; w < 4; ++w) {
                    if (lane == w) {
                        tmp = part[w];
                    }
                }
                tmp = warp_reduce_sum<32>(tmp);

                const float mean   = tmp / 128.0f;
                const float rscale = rsqrtf(mean + norm_eps);

#pragma unroll
                for (int w = 0; w < 4; ++w) {
                    const int col = w * 32 + lane;
                    const float gv = g_row[col];
                    const float n  = rscale * xv[w] * q4p_gdnr_ldg(norm_mul + col);
                    if constexpr (NORM_MODE == 2) {
                        o_row[col] = n * (gv / (1.0f + expf(-gv)));
                    } else {
                        o_row[col] = n * (1.0f / (1.0f + expf(-gv)));
                    }
                }
            }
        }
    }
}

// ============================================================================
// On-GPU bit-exact trap verifier (GGML_CUDA_Q4P_GDNR=check)
// ============================================================================

static __global__ void q4p_gdnr_bit_trap_u32(
        const uint32_t * __restrict__ actual,
        const uint32_t * __restrict__ expected,
        int64_t n,
        int tag) {
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x) {
        if (actual[i] != expected[i]) {
            printf("[Q4P-GDNR check] bit mismatch tag=%d idx=%lld actual=0x%08x expected=0x%08x\n",
                   tag, (long long) i, actual[i], expected[i]);
#if defined(__CUDA_ARCH__) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
            asm volatile("trap;");
#endif
        }
    }
}

static bool q4p_gdnr_host_rows_conflict(
        const float * base, const ggml_cuda_gated_delta_net_state_src & ss,
        const std::vector<int32_t> & h_rows, const int64_t n_seqs, const int64_t D) {
    if (ss.guard_in_place == 2) {
        return true;
    }
    for (int64_t t = 0; t < n_seqs; ++t) {
        const float * r0 = base + (int64_t) h_rows[(size_t) t] * ss.row_stride;
        for (int64_t s = 0; s < n_seqs; ++s) {
            for (int j = 0; j < 2; ++j) {
                const float * w = j == 0 ? ss.final_dst : ss.ckpt_dst;
                if (w == nullptr) {
                    continue;
                }
                const float * w0 = w + s * D;
                if (r0 < w0 + D && w0 < r0 + D && !(t == s && r0 == w0)) {
                    return true;
                }
            }
        }
    }
    return false;
}

// ============================================================================
// Launch dispatch
// ============================================================================

template <int NC, bool keep_rs_t, bool emit_ingr_t, typename state_t, bool record_ingr_t, int NORM_MODE, bool warpsum4_t>
static void q4p_gdnr_launch_inst(
        const float * q_d, const float * k_d, const float * v_d,
        const float * g_d, const float * b_d, const float * s_d,
        float * dst_d, void * state_d,
        int64_t H, int64_t n_tokens, int64_t n_seqs,
        int64_t sq1, int64_t sq2, int64_t sq3,
        int64_t sv1, int64_t sv2, int64_t sv3,
        int64_t sb1, int64_t sb2, int64_t sb3,
        int64_t neqk1, int64_t rq3,
        float scale, int64_t state_slot_stride, int K, const int32_t * slot_rows,
        int ingr_w, int64_t ingr_region,
        const ggml_cuda_gated_delta_net_state_src & state_src,
        const ggml_cuda_q4p_gdn_norm_epilogue * norm_epi,
        cudaStream_t stream) {
    constexpr int NW  = 4;
    constexpr int S_v = 128;
    static_assert(S_v % (NW * NC) == 0, "columns per block must divide S_v");

    const dim3 grid_dims((unsigned int) H, (unsigned int) n_seqs, (unsigned int) (S_v / (NW * NC)));
    const dim3 block_dims(32, NW, 1);
    const uint3 neqk1_magic = init_fastdiv_values(neqk1);
    const uint3 rq3_magic   = init_fastdiv_values(rq3);

    const float * norm_mul      = norm_epi ? norm_epi->mul : nullptr;
    const float * norm_gate     = norm_epi ? norm_epi->gate : nullptr;
    float *       norm_dst      = norm_epi ? norm_epi->dst : nullptr;
    const int64_t gate_s1       = norm_epi ? norm_epi->gate_stride_row : 0;
    const int64_t gate_s2       = norm_epi ? norm_epi->gate_stride_channel : 0;
    const int64_t gate_s3       = norm_epi ? norm_epi->gate_stride_sample : 0;
    const float   norm_eps      = norm_epi ? norm_epi->eps : 0.0f;
    const int     norm_cnt_slot = norm_epi ? norm_epi->cnt_slot : 0;

    const ggml_cuda_kernel_launch_params launch_params(grid_dims, block_dims, 0, stream);
    ggml_cuda_kernel_launch(
        q4p_gdnr_kernel<NC, NW, keep_rs_t, emit_ingr_t, state_t, record_ingr_t, NORM_MODE, warpsum4_t>,
        launch_params,
        q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d,
        H, n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3, sb1, sb2, sb3,
        neqk1_magic, rq3_magic, scale, state_slot_stride, K, slot_rows, ingr_w, ingr_region, state_src,
        norm_mul, norm_gate, norm_dst, gate_s1, gate_s2, gate_s3, norm_eps, norm_cnt_slot);
}

template <int NC, bool keep_rs_t, bool emit_ingr_t, typename state_t, bool record_ingr_t>
static void q4p_gdnr_launch_norm_mode(
        const float * q_d, const float * k_d, const float * v_d,
        const float * g_d, const float * b_d, const float * s_d,
        float * dst_d, void * state_d,
        int64_t H, int64_t n_tokens, int64_t n_seqs,
        int64_t sq1, int64_t sq2, int64_t sq3,
        int64_t sv1, int64_t sv2, int64_t sv3,
        int64_t sb1, int64_t sb2, int64_t sb3,
        int64_t neqk1, int64_t rq3,
        float scale, int64_t state_slot_stride, int K, const int32_t * slot_rows,
        int ingr_w, int64_t ingr_region,
        const ggml_cuda_gated_delta_net_state_src & state_src,
        const ggml_cuda_q4p_gdn_norm_epilogue * norm_epi,
        cudaStream_t stream) {
    const bool use_ws = (NC == 4 || NC == 2) && q4p_gdnr_warpsum4_env();
    if (use_ws) {
        static std::atomic<bool> ws_logged{false};
        if (!ws_logged.exchange(true, std::memory_order_relaxed)) {
            GGML_LOG_WARN("[Q4-GDN-WARPSUM4] engaged (nc=%d, %s shuffles/tok, 0-ULP)\n",
                          NC, NC == 4 ? "40->16" : "20->12");
        }
    }
    if constexpr (NC == 4 || NC == 2) {
        if (use_ws) {
            if (norm_epi == nullptr) {
                q4p_gdnr_launch_inst<NC, keep_rs_t, emit_ingr_t, state_t, record_ingr_t, 0, true>(
                    q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d,
                    H, n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3, sb1, sb2, sb3,
                    neqk1, rq3, scale, state_slot_stride, K, slot_rows, ingr_w, ingr_region, state_src, nullptr, stream);
            } else if (norm_epi->is_silu) {
                q4p_gdnr_launch_inst<NC, keep_rs_t, emit_ingr_t, state_t, record_ingr_t, 2, true>(
                    q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d,
                    H, n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3, sb1, sb2, sb3,
                    neqk1, rq3, scale, state_slot_stride, K, slot_rows, ingr_w, ingr_region, state_src, norm_epi, stream);
            } else {
                q4p_gdnr_launch_inst<NC, keep_rs_t, emit_ingr_t, state_t, record_ingr_t, 1, true>(
                    q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d,
                    H, n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3, sb1, sb2, sb3,
                    neqk1, rq3, scale, state_slot_stride, K, slot_rows, ingr_w, ingr_region, state_src, norm_epi, stream);
            }
            return;
        }
    }
    if (norm_epi == nullptr) {
        q4p_gdnr_launch_inst<NC, keep_rs_t, emit_ingr_t, state_t, record_ingr_t, 0, false>(
            q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d,
            H, n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3, sb1, sb2, sb3,
            neqk1, rq3, scale, state_slot_stride, K, slot_rows, ingr_w, ingr_region, state_src, nullptr, stream);
    } else if (norm_epi->is_silu) {
        q4p_gdnr_launch_inst<NC, keep_rs_t, emit_ingr_t, state_t, record_ingr_t, 2, false>(
            q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d,
            H, n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3, sb1, sb2, sb3,
            neqk1, rq3, scale, state_slot_stride, K, slot_rows, ingr_w, ingr_region, state_src, norm_epi, stream);
    } else {
        q4p_gdnr_launch_inst<NC, keep_rs_t, emit_ingr_t, state_t, record_ingr_t, 1, false>(
            q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d,
            H, n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3, sb1, sb2, sb3,
            neqk1, rq3, scale, state_slot_stride, K, slot_rows, ingr_w, ingr_region, state_src, norm_epi, stream);
    }
}

static void q4p_gdnr_dispatch_typed(
        ggml_type state_type, int nc, bool keep_rs, bool emit_ingr, bool record_ingr,
        const float * q_d, const float * k_d, const float * v_d,
        const float * g_d, const float * b_d, const float * s_d,
        float * dst_d, void * state_d,
        int64_t H, int64_t n_tokens, int64_t n_seqs,
        int64_t sq1, int64_t sq2, int64_t sq3,
        int64_t sv1, int64_t sv2, int64_t sv3,
        int64_t sb1, int64_t sb2, int64_t sb3,
        int64_t neqk1, int64_t rq3,
        float scale, int64_t state_slot_stride, int K, const int32_t * slot_rows,
        int ingr_w, int64_t ingr_region,
        const ggml_cuda_gated_delta_net_state_src & state_src,
        const ggml_cuda_q4p_gdn_norm_epilogue * norm_epi,
        cudaStream_t stream) {
#define Q4P_GDNR_CALL(NC_, KRS_, EMIT_, T_, REC_) \
    q4p_gdnr_launch_norm_mode<NC_, KRS_, EMIT_, T_, REC_>( \
        q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, \
        H, n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3, sb1, sb2, sb3, \
        neqk1, rq3, scale, state_slot_stride, K, slot_rows, ingr_w, ingr_region, state_src, norm_epi, stream)

    if (state_type == GGML_TYPE_F32) {
        if (emit_ingr) {
            if (nc == 4) {
                if (record_ingr) { Q4P_GDNR_CALL(4, true, true, float, true); }
                else             { Q4P_GDNR_CALL(4, true, true, float, false); }
            } else if (nc == 2) {
                if (record_ingr) { Q4P_GDNR_CALL(2, true, true, float, true); }
                else             { Q4P_GDNR_CALL(2, true, true, float, false); }
            } else {
                if (record_ingr) { Q4P_GDNR_CALL(1, true, true, float, true); }
                else             { Q4P_GDNR_CALL(1, true, true, float, false); }
            }
        } else if (keep_rs) {
            if (nc == 4)      { Q4P_GDNR_CALL(4, true,  false, float, true); }
            else if (nc == 2) { Q4P_GDNR_CALL(2, true,  false, float, true); }
            else              { Q4P_GDNR_CALL(1, true,  false, float, true); }
        } else {
            if (nc == 4)      { Q4P_GDNR_CALL(4, false, false, float, true); }
            else if (nc == 2) { Q4P_GDNR_CALL(2, false, false, float, true); }
            else              { Q4P_GDNR_CALL(1, false, false, float, true); }
        }
    } else if (state_type == GGML_TYPE_BF16) {
        if (nc == 4) {
            if (keep_rs) { Q4P_GDNR_CALL(4, true,  false, nv_bfloat16, true); }
            else         { Q4P_GDNR_CALL(4, false, false, nv_bfloat16, true); }
        } else {
            if (keep_rs) { Q4P_GDNR_CALL(1, true,  false, nv_bfloat16, true); }
            else         { Q4P_GDNR_CALL(1, false, false, nv_bfloat16, true); }
        }
    } else if (state_type == GGML_TYPE_F16) {
        if (nc == 4) {
            if (keep_rs) { Q4P_GDNR_CALL(4, true,  false, half, true); }
            else         { Q4P_GDNR_CALL(4, false, false, half, true); }
        } else {
            if (keep_rs) { Q4P_GDNR_CALL(1, true,  false, half, true); }
            else         { Q4P_GDNR_CALL(1, false, false, half, true); }
        }
    } else if (state_type == GGML_TYPE_Q8_0) {
        if (nc == 4) {
            if (keep_rs) { Q4P_GDNR_CALL(4, true,  false, block_q8_0, true); }
            else         { Q4P_GDNR_CALL(4, false, false, block_q8_0, true); }
        } else {
            if (keep_rs) { Q4P_GDNR_CALL(1, true,  false, block_q8_0, true); }
            else         { Q4P_GDNR_CALL(1, false, false, block_q8_0, true); }
        }
    } else {
        GGML_ABORT("Q4P-GDNR: unsupported state_type %s", ggml_type_name(state_type));
    }
#undef Q4P_GDNR_CALL
}

bool ggml_cuda_q4p_gdnr_try(
        ggml_type state_type,
        bool keep_rs, bool emit_ingr, bool record_ingr,
        const float * q_d, const float * k_d, const float * v_d,
        const float * g_d, const float * b_d, const float * s_d,
        float * dst_d, void * state_d,
        int64_t S_v, int64_t H, int64_t n_tokens, int64_t n_seqs,
        int64_t sq1, int64_t sq2, int64_t sq3,
        int64_t sv1, int64_t sv2, int64_t sv3,
        int64_t sb1, int64_t sb2, int64_t sb3,
        int64_t neqk1, int64_t rq3,
        float scale, int64_t state_slot_stride, int K, const int32_t * slot_rows,
        int ingr_w, int64_t ingr_region,
        const ggml_cuda_gated_delta_net_state_src & state_src_in,
        const ggml_cuda_q4p_gdn_norm_epilogue * norm_epi,
        ggml_cuda_pool * pool, cudaStream_t stream) {
    const int mode = ggml_cuda_q4p_gdnr_mode();
    ggml_cuda_gated_delta_net_state_src state_src = state_src_in;
    if (mode == 2) {
        state_src.no_final = 0; // the check compares that block too
    }
    if (mode == 0 || S_v != 128 || n_tokens < 1 || n_tokens > Q4P_GDNR_MAX_T || H < 1 || n_seqs < 1) {
        return false;
    }
    if (emit_ingr && (!keep_rs || state_type != GGML_TYPE_F32)) {
        return false;
    }
    if (state_src.prefix_n > 0 && !emit_ingr) {
        return false;
    }
    if (state_type != GGML_TYPE_F32 && state_type != GGML_TYPE_BF16 &&
            state_type != GGML_TYPE_F16 && state_type != GGML_TYPE_Q8_0) {
        return false;
    }
    if (norm_epi != nullptr) {
        if (norm_epi->cnt_slot < 0 || norm_epi->cnt_slot >= Q4P_GDNR_CNT_SLOTS ||
                H * n_seqs > Q4P_GDNR_MAX_HEADS) {
            return false;
        }
    }
    const auto & dev = ggml_cuda_info().devices[ggml_cuda_get_device()];
    if (dev.warp_size != 32 || dev.cc < GGML_CUDA_CC_AMPERE) {
        return false;
    }

    const int cols_req = q4p_gdnr_cols_env();
    const int nc = (cols_req == 4)
        ? 4
        : ((state_type == GGML_TYPE_F32 && n_tokens >= 2) ? cols_req : 1);

    static std::atomic<int> logged{-1};
    if (ggml_log_once(logged)) {
        GGML_LOG_INFO("[Q4P-GDNR] active (nc=%d, T=%lld, H=%lld, norm=%d, state=%s, mode=%s)\n",
                      nc, (long long) n_tokens, (long long) H, norm_epi != nullptr ? 1 : 0,
                      ggml_type_name(state_type), mode == 2 ? "check" : "on");
    }

    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (mode == 2 && pool != nullptr && state_type == GGML_TYPE_F32) {
        CUDA_CHECK(cudaStreamIsCapturing(stream, &cap));
    }

    if (mode == 2 && pool != nullptr && state_type == GGML_TYPE_F32 && cap == cudaStreamCaptureStatusNone) {
        // Run exact base reference first into pool scratch (s_d may alias live cache output rows).
        const int64_t n_attn  = n_seqs * n_tokens * H * S_v;
        const int64_t n_blk   = H * S_v * S_v;
        const int64_t n_state = n_seqs * n_blk;
        const bool    has_ckpt = emit_ingr && ((state_src.prefix_n > 0 && n_tokens <= K) || n_tokens > K);
        const int64_t n_slots  = !emit_ingr ? (keep_rs ? std::min<int64_t>(K, n_tokens) : 1) : 0;
        const int64_t r_state_elems = emit_ingr
            ? ingr_region + (has_ckpt ? 2 : 1) * n_state
            : n_slots * n_state;

        ggml_cuda_pool_alloc<float> r_dst(*pool, (size_t) n_attn);
        ggml_cuda_pool_alloc<float> r_state(*pool, (size_t) r_state_elems);
        CUDA_CHECK(cudaMemsetAsync(r_state.get(), 0, (size_t) r_state_elems * sizeof(float), stream));

        ggml_cuda_gated_delta_net_state_src ref_ss = state_src;
        ref_ss.final_dst      = nullptr;
        ref_ss.ckpt_dst       = nullptr;
        ref_ss.ingr_dst       = nullptr;
        ref_ss.guard_in_place = 0;
        const int64_t ref_slot_stride = emit_ingr ? (int64_t) ingr_w * H * n_seqs : n_state;

        ggml_cuda_gated_delta_net_ref_f32(
            keep_rs, emit_ingr, q_d, k_d, v_d, g_d, b_d, s_d, r_dst.get(), r_state.get(),
            H, n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3, sb1, sb2, sb3, neqk1, rq3,
            scale, ref_slot_stride, K, nullptr, ingr_w, ingr_region, ref_ss, stream, record_ingr);

        ggml_cuda_pool_alloc<float> r_norm(*pool);
        if (norm_epi != nullptr && norm_epi->ctx != nullptr && norm_epi->norm_tensor != nullptr &&
                norm_epi->weight_tensor != nullptr && norm_epi->gate_tensor != nullptr) {
            r_norm.alloc((size_t) n_attn);
            ggml_tensor tmp_x    = *norm_epi->norm_tensor->src[0];
            tmp_x.data           = r_dst.get();
            ggml_tensor tmp_norm = *norm_epi->norm_tensor;
            tmp_norm.src[0]      = &tmp_x;
            ggml_cuda_op_rms_norm_mul_gate(*norm_epi->ctx, &tmp_norm, norm_epi->weight_tensor,
                                           norm_epi->gate_tensor, r_norm.get(), norm_epi->is_silu);
        }

        q4p_gdnr_dispatch_typed(
            state_type, nc, keep_rs, emit_ingr, record_ingr,
            q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d,
            H, n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3, sb1, sb2, sb3,
            neqk1, rq3, scale, state_slot_stride, K, slot_rows, ingr_w, ingr_region,
            state_src, norm_epi, stream);

        auto launch_trap = [&](const uint32_t * a, const uint32_t * b, int64_t n, int tag) {
            if (n <= 0) {
                return;
            }
            const int blocks = (int) std::min<int64_t>((n + 255) / 256, 2048);
            q4p_gdnr_bit_trap_u32<<<blocks, 256, 0, stream>>>(a, b, n, tag);
            CUDA_CHECK(cudaGetLastError());
        };

        if (norm_epi != nullptr && r_norm.get() != nullptr) {
            launch_trap((const uint32_t *) norm_epi->dst, (const uint32_t *) r_norm.get(), n_attn, 1);
            if (norm_epi->dst != dst_d) {
                launch_trap((const uint32_t *) dst_d, (const uint32_t *) r_dst.get(), n_attn, 2);
            }
        } else {
            launch_trap((const uint32_t *) dst_d, (const uint32_t *) r_dst.get(), n_attn, 2);
        }

        const float * state_f = (const float *) state_d;
        if (emit_ingr) {
            bool conflict = false;
            if (state_src.guard_in_place) {
                std::vector<int32_t> h_rows((size_t) n_seqs);
                CUDA_CHECK(cudaMemcpyAsync(h_rows.data(), state_src.rows, h_rows.size() * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
                CUDA_CHECK(cudaStreamSynchronize(stream));
                conflict = q4p_gdnr_host_rows_conflict(s_d, state_src, h_rows, n_seqs, n_blk);
            }
            if (record_ingr) {
                const int64_t sl_beg = std::max<int64_t>(0, (int64_t) K - n_tokens);
                for (int64_t sl = sl_beg; sl < K; ++sl) {
                    for (int64_t sq = 0; sq < n_seqs; ++sq) {
                        const float * real_ingr = state_src.ingr_dst
                            ? state_src.ingr_dst + (sq * K + sl) * ingr_w * H
                            : state_f + sq * H * ingr_w + sl * state_slot_stride;
                        const float * ref_ingr = r_state.get() + sq * H * ingr_w + sl * ref_slot_stride;
                        launch_trap((const uint32_t *) real_ingr, (const uint32_t *) ref_ingr, H * ingr_w, 3);
                    }
                }
            }
            if (slot_rows != nullptr) {
                std::vector<int32_t> h_fin_rows((size_t) n_seqs);
                CUDA_CHECK(cudaMemcpyAsync(h_fin_rows.data(), slot_rows, h_fin_rows.size() * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
                CUDA_CHECK(cudaStreamSynchronize(stream));
                for (int64_t sq = 0; sq < n_seqs; ++sq) {
                    const float * fin_real = state_f + (int64_t) h_fin_rows[(size_t) sq] * n_blk;
                    launch_trap((const uint32_t *) fin_real, (const uint32_t *) (r_state.get() + ingr_region + sq * n_blk), n_blk, 4);
                }
            } else {
                const float * fin_real = (!conflict && state_src.final_dst) ? state_src.final_dst : (state_f + ingr_region);
                launch_trap((const uint32_t *) fin_real, (const uint32_t *) (r_state.get() + ingr_region), n_state, 4);
            }
            if (has_ckpt) {
                const float * ckp_real = (!conflict && state_src.ckpt_dst) ? state_src.ckpt_dst : (state_f + ingr_region + n_state);
                launch_trap((const uint32_t *) ckp_real, (const uint32_t *) (r_state.get() + ingr_region + n_state), n_state, 5);
            }
        } else {
            std::vector<int32_t> h_rows;
            if (keep_rs && slot_rows != nullptr) {
                h_rows.resize((size_t) (n_slots * n_seqs));
                CUDA_CHECK(cudaMemcpyAsync(h_rows.data(), slot_rows, h_rows.size() * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
                CUDA_CHECK(cudaStreamSynchronize(stream));
            }
            for (int64_t sl = 0; sl < n_slots; ++sl) {
                for (int64_t sq = 0; sq < n_seqs; ++sq) {
                    const int64_t e_real = !keep_rs ? sq * n_blk
                        : (slot_rows == nullptr ? sq * n_blk + sl * state_slot_stride
                                                : (int64_t) h_rows[(size_t) (sl * n_seqs + sq)] * n_blk);
                    const int64_t e_ref = sl * n_state + sq * n_blk;
                    launch_trap((const uint32_t *) (state_f + e_real), (const uint32_t *) (r_state.get() + e_ref), n_blk, 6);
                }
            }
        }
    } else {
        q4p_gdnr_dispatch_typed(
            state_type, nc, keep_rs, emit_ingr, record_ingr,
            q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d,
            H, n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3, sb1, sb2, sb3,
            neqk1, rq3, scale, state_slot_stride, K, slot_rows, ingr_w, ingr_region,
            state_src, norm_epi, stream);
    }

    g_q4p_gdnr_count.fetch_add(1, std::memory_order_relaxed);
    if (norm_epi != nullptr) {
        g_q4p_gdnr_norm_count.fetch_add(1, std::memory_order_relaxed);
    }
    return true;
}

// ============================================================================
// Graph matcher & alloc-dep registration for fused GDN + Gated-RMS-Norm (T = 1..8)
// ============================================================================

static bool q4p_gdnr_tensor_span(const ggml_tensor * t, uintptr_t & begin, uintptr_t & end) {
    if (t == nullptr || t->data == nullptr) {
        return false;
    }
    size_t span = ggml_type_size(t->type);
    const int64_t blck = ggml_blck_size(t->type);
    for (int d = 0; d < GGML_MAX_DIMS; ++d) {
        if (t->ne[d] < 1) {
            return false;
        }
        const int64_t nd = (d == 0 && blck > 1) ? ((t->ne[d] + blck - 1) / blck) : t->ne[d];
        if (t->nb[d] != 0 && (uint64_t) (nd - 1) > (SIZE_MAX - span) / t->nb[d]) {
            return false;
        }
        span += (size_t) (nd - 1) * t->nb[d];
    }
    if (t->buffer != nullptr && t->view_src == nullptr) {
        span = std::max(span, ggml_backend_buft_get_alloc_size(ggml_backend_buffer_get_type(t->buffer), t));
    }
    begin = (uintptr_t) t->data;
    if (span > UINTPTR_MAX - begin) {
        return false;
    }
    end = begin + span;
    return true;
}

static bool q4p_gdnr_overlap(const ggml_tensor * a, const ggml_tensor * b) {
    uintptr_t a0 = 0, a1 = 0, b0 = 0, b1 = 0;
    if (!q4p_gdnr_tensor_span(a, a0, a1) || !q4p_gdnr_tensor_span(b, b0, b1)) {
        return true; // fail closed
    }
    return a0 < b1 && b0 < a1;
}

static bool q4p_gdnr_overlap_range(const ggml_tensor * a, const void * ptr, size_t bytes) {
    uintptr_t a0 = 0, a1 = 0;
    if (ptr == nullptr || bytes == 0) {
        return false;
    }
    if (!q4p_gdnr_tensor_span(a, a0, a1)) {
        return true;
    }
    const uintptr_t b0 = (uintptr_t) ptr;
    if (bytes > UINTPTR_MAX - b0) {
        return true;
    }
    const uintptr_t b1 = b0 + bytes;
    return a0 < b1 && b0 < a1;
}

static int32_t q4p_gdnr_use_count(const ggml_cgraph * cgraph, const ggml_tensor * t) {
    if (cgraph == nullptr || cgraph->use_counts == nullptr || t == nullptr) {
        return -1;
    }
    const size_t pos = ggml_hash_find(&cgraph->visited_hash_set, t);
    if (pos == GGML_HASHSET_FULL || !ggml_bitset_get(cgraph->visited_hash_set.used, pos)) {
        return -1;
    }
    return cgraph->use_counts[pos];
}

struct q4p_gdnr_norm_match {
    int                 norm_idx = -1;
    int                 out_idx  = -1;
    const ggml_tensor * output   = nullptr;
    const ggml_tensor * norm     = nullptr;
    const ggml_tensor * w        = nullptr;
    const ggml_tensor * gate     = nullptr;
    const ggml_tensor * out      = nullptr;
    float               eps      = 0.0f;
    bool                is_silu  = false;
};

static bool q4p_gdnr_match_norm_structural(
        const ggml_cgraph * cgraph,
        int gdn_idx,
        int after_cache_idx,
        q4p_gdnr_is_view_fn is_view_or_noop,
        q4p_gdnr_norm_match & m) {
    const ggml_tensor * gdn = cgraph->nodes[gdn_idx];
    if (gdn->op != GGML_OP_GATED_DELTA_NET || gdn->type != GGML_TYPE_F32 ||
            (gdn->flags & GGML_TENSOR_FLAG_OUTPUT) || ggml_gated_delta_net_get_tree_parent(gdn) != nullptr) {
        return false;
    }
    const ggml_tensor * src_v = gdn->src[2];
    const ggml_tensor * src_g = gdn->src[3];
    if (src_v == nullptr || src_g == nullptr) {
        return false;
    }
    const int64_t S_v      = src_v->ne[0];
    const int64_t H        = src_v->ne[1];
    const int64_t n_tokens = src_v->ne[2];
    const int64_t n_seqs   = src_v->ne[3];
    if (S_v != 128 || n_tokens < 1 || n_tokens > Q4P_GDNR_MAX_T ||
            H < 1 || n_seqs < 1 || H * n_seqs > Q4P_GDNR_MAX_HEADS || src_g->ne[0] != 1) {
        return false;
    }

    int j = after_cache_idx + 1;
    while (j < cgraph->n_nodes && is_view_or_noop(cgraph->nodes[j])) {
        ++j;
    }
    if (j + 3 >= cgraph->n_nodes) {
        return false;
    }

    const ggml_tensor * norm = cgraph->nodes[j];
    const ggml_tensor * mul  = cgraph->nodes[j + 1];
    const ggml_tensor * sig  = cgraph->nodes[j + 2];
    const ggml_tensor * out  = cgraph->nodes[j + 3];

    if (norm->op != GGML_OP_RMS_NORM || mul->op != GGML_OP_MUL ||
            sig->op != GGML_OP_UNARY || out->op != GGML_OP_MUL) {
        return false;
    }
    const ggml_unary_op gate_op = ggml_get_unary_op(sig);
    if (gate_op != GGML_UNARY_OP_SILU && gate_op != GGML_UNARY_OP_SIGMOID) {
        return false;
    }
    const ggml_tensor * output = norm->src[0];
    if (output == nullptr || output->view_src != gdn || output->view_offs != 0 ||
            output->type != GGML_TYPE_F32 || !ggml_is_contiguous(output) ||
            output->ne[0] != S_v || output->ne[1] != H || output->ne[2] != n_tokens || output->ne[3] != n_seqs) {
        return false;
    }
    if (mul->src[0] != norm && mul->src[1] != norm) {
        return false;
    }
    const ggml_tensor * w    = mul->src[0] == norm ? mul->src[1] : mul->src[0];
    const ggml_tensor * gate = sig->src[0];
    if (!((out->src[0] == mul && out->src[1] == sig) || (out->src[0] == sig && out->src[1] == mul))) {
        return false;
    }
    if (w == nullptr || gate == nullptr ||
            w->type != GGML_TYPE_F32 || gate->type != GGML_TYPE_F32 ||
            norm->type != GGML_TYPE_F32 || mul->type != GGML_TYPE_F32 ||
            sig->type != GGML_TYPE_F32 || out->type != GGML_TYPE_F32 ||
            gate->nb[0] != sizeof(float) || !ggml_is_contiguous(w) ||
            w->ne[0] != S_v || ggml_nrows(w) != 1 ||
            !ggml_are_same_shape(output, gate) || !ggml_are_same_shape(output, mul) ||
            !ggml_are_same_shape(output, out) || !ggml_is_contiguous(out) || !ggml_is_contiguous(sig) ||
            !ggml_cuda_rms_norm_mul_gate_supported(norm)) {
        return false;
    }

    float eps = 0.0f;
    std::memcpy(&eps, norm->op_params, sizeof(float));
    if (!std::isfinite(eps) || eps < 0.0f) {
        return false;
    }

    if (!ggml_can_fuse_subgraph(cgraph, j, { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_UNARY, GGML_OP_MUL }, { j + 3 })) {
        return false;
    }

    m.norm_idx = j;
    m.out_idx  = j + 3;
    m.output   = output;
    m.norm     = norm;
    m.w        = w;
    m.gate     = gate;
    m.out      = out;
    m.eps      = eps;
    m.is_silu  = (gate_op == GGML_UNARY_OP_SILU);
    return true;
}

static bool q4p_gdnr_no_gated_norm_env() {
    static const bool off = [] {
        const char * e = std::getenv("GGML_CUDA_NO_GATED_NORM_FUSE");
        return e != nullptr && std::atoi(e) != 0;
    }();
    return off;
}

int ggml_cuda_try_fuse_q4p_gdnr(
        ggml_backend_cuda_context & ctx,
        const ggml_cgraph * cgraph,
        int node_idx,
        int cache_skip,
        const ggml_cuda_gated_delta_net_fused_cache * fused_cache,
        q4p_gdnr_is_view_fn is_view_or_noop,
        q4p_gdnr_is_local_fn is_local) {
    if (ggml_cuda_q4p_gdnr_mode() == 0 || q4p_gdnr_no_gated_norm_env() ||
            !ctx.stream_context().concurrent_events.empty()) {
        return -1;
    }
    const auto & dev = ggml_cuda_info().devices[ctx.device];
    if (dev.warp_size != 32 || dev.cc < GGML_CUDA_CC_AMPERE) {
        return -1;
    }

    ggml_tensor * gdn = cgraph->nodes[node_idx];
    const int after_cache_idx = cache_skip > 0 ? (node_idx + cache_skip) : node_idx;
    q4p_gdnr_norm_match m;
    if (!q4p_gdnr_match_norm_structural(cgraph, node_idx, after_cache_idx, is_view_or_noop, m)) {
        return -1;
    }

    const int emit_mode = ggml_get_op_params_i32(gdn, 1);
    const ggml_type state_type = (cache_skip > 0 && fused_cache != nullptr) ? fused_cache->type : GGML_TYPE_F32;
    if (emit_mode != 0 && state_type != GGML_TYPE_F32) {
        return -1;
    }
    if (state_type != GGML_TYPE_F32 && state_type != GGML_TYPE_BF16 &&
            state_type != GGML_TYPE_F16 && state_type != GGML_TYPE_Q8_0) {
        return -1;
    }

    // Locality check on all tensors read or written by the fused kernel.
    if (!is_local(ctx, gdn) || !is_local(ctx, m.w) || !is_local(ctx, m.gate) || !is_local(ctx, m.out)) {
        return -1;
    }
    for (int si = 0; si < 6; ++si) {
        if (gdn->src[si] == nullptr || !is_local(ctx, gdn->src[si])) {
            return -1;
        }
    }
    const int n_prefix = ggml_get_op_params_i32(gdn, 2);
    if (n_prefix > 0) {
        if (gdn->src[6] == nullptr || gdn->src[7] == nullptr ||
                !is_local(ctx, gdn->src[6]) || !is_local(ctx, gdn->src[7])) {
            return -1;
        }
    }

    // Alias / overlap safety: m.out must not clobber any input, state cache, or index buffer.
    // Exact in-place alias (m.out->data == gdn->data, or m.out->data == m.gate->data on contiguous gate) is race-free
    // only when no other node reads gdn's attn_out region after this fusion.
    if (q4p_gdnr_overlap(m.out, m.w)) {
        return -1;
    }
    if (q4p_gdnr_overlap(m.out, m.gate) && !(m.out->data == m.gate->data && ggml_is_contiguous(m.gate))) {
        return -1;
    }
    if (q4p_gdnr_overlap(m.out, gdn)) {
        if (m.out->data != gdn->data) {
            return -1;
        }
        const int32_t out_uses = q4p_gdnr_use_count(cgraph, m.output);
        const int32_t gdn_uses = q4p_gdnr_use_count(cgraph, gdn);
        const int32_t expected_gdn_uses = 1 + (cache_skip > 0 ? ((fused_cache != nullptr && fused_cache->ingr_dst != nullptr) ? 2 : 1) : 0);
        if (out_uses != 1 || gdn_uses != expected_gdn_uses) {
            return -1;
        }
    }
    for (int si = 0; si < 6; ++si) {
        if (q4p_gdnr_overlap(m.out, gdn->src[si])) {
            return -1;
        }
    }
    if (n_prefix > 0) {
        if (q4p_gdnr_overlap(m.out, gdn->src[6]) || q4p_gdnr_overlap(m.out, gdn->src[7])) {
            return -1;
        }
    }
    if (cache_skip > 0) {
        for (int k = 1; k <= cache_skip; ++k) {
            const ggml_tensor * cpy = cgraph->nodes[node_idx + k];
            if (cpy->op == GGML_OP_SET_ROWS) {
                if (q4p_gdnr_overlap(m.out, cpy) || q4p_gdnr_overlap(m.out, cpy->src[1])) {
                    return -1;
                }
            } else if (cpy->op == GGML_OP_CPY) {
                if (q4p_gdnr_overlap(m.out, cpy->src[1])) {
                    return -1;
                }
            }
        }
    }
    for (const auto & e : ctx.gdn_state_reads) {
        if (e.gdn == gdn) {
            const int64_t n_seqs = gdn->src[2]->ne[3];
            if (q4p_gdnr_overlap_range(m.out, e.rows, (size_t) n_seqs * sizeof(int32_t))) {
                return -1;
            }
            break;
        }
    }
    if (gdn->src[8] != nullptr && q4p_gdnr_overlap(m.out, gdn->src[8])) {
        return -1;
    }
    if (gdn->src[9] != nullptr && q4p_gdnr_overlap(m.out, gdn->src[9])) {
        return -1;
    }

    const int cnt_slot = ggml_cuda_q4p_gdnr_cnt_slot(ctx);
    if (cnt_slot < 0) {
        return -1;
    }

    ggml_cuda_q4p_gdn_norm_epilogue norm_epi;
    norm_epi.mul                 = (const float *) m.w->data;
    norm_epi.gate                = (const float *) m.gate->data;
    norm_epi.dst                 = (float *) m.out->data;
    norm_epi.gate_stride_row     = (int64_t) (m.gate->nb[1] / sizeof(float));
    norm_epi.gate_stride_channel = (int64_t) (m.gate->nb[2] / sizeof(float));
    norm_epi.gate_stride_sample  = (int64_t) (m.gate->nb[3] / sizeof(float));
    norm_epi.eps                 = m.eps;
    norm_epi.is_silu             = m.is_silu;
    norm_epi.cnt_slot            = cnt_slot;
    norm_epi.ctx                 = &ctx;
    norm_epi.norm_tensor         = m.norm;
    norm_epi.weight_tensor       = m.w;
    norm_epi.gate_tensor         = m.gate;

    ggml_cuda_op_gated_delta_net_with_norm(
        ctx, gdn, (cache_skip > 0 ? fused_cache : nullptr), &norm_epi);

    return m.out_idx - node_idx;
}

void ggml_cuda_q4p_gdnr_add_alloc_deps(
        const ggml_cgraph * cgraph,
        void * user_data,
        q4p_gdnr_add_alloc_dep_fn add_alloc_dep,
        q4p_gdnr_is_view_fn is_view_or_noop) {
    if (ggml_cuda_q4p_gdnr_mode() == 0 || q4p_gdnr_no_gated_norm_env() || add_alloc_dep == nullptr) {
        return;
    }
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        const ggml_tensor * gdn = cgraph->nodes[i];
        if (gdn->op != GGML_OP_GATED_DELTA_NET || gdn->src[2] == nullptr) {
            continue;
        }
        // Strict O(1) prefill fast-reject: never add alloc deps at T > 8.
        const int64_t n_tokens = gdn->src[2]->ne[2];
        if (n_tokens < 1 || n_tokens > Q4P_GDNR_MAX_T) {
            continue;
        }

        // Check whether one or two cache SET_ROWS / CPY ops immediately follow gdn (past views/no-ops).
        int after_cache = i;
        const ggml_tensor * cache_ops[2] = { nullptr, nullptr };
        int n_cache_ops = 0;
        for (int j = i + 1; j < cgraph->n_nodes; ++j) {
            const ggml_tensor * n = cgraph->nodes[j];
            if (is_view_or_noop(n)) {
                continue;
            }
            if ((n->op == GGML_OP_SET_ROWS || n->op == GGML_OP_CPY) && (n->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
                    n_cache_ops < 2) {
                const ggml_tensor * src = n->src[0];
                if (src != nullptr && src->op == GGML_OP_VIEW && src->view_src == gdn) {
                    after_cache = j;
                    cache_ops[n_cache_ops++] = n;
                    continue;
                }
            }
            break;
        }

        q4p_gdnr_norm_match m;
        if (!q4p_gdnr_match_norm_structural(cgraph, i, after_cache, is_view_or_noop, m)) {
            continue;
        }

        // Keep gdn (attn_out scratch + tail), its inputs, weight, gate, and slot_rows alive until m.out
        // so ggml-alloc never aliases m.out onto any buffer still live during the fused kernel.
        add_alloc_dep(user_data, const_cast<ggml_tensor *>(gdn), const_cast<ggml_tensor *>(m.out));
        for (int si = 0; si < 6; ++si) {
            if (gdn->src[si] != nullptr && gdn->src[si]->data == nullptr) {
                add_alloc_dep(user_data, const_cast<ggml_tensor *>(gdn->src[si]), const_cast<ggml_tensor *>(m.out));
            }
        }
        if (ggml_get_op_params_i32(gdn, 2) > 0) {
            if (gdn->src[6] != nullptr && gdn->src[6]->data == nullptr) {
                add_alloc_dep(user_data, const_cast<ggml_tensor *>(gdn->src[6]), const_cast<ggml_tensor *>(m.out));
            }
            if (gdn->src[7] != nullptr && gdn->src[7]->data == nullptr) {
                add_alloc_dep(user_data, const_cast<ggml_tensor *>(gdn->src[7]), const_cast<ggml_tensor *>(m.out));
            }
        }
        for (int k = 0; k < n_cache_ops; ++k) {
            const ggml_tensor * cache_op = cache_ops[k];
            if (cache_op != nullptr && cache_op->op == GGML_OP_SET_ROWS &&
                    cache_op->src[1] != nullptr && cache_op->src[1]->data == nullptr) {
                add_alloc_dep(user_data, const_cast<ggml_tensor *>(cache_op->src[1]), const_cast<ggml_tensor *>(m.out));
            }
        }
        if (m.w->data == nullptr) {
            add_alloc_dep(user_data, const_cast<ggml_tensor *>(m.w), const_cast<ggml_tensor *>(m.out));
        }
        if (m.gate->data == nullptr) {
            add_alloc_dep(user_data, const_cast<ggml_tensor *>(m.gate), const_cast<ggml_tensor *>(m.out));
        }

        i = m.out_idx;
    }
}
