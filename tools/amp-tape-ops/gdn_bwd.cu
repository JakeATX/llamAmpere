#include "amp_tape_ops.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>

namespace amp_tape_ops {

namespace {

constexpr int kGdnThreads    = 256;
constexpr int kGdnWarps      = kGdnThreads / 32; // 8
constexpr size_t kAlignBytes = 256;
constexpr size_t kSbarSmemCapBytes = 96u * 1024u; // Global fallback when S_bar > 96 KiB

static inline size_t align_up(size_t x, size_t a = kAlignBytes) {
    return (x + a - 1u) & ~(a - 1u);
}

static inline bool checked_mul(size_t a, size_t b, size_t * out) {
    if (a == 0u || b == 0u) {
        *out = 0u;
        return true;
    }
    if (a > std::numeric_limits<size_t>::max() / b) {
        return false;
    }
    *out = a * b;
    return true;
}

static inline bool checked_add_aligned(size_t cur, size_t add, size_t * out) {
    const size_t a = align_up(add);
    if (a < add) return false;
    if (cur > std::numeric_limits<size_t>::max() - a) return false;
    *out = cur + a;
    return true;
}

__device__ __forceinline__ float gdn_decay_f32(float g_val) {
    const float gc = fminf(fmaxf(g_val, -60.0f), 20.0f);
    return expf(gc);
}

__device__ __forceinline__ float warp_reduce_sum_f32(float x) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        x += __shfl_xor_sync(0xffffffffu, x, offset);
    }
    return x;
}

__device__ __forceinline__ double warp_reduce_sum_f64(double x) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        x += __shfl_xor_sync(0xffffffffu, x, offset);
    }
    return x;
}

static bool get_device_smem_and_cc(int device, int * out_max_smem_optin, int * out_cc_major, int * out_cc_minor) {
    constexpr int kMaxDevs = 16;
    static std::atomic<int> s_cached[kMaxDevs];
    static int s_max_smem[kMaxDevs] = {};
    static int s_cc_maj[kMaxDevs] = {};
    static int s_cc_min[kMaxDevs] = {};

    if (device < 0) {
        if (cudaGetDevice(&device) != cudaSuccess) return false;
    }
    if (device >= 0 && device < kMaxDevs && s_cached[device].load(std::memory_order_acquire)) {
        if (out_max_smem_optin) *out_max_smem_optin = s_max_smem[device];
        if (out_cc_major)       *out_cc_major       = s_cc_maj[device];
        if (out_cc_minor)       *out_cc_minor       = s_cc_min[device];
        return true;
    }

    int max_smem = 0, maj = 0, min = 0;
    if (cudaDeviceGetAttribute(&max_smem, cudaDevAttrMaxSharedMemoryPerBlockOptin, device) != cudaSuccess) return false;
    if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, device) != cudaSuccess) return false;
    if (cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, device) != cudaSuccess) return false;

    if (device >= 0 && device < kMaxDevs) {
        s_max_smem[device] = max_smem;
        s_cc_maj[device]   = maj;
        s_cc_min[device]   = min;
        s_cached[device].store(1, std::memory_order_release);
    }
    if (out_max_smem_optin) *out_max_smem_optin = max_smem;
    if (out_cc_major)       *out_cc_major       = maj;
    if (out_cc_minor)       *out_cc_minor       = min;
    return true;
}

static size_t gdn_aux_smem_bytes(int64_t S_v) {
    // Layout: double s_dg_red[8], float s_dbeta_red[8],
    //         float s_q/s_k/s_v_or_dy/s_decay/s_diff/s_del [6 * S_v],
    //         float s_col_red [8 * S_v].
    const size_t d_bytes = (size_t) kGdnWarps * sizeof(double);
    const size_t f_bytes = ((size_t) kGdnWarps + (size_t) (6 + kGdnWarps) * (size_t) S_v) * sizeof(float);
    return align_up(d_bytes + f_bytes, 16u);
}

static bool gdn_should_use_smem_sbar(int64_t S_v, int device, size_t * out_total_smem) {
    int max_optin = 0;
    if (!get_device_smem_and_cc(device, &max_optin, nullptr, nullptr)) return false;
    const size_t aux_b  = gdn_aux_smem_bytes(S_v);
    const size_t sbar_b = (size_t) S_v * (size_t) S_v * sizeof(float);
    const bool use_smem = (sbar_b <= kSbarSmemCapBytes) && (aux_b + sbar_b <= (size_t) max_optin);
    if (out_total_smem) {
        *out_total_smem = use_smem ? (aux_b + sbar_b) : aux_b;
    }
    return use_smem;
}

struct GdnWorkspaceLayout {
    size_t ckpt_off;       // n_tasks * n_ckpt * ss floats
    size_t chunk_off;      // n_tasks * chunk_slots * ss floats (chunk_slots = C)
    size_t diff_off;       // n_tasks * C * S_v floats
    size_t del_off;        // n_tasks * C * S_v floats
    size_t dM_off;         // n_tasks * ss floats (only if !use_smem_sbar)
    size_t gq_part_off;    // n_tasks * T * S_v floats (only if share_q)
    size_t gk_part_off;    // n_tasks * T * S_v floats (only if share_k)
    size_t total_bytes;
    int64_t n_ckpt;
    bool use_smem_sbar;
    bool share_q;
    bool share_k;
    size_t total_smem_bytes;
};

static bool compute_gdn_workspace_layout(
        int64_t S_v, int64_t H, int64_t H_q, int64_t H_k,
        int64_t T, int64_t B, int64_t B_q, int64_t B_k, int64_t G_d,
        int ckpt_stride,
        int device,
        GdnWorkspaceLayout * out) {
    if (!out) return false;
    if (S_v <= 0 || S_v > 256 || H <= 0 || H_q <= 0 || H_k <= 0 || T <= 0 ||
        B <= 0 || B_q <= 0 || B_k <= 0 || (G_d != 1 && G_d != S_v)) {
        return false;
    }
    if ((H % H_q) != 0 || (H % H_k) != 0 || (B % B_q) != 0 || (B % B_k) != 0) {
        return false;
    }
    if (ckpt_stride <= 0) {
        ckpt_stride = amp_gdn_bwd_default_ckpt_stride(device);
    }
    if (ckpt_stride <= 0) return false;

    const int64_t C = std::min<int64_t>(T, (int64_t) ckpt_stride);
    const int64_t n_ckpt = (T + C - 1) / C;

    size_t n_tasks = 0, ss = 0, tmp = 0, bytes = 0;
    if (!checked_mul((size_t) B, (size_t) H, &n_tasks)) return false;
    if (!checked_mul((size_t) S_v, (size_t) S_v, &ss)) return false;

    GdnWorkspaceLayout lay{};
    lay.n_ckpt = n_ckpt;
    lay.share_q = (H_q < H || B_q < B);
    lay.share_k = (H_k < H || B_k < B);
    lay.use_smem_sbar = gdn_should_use_smem_sbar(S_v, device, &lay.total_smem_bytes);

    size_t cur = 0;

    // 1. Checkpoint buffer: n_tasks * n_ckpt * ss floats
    lay.ckpt_off = cur;
    if (!checked_mul(n_tasks, (size_t) n_ckpt, &tmp) ||
        !checked_mul(tmp, ss, &tmp) ||
        !checked_mul(tmp, sizeof(float), &bytes) ||
        !checked_add_aligned(cur, bytes, &cur)) {
        return false;
    }

    // 2. Chunk state buffer: n_tasks * C * ss floats
    //    (For Pass 1 ping-pong when C > 1 we use slots 0 and 1; for Pass 2 replay we use slots 0..C-1.)
    lay.chunk_off = cur;
    if (!checked_mul(n_tasks, (size_t) C, &tmp) ||
        !checked_mul(tmp, ss, &tmp) ||
        !checked_mul(tmp, sizeof(float), &bytes) ||
        !checked_add_aligned(cur, bytes, &cur)) {
        return false;
    }

    // 3. Per-chunk diff and del buffers: n_tasks * C * S_v floats each
    size_t dd_bytes = 0;
    if (!checked_mul(n_tasks, (size_t) C, &tmp) ||
        !checked_mul(tmp, (size_t) S_v, &tmp) ||
        !checked_mul(tmp, sizeof(float), &dd_bytes)) {
        return false;
    }
    lay.diff_off = cur;
    if (!checked_add_aligned(cur, dd_bytes, &cur)) return false;
    lay.del_off = cur;
    if (!checked_add_aligned(cur, dd_bytes, &cur)) return false;

    // 4. Optional global S_bar fallback buffer: n_tasks * ss floats
    lay.dM_off = cur;
    if (!lay.use_smem_sbar) {
        if (!checked_mul(n_tasks, ss, &tmp) ||
            !checked_mul(tmp, sizeof(float), &bytes) ||
            !checked_add_aligned(cur, bytes, &cur)) {
            return false;
        }
    }

    // 5. Optional deterministic per-(b, h) partial buffers for broadcast q / k
    size_t qk_part_bytes = 0;
    if (lay.share_q || lay.share_k) {
        if (!checked_mul(n_tasks, (size_t) T, &tmp) ||
            !checked_mul(tmp, (size_t) S_v, &tmp) ||
            !checked_mul(tmp, sizeof(float), &qk_part_bytes)) {
            return false;
        }
    }
    lay.gq_part_off = cur;
    if (lay.share_q) {
        if (!checked_add_aligned(cur, qk_part_bytes, &cur)) return false;
    }
    lay.gk_part_off = cur;
    if (lay.share_k) {
        if (!checked_add_aligned(cur, qk_part_bytes, &cur)) return false;
    }

    lay.total_bytes = cur;
    *out = lay;
    return true;
}

// Performs one exact GDN forward step from M_prev -> M_cur and records diff_t, del_t.
// Caller must have filled s_k, s_v, s_decay and synchronized threads before calling.
template <int MAX_I, bool KDA>
__device__ __forceinline__ void gdn_fwd_step_rowwise(
        const float * __restrict__ M_prev,
        float * __restrict__ M_cur,
        const float * __restrict__ s_k,
        const float * __restrict__ s_v,
        const float * __restrict__ s_decay,
        float * __restrict__ diff_t,
        float * __restrict__ del_t,
        float beta_t,
        int64_t S_v,
        int wid,
        int lane) {
    const float a_scalar = KDA ? 0.0f : s_decay[0];

    for (int64_t j = wid; j < S_v; j += kGdnWarps) {
        const size_t row_off = (size_t) j * (size_t) S_v;
        const float * mp = M_prev + row_off;
        float * mc = M_cur + row_off;

        float mt_reg[MAX_I];
        float pred = 0.0f;
#pragma unroll
        for (int c = 0; c < MAX_I; ++c) {
            const int64_t i = (int64_t) c * 32 + lane;
            if (i < S_v) {
                const float a = KDA ? s_decay[i] : a_scalar;
                const float mt = mp[i] * a;
                mt_reg[c] = mt;
                pred += mt * s_k[i];
            }
        }
        pred = warp_reduce_sum_f32(pred);

        const float diff = s_v[j] - pred;
        const float del  = diff * beta_t;
        if (lane == 0) {
            if (diff_t) diff_t[j] = diff;
            if (del_t)  del_t[j]  = del;
        }

#pragma unroll
        for (int c = 0; c < MAX_I; ++c) {
            const int64_t i = (int64_t) c * 32 + lane;
            if (i < S_v) {
                mc[i] = mt_reg[c] + del * s_k[i];
            }
        }
    }
}

template <int MAX_I, bool KDA, bool USE_SMEM_SBAR>
__global__ __launch_bounds__(kGdnThreads)
void gdn_bwd_kernel(
        const float * __restrict__ q,
        const float * __restrict__ k,
        const float * __restrict__ v,
        const float * __restrict__ g,
        const float * __restrict__ beta,
        const float * __restrict__ state_init,
        const float * __restrict__ g_attn_out,
        float * __restrict__ gq_dst,
        float * __restrict__ gk_dst,
        float * __restrict__ gv_out,
        float * __restrict__ gg_out,
        float * __restrict__ gbeta_out,
        float * __restrict__ gstate_out,
        float * __restrict__ ckpt_base,
        float * __restrict__ chunk_base,
        float * __restrict__ diff_base,
        float * __restrict__ del_base,
        float * __restrict__ dM_global_base,
        int64_t S_v,
        int64_t H,
        int64_t H_q,
        int64_t H_k,
        int64_t T,
        int64_t B,
        int64_t B_q,
        int64_t B_k,
        int64_t G_d,
        int64_t C,
        int64_t n_ckpt,
        int share_q,
        int share_k) {
    extern __shared__ char smem_raw[];

    double * s_dg_red    = reinterpret_cast<double *>(smem_raw);
    float  * s_ptr       = reinterpret_cast<float *>(s_dg_red + kGdnWarps);
    float  * s_dbeta_red = s_ptr; s_ptr += kGdnWarps;
    float  * s_q         = s_ptr; s_ptr += S_v;
    float  * s_k         = s_ptr; s_ptr += S_v;
    float  * s_v_dy      = s_ptr; s_ptr += S_v; // s_v in forward, s_dy in backward
    float  * s_decay     = s_ptr; s_ptr += S_v;
    float  * s_diff      = s_ptr; s_ptr += S_v;
    float  * s_del       = s_ptr; s_ptr += S_v;
    float  * s_col_red   = s_ptr; s_ptr += kGdnWarps * S_v;

    const int64_t ir   = (int64_t) blockIdx.x;
    const int64_t h    = ir % H;
    const int64_t b    = ir / H;
    const int64_t iq1  = h % H_q;
    const int64_t ik1  = h % H_k;
    const int64_t rq3  = B / B_q;
    const int64_t rk3  = B / B_k;
    const int64_t iq3  = b / rq3;
    const int64_t ik3  = b / rk3;

    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;

    const size_t ss     = (size_t) S_v * (size_t) S_v;
    const float  scale  = 1.0f / sqrtf((float) S_v);

    float * s_bar = USE_SMEM_SBAR ? s_ptr : (dM_global_base + (size_t) ir * ss);
    float * ckpt_h  = ckpt_base  + (size_t) ir * (size_t) n_ckpt * ss;
    float * chunk_h = chunk_base + (size_t) ir * (size_t) C * ss;
    float * diff_h  = diff_base  + (size_t) ir * (size_t) C * (size_t) S_v;
    float * del_h   = del_base   + (size_t) ir * (size_t) C * (size_t) S_v;

    // -------------------------------------------------------------------------
    // Pass 1: Forward state checkpointing (store M every C steps).
    //         Only runs up to t = (n_ckpt - 1) * C - 1 (last checkpoint start).
    // -------------------------------------------------------------------------
    if (state_init) {
        const float * si = state_init + (size_t) ir * ss;
        for (size_t idx = (size_t) tid; idx < ss; idx += (size_t) kGdnThreads) {
            ckpt_h[idx] = si[idx];
        }
    } else {
        for (size_t idx = (size_t) tid; idx < ss; idx += (size_t) kGdnThreads) {
            ckpt_h[idx] = 0.0f;
        }
    }
    __syncthreads();

    const int64_t pass1_end = (n_ckpt - 1) * C;
    for (int64_t t = 0; t < pass1_end; ++t) {
        const float * k_t = k + (size_t) (((ik3 * T + t) * H_k + ik1) * S_v);
        const float * v_t = v + (size_t) (((b   * T + t) * H   + h  ) * S_v);
        const float * g_t = g + (size_t) (((b   * T + t) * H   + h  ) * G_d);
        const float beta_t = beta[(size_t) ((b * T + t) * H + h)];

        if (tid < S_v) {
            s_k[tid]    = k_t[tid];
            s_v_dy[tid] = v_t[tid];
            if (KDA) {
                s_decay[tid] = gdn_decay_f32(g_t[tid]);
            }
        }
        if (!KDA && tid == 0) {
            s_decay[0] = gdn_decay_f32(g_t[0]);
        }
        __syncthreads();

        const float * M_prev = ((t % C) == 0)
            ? (ckpt_h + (size_t) (t / C) * ss)
            : (chunk_h + (size_t) (t & 1) * ss);
        float * M_cur = (((t + 1) % C) == 0)
            ? (ckpt_h + (size_t) ((t + 1) / C) * ss)
            : (chunk_h + (size_t) ((t + 1) & 1) * ss);

        gdn_fwd_step_rowwise<MAX_I, KDA>(
            M_prev, M_cur, s_k, s_v_dy, s_decay, nullptr, nullptr, beta_t, S_v, wid, lane);
        __syncthreads();
    }

    // -------------------------------------------------------------------------
    // Pass 2: Reverse-mode BPTT across chunks c = n_ckpt - 1 .. 0.
    // -------------------------------------------------------------------------
    for (size_t idx = (size_t) tid; idx < ss; idx += (size_t) kGdnThreads) {
        s_bar[idx] = 0.0f;
    }
    __syncthreads();

    for (int64_t c_idx = n_ckpt - 1; c_idx >= 0; --c_idx) {
        const int64_t t0 = c_idx * C;
        const int64_t t1 = (t0 + C < T) ? (t0 + C) : T;
        const int64_t clen = t1 - t0;
        const float * M_ckpt_c = ckpt_h + (size_t) c_idx * ss;

        // 2a. Forward replay within chunk [t0, t1), storing M[t0+1..t1], diff, del.
        for (int64_t lt = 0; lt < clen; ++lt) {
            const int64_t t = t0 + lt;
            const float * k_t = k + (size_t) (((ik3 * T + t) * H_k + ik1) * S_v);
            const float * v_t = v + (size_t) (((b   * T + t) * H   + h  ) * S_v);
            const float * g_t = g + (size_t) (((b   * T + t) * H   + h  ) * G_d);
            const float beta_t = beta[(size_t) ((b * T + t) * H + h)];

            if (tid < S_v) {
                s_k[tid]    = k_t[tid];
                s_v_dy[tid] = v_t[tid];
                if (KDA) {
                    s_decay[tid] = gdn_decay_f32(g_t[tid]);
                }
            }
            if (!KDA && tid == 0) {
                s_decay[0] = gdn_decay_f32(g_t[0]);
            }
            __syncthreads();

            const float * M_prev = (lt == 0) ? M_ckpt_c : (chunk_h + (size_t) (lt - 1) * ss);
            float * M_cur = chunk_h + (size_t) lt * ss;
            float * df_t  = diff_h + (size_t) lt * (size_t) S_v;
            float * dl_t  = del_h  + (size_t) lt * (size_t) S_v;

            gdn_fwd_step_rowwise<MAX_I, KDA>(
                M_prev, M_cur, s_k, s_v_dy, s_decay, df_t, dl_t, beta_t, S_v, wid, lane);
            __syncthreads();
        }

        // 2b. Exact reverse steps for t = t1 - 1 down to t0.
        for (int64_t lt = clen - 1; lt >= 0; --lt) {
            const int64_t t = t0 + lt;
            const size_t q_off = share_q
                ? (size_t) (((ir  * T + t)) * S_v)
                : (size_t) (((iq3 * T + t) * H_q + iq1) * S_v);
            const size_t k_off = share_k
                ? (size_t) (((ir  * T + t)) * S_v)
                : (size_t) (((ik3 * T + t) * H_k + ik1) * S_v);

            const float * q_t  = q          + (size_t) (((iq3 * T + t) * H_q + iq1) * S_v);
            const float * k_t  = k          + (size_t) (((ik3 * T + t) * H_k + ik1) * S_v);
            const float * g_t  = g          + (size_t) (((b   * T + t) * H   + h  ) * G_d);
            const float * dy_t = g_attn_out + (size_t) (((b   * T + t) * H   + h  ) * S_v);
            const float beta_t = beta[(size_t) ((b * T + t) * H + h)];

            const float * df_t = diff_h + (size_t) lt * (size_t) S_v;
            const float * dl_t = del_h  + (size_t) lt * (size_t) S_v;

            float * dq_t = gq_dst + q_off;
            float * dk_t = gk_dst + k_off;
            float * dv_t = gv_out + (size_t) (((b * T + t) * H + h) * S_v);
            float * dg_t = gg_out + (size_t) (((b * T + t) * H + h) * G_d);

            if (tid < S_v) {
                s_q[tid]    = q_t[tid];
                s_k[tid]    = k_t[tid];
                s_v_dy[tid] = dy_t[tid];
                s_diff[tid] = df_t[tid];
                s_del[tid]  = dl_t[tid];
                if (KDA) {
                    s_decay[tid] = gdn_decay_f32(g_t[tid]);
                }
            }
            if (!KDA && tid == 0) {
                s_decay[0] = gdn_decay_f32(g_t[0]);
            }
            __syncthreads();

            const float * M_prev = (lt == 0) ? M_ckpt_c : (chunk_h + (size_t) (lt - 1) * ss);
            const float * M_cur  = chunk_h + (size_t) lt * ss;
            const float a_scalar = KDA ? 0.0f : s_decay[0];

            float dq_acc[MAX_I];
            float dk_acc[MAX_I];
            float dg_acc[MAX_I];
#pragma unroll
            for (int c = 0; c < MAX_I; ++c) {
                dq_acc[c] = 0.0f;
                dk_acc[c] = 0.0f;
                if (KDA) dg_acc[c] = 0.0f;
            }
            float  dbeta_acc     = 0.0f;
            double dg_scalar_acc = 0.0;

            for (int64_t j = wid; j < S_v; j += kGdnWarps) {
                const size_t row_off = (size_t) j * (size_t) S_v;
                const float * mc = M_cur  + row_off;
                const float * mp = M_prev + row_off;
                float * dm_row   = s_bar  + row_off;

                const float dys   = scale * s_v_dy[j];
                const float del_j = s_del[j];

                float dm_reg[MAX_I];
                float dd_part = 0.0f;
#pragma unroll
                for (int c = 0; c < MAX_I; ++c) {
                    const int64_t i = (int64_t) c * 32 + lane;
                    if (i < S_v) {
                        const float q_i = s_q[i];
                        const float dm  = dm_row[i] + dys * q_i;
                        dm_reg[c]  = dm;
                        dq_acc[c] += dys * mc[i];
                        dd_part   += dm * s_k[i];
                        dk_acc[c] += dm * del_j;
                    }
                }
                const float dd = warp_reduce_sum_f32(dd_part);

                const float ddiff   = beta_t * dd;
                const float dpred_j = -ddiff;
                if (lane == 0) {
                    dbeta_acc += dd * s_diff[j];
                    dv_t[j] = ddiff;
                }

#pragma unroll
                for (int c = 0; c < MAX_I; ++c) {
                    const int64_t i = (int64_t) c * 32 + lane;
                    if (i < S_v) {
                        const float a   = KDA ? s_decay[i] : a_scalar;
                        const float mt  = mp[i] * a;
                        const float dmt = dm_reg[c] + dpred_j * s_k[i];
                        dk_acc[c] += dpred_j * mt;
                        if (KDA) {
                            dg_acc[c] += dmt * mt;
                        } else {
                            dg_scalar_acc += (double) dmt * (double) mt;
                        }
                        dm_row[i] = dmt * a;
                    }
                }
            }

            // Reduce scalar dbeta (accumulated on lane 0 per row) and dg_scalar across warps.
            if (lane == 0) s_dbeta_red[wid] = dbeta_acc;
            if (!KDA) {
                const double dg_w = warp_reduce_sum_f64(dg_scalar_acc);
                if (lane == 0) s_dg_red[wid] = dg_w;
            }

            // Reduce dq across the 8 warps.
#pragma unroll
            for (int c = 0; c < MAX_I; ++c) {
                const int64_t i = (int64_t) c * 32 + lane;
                if (i < S_v) s_col_red[(int64_t) wid * S_v + i] = dq_acc[c];
            }
            __syncthreads();

            if (tid < S_v) {
                float sum = 0.0f;
#pragma unroll
                for (int w = 0; w < kGdnWarps; ++w) {
                    sum += s_col_red[(int64_t) w * S_v + tid];
                }
                dq_t[tid] = sum;
            }
            if (tid == 0) {
                float db = 0.0f;
#pragma unroll
                for (int w = 0; w < kGdnWarps; ++w) db += s_dbeta_red[w];
                gbeta_out[(size_t) ((b * T + t) * H + h)] = db;

                if (!KDA) {
                    double dg_sum = 0.0;
#pragma unroll
                    for (int w = 0; w < kGdnWarps; ++w) dg_sum += s_dg_red[w];
                    dg_t[0] = (float) dg_sum;
                }
            }
            __syncthreads();

            // Reduce dk across the 8 warps.
#pragma unroll
            for (int c = 0; c < MAX_I; ++c) {
                const int64_t i = (int64_t) c * 32 + lane;
                if (i < S_v) s_col_red[(int64_t) wid * S_v + i] = dk_acc[c];
            }
            __syncthreads();

            if (tid < S_v) {
                float sum = 0.0f;
#pragma unroll
                for (int w = 0; w < kGdnWarps; ++w) {
                    sum += s_col_red[(int64_t) w * S_v + tid];
                }
                dk_t[tid] = sum;
            }

            if (KDA) {
                __syncthreads();
#pragma unroll
                for (int c = 0; c < MAX_I; ++c) {
                    const int64_t i = (int64_t) c * 32 + lane;
                    if (i < S_v) s_col_red[(int64_t) wid * S_v + i] = dg_acc[c];
                }
                __syncthreads();

                if (tid < S_v) {
                    float sum = 0.0f;
#pragma unroll
                    for (int w = 0; w < kGdnWarps; ++w) {
                        sum += s_col_red[(int64_t) w * S_v + tid];
                    }
                    dg_t[tid] = sum;
                }
            }
            __syncthreads();
        }
    }

    if (gstate_out) {
        float * gs = gstate_out + (size_t) ir * ss;
        for (size_t idx = (size_t) tid; idx < ss; idx += (size_t) kGdnThreads) {
            gs[idx] = s_bar[idx];
        }
    }
}

// Deterministic reduction for broadcast q/k gradients: sums partials in ascending (b, h) order.
__global__ void gdn_reduce_qk_kernel(
        const float * __restrict__ part, // [B * H, T, S_v]
        float * __restrict__ out,        // [B_x, T, H_x, S_v]
        int64_t S_v,
        int64_t H,
        int64_t H_x,
        int64_t T,
        int64_t B,
        int64_t B_x) {
    const int64_t total = B_x * T * H_x * S_v;
    const int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    int64_t tmp = idx;
    const int64_t i   = tmp % S_v; tmp /= S_v;
    const int64_t ix1 = tmp % H_x; tmp /= H_x;
    const int64_t t   = tmp % T;
    const int64_t ix3 = tmp / T;

    const int64_t rx3 = B / B_x;
    const int64_t b0  = ix3 * rx3;
    const int64_t b1  = b0 + rx3;

    float sum = 0.0f;
    for (int64_t b = b0; b < b1; ++b) {
        for (int64_t h = ix1; h < H; h += H_x) {
            const int64_t ir = b * H + h;
            sum += part[(size_t) (ir * T + t) * (size_t) S_v + (size_t) i];
        }
    }
    out[idx] = sum;
}

template <int MAX_I, bool KDA, bool USE_SMEM_SBAR>
static cudaError_t launch_gdn_bwd_impl(
        const float * q, const float * k, const float * v, const float * g, const float * beta,
        const float * state_init, const float * g_attn_out,
        float * gq_dst, float * gk_dst, float * gv_out, float * gg_out, float * gbeta_out, float * gstate_out,
        float * ckpt_base, float * chunk_base, float * diff_base, float * del_base, float * dM_global_base,
        int64_t S_v, int64_t H, int64_t H_q, int64_t H_k,
        int64_t T, int64_t B, int64_t B_q, int64_t B_k, int64_t G_d,
        int64_t C, int64_t n_ckpt, int share_q, int share_k,
        size_t total_smem_bytes,
        cudaStream_t stream) {
    auto kern = gdn_bwd_kernel<MAX_I, KDA, USE_SMEM_SBAR>;
    if (total_smem_bytes > 48u * 1024u) {
        cudaError_t attr_err = cudaFuncSetAttribute(
            kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) total_smem_bytes);
        if (attr_err != cudaSuccess) return attr_err;
    }
    const dim3 grid((unsigned int) (B * H));
    const dim3 block(kGdnThreads);
    kern<<<grid, block, total_smem_bytes, stream>>>(
        q, k, v, g, beta, state_init, g_attn_out,
        gq_dst, gk_dst, gv_out, gg_out, gbeta_out, gstate_out,
        ckpt_base, chunk_base, diff_base, del_base, dM_global_base,
        S_v, H, H_q, H_k, T, B, B_q, B_k, G_d, C, n_ckpt, share_q, share_k);
    return cudaGetLastError();
}

template <int MAX_I>
static cudaError_t dispatch_gdn_bwd_kda_smem(
        bool kda, bool use_smem_sbar,
        const float * q, const float * k, const float * v, const float * g, const float * beta,
        const float * state_init, const float * g_attn_out,
        float * gq_dst, float * gk_dst, float * gv_out, float * gg_out, float * gbeta_out, float * gstate_out,
        float * ckpt_base, float * chunk_base, float * diff_base, float * del_base, float * dM_global_base,
        int64_t S_v, int64_t H, int64_t H_q, int64_t H_k,
        int64_t T, int64_t B, int64_t B_q, int64_t B_k, int64_t G_d,
        int64_t C, int64_t n_ckpt, int share_q, int share_k,
        size_t total_smem_bytes,
        cudaStream_t stream) {
#define LAUNCH_CASE(KDA_B, SMEM_B) \
    launch_gdn_bwd_impl<MAX_I, KDA_B, SMEM_B>( \
        q, k, v, g, beta, state_init, g_attn_out, \
        gq_dst, gk_dst, gv_out, gg_out, gbeta_out, gstate_out, \
        ckpt_base, chunk_base, diff_base, del_base, dM_global_base, \
        S_v, H, H_q, H_k, T, B, B_q, B_k, G_d, C, n_ckpt, share_q, share_k, \
        total_smem_bytes, stream)
    if (kda) {
        return use_smem_sbar ? LAUNCH_CASE(true, true) : LAUNCH_CASE(true, false);
    } else {
        return use_smem_sbar ? LAUNCH_CASE(false, true) : LAUNCH_CASE(false, false);
    }
#undef LAUNCH_CASE
}

} // namespace

uint32_t amp_tape_ops_gpu_mask() {
    const char * s = std::getenv("AMP_TAPE_OPS_GPU");
    if (!s || s[0] == '\0') {
        return AMP_TAPE_OPS_GPU_ALL;
    }
    char * end = nullptr;
    const unsigned long val = std::strtoul(s, &end, 0);
    if (end == s || (end && *end != '\0')) {
        return 0u;
    }
    return (uint32_t) val;
}

int amp_gdn_bwd_default_ckpt_stride(int device) {
    if (const char * s = std::getenv("AMP_GDN_CKPT_STRIDE")) {
        char * end = nullptr;
        const long v = std::strtol(s, &end, 10);
        if (end != s && end && *end == '\0' && v > 0 && v <= 4096) {
            return (int) v;
        }
    }
    int maj = 0, min = 0;
    if (get_device_smem_and_cc(device, nullptr, &maj, &min)) {
        // A100 (sm_80): store every state (C=1). 3090 (sm_86) and others: C=16.
        if (maj == 8 && min == 0) {
            return 1;
        }
    }
    return 16;
}

bool amp_gdn_bwd_workspace_bytes(
        int64_t S_v, int64_t H, int64_t H_q, int64_t H_k,
        int64_t T, int64_t B, int64_t B_q, int64_t B_k, int64_t G_d,
        int ckpt_stride,
        size_t * out_bytes,
        int device) {
    if (!out_bytes) return false;
    GdnWorkspaceLayout lay{};
    if (!compute_gdn_workspace_layout(S_v, H, H_q, H_k, T, B, B_q, B_k, G_d, ckpt_stride, device, &lay)) {
        return false;
    }
    *out_bytes = lay.total_bytes;
    return true;
}

const char * amp_tape_ops_status_str(AmpTapeOpsStatus st) {
    switch (st) {
        case AMP_TAPE_OPS_OK:          return "ok";
        case AMP_TAPE_OPS_DISABLED:    return "disabled";
        case AMP_TAPE_OPS_UNSUPPORTED: return "unsupported";
        case AMP_TAPE_OPS_CUDA_ERROR:  return "cuda_error";
        default:                       return "unknown";
    }
}

AmpTapeOpsStatus amp_gdn_bwd_cuda(
        const float * q,
        const float * k,
        const float * v,
        const float * g,
        const float * beta,
        const float * state_init,
        const float * g_attn_out,
        int64_t S_v, int64_t H, int64_t H_q, int64_t H_k,
        int64_t T, int64_t B, int64_t B_q, int64_t B_k, int64_t G_d,
        float * gq_out,
        float * gk_out,
        float * gv_out,
        float * gg_out,
        float * gbeta_out,
        float * gstate_out,
        int ckpt_stride,
        void * workspace,
        size_t workspace_bytes,
        cudaStream_t stream) {
    if ((amp_tape_ops_gpu_mask() & AMP_TAPE_OPS_GPU_GDN) == 0u) {
        return AMP_TAPE_OPS_DISABLED;
    }
    if (!q || !k || !v || !g || !beta || !g_attn_out ||
        !gq_out || !gk_out || !gv_out || !gg_out || !gbeta_out) {
        return AMP_TAPE_OPS_UNSUPPORTED;
    }

    int device = 0;
    if (cudaGetDevice(&device) != cudaSuccess) {
        return AMP_TAPE_OPS_CUDA_ERROR;
    }

    const int eff_stride = (ckpt_stride > 0) ? ckpt_stride : amp_gdn_bwd_default_ckpt_stride(device);
    GdnWorkspaceLayout lay{};
    if (!compute_gdn_workspace_layout(S_v, H, H_q, H_k, T, B, B_q, B_k, G_d, eff_stride, device, &lay)) {
        return AMP_TAPE_OPS_UNSUPPORTED;
    }
    const int64_t C = std::min<int64_t>(T, (int64_t) eff_stride);

    // Check CUDA 1D grid X limit (2^31 - 1), well above any real B * H.
    if (B * H <= 0 || B * H > (int64_t) std::numeric_limits<int32_t>::max()) {
        return AMP_TAPE_OPS_UNSUPPORTED;
    }

    void * ws_ptr = workspace;
    bool owned_ws = false;
    if (ws_ptr) {
        if (workspace_bytes < lay.total_bytes) {
            return AMP_TAPE_OPS_UNSUPPORTED;
        }
    } else {
        if (cudaMalloc(&ws_ptr, lay.total_bytes) != cudaSuccess) {
            return AMP_TAPE_OPS_CUDA_ERROR;
        }
        owned_ws = true;
    }

    auto * base = static_cast<char *>(ws_ptr);
    auto * ckpt_base      = reinterpret_cast<float *>(base + lay.ckpt_off);
    auto * chunk_base     = reinterpret_cast<float *>(base + lay.chunk_off);
    auto * diff_base      = reinterpret_cast<float *>(base + lay.diff_off);
    auto * del_base       = reinterpret_cast<float *>(base + lay.del_off);
    auto * dM_global_base = lay.use_smem_sbar ? nullptr : reinterpret_cast<float *>(base + lay.dM_off);
    auto * gq_dst         = lay.share_q ? reinterpret_cast<float *>(base + lay.gq_part_off) : gq_out;
    auto * gk_dst         = lay.share_k ? reinterpret_cast<float *>(base + lay.gk_part_off) : gk_out;

    const bool kda = (G_d == S_v);
    cudaError_t err = cudaSuccess;

    if (S_v <= 32) {
        err = dispatch_gdn_bwd_kda_smem<1>(
            kda, lay.use_smem_sbar, q, k, v, g, beta, state_init, g_attn_out,
            gq_dst, gk_dst, gv_out, gg_out, gbeta_out, gstate_out,
            ckpt_base, chunk_base, diff_base, del_base, dM_global_base,
            S_v, H, H_q, H_k, T, B, B_q, B_k, G_d, C, lay.n_ckpt,
            lay.share_q ? 1 : 0, lay.share_k ? 1 : 0, lay.total_smem_bytes, stream);
    } else if (S_v <= 64) {
        err = dispatch_gdn_bwd_kda_smem<2>(
            kda, lay.use_smem_sbar, q, k, v, g, beta, state_init, g_attn_out,
            gq_dst, gk_dst, gv_out, gg_out, gbeta_out, gstate_out,
            ckpt_base, chunk_base, diff_base, del_base, dM_global_base,
            S_v, H, H_q, H_k, T, B, B_q, B_k, G_d, C, lay.n_ckpt,
            lay.share_q ? 1 : 0, lay.share_k ? 1 : 0, lay.total_smem_bytes, stream);
    } else if (S_v <= 128) {
        err = dispatch_gdn_bwd_kda_smem<4>(
            kda, lay.use_smem_sbar, q, k, v, g, beta, state_init, g_attn_out,
            gq_dst, gk_dst, gv_out, gg_out, gbeta_out, gstate_out,
            ckpt_base, chunk_base, diff_base, del_base, dM_global_base,
            S_v, H, H_q, H_k, T, B, B_q, B_k, G_d, C, lay.n_ckpt,
            lay.share_q ? 1 : 0, lay.share_k ? 1 : 0, lay.total_smem_bytes, stream);
    } else {
        err = dispatch_gdn_bwd_kda_smem<8>(
            kda, lay.use_smem_sbar, q, k, v, g, beta, state_init, g_attn_out,
            gq_dst, gk_dst, gv_out, gg_out, gbeta_out, gstate_out,
            ckpt_base, chunk_base, diff_base, del_base, dM_global_base,
            S_v, H, H_q, H_k, T, B, B_q, B_k, G_d, C, lay.n_ckpt,
            lay.share_q ? 1 : 0, lay.share_k ? 1 : 0, lay.total_smem_bytes, stream);
    }

    if (err == cudaSuccess && lay.share_q) {
        const int64_t q_total = B_q * T * H_q * S_v;
        const int64_t grid_q  = (q_total + 255) / 256;
        gdn_reduce_qk_kernel<<<(unsigned int) grid_q, 256, 0, stream>>>(
            gq_dst, gq_out, S_v, H, H_q, T, B, B_q);
        err = cudaGetLastError();
    }
    if (err == cudaSuccess && lay.share_k) {
        const int64_t k_total = B_k * T * H_k * S_v;
        const int64_t grid_k  = (k_total + 255) / 256;
        gdn_reduce_qk_kernel<<<(unsigned int) grid_k, 256, 0, stream>>>(
            gk_dst, gk_out, S_v, H, H_k, T, B, B_k);
        err = cudaGetLastError();
    }

    if (owned_ws) {
        // Synchronize stream before freeing temporary device workspace if caller didn't supply one.
        cudaError_t sync_err = cudaStreamSynchronize(stream);
        cudaFree(ws_ptr);
        if (err == cudaSuccess) err = sync_err;
    }

    return (err == cudaSuccess) ? AMP_TAPE_OPS_OK : AMP_TAPE_OPS_CUDA_ERROR;
}

} // namespace amp_tape_ops
