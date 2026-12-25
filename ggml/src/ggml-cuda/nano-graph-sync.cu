// Zero-copy mapped-memory GPU<->CPU spin handshake and fused router + latent_down
// decode projection for Mistral 5 NemoChonk Nano (T = 1..8, CUDA graph capture safe).

#include "nano-graph-sync.cuh"
#include "ggml-cuda.h"
#include "bf16-det.cuh"
#include "prefill-glue.cuh"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace {

// ============================================================================
// Device-side volatile / coherent memory primitives (Ampere sm_86+ safe)
// ============================================================================

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

static __device__ __forceinline__ uint64_t hs_ld_volatile_u64(const uint64_t * p) {
    unsigned long long v;
    asm volatile("ld.volatile.global.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
    return (uint64_t) v;
}

static __device__ __forceinline__ uint32_t hs_ld_volatile_u32(const uint32_t * p) {
    unsigned int v;
    asm volatile("ld.volatile.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return (uint32_t) v;
}

static __device__ __forceinline__ void hs_st_volatile_u64(uint64_t * p, uint64_t v) {
    unsigned long long val = (unsigned long long) v;
    asm volatile("st.volatile.global.u64 [%0], %1;" :: "l"(p), "l"(val) : "memory");
}

static __device__ __forceinline__ void hs_st_volatile_u32(uint32_t * p, uint32_t v) {
    unsigned int val = (unsigned int) v;
    asm volatile("st.volatile.global.u32 [%0], %1;" :: "l"(p), "r"(val) : "memory");
}

static __device__ __forceinline__ uint64_t hs_now_ns() {
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return (uint64_t) t;
}

static __device__ __forceinline__ float hs_ld_coherent_f32(const float * p) {
    return __ldcv(p);
}

#else

static __device__ __forceinline__ uint64_t hs_ld_volatile_u64(const uint64_t * p) {
    return *(const volatile uint64_t *) p;
}

static __device__ __forceinline__ uint32_t hs_ld_volatile_u32(const uint32_t * p) {
    return *(const volatile uint32_t *) p;
}

static __device__ __forceinline__ void hs_st_volatile_u64(uint64_t * p, uint64_t v) {
    *(volatile uint64_t *) p = v;
}

static __device__ __forceinline__ void hs_st_volatile_u32(uint32_t * p, uint32_t v) {
    *(volatile uint32_t *) p = v;
}

static __device__ __forceinline__ uint64_t hs_now_ns() {
    return (uint64_t) clock64();
}

static __device__ __forceinline__ float hs_ld_coherent_f32(const float * p) {
    return *(const volatile float *) p;
}

#endif

// ============================================================================
// Part 1: Graph-Capture-Safe Zero-Copy Mapped-Memory Spin Handshake Kernels
// ============================================================================

// GPU signal kernel: runs BEFORE attention inside the unbroken CUDA graph.
// Packs [expert_ids, expert_wts, latent_in] into the layer's ping-pong mapped slot,
// fences across PCIe (__threadfence_system), publishes the monotonic ticket doorbell,
// and exits immediately so GPU attention + VRAM experts overlap with CPU RAM experts.
static __global__ void __launch_bounds__(256) k_nano_hs_signal(
        ggml_nano_hs_ctrl * __restrict__ ctrl,
        const int32_t     * __restrict__ d_expert_ids,
        const float       * __restrict__ d_expert_wts,
        const float       * __restrict__ d_latent_in,
        int32_t                          layer_id,
        uint32_t                         layer_ordinal,
        int32_t                          n_tokens,
        int32_t                          n_routes,
        int32_t                          latent_dim,
        uint32_t                         req_flags) {
    const int tid = (int) threadIdx.x;
    const uint32_t slot_idx = layer_ordinal & (GGML_NANO_HS_SLOTS - 1u);
    ggml_nano_hs_slot * slot = &ctrl->slots[slot_idx];

    __shared__ uint64_t s_ticket;
    if (tid == 0) {
        uint64_t epoch = hs_ld_volatile_u64(&ctrl->gpu_step_epoch);
        if (layer_ordinal == 0u || epoch == 0ULL) {
            epoch = epoch + 1ULL;
            hs_st_volatile_u64(&ctrl->gpu_step_epoch, epoch);
        }
        s_ticket = (epoch << 16) | (uint64_t) ((layer_ordinal & 0xFFFFu) + 1u);
    }
    __syncthreads();
    const uint64_t ticket = s_ticket;

    if ((req_flags & GGML_NANO_HS_FLAG_SKIP_HOST) != 0u) {
        if (tid == 0) {
            hs_st_volatile_u32(&slot->req_flags, req_flags);
            slot->layer_id   = layer_id;
            slot->n_tokens   = n_tokens;
            slot->n_routes   = n_routes;
            slot->latent_dim = latent_dim;
            __threadfence();
            hs_st_volatile_u64(&slot->req_ticket, ticket);
            atomicAdd((unsigned long long *) &ctrl->gpu_signals, 1ULL);
        }
        return;
    }

    // Copy routed expert ids & weights into mapped slot.
    if (d_expert_ids != nullptr && n_routes > 0) {
        for (int i = tid; i < n_routes; i += (int) blockDim.x) {
            slot->expert_ids[i] = d_expert_ids[i];
        }
    }
    if (d_expert_wts != nullptr && n_routes > 0) {
        for (int i = tid; i < n_routes; i += (int) blockDim.x) {
            slot->expert_wts[i] = d_expert_wts[i];
        }
    }

    // Vectorized copy of latent activations [n_tokens, latent_dim] into mapped slot.
    if (d_latent_in != nullptr && n_tokens > 0 && latent_dim > 0) {
        const int total_f = n_tokens * latent_dim;
        if ((total_f & 3) == 0 && (((uintptr_t) d_latent_in | (uintptr_t) slot->latent_in) & 15u) == 0u) {
            const float4 * src4 = (const float4 *) d_latent_in;
            float4       * dst4 = (float4 *) slot->latent_in;
            const int total_f4 = total_f >> 2;
            for (int i = tid; i < total_f4; i += (int) blockDim.x) {
                dst4[i] = src4[i];
            }
        } else {
            for (int i = tid; i < total_f; i += (int) blockDim.x) {
                slot->latent_in[i] = d_latent_in[i];
            }
        }
    }

    __syncthreads();

    if (tid == 0) {
        slot->layer_id   = layer_id;
        slot->n_tokens   = n_tokens;
        slot->n_routes   = n_routes;
        slot->latent_dim = latent_dim;
        hs_st_volatile_u32(&slot->req_flags, req_flags);

        ctrl->req_layer_id   = layer_id;
        ctrl->req_slot_idx   = (int32_t) slot_idx;
        ctrl->req_n_tokens   = n_tokens;
        ctrl->req_n_routes   = n_routes;
        ctrl->req_latent_dim = latent_dim;
        hs_st_volatile_u32(&ctrl->req_flags, req_flags);

        // System-scope release fence: guarantee all payload writes are visible over PCIe
        // before the host listener observes req_ticket.
        __threadfence_system();
        hs_st_volatile_u64(&slot->req_ticket, ticket);
        hs_st_volatile_u64(&ctrl->req_ticket, ticket);
        atomicAdd((unsigned long long *) &ctrl->gpu_signals, 1ULL);
        __threadfence_system();
    }
}

// GPU wait + residual combine (+ optional fused RMSNorm) kernel.
// Launches 1 block per token (grid = n_tokens, block = 256).
// Spins on slot->done_ticket with __nanosleep and timeout/abort watchdog so a host failure
// can NEVER deadlock the GPU. Reads CPU partial sum via __ldcv (L1-bypass coherent read).
template <bool FUSE_RMSNORM>
static __global__ void __launch_bounds__(256) k_nano_hs_wait_combine(
        ggml_nano_hs_ctrl * __restrict__ ctrl,
        const float       * __restrict__ d_vram_accum,
        const float       * __restrict__ d_norm_w,
        float             * __restrict__ d_out,
        uint32_t                         layer_ordinal,
        int32_t                          n_tokens,
        int32_t                          latent_dim,
        float                            rms_eps) {
    const int tok = (int) blockIdx.x;
    if (tok >= n_tokens) {
        return;
    }
    const int tid = (int) threadIdx.x;
    const uint32_t slot_idx = layer_ordinal & (GGML_NANO_HS_SLOTS - 1u);
    ggml_nano_hs_slot * slot = &ctrl->slots[slot_idx];

    // 0 = OK (read partial_out), 1 = ZERO (skip partial_out), 2 = ERROR/TIMEOUT (fallback to VRAM only)
    __shared__ int s_status;
    if (tid == 0) {
        uint64_t epoch = hs_ld_volatile_u64(&ctrl->gpu_step_epoch);
        if (epoch == 0ULL) {
            epoch = 1ULL;
        }
        const uint64_t ticket = (epoch << 16) | (uint64_t) ((layer_ordinal & 0xFFFFu) + 1u);

        if ((hs_ld_volatile_u32(&slot->req_flags) & GGML_NANO_HS_FLAG_SKIP_HOST) != 0u) {
            if (tok == 0) {
                atomicAdd((unsigned long long *) &ctrl->gpu_waits, 1ULL);
                atomicAdd((unsigned long long *) &ctrl->gpu_zero_skips, 1ULL);
            }
            s_status = 1;
        } else {
            const uint32_t t_ms = hs_ld_volatile_u32(&ctrl->timeout_ms);
            const uint64_t timeout_ns = (uint64_t) (t_ms > 0u ? t_ms : GGML_NANO_HS_DEFAULT_TIMEOUT) * 1000000ULL;
            const uint64_t t0 = hs_now_ns();
            int st = 0;

            while (hs_ld_volatile_u64(&slot->done_ticket) < ticket) {
                if (hs_ld_volatile_u32(&ctrl->abort_flag) != 0u) {
                    atomicCAS((unsigned long long *) &ctrl->gpu_error_ticket, 0ULL, (unsigned long long) ticket);
                    __threadfence_system();
                    st = 2;
                    break;
                }
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && (__CUDA_ARCH__ >= 700)
                __nanosleep(256);
#endif
                if (hs_now_ns() - t0 > timeout_ns) {
                    if (tok == 0) {
                        atomicAdd((unsigned long long *) &ctrl->gpu_timeouts, 1ULL);
                    }
                    atomicCAS((unsigned long long *) &ctrl->gpu_error_ticket, 0ULL, (unsigned long long) ticket);
                    __threadfence_system();
                    if (hs_ld_volatile_u32(&ctrl->trap_on_timeout) != 0u) {
                        __trap();
                    }
                    st = 2;
                    break;
                }
            }

            if (st == 0) {
                // Acquire fence: ensure subsequent __ldcv reads see fresh host-written partial_out.
                __threadfence_system();
                const uint32_t cst = hs_ld_volatile_u32(&slot->cpu_status);
                if (tok == 0) {
                    atomicAdd((unsigned long long *) &ctrl->gpu_waits, 1ULL);
                    atomicAdd((unsigned long long *) &ctrl->gpu_wait_ns, (unsigned long long) (hs_now_ns() - t0));
                    if (cst == GGML_NANO_HS_STATUS_ZERO) {
                        atomicAdd((unsigned long long *) &ctrl->gpu_zero_skips, 1ULL);
                    }
                }
                if (cst == GGML_NANO_HS_STATUS_OK) {
                    st = 0;
                } else if (cst == GGML_NANO_HS_STATUS_ZERO) {
                    st = 1;
                } else {
                    st = 2;
                }
            }
            s_status = st;
        }
    }
    __syncthreads();

    const int status = s_status;
    const float * v_row = d_vram_accum + (size_t) tok * (size_t) latent_dim;
    const float * c_row = slot->partial_out + (size_t) tok * (size_t) latent_dim;
    float       * o_row = d_out + (size_t) tok * (size_t) latent_dim;

    if constexpr (!FUSE_RMSNORM) {
        if (status == 0) {
            for (int c = tid; c < latent_dim; c += (int) blockDim.x) {
                o_row[c] = v_row[c] + hs_ld_coherent_f32(c_row + c);
            }
        } else if (o_row != v_row) {
            for (int c = tid; c < latent_dim; c += (int) blockDim.x) {
                o_row[c] = v_row[c];
            }
        }
        return;
    }

    // Fused combine + RMSNorm in registers (for latent_dim <= 1024, max 4 elems/thread).
    constexpr int MAX_REG = 4;
    float reg[MAX_REG];
    float sum_sq = 0.0f;

    if (latent_dim <= 256 * MAX_REG) {
#pragma unroll
        for (int e = 0; e < MAX_REG; ++e) {
            const int c = tid + e * 256;
            if (c < latent_dim) {
                float val = v_row[c];
                if (status == 0) {
                    val += hs_ld_coherent_f32(c_row + c);
                }
                reg[e] = val;
                sum_sq = fmaf(val, val, sum_sq);
            }
        }
    } else {
        for (int c = tid; c < latent_dim; c += 256) {
            float val = v_row[c];
            if (status == 0) {
                val += hs_ld_coherent_f32(c_row + c);
            }
            sum_sq = fmaf(val, val, sum_sq);
        }
    }

    // Warp + block reduction for sum_sq.
    const int warp = tid >> 5;
    const int lane = tid & 31;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sum_sq += __shfl_xor_sync(0xFFFFFFFFu, sum_sq, off, 32);
    }
    __shared__ float s_warp[8];
    if (lane == 0) {
        s_warp[warp] = sum_sq;
    }
    __syncthreads();

    __shared__ float s_inv_rms;
    if (tid == 0) {
        float total = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            total += s_warp[w];
        }
        s_inv_rms = rsqrtf(total / (float) latent_dim + rms_eps);
    }
    __syncthreads();
    const float inv_rms = s_inv_rms;

    if (latent_dim <= 256 * MAX_REG) {
#pragma unroll
        for (int e = 0; e < MAX_REG; ++e) {
            const int c = tid + e * 256;
            if (c < latent_dim) {
                const float w = d_norm_w != nullptr ? d_norm_w[c] : 1.0f;
                o_row[c] = reg[e] * inv_rms * w;
            }
        }
    } else {
        for (int c = tid; c < latent_dim; c += 256) {
            float val = v_row[c];
            if (status == 0) {
                val += hs_ld_coherent_f32(c_row + c);
            }
            const float w = d_norm_w != nullptr ? d_norm_w[c] : 1.0f;
            o_row[c] = val * inv_rms * w;
        }
    }
}

// ============================================================================
// Part 2: Fused Router + Latent-Down Decode Projection Kernels (T = 1..8)
// ============================================================================

enum nano_wtype_code : int {
    NANO_WT_F32  = 0,
    NANO_WT_BF16 = 1,
    NANO_WT_F16  = 2,
};

static inline int nano_wtype_from_ggml(enum ggml_type t) {
    switch (t) {
        case GGML_TYPE_F32:  return NANO_WT_F32;
        case GGML_TYPE_BF16: return NANO_WT_BF16;
        case GGML_TYPE_F16:  return NANO_WT_F16;
        default:             return -1;
    }
}

static __device__ __forceinline__ void fma_bf16_u2(
        float & acc, const uint32_t wx, const uint32_t wy, const float4 y) {
    acc = fmaf(__uint_as_float(wx << 16),         y.x, acc);
    acc = fmaf(__uint_as_float(wx & 0xFFFF0000u), y.y, acc);
    acc = fmaf(__uint_as_float(wy << 16),         y.z, acc);
    acc = fmaf(__uint_as_float(wy & 0xFFFF0000u), y.w, acc);
}

static __device__ __forceinline__ void fma_f16_u2(
        float & acc, const uint32_t wx, const uint32_t wy, const float4 y) {
    const float2 a = __half22float2(*reinterpret_cast<const half2 *>(&wx));
    const float2 b = __half22float2(*reinterpret_cast<const half2 *>(&wy));
    acc = fmaf(a.x, y.x, acc);
    acc = fmaf(a.y, y.y, acc);
    acc = fmaf(b.x, y.z, acc);
    acc = fmaf(b.y, y.w, acc);
}

static __device__ __forceinline__ void fma_f32_f4(
        float & acc, const float4 w, const float4 y) {
    acc = fmaf(w.x, y.x, acc);
    acc = fmaf(w.y, y.y, acc);
    acc = fmaf(w.z, y.z, acc);
    acc = fmaf(w.w, y.w, acc);
}

// Loads 8 weight elements at chunk index `c8` (covering k = 8*c8 .. 8*c8+7) for row `row`
// and accumulates against x[0..T-1] (already loaded as float4 pairs x0[t], x1[t]).
template <int WT, int T>
static __device__ __forceinline__ void nano_load8_fma(
        const char   * __restrict__ w_base,
        int64_t                     w_nb1,
        int                         row,
        int                         c8,
        const float4 (&x0)[T],
        const float4 (&x1)[T],
        float        (&acc)[T]) {
    const char * rp = w_base + (int64_t) row * w_nb1;
    if constexpr (WT == NANO_WT_F32) {
        const float4 * p4 = (const float4 *) rp;
        const float4 w0 = __ldg(p4 + (c8 << 1));
        const float4 w1 = __ldg(p4 + (c8 << 1) + 1);
#pragma unroll
        for (int t = 0; t < T; ++t) {
            fma_f32_f4(acc[t], w0, x0[t]);
            fma_f32_f4(acc[t], w1, x1[t]);
        }
    } else if constexpr (WT == NANO_WT_BF16) {
        const uint4 w = __ldg(((const uint4 *) rp) + c8);
#pragma unroll
        for (int t = 0; t < T; ++t) {
            fma_bf16_u2(acc[t], w.x, w.y, x0[t]);
            fma_bf16_u2(acc[t], w.z, w.w, x1[t]);
        }
    } else {
        const uint4 w = __ldg(((const uint4 *) rp) + c8);
#pragma unroll
        for (int t = 0; t < T; ++t) {
            fma_f16_u2(acc[t], w.x, w.y, x0[t]);
            fma_f16_u2(acc[t], w.z, w.w, x1[t]);
        }
    }
}

template <int WT>
static __device__ __forceinline__ float nano_load1_scalar(
        const char * __restrict__ w_base, int64_t w_nb1, int row, int k) {
    const char * rp = w_base + (int64_t) row * w_nb1;
    if constexpr (WT == NANO_WT_F32) {
        return ((const float *) rp)[k];
    } else if constexpr (WT == NANO_WT_BF16) {
        const uint16_t b = ((const uint16_t *) rp)[k];
        return __uint_as_float(((uint32_t) b) << 16);
    } else {
        return __half2float(((const half *) rp)[k]);
    }
}

// Specialized paired kernel for Nano's exact 2:3 row ratio (M0=512 router, M1=768 latent_down):
// 256 blocks x 128 threads. Each block loads each 8-element chunk of x[0..T-1] ONCE into registers
// and computes 2 router rows + 3 latent_down rows simultaneously (5x activation reuse, 1 launch).
template <int W0T, int W1T, int T>
static __global__ void __launch_bounds__(128) k_nano_dual_proj_paired(
        const char   * __restrict__ w0_base,
        int64_t                     w0_nb1,
        const char   * __restrict__ w1_base,
        int64_t                     w1_nb1,
        const float4 * __restrict__ x4,
        int64_t                     x_stride_f4,
        float        * __restrict__ y0,
        int64_t                     y0_stride_f,
        float        * __restrict__ y1,
        int64_t                     y1_stride_f,
        int                         n_chunks8) {
    constexpr int NT = 128;
    constexpr int NW = NT / 32;

    const int bx   = (int) blockIdx.x;
    const int tid  = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int r0_base = bx * 2;
    const int r1_base = bx * 3;

    float acc0[2][T];
    float acc1[3][T];
#pragma unroll
    for (int r = 0; r < 2; ++r) {
#pragma unroll
        for (int t = 0; t < T; ++t) {
            acc0[r][t] = 0.0f;
        }
    }
#pragma unroll
    for (int r = 0; r < 3; ++r) {
#pragma unroll
        for (int t = 0; t < T; ++t) {
            acc1[r][t] = 0.0f;
        }
    }

    for (int c8 = tid; c8 < n_chunks8; c8 += NT) {
        const int c4 = c8 << 1;
        float4 x0[T];
        float4 x1[T];
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const float4 * xp = x4 + (int64_t) t * x_stride_f4 + c4;
            x0[t] = __ldg(xp);
            x1[t] = __ldg(xp + 1);
        }

        nano_load8_fma<W0T, T>(w0_base, w0_nb1, r0_base + 0, c8, x0, x1, acc0[0]);
        nano_load8_fma<W0T, T>(w0_base, w0_nb1, r0_base + 1, c8, x0, x1, acc0[1]);
        nano_load8_fma<W1T, T>(w1_base, w1_nb1, r1_base + 0, c8, x0, x1, acc1[0]);
        nano_load8_fma<W1T, T>(w1_base, w1_nb1, r1_base + 1, c8, x0, x1, acc1[1]);
        nano_load8_fma<W1T, T>(w1_base, w1_nb1, r1_base + 2, c8, x0, x1, acc1[2]);
    }

    // Warp reduction across all 5 * T accumulators.
#pragma unroll
    for (int r = 0; r < 2; ++r) {
#pragma unroll
        for (int t = 0; t < T; ++t) {
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                acc0[r][t] += __shfl_xor_sync(0xFFFFFFFFu, acc0[r][t], off, 32);
            }
        }
    }
#pragma unroll
    for (int r = 0; r < 3; ++r) {
#pragma unroll
        for (int t = 0; t < T; ++t) {
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                acc1[r][t] += __shfl_xor_sync(0xFFFFFFFFu, acc1[r][t], off, 32);
            }
        }
    }

    __shared__ float smem[NW][5 * T];
    if (lane == 0) {
#pragma unroll
        for (int r = 0; r < 2; ++r) {
#pragma unroll
            for (int t = 0; t < T; ++t) {
                smem[warp][r * T + t] = acc0[r][t];
            }
        }
#pragma unroll
        for (int r = 0; r < 3; ++r) {
#pragma unroll
            for (int t = 0; t < T; ++t) {
                smem[warp][(2 + r) * T + t] = acc1[r][t];
            }
        }
    }
    __syncthreads();

    if (tid < 5 * T) {
        const int slot = tid / T;
        const int t    = tid % T;
        float sum = smem[0][tid];
#pragma unroll
        for (int w = 1; w < NW; ++w) {
            sum += smem[w][tid];
        }
        if (slot < 2) {
            y0[(int64_t) t * y0_stride_f + r0_base + slot] = sum;
        } else {
            y1[(int64_t) t * y1_stride_f + r1_base + (slot - 2)] = sum;
        }
    }
}

// Unified dual-matrix kernel for arbitrary (M0, M1) with K % 8 == 0 and 16B alignment.
// Blocks [0, g0) compute W0 into y0; blocks [g0, g0 + g1) compute W1 into y1 in ONE launch.
template <int W0T, int W1T, int T, int R>
static __global__ void __launch_bounds__(128) k_nano_dual_proj_unified(
        const char   * __restrict__ w0_base,
        int64_t                     w0_nb1,
        const char   * __restrict__ w1_base,
        int64_t                     w1_nb1,
        const float4 * __restrict__ x4,
        int64_t                     x_stride_f4,
        float        * __restrict__ y0,
        int64_t                     y0_stride_f,
        float        * __restrict__ y1,
        int64_t                     y1_stride_f,
        int                         M0,
        int                         M1,
        int                         g0,
        int                         n_chunks8) {
    constexpr int NT = 128;
    constexpr int NW = NT / 32;

    const int bx   = (int) blockIdx.x;
    const int tid  = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const bool is_w0  = (bx < g0);
    const int  row0   = (is_w0 ? bx : (bx - g0)) * R;
    const int  nrows  = is_w0 ? M0 : M1;
    const int  max_r  = nrows - 1;

    float acc[R][T];
#pragma unroll
    for (int r = 0; r < R; ++r) {
#pragma unroll
        for (int t = 0; t < T; ++t) {
            acc[r][t] = 0.0f;
        }
    }

    for (int c8 = tid; c8 < n_chunks8; c8 += NT) {
        const int c4 = c8 << 1;
        float4 x0[T];
        float4 x1[T];
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const float4 * xp = x4 + (int64_t) t * x_stride_f4 + c4;
            x0[t] = __ldg(xp);
            x1[t] = __ldg(xp + 1);
        }
        if (is_w0) {
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const int rr = row0 + r <= max_r ? (row0 + r) : max_r;
                nano_load8_fma<W0T, T>(w0_base, w0_nb1, rr, c8, x0, x1, acc[r]);
            }
        } else {
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const int rr = row0 + r <= max_r ? (row0 + r) : max_r;
                nano_load8_fma<W1T, T>(w1_base, w1_nb1, rr, c8, x0, x1, acc[r]);
            }
        }
    }

#pragma unroll
    for (int r = 0; r < R; ++r) {
#pragma unroll
        for (int t = 0; t < T; ++t) {
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                acc[r][t] += __shfl_xor_sync(0xFFFFFFFFu, acc[r][t], off, 32);
            }
        }
    }

    __shared__ float smem[NW][R * T];
    if (lane == 0) {
#pragma unroll
        for (int r = 0; r < R; ++r) {
#pragma unroll
            for (int t = 0; t < T; ++t) {
                smem[warp][r * T + t] = acc[r][t];
            }
        }
    }
    __syncthreads();

    if (tid < R * T) {
        const int r = tid / T;
        const int t = tid % T;
        if (row0 + r < nrows) {
            float sum = smem[0][tid];
#pragma unroll
            for (int w = 1; w < NW; ++w) {
                sum += smem[w][tid];
            }
            if (is_w0) {
                y0[(int64_t) t * y0_stride_f + row0 + r] = sum;
            } else {
                y1[(int64_t) t * y1_stride_f + row0 + r] = sum;
            }
        }
    }
}

// Scalar fallback kernel for arbitrary K or unaligned row pointers (still single launch).
template <int W0T, int W1T>
static __global__ void __launch_bounds__(128) k_nano_dual_proj_scalar(
        const char  * __restrict__ w0_base,
        int64_t                    w0_nb1,
        const char  * __restrict__ w1_base,
        int64_t                    w1_nb1,
        const float * __restrict__ x,
        int64_t                    x_stride_f,
        float       * __restrict__ y0,
        int64_t                    y0_stride_f,
        float       * __restrict__ y1,
        int64_t                    y1_stride_f,
        int                        K,
        int                        M0,
        int                        M1,
        int                        T) {
    const int bx   = (int) blockIdx.x;
    const int tid  = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const bool is_w0 = (bx < M0);
    const int  row   = is_w0 ? bx : (bx - M0);
    if (!is_w0 && row >= M1) {
        return;
    }

    float acc[GGML_NANO_HS_MAX_TOKENS];
    for (int t = 0; t < T; ++t) {
        acc[t] = 0.0f;
    }

    for (int k = tid; k < K; k += 128) {
        const float wv = is_w0
            ? nano_load1_scalar<W0T>(w0_base, w0_nb1, row, k)
            : nano_load1_scalar<W1T>(w1_base, w1_nb1, row, k);
        for (int t = 0; t < T; ++t) {
            acc[t] = fmaf(wv, x[(int64_t) t * x_stride_f + k], acc[t]);
        }
    }

    __shared__ float smem[4][GGML_NANO_HS_MAX_TOKENS];
    for (int t = 0; t < T; ++t) {
        float v = acc[t];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            v += __shfl_xor_sync(0xFFFFFFFFu, v, off, 32);
        }
        if (lane == 0) {
            smem[warp][t] = v;
        }
    }
    __syncthreads();

    if (tid < T) {
        const float sum = smem[0][tid] + smem[1][tid] + smem[2][tid] + smem[3][tid];
        if (is_w0) {
            y0[(int64_t) tid * y0_stride_f + row] = sum;
        } else {
            y1[(int64_t) tid * y1_stride_f + row] = sum;
        }
    }
}

template <int W0T, int W1T, int T>
static void dispatch_dual_proj_T(
        cudaStream_t stream,
        const void * w0_data, int64_t w0_nb1,
        const void * w1_data, int64_t w1_nb1,
        const float * x_data, int64_t x_nb1,
        float * y0_data, int64_t y0_nb1,
        float * y1_data, int64_t y1_nb1,
        int32_t K, int32_t M0, int32_t M1) {
    const int64_t y0_sf = y0_nb1 / (int64_t) sizeof(float);
    const int64_t y1_sf = y1_nb1 / (int64_t) sizeof(float);

    const bool aligned16 =
        (K % 8 == 0) &&
        ((reinterpret_cast<uintptr_t>(w0_data) & 15u) == 0u) && ((w0_nb1 & 15) == 0) &&
        ((reinterpret_cast<uintptr_t>(w1_data) & 15u) == 0u) && ((w1_nb1 & 15) == 0) &&
        ((reinterpret_cast<uintptr_t>(x_data)  & 15u) == 0u) && ((x_nb1  & 15) == 0);

    if (aligned16) {
        const int n_chunks8 = K / 8;
        const int64_t x_sf4 = x_nb1 / (int64_t) sizeof(float4);
        const bool is_paired_2_3 = (M0 >= 2 && M1 >= 3 && (M0 % 2 == 0) && (M1 % 3 == 0) && (M0 / 2 == M1 / 3));
        if (is_paired_2_3) {
            k_nano_dual_proj_paired<W0T, W1T, T><<<(unsigned) (M0 / 2), 128, 0, stream>>>(
                (const char *) w0_data, w0_nb1, (const char *) w1_data, w1_nb1,
                (const float4 *) x_data, x_sf4, y0_data, y0_sf, y1_data, y1_sf, n_chunks8);
            return;
        }
        constexpr int R = (T <= 4) ? 2 : 1;
        const int g0 = (M0 + R - 1) / R;
        const int g1 = (M1 + R - 1) / R;
        k_nano_dual_proj_unified<W0T, W1T, T, R><<<(unsigned) (g0 + g1), 128, 0, stream>>>(
            (const char *) w0_data, w0_nb1, (const char *) w1_data, w1_nb1,
            (const float4 *) x_data, x_sf4, y0_data, y0_sf, y1_data, y1_sf, M0, M1, g0, n_chunks8);
        return;
    }

    const int64_t x_sf = x_nb1 / (int64_t) sizeof(float);
    k_nano_dual_proj_scalar<W0T, W1T><<<(unsigned) (M0 + M1), 128, 0, stream>>>(
        (const char *) w0_data, w0_nb1, (const char *) w1_data, w1_nb1,
        x_data, x_sf, y0_data, y0_sf, y1_data, y1_sf, K, M0, M1, T);
}

template <int W0T, int W1T>
static void dispatch_dual_proj_pair(
        cudaStream_t stream,
        const void * w0_data, int64_t w0_nb1,
        const void * w1_data, int64_t w1_nb1,
        const float * x_data, int64_t x_nb1,
        float * y0_data, int64_t y0_nb1,
        float * y1_data, int64_t y1_nb1,
        int32_t K, int32_t M0, int32_t M1, int32_t T) {
    switch (T) {
        case 1: dispatch_dual_proj_T<W0T, W1T, 1>(stream, w0_data, w0_nb1, w1_data, w1_nb1, x_data, x_nb1, y0_data, y0_nb1, y1_data, y1_nb1, K, M0, M1); break;
        case 2: dispatch_dual_proj_T<W0T, W1T, 2>(stream, w0_data, w0_nb1, w1_data, w1_nb1, x_data, x_nb1, y0_data, y0_nb1, y1_data, y1_nb1, K, M0, M1); break;
        case 3: dispatch_dual_proj_T<W0T, W1T, 3>(stream, w0_data, w0_nb1, w1_data, w1_nb1, x_data, x_nb1, y0_data, y0_nb1, y1_data, y1_nb1, K, M0, M1); break;
        case 4: dispatch_dual_proj_T<W0T, W1T, 4>(stream, w0_data, w0_nb1, w1_data, w1_nb1, x_data, x_nb1, y0_data, y0_nb1, y1_data, y1_nb1, K, M0, M1); break;
        case 5: dispatch_dual_proj_T<W0T, W1T, 5>(stream, w0_data, w0_nb1, w1_data, w1_nb1, x_data, x_nb1, y0_data, y0_nb1, y1_data, y1_nb1, K, M0, M1); break;
        case 6: dispatch_dual_proj_T<W0T, W1T, 6>(stream, w0_data, w0_nb1, w1_data, w1_nb1, x_data, x_nb1, y0_data, y0_nb1, y1_data, y1_nb1, K, M0, M1); break;
        case 7: dispatch_dual_proj_T<W0T, W1T, 7>(stream, w0_data, w0_nb1, w1_data, w1_nb1, x_data, x_nb1, y0_data, y0_nb1, y1_data, y1_nb1, K, M0, M1); break;
        case 8: dispatch_dual_proj_T<W0T, W1T, 8>(stream, w0_data, w0_nb1, w1_data, w1_nb1, x_data, x_nb1, y0_data, y0_nb1, y1_data, y1_nb1, K, M0, M1); break;
        default: break;
    }
}

// ============================================================================
// Part 3: Automatic ggml-cuda Graph-Level Router+Latent Fusion State
// ============================================================================

struct nano_fused_router_state {
    std::vector<const ggml_tensor *> pending_skip;
};

static std::mutex g_fr_mtx;
static std::unordered_map<const ggml_backend_cuda_context *, nano_fused_router_state> g_fr_states;
static std::atomic<int64_t> g_fr_dispatch_count{0};
static std::atomic<int>     g_fr_active_pending{0};

static size_t fr_tensor_span(const ggml_tensor * t) {
    size_t span = ggml_nbytes(t);
    if (t->ne[0] > 0 && t->ne[1] > 0 && t->ne[2] > 0 && t->ne[3] > 0) {
        const size_t strided = ggml_row_size(t->type, t->ne[0]) +
            (size_t) (t->ne[1] - 1) * t->nb[1] +
            (size_t) (t->ne[2] - 1) * t->nb[2] +
            (size_t) (t->ne[3] - 1) * t->nb[3];
        if (strided > span) {
            span = strided;
        }
    }
    return span;
}

static bool fr_tensors_overlap(const ggml_tensor * a, const ggml_tensor * b) {
    if (a == nullptr || b == nullptr || a->data == nullptr || b->data == nullptr) {
        return false;
    }
    const char * ap = (const char *) a->data;
    const char * bp = (const char *) b->data;
    return ap < bp + fr_tensor_span(b) && bp < ap + fr_tensor_span(a);
}

static bool fr_is_view_or_noop(const ggml_tensor * t) {
    return t == nullptr || ggml_is_empty(t) ||
           t->op == GGML_OP_NONE || t->op == GGML_OP_RESHAPE ||
           t->op == GGML_OP_VIEW || t->op == GGML_OP_PERMUTE ||
           t->op == GGML_OP_TRANSPOSE;
}

static bool fr_tensor_local(const ggml_backend_cuda_context & ctx, const ggml_tensor * t) {
    return t != nullptr && t->data != nullptr && t->buffer != nullptr &&
           ggml_backend_buffer_get_type(t->buffer) == ggml_backend_cuda_buffer_type(ctx.device);
}

static bool fr_mm_eligible(const ggml_backend_cuda_context & ctx, const ggml_tensor * node, int64_t expected_rows) {
    if (node == nullptr || node->op != GGML_OP_MUL_MAT || ggml_is_empty(node)) {
        return false;
    }
    const ggml_tensor * w = node->src[0];
    const ggml_tensor * x = node->src[1];
    if (w == nullptr || x == nullptr || ggml_is_empty(x)) {
        return false;
    }
    if (w->ne[0] != 3072 || x->ne[0] != 3072 || w->ne[1] != expected_rows) {
        return false;
    }
    const int64_t T = x->ne[1];
    if (T < 1 || T > GGML_NANO_HS_MAX_TOKENS) {
        return false;
    }
    if (nano_wtype_from_ggml(w->type) < 0 || x->type != GGML_TYPE_F32 || node->type != GGML_TYPE_F32) {
        return false;
    }
    if (w->ne[2] != 1 || w->ne[3] != 1 || x->ne[2] != 1 || x->ne[3] != 1 ||
            node->ne[2] != 1 || node->ne[3] != 1 || node->ne[0] != expected_rows || node->ne[1] != T) {
        return false;
    }
    if (w->nb[0] != ggml_type_size(w->type) || x->nb[0] != sizeof(float) || node->nb[0] != sizeof(float)) {
        return false;
    }
    if (x->nb[1] % sizeof(float) != 0 || node->nb[1] % sizeof(float) != 0) {
        return false;
    }
    if (ggml_cuda_bf16_det_takes(w) || ggml_get_op_params_i32(node, 1) == GGML_HINT_SRC0_IS_HADAMARD) {
        return false;
    }
    return fr_tensor_local(ctx, w) && fr_tensor_local(ctx, x) && fr_tensor_local(ctx, node);
}

static void fr_log_once() {
    static std::atomic<bool> logged{false};
    if (!logged.exchange(true, std::memory_order_relaxed)) {
        GGML_LOG_WARN("[NANO-FUSED-ROUTER] engaged (LLAMA_NANO_FUSED_ROUTER=1): fused router (512) + latent_down (768) dual projection active for K=3072, T=1..8\n");
    }
}

} // namespace

// ============================================================================
// C ABI Exports
// ============================================================================

extern "C" int ggml_nano_hs_alloc(
        int                       device,
        struct ggml_nano_hs_ctrl ** host_out,
        struct ggml_nano_hs_ctrl ** dev_out) {
    if (host_out == nullptr || dev_out == nullptr) {
        return -1;
    }
    *host_out = nullptr;
    *dev_out  = nullptr;

    cudaError_t err = cudaSetDevice(device);
    if (err != cudaSuccess) {
        return (int) err;
    }

    void * hptr = nullptr;
    err = cudaHostAlloc(&hptr, sizeof(ggml_nano_hs_ctrl), cudaHostAllocMapped | cudaHostAllocPortable);
    if (err != cudaSuccess || hptr == nullptr) {
        return err != cudaSuccess ? (int) err : -2;
    }
    memset(hptr, 0, sizeof(ggml_nano_hs_ctrl));

    void * dptr = nullptr;
    err = cudaHostGetDevicePointer(&dptr, hptr, 0);
    if (err != cudaSuccess || dptr == nullptr) {
        cudaFreeHost(hptr);
        return err != cudaSuccess ? (int) err : -3;
    }

    auto * ctrl = static_cast<ggml_nano_hs_ctrl *>(hptr);
    ctrl->timeout_ms = GGML_NANO_HS_DEFAULT_TIMEOUT;

    *host_out = ctrl;
    *dev_out  = static_cast<ggml_nano_hs_ctrl *>(dptr);
    return 0;
}

extern "C" void ggml_nano_hs_free(struct ggml_nano_hs_ctrl * host_ptr) {
    if (host_ptr != nullptr) {
        cudaFreeHost(host_ptr);
    }
}

extern "C" int ggml_nano_hs_launch_signal(
        void                     * cuda_stream,
        struct ggml_nano_hs_ctrl * dev_ctrl,
        const int32_t            * d_expert_ids,
        const float              * d_expert_wts,
        const float              * d_latent_in,
        int32_t                    layer_id,
        uint32_t                   layer_ordinal,
        int32_t                    n_tokens,
        int32_t                    n_routes,
        int32_t                    latent_dim,
        uint32_t                   req_flags) {
    if (dev_ctrl == nullptr ||
            n_tokens < 1 || n_tokens > GGML_NANO_HS_MAX_TOKENS ||
            n_routes < 0 || n_routes > GGML_NANO_HS_MAX_ROUTES ||
            latent_dim < 1 || latent_dim > GGML_NANO_HS_MAX_LATENT) {
        return -1;
    }
    cudaStream_t st = static_cast<cudaStream_t>(cuda_stream);
    k_nano_hs_signal<<<1, 256, 0, st>>>(
        dev_ctrl, d_expert_ids, d_expert_wts, d_latent_in,
        layer_id, layer_ordinal, n_tokens, n_routes, latent_dim, req_flags);
    const cudaError_t err = cudaGetLastError();
    return err == cudaSuccess ? 0 : (int) err;
}

extern "C" int ggml_nano_hs_launch_wait_combine(
        void                     * cuda_stream,
        struct ggml_nano_hs_ctrl * dev_ctrl,
        const float              * d_vram_accum,
        const float              * d_norm_w,
        float                    * d_out,
        uint32_t                   layer_ordinal,
        int32_t                    n_tokens,
        int32_t                    latent_dim,
        float                      rms_eps) {
    if (dev_ctrl == nullptr || d_vram_accum == nullptr || d_out == nullptr ||
            n_tokens < 1 || n_tokens > GGML_NANO_HS_MAX_TOKENS ||
            latent_dim < 1 || latent_dim > GGML_NANO_HS_MAX_LATENT) {
        return -1;
    }
    cudaStream_t st = static_cast<cudaStream_t>(cuda_stream);
    if (d_norm_w != nullptr) {
        k_nano_hs_wait_combine<true><<<(unsigned) n_tokens, 256, 0, st>>>(
            dev_ctrl, d_vram_accum, d_norm_w, d_out,
            layer_ordinal, n_tokens, latent_dim, rms_eps);
    } else {
        k_nano_hs_wait_combine<false><<<(unsigned) n_tokens, 256, 0, st>>>(
            dev_ctrl, d_vram_accum, nullptr, d_out,
            layer_ordinal, n_tokens, latent_dim, rms_eps);
    }
    const cudaError_t err = cudaGetLastError();
    return err == cudaSuccess ? 0 : (int) err;
}

extern "C" int ggml_nano_fused_router_latent_launch(
        void          * cuda_stream,
        const void    * w0_data,
        enum ggml_type  w0_type,
        int64_t         w0_nb1,
        const void    * w1_data,
        enum ggml_type  w1_type,
        int64_t         w1_nb1,
        const float   * x_data,
        int64_t         x_nb1,
        float         * y0_data,
        int64_t         y0_nb1,
        float         * y1_data,
        int64_t         y1_nb1,
        int32_t         K,
        int32_t         M0,
        int32_t         M1,
        int32_t         T) {
    if (w0_data == nullptr || w1_data == nullptr || x_data == nullptr ||
            y0_data == nullptr || y1_data == nullptr ||
            K < 1 || M0 < 1 || M1 < 1 || T < 1 || T > GGML_NANO_HS_MAX_TOKENS) {
        return -1;
    }
    const int c0 = nano_wtype_from_ggml(w0_type);
    const int c1 = nano_wtype_from_ggml(w1_type);
    if (c0 < 0 || c1 < 0) {
        return -2;
    }

    cudaStream_t st = static_cast<cudaStream_t>(cuda_stream);
    const int code = c0 * 3 + c1;
    switch (code) {
        case 0: dispatch_dual_proj_pair<NANO_WT_F32,  NANO_WT_F32 >(st, w0_data, w0_nb1, w1_data, w1_nb1, x_data, x_nb1, y0_data, y0_nb1, y1_data, y1_nb1, K, M0, M1, T); break;
        case 1: dispatch_dual_proj_pair<NANO_WT_F32,  NANO_WT_BF16>(st, w0_data, w0_nb1, w1_data, w1_nb1, x_data, x_nb1, y0_data, y0_nb1, y1_data, y1_nb1, K, M0, M1, T); break;
        case 2: dispatch_dual_proj_pair<NANO_WT_F32,  NANO_WT_F16 >(st, w0_data, w0_nb1, w1_data, w1_nb1, x_data, x_nb1, y0_data, y0_nb1, y1_data, y1_nb1, K, M0, M1, T); break;
        case 3: dispatch_dual_proj_pair<NANO_WT_BF16, NANO_WT_F32 >(st, w0_data, w0_nb1, w1_data, w1_nb1, x_data, x_nb1, y0_data, y0_nb1, y1_data, y1_nb1, K, M0, M1, T); break;
        case 4: dispatch_dual_proj_pair<NANO_WT_BF16, NANO_WT_BF16>(st, w0_data, w0_nb1, w1_data, w1_nb1, x_data, x_nb1, y0_data, y0_nb1, y1_data, y1_nb1, K, M0, M1, T); break;
        case 5: dispatch_dual_proj_pair<NANO_WT_BF16, NANO_WT_F16 >(st, w0_data, w0_nb1, w1_data, w1_nb1, x_data, x_nb1, y0_data, y0_nb1, y1_data, y1_nb1, K, M0, M1, T); break;
        case 6: dispatch_dual_proj_pair<NANO_WT_F16,  NANO_WT_F32 >(st, w0_data, w0_nb1, w1_data, w1_nb1, x_data, x_nb1, y0_data, y0_nb1, y1_data, y1_nb1, K, M0, M1, T); break;
        case 7: dispatch_dual_proj_pair<NANO_WT_F16,  NANO_WT_BF16>(st, w0_data, w0_nb1, w1_data, w1_nb1, x_data, x_nb1, y0_data, y0_nb1, y1_data, y1_nb1, K, M0, M1, T); break;
        case 8: dispatch_dual_proj_pair<NANO_WT_F16,  NANO_WT_F16 >(st, w0_data, w0_nb1, w1_data, w1_nb1, x_data, x_nb1, y0_data, y0_nb1, y1_data, y1_nb1, K, M0, M1, T); break;
        default: return -3;
    }

    const cudaError_t err = cudaGetLastError();
    return err == cudaSuccess ? 0 : (int) err;
}

extern "C" int64_t ggml_nano_fused_router_dispatch_count(void) {
    return g_fr_dispatch_count.load(std::memory_order_relaxed);
}

extern "C" void ggml_nano_fused_router_reset_count(void) {
    g_fr_dispatch_count.store(0, std::memory_order_relaxed);
}

// ============================================================================
// ggml-cuda Graph-Level Automatic Fusion Hooks
// ============================================================================

void ggml_cuda_nano_fused_router_eval_begin(ggml_backend_cuda_context & ctx) {
    if (!ggml_nano_fused_router_enabled()) {
        return;
    }
    std::lock_guard<std::mutex> lock(g_fr_mtx);
    auto & st = g_fr_states[&ctx];
    if (!st.pending_skip.empty()) {
        g_fr_active_pending.fetch_sub((int) st.pending_skip.size(), std::memory_order_relaxed);
        st.pending_skip.clear();
    }
    if (st.pending_skip.capacity() < 64) {
        st.pending_skip.reserve(64);
    }
}

void ggml_cuda_nano_fused_router_eval_end(ggml_backend_cuda_context & ctx, bool graph_failed) {
    if (g_fr_active_pending.load(std::memory_order_relaxed) == 0) {
        return;
    }
    std::lock_guard<std::mutex> lock(g_fr_mtx);
    auto it = g_fr_states.find(&ctx);
    if (it != g_fr_states.end()) {
        if (!graph_failed) {
            GGML_ASSERT(it->second.pending_skip.empty() && "LLAMA_NANO_FUSED_ROUTER: paired partner node was never reached");
        }
        if (!it->second.pending_skip.empty()) {
            g_fr_active_pending.fetch_sub((int) it->second.pending_skip.size(), std::memory_order_relaxed);
            it->second.pending_skip.clear();
        }
    }
}

void ggml_cuda_nano_fused_router_ctx_free(const ggml_backend_cuda_context * ctx) {
    std::lock_guard<std::mutex> lock(g_fr_mtx);
    auto it = g_fr_states.find(ctx);
    if (it != g_fr_states.end()) {
        if (!it->second.pending_skip.empty()) {
            g_fr_active_pending.fetch_sub((int) it->second.pending_skip.size(), std::memory_order_relaxed);
        }
        g_fr_states.erase(it);
    }
}

bool ggml_cuda_nano_fused_router_try_skip(ggml_backend_cuda_context & ctx, const ggml_tensor * node) {
    if (node == nullptr || g_fr_active_pending.load(std::memory_order_relaxed) == 0) {
        return false;
    }
    std::lock_guard<std::mutex> lock(g_fr_mtx);
    auto it = g_fr_states.find(&ctx);
    if (it == g_fr_states.end() || it->second.pending_skip.empty()) {
        return false;
    }
    auto & v = it->second.pending_skip;
    for (size_t k = 0; k < v.size(); ++k) {
        if (v[k] == node) {
            v[k] = v.back();
            v.pop_back();
            g_fr_active_pending.fetch_sub(1, std::memory_order_relaxed);
            return true;
        }
    }
    return false;
}

bool ggml_cuda_nano_fused_router_try_launch(
        ggml_backend_cuda_context & ctx,
        const ggml_cgraph         * cgraph,
        int                         node_idx,
        bool                        pf_on) {
    if (!ggml_nano_fused_router_enabled() || ctx.curr_stream_no != 0 ||
            !ctx.stream_context().concurrent_events.empty() || cgraph == nullptr) {
        return false;
    }

    ggml_tensor * node = cgraph->nodes[node_idx];
    if (node == nullptr || node->op != GGML_OP_MUL_MAT || ggml_is_empty(node) || node->src[0] == nullptr) {
        return false;
    }

    const int64_t rows0 = node->src[0]->ne[1];
    if (rows0 != 512 && rows0 != 768) {
        return false;
    }
    const int64_t want_rows = (rows0 == 512) ? 768 : 512;
    if (!fr_mm_eligible(ctx, node, rows0)) {
        return false;
    }

    const ggml_tensor * x = node->src[1];
    static constexpr int LOOKAHEAD = 32;
    const int limit = std::min(cgraph->n_nodes, node_idx + 1 + LOOKAHEAD);

    for (int j = node_idx + 1; j < limit; ++j) {
        ggml_tensor * partner = cgraph->nodes[j];
        const bool is_compute = !fr_is_view_or_noop(partner) && (partner->flags & GGML_TENSOR_FLAG_COMPUTE) != 0;

        if (is_compute && partner->op == GGML_OP_MUL_MAT && partner->src[1] == x &&
                fr_mm_eligible(ctx, partner, want_rows)) {
            const ggml_tensor * w_partner = partner->src[0];
            if (fr_tensors_overlap(node, partner) || fr_tensors_overlap(w_partner, partner) ||
                    fr_tensors_overlap(node->src[0], partner)) {
                return false;
            }

            // Verify zero read/write hazards between node_idx and j on x, w_partner, or partner dst.
            bool hazard = false;
            for (int k = node_idx; k < j && !hazard; ++k) {
                const ggml_tensor * nk = cgraph->nodes[k];
                if (fr_is_view_or_noop(nk) || (nk->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
                    continue;
                }
                if (fr_tensors_overlap(nk, x) || fr_tensors_overlap(nk, w_partner) || fr_tensors_overlap(nk, partner)) {
                    hazard = true;
                    break;
                }
                for (int s = 0; s < GGML_MAX_SRC; ++s) {
                    if (nk->src[s] != nullptr && fr_tensors_overlap(nk->src[s], partner)) {
                        hazard = true;
                        break;
                    }
                }
            }
            if (hazard) {
                return false;
            }

            // Ensure partner was not already claimed by an earlier fused launch.
            if (g_fr_active_pending.load(std::memory_order_relaxed) != 0) {
                std::lock_guard<std::mutex> lock(g_fr_mtx);
                auto it = g_fr_states.find(&ctx);
                if (it != g_fr_states.end()) {
                    for (const ggml_tensor * p : it->second.pending_skip) {
                        if (p == partner) {
                            return false;
                        }
                    }
                }
            }

            // Canonicalize order: (w0, y0) = 512-row router, (w1, y1) = 768-row latent_down
            // so the specialized 2:3 paired kernel always fires cleanly.
            ggml_tensor * t_router = (rows0 == 512) ? node : partner;
            ggml_tensor * t_latent = (rows0 == 512) ? partner : node;

            const int rc = ggml_nano_fused_router_latent_launch(
                ctx.stream(),
                t_router->src[0]->data, t_router->src[0]->type, (int64_t) t_router->src[0]->nb[1],
                t_latent->src[0]->data, t_latent->src[0]->type, (int64_t) t_latent->src[0]->nb[1],
                (const float *) x->data, (int64_t) x->nb[1],
                (float *) t_router->data, (int64_t) t_router->nb[1],
                (float *) t_latent->data, (int64_t) t_latent->nb[1],
                (int32_t) x->ne[0], (int32_t) t_router->ne[0], (int32_t) t_latent->ne[0], (int32_t) x->ne[1]);
            if (rc != 0) {
                return false;
            }

            {
                std::lock_guard<std::mutex> lock(g_fr_mtx);
                g_fr_states[&ctx].pending_skip.push_back(partner);
                g_fr_active_pending.fetch_add(1, std::memory_order_relaxed);
            }
            g_fr_dispatch_count.fetch_add(1, std::memory_order_relaxed);
            fr_log_once();
            if (pf_on) {
                ggml_cuda_prefill_invalidate_ptr(ctx, partner->data, ggml_nbytes(partner));
            }
            return true;
        }

        // Stop lookahead if x is overwritten before partner is reached.
        if (is_compute && fr_tensors_overlap(partner, x)) {
            break;
        }
    }

    return false;
}
