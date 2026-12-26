#include "moe-devsort.cuh"
#include "common.cuh"
#include "ggml-defaults.h"

#include <atomic>
#include <cstdlib>

// One thread per expert-count slot: zero an int32 array.
static __global__ void k_moe_zero_i32(int32_t * p, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) p[i] = 0;
}

// One thread per (token, used) slot: atomically count tokens per expert.
static __global__ void k_moe_hist(const char * __restrict__ ids, int n_slots, int n_used, int n_experts,
                                  size_t nb0, size_t nb1, int32_t * __restrict__ tpe) {
    const int slot = blockIdx.x * blockDim.x + threadIdx.x;
    if (slot >= n_slots) return;
    const int i12 = slot / n_used;
    const int iex = slot % n_used;
    const int e = *(const int32_t *)(ids + (size_t)i12 * nb1 + (size_t)iex * nb0);
    // Guard a malformed expert index: a device-side out-of-bounds atomicAdd is far worse
    // than the host path's (release-stripped) assert. Well-formed ids never trip this.
    if (e >= 0 && e < n_experts) atomicAdd(&tpe[e], 1);
}

// Exclusive prefix sum over the ne02 experts. Deliberately SINGLE-THREADED: ne02 is
// small on today's MoE models (~<=256), so a parallel scan isn't worth the complexity.
// Revisit (e.g. a Blelloch scan) if a model with a much higher expert count shows up.
static __global__ void k_moe_excl_scan(const int32_t * __restrict__ in, int32_t * __restrict__ out, int n) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        int32_t acc = 0;
        for (int i = 0; i < n; i++) { out[i] = acc; acc += in[i]; }
    }
}

// One thread per (token, used) slot: scatter each slot to its expert's contiguous
// range at offsets[e] + running fill counter. Within-expert order is arbitrary
// (the ids_from_sorted inverse restores each token's position after the GEMM).
static __global__ void k_moe_scatter(const char * __restrict__ ids, int n_slots, int n_used, int ne11, int n_experts,
                                     size_t nb0, size_t nb1,
                                     const int32_t * __restrict__ offsets, int32_t * __restrict__ fill,
                                     int32_t * __restrict__ to_sorted, int32_t * __restrict__ from_sorted) {
    const int slot = blockIdx.x * blockDim.x + threadIdx.x;
    if (slot >= n_slots) return;
    const int i12 = slot / n_used;
    const int iex = slot % n_used;
    const int e = *(const int32_t *)(ids + (size_t)i12 * nb1 + (size_t)iex * nb0);
    // Same OOB guard as the histogram: offsets[e]/fill[e] and the derived write would be
    // out of bounds for a malformed expert index. Well-formed ids never trip this.
    if (e < 0 || e >= n_experts) {
        // [EP2C] skipped route (id < 0): gather a valid sorted row; the caller zeroes the slot afterwards
        from_sorted[slot] = 0;
        return;
    }
    const int pos = offsets[e] + atomicAdd(&fill[e], 1);
    to_sorted[pos]    = i12 * ne11 + (iex % ne11);  // matches host: i12*ne11 + iex%ne11
    from_sorted[slot] = pos;
}

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
// [MOE-DEVSORT-1L] Single-launch CTA counting sort + parallel warp-level exclusive prefix scan + SMEM scatter.
// Eliminates 4 kernel launches per MoE layer, the single-threaded O(E) scan, and global scratch_offsets/scratch_fill
// round-trips. Kill switch: GGML_CUDA_MOE_DEVSORT_1L=0.
static constexpr int MOE_DEVSORT_1L_TPB      = 256;
static constexpr int MOE_DEVSORT_1L_WARPS    = MOE_DEVSORT_1L_TPB / 32;
static constexpr int MOE_DEVSORT_1L_MAX_EXP  = 1024;
static constexpr int MOE_DEVSORT_1L_MAX_SLOT = 65536;

static __global__ void __launch_bounds__(MOE_DEVSORT_1L_TPB) k_moe_devsort_1l(
        const char * __restrict__ ids, int n_slots, int n_used, int ne11, int n_experts,
        size_t nb0, size_t nb1,
        int32_t * __restrict__ to_sorted, int32_t * __restrict__ from_sorted,
        int32_t * __restrict__ tpe_dev) {
    extern __shared__ int32_t smem[];
    int32_t * s_tpe  = smem;
    int32_t * s_off  = smem + n_experts;
    int32_t * s_warp = smem + 2 * n_experts; // MOE_DEVSORT_1L_WARPS + 1 ints

    const int tid     = threadIdx.x;
    const int lane    = tid & 31;
    const int warp_id = tid >> 5;

    // 1. Zero shared histogram
    for (int e = tid; e < n_experts; e += MOE_DEVSORT_1L_TPB) {
        s_tpe[e] = 0;
    }
    __syncthreads();

    // 2. Shared-memory histogram over all (token, used) slots
    for (int slot = tid; slot < n_slots; slot += MOE_DEVSORT_1L_TPB) {
        const int i12 = slot / n_used;
        const int iex = slot % n_used;
        const int e = *(const int32_t *)(ids + (size_t)i12 * nb1 + (size_t)iex * nb0);
        if (e >= 0 && e < n_experts) {
            atomicAdd(&s_tpe[e], 1);
        }
    }
    __syncthreads();

    // 3. Parallel warp-level exclusive prefix scan across experts in 256-wide chunks
    int32_t running_base = 0;
    for (int base = 0; base < n_experts; base += MOE_DEVSORT_1L_TPB) {
        const int     e   = base + tid;
        const int32_t val = (e < n_experts) ? s_tpe[e] : 0;
        if (e < n_experts) {
            tpe_dev[e] = val;
        }
        int32_t w_inc = val;
#pragma unroll
        for (int d = 1; d < 32; d <<= 1) {
            const int32_t n = __shfl_up_sync(0xffffffffu, w_inc, d);
            if (lane >= d) {
                w_inc += n;
            }
        }
        const int32_t w_excl = w_inc - val;
        if (lane == 31) {
            s_warp[warp_id] = w_inc;
        }
        __syncthreads();

        if (warp_id == 0) {
            const int32_t wt0 = (lane < MOE_DEVSORT_1L_WARPS) ? s_warp[lane] : 0;
            int32_t wt = wt0;
#pragma unroll
            for (int d = 1; d < MOE_DEVSORT_1L_WARPS; d <<= 1) {
                const int32_t n = __shfl_up_sync(0xffffffffu, wt, d);
                if (lane >= d) {
                    wt += n;
                }
            }
            if (lane < MOE_DEVSORT_1L_WARPS) {
                s_warp[lane] = wt - wt0;
            }
            if (lane == MOE_DEVSORT_1L_WARPS - 1) {
                s_warp[MOE_DEVSORT_1L_WARPS] = wt;
            }
        }
        __syncthreads();

        if (e < n_experts) {
            s_off[e] = running_base + s_warp[warp_id] + w_excl;
        }
        running_base += s_warp[MOE_DEVSORT_1L_WARPS];
        __syncthreads();
    }

    // 4. Scatter directly using s_off[e] as an in-SMEM running cursor (zero global fill traffic)
    for (int slot = tid; slot < n_slots; slot += MOE_DEVSORT_1L_TPB) {
        const int i12 = slot / n_used;
        const int iex = slot % n_used;
        const int e = *(const int32_t *)(ids + (size_t)i12 * nb1 + (size_t)iex * nb0);
        if (e < 0 || e >= n_experts) {
            from_sorted[slot] = 0;
            continue;
        }
        const int pos = atomicAdd(&s_off[e], 1);
        to_sorted[pos]    = i12 * ne11 + (iex % ne11);
        from_sorted[slot] = pos;
    }
}
#endif

void ggml_cuda_moe_build_sorted_ids(
        const void * ids, int ne12, int n_expert_used, int ne02, int ne11,
        size_t ids_nb0, size_t ids_nb1,
        int32_t * ids_to_sorted, int32_t * ids_from_sorted,
        int32_t * tokens_per_expert_dev,
        int32_t * scratch_offsets, int32_t * scratch_fill,
        cudaStream_t stream) {
    if (ne02 <= 0) {
        return;
    }
    const int n_slots = ne12 * n_expert_used;
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    static const bool devsort_1l = [] {
        const char * e = getenv("GGML_CUDA_MOE_DEVSORT_1L");
        return (e == nullptr || e[0] == '\0') ? !ggml_defaults_legacy() : atoi(e) != 0;
    }();
    if (devsort_1l && ne02 <= MOE_DEVSORT_1L_MAX_EXP && n_slots <= MOE_DEVSORT_1L_MAX_SLOT) {
        static std::atomic<bool> logged{false};
        if (!logged.exchange(true, std::memory_order_relaxed)) {
            GGML_LOG_INFO("%s: [MOE-DEVSORT-1L] ENGAGED single-launch CTA counting sort (experts=%d, slots=%d)\n",
                __func__, ne02, n_slots);
        }
        const size_t smem_bytes = (size_t)(2 * ne02 + MOE_DEVSORT_1L_WARPS + 1) * sizeof(int32_t);
        k_moe_devsort_1l<<<1, MOE_DEVSORT_1L_TPB, smem_bytes, stream>>>(
            (const char *)ids, n_slots, n_expert_used, ne11, ne02, ids_nb0, ids_nb1,
            ids_to_sorted, ids_from_sorted, tokens_per_expert_dev);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
#endif
    const int TPB = 256;
    const dim3 g_experts((ne02 + TPB - 1) / TPB);
    const dim3 g_slots((n_slots + TPB - 1) / TPB);

    k_moe_zero_i32<<<g_experts, TPB, 0, stream>>>(tokens_per_expert_dev, ne02);
    k_moe_zero_i32<<<g_experts, TPB, 0, stream>>>(scratch_fill, ne02);

    k_moe_hist<<<g_slots, TPB, 0, stream>>>(
        (const char *)ids, n_slots, n_expert_used, ne02, ids_nb0, ids_nb1, tokens_per_expert_dev);

    k_moe_excl_scan<<<1, 1, 0, stream>>>(tokens_per_expert_dev, scratch_offsets, ne02);

    k_moe_scatter<<<g_slots, TPB, 0, stream>>>(
        (const char *)ids, n_slots, n_expert_used, ne11, ne02, ids_nb0, ids_nb1,
        scratch_offsets, scratch_fill, ids_to_sorted, ids_from_sorted);

    CUDA_CHECK(cudaGetLastError());
}
