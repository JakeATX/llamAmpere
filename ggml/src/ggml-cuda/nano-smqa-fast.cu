// Fast bit-exact Ampere (sm_80+) kernels for GGML_OP_SPARSE_MQA (Mistral 5 Nano).
// Lever 1: GGML_CUDA_NANO_SMQA_MERGE=1 (default OFF)
//   Replaces the (T, ns) merge grid with (16, T, ns) so all 16 query heads run in parallel across SMs,
//   stages m[nsplit]/l[nsplit]/w[nsplit] once in warp 0 (1 __syncthreads(), 1 expf per split instead of 256),
//   and preserves exact j = 0..nsplit-1 FP32 accumulation order (0-ULP bit-identical to stock smqa_merge_kernel).

#include "nano-smqa-fast.cuh"
#include "../ggml-sparse-mqa.h"

#include <algorithm>
#include <atomic>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace {

constexpr int NANO_SMQA_D          = 256;
constexpr int NANO_SMQA_H          = 16;
constexpr int NANO_SMQA_THREADS    = 256;
constexpr int NANO_SMQA_PART       = NANO_SMQA_H * NANO_SMQA_D + 2 * NANO_SMQA_H;
constexpr int NANO_SMQA_MAX_NSPLIT = 32;

static bool nano_smqa_parse_env_on(const char * val) {
    if (val == nullptr || val[0] == '\0') {
        return false;
    }
    char lo[8] = {};
    for (size_t i = 0; val[i] != '\0' && i + 1 < sizeof(lo); ++i) {
        const char c = val[i];
        lo[i] = (c >= 'A' && c <= 'Z') ? (char) (c + ('a' - 'A')) : c;
    }
    if (std::strcmp(lo, "0") == 0 || std::strcmp(lo, "off") == 0 ||
        std::strcmp(lo, "false") == 0 || std::strcmp(lo, "no") == 0) {
        return false;
    }
    if (std::strcmp(lo, "on") == 0 || std::strcmp(lo, "true") == 0 || std::strcmp(lo, "yes") == 0) {
        return true;
    }
    char * end = nullptr;
    const long v = std::strtol(val, &end, 10);
    return end != val && *end == '\0' && v != 0;
}

static bool nano_smqa_merge_enabled() {
    static const bool on = nano_smqa_parse_env_on(std::getenv("GGML_CUDA_NANO_SMQA_MERGE"));
    return on;
}

static bool nano_smqa_sort_enabled() {
    static const bool on = nano_smqa_parse_env_on(std::getenv("GGML_CUDA_NANO_SMQA_SORT"));
    return on;
}

static std::atomic<bool> g_nano_smqa_merge_logged{false};
static std::atomic<bool> g_nano_smqa_sort_logged{false};

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

static __device__ __forceinline__ bool nano_smqa_stream_ok(
        const ggml_cuda_nano_smqa_params & prm,
        const int32_t * dd) {
    const int64_t S   = dd[GGML_SJKVARN_DESC_S];
    const int64_t cap = dd[GGML_SJKVARN_DESC_CAP];
    const int64_t B   = dd[GGML_SJKVARN_DESC_B];
    const int64_t N   = dd[GGML_SJKVARN_DESC_N];
    if (S < 0 || cap < 0 || B < S || N < 0 || S + cap > prm.k_rows || N > B + cap) {
        return false;
    }
    if (S > 0 && dd[GGML_SJKVARN_DESC_SINK_TYPE] == GGML_TYPE_F16) {
        if ((S + cap) * (int64_t) prm.nbk1 + S * NANO_SMQA_D * 2 > prm.k_span ||
            (S + cap) * (int64_t) prm.nbv1 + S * NANO_SMQA_D * 2 > prm.v_span) {
            return false;
        }
    }
    if (B > S) {
        if (prm.body == nullptr || dd[GGML_SJKVARN_DESC_G] != prm.group || dd[GGML_SJKVARN_DESC_D] != NANO_SMQA_D ||
            (B - S) % prm.group != 0 || dd[GGML_SJKVARN_DESC_BODY_TYPE] != 0 || dd[GGML_SJKVARN_DESC_RECBYTES] != prm.rec_bytes) {
            return false;
        }
        const int64_t n_groups = (B - S) / prm.group;
        if (dd[GGML_SJKVARN_DESC_TABLE] ? n_groups > (int64_t) prm.desc_len - GGML_SJKVARN_DESC_N_ENTRIES : n_groups > prm.n_rec) {
            return false;
        }
    }
    return true;
}

// Fast causal filter + ascending sort for one query's picks.
// Fast path: 1 hardware __syncthreads_and verifies already-sorted keys (100% of calls after k_topk_hist12_finalize)
// and skips all 66 bitonic barriers. Unsorted fallback uses warp-shuffle register bitonic for all j <= 16.
// Valid count is computed via the unique sorted boundary with zero atomicAdd.
static __global__ void __launch_bounds__(1024) k_nano_smqa_sort(
        const ggml_cuda_nano_smqa_params prm,
        int32_t * __restrict__ out,
        int32_t * __restrict__ counts,
        const int P) {
    extern __shared__ int32_t keys[];
    __shared__ int ok_stream;

    const int t    = (int) blockIdx.x;
    const int s    = (int) blockIdx.y;
    const int tid  = (int) threadIdx.x;
    const int nth  = (int) blockDim.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    const int32_t * dd = (const int32_t *) (prm.desc + (size_t) s * prm.nbd1);
    const int limit = (int) min((int64_t) dd[GGML_SJKVARN_DESC_N], (int64_t) dd[GGML_SJKVARN_DESC_QPOS0] + t + 1);
    const int32_t * pi = (const int32_t *) (prm.idx + (size_t) t * prm.nbi1 + (size_t) s * prm.nbi3);

    if (tid == 0) {
        ok_stream = nano_smqa_stream_ok(prm, dd) ? 1 : 0;
    }
    __syncthreads();

    const int ok = ok_stream;
    for (int i = tid; i < P; i += nth) {
        const int p = i < prm.topk ? pi[i] : -1;
        keys[i] = (ok && p >= 0 && p < limit) ? p : INT_MAX;
    }
    __syncthreads();

    bool sorted_ok = true;
    for (int i = tid; i < P - 1; i += nth) {
        if (keys[i] > keys[i + 1]) {
            sorted_ok = false;
        }
    }
    const bool already_sorted = (__syncthreads_and(sorted_ok) != 0);

    if (!already_sorted) {
        // Phase 1: intra-warp stages kk = 2 .. min(P, 32) in registers
        const int p_warp_max = P < 32 ? P : 32;
        for (int base = warp * 32; base < P; base += nth) {
            const int idx = base + lane;
            int val = (idx < P) ? keys[idx] : INT_MAX;
            for (int kk = 2; kk <= p_warp_max; kk <<= 1) {
                const bool up = ((idx & kk) == 0);
                for (int j = kk >> 1; j > 0; j >>= 1) {
                    const int other = __shfl_xor_sync(0xffffffffu, val, j);
                    const bool keep_min = ((lane & j) == 0) ? up : !up;
                    val = keep_min ? min(val, other) : max(val, other);
                }
            }
            if (idx < P) {
                keys[idx] = val;
            }
        }
        __syncthreads();

        // Phase 2: inter-warp stages kk = 64 .. P
        for (int kk = 64; kk <= P; kk <<= 1) {
            for (int j = kk >> 1; j >= 32; j >>= 1) {
                for (int i = tid; i < P; i += nth) {
                    const int ixj = i ^ j;
                    if (ixj > i) {
                        const int a = keys[i];
                        const int b = keys[ixj];
                        const bool up = (i & kk) == 0;
                        if ((a > b) == up) {
                            keys[i]   = b;
                            keys[ixj] = a;
                        }
                    }
                }
                __syncthreads();
            }

            // Intra-warp finish j = 16, 8, 4, 2, 1 in registers
            for (int base = warp * 32; base < P; base += nth) {
                const int idx = base + lane;
                int val = keys[idx];
                const bool up = ((idx & kk) == 0);
#pragma unroll
                for (int j = 16; j > 0; j >>= 1) {
                    const int other = __shfl_xor_sync(0xffffffffu, val, j);
                    const bool keep_min = ((lane & j) == 0) ? up : !up;
                    val = keep_min ? min(val, other) : max(val, other);
                }
                keys[idx] = val;
            }
            __syncthreads();
        }
    }

    int32_t * o = out + (size_t) (s * prm.T + t) * P;
    for (int i = tid; i < P; i += nth) {
        const int v = keys[i];
        o[i] = v;
        if (v != INT_MAX && (i == P - 1 || keys[i + 1] == INT_MAX)) {
            counts[s * prm.T + t] = i + 1;
        }
    }
    if (tid == 0 && keys[0] == INT_MAX) {
        counts[s * prm.T + t] = 0;
    }
}

// Grid: (NANO_SMQA_H=16, T, ns), Block: 256 (d = channel 0..255).
// Requires 1 < nsplit <= 32.
static __global__ void __launch_bounds__(NANO_SMQA_THREADS, 4) k_nano_smqa_merge(
        const ggml_cuda_nano_smqa_params prm,
        const float * __restrict__ part,
        const int nsplit) {
    const int h = (int) blockIdx.x;
    const int t = (int) blockIdx.y;
    const int s = (int) blockIdx.z;
    const int d = (int) threadIdx.x;

    const float * base = part + (size_t) (s * prm.T + t) * (size_t) nsplit * NANO_SMQA_PART;

    __shared__ float s_m[NANO_SMQA_MAX_NSPLIT];
    __shared__ float s_l[NANO_SMQA_MAX_NSPLIT];
    __shared__ float s_w[NANO_SMQA_MAX_NSPLIT];
    __shared__ float s_M;
    __shared__ float s_den;

    if (d < 32) {
        const bool active = d < nsplit;
        const float mj = active ? base[(size_t) d * NANO_SMQA_PART + NANO_SMQA_H * NANO_SMQA_D + h] : -INFINITY;
        const float lj = active ? base[(size_t) d * NANO_SMQA_PART + NANO_SMQA_H * NANO_SMQA_D + NANO_SMQA_H + h] : 0.0f;
        s_m[d] = mj;
        s_l[d] = lj;
        __syncwarp();

        float M = -INFINITY;
        if (d == 0) {
            for (int j = 0; j < nsplit; ++j) {
                M = fmaxf(M, s_m[j]);
            }
            s_M = M;
        }
        M = __shfl_sync(0xffffffffu, M, 0);

        const float wj = (active && M != -INFINITY && mj != -INFINITY) ? expf(mj - M) : 0.0f;
        s_w[d] = wj;
        __syncwarp();

        if (d == 0) {
            float den = 0.0f;
            if (M != -INFINITY) {
                for (int j = 0; j < nsplit; ++j) {
                    if (s_m[j] != -INFINITY) {
                        den += s_w[j] * s_l[j];
                    }
                }
            }
            s_den = den;
        }
    }
    __syncthreads();

    const float M   = s_M;
    const float den = s_den;
    float num = 0.0f;
    if (M != -INFINITY) {
        const float * p_col = base + (size_t) h * NANO_SMQA_D + d;
        for (int j = 0; j < nsplit; ++j) {
            if (s_m[j] != -INFINITY) {
                num += s_w[j] * p_col[(size_t) j * NANO_SMQA_PART];
            }
        }
    }
    *(float *) (prm.dst + (size_t) h * prm.nbo1 + (size_t) t * prm.nbo2 + (size_t) s * prm.nbo3 + (size_t) d * sizeof(float)) =
        den > 0.0f ? num / den : 0.0f;
}

#endif // !GGML_USE_HIP && !GGML_USE_MUSA

} // namespace

bool ggml_cuda_nano_smqa_sort_try(
        ggml_backend_cuda_context & ctx,
        const ggml_cuda_nano_smqa_params & prm,
        int32_t * out,
        int32_t * counts,
        int P,
        int ns,
        cudaStream_t stream) {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    GGML_UNUSED_VARS(ctx, prm, out, counts, P, ns, stream);
    return false;
#else
    if (!nano_smqa_sort_enabled()) {
        return false;
    }
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (cc < GGML_CUDA_CC_AMPERE || P < 2 || (P & (P - 1)) != 0 || P > 4096) {
        return false;
    }

    if (!g_nano_smqa_sort_logged.exchange(true, std::memory_order_relaxed)) {
        fprintf(stderr, "[NANO-SMQA-SORT] engaged device=%d T=%d ns=%d topk=%d P=%d\n",
                ctx.device, prm.T, ns, prm.topk, P);
    }

    const int nth = std::min(1024, std::max(32, P / 2));
    k_nano_smqa_sort<<<dim3(prm.T, ns), nth, (size_t) P * sizeof(int32_t), stream>>>(prm, out, counts, P);
    CUDA_CHECK(cudaGetLastError());
    return true;
#endif
}

bool ggml_cuda_nano_smqa_merge_try(
        ggml_backend_cuda_context & ctx,
        const ggml_cuda_nano_smqa_params & prm,
        const float * part,
        int nsplit,
        int ns,
        cudaStream_t stream) {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    GGML_UNUSED_VARS(ctx, prm, part, nsplit, ns, stream);
    return false;
#else
    if (!nano_smqa_merge_enabled()) {
        return false;
    }
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (cc < GGML_CUDA_CC_AMPERE || nsplit <= 1 || nsplit > NANO_SMQA_MAX_NSPLIT) {
        return false;
    }

    if (!g_nano_smqa_merge_logged.exchange(true, std::memory_order_relaxed)) {
        fprintf(stderr, "[NANO-SMQA-MERGE] engaged device=%d T=%d ns=%d nsplit=%d\n",
                ctx.device, prm.T, ns, nsplit);
    }

    k_nano_smqa_merge<<<dim3(NANO_SMQA_H, prm.T, ns), NANO_SMQA_THREADS, 0, stream>>>(prm, part, nsplit);
    CUDA_CHECK(cudaGetLastError());
    return true;
#endif
}
