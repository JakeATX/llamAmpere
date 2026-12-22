// Fast bit-exact Ampere (sm_80+) kernels for GGML_OP_SPARSE_MQA (Mistral 5 Nano).
// Lever 1: GGML_CUDA_NANO_SMQA_MERGE=1 (default OFF)
//   Replaces the (T, ns) merge grid with (16, T, ns) so all 16 query heads run in parallel across SMs,
//   stages m[nsplit]/l[nsplit]/w[nsplit] once in warp 0 (1 __syncthreads(), 1 expf per split instead of 256),
//   and preserves exact j = 0..nsplit-1 FP32 accumulation order (0-ULP bit-identical to stock smqa_merge_kernel).

#include "nano-smqa-fast.cuh"

#include <atomic>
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

static std::atomic<bool> g_nano_smqa_merge_logged{false};

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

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
