// Split-K dense Q8_0 f16 tensor-core matmul for few-row, long-K shapes at T = 4..8 (see q8tc-kern.cuh).
// Opt-in GGML_CUDA_Q8TC_SK=1 (default off; unset preserves base behavior and host order bit for bit).
#include "q8tc-sk.cuh"
#include "q8tc.cuh"
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
#include "q8tc-kern.cuh"
#endif

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdlib>

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

static constexpr int Q8TC_SK_MAX_S = 16;

static bool q8tc_sk_enabled() {
    static const bool on = [] { const char * e = getenv("GGML_CUDA_Q8TC_SK"); return e && atoi(e) == 1; }();
    return on;
}

static bool q8tc_sk_pipe() {
    static const bool on = [] { const char * e = getenv("GGML_CUDA_Q8TC_PIPE"); return e && atoi(e) == 1; }();
    return on;
}

template <int NW, bool HILO, int MINB>
static __global__ void __launch_bounds__(32*NW, MINB) k_q8tc3_sk(
        const q8a16_args a, const int nb, const int T, const int nsplits, float4 * __restrict__ part) {
    q8tc3_dev<NW, HILO, false, false, false, true>(a, nb, T, nullptr, nsplits, part);
}

// Deterministic fixed-order reduction over S split-K partials: one warp per 16-row tile, no atomics.
static __global__ void __launch_bounds__(32) k_q8tc_sk_combine(
        const float4 * __restrict__ part,
        float * __restrict__ dst,
        const int nr,
        const int T,
        const int64_t sd,
        const int nsplits) {
    const int tile = (int) blockIdx.x;
    const int lane = (int) threadIdx.x;
    const float4 * p = part + (size_t) tile * (size_t) nsplits * 32 + lane;
    float4 acc = p[0];
    for (int sp = 1; sp < nsplits; ++sp) {
        const float4 v = p[(size_t) sp * 32];
        acc.x += v.x;
        acc.y += v.y;
        acc.z += v.z;
        acc.w += v.w;
    }
    const int gid = lane >> 2;
    const int tig = lane & 3;
    const int r0 = tile * 16 + gid;
    const int r1 = r0 + 8;
    const int c0 = 2 * tig;
    const int c1 = c0 + 1;
    if (r0 < nr) {
        if (c0 < T) { dst[(int64_t) c0 * sd + r0] = acc.x; }
        if (c1 < T) { dst[(int64_t) c1 * sd + r0] = acc.y; }
    }
    if (r1 < nr) {
        if (c0 < T) { dst[(int64_t) c0 * sd + r1] = acc.z; }
        if (c1 < T) { dst[(int64_t) c1 * sd + r1] = acc.w; }
    }
}

template <int NW, bool HILO, int MINB>
static void q8tc_sk_launch(const q8a16_args & a, int T, int nb, int ntiles, int nsplits, int mode, float4 * part, cudaStream_t st) {
    const size_t smem = (size_t) NW * 16 * 68 * sizeof(uint32_t);
    static std::atomic<bool> logged{false};
    if (!logged.exchange(true, std::memory_order_relaxed)) {
        cudaFuncAttributes attr{};
        int cta_sm = -1;
        const int regs = cudaFuncGetAttributes(&attr, k_q8tc3_sk<NW, HILO, MINB>) == cudaSuccess ? attr.numRegs : -1;
        if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&cta_sm, k_q8tc3_sk<NW, HILO, MINB>, 32 * NW, smem) != cudaSuccess) {
            cta_sm = -1;
        }
        GGML_LOG_INFO("Q8TC SK: K=%d rows=%d T=%d S=%d NW=%d mode=%d regs=%d smem=%zu CTAs/SM=%d\n",
                nb * QK8_0, a.nrows[0], T, nsplits, NW, mode, regs, smem, cta_sm);
    }
    const dim3 grid((unsigned) ntiles, (unsigned) nsplits, 1);
    k_q8tc3_sk<NW, HILO, MINB><<<grid, 32 * NW, smem, st>>>(a, nb, T, nsplits, part);
    k_q8tc_sk_combine<<<(unsigned) ntiles, 32, 0, st>>>(part, a.dst[0], a.nrows[0], T, a.sd[0], nsplits);
}

bool ggml_cuda_q8tc_sk_try(ggml_backend_cuda_context & ctx, q8a16_args & a, int T, int nb, const ggml_tensor * w, bool group) {
    if (!q8tc_sk_enabled()) {
        return false;
    }
    if (group || a.n != 1 || ggml_cuda_q8tc_ia() || q8tc_sk_pipe()) {
        return false;
    }
    if (nb < 8 || nb % 8 != 0 || a.nrows[0] < 1 || a.nrows[0] > 16384) {
        return false;
    }
    const int nsm = ggml_cuda_info().devices[ctx.device].nsm;
    const int nch = nb / 8;
    const int nr = a.nrows[0];
    const int ntiles = (nr + 15) / 16;
    // 4*nsm = 2 waves at stock NW=6 (2 CTAs/SM) and 1 full wave at stock NW=3 (4 CTAs/SM, 12 warps/SM).
    const int target_ctas = 4 * nsm;
    if (nsm < 1 || ntiles >= target_ctas || nch < 6) {
        return false;
    }
    int nsplits = (target_ctas + ntiles - 1) / ntiles;
    const int max_s = std::min(Q8TC_SK_MAX_S, nch / 3);
    if (nsplits > max_s) {
        nsplits = max_s;
    }
    // Avoid 4..5 chunks/split on NW=3 (idle warps on iter 2) when S-1 divides nch into multiples of 3 chunks (e.g. K=3072 -> S=2, 6 chunks).
    if (nsplits > 2 && nch / nsplits < 6 && (nch % (nsplits - 1) == 0) && ((nch / (nsplits - 1)) % 3 == 0)) {
        --nsplits;
    }
    if (nsplits < 2) {
        return false;
    }
    const int min_ch = nch / nsplits;
    const bool use_nw6 = min_ch > 9;
    const int nw = use_nw6 ? 6 : 3;
    if (min_ch < nw) {
        return false;
    }
    const int mode = ggml_cuda_q8tc_prep(ctx, a, T, nb, w, group);
    if (mode == 0) {
        return false;
    }
    ggml_cuda_pool_alloc<float> part_buf(ctx.pool(), (size_t) ntiles * (size_t) nsplits * 128);
    if (part_buf.get() == nullptr || (uintptr_t) part_buf.get() % 16 != 0) {
        return false;
    }
    float4 * part = reinterpret_cast<float4 *>(part_buf.get());
    cudaStream_t st = ctx.stream();
    if (mode == 1) {
        use_nw6 ? q8tc_sk_launch<6, false, 2>(a, T, nb, ntiles, nsplits, mode, part, st)
                : q8tc_sk_launch<3, false, 4>(a, T, nb, ntiles, nsplits, mode, part, st);
    } else {
        use_nw6 ? q8tc_sk_launch<6, true,  2>(a, T, nb, ntiles, nsplits, mode, part, st)
                : q8tc_sk_launch<3, true,  4>(a, T, nb, ntiles, nsplits, mode, part, st);
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}

#else

bool ggml_cuda_q8tc_sk_try(ggml_backend_cuda_context &, q8a16_args &, int, int, const ggml_tensor *, bool) {
    return false;
}

#endif
