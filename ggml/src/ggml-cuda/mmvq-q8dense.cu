// Batch-1 Q8_0 x F32 decode. Preserve Q8A16's eight-product FMA chains, scale application and XOR reduction.
#include "mmvq-q8dense.cuh"
#include "q8p.cuh"
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
#include "q8a16-kern.cuh"
#endif
#include "ggml-impl.h"

#include <algorithm>
#include <atomic>
#include <climits>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>

static_assert(sizeof(block_q8_0) == 34, "mmvq-q8dense: unexpected block_q8_0 size");
static_assert(QK8_0 == 32 && QK8_1 == 32, "mmvq-q8dense: unexpected QK8 size");

static constexpr int Q8DENSE_PERSISTENT_MAX_NB = 128;
static constexpr int Q8DENSE_SK_MAX_SPLITS     = 16;

bool ggml_cuda_q8dense_enabled() {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    return false;
#else
    static const bool on = []() {
        const bool req = ggml_nano_q8mv_parse_env(getenv("LLAMA_NANO_Q8MV"));
        const bool q8p = ggml_nano_q8mv_q8p_env_on(getenv("GGML_CUDA_Q8P"));
        if (req && q8p) {
            GGML_LOG_WARN("LLAMA_NANO_Q8MV=1 disabled because GGML_CUDA_Q8P is active (simultaneous Q8P + NANO_Q8MV unsupported)\n");
            return false;
        }
        if (!req) {
            return false;
        }
        const auto in = ggml_nano_q8mv_read_env_inputs();
        const auto st = ggml_nano_q8mv_eval_env(&in);
        return ggml_nano_q8mv_f32_decode(&st);
    }();
    return on;
#endif
}

bool ggml_cuda_q8dense_splitk_enabled() {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    return false;
#else
    static const bool on = ggml_nano_q8mv_parse_env(getenv("LLAMA_NANO_Q8MV_SPLITK"));
    return on;
#endif
}

bool ggml_cuda_q8dense_device_ok_id(int device) {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    GGML_UNUSED(device);
    return false;
#else
    if (device < 0 || device >= ggml_cuda_info().device_count) {
        return false;
    }
    const auto & info = ggml_cuda_info().devices[device];
    // Require both runtime cc >= Ampere AND Ampere+ compiled device code.
    // Fail closed when __CUDA_ARCH_LIST__ is unavailable rather than falling back to runtime cc.
#if defined(__CUDA_ARCH_LIST__)
    const int compiled_cc = ggml_cuda_highest_compiled_arch(info.cc);
#else
    const int compiled_cc = -1;
#endif
    return info.cc >= GGML_CUDA_CC_AMPERE &&
           compiled_cc >= GGML_CUDA_CC_AMPERE &&
           ampere_mma_available(info.cc) &&
           ggml_nano_q8mv_arch_ok(info.cc, compiled_cc, info.warp_size);
#endif
}

bool ggml_cuda_q8dense_weight_ok(const ggml_tensor * w, const ggml_tensor * mm) {
    if (w == nullptr || w->type != GGML_TYPE_Q8_0) {
        return false;
    }
    if (!ggml_nano_q8mv_op_allowed(w, mm)) {
        return false;
    }
    if (ggml_cuda_q8p_touches(w)) {
        return false;
    }
    if (w->buffer == nullptr || ggml_backend_buffer_get_usage(w->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE) {
        return false;
    }
    const int64_t K = w->ne[0];
    const int64_t M = w->ne[1];
    if (K < 256 || (K % 256) != 0 || K > (int64_t) INT_MAX || M <= 0 || M > (int64_t) (INT_MAX - 64)) {
        return false;
    }
    if (w->ne[2] != 1 || w->ne[3] != 1) {
        return false;
    }
    const uint64_t expected_row_bytes = (uint64_t) (K / QK8_0) * (uint64_t) sizeof(block_q8_0);
    if (w->nb[0] != sizeof(block_q8_0) || (uint64_t) w->nb[1] != expected_row_bytes) {
        return false;
    }
    if (w->data != nullptr && ((uintptr_t) w->data % 16u) != 0u) {
        return false;
    }
    return true;
}

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

namespace {

struct q8d_group_args {
    const char  * vx[Q8DENSE_MAX_GROUP];
    const float * x[Q8DENSE_MAX_GROUP];
    float       * dst[Q8DENSE_MAX_GROUP];
    uint32_t      blk_end[Q8DENSE_MAX_GROUP];
    int           nrows[Q8DENSE_MAX_GROUP];
    int           n;
};

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE

static __device__ __forceinline__ float2 q8d_dot8(const block_q8_0 * w, int iq, float4 x0, float4 x1) {
    float f[8];
    q8a16_cvt4(get_int_b2(w->qs, 2*iq),     f);
    q8a16_cvt4(get_int_b2(w->qs, 2*iq + 1), f + 4);
    float p = f[0]*x0.x;
    p = fmaf(f[1], x0.y, p);
    p = fmaf(f[2], x0.z, p);
    p = fmaf(f[3], x0.w, p);
    p = fmaf(f[4], x1.x, p);
    p = fmaf(f[5], x1.y, p);
    p = fmaf(f[6], x1.z, p);
    p = fmaf(f[7], x1.w, p);
    return make_float2(__half2float(w->d), p);
}
#endif

template <int NW, int RW, bool PERSISTENT>
__launch_bounds__(32 * NW, PERSISTENT ? 10 : 8)
static __global__ void k_q8dense_single(const q8d_group_args a, const int nb, const uint32_t total_tiles) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE
    const int lane = threadIdx.x % 32;
    const int warp = threadIdx.x / 32;
    const int iq = lane & 3;
    int k = 0;
    if constexpr (!PERSISTENT) {
        while (k + 1 < a.n && blockIdx.x >= a.blk_end[k]) {
            ++k;
        }
    }
    const uint32_t start = k == 0 ? 0 : a.blk_end[k - 1];
    const int rows = a.nrows[k];
    const block_q8_0 * w = (const block_q8_0 *) a.vx[k];
    const float4 * x = (const float4 *) a.x[k];
    for (uint32_t tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        const int row = ((int) (tile - start)*NW + warp)*RW;
        if (row >= rows) {
            return;
        }
        float acc[RW] = {};
#pragma unroll 2
        for (int ib = lane >> 2; ib < nb; ib += 8) {
            const int j = ib*8 + iq*2;
            const float4 x0 = x[j], x1 = x[j + 1];
#pragma unroll
            for (int r = 0; r < RW; ++r) {
                const int rr = row + r < rows ? row + r : row;
                const float2 dp = q8d_dot8(w + (int64_t) rr*nb + ib, iq, x0, x1);
                acc[r] = fmaf(dp.x, dp.y, acc[r]);
            }
        }
#pragma unroll
        for (int r = 0; r < RW; ++r) {
            const float sum = warp_reduce_sum<32>(acc[r]);
            if (lane == r && row + r < rows) {
                a.dst[k][row + r] = sum;
            }
        }
        if constexpr (!PERSISTENT) {
            break;
        }
    }
#else
    GGML_UNUSED_VARS(a, nb, total_tiles);
    NO_DEVICE_CODE;
#endif
}

// Small matrices: compute independent dots in parallel, then feed each lane's scaled FMAs in block order.
template <int NW, int ROWS_PER_CTA>
__launch_bounds__(32 * NW, (NW == 8 ? 4 : 8))
static __global__ void k_q8dense_cta_sk(const char * vx, const float * x, float * dst, int nb, int nrows) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE
    constexpr int W = NW / ROWS_PER_CTA;
    __shared__ float2 dots[NW][32];
    const int lane = threadIdx.x % 32;
    const int warp = threadIdx.x / 32;
    const int row = (int) blockIdx.x*ROWS_PER_CTA + warp/W;
    const int iq = lane & 3;
    float acc = 0.0f;
    for (int base = 0; base < nb; base += 8*W) {
        const int ib = base + (warp % W)*8 + (lane >> 2);
        if (row < nrows && ib < nb) {
            const float4 * xp = (const float4 *) x + ib*8 + iq*2;
            dots[warp][lane] = q8d_dot8((const block_q8_0 *) vx + (int64_t) row*nb + ib, iq, xp[0], xp[1]);
        }
        __syncthreads();
        if (row < nrows && warp % W == 0) {
#pragma unroll
            for (int j = 0; j < W; ++j) {
                if (base + j*8 < nb) {
                    const float2 dp = dots[warp + j][lane];
                    acc = fmaf(dp.x, dp.y, acc);
                }
            }
        }
        __syncthreads();
    }
    if (row < nrows && warp % W == 0) {
        const float sum = warp_reduce_sum<32>(acc);
        if (lane == 0) {
            dst[row] = sum;
        }
    }
#else
    GGML_UNUSED_VARS(vx, x, dst, nb, nrows);
    NO_DEVICE_CODE;
#endif
}

// A power-of-two split owns the low bits of the stock lane index. Each CTA finishes whole FMA chains
// and only the high XOR stages. The second launch completes the low stages without reassociation.
template <int NW>
__launch_bounds__(32 * NW, (NW == 4 ? 8 : 16))
static __global__ void k_q8dense_splitk_part(const char * vx, const float * x, float * partials, int nb, int nrows, int split_k) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE
    const int row = (int) blockIdx.x*NW + threadIdx.x/32;
    if (row >= nrows) {
        return;
    }
    const int lane = threadIdx.x % 32;
    const int src = lane*split_k + blockIdx.y;
    const int iq = src & 3;
    float acc = 0.0f;
    if (src < 32) {
        for (int ib = src >> 2; ib < nb; ib += 8) {
            const float4 * xp = (const float4 *) x + ib*8 + iq*2;
            const float2 dp = q8d_dot8((const block_q8_0 *) vx + (int64_t) row*nb + ib, iq, xp[0], xp[1]);
            acc = fmaf(dp.x, dp.y, acc);
        }
    }
    for (int mask = 16 / split_k; mask; mask >>= 1) {
        acc += __shfl_xor_sync(0xffffffff, acc, mask);
    }
    if (lane == 0) {
        partials[(size_t) row*split_k + blockIdx.y] = acc;
    }
#else
    GGML_UNUSED_VARS(vx, x, partials, nb, nrows, split_k);
    NO_DEVICE_CODE;
#endif
}

static __global__ void __launch_bounds__(256) k_q8dense_splitk_reduce(
        const float * partials, float * dst, int nrows, int split_k) {
    const size_t idx = (size_t) blockIdx.x*256 + threadIdx.x;
    const size_t row = idx / split_k;
    float sum = row < (size_t) nrows ? partials[idx] : 0.0f;
    for (int mask = split_k / 2; mask; mask >>= 1) {
        sum += __shfl_xor_sync(0xffffffff, sum, mask);
    }
    if (row < (size_t) nrows && idx % split_k == 0) {
        dst[row] = sum;
    }
}

static void q8d_log_engaged_once(int device, int nsm, const ggml_tensor * w, bool split = false) {
    static std::atomic<int> trunk{-1}, head{-1}, splitk{-1};
    const bool is_head = ggml_is_nano_q8mv_head_weight(w);
    if (ggml_log_once(is_head ? head : trunk)) {
        GGML_LOG_INFO("ENGAGED LLAMA_NANO_Q8MV: batch-1 Q8_0 x F32 dense mat-vec active (dev=%d, SMs=%d, role=%s)\n",
            device, nsm, is_head ? "head" : "trunk");
    }
    if (split && ggml_log_once(splitk)) {
        GGML_LOG_INFO("ENGAGED LLAMA_NANO_Q8MV_SPLITK (dev=%d)\n", device);
    }
}

struct q8d_sk_plan {
    int split_k;
    int nw;
};

static q8d_sk_plan q8d_choose_splitk(const int nrows, const int nb, const int nsm, const bool allow_split_k) {
    q8d_sk_plan p{1, 4};
    if (!allow_split_k || nb < 32 || nrows <= 0 || nsm <= 0) {
        return p;
    }
    const int max_sk = std::min(Q8DENSE_SK_MAX_SPLITS, nb / 16);
    if (max_sk < 2) {
        return p;
    }

    int sk = 1;
    int nw = 4;
    const int64_t target_rows = 24LL * (int64_t) nsm;
    if ((int64_t) nrows < target_rows) {
        const int64_t need = (target_rows + (int64_t) nrows - 1LL) / (int64_t) nrows;
        sk = (int) std::min<int64_t>((int64_t) max_sk, std::max<int64_t>(2LL, need));
        nw = (nrows <= 1024) ? 2 : 4;
    } else if (nb > Q8DENSE_PERSISTENT_MAX_NB && nrows <= 4096) {
        const int64_t need = ((int64_t) nb + 95LL) / 96LL;
        sk = (int) std::min<int64_t>((int64_t) max_sk, std::max<int64_t>(2LL, need));
        nw = 4;
    }

    if (sk <= 1) {
        return p;
    }

    while (p.split_k * 2 <= sk) {
        p.split_k *= 2;
    }
    p.nw = nw;
    return p;
}

static bool q8d_launch_cta_sk(
        const char * vx, const float * x, float * dst,
        const int nb, const int nrows, const int nsm, cudaStream_t stream) {
    if (nrows <= 0 || nsm <= 0 || (int64_t) nrows >= 24LL * (int64_t) nsm || nb < 16) {
        return false;
    }
    if (nrows <= 384 && nb >= 64) {
        const uint32_t grid = (uint32_t) nrows;
        k_q8dense_cta_sk<8, 1><<<grid, 256, 0, stream>>>(vx, x, dst, nb, nrows);
    } else if (nrows <= 1024) {
        const uint32_t grid = (uint32_t) nrows;
        k_q8dense_cta_sk<4, 1><<<grid, 128, 0, stream>>>(vx, x, dst, nb, nrows);
    } else {
        const uint32_t grid = (uint32_t) (((uint64_t) nrows + 1ull) / 2ull);
        k_q8dense_cta_sk<4, 2><<<grid, 128, 0, stream>>>(vx, x, dst, nb, nrows);
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}

static void q8d_launch_splitk_2pass(
        const char * vx, const float * x, float * dst, float * partials,
        const int nb, const int nrows, const q8d_sk_plan & sk, cudaStream_t stream) {
    const uint32_t row_groups = (uint32_t) (((uint64_t) nrows + (uint64_t) sk.nw - 1ull) / (uint64_t) sk.nw);
    const dim3 grid(row_groups, (uint32_t) sk.split_k, 1u);
    if (sk.nw == 2) {
        k_q8dense_splitk_part<2><<<grid, 64, 0, stream>>>(vx, x, partials, nb, nrows, sk.split_k);
    } else {
        k_q8dense_splitk_part<4><<<grid, 128, 0, stream>>>(vx, x, partials, nb, nrows, sk.split_k);
    }
    CUDA_CHECK(cudaGetLastError());
    const uint32_t red_grid = (uint32_t) (((uint64_t) nrows * sk.split_k + 255ull) / 256ull);
    k_q8dense_splitk_reduce<<<red_grid, 256, 0, stream>>>(partials, dst, nrows, sk.split_k);
    CUDA_CHECK(cudaGetLastError());
}

template <int NW, int RW>
static bool q8d_launch_group_nonpers(q8d_group_args & a, const int nb, cudaStream_t stream) {
    constexpr uint64_t rpb = (uint64_t) (NW * RW);
    uint64_t blk64 = 0;
    for (int k = 0; k < a.n; ++k) {
        const uint64_t add = ((uint64_t) a.nrows[k] + rpb - 1ull) / rpb;
        if (blk64 > (uint64_t) UINT32_MAX - add) {
            return false;
        }
        blk64 += add;
        a.blk_end[k] = (uint32_t) blk64;
    }
    if (blk64 == 0) {
        return false;
    }
    k_q8dense_single<NW, RW, false><<<(uint32_t) blk64, 32 * NW, 0, stream>>>(a, nb, (uint32_t) blk64);
    CUDA_CHECK(cudaGetLastError());
    return true;
}

static std::atomic<int> g_q8d_pers_blks[GGML_CUDA_MAX_DEVICES][Q8DENSE_PERSISTENT_MAX_NB / 8 + 1];

// Query and cache resident persistent-head CTAs/SM for the actual launch geometry.
// Never queries CUDA occupancy while the stream is capturing a CUDA graph.
// Encodes cache entries via ggml_nano_q8mv_occ_encode: >0 = genuine occupancy measurement,
// <0 = cached fallback after query failure (decoded to abs() at runtime, rejected by qualification).
static int q8d_persistent_blocks_per_sm(
        const int device, const int nb, cudaStream_t stream) {
    const int slot = nb >> 3;
    const bool cacheable = device >= 0 && device < GGML_CUDA_MAX_DEVICES &&
                           slot >= 1 && slot <= (Q8DENSE_PERSISTENT_MAX_NB >> 3);
    if (cacheable) {
        const int cached = g_q8d_pers_blks[device][slot].load(std::memory_order_acquire);
        if (cached != 0) {
            return ggml_nano_q8mv_occ_decode(cached);
        }
    }

    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cap) != cudaSuccess || cap != cudaStreamCaptureStatusNone) {
        (void) cudaGetLastError();
        return 8; // conservative single-wave floor until an eager call caches real occupancy
    }

    int cur_dev = -1;
    if (cudaGetDevice(&cur_dev) != cudaSuccess || cur_dev != device) {
        (void) cudaGetLastError();
        return 8;
    }

    int active_blks = 0;
    const bool measured = (cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &active_blks, k_q8dense_single<4, 2, true>, 128, 0) == cudaSuccess && active_blks > 0);
    if (!measured) {
        (void) cudaGetLastError();
        active_blks = 8;
    }

    if (cacheable) {
        g_q8d_pers_blks[device][slot].store(
            ggml_nano_q8mv_occ_encode(active_blks, measured), std::memory_order_release);
    }
    return active_blks;
}

static bool q8d_launch_single_or_group_non_sk(
        q8d_group_args & a, const int nb, const int64_t total_rows, const int device, const int nsm,
        cudaStream_t stream, ggml_backend_cuda_context * ctx_stats) {
    // Tall single matrix (e.g. output.weight 262,144 x 3,072): persistent grid reuses the weight and activation pointers.
    if (a.n == 1 && total_rows > 65536 && nb <= Q8DENSE_PERSISTENT_MAX_NB) {
        constexpr int NW = 4;
        constexpr int RW = 2;
        const uint64_t tiles64 = ((uint64_t) a.nrows[0] + (uint64_t) (NW * RW) - 1ull) / (uint64_t) (NW * RW);
        if (tiles64 == 0 || tiles64 > (uint64_t) UINT32_MAX) {
            return false;
        }
        const int      active_blks = q8d_persistent_blocks_per_sm(device, nb, stream);
        const uint64_t resident64  = std::max<uint64_t>(1ull, (uint64_t) active_blks * (uint64_t) std::max(1, nsm));
        const uint32_t total_tiles = (uint32_t) tiles64;
        const uint32_t grid        = (uint32_t) std::min<uint64_t>(tiles64, std::min<uint64_t>(resident64, (uint64_t) UINT32_MAX));
        a.blk_end[0] = total_tiles;
        k_q8dense_single<NW, RW, true><<<grid, 32 * NW, 0, stream>>>(a, nb, total_tiles);
        CUDA_CHECK(cudaGetLastError());
        if (ctx_stats != nullptr) {
            ctx_stats->fusion_stats.nano_q8mv_persistent++;
        }
        return true;
    }

    if (total_rows <= 3584) {
        return q8d_launch_group_nonpers<4, 1>(a, nb, stream);
    }
    return q8d_launch_group_nonpers<4, 2>(a, nb, stream);
}

static bool q8d_ranges_overlap(const ggml_tensor * a, const ggml_tensor * b) {
    if (a == nullptr || b == nullptr || a->data == nullptr || b->data == nullptr) {
        return false;
    }
    const uintptr_t a0 = (uintptr_t) a->data;
    const uintptr_t b0 = (uintptr_t) b->data;
    const uintptr_t a1 = a0 + ggml_nbytes(a);
    const uintptr_t b1 = b0 + ggml_nbytes(b);
    return a0 < b1 && b0 < a1;
}

static bool q8d_src1_dst_ok(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst) {
    if (src1 == nullptr || dst == nullptr) {
        return false;
    }
    if (ggml_cuda_q8p_touches(src1) || ggml_cuda_q8p_touches(dst)) {
        return false;
    }
    if (src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return false;
    }
    if (src1->ne[0] != src0->ne[0] || src1->ne[1] != 1 || src1->ne[2] != 1 || src1->ne[3] != 1) {
        return false;
    }
    if (dst->ne[0] != src0->ne[1] || dst->ne[1] != 1 || dst->ne[2] != 1 || dst->ne[3] != 1) {
        return false;
    }
    if (src1->nb[0] != sizeof(float) || dst->nb[0] != sizeof(float) || src1->nb[1] % 16 || dst->nb[1] % sizeof(float)) {
        return false;
    }
    if (src1->data != nullptr && ((uintptr_t) src1->data % 16u) != 0u) {
        return false;
    }
    if (dst->data != nullptr && ((uintptr_t) dst->data % alignof(float)) != 0u) {
        return false;
    }
    return true;
}

} // namespace

bool ggml_cuda_q8dense_mul_mat(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        ggml_tensor       * dst,
        bool                force_enable) {
    if ((!force_enable && !ggml_cuda_q8dense_enabled()) || !ggml_cuda_q8dense_device_ok_id(ctx.device)) {
        return false;
    }
    if (!ggml_cuda_q8dense_weight_ok(src0, dst) || !q8d_src1_dst_ok(src0, src1, dst)) {
        return false;
    }
    if (src0->data == nullptr || src1->data == nullptr || dst->data == nullptr ||
            q8d_ranges_overlap(dst, src1)) {
        return false;
    }

    const int nsm   = ggml_cuda_info().devices[ctx.device].nsm;
    const int nb    = (int) (src0->ne[0] / QK8_0);
    const int nrows = (int) src0->ne[1];
    cudaStream_t stream = ctx.stream();


    // Opt-in 2-kernel stream-ordered cross-CTA split-K (LLAMA_NANO_Q8MV_SPLITK=1, default OFF).
    // Disabled under borrowed scratch (MTP scratch pool is not sized for split-K partials).
    const bool allow_sk = ggml_cuda_q8dense_splitk_enabled() && !ctx.scratch_borrowed;
    const q8d_sk_plan sk = q8d_choose_splitk(nrows, nb, nsm, allow_sk);

    // A legacy pool miss can allocate or evict during recapture. Keep its captured path scratch-free.
    cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
    if (sk.split_k > 1 && (!ggml_cuda_info().devices[ctx.device].vmm || ggml_cuda_pool_debug_enabled())) {
        CUDA_CHECK(cudaStreamIsCapturing(stream, &capture));
    }
    if (sk.split_k > 1 && capture == cudaStreamCaptureStatusNone) {
        ggml_cuda_pool_alloc<float> partials(ctx.pool(), (size_t) sk.split_k * (size_t) nrows);
        q8d_launch_splitk_2pass(
            (const char *) src0->data, (const float *) src1->data, (float *) dst->data,
            partials.get(), nb, nrows, sk, stream);
        q8d_log_engaged_once(ctx.device, nsm, src0, true);
        ctx.fusion_stats.nano_q8mv_splitk++;
        ctx.fusion_stats.nano_q8mv_single++;
        return true;
    }

    // Default small-M path: single-launch intra-CTA multi-warp split-K (zero atomics, zero global scratch).
    if (q8d_launch_cta_sk((const char *) src0->data, (const float *) src1->data, (float *) dst->data, nb, nrows, nsm, stream)) {
        q8d_log_engaged_once(ctx.device, nsm, src0);
        ctx.fusion_stats.nano_q8mv_cta_sk++;
        ctx.fusion_stats.nano_q8mv_single++;
        return true;
    }

    q8d_group_args a{};
    a.n        = 1;
    a.vx[0]    = (const char *) src0->data;
    a.x[0]     = (const float *) src1->data;
    a.dst[0]   = (float *) dst->data;
    a.nrows[0] = nrows;

    if (!q8d_launch_single_or_group_non_sk(a, nb, nrows, ctx.device, nsm, stream, &ctx)) {
        return false;
    }
    q8d_log_engaged_once(ctx.device, nsm, src0);
    ctx.fusion_stats.nano_q8mv_single++;
    return true;
}

bool ggml_cuda_q8dense_group(
        ggml_backend_cuda_context & ctx,
        ggml_tensor * const       * dsts,
        int                         n,
        bool                        check_only,
        bool                        force_enable) {
    if ((!force_enable && !ggml_cuda_q8dense_enabled()) || n < 1 || n > Q8DENSE_MAX_GROUP ||
            !ggml_cuda_q8dense_device_ok_id(ctx.device) || dsts == nullptr || dsts[0] == nullptr) {
        return false;
    }
    if (n == 1) {
        const ggml_tensor * w = dsts[0]->src[0];
        const ggml_tensor * x = dsts[0]->src[1];
        if (!ggml_cuda_q8dense_weight_ok(w, dsts[0]) || !q8d_src1_dst_ok(w, x, dsts[0])) {
            return false;
        }
        if (check_only) {
            return true;
        }
        return ggml_cuda_q8dense_mul_mat(ctx, w, x, dsts[0], force_enable);
    }

    const int64_t K = dsts[0]->src[0]->ne[0];
    int64_t total_rows = 0;
    for (int k = 0; k < n; ++k) {
        if (dsts[k] == nullptr) {
            return false;
        }
        const ggml_tensor * w = dsts[k]->src[0];
        const ggml_tensor * x = dsts[k]->src[1];
        if (!ggml_cuda_q8dense_weight_ok(w, dsts[k]) || w->ne[0] != K || !q8d_src1_dst_ok(w, x, dsts[k])) {
            return false;
        }
        if (!check_only && (w->data == nullptr || x->data == nullptr || dsts[k]->data == nullptr)) {
            return false;
        }
        total_rows += w->ne[1];
    }
    for (int k = 0; k < n; ++k) {
        for (int l = 0; l < n; ++l) {
            if (q8d_ranges_overlap(dsts[k], dsts[l]->src[1]) ||
                    (k != l && q8d_ranges_overlap(dsts[k], dsts[l]))) {
                return false;
            }
        }
    }
    if (check_only) {
        return true;
    }

    const int nsm = ggml_cuda_info().devices[ctx.device].nsm;
    const int nb  = (int) (K / QK8_0);

    q8d_group_args a{};
    a.n = n;
    for (int k = 0; k < n; ++k) {
        a.vx[k]    = (const char *) dsts[k]->src[0]->data;
        a.x[k]     = (const float *) dsts[k]->src[1]->data;
        a.dst[k]   = (float *) dsts[k]->data;
        a.nrows[k] = (int) dsts[k]->src[0]->ne[1];
    }
    if (!q8d_launch_single_or_group_non_sk(a, nb, total_rows, ctx.device, nsm, ctx.stream(), &ctx)) {
        return false;
    }
    for (int k = 0; k < n; ++k) {
        q8d_log_engaged_once(ctx.device, nsm, dsts[k]->src[0]);
    }
    ctx.fusion_stats.nano_q8mv_group++;
    return true;
}

bool ggml_cuda_q8dense_concat3(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * w0,
        const ggml_tensor * w1,
        const ggml_tensor * w2,
        const ggml_tensor * src1,
        ggml_tensor       * dst,
        bool                force_enable) {
    if ((!force_enable && !ggml_cuda_q8dense_enabled()) || !ggml_cuda_q8dense_device_ok_id(ctx.device)) {
        return false;
    }
    if (!ggml_cuda_q8dense_weight_ok(w0) ||
            !ggml_cuda_q8dense_weight_ok(w1) ||
            !ggml_cuda_q8dense_weight_ok(w2)) {
        return false;
    }
    if (src1 == nullptr || dst == nullptr ||
            ggml_cuda_q8p_touches(src1) || ggml_cuda_q8p_touches(dst) ||
            src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 ||
            src1->ne[1] != 1 || src1->ne[2] != 1 || src1->ne[3] != 1 ||
            dst->ne[1] != 1 || dst->ne[2] != 1 || dst->ne[3] != 1 ||
            src1->nb[0] != sizeof(float) || dst->nb[0] != sizeof(float) || src1->nb[1] % 16 || dst->nb[1] % sizeof(float)) {
        return false;
    }
    const int64_t K = src1->ne[0];
    if (w0->ne[0] != K || w1->ne[0] != K || w2->ne[0] != K) {
        return false;
    }
    const int64_t total_rows = w0->ne[1] + w1->ne[1] + w2->ne[1];
    if (dst->ne[0] != total_rows) {
        return false;
    }
    if (w0->data == nullptr || w1->data == nullptr || w2->data == nullptr ||
            src1->data == nullptr || dst->data == nullptr ||
            ((uintptr_t) src1->data % 16u) != 0u ||
            ((uintptr_t) dst->data % alignof(float)) != 0u ||
            q8d_ranges_overlap(dst, src1)) {
        return false;
    }

    const int nsm = ggml_cuda_info().devices[ctx.device].nsm;
    const int nb  = (int) (K / QK8_0);

    float * dst_f = (float *) dst->data;
    q8d_group_args a{};
    a.n        = 3;
    a.vx[0]    = (const char *) w0->data;
    a.vx[1]    = (const char *) w1->data;
    a.vx[2]    = (const char *) w2->data;
    a.x[0]     = (const float *) src1->data;
    a.x[1]     = (const float *) src1->data;
    a.x[2]     = (const float *) src1->data;
    a.dst[0]   = dst_f;
    a.dst[1]   = dst_f + w0->ne[1];
    a.dst[2]   = dst_f + w0->ne[1] + w1->ne[1];
    a.nrows[0] = (int) w0->ne[1];
    a.nrows[1] = (int) w1->ne[1];
    a.nrows[2] = (int) w2->ne[1];

    if (!q8d_launch_single_or_group_non_sk(a, nb, total_rows, ctx.device, nsm, ctx.stream(), &ctx)) {
        return false;
    }
    q8d_log_engaged_once(ctx.device, nsm, w0);
    ctx.fusion_stats.nano_q8mv_concat3++;
    return true;
}

bool ggml_cuda_q8dense_launch_raw(
        const void  * vx,
        const float * x,
        float       * dst,
        float       * partials,
        size_t        partials_floats,
        int64_t       K,
        int64_t       M,
        int           device,
        bool          allow_split_k,
        cudaStream_t  stream) {
    if (!ggml_cuda_q8dense_device_ok_id(device) || !vx || !x || !dst) {
        return false;
    }
    if (K < 256 || (K % 256) != 0 || K > (int64_t) INT_MAX || M <= 0 || M > (int64_t) (INT_MAX - 64)) {
        return false;
    }
    if (((uintptr_t) vx % 16u) != 0u || ((uintptr_t) x % 16u) != 0u ||
            ((uintptr_t) dst % alignof(float)) != 0u ||
            (partials != nullptr && ((uintptr_t) partials % alignof(float)) != 0u)) {
        return false;
    }

    const int nsm   = ggml_cuda_info().devices[device].nsm;
    const int nb    = (int) (K / QK8_0);
    const int nrows = (int) M;

    const bool use_2pass = allow_split_k && ggml_cuda_q8dense_splitk_enabled() && partials != nullptr;
    const q8d_sk_plan sk = q8d_choose_splitk(nrows, nb, nsm, use_2pass);
    if (sk.split_k > 1 && (uint64_t) sk.split_k * (uint64_t) nrows <= (uint64_t) partials_floats) {
        q8d_launch_splitk_2pass((const char *) vx, x, dst, partials, nb, nrows, sk, stream);
        return true;
    }
    if (q8d_launch_cta_sk((const char *) vx, x, dst, nb, nrows, nsm, stream)) {
        return true;
    }

    q8d_group_args a{};
    a.n        = 1;
    a.vx[0]    = (const char *) vx;
    a.x[0]     = x;
    a.dst[0]   = dst;
    a.nrows[0] = nrows;
    return q8d_launch_single_or_group_non_sk(a, nb, nrows, device, nsm, stream, nullptr);
}

bool ggml_cuda_q8dense_launch_group_raw(
        const void * const * vx,
        const float        * x,
        float * const      * dst,
        const int64_t      * nrows,
        int                  n,
        int64_t              K,
        int                  device,
        cudaStream_t         stream) {
    if (!ggml_cuda_q8dense_device_ok_id(device) || n < 1 || n > Q8DENSE_MAX_GROUP || !vx || !x || !dst || !nrows) {
        return false;
    }
    if (K < 256 || (K % 256) != 0 || K > (int64_t) INT_MAX || ((uintptr_t) x % 16u) != 0u) {
        return false;
    }

    q8d_group_args a{};
    a.n = n;
    int64_t total_rows = 0;
    for (int k = 0; k < n; ++k) {
        if (!vx[k] || !dst[k] || nrows[k] <= 0 || nrows[k] > (int64_t) (INT_MAX - 64) ||
                ((uintptr_t) vx[k] % 16u) != 0u || ((uintptr_t) dst[k] % alignof(float)) != 0u) {
            return false;
        }
        a.vx[k]    = (const char *) vx[k];
        a.x[k]     = x;
        a.dst[k]   = dst[k];
        a.nrows[k] = (int) nrows[k];
        total_rows += nrows[k];
    }

    const int nsm = ggml_cuda_info().devices[device].nsm;
    const int nb  = (int) (K / QK8_0);
    return q8d_launch_single_or_group_non_sk(a, nb, total_rows, device, nsm, stream, nullptr);
}

bool ggml_cuda_q8dense_test_cold_vs_warm_and_align(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor         * w,
        const ggml_tensor         * x,
        ggml_tensor               * dst_cold,
        ggml_tensor               * dst_warm,
        bool                        run_launches,
        int                       * out_warm_blks,
        bool                      * out_occ_measured,
        float                     * out_odd_17) {
    if (out_warm_blks) {
        *out_warm_blks = 0;
    }
    if (out_occ_measured) {
        *out_occ_measured = false;
    }
    if (!ggml_cuda_q8dense_device_ok_id(ctx.device) || !w || !x || !dst_cold || !dst_warm ||
            !w->data || !x->data || !dst_cold->data || !dst_warm->data) {
        return false;
    }
    const int64_t K  = w->ne[0];
    const int64_t M  = w->ne[1];
    const int     nb = (int) (K / QK8_0);
    if (K < 256 || (K % 256) != 0 || M <= 65536 || nb > Q8DENSE_PERSISTENT_MAX_NB) {
        return false;
    }
    ggml_cuda_set_device(ctx.device);
    cudaStream_t stream = ctx.stream();

    // 1) Raw alignment contract: misaligned dst (+2 B), misaligned partials (+2 B), and misaligned group dst (+2 B)
    //    must all return false before launching any kernel.
    auto * dst_bad  = (float *) ((uintptr_t) dst_cold->data + 2u);
    auto * part_bad = (float *) ((uintptr_t) dst_warm->data + 2u);
    if (ggml_cuda_q8dense_launch_raw(w->data, (const float *) x->data, dst_bad, nullptr, 0, K, 16, ctx.device, false, stream)) {
        return false;
    }
    if (ggml_cuda_q8dense_launch_raw(w->data, (const float *) x->data, (float *) dst_cold->data, part_bad, 1024, K, 16, ctx.device, false, stream)) {
        return false;
    }
    const void *  vxs[1]      = { w->data };
    float *       dsts_bad[1] = { dst_bad };
    const int64_t nrows1[1]   = { 16 };
    if (ggml_cuda_q8dense_launch_group_raw(vxs, (const float *) x->data, dsts_bad, nrows1, 1, K, ctx.device, stream)) {
        return false;
    }
    if (!run_launches) {
        return true;
    }

    // 2) Odd-row (+4 B = alignof(float)) offset remains legal for scalar FP32 stores:
    //    verify boundary sentinels, finiteness, and byte-exact parity vs an aligned M=17 launch BEFORE erasing.
    const float guard_lo = -12345.25f;
    const float guard_hi =  54321.75f;
    float h_guard[19];
    h_guard[0]  = guard_lo;
    h_guard[18] = guard_hi;
    for (int r = 1; r <= 17; ++r) {
        h_guard[r] = std::numeric_limits<float>::quiet_NaN();
    }
    if (cudaMemcpyAsync(dst_cold->data, h_guard, sizeof(h_guard), cudaMemcpyHostToDevice, stream) != cudaSuccess ||
            cudaMemsetAsync(dst_warm->data, 0xFF, 17u * sizeof(float), stream) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    if (!ggml_cuda_q8dense_launch_raw(w->data, (const float *) x->data, (float *) dst_cold->data + 1, nullptr, 0, K, 17, ctx.device, false, stream)) {
        return false;
    }
    if (!ggml_cuda_q8dense_launch_raw(w->data, (const float *) x->data, (float *) dst_warm->data, nullptr, 0, K, 17, ctx.device, false, stream)) {
        return false;
    }
    float h_odd[19] = {};
    float h_aln[17] = {};
    if (cudaStreamSynchronize(stream) != cudaSuccess ||
            cudaMemcpy(h_odd, dst_cold->data, sizeof(h_odd), cudaMemcpyDeviceToHost) != cudaSuccess ||
            cudaMemcpy(h_aln, dst_warm->data, sizeof(h_aln), cudaMemcpyDeviceToHost) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    if (memcmp(&h_odd[0], &guard_lo, sizeof(float)) != 0 ||
            memcmp(&h_odd[18], &guard_hi, sizeof(float)) != 0 ||
            memcmp(h_odd + 1, h_aln, 17u * sizeof(float)) != 0) {
        return false;
    }
    for (int r = 0; r < 17; ++r) {
        if (!std::isfinite(h_odd[1 + r])) {
            return false;
        }
    }
    if (out_odd_17 != nullptr) {
        memcpy(out_odd_17, h_odd + 1, 17u * sizeof(float));
    }

    if (cudaMemsetAsync(dst_cold->data, 0xFF, ggml_nbytes(dst_cold), stream) != cudaSuccess ||
            cudaMemsetAsync(dst_warm->data, 0xFF, ggml_nbytes(dst_warm), stream) != cudaSuccess ||
            cudaStreamSynchronize(stream) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }

    // 3) Clear cached persistent occupancy, capture cold persistent launch inside a CUDA graph
    //    (taking the 8-CTA/SM capture fallback without querying occupancy or populating cache),
    //    then replay into dst_cold.
    const int slot = nb >> 3;
    if (ctx.device < 0 || ctx.device >= GGML_CUDA_MAX_DEVICES || slot < 1 || slot > (Q8DENSE_PERSISTENT_MAX_NB >> 3)) {
        return false;
    }
    g_q8d_pers_blks[ctx.device][slot].store(0, std::memory_order_release);

    cudaGraph_t     graph = nullptr;
    cudaGraphExec_t exec  = nullptr;
    if (cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    const bool        cold_ok   = ggml_cuda_q8dense_mul_mat(ctx, w, x, dst_cold, /*force_enable=*/true);
    const cudaError_t end_err   = cudaStreamEndCapture(stream, &graph);
    const int         cold_blks = g_q8d_pers_blks[ctx.device][slot].load(std::memory_order_acquire);
    if (!cold_ok || end_err != cudaSuccess || graph == nullptr || cold_blks != 0) {
        if (graph != nullptr) {
            cudaGraphDestroy(graph);
        }
        (void) cudaGetLastError();
        return false;
    }
    const cudaError_t inst_err = cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0);
    cudaGraphDestroy(graph);
    if (inst_err != cudaSuccess || exec == nullptr) {
        (void) cudaGetLastError();
        return false;
    }
    const cudaError_t launch_err = cudaGraphLaunch(exec, stream);
    const cudaError_t sync_cold  = cudaStreamSynchronize(stream);
    cudaGraphExecDestroy(exec);
    if (launch_err != cudaSuccess || sync_cold != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }

    // 4) Eager launch outside graph capture warms cudaOccupancyMaxActiveBlocksPerMultiprocessor into dst_warm.
    //    Require a genuinely measured occupancy result (warm_raw > 0); cached fallback (< 0) fails qualification.
    const bool        warm_ok      = ggml_cuda_q8dense_mul_mat(ctx, w, x, dst_warm, /*force_enable=*/true);
    const cudaError_t sync_warm    = cudaStreamSynchronize(stream);
    const int         warm_raw     = g_q8d_pers_blks[ctx.device][slot].load(std::memory_order_acquire);
    const bool        occ_measured = ggml_nano_q8mv_occ_is_measured(warm_raw);
    if (out_warm_blks) {
        *out_warm_blks = ggml_nano_q8mv_occ_decode(warm_raw);
    }
    if (out_occ_measured) {
        *out_occ_measured = occ_measured;
    }
    if (!warm_ok || sync_warm != cudaSuccess || !occ_measured) {
        (void) cudaGetLastError();
        return false;
    }
    return true;
}

#else

bool ggml_cuda_q8dense_mul_mat(ggml_backend_cuda_context &, const ggml_tensor *, const ggml_tensor *, ggml_tensor *, bool) {
    return false;
}

bool ggml_cuda_q8dense_group(ggml_backend_cuda_context &, ggml_tensor * const *, int, bool, bool) {
    return false;
}

bool ggml_cuda_q8dense_concat3(ggml_backend_cuda_context &, const ggml_tensor *, const ggml_tensor *, const ggml_tensor *, const ggml_tensor *, ggml_tensor *, bool) {
    return false;
}

bool ggml_cuda_q8dense_launch_raw(const void *, const float *, float *, float *, size_t, int64_t, int64_t, int, bool, cudaStream_t) {
    return false;
}

bool ggml_cuda_q8dense_launch_group_raw(const void * const *, const float *, float * const *, const int64_t *, int, int64_t, int, cudaStream_t) {
    return false;
}

bool ggml_cuda_q8dense_test_cold_vs_warm_and_align(
        ggml_backend_cuda_context &, const ggml_tensor *, const ggml_tensor *, ggml_tensor *, ggml_tensor *, bool, int *, bool *, float *) {
    return false;
}

#endif
