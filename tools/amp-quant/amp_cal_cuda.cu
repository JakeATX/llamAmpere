#include "amp_cal_cuda.h"

#include <cstdlib>
#include <cstring>

namespace amp {

bool amp_cal_pedantic_math_env() {
    const char * pm = std::getenv("AMP_CAL_PEDANTIC_MATH");
    if (pm && (std::strcmp(pm, "1") == 0 || std::strcmp(pm, "true") == 0)) {
        return true;
    }
    const char * cm = std::getenv("AMP_CAL_CUBLAS_MATH");
    if (cm && std::strcmp(cm, "pedantic") == 0) {
        return true;
    }
    return false;
}

bool amp_cal_host_acc_env() {
    const char * e = std::getenv("AMP_CAL_HOST_ACC");
    return e && (std::strcmp(e, "1") == 0 || std::strcmp(e, "true") == 0);
}

} // namespace amp

#ifdef GGML_USE_CUDA

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <deque>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

namespace amp {

namespace {

static bool cu_ok(cudaError_t e, const char * where) {
    if (e == cudaSuccess) return true;
    fprintf(stderr, "[amp-cal-cuda] CUDA error at %s: %s\n", where, cudaGetErrorString(e));
    return false;
}

static bool cb_ok(cublasStatus_t s, const char * where) {
    if (s == CUBLAS_STATUS_SUCCESS) return true;
    fprintf(stderr, "[amp-cal-cuda] cuBLAS error %d at %s\n", (int) s, where);
    return false;
}

// RAII device switcher so multi-GPU ggml-cuda contexts never have their active device clobbered!
struct CudaDeviceGuard {
    int  prev_dev = -1;
    bool active   = false;

    explicit CudaDeviceGuard(int target_dev) {
        if (cudaGetDevice(&prev_dev) == cudaSuccess) {
            if (prev_dev != target_dev) {
                if (cudaSetDevice(target_dev) == cudaSuccess) {
                    active = true;
                }
            } else {
                active = true;
            }
        }
    }
    ~CudaDeviceGuard() {
        if (prev_dev >= 0) {
            (void) cudaSetDevice(prev_dev);
        }
    }
};

// Persistent worker thread pool for host FP32->FP64 overflow additions (eliminates per-tile std::thread spawn/join).
class HostWorkPool {
public:
    HostWorkPool() = default;
    ~HostWorkPool() { shutdown(); }

    void shutdown() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
            ++gen_;
        }
        cv_work_.notify_all();
        for (auto & th : workers_) {
            if (th.joinable()) th.join();
        }
        workers_.clear();
    }

    void parallel_for(int n_threads, const std::function<void(int, int)> & fn) {
        if (n_threads <= 1) {
            fn(0, 1);
            return;
        }
        std::lock_guard<std::mutex> call_lk(call_mu_);
        ensure_workers(n_threads - 1);
        {
            std::lock_guard<std::mutex> lk(mu_);
            cur_fn_      = &fn;
            cur_threads_ = n_threads;
            remaining_   = n_threads - 1;
            ++gen_;
        }
        cv_work_.notify_all();
        // Caller runs tid == 0 directly.
        fn(0, n_threads);
        {
            std::unique_lock<std::mutex> lk(mu_);
            cv_done_.wait(lk, [&]() { return remaining_ == 0; });
            cur_fn_ = nullptr;
        }
    }

private:
    void ensure_workers(int need) {
        while ((int) workers_.size() < need) {
            const int tid = (int) workers_.size() + 1;
            workers_.emplace_back([this, tid]() { worker_loop(tid); });
        }
    }

    void worker_loop(int tid) {
        uint64_t seen_gen = 0;
        for (;;) {
            const std::function<void(int, int)> * fn = nullptr;
            int nt = 1;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_work_.wait(lk, [&]() { return stop_ || gen_ != seen_gen; });
                if (stop_) return;
                seen_gen = gen_;
                if (tid >= cur_threads_ || !cur_fn_) continue;
                fn = cur_fn_;
                nt = cur_threads_;
            }
            (*fn)(tid, nt);
            {
                std::lock_guard<std::mutex> lk(mu_);
                if (--remaining_ == 0) {
                    cv_done_.notify_one();
                }
            }
        }
    }

    std::mutex                             call_mu_;
    std::mutex                             mu_;
    std::condition_variable                cv_work_;
    std::condition_variable                cv_done_;
    std::vector<std::thread>               workers_;
    const std::function<void(int, int)> *  cur_fn_      = nullptr;
    int                                    cur_threads_ = 1;
    int                                    remaining_   = 0;
    uint64_t                               gen_         = 0;
    bool                                   stop_        = false;
};

static HostWorkPool & host_pool() {
    static HostWorkPool pool;
    return pool;
}

// =================================================================================================
// CUDA Kernels (tuned for RTX 3090 sm_86, 0 B stack / 0 B spills, coalesced GDDR6X access)
// =================================================================================================

__device__ __forceinline__ int64_t dev_triu_row_off(int64_t r, int64_t m) {
    return (r > 0) ? (r * m - (r * (r - 1)) / 2) : 0;
}

// Exact FP64 accumulation of diagonal tile (mr x mr, column-major lower == row-major upper) into
// GPU-resident packed upper-triangular FP64 Hessian accumulator (+ optional diag + non-finite flag).
// Paired-row warp balancing: 1 warp handles (r_lo, r_hi) so every warp processes exactly (mr + 1) elements.
static __global__ void k_amp_acc_tile_to_triu_f64(
        const float * __restrict__ tile,
        int64_t r0,
        int64_t mr,
        int64_t K,
        double * __restrict__ H_triu,
        double * __restrict__ diag,
        uint32_t * __restrict__ bad_flag) {
    const int64_t n_pairs = (mr + 1) / 2;
    const int64_t warp_global = ((int64_t) blockIdx.x * (int64_t) blockDim.x + (int64_t) threadIdx.x) >> 5;
    if (warp_global >= n_pairs) return;
    const int lane = (int) (threadIdx.x & 31);

    auto acc_row = [&](int64_t dr) {
        const int64_t r   = r0 + dr;
        const int64_t len = mr - dr;
        const float * src = tile + dr * mr + dr;
        double * dst      = H_triu + dev_triu_row_off(r, K);
        if (lane == 0 && diag != nullptr) {
            const float d0 = src[0];
            if (!isfinite(d0) && bad_flag) atomicOr(bad_flag, 1u);
            diag[r] += (double) d0;
        }
        int any_bad = 0;
        for (int64_t k = (int64_t) lane; k < len; k += 32) {
            const float v = src[k];
            if (!isfinite(v)) any_bad = 1;
            dst[k] += (double) v;
        }
        if (__any_sync(0xffffffffu, any_bad) && lane == 0 && bad_flag) {
            atomicOr(bad_flag, 1u);
        }
    };

    const int64_t dr_lo = warp_global;
    const int64_t dr_hi = mr - 1 - warp_global;
    acc_row(dr_lo);
    if (dr_hi > dr_lo) {
        acc_row(dr_hi);
    }
}

// Exact FP64 accumulation of off-diagonal rectangular tile (mc x mr col-major == mr x mc row-major)
// directly into GPU-resident packed upper-triangular FP64 Hessian accumulator (for K > 4096).
static __global__ void k_amp_acc_rect_to_triu_f64(
        const float * __restrict__ tile,
        int64_t r0,
        int64_t mr,
        int64_t c0,
        int64_t mc,
        int64_t K,
        double * __restrict__ H_triu,
        uint32_t * __restrict__ bad_flag) {
    const int64_t dr = ((int64_t) blockIdx.x * (int64_t) blockDim.x + (int64_t) threadIdx.x) >> 5;
    if (dr >= mr) return;
    const int lane = (int) (threadIdx.x & 31);
    const int64_t r = r0 + dr;
    const float * src = tile + dr * mc;
    double * dst = H_triu + dev_triu_row_off(r, K) + (c0 - r);
    int any_bad = 0;
    for (int64_t dc = (int64_t) lane; dc < mc; dc += 32) {
        const float v = src[dc];
        if (!isfinite(v)) any_bad = 1;
        dst[dc] += (double) v;
    }
    if (__any_sync(0xffffffffu, any_bad) && lane == 0 && bad_flag) {
        atomicOr(bad_flag, 1u);
    }
}

// Row scaling kernels for weighted calibration (eliminates src1 D2H->CPU->H2D round-trips).
static __global__ void k_amp_scale_rows_f32(
        const float * __restrict__ src,
        int64_t K,
        int64_t n_tok,
        int64_t lda,
        const float * __restrict__ sqrt_w,
        float * __restrict__ dst) {
    const int64_t tok = (int64_t) blockIdx.x;
    if (tok >= n_tok) return;
    const float s = sqrt_w[tok];
    const float * x = src + tok * lda;
    float * y = dst + tok * K;
    for (int64_t k = (int64_t) threadIdx.x; k < K; k += (int64_t) blockDim.x) {
        y[k] = x[k] * s;
    }
}

// Dense AMP_HESS_DIAG_ONLY exact FP64 diagonal accumulation (zero src1 D2H!).
// One block handles a chunk of rows, reducing non-finite check per row before updating counts/weights/diag.
static __global__ void k_amp_diag_only_acc(
        const float * __restrict__ src,
        int64_t K,
        int64_t n_tok,
        int64_t lda,
        const float * __restrict__ sqrt_w,
        double * __restrict__ d_diag,
        unsigned long long * __restrict__ d_counts,
        double * __restrict__ d_w_sum,
        double * __restrict__ d_w2_sum,
        unsigned long long * __restrict__ d_bad_rows) {
    const int64_t tok = (int64_t) blockIdx.x;
    if (tok >= n_tok) return;
    const float * x = src + tok * lda;

    __shared__ int s_bad;
    if (threadIdx.x == 0) s_bad = 0;
    __syncthreads();
    int local_bad = 0;
    for (int64_t k = (int64_t) threadIdx.x; k < K; k += (int64_t) blockDim.x) {
        if (!isfinite(x[k])) { local_bad = 1; break; }
    }
    if (local_bad) atomicOr(&s_bad, 1);
    __syncthreads();
    if (s_bad) {
        if (threadIdx.x == 0 && d_bad_rows) atomicAdd(d_bad_rows, 1ull);
        return;
    }

    const double sw = sqrt_w ? (double) sqrt_w[tok] : 1.0;
    if (threadIdx.x == 0) {
        if (d_counts) atomicAdd(d_counts, 1ull);
        const double wt = sw * sw;
        if (d_w_sum)  atomicAdd(d_w_sum, wt);
        if (d_w2_sum) atomicAdd(d_w2_sum, wt * wt);
    }
    for (int64_t k = (int64_t) threadIdx.x; k < K; k += (int64_t) blockDim.x) {
        const double v = (double) x[k] * sw;
        atomicAdd(&d_diag[k], v * v);
    }
}

// Persistent MoE routed diagonal + token counts (+ optional token weights) accumulator on GPU.
static __global__ void k_amp_moe_diag_acc(
        const float * __restrict__ src1,
        const int32_t * __restrict__ ids,
        int64_t K,
        int64_t src1_ne1,
        int64_t src1_nb1_f,
        int64_t src1_nb2_f,
        int64_t n_top_k,
        int64_t n_tok,
        int64_t ids_nb1_i,
        int64_t n_experts,
        const float * __restrict__ sqrt_w,
        double * __restrict__ d_diag,
        unsigned long long * __restrict__ d_counts,
        double * __restrict__ d_w_sum,
        double * __restrict__ d_w2_sum,
        uint32_t * __restrict__ d_cnt_u32,
        unsigned long long * __restrict__ d_bad_rows) {
    const int64_t item = (int64_t) blockIdx.x;
    if (item >= n_tok * n_top_k) return;
    const int64_t tok = item / n_top_k;
    const int64_t rk  = item % n_top_k;

    const int32_t ex = ids[tok * ids_nb1_i + rk];
    if (ex < 0 || ex >= n_experts) return;

    const int64_t i11 = rk % src1_ne1;
    const float * x = src1 + i11 * src1_nb1_f + tok * src1_nb2_f;

    __shared__ int s_bad;
    if (threadIdx.x == 0) s_bad = 0;
    __syncthreads();
    int local_bad = 0;
    for (int64_t k = (int64_t) threadIdx.x; k < K; k += (int64_t) blockDim.x) {
        if (!isfinite(x[k])) { local_bad = 1; break; }
    }
    if (local_bad) atomicOr(&s_bad, 1);
    __syncthreads();
    if (s_bad) {
        if (threadIdx.x == 0 && d_bad_rows) atomicAdd(d_bad_rows, 1ull);
        return;
    }

    const double sw = sqrt_w ? (double) sqrt_w[tok] : 1.0;
    if (threadIdx.x == 0) {
        if (d_counts)  atomicAdd(&d_counts[ex], 1ull);
        if (d_cnt_u32) atomicAdd(&d_cnt_u32[ex], 1u);
        const double wt = sw * sw;
        if (d_w_sum)  atomicAdd(&d_w_sum[ex], wt);
        if (d_w2_sum) atomicAdd(&d_w2_sum[ex], wt * wt);
    }

    double * dst = d_diag + (int64_t) ex * K;
    for (int64_t k = (int64_t) threadIdx.x; k < K; k += (int64_t) blockDim.x) {
        const double v = (double) x[k] * sw;
        atomicAdd(&dst[k], v * v);
    }
}

// Fused MoE router gate-mass kernel: reads stashed device top-k ids + weights directly on GPU.
static __global__ void k_amp_moe_gate_mass_acc(
        const int32_t * __restrict__ ids,
        const float * __restrict__ wt_base,
        int64_t n_used,
        int64_t n_tok,
        int64_t wt_nb1_f,
        int64_t wt_nb2_f,
        int64_t n_expert,
        unsigned long long * __restrict__ d_hits,
        double * __restrict__ d_sum,
        double * __restrict__ d_sq,
        unsigned long long * __restrict__ d_events,
        unsigned long long * __restrict__ d_nonfinite) {
    const int64_t idx = (int64_t) blockIdx.x * (int64_t) blockDim.x + (int64_t) threadIdx.x;
    const int64_t total = n_tok * n_used;
    if (idx >= total) return;
    const int64_t tk = idx / n_used;
    const int64_t k  = idx % n_used;
    const int32_t id = ids[idx];
    if (id < 0 || id >= n_expert) return;
    const float wv = wt_base[k * wt_nb1_f + tk * wt_nb2_f];
    if (!isfinite(wv)) {
        atomicAdd(d_nonfinite, 1ull);
        return;
    }
    const double wd = (double) wv;
    atomicAdd(&d_hits[id], 1ull);
    atomicAdd(&d_sum[id], wd);
    atomicAdd(&d_sq[id], wd * wd);
    atomicAdd(d_events, 1ull);
}

static __global__ void k_amp_gather_rows(
        const float * __restrict__ src1,
        const int32_t * __restrict__ pair_tok,
        const int32_t * __restrict__ pair_i11,
        int64_t K,
        int64_t src1_nb1_f,
        int64_t src1_nb2_f,
        int64_t n_sel,
        const float * __restrict__ sqrt_w,
        float * __restrict__ dst) {
    const int64_t row = (int64_t) blockIdx.x;
    if (row >= n_sel) return;
    const int64_t tok = (int64_t) pair_tok[row];
    const int64_t i11 = (int64_t) pair_i11[row];
    const float s = sqrt_w ? sqrt_w[tok] : 1.0f;
    const float * x = src1 + i11 * src1_nb1_f + tok * src1_nb2_f;
    float * y = dst + row * K;
    if (sqrt_w) {
        for (int64_t k = (int64_t) threadIdx.x; k < K; k += (int64_t) blockDim.x) {
            y[k] = x[k] * s;
        }
    } else {
        for (int64_t k = (int64_t) threadIdx.x; k < K; k += (int64_t) blockDim.x) {
            y[k] = x[k];
        }
    }
}

static __global__ void k_amp_pack_triu_rows(
        const float * __restrict__ tile,
        int64_t m,
        int64_t r_beg,
        int64_t r_end,
        float * __restrict__ packed) {
    const int64_t n_rows = r_end - r_beg;
    if (n_rows <= 0 || r_beg < 0 || r_end > m) return;
    const int64_t n_pairs = (n_rows + 1) / 2;
    const int64_t warp_global = ((int64_t) blockIdx.x * (int64_t) blockDim.x + (int64_t) threadIdx.x) >> 5;
    if (warp_global >= n_pairs) return;
    const int lane = (int) (threadIdx.x & 31);

    const int64_t base_off = dev_triu_row_off(r_beg, m);

    auto pack_one_row = [&](int64_t r) {
        const int64_t len   = m - r;
        const int64_t r_off = dev_triu_row_off(r, m) - base_off;
        const float * src   = tile + r * m + r;
        float * dst         = packed + r_off;
        for (int64_t k = (int64_t) lane; k < len; k += 32) {
            dst[k] = src[k];
        }
    };

    const int64_t r_lo = r_beg + warp_global;
    const int64_t r_hi = r_end - 1 - warp_global;
    pack_one_row(r_lo);
    if (r_hi > r_lo) {
        pack_one_row(r_hi);
    }
}

static __global__ void k_amp_pack_rect_rows(
        const float * __restrict__ tile,
        int64_t mc,
        int64_t dr_beg,
        int64_t dr_end,
        float * __restrict__ packed) {
    const int64_t n_rows = dr_end - dr_beg;
    const int64_t idx = ((int64_t) blockIdx.x * (int64_t) blockDim.x + (int64_t) threadIdx.x) >> 5;
    if (idx >= n_rows) return;
    const int lane = (int) (threadIdx.x & 31);
    const int64_t dr = dr_beg + idx;
    const float * src = tile + dr * mc;
    float * dst = packed + idx * mc;
    for (int64_t dc = (int64_t) lane; dc < mc; dc += 32) {
        dst[dc] = src[dc];
    }
}

static inline size_t triu_row_off(int64_t r, int64_t m) {
    return (r > 0) ? ((size_t) r * (size_t) m - (size_t) r * (size_t) (r - 1) / 2u) : 0u;
}

static int64_t triu_band_end(int64_t b_beg, int64_t m, size_t max_elems) {
    const size_t base = triu_row_off(b_beg, m);
    int64_t lo = b_beg + 1;
    int64_t hi = m;
    int64_t best = b_beg + 1;
    while (lo <= hi) {
        const int64_t mid = lo + (hi - lo) / 2;
        const size_t used = triu_row_off(mid, m) - base;
        if (used <= max_elems) {
            best = mid;
            lo = mid + 1;
        } else {
            hi = mid - 1;
        }
    }
    return best;
}

static inline void acc_f32_to_f64(double * __restrict__ dst, const float * __restrict__ src, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        dst[i] += (double) src[i];
    }
}

static void launch_pack_triu_rows(
        const float * d_tile,
        int64_t m,
        int64_t r_beg,
        int64_t r_end,
        float * d_packed,
        cudaStream_t stream) {
    const int64_t n_rows = r_end - r_beg;
    if (n_rows <= 0) return;
    const int64_t n_pairs = (n_rows + 1) / 2;
    constexpr int WARPS_PER_BLK = 8; // 256 threads/block
    const unsigned grid = (unsigned) ((n_pairs + WARPS_PER_BLK - 1) / WARPS_PER_BLK);
    k_amp_pack_triu_rows<<<grid, WARPS_PER_BLK * 32, 0, stream>>>(d_tile, m, r_beg, r_end, d_packed);
}

static void launch_acc_tile_to_triu_f64(
        const float * d_tile,
        int64_t r0,
        int64_t mr,
        int64_t K,
        double * d_H_triu,
        double * d_diag,
        uint32_t * d_bad_flag,
        cudaStream_t stream) {
    if (mr <= 0) return;
    const int64_t n_pairs = (mr + 1) / 2;
    constexpr int WARPS_PER_BLK = 8;
    const unsigned grid = (unsigned) ((n_pairs + WARPS_PER_BLK - 1) / WARPS_PER_BLK);
    k_amp_acc_tile_to_triu_f64<<<grid, WARPS_PER_BLK * 32, 0, stream>>>(
        d_tile, r0, mr, K, d_H_triu, d_diag, d_bad_flag);
}

static void launch_acc_rect_to_triu_f64(
        const float * d_tile,
        int64_t r0,
        int64_t mr,
        int64_t c0,
        int64_t mc,
        int64_t K,
        double * d_H_triu,
        uint32_t * d_bad_flag,
        cudaStream_t stream) {
    if (mr <= 0 || mc <= 0) return;
    constexpr int WARPS_PER_BLK = 8;
    const unsigned grid = (unsigned) ((mr + WARPS_PER_BLK - 1) / WARPS_PER_BLK);
    k_amp_acc_rect_to_triu_f64<<<grid, WARPS_PER_BLK * 32, 0, stream>>>(
        d_tile, r0, mr, c0, mc, K, d_H_triu, d_bad_flag);
}

static constexpr int64_t AMP_CAL_HOST_ACC_MIN_ELEMS = 65536;
static constexpr int64_t AMP_CAL_GRAM_MAX_CHUNK_N   = 32768;

static int host_acc_threads(int64_t n_elems, int64_t n_rows) {
    if (n_elems < AMP_CAL_HOST_ACC_MIN_ELEMS || n_rows <= 1) return 1;
    const unsigned int hw_u = std::thread::hardware_concurrency();
    const int cap = (hw_u > 0u) ? (int) std::min<unsigned int>(hw_u, 16u) : 1;
    const int64_t by_work = std::min<int64_t>(cap, n_elems / (AMP_CAL_HOST_ACC_MIN_ELEMS / 2));
    return (int) std::max<int64_t>(1, std::min<int64_t>(by_work, n_rows));
}

// AMP_CAL_TIMERS=1: phase split of dense syrk and MoE calibration paths (diagnostic only; zero overhead when unset).
struct SyrkPhaseTimers {
    std::mutex mu;
    double   sec[5]             = {};
    uint64_t calls              = 0;
    uint64_t gpu_acc_calls      = 0;
    uint64_t host_spill_calls   = 0;
    double   verr               = 0.0;
    uint64_t nver               = 0;
    uint64_t moe_full_calls     = 0;
    uint64_t moe_full_experts   = 0;
    uint64_t moe_full_pairs     = 0;
    uint64_t moe_full_d2h_bytes = 0;
    double   moe_full_bucket    = 0.0;
    double   moe_full_gather    = 0.0;
    double   moe_full_exploop   = 0.0;
    uint64_t moe_diag_calls     = 0;
    double   moe_diag_h2d       = 0.0;
    double   moe_diag_kern      = 0.0;
    double   moe_diag_d2h       = 0.0;
    double   moe_diag_add       = 0.0;
    uint64_t hd_gather_calls    = 0;
    uint64_t hd_gather_total    = 0;
    uint64_t hd_gather_sel      = 0;
    uint64_t hd_gather_bytes    = 0;
    double   hd_gather_sec      = 0.0;
    bool     on                 = std::getenv("AMP_CAL_TIMERS") != nullptr;

    ~SyrkPhaseTimers() {
        if (nver) {
            std::printf("[amp-cal-verify] tiny-K Gram check vs host fp64 over %llu calls: max |tile - ref| / max|ref| = %.3g\n",
                        (unsigned long long) nver, verr);
        }
        if (!on) return;
        if (calls > 0) {
            std::printf("[amp-cal-timers] syrk phases over %llu calls (gpu_acc=%llu spill=%llu): pre-wait %.2f s | H2D %.2f s | cublas %.2f s | acc/ring %.2f s\n",
                        (unsigned long long) calls,
                        (unsigned long long) gpu_acc_calls,
                        (unsigned long long) host_spill_calls,
                        sec[4], sec[0], sec[1], sec[2] + sec[3]);
        }
        if (moe_full_calls > 0) {
            std::printf("[amp-cal-timers] moe-small-k-full over %llu calls (%llu active experts, %llu pairs, %.1f MiB triu D2H): bucket %.3f s | gather/H2D %.3f s | expert-loop %.3f s\n",
                        (unsigned long long) moe_full_calls,
                        (unsigned long long) moe_full_experts,
                        (unsigned long long) moe_full_pairs,
                        (double) moe_full_d2h_bytes / (1024.0 * 1024.0),
                        moe_full_bucket, moe_full_gather, moe_full_exploop);
        }
        if (moe_diag_calls > 0) {
            std::printf("[amp-cal-timers] moe-diag over %llu calls: H2D/prep %.3f s | kernel %.3f s | D2H %.3f s | host-add %.3f s\n",
                        (unsigned long long) moe_diag_calls, moe_diag_h2d, moe_diag_kern, moe_diag_d2h, moe_diag_add);
        }
        if (hd_gather_calls > 0) {
            std::printf("[amp-cal-timers] hessdown-gather over %llu calls (%llu/%llu selected rows, %.1f MiB D2H): %.3f s\n",
                        (unsigned long long) hd_gather_calls,
                        (unsigned long long) hd_gather_sel,
                        (unsigned long long) hd_gather_total,
                        (double) hd_gather_bytes / (1024.0 * 1024.0),
                        hd_gather_sec);
        }
    }
};
static SyrkPhaseTimers g_syrk_t;

struct PhaseClock {
    std::chrono::steady_clock::time_point t = std::chrono::steady_clock::now();
    void lap(int ph) {
        if (!g_syrk_t.on) return;
        auto n = std::chrono::steady_clock::now();
        std::lock_guard<std::mutex> lk(g_syrk_t.mu);
        g_syrk_t.sec[ph] += std::chrono::duration<double>(n - t).count();
        t = n;
    }
    double lap_delta() {
        if (!g_syrk_t.on) return 0.0;
        auto n = std::chrono::steady_clock::now();
        const double dt = std::chrono::duration<double>(n - t).count();
        t = n;
        return dt;
    }
};

// Gram kernel: cublasSgemm (TF32 Tensor Cores by default; pedantic FP32 for K<=16 or AMP_CAL_PEDANTIC_MATH=1).
// cublasSsyrk (AMP_CAL_SYRK=syrk) was measured ~14x slower per call and less accurate on tiny groups.
static bool amp_use_gemm_gram() {
    static const bool v = [] {
        const char * e = std::getenv("AMP_CAL_SYRK");
        return !(e && std::strcmp(e, "syrk") == 0);
    }();
    return v;
}

static cublasStatus_t amp_gram_lower(cublasHandle_t h, int m, int n, const float * a, int lda, float * c, int ldc, float beta) {
    const float alpha = 1.0f;
    if (amp_use_gemm_gram()) {
        return cublasSgemm(h, CUBLAS_OP_N, CUBLAS_OP_T, m, m, n, &alpha, a, lda, a, lda, &beta, c, ldc);
    }
    return cublasSsyrk(h, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, m, n, &alpha, a, lda, &beta, c, ldc);
}

static cublasStatus_t amp_gram_lower_chunked(cublasHandle_t h, int64_t m, int64_t n_rows, const float * d_X, int64_t lda, float * d_tile) {
    for (int64_t off = 0; off < n_rows; off += AMP_CAL_GRAM_MAX_CHUNK_N) {
        const int64_t chunk = std::min<int64_t>(AMP_CAL_GRAM_MAX_CHUNK_N, n_rows - off);
        const float beta = (off == 0) ? 0.0f : 1.0f;
        const cublasStatus_t s = amp_gram_lower(h, (int) m, (int) chunk, d_X + off * lda, (int) lda, d_tile, (int) m, beta);
        if (s != CUBLAS_STATUS_SUCCESS) return s;
    }
    return CUBLAS_STATUS_SUCCESS;
}

} // namespace

// =================================================================================================
// Async Pinned Ring-Buffer Drain Thread (FIFO overflow path when VRAM budget is exceeded)
// =================================================================================================

struct AmpCalCudaCtx::RingImpl {
    enum JobKind { JOB_TRIU_BAND = 0, JOB_RECT_BAND = 1, JOB_FULL_TRIU = 2 };

    struct Job {
        JobKind       kind                = JOB_TRIU_BAND;
        int           dev_id              = 0;
        int           slot                = 0;
        cudaEvent_t   ev_d2h              = nullptr;
        const float * h_src               = nullptr;
        int64_t       r0                  = 0;
        int64_t       mr                  = 0;
        int64_t       c0                  = 0;
        int64_t       mc                  = 0;
        int64_t       b_beg               = 0;
        int64_t       b_end               = 0;
        int64_t       K                   = 0;
        size_t        n_elems             = 0;
        double *      dst_triu            = nullptr;
        double *      dst_diag            = nullptr;
        bool          allow_parallel_host = true;
    };

    std::mutex              mu;
    std::condition_variable cv_job;
    std::condition_variable cv_slot;
    std::deque<Job>         q;
    bool                    slot_busy[AMP_CAL_RING_SLOTS] = {};
    int                     next_slot = 0;
    bool                    stop      = false;
    bool                    failed    = false;
    std::thread             drain_th;

    RingImpl() {
        drain_th = std::thread([this]() { run(); });
    }

    ~RingImpl() {
        shutdown();
    }

    void shutdown() {
        {
            std::lock_guard<std::mutex> lk(mu);
            stop = true;
        }
        cv_job.notify_all();
        if (drain_th.joinable()) drain_th.join();
    }

    int acquire_slot() {
        std::unique_lock<std::mutex> lk(mu);
        const int s = next_slot;
        cv_slot.wait(lk, [&]() { return !slot_busy[s] || stop; });
        if (stop) return -1;
        slot_busy[s] = true;
        next_slot = (next_slot + 1) % AMP_CAL_RING_SLOTS;
        return s;
    }

    void release_slot_unused(int s) {
        {
            std::lock_guard<std::mutex> lk(mu);
            slot_busy[s] = false;
        }
        cv_slot.notify_all();
    }

    void push(const Job & j) {
        {
            std::lock_guard<std::mutex> lk(mu);
            q.push_back(j);
        }
        cv_job.notify_one();
    }

    bool wait_idle() {
        std::unique_lock<std::mutex> lk(mu);
        cv_slot.wait(lk, [&]() {
            if (!q.empty()) return false;
            for (int i = 0; i < AMP_CAL_RING_SLOTS; ++i) {
                if (slot_busy[i]) return false;
            }
            return true;
        });
        return !failed;
    }

    void run() {
        for (;;) {
            Job j;
            {
                std::unique_lock<std::mutex> lk(mu);
                cv_job.wait(lk, [&]() { return stop || !q.empty(); });
                if (q.empty()) {
                    if (stop) return;
                    continue;
                }
                j = q.front();
                q.pop_front();
            }

            bool ok = true;
            {
                CudaDeviceGuard g(j.dev_id);
                if (!cu_ok(cudaEventSynchronize(j.ev_d2h), "ring drain ev_d2h")) {
                    ok = false;
                }
            }

            if (ok) {
                if (j.kind == JOB_FULL_TRIU) {
                    acc_f32_to_f64(j.dst_triu, j.h_src, j.n_elems);
                } else if (j.kind == JOB_TRIU_BAND) {
                    const size_t base = triu_row_off(j.b_beg, j.mr);
                    const int64_t n_rows = j.b_end - j.b_beg;
                    const int nt = j.allow_parallel_host ? host_acc_threads((int64_t) j.n_elems, n_rows) : 1;
                    host_pool().parallel_for(nt, [&](int tid, int nthreads) {
                        const int64_t dr_beg = j.b_beg + (n_rows * tid) / nthreads;
                        const int64_t dr_end = j.b_beg + (n_rows * (tid + 1)) / nthreads;
                        for (int64_t dr = dr_beg; dr < dr_end; ++dr) {
                            const int64_t r = j.r0 + dr;
                            const float * src_row = j.h_src + (triu_row_off(dr, j.mr) - base);
                            double * dst_row = j.dst_triu + triu_row_off(r, j.K);
                            const size_t len = (size_t) (j.mr - dr);
                            if (j.dst_diag) {
                                j.dst_diag[r] += (double) src_row[0];
                            }
                            acc_f32_to_f64(dst_row, src_row, len);
                        }
                    });
                } else if (j.kind == JOB_RECT_BAND) {
                    const int64_t n_rows = j.b_end - j.b_beg;
                    const int nt = j.allow_parallel_host ? host_acc_threads((int64_t) j.n_elems, n_rows) : 1;
                    host_pool().parallel_for(nt, [&](int tid, int nthreads) {
                        const int64_t idx_beg = (n_rows * tid) / nthreads;
                        const int64_t idx_end = (n_rows * (tid + 1)) / nthreads;
                        for (int64_t idx = idx_beg; idx < idx_end; ++idx) {
                            const int64_t dr = j.b_beg + idx;
                            const int64_t r = j.r0 + dr;
                            double * dst = j.dst_triu + triu_row_off(r, j.K) + (size_t) (j.c0 - r);
                            const float * src = j.h_src + (size_t) idx * (size_t) j.mc;
                            acc_f32_to_f64(dst, src, (size_t) j.mc);
                        }
                    });
                }
            }

            {
                std::lock_guard<std::mutex> lk(mu);
                if (!ok) failed = true;
                slot_busy[j.slot] = false;
            }
            cv_slot.notify_all();
        }
    }
};

// =================================================================================================
// AmpCalCudaCtx Implementation
// =================================================================================================

AmpCalCudaCtx::~AmpCalCudaCtx() {
    destroy();
}

bool AmpCalCudaCtx::init(int default_device_id, std::string * err) {
    destroy();
    int n_devs = 0;
    if (cudaGetDeviceCount(&n_devs) != cudaSuccess || n_devs <= 0) {
        if (err) *err = "no CUDA device available";
        return false;
    }
    int cur_dev = 0;
    if (default_device_id >= 0 && default_device_id < n_devs) {
        cur_dev = default_device_id;
    } else if (cudaGetDevice(&cur_dev) != cudaSuccess || cur_dev < 0 || cur_dev >= n_devs) {
        cur_dev = 0;
    }
    default_dev_ = cur_dev;

    use_gpu_acc_ = !amp_cal_host_acc_env();
    acc_headroom_b_ = 1536u * 1024u * 1024u;
    if (const char * hr = std::getenv("AMP_CAL_GPU_ACC_HEADROOM_MIB")) {
        const long long v = std::atoll(hr);
        if (v >= 0) {
            acc_headroom_b_ = (size_t) std::max<long long>(256, v) * 1024u * 1024u;
        }
    }
    acc_hard_cap_b_ = 0;
    if (const char * cap = std::getenv("AMP_CAL_GPU_ACC_MIB")) {
        const long long v = std::atoll(cap);
        if (v == 0) {
            use_gpu_acc_ = false;
        } else if (v > 0) {
            acc_hard_cap_b_ = (size_t) v * 1024u * 1024u;
        }
    }

    if (!get_or_create_dev(default_dev_)) {
        if (err) *err = "failed initializing cuBLAS on device " + std::to_string(default_dev_);
        return false;
    }
    ready_ = true;
    return true;
}

void AmpCalCudaCtx::destroy() {
    if (ready_) {
        (void) flush_gpu_acc(/*release=*/true);
    }
    if (ring_) {
        ring_->shutdown();
        delete ring_;
        ring_ = nullptr;
    }
    for (auto & kv : devs_) {
        DevState & ds = kv.second;
        CudaDeviceGuard guard(ds.dev_id);
        if (ds.stream_cal) (void) cudaStreamSynchronize(reinterpret_cast<cudaStream_t>(ds.stream_cal));
        if (ds.stream_d2h) (void) cudaStreamSynchronize(reinterpret_cast<cudaStream_t>(ds.stream_d2h));
        for (auto & gkv : ds.gate_stash) {
            if (gkv.second.d_ids) cudaFree(gkv.second.d_ids);
        }
        ds.gate_stash.clear();
        for (auto & gkv : ds.gate_acc) {
            if (gkv.second.d_hits)      cudaFree(gkv.second.d_hits);
            if (gkv.second.d_sum)       cudaFree(gkv.second.d_sum);
            if (gkv.second.d_sq)        cudaFree(gkv.second.d_sq);
            if (gkv.second.d_events)    cudaFree(gkv.second.d_events);
            if (gkv.second.d_nonfinite) cudaFree(gkv.second.d_nonfinite);
        }
        ds.gate_acc.clear();
        if (ds.ev_x_consumed) { cudaEventDestroy(reinterpret_cast<cudaEvent_t>(ds.ev_x_consumed)); ds.ev_x_consumed = nullptr; }
        if (ds.ev_gate)       { cudaEventDestroy(reinterpret_cast<cudaEvent_t>(ds.ev_gate));       ds.ev_gate = nullptr; }
        for (int i = 0; i < AMP_CAL_RING_SLOTS; ++i) {
            if (ds.ev_pack_done[i]) { cudaEventDestroy(reinterpret_cast<cudaEvent_t>(ds.ev_pack_done[i])); ds.ev_pack_done[i] = nullptr; }
            if (ds.ev_d2h_done[i])  { cudaEventDestroy(reinterpret_cast<cudaEvent_t>(ds.ev_d2h_done[i]));  ds.ev_d2h_done[i]  = nullptr; }
            if (ds.d_triu[i])       { cudaFree(ds.d_triu[i]); ds.d_triu[i] = nullptr; }
        }
        ds.d_triu_cap = 0;
        if (ds.stream_cal)      { cudaStreamDestroy(reinterpret_cast<cudaStream_t>(ds.stream_cal)); ds.stream_cal = nullptr; }
        if (ds.stream_d2h)      { cudaStreamDestroy(reinterpret_cast<cudaStream_t>(ds.stream_d2h)); ds.stream_d2h = nullptr; }
        if (ds.d_x_scratch)     { cudaFree(ds.d_x_scratch);     ds.d_x_scratch = nullptr;     ds.d_x_cap = 0; }
        if (ds.d_tile)          { cudaFree(ds.d_tile);          ds.d_tile = nullptr;          ds.d_tile_cap = 0; }
        if (ds.d_ids_scratch)   { cudaFree(ds.d_ids_scratch);   ds.d_ids_scratch = nullptr;   ds.d_ids_cap = 0; }
        if (ds.d_sqrt_w)        { cudaFree(ds.d_sqrt_w);        ds.d_sqrt_w = nullptr;        ds.d_sqrt_w_cap = 0; }
        if (ds.d_moe_diag)      { cudaFree(ds.d_moe_diag);      ds.d_moe_diag = nullptr;      ds.d_moe_diag_cap = 0; }
        if (ds.d_moe_cnt)       { cudaFree(ds.d_moe_cnt);       ds.d_moe_cnt = nullptr;       ds.d_moe_cnt_cap = 0; }
        if (ds.d_bad_flag)      { cudaFree(ds.d_bad_flag);      ds.d_bad_flag = nullptr; }
        if (ds.d_diag_bad_rows) { cudaFree(ds.d_diag_bad_rows); ds.d_diag_bad_rows = nullptr; }
        if (ds.cublas_handle) {
            cublasDestroy(reinterpret_cast<cublasHandle_t>(ds.cublas_handle));
            ds.cublas_handle = nullptr;
        }
    }
    devs_.clear();
    acc_slots_.clear();
    acc_used_b_ = 0;
    if (h_tile_pinned_) {
        cudaFreeHost(h_tile_pinned_);
        h_tile_pinned_ = nullptr;
        h_tile_cap_ = 0;
    }
    for (int i = 0; i < AMP_CAL_RING_SLOTS; ++i) {
        if (h_triu_pinned_[i]) {
            cudaFreeHost(h_triu_pinned_[i]);
            h_triu_pinned_[i] = nullptr;
        }
    }
    h_triu_cap_ = 0;
    ready_ = false;
}

bool AmpCalCudaCtx::is_gpu_resident(const void * host_ptr) const {
    return acc_slots_.find(host_ptr) != acc_slots_.end();
}

int AmpCalCudaCtx::resolve_ptr_device(const void * ptr, bool is_dev) const {
    if (!is_dev) return default_dev_;
    if (!ptr) return -1;
    cudaPointerAttributes attr{};
    const cudaError_t e = cudaPointerGetAttributes(&attr, ptr);
    if (e != cudaSuccess) {
        (void) cudaGetLastError();
        return -1;
    }
    if (attr.type == cudaMemoryTypeHost || attr.type == cudaMemoryTypeUnregistered || attr.device < 0) {
        return -1;
    }
    return attr.device;
}

AmpCalCudaCtx::DevState * AmpCalCudaCtx::get_or_create_dev(int dev_id) {
    auto it = devs_.find(dev_id);
    if (it != devs_.end()) return &it->second;

    CudaDeviceGuard guard(dev_id);
    if (!guard.active) return nullptr;

    cublasHandle_t h = nullptr;
    if (!cb_ok(cublasCreate(&h), "cublasCreate")) return nullptr;
    const bool pedantic = amp_cal_pedantic_math_env();
    const cublasMath_t mm = pedantic ? CUBLAS_PEDANTIC_MATH : CUBLAS_TF32_TENSOR_OP_MATH;
    if (!cb_ok(cublasSetMathMode(h, mm), "cublasSetMathMode")) {
        cublasDestroy(h);
        return nullptr;
    }
    DevState ds;
    ds.dev_id        = dev_id;
    ds.cublas_handle = reinterpret_cast<void *>(h);
    ds.cur_math_mode = (int) mm;
    auto [ins, _] = devs_.emplace(dev_id, std::move(ds));
    return &ins->second;
}

bool AmpCalCudaCtx::set_cublas_math_for_k(DevState & ds, int64_t K) {
    const bool want_pedantic = amp_cal_pedantic_math_env() || (K <= 16);
    const cublasMath_t target = want_pedantic ? CUBLAS_PEDANTIC_MATH : CUBLAS_TF32_TENSOR_OP_MATH;
    if (ds.cur_math_mode == (int) target) return true;
    auto h = reinterpret_cast<cublasHandle_t>(ds.cublas_handle);
    if (!cb_ok(cublasSetMathMode(h, target), "cublasSetMathMode switch")) return false;
    ds.cur_math_mode = (int) target;
    return true;
}

bool AmpCalCudaCtx::ensure_streams(DevState & ds) {
    if (!ds.stream_cal) {
        cudaStream_t s = nullptr;
        if (!cu_ok(cudaStreamCreate(&s), "cudaStreamCreate stream_cal")) return false;
        ds.stream_cal = reinterpret_cast<void *>(s);
    }
    if (!ds.stream_d2h) {
        cudaStream_t s = nullptr;
        if (!cu_ok(cudaStreamCreate(&s), "cudaStreamCreate stream_d2h")) return false;
        ds.stream_d2h = reinterpret_cast<void *>(s);
    }
    if (!ds.ev_x_consumed) {
        cudaEvent_t ev = nullptr;
        if (!cu_ok(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming), "cudaEventCreate ev_x_consumed")) return false;
        ds.ev_x_consumed = reinterpret_cast<void *>(ev);
    }
    if (!ds.ev_gate) {
        cudaEvent_t ev = nullptr;
        if (!cu_ok(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming), "cudaEventCreate ev_gate")) return false;
        ds.ev_gate = reinterpret_cast<void *>(ev);
    }
    for (int i = 0; i < AMP_CAL_RING_SLOTS; ++i) {
        if (!ds.ev_pack_done[i]) {
            cudaEvent_t ev = nullptr;
            if (!cu_ok(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming), "cudaEventCreate ev_pack_done")) return false;
            ds.ev_pack_done[i] = reinterpret_cast<void *>(ev);
        }
        if (!ds.ev_d2h_done[i]) {
            cudaEvent_t ev = nullptr;
            if (!cu_ok(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming), "cudaEventCreate ev_d2h_done")) return false;
            ds.ev_d2h_done[i] = reinterpret_cast<void *>(ev);
        }
    }
    return true;
}

bool AmpCalCudaCtx::ensure_flags(DevState & ds) {
    if (!ds.d_bad_flag) {
        if (!cu_ok(cudaMalloc(&ds.d_bad_flag, sizeof(uint32_t)), "malloc d_bad_flag")) return false;
        if (!cu_ok(cudaMemset(ds.d_bad_flag, 0, sizeof(uint32_t)), "memset d_bad_flag")) return false;
    }
    if (!ds.d_diag_bad_rows) {
        if (!cu_ok(cudaMalloc(&ds.d_diag_bad_rows, sizeof(unsigned long long)), "malloc d_diag_bad_rows")) return false;
        if (!cu_ok(cudaMemset(ds.d_diag_bad_rows, 0, sizeof(unsigned long long)), "memset d_diag_bad_rows")) return false;
    }
    return true;
}

bool AmpCalCudaCtx::ensure_x_scratch(DevState & ds, size_t n_floats) {
    if (n_floats <= ds.d_x_cap) return true;
    if (ds.stream_cal) (void) cudaStreamSynchronize(reinterpret_cast<cudaStream_t>(ds.stream_cal));
    if (ds.d_x_scratch) { cudaFree(ds.d_x_scratch); ds.d_x_scratch = nullptr; ds.d_x_cap = 0; }
    if (!cu_ok(cudaMalloc(&ds.d_x_scratch, n_floats * sizeof(float)), "malloc d_x_scratch")) return false;
    ds.d_x_cap = n_floats;
    return true;
}

bool AmpCalCudaCtx::ensure_d_tile_scratch(DevState & ds, size_t n_floats) {
    if (n_floats <= ds.d_tile_cap) return true;
    if (ds.stream_cal) (void) cudaStreamSynchronize(reinterpret_cast<cudaStream_t>(ds.stream_cal));
    if (ds.d_tile) { cudaFree(ds.d_tile); ds.d_tile = nullptr; ds.d_tile_cap = 0; }
    if (!cu_ok(cudaMalloc(&ds.d_tile, n_floats * sizeof(float)), "malloc d_tile")) return false;
    ds.d_tile_cap = n_floats;
    return true;
}

bool AmpCalCudaCtx::ensure_h_tile_pinned(size_t n_floats) {
    if (n_floats <= h_tile_cap_) return true;
    if (h_tile_pinned_) { cudaFreeHost(h_tile_pinned_); h_tile_pinned_ = nullptr; h_tile_cap_ = 0; }
    if (!cu_ok(cudaMallocHost(&h_tile_pinned_, n_floats * sizeof(float)), "mallocHost h_tile_pinned")) return false;
    h_tile_cap_ = n_floats;
    return true;
}

bool AmpCalCudaCtx::ensure_triu_ring_scratch(DevState & ds, size_t n_floats_per_slot) {
    if (n_floats_per_slot == 0 || n_floats_per_slot > AMP_CAL_TRIU_SLOT_FLOATS) {
        fprintf(stderr, "[amp-cal-cuda] invalid triu slot size %zu (cap %zu)\n", n_floats_per_slot, AMP_CAL_TRIU_SLOT_FLOATS);
        return false;
    }
    if (!ring_) {
        ring_ = new RingImpl();
    }
    if (n_floats_per_slot > ds.d_triu_cap) {
        if (!drain_ring_queue()) return false;
        if (ds.stream_cal) (void) cudaStreamSynchronize(reinterpret_cast<cudaStream_t>(ds.stream_cal));
        if (ds.stream_d2h) (void) cudaStreamSynchronize(reinterpret_cast<cudaStream_t>(ds.stream_d2h));
        for (int i = 0; i < AMP_CAL_RING_SLOTS; ++i) {
            if (ds.d_triu[i]) { cudaFree(ds.d_triu[i]); ds.d_triu[i] = nullptr; }
        }
        ds.d_triu_cap = 0;
        for (int i = 0; i < AMP_CAL_RING_SLOTS; ++i) {
            if (!cu_ok(cudaMalloc(&ds.d_triu[i], n_floats_per_slot * sizeof(float)), "malloc d_triu ring")) {
                for (int j = 0; j < i; ++j) {
                    cudaFree(ds.d_triu[j]);
                    ds.d_triu[j] = nullptr;
                }
                return false;
            }
        }
        ds.d_triu_cap = n_floats_per_slot;
    }
    if (n_floats_per_slot > h_triu_cap_) {
        if (!drain_ring_queue()) return false;
        for (int i = 0; i < AMP_CAL_RING_SLOTS; ++i) {
            if (h_triu_pinned_[i]) { cudaFreeHost(h_triu_pinned_[i]); h_triu_pinned_[i] = nullptr; }
        }
        h_triu_cap_ = 0;
        for (int i = 0; i < AMP_CAL_RING_SLOTS; ++i) {
            if (!cu_ok(cudaMallocHost(&h_triu_pinned_[i], n_floats_per_slot * sizeof(float)), "mallocHost h_triu_pinned ring")) {
                for (int j = 0; j < i; ++j) {
                    cudaFreeHost(h_triu_pinned_[j]);
                    h_triu_pinned_[j] = nullptr;
                }
                return false;
            }
        }
        h_triu_cap_ = n_floats_per_slot;
    }
    return true;
}

bool AmpCalCudaCtx::ensure_ids_scratch(DevState & ds, size_t n_ints) {
    if (n_ints <= ds.d_ids_cap) return true;
    if (ds.stream_cal) (void) cudaStreamSynchronize(reinterpret_cast<cudaStream_t>(ds.stream_cal));
    if (ds.d_ids_scratch) { cudaFree(ds.d_ids_scratch); ds.d_ids_scratch = nullptr; ds.d_ids_cap = 0; }
    if (!cu_ok(cudaMalloc(&ds.d_ids_scratch, n_ints * sizeof(int32_t)), "malloc d_ids_scratch")) return false;
    ds.d_ids_cap = n_ints;
    return true;
}

bool AmpCalCudaCtx::ensure_sqrt_w(DevState & ds, const float * sqrt_w_host, int64_t n_tok, const float ** d_out) {
    *d_out = nullptr;
    if (!sqrt_w_host || n_tok <= 0) return true;
    const size_t need = (size_t) n_tok;
    if (need > ds.d_sqrt_w_cap) {
        if (ds.stream_cal) (void) cudaStreamSynchronize(reinterpret_cast<cudaStream_t>(ds.stream_cal));
        if (ds.d_sqrt_w) { cudaFree(ds.d_sqrt_w); ds.d_sqrt_w = nullptr; ds.d_sqrt_w_cap = 0; }
        if (!cu_ok(cudaMalloc(&ds.d_sqrt_w, need * sizeof(float)), "malloc d_sqrt_w")) return false;
        ds.d_sqrt_w_cap = need;
    }
    cudaStream_t stream_cal = reinterpret_cast<cudaStream_t>(ds.stream_cal);
    if (!cu_ok(cudaMemcpyAsync(ds.d_sqrt_w, sqrt_w_host, need * sizeof(float), cudaMemcpyHostToDevice, stream_cal), "H2D sqrt_w")) {
        return false;
    }
    *d_out = ds.d_sqrt_w;
    return true;
}

bool AmpCalCudaCtx::ensure_moe_diag_scratch(DevState & ds, size_t n_experts, size_t K) {
    const size_t need_d = n_experts * K;
    if (need_d > ds.d_moe_diag_cap) {
        if (ds.stream_cal) (void) cudaStreamSynchronize(reinterpret_cast<cudaStream_t>(ds.stream_cal));
        if (ds.d_moe_diag) { cudaFree(ds.d_moe_diag); ds.d_moe_diag = nullptr; ds.d_moe_diag_cap = 0; }
        if (!cu_ok(cudaMalloc(&ds.d_moe_diag, need_d * sizeof(double)), "malloc d_moe_diag")) return false;
        ds.d_moe_diag_cap = need_d;
    }
    if (n_experts > ds.d_moe_cnt_cap) {
        if (ds.stream_cal) (void) cudaStreamSynchronize(reinterpret_cast<cudaStream_t>(ds.stream_cal));
        if (ds.d_moe_cnt) { cudaFree(ds.d_moe_cnt); ds.d_moe_cnt = nullptr; ds.d_moe_cnt_cap = 0; }
        if (!cu_ok(cudaMalloc(&ds.d_moe_cnt, n_experts * sizeof(uint32_t)), "malloc d_moe_cnt")) return false;
        ds.d_moe_cnt_cap = n_experts;
    }
    return true;
}

bool AmpCalCudaCtx::drain_ring_queue() {
    if (!ring_) return true;
    return ring_->wait_idle();
}

bool AmpCalCudaCtx::flush_single_slot(const void * host_ptr, bool release) {
    auto it = acc_slots_.find(host_ptr);
    if (it == acc_slots_.end()) return true;
    if (!drain_ring_queue()) return false;
    GpuAccSlot & sl = it->second;
    CudaDeviceGuard g(sl.dev_id);
    if (!g.active) return false;
    auto dit = devs_.find(sl.dev_id);
    if (dit != devs_.end() && dit->second.stream_cal) {
        if (!cu_ok(cudaStreamSynchronize(reinterpret_cast<cudaStream_t>(dit->second.stream_cal)), "sync slot flush")) return false;
    }
    if (sl.dirty && sl.d_ptr && sl.host_ptr && sl.n_bytes > 0) {
        if (!cu_ok(cudaMemcpy(sl.host_ptr, sl.d_ptr, sl.n_bytes, cudaMemcpyDeviceToHost), "D2H flush acc slot")) return false;
        sl.dirty = false;
    }
    if (release) {
        if (sl.d_ptr) {
            cudaFree(sl.d_ptr);
            if (acc_used_b_ >= sl.n_bytes) acc_used_b_ -= sl.n_bytes;
            else acc_used_b_ = 0;
        }
        acc_slots_.erase(it);
    }
    return true;
}

void * AmpCalCudaCtx::ensure_gpu_acc_slot(DevState & ds, void * host_ptr, size_t n_bytes, bool * failed_out) {
    if (failed_out) *failed_out = false;
    if (!use_gpu_acc_ || !host_ptr || n_bytes == 0) return nullptr;

    auto it = acc_slots_.find(host_ptr);
    if (it != acc_slots_.end()) {
        if (it->second.dev_id == ds.dev_id && it->second.n_bytes == n_bytes) {
            it->second.dirty = true;
            return it->second.d_ptr;
        }
        // Device changed or buffer resized: flush back to host cleanly before re-allocating.
        if (!flush_single_slot(host_ptr, /*release=*/true)) {
            if (failed_out) *failed_out = true;
            return nullptr;
        }
    }

    if (acc_hard_cap_b_ > 0 && acc_used_b_ + n_bytes > acc_hard_cap_b_) {
        if (!ds.acc_spill_warned) {
            ds.acc_spill_warned = 1;
            fprintf(stderr, "[amp-cal-cuda] info: GPU accumulator cap reached (%.1f/%.1f MiB); spilling overflow tiles via async pinned ring buffer\n",
                    (double) acc_used_b_ / 1048576.0, (double) acc_hard_cap_b_ / 1048576.0);
        }
        return nullptr;
    }

    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) {
        (void) cudaGetLastError();
        return nullptr;
    }
    if (free_b < acc_headroom_b_ + n_bytes) {
        if (!ds.acc_spill_warned) {
            ds.acc_spill_warned = 1;
            fprintf(stderr, "[amp-cal-cuda] info: VRAM headroom guard (free %.1f MiB, headroom %.1f MiB, need %.1f MiB); spilling overflow tiles via async pinned ring buffer\n",
                    (double) free_b / 1048576.0, (double) acc_headroom_b_ / 1048576.0, (double) n_bytes / 1048576.0);
        }
        return nullptr;
    }

    void * d_ptr = nullptr;
    if (cudaMalloc(&d_ptr, n_bytes) != cudaSuccess) {
        (void) cudaGetLastError();
        if (!ds.acc_spill_warned) {
            ds.acc_spill_warned = 1;
            fprintf(stderr, "[amp-cal-cuda] info: cudaMalloc %.1f MiB declined for GPU accumulator; spilling via async pinned ring buffer\n",
                    (double) n_bytes / 1048576.0);
        }
        return nullptr;
    }

    // Drain any in-flight host ring-buffer additions before seeding from host_ptr to prevent stale H2D / race.
    if (!drain_ring_queue()) {
        if (failed_out) *failed_out = true;
        return nullptr;
    }

    // Seed from host buffer so zero-init AND checkpoint-resume both work identically.
    cudaStream_t stream_cal = reinterpret_cast<cudaStream_t>(ds.stream_cal);
    if (!cu_ok(cudaMemcpyAsync(d_ptr, host_ptr, n_bytes, cudaMemcpyHostToDevice, stream_cal), "H2D seed GPU acc")) {
        cudaFree(d_ptr);
        if (failed_out) *failed_out = true;
        return nullptr;
    }

    GpuAccSlot sl;
    sl.dev_id   = ds.dev_id;
    sl.d_ptr    = d_ptr;
    sl.host_ptr = host_ptr;
    sl.n_bytes  = n_bytes;
    sl.dirty    = true;
    acc_slots_.emplace(host_ptr, sl);
    acc_used_b_ += n_bytes;
    return d_ptr;
}

bool AmpCalCudaCtx::flush_gpu_acc(
        bool release,
        bool * nonfinite_out,
        uint64_t * gate_nonfinite_out,
        uint64_t * diag_bad_rows_out) {
    if (nonfinite_out)      *nonfinite_out = false;
    if (gate_nonfinite_out) *gate_nonfinite_out = 0;
    if (diag_bad_rows_out)  *diag_bad_rows_out = 0;
    if (!ready_) return true;

    bool ok = drain_ring_queue();

    // Sync all device streams first.
    for (auto & kv : devs_) {
        DevState & ds = kv.second;
        CudaDeviceGuard g(ds.dev_id);
        if (!g.active) { ok = false; continue; }
        if (ds.stream_cal && !cu_ok(cudaStreamSynchronize(reinterpret_cast<cudaStream_t>(ds.stream_cal)), "flush sync stream_cal")) ok = false;
        if (ds.stream_d2h && !cu_ok(cudaStreamSynchronize(reinterpret_cast<cudaStream_t>(ds.stream_d2h)), "flush sync stream_d2h")) ok = false;

        if (ds.d_bad_flag) {
            uint32_t bf = 0;
            if (!cu_ok(cudaMemcpy(&bf, ds.d_bad_flag, sizeof(uint32_t), cudaMemcpyDeviceToHost), "D2H bad_flag")) {
                ok = false;
            } else if (bf) {
                if (nonfinite_out) *nonfinite_out = true;
                if (!cu_ok(cudaMemset(ds.d_bad_flag, 0, sizeof(uint32_t)), "reset d_bad_flag")) ok = false;
            }
        }
        if (ds.d_diag_bad_rows) {
            unsigned long long br = 0;
            if (!cu_ok(cudaMemcpy(&br, ds.d_diag_bad_rows, sizeof(unsigned long long), cudaMemcpyDeviceToHost), "D2H diag_bad_rows")) {
                ok = false;
            } else if (br) {
                if (diag_bad_rows_out) *diag_bad_rows_out += (uint64_t) br;
                if (!cu_ok(cudaMemset(ds.d_diag_bad_rows, 0, sizeof(unsigned long long)), "reset d_diag_bad_rows")) ok = false;
            }
        }
    }

    // Flush Hessian accumulator slots.
    std::vector<const void *> to_erase;
    for (auto & kv : acc_slots_) {
        GpuAccSlot & sl = kv.second;
        CudaDeviceGuard g(sl.dev_id);
        if (!g.active) { ok = false; continue; }
        if (sl.dirty && sl.d_ptr && sl.host_ptr && sl.n_bytes > 0) {
            if (!cu_ok(cudaMemcpy(sl.host_ptr, sl.d_ptr, sl.n_bytes, cudaMemcpyDeviceToHost), "D2H flush acc")) {
                ok = false;
            } else {
                sl.dirty = false;
            }
        }
        if (release) {
            if (sl.d_ptr) {
                cudaFree(sl.d_ptr);
                sl.d_ptr = nullptr;
            }
            to_erase.push_back(kv.first);
        }
    }
    if (release) {
        for (const void * p : to_erase) acc_slots_.erase(p);
        acc_used_b_ = 0;
        for (auto & kv : devs_) kv.second.acc_spill_warned = 0;
    }

    // Flush MoE router gate-mass GPU accumulators.
    for (auto & kv : devs_) {
        DevState & ds = kv.second;
        CudaDeviceGuard g(ds.dev_id);
        if (!g.active) { ok = false; continue; }
        for (auto & gkv : ds.gate_acc) {
            GateAccGpu & ga = gkv.second;
            if (ga.dirty && ga.n_expert > 0) {
                const size_t ne = (size_t) ga.n_expert;
                if (ga.h_hits && !cu_ok(cudaMemcpy(ga.h_hits, ga.d_hits, ne * sizeof(unsigned long long), cudaMemcpyDeviceToHost), "D2H gate hits")) ok = false;
                if (ga.h_sum  && !cu_ok(cudaMemcpy(ga.h_sum,  ga.d_sum,  ne * sizeof(double), cudaMemcpyDeviceToHost), "D2H gate sum")) ok = false;
                if (ga.h_sq   && !cu_ok(cudaMemcpy(ga.h_sq,   ga.d_sq,   ne * sizeof(double), cudaMemcpyDeviceToHost), "D2H gate sq")) ok = false;
                unsigned long long ev = 0, nf = 0;
                if (!cu_ok(cudaMemcpy(&ev, ga.d_events, sizeof(unsigned long long), cudaMemcpyDeviceToHost), "D2H gate events")) ok = false;
                if (!cu_ok(cudaMemcpy(&nf, ga.d_nonfinite, sizeof(unsigned long long), cudaMemcpyDeviceToHost), "D2H gate nonfinite")) ok = false;
                if (ga.h_events) *ga.h_events = (uint64_t) ev;
                if (nf > 0) {
                    if (ga.h_nonfinite) *ga.h_nonfinite += (uint64_t) nf;
                    if (gate_nonfinite_out) *gate_nonfinite_out += (uint64_t) nf;
                    if (!cu_ok(cudaMemset(ga.d_nonfinite, 0, sizeof(unsigned long long)), "reset gate d_nonfinite")) ok = false;
                }
                ga.dirty = false;
            }
            if (release) {
                if (ga.d_hits)      cudaFree(ga.d_hits);
                if (ga.d_sum)       cudaFree(ga.d_sum);
                if (ga.d_sq)        cudaFree(ga.d_sq);
                if (ga.d_events)    cudaFree(ga.d_events);
                if (ga.d_nonfinite) cudaFree(ga.d_nonfinite);
            }
        }
        if (release) {
            ds.gate_acc.clear();
            for (auto & skv : ds.gate_stash) {
                if (skv.second.d_ids) cudaFree(skv.second.d_ids);
            }
            ds.gate_stash.clear();
        }
    }
    return ok;
}

bool AmpCalCudaCtx::ring_enqueue_triu_banded(
        DevState & ds,
        const float * d_tile,
        int64_t r0,
        int64_t mr,
        int64_t K,
        double * dst_triu_f64,
        double * dst_diag_f64,
        bool allow_parallel_host,
        uint64_t * d2h_bytes_out) {
    const size_t n_tri = (size_t) mr * (size_t) (mr + 1) / 2u;
    const size_t slot_need = std::min<size_t>(n_tri, AMP_CAL_TRIU_SLOT_FLOATS);
    if (!ensure_streams(ds) || !ensure_triu_ring_scratch(ds, slot_need)) return false;

    cudaStream_t stream_cal = reinterpret_cast<cudaStream_t>(ds.stream_cal);
    cudaStream_t stream_d2h = reinterpret_cast<cudaStream_t>(ds.stream_d2h);

    for (int64_t b_beg = 0; b_beg < mr; ) {
        const int64_t b_end = triu_band_end(b_beg, mr, AMP_CAL_TRIU_SLOT_FLOATS);
        const size_t n_el = triu_row_off(b_end, mr) - triu_row_off(b_beg, mr);
        const int s = ring_->acquire_slot();
        if (s < 0) return false;

        cudaEvent_t ev_pack = reinterpret_cast<cudaEvent_t>(ds.ev_pack_done[s]);
        cudaEvent_t ev_d2h  = reinterpret_cast<cudaEvent_t>(ds.ev_d2h_done[s]);

        launch_pack_triu_rows(d_tile, mr, b_beg, b_end, ds.d_triu[s], stream_cal);
        if (!cu_ok(cudaGetLastError(), "k_amp_pack_triu_rows ring launch") ||
            !cu_ok(cudaEventRecord(ev_pack, stream_cal), "record ev_pack ring") ||
            !cu_ok(cudaStreamWaitEvent(stream_d2h, ev_pack, 0), "wait ev_pack ring") ||
            !cu_ok(cudaMemcpyAsync(h_triu_pinned_[s], ds.d_triu[s], n_el * sizeof(float), cudaMemcpyDeviceToHost, stream_d2h), "D2H async triu ring") ||
            !cu_ok(cudaEventRecord(ev_d2h, stream_d2h), "record ev_d2h ring")) {
            ring_->release_slot_unused(s);
            return false;
        }
        RingImpl::Job j;
        j.kind                = RingImpl::JOB_TRIU_BAND;
        j.dev_id              = ds.dev_id;
        j.slot                = s;
        j.ev_d2h              = ev_d2h;
        j.h_src               = h_triu_pinned_[s];
        j.r0                  = r0;
        j.mr                  = mr;
        j.b_beg               = b_beg;
        j.b_end               = b_end;
        j.K                   = K;
        j.n_elems             = n_el;
        j.dst_triu            = dst_triu_f64;
        j.dst_diag            = dst_diag_f64;
        j.allow_parallel_host = allow_parallel_host;
        ring_->push(j);
        if (d2h_bytes_out) *d2h_bytes_out += (uint64_t) (n_el * sizeof(float));
        b_beg = b_end;
    }
    return true;
}

bool AmpCalCudaCtx::ring_enqueue_rect_banded(
        DevState & ds,
        const float * d_tile,
        int64_t r0,
        int64_t mr,
        int64_t c0,
        int64_t mc,
        int64_t K,
        double * dst_triu_f64,
        bool allow_parallel_host,
        uint64_t * d2h_bytes_out) {
    if (mr <= 0 || mc <= 0) return true;
    const size_t slot_need = std::min<size_t>((size_t) mr * (size_t) mc, AMP_CAL_TRIU_SLOT_FLOATS);
    if (!ensure_streams(ds) || !ensure_triu_ring_scratch(ds, slot_need)) return false;

    const int64_t rows_per_band = std::max<int64_t>(1, (int64_t) (AMP_CAL_TRIU_SLOT_FLOATS / (size_t) mc));
    cudaStream_t stream_cal = reinterpret_cast<cudaStream_t>(ds.stream_cal);
    cudaStream_t stream_d2h = reinterpret_cast<cudaStream_t>(ds.stream_d2h);

    for (int64_t b_beg = 0; b_beg < mr; b_beg += rows_per_band) {
        const int64_t b_end = std::min<int64_t>(mr, b_beg + rows_per_band);
        const int64_t n_rows = b_end - b_beg;
        const size_t n_el = (size_t) n_rows * (size_t) mc;
        const int s = ring_->acquire_slot();
        if (s < 0) return false;

        cudaEvent_t ev_pack = reinterpret_cast<cudaEvent_t>(ds.ev_pack_done[s]);
        cudaEvent_t ev_d2h  = reinterpret_cast<cudaEvent_t>(ds.ev_d2h_done[s]);

        constexpr int WARPS_PER_BLK = 8;
        const unsigned grid = (unsigned) ((n_rows + WARPS_PER_BLK - 1) / WARPS_PER_BLK);
        k_amp_pack_rect_rows<<<grid, WARPS_PER_BLK * 32, 0, stream_cal>>>(d_tile, mc, b_beg, b_end, ds.d_triu[s]);
        if (!cu_ok(cudaGetLastError(), "k_amp_pack_rect_rows ring launch") ||
            !cu_ok(cudaEventRecord(ev_pack, stream_cal), "record ev_pack rect") ||
            !cu_ok(cudaStreamWaitEvent(stream_d2h, ev_pack, 0), "wait ev_pack rect") ||
            !cu_ok(cudaMemcpyAsync(h_triu_pinned_[s], ds.d_triu[s], n_el * sizeof(float), cudaMemcpyDeviceToHost, stream_d2h), "D2H async rect ring") ||
            !cu_ok(cudaEventRecord(ev_d2h, stream_d2h), "record ev_d2h rect")) {
            ring_->release_slot_unused(s);
            return false;
        }
        RingImpl::Job j;
        j.kind                = RingImpl::JOB_RECT_BAND;
        j.dev_id              = ds.dev_id;
        j.slot                = s;
        j.ev_d2h              = ev_d2h;
        j.h_src               = h_triu_pinned_[s];
        j.r0                  = r0;
        j.mr                  = mr;
        j.c0                  = c0;
        j.mc                  = mc;
        j.b_beg               = b_beg;
        j.b_end               = b_end;
        j.K                   = K;
        j.n_elems             = n_el;
        j.dst_triu            = dst_triu_f64;
        j.dst_diag            = nullptr;
        j.allow_parallel_host = allow_parallel_host;
        ring_->push(j);
        if (d2h_bytes_out) *d2h_bytes_out += (uint64_t) (n_el * sizeof(float));
    }
    return true;
}

bool AmpCalCudaCtx::ring_enqueue_full_triu_fast(
        DevState & ds,
        const float * d_tile,
        int64_t K,
        double * dst_triu_f64,
        uint64_t * d2h_bytes_out) {
    const size_t n_tri = (size_t) K * (size_t) (K + 1) / 2u;
    if (!ensure_streams(ds) || !ensure_triu_ring_scratch(ds, n_tri)) return false;

    const int s = ring_->acquire_slot();
    if (s < 0) return false;

    cudaStream_t stream_cal = reinterpret_cast<cudaStream_t>(ds.stream_cal);
    cudaStream_t stream_d2h = reinterpret_cast<cudaStream_t>(ds.stream_d2h);
    cudaEvent_t ev_pack = reinterpret_cast<cudaEvent_t>(ds.ev_pack_done[s]);
    cudaEvent_t ev_d2h  = reinterpret_cast<cudaEvent_t>(ds.ev_d2h_done[s]);

    launch_pack_triu_rows(d_tile, K, 0, K, ds.d_triu[s], stream_cal);
    if (!cu_ok(cudaGetLastError(), "k_amp_pack_triu_rows fast ring") ||
        !cu_ok(cudaEventRecord(ev_pack, stream_cal), "record ev_pack fast ring") ||
        !cu_ok(cudaStreamWaitEvent(stream_d2h, ev_pack, 0), "wait ev_pack fast ring") ||
        !cu_ok(cudaMemcpyAsync(h_triu_pinned_[s], ds.d_triu[s], n_tri * sizeof(float), cudaMemcpyDeviceToHost, stream_d2h), "D2H async fast ring") ||
        !cu_ok(cudaEventRecord(ev_d2h, stream_d2h), "record ev_d2h fast ring")) {
        ring_->release_slot_unused(s);
        return false;
    }

    RingImpl::Job j;
    j.kind                = RingImpl::JOB_FULL_TRIU;
    j.dev_id              = ds.dev_id;
    j.slot                = s;
    j.ev_d2h              = ev_d2h;
    j.h_src               = h_triu_pinned_[s];
    j.K                   = K;
    j.n_elems             = n_tri;
    j.dst_triu            = dst_triu_f64;
    j.allow_parallel_host = false;
    ring_->push(j);
    if (d2h_bytes_out) *d2h_bytes_out += (uint64_t) (n_tri * sizeof(float));
    return true;
}

bool AmpCalCudaCtx::accumulate_syrk_upper(
        const float * X_ptr,
        bool is_device_ptr,
        int64_t K,
        int64_t N_tok,
        int64_t lda,
        double * H_triu_acc_f64,
        double * diag_acc_f64,
        int64_t tile_size_override,
        const float * sqrt_w_host) {
    if (!ready_ || !X_ptr || !H_triu_acc_f64 || K <= 0 || N_tok <= 0 || lda < K) return false;

    const int dev_id = resolve_ptr_device(X_ptr, is_device_ptr);
    if (dev_id < 0) return false;
    DevState * ds = get_or_create_dev(dev_id);
    if (!ds) return false;

    CudaDeviceGuard guard(dev_id);
    if (!guard.active) return false;
    if (!ensure_streams(*ds) || !ensure_flags(*ds)) return false;
    if (!set_cublas_math_for_k(*ds, K)) return false;

    auto handle = reinterpret_cast<cublasHandle_t>(ds->cublas_handle);
    cudaStream_t stream_cal = reinterpret_cast<cudaStream_t>(ds->stream_cal);
    if (!cb_ok(cublasSetStream(handle, stream_cal), "cublasSetStream syrk")) return false;

    PhaseClock pc;
    if (g_syrk_t.on) {
        std::lock_guard<std::mutex> lk(g_syrk_t.mu);
        ++g_syrk_t.calls;
    }

    const float * d_X = X_ptr;
    int64_t eff_lda = lda;
    bool using_dev_caller_buf = is_device_ptr;

    if (!is_device_ptr) {
        const size_t n_f = (size_t) N_tok * (size_t) K;
        if (!ensure_x_scratch(*ds, n_f)) return false;
        if (lda == K) {
            if (!cu_ok(cudaMemcpyAsync(ds->d_x_scratch, X_ptr, n_f * sizeof(float), cudaMemcpyHostToDevice, stream_cal), "H2D X")) return false;
        } else {
            if (!cu_ok(cudaMemcpy2DAsync(
                    ds->d_x_scratch, (size_t) K * sizeof(float),
                    X_ptr, (size_t) lda * sizeof(float),
                    (size_t) K * sizeof(float), (size_t) N_tok,
                    cudaMemcpyHostToDevice, stream_cal), "H2D2D X")) {
                return false;
            }
        }
        // Sync only if host caller buffer might be modified on return (we wait after Sgemm or right now if weighted).
        d_X = ds->d_x_scratch;
        eff_lda = K;
        using_dev_caller_buf = false;
        if (sqrt_w_host) {
            const float * d_sw = nullptr;
            if (!ensure_sqrt_w(*ds, sqrt_w_host, N_tok, &d_sw)) return false;
            k_amp_scale_rows_f32<<<(unsigned) N_tok, 256, 0, stream_cal>>>(d_X, K, N_tok, K, d_sw, ds->d_x_scratch);
            if (!cu_ok(cudaGetLastError(), "k_amp_scale_rows_f32 host")) return false;
        }
    } else if (sqrt_w_host) {
        // Scale on GPU directly into d_x_scratch: ZERO D2H->CPU->H2D round-trip!
        const size_t n_f = (size_t) N_tok * (size_t) K;
        if (!ensure_x_scratch(*ds, n_f)) return false;
        const float * d_sw = nullptr;
        if (!ensure_sqrt_w(*ds, sqrt_w_host, N_tok, &d_sw)) return false;
        k_amp_scale_rows_f32<<<(unsigned) N_tok, 256, 0, stream_cal>>>(X_ptr, K, N_tok, lda, d_sw, ds->d_x_scratch);
        if (!cu_ok(cudaGetLastError(), "k_amp_scale_rows_f32 dev")) return false;
        // Wait until scaling has finished reading caller's X_ptr so ggml may safely reuse it on return.
        cudaEvent_t ev_x = reinterpret_cast<cudaEvent_t>(ds->ev_x_consumed);
        if (!cu_ok(cudaEventRecord(ev_x, stream_cal), "record ev_x_consumed scale") ||
            !cu_ok(cudaEventSynchronize(ev_x), "sync ev_x_consumed scale")) {
            return false;
        }
        d_X = ds->d_x_scratch;
        eff_lda = K;
        using_dev_caller_buf = false;
    }
    pc.lap(0);

    const int64_t T = (tile_size_override > 0)
        ? std::min<int64_t>(tile_size_override, AMP_CAL_MAX_CUDA_TILE)
        : std::min<int64_t>(K, AMP_CAL_MAX_CUDA_TILE);
    const bool need_full_verify = (K <= 16 && std::getenv("AMP_CAL_VERIFY") != nullptr);
    if (!ensure_d_tile_scratch(*ds, (size_t) T * (size_t) T)) return false;

    // Try GPU-resident FP64 Hessian accumulator pool first (skipped during tiny-K verify).
    const size_t n_tri = (size_t) K * (size_t) (K + 1) / 2u;
    double * d_H_triu = nullptr;
    double * d_diag   = nullptr;
    if (!need_full_verify && use_gpu_acc_) {
        bool fail = false;
        d_H_triu = reinterpret_cast<double *>(ensure_gpu_acc_slot(*ds, H_triu_acc_f64, n_tri * sizeof(double), &fail));
        if (fail) return false;
        if (d_H_triu && diag_acc_f64) {
            d_diag = reinterpret_cast<double *>(ensure_gpu_acc_slot(*ds, diag_acc_f64, (size_t) K * sizeof(double), &fail));
            if (fail) return false;
            if (!d_diag) {
                // Keep pair consistent: flush+release H_triu and spill both to host ring buffer.
                if (!flush_single_slot(H_triu_acc_f64, /*release=*/true)) return false;
                d_H_triu = nullptr;
            }
        }
    }

    const bool on_gpu = (d_H_triu != nullptr);
    if (g_syrk_t.on) {
        std::lock_guard<std::mutex> lk(g_syrk_t.mu);
        if (on_gpu) ++g_syrk_t.gpu_acc_calls;
        else        ++g_syrk_t.host_spill_calls;
    }

    // If spilling to host and a previous GPU slot is somehow unused (shouldn't happen), ensure clean ordering.
    const float alpha = 1.0f;
    const float beta  = 0.0f;

    if (need_full_verify && T >= K) {
        if (!ensure_h_tile_pinned((size_t) K * (size_t) K)) return false;
        if (!cb_ok(amp_gram_lower_chunked(handle, K, N_tok, d_X, eff_lda, ds->d_tile), "amp_gram_lower verify")) return false;
        const size_t diag_bytes = (size_t) K * (size_t) K * sizeof(float);
        if (!cu_ok(cudaMemcpyAsync(h_tile_pinned_, ds->d_tile, diag_bytes, cudaMemcpyDeviceToHost, stream_cal), "D2H diag verify") ||
            !cu_ok(cudaStreamSynchronize(stream_cal), "sync diag verify")) {
            return false;
        }
        std::vector<float> hx((size_t) N_tok * (size_t) eff_lda);
        if (cudaMemcpy(hx.data(), d_X, hx.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess) {
            double mx = 0.0, er = 0.0;
            for (int64_t dr = 0; dr < K; ++dr) for (int64_t r = dr; r < K; ++r) {
                double ref = 0.0;
                for (int64_t t = 0; t < N_tok; ++t) ref += (double) hx[(size_t) t * (size_t) eff_lda + (size_t) r] * (double) hx[(size_t) t * (size_t) eff_lda + (size_t) dr];
                mx = std::max(mx, std::fabs(ref));
                er = std::max(er, std::fabs(ref - (double) h_tile_pinned_[(size_t) dr * (size_t) K + (size_t) r]));
            }
            g_syrk_t.verr = std::max(g_syrk_t.verr, mx > 0 ? er / mx : 0.0);
            g_syrk_t.nver++;
        }
        for (int64_t dr = 0; dr < K; ++dr) {
            double * dst_row = H_triu_acc_f64 + triu_row_off(dr, K);
            const float * src_col = h_tile_pinned_ + (size_t) dr * (size_t) K + (size_t) dr;
            if (diag_acc_f64) diag_acc_f64[dr] += (double) src_col[0];
            acc_f32_to_f64(dst_row, src_col, (size_t) (K - dr));
        }
        return true;
    }

    for (int64_t r0 = 0; r0 < K; r0 += T) {
        const int64_t mr = std::min<int64_t>(T, K - r0);
        const bool is_last_diag_only = (r0 + mr >= K);

        if (!cb_ok(amp_gram_lower_chunked(handle, mr, N_tok, d_X + r0, eff_lda, ds->d_tile), "amp_gram_lower diag")) {
            return false;
        }
        if (g_syrk_t.on) (void) cudaStreamSynchronize(stream_cal);
        pc.lap(1);

        // The very last iteration of the r0 loop has no off-diagonal tiles: record ev_x_consumed BEFORE
        // launching the accumulation kernel so the final FP64 accumulation overlaps with ggml's next layer!
        if (using_dev_caller_buf && is_last_diag_only) {
            if (!cu_ok(cudaEventRecord(reinterpret_cast<cudaEvent_t>(ds->ev_x_consumed), stream_cal), "record ev_x_consumed diag")) return false;
        }

        if (on_gpu) {
            launch_acc_tile_to_triu_f64(ds->d_tile, r0, mr, K, d_H_triu, d_diag, ds->d_bad_flag, stream_cal);
            if (!cu_ok(cudaGetLastError(), "k_amp_acc_tile_to_triu_f64 launch")) return false;
        } else {
            if (!ring_enqueue_triu_banded(*ds, ds->d_tile, r0, mr, K, H_triu_acc_f64, diag_acc_f64, /*allow_parallel_host=*/true, nullptr)) {
                return false;
            }
        }
        pc.lap(2);

        for (int64_t c0 = r0 + mr; c0 < K; c0 += T) {
            const int64_t mc = std::min<int64_t>(T, K - c0);
            if (!cb_ok(cublasSgemm(
                    handle, CUBLAS_OP_N, CUBLAS_OP_T,
                    (int) mc, (int) mr, (int) N_tok,
                    &alpha,
                    d_X + c0, (int) eff_lda,
                    d_X + r0, (int) eff_lda,
                    &beta,
                    ds->d_tile, (int) mc), "cublasSgemm offdiag")) {
                return false;
            }
            if (g_syrk_t.on) (void) cudaStreamSynchronize(stream_cal);
            pc.lap(1);

            if (on_gpu) {
                launch_acc_rect_to_triu_f64(ds->d_tile, r0, mr, c0, mc, K, d_H_triu, ds->d_bad_flag, stream_cal);
                if (!cu_ok(cudaGetLastError(), "k_amp_acc_rect_to_triu_f64 launch")) return false;
            } else {
                if (!ring_enqueue_rect_banded(*ds, ds->d_tile, r0, mr, c0, mc, K, H_triu_acc_f64, /*allow_parallel_host=*/true, nullptr)) {
                    return false;
                }
            }
            pc.lap(2);
        }
    }

    // Ensure caller's device activation buffer (ggml compute arena) is no longer being read before returning!
    if (using_dev_caller_buf) {
        if (!cu_ok(cudaEventSynchronize(reinterpret_cast<cudaEvent_t>(ds->ev_x_consumed)), "sync ev_x_consumed")) return false;
    } else if (!is_device_ptr) {
        // Host caller buffer copied into d_x_scratch: ensure copy completed before caller can overwrite X_ptr.
        if (!cu_ok(cudaStreamSynchronize(stream_cal), "sync host X upload")) return false;
    }
    return true;
}

bool AmpCalCudaCtx::accumulate_diag_only(
        const float * X_ptr,
        bool is_device_ptr,
        int64_t K,
        int64_t N_tok,
        int64_t lda,
        const float * sqrt_w_host,
        double * diag_acc_f64,
        uint64_t * counts_acc,
        double * w_sum_acc,
        double * w2_sum_acc) {
    if (!ready_ || !X_ptr || !diag_acc_f64 || !counts_acc || K <= 0 || N_tok <= 0 || lda < K) return false;

    const int dev_id = resolve_ptr_device(X_ptr, is_device_ptr);
    if (dev_id < 0) return false;
    DevState * ds = get_or_create_dev(dev_id);
    if (!ds) return false;

    CudaDeviceGuard guard(dev_id);
    if (!guard.active) return false;
    if (!ensure_streams(*ds) || !ensure_flags(*ds)) return false;

    cudaStream_t stream_cal = reinterpret_cast<cudaStream_t>(ds->stream_cal);

    const float * d_X = X_ptr;
    int64_t eff_lda = lda;
    if (!is_device_ptr) {
        const size_t n_f = (size_t) N_tok * (size_t) K;
        if (!ensure_x_scratch(*ds, n_f)) return false;
        if (lda == K) {
            if (!cu_ok(cudaMemcpyAsync(ds->d_x_scratch, X_ptr, n_f * sizeof(float), cudaMemcpyHostToDevice, stream_cal), "H2D diag X")) return false;
        } else {
            if (!cu_ok(cudaMemcpy2DAsync(
                    ds->d_x_scratch, (size_t) K * sizeof(float),
                    X_ptr, (size_t) lda * sizeof(float),
                    (size_t) K * sizeof(float), (size_t) N_tok,
                    cudaMemcpyHostToDevice, stream_cal), "H2D2D diag X")) return false;
        }
        d_X = ds->d_x_scratch;
        eff_lda = K;
    }

    const float * d_sw = nullptr;
    if (sqrt_w_host) {
        if (!ensure_sqrt_w(*ds, sqrt_w_host, N_tok, &d_sw)) return false;
    }

    bool fail = false;
    double * d_diag = reinterpret_cast<double *>(ensure_gpu_acc_slot(*ds, diag_acc_f64, (size_t) K * sizeof(double), &fail));
    if (fail) return false;
    if (!d_diag) {
        // Fallback when VRAM cap forbids GPU accumulator: caller handles host fallback if false?
        // Actually tiny diag (<= 64 KB) practically always fits; return false only on spill so caller can run CPU path.
        return false;
    }
    unsigned long long * d_cnt = reinterpret_cast<unsigned long long *>(ensure_gpu_acc_slot(*ds, counts_acc, sizeof(uint64_t), &fail));
    if (fail) return false;
    if (!d_cnt) {
        (void) flush_single_slot(diag_acc_f64, /*release=*/true);
        return false;
    }
    double * d_ws  = w_sum_acc  ? reinterpret_cast<double *>(ensure_gpu_acc_slot(*ds, w_sum_acc,  sizeof(double), &fail)) : nullptr;
    if (fail) return false;
    double * d_w2s = w2_sum_acc ? reinterpret_cast<double *>(ensure_gpu_acc_slot(*ds, w2_sum_acc, sizeof(double), &fail)) : nullptr;
    if (fail) return false;
    if ((w_sum_acc && !d_ws) || (w2_sum_acc && !d_w2s)) {
        if (w_sum_acc && d_ws)   (void) flush_single_slot(w_sum_acc,  /*release=*/true);
        if (w2_sum_acc && d_w2s) (void) flush_single_slot(w2_sum_acc, /*release=*/true);
        (void) flush_single_slot(counts_acc, /*release=*/true);
        (void) flush_single_slot(diag_acc_f64, /*release=*/true);
        return false;
    }

    k_amp_diag_only_acc<<<(unsigned) N_tok, 256, 0, stream_cal>>>(
        d_X, K, N_tok, eff_lda, d_sw, d_diag, d_cnt, d_ws, d_w2s, ds->d_diag_bad_rows);
    if (!cu_ok(cudaGetLastError(), "k_amp_diag_only_acc launch")) return false;

    // Wait for kernel to finish reading ggml's src1 (typically ~5-20 us on RTX 3090).
    cudaEvent_t ev_x = reinterpret_cast<cudaEvent_t>(ds->ev_x_consumed);
    if (!cu_ok(cudaEventRecord(ev_x, stream_cal), "record ev_x diag_only") ||
        !cu_ok(cudaEventSynchronize(ev_x), "sync ev_x diag_only")) {
        return false;
    }
    return true;
}

bool AmpCalCudaCtx::accumulate_moe_diag(
        const float * src1_ptr,
        bool src1_is_dev,
        const int32_t * ids_ptr,
        bool ids_is_dev,
        int64_t K,
        int64_t src1_ne1,
        int64_t src1_nb1_f,
        int64_t src1_nb2_f,
        int64_t n_top_k,
        int64_t n_tok,
        int64_t ids_nb1_i,
        int64_t n_experts,
        double * diag_acc_f64,
        uint64_t * counts_acc,
        const float * sqrt_w_host,
        double * w_sum_acc,
        double * w2_sum_acc,
        bool * w_sums_done_out) {
    if (w_sums_done_out) *w_sums_done_out = false;
    if (!ready_ || !src1_ptr || !ids_ptr || !diag_acc_f64 || !counts_acc) return false;
    if (K <= 0 || src1_ne1 <= 0 || n_top_k <= 0 || n_tok <= 0 || n_experts <= 0) return false;

    const int src1_dev = resolve_ptr_device(src1_ptr, src1_is_dev);
    const int ids_dev  = resolve_ptr_device(ids_ptr, ids_is_dev);
    if ((src1_is_dev && src1_dev < 0) || (ids_is_dev && ids_dev < 0)) return false;
    const int dev_id   = src1_is_dev ? src1_dev : (ids_is_dev ? ids_dev : default_dev_);

    DevState * ds = get_or_create_dev(dev_id);
    if (!ds) return false;
    CudaDeviceGuard guard(dev_id);
    if (!guard.active) return false;
    if (!ensure_streams(*ds) || !ensure_flags(*ds)) return false;

    cudaStream_t stream_cal = reinterpret_cast<cudaStream_t>(ds->stream_cal);
    PhaseClock dck;

    const float * d_src1 = src1_ptr;
    int64_t eff_nb1_f = src1_nb1_f;
    int64_t eff_nb2_f = src1_nb2_f;
    if (!src1_is_dev) {
        const size_t total_f = (size_t) n_tok * (size_t) src1_ne1 * (size_t) K;
        if (!ensure_x_scratch(*ds, total_f)) return false;
        h_src1_tmp_.resize(total_f);
        for (int64_t t = 0; t < n_tok; ++t) {
            for (int64_t i11 = 0; i11 < src1_ne1; ++i11) {
                std::memcpy(
                    h_src1_tmp_.data() + ((size_t) t * (size_t) src1_ne1 + (size_t) i11) * (size_t) K,
                    src1_ptr + i11 * src1_nb1_f + t * src1_nb2_f,
                    (size_t) K * sizeof(float));
            }
        }
        if (!cu_ok(cudaMemcpyAsync(ds->d_x_scratch, h_src1_tmp_.data(), total_f * sizeof(float), cudaMemcpyHostToDevice, stream_cal), "H2D moe src1")) return false;
        d_src1 = ds->d_x_scratch;
        eff_nb1_f = K;
        eff_nb2_f = src1_ne1 * K;
    }

    const int32_t * d_ids = ids_ptr;
    int64_t eff_ids_nb1 = ids_nb1_i;
    if (!ids_is_dev || ids_dev != dev_id) {
        const size_t n_i = (size_t) n_tok * (size_t) n_top_k;
        h_ids_tmp_.resize(n_i);
        if (!ids_is_dev) {
            for (int64_t t = 0; t < n_tok; ++t) {
                std::memcpy(h_ids_tmp_.data() + (size_t) t * (size_t) n_top_k, ids_ptr + t * ids_nb1_i, (size_t) n_top_k * sizeof(int32_t));
            }
        } else {
            CudaDeviceGuard g_ids(ids_dev);
            if (ids_nb1_i == n_top_k) {
                if (!cu_ok(cudaMemcpy(h_ids_tmp_.data(), ids_ptr, n_i * sizeof(int32_t), cudaMemcpyDeviceToHost), "D2H cross-dev ids")) return false;
            } else {
                if (!cu_ok(cudaMemcpy2D(h_ids_tmp_.data(), (size_t) n_top_k * sizeof(int32_t),
                                        ids_ptr, (size_t) ids_nb1_i * sizeof(int32_t),
                                        (size_t) n_top_k * sizeof(int32_t), (size_t) n_tok, cudaMemcpyDeviceToHost), "D2H2D cross-dev ids")) return false;
            }
        }
        if (!ensure_ids_scratch(*ds, n_i)) return false;
        if (!cu_ok(cudaMemcpyAsync(ds->d_ids_scratch, h_ids_tmp_.data(), n_i * sizeof(int32_t), cudaMemcpyHostToDevice, stream_cal), "H2D moe ids")) return false;
        d_ids = ds->d_ids_scratch;
        eff_ids_nb1 = n_top_k;
    }

    const float * d_sw = nullptr;
    if (sqrt_w_host) {
        if (!ensure_sqrt_w(*ds, sqrt_w_host, n_tok, &d_sw)) return false;
    }

    // Try GPU-resident persistent accumulation (zero memset, zero D2H, zero host add!).
    bool fail = false;
    const size_t diag_bytes = (size_t) n_experts * (size_t) K * sizeof(double);
    const size_t cnt_bytes  = (size_t) n_experts * sizeof(uint64_t);
    double * d_diag = use_gpu_acc_ ? reinterpret_cast<double *>(ensure_gpu_acc_slot(*ds, diag_acc_f64, diag_bytes, &fail)) : nullptr;
    if (fail) return false;
    unsigned long long * d_cnt = d_diag ? reinterpret_cast<unsigned long long *>(ensure_gpu_acc_slot(*ds, counts_acc, cnt_bytes, &fail)) : nullptr;
    if (fail) return false;
    if (d_diag && !d_cnt) {
        if (!flush_single_slot(diag_acc_f64, /*release=*/true)) return false;
        d_diag = nullptr;
    }
    double * d_ws  = (d_diag && w_sum_acc)  ? reinterpret_cast<double *>(ensure_gpu_acc_slot(*ds, w_sum_acc,  (size_t) n_experts * sizeof(double), &fail)) : nullptr;
    if (fail) return false;
    double * d_w2s = (d_diag && w2_sum_acc) ? reinterpret_cast<double *>(ensure_gpu_acc_slot(*ds, w2_sum_acc, (size_t) n_experts * sizeof(double), &fail)) : nullptr;
    if (fail) return false;
    if (d_diag && ((w_sum_acc && !d_ws) || (w2_sum_acc && !d_w2s))) {
        if (d_ws)  (void) flush_single_slot(w_sum_acc,  /*release=*/true);
        if (d_w2s) (void) flush_single_slot(w2_sum_acc, /*release=*/true);
        (void) flush_single_slot(counts_acc, /*release=*/true);
        (void) flush_single_slot(diag_acc_f64, /*release=*/true);
        d_diag = nullptr;
        d_cnt  = nullptr;
        d_ws   = nullptr;
        d_w2s  = nullptr;
    }

    const double t_h2d = dck.lap_delta();
    const int64_t n_items = n_tok * n_top_k;

    if (d_diag && d_cnt) {
        k_amp_moe_diag_acc<<<(unsigned) n_items, 256, 0, stream_cal>>>(
            d_src1, d_ids, K, src1_ne1, eff_nb1_f, eff_nb2_f,
            n_top_k, n_tok, eff_ids_nb1, n_experts,
            d_sw, d_diag, d_cnt, d_ws, d_w2s, nullptr, ds->d_diag_bad_rows);
        if (!cu_ok(cudaGetLastError(), "k_amp_moe_diag_acc persistent launch")) return false;
        cudaEvent_t ev_x = reinterpret_cast<cudaEvent_t>(ds->ev_x_consumed);
        if (!cu_ok(cudaEventRecord(ev_x, stream_cal), "record ev_x moe_diag") ||
            !cu_ok(cudaEventSynchronize(ev_x), "sync ev_x moe_diag")) {
            return false;
        }
        if (w_sums_done_out && d_ws && d_w2s) *w_sums_done_out = true;
        if (g_syrk_t.on) {
            const double t_kern = dck.lap_delta();
            std::lock_guard<std::mutex> lk(g_syrk_t.mu);
            ++g_syrk_t.moe_diag_calls;
            g_syrk_t.moe_diag_h2d  += t_h2d;
            g_syrk_t.moe_diag_kern += t_kern;
        }
        return true;
    }

    // Spill fallback: reuse persistent scratch buffers (zero per-call std::vector allocs!).
    if (!ensure_moe_diag_scratch(*ds, (size_t) n_experts, (size_t) K)) return false;
    if (!cu_ok(cudaMemsetAsync(ds->d_moe_diag, 0, diag_bytes, stream_cal), "memset d_moe_diag") ||
        !cu_ok(cudaMemsetAsync(ds->d_moe_cnt, 0, (size_t) n_experts * sizeof(uint32_t), stream_cal), "memset d_moe_cnt")) {
        return false;
    }
    k_amp_moe_diag_acc<<<(unsigned) n_items, 256, 0, stream_cal>>>(
        d_src1, d_ids, K, src1_ne1, eff_nb1_f, eff_nb2_f,
        n_top_k, n_tok, eff_ids_nb1, n_experts,
        d_sw, ds->d_moe_diag, nullptr, nullptr, nullptr, ds->d_moe_cnt, ds->d_diag_bad_rows);
    if (!cu_ok(cudaGetLastError(), "k_amp_moe_diag_acc spill launch")) return false;
    const double t_kern = dck.lap_delta();

    h_diag_tmp_.resize((size_t) n_experts * (size_t) K);
    h_cnt_tmp_.resize((size_t) n_experts);
    if (!cu_ok(cudaMemcpyAsync(h_diag_tmp_.data(), ds->d_moe_diag, diag_bytes, cudaMemcpyDeviceToHost, stream_cal), "D2H moe diag") ||
        !cu_ok(cudaMemcpyAsync(h_cnt_tmp_.data(), ds->d_moe_cnt, (size_t) n_experts * sizeof(uint32_t), cudaMemcpyDeviceToHost, stream_cal), "D2H moe cnt") ||
        !cu_ok(cudaStreamSynchronize(stream_cal), "sync moe diag spill")) {
        return false;
    }
    const double t_d2h = dck.lap_delta();

    for (int64_t e = 0; e < n_experts; ++e) {
        counts_acc[e] += (uint64_t) h_cnt_tmp_[(size_t) e];
        if (h_cnt_tmp_[(size_t) e] == 0) continue;
        double * dst = diag_acc_f64 + (size_t) e * (size_t) K;
        const double * src = h_diag_tmp_.data() + (size_t) e * (size_t) K;
        for (int64_t k = 0; k < K; ++k) dst[(size_t) k] += src[(size_t) k];
    }
    if (g_syrk_t.on) {
        const double t_add = dck.lap_delta();
        std::lock_guard<std::mutex> lk(g_syrk_t.mu);
        ++g_syrk_t.moe_diag_calls;
        g_syrk_t.moe_diag_h2d  += t_h2d;
        g_syrk_t.moe_diag_kern += t_kern;
        g_syrk_t.moe_diag_d2h  += t_d2h;
        g_syrk_t.moe_diag_add  += t_add;
    }
    return true;
}

bool AmpCalCudaCtx::accumulate_moe_small_k_full(
        const float * src1_ptr,
        bool src1_is_dev,
        const int32_t * ids_ptr,
        bool ids_is_dev,
        int64_t K,
        int64_t src1_ne1,
        int64_t src1_nb1_f,
        int64_t src1_nb2_f,
        int64_t n_top_k,
        int64_t n_tok,
        int64_t ids_nb1_i,
        int64_t n_experts,
        double * pooled_triu_acc_f64,
        double * expert_triu_acc_f64,
        uint64_t * counts_acc,
        const float * sqrt_w_host,
        double * w_sum_acc,
        double * w2_sum_acc,
        bool * w_sums_done_out) {
    if (w_sums_done_out) *w_sums_done_out = false;
    if (!ready_ || !src1_ptr || !ids_ptr || !pooled_triu_acc_f64 || !expert_triu_acc_f64 || !counts_acc) return false;
    if (K <= 0 || K > AMP_CAL_MAX_CUDA_TILE || src1_ne1 <= 0 || n_tok <= 0 || n_top_k <= 0 || n_experts <= 0) return false;

    PhaseClock mck;
    const int src1_dev = resolve_ptr_device(src1_ptr, src1_is_dev);
    const int ids_dev  = resolve_ptr_device(ids_ptr, ids_is_dev);
    if ((src1_is_dev && src1_dev < 0) || (ids_is_dev && ids_dev < 0)) return false;
    const int dev_id   = src1_is_dev ? src1_dev : default_dev_;

    h_ids_tmp_.resize((size_t) n_tok * (size_t) n_top_k);
    if (ids_is_dev) {
        CudaDeviceGuard g_ids(ids_dev);
        if (ids_nb1_i == n_top_k) {
            if (!cu_ok(cudaMemcpy(h_ids_tmp_.data(), ids_ptr, h_ids_tmp_.size() * sizeof(int32_t), cudaMemcpyDeviceToHost), "D2H ids")) return false;
        } else {
            if (!cu_ok(cudaMemcpy2D(
                    h_ids_tmp_.data(), (size_t) n_top_k * sizeof(int32_t),
                    ids_ptr, (size_t) ids_nb1_i * sizeof(int32_t),
                    (size_t) n_top_k * sizeof(int32_t), (size_t) n_tok,
                    cudaMemcpyDeviceToHost), "D2H2D ids")) {
                return false;
            }
        }
    } else {
        for (int64_t t = 0; t < n_tok; ++t) {
            std::memcpy(h_ids_tmp_.data() + (size_t) t * (size_t) n_top_k, ids_ptr + t * ids_nb1_i, (size_t) n_top_k * sizeof(int32_t));
        }
    }

    h_btok_tmp_.resize((size_t) n_experts);
    h_bi11_tmp_.resize((size_t) n_experts);
    for (int64_t e = 0; e < n_experts; ++e) {
        h_btok_tmp_[(size_t) e].clear();
        h_bi11_tmp_[(size_t) e].clear();
    }
    int64_t total_pairs = 0;
    for (int64_t t = 0; t < n_tok; ++t) {
        for (int64_t rk = 0; rk < n_top_k; ++rk) {
            const int32_t ex = h_ids_tmp_[(size_t) t * (size_t) n_top_k + (size_t) rk];
            if (ex < 0 || ex >= n_experts) continue;
            h_btok_tmp_[(size_t) ex].push_back((int32_t) t);
            h_bi11_tmp_[(size_t) ex].push_back((int32_t) (rk % src1_ne1));
            ++total_pairs;
        }
    }
    if (total_pairs == 0) return true;

    h_ptok_tmp_.clear();
    h_pi11_tmp_.clear();
    h_ptok_tmp_.reserve((size_t) total_pairs);
    h_pi11_tmp_.reserve((size_t) total_pairs);
    h_exp_off_tmp_.assign((size_t) n_experts + 1u, 0);
    for (int64_t e = 0; e < n_experts; ++e) {
        h_exp_off_tmp_[(size_t) e] = (int64_t) h_ptok_tmp_.size();
        h_ptok_tmp_.insert(h_ptok_tmp_.end(), h_btok_tmp_[(size_t) e].begin(), h_btok_tmp_[(size_t) e].end());
        h_pi11_tmp_.insert(h_pi11_tmp_.end(), h_bi11_tmp_[(size_t) e].begin(), h_bi11_tmp_[(size_t) e].end());
    }
    h_exp_off_tmp_[(size_t) n_experts] = (int64_t) h_ptok_tmp_.size();
    const double t_bucket = mck.lap_delta();

    DevState * ds = get_or_create_dev(dev_id);
    if (!ds) return false;
    CudaDeviceGuard guard(dev_id);
    if (!guard.active) return false;
    if (!ensure_streams(*ds) || !ensure_flags(*ds)) return false;
    if (!set_cublas_math_for_k(*ds, K)) return false;

    const size_t n_tri = (size_t) K * (size_t) (K + 1) / 2u;
    if (!ensure_x_scratch(*ds, (size_t) total_pairs * (size_t) K) ||
        !ensure_d_tile_scratch(*ds, (size_t) K * (size_t) K)) {
        return false;
    }

    auto handle = reinterpret_cast<cublasHandle_t>(ds->cublas_handle);
    cudaStream_t stream_cal = reinterpret_cast<cudaStream_t>(ds->stream_cal);
    if (!cb_ok(cublasSetStream(handle, stream_cal), "cublasSetStream moe")) return false;

    const float * d_sw = nullptr;
    if (sqrt_w_host) {
        if (!ensure_sqrt_w(*ds, sqrt_w_host, n_tok, &d_sw)) return false;
    }

    if (src1_is_dev) {
        if (!ensure_ids_scratch(*ds, (size_t) total_pairs * 2u)) return false;
        int32_t * d_ptok = ds->d_ids_scratch;
        int32_t * d_pi11 = ds->d_ids_scratch + total_pairs;
        if (!cu_ok(cudaMemcpyAsync(d_ptok, h_ptok_tmp_.data(), (size_t) total_pairs * sizeof(int32_t), cudaMemcpyHostToDevice, stream_cal), "H2D ptok") ||
            !cu_ok(cudaMemcpyAsync(d_pi11, h_pi11_tmp_.data(), (size_t) total_pairs * sizeof(int32_t), cudaMemcpyHostToDevice, stream_cal), "H2D pi11")) {
            return false;
        }
        k_amp_gather_rows<<<(unsigned) total_pairs, 256, 0, stream_cal>>>(
            src1_ptr, d_ptok, d_pi11, K, src1_nb1_f, src1_nb2_f, total_pairs, d_sw, ds->d_x_scratch);
        if (!cu_ok(cudaGetLastError(), "k_amp_gather_rows launch")) return false;
        cudaEvent_t ev_x = reinterpret_cast<cudaEvent_t>(ds->ev_x_consumed);
        if (!cu_ok(cudaEventRecord(ev_x, stream_cal), "record ev_x moe gather") ||
            !cu_ok(cudaEventSynchronize(ev_x), "sync ev_x moe gather")) {
            return false;
        }
    } else {
        h_gather_tmp_.resize((size_t) total_pairs * (size_t) K);
        for (int64_t i = 0; i < total_pairs; ++i) {
            const int64_t tok = h_ptok_tmp_[(size_t) i];
            const int64_t i11 = h_pi11_tmp_[(size_t) i];
            const float s = sqrt_w_host ? sqrt_w_host[tok] : 1.0f;
            const float * sr = src1_ptr + i11 * src1_nb1_f + tok * src1_nb2_f;
            float * dr = h_gather_tmp_.data() + (size_t) i * (size_t) K;
            if (sqrt_w_host) {
                for (int64_t k = 0; k < K; ++k) dr[k] = sr[k] * s;
            } else {
                std::memcpy(dr, sr, (size_t) K * sizeof(float));
            }
        }
        if (!cu_ok(cudaMemcpy(ds->d_x_scratch, h_gather_tmp_.data(), h_gather_tmp_.size() * sizeof(float), cudaMemcpyHostToDevice), "H2D gathered moe")) {
            return false;
        }
    }
    const double t_gather = mck.lap_delta();

    bool fail = false;
    double * d_pooled = use_gpu_acc_ ? reinterpret_cast<double *>(ensure_gpu_acc_slot(*ds, pooled_triu_acc_f64, n_tri * sizeof(double), &fail)) : nullptr;
    if (fail) return false;
    double * d_expert = use_gpu_acc_ ? reinterpret_cast<double *>(ensure_gpu_acc_slot(*ds, expert_triu_acc_f64, (size_t) n_experts * n_tri * sizeof(double), &fail)) : nullptr;
    if (fail) return false;

    uint64_t active_experts = 0;
    uint64_t triu_bytes_d2h = 0;

    // Pooled Gram X_all^T X_all.
    if (!cb_ok(amp_gram_lower_chunked(handle, K, total_pairs, ds->d_x_scratch, K, ds->d_tile), "amp_gram_lower moe pooled")) return false;
    if (d_pooled) {
        launch_acc_tile_to_triu_f64(ds->d_tile, 0, K, K, d_pooled, nullptr, ds->d_bad_flag, stream_cal);
        if (!cu_ok(cudaGetLastError(), "k_amp_acc_tile_to_triu_f64 moe pooled")) return false;
    } else if (n_tri <= AMP_CAL_TRIU_SLOT_FLOATS) {
        if (!ring_enqueue_full_triu_fast(*ds, ds->d_tile, K, pooled_triu_acc_f64, &triu_bytes_d2h)) return false;
    } else {
        if (!ring_enqueue_triu_banded(*ds, ds->d_tile, 0, K, K, pooled_triu_acc_f64, nullptr, false, &triu_bytes_d2h)) return false;
    }

    for (int64_t e = 0; e < n_experts; ++e) {
        const int64_t n_e = h_exp_off_tmp_[(size_t) e + 1u] - h_exp_off_tmp_[(size_t) e];
        if (n_e <= 0) continue;
        ++active_experts;
        const float * d_Xe = ds->d_x_scratch + (size_t) h_exp_off_tmp_[(size_t) e] * (size_t) K;
        if (!cb_ok(amp_gram_lower_chunked(handle, K, n_e, d_Xe, K, ds->d_tile), "amp_gram_lower moe expert")) return false;
        if (d_expert) {
            launch_acc_tile_to_triu_f64(ds->d_tile, 0, K, K, d_expert + (size_t) e * n_tri, nullptr, ds->d_bad_flag, stream_cal);
            if (!cu_ok(cudaGetLastError(), "k_amp_acc_tile_to_triu_f64 moe expert")) return false;
        } else if (n_tri <= AMP_CAL_TRIU_SLOT_FLOATS) {
            if (!ring_enqueue_full_triu_fast(*ds, ds->d_tile, K, expert_triu_acc_f64 + (size_t) e * n_tri, &triu_bytes_d2h)) return false;
        } else {
            if (!ring_enqueue_triu_banded(*ds, ds->d_tile, 0, K, K, expert_triu_acc_f64 + (size_t) e * n_tri, nullptr, false, &triu_bytes_d2h)) return false;
        }
    }
    const double t_exploop = mck.lap_delta();

    // Commit routed counts (and optional weight sums) only after all launches succeed.
    if (is_gpu_resident(counts_acc)) {
        if (!flush_single_slot(counts_acc, /*release=*/true)) return false;
    }
    for (int64_t e = 0; e < n_experts; ++e) {
        const int64_t n_e = h_exp_off_tmp_[(size_t) e + 1u] - h_exp_off_tmp_[(size_t) e];
        if (n_e > 0) counts_acc[e] += (uint64_t) n_e;
    }
    if (w_sum_acc && w2_sum_acc) {
        if (is_gpu_resident(w_sum_acc))  (void) flush_single_slot(w_sum_acc,  /*release=*/true);
        if (is_gpu_resident(w2_sum_acc)) (void) flush_single_slot(w2_sum_acc, /*release=*/true);
        for (int64_t e = 0; e < n_experts; ++e) {
            for (int32_t tok : h_btok_tmp_[(size_t) e]) {
                const double wt = sqrt_w_host ? ((double) sqrt_w_host[tok] * (double) sqrt_w_host[tok]) : 1.0;
                w_sum_acc[e]  += wt;
                w2_sum_acc[e] += wt * wt;
            }
        }
        if (w_sums_done_out) *w_sums_done_out = true;
    }

    if (g_syrk_t.on) {
        std::lock_guard<std::mutex> lk(g_syrk_t.mu);
        ++g_syrk_t.moe_full_calls;
        g_syrk_t.moe_full_experts   += active_experts;
        g_syrk_t.moe_full_pairs     += (uint64_t) total_pairs;
        g_syrk_t.moe_full_d2h_bytes += triu_bytes_d2h;
        g_syrk_t.moe_full_bucket    += t_bucket;
        g_syrk_t.moe_full_gather    += t_gather;
        g_syrk_t.moe_full_exploop   += t_exploop;
    }
    return true;
}

bool AmpCalCudaCtx::stash_gate_ids(
        int layer_idx,
        const int32_t * ids_dev,
        int64_t n_used,
        int64_t n_tok,
        size_t nb0_b,
        size_t nb1_b,
        int64_t n_expert) {
    if (!ready_ || !use_gpu_acc_ || !ids_dev || n_used <= 0 || n_tok <= 0 || n_expert <= 0 || nb0_b != sizeof(int32_t)) return false;
    const int dev_id = resolve_ptr_device(ids_dev, true);
    if (dev_id < 0) return false;
    DevState * ds = get_or_create_dev(dev_id);
    if (!ds) return false;
    CudaDeviceGuard guard(dev_id);
    if (!guard.active) return false;
    if (!ensure_streams(*ds)) return false;

    GateStashDev & st = ds->gate_stash[layer_idx];
    const size_t need = (size_t) n_used * (size_t) n_tok;
    if (need > st.cap_ints) {
        if (st.d_ids) { cudaFree(st.d_ids); st.d_ids = nullptr; st.cap_ints = 0; }
        if (!cu_ok(cudaMalloc(&st.d_ids, need * sizeof(int32_t)), "malloc gate d_ids")) return false;
        st.cap_ints = need;
    }
    cudaStream_t stream_cal = reinterpret_cast<cudaStream_t>(ds->stream_cal);
    if (nb1_b == (size_t) n_used * sizeof(int32_t)) {
        if (!cu_ok(cudaMemcpyAsync(st.d_ids, ids_dev, need * sizeof(int32_t), cudaMemcpyDeviceToDevice, stream_cal), "D2D gate ids")) return false;
    } else {
        if (!cu_ok(cudaMemcpy2DAsync(
                st.d_ids, (size_t) n_used * sizeof(int32_t),
                ids_dev, nb1_b,
                (size_t) n_used * sizeof(int32_t), (size_t) n_tok,
                cudaMemcpyDeviceToDevice, stream_cal), "D2D2D gate ids")) {
            return false;
        }
    }
    // Sync tiny ~128 KB D2D copy (~2 us) so ggml can safely reuse ids_dev upon return.
    cudaEvent_t ev = reinterpret_cast<cudaEvent_t>(ds->ev_gate);
    if (!cu_ok(cudaEventRecord(ev, stream_cal), "record ev_gate stash") ||
        !cu_ok(cudaEventSynchronize(ev), "sync ev_gate stash")) {
        return false;
    }
    st.dev_id   = dev_id;
    st.n_used   = n_used;
    st.n_tok    = n_tok;
    st.n_expert = n_expert;
    st.valid    = true;
    return true;
}

bool AmpCalCudaCtx::accumulate_gate_mass(
        int layer_idx,
        const float * wt_dev,
        int64_t n_used,
        int64_t n_tok,
        size_t nb1_b,
        size_t nb2_b,
        uint64_t * hits_host,
        double * sum_host,
        double * sq_host,
        uint64_t * events_host,
        uint64_t * nonfinite_host,
        bool * matched_out) {
    if (matched_out) *matched_out = false;
    if (!ready_ || !use_gpu_acc_ || !wt_dev || n_used <= 0 || n_tok <= 0) return false;
    if ((nb1_b % sizeof(float)) != 0 || (nb2_b % sizeof(float)) != 0) return false;
    const int dev_id = resolve_ptr_device(wt_dev, true);
    if (dev_id < 0) return false;
    auto dit = devs_.find(dev_id);
    if (dit == devs_.end()) return false;
    DevState & ds = dit->second;
    auto sit = ds.gate_stash.find(layer_idx);
    if (sit == ds.gate_stash.end() || !sit->second.valid) return false;
    GateStashDev & st = sit->second;
    if (st.n_used != n_used || st.n_tok != n_tok || st.n_expert <= 0) {
        st.valid = false;
        return false;
    }

    CudaDeviceGuard guard(dev_id);
    if (!guard.active) return false;
    if (!ensure_streams(ds)) return false;

    GateAccGpu & ga = ds.gate_acc[layer_idx];
    const size_t ne = (size_t) st.n_expert;
    if (ga.n_expert == 0) {
        // Allocate and seed from host (handles zero-init AND checkpoint-resume cleanly).
        if (!cu_ok(cudaMalloc(&ga.d_hits, ne * sizeof(unsigned long long)), "malloc gate d_hits") ||
            !cu_ok(cudaMalloc(&ga.d_sum,  ne * sizeof(double)), "malloc gate d_sum") ||
            !cu_ok(cudaMalloc(&ga.d_sq,   ne * sizeof(double)), "malloc gate d_sq") ||
            !cu_ok(cudaMalloc(&ga.d_events, sizeof(unsigned long long)), "malloc gate d_events") ||
            !cu_ok(cudaMalloc(&ga.d_nonfinite, sizeof(unsigned long long)), "malloc gate d_nonfinite")) {
            if (ga.d_hits)      { cudaFree(ga.d_hits);      ga.d_hits = nullptr; }
            if (ga.d_sum)       { cudaFree(ga.d_sum);       ga.d_sum = nullptr; }
            if (ga.d_sq)        { cudaFree(ga.d_sq);        ga.d_sq = nullptr; }
            if (ga.d_events)    { cudaFree(ga.d_events);    ga.d_events = nullptr; }
            if (ga.d_nonfinite) { cudaFree(ga.d_nonfinite); ga.d_nonfinite = nullptr; }
            return false;
        }
        const unsigned long long ev0 = events_host ? (unsigned long long) (*events_host) : 0ull;
        const bool seed_ok =
            cu_ok(cudaMemcpy(ga.d_hits, hits_host, ne * sizeof(unsigned long long), cudaMemcpyHostToDevice), "H2D seed gate hits") &&
            cu_ok(cudaMemcpy(ga.d_sum,  sum_host,  ne * sizeof(double), cudaMemcpyHostToDevice), "H2D seed gate sum") &&
            cu_ok(cudaMemcpy(ga.d_sq,   sq_host,   ne * sizeof(double), cudaMemcpyHostToDevice), "H2D seed gate sq") &&
            cu_ok(cudaMemcpy(ga.d_events, &ev0, sizeof(unsigned long long), cudaMemcpyHostToDevice), "H2D seed gate events") &&
            cu_ok(cudaMemset(ga.d_nonfinite, 0, sizeof(unsigned long long)), "memset seed gate nonfinite");
        if (!seed_ok) {
            cudaFree(ga.d_hits);      ga.d_hits = nullptr;
            cudaFree(ga.d_sum);       ga.d_sum = nullptr;
            cudaFree(ga.d_sq);        ga.d_sq = nullptr;
            cudaFree(ga.d_events);    ga.d_events = nullptr;
            cudaFree(ga.d_nonfinite); ga.d_nonfinite = nullptr;
            ds.gate_acc.erase(layer_idx);
            return false;
        }
        ga.dev_id      = dev_id;
        ga.n_expert    = st.n_expert;
        ga.h_hits      = hits_host;
        ga.h_sum       = sum_host;
        ga.h_sq        = sq_host;
        ga.h_events    = events_host;
        ga.h_nonfinite = nonfinite_host;
    } else if (ga.n_expert != st.n_expert) {
        st.valid = false;
        return false;
    }

    cudaStream_t stream_cal = reinterpret_cast<cudaStream_t>(ds.stream_cal);
    const int64_t total = n_tok * n_used;
    constexpr int BLOCK = 256;
    const unsigned grid = (unsigned) ((total + BLOCK - 1) / BLOCK);
    k_amp_moe_gate_mass_acc<<<grid, BLOCK, 0, stream_cal>>>(
        st.d_ids, wt_dev, n_used, n_tok,
        (int64_t) (nb1_b / sizeof(float)),
        (int64_t) (nb2_b / sizeof(float)),
        st.n_expert,
        ga.d_hits, ga.d_sum, ga.d_sq, ga.d_events, ga.d_nonfinite);
    if (!cu_ok(cudaGetLastError(), "k_amp_moe_gate_mass_acc launch")) return false;
    ga.dirty = true;
    st.valid = false;

    cudaEvent_t ev = reinterpret_cast<cudaEvent_t>(ds.ev_gate);
    if (!cu_ok(cudaEventRecord(ev, stream_cal), "record ev_gate mass") ||
        !cu_ok(cudaEventSynchronize(ev), "sync ev_gate mass")) {
        return false;
    }
    if (matched_out) *matched_out = true;
    return true;
}

void AmpCalCudaCtx::clear_gate_stash(int layer_idx) {
    for (auto & kv : devs_) {
        auto it = kv.second.gate_stash.find(layer_idx);
        if (it != kv.second.gate_stash.end()) it->second.valid = false;
    }
}

bool AmpCalCudaCtx::flush_and_release_gate_acc(int layer_idx) {
    bool ok = true;
    for (auto & kv : devs_) {
        DevState & ds = kv.second;
        auto it = ds.gate_acc.find(layer_idx);
        if (it == ds.gate_acc.end()) continue;
        GateAccGpu & ga = it->second;
        CudaDeviceGuard g(ds.dev_id);
        if (!g.active) { ok = false; continue; }
        if (ds.stream_cal && !cu_ok(cudaStreamSynchronize(reinterpret_cast<cudaStream_t>(ds.stream_cal)), "sync gate_acc flush")) ok = false;
        if (ga.dirty && ga.n_expert > 0) {
            const size_t ne = (size_t) ga.n_expert;
            if (ga.h_hits && !cu_ok(cudaMemcpy(ga.h_hits, ga.d_hits, ne * sizeof(unsigned long long), cudaMemcpyDeviceToHost), "D2H single gate hits")) ok = false;
            if (ga.h_sum  && !cu_ok(cudaMemcpy(ga.h_sum,  ga.d_sum,  ne * sizeof(double), cudaMemcpyDeviceToHost), "D2H single gate sum")) ok = false;
            if (ga.h_sq   && !cu_ok(cudaMemcpy(ga.h_sq,   ga.d_sq,   ne * sizeof(double), cudaMemcpyDeviceToHost), "D2H single gate sq")) ok = false;
            unsigned long long ev = 0, nf = 0;
            if (!cu_ok(cudaMemcpy(&ev, ga.d_events, sizeof(unsigned long long), cudaMemcpyDeviceToHost), "D2H single gate events")) ok = false;
            if (!cu_ok(cudaMemcpy(&nf, ga.d_nonfinite, sizeof(unsigned long long), cudaMemcpyDeviceToHost), "D2H single gate nonfinite")) ok = false;
            if (ga.h_events) *ga.h_events = (uint64_t) ev;
            if (nf > 0 && ga.h_nonfinite) *ga.h_nonfinite += (uint64_t) nf;
        }
        if (ga.d_hits)      cudaFree(ga.d_hits);
        if (ga.d_sum)       cudaFree(ga.d_sum);
        if (ga.d_sq)        cudaFree(ga.d_sq);
        if (ga.d_events)    cudaFree(ga.d_events);
        if (ga.d_nonfinite) cudaFree(ga.d_nonfinite);
        ds.gate_acc.erase(it);
    }
    return ok;
}

bool AmpCalCudaCtx::gather_selected_rows_to_host(
        const float * src1_ptr,
        bool src1_is_dev,
        const int32_t * ids_ptr,
        bool ids_is_dev,
        int64_t K,
        int64_t src1_ne1,
        int64_t src1_nb1_f,
        int64_t src1_nb2_f,
        int64_t n_top_k,
        int64_t n_tok,
        int64_t ids_nb1_i,
        int64_t n_experts,
        const int32_t * subset_slot_of,
        std::vector<float> & gathered_out,
        std::vector<int32_t> & out_slots,
        std::vector<int32_t> & out_expert_ids,
        std::vector<uint64_t> * non_selected_counts) {
    gathered_out.clear();
    out_slots.clear();
    out_expert_ids.clear();
    if (!ready_ || !src1_ptr || !ids_ptr || !subset_slot_of) return false;
    if (K <= 0 || src1_ne1 <= 0 || n_tok <= 0 || n_top_k <= 0 || n_experts <= 0) return false;
    if (non_selected_counts && non_selected_counts->size() < (size_t) n_experts) return false;

    PhaseClock gck;
    const int src1_dev = resolve_ptr_device(src1_ptr, src1_is_dev);
    const int ids_dev  = resolve_ptr_device(ids_ptr, ids_is_dev);
    if ((src1_is_dev && src1_dev < 0) || (ids_is_dev && ids_dev < 0)) return false;

    const int32_t * h_ids = ids_ptr;
    int64_t h_ids_nb1 = ids_nb1_i;
    if (ids_is_dev) {
        h_ids_tmp_.resize((size_t) n_tok * (size_t) n_top_k);
        CudaDeviceGuard g_ids(ids_dev);
        if (!g_ids.active) return false;
        if (ids_nb1_i == n_top_k) {
            if (!cu_ok(cudaMemcpy(h_ids_tmp_.data(), ids_ptr, h_ids_tmp_.size() * sizeof(int32_t), cudaMemcpyDeviceToHost), "D2H gather ids")) return false;
        } else {
            if (!cu_ok(cudaMemcpy2D(
                    h_ids_tmp_.data(), (size_t) n_top_k * sizeof(int32_t),
                    ids_ptr, (size_t) ids_nb1_i * sizeof(int32_t),
                    (size_t) n_top_k * sizeof(int32_t), (size_t) n_tok,
                    cudaMemcpyDeviceToHost), "D2H2D gather ids")) {
                return false;
            }
        }
        h_ids = h_ids_tmp_.data();
        h_ids_nb1 = n_top_k;
    }

    h_ptok_tmp_.clear();
    h_pi11_tmp_.clear();
    std::vector<uint64_t> local_non_sel;
    if (non_selected_counts) {
        local_non_sel.assign((size_t) n_experts, 0u);
    }
    for (int64_t t = 0; t < n_tok; ++t) {
        const int32_t * row_ids = h_ids + t * h_ids_nb1;
        for (int64_t rk = 0; rk < n_top_k; ++rk) {
            const int32_t ex = row_ids[rk];
            if (ex < 0 || ex >= n_experts) continue;
            const int32_t slot = subset_slot_of[ex];
            if (slot < 0) {
                if (non_selected_counts) local_non_sel[(size_t) ex] += 1u;
                continue;
            }
            h_ptok_tmp_.push_back((int32_t) t);
            h_pi11_tmp_.push_back((int32_t) (rk % src1_ne1));
            out_slots.push_back(slot);
            out_expert_ids.push_back(ex);
        }
    }

    auto commit_non_sel = [&]() {
        if (non_selected_counts) {
            for (int64_t e = 0; e < n_experts; ++e) {
                (*non_selected_counts)[(size_t) e] += local_non_sel[(size_t) e];
            }
        }
    };

    const int64_t n_sel = (int64_t) h_ptok_tmp_.size();
    if (n_sel == 0) {
        commit_non_sel();
        if (g_syrk_t.on) {
            std::lock_guard<std::mutex> lk(g_syrk_t.mu);
            ++g_syrk_t.hd_gather_calls;
            g_syrk_t.hd_gather_total += (uint64_t) (n_tok * n_top_k);
            g_syrk_t.hd_gather_sec   += gck.lap_delta();
        }
        return true;
    }

    gathered_out.resize((size_t) n_sel * (size_t) K);
    if (!src1_is_dev) {
        for (int64_t i = 0; i < n_sel; ++i) {
            const int64_t tok = h_ptok_tmp_[(size_t) i];
            const int64_t i11 = h_pi11_tmp_[(size_t) i];
            std::memcpy(
                gathered_out.data() + (size_t) i * (size_t) K,
                src1_ptr + i11 * src1_nb1_f + tok * src1_nb2_f,
                (size_t) K * sizeof(float));
        }
        commit_non_sel();
        return true;
    }

    DevState * ds = get_or_create_dev(src1_dev);
    if (!ds) return false;
    CudaDeviceGuard guard(src1_dev);
    if (!guard.active) return false;
    if (!ensure_streams(*ds)) return false;

    const int64_t row_bytes = K * (int64_t) sizeof(float);
    const int64_t max_chunk_rows = std::max<int64_t>(1, (int64_t) (AMP_CAL_GATHER_CHUNK_BYTES / (size_t) row_bytes));
    const int64_t alloc_rows = std::min<int64_t>(n_sel, max_chunk_rows);
    if (!ensure_x_scratch(*ds, (size_t) alloc_rows * (size_t) K) ||
        !ensure_ids_scratch(*ds, (size_t) alloc_rows * 2u)) {
        return false;
    }

    cudaStream_t stream_cal = reinterpret_cast<cudaStream_t>(ds->stream_cal);
    int32_t * d_ptok = ds->d_ids_scratch;
    int32_t * d_pi11 = ds->d_ids_scratch + alloc_rows;

    for (int64_t off = 0; off < n_sel; off += alloc_rows) {
        const int64_t chunk = std::min<int64_t>(alloc_rows, n_sel - off);
        if (!cu_ok(cudaMemcpyAsync(d_ptok, h_ptok_tmp_.data() + off, (size_t) chunk * sizeof(int32_t), cudaMemcpyHostToDevice, stream_cal), "H2D gather ptok") ||
            !cu_ok(cudaMemcpyAsync(d_pi11, h_pi11_tmp_.data() + off, (size_t) chunk * sizeof(int32_t), cudaMemcpyHostToDevice, stream_cal), "H2D gather pi11")) {
            return false;
        }
        k_amp_gather_rows<<<(unsigned) chunk, 256, 0, stream_cal>>>(
            src1_ptr, d_ptok, d_pi11, K, src1_nb1_f, src1_nb2_f, chunk, nullptr, ds->d_x_scratch);
        if (!cu_ok(cudaGetLastError(), "k_amp_gather_rows hessdown launch") ||
            !cu_ok(cudaMemcpyAsync(
                gathered_out.data() + (size_t) off * (size_t) K,
                ds->d_x_scratch,
                (size_t) chunk * (size_t) K * sizeof(float),
                cudaMemcpyDeviceToHost,
                stream_cal), "D2H gather selected rows") ||
            !cu_ok(cudaStreamSynchronize(stream_cal), "sync gather selected rows")) {
            return false;
        }
    }

    commit_non_sel();

    if (g_syrk_t.on) {
        std::lock_guard<std::mutex> lk(g_syrk_t.mu);
        ++g_syrk_t.hd_gather_calls;
        g_syrk_t.hd_gather_total += (uint64_t) (n_tok * n_top_k);
        g_syrk_t.hd_gather_sel   += (uint64_t) n_sel;
        g_syrk_t.hd_gather_bytes += (uint64_t) ((size_t) n_sel * (size_t) K * sizeof(float));
        g_syrk_t.hd_gather_sec   += gck.lap_delta();
    }
    return true;
}

} // namespace amp

#endif // GGML_USE_CUDA
