#include "amp_cal_cuda.h"

#ifdef GGML_USE_CUDA

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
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
        double * __restrict__ d_diag,
        uint32_t * __restrict__ d_counts) {
    const int64_t item = (int64_t) blockIdx.x;
    if (item >= n_tok * n_top_k) return;
    const int64_t tok = item / n_top_k;
    const int64_t rk  = item % n_top_k;

    const int32_t ex = ids[tok * ids_nb1_i + rk];
    if (ex < 0 || ex >= n_experts) return;

    const int64_t i11 = rk % src1_ne1;
    const float * x = src1 + i11 * src1_nb1_f + tok * src1_nb2_f;

    // P0-1: skip any non-finite activation row before incrementing expert counts or poisoning FP64 diagonal.
    __shared__ int s_bad;
    if (threadIdx.x == 0) s_bad = 0;
    __syncthreads();
    int local_bad = 0;
    for (int64_t k = (int64_t) threadIdx.x; k < K; k += (int64_t) blockDim.x) {
        if (!isfinite(x[k])) { local_bad = 1; break; }
    }
    if (local_bad) atomicOr(&s_bad, 1);
    __syncthreads();
    if (s_bad) return;

    if (threadIdx.x == 0) {
        atomicAdd(&d_counts[ex], 1u);
    }

    double * dst = d_diag + (int64_t) ex * K;
    for (int64_t k = (int64_t) threadIdx.x; k < K; k += (int64_t) blockDim.x) {
        const double v = (double) x[k];
        atomicAdd(&dst[k], v * v);
    }
}

static __global__ void k_amp_gather_rows(
        const float * __restrict__ src1,
        const int32_t * __restrict__ pair_tok,
        const int32_t * __restrict__ pair_i11,
        int64_t K,
        int64_t src1_nb1_f,
        int64_t src1_nb2_f,
        int64_t n_sel,
        float * __restrict__ dst) {
    const int64_t row = (int64_t) blockIdx.x;
    if (row >= n_sel) return;
    const int64_t tok = (int64_t) pair_tok[row];
    const int64_t i11 = (int64_t) pair_i11[row];
    const float * x = src1 + i11 * src1_nb1_f + tok * src1_nb2_f;
    float * y = dst + row * K;
    for (int64_t k = (int64_t) threadIdx.x; k < K; k += (int64_t) blockDim.x) {
        y[k] = x[k];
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

    const int64_t base_off = r_beg * m - (r_beg > 0 ? r_beg * (r_beg - 1) / 2 : 0);

    auto pack_one_row = [&](int64_t r) {
        const int64_t len = m - r;
        const int64_t r_off = r * m - (r > 0 ? r * (r - 1) / 2 : 0) - base_off;
        const float * src = tile + r * m + r;
        float * dst = packed + r_off;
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

struct StreamGuard {
    cublasHandle_t handle     = nullptr;
    cudaStream_t   stream_cal = nullptr;
    cudaStream_t   stream_d2h = nullptr;
    ~StreamGuard() {
        if (stream_cal) (void) cudaStreamSynchronize(stream_cal);
        if (stream_d2h) (void) cudaStreamSynchronize(stream_d2h);
        if (handle)     (void) cublasSetStream(handle, nullptr);
    }
};

static constexpr int64_t AMP_CAL_HOST_ACC_MIN_ELEMS = 65536;
static constexpr int64_t AMP_CAL_GRAM_MAX_CHUNK_N   = 32768;

static int host_acc_threads(int64_t n_elems, int64_t n_rows) {
    if (n_elems < AMP_CAL_HOST_ACC_MIN_ELEMS || n_rows <= 1) return 1;
    const unsigned int hw_u = std::thread::hardware_concurrency();
    const int cap = (hw_u > 0u) ? (int) std::min<unsigned int>(hw_u, 16u) : 1;
    const int64_t by_work = std::min<int64_t>(cap, n_elems / (AMP_CAL_HOST_ACC_MIN_ELEMS / 2));
    return (int) std::max<int64_t>(1, std::min<int64_t>(by_work, n_rows));
}

// Balanced contiguous row boundary for upper-triangular loop dr in [0, mr).
static int64_t tri_row_bound(int tid, int nt, int64_t mr) {
    if (tid <= 0) return 0;
    if (tid >= nt) return mr;
    const double frac_rem = (double) (nt - tid) / (double) nt;
    const int64_t rem = (int64_t) std::llround(std::sqrt(frac_rem) * (double) mr);
    return std::max<int64_t>(0, std::min<int64_t>(mr, mr - rem));
}

template <typename Fn>
static void run_parallel_host(int n_threads, Fn && fn) {
    if (n_threads <= 1) {
        fn(0, 1);
        return;
    }
    std::vector<std::thread> workers;
    workers.reserve((size_t) (n_threads - 1));
    struct JoinGuard {
        std::vector<std::thread> & ws;
        ~JoinGuard() {
            for (auto & th : ws) {
                if (th.joinable()) th.join();
            }
        }
    } join_guard{workers};
    for (int tid = 1; tid < n_threads; ++tid) {
        workers.emplace_back([&fn, tid, n_threads]() { fn(tid, n_threads); });
    }
    fn(0, n_threads);
}


// AMP_CAL_TIMERS=1: phase split of dense syrk and MoE calibration paths (diagnostic only; zero overhead when unset).
struct SyrkPhaseTimers {
    std::mutex mu;
    double   sec[5]             = {};
    uint64_t calls              = 0;
    double   verr               = 0.0;
    uint64_t nver               = 0;
    double   verr_k3            = 0.0;
    // MoE small-K full timers
    uint64_t moe_full_calls     = 0;
    uint64_t moe_full_experts   = 0;
    uint64_t moe_full_pairs     = 0;
    uint64_t moe_full_d2h_bytes = 0;
    double   moe_full_bucket    = 0.0;
    double   moe_full_gather    = 0.0;
    double   moe_full_pooled    = 0.0;
    double   moe_full_exploop   = 0.0;
    double   moe_full_wait      = 0.0;
    double   moe_full_host_add  = 0.0;
    // MoE diag timers
    uint64_t moe_diag_calls     = 0;
    double   moe_diag_h2d       = 0.0;
    double   moe_diag_kern      = 0.0;
    double   moe_diag_d2h       = 0.0;
    double   moe_diag_add       = 0.0;
    // HESSDOWN selected-row gather timers
    uint64_t hd_gather_calls    = 0;
    uint64_t hd_gather_total    = 0;
    uint64_t hd_gather_sel      = 0;
    uint64_t hd_gather_bytes    = 0;
    double   hd_gather_sec      = 0.0;
    bool     on                 = std::getenv("AMP_CAL_TIMERS") != nullptr;

    ~SyrkPhaseTimers() {
        if (nver) std::printf("[amp-cal-verify] tiny-K Gram check vs host fp64 over %llu calls: max |tile - ref| / max|ref| = %.3g\n", (unsigned long long) nver, verr);
        if (!on) return;
        if (calls > 0) {
            std::printf("[amp-cal-timers] syrk phases over %llu calls: pre-wait(queued GPU work) %.1f s | H2D %.1f s | cublas(syrk/gemm only) %.1f s | D2H %.1f s | host-add %.1f s\n",
                        (unsigned long long) calls, sec[4], sec[0], sec[1], sec[2], sec[3]);
        }
        if (moe_full_calls > 0) {
            std::printf("[amp-cal-timers] moe-small-k-full over %llu calls (%llu active experts, %llu pairs, %.1f MiB triu D2H): bucket %.3f s | gather/H2D %.3f s | pooled %.3f s | expert-loop(incl. overlapped pooled on fast path) %.3f s (wait %.3f s, host-add %.3f s)\n",
                        (unsigned long long) moe_full_calls,
                        (unsigned long long) moe_full_experts,
                        (unsigned long long) moe_full_pairs,
                        (double) moe_full_d2h_bytes / (1024.0 * 1024.0),
                        moe_full_bucket, moe_full_gather, moe_full_pooled,
                        moe_full_exploop, moe_full_wait, moe_full_host_add);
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

// Gram kernel for the Hessian tiles: cublasSgemm (fp32, no TF32) by default. cublasSsyrk (AMP_CAL_SYRK=syrk) was measured ~14x slower per call
// (100.9 vs 7.3 ms, K=3072) and gave up to 2.7% error on the 3x3 hc_*_mix groups vs a host fp64 reference (Sgemm: 4.8e-6); groups with K>16 agree to <=2.5e-6.
static bool amp_use_gemm_gram() { static const bool v = [] { const char * e = std::getenv("AMP_CAL_SYRK"); return !(e && std::strcmp(e, "syrk") == 0); }(); return v; }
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

    // Eagerly initialize the default device to validate cuBLAS + PEDANTIC_MATH upfront.
    if (!get_or_create_dev(default_dev_)) {
        if (err) *err = "failed initializing cuBLAS on device " + std::to_string(default_dev_);
        return false;
    }
    ready_ = true;
    return true;
}

void AmpCalCudaCtx::destroy() {
    for (auto & kv : devs_) {
        DevState & ds = kv.second;
        CudaDeviceGuard guard(ds.dev_id);
        if (ds.stream_cal) { (void) cudaStreamSynchronize(reinterpret_cast<cudaStream_t>(ds.stream_cal)); }
        if (ds.stream_d2h) { (void) cudaStreamSynchronize(reinterpret_cast<cudaStream_t>(ds.stream_d2h)); }
        for (int i = 0; i < 2; ++i) {
            if (ds.ev_pack_done[i]) { cudaEventDestroy(reinterpret_cast<cudaEvent_t>(ds.ev_pack_done[i])); ds.ev_pack_done[i] = nullptr; }
            if (ds.ev_d2h_done[i])  { cudaEventDestroy(reinterpret_cast<cudaEvent_t>(ds.ev_d2h_done[i]));  ds.ev_d2h_done[i]  = nullptr; }
            if (ds.d_triu[i])       { cudaFree(ds.d_triu[i]); ds.d_triu[i] = nullptr; }
        }
        ds.d_triu_cap = 0;
        if (ds.stream_cal)    { cudaStreamDestroy(reinterpret_cast<cudaStream_t>(ds.stream_cal)); ds.stream_cal = nullptr; }
        if (ds.stream_d2h)    { cudaStreamDestroy(reinterpret_cast<cudaStream_t>(ds.stream_d2h)); ds.stream_d2h = nullptr; }
        if (ds.d_x_scratch)   { cudaFree(ds.d_x_scratch);   ds.d_x_scratch = nullptr;   ds.d_x_cap = 0; }
        if (ds.d_tile)        { cudaFree(ds.d_tile);        ds.d_tile = nullptr;        ds.d_tile_cap = 0; }
        if (ds.d_ids_scratch) { cudaFree(ds.d_ids_scratch); ds.d_ids_scratch = nullptr; ds.d_ids_cap = 0; }
        if (ds.d_moe_diag)    { cudaFree(ds.d_moe_diag);    ds.d_moe_diag = nullptr;    ds.d_moe_diag_cap = 0; }
        if (ds.d_moe_cnt)     { cudaFree(ds.d_moe_cnt);     ds.d_moe_cnt = nullptr;     ds.d_moe_cnt_cap = 0; }
        if (ds.cublas_handle) {
            cublasDestroy(reinterpret_cast<cublasHandle_t>(ds.cublas_handle));
            ds.cublas_handle = nullptr;
        }
    }
    devs_.clear();
    if (h_tile_pinned_) {
        cudaFreeHost(h_tile_pinned_);
        h_tile_pinned_ = nullptr;
        h_tile_cap_ = 0;
    }
    for (int i = 0; i < 2; ++i) {
        if (h_triu_pinned_[i]) {
            cudaFreeHost(h_triu_pinned_[i]);
            h_triu_pinned_[i] = nullptr;
        }
    }
    h_triu_cap_ = 0;
    ready_ = false;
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
    // AMP_CAL_CUBLAS_MATH=default: A/B switch for the pedantic-math cost (diagnostic; pedantic stays the default).
    const char * mm_env = std::getenv("AMP_CAL_CUBLAS_MATH");
    const bool mm_default = mm_env && std::strcmp(mm_env, "default") == 0;
    if (!cb_ok(cublasSetMathMode(h, mm_default ? CUBLAS_DEFAULT_MATH : CUBLAS_PEDANTIC_MATH), "cublasSetMathMode")) {
        cublasDestroy(h);
        return nullptr;
    }
    DevState ds;
    ds.dev_id        = dev_id;
    ds.cublas_handle = reinterpret_cast<void *>(h);
    auto [ins, _] = devs_.emplace(dev_id, ds);
    return &ins->second;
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
    for (int i = 0; i < 2; ++i) {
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

bool AmpCalCudaCtx::ensure_x_scratch(DevState & ds, size_t n_floats) {
    if (n_floats <= ds.d_x_cap) return true;
    if (ds.d_x_scratch) { cudaFree(ds.d_x_scratch); ds.d_x_scratch = nullptr; ds.d_x_cap = 0; }
    if (!cu_ok(cudaMalloc(&ds.d_x_scratch, n_floats * sizeof(float)), "malloc d_x_scratch")) return false;
    ds.d_x_cap = n_floats;
    return true;
}

bool AmpCalCudaCtx::ensure_d_tile_scratch(DevState & ds, size_t n_floats) {
    if (n_floats <= ds.d_tile_cap) return true;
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

bool AmpCalCudaCtx::ensure_tile_scratch(DevState & ds, size_t n_floats) {
    return ensure_d_tile_scratch(ds, n_floats) && ensure_h_tile_pinned(n_floats);
}

bool AmpCalCudaCtx::ensure_triu_scratch(DevState & ds, size_t n_floats_per_slot) {
    if (n_floats_per_slot == 0 || n_floats_per_slot > AMP_CAL_TRIU_SLOT_FLOATS) {
        fprintf(stderr, "[amp-cal-cuda] invalid triu slot size %zu (cap %zu)\n", n_floats_per_slot, AMP_CAL_TRIU_SLOT_FLOATS);
        return false;
    }
    if (n_floats_per_slot > ds.d_triu_cap) {
        for (int i = 0; i < 2; ++i) {
            if (ds.d_triu[i]) { cudaFree(ds.d_triu[i]); ds.d_triu[i] = nullptr; }
        }
        ds.d_triu_cap = 0;
        for (int i = 0; i < 2; ++i) {
            if (!cu_ok(cudaMalloc(&ds.d_triu[i], n_floats_per_slot * sizeof(float)), "malloc d_triu")) {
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
        for (int i = 0; i < 2; ++i) {
            if (h_triu_pinned_[i]) { cudaFreeHost(h_triu_pinned_[i]); h_triu_pinned_[i] = nullptr; }
        }
        h_triu_cap_ = 0;
        for (int i = 0; i < 2; ++i) {
            if (!cu_ok(cudaMallocHost(&h_triu_pinned_[i], n_floats_per_slot * sizeof(float)), "mallocHost h_triu_pinned")) {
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

bool AmpCalCudaCtx::pack_d2h_acc_triu_banded(
        DevState & ds,
        const float * d_tile,
        int64_t r0,
        int64_t mr,
        int64_t K,
        double * dst_triu_f64,
        double * dst_diag_f64,
        bool allow_parallel_host,
        uint64_t * d2h_bytes_out,
        double * wait_sec_out,
        double * host_add_sec_out) {
    const size_t n_tri = (size_t) mr * (size_t) (mr + 1) / 2u;
    const size_t slot_need = std::min<size_t>(n_tri, AMP_CAL_TRIU_SLOT_FLOATS);
    if (!ensure_streams(ds) || !ensure_triu_scratch(ds, slot_need)) return false;

    cudaStream_t stream_cal = reinterpret_cast<cudaStream_t>(ds.stream_cal);
    cudaStream_t stream_d2h = reinterpret_cast<cudaStream_t>(ds.stream_d2h);
    cudaEvent_t ev_pack[2] = {
        reinterpret_cast<cudaEvent_t>(ds.ev_pack_done[0]),
        reinterpret_cast<cudaEvent_t>(ds.ev_pack_done[1]),
    };
    cudaEvent_t ev_d2h[2] = {
        reinterpret_cast<cudaEvent_t>(ds.ev_d2h_done[0]),
        reinterpret_cast<cudaEvent_t>(ds.ev_d2h_done[1]),
    };

    bool    slot_busy[2]  = { false, false };
    int64_t slot_beg[2]   = { 0, 0 };
    int64_t slot_end[2]   = { 0, 0 };
    size_t  slot_elems[2] = { 0, 0 };
    const bool flat_full_triu = (r0 == 0 && mr == K && dst_diag_f64 == nullptr);

    auto drain_slot = [&](int s) -> bool {
        if (!slot_busy[s]) return true;
        PhaseClock ck;
        if (!cu_ok(cudaEventSynchronize(ev_d2h[s]), "sync ev_d2h triu band")) return false;
        if (wait_sec_out) *wait_sec_out += ck.lap_delta();

        const int64_t b_beg = slot_beg[s];
        const int64_t b_end = slot_end[s];
        const size_t  n_el  = slot_elems[s];
        const float * src_p = h_triu_pinned_[s];

        if (flat_full_triu) {
            acc_f32_to_f64(dst_triu_f64 + triu_row_off(b_beg, K), src_p, n_el);
        } else {
            const size_t base = triu_row_off(b_beg, mr);
            const int nt = allow_parallel_host ? host_acc_threads((int64_t) n_el, b_end - b_beg) : 1;
            run_parallel_host(nt, [&](int tid, int nthreads) {
                const int64_t dr_beg = b_beg + ((b_end - b_beg) * tid) / nthreads;
                const int64_t dr_end = b_beg + ((b_end - b_beg) * (tid + 1)) / nthreads;
                for (int64_t dr = dr_beg; dr < dr_end; ++dr) {
                    const int64_t r = r0 + dr;
                    const float * src_row = src_p + (triu_row_off(dr, mr) - base);
                    double * dst_row = dst_triu_f64 + triu_row_off(r, K);
                    const size_t len = (size_t) (mr - dr);
                    if (dst_diag_f64) {
                        dst_diag_f64[r] += (double) src_row[0];
                    }
                    acc_f32_to_f64(dst_row, src_row, len);
                }
            });
        }
        if (host_add_sec_out) *host_add_sec_out += ck.lap_delta();
        slot_busy[s] = false;
        return true;
    };

    int slot_idx = 0;
    bool ok = true;
    for (int64_t b_beg = 0; b_beg < mr; ) {
        const int64_t b_end = triu_band_end(b_beg, mr, AMP_CAL_TRIU_SLOT_FLOATS);
        const size_t n_el = triu_row_off(b_end, mr) - triu_row_off(b_beg, mr);
        const int s = slot_idx & 1;
        if (!drain_slot(s)) { ok = false; break; }

        launch_pack_triu_rows(d_tile, mr, b_beg, b_end, ds.d_triu[s], stream_cal);
        if (!cu_ok(cudaGetLastError(), "k_amp_pack_triu_rows band launch") ||
            !cu_ok(cudaEventRecord(ev_pack[s], stream_cal), "record ev_pack band") ||
            !cu_ok(cudaStreamWaitEvent(stream_d2h, ev_pack[s], 0), "wait ev_pack band") ||
            !cu_ok(cudaMemcpyAsync(h_triu_pinned_[s], ds.d_triu[s], n_el * sizeof(float), cudaMemcpyDeviceToHost, stream_d2h), "D2H async triu band") ||
            !cu_ok(cudaEventRecord(ev_d2h[s], stream_d2h), "record ev_d2h band")) {
            ok = false;
            break;
        }
        slot_busy[s]  = true;
        slot_beg[s]   = b_beg;
        slot_end[s]   = b_end;
        slot_elems[s] = n_el;
        if (d2h_bytes_out) *d2h_bytes_out += (uint64_t) (n_el * sizeof(float));
        b_beg = b_end;
        ++slot_idx;
    }

    const int first = slot_idx & 1;
    if (ok && !drain_slot(first)) ok = false;
    if (ok && !drain_slot(first ^ 1)) ok = false;
    return ok;
}

bool AmpCalCudaCtx::ensure_ids_scratch(DevState & ds, size_t n_ints) {
    if (n_ints <= ds.d_ids_cap) return true;
    if (ds.d_ids_scratch) { cudaFree(ds.d_ids_scratch); ds.d_ids_scratch = nullptr; ds.d_ids_cap = 0; }
    if (!cu_ok(cudaMalloc(&ds.d_ids_scratch, n_ints * sizeof(int32_t)), "malloc d_ids_scratch")) return false;
    ds.d_ids_cap = n_ints;
    return true;
}

bool AmpCalCudaCtx::ensure_moe_diag_scratch(DevState & ds, size_t n_experts, size_t K) {
    const size_t need_d = n_experts * K;
    if (need_d > ds.d_moe_diag_cap) {
        if (ds.d_moe_diag) { cudaFree(ds.d_moe_diag); ds.d_moe_diag = nullptr; ds.d_moe_diag_cap = 0; }
        if (!cu_ok(cudaMalloc(&ds.d_moe_diag, need_d * sizeof(double)), "malloc d_moe_diag")) return false;
        ds.d_moe_diag_cap = need_d;
    }
    if (n_experts > ds.d_moe_cnt_cap) {
        if (ds.d_moe_cnt) { cudaFree(ds.d_moe_cnt); ds.d_moe_cnt = nullptr; ds.d_moe_cnt_cap = 0; }
        if (!cu_ok(cudaMalloc(&ds.d_moe_cnt, n_experts * sizeof(uint32_t)), "malloc d_moe_cnt")) return false;
        ds.d_moe_cnt_cap = n_experts;
    }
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
        int64_t tile_size_override) {
    if (!ready_ || !X_ptr || !H_triu_acc_f64 || K <= 0 || N_tok <= 0 || lda < K) return false;

    const int dev_id = resolve_ptr_device(X_ptr, is_device_ptr);
    if (dev_id < 0) return false;
    DevState * ds = get_or_create_dev(dev_id);
    if (!ds) return false;

    CudaDeviceGuard guard(dev_id);
    if (!guard.active) return false;
    auto handle = reinterpret_cast<cublasHandle_t>(ds->cublas_handle);

    PhaseClock pc;
    if (g_syrk_t.on) {
        {
            std::lock_guard<std::mutex> lk(g_syrk_t.mu);
            ++g_syrk_t.calls;
        }
        cudaDeviceSynchronize();
        pc.lap(4);
    }
    const float * d_X = X_ptr;
    int64_t eff_lda = lda;
    if (!is_device_ptr) {
        const size_t n_f = (size_t) N_tok * (size_t) K;
        if (!ensure_x_scratch(*ds, n_f)) return false;
        if (lda == K) {
            if (!cu_ok(cudaMemcpy(ds->d_x_scratch, X_ptr, n_f * sizeof(float), cudaMemcpyHostToDevice), "H2D X")) return false;
        } else {
            if (!cu_ok(cudaMemcpy2D(
                    ds->d_x_scratch, (size_t) K * sizeof(float),
                    X_ptr, (size_t) lda * sizeof(float),
                    (size_t) K * sizeof(float), (size_t) N_tok,
                    cudaMemcpyHostToDevice), "H2D2D X")) {
                return false;
            }
        }
        d_X = ds->d_x_scratch;
        eff_lda = K;
    }
    pc.lap(0);

    const int64_t T = (tile_size_override > 0)
        ? std::min<int64_t>(tile_size_override, AMP_CAL_MAX_CUDA_TILE)
        : std::min<int64_t>(K, AMP_CAL_MAX_CUDA_TILE);
    const bool need_full_verify = (K <= 16 && std::getenv("AMP_CAL_VERIFY") != nullptr);
    const bool has_offdiag_tiles = (K > T);
    if (!ensure_d_tile_scratch(*ds, (size_t) T * (size_t) T)) return false;
    if ((has_offdiag_tiles || need_full_verify) && !ensure_h_tile_pinned((size_t) T * (size_t) T)) return false;
    if (!ensure_streams(*ds)) return false;

    const float alpha = 1.0f;
    const float beta  = 0.0f;

    cudaStream_t stream_cal = reinterpret_cast<cudaStream_t>(ds->stream_cal);
    cudaStream_t stream_d2h = reinterpret_cast<cudaStream_t>(ds->stream_d2h);
    StreamGuard sguard{ handle, stream_cal, stream_d2h };
    if (!cb_ok(cublasSetStream(handle, stream_cal), "cublasSetStream syrk")) return false;

    for (int64_t r0 = 0; r0 < K; r0 += T) {
        const int64_t mr = std::min<int64_t>(T, K - r0);

        if (!cb_ok(amp_gram_lower(handle, (int) mr, (int) N_tok, d_X + r0, (int) eff_lda, ds->d_tile, (int) mr, beta), "amp_gram_lower diag")) {
            return false;
        }
        if (g_syrk_t.on) { cudaStreamSynchronize(stream_cal); }
        pc.lap(1);

        if (need_full_verify && mr == K) {
            const size_t diag_bytes = (size_t) mr * (size_t) mr * sizeof(float);
            if (!cu_ok(cudaMemcpyAsync(h_tile_pinned_, ds->d_tile, diag_bytes, cudaMemcpyDeviceToHost, stream_cal), "D2H diag verify") ||
                !cu_ok(cudaStreamSynchronize(stream_cal), "sync diag verify")) {
                return false;
            }
            pc.lap(2);
            std::vector<float> hx((size_t) N_tok * (size_t) eff_lda);
            if (cudaMemcpy(hx.data(), d_X, hx.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess) {
                double mx = 0.0, er = 0.0;
                for (int64_t dr = 0; dr < K; ++dr) for (int64_t r = dr; r < K; ++r) {
                    double ref = 0.0;
                    for (int64_t t = 0; t < N_tok; ++t) ref += (double) hx[(size_t) t * (size_t) eff_lda + (size_t) r] * (double) hx[(size_t) t * (size_t) eff_lda + (size_t) dr];
                    mx = std::max(mx, std::fabs(ref));
                    er = std::max(er, std::fabs(ref - (double) h_tile_pinned_[(size_t) dr * (size_t) mr + (size_t) r]));
                }
                g_syrk_t.verr = std::max(g_syrk_t.verr, mx > 0 ? er / mx : 0.0); g_syrk_t.nver++;
            }
            const int diag_nt = host_acc_threads(mr * (mr + 1) / 2, mr);
            run_parallel_host(diag_nt, [&](int tid, int nt) {
                const int64_t dr_beg = tri_row_bound(tid, nt, mr);
                const int64_t dr_end = tri_row_bound(tid + 1, nt, mr);
                for (int64_t dr = dr_beg; dr < dr_end; ++dr) {
                    const int64_t r = r0 + dr;
                    double * dst_row = H_triu_acc_f64 + triu_row_off(r, K);
                    const float * src_col = h_tile_pinned_ + (size_t) dr * (size_t) mr + (size_t) dr;
                    const int64_t len = mr - dr;
                    if (diag_acc_f64) {
                        diag_acc_f64[r] += (double) src_col[0];
                    }
                    acc_f32_to_f64(dst_row, src_col, (size_t) len);
                }
            });
            pc.lap(3);
        } else {
            double wait_s = 0.0, add_s = 0.0;
            if (!pack_d2h_acc_triu_banded(
                    *ds, ds->d_tile, r0, mr, K, H_triu_acc_f64, diag_acc_f64,
                    /*allow_parallel_host=*/true, nullptr, &wait_s, &add_s)) {
                return false;
            }
            if (g_syrk_t.on) {
                std::lock_guard<std::mutex> lk(g_syrk_t.mu);
                g_syrk_t.sec[2] += wait_s;
                g_syrk_t.sec[3] += add_s;
                pc.t = std::chrono::steady_clock::now();
            }
        }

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
            if (g_syrk_t.on) { cudaStreamSynchronize(stream_cal); }
            pc.lap(1);
            const size_t off_bytes = (size_t) mr * (size_t) mc * sizeof(float);
            if (!cu_ok(cudaMemcpyAsync(h_tile_pinned_, ds->d_tile, off_bytes, cudaMemcpyDeviceToHost, stream_cal), "D2H offdiag tile") ||
                !cu_ok(cudaStreamSynchronize(stream_cal), "sync offdiag tile")) {
                return false;
            }
            pc.lap(2);
            const int off_nt = host_acc_threads(mr * mc, mr);
            run_parallel_host(off_nt, [&](int tid, int nt) {
                const int64_t dr_beg = (mr * tid) / nt;
                const int64_t dr_end = (mr * (tid + 1)) / nt;
                for (int64_t dr = dr_beg; dr < dr_end; ++dr) {
                    const int64_t r = r0 + dr;
                    double * dst = H_triu_acc_f64 + triu_row_off(r, K) + (size_t) (c0 - r);
                    const float * src = h_tile_pinned_ + (size_t) dr * (size_t) mc;
                    acc_f32_to_f64(dst, src, (size_t) mc);
                }
            });
            pc.lap(3);
        }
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
        uint64_t * counts_acc) {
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

    PhaseClock dck;
    if (!ensure_moe_diag_scratch(*ds, (size_t) n_experts, (size_t) K)) return false;

    const float * d_src1 = src1_ptr;
    int64_t eff_nb1_f = src1_nb1_f;
    int64_t eff_nb2_f = src1_nb2_f;
    if (!src1_is_dev) {
        const size_t total_f = (size_t) n_tok * (size_t) src1_ne1 * (size_t) K;
        if (!ensure_x_scratch(*ds, total_f)) return false;
        std::vector<float> tmp(total_f);
        for (int64_t t = 0; t < n_tok; ++t) {
            for (int64_t i11 = 0; i11 < src1_ne1; ++i11) {
                std::memcpy(
                    tmp.data() + ((size_t) t * (size_t) src1_ne1 + (size_t) i11) * (size_t) K,
                    src1_ptr + i11 * src1_nb1_f + t * src1_nb2_f,
                    (size_t) K * sizeof(float));
            }
        }
        if (!cu_ok(cudaMemcpy(ds->d_x_scratch, tmp.data(), total_f * sizeof(float), cudaMemcpyHostToDevice), "H2D moe src1")) return false;
        d_src1 = ds->d_x_scratch;
        eff_nb1_f = K;
        eff_nb2_f = src1_ne1 * K;
    }

    const int32_t * d_ids = ids_ptr;
    int64_t eff_ids_nb1 = ids_nb1_i;
    // If ids lives on host OR on a different GPU than src1, copy ids cleanly to dev_id!
    if (!ids_is_dev || ids_dev != dev_id) {
        const size_t n_i = (size_t) n_tok * (size_t) n_top_k;
        std::vector<int32_t> tmp_i(n_i);
        if (!ids_is_dev) {
            for (int64_t t = 0; t < n_tok; ++t) {
                std::memcpy(tmp_i.data() + (size_t) t * (size_t) n_top_k, ids_ptr + t * ids_nb1_i, (size_t) n_top_k * sizeof(int32_t));
            }
        } else {
            CudaDeviceGuard g_ids(ids_dev);
            if (ids_nb1_i == n_top_k) {
                if (!cu_ok(cudaMemcpy(tmp_i.data(), ids_ptr, n_i * sizeof(int32_t), cudaMemcpyDeviceToHost), "D2H cross-dev ids")) return false;
            } else {
                if (!cu_ok(cudaMemcpy2D(tmp_i.data(), (size_t) n_top_k * sizeof(int32_t),
                                        ids_ptr, (size_t) ids_nb1_i * sizeof(int32_t),
                                        (size_t) n_top_k * sizeof(int32_t), (size_t) n_tok, cudaMemcpyDeviceToHost), "D2H2D cross-dev ids")) return false;
            }
        }
        if (!ensure_ids_scratch(*ds, n_i)) return false;
        if (!cu_ok(cudaMemcpy(ds->d_ids_scratch, tmp_i.data(), n_i * sizeof(int32_t), cudaMemcpyHostToDevice), "H2D moe ids")) return false;
        d_ids = ds->d_ids_scratch;
        eff_ids_nb1 = n_top_k;
    }

    if (!cu_ok(cudaMemset(ds->d_moe_diag, 0, (size_t) n_experts * (size_t) K * sizeof(double)), "memset d_moe_diag") ||
        !cu_ok(cudaMemset(ds->d_moe_cnt, 0, (size_t) n_experts * sizeof(uint32_t)), "memset d_moe_cnt")) {
        return false;
    }
    const double t_h2d = dck.lap_delta();

    const int64_t n_items = n_tok * n_top_k;
    k_amp_moe_diag_acc<<<(unsigned) n_items, 256>>>(
        d_src1, d_ids, K, src1_ne1, eff_nb1_f, eff_nb2_f,
        n_top_k, n_tok, eff_ids_nb1, n_experts,
        ds->d_moe_diag, ds->d_moe_cnt);
    if (!cu_ok(cudaGetLastError(), "k_amp_moe_diag_acc launch")) return false;
    if (g_syrk_t.on) { cudaDeviceSynchronize(); }
    const double t_kern = dck.lap_delta();

    std::vector<double> h_diag((size_t) n_experts * (size_t) K);
    std::vector<uint32_t> h_cnt((size_t) n_experts);
    if (!cu_ok(cudaMemcpy(h_diag.data(), ds->d_moe_diag, h_diag.size() * sizeof(double), cudaMemcpyDeviceToHost), "D2H moe diag") ||
        !cu_ok(cudaMemcpy(h_cnt.data(), ds->d_moe_cnt, h_cnt.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost), "D2H moe cnt")) {
        return false;
    }
    const double t_d2h = dck.lap_delta();

    for (int64_t e = 0; e < n_experts; ++e) {
        counts_acc[e] += (uint64_t) h_cnt[(size_t) e];
        if (h_cnt[(size_t) e] == 0) continue;
        double * dst = diag_acc_f64 + (size_t) e * (size_t) K;
        const double * src = h_diag.data() + (size_t) e * (size_t) K;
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
        uint64_t * counts_acc) {
    if (!ready_ || !src1_ptr || !ids_ptr || !pooled_triu_acc_f64 || !expert_triu_acc_f64 || !counts_acc) return false;
    if (K <= 0 || K > AMP_CAL_MAX_CUDA_TILE || src1_ne1 <= 0 || n_tok <= 0 || n_top_k <= 0 || n_experts <= 0) return false;

    PhaseClock mck;
    const int src1_dev = resolve_ptr_device(src1_ptr, src1_is_dev);
    const int ids_dev  = resolve_ptr_device(ids_ptr, ids_is_dev);
    if ((src1_is_dev && src1_dev < 0) || (ids_is_dev && ids_dev < 0)) return false;
    const int dev_id   = src1_is_dev ? src1_dev : default_dev_;

    std::vector<int32_t> h_ids((size_t) n_tok * (size_t) n_top_k);
    if (ids_is_dev) {
        CudaDeviceGuard g_ids(ids_dev);
        if (ids_nb1_i == n_top_k) {
            if (!cu_ok(cudaMemcpy(h_ids.data(), ids_ptr, h_ids.size() * sizeof(int32_t), cudaMemcpyDeviceToHost), "D2H ids")) return false;
        } else {
            if (!cu_ok(cudaMemcpy2D(
                    h_ids.data(), (size_t) n_top_k * sizeof(int32_t),
                    ids_ptr, (size_t) ids_nb1_i * sizeof(int32_t),
                    (size_t) n_top_k * sizeof(int32_t), (size_t) n_tok,
                    cudaMemcpyDeviceToHost), "D2H2D ids")) {
                return false;
            }
        }
    } else {
        for (int64_t t = 0; t < n_tok; ++t) {
            std::memcpy(h_ids.data() + (size_t) t * (size_t) n_top_k, ids_ptr + t * ids_nb1_i, (size_t) n_top_k * sizeof(int32_t));
        }
    }

    std::vector<std::vector<int32_t>> b_tok((size_t) n_experts);
    std::vector<std::vector<int32_t>> b_i11((size_t) n_experts);
    int64_t total_pairs = 0;
    for (int64_t t = 0; t < n_tok; ++t) {
        for (int64_t rk = 0; rk < n_top_k; ++rk) {
            const int32_t ex = h_ids[(size_t) t * (size_t) n_top_k + (size_t) rk];
            if (ex < 0 || ex >= n_experts) continue;
            b_tok[(size_t) ex].push_back((int32_t) t);
            b_i11[(size_t) ex].push_back((int32_t) (rk % src1_ne1));
            ++total_pairs;
        }
    }
    if (total_pairs == 0) return true;

    std::vector<int32_t> flat_tok;
    std::vector<int32_t> flat_i11;
    flat_tok.reserve((size_t) total_pairs);
    flat_i11.reserve((size_t) total_pairs);
    std::vector<int64_t> exp_off((size_t) n_experts + 1u, 0);
    for (int64_t e = 0; e < n_experts; ++e) {
        exp_off[(size_t) e] = (int64_t) flat_tok.size();
        flat_tok.insert(flat_tok.end(), b_tok[(size_t) e].begin(), b_tok[(size_t) e].end());
        flat_i11.insert(flat_i11.end(), b_i11[(size_t) e].begin(), b_i11[(size_t) e].end());
    }
    exp_off[(size_t) n_experts] = (int64_t) flat_tok.size();
    const double t_bucket = mck.lap_delta();

    DevState * ds = get_or_create_dev(dev_id);
    if (!ds) return false;
    CudaDeviceGuard guard(dev_id);
    if (!guard.active) return false;

    const size_t n_tri = (size_t) K * (size_t) (K + 1) / 2u;
    const size_t triu_slot_need = std::min<size_t>(n_tri, AMP_CAL_TRIU_SLOT_FLOATS);
    if (!ensure_x_scratch(*ds, (size_t) total_pairs * (size_t) K) ||
        !ensure_d_tile_scratch(*ds, (size_t) K * (size_t) K) ||
        !ensure_streams(*ds) ||
        !ensure_triu_scratch(*ds, triu_slot_need)) {
        return false;
    }

    auto handle = reinterpret_cast<cublasHandle_t>(ds->cublas_handle);
    cudaStream_t stream_cal = reinterpret_cast<cudaStream_t>(ds->stream_cal);
    cudaStream_t stream_d2h = reinterpret_cast<cudaStream_t>(ds->stream_d2h);
    StreamGuard sguard{ handle, stream_cal, stream_d2h };

    if (src1_is_dev) {
        if (!ensure_ids_scratch(*ds, (size_t) total_pairs * 2u)) return false;
        int32_t * d_ptok = ds->d_ids_scratch;
        int32_t * d_pi11 = ds->d_ids_scratch + total_pairs;
        if (!cu_ok(cudaMemcpy(d_ptok, flat_tok.data(), (size_t) total_pairs * sizeof(int32_t), cudaMemcpyHostToDevice), "H2D ptok") ||
            !cu_ok(cudaMemcpy(d_pi11, flat_i11.data(), (size_t) total_pairs * sizeof(int32_t), cudaMemcpyHostToDevice), "H2D pi11")) {
            return false;
        }
        k_amp_gather_rows<<<(unsigned) total_pairs, 256, 0, stream_cal>>>(
            src1_ptr, d_ptok, d_pi11, K, src1_nb1_f, src1_nb2_f, total_pairs, ds->d_x_scratch);
        if (!cu_ok(cudaGetLastError(), "k_amp_gather_rows launch")) return false;
    } else {
        std::vector<float> h_gathered((size_t) total_pairs * (size_t) K);
        for (int64_t i = 0; i < total_pairs; ++i) {
            const int64_t tok = flat_tok[(size_t) i];
            const int64_t i11 = flat_i11[(size_t) i];
            std::memcpy(
                h_gathered.data() + (size_t) i * (size_t) K,
                src1_ptr + i11 * src1_nb1_f + tok * src1_nb2_f,
                (size_t) K * sizeof(float));
        }
        if (!cu_ok(cudaMemcpy(ds->d_x_scratch, h_gathered.data(), h_gathered.size() * sizeof(float), cudaMemcpyHostToDevice), "H2D gathered moe")) {
            return false;
        }
    }
    if (g_syrk_t.on) { cudaStreamSynchronize(stream_cal); }
    const double t_gather = mck.lap_delta();

    if (!cb_ok(cublasSetStream(handle, stream_cal), "cublasSetStream moe")) return false;

    uint64_t active_experts = 0;
    uint64_t triu_bytes_d2h = 0;
    double   t_pooled       = 0.0;
    double   t_exploop      = 0.0;
    double   t_wait         = 0.0;
    double   t_host_add     = 0.0;

    if (n_tri <= AMP_CAL_TRIU_SLOT_FLOATS) {
        // Fast path: 1 pack launch per Gram + 2-slot pinned async double-buffer overlapping
        // pooled/expert D2H + flat sequential host FP64 accumulate with the next Gram on stream_cal.
        struct GramItem {
            const float * d_X;
            int64_t       n_rows;
            double *      dst_f64;
        };
        std::vector<GramItem> items;
        items.reserve((size_t) n_experts + 1u);
        // Item 0: compute pooled Gram X_all^T X_all ONCE per ubatch instead of E host additions.
        items.push_back({ ds->d_x_scratch, total_pairs, pooled_triu_acc_f64 });
        for (int64_t e = 0; e < n_experts; ++e) {
            const int64_t n_e = exp_off[(size_t) e + 1u] - exp_off[(size_t) e];
            if (n_e <= 0) continue;
            ++active_experts;
            items.push_back({
                ds->d_x_scratch + (size_t) exp_off[(size_t) e] * (size_t) K,
                n_e,
                expert_triu_acc_f64 + (size_t) e * n_tri
            });
        }

        cudaEvent_t ev_pack[2] = {
            reinterpret_cast<cudaEvent_t>(ds->ev_pack_done[0]),
            reinterpret_cast<cudaEvent_t>(ds->ev_pack_done[1]),
        };
        cudaEvent_t ev_d2h[2] = {
            reinterpret_cast<cudaEvent_t>(ds->ev_d2h_done[0]),
            reinterpret_cast<cudaEvent_t>(ds->ev_d2h_done[1]),
        };
        bool     slot_busy[2] = { false, false };
        double * slot_dst[2]  = { nullptr, nullptr };
        bool     slot_pool[2] = { false, false };

        auto drain_slot = [&](int s) -> bool {
            if (!slot_busy[s]) return true;
            PhaseClock wk;
            if (!cu_ok(cudaEventSynchronize(ev_d2h[s]), "sync ev_d2h moe triu")) return false;
            const double dw = wk.lap_delta();
            acc_f32_to_f64(slot_dst[s], h_triu_pinned_[s], n_tri);
            const double da = wk.lap_delta();
            if (g_syrk_t.on) {
                t_wait     += dw;
                t_host_add += da;
                if (slot_pool[s]) t_pooled += (dw + da);
            }
            slot_busy[s] = false;
            return true;
        };

        const size_t triu_bytes = n_tri * sizeof(float);
        for (size_t idx = 0; idx < items.size(); ++idx) {
            const int s = (int) (idx & 1u);
            if (!drain_slot(s)) return false;

            const GramItem & it = items[idx];
            if (!cb_ok(amp_gram_lower_chunked(handle, K, it.n_rows, it.d_X, K, ds->d_tile),
                       idx == 0 ? "amp_gram_lower moe pooled" : "amp_gram_lower moe expert")) {
                return false;
            }
            launch_pack_triu_rows(ds->d_tile, K, 0, K, ds->d_triu[s], stream_cal);
            if (!cu_ok(cudaGetLastError(), "k_amp_pack_triu_rows moe launch") ||
                !cu_ok(cudaEventRecord(ev_pack[s], stream_cal), "record ev_pack moe") ||
                !cu_ok(cudaStreamWaitEvent(stream_d2h, ev_pack[s], 0), "wait ev_pack moe") ||
                !cu_ok(cudaMemcpyAsync(h_triu_pinned_[s], ds->d_triu[s], triu_bytes, cudaMemcpyDeviceToHost, stream_d2h), "D2H async moe triu") ||
                !cu_ok(cudaEventRecord(ev_d2h[s], stream_d2h), "record ev_d2h moe")) {
                return false;
            }
            slot_busy[s]  = true;
            slot_dst[s]   = it.dst_f64;
            slot_pool[s]  = (idx == 0);
            triu_bytes_d2h += (uint64_t) triu_bytes;
        }

        const int first = (int) (items.size() & 1u);
        if (!drain_slot(first) || !drain_slot(first ^ 1)) return false;
        t_exploop = mck.lap_delta();
    } else {
        // Large-K MoE fallback (1774 <= K <= 4096): banded async double-buffer strictly <= 12 MiB VRAM.
        if (!cb_ok(amp_gram_lower_chunked(handle, K, total_pairs, ds->d_x_scratch, K, ds->d_tile), "amp_gram_lower moe pooled banded") ||
            !pack_d2h_acc_triu_banded(
                *ds, ds->d_tile, 0, K, K, pooled_triu_acc_f64, nullptr,
                /*allow_parallel_host=*/false, &triu_bytes_d2h, &t_wait, &t_host_add)) {
            return false;
        }
        t_pooled = mck.lap_delta();

        for (int64_t e = 0; e < n_experts; ++e) {
            const int64_t n_e = exp_off[(size_t) e + 1u] - exp_off[(size_t) e];
            if (n_e <= 0) continue;
            ++active_experts;

            const float * d_Xe = ds->d_x_scratch + (size_t) exp_off[(size_t) e] * (size_t) K;
            double * e_dst = expert_triu_acc_f64 + (size_t) e * n_tri;
            if (!cb_ok(amp_gram_lower_chunked(handle, K, n_e, d_Xe, K, ds->d_tile), "amp_gram_lower moe expert banded") ||
                !pack_d2h_acc_triu_banded(
                    *ds, ds->d_tile, 0, K, K, e_dst, nullptr,
                    /*allow_parallel_host=*/false, &triu_bytes_d2h, &t_wait, &t_host_add)) {
                return false;
            }
        }
        t_exploop = mck.lap_delta();
    }

    // Commit routed counts only after all GPU and host accumulation steps succeed (no partial mutation on error).
    for (int64_t e = 0; e < n_experts; ++e) {
        const int64_t n_e = exp_off[(size_t) e + 1u] - exp_off[(size_t) e];
        if (n_e > 0) {
            counts_acc[e] += (uint64_t) n_e;
        }
    }

    if (g_syrk_t.on) {
        std::lock_guard<std::mutex> lk(g_syrk_t.mu);
        ++g_syrk_t.moe_full_calls;
        g_syrk_t.moe_full_experts   += active_experts;
        g_syrk_t.moe_full_pairs     += (uint64_t) total_pairs;
        g_syrk_t.moe_full_d2h_bytes += triu_bytes_d2h;
        g_syrk_t.moe_full_bucket    += t_bucket;
        g_syrk_t.moe_full_gather    += t_gather;
        g_syrk_t.moe_full_pooled    += t_pooled;
        g_syrk_t.moe_full_exploop   += t_exploop;
        g_syrk_t.moe_full_wait      += t_wait;
        g_syrk_t.moe_full_host_add  += t_host_add;
    }

    return true;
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

    std::vector<int32_t> h_ids_buf;
    const int32_t * h_ids = ids_ptr;
    int64_t h_ids_nb1 = ids_nb1_i;
    if (ids_is_dev) {
        h_ids_buf.resize((size_t) n_tok * (size_t) n_top_k);
        CudaDeviceGuard g_ids(ids_dev);
        if (!g_ids.active) return false;
        if (ids_nb1_i == n_top_k) {
            if (!cu_ok(cudaMemcpy(h_ids_buf.data(), ids_ptr, h_ids_buf.size() * sizeof(int32_t), cudaMemcpyDeviceToHost), "D2H gather ids")) return false;
        } else {
            if (!cu_ok(cudaMemcpy2D(
                    h_ids_buf.data(), (size_t) n_top_k * sizeof(int32_t),
                    ids_ptr, (size_t) ids_nb1_i * sizeof(int32_t),
                    (size_t) n_top_k * sizeof(int32_t), (size_t) n_tok,
                    cudaMemcpyDeviceToHost), "D2H2D gather ids")) {
                return false;
            }
        }
        h_ids = h_ids_buf.data();
        h_ids_nb1 = n_top_k;
    }

    std::vector<int32_t> flat_tok;
    std::vector<int32_t> flat_i11;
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
                if (non_selected_counts) {
                    local_non_sel[(size_t) ex] += 1u;
                }
                continue;
            }
            flat_tok.push_back((int32_t) t);
            flat_i11.push_back((int32_t) (rk % src1_ne1));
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

    const int64_t n_sel = (int64_t) flat_tok.size();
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
            const int64_t tok = flat_tok[(size_t) i];
            const int64_t i11 = flat_i11[(size_t) i];
            std::memcpy(
                gathered_out.data() + (size_t) i * (size_t) K,
                src1_ptr + i11 * src1_nb1_f + tok * src1_nb2_f,
                (size_t) K * sizeof(float));
        }
        commit_non_sel();
        if (g_syrk_t.on) {
            std::lock_guard<std::mutex> lk(g_syrk_t.mu);
            ++g_syrk_t.hd_gather_calls;
            g_syrk_t.hd_gather_total += (uint64_t) (n_tok * n_top_k);
            g_syrk_t.hd_gather_sel   += (uint64_t) n_sel;
            g_syrk_t.hd_gather_sec   += gck.lap_delta();
        }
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
    StreamGuard sguard{ nullptr, stream_cal, nullptr };
    int32_t * d_ptok = ds->d_ids_scratch;
    int32_t * d_pi11 = ds->d_ids_scratch + alloc_rows;

    for (int64_t off = 0; off < n_sel; off += alloc_rows) {
        const int64_t chunk = std::min<int64_t>(alloc_rows, n_sel - off);
        if (!cu_ok(cudaMemcpy(d_ptok, flat_tok.data() + off, (size_t) chunk * sizeof(int32_t), cudaMemcpyHostToDevice), "H2D gather ptok") ||
            !cu_ok(cudaMemcpy(d_pi11, flat_i11.data() + off, (size_t) chunk * sizeof(int32_t), cudaMemcpyHostToDevice), "H2D gather pi11")) {
            return false;
        }
        k_amp_gather_rows<<<(unsigned) chunk, 256, 0, stream_cal>>>(
            src1_ptr, d_ptok, d_pi11, K, src1_nb1_f, src1_nb2_f, chunk, ds->d_x_scratch);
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
