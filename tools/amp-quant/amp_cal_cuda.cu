#include "amp_cal_cuda.h"

#ifdef GGML_USE_CUDA

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstdio>
#include <cstring>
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
        float * __restrict__ d_diag,
        uint32_t * __restrict__ d_counts) {
    const int64_t item = (int64_t) blockIdx.x;
    if (item >= n_tok * n_top_k) return;
    const int64_t tok = item / n_top_k;
    const int64_t rk  = item % n_top_k;

    const int32_t ex = ids[tok * ids_nb1_i + rk];
    if (ex < 0 || ex >= n_experts) return;

    if (threadIdx.x == 0) {
        atomicAdd(&d_counts[ex], 1u);
    }

    const int64_t i11 = rk % src1_ne1;
    const float * x = src1 + i11 * src1_nb1_f + tok * src1_nb2_f;
    float * dst = d_diag + (int64_t) ex * K;

    for (int64_t k = (int64_t) threadIdx.x; k < K; k += (int64_t) blockDim.x) {
        const float v = x[k];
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

static constexpr int64_t AMP_CAL_HOST_ACC_MIN_ELEMS = 65536;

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


// AMP_CAL_TIMERS=1: phase split of accumulate_syrk_upper (diagnostic only). Phases: 0 H2D of X, 1 cublas syrk/gemm (device sync'd), 2 D2H tile, 3 host fp64 add.
struct SyrkPhaseTimers {
    double sec[5] = {}; uint64_t calls = 0; double verr = 0.0; uint64_t nver = 0; double verr_k3 = 0.0; bool on = std::getenv("AMP_CAL_TIMERS") != nullptr;
    ~SyrkPhaseTimers() {
        if (nver) std::printf("[amp-cal-verify] tiny-K Gram check vs host fp64 over %llu calls: max |tile - ref| / max|ref| = %.3g\n", (unsigned long long) nver, verr);
        if (!on || calls == 0) return;
        std::printf("[amp-cal-timers] syrk phases over %llu calls: pre-wait(queued GPU work) %.1f s | H2D %.1f s | cublas(syrk/gemm only) %.1f s | D2H %.1f s | host-add %.1f s\n",
                    (unsigned long long) calls, sec[4], sec[0], sec[1], sec[2], sec[3]);
    }
};
static SyrkPhaseTimers g_syrk_t;
struct PhaseClock {
    std::chrono::steady_clock::time_point t = std::chrono::steady_clock::now();
    void lap(int ph) { if (!g_syrk_t.on) return; auto n = std::chrono::steady_clock::now(); g_syrk_t.sec[ph] += std::chrono::duration<double>(n - t).count(); t = n; }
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

bool AmpCalCudaCtx::ensure_x_scratch(DevState & ds, size_t n_floats) {
    if (n_floats <= ds.d_x_cap) return true;
    if (ds.d_x_scratch) { cudaFree(ds.d_x_scratch); ds.d_x_scratch = nullptr; ds.d_x_cap = 0; }
    if (!cu_ok(cudaMalloc(&ds.d_x_scratch, n_floats * sizeof(float)), "malloc d_x_scratch")) return false;
    ds.d_x_cap = n_floats;
    return true;
}

bool AmpCalCudaCtx::ensure_tile_scratch(DevState & ds, size_t n_floats) {
    if (n_floats > ds.d_tile_cap) {
        if (ds.d_tile) { cudaFree(ds.d_tile); ds.d_tile = nullptr; ds.d_tile_cap = 0; }
        if (!cu_ok(cudaMalloc(&ds.d_tile, n_floats * sizeof(float)), "malloc d_tile")) return false;
        ds.d_tile_cap = n_floats;
    }
    if (n_floats > h_tile_cap_) {
        if (h_tile_pinned_) { cudaFreeHost(h_tile_pinned_); h_tile_pinned_ = nullptr; h_tile_cap_ = 0; }
        if (!cu_ok(cudaMallocHost(&h_tile_pinned_, n_floats * sizeof(float)), "mallocHost h_tile_pinned")) return false;
        h_tile_cap_ = n_floats;
    }
    return true;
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
        if (!cu_ok(cudaMalloc(&ds.d_moe_diag, need_d * sizeof(float)), "malloc d_moe_diag")) return false;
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

    PhaseClock pc; ++g_syrk_t.calls;
    if (g_syrk_t.on) { cudaDeviceSynchronize(); pc.lap(4); }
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
    if (!ensure_tile_scratch(*ds, (size_t) T * (size_t) T)) return false;

    const float alpha = 1.0f;
    const float beta  = 0.0f;

    auto triu_row_off = [&](int64_t r) -> size_t {
        return (size_t) r * (size_t) K - (size_t) r * (size_t) (r - 1) / 2u;
    };

    for (int64_t r0 = 0; r0 < K; r0 += T) {
        const int64_t mr = std::min<int64_t>(T, K - r0);

        if (!cb_ok(amp_gram_lower(handle, (int) mr, (int) N_tok, d_X + r0, (int) eff_lda, ds->d_tile, (int) mr, beta), "amp_gram_lower diag")) {
            return false;
        }
        if (g_syrk_t.on) { cudaDeviceSynchronize(); }
        pc.lap(1);
        const size_t diag_bytes = (size_t) mr * (size_t) mr * sizeof(float);
        if (!cu_ok(cudaMemcpy(h_tile_pinned_, ds->d_tile, diag_bytes, cudaMemcpyDeviceToHost), "D2H diag tile")) {
            return false;
        }
        pc.lap(2);
        if (K <= 16 && mr == K && std::getenv("AMP_CAL_VERIFY")) {   // diagnostic: host fp64 reference Gram of the same device input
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
        }
        const int diag_nt = host_acc_threads(mr * (mr + 1) / 2, mr);
        run_parallel_host(diag_nt, [&](int tid, int nt) {
            const int64_t dr_beg = tri_row_bound(tid, nt, mr);
            const int64_t dr_end = tri_row_bound(tid + 1, nt, mr);
            for (int64_t dr = dr_beg; dr < dr_end; ++dr) {
                const int64_t r = r0 + dr;
                double * dst_row = H_triu_acc_f64 + triu_row_off(r);
                const float * src_col = h_tile_pinned_ + (size_t) dr * (size_t) mr + (size_t) dr;
                const int64_t len = mr - dr;
                if (diag_acc_f64) {
                    diag_acc_f64[r] += (double) src_col[0];
                }
                for (int64_t k = 0; k < len; ++k) {
                    dst_row[k] += (double) src_col[k];
                }
            }
        });
        pc.lap(3);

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
            if (g_syrk_t.on) { cudaDeviceSynchronize(); }
            pc.lap(1);
            const size_t off_bytes = (size_t) mr * (size_t) mc * sizeof(float);
            if (!cu_ok(cudaMemcpy(h_tile_pinned_, ds->d_tile, off_bytes, cudaMemcpyDeviceToHost), "D2H offdiag tile")) {
                return false;
            }
            pc.lap(2);
            const int off_nt = host_acc_threads(mr * mc, mr);
            run_parallel_host(off_nt, [&](int tid, int nt) {
                const int64_t dr_beg = (mr * tid) / nt;
                const int64_t dr_end = (mr * (tid + 1)) / nt;
                for (int64_t dr = dr_beg; dr < dr_end; ++dr) {
                    const int64_t r = r0 + dr;
                    double * dst = H_triu_acc_f64 + triu_row_off(r) + (size_t) (c0 - r);
                    const float * src = h_tile_pinned_ + (size_t) dr * (size_t) mc;
                    for (int64_t dc = 0; dc < mc; ++dc) {
                        dst[dc] += (double) src[dc];
                    }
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

    if (!cu_ok(cudaMemset(ds->d_moe_diag, 0, (size_t) n_experts * (size_t) K * sizeof(float)), "memset d_moe_diag") ||
        !cu_ok(cudaMemset(ds->d_moe_cnt, 0, (size_t) n_experts * sizeof(uint32_t)), "memset d_moe_cnt")) {
        return false;
    }

    const int64_t n_items = n_tok * n_top_k;
    k_amp_moe_diag_acc<<<(unsigned) n_items, 256>>>(
        d_src1, d_ids, K, src1_ne1, eff_nb1_f, eff_nb2_f,
        n_top_k, n_tok, eff_ids_nb1, n_experts,
        ds->d_moe_diag, ds->d_moe_cnt);
    if (!cu_ok(cudaGetLastError(), "k_amp_moe_diag_acc launch")) return false;

    std::vector<float> h_diag((size_t) n_experts * (size_t) K);
    std::vector<uint32_t> h_cnt((size_t) n_experts);
    if (!cu_ok(cudaMemcpy(h_diag.data(), ds->d_moe_diag, h_diag.size() * sizeof(float), cudaMemcpyDeviceToHost), "D2H moe diag") ||
        !cu_ok(cudaMemcpy(h_cnt.data(), ds->d_moe_cnt, h_cnt.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost), "D2H moe cnt")) {
        return false;
    }

    for (int64_t e = 0; e < n_experts; ++e) {
        counts_acc[e] += (uint64_t) h_cnt[(size_t) e];
        if (h_cnt[(size_t) e] == 0) continue;
        double * dst = diag_acc_f64 + (size_t) e * (size_t) K;
        const float * src = h_diag.data() + (size_t) e * (size_t) K;
        for (int64_t k = 0; k < K; ++k) {
            dst[k] += (double) src[k];
        }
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

    DevState * ds = get_or_create_dev(dev_id);
    if (!ds) return false;
    CudaDeviceGuard guard(dev_id);
    if (!guard.active) return false;

    if (!ensure_x_scratch(*ds, (size_t) total_pairs * (size_t) K)) return false;

    if (src1_is_dev) {
        if (!ensure_ids_scratch(*ds, (size_t) total_pairs * 2u)) return false;
        int32_t * d_ptok = ds->d_ids_scratch;
        int32_t * d_pi11 = ds->d_ids_scratch + total_pairs;
        if (!cu_ok(cudaMemcpy(d_ptok, flat_tok.data(), (size_t) total_pairs * sizeof(int32_t), cudaMemcpyHostToDevice), "H2D ptok") ||
            !cu_ok(cudaMemcpy(d_pi11, flat_i11.data(), (size_t) total_pairs * sizeof(int32_t), cudaMemcpyHostToDevice), "H2D pi11")) {
            return false;
        }
        k_amp_gather_rows<<<(unsigned) total_pairs, 256>>>(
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

    const size_t n_tri = (size_t) K * (size_t) (K + 1) / 2u;
    if (!ensure_tile_scratch(*ds, (size_t) K * (size_t) K)) return false;
    auto handle = reinterpret_cast<cublasHandle_t>(ds->cublas_handle);
    const float alpha = 1.0f;
    const float beta  = 0.0f;

    for (int64_t e = 0; e < n_experts; ++e) {
        const int64_t n_e = exp_off[(size_t) e + 1u] - exp_off[(size_t) e];
        if (n_e <= 0) continue;
        counts_acc[e] += (uint64_t) n_e;

        const float * d_Xe = ds->d_x_scratch + (size_t) exp_off[(size_t) e] * (size_t) K;
        if (!cb_ok(amp_gram_lower(handle, (int) K, (int) n_e, d_Xe, (int) K, ds->d_tile, (int) K, beta), "amp_gram_lower moe expert")) {
            return false;
        }
        if (!cu_ok(cudaMemcpy(h_tile_pinned_, ds->d_tile, (size_t) K * (size_t) K * sizeof(float), cudaMemcpyDeviceToHost), "D2H moe expert")) {
            return false;
        }

        double * e_dst = expert_triu_acc_f64 + (size_t) e * n_tri;
        const int nt = host_acc_threads((int64_t) n_tri, K);
        run_parallel_host(nt, [&](int tid, int nthreads) {
            const int64_t r0 = tri_row_bound(tid, nthreads, K);
            const int64_t r1 = tri_row_bound(tid + 1, nthreads, K);
            // Offset in upper triangle for row r0: r0*K - r0*(r0-1)/2
            size_t pos = (r0 > 0) ? ((size_t) r0 * (size_t) K - (size_t) r0 * (size_t) (r0 - 1) / 2u) : 0u;
            for (int64_t r = r0; r < r1; ++r) {
                const float * src_col = h_tile_pinned_ + (size_t) r * (size_t) K + (size_t) r;
                const int64_t len = K - r;
                for (int64_t k = 0; k < len; ++k) {
                    const double v = (double) src_col[k];
                    e_dst[pos + (size_t) k] += v;
                    pooled_triu_acc_f64[pos + (size_t) k] += v;
                }
                pos += (size_t) len;
            }
        });
    }

    return true;
}

} // namespace amp

#endif // GGML_USE_CUDA
