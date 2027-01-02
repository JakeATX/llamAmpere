#include "ai4_v3_encode.h"
#include "ait5v_encode.h"
#include "aitvl_encode.h"
#include "aif25-survivor.h"

#include "ggml-ai4-decode.h"
#include "ggml-aif25v3.h"
#include "ggml-aif35v3.h"
#include "../../ggml/src/ggml-ai65nl-lut.inc"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#ifdef AMP_HAVE_CUSOLVER
#include <cusolverDn.h>
#endif

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#define V3_CU_CHECK(x) do { \
    cudaError_t e_ = (x); \
    if (e_ != cudaSuccess) { \
        fprintf(stderr, "[ai4-v3-encode] CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); \
        return (e_ == cudaErrorMemoryAllocation) ? -10 : -1; \
    } \
} while (0)

#define V3_CUBLAS_CHECK(x) do { \
    cublasStatus_t s_ = (x); \
    if (s_ != CUBLAS_STATUS_SUCCESS) { \
        fprintf(stderr, "[ai4-v3-encode] cuBLAS error %d at %s:%d\n", (int) s_, __FILE__, __LINE__); \
        return -2; \
    } \
} while (0)

enum V3WsSlot {
    WS_W = 0, WS_Y, WS_W_ORIG, WS_PIS_INV, WS_ROW_W,
    WS_U, WS_G01, WS_S_ALL, WS_GSUB8, WS_GSUB16, WS_GSUB32,
    WS_UTILE8, WS_UTILE8_BLK16, WS_UTILE8_SUB8,
    WS_DTILE8, WS_DTILE8_BLK16, WS_DTILE8_SUB8,
    WS_GPAIR2, WS_DPAIR2, WS_GSCALAR1, WS_DSCALAR1,
    WS_ERR, WS_QF, WS_DROW,
    WS_YSPAN_SAVE, WS_YEFF_SPAN, WS_QEFF_SPAN, WS_BEST_QF,
    WS_QBEST, WS_QCAND, WS_EBEST, WS_GBEST, WS_ECAND, WS_GCAND, WS_SG, WS_Z,
    WS_SQ_SPAN, WS_SY_SPAN,
    WS_REUSE, WS_PASS2_SKIP, WS_NEXT_ROW, WS_SEAM_BUF, WS_SB_META, WS_INV_LAM_ARR, WS_MM_ACTIVE_SP,
    WS_AITK_MSCR, WS_AITK_ADJ, WS_AITK_QPACK,
    WS_CUR_DU, WS_INIT_DU, WS_BEST_DU, WS_CUR_J, WS_BEST_J,
    WS_W10BEST, WS_W10CAND, WS_BEST_W10,
    WS_WDBEST, WS_WDCAND, WS_BEST_WD,
    WS_DST, WS_ARG, WS_TIMERS_CNT,
    WS_TS_P, WS_TS_UO, WS_TS_E, WS_TS_D,
    WS_COUNT
};

struct V3BufSlot {
    void * ptr = nullptr;
    size_t cap = 0;
};

struct alignas(16) aif25_edges {
    uint32_t pairs[4];
};

struct V3SpanMeta {
    const float * G_sub;
    const float * U_tile8;
    const float * D_tile8;
    int           sbw;
    int           pad0;
};

struct V3ThreadDeviceCache {
    int            dev = -1;
    cublasHandle_t cublas = nullptr;
#ifdef AMP_HAVE_CUSOLVER
    cusolverDnHandle_t cusolver = nullptr;
    int *          d_potrf_info = nullptr;
    double *       d_potrf_work = nullptr;
    size_t         d_potrf_work_cap = 0;
    double *       d_blk_in = nullptr;
    size_t         d_blk_in_cap = 0;
    double *       d_blk_gram = nullptr;
    size_t         d_blk_gram_cap = 0;
    double *       d_S_buf = nullptr;
    size_t         d_S_buf_cap = 0;
    float *        d_U_f32 = nullptr;
    size_t         d_U_f32_cap = 0;
#endif
    double *       d_A = nullptr;
    size_t         d_A_cap = 0;
    double *       d_G = nullptr;
    size_t         d_G_cap = 0;
    cudaEvent_t    ev0 = nullptr;
    cudaEvent_t    ev1 = nullptr;
    cudaEvent_t    tev0 = nullptr;
    cudaEvent_t    tev1 = nullptr;
    aif25_edges *  d_edges = nullptr;
    aif25_edges *  d_aif35_edges = nullptr;
    V3BufSlot      slots[WS_COUNT] = {};

    void release_unpinned(const bool * pinned) {
        int prev_dev = -1;
        const cudaError_t err = cudaGetDevice(&prev_dev);
        if (err == cudaErrorCudartUnloading) return;
        const bool have_prev = (err == cudaSuccess);
        if (dev != -1 && (!have_prev || prev_dev != dev)) {
            (void) cudaSetDevice(dev);
        }
        (void) cudaStreamSynchronize(0);
        for (int i = 0; i < WS_COUNT; ++i) {
            if ((!pinned || !pinned[i]) && slots[i].ptr) {
                cudaFree(slots[i].ptr);
                slots[i].ptr = nullptr;
                slots[i].cap = 0;
            }
        }
        if (have_prev && dev != -1 && prev_dev != dev) {
            (void) cudaSetDevice(prev_dev);
        }
    }

    void release() {
        bool any_slot = false;
        for (int i = 0; i < WS_COUNT; ++i) {
            if (slots[i].ptr) { any_slot = true; break; }
        }
        if (dev == -1 && !cublas && !d_A && !d_G && !ev0 && !ev1 && !tev0 && !tev1 && !d_edges && !d_aif35_edges && !any_slot) return;
        int prev_dev = -1;
        const cudaError_t err = cudaGetDevice(&prev_dev);
        if (err == cudaErrorCudartUnloading) {
            cublas = nullptr;
#ifdef AMP_HAVE_CUSOLVER
            cusolver = nullptr;
            d_potrf_info = nullptr;
            d_potrf_work = nullptr; d_potrf_work_cap = 0;
            d_blk_in = nullptr; d_blk_in_cap = 0;
            d_blk_gram = nullptr; d_blk_gram_cap = 0;
            d_S_buf = nullptr; d_S_buf_cap = 0;
            d_U_f32 = nullptr; d_U_f32_cap = 0;
#endif
            d_A = nullptr; d_A_cap = 0;
            d_G = nullptr; d_G_cap = 0;
            ev0 = ev1 = tev0 = tev1 = nullptr;
            d_edges = nullptr;
            d_aif35_edges = nullptr;
            for (int i = 0; i < WS_COUNT; ++i) { slots[i].ptr = nullptr; slots[i].cap = 0; }
            dev = -1;
            return;
        }
        const bool have_prev = (err == cudaSuccess);
        if (dev != -1 && (!have_prev || prev_dev != dev)) {
            (void) cudaSetDevice(dev);
        }
        if (ev0) { cudaEventDestroy(ev0); ev0 = nullptr; }
        if (ev1) { cudaEventDestroy(ev1); ev1 = nullptr; }
        if (tev0) { cudaEventDestroy(tev0); tev0 = nullptr; }
        if (tev1) { cudaEventDestroy(tev1); tev1 = nullptr; }
        if (d_edges) { cudaFree(d_edges); d_edges = nullptr; }
        if (d_aif35_edges) { cudaFree(d_aif35_edges); d_aif35_edges = nullptr; }
#ifdef AMP_HAVE_CUSOLVER
        if (d_potrf_info) { cudaFree(d_potrf_info); d_potrf_info = nullptr; }
        if (d_potrf_work) { cudaFree(d_potrf_work); d_potrf_work = nullptr; d_potrf_work_cap = 0; }
        if (d_blk_in) { cudaFree(d_blk_in); d_blk_in = nullptr; d_blk_in_cap = 0; }
        if (d_blk_gram) { cudaFree(d_blk_gram); d_blk_gram = nullptr; d_blk_gram_cap = 0; }
        if (d_S_buf) { cudaFree(d_S_buf); d_S_buf = nullptr; d_S_buf_cap = 0; }
        if (d_U_f32) { cudaFree(d_U_f32); d_U_f32 = nullptr; d_U_f32_cap = 0; }
        if (cusolver) { cusolverDnDestroy(cusolver); cusolver = nullptr; }
#endif
        if (cublas) { cublasDestroy(cublas); cublas = nullptr; }
        if (d_A) { cudaFree(d_A); d_A = nullptr; d_A_cap = 0; }
        if (d_G) { cudaFree(d_G); d_G = nullptr; d_G_cap = 0; }
        for (int i = 0; i < WS_COUNT; ++i) {
            if (slots[i].ptr) {
                cudaFree(slots[i].ptr);
                slots[i].ptr = nullptr;
                slots[i].cap = 0;
            }
        }
        if (have_prev && dev != -1 && prev_dev != dev) {
            (void) cudaSetDevice(prev_dev);
        }
        dev = -1;
    }

    ~V3ThreadDeviceCache() {
        release();
    }
};

static V3ThreadDeviceCache & v3_raw_thread_cache() {
    static thread_local V3ThreadDeviceCache c;
    return c;
}

static V3ThreadDeviceCache & v3_get_thread_device_cache() {
    V3ThreadDeviceCache & c = v3_raw_thread_cache();
    int cur_dev = 0;
    if (cudaGetDevice(&cur_dev) != cudaSuccess) {
        return c;
    }
    if (c.dev != -1 && c.dev != cur_dev) {
        c.release();
        c.dev = cur_dev;
    }
    if (!c.cublas) {
        if (cublasCreate(&c.cublas) == CUBLAS_STATUS_SUCCESS) {
            c.dev = cur_dev;
        } else {
            c.cublas = nullptr;
        }
    }
    return c;
}

void ai4_v3_cuda_release_thread_cache() {
    v3_raw_thread_cache().release();
}

static std::atomic<int> g_v3_test_fail_ldlq_after{0};

void ai4_v3_cuda_set_test_fail_next_ldlq(int fail_after_n) {
    g_v3_test_fail_ldlq_after.store(std::max(0, fail_after_n), std::memory_order_release);
}

static inline bool ai4_v3_timers_enabled() {
    const char * e = std::getenv("AI4_V3_TIMERS");
    return e && e[0] == '1' && e[1] == '\0';
}

static inline bool ai4_v3_span_batch_enabled() {
    const char * e = std::getenv("AI4_V3_SPAN_BATCH");
    return !(e && std::strcmp(e, "0") == 0);
}

static inline bool ai4_v3_aif35_edges_enabled() {
    const char * e = std::getenv("AI4_V3_AIF35_EDGES");
    return !(e && std::strcmp(e, "0") == 0);
}

struct V3GpuScope {
    V3ThreadDeviceCache & cache;
    bool                  pinned[WS_COUNT] = {};
    bool                  need_sync_on_exit = false;

    explicit V3GpuScope(V3ThreadDeviceCache & c, const bool * parent_pinned = nullptr) : cache(c) {
        if (parent_pinned) {
            for (int i = 0; i < WS_COUNT; ++i) pinned[i] = parent_pinned[i];
        }
    }

    template <typename T>
    cudaError_t alloc(V3WsSlot slot, T ** ptr_out, size_t bytes) {
        *ptr_out = nullptr;
        if (bytes == 0) bytes = 1;
        V3BufSlot & s = cache.slots[slot];
        if (s.ptr && s.cap >= bytes) {
            pinned[slot] = true;
            *ptr_out = static_cast<T *>(s.ptr);
            return cudaSuccess;
        }
        // Stream safety: ensure prior default-stream work finishes before reallocating a cached slot.
        (void) cudaStreamSynchronize(0);
        if (s.ptr) {
            cudaFree(s.ptr);
            s.ptr = nullptr;
            s.cap = 0;
        }
        void * p = nullptr;
        cudaError_t err = cudaMalloc(&p, bytes);
        if (err == cudaErrorMemoryAllocation) {
            (void) cudaGetLastError();
            cache.release_unpinned(pinned);
            err = cudaMalloc(&p, bytes);
        }
        if (err == cudaSuccess) {
            s.ptr = p;
            s.cap = bytes;
            pinned[slot] = true;
            *ptr_out = static_cast<T *>(p);
        }
        return err;
    }

    cudaError_t ensure_events(cudaEvent_t * ev0_out, cudaEvent_t * ev1_out, bool with_timers, cudaEvent_t * tev0_out, cudaEvent_t * tev1_out) {
        if (!cache.ev0) {
            const cudaError_t e = cudaEventCreate(&cache.ev0);
            if (e != cudaSuccess) return e;
        }
        if (!cache.ev1) {
            const cudaError_t e = cudaEventCreate(&cache.ev1);
            if (e != cudaSuccess) return e;
        }
        *ev0_out = cache.ev0;
        *ev1_out = cache.ev1;
        if (with_timers) {
            if (!cache.tev0) {
                const cudaError_t e = cudaEventCreate(&cache.tev0);
                if (e != cudaSuccess) return e;
            }
            if (!cache.tev1) {
                const cudaError_t e = cudaEventCreate(&cache.tev1);
                if (e != cudaSuccess) return e;
            }
            if (tev0_out) *tev0_out = cache.tev0;
            if (tev1_out) *tev1_out = cache.tev1;
        }
        return cudaSuccess;
    }

    ~V3GpuScope() {
        if (!need_sync_on_exit) return;
        int cur_dev = -1;
        if (cudaGetDevice(&cur_dev) == cudaErrorCudartUnloading) return;
        (void) cudaStreamSynchronize(0);
    }
};

struct V3UploadedPlan {
    float *          d_pis_inv = nullptr;
    float *          d_U = nullptr;
    float *          d_G01 = nullptr;
    float *          d_S_all = nullptr;
    float *          d_Gsub8 = nullptr;
    float *          d_Gsub16 = nullptr;
    float *          d_Gsub32 = nullptr;
    float *          d_Utile8 = nullptr;
    float *          d_Utile8_blk16 = nullptr;
    float *          d_Utile8_sub8 = nullptr;
    ai4_v3_tile_diag diag8;
    ai4_v3_tile_diag diag8_blk16;
    ai4_v3_tile_diag diag8_sub8;
    float *          d_Gpair2 = nullptr;
    float *          d_Dpair2 = nullptr;
    float *          d_Gscalar1 = nullptr;
    float *          d_Dscalar1 = nullptr;
};

// Constant memory tables (0 SMEM cost, broadcast L1 constant cache)
__constant__ static uint32_t c_sign_bits[8] = {
    0x9e3779b9u, 0x7f4a7c15u, 0xf39cc060u, 0x5ced2a1bu,
    0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au
};

__constant__ static uint8_t c_ai65_mag45[45] = {
     1,  3,  5,  7,  8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28,
    30, 32, 34, 36, 38, 40, 42, 44, 47, 49, 51, 54, 56, 59, 61,
    64, 67, 70, 73, 76, 79, 82, 86, 90, 94, 98, 103, 108, 114, 121
};

__constant__ static uint8_t c_ai65_bonus11[11] = {
    4, 11, 19, 27, 35, 43, 55, 62, 75, 88, 105
};

__constant__ static uint8_t c_ai65_nearest256[256] = AI65NL_NEAREST_LUT256_INIT;


static constexpr float V3_IH3_RMS_Q = 7.984359711335656f;

static __device__ __forceinline__ bool dev_sign_neg(int i) {
    return ((c_sign_bits[i >> 5] >> (i & 31)) & 1u) != 0u;
}

static __device__ __forceinline__ uint16_t dev_f32_to_f16_safe(float x) {
    uint16_t h = __half_as_ushort(__float2half_rn(x));
    if ((h & 0x7FFFu) >= 0x7C00u) h = (uint16_t) ((h & 0x8000u) | 0x7BFFu);
    return h;
}

// =================================================================================================
// 0. GPU-Accelerated FP64 Block Reverse Cholesky (100x faster on K=5120 / 17408 via cublasDgemm!)
// =================================================================================================
static inline bool host_sign_neg(int i) {
    static const uint32_t sb[8] = {
        0x9e3779b9u, 0x7f4a7c15u, 0xf39cc060u, 0x5ced2a1bu,
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au
    };
    return ((sb[i >> 5] >> (i & 31)) & 1u) != 0u;
}

static void fwht_f64_host(double * a, int n) {
    for (int h = 1; h < n; h <<= 1) {
        for (int i = 0; i < n; i += (h << 1)) {
            for (int j = 0; j < h; ++j) {
                const double u = a[i + j], v = a[i + j + h];
                a[i + j] = u + v;
                a[i + j + h] = u - v;
            }
        }
    }
}

static bool cholesky_solve_128_f64_host(const double * S, double * B, int64_t m) {
    double L[128 * 128];
    memset(L, 0, sizeof(L));
    for (int i = 0; i < 128; ++i) {
        for (int j = 0; j <= i; ++j) {
            double sum = S[i * 128 + j];
            for (int k = 0; k < j; ++k) sum -= L[i * 128 + k] * L[j * 128 + k];
            if (i == j) {
                if (!(sum > 0.0) || !std::isfinite(sum)) return false;
                L[i * 128 + j] = std::sqrt(sum);
            } else {
                L[i * 128 + j] = sum / L[j * 128 + j];
            }
        }
    }
    double inv_diag[128];
    for (int i = 0; i < 128; ++i) inv_diag[i] = 1.0 / L[i * 128 + i];
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (int64_t c = 0; c < m; ++c) {
        double col[128];
        for (int i = 0; i < 128; ++i) {
            double s = B[(size_t) i * (size_t) m + (size_t) c];
            const double * Li = L + i * 128;
            for (int k = 0; k < i; ++k) s -= Li[k] * col[k];
            col[i] = s * inv_diag[i];
        }
        for (int i = 127; i >= 0; --i) {
            double s = col[i];
            for (int k = i + 1; k < 128; ++k) s -= L[k * 128 + i] * col[k];
            col[i] = s * inv_diag[i];
            B[(size_t) i * (size_t) m + (size_t) c] = col[i];
        }
    }
    return true;
}

static inline bool v3_cholesky_host_fallback_env() {
    const char * e = std::getenv("AMP_CHOLESKY_HOST_FALLBACK");
    return e && (e[0] == '1' || e[0] == 'y' || e[0] == 'Y');
}

#ifdef AMP_HAVE_CUSOLVER
static bool v3_ensure_cusolver(V3ThreadDeviceCache & tcache) {
    if (tcache.cusolver && tcache.d_potrf_info) return true;
    if (!tcache.cusolver) {
        if (cusolverDnCreate(&tcache.cusolver) != CUSOLVER_STATUS_SUCCESS) {
            tcache.cusolver = nullptr;
            return false;
        }
    }
    if (!tcache.d_potrf_info) {
        if (cudaMalloc(&tcache.d_potrf_info, sizeof(int)) != cudaSuccess) {
            tcache.d_potrf_info = nullptr;
            return false;
        }
    }
    return true;
}

static __global__ void k_v3_check_chol_diag_f64(
        const double * __restrict__ d_L, int64_t N, int * __restrict__ d_bad) {
    const int64_t i = (int64_t) blockIdx.x * (int64_t) blockDim.x + (int64_t) threadIdx.x;
    if (i < N) {
        const double d = d_L[(size_t) i * (size_t) N + (size_t) i];
        if (!isfinite(d) || !(d > 0.0)) atomicExch(d_bad, 1);
    }
}

static __global__ void k_v3_reverse_sym_inplace_f64(double * __restrict__ A, int64_t N) {
    const int64_t i = (int64_t) blockIdx.x;
    const int64_t half = N >> 1;
    if (i < half) {
        const int64_t ri = N - 1 - i;
        double * row0 = A + (size_t) i * (size_t) N;
        double * row1 = A + (size_t) ri * (size_t) N;
        for (int64_t j = (int64_t) threadIdx.x; j < N; j += (int64_t) blockDim.x) {
            const int64_t rj = N - 1 - j;
            const double v0 = row0[j];
            const double v1 = row1[rj];
            row0[j]  = v1;
            row1[rj] = v0;
        }
    } else if ((N & 1) != 0 && i == half) {
        double * row = A + (size_t) i * (size_t) N;
        for (int64_t j = (int64_t) threadIdx.x; j < half; j += (int64_t) blockDim.x) {
            const int64_t rj = N - 1 - j;
            const double v0 = row[j];
            const double v1 = row[rj];
            row[j]  = v1;
            row[rj] = v0;
        }
    }
}

static __global__ void k_v3_copy_lower_block_f64(
        const double * __restrict__ d_L, int64_t N, int64_t q0, int64_t w,
        double * __restrict__ d_out) {
    const int64_t c = (int64_t) blockIdx.x;
    if (c >= w) return;
    const double * src = d_L + (size_t) (q0 + c) * (size_t) N + (size_t) q0;
    double * dst = d_out + (size_t) c * (size_t) w;
    for (int64_t r = (int64_t) threadIdx.x; r < w; r += (int64_t) blockDim.x) {
        dst[r] = (r >= c) ? src[r] : 0.0;
    }
}

static __global__ void k_v3_unrev_block_f64(
        const double * __restrict__ d_gram, int64_t w,
        double * __restrict__ d_dst) {
    const int64_t r = (int64_t) blockIdx.x;
    if (r >= w) return;
    const int64_t rr = w - 1 - r;
    const double * src = d_gram + (size_t) rr * (size_t) w;
    double * dst = d_dst + (size_t) r * (size_t) w;
    for (int64_t c = (int64_t) threadIdx.x; c < w; c += (int64_t) blockDim.x) {
        dst[c] = src[w - 1 - c];
    }
}

static __global__ void k_v3_unpack_u_rev_to_f32(
        const double * __restrict__ d_L, float * __restrict__ d_U,
        int64_t N, int64_t blk_w) {
    const int64_t bx = (int64_t) blockIdx.x;
    const int64_t by = (int64_t) blockIdx.y;
    const int64_t j_tile0 = bx * 32;
    const int64_t i_tile0 = by * 32;
    const int64_t tx = (int64_t) threadIdx.x;
    const int64_t ty = (int64_t) threadIdx.y;

    const int64_t j_max = min(N - 1, j_tile0 + 31);
    const int64_t max_r0_in_tile = (j_max / blk_w) * blk_w;

    // Fast path for tiles strictly below diagonal and below all active upper block boundaries.
    if (i_tile0 > j_max && i_tile0 >= max_r0_in_tile) {
        const int64_t i = i_tile0 + ty;
        const int64_t j = j_tile0 + tx;
        if (i < N && j < N) d_U[(size_t) i * (size_t) N + (size_t) j] = 0.0f;
        return;
    }

    __shared__ float smem[32][33];
    // Coalesced column-major read from reversed L: tx indexes i_rev (contiguous in column-major d_L).
    const int64_t i_rev = N - 1 - (i_tile0 + 31) + tx;
    const int64_t j_rev = N - 1 - (j_tile0 + 31) + ty;
    const int64_t i_src = N - 1 - i_rev;
    const int64_t j_src = N - 1 - j_rev;
    float v = 0.0f;
    if (i_src >= 0 && i_src < N && j_src >= 0 && j_src < N) {
        const int64_t r0_j = (j_src / blk_w) * blk_w;
        if (i_src < r0_j) {
            v = (float) d_L[(size_t) i_rev + (size_t) j_rev * (size_t) N];
        }
    }
    smem[31 - tx][31 - ty] = v;
    __syncthreads();

    const int64_t i_dst = i_tile0 + ty;
    const int64_t j_dst = j_tile0 + tx;
    if (i_dst < N && j_dst < N) {
        d_U[(size_t) i_dst * (size_t) N + (size_t) j_dst] = (i_dst == j_dst) ? 1.0f : smem[ty][tx];
    }
}

static bool v3_reserve_buf_vram_safe(void ** ptr, size_t * cap, size_t need_bytes, size_t headroom_bytes) {
    if (need_bytes <= *cap) return true;
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) return false;
    const size_t grow = need_bytes > *cap ? (need_bytes - *cap) : 0;
    if (free_b < need_bytes + headroom_bytes && free_b < grow + headroom_bytes) return false;
    if (*ptr) { cudaFree(*ptr); *ptr = nullptr; *cap = 0; }
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess || free_b < need_bytes + headroom_bytes) return false;
    if (cudaMalloc(ptr, need_bytes) != cudaSuccess) { *ptr = nullptr; *cap = 0; return false; }
    *cap = need_bytes;
    return true;
}

// GPU-resident exact FP64 reverse block-Cholesky via single-call cusolverDnDpotrf + cublasDtrsm.
// Returns 1 on success, 0 if matrix is not SPD (caller falls back to exact block-ridge retry loop),
// or -1 on insufficient VRAM / CUDA / cuSOLVER error (caller falls back to legacy blocked loop).
static int v3_reverse_block_chol_gpu_f64(
        V3ThreadDeviceCache & tcache,
        const double * A_host,
        int64_t N,
        int64_t blk_w,
        bool want_S512,
        float * U_f32_host,
        std::vector<double> & S_blk_host,
        double * S512_host) {
    if (N <= 0 || blk_w <= 0 || N > INT32_MAX) return -1;
    if (!tcache.cublas || !v3_ensure_cusolver(tcache)) return -1;

    size_t init_free_b = 0, init_total_b = 0;
    if (cudaMemGetInfo(&init_free_b, &init_total_b) != cudaSuccess || init_total_b == 0) return -1;
    // Scale VRAM headroom and retained workspace dynamically across 24-96 GB GPUs (RTX 3090/L4/A100/RTX PRO 6000).
    const size_t kHeadroom = std::min<size_t>(512ULL << 20, std::max<size_t>(64ULL << 20, init_total_b / 16u));
    const size_t kMaxKeep  = std::max<size_t>(256ULL << 20, init_total_b / 32u);
    const size_t need_A = (size_t) N * (size_t) N * sizeof(double);
    const size_t need_U = (size_t) N * (size_t) N * sizeof(float);
    const int64_t nblk = (N + blk_w - 1) / blk_w;
    size_t s_total_elems = 0;
    for (int64_t bk = 0; bk < nblk; ++bk) {
        const int64_t nr = std::min<int64_t>(blk_w, N - bk * blk_w);
        s_total_elems += (size_t) nr * (size_t) nr;
    }
    const size_t max_w = (size_t) (want_S512 ? std::max<int64_t>(blk_w, 512) : blk_w);
    const size_t need_blk = max_w * max_w * sizeof(double);
    const size_t need_S = s_total_elems * sizeof(double);
    const size_t need_S512 = want_S512 ? ((size_t) N * 512u * sizeof(double)) : 0u;
    const size_t need_S_buf = std::max(need_S, need_S512);

    int lwork = 0;
    if (!v3_reserve_buf_vram_safe((void **) &tcache.d_A, &tcache.d_A_cap, need_A, kHeadroom)) return -1;
    if (cusolverDnDpotrf_bufferSize(tcache.cusolver, CUBLAS_FILL_MODE_LOWER, (int) N, tcache.d_A, (int) N, &lwork) != CUSOLVER_STATUS_SUCCESS || lwork < 0) {
        return -1;
    }
    const size_t need_work = (size_t) std::max<int>(1, lwork) * sizeof(double);

    auto cleanup_oversized = [&]() {
        if (tcache.d_potrf_work_cap > kMaxKeep && tcache.d_potrf_work) {
            cudaFree(tcache.d_potrf_work); tcache.d_potrf_work = nullptr; tcache.d_potrf_work_cap = 0;
        }
        if (tcache.d_U_f32_cap > kMaxKeep && tcache.d_U_f32) {
            cudaFree(tcache.d_U_f32); tcache.d_U_f32 = nullptr; tcache.d_U_f32_cap = 0;
        }
        if (tcache.d_S_buf_cap > kMaxKeep && tcache.d_S_buf) {
            cudaFree(tcache.d_S_buf); tcache.d_S_buf = nullptr; tcache.d_S_buf_cap = 0;
        }
        if (tcache.d_blk_in_cap > kMaxKeep && tcache.d_blk_in) {
            cudaFree(tcache.d_blk_in); tcache.d_blk_in = nullptr; tcache.d_blk_in_cap = 0;
        }
        if (tcache.d_blk_gram_cap > kMaxKeep && tcache.d_blk_gram) {
            cudaFree(tcache.d_blk_gram); tcache.d_blk_gram = nullptr; tcache.d_blk_gram_cap = 0;
        }
    };

    if (!v3_reserve_buf_vram_safe((void **) &tcache.d_potrf_work, &tcache.d_potrf_work_cap, need_work, kHeadroom) ||
        !v3_reserve_buf_vram_safe((void **) &tcache.d_blk_in,     &tcache.d_blk_in_cap,     need_blk,  kHeadroom) ||
        !v3_reserve_buf_vram_safe((void **) &tcache.d_blk_gram,   &tcache.d_blk_gram_cap,   need_blk,  kHeadroom) ||
        !v3_reserve_buf_vram_safe((void **) &tcache.d_S_buf,      &tcache.d_S_buf_cap,      need_S_buf, kHeadroom) ||
        !v3_reserve_buf_vram_safe((void **) &tcache.d_U_f32,      &tcache.d_U_f32_cap,      need_U,    kHeadroom)) {
        cleanup_oversized();
        return -1;
    }

    int rc = 1;
    do {
        if (cudaMemcpy(tcache.d_A, A_host, need_A, cudaMemcpyHostToDevice) != cudaSuccess) { rc = -1; break; }
        const int rev_blocks = (int) ((N + 1) / 2);
        k_v3_reverse_sym_inplace_f64<<<rev_blocks, 256>>>(tcache.d_A, N);
        if (cudaGetLastError() != cudaSuccess) { rc = -1; break; }

        if (cusolverDnDpotrf(
                tcache.cusolver, CUBLAS_FILL_MODE_LOWER, (int) N,
                tcache.d_A, (int) N, tcache.d_potrf_work, lwork, tcache.d_potrf_info) != CUSOLVER_STATUS_SUCCESS) {
            rc = -1; break;
        }
        int dev_info = 0;
        if (cudaMemcpy(&dev_info, tcache.d_potrf_info, sizeof(int), cudaMemcpyDeviceToHost) != cudaSuccess) { rc = -1; break; }
        if (dev_info < 0) { rc = -1; break; }
        if (dev_info > 0) { rc = 0; break; } // Non-SPD: fall back to exact block-ridge retry loop

        // Guard against CUDA 12.4 cusolverDnDpotrf returning dev_info==0 with NaN on the final pivot (i == N-1).
        if (cudaMemsetAsync(tcache.d_potrf_info, 0, sizeof(int)) != cudaSuccess) { rc = -1; break; }
        k_v3_check_chol_diag_f64<<<(unsigned int) ((N + 255) / 256), 256>>>(tcache.d_A, N, tcache.d_potrf_info);
        if (cudaGetLastError() != cudaSuccess) { rc = -1; break; }
        int diag_bad = 0;
        if (cudaMemcpy(&diag_bad, tcache.d_potrf_info, sizeof(int), cudaMemcpyDeviceToHost) != cudaSuccess) { rc = -1; break; }
        if (diag_bad != 0) { rc = 0; break; }

        const double one = 1.0, zero = 0.0;
        // 1) Compute optional 512x512 Schur complement blocks BEFORE cublasDtrsm overwrites off-diagonal panels.
        if (want_S512 && S512_host) {
            constexpr int64_t W512 = 512;
            for (int64_t c0 = 0; c0 < N; c0 += W512) {
                const int64_t q0 = N - (c0 + W512);
                k_v3_copy_lower_block_f64<<<(int) W512, 256>>>(tcache.d_A, N, q0, W512, tcache.d_blk_in);
                if (cublasDgemm(tcache.cublas, CUBLAS_OP_N, CUBLAS_OP_T,
                                (int) W512, (int) W512, (int) W512,
                                &one, tcache.d_blk_in, (int) W512,
                                tcache.d_blk_in, (int) W512,
                                &zero, tcache.d_blk_gram, (int) W512) != CUBLAS_STATUS_SUCCESS) {
                    rc = -1; break;
                }
                k_v3_unrev_block_f64<<<(int) W512, 256>>>(tcache.d_blk_gram, W512, tcache.d_S_buf + (size_t) c0 * (size_t) W512);
            }
            if (rc != 1) break;
            if (cudaMemcpy(S512_host, tcache.d_S_buf, need_S512, cudaMemcpyDeviceToHost) != cudaSuccess) { rc = -1; break; }
        }

        // 2) Compute every block Schur complement S_b = L_bb @ L_bb^T (unreversed to row-major).
        size_t s_off = 0;
        for (int64_t bk = 0; bk < nblk; ++bk) {
            const int64_t r0 = bk * blk_w;
            const int64_t nr = std::min<int64_t>(blk_w, N - r0);
            const int64_t q0 = N - (r0 + nr);
            const int nth = (nr <= 128) ? 128 : 256;
            k_v3_copy_lower_block_f64<<<(int) nr, nth>>>(tcache.d_A, N, q0, nr, tcache.d_blk_in);
            if (cublasDgemm(tcache.cublas, CUBLAS_OP_N, CUBLAS_OP_T,
                            (int) nr, (int) nr, (int) nr,
                            &one, tcache.d_blk_in, (int) nr,
                            tcache.d_blk_in, (int) nr,
                            &zero, tcache.d_blk_gram, (int) nr) != CUBLAS_STATUS_SUCCESS) {
                rc = -1; break;
            }
            k_v3_unrev_block_f64<<<(int) nr, nth>>>(tcache.d_blk_gram, nr, tcache.d_S_buf + s_off);
            s_off += (size_t) nr * (size_t) nr;
        }
        if (rc != 1) break;
        S_blk_host.resize(s_total_elems);
        if (cudaMemcpy(S_blk_host.data(), tcache.d_S_buf, need_S, cudaMemcpyDeviceToHost) != cudaSuccess) { rc = -1; break; }

        // 3) GPU-resident TRSM for all off-diagonal strips (disjoint columns, zero host round-trips).
        for (int64_t bk = nblk - 1; bk >= 1; --bk) {
            const int64_t r0 = bk * blk_w;
            const int64_t nr = std::min<int64_t>(blk_w, N - r0);
            const int64_t q0 = N - (r0 + nr);
            const int64_t q1 = q0 + nr;
            if (cublasDtrsm(tcache.cublas, CUBLAS_SIDE_RIGHT, CUBLAS_FILL_MODE_LOWER,
                            CUBLAS_OP_N, CUBLAS_DIAG_NON_UNIT,
                            (int) r0, (int) nr, &one,
                            tcache.d_A + (size_t) q0 * (size_t) N + (size_t) q0, (int) N,
                            tcache.d_A + (size_t) q0 * (size_t) N + (size_t) q1, (int) N) != CUBLAS_STATUS_SUCCESS) {
                rc = -1; break;
            }
        }
        if (rc != 1) break;

        // 4) Unreverse + cast FP64 -> FP32 on GPU with coalesced 32x32 shared-memory transpose, 1 D2H copy.
        dim3 grid((unsigned int) ((N + 31) / 32), (unsigned int) ((N + 31) / 32));
        dim3 block(32, 32);
        k_v3_unpack_u_rev_to_f32<<<grid, block>>>(tcache.d_A, tcache.d_U_f32, N, blk_w);
        if (cudaGetLastError() != cudaSuccess) { rc = -1; break; }
        if (cudaMemcpy(U_f32_host, tcache.d_U_f32, need_U, cudaMemcpyDeviceToHost) != cudaSuccess) { rc = -1; break; }
    } while (0);

    cleanup_oversized();
    return rc;
}
#endif // AMP_HAVE_CUSOLVER

bool ai4_v3_build_hess_plan_gpu_fp64(
        const double * H_orig, int64_t K, int rb, ggml_type type, double damp,
        const float * pis, ai4_v3_hess_plan & plan_out) {
    if (!H_orig || K <= 0 || (rb != 128 && rb != 256) || (K % rb) != 0 || (K % 128) != 0) return false;
    if (K <= 1024) {
        return ai4_v3_build_hess_plan_fp64(H_orig, K, rb, type, damp, pis, plan_out);
    }

    const double norm = (rb == 256) ? (1.0 / 16.0) : (1.0 / std::sqrt(128.0));
    std::vector<double> A((size_t) K * (size_t) K);
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (int64_t i = 0; i < K; ++i) {
        const double pi = pis ? (double) pis[i] : 1.0;
        for (int64_t j = 0; j < K; ++j) {
            const double pj = pis ? (double) pis[j] : 1.0;
            const double hij = 0.5 * (H_orig[(size_t) i * (size_t) K + (size_t) j] +
                                      H_orig[(size_t) j * (size_t) K + (size_t) i]);
            A[(size_t) i * (size_t) K + (size_t) j] = pi * hij * pj;
        }
    }
    double h_diag_ratio;
    const double mean_diag = ai4_v3_input_damp_reference(A.data(), K, K + 1, ggml_is_aitv(type), &h_diag_ratio);
    if (mean_diag < 0.0 || !std::isfinite(damp) || damp < 0.0) return false;
    // Rotate columns & rows in FP64
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (int64_t i = 0; i < K; ++i) {
        double * row = A.data() + (size_t) i * (size_t) K;
        for (int64_t b = 0; b < K; b += rb) {
            for (int j = 0; j < rb; ++j) if (host_sign_neg(j)) row[b + j] = -row[b + j];
            fwht_f64_host(row + b, rb);
            for (int j = 0; j < rb; ++j) row[b + j] *= norm;
        }
    }
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (int64_t j = 0; j < K; ++j) {
        double col_buf[256];
        for (int64_t b = 0; b < K; b += rb) {
            for (int i = 0; i < rb; ++i) {
                const double v = A[(size_t) (b + i) * (size_t) K + (size_t) j];
                col_buf[i] = host_sign_neg(i) ? -v : v;
            }
            fwht_f64_host(col_buf, rb);
            for (int i = 0; i < rb; ++i) A[(size_t) (b + i) * (size_t) K + (size_t) j] = col_buf[i] * norm;
        }
    }

    plan_out = ai4_v3_hess_plan{};
    plan_out.K = K;
    plan_out.rb = rb;
    plan_out.blk_w = 128;
    plan_out.damp_used = damp;
    plan_out.is_diag_only = false;
    plan_out.for_aif25 = ggml_is_aif25_v3(type) || ggml_is_aif35_v3(type);
    plan_out.for_aitk = ai4_v3_is_aitk_type(type);
    plan_out.for_ai65nl = (type == GGML_TYPE_AI65NL);
    plan_out.for_ai8h = (type == GGML_TYPE_AI8H);
    plan_out.h_diag_max_over_med = h_diag_ratio;

    const int64_t nch = K / 128;

    if (ggml_is_aitv(type)) {
        if (rb != 256 || K % AIT5V_BLOCK_K != 0) return false;
        plan_out.S_512.resize((size_t) K * AIT5V_BLOCK_K);
    }
    const double lambda = std::max(1e-12, damp * std::max(mean_diag, 1e-12));
    for (int64_t i = 0; i < K; ++i) {
        const double d_i = std::max(0.0, A[(size_t) i * (size_t) K + (size_t) i]);
        A[(size_t) i * (size_t) K + (size_t) i] += std::max(lambda, 0.01 * damp * d_i);
    }

    plan_out.U_rot.assign((size_t) K * (size_t) K, 0.0f);
    for (int64_t i = 0; i < K; ++i) plan_out.U_rot[(size_t) i * (size_t) K + (size_t) i] = 1.0f;
    plan_out.S_ch.resize((size_t) nch * 128u * 128u);
    plan_out.S_lam_max.resize((size_t) nch);
    plan_out.intra_gain_db.resize((size_t) nch);
    plan_out.G_sub16.resize((size_t) nch * 128u * 128u);
    plan_out.G_sub32.resize((size_t) nch * 128u * 128u);
    if (plan_out.for_aitk || plan_out.for_aif25) {
        plan_out.G_sub8.resize((size_t) nch * 128u * 128u);
        if (plan_out.for_aitk) {
            plan_out.intra_gain_blk8_db.resize((size_t) nch, 0.0f);
        }
        plan_out.U_tile8.resize((size_t) nch * 16u * 64u);
        plan_out.D_tile8.resize((size_t) nch * 16u * 8u);
        plan_out.U_tile8_blk8.resize((size_t) nch * 16u * 64u);
        plan_out.D_tile8_blk8.resize((size_t) nch * 16u * 8u);
        if (plan_out.for_aif25) {
            plan_out.U_tile8_sub8.resize((size_t) nch * 16u * 64u);
            plan_out.D_tile8_sub8.resize((size_t) nch * 16u * 8u);
        }
    }
    if (plan_out.for_ai65nl) {
        plan_out.G_pair2.resize((size_t) nch * 128u * 128u);
        plan_out.D_pair2.resize((size_t) nch * 128u);
    }
    if (plan_out.for_ai8h) {
        plan_out.G_scalar1.resize((size_t) nch * 128u * 128u);
        plan_out.D_scalar1.resize((size_t) nch * 128u);
    }

    V3ThreadDeviceCache & tcache = v3_get_thread_device_cache();
    cublasHandle_t cublas = tcache.cublas;
    if (!cublas) {
        return ai4_v3_build_hess_plan_fp64(H_orig, K, rb, type, damp, pis, plan_out);
    }

#ifdef AMP_HAVE_CUSOLVER
    if (!v3_cholesky_host_fallback_env()) {
        std::vector<double> S_blk_host;
        const bool want_s512 = !plan_out.S_512.empty();
        const int frc = v3_reverse_block_chol_gpu_f64(
            tcache, A.data(), K, 128, want_s512,
            plan_out.U_rot.data(), S_blk_host, want_s512 ? plan_out.S_512.data() : nullptr);
        if (frc > 0) {
            std::vector<double>().swap(A);
            std::atomic<bool> fin_ok{ true };
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
            for (int64_t bk = 0; bk < nch; ++bk) {
                if (!fin_ok.load(std::memory_order_relaxed)) continue;
                const double * Sk_p = S_blk_host.data() + (size_t) bk * 128u * 128u;
                if (!ai4_v3_finalize_chunk_schur_checked_cpu(bk, Sk_p, lambda, plan_out)) {
                    fin_ok.store(false, std::memory_order_relaxed);
                }
            }
            return fin_ok.load(std::memory_order_relaxed);
        }
        // frc == 0 (non-SPD -> exact per-block ridge retry) or frc < 0 (VRAM/API fallback) -> legacy blocked loop below.
    }
#endif

    const size_t need_A = (size_t) K * (size_t) K * sizeof(double);
    const size_t need_G = (size_t) K * 128u * sizeof(double);
    if (need_A > tcache.d_A_cap) {
        if (tcache.d_A) { cudaFree(tcache.d_A); tcache.d_A = nullptr; tcache.d_A_cap = 0; }
        if (cudaMalloc(&tcache.d_A, need_A) != cudaSuccess) {
            return ai4_v3_build_hess_plan_fp64(H_orig, K, rb, type, damp, pis, plan_out);
        }
        tcache.d_A_cap = need_A;
    }
    if (need_G > tcache.d_G_cap) {
        if (tcache.d_G) { cudaFree(tcache.d_G); tcache.d_G = nullptr; tcache.d_G_cap = 0; }
        if (cudaMalloc(&tcache.d_G, need_G) != cudaSuccess) {
            return ai4_v3_build_hess_plan_fp64(H_orig, K, rb, type, damp, pis, plan_out);
        }
        tcache.d_G_cap = need_G;
    }
    double * d_A = tcache.d_A;
    double * d_G_panel = tcache.d_G;
    if (cudaMemcpy(d_A, A.data(), need_A, cudaMemcpyHostToDevice) != cudaSuccess) {
        (void) cudaGetLastError();
        return ai4_v3_build_hess_plan_fp64(H_orig, K, rb, type, damp, pis, plan_out);
    }
    // Free host A early to save RAM!
    std::vector<double>().swap(A);

    std::vector<double> strip(128u * (size_t) K);
    std::vector<double> Sk(128u * 128u);
    std::vector<double> RHS(128u * (size_t) K);
    std::vector<double> G_panel((size_t) K * 128u);
    bool ok = true;
    bool dev_err = false;

    for (int64_t bk = nch - 1; bk >= 0 && ok; --bk) {
        const int64_t k0 = bk * 128;
        if (!plan_out.S_512.empty() && (k0 + 128) % AIT5V_BLOCK_K == 0) {
            const int width = AIT5V_BLOCK_K;
            const int64_t c0 = k0 + 128 - width;
            double * metric = plan_out.S_512.data() + c0 * width;
            if (cudaMemcpy2D(metric, width * sizeof(double), d_A + c0 * (K + 1), K * sizeof(double),
                             width * sizeof(double), width, cudaMemcpyDeviceToHost) != cudaSuccess) {
                dev_err = true; ok = false; break;
            }
        }
        // Copy 128 rows [k0..k0+127, 0..k0+127] from d_A
        if (cudaMemcpy2D(strip.data(), (size_t) (k0 + 128) * sizeof(double),
                         d_A + (size_t) k0 * (size_t) K, (size_t) K * sizeof(double),
                         (size_t) (k0 + 128) * sizeof(double), 128u, cudaMemcpyDeviceToHost) != cudaSuccess) {
            dev_err = true; ok = false; break;
        }
        for (int r = 0; r < 128; ++r) {
            for (int c = 0; c < 128; ++c) {
                Sk[(size_t) r * 128u + (size_t) c] =
                    0.5 * (strip[(size_t) r * (size_t) (k0 + 128) + (size_t) (k0 + c)] +
                           strip[(size_t) c * (size_t) (k0 + 128) + (size_t) (k0 + r)]);
            }
        }
        auto retry_ridge = [&]() {
            for (int r = 0; r < 128; ++r) {
                Sk[r * 128 + r] += lambda;
                if (!plan_out.S_512.empty()) plan_out.S_512[(k0 + r) * AIT5V_BLOCK_K + (k0 + r) % AIT5V_BLOCK_K] += lambda;
            }
        };
        if (k0 == 0) {
            if (!cholesky_solve_128_f64_host(Sk.data(), nullptr, 0)) {
                retry_ridge();
                if (!cholesky_solve_128_f64_host(Sk.data(), nullptr, 0)) { ok = false; break; }
            }
            if (!ai4_v3_finalize_chunk_schur_checked_cpu(bk, Sk.data(), lambda, plan_out)) { ok = false; break; }
            break;
        }

        for (int r = 0; r < 128; ++r) {
            memcpy(RHS.data() + (size_t) r * (size_t) k0,
                   strip.data() + (size_t) r * (size_t) (k0 + 128),
                   (size_t) k0 * sizeof(double));
        }
        // Complete any Cholesky regularization retry BEFORE deriving dependent intra-block factors or cross-block feedback.
        if (!cholesky_solve_128_f64_host(Sk.data(), RHS.data(), k0)) {
            retry_ridge();
            if (!cholesky_solve_128_f64_host(Sk.data(), RHS.data(), k0)) { ok = false; break; }
        }
        if (!ai4_v3_finalize_chunk_schur_checked_cpu(bk, Sk.data(), lambda, plan_out)) { ok = false; break; }
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
        for (int64_t i = 0; i < k0; ++i) {
            for (int r = 0; r < 128; ++r) {
                const double v = RHS[(size_t) r * (size_t) k0 + (size_t) i];
                G_panel[(size_t) i * 128u + (size_t) r] = v;
                plan_out.U_rot[(size_t) i * (size_t) K + (size_t) (k0 + r)] = (float) v;
            }
        }
        if (cudaMemcpy(d_G_panel, G_panel.data(), (size_t) k0 * 128u * sizeof(double), cudaMemcpyHostToDevice) != cudaSuccess) {
            dev_err = true; ok = false; break;
        }
        // Exact FP64 Schur complement update on GPU: d_A[0:k0, 0:k0] -= G_panel[k0,128] @ d_A[k0:k0+128, 0:k0]
        const double alpha = -1.0, beta = 1.0;
        if (cublasDgemm(
                cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                (int) k0, (int) k0, 128,
                &alpha,
                d_A + (size_t) k0 * (size_t) K, (int) K,
                d_G_panel, 128,
                &beta,
                d_A, (int) K) != CUBLAS_STATUS_SUCCESS) {
            dev_err = true; ok = false; break;
        }
    }

    if (dev_err) {
        (void) cudaGetLastError();
        return ai4_v3_build_hess_plan_fp64(H_orig, K, rb, type, damp, pis, plan_out);
    }
    return ok;
}

static bool cholesky_solve_n_f64_host(const double * S, int64_t n, double * B, int64_t m) {
    std::vector<double> L((size_t) n * (size_t) n, 0.0);
    for (int64_t i = 0; i < n; ++i) {
        for (int64_t j = 0; j <= i; ++j) {
            double sum = S[(size_t) i * (size_t) n + (size_t) j];
            for (int64_t k = 0; k < j; ++k) sum -= L[(size_t) i * (size_t) n + (size_t) k] * L[(size_t) j * (size_t) n + (size_t) k];
            if (i == j) {
                if (!(sum > 0.0)) return false;
                L[(size_t) i * (size_t) n + (size_t) j] = std::sqrt(sum);
            } else {
                L[(size_t) i * (size_t) n + (size_t) j] = sum / L[(size_t) j * (size_t) n + (size_t) j];
            }
        }
    }
    for (int64_t i = 0; i < n; ++i) {
        const double inv = 1.0 / L[(size_t) i * (size_t) n + (size_t) i];
        for (int64_t col = 0; col < m; ++col) {
            double s = B[(size_t) i * (size_t) m + (size_t) col];
            for (int64_t k = 0; k < i; ++k) s -= L[(size_t) i * (size_t) n + (size_t) k] * B[(size_t) k * (size_t) m + (size_t) col];
            B[(size_t) i * (size_t) m + (size_t) col] = s * inv;
        }
    }
    for (int64_t i = n - 1; i >= 0; --i) {
        const double inv = 1.0 / L[(size_t) i * (size_t) n + (size_t) i];
        for (int64_t col = 0; col < m; ++col) {
            double s = B[(size_t) i * (size_t) m + (size_t) col];
            for (int64_t k = i + 1; k < n; ++k) s -= L[(size_t) k * (size_t) n + (size_t) i] * B[(size_t) k * (size_t) m + (size_t) col];
            B[(size_t) i * (size_t) m + (size_t) col] = s * inv;
        }
    }
    return true;
}

bool ai4_v3_build_row_hess_plan_gpu_fp64(
        const double * H_O_orig, int64_t M, int64_t br, double damp_out,
        ai4_v3_row_hess_plan & plan_out) {
    if (!H_O_orig || M <= 0 || (M % 16) != 0) return false;
    if (M <= 512) {
        return ai4_v3_build_row_hess_plan_fp64(H_O_orig, M, br, damp_out, plan_out);
    }
    if (br <= 0) br = 128;
    br = std::min<int64_t>(M, std::max<int64_t>(16, (br / 16) * 16));

    std::vector<double> A((size_t) M * (size_t) M);
    double mean_diag = 0.0;
    for (int64_t i = 0; i < M; ++i) {
        for (int64_t j = 0; j < M; ++j) {
            const double v = 0.5 * (H_O_orig[(size_t) i * (size_t) M + (size_t) j] +
                                    H_O_orig[(size_t) j * (size_t) M + (size_t) i]);
            if (!std::isfinite(v)) return false;
            A[(size_t) i * (size_t) M + (size_t) j] = v;
        }
        mean_diag += std::max(0.0, A[(size_t) i * (size_t) M + (size_t) i]);
    }
    mean_diag /= (double) M;
    if (!(mean_diag > 0.0) || !std::isfinite(mean_diag)) return false;

    const double eff_damp = std::max(1e-6, damp_out);
    const double lambda = std::max(1e-12, eff_damp * mean_diag);
    for (int64_t i = 0; i < M; ++i) {
        const double d_i = std::max(0.0, A[(size_t) i * (size_t) M + (size_t) i]);
        A[(size_t) i * (size_t) M + (size_t) i] += std::max(lambda, 0.01 * eff_damp * d_i);
    }

    plan_out = ai4_v3_row_hess_plan{};
    plan_out.M         = M;
    plan_out.br        = br;
    plan_out.damp_used = eff_damp;
    plan_out.U_O.assign((size_t) M * (size_t) M, 0.0f);
    for (int64_t i = 0; i < M; ++i) plan_out.U_O[(size_t) i * (size_t) M + (size_t) i] = 1.0f;
    plan_out.S_O_diag.assign((size_t) M, 0.0f);
    {
        const int64_t nb = (M + br - 1) / br;
        const int64_t nl = M - (nb - 1) * br;
        plan_out.S_O.assign((size_t) (nb - 1) * (size_t) br * (size_t) br + (size_t) nl * (size_t) nl, 0.0f);
    }
    auto record_block = [&](int64_t r0, int64_t nr, const double * Sk_blk) {
        float * dstb = plan_out.S_O.data() + (size_t) (r0 / br) * (size_t) br * (size_t) br;
        for (int64_t r = 0; r < nr; ++r) {
            for (int64_t c = 0; c < nr; ++c) dstb[(size_t) r * (size_t) nr + (size_t) c] = (float) Sk_blk[(size_t) r * (size_t) nr + (size_t) c];
            plan_out.S_O_diag[(size_t) (r0 + r)] = (float) Sk_blk[(size_t) r * (size_t) nr + (size_t) r];
        }
    };

    V3ThreadDeviceCache & tcache = v3_get_thread_device_cache();
    cublasHandle_t cublas = tcache.cublas;
    if (!cublas) {
        return ai4_v3_build_row_hess_plan_fp64(H_O_orig, M, br, damp_out, plan_out);
    }

#ifdef AMP_HAVE_CUSOLVER
    if (!v3_cholesky_host_fallback_env()) {
        std::vector<double> S_blk_host;
        const int frc = v3_reverse_block_chol_gpu_f64(
            tcache, A.data(), M, br, false,
            plan_out.U_O.data(), S_blk_host, nullptr);
        if (frc > 0) {
            std::vector<double>().swap(A);
            const int64_t nblk_fast = (M + br - 1) / br;
            size_t s_off = 0;
            for (int64_t bk = 0; bk < nblk_fast; ++bk) {
                const int64_t r0 = bk * br;
                const int64_t nr = std::min<int64_t>(br, M - r0);
                record_block(r0, nr, S_blk_host.data() + s_off);
                s_off += (size_t) nr * (size_t) nr;
            }
            return true;
        }
        // frc == 0 (non-SPD -> exact per-block ridge retry) or frc < 0 (VRAM/API fallback) -> legacy blocked loop below.
    }
#endif

    const size_t need_A = (size_t) M * (size_t) M * sizeof(double);
    const size_t need_G = (size_t) M * (size_t) br * sizeof(double);
    if (need_A > tcache.d_A_cap) {
        if (tcache.d_A) { cudaFree(tcache.d_A); tcache.d_A = nullptr; tcache.d_A_cap = 0; }
        if (cudaMalloc(&tcache.d_A, need_A) != cudaSuccess) {
            return ai4_v3_build_row_hess_plan_fp64(H_O_orig, M, br, damp_out, plan_out);
        }
        tcache.d_A_cap = need_A;
    }
    if (need_G > tcache.d_G_cap) {
        if (tcache.d_G) { cudaFree(tcache.d_G); tcache.d_G = nullptr; tcache.d_G_cap = 0; }
        if (cudaMalloc(&tcache.d_G, need_G) != cudaSuccess) {
            return ai4_v3_build_row_hess_plan_fp64(H_O_orig, M, br, damp_out, plan_out);
        }
        tcache.d_G_cap = need_G;
    }
    double * d_A = tcache.d_A;
    double * d_G_panel = tcache.d_G;
    if (cudaMemcpy(d_A, A.data(), need_A, cudaMemcpyHostToDevice) != cudaSuccess) {
        (void) cudaGetLastError();
        return ai4_v3_build_row_hess_plan_fp64(H_O_orig, M, br, damp_out, plan_out);
    }
    std::vector<double>().swap(A);

    std::vector<double> strip((size_t) br * (size_t) M);
    std::vector<double> Sk((size_t) br * (size_t) br);
    std::vector<double> RHS((size_t) br * (size_t) M);
    std::vector<double> G_panel((size_t) M * (size_t) br);
    bool ok = true;
    bool dev_err = false;

    const int64_t nblk = (M + br - 1) / br;
    for (int64_t bk = nblk - 1; bk >= 0 && ok; --bk) {
        const int64_t r0 = bk * br;
        const int64_t nr = std::min<int64_t>(br, M - r0);
        if (r0 == 0) break;

        if (cudaMemcpy2D(strip.data(), (size_t) (r0 + nr) * sizeof(double),
                         d_A + (size_t) r0 * (size_t) M, (size_t) M * sizeof(double),
                         (size_t) (r0 + nr) * sizeof(double), (size_t) nr, cudaMemcpyDeviceToHost) != cudaSuccess) {
            dev_err = true; ok = false; break;
        }
        for (int64_t r = 0; r < nr; ++r) {
            for (int64_t c = 0; c < nr; ++c) {
                Sk[(size_t) r * (size_t) nr + (size_t) c] =
                    0.5 * (strip[(size_t) r * (size_t) (r0 + nr) + (size_t) (r0 + c)] +
                           strip[(size_t) c * (size_t) (r0 + nr) + (size_t) (r0 + r)]);
            }
        }
        for (int64_t r = 0; r < nr; ++r) {
            memcpy(RHS.data() + (size_t) r * (size_t) r0,
                   strip.data() + (size_t) r * (size_t) (r0 + nr),
                   (size_t) r0 * sizeof(double));
        }
        if (!cholesky_solve_n_f64_host(Sk.data(), nr, RHS.data(), r0)) {
            for (int64_t r = 0; r < nr; ++r) Sk[(size_t) r * (size_t) nr + (size_t) r] += lambda;
            if (!cholesky_solve_n_f64_host(Sk.data(), nr, RHS.data(), r0)) { ok = false; break; }
        }
        record_block(r0, nr, Sk.data()); // the metric U_O was solved against, retry ridge included
        for (int64_t i = 0; i < r0; ++i) {
            for (int64_t r = 0; r < nr; ++r) {
                const double v = RHS[(size_t) r * (size_t) r0 + (size_t) i];
                G_panel[(size_t) i * (size_t) nr + (size_t) r] = v;
                plan_out.U_O[(size_t) i * (size_t) M + (size_t) (r0 + r)] = (float) v;
            }
        }
        if (cudaMemcpy(d_G_panel, G_panel.data(), (size_t) r0 * (size_t) nr * sizeof(double), cudaMemcpyHostToDevice) != cudaSuccess) {
            dev_err = true; ok = false; break;
        }
        const double alpha = -1.0, beta = 1.0;
        if (cublasDgemm(
                cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                (int) r0, (int) r0, (int) nr,
                &alpha,
                d_A + (size_t) r0 * (size_t) M, (int) M,
                d_G_panel, (int) nr,
                &beta,
                d_A, (int) M) != CUBLAS_STATUS_SUCCESS) {
            dev_err = true; ok = false; break;
        }
    }
    // Block 0 metric (see ai4_v3_row_hess_plan::S_O): the leading block after all later blocks were eliminated.
    // It must stay SPD (ridge once like the other blocks), else the plan is rejected.
    if (ok) {
        const int64_t nr0 = std::min<int64_t>(br, M);
        std::vector<double> raw0((size_t) nr0 * (size_t) nr0), S0((size_t) nr0 * (size_t) nr0);
        if (cudaMemcpy2D(raw0.data(), (size_t) nr0 * sizeof(double), d_A, (size_t) M * sizeof(double),
                         (size_t) nr0 * sizeof(double), (size_t) nr0, cudaMemcpyDeviceToHost) != cudaSuccess) {
            dev_err = true; ok = false;
        } else {
            for (int64_t r = 0; r < nr0; ++r) {
                for (int64_t c = 0; c < nr0; ++c) {
                    S0[(size_t) r * (size_t) nr0 + (size_t) c] =
                        0.5 * (raw0[(size_t) r * (size_t) nr0 + (size_t) c] + raw0[(size_t) c * (size_t) nr0 + (size_t) r]);
                }
            }
            std::vector<double> probe((size_t) nr0, 1.0);
            if (!cholesky_solve_n_f64_host(S0.data(), nr0, probe.data(), 1)) {
                for (int64_t r = 0; r < nr0; ++r) S0[(size_t) r * (size_t) nr0 + (size_t) r] += lambda;
                probe.assign((size_t) nr0, 1.0);
                ok = cholesky_solve_n_f64_host(S0.data(), nr0, probe.data(), 1);
            }
            if (ok) record_block(0, nr0, S0.data());
        }
    }

    if (dev_err) {
        (void) cudaGetLastError();
        return ai4_v3_build_row_hess_plan_fp64(H_O_orig, M, br, damp_out, plan_out);
    }
    return ok;
}

static __global__ void k_v3_add_inplace(float * __restrict__ dst, const float * __restrict__ src, size_t n) {
    const size_t idx = (size_t) blockIdx.x * (size_t) blockDim.x + (size_t) threadIdx.x;
    if (idx < n) dst[idx] += src[idx];
}

static __global__ void k_v3_scatter_err128(
        const float * __restrict__ err128, // [M, 128]
        float * __restrict__ E_full,       // [M, K]
        int64_t M, int64_t K, int64_t col0) {
    const int64_t row = (int64_t) blockIdx.x;
    const int c = threadIdx.x;
    if (row < M && c < 128) {
        E_full[(size_t) row * (size_t) K + (size_t) (col0 + c)] = err128[(size_t) row * 128u + (size_t) c];
    }
}

// =================================================================================================
// 1. Coalesced Warp-Level Hadamard Rotation (H256 / H128) + Optional Pre-Hadamard pis_inv
// =================================================================================================
template <int RB>
static __global__ void __launch_bounds__(32) k_v3_rot_fwht(
        const float * __restrict__ W,
        const float * __restrict__ pis_inv,
        float * __restrict__ Y,
        float * __restrict__ W_rot_copy,
        int64_t K) {
    constexpr int VPT = RB / 32;
    const int l = threadIdx.x;
    const int64_t row = (int64_t) blockIdx.x;
    const int64_t b0  = (int64_t) blockIdx.y * RB;
    const int64_t off = row * K + b0 + l * VPT;

    float v[VPT];
#pragma unroll
    for (int q = 0; q < VPT; ++q) {
        const int idx = l * VPT + q;
        float w = W[off + q];
        if (pis_inv) w *= pis_inv[b0 + idx];
        v[q] = dev_sign_neg(idx) ? -w : w;
    }
#pragma unroll
    for (int h = 1; h < VPT; h <<= 1) {
#pragma unroll
        for (int q = 0; q < VPT; ++q) {
            if ((q & h) == 0) {
                const float a = v[q], b = v[q + h];
                v[q] = a + b; v[q + h] = a - b;
            }
        }
    }
#pragma unroll
    for (int m = 1; m < 32; m <<= 1) {
#pragma unroll
        for (int q = 0; q < VPT; ++q) {
            const float o = __shfl_xor_sync(0xffffffffu, v[q], m);
            v[q] = (l & m) ? (o - v[q]) : (v[q] + o);
        }
    }
    const float norm = (RB == 256) ? 0.0625f : 0.08838834764831845f;
#pragma unroll
    for (int q = 0; q < VPT; ++q) {
        const float out = v[q] * norm;
        Y[off + q] = out;
        if (W_rot_copy) W_rot_copy[off + q] = out;
    }
}

// =================================================================================================
// 3. AIF25_V3 / AIF25_V3_128 Zero-Spill GPU Encoder (Unbroken Ring + Sub-Block LDLQ + MM-Viterbi!)
// =================================================================================================
struct v3_aif25_smem {
    float    mscr[2][2112];
    float    em0[48];
    float    em1[48];
    float    tgt[128];
    float    w_orig_p[128];
    float    q_p[128];
    float    u8_cur[64];
    float    d8_cur[8];
    float    red_v[16];
    int      red_s[16];
    uint16_t st[64];
    uint16_t win_st[64];
    float    d_cur;
    float    span_xw;
    float    span_ww;
    int      start_state;
    int      stolen_row;
    bool     tile_has_psp;
};

static __device__ __forceinline__ int aif25_pair_to_colpair(int p) {
    const int t  = p >> 4;
    const int kg = (p >> 2) & 3;
    const int h  = (p >> 1) & 1;
    const int q  = p & 1;
    return kg * 16 + h * 8 + t * 2 + q;
}

static __device__ __forceinline__ void aif25_decode_u8(uint32_t s, uint32_t & u0, uint32_t & u1) {
    const uint32_t p  = s * 0x87D8D12Du;
    const uint32_t b3 = (p >> 24) & 0xFFu;
    const uint32_t b2 = (p >> 16) & 0xFFu;
    const uint32_t b1 = (p >>  8) & 0xFFu;
    u0 = (b3 & 15u) + (b3 >> 4) + (b1 & 15u);
    u1 = (b2 & 15u) + (b2 >> 4) + (b1 >> 4);
}

// Each row and search step uses the same 65536 edges. Pack eight pairs per load, contiguous across a warp.
static __global__ void k_v3_aif25_edges(aif25_edges * edges) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = ((idx & 31) << 6) | ((idx >> 5) & 63);
    const int lo = (idx >> 11) * 8;
    aif25_edges pack;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        uint32_t a, b, c, d;
        aif25_decode_u8(t * 32 + lo + 2 * j,     a, b);
        aif25_decode_u8(t * 32 + lo + 2 * j + 1, c, d);
        pack.pairs[j] = a | (b << 8) | (c << 16) | (d << 24);
    }
    edges[idx] = pack;
}

static __device__ __forceinline__ void aif25_prepare_step_device(
        v3_aif25_smem & S, int tid, int p, bool first_pair, float d_scale,
        const float * __restrict__ U_tile8, const float * __restrict__ D_tile8) {
    const int ct = p >> 2;
    const int m  = p & 3;
    // The rolled pass can enter a tile at its last pair.
    if (m == 0 || first_pair) {
        if (tid < 32) {
            bool strong = false;
            if (U_tile8) {
#pragma unroll
                for (int i = tid; i < 64; i += 32) {
                    const float u = U_tile8[ct * 64 + i];
                    S.u8_cur[i] = u;
                    strong |= (i & 7) > (i >> 3) && fabsf(u) > 0.05f;
                }
            }
            const bool psp = __any_sync(0xffffffffu, strong);
            if (tid == 0) S.tile_has_psp = psp;
            if (tid < 8) S.d8_cur[tid] = D_tile8 ? D_tile8[ct * 8 + tid] : 1.0f;
        }
        __syncthreads();
    }

    const float wc0 = S.d8_cur[2 * m];
    const float wc1 = S.d8_cur[2 * m + 1];
    const float y0 = S.tgt[2 * p + 0];
    const float y1 = S.tgt[2 * p + 1];

    if (!S.tile_has_psp) {
        if (tid < 46) {
            const float lv = ((float) tid - 22.5f) * d_scale;
            const float d0 = lv - y0;
            const float d1 = lv - y1;
            S.em0[tid] = wc0 * d0 * d0;
            S.em1[tid] = wc1 * d1 * d1;
        }
        __syncthreads();
        return;
    }

    const int c0 = 2 * m, c1 = 2 * m + 1;
    const float u01 = S.u8_cur[c0 * 8 + c1];
    if (tid < 46) {
        const float lv = ((float) tid - 22.5f) * d_scale;
        S.em0[tid] = lv;
        S.em1[tid] = (y0 - lv) * u01;
    }
    __syncthreads();
}

// One warp handles a 32 x 32 butterfly. Each lane owns one predecessor and broadcasts its adjusted targets to all successors.
template <bool FULL>
static __device__ __forceinline__ void aif25_adjust(
        const v3_aif25_smem & S, int p, int pred, const uint16_t * cur, uint32_t history, float & a0, float & a1) {
    const int c = 2 * (p & 3);
    a0 = S.tgt[2 * p];
    a1 = S.tgt[2 * p + 1];
    for (int k = 0; k < c; k += 2) {
        uint32_t u0, u1;
        aif25_decode_u8(aif25_history_state<FULL>(cur, pred, history, c / 2, k / 2), u0, u1);
        const int i = 2 * p - c + k;
        const float e0 = S.tgt[i]     - S.em0[u0];
        const float e1 = S.tgt[i + 1] - S.em0[u1];
        a0 = fmaf(e0, S.u8_cur[k * 8 + c], a0);
        a1 = fmaf(e0, S.u8_cur[k * 8 + c + 1], a1);
        a0 = fmaf(e1, S.u8_cur[k * 8 + 8 + c], a0);
        a1 = fmaf(e1, S.u8_cur[k * 8 + 8 + c + 1], a1);
    }
}

template <bool PSP, bool USE_EDGES = true>
static __device__ __forceinline__ void aif25_score(
        const v3_aif25_smem & S, const aif25_edges * edges, int pred, int t, float score,
        float a0, float a1, float wc0, float wc1, float & best_c, int & best_lo) {
#pragma unroll 2
    for (int base = 0; base < 32; base += 8) {
        aif25_edges pack = {};
        if constexpr (USE_EDGES) {
            pack = edges[(base / 8) * 2048 + pred];
        }
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int lo = base + j;
            uint32_t u0, u1;
            if constexpr (USE_EDGES) {
                const uint32_t uv = pack.pairs[j / 2] >> (16 * (j & 1));
                u0 = uv & 255u;
                u1 = (uv >> 8) & 255u;
            } else {
                aif25_decode_u8((uint32_t) (t * 32 + lo), u0, u1);
            }
            const float prev = __shfl_sync(0xffffffffu, score, lo);
            float c;
            if (PSP) {
                const float d0 = S.em0[u0] - __shfl_sync(0xffffffffu, a0, lo);
                const float d1 = S.em0[u1] - (__shfl_sync(0xffffffffu, a1, lo) + S.em1[u0]);
                c = prev + wc0 * (d0 * d0) + wc1 * (d1 * d1);
            } else {
                c = prev + S.em0[u0] + S.em1[u1];
            }
            if (c < best_c) { best_c = c; best_lo = lo; }
        }
    }
}

template <bool FULL = false, bool USE_EDGES = true>
static __device__ __forceinline__ void aif25_viterbi_window_device(
        v3_aif25_smem & S, uint8_t * arg_cta, const aif25_edges * edges, float d_scale,
        int p_lo, int p_end, int st_in, int st_out, bool write_to_win,
        const float * __restrict__ U_tile8, const float * __restrict__ D_tile8,
        uint16_t * history_buf = nullptr) {
    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int L    = p_end - p_lo;
    const float INF = 1e30f;

#pragma unroll
    for (int it = 0; it < 8; ++it) {
        const int t = tid + 256 * it;
        S.mscr[0][aif25_pad(t)] = (st_in >= 0 && t != st_in) ? INF : 0.0f;
    }
    __syncthreads();

    // The rolled search only consumes the state at the seam. Earlier backpointers are never read.
    const int first = st_in < 0 ? 63 - AIF25_V3_ROLL : 0;
    float bv = INF;
    int   bs = 0;
#pragma unroll 1
    for (int s = 0; s < L; ++s) {
        const int p = (p_lo + s) & 63;
        const int m = p & 3;
        const int cur = s & 1;
        const int nxt = cur ^ 1;
        const bool last = s + 1 == L;
        aif25_prepare_step_device(S, tid, p, s == 0, d_scale, U_tile8, D_tile8);
        uint8_t * arg_step = arg_cta + (size_t) (s + 1) * 2048u;

#pragma unroll 1
        for (int group = warp; group < 64; group += 8) {
            if (last && st_out >= 0 && group != (st_out & 63)) continue;
            const int pred = group * 32 + lane;
            const int t = lane * 64 + group;
            const float score = S.mscr[cur][aif25_pad(pred)];
            // With a fixed start only 1 then 32 groups are reachable. Preserve the sentinel for the following step.
            if (aif25_can_prune(FULL, st_in, s) && __all_sync(0xffffffffu, score == INF)) {
                S.mscr[nxt][aif25_pad(t)] = INF;
                if (history_buf && S.tile_has_psp) {
                    history_buf[nxt * 2112 + aif25_pad(t)] = aif25_compact_history(history_buf + cur * 2112, m, 0, 0, false);
                }
                arg_step[pred] = 0;
                continue;
            }
            float best_c = INF;
            int best_lo = 0;
            if (history_buf && S.tile_has_psp) {
                // Windows start on a tile boundary except for the seam search, which starts at the last pair of a tile.
                constexpr int stride = FULL ? 3 * 2112 : 2112;
                const uint16_t * prev = history_buf + cur * stride;
                uint16_t * next = history_buf + nxt * stride;
                const uint32_t history = !FULL && s && m ? prev[aif25_pad(pred)] : 0;
                float a0, a1;
                if (s == 0) {
                    a0 = S.tgt[2 * p];
                    a1 = S.tgt[2 * p + 1];
                } else {
                    aif25_adjust<FULL>(S, p, !FULL && score == INF ? 0 : pred, prev, history, a0, a1);
                }
                aif25_score<true, USE_EDGES>(S, edges, pred, t, score, a0, a1, S.d8_cur[2 * m], S.d8_cur[2 * m + 1], best_c, best_lo);
                if (!last && m < 3) {
                    if (FULL) {
                        aif25_save_full_history(next, prev, m, t, best_lo, best_c < INF);
                    } else {
                        const uint32_t prefix = __shfl_sync(0xffffffffu, history, best_lo);
                        next[aif25_pad(t)] = aif25_compact_history(prev, m, best_lo, prefix, best_c < INF);
                    }
                }
            } else {
                aif25_score<false, USE_EDGES>(S, edges, pred, t, score, 0, 0, 1, 1, best_c, best_lo);
            }
            if (!last) {
                S.mscr[nxt][aif25_pad(t)] = best_c;
                if (s >= first) arg_step[pred] = (uint8_t) best_lo;
            } else if ((st_out < 0 || t == st_out) && best_c < bv) {
                bv = best_c;
                bs = (t << 5) | best_lo;
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
        const int   os = __shfl_xor_sync(0xffffffffu, bs, off);
        if (ov < bv || (ov == bv && os < bs)) { bv = ov; bs = os; }
    }
    if (lane == 0) { S.red_v[warp] = bv; S.red_s[warp] = bs; }
    __syncthreads();

    if (tid == 0) {
        float gb = S.red_v[0];
        int   gs = S.red_s[0];
        for (int w = 1; w < 8; ++w) {
            if (S.red_v[w] < gb || (S.red_v[w] == gb && S.red_s[w] < gs)) { gb = S.red_v[w]; gs = S.red_s[w]; }
        }
        int best = gs;
        uint16_t * dst_st = write_to_win ? S.win_st : S.st;
        for (int step = L - 1; step >= first; --step) {
            dst_st[step] = (uint16_t) best;
            if (step > first) {
                const int t = best & 2047;
                best = (t << 5) | (int) arg_cta[(size_t) step * 2048u + (size_t) ((t & 63) * 32 + (t >> 6))];
            }
        }
        if (!write_to_win && st_in < 0) {
            S.start_state = (int) (S.st[first] >> 5);
        }
    }
    __syncthreads();
}

// Unweighted persistent kernel
template <int SPAN, bool FULL = false, bool USE_EDGES = !FULL>
static __global__ void __launch_bounds__(256, FULL ? 1 : 3) k_v3_aif25_encode_span_fast(
        const float * __restrict__ Y,
        uint8_t * __restrict__ dst_slabs,
        uint8_t * __restrict__ arg_ws, const aif25_edges * __restrict__ edges,
        int64_t M, int64_t K) {
    __shared__ v3_aif25_smem S;
    constexpr int SC_N = SPAN / 128;
    constexpr size_t BLK_B = (SPAN == 256) ? 1312u : 672u;
    const int tid = threadIdx.x;
    uint8_t * arg_cta = arg_ws + (size_t) blockIdx.x * 64u * 2048u;

    const int n_span = (int) (K / SPAN);
    const size_t slab_b = (size_t) n_span * BLK_B;
    const int n_items = (int) M * n_span;

    for (int item = (int) blockIdx.x; item < n_items; item += (int) gridDim.x) {
        const int row = item / n_span;
        const int sp  = item % n_span;
        const float * yspan = Y + (int64_t) row * K + (int64_t) sp * SPAN;

        float e2 = 0.0f;
        if (tid < SPAN) { const float yv = yspan[tid]; e2 = yv * yv; }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) e2 += __shfl_xor_sync(0xffffffffu, e2, off);
        if ((tid & 31) == 0 && tid < SPAN) S.red_v[tid >> 5] = e2;
        __syncthreads();
        if (tid == 0) {
            float tot = 0.0f;
            for (int w = 0; w < SPAN / 32; ++w) tot += S.red_v[w];
            const float rrms = sqrtf(tot * (1.0f / (float) SPAN));
            S.d_cur = (rrms > 0.0f && isfinite(rrms)) ? ((rrms * 1.05f) / V3_IH3_RMS_Q) : 0.0f;
            S.span_xw = 0.0f; S.span_ww = 0.0f;
        }
        __syncthreads();

        if (S.d_cur == 0.0f) {
            if (tid == 0) {
                uint8_t * blk = dst_slabs + (size_t) (row >> 4) * slab_b + (size_t) sp * BLK_B;
                reinterpret_cast<uint16_t *>(blk)[row & 15] = 0u;
            }
            __syncthreads();
            continue;
        }

        const float d_cur = S.d_cur;
#pragma unroll 1
        for (int ch = 0; ch < SC_N; ++ch) {
            if (tid < 64) {
                const float * ych = yspan + ch * 128;
                const int cp = aif25_pair_to_colpair(tid);
                S.tgt[2 * tid + 0] = ych[2 * cp + 0];
                S.tgt[2 * tid + 1] = ych[2 * cp + 1];
            }
            __syncthreads();

            aif25_viterbi_window_device<FULL, USE_EDGES>(S, arg_cta, edges, d_cur, AIF25_V3_ROLL, AIF25_V3_ROLL + 64, -1, -1, false,
                                        nullptr, nullptr);
            aif25_viterbi_window_device<FULL, USE_EDGES>(S, arg_cta, edges, d_cur, 0, 64, S.start_state, S.start_state, false,
                                        nullptr, nullptr);

            if (tid < 10) {
                uint32_t w = 0u;
                const int bit_lo = tid * 32, bit_hi = bit_lo + 32;
                for (int k = 0; k < 64; ++k) {
                    const uint32_t b5 = ((uint32_t) S.st[k] >> 11) & 31u;
                    const int bit0 = (5 * k + 11) % 320;
                    for (int b = 0; b < 5; ++b) {
                        const int pos = (bit0 + b) % 320;
                        if (pos >= bit_lo && pos < bit_hi && ((b5 >> b) & 1u)) w |= (1u << (pos - bit_lo));
                    }
                }
                uint8_t * blk = dst_slabs + (size_t) (row >> 4) * slab_b + (size_t) sp * BLK_B;
                reinterpret_cast<uint32_t *>(blk + 32u + (size_t) ch * 640u + (size_t) (row & 15) * 40u)[tid] = w;
            }

            float xw_c = 0.0f, ww_c = 0.0f;
            if (tid < 128) {
                const float * ych = yspan + ch * 128;
                const int p = tid >> 1, cp = aif25_pair_to_colpair(p), col_in = 2 * cp + (tid & 1);
                uint32_t u0, u1;
                aif25_decode_u8(S.st[p], u0, u1);
                const float qv = (float) ((tid & 1) ? u1 : u0) - 22.5f;
                xw_c = ych[col_in] * qv;
                ww_c = qv * qv;
            }
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                xw_c += __shfl_xor_sync(0xffffffffu, xw_c, off);
                ww_c += __shfl_xor_sync(0xffffffffu, ww_c, off);
            }
            if ((tid & 31) == 0 && tid < 128) {
                S.red_v[tid >> 5] = xw_c;
                S.red_v[4 + (tid >> 5)] = ww_c;
            }
            __syncthreads();
            if (tid == 0) {
                S.span_xw += S.red_v[0] + S.red_v[1] + S.red_v[2] + S.red_v[3];
                S.span_ww += S.red_v[4] + S.red_v[5] + S.red_v[6] + S.red_v[7];
            }
            __syncthreads();
        }
        if (tid == 0) {
            float df = (S.span_ww > 1e-18f) ? (S.span_xw / S.span_ww) : 0.0f;
            if (!isfinite(df)) df = 0.0f;
            uint16_t d_u16 = __half_as_ushort(__float2half_rn(df));
            if ((d_u16 & 0x7FFFu) >= 0x7C00u) d_u16 = (uint16_t) ((d_u16 & 0x8000u) | 0x7BFFu);
            uint8_t * blk = dst_slabs + (size_t) (row >> 4) * slab_b + (size_t) sp * BLK_B;
            reinterpret_cast<uint16_t *>(blk)[row & 15] = d_u16;
        }
        __syncthreads();
    }
}

// Per-128-chunk persistent Hessian-LDLQ kernel (supports unbroken circular ring, sub-block 16/32 LDLQ, and intra-tile PSP!)
template <bool WEIGHTED, bool FULL = false, bool USE_EDGES = true>
static __global__ void __launch_bounds__(256, FULL ? 1 : WEIGHTED ? 3 : 4) k_v3_aif25_encode_chunk128(
        const float * __restrict__ Y_src,     // [M, stride_y] (or [m_per_sp, K] when span_cols > 0)
        int64_t stride_y, int64_t col_off_y,
        const float * __restrict__ d_row,     // [M] fixed FP32 scale for this span
        const float * __restrict__ G_sub,     // optional [128x128] sub-block LDLQ matrix in pair order
        const float * __restrict__ U_tile8,   // optional [16, 8, 8] intra-tile upper Cholesky factor
        const float * __restrict__ D_tile8,   // optional [16, 8] intra-tile Schur diag weights
        float * __restrict__ q_out,           // [M, 128] decoded q (u - 22.5) in rotated col order
        uint32_t * __restrict__ w10_out,      // [M, 10] packed circular stream words
        uint8_t * __restrict__ arg_ws, const aif25_edges * __restrict__ edges,
        int64_t M, int sub_blk_w, const uint8_t * reuse = nullptr,
        int * next_row = nullptr, int lookahead = 16,
        const int * seam_in = nullptr, int * seam_out = nullptr,
        const V3SpanMeta * span_meta = nullptr, int64_t m_per_sp = 0,
        int64_t sp0 = 0, int64_t span_cols = 0, int c_in = 0) {
    __shared__ v3_aif25_smem S;
    __shared__ uint16_t history[FULL ? 6 * 2112 : WEIGHTED ? 2 * 2112 : 1];
    const int tid = threadIdx.x;
    uint8_t * arg_cta = arg_ws + (size_t) blockIdx.x * 64u * 2048u;
    int strided_row = (int) blockIdx.x;

    while (true) {
        int row;
        if (next_row) {
            if (tid == 0) {
                int r = -1;
                while (true) {
                    const int cand = atomicAdd(next_row, 1);
                    if (cand >= (int) M) { r = -1; break; }
                    if (!reuse || !reuse[cand]) { r = cand; break; }
                }
                S.stolen_row = r;
            }
            __syncthreads();
            row = S.stolen_row;
            if (row < 0) break;
        } else {
            if (strided_row >= (int) M) break;
            row = strided_row;
            strided_row += (int) gridDim.x;
            if (reuse && reuse[row]) continue;
        }

        const float * row_G_sub = WEIGHTED ? G_sub : nullptr;
        const float * row_U_tile8 = WEIGHTED ? U_tile8 : nullptr;
        const float * row_D_tile8 = WEIGHTED ? D_tile8 : nullptr;
        int row_sbw = sub_blk_w;
        int64_t y_row = row;
        int64_t y_col = col_off_y;
        if (span_meta && m_per_sp > 0) {
            const int sp_local = row / (int) m_per_sp;
            const int r_in = row - sp_local * (int) m_per_sp;
            const V3SpanMeta sm = span_meta[sp_local];
            if (WEIGHTED) {
                row_G_sub = sm.G_sub;
                row_U_tile8 = sm.U_tile8;
                row_D_tile8 = sm.D_tile8;
                row_sbw = sm.sbw;
            } else {
                row_sbw = 0;
            }
            if (span_cols > 0) {
                y_row = r_in;
                y_col = (sp0 + (int64_t) sp_local) * span_cols + (int64_t) c_in * 128;
            }
        }

        const float d_cur = d_row[row];
        if (d_cur <= 0.0f) {
            if (tid < 128) q_out[(size_t) row * 128u + tid] = 0.0f;
            if (tid < 10)  w10_out[(size_t) row * 10u + tid] = 0u;
            if (seam_out && tid == 0) seam_out[row] = 0;
            __syncthreads();
            continue;
        }

        const float * ych = Y_src + (size_t) y_row * (size_t) stride_y + (size_t) y_col;
        if (tid < 64) {
            const int cp = aif25_pair_to_colpair(tid);
            const float v0 = ych[2 * cp + 0];
            const float v1 = ych[2 * cp + 1];
            S.tgt[2 * tid + 0]      = v0;
            S.tgt[2 * tid + 1]      = v1;
            S.w_orig_p[2 * tid + 0] = v0;
            S.w_orig_p[2 * tid + 1] = v1;
        }
        __syncthreads();

        // Pass 1: find ring seam (or reuse saved seam during opt-in MM-Viterbi)
        int ring;
        if (seam_in) {
            ring = seam_in[row];
        } else {
            aif25_viterbi_window_device<FULL, USE_EDGES>(S, arg_cta, edges, d_cur, AIF25_V3_ROLL, AIF25_V3_ROLL + 64, -1, -1, false,
                                        row_U_tile8, row_D_tile8, WEIGHTED ? history : nullptr);
            ring = S.start_state;
            if (seam_out && tid == 0) seam_out[row] = ring;
        }

        if (row_G_sub && (row_sbw == 8 || row_sbw == 16 || row_sbw == 32)) {
            const int spb = row_sbw / 2;
            const int nsb = 128 / row_sbw;
            int cur_in = ring;
#pragma unroll 1
            for (int sb = 0; sb < nsb; ++sb) {
                const int p_lo  = sb * spb;
                const int p_hi  = p_lo + spb;
                const int p_end = min(64, p_hi + lookahead);
                const int s_out = (p_end == 64) ? ring : -1;
                aif25_viterbi_window_device<FULL, USE_EDGES>(S, arg_cta, edges, d_cur, p_lo, p_end, cur_in, s_out, true,
                                            row_U_tile8, row_D_tile8, WEIGHTED ? history : nullptr);
                if (tid < spb) {
                    const uint16_t stv = S.win_st[tid];
                    S.st[p_lo + tid] = stv;
                    uint32_t u0, u1;
                    aif25_decode_u8(stv, u0, u1);
                    S.q_p[2 * (p_lo + tid) + 0] = (float) u0 - 22.5f;
                    S.q_p[2 * (p_lo + tid) + 1] = (float) u1 - 22.5f;
                }
                __syncthreads();
                cur_in = (int) (S.win_st[spb - 1] >> 5);
                const int c_lo = sb * row_sbw;
                const int c_hi = c_lo + row_sbw;
                if (c_hi < 128 && tid >= c_hi && tid < 128) {
                    float acc = S.tgt[tid];
                    for (int b = c_lo; b < c_hi; ++b) {
                        acc = fmaf(S.w_orig_p[b] - d_cur * S.q_p[b], row_G_sub[b * 128 + tid], acc);
                    }
                    S.tgt[tid] = acc;
                }
                __syncthreads();
            }
        } else {
            aif25_viterbi_window_device<FULL, USE_EDGES>(S, arg_cta, edges, d_cur, 0, 64, ring, ring, false,
                                        row_U_tile8, row_D_tile8, WEIGHTED ? history : nullptr);
        }

        if (tid < 10) {
            uint32_t w = 0u;
            const int bit_lo = tid * 32, bit_hi = bit_lo + 32;
            for (int k = 0; k < 64; ++k) {
                const uint32_t b5 = ((uint32_t) S.st[k] >> 11) & 31u;
                const int bit0 = (5 * k + 11) % 320;
                for (int b = 0; b < 5; ++b) {
                    const int pos = (bit0 + b) % 320;
                    if (pos >= bit_lo && pos < bit_hi && ((b5 >> b) & 1u)) w |= (1u << (pos - bit_lo));
                }
            }
            w10_out[(size_t) row * 10u + tid] = w;
        }
        if (tid < 128) {
            const int p = tid >> 1, cp = aif25_pair_to_colpair(p), col_in = 2 * cp + (tid & 1);
            uint32_t u0, u1;
            aif25_decode_u8(S.st[p], u0, u1);
            q_out[(size_t) row * 128u + col_in] = (float) ((tid & 1) ? u1 : u0) - 22.5f;
        }
        __syncthreads();
    }
}

// Helper kernels for GPU Hessian-LDLQ + MM-Viterbi + Conditional Scale Polish (0-spill!)
static __global__ void __launch_bounds__(128) k_v3_init_span_scale(
        const float * __restrict__ Y, float * __restrict__ d_row, uint16_t * __restrict__ d_du,
        int64_t M_eff, int64_t K, int64_t sp, int span,
        uint16_t * __restrict__ d_init_du = nullptr, int64_t m_per_sp = 0) {
    __shared__ float s_red[4];
    const int tid = threadIdx.x;
    const int64_t b_row = blockIdx.x;
    if (b_row >= M_eff) return;
    const int64_t sp_local = (m_per_sp > 0) ? (b_row / m_per_sp) : 0;
    const int64_t row_in = (m_per_sp > 0) ? (b_row - sp_local * m_per_sp) : b_row;
    const float * ys = Y + row_in * K + (sp + sp_local) * span;
    float e2 = 0.0f;
    for (int i = tid; i < span; i += 128) { const float v = ys[i]; e2 += v * v; }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) e2 += __shfl_xor_sync(0xffffffffu, e2, off);
    if ((tid & 31) == 0) s_red[tid >> 5] = e2;
    __syncthreads();
    if (tid == 0) {
        const float tot = s_red[0] + s_red[1] + s_red[2] + s_red[3];
        const float rrms = sqrtf(tot * (1.0f / (float) span));
        const uint16_t du = (rrms > 1e-18f && isfinite(rrms))
            ? dev_f32_to_f16_safe((rrms * 1.05f) / V3_IH3_RMS_Q) : 0u;
        d_row[b_row] = __half2float(__ushort_as_half(du));
        if (d_du) d_du[b_row] = du;
        if (d_init_du) d_init_du[b_row] = du;
    }
}

static __global__ void __launch_bounds__(256) k_v3_build_pass2_skip(
        const uint16_t * __restrict__ init_du,
        const uint16_t * __restrict__ cur_du,
        uint8_t * __restrict__ pass2_skip,
        int64_t M_eff,
        unsigned long long * timers_cnt) {
    const int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int sk = 0u;
    const bool valid = (idx < M_eff);
    if (valid) {
        const uint8_t s = (cur_du[idx] == init_du[idx]) ? 1u : 0u;
        pass2_skip[idx] = s;
        sk = (unsigned int) s;
    }
    if (timers_cnt) {
        unsigned int vc = valid ? 1u : 0u;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            sk += __shfl_xor_sync(0xffffffffu, sk, off);
            vc += __shfl_xor_sync(0xffffffffu, vc, off);
        }
        if ((threadIdx.x & 31) == 0 && vc > 0u) {
            atomicAdd(timers_cnt + 0, (unsigned long long) vc);
            atomicAdd(timers_cnt + 1, (unsigned long long) sk);
        }
    }
}

static __global__ void __launch_bounds__(128) k_v3_pack_spans(
        const float * __restrict__ src_K,
        float * __restrict__ dst_span,
        int64_t M_eff, int64_t m_per_sp, int64_t K, int64_t sp0, int span) {
    const int64_t b_row = blockIdx.x;
    if (b_row >= M_eff) return;
    const int64_t sp_local = b_row / m_per_sp;
    const int64_t row_in = b_row - sp_local * m_per_sp;
    const float * s = src_K + row_in * K + (sp0 + sp_local) * (int64_t) span;
    float * d = dst_span + b_row * (int64_t) span;
    for (int i = threadIdx.x; i < span; i += 128) d[i] = s[i];
}

static __global__ void __launch_bounds__(128) k_v3_unpack_spans(
        const float * __restrict__ src_span,
        float * __restrict__ dst_K,
        int64_t M_eff, int64_t m_per_sp, int64_t K, int64_t sp0, int span) {
    const int64_t b_row = blockIdx.x;
    if (b_row >= M_eff) return;
    const int64_t sp_local = b_row / m_per_sp;
    const int64_t row_in = b_row - sp_local * m_per_sp;
    const float * s = src_span + b_row * (int64_t) span;
    float * d = dst_K + row_in * K + (sp0 + sp_local) * (int64_t) span;
    for (int i = threadIdx.x; i < span; i += 128) d[i] = s[i];
}

static __global__ void __launch_bounds__(128) k_v3_compute_chunk_err(
        const float * __restrict__ A_src, int64_t stride_a, int64_t col_off_a,
        const float * __restrict__ q_ch,
        const float * __restrict__ d_row,
        float * __restrict__ E_out,
        int64_t M_eff, float sign_q,
        const uint8_t * __restrict__ pass_skip = nullptr,
        int64_t m_per_sp = 0, int64_t sp0 = 0, int64_t span_cols = 0, int c_in = 0,
        const uint8_t * __restrict__ mm_active_sp = nullptr) {
    const int64_t b_row = blockIdx.x;
    const int tid = threadIdx.x;
    if (b_row >= M_eff) return;
    const int64_t sp_local = (m_per_sp > 0) ? (b_row / m_per_sp) : 0;
    if ((pass_skip && pass_skip[b_row]) || (mm_active_sp && !mm_active_sp[sp_local])) {
        E_out[b_row * 128 + tid] = 0.0f;
        return;
    }
    const int64_t a_row = (span_cols > 0 && m_per_sp > 0) ? (b_row - sp_local * m_per_sp) : b_row;
    const int64_t a_col = (span_cols > 0 && m_per_sp > 0) ? ((sp0 + sp_local) * span_cols + (int64_t) c_in * 128) : col_off_a;
    const float a = A_src[a_row * stride_a + a_col + tid];
    const float dq = d_row[b_row] * q_ch[b_row * 128 + tid];
    E_out[b_row * 128 + tid] = (sign_q > 0.0f) ? (dq - a) : (a - dq);
}

static __global__ void __launch_bounds__(128) k_v3_compute_chunk_err_strided(
        const float * __restrict__ A_src, int64_t stride_a, int64_t col_off_a,
        const float * __restrict__ Q_src, int64_t stride_q, int64_t col_off_q,
        const float * __restrict__ d_row,
        float * __restrict__ E_out,
        int64_t M) {
    const int64_t row = blockIdx.x;
    const int tid = threadIdx.x;
    if (row >= M) return;
    const float a  = A_src[row * stride_a + col_off_a + tid];
    const float dq = d_row[row] * Q_src[row * stride_q + col_off_q + tid];
    E_out[row * 128 + tid] = a - dq;
}

static __global__ void __launch_bounds__(128) k_v3_mm_make_target(
        const float * __restrict__ q_best,
        const float * __restrict__ d_row,
        const float * __restrict__ G_mat,   // E @ S_ch [M, 128]
        const float * __restrict__ SG_mat,  // G @ S_ch [M, 128]
        float * __restrict__ Z_out,         // [M, 128]
        float inv_lam, float inv_lam_cap, int64_t M, uint8_t * reuse = nullptr,
        const uint8_t * __restrict__ pass_skip = nullptr,
        const float * __restrict__ inv_lam_arr = nullptr,
        const uint8_t * __restrict__ mm_active_sp = nullptr,
        int64_t m_per_sp = 0, float cap_mult = 0.0f, int reuse_mode = 2) {
    // reuse_mode: 1 = initialize reuse (0 active / 1 skipped), 2 = compare z vs Z_out for active / 1 skipped
    __shared__ float s_red[8];
    const int64_t row = blockIdx.x;
    const int tid = threadIdx.x;
    if (row >= M) return;
    const int64_t sp_local = (m_per_sp > 0) ? (row / m_per_sp) : 0;
    if ((pass_skip && pass_skip[row]) || (mm_active_sp && !mm_active_sp[sp_local])) {
        if (reuse && tid == 0) reuse[row] = 1u;
        return;
    }
    if (inv_lam_arr && m_per_sp > 0) {
        inv_lam = inv_lam_arr[sp_local];
        inv_lam_cap = (cap_mult > 0.0f) ? (inv_lam * cap_mult) : 0.0f;
    }
    const float gv  = G_mat[row * 128 + tid];
    const float sgv = SG_mat[row * 128 + tid];
    float gg = gv * gv, gsg = gv * sgv;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        gg  += __shfl_xor_sync(0xffffffffu, gg, off);
        gsg += __shfl_xor_sync(0xffffffffu, gsg, off);
    }
    if ((tid & 31) == 0) { s_red[tid >> 5] = gg; s_red[4 + (tid >> 5)] = gsg; }
    __syncthreads();
    const float tgg  = s_red[0] + s_red[1] + s_red[2] + s_red[3];
    const float tgsg = s_red[4] + s_red[5] + s_red[6] + s_red[7];
    float alpha = (tgsg > 1e-24f && tgg > 0.0f) ? __fdiv_rn(tgg, tgsg) : inv_lam;
    if (inv_lam_cap > 0.0f && alpha > inv_lam_cap) alpha = inv_lam_cap;
    const float z = d_row[row] * q_best[row * 128 + tid] - alpha * gv;
    if (reuse) {
        if (reuse_mode == 1) {
            if (tid == 0) reuse[row] = 0u;
        } else {
            // A rejected update can leave the target unchanged, but the step cap can also change between iterations.
            const int same = __syncthreads_and(__float_as_uint(z) == __float_as_uint(Z_out[row * 128 + tid]));
            if (tid == 0) reuse[row] = (uint8_t) same;
        }
    }
    Z_out[row * 128 + tid] = z;
}

static __global__ void __launch_bounds__(128) k_v3_mm_accept_if_better(
        const float * __restrict__ E_best, const float * __restrict__ G_best,
        const float * __restrict__ E_cand, const float * __restrict__ G_cand,
        const float * __restrict__ q_cand, const uint32_t * __restrict__ w10_cand,
        float * __restrict__ q_best, uint32_t * __restrict__ w10_best,
        int64_t M,
        const uint8_t * __restrict__ pass_skip = nullptr,
        const uint8_t * __restrict__ mm_active_sp = nullptr,
        int64_t m_per_sp = 0,
        unsigned long long * timers_cnt = nullptr) {
    __shared__ float s_red[8];
    const int64_t row = blockIdx.x;
    const int tid = threadIdx.x;
    if (row >= M) return;
    const int64_t sp_local = (m_per_sp > 0) ? (row / m_per_sp) : 0;
    if ((pass_skip && pass_skip[row]) || (mm_active_sp && !mm_active_sp[sp_local])) return;
    float lb = E_best[row * 128 + tid] * G_best[row * 128 + tid];
    float lc = E_cand[row * 128 + tid] * G_cand[row * 128 + tid];
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        lb += __shfl_xor_sync(0xffffffffu, lb, off);
        lc += __shfl_xor_sync(0xffffffffu, lc, off);
    }
    if ((tid & 31) == 0) { s_red[tid >> 5] = lb; s_red[4 + (tid >> 5)] = lc; }
    __syncthreads();
    const float tlb = s_red[0] + s_red[1] + s_red[2] + s_red[3];
    const float tlc = s_red[4] + s_red[5] + s_red[6] + s_red[7];
    if (timers_cnt && tid == 0) {
        atomicAdd(timers_cnt + 2, 1ULL);
        if (tlc < tlb) atomicAdd(timers_cnt + 3, 1ULL);
    }
    if (tlc < tlb) {
        q_best[row * 128 + tid] = q_cand[row * 128 + tid];
        if (tid < 10) w10_best[row * 10 + tid] = w10_cand[row * 10 + tid];
    }
}

static __global__ void __launch_bounds__(128) k_v3_aif25_store_chunk_w10_q(
        const float * __restrict__ q_ch,
        const uint32_t * __restrict__ w10_ch,
        float * __restrict__ q_all,
        uint8_t * __restrict__ dst_slabs,
        int64_t M_eff, int64_t K, int64_t sp, int c_in, int span,
        const uint8_t * __restrict__ pass_skip = nullptr, int64_t m_per_sp = 0) {
    const int64_t b_row = blockIdx.x;
    const int tid = threadIdx.x;
    if (b_row >= M_eff) return;
    if (pass_skip && pass_skip[b_row]) return;
    const int64_t sp_local = (m_per_sp > 0) ? (b_row / m_per_sp) : 0;
    const int64_t row_in = (m_per_sp > 0) ? (b_row - sp_local * m_per_sp) : b_row;
    const int64_t sp_use = sp + sp_local;
    const int64_t ch = sp_use * (span / 128) + c_in;
    q_all[row_in * K + ch * 128 + tid] = q_ch[b_row * 128 + tid];
    if (tid < 10) {
        const size_t blk_b = (span == 256) ? 1312u : 672u;
        const size_t slab_b = (size_t) (K / span) * blk_b;
        uint8_t * blk = dst_slabs + (size_t) (row_in >> 4) * slab_b + (size_t) sp_use * blk_b;
        reinterpret_cast<uint32_t *>(blk + 32u + (size_t) c_in * 640u + (size_t) (row_in & 15) * 40u)[tid] =
            w10_ch[b_row * 10 + tid];
    }
}

static __global__ void __launch_bounds__(128) k_v3_cond_refit_span_scale(
        const float * __restrict__ Qeff_span, // [M, span] = Q(I+N)
        const float * __restrict__ Yeff_span, // [M, span] = Y_in + WN
        const float * __restrict__ SQ_span,   // optional [units, M * 128] = Qeff_u @ S_u
        const float * __restrict__ SY_span,   // optional [units, M * 128] = Yeff_u @ S_u
        float * __restrict__ d_row,           // [M] IN fallback / OUT FP16-rounded scale
        uint16_t * __restrict__ d_cur_du,     // [M] IN fallback du / OUT new FP16 du
        double * __restrict__ d_cur_j,        // [M] OUT quadratic loss diff J(d)
        int64_t M, int span, int units) {
    __shared__ double s_dred[8];
    const int tid = threadIdx.x;
    const int64_t row = blockIdx.x;
    if (row >= M) return;

    double num = 0.0, den = 0.0;
    const float * qrow = Qeff_span + row * (int64_t) span;
    const float * yrow = Yeff_span + row * (int64_t) span;
    for (int u = 0; u < units; ++u) {
        const double qv = (double) qrow[u * 128 + tid];
        const double sy = SY_span ? (double) SY_span[(size_t) u * (size_t) M * 128u + (size_t) row * 128u + (size_t) tid] : (double) yrow[u * 128 + tid];
        const double sq = SQ_span ? (double) SQ_span[(size_t) u * (size_t) M * 128u + (size_t) row * 128u + (size_t) tid] : qv;
        num += qv * sy;
        den += qv * sq;
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        num += __shfl_xor_sync(0xffffffffu, num, off);
        den += __shfl_xor_sync(0xffffffffu, den, off);
    }
    if ((tid & 31) == 0) {
        s_dred[tid >> 5] = num;
        s_dred[4 + (tid >> 5)] = den;
    }
    __syncthreads();
    if (tid == 0) {
        if (d_row[row] <= 0.0f) {
            d_cur_du[row] = 0u;
            d_cur_j[row] = 0.0;
            return;
        }
        const double tnum = s_dred[0] + s_dred[1] + s_dred[2] + s_dred[3];
        const double tden = s_dred[4] + s_dred[5] + s_dred[6] + s_dred[7];
        const uint16_t raw_fb = d_cur_du[row];
        const uint16_t safe_fb = ((raw_fb & 0x7FFFu) < 0x7C00u) ? raw_fb : 0u;
        const double d_fb = (double) __half2float(__ushort_as_half(safe_fb));
        const double d_cont = (tden > 1e-30) ? ((tnum > 0.0) ? (tnum / tden) : 0.0) : d_fb;
        uint16_t dh_star = (d_cont > 0.0 && isfinite(d_cont)) ? dev_f32_to_f16_safe((float) d_cont) : 0u;
        if ((dh_star & 0x7FFFu) >= 0x7C00u) dh_star = 0x7BFFu;

        uint16_t best_du = safe_fb;
        double best_j = 1e300;
        auto try_du = [&](uint16_t cand) {
            if ((cand & 0x7FFFu) >= 0x7C00u) return;
            const double dc = (double) __half2float(__ushort_as_half(cand));
            if (!isfinite(dc)) return;
            const double jv = dc * dc * tden - 2.0 * dc * tnum;
            if (jv < best_j) { best_j = jv; best_du = cand; }
        };
        try_du(safe_fb);
        try_du(0u);
        try_du(1u);
        try_du(2u);
        for (int delta = -2; delta <= 2; ++delta) {
            const int ci = (int) dh_star + delta;
            if (ci >= 0 && ci <= 0x7BFF) try_du((uint16_t) ci);
        }
        d_cur_du[row] = best_du;
        d_cur_j[row] = best_j;
        d_row[row] = __half2float(__ushort_as_half(best_du));
    }
}

static __global__ void __launch_bounds__(128) k_v3_aif25_pass_select(
        uint8_t * __restrict__ dst_slabs,
        float * __restrict__ qf_all,
        float * __restrict__ d_row,
        const uint16_t * __restrict__ cur_du,
        const double * __restrict__ cur_j,
        uint16_t * __restrict__ best_du,
        double * __restrict__ best_j,
        float * __restrict__ best_qf,
        uint32_t * __restrict__ best_w10,
        int64_t M_eff, int64_t K, int64_t sp, int span, int mode,
        const uint8_t * __restrict__ pass_skip = nullptr, int64_t m_per_sp = 0) {
    // mode: 0 = single-pass (just store dh), 1 = save pass 0 to best_*, 2 = final select min(cur_j, best_j)
    __shared__ uint8_t s_cur_wins;
    const int64_t b_row = blockIdx.x;
    const int tid = threadIdx.x;
    if (b_row >= M_eff) return;
    if (mode == 2 && pass_skip && pass_skip[b_row]) return;

    const int64_t sp_local = (m_per_sp > 0) ? (b_row / m_per_sp) : 0;
    const int64_t row_in = (m_per_sp > 0) ? (b_row - sp_local * m_per_sp) : b_row;
    const int64_t sp_use = sp + sp_local;

    const int sc_n = span / 128;
    const size_t blk_b = (span == 256) ? 1312u : 672u;
    const size_t slab_b = (size_t) (K / span) * blk_b;
    uint8_t * blk = dst_slabs + (size_t) (row_in >> 4) * slab_b + (size_t) sp_use * blk_b;
    const int rr = (int) (row_in & 15);

    if (mode == 0) {
        if (tid == 0) reinterpret_cast<uint16_t *>(blk)[rr] = cur_du[b_row];
        return;
    }
    if (mode == 1) {
        if (tid == 0) {
            const uint16_t du = cur_du[b_row];
            best_du[b_row] = du;
            best_j[b_row] = cur_j[b_row];
            reinterpret_cast<uint16_t *>(blk)[rr] = du;
        }
        for (int i = tid; i < span; i += 128) {
            best_qf[b_row * (int64_t) span + i] = qf_all[row_in * K + sp_use * (int64_t) span + i];
        }
        if (tid < sc_n * 10) {
            const int u = tid / 10;
            const int wi = tid % 10;
            best_w10[b_row * (int64_t) (sc_n * 10) + tid] =
                reinterpret_cast<const uint32_t *>(blk + 32u + (size_t) u * 640u + (size_t) rr * 40u)[wi];
        }
        return;
    }

    if (tid == 0) {
        s_cur_wins = (cur_j[b_row] < best_j[b_row]) ? 1u : 0u;
    }
    __syncthreads();
    if (s_cur_wins != 0u) {
        if (tid == 0) {
            const uint16_t du = cur_du[b_row];
            best_du[b_row] = du;
            best_j[b_row] = cur_j[b_row];
            reinterpret_cast<uint16_t *>(blk)[rr] = du;
            d_row[b_row] = __half2float(__ushort_as_half(du));
        }
    } else {
        if (tid == 0) {
            const uint16_t du = best_du[b_row];
            reinterpret_cast<uint16_t *>(blk)[rr] = du;
            d_row[b_row] = __half2float(__ushort_as_half(du));
        }
        for (int i = tid; i < span; i += 128) {
            qf_all[row_in * K + sp_use * (int64_t) span + i] = best_qf[b_row * (int64_t) span + i];
        }
        if (tid < sc_n * 10) {
            const int u = tid / 10;
            const int wi = tid % 10;
            reinterpret_cast<uint32_t *>(blk + 32u + (size_t) u * 640u + (size_t) rr * 40u)[wi] =
                best_w10[b_row * (int64_t) (sc_n * 10) + tid];
        }
    }
}

// =================================================================================================
// 3B. AIF35_V3 / AIF35_V3_128 Zero-Spill GPU Encoder (7-bit/pair, 512 tails x 128 branches, IH4-4b)
// =================================================================================================
static constexpr float V3_IH4_RMS_Q = 9.218779793384060f;

struct v3_aif35_smem {
    float    mscr[2][528]; // 512 tails padded by +16
    float    em0[64];
    float    em1[64];
    float    tgt[128];
    float    w_orig_p[128];
    float    q_p[128];
    float    red_v[16];
    int      red_s[16];
    uint16_t st[64];
    uint16_t win_st[64];
    float    d_cur;
    float    span_xw;
    float    span_ww;
    int      start_state;
    int      stolen_row;
};

static __device__ __forceinline__ int aif35_pad(int idx) { return idx + (idx >> 5); }

static __device__ __forceinline__ void aif35_decode_u8(uint32_t s, uint32_t & u0, uint32_t & u1) {
    const uint32_t p0 = s * AIF35_V3_IH4_MUL_A;
    const uint32_t p1 = s * AIF35_V3_IH4_MUL_B;
    u0 = ((p0 >> 28) & 15u) + ((p0 >> 24) & 15u) + ((p0 >> 20) & 15u) + ((p0 >> 16) & 15u);
    u1 = ((p1 >> 28) & 15u) + ((p1 >> 24) & 15u) + ((p1 >> 20) & 15u) + ((p1 >> 16) & 15u);
}

// 128 KiB LDG.128 predecoded edge table for AIF35_V3 (65,536 transitions x 2 B = 8,192 x 16 B).
// Layout: edges[(lo_pack * 16 + blk) * 32 + lane], coalesced 512 B per warp read.
static __global__ void k_v3_aif35_edges(aif25_edges * edges) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int lane    = idx & 31;
    const int blk     = (idx >> 5) & 15;
    const int lo_pack = idx >> 9; // 0..15
    const int group   = blk & 3;
    const int hi_tile = blk >> 2;
    const int t       = ((hi_tile * 32 + lane) << 2) | group;
    const int lo0     = lo_pack * 8;
    aif25_edges pack;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        uint32_t a, b, c, d;
        aif35_decode_u8(((uint32_t) t << 7) | (uint32_t) (lo0 + 2 * j),     a, b);
        aif35_decode_u8(((uint32_t) t << 7) | (uint32_t) (lo0 + 2 * j + 1), c, d);
        pack.pairs[j] = a | (b << 8) | (c << 16) | (d << 24);
    }
    edges[idx] = pack;
}

static __device__ __forceinline__ void aif35_load_em61_scaled(v3_aif35_smem & S, int tid, int p, float d_scale) {
    if (tid < AIF35_V3_IH4_LEVELS) {
        const float lv = ((float) tid - AIF35_V3_IH4_BIAS) * d_scale;
        const float d0 = lv - S.tgt[2 * p + 0];
        const float d1 = lv - S.tgt[2 * p + 1];
        S.em0[tid] = d0 * d0;
        S.em1[tid] = d1 * d1;
    }
    __syncthreads();
}

// Warp-shuffle butterfly Viterbi for AIF35_V3: eliminates 4-way divergent SMEM mscr reads,
// prunes unreachable tiles on fixed-start entry, skips dead rolled backpointers, and templates
// an optional 128 KiB LDG.128 edge table (USE_EDGES) for RTX 3090 A/B benchmarking.
template <bool USE_EDGES = false>
static __device__ void aif35_viterbi_window_device(
        v3_aif35_smem & S, uint8_t * arg_cta, const aif25_edges * edges, float d_scale,
        int p_lo, int p_end, int st_in, int st_out, bool write_to_win) {
    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int L    = p_end - p_lo;
    const float INF = 1e30f;

    int cur = 0;
#pragma unroll
    for (int it = 0; it < 2; ++it) {
        const int t = tid + 256 * it;
        S.mscr[0][aif35_pad(t)] = (st_in >= 0 && t != st_in) ? INF : 0.0f;
    }
    __syncthreads();

    const int first = (st_in < 0) ? (63 - AIF35_V3_ROLL) : 0;
    float bv = INF;
    int   bs = 0;
#pragma unroll 1
    for (int s = 0; s < L; ++s) {
        const int p = (p_lo + s) & 63;
        const int nxt = cur ^ 1;
        const bool last = (s + 1 == L);
        aif35_load_em61_scaled(S, tid, p, d_scale);
        uint8_t * arg_step = arg_cta + (size_t) (s + 1) * 512u;

#pragma unroll 1
        for (int blk = warp; blk < 16; blk += 8) {
            const int group   = blk & 3;
            const int hi_tile = blk >> 2;
            const int hi      = hi_tile * 32 + lane;
            const int t       = (hi << 2) | group;
            if (last && st_out >= 0 && (group != (st_out & 3) || hi_tile != (st_out >> 7))) continue;

            if (st_in >= 0 && s == 0 && group != (st_in >> 7)) {
                if (!last) {
                    S.mscr[nxt][aif35_pad(t)] = INF;
                    if (s >= first) arg_step[t] = 0u;
                }
                continue;
            }

            float best_c = INF;
            uint32_t best_lo = 0u;
#pragma unroll 1
            for (int lo_tile = 0; lo_tile < 4; ++lo_tile) {
                const float score = S.mscr[cur][aif35_pad(group * 128 + lo_tile * 32 + lane)];
                if (__all_sync(0xffffffffu, score == INF)) continue;
#pragma unroll 2
                for (int base = 0; base < 32; base += 8) {
                    aif25_edges pack = {};
                    if constexpr (USE_EDGES) {
                        const int lo_pack = lo_tile * 4 + (base >> 3);
                        pack = edges[(lo_pack * 16 + blk) * 32 + lane];
                    }
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        const int lo = lo_tile * 32 + base + j;
                        uint32_t u0, u1;
                        if constexpr (USE_EDGES) {
                            const uint32_t uv = pack.pairs[j / 2] >> (16 * (j & 1));
                            u0 = uv & 255u;
                            u1 = (uv >> 8) & 255u;
                        } else {
                            aif35_decode_u8(((uint32_t) t << 7) | (uint32_t) lo, u0, u1);
                        }
                        const float prev = __shfl_sync(0xffffffffu, score, base + j);
                        const float c = prev + S.em0[u0] + S.em1[u1];
                        if (c < best_c) { best_c = c; best_lo = (uint32_t) lo; }
                    }
                }
            }
            if (!last) {
                S.mscr[nxt][aif35_pad(t)] = best_c;
                if (s >= first) arg_step[t] = (uint8_t) best_lo;
            } else if ((st_out < 0 || t == st_out) && best_c < bv) {
                bv = best_c;
                bs = (t << 7) | (int) best_lo;
            }
        }
        cur = nxt;
        __syncthreads();
    }

#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
        const int   os = __shfl_xor_sync(0xffffffffu, bs, off);
        if (ov < bv || (ov == bv && os < bs)) { bv = ov; bs = os; }
    }
    if (lane == 0) { S.red_v[warp] = bv; S.red_s[warp] = bs; }
    __syncthreads();

    if (tid == 0) {
        float gb = S.red_v[0];
        int   gs = S.red_s[0];
        for (int w = 1; w < 8; ++w) {
            if (S.red_v[w] < gb || (S.red_v[w] == gb && S.red_s[w] < gs)) { gb = S.red_v[w]; gs = S.red_s[w]; }
        }
        int best = gs;
        uint16_t * dst_st = write_to_win ? S.win_st : S.st;
        for (int step = L - 1; step >= first; --step) {
            dst_st[step] = (uint16_t) best;
            if (step > first) {
                const int t = best & 511;
                best = (t << 7) | (int) arg_cta[(size_t) step * 512u + (size_t) t];
            }
        }
        if (!write_to_win && st_in < 0) {
            S.start_state = (int) (S.st[first] >> 7);
        }
    }
    __syncthreads();
}

template <int SPAN, bool USE_EDGES = false>
static __global__ void __launch_bounds__(256, 3) k_v3_aif35_encode_span_fast(
        const float * __restrict__ Y,
        uint8_t * __restrict__ dst_slabs,
        uint8_t * __restrict__ arg_ws,
        const aif25_edges * __restrict__ edges,
        int64_t M, int64_t K) {
    __shared__ v3_aif35_smem S;
    constexpr int SC_N = SPAN / 128;
    constexpr size_t BLK_B = (SPAN == 256) ? (size_t) AIF35_V3_SPAN256_BYTES : (size_t) AIF35_V3_SPAN128_BYTES;
    const int tid = threadIdx.x;
    uint8_t * arg_cta = arg_ws + (size_t) blockIdx.x * 64u * 512u;

    const int n_span = (int) (K / SPAN);
    const size_t slab_b = (size_t) n_span * BLK_B;
    const int n_items = (int) M * n_span;

    for (int item = (int) blockIdx.x; item < n_items; item += (int) gridDim.x) {
        const int row = item / n_span;
        const int sp  = item % n_span;
        const float * yspan = Y + (int64_t) row * K + (int64_t) sp * SPAN;

        float e2 = 0.0f;
        if (tid < SPAN) { const float yv = yspan[tid]; e2 = yv * yv; }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) e2 += __shfl_xor_sync(0xffffffffu, e2, off);
        if ((tid & 31) == 0 && tid < SPAN) S.red_v[tid >> 5] = e2;
        __syncthreads();
        if (tid == 0) {
            float tot = 0.0f;
            for (int w = 0; w < SPAN / 32; ++w) tot += S.red_v[w];
            const float rrms = sqrtf(tot * (1.0f / (float) SPAN));
            S.d_cur = (rrms > 0.0f && isfinite(rrms)) ? ((rrms * 1.05f) / V3_IH4_RMS_Q) : 0.0f;
            S.span_xw = 0.0f; S.span_ww = 0.0f;
        }
        __syncthreads();

        if (S.d_cur == 0.0f) {
            if (tid == 0) {
                uint8_t * blk = dst_slabs + (size_t) (row >> 4) * slab_b + (size_t) sp * BLK_B;
                reinterpret_cast<uint16_t *>(blk)[row & 15] = 0u;
            }
            __syncthreads();
            continue;
        }

        const float d_cur = S.d_cur;
#pragma unroll 1
        for (int ch = 0; ch < SC_N; ++ch) {
            if (tid < 64) {
                const float * ych = yspan + ch * 128;
                const int cp = aif25_pair_to_colpair(tid);
                S.tgt[2 * tid + 0] = ych[2 * cp + 0];
                S.tgt[2 * tid + 1] = ych[2 * cp + 1];
            }
            __syncthreads();

            aif35_viterbi_window_device<USE_EDGES>(S, arg_cta, edges, d_cur, AIF35_V3_ROLL, AIF35_V3_ROLL + 64, -1, -1, false);
            aif35_viterbi_window_device<USE_EDGES>(S, arg_cta, edges, d_cur, 0, 64, S.start_state, S.start_state, false);

            if (tid < 14) {
                uint32_t w = 0u;
                const int bit_lo = tid * 32, bit_hi = bit_lo + 32;
                for (int k = 0; k < 64; ++k) {
                    const uint32_t b7 = ((uint32_t) S.st[k] >> 9) & 127u;
                    const int bit0 = (7 * k + 9) % 448;
                    for (int b = 0; b < 7; ++b) {
                        const int pos = (bit0 + b) % 448;
                        if (pos >= bit_lo && pos < bit_hi && ((b7 >> b) & 1u)) w |= (1u << (pos - bit_lo));
                    }
                }
                uint8_t * blk = dst_slabs + (size_t) (row >> 4) * slab_b + (size_t) sp * BLK_B;
                reinterpret_cast<uint32_t *>(blk + 32u + (size_t) ch * 896u + (size_t) (row & 15) * 56u)[tid] = w;
            }

            float xw_c = 0.0f, ww_c = 0.0f;
            if (tid < 128) {
                const float * ych = yspan + ch * 128;
                const int p = tid >> 1, cp = aif25_pair_to_colpair(p), col_in = 2 * cp + (tid & 1);
                uint32_t u0, u1;
                aif35_decode_u8(S.st[p], u0, u1);
                const float qv = (float) ((tid & 1) ? u1 : u0) - AIF35_V3_IH4_BIAS;
                xw_c = ych[col_in] * qv;
                ww_c = qv * qv;
            }
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                xw_c += __shfl_xor_sync(0xffffffffu, xw_c, off);
                ww_c += __shfl_xor_sync(0xffffffffu, ww_c, off);
            }
            if ((tid & 31) == 0 && tid < 128) {
                S.red_v[tid >> 5] = xw_c;
                S.red_v[4 + (tid >> 5)] = ww_c;
            }
            __syncthreads();
            if (tid == 0) {
                S.span_xw += S.red_v[0] + S.red_v[1] + S.red_v[2] + S.red_v[3];
                S.span_ww += S.red_v[4] + S.red_v[5] + S.red_v[6] + S.red_v[7];
            }
            __syncthreads();
        }
        if (tid == 0) {
            float df = (S.span_ww > 1e-18f) ? (S.span_xw / S.span_ww) : 0.0f;
            if (!isfinite(df)) df = 0.0f;
            uint16_t d_u16 = __half_as_ushort(__float2half_rn(df));
            if ((d_u16 & 0x7FFFu) >= 0x7C00u) d_u16 = (uint16_t) ((d_u16 & 0x8000u) | 0x7BFFu);
            uint8_t * blk = dst_slabs + (size_t) (row >> 4) * slab_b + (size_t) sp * BLK_B;
            reinterpret_cast<uint16_t *>(blk)[row & 15] = d_u16;
        }
        __syncthreads();
    }
}

template <bool USE_EDGES = false>
static __global__ void __launch_bounds__(256, 3) k_v3_aif35_encode_chunk128(
        const float * __restrict__ Y_src,
        int64_t stride_y, int64_t col_off_y,
        const float * __restrict__ d_row,
        const float * __restrict__ G_sub,
        float * __restrict__ q_out,
        uint32_t * __restrict__ w14_out,
        uint8_t * __restrict__ arg_ws,
        const aif25_edges * __restrict__ edges,
        int64_t M, int sub_blk_w,
        const uint8_t * reuse = nullptr,
        int * next_row = nullptr, int lookahead = 16,
        const int * seam_in = nullptr, int * seam_out = nullptr,
        const V3SpanMeta * span_meta = nullptr, int64_t m_per_sp = 0,
        int64_t sp0 = 0, int64_t span_cols = 0, int c_in = 0) {
    __shared__ v3_aif35_smem S;
    const int tid = threadIdx.x;
    uint8_t * arg_cta = arg_ws + (size_t) blockIdx.x * 64u * 512u;
    int strided_row = (int) blockIdx.x;

    while (true) {
        int row;
        if (next_row) {
            if (tid == 0) {
                int r = -1;
                while (true) {
                    const int cand = atomicAdd(next_row, 1);
                    if (cand >= (int) M) { r = -1; break; }
                    if (!reuse || !reuse[cand]) { r = cand; break; }
                }
                S.stolen_row = r;
            }
            __syncthreads();
            row = S.stolen_row;
            if (row < 0) break;
        } else {
            if (strided_row >= (int) M) break;
            row = strided_row;
            strided_row += (int) gridDim.x;
            if (reuse && reuse[row]) continue;
        }

        const float * row_G_sub = G_sub;
        int row_sbw = sub_blk_w;
        int64_t y_row = row;
        int64_t y_col = col_off_y;
        if (span_meta && m_per_sp > 0) {
            const int sp_local = row / (int) m_per_sp;
            const int r_in = row - sp_local * (int) m_per_sp;
            const V3SpanMeta sm = span_meta[sp_local];
            row_G_sub = sm.G_sub;
            row_sbw = sm.sbw;
            if (span_cols > 0) {
                y_row = r_in;
                y_col = (sp0 + (int64_t) sp_local) * span_cols + (int64_t) c_in * 128;
            }
        }

        const float d_cur = d_row[row];
        if (d_cur <= 0.0f) {
            if (tid < 128) q_out[(size_t) row * 128u + tid] = 0.0f;
            if (tid < 14)  w14_out[(size_t) row * 14u + tid] = 0u;
            if (seam_out && tid == 0) seam_out[row] = 0;
            __syncthreads();
            continue;
        }

        const float * ych = Y_src + (size_t) y_row * (size_t) stride_y + (size_t) y_col;
        if (tid < 64) {
            const int cp = aif25_pair_to_colpair(tid);
            const float v0 = ych[2 * cp + 0];
            const float v1 = ych[2 * cp + 1];
            S.tgt[2 * tid + 0]      = v0;
            S.tgt[2 * tid + 1]      = v1;
            S.w_orig_p[2 * tid + 0] = v0;
            S.w_orig_p[2 * tid + 1] = v1;
        }
        __syncthreads();

        int ring;
        if (seam_in) {
            ring = seam_in[row];
        } else {
            aif35_viterbi_window_device<USE_EDGES>(S, arg_cta, edges, d_cur, AIF35_V3_ROLL, AIF35_V3_ROLL + 64, -1, -1, false);
            ring = S.start_state;
            if (seam_out && tid == 0) seam_out[row] = ring;
        }

        if (row_G_sub && (row_sbw == 8 || row_sbw == 16 || row_sbw == 32)) {
            const int spb = row_sbw / 2;
            const int nsb = 128 / row_sbw;
            int cur_in = ring;
#pragma unroll 1
            for (int sb = 0; sb < nsb; ++sb) {
                const int p_lo  = sb * spb;
                const int p_hi  = p_lo + spb;
                const int p_end = min(64, p_hi + lookahead);
                const int s_out = (p_end == 64) ? ring : -1;
                aif35_viterbi_window_device<USE_EDGES>(S, arg_cta, edges, d_cur, p_lo, p_end, cur_in, s_out, true);
                if (tid < spb) {
                    const uint16_t stv = S.win_st[tid];
                    S.st[p_lo + tid] = stv;
                    uint32_t u0, u1;
                    aif35_decode_u8(stv, u0, u1);
                    S.q_p[2 * (p_lo + tid) + 0] = (float) u0 - AIF35_V3_IH4_BIAS;
                    S.q_p[2 * (p_lo + tid) + 1] = (float) u1 - AIF35_V3_IH4_BIAS;
                }
                __syncthreads();
                cur_in = (int) (S.win_st[spb - 1] >> 7);
                const int c_lo = sb * row_sbw;
                const int c_hi = c_lo + row_sbw;
                if (c_hi < 128 && tid >= c_hi && tid < 128) {
                    float acc = S.tgt[tid];
                    for (int b = c_lo; b < c_hi; ++b) {
                        acc = fmaf(S.w_orig_p[b] - d_cur * S.q_p[b], row_G_sub[b * 128 + tid], acc);
                    }
                    S.tgt[tid] = acc;
                }
                __syncthreads();
            }
        } else {
            aif35_viterbi_window_device<USE_EDGES>(S, arg_cta, edges, d_cur, 0, 64, ring, ring, false);
        }

        if (tid < 14) {
            uint32_t w = 0u;
            const int bit_lo = tid * 32, bit_hi = bit_lo + 32;
            for (int k = 0; k < 64; ++k) {
                const uint32_t b7 = ((uint32_t) S.st[k] >> 9) & 127u;
                const int bit0 = (7 * k + 9) % 448;
                for (int b = 0; b < 7; ++b) {
                    const int pos = (bit0 + b) % 448;
                    if (pos >= bit_lo && pos < bit_hi && ((b7 >> b) & 1u)) w |= (1u << (pos - bit_lo));
                }
            }
            w14_out[(size_t) row * 14u + tid] = w;
        }
        if (tid < 128) {
            const int p = tid >> 1, cp = aif25_pair_to_colpair(p), col_in = 2 * cp + (tid & 1);
            uint32_t u0, u1;
            aif35_decode_u8(S.st[p], u0, u1);
            q_out[(size_t) row * 128u + col_in] = (float) ((tid & 1) ? u1 : u0) - AIF35_V3_IH4_BIAS;
        }
        __syncthreads();
    }
}

static __global__ void __launch_bounds__(128) k_v3_aif35_init_span_scale(
        const float * __restrict__ Y, float * __restrict__ d_row, uint16_t * __restrict__ d_du,
        int64_t M_eff, int64_t K, int64_t sp, int span,
        uint16_t * __restrict__ d_init_du = nullptr, int64_t m_per_sp = 0) {
    __shared__ float s_red[4];
    const int tid = threadIdx.x;
    const int64_t b_row = blockIdx.x;
    if (b_row >= M_eff) return;
    const int64_t sp_local = (m_per_sp > 0) ? (b_row / m_per_sp) : 0;
    const int64_t row_in = (m_per_sp > 0) ? (b_row - sp_local * m_per_sp) : b_row;
    const float * ys = Y + row_in * K + (sp + sp_local) * span;
    float e2 = 0.0f;
    for (int i = tid; i < span; i += 128) { const float v = ys[i]; e2 += v * v; }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) e2 += __shfl_xor_sync(0xffffffffu, e2, off);
    if ((tid & 31) == 0) s_red[tid >> 5] = e2;
    __syncthreads();
    if (tid == 0) {
        const float tot = s_red[0] + s_red[1] + s_red[2] + s_red[3];
        const float rrms = sqrtf(tot * (1.0f / (float) span));
        const float d0 = (rrms > 1e-18f && isfinite(rrms)) ? ((rrms * 1.05f) / V3_IH4_RMS_Q) : 0.0f;
        uint16_t du = (d0 > 0.0f) ? __half_as_ushort(__float2half_rn(d0)) : 0u;
        if ((du & 0x7FFFu) >= 0x7C00u) du = 0x7BFFu;
        if (d_du) d_du[b_row] = du;
        if (d_init_du) d_init_du[b_row] = du;
        d_row[b_row] = __half2float(__ushort_as_half(du));
    }
}

static __global__ void __launch_bounds__(128) k_v3_aif35_mm_accept_if_better(
        const float * __restrict__ E_best, const float * __restrict__ G_best,
        const float * __restrict__ E_cand, const float * __restrict__ G_cand,
        const float * __restrict__ q_cand, const uint32_t * __restrict__ w14_cand,
        float * __restrict__ q_best, uint32_t * __restrict__ w14_best,
        int64_t M,
        const uint8_t * __restrict__ pass_skip = nullptr,
        const uint8_t * __restrict__ mm_active_sp = nullptr,
        int64_t m_per_sp = 0,
        unsigned long long * timers_cnt = nullptr) {
    __shared__ float s_red[8];
    const int64_t row = blockIdx.x;
    const int tid = threadIdx.x;
    if (row >= M) return;
    const int64_t sp_local = (m_per_sp > 0) ? (row / m_per_sp) : 0;
    if ((pass_skip && pass_skip[row]) || (mm_active_sp && !mm_active_sp[sp_local])) return;
    float lb = E_best[row * 128 + tid] * G_best[row * 128 + tid];
    float lc = E_cand[row * 128 + tid] * G_cand[row * 128 + tid];
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        lb += __shfl_xor_sync(0xffffffffu, lb, off);
        lc += __shfl_xor_sync(0xffffffffu, lc, off);
    }
    if ((tid & 31) == 0) { s_red[tid >> 5] = lb; s_red[4 + (tid >> 5)] = lc; }
    __syncthreads();
    const float tlb = s_red[0] + s_red[1] + s_red[2] + s_red[3];
    const float tlc = s_red[4] + s_red[5] + s_red[6] + s_red[7];
    if (timers_cnt && tid == 0) {
        atomicAdd(timers_cnt + 2, 1ULL);
        if (tlc < tlb) atomicAdd(timers_cnt + 3, 1ULL);
    }
    if (tlc < tlb) {
        q_best[row * 128 + tid] = q_cand[row * 128 + tid];
        if (tid < 14) w14_best[row * 14 + tid] = w14_cand[row * 14 + tid];
    }
}

static __global__ void __launch_bounds__(128) k_v3_aif35_store_chunk_w14_q(
        const float * __restrict__ q_ch,
        const uint32_t * __restrict__ w14_ch,
        float * __restrict__ q_all,
        uint8_t * __restrict__ dst_slabs,
        int64_t M_eff, int64_t K, int64_t sp, int c_in, int span,
        const uint8_t * __restrict__ pass_skip = nullptr, int64_t m_per_sp = 0) {
    const int64_t b_row = blockIdx.x;
    const int tid = threadIdx.x;
    if (b_row >= M_eff) return;
    if (pass_skip && pass_skip[b_row]) return;
    const int64_t sp_local = (m_per_sp > 0) ? (b_row / m_per_sp) : 0;
    const int64_t row_in = (m_per_sp > 0) ? (b_row - sp_local * m_per_sp) : b_row;
    const int64_t sp_use = sp + sp_local;
    const int64_t ch = sp_use * (span / 128) + c_in;
    q_all[row_in * K + ch * 128 + tid] = q_ch[b_row * 128 + tid];
    if (tid < 14) {
        const size_t blk_b = (span == 256) ? (size_t) AIF35_V3_SPAN256_BYTES : (size_t) AIF35_V3_SPAN128_BYTES;
        const size_t slab_b = (size_t) (K / span) * blk_b;
        uint8_t * blk = dst_slabs + (size_t) (row_in >> 4) * slab_b + (size_t) sp_use * blk_b;
        reinterpret_cast<uint32_t *>(blk + 32u + (size_t) c_in * 896u + (size_t) (row_in & 15) * 56u)[tid] =
            w14_ch[b_row * 14 + tid];
    }
}

static __global__ void __launch_bounds__(128) k_v3_aif35_pass_select(
        uint8_t * __restrict__ dst_slabs,
        float * __restrict__ qf_all,
        float * __restrict__ d_row,
        const uint16_t * __restrict__ cur_du,
        const double * __restrict__ cur_j,
        uint16_t * __restrict__ best_du,
        double * __restrict__ best_j,
        float * __restrict__ best_qf,
        uint32_t * __restrict__ best_w14,
        int64_t M_eff, int64_t K, int64_t sp, int span, int mode,
        const uint8_t * __restrict__ pass_skip = nullptr, int64_t m_per_sp = 0) {
    // mode: 0 = single-pass (just store dh), 1 = save pass 0 to best_*, 2 = final select min(cur_j, best_j)
    __shared__ uint8_t s_cur_wins;
    const int64_t b_row = blockIdx.x;
    const int tid = threadIdx.x;
    if (b_row >= M_eff) return;
    if (mode == 2 && pass_skip && pass_skip[b_row]) return;

    const int64_t sp_local = (m_per_sp > 0) ? (b_row / m_per_sp) : 0;
    const int64_t row_in = (m_per_sp > 0) ? (b_row - sp_local * m_per_sp) : b_row;
    const int64_t sp_use = sp + sp_local;

    const int sc_n = span / 128;
    const size_t blk_b = (span == 256) ? (size_t) AIF35_V3_SPAN256_BYTES : (size_t) AIF35_V3_SPAN128_BYTES;
    const size_t slab_b = (size_t) (K / span) * blk_b;
    uint8_t * blk = dst_slabs + (size_t) (row_in >> 4) * slab_b + (size_t) sp_use * blk_b;
    const int rr = (int) (row_in & 15);

    if (mode == 0) {
        if (tid == 0) reinterpret_cast<uint16_t *>(blk)[rr] = cur_du[b_row];
        return;
    }
    if (mode == 1) {
        if (tid == 0) {
            const uint16_t du = cur_du[b_row];
            best_du[b_row] = du;
            best_j[b_row] = cur_j[b_row];
            reinterpret_cast<uint16_t *>(blk)[rr] = du;
        }
        for (int i = tid; i < span; i += 128) {
            best_qf[b_row * (int64_t) span + i] = qf_all[row_in * K + sp_use * (int64_t) span + i];
        }
        if (tid < sc_n * 14) {
            const int u = tid / 14;
            const int wi = tid % 14;
            best_w14[b_row * (int64_t) (sc_n * 14) + tid] =
                reinterpret_cast<const uint32_t *>(blk + 32u + (size_t) u * 896u + (size_t) rr * 56u)[wi];
        }
        return;
    }

    if (tid == 0) {
        s_cur_wins = (cur_j[b_row] < best_j[b_row]) ? 1u : 0u;
    }
    __syncthreads();
    if (s_cur_wins != 0u) {
        if (tid == 0) {
            const uint16_t du = cur_du[b_row];
            best_du[b_row] = du;
            best_j[b_row] = cur_j[b_row];
            reinterpret_cast<uint16_t *>(blk)[rr] = du;
            d_row[b_row] = __half2float(__ushort_as_half(du));
        }
    } else {
        if (tid == 0) {
            const uint16_t du = best_du[b_row];
            reinterpret_cast<uint16_t *>(blk)[rr] = du;
            d_row[b_row] = __half2float(__ushort_as_half(du));
        }
        for (int i = tid; i < span; i += 128) {
            qf_all[row_in * K + sp_use * (int64_t) span + i] = best_qf[b_row * (int64_t) span + i];
        }
        if (tid < sc_n * 14) {
            const int u = tid / 14;
            const int wi = tid % 14;
            reinterpret_cast<uint32_t *>(blk + 32u + (size_t) u * 896u + (size_t) rr * 56u)[wi] =
                best_w14[b_row * (int64_t) (sc_n * 14) + tid];
        }
    }
}

// =================================================================================================
// 4. AI6.5NL v8 Zero-Spill GPU Encoder
// =================================================================================================
static __device__ __forceinline__ int dev_ai65_nearest_mag45(float ax) {
    const int idx = __float2int_rz(ax * 2.0f);
    if (idx >= 255) return 44;
    if (idx <= 0)   return 0;
    return (int) c_ai65_nearest256[idx];
}

static __device__ __forceinline__ int dev_ai65_nearest_bonus11(float ax) {
    int best = 0;
    float best_d = fabsf(ax - (float) c_ai65_bonus11[0]);
#pragma unroll
    for (int j = 1; j < 11; ++j) {
        const float d = fabsf(ax - (float) c_ai65_bonus11[j]);
        if (d < best_d) { best_d = d; best = j; }
    }
    return best;
}

static __device__ __forceinline__ uint32_t dev_ai65_quant_pair(
        float a0, float a1, float inv_d, int & q0_out, int & q1_out) {
    const float x0 = a0 * inv_d, x1 = a1 * inv_d;
    const int m0 = dev_ai65_nearest_mag45(x0), m1 = dev_ai65_nearest_mag45(x1);
    int q0 = (int) c_ai65_mag45[m0], q1 = (int) c_ai65_mag45[m1];
    uint32_t u11 = (uint32_t) (m1 * 45 + m0);
    if (x0 >= 124.0f || x1 >= 124.0f) {
        float best_e = (x0 - (float) q0) * (x0 - (float) q0) + (x1 - (float) q1) * (x1 - (float) q1);
        if (x0 >= 124.0f) {
            const int j = dev_ai65_nearest_bonus11(x1), c1 = (int) c_ai65_bonus11[j];
            const float e = (x0 - 127.0f) * (x0 - 127.0f) + (x1 - (float) c1) * (x1 - (float) c1);
            if (e < best_e) { best_e = e; q0 = 127; q1 = c1; u11 = 2025u + (uint32_t) j; }
        }
        if (x1 >= 124.0f) {
            const int j = dev_ai65_nearest_bonus11(x0), c0 = (int) c_ai65_bonus11[j];
            const float e = (x0 - (float) c0) * (x0 - (float) c0) + (x1 - 127.0f) * (x1 - 127.0f);
            if (e < best_e) { best_e = e; q0 = c0; q1 = 127; u11 = 2036u + (uint32_t) j; }
        }
        if (x0 >= 124.0f && x1 >= 124.0f) {
            const float e = (x0 - 127.0f) * (x0 - 127.0f) + (x1 - 127.0f) * (x1 - 127.0f);
            if (e < best_e) { q0 = 127; q1 = 127; u11 = 2047u; }
        }
    }
    q0_out = q0; q1_out = q1;
    return u11;
}

static __device__ __forceinline__ void dev_reduce64_sum3(float & a, float & b, float & c, float s_red[6], int tid) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        a += __shfl_xor_sync(0xffffffffu, a, off);
        b += __shfl_xor_sync(0xffffffffu, b, off);
        c += __shfl_xor_sync(0xffffffffu, c, off);
    }
    const int warp = tid >> 5;
    if ((tid & 31) == 0) { s_red[warp * 3 + 0] = a; s_red[warp * 3 + 1] = b; s_red[warp * 3 + 2] = c; }
    __syncthreads();
    a = s_red[0] + s_red[3]; b = s_red[1] + s_red[4]; c = s_red[2] + s_red[5];
    __syncthreads();
}

static __global__ void __launch_bounds__(64, 8) k_v3_ai65nl_encode_chunk(
        const float * __restrict__ Y, const float * __restrict__ W_rot_orig,
        uint8_t * __restrict__ dst_slabs, float * __restrict__ err_blk,
        int64_t M, int64_t K, int64_t ch0, int64_t nch_batch) {
    __shared__ float s_red[6];
    __shared__ uint32_t s_code[64];
    const int tid = threadIdx.x;
    const int64_t row = (int64_t) blockIdx.x, ch = ch0 + (int64_t) blockIdx.y;
    if (row >= M || ch >= ch0 + nch_batch) return;

    const float * y128 = Y + row * K + ch * 128;
    const float v0 = y128[2 * tid + 0], v1 = y128[2 * tid + 1];
    const float a0 = fabsf(v0), a1 = fabsf(v1);
    float sum2 = a0 * a0 + a1 * a1, amax = fmaxf(a0, a1);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sum2 += __shfl_xor_sync(0xffffffffu, sum2, off);
        amax  = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    }
    if ((tid & 31) == 0) { s_red[(tid >> 5) * 2 + 0] = sum2; s_red[(tid >> 5) * 2 + 1] = amax; }
    __syncthreads();
    sum2 = s_red[0] + s_red[2]; amax = fmaxf(s_red[1], s_red[3]);
    __syncthreads();

    uint16_t best_dh = 0u; float best_df = 0.0f;
    if (sum2 > 0.0f) {
        const float rms = sqrtf(sum2 * (1.0f / 128.0f));
        const float s_init = rms / 42.3610f, s_max = amax / 127.0f;
        const float lo = fminf(s_init * 0.72f, s_max * 0.85f), hi = fmaxf(s_init * 1.32f, s_max * 1.05f);
        float best_err = 1e38f;
        for (int step = 0; step < 21; ++step) {
            uint16_t dh = __half_as_ushort(__float2half_rn(lo + (hi - lo) * ((float) step * (1.0f / 20.0f))));
            if ((dh & 0x7FFFu) >= 0x7C00u) dh = 0x7BFFu;
            for (int it = 0; it < 2; ++it) {
                const float d = __half2float(__ushort_as_half(dh));
                if (!(d > 0.0f)) break;
                int q0, q1;
                (void) dev_ai65_quant_pair(a0, a1, 1.0f / d, q0, q1);
                const float e0 = a0 - (float) q0 * d, e1 = a1 - (float) q1 * d;
                float err = e0 * e0 + e1 * e1, num = a0 * (float) q0 + a1 * (float) q1, den = (float) (q0 * q0 + q1 * q1);
                dev_reduce64_sum3(err, num, den, s_red, tid);
                if (err < best_err) { best_err = err; best_dh = dh; best_df = d; }
                if (!(den > 0.0f)) break;
                uint16_t dh2 = __half_as_ushort(__float2half_rn(num / den));
                if ((dh2 & 0x7FFFu) >= 0x7C00u) dh2 = 0x7BFFu;
                if (dh2 == dh) break;
                dh = dh2;
            }
        }
        const int center = (int) best_dh;
        for (int delta = -4; delta <= 4; ++delta) {
            if (delta == 0) continue;
            const int ci = center + delta;
            if (ci <= 0 || ci >= 0x7BFF) continue;
            const uint16_t dh = (uint16_t) ci;
            const float d = __half2float(__ushort_as_half(dh));
            if (!(d > 0.0f)) continue;
            int q0, q1;
            (void) dev_ai65_quant_pair(a0, a1, 1.0f / d, q0, q1);
            const float e0 = a0 - (float) q0 * d, e1 = a1 - (float) q1 * d;
            float err = e0 * e0 + e1 * e1, z0 = 0.0f, z1 = 0.0f;
            dev_reduce64_sum3(err, z0, z1, s_red, tid);
            if (err < best_err) { best_err = err; best_dh = dh; best_df = d; }
        }
    }
    int q0 = 0, q1 = 0; uint32_t u11 = 0u;
    if (best_df > 0.0f) u11 = dev_ai65_quant_pair(a0, a1, 1.0f / best_df, q0, q1);
    const uint32_t s0 = (v0 < 0.0f) ? 1u : 0u, s1 = (v1 < 0.0f) ? 1u : 0u;
    s_code[tid] = (s1 << 12) | (s0 << 11) | (u11 & 0x7FFu);
    __syncthreads();

    const int64_t g = row >> 4, nch = K / 128;
    const int r = (int) (row & 15);
    uint8_t * unit = dst_slabs + (size_t) g * (size_t) nch * 1696u + (size_t) ch * 1696u;
    const size_t d_off = (ch & 1) ? 0u : 1664u, w_off = (ch & 1) ? 32u : 0u;
    if (tid == 0) reinterpret_cast<uint16_t *>(unit + d_off)[r] = best_dh;
    if (tid < 26) {
        const int h = (tid >= 13) ? 1 : 0, wi = tid - h * 13;
        const int bit_lo = wi * 32, bit_hi = bit_lo + 32;
        uint32_t word = 0u;
        for (int p = 0; p < 32; ++p) {
            const int bpos = p * 13;
            if (bpos + 13 <= bit_lo || bpos >= bit_hi) continue;
            const uint32_t code = s_code[h * 32 + p];
            const int sh = bpos - bit_lo;
            word |= (sh >= 0) ? (code << sh) : (code >> (-sh));
        }
        reinterpret_cast<uint32_t *>(unit + w_off)[(h * 13 + wi) * 16 + r] = word;
    }
    if (err_blk) {
        err_blk[row * 128 + 2 * tid + 0] = W_rot_orig[row * K + ch * 128 + 2 * tid + 0] - (s0 ? -(float) q0 : (float) q0) * best_df;
        err_blk[row * 128 + 2 * tid + 1] = W_rot_orig[row * K + ch * 128 + 2 * tid + 1] - (s1 ? -(float) q1 : (float) q1) * best_df;
    }
}

// =================================================================================================
// 4B. AI6.5NL Intra-128 Exact 2x2 Pairwise LDLQ Zero-Spill GPU Kernel (matches CPU bit-for-bit!)
// =================================================================================================
static __device__ __forceinline__ uint32_t dev_ai65_quant_pair_w(
        float v0, float v1, float inv_d, float wt0, float wt1, int & q0_s, int & q1_s) {
    const uint32_t s0 = (v0 < 0.0f) ? 1u : 0u;
    const uint32_t s1 = (v1 < 0.0f) ? 1u : 0u;
    const float x0 = fabsf(v0) * inv_d, x1 = fabsf(v1) * inv_d;
    const int m0 = dev_ai65_nearest_mag45(x0), m1 = dev_ai65_nearest_mag45(x1);
    int q0 = (int) c_ai65_mag45[m0], q1 = (int) c_ai65_mag45[m1];
    uint32_t u11 = (uint32_t) (m1 * 45 + m0);
    if (x0 >= 124.0f || x1 >= 124.0f) {
        float best_e = wt0 * (x0 - (float) q0) * (x0 - (float) q0) + wt1 * (x1 - (float) q1) * (x1 - (float) q1);
        if (x0 >= 124.0f) {
            const int j = dev_ai65_nearest_bonus11(x1), c1 = (int) c_ai65_bonus11[j];
            const float e = wt0 * (x0 - 127.0f) * (x0 - 127.0f) + wt1 * (x1 - (float) c1) * (x1 - (float) c1);
            if (e < best_e) { best_e = e; q0 = 127; q1 = c1; u11 = 2025u + (uint32_t) j; }
        }
        if (x1 >= 124.0f) {
            const int j = dev_ai65_nearest_bonus11(x0), c0 = (int) c_ai65_bonus11[j];
            const float e = wt0 * (x0 - (float) c0) * (x0 - (float) c0) + wt1 * (x1 - 127.0f) * (x1 - 127.0f);
            if (e < best_e) { best_e = e; q0 = c0; q1 = 127; u11 = 2036u + (uint32_t) j; }
        }
        if (x0 >= 124.0f && x1 >= 124.0f) {
            const float e = wt0 * (x0 - 127.0f) * (x0 - 127.0f) + wt1 * (x1 - 127.0f) * (x1 - 127.0f);
            if (e < best_e) { q0 = 127; q1 = 127; u11 = 2047u; }
        }
    }
    q0_s = s0 ? -q0 : q0;
    q1_s = s1 ? -q1 : q1;
    return (s1 << 12) | (s0 << 11) | u11;
}

static __global__ void __launch_bounds__(128, 4) k_v3_ai65nl_encode_chunk_ldlq(
        const float * __restrict__ Y,
        const float * __restrict__ W_rot_orig,
        const float * __restrict__ G_pair,   // [128 x 128]
        const float * __restrict__ D_pair,   // [128]
        uint8_t * __restrict__ dst_slabs,
        float * __restrict__ err_blk,
        int64_t M, int64_t K, int64_t ch) {
    __shared__ float s_y[128];
    __shared__ float s_y0[128];
    __shared__ float s_dp[128];
    __shared__ float s_red[12];
    __shared__ uint32_t s_code[64];
    __shared__ float s_e01[2];
    __shared__ uint16_t s_dh;
    __shared__ float s_df;

    const int tid = threadIdx.x;
    const int64_t row = (int64_t) blockIdx.x;
    if (row >= M) return;

    const float * y128 = Y + row * K + ch * 128;
    const float val = y128[tid];
    s_y[tid]  = val;
    s_y0[tid] = val;
    s_dp[tid] = D_pair ? D_pair[tid] : 1.0f;

    float sum2 = val * val, amax = fabsf(val);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sum2 += __shfl_xor_sync(0xffffffffu, sum2, off);
        amax  = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    }
    if ((tid & 31) == 0) {
        s_red[(tid >> 5) * 2 + 0] = sum2;
        s_red[(tid >> 5) * 2 + 1] = amax;
    }
    __syncthreads();
    sum2 = s_red[0] + s_red[2] + s_red[4] + s_red[6];
    amax = fmaxf(fmaxf(s_red[1], s_red[3]), fmaxf(s_red[5], s_red[7]));
    __syncthreads();

    // Scale search (64 active threads = 64 pairs, weighted by D_pair!)
    if (tid == 0) { s_dh = 0u; s_df = 0.0f; }
    __syncthreads();

    if (sum2 > 0.0f) {
        const float rms = sqrtf(sum2 * (1.0f / 128.0f));
        const float s_init = rms / 42.3610f, s_max = amax / 127.0f;
        const float lo = fminf(s_init * 0.72f, s_max * 0.85f);
        const float hi = fmaxf(s_init * 1.32f, s_max * 1.05f);
        const float v0 = (tid < 64) ? s_y0[2 * tid + 0] : 0.0f;
        const float v1 = (tid < 64) ? s_y0[2 * tid + 1] : 0.0f;
        const float w0 = (tid < 64) ? s_dp[2 * tid + 0] : 0.0f;
        const float w1 = (tid < 64) ? s_dp[2 * tid + 1] : 0.0f;

        uint16_t best_dh = 0u;
        float best_df = 0.0f, best_err = 1e38f;

        auto eval_dh_all = [&](uint16_t dh, float & out_err, float & out_num, float & out_den) {
            const float d = __half2float(__ushort_as_half(dh));
            float e = 0.0f, nm = 0.0f, dn = 0.0f;
            if (d > 0.0f && tid < 64) {
                int q0, q1;
                (void) dev_ai65_quant_pair_w(v0, v1, 1.0f / d, w0, w1, q0, q1);
                const float e0 = v0 - (float) q0 * d;
                const float e1 = v1 - (float) q1 * d;
                e  = w0 * e0 * e0 + w1 * e1 * e1;
                nm = w0 * v0 * (float) q0 + w1 * v1 * (float) q1;
                dn = w0 * (float) (q0 * q0) + w1 * (float) (q1 * q1);
            }
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                e  += __shfl_xor_sync(0xffffffffu, e, off);
                nm += __shfl_xor_sync(0xffffffffu, nm, off);
                dn += __shfl_xor_sync(0xffffffffu, dn, off);
            }
            const int wp = tid >> 5;
            if ((tid & 31) == 0 && wp < 2) {
                s_red[wp * 3 + 0] = e;
                s_red[wp * 3 + 1] = nm;
                s_red[wp * 3 + 2] = dn;
            }
            __syncthreads();
            out_err = (d > 0.0f) ? (s_red[0] + s_red[3]) : 1e38f;
            out_num = s_red[1] + s_red[4];
            out_den = s_red[2] + s_red[5];
            __syncthreads();
        };

        for (int step = 0; step < 21; ++step) {
            uint16_t dh = __half_as_ushort(__float2half_rn(lo + (hi - lo) * ((float) step * (1.0f / 20.0f))));
            if ((dh & 0x7FFFu) >= 0x7C00u) dh = 0x7BFFu;
            for (int it = 0; it < 2; ++it) {
                float err, num, den;
                eval_dh_all(dh, err, num, den);
                if (err < best_err) { best_err = err; best_dh = dh; best_df = __half2float(__ushort_as_half(dh)); }
                if (!(den > 0.0f) || !(num > 0.0f)) break;
                uint16_t dh2 = __half_as_ushort(__float2half_rn(num / den));
                if ((dh2 & 0x7FFFu) >= 0x7C00u) dh2 = 0x7BFFu;
                if (dh2 == dh) break;
                dh = dh2;
            }
        }
        const int center = (int) best_dh;
        for (int delta = -4; delta <= 4; ++delta) {
            if (delta == 0) continue;
            const int ci = center + delta;
            if (ci <= 0 || ci >= 0x7BFF) continue;
            float err, num, den;
            eval_dh_all((uint16_t) ci, err, num, den);
            if (err < best_err) { best_err = err; best_dh = (uint16_t) ci; best_df = __half2float(__ushort_as_half(best_dh)); }
        }
        if (!(best_df > 0.0f)) {
            best_dh = __half_as_ushort(__float2half_rn(amax / 127.0f));
            if ((best_dh & 0x7FFFu) >= 0x7C00u) best_dh = 0x7BFFu;
            best_df = __half2float(__ushort_as_half(best_dh));
        }
        if (tid == 0) { s_dh = best_dh; s_df = best_df; }
    }
    __syncthreads();

    const float best_df = s_df;
    const float inv_d = (best_df > 0.0f) ? (1.0f / best_df) : 0.0f;

    // 64-step exact forward pairwise LDLQ inside the 128-col chunk!
    for (int p = 0; p < 64; ++p) {
        const int c0 = 2 * p, c1 = 2 * p + 1;
        if (tid == 0) {
            int q0 = 0, q1 = 0;
            uint32_t code = 0u;
            if (best_df > 0.0f) {
                code = dev_ai65_quant_pair_w(s_y[c0], s_y[c1], inv_d, s_dp[c0], s_dp[c1], q0, q1);
            }
            s_code[p] = code;
            const float wh0 = (float) q0 * best_df;
            const float wh1 = (float) q1 * best_df;
            s_e01[0] = s_y0[c0] - wh0;
            s_e01[1] = s_y0[c1] - wh1;
            if (err_blk && W_rot_orig) {
                err_blk[row * 128 + c0] = W_rot_orig[row * K + ch * 128 + c0] - wh0;
                err_blk[row * 128 + c1] = W_rot_orig[row * K + ch * 128 + c1] - wh1;
            }
        }
        __syncthreads();
        if (G_pair && tid > c1) {
            s_y[tid] = fmaf(s_e01[0], G_pair[c0 * 128 + tid], fmaf(s_e01[1], G_pair[c1 * 128 + tid], s_y[tid]));
        }
        __syncthreads();
    }

    // Write packed AI65NL unit (mirrored layout)
    const int64_t g = row >> 4, nch = K / 128;
    const int r = (int) (row & 15);
    uint8_t * unit = dst_slabs + (size_t) g * (size_t) nch * 1696u + (size_t) ch * 1696u;
    const size_t d_off = (ch & 1) ? 0u : 1664u;
    const size_t w_off = (ch & 1) ? 32u : 0u;
    if (tid == 0) reinterpret_cast<uint16_t *>(unit + d_off)[r] = s_dh;
    if (tid < 26) {
        const int h  = (tid < 13) ? 0 : 1;
        const int wi = (tid < 13) ? tid : (tid - 13);
        const int bit_lo = wi * 32, bit_hi = bit_lo + 32;
        uint32_t acc = 0u;
        for (int p = 0; p < 32; ++p) {
            const int bpos = p * 13;
            if (bpos + 13 <= bit_lo || bpos >= bit_hi) continue;
            const uint32_t code = s_code[h * 32 + p];
            const int sh = bpos - bit_lo;
            acc |= (sh >= 0) ? (code << sh) : (code >> (-sh));
        }
        uint32_t * words = reinterpret_cast<uint32_t *>(unit + w_off);
        words[(h * 13 + wi) * 16 + r] = acc;
    }
}

// =================================================================================================
// 4B2. AI8H Intra-128 Scalar LDLQ Zero-Spill GPU Kernel (matches ggml-ai8h-impl.h wire layout!)
// =================================================================================================
static __device__ __forceinline__ int8_t dev_ai8h_round_clamp_i8(float v) {
    int q = __float2int_rn(v);
    if (q >  127) q =  127;
    if (q < -127) q = -127;
    return (int8_t) q;
}

static __global__ void __launch_bounds__(128, 4) k_v3_ai8h_encode_chunk(
        const float * __restrict__ Y,
        const float * __restrict__ W_rot_orig,
        const float * __restrict__ G_scalar, // [128 x 128] for single chunk ch0, or nullptr
        const float * __restrict__ D_scalar, // [128] for single chunk ch0, or nullptr
        uint8_t * __restrict__ dst_slabs,
        float * __restrict__ err_blk,
        int64_t M, int64_t K, int64_t ch0) {
    __shared__ float    s_y[128];
    __shared__ float    s_y0[128];
    __shared__ float    s_f[128];
    __shared__ float    s_amax_sub[4];
    __shared__ float    s_dopt[4];
    __shared__ float    s_red[12];
    __shared__ double   s_dred[8];
    __shared__ double   s_cand_j;
    __shared__ int      s_m_cand[4];
    __shared__ int      s_m_best[4];
    __shared__ int8_t   s_q[128];
    __shared__ int8_t   s_q_cand[128];
    __shared__ float    s_ec;
    __shared__ float    s_max_need;
    __shared__ bool     s_clipped;
    __shared__ uint16_t s_dh;
    __shared__ uint16_t s_cand_dh;
    __shared__ float    s_df;

    const int tid = threadIdx.x;
    const int j = tid >> 5;
    const int lane = tid & 31;
    const int64_t row = (int64_t) blockIdx.x;
    const int64_t ch  = ch0 + (int64_t) blockIdx.y;
    if (row >= M) return;

    const float * y128 = Y + row * K + ch * 128;
    const float val = y128[tid];
    s_y[tid]  = val;
    s_y0[tid] = val;

    const float d_raw = (D_scalar && isfinite(D_scalar[tid])) ? fmaxf(0.0f, D_scalar[tid]) : 1.0f;
    float d_warp = d_raw;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) d_warp += __shfl_xor_sync(0xffffffffu, d_warp, off);
    if (lane == 0) s_red[j] = d_warp;

    float amax_j = fabsf(val);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax_j = fmaxf(amax_j, __shfl_xor_sync(0xffffffffu, amax_j, off));
    if (lane == 0) s_amax_sub[j] = amax_j;
    __syncthreads();

    const float d_sum = s_red[0] + s_red[1] + s_red[2] + s_red[3];
    const float wt = (D_scalar && d_sum > 0.0f) ? (d_raw * (128.0f / d_sum)) : 1.0f;
    const float amax = fmaxf(fmaxf(s_amax_sub[0], s_amax_sub[1]), fmaxf(s_amax_sub[2], s_amax_sub[3]));
    if (tid == 0) {
        s_dh = 0u; s_df = 0.0f;
        for (int k = 0; k < 4; ++k) s_m_best[k] = 16;
    }
    __syncthreads();

    if (amax > 0.0f && isfinite(amax)) {
        static constexpr float kClips[6] = { 1.00f, 0.96f, 0.92f, 0.88f, 0.84f, 0.80f };
        const float aj = s_amax_sub[j];
        float best_sub_d = 0.0f;
        if (aj > 0.0f && isfinite(aj)) {
            best_sub_d = aj / 127.0f;
            float best_sub_sse = 1e38f;
#pragma unroll
            for (int c = 0; c < 6; ++c) {
                float d = (aj * kClips[c]) / 127.0f;
                if (!(d > 0.0f)) continue;
                const float inv0 = 1.0f / d;
                const int8_t q0 = dev_ai8h_round_clamp_i8(val * inv0);
                float sum_wq = wt * val * (float) q0;
                float sum_qq = wt * (float) ((int) q0 * (int) q0);
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    sum_wq += __shfl_xor_sync(0xffffffffu, sum_wq, off);
                    sum_qq += __shfl_xor_sync(0xffffffffu, sum_qq, off);
                }
                if (sum_qq > 0.0f && sum_wq > 0.0f) d = sum_wq / sum_qq;
                const float inv1 = 1.0f / d;
                const int8_t q1 = dev_ai8h_round_clamp_i8(val * inv1);
                const float diff = val - d * (float) q1;
                float sse = wt * diff * diff;
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) sse += __shfl_xor_sync(0xffffffffu, sse, off);
                if (sse < best_sub_sse) {
                    best_sub_sse = sse;
                    best_sub_d   = d;
                }
            }
        }
        if (lane == 0) s_dopt[j] = best_sub_d;
        __syncthreads();

        float d_max = fmaxf(fmaxf(s_dopt[0], s_dopt[1]), fmaxf(s_dopt[2], s_dopt[3]));
        if (!(d_max > 0.0f)) {
            d_max = amax / 127.0f;
            if (lane == 0) s_dopt[j] = aj / 127.0f;
            __syncthreads();
        }

        auto eval_dtop = [&](uint16_t dh, float & tot_sse, float & tot_wq, float & tot_qq) {
            const float df = __half2float(__ushort_as_half(dh));
            if ((dh & 0x7FFFu) == 0u || (dh & 0x7FFFu) >= 0x7C00u || !(df > 0.0f)) {
                tot_sse = 1e38f; tot_wq = 0.0f; tot_qq = 0.0f;
                if (lane == 0) s_m_cand[j] = 1;
                __syncthreads();
                return;
            }
            const float dopt_j = s_dopt[j];
            int best_mj = 1;
            float sub_sse = 0.0f, sub_wq = 0.0f, sub_qq = 0.0f;
            if (dopt_j > 0.0f) {
                int m0 = __float2int_rn((16.0f * dopt_j) / df);
                if (m0 < 1)  m0 = 1;
                if (m0 > 16) m0 = 16;
                const int m_lo = (m0 > 1)  ? (m0 - 1) : 1;
                const int m_hi = (m0 < 16) ? (m0 + 1) : 16;
                sub_sse = 1e38f;
                best_mj = m0;
                for (int m = m_lo; m <= m_hi; ++m) {
                    const float sm = (float) m * 0.0625f;
                    const float d_sub = df * sm;
                    if (!(d_sub > 0.0f)) continue;
                    const int8_t qv = dev_ai8h_round_clamp_i8(val / d_sub);
                    const float diff = val - d_sub * (float) qv;
                    const float eff = sm * (float) qv;
                    float e  = wt * diff * diff;
                    float wq = wt * val * eff;
                    float qq = wt * eff * eff;
#pragma unroll
                    for (int off = 16; off > 0; off >>= 1) {
                        e  += __shfl_xor_sync(0xffffffffu, e, off);
                        wq += __shfl_xor_sync(0xffffffffu, wq, off);
                        qq += __shfl_xor_sync(0xffffffffu, qq, off);
                    }
                    if (e < sub_sse) {
                        sub_sse = e;
                        sub_wq  = wq;
                        sub_qq  = qq;
                        best_mj = m;
                    }
                }
            }
            if (lane == 0) {
                s_m_cand[j]      = best_mj;
                s_red[j * 3 + 0] = sub_sse;
                s_red[j * 3 + 1] = sub_wq;
                s_red[j * 3 + 2] = sub_qq;
            }
            __syncthreads();
            tot_sse = s_red[0] + s_red[3] + s_red[6] + s_red[9];
            tot_wq  = s_red[1] + s_red[4] + s_red[7] + s_red[10];
            tot_qq  = s_red[2] + s_red[5] + s_red[8] + s_red[11];
            __syncthreads();
        };

        uint16_t best_dh = 0u;
        float    best_df = 0.0f;
        float    best_sse = 1e38f;

        for (int k = 0; k < 5; ++k) {
            const uint16_t dh0 = dev_f32_to_f16_safe(d_max * (16.0f / (float) (16 - k)));
            float sse0, wq0, qq0;
            eval_dtop(dh0, sse0, wq0, qq0);
            if (sse0 < best_sse) {
                best_sse = sse0;
                best_dh  = dh0;
                best_df  = __half2float(__ushort_as_half(dh0));
                if (tid < 4) s_m_best[tid] = s_m_cand[tid];
            }
            __syncthreads();
            if (sse0 < 1e37f && qq0 > 0.0f && wq0 > 0.0f) {
                const uint16_t dh1 = dev_f32_to_f16_safe(wq0 / qq0);
                if (dh1 != dh0) {
                    float sse1, wq1, qq1;
                    eval_dtop(dh1, sse1, wq1, qq1);
                    if (sse1 < best_sse) {
                        best_sse = sse1;
                        best_dh  = dh1;
                        best_df  = __half2float(__ushort_as_half(dh1));
                        if (tid < 4) s_m_best[tid] = s_m_cand[tid];
                    }
                    __syncthreads();
                }
            }
        }
        if (best_dh == 0u) {
            const uint16_t dh = dev_f32_to_f16_safe(amax / 127.0f);
            float sse_f, wq_f, qq_f;
            eval_dtop(dh, sse_f, wq_f, qq_f);
            if (sse_f < 1e37f) {
                best_dh = dh;
                best_df = __half2float(__ushort_as_half(dh));
                if (tid < 4) s_m_best[tid] = s_m_cand[tid];
            }
        }
        if (tid == 0) { s_dh = best_dh; s_df = best_df; }
    }
    __syncthreads();

    const float best_df = s_df;
    if (!(best_df > 0.0f)) {
        s_q[tid] = 0;
        if (err_blk && W_rot_orig) {
            err_blk[row * 128 + tid] = W_rot_orig[row * K + ch * 128 + tid];
        }
    } else if (!G_scalar) {
        const float d_sub = best_df * ((float) s_m_best[j] * 0.0625f);
        const int8_t qv = (d_sub > 0.0f) ? dev_ai8h_round_clamp_i8(val / d_sub) : 0;
        s_q[tid] = qv;
        if (err_blk && W_rot_orig) {
            err_blk[row * 128 + tid] = W_rot_orig[row * K + ch * 128 + tid] - d_sub * (float) qv;
        }
    } else {
        double y0G_c = 0.0;
        for (int i = 0; i <= tid; ++i) {
            y0G_c += (double) s_y0[i] * (double) G_scalar[i * 128 + tid];
        }

        auto run_scalar_ldlq = [&](uint16_t dh_use, int8_t * q_dst) {
            s_y[tid] = s_y0[tid];
            if (tid == 0) { s_max_need = 0.0f; s_clipped = false; }
            __syncthreads();
            const float df_use = __half2float(__ushort_as_half(dh_use));
            for (int c = 0; c < 128; ++c) {
                if (tid == 0) {
                    const float sm = (float) s_m_best[c >> 5] * 0.0625f;
                    const float d_sub = df_use * sm;
                    const float yv = s_y[c];
                    const int8_t qv = (d_sub > 0.0f) ? dev_ai8h_round_clamp_i8(yv / d_sub) : 0;
                    if (d_sub > 0.0f && fabsf(yv) > 127.0f * d_sub) s_clipped = true;
                    const float need = (sm > 0.0f) ? (fabsf(yv) / (127.0f * sm)) : 0.0f;
                    if (need > s_max_need) s_max_need = need;
                    q_dst[c] = qv;
                    s_ec = s_y0[c] - d_sub * (float) qv;
                }
                __syncthreads();
                if (tid > c) {
                    s_y[tid] = fmaf(s_ec, G_scalar[c * 128 + tid], s_y[tid]);
                }
                __syncthreads();
            }
        };

        auto eval_schur_refit = [&](uint16_t dh_in, const int8_t * q_src) {
            s_f[tid] = ((float) s_m_best[j] * 0.0625f) * (float) q_src[tid];
            __syncthreads();
            double fG_c = 0.0;
            for (int i = 0; i <= tid; ++i) {
                fG_c += (double) s_f[i] * (double) G_scalar[i * 128 + tid];
            }
            double l_num = (double) wt * y0G_c * fG_c;
            double l_den = (double) wt * fG_c * fG_c;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                l_num += __shfl_xor_sync(0xffffffffu, l_num, off);
                l_den += __shfl_xor_sync(0xffffffffu, l_den, off);
            }
            if (lane == 0) {
                s_dred[j] = l_num;
                s_dred[4 + j] = l_den;
            }
            __syncthreads();
            if (tid == 0) {
                const double tnum = s_dred[0] + s_dred[1] + s_dred[2] + s_dred[3];
                const double tden = s_dred[4] + s_dred[5] + s_dred[6] + s_dred[7];
                uint16_t dh_opt = (tden > 1e-30)
                    ? ((tnum > 0.0) ? dev_f32_to_f16_safe((float) (tnum / tden)) : 0u)
                    : dh_in;
                if ((dh_opt & 0x7FFFu) >= 0x7C00u) dh_opt = 0x7BFFu;
                uint16_t out_dh = dh_in;
                double out_j = 1e300;
                auto try_dh = [&](uint16_t cand) {
                    if ((cand & 0x7FFFu) >= 0x7C00u) return;
                    const double dc = (double) __half2float(__ushort_as_half(cand));
                    if (!(dc >= 0.0) || !isfinite(dc)) return;
                    const double jv = dc * dc * tden - 2.0 * dc * tnum;
                    if (jv < out_j) { out_j = jv; out_dh = cand; }
                };
                try_dh(dh_in);
                try_dh(0u);
                try_dh(1u);
                try_dh(2u);
                for (int delta = -1; delta <= 1; ++delta) {
                    const int ci = (int) dh_opt + delta;
                    if (ci >= 0 && ci <= 0x7BFF) try_dh((uint16_t) ci);
                }
                s_cand_dh = out_dh;
                s_cand_j  = out_j;
            }
            __syncthreads();
        };

        const uint16_t dh1 = s_dh;
        run_scalar_ldlq(dh1, s_q);
        const float need1 = s_max_need;
        const bool clipped1 = s_clipped;
        eval_schur_refit(dh1, s_q);
        uint16_t win_dh = s_cand_dh;
        double win_j = s_cand_j;

        const uint16_t dh_r1 = win_dh;
        if (dh_r1 != dh1 && dh_r1 != 0u) {
            run_scalar_ldlq(dh_r1, s_q_cand);
            eval_schur_refit(dh_r1, s_q_cand);
            if (s_cand_j < win_j) {
                win_j = s_cand_j;
                win_dh = s_cand_dh;
                s_q[tid] = s_q_cand[tid];
            }
            __syncthreads();
        }
        if (clipped1 && need1 > 0.0f) {
            const uint16_t dh_nc = dev_f32_to_f16_safe(need1 * 1.002f);
            if (dh_nc > 0u && dh_nc != dh1 && dh_nc != dh_r1) {
                run_scalar_ldlq(dh_nc, s_q_cand);
                eval_schur_refit(dh_nc, s_q_cand);
                if (s_cand_j < win_j) {
                    win_j = s_cand_j;
                    win_dh = s_cand_dh;
                    s_q[tid] = s_q_cand[tid];
                }
                __syncthreads();
            }
        }

        if (tid == 0) {
            s_dh = win_dh;
            s_df = __half2float(__ushort_as_half(win_dh));
        }
        __syncthreads();
        if (err_blk && W_rot_orig) {
            const float d_sub = s_df * ((float) s_m_best[j] * 0.0625f);
            err_blk[row * 128 + tid] = W_rot_orig[row * K + ch * 128 + tid] - d_sub * (float) s_q[tid];
        }
    }

    const int64_t g = row >> 4, nch = K / 128;
    const int r = (int) (row & 15);
    uint8_t * unit = dst_slabs + (size_t) g * (size_t) nch * 2112u + (size_t) ch * 2112u;
    if (tid == 0) {
        const uint32_t ds = (uint32_t) s_dh |
                            ((uint32_t) ((s_m_best[0] - 1) & 0xF) << 16) |
                            ((uint32_t) ((s_m_best[1] - 1) & 0xF) << 20) |
                            ((uint32_t) ((s_m_best[2] - 1) & 0xF) << 24) |
                            ((uint32_t) ((s_m_best[3] - 1) & 0xF) << 28);
        reinterpret_cast<uint32_t *>(unit)[r] = ds;
    }
    const int k16 = tid >> 4, k_in = tid & 15;
    unit[64u + (((size_t) k16 * 16u + (size_t) r) * 16u + (size_t) k_in)] = (uint8_t) s_q[tid];
}

// =================================================================================================
// 4C. Unified AIT2/3/4_U2 (_512 / _U) & AIT5_U Zero-Spill GPU Encoder (ROLL=64 2-Pass Pinned Circular Viterbi!)
// =================================================================================================
static __device__ __forceinline__ int dev_aik_level_u8(uint32_t state, uint32_t C_mul) {
    const uint32_t x = state * C_mul;
    const int b = (int) (x & 255u) + (int) ((x >> 8) & 255u) + (int) ((x >> 16) & 255u) + (int) (x >> 24);
    return (b + 2) >> 2; // in [0..255], value = lv - 128
}

template <int KBITS, uint32_t CMUL>
static __device__ __forceinline__ void dev_aitk_solve_tile128(
        float * __restrict__ s_tgt,         // [128] IN: [16 rows x 8 cols]; OUT: decoded q128 levels in [-128..127]
        const float * __restrict__ s_d16,   // [16]
        const float * __restrict__ s_rw16,  // [16] per-row weights
        const float * __restrict__ u_tile8, // [64] in SMEM (or nullptr)
        const float * __restrict__ wd_tile8,// [8] in SMEM (or nullptr)
        float * dp0,
        float * dp1,
        uint8_t * arg_cta,
        uint64_t * qp0,                     // [G] per-CTA global scratch (or nullptr)
        uint64_t * qp1,                     // [G] per-CTA global scratch (or nullptr)
        float * adj_cta,                    // [G] per-CTA global scratch (or nullptr)
        float * s_em,                       // [256] SMEM
        float * s_redv,                     // [8] SMEM
        int * s_reds,                       // [8] SMEM
        uint8_t * s_sym,                    // [128] SMEM
        int & s_bnd,                        // shared int
        bool & s_has_psp) {                 // shared bool
    constexpr int G       = 1 << (16 - KBITS);
    constexpr int N_TRANS = 1 << KBITS;
    constexpr uint32_t SYM_MASK = (uint32_t) (N_TRANS - 1);
    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const float INF = 1e30f;

    if (tid == 0) {
        bool hp = false;
        if (u_tile8 != nullptr) {
            for (int k = 0; k < 8 && !hp; ++k) {
                for (int c = k + 1; c < 8; ++c) {
                    if (fabsf(u_tile8[k * 8 + c]) > 0.05f) { hp = true; break; }
                }
            }
        }
        s_has_psp = hp;
    }
    __syncthreads();
    const bool do_psp = s_has_psp && (qp0 != nullptr) && (qp1 != nullptr) && (adj_cta != nullptr);

    float * cur = dp0;
    float * nxt = dp1;
    uint64_t * qp_cur = qp0;
    uint64_t * qp_nxt = qp1;

    auto run_step = [&](int n, uint8_t * arow) {
        const int rr = n >> 3;
        const int c  = n & 7;
        const float dr = s_d16[rr];
        const float tv = s_tgt[n];
        const float wc = (wd_tile8 ? wd_tile8[c] : 1.0f) * s_rw16[rr];

        if (!do_psp || c == 0) {
            const float diff = dr * (float) (tid - 128) - tv;
            s_em[tid] = wc * (diff * diff);
            __syncthreads();

            for (int gn = tid; gn < G; gn += 256) {
                float best = INF;
                uint8_t b_hi = 0u;
                uint8_t b_lv = 0u;
#pragma unroll
                for (int hi = 0; hi < N_TRANS; ++hi) {
                    const uint32_t s = ((uint32_t) hi << (16 - KBITS)) | (uint32_t) gn;
                    const uint8_t lv = (uint8_t) dev_aik_level_u8(s, CMUL);
                    const float cost = cur[s >> KBITS] + s_em[lv];
                    if (cost < best) { best = cost; b_hi = (uint8_t) hi; b_lv = lv; }
                }
                nxt[gn] = best;
                if (arow) arow[gn] = b_hi;
                if (do_psp) qp_nxt[gn] = (uint64_t) b_lv;
            }
        } else {
            const int row_base = rr * 8;
            for (int p = tid; p < G; p += 256) {
                const uint64_t qp = qp_cur[p];
                float acc = tv;
                for (int k = 0; k < c; ++k) {
                    const int qk = (int) ((qp >> (8 * k)) & 0xFFu) - 128;
                    acc = fmaf(s_tgt[row_base + k] - dr * (float) qk, u_tile8[k * 8 + c], acc);
                }
                adj_cta[p] = acc;
            }
            __syncthreads();

            for (int gn = tid; gn < G; gn += 256) {
                float best = INF;
                uint8_t  b_hi = 0u;
                uint32_t b_pg = (uint32_t) gn >> KBITS;
                uint8_t  b_lv = 0u;
#pragma unroll
                for (int hi = 0; hi < N_TRANS; ++hi) {
                    const uint32_t s = ((uint32_t) hi << (16 - KBITS)) | (uint32_t) gn;
                    const uint32_t pg = s >> KBITS;
                    const uint8_t lv = (uint8_t) dev_aik_level_u8(s, CMUL);
                    const float diff = dr * (float) ((int) lv - 128) - adj_cta[pg];
                    const float cost = cur[pg] + wc * (diff * diff);
                    if (cost < best) { best = cost; b_hi = (uint8_t) hi; b_pg = pg; b_lv = lv; }
                }
                nxt[gn] = best;
                if (arow) arow[gn] = b_hi;
                if (c < 7) {
                    qp_nxt[gn] = qp_cur[b_pg] | ((uint64_t) b_lv << (8 * c));
                }
            }
        }
        __syncthreads();
        { float * tmp = cur; cur = nxt; nxt = tmp; }
        if (do_psp && c < 7) {
            uint64_t * qtmp = qp_cur; qp_cur = qp_nxt; qp_nxt = qtmp;
        }

        if ((n & 15) == 15) {
            const float ref = cur[0];
            __syncthreads();
            if (ref < 1e20f && ref > -1e20f) {
                for (int gn = tid; gn < G; gn += 256) cur[gn] -= ref;
                __syncthreads();
            }
        }
    };

    // Pass 1: 192 steps (128 + ROLL=64 lookahead), record arg for t in [128..191] -> exact bnd_g at n=0
    for (int gn = tid; gn < G; gn += 256) cur[gn] = 0.0f;
    __syncthreads();
    for (int t = 0; t < 192; ++t) {
        uint8_t * arow = (t >= 128) ? (arg_cta + (size_t) (t - 128) * (size_t) G) : nullptr;
        run_step(t & 127, arow);
    }

    float bv = INF;
    int   bs = 0;
    for (int gn = tid; gn < G; gn += 256) {
        const float v = cur[gn];
        if (v < bv || (v == bv && gn < bs)) { bv = v; bs = gn; }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
        const int   os = __shfl_xor_sync(0xffffffffu, bs, off);
        if (ov < bv || (ov == bv && os < bs)) { bv = ov; bs = os; }
    }
    if (lane == 0) { s_redv[warp] = bv; s_reds[warp] = bs; }
    __syncthreads();
    if (tid == 0) {
        float gb = s_redv[0]; int gs = s_reds[0];
        for (int w = 1; w < 8; ++w) {
            if (s_redv[w] < gb || (s_redv[w] == gb && s_reds[w] < gs)) { gb = s_redv[w]; gs = s_reds[w]; }
        }
        int g_cur = gs;
        for (int t = 63; t >= 0; --t) {
            const uint8_t hi = arg_cta[(size_t) t * (size_t) G + (size_t) g_cur];
            const uint32_t s = ((uint32_t) hi << (16 - KBITS)) | (uint32_t) g_cur;
            g_cur = (int) (s >> KBITS);
        }
        s_bnd = g_cur;
    }
    __syncthreads();

    // Pass 2: 128 steps pinned st_in = s_bnd, st_out = s_bnd (100% exact circular wrap!)
    const int bnd_g = s_bnd;
    for (int gn = tid; gn < G; gn += 256) cur[gn] = (gn == bnd_g) ? 0.0f : INF;
    __syncthreads();
    for (int t = 0; t < 128; ++t) {
        run_step(t, arg_cta + (size_t) t * (size_t) G);
    }
    if (tid == 0) {
        int g_cur = bnd_g;
        for (int t = 127; t >= 0; --t) {
            const uint8_t hi = arg_cta[(size_t) t * (size_t) G + (size_t) g_cur];
            const uint32_t s = ((uint32_t) hi << (16 - KBITS)) | (uint32_t) g_cur;
            s_sym[t] = (uint8_t) (s & SYM_MASK);
            s_tgt[t] = (float) (dev_aik_level_u8(s, CMUL) - 128);
            g_cur = (int) (s >> KBITS);
        }
    }
    __syncthreads();
}

template <int KBITS, uint32_t CMUL>
static __global__ void __launch_bounds__(256, 1) k_v3_aitk_encode_chunk128(
        const float * __restrict__ src_mat,   // [M, src_stride]
        int64_t src_stride,
        int64_t src_col0,
        const float * __restrict__ d_row,     // [M]
        const float * __restrict__ row_w,     // [M] (or nullptr)
        const float * __restrict__ U_tile8,   // [16, 8, 8] (or nullptr)
        const float * __restrict__ D_tile8,   // [16, 8] (or nullptr)
        float * __restrict__ q_out,           // [M, 128]
        uint32_t * __restrict__ wd_out,       // [n_slabs * 16 * (4*KBITS)]
        uint8_t * __restrict__ arg_pool,      // [gridDim.x * 128 * G]
        float * __restrict__ mscr_pool,       // used ONLY when KBITS == 2: [gridDim.x * 2 * 16384]
        uint64_t * __restrict__ qpack_pool,   // [gridDim.x * 2 * G] (or nullptr)
        float * __restrict__ adj_pool,        // [gridDim.x * G] (or nullptr)
        int64_t M) {
    constexpr int G  = 1 << (16 - KBITS);
    constexpr int TW = 4 * KBITS;

    extern __shared__ float smem_dp[]; // 32 KB (k=4), 64 KB (k=3), 0 B (k=2)
    __shared__ float   s_tgt[128];
    __shared__ float   s_d16[16];
    __shared__ float   s_rw16[16];
    __shared__ float   s_em[256];
    __shared__ float   s_u8[64];
    __shared__ float   s_wd8[8];
    __shared__ float   s_redv[8];
    __shared__ int     s_reds[8];
    __shared__ uint8_t s_sym[128];
    __shared__ int     s_bnd;
    __shared__ bool    s_has_psp;

    const int tid = threadIdx.x;
    const int64_t n_tiles = M; // (M/16) slabs * 16 tiles/slab == M tiles!

    uint8_t * arg_cta  = arg_pool + (size_t) blockIdx.x * 128u * (size_t) G;
    float * dp0        = (KBITS == 2) ? (mscr_pool + (size_t) blockIdx.x * 2u * (size_t) G) : smem_dp;
    float * dp1        = dp0 + G;
    uint64_t * qp0     = qpack_pool ? (qpack_pool + (size_t) blockIdx.x * 2u * (size_t) G) : nullptr;
    uint64_t * qp1     = qp0 ? (qp0 + G) : nullptr;
    float * adj_cta    = adj_pool ? (adj_pool + (size_t) blockIdx.x * (size_t) G) : nullptr;

    for (int64_t tile_idx = (int64_t) blockIdx.x; tile_idx < n_tiles; tile_idx += (int64_t) gridDim.x) {
        const int64_t g  = tile_idx >> 4;
        const int     ct = (int) (tile_idx & 15);

        if (tid < 16) {
            s_d16[tid]  = d_row[g * 16 + tid];
            s_rw16[tid] = row_w ? row_w[g * 16 + tid] : 1.0f;
        }
        if (tid < 128) {
            const int rr = tid >> 3;
            const int cc = ct * 8 + (tid & 7);
            s_tgt[tid] = src_mat[(g * 16 + rr) * src_stride + src_col0 + cc];
        }
        if (U_tile8 && tid < 64) s_u8[tid]  = U_tile8[ct * 64 + tid];
        if (D_tile8 && tid < 8)  s_wd8[tid] = D_tile8[ct * 8 + tid];
        __syncthreads();

        dev_aitk_solve_tile128<KBITS, CMUL>(
            s_tgt, s_d16, s_rw16,
            U_tile8 ? s_u8 : nullptr, D_tile8 ? s_wd8 : nullptr,
            dp0, dp1, arg_cta, qp0, qp1, adj_cta,
            s_em, s_redv, s_reds, s_sym, s_bnd, s_has_psp);

        if (tid < 128) {
            const int rr = tid >> 3, cc = ct * 8 + (tid & 7);
            q_out[(g * 16 + rr) * 128 + cc] = s_tgt[tid];
        }
        if (tid < TW) {
            uint32_t word = 0u;
            const int bit_lo = tid * 32, bit_hi = bit_lo + 32;
            for (int n = 0; n < 128; ++n) {
                const int b0 = n * KBITS;
                if (b0 + KBITS <= bit_lo || b0 >= bit_hi) continue;
                const uint32_t sy = (uint32_t) s_sym[n];
#pragma unroll
                for (int b = 0; b < KBITS; ++b) {
                    const int pos = b0 + b;
                    if (pos >= bit_lo && pos < bit_hi && ((sy >> (KBITS - 1 - b)) & 1u)) {
                        word |= (1u << (31 - (pos - bit_lo)));
                    }
                }
            }
            wd_out[tile_idx * (int64_t) TW + tid] = word;
        }
        __syncthreads();
    }
}

// Intra-128 8-column tile-to-tile LDLQ + full-tile PSP kernel for AITk (exact FMTFREEZE 16x8 tile granularity!).
template <int KBITS, uint32_t CMUL>
static __global__ void __launch_bounds__(256, 1) k_v3_aitk_encode_chunk128_blk8(
        const float * __restrict__ src_mat,   // [M, src_stride] (original Y for this chunk)
        int64_t src_stride,
        int64_t src_col0,
        const float * __restrict__ d_row,     // [M]
        const float * __restrict__ row_w,     // [M] (or nullptr)
        const float * __restrict__ G_sub8,    // [128, 128] row-major intra-128 blk8 feedback matrix
        const float * __restrict__ U_tile8,   // [16, 8, 8] (or nullptr)
        const float * __restrict__ D_tile8,   // [16, 8] (or nullptr)
        float * __restrict__ q_out,           // [M, 128]
        uint32_t * __restrict__ wd_out,       // [n_slabs * 16 * (4*KBITS)]
        uint8_t * __restrict__ arg_pool,      // [gridDim.x * 128 * G]
        float * __restrict__ mscr_pool,       // used ONLY when KBITS == 2: [gridDim.x * 2 * 16384]
        uint64_t * __restrict__ qpack_pool,   // [gridDim.x * 2 * G] (or nullptr)
        float * __restrict__ adj_pool,        // [gridDim.x * G] (or nullptr)
        int64_t n_slabs) {
    constexpr int G  = 1 << (16 - KBITS);
    constexpr int TW = 4 * KBITS;

    extern __shared__ float smem_dp[]; // 16 KB (k=5), 32 KB (k=4), 64 KB (k=3), 0 B (k=2)
    __shared__ float   s_y[16 * 128];  // 8 KB working rotated targets updated tile-by-tile
    __shared__ float   s_tgt[128];
    __shared__ float   s_err[128];     // 16 x 8 true quantization error (w_orig - d*q) of current tile
    __shared__ float   s_d16[16];
    __shared__ float   s_rw16[16];
    __shared__ float   s_em[256];
    __shared__ float   s_u8[64];
    __shared__ float   s_wd8[8];
    __shared__ float   s_redv[8];
    __shared__ int     s_reds[8];
    __shared__ uint8_t s_sym[128];
    __shared__ int     s_bnd;
    __shared__ bool    s_has_psp;

    const int tid = threadIdx.x;

    uint8_t * arg_cta  = arg_pool + (size_t) blockIdx.x * 128u * (size_t) G;
    float * dp0        = (KBITS == 2) ? (mscr_pool + (size_t) blockIdx.x * 2u * (size_t) G) : smem_dp;
    float * dp1        = dp0 + G;
    uint64_t * qp0     = qpack_pool ? (qpack_pool + (size_t) blockIdx.x * 2u * (size_t) G) : nullptr;
    uint64_t * qp1     = qp0 ? (qp0 + G) : nullptr;
    float * adj_cta    = adj_pool ? (adj_pool + (size_t) blockIdx.x * (size_t) G) : nullptr;

    for (int64_t g = (int64_t) blockIdx.x; g < n_slabs; g += (int64_t) gridDim.x) {
        if (tid < 16) {
            s_d16[tid]  = d_row[g * 16 + tid];
            s_rw16[tid] = row_w ? row_w[g * 16 + tid] : 1.0f;
        }
        for (int idx = tid; idx < 16 * 128; idx += 256) {
            const int rr = idx >> 7;
            const int cc = idx & 127;
            s_y[idx] = src_mat[(g * 16 + rr) * src_stride + src_col0 + cc];
        }
        __syncthreads();

        for (int ct = 0; ct < 16; ++ct) {
            if (tid < 128) {
                const int rr = tid >> 3;
                const int cc = ct * 8 + (tid & 7);
                s_tgt[tid] = s_y[rr * 128 + cc];
            }
            if (U_tile8 && tid < 64) s_u8[tid]  = U_tile8[ct * 64 + tid];
            if (D_tile8 && tid < 8)  s_wd8[tid] = D_tile8[ct * 8 + tid];
            __syncthreads();

            dev_aitk_solve_tile128<KBITS, CMUL>(
                s_tgt, s_d16, s_rw16,
                U_tile8 ? s_u8 : nullptr, D_tile8 ? s_wd8 : nullptr,
                dp0, dp1, arg_cta, qp0, qp1, adj_cta,
                s_em, s_redv, s_reds, s_sym, s_bnd, s_has_psp);

            if (tid < 128) {
                const int rr = tid >> 3, cc = ct * 8 + (tid & 7);
                const float qv = s_tgt[tid];
                q_out[(g * 16 + rr) * 128 + cc] = qv;
                s_err[tid] = src_mat[(g * 16 + rr) * src_stride + src_col0 + cc] - s_d16[rr] * qv;
            }
            __syncthreads();

            const int64_t tile_idx = g * 16 + (int64_t) ct;
            if (tid < TW) {
                uint32_t word = 0u;
                const int bit_lo = tid * 32, bit_hi = bit_lo + 32;
                for (int n = 0; n < 128; ++n) {
                    const int b0 = n * KBITS;
                    if (b0 + KBITS <= bit_lo || b0 >= bit_hi) continue;
                    const uint32_t sy = (uint32_t) s_sym[n];
#pragma unroll
                    for (int b = 0; b < KBITS; ++b) {
                        const int pos = b0 + b;
                        if (pos >= bit_lo && pos < bit_hi && ((sy >> (KBITS - 1 - b)) & 1u)) {
                            word |= (1u << (31 - (pos - bit_lo)));
                        }
                    }
                }
                wd_out[tile_idx * (int64_t) TW + tid] = word;
            }

            // Intra-128 tile-to-tile LDLQ update onto remaining tiles [(ct+1)*8 .. 127]
            if (ct < 15) {
                const int c_start = (ct + 1) * 8;
                const int rem_c = 128 - c_start;
                for (int idx = tid; idx < 16 * rem_c; idx += 256) {
                    const int rr = idx / rem_c;
                    const int cc = c_start + (idx - rr * rem_c);
                    float acc = s_y[rr * 128 + cc];
                    const float * erow = s_err + rr * 8;
#pragma unroll
                    for (int a = 0; a < 8; ++a) {
                        acc = fmaf(erow[a], G_sub8[(ct * 8 + a) * 128 + cc], acc);
                    }
                    s_y[rr * 128 + cc] = acc;
                }
            }
            __syncthreads();
        }
    }
}

static __global__ void __launch_bounds__(128, 4) k_v3_aitk_init_span_scale(
        const float * __restrict__ Y, float * __restrict__ d_row, uint16_t * __restrict__ d_du,
        int64_t M, int64_t K, int64_t sp, int span, float smul) {
    __shared__ float s_red[4];
    const int tid = threadIdx.x;
    const int64_t row = (int64_t) blockIdx.x;
    if (row >= M) return;
    const float * ysp = Y + row * K + sp * (int64_t) span;
    float s2 = 0.0f;
    for (int i = tid; i < span; i += 128) {
        const float v = ysp[i];
        s2 = fmaf(v, v, s2);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) s2 += __shfl_xor_sync(0xffffffffu, s2, off);
    if ((tid & 31) == 0) s_red[tid >> 5] = s2;
    __syncthreads();
    if (tid == 0) {
        const float tot = s_red[0] + s_red[1] + s_red[2] + s_red[3];
        const float rms = sqrtf(tot / (float) span);
        const uint16_t du = (rms > 1e-12f) ? dev_f32_to_f16_safe((rms * smul) / 37.018f) : 0u;
        d_row[row] = __half2float(__ushort_as_half(du));
        if (d_du) d_du[row] = du;
    }
}

static __global__ void __launch_bounds__(256, 2) k_v3_aitk_mm_accept_slab(
        const float * __restrict__ E_best, const float * __restrict__ G_best,
        const float * __restrict__ E_cand, const float * __restrict__ G_cand,
        const float * __restrict__ q_cand, const uint32_t * __restrict__ wd_cand,
        const float * __restrict__ row_w,
        float * __restrict__ q_best, uint32_t * __restrict__ wd_best,
        int64_t n_slabs, int tw) {
    __shared__ float s_red[16];
    const int tid = threadIdx.x;
    const int64_t g = (int64_t) blockIdx.x;
    if (g >= n_slabs) return;

    const int64_t base = g * 16 * 128;
    float lb = 0.0f, lc = 0.0f;
    for (int i = tid; i < 2048; i += 256) {
        const float rw = row_w ? row_w[g * 16 + (i >> 7)] : 1.0f;
        lb = fmaf(rw * E_best[base + i], G_best[base + i], lb);
        lc = fmaf(rw * E_cand[base + i], G_cand[base + i], lc);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        lb += __shfl_xor_sync(0xffffffffu, lb, off);
        lc += __shfl_xor_sync(0xffffffffu, lc, off);
    }
    if ((tid & 31) == 0) { s_red[tid >> 5] = lb; s_red[8 + (tid >> 5)] = lc; }
    __syncthreads();
    if (tid == 0) {
        float tb = 0.0f, tc = 0.0f;
        for (int w = 0; w < 8; ++w) { tb += s_red[w]; tc += s_red[8 + w]; }
        s_red[0] = (tc < tb) ? 1.0f : 0.0f;
    }
    __syncthreads();
    if (s_red[0] > 0.5f) {
        for (int i = tid; i < 2048; i += 256) q_best[base + i] = q_cand[base + i];
        const int n_words = 16 * tw;
        const int64_t wbase = g * (int64_t) n_words;
        for (int i = tid; i < n_words; i += 256) wd_best[wbase + i] = wd_cand[wbase + i];
    }
}

static __global__ void __launch_bounds__(256, 2) k_v3_aitk_store_chunk(
        const float * __restrict__ q_best,
        const uint32_t * __restrict__ wd_best,
        float * __restrict__ qf_all,
        uint8_t * __restrict__ dst_slabs,
        int64_t n_slabs, int64_t K, int64_t sp, int c_in, int kbits, int units) {
    const int tid = threadIdx.x;
    const int64_t g = (int64_t) blockIdx.x;
    if (g >= n_slabs) return;

    const int64_t ch = sp * (int64_t) units + (int64_t) c_in;
    for (int i = tid; i < 2048; i += 256) {
        const int r = i >> 7, c = i & 127;
        qf_all[(g * 16 + r) * K + ch * 128 + c] = q_best[(g * 16 + r) * 128 + c];
    }
    const int tw = 4 * kbits;
    const int n_words = 16 * tw;
    const size_t blk_b = (size_t) (32 + units * 16 * 16 * kbits);
    const size_t sb = (size_t) (K / ((int64_t) units * 128)) * blk_b;
    uint8_t * blk = dst_slabs + (size_t) g * sb + (size_t) sp * blk_b;
    uint32_t * wdst = reinterpret_cast<uint32_t *>(blk + 32u + (size_t) c_in * 16u * (size_t) (16 * kbits));
    const uint32_t * wsrc = wd_best + g * (int64_t) n_words;
    for (int i = tid; i < n_words; i += 256) wdst[i] = wsrc[i];
}

static __global__ void __launch_bounds__(256, 2) k_v3_aitk_pass_select(
        uint8_t * __restrict__ dst_slabs,
        float * __restrict__ qf_all,
        float * __restrict__ d_row,
        const uint16_t * __restrict__ cur_du,
        const double * __restrict__ cur_j,
        uint16_t * __restrict__ best_du,
        double * __restrict__ best_j,
        float * __restrict__ best_qf,
        uint32_t * __restrict__ best_wd,
        const float * __restrict__ row_w,
        int64_t n_slabs, int64_t K, int64_t sp, int kbits, int units, int mode) {
    __shared__ bool s_slab_revert;
    const int tid = threadIdx.x;
    const int64_t g = (int64_t) blockIdx.x;
    if (g >= n_slabs) return;

    const int span = units * 128;
    const int tw = 4 * kbits;
    const size_t blk_b = (size_t) (32 + units * 16 * 16 * kbits);
    const size_t sb = (size_t) (K / (int64_t) span) * blk_b;
    uint8_t * blk = dst_slabs + (size_t) g * sb + (size_t) sp * blk_b;
    uint16_t * dh = reinterpret_cast<uint16_t *>(blk);

    if (mode == 0) {
        if (tid < 16) dh[tid] = cur_du[g * 16 + tid];
        return;
    }

    const int n_words_chunk = 16 * tw;
    if (mode == 1) {
        if (tid < 16) {
            const int64_t row = g * 16 + tid;
            const uint16_t du = cur_du[row];
            best_du[row] = du;
            best_j[row] = cur_j[row];
            dh[tid] = du;
        }
        for (int idx = tid; idx < 16 * span; idx += 256) {
            const int rr = idx / span;
            const int cc = idx - rr * span;
            const int64_t row = g * 16 + rr;
            best_qf[row * (int64_t) span + cc] = qf_all[row * K + sp * (int64_t) span + cc];
        }
        for (int c_in = 0; c_in < units; ++c_in) {
            const uint32_t * wcur = reinterpret_cast<const uint32_t *>(blk + 32u + (size_t) c_in * 16u * (size_t) (16 * kbits));
            uint32_t * wsave = best_wd + (g * (int64_t) units + c_in) * (int64_t) n_words_chunk;
            for (int i = tid; i < n_words_chunk; i += 256) wsave[i] = wcur[i];
        }
        return;
    }

    // AITk 16x8 tiles couple all 16 rows of slab `g` via a shared circular trellis bitstream:
    // best-of-passes retention accepts or reverts all 16 rows of slab `g` atomically!
    if (tid == 0) {
        double cur_sum = 0.0, best_sum = 0.0;
        for (int rr = 0; rr < 16; ++rr) {
            const int64_t row = g * 16 + rr;
            const double w = row_w ? (double) row_w[row] : 1.0;
            cur_sum  += w * cur_j[row];
            best_sum += w * best_j[row];
        }
        s_slab_revert = !(cur_sum < best_sum);
    }
    __syncthreads();
    const bool slab_revert = s_slab_revert;

    if (tid < 16) {
        const int64_t row = g * 16 + tid;
        const uint16_t du = slab_revert ? best_du[row] : cur_du[row];
        if (!slab_revert) {
            best_du[row] = du;
            best_j[row] = cur_j[row];
        }
        dh[tid] = du;
        d_row[row] = __half2float(__ushort_as_half(du));
    }

    if (slab_revert) {
        for (int idx = tid; idx < 16 * span; idx += 256) {
            const int rr = idx / span;
            const int cc = idx - rr * span;
            const int64_t row = g * 16 + rr;
            qf_all[row * K + sp * (int64_t) span + cc] = best_qf[row * (int64_t) span + cc];
        }
        for (int c_in = 0; c_in < units; ++c_in) {
            uint32_t * wdst = reinterpret_cast<uint32_t *>(blk + 32u + (size_t) c_in * 16u * (size_t) (16 * kbits));
            const uint32_t * wsrc = best_wd + (g * (int64_t) units + c_in) * (int64_t) n_words_chunk;
            for (int i = tid; i < n_words_chunk; i += 256) wdst[i] = wsrc[i];
        }
    }
}

// =================================================================================================
// 5. Upgraded Host Driver (GPU Full/Diag Hessian-LDLQ + Intra-128 Sub-Block/MM-Viterbi + Scale Polish)
// =================================================================================================
static cudaError_t v3_ensure_aif25_edges(V3ThreadDeviceCache & tcache) {
    if (tcache.d_edges) return cudaSuccess;
    aif25_edges * p = nullptr;
    const cudaError_t err = cudaMalloc(&p, 4u * 2048u * sizeof(aif25_edges));
    if (err != cudaSuccess) return err;
    k_v3_aif25_edges<<<32, 256>>>(p);
    const cudaError_t lerr = cudaGetLastError();
    if (lerr != cudaSuccess) {
        cudaFree(p);
        return lerr;
    }
    tcache.d_edges = p;
    return cudaSuccess;
}

static cudaError_t v3_ensure_aif35_edges(V3ThreadDeviceCache & tcache) {
    if (tcache.d_aif35_edges) return cudaSuccess;
    aif25_edges * p = nullptr;
    const cudaError_t err = cudaMalloc(&p, 16u * 16u * 32u * sizeof(aif25_edges));
    if (err != cudaSuccess) return err;
    k_v3_aif35_edges<<<32, 256>>>(p);
    const cudaError_t lerr = cudaGetLastError();
    if (lerr != cudaSuccess) {
        cudaFree(p);
        return lerr;
    }
    tcache.d_aif35_edges = p;
    return cudaSuccess;
}

static int v3_upload_plan(
        V3GpuScope & scope,
        const ai4_v3_hess_plan * plan,
        const float * U_rot_legacy,
        const float * pis_host,
        int64_t K,
        const ai4_v3_encode_opts & opts,
        bool upload_pis,
        V3UploadedPlan & up) {
    up = V3UploadedPlan{};
    if (upload_pis && pis_host) {
        std::vector<float> pis_inv((size_t) K);
        for (int64_t c = 0; c < K; ++c) pis_inv[(size_t) c] = (pis_host[c] != 0.0f) ? (1.0f / pis_host[c]) : 1.0f;
        V3_CU_CHECK(scope.alloc(WS_PIS_INV, &up.d_pis_inv, (size_t) K * sizeof(float)));
        V3_CU_CHECK(cudaMemcpy(up.d_pis_inv, pis_inv.data(), (size_t) K * sizeof(float), cudaMemcpyHostToDevice));
    }
    if (plan) {
        if (!plan->is_diag_only && !plan->U_rot.empty()) {
            V3_CU_CHECK(scope.alloc(WS_U, &up.d_U, (size_t) K * (size_t) K * sizeof(float)));
            V3_CU_CHECK(cudaMemcpy(up.d_U, plan->U_rot.data(), (size_t) K * (size_t) K * sizeof(float), cudaMemcpyHostToDevice));
        } else if (plan->is_diag_only && plan->rb == 256 && !plan->G01_diag.empty()) {
            V3_CU_CHECK(scope.alloc(WS_G01, &up.d_G01, plan->G01_diag.size() * sizeof(float)));
            V3_CU_CHECK(cudaMemcpy(up.d_G01, plan->G01_diag.data(), plan->G01_diag.size() * sizeof(float), cudaMemcpyHostToDevice));
        }
        if (!plan->S_ch.empty()) {
            V3_CU_CHECK(scope.alloc(WS_S_ALL, &up.d_S_all, plan->S_ch.size() * sizeof(float)));
            V3_CU_CHECK(cudaMemcpy(up.d_S_all, plan->S_ch.data(), plan->S_ch.size() * sizeof(float), cudaMemcpyHostToDevice));
        }
        if ((plan->for_aitk || (plan->for_aif25 && opts.ldlq_mode == AI4_V3_LDLQ_SUBBLK8)) && !plan->G_sub8.empty()) {
            V3_CU_CHECK(scope.alloc(WS_GSUB8, &up.d_Gsub8, plan->G_sub8.size() * sizeof(float)));
            V3_CU_CHECK(cudaMemcpy(up.d_Gsub8, plan->G_sub8.data(), plan->G_sub8.size() * sizeof(float), cudaMemcpyHostToDevice));
        }
        auto upload_diag = [&](V3WsSlot slot, ai4_v3_tile_diag & diag, const std::vector<float> & src) -> cudaError_t {
            if (src.empty()) return cudaSuccess;
            const size_t bytes = src.size() * sizeof(float);
            const cudaError_t err = scope.alloc(slot, &diag.device, bytes);
            if (err != cudaSuccess) return err;
            diag.host = &src;
            return cudaMemcpy(diag.device, src.data(), bytes, cudaMemcpyHostToDevice);
        };
        const bool use_blk8_upload = ai4_v3_plan_prefers_aitk_blk8(plan, opts) && !plan->G_sub8.empty();
        if (plan->for_aitk && opts.use_ldlq) {
            const auto & d8_src = ai4_v3_aitk_diagonal(*plan, use_blk8_upload);
            V3_CU_CHECK(upload_diag(WS_DTILE8, up.diag8, d8_src));
            if (opts.use_psp) {
                const auto & u8_src = (use_blk8_upload && !plan->U_tile8_blk8.empty()) ? plan->U_tile8_blk8 : plan->U_tile8;
                if (!u8_src.empty() && !d8_src.empty()) {
                    V3_CU_CHECK(scope.alloc(WS_UTILE8, &up.d_Utile8, u8_src.size() * sizeof(float)));
                    V3_CU_CHECK(cudaMemcpy(up.d_Utile8, u8_src.data(), u8_src.size() * sizeof(float), cudaMemcpyHostToDevice));
                }
            }
        }
        if (plan->for_aif25 && opts.use_ldlq) {
            V3_CU_CHECK(upload_diag(WS_DTILE8, up.diag8, plan->D_tile8));
            V3_CU_CHECK(upload_diag(WS_DTILE8_BLK16, up.diag8_blk16, plan->D_tile8_blk8));
            if (opts.ldlq_mode == AI4_V3_LDLQ_SUBBLK8) {
                V3_CU_CHECK(upload_diag(WS_DTILE8_SUB8, up.diag8_sub8, plan->D_tile8_sub8));
            }
            if (opts.use_psp) {
                if (!plan->U_tile8.empty() && !plan->D_tile8.empty()) {
                    V3_CU_CHECK(scope.alloc(WS_UTILE8, &up.d_Utile8, plan->U_tile8.size() * sizeof(float)));
                    V3_CU_CHECK(cudaMemcpy(up.d_Utile8, plan->U_tile8.data(), plan->U_tile8.size() * sizeof(float), cudaMemcpyHostToDevice));
                }
                if (!plan->U_tile8_blk8.empty() && !plan->D_tile8_blk8.empty()) {
                    V3_CU_CHECK(scope.alloc(WS_UTILE8_BLK16, &up.d_Utile8_blk16, plan->U_tile8_blk8.size() * sizeof(float)));
                    V3_CU_CHECK(cudaMemcpy(up.d_Utile8_blk16, plan->U_tile8_blk8.data(), plan->U_tile8_blk8.size() * sizeof(float), cudaMemcpyHostToDevice));
                }
                if (opts.ldlq_mode == AI4_V3_LDLQ_SUBBLK8 && !plan->U_tile8_sub8.empty() && !plan->D_tile8_sub8.empty()) {
                    V3_CU_CHECK(scope.alloc(WS_UTILE8_SUB8, &up.d_Utile8_sub8, plan->U_tile8_sub8.size() * sizeof(float)));
                    V3_CU_CHECK(cudaMemcpy(up.d_Utile8_sub8, plan->U_tile8_sub8.data(), plan->U_tile8_sub8.size() * sizeof(float), cudaMemcpyHostToDevice));
                }
            }
        }
        if (!plan->G_sub16.empty()) {
            V3_CU_CHECK(scope.alloc(WS_GSUB16, &up.d_Gsub16, plan->G_sub16.size() * sizeof(float)));
            V3_CU_CHECK(cudaMemcpy(up.d_Gsub16, plan->G_sub16.data(), plan->G_sub16.size() * sizeof(float), cudaMemcpyHostToDevice));
        }
        if (!plan->G_sub32.empty()) {
            V3_CU_CHECK(scope.alloc(WS_GSUB32, &up.d_Gsub32, plan->G_sub32.size() * sizeof(float)));
            V3_CU_CHECK(cudaMemcpy(up.d_Gsub32, plan->G_sub32.data(), plan->G_sub32.size() * sizeof(float), cudaMemcpyHostToDevice));
        }
        if (plan->for_ai65nl && !plan->G_pair2.empty() && !plan->D_pair2.empty()) {
            V3_CU_CHECK(scope.alloc(WS_GPAIR2, &up.d_Gpair2, plan->G_pair2.size() * sizeof(float)));
            V3_CU_CHECK(cudaMemcpy(up.d_Gpair2, plan->G_pair2.data(), plan->G_pair2.size() * sizeof(float), cudaMemcpyHostToDevice));
            V3_CU_CHECK(scope.alloc(WS_DPAIR2, &up.d_Dpair2, plan->D_pair2.size() * sizeof(float)));
            V3_CU_CHECK(cudaMemcpy(up.d_Dpair2, plan->D_pair2.data(), plan->D_pair2.size() * sizeof(float), cudaMemcpyHostToDevice));
        }
        if (plan->for_ai8h && !plan->G_scalar1.empty() && !plan->D_scalar1.empty()) {
            V3_CU_CHECK(scope.alloc(WS_GSCALAR1, &up.d_Gscalar1, plan->G_scalar1.size() * sizeof(float)));
            V3_CU_CHECK(cudaMemcpy(up.d_Gscalar1, plan->G_scalar1.data(), plan->G_scalar1.size() * sizeof(float), cudaMemcpyHostToDevice));
            V3_CU_CHECK(scope.alloc(WS_DSCALAR1, &up.d_Dscalar1, plan->D_scalar1.size() * sizeof(float)));
            V3_CU_CHECK(cudaMemcpy(up.d_Dscalar1, plan->D_scalar1.data(), plan->D_scalar1.size() * sizeof(float), cudaMemcpyHostToDevice));
        }
    } else if (U_rot_legacy) {
        V3_CU_CHECK(scope.alloc(WS_U, &up.d_U, (size_t) K * (size_t) K * sizeof(float)));
        V3_CU_CHECK(cudaMemcpy(up.d_U, U_rot_legacy, (size_t) K * (size_t) K * sizeof(float), cudaMemcpyHostToDevice));
    }
    return 0;
}

static int gpu_encode_impl(
        ggml_type type,
        const float * W_host, int64_t M, int64_t K,
        const ai4_v3_hess_plan * plan,
        const float * U_rot_legacy,
        const float * pis_host,
        const ai4_v3_encode_opts & opts,
        uint8_t * dst_host, size_t dst_nbytes,
        float * elapsed_ms,
        const float * d_P_bias = nullptr,
        float * d_E_out = nullptr,
        const V3UploadedPlan * preuploaded = nullptr,
        const bool * parent_pinned = nullptr) {
    if (!ai4_v3_is_v3_type(type) || !W_host || !dst_host || M <= 0 || K <= 0) return 1;
    const size_t need = ai4_v3_tensor_nbytes(type, M, K);
    if (need == 0 || dst_nbytes != need) return 2;

    const int rb = ai4_v3_rot_size(type, K);
    const bool use_ldlq = (plan != nullptr) || (U_rot_legacy != nullptr);
    const size_t slab_b = ai4_v3_tensor_nbytes(type, 16, K);
    if (slab_b == 0 || (M % 16) != 0) return 2;

    const int64_t mem_budget_bytes = ai4_v3_is_aitk_type(type) ? (128u * 1024u * 1024u) : (256u * 1024u * 1024u);
    const int64_t max_rows_by_mem = std::max<int64_t>(
        16, (mem_budget_bytes / (K * (int64_t) sizeof(float))) & ~15LL);
    const int64_t M_chunk = std::min<int64_t>(M, std::min<int64_t>(32768, max_rows_by_mem));
    const size_t chunk_elems  = (size_t) M_chunk * (size_t) K;
    const size_t chunk_nbytes = (size_t) (M_chunk / 16) * slab_b;
    const int64_t nch = K / 128;
    const int n_passes_span = std::max(1, std::min(2, opts.refine_passes));
    const int lookahead = std::max(1, std::min(64, opts.sub16_lookahead));
    const bool timers_on = ai4_v3_timers_enabled();
    const bool aif25_fast_enc = ggml_is_aif25_v3(type) ? aif25_fast_enc_enabled() : true;
    const bool aif35_use_edges = ggml_is_aif35_v3(type) ? ai4_v3_aif35_edges_enabled() : false;

    // Diagonal H256/H128 span-batching eligibility (independent spans, zero cross-span LDLQ, no d_E_out).
    bool sb_eligible = false;
    int64_t M_buf = M_chunk;
#if !defined(AI4_V3_BENCH_BF16)
    if ((ggml_is_aif25_v3(type) || ggml_is_aif35_v3(type)) && ai4_v3_span_batch_enabled() &&
        use_ldlq && plan && plan->is_diag_only && d_E_out == nullptr) {
        const int span = ggml_is_aif25_v3(type) ? ggml_aif25_v3_span(type) : ggml_aif35_v3_span(type);
        const int sc_n = span / 128;
        const int64_t n_sp = K / span;
        const int w_words = ggml_is_aif25_v3(type) ? 10 : 14;
        if ((plan->rb == 128 || span == 256) && n_sp > 1) {
            const int64_t n_span_bufs = (n_passes_span > 1) ? 4 : 3;
            const int64_t n_s_bufs = (opts.hess_scale && !plan->S_ch.empty()) ? 2 : 0;
            const int64_t bytes_per_row =
                (n_span_bufs + n_s_bufs) * (int64_t) span * 4LL +
                9LL * 128LL * 4LL +
                (int64_t) (w_words * 2 + (n_passes_span > 1 ? sc_n * w_words : 0)) * 4LL +
                32LL;
            const int64_t sb_mem_cap_bytes = 68LL * 1024LL * 1024LL; // <70 MiB total workspace
            const int64_t max_m_eff = std::min<int64_t>(16384, sb_mem_cap_bytes / bytes_per_row);
            if (max_m_eff >= 2 * M_chunk) {
                const int64_t sp_cap = std::min<int64_t>(n_sp, max_m_eff / M_chunk);
                if (sp_cap >= 2) {
                    sb_eligible = true;
                    M_buf = M_chunk * sp_cap;
                }
            }
        }
    }
#endif

    V3ThreadDeviceCache & tcache = v3_get_thread_device_cache();
    V3GpuScope gpu_scope(tcache, parent_pinned);
    cudaEvent_t ev0 = nullptr, ev1 = nullptr, tev0 = nullptr, tev1 = nullptr;
    V3_CU_CHECK(gpu_scope.ensure_events(&ev0, &ev1, timers_on, &tev0, &tev1));

    float t_rot_ms = 0.0f, t_p0_ms = 0.0f, t_p1_ms = 0.0f, t_mm_ms = 0.0f, t_refit_ms = 0.0f, t_replay_ms = 0.0f;
    unsigned int h_chunks_sub = 0u, h_chunks_ring = 0u;
    int64_t max_sp_batch_used = 1;
    unsigned long long * d_timers_cnt = nullptr;
    if (timers_on) {
        V3_CU_CHECK(gpu_scope.alloc(WS_TIMERS_CNT, &d_timers_cnt, 8u * sizeof(unsigned long long)));
        V3_CU_CHECK(cudaMemset(d_timers_cnt, 0, 8u * sizeof(unsigned long long)));
    }
    auto tmark_start = [&]() {
        if (timers_on) (void) cudaEventRecord(tev0);
    };
    auto tmark_stop = [&](float & acc) {
        if (timers_on) {
            (void) cudaEventRecord(tev1);
            (void) cudaEventSynchronize(tev1);
            float dt = 0.0f;
            if (cudaEventElapsedTime(&dt, tev0, tev1) == cudaSuccess) acc += dt;
        }
    };

    float * d_W = nullptr, * d_Y = nullptr, * d_W_orig = nullptr;
    float * d_err = nullptr, * d_qf = nullptr;
    float * d_drow = nullptr, * d_row_w = nullptr, * d_Yspan_save = nullptr;
    float * d_Yeff_span = nullptr, * d_Qeff_span = nullptr, * d_best_qf = nullptr;
    float * d_qbest = nullptr, * d_qcand = nullptr, * d_Ebest = nullptr, * d_Gbest = nullptr;
    float * d_Ecand = nullptr, * d_Gcand = nullptr, * d_SG = nullptr, * d_Z = nullptr;
    float * d_SQ_span = nullptr, * d_SY_span = nullptr;
    aif25_edges * d_edges = nullptr;
    aif25_edges * d_aif35_edges = nullptr;
    uint8_t * d_reuse = nullptr, * d_pass2_skip = nullptr, * d_mm_active_sp = nullptr;
    int * d_next_row = nullptr, * d_seam_buf = nullptr;
    V3SpanMeta * d_sb_meta = nullptr;
    float * d_inv_lam_arr = nullptr;
    int aif25_weighted_ctas = 0, aif25_mm_ctas = 0, aif35_ctas = 0;
    float * d_aitk_mscr = nullptr, * d_aitk_adj = nullptr;
    uint64_t * d_aitk_qpack = nullptr;
    uint16_t * d_cur_du = nullptr, * d_init_du = nullptr, * d_best_du = nullptr;
    double * d_cur_j = nullptr, * d_best_j = nullptr;
    uint32_t * d_w10best = nullptr, * d_w10cand = nullptr, * d_best_w10 = nullptr;
    uint32_t * d_wdbest = nullptr, * d_wdcand = nullptr, * d_best_wd = nullptr;
    uint8_t * d_dst = nullptr, * d_arg = nullptr;
    cublasHandle_t cublas = nullptr;

    V3UploadedPlan local_up;
    const V3UploadedPlan * up = preuploaded;

    V3_CU_CHECK(gpu_scope.alloc(WS_W, &d_W, chunk_elems * sizeof(float)));
    V3_CU_CHECK(gpu_scope.alloc(WS_Y, &d_Y, chunk_elems * sizeof(float)));
    V3_CU_CHECK(gpu_scope.alloc(WS_DST, &d_dst, chunk_nbytes));

    const bool use_row_w = (opts.row_w != nullptr && opts.row_w_len >= M);
    if (use_row_w) {
        V3_CU_CHECK(gpu_scope.alloc(WS_ROW_W, &d_row_w, (size_t) M_chunk * sizeof(float)));
    }
    if (!up) {
        const bool need_plan_upload = (use_ldlq || d_E_out != nullptr);
        const int urc = v3_upload_plan(
            gpu_scope,
            need_plan_upload ? plan : nullptr,
            need_plan_upload ? U_rot_legacy : nullptr,
            pis_host, K, opts, /*upload_pis=*/true, local_up);
        if (urc != 0) return urc;
        up = &local_up;
    }
    if (use_ldlq || d_E_out != nullptr) {
        V3_CU_CHECK(gpu_scope.alloc(WS_W_ORIG, &d_W_orig, chunk_elems * sizeof(float)));
        V3_CU_CHECK(gpu_scope.alloc(WS_ERR, &d_err, (size_t) M_buf * 128u * sizeof(float)));
        cublas = tcache.cublas;
        if (!cublas) return -2;
    }
    float * d_pis_inv = up->d_pis_inv;
    float * d_U = up->d_U;
    float * d_G01 = up->d_G01;
    float * d_S_all = up->d_S_all;
    float * d_Gsub8 = up->d_Gsub8;
    float * d_Gsub16 = up->d_Gsub16;
    float * d_Gsub32 = up->d_Gsub32;
    float * d_Utile8 = up->d_Utile8;
    float * d_Utile8_blk16 = up->d_Utile8_blk16;
    float * d_Utile8_sub8 = up->d_Utile8_sub8;
    const ai4_v3_tile_diag & diag8 = up->diag8;
    const ai4_v3_tile_diag & diag8_blk16 = up->diag8_blk16;
    const ai4_v3_tile_diag & diag8_sub8 = up->diag8_sub8;
    float * d_Gpair2 = up->d_Gpair2;
    float * d_Dpair2 = up->d_Dpair2;
    float * d_Gscalar1 = up->d_Gscalar1;
    float * d_Dscalar1 = up->d_Dscalar1;

    int aitk_max_ctas = 0;
    if (ggml_is_aif25_v3(type)) {
        const int span = ggml_aif25_v3_span(type);
        const int sc_n = span / 128;
        const int64_t n_sp = K / span;
        const int max_ctas_alloc = (int) std::min<int64_t>(384, std::max<int64_t>(M_buf, M_chunk * (use_ldlq ? 1 : n_sp)));
        V3_CU_CHECK(gpu_scope.alloc(WS_ARG, &d_arg, (size_t) max_ctas_alloc * 64u * 2048u));
        if (aif25_fast_enc) {
            V3_CU_CHECK(v3_ensure_aif25_edges(tcache));
            d_edges = tcache.d_edges;
        }
        if (use_ldlq) {
            if (aif25_fast_enc) {
                int device, sms, weighted, mm;
                V3_CU_CHECK(cudaGetDevice(&device));
                V3_CU_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device));
                V3_CU_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&weighted, k_v3_aif25_encode_chunk128<true, false, true>, 256, 0));
                V3_CU_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&mm, k_v3_aif25_encode_chunk128<false, false, true>, 256, 0));
                aif25_weighted_ctas = std::min(max_ctas_alloc, sms * weighted);
                aif25_mm_ctas = std::min(max_ctas_alloc, sms * mm);
            }
            if (opts.mm_iters > 1 || n_passes_span > 1 || (sb_eligible && opts.mm_iters > 0)) {
                V3_CU_CHECK(gpu_scope.alloc(WS_REUSE, &d_reuse, (size_t) M_buf));
            }
            if (n_passes_span > 1) {
                V3_CU_CHECK(gpu_scope.alloc(WS_PASS2_SKIP, &d_pass2_skip, (size_t) M_buf));
                V3_CU_CHECK(gpu_scope.alloc(WS_INIT_DU, &d_init_du, (size_t) M_buf * sizeof(uint16_t)));
            }
            V3_CU_CHECK(gpu_scope.alloc(WS_NEXT_ROW, &d_next_row, sizeof(int)));
            if (opts.mm_reuse_seam && opts.mm_iters > 0) {
                V3_CU_CHECK(gpu_scope.alloc(WS_SEAM_BUF, &d_seam_buf, (size_t) M_buf * sizeof(int)));
            }
            if (sb_eligible) {
                V3_CU_CHECK(gpu_scope.alloc(WS_SB_META, &d_sb_meta, (size_t) n_sp * sizeof(V3SpanMeta)));
                V3_CU_CHECK(gpu_scope.alloc(WS_INV_LAM_ARR, &d_inv_lam_arr, (size_t) n_sp * sizeof(float)));
                V3_CU_CHECK(gpu_scope.alloc(WS_MM_ACTIVE_SP, &d_mm_active_sp, (size_t) n_sp));
            }
            V3_CU_CHECK(gpu_scope.alloc(WS_QF, &d_qf, chunk_elems * sizeof(float)));
            V3_CU_CHECK(gpu_scope.alloc(WS_DROW, &d_drow, (size_t) M_buf * sizeof(float)));
            V3_CU_CHECK(gpu_scope.alloc(WS_YSPAN_SAVE, &d_Yspan_save, (size_t) M_buf * (size_t) span * sizeof(float)));
            V3_CU_CHECK(gpu_scope.alloc(WS_YEFF_SPAN, &d_Yeff_span,  (size_t) M_buf * (size_t) span * sizeof(float)));
            V3_CU_CHECK(gpu_scope.alloc(WS_QEFF_SPAN, &d_Qeff_span,  (size_t) M_buf * (size_t) span * sizeof(float)));
            V3_CU_CHECK(gpu_scope.alloc(WS_CUR_DU, &d_cur_du,  (size_t) M_buf * sizeof(uint16_t)));
            V3_CU_CHECK(gpu_scope.alloc(WS_BEST_DU, &d_best_du, (size_t) M_buf * sizeof(uint16_t)));
            V3_CU_CHECK(gpu_scope.alloc(WS_CUR_J, &d_cur_j,   (size_t) M_buf * sizeof(double)));
            V3_CU_CHECK(gpu_scope.alloc(WS_BEST_J, &d_best_j,  (size_t) M_buf * sizeof(double)));
            if (n_passes_span > 1) {
                V3_CU_CHECK(gpu_scope.alloc(WS_BEST_QF, &d_best_qf,  (size_t) M_buf * (size_t) span * sizeof(float)));
                V3_CU_CHECK(gpu_scope.alloc(WS_BEST_W10, &d_best_w10, (size_t) M_buf * (size_t) (sc_n * 10) * sizeof(uint32_t)));
            }
            V3_CU_CHECK(gpu_scope.alloc(WS_QBEST, &d_qbest, (size_t) M_buf * 128u * sizeof(float)));
            V3_CU_CHECK(gpu_scope.alloc(WS_QCAND, &d_qcand, (size_t) M_buf * 128u * sizeof(float)));
            V3_CU_CHECK(gpu_scope.alloc(WS_EBEST, &d_Ebest, (size_t) M_buf * 128u * sizeof(float)));
            V3_CU_CHECK(gpu_scope.alloc(WS_GBEST, &d_Gbest, (size_t) M_buf * 128u * sizeof(float)));
            V3_CU_CHECK(gpu_scope.alloc(WS_ECAND, &d_Ecand, (size_t) M_buf * 128u * sizeof(float)));
            V3_CU_CHECK(gpu_scope.alloc(WS_GCAND, &d_Gcand, (size_t) M_buf * 128u * sizeof(float)));
            V3_CU_CHECK(gpu_scope.alloc(WS_SG, &d_SG,    (size_t) M_buf * 128u * sizeof(float)));
            V3_CU_CHECK(gpu_scope.alloc(WS_Z, &d_Z,     (size_t) M_buf * 128u * sizeof(float)));
            if (plan && d_S_all && opts.hess_scale) {
                V3_CU_CHECK(gpu_scope.alloc(WS_SQ_SPAN, &d_SQ_span, (size_t) sc_n * (size_t) M_buf * 128u * sizeof(float)));
                V3_CU_CHECK(gpu_scope.alloc(WS_SY_SPAN, &d_SY_span, (size_t) sc_n * (size_t) M_buf * 128u * sizeof(float)));
            }
            V3_CU_CHECK(gpu_scope.alloc(WS_W10BEST, &d_w10best, (size_t) M_buf * 10u * sizeof(uint32_t)));
            V3_CU_CHECK(gpu_scope.alloc(WS_W10CAND, &d_w10cand, (size_t) M_buf * 10u * sizeof(uint32_t)));
        }
    } else if (ggml_is_aif35_v3(type)) {
        const int span = ggml_aif35_v3_span(type);
        const int sc_n = span / 128;
        const int64_t n_sp = K / span;
        const bool need_span_loop = use_ldlq || (d_E_out != nullptr);
        const int max_ctas_alloc = (int) std::min<int64_t>(384, std::max<int64_t>(M_buf, M_chunk * (need_span_loop ? 1 : n_sp)));
        V3_CU_CHECK(gpu_scope.alloc(WS_ARG, &d_arg, (size_t) max_ctas_alloc * 64u * 512u));
        if (aif35_use_edges) {
            V3_CU_CHECK(v3_ensure_aif35_edges(tcache));
            d_aif35_edges = tcache.d_aif35_edges;
        }
        {
            int device, sms, occ;
            V3_CU_CHECK(cudaGetDevice(&device));
            V3_CU_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device));
            if (aif35_use_edges) {
                V3_CU_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, k_v3_aif35_encode_chunk128<true>, 256, 0));
            } else {
                V3_CU_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, k_v3_aif35_encode_chunk128<false>, 256, 0));
            }
            aif35_ctas = std::min(max_ctas_alloc, sms * occ);
        }
        if (need_span_loop) {
            if (opts.mm_iters > 1 || n_passes_span > 1 || (sb_eligible && opts.mm_iters > 0)) {
                V3_CU_CHECK(gpu_scope.alloc(WS_REUSE, &d_reuse, (size_t) M_buf));
            }
            if (n_passes_span > 1) {
                V3_CU_CHECK(gpu_scope.alloc(WS_PASS2_SKIP, &d_pass2_skip, (size_t) M_buf));
                V3_CU_CHECK(gpu_scope.alloc(WS_INIT_DU, &d_init_du, (size_t) M_buf * sizeof(uint16_t)));
            }
            V3_CU_CHECK(gpu_scope.alloc(WS_NEXT_ROW, &d_next_row, sizeof(int)));
            if (opts.mm_reuse_seam && opts.mm_iters > 0) {
                V3_CU_CHECK(gpu_scope.alloc(WS_SEAM_BUF, &d_seam_buf, (size_t) M_buf * sizeof(int)));
            }
            if (sb_eligible) {
                V3_CU_CHECK(gpu_scope.alloc(WS_SB_META, &d_sb_meta, (size_t) n_sp * sizeof(V3SpanMeta)));
                V3_CU_CHECK(gpu_scope.alloc(WS_INV_LAM_ARR, &d_inv_lam_arr, (size_t) n_sp * sizeof(float)));
                V3_CU_CHECK(gpu_scope.alloc(WS_MM_ACTIVE_SP, &d_mm_active_sp, (size_t) n_sp));
            }
            V3_CU_CHECK(gpu_scope.alloc(WS_QF, &d_qf, chunk_elems * sizeof(float)));
            V3_CU_CHECK(gpu_scope.alloc(WS_DROW, &d_drow, (size_t) M_buf * sizeof(float)));
            V3_CU_CHECK(gpu_scope.alloc(WS_YSPAN_SAVE, &d_Yspan_save, (size_t) M_buf * (size_t) span * sizeof(float)));
            V3_CU_CHECK(gpu_scope.alloc(WS_YEFF_SPAN, &d_Yeff_span,  (size_t) M_buf * (size_t) span * sizeof(float)));
            V3_CU_CHECK(gpu_scope.alloc(WS_QEFF_SPAN, &d_Qeff_span,  (size_t) M_buf * (size_t) span * sizeof(float)));
            V3_CU_CHECK(gpu_scope.alloc(WS_CUR_DU, &d_cur_du,  (size_t) M_buf * sizeof(uint16_t)));
            V3_CU_CHECK(gpu_scope.alloc(WS_BEST_DU, &d_best_du, (size_t) M_buf * sizeof(uint16_t)));
            V3_CU_CHECK(gpu_scope.alloc(WS_CUR_J, &d_cur_j,   (size_t) M_buf * sizeof(double)));
            V3_CU_CHECK(gpu_scope.alloc(WS_BEST_J, &d_best_j,  (size_t) M_buf * sizeof(double)));
            if (n_passes_span > 1) {
                V3_CU_CHECK(gpu_scope.alloc(WS_BEST_QF, &d_best_qf,  (size_t) M_buf * (size_t) span * sizeof(float)));
                V3_CU_CHECK(gpu_scope.alloc(WS_BEST_W10, &d_best_w10, (size_t) M_buf * (size_t) (sc_n * 14) * sizeof(uint32_t)));
            }
            V3_CU_CHECK(gpu_scope.alloc(WS_QBEST, &d_qbest, (size_t) M_buf * 128u * sizeof(float)));
            V3_CU_CHECK(gpu_scope.alloc(WS_QCAND, &d_qcand, (size_t) M_buf * 128u * sizeof(float)));
            V3_CU_CHECK(gpu_scope.alloc(WS_EBEST, &d_Ebest, (size_t) M_buf * 128u * sizeof(float)));
            V3_CU_CHECK(gpu_scope.alloc(WS_GBEST, &d_Gbest, (size_t) M_buf * 128u * sizeof(float)));
            V3_CU_CHECK(gpu_scope.alloc(WS_ECAND, &d_Ecand, (size_t) M_buf * 128u * sizeof(float)));
            V3_CU_CHECK(gpu_scope.alloc(WS_GCAND, &d_Gcand, (size_t) M_buf * 128u * sizeof(float)));
            V3_CU_CHECK(gpu_scope.alloc(WS_SG, &d_SG,    (size_t) M_buf * 128u * sizeof(float)));
            V3_CU_CHECK(gpu_scope.alloc(WS_Z, &d_Z,     (size_t) M_buf * 128u * sizeof(float)));
            if (plan && d_S_all && opts.hess_scale) {
                V3_CU_CHECK(gpu_scope.alloc(WS_SQ_SPAN, &d_SQ_span, (size_t) sc_n * (size_t) M_buf * 128u * sizeof(float)));
                V3_CU_CHECK(gpu_scope.alloc(WS_SY_SPAN, &d_SY_span, (size_t) sc_n * (size_t) M_buf * 128u * sizeof(float)));
            }
            V3_CU_CHECK(gpu_scope.alloc(WS_WDBEST, &d_wdbest, (size_t) M_buf * 14u * sizeof(uint32_t)));
            V3_CU_CHECK(gpu_scope.alloc(WS_WDCAND, &d_wdcand, (size_t) M_buf * 14u * sizeof(uint32_t)));
        }
    } else if (ai4_v3_is_aitk_type(type)) {
        const int kbits = ai4_v3_aitk_k(type);
        const int units = ai4_v3_aitk_units(type);
        const int span  = units * 128;
        const int G     = 1 << (16 - kbits);
        const int tw    = 4 * kbits;
        int aitk_dev = 0, aitk_sms = 0;
        V3_CU_CHECK(cudaGetDevice(&aitk_dev));
        V3_CU_CHECK(cudaDeviceGetAttribute(&aitk_sms, cudaDevAttrMultiProcessorCount, aitk_dev));
        const int cta_cap = ai4_v3_aitk_cta_cap(kbits, aitk_sms, opts.aitk_cta_cap);
        aitk_max_ctas = (int) std::min<int64_t>(cta_cap, M_chunk);
        V3_CU_CHECK(gpu_scope.alloc(WS_ARG, &d_arg, (size_t) aitk_max_ctas * 128u * (size_t) G));
        if (kbits == 2) {
            V3_CU_CHECK(gpu_scope.alloc(WS_AITK_MSCR, &d_aitk_mscr, (size_t) aitk_max_ctas * 2u * (size_t) G * sizeof(float)));
        }
        if (d_Utile8 != nullptr && diag8.device != nullptr) {
            V3_CU_CHECK(gpu_scope.alloc(WS_AITK_QPACK, &d_aitk_qpack, (size_t) aitk_max_ctas * 2u * (size_t) G * sizeof(uint64_t)));
            V3_CU_CHECK(gpu_scope.alloc(WS_AITK_ADJ, &d_aitk_adj, (size_t) aitk_max_ctas * (size_t) G * sizeof(float)));
        }
        V3_CU_CHECK(gpu_scope.alloc(WS_QF, &d_qf, chunk_elems * sizeof(float)));
        V3_CU_CHECK(gpu_scope.alloc(WS_DROW, &d_drow, (size_t) M_chunk * sizeof(float)));
        V3_CU_CHECK(gpu_scope.alloc(WS_YSPAN_SAVE, &d_Yspan_save, (size_t) M_chunk * (size_t) span * sizeof(float)));
        V3_CU_CHECK(gpu_scope.alloc(WS_YEFF_SPAN, &d_Yeff_span,  (size_t) M_chunk * (size_t) span * sizeof(float)));
        V3_CU_CHECK(gpu_scope.alloc(WS_QEFF_SPAN, &d_Qeff_span,  (size_t) M_chunk * (size_t) span * sizeof(float)));
        V3_CU_CHECK(gpu_scope.alloc(WS_CUR_DU, &d_cur_du,  (size_t) M_chunk * sizeof(uint16_t)));
        V3_CU_CHECK(gpu_scope.alloc(WS_BEST_DU, &d_best_du, (size_t) M_chunk * sizeof(uint16_t)));
        V3_CU_CHECK(gpu_scope.alloc(WS_CUR_J, &d_cur_j,   (size_t) M_chunk * sizeof(double)));
        V3_CU_CHECK(gpu_scope.alloc(WS_BEST_J, &d_best_j,  (size_t) M_chunk * sizeof(double)));
        if (n_passes_span > 1) {
            V3_CU_CHECK(gpu_scope.alloc(WS_BEST_QF, &d_best_qf, (size_t) M_chunk * (size_t) span * sizeof(float)));
            V3_CU_CHECK(gpu_scope.alloc(WS_BEST_WD, &d_best_wd, (size_t) (M_chunk / 16) * (size_t) units * 16u * (size_t) tw * sizeof(uint32_t)));
        }
        V3_CU_CHECK(gpu_scope.alloc(WS_QBEST, &d_qbest, (size_t) M_chunk * 128u * sizeof(float)));
        V3_CU_CHECK(gpu_scope.alloc(WS_WDBEST, &d_wdbest, (size_t) M_chunk * (size_t) tw * sizeof(uint32_t)));
        if (use_ldlq && plan && d_S_all && opts.hess_scale) {
            V3_CU_CHECK(gpu_scope.alloc(WS_SQ_SPAN, &d_SQ_span, (size_t) units * (size_t) M_chunk * 128u * sizeof(float)));
            V3_CU_CHECK(gpu_scope.alloc(WS_SY_SPAN, &d_SY_span, (size_t) units * (size_t) M_chunk * 128u * sizeof(float)));
        }
        if (use_ldlq) {
            V3_CU_CHECK(gpu_scope.alloc(WS_QCAND, &d_qcand, (size_t) M_chunk * 128u * sizeof(float)));
            V3_CU_CHECK(gpu_scope.alloc(WS_WDCAND, &d_wdcand, (size_t) M_chunk * (size_t) tw * sizeof(uint32_t)));
            V3_CU_CHECK(gpu_scope.alloc(WS_EBEST, &d_Ebest, (size_t) M_chunk * 128u * sizeof(float)));
            V3_CU_CHECK(gpu_scope.alloc(WS_GBEST, &d_Gbest, (size_t) M_chunk * 128u * sizeof(float)));
            V3_CU_CHECK(gpu_scope.alloc(WS_ECAND, &d_Ecand, (size_t) M_chunk * 128u * sizeof(float)));
            V3_CU_CHECK(gpu_scope.alloc(WS_GCAND, &d_Gcand, (size_t) M_chunk * 128u * sizeof(float)));
            V3_CU_CHECK(gpu_scope.alloc(WS_SG, &d_SG,    (size_t) M_chunk * 128u * sizeof(float)));
            V3_CU_CHECK(gpu_scope.alloc(WS_Z, &d_Z,     (size_t) M_chunk * 128u * sizeof(float)));
        }
    }

    int rc = 0;
    float total_ms = 0.0f;

    for (int64_t row0 = 0; row0 < M && rc == 0; row0 += M_chunk) {
        const int64_t M_cur = std::min<int64_t>(M_chunk, M - row0);
        const size_t cur_elems  = (size_t) M_cur * (size_t) K;
        const size_t cur_nbytes = (size_t) (M_cur / 16) * slab_b;

        gpu_scope.need_sync_on_exit = true;
        V3_CU_CHECK(cudaMemset(d_dst, 0, cur_nbytes));
        V3_CU_CHECK(cudaMemcpy(d_W, W_host + (size_t) row0 * (size_t) K, cur_elems * sizeof(float), cudaMemcpyHostToDevice));
        if (d_row_w) {
            V3_CU_CHECK(cudaMemcpy(d_row_w, opts.row_w + (size_t) row0, (size_t) M_cur * sizeof(float), cudaMemcpyHostToDevice));
        }
        V3_CU_CHECK(cudaEventRecord(ev0));
        tmark_start();

        // Step 1: Coalesced Hadamard rotation on GPU
        const dim3 rot_grid((unsigned) M_cur, (unsigned) (K / rb));
        if (rb == 256) k_v3_rot_fwht<256><<<rot_grid, 32>>>(d_W, d_pis_inv, d_Y, d_W_orig, K);
        else           k_v3_rot_fwht<128><<<rot_grid, 32>>>(d_W, d_pis_inv, d_Y, d_W_orig, K);
        V3_CU_CHECK(cudaGetLastError());

        // Optional Two-Sided Wavefront row-bias P_row_bias: shifts target d_Y while leaving d_W_orig = Y_0 exact!
        if (d_P_bias) {
            const unsigned nb_add = (unsigned) ((cur_elems + 255u) / 256u);
            k_v3_add_inplace<<<nb_add, 256>>>(d_Y, d_P_bias + (size_t) row0 * (size_t) K, cur_elems);
            V3_CU_CHECK(cudaGetLastError());
        }
        tmark_stop(t_rot_ms);

        // Inter-128 Block-LDLQ update helper via cublasSgemm onto [dst_col0 .. dst_col_limit):
        auto run_ldlq_128_range = [&](int64_t ch, int64_t dst_col0, int64_t dst_col_limit) -> int {
            const int64_t col0 = ch * 128;
            const int64_t col_next = col0 + 128;
            const int64_t dst_start = std::max(col_next, dst_col0);
            const int64_t lim = std::min(K, dst_col_limit);
            if (!use_ldlq || dst_start >= lim) return 0;
            {
                int cur = g_v3_test_fail_ldlq_after.load(std::memory_order_relaxed);
                while (cur > 0) {
                    if (g_v3_test_fail_ldlq_after.compare_exchange_weak(cur, cur - 1, std::memory_order_acq_rel)) {
                        if (cur == 1) return -2;
                        break;
                    }
                }
            }
            const float alpha = 1.0f, beta = 1.0f;
            if (plan && plan->is_diag_only) {
                if (plan->rb == 256 && (ch & 1) == 0 && col_next >= dst_start && col_next + 128 <= lim && d_G01) {
                    V3_CUBLAS_CHECK(cublasSgemm(
                        cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                        128, (int) M_cur, 128,
                        &alpha,
                        d_G01 + (size_t) (ch / 2) * 128u * 128u, 128,
                        d_err, 128,
                        &beta,
                        d_Y + (size_t) col_next, (int) K));
                }
                return 0;
            }
            if (!d_U) return 0;
            const int rem = (int) (lim - dst_start);
            V3_CUBLAS_CHECK(cublasSgemm(
                cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                rem, (int) M_cur, 128,
                &alpha,
                d_U + (size_t) col0 * (size_t) K + (size_t) dst_start, (int) K,
                d_err, 128,
                &beta,
                d_Y + (size_t) dst_start, (int) K));
            return 0;
        };
        auto run_ldlq_128_lim = [&](int64_t ch, int64_t col_limit) -> int {
            return run_ldlq_128_range(ch, ch * 128 + 128, col_limit);
        };
        auto run_ldlq_128 = [&](int64_t ch, bool only_next128) -> int {
            return run_ldlq_128_lim(ch, only_next128 ? (ch * 128 + 256) : K);
        };

        auto select_sub_blk = [&](int64_t ch) -> int {
            if (!plan) return 0;
            if (opts.ldlq_mode == AI4_V3_LDLQ_SUBBLK8 && d_Gsub8) return 8;
            if (opts.ldlq_mode == AI4_V3_LDLQ_SUBBLK16) return 16;
            if (opts.ldlq_mode == AI4_V3_LDLQ_SUBBLK32) return 32;
            if ((opts.ldlq_mode == AI4_V3_LDLQ_AUTO || opts.ldlq_mode == AI4_V3_LDLQ_AUTO_BLK8 || opts.ldlq_mode == AI4_V3_LDLQ_BLK8) &&
                plan->intra_gain_db[(size_t) ch] > 0.45f) return 16;
            return 0;
        };

        auto run_span_feedback = [&](const float * d_src_full, int64_t sp, int sc_n, float * d_dst_span) -> int {
            if (!use_ldlq || sc_n <= 1) return 0;
            const int span = sc_n * 128;
            const int64_t sp_col0 = sp * (int64_t) span;
            const int64_t sp_col_end = sp_col0 + (int64_t) span;
            const float alpha = 1.0f, beta = 1.0f;
            for (int u = 0; u < sc_n - 1; ++u) {
                const int64_t ch = sp * (int64_t) sc_n + (int64_t) u;
                const int64_t col0 = ch * 128;
                const int64_t col_next = col0 + 128;
                const int dst_rel = (u + 1) * 128;
                if (plan && plan->is_diag_only) {
                    if (plan->rb == 256 && (ch & 1) == 0 && col_next + 128 <= sp_col_end && d_G01) {
                        V3_CUBLAS_CHECK(cublasSgemm(
                            cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                            128, (int) M_cur, 128,
                            &alpha,
                            d_G01 + (size_t) (ch / 2) * 128u * 128u, 128,
                            d_src_full + (size_t) col0, (int) K,
                            &beta,
                            d_dst_span + (size_t) dst_rel, span));
                    }
                } else if (d_U) {
                    const int rem = (int) (sp_col_end - col_next);
                    V3_CUBLAS_CHECK(cublasSgemm(
                        cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                        rem, (int) M_cur, 128,
                        &alpha,
                        d_U + (size_t) col0 * (size_t) K + (size_t) col_next, (int) K,
                        d_src_full + (size_t) col0, (int) K,
                        &beta,
                        d_dst_span + (size_t) dst_rel, span));
                }
            }
            return 0;
        };

        auto run_span_cond_refit = [&](int64_t sp, int sc_n, bool build_sy_now) -> int {
            const int span = sc_n * 128;
            const int64_t sp_col0 = sp * (int64_t) span;
            const float one = 1.0f, zero = 0.0f;
            V3_CU_CHECK(cudaMemcpy2D(
                d_Qeff_span, (size_t) span * sizeof(float),
                d_qf + (size_t) sp_col0, (size_t) K * sizeof(float),
                (size_t) span * sizeof(float), (size_t) M_cur, cudaMemcpyDeviceToDevice));
            if (use_ldlq && sc_n > 1) {
                const int rc_fb = run_span_feedback(d_qf, sp, sc_n, d_Qeff_span);
                if (rc_fb != 0) return rc_fb;
            }
            const bool use_S = (use_ldlq && plan && d_S_all && opts.hess_scale && d_SQ_span && d_SY_span);
            if (use_S) {
                for (int u = 0; u < sc_n; ++u) {
                    const int64_t ch = sp * (int64_t) sc_n + (int64_t) u;
                    const float * d_Sch = d_S_all + (size_t) ch * 128u * 128u;
                    float * sq_u = d_SQ_span + (size_t) u * (size_t) M_cur * 128u;
                    V3_CUBLAS_CHECK(cublasSgemm(
                        cublas, CUBLAS_OP_N, CUBLAS_OP_N, 128, (int) M_cur, 128,
                        &one, d_Sch, 128, d_Qeff_span + (size_t) u * 128u, span, &zero, sq_u, 128));
                    if (build_sy_now) {
                        float * sy_u = d_SY_span + (size_t) u * (size_t) M_cur * 128u;
                        V3_CUBLAS_CHECK(cublasSgemm(
                            cublas, CUBLAS_OP_N, CUBLAS_OP_N, 128, (int) M_cur, 128,
                            &one, d_Sch, 128, d_Yeff_span + (size_t) u * 128u, span, &zero, sy_u, 128));
                    }
                }
            }
            k_v3_cond_refit_span_scale<<<(unsigned) M_cur, 128>>>(
                d_Qeff_span, d_Yeff_span,
                use_S ? d_SQ_span : nullptr,
                use_S ? d_SY_span : nullptr,
                d_drow, d_cur_du, d_cur_j, M_cur, span, sc_n);
            V3_CU_CHECK(cudaGetLastError());
            return 0;
        };

        if (ggml_is_aif25_v3(type)) {
            const int span = ggml_aif25_v3_span(type);
            const int sc_n = span / 128;
            const int64_t n_sp = K / span;
            const int max_ctas = (int) std::min<int64_t>(384, M_cur * (use_ldlq ? 1 : n_sp));

            if (!use_ldlq) {
                tmark_start();
                if (aif25_fast_enc) {
                    if (span == 256) k_v3_aif25_encode_span_fast<256, false, true><<<max_ctas, 256>>>(d_Y, d_dst, d_arg, d_edges, M_cur, K);
                    else             k_v3_aif25_encode_span_fast<128, false, true><<<max_ctas, 256>>>(d_Y, d_dst, d_arg, d_edges, M_cur, K);
                } else {
                    if (span == 256) k_v3_aif25_encode_span_fast<256, true, false><<<max_ctas, 256>>>(d_Y, d_dst, d_arg, nullptr, M_cur, K);
                    else             k_v3_aif25_encode_span_fast<128, true, false><<<max_ctas, 256>>>(d_Y, d_dst, d_arg, nullptr, M_cur, K);
                }
                V3_CU_CHECK(cudaGetLastError());
                tmark_stop(t_p0_ms);
            } else {
                const int n_passes = n_passes_span;
                const float one = 1.0f, zero = 0.0f;
                const bool need_cross_span = !(plan && plan->is_diag_only && (plan->rb == 128 || span == 256));
                const bool allow_aif25_mm =
                    (opts.ldlq_mode == AI4_V3_LDLQ_MM_VITERBI || opts.ldlq_mode == AI4_V3_LDLQ_AUTO ||
                     opts.ldlq_mode == AI4_V3_LDLQ_AUTO_BLK8 || opts.ldlq_mode == AI4_V3_LDLQ_BLK8) ||
                    (opts.mm_on_subblk && (opts.ldlq_mode == AI4_V3_LDLQ_SUBBLK8 ||
                                           opts.ldlq_mode == AI4_V3_LDLQ_SUBBLK16 ||
                                           opts.ldlq_mode == AI4_V3_LDLQ_SUBBLK32));
                const bool psp_ok = opts.use_psp && opts.use_ldlq;

                for (int64_t sp0 = 0; sp0 < n_sp && rc == 0; ) {
                    int64_t sp_batch = 1;
                    if (sb_eligible && (n_sp - sp0) > 1 && M_buf >= 2 * M_cur) {
                        const int64_t rem = n_sp - sp0;
                        const int64_t max_sp = std::min<int64_t>(rem, M_buf / M_cur);
                        const int64_t n_b = (rem + max_sp - 1) / max_sp;
                        sp_batch = (rem + n_b - 1) / n_b;
                        // Keep negative-diagonal full-history chunks on sp_batch=1 so batched waves stay at 3 CTAs/SM.
                        for (int64_t s = 0; s < sp_batch; ++s) {
                            bool need_full = false;
                            for (int c_in = 0; c_in < sc_n; ++c_in) {
                                const int64_t ch = (sp0 + s) * sc_n + c_in;
                                const int sbw = select_sub_blk(ch);
                                aif25_chunk_dispatch dtmp;
                                if (!aif25_select_chunk_dispatch(diag8, diag8_blk16, sbw, (size_t) ch, aif25_fast_enc, dtmp, &diag8_sub8)) return 2;
                                if (dtmp.full_history) { need_full = true; break; }
                            }
                            if (need_full) {
                                sp_batch = (s == 0) ? 1 : s;
                                break;
                            }
                        }
                    }
                    max_sp_batch_used = std::max(max_sp_batch_used, sp_batch);
                    const int64_t M_eff = sp_batch * M_cur;
                    const int64_t m_per_sp_arg = (sp_batch > 1) ? M_cur : 0;
                    const int64_t sp_col0 = sp0 * (int64_t) span;
                    const int64_t sp_col_end = sp_col0 + (int64_t) span;
                    const int w_ctas = (int) std::min<int64_t>(aif25_weighted_ctas, M_eff);
                    const int m_ctas = (int) std::min<int64_t>(aif25_mm_ctas, M_eff);
                    const int fb_ctas = (int) std::min<int64_t>(384, M_eff);

                    if (sp_batch == 1) {
                        V3_CU_CHECK(cudaMemcpy2D(
                            d_Yspan_save, (size_t) span * sizeof(float),
                            d_Y + (size_t) sp_col0, (size_t) K * sizeof(float),
                            (size_t) span * sizeof(float), (size_t) M_cur, cudaMemcpyDeviceToDevice));
                        V3_CU_CHECK(cudaMemcpy(d_Yeff_span, d_Yspan_save, (size_t) M_cur * (size_t) span * sizeof(float), cudaMemcpyDeviceToDevice));
                        rc = run_span_feedback(d_W_orig, sp0, sc_n, d_Yeff_span);
                    } else {
                        k_v3_pack_spans<<<(unsigned) M_eff, 128>>>(d_Y, d_Yspan_save, M_eff, M_cur, K, sp0, span);
                        V3_CU_CHECK(cudaGetLastError());
                        V3_CU_CHECK(cudaMemcpy(d_Yeff_span, d_Yspan_save, (size_t) M_eff * (size_t) span * sizeof(float), cudaMemcpyDeviceToDevice));
                        if (sc_n > 1 && plan && plan->is_diag_only && plan->rb == 256 && d_G01) {
                            V3_CUBLAS_CHECK(cublasSgemmStridedBatched(
                                cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                                128, (int) M_cur, 128,
                                &one,
                                d_G01 + (size_t) sp0 * 128u * 128u, 128, (long long) (128u * 128u),
                                d_W_orig + (size_t) sp_col0, (int) K, (long long) span,
                                &one,
                                d_Yeff_span + 128u, span, (long long) ((size_t) M_cur * (size_t) span),
                                (int) sp_batch));
                        }
                    }
                    if (rc != 0) break;

                    k_v3_init_span_scale<<<(unsigned) M_eff, 128>>>(
                        d_Y, d_drow, d_cur_du, M_eff, K, sp0, span, d_init_du, m_per_sp_arg);
                    V3_CU_CHECK(cudaGetLastError());

                    for (int pass = 0; pass < n_passes && rc == 0; ++pass) {
                        const uint8_t * pass_skip = nullptr;
                        if (pass > 0) {
                            if (sp_batch == 1) {
                                V3_CU_CHECK(cudaMemcpy2D(
                                    d_Y + (size_t) sp_col0, (size_t) K * sizeof(float),
                                    d_Yspan_save, (size_t) span * sizeof(float),
                                    (size_t) span * sizeof(float), (size_t) M_cur, cudaMemcpyDeviceToDevice));
                            } else {
                                k_v3_unpack_spans<<<(unsigned) M_eff, 128>>>(d_Yspan_save, d_Y, M_eff, M_cur, K, sp0, span);
                                V3_CU_CHECK(cudaGetLastError());
                            }
                            const unsigned nb_sk = (unsigned) ((M_eff + 255) / 256);
                            k_v3_build_pass2_skip<<<nb_sk, 256>>>(d_init_du, d_cur_du, d_pass2_skip, M_eff, d_timers_cnt);
                            V3_CU_CHECK(cudaGetLastError());
                            pass_skip = d_pass2_skip;
                        }

                        for (int c_in = 0; c_in < sc_n && rc == 0; ++c_in) {
                            int64_t ch = sp0 * sc_n + c_in;
                            const V3SpanMeta * meta_ptr = nullptr;
                            const float * inv_lam_arr = nullptr;
                            const uint8_t * mm_active_sp = nullptr;
                            bool any_mm_in_batch = false;
                            int sbw_single = 0;
                            const float * d_Gsub_single = nullptr;
                            const float * d_Ut_single = nullptr;
                            aif25_chunk_dispatch disp_single;

                            if (sp_batch == 1) {
                                sbw_single = select_sub_blk(ch);
                                if (pass == 0) { if (sbw_single > 0) ++h_chunks_sub; else ++h_chunks_ring; }
                                d_Gsub_single = (sbw_single == 8 && d_Gsub8) ? (d_Gsub8 + (size_t) ch * 128u * 128u)
                                              : (sbw_single == 16 && d_Gsub16) ? (d_Gsub16 + (size_t) ch * 128u * 128u)
                                              : (sbw_single == 32 && d_Gsub32) ? (d_Gsub32 + (size_t) ch * 128u * 128u) : nullptr;
                                d_Ut_single = !psp_ok ? nullptr
                                    : ((sbw_single == 0 && d_Utile8) ? (d_Utile8 + (size_t) ch * 16u * 64u)
                                    : ((sbw_single == 16 && d_Utile8_blk16) ? (d_Utile8_blk16 + (size_t) ch * 16u * 64u)
                                    : ((sbw_single == 8 && d_Utile8_sub8) ? (d_Utile8_sub8 + (size_t) ch * 16u * 64u) : nullptr)));
                                if (!aif25_select_chunk_dispatch(diag8, diag8_blk16, sbw_single, (size_t) ch, aif25_fast_enc, disp_single, &diag8_sub8)) return 2;
                                any_mm_in_batch = (sbw_single == 0 || opts.mm_on_subblk) && plan && d_S_all && opts.mm_iters > 0 && allow_aif25_mm;
                            } else {
                                std::vector<V3SpanMeta> h_meta((size_t) sp_batch);
                                std::vector<float> h_inv((size_t) sp_batch, 1.0f);
                                std::vector<uint8_t> h_mm((size_t) sp_batch, 0u);
                                for (int64_t s = 0; s < sp_batch; ++s) {
                                    const int64_t ch_s = (sp0 + s) * sc_n + c_in;
                                    const int sbw_s = select_sub_blk(ch_s);
                                    if (pass == 0) { if (sbw_s > 0) ++h_chunks_sub; else ++h_chunks_ring; }
                                    const float * gs = (sbw_s == 8 && d_Gsub8) ? (d_Gsub8 + (size_t) ch_s * 128u * 128u)
                                                     : (sbw_s == 16 && d_Gsub16) ? (d_Gsub16 + (size_t) ch_s * 128u * 128u)
                                                     : (sbw_s == 32 && d_Gsub32) ? (d_Gsub32 + (size_t) ch_s * 128u * 128u) : nullptr;
                                    const float * ut = !psp_ok ? nullptr
                                        : ((sbw_s == 0 && d_Utile8) ? (d_Utile8 + (size_t) ch_s * 16u * 64u)
                                        : ((sbw_s == 16 && d_Utile8_blk16) ? (d_Utile8_blk16 + (size_t) ch_s * 16u * 64u)
                                        : ((sbw_s == 8 && d_Utile8_sub8) ? (d_Utile8_sub8 + (size_t) ch_s * 16u * 64u) : nullptr)));
                                    aif25_chunk_dispatch ds;
                                    if (!aif25_select_chunk_dispatch(diag8, diag8_blk16, sbw_s, (size_t) ch_s, aif25_fast_enc, ds, &diag8_sub8)) return 2;
                                    h_meta[(size_t) s] = { gs, ut, ds.device, sbw_s, 0 };
                                    if (plan && d_S_all && opts.mm_iters > 0 && allow_aif25_mm && (sbw_s == 0 || opts.mm_on_subblk)) {
                                        h_inv[(size_t) s] = 1.0f / std::max(1e-12f, plan->S_lam_max[(size_t) ch_s]);
                                        h_mm[(size_t) s] = 1u;
                                        any_mm_in_batch = true;
                                    }
                                }
                                V3_CU_CHECK(cudaMemcpy(d_sb_meta, h_meta.data(), h_meta.size() * sizeof(V3SpanMeta), cudaMemcpyHostToDevice));
                                meta_ptr = d_sb_meta;
                                if (any_mm_in_batch) {
                                    V3_CU_CHECK(cudaMemcpy(d_inv_lam_arr, h_inv.data(), h_inv.size() * sizeof(float), cudaMemcpyHostToDevice));
                                    V3_CU_CHECK(cudaMemcpy(d_mm_active_sp, h_mm.data(), h_mm.size(), cudaMemcpyHostToDevice));
                                    inv_lam_arr = d_inv_lam_arr;
                                    mm_active_sp = d_mm_active_sp;
                                }
                            }

                            int * next_ptr = nullptr;
                            if (pass_skip) {
                                V3_CU_CHECK(cudaMemsetAsync(d_next_row, 0, sizeof(int)));
                                next_ptr = d_next_row;
                            }
                            int * seam_out = (opts.mm_reuse_seam && opts.mm_iters > 0 && any_mm_in_batch) ? d_seam_buf : nullptr;

                            tmark_start();
                            const int64_t span_cols_arg = (sp_batch > 1) ? (int64_t) span : 0;
                            if (sp_batch == 1 && !disp_single.use_edges) {
                                k_v3_aif25_encode_chunk128<true, true, false><<<fb_ctas, 256>>>(
                                    d_Y, K, ch * 128, d_drow, d_Gsub_single, d_Ut_single, disp_single.device, d_qbest, d_w10best,
                                    d_arg, nullptr, M_eff, sbw_single, pass_skip, next_ptr, lookahead, nullptr, seam_out);
                            } else if (sp_batch == 1 && disp_single.full_history) {
                                k_v3_aif25_encode_chunk128<true, true, true><<<w_ctas, 256>>>(
                                    d_Y, K, ch * 128, d_drow, d_Gsub_single, d_Ut_single, disp_single.device, d_qbest, d_w10best,
                                    d_arg, d_edges, M_eff, sbw_single, pass_skip, next_ptr, lookahead, nullptr, seam_out);
                            } else if (!aif25_fast_enc) {
                                k_v3_aif25_encode_chunk128<true, true, false><<<fb_ctas, 256>>>(
                                    d_Y, K, 0, d_drow, nullptr, nullptr, nullptr, d_qbest, d_w10best,
                                    d_arg, nullptr, M_eff, 0, pass_skip, next_ptr, lookahead, nullptr, seam_out,
                                    meta_ptr, m_per_sp_arg, sp0, span_cols_arg, c_in);
                            } else {
                                k_v3_aif25_encode_chunk128<true, false, true><<<w_ctas, 256>>>(
                                    d_Y, K, ch * 128, d_drow, d_Gsub_single, d_Ut_single, disp_single.device, d_qbest, d_w10best,
                                    d_arg, d_edges, M_eff, sbw_single, pass_skip, next_ptr, lookahead, nullptr, seam_out,
                                    meta_ptr, m_per_sp_arg, sp0, span_cols_arg, c_in);
                            }
                            V3_CU_CHECK(cudaGetLastError());
                            tmark_stop(pass == 0 ? t_p0_ms : t_p1_ms);

                            if (any_mm_in_batch) {
                                tmark_start();
                                const float * d_Sch = d_S_all + (size_t) ch * 128u * 128u;
                                const float inv_lam = (sp_batch == 1) ? (1.0f / std::max(1e-12f, plan->S_lam_max[(size_t) ch])) : 1.0f;
                                auto apply_s = [&](const float * x, float * y) {
                                    if (sp_batch > 1) {
                                        return cublasSgemmStridedBatched(
                                            cublas, CUBLAS_OP_N, CUBLAS_OP_N, 128, (int) M_cur, 128,
                                            &one, d_Sch, 128, (long long) ((size_t) sc_n * 128u * 128u),
                                            x, 128, (long long) ((size_t) M_cur * 128u),
                                            &zero, y, 128, (long long) ((size_t) M_cur * 128u),
                                            (int) sp_batch);
                                    }
#if defined(AI4_V3_BENCH_BF16) && CUDART_VERSION >= 11000
                                    // Slice benchmark only. Reduced-precision targets can change the winning path.
                                    return cublasGemmEx(cublas, CUBLAS_OP_N, CUBLAS_OP_N, 128, (int) M_cur, 128,
                                                        &one, d_Sch, CUDA_R_32F, 128, x, CUDA_R_32F, 128, &zero, y, CUDA_R_32F, 128,
                                                        CUBLAS_COMPUTE_32F_FAST_16BF, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
#else
                                    return cublasSgemm(cublas, CUBLAS_OP_N, CUBLAS_OP_N, 128, (int) M_cur, 128,
                                                       &one, d_Sch, 128, x, 128, &zero, y, 128);
#endif
                                };
                                for (int it = 0; it < opts.mm_iters && rc == 0; ++it) {
                                    k_v3_compute_chunk_err<<<(unsigned) M_eff, 128>>>(
                                        d_Y, K, ch * 128, d_qbest, d_drow, d_Ebest, M_eff, 1.0f,
                                        pass_skip, m_per_sp_arg, sp0, span_cols_arg, c_in, mm_active_sp);
                                    V3_CUBLAS_CHECK(apply_s(d_Ebest, d_Gbest));
                                    V3_CUBLAS_CHECK(apply_s(d_Gbest, d_SG));
                                    const float cap_mult = (it == 0) ? (1.0f / 0.85f) : 0.0f;
                                    const float cap = (it == 0) ? (inv_lam * cap_mult) : 0.0f;
                                    const bool use_mm_reuse = aif25_fast_enc && (it > 0 || sp_batch > 1);
                                    uint8_t * reuse_arg = use_mm_reuse ? d_reuse : nullptr;
                                    const int reuse_mode = (it == 0) ? 1 : 2;
                                    k_v3_mm_make_target<<<(unsigned) M_eff, 128>>>(
                                        d_qbest, d_drow, d_Gbest, d_SG, d_Z, inv_lam, cap, M_eff, reuse_arg,
                                        pass_skip, inv_lam_arr, mm_active_sp, m_per_sp_arg, cap_mult, reuse_mode);
                                    const uint8_t * vit_reuse = reuse_arg ? reuse_arg : pass_skip;
                                    int * mm_next_ptr = nullptr;
                                    if (vit_reuse) {
                                        V3_CU_CHECK(cudaMemsetAsync(d_next_row, 0, sizeof(int)));
                                        mm_next_ptr = d_next_row;
                                    }
                                    const int * seam_in = opts.mm_reuse_seam ? d_seam_buf : nullptr;
                                    if (aif25_fast_enc) {
                                        k_v3_aif25_encode_chunk128<false, false, true><<<m_ctas, 256>>>(
                                            d_Z, 128, 0, d_drow, nullptr, nullptr, nullptr, d_qcand, d_w10cand,
                                            d_arg, d_edges, M_eff, 0, vit_reuse, mm_next_ptr, lookahead, seam_in, nullptr);
                                    } else {
                                        k_v3_aif25_encode_chunk128<true, true, false><<<fb_ctas, 256>>>(
                                            d_Z, 128, 0, d_drow, nullptr, nullptr, nullptr, d_qcand, d_w10cand,
                                            d_arg, nullptr, M_eff, 0, pass_skip, pass_skip ? mm_next_ptr : nullptr, lookahead, seam_in, nullptr);
                                    }
                                    k_v3_compute_chunk_err<<<(unsigned) M_eff, 128>>>(
                                        d_Y, K, ch * 128, d_qcand, d_drow, d_Ecand, M_eff, 1.0f,
                                        pass_skip, m_per_sp_arg, sp0, span_cols_arg, c_in, mm_active_sp);
                                    V3_CUBLAS_CHECK(apply_s(d_Ecand, d_Gcand));
                                    k_v3_mm_accept_if_better<<<(unsigned) M_eff, 128>>>(
                                        d_Ebest, d_Gbest, d_Ecand, d_Gcand, d_qcand, d_w10cand, d_qbest, d_w10best, M_eff,
                                        pass_skip, mm_active_sp, m_per_sp_arg, d_timers_cnt);
                                    V3_CU_CHECK(cudaGetLastError());
                                }
                                tmark_stop(t_mm_ms);
                            }
                            if (rc != 0) break;

                            k_v3_aif25_store_chunk_w10_q<<<(unsigned) M_eff, 128>>>(
                                d_qbest, d_w10best, d_qf, d_dst, M_eff, K, sp0, c_in, span, pass_skip, m_per_sp_arg);
                            V3_CU_CHECK(cudaGetLastError());

                            if (c_in < sc_n - 1) {
                                // Propagate strictly WITHIN the current span [(ch+1)*128 .. sp_col_end) during passes!
                                k_v3_compute_chunk_err<<<(unsigned) M_eff, 128>>>(
                                    d_W_orig, K, ch * 128, d_qbest, d_drow, d_err, M_eff, -1.0f,
                                    pass_skip, m_per_sp_arg, sp0, span_cols_arg, c_in, nullptr);
                                if (sp_batch == 1) {
                                    rc = run_ldlq_128_range(ch, (ch + 1) * 128, sp_col_end);
                                } else if (plan && plan->is_diag_only && plan->rb == 256 && d_G01) {
                                    V3_CUBLAS_CHECK(cublasSgemmStridedBatched(
                                        cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                                        128, (int) M_cur, 128,
                                        &one,
                                        d_G01 + (size_t) sp0 * 128u * 128u, 128, (long long) (128u * 128u),
                                        d_err, 128, (long long) ((size_t) M_cur * 128u),
                                        &one,
                                        d_Y + (size_t) (sp_col0 + 128), (int) K, (long long) span,
                                        (int) sp_batch));
                                }
                                if (rc != 0) break;
                            }
                        }
                        if (rc != 0) break;

                        tmark_start();
                        if (sp_batch == 1) {
                            rc = run_span_cond_refit(sp0, sc_n, pass == 0);
                        } else {
                            k_v3_pack_spans<<<(unsigned) M_eff, 128>>>(d_qf, d_Qeff_span, M_eff, M_cur, K, sp0, span);
                            V3_CU_CHECK(cudaGetLastError());
                            if (use_ldlq && sc_n > 1 && plan && plan->is_diag_only && plan->rb == 256 && d_G01) {
                                V3_CUBLAS_CHECK(cublasSgemmStridedBatched(
                                    cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                                    128, (int) M_cur, 128,
                                    &one,
                                    d_G01 + (size_t) sp0 * 128u * 128u, 128, (long long) (128u * 128u),
                                    d_qf + (size_t) sp_col0, (int) K, (long long) span,
                                    &one,
                                    d_Qeff_span + 128u, span, (long long) ((size_t) M_cur * (size_t) span),
                                    (int) sp_batch));
                            }
                            const bool use_S = (use_ldlq && plan && d_S_all && opts.hess_scale && d_SQ_span && d_SY_span);
                            if (use_S) {
                                for (int u = 0; u < sc_n; ++u) {
                                    const float * d_Sch_u = d_S_all + (size_t) (sp0 * sc_n + u) * 128u * 128u;
                                    float * sq_u = d_SQ_span + (size_t) u * (size_t) M_eff * 128u;
                                    V3_CUBLAS_CHECK(cublasSgemmStridedBatched(
                                        cublas, CUBLAS_OP_N, CUBLAS_OP_N, 128, (int) M_cur, 128,
                                        &one, d_Sch_u, 128, (long long) ((size_t) sc_n * 128u * 128u),
                                        d_Qeff_span + (size_t) u * 128u, span, (long long) ((size_t) M_cur * (size_t) span),
                                        &zero, sq_u, 128, (long long) ((size_t) M_cur * 128u),
                                        (int) sp_batch));
                                    if (pass == 0) {
                                        float * sy_u = d_SY_span + (size_t) u * (size_t) M_eff * 128u;
                                        V3_CUBLAS_CHECK(cublasSgemmStridedBatched(
                                            cublas, CUBLAS_OP_N, CUBLAS_OP_N, 128, (int) M_cur, 128,
                                            &one, d_Sch_u, 128, (long long) ((size_t) sc_n * 128u * 128u),
                                            d_Yeff_span + (size_t) u * 128u, span, (long long) ((size_t) M_cur * (size_t) span),
                                            &zero, sy_u, 128, (long long) ((size_t) M_cur * 128u),
                                            (int) sp_batch));
                                    }
                                }
                            }
                            k_v3_cond_refit_span_scale<<<(unsigned) M_eff, 128>>>(
                                d_Qeff_span, d_Yeff_span,
                                use_S ? d_SQ_span : nullptr,
                                use_S ? d_SY_span : nullptr,
                                d_drow, d_cur_du, d_cur_j, M_eff, span, sc_n);
                            V3_CU_CHECK(cudaGetLastError());
                        }
                        if (rc != 0) break;
                        const int sel_mode = (n_passes == 1) ? 0 : ((pass == 0) ? 1 : 2);
                        k_v3_aif25_pass_select<<<(unsigned) M_eff, 128>>>(
                            d_dst, d_qf, d_drow, d_cur_du, d_cur_j, d_best_du, d_best_j, d_best_qf, d_best_w10,
                            M_eff, K, sp0, span, sel_mode, pass_skip, m_per_sp_arg);
                        V3_CU_CHECK(cudaGetLastError());
                        tmark_stop(t_refit_ms);
                    }
                    if (rc != 0) break;

                    // Skip dead diagonal post-span error-propagation replay when !d_E_out (saves sc_n * n_sp launches/slice).
                    if ((need_cross_span && sp_col_end < K) || d_E_out != nullptr) {
                        tmark_start();
                        for (int64_t s = 0; s < sp_batch && rc == 0; ++s) {
                            const int64_t sp = sp0 + s;
                            const int64_t se = (sp + 1) * (int64_t) span;
                            for (int u = 0; u < sc_n && rc == 0; ++u) {
                                const int64_t ch_u = sp * sc_n + u;
                                k_v3_compute_chunk_err_strided<<<(unsigned) M_cur, 128>>>(
                                    d_W_orig, K, ch_u * 128, d_qf, K, ch_u * 128, d_drow + s * M_cur, d_err, M_cur);
                                V3_CU_CHECK(cudaGetLastError());
                                if (d_E_out) {
                                    k_v3_scatter_err128<<<(unsigned) M_cur, 128>>>(d_err, d_E_out + (size_t) row0 * (size_t) K, M_cur, K, ch_u * 128);
                                    V3_CU_CHECK(cudaGetLastError());
                                }
                                if (need_cross_span && se < K) {
                                    rc = run_ldlq_128_range(ch_u, se, K);
                                    if (rc != 0) break;
                                }
                            }
                        }
                        tmark_stop(t_replay_ms);
                    }
                    sp0 += sp_batch;
                }
            }
        } else if (ggml_is_aif35_v3(type)) {
            const int span = ggml_aif35_v3_span(type);
            const int sc_n = span / 128;
            const int64_t n_sp = K / span;
            const bool need_span_loop = use_ldlq || (d_E_out != nullptr);
            const int max_ctas = (int) std::min<int64_t>(384, M_cur * (need_span_loop ? 1 : n_sp));

            if (!need_span_loop) {
                tmark_start();
                if (aif35_use_edges) {
                    if (span == 256) k_v3_aif35_encode_span_fast<256, true><<<max_ctas, 256>>>(d_Y, d_dst, d_arg, d_aif35_edges, M_cur, K);
                    else             k_v3_aif35_encode_span_fast<128, true><<<max_ctas, 256>>>(d_Y, d_dst, d_arg, d_aif35_edges, M_cur, K);
                } else {
                    if (span == 256) k_v3_aif35_encode_span_fast<256, false><<<max_ctas, 256>>>(d_Y, d_dst, d_arg, nullptr, M_cur, K);
                    else             k_v3_aif35_encode_span_fast<128, false><<<max_ctas, 256>>>(d_Y, d_dst, d_arg, nullptr, M_cur, K);
                }
                V3_CU_CHECK(cudaGetLastError());
                tmark_stop(t_p0_ms);
            } else {
                const int n_passes = n_passes_span;
                const float one = 1.0f, zero = 0.0f;
                const bool need_cross_span = use_ldlq && !(plan && plan->is_diag_only && (plan->rb == 128 || span == 256));
                const bool allow_aif35_mm =
                    (opts.ldlq_mode == AI4_V3_LDLQ_MM_VITERBI || opts.ldlq_mode == AI4_V3_LDLQ_AUTO ||
                     opts.ldlq_mode == AI4_V3_LDLQ_AUTO_BLK8 || opts.ldlq_mode == AI4_V3_LDLQ_BLK8) ||
                    (opts.mm_on_subblk && (opts.ldlq_mode == AI4_V3_LDLQ_SUBBLK8 ||
                                           opts.ldlq_mode == AI4_V3_LDLQ_SUBBLK16 ||
                                           opts.ldlq_mode == AI4_V3_LDLQ_SUBBLK32));

                for (int64_t sp0 = 0; sp0 < n_sp && rc == 0; ) {
                    int64_t sp_batch = 1;
                    if (sb_eligible && (n_sp - sp0) > 1 && M_buf >= 2 * M_cur) {
                        const int64_t rem = n_sp - sp0;
                        const int64_t max_sp = std::min<int64_t>(rem, M_buf / M_cur);
                        const int64_t n_b = (rem + max_sp - 1) / max_sp;
                        sp_batch = (rem + n_b - 1) / n_b;
                    }
                    max_sp_batch_used = std::max(max_sp_batch_used, sp_batch);
                    const int64_t M_eff = sp_batch * M_cur;
                    const int64_t m_per_sp_arg = (sp_batch > 1) ? M_cur : 0;
                    const int64_t sp_col0 = sp0 * (int64_t) span;
                    const int64_t sp_col_end = sp_col0 + (int64_t) span;
                    const int ctas_eff = (int) std::min<int64_t>(aif35_ctas, M_eff);

                    if (sp_batch == 1) {
                        V3_CU_CHECK(cudaMemcpy2D(
                            d_Yspan_save, (size_t) span * sizeof(float),
                            d_Y + (size_t) sp_col0, (size_t) K * sizeof(float),
                            (size_t) span * sizeof(float), (size_t) M_cur, cudaMemcpyDeviceToDevice));
                        V3_CU_CHECK(cudaMemcpy(d_Yeff_span, d_Yspan_save, (size_t) M_cur * (size_t) span * sizeof(float), cudaMemcpyDeviceToDevice));
                        if (use_ldlq) {
                            rc = run_span_feedback(d_W_orig, sp0, sc_n, d_Yeff_span);
                            if (rc != 0) break;
                        }
                    } else {
                        k_v3_pack_spans<<<(unsigned) M_eff, 128>>>(d_Y, d_Yspan_save, M_eff, M_cur, K, sp0, span);
                        V3_CU_CHECK(cudaGetLastError());
                        V3_CU_CHECK(cudaMemcpy(d_Yeff_span, d_Yspan_save, (size_t) M_eff * (size_t) span * sizeof(float), cudaMemcpyDeviceToDevice));
                        if (use_ldlq && sc_n > 1 && plan && plan->is_diag_only && plan->rb == 256 && d_G01) {
                            V3_CUBLAS_CHECK(cublasSgemmStridedBatched(
                                cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                                128, (int) M_cur, 128,
                                &one,
                                d_G01 + (size_t) sp0 * 128u * 128u, 128, (long long) (128u * 128u),
                                d_W_orig + (size_t) sp_col0, (int) K, (long long) span,
                                &one,
                                d_Yeff_span + 128u, span, (long long) ((size_t) M_cur * (size_t) span),
                                (int) sp_batch));
                        }
                    }

                    k_v3_aif35_init_span_scale<<<(unsigned) M_eff, 128>>>(
                        d_Y, d_drow, d_cur_du, M_eff, K, sp0, span, d_init_du, m_per_sp_arg);
                    V3_CU_CHECK(cudaGetLastError());

                    for (int pass = 0; pass < n_passes && rc == 0; ++pass) {
                        const uint8_t * pass_skip = nullptr;
                        if (pass > 0) {
                            if (sp_batch == 1) {
                                V3_CU_CHECK(cudaMemcpy2D(
                                    d_Y + (size_t) sp_col0, (size_t) K * sizeof(float),
                                    d_Yspan_save, (size_t) span * sizeof(float),
                                    (size_t) span * sizeof(float), (size_t) M_cur, cudaMemcpyDeviceToDevice));
                            } else {
                                k_v3_unpack_spans<<<(unsigned) M_eff, 128>>>(d_Yspan_save, d_Y, M_eff, M_cur, K, sp0, span);
                                V3_CU_CHECK(cudaGetLastError());
                            }
                            const unsigned nb_sk = (unsigned) ((M_eff + 255) / 256);
                            k_v3_build_pass2_skip<<<nb_sk, 256>>>(d_init_du, d_cur_du, d_pass2_skip, M_eff, d_timers_cnt);
                            V3_CU_CHECK(cudaGetLastError());
                            pass_skip = d_pass2_skip;
                        }

                        for (int c_in = 0; c_in < sc_n && rc == 0; ++c_in) {
                            const int64_t ch = sp0 * sc_n + c_in;
                            const V3SpanMeta * meta_ptr = nullptr;
                            const float * inv_lam_arr = nullptr;
                            const uint8_t * mm_active_sp = nullptr;
                            bool any_mm_in_batch = false;
                            int sbw_single = 0;
                            const float * d_Gsub_single = nullptr;

                            if (sp_batch == 1) {
                                sbw_single = use_ldlq ? select_sub_blk(ch) : 0;
                                if (pass == 0) { if (sbw_single > 0) ++h_chunks_sub; else ++h_chunks_ring; }
                                d_Gsub_single = (sbw_single == 8 && d_Gsub8) ? (d_Gsub8 + (size_t) ch * 128u * 128u)
                                              : (sbw_single == 16 && d_Gsub16) ? (d_Gsub16 + (size_t) ch * 128u * 128u)
                                              : (sbw_single == 32 && d_Gsub32) ? (d_Gsub32 + (size_t) ch * 128u * 128u) : nullptr;
                                any_mm_in_batch = use_ldlq && (sbw_single == 0 || opts.mm_on_subblk) && plan && d_S_all && opts.mm_iters > 0 && allow_aif35_mm;
                            } else {
                                std::vector<V3SpanMeta> h_meta((size_t) sp_batch);
                                std::vector<float> h_inv((size_t) sp_batch, 1.0f);
                                std::vector<uint8_t> h_mm((size_t) sp_batch, 0u);
                                for (int64_t s = 0; s < sp_batch; ++s) {
                                    const int64_t ch_s = (sp0 + s) * sc_n + c_in;
                                    const int sbw_s = use_ldlq ? select_sub_blk(ch_s) : 0;
                                    if (pass == 0) { if (sbw_s > 0) ++h_chunks_sub; else ++h_chunks_ring; }
                                    const float * gs = (sbw_s == 8 && d_Gsub8) ? (d_Gsub8 + (size_t) ch_s * 128u * 128u)
                                                     : (sbw_s == 16 && d_Gsub16) ? (d_Gsub16 + (size_t) ch_s * 128u * 128u)
                                                     : (sbw_s == 32 && d_Gsub32) ? (d_Gsub32 + (size_t) ch_s * 128u * 128u) : nullptr;
                                    h_meta[(size_t) s] = { gs, nullptr, nullptr, sbw_s, 0 };
                                    if (use_ldlq && plan && d_S_all && opts.mm_iters > 0 && allow_aif35_mm && (sbw_s == 0 || opts.mm_on_subblk)) {
                                        h_inv[(size_t) s] = 1.0f / std::max(1e-12f, plan->S_lam_max[(size_t) ch_s]);
                                        h_mm[(size_t) s] = 1u;
                                        any_mm_in_batch = true;
                                    }
                                }
                                V3_CU_CHECK(cudaMemcpy(d_sb_meta, h_meta.data(), h_meta.size() * sizeof(V3SpanMeta), cudaMemcpyHostToDevice));
                                meta_ptr = d_sb_meta;
                                if (any_mm_in_batch) {
                                    V3_CU_CHECK(cudaMemcpy(d_inv_lam_arr, h_inv.data(), h_inv.size() * sizeof(float), cudaMemcpyHostToDevice));
                                    V3_CU_CHECK(cudaMemcpy(d_mm_active_sp, h_mm.data(), h_mm.size(), cudaMemcpyHostToDevice));
                                    inv_lam_arr = d_inv_lam_arr;
                                    mm_active_sp = d_mm_active_sp;
                                }
                            }

                            int * next_ptr = nullptr;
                            if (pass_skip) {
                                V3_CU_CHECK(cudaMemsetAsync(d_next_row, 0, sizeof(int)));
                                next_ptr = d_next_row;
                            }
                            int * seam_out = (opts.mm_reuse_seam && opts.mm_iters > 0 && any_mm_in_batch) ? d_seam_buf : nullptr;
                            const int64_t span_cols_arg = (sp_batch > 1) ? (int64_t) span : 0;

                            tmark_start();
                            if (aif35_use_edges) {
                                k_v3_aif35_encode_chunk128<true><<<ctas_eff, 256>>>(
                                    d_Y, K, ch * 128, d_drow, d_Gsub_single, d_qbest, d_wdbest, d_arg, d_aif35_edges,
                                    M_eff, sbw_single, pass_skip, next_ptr, lookahead, nullptr, seam_out,
                                    meta_ptr, m_per_sp_arg, sp0, span_cols_arg, c_in);
                            } else {
                                k_v3_aif35_encode_chunk128<false><<<ctas_eff, 256>>>(
                                    d_Y, K, ch * 128, d_drow, d_Gsub_single, d_qbest, d_wdbest, d_arg, nullptr,
                                    M_eff, sbw_single, pass_skip, next_ptr, lookahead, nullptr, seam_out,
                                    meta_ptr, m_per_sp_arg, sp0, span_cols_arg, c_in);
                            }
                            V3_CU_CHECK(cudaGetLastError());
                            tmark_stop(pass == 0 ? t_p0_ms : t_p1_ms);

                            if (any_mm_in_batch) {
                                tmark_start();
                                const float * d_Sch = d_S_all + (size_t) ch * 128u * 128u;
                                const float inv_lam = (sp_batch == 1) ? (1.0f / std::max(1e-12f, plan->S_lam_max[(size_t) ch])) : 1.0f;
                                auto apply_s = [&](const float * x, float * y) {
                                    if (sp_batch > 1) {
                                        return cublasSgemmStridedBatched(
                                            cublas, CUBLAS_OP_N, CUBLAS_OP_N, 128, (int) M_cur, 128,
                                            &one, d_Sch, 128, (long long) ((size_t) sc_n * 128u * 128u),
                                            x, 128, (long long) ((size_t) M_cur * 128u),
                                            &zero, y, 128, (long long) ((size_t) M_cur * 128u),
                                            (int) sp_batch);
                                    }
                                    return cublasSgemm(cublas, CUBLAS_OP_N, CUBLAS_OP_N, 128, (int) M_cur, 128,
                                                       &one, d_Sch, 128, x, 128, &zero, y, 128);
                                };
                                for (int it = 0; it < opts.mm_iters && rc == 0; ++it) {
                                    k_v3_compute_chunk_err<<<(unsigned) M_eff, 128>>>(
                                        d_Y, K, ch * 128, d_qbest, d_drow, d_Ebest, M_eff, 1.0f,
                                        pass_skip, m_per_sp_arg, sp0, span_cols_arg, c_in, mm_active_sp);
                                    V3_CUBLAS_CHECK(apply_s(d_Ebest, d_Gbest));
                                    V3_CUBLAS_CHECK(apply_s(d_Gbest, d_SG));
                                    const float cap_mult = (it == 0) ? (1.0f / 0.85f) : 0.0f;
                                    const float cap = (it == 0) ? (inv_lam * cap_mult) : 0.0f;
                                    uint8_t * reuse_arg = (it > 0 || sp_batch > 1) ? d_reuse : nullptr;
                                    const int reuse_mode = (it == 0) ? 1 : 2;
                                    k_v3_mm_make_target<<<(unsigned) M_eff, 128>>>(
                                        d_qbest, d_drow, d_Gbest, d_SG, d_Z, inv_lam, cap, M_eff, reuse_arg,
                                        pass_skip, inv_lam_arr, mm_active_sp, m_per_sp_arg, cap_mult, reuse_mode);
                                    const uint8_t * vit_reuse = reuse_arg ? reuse_arg : pass_skip;
                                    int * mm_next_ptr = nullptr;
                                    if (vit_reuse) {
                                        V3_CU_CHECK(cudaMemsetAsync(d_next_row, 0, sizeof(int)));
                                        mm_next_ptr = d_next_row;
                                    }
                                    const int * seam_in = opts.mm_reuse_seam ? d_seam_buf : nullptr;
                                    if (aif35_use_edges) {
                                        k_v3_aif35_encode_chunk128<true><<<ctas_eff, 256>>>(
                                            d_Z, 128, 0, d_drow, nullptr, d_qcand, d_wdcand, d_arg, d_aif35_edges,
                                            M_eff, 0, vit_reuse, mm_next_ptr, lookahead, seam_in, nullptr);
                                    } else {
                                        k_v3_aif35_encode_chunk128<false><<<ctas_eff, 256>>>(
                                            d_Z, 128, 0, d_drow, nullptr, d_qcand, d_wdcand, d_arg, nullptr,
                                            M_eff, 0, vit_reuse, mm_next_ptr, lookahead, seam_in, nullptr);
                                    }
                                    k_v3_compute_chunk_err<<<(unsigned) M_eff, 128>>>(
                                        d_Y, K, ch * 128, d_qcand, d_drow, d_Ecand, M_eff, 1.0f,
                                        pass_skip, m_per_sp_arg, sp0, span_cols_arg, c_in, mm_active_sp);
                                    V3_CUBLAS_CHECK(apply_s(d_Ecand, d_Gcand));
                                    k_v3_aif35_mm_accept_if_better<<<(unsigned) M_eff, 128>>>(
                                        d_Ebest, d_Gbest, d_Ecand, d_Gcand, d_qcand, d_wdcand, d_qbest, d_wdbest, M_eff,
                                        pass_skip, mm_active_sp, m_per_sp_arg, d_timers_cnt);
                                    V3_CU_CHECK(cudaGetLastError());
                                }
                                tmark_stop(t_mm_ms);
                            }
                            if (rc != 0) break;

                            k_v3_aif35_store_chunk_w14_q<<<(unsigned) M_eff, 128>>>(
                                d_qbest, d_wdbest, d_qf, d_dst, M_eff, K, sp0, c_in, span, pass_skip, m_per_sp_arg);
                            V3_CU_CHECK(cudaGetLastError());

                            if (use_ldlq && c_in < sc_n - 1) {
                                k_v3_compute_chunk_err<<<(unsigned) M_eff, 128>>>(
                                    d_W_orig, K, ch * 128, d_qbest, d_drow, d_err, M_eff, -1.0f,
                                    pass_skip, m_per_sp_arg, sp0, span_cols_arg, c_in, nullptr);
                                if (sp_batch == 1) {
                                    rc = run_ldlq_128_range(ch, (ch + 1) * 128, sp_col_end);
                                } else if (plan && plan->is_diag_only && plan->rb == 256 && d_G01) {
                                    V3_CUBLAS_CHECK(cublasSgemmStridedBatched(
                                        cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                                        128, (int) M_cur, 128,
                                        &one,
                                        d_G01 + (size_t) sp0 * 128u * 128u, 128, (long long) (128u * 128u),
                                        d_err, 128, (long long) ((size_t) M_cur * 128u),
                                        &one,
                                        d_Y + (size_t) (sp_col0 + 128), (int) K, (long long) span,
                                        (int) sp_batch));
                                }
                                if (rc != 0) break;
                            }
                        }
                        if (rc != 0) break;

                        tmark_start();
                        if (sp_batch == 1) {
                            rc = run_span_cond_refit(sp0, sc_n, pass == 0);
                        } else {
                            k_v3_pack_spans<<<(unsigned) M_eff, 128>>>(d_qf, d_Qeff_span, M_eff, M_cur, K, sp0, span);
                            V3_CU_CHECK(cudaGetLastError());
                            if (use_ldlq && sc_n > 1 && plan && plan->is_diag_only && plan->rb == 256 && d_G01) {
                                V3_CUBLAS_CHECK(cublasSgemmStridedBatched(
                                    cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                                    128, (int) M_cur, 128,
                                    &one,
                                    d_G01 + (size_t) sp0 * 128u * 128u, 128, (long long) (128u * 128u),
                                    d_qf + (size_t) sp_col0, (int) K, (long long) span,
                                    &one,
                                    d_Qeff_span + 128u, span, (long long) ((size_t) M_cur * (size_t) span),
                                    (int) sp_batch));
                            }
                            const bool use_S = (use_ldlq && plan && d_S_all && opts.hess_scale && d_SQ_span && d_SY_span);
                            if (use_S) {
                                for (int u = 0; u < sc_n; ++u) {
                                    const float * d_Sch_u = d_S_all + (size_t) (sp0 * sc_n + u) * 128u * 128u;
                                    float * sq_u = d_SQ_span + (size_t) u * (size_t) M_eff * 128u;
                                    V3_CUBLAS_CHECK(cublasSgemmStridedBatched(
                                        cublas, CUBLAS_OP_N, CUBLAS_OP_N, 128, (int) M_cur, 128,
                                        &one, d_Sch_u, 128, (long long) ((size_t) sc_n * 128u * 128u),
                                        d_Qeff_span + (size_t) u * 128u, span, (long long) ((size_t) M_cur * (size_t) span),
                                        &zero, sq_u, 128, (long long) ((size_t) M_cur * 128u),
                                        (int) sp_batch));
                                    if (pass == 0) {
                                        float * sy_u = d_SY_span + (size_t) u * (size_t) M_eff * 128u;
                                        V3_CUBLAS_CHECK(cublasSgemmStridedBatched(
                                            cublas, CUBLAS_OP_N, CUBLAS_OP_N, 128, (int) M_cur, 128,
                                            &one, d_Sch_u, 128, (long long) ((size_t) sc_n * 128u * 128u),
                                            d_Yeff_span + (size_t) u * 128u, span, (long long) ((size_t) M_cur * (size_t) span),
                                            &zero, sy_u, 128, (long long) ((size_t) M_cur * 128u),
                                            (int) sp_batch));
                                    }
                                }
                            }
                            k_v3_cond_refit_span_scale<<<(unsigned) M_eff, 128>>>(
                                d_Qeff_span, d_Yeff_span,
                                use_S ? d_SQ_span : nullptr,
                                use_S ? d_SY_span : nullptr,
                                d_drow, d_cur_du, d_cur_j, M_eff, span, sc_n);
                            V3_CU_CHECK(cudaGetLastError());
                        }
                        if (rc != 0) break;
                        const int sel_mode = (n_passes == 1) ? 0 : ((pass == 0) ? 1 : 2);
                        k_v3_aif35_pass_select<<<(unsigned) M_eff, 128>>>(
                            d_dst, d_qf, d_drow, d_cur_du, d_cur_j, d_best_du, d_best_j, d_best_qf, d_best_w10,
                            M_eff, K, sp0, span, sel_mode, pass_skip, m_per_sp_arg);
                        V3_CU_CHECK(cudaGetLastError());
                        tmark_stop(t_refit_ms);
                    }
                    if (rc != 0) break;

                    if ((need_cross_span && sp_col_end < K) || d_E_out != nullptr) {
                        tmark_start();
                        for (int64_t s = 0; s < sp_batch && rc == 0; ++s) {
                            const int64_t sp = sp0 + s;
                            const int64_t se = (sp + 1) * (int64_t) span;
                            for (int u = 0; u < sc_n && rc == 0; ++u) {
                                const int64_t ch_u = sp * sc_n + u;
                                k_v3_compute_chunk_err_strided<<<(unsigned) M_cur, 128>>>(
                                    d_W_orig, K, ch_u * 128, d_qf, K, ch_u * 128, d_drow + s * M_cur, d_err, M_cur);
                                V3_CU_CHECK(cudaGetLastError());
                                if (d_E_out) {
                                    k_v3_scatter_err128<<<(unsigned) M_cur, 128>>>(d_err, d_E_out + (size_t) row0 * (size_t) K, M_cur, K, ch_u * 128);
                                    V3_CU_CHECK(cudaGetLastError());
                                }
                                if (need_cross_span && se < K) {
                                    rc = run_ldlq_128_range(ch_u, se, K);
                                    if (rc != 0) break;
                                }
                            }
                        }
                        tmark_stop(t_replay_ms);
                    }
                    sp0 += sp_batch;
                }
            }
        } else if (ai4_v3_is_aitk_type(type)) {
            const int kbits = ai4_v3_aitk_k(type);
            const int units = ai4_v3_aitk_units(type);
            const int span  = units * 128;
            const int tw    = 4 * kbits;
            const int64_t n_sp = K / span;
            const int64_t n_slabs_cur = M_cur / 16;
            const int n_passes = n_passes_span;
            const int grid_tiles = (int) std::min<int64_t>(aitk_max_ctas, M_cur);
            const int grid_slabs = (int) std::min<int64_t>(aitk_max_ctas, n_slabs_cur);
            const bool use_blk8 = use_ldlq && (d_Gsub8 != nullptr) && ai4_v3_plan_prefers_aitk_blk8(plan, opts);
            const float one = 1.0f, zero = 0.0f;

            // Opt into 64 KB dynamic SMEM per device for k=3 (sm_80/sm_86 supports up to 100 KB; blk8 uses 64 KB + 10.5 KB static = 74.5 KB!)
            if (kbits == 3) {
                static std::atomic<uint64_t> k3_attr_dev_mask{0};
                int cur_dev = 0;
                V3_CU_CHECK(cudaGetDevice(&cur_dev));
                const uint64_t dev_bit = (cur_dev >= 0 && cur_dev < 64) ? (uint64_t(1) << cur_dev) : 0ULL;
                if (dev_bit == 0ULL || (k3_attr_dev_mask.load(std::memory_order_acquire) & dev_bit) == 0ULL) {
                    V3_CU_CHECK(cudaFuncSetAttribute(
                        k_v3_aitk_encode_chunk128<3, 0x87D8D12Du>,
                        cudaFuncAttributeMaxDynamicSharedMemorySize, 65536));
                    V3_CU_CHECK(cudaFuncSetAttribute(
                        k_v3_aitk_encode_chunk128<3, 0x87D8D12Du>,
                        cudaFuncAttributePreferredSharedMemoryCarveout, 100));
                    V3_CU_CHECK(cudaFuncSetAttribute(
                        k_v3_aitk_encode_chunk128_blk8<3, 0x87D8D12Du>,
                        cudaFuncAttributeMaxDynamicSharedMemorySize, 65536));
                    V3_CU_CHECK(cudaFuncSetAttribute(
                        k_v3_aitk_encode_chunk128_blk8<3, 0x87D8D12Du>,
                        cudaFuncAttributePreferredSharedMemoryCarveout, 100));
                    if (dev_bit != 0ULL) {
                        k3_attr_dev_mask.fetch_or(dev_bit, std::memory_order_release);
                    }
                }
            }

            auto launch_aitk_viterbi = [&](const float * src_m, int64_t src_ld, int64_t src_c0,
                                           const float * d_Gsub8_ch,
                                           const float * d_Utile8_ch,
                                           const float * d_Dtile8_ch,
                                           float * q_dst, uint32_t * wd_dst) -> int {
                uint64_t * qp_ptr = (d_Utile8_ch && d_aitk_qpack) ? d_aitk_qpack : nullptr;
                float * adj_ptr   = (d_Utile8_ch && d_aitk_adj)   ? d_aitk_adj   : nullptr;
                if (d_Gsub8_ch) {
                    if (kbits == 5) {
                        k_v3_aitk_encode_chunk128_blk8<5, 0xAA73876Bu><<<grid_slabs, 256, 16384>>>(
                            src_m, src_ld, src_c0, d_drow, d_row_w, d_Gsub8_ch, d_Utile8_ch, d_Dtile8_ch, q_dst, wd_dst, d_arg, nullptr, qp_ptr, adj_ptr, n_slabs_cur);
                    } else if (kbits == 4) {
                        k_v3_aitk_encode_chunk128_blk8<4, 0xAA73876Bu><<<grid_slabs, 256, 32768>>>(
                            src_m, src_ld, src_c0, d_drow, d_row_w, d_Gsub8_ch, d_Utile8_ch, d_Dtile8_ch, q_dst, wd_dst, d_arg, nullptr, qp_ptr, adj_ptr, n_slabs_cur);
                    } else if (kbits == 3) {
                        k_v3_aitk_encode_chunk128_blk8<3, 0x87D8D12Du><<<grid_slabs, 256, 65536>>>(
                            src_m, src_ld, src_c0, d_drow, d_row_w, d_Gsub8_ch, d_Utile8_ch, d_Dtile8_ch, q_dst, wd_dst, d_arg, nullptr, qp_ptr, adj_ptr, n_slabs_cur);
                    } else {
                        k_v3_aitk_encode_chunk128_blk8<2, 0xC3CCD12Du><<<grid_slabs, 256, 0>>>(
                            src_m, src_ld, src_c0, d_drow, d_row_w, d_Gsub8_ch, d_Utile8_ch, d_Dtile8_ch, q_dst, wd_dst, d_arg, d_aitk_mscr, qp_ptr, adj_ptr, n_slabs_cur);
                    }
                } else {
                    if (kbits == 5) {
                        k_v3_aitk_encode_chunk128<5, 0xAA73876Bu><<<grid_tiles, 256, 16384>>>(
                            src_m, src_ld, src_c0, d_drow, d_row_w, d_Utile8_ch, d_Dtile8_ch, q_dst, wd_dst, d_arg, nullptr, qp_ptr, adj_ptr, M_cur);
                    } else if (kbits == 4) {
                        k_v3_aitk_encode_chunk128<4, 0xAA73876Bu><<<grid_tiles, 256, 32768>>>(
                            src_m, src_ld, src_c0, d_drow, d_row_w, d_Utile8_ch, d_Dtile8_ch, q_dst, wd_dst, d_arg, nullptr, qp_ptr, adj_ptr, M_cur);
                    } else if (kbits == 3) {
                        k_v3_aitk_encode_chunk128<3, 0x87D8D12Du><<<grid_tiles, 256, 65536>>>(
                            src_m, src_ld, src_c0, d_drow, d_row_w, d_Utile8_ch, d_Dtile8_ch, q_dst, wd_dst, d_arg, nullptr, qp_ptr, adj_ptr, M_cur);
                    } else {
                        k_v3_aitk_encode_chunk128<2, 0xC3CCD12Du><<<grid_tiles, 256, 0>>>(
                            src_m, src_ld, src_c0, d_drow, d_row_w, d_Utile8_ch, d_Dtile8_ch, q_dst, wd_dst, d_arg, d_aitk_mscr, qp_ptr, adj_ptr, M_cur);
                    }
                }
                V3_CU_CHECK(cudaGetLastError());
                return 0;
            };

            for (int64_t sp = 0; sp < n_sp && rc == 0; ++sp) {
                const int64_t sp_col0 = sp * span;
                const int64_t sp_col_end = sp_col0 + span;
                V3_CU_CHECK(cudaMemcpy2D(
                    d_Yspan_save, (size_t) span * sizeof(float),
                    d_Y + (size_t) sp_col0, (size_t) K * sizeof(float),
                    (size_t) span * sizeof(float), (size_t) M_cur, cudaMemcpyDeviceToDevice));
                V3_CU_CHECK(cudaMemcpy(d_Yeff_span, d_Yspan_save, (size_t) M_cur * (size_t) span * sizeof(float), cudaMemcpyDeviceToDevice));
                if (use_ldlq) {
                    rc = run_span_feedback(d_W_orig, sp, units, d_Yeff_span);
                    if (rc != 0) break;
                }
                const float smul_init = (kbits == 5) ? 1.12f : 1.0f;
                k_v3_aitk_init_span_scale<<<(unsigned) M_cur, 128>>>(d_Y, d_drow, d_cur_du, M_cur, K, sp, span, smul_init);
                V3_CU_CHECK(cudaGetLastError());

                for (int pass = 0; pass < n_passes && rc == 0; ++pass) {
                    if (pass > 0) {
                        V3_CU_CHECK(cudaMemcpy2D(
                            d_Y + (size_t) sp_col0, (size_t) K * sizeof(float),
                            d_Yspan_save, (size_t) span * sizeof(float),
                            (size_t) span * sizeof(float), (size_t) M_cur, cudaMemcpyDeviceToDevice));
                    }

                    for (int c_in = 0; c_in < units && rc == 0; ++c_in) {
                        const int64_t ch = sp * units + c_in;
                        const float * d_Gsub8_ch = use_blk8 ? (d_Gsub8 + (size_t) ch * 128u * 128u) : nullptr;
                        const bool use_dw_ch  = opts.use_ldlq && use_ldlq && diag8.device;
                        const bool use_psp_ch = opts.use_psp && opts.use_ldlq && use_ldlq && d_Utile8 && diag8.device;
                        const float * d_Ut8_ch = use_psp_ch ? (d_Utile8 + (size_t) ch * 16u * 64u) : nullptr;
                        const float * d_Dt8_ch = use_dw_ch  ? (diag8.device + (size_t) ch * 16u * 8u) : nullptr;
                        rc = launch_aitk_viterbi(d_Y, K, ch * 128, d_Gsub8_ch, d_Ut8_ch, d_Dt8_ch, d_qbest, d_wdbest);
                        if (rc != 0) break;

                        if ((!use_blk8 || opts.mm_on_subblk) && use_ldlq && plan && d_S_all && opts.mm_iters > 0 &&
                            (opts.ldlq_mode == AI4_V3_LDLQ_MM_VITERBI || opts.ldlq_mode == AI4_V3_LDLQ_AUTO || opts.ldlq_mode == AI4_V3_LDLQ_AUTO_BLK8 || (opts.mm_on_subblk && opts.ldlq_mode == AI4_V3_LDLQ_BLK8))) {
                            const float * d_Sch = d_S_all + (size_t) ch * 128u * 128u;
                            const float inv_lam = 1.0f / std::max(1e-12f, plan->S_lam_max[(size_t) ch]);
                            for (int it = 0; it < opts.mm_iters && rc == 0; ++it) {
                                k_v3_compute_chunk_err<<<(unsigned) M_cur, 128>>>(d_Y, K, ch * 128, d_qbest, d_drow, d_Ebest, M_cur, 1.0f);
                                V3_CUBLAS_CHECK(cublasSgemm(cublas, CUBLAS_OP_N, CUBLAS_OP_N, 128, (int) M_cur, 128,
                                                            &one, d_Sch, 128, d_Ebest, 128, &zero, d_Gbest, 128));
                                V3_CUBLAS_CHECK(cublasSgemm(cublas, CUBLAS_OP_N, CUBLAS_OP_N, 128, (int) M_cur, 128,
                                                            &one, d_Sch, 128, d_Gbest, 128, &zero, d_SG, 128));
                                const float cap = (it == 0) ? (inv_lam / 0.85f) : (inv_lam * 4.0f);
                                k_v3_mm_make_target<<<(unsigned) M_cur, 128>>>(d_qbest, d_drow, d_Gbest, d_SG, d_Z, inv_lam, cap, M_cur);
                                rc = launch_aitk_viterbi(d_Z, 128, 0, nullptr, nullptr, nullptr, d_qcand, d_wdcand);
                                if (rc != 0) break;
                                k_v3_compute_chunk_err<<<(unsigned) M_cur, 128>>>(d_Y, K, ch * 128, d_qcand, d_drow, d_Ecand, M_cur, 1.0f);
                                V3_CUBLAS_CHECK(cublasSgemm(cublas, CUBLAS_OP_N, CUBLAS_OP_N, 128, (int) M_cur, 128,
                                                            &one, d_Sch, 128, d_Ecand, 128, &zero, d_Gcand, 128));
                                k_v3_aitk_mm_accept_slab<<<(unsigned) n_slabs_cur, 256>>>(
                                    d_Ebest, d_Gbest, d_Ecand, d_Gcand, d_qcand, d_wdcand, d_row_w, d_qbest, d_wdbest, n_slabs_cur, tw);
                                V3_CU_CHECK(cudaGetLastError());
                            }
                            if (rc != 0) break;
                        }

                        k_v3_aitk_store_chunk<<<(unsigned) n_slabs_cur, 256>>>(
                            d_qbest, d_wdbest, d_qf, d_dst, n_slabs_cur, K, sp, c_in, kbits, units);
                        V3_CU_CHECK(cudaGetLastError());

                        if (use_ldlq && c_in < units - 1) {
                            k_v3_compute_chunk_err<<<(unsigned) M_cur, 128>>>(d_W_orig, K, ch * 128, d_qbest, d_drow, d_err, M_cur, -1.0f);
                            rc = run_ldlq_128_range(ch, (ch + 1) * 128, sp_col_end);
                            if (rc != 0) break;
                        }
                    }
                    if (rc != 0) break;

                    rc = run_span_cond_refit(sp, units, pass == 0);
                    if (rc != 0) break;
                    const int sel_mode = (n_passes == 1) ? 0 : ((pass == 0) ? 1 : 2);
                    k_v3_aitk_pass_select<<<(unsigned) n_slabs_cur, 256>>>(
                        d_dst, d_qf, d_drow, d_cur_du, d_cur_j, d_best_du, d_best_j, d_best_qf, d_best_wd, d_row_w,
                        n_slabs_cur, K, sp, kbits, units, sel_mode);
                    V3_CU_CHECK(cudaGetLastError());
                }
                if (rc != 0) break;

                // Propagate ALL `units` chunks of this span using the FINAL refitted scale d_row to [sp_col_end .. K)!
                if ((use_ldlq && sp_col_end < K) || d_E_out != nullptr) {
                    for (int u = 0; u < units && rc == 0; ++u) {
                        const int64_t ch_u = sp * units + u;
                        k_v3_compute_chunk_err_strided<<<(unsigned) M_cur, 128>>>(
                            d_W_orig, K, ch_u * 128, d_qf, K, ch_u * 128, d_drow, d_err, M_cur);
                        V3_CU_CHECK(cudaGetLastError());
                        if (d_E_out) {
                            k_v3_scatter_err128<<<(unsigned) M_cur, 128>>>(d_err, d_E_out + (size_t) row0 * (size_t) K, M_cur, K, ch_u * 128);
                            V3_CU_CHECK(cudaGetLastError());
                        }
                        if (use_ldlq && sp_col_end < K) {
                            rc = run_ldlq_128_range(ch_u, sp_col_end, K);
                            if (rc != 0) break;
                        }
                    }
                    if (rc != 0) break;
                }
            }
        } else if (type == GGML_TYPE_AI65NL) {
            if (!use_ldlq) {
                dim3 grid((unsigned) M_cur, (unsigned) nch);
                k_v3_ai65nl_encode_chunk<<<grid, 64>>>(d_Y, nullptr, d_dst, nullptr, M_cur, K, 0, nch);
                V3_CU_CHECK(cudaGetLastError());
            } else {
                const bool use_intra_pair = (d_Gpair2 != nullptr && d_Dpair2 != nullptr);
                for (int64_t ch = 0; ch < nch && rc == 0; ++ch) {
                    if (use_intra_pair) {
                        k_v3_ai65nl_encode_chunk_ldlq<<<(unsigned) M_cur, 128>>>(
                            d_Y, d_W_orig,
                            d_Gpair2 + (size_t) ch * 128u * 128u,
                            d_Dpair2 + (size_t) ch * 128u,
                            d_dst, d_err, M_cur, K, ch);
                    } else {
                        dim3 grid((unsigned) M_cur, 1u);
                        k_v3_ai65nl_encode_chunk<<<grid, 64>>>(d_Y, d_W_orig, d_dst, d_err, M_cur, K, ch, 1);
                    }
                    V3_CU_CHECK(cudaGetLastError());
                    if (d_E_out) {
                        k_v3_scatter_err128<<<(unsigned) M_cur, 128>>>(d_err, d_E_out + (size_t) row0 * (size_t) K, M_cur, K, ch * 128);
                        V3_CU_CHECK(cudaGetLastError());
                    }
                    rc = run_ldlq_128(ch, false);
                    if (rc != 0) break;
                }
            }
        } else if (type == GGML_TYPE_AI8H) {
            if (!use_ldlq) {
                dim3 grid((unsigned) M_cur, (unsigned) nch);
                k_v3_ai8h_encode_chunk<<<grid, 128>>>(d_Y, nullptr, nullptr, nullptr, d_dst, nullptr, M_cur, K, 0);
                V3_CU_CHECK(cudaGetLastError());
            } else {
                const bool use_intra_s1 = (d_Gscalar1 != nullptr && d_Dscalar1 != nullptr) && opts.use_ldlq;
                for (int64_t ch = 0; ch < nch && rc == 0; ++ch) {
                    dim3 grid((unsigned) M_cur, 1u);
                    k_v3_ai8h_encode_chunk<<<grid, 128>>>(
                        d_Y, d_W_orig,
                        use_intra_s1 ? (d_Gscalar1 + (size_t) ch * 128u * 128u) : nullptr,
                        use_intra_s1 ? (d_Dscalar1 + (size_t) ch * 128u) : nullptr,
                        d_dst, d_err, M_cur, K, ch);
                    V3_CU_CHECK(cudaGetLastError());
                    if (d_E_out) {
                        k_v3_scatter_err128<<<(unsigned) M_cur, 128>>>(d_err, d_E_out + (size_t) row0 * (size_t) K, M_cur, K, ch * 128);
                        V3_CU_CHECK(cudaGetLastError());
                    }
                    rc = run_ldlq_128(ch, false);
                    if (rc != 0) break;
                }
            }
        }

        if (rc != 0) break;
        V3_CU_CHECK(cudaEventRecord(ev1));
        V3_CU_CHECK(cudaEventSynchronize(ev1));
        gpu_scope.need_sync_on_exit = false;
        float chunk_ms = 0.0f;
        V3_CU_CHECK(cudaEventElapsedTime(&chunk_ms, ev0, ev1));
        total_ms += chunk_ms;

        V3_CU_CHECK(cudaMemcpy(dst_host + (size_t) (row0 / 16) * slab_b, d_dst, cur_nbytes, cudaMemcpyDeviceToHost));
    }

    if (rc == 0 && timers_on && d_timers_cnt) {
        unsigned long long h_cnt[8] = {};
        if (cudaMemcpy(h_cnt, d_timers_cnt, sizeof(h_cnt), cudaMemcpyDeviceToHost) == cudaSuccess) {
            const double p2_tot = (double) h_cnt[0];
            const double p2_chg = (p2_tot > 0.0) ? (100.0 * (p2_tot - (double) h_cnt[1]) / p2_tot) : 0.0;
            const double mm_tot = (double) h_cnt[2];
            const double mm_acc = (mm_tot > 0.0) ? (100.0 * (double) h_cnt[3] / mm_tot) : 0.0;
            fprintf(stderr,
                    "[ai4-v3-timers] fmt=%s M=%lld K=%lld sp_batch=%lld aif35_edges=%d | rot=%.2f p0=%.2f p1=%.2f mm=%.2f refit=%.2f replay=%.2f ms | "
                    "pass2_chg=%.1f%% (%llu/%llu) | mm_acc=%.1f%% (%llu/%llu) | sub=%u ring=%u\n",
                    ggml_type_name(type), (long long) M, (long long) K, (long long) max_sp_batch_used, aif35_use_edges ? 1 : 0,
                    t_rot_ms, t_p0_ms, t_p1_ms, t_mm_ms, t_refit_ms, t_replay_ms,
                    p2_chg, (unsigned long long) (h_cnt[0] - h_cnt[1]), h_cnt[0],
                    mm_acc, h_cnt[3], h_cnt[2],
                    h_chunks_sub, h_chunks_ring);
        }
    }

    if (rc == 0 && elapsed_ms) *elapsed_ms = total_ms;

    return rc;
}

int ai4_v3_cuda_encode_tensor_ex(
        ggml_type type,
        const float * W_host, int64_t M, int64_t K,
        const ai4_v3_hess_plan * plan,
        const float * pis_host,
        const ai4_v3_encode_opts & opts,
        uint8_t * dst_host, size_t dst_nbytes,
        float * elapsed_ms) {
    if (type == GGML_TYPE_AIT5V_U2_512) {
        const bool is_ultra = (opts.ldlq_mode == AI4_V3_LDLQ_BLK8);
        const bool is_fast  = (opts.mm_iters == 0 && opts.refine_passes <= 1);
        int keep   = is_ultra ? 1024 : (is_fast ? 256 : 384);
        int starts = is_ultra ? 2 : 1;
        if (const char * ek = std::getenv("AMP_AIT5V_KEEP"))   { const int v = std::atoi(ek); if (v > 0) keep   = v; }
        if (const char * es = std::getenv("AMP_AIT5V_STARTS")) { const int v = std::atoi(es); if (v > 0) starts = v; }
        return ait5v_cuda_encode_tensor_ex(W_host, M, K, plan, pis_host, opts, dst_host, dst_nbytes, elapsed_ms, keep, starts);
    }
    if (type == GGML_TYPE_AIT4V_U2_512) {
        const bool is_ultra = (opts.ldlq_mode == AI4_V3_LDLQ_BLK8);
        const bool is_fast  = (opts.mm_iters == 0 && opts.refine_passes <= 1);
        int keep   = is_ultra ? 1024 : (is_fast ? 256 : 384);
        int starts = is_ultra ? 2 : 1;
        if (const char * ek = std::getenv("AMP_AIT4V_KEEP"))   { const int v = std::atoi(ek); if (v > 0) keep   = v; }
        if (const char * es = std::getenv("AMP_AIT4V_STARTS")) { const int v = std::atoi(es); if (v > 0) starts = v; }
        return ait4v_cuda_encode_tensor_ex(W_host, M, K, plan, pis_host, opts, dst_host, dst_nbytes, elapsed_ms, keep, starts);
    }
    if (ggml_is_aitvl(type)) {
        return aitvl_cuda_encode_tensor_ex(type, W_host, M, K, plan, pis_host, opts, dst_host, dst_nbytes, elapsed_ms);
    }
    return gpu_encode_impl(type, W_host, M, K, plan, nullptr, pis_host, opts, dst_host, dst_nbytes, elapsed_ms);
}

// A different summation order can change the next row block's entire beam. Match the CPU recurrence, including the initial X.
static __global__ void k_ait5v_row_feedback(float * X, const float * U, const float * E, int64_t M, int64_t K, int64_t nr, int64_t remaining) {
    const int64_t c = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= K) return;
    for (int64_t r = blockIdx.y; r < remaining; r += gridDim.y) {
        float x = X[r * K + c];
        for (int64_t i = 0; i < nr; ++i) x = fmaf(U[i * M + r], E[i * K + c], x);
        X[r * K + c] = x;
    }
}

static int aitv_cuda_encode_twosided(
        ggml_type type,
        const float * W_host, int64_t M, int64_t K,
        const ai4_v3_hess_plan * col_plan,
        const ai4_v3_row_hess_plan * row_plan,
        const float * pis_host,
        const ai4_v3_encode_opts & opts,
        uint8_t * dst_host, size_t dst_nbytes,
        float * elapsed_ms) {
    if (!W_host || !dst_host || M <= 0 || K <= 0 || (M % AIT5V_SLAB_ROWS) != 0 || (K % AIT5V_BLOCK_K) != 0) return 1;
    const bool is_4v    = (type == GGML_TYPE_AIT4V_U2_512);
    const size_t slab_b = is_4v ? ggml_ait4v_slab_nbytes(K) : ggml_ait5v_slab_nbytes(K);
    if (slab_b == 0 || dst_nbytes != (size_t) (M / AIT5V_SLAB_ROWS) * slab_b) return 2;
    const bool is_ultra = (opts.ldlq_mode == AI4_V3_LDLQ_BLK8);
    const bool is_fast  = (opts.mm_iters == 0 && opts.refine_passes <= 1);
    int keep   = is_ultra ? 1024 : (is_fast ? 256 : 384);
    int starts = is_ultra ? 2 : 1;
    const char * ek = std::getenv(is_4v ? "AMP_AIT4V_KEEP" : "AMP_AIT5V_KEEP");
    const char * es = std::getenv(is_4v ? "AMP_AIT4V_STARTS" : "AMP_AIT5V_STARTS");
    if (ek) { const int v = std::atoi(ek); if (v > 0) keep   = v; }
    if (es) { const int v = std::atoi(es); if (v > 0) starts = v; }

    std::vector<float> W_s((size_t) M * (size_t) K);
    for (int64_t r = 0; r < M; ++r) {
        const float * wr = W_host + (size_t) r * (size_t) K;
        float *       xr = W_s.data() + (size_t) r * (size_t) K;
        for (int64_t c = 0; c < K; ++c) {
            xr[c] = pis_host ? wr[c] * ((pis_host[c] != 0.0f) ? (1.0f / pis_host[c]) : 1.0f) : wr[c];
        }
    }
    std::vector<std::vector<float>> panels;
    if (opts.use_ldlq) (void) ait5v_build_all_u512_panels(col_plan, K, panels);
    const std::vector<std::vector<float>> * pp = panels.empty() ? nullptr : &panels;

    const int64_t br = std::max<int64_t>(AIT5V_SLAB_ROWS, (row_plan->br / AIT5V_SLAB_ROWS) * AIT5V_SLAB_ROWS);
    float * d_X = nullptr, * d_Uo = nullptr, * d_E = nullptr;
    int rc = 0;
    float total_ms = 0.0f;
    std::vector<float> X_blk, Q;
    if (cudaMalloc(&d_X, (size_t) M * (size_t) K * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_Uo, (size_t) M * (size_t) M * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_E, (size_t) br * (size_t) K * sizeof(float)) != cudaSuccess) {
        rc = 10;
    } else if (cudaMemcpy(d_X, W_s.data(), (size_t) M * (size_t) K * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess ||
               cudaMemcpy(d_Uo, row_plan->U_O.data(), (size_t) M * (size_t) M * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) {
        rc = 13;
    }
    for (int64_t r0 = 0; r0 < M && rc == 0; r0 += br) {
        const int64_t nr = std::min<int64_t>(br, M - r0);
        const int64_t r_next = r0 + nr;
        uint8_t * dst_blk = dst_host + (size_t) (r0 / AIT5V_SLAB_ROWS) * slab_b;
        X_blk.resize((size_t) nr * (size_t) K);
        if (cudaMemcpy(X_blk.data(), d_X + (size_t) r0 * (size_t) K, X_blk.size() * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
            rc = 13;
            break;
        }
        ai4_v3_encode_opts sub_opts = opts;
        if (opts.row_w && opts.row_w_len >= r0 + nr) {
            sub_opts.row_w     = opts.row_w + r0;
            sub_opts.row_w_len = nr;
        } else {
            sub_opts.row_w     = nullptr;
            sub_opts.row_w_len = 0;
        }
        float blk_ms = 0.0f;
        rc = is_4v
            ? ait4v_cuda_encode_tensor_ex(X_blk.data(), nr, K, col_plan, nullptr, sub_opts,
                                          dst_blk, (size_t) (nr / AIT5V_SLAB_ROWS) * slab_b, &blk_ms, keep, starts, pp)
            : ait5v_cuda_encode_tensor_ex(X_blk.data(), nr, K, col_plan, nullptr, sub_opts,
                                          dst_blk, (size_t) (nr / AIT5V_SLAB_ROWS) * slab_b, &blk_ms, keep, starts, pp);
        total_ms += blk_ms;
        if (rc != 0 || r_next >= M) break;
        Q.resize((size_t) nr * (size_t) K);
        for (int64_t g = 0; g < nr / AIT5V_SLAB_ROWS; ++g) {
            const bool dq = is_4v
                ? ggml_ait4v_dequantize_slab(dst_blk, K, g, Q.data() + (size_t) g * AIT5V_SLAB_ROWS * (size_t) K)
                : ggml_ait5v_dequantize_slab(dst_blk, K, g, Q.data() + (size_t) g * AIT5V_SLAB_ROWS * (size_t) K);
            if (!dq) { rc = 12; break; }
        }
        if (rc != 0) break;
        const float * ws_blk = W_s.data() + (size_t) r0 * (size_t) K;
        for (size_t i = 0; i < Q.size(); ++i) Q[i] = ws_blk[i] - Q[i];
        if (cudaMemcpy(d_E, Q.data(), Q.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) {
            rc = 13;
            break;
        }
        const dim3 grid((K + 255) / 256, std::min<int64_t>(M - r_next, 65535));
        k_ait5v_row_feedback<<<grid, 256>>>(d_X + r_next * K, d_Uo + r0 * M + r_next, d_E, M, K, nr, M - r_next);
        if (cudaGetLastError() != cudaSuccess) {
            rc = 11;
            break;
        }
    }
    if (d_X)  cudaFree(d_X);
    if (d_Uo) cudaFree(d_Uo);
    if (d_E)  cudaFree(d_E);
    if (rc == 0 && elapsed_ms) *elapsed_ms = total_ms;
    return rc;
}

int ai4_v3_cuda_encode_tensor_twosided(
        ggml_type type,
        const float * W_host, int64_t M, int64_t K,
        const ai4_v3_hess_plan * col_plan,
        const ai4_v3_row_hess_plan * row_plan,
        const float * pis_host,
        const ai4_v3_encode_opts & opts,
        uint8_t * dst_host, size_t dst_nbytes,
        float * elapsed_ms) {
    if (!row_plan || !ai4_v3_is_v3_type(type)) {
        return ai4_v3_cuda_encode_tensor_ex(type, W_host, M, K, col_plan, pis_host, opts, dst_host, dst_nbytes, elapsed_ms);
    }
    if (M <= 0 || row_plan->M != M || row_plan->U_O.size() < (size_t) M * (size_t) M) {
        fprintf(stderr, "[ai4-v3-2s] ERROR: malformed non-null row_plan (plan->M=%lld expected=%lld U_O.size()=%zu need=%zu)\n",
                (long long) row_plan->M, (long long) M, row_plan->U_O.size(),
                (M > 0) ? (size_t) M * (size_t) M : (size_t) 0);
        return 3;
    }
    if (type == GGML_TYPE_AIT5V_U2_512 || type == GGML_TYPE_AIT4V_U2_512) {
        return aitv_cuda_encode_twosided(type, W_host, M, K, col_plan, row_plan, pis_host, opts, dst_host, dst_nbytes, elapsed_ms);
    }
    if (ggml_is_aitvl(type)) {
        return aitvl_cuda_encode_twosided(type, W_host, M, K, col_plan, row_plan, pis_host, opts, dst_host, dst_nbytes, elapsed_ms);
    }
    if (!W_host || !dst_host || M <= 0 || K <= 0 || (M % 16) != 0) return 1;
    const size_t need = ai4_v3_tensor_nbytes(type, M, K);
    if (need == 0 || dst_nbytes != need) return 2;

    ai4_v3_hess_plan id_col_plan;
    if (!col_plan) {
        std::vector<double> ones((size_t) K, 1.0);
        if (!ai4_v3_build_hess_plan_diag_fp64(ones.data(), K, ai4_v3_rot_size(type, K), type, 0.01, nullptr, id_col_plan)) {
            return 3;
        }
        col_plan = &id_col_plan;
    }

    const size_t slab_b = ai4_v3_tensor_nbytes(type, 16, K);
    const int64_t br = std::max<int64_t>(16, (row_plan->br / 16) * 16);

    V3ThreadDeviceCache & tcache = v3_get_thread_device_cache();
    cublasHandle_t cublas = tcache.cublas;
    if (!cublas) return 11;
    V3GpuScope ts_scope(tcache);

    float * d_P = nullptr, * d_Uo = nullptr, * d_E = nullptr, * d_D = nullptr;
    int rc = 0;
    float total_ms = 0.0f;
    const float one = 1.0f, zero = 0.0f;

#define TS_CU_GOTO(expr) do { cudaError_t _e = (expr); if (_e != cudaSuccess) { fprintf(stderr, "[ai4-v3-2s] CUDA error %s: %s\n", #expr, cudaGetErrorString(_e)); rc = (_e == cudaErrorMemoryAllocation) ? 10 : 13; goto cleanup; } } while (0)
#define TS_CB_GOTO(expr) do { cublasStatus_t _s = (expr); if (_s != CUBLAS_STATUS_SUCCESS) { fprintf(stderr, "[ai4-v3-2s] cuBLAS error %s: %d\n", #expr, (int) _s); rc = 11; goto cleanup; } } while (0)

    V3UploadedPlan up;
    TS_CU_GOTO(ts_scope.alloc(WS_TS_P,  &d_P,  (size_t) M * (size_t) K * sizeof(float)));
    TS_CU_GOTO(cudaMemset(d_P, 0, (size_t) M * (size_t) K * sizeof(float)));
    TS_CU_GOTO(ts_scope.alloc(WS_TS_UO, &d_Uo, (size_t) M * (size_t) M * sizeof(float)));
    TS_CU_GOTO(cudaMemcpy(d_Uo, row_plan->U_O.data(), (size_t) M * (size_t) M * sizeof(float), cudaMemcpyHostToDevice));
    TS_CU_GOTO(ts_scope.alloc(WS_TS_E,  &d_E,  (size_t) br * (size_t) K * sizeof(float)));
    TS_CU_GOTO(ts_scope.alloc(WS_TS_D,  &d_D,  (size_t) br * (size_t) K * sizeof(float)));

    rc = v3_upload_plan(ts_scope, col_plan, nullptr, pis_host, K, opts, /*upload_pis=*/true, up);
    if (rc != 0) goto cleanup;

    ts_scope.need_sync_on_exit = true;
    for (int64_t r0 = 0; r0 < M && rc == 0; r0 += br) {
        const int64_t nr = std::min<int64_t>(br, M - r0);
        const size_t blk_bytes = (size_t) (nr / 16) * slab_b;
        const int64_t r_next = r0 + nr;
        float blk_ms = 0.0f;

        ai4_v3_encode_opts sub_opts = opts;
        if (opts.row_w && opts.row_w_len >= r0 + nr) {
            sub_opts.row_w     = opts.row_w + r0;
            sub_opts.row_w_len = nr;
        } else {
            sub_opts.row_w     = nullptr;
            sub_opts.row_w_len = 0;
        }
        rc = gpu_encode_impl(
            type,
            W_host + (size_t) r0 * (size_t) K,
            nr, K,
            col_plan, nullptr, pis_host, sub_opts,
            dst_host + (size_t) (r0 / 16) * slab_b, blk_bytes,
            &blk_ms,
            d_P + (size_t) r0 * (size_t) K,
            (r_next < M) ? d_E : nullptr,
            &up,
            ts_scope.pinned);
        total_ms += blk_ms;
        if (rc != 0 || r_next >= M) break;

        // Compute column-compensated residual D = E @ U_I (row-major [nr, K]), reusing up.d_U / up.d_G01:
        if (up.d_U) {
            TS_CB_GOTO(cublasSgemm(
                cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                (int) K, (int) nr, (int) K,
                &one, up.d_U, (int) K, d_E, (int) K, &zero, d_D, (int) K));
        } else if (up.d_G01) {
            TS_CU_GOTO(cudaMemcpy(d_D, d_E, (size_t) nr * (size_t) K * sizeof(float), cudaMemcpyDeviceToDevice));
            for (int64_t b = 0; b < K / 256; ++b) {
                const int64_t c0 = b * 256;
                TS_CB_GOTO(cublasSgemm(
                    cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                    128, (int) nr, 128,
                    &one, up.d_G01 + (size_t) b * 128u * 128u, 128,
                    d_E + (size_t) c0, (int) K,
                    &one, d_D + (size_t) (c0 + 128), (int) K));
            }
        } else {
            TS_CU_GOTO(cudaMemcpy(d_D, d_E, (size_t) nr * (size_t) K * sizeof(float), cudaMemcpyDeviceToDevice));
        }

        // Exact downward row feedback: P[r_next:M, :] += U_O[r0:r0+nr, r_next:M]^T @ D
        const int64_t M_rem = M - r_next;
        TS_CB_GOTO(cublasSgemm(
            cublas, CUBLAS_OP_N, CUBLAS_OP_T,
            (int) K, (int) M_rem, (int) nr,
            &one,
            d_D, (int) K,
            d_Uo + (size_t) r0 * (size_t) M + (size_t) r_next, (int) M,
            &one,
            d_P + (size_t) r_next * (size_t) K, (int) K));
    }

#undef TS_CU_GOTO
#undef TS_CB_GOTO
cleanup:
    if (elapsed_ms) *elapsed_ms = total_ms;
    return rc;
}

int ai4_v3_cuda_encode_tensor(
        ggml_type type,
        const float * W_host, int64_t M, int64_t K,
        const float * U_rot_host,
        const float * pis_host,
        uint8_t * dst_host, size_t dst_nbytes,
        float * elapsed_ms) {
    ai4_v3_encode_opts opts;
    opts.ldlq_mode = AI4_V3_LDLQ_BLK128;
    opts.mm_iters = 0;
    opts.hess_scale = false;
    opts.refine_passes = ai4_v3_is_aitk_type(type) ? 2 : 1;
    return gpu_encode_impl(type, W_host, M, K, nullptr, U_rot_host, pis_host, opts, dst_host, dst_nbytes, elapsed_ms);
}

// =================================================================================================
// 6. L2-Flushed Real-Data GPU Self-Benchmark
// =================================================================================================
static __global__ void k_v3_l2_flush(uint4 * __restrict__ buf, size_t n_u4, uint32_t seed) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n_u4) buf[i] = make_uint4(seed + (uint32_t) i, seed ^ 0xA5A5u, (uint32_t) i * 3u, seed + 7u);
}

int ai4_v3_cuda_self_bench(int64_t M, int64_t K, int iters) {
    std::mt19937 rng(20261126u);
    std::normal_distribution<float> nd(0.0f, 0.04f);
    std::vector<float> W((size_t) M * (size_t) K);
    for (float & v : W) v = nd(rng);

    const size_t flush_bytes = 64u * 1024u * 1024u;
    uint4 * d_flush = nullptr;
    V3_CU_CHECK(cudaMalloc(&d_flush, flush_bytes));
    const size_t n_u4 = flush_bytes / sizeof(uint4);

    const ggml_type types[] = {
        GGML_TYPE_AIT2_U2, GGML_TYPE_AIF25_V3, GGML_TYPE_AIF25_V3_128,
        GGML_TYPE_AIT3_U2, GGML_TYPE_AIF35_V3, GGML_TYPE_AIF35_V3_128,
        GGML_TYPE_AIT4_U2, GGML_TYPE_AIT5_U, GGML_TYPE_AI65NL, GGML_TYPE_AI8H,
    };

    printf("ai4-v3-encode GPU self-bench (M=%lld, K=%lld, iters=%d, L2-flushed 64 MiB, real Gaussian N(0,0.04)):\n",
           (long long) M, (long long) K, iters);
    for (ggml_type t : types) {
        const size_t nb = ai4_v3_tensor_nbytes(t, M, K);
        if (nb == 0) continue;
        std::vector<uint8_t> out(nb);
        float best_ms = 1e30f, sum_ms = 0.0f;
        for (int it = 0; it < iters; ++it) {
            k_v3_l2_flush<<<(unsigned) ((n_u4 + 255) / 256), 256>>>(d_flush, n_u4, (uint32_t) it);
            V3_CU_CHECK(cudaDeviceSynchronize());
            float ms = 0.0f;
            const int rc = ai4_v3_cuda_encode_tensor(t, W.data(), M, K, nullptr, nullptr, out.data(), nb, &ms);
            if (rc != 0) { cudaFree(d_flush); return rc; }
            best_ms = std::min(best_ms, ms);
            sum_ms += ms;
        }
        const ai4_v3_verify_stats st = ai4_v3_verify_dequant_cpu(t, W.data(), out.data(), nb, M, K, 0.93, false);
        const double avg_ms = (double) sum_ms / (double) iters;
        const double mps = ((double) M * (double) K) / (avg_ms * 1e3);
        printf("  %-13s | avg=%7.2f ms (best=%7.2f ms) | %8.2f M params/s | SQNR=%6.2f dB | min_cos=%.5f | %s\n",
               ggml_type_name(t), avg_ms, best_ms, mps, st.sqnr_db, st.min_cos, st.ok ? "PASS" : "FAIL");
        if (!st.ok) { cudaFree(d_flush); return 4; }
    }
    cudaFree(d_flush);
    return 0;
}
