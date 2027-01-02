#include "amp_yaqa.h"

#ifdef GGML_USE_CUDA

#include "ai4_v3_encode.h"
#include "amp_mckp_alloc.h"
#include "ggml-ai4-decode.h"
#include "ggml-ai4.h"
#include "ggml-ai65nl.h"
#include "ggml-aif25v3.h"
#include "ggml-aif35v3.h"
#include "ggml-ait5v.h"
#include "ggml-aitvl.h"
#include "ggml-s4g64-impl.h"
#include "ggml-cuda/ai4.cuh"

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#ifdef AMP_HAVE_CUSOLVER
#include <cusolverDn.h>
#endif

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <atomic>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <vector>

namespace amp {

namespace {

struct YaqaScratch {
    std::mutex     mu;
    cublasHandle_t handle = nullptr;
    int            device = -1;
#ifdef AMP_HAVE_CUSOLVER
    cusolverDnHandle_t cusolver = nullptr;
    int *          d_chol_info = nullptr;
    int *          d_chol_nonfin = nullptr;
    double *       d_chol_A = nullptr;
    size_t         cap_chol_A = 0;
    double *       d_chol_P = nullptr;
    size_t         cap_chol_P = 0;
    double *       d_chol_work = nullptr;
    size_t         cap_chol_work = 0;
#endif
    float *        d_a    = nullptr;
    size_t         cap_a  = 0;
    float *        d_b    = nullptr;
    size_t         cap_b  = 0;
    float *        d_c    = nullptr;
    size_t         cap_c  = 0;
    float *        d_aux1 = nullptr;
    size_t         cap_aux1 = 0;
    float *        d_aux2 = nullptr;
    size_t         cap_aux2 = 0;
    float *        d_aux3 = nullptr;
    size_t         cap_aux3 = 0;
    float *        d_z_orig = nullptr;
    size_t         cap_z_orig = 0;
    float *        d_lm_sg  = nullptr;
    size_t         cap_lm_sg  = 0;
    uint8_t *      d_wslice = nullptr;
    size_t         cap_wslice = 0;
    std::vector<float> h_xw;
    std::vector<float> h_stage;

    struct CachedFp16Weight {
        uint16_t * d_fp16 = nullptr;
        int64_t    M      = 0;
        int64_t    K      = 0;
    };
    std::unordered_map<const void *, CachedFp16Weight> wcache;

    struct CachedF32Matrix {
        float * d_mat = nullptr;
        int64_t rows  = 0;
        int64_t cols  = 0;
    };
    std::unordered_map<const void *, CachedF32Matrix> ab_cache;

    struct GpuAccEntry {
        double * d_acc = nullptr; // [D, D] FP64 upper-triangle accumulator on GPU
        int64_t  D     = 0;
    };
    std::unordered_map<const void *, GpuAccEntry> acc_map;

    ~YaqaScratch() {
        // Intentionally do not call cudaFree/cublasDestroy during process-exit static teardown:
        // CUDA runtime/driver may already be unloaded at exit, which can hang or crash on Windows/Linux.
    }

    bool ensure_init() {
        // The shared allocations and cuBLAS handle belong to a single device. Allow the caller's fallback on a different device.
        int current = -1;
        if (cudaGetDevice(&current) != cudaSuccess) return false;
        if (handle) return current == device;
        if (cublasCreate(&handle) != CUBLAS_STATUS_SUCCESS) {
            handle = nullptr;
            return false;
        }
        device = current;
        const char * ped = std::getenv("AMP_YAQA_PEDANTIC_MATH");
        const bool use_pedantic = ped && (ped[0] == '1' || ped[0] == 'y' || ped[0] == 'Y');
        (void) cublasSetMathMode(handle, use_pedantic ? CUBLAS_PEDANTIC_MATH : CUBLAS_TF32_TENSOR_OP_MATH);
        return true;
    }

#ifdef AMP_HAVE_CUSOLVER
    bool ensure_cusolver() {
        if (cusolver && d_chol_info && d_chol_nonfin) return true;
        if (!cusolver) {
            if (cusolverDnCreate(&cusolver) != CUSOLVER_STATUS_SUCCESS) {
                cusolver = nullptr;
                return false;
            }
        }
        if (!d_chol_info) {
            if (cudaMalloc(&d_chol_info, sizeof(int)) != cudaSuccess) {
                d_chol_info = nullptr;
                return false;
            }
        }
        if (!d_chol_nonfin) {
            if (cudaMalloc(&d_chol_nonfin, sizeof(int)) != cudaSuccess) {
                d_chol_nonfin = nullptr;
                return false;
            }
        }
        return true;
    }
#endif

    bool reserve_bytes_vram_safe(void ** ptr, size_t * cap, size_t need_bytes, size_t headroom_bytes) {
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

    bool reserve(float * & ptr, size_t & cap, size_t need) {
        if (need <= cap) return true;
        if (ptr) { cudaFree(ptr); ptr = nullptr; cap = 0; }
        if (cudaMalloc(&ptr, need * sizeof(float)) != cudaSuccess) return false;
        cap = need;
        return true;
    }

    bool reserve_bytes(size_t need_bytes) {
        if (need_bytes <= cap_wslice) return true;
        if (d_wslice) { cudaFree(d_wslice); d_wslice = nullptr; cap_wslice = 0; }
        if (cudaMalloc(&d_wslice, need_bytes) != cudaSuccess) return false;
        cap_wslice = need_bytes;
        return true;
    }
};

static YaqaScratch & get_scratch() {
    static YaqaScratch s;
    return s;
}

} // namespace

// Row-major C [M, N] = A [M, K] @ B^T [K, N] (where B is [N, K] row-major).
// Col-major: C^T [N, M] = B^T^T [N, K] @ A^T [K, M] -> B_cm is [K, N], so OP_T gives [N, K]; A_cm is [K, M], OP_N gives [K, M].
bool amp_yaqa_cuda_gemm_nt(
        const float * A_host, int64_t M, int64_t K,
        const float * B_host, int64_t N,
        float * C_host) {
    if (!A_host || !B_host || !C_host || M <= 0 || K <= 0 || N <= 0) return false;
    auto & s = get_scratch();
    std::lock_guard<std::mutex> lock(s.mu);
    if (!s.ensure_init()) return false;

    const size_t na = (size_t) M * (size_t) K;
    const size_t nb = (size_t) N * (size_t) K;
    const size_t nc = (size_t) M * (size_t) N;
    if (!s.reserve(s.d_a, s.cap_a, na) || !s.reserve(s.d_b, s.cap_b, nb) || !s.reserve(s.d_c, s.cap_c, nc)) {
        return false;
    }
    if (cudaMemcpy(s.d_a, A_host, na * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(s.d_b, B_host, nb * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) {
        return false;
    }
    const float one = 1.0f, zero = 0.0f;
    if (cublasSgemm(s.handle, CUBLAS_OP_T, CUBLAS_OP_N,
                    (int) N, (int) M, (int) K,
                    &one, s.d_b, (int) K, s.d_a, (int) K, &zero, s.d_c, (int) N) != CUBLAS_STATUS_SUCCESS) {
        return false;
    }
    return cudaMemcpy(C_host, s.d_c, nc * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess;
}

// Row-major C [M, N] (+)= A [M, K] @ B [K, N].
// Col-major: C^T [N, M] (+)= B^T [N, K] @ A^T [K, M].
bool amp_yaqa_cuda_gemm_nn(
        const float * A_host, int64_t M, int64_t K,
        const float * B_host, int64_t N,
        float * C_host,
        bool accumulate) {
    if (!A_host || !B_host || !C_host || M <= 0 || K <= 0 || N <= 0) return false;
    auto & s = get_scratch();
    std::lock_guard<std::mutex> lock(s.mu);
    if (!s.ensure_init()) return false;

    const size_t na = (size_t) M * (size_t) K;
    const size_t nb = (size_t) K * (size_t) N;
    const size_t nc = (size_t) M * (size_t) N;
    if (!s.reserve(s.d_a, s.cap_a, na) || !s.reserve(s.d_b, s.cap_b, nb) || !s.reserve(s.d_c, s.cap_c, nc)) {
        return false;
    }
    if (cudaMemcpy(s.d_a, A_host, na * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(s.d_b, B_host, nb * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) {
        return false;
    }
    if (accumulate) {
        if (cudaMemcpy(s.d_c, C_host, nc * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) return false;
    }
    const float one = 1.0f;
    const float beta = accumulate ? 1.0f : 0.0f;
    if (cublasSgemm(s.handle, CUBLAS_OP_N, CUBLAS_OP_N,
                    (int) N, (int) M, (int) K,
                    &one, s.d_b, (int) N, s.d_a, (int) K, &beta, s.d_c, (int) N) != CUBLAS_STATUS_SUCCESS) {
        return false;
    }
    return cudaMemcpy(C_host, s.d_c, nc * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess;
}

namespace {

__global__ void k_yaqa_check_chol_diag_f64(
        const double * __restrict__ d_L, int64_t K, int * __restrict__ nonfin) {
    const int64_t i = (int64_t) blockIdx.x * (int64_t) blockDim.x + (int64_t) threadIdx.x;
    if (i < K) {
        const double d = d_L[(size_t) i * (size_t) K + (size_t) i];
        if (!isfinite(d) || !(d > 0.0)) atomicExch(nonfin, 1);
    }
}

__global__ void k_yaqa_init_identity_panel_f64(double * __restrict__ P, int64_t K, int64_t c0, int64_t w) {
    const int64_t idx = (int64_t) blockIdx.x * (int64_t) blockDim.x + (int64_t) threadIdx.x;
    const int64_t total = K * w;
    if (idx >= total) return;
    const int64_t c = idx / K;
    const int64_t r = idx - c * K;
    P[idx] = (r == c0 + c) ? 1.0 : 0.0;
}

// Transpose column-major lower-triangular L^-1 [K, K] -> row-major lower-triangular Y [K, K] + finite check.
__global__ void k_yaqa_transpose_lower_check_f64(
        const double * __restrict__ src_cm, double * __restrict__ dst_rm,
        int64_t K, int * __restrict__ nonfin) {
    __shared__ double smem[32][33];
    const int64_t bx = (int64_t) blockIdx.x * 32; // original col index j
    const int64_t by = (int64_t) blockIdx.y * 32; // original row index i
    const int64_t tx = (int64_t) threadIdx.x;
    const int64_t ty = (int64_t) threadIdx.y;

    // Fast skip for tiles strictly in upper triangle (i < j everywhere)
    if (by + 31 < bx) {
        const int64_t i = by + ty;
        const int64_t j = bx + tx;
        if (i < K && j < K) dst_rm[(size_t) i * (size_t) K + (size_t) j] = 0.0;
        return;
    }

    // Coalesced read from src_cm[i, j] where i is contiguous (i = by + tx, j = bx + ty)
    const int64_t si = by + tx;
    const int64_t sj = bx + ty;
    double v = 0.0;
    if (si < K && sj < K) {
        if (sj <= si) {
            v = src_cm[(size_t) si + (size_t) sj * (size_t) K];
            if (!isfinite(v)) atomicExch(nonfin, 1);
        }
    }
    smem[tx][ty] = v;
    __syncthreads();

    // Coalesced write to dst_rm[i, j] where j is contiguous (i = by + ty, j = bx + tx)
    const int64_t di = by + ty;
    const int64_t dj = bx + tx;
    if (di < K && dj < K) {
        dst_rm[(size_t) di * (size_t) K + (size_t) dj] = (dj <= di) ? smem[ty][tx] : 0.0;
    }
}

__global__ void k_yaqa_scale_rows_sqrtw(
        const float * __restrict__ X,
        const float * __restrict__ w,
        float * __restrict__ Xw,
        int64_t T, int64_t D) {
    const int64_t t = (int64_t) blockIdx.x;
    if (t >= T) return;
    const float wt = w[t];
    const float sw = (wt > 0.0f) ? sqrtf(wt) : 0.0f;
    const float * src = X + (size_t) t * (size_t) D;
    float * dst = Xw + (size_t) t * (size_t) D;
    for (int64_t c = (int64_t) threadIdx.x; c < D; c += (int64_t) blockDim.x) {
        dst[c] = src[c] * sw;
    }
}

__global__ void k_yaqa_add_upper_tile_f32_to_f64(
        const float * __restrict__ tile,
        int64_t r0, int64_t mr, int64_t c0, int64_t mc,
        double * __restrict__ acc, int64_t D) {
    const int64_t dr = (int64_t) blockIdx.x;
    if (dr >= mr) return;
    const int64_t start_dc = (c0 == r0) ? dr : 0;
    const float * src = tile + (size_t) dr * (size_t) mc;
    double * dst = acc + (size_t) (r0 + dr) * (size_t) D + (size_t) c0;
    for (int64_t dc = start_dc + (int64_t) threadIdx.x; dc < mc; dc += (int64_t) blockDim.x) {
        dst[dc] += (double) src[dc];
    }
}

__global__ void k_yaqa_symmetrize_upper_to_lower_f64(double * __restrict__ acc, int64_t D) {
    __shared__ double smem[32][33];
    const int64_t bx = (int64_t) blockIdx.x * 32;
    const int64_t by = (int64_t) blockIdx.y * 32;
    const int64_t tx = (int64_t) threadIdx.x;
    const int64_t ty = (int64_t) threadIdx.y;
    if (by > bx + 31) return; // Only launch/process upper tiles (r <= c)

    const int64_t r = by + ty;
    const int64_t c = bx + tx;
    double v = 0.0;
    if (r < D && c < D && r <= c) {
        v = acc[(size_t) r * (size_t) D + (size_t) c];
    }
    smem[tx][ty] = v;
    __syncthreads();

    const int64_t lr = bx + ty;
    const int64_t lc = by + tx;
    if (lr < D && lc < D && lr > lc) {
        acc[(size_t) lr * (size_t) D + (size_t) lc] = smem[ty][tx];
    }
}

static inline bool yaqa_chol_host_fallback_env() {
    const char * e = std::getenv("AMP_CHOLESKY_HOST_FALLBACK");
    return e && (e[0] == '1' || e[0] == 'y' || e[0] == 'Y');
}

} // namespace

// GPU-resident FP64 Cholesky inverse Y = L^-1 (row-major lower triangular) using persistent scratch
// + cusolverDnDpotrf + cublasDtrsm (automatic fallback to legacy blocked loop on insufficient VRAM or kill switch).
int amp_yaqa_cuda_chol_inverse_f64(const double * A_host, int64_t K, double * Y_host) {
    if (!A_host || !Y_host || K <= 0 || K > 65536) return -1;
    auto & s = get_scratch();
    std::lock_guard<std::mutex> lock(s.mu);
    if (!s.ensure_init()) return -1;

#ifdef AMP_HAVE_CUSOLVER
    if (!yaqa_chol_host_fallback_env() && s.ensure_cusolver()) {
        size_t init_free_b = 0, init_total_b = 0;
        if (cudaMemGetInfo(&init_free_b, &init_total_b) != cudaSuccess || init_total_b == 0) return -1;
        // Scale headroom, retained scratch, and single-panel threshold dynamically across 24-96 GB GPUs.
        const size_t kHeadroom = std::min<size_t>(512ULL << 20, std::max<size_t>(64ULL << 20, init_total_b / 16u));
        const size_t kMaxKeep  = std::max<size_t>(512ULL << 20, init_total_b / 32u);
        const size_t n2 = (size_t) K * (size_t) K;
        const size_t need_A = n2 * sizeof(double);
        const bool single_panel = (K <= 16384) &&
                                  (init_free_b > kHeadroom + need_A + need_A + (need_A / 2u));
        const int64_t pw = single_panel ? K : std::min<int64_t>(2048, K);
        const size_t need_P = (size_t) K * (size_t) pw * sizeof(double);

        auto release_oversized = [&]() {
            if (s.cap_chol_A > kMaxKeep && s.d_chol_A) { cudaFree(s.d_chol_A); s.d_chol_A = nullptr; s.cap_chol_A = 0; }
            if (s.cap_chol_P > kMaxKeep && s.d_chol_P) { cudaFree(s.d_chol_P); s.d_chol_P = nullptr; s.cap_chol_P = 0; }
            if (s.cap_chol_work > kMaxKeep && s.d_chol_work) { cudaFree(s.d_chol_work); s.d_chol_work = nullptr; s.cap_chol_work = 0; }
        };

        int lwork = 0;
        bool alloc_ok = s.reserve_bytes_vram_safe((void **) &s.d_chol_A, &s.cap_chol_A, need_A, kHeadroom);
        if (alloc_ok) {
            if (cusolverDnDpotrf_bufferSize(s.cusolver, CUBLAS_FILL_MODE_LOWER, (int) K, s.d_chol_A, (int) K, &lwork) != CUSOLVER_STATUS_SUCCESS || lwork < 0) {
                alloc_ok = false;
            }
        }
        const size_t need_work = (size_t) std::max<int>(1, lwork) * sizeof(double);
        if (alloc_ok) {
            alloc_ok = s.reserve_bytes_vram_safe((void **) &s.d_chol_work, &s.cap_chol_work, need_work, kHeadroom) &&
                       s.reserve_bytes_vram_safe((void **) &s.d_chol_P,    &s.cap_chol_P,    need_P,    kHeadroom);
        }
        if (alloc_ok) {
            int rc = 1;
            const double one = 1.0;
            do {
                if (cudaMemcpy(s.d_chol_A, A_host, need_A, cudaMemcpyHostToDevice) != cudaSuccess) { rc = -1; break; }
                if (cusolverDnDpotrf(s.cusolver, CUBLAS_FILL_MODE_LOWER, (int) K,
                                     s.d_chol_A, (int) K, s.d_chol_work, lwork, s.d_chol_info) != CUSOLVER_STATUS_SUCCESS) {
                    rc = -1; break;
                }
                int dev_info = 0;
                if (cudaMemcpy(&dev_info, s.d_chol_info, sizeof(int), cudaMemcpyDeviceToHost) != cudaSuccess) { rc = -1; break; }
                if (dev_info < 0) { rc = -1; break; }
                if (dev_info > 0) { rc = 0; break; } // Non-SPD -> caller increases ridge

                // Guard against CUDA 12.4 cusolverDnDpotrf returning dev_info==0 with NaN on the final pivot.
                if (cudaMemsetAsync(s.d_chol_nonfin, 0, sizeof(int)) != cudaSuccess) { rc = -1; break; }
                k_yaqa_check_chol_diag_f64<<<(unsigned int) ((K + 255) / 256), 256>>>(s.d_chol_A, K, s.d_chol_nonfin);
                if (cudaGetLastError() != cudaSuccess) { rc = -1; break; }
                int diag_bad = 0;
                if (cudaMemcpy(&diag_bad, s.d_chol_nonfin, sizeof(int), cudaMemcpyDeviceToHost) != cudaSuccess) { rc = -1; break; }
                if (diag_bad != 0) { rc = 0; break; }

                if (single_panel) {
                    const int64_t total = (int64_t) n2;
                    k_yaqa_init_identity_panel_f64<<<(unsigned int) ((total + 255) / 256), 256>>>(s.d_chol_P, K, 0, K);
                    if (cudaGetLastError() != cudaSuccess) { rc = -1; break; }
                    if (cublasDtrsm(s.handle, CUBLAS_SIDE_LEFT, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, CUBLAS_DIAG_NON_UNIT,
                                    (int) K, (int) K, &one, s.d_chol_A, (int) K, s.d_chol_P, (int) K) != CUBLAS_STATUS_SUCCESS) {
                        rc = -1; break;
                    }
                    // Transpose col-major lower L^-1 (in d_chol_P) -> row-major lower Y (in d_chol_A) + finite check
                    if (cudaMemsetAsync(s.d_chol_nonfin, 0, sizeof(int)) != cudaSuccess) { rc = -1; break; }
                    dim3 grid((unsigned int) ((K + 31) / 32), (unsigned int) ((K + 31) / 32));
                    dim3 block(32, 32);
                    k_yaqa_transpose_lower_check_f64<<<grid, block>>>(s.d_chol_P, s.d_chol_A, K, s.d_chol_nonfin);
                    if (cudaGetLastError() != cudaSuccess) { rc = -1; break; }
                    int nonfin = 0;
                    if (cudaMemcpy(&nonfin, s.d_chol_nonfin, sizeof(int), cudaMemcpyDeviceToHost) != cudaSuccess) { rc = -1; break; }
                    if (nonfin != 0) { rc = 0; break; }
                    if (cudaMemcpy(Y_host, s.d_chol_A, need_A, cudaMemcpyDeviceToHost) != cudaSuccess) { rc = -1; break; }
                } else {
                    std::vector<double> pan;
                    for (int64_t c0 = 0; rc == 1 && c0 < K; c0 += pw) {
                        const int64_t w = std::min<int64_t>(pw, K - c0);
                        const int64_t total = K * w;
                        k_yaqa_init_identity_panel_f64<<<(unsigned int) ((total + 255) / 256), 256>>>(s.d_chol_P, K, c0, w);
                        if (cudaGetLastError() != cudaSuccess) { rc = -1; break; }
                        if (cublasDtrsm(s.handle, CUBLAS_SIDE_LEFT, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, CUBLAS_DIAG_NON_UNIT,
                                        (int) K, (int) w, &one, s.d_chol_A, (int) K, s.d_chol_P, (int) K) != CUBLAS_STATUS_SUCCESS) {
                            rc = -1; break;
                        }
                        pan.resize((size_t) total);
                        if (cudaMemcpy(pan.data(), s.d_chol_P, (size_t) total * sizeof(double), cudaMemcpyDeviceToHost) != cudaSuccess) {
                            rc = -1; break;
                        }
                        for (int64_t i = 0; i < K; ++i) {
                            double * yi = Y_host + (size_t) i * (size_t) K + (size_t) c0;
                            for (int64_t c = 0; c < w; ++c) {
                                const double v = pan[(size_t) i + (size_t) c * (size_t) K];
                                if (!std::isfinite(v)) rc = 0;
                                yi[c] = (c0 + c <= i) ? v : 0.0;
                            }
                        }
                    }
                }
            } while (0);
            release_oversized();
            return rc;
        }
        release_oversized();
        // Fall through to legacy blocked path if cuSOLVER workspace did not fit in VRAM.
    }
#endif

    constexpr int64_t NB = 256;
    constexpr int64_t PW = 1024;
    const int64_t pw = std::min<int64_t>(PW, K);
    const size_t n2 = (size_t) K * (size_t) K;
    double * d_A = nullptr;
    double * d_P = nullptr;
    if (cudaMalloc(&d_A, n2 * sizeof(double)) != cudaSuccess) return -1;
    if (cudaMalloc(&d_P, (size_t) K * (size_t) pw * sizeof(double)) != cudaSuccess) {
        cudaFree(d_A);
        return -1;
    }
    int rc = 1;
    std::vector<double> blk((size_t) NB * (size_t) NB);
    std::vector<double> pan;
    const double one = 1.0, minus_one = -1.0;
    if (cudaMemcpy(d_A, A_host, n2 * sizeof(double), cudaMemcpyHostToDevice) != cudaSuccess) rc = -1;
    for (int64_t k0 = 0; rc == 1 && k0 < K; k0 += NB) {
        const int64_t nb = std::min<int64_t>(NB, K - k0);
        double * d_kk = d_A + (size_t) k0 * (size_t) K + (size_t) k0;
        if (cudaMemcpy2D(blk.data(), (size_t) nb * sizeof(double), d_kk, (size_t) K * sizeof(double),
                         (size_t) nb * sizeof(double), (size_t) nb, cudaMemcpyDeviceToHost) != cudaSuccess) {
            rc = -1;
            break;
        }
        // blk is column-major [nb, nb]: element (i, j) at blk[i + j * nb]; factor the lower triangle.
        for (int64_t j = 0; j < nb && rc == 1; ++j) {
            double d = blk[(size_t) (j + j * nb)];
            for (int64_t p = 0; p < j; ++p) d -= blk[(size_t) (j + p * nb)] * blk[(size_t) (j + p * nb)];
            if (!(d > 0.0) || !std::isfinite(d)) { rc = 0; break; }
            const double ljj = std::sqrt(d);
            blk[(size_t) (j + j * nb)] = ljj;
            for (int64_t i = j + 1; i < nb; ++i) {
                double v = blk[(size_t) (i + j * nb)];
                for (int64_t p = 0; p < j; ++p) v -= blk[(size_t) (i + p * nb)] * blk[(size_t) (j + p * nb)];
                blk[(size_t) (i + j * nb)] = v / ljj;
            }
        }
        if (rc != 1) break;
        if (cudaMemcpy2D(d_kk, (size_t) K * sizeof(double), blk.data(), (size_t) nb * sizeof(double),
                         (size_t) nb * sizeof(double), (size_t) nb, cudaMemcpyHostToDevice) != cudaSuccess) {
            rc = -1;
            break;
        }
        const int64_t n_rest = K - k0 - nb;
        if (n_rest <= 0) break;
        double * d_pk = d_kk + nb;
        if (cublasDtrsm(s.handle, CUBLAS_SIDE_RIGHT, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_T, CUBLAS_DIAG_NON_UNIT,
                        (int) n_rest, (int) nb, &one, d_kk, (int) K, d_pk, (int) K) != CUBLAS_STATUS_SUCCESS ||
            cublasDsyrk(s.handle, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, (int) n_rest, (int) nb,
                        &minus_one, d_pk, (int) K, &one, d_pk + (size_t) nb * (size_t) K, (int) K) != CUBLAS_STATUS_SUCCESS) {
            rc = -1;
            break;
        }
    }
    // Y[:, c0:c1] solves L Y_c = I_c; Y is lower, so rows above c0 stay zero.
    for (int64_t c0 = 0; rc == 1 && c0 < K; c0 += pw) {
        const int64_t w = std::min<int64_t>(pw, K - c0);
        pan.assign((size_t) K * (size_t) w, 0.0);
        for (int64_t c = 0; c < w; ++c) pan[(size_t) (c0 + c) + (size_t) c * (size_t) K] = 1.0;
        if (cudaMemcpy(d_P, pan.data(), pan.size() * sizeof(double), cudaMemcpyHostToDevice) != cudaSuccess ||
            cublasDtrsm(s.handle, CUBLAS_SIDE_LEFT, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, CUBLAS_DIAG_NON_UNIT,
                        (int) K, (int) w, &one, d_A, (int) K, d_P, (int) K) != CUBLAS_STATUS_SUCCESS ||
            cudaMemcpy(pan.data(), d_P, pan.size() * sizeof(double), cudaMemcpyDeviceToHost) != cudaSuccess) {
            rc = -1;
            break;
        }
        for (int64_t i = 0; i < K; ++i) {
            double * yi = Y_host + (size_t) i * (size_t) K + (size_t) c0;
            for (int64_t c = 0; c < w; ++c) {
                const double v = pan[(size_t) i + (size_t) c * (size_t) K];
                if (!std::isfinite(v)) rc = 0;
                yi[c] = (c0 + c <= i) ? v : 0.0;
            }
        }
    }
    cudaFree(d_P);
    cudaFree(d_A);
    return rc;
}

// Test hook: n >= 0 makes amp_yaqa_cuda_weighted_syrk_f64 fail before its n-th tile; -1 disarms; -2 only reads.
int amp_yaqa_cuda_test_syrk_fail_after(int n) {
    static std::atomic<int> v{ -1 };
    if (n != -2) v.store(n);
    return v.load();
}

// Tiled GPU weighted outer product: acc_full_f64 [D, D] += sum_{t=0..T-1} w_t * x_t * x_t^T.
// Uses tiled <= 4096x4096 scratch (<= 64 MiB VRAM!) and accumulates into exact host FP64.
bool amp_yaqa_cuda_weighted_syrk_f64(
        const float * X_host,
        const float * w_host,
        int64_t T, int64_t D,
        double * acc_full_f64) {
    if (!X_host || !acc_full_f64 || T <= 0 || D <= 0) return false;
    auto & s = get_scratch();
    std::lock_guard<std::mutex> lock(s.mu);
    if (!s.ensure_init()) return false;

    const size_t n_xw = (size_t) T * (size_t) D;
    // Dynamically choose tile size up to 8192 when VRAM allows (e.g., D=6656 runs as 1 single GEMM on 24-96 GB GPUs).
    int64_t tile = std::min<int64_t>(D, 4096);
    if (D > 4096) {
        size_t free_b = 0, total_b = 0;
        if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
            const int64_t cand = std::min<int64_t>(D, 8192);
            const size_t need_t = (size_t) cand * (size_t) cand * sizeof(float);
            const size_t need_x = n_xw * sizeof(float) * (w_host ? 2u : 1u);
            const size_t headroom = std::min<size_t>(512ULL << 20, total_b / 16u);
            if (free_b > need_t + need_x + headroom) tile = cand;
        }
    }
    if (!s.reserve(s.d_a, s.cap_a, n_xw) ||
        !s.reserve(s.d_c, s.cap_c, (size_t) tile * (size_t) tile)) {
        return false;
    }
    if (w_host) {
        if (!s.reserve(s.d_b, s.cap_b, n_xw) ||
            !s.reserve(s.d_aux1, s.cap_aux1, (size_t) T)) {
            return false;
        }
        if (cudaMemcpy(s.d_b, X_host, n_xw * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(s.d_aux1, w_host, (size_t) T * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) {
            return false;
        }
        k_yaqa_scale_rows_sqrtw<<<(unsigned int) T, 256>>>(s.d_b, s.d_aux1, s.d_a, T, D);
        if (cudaGetLastError() != cudaSuccess) return false;
    } else {
        if (cudaMemcpy(s.d_a, X_host, n_xw * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) {
            return false;
        }
    }

    // Transactional: every tile is computed and copied to host staging first; acc_full_f64 is touched only after the
    // last GPU call succeeded. A failure part way (cuBLAS error, OOM, a lost device) returns false with the accumulator
    // unchanged, so the caller's CPU fallback recomputes the whole update exactly once.
    struct StagedTile { int64_t r0, mr, c0, mc; size_t off; };
    std::vector<StagedTile> staged;
    {
        size_t need = 0;
        for (int64_t r0 = 0; r0 < D; r0 += tile) {
            const int64_t mr = std::min<int64_t>(tile, D - r0);
            for (int64_t c0 = r0; c0 < D; c0 += tile) need += (size_t) mr * (size_t) std::min<int64_t>(tile, D - c0);
        }
        if (s.h_stage.size() < need) s.h_stage.resize(need);
    }
    float * stage = s.h_stage.data();
    const int fail_after = amp_yaqa_cuda_test_syrk_fail_after(-2);
    int n_tiles = 0;
    size_t off = 0;
    const float one = 1.0f, zero = 0.0f;
    for (int64_t r0 = 0; r0 < D; r0 += tile) {
        const int64_t mr = std::min<int64_t>(tile, D - r0);
        for (int64_t c0 = r0; c0 < D; c0 += tile) {
            const int64_t mc = std::min<int64_t>(tile, D - c0);
            if (fail_after >= 0 && n_tiles >= fail_after) return false;   // test hook: simulated mid-update failure
            // Use cublasSgemm for BOTH diagonal and off-diagonal tiles (cublasSsyrk is ~14x slower on Ampere!).
            if (cublasSgemm(s.handle, CUBLAS_OP_N, CUBLAS_OP_T,
                            (int) mc, (int) mr, (int) T,
                            &one, s.d_a + c0, (int) D, s.d_a + r0, (int) D,
                            &zero, s.d_c, (int) mc) != CUBLAS_STATUS_SUCCESS) {
                return false;
            }
            if (cudaMemcpy(stage + off, s.d_c, (size_t) mr * (size_t) mc * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
                return false;
            }
            staged.push_back({ r0, mr, c0, mc, off });
            off += (size_t) mr * (size_t) mc;
            ++n_tiles;
        }
    }

    // Parallel cache-blocked symmetric commit (host only, cannot fail).
    // Avoids 64 KiB strided column-scatter TLB thrashing on wide matrices (D = 4096..8192).
    const int hw_t = std::max(1, (int) std::thread::hardware_concurrency());
    const int use_t = (D >= 1024) ? std::min<int>(8, hw_t) : 1;
    auto commit_tile_range = [&](const StagedTile & st, int tid, int nt_cur) {
        const float * buf = stage + st.off;
        // Pass A: contiguous row-major upper triangle
        const int64_t dr_a0 = (st.mr * tid) / nt_cur;
        const int64_t dr_a1 = (st.mr * (tid + 1)) / nt_cur;
        if (st.c0 == st.r0) {
            for (int64_t dr = dr_a0; dr < dr_a1; ++dr) {
                const float * col = buf + (size_t) dr * (size_t) st.mr;
                double * dst = acc_full_f64 + (size_t) (st.r0 + dr) * (size_t) D + (size_t) st.r0;
                for (int64_t dc = dr; dc < st.mr; ++dc) dst[dc] += (double) col[dc];
            }
        } else {
            for (int64_t dr = dr_a0; dr < dr_a1; ++dr) {
                const float * src = buf + (size_t) dr * (size_t) st.mc;
                double * dst = acc_full_f64 + (size_t) (st.r0 + dr) * (size_t) D + (size_t) st.c0;
                for (int64_t dc = 0; dc < st.mc; ++dc) dst[dc] += (double) src[dc];
            }
        }
    };
    auto commit_tile_lower = [&](const StagedTile & st, int tid, int nt_cur) {
        // Pass B: 64x64 L1-blocked transpose into contiguous lower-triangle rows (disjoint dest rows per thread)
        constexpr int64_t BLK = 64;
        const int64_t n_cblk = (st.mc + BLK - 1) / BLK;
        const int64_t cb0 = (n_cblk * tid) / nt_cur;
        const int64_t cb1 = (n_cblk * (tid + 1)) / nt_cur;
        const float * buf = stage + st.off;
        double tmp[BLK][BLK];
        if (st.c0 == st.r0) {
            for (int64_t cb = cb0; cb < cb1; ++cb) {
                const int64_t dc0 = cb * BLK;
                const int64_t dc1 = std::min<int64_t>(st.mr, dc0 + BLK);
                for (int64_t dr0 = 0; dr0 < dc1; dr0 += BLK) {
                    const int64_t dr1 = std::min<int64_t>(st.mr, dr0 + BLK);
                    for (int64_t dr = dr0; dr < dr1; ++dr) {
                        const float * col = buf + (size_t) dr * (size_t) st.mr;
                        const int64_t dc_start = std::max<int64_t>(dc0, dr + 1);
                        for (int64_t dc = dc_start; dc < dc1; ++dc) {
                            tmp[dc - dc0][dr - dr0] = (double) col[dc];
                        }
                    }
                    for (int64_t dc = dc0; dc < dc1; ++dc) {
                        const int64_t dr_end = std::min<int64_t>(dr1, dc);
                        if (dr_end <= dr0) continue;
                        double * dst = acc_full_f64 + (size_t) (st.r0 + dc) * (size_t) D + (size_t) st.r0;
                        const double * src_t = tmp[dc - dc0];
                        for (int64_t dr = dr0; dr < dr_end; ++dr) dst[dr] += src_t[dr - dr0];
                    }
                }
            }
        } else {
            for (int64_t cb = cb0; cb < cb1; ++cb) {
                const int64_t dc0 = cb * BLK;
                const int64_t dc1 = std::min<int64_t>(st.mc, dc0 + BLK);
                for (int64_t dr0 = 0; dr0 < st.mr; dr0 += BLK) {
                    const int64_t dr1 = std::min<int64_t>(st.mr, dr0 + BLK);
                    for (int64_t dr = dr0; dr < dr1; ++dr) {
                        const float * src = buf + (size_t) dr * (size_t) st.mc;
                        for (int64_t dc = dc0; dc < dc1; ++dc) {
                            tmp[dc - dc0][dr - dr0] = (double) src[dc];
                        }
                    }
                    for (int64_t dc = dc0; dc < dc1; ++dc) {
                        double * dst = acc_full_f64 + (size_t) (st.c0 + dc) * (size_t) D + (size_t) st.r0;
                        const double * src_t = tmp[dc - dc0];
                        for (int64_t dr = dr0; dr < dr1; ++dr) dst[dr] += src_t[dr - dr0];
                    }
                }
            }
        }
    };
    if (use_t <= 1) {
        for (const StagedTile & st : staged) {
            commit_tile_range(st, 0, 1);
            commit_tile_lower(st, 0, 1);
        }
    } else {
        std::vector<std::thread> workers;
        workers.reserve((size_t) use_t);
        // Pass A (upper triangle) across all staged tiles
        for (int tid = 0; tid < use_t; ++tid) {
            workers.emplace_back([&, tid]() {
                for (const StagedTile & st : staged) commit_tile_range(st, tid, use_t);
            });
        }
        for (auto & th : workers) th.join();
        workers.clear();
        // Pass B (lower triangle) across all staged tiles
        for (int tid = 0; tid < use_t; ++tid) {
            workers.emplace_back([&, tid]() {
                for (const StagedTile & st : staged) commit_tile_lower(st, tid, use_t);
            });
        }
        for (auto & th : workers) th.join();
    }
    return true;
}

namespace {

__global__ void amp_patch_v3_scales_kernel(
        uint8_t * __restrict__ tensor_bytes,
        const uint16_t * __restrict__ d0_u16,
        const float * __restrict__ row_mul,
        int64_t n_slabs,
        int64_t n_sp,
        size_t slab_b,
        size_t blk_b,
        size_t tail_off,
        int hdr_kind) {
    const int64_t idx = (int64_t) blockIdx.x * (int64_t) blockDim.x + (int64_t) threadIdx.x;
    const int64_t total = n_slabs * n_sp * 16;
    if (idx >= total) return;

    int64_t g = 0;
    int64_t sp = 0;
    int r = 0;
    if (hdr_kind == 4) {
        // AIT25V: row-major [g][r][s] FP16 tail scales
        const int64_t seg_stride = n_sp * 16;
        g = idx / seg_stride;
        const int64_t local = idx - g * seg_stride;
        r = (int) (local / n_sp);
        sp = local - (int64_t) r * n_sp;
    } else {
        r = (int) (idx & 15);
        const int64_t span_idx = idx >> 4;
        g  = span_idx / n_sp;
        sp = span_idx - g * n_sp;
    }

    const uint16_t h_raw = d0_u16[idx];
    __half h_in;
    memcpy(&h_in, &h_raw, sizeof(uint16_t));
    float v = __half2float(h_in);
    uint16_t h_out = h_raw;
    if (isfinite(v) && v != 0.0f) {
        float nv = v * row_mul[g * 16 + r];
        if (!isfinite(nv)) nv = v;
        if (nv >  65504.0f) nv =  65504.0f;
        if (nv < -65504.0f) nv = -65504.0f;
        __half ho = __float2half_rn(nv);
        memcpy(&h_out, &ho, sizeof(uint16_t));
        if ((h_out & 0x7FFFu) >= 0x7C00u) h_out = (uint16_t) ((h_out & 0x8000u) | 0x7BFFu);
    }

    if (hdr_kind == 4) {
        uint16_t * dst = reinterpret_cast<uint16_t *>(tensor_bytes + (size_t) g * slab_b + tail_off);
        dst[(size_t) r * (size_t) n_sp + (size_t) sp] = h_out;
    } else if (hdr_kind == 3) {
        uint16_t * dst = reinterpret_cast<uint16_t *>(tensor_bytes + (size_t) g * slab_b + tail_off);
        dst[r] = h_out;
    } else if (hdr_kind == 2) {
        uint16_t * dst = reinterpret_cast<uint16_t *>(tensor_bytes + (size_t) g * slab_b + (size_t) sp * blk_b);
        dst[2 * r] = h_out;
    } else {
        const size_t d_off = (hdr_kind == 1 && ((sp & 1) == 0)) ? 1664u : 0u;
        uint16_t * dst = reinterpret_cast<uint16_t *>(tensor_bytes + (size_t) g * slab_b + (size_t) sp * blk_b + d_off);
        dst[r] = h_out;
    }
}

__global__ void amp_patch_v3_scales_f32_kernel(
        uint8_t * __restrict__ tensor_bytes,
        const uint32_t * __restrict__ d0_f32_bits,
        const float * __restrict__ row_mul,
        int64_t n_slabs,
        size_t slab_b,
        size_t tail_off) {
    const int64_t idx = (int64_t) blockIdx.x * (int64_t) blockDim.x + (int64_t) threadIdx.x;
    const int64_t total = n_slabs * 16;
    if (idx >= total) return;

    const int64_t g = idx >> 4;
    const int r = (int) (idx & 15);
    const uint32_t f_raw = d0_f32_bits[idx];
    float v = __uint_as_float(f_raw);
    uint32_t f_out = f_raw;
    if (isfinite(v) && v != 0.0f) {
        float nv = v * row_mul[idx];
        if (!isfinite(nv)) nv = v;
        f_out = __float_as_uint(nv);
    }
    uint32_t * dst = reinterpret_cast<uint32_t *>(tensor_bytes + (size_t) g * slab_b + tail_off);
    dst[r] = f_out;
}

} // namespace

bool amp_yaqa_cuda_patch_v3_scales_ex(
        void * dev_tensor_ptr,
        const void * d0_host,
        const float * row_mul_host,
        int64_t n_slabs,
        int64_t n_sp,
        size_t slab_b,
        size_t blk_b,
        size_t tail_off,
        int hdr_kind) {
    if (!dev_tensor_ptr || !d0_host || !row_mul_host || n_slabs <= 0 || n_sp <= 0) return false;
    if (hdr_kind < 0 || hdr_kind > 5) return false;
    if (hdr_kind <= 2) {
        const size_t header_end = hdr_kind == 1 ? 1696u : (hdr_kind == 2 ? 64u : 32u);
        if (blk_b < header_end || blk_b % 2 != 0 ||
            (uint64_t) n_sp > SIZE_MAX / blk_b || slab_b != (size_t) n_sp * blk_b ||
            (uint64_t) n_slabs > SIZE_MAX / slab_b || n_slabs > (int64_t) INT32_MAX * 16 / n_sp) {
            return false;
        }
    } else if (hdr_kind == 3) {
        if (n_sp != 1 || slab_b < 32u || (slab_b % 2u) != 0 || (tail_off % 2u) != 0 ||
            tail_off > slab_b - 32u || (uint64_t) n_slabs > SIZE_MAX / slab_b ||
            n_slabs > (int64_t) INT32_MAX * 16) {
            return false;
        }
    } else if (hdr_kind == 4) {
        if ((uint64_t) n_sp > SIZE_MAX / 32u) return false;
        const size_t seg_b = (size_t) n_sp * 32u;
        if (slab_b < seg_b || (slab_b % 2u) != 0 || (tail_off % 2u) != 0 ||
            tail_off > slab_b - seg_b || (uint64_t) n_slabs > SIZE_MAX / slab_b ||
            n_slabs > (int64_t) INT32_MAX * 16 / n_sp) {
            return false;
        }
    } else { // hdr_kind == 5
        if (n_sp != 1 || slab_b < 64u || (slab_b % 4u) != 0 || (tail_off % 4u) != 0 ||
            tail_off > slab_b - 64u || (uint64_t) n_slabs > SIZE_MAX / slab_b ||
            n_slabs > (int64_t) INT32_MAX * 16) {
            return false;
        }
    }
    const size_t req_align = (hdr_kind == 5) ? 4u : 2u;
    if ((reinterpret_cast<uintptr_t>(dev_tensor_ptr) % req_align) != 0) return false;
    cudaPointerAttributes attr{};
    int cur_dev = 0;
    if (cudaGetDevice(&cur_dev) != cudaSuccess ||
        cudaPointerGetAttributes(&attr, dev_tensor_ptr) != cudaSuccess ||
        attr.type != cudaMemoryTypeDevice ||
        attr.device != cur_dev) {
        return false;
    }
    auto & s = get_scratch();
    std::lock_guard<std::mutex> lock(s.mu);
    if (!s.ensure_init()) return false;

    const int64_t total = n_slabs * n_sp * 16;
    const size_t d0_bytes = (size_t) total * (hdr_kind == 5 ? sizeof(uint32_t) : sizeof(uint16_t));
    const size_t d0_f32_slots = (d0_bytes + sizeof(float) - 1u) / sizeof(float);
    const size_t mul_slots    = (size_t) (n_slabs * 16);
    if (!s.reserve(s.d_a, s.cap_a, d0_f32_slots) || !s.reserve(s.d_b, s.cap_b, mul_slots)) {
        return false;
    }
    if (cudaMemcpy(s.d_a, d0_host, d0_bytes, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(s.d_b, row_mul_host, mul_slots * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) {
        return false;
    }
    const int threads = 256;
    const int blocks  = (int) ((total + threads - 1) / threads);
    if (hdr_kind == 5) {
        amp_patch_v3_scales_f32_kernel<<<blocks, threads>>>(
            reinterpret_cast<uint8_t *>(dev_tensor_ptr),
            reinterpret_cast<const uint32_t *>(s.d_a),
            s.d_b,
            n_slabs, slab_b, tail_off);
    } else {
        amp_patch_v3_scales_kernel<<<blocks, threads>>>(
            reinterpret_cast<uint8_t *>(dev_tensor_ptr),
            reinterpret_cast<const uint16_t *>(s.d_a),
            s.d_b,
            n_slabs, n_sp, slab_b, blk_b, tail_off, hdr_kind);
    }
    if (cudaGetLastError() != cudaSuccess) return false;
    return cudaDeviceSynchronize() == cudaSuccess;
}

bool amp_yaqa_cuda_patch_v3_scales(
        void * dev_tensor_ptr,
        const uint16_t * d0_u16_host,
        const float * row_mul_host,
        int64_t n_slabs,
        int64_t n_sp,
        size_t slab_b,
        size_t blk_b,
        int hdr_kind) {
    if (hdr_kind < 0 || hdr_kind > 2) return false;
    return amp_yaqa_cuda_patch_v3_scales_ex(
        dev_tensor_ptr, d0_u16_host, row_mul_host,
        n_slabs, n_sp, slab_b, blk_b, /*tail_off=*/0u, hdr_kind);
}

namespace {

enum PtrKind {
    PTR_BAD      = 0,
    PTR_DEV_CUR  = 1,
    PTR_HOST     = 2,
    PTR_DEV_PEER = 3,
};

static PtrKind classify_ptr(const void * ptr) {
    if (!ptr) return PTR_BAD;
    int cur_dev = 0;
    if (cudaGetDevice(&cur_dev) != cudaSuccess) return PTR_BAD;
    cudaPointerAttributes attr{};
    const cudaError_t pe = cudaPointerGetAttributes(&attr, ptr);
    if (pe != cudaSuccess) {
        (void) cudaGetLastError();
        return PTR_HOST;
    }
    if (attr.type == cudaMemoryTypeDevice) {
        return (attr.device == cur_dev) ? PTR_DEV_CUR : PTR_DEV_PEER;
    }
    if (attr.type == cudaMemoryTypeHost || attr.type == cudaMemoryTypeUnregistered) {
        return PTR_HOST;
    }
    return PTR_HOST;
}

__global__ void amp_f32_to_fp16_kernel(const float * __restrict__ src, uint16_t * __restrict__ dst, int64_t n) {
    const int64_t idx = (int64_t) blockIdx.x * (int64_t) blockDim.x + (int64_t) threadIdx.x;
    if (idx >= n) return;
    __half h = __float2half_rn(src[idx]);
    uint16_t u = 0;
    memcpy(&u, &h, sizeof(uint16_t));
    dst[idx] = u;
}

__global__ void amp_fp16_to_f32_kernel(const uint16_t * __restrict__ src, float * __restrict__ dst, int64_t n) {
    const int64_t idx = (int64_t) blockIdx.x * (int64_t) blockDim.x + (int64_t) threadIdx.x;
    if (idx >= n) return;
    __half h;
    uint16_t u = src[idx];
    memcpy(&h, &u, sizeof(uint16_t));
    dst[idx] = __half2float(h);
}

__global__ void amp_bf16_to_f32_kernel(const uint16_t * __restrict__ src, float * __restrict__ dst, int64_t n) {
    const int64_t idx = (int64_t) blockIdx.x * (int64_t) blockDim.x + (int64_t) threadIdx.x;
    if (idx >= n) return;
    uint32_t bits = ((uint32_t) src[idx]) << 16;
    float f = 0.0f;
    memcpy(&f, &bits, sizeof(float));
    dst[idx] = f;
}

// GGML_TYPE_Q8_0: 32 elements per block, 34 bytes = [uint16_t fp16 scale d][int8_t qs[32]]
__global__ void amp_q8_0_to_f32_kernel(const uint8_t * __restrict__ src, float * __restrict__ dst, int64_t n_blocks) {
    const int64_t idx = (int64_t) blockIdx.x * (int64_t) blockDim.x + (int64_t) threadIdx.x;
    const int64_t b = idx >> 5;
    if (b >= n_blocks) return;
    const int j = (int) (idx & 31);
    const uint8_t * blk = src + (size_t) b * 34u;
    uint16_t d_u16 = (uint16_t) blk[0] | ((uint16_t) blk[1] << 8);
    __half dh;
    memcpy(&dh, &d_u16, sizeof(uint16_t));
    const float d = __half2float(dh);
    const int8_t q = (int8_t) blk[2 + j];
    dst[idx] = d * (float) q;
}

// GGML_TYPE_MXFP4: 32 elements per block, 17 bytes = [uint8_t e8m0 scale][uint8_t qs[16]]
// Matches dequantize_mxfp4() in ggml-cuda/dequantize.cuh bit-for-bit:
// elements 0..15 read low nibble, elements 16..31 read high nibble, scaled by 0.5 * e8m0(e).
static __device__ __constant__ const int8_t amp_kvalues_mxfp4[16] = {
    0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12,
};

__global__ void amp_mxfp4_to_f32_kernel(const uint8_t * __restrict__ src, float * __restrict__ dst, int64_t n_blocks) {
    const int64_t idx = (int64_t) blockIdx.x * (int64_t) blockDim.x + (int64_t) threadIdx.x;
    const int64_t b = idx >> 5;
    if (b >= n_blocks) return;
    const int j = (int) (idx & 31);
    const uint8_t * blk = src + (size_t) b * 17u;
    const uint8_t e = blk[0];
    const uint32_t e_bits = (e == 0u) ? 0x00400000u : ((uint32_t) e << 23);
    float d = 0.0f;
    memcpy(&d, &e_bits, sizeof(float));
    const uint8_t packed = blk[1 + (j & 15)];
    const uint8_t nib = (j < 16) ? (packed & 0x0fu) : (packed >> 4);
    dst[idx] = d * (float) amp_kvalues_mxfp4[nib] * 0.5f;
}

__global__ void amp_scale_cols_f32_kernel(float * __restrict__ A, const float * __restrict__ mul, int64_t T, int64_t M) {
    const int64_t idx = (int64_t) blockIdx.x * (int64_t) blockDim.x + (int64_t) threadIdx.x;
    if (idx >= T * M) return;
    const int64_t r = idx % M;
    A[idx] *= mul[r];
}

static __device__ __align__(16) const uint16_t amp_ai65_pair_lut_u16[2048] = AI65NL_PAIR_LUT_U16_INIT;

template <int RB>
static __device__ __forceinline__ void amp_warp_unrot_and_store(
        float (&v)[8], float * __restrict__ dst, int64_t K, int64_t u, int r, int l, int64_t slab_g, bool live) {
#pragma unroll
    for (int h = 1; h < 8; h <<= 1) {
#pragma unroll
        for (int q = 0; q < 8; ++q) {
            if ((q & h) == 0) {
                const float a = v[q], b = v[q + h];
                v[q] = a + b;
                v[q + h] = a - b;
            }
        }
    }
#pragma unroll
    for (int m = 1; m < RB / 8; m <<= 1) {
#pragma unroll
        for (int q = 0; q < 8; ++q) {
            const float o = __shfl_xor_sync(0xffffffffu, v[q], m);
            v[q] = (l & m) ? (o - v[q]) : (v[q] + o);
        }
    }
    if (!live) return;
    constexpr float nrm = RB == 64 ? S4G64_ROT_NORM : (RB == 256 ? 1.0f / 16.0f : 0.08838834764831845f);
    constexpr int span = RB == 64 ? 64 : 128;
    float * out = dst + (slab_g * 16 + r) * K + u * span + (l * 8) % span;
#pragma unroll
    for (int q = 0; q < 8; ++q) {
        const int j = (l * 8 + q) % RB;
        const bool neg = RB == 64 ? ((S4G64_DEFAULT_D64 >> j) & 1u) != 0 : ai4_dev_sign_neg(j);
        out[q] = v[q] * (neg ? -nrm : nrm);
    }
}

// One warp per row and H256 half. The coarse ring wraps at the full 512-weight boundary.
// F_BITS == 3 -> AIT5V_U2_512 (3-bit planar fine, delta=8), F_BITS == 2 -> AIT4V_U2_512 (2-bit planar fine, delta=16).
template <int F_BITS>
static __global__ void __launch_bounds__(512) amp_aitv_to_f32_kernel(
        const uint8_t * __restrict__ src, float * __restrict__ dst, int64_t K) {
    static_assert(F_BITS == 2 || F_BITS == 3, "F_BITS must be 2 or 3");
    constexpr size_t BLK_B   = (F_BITS == 3) ? AIT5V_BLOCK_BYTES    : AIT4V_BLOCK_BYTES;
    constexpr int    FINE_W  = (F_BITS == 3) ? AIT5V_FINE_ROW_WORDS : AIT4V_FINE_ROW_WORDS;
    constexpr int    GRP_W   = (F_BITS == 3) ? 3                    : 2;
    constexpr float  CENTRE  = (F_BITS == 3) ? AIT5V_CENTRE         : AIT4V_CENTRE;
    const int r = threadIdx.x >> 5;
    const int l = threadIdx.x & 31;
    const int64_t u = (int64_t) blockIdx.x * 2 + (l >> 4);
    const uint8_t * blk = src + ((int64_t) blockIdx.y * (K / AIT5V_BLOCK_K) + u / 4) * BLK_B;
    const float d = __half2float(__ushort_as_half(reinterpret_cast<const uint16_t *>(blk)[r]));
    const uint8_t * symbols = blk + AIT5V_SCALE_BYTES + r * AIT5V_STEPS_PER_BLOCK;
    const uint32_t * fine = reinterpret_cast<const uint32_t *>(blk + AIT5V_SCALE_BYTES + AIT5V_COARSE_BYTES) + r * FINE_W;
    constexpr uint32_t k0[4] = { AIT5V_K0_0, AIT5V_K0_1, AIT5V_K0_2, AIT5V_K0_3 };
    constexpr uint32_t k1[4] = { AIT5V_K1_0, AIT5V_K1_1, AIT5V_K1_2, AIT5V_K1_3 };
    float v[8];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int s = (blockIdx.x & 1) * 64 + 2 * l + i;
        const uint32_t state = (uint32_t) symbols[s] | ((uint32_t) symbols[(s - 1) & 127] << 8) |
                               ((uint32_t) symbols[(s - 2) & 127] << 16) | ((uint32_t) symbols[(s - 3) & 127] << 24);
        const uint32_t a = state * k0[s & 3];
        const uint32_t b = state * k1[s & 3];
        const uint32_t c = (a - 15u * ((a >> 4) & 0x0F0F0F0Fu)) + (b - 15u * ((b >> 4) & 0x0F0F0F0Fu));
        const uint32_t * f = fine + (s >> 3) * GRP_W;
        const uint32_t lo = (f[(s >> 2) & 1] >> (2 * (s & 3))) & 0x03030303u;
        uint32_t q;
        if constexpr (F_BITS == 3) {
            const uint32_t hi = (f[2] >> (s & 7)) & 0x01010101u;
            q = c * AIT5V_SC + (lo << 3) + (hi << 5);
        } else {
            q = c * AIT5V_SC + (lo << 4);
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            v[4 * i + j] = d * ((float) ((q >> (8 * j)) & 255u) - CENTRE);
        }
    }
    amp_warp_unrot_and_store<256>(v, dst, K, u, r, l, blockIdx.y, true);
}

static __global__ void __launch_bounds__(512) amp_s4g64_to_f32_kernel(
        const uint8_t * __restrict__ src, float * __restrict__ dst, int64_t K) {
    const int r = threadIdx.x >> 5;
    const int l = threadIdx.x & 31;
    const int64_t nu = K / S4G64_SPAN;
    const int64_t u = (int64_t) blockIdx.x * 4 + (l >> 3);
    float v[8] = {};
    if (u < nu) {
        const uint8_t * unit = src + ((int64_t) blockIdx.y * nu + u) * S4G64_UNIT_BYTES;
        const float d = __half2float(__ushort_as_half(reinterpret_cast<const uint16_t *>(unit)[r]));
        const uint32_t * words = reinterpret_cast<const uint32_t *>(unit + S4G64_SCALE_BYTES);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int k = (l & 7) * 8 + j;
            const int kp = (k & 32) | ((k & 15) << 1) | ((k & 16) >> 4);
            const int plane = 2 * (kp >> 5) + (r >> 3);
            const int lane = (r & 7) * 4 + ((kp >> 3) & 3);
            const int q = (words[32 * plane + lane] >> (4 * (kp & 7))) & 15;
            v[j] = d * (float) (q < 8 ? q : q - 16);
        }
    }
    amp_warp_unrot_and_store<64>(v, dst, K, u, r, l, blockIdx.y, u < nu);
}

static __device__ __forceinline__ uint32_t amp_funnel_r(uint32_t lo, uint32_t hi, uint32_t sh) {
    return (sh == 0u) ? lo : ((lo >> sh) | (hi << (32u - sh)));
}

template <int SPAN, int RB>
static __global__ void __launch_bounds__(512) amp_aif25v3_to_f32_kernel(
        const uint8_t * __restrict__ src, float * __restrict__ dst, int64_t K) {
    constexpr int CHUNKS = SPAN / 128;
    constexpr size_t BLK_B = (SPAN == 256) ? 1312u : 672u;
    const int r = threadIdx.x >> 5;
    const int l = threadIdx.x & 31;
    const int64_t nu = K / 128;
    const int64_t u  = (int64_t) blockIdx.x * 2 + (l >> 4);
    const bool live  = (u < nu);
    float v[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
    if (live) {
        const uint8_t * blk = src + ((int64_t) blockIdx.y * (nu / CHUNKS) + u / CHUNKS) * BLK_B;
        __half dh;
        const uint16_t d_raw = reinterpret_cast<const uint16_t *>(blk)[r];
        memcpy(&dh, &d_raw, sizeof(uint16_t));
        const float d = __half2float(dh);
        if (isfinite(d) && d != 0.0f) {
            const int ch = (int) (u % CHUNKS);
            const uint32_t * rp = reinterpret_cast<const uint32_t *>(blk + 32u + (size_t) ch * 640u + (size_t) r * 40u);
            const int col_g  = (l & 15);
            const int kg     = col_g >> 2;
            const int h      = (col_g >> 1) & 1;
            const int t_base = (col_g & 1) << 1;
#pragma unroll
            for (int pair_off = 0; pair_off < 4; ++pair_off) {
                const int t = t_base + (pair_off >> 1);
                const int q = pair_off & 1;
                const int j = (h << 1) | q;
                const uint32_t sh0 = (t & 1) ? 16u : 0u;
                const int w_base = (t * 5) >> 1;
                const uint32_t wa = rp[w_base];
                const uint32_t wb = rp[w_base + 1];
                const uint32_t wc = rp[w_base + 2];
                const uint32_t wd = rp[(w_base + 3 == 10) ? 0 : (w_base + 3)];
                const uint32_t u0 = amp_funnel_r(wa, wb, sh0);
                const uint32_t u1 = amp_funnel_r(wb, wc, sh0);
                const uint32_t u2 = amp_funnel_r(wc, wd, sh0);
                const uint32_t fw = (kg == 0) ? u0
                                  : (kg == 1) ? amp_funnel_r(u0, u1, 20u)
                                  : (kg == 2) ? amp_funnel_r(u1, u2,  8u)
                                              : amp_funnel_r(u1, u2, 28u);
                const uint32_t state = (fw >> (5 * j)) & 0xFFFFu;
                const uint32_t p  = state * 0x87D8D12Du;
                const uint32_t b3 = (p >> 24) & 0xFFu;
                const uint32_t b2 = (p >> 16) & 0xFFu;
                const uint32_t b1 = (p >>  8) & 0xFFu;
                const int lvl0 = (int) ((b3 & 15u) + (b3 >> 4) + (b1 & 15u));
                const int lvl1 = (int) ((b2 & 15u) + (b2 >> 4) + (b1 >> 4));
                v[pair_off * 2 + 0] = d * ((float) lvl0 - 22.5f);
                v[pair_off * 2 + 1] = d * ((float) lvl1 - 22.5f);
            }
        }
    }
    amp_warp_unrot_and_store<RB>(v, dst, K, u, r, l, (int64_t) blockIdx.y, live);
}

template <int SPAN, int RB>
static __global__ void __launch_bounds__(512) amp_aif35v3_to_f32_kernel(
        const uint8_t * __restrict__ src, float * __restrict__ dst, int64_t K) {
    constexpr int CHUNKS = SPAN / 128;
    constexpr size_t BLK_B = (SPAN == 256) ? (size_t) AIF35_V3_SPAN256_BYTES : (size_t) AIF35_V3_SPAN128_BYTES;
    const int r = threadIdx.x >> 5;
    const int l = threadIdx.x & 31;
    const int64_t nu = K / 128;
    const int64_t u  = (int64_t) blockIdx.x * 2 + (l >> 4);
    const bool live  = (u < nu);
    float v[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
    if (live) {
        const uint8_t * blk = src + ((int64_t) blockIdx.y * (nu / CHUNKS) + u / CHUNKS) * BLK_B;
        __half dh;
        const uint16_t d_raw = reinterpret_cast<const uint16_t *>(blk)[r];
        memcpy(&dh, &d_raw, sizeof(uint16_t));
        const float d = __half2float(dh);
        if (isfinite(d) && d != 0.0f) {
            const int ch = (int) (u % CHUNKS);
            const uint32_t * rp = reinterpret_cast<const uint32_t *>(blk + 32u + (size_t) ch * 896u + (size_t) r * 56u);
            const int col_g  = (l & 15);
            const int kg     = col_g >> 2;
            const int h      = (col_g >> 1) & 1;
            const int t_base = (col_g & 1) << 1;
            const int kh     = (kg << 1) | h;
#pragma unroll
            for (int pair_off = 0; pair_off < 4; ++pair_off) {
                const int t = t_base + (pair_off >> 1);
                const int q = pair_off & 1;
                const uint32_t sh0 = (t & 1) ? 16u : 0u;
                const int w_base   = (t * 7) >> 1;
                const uint32_t wa  = rp[w_base];
                const uint32_t wb  = rp[w_base + 1];
                const uint32_t wc  = rp[w_base + 2];
                const uint32_t wd  = rp[w_base + 3];
                const uint32_t we  = rp[(w_base + 4 >= 14) ? (w_base + 4 - 14) : (w_base + 4)];
                const uint32_t u0  = amp_funnel_r(wa, wb, sh0);
                const uint32_t u1  = amp_funnel_r(wb, wc, sh0);
                const uint32_t u2  = amp_funnel_r(wc, wd, sh0);
                const uint32_t u3  = amp_funnel_r(wd, we, sh0);
                uint32_t fw;
                switch (kh) {
                    case 0: fw = u0; break;
                    case 1: fw = amp_funnel_r(u0, u1, 14u); break;
                    case 2: fw = amp_funnel_r(u0, u1, 28u); break;
                    case 3: fw = amp_funnel_r(u1, u2, 10u); break;
                    case 4: fw = amp_funnel_r(u1, u2, 24u); break;
                    case 5: fw = amp_funnel_r(u2, u3,  6u); break;
                    case 6: fw = amp_funnel_r(u2, u3, 20u); break;
                    default: fw = u3 >> 2u; break;
                }
                const uint32_t state = (fw >> (7 * q)) & 0xFFFFu;
                const uint32_t p0    = state * AIF35_V3_IH4_MUL_A;
                const uint32_t p1    = state * AIF35_V3_IH4_MUL_B;
                const int lvl0 = (int) (((p0 >> 28) & 15u) + ((p0 >> 24) & 15u) + ((p0 >> 20) & 15u) + ((p0 >> 16) & 15u));
                const int lvl1 = (int) (((p1 >> 28) & 15u) + ((p1 >> 24) & 15u) + ((p1 >> 20) & 15u) + ((p1 >> 16) & 15u));
                v[pair_off * 2 + 0] = d * ((float) lvl0 - AIF35_V3_IH4_BIAS);
                v[pair_off * 2 + 1] = d * ((float) lvl1 - AIF35_V3_IH4_BIAS);
            }
        }
    }
    amp_warp_unrot_and_store<RB>(v, dst, K, u, r, l, (int64_t) blockIdx.y, live);
}

template <int RB>
static __global__ void __launch_bounds__(512) amp_ai65nl_to_f32_kernel(
        const uint8_t * __restrict__ src, float * __restrict__ dst, int64_t K) {
    constexpr size_t UNIT_BYTES = 1696u;
    const int r = threadIdx.x >> 5;
    const int l = threadIdx.x & 31;
    const int64_t nu = K / 128;
    const int64_t u  = (int64_t) blockIdx.x * 2 + (l >> 4);
    const bool live  = (u < nu);
    float v[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
    if (live) {
        const uint8_t * unit = src + ((int64_t) blockIdx.y * nu + u) * UNIT_BYTES;
        const size_t d_off = (u & 1) ? 0u : 1664u;
        const size_t w_off = (u & 1) ? 32u : 0u;
        __half dh;
        const uint16_t d_raw = reinterpret_cast<const uint16_t *>(unit + d_off)[r];
        memcpy(&dh, &d_raw, sizeof(uint16_t));
        const float d = __half2float(dh);
        if (isfinite(d) && d != 0.0f) {
            const int col_grp = (l & 15);
            const int h       = col_grp >> 3;
            const int p_base  = (col_grp & 7) * 4;
            const uint32_t * words_hr = reinterpret_cast<const uint32_t *>(unit + w_off) + h * (13 * 16) + r;
#pragma unroll
            for (int pair_off = 0; pair_off < 4; ++pair_off) {
                const int p   = p_base + pair_off;
                const int bit = p * 13;
                const int wi  = bit >> 5;
                const int bo  = bit & 31;
                const uint32_t w0 = words_hr[wi * 16];
                uint32_t code;
                if (bo <= 19) {
                    code = (w0 >> bo) & 0x1FFFu;
                } else {
                    const uint32_t w1 = words_hr[(wi + 1) * 16];
                    code = ((w0 >> bo) | (w1 << (32 - bo))) & 0x1FFFu;
                }
                const uint16_t lut = __ldg(amp_ai65_pair_lut_u16 + (code & 0x7FFu));
                const int m0 = (int) (lut & 0xFFu);
                const int m1 = (int) (lut >> 8);
                const int s0 = (code & (1u << 11)) ? -1 : 1;
                const int s1 = (code & (1u << 12)) ? -1 : 1;
                v[pair_off * 2 + 0] = d * (float) (s0 * m0);
                v[pair_off * 2 + 1] = d * (float) (s1 * m1);
            }
        }
    }
    amp_warp_unrot_and_store<RB>(v, dst, K, u, r, l, (int64_t) blockIdx.y, live);
}

template <int RB>
static __global__ void __launch_bounds__(512) amp_ai8h_to_f32_kernel(
        const uint8_t * __restrict__ src, float * __restrict__ dst, int64_t K) {
    constexpr size_t UNIT_BYTES = 2112u;
    const int r = threadIdx.x >> 5;
    const int l = threadIdx.x & 31;
    const int64_t nu = K / 128;
    const int64_t u  = (int64_t) blockIdx.x * 2 + (l >> 4);
    const bool live  = (u < nu);
    float v[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
    if (live) {
        const uint8_t * unit = src + ((int64_t) blockIdx.y * nu + u) * UNIT_BYTES;
        const uint32_t ds_r = reinterpret_cast<const uint32_t *>(unit)[r];
        __half dh;
        const uint16_t d_raw = (uint16_t) (ds_r & 0xFFFFu);
        memcpy(&dh, &d_raw, sizeof(uint16_t));
        const float d_top = __half2float(dh);
        if (isfinite(d_top) && d_top != 0.0f) {
            const int k16 = (l & 15) >> 1;
            const int j   = k16 >> 1;
            const float m_j = (float) (((ds_r >> (16 + 4 * j)) & 0xFu) + 1u) * 0.0625f;
            const float d_sub = d_top * m_j;
            const int8_t * qp = reinterpret_cast<const int8_t *>(unit + 64u + ((k16 * 16 + r) * 16 + ((l & 1) << 3)));
#pragma unroll
            for (int q = 0; q < 8; ++q) {
                v[q] = d_sub * (float) qp[q];
            }
        }
    }
    amp_warp_unrot_and_store<RB>(v, dst, K, u, r, l, (int64_t) blockIdx.y, live);
}

// GPU dequant + H256 inverse rotation kernels for all 5 Vernier formats (16 warps/slab, 0 register spills).
static __global__ void __launch_bounds__(512) amp_ait175v_to_f32_kernel(
        const uint8_t * __restrict__ src, float * __restrict__ dst, int64_t K) {
    const int r = threadIdx.x >> 5;
    const int l = threadIdx.x & 31;
    const int64_t b256 = (int64_t) blockIdx.x;
    const int64_t u = b256 * 2 + (l >> 4);
    const int64_t n_blk = K / 256;
    const size_t pay_b  = (size_t) n_blk * AIT175V_BLOCK_BYTES;
    const size_t slab_b = pay_b + AITVL_SLAB_ROWS * AIT175V_ROW_META_B;
    const uint8_t * slab = src + (size_t) blockIdx.y * slab_b;
    const uint8_t * bp   = slab + (size_t) b256 * AIT175V_BLOCK_BYTES;
    const uint32_t * cw  = reinterpret_cast<const uint32_t *>(bp);
    const uint32_t * fw  = reinterpret_cast<const uint32_t *>(bp + AIT175V_COARSE_BYTES);
    const uint32_t nxt   = (b256 + 1 < n_blk)
        ? reinterpret_cast<const uint32_t *>(bp + AIT175V_BLOCK_BYTES)[r]
        : reinterpret_cast<const uint32_t *>(slab + pay_b)[r];
    const float d = __half2float(__ushort_as_half(reinterpret_cast<const uint16_t *>(slab + pay_b + AITVL_SLAB_ROWS * 4u)[r]));
    float v[8];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int s = l * 2 + i;
        const int bit = s * 3, wi = bit >> 5, sh = bit & 31;
        const uint32_t lo = cw[wi * AITVL_SLAB_ROWS + r];
        const uint32_t hi = (wi + 1 < 6) ? cw[(wi + 1) * AITVL_SLAB_ROWS + r] : nxt;
        const uint32_t st = ((sh == 0) ? lo : ((lo >> sh) | (hi << (32 - sh)))) & AIT175V_MASK;
        const uint32_t a  = st * AIT175V_K0;
        const uint32_t c4 = (a - 15u * ((a >> 4) & 0x0F0F0F0Fu)) + (__umulhi(a, AIT175V_K1) & 0x0F0F0F0Fu);
        const uint32_t f4 = (fw[(s >> 3) * AITVL_SLAB_ROWS + r] >> (s & 7)) & 0x01010101u;
        const uint32_t q4 = c4 + f4 * AIT175V_DELTA;
#pragma unroll
        for (int j = 0; j < 4; ++j) v[4 * i + j] = d * ((float) ((q4 >> (8 * j)) & 0xFFu) - AIT175V_CENTRE);
    }
    amp_warp_unrot_and_store<256>(v, dst, K, u, r, l, blockIdx.y, true);
}

static __global__ void __launch_bounds__(512) amp_ait2v_to_f32_kernel(
        const uint8_t * __restrict__ src, float * __restrict__ dst, int64_t K) {
    const int r = threadIdx.x >> 5;
    const int l = threadIdx.x & 31;
    const int64_t b256 = (int64_t) blockIdx.x;
    const int64_t u = b256 * 2 + (l >> 4);
    const int64_t n_steps = K / 4;
    const size_t pay_b  = (size_t) AITVL_SLAB_ROWS * (size_t) n_steps;
    const size_t slab_b = pay_b + 96u;
    const uint8_t * slab = src + (size_t) blockIdx.y * slab_b;
    const uint8_t * wr   = slab + (size_t) r * (size_t) n_steps;
    const uint32_t tl    = reinterpret_cast<const uint32_t *>(slab + pay_b)[r];
    const float d = __half2float(__ushort_as_half(reinterpret_cast<const uint16_t *>(slab + pay_b + AITVL_SLAB_ROWS * 4u)[r]));
    float v[8];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int64_t s = b256 * 64 + l * 2 + i;
        const uint32_t b0 = wr[s];
        const uint32_t b1 = (s + 1 < n_steps) ? wr[s + 1] : ((tl >> (8 * (s + 1 - n_steps))) & 0xFFu);
        const uint32_t b2 = (s + 2 < n_steps) ? wr[s + 2] : ((tl >> (8 * (s + 2 - n_steps))) & 0xFFu);
        const uint32_t b3 = (s + 3 < n_steps) ? wr[s + 3] : ((tl >> (8 * (s + 3 - n_steps))) & 0xFFu);
        const uint32_t st = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
        const uint32_t a  = st * AIT2V_K0;
        const uint32_t rt = __funnelshift_r(a, a, 16);
        const uint32_t b  = rt * AIT2V_K1;
        const uint32_t q  = (a - 15u * ((a >> 4) & 0x0F0F0F0Fu)) + (b - 15u * ((b >> 4) & 0x0F0F0F0Fu));
#pragma unroll
        for (int j = 0; j < 4; ++j) v[4 * i + j] = d * ((float) ((q >> (8 * j)) & 0xFFu) - AIT2V_CENTRE);
    }
    amp_warp_unrot_and_store<256>(v, dst, K, u, r, l, blockIdx.y, true);
}

template <int RING_K>
static __global__ void __launch_bounds__(512) amp_ait25v_to_f32_kernel(
        const uint8_t * __restrict__ src, float * __restrict__ dst, int64_t K) {
    constexpr int STEPS = RING_K / 2;
    constexpr int WORDS = (RING_K == 512) ? 40 : 20;
    constexpr int NBITS = STEPS * 5;
    const int r = threadIdx.x >> 5;
    const int l = threadIdx.x & 31;
    const int64_t b256 = (int64_t) blockIdx.x;
    const int64_t u = b256 * 2 + (l >> 4);
    const int64_t n_blk = K / RING_K;
    const int n_seg = (int) ((K + AIT25V_K_SEG - 1) / AIT25V_K_SEG);
    const size_t pay_b  = (size_t) n_blk * (size_t) WORDS * 64u;
    const size_t slab_b = pay_b + (size_t) 32u * (size_t) n_seg;
    const uint8_t * slab = src + (size_t) blockIdx.y * slab_b;
    const int64_t blk = (RING_K == 512) ? (b256 >> 1) : b256;
    const int st_off  = (RING_K == 512) ? ((int) (b256 & 1) * 128) : 0;
    const int seg     = (int) ((blk * RING_K) / AIT25V_K_SEG);
    const uint32_t * wb = reinterpret_cast<const uint32_t *>(slab) + (size_t) blk * (size_t) (WORDS * AITVL_SLAB_ROWS);
    const float d = __half2float(__ushort_as_half(reinterpret_cast<const uint16_t *>(slab + pay_b)[(size_t) r * (size_t) n_seg + (size_t) seg]));
    float v[8];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int st = st_off + l * 4 + i;
        const int start = (st * 5 - (AIT25V_L_BITS - 5) + NBITS) % NBITS;
        const int wi = start >> 5, sh = start & 31;
        const uint32_t lo = wb[wi * AITVL_SLAB_ROWS + r];
        const uint32_t hi = wb[((wi + 1 == WORDS) ? 0 : (wi + 1)) * AITVL_SLAB_ROWS + r];
        const uint32_t sL = ((sh == 0) ? lo : ((lo >> sh) | (hi << (32 - sh)))) & AIT25V_MASK;
        const uint32_t p  = sL * AIT25V_K_MULT;
        const uint32_t sr = p - 15u * ((p >> 4) & 0x0F0F0F0Fu);
        v[2 * i + 0] = d * ((float) ((int) (sr & 0xFFu) + (int) ((sr >> 8) & 0xFFu)) - AIT25V_CENTRE);
        v[2 * i + 1] = d * ((float) ((int) ((sr >> 16) & 0xFFu) + (int) (sr >> 24)) - AIT25V_CENTRE);
    }
    amp_warp_unrot_and_store<256>(v, dst, K, u, r, l, blockIdx.y, true);
}

template <int RING_K>
static __global__ void __launch_bounds__(512) amp_ait3v_to_f32_kernel(
        const uint8_t * __restrict__ src, float * __restrict__ dst, int64_t K) {
    constexpr int N_STEPS  = RING_K / 4;
    constexpr int MASK_S   = N_STEPS - 1;
    constexpr int CW_WORDS = RING_K / 16;
    constexpr int FW_WORDS = RING_K / 32;
    constexpr int CW_BYTES = AITVL_SLAB_ROWS * CW_WORDS * 4;
    constexpr int BLK_B    = (RING_K / 256) * 1536;
    constexpr uint32_t k0[4] = { AIT3V_K0_0, AIT3V_K0_1, AIT3V_K0_2, AIT3V_K0_3 };
    constexpr uint32_t k1[4] = { AIT3V_K1_0, AIT3V_K1_1, AIT3V_K1_2, AIT3V_K1_3 };
    const int r = threadIdx.x >> 5;
    const int l = threadIdx.x & 31;
    const int64_t b256 = (int64_t) blockIdx.x;
    const int64_t u = b256 * 2 + (l >> 4);
    const int64_t n_blk = K / RING_K;
    const size_t pay_b  = (size_t) n_blk * (size_t) BLK_B;
    const uint8_t * slab = src + (size_t) blockIdx.y * (pay_b + 32u);
    const int64_t blk = (RING_K == 512) ? (b256 >> 1) : b256;
    const int st_off  = (RING_K == 512) ? ((int) (b256 & 1) * 64) : 0;
    const uint8_t * bp  = slab + (size_t) blk * (size_t) BLK_B;
    const uint8_t * sb  = bp + (size_t) r * (size_t) CW_WORDS * 4u;
    const uint32_t * fw = reinterpret_cast<const uint32_t *>(bp + CW_BYTES) + (size_t) r * (size_t) FW_WORDS;
    const float d = __half2float(__ushort_as_half(reinterpret_cast<const uint16_t *>(slab + pay_b)[r]));
    float v[8];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int s = st_off + l * 2 + i;
        const uint32_t st = ((uint32_t) sb[(s - 3) & MASK_S] << 24)
                          | ((uint32_t) sb[(s - 2) & MASK_S] << 16)
                          | ((uint32_t) sb[(s - 1) & MASK_S] << 8)
                          |  (uint32_t) sb[s];
        const int ph = s & 3;
        const uint32_t a  = st * k0[ph];
        const uint32_t b  = st * k1[ph];
        const uint32_t c4 = (a - 15u * ((a >> 4) & 0x0F0F0F0Fu)) + (b - 15u * ((b >> 4) & 0x0F0F0F0Fu));
        const uint32_t f4 = (fw[s >> 3] >> (s & 7)) & 0x01010101u;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t ci = (c4 >> (8 * j)) & 0xFFu;
            const uint32_t fi = (f4 >> (8 * j)) & 0x01u;
            v[4 * i + j] = d * ((float) (AIT3V_SC * ci + AIT3V_DELTA * fi) - AIT3V_CENTRE);
        }
    }
    amp_warp_unrot_and_store<256>(v, dst, K, u, r, l, blockIdx.y, true);
}

template <int RING_K>
static __global__ void __launch_bounds__(512) amp_ait35v_to_f32_kernel(
        const uint8_t * __restrict__ src, float * __restrict__ dst, int64_t K) {
    constexpr int N_PAIRS   = RING_K / 2;
    constexpr int ROW_WORDS = (RING_K == 512) ? 56 : 28;
    constexpr int ROW_BYTES = ROW_WORDS * 4;
    constexpr int BLK_B     = AITVL_SLAB_ROWS * ROW_BYTES;
    constexpr uint32_t ka[4] = { AIT35V_KA_0, AIT35V_KA_1, AIT35V_KA_2, AIT35V_KA_3 };
    constexpr uint32_t kb[4] = { AIT35V_KB_0, AIT35V_KB_1, AIT35V_KB_2, AIT35V_KB_3 };
    const int r = threadIdx.x >> 5;
    const int l = threadIdx.x & 31;
    const int64_t b256 = (int64_t) blockIdx.x;
    const int64_t u = b256 * 2 + (l >> 4);
    const int64_t n_blk = K / RING_K;
    const size_t pay_b  = (size_t) n_blk * (size_t) BLK_B;
    const uint8_t * slab = src + (size_t) blockIdx.y * (pay_b + 64u);
    const int64_t blk = (RING_K == 512) ? (b256 >> 1) : b256;
    const int p_off   = (RING_K == 512) ? ((int) (b256 & 1) * 128) : 0;
    const uint32_t * rw = reinterpret_cast<const uint32_t *>(slab + (size_t) blk * (size_t) BLK_B + (size_t) r * (size_t) ROW_BYTES);
    const float d = reinterpret_cast<const float *>(slab + pay_b)[r];
    float v[8];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int p = p_off + l * 4 + i;
        const int bit = p * 7, wi = bit >> 5, sh = bit & 31;
        const uint32_t lo = rw[wi];
        const uint32_t hi = rw[(wi + 1 == ROW_WORDS) ? 0 : (wi + 1)];
        const uint32_t s  = ((sh == 0) ? lo : ((lo >> sh) | (hi << (32 - sh)))) & AIT35V_MASK;
        const int ph = ((N_PAIRS - 1) - p) & 3;
        const uint32_t a = s * ka[ph];
        const uint32_t b = s * kb[ph];
        const uint32_t q = (a - 15u * ((a >> 4) & 0x0F0F0F0Fu)) + (b - 15u * ((b >> 4) & 0x0F0F0F0Fu));
        v[2 * i + 0] = d * ((float) ((q >> 16) & 0xFFu) - AIT35V_CENTRE);
        v[2 * i + 1] = d * ((float) ((q >> 24) & 0xFFu) - AIT35V_CENTRE);
    }
    amp_warp_unrot_and_store<256>(v, dst, K, u, r, l, blockIdx.y, true);
}

// GPU dequant + H256 inverse rotation for v2 IH4_ALT SOA-16 Vernier codecs (AIT25V2 / AIT3V2 / AIT35V2).
template <int RING_K, int BITS_PER_PAIR, uint32_t STATE_MASK, uint32_t K_MULT, bool FP16_SCALE>
static __global__ void __launch_bounds__(512) amp_aitvl_v2_to_f32_kernel(
        const uint8_t * __restrict__ src, float * __restrict__ dst, int64_t K) {
    static_assert(RING_K == 256 || RING_K == 512, "RING_K must be 256 or 512");
    static_assert(AIT25V2_CENTRE == 30.0f && AIT3V2_CENTRE == 30.0f && AIT35V2_CENTRE == 30.0f,
                  "IH4_ALT centre must be 30.0f");
    constexpr int WORDS   = (RING_K == 512) ? (BITS_PER_PAIR * 8) : (BITS_PER_PAIR * 4);
    constexpr int BLK_B   = AITVL_SLAB_ROWS * WORDS * 4;
    constexpr size_t SC_B = FP16_SCALE ? 32u : 64u;
    const int r = threadIdx.x >> 5;
    const int l = threadIdx.x & 31;
    const int64_t b256  = (int64_t) blockIdx.x;
    const int64_t u     = b256 * 2 + (l >> 4);
    const int64_t n_blk = K / RING_K;
    const size_t pay_b  = (size_t) n_blk * (size_t) BLK_B;
    const uint8_t * slab = src + (size_t) blockIdx.y * (pay_b + SC_B);
    const int64_t blk   = (RING_K == 512) ? (b256 >> 1) : b256;
    const int p_off     = (RING_K == 512) ? ((int) (b256 & 1) * 128) : 0;
    const uint32_t * bw_soa = reinterpret_cast<const uint32_t *>(slab + (size_t) blk * (size_t) BLK_B);
    const float d = FP16_SCALE
        ? __half2float(__ushort_as_half(reinterpret_cast<const uint16_t *>(slab + pay_b)[r]))
        : reinterpret_cast<const float *>(slab + pay_b)[r];
    float v[8];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int p   = p_off + l * 4 + i;
        const int bit = p * BITS_PER_PAIR;
        const int wi  = bit >> 5;
        const int sh  = bit & 31;
        const uint32_t lo = bw_soa[wi * AITVL_SLAB_ROWS + r];
        const uint32_t hi = bw_soa[((wi + 1 == WORDS) ? 0 : (wi + 1)) * AITVL_SLAB_ROWS + r];
        const uint32_t s  = __funnelshift_r(lo, hi, (uint32_t) sh) & STATE_MASK;
        const uint32_t pr = s * K_MULT;
        const uint32_t dm = pr - 15u * ((pr >> 4) & 0x0F0F0F0Fu);
        const float q0 = (float) ((dm & 0xFFu) + ((dm >> 16) & 0xFFu));
        const float q1 = (float) (((dm >> 8) & 0xFFu) + (dm >> 24));
        v[2 * i + 0] = d * (q0 - 30.0f);
        v[2 * i + 1] = d * (q1 - 30.0f);
    }
    amp_warp_unrot_and_store<256>(v, dst, K, u, r, l, blockIdx.y, true);
}

static bool launch_gpu_dequant_rows_to_f32(
        int ggml_type_id,
        const void * dev_w_ptr,
        int64_t row_start,
        int64_t n_rows,
        int64_t K,
        float * d_out,
        cudaStream_t stream = nullptr) {
    const ggml_type wt = (ggml_type) ggml_type_id;
    const int64_t nel = n_rows * K;
    const int threads = 256;
    const int blocks  = (int) ((nel + threads - 1) / threads);
    if (ggml_type_id == GGML_TYPE_F32) {
        const float * src = reinterpret_cast<const float *>(dev_w_ptr) + (size_t) row_start * (size_t) K;
        return cudaMemcpyAsync(d_out, src, (size_t) nel * sizeof(float), cudaMemcpyDeviceToDevice, stream) == cudaSuccess;
    }
    if (ggml_type_id == GGML_TYPE_F16) {
        const uint16_t * src = reinterpret_cast<const uint16_t *>(dev_w_ptr) + (size_t) row_start * (size_t) K;
        amp_fp16_to_f32_kernel<<<blocks, threads, 0, stream>>>(src, d_out, nel);
        return cudaGetLastError() == cudaSuccess;
    }
    if (ggml_type_id == GGML_TYPE_BF16) {
        const uint16_t * src = reinterpret_cast<const uint16_t *>(dev_w_ptr) + (size_t) row_start * (size_t) K;
        amp_bf16_to_f32_kernel<<<blocks, threads, 0, stream>>>(src, d_out, nel);
        return cudaGetLastError() == cudaSuccess;
    }
    if (ggml_type_id == GGML_TYPE_Q8_0) {
        if ((K % 32) != 0) return false;
        const int64_t row_blks = K / 32;
        const uint8_t * src = reinterpret_cast<const uint8_t *>(dev_w_ptr) + (size_t) row_start * (size_t) row_blks * 34u;
        amp_q8_0_to_f32_kernel<<<blocks, threads, 0, stream>>>(src, d_out, n_rows * row_blks);
        return cudaGetLastError() == cudaSuccess;
    }
    if (ggml_type_id == GGML_TYPE_MXFP4) {
        if ((K % 32) != 0) return false;
        const int64_t row_blks = K / 32;
        const uint8_t * src = reinterpret_cast<const uint8_t *>(dev_w_ptr) + (size_t) row_start * (size_t) row_blks * 17u;
        amp_mxfp4_to_f32_kernel<<<blocks, threads, 0, stream>>>(src, d_out, n_rows * row_blks);
        return cudaGetLastError() == cudaSuccess;
    }
    if (ai4_v3_is_slab16_decode_type(wt) || wt == GGML_TYPE_S4G64 || ggml_is_aitvl(wt)) {
        if (row_start < 0 || n_rows <= 0 || K <= 0 || (row_start % 16) != 0 || (n_rows % 16) != 0) return false;
        if (amp_exact_tensor_nbytes(wt, K, n_rows, 1) == 0) return false;
        const size_t slab_b = amp_exact_tensor_nbytes(wt, K, 16, 1);
        if (slab_b == 0) return false;
        const uint8_t * src_base = reinterpret_cast<const uint8_t *>(dev_w_ptr) + (size_t) (row_start / 16) * slab_b;
        const int64_t total_slabs = n_rows / 16;
        constexpr int64_t kMaxSlabsPerLaunch = 32768;
        const unsigned gx = (unsigned) ((K + 255) / 256);
        for (int64_t g0 = 0; g0 < total_slabs; g0 += kMaxSlabsPerLaunch) {
            const int64_t ng = std::min<int64_t>(kMaxSlabsPerLaunch, total_slabs - g0);
            const uint8_t * src_g = src_base + (size_t) g0 * slab_b;
            float * dst_g = d_out + (size_t) g0 * 16u * (size_t) K;
            if (wt == GGML_TYPE_AIT5V_U2_512) {
                amp_aitv_to_f32_kernel<3><<<dim3(gx, (unsigned) ng), 512, 0, stream>>>(src_g, dst_g, K);
            } else if (wt == GGML_TYPE_AIT4V_U2_512) {
                amp_aitv_to_f32_kernel<2><<<dim3(gx, (unsigned) ng), 512, 0, stream>>>(src_g, dst_g, K);
            } else if (wt == GGML_TYPE_S4G64) {
                amp_s4g64_to_f32_kernel<<<dim3(gx, (unsigned) ng), 512, 0, stream>>>(src_g, dst_g, K);
            } else if (ai4_v3_is_aitk_decode_type(wt)) {
                const int rate = ggml_ai4_rate(wt);
                const uint32_t C = (wt == GGML_TYPE_AIT2P_U) ? 0u : ggml_ai4_trellis_mul(wt);
                const int row_chunks = ggml_ai4v2_chunks(wt);
                if (!aik_reconstruct_rate<float>(rate, src_g, dst_g, K, ng * 16, /*unrot=*/true, stream, C, row_chunks)) {
                    return false;
                }
            } else if (ggml_is_aif25_v3(wt)) {
                const dim3 grid(gx, (unsigned) ng);
                if (wt == GGML_TYPE_AIF25_V3) {
                    if ((K % 256) != 0) return false;
                    amp_aif25v3_to_f32_kernel<256, 256><<<grid, 512, 0, stream>>>(src_g, dst_g, K);
                } else {
                    amp_aif25v3_to_f32_kernel<128, 128><<<grid, 512, 0, stream>>>(src_g, dst_g, K);
                }
            } else if (ggml_is_aif35_v3(wt)) {
                const dim3 grid(gx, (unsigned) ng);
                if (wt == GGML_TYPE_AIF35_V3) {
                    if ((K % 256) != 0) return false;
                    amp_aif35v3_to_f32_kernel<256, 256><<<grid, 512, 0, stream>>>(src_g, dst_g, K);
                } else {
                    amp_aif35v3_to_f32_kernel<128, 128><<<grid, 512, 0, stream>>>(src_g, dst_g, K);
                }
            } else if (wt == GGML_TYPE_AI65NL) {
                const dim3 grid(gx, (unsigned) ng);
                if ((K % 256) == 0) amp_ai65nl_to_f32_kernel<256><<<grid, 512, 0, stream>>>(src_g, dst_g, K);
                else                amp_ai65nl_to_f32_kernel<128><<<grid, 512, 0, stream>>>(src_g, dst_g, K);
            } else if (wt == GGML_TYPE_AI8H) {
                const dim3 grid(gx, (unsigned) ng);
                if ((K % 256) == 0) amp_ai8h_to_f32_kernel<256><<<grid, 512, 0, stream>>>(src_g, dst_g, K);
                else                amp_ai8h_to_f32_kernel<128><<<grid, 512, 0, stream>>>(src_g, dst_g, K);
            } else if (ggml_is_aitvl(wt)) {
                if ((K % 256) != 0) return false;
                const dim3 grid((unsigned) (K / 256), (unsigned) ng);
                const bool r512 = (K % 512) == 0;
                if (wt == GGML_TYPE_AIT175V)     amp_ait175v_to_f32_kernel<<<grid, 512, 0, stream>>>(src_g, dst_g, K);
                else if (wt == GGML_TYPE_AIT2V)  amp_ait2v_to_f32_kernel<<<grid, 512, 0, stream>>>(src_g, dst_g, K);
                else if (wt == GGML_TYPE_AIT25V) { if (r512) amp_ait25v_to_f32_kernel<512><<<grid, 512, 0, stream>>>(src_g, dst_g, K); else amp_ait25v_to_f32_kernel<256><<<grid, 512, 0, stream>>>(src_g, dst_g, K); }
                else if (wt == GGML_TYPE_AIT3V)  { if (r512) amp_ait3v_to_f32_kernel<512><<<grid, 512, 0, stream>>>(src_g, dst_g, K);  else amp_ait3v_to_f32_kernel<256><<<grid, 512, 0, stream>>>(src_g, dst_g, K); }
                else if (wt == GGML_TYPE_AIT35V) { if (r512) amp_ait35v_to_f32_kernel<512><<<grid, 512, 0, stream>>>(src_g, dst_g, K); else amp_ait35v_to_f32_kernel<256><<<grid, 512, 0, stream>>>(src_g, dst_g, K); }
                else if (wt == GGML_TYPE_AIT25V2) {
                    if (r512) amp_aitvl_v2_to_f32_kernel<512, 5, AIT25V2_MASK, AIT25V2_K_MULT, false><<<grid, 512, 0, stream>>>(src_g, dst_g, K);
                    else      amp_aitvl_v2_to_f32_kernel<256, 5, AIT25V2_MASK, AIT25V2_K_MULT, false><<<grid, 512, 0, stream>>>(src_g, dst_g, K);
                } else if (wt == GGML_TYPE_AIT3V2) {
                    if (r512) amp_aitvl_v2_to_f32_kernel<512, 6, AIT3V2_MASK, AIT3V2_K_MULT, true><<<grid, 512, 0, stream>>>(src_g, dst_g, K);
                    else      amp_aitvl_v2_to_f32_kernel<256, 6, AIT3V2_MASK, AIT3V2_K_MULT, true><<<grid, 512, 0, stream>>>(src_g, dst_g, K);
                } else if (wt == GGML_TYPE_AIT35V2) {
                    if (r512) amp_aitvl_v2_to_f32_kernel<512, 7, AIT35V2_MASK, AIT35V2_K_MULT, false><<<grid, 512, 0, stream>>>(src_g, dst_g, K);
                    else      amp_aitvl_v2_to_f32_kernel<256, 7, AIT35V2_MASK, AIT35V2_K_MULT, false><<<grid, 512, 0, stream>>>(src_g, dst_g, K);
                }
                else return false;
            } else {
                return false;
            }
            if (cudaGetLastError() != cudaSuccess) return false;
        }
        return true;
    }
    return false;
}

// EXTREV-MTOKLOSS: scale row t of the logit gradient by w[t] (w == 0 writes exact zeros).
__global__ void amp_tmask_row_scale_kernel(float * gz, int32_t V, const float * w) {
    const int32_t t = blockIdx.x;
    const float wt = w[t];
    float * row = gz + (size_t) t * (size_t) V;
    for (int32_t v = threadIdx.x; v < V; v += blockDim.x) {
        row[v] = (wt == 0.0f) ? 0.0f : row[v] * wt;
    }
}

// 1 - q_in can round to zero even in FP64. A tiled support mask keeps the explicit sum linear in vocabulary size.
static __device__ double amp_kl_tail_mass(
        double q_in, bool need, const float * z, int32_t n_vocab, double inv_temp, double lse,
        const int32_t * ids, int32_t n_ids) {
    if (!need || 1.0 - q_in >= 1e-8) return fmax(1e-300, 1.0 - q_in);

    __shared__ uint32_t mask[256];
    __shared__ double sums[256];
    const int tid = threadIdx.x;
    double sum = 0.0;
    for (int64_t base = 0; base < n_vocab; base += 256 * 32) {
        mask[tid] = 0;
        __syncthreads();
        for (int i = tid; i < n_ids; i += 256) {
            const int64_t j = ids[i] - base;
            if (j >= 0 && j < 256 * 32) atomicOr(mask + (j & 255), 1u << (j >> 8));
        }
        __syncthreads();
        const uint32_t bits = mask[tid];
        for (int i = 0; i < 32 && base + i * 256 + tid < n_vocab; ++i) {
            if (!(bits & (1u << i))) sum += exp((double) z[base + i * 256 + tid] * inv_temp - lse);
        }
    }
    sums[tid] = sum;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) sums[tid] += sums[tid + s];
        __syncthreads();
    }
    return fmax(1e-300, sums[0]);
}

// In-place per-token tail-lumped KL (mode=0), smooth Charbonnier EAR (mode=1), hybrid KL + w*EAR (mode=2),
// or sym-KL (mode=3). Supports arbitrary n_t > 1024 when d_z_orig != nullptr, and optional exact
// output.weight row-scale gradient accumulation via d_scale_grad (zero extra weight copies / GEMMs).
__global__ void amp_lumped_logit_grad_kernel(
        float * __restrict__ d_gz,
        const float * __restrict__ d_z_orig,
        int32_t n_vocab,
        int32_t mode,
        double inv_temp,
        double smooth_eps,
        double hybrid_ear_w,
        int32_t hybrid_ear_n,
        double rev_w,
        const int32_t * __restrict__ offsets,
        const int32_t * __restrict__ kl_counts,
        const int32_t * __restrict__ ids,
        const float * __restrict__ probs,
        const float * __restrict__ p_tail,
        const float * __restrict__ d_tw,
        float * __restrict__ d_scale_grad,
        double * __restrict__ loss_out) {
    const int32_t t = (int32_t) blockIdx.x;
    const int tid = (int) threadIdx.x;
    float * z = d_gz + (size_t) t * (size_t) n_vocab;
    const float * z_orig_row = d_z_orig ? (d_z_orig + (size_t) t * (size_t) n_vocab) : nullptr;
    const float tw = d_tw ? d_tw[t] : 1.0f;

    __shared__ double sm_red[256];
    __shared__ double sm_red2[256];
    __shared__ double sm_red3[256];
    __shared__ int    sm_bad;
    __shared__ double sm_qs[1024];
    __shared__ float  sm_gin[1024];
    __shared__ float  sm_zv[1024];

    if (tid == 0) sm_bad = 0;
    __syncthreads();

    // Pass 1: max logit * inv_temp + finiteness check
    double local_mx = -1e30;
    int bad = 0;
    for (int32_t v = tid; v < n_vocab; v += 256) {
        const float zv = z[v];
        if (!isfinite(zv)) { bad = 1; break; }
        const double zt = (double) zv * inv_temp;
        if (zt > local_mx) local_mx = zt;
    }
    if (bad) atomicExch(&sm_bad, 1);
    sm_red[tid] = local_mx;
    __syncthreads();
    if (sm_bad) {
        if (tid == 0) loss_out[t] = -1.0;
        return;
    }
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s && sm_red[tid + s] > sm_red[tid]) sm_red[tid] = sm_red[tid + s];
        __syncthreads();
    }
    const double mx = sm_red[0];
    __syncthreads(); // every thread has read the reduced value before the scratch is reused (race: warp 0 overwrote it)

    // Pass 2: exact FP64 log-sum-exp
    double local_se = 0.0;
    for (int32_t v = tid; v < n_vocab; v += 256) {
        local_se += exp((double) z[v] * inv_temp - mx);
    }
    sm_red[tid] = local_se;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) sm_red[tid] += sm_red[tid + s];
        __syncthreads();
    }
    const double se = fmax(sm_red[0], 1e-30);
    const double lse = mx + log(se);
    __syncthreads(); // every thread has read the reduced value before the scratch is reused (race: warp 0 overwrote it)

    const int32_t off = offsets[t];
    const int32_t n_t = offsets[t + 1] - off;
    const double pt_tail = (double) p_tail[t];

    if (mode == 0 || mode == 3) {
        // Tail-lumped KL. Mode 3 adds the reverse KL over the same buckets, matching compute_lumped_kl_against_target.
        const double wr = mode == 3 ? rev_w : 0.0;
        double l_kl = 0.0, l_qin = 0.0, l_rev = 0.0;
        for (int32_t i = tid; i < n_t; i += 256) {
            const int32_t vid = ids[off + i];
            const double pt = (double) probs[off + i];
            const float zv_i = z[vid];
            const double lp_s = (double) zv_i * inv_temp - lse;
            const double qs = exp(lp_s);
            if (i < 1024) { sm_qs[i] = qs; if (d_scale_grad) sm_zv[i] = zv_i; }
            l_qin += qs;
            if (pt > 1e-30) l_kl += pt * (log(pt) - lp_s);
            if (wr > 0.0 && qs > 0.0) l_rev += qs * (lp_s - log(fmax(pt, AmpReverseTape::REV_KL_P_FLOOR)));
        }
        sm_red[tid]  = l_kl;
        sm_red2[tid] = l_qin;
        sm_red3[tid] = l_rev;
        __syncthreads();
        for (int s = 128; s > 0; s >>= 1) {
            if (tid < s) {
                sm_red[tid]  += sm_red[tid + s];
                sm_red2[tid] += sm_red2[tid + s];
                sm_red3[tid] += sm_red3[tid + s];
            }
            __syncthreads();
        }
        const double q_tail = amp_kl_tail_mass(sm_red2[0], pt_tail > 1e-15 || wr > 0.0, z, n_vocab, inv_temp, lse, ids + off, n_t);
        double kl_tot = sm_red[0];
        if (pt_tail > 1e-15) kl_tot += pt_tail * log(pt_tail / q_tail);
        const double l_tail = log(q_tail) - log(fmax(pt_tail, AmpReverseTape::REV_KL_P_FLOOR));
        const double rev_tot = sm_red3[0] + q_tail * l_tail;
        if (tid == 0) loss_out[t] = fmax(0.0, wr > 0.0 ? (1.0 - wr) * kl_tot + wr * rev_tot : kl_tot);

        const double tail_ratio = (pt_tail > 1e-15) ? (pt_tail / q_tail) : 0.0;
        const double tail_rev   = wr > 0.0 ? wr * (l_tail - rev_tot) : 0.0;
        for (int32_t v = tid; v < n_vocab; v += 256) {
            const float zv0 = z[v];
            const double qv = exp((double) zv0 * inv_temp - lse);
            // Outside the support qv <= q_tail. Bound the temporary for active ids, overwritten below.
            const double g_fwd = qv - tail_ratio * fmin(qv, q_tail);
            const float g_bulk = (float) (wr > 0.0 ? inv_temp * ((1.0 - wr) * g_fwd + tail_rev * qv) : inv_temp * g_fwd);
            z[v] = g_bulk;
            if (d_scale_grad && tw != 0.0f) atomicAdd(&d_scale_grad[v], tw * g_bulk * zv0);
        }
        __syncthreads();
        for (int32_t i = tid; i < n_t; i += 256) {
            const int32_t vid = ids[off + i];
            const float zv_i = z_orig_row ? z_orig_row[vid] : ((i < 1024) ? sm_zv[i] : 0.0f);
            const double qs = (i < 1024) ? (double) sm_qs[i] : (z_orig_row ? exp((double) zv_i * inv_temp - lse) : 0.0);
            const double pt = (double) probs[off + i];
            double g = qs - pt;
            if (wr > 0.0) {
                g *= 1.0 - wr;
                if (qs > 0.0) g += wr * qs * (log(qs) - log(fmax(pt, AmpReverseTape::REV_KL_P_FLOOR)) - rev_tot);
            }
            const float g_old = z[vid];
            const float g_act = (float) (inv_temp * g);
            z[vid] = g_act;
            if (d_scale_grad && tw != 0.0f) atomicAdd(&d_scale_grad[vid], tw * (g_act - g_old) * zv_i);
        }
    } else if (mode == 1) {
        // Tail-lumped Smooth Charbonnier EAR
        const double eps = fmax(1e-7, smooth_eps);
        const double eps2 = eps * eps;
        double l_loss = 0.0, l_qin = 0.0, l_qdg = 0.0;
        for (int32_t i = tid; i < n_t; i += 256) {
            const int32_t vid = ids[off + i];
            const double pt = (double) probs[off + i];
            const float zv_i = z[vid];
            const double qv = exp((double) zv_i * inv_temp - lse);
            const double d  = qv - pt;
            const double r  = sqrt(d * d + eps2);
            const double gv = 0.5 * d / r;
            if (i < 1024) { sm_qs[i] = qv; sm_gin[i] = (float) gv; if (d_scale_grad) sm_zv[i] = zv_i; }
            l_loss += 0.5 * (r - eps);
            l_qin  += qv;
            l_qdg  += qv * gv;
        }
        sm_red[tid]  = l_loss;
        sm_red2[tid] = l_qin;
        sm_red3[tid] = l_qdg;
        __syncthreads();
        for (int s = 128; s > 0; s >>= 1) {
            if (tid < s) {
                sm_red[tid]  += sm_red[tid + s];
                sm_red2[tid] += sm_red2[tid + s];
                sm_red3[tid] += sm_red3[tid + s];
            }
            __syncthreads();
        }
        const double q_tail = fmax(0.0, 1.0 - sm_red2[0]);
        const double d_tail = q_tail - pt_tail;
        const double r_tail = sqrt(d_tail * d_tail + eps2);
        const double g_tail = 0.5 * d_tail / r_tail;
        if (tid == 0) loss_out[t] = sm_red[0] + 0.5 * (r_tail - eps);

        const double c = sm_red3[0] + q_tail * g_tail;
        const double tail_coeff = inv_temp * (g_tail - c);
        for (int32_t v = tid; v < n_vocab; v += 256) {
            const float zv0 = z[v];
            const double qv = exp((double) zv0 * inv_temp - lse);
            const float g_bulk = (float) (tail_coeff * qv);
            z[v] = g_bulk;
            if (d_scale_grad && tw != 0.0f) atomicAdd(&d_scale_grad[v], tw * g_bulk * zv0);
        }
        __syncthreads();
        for (int32_t i = tid; i < n_t; i += 256) {
            const int32_t vid = ids[off + i];
            const float zv_i = z_orig_row ? z_orig_row[vid] : ((i < 1024) ? sm_zv[i] : 0.0f);
            const double pt = (double) probs[off + i];
            const double qv = (i < 1024) ? (double) sm_qs[i] : (z_orig_row ? exp((double) zv_i * inv_temp - lse) : 0.0);
            const double gv = (i < 1024) ? (double) sm_gin[i] : (z_orig_row ? (0.5 * (qv - pt) / sqrt((qv - pt) * (qv - pt) + eps2)) : 0.0);
            const float g_old = z[vid];
            const float g_act = (float) (inv_temp * (gv - c) * qv);
            z[vid] = g_act;
            if (d_scale_grad && tw != 0.0f) atomicAdd(&d_scale_grad[vid], tw * (g_act - g_old) * zv_i);
        }
    } else {
        // Mode 2: Exact Hybrid Tail-Lumped KL (first n_kl tokens) + hybrid_ear_w * Tail-Lumped Smooth EAR (first n_ear tokens)
        const int32_t n_kl  = (kl_counts != nullptr) ? min(n_t, max(0, kl_counts[t])) : n_t;
        const int32_t n_ear = min(n_t, max(1, hybrid_ear_n));
        const double eps  = fmax(1e-7, smooth_eps);
        const double eps2 = eps * eps;
        const double ew   = fmax(0.0, hybrid_ear_w);

        double l_kl = 0.0, l_qin_kl = 0.0;
        double l_ear = 0.0, l_qin_ear = 0.0, l_pin_ear = 0.0, l_qdg_ear = 0.0;
        for (int32_t i = tid; i < n_t; i += 256) {
            const int32_t vid = ids[off + i];
            const double pt = (double) probs[off + i];
            const float zv_i = z[vid];
            const double lp_s = (double) zv_i * inv_temp - lse;
            const double qv = exp(lp_s);
            if (i < 1024) { sm_qs[i] = qv; if (d_scale_grad) sm_zv[i] = zv_i; }
            if (i < n_kl) {
                l_qin_kl += qv;
                if (pt > 1e-30) l_kl += pt * (log(pt) - lp_s);
            }
            if (i < n_ear) {
                const double d  = qv - pt;
                const double r  = sqrt(d * d + eps2);
                const double gv = 0.5 * d / r;
                if (i < 1024) sm_gin[i] = (float) gv;
                l_ear     += 0.5 * (r - eps);
                l_qin_ear += qv;
                l_pin_ear += pt;
                l_qdg_ear += qv * gv;
            }
        }
        sm_red[tid]  = l_kl;
        sm_red2[tid] = l_qin_kl;
        sm_red3[tid] = l_ear;
        __syncthreads();
        for (int s = 128; s > 0; s >>= 1) {
            if (tid < s) {
                sm_red[tid]  += sm_red[tid + s];
                sm_red2[tid] += sm_red2[tid + s];
                sm_red3[tid] += sm_red3[tid + s];
            }
            __syncthreads();
        }
        const double kl_in_tot  = sm_red[0];
        const double qin_kl_tot = sm_red2[0];
        const double ear_in_tot = sm_red3[0];
        __syncthreads();

        sm_red[tid]  = l_qin_ear;
        sm_red2[tid] = l_pin_ear;
        sm_red3[tid] = l_qdg_ear;
        __syncthreads();
        for (int s = 128; s > 0; s >>= 1) {
            if (tid < s) {
                sm_red[tid]  += sm_red[tid + s];
                sm_red2[tid] += sm_red2[tid + s];
                sm_red3[tid] += sm_red3[tid + s];
            }
            __syncthreads();
        }
        const double qin_ear_tot = sm_red[0];
        const double pin_ear_tot = sm_red2[0];
        const double qdg_ear_tot = sm_red3[0];

        const double q_tail_kl = amp_kl_tail_mass(qin_kl_tot, pt_tail > 1e-15, z, n_vocab, inv_temp, lse, ids + off, n_kl);
        double kl_tot = kl_in_tot;
        if (pt_tail > 1e-15) kl_tot += pt_tail * log(pt_tail / q_tail_kl);
        kl_tot = fmax(0.0, kl_tot);

        const double p_tail_ear = fmax(0.0, 1.0 - pin_ear_tot);
        const double q_tail_ear = fmax(0.0, 1.0 - qin_ear_tot);
        const double d_tail_ear = q_tail_ear - p_tail_ear;
        const double r_tail_ear = sqrt(d_tail_ear * d_tail_ear + eps2);
        const double g_tail_ear = 0.5 * d_tail_ear / r_tail_ear;
        const double ear_tot    = ear_in_tot + 0.5 * (r_tail_ear - eps);

        if (tid == 0) loss_out[t] = kl_tot + ew * ear_tot;

        const double tail_ratio_kl  = (pt_tail > 1e-15) ? (pt_tail / q_tail_kl) : 0.0;
        const double tail_mul_kl    = inv_temp * (1.0 - tail_ratio_kl);
        const double c_ear          = qdg_ear_tot + q_tail_ear * g_tail_ear;
        const double tail_coeff_ear = ew * inv_temp * (g_tail_ear - c_ear);

        for (int32_t v = tid; v < n_vocab; v += 256) {
            const float zv0 = z[v];
            const double qv = exp((double) zv0 * inv_temp - lse);
            const float g_bulk = (float) (inv_temp * (qv - tail_ratio_kl * fmin(qv, q_tail_kl)) + tail_coeff_ear * qv);
            z[v] = g_bulk;
            if (d_scale_grad && tw != 0.0f) atomicAdd(&d_scale_grad[v], tw * g_bulk * zv0);
        }
        __syncthreads();
        for (int32_t i = tid; i < n_t; i += 256) {
            const int32_t vid = ids[off + i];
            const float zv_i = z_orig_row ? z_orig_row[vid] : ((i < 1024) ? sm_zv[i] : 0.0f);
            const double pt = (double) probs[off + i];
            const double qv = (i < 1024) ? (double) sm_qs[i] : (z_orig_row ? exp((double) zv_i * inv_temp - lse) : 0.0);
            const double gv = (i < 1024) ? (double) sm_gin[i] : (z_orig_row ? (0.5 * (qv - pt) / sqrt((qv - pt) * (qv - pt) + eps2)) : 0.0);
            const double g_kl_part = (i < n_kl)
                ? (inv_temp * (qv - pt))
                : (tail_mul_kl * qv);
            const double g_ear_part = (i < n_ear)
                ? (ew * inv_temp * (gv - c_ear) * qv)
                : (tail_coeff_ear * qv);
            const float g_old = z[vid];
            const float g_act = (float) (g_kl_part + g_ear_part);
            z[vid] = g_act;
            if (d_scale_grad && tw != 0.0f) atomicAdd(&d_scale_grad[vid], tw * (g_act - g_old) * zv_i);
        }
    }
}

static __device__ __forceinline__ double amp_softplus_stable(double x) {
    if (x > 30.0) return x;
    if (x < -30.0) return exp(x);
    return log1p(exp(x));
}
static __device__ __forceinline__ double amp_sigmoid_stable(double x) {
    if (x >= 0.0) {
        const double e = exp(-x);
        return 1.0 / (1.0 + e);
    }
    const double e = exp(x);
    return e / (1.0 + e);
}

// Mode 4: exact GPU AMP_POLISH_SOFT_EAR20 (soft top-k EAR + cutoff margin + anti-collapse KL anchor).
// Matches compute_soft_ear20_and_cutoff() in amp_kl_polish.cpp with zero CPU fallback.
__global__ void amp_soft_ear20_logit_grad_kernel(
        const float * __restrict__ d_z_orig,
        float * __restrict__ d_gz_out, // nullptr => loss-only evaluation
        int32_t n_vocab,
        int32_t k_top,
        double inv_temp,
        double beta,
        double smooth_eps,
        double cutoff_margin_w,
        double anti_collapse_kl,
        const int32_t * __restrict__ offsets,
        const int32_t * __restrict__ ids,
        const float * __restrict__ p_soft,
        const float * __restrict__ logits_shifted,
        const float * __restrict__ theta_t_arr,
        const int32_t * __restrict__ anc_offsets,
        const int32_t * __restrict__ anc_ids,
        const float * __restrict__ anc_probs,
        const float * __restrict__ anc_p_tail,
        const float * __restrict__ d_tw,
        float * __restrict__ d_scale_grad,
        double * __restrict__ loss_out) {
    const int32_t t = (int32_t) blockIdx.x;
    const int tid = (int) threadIdx.x;
    const float * z = d_z_orig + (size_t) t * (size_t) n_vocab;
    float * gz = d_gz_out ? (d_gz_out + (size_t) t * (size_t) n_vocab) : nullptr;
    const float tw = d_tw ? d_tw[t] : 1.0f;

    __shared__ double sm_r1[256];
    __shared__ double sm_r2[256];
    __shared__ float  sm_max_v[256];
    __shared__ int32_t sm_max_i[256];
    __shared__ int32_t sm_top_i[128];
    __shared__ int    sm_bad;
    __shared__ double sm_theta_d;

    if (tid == 0) sm_bad = 0;
    __syncthreads();

    int bad = 0;
    for (int32_t v = tid; v < n_vocab; v += 256) {
        if (!isfinite(z[v])) { bad = 1; break; }
    }
    if (bad) atomicExch(&sm_bad, 1);
    __syncthreads();
    if (sm_bad) {
        if (tid == 0) loss_out[t] = -1.0;
        return;
    }

    const int32_t off = offsets[t];
    const int32_t Kt  = offsets[t + 1] - off;
    const int32_t k   = min(k_top, max(1, n_vocab - 1));
    const bool has_cutoff = (n_vocab > k) && (Kt > k) && (k < 127);
    const double eps  = fmax(1e-7, smooth_eps);
    const double eps2 = eps * eps;
    const double theta_t = (double) theta_t_arr[t];

    // Step 1: exact student top-(k+1) extraction (identical tie-breaking: first larger value wins).
    int32_t idx_k = 0, idx_k1 = 0;
    double theta_s = 0.0;
    if (has_cutoff) {
        const int32_t need = k + 1;
        for (int32_t step = 0; step < need; ++step) {
            float bv = -INFINITY;
            int32_t bi = -1;
            for (int32_t v = tid; v < n_vocab; v += 256) {
                bool taken = false;
                for (int32_t p = 0; p < step; ++p) {
                    if (sm_top_i[p] == v) { taken = true; break; }
                }
                if (taken) continue;
                const float zv = z[v];
                if (bi < 0 || zv > bv || (zv == bv && v < bi)) {
                    bv = zv;
                    bi = v;
                }
            }
            sm_max_v[tid] = bv;
            sm_max_i[tid] = bi;
            __syncthreads();
            for (int s = 128; s > 0; s >>= 1) {
                if (tid < s) {
                    const float vr = sm_max_v[tid + s];
                    const int32_t ir = sm_max_i[tid + s];
                    const float vl = sm_max_v[tid];
                    const int32_t il = sm_max_i[tid];
                    if (il < 0 || (ir >= 0 && (vr > vl || (vr == vl && ir < il)))) {
                        sm_max_v[tid] = vr;
                        sm_max_i[tid] = ir;
                    }
                }
                __syncthreads();
            }
            if (tid == 0) sm_top_i[step] = sm_max_i[0];
            __syncthreads();
        }
        idx_k   = sm_top_i[k - 1];
        idx_k1  = sm_top_i[k];
        theta_s = 0.5 * ((double) z[idx_k] + (double) z[idx_k1]);
    }

    // Step 2: max_u and sum-exp for soft-top-k student distribution q_soft.
    double l_mxu = -1e30;
    for (int32_t v = tid; v < n_vocab; v += 256) {
        double uv = (double) z[v] * inv_temp;
        if (has_cutoff && beta > 0.0) {
            const double av = beta * ((double) z[v] - theta_s) * inv_temp;
            uv -= amp_softplus_stable(-av);
        }
        if (uv > l_mxu) l_mxu = uv;
    }
    sm_r1[tid] = l_mxu;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s && sm_r1[tid + s] > sm_r1[tid]) sm_r1[tid] = sm_r1[tid + s];
        __syncthreads();
    }
    const double max_u = sm_r1[0];
    __syncthreads();

    double l_seu = 0.0;
    for (int32_t v = tid; v < n_vocab; v += 256) {
        double uv = (double) z[v] * inv_temp;
        if (has_cutoff && beta > 0.0) {
            const double av = beta * ((double) z[v] - theta_s) * inv_temp;
            uv -= amp_softplus_stable(-av);
        }
        l_seu += exp(uv - max_u);
    }
    sm_r1[tid] = l_seu;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) sm_r1[tid] += sm_r1[tid + s];
        __syncthreads();
    }
    const double inv_se = 1.0 / fmax(sm_r1[0], 1e-30);
    __syncthreads();

    // Step 3: loss_ear and q_dot_g via dense-zero + sparse-p_soft delta trick (exact!).
    double l_ear = 0.0, l_qdg = 0.0;
    for (int32_t v = tid; v < n_vocab; v += 256) {
        double uv = (double) z[v] * inv_temp;
        if (has_cutoff && beta > 0.0) {
            const double av = beta * ((double) z[v] - theta_s) * inv_temp;
            uv -= amp_softplus_stable(-av);
        }
        const double qv = exp(uv - max_u) * inv_se;
        const double r0 = sqrt(qv * qv + eps2);
        l_ear += 0.5 * (r0 - eps);
        if (gz) l_qdg += qv * (0.5 * qv / r0);
    }
    for (int32_t i = tid; i < Kt; i += 256) {
        const int32_t vid = ids[off + i];
        const double pv = (double) p_soft[off + i];
        double uv = (double) z[vid] * inv_temp;
        if (has_cutoff && beta > 0.0) {
            const double av = beta * ((double) z[vid] - theta_s) * inv_temp;
            uv -= amp_softplus_stable(-av);
        }
        const double qv = exp(uv - max_u) * inv_se;
        const double d  = qv - pv;
        const double r  = sqrt(d * d + eps2);
        const double r0 = sqrt(qv * qv + eps2);
        l_ear += 0.5 * (r - r0);
        if (gz) l_qdg += qv * (0.5 * d / r - 0.5 * qv / r0);
    }
    sm_r1[tid] = l_ear;
    sm_r2[tid] = l_qdg;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) {
            sm_r1[tid] += sm_r1[tid + s];
            sm_r2[tid] += sm_r2[tid + s];
        }
        __syncthreads();
    }
    const double loss_ear = sm_r1[0];
    const double q_dot_g  = sm_r2[0];
    __syncthreads();

    // Step 4: bulk gradient write into gz + dL_dtheta reduction.
    double l_dth = 0.0;
    if (gz) {
        for (int32_t v = tid; v < n_vocab; v += 256) {
            double uv = (double) z[v] * inv_temp;
            double om = 0.0;
            if (has_cutoff && beta > 0.0) {
                const double av = beta * ((double) z[v] - theta_s) * inv_temp;
                uv -= amp_softplus_stable(-av);
                om  = amp_sigmoid_stable(-av);
            }
            const double qv = exp(uv - max_u) * inv_se;
            const double r0 = sqrt(qv * qv + eps2);
            const double gq = 0.5 * qv / r0;
            const double du = qv * (gq - q_dot_g);
            gz[v] = (float) (du * inv_temp * (1.0 + beta * om));
            if (has_cutoff && beta > 0.0) l_dth += du * (-beta * inv_temp * om);
        }
        __syncthreads();
        // Sparse p_soft correction at active Kt indices (replace p=0 term with p=p_soft[i]).
        for (int32_t i = tid; i < Kt; i += 256) {
            const int32_t vid = ids[off + i];
            const double pv = (double) p_soft[off + i];
            double uv = (double) z[vid] * inv_temp;
            double om = 0.0;
            if (has_cutoff && beta > 0.0) {
                const double av = beta * ((double) z[vid] - theta_s) * inv_temp;
                uv -= amp_softplus_stable(-av);
                om  = amp_sigmoid_stable(-av);
            }
            const double qv = exp(uv - max_u) * inv_se;
            const double d  = qv - pv;
            const double r  = sqrt(d * d + eps2);
            const double r0 = sqrt(qv * qv + eps2);
            const double gq = 0.5 * d / r;
            const double g0 = 0.5 * qv / r0;
            const double du_diff = qv * (gq - g0);
            gz[vid] += (float) (du_diff * inv_temp * (1.0 + beta * om));
            if (has_cutoff && beta > 0.0) l_dth += du_diff * (-beta * inv_temp * om);
        }
    }
    sm_r1[tid] = l_dth;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) sm_r1[tid] += sm_r1[tid + s];
        __syncthreads();
    }
    if (tid == 0) sm_theta_d = sm_r1[0];
    __syncthreads();

    // Step 5: cutoff-boundary smooth hinge-squared margin loss (single thread: <= 16 entries).
    double loss_cut = 0.0;
    if (tid == 0 && has_cutoff && cutoff_margin_w > 0.0) {
        const int32_t r_lo = max(0, k - 6);
        const int32_t r_hi = min(Kt, k + 10);
        const double w_in  = 0.5 * cutoff_margin_w / (double) max(1, k - r_lo);
        const double w_out = 0.5 * cutoff_margin_w / (double) max(1, r_hi - k);
        double dth = sm_theta_d;
        for (int32_t r = r_lo; r < k; ++r) {
            const int32_t vid = ids[off + r];
            const double target_gap  = ((double) logits_shifted[off + r] - theta_t) * inv_temp;
            const double student_gap = ((double) z[vid] - theta_s) * inv_temp;
            const double sf = target_gap - student_gap;
            if (sf > 0.0) {
                loss_cut += 0.5 * w_in * sf * sf;
                if (gz) {
                    const double ds = w_in * sf;
                    gz[vid] -= (float) (ds * inv_temp);
                    dth     += ds * inv_temp;
                }
            }
        }
        for (int32_t r = k; r < r_hi; ++r) {
            const int32_t vid = ids[off + r];
            const double target_gap  = (theta_t - (double) logits_shifted[off + r]) * inv_temp;
            const double student_gap = (theta_s - (double) z[vid]) * inv_temp;
            const double intr = target_gap - student_gap;
            if (intr > 0.0) {
                loss_cut += 0.5 * w_out * intr * intr;
                if (gz) {
                    const double ds = w_out * intr;
                    gz[vid] += (float) (ds * inv_temp);
                    dth     -= ds * inv_temp;
                }
            }
        }
        if (gz && dth != 0.0) {
            gz[idx_k]  += (float) (0.5 * dth);
            gz[idx_k1] += (float) (0.5 * dth);
        }
    }
    __syncthreads();

    // Step 6: unbiased tail-lumped KL anchor on teacher sampler support S.
    double loss_kl = 0.0;
    const int32_t aoff = anc_offsets ? anc_offsets[t] : 0;
    const int32_t a_n  = anc_offsets ? (anc_offsets[t + 1] - aoff) : 0;
    if (anti_collapse_kl > 0.0 && a_n > 0) {
        double l_mxa = -1e30;
        for (int32_t v = tid; v < n_vocab; v += 256) {
            const double zt = (double) z[v] * inv_temp;
            if (zt > l_mxa) l_mxa = zt;
        }
        sm_r1[tid] = l_mxa;
        __syncthreads();
        for (int s = 128; s > 0; s >>= 1) {
            if (tid < s && sm_r1[tid + s] > sm_r1[tid]) sm_r1[tid] = sm_r1[tid + s];
            __syncthreads();
        }
        const double mx_a = sm_r1[0];
        __syncthreads();

        double l_sea = 0.0;
        for (int32_t v = tid; v < n_vocab; v += 256) {
            l_sea += exp((double) z[v] * inv_temp - mx_a);
        }
        sm_r1[tid] = l_sea;
        __syncthreads();
        for (int s = 128; s > 0; s >>= 1) {
            if (tid < s) sm_r1[tid] += sm_r1[tid + s];
            __syncthreads();
        }
        const double lse_a = mx_a + log(fmax(sm_r1[0], 1e-30));
        __syncthreads();

        double l_kl = 0.0, l_qin = 0.0;
        for (int32_t i = tid; i < a_n; i += 256) {
            const int32_t vid = anc_ids[aoff + i];
            const double pt = (double) anc_probs[aoff + i];
            const double lp = (double) z[vid] * inv_temp - lse_a;
            l_qin += exp(lp);
            if (pt > 1e-30) l_kl += pt * (log(pt) - lp);
        }
        sm_r1[tid] = l_kl;
        sm_r2[tid] = l_qin;
        __syncthreads();
        for (int s = 128; s > 0; s >>= 1) {
            if (tid < s) { sm_r1[tid] += sm_r1[tid + s]; sm_r2[tid] += sm_r2[tid + s]; }
            __syncthreads();
        }
        const double pt_tail_a = (double) anc_p_tail[t];
        const double q_tail_a  = amp_kl_tail_mass(sm_r2[0], pt_tail_a > 1e-15, z, n_vocab, inv_temp, lse_a, anc_ids + aoff, a_n);
        double kl_tot = sm_r1[0];
        if (pt_tail_a > 1e-15) kl_tot += pt_tail_a * log(pt_tail_a / q_tail_a);
        loss_kl = anti_collapse_kl * fmax(0.0, kl_tot);

        if (gz) {
            const double tail_ratio = (pt_tail_a > 1e-15) ? (pt_tail_a / q_tail_a) : 0.0;
            for (int32_t v = tid; v < n_vocab; v += 256) {
                const double qv = exp((double) z[v] * inv_temp - lse_a);
                gz[v] += (float) (anti_collapse_kl * inv_temp * (qv - tail_ratio * fmin(qv, q_tail_a)));
            }
            __syncthreads();
            for (int32_t i = tid; i < a_n; i += 256) {
                const int32_t vid = anc_ids[aoff + i];
                const double qv = exp((double) z[vid] * inv_temp - lse_a);
                const double pt = (double) anc_probs[aoff + i];
                const double old_term = anti_collapse_kl * inv_temp * (qv - tail_ratio * fmin(qv, q_tail_a));
                const double new_term = anti_collapse_kl * inv_temp * (qv - pt);
                gz[vid] += (float) (new_term - old_term);
            }
            __syncthreads();
        }
    }

    if (tid == 0) loss_out[t] = loss_ear + loss_cut + loss_kl;

    if (gz && d_scale_grad && tw != 0.0f) {
        for (int32_t v = tid; v < n_vocab; v += 256) {
            atomicAdd(&d_scale_grad[v], tw * gz[v] * z[v]);
        }
    }
}

__device__ __forceinline__ float warp_sum_f32(float v) {
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    return v;
}

static __device__ __forceinline__ double amp_attn_score(float dot, float scale, float cap, float bias, float & grad) {
    if (cap == 0.0f) {
        grad = scale;
        return (double) dot * scale + bias;
    }
    const float t = tanhf(dot * (scale / cap));
    grad = scale * (1.0f - t * t);
    return (double) cap * t + bias;
}

// FLASH_ATTN_EXT backward (grid: (T, n_h), block: 256 = 8 warps).
// Templated over MAX_D (256 or 512) to support Gemma 4 d=512 full-attention without blowing shared memory for d<=256.
template <int MAX_D>
__global__ void amp_flash_attn_bwd_kernel_t(
        const float * __restrict__ Q,
        const float * __restrict__ K,
        const float * __restrict__ V,
        const float * __restrict__ mask_opt,
        const float * __restrict__ g_out,
        int64_t T, int64_t kv_len,
        int64_t n_h, int64_t n_h_kv,
        int64_t d, int64_t dv,
        float scale,
        int64_t pos_off,
        float softcap, float max_bias,
        float * __restrict__ gq,
        float * __restrict__ gk,
        float * __restrict__ gv) {
    const int64_t qi = (int64_t) blockIdx.x;
    const int64_t h  = (int64_t) blockIdx.y;
    const int64_t gqa = n_h / n_h_kv;
    const int64_t hkv = h / gqa;
    const int tid  = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ float sm_q[MAX_D];
    __shared__ float sm_do[MAX_D];
    __shared__ float sm_gq[8][MAX_D];
    __shared__ double sm_w_mx[8];
    __shared__ double sm_w_se[8];
    __shared__ double sm_w_pdp[8];

    const float * q_vec  = Q + (size_t) ((h * T + qi) * d);
    const float * do_vec = g_out + (size_t) ((qi * n_h + h) * dv);
    for (int c = tid; c < (int) d;  c += blockDim.x) sm_q[c]  = q_vec[c];
    for (int c = tid; c < (int) dv; c += blockDim.x) sm_do[c] = do_vec[c];
    for (int c = lane; c < (int) d; c += 32) sm_gq[warp][c] = 0.0f;
    __syncthreads();

    // An explicit mask refers to physical KV slots. Its visible range need not end at the query's logical position.
    const int64_t kj_end = !mask_opt && pos_off + qi < kv_len ? pos_off + qi : kv_len - 1;
    const float * m_row = mask_opt ? (mask_opt + (size_t) (qi * kv_len)) : nullptr;
    float slope = 1.0f;
    if (max_bias > 0.0f) {
        const int n2 = 1 << (31 - __clz((unsigned) n_h));
        const float exponent = h < n2 ? (float) (h + 1) : (float) (h - n2) + 0.5f;
        slope = exp2f(-max_bias * exponent / n2);
    }

    // Pass 1: online safe softmax (mx, se) per warp
    double w_mx = -1e30;
    double w_se = 0.0;
    for (int64_t kj = warp; kj <= kj_end; kj += 8) {
        float mv = 0.0f;
        if (m_row) {
            mv = m_row[kj];
            if (!isfinite(mv)) continue;
        }
        const float * k_vec = K + (size_t) ((hkv * kv_len + kj) * d);
        float dot = 0.0f;
        for (int c = lane; c < (int) d; c += 32) dot += sm_q[c] * k_vec[c];
        dot = warp_sum_f32(dot);
        if (lane == 0) {
            float grad;
            const double sc = amp_attn_score(dot, scale, softcap, slope * mv, grad);
            if (sc > w_mx) {
                w_se = w_se * exp(w_mx - sc) + 1.0;
                w_mx = sc;
            } else {
                w_se += exp(sc - w_mx);
            }
        }
    }
    if (lane == 0) { sm_w_mx[warp] = w_mx; sm_w_se[warp] = w_se; }
    __syncthreads();

    if (tid == 0) {
        double g_mx = -1e30;
        for (int w = 0; w < 8; ++w) if (sm_w_mx[w] > g_mx) g_mx = sm_w_mx[w];
        double g_se = 0.0;
        for (int w = 0; w < 8; ++w) {
            if (sm_w_se[w] > 0.0) g_se += sm_w_se[w] * exp(sm_w_mx[w] - g_mx);
        }
        sm_w_mx[0] = g_mx;
        sm_w_se[0] = fmax(g_se, 1e-30);
    }
    __syncthreads();
    const double mx = sm_w_mx[0];
    const double inv_se = 1.0 / sm_w_se[0];

    // Pass 2: compute p_dp and accumulate gv for kj >= pos_off
    double w_pdp = 0.0;
    for (int64_t kj = warp; kj <= kj_end; kj += 8) {
        float mv = 0.0f;
        if (m_row) {
            mv = m_row[kj];
            if (!isfinite(mv)) continue;
        }
        const float * k_vec = K + (size_t) ((hkv * kv_len + kj) * d);
        const float * v_vec = V + (size_t) ((hkv * kv_len + kj) * dv);
        float dot_k = 0.0f, dot_v = 0.0f;
        for (int c = lane; c < (int) d;  c += 32) dot_k += sm_q[c]  * k_vec[c];
        for (int c = lane; c < (int) dv; c += 32) dot_v += sm_do[c] * v_vec[c];
        dot_k = __shfl_sync(0xFFFFFFFFu, warp_sum_f32(dot_k), 0);
        dot_v = __shfl_sync(0xFFFFFFFFu, warp_sum_f32(dot_v), 0);
        float grad;
        const double sc = amp_attn_score(dot_k, scale, softcap, slope * mv, grad);
        const float pj = (float) (exp(sc - mx) * inv_se);
        if (lane == 0) w_pdp += (double) pj * (double) dot_v;
        if (kj >= pos_off) {
            float * gv_vec = gv + (size_t) ((hkv * kv_len + kj) * dv);
            for (int c = lane; c < (int) dv; c += 32) atomicAdd(gv_vec + c, pj * sm_do[c]);
        }
    }
    if (lane == 0) sm_w_pdp[warp] = w_pdp;
    __syncthreads();
    if (tid == 0) {
        double tot = 0.0;
        for (int w = 0; w < 8; ++w) tot += sm_w_pdp[w];
        sm_w_pdp[0] = tot;
    }
    __syncthreads();
    const float p_dp = (float) sm_w_pdp[0];

    // Pass 3: accumulate gq (all kj) and gk (kj >= pos_off)
    for (int64_t kj = warp; kj <= kj_end; kj += 8) {
        float mv = 0.0f;
        if (m_row) {
            mv = m_row[kj];
            if (!isfinite(mv)) continue;
        }
        const float * k_vec = K + (size_t) ((hkv * kv_len + kj) * d);
        const float * v_vec = V + (size_t) ((hkv * kv_len + kj) * dv);
        float dot_k = 0.0f, dot_v = 0.0f;
        for (int c = lane; c < (int) d;  c += 32) dot_k += sm_q[c]  * k_vec[c];
        for (int c = lane; c < (int) dv; c += 32) dot_v += sm_do[c] * v_vec[c];
        dot_k = __shfl_sync(0xFFFFFFFFu, warp_sum_f32(dot_k), 0);
        dot_v = __shfl_sync(0xFFFFFFFFu, warp_sum_f32(dot_v), 0);
        float grad;
        const double sc = amp_attn_score(dot_k, scale, softcap, slope * mv, grad);
        const float pj = (float) (exp(sc - mx) * inv_se);
        const float ds = pj * (dot_v - p_dp) * grad;
        for (int c = lane; c < (int) d; c += 32) sm_gq[warp][c] += ds * k_vec[c];
        if (kj >= pos_off) {
            float * gk_vec = gk + (size_t) ((hkv * kv_len + kj) * d);
            for (int c = lane; c < (int) d; c += 32) atomicAdd(gk_vec + c, ds * sm_q[c]);
        }
    }
    __syncthreads();
    for (int c = tid; c < (int) d; c += blockDim.x) {
        float acc = 0.0f;
        for (int w = 0; w < 8; ++w) acc += sm_gq[w][c];
        gq[(size_t) ((h * T + qi) * d + c)] = acc;
    }
}

} // namespace

bool amp_yaqa_cuda_wcache_has(const void * key) {
    auto & s = get_scratch();
    std::lock_guard<std::mutex> lock(s.mu);
    return s.wcache.find(key) != s.wcache.end();
}

bool amp_yaqa_cuda_wcache_put_f32_as_fp16(const void * key, const float * W_host, int64_t M, int64_t K) {
    if (!key || !W_host || M <= 0 || K <= 0) return false;
    auto & s = get_scratch();
    std::lock_guard<std::mutex> lock(s.mu);
    if (!s.ensure_init()) return false;
    auto it = s.wcache.find(key);
    if (it != s.wcache.end() && it->second.M == M && it->second.K == K) return true;

    const size_t nel = (size_t) M * (size_t) K;
    const size_t need_bytes = nel * sizeof(uint16_t);
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) return false;
    if (free_b < need_bytes + (3500ULL << 20)) return false;

    uint16_t * d_fp16 = nullptr;
    if (cudaMalloc(&d_fp16, need_bytes) != cudaSuccess) return false;
    if (!s.reserve(s.d_b, s.cap_b, nel)) {
        cudaFree(d_fp16);
        return false;
    }
    if (cudaMemcpy(s.d_b, W_host, nel * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) {
        cudaFree(d_fp16);
        return false;
    }
    const int threads = 256;
    const int blocks  = (int) (((int64_t) nel + threads - 1) / threads);
    amp_f32_to_fp16_kernel<<<blocks, threads>>>(s.d_b, d_fp16, (int64_t) nel);
    if (cudaGetLastError() != cudaSuccess) {
        cudaFree(d_fp16);
        return false;
    }
    if (it != s.wcache.end() && it->second.d_fp16) cudaFree(it->second.d_fp16);
    s.wcache[key] = { d_fp16, M, K };
    return true;
}

void amp_yaqa_cuda_wcache_clear() {
    auto & s = get_scratch();
    std::lock_guard<std::mutex> lock(s.mu);
    for (auto & kv : s.wcache) {
        if (kv.second.d_fp16) cudaFree(kv.second.d_fp16);
    }
    s.wcache.clear();
}

bool amp_yaqa_cuda_wcache_mul_mat_bwd(
        const void * key,
        const float * g_out_host,
        const float * row_mul_host,
        int64_t T, int64_t M, int64_t K,
        float * g_in_host) {
    if (!key || !g_out_host || !g_in_host || T <= 0 || M <= 0 || K <= 0) return false;
    auto & s = get_scratch();
    std::lock_guard<std::mutex> lock(s.mu);
    if (!s.ensure_init()) return false;
    auto it = s.wcache.find(key);
    if (it == s.wcache.end() || it->second.M != M || it->second.K != K || !it->second.d_fp16) return false;

    const size_t na = (size_t) T * (size_t) M;
    const size_t nb = (size_t) M * (size_t) K;
    const size_t nc = (size_t) T * (size_t) K;
    if (!s.reserve(s.d_a, s.cap_a, na) || !s.reserve(s.d_b, s.cap_b, nb) || !s.reserve(s.d_c, s.cap_c, nc)) {
        return false;
    }
    if (cudaMemcpy(s.d_a, g_out_host, na * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) return false;
    if (row_mul_host) {
        if (!s.reserve(s.d_aux1, s.cap_aux1, (size_t) M)) return false;
        if (cudaMemcpy(s.d_aux1, row_mul_host, (size_t) M * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) return false;
        const int th = 256;
        amp_scale_cols_f32_kernel<<<(int) (((int64_t) na + th - 1) / th), th>>>(s.d_a, s.d_aux1, T, M);
    }
    const int th = 256;
    amp_fp16_to_f32_kernel<<<(int) (((int64_t) nb + th - 1) / th), th>>>(it->second.d_fp16, s.d_b, (int64_t) nb);

    const float one = 1.0f, zero = 0.0f;
    if (cublasSgemm(s.handle, CUBLAS_OP_N, CUBLAS_OP_N,
                    (int) K, (int) T, (int) M,
                    &one, s.d_b, (int) K, s.d_a, (int) M, &zero, s.d_c, (int) K) != CUBLAS_STATUS_SUCCESS) {
        return false;
    }
    return cudaMemcpy(g_in_host, s.d_c, nc * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess;
}

static bool is_supported_direct_bwd_type(int ggml_type_id) {
    const ggml_type wt = (ggml_type) ggml_type_id;
    return ggml_type_id == GGML_TYPE_Q8_0 || ggml_type_id == GGML_TYPE_F16 ||
           ggml_type_id == GGML_TYPE_BF16 || ggml_type_id == GGML_TYPE_F32 ||
           ggml_type_id == GGML_TYPE_MXFP4 ||
           ggml_type_id == GGML_TYPE_S4G64 ||
           ai4_v3_is_slab16_decode_type(wt) ||
           ggml_is_aitvl(wt);
}

static size_t direct_slice_offset_bytes(int ggml_type_id, int64_t row_start, int64_t K) {
    const ggml_type wt = (ggml_type) ggml_type_id;
    if (ggml_is_aitvl(wt)) {
        return (size_t) (row_start / 16) * ggml_aitvl_slab_nbytes(wt, K);
    }
    if (ai4_v3_is_slab16_decode_type(wt)) {
        return (size_t) (row_start / 16) * ggml_ai4_slab_nbytes(wt, K);
    }
    return (size_t) row_start * ggml_row_size(wt, K);
}

bool amp_yaqa_cuda_direct_mul_mat_id_bwd(
        int ggml_type_id,
        const void * dev_w_ptr,
        int64_t M, int64_t K, int64_t E,
        size_t expert_byte_stride,
        const int32_t * active_exps,
        const int64_t * exp_offsets,
        int64_t n_active,
        const float * g_ex_all_host,
        float * gin_ex_all_host) {
    if (!active_exps || !exp_offsets || !g_ex_all_host || !gin_ex_all_host ||
        M <= 0 || K <= 0 || M > INT32_MAX || K > INT32_MAX || E <= 0 || n_active <= 0 || n_active > E) {
        return false;
    }
    if (!is_supported_direct_bwd_type(ggml_type_id)) return false;
    const ggml_type wt = (ggml_type) ggml_type_id;
    const size_t min_slice_b = amp_exact_tensor_nbytes(wt, K, M, 1);
    if (min_slice_b == 0) return false;
    const PtrKind pkind = classify_ptr(dev_w_ptr);
    if (pkind != PTR_DEV_CUR && pkind != PTR_HOST) return false;
    const bool w_on_dev = (pkind == PTR_DEV_CUR);

    const size_t slice_b = (expert_byte_stride > 0) ? expert_byte_stride : min_slice_b;
    if (slice_b < min_slice_b || (uint64_t) E > SIZE_MAX / slice_b) return false;

    const int64_t total_ns = exp_offsets[n_active];
    if (exp_offsets[0] != 0 || total_ns <= 0 || total_ns > INT32_MAX) return false;
    for (int64_t ai = 0; ai < n_active; ++ai) {
        if (active_exps[ai] < 0 || active_exps[ai] >= E || exp_offsets[ai + 1] <= exp_offsets[ai]) {
            return false;
        }
    }

    auto & s = get_scratch();
    std::lock_guard<std::mutex> lock(s.mu);
    if (!s.ensure_init()) return false;

    const size_t na = (size_t) total_ns * (size_t) M;
    const size_t nb = (size_t) M * (size_t) K;
    const size_t nc = (size_t) total_ns * (size_t) K;
    if (!s.reserve(s.d_a, s.cap_a, na) || !s.reserve(s.d_b, s.cap_b, nb) || !s.reserve(s.d_c, s.cap_c, nc) ||
        (!w_on_dev && !s.reserve_bytes(min_slice_b))) {
        return false;
    }
    if (cudaMemcpy(s.d_a, g_ex_all_host, na * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) {
        return false;
    }

    const uint8_t * base_w = reinterpret_cast<const uint8_t *>(dev_w_ptr);
    const float one = 1.0f, zero = 0.0f;
    for (int64_t ai = 0; ai < n_active; ++ai) {
        const int32_t ex = active_exps[ai];
        const int64_t off = exp_offsets[ai];
        const int64_t ns  = exp_offsets[ai + 1] - off;
        const uint8_t * exp_host_or_dev = base_w + (size_t) ex * slice_b;
        const void * exp_ptr = exp_host_or_dev;
        if (!w_on_dev) {
            if (cudaMemcpy(s.d_wslice, exp_host_or_dev, min_slice_b, cudaMemcpyHostToDevice) != cudaSuccess) {
                return false;
            }
            exp_ptr = s.d_wslice;
        }
        if (!launch_gpu_dequant_rows_to_f32(ggml_type_id, exp_ptr, 0, M, K, s.d_b)) {
            return false;
        }
        if (cublasSgemm(s.handle, CUBLAS_OP_N, CUBLAS_OP_N,
                        (int) K, (int) ns, (int) M,
                        &one, s.d_b, (int) K,
                        s.d_a + (size_t) off * (size_t) M, (int) M,
                        &zero, s.d_c + (size_t) off * (size_t) K, (int) K) != CUBLAS_STATUS_SUCCESS) {
            return false;
        }
    }
    return cudaMemcpy(gin_ex_all_host, s.d_c, nc * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess;
}

bool amp_yaqa_cuda_direct_mul_mat_bwd(
        int ggml_type_id,
        const void * dev_w_ptr,
        const float * g_out_host,
        int64_t T, int64_t M, int64_t K,
        float * g_in_host) {
    if (!g_out_host || !g_in_host || T <= 0 || M <= 0 || K <= 0 || T > INT32_MAX || M > INT32_MAX || K > INT32_MAX) return false;
    if (!is_supported_direct_bwd_type(ggml_type_id)) return false;
    const ggml_type wt = (ggml_type) ggml_type_id;
    if (amp_exact_tensor_nbytes(wt, K, M, 1) == 0) return false;
    const PtrKind pkind = classify_ptr(dev_w_ptr);
    if (pkind != PTR_DEV_CUR && pkind != PTR_HOST) return false;
    const bool w_on_dev = (pkind == PTR_DEV_CUR);

    auto & s = get_scratch();
    std::lock_guard<std::mutex> lock(s.mu);
    if (!s.ensure_init()) return false;

    constexpr int64_t kRowBlk = 4096; // Multiple of 16 -> slab16 aligned AND caps d_b/d_wslice VRAM cleanly!
    const int64_t blk_rows = std::min<int64_t>(kRowBlk, M);
    const size_t na = (size_t) T * (size_t) M;
    const size_t nb = (size_t) blk_rows * (size_t) K;
    const size_t nc = (size_t) T * (size_t) K;
    const size_t max_blk_bytes = amp_exact_tensor_nbytes(wt, K, blk_rows, 1);
    if (max_blk_bytes == 0) return false;
    if (!s.reserve(s.d_a, s.cap_a, na) || !s.reserve(s.d_b, s.cap_b, nb) || !s.reserve(s.d_c, s.cap_c, nc) ||
        (!w_on_dev && !s.reserve_bytes(max_blk_bytes))) {
        return false;
    }
    if (cudaMemcpy(s.d_a, g_out_host, na * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) return false;

    const uint8_t * base_w = reinterpret_cast<const uint8_t *>(dev_w_ptr);
    const float one = 1.0f;
    for (int64_t r0 = 0; r0 < M; r0 += kRowBlk) {
        const int64_t mr = std::min<int64_t>(kRowBlk, M - r0);
        if (w_on_dev) {
            if (!launch_gpu_dequant_rows_to_f32(ggml_type_id, dev_w_ptr, r0, mr, K, s.d_b)) return false;
        } else {
            const size_t chunk_b = amp_exact_tensor_nbytes(wt, K, mr, 1);
            const size_t off_b   = direct_slice_offset_bytes(ggml_type_id, r0, K);
            if (chunk_b == 0 || cudaMemcpy(s.d_wslice, base_w + off_b, chunk_b, cudaMemcpyHostToDevice) != cudaSuccess) {
                return false;
            }
            if (!launch_gpu_dequant_rows_to_f32(ggml_type_id, s.d_wslice, 0, mr, K, s.d_b)) return false;
        }
        const float beta = (r0 == 0) ? 0.0f : 1.0f;
        if (cublasSgemm(s.handle, CUBLAS_OP_N, CUBLAS_OP_N,
                        (int) K, (int) T, (int) mr,
                        &one, s.d_b, (int) K, s.d_a + r0, (int) M, &beta, s.d_c, (int) K) != CUBLAS_STATUS_SUCCESS) {
            return false;
        }
    }
    return cudaMemcpy(g_in_host, s.d_c, nc * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess;
}

bool amp_yaqa_cuda_direct_mul_mat_bwd_dev(
        int ggml_type_id,
        const void * dev_w_ptr,
        const float * d_g_out,
        int64_t T, int64_t M, int64_t K,
        float * d_g_in,
        void * stream_ptr) {
    if (!d_g_out || !d_g_in || T <= 0 || M <= 0 || K <= 0 || T > INT32_MAX || M > INT32_MAX || K > INT32_MAX) return false;
    if (!is_supported_direct_bwd_type(ggml_type_id)) return false;
    const ggml_type wt = (ggml_type) ggml_type_id;
    if (amp_exact_tensor_nbytes(wt, K, M, 1) == 0) return false;
    const PtrKind pkind = classify_ptr(dev_w_ptr);
    if (pkind != PTR_DEV_CUR && pkind != PTR_HOST) return false;
    const bool w_on_dev = (pkind == PTR_DEV_CUR);
    const cudaStream_t st = static_cast<cudaStream_t>(stream_ptr);

    auto & s = get_scratch();
    std::lock_guard<std::mutex> lock(s.mu);
    if (!s.ensure_init()) return false;

    constexpr int64_t kRowBlk = 4096; // Multiple of 16 -> slab16 aligned
    const int64_t blk_rows = std::min<int64_t>(kRowBlk, M);
    const size_t nb = (size_t) blk_rows * (size_t) K;
    const size_t max_blk_bytes = amp_exact_tensor_nbytes(wt, K, blk_rows, 1);
    if (max_blk_bytes == 0) return false;
    if (!s.reserve(s.d_b, s.cap_b, nb) || (!w_on_dev && !s.reserve_bytes(max_blk_bytes))) {
        return false;
    }

    cudaStream_t prev_st = nullptr;
    (void) cublasGetStream(s.handle, &prev_st);
    const bool change_st = (st != prev_st);
    if (change_st && cublasSetStream(s.handle, st) != CUBLAS_STATUS_SUCCESS) return false;

    const uint8_t * base_w = reinterpret_cast<const uint8_t *>(dev_w_ptr);
    const float one = 1.0f;
    bool ok = true;
    for (int64_t r0 = 0; r0 < M; r0 += kRowBlk) {
        const int64_t mr = std::min<int64_t>(kRowBlk, M - r0);
        if (w_on_dev) {
            if (!launch_gpu_dequant_rows_to_f32(ggml_type_id, dev_w_ptr, r0, mr, K, s.d_b, st)) { ok = false; break; }
        } else {
            const size_t chunk_b = amp_exact_tensor_nbytes(wt, K, mr, 1);
            const size_t off_b   = direct_slice_offset_bytes(ggml_type_id, r0, K);
            if (chunk_b == 0 || cudaMemcpyAsync(s.d_wslice, base_w + off_b, chunk_b, cudaMemcpyHostToDevice, st) != cudaSuccess) {
                ok = false; break;
            }
            if (!launch_gpu_dequant_rows_to_f32(ggml_type_id, s.d_wslice, 0, mr, K, s.d_b, st)) { ok = false; break; }
        }
        const float beta = (r0 == 0) ? 0.0f : 1.0f;
        if (cublasSgemm(s.handle, CUBLAS_OP_N, CUBLAS_OP_N,
                        (int) K, (int) T, (int) mr,
                        &one, s.d_b, (int) K, d_g_out + r0, (int) M, &beta, d_g_in, (int) K) != CUBLAS_STATUS_SUCCESS) {
            ok = false; break;
        }
    }
    if (change_st) (void) cublasSetStream(s.handle, prev_st);
    return ok;
}

bool amp_yaqa_cuda_direct_mul_mat_id_bwd_dev(
        int ggml_type_id,
        const void * dev_w_ptr,
        int64_t M, int64_t K, int64_t E,
        size_t expert_byte_stride,
        const int32_t * active_exps,
        const int64_t * exp_offsets,
        int64_t n_active,
        const float * d_g_ex_all,
        float * d_gin_ex_all,
        void * stream_ptr) {
    if (!active_exps || !exp_offsets || !d_g_ex_all || !d_gin_ex_all ||
        M <= 0 || K <= 0 || M > INT32_MAX || K > INT32_MAX || E <= 0 || n_active <= 0 || n_active > E) {
        return false;
    }
    if (!is_supported_direct_bwd_type(ggml_type_id)) return false;
    const ggml_type wt = (ggml_type) ggml_type_id;
    const size_t min_slice_b = amp_exact_tensor_nbytes(wt, K, M, 1);
    if (min_slice_b == 0) return false;
    const PtrKind pkind = classify_ptr(dev_w_ptr);
    if (pkind != PTR_DEV_CUR && pkind != PTR_HOST) return false;
    const bool w_on_dev = (pkind == PTR_DEV_CUR);
    const size_t slice_b = (expert_byte_stride > 0) ? expert_byte_stride : min_slice_b;
    if (slice_b < min_slice_b || (uint64_t) E > SIZE_MAX / slice_b) return false;
    const int64_t total_ns = exp_offsets[n_active];
    if (exp_offsets[0] != 0 || total_ns <= 0 || total_ns > INT32_MAX) return false;
    for (int64_t ai = 0; ai < n_active; ++ai) {
        if (active_exps[ai] < 0 || active_exps[ai] >= E || exp_offsets[ai + 1] <= exp_offsets[ai]) {
            return false;
        }
    }

    const cudaStream_t st = static_cast<cudaStream_t>(stream_ptr);
    auto & s = get_scratch();
    std::lock_guard<std::mutex> lock(s.mu);
    if (!s.ensure_init()) return false;

    const size_t nb = (size_t) M * (size_t) K;
    if (!s.reserve(s.d_b, s.cap_b, nb) || (!w_on_dev && !s.reserve_bytes(min_slice_b))) {
        return false;
    }

    cudaStream_t prev_st = nullptr;
    (void) cublasGetStream(s.handle, &prev_st);
    const bool change_st = (st != prev_st);
    if (change_st && cublasSetStream(s.handle, st) != CUBLAS_STATUS_SUCCESS) return false;

    const uint8_t * base_w = reinterpret_cast<const uint8_t *>(dev_w_ptr);
    const float one = 1.0f, zero = 0.0f;
    bool ok = true;
    for (int64_t ai = 0; ai < n_active; ++ai) {
        const int32_t ex = active_exps[ai];
        const int64_t off = exp_offsets[ai];
        const int64_t ns  = exp_offsets[ai + 1] - off;
        const uint8_t * exp_host_or_dev = base_w + (size_t) ex * slice_b;
        const void * exp_ptr = exp_host_or_dev;
        if (!w_on_dev) {
            if (cudaMemcpyAsync(s.d_wslice, exp_host_or_dev, min_slice_b, cudaMemcpyHostToDevice, st) != cudaSuccess) {
                ok = false; break;
            }
            exp_ptr = s.d_wslice;
        }
        if (!launch_gpu_dequant_rows_to_f32(ggml_type_id, exp_ptr, 0, M, K, s.d_b, st)) {
            ok = false; break;
        }
        if (cublasSgemm(s.handle, CUBLAS_OP_N, CUBLAS_OP_N,
                        (int) K, (int) ns, (int) M,
                        &one, s.d_b, (int) K,
                        d_g_ex_all + (size_t) off * (size_t) M, (int) M,
                        &zero, d_gin_ex_all + (size_t) off * (size_t) K, (int) K) != CUBLAS_STATUS_SUCCESS) {
            ok = false; break;
        }
    }
    if (change_st) (void) cublasSetStream(s.handle, prev_st);
    return ok;
}

static bool valid_kl_targets(
        int32_t T, int32_t V, const std::vector<int32_t> & offsets, const std::vector<int32_t> & ids,
        const std::vector<float> & probs, const std::vector<float> & tail) {
    if (offsets.size() != (size_t) T + 1 || offsets.front() != 0 || (size_t) offsets.back() != ids.size() ||
        probs.size() != ids.size() || tail.size() != (size_t) T) return false;
    for (int32_t t = 0; t < T; ++t) {
        const int64_t n = (int64_t) offsets[t + 1] - offsets[t];
        if (n < 0 || n > V) return false;
    }
    for (int32_t id : ids) {
        if (id < 0 || id >= V) return false;
    }
    return true;
}

struct AmpGpuLogitPostOp {
    int32_t is_tanh;
    float   scale;
    float   bias;
};

struct AmpGpuLogitPostChain {
    int32_t n_ops;
    int32_t is_softcap; // 1 => closed-form y = c * tanh(s * u / c)
    double  soft_s;
    double  soft_c;
    AmpGpuLogitPostOp ops[AMP_MAX_LOGIT_POST_OPS];
};

static bool build_gpu_logit_post_chain(
        const std::vector<AmpLogitPostOp> * post_chain,
        AmpGpuLogitPostChain & out,
        bool & invertible_out) {
    out = {};
    invertible_out = true;
    if (!post_chain || post_chain->empty()) return false;
    if ((int) post_chain->size() > AMP_MAX_LOGIT_POST_OPS) return false;
    out.n_ops = (int32_t) post_chain->size();
    double s = 1.0, c = 0.0;
    if (amp_match_logit_softcap_chain(*post_chain, s, c)) {
        out.is_softcap = 1;
        out.soft_s     = s;
        out.soft_c     = c;
        invertible_out = (std::fabs(s) > 1e-12 && c > 0.0);
        return true;
    }
    for (size_t i = 0; i < post_chain->size(); ++i) {
        const auto & op = (*post_chain)[i];
        out.ops[i].is_tanh = op.is_tanh ? 1 : 0;
        out.ops[i].scale   = op.scale;
        out.ops[i].bias    = op.bias;
        if (!op.is_tanh && !(std::fabs(op.scale) > 1e-12f)) {
            invertible_out = false;
        }
    }
    return true;
}

// Applies exact post-chain backward (incl. closed-form Muse/Gemma softcap dL/du = s*(1 - (y/c)^2)*dL/dy)
// to d_gz [T, V] in-place. When d_u_raw [T, u_stride] is supplied, computes the exact forward derivative
// directly from raw pre-post-chain logits u (using sech^2, zero atanh saturation loss).
// Optionally accumulates output.weight row-scale grad: sum_t dL/du[t, v] * u[t, v].
__global__ void amp_logit_post_chain_bwd_kernel(
        const float * __restrict__ d_z_orig,
        float * __restrict__ d_gz,
        int32_t V,
        AmpGpuLogitPostChain chain,
        int32_t want_scale_grad,
        int32_t invertible,
        float * __restrict__ d_scale_grad,
        int32_t * __restrict__ d_saturated,
        const float * __restrict__ d_u_raw = nullptr,
        int64_t u_stride = 0) {
    const int32_t t = (int32_t) blockIdx.x;
    const size_t row_off = (size_t) t * (size_t) V;
    const float * y_row = d_z_orig + row_off;
    const float * u_row = d_u_raw ? (d_u_raw + (size_t) t * (size_t) (u_stride > 0 ? u_stride : (int64_t) V)) : nullptr;
    float * g_row = d_gz + row_off;
    const bool do_sg = (want_scale_grad != 0 && (u_row != nullptr || invertible != 0) && d_scale_grad != nullptr);
    for (int32_t v = (int32_t) threadIdx.x; v < V; v += (int32_t) blockDim.x) {
        double m = 1.0;
        double u = 0.0;
        bool sat = false;
        if (u_row != nullptr) {
            const double u0 = (double) u_row[v];
            u = u0;
            if (chain.is_softcap) {
                const double s = chain.soft_s;
                const double c = chain.soft_c;
                const double z = (s / c) * u0;
                const double az = fabs(z);
                if (az > 300.0) {
                    m = 0.0;
                } else {
                    const double sech = 1.0 / cosh(z);
                    m = s * (sech * sech);
                }
            } else {
                double cur = u0;
                for (int32_t k = 0; k < chain.n_ops; ++k) {
                    const AmpGpuLogitPostOp & op = chain.ops[k];
                    if (op.is_tanh) {
                        const double az = fabs(cur);
                        if (az > 300.0) {
                            m = 0.0;
                            cur = (cur > 0.0) ? 1.0 : -1.0;
                        } else {
                            const double sech = 1.0 / cosh(cur);
                            m *= sech * sech;
                            cur = tanh(cur);
                        }
                    } else {
                        m *= (double) op.scale;
                        cur = cur * (double) op.scale + (double) op.bias;
                    }
                }
            }
        } else {
            const double y0 = (double) y_row[v];
            u = y0;
            if (chain.is_softcap) {
                const double s = chain.soft_s;
                const double c = chain.soft_c;
                const double yc_raw = y0 / c;
                const double yc = fmin(1.0, fmax(-1.0, yc_raw));
                m = s * (1.0 - yc * yc);
                if (do_sg) {
                    if (!(fabs(yc_raw) < 0.9999)) {
                        sat = true;
                    } else {
                        u = (c / s) * atanh(yc_raw);
                    }
                }
            } else {
                for (int32_t k = chain.n_ops - 1; k >= 0; --k) {
                    const AmpGpuLogitPostOp & op = chain.ops[k];
                    if (op.is_tanh) {
                        const double y_cl = fmin(1.0, fmax(-1.0, u));
                        m *= 1.0 - y_cl * y_cl;
                        if (do_sg) {
                            if (!(fabs(u) < 0.9999)) {
                                sat = true;
                            } else {
                                u = atanh(u);
                            }
                        } else {
                            u = atanh(fmin(1.0 - 1e-15, fmax(-1.0 + 1e-15, y_cl)));
                        }
                    } else {
                        m *= (double) op.scale;
                        u = (op.scale != 0.0f) ? (u - (double) op.bias) / (double) op.scale : 0.0;
                    }
                }
            }
        }
        const float g_new = (float) ((double) g_row[v] * m);
        g_row[v] = g_new;
        if (do_sg) {
            if (sat) {
                if (d_saturated) atomicExch(d_saturated, 1);
            } else {
                atomicAdd(&d_scale_grad[v], (float) ((double) g_new * u));
            }
        }
    }
}

bool amp_yaqa_cuda_logit_post_chain_backward(
        const std::vector<AmpLogitPostOp> & ops,
        const float * logits_host,
        float * g_host,
        int64_t n_tok,
        int64_t n_vocab,
        float * g_scale_out_host,
        bool * scale_grad_valid_out,
        const float * raw_u_host,
        int64_t raw_u_stride) {
    if (scale_grad_valid_out) *scale_grad_valid_out = true;
    if (ops.empty() || (!logits_host && !raw_u_host) || !g_host || n_tok <= 0 || n_vocab <= 0 ||
        n_tok > INT32_MAX || n_vocab > INT32_MAX) {
        return false;
    }
    if ((int) ops.size() > AMP_MAX_LOGIT_POST_OPS) return false;
    const int64_t u_stride = (raw_u_stride > 0) ? raw_u_stride : n_vocab;
    if (raw_u_host && u_stride < n_vocab) return false;
    AmpGpuLogitPostChain chain{};
    bool invertible = true;
    if (!build_gpu_logit_post_chain(&ops, chain, invertible)) return false;

    const size_t n_tot = (size_t) n_tok * (size_t) n_vocab;
    const size_t n_u   = raw_u_host ? ((size_t) n_tok * (size_t) u_stride) : 0u;
    auto & s = get_scratch();
    std::lock_guard<std::mutex> lock(s.mu);
    if (!s.ensure_init()) return false;
    if (!s.reserve(s.d_z_orig, s.cap_z_orig, std::max(n_tot, n_u)) ||
        !s.reserve(s.d_a, s.cap_a, n_tot) ||
        !s.reserve(s.d_aux3, s.cap_aux3, 2u) ||
        (g_scale_out_host && !s.reserve(s.d_lm_sg, s.cap_lm_sg, (size_t) n_vocab))) {
        return false;
    }
    int32_t * d_sat = reinterpret_cast<int32_t *>(s.d_aux3);
    const float * d_u_ptr = nullptr;
    if (raw_u_host) {
        if (cudaMemcpy(s.d_z_orig, raw_u_host, n_u * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) return false;
        d_u_ptr = s.d_z_orig;
    } else {
        if (cudaMemcpy(s.d_z_orig, logits_host, n_tot * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) return false;
    }
    if (cudaMemcpy(s.d_a, g_host, n_tot * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemset(d_sat, 0, sizeof(int32_t)) != cudaSuccess ||
        (g_scale_out_host && cudaMemset(s.d_lm_sg, 0, (size_t) n_vocab * sizeof(float)) != cudaSuccess)) {
        return false;
    }
    const bool want_sg = (g_scale_out_host != nullptr);
    amp_logit_post_chain_bwd_kernel<<<(int32_t) n_tok, 256>>>(
        s.d_z_orig, s.d_a, (int32_t) n_vocab, chain,
        want_sg ? 1 : 0, invertible ? 1 : 0,
        want_sg ? s.d_lm_sg : nullptr, d_sat,
        d_u_ptr, u_stride);
    if (cudaGetLastError() != cudaSuccess) return false;
    if (cudaMemcpy(g_host, s.d_a, n_tot * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) return false;
    int32_t h_sat = 0;
    if (cudaMemcpy(&h_sat, d_sat, sizeof(int32_t), cudaMemcpyDeviceToHost) != cudaSuccess) return false;
    const bool sg_valid = (raw_u_host != nullptr) || (invertible && (h_sat == 0));
    if (scale_grad_valid_out) *scale_grad_valid_out = sg_valid;
    if (want_sg && sg_valid) {
        if (cudaMemcpy(g_scale_out_host, s.d_lm_sg, (size_t) n_vocab * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
            return false;
        }
    }
    return true;
}

bool amp_yaqa_cuda_logit_grad_and_lm_head(
        const float * const * logit_ptrs_host,
        const AmpReverseTape::CudaLogitTargets & targets,
        int lm_head_type_id,
        const void * lm_head_dev_ptr,
        int64_t K_embd,
        float * G_embd_host,
        double * loss_sum_out,
        float * g_scale_out_host,
        const std::vector<AmpLogitPostOp> * post_chain,
        bool * scale_grad_valid_out,
        const float * raw_u_dev_ptr,
        const float * raw_u_host_ptr,
        int64_t raw_u_stride) {
    if (scale_grad_valid_out) *scale_grad_valid_out = true;
    if (!logit_ptrs_host || !G_embd_host || !loss_sum_out || targets.n_tok <= 0 || targets.n_vocab <= 0 || K_embd <= 0) {
        return false;
    }
    if (K_embd > INT32_MAX || !is_supported_direct_bwd_type(lm_head_type_id)) return false;
    if (post_chain && !post_chain->empty() && (int) post_chain->size() > AMP_MAX_LOGIT_POST_OPS) return false;
    AmpGpuLogitPostChain gpu_post_chain{};
    bool post_chain_invertible = true;
    const bool has_post_chain = build_gpu_logit_post_chain(post_chain, gpu_post_chain, post_chain_invertible);
    if (post_chain && !post_chain->empty() && !has_post_chain) return false;
    const ggml_type lm_wt = (ggml_type) lm_head_type_id;
    if (amp_exact_tensor_nbytes(lm_wt, K_embd, targets.n_vocab, 1) == 0) return false;
    if (!valid_kl_targets(targets.n_tok, targets.n_vocab, targets.offsets, targets.ids, targets.probs, targets.p_tail) ||
        targets.mode < 0 || targets.mode > 4 || !(targets.rev_kl_w >= 0.0 && targets.rev_kl_w <= 1.0)) return false;
    const PtrKind pkind = classify_ptr(lm_head_dev_ptr);
    if (pkind != PTR_DEV_CUR && pkind != PTR_HOST) return false;
    const bool w_on_dev = (pkind == PTR_DEV_CUR);

    const int32_t T = targets.n_tok;
    const int32_t V = targets.n_vocab;
    int32_t max_nt = 0;
    for (int32_t t = 0; t < T; ++t) {
        max_nt = std::max(max_nt, targets.offsets[(size_t) t + 1u] - targets.offsets[(size_t) t]);
    }
    const bool is_soft = (targets.mode == 4);
    if (is_soft) {
        if ((int32_t) targets.soft_theta_t.size() != T ||
            targets.soft_logits_shifted.size() != targets.ids.size() ||
            targets.soft_k <= 0 || targets.soft_k >= 127) {
            return false;
        }
        if (targets.anti_collapse_kl > 0.0) {
            if (!valid_kl_targets(T, V, targets.soft_anchor_offsets, targets.soft_anchor_ids,
                                  targets.soft_anchor_probs, targets.soft_anchor_p_tail)) {
                return false;
            }
        }
    }
    const bool need_z_orig = is_soft || (max_nt > 1024) || has_post_chain;

    auto & s = get_scratch();
    std::lock_guard<std::mutex> lock(s.mu);
    if (!s.ensure_init()) return false;

    const size_t n_gz = (size_t) T * (size_t) V;
    constexpr int64_t kVocabBlk = 8192;
    const int64_t mr_cap = std::min<int64_t>(kVocabBlk, V);
    const size_t n_wb = (size_t) mr_cap * (size_t) K_embd;
    const size_t n_ge = (size_t) T * (size_t) K_embd;
    const size_t max_blk_bytes = amp_exact_tensor_nbytes(lm_wt, K_embd, mr_cap, 1);
    if (max_blk_bytes == 0) return false;

    const size_t n_off = targets.offsets.size();
    const size_t n_ids = std::max<size_t>(1, targets.ids.size());
    const bool has_klc = (targets.mode == 2 && (int32_t) targets.kl_counts.size() == T);
    const size_t n_klc = has_klc ? (size_t) T : 0u;
    const bool has_anc = is_soft && targets.anti_collapse_kl > 0.0 && !targets.soft_anchor_offsets.empty();
    const size_t n_aoff = has_anc ? targets.soft_anchor_offsets.size() : 0u;
    const size_t n_aids = has_anc ? std::max<size_t>(1, targets.soft_anchor_ids.size()) : 0u;
    const size_t n_aux_ints = n_off + n_ids + n_klc + n_aoff + n_aids;
    const bool has_tw = !targets.token_w.empty();
    if (has_tw && (int32_t) targets.token_w.size() != T) return false;
    const size_t n_soft_ls = is_soft ? n_ids : 0u;
    const size_t n_soft_th = is_soft ? (size_t) T : 0u;
    const size_t n_aprb    = has_anc ? n_aids : 0u;
    const size_t n_aptl    = has_anc ? (size_t) T : 0u;
    const size_t n_aux_flts = n_ids + (size_t) T + (has_tw ? (size_t) T : 0u) + n_soft_ls + n_soft_th + n_aprb + n_aptl;
    const size_t n_loss_f32 = (size_t) T * 2u;

    if (!s.reserve(s.d_a, s.cap_a, n_gz) ||
        !s.reserve(s.d_b, s.cap_b, n_wb) ||
        !s.reserve(s.d_c, s.cap_c, n_ge) ||
        !s.reserve(s.d_aux1, s.cap_aux1, n_aux_ints) ||
        !s.reserve(s.d_aux2, s.cap_aux2, n_aux_flts) ||
        !s.reserve(s.d_aux3, s.cap_aux3, n_loss_f32) ||
        (need_z_orig && !s.reserve(s.d_z_orig, s.cap_z_orig, n_gz)) ||
        (g_scale_out_host && !s.reserve(s.d_lm_sg, s.cap_lm_sg, (size_t) V)) ||
        (!w_on_dev && !s.reserve_bytes(max_blk_bytes))) {
        return false;
    }

    float * d_logits_in = is_soft ? s.d_z_orig : s.d_a;
    // Fast path when llama_get_logits_ith is contiguous (always true in llama.cpp batch decode!)
    bool contig = (logit_ptrs_host[0] != nullptr);
    for (int32_t t = 1; t < T && contig; ++t) {
        if (logit_ptrs_host[t] != logit_ptrs_host[0] + (size_t) t * (size_t) V) contig = false;
    }
    if (contig) {
        if (cudaMemcpy(d_logits_in, logit_ptrs_host[0], n_gz * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) return false;
    } else {
        for (int32_t t = 0; t < T; ++t) {
            if (!logit_ptrs_host[t]) return false;
            if (cudaMemcpy(d_logits_in + (size_t) t * (size_t) V, logit_ptrs_host[t], (size_t) V * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) return false;
        }
    }
    if (!is_soft && need_z_orig) {
        if (cudaMemcpy(s.d_z_orig, s.d_a, n_gz * sizeof(float), cudaMemcpyDeviceToDevice) != cudaSuccess) return false;
    }

    int32_t * d_off  = reinterpret_cast<int32_t *>(s.d_aux1);
    int32_t * d_ids  = d_off + n_off;
    int32_t * d_klc  = has_klc ? (d_ids + n_ids) : nullptr;
    int32_t * d_aoff = has_anc ? (d_ids + n_ids + n_klc) : nullptr;
    int32_t * d_aids = has_anc ? (d_aoff + n_aoff) : nullptr;

    float * d_prb   = s.d_aux2;
    float * d_ptl   = d_prb + n_ids;
    float * d_tw    = has_tw ? (d_ptl + (size_t) T) : nullptr;
    float * d_sls   = is_soft ? (d_ptl + (size_t) T + (has_tw ? (size_t) T : 0u)) : nullptr;
    float * d_sth   = is_soft ? (d_sls + n_soft_ls) : nullptr;
    float * d_aprb  = has_anc ? (d_sth + n_soft_th) : nullptr;
    float * d_aptl  = has_anc ? (d_aprb + n_aprb) : nullptr;
    double * d_los  = reinterpret_cast<double *>(s.d_aux3);
    float * d_sg    = g_scale_out_host ? s.d_lm_sg : nullptr;

    if (cudaMemcpy(d_off, targets.offsets.data(), n_off * sizeof(int32_t), cudaMemcpyHostToDevice) != cudaSuccess ||
        (!targets.ids.empty() && cudaMemcpy(d_ids, targets.ids.data(), targets.ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice) != cudaSuccess) ||
        (has_klc && cudaMemcpy(d_klc, targets.kl_counts.data(), n_klc * sizeof(int32_t), cudaMemcpyHostToDevice) != cudaSuccess) ||
        (!targets.probs.empty() && cudaMemcpy(d_prb, targets.probs.data(), targets.probs.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) ||
        cudaMemcpy(d_ptl, targets.p_tail.data(), (size_t) T * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess ||
        (has_tw && cudaMemcpy(d_tw, targets.token_w.data(), (size_t) T * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) ||
        (is_soft && !targets.soft_logits_shifted.empty() &&
         cudaMemcpy(d_sls, targets.soft_logits_shifted.data(), targets.soft_logits_shifted.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) ||
        (is_soft && cudaMemcpy(d_sth, targets.soft_theta_t.data(), (size_t) T * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) ||
        (has_anc && cudaMemcpy(d_aoff, targets.soft_anchor_offsets.data(), n_aoff * sizeof(int32_t), cudaMemcpyHostToDevice) != cudaSuccess) ||
        (has_anc && !targets.soft_anchor_ids.empty() &&
         cudaMemcpy(d_aids, targets.soft_anchor_ids.data(), targets.soft_anchor_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice) != cudaSuccess) ||
        (has_anc && !targets.soft_anchor_probs.empty() &&
         cudaMemcpy(d_aprb, targets.soft_anchor_probs.data(), targets.soft_anchor_probs.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) ||
        (has_anc && cudaMemcpy(d_aptl, targets.soft_anchor_p_tail.data(), (size_t) T * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) ||
        (d_sg && cudaMemset(d_sg, 0, (size_t) V * sizeof(float)) != cudaSuccess)) {
        return false;
    }

    float * d_sg_logit = (has_post_chain ? nullptr : d_sg);
    if (is_soft) {
        amp_soft_ear20_logit_grad_kernel<<<T, 256>>>(
            s.d_z_orig, s.d_a, V, targets.soft_k, targets.inv_temp, targets.soft_beta,
            targets.smooth_eps, targets.cutoff_margin_w, targets.anti_collapse_kl,
            d_off, d_ids, d_prb, d_sls, d_sth, d_aoff, d_aids, d_aprb, d_aptl, d_tw, d_sg_logit, d_los);
    } else {
        amp_lumped_logit_grad_kernel<<<T, 256>>>(
            s.d_a, need_z_orig ? s.d_z_orig : nullptr, V, targets.mode, targets.inv_temp, targets.smooth_eps,
            targets.hybrid_ear_w, targets.hybrid_ear_n, targets.rev_kl_w,
            d_off, d_klc, d_ids, d_prb, d_ptl, d_tw, d_sg_logit, d_los);
    }
    if (cudaGetLastError() != cudaSuccess) return false;

    std::vector<double> h_loss((size_t) T, 0.0);
    if (cudaMemcpy(h_loss.data(), d_los, (size_t) T * sizeof(double), cudaMemcpyDeviceToHost) != cudaSuccess) return false;
    double lsum = 0.0;
    for (int32_t t = 0; t < T; ++t) {
        if (h_loss[(size_t) t] < 0.0 || !std::isfinite(h_loss[(size_t) t])) return false;
        lsum += has_tw ? (double) targets.token_w[(size_t) t] * h_loss[(size_t) t] : h_loss[(size_t) t];
    }
    if (has_tw) {
        amp_tmask_row_scale_kernel<<<T, 256>>>(s.d_a, V, d_tw);
        if (cudaGetLastError() != cudaSuccess) return false;
    }

    bool sg_valid = true;
    if (has_post_chain) {
        const int64_t u_stride = (raw_u_stride > 0) ? raw_u_stride : (int64_t) V;
        const float * d_u_ptr = raw_u_dev_ptr;
        float * d_u_owned = nullptr;
        if (!d_u_ptr && raw_u_host_ptr && u_stride >= V) {
            const size_t n_u = (size_t) T * (size_t) u_stride;
            if (cudaMalloc(&d_u_owned, n_u * sizeof(float)) == cudaSuccess && d_u_owned) {
                if (cudaMemcpy(d_u_owned, raw_u_host_ptr, n_u * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess) {
                    d_u_ptr = d_u_owned;
                } else {
                    cudaFree(d_u_owned);
                    d_u_owned = nullptr;
                }
            }
        }
        // s.d_aux3 (size >= 2 floats) is unused after h_loss copy; reuse first 4 bytes as saturated flag.
        int32_t * d_sat = reinterpret_cast<int32_t *>(s.d_aux3);
        if (cudaMemset(d_sat, 0, sizeof(int32_t)) != cudaSuccess) {
            if (d_u_owned) cudaFree(d_u_owned);
            return false;
        }
        amp_logit_post_chain_bwd_kernel<<<T, 256>>>(
            s.d_z_orig, s.d_a, V, gpu_post_chain,
            d_sg ? 1 : 0, post_chain_invertible ? 1 : 0,
            d_sg, d_sat,
            d_u_ptr, u_stride);
        if (d_u_owned) {
            cudaDeviceSynchronize();
            cudaFree(d_u_owned);
            d_u_owned = nullptr;
        }
        if (cudaGetLastError() != cudaSuccess) return false;
        int32_t h_sat = 0;
        if (cudaMemcpy(&h_sat, d_sat, sizeof(int32_t), cudaMemcpyDeviceToHost) != cudaSuccess) return false;
        sg_valid = (d_u_ptr != nullptr) || (post_chain_invertible && (h_sat == 0));
        if (scale_grad_valid_out) *scale_grad_valid_out = sg_valid;
    }

    if (d_sg && sg_valid && cudaMemcpy(g_scale_out_host, d_sg, (size_t) V * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
        return false;
    }

    // Stream lm_head from GPU VRAM (or host-staged via d_wslice) into d_b and accumulate d_Gz @ d_b -> d_c [T, K_embd]
    const uint8_t * base_lm = reinterpret_cast<const uint8_t *>(lm_head_dev_ptr);
    const float one = 1.0f;
    for (int64_t v0 = 0; v0 < V; v0 += kVocabBlk) {
        const int64_t mr = std::min<int64_t>(kVocabBlk, (int64_t) V - v0);
        if (w_on_dev) {
            if (!launch_gpu_dequant_rows_to_f32(lm_head_type_id, lm_head_dev_ptr, v0, mr, K_embd, s.d_b)) return false;
        } else {
            const size_t chunk_b = amp_exact_tensor_nbytes(lm_wt, K_embd, mr, 1);
            const size_t off_b   = direct_slice_offset_bytes(lm_head_type_id, v0, K_embd);
            if (chunk_b == 0 || cudaMemcpy(s.d_wslice, base_lm + off_b, chunk_b, cudaMemcpyHostToDevice) != cudaSuccess) {
                return false;
            }
            if (!launch_gpu_dequant_rows_to_f32(lm_head_type_id, s.d_wslice, 0, mr, K_embd, s.d_b)) return false;
        }
        const float beta = (v0 == 0) ? 0.0f : 1.0f;
        if (cublasSgemm(s.handle, CUBLAS_OP_N, CUBLAS_OP_N,
                        (int) K_embd, (int) T, (int) mr,
                        &one, s.d_b, (int) K_embd, s.d_a + v0, (int) V, &beta, s.d_c, (int) K_embd) != CUBLAS_STATUS_SUCCESS) {
            return false;
        }
    }

    if (cudaMemcpy(G_embd_host, s.d_c, n_ge * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) return false;
    *loss_sum_out = lsum;
    return true;
}

bool amp_yaqa_cuda_flash_attn_bwd(
        const float * Q_host,
        const float * K_host,
        const float * V_host,
        const float * mask_host_opt,
        const float * g_out_host,
        int64_t T, int64_t kv_len,
        int64_t n_h, int64_t n_h_kv,
        int64_t d, int64_t dv,
        float scale,
        int64_t pos_off,
        float * gq_host,
        float * gk_host,
        float * gv_host,
        float softcap, float max_bias) {
    if (!Q_host || !K_host || !V_host || !g_out_host || !gq_host || !gk_host || !gv_host) return false;
    if (T <= 0 || T > INT32_MAX || kv_len <= 0 || n_h <= 0 || n_h > 65535 || n_h_kv <= 0 || (n_h % n_h_kv) != 0 || d <= 0 || dv <= 0 || d > 512 || dv > 512) {
        return false;
    }
    auto & s = get_scratch();
    std::lock_guard<std::mutex> lock(s.mu);
    if (!s.ensure_init()) return false;

    const size_t nq = (size_t) (n_h * T * d);
    const size_t nk = (size_t) (n_h_kv * kv_len * d);
    const size_t nv = (size_t) (n_h_kv * kv_len * dv);
    const size_t no = (size_t) (T * n_h * dv);
    const size_t nm = mask_host_opt ? (size_t) (T * kv_len) : 0u;

    const size_t in_tot  = nq + nk + nv + no + nm;
    const size_t out_tot = nq + nk + nv;
    if (!s.reserve(s.d_a, s.cap_a, in_tot) || !s.reserve(s.d_c, s.cap_c, out_tot)) return false;

    float * d_Q  = s.d_a;
    float * d_K  = d_Q + nq;
    float * d_V  = d_K + nk;
    float * d_go = d_V + nv;
    float * d_mk = mask_host_opt ? (d_go + no) : nullptr;

    float * d_gq = s.d_c;
    float * d_gk = d_gq + nq;
    float * d_gv = d_gk + nk;

    if (cudaMemcpy(d_Q,  Q_host,     nq * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(d_K,  K_host,     nk * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(d_V,  V_host,     nv * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(d_go, g_out_host, no * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess ||
        (d_mk && cudaMemcpy(d_mk, mask_host_opt, nm * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess)) {
        return false;
    }
    if (cudaMemset(d_gk, 0, (nk + nv) * sizeof(float)) != cudaSuccess) return false;

    dim3 grid((unsigned int) T, (unsigned int) n_h);
    if (d <= 256 && dv <= 256) {
        amp_flash_attn_bwd_kernel_t<256><<<grid, 256>>>(
            d_Q, d_K, d_V, d_mk, d_go,
            T, kv_len, n_h, n_h_kv, d, dv, scale, pos_off, softcap, max_bias,
            d_gq, d_gk, d_gv);
    } else {
        amp_flash_attn_bwd_kernel_t<512><<<grid, 256>>>(
            d_Q, d_K, d_V, d_mk, d_go,
            T, kv_len, n_h, n_h_kv, d, dv, scale, pos_off, softcap, max_bias,
            d_gq, d_gk, d_gv);
    }
    if (cudaGetLastError() != cudaSuccess) return false;

    if (cudaMemcpy(gq_host, d_gq, nq * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess ||
        cudaMemcpy(gk_host, d_gk, nk * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess ||
        cudaMemcpy(gv_host, d_gv, nv * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
        return false;
    }
    return true;
}

namespace {

// 512-bin histogram over [mx - 25.6, mx] (bin width 0.05; bin 511 catches everything < mx - 25.6).
// 1 block per token (256 threads): 3 streaming coalesced reads -> exact FP64 mx, inv_se, and <= max_cand candidates!
__global__ void amp_extract_teacher_topk_kernel(
        const float * __restrict__ d_logits,
        int32_t n_vocab,
        int32_t top_k_cap,
        int32_t max_cand,
        float * __restrict__ d_mx,
        double * __restrict__ d_inv_se,
        int32_t * __restrict__ d_cnt,
        uint8_t * __restrict__ d_overflow,
        int32_t * __restrict__ d_cand_ids,
        float * __restrict__ d_cand_vals) {
    const int32_t t = (int32_t) blockIdx.x;
    const int tid = (int) threadIdx.x;
    const float * z = d_logits + (size_t) t * (size_t) n_vocab;

    __shared__ double   sm_red[256];
    __shared__ uint32_t sm_hist[512];
    __shared__ int32_t  sm_bcut;
    __shared__ int32_t  sm_total_cand;
    __shared__ int32_t  sm_write_pos;

    // Pass 1: exact max
    double local_mx = -1e30;
    for (int32_t v = tid; v < n_vocab; v += 256) {
        const float zv = z[v];
        const double dv = isfinite(zv) ? (double) zv : -1e30;
        if (dv > local_mx) local_mx = dv;
    }
    sm_red[tid] = local_mx;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s && sm_red[tid + s] > sm_red[tid]) sm_red[tid] = sm_red[tid + s];
        __syncthreads();
    }
    const double mx = sm_red[0];

    // Zero histogram
    for (int b = tid; b < 512; b += 256) sm_hist[b] = 0u;
    __syncthreads();

    // Pass 2: exact FP64 sum-exp + 512-bin logit histogram
    double local_se = 0.0;
    for (int32_t v = tid; v < n_vocab; v += 256) {
        const float zv = z[v];
        const double dv = isfinite(zv) ? (double) zv : -1e30;
        const double diff = dv - mx; // <= 0
        local_se += exp(diff);
        int b = (int) (-diff * 20.0); // bin width = 0.05
        if (b < 0) b = 0;
        if (b > 511) b = 511;
        atomicAdd(&sm_hist[b], 1u);
    }
    sm_red[tid] = local_se;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) sm_red[tid] += sm_red[tid + s];
        __syncthreads();
    }
    const double inv_se = 1.0 / fmax(sm_red[0], 1e-30);
    if (tid == 0) {
        d_mx[t]     = (float) mx;
        d_inv_se[t] = inv_se;
        int32_t acc = 0;
        int32_t bc = 511;
        for (int b = 0; b < 512; ++b) {
            acc += (int32_t) sm_hist[b];
            if (acc >= top_k_cap) {
                bc = b;
                break;
            }
        }
        sm_bcut       = bc;
        sm_total_cand = acc;
        sm_write_pos  = 0;
    }
    __syncthreads();

    const int32_t bc = sm_bcut;
    if (bc >= 511 || sm_total_cand > max_cand) {
        if (tid == 0) {
            d_cnt[t]      = 0;
            d_overflow[t] = 1u;
        }
        return;
    }

    int32_t * out_ids  = d_cand_ids  + (size_t) t * (size_t) max_cand;
    float *   out_vals = d_cand_vals + (size_t) t * (size_t) max_cand;

    // Pass 3: collect all tokens with bin <= bc
    for (int32_t v = tid; v < n_vocab; v += 256) {
        const float zv = z[v];
        const double dv = isfinite(zv) ? (double) zv : -1e30;
        const double diff = dv - mx;
        int b = (int) (-diff * 20.0);
        if (b < 0) b = 0;
        if (b > 511) b = 511;
        if (b <= bc) {
            const int32_t pos = atomicAdd(&sm_write_pos, 1);
            if (pos < max_cand) {
                out_ids[pos]  = v;
                out_vals[pos] = (float) dv;
            }
        }
    }
    __syncthreads();
    if (tid == 0) {
        const int32_t got = sm_write_pos;
        if (got > max_cand || got < top_k_cap) {
            d_cnt[t]      = 0;
            d_overflow[t] = 1u;
        } else {
            d_cnt[t]      = got;
            d_overflow[t] = 0u;
        }
    }
}

// GPU validation kernel: computes exact loss (mode 0/1/2), val_kl (teacher top-256), EAR@50 (teacher top-50),
// and extracts exact student top-K (top_k <= 64) logits/IDs for exact host sampler_ear.
__global__ void amp_eval_val_batch_kernel(
        const float * __restrict__ d_logits,
        int32_t n_vocab,
        int32_t mode,
        double inv_temp,
        double smooth_eps,
        double hybrid_ear_w,
        int32_t hybrid_ear_n,
        double rev_w,
        const int32_t * __restrict__ loss_off,
        const int32_t * __restrict__ loss_klc,
        const int32_t * __restrict__ loss_ids,
        const float * __restrict__ loss_probs,
        const float * __restrict__ loss_ptail,
        const int32_t * __restrict__ kl_off,
        const int32_t * __restrict__ kl_ids,
        const float * __restrict__ kl_probs,
        const float * __restrict__ kl_ptail,
        const float * __restrict__ t_lshift50,
        const int32_t * __restrict__ t_ids50,
        const int32_t * __restrict__ t_n50,
        int32_t sampler_top_k,
        double * __restrict__ out_loss,
        double * __restrict__ out_kl,
        double * __restrict__ out_ear50,
        int32_t * __restrict__ out_stu_ids,
        float * __restrict__ out_stu_vals,
        uint8_t * __restrict__ out_stu_overflow) {
    const int32_t t = (int32_t) blockIdx.x;
    const int tid = (int) threadIdx.x;
    const float * z = d_logits + (size_t) t * (size_t) n_vocab;

    __shared__ double   sm_r1[256];
    __shared__ double   sm_r2[256];
    __shared__ double   sm_r3[256];
    __shared__ int      sm_bad;
    __shared__ uint32_t sm_hist[512];
    __shared__ int32_t  sm_bcut;
    __shared__ int32_t  sm_tcand;
    __shared__ int32_t  sm_wpos;
    __shared__ int32_t  sm_cids[256];
    __shared__ float    sm_cvals[256];

    if (tid == 0) sm_bad = 0;
    for (int b = tid; b < 512; b += 256) sm_hist[b] = 0u;
    __syncthreads();

    // Pass 1: max logit (temp=1) + finiteness
    double l_mx = -1e30;
    int bad = 0;
    for (int32_t v = tid; v < n_vocab; v += 256) {
        const float zv = z[v];
        if (!isfinite(zv)) { bad = 1; break; }
        if ((double) zv > l_mx) l_mx = (double) zv;
    }
    if (bad) atomicExch(&sm_bad, 1);
    sm_r1[tid] = l_mx;
    __syncthreads();
    if (sm_bad) {
        if (tid == 0) {
            out_loss[t] = -1.0; out_kl[t] = -1.0; out_ear50[t] = 0.0; out_stu_overflow[t] = 1u;
        }
        return;
    }
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s && sm_r1[tid + s] > sm_r1[tid]) sm_r1[tid] = sm_r1[tid + s];
        __syncthreads();
    }
    const double mx1 = sm_r1[0];
    const double mxT = mx1 * inv_temp;
    const bool same_temp = (fabs(inv_temp - 1.0) < 1e-9);
    __syncthreads(); // every thread has read the reduced value before the scratch is reused (race: warp 0 overwrote it)

    // Pass 2: FP64 sum-exp (temp=1 and inv_temp) + 512-bin histogram for student top-K
    double l_se1 = 0.0, l_seT = 0.0;
    for (int32_t v = tid; v < n_vocab; v += 256) {
        const double zv = (double) z[v];
        const double d1 = zv - mx1;
        const double e1 = exp(d1);
        l_se1 += e1;
        l_seT += same_temp ? e1 : exp(zv * inv_temp - mxT);
        int b = (int) (-d1 * 20.0);
        if (b < 0) b = 0;
        if (b > 511) b = 511;
        atomicAdd(&sm_hist[b], 1u);
    }
    sm_r1[tid] = l_se1;
    sm_r2[tid] = l_seT;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) { sm_r1[tid] += sm_r1[tid + s]; sm_r2[tid] += sm_r2[tid + s]; }
        __syncthreads();
    }
    const double lse1 = mx1 + log(fmax(sm_r1[0], 1e-30));
    const double lseT = mxT + log(fmax(sm_r2[0], 1e-30));
    __syncthreads(); // every thread has read the reduced value before the scratch is reused (race: warp 0 overwrote it)

    // 1) Target polish loss (mode 0/1/2/3)
    const int32_t loff = loss_off[t];
    const int32_t ln   = loss_off[t + 1] - loff;
    const double lpt   = (double) loss_ptail[t];
    if (mode == 0 || mode == 3) {
        const double wr = mode == 3 ? rev_w : 0.0;
        double a_kl = 0.0, a_q = 0.0, a_rev = 0.0;
        for (int32_t i = tid; i < ln; i += 256) {
            const int32_t vid = loss_ids[loff + i];
            const double pt = (double) loss_probs[loff + i];
            const double lp = (double) z[vid] * inv_temp - lseT;
            const double qv = exp(lp);
            a_q += qv;
            if (pt > 1e-30) a_kl += pt * (log(pt) - lp);
            if (wr > 0.0 && qv > 0.0) a_rev += qv * (lp - log(fmax(pt, AmpReverseTape::REV_KL_P_FLOOR)));
        }
        sm_r1[tid] = a_kl; sm_r2[tid] = a_q; sm_r3[tid] = a_rev;
        __syncthreads();
        for (int s = 128; s > 0; s >>= 1) {
            if (tid < s) { sm_r1[tid] += sm_r1[tid + s]; sm_r2[tid] += sm_r2[tid + s]; sm_r3[tid] += sm_r3[tid + s]; }
            __syncthreads();
        }
        const double qt = amp_kl_tail_mass(sm_r2[0], lpt > 1e-15 || wr > 0.0, z, n_vocab, inv_temp, lseT, loss_ids + loff, ln);
        if (tid == 0) {
            double kt = sm_r1[0] + ((lpt > 1e-15) ? (lpt * log(lpt / qt)) : 0.0);
            if (wr > 0.0) {
                const double rt = sm_r3[0] + qt * (log(qt) - log(fmax(lpt, AmpReverseTape::REV_KL_P_FLOOR)));
                kt = (1.0 - wr) * kt + wr * rt;
            }
            out_loss[t] = fmax(0.0, kt);
        }
    } else if (mode == 1) {
        const double eps = fmax(1e-7, smooth_eps), eps2 = eps * eps;
        double a_l = 0.0, a_q = 0.0;
        for (int32_t i = tid; i < ln; i += 256) {
            const int32_t vid = loss_ids[loff + i];
            const double pt = (double) loss_probs[loff + i];
            const double qv = exp((double) z[vid] * inv_temp - lseT);
            const double d = qv - pt;
            a_l += 0.5 * (sqrt(d * d + eps2) - eps);
            a_q += qv;
        }
        sm_r1[tid] = a_l; sm_r2[tid] = a_q;
        __syncthreads();
        for (int s = 128; s > 0; s >>= 1) {
            if (tid < s) { sm_r1[tid] += sm_r1[tid + s]; sm_r2[tid] += sm_r2[tid + s]; }
            __syncthreads();
        }
        if (tid == 0) {
            const double qt = fmax(0.0, 1.0 - sm_r2[0]);
            const double dt = qt - lpt;
            out_loss[t] = sm_r1[0] + 0.5 * (sqrt(dt * dt + eps2) - eps);
        }
    } else {
        const int32_t n_kl  = (loss_klc != nullptr) ? min(ln, max(0, loss_klc[t])) : ln;
        const int32_t n_ear = min(ln, max(1, hybrid_ear_n));
        const double eps = fmax(1e-7, smooth_eps), eps2 = eps * eps;
        const double ew = fmax(0.0, hybrid_ear_w);
        double a_kl = 0.0, a_qkl = 0.0, a_ear = 0.0, a_qear = 0.0, a_pear = 0.0;
        for (int32_t i = tid; i < ln; i += 256) {
            const int32_t vid = loss_ids[loff + i];
            const double pt = (double) loss_probs[loff + i];
            const double lp = (double) z[vid] * inv_temp - lseT;
            const double qv = exp(lp);
            if (i < n_kl) {
                a_qkl += qv;
                if (pt > 1e-30) a_kl += pt * (log(pt) - lp);
            }
            if (i < n_ear) {
                const double d = qv - pt;
                a_ear += 0.5 * (sqrt(d * d + eps2) - eps);
                a_qear += qv;
                a_pear += pt;
            }
        }
        sm_r1[tid] = a_kl; sm_r2[tid] = a_qkl; sm_r3[tid] = a_ear;
        __syncthreads();
        for (int s = 128; s > 0; s >>= 1) {
            if (tid < s) { sm_r1[tid] += sm_r1[tid + s]; sm_r2[tid] += sm_r2[tid + s]; sm_r3[tid] += sm_r3[tid + s]; }
            __syncthreads();
        }
        const double kl_s = sm_r1[0], qkl_s = sm_r2[0], ear_s = sm_r3[0];
        __syncthreads();
        sm_r1[tid] = a_qear; sm_r2[tid] = a_pear;
        __syncthreads();
        for (int s = 128; s > 0; s >>= 1) {
            if (tid < s) { sm_r1[tid] += sm_r1[tid + s]; sm_r2[tid] += sm_r2[tid + s]; }
            __syncthreads();
        }
        const double qt_kl = amp_kl_tail_mass(qkl_s, lpt > 1e-15, z, n_vocab, inv_temp, lseT, loss_ids + loff, n_kl);
        if (tid == 0) {
            double kt = fmax(0.0, kl_s + ((lpt > 1e-15) ? (lpt * log(lpt / qt_kl)) : 0.0));
            const double pt_e = fmax(0.0, 1.0 - sm_r2[0]);
            const double qt_e = fmax(0.0, 1.0 - sm_r1[0]);
            const double dt_e = qt_e - pt_e;
            const double et   = ear_s + 0.5 * (sqrt(dt_e * dt_e + eps2) - eps);
            out_loss[t] = kt + ew * et;
        }
    }
    __syncthreads();

    // 2) Standard val_kl (temp=1, teacher top-256 + tail)
    {
        const int32_t koff = kl_off[t];
        const int32_t kn   = kl_off[t + 1] - koff;
        const double kpt   = (double) kl_ptail[t];
        double a_kl = 0.0, a_q = 0.0;
        for (int32_t i = tid; i < kn; i += 256) {
            const int32_t vid = kl_ids[koff + i];
            const double pt = (double) kl_probs[koff + i];
            const double lp = (double) z[vid] - lse1;
            a_q += exp(lp);
            if (pt > 1e-30) a_kl += pt * (log(pt) - lp);
        }
        sm_r1[tid] = a_kl; sm_r2[tid] = a_q;
        __syncthreads();
        for (int s = 128; s > 0; s >>= 1) {
            if (tid < s) { sm_r1[tid] += sm_r1[tid + s]; sm_r2[tid] += sm_r2[tid + s]; }
            __syncthreads();
        }
        const double qt = amp_kl_tail_mass(sm_r2[0], kpt > 1e-15, z, n_vocab, 1.0, lse1, kl_ids + koff, kn);
        if (tid == 0) {
            double kt = sm_r1[0] + ((kpt > 1e-15) ? (kpt * log(kpt / qt)) : 0.0);
            out_kl[t] = fmax(0.0, kt);
        }
    }
    __syncthreads();

    // 3) Exact EAR@50 (renormalized over teacher top-50)
    if (tid == 0) {
        const int32_t n50 = min(50, max(0, t_n50[t]));
        double mp = -1e30, mq = -1e30;
        double lp50[50], lq50[50];
        for (int i = 0; i < n50; ++i) {
            const double pv = (double) t_lshift50[(size_t) t * 50u + (size_t) i];
            const double qv = (double) z[t_ids50[(size_t) t * 50u + (size_t) i]];
            lp50[i] = pv; lq50[i] = qv;
            if (pv > mp) mp = pv;
            if (qv > mq) mq = qv;
        }
        double sp = 0.0, sq = 0.0;
        for (int i = 0; i < n50; ++i) { sp += exp(lp50[i] - mp); sq += exp(lq50[i] - mq); }
        const double isp = 1.0 / fmax(sp, 1e-30), isq = 1.0 / fmax(sq, 1e-30);
        double ear = 0.0;
        for (int i = 0; i < n50; ++i) {
            ear += fmin(exp(lp50[i] - mp) * isp, exp(lq50[i] - mq) * isq);
        }
        out_ear50[t] = ear;

        // Histogram cutoff for student top-sampler_top_k
        int32_t acc = 0, bc = 511;
        for (int b = 0; b < 512; ++b) {
            acc += (int32_t) sm_hist[b];
            if (acc >= sampler_top_k) { bc = b; break; }
        }
        sm_bcut  = bc;
        sm_tcand = acc;
        sm_wpos  = 0;
    }
    __syncthreads();

    // 4) Collect student top-sampler_top_k (<= 256 candidates -> sort exact top_k in shared mem!)
    const int32_t bc = sm_bcut;
    if (bc >= 511 || sm_tcand > 256) {
        if (tid == 0) out_stu_overflow[t] = 1u;
        return;
    }
    for (int32_t v = tid; v < n_vocab; v += 256) {
        const float zv = z[v];
        int b = (int) (-( (double) zv - mx1 ) * 20.0);
        if (b < 0) b = 0;
        if (b > 511) b = 511;
        if (b <= bc) {
            const int32_t pos = atomicAdd(&sm_wpos, 1);
            if (pos < 256) { sm_cids[pos] = v; sm_cvals[pos] = zv; }
        }
    }
    __syncthreads();
    if (tid == 0) {
        const int32_t cnt = sm_wpos;
        if (cnt > 256 || cnt < sampler_top_k) {
            out_stu_overflow[t] = 1u;
            return;
        }
        // Exact selection of top sampler_top_k with deterministic lower-id tiebreak
        for (int32_t k = 0; k < sampler_top_k; ++k) {
            int32_t best = k;
            float bv = sm_cvals[k];
            int32_t bi = sm_cids[k];
            for (int32_t j = k + 1; j < cnt; ++j) {
                const float vj = sm_cvals[j];
                const int32_t ij = sm_cids[j];
                if (vj > bv || (vj == bv && ij < bi)) {
                    best = j; bv = vj; bi = ij;
                }
            }
            if (best != k) {
                sm_cvals[best] = sm_cvals[k]; sm_cids[best] = sm_cids[k];
                sm_cvals[k] = bv; sm_cids[k] = bi;
            }
            out_stu_ids[(size_t) t * (size_t) sampler_top_k + (size_t) k]  = bi;
            out_stu_vals[(size_t) t * (size_t) sampler_top_k + (size_t) k] = bv;
        }
        out_stu_overflow[t] = 0u;
    }
}

__global__ void amp_rms_norm_bwd_kernel(
        const float * __restrict__ x,
        const float * __restrict__ g_out,
        int64_t n_rows, int64_t K, float eps,
        float * __restrict__ gx) {
    const int64_t r = (int64_t) blockIdx.x;
    if (r >= n_rows) return;
    const int tid = (int) threadIdx.x;
    const float * xr = x + (size_t) r * (size_t) K;
    const float * gr = g_out + (size_t) r * (size_t) K;
    float *       dx = gx + (size_t) r * (size_t) K;

    __shared__ double sm_s2[256];
    __shared__ double sm_dot[256];
    double s2 = 0.0, dot = 0.0;
    for (int64_t c = tid; c < K; c += 256) {
        const double xv = (double) xr[c];
        s2  += xv * xv;
        dot += (double) gr[c] * xv;
    }
    sm_s2[tid]  = s2;
    sm_dot[tid] = dot;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) { sm_s2[tid] += sm_s2[tid + s]; sm_dot[tid] += sm_dot[tid + s]; }
        __syncthreads();
    }
    const double inv_rms = 1.0 / sqrt(sm_s2[0] / (double) K + (double) eps);
    const double coef    = (inv_rms * inv_rms * inv_rms) * sm_dot[0] / (double) K;
    for (int64_t c = tid; c < K; c += 256) {
        dx[c] = (float) (inv_rms * (double) gr[c] - coef * (double) xr[c]);
    }
}

__global__ void amp_glu_split_bwd_kernel(
        const float * __restrict__ gate,
        const float * __restrict__ up,
        const float * __restrict__ g_out,
        int64_t nel, int glu_op, float alpha, float limit,
        float * __restrict__ g_gate,
        float * __restrict__ g_up) {
    const int64_t i = (int64_t) blockIdx.x * (int64_t) blockDim.x + (int64_t) threadIdx.x;
    if (i >= nel) return;
    const float a  = gate[i];
    const float b  = up[i];
    const float go = g_out[i];
    if (glu_op == GGML_GLU_OP_SWIGLU_CLAMP) {
        const float ga = fminf(a, limit);
        const float ub = fminf(fmaxf(b, -limit), limit);
        const float gc = fminf(fmaxf(ga, -40.0f), 40.0f);
        const float s  = 1.0f / (1.0f + expf(-gc));
        const float fa = ga * s;
        const float dfa = (a < limit) ? (s * (1.0f + ga * (1.0f - s))) : 0.0f;
        g_up[i]   = (b > -limit && b < limit) ? (go * fa) : 0.0f;
        g_gate[i] = go * ub * dfa;
        return;
    }
    if (glu_op == GGML_GLU_OP_SWIGLU_OAI) {
        const float ga = fminf(a, limit);
        const float ub = fminf(fmaxf(b, -limit), limit);
        const float ac = fminf(fmaxf(alpha * ga, -40.0f), 40.0f);
        const float s  = 1.0f / (1.0f + expf(-ac));
        const float fa = ga * s;
        const float dfa = (a < limit) ? (s * (1.0f + alpha * ga * (1.0f - s))) : 0.0f;
        g_up[i]   = (b > -limit && b < limit) ? (go * fa) : 0.0f;
        g_gate[i] = go * (ub + 1.0f) * dfa;
        return;
    }
    float fa, dfa;
    if (glu_op == GGML_GLU_OP_GEGLU_ERF) {
        const float inv_sqrt2   = 0.70710678118654752440f;
        const float inv_sqrt2pi = 0.39894228040143267794f;
        const float erf_v = erff(a * inv_sqrt2);
        fa  = 0.5f * a * (1.0f + erf_v);
        dfa = 0.5f * (1.0f + erf_v) + a * inv_sqrt2pi * expf(-0.5f * a * a);
    } else if (glu_op == GGML_GLU_OP_GEGLU_QUICK) {
        const float s = 1.0f / (1.0f + expf(-fminf(fmaxf(1.702f * a, -40.0f), 40.0f)));
        fa  = a * s;
        dfa = s * (1.0f + 1.702f * a * (1.0f - s));
    } else if (glu_op == GGML_GLU_OP_GEGLU) {
        const float c0 = 0.7978845608f;
        const float inner = c0 * (a + 0.044715f * a * a * a);
        const float t = tanhf(inner);
        const float dt = c0 * (1.0f + 3.0f * 0.044715f * a * a) * (1.0f - t * t);
        fa  = 0.5f * a * (1.0f + t);
        dfa = 0.5f * (1.0f + t) + 0.5f * a * dt;
    } else if (glu_op == GGML_GLU_OP_REGLU) {
        fa  = (a > 0.0f) ? a : 0.0f;
        dfa = (a > 0.0f) ? 1.0f : 0.0f;
    } else {
        const float ac = fminf(fmaxf(a, -40.0f), 40.0f);
        const float s  = 1.0f / (1.0f + expf(-ac));
        fa  = a * s;
        dfa = s * (1.0f + a * (1.0f - s));
    }
    g_up[i]   = go * fa;
    g_gate[i] = go * b * dfa;
}

__global__ void amp_mul_eq_bwd_kernel(
        const float * __restrict__ x0,
        const float * __restrict__ x1,
        const float * __restrict__ g_out,
        int64_t nel,
        float * __restrict__ g0,
        float * __restrict__ g1) {
    const int64_t i = (int64_t) blockIdx.x * (int64_t) blockDim.x + (int64_t) threadIdx.x;
    if (i >= nel) return;
    const float go = g_out[i];
    g0[i] = go * x1[i];
    g1[i] = go * x0[i];
}

__global__ void amp_mul_1d_bwd_kernel(
        const float * __restrict__ x0,
        const float * __restrict__ w1,
        const float * __restrict__ g_out,
        int64_t n_rows, int64_t s0,
        float * __restrict__ g0,
        float * __restrict__ gw) {
    const int64_t c = (int64_t) blockIdx.x * (int64_t) blockDim.x + (int64_t) threadIdx.x;
    if (c >= s0) return;
    const float wc = w1[c];
    double acc = 0.0;
    for (int64_t r = 0; r < n_rows; ++r) {
        const size_t idx = (size_t) r * (size_t) s0 + (size_t) c;
        const float go = g_out[idx];
        g0[idx] = go * wc;
        acc += (double) go * (double) x0[idx];
    }
    gw[c] = (float) acc;
}

} // namespace

bool amp_yaqa_cuda_extract_teacher_topk(
        const float * const * logit_ptrs_host,
        int32_t T,
        int32_t n_vocab,
        int32_t top_k_cap,
        AmpCudaTeacherTopKOut & out) {
    if (!logit_ptrs_host || T <= 0 || n_vocab <= 0 || top_k_cap <= 0) return false;
    auto & s = get_scratch();
    std::lock_guard<std::mutex> lock(s.mu);
    if (!s.ensure_init()) return false;

    const int32_t max_cand = std::max<int32_t>(2048, std::min<int32_t>(n_vocab, top_k_cap * 2));
    out.max_cand = max_cand;

    const size_t n_lg = (size_t) T * (size_t) n_vocab;
    const size_t n_ci = (size_t) T * (size_t) max_cand;
    const size_t n_aux1 = n_ci + (size_t) T + ((size_t) T + 3u) / 4u;
    const size_t n_aux2 = n_ci + (size_t) T;
    const size_t n_aux3 = (size_t) T * 2u; // double inv_se

    if (!s.reserve(s.d_a, s.cap_a, n_lg) ||
        !s.reserve(s.d_aux1, s.cap_aux1, n_aux1) ||
        !s.reserve(s.d_aux2, s.cap_aux2, n_aux2) ||
        !s.reserve(s.d_aux3, s.cap_aux3, n_aux3)) {
        return false;
    }

    bool contig = (logit_ptrs_host[0] != nullptr);
    for (int32_t t = 1; t < T && contig; ++t) {
        if (logit_ptrs_host[t] != logit_ptrs_host[0] + (size_t) t * (size_t) n_vocab) contig = false;
    }
    if (contig) {
        if (cudaMemcpy(s.d_a, logit_ptrs_host[0], n_lg * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) return false;
    } else {
        for (int32_t t = 0; t < T; ++t) {
            if (!logit_ptrs_host[t]) return false;
            if (cudaMemcpy(s.d_a + (size_t) t * (size_t) n_vocab, logit_ptrs_host[t], (size_t) n_vocab * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) return false;
        }
    }

    int32_t * d_cids  = reinterpret_cast<int32_t *>(s.d_aux1);
    int32_t * d_cnt   = d_cids + n_ci;
    uint8_t * d_ovf   = reinterpret_cast<uint8_t *>(d_cnt + T);
    float *   d_cvals = s.d_aux2;
    float *   d_mx    = d_cvals + n_ci;
    double *  d_ise   = reinterpret_cast<double *>(s.d_aux3);

    amp_extract_teacher_topk_kernel<<<T, 256>>>(
        s.d_a, n_vocab, top_k_cap, max_cand,
        d_mx, d_ise, d_cnt, d_ovf, d_cids, d_cvals);
    if (cudaGetLastError() != cudaSuccess) return false;

    out.mx.resize((size_t) T);
    out.inv_se.resize((size_t) T);
    out.cand_counts.resize((size_t) T);
    out.overflow.resize((size_t) T);
    out.cand_ids.resize(n_ci);
    out.cand_vals.resize(n_ci);

    if (cudaMemcpy(out.mx.data(),          d_mx,    (size_t) T * sizeof(float),   cudaMemcpyDeviceToHost) != cudaSuccess ||
        cudaMemcpy(out.inv_se.data(),      d_ise,   (size_t) T * sizeof(double),  cudaMemcpyDeviceToHost) != cudaSuccess ||
        cudaMemcpy(out.cand_counts.data(), d_cnt,   (size_t) T * sizeof(int32_t), cudaMemcpyDeviceToHost) != cudaSuccess ||
        cudaMemcpy(out.overflow.data(),    d_ovf,   (size_t) T * sizeof(uint8_t), cudaMemcpyDeviceToHost) != cudaSuccess ||
        cudaMemcpy(out.cand_ids.data(),    d_cids,  n_ci * sizeof(int32_t),       cudaMemcpyDeviceToHost) != cudaSuccess ||
        cudaMemcpy(out.cand_vals.data(),   d_cvals, n_ci * sizeof(float),         cudaMemcpyDeviceToHost) != cudaSuccess) {
        return false;
    }
    return true;
}

bool amp_yaqa_cuda_eval_val_batch(
        const float * const * logit_ptrs_host,
        const AmpReverseTape::CudaLogitTargets & loss_targets,
        const std::vector<int32_t> & kl_offsets,
        const std::vector<int32_t> & kl_ids,
        const std::vector<float> &   kl_probs,
        const std::vector<float> &   kl_p_tail,
        const std::vector<float> &   t_lshift50,
        const std::vector<int32_t> & t_ids50,
        const std::vector<int32_t> & t_n50,
        int32_t sampler_top_k,
        AmpCudaValBatchOut & out) {
    const int32_t T = loss_targets.n_tok;
    const int32_t V = loss_targets.n_vocab;
    if (!logit_ptrs_host || T <= 0 || V <= 0 || sampler_top_k <= 0 || sampler_top_k > 64) return false;
    if (!valid_kl_targets(T, V, loss_targets.offsets, loss_targets.ids, loss_targets.probs, loss_targets.p_tail) ||
        !valid_kl_targets(T, V, kl_offsets, kl_ids, kl_probs, kl_p_tail) ||
        loss_targets.mode < 0 || loss_targets.mode > 3 || !(loss_targets.rev_kl_w >= 0.0 && loss_targets.rev_kl_w <= 1.0)) return false;
    if (t_lshift50.size() != (size_t) T * 50 || t_ids50.size() != (size_t) T * 50 || t_n50.size() != (size_t) T) return false;
    for (int32_t t = 0; t < T; ++t) {
        if (t_n50[t] < 0 || t_n50[t] > 50) return false;
        for (int i = 0; i < t_n50[t]; ++i) {
            const int32_t id = t_ids50[(size_t) t * 50 + i];
            if (id < 0 || id >= V) return false;
        }
    }

    auto & s = get_scratch();
    std::lock_guard<std::mutex> lock(s.mu);
    if (!s.ensure_init()) return false;

    const size_t n_lg = (size_t) T * (size_t) V;
    const bool has_klc = (loss_targets.mode == 2 && (int32_t) loss_targets.kl_counts.size() == T);
    const size_t n_loff = loss_targets.offsets.size();
    const size_t n_lids = std::max<size_t>(1, loss_targets.ids.size());
    const size_t n_klc  = has_klc ? (size_t) T : 0u;
    const size_t n_koff = kl_offsets.size();
    const size_t n_kids = std::max<size_t>(1, kl_ids.size());
    const size_t n_i50  = (size_t) T * 50u;
    const size_t n_stop = (size_t) T * (size_t) sampler_top_k;

    // Pack all integer arrays into d_aux1, float arrays into d_aux2, double outputs into d_aux3
    const size_t n_aux1 = n_loff + n_klc + n_lids + n_koff + n_kids + n_i50 + (size_t) T + n_stop + ((size_t) T + 3u) / 4u;
    const size_t n_aux2 = n_lids + (size_t) T + n_kids + (size_t) T + n_i50 + n_stop;
    const size_t n_aux3 = (size_t) T * 6u; // 3 double arrays [T]: loss, kl, ear50

    if (!s.reserve(s.d_a, s.cap_a, n_lg) ||
        !s.reserve(s.d_aux1, s.cap_aux1, n_aux1) ||
        !s.reserve(s.d_aux2, s.cap_aux2, n_aux2) ||
        !s.reserve(s.d_aux3, s.cap_aux3, n_aux3)) {
        return false;
    }

    bool contig = (logit_ptrs_host[0] != nullptr);
    for (int32_t t = 1; t < T && contig; ++t) {
        if (logit_ptrs_host[t] != logit_ptrs_host[0] + (size_t) t * (size_t) V) contig = false;
    }
    if (contig) {
        if (cudaMemcpy(s.d_a, logit_ptrs_host[0], n_lg * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) return false;
    } else {
        for (int32_t t = 0; t < T; ++t) {
            if (!logit_ptrs_host[t]) return false;
            if (cudaMemcpy(s.d_a + (size_t) t * (size_t) V, logit_ptrs_host[t], (size_t) V * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) return false;
        }
    }

    int32_t * d_loff  = reinterpret_cast<int32_t *>(s.d_aux1);
    int32_t * d_klc   = has_klc ? (d_loff + n_loff) : nullptr;
    int32_t * d_lids  = d_loff + n_loff + n_klc;
    int32_t * d_koff  = d_lids + n_lids;
    int32_t * d_kids  = d_koff + n_koff;
    int32_t * d_i50   = d_kids + n_kids;
    int32_t * d_n50   = d_i50  + n_i50;
    int32_t * d_sids  = d_n50  + T;
    uint8_t * d_sovf  = reinterpret_cast<uint8_t *>(d_sids + n_stop);

    float * d_lprb  = s.d_aux2;
    float * d_lptl  = d_lprb + n_lids;
    float * d_kprb  = d_lptl + T;
    float * d_kptl  = d_kprb + n_kids;
    float * d_ls50  = d_kptl + T;
    float * d_svals = d_ls50 + n_i50;

    double * d_oloss  = reinterpret_cast<double *>(s.d_aux3);
    double * d_okl    = d_oloss + T;
    double * d_oear50 = d_okl   + T;

    if (cudaMemcpy(d_loff, loss_targets.offsets.data(), n_loff * sizeof(int32_t), cudaMemcpyHostToDevice) != cudaSuccess ||
        (has_klc && cudaMemcpy(d_klc, loss_targets.kl_counts.data(), n_klc * sizeof(int32_t), cudaMemcpyHostToDevice) != cudaSuccess) ||
        (!loss_targets.ids.empty() && cudaMemcpy(d_lids, loss_targets.ids.data(), loss_targets.ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice) != cudaSuccess) ||
        cudaMemcpy(d_koff, kl_offsets.data(), n_koff * sizeof(int32_t), cudaMemcpyHostToDevice) != cudaSuccess ||
        (!kl_ids.empty() && cudaMemcpy(d_kids, kl_ids.data(), kl_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice) != cudaSuccess) ||
        cudaMemcpy(d_i50, t_ids50.data(), n_i50 * sizeof(int32_t), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(d_n50, t_n50.data(), (size_t) T * sizeof(int32_t), cudaMemcpyHostToDevice) != cudaSuccess ||
        (!loss_targets.probs.empty() && cudaMemcpy(d_lprb, loss_targets.probs.data(), loss_targets.probs.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) ||
        cudaMemcpy(d_lptl, loss_targets.p_tail.data(), (size_t) T * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess ||
        (!kl_probs.empty() && cudaMemcpy(d_kprb, kl_probs.data(), kl_probs.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) ||
        cudaMemcpy(d_kptl, kl_p_tail.data(), (size_t) T * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(d_ls50, t_lshift50.data(), n_i50 * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) {
        return false;
    }

    amp_eval_val_batch_kernel<<<T, 256>>>(
        s.d_a, V, loss_targets.mode, loss_targets.inv_temp, loss_targets.smooth_eps,
        loss_targets.hybrid_ear_w, loss_targets.hybrid_ear_n, loss_targets.rev_kl_w,
        d_loff, d_klc, d_lids, d_lprb, d_lptl,
        d_koff, d_kids, d_kprb, d_kptl,
        d_ls50, d_i50, d_n50, sampler_top_k,
        d_oloss, d_okl, d_oear50, d_sids, d_svals, d_sovf);
    if (cudaGetLastError() != cudaSuccess) return false;

    out.loss.resize((size_t) T);
    out.kl.resize((size_t) T);
    out.ear50.resize((size_t) T);
    out.stu_top_ids.resize(n_stop);
    out.stu_top_vals.resize(n_stop);
    out.stu_overflow.resize((size_t) T);

    if (cudaMemcpy(out.loss.data(),         d_oloss,  (size_t) T * sizeof(double),  cudaMemcpyDeviceToHost) != cudaSuccess ||
        cudaMemcpy(out.kl.data(),           d_okl,    (size_t) T * sizeof(double),  cudaMemcpyDeviceToHost) != cudaSuccess ||
        cudaMemcpy(out.ear50.data(),        d_oear50, (size_t) T * sizeof(double),  cudaMemcpyDeviceToHost) != cudaSuccess ||
        cudaMemcpy(out.stu_top_ids.data(),  d_sids,   n_stop * sizeof(int32_t),     cudaMemcpyDeviceToHost) != cudaSuccess ||
        cudaMemcpy(out.stu_top_vals.data(), d_svals,  n_stop * sizeof(float),       cudaMemcpyDeviceToHost) != cudaSuccess ||
        cudaMemcpy(out.stu_overflow.data(), d_sovf,   (size_t) T * sizeof(uint8_t), cudaMemcpyDeviceToHost) != cudaSuccess) {
        return false;
    }
    return true;
}

bool amp_yaqa_cuda_rms_norm_bwd(
        const float * x_host, const float * g_out_host,
        int64_t n_rows, int64_t K, float eps,
        float * gx_host) {
    if (!x_host || !g_out_host || !gx_host || n_rows <= 0 || K <= 0) return false;
    auto & s = get_scratch();
    std::lock_guard<std::mutex> lock(s.mu);
    if (!s.ensure_init()) return false;
    const size_t nel = (size_t) n_rows * (size_t) K;
    if (!s.reserve(s.d_a, s.cap_a, nel) || !s.reserve(s.d_b, s.cap_b, nel) || !s.reserve(s.d_c, s.cap_c, nel)) return false;
    if (cudaMemcpy(s.d_a, x_host,     nel * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(s.d_b, g_out_host, nel * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) return false;
    amp_rms_norm_bwd_kernel<<<(unsigned int) n_rows, 256>>>(s.d_a, s.d_b, n_rows, K, eps, s.d_c);
    if (cudaGetLastError() != cudaSuccess) return false;
    return cudaMemcpy(gx_host, s.d_c, nel * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess;
}

bool amp_yaqa_cuda_glu_split_bwd(
        const float * gate_host, const float * up_host, const float * g_out_host,
        int64_t nel, int glu_op,
        float * g_gate_host, float * g_up_host,
        float alpha, float limit) {
    if (!gate_host || !up_host || !g_out_host || !g_gate_host || !g_up_host || nel <= 0) return false;
    auto & s = get_scratch();
    std::lock_guard<std::mutex> lock(s.mu);
    if (!s.ensure_init()) return false;
    const size_t n = (size_t) nel;
    if (!s.reserve(s.d_a, s.cap_a, n * 3u) || !s.reserve(s.d_c, s.cap_c, n * 2u)) return false;
    float * d_g  = s.d_a;
    float * d_u  = d_g + n;
    float * d_go = d_u + n;
    float * d_gg = s.d_c;
    float * d_gu = d_gg + n;
    if (cudaMemcpy(d_g,  gate_host,  n * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(d_u,  up_host,    n * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(d_go, g_out_host, n * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) return false;
    const int threads = 256;
    const int blocks  = (int) ((nel + threads - 1) / threads);
    amp_glu_split_bwd_kernel<<<blocks, threads>>>(d_g, d_u, d_go, nel, glu_op, alpha, limit, d_gg, d_gu);
    if (cudaGetLastError() != cudaSuccess) return false;
    return cudaMemcpy(g_gate_host, d_gg, n * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess &&
           cudaMemcpy(g_up_host,   d_gu, n * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess;
}

bool amp_yaqa_cuda_mul_eq_bwd(
        const float * x0_host, const float * x1_host, const float * g_out_host,
        int64_t nel,
        float * g0_host, float * g1_host) {
    if (!x0_host || !x1_host || !g_out_host || !g0_host || !g1_host || nel <= 0) return false;
    auto & s = get_scratch();
    std::lock_guard<std::mutex> lock(s.mu);
    if (!s.ensure_init()) return false;
    const size_t n = (size_t) nel;
    if (!s.reserve(s.d_a, s.cap_a, n * 3u) || !s.reserve(s.d_c, s.cap_c, n * 2u)) return false;
    float * d_x0 = s.d_a;
    float * d_x1 = d_x0 + n;
    float * d_go = d_x1 + n;
    float * d_g0 = s.d_c;
    float * d_g1 = d_g0 + n;
    if (cudaMemcpy(d_x0, x0_host,    n * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(d_x1, x1_host,    n * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(d_go, g_out_host, n * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) return false;
    const int threads = 256;
    const int blocks  = (int) ((nel + threads - 1) / threads);
    amp_mul_eq_bwd_kernel<<<blocks, threads>>>(d_x0, d_x1, d_go, nel, d_g0, d_g1);
    if (cudaGetLastError() != cudaSuccess) return false;
    return cudaMemcpy(g0_host, d_g0, n * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess &&
           cudaMemcpy(g1_host, d_g1, n * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess;
}

bool amp_yaqa_cuda_mul_1d_bwd(
        const float * x0_host, const float * w1_host, const float * g_out_host,
        int64_t n_rows, int64_t s0,
        float * g0_host, float * gw_host) {
    if (!x0_host || !w1_host || !g_out_host || !g0_host || !gw_host || n_rows <= 0 || s0 <= 0) return false;
    auto & s = get_scratch();
    std::lock_guard<std::mutex> lock(s.mu);
    if (!s.ensure_init()) return false;
    const size_t nel = (size_t) n_rows * (size_t) s0;
    if (!s.reserve(s.d_a, s.cap_a, nel * 2u + (size_t) s0) || !s.reserve(s.d_c, s.cap_c, nel + (size_t) s0)) return false;
    float * d_x0 = s.d_a;
    float * d_go = d_x0 + nel;
    float * d_w1 = d_go + nel;
    float * d_g0 = s.d_c;
    float * d_gw = d_g0 + nel;
    if (cudaMemcpy(d_x0, x0_host,    nel * sizeof(float),        cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(d_go, g_out_host, nel * sizeof(float),        cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(d_w1, w1_host,    (size_t) s0 * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) return false;
    const int threads = 256;
    const int blocks  = (int) ((s0 + threads - 1) / threads);
    amp_mul_1d_bwd_kernel<<<blocks, threads>>>(d_x0, d_w1, d_go, n_rows, s0, d_g0, d_gw);
    if (cudaGetLastError() != cudaSuccess) return false;
    return cudaMemcpy(g0_host, d_g0, nel * sizeof(float),        cudaMemcpyDeviceToHost) == cudaSuccess &&
           cudaMemcpy(gw_host, d_gw, (size_t) s0 * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess;
}

// =================================================================================================
// Pass-2 Cached FP32 Matrix API (d_A_cur_f32 / d_B_cur_f32) & GPU-Resident FP64 Accumulator API
// =================================================================================================
bool amp_yaqa_cuda_cache_matrix_f32(const void * key, const float * M_host, int64_t rows, int64_t cols) {
    if (!key || !M_host || rows <= 0 || cols <= 0) return false;
    auto & s = get_scratch();
    std::lock_guard<std::mutex> lock(s.mu);
    if (!s.ensure_init()) return false;
    const size_t n = (size_t) rows * (size_t) cols;
    const size_t bytes = n * sizeof(float);
    auto & e = s.ab_cache[key];
    if (!e.d_mat || e.rows != rows || e.cols != cols) {
        size_t free_b = 0, total_b = 0;
        if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess || free_b < bytes + (512ULL << 20)) return false;
        if (e.d_mat) { cudaFree(e.d_mat); e.d_mat = nullptr; }
        if (cudaMalloc(&e.d_mat, bytes) != cudaSuccess) {
            s.ab_cache.erase(key);
            return false;
        }
        e.rows = rows;
        e.cols = cols;
    }
    return cudaMemcpy(e.d_mat, M_host, bytes, cudaMemcpyHostToDevice) == cudaSuccess;
}

void amp_yaqa_cuda_cache_matrix_clear() {
    auto & s = get_scratch();
    std::lock_guard<std::mutex> lock(s.mu);
    for (auto & kv : s.ab_cache) {
        if (kv.second.d_mat) cudaFree(kv.second.d_mat);
    }
    s.ab_cache.clear();
}

bool amp_yaqa_cuda_gemm_nn_cached_b(
        const float * A_host, int64_t M, int64_t K,
        const void * B_key, int64_t N,
        float * C_host) {
    if (!A_host || !B_key || !C_host || M <= 0 || K <= 0 || N <= 0) return false;
    auto & s = get_scratch();
    std::lock_guard<std::mutex> lock(s.mu);
    if (!s.ensure_init()) return false;
    auto it = s.ab_cache.find(B_key);
    if (it == s.ab_cache.end() || !it->second.d_mat || it->second.rows != K || it->second.cols != N) return false;
    const size_t na = (size_t) M * (size_t) K;
    const size_t nc = (size_t) M * (size_t) N;
    if (!s.reserve(s.d_a, s.cap_a, na) || !s.reserve(s.d_c, s.cap_c, nc)) return false;
    if (cudaMemcpy(s.d_a, A_host, na * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) return false;
    const float one = 1.0f, zero = 0.0f;
    if (cublasSgemm(s.handle, CUBLAS_OP_N, CUBLAS_OP_N,
                    (int) N, (int) M, (int) K,
                    &one, it->second.d_mat, (int) N, s.d_a, (int) K, &zero, s.d_c, (int) N) != CUBLAS_STATUS_SUCCESS) {
        return false;
    }
    return cudaMemcpy(C_host, s.d_c, nc * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess;
}

bool amp_yaqa_cuda_acc_weighted_outer_f64(
        const void * key, const float * X_host, const float * w_host, int64_t T, int64_t D) {
    if (!key || !X_host || T <= 0 || D <= 0) return false;
    auto & s = get_scratch();
    std::lock_guard<std::mutex> lock(s.mu);
    if (!s.ensure_init()) return false;

    auto & ent = s.acc_map[key];
    const size_t d2_bytes = (size_t) D * (size_t) D * sizeof(double);
    if (!ent.d_acc || ent.D != D) {
        size_t free_b = 0, total_b = 0;
        if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess || free_b < d2_bytes + (512ULL << 20)) {
            if (!ent.d_acc) s.acc_map.erase(key);
            return false;
        }
        if (ent.d_acc) { cudaFree(ent.d_acc); ent.d_acc = nullptr; }
        if (cudaMalloc(&ent.d_acc, d2_bytes) != cudaSuccess ||
            cudaMemset(ent.d_acc, 0, d2_bytes) != cudaSuccess) {
            if (ent.d_acc) cudaFree(ent.d_acc);
            s.acc_map.erase(key);
            return false;
        }
        ent.D = D;
    }

    const size_t n_xw = (size_t) T * (size_t) D;
    // Dynamically choose tile size up to 8192 when VRAM allows (e.g., D=6656 runs as 1 single GEMM on 24-96 GB GPUs).
    int64_t tile = std::min<int64_t>(D, 4096);
    if (D > 4096) {
        size_t free_b = 0, total_b = 0;
        if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
            const int64_t cand = std::min<int64_t>(D, 8192);
            const size_t need_t = (size_t) cand * (size_t) cand * sizeof(float);
            const size_t need_x = n_xw * sizeof(float) * (w_host ? 2u : 1u);
            const size_t headroom = std::min<size_t>(512ULL << 20, total_b / 16u);
            if (free_b > need_t + need_x + headroom) tile = cand;
        }
    }
    if (!s.reserve(s.d_a, s.cap_a, n_xw) ||
        !s.reserve(s.d_c, s.cap_c, (size_t) tile * (size_t) tile)) {
        return false;
    }
    if (w_host) {
        if (!s.reserve(s.d_b, s.cap_b, n_xw) || !s.reserve(s.d_aux1, s.cap_aux1, (size_t) T)) return false;
        if (cudaMemcpy(s.d_b, X_host, n_xw * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(s.d_aux1, w_host, (size_t) T * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) {
            return false;
        }
        k_yaqa_scale_rows_sqrtw<<<(unsigned int) T, 256>>>(s.d_b, s.d_aux1, s.d_a, T, D);
        if (cudaGetLastError() != cudaSuccess) return false;
    } else {
        if (cudaMemcpy(s.d_a, X_host, n_xw * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) return false;
    }

    // Transactional: compute ALL tile GEMMs into GPU staging BEFORE touching ent.d_acc.
    // If any cublasSgemm fails, ent.d_acc is untouched (safe for caller CPU fallback + later finalize).
    struct GpuStagedTile { int64_t r0, mr, c0, mc; size_t off; };
    std::vector<GpuStagedTile> tiles;
    size_t total_tile_elems = 0;
    for (int64_t r0 = 0; r0 < D; r0 += tile) {
        const int64_t mr = std::min<int64_t>(tile, D - r0);
        for (int64_t c0 = r0; c0 < D; c0 += tile) {
            const int64_t mc = std::min<int64_t>(tile, D - c0);
            tiles.push_back({ r0, mr, c0, mc, total_tile_elems });
            total_tile_elems += (size_t) mr * (size_t) mc;
        }
    }
    const bool single_tile = (tiles.size() == 1u);
    float * d_stage_base = nullptr;
    if (single_tile) {
        d_stage_base = s.d_c;
    } else {
        size_t cap_aux2_bytes = s.cap_aux2 * sizeof(float);
        if (!s.reserve_bytes_vram_safe((void **) &s.d_aux2, &cap_aux2_bytes, total_tile_elems * sizeof(float), 512ULL << 20)) {
            s.cap_aux2 = cap_aux2_bytes / sizeof(float);
            return false;
        }
        s.cap_aux2 = cap_aux2_bytes / sizeof(float);
        d_stage_base = s.d_aux2;
    }

    const float one = 1.0f, zero = 0.0f;
    for (const auto & st : tiles) {
        float * dst_tile = d_stage_base + st.off;
        if (cublasSgemm(s.handle, CUBLAS_OP_N, CUBLAS_OP_T,
                        (int) st.mc, (int) st.mr, (int) T,
                        &one, s.d_a + st.c0, (int) D, s.d_a + st.r0, (int) D,
                        &zero, dst_tile, (int) st.mc) != CUBLAS_STATUS_SUCCESS) {
            return false; // ent.d_acc completely untouched
        }
    }
    // Commit all staged upper-triangle tiles into GPU FP64 accumulator.
    for (const auto & st : tiles) {
        k_yaqa_add_upper_tile_f32_to_f64<<<(unsigned int) st.mr, 256>>>(
            d_stage_base + st.off, st.r0, st.mr, st.c0, st.mc, ent.d_acc, D);
        if (cudaGetLastError() != cudaSuccess) {
            // Invalidate entry on rare commit launch error so finalize cannot silently double-count.
            cudaFree(ent.d_acc);
            s.acc_map.erase(key);
            return false;
        }
    }
    return true;
}

bool amp_yaqa_cuda_acc_has(const void * key) {
    if (!key) return false;
    auto & s = get_scratch();
    std::lock_guard<std::mutex> lock(s.mu);
    auto it = s.acc_map.find(key);
    return it != s.acc_map.end() && it->second.d_acc != nullptr && it->second.D > 0;
}

bool amp_yaqa_cuda_acc_finalize_f64(const void * key, double * acc_full_f64, int64_t D, bool add_to_host) {
    if (!key || !acc_full_f64 || D <= 0) return false;
    auto & s = get_scratch();
    std::lock_guard<std::mutex> lock(s.mu);
    auto it = s.acc_map.find(key);
    if (it == s.acc_map.end() || !it->second.d_acc || it->second.D != D) return false;

    double * d_acc = it->second.d_acc;
    dim3 grid((unsigned int) ((D + 31) / 32), (unsigned int) ((D + 31) / 32));
    dim3 block(32, 32);
    k_yaqa_symmetrize_upper_to_lower_f64<<<grid, block>>>(d_acc, D);
    bool ok = false;
    if (cudaGetLastError() == cudaSuccess) {
        const size_t n2 = (size_t) D * (size_t) D;
        if (!add_to_host) {
            ok = cudaMemcpy(acc_full_f64, d_acc, n2 * sizeof(double), cudaMemcpyDeviceToHost) == cudaSuccess;
        } else {
            std::vector<double> tmp(n2);
            if (cudaMemcpy(tmp.data(), d_acc, n2 * sizeof(double), cudaMemcpyDeviceToHost) == cudaSuccess) {
                for (size_t i = 0; i < n2; ++i) acc_full_f64[i] += tmp[i];
                ok = true;
            }
        }
    }
    cudaFree(d_acc);
    s.acc_map.erase(it);
    return ok;
}

void amp_yaqa_cuda_acc_clear() {
    auto & s = get_scratch();
    std::lock_guard<std::mutex> lock(s.mu);
    for (auto & kv : s.acc_map) {
        if (kv.second.d_acc) cudaFree(kv.second.d_acc);
    }
    s.acc_map.clear();
}

// =================================================================================================
// Fast Loss-Only GPU Full-Vocab Softmax Kernel (eliminates CPU std::exp() in batch_loss & kl_mass)
// =================================================================================================
__global__ void amp_eval_loss_batch_kernel(
        const float * __restrict__ d_logits,
        int32_t n_vocab,
        int32_t mode,
        double  inv_temp,
        double  smooth_eps,
        double  hybrid_ear_w,
        int32_t hybrid_ear_n,
        double  rev_w,
        const int32_t * __restrict__ loss_off,
        const int32_t * __restrict__ loss_klc,
        const int32_t * __restrict__ loss_ids,
        const float * __restrict__   loss_probs,
        const float * __restrict__   loss_ptail,
        double * __restrict__ out_loss) {
    const int32_t t = (int32_t) blockIdx.x;
    const int tid = (int) threadIdx.x;
    const float * z = d_logits + (size_t) t * (size_t) n_vocab;

    __shared__ double  sm_r1[256];
    __shared__ double  sm_r2[256];
    __shared__ double  sm_r3[256];
    __shared__ int32_t sm_bad;

    if (tid == 0) sm_bad = 0;
    __syncthreads();

    double l_mx = -1e30;
    int bad = 0;
    for (int32_t v = tid; v < n_vocab; v += 256) {
        const float zv = z[v];
        if (!isfinite(zv)) { bad = 1; break; }
        const double dv = (double) zv * inv_temp;
        if (dv > l_mx) l_mx = dv;
    }
    if (bad) atomicExch(&sm_bad, 1);
    sm_r1[tid] = l_mx;
    __syncthreads();
    if (sm_bad) {
        if (tid == 0) out_loss[t] = -1.0;
        return;
    }
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s && sm_r1[tid + s] > sm_r1[tid]) sm_r1[tid] = sm_r1[tid + s];
        __syncthreads();
    }
    const double mxT = sm_r1[0];
    __syncthreads();

    double l_seT = 0.0;
    for (int32_t v = tid; v < n_vocab; v += 256) {
        l_seT += exp((double) z[v] * inv_temp - mxT);
    }
    sm_r1[tid] = l_seT;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) sm_r1[tid] += sm_r1[tid + s];
        __syncthreads();
    }
    const double lseT = mxT + log(fmax(sm_r1[0], 1e-30));
    __syncthreads();

    const int32_t loff = loss_off[t];
    const int32_t ln   = loss_off[t + 1] - loff;
    const double lpt   = (double) loss_ptail[t];
    if (mode == 0 || mode == 3) {
        const double wr = mode == 3 ? rev_w : 0.0;
        double a_kl = 0.0, a_q = 0.0, a_rev = 0.0;
        for (int32_t i = tid; i < ln; i += 256) {
            const int32_t vid = loss_ids[loff + i];
            const double pt = (double) loss_probs[loff + i];
            const double lp = (double) z[vid] * inv_temp - lseT;
            const double qv = exp(lp);
            a_q += qv;
            if (pt > 1e-30) a_kl += pt * (log(pt) - lp);
            if (wr > 0.0 && qv > 0.0) a_rev += qv * (lp - log(fmax(pt, AmpReverseTape::REV_KL_P_FLOOR)));
        }
        sm_r1[tid] = a_kl; sm_r2[tid] = a_q; sm_r3[tid] = a_rev;
        __syncthreads();
        for (int s = 128; s > 0; s >>= 1) {
            if (tid < s) { sm_r1[tid] += sm_r1[tid + s]; sm_r2[tid] += sm_r2[tid + s]; sm_r3[tid] += sm_r3[tid + s]; }
            __syncthreads();
        }
        const double qt = amp_kl_tail_mass(sm_r2[0], lpt > 1e-15 || wr > 0.0, z, n_vocab, inv_temp, lseT, loss_ids + loff, ln);
        if (tid == 0) {
            double kt = sm_r1[0] + ((lpt > 1e-15) ? (lpt * log(lpt / qt)) : 0.0);
            if (wr > 0.0) {
                const double rt = sm_r3[0] + qt * (log(qt) - log(fmax(lpt, AmpReverseTape::REV_KL_P_FLOOR)));
                kt = (1.0 - wr) * kt + wr * rt;
            }
            out_loss[t] = fmax(0.0, kt);
        }
    } else if (mode == 1) {
        const double eps = fmax(1e-7, smooth_eps), eps2 = eps * eps;
        double a_l = 0.0, a_q = 0.0;
        for (int32_t i = tid; i < ln; i += 256) {
            const int32_t vid = loss_ids[loff + i];
            const double pt = (double) loss_probs[loff + i];
            const double qv = exp((double) z[vid] * inv_temp - lseT);
            const double d = qv - pt;
            a_l += 0.5 * (sqrt(d * d + eps2) - eps);
            a_q += qv;
        }
        sm_r1[tid] = a_l; sm_r2[tid] = a_q;
        __syncthreads();
        for (int s = 128; s > 0; s >>= 1) {
            if (tid < s) { sm_r1[tid] += sm_r1[tid + s]; sm_r2[tid] += sm_r2[tid + s]; }
            __syncthreads();
        }
        if (tid == 0) {
            const double qt = fmax(0.0, 1.0 - sm_r2[0]);
            const double dt = qt - lpt;
            out_loss[t] = sm_r1[0] + 0.5 * (sqrt(dt * dt + eps2) - eps);
        }
    } else {
        const int32_t n_kl  = (loss_klc != nullptr) ? min(ln, max(0, loss_klc[t])) : ln;
        const int32_t n_ear = min(ln, max(1, hybrid_ear_n));
        const double eps = fmax(1e-7, smooth_eps), eps2 = eps * eps;
        const double ew = fmax(0.0, hybrid_ear_w);
        double a_kl = 0.0, a_qkl = 0.0, a_ear = 0.0, a_qear = 0.0, a_pear = 0.0;
        for (int32_t i = tid; i < ln; i += 256) {
            const int32_t vid = loss_ids[loff + i];
            const double pt = (double) loss_probs[loff + i];
            const double lp = (double) z[vid] * inv_temp - lseT;
            const double qv = exp(lp);
            if (i < n_kl) {
                a_qkl += qv;
                if (pt > 1e-30) a_kl += pt * (log(pt) - lp);
            }
            if (i < n_ear) {
                const double d = qv - pt;
                a_ear += 0.5 * (sqrt(d * d + eps2) - eps);
                a_qear += qv;
                a_pear += pt;
            }
        }
        sm_r1[tid] = a_kl; sm_r2[tid] = a_qkl; sm_r3[tid] = a_ear;
        __syncthreads();
        for (int s = 128; s > 0; s >>= 1) {
            if (tid < s) { sm_r1[tid] += sm_r1[tid + s]; sm_r2[tid] += sm_r2[tid + s]; sm_r3[tid] += sm_r3[tid + s]; }
            __syncthreads();
        }
        const double kl_s = sm_r1[0], qkl_s = sm_r2[0], ear_s = sm_r3[0];
        __syncthreads();
        sm_r1[tid] = a_qear; sm_r2[tid] = a_pear;
        __syncthreads();
        for (int s = 128; s > 0; s >>= 1) {
            if (tid < s) { sm_r1[tid] += sm_r1[tid + s]; sm_r2[tid] += sm_r2[tid + s]; }
            __syncthreads();
        }
        const double qt_kl = amp_kl_tail_mass(qkl_s, lpt > 1e-15, z, n_vocab, inv_temp, lseT, loss_ids + loff, n_kl);
        if (tid == 0) {
            double kt = fmax(0.0, kl_s + ((lpt > 1e-15) ? (lpt * log(lpt / qt_kl)) : 0.0));
            const double pt_e = fmax(0.0, 1.0 - sm_r2[0]);
            const double qt_e = fmax(0.0, 1.0 - sm_r1[0]);
            const double dt_e = qt_e - pt_e;
            const double et   = ear_s + 0.5 * (sqrt(dt_e * dt_e + eps2) - eps);
            out_loss[t] = kt + ew * et;
        }
    }
}

bool amp_yaqa_cuda_eval_loss_batch(
        const float * const * logit_ptrs_host,
        const AmpReverseTape::CudaLogitTargets & loss_targets,
        std::vector<double> & out_loss) {
    const int32_t T = loss_targets.n_tok;
    const int32_t V = loss_targets.n_vocab;
    if (!logit_ptrs_host || T <= 0 || V <= 0) return false;
    if (!valid_kl_targets(T, V, loss_targets.offsets, loss_targets.ids, loss_targets.probs, loss_targets.p_tail) ||
        loss_targets.mode < 0 || loss_targets.mode > 4 || !(loss_targets.rev_kl_w >= 0.0 && loss_targets.rev_kl_w <= 1.0)) return false;

    const bool is_soft = (loss_targets.mode == 4);
    const bool has_anc = is_soft && loss_targets.anti_collapse_kl > 0.0 && !loss_targets.soft_anchor_offsets.empty();
    if (is_soft) {
        if ((int32_t) loss_targets.soft_theta_t.size() != T ||
            loss_targets.soft_logits_shifted.size() != loss_targets.ids.size() ||
            loss_targets.soft_k <= 0 || loss_targets.soft_k >= 127) {
            return false;
        }
        if (has_anc && !valid_kl_targets(T, V, loss_targets.soft_anchor_offsets, loss_targets.soft_anchor_ids,
                                         loss_targets.soft_anchor_probs, loss_targets.soft_anchor_p_tail)) {
            return false;
        }
    }

    auto & s = get_scratch();
    std::lock_guard<std::mutex> lock(s.mu);
    if (!s.ensure_init()) return false;

    const size_t n_lg = (size_t) T * (size_t) V;
    const bool has_klc = (loss_targets.mode == 2 && (int32_t) loss_targets.kl_counts.size() == T);
    const size_t n_loff = loss_targets.offsets.size();
    const size_t n_lids = std::max<size_t>(1, loss_targets.ids.size());
    const size_t n_klc  = has_klc ? (size_t) T : 0u;
    const size_t n_aoff = has_anc ? loss_targets.soft_anchor_offsets.size() : 0u;
    const size_t n_aids = has_anc ? std::max<size_t>(1, loss_targets.soft_anchor_ids.size()) : 0u;
    const size_t n_aux1 = n_loff + n_klc + n_lids + n_aoff + n_aids;
    const size_t n_aux2 = n_lids + (size_t) T + (is_soft ? (n_lids + (size_t) T) : 0u) + (has_anc ? (n_aids + (size_t) T) : 0u);
    const size_t n_aux3 = (size_t) T * 2u;

    if (!s.reserve(s.d_a, s.cap_a, n_lg) ||
        !s.reserve(s.d_aux1, s.cap_aux1, n_aux1) ||
        !s.reserve(s.d_aux2, s.cap_aux2, n_aux2) ||
        !s.reserve(s.d_aux3, s.cap_aux3, n_aux3)) {
        return false;
    }

    bool contig = (logit_ptrs_host[0] != nullptr);
    for (int32_t t = 1; t < T && contig; ++t) {
        if (logit_ptrs_host[t] != logit_ptrs_host[0] + (size_t) t * (size_t) V) contig = false;
    }
    if (contig) {
        if (cudaMemcpy(s.d_a, logit_ptrs_host[0], n_lg * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) return false;
    } else {
        for (int32_t t = 0; t < T; ++t) {
            if (!logit_ptrs_host[t]) return false;
            if (cudaMemcpy(s.d_a + (size_t) t * (size_t) V, logit_ptrs_host[t], (size_t) V * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) return false;
        }
    }

    int32_t * d_loff = reinterpret_cast<int32_t *>(s.d_aux1);
    int32_t * d_klc  = has_klc ? (d_loff + n_loff) : nullptr;
    int32_t * d_lids = d_loff + n_loff + n_klc;
    int32_t * d_aoff = has_anc ? (d_lids + n_lids) : nullptr;
    int32_t * d_aids = has_anc ? (d_aoff + n_aoff) : nullptr;
    float *   d_lprb = s.d_aux2;
    float *   d_lptl = d_lprb + n_lids;
    float *   d_sls  = is_soft ? (d_lptl + (size_t) T) : nullptr;
    float *   d_sth  = is_soft ? (d_sls + n_lids) : nullptr;
    float *   d_aprb = has_anc ? (d_sth + (size_t) T) : nullptr;
    float *   d_aptl = has_anc ? (d_aprb + n_aids) : nullptr;
    double *  d_oloss = reinterpret_cast<double *>(s.d_aux3);

    if (cudaMemcpy(d_loff, loss_targets.offsets.data(), n_loff * sizeof(int32_t), cudaMemcpyHostToDevice) != cudaSuccess ||
        (has_klc && cudaMemcpy(d_klc, loss_targets.kl_counts.data(), n_klc * sizeof(int32_t), cudaMemcpyHostToDevice) != cudaSuccess) ||
        (!loss_targets.ids.empty() && cudaMemcpy(d_lids, loss_targets.ids.data(), loss_targets.ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice) != cudaSuccess) ||
        (!loss_targets.probs.empty() && cudaMemcpy(d_lprb, loss_targets.probs.data(), loss_targets.probs.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) ||
        cudaMemcpy(d_lptl, loss_targets.p_tail.data(), (size_t) T * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess ||
        (is_soft && !loss_targets.soft_logits_shifted.empty() &&
         cudaMemcpy(d_sls, loss_targets.soft_logits_shifted.data(), loss_targets.soft_logits_shifted.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) ||
        (is_soft && cudaMemcpy(d_sth, loss_targets.soft_theta_t.data(), (size_t) T * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) ||
        (has_anc && cudaMemcpy(d_aoff, loss_targets.soft_anchor_offsets.data(), n_aoff * sizeof(int32_t), cudaMemcpyHostToDevice) != cudaSuccess) ||
        (has_anc && !loss_targets.soft_anchor_ids.empty() &&
         cudaMemcpy(d_aids, loss_targets.soft_anchor_ids.data(), loss_targets.soft_anchor_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice) != cudaSuccess) ||
        (has_anc && !loss_targets.soft_anchor_probs.empty() &&
         cudaMemcpy(d_aprb, loss_targets.soft_anchor_probs.data(), loss_targets.soft_anchor_probs.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) ||
        (has_anc && cudaMemcpy(d_aptl, loss_targets.soft_anchor_p_tail.data(), (size_t) T * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess)) {
        return false;
    }

    if (is_soft) {
        amp_soft_ear20_logit_grad_kernel<<<T, 256>>>(
            s.d_a, nullptr, V, loss_targets.soft_k, loss_targets.inv_temp, loss_targets.soft_beta,
            loss_targets.smooth_eps, loss_targets.cutoff_margin_w, loss_targets.anti_collapse_kl,
            d_loff, d_lids, d_lprb, d_sls, d_sth, d_aoff, d_aids, d_aprb, d_aptl, nullptr, nullptr, d_oloss);
    } else {
        amp_eval_loss_batch_kernel<<<T, 256>>>(
            s.d_a, V, loss_targets.mode, loss_targets.inv_temp, loss_targets.smooth_eps,
            loss_targets.hybrid_ear_w, loss_targets.hybrid_ear_n, loss_targets.rev_kl_w,
            d_loff, d_klc, d_lids, d_lprb, d_lptl, d_oloss);
    }
    if (cudaGetLastError() != cudaSuccess) return false;

    out_loss.resize((size_t) T);
    return cudaMemcpy(out_loss.data(), d_oloss, (size_t) T * sizeof(double), cudaMemcpyDeviceToHost) == cudaSuccess;
}

} // namespace amp

#endif
