#include "dense-tc.cuh"

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <mutex>

// -1 not detected yet, 0 off, 1 on
static std::atomic<int> g_dense_tc[GGML_CUDA_MAX_DEVICES] = {};
static std::once_flag   g_dense_tc_once[GGML_CUDA_MAX_DEVICES];

static int dense_tc_mode() {
    static const int mode = [] {
        const char * e = getenv("GGML_CUDA_DENSE_TC");
        // Different prompt chunk sizes can change results after a cache restore. Keep opt-in until stable.
        return e ? atoi(e) : 0; // -1 = auto, 0 = off
    }();
    return mode;
}

static int64_t dense_tc_min() {
    static const int64_t v = [] {
        const char * e = getenv("GGML_CUDA_DENSE_TC_MIN");
        const long long v = e && *e ? atoll(e) : 4096; // empty or <= 0 keeps the 4096 floor (0 would send decode to bf16 cuBLAS)
        return (int64_t) (v > 0 ? v : 4096);
    }();
    return v;
}

// time n_iter GEMMs of n x n x n with the given input type and compute type; < 0 on failure
static float dense_tc_time(cublasHandle_t h, cudaStream_t s, void * a, void * b, void * c, int n,
        cudaDataType_t in_t, cudaDataType_t out_t, cublasComputeType_t ct, const void * alpha, const void * beta) {
    cudaEvent_t e0 = nullptr, e1 = nullptr;
    if (cudaEventCreate(&e0) != cudaSuccess || cudaEventCreate(&e1) != cudaSuccess) {
        if (e0) { cudaEventDestroy(e0); }
        if (e1) { cudaEventDestroy(e1); }
        return -1.0f;
    }
    float ms = -1.0f;
    bool ok = true;
    for (int it = 0; it < 13 && ok; ++it) { // 3 warm-up + 10 timed
        if (it == 3) {
            ok = cudaEventRecord(e0, s) == cudaSuccess;
        }
        if (ok) {
            ok = cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, n, n, n, alpha, a, in_t, n, b, in_t, n, beta, c, out_t, n, ct,
                    CUBLAS_GEMM_DEFAULT_TENSOR_OP) == CUBLAS_STATUS_SUCCESS;
        }
    }
    if (ok) {
        ok = cudaEventRecord(e1, s) == cudaSuccess &&
             cudaEventSynchronize(e1) == cudaSuccess &&
             cudaEventElapsedTime(&ms, e0, e1) == cudaSuccess;
    }
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
    return ok ? ms : -1.0f;
}

struct dense_tc_probe_cfg {
    cudaDataType_t      in_t;
    cudaDataType_t      out_t;
    cublasComputeType_t ct;
};

// Times n_cfg cuBLAS GEMM configurations at 2048^3 (32 MiB of scratch) on `device`; out_ms[i] < 0 on failure.
// The probe runs in a throwaway context so the library code it loads is unloaded with it; otherwise that code
// stays resident and shrinks the memory left for other buffers planned after backend start.
static void dense_tc_probe(int device, const dense_tc_probe_cfg * cfg, int n_cfg, float * out_ms) {
    for (int i = 0; i < n_cfg; ++i) {
        out_ms[i] = -1.0f;
    }
    if (n_cfg <= 0) {
        return;
    }
#if defined(GGML_USE_VMM) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    const int phys_dev = ggml_cuda_info().devices[device].physical_device;
    CUcontext prev_ctx = nullptr, probe_ctx = nullptr;
    CUdevice  cu_dev;
    cuCtxGetCurrent(&prev_ctx);
    bool own_ctx = cuDeviceGet(&cu_dev, phys_dev) == CUDA_SUCCESS;
#if CUDA_VERSION >= 13000
    own_ctx = own_ctx && cuCtxCreate(&probe_ctx, nullptr, 0, cu_dev) == CUDA_SUCCESS;
#else
    own_ctx = own_ctx && cuCtxCreate(&probe_ctx, 0, cu_dev) == CUDA_SUCCESS;
#endif
    if (!own_ctx) {
        probe_ctx = nullptr;
        cuCtxSetCurrent(prev_ctx);
        ggml_cuda_set_device(device);
    }
#else
    ggml_cuda_set_device(device);
#endif
    const int n = 2048;
    void * a = nullptr, * b = nullptr, * c = nullptr;
    cublasHandle_t h = nullptr;
    cudaStream_t   s = nullptr;
    if (cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking) == cudaSuccess &&
            cudaMalloc(&a, (size_t) n*n*2) == cudaSuccess && cudaMalloc(&b, (size_t) n*n*2) == cudaSuccess &&
            cudaMalloc(&c, (size_t) n*n*4) == cudaSuccess &&
            cudaMemsetAsync(a, 0, (size_t) n*n*2, s) == cudaSuccess &&
            cudaMemsetAsync(b, 0, (size_t) n*n*2, s) == cudaSuccess &&
            cublasCreate(&h) == CUBLAS_STATUS_SUCCESS && cublasSetStream(h, s) == CUBLAS_STATUS_SUCCESS) {
        const float  one_f = 1.0f, zero_f = 0.0f;
        const half   one_h = 1.0f, zero_h = 0.0f;
        auto run_cfg = [&](int idx) -> float {
            const bool acc16 = cfg[idx].ct == CUBLAS_COMPUTE_16F;
            return dense_tc_time(h, s, a, b, c, n, cfg[idx].in_t, cfg[idx].out_t, cfg[idx].ct,
                    acc16 ? (const void *) &one_h : (const void *) &one_f,
                    acc16 ? (const void *) &zero_h : (const void *) &zero_f);
        };
        // Wake idle P-state clocks before timing so cfg[0] does not pay the ramp alone.
        float warm_ms = 0.0f;
        for (int w = 0; w < 32 && warm_ms < 50.0f; ++w) {
            const float t = run_cfg(n_cfg - 1);
            if (!(t > 0.0f)) {
                break;
            }
            warm_ms += t;
        }
        for (int i = 0; i < n_cfg; ++i) {
            out_ms[i] = run_cfg(i);
        }
        for (int i = n_cfg - 1; i >= 0; --i) {
            const float rev = run_cfg(i);
            out_ms[i] = (out_ms[i] > 0.0f && rev > 0.0f) ? 0.5f * (out_ms[i] + rev) : -1.0f;
        }
    }
    if (s) { cudaStreamSynchronize(s); }
    if (h) { cublasDestroy(h); }
    if (s) { cudaStreamDestroy(s); }
    if (a) { cudaFree(a); }
    if (b) { cudaFree(b); }
    if (c) { cudaFree(c); }
    cudaGetLastError(); // a failed allocation leaves the path off, not an error
#if defined(GGML_USE_VMM) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    if (probe_ctx) {
        cuCtxDestroy(probe_ctx);
        cuCtxSetCurrent(prev_ctx);
        if (!prev_ctx) {
            cudaSetDevice(phys_dev);
        }
    }
#endif
}

static void dense_tc_detect_impl(int device) {
    const int mode = dense_tc_mode();
    const int cc   = ggml_cuda_info().devices[device].cc;
    // indexed by the physical device: ggml_cuda_dense_tc_wants() reads it via cudaGetDevice()
    const int phys = ggml_cuda_info().devices[device].physical_device;
    if (mode == 0 || !GGML_CUDA_CC_IS_NVIDIA(cc) || !fast_bf16_hardware_available(cc)) {
        g_dense_tc[phys] = 0;
        return;
    }
    if (mode > 0) {
        g_dense_tc[phys] = 1;
        GGML_LOG_INFO("%s: [DENSE_TC] device %d: bf16 dense prompt matmuls forced on (>= %lld tokens)\n", __func__,
                device, (long long) dense_tc_min());
        return;
    }
    // auto: compare bf16 in / FP32 accumulate against fp16 in / fp16 accumulate.
    const dense_tc_probe_cfg cfg[2] = {
        { CUDA_R_16BF, CUDA_R_32F, CUBLAS_COMPUTE_32F },
        { CUDA_R_16F,  CUDA_R_16F, CUBLAS_COMPUTE_16F },
    };
    float ms[2];
    dense_tc_probe(device, cfg, 2, ms);
    const float t32 = ms[0], t16 = ms[1];
    const float ratio = (t32 > 0.0f && t16 > 0.0f) ? t32/t16 : -1.0f;
    const bool  on    = ratio > 0.0f && ratio < 1.4f;
    g_dense_tc[phys] = on ? 1 : 0;
    GGML_LOG_INFO("%s: [DENSE_TC] device %d: bf16/FP32-acc vs fp16/fp16-acc time ratio %.2f (%.3f / %.3f ms) -> %s (>= %lld tokens)\n",
            __func__, device, ratio, t32, t16, on ? "bf16 dense prompt matmuls on" : "off (int8 MMQ)", (long long) dense_tc_min());
}

void ggml_cuda_dense_tc_detect(int device) {
    if (device < 0 || device >= GGML_CUDA_MAX_DEVICES) {
        return;
    }
    std::call_once(g_dense_tc_once[device], [device] { dense_tc_detect_impl(device); });
    ggml_cuda_tc_rate_detect(device);   // [U0] GGML_CUDA_TC_RATE_PROBE=1 only; called here to keep ggml-cuda.cu untouched
}

bool ggml_cuda_dense_tc_wants(ggml_type type, int64_t ne11) {
    if (ne11 < dense_tc_min()) {
        return false;
    }
    switch (type) { // measured on Flash-Next shapes (test-backend-ops GGML_TEST_FN_DENSE_PERF)
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_IQ4_XS:
            break;
        default:
            return false;
    }
    const int device = ggml_cuda_get_device();
    return device >= 0 && device < GGML_CUDA_MAX_DEVICES && g_dense_tc[device].load(std::memory_order_relaxed) == 1;
}

// [U0] tensor-core unlock rate detection (GGML_CUDA_TC_RATE_PROBE=1, default off; =2 = forced-failure negative control): times FP16-in and BF16-in GEMMs
// with FP32 accumulate against FP16-in/FP16-accumulate. GeForce GA102 runs FP32-accumulate 16-bit math at half the
// FP16-accumulate rate; a card switched to full rate shows a ratio near 1. Detection and report only: no kernel
// choice reads it yet (which paths to flip on a full-rate card is an open decision).
static std::atomic<int> g_tc_rate[GGML_CUDA_MAX_DEVICES] = {};   // 0 = not probed, else 1 | 2 (f16 full) | 4 (bf16 full)
static std::once_flag   g_tc_rate_once[GGML_CUDA_MAX_DEVICES];

static void tc_rate_detect_impl(int device) {
    const char * e = getenv("GGML_CUDA_TC_RATE_PROBE");
    const int mode = e ? atoi(e) : 0;   // 1 = probe; 2 = negative control: skip the GEMMs, as if every timing failed
    const int cc = ggml_cuda_info().devices[device].cc;
    if (mode <= 0 || !GGML_CUDA_CC_IS_NVIDIA(cc) || !fast_bf16_hardware_available(cc)) {
        return;
    }
    const dense_tc_probe_cfg cfg[3] = {
        { CUDA_R_16F,  CUDA_R_32F, CUBLAS_COMPUTE_32F },   // fp16 in, FP32 accumulate (our FP16 kernels' math)
        { CUDA_R_16BF, CUDA_R_32F, CUBLAS_COMPUTE_32F },   // bf16 in, FP32 accumulate
        { CUDA_R_16F,  CUDA_R_16F, CUBLAS_COMPUTE_16F },   // fp16 in, FP16 accumulate (full rate on every card)
    };
    float ms[3] = { -1.0f, -1.0f, -1.0f };
    if (mode != 2) {
        dense_tc_probe(device, cfg, 3, ms);
    }
    if (!(ms[0] > 0.0f && ms[1] > 0.0f && ms[2] > 0.0f)) {
        // a failed timing is no evidence of either rate: stay "not probed" (ggml_cuda_tc_rate_full() == -1)
        GGML_LOG_INFO("%s: [TC_RATE] ENGAGED device %d (cc %d): probe FAILED (%.3f / %.3f / %.3f ms%s) -> rate unknown\n",
                __func__, device, cc, ms[0], ms[1], ms[2], mode == 2 ? ", forced by GGML_CUDA_TC_RATE_PROBE=2" : "");
        return;
    }
    const float r16 = ms[0]/ms[2];
    const float rbf = ms[1]/ms[2];
    const bool  f16_full = r16 < 1.4f;
    const bool  bf_full  = rbf < 1.4f;
    g_tc_rate[device] = 1 | (f16_full ? 2 : 0) | (bf_full ? 4 : 0);
    cudaDeviceProp prop = {};
    if (cudaGetDeviceProperties(&prop, ggml_cuda_info().devices[device].physical_device) != cudaSuccess) {
        cudaGetLastError();
        snprintf(prop.name, sizeof(prop.name), "unknown");
    }
    GGML_LOG_INFO("%s: [TC_RATE] ENGAGED device %d (cc %d, %s): fp16/f32-acc %.3f ms, bf16/f32-acc %.3f ms, fp16/f16-acc %.3f ms; "
            "ratios %.2f / %.2f -> fp16 FP32-acc %s, bf16 FP32-acc %s\n", __func__, device, cc,
            prop.name, ms[0], ms[1], ms[2], r16, rbf,
            f16_full ? "FULL rate" : "half rate", bf_full ? "FULL rate" : "half rate");
}

void ggml_cuda_tc_rate_detect(int device) {
    if (device < 0 || device >= GGML_CUDA_MAX_DEVICES) {
        return;
    }
    std::call_once(g_tc_rate_once[device], [device] { tc_rate_detect_impl(device); });
}

int ggml_cuda_tc_rate_full(int device) {
    if (device < 0 || device >= GGML_CUDA_MAX_DEVICES) {
        return -1;
    }
    const int v = g_tc_rate[device].load(std::memory_order_relaxed);
    return v == 0 ? -1 : (v >> 1);
}
