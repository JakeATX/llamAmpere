#include "amp_polish_elem_cuda.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <vector>

namespace amp {

namespace {

static inline float cpu_silu_f(float x) {
    const float xc = std::clamp(x, -40.0f, 40.0f);
    return x / (1.0f + std::exp(-xc));
}

static inline float cpu_silu_d(float x) {
    const float xc = std::clamp(x, -40.0f, 40.0f);
    const float s = 1.0f / (1.0f + std::exp(-xc));
    return s * (1.0f + x * (1.0f - s));
}

static inline float cpu_gelu_f(float x) {
    constexpr float k = 0.79788456080286535588f;
    const float x3 = x * x * x;
    const float inner = std::clamp(k * (x + 0.044715f * x3), -20.0f, 20.0f);
    return 0.5f * x * (1.0f + std::tanh(inner));
}

static inline float cpu_gelu_d(float x) {
    constexpr float k = 0.79788456080286535588f;
    const float x2 = x * x;
    const float inner = std::clamp(k * (x + 0.044715f * x * x2), -20.0f, 20.0f);
    const float th = std::tanh(inner);
    const float d_inner = k * (1.0f + 3.0f * 0.044715f * x2);
    return 0.5f * (1.0f + th) + 0.5f * x * (1.0f - th * th) * d_inner;
}

static __device__ __forceinline__ float dev_clamp(float x, float lo, float hi) {
    return fminf(hi, fmaxf(lo, x));
}

static __device__ __forceinline__ float dev_silu_f(float x) {
    const float xc = dev_clamp(x, -40.0f, 40.0f);
    return x / (1.0f + __expf(-xc));
}

static __device__ __forceinline__ float dev_silu_d(float x) {
    const float xc = dev_clamp(x, -40.0f, 40.0f);
    const float s = 1.0f / (1.0f + __expf(-xc));
    return s * (1.0f + x * (1.0f - s));
}

static __device__ __forceinline__ float dev_gelu_f(float x) {
    constexpr float k = 0.79788456080286535588f;
    const float inner = dev_clamp(k * (x + 0.044715f * x * x * x), -20.0f, 20.0f);
    return 0.5f * x * (1.0f + tanhf(inner));
}

static __device__ __forceinline__ float dev_gelu_d(float x) {
    constexpr float k = 0.79788456080286535588f;
    const float x2 = x * x;
    const float inner = dev_clamp(k * (x + 0.044715f * x * x2), -20.0f, 20.0f);
    const float th = tanhf(inner);
    const float d_inner = k * (1.0f + 3.0f * 0.044715f * x2);
    return 0.5f * (1.0f + th) + 0.5f * x * (1.0f - th * th) * d_inner;
}

__global__ void k_polish_sqr_bwd(const float * __restrict__ x, const float * __restrict__ go, int64_t n, float * __restrict__ gx) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) gx[i] = go[i] * (2.0f * x[i]);
}

__global__ void k_polish_relu2_bwd(const float * __restrict__ pre_relu, const float * __restrict__ go, int64_t n, float * __restrict__ gx) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const float r = fmaxf(0.0f, pre_relu[i]);
        gx[i] = go[i] * (2.0f * r);
    }
}

__global__ void k_polish_add_scale_acc(float * __restrict__ dst, const float * __restrict__ src, float scale, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] += scale * src[i];
}

__global__ void k_polish_unary_bwd(int op, const float * __restrict__ x, const float * __restrict__ go, int64_t n, float * __restrict__ gx) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float xi = x[i];
    float d = 0.0f;
    switch (op) {
        case AMP_POLISH_UNARY_SILU:
            d = dev_silu_d(xi);
            break;
        case AMP_POLISH_UNARY_RELU:
            d = (xi > 0.0f) ? 1.0f : 0.0f;
            break;
        case AMP_POLISH_UNARY_SIGMOID: {
            const float s = 1.0f / (1.0f + __expf(-dev_clamp(xi, -40.0f, 40.0f)));
            d = s * (1.0f - s);
            break;
        }
        case AMP_POLISH_UNARY_TANH: {
            const float th = tanhf(dev_clamp(xi, -20.0f, 20.0f));
            d = 1.0f - th * th;
            break;
        }
        case AMP_POLISH_UNARY_GELU:
            d = dev_gelu_d(xi);
            break;
        case AMP_POLISH_UNARY_GELU_QUICK: {
            const float s = 1.0f / (1.0f + __expf(-dev_clamp(1.702f * xi, -40.0f, 40.0f)));
            d = s * (1.0f + 1.702f * xi * (1.0f - s));
            break;
        }
        case AMP_POLISH_UNARY_SOFTPLUS:
            d = (xi > 20.0f) ? 1.0f : (1.0f / (1.0f + __expf(-dev_clamp(xi, -40.0f, 40.0f))));
            break;
        default:
            d = 0.0f;
            break;
    }
    gx[i] = go[i] * d;
}

__global__ void k_polish_glu_bwd(
        int glu_op, const float * __restrict__ g, const float * __restrict__ u,
        const float * __restrict__ go, int64_t n, float alpha, float limit,
        float * __restrict__ dg, float * __restrict__ du) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float a = g[i];
    const float b = u[i];
    const float gval = go[i];
    float dgp = 0.0f, dup = 0.0f;
    switch (glu_op) {
        case AMP_POLISH_GLU_SWIGLU_CLAMP: {
            const float ga = fminf(a, limit);
            const float ub = dev_clamp(b, -limit, limit);
            const float fa = dev_silu_f(ga);
            const float dfa = (a < limit) ? dev_silu_d(ga) : 0.0f;
            dup = (b > -limit && b < limit) ? (gval * fa) : 0.0f;
            dgp = gval * ub * dfa;
            break;
        }
        case AMP_POLISH_GLU_SWIGLU_OAI: {
            const float ga = fminf(a, limit);
            const float ub = dev_clamp(b, -limit, limit);
            const float s = 1.0f / (1.0f + __expf(-dev_clamp(alpha * ga, -40.0f, 40.0f)));
            const float fa = ga * s;
            const float dfa = (a < limit) ? (s * (1.0f + alpha * ga * (1.0f - s))) : 0.0f;
            dup = (b > -limit && b < limit) ? (gval * fa) : 0.0f;
            dgp = gval * (ub + 1.0f) * dfa;
            break;
        }
        case AMP_POLISH_GLU_GEGLU:
            dup = gval * dev_gelu_f(a);
            dgp = gval * b * dev_gelu_d(a);
            break;
        case AMP_POLISH_GLU_GEGLU_ERF: {
            constexpr float inv_sqrt2 = 0.70710678118654752440f;
            constexpr float inv_sqrt2pi = 0.39894228040143267794f;
            const float erf_v = erff(a * inv_sqrt2);
            const float fa = 0.5f * a * (1.0f + erf_v);
            const float dfa = 0.5f * (1.0f + erf_v) + a * inv_sqrt2pi * __expf(-0.5f * a * a);
            dup = gval * fa;
            dgp = gval * b * dfa;
            break;
        }
        case AMP_POLISH_GLU_GEGLU_QUICK: {
            const float s = 1.0f / (1.0f + __expf(-dev_clamp(1.702f * a, -40.0f, 40.0f)));
            dup = gval * (a * s);
            dgp = gval * b * (s * (1.0f + 1.702f * a * (1.0f - s)));
            break;
        }
        case AMP_POLISH_GLU_REGLU:
            dup = gval * fmaxf(0.0f, a);
            dgp = gval * b * ((a > 0.0f) ? 1.0f : 0.0f);
            break;
        default: // SWIGLU
            dup = gval * dev_silu_f(a);
            dgp = gval * b * dev_silu_d(a);
            break;
    }
    dg[i] = dgp;
    du[i] = dup;
}

struct PolishElemScratch {
    std::mutex   mu;
    cudaStream_t stream     = nullptr;
    void *       pin_host   = nullptr;
    size_t       pin_cap    = 0;
    float *      dev_a      = nullptr;
    float *      dev_b      = nullptr;
    float *      dev_c      = nullptr;
    float *      dev_d      = nullptr;
    float *      dev_e      = nullptr;
    size_t       dev_cap    = 0; // floats per buffer

    void release() {
        if (pin_host) { cudaFreeHost(pin_host); pin_host = nullptr; pin_cap = 0; }
        if (dev_a) { cudaFree(dev_a); dev_a = nullptr; }
        if (dev_b) { cudaFree(dev_b); dev_b = nullptr; }
        if (dev_c) { cudaFree(dev_c); dev_c = nullptr; }
        if (dev_d) { cudaFree(dev_d); dev_d = nullptr; }
        if (dev_e) { cudaFree(dev_e); dev_e = nullptr; }
        dev_cap = 0;
        if (stream) { cudaStreamDestroy(stream); stream = nullptr; }
    }

    ~PolishElemScratch() { release(); }

    bool ensure_stream() {
        if (stream) return true;
        return cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) == cudaSuccess;
    }

    bool ensure_pinned(size_t need_bytes) {
        if (need_bytes <= pin_cap && pin_host) return true;
        if (need_bytes > (256ULL << 20)) return false;
        if (pin_host) { cudaFreeHost(pin_host); pin_host = nullptr; pin_cap = 0; }
        size_t alloc_b = std::max<size_t>(need_bytes, 4ULL << 20);
        if (cudaMallocHost(&pin_host, alloc_b) != cudaSuccess) {
            pin_host = nullptr;
            return false;
        }
        pin_cap = alloc_b;
        return true;
    }

    bool ensure_dev(size_t need_floats, int n_bufs) {
        if (need_floats > (64ULL << 20)) return false;
        if (need_floats > dev_cap) {
            if (dev_a) { cudaFree(dev_a); dev_a = nullptr; }
            if (dev_b) { cudaFree(dev_b); dev_b = nullptr; }
            if (dev_c) { cudaFree(dev_c); dev_c = nullptr; }
            if (dev_d) { cudaFree(dev_d); dev_d = nullptr; }
            if (dev_e) { cudaFree(dev_e); dev_e = nullptr; }
            dev_cap = 0;
            const size_t bytes = need_floats * sizeof(float);
            if (cudaMalloc(&dev_a, bytes) != cudaSuccess ||
                cudaMalloc(&dev_b, bytes) != cudaSuccess ||
                cudaMalloc(&dev_c, bytes) != cudaSuccess ||
                cudaMalloc(&dev_d, bytes) != cudaSuccess ||
                cudaMalloc(&dev_e, bytes) != cudaSuccess) {
                release();
                return false;
            }
            dev_cap = need_floats;
        }
        (void) n_bufs;
        return ensure_stream();
    }
};

static PolishElemScratch g_scratch;

} // namespace

// ---------- CUDA entry points ----------

bool amp_polish_cuda_elem_enabled() {
    static const bool on = []() {
        const char * e = std::getenv("AMP_POLISH_ELEM_CUDA");
        return !(e && std::strcmp(e, "0") == 0);
    }();
    return on;
}

bool amp_polish_cuda_pinned_d2h(const void * dev_src, void * host_dst, size_t n_bytes) {
    static const bool on = []() {
        const char * e = std::getenv("AMP_POLISH_PINNED_D2H");
        return !(e && std::strcmp(e, "0") == 0);
    }();
    if (!on || !dev_src || !host_dst || n_bytes == 0 || n_bytes > (256ULL << 20)) return false;
    std::lock_guard<std::mutex> lk(g_scratch.mu);
    if (!g_scratch.ensure_stream() || !g_scratch.ensure_pinned(n_bytes)) return false;
    if (cudaMemcpyAsync(g_scratch.pin_host, dev_src, n_bytes, cudaMemcpyDeviceToHost, g_scratch.stream) != cudaSuccess) {
        return false;
    }
    if (cudaStreamSynchronize(g_scratch.stream) != cudaSuccess) return false;
    std::memcpy(host_dst, g_scratch.pin_host, n_bytes);
    return true;
}

bool amp_polish_cuda_sqr_bwd(const float * x, const float * go, int64_t n, float * gx) {
    if (!amp_polish_cuda_elem_enabled() || !x || !go || !gx || n <= 0) return false;
    std::lock_guard<std::mutex> lk(g_scratch.mu);
    if (!g_scratch.ensure_dev((size_t) n, 3)) return false;
    const size_t nb = (size_t) n * sizeof(float);
    const cudaStream_t s = g_scratch.stream;
    if (cudaMemcpyAsync(g_scratch.dev_a, x, nb, cudaMemcpyHostToDevice, s) != cudaSuccess ||
        cudaMemcpyAsync(g_scratch.dev_b, go, nb, cudaMemcpyHostToDevice, s) != cudaSuccess) {
        return false;
    }
    const int threads = 256;
    const int blocks = (int) ((n + threads - 1) / threads);
    k_polish_sqr_bwd<<<blocks, threads, 0, s>>>(g_scratch.dev_a, g_scratch.dev_b, n, g_scratch.dev_c);
    if (cudaGetLastError() != cudaSuccess) return false;
    if (cudaMemcpyAsync(gx, g_scratch.dev_c, nb, cudaMemcpyDeviceToHost, s) != cudaSuccess) return false;
    return cudaStreamSynchronize(s) == cudaSuccess;
}

bool amp_polish_cuda_relu2_bwd(const float * pre_relu, const float * go, int64_t n, float * gx) {
    if (!amp_polish_cuda_elem_enabled() || !pre_relu || !go || !gx || n <= 0) return false;
    std::lock_guard<std::mutex> lk(g_scratch.mu);
    if (!g_scratch.ensure_dev((size_t) n, 3)) return false;
    const size_t nb = (size_t) n * sizeof(float);
    const cudaStream_t s = g_scratch.stream;
    if (cudaMemcpyAsync(g_scratch.dev_a, pre_relu, nb, cudaMemcpyHostToDevice, s) != cudaSuccess ||
        cudaMemcpyAsync(g_scratch.dev_b, go, nb, cudaMemcpyHostToDevice, s) != cudaSuccess) {
        return false;
    }
    const int threads = 256;
    const int blocks = (int) ((n + threads - 1) / threads);
    k_polish_relu2_bwd<<<blocks, threads, 0, s>>>(g_scratch.dev_a, g_scratch.dev_b, n, g_scratch.dev_c);
    if (cudaGetLastError() != cudaSuccess) return false;
    if (cudaMemcpyAsync(gx, g_scratch.dev_c, nb, cudaMemcpyDeviceToHost, s) != cudaSuccess) return false;
    return cudaStreamSynchronize(s) == cudaSuccess;
}

bool amp_polish_cuda_add_scale_acc(float * dst, const float * src, float scale, int64_t n) {
    if (!amp_polish_cuda_elem_enabled() || !dst || !src || n <= 0) return false;
    std::lock_guard<std::mutex> lk(g_scratch.mu);
    if (!g_scratch.ensure_dev((size_t) n, 2)) return false;
    const size_t nb = (size_t) n * sizeof(float);
    const cudaStream_t s = g_scratch.stream;
    if (cudaMemcpyAsync(g_scratch.dev_a, dst, nb, cudaMemcpyHostToDevice, s) != cudaSuccess ||
        cudaMemcpyAsync(g_scratch.dev_b, src, nb, cudaMemcpyHostToDevice, s) != cudaSuccess) {
        return false;
    }
    const int threads = 256;
    const int blocks = (int) ((n + threads - 1) / threads);
    k_polish_add_scale_acc<<<blocks, threads, 0, s>>>(g_scratch.dev_a, g_scratch.dev_b, scale, n);
    if (cudaGetLastError() != cudaSuccess) return false;
    if (cudaMemcpyAsync(dst, g_scratch.dev_a, nb, cudaMemcpyDeviceToHost, s) != cudaSuccess) return false;
    return cudaStreamSynchronize(s) == cudaSuccess;
}

bool amp_polish_cuda_unary_bwd(int op, const float * x, const float * go, int64_t n, float * gx) {
    if (!amp_polish_cuda_elem_enabled() || !x || !go || !gx || n <= 0) return false;
    std::lock_guard<std::mutex> lk(g_scratch.mu);
    if (!g_scratch.ensure_dev((size_t) n, 3)) return false;
    const size_t nb = (size_t) n * sizeof(float);
    const cudaStream_t s = g_scratch.stream;
    if (cudaMemcpyAsync(g_scratch.dev_a, x, nb, cudaMemcpyHostToDevice, s) != cudaSuccess ||
        cudaMemcpyAsync(g_scratch.dev_b, go, nb, cudaMemcpyHostToDevice, s) != cudaSuccess) {
        return false;
    }
    const int threads = 256;
    const int blocks = (int) ((n + threads - 1) / threads);
    k_polish_unary_bwd<<<blocks, threads, 0, s>>>(op, g_scratch.dev_a, g_scratch.dev_b, n, g_scratch.dev_c);
    if (cudaGetLastError() != cudaSuccess) return false;
    if (cudaMemcpyAsync(gx, g_scratch.dev_c, nb, cudaMemcpyDeviceToHost, s) != cudaSuccess) return false;
    return cudaStreamSynchronize(s) == cudaSuccess;
}

bool amp_polish_cuda_glu_bwd(
        int glu_op, const float * g, const float * u, const float * go,
        int64_t n, float alpha, float limit, float * dg, float * du) {
    if (!amp_polish_cuda_elem_enabled() || !g || !u || !go || !dg || !du || n <= 0) return false;
    std::lock_guard<std::mutex> lk(g_scratch.mu);
    if (!g_scratch.ensure_dev((size_t) n, 5)) return false;
    const size_t nb = (size_t) n * sizeof(float);
    const cudaStream_t s = g_scratch.stream;
    if (cudaMemcpyAsync(g_scratch.dev_a, g, nb, cudaMemcpyHostToDevice, s) != cudaSuccess ||
        cudaMemcpyAsync(g_scratch.dev_b, u, nb, cudaMemcpyHostToDevice, s) != cudaSuccess ||
        cudaMemcpyAsync(g_scratch.dev_c, go, nb, cudaMemcpyHostToDevice, s) != cudaSuccess) {
        return false;
    }
    const int threads = 256;
    const int blocks = (int) ((n + threads - 1) / threads);
    k_polish_glu_bwd<<<blocks, threads, 0, s>>>(glu_op, g_scratch.dev_a, g_scratch.dev_b, g_scratch.dev_c, n, alpha, limit, g_scratch.dev_d, g_scratch.dev_e);
    if (cudaGetLastError() != cudaSuccess) return false;
    if (cudaMemcpyAsync(dg, g_scratch.dev_d, nb, cudaMemcpyDeviceToHost, s) != cudaSuccess ||
        cudaMemcpyAsync(du, g_scratch.dev_e, nb, cudaMemcpyDeviceToHost, s) != cudaSuccess) {
        return false;
    }
    return cudaStreamSynchronize(s) == cudaSuccess;
}

bool amp_polish_cuda_self_test(double * max_err_out) {
    constexpr int64_t N = 4096;
    std::vector<float> x(N), u(N), go(N), c0(N), c1(N), g0(N), g1(N);
    for (int64_t i = 0; i < N; ++i) {
        const float t = ((float) i - 2048.0f) * 0.004f;
        x[i] = t;
        u[i] = std::sin(t * 1.7f) * 2.0f;
        go[i] = std::cos(t * 0.9f);
    }
    double max_err = 0.0;
    auto chk = [&](const std::vector<float> & ref, const std::vector<float> & got) {
        for (int64_t i = 0; i < N; ++i) {
            const double diff = std::fabs((double) ref[i] - (double) got[i]);
            const double denom = std::max(1.0, std::fabs((double) ref[i]));
            max_err = std::max(max_err, diff / denom);
        }
    };
    amp_polish_cpu_sqr_bwd(x.data(), go.data(), N, c0.data());
    if (!amp_polish_cuda_sqr_bwd(x.data(), go.data(), N, g0.data())) return false;
    chk(c0, g0);

    amp_polish_cpu_relu2_bwd(x.data(), go.data(), N, c0.data());
    if (!amp_polish_cuda_relu2_bwd(x.data(), go.data(), N, g0.data())) return false;
    chk(c0, g0);

    for (int op = 0; op <= AMP_POLISH_UNARY_SOFTPLUS; ++op) {
        if (!amp_polish_cpu_unary_bwd(op, x.data(), go.data(), N, c0.data())) return false;
        if (!amp_polish_cuda_unary_bwd(op, x.data(), go.data(), N, g0.data())) return false;
        chk(c0, g0);
    }
    for (int gop = 0; gop <= AMP_POLISH_GLU_SWIGLU_CLAMP; ++gop) {
        if (!amp_polish_cpu_glu_bwd(gop, x.data(), u.data(), go.data(), N, 1.702f, 6.0f, c0.data(), c1.data())) return false;
        if (!amp_polish_cuda_glu_bwd(gop, x.data(), u.data(), go.data(), N, 1.702f, 6.0f, g0.data(), g1.data())) return false;
        chk(c0, g0);
        chk(c1, g1);
    }
    c0 = x; g0 = x;
    amp_polish_cpu_add_scale_acc(c0.data(), u.data(), -0.375f, N);
    if (!amp_polish_cuda_add_scale_acc(g0.data(), u.data(), -0.375f, N)) return false;
    chk(c0, g0);

    if (max_err_out) *max_err_out = max_err;
    return max_err < 1e-5;
}

void amp_polish_cuda_release_scratch() {
    std::lock_guard<std::mutex> lk(g_scratch.mu);
    g_scratch.release();
}

} // namespace amp
