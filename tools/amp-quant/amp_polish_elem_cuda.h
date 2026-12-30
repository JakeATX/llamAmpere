#pragma once

// Lightweight slab arena, pinned async D2H staging, and GPU elementwise backward kernels
// for KL polish Pass B (tools/amp-quant/amp_polish_elem_cuda.cu).
// All CUDA entry points return false cleanly when built without CUDA, disabled via
// AMP_POLISH_ELEM_CUDA=0, or on invalid inputs, so callers fall back seamlessly to CPU.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <unordered_map>
#include <vector>

namespace amp {

// Reusable float buffer pool keyed by rounded capacity class.
// Eliminates repeated OS mmap/page-fault/zero-fill churn inside reverse-mode sweep_backward_impl.
class AmpPolishFloatArena {
public:
    static constexpr size_t kMinClass = 4096u;
    static constexpr size_t kMaxKeepPerClass = 8u;
    static constexpr size_t kMaxRetainedBytes = 512ULL << 20; // 512 MiB cap

    std::vector<float> acquire(size_t n) {
        if (n == 0) return {};
        const size_t cls = size_class(n);
        auto it = pools_.find(cls);
        if (it != pools_.end() && !it->second.empty()) {
            std::vector<float> buf = std::move(it->second.back());
            it->second.pop_back();
            retained_bytes_ -= buf.capacity() * sizeof(float);
            buf.resize(n);
            ++hits_;
            return buf;
        }
        ++misses_;
        std::vector<float> buf;
        buf.reserve(cls);
        buf.resize(n);
        return buf;
    }

    void release(std::vector<float> && buf) {
        const size_t cap = buf.capacity();
        if (cap < kMinClass || cap > (64ULL << 20)) return;
        const size_t cls = size_class(cap);
        if (cap < cls) return;
        const size_t bytes = cap * sizeof(float);
        auto & bucket = pools_[cls];
        if (bucket.size() >= kMaxKeepPerClass || retained_bytes_ + bytes > kMaxRetainedBytes) {
            return;
        }
        buf.clear();
        bucket.push_back(std::move(buf));
        retained_bytes_ += bytes;
    }

    void clear() {
        pools_.clear();
        retained_bytes_ = 0;
    }

    size_t retained_bytes() const { return retained_bytes_; }
    uint64_t hits() const { return hits_; }
    uint64_t misses() const { return misses_; }

private:
    static size_t size_class(size_t n) {
        if (n <= kMinClass) return kMinClass;
        size_t c = kMinClass;
        while (c < n && c < (size_t(1) << 30)) c <<= 1;
        return c;
    }

    std::unordered_map<size_t, std::vector<std::vector<float>>> pools_;
    size_t   retained_bytes_ = 0;
    uint64_t hits_           = 0;
    uint64_t misses_         = 0;
};

// Unary op IDs matching ggml_unary_op values used by amp_polish_cuda_unary_bwd.
enum AmpPolishUnaryOp : int {
    AMP_POLISH_UNARY_SILU       = 0,
    AMP_POLISH_UNARY_RELU       = 1,
    AMP_POLISH_UNARY_SIGMOID    = 2,
    AMP_POLISH_UNARY_TANH       = 3,
    AMP_POLISH_UNARY_GELU       = 4,
    AMP_POLISH_UNARY_GELU_QUICK = 5,
    AMP_POLISH_UNARY_SOFTPLUS   = 6,
};

// GLU op IDs matching ggml_glu_op enum values in ggml.h.
enum AmpPolishGluOp : int {
    AMP_POLISH_GLU_REGLU        = 0,
    AMP_POLISH_GLU_GEGLU        = 1,
    AMP_POLISH_GLU_SWIGLU       = 2,
    AMP_POLISH_GLU_SWIGLU_OAI   = 3,
    AMP_POLISH_GLU_GEGLU_ERF    = 4,
    AMP_POLISH_GLU_GEGLU_QUICK  = 5,
    AMP_POLISH_GLU_SWIGLU_CLAMP = 6,
};

// CPU reference implementations (header-only inline: available on CPU-only, CUDA, and MSVC builds).
inline float amp_polish_cpu_silu_f(float x) {
    const float xc = std::clamp(x, -40.0f, 40.0f);
    return x / (1.0f + std::exp(-xc));
}
inline float amp_polish_cpu_silu_d(float x) {
    const float xc = std::clamp(x, -40.0f, 40.0f);
    const float s = 1.0f / (1.0f + std::exp(-xc));
    return s * (1.0f + x * (1.0f - s));
}
inline float amp_polish_cpu_gelu_f(float x) {
    constexpr float k = 0.79788456080286535588f;
    const float inner = std::clamp(k * (x + 0.044715f * x * x * x), -20.0f, 20.0f);
    return 0.5f * x * (1.0f + std::tanh(inner));
}
inline float amp_polish_cpu_gelu_d(float x) {
    constexpr float k = 0.79788456080286535588f;
    const float x2 = x * x;
    const float inner = std::clamp(k * (x + 0.044715f * x * x2), -20.0f, 20.0f);
    const float th = std::tanh(inner);
    const float d_inner = k * (1.0f + 3.0f * 0.044715f * x2);
    return 0.5f * (1.0f + th) + 0.5f * x * (1.0f - th * th) * d_inner;
}
inline void amp_polish_cpu_sqr_bwd(const float * x, const float * go, int64_t n, float * gx) {
    for (int64_t i = 0; i < n; ++i) gx[i] = go[i] * (2.0f * x[i]);
}
inline void amp_polish_cpu_relu2_bwd(const float * pre_relu, const float * go, int64_t n, float * gx) {
    for (int64_t i = 0; i < n; ++i) {
        const float r = std::max(0.0f, pre_relu[i]);
        gx[i] = go[i] * (2.0f * r);
    }
}
inline void amp_polish_cpu_add_scale_acc(float * dst, const float * src, float scale, int64_t n) {
    for (int64_t i = 0; i < n; ++i) dst[i] += scale * src[i];
}
inline bool amp_polish_cpu_unary_bwd(int op, const float * x, const float * go, int64_t n, float * gx) {
    if (!x || !go || !gx || n < 0) return false;
    for (int64_t i = 0; i < n; ++i) {
        const float xi = x[i];
        float d = 0.0f;
        switch (op) {
            case AMP_POLISH_UNARY_SILU: d = amp_polish_cpu_silu_d(xi); break;
            case AMP_POLISH_UNARY_RELU: d = (xi > 0.0f) ? 1.0f : 0.0f; break;
            case AMP_POLISH_UNARY_SIGMOID: {
                const float s = 1.0f / (1.0f + std::exp(-std::clamp(xi, -40.0f, 40.0f)));
                d = s * (1.0f - s);
                break;
            }
            case AMP_POLISH_UNARY_TANH: {
                const float th = std::tanh(std::clamp(xi, -20.0f, 20.0f));
                d = 1.0f - th * th;
                break;
            }
            case AMP_POLISH_UNARY_GELU: d = amp_polish_cpu_gelu_d(xi); break;
            case AMP_POLISH_UNARY_GELU_QUICK: {
                const float s = 1.0f / (1.0f + std::exp(-std::clamp(1.702f * xi, -40.0f, 40.0f)));
                d = s * (1.0f + 1.702f * xi * (1.0f - s));
                break;
            }
            case AMP_POLISH_UNARY_SOFTPLUS:
                d = (xi > 20.0f) ? 1.0f : (1.0f / (1.0f + std::exp(-std::clamp(xi, -40.0f, 40.0f))));
                break;
            default:
                return false;
        }
        gx[i] = go[i] * d;
    }
    return true;
}
inline bool amp_polish_cpu_glu_bwd(
        int glu_op, const float * g, const float * u, const float * go,
        int64_t n, float alpha, float limit, float * dg, float * du) {
    if (!g || !u || !go || !dg || !du || n < 0) return false;
    for (int64_t i = 0; i < n; ++i) {
        const float a = g[i];
        const float b = u[i];
        const float gval = go[i];
        switch (glu_op) {
            case AMP_POLISH_GLU_SWIGLU_CLAMP: {
                const float ga = std::min(a, limit);
                const float ub = std::clamp(b, -limit, limit);
                const float fa = amp_polish_cpu_silu_f(ga);
                const float dfa = (a < limit) ? amp_polish_cpu_silu_d(ga) : 0.0f;
                du[i] = (b > -limit && b < limit) ? (gval * fa) : 0.0f;
                dg[i] = gval * ub * dfa;
                break;
            }
            case AMP_POLISH_GLU_SWIGLU_OAI: {
                const float ga = std::min(a, limit);
                const float ub = std::clamp(b, -limit, limit);
                const float s = 1.0f / (1.0f + std::exp(-std::clamp(alpha * ga, -40.0f, 40.0f)));
                const float fa = ga * s;
                const float dfa = (a < limit) ? (s * (1.0f + alpha * ga * (1.0f - s))) : 0.0f;
                du[i] = (b > -limit && b < limit) ? (gval * fa) : 0.0f;
                dg[i] = gval * (ub + 1.0f) * dfa;
                break;
            }
            case AMP_POLISH_GLU_GEGLU:
                du[i] = gval * amp_polish_cpu_gelu_f(a);
                dg[i] = gval * b * amp_polish_cpu_gelu_d(a);
                break;
            case AMP_POLISH_GLU_GEGLU_ERF: {
                constexpr float inv_sqrt2 = 0.70710678118654752440f;
                constexpr float inv_sqrt2pi = 0.39894228040143267794f;
                const float erf_v = std::erf(a * inv_sqrt2);
                const float fa = 0.5f * a * (1.0f + erf_v);
                const float dfa = 0.5f * (1.0f + erf_v) + a * inv_sqrt2pi * std::exp(-0.5f * a * a);
                du[i] = gval * fa;
                dg[i] = gval * b * dfa;
                break;
            }
            case AMP_POLISH_GLU_GEGLU_QUICK: {
                const float s = 1.0f / (1.0f + std::exp(-std::clamp(1.702f * a, -40.0f, 40.0f)));
                du[i] = gval * (a * s);
                dg[i] = gval * b * (s * (1.0f + 1.702f * a * (1.0f - s)));
                break;
            }
            case AMP_POLISH_GLU_REGLU:
                du[i] = gval * std::max(0.0f, a);
                dg[i] = gval * b * ((a > 0.0f) ? 1.0f : 0.0f);
                break;
            default:
                du[i] = gval * amp_polish_cpu_silu_f(a);
                dg[i] = gval * b * amp_polish_cpu_silu_d(a);
                break;
        }
    }
    return true;
}

#ifdef GGML_USE_CUDA
bool amp_polish_cuda_elem_enabled();
// Copies `n_bytes` from device pointer `dev_src` to host `host_dst` via a reusable pinned host
// staging buffer + dedicated copy stream (eliminates per-call pageable driver bounce buffer).
bool amp_polish_cuda_pinned_d2h(const void * dev_src, void * host_dst, size_t n_bytes);
bool amp_polish_cuda_sqr_bwd(const float * x, const float * go, int64_t n, float * gx);
bool amp_polish_cuda_relu2_bwd(const float * pre_relu, const float * go, int64_t n, float * gx);
bool amp_polish_cuda_add_scale_acc(float * dst, const float * src, float scale, int64_t n);
bool amp_polish_cuda_unary_bwd(int op, const float * x, const float * go, int64_t n, float * gx);
bool amp_polish_cuda_glu_bwd(
        int glu_op, const float * g, const float * u, const float * go,
        int64_t n, float alpha, float limit, float * dg, float * du);
// Runs live GPU-vs-CPU parity checks across all kernels; returns true iff max_abs_rel < 1e-5.
bool amp_polish_cuda_self_test(double * max_err_out);
void amp_polish_cuda_release_scratch();
#else
inline bool amp_polish_cuda_elem_enabled() { return false; }
inline bool amp_polish_cuda_pinned_d2h(const void *, void *, size_t) { return false; }
inline bool amp_polish_cuda_sqr_bwd(const float *, const float *, int64_t, float *) { return false; }
inline bool amp_polish_cuda_relu2_bwd(const float *, const float *, int64_t, float *) { return false; }
inline bool amp_polish_cuda_add_scale_acc(float *, const float *, float, int64_t) { return false; }
inline bool amp_polish_cuda_unary_bwd(int, const float *, const float *, int64_t, float *) { return false; }
inline bool amp_polish_cuda_glu_bwd(int, const float *, const float *, const float *, int64_t, float, float, float *, float *) { return false; }
inline bool amp_polish_cuda_self_test(double * max_err_out) { if (max_err_out) *max_err_out = 0.0; return true; }
inline void amp_polish_cuda_release_scratch() {}
#endif

} // namespace amp
