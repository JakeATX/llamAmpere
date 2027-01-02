#pragma once

// Lightweight slab arena, pinned async D2H staging, GPU-resident activation/gradient pools,
// and zero-copy device-pointer-native backward kernels for KL polish Pass B
// (tools/amp-quant/amp_polish_elem_cuda.cu).
// All CUDA entry points return false cleanly when built without CUDA or on invalid inputs, so callers
// fall back seamlessly to CPU. The elementwise backward kernels also do so without AMP_POLISH_ELEM_CUDA=1
// (opt-in); the GPU tape is opt-in too (AMP_POLISH_GPU_TAPE=1).

#include "ggml.h"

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

// Unary op IDs matching amp_polish_cpu_unary_bwd / amp_polish_cuda_unary_bwd / amp_polish_gpu_unary_bwd.
enum AmpPolishUnaryOp : int {
    AMP_POLISH_UNARY_SILU        = 0,
    AMP_POLISH_UNARY_RELU        = 1,
    AMP_POLISH_UNARY_SIGMOID     = 2,
    AMP_POLISH_UNARY_TANH        = 3,
    AMP_POLISH_UNARY_GELU        = 4,
    AMP_POLISH_UNARY_GELU_QUICK  = 5,
    AMP_POLISH_UNARY_SOFTPLUS    = 6,
    AMP_POLISH_UNARY_GELU_ERF    = 7,
    AMP_POLISH_UNARY_ELU         = 8,
    AMP_POLISH_UNARY_ABS         = 9,
    AMP_POLISH_UNARY_EXP         = 10,
    AMP_POLISH_UNARY_EXPM1       = 11,
    AMP_POLISH_UNARY_HARDSIGMOID = 12,
    AMP_POLISH_UNARY_HARDSWISH   = 13,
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
            case AMP_POLISH_UNARY_GELU_ERF: {
                constexpr float inv_sqrt2 = 0.70710678118654752440f;
                constexpr float inv_sqrt2pi = 0.39894228040143267794f;
                d = 0.5f * (1.0f + std::erf(xi * inv_sqrt2)) + xi * inv_sqrt2pi * std::exp(-0.5f * xi * xi);
                break;
            }
            case AMP_POLISH_UNARY_ELU:
                d = (xi > 0.0f) ? 1.0f : std::exp(std::clamp(xi, -40.0f, 20.0f));
                break;
            case AMP_POLISH_UNARY_ABS:
                d = (xi > 0.0f) ? 1.0f : ((xi < 0.0f) ? -1.0f : 0.0f);
                break;
            case AMP_POLISH_UNARY_EXP:
            case AMP_POLISH_UNARY_EXPM1:
                d = std::exp(std::clamp(xi, -40.0f, 20.0f));
                break;
            case AMP_POLISH_UNARY_HARDSIGMOID:
                d = (xi > -3.0f && xi < 3.0f) ? (1.0f / 6.0f) : 0.0f;
                break;
            case AMP_POLISH_UNARY_HARDSWISH:
                d = (xi <= -3.0f) ? 0.0f : ((xi >= 3.0f) ? 1.0f : ((2.0f * xi + 3.0f) / 6.0f));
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

// =========================================================================
// GPU-Resident Activation Slab Pool & Gradient Pool (handle-based, header-clean)
// =========================================================================
struct AmpGpuActSlabPool;
struct AmpGpuGradPool;
struct AmpPinnedSpillPool;

struct AmpGpuNormRowStats {
    double  peak    = 0.0;
    double  median  = 0.0;
    int64_t index   = -1;
    size_t  clipped = 0;
    bool    valid   = true;
};

// Returns native byte width for scalar capture types (F32/I32=4, F16/BF16=2, I64=8), or 0.
inline int amp_polish_native_elem_bytes(int ggml_type_id) {
    switch (ggml_type_id) {
        case GGML_TYPE_F32:
        case GGML_TYPE_I32:  return 4;
        case GGML_TYPE_F16:
        case GGML_TYPE_BF16: return 2;
        case GGML_TYPE_I64:  return 8;
        default:             return 0;
    }
}

#ifdef GGML_USE_CUDA
bool amp_polish_cuda_elem_enabled();
bool amp_polish_gpu_tape_enabled();
bool amp_polish_gpu_sync_timers_enabled();
// Shared tape CUDA stream & cuBLAS handle (CUBLAS_POINTER_MODE_HOST, strict FP32 math), returned as void*.
void * amp_polish_gpu_stream_ptr();
void * amp_polish_gpu_cublas_ptr();
// Copies `n_bytes` from device pointer `dev_src` to host `host_dst` via a reusable pinned host
// staging buffer + dedicated copy stream (eliminates per-call pageable driver bounce buffer).
bool amp_polish_cuda_pinned_d2h(const void * dev_src, void * host_dst, size_t n_bytes);
// Legacy host->GPU->host elementwise entry points (kept for unit tests & non-tape callers).
bool amp_polish_cuda_sqr_bwd(const float * x, const float * go, int64_t n, float * gx);
bool amp_polish_cuda_relu2_bwd(const float * pre_relu, const float * go, int64_t n, float * gx);
bool amp_polish_cuda_add_scale_acc(float * dst, const float * src, float scale, int64_t n);
bool amp_polish_cuda_unary_bwd(int op, const float * x, const float * go, int64_t n, float * gx);
bool amp_polish_cuda_glu_bwd(
        int glu_op, const float * g, const float * u, const float * go,
        int64_t n, float alpha, float limit, float * dg, float * du);
// Runs live GPU-vs-CPU parity checks across all legacy kernels; returns true iff max_abs_rel < 1e-5.
bool amp_polish_cuda_self_test(double * max_err_out);
// Runs live GPU-resident tape unit test: multi-op backward chain, fan-out accumulation,
// broadcast/view/permute/rope/softmax/flash_attn/mul_mat/mul_mat_id, and tight-VRAM overflow fallback.
bool amp_polish_gpu_tape_self_test(double * max_err_out);
void amp_polish_cuda_release_scratch();

// ---------- Activation Slab Pool (chunked bump allocator, reused across sequences) ----------
AmpGpuActSlabPool * amp_gpu_act_pool_create(size_t max_budget_bytes = 0);
void                amp_gpu_act_pool_destroy(AmpGpuActSlabPool * pool);
void                amp_gpu_act_pool_reset(AmpGpuActSlabPool * pool);
void                amp_gpu_act_pool_set_budget(AmpGpuActSlabPool * pool, size_t max_budget_bytes);
float *             amp_gpu_act_pool_alloc(AmpGpuActSlabPool * pool, size_t n_floats);
void *              amp_gpu_act_pool_alloc_bytes(AmpGpuActSlabPool * pool, size_t n_bytes);
size_t              amp_gpu_act_pool_allocated_bytes(const AmpGpuActSlabPool * pool);
size_t              amp_gpu_act_pool_used_bytes(const AmpGpuActSlabPool * pool);

// ---------- Pinned Host Spill Ring (native-dtype overflow backing when VRAM arena fills) ----------
AmpPinnedSpillPool * amp_pinned_spill_create(size_t max_budget_bytes = 0);
void                 amp_pinned_spill_destroy(AmpPinnedSpillPool * pool);
void                 amp_pinned_spill_reset(AmpPinnedSpillPool * pool);
void *               amp_pinned_spill_alloc(AmpPinnedSpillPool * pool, size_t n_bytes);
size_t               amp_pinned_spill_allocated_bytes(const AmpPinnedSpillPool * pool);
size_t               amp_pinned_spill_used_bytes(const AmpPinnedSpillPool * pool);

// ---------- Gradient Buffer Pool (power-of-2 free list, reused across nodes & sequences) ----------
AmpGpuGradPool * amp_gpu_grad_pool_create(size_t max_budget_bytes = 0);
void             amp_gpu_grad_pool_destroy(AmpGpuGradPool * pool);
void             amp_gpu_grad_pool_set_budget(AmpGpuGradPool * pool, size_t max_budget_bytes);
float *          amp_gpu_grad_pool_acquire(AmpGpuGradPool * pool, size_t n_floats);
float *          amp_gpu_grad_pool_acquire_zeroed(AmpGpuGradPool * pool, size_t n_floats);
void             amp_gpu_grad_pool_release(AmpGpuGradPool * pool, float * ptr, size_t n_floats);
void *           amp_gpu_grad_pool_acquire_bytes(AmpGpuGradPool * pool, size_t n_bytes);
void             amp_gpu_grad_pool_release_bytes(AmpGpuGradPool * pool, void * ptr, size_t n_bytes);
void             amp_gpu_grad_pool_clear(AmpGpuGradPool * pool);
size_t           amp_gpu_grad_pool_retained_bytes(const AmpGpuGradPool * pool);

// ---------- GPU Stream Transfer & Capture Helpers ----------
// Captures a contiguous device tensor (F32=0, F16=1, BF16=30 in ggml_type) into F32 device memory `d_dst`.
// Synchronizes on the copy stream before returning so ggml_backend_sched can safely reuse `dev_src`.
bool amp_polish_gpu_capture_to_f32(const void * dev_src, int ggml_type_id, int64_t nel, float * d_dst);
// Captures a contiguous device tensor in its native dtype (F32/F16/BF16/I32/I64) without widening.
// Synchronizes the D2D copy so ggml_backend_sched (cudaStreamNonBlocking) cannot overwrite `dev_src`.
bool amp_polish_gpu_capture_native(const void * dev_src, int ggml_type_id, int64_t nel, void * d_dst, size_t * bytes_out = nullptr);
// Copies a contiguous device tensor in its native dtype into a pinned host spill slot.
bool amp_polish_gpu_spill_d2h_native(const void * dev_src, int ggml_type_id, int64_t nel, void * h_pinned_dst, size_t * bytes_out = nullptr);
// Widens native-dtype device tensor (F32/F16/BF16) to F32 asynchronously on the tape stream (NO sync).
bool amp_polish_gpu_widen_to_f32_async(const void * d_src_native, int ggml_type_id, int64_t nel, float * d_dst_f32);
// Uploads native-dtype host pinned buffer (F32/F16/BF16) to GPU and widens to F32 asynchronously (d_tmp_native optional for F16/BF16).
bool amp_polish_gpu_upload_native_to_f32(const void * h_src_native, int ggml_type_id, int64_t nel, float * d_dst_f32, void * d_tmp_native = nullptr);
bool amp_polish_gpu_copy_d2d(const float * d_src, float * d_dst, int64_t nel);
bool amp_polish_gpu_copy_d2d_bytes(const void * d_src, void * d_dst, size_t n_bytes);
bool amp_polish_gpu_copy_d2h(const float * d_src, float * h_dst, int64_t nel);
bool amp_polish_gpu_copy_d2h_bytes(const void * d_src, void * h_dst, size_t n_bytes);
bool amp_polish_gpu_copy_h2d(const float * h_src, float * d_dst, int64_t nel);
bool amp_polish_gpu_copy_h2d_bytes(const void * h_src, void * d_dst, size_t n_bytes);
bool amp_polish_gpu_zero(float * d_dst, int64_t nel);
bool amp_polish_gpu_zero_bytes(void * d_dst, size_t n_bytes);
bool amp_polish_gpu_sync();

// ---------- Zero-Copy Device-Pointer-Native Backward Kernels (all run on ONE stream, NO H2D/D2H/sync) ----------
bool amp_polish_gpu_scale_copy(float * d_dst, const float * d_src, float scale, int64_t n);
bool amp_polish_gpu_add_scale_acc(float * d_dst, const float * d_src, float scale, int64_t n);
bool amp_polish_gpu_add_broadcast_acc(
        float * d_dst, const int64_t dst_ne[4],
        const float * d_src, const int64_t src_ne[4],
        float scale, bool overwrite);
bool amp_polish_gpu_mul_1d_bwd(
        const float * d_x0, const float * d_w1, const float * d_go,
        int64_t n_rows, int64_t s0, float * d_g0, float * d_gw);
// GPU-side token-norm clipping reduction matching amp_polish_accumulate_rows without copying (x, dy) to host.
// Transfers only the tiny [width] accumulated gradient vector (and optional scalar stats) back to host.
bool amp_polish_gpu_norm_rows_accum(
        const float * d_x, const float * d_dy,
        int64_t tokens, int64_t heads, int64_t width,
        double cap_mult, float * h_grad_out, AmpGpuNormRowStats * stats_out);
bool amp_polish_gpu_mul_eq_bwd(
        const float * d_x0, const float * d_x1, const float * d_go,
        int64_t n, float * d_g0, float * d_g1);
bool amp_polish_gpu_rms_norm_bwd(
        const float * d_x, const float * d_go,
        int64_t n_rows, int64_t K, float eps, float * d_gx);
bool amp_polish_gpu_norm_bwd(
        const float * d_x, const float * d_go,
        int64_t n_rows, int64_t K, float eps, float * d_gx);
bool amp_polish_gpu_unary_bwd(int op, const float * d_x, const float * d_go, int64_t n, float * d_gx);
bool amp_polish_gpu_clamp_bwd(
        const float * d_x, const float * d_go, int64_t n, float cmin, float cmax, float * d_gx);
bool amp_polish_gpu_sqr_bwd(const float * d_x, const float * d_go, int64_t n, float * d_gx);
bool amp_polish_gpu_relu2_bwd(const float * d_pre_relu, const float * d_go, int64_t n, float * d_gx);
bool amp_polish_gpu_sqrt_bwd(const float * d_x, const float * d_go, int64_t n, float * d_gx);
bool amp_polish_gpu_sum_mean_rows_bwd(const float * d_go, int64_t n_rows, int64_t K, float factor, float * d_gx);
bool amp_polish_gpu_glu_bwd(
        int glu_op, const float * d_g, const float * d_u, const float * d_go,
        int64_t n, float alpha, float limit, float * d_dg, float * d_du);
bool amp_polish_gpu_glu_packed_bwd(
        int glu_op, bool swapped, const float * d_x, const float * d_go,
        int64_t n_rows, int64_t H, float alpha, float limit, float * d_gx);
bool amp_polish_gpu_softmax_bwd(
        const float * d_y, const float * d_go, int64_t n_rows, int64_t K, float scale, float * d_gx);
bool amp_polish_gpu_l2_norm_bwd(
        const float * d_x, const float * d_go, int64_t n_rows, int64_t K, float eps, float * d_gx);
bool amp_polish_gpu_rope_bwd(
        const float * d_go, const int32_t * h_pos, int64_t n_pos,
        const float * h_ff_opt, int64_t n_ff,
        int64_t ne0, int64_t ne1, int64_t ne2, int64_t ne3,
        int n_dims, int mode, int eff_dims, int offset,
        float freq_base, float freq_scale, float ext_factor, float attn_factor,
        float corr_lo, float corr_hi,
        int sec0, int sec1, int sec2, int sec3,
        float * d_gx);
bool amp_polish_gpu_permute_bwd(
        const float * d_go, const int64_t sne[4], const int64_t dne[4],
        int ax0, int ax1, int ax2, int ax3, float * d_gx);
bool amp_polish_gpu_transpose_bwd(
        const float * d_go, const int64_t sne[4], const int64_t dne[4], float * d_gx);
bool amp_polish_gpu_concat_bwd(
        const float * d_go, const int64_t dne[4], const int64_t a_ne[4], const int64_t b_ne[4],
        int dim, float * d_ga, float * d_gb);
bool amp_polish_gpu_pad_bwd(
        const float * d_go, const int64_t dne[4], const int64_t sne[4], const int64_t lp[4], float * d_gx);
bool amp_polish_gpu_view_scatter_acc(
        const float * d_go, const int64_t ne[4], const size_t nb[4],
        size_t view_offs_bytes, size_t elem_size, float * d_base_g, int64_t bnel);
bool amp_polish_gpu_cpy_gather_strided(
        float * d_base_g, int64_t bnel, const int64_t ne[4], const size_t nb[4],
        size_t view_offs_bytes, size_t elem_size, float * d_dst_g, bool zero_src);
bool amp_polish_gpu_get_rows_bwd(
        const float * d_go, const int32_t * h_ids, int64_t n_ids,
        int64_t nc, int64_t ne01, int64_t ne02, int64_t ne10, int64_t ne11, int64_t ne12,
        float * d_g0);
bool amp_polish_gpu_add_id_bwd(
        const float * d_go, const int32_t * h_ids, int64_t n_ids,
        int64_t ne0, int64_t ne1, int64_t ne2, int64_t ne3,
        int64_t ne11, int64_t n20, int64_t n21,
        float * d_g1);
bool amp_polish_gpu_flash_attn_bwd(
        const float * d_Q, const float * d_K, const float * d_V,
        const float * h_mask_opt, int64_t mask_elems,
        const float * d_go,
        int64_t T, int64_t kv_len, int64_t n_h, int64_t n_h_kv,
        int64_t d, int64_t dv, float scale, int64_t pos_off,
        float * d_gq, float * d_gk_zeroed, float * d_gv_zeroed,
        float softcap, float max_bias);
// Returns true if ggml_type_id is natively supported by amp_polish_gpu_direct_mul_mat{,_id}_bwd.
bool amp_polish_gpu_direct_mm_supported(int ggml_type_id);
// Zero-copy matmul backward: d_gin [T, K] = d_go [T, M] @ W [M, K] (W may be device OR host ptr).
bool amp_polish_gpu_direct_mul_mat_bwd(
        int ggml_type_id, const void * w_ptr, bool w_on_dev,
        const float * d_go, int64_t T, int64_t M, int64_t K,
        float * d_gin);
// Zero-copy MoE matmul backward: gathers d_go -> expert buckets, runs dequant+cuBLAS per active expert,
// scatters-adds into zeroed d_gx [x_ne1 * T * K].
bool amp_polish_gpu_direct_mul_mat_id_bwd(
        int ggml_type_id, const void * w_ptr, bool w_on_dev,
        int64_t M, int64_t K, int64_t E, size_t expert_byte_stride,
        const int32_t * active_exps, const int64_t * exp_offsets, int64_t n_active,
        const int64_t * slot_t, const int64_t * slot_rk, int64_t total_ns,
        int64_t top_k, int64_t x_ne1,
        const float * d_go, float * d_gx_zeroed);
// Pure GPU gather/scatter helpers for MoE fallback (e.g. AITVL/slab16 handled by amp_yaqa_cuda_direct_mul_mat_id_bwd).
bool amp_polish_gpu_moe_gather(
        const float * d_go, const int64_t * slot_t, const int64_t * slot_rk,
        int64_t total_ns, int64_t top_k, int64_t M, float * d_g_ex_all);
bool amp_polish_gpu_moe_scatter_add(
        const float * d_gin_ex_all, const int64_t * slot_t, const int64_t * slot_rk,
        int64_t total_ns, int64_t x_ne1, int64_t K, float * d_gx_zeroed);
#else
inline bool amp_polish_cuda_elem_enabled() { return false; }
inline bool amp_polish_gpu_tape_enabled() { return false; }
inline bool amp_polish_gpu_sync_timers_enabled() { return false; }
inline void * amp_polish_gpu_stream_ptr() { return nullptr; }
inline void * amp_polish_gpu_cublas_ptr() { return nullptr; }
inline bool amp_polish_cuda_pinned_d2h(const void *, void *, size_t) { return false; }
inline bool amp_polish_cuda_sqr_bwd(const float *, const float *, int64_t, float *) { return false; }
inline bool amp_polish_cuda_relu2_bwd(const float *, const float *, int64_t, float *) { return false; }
inline bool amp_polish_cuda_add_scale_acc(float *, const float *, float, int64_t) { return false; }
inline bool amp_polish_cuda_unary_bwd(int, const float *, const float *, int64_t, float *) { return false; }
inline bool amp_polish_cuda_glu_bwd(int, const float *, const float *, const float *, int64_t, float, float, float *, float *) { return false; }
inline bool amp_polish_cuda_self_test(double * max_err_out) { if (max_err_out) *max_err_out = 0.0; return true; }
inline bool amp_polish_gpu_tape_self_test(double * max_err_out) { if (max_err_out) *max_err_out = 0.0; return true; }
inline void amp_polish_cuda_release_scratch() {}
inline AmpGpuActSlabPool * amp_gpu_act_pool_create(size_t = 0) { return nullptr; }
inline void amp_gpu_act_pool_destroy(AmpGpuActSlabPool *) {}
inline void amp_gpu_act_pool_reset(AmpGpuActSlabPool *) {}
inline void amp_gpu_act_pool_set_budget(AmpGpuActSlabPool *, size_t) {}
inline float * amp_gpu_act_pool_alloc(AmpGpuActSlabPool *, size_t) { return nullptr; }
inline void * amp_gpu_act_pool_alloc_bytes(AmpGpuActSlabPool *, size_t) { return nullptr; }
inline size_t amp_gpu_act_pool_allocated_bytes(const AmpGpuActSlabPool *) { return 0; }
inline size_t amp_gpu_act_pool_used_bytes(const AmpGpuActSlabPool *) { return 0; }
inline AmpPinnedSpillPool * amp_pinned_spill_create(size_t = 0) { return nullptr; }
inline void amp_pinned_spill_destroy(AmpPinnedSpillPool *) {}
inline void amp_pinned_spill_reset(AmpPinnedSpillPool *) {}
inline void * amp_pinned_spill_alloc(AmpPinnedSpillPool *, size_t) { return nullptr; }
inline size_t amp_pinned_spill_allocated_bytes(const AmpPinnedSpillPool *) { return 0; }
inline size_t amp_pinned_spill_used_bytes(const AmpPinnedSpillPool *) { return 0; }
inline AmpGpuGradPool * amp_gpu_grad_pool_create(size_t = 0) { return nullptr; }
inline void amp_gpu_grad_pool_destroy(AmpGpuGradPool *) {}
inline void amp_gpu_grad_pool_set_budget(AmpGpuGradPool *, size_t) {}
inline float * amp_gpu_grad_pool_acquire(AmpGpuGradPool *, size_t) { return nullptr; }
inline float * amp_gpu_grad_pool_acquire_zeroed(AmpGpuGradPool *, size_t) { return nullptr; }
inline void amp_gpu_grad_pool_release(AmpGpuGradPool *, float *, size_t) {}
inline void * amp_gpu_grad_pool_acquire_bytes(AmpGpuGradPool *, size_t) { return nullptr; }
inline void amp_gpu_grad_pool_release_bytes(AmpGpuGradPool *, void *, size_t) {}
inline void amp_gpu_grad_pool_clear(AmpGpuGradPool *) {}
inline size_t amp_gpu_grad_pool_retained_bytes(const AmpGpuGradPool *) { return 0; }
inline bool amp_polish_gpu_capture_to_f32(const void *, int, int64_t, float *) { return false; }
inline bool amp_polish_gpu_capture_native(const void *, int, int64_t, void *, size_t * = nullptr) { return false; }
inline bool amp_polish_gpu_spill_d2h_native(const void *, int, int64_t, void *, size_t * = nullptr) { return false; }
inline bool amp_polish_gpu_widen_to_f32_async(const void *, int, int64_t, float *) { return false; }
inline bool amp_polish_gpu_upload_native_to_f32(const void *, int, int64_t, float *, void * = nullptr) { return false; }
inline bool amp_polish_gpu_copy_d2d(const float *, float *, int64_t) { return false; }
inline bool amp_polish_gpu_copy_d2d_bytes(const void *, void *, size_t) { return false; }
inline bool amp_polish_gpu_copy_d2h(const float *, float *, int64_t) { return false; }
inline bool amp_polish_gpu_copy_d2h_bytes(const void *, void *, size_t) { return false; }
inline bool amp_polish_gpu_copy_h2d(const float *, float *, int64_t) { return false; }
inline bool amp_polish_gpu_copy_h2d_bytes(const void *, void *, size_t) { return false; }
inline bool amp_polish_gpu_zero(float *, int64_t) { return false; }
inline bool amp_polish_gpu_zero_bytes(void *, size_t) { return false; }
inline bool amp_polish_gpu_sync() { return false; }
inline bool amp_polish_gpu_scale_copy(float *, const float *, float, int64_t) { return false; }
inline bool amp_polish_gpu_add_scale_acc(float *, const float *, float, int64_t) { return false; }
inline bool amp_polish_gpu_add_broadcast_acc(float *, const int64_t[4], const float *, const int64_t[4], float, bool) { return false; }
inline bool amp_polish_gpu_mul_1d_bwd(const float *, const float *, const float *, int64_t, int64_t, float *, float *) { return false; }
inline bool amp_polish_gpu_norm_rows_accum(const float *, const float *, int64_t, int64_t, int64_t, double, float *, AmpGpuNormRowStats *) { return false; }
inline bool amp_polish_gpu_mul_eq_bwd(const float *, const float *, const float *, int64_t, float *, float *) { return false; }
inline bool amp_polish_gpu_rms_norm_bwd(const float *, const float *, int64_t, int64_t, float, float *) { return false; }
inline bool amp_polish_gpu_norm_bwd(const float *, const float *, int64_t, int64_t, float, float *) { return false; }
inline bool amp_polish_gpu_unary_bwd(int, const float *, const float *, int64_t, float *) { return false; }
inline bool amp_polish_gpu_clamp_bwd(const float *, const float *, int64_t, float, float, float *) { return false; }
inline bool amp_polish_gpu_sqr_bwd(const float *, const float *, int64_t, float *) { return false; }
inline bool amp_polish_gpu_relu2_bwd(const float *, const float *, int64_t, float *) { return false; }
inline bool amp_polish_gpu_sqrt_bwd(const float *, const float *, int64_t, float *) { return false; }
inline bool amp_polish_gpu_sum_mean_rows_bwd(const float *, int64_t, int64_t, float, float *) { return false; }
inline bool amp_polish_gpu_glu_bwd(int, const float *, const float *, const float *, int64_t, float, float, float *, float *) { return false; }
inline bool amp_polish_gpu_glu_packed_bwd(int, bool, const float *, const float *, int64_t, int64_t, float, float, float *) { return false; }
inline bool amp_polish_gpu_softmax_bwd(const float *, const float *, int64_t, int64_t, float, float *) { return false; }
inline bool amp_polish_gpu_l2_norm_bwd(const float *, const float *, int64_t, int64_t, float, float *) { return false; }
inline bool amp_polish_gpu_rope_bwd(const float *, const int32_t *, int64_t, const float *, int64_t, int64_t, int64_t, int64_t, int64_t, int, int, int, int, float, float, float, float, float, float, int, int, int, int, float *) { return false; }
inline bool amp_polish_gpu_permute_bwd(const float *, const int64_t[4], const int64_t[4], int, int, int, int, float *) { return false; }
inline bool amp_polish_gpu_transpose_bwd(const float *, const int64_t[4], const int64_t[4], float *) { return false; }
inline bool amp_polish_gpu_concat_bwd(const float *, const int64_t[4], const int64_t[4], const int64_t[4], int, float *, float *) { return false; }
inline bool amp_polish_gpu_pad_bwd(const float *, const int64_t[4], const int64_t[4], const int64_t[4], float *) { return false; }
inline bool amp_polish_gpu_view_scatter_acc(const float *, const int64_t[4], const size_t[4], size_t, size_t, float *, int64_t) { return false; }
inline bool amp_polish_gpu_cpy_gather_strided(float *, int64_t, const int64_t[4], const size_t[4], size_t, size_t, float *, bool) { return false; }
inline bool amp_polish_gpu_get_rows_bwd(const float *, const int32_t *, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, float *) { return false; }
inline bool amp_polish_gpu_add_id_bwd(const float *, const int32_t *, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, float *) { return false; }
inline bool amp_polish_gpu_flash_attn_bwd(const float *, const float *, const float *, const float *, int64_t, const float *, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, float, int64_t, float *, float *, float *, float, float) { return false; }
inline bool amp_polish_gpu_direct_mm_supported(int) { return false; }
inline bool amp_polish_gpu_direct_mul_mat_bwd(int, const void *, bool, const float *, int64_t, int64_t, int64_t, float *) { return false; }
inline bool amp_polish_gpu_direct_mul_mat_id_bwd(int, const void *, bool, int64_t, int64_t, int64_t, size_t, const int32_t *, const int64_t *, int64_t, const int64_t *, const int64_t *, int64_t, int64_t, int64_t, const float *, float *) { return false; }
inline bool amp_polish_gpu_moe_gather(const float *, const int64_t *, const int64_t *, int64_t, int64_t, int64_t, float *) { return false; }
inline bool amp_polish_gpu_moe_scatter_add(const float *, const int64_t *, const int64_t *, int64_t, int64_t, int64_t, float *) { return false; }
#endif

} // namespace amp
