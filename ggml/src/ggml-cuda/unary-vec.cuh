#pragma once

// [UNARY-VEC] 16-byte vector variants of the contiguous unary kernels (flattened element count, any contiguous shape) and of the
// gated (GLU) kernels (whole rows) of unary.cu
// (GGML_CUDA_UNARY_VEC=1, default off). The scalar kernels move one element per thread and the gated one runs a 64-bit
// division and modulo per element to find its row; here a thread owns V = 16 / sizeof(T) consecutive elements of one row,
// the row is the grid's y coordinate, and loads and stores are single 16-byte accesses. Each element still goes through the
// same op() and the same conversions, so the result is bit-identical to the scalar kernels. Shapes that do not fit
// (row length or strides not a multiple of V, a pointer off 16 bytes, more than 65535 rows, k not a whole number of rows,
// vector counts beyond INT_MAX) keep the scalar path.
// Header only: the kernels are instantiated in unary.cu, whose op functions are file-local.

#include "common.cuh"
#include "convert.cuh"
#include "unary.cuh"

#include <atomic>
#include <climits>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <type_traits>

static bool ggml_cuda_unary_vec_on() {
    static const bool on = [] {
        const char * e = getenv("GGML_CUDA_UNARY_VEC");
        return e != nullptr && *e && atoi(e) != 0;
    }();
    return on;
}

// launches, for test-backend-ops' required-kernel checks (fusion_count names "unary_vec" / "unary_gated_vec")
inline std::atomic<int64_t> g_unary_vec_count{0};
inline std::atomic<int64_t> g_unary_gated_vec_count{0};

static void unary_vec_log(const int64_t k, const int64_t n) { // n: values a row of the gated kernel, else 0. Not in the templates: one line for all of them
    static std::atomic<int> logged[2] = {{-1}, {-1}};
    if (ggml_log_once(logged[n > 0])) {
        GGML_LOG_WARN("[UNARY_VEC] %sunary kernel with 16-byte vectors (first: %lld values); GGML_CUDA_UNARY_VEC=0 turns it off\n", n > 0 ? "gated " : "", (long long) k);
    }
}

template <typename T> struct unary_vec_n {
    static_assert(sizeof(T) <= 16 && 16 % sizeof(T) == 0 && std::is_trivially_copyable<T>::value, "16-byte vectors of T");
    static constexpr int V = 16 / sizeof(T);
};

static bool unary_vec_aligned(const void * p) {
    return (reinterpret_cast<uintptr_t>(p) & 15) == 0;
}

// k_vec = number of 16-byte vectors; x and dst 16-byte aligned, contiguous
template <float (*op)(float), typename T>
static __global__ void unary_op_kernel_vec(const T * x, T * dst, const int k_vec) {
    constexpr int V = unary_vec_n<T>::V;
    ggml_cuda_pdl_lc();
    const int i = blockDim.x*blockIdx.x + threadIdx.x;

    if (i >= k_vec) {
        return;
    }

    ggml_cuda_pdl_sync();
    const uint4 raw = reinterpret_cast<const uint4 *>(x)[i];
    T e[V];
    memcpy(e, &raw, sizeof(raw));
#pragma unroll
    for (int j = 0; j < V; ++j) {
        e[j] = ggml_cuda_cast<T>(op(ggml_cuda_cast<float>(e[j])));
    }
    uint4 out;
    memcpy(&out, e, sizeof(out));
    reinterpret_cast<uint4 *>(dst)[i] = out;
}

// row = blockIdx.y; n = row length (dst row stride), o0 / o1 = row strides of x / g in elements, all multiples of V
template <float (*op)(float), typename T>
static __global__ void unary_gated_op_kernel_vec(const T * x, const T * g, T * dst, const int n_vec, const int64_t n, const int64_t o0, const int64_t o1) {
    constexpr int V = unary_vec_n<T>::V;
    ggml_cuda_pdl_lc();
    const int c = blockDim.x*blockIdx.x + threadIdx.x;

    if (c >= n_vec) {
        return;
    }

    const int64_t row = blockIdx.y;
    ggml_cuda_pdl_sync();
    const uint4 rx = *reinterpret_cast<const uint4 *>(x + row*o0 + int64_t(c)*V);
    const uint4 rg = *reinterpret_cast<const uint4 *>(g + row*o1 + int64_t(c)*V);
    T ex[V], eg[V];
    memcpy(ex, &rx, sizeof(rx));
    memcpy(eg, &rg, sizeof(rg));
#pragma unroll
    for (int j = 0; j < V; ++j) {
        ex[j] = ggml_cuda_cast<T>(op(ggml_cuda_cast<float>(ex[j])) * ggml_cuda_cast<float>(eg[j]));
    }
    uint4 out;
    memcpy(&out, ex, sizeof(out));
    *reinterpret_cast<uint4 *>(dst + row*n + int64_t(c)*V) = out;
}

// [UNARY-VEC] true when the contiguous unary of k elements can run on the vector kernel
template <typename T>
static bool unary_vec_fits(const T * x, const T * dst, const int64_t k) {
    constexpr int V = unary_vec_n<T>::V;
    return ggml_cuda_unary_vec_on() && k > 0 && k % V == 0 && k / V <= INT_MAX && unary_vec_aligned(x) && unary_vec_aligned(dst);
}

template <float (*op)(float), typename T>
static void unary_cuda_vec(const T * x, T * dst, const int64_t k, cudaStream_t stream) {
    constexpr int V = unary_vec_n<T>::V;
    const int k_vec      = (int) (k / V);
    const unsigned num_blocks = ((unsigned) k_vec + (CUDA_NEG_BLOCK_SIZE - 1)) / CUDA_NEG_BLOCK_SIZE;
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params((dim3)num_blocks, CUDA_NEG_BLOCK_SIZE, 0, stream);
    ggml_cuda_kernel_launch(unary_op_kernel_vec<op, T>, launch_params, x, dst, k_vec);
    ++g_unary_vec_count;
    unary_vec_log(k, 0);
}

template <typename T>
static bool unary_gated_vec_fits(const T * x, const T * g, const T * dst, const int64_t k, const int64_t n, const int64_t o0, const int64_t o1) {
    constexpr int V = unary_vec_n<T>::V;
    return ggml_cuda_unary_vec_on() && n > 0 && k > 0 && k % n == 0 && n % V == 0 && o0 % V == 0 && o1 % V == 0 && n / V <= INT_MAX &&
           k / n <= 65535 && unary_vec_aligned(x) && unary_vec_aligned(g) && unary_vec_aligned(dst);
}

template <float (*op)(float), typename T>
static void unary_gated_cuda_vec(const T * x, const T * g, T * dst, const int64_t k, const int64_t n, const int64_t o0, const int64_t o1, cudaStream_t stream) {
    constexpr int V = unary_vec_n<T>::V;
    const int n_vec = (int) (n / V);
    const dim3 grid(((unsigned) n_vec + (CUDA_GLU_BLOCK_SIZE - 1)) / CUDA_GLU_BLOCK_SIZE, (unsigned) (k / n), 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid, CUDA_GLU_BLOCK_SIZE, 0, stream);
    ggml_cuda_kernel_launch(unary_gated_op_kernel_vec<op, T>, launch_params, x, g, dst, n_vec, n, o0, o1);
    ++g_unary_gated_vec_count;
    unary_vec_log(k, n);
}
