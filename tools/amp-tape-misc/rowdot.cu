#include "amp_tape_misc.h"

#include <algorithm>
#include <cstdint>
#include <limits>

namespace amp {
namespace tape_misc {
namespace {

constexpr int kRowDotThreads = 256;
constexpr int64_t kMaxGridY  = 65535;

// Dense row-scale FP64 dot kernel:
// 256 threads per block, 1 row per thread, ascending t accumulation in FP64.
// No atomics, no shared memory. Writes M floats.
template <bool kAccumulate>
__global__ void __launch_bounds__(kRowDotThreads)
k_rowdot_dense_f32_fp64(
        const float * __restrict__ a,
        const float * __restrict__ b,
        int64_t T,
        int64_t M,
        float * __restrict__ out) {
    const int64_t r = static_cast<int64_t>(blockIdx.x) * kRowDotThreads + threadIdx.x;
    if (r >= M) {
        return;
    }
    double acc = 0.0;
    const float * pa = a + r;
    const float * pb = b + r;
    for (int64_t t = 0; t < T; ++t) {
        acc += static_cast<double>(*pa) * static_cast<double>(*pb);
        pa += M;
        pb += M;
    }
    if (kAccumulate) {
        out[r] = static_cast<float>(static_cast<double>(out[r]) + acc);
    } else {
        out[r] = static_cast<float>(acc);
    }
}

// MoE packed row-scale FP64 dot kernel:
// 256 threads per block, 1 (active_expert, row) per thread, ascending s in
// [exp_offsets[ai], exp_offsets[ai + 1]), FP64 accumulation, no atomics/SMEM.
template <bool kAccumulate>
__global__ void __launch_bounds__(kRowDotThreads)
k_rowdot_moe_packed_f32_fp64(
        const float * __restrict__ a,
        const float * __restrict__ b,
        const int32_t * __restrict__ exp_offsets,
        int64_t active_offset,
        int64_t n_active_chunk,
        int64_t total_ns,
        int64_t M,
        float * __restrict__ out) {
    const int64_t r = static_cast<int64_t>(blockIdx.x) * kRowDotThreads + threadIdx.x;
    const int64_t local_ai = static_cast<int64_t>(blockIdx.y);
    if (r >= M || local_ai >= n_active_chunk) {
        return;
    }
    const int64_t ai = active_offset + local_ai;
    const int64_t s0 = static_cast<int64_t>(exp_offsets[ai]);
    const int64_t s1 = static_cast<int64_t>(exp_offsets[ai + 1]);
    double acc = 0.0;
    if (s0 >= 0 && s1 >= s0 && s1 <= total_ns) {
        const float * pa = a + s0 * M + r;
        const float * pb = b + s0 * M + r;
        for (int64_t s = s0; s < s1; ++s) {
            acc += static_cast<double>(*pa) * static_cast<double>(*pb);
            pa += M;
            pb += M;
        }
    }
    const int64_t oidx = ai * M + r;
    if (kAccumulate) {
        out[oidx] = static_cast<float>(static_cast<double>(out[oidx]) + acc);
    } else {
        out[oidx] = static_cast<float>(acc);
    }
}

// MoE indirect row-scale FP64 dot kernel:
// Reads directly from [src_rows, M] using slot_flat[s] without copying/bouncing
// [T, top_k, M]. Ascending s preserves ascending (t, rk) order from counting sort.
// 256 threads per block, 1 (active_expert, row) per thread, no atomics/SMEM.
template <bool kAccumulate>
__global__ void __launch_bounds__(kRowDotThreads)
k_rowdot_moe_indirect_f32_fp64(
        const float * __restrict__ a,
        const float * __restrict__ b,
        const int32_t * __restrict__ exp_offsets,
        const int32_t * __restrict__ slot_flat,
        int64_t active_offset,
        int64_t n_active_chunk,
        int64_t total_ns,
        int64_t src_rows,
        int64_t M,
        float * __restrict__ out) {
    const int64_t r = static_cast<int64_t>(blockIdx.x) * kRowDotThreads + threadIdx.x;
    const int64_t local_ai = static_cast<int64_t>(blockIdx.y);
    if (r >= M || local_ai >= n_active_chunk) {
        return;
    }
    const int64_t ai = active_offset + local_ai;
    const int64_t s0 = static_cast<int64_t>(exp_offsets[ai]);
    const int64_t s1 = static_cast<int64_t>(exp_offsets[ai + 1]);
    double acc = 0.0;
    if (s0 >= 0 && s1 >= s0 && s1 <= total_ns) {
        for (int64_t s = s0; s < s1; ++s) {
            const int64_t slot = static_cast<int64_t>(slot_flat[s]);
            if (slot >= 0 && slot < src_rows) {
                const int64_t off = slot * M + r;
                acc += static_cast<double>(a[off]) * static_cast<double>(b[off]);
            }
        }
    }
    const int64_t oidx = ai * M + r;
    if (kAccumulate) {
        out[oidx] = static_cast<float>(static_cast<double>(out[oidx]) + acc);
    } else {
        out[oidx] = static_cast<float>(acc);
    }
}

inline bool check_mul_overflow_i64(int64_t a, int64_t b) {
    if (a <= 0 || b <= 0) {
        return false;
    }
    return a > (std::numeric_limits<int64_t>::max() / b);
}

inline bool ranges_overlap(const void * p0, size_t bytes0, const void * p1, size_t bytes1) {
    if (!p0 || !p1 || bytes0 == 0 || bytes1 == 0) {
        return false;
    }
    const uintptr_t a0 = reinterpret_cast<uintptr_t>(p0);
    const uintptr_t b0 = reinterpret_cast<uintptr_t>(p1);
    const uintptr_t a1 = a0 + bytes0;
    const uintptr_t b1 = b0 + bytes1;
    if (a1 < a0 || b1 < b0) {
        return true;
    }
    return a0 < b1 && b0 < a1;
}

inline bool check_grid_x_ok(int64_t M, unsigned int & grid_x) {
    const int64_t gx = (M + kRowDotThreads - 1) / kRowDotThreads;
    if (gx <= 0 || gx > std::numeric_limits<int32_t>::max()) {
        return false;
    }
    grid_x = static_cast<unsigned int>(gx);
    return true;
}

} // namespace

LaunchStatus rowdot_dense_f32_fp64(
        const float * d_a,
        const float * d_b,
        int64_t T,
        int64_t M,
        float * d_out,
        bool accumulate,
        cudaStream_t stream) {
    if (cudaGetLastError() != cudaSuccess) {
        return LaunchStatus::NOT_STARTED;
    }
    if (!d_a || !d_b || !d_out || T < 0 || M <= 0) {
        return LaunchStatus::NOT_STARTED;
    }
    if (T > 0 && check_mul_overflow_i64(T, M)) {
        return LaunchStatus::NOT_STARTED;
    }
    const size_t in_bytes  = static_cast<size_t>(T * M) * sizeof(float);
    const size_t out_bytes = static_cast<size_t>(M) * sizeof(float);
    if (ranges_overlap(d_out, out_bytes, d_a, in_bytes) ||
        ranges_overlap(d_out, out_bytes, d_b, in_bytes)) {
        return LaunchStatus::NOT_STARTED;
    }
    unsigned int grid_x = 0;
    if (!check_grid_x_ok(M, grid_x)) {
        return LaunchStatus::NOT_STARTED;
    }
    if (accumulate) {
        k_rowdot_dense_f32_fp64<true><<<grid_x, kRowDotThreads, 0, stream>>>(d_a, d_b, T, M, d_out);
    } else {
        k_rowdot_dense_f32_fp64<false><<<grid_x, kRowDotThreads, 0, stream>>>(d_a, d_b, T, M, d_out);
    }
    return cudaGetLastError() == cudaSuccess ? LaunchStatus::OK : LaunchStatus::NOT_STARTED;
}

LaunchStatus rowdot_moe_packed_f32_fp64(
        const float * d_a,
        const float * d_b,
        const int32_t * d_exp_offsets,
        int64_t n_active,
        int64_t total_ns,
        int64_t M,
        float * d_out,
        bool accumulate,
        cudaStream_t stream) {
    if (cudaGetLastError() != cudaSuccess) {
        return LaunchStatus::NOT_STARTED;
    }
    if (n_active == 0) {
        return (M >= 0 && total_ns >= 0) ? LaunchStatus::OK : LaunchStatus::NOT_STARTED;
    }
    if (!d_a || !d_b || !d_exp_offsets || !d_out || n_active < 0 || total_ns < 0 || M <= 0) {
        return LaunchStatus::NOT_STARTED;
    }
    if ((total_ns > 0 && check_mul_overflow_i64(total_ns, M)) || check_mul_overflow_i64(n_active, M)) {
        return LaunchStatus::NOT_STARTED;
    }
    const size_t in_bytes  = static_cast<size_t>(total_ns * M) * sizeof(float);
    const size_t out_bytes = static_cast<size_t>(n_active * M) * sizeof(float);
    const size_t off_bytes = static_cast<size_t>(n_active + 1) * sizeof(int32_t);
    if (ranges_overlap(d_out, out_bytes, d_a, in_bytes) ||
        ranges_overlap(d_out, out_bytes, d_b, in_bytes) ||
        ranges_overlap(d_out, out_bytes, d_exp_offsets, off_bytes)) {
        return LaunchStatus::NOT_STARTED;
    }
    unsigned int grid_x = 0;
    if (!check_grid_x_ok(M, grid_x)) {
        return LaunchStatus::NOT_STARTED;
    }
    bool launched_any = false;
    for (int64_t off = 0; off < n_active; off += kMaxGridY) {
        const int64_t chunk = std::min<int64_t>(kMaxGridY, n_active - off);
        const dim3 grid(grid_x, static_cast<unsigned int>(chunk), 1u);
        if (accumulate) {
            k_rowdot_moe_packed_f32_fp64<true><<<grid, kRowDotThreads, 0, stream>>>(
                d_a, d_b, d_exp_offsets, off, chunk, total_ns, M, d_out);
        } else {
            k_rowdot_moe_packed_f32_fp64<false><<<grid, kRowDotThreads, 0, stream>>>(
                d_a, d_b, d_exp_offsets, off, chunk, total_ns, M, d_out);
        }
        if (cudaGetLastError() != cudaSuccess) {
            return launched_any ? LaunchStatus::FAILED_AFTER_WRITE : LaunchStatus::NOT_STARTED;
        }
        launched_any = true;
    }
    return LaunchStatus::OK;
}

LaunchStatus rowdot_moe_indirect_f32_fp64(
        const float * d_a,
        const float * d_b,
        const int32_t * d_exp_offsets,
        const int32_t * d_slot_flat,
        int64_t n_active,
        int64_t total_ns,
        int64_t src_rows,
        int64_t M,
        float * d_out,
        bool accumulate,
        cudaStream_t stream) {
    if (cudaGetLastError() != cudaSuccess) {
        return LaunchStatus::NOT_STARTED;
    }
    if (n_active == 0) {
        return (M >= 0 && total_ns >= 0 && src_rows >= 0) ? LaunchStatus::OK : LaunchStatus::NOT_STARTED;
    }
    if (!d_a || !d_b || !d_exp_offsets || !d_slot_flat || !d_out ||
        n_active < 0 || total_ns < 0 || src_rows < 0 || M <= 0) {
        return LaunchStatus::NOT_STARTED;
    }
    if ((src_rows > 0 && check_mul_overflow_i64(src_rows, M)) || check_mul_overflow_i64(n_active, M)) {
        return LaunchStatus::NOT_STARTED;
    }
    const size_t in_bytes   = static_cast<size_t>(src_rows * M) * sizeof(float);
    const size_t out_bytes  = static_cast<size_t>(n_active * M) * sizeof(float);
    const size_t off_bytes  = static_cast<size_t>(n_active + 1) * sizeof(int32_t);
    const size_t slot_bytes = static_cast<size_t>(total_ns) * sizeof(int32_t);
    if (ranges_overlap(d_out, out_bytes, d_a, in_bytes) ||
        ranges_overlap(d_out, out_bytes, d_b, in_bytes) ||
        ranges_overlap(d_out, out_bytes, d_exp_offsets, off_bytes) ||
        ranges_overlap(d_out, out_bytes, d_slot_flat, slot_bytes)) {
        return LaunchStatus::NOT_STARTED;
    }
    unsigned int grid_x = 0;
    if (!check_grid_x_ok(M, grid_x)) {
        return LaunchStatus::NOT_STARTED;
    }
    bool launched_any = false;
    for (int64_t off = 0; off < n_active; off += kMaxGridY) {
        const int64_t chunk = std::min<int64_t>(kMaxGridY, n_active - off);
        const dim3 grid(grid_x, static_cast<unsigned int>(chunk), 1u);
        if (accumulate) {
            k_rowdot_moe_indirect_f32_fp64<true><<<grid, kRowDotThreads, 0, stream>>>(
                d_a, d_b, d_exp_offsets, d_slot_flat, off, chunk, total_ns, src_rows, M, d_out);
        } else {
            k_rowdot_moe_indirect_f32_fp64<false><<<grid, kRowDotThreads, 0, stream>>>(
                d_a, d_b, d_exp_offsets, d_slot_flat, off, chunk, total_ns, src_rows, M, d_out);
        }
        if (cudaGetLastError() != cudaSuccess) {
            return launched_any ? LaunchStatus::FAILED_AFTER_WRITE : LaunchStatus::NOT_STARTED;
        }
        launched_any = true;
    }
    return LaunchStatus::OK;
}

} // namespace tape_misc
} // namespace amp
