#include "amp_tape_ops.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>

namespace amp_tape_ops {

namespace {

constexpr int kSsmThreads = 256;

// Exact backward for GGML_OP_SSM_CONV matching amp::amp_ssm_conv_bwd_cpu verbatim.
// Forward: y[(i3 * n_t + i2) * nr + i1] = sum_{j=0}^{nc-1} x[(i3 * nr + i1) * ncs + i2 + j] * c[i1 * nc + j]
// Backward (gather, zero atomics, zero SMEM):
//   gx[(i3 * nr + i1) * ncs + t] = sum_{j=j_lo}^{j_hi} go[(i3 * n_t + (t - j)) * nr + i1] * c[i1 * nc + j]
//   where j_lo = max(0, t - (n_t - 1)), j_hi = min(nc - 1, t).
//
// Grid: (ceil(nr / 256), 1, 1) — each thread owns channel i1 across all sequences i3 and timesteps t,
// so reads from g_out[... + i1] are fully coalesced across every warp and zero SMEM is required.
__global__ void ssm_conv_bwd_kernel(
        const float * __restrict__ g_out,
        const float * __restrict__ conv_kernel,
        int64_t nc,
        int64_t ncs,
        int64_t nr,
        int64_t n_t,
        int64_t n_s,
        float * __restrict__ g_src0_out) {
    const int64_t i1 = (int64_t) blockIdx.x * kSsmThreads + threadIdx.x;
    if (i1 >= nr) return;

    const float * c_row = conv_kernel + (size_t) i1 * (size_t) nc;
    const int64_t n_t_m1 = n_t - 1;
    const int64_t nc_m1  = nc - 1;

    for (int64_t i3 = 0; i3 < n_s; ++i3) {
        const float * go_s  = g_out      + (size_t) i3 * (size_t) n_t * (size_t) nr + (size_t) i1;
        float *       dst_r = g_src0_out + (size_t) (i3 * nr + i1) * (size_t) ncs;

        for (int64_t t = 0; t < ncs; ++t) {
            const int64_t j_lo = (t > n_t_m1) ? (t - n_t_m1) : 0;
            const int64_t j_hi = (t < nc_m1)  ? t            : nc_m1;

            float acc = 0.0f;
            for (int64_t j = j_lo; j <= j_hi; ++j) {
                const float go = go_s[(size_t) (t - j) * (size_t) nr];
                acc += go * c_row[j];
            }
            dst_r[t] = acc;
        }
    }
}

// Fast-path specialized for the common causal depthwise width nc == 4 using a 4-element register
// sliding window (zero SMEM, 1 global read of g_out per timestep instead of 4).
__global__ void ssm_conv_bwd_nc4_kernel(
        const float * __restrict__ g_out,
        const float * __restrict__ conv_kernel,
        int64_t ncs,
        int64_t nr,
        int64_t n_t,
        int64_t n_s,
        float * __restrict__ g_src0_out) {
    const int64_t i1 = (int64_t) blockIdx.x * kSsmThreads + threadIdx.x;
    if (i1 >= nr) return;

    const float * c_row = conv_kernel + (size_t) i1 * 4u;
    const float c0 = c_row[0];
    const float c1 = c_row[1];
    const float c2 = c_row[2];
    const float c3 = c_row[3];

    for (int64_t i3 = 0; i3 < n_s; ++i3) {
        const float * go_s  = g_out      + (size_t) i3 * (size_t) n_t * (size_t) nr + (size_t) i1;
        float *       dst_r = g_src0_out + (size_t) (i3 * nr + i1) * (size_t) ncs;

        // Register window holds g_out[t], g_out[t-1], g_out[t-2], g_out[t-3] (0 if out of [0, n_t)).
        float w0 = 0.0f, w1 = 0.0f, w2 = 0.0f, w3 = 0.0f;
        for (int64_t t = 0; t < ncs; ++t) {
            w3 = w2;
            w2 = w1;
            w1 = w0;
            w0 = (t < n_t) ? go_s[(size_t) t * (size_t) nr] : 0.0f;
            dst_r[t] = (w0 * c0 + w1 * c1) + (w2 * c2 + w3 * c3);
        }
    }
}

} // namespace

AmpTapeOpsStatus amp_ssm_conv_bwd_cuda(
        const float * g_out,
        const float * conv_kernel,
        int64_t nc, int64_t ncs, int64_t nr, int64_t n_t, int64_t n_s,
        float * g_src0_out,
        cudaStream_t stream) {
    if ((amp_tape_ops_gpu_mask() & AMP_TAPE_OPS_GPU_SSM_CONV) == 0u) {
        return AMP_TAPE_OPS_DISABLED;
    }
    if (!g_out || !conv_kernel || !g_src0_out) {
        return AMP_TAPE_OPS_UNSUPPORTED;
    }
    if (nc <= 0 || nr <= 0 || n_t <= 0 || n_s <= 0 || ncs != nc - 1 + n_t) {
        return AMP_TAPE_OPS_UNSUPPORTED;
    }

    const int64_t grid_x = (nr + kSsmThreads - 1) / kSsmThreads;
    if (grid_x <= 0 || grid_x > 2147483647LL) {
        return AMP_TAPE_OPS_UNSUPPORTED;
    }

    if (nc == 4) {
        ssm_conv_bwd_nc4_kernel<<<(unsigned int) grid_x, kSsmThreads, 0, stream>>>(
            g_out, conv_kernel, ncs, nr, n_t, n_s, g_src0_out);
    } else {
        ssm_conv_bwd_kernel<<<(unsigned int) grid_x, kSsmThreads, 0, stream>>>(
            g_out, conv_kernel, nc, ncs, nr, n_t, n_s, g_src0_out);
    }
    return (cudaGetLastError() == cudaSuccess) ? AMP_TAPE_OPS_OK : AMP_TAPE_OPS_CUDA_ERROR;
}

} // namespace amp_tape_ops
