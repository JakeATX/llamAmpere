// Standalone FP32 -> row-scaled FP16 activation prep for Ampere NVFP4 HMMA.16816.F16.F16.
//   - 1-pass register-buffered path for K <= 6144 (single global read of X, covers K=4096/5120/6144)
//   - 2-pass streaming path for K > 6144 (0 spills for arbitrary K)
//   - Target max |X_f16| = 32.0 -> guaranteed zero FP16 accumulator overflow inside K=64 HMMA
//     (64 * 22.5 * 32.0 = 46,080 < 65,504 even with per-row dynamic 2^S boost on max UE4M3/E2M1)
//   - Folds * 128.0f / 32.0f = * 4.0f directly into x_sc[row]

#include "nvfp4-x-f16.cuh"

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

#include <cuda_fp16.h>
#include <cmath>
#include <cstdint>

static __global__ void __launch_bounds__(256) k_nvfp4_x_to_f16_1pass(
        const float * __restrict__ x, uint16_t * __restrict__ x_f16, float * __restrict__ x_sc,
        const int K, const int n_rows) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int row = (int) blockIdx.x;
    if (row >= n_rows) {
        return;
    }
    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int n_f4 = K >> 2;

    const float4 * xr = (const float4 *) (x + (int64_t) row * K);
    uint2 * yr        = (uint2 *) (x_f16 + (int64_t) row * K);

    float4 v[6];
    float amax = 0.0f;
    bool  bad  = false;
    int   cnt  = 0;

#pragma unroll
    for (int r = 0; r < 6; ++r) {
        const int idx = tid + r * 256;
        if (idx < n_f4) {
            const float4 f = xr[idx];
            v[r] = f;
            cnt  = r + 1;
            const bool ok0 = isfinite(f.x);
            const bool ok1 = isfinite(f.y);
            const bool ok2 = isfinite(f.z);
            const bool ok3 = isfinite(f.w);
            bad |= !(ok0 && ok1 && ok2 && ok3);
            amax = fmaxf(amax, fmaxf(fmaxf(ok0 ? fabsf(f.x) : 0.0f, ok1 ? fabsf(f.y) : 0.0f),
                                     fmaxf(ok2 ? fabsf(f.z) : 0.0f, ok3 ? fabsf(f.w) : 0.0f)));
        }
    }

#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o, 32));
    }
    bad = __any_sync(0xffffffffu, bad);

    __shared__ float s_amax[8];
    __shared__ int   s_bad[8];
    if (lane == 0) {
        s_amax[warp] = amax;
        s_bad[warp]  = bad ? 1 : 0;
    }
    __syncthreads();

    if (warp == 0) {
        float wa = lane < 8 ? s_amax[lane] : 0.0f;
        int   wb = lane < 8 ? s_bad[lane]  : 0;
#pragma unroll
        for (int o = 4; o > 0; o >>= 1) {
            wa = fmaxf(wa, __shfl_xor_sync(0xffffffffu, wa, o, 32));
            wb |= __shfl_xor_sync(0xffffffffu, wb, o, 32);
        }
        if (lane == 0) {
            s_amax[0] = wa;
            s_bad[0]  = wb;
        }
    }
    __syncthreads();

    const float row_amax = s_amax[0];
    const bool  row_bad  = s_bad[0] != 0;
    const bool  ok       = row_amax >= 1e-30f;
    const float inv      = ok ? (32.0f / row_amax) : 0.0f;

    if (tid == 0) {
        x_sc[row] = row_bad ? __int_as_float(0x7fc00000) : (ok ? (row_amax * 4.0f) : 0.0f);
    }

#pragma unroll
    for (int r = 0; r < 6; ++r) {
        if (r < cnt) {
            const float4 f = v[r];
            const __half2 h01 = __halves2half2(
                __float2half_rn(isfinite(f.x) ? f.x * inv : 0.0f),
                __float2half_rn(isfinite(f.y) ? f.y * inv : 0.0f));
            const __half2 h23 = __halves2half2(
                __float2half_rn(isfinite(f.z) ? f.z * inv : 0.0f),
                __float2half_rn(isfinite(f.w) ? f.w * inv : 0.0f));
            uint2 out;
            out.x = *reinterpret_cast<const uint32_t *>(&h01);
            out.y = *reinterpret_cast<const uint32_t *>(&h23);
            yr[tid + r * 256] = out;
        }
    }
#else
    (void) x; (void) x_f16; (void) x_sc; (void) K; (void) n_rows;
    NO_DEVICE_CODE;
#endif
}

static __global__ void __launch_bounds__(256) k_nvfp4_x_to_f16_2pass(
        const float * __restrict__ x, uint16_t * __restrict__ x_f16, float * __restrict__ x_sc,
        const int K, const int n_rows) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int row = (int) blockIdx.x;
    if (row >= n_rows) {
        return;
    }
    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int n_f4 = K >> 2;

    const float4 * xr = (const float4 *) (x + (int64_t) row * K);
    uint2 * yr        = (uint2 *) (x_f16 + (int64_t) row * K);

    float amax = 0.0f;
    bool  bad  = false;
    for (int idx = tid; idx < n_f4; idx += 256) {
        const float4 f = xr[idx];
        const bool ok0 = isfinite(f.x);
        const bool ok1 = isfinite(f.y);
        const bool ok2 = isfinite(f.z);
        const bool ok3 = isfinite(f.w);
        bad |= !(ok0 && ok1 && ok2 && ok3);
        amax = fmaxf(amax, fmaxf(fmaxf(ok0 ? fabsf(f.x) : 0.0f, ok1 ? fabsf(f.y) : 0.0f),
                                 fmaxf(ok2 ? fabsf(f.z) : 0.0f, ok3 ? fabsf(f.w) : 0.0f)));
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o, 32));
    }
    bad = __any_sync(0xffffffffu, bad);

    __shared__ float s_amax[8];
    __shared__ int   s_bad[8];
    if (lane == 0) {
        s_amax[warp] = amax;
        s_bad[warp]  = bad ? 1 : 0;
    }
    __syncthreads();
    if (warp == 0) {
        float wa = lane < 8 ? s_amax[lane] : 0.0f;
        int   wb = lane < 8 ? s_bad[lane]  : 0;
#pragma unroll
        for (int o = 4; o > 0; o >>= 1) {
            wa = fmaxf(wa, __shfl_xor_sync(0xffffffffu, wa, o, 32));
            wb |= __shfl_xor_sync(0xffffffffu, wb, o, 32);
        }
        if (lane == 0) {
            s_amax[0] = wa;
            s_bad[0]  = wb;
        }
    }
    __syncthreads();

    const float row_amax = s_amax[0];
    const bool  row_bad  = s_bad[0] != 0;
    const bool  ok       = row_amax >= 1e-30f;
    const float inv      = ok ? (32.0f / row_amax) : 0.0f;

    if (tid == 0) {
        x_sc[row] = row_bad ? __int_as_float(0x7fc00000) : (ok ? (row_amax * 4.0f) : 0.0f);
    }

    for (int idx = tid; idx < n_f4; idx += 256) {
        const float4 f = xr[idx];
        const __half2 h01 = __halves2half2(
            __float2half_rn(isfinite(f.x) ? f.x * inv : 0.0f),
            __float2half_rn(isfinite(f.y) ? f.y * inv : 0.0f));
        const __half2 h23 = __halves2half2(
            __float2half_rn(isfinite(f.z) ? f.z * inv : 0.0f),
            __float2half_rn(isfinite(f.w) ? f.w * inv : 0.0f));
        uint2 out;
        out.x = *reinterpret_cast<const uint32_t *>(&h01);
        out.y = *reinterpret_cast<const uint32_t *>(&h23);
        yr[idx] = out;
    }
#else
    (void) x; (void) x_f16; (void) x_sc; (void) K; (void) n_rows;
    NO_DEVICE_CODE;
#endif
}

void ggml_cuda_nvfp4_x_to_f16(
        const float * x, const int64_t n_rows, const int K,
        uint16_t * x_f16, float * x_sc, cudaStream_t stream) {
    for (int64_t r0 = 0; r0 < n_rows; r0 += 65535) {
        const int nr = (int) ((n_rows - r0) < 65535 ? (n_rows - r0) : 65535);
        if (K <= 6144) {
            k_nvfp4_x_to_f16_1pass<<<(unsigned) nr, 256, 0, stream>>>(
                x + r0 * K, x_f16 + r0 * K, x_sc + r0, K, nr);
        } else {
            k_nvfp4_x_to_f16_2pass<<<(unsigned) nr, 256, 0, stream>>>(
                x + r0 * K, x_f16 + r0 * K, x_sc + r0, K, nr);
        }
    }
}

#else

void ggml_cuda_nvfp4_x_to_f16(
        const float *, int64_t, int, uint16_t *, float *, cudaStream_t) {
    GGML_ABORT("ggml_cuda_nvfp4_x_to_f16 requires NVIDIA CUDA SM >= 8.0");
}

#endif
