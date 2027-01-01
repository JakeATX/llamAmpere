// Standalone CUDA verification for v0.9.7 quick-wins bundle:
//   1. Graph-capture-safe lazy GPU symbol upload helper (cuda-capture-safe-symbol.cuh)
//      - Non-capturing upload + kernel readback
//      - First-time lazy upload INSIDE cudaStreamCaptureModeGlobal + graph replay + mode restore
//      - First-time lazy upload INSIDE cudaStreamCaptureModeThreadLocal + graph replay + mode restore
//      - Zero-count no-op check
//   2. Small-amax FP16 isq overflow clamp verification on real CUDA FP16 hardware
//      - Reproduces NaN/Inf failure of unclamped (126.5f / amax) when amax < 0.00193
//      - Proves clamped (fminf(126.5f / amax, 65504.0f), sq = 1.0f / isq) stays finite & accurate
//        across amax in {0.0, 1e-5, 1e-4, 5e-4, 1e-3, 1.9e-3, 1.94e-3, 1e-2, 0.25, 4.0}
//   3. Quick micro-check comparing shipped nvfp4_lut_i8_regs vs PRMT+vsub4 sign-magnitude unpack
//      - Exhaustive bit-identity check across all 65,536 byte-pair inputs (including -0 = 0x8)
//      - Real RTX 3090 throughput benchmark on M=4096,K=4096 and M=12288,K=4096

#include "cuda-capture-safe-symbol.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CHECK_CUDA(expr) do { \
    cudaError_t _e = (expr); \
    if (_e != cudaSuccess) { \
        std::fprintf(stderr, "[CUDA FAIL] %s:%d: %s -> %s (%d)\n", \
                     __FILE__, __LINE__, #expr, cudaGetErrorString(_e), (int) _e); \
        std::exit(1); \
    } \
} while (0)

#define CHECK(cond, msg) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, (msg)); \
        std::exit(1); \
    } \
} while (0)

// ---------------------------------------------------------------------------
// Test 1: Graph-capture-safe lazy GPU symbol upload
// ---------------------------------------------------------------------------
static __device__ __align__(16) uint32_t d_test_lut_normal[256];
static __device__ __align__(16) uint32_t d_test_lut_global[256];
static __device__ __align__(16) uint32_t d_test_lut_tlocal[256];

static __global__ void k_read_lut_normal(uint32_t * out) {
    const int i = threadIdx.x;
    if (i < 256) {
        out[i] = d_test_lut_normal[i];
    }
}

static __global__ void k_read_lut_global(uint32_t * out) {
    const int i = threadIdx.x;
    if (i < 256) {
        out[i] = d_test_lut_global[i];
    }
}

static __global__ void k_read_lut_tlocal(uint32_t * out) {
    const int i = threadIdx.x;
    if (i < 256) {
        out[i] = d_test_lut_tlocal[i];
    }
}

static uint32_t make_outcold_lut_entry(int b) {
    static constexpr int8_t levels[4] = { -106, -32, 32, 106 };
    uint32_t packed = 0;
    for (int k = 0; k < 4; ++k) {
        const uint8_t u = (uint8_t) levels[(b >> (2 * k)) & 3];
        packed |= ((uint32_t) u) << (8 * k);
    }
    return packed;
}

static void verify_capture_safe_symbol_upload() {
    uint32_t h_lut[256];
    for (int i = 0; i < 256; ++i) {
        h_lut[i] = make_outcold_lut_entry(i);
    }

    uint32_t * d_out = nullptr;
    CHECK_CUDA(cudaMalloc(&d_out, 256 * sizeof(uint32_t)));
    uint32_t h_out[256] = {};

    // 1a. Zero-count no-op
    CHECK_CUDA(ggml_cuda_capture_safe_memcpy_to_symbol(d_test_lut_normal, nullptr, 0));

    // 1b. Non-capturing upload
    CHECK_CUDA(cudaMemset(d_out, 0, 256 * sizeof(uint32_t)));
    CHECK_CUDA(ggml_cuda_capture_safe_memcpy_to_symbol(d_test_lut_normal, h_lut, sizeof(h_lut)));
    k_read_lut_normal<<<1, 256>>>(d_out);
    CHECK_CUDA(cudaGetLastError());
    CHECK_CUDA(cudaMemcpy(h_out, d_out, sizeof(h_out), cudaMemcpyDeviceToHost));
    for (int i = 0; i < 256; ++i) {
        CHECK(h_out[i] == h_lut[i], "non-capturing symbol upload mismatch");
    }

    // 1c & 1d. First-time lazy upload INSIDE active CUDA graph capture (Global & ThreadLocal)
    cudaStream_t cap_stream = nullptr;
    CHECK_CUDA(cudaStreamCreateWithFlags(&cap_stream, cudaStreamNonBlocking));

    for (int mode_idx = 0; mode_idx < 2; ++mode_idx) {
        const cudaStreamCaptureMode cap_mode =
            (mode_idx == 0) ? cudaStreamCaptureModeGlobal : cudaStreamCaptureModeThreadLocal;

        CHECK_CUDA(cudaMemset(d_out, 0, 256 * sizeof(uint32_t)));
        CHECK_CUDA(cudaStreamBeginCapture(cap_stream, cap_mode));

        // On mode_idx == 1, also set the calling thread's capture mode to ThreadLocal so we verify
        // both Global and ThreadLocal thread-capture-mode restoration explicitly.
        cudaStreamCaptureMode expected_thread_mode = cudaStreamCaptureModeGlobal;
        if (mode_idx == 1) {
            cudaStreamCaptureMode set_tl = cudaStreamCaptureModeThreadLocal;
            CHECK_CUDA(cudaThreadExchangeStreamCaptureMode(&set_tl));
            expected_thread_mode = cudaStreamCaptureModeThreadLocal;
        }

        if (mode_idx == 0) {
            CHECK_CUDA(ggml_cuda_capture_safe_memcpy_to_symbol(d_test_lut_global, h_lut, sizeof(h_lut)));
        } else {
            CHECK_CUDA(ggml_cuda_capture_safe_memcpy_to_symbol(d_test_lut_tlocal, h_lut, sizeof(h_lut)));
        }

        // Verify stream is STILL actively capturing cleanly and thread capture mode was restored!
        cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
        CHECK_CUDA(cudaStreamIsCapturing(cap_stream, &cap_status));
        CHECK(cap_status == cudaStreamCaptureStatusActive, "capture status not active after symbol upload");

        cudaStreamCaptureMode probe = expected_thread_mode;
        CHECK_CUDA(cudaThreadExchangeStreamCaptureMode(&probe));
        CHECK(probe == expected_thread_mode, "thread capture mode was not restored after symbol upload");
        if (mode_idx == 1) {
            cudaStreamCaptureMode restore_global = cudaStreamCaptureModeGlobal;
            CHECK_CUDA(cudaThreadExchangeStreamCaptureMode(&restore_global));
        }

        if (mode_idx == 0) {
            k_read_lut_global<<<1, 256, 0, cap_stream>>>(d_out);
        } else {
            k_read_lut_tlocal<<<1, 256, 0, cap_stream>>>(d_out);
        }
        CHECK_CUDA(cudaGetLastError());

        cudaGraph_t graph = nullptr;
        CHECK_CUDA(cudaStreamEndCapture(cap_stream, &graph));
        CHECK(graph != nullptr, "cudaStreamEndCapture returned null graph");

        // Verify the captured graph contains ONLY the 1 kernel node (no leaked memcpy node)
        size_t n_nodes = 0;
        CHECK_CUDA(cudaGraphGetNodes(graph, nullptr, &n_nodes));
        CHECK(n_nodes == 1, "expected exactly 1 kernel node in captured graph");

        cudaGraphExec_t exec = nullptr;
        CHECK_CUDA(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
        CHECK_CUDA(cudaGraphLaunch(exec, cap_stream));
        CHECK_CUDA(cudaStreamSynchronize(cap_stream));

        CHECK_CUDA(cudaMemcpy(h_out, d_out, sizeof(h_out), cudaMemcpyDeviceToHost));
        for (int i = 0; i < 256; ++i) {
            CHECK(h_out[i] == h_lut[i], "captured graph symbol upload output mismatch");
        }

        CHECK_CUDA(cudaGraphExecDestroy(exec));
        CHECK_CUDA(cudaGraphDestroy(graph));
    }

    CHECK_CUDA(cudaStreamDestroy(cap_stream));
    CHECK_CUDA(cudaFree(d_out));
    std::printf("[PASS] capture-safe lazy GPU symbol upload (normal + Global + ThreadLocal, 1-node graph)\n");
}

// ---------------------------------------------------------------------------
// Test 2: Small-amax FP16 isq overflow clamp verification on real FP16 hardware
// ---------------------------------------------------------------------------
struct isq_probe_out {
    float dot_ref;
    float dot_clamped;
    float dot_unclamped;
    int   clamped_finite;
    int   unclamped_finite;
};

static __device__ __forceinline__ uint32_t h2_as_u32(const half2 h) {
    uint32_t u;
    memcpy(&u, &h, sizeof(u));
    return u;
}

static __device__ __forceinline__ half2 u32_as_h2(const uint32_t u) {
    half2 h;
    memcpy(&h, &u, sizeof(h));
    return h;
}

static __global__ void k_test_isq_clamp(
        const float * __restrict__ amax_scales,
        const int n_cases,
        isq_probe_out * __restrict__ out) {
    const int cid = blockIdx.x;
    if (cid >= n_cases || threadIdx.x != 0) {
        return;
    }

    const float scale = amax_scales[cid];
    constexpr int D = 128;

    // Synthetic Q * Kscale vector with exact peak |p| == scale, plus 4-bit K codes in 0..15.
    float p_ref[D];
    half  p_h[D];
    uint8_t k_code[D];
    float amax = 0.0f;
    for (int i = 0; i < D; ++i) {
        const float frac = (i == 0) ? 1.0f : (float) (((i * 37) % 19) - 9) / 10.0f;
        const float val  = scale * frac;
        p_h[i] = __float2half_rn(val);
        p_ref[i] = __half2float(p_h[i]);
        k_code[i] = (uint8_t) ((i * 5 + 3) & 15);
        amax = fmaxf(amax, fabsf(p_ref[i]));
    }

    float dot_ref = 0.0f;
    for (int i = 0; i < D; ++i) {
        dot_ref += p_ref[i] * (float) k_code[i];
    }

    const half2 mag = u32_as_h2(0x64806480U); // 1152.0f = 1024 + 128

    auto eval_variant = [&](bool clamped, float & dot_out, int & is_fin) {
        const float isq = clamped
            ? (amax > 0.0f ? fminf(126.5f / amax, 65504.0f) : 0.0f)
            : (amax > 0.0f ? 126.5f / amax : 0.0f);
        const float sq  = clamped
            ? (isq > 0.0f ? (1.0f / isq) : 0.0f)
            : (amax > 0.0f ? amax * (1.0f / 126.5f) : 0.0f);
        const half2 isq2 = __float2half2_rn(isq);
        const half2 nsq2 = __float2half2_rn(-sq);

        int32_t acc_i = 0;
        half2 eps2 = make_half2(0.0f, 0.0f);
        bool ok = isfinite(__low2float(isq2)) && isfinite(__high2float(isq2));

        for (int i = 0; i < D; i += 4) {
            const half2 p0 = __halves2half2(p_h[i + 0], p_h[i + 1]);
            const half2 p1 = __halves2half2(p_h[i + 2], p_h[i + 3]);
            const half2 h0 = __hfma2(p0, isq2, mag);
            const half2 h1 = __hfma2(p1, isq2, mag);
            ok = ok && isfinite(__low2float(h0)) && isfinite(__high2float(h0))
                    && isfinite(__low2float(h1)) && isfinite(__high2float(h1));
            const uint32_t qi = __byte_perm(h2_as_u32(h0), h2_as_u32(h1), 0x6240) ^ 0x80808080U;
            // Bytes in qi correspond to [h0.lo, h1.lo, h0.hi, h1.hi] = [i+0, i+2, i+1, i+3]
            const int8_t b0 = (int8_t) (qi & 0xFFu);
            const int8_t b1 = (int8_t) ((qi >> 8) & 0xFFu);
            const int8_t b2 = (int8_t) ((qi >> 16) & 0xFFu);
            const int8_t b3 = (int8_t) ((qi >> 24) & 0xFFu);
            acc_i += (int) b0 * (int) k_code[i + 0]
                   + (int) b1 * (int) k_code[i + 2]
                   + (int) b2 * (int) k_code[i + 1]
                   + (int) b3 * (int) k_code[i + 3];
            eps2 = __hadd2(eps2, __hfma2(__hsub2(h0, mag), nsq2, p0));
            eps2 = __hadd2(eps2, __hfma2(__hsub2(h1, mag), nsq2, p1));
        }
        const float cr = 7.5f * (__low2float(eps2) + __high2float(eps2));
        const float dot = (float) acc_i * sq + cr;
        ok = ok && isfinite(cr) && isfinite(dot);
        dot_out = dot;
        is_fin = ok ? 1 : 0;
    };

    isq_probe_out r{};
    r.dot_ref = dot_ref;
    eval_variant(true,  r.dot_clamped,   r.clamped_finite);
    eval_variant(false, r.dot_unclamped, r.unclamped_finite);
    out[cid] = r;
}

static void verify_isq_clamp() {
    const float h_scales[] = {
        0.0f, 1e-5f, 1e-4f, 5e-4f, 1e-3f, 1.90e-3f, 1.94e-3f, 1e-2f, 0.25f, 4.0f
    };
    const int n_cases = (int) (sizeof(h_scales) / sizeof(h_scales[0]));

    float * d_scales = nullptr;
    isq_probe_out * d_out = nullptr;
    CHECK_CUDA(cudaMalloc(&d_scales, sizeof(h_scales)));
    CHECK_CUDA(cudaMalloc(&d_out, n_cases * sizeof(isq_probe_out)));
    CHECK_CUDA(cudaMemcpy(d_scales, h_scales, sizeof(h_scales), cudaMemcpyHostToDevice));

    k_test_isq_clamp<<<n_cases, 1>>>(d_scales, n_cases, d_out);
    CHECK_CUDA(cudaGetLastError());
    CHECK_CUDA(cudaDeviceSynchronize());

    std::vector<isq_probe_out> h_out(n_cases);
    CHECK_CUDA(cudaMemcpy(h_out.data(), d_out, n_cases * sizeof(isq_probe_out), cudaMemcpyDeviceToHost));

    int unclamped_overflows = 0;
    for (int i = 0; i < n_cases; ++i) {
        const auto & r = h_out[i];
        CHECK(r.clamped_finite == 1, "clamped isq produced non-finite value!");
        const float isq_exp = h_scales[i] > 0.0f ? std::min(126.5f / h_scales[i], 65504.0f) : 0.0f;
        const float sq_exp  = isq_exp > 0.0f ? (1.0f / isq_exp) : 0.0f;
        // Exact worst-case bound after 7.5*sum(eps) DC compensation: <= 0.5 * sq * sum(|k - 7.5|)
        // with D=128 and mean |k - 7.5| = 4.0 -> 256 * sq (+ tiny fp16 eps2 rounding margin)
        const float err = std::fabs(r.dot_clamped - r.dot_ref);
        const float tol = 256.0f * sq_exp + 1e-4f;
        if (err > tol) {
            std::fprintf(stderr, "[FAIL] isq clamp case %d (scale=%g): ref=%g clamped=%g err=%g tol=%g\n",
                         i, h_scales[i], r.dot_ref, r.dot_clamped, err, tol);
            std::exit(1);
        }
        if (h_scales[i] > 0.0f && h_scales[i] < 0.00193f && r.unclamped_finite == 0) {
            ++unclamped_overflows;
        }
    }
    CHECK(unclamped_overflows == 5, "expected all 5 sub-0.00193 non-zero cases to reproduce unclamped FP16 overflow");
    std::printf("[PASS] FP16 isq clamp (%d/10 finite & accurate; reproduced %d/5 unclamped FP16 overflows)\n",
                n_cases, unclamped_overflows);

    CHECK_CUDA(cudaFree(d_scales));
    CHECK_CUDA(cudaFree(d_out));
}

// ---------------------------------------------------------------------------
// Test 3: Quick micro-check of NVFP4 INT8 unpack variants (shipped vs PRMT+vsub4)
// ---------------------------------------------------------------------------
static __device__ __forceinline__ int2 unpack_shipped(
        const uint32_t q4, const uint32_t t0, const uint32_t t1, const uint32_t t2, const uint32_t t3) {
    const uint32_t idx = q4 & 0x77777777u;
    const uint32_t sel = 0x32103210u | ((q4 & 0x88888888u) >> 1);
    const uint32_t lo0 = __byte_perm(t0, t1, idx);
    const uint32_t hi0 = __byte_perm(t2, t3, idx);
    const uint32_t lo1 = __byte_perm(t0, t1, idx >> 16);
    const uint32_t hi1 = __byte_perm(t2, t3, idx >> 16);
    const uint32_t m0  = __byte_perm(lo0, hi0, sel);
    const uint32_t m1  = __byte_perm(lo1, hi1, sel >> 16);
    return make_int2(
        static_cast<int>(__byte_perm(m0, m1, 0x6420u)),
        static_cast<int>(__byte_perm(m0, m1, 0x7531u)));
}

static __device__ __forceinline__ int2 unpack_signmag_vsub4(
        const uint32_t q4, const uint32_t t0, const uint32_t t1) {
    const uint32_t idx = q4 & 0x77777777u;
    const uint32_t sel = 0x32103210u | ((q4 & 0x88888888u) >> 1);
    const uint32_t lo0 = __byte_perm(t0, t1, idx);
    const uint32_t lo1 = __byte_perm(t0, t1, idx >> 16);
    const uint32_t hi0 = __vsub4(0u, lo0);
    const uint32_t hi1 = __vsub4(0u, lo1);
    const uint32_t m0  = __byte_perm(lo0, hi0, sel);
    const uint32_t m1  = __byte_perm(lo1, hi1, sel >> 16);
    return make_int2(
        static_cast<int>(__byte_perm(m0, m1, 0x6420u)),
        static_cast<int>(__byte_perm(m0, m1, 0x7531u)));
}

static __global__ void k_verify_nvfp4_unpack_parity(int * mismatches) {
    const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= 65536u) {
        return;
    }
    const uint32_t tp0 = 0x00u | (11u << 8) | (21u << 16) | (32u << 24);
    const uint32_t tp1 = 42u   | (64u << 8) | (85u << 16) | (127u << 24);
    const uint32_t tn0 = 0x00u | ((uint32_t)(uint8_t)(-11) << 8) | ((uint32_t)(uint8_t)(-21) << 16) | ((uint32_t)(uint8_t)(-32) << 24);
    const uint32_t tn1 = (uint32_t)(uint8_t)(-42) | ((uint32_t)(uint8_t)(-64) << 8) | ((uint32_t)(uint8_t)(-85) << 16) | ((uint32_t)(uint8_t)(-127) << 24);

    // Cover all 65,536 2-byte patterns across both low and high halves (including -0 = 0x8)
    const uint32_t q4 = tid | ((tid ^ 0xA55Au) << 16);
    const int2 a = unpack_shipped(q4, tp0, tp1, tn0, tn1);
    const int2 b = unpack_signmag_vsub4(q4, tp0, tp1);
    if (a.x != b.x || a.y != b.y) {
        atomicAdd(mismatches, 1);
    }
}

static __device__ __forceinline__ float ue4m3_to_f32_local(const uint8_t u) {
    const uint32_t x     = static_cast<uint32_t>(u) & 0x7Fu;
    const uint32_t is_sn = x < 8u;
    const uint32_t base  = is_sn ? 0x3C000000u : 0x3B800000u;
    const float    sub   = is_sn ? 0.0078125f  : 0.0f;
    const float    val   = __fsub_rn(__uint_as_float(base + (x << 20)), sub);
    return (x == 0x7Fu) ? 0.0f : val;
}

static __device__ __forceinline__ int f2i_rn_local(const float x) {
    return __float_as_int(__fadd_rn(x, 12582912.0f)) - 0x4B400000;
}

static __device__ __forceinline__ uint32_t pack4_u8_local(int a, int b, int c, int d) {
    return ((uint32_t)(a & 0xFF)) | (((uint32_t)(b & 0xFF)) << 8) |
           (((uint32_t)(c & 0xFF)) << 16) | (((uint32_t)(d & 0xFF)) << 24);
}

template <bool USE_SIGNMAG>
static __global__ void __launch_bounds__(128, 4) k_bench_nvfp4_unpack_g128(
        const uint8_t * __restrict__ w_base,
        int8_t * __restrict__ w_i8,
        float * __restrict__ s_w,
        const int M,
        const int K) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = (int) blockIdx.x * 4 + warp;
    if (row >= M) {
        return;
    }
    const int n_grp = K >> 7;
    const int sub_g = lane >> 3;
    const int sub_i = lane & 7;
    const int blk_in_g = sub_i >> 2;
    const int sb_in_b  = sub_i & 3;
    const int64_t stride_blk = K >> 6;
    const uint8_t * w_row = w_base + (int64_t) row * (stride_blk * 36);
    uint4 * out_row = reinterpret_cast<uint4 *>(w_i8 + (int64_t) row * K);

    for (int g0 = 0; g0 < n_grp; g0 += 4) {
        const int g = g0 + sub_g;
        uint32_t d_u8 = 0u, q0 = 0u, q1 = 0u;
        if (g < n_grp) {
            const uint8_t * bp = w_row + (int64_t) (g * 2 + blk_in_g) * 36;
            const uint32_t d4 = *reinterpret_cast<const uint32_t *>(bp);
            d_u8 = (d4 >> (sb_in_b * 8)) & 0x7Fu;
            if (d_u8 == 0x7Fu) { d_u8 = 0u; }
            memcpy(&q0, bp + 4 + sb_in_b * 8,     4);
            memcpy(&q1, bp + 4 + sb_in_b * 8 + 4, 4);
        }
        uint32_t d_max_u8 = d_u8;
        d_max_u8 = max(d_max_u8, __shfl_xor_sync(0xFFFFFFFFu, d_max_u8, 4, 32));
        d_max_u8 = max(d_max_u8, __shfl_xor_sync(0xFFFFFFFFu, d_max_u8, 2, 32));
        d_max_u8 = max(d_max_u8, __shfl_xor_sync(0xFFFFFFFFu, d_max_u8, 1, 32));
        if (g < n_grp) {
            const float d_max = ue4m3_to_f32_local((uint8_t) d_max_u8);
            const float w_max = d_max * 12.0f;
            const bool  ok    = w_max > 0.0f;
            const float inv_s = ok ? (127.0f / w_max) : 0.0f;
            if (sub_i == 0) {
                s_w[(int64_t) g * M + row] = ok ? (w_max * (1.0f / 127.0f)) : 0.0f;
            }
            const float f = ue4m3_to_f32_local((uint8_t) d_u8) * inv_s;
            const int m1  = f2i_rn_local(f);
            const int m2  = f2i_rn_local(f * 2.0f);
            const int m3  = f2i_rn_local(f * 3.0f);
            const int m4  = f2i_rn_local(f * 4.0f);
            const int m6  = f2i_rn_local(f * 6.0f);
            const int m8  = f2i_rn_local(f * 8.0f);
            const int m12 = f2i_rn_local(f * 12.0f);
            const uint32_t tp0 = pack4_u8_local(0,  m1,  m2,  m3);
            const uint32_t tp1 = pack4_u8_local(m4, m6,  m8,  m12);
            int2 r0, r1;
            if constexpr (USE_SIGNMAG) {
                r0 = unpack_signmag_vsub4(q0, tp0, tp1);
                r1 = unpack_signmag_vsub4(q1, tp0, tp1);
            } else {
                const uint32_t tn0 = pack4_u8_local(0, -m1, -m2, -m3);
                const uint32_t tn1 = pack4_u8_local(-m4,-m6, -m8, -m12);
                r0 = unpack_shipped(q0, tp0, tp1, tn0, tn1);
                r1 = unpack_shipped(q1, tp0, tp1, tn0, tn1);
            }
            out_row[g * 8 + sub_i] = make_uint4((uint32_t) r0.x, (uint32_t) r1.x, (uint32_t) r0.y, (uint32_t) r1.y);
        }
    }
}

static void microcheck_nvfp4_unpack() {
    int * d_mis = nullptr;
    CHECK_CUDA(cudaMalloc(&d_mis, sizeof(int)));
    CHECK_CUDA(cudaMemset(d_mis, 0, sizeof(int)));
    k_verify_nvfp4_unpack_parity<<<256, 256>>>(d_mis);
    CHECK_CUDA(cudaGetLastError());
    CHECK_CUDA(cudaDeviceSynchronize());
    int h_mis = -1;
    CHECK_CUDA(cudaMemcpy(&h_mis, d_mis, sizeof(int), cudaMemcpyDeviceToHost));
    CHECK(h_mis == 0, "NVFP4 unpack parity mismatch!");
    CHECK_CUDA(cudaFree(d_mis));

    const int shapes[2][2] = { {4096, 4096}, {12288, 4096} };
    for (int s = 0; s < 2; ++s) {
        const int M = shapes[s][0];
        const int K = shapes[s][1];
        const size_t w_bytes = (size_t) M * (K / 64) * 36;
        const size_t o_bytes = (size_t) M * K;
        const size_t s_bytes = (size_t) M * (K / 128) * sizeof(float);

        std::vector<uint8_t> h_w(w_bytes);
        for (size_t i = 0; i < w_bytes; ++i) {
            h_w[i] = (uint8_t) ((i * 131 + 17) & 0x7Fu);
        }

        uint8_t * d_w = nullptr;
        int8_t  * d_o0 = nullptr;
        int8_t  * d_o1 = nullptr;
        float   * d_s = nullptr;
        CHECK_CUDA(cudaMalloc(&d_w, w_bytes));
        CHECK_CUDA(cudaMalloc(&d_o0, o_bytes));
        CHECK_CUDA(cudaMalloc(&d_o1, o_bytes));
        CHECK_CUDA(cudaMalloc(&d_s, s_bytes));
        CHECK_CUDA(cudaMemcpy(d_w, h_w.data(), w_bytes, cudaMemcpyHostToDevice));

        const unsigned grid = (unsigned) ((M + 3) / 4);
        // Verify full-matrix bit-identity
        k_bench_nvfp4_unpack_g128<false><<<grid, 128>>>(d_w, d_o0, d_s, M, K);
        k_bench_nvfp4_unpack_g128<true> <<<grid, 128>>>(d_w, d_o1, d_s, M, K);
        CHECK_CUDA(cudaDeviceSynchronize());
        std::vector<int8_t> h_o0(o_bytes), h_o1(o_bytes);
        CHECK_CUDA(cudaMemcpy(h_o0.data(), d_o0, o_bytes, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(h_o1.data(), d_o1, o_bytes, cudaMemcpyDeviceToHost));
        CHECK(h_o0 == h_o1, "full-matrix NVFP4 unpack bit-identity failed");

        auto time_variant = [&](bool use_sm) -> float {
            cudaEvent_t e0, e1;
            CHECK_CUDA(cudaEventCreate(&e0));
            CHECK_CUDA(cudaEventCreate(&e1));
            for (int it = 0; it < 20; ++it) {
                if (use_sm) k_bench_nvfp4_unpack_g128<true> <<<grid, 128>>>(d_w, d_o1, d_s, M, K);
                else        k_bench_nvfp4_unpack_g128<false><<<grid, 128>>>(d_w, d_o0, d_s, M, K);
            }
            CHECK_CUDA(cudaDeviceSynchronize());
            CHECK_CUDA(cudaEventRecord(e0));
            constexpr int N_IT = 200;
            for (int it = 0; it < N_IT; ++it) {
                if (use_sm) k_bench_nvfp4_unpack_g128<true> <<<grid, 128>>>(d_w, d_o1, d_s, M, K);
                else        k_bench_nvfp4_unpack_g128<false><<<grid, 128>>>(d_w, d_o0, d_s, M, K);
            }
            CHECK_CUDA(cudaEventRecord(e1));
            CHECK_CUDA(cudaEventSynchronize(e1));
            float ms = 0.0f;
            CHECK_CUDA(cudaEventElapsedTime(&ms, e0, e1));
            CHECK_CUDA(cudaEventDestroy(e0));
            CHECK_CUDA(cudaEventDestroy(e1));
            return (ms * 1000.0f) / (float) N_IT;
        };

        // ABBA median of 3 pairs
        float t_ship[3], t_sm[3];
        for (int r = 0; r < 3; ++r) {
            t_ship[r] = time_variant(false);
            t_sm[r]   = time_variant(true);
        }
        std::sort(t_ship, t_ship + 3);
        std::sort(t_sm, t_sm + 3);
        const double bytes_total = (double) w_bytes + (double) o_bytes + (double) s_bytes;
        const double gbps_ship = bytes_total / (t_ship[1] * 1e3);
        const double gbps_sm   = bytes_total / (t_sm[1] * 1e3);
        std::printf("[BENCH] NVFP4 unpack M=%d K=%d: shipped=%.2f us (%.1f GB/s) vs PRMT+vsub4=%.2f us (%.1f GB/s) delta=%+.2f%%\n",
                    M, K, t_ship[1], gbps_ship, t_sm[1], gbps_sm,
                    100.0 * (t_ship[1] - t_sm[1]) / t_ship[1]);

        CHECK_CUDA(cudaFree(d_w));
        CHECK_CUDA(cudaFree(d_o0));
        CHECK_CUDA(cudaFree(d_o1));
        CHECK_CUDA(cudaFree(d_s));
    }
}

int main() {
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev <= 0) {
        std::printf("SKIP: no CUDA GPU available\n");
        return 77;
    }
    cudaDeviceProp prop{};
    CHECK_CUDA(cudaGetDeviceProperties(&prop, 0));
    std::printf("GPU: %s (sm_%d%d)\n", prop.name, prop.major, prop.minor);

    verify_capture_safe_symbol_upload();
    verify_isq_clamp();
    microcheck_nvfp4_unpack();

    std::printf("PASS: test-v097-quickwins-cuda (all GPU checks passed)\n");
    return 0;
}
