// [M5-RES] Fused residual step for Mistral 5 Nano (NemoChonk): three residual streams, 72 sublayers.
//
// The unfused graph does, per sublayer boundary, mul_mat(mix, S) + mul_mat(w, u) + add (write), then for every read
// mul_mat(read, S') + rms_norm + mul (about 3 launches each, up to 2 reads: attention read and shortcut-MoE read).
// Here ONE block per token does all of it: it reads the three stream rows and the sublayer output once, writes the new
// streams once, and writes the one or two normalized reads. Nothing is re-read from global memory between the write and
// the read, and the streams never make a round trip through a separate norm kernel.
//
//   S'[o]  = mix[o][0]*S[0] + mix[o][1]*S[1] + mix[o][2]*S[2] + ws[o]*u        (sequential float adds, no FMA by default)
//   v_j    = rd_j[0]*S'[0] + rd_j[1]*S'[1] + rd_j[2]*S'[2]
//   xn_j   = (rsqrt(mean(v_j^2) + eps) * v_j) * gamma_j                         (the order of rms_norm, then MUL)
//
// Result layout [n_embd, 3*has_update + n_read, n_tokens]: slots 0..2 = S', then the reads (ggml_m5_res_streams/read).
//
// Rounding: the default arithmetic issues the same operations in the same order as the CPU reference and the unfused
// graph (separate multiplies and adds, no contraction); only the sum of squares is a block reduction. GGML_CUDA_M5_RES_FMA=1
// contracts each multiply-add into one fused multiply-add: a different rounding, so it has its own switch, off by default.
//
// UNCOMPILED: written without nvcc access (build is arranged by the coordinator). tests/m5-res-host-emu.cpp includes this
// file with M5_RES_HOST_EMU defined and runs the kernel body on the host.
#ifndef M5_RES_HOST_EMU
#include "m5-res.cuh"
#endif

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

static __device__ __forceinline__ float m5_res_warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, o, 32);
    }
    return v;
}

static __device__ __forceinline__ float m5_res_warp_max(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o, 32));
    }
    return v;
}

// block-wide sum (or max) of two values; result in tot[0], tot[1] (read after this returns). Every thread of the block must call it.
// red: NW x 2 floats of shared memory, reusable by a later call (the barriers order the reuse)
template <int NW, bool MAX>
static __device__ __forceinline__ void m5_res_block2(float a, float b, float (*red)[NW], float * tot) {
    const int lane = threadIdx.x & 31;
    const int wid  = threadIdx.x >> 5;
    a = MAX ? m5_res_warp_max(a) : m5_res_warp_sum(a);
    b = MAX ? m5_res_warp_max(b) : m5_res_warp_sum(b);
    if (lane == 0) {
        red[0][wid] = a;
        red[1][wid] = b;
    }
    __syncthreads();
    if (wid == 0) {
        float x = lane < NW ? red[0][lane] : (MAX ? 0.0f : 0.0f);
        float y = lane < NW ? red[1][lane] : 0.0f;
        x = MAX ? m5_res_warp_max(x) : m5_res_warp_sum(x);
        y = MAX ? m5_res_warp_max(y) : m5_res_warp_sum(y);
        if (lane == 0) {
            tot[0] = x;
            tot[1] = y;
        }
    }
    __syncthreads();
}

// a0*x0 + a1*x1 + a2*x2 in this order; fma selects fused multiply-adds
static __device__ __forceinline__ float m5_res_dot3(const float * a, float x0, float x1, float x2, bool fma) {
    if (fma) {
        return __fmaf_rn(a[2], x2, __fmaf_rn(a[1], x1, __fmul_rn(a[0], x0)));
    }
    return __fadd_rn(__fadd_rn(__fmul_rn(a[0], x0), __fmul_rn(a[1], x1)), __fmul_rn(a[2], x2));
}

// one block per token; NT threads, each owns the columns tid + k*NT, k < K (K*NT >= n_embd)
template <int NT, int K>
static __global__ void __launch_bounds__(NT) m5_res_kernel(
        const float * __restrict__ S,   const float * __restrict__ U,
        const float * __restrict__ mix, const float * __restrict__ ws,
        const float * __restrict__ rd0, const float * __restrict__ g0,
        const float * __restrict__ rd1, const float * __restrict__ g1,
        float * __restrict__ dst,
        const int E, const int64_t sS0, const int64_t sS1, const int64_t sS2, const int64_t sU1,
        const float eps, const int has_up, const int n_read, const int use_fma) {
    static_assert(NT % 32 == 0 && NT <= 1024, "bad block size");
    constexpr int NW = NT / 32;
    __shared__ float s_red[2][NW];
    __shared__ float s_tot[2];

    const int64_t t    = blockIdx.x;
    const int     tid  = threadIdx.x;
    const bool    fma  = use_fma != 0;

    float m[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
    float w[3] = {0, 0, 0};
    if (has_up) {
#pragma unroll
        for (int i = 0; i < 9; ++i) { m[i] = mix[i]; }
#pragma unroll
        for (int i = 0; i < 3; ++i) { w[i] = ws[i]; }
    }
    const float a0[3] = { rd0[0], rd0[1], rd0[2] };
    float a1[3] = {0, 0, 0};
    if (n_read > 1) {
        a1[0] = rd1[0]; a1[1] = rd1[1]; a1[2] = rd1[2];
    }

    const int     nslot = (has_up ? 3 : 0) + n_read;
    float * out = dst + t * (int64_t) nslot * E;

    float v0[K], v1[K];
    float ss0 = 0.0f, ss1 = 0.0f;

#pragma unroll
    for (int k = 0; k < K; ++k) {
        v0[k] = 0.0f;
        v1[k] = 0.0f;
        const int c = tid + k * NT;
        if (c < E) {
            const float * sp = S + (int64_t) c * sS0 + t * sS2;
            float n0 = sp[0];
            float n1 = sp[sS1];
            float n2 = sp[2 * sS1];
            if (has_up) {
                const float u = U[(int64_t) c + t * sU1];
                const float x0 = n0, x1 = n1, x2 = n2;
                const float wu0 = __fmul_rn(w[0], u), wu1 = __fmul_rn(w[1], u), wu2 = __fmul_rn(w[2], u);
                const float d0 = m5_res_dot3(m + 0, x0, x1, x2, fma);
                const float d1 = m5_res_dot3(m + 3, x0, x1, x2, fma);
                const float d2 = m5_res_dot3(m + 6, x0, x1, x2, fma);
                n0 = fma ? __fmaf_rn(w[0], u, d0) : __fadd_rn(d0, wu0);
                n1 = fma ? __fmaf_rn(w[1], u, d1) : __fadd_rn(d1, wu1);
                n2 = fma ? __fmaf_rn(w[2], u, d2) : __fadd_rn(d2, wu2);
                out[c]         = n0;
                out[E + c]     = n1;
                out[2 * E + c] = n2;
            }
            v0[k] = m5_res_dot3(a0, n0, n1, n2, fma);
            ss0 = __fadd_rn(ss0, __fmul_rn(v0[k], v0[k]));
            if (n_read > 1) {
                v1[k] = m5_res_dot3(a1, n0, n1, n2, fma);
                ss1 = __fadd_rn(ss1, __fmul_rn(v1[k], v1[k]));
            }
        }
    }

    m5_res_block2<NW, false>(ss0, ss1, s_red, s_tot);

    // The fast path is the plain sum of squares. A read whose sum overflows (some |v| above about 1e17: a square or the sum
    // exceeds FLT_MAX while the true rms is finite) is redone, block-uniformly, on t = v * 2^-k with k chosen so that
    // max|t| is in [2^-30, 2^-29): squares and their sum stay normal, no reciprocal of a large number is formed (it would be
    // subnormal, and -use_fast_math flushes subnormals to zero), and only powers of two multiply v, so t is exact. The scale
    // is then rsqrt(mean(t^2)); eps * 2^-2k is below 2^-170, far under mean(t^2) >= 2^-73, and is dropped.
    // The other read keeps the fast path. s_tot is shared, so every branch below is block-uniform.
    const float rf0 = rsqrtf(s_tot[0] / (float) E + eps);
    const float rf1 = rsqrtf(s_tot[1] / (float) E + eps);
    const bool ov0 = isinf(s_tot[0]);
    const bool ov1 = n_read > 1 && isinf(s_tot[1]);
    float rs0 = rf0, rs1 = rf1;
    float p0a = 1.0f, p0b = 1.0f, p1a = 1.0f, p1b = 1.0f; // t = (v * p_a) * p_b, powers of two (1 on the fast path)
    if (ov0 || ov1) {
        float m0 = 0.0f, m1 = 0.0f;
#pragma unroll
        for (int k = 0; k < K; ++k) {
            m0 = fmaxf(m0, fabsf(v0[k]));
            m1 = fmaxf(m1, fabsf(v1[k]));
        }
        m5_res_block2<NW, true>(m0, m1, s_red, s_tot);
        // an infinite input is not an overflow of finite data: keep the unfused result (scale 0), unscaled
        const bool s0 = ov0 && !isinf(s_tot[0]) && s_tot[0] > 0.0f;
        const bool s1 = ov1 && !isinf(s_tot[1]) && s_tot[1] > 0.0f;
        const int  k0 = s0 ? ((__float_as_int(s_tot[0]) >> 23) & 0xff) - 127 + 30 : 0;   // 2^k0 * max|t| ~ max|v|
        const int  k1 = s1 ? ((__float_as_int(s_tot[1]) >> 23) & 0xff) - 127 + 30 : 0;
        p0a = __int_as_float((127 - k0 / 2) << 23); p0b = __int_as_float((127 - (k0 - k0 / 2)) << 23);   // 2^-k0 in two normal halves
        p1a = __int_as_float((127 - k1 / 2) << 23); p1b = __int_as_float((127 - (k1 - k1 / 2)) << 23);
        float q0 = 0.0f, q1 = 0.0f;
#pragma unroll
        for (int k = 0; k < K; ++k) {
            const float t0 = __fmul_rn(__fmul_rn(v0[k], p0a), p0b);
            const float t1 = __fmul_rn(__fmul_rn(v1[k], p1a), p1b);
            q0 = __fadd_rn(q0, __fmul_rn(t0, t0));
            q1 = __fadd_rn(q1, __fmul_rn(t1, t1));
        }
        m5_res_block2<NW, false>(q0, q1, s_red, s_tot);
        rs0 = s0 ? rsqrtf(s_tot[0] / (float) E) : rf0;
        rs1 = s1 ? rsqrtf(s_tot[1] / (float) E) : rf1;
    }

    float * o0 = out + (int64_t) (has_up ? 3 : 0) * E;
    float * o1 = o0 + E;
#pragma unroll
    for (int k = 0; k < K; ++k) {
        const int c = tid + k * NT;
        if (c < E) {
            o0[c] = __fmul_rn(__fmul_rn(rs0, __fmul_rn(__fmul_rn(v0[k], p0a), p0b)), g0[c]);
            if (n_read > 1) {
                o1[c] = __fmul_rn(__fmul_rn(rs1, __fmul_rn(__fmul_rn(v1[k], p1a), p1b)), g1[c]);
            }
        }
    }
}

#ifndef M5_RES_HOST_EMU

static std::atomic<uint64_t> g_m5_res_launches[GGML_CUDA_MAX_DEVICES];
static std::atomic<int>      g_m5_res_told[GGML_CUDA_MAX_DEVICES];   // one ENGAGED line per device, shared by every block-shape specialization

uint64_t ggml_cuda_m5_res_launch_count(int device) {
    return device >= 0 && device < GGML_CUDA_MAX_DEVICES ? g_m5_res_launches[device].load(std::memory_order_relaxed) : 0;
}

static bool m5_res_fma_env() {
    static const bool on = [] {
        const char * e = std::getenv("GGML_CUDA_M5_RES_FMA");
        return e != nullptr && e[0] != '\0' && std::atoi(e) != 0;
    }();
    return on;
}

bool ggml_cuda_m5_res_supported(const ggml_tensor * op) {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    GGML_UNUSED(op);
    return false; // 32-lane warps assumed
#else
    return ggml_m5_res_valid(op); // types, shapes (n_embd <= GGML_M5_RES_MAX_EMBD), strides, alignment, result size
#endif
}

template <int NT, int K>
static void m5_res_launch(ggml_backend_cuda_context & ctx, const ggml_tensor * dst) {
    const ggml_tensor * S = dst->src[0];
    const ggml_tensor * U = dst->src[1];
    constexpr int es = sizeof(float);
    float eps;
    memcpy(&eps, dst->op_params, sizeof(float));
    const int n_read = ggml_get_op_params_i32(dst, 1);
    const int has_up = ggml_get_op_params_i32(dst, 2);
    const bool fma   = m5_res_fma_env();

    const int64_t T = S->ne[2];
    m5_res_kernel<NT, K><<<dim3((unsigned) T), dim3(NT), 0, ctx.stream()>>>(
        (const float *) S->data,
        has_up ? (const float *) U->data : nullptr,
        has_up ? (const float *) dst->src[2]->data : nullptr,
        has_up ? (const float *) dst->src[3]->data : nullptr,
        (const float *) dst->src[4]->data, (const float *) dst->src[5]->data,
        n_read > 1 ? (const float *) dst->src[6]->data : nullptr,
        n_read > 1 ? (const float *) dst->src[7]->data : nullptr,
        (float *) dst->data,
        (int) S->ne[0], S->nb[0] / es, S->nb[1] / es, S->nb[2] / es, has_up ? U->nb[1] / es : 0,
        eps, has_up, n_read, fma ? 1 : 0);
    CUDA_CHECK(cudaGetLastError());

    // only after the launch was accepted: count it, and print once per device on the first write+read launch (the read-only
    // first step of a token is not the feature). A launch recorded while a CUDA graph is being captured has not run yet:
    // the line says so; the graph replays it.
    const int dev = ctx.device;
    if (dev >= 0 && dev < GGML_CUDA_MAX_DEVICES) {
        const uint64_t prev = g_m5_res_launches[dev].fetch_add(1, std::memory_order_relaxed);
        if (has_up && g_m5_res_told[dev].exchange(1, std::memory_order_relaxed) == 0) {
            cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
            const bool capturing = cudaStreamIsCapturing(ctx.stream(), &st) == cudaSuccess && st != cudaStreamCaptureStatusNone;
            fprintf(stderr, "[M5-RES] ENGAGED fused residual write+read on CUDA device %d: %s "
                            "(n_embd=%d tokens=%lld reads=%d block=%d arithmetic=%s; "
                            "GGML_CUDA_M5_RES_FMA=1 selects fused multiply-add rounding, off by default)\n",
                    dev, capturing ? "launch recorded into a CUDA graph capture, replays execute it" : "launch accepted",
                    (int) S->ne[0], (long long) T, n_read, NT, fma ? "fma" : "sequential");
        }
        GGML_UNUSED(prev);
    }
}

void ggml_cuda_m5_res(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    GGML_ASSERT(ggml_cuda_m5_res_supported(dst));

    const int64_t E = dst->src[0]->ne[0];
    const int64_t T = dst->src[0]->ne[2];

    if (T <= 64) {          // decode, draft verification, short prefill tails: few blocks, spread each over 1024 threads
        if (E <= 4096) { m5_res_launch<1024, 4>(ctx, dst); } else { m5_res_launch<1024, 8>(ctx, dst); }
    } else {                // prefill: many blocks, 256 threads each
        if (E <= 4096) { m5_res_launch<256, 16>(ctx, dst); } else { m5_res_launch<256, 32>(ctx, dst); }
    }
}

#endif // M5_RES_HOST_EMU
