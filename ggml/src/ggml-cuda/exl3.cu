// EXL3 format, "mul1" codebook arithmetic, tile layout and trellis GEMV design: Turboderp, exllamav3
// (https://github.com/turboderp-org/exllamav3), MIT License, Copyright (c) 2025 Turboderp; see
// licenses/LICENSE-exllamav3. EXL3 is Turboderp's streamlined variant of QTIP (Tseng, Sun, Hou, De Sa,
// "QTIP: Quantization with Trellises and Incoherence Processing", NeurIPS 2024, arXiv:2406.11235).
// This file is an independent ggml/CUDA reimplementation written with the exllamav3 source as reference;
// no QTIP code was used.
#include "exl3.cuh"
#include "path-log.cuh"
#include "convert.cuh"
#include "unary.cuh"

// exllamav3 "mul1" codebook (cb2, exl3_dq.cuh): x = code * 0x83DCD12D; s = bytesum(x) + 0x6400 as an fp16 bit
// pattern; value = hfma(s, fp16(0x1eee), fp16(0xc931)) -- one rounding.
static __device__ __forceinline__ half exl3_mul1_decode(uint32_t code) {
    const uint32_t x = code * 0x83DCD12Du;
    const uint32_t s = (x & 0xffu) + ((x >> 8) & 0xffu) + ((x >> 16) & 0xffu) + ((x >> 24) & 0xffu) + 0x6400u;
    const half h = __ushort_as_half((unsigned short) s);
    return __hfma(h, __ushort_as_half((unsigned short) 0x1eee), __ushort_as_half((unsigned short) 0xc931));
}

// one block (256 threads) per 16x16 tile, one thread per weight; tile order is the native trellis order
// [K/16][N/16][8*bits words] (k-tile major).
static __global__ void k_exl3_reconstruct_f16(const uint32_t * __restrict__ trellis, half * __restrict__ W,
                                              const int kt, const int nt, const int bits) {
    __shared__ uint32_t words[64];
    const int tile = blockIdx.x;
    const int ki = tile / nt;
    const int ni = tile - ki * nt;
    const int nw = 8 * bits;
    const uint32_t * src = trellis + (size_t) tile * nw;
    if (threadIdx.x < (unsigned) nw) {
        words[threadIdx.x] = src[threadIdx.x];
    }
    __syncthreads();
    const int t  = threadIdx.x;
    const int b0 = ((t + 257) * bits - 16) % (256 * bits);
    const int i0 = b0 >> 5;
    const int sh = b0 & 31;
    const uint32_t a = words[i0];
    const uint32_t b = words[(i0 + 1) % nw];
    const uint32_t code = (uint32_t) (((((uint64_t) a) << 32) | (uint64_t) b) >> (48 - sh)) & 0xffffu;
    const int lane = t >> 3;
    const int j    = t & 7;
    const int row  = 2 * (lane & 3) + (j & 1) + 8 * ((j >> 1) & 1);      // k within tile
    const int col  = 2 * (lane >> 3) + ((lane >> 2) & 1) + 8 * (j >> 2);  // n within tile
    const size_t K = (size_t) kt * 16;
    W[((size_t) ni * 16 + col) * K + (size_t) ki * 16 + row] = exl3_mul1_decode(code);
}

void ggml_cuda_exl3_reconstruct_f16(const ggml_tensor * src0, half * dst, cudaStream_t stream) {
    const int bits = ggml_exl3_bits(src0->type);
    GGML_ASSERT(bits != 0);
    GGML_ASSERT(src0->ne[0] % 16 == 0 && src0->ne[1] % 16 == 0 && src0->ne[2] == 1 && src0->ne[3] == 1);
    const int kt = (int) (src0->ne[0] / 16);
    const int nt = (int) (src0->ne[1] / 16);
    k_exl3_reconstruct_f16<<<kt * nt, 256, 0, stream>>>((const uint32_t *) src0->data, dst, kt, nt, bits);
}

// ---- fused glue: y = svh * H128( W . H128( suh * x ) )  (exllamav3 exl3.py forward, Hadamard block 128) ----
static __device__ __forceinline__ void exl3_store(float * p, float v) { *p = v; }
static __device__ __forceinline__ void exl3_store(half  * p, float v) { *p = __float2half_rn(v); }

// out[T][K] = scale * H128(suh * x)   (HAD)  |  scale * x   (!HAD);  x, out contiguous [T][K], K % 128 == 0
template <typename OUT, bool HAD>
static __global__ void k_exl3_glue_in(const float * __restrict__ x, const float * __restrict__ suh, OUT * __restrict__ out,
                                      const int K, const size_t n_chunks, const float scale) {
    const size_t c = (size_t) blockIdx.x * 4 + (threadIdx.x >> 5);
    if (c >= n_chunks) {
        return;
    }
    const int lane = threadIdx.x & 31;
    const size_t base = c * 128;
    const int kc = (int) (base % (size_t) K);
    float v[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        v[j] = x[base + j * 32 + lane];
        if (HAD) {
            v[j] *= suh[kc + j * 32 + lane];
        }
    }
    float s = scale;
    if (HAD) {
        exl3_wht128(v);
        s *= EXL3_WHT128_SCALE;
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        exl3_store(out + base + j * 32 + lane, v[j] * s);
    }
}

// sum the split-K partials of one 128-chunk with four rows in flight (the serial chain was latency-bound at width > 1);
// summation order is fixed => deterministic. Shared by glue_out and the FFN bridge so both compile the same sums.
static __device__ __forceinline__ void exl3_sum_partials(const float * __restrict__ part, const size_t base, const int lane,
                                                         const int ksplit, const size_t ks_stride, float (&v)[4]) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        v[j] = 0.0f;
    }
    int ks = 0;
    for (; ks + 4 <= ksplit; ks += 4) {
        const float * p = part + (size_t) ks * ks_stride + base + lane;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float a0 = p[j * 32];
            const float a1 = p[ks_stride + j * 32];
            const float a2 = p[2 * ks_stride + j * 32];
            const float a3 = p[3 * ks_stride + j * 32];
            v[j] += (a0 + a1) + (a2 + a3);
        }
    }
    for (; ks < ksplit; ++ks) {
        const float * p = part + (size_t) ks * ks_stride + base + lane;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            v[j] += p[j * 32];
        }
    }
}

// y[T][N] = scale * svh * H128( sum_ks part[ks][T][N] )   (HAD)  |  scale * sum_ks part   (!HAD);  N % 128 == 0
// [#136] RES: y = (that value) + res[T][N], the consumer's residual ADD folded in. The product is rounded first and the
// add is __fadd_rn (never contracted into an FMA), so y is bit-identical to glue_out followed by the ADD node (a + b is
// exact-commutative, so either ADD operand order matches). res may alias y exactly (each element is read by the thread
// that writes it).
template <bool HAD, bool RES = false>
static __global__ void k_exl3_glue_out(const float * __restrict__ part, const float * __restrict__ svh, float * y,
                                       const int N, const size_t n_chunks, const int ksplit, const size_t ks_stride, const float scale,
                                       const float * res = nullptr) {
    const size_t c = (size_t) blockIdx.x * 4 + (threadIdx.x >> 5);
    if (c >= n_chunks) {
        return;
    }
    const int lane = threadIdx.x & 31;
    const size_t base = c * 128;
    const int nc = (int) (base % (size_t) N);
    float v[4];
    exl3_sum_partials(part, base, lane, ksplit, ks_stride, v);
    float s = scale;
    if (HAD) {
        exl3_wht128(v);
        s *= EXL3_WHT128_SCALE;
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float m = HAD ? svh[nc + j * 32 + lane] : 1.0f;
        if (RES) {
            const float p = v[j] * s * m;
            y[base + j * 32 + lane] = __fadd_rn(p, res[base + j * 32 + lane]);
        } else {
            y[base + j * 32 + lane] = v[j] * s * m;
        }
    }
}

// [FIT12 overhead] glue_out of a single partial (ksplit == 1) in place: y[T][N] = scale * svh * H128(y). Each lane reads
// and writes only its own four elements of its warp's 128-chunk, so there is no cross-thread hazard, and the float
// expression is the one k_exl3_glue_out evaluates for ksplit == 1 (including the 0.0f + a of the partial sum), so the
// result is bit-identical to the out-of-place call. Saves the T x N f32 partial buffer.
static __global__ void k_exl3_glue_out_inplace(float * y, const float * __restrict__ svh, const int N, const size_t n_chunks,
                                               const float scale) {
    const size_t c = (size_t) blockIdx.x * 4 + (threadIdx.x >> 5);
    if (c >= n_chunks) {
        return;
    }
    const int lane = threadIdx.x & 31;
    const size_t base = c * 128;
    const int nc = (int) (base % (size_t) N);
    float v[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        v[j] = 0.0f;
        v[j] += y[base + j * 32 + lane];
    }
    exl3_wht128(v);
    const float s = scale * EXL3_WHT128_SCALE;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        y[base + j * 32 + lane] = v[j] * s * svh[nc + j * 32 + lane];
    }
}

void ggml_cuda_exl3_glue_out_inplace(float * y, const float * svh, const int N, const int64_t T, const float scale, cudaStream_t stream) {
    GGML_ASSERT(svh != nullptr && N % 128 == 0);
    const size_t n_chunks = (size_t) T * N / 128;
    const int nb = (int) ((n_chunks + 3) / 4);
    k_exl3_glue_out_inplace<<<nb, 128, 0, stream>>>(y, svh, N, n_chunks, scale);
}

// y[i] = scale * sum_ks part[ks][i] over the flat [T][N], one thread per element: the no-svh glue_out when N % 128 != 0
// (N % 16 only). Same summation order as exl3_sum_partials, so the result matches the 128-chunk kernel bit for bit.
static __global__ void k_exl3_glue_out_flat(const float * __restrict__ part, float * __restrict__ y, const size_t n,
                                            const int ksplit, const size_t ks_stride, const float scale) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    const float * p = part + i;
    float v = 0.0f;
    int ks = 0;
    for (; ks + 4 <= ksplit; ks += 4) {
        const float a0 = p[(size_t) ks * ks_stride];
        const float a1 = p[(size_t) (ks + 1) * ks_stride];
        const float a2 = p[(size_t) (ks + 2) * ks_stride];
        const float a3 = p[(size_t) (ks + 3) * ks_stride];
        v += (a0 + a1) + (a2 + a3);
    }
    for (; ks < ksplit; ++ks) {
        v += p[(size_t) ks * ks_stride];
    }
    y[i] = v * scale;
}

template <typename OUT>
static void exl3_glue_in(const float * x, const float * suh, OUT * out, const int K, const int64_t T, const float scale, cudaStream_t stream) {
    GGML_ASSERT(K % 128 == 0);
    const size_t n_chunks = (size_t) T * K / 128;
    const int nb = (int) ((n_chunks + 3) / 4);
    if (suh) {
        k_exl3_glue_in<OUT, true ><<<nb, 128, 0, stream>>>(x, suh, out, K, n_chunks, scale);
    } else {
        k_exl3_glue_in<OUT, false><<<nb, 128, 0, stream>>>(x, suh, out, K, n_chunks, scale);
    }
}

void ggml_cuda_exl3_glue_in_f16(const float * x, const float * suh, half * out, const int K, const int64_t T, const float scale, cudaStream_t stream) {
    exl3_glue_in<half>(x, suh, out, K, T, scale, stream);
}

void ggml_cuda_exl3_glue_out_res(const float * part, const float * svh, const float * res, float * y, const int N, const int64_t T,
                                 const int ksplit, cudaStream_t stream) {
    GGML_ASSERT(svh != nullptr && res != nullptr && N % 128 == 0);
    const size_t ks_stride = (size_t) T * N;
    const size_t n_chunks  = (size_t) T * N / 128;
    const int nb = (int) ((n_chunks + 3) / 4);
    k_exl3_glue_out<true, true><<<nb, 128, 0, stream>>>(part, svh, y, N, n_chunks, ksplit, ks_stride, 1.0f, res);
}

void ggml_cuda_exl3_glue_out(const float * part, const float * svh, float * y, const int N, const int64_t T, const int ksplit, const float scale, cudaStream_t stream) {
    const size_t ks_stride = (size_t) T * N;
    if (svh == nullptr && N % 128 != 0) {   // no Hadamard: plain per-element split-K sum
        const int nb = (int) ((ks_stride + 255) / 256);
        k_exl3_glue_out_flat<<<nb, 256, 0, stream>>>(part, y, ks_stride, ksplit, ks_stride, scale);
        return;
    }
    GGML_ASSERT(N % 128 == 0);
    const size_t n_chunks = (size_t) T * N / 128;
    const int nb = (int) ((n_chunks + 3) / 4);
    if (svh) {
        k_exl3_glue_out<true ><<<nb, 128, 0, stream>>>(part, svh, y, N, n_chunks, ksplit, ks_stride, scale);
    } else {
        k_exl3_glue_out<false><<<nb, 128, 0, stream>>>(part, svh, y, N, n_chunks, ksplit, ks_stride, scale);
    }
}

// [#74] EXL3 FFN light bridge. For one 128-chunk of the [T][N] FFN activation (one warp):
//   g = svh_gate * H128(sum part_gate), u = svh_up * H128(sum part_up)        (glue_out of both projections)
//   h = silu(g) * u                                                           (ggml SWIGLU split, our SiLU)
//   out = x_scale * H128(suh_down * h) as fp16                                (glue_in of the down projection)
// All three Hadamards are 128-block local and the down projection's K is the FFN width, so a chunk never leaves its
// warp. Each step is the same float expression, in the same order, as the unfused kernels (glue_out -> f32 tensor ->
// unary_gated_op_kernel -> f32 tensor -> glue_in), so the prepared fp16 input matches the unfused one.
// [#136] ldp: row pitch of the partials (N for separate gate/up projections; 2N for the fused [gate | up] projection
// of a --fuse GGUF, whose part_g/part_u/svh_g/svh_u then point at the two column halves). Same sums, same order.
static __global__ void k_exl3_ffn_bridge(const float * __restrict__ part_g, const int ksplit_g, const float * __restrict__ svh_g,
                                         const float * __restrict__ part_u, const int ksplit_u, const float * __restrict__ svh_u,
                                         const float * __restrict__ suh_d, half * __restrict__ out,
                                         const int N, const size_t n_chunks, const size_t ks_stride, const float x_scale,
                                         const int ldp) {
    const size_t c = (size_t) blockIdx.x * 4 + (threadIdx.x >> 5);
    if (c >= n_chunks) {
        return;
    }
    const int lane = threadIdx.x & 31;
    const size_t base = c * 128;
    const int nc = (int) (base % (size_t) N);
    const size_t base_p = (base / (size_t) N) * (size_t) ldp + (size_t) nc;   // == base when ldp == N

    float g[4];
    float u[4];
    exl3_sum_partials(part_g, base_p, lane, ksplit_g, ks_stride, g);
    exl3_sum_partials(part_u, base_p, lane, ksplit_u, ks_stride, u);
    exl3_wht128(g);
    exl3_wht128(u);
    float so = 1.0f;   // glue_out scale
    so *= EXL3_WHT128_SCALE;
    float h[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float gj = g[j] * so * svh_g[nc + j * 32 + lane];
        const float uj = u[j] * so * svh_u[nc + j * 32 + lane];
        h[j] = ggml_cuda_op_silu_single(gj) * uj;
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        h[j] *= suh_d[nc + j * 32 + lane];
    }
    exl3_wht128(h);
    float si = x_scale;
    si *= EXL3_WHT128_SCALE;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        exl3_store(out + base + j * 32 + lane, h[j] * si);
    }
}

void ggml_cuda_exl3_ffn_bridge_f16(const float * part_gate, const int ksplit_gate, const float * svh_gate,
                                   const float * part_up, const int ksplit_up, const float * svh_up,
                                   const float * suh_down, half * out, const int N, const int64_t T, const float x_scale,
                                   cudaStream_t stream, const int ldp) {
    GGML_ASSERT(N % 128 == 0);
    const int    ld        = ldp > 0 ? ldp : N;
    const size_t n_chunks  = (size_t) T * N / 128;
    const size_t ks_stride = (size_t) T * ld;
    const int nb = (int) ((n_chunks + 3) / 4);
    k_exl3_ffn_bridge<<<nb, 128, 0, stream>>>(part_gate, ksplit_gate, svh_gate, part_up, ksplit_up, svh_up, suh_down, out,
                                              N, n_chunks, ks_stride, x_scale, ld);
}

// [#136] RMS_NORM -> MUL(gamma) with the glue_in of the EXL3 consumer folded in: one block per row writes the f32
// normed row (dst, kept: other consumers may read it) and xh = x_scale * H128(suh * dst) in fp16. The reduction is
// rms_norm_f32<block_size, true>'s (same loop, same block_reduce, same block size rule), the row value is the same
// scale * x * gamma expression, and the glue is k_exl3_glue_in's, so both outputs are bit-identical to the fused
// RMS_NORM/MUL kernel followed by glue_in. Contiguous rows, gamma one row of ncols, ncols % 128 == 0.
template <int block_size>
static __global__ void k_exl3_rms_norm_mul_glue(const float * x, const float * __restrict__ gamma,
                                                float * dst, const float * __restrict__ suh, half * __restrict__ xh,
                                                const int ncols, const float eps, const float x_scale) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    x   += (size_t) row * ncols;
    dst += (size_t) row * ncols;
    xh  += (size_t) row * ncols;

    float tmp = 0.0f;
    for (int col = tid; col < ncols; col += block_size) {
        const float xi = x[col];
        tmp += xi * xi;
    }
    extern __shared__ float s_sum[];
    tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum);

    const float mean  = tmp / ncols;
    const float scale = rsqrtf(mean + eps);

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n_ch = ncols / 128;
    for (int c = warp; c < n_ch; c += block_size / 32) {
        float v[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int col = c * 128 + j * 32 + lane;
            v[j] = scale * x[col] * gamma[col];
            dst[col] = v[j];
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            v[j] *= suh[c * 128 + j * 32 + lane];
        }
        float s = x_scale;
        exl3_wht128(v);
        s *= EXL3_WHT128_SCALE;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            xh[c * 128 + j * 32 + lane] = __float2half_rn(v[j] * s);
        }
    }
}

void ggml_cuda_exl3_rms_norm_mul_glue(const float * x, const float * gamma, float * dst, const float * suh, half * xh,
                                      const int ncols, const int nrows, const float eps, const float x_scale, cudaStream_t stream) {
    GGML_ASSERT(ncols % 128 == 0);
    if (ncols < 1024) {
        k_exl3_rms_norm_mul_glue<256><<<nrows, 256, 32 * sizeof(float), stream>>>(x, gamma, dst, suh, xh, ncols, eps, x_scale);
    } else {
        k_exl3_rms_norm_mul_glue<1024><<<nrows, 1024, 32 * sizeof(float), stream>>>(x, gamma, dst, suh, xh, ncols, eps, x_scale);
    }
}

void ggml_cuda_mul_mat_exl3(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    GGML_ASSERT(ggml_exl3_bits(src0->type) != 0);
    GGML_ASSERT(src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32);
    GGML_ASSERT(ggml_is_contiguous(src1) && ggml_is_contiguous(dst));
    GGML_ASSERT(src0->ne[2] == 1 && src0->ne[3] == 1);

    const int64_t K = src0->ne[0];
    const int64_t N = src0->ne[1];
    GGML_ASSERT(src1->ne[0] == K && dst->ne[0] == N);
    const int64_t T = src1->ne[1] * src1->ne[2] * src1->ne[3];   // all activation columns (src0 is 2-D, broadcast)

    // fused glue (llama build_lora_mm): src[2] = suh [K], src[3] = svh [N]; absent -> codebook values only
    const ggml_tensor * suh_t = dst->src[2];
    const ggml_tensor * svh_t = dst->src[3];
    const float * suh = nullptr;
    const float * svh = nullptr;
    if (suh_t != nullptr) {
        GGML_ASSERT(svh_t != nullptr && suh_t->type == GGML_TYPE_F32 && svh_t->type == GGML_TYPE_F32);
        GGML_ASSERT(suh_t->ne[0] == K && svh_t->ne[0] == N && K % 128 == 0 && N % 128 == 0);
        GGML_ASSERT(ggml_is_contiguous(suh_t) && ggml_is_contiguous(svh_t));
        suh = (const float *) suh_t->data;
        svh = (const float *) svh_t->data;
    }

    if (ggml_cuda_exl3_gemv_supported(T)) {
        ggml_cuda_exl3_gemv(ctx, src0, src1, dst, T, suh, svh);
        return;
    }
    if (ggml_cuda_exl3_gemm_supported(src0, T)) {
        ggml_cuda_exl3_gemm(ctx, src0, src1, dst, T, suh, svh);
        return;
    }
    ggml_cuda_path_log("exl3-cublas", src0, T);   // KLM-TYPECOV (GGML_CUDA_PATH_LOG=1): f16 reconstruct + cuBLAS GemmEx

    const int id = ggml_cuda_get_device();
    cudaStream_t stream = ctx.stream();

    ggml_cuda_pool_alloc<half> w_f16(ctx.pool(id), K * N);
    ggml_cuda_exl3_reconstruct_f16(src0, w_f16.get(), stream);

    ggml_cuda_pool_alloc<half> x_f16(ctx.pool(id), K * T);
    ggml_cuda_exl3_glue_in_f16((const float *) src1->data, suh, x_f16.get(), (int) K, T, 1.0f, stream);

    ggml_cuda_pool_alloc<float> y_raw(ctx.pool(id));
    float * y = (float *) dst->data;
    if (svh != nullptr) {
        y = y_raw.alloc(N * T);
    }

    // y[N x T] = W[N x K] . X[K x T]  (fp16 inputs, fp32 accumulate/output)
    const float alpha = 1.0f;
    const float beta  = 0.0f;
    CUBLAS_CHECK(cublasSetStream(ctx.cublas_handle(), stream));
    CUBLAS_CHECK(
        cublasGemmEx(ctx.cublas_handle(), CUBLAS_OP_T, CUBLAS_OP_N,
                (int) N, (int) T, (int) K,
                &alpha, w_f16.get(), CUDA_R_16F, (int) K,
                        x_f16.get(), CUDA_R_16F, (int) K,
                &beta,  y, CUDA_R_32F, (int) N,
                CUBLAS_COMPUTE_32F,
                CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    if (svh != nullptr) {
        ggml_cuda_exl3_glue_out(y, svh, (float *) dst->data, (int) N, T, 1, 1.0f, stream);
    }
}
