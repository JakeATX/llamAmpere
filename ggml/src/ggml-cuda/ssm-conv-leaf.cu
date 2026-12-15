#include "ssm-conv-leaf.cuh"
#include "unary.cuh"

// TREELITE-b leaf-row short conv kernels (see ssm-conv-leaf.cuh). Chain rows use the products and order of the chain
// kernels in ssm-conv.cu (sumf = 0, += x[i + j] * w[j] for j = 0..3, += bias, SILU / epilogue); the leaf row uses the
// parent's window x[leaf_p1 .. leaf_p1 + 2] for taps 0..2 and the leaf column for tap 3, in the same order, so it is
// bit-equal to the last row of the chain [0..parent, leaf].

// unfused: ssm_conv_f32's thread layout (one thread per channel, blockIdx.x = sequence, blockIdx.y = 128-channel block)
template <bool apply_silu>
static __global__ void ssm_conv_leaf_f32(const float * src0_ptr, const float * src1_ptr, const float * bias_ptr,
                                         const int src0_nb1, const int src0_nb2, const int src1_nb1,
                                         float * dst_ptr, const int dst_nb0, const int dst_nb1, const int dst_nb2,
                                         const int n_t, const int leaf_p1) {
    constexpr int d_conv = 4;
    constexpr int split  = 128;
    ggml_cuda_pdl_lc();
    const float * GGML_CUDA_RESTRICT src0 = src0_ptr;
    const float * GGML_CUDA_RESTRICT src1 = src1_ptr;
    const float * GGML_CUDA_RESTRICT bias = bias_ptr;
    float       * GGML_CUDA_RESTRICT dst  = dst_ptr;
    const int tid  = threadIdx.x;
    const int bidx = blockIdx.x;
    const int bidy = blockIdx.y;

    const float * x_block = (const float *) ((const char *) src0 + bidx * src0_nb2 + bidy * split * src0_nb1);
    const float * w_block = (const float *) ((const char *) src1 + bidy * split * src1_nb1);
    float *       y_block = (float *) ((char *) dst + bidx * dst_nb2 + bidy * split * dst_nb0);

    const int stride_x = src0_nb1 / sizeof(float);
    const int stride_w = src1_nb1 / sizeof(float);
    const int stride_y = dst_nb1 / sizeof(float);

    ggml_cuda_pdl_sync();
    float w[d_conv];
#pragma unroll
    for (int j = 0; j < d_conv; j++) {
        w[j] = w_block[tid * stride_w + j];
    }
    const float b = bias != nullptr ? bias[bidy * split + tid] : 0.0f;
    const float * xr = x_block + tid * stride_x;

    for (int i = 0; i < n_t; i++) {
        float sumf = 0.0f;
        if (i == n_t - 1) {
#pragma unroll
            for (int j = 0; j < d_conv - 1; j++) {
                sumf += xr[leaf_p1 + j] * w[j];
            }
            sumf += xr[n_t - 1 + d_conv - 1] * w[d_conv - 1];
        } else {
#pragma unroll
            for (int j = 0; j < d_conv; j++) {
                sumf += xr[i + j] * w[j];
            }
        }
        sumf += b;
        y_block[i * stride_y + tid] = apply_silu ? ggml_cuda_op_silu_single(sumf) : sumf;
    }
}

// ring: ssm_conv_ring_f32<apply_silu, 4, n_t, epi> with the leaf row
template <bool apply_silu, int n_t, bool epi>
static __global__ void ssm_conv_ring_leaf_f32(const ggml_cuda_conv_ring_args args, const float * __restrict__ w_ptr,
                                              const int w_nb1, const float * __restrict__ bias,
                                              float * __restrict__ dst, const int dst_nb1, const int dst_nb2,
                                              const float epi_scale, const float epi_bias, const float * epi_res,
                                              const int leaf_p1) {
    static_assert(n_t >= 2, "leaf row needs a parent row");
    ggml_cuda_pdl_lc();
    constexpr int d_conv = 4;
    constexpr int n_keep = d_conv - 1;
    constexpr int n_col  = n_keep + n_t;

    const int     tid = threadIdx.x;
    const int     s   = blockIdx.x;
    const int64_t c   = (int64_t) blockIdx.y * blockDim.x + tid;

    float x[n_col];
    float w[d_conv];

    ggml_cuda_pdl_sync();
    const float * xs = (const float *) ((const char *) args.state + s * args.state_nb2 + c * args.state_nb1);
#pragma unroll
    for (int j = 0; j < n_keep; ++j) {
        x[j] = xs[j];
    }
    const char * xn = (const char *) args.x + s * args.x_nb2 + c * args.x_nb1;
#pragma unroll
    for (int i = 0; i < n_t; ++i) {
        x[n_keep + i] = *(const float *) (xn + i * args.x_nb0);
    }
    const int stride_w = w_nb1 / sizeof(float);
    if (stride_w == 4 && (((uintptr_t) w_ptr) & 15) == 0) {
        const float4 wv = *reinterpret_cast<const float4 *>(w_ptr + c * 4);
        w[0] = wv.x; w[1] = wv.y; w[2] = wv.z; w[3] = wv.w;
    } else {
#pragma unroll
        for (int j = 0; j < d_conv; ++j) {
            w[j] = w_ptr[c * stride_w + j];
        }
    }
    const float b = bias != nullptr ? bias[c] : 0.0f;

    // windows in graph order (a later window wins a shared address); s_idx through an unrolled compare
#pragma unroll
    for (int k = 0; k < GGML_CUDA_CONV_RING_MAX_WIN; ++k) {
        if (k < args.n_win) {
            const ggml_cuda_conv_ring_window & win = args.win[k];
            const int64_t row = win.rows != nullptr ? (int64_t) win.rows[s] : (int64_t) s;
            float * out = win.dst + row * win.row_stride + c * n_keep;
#pragma unroll
            for (int q = 0; q <= n_t; ++q) {
                if (q == win.s_idx) {
#pragma unroll
                    for (int j = 0; j < n_keep; ++j) {
                        out[j] = x[q + j];
                    }
                }
            }
        }
    }

    // the parent's window, selected through an unrolled compare so x stays in registers
    float lx[n_keep];
#pragma unroll
    for (int j = 0; j < n_keep; ++j) {
        lx[j] = 0.0f;
    }
#pragma unroll
    for (int q = 1; q < n_t; ++q) {
        if (q == leaf_p1) {
#pragma unroll
            for (int j = 0; j < n_keep; ++j) {
                lx[j] = x[q + j];
            }
        }
    }

    float * y = (float *) ((char *) dst + s * dst_nb2) + c;
    const int stride_y = dst_nb1 / sizeof(float);
#pragma unroll
    for (int i = 0; i < n_t; i++) {
        float sumf = 0.0f;
        if (i == n_t - 1) {
#pragma unroll
            for (int j = 0; j < n_keep; ++j) {
                sumf = __fmaf_rn(lx[j], w[j], sumf);
            }
            sumf = __fmaf_rn(x[n_keep + n_t - 1], w[n_keep], sumf);
        } else {
#pragma unroll
            for (int j = 0; j < d_conv; j++) {
                sumf = __fmaf_rn(x[i + j], w[j], sumf);
            }
        }
        sumf += b;
        float v = apply_silu ? ggml_cuda_op_silu_single(sumf) : sumf;
        if constexpr (epi) {
            v = __fadd_rn(x[n_keep + i], v);
            v = __fmaf_rn(epi_scale, v, epi_bias);
            if (epi_res != nullptr) {
                v = epi_res[c + i * stride_y] + v; // the residual ADD(res, scaled) of the next graph node
            }
        }
        y[i * stride_y] = v;
    }
}

void ggml_cuda_ssm_conv_leaf_f32(bool apply_silu, const float * src0, const float * src1, const float * bias,
        int src0_nb1, int src0_nb2, int src1_nb1, float * dst, int dst_nb0, int dst_nb1, int dst_nb2,
        int64_t nr, int64_t n_t, int64_t n_s, int leaf_p1, cudaStream_t stream) {
    const int threads = 128;
    GGML_ASSERT(nr % threads == 0);
    GGML_ASSERT(n_t >= 2 && n_t <= 32 && n_s >= 1 && leaf_p1 >= 1 && leaf_p1 < n_t);
    const dim3 blocks(n_s, nr / threads, 1);
    const ggml_cuda_kernel_launch_params lp(blocks, threads, 0, stream);
    if (apply_silu) {
        ggml_cuda_kernel_launch(ssm_conv_leaf_f32<true>, lp, src0, src1, bias, src0_nb1, src0_nb2, src1_nb1,
                                dst, dst_nb0, dst_nb1, dst_nb2, (int) n_t, leaf_p1);
    } else {
        ggml_cuda_kernel_launch(ssm_conv_leaf_f32<false>, lp, src0, src1, bias, src0_nb1, src0_nb2, src1_nb1,
                                dst, dst_nb0, dst_nb1, dst_nb2, (int) n_t, leaf_p1);
    }
}

template <bool apply_silu, bool epi>
static void ssm_conv_ring_leaf_launch(const ggml_cuda_conv_ring_args & args, const float * w, int w_nb1, const float * bias,
        float * dst, int dst_nb1, int dst_nb2, int64_t n_t, const ggml_cuda_kernel_launch_params & lp,
        float epi_scale, float epi_bias, const float * epi_res, int leaf_p1) {
    auto launch = [&](auto NT) {
        constexpr int kNT = decltype(NT)::value;
        ggml_cuda_kernel_launch(ssm_conv_ring_leaf_f32<apply_silu, kNT, epi>, lp, args, w, w_nb1, bias,
                                dst, dst_nb1, dst_nb2, epi_scale, epi_bias, epi_res, leaf_p1);
    };
    static_assert(GGML_CUDA_CONV_RING_MAX_T == 8, "extend the n_t switch");
    switch (n_t) {
        case 2: launch(std::integral_constant<int, 2>{}); break;
        case 3: launch(std::integral_constant<int, 3>{}); break;
        case 4: launch(std::integral_constant<int, 4>{}); break;
        case 5: launch(std::integral_constant<int, 5>{}); break;
        case 6: launch(std::integral_constant<int, 6>{}); break;
        case 7: launch(std::integral_constant<int, 7>{}); break;
        case 8: launch(std::integral_constant<int, 8>{}); break;
        default: GGML_ABORT("conv ring leaf: n_t %lld outside 2..%d", (long long) n_t, GGML_CUDA_CONV_RING_MAX_T);
    }
}

void ggml_cuda_ssm_conv_ring_leaf_f32(bool apply_silu, bool epi, const ggml_cuda_conv_ring_args & args,
        const float * w, int w_nb1, const float * bias, float * dst, int dst_nb1, int dst_nb2,
        int64_t nr, int64_t n_t, int64_t n_s, float epi_scale, float epi_bias, const float * epi_res,
        int leaf_p1, cudaStream_t stream) {
    const int threads = 128;
    GGML_ASSERT(nr % threads == 0);
    GGML_ASSERT(n_t >= 2 && n_t <= GGML_CUDA_CONV_RING_MAX_T && n_s == 1 && leaf_p1 >= 1 && leaf_p1 < n_t);
    GGML_ASSERT(!(apply_silu && epi)); // the ring epilogue call has no SILU
    const dim3 blocks(n_s, nr / threads, 1);
    const ggml_cuda_kernel_launch_params lp(blocks, threads, 0, stream);
    if (epi) {
        ssm_conv_ring_leaf_launch<false, true>(args, w, w_nb1, bias, dst, dst_nb1, dst_nb2, n_t, lp, epi_scale, epi_bias, epi_res, leaf_p1);
    } else if (apply_silu) {
        ssm_conv_ring_leaf_launch<true, false>(args, w, w_nb1, bias, dst, dst_nb1, dst_nb2, n_t, lp, 1.0f, 0.0f, nullptr, leaf_p1);
    } else {
        ssm_conv_ring_leaf_launch<false, false>(args, w, w_nb1, bias, dst, dst_nb1, dst_nb2, n_t, lp, 1.0f, 0.0f, nullptr, leaf_p1);
    }
}
