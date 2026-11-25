#include "common.cuh"
#include "ssm-conv.cuh"
#include "unary.cuh"

// A block owns one complete 128-channel Q/K head (or one V segment).
// Each channel keeps its history in registers and publishes the same snapshots
// as the ordinary ring convolution. Only Q/K segments need a block reduction.
template <int NT>
static __global__ void ssm_conv_norm_f32(
        ggml_cuda_conv_ring_args args, const float * weights, float * mixed,
        float * q, float * k, int channels, int heads, float eps, float factor) {
    ggml_cuda_pdl_sync();
    const int lane = threadIdx.x;
    const int seq = blockIdx.x;
    const int segment = blockIdx.y;
    const int channel = segment*128 + lane;
    float x[3 + NT];
    float w[4];
    const auto * state = (const float *) ((const char *) args.state +
            seq*args.state_nb2 + channel*args.state_nb1);
#pragma unroll
    for (int j = 0; j < 3; ++j) { x[j] = state[j]; }
    const char * input = (const char *) args.x + seq*args.x_nb2 + channel*args.x_nb1;
#pragma unroll
    for (int t = 0; t < NT; ++t) { x[3 + t] = *(const float *) (input + t*args.x_nb0); }
#pragma unroll
    for (int j = 0; j < 4; ++j) { w[j] = weights[channel*4 + j]; }

    // Preserve graph order, including an in-place update of the source plane.
    for (int j = 0; j < args.n_win; ++j) {
        const auto & win = args.win[j];
        const int64_t row = win.rows ? win.rows[seq] : seq;
        float * out = win.dst + row*win.row_stride + channel*3;
#pragma unroll
        for (int offset = 0; offset <= NT; ++offset) {
            if (offset == win.s_idx) {
#pragma unroll
                for (int a = 0; a < 3; ++a) { out[a] = x[offset + a]; }
            }
        }
    }

    __shared__ float partial[32];
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        float value = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) { value += x[t + j]*w[j]; }
        value += 0.0f; // same bias-free convolution expression as the ring path
        value = ggml_cuda_op_silu_single(value);
        mixed[((int64_t) seq*NT + t)*channels + channel] = value;
        if (segment < 2*heads) {
            // Match RMS_NORM followed by SCALE, retaining its epsilon and
            // two multiplies instead of replacing them by a combined L2 scale.
            const float sum = block_reduce<block_reduce_method::SUM, 128>(value*value, partial);
            const float mean = sum/128.0f;
            const float norm = rsqrtf(mean + eps);
            float * out = segment < heads ? q : k;
            out[(((int64_t) seq*NT + t)*heads + segment%heads)*128 + lane] = factor*(norm*value);
            __syncthreads(); // every warp must finish reading partial before reuse
        }
    }
    ggml_cuda_pdl_lc();
}

bool ggml_cuda_op_ssm_conv_norm(ggml_backend_cuda_context & ctx, ggml_tensor * conv,
        ggml_tensor * mixed, ggml_tensor * q, ggml_tensor * k, float eps) {
    if (ggml_get_op_params_i32(conv, 0) != 0) {
        return false;
    }
    for (auto & entry : ctx.conv_rings) {
        if (entry.conv != conv) { continue; }
        const ggml_cuda_kernel_launch_params params(
                dim3(conv->ne[2], conv->ne[0]/128), dim3(128), 0, ctx.stream());
        auto launch = [&](auto width) {
            constexpr int nt = decltype(width)::value;
            ggml_cuda_kernel_launch(ssm_conv_norm_f32<nt>, params, entry.args,
                    (const float *) conv->src[1]->data, (float *) mixed->data,
                    (float *) q->data, (float *) k->data, (int) conv->ne[0],
                    (int) q->ne[1], eps, 1.0f/sqrtf(128.0f));
        };
        switch (conv->ne[1]) {
            case 1: launch(std::integral_constant<int, 1>{}); break;
            case 2: launch(std::integral_constant<int, 2>{}); break;
            case 3: launch(std::integral_constant<int, 3>{}); break;
            case 4: launch(std::integral_constant<int, 4>{}); break;
            case 5: launch(std::integral_constant<int, 5>{}); break;
            case 6: launch(std::integral_constant<int, 6>{}); break;
            case 7: launch(std::integral_constant<int, 7>{}); break;
            case 8: launch(std::integral_constant<int, 8>{}); break;
            default: return false;
        }
        CUDA_CHECK(cudaGetLastError());
        entry.used = true;
        ctx.fusion_stats.conv_ring++;
        return true;
    }
    return false;
}

template <bool apply_silu, size_t split_d_inner, size_t d_conv>
static __global__ void ssm_conv_f32(const float * src0_ptr, const float * src1_ptr,
                                    const float * bias_ptr,
                                    const int src0_nb0, const int src0_nb1, const int src0_nb2, const int src1_nb1,
                                    float * dst_ptr, const int dst_nb0, const int dst_nb1, const int dst_nb2,
                                    const int64_t n_t, const int leaf_p1) {
    ggml_cuda_pdl_lc();
    const float * GGML_CUDA_RESTRICT src0 = src0_ptr;
    const float * GGML_CUDA_RESTRICT src1 = src1_ptr;
    const float * GGML_CUDA_RESTRICT bias = bias_ptr;
    float       * GGML_CUDA_RESTRICT dst  = dst_ptr;
    GGML_UNUSED(src0_nb0);
    const int tid  = threadIdx.x;
    const int bidx = blockIdx.x;
    const int bidy = blockIdx.y;

    const float * x_block = (const float *) ((const char *) src0 + bidx * src0_nb2 + bidy * split_d_inner * src0_nb1);
    const float * w_block = (const float *) ((const char *) src1 + bidy * split_d_inner * src1_nb1);
    float *       y_block = (float *) ((char *) dst + bidx * dst_nb2 + bidy * split_d_inner * dst_nb0);

    const int stride_x = src0_nb1 / sizeof(float);
    const int stride_w = src1_nb1 / sizeof(float);
    const int stride_y = dst_nb1 / sizeof(float);

    float x[d_conv] = { 0.0f };
    float w[d_conv] = { 0.0f };

    ggml_cuda_pdl_sync();
#pragma unroll
    for (size_t j = 0; j < d_conv; j++) {
        w[j] = w_block[tid * stride_w + j];
    }

    float b = bias != nullptr ? bias[bidy * split_d_inner + tid] : 0.0f;

    for (int64_t i = 0; i < n_t; i++) {
        if (leaf_p1 > 0 && i == n_t - 1) {
            float sumf = 0.0f;
#pragma unroll
            for (size_t j = 0; j < d_conv - 1; j++) {
                sumf += x_block[tid * stride_x + leaf_p1 + j] * w[j];
            }
            sumf += x_block[tid * stride_x + n_t - 1 + d_conv - 1] * w[d_conv - 1];
            sumf += b;
            y_block[i * stride_y + tid] = apply_silu ? ggml_cuda_op_silu_single(sumf) : sumf;
            continue;
        }
        float sumf = 0.0f;

        if (i == 0) {
            for (size_t j = 0; j < d_conv; j++) {
                x[j] = x_block[tid * stride_x + j];
            }
        } else {
            x[(i - 1) % d_conv] = x_block[tid * stride_x + i + d_conv - 1];
        }

#pragma unroll
        for (size_t j = 0; j < d_conv; j++) {
            sumf += x[(i + j) % d_conv] * w[j];
        }
        sumf += b;
        y_block[i * stride_y + tid] = apply_silu ? ggml_cuda_op_silu_single(sumf) : sumf;
    }
}

template <bool apply_silu, size_t split_d_inner, size_t d_conv, int64_t split_n_t>
static __global__ void ssm_conv_long_token_f32(const float * __restrict__ src0, const float * __restrict__ src1,
                                               const float * __restrict__ bias,
                                               const int src0_nb0, const int src0_nb1, const int src0_nb2,
                                               const int src1_nb1, float * __restrict__ dst, const int dst_nb0,
                                               const int dst_nb1, const int dst_nb2, const int64_t n_t) {
    const int tid  = threadIdx.x;
    const int bidx = blockIdx.x;
    const int bidy = blockIdx.y;
    const int bidz = blockIdx.z;

    const float * x_block = (const float *) ((const char *) src0 + bidx * src0_nb2 + bidy * split_d_inner * src0_nb1 +
                                             bidz * split_n_t * src0_nb0);
    const float * w_block = (const float *) ((const char *) src1 + bidy * split_d_inner * src1_nb1);
    float *       y_block =
        (float *) ((char *) dst + bidx * dst_nb2 + bidz * split_n_t * dst_nb1 + bidy * split_d_inner * dst_nb0);

    const int stride_x = src0_nb1 / sizeof(float);
    const int stride_w = src1_nb1 / sizeof(float);
    const int stride_y = dst_nb1 / sizeof(float);

    const int64_t local_n_t = min(split_n_t, n_t - bidz * split_n_t);
    const int     n_cols    = d_conv - 1 + split_n_t;

    extern __shared__ float smem[];

    constexpr int load_cols   = d_conv - 1 + split_n_t;
    constexpr int total_elems = split_d_inner * load_cols;
    int row = tid / load_cols;
    int col = tid % load_cols;
#pragma unroll
    for (int idx = 0; idx < total_elems; idx += split_d_inner) {
        if (row < (int)split_d_inner) {
            smem[row * n_cols + col] = x_block[row * stride_x + col];
        }

        col += split_d_inner;
        row += col / load_cols;
        col  = col % load_cols;
        if (idx >= total_elems - tid - split_d_inner) {
            break;
        }
    }
    __syncthreads();

    // Load weights into registers (done once, small)
    float w[d_conv] = { 0.0f };
#pragma unroll
    for (size_t j = 0; j < d_conv; j++) {
        w[j] = w_block[tid * stride_w + j];
    }

    float b = bias != nullptr ? bias[bidy * split_d_inner + tid] : 0.0f;

    // Compute from shared memory
    for (int64_t i = 0; i < local_n_t; i++) {
        float sumf = 0.0f;
#pragma unroll
        for (size_t j = 0; j < d_conv; j++) {
            sumf += smem[tid * n_cols + i + j] * w[j];
        }
        sumf += b;
        y_block[i * stride_y + tid] = apply_silu ? ggml_cuda_op_silu_single(sumf) : sumf;
    }
}

template <bool apply_silu>
static void ssm_conv_f32_cuda(const float * src0, const float * src1, const float * bias, const int src0_nb0, const int src0_nb1,
                              const int src0_nb2, const int src1_nb1, float * dst, const int dst_nb0, const int dst_nb1,
                              const int dst_nb2, const int64_t nc, const int64_t nr, const int64_t n_t,
                              const int64_t n_s, cudaStream_t stream, const int leaf_p1 = 0) {
    const int threads = 128;
    GGML_ASSERT(nr % threads == 0);
    GGML_ASSERT(leaf_p1 == 0 || (n_t >= 2 && n_t <= 32 && n_s == 1 && leaf_p1 >= 1 && leaf_p1 < n_t));

    auto launch_kernel = [&](auto NC) {
        constexpr int kNC = decltype(NC)::value;
        if (n_t <= 32) {
            const dim3 blocks(n_s, (nr + threads - 1) / threads, 1);
            const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(blocks, threads, 0, stream);
            ggml_cuda_kernel_launch(ssm_conv_f32<apply_silu, threads, kNC>, launch_params, src0, src1, bias, src0_nb0, src0_nb1,
                                                                        src0_nb2, src1_nb1, dst, dst_nb0, dst_nb1, dst_nb2, n_t, leaf_p1);
        } else {
            const int64_t split_n_t = 32;
            dim3          blocks(n_s, (nr + threads - 1) / threads, (n_t + split_n_t - 1) / split_n_t);
            const size_t  smem_size = threads * (kNC - 1 + split_n_t) * sizeof(float);
            ssm_conv_long_token_f32<apply_silu, threads, kNC, split_n_t><<<blocks, threads, smem_size, stream>>>(
                src0, src1, bias, src0_nb0, src0_nb1, src0_nb2, src1_nb1, dst, dst_nb0, dst_nb1, dst_nb2, n_t);
        }
    };

    switch (nc) {
        case 3:  launch_kernel(std::integral_constant<int, 3 >{}); break;
        case 4:  launch_kernel(std::integral_constant<int, 4 >{}); break;
        case 5:  launch_kernel(std::integral_constant<int, 5 >{}); break;
        case 7:  launch_kernel(std::integral_constant<int, 7 >{}); break;
        case 9:  launch_kernel(std::integral_constant<int, 9 >{}); break;
        case 10: launch_kernel(std::integral_constant<int, 10>{}); break;  // qwen4exp PLE: 4 taps, dilation 3
        case 15: launch_kernel(std::integral_constant<int, 15>{}); break;
        default: GGML_ABORT("Only support kernel sizes 3, 4, 5, 7, 9, 10, 15 right now.");
    }
}

// [#110 SF fold 2] ssm_conv_f32 with the conv input read from the two CONCAT operands instead of the CONCAT
// result, plus the conv-state snapshot windows the CPY / CONT+SET_ROWS nodes would have copied out of it. The
// conv arithmetic is ssm_conv_f32's, term for term (same products, same order, same bias add and SILU), so the
// output bytes match; the windows are bit copies. Each thread owns one channel of one sequence: it reads every
// value it needs before it writes anything, and it is the only writer of that channel's window columns.
// [INKGLUE] epi: the Inkling short-conv epilogue SCALE(ADD(x, conv)) on the same registers (x = the new row the conv
// already read): v = (x + y), then scale*v + bias, the expressions of binbcast ADD and scale_f32
template <bool apply_silu, int d_conv, int n_t, bool epi = false>
static __global__ void ssm_conv_ring_f32(const ggml_cuda_conv_ring_args args, const float * __restrict__ w_ptr,
                                         const int w_nb1, const float * __restrict__ bias,
                                         float * __restrict__ dst, const int dst_nb1, const int dst_nb2,
                                         const float epi_scale, const float epi_bias, const float * epi_res,
                                         const int leaf_p1) {
    ggml_cuda_pdl_lc();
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
    if constexpr (d_conv == 4) {
        if (stride_w == 4 && (((uintptr_t) w_ptr) & 15) == 0) {
            const float4 wv = *reinterpret_cast<const float4 *>(w_ptr + c * 4);
            w[0] = wv.x; w[1] = wv.y; w[2] = wv.z; w[3] = wv.w;
        } else {
#pragma unroll
            for (int j = 0; j < d_conv; ++j) {
                w[j] = w_ptr[c * stride_w + j];
            }
        }
    } else {
#pragma unroll
        for (int j = 0; j < d_conv; ++j) {
            w[j] = w_ptr[c * stride_w + j];
        }
    }
    const float b = bias != nullptr ? bias[c] : 0.0f;

    // windows in graph order; s_idx picks the columns through an unrolled compare so x stays in registers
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

    float * y = (float *) ((char *) dst + s * dst_nb2) + c;
    const int stride_y = dst_nb1 / sizeof(float);
#pragma unroll
    for (int i = 0; i < n_t; i++) {
        float sumf = 0.0f;
        if constexpr (n_t >= 2) {
            if (i == n_t - 1 && leaf_p1 > 0) {
                // leaf row: unrolled select keeps x in registers (same product order as a chain)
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
#pragma unroll
                for (int j = 0; j < n_keep; ++j) {
                    sumf += lx[j] * w[j];
                }
                sumf += x[n_keep + n_t - 1] * w[n_keep];
            } else {
#pragma unroll
                for (int j = 0; j < d_conv; j++) {
                    sumf += x[i + j] * w[j];
                }
            }
        } else {
            GGML_UNUSED(leaf_p1);
#pragma unroll
            for (int j = 0; j < d_conv; j++) {
                sumf += x[i + j] * w[j];
            }
        }
        sumf += b;
        float v = apply_silu ? ggml_cuda_op_silu_single(sumf) : sumf;
        if constexpr (epi) {
            v = x[n_keep + i] + v;
            v = epi_scale * v + epi_bias;
            if (epi_res != nullptr) {
                v = epi_res[c + i * stride_y] + v; // the residual ADD(res, scaled) of the next graph node
            }
        }
        y[i * stride_y] = v;
    }
}

template <bool apply_silu, bool epi = false>
static void ssm_conv_ring_f32_cuda(const ggml_cuda_conv_ring_args & args, const float * w, const int w_nb1,
                                   const float * bias, float * dst, const int dst_nb1, const int dst_nb2,
                                   const int64_t nr, const int64_t n_t, const int64_t n_s, cudaStream_t stream,
                                   const float epi_scale = 1.0f, const float epi_bias = 0.0f, const float * epi_res = nullptr,
                                   const int leaf_p1 = 0) {
    const int threads = 128;
    GGML_ASSERT(nr % threads == 0);
    const dim3 blocks(n_s, nr / threads, 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(blocks, threads, 0, stream);

    auto launch = [&](auto NT) {
        constexpr int kNT = decltype(NT)::value;
        ggml_cuda_kernel_launch(ssm_conv_ring_f32<apply_silu, 4, kNT, epi>, launch_params, args, w, w_nb1, bias,
                                dst, dst_nb1, dst_nb2, epi_scale, epi_bias, epi_res, leaf_p1);
    };
    // the plan (ggml_cuda_conv_ring_match) only accepts d_conv 4 and 1 <= n_t <= GGML_CUDA_CONV_RING_MAX_T
    switch (n_t) {
        case 1: launch(std::integral_constant<int, 1>{}); break;
        case 2: launch(std::integral_constant<int, 2>{}); break;
        case 3: launch(std::integral_constant<int, 3>{}); break;
        case 4: launch(std::integral_constant<int, 4>{}); break;
        case 5: launch(std::integral_constant<int, 5>{}); break;
        case 6: launch(std::integral_constant<int, 6>{}); break;
        case 7: launch(std::integral_constant<int, 7>{}); break;
        case 8: launch(std::integral_constant<int, 8>{}); break;
        default: GGML_ABORT("conv ring: n_t %lld outside 1..%d", (long long) n_t, GGML_CUDA_CONV_RING_MAX_T);
    }
}

// [CRP] GGML_CUDA_CONV_RING_PREFILL=1: the conv ring for prefill widths (n_t > GGML_CUDA_CONV_RING_MAX_T). Same plan,
// same checks: the CONCAT and window nodes are not launched, the conv input is read from the CONCAT operands (kept
// state columns, then the new rows through their transpose view: for a [C, T] activation each warp reads 32
// consecutive channels of one token, coalesced). The conv arithmetic is ssm_conv_long_token_f32's term for term
// (sumf = 0, += x[i+j]*w[j] for j = 0..3, += bias, SILU), so the output bytes match the unfused path; the windows
// (n_keep columns each, at most GGML_CUDA_CONV_RING_MAX_WIN) are bit copies written by the token-tile-0 blocks, each
// thread for its own channel and in graph order. The windows never overlap the operands (checked by the plan), so
// the blocks still reading them are not affected.
template <bool apply_silu, int TT>
static __global__ void ssm_conv_ring_prefill_f32(const ggml_cuda_conv_ring_args args, const float * __restrict__ w_ptr,
                                                 const int w_nb1, const float * __restrict__ bias,
                                                 float * __restrict__ dst, const int dst_nb1, const int dst_nb2,
                                                 const int64_t n_t) {
    constexpr int d_conv = 4;
    constexpr int n_keep = d_conv - 1;

    const int     tid = threadIdx.x;
    const int     s   = blockIdx.x;
    const int64_t c   = (int64_t) blockIdx.y * blockDim.x + tid;
    const int64_t t0  = (int64_t) blockIdx.z * TT;

    const float * xs = (const float *) ((const char *) args.state + s * args.state_nb2 + c * args.state_nb1);
    const char  * xn = (const char *) args.x + s * args.x_nb2 + c * args.x_nb1;
    // conv input column q: the kept state for q < n_keep, then new row q - n_keep
    const auto in = [&](const int64_t q) -> float {
        return q < n_keep ? xs[q] : *(const float *) (xn + (q - n_keep) * args.x_nb0);
    };

    if (blockIdx.z == 0) {
#pragma unroll
        for (int k = 0; k < GGML_CUDA_CONV_RING_MAX_WIN; ++k) {
            if (k < args.n_win) {
                const ggml_cuda_conv_ring_window & win = args.win[k];
                const int64_t row = win.rows != nullptr ? (int64_t) win.rows[s] : (int64_t) s;
                float * out = win.dst + row * win.row_stride + c * n_keep;
#pragma unroll
                for (int j = 0; j < n_keep; ++j) {
                    out[j] = in((int64_t) win.s_idx + j);
                }
            }
        }
    }

    float w[d_conv];
    const int stride_w = w_nb1 / sizeof(float);
    if constexpr (d_conv == 4) {
        if (stride_w == 4 && (((uintptr_t) w_ptr) & 15) == 0) {
            const float4 wv = *reinterpret_cast<const float4 *>(w_ptr + c * 4);
            w[0] = wv.x; w[1] = wv.y; w[2] = wv.z; w[3] = wv.w;
        } else {
#pragma unroll
            for (int j = 0; j < d_conv; ++j) {
                w[j] = w_ptr[c * stride_w + j];
            }
        }
    } else {
#pragma unroll
        for (int j = 0; j < d_conv; ++j) {
            w[j] = w_ptr[c * stride_w + j];
        }
    }
    const float b = bias != nullptr ? bias[c] : 0.0f;

    float * y = (float *) ((char *) dst + s * dst_nb2) + c;
    const int64_t stride_y = dst_nb1 / sizeof(float);

    if (t0 + TT <= n_t) {
        float x[TT + n_keep];
#pragma unroll
        for (int q = 0; q < TT + n_keep; ++q) {
            x[q] = in(t0 + q);
        }
#pragma unroll
        for (int i = 0; i < TT; ++i) {
            float sumf = 0.0f;
#pragma unroll
            for (int j = 0; j < d_conv; ++j) {
                sumf += x[i + j] * w[j];
            }
            sumf += b;
            y[(t0 + i) * stride_y] = apply_silu ? ggml_cuda_op_silu_single(sumf) : sumf;
        }
    } else {
        for (int64_t t = t0; t < n_t; ++t) {
            float sumf = 0.0f;
#pragma unroll
            for (int j = 0; j < d_conv; ++j) {
                sumf += in(t + j) * w[j];
            }
            sumf += b;
            y[t * stride_y] = apply_silu ? ggml_cuda_op_silu_single(sumf) : sumf;
        }
    }
}

template <bool apply_silu>
static void ssm_conv_ring_prefill_f32_cuda(const ggml_cuda_conv_ring_args & args, const float * w, const int w_nb1,
                                           const float * bias, float * dst, const int dst_nb1, const int dst_nb2,
                                           const int64_t nr, const int64_t n_t, const int64_t n_s, cudaStream_t stream) {
    const int threads = 128;
    constexpr int TT = 32;
    GGML_ASSERT(nr % threads == 0);
    const dim3 blocks(n_s, nr / threads, (n_t + TT - 1) / TT);
    ssm_conv_ring_prefill_f32<apply_silu, TT><<<blocks, threads, 0, stream>>>(args, w, w_nb1, bias, dst, dst_nb1, dst_nb2, n_t);
    CUDA_CHECK(cudaGetLastError());
}

void ggml_cuda_op_ssm_conv(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * bias_add_node, ggml_tensor * silu_dst) {
    const struct ggml_tensor * src0 = dst->src[0];  // conv_x
    const struct ggml_tensor * src1 = dst->src[1];  // conv1d.weight
    const bool fuse_bias = bias_add_node != nullptr;
    const bool fuse_silu = silu_dst != nullptr;

    // bias always comes with silu.
    GGML_ASSERT(!fuse_bias || fuse_silu);

    // The bias (when fused) is the non-conv operand of the ADD node.
    const struct ggml_tensor * bias = fuse_bias ? (bias_add_node->src[0] == dst ? bias_add_node->src[1] : bias_add_node->src[0]) : nullptr;

    // When fusing, write to silu_dst (the node downstream references).
    const struct ggml_tensor * out = fuse_silu ? silu_dst : dst;

    const int64_t nc  = src1->ne[0];                // d_conv
    const int64_t nr  = src0->ne[1];                // d_inner
    const int64_t n_t = out->ne[1];                 // tokens per sequence
    const int64_t n_s = out->ne[2];                 // number of sequences in the batch

    GGML_ASSERT(out->ne[0] == nr);
    GGML_ASSERT(src0->nb[0] == sizeof(float));
    GGML_ASSERT(src1->nb[0] == sizeof(float));
    GGML_ASSERT(src0->nb[1] == src0->ne[0] * sizeof(float));

    const float * src0_d = (const float *) src0->data;
    const float * src1_d = (const float *) src1->data;
    const float * bias_d = fuse_bias ? (const float *) bias->data : nullptr;
    float *       dst_d  = (float *) out->data;
    cudaStream_t  stream = ctx.stream();

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT(out->type == GGML_TYPE_F32);
    if (fuse_bias) {
        GGML_ASSERT(bias->type == GGML_TYPE_F32);
        GGML_ASSERT(ggml_is_contiguous(bias));
        GGML_ASSERT(ggml_nelements(bias) == nr);
    }

    const int leaf_p1 = ggml_get_op_params_i32(dst, 0);

    // [#110] planned conv ring: src0 (the CONCAT) was not computed; read its operands instead
    for (auto & e : ctx.conv_rings) {
        if (e.conv != dst) {
            continue;
        }
        GGML_ASSERT(nc == 4 && n_t >= 1 && out->nb[0] == sizeof(float));
        if (n_t > GGML_CUDA_CONV_RING_MAX_T) {
            GGML_ASSERT(leaf_p1 == 0);
            // [CRP] prefill width
            if (fuse_silu) {
                ssm_conv_ring_prefill_f32_cuda<true>(e.args, src1_d, src1->nb[1], bias_d, dst_d, out->nb[1], out->nb[2], nr, n_t, n_s, stream);
            } else {
                ssm_conv_ring_prefill_f32_cuda<false>(e.args, src1_d, src1->nb[1], bias_d, dst_d, out->nb[1], out->nb[2], nr, n_t, n_s, stream);
            }
        } else if (fuse_silu) {
            GGML_ASSERT(leaf_p1 == 0 || (n_s == 1 && n_t >= 2 && leaf_p1 >= 1 && leaf_p1 < n_t));
            ssm_conv_ring_f32_cuda<true>(e.args, src1_d, src1->nb[1], bias_d, dst_d, out->nb[1], out->nb[2], nr, n_t, n_s, stream,
                                         1.0f, 0.0f, nullptr, leaf_p1);
        } else {
            GGML_ASSERT(leaf_p1 == 0 || (n_s == 1 && n_t >= 2 && leaf_p1 >= 1 && leaf_p1 < n_t));
            ssm_conv_ring_f32_cuda<false>(e.args, src1_d, src1->nb[1], bias_d, dst_d, out->nb[1], out->nb[2], nr, n_t, n_s, stream,
                                          1.0f, 0.0f, nullptr, leaf_p1);
        }
        e.used = true;
        ctx.fusion_stats.conv_ring++;
        return;
    }

    if (fuse_silu) {
        ssm_conv_f32_cuda<true>(src0_d, src1_d, bias_d, src0->nb[0], src0->nb[1], src0->nb[2], src1->nb[1], dst_d, out->nb[0], out->nb[1],
                          out->nb[2], nc, nr, n_t, n_s, stream, leaf_p1);
    } else {
        ssm_conv_f32_cuda<false>(src0_d, src1_d, bias_d, src0->nb[0], src0->nb[1], src0->nb[2], src1->nb[1], dst_d, out->nb[0], out->nb[1],
                          out->nb[2], nc, nr, n_t, n_s, stream, leaf_p1);
    }
}

// [INKGLUE] the planned conv ring of `conv` with the Inkling epilogue SCALE(ADD(x, conv)) written to `out` (contiguous
// [channels, n_t]); x must be the ring's new-row operand (the residual the ADD reads). false: not planned / not this shape
bool ggml_cuda_op_ssm_conv_ring_epi(ggml_backend_cuda_context & ctx, ggml_tensor * conv, const ggml_tensor * x,
        ggml_tensor * out, float scale, float bias, const ggml_tensor * res) {
    const ggml_tensor * src0 = conv->src[0];
    const ggml_tensor * src1 = conv->src[1];
    const int64_t nc  = src1->ne[0];
    const int64_t nr  = src0->ne[1];
    const int64_t n_t = conv->ne[1];
    const int64_t n_s = conv->ne[2];
    const int leaf_p1 = ggml_get_op_params_i32(conv, 0);
    if (nc != 4 || n_s != 1 || n_t < 1 || n_t > GGML_CUDA_CONV_RING_MAX_T || src1->type != GGML_TYPE_F32 ||
            (leaf_p1 != 0 && (n_t < 2 || leaf_p1 < 1 || leaf_p1 >= n_t)) ||
            src1->nb[0] != sizeof(float) || out->type != GGML_TYPE_F32 || !ggml_is_contiguous(out) ||
            ggml_nelements(out) != nr*n_t || out->ne[0] != nr || nr % 128 != 0 ||
            x->type != GGML_TYPE_F32 || x->ne[0] != nr || ggml_nrows(x) != n_t || x->nb[0] != sizeof(float) ||
            (res && (res->type != GGML_TYPE_F32 || !ggml_is_contiguous(res) || !ggml_are_same_shape(res, out)))) {
        return false;
    }
    // out must not share memory with what the ring reads (the old state: the CONCAT inputs, whole view sources) or with
    // res other than exactly; other blocks may still be reading those while this one writes
    auto overlaps = [&](const ggml_tensor * t) {
        if (!t || !t->data) {
            return false;
        }
        const ggml_tensor * b = t->view_src ? t->view_src : t;
        const char * a0 = (const char *) out->data, * a1 = a0 + ggml_nbytes(out);
        const char * b0 = (const char *) b->data,   * b1 = b0 + ggml_nbytes(b);
        return a0 < b1 && b0 < a1;
    };
    for (int k = 0; k < GGML_MAX_SRC && src0->src[k]; ++k) {
        if (overlaps(src0->src[k])) {
            return false;
        }
    }
    if (overlaps(src0)) {
        return false;
    }
    for (auto & e : ctx.conv_rings) {
        if (e.conv != conv) {
            continue;
        }
        // the ring's new rows must be x itself: channel stride 4 bytes, token stride x->nb[1]
        if (e.args.x != (const float *) x->data || e.args.x_nb1 != (int64_t) sizeof(float) ||
                (n_t > 1 && e.args.x_nb0 != (int64_t) x->nb[1])) {
            return false;
        }
        ssm_conv_ring_f32_cuda<false, true>(e.args, (const float *) src1->data, src1->nb[1], nullptr, (float *) out->data,
                out->nb[1], (int) (n_t*out->nb[1]), nr, n_t, n_s, ctx.stream(), scale, bias,
                res ? (const float *) res->data : nullptr, leaf_p1);
        e.used = true;
        ctx.fusion_stats.conv_ring++;
        return true;
    }
    return false;
}
