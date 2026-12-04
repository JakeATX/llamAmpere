// [Q4P-GDNG] Ampere fused Q8_0 gated-delta-net gate controls (GGML_CUDA_Q4P_GDNG=1|check, default off).
//
// Replaces the 5-6 serial tiny kernels per GDN layer at T = 1..8 tokens:
//   [quantize_row_q8_1] -> MUL_MAT(ssm_beta_alpha_cat, y) -> ADD(dt) -> SOFTPLUS -> MUL(a) + SIGMOID
// with one kernel launch of 2*nrows CTAs (one CTA per output row; 64 CTAs on Qwen4 vs 8 in table MMVQ):
//   - Reads each Q8_0 weight row once across all T tokens (140 KB total on Qwen4 [2048, 64]).
//   - Reuses ctx.q8_cache when y was already quantized on stream 0 (e.g. by attn_qkv_gate at T = 1..4).
//   - On q8_cache miss (T = 5..8 where Q5_K takes MMQ, side stream, or standalone tests), quantizes y
//     on-the-fly per warp using exact quantize_q8_1_elem<false> arithmetic and warp shuffles (0 extra SMEM,
//     0 extra launches, 0 __syncthreads() in the K loop).
//   - Preserves the exact MMVQ Q8_0 k-loop stride, dp4a vec_dot, cross-warp reduction, and unary/binary
//     rounding of the unfused kernels -> bit-identical (0 ULP) across T = 1..8.

#include "gdn-gates-q4p.cuh"
#include "mmvq.cuh"
#include "vecdotq.cuh"

#include <atomic>
#include <cstdlib>
#include <cstring>

static_assert(sizeof(block_q8_0) == 34, "gdn-gates-q4p: unexpected block_q8_0 size");
static_assert(QK8_0 == 32 && QK8_1 == 32 && QI8_0 == 8, "gdn-gates-q4p: unexpected Q8 block geometry");
static_assert(VDR_Q8_0_Q8_1_MMVQ == 2, "gdn-gates-q4p: unexpected VDR_Q8_0_Q8_1_MMVQ");

static constexpr int Q4P_GDNG_MAX_T = 8;

int ggml_cuda_q4p_gdng_mode() {
    static const int mode = [] {
        const char * e = getenv("GGML_CUDA_Q4P_GDNG");
        if (e == nullptr || e[0] == '\0') {
            return 0;
        }
        if (strcmp(e, "check") == 0) {
            return 2;
        }
        return atoi(e) != 0 ? 1 : 0;
    }();
    return mode;
}

static bool q4p_gdng_qc4_nw1() {
    static const bool value = [] {
        const char * e = getenv("GGML_CUDA_QC4_NW1");
        return e != nullptr && e[0] == '1';
    }();
    return value;
}

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

template <int T, int NWARPS, bool USE_Q8_CACHE>
static __global__ void __launch_bounds__(NWARPS * WARP_SIZE, 2) q4p_gdn_gates_q8_kernel(
        const block_q8_0 * __restrict__ w_alpha,
        const block_q8_0 * __restrict__ w_beta,
        const block_q8_1 * __restrict__ y_q8,
        const float      * __restrict__ y_f32,
        const float      * __restrict__ dt,
        const float      * __restrict__ a,
        float            * __restrict__ gate,
        float            * __restrict__ beta,
        const int                       blocks_per_row_x,
        const int64_t                   stride_row_alpha,
        const int64_t                   stride_row_beta,
        const int64_t                   stride_col_y_q8,
        const int64_t                   stride_col_y_f32,
        const int                       nrows) {
    static_assert(WARP_SIZE == 32, "gdn-gates-q4p requires 32-lane warps");

    const bool is_beta = (int) blockIdx.x >= nrows;
    const int  row     = is_beta ? (int) blockIdx.x - nrows : (int) blockIdx.x;
    const int  lane    = threadIdx.x;
    const int  warp    = threadIdx.y;

    const block_q8_0 * w_row = is_beta
        ? (w_beta  + (int64_t) row * stride_row_beta)
        : (w_alpha + (int64_t) row * stride_row_alpha);

    constexpr int blocks_per_iter = VDR_Q8_0_Q8_1_MMVQ * NWARPS * WARP_SIZE / QI8_0; // 8 * NWARPS
    const int my_b = lane >> 2;  // 0..7: block index within this warp's 8-block strip
    const int my_r = lane & 3;   // 0..3: quarter-block index
    const int kqs  = 2 * my_r;   // 0, 2, 4, 6: int32 offset within block qs[32]

    float tmp[T] = { 0.0f };

    for (int k_base = 0; k_base < blocks_per_row_x; k_base += blocks_per_iter) {
        const int w_kbx0 = k_base + warp * 8;
        const int kbx    = w_kbx0 + my_b;

        int   v[VDR_Q8_0_Q8_1_MMVQ] = { 0, 0 };
        float d0 = 0.0f;
        if (kbx < blocks_per_row_x) {
            const block_q8_0 * bq8_0 = w_row + kbx;
            v[0] = get_int_b2(bq8_0->qs, kqs + 0);
            v[1] = get_int_b2(bq8_0->qs, kqs + 1);
            d0   = __half2float(bq8_0->d);
        }

        if constexpr (USE_Q8_CACHE) {
            GGML_UNUSED_VARS(y_f32, stride_col_y_f32);
            if (kbx < blocks_per_row_x) {
#pragma unroll
                for (int j = 0; j < T; ++j) {
                    const block_q8_1 * bq8_1 = y_q8 + (int64_t) j * stride_col_y_q8 + kbx;
                    const int u[VDR_Q8_0_Q8_1_MMVQ] = {
                        get_int_b4(bq8_1->qs, kqs + 0),
                        get_int_b4(bq8_1->qs, kqs + 1),
                    };
                    tmp[j] += vec_dot_q8_0_q8_1_impl<float, VDR_Q8_0_Q8_1_MMVQ>(
                        v, u, d0, __half2float(__low2half(bq8_1->ds)));
                }
            }
        } else {
            GGML_UNUSED_VARS(y_q8, stride_col_y_q8);
#pragma unroll
            for (int j = 0; j < T; ++j) {
                const float * yj = y_f32 + (int64_t) j * stride_col_y_f32;
                int   my_u0 = 0;
                int   my_u1 = 0;
                float my_d1 = 0.0f;

                // Each warp quantizes its own 8 contiguous blocks (w_kbx0 + 0..7) for token j.
                // kb is warp-uniform, so all 32 lanes participate in warp_reduce_max and shuffles.
#pragma unroll
                for (int b = 0; b < 8; ++b) {
                    const int kb = w_kbx0 + b;
                    if (kb < blocks_per_row_x) {
                        const float  xi   = yj[(int64_t) kb * QK8_1 + lane];
                        const float  amax = warp_reduce_max<QK8_1>(fabsf(xi));
                        const float  d    = amax / 127.0f;
                        const int8_t q    = amax == 0.0f ? 0 : (int8_t) roundf(xi / d);

                        const uint32_t b0 = (uint8_t) q;
                        const uint32_t b1 = __shfl_down_sync(0xffffffff, b0, 1);
                        const uint32_t b2 = __shfl_down_sync(0xffffffff, b0, 2);
                        const uint32_t b3 = __shfl_down_sync(0xffffffff, b0, 3);
                        const int packed  = (int) (b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));

                        const int u0 = __shfl_sync(0xffffffff, packed, my_r * 8 + 0);
                        const int u1 = __shfl_sync(0xffffffff, packed, my_r * 8 + 4);
                        if (my_b == b) {
                            my_u0 = u0;
                            my_u1 = u1;
                            my_d1 = __half2float(__low2half(make_half2(d, 0.0f)));
                        }
                    }
                }
                if (kbx < blocks_per_row_x) {
                    const int u[VDR_Q8_0_Q8_1_MMVQ] = { my_u0, my_u1 };
                    tmp[j] += vec_dot_q8_0_q8_1_impl<float, VDR_Q8_0_Q8_1_MMVQ>(v, u, d0, my_d1);
                }
            }
        }
    }

    if constexpr (NWARPS > 1) {
        __shared__ float tmp_shared[NWARPS - 1][T][WARP_SIZE];
        if (warp > 0) {
#pragma unroll
            for (int j = 0; j < T; ++j) {
                tmp_shared[warp - 1][j][lane] = tmp[j];
            }
        }
        __syncthreads();
        if (warp > 0) {
            return;
        }
#pragma unroll
        for (int j = 0; j < T; ++j) {
#pragma unroll
            for (int l = 0; l < NWARPS - 1; ++l) {
                tmp[j] += tmp_shared[l][j][lane];
            }
            tmp[j] = warp_reduce_sum<WARP_SIZE>(tmp[j]);
        }
    } else {
#pragma unroll
        for (int j = 0; j < T; ++j) {
            tmp[j] = warp_reduce_sum<WARP_SIZE>(tmp[j]);
        }
    }

    // Select lane's token result with compile-time indices so tmp[T] stays in registers (0 lmem spill).
    float val = 0.0f;
#pragma unroll
    for (int j = 0; j < T; ++j) {
        if (lane == j) {
            val = tmp[j];
        }
    }
    if (lane >= T) {
        return;
    }

    if (is_beta) {
        beta[(int64_t) lane * nrows + row] = 1.0f / (1.0f + expf(-val));
    } else {
        const float x  = __fadd_rn(val, dt[row]);
        const float sp = (x > 20.0f) ? x : logf(1.0f + expf(x));
        gate[(int64_t) lane * nrows + row] = __fmul_rn(sp, a[row]);
    }
}

static __global__ void q4p_gdn_gates_bits_check_kernel(
        const float * __restrict__ actual,
        const float * __restrict__ reference,
        const int64_t              n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n && __float_as_uint(actual[i]) != __float_as_uint(reference[i])) {
#if defined(__CUDA_ARCH__)
        asm volatile("trap;");
#endif
    }
}

template <int T, int NWARPS>
static void q4p_gdn_gates_launch_nw(
        cudaStream_t       stream,
        const block_q8_0 * w_alpha,
        const block_q8_0 * w_beta,
        const block_q8_1 * y_q8,
        const float      * y_f32,
        const float      * dt,
        const float      * a,
        float            * gate,
        float            * beta,
        int                blocks_per_row_x,
        int64_t            stride_row_alpha,
        int64_t            stride_row_beta,
        int64_t            stride_col_y_q8,
        int64_t            stride_col_y_f32,
        int                nrows) {
    const dim3 grid((unsigned) (2 * nrows), 1, 1);
    const dim3 block(WARP_SIZE, NWARPS, 1);
    if (y_q8 != nullptr) {
        q4p_gdn_gates_q8_kernel<T, NWARPS, true><<<grid, block, 0, stream>>>(
            w_alpha, w_beta, y_q8, y_f32, dt, a, gate, beta,
            blocks_per_row_x, stride_row_alpha, stride_row_beta,
            stride_col_y_q8, stride_col_y_f32, nrows);
    } else {
        q4p_gdn_gates_q8_kernel<T, NWARPS, false><<<grid, block, 0, stream>>>(
            w_alpha, w_beta, y_q8, y_f32, dt, a, gate, beta,
            blocks_per_row_x, stride_row_alpha, stride_row_beta,
            stride_col_y_q8, stride_col_y_f32, nrows);
    }
    CUDA_CHECK(cudaGetLastError());
}

#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

bool ggml_cuda_q4p_gdn_gates_q8_supported(
        int                 device,
        const ggml_tensor * w_alpha,
        int64_t             row_off_alpha,
        const ggml_tensor * w_beta,
        int64_t             row_off_beta,
        int64_t             nrows,
        const ggml_tensor * y,
        const ggml_tensor * dt,
        const ggml_tensor * a,
        const ggml_tensor * gate,
        const ggml_tensor * beta,
        bool                any_width) {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    GGML_UNUSED_VARS(device, w_alpha, row_off_alpha, w_beta, row_off_beta, nrows, y, dt, a, gate, beta, any_width);
    return false;
#else
    if (device < 0 || device >= ggml_cuda_info().device_count) {
        return false;
    }
    const auto & dev = ggml_cuda_info().devices[device];
    if (!GGML_CUDA_CC_IS_NVIDIA(dev.cc) || dev.cc < GGML_CUDA_CC_TURING || dev.warp_size != 32) {
        return false;
    }
    if (w_alpha == nullptr || w_beta == nullptr || y == nullptr || dt == nullptr || a == nullptr ||
            gate == nullptr || beta == nullptr) {
        return false;
    }
    if (w_alpha->type != GGML_TYPE_Q8_0 || w_beta->type != GGML_TYPE_Q8_0) {
        return false;
    }
    const int64_t K = w_alpha->ne[0];
    const int64_t T = y->ne[1];
    if (K < QK8_0 || K % QK8_0 != 0 || w_beta->ne[0] != K || nrows < 1 || nrows > 1024) {
        return false;
    }
    if (row_off_alpha < 0 || row_off_alpha + nrows > w_alpha->ne[1] ||
            row_off_beta < 0 || row_off_beta + nrows > w_beta->ne[1]) {
        return false;
    }
    if (w_alpha->ne[2] != 1 || w_alpha->ne[3] != 1 || w_beta->ne[2] != 1 || w_beta->ne[3] != 1 ||
            w_alpha->nb[0] != sizeof(block_q8_0) || w_alpha->nb[1] % sizeof(block_q8_0) != 0 ||
            w_beta->nb[0]  != sizeof(block_q8_0) || w_beta->nb[1]  % sizeof(block_q8_0) != 0) {
        return false;
    }
    if (y->type != GGML_TYPE_F32 || y->ne[0] != K || T < 1 || (!any_width && T > Q4P_GDNG_MAX_T) ||
            y->ne[2] != 1 || y->ne[3] != 1 || y->nb[0] != sizeof(float) || y->nb[1] % sizeof(float) != 0) {
        return false;
    }
    if (dt->type != GGML_TYPE_F32 || !ggml_is_contiguous(dt) || ggml_nelements(dt) != nrows || dt->ne[0] != nrows ||
            a->type != GGML_TYPE_F32 || !ggml_is_contiguous(a) || ggml_nelements(a) != nrows || a->ne[0] != nrows) {
        return false;
    }
    if (gate->type != GGML_TYPE_F32 || !ggml_is_contiguous(gate) || ggml_nelements(gate) != nrows * T ||
            beta->type != GGML_TYPE_F32 || !ggml_is_contiguous(beta) || ggml_nelements(beta) != nrows * T) {
        return false;
    }
    return true;
#endif
}

void ggml_cuda_q4p_gdn_gates_q8(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor *         w_alpha,
        int64_t                     row_off_alpha,
        const ggml_tensor *         w_beta,
        int64_t                     row_off_beta,
        int64_t                     nrows,
        const ggml_tensor *         y,
        const ggml_tensor *         dt,
        const ggml_tensor *         a,
        float *                     gate_dst,
        float *                     beta_dst) {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    GGML_UNUSED_VARS(ctx, w_alpha, row_off_alpha, w_beta, row_off_beta, nrows, y, dt, a, gate_dst, beta_dst);
    GGML_ABORT("gdn-gates-q4p is NVIDIA CUDA only");
#else
    const int64_t K                = w_alpha->ne[0];
    const int     T                = (int) y->ne[1];
    const int     blocks_per_row_x = (int) (K / QK8_0);
    const int64_t stride_row_alpha = (int64_t) (w_alpha->nb[1] / sizeof(block_q8_0));
    const int64_t stride_row_beta  = (int64_t) (w_beta->nb[1]  / sizeof(block_q8_0));
    const int64_t stride_col_y_f32 = (int64_t) (y->nb[1] / sizeof(float));

    const block_q8_0 * w_alpha_ptr = (const block_q8_0 *) w_alpha->data + row_off_alpha * stride_row_alpha;
    const block_q8_0 * w_beta_ptr  = (const block_q8_0 *) w_beta->data  + row_off_beta  * stride_row_beta;

    GGML_ASSERT(((uintptr_t) w_alpha_ptr & 1u) == 0 && ((uintptr_t) w_beta_ptr & 1u) == 0);
    GGML_ASSERT(T >= 1 && T <= Q4P_GDNG_MAX_T);

    // Reuse q8_cache when available on stream 0 (zero extra launch, exact same q8_1 bytes as unfused MMVQ).
    const int64_t ne10_padded = GGML_PAD(K, MATRIX_ROW_PADDING);
    const size_t  q8_bytes    = (size_t) T * (size_t) ne10_padded * sizeof(block_q8_1) / QK8_1;
    const block_q8_1 * y_q8   = ggml_cuda_q8_cacheable(ctx, q8_bytes)
        ? (const block_q8_1 *) ggml_cuda_q8_cache_lookup(ctx, y, GGML_TYPE_Q8_0, q8_bytes, ne10_padded)
        : nullptr;
    const int64_t stride_col_y_q8 = ne10_padded / QK8_1;

    static std::atomic<int> logged{-1};
    if (ggml_log_once(logged)) {
        GGML_LOG_INFO("[Q4P-GDNG] active (Q8_0 %s, K=%lld, nrows=%lld, T=%d, q8_cache=%d, mode=%s)\n",
                      w_alpha == w_beta ? "merged" : "split",
                      (long long) K, (long long) nrows, T, y_q8 != nullptr ? 1 : 0,
                      ggml_cuda_q4p_gdng_mode() == 2 ? "check" : "on");
    }

    const int  cc     = ggml_cuda_info().devices[ctx.device].cc;
    const bool use_nw1 = (cc >= GGML_CUDA_CC_AMPERE) && q4p_gdng_qc4_nw1();
    cudaStream_t stream = ctx.stream();

    const float * y_f32  = (const float *) y->data;
    const float * dt_ptr = (const float *) dt->data;
    const float * a_ptr  = (const float *) a->data;

    switch (T) {
        case 1:
            q4p_gdn_gates_launch_nw<1, 4>(stream, w_alpha_ptr, w_beta_ptr, y_q8, y_f32, dt_ptr, a_ptr, gate_dst, beta_dst,
                                          blocks_per_row_x, stride_row_alpha, stride_row_beta, stride_col_y_q8, stride_col_y_f32, (int) nrows);
            break;
        case 2:
            if (use_nw1) {
                q4p_gdn_gates_launch_nw<2, 1>(stream, w_alpha_ptr, w_beta_ptr, y_q8, y_f32, dt_ptr, a_ptr, gate_dst, beta_dst,
                                              blocks_per_row_x, stride_row_alpha, stride_row_beta, stride_col_y_q8, stride_col_y_f32, (int) nrows);
            } else {
                q4p_gdn_gates_launch_nw<2, 4>(stream, w_alpha_ptr, w_beta_ptr, y_q8, y_f32, dt_ptr, a_ptr, gate_dst, beta_dst,
                                              blocks_per_row_x, stride_row_alpha, stride_row_beta, stride_col_y_q8, stride_col_y_f32, (int) nrows);
            }
            break;
        case 3:
            if (use_nw1) {
                q4p_gdn_gates_launch_nw<3, 1>(stream, w_alpha_ptr, w_beta_ptr, y_q8, y_f32, dt_ptr, a_ptr, gate_dst, beta_dst,
                                              blocks_per_row_x, stride_row_alpha, stride_row_beta, stride_col_y_q8, stride_col_y_f32, (int) nrows);
            } else {
                q4p_gdn_gates_launch_nw<3, 4>(stream, w_alpha_ptr, w_beta_ptr, y_q8, y_f32, dt_ptr, a_ptr, gate_dst, beta_dst,
                                              blocks_per_row_x, stride_row_alpha, stride_row_beta, stride_col_y_q8, stride_col_y_f32, (int) nrows);
            }
            break;
        case 4:
            if (use_nw1) {
                q4p_gdn_gates_launch_nw<4, 1>(stream, w_alpha_ptr, w_beta_ptr, y_q8, y_f32, dt_ptr, a_ptr, gate_dst, beta_dst,
                                              blocks_per_row_x, stride_row_alpha, stride_row_beta, stride_col_y_q8, stride_col_y_f32, (int) nrows);
            } else {
                q4p_gdn_gates_launch_nw<4, 4>(stream, w_alpha_ptr, w_beta_ptr, y_q8, y_f32, dt_ptr, a_ptr, gate_dst, beta_dst,
                                              blocks_per_row_x, stride_row_alpha, stride_row_beta, stride_col_y_q8, stride_col_y_f32, (int) nrows);
            }
            break;
        case 5:
            q4p_gdn_gates_launch_nw<5, 2>(stream, w_alpha_ptr, w_beta_ptr, y_q8, y_f32, dt_ptr, a_ptr, gate_dst, beta_dst,
                                          blocks_per_row_x, stride_row_alpha, stride_row_beta, stride_col_y_q8, stride_col_y_f32, (int) nrows);
            break;
        case 6:
            q4p_gdn_gates_launch_nw<6, 2>(stream, w_alpha_ptr, w_beta_ptr, y_q8, y_f32, dt_ptr, a_ptr, gate_dst, beta_dst,
                                          blocks_per_row_x, stride_row_alpha, stride_row_beta, stride_col_y_q8, stride_col_y_f32, (int) nrows);
            break;
        case 7:
            q4p_gdn_gates_launch_nw<7, 2>(stream, w_alpha_ptr, w_beta_ptr, y_q8, y_f32, dt_ptr, a_ptr, gate_dst, beta_dst,
                                          blocks_per_row_x, stride_row_alpha, stride_row_beta, stride_col_y_q8, stride_col_y_f32, (int) nrows);
            break;
        case 8:
            q4p_gdn_gates_launch_nw<8, 2>(stream, w_alpha_ptr, w_beta_ptr, y_q8, y_f32, dt_ptr, a_ptr, gate_dst, beta_dst,
                                          blocks_per_row_x, stride_row_alpha, stride_row_beta, stride_col_y_q8, stride_col_y_f32, (int) nrows);
            break;
        default:
            GGML_ABORT("gdn-gates-q4p: unsupported T=%d", T);
    }
#endif
}

void ggml_cuda_q4p_gdn_gates_bits_check(
        const float * actual,
        const float * reference,
        int64_t       n,
        cudaStream_t  stream) {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    GGML_UNUSED_VARS(actual, reference, n, stream);
#else
    if (n <= 0) {
        return;
    }
    q4p_gdn_gates_bits_check_kernel<<<(unsigned) ((n + 255) / 256), 256, 0, stream>>>(actual, reference, n);
    CUDA_CHECK(cudaGetLastError());
#endif
}
