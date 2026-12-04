#include "q8prod.cuh"

#include "dsv4-hc.cuh"
#include "mmvq.cuh"
#include "norm.cuh"
#include "quantize.cuh"
#include "scale.cuh"
#include "unary.cuh"

#include <algorithm>
#include <climits>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <type_traits>

int ggml_cuda_q8prod_mode() {
    static const int mode = [] {
        const char * e = getenv("GGML_CUDA_Q8PROD");
        if (!e) {
            return 0;
        }
        return strcmp(e, "check") == 0 ? 2 : atoi(e) != 0 ? 1 : 0;
    }();
    return mode;
}

void ggml_cuda_q8prod_eval_begin(ggml_backend_cuda_context & ctx) {
    if (ggml_cuda_q8prod_mode() == 0) {
        return;
    }
    auto & qc = ctx.q8_cache;
    qc.q8prod_eval_wired = 0;
    qc.q8prod_eval_hits  = 0;
    qc.q8prod_eval_T     = 0;
    for (auto & e : qc.entries) {
        e.side_pinned   = false;
        e.side_readable = false;
    }
}

void ggml_cuda_q8prod_unpin_side(ggml_backend_cuda_context & ctx) {
    if (ggml_cuda_q8prod_mode() == 0) {
        return;
    }
    for (auto & e : ctx.q8_cache.entries) {
        e.side_pinned = false;
    }
}

void ggml_cuda_q8prod_eval_end(ggml_backend_cuda_context & ctx) {
    if (ggml_cuda_q8prod_mode() == 0) {
        return;
    }
    auto & qc = ctx.q8_cache;
    if (!qc.q8prod_logged && qc.q8prod_eval_wired > 0 && qc.q8prod_eval_hits > 0) {
        qc.q8prod_logged = true;
        GGML_LOG_WARN("[Q8PROD] producer q8_1: %d producers wired, %d quantize launches removed per step (T=%lld)\n",
                qc.q8prod_eval_wired, qc.q8prod_eval_hits, (long long) qc.q8prod_eval_T);
    }
}

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

static_assert(sizeof(block_q8_1) % sizeof(uint32_t) == 0, "block_q8_1 size must be a multiple of 4 bytes");
static_assert(MATRIX_ROW_PADDING % CUDA_QUANTIZE_BLOCK_SIZE == 0, "MATRIX_ROW_PADDING must be a multiple of 256");

#define Q8PROD_GATED_ROWS_PER_BLOCK 8
#define Q8PROD_GATED_MAX_COLS       256

// Warp-level q8_1 quantizer: exact same arithmetic, rounding, half2 conversion, and swizzle as
// quantize_q8_1_elem (quantize.cuh). All 32 lanes in the warp must participate (no early returns).
template <bool Q_PLAIN, bool Q_SWZ>
static __device__ __forceinline__ void q8prod_quantize_warp(
        const float xi,
        block_q8_1 * GGML_CUDA_RESTRICT y_plain,
        block_q8_1 * GGML_CUDA_RESTRICT y_swz,
        const int64_t ib,
        const int iqs) {
    float amax = fabsf(xi);
    amax = warp_reduce_max<QK8_1>(amax);

    const float  d = amax / 127.0f;
    const int8_t q = amax == 0.0f ? 0 : roundf(xi / d);

    if constexpr (Q_PLAIN) {
        y_plain[ib].qs[iqs] = q;
    }
    if constexpr (Q_SWZ) {
        y_swz[ib].qs[2 * (iqs % 16) + iqs / 16] = q;
    }

    const float sum = warp_reduce_sum<QK8_1>((float) q);
    if (iqs == 0) {
        const half2 ds = make_half2(d, d * sum);
        if constexpr (Q_PLAIN) {
            y_plain[ib].ds = ds;
        }
        if constexpr (Q_SWZ) {
            y_swz[ib].ds = ds;
        }
    }
}

// GPU bit-exactness check kernel for GGML_CUDA_Q8PROD=check (zero host sync, traps on any 1-bit mismatch).
static __global__ void q8prod_bits_check_u32(
        const uint32_t * actual, const uint32_t * reference, const int64_t n_words) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n_words && actual[i] != reference[i]) {
#if defined(__CUDA_ARCH__)
        asm volatile("trap;");
#endif
    }
}

// Producer 1: DSV4_HC_PRE -> F32 dst + optional plain and/or IQ4_XS-swizzled q8_1.
// Exact same expression order as dsv4_hc_pre_f32 (dsv4-hc.cu).
template <bool gated, bool Q_PLAIN, bool Q_SWZ>
static __global__ void __launch_bounds__(CUDA_QUANTIZE_BLOCK_SIZE, 1) q8prod_dsv4_hc_pre_f32(
        const float * x_ptr,
        const float * weights_ptr,
        float * dst_ptr,
        block_q8_1 * y_plain_ptr,
        block_q8_1 * y_swz_ptr,
        int64_t n_embd,
        int64_t ne10_padded,
        int64_t hc,
        int64_t sx0,
        int64_t sx1,
        int64_t sx2,
        int64_t sw0,
        int64_t sw1,
        int64_t sw2,
        int64_t sd0,
        int64_t sd1,
        float   scale) {
    const float * GGML_CUDA_RESTRICT x       = x_ptr;
    const float * GGML_CUDA_RESTRICT weights = weights_ptr;
    float * GGML_CUDA_RESTRICT       dst     = dst_ptr;
    block_q8_1 * GGML_CUDA_RESTRICT  y_plain = y_plain_ptr;
    block_q8_1 * GGML_CUDA_RESTRICT  y_swz   = y_swz_ptr;
    ggml_cuda_pdl_lc();
    const int64_t i0 = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t it = (int64_t) blockIdx.y;

    ggml_cuda_pdl_sync();

    float val = 0.0f;
    if (i0 < n_embd) {
        float sum = 0.0f;
        for (int64_t ih = 0; ih < hc; ++ih) {
            const float xv = x[i0 * sx0 + ih * sx1 + it * sx2];
            float wv;
            if constexpr (gated) {
                wv = 1.0f / (1.0f + expf(-weights[i0 * sw0 + ih * sw1 + it * sw2]));
            } else {
                wv = weights[ih * sw0 + it * sw1];
            }
            sum += xv * wv;
        }
        val = scale * sum;
        dst[i0 * sd0 + it * sd1] = val;
    }

    const int64_t ib  = it * (ne10_padded / QK8_1) + (i0 / QK8_1);
    const int     iqs = (int) (threadIdx.x & (QK8_1 - 1));
    q8prod_quantize_warp<Q_PLAIN, Q_SWZ>(val, y_plain, y_swz, ib, iqs);
}

// Producer 2: UNARY SILU (contiguous or 2D row-strided src) -> F32 dst + optional q8_1 (with MATRIX_ROW_PADDING tail).
template <bool Q_PLAIN, bool Q_SWZ>
static __global__ void __launch_bounds__(CUDA_QUANTIZE_BLOCK_SIZE, 1) q8prod_silu_f32(
        const float * x,
        float * dst,
        block_q8_1 * y_plain_ptr,
        block_q8_1 * y_swz_ptr,
        int64_t ne00,
        int64_t ne10_padded,
        int64_t sx1,
        int64_t sd1) {
    block_q8_1 * GGML_CUDA_RESTRICT y_plain = y_plain_ptr;
    block_q8_1 * GGML_CUDA_RESTRICT y_swz   = y_swz_ptr;
    ggml_cuda_pdl_lc();
    const int64_t i0 = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t it = (int64_t) blockIdx.y;

    ggml_cuda_pdl_sync();

    float val = 0.0f;
    if (i0 < ne00) {
        val = ggml_cuda_op_silu_single(x[it * sx1 + i0]);
        dst[it * sd1 + i0] = val;
    }

    const int64_t ib  = it * (ne10_padded / QK8_1) + (i0 / QK8_1);
    const int     iqs = (int) (threadIdx.x & (QK8_1 - 1));
    q8prod_quantize_warp<Q_PLAIN, Q_SWZ>(val, y_plain, y_swz, ib, iqs);
}

// Producer 3: SCALE (scale * x + bias, contiguous or 2D row-strided src) -> F32 dst + optional q8_1.
template <bool Q_PLAIN, bool Q_SWZ>
static __global__ void __launch_bounds__(CUDA_QUANTIZE_BLOCK_SIZE, 1) q8prod_scale_f32(
        const float * x,
        float * dst,
        block_q8_1 * y_plain_ptr,
        block_q8_1 * y_swz_ptr,
        int64_t ne00,
        int64_t ne10_padded,
        int64_t sx1,
        int64_t sd1,
        float   scale,
        float   bias) {
    block_q8_1 * GGML_CUDA_RESTRICT y_plain = y_plain_ptr;
    block_q8_1 * GGML_CUDA_RESTRICT y_swz   = y_swz_ptr;
    ggml_cuda_pdl_lc();
    const int64_t i0 = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t it = (int64_t) blockIdx.y;

    ggml_cuda_pdl_sync();

    float val = 0.0f;
    if (i0 < ne00) {
        val = scale * x[it * sx1 + i0] + bias;
        dst[it * sd1 + i0] = val;
    }

    const int64_t ib  = it * (ne10_padded / QK8_1) + (i0 / QK8_1);
    const int     iqs = (int) (threadIdx.x & (QK8_1 - 1));
    q8prod_quantize_warp<Q_PLAIN, Q_SWZ>(val, y_plain, y_swz, ib, iqs);
}

// Producer 4: Fused GATEDNORM (RMS_NORM -> MUL(weight) -> MUL(SIGMOID|SILU(gate))) -> F32 dst + optional q8_1.
// Exact same warp-per-row 8-part reduction as rms_norm_rows_f32 (norm.cu).
template <bool is_silu, bool Q_PLAIN, bool Q_SWZ>
static __global__ void __launch_bounds__(WARP_SIZE * Q8PROD_GATED_ROWS_PER_BLOCK) q8prod_gated_norm_f32(
        const float * x,
        float * dst,
        block_q8_1 * y_plain_ptr,
        block_q8_1 * y_swz_ptr,
        const int ncols,
        const int ib_row_stride,
        const uint32_t nrows_total,
        const uint3 nrows_packed,
        const uint3 nchannels_packed,
        const int64_t stride_row,
        const int64_t stride_channel,
        const int64_t stride_sample,
        const float eps,
        const float * mul,
        const float * gate,
        const int64_t gate_stride_row,
        const int64_t gate_stride_channel,
        const int64_t gate_stride_sample) {
    block_q8_1 * GGML_CUDA_RESTRICT y_plain = y_plain_ptr;
    block_q8_1 * GGML_CUDA_RESTRICT y_swz   = y_swz_ptr;
    constexpr int nw = Q8PROD_GATED_MAX_COLS / WARP_SIZE;
    ggml_cuda_pdl_lc();
    const uint32_t r    = blockIdx.x * Q8PROD_GATED_ROWS_PER_BLOCK + threadIdx.y;
    const int      lane = threadIdx.x;
    if (r >= nrows_total) {
        return;
    }
    const uint2   rc      = fast_div_modulo(r, nrows_packed);
    const uint2   cs      = fast_div_modulo(rc.x, nchannels_packed);
    const int64_t row     = rc.y;
    const int64_t channel = cs.y;
    const int64_t sample  = cs.x;
    x    += sample * stride_sample + channel * stride_channel + row * stride_row;
    dst  += (int64_t) r * ncols;
    gate += sample * gate_stride_sample + channel * gate_stride_channel + row * gate_stride_row;

    ggml_cuda_pdl_sync();
    float xv[nw];
    float part[nw];
#pragma unroll
    for (int w = 0; w < nw; ++w) {
        const int col = w * WARP_SIZE + lane;
        xv[w]   = 0.0f;
        part[w] = 0.0f;
        if (w * WARP_SIZE < ncols) { // warp-uniform
            float tmp = 0.0f;
            if (col < ncols) {
                xv[w] = x[col];
                tmp += xv[w] * xv[w];
            }
            part[w] = warp_reduce_sum(tmp);
        }
    }
    float tmp = 0.0f;
#pragma unroll
    for (int w = 0; w < nw; ++w) {
        if (lane == w) {
            tmp = part[w];
        }
    }
    tmp = warp_reduce_sum(tmp);

    const float mean  = tmp / ncols;
    const float scale = rsqrtf(mean + eps);

    const int64_t ib_base = (int64_t) r * ib_row_stride;
#pragma unroll
    for (int w = 0; w < nw; ++w) {
        const int col = w * WARP_SIZE + lane;
        if (w * WARP_SIZE < ncols) { // warp-uniform
            float val = 0.0f;
            if (col < ncols) {
                const float g = gate[col];
                const float n = scale * xv[w] * mul[col];
                if constexpr (is_silu) {
                    val = n * (g / (1.0f + expf(-g)));
                } else {
                    val = n * (1.0f / (1.0f + expf(-g)));
                }
                dst[col] = val;
            }
            q8prod_quantize_warp<Q_PLAIN, Q_SWZ>(val, y_plain, y_swz, ib_base + w, lane);
        }
    }

    const int nblocks_real = (ncols + WARP_SIZE - 1) / WARP_SIZE;
    for (int w = nblocks_real; w < ib_row_stride; ++w) {
        q8prod_quantize_warp<Q_PLAIN, Q_SWZ>(0.0f, y_plain, y_swz, ib_base + w, lane);
    }
}

static bool q8prod_device_ok(const ggml_backend_cuda_context & ctx) {
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    return GGML_CUDA_CC_IS_NVIDIA(cc) && ggml_cuda_info().devices[ctx.device].warp_size == 32;
}

static bool q8prod_is_view_or_noop(const ggml_tensor * t) {
    return ggml_is_empty(t) || t->op == GGML_OP_RESHAPE || t->op == GGML_OP_TRANSPOSE ||
           t->op == GGML_OP_VIEW || t->op == GGML_OP_PERMUTE ||
           (t->op == GGML_OP_NONE && t->src[0] == nullptr);
}

static bool q8prod_local_tensor(const ggml_backend_cuda_context & ctx, const ggml_tensor * t) {
    return t != nullptr && ggml_cuda_buffer_device(t->buffer) == ctx.device;
}

static bool q8prod_overlaps(const ggml_tensor * a, const ggml_tensor * b) {
    if (a == nullptr || b == nullptr || a->data == nullptr || b->data == nullptr) {
        return false;
    }
    const char * ap = (const char *) a->data;
    const char * bp = (const char *) b->data;
    return ap < bp + ggml_nbytes(b) && bp < ap + ggml_nbytes(a);
}

// Unwraps contiguous zero-offset whole-tensor views with identical row width (e.g. [K, 1, T] reshape of [K, T]).
static const ggml_tensor * q8prod_unwrap_same_row(const ggml_tensor * t) {
    while (t != nullptr && t->view_src != nullptr && t->data == t->view_src->data &&
            t->ne[0] == t->view_src->ne[0] && ggml_nelements(t) == ggml_nelements(t->view_src) &&
            ggml_is_contiguous(t)) {
        t = t->view_src;
    }
    return t;
}

// Unwraps any contiguous zero-offset whole-tensor view (including head-concatenation reshapes like [128, 32, T] -> [4096, T]).
static const ggml_tensor * q8prod_unwrap_whole(const ggml_tensor * t) {
    while (t != nullptr && t->view_src != nullptr && t->data == t->view_src->data &&
            ggml_nelements(t) == ggml_nelements(t->view_src) && ggml_is_contiguous(t)) {
        t = t->view_src;
    }
    return t;
}

struct q8prod_scan_result {
    bool need_plain      = false;
    bool need_swz        = false;
    bool need_plain_side = false;
    bool need_swz_side   = false;
};

static q8prod_scan_result q8prod_scan_consumers(
        const ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph,
        const int i, const ggml_tensor * prod,
        const int side_begin, const int side_end, const int side_limit,
        ggml_cuda_q8prod_classify_fn classify) {
    q8prod_scan_result res{};
    const int limit = std::min(std::min(cgraph->n_nodes, side_limit), i + 512);
    for (int j = i + 1; j < limit; ++j) {
        const ggml_tensor * n = cgraph->nodes[j];
        const bool in_side = side_begin >= 0 && j >= side_begin && j <= side_end;
        if (n->op == GGML_OP_MUL_MAT || n->op == GGML_OP_MUL_MAT_ID) {
            const ggml_tensor * src1 = n->src[1];
            const bool direct = (src1 == prod);
            const bool view_match = (n->op == GGML_OP_MUL_MAT_ID) && (q8prod_unwrap_same_row(src1) == prod);
            if (direct || view_match) {
                const ggml_cuda_q8prod_want want = classify(ctx, cgraph, j);
                if (want == GGML_CUDA_Q8PROD_WANT_PLAIN) {
                    res.need_plain = true;
                    if (in_side) {
                        res.need_plain_side = true;
                    }
                } else if (want == GGML_CUDA_Q8PROD_WANT_SWIZZLE) {
                    res.need_swz = true;
                    if (in_side) {
                        res.need_swz_side = true;
                    }
                }
            }
        }
        // Stop scanning if a subsequent compute node overwrites prod's memory.
        if (!q8prod_is_view_or_noop(n) && (n->flags & GGML_TENSOR_FLAG_COMPUTE) != 0 && q8prod_overlaps(n, prod)) {
            break;
        }
    }
    return res;
}

static void q8prod_verify_q8(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src, const char * q8_actual,
        const ggml_type layout_type, const int64_t ne10_padded, const size_t q8_bytes) {
    ggml_cuda_pool_alloc<char> ref_q8(ctx.pool(), q8_bytes);
    const size_t ts = sizeof(float);
    quantize_row_q8_1_cuda(
            (const float *) src->data, nullptr, ref_q8.get(), layout_type,
            src->ne[0], src->nb[1] / ts, src->nb[2] / ts, src->nb[3] / ts,
            ne10_padded, src->ne[1], src->ne[2], src->ne[3], ctx.stream());
    const int64_t n_words = (int64_t) (q8_bytes / sizeof(uint32_t));
    q8prod_bits_check_u32<<<(unsigned int) ((n_words + 255) / 256), 256, 0, ctx.stream()>>>(
            (const uint32_t *) q8_actual, (const uint32_t *) ref_q8.get(), n_words);
    CUDA_CHECK(cudaGetLastError());
}

static bool q8prod_claim_pair(
        ggml_backend_cuda_context & ctx, const ggml_tensor * key, const size_t q8_bytes, const int64_t ne10_padded,
        const q8prod_scan_result & scan, char *& q8_plain, char *& q8_swz) {
    q8_plain = nullptr;
    q8_swz   = nullptr;
    if (!scan.need_plain && !scan.need_swz) {
        return false;
    }
    if (!ggml_cuda_q8_cacheable(ctx, q8_bytes)) {
        return false;
    }
    if (scan.need_plain) {
        q8_plain = ggml_cuda_q8_cache_claim_prod(
                ctx, key, GGML_TYPE_Q8_0, q8_bytes, ne10_padded, scan.need_plain_side, scan.need_plain_side);
        if (q8_plain == nullptr) {
            return false;
        }
    }
    if (scan.need_swz) {
        q8_swz = ggml_cuda_q8_cache_claim_prod(
                ctx, key, GGML_TYPE_IQ4_XS, q8_bytes, ne10_padded, scan.need_swz_side, scan.need_swz_side);
        if (q8_swz == nullptr) {
            if (scan.need_plain_side) {
                ggml_cuda_q8prod_unpin_side(ctx);
            }
            return false;
        }
    }
    GGML_ASSERT(!scan.need_plain || !scan.need_swz || q8_plain != q8_swz);
    return true;
}

static bool q8prod_try_dsv4_hc_pre(
        ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, const int i,
        const int side_begin, const int side_end, const int side_limit,
        ggml_cuda_q8prod_classify_fn classify) {
    ggml_tensor * dst = cgraph->nodes[i];
    const ggml_tensor * x       = dst->src[0];
    const ggml_tensor * weights = dst->src[1];
    if (x == nullptr || weights == nullptr ||
            x->type != GGML_TYPE_F32 || weights->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 ||
            !ggml_is_contiguous(dst) || x->ne[3] != 1 || dst->ne[2] != 1 || dst->ne[3] != 1 ||
            dst->ne[0] != x->ne[0] || dst->ne[1] != x->ne[2] ||
            !q8prod_local_tensor(ctx, x) || !q8prod_local_tensor(ctx, weights) || !q8prod_local_tensor(ctx, dst) ||
            q8prod_overlaps(dst, x) || q8prod_overlaps(dst, weights)) {
        return false;
    }

    const int64_t n_embd   = x->ne[0];
    const int64_t hc       = x->ne[1];
    const int64_t n_tokens = x->ne[2];
    if (n_embd <= 0 || hc <= 0 || n_tokens < 1 || n_tokens > MMVQ_MAX_BATCH_SIZE) {
        return false;
    }

    const int64_t ne10_padded = GGML_PAD(n_embd, MATRIX_ROW_PADDING);
    if (ne10_padded / CUDA_QUANTIZE_BLOCK_SIZE > INT_MAX) {
        return false;
    }
    const size_t q8_bytes = (size_t) n_tokens * (size_t) ne10_padded * sizeof(block_q8_1) / QK8_1;

    const q8prod_scan_result scan = q8prod_scan_consumers(ctx, cgraph, i, dst, side_begin, side_end, side_limit, classify);
    char * q8_plain = nullptr;
    char * q8_swz   = nullptr;
    if (!q8prod_claim_pair(ctx, dst, q8_bytes, ne10_padded, scan, q8_plain, q8_swz)) {
        return false;
    }

    const int mode = ggml_cuda_q8prod_mode();
    ggml_cuda_pool_alloc<float> ref_f32(ctx.pool());
    if (mode == 2) {
        const size_t n_elems = (size_t) ggml_nelements(dst);
        ref_f32.alloc(n_elems);
        ggml_tensor dst_ref = *dst;
        dst_ref.data = ref_f32.get();
        ggml_cuda_op_dsv4_hc_pre(ctx, &dst_ref);
    }

    const float scale = ggml_get_op_params_f32(dst, 0);
    const bool  gated = ggml_get_op_params_i32(dst, 1) != 0;

    const dim3 grid_dims((unsigned int) (ne10_padded / CUDA_QUANTIZE_BLOCK_SIZE), (unsigned int) n_tokens, 1);
    const dim3 block_dims(CUDA_QUANTIZE_BLOCK_SIZE, 1, 1);
    const ggml_cuda_kernel_launch_params lp(grid_dims, block_dims, 0, ctx.stream());

    const int64_t sx0 = (int64_t) (x->nb[0] / sizeof(float));
    const int64_t sx1 = (int64_t) (x->nb[1] / sizeof(float));
    const int64_t sx2 = (int64_t) (x->nb[2] / sizeof(float));
    const int64_t sw0 = (int64_t) (weights->nb[0] / sizeof(float));
    const int64_t sw1 = (int64_t) (weights->nb[1] / sizeof(float));
    const int64_t sw2 = (int64_t) (weights->nb[2] / sizeof(float));
    const int64_t sd0 = (int64_t) (dst->nb[0] / sizeof(float));
    const int64_t sd1 = (int64_t) (dst->nb[1] / sizeof(float));

    auto launch = [&](auto gated_c, auto plain_c, auto swz_c) {
        (void) gated_c;
        (void) plain_c;
        (void) swz_c;
        ggml_cuda_kernel_launch(
                q8prod_dsv4_hc_pre_f32<decltype(gated_c)::value, decltype(plain_c)::value, decltype(swz_c)::value>,
                lp,
                (const float *) x->data, (const float *) weights->data, (float *) dst->data,
                (block_q8_1 *) q8_plain, (block_q8_1 *) q8_swz,
                n_embd, ne10_padded, hc, sx0, sx1, sx2, sw0, sw1, sw2, sd0, sd1, scale);
    };

    if (gated) {
        if (scan.need_plain && scan.need_swz) {
            launch(std::true_type{}, std::true_type{}, std::true_type{});
        } else if (scan.need_plain) {
            launch(std::true_type{}, std::true_type{}, std::false_type{});
        } else {
            launch(std::true_type{}, std::false_type{}, std::true_type{});
        }
    } else {
        if (scan.need_plain && scan.need_swz) {
            launch(std::false_type{}, std::true_type{}, std::true_type{});
        } else if (scan.need_plain) {
            launch(std::false_type{}, std::true_type{}, std::false_type{});
        } else {
            launch(std::false_type{}, std::false_type{}, std::true_type{});
        }
    }

    if (mode == 2) {
        const int64_t n_elems = ggml_nelements(dst);
        q8prod_bits_check_u32<<<(unsigned int) ((n_elems + 255) / 256), 256, 0, ctx.stream()>>>(
                (const uint32_t *) dst->data, (const uint32_t *) ref_f32.get(), n_elems);
        CUDA_CHECK(cudaGetLastError());
        if (scan.need_plain) {
            q8prod_verify_q8(ctx, dst, q8_plain, GGML_TYPE_Q8_0, ne10_padded, q8_bytes);
        }
        if (scan.need_swz) {
            q8prod_verify_q8(ctx, dst, q8_swz, GGML_TYPE_IQ4_XS, ne10_padded, q8_bytes);
        }
    }

    ctx.q8_cache.q8prod_eval_wired++;
    if (ctx.q8_cache.q8prod_eval_T == 0) {
        ctx.q8_cache.q8prod_eval_T = n_tokens;
    }
    return true;
}

static bool q8prod_try_silu_or_scale(
        ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, const int i,
        const int side_begin, const int side_end, const int side_limit,
        ggml_cuda_q8prod_classify_fn classify, const bool is_scale) {
    ggml_tensor * dst = cgraph->nodes[i];
    const ggml_tensor * src0 = dst->src[0];
    if (src0 == nullptr || src0->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 ||
            src0->nb[0] != sizeof(float) || !ggml_is_contiguous(dst) ||
            src0->ne[2] != 1 || src0->ne[3] != 1 || dst->ne[2] != 1 || dst->ne[3] != 1 ||
            src0->ne[0] != dst->ne[0] || src0->ne[1] != dst->ne[1] ||
            !q8prod_local_tensor(ctx, src0) || !q8prod_local_tensor(ctx, dst)) {
        return false;
    }
    // Preserve UNARY+MUL fusion if the immediately following node multiplies with dst.
    if (!is_scale && i + 1 < cgraph->n_nodes) {
        const ggml_tensor * nxt = cgraph->nodes[i + 1];
        if (nxt->op == GGML_OP_MUL && (nxt->src[0] == dst || nxt->src[1] == dst)) {
            return false;
        }
    }
    // In-place is safe only when src0 and dst occupy the exact same contiguous memory.
    if (q8prod_overlaps(dst, src0) &&
            !(dst->data == src0->data && ggml_is_contiguous(src0) && ggml_is_contiguous(dst))) {
        return false;
    }

    const int64_t ne00 = dst->ne[0];
    const int64_t ne01 = dst->ne[1];
    if (ne00 <= 0 || ne01 < 1 || ne01 > MMVQ_MAX_BATCH_SIZE) {
        return false;
    }

    const int64_t ne10_padded = GGML_PAD(ne00, MATRIX_ROW_PADDING);
    if (ne10_padded / CUDA_QUANTIZE_BLOCK_SIZE > INT_MAX) {
        return false;
    }
    const size_t q8_bytes = (size_t) ne01 * (size_t) ne10_padded * sizeof(block_q8_1) / QK8_1;

    const q8prod_scan_result scan = q8prod_scan_consumers(ctx, cgraph, i, dst, side_begin, side_end, side_limit, classify);
    char * q8_plain = nullptr;
    char * q8_swz   = nullptr;
    if (!q8prod_claim_pair(ctx, dst, q8_bytes, ne10_padded, scan, q8_plain, q8_swz)) {
        return false;
    }

    const int mode = ggml_cuda_q8prod_mode();
    ggml_cuda_pool_alloc<float> ref_f32(ctx.pool());
    if (mode == 2) {
        // Compute reference before our kernel in case dst aliases src0 in place.
        const size_t n_elems = (size_t) ggml_nelements(dst);
        ref_f32.alloc(n_elems);
        ggml_tensor dst_ref = *dst;
        dst_ref.data  = ref_f32.get();
        dst_ref.nb[1] = (size_t) ne00 * sizeof(float);
        dst_ref.nb[2] = dst_ref.nb[1] * (size_t) ne01;
        dst_ref.nb[3] = dst_ref.nb[2];
        if (is_scale) {
            ggml_cuda_op_scale(ctx, &dst_ref);
        } else {
            ggml_cuda_op_silu(ctx, &dst_ref);
        }
    }

    const dim3 grid_dims((unsigned int) (ne10_padded / CUDA_QUANTIZE_BLOCK_SIZE), (unsigned int) ne01, 1);
    const dim3 block_dims(CUDA_QUANTIZE_BLOCK_SIZE, 1, 1);
    const ggml_cuda_kernel_launch_params lp(grid_dims, block_dims, 0, ctx.stream());
    const int64_t sx1 = (int64_t) (src0->nb[1] / sizeof(float));
    const int64_t sd1 = (int64_t) (dst->nb[1] / sizeof(float));

    if (is_scale) {
        float scale = 1.0f;
        float bias  = 0.0f;
        memcpy(&scale, (const float *) dst->op_params + 0, sizeof(float));
        memcpy(&bias,  (const float *) dst->op_params + 1, sizeof(float));
        if (scan.need_plain && scan.need_swz) {
            ggml_cuda_kernel_launch(q8prod_scale_f32<true, true>, lp,
                    (const float *) src0->data, (float *) dst->data,
                    (block_q8_1 *) q8_plain, (block_q8_1 *) q8_swz,
                    ne00, ne10_padded, sx1, sd1, scale, bias);
        } else if (scan.need_plain) {
            ggml_cuda_kernel_launch(q8prod_scale_f32<true, false>, lp,
                    (const float *) src0->data, (float *) dst->data,
                    (block_q8_1 *) q8_plain, (block_q8_1 *) q8_swz,
                    ne00, ne10_padded, sx1, sd1, scale, bias);
        } else {
            ggml_cuda_kernel_launch(q8prod_scale_f32<false, true>, lp,
                    (const float *) src0->data, (float *) dst->data,
                    (block_q8_1 *) q8_plain, (block_q8_1 *) q8_swz,
                    ne00, ne10_padded, sx1, sd1, scale, bias);
        }
    } else {
        if (scan.need_plain && scan.need_swz) {
            ggml_cuda_kernel_launch(q8prod_silu_f32<true, true>, lp,
                    (const float *) src0->data, (float *) dst->data,
                    (block_q8_1 *) q8_plain, (block_q8_1 *) q8_swz,
                    ne00, ne10_padded, sx1, sd1);
        } else if (scan.need_plain) {
            ggml_cuda_kernel_launch(q8prod_silu_f32<true, false>, lp,
                    (const float *) src0->data, (float *) dst->data,
                    (block_q8_1 *) q8_plain, (block_q8_1 *) q8_swz,
                    ne00, ne10_padded, sx1, sd1);
        } else {
            ggml_cuda_kernel_launch(q8prod_silu_f32<false, true>, lp,
                    (const float *) src0->data, (float *) dst->data,
                    (block_q8_1 *) q8_plain, (block_q8_1 *) q8_swz,
                    ne00, ne10_padded, sx1, sd1);
        }
    }

    if (mode == 2) {
        const int64_t n_elems = ggml_nelements(dst);
        q8prod_bits_check_u32<<<(unsigned int) ((n_elems + 255) / 256), 256, 0, ctx.stream()>>>(
                (const uint32_t *) dst->data, (const uint32_t *) ref_f32.get(), n_elems);
        CUDA_CHECK(cudaGetLastError());
        if (scan.need_plain) {
            q8prod_verify_q8(ctx, dst, q8_plain, GGML_TYPE_Q8_0, ne10_padded, q8_bytes);
        }
        if (scan.need_swz) {
            q8prod_verify_q8(ctx, dst, q8_swz, GGML_TYPE_IQ4_XS, ne10_padded, q8_bytes);
        }
    }

    ctx.q8_cache.q8prod_eval_wired++;
    if (ctx.q8_cache.q8prod_eval_T == 0) {
        ctx.q8_cache.q8prod_eval_T = ne01;
    }
    return true;
}

#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

bool ggml_cuda_q8prod_try_node(
        ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, const int i,
        const int side_begin, const int side_end, const int side_limit,
        ggml_cuda_q8prod_classify_fn classify) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    if (ggml_cuda_q8prod_mode() == 0 || !q8prod_device_ok(ctx) || ctx.curr_stream_no != 0) {
        return false;
    }
    const ggml_tensor * node = cgraph->nodes[i];
    if (node->op == GGML_OP_DSV4_HC_PRE) {
        return q8prod_try_dsv4_hc_pre(ctx, cgraph, i, side_begin, side_end, side_limit, classify);
    }
    if (node->op == GGML_OP_UNARY && ggml_get_unary_op(node) == GGML_UNARY_OP_SILU) {
        return q8prod_try_silu_or_scale(ctx, cgraph, i, side_begin, side_end, side_limit, classify, false);
    }
    if (node->op == GGML_OP_SCALE) {
        return q8prod_try_silu_or_scale(ctx, cgraph, i, side_begin, side_end, side_limit, classify, true);
    }
    return false;
#else
    GGML_UNUSED_VARS(ctx, cgraph, i, side_begin, side_end, side_limit, classify);
    return false;
#endif
}

bool ggml_cuda_q8prod_try_gated_norm(
        ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, const int i,
        const ggml_tensor * norm, const ggml_tensor * weight, const ggml_tensor * gate,
        ggml_tensor * out, const bool is_silu, ggml_cuda_q8prod_classify_fn classify) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    if (ggml_cuda_q8prod_mode() == 0 || !q8prod_device_ok(ctx) || ctx.curr_stream_no != 0) {
        return false;
    }
    const ggml_tensor * x = norm->src[0];
    const int ncols = (int) x->ne[0];
    const int64_t nrows_total = ggml_nrows(x);
    if (ncols < 1 || ncols > Q8PROD_GATED_MAX_COLS || nrows_total < 1 || nrows_total > UINT32_MAX) {
        return false;
    }

    // Scan forward from out (node i+3) for a MUL_MAT / MUL_MAT_ID consumer taking out or a contiguous
    // zero-offset reshape view of out (e.g. [head_v_dim, num_v_heads, T] -> [head_v_dim*num_v_heads, T]).
    const ggml_tensor * key_tensor = nullptr;
    q8prod_scan_result scan{};
    const int limit = std::min(cgraph->n_nodes, i + 64);
    for (int j = i + 4; j < limit; ++j) {
        const ggml_tensor * n = cgraph->nodes[j];
        if (n->op == GGML_OP_MUL_MAT || n->op == GGML_OP_MUL_MAT_ID) {
            const ggml_tensor * src1 = n->src[1];
            const ggml_tensor * root = q8prod_unwrap_whole(src1);
            if (root == out && src1->ne[2] == 1 && src1->ne[3] == 1 &&
                    src1->ne[1] >= 1 && src1->ne[1] <= MMVQ_MAX_BATCH_SIZE) {
                const ggml_cuda_q8prod_want want = classify(ctx, cgraph, j);
                if (want != GGML_CUDA_Q8PROD_WANT_NONE) {
                    if (key_tensor == nullptr) {
                        key_tensor = src1;
                    } else if (key_tensor != src1) {
                        continue;
                    }
                    if (want == GGML_CUDA_Q8PROD_WANT_PLAIN) {
                        scan.need_plain = true;
                    } else {
                        scan.need_swz = true;
                    }
                }
            }
        }
        if (!q8prod_is_view_or_noop(n) && (n->flags & GGML_TENSOR_FLAG_COMPUTE) != 0 && q8prod_overlaps(n, out)) {
            break;
        }
    }

    if (key_tensor == nullptr || (!scan.need_plain && !scan.need_swz)) {
        return false;
    }

    const int64_t ne10        = key_tensor->ne[0];
    const int64_t ne10_padded = GGML_PAD(ne10, MATRIX_ROW_PADDING);
    int ib_row_stride = 0;
    if (ne10 == ncols) {
        // Direct row-to-row mapping: each gated-norm row is one q8_1 row (with MATRIX_ROW_PADDING tail).
        ib_row_stride = (int) (ne10_padded / QK8_1);
    } else if (ncols % QK8_1 == 0 && ne10 % ncols == 0 && ne10_padded == ne10) {
        // Concatenated-head reshape (e.g. [128, 32, T] -> [4096, T]): blocks pack contiguously with no mid-row pad.
        ib_row_stride = ncols / QK8_1;
    } else {
        return false;
    }

    const size_t q8_bytes = (size_t) key_tensor->ne[3] * (size_t) key_tensor->ne[2] *
            (size_t) key_tensor->ne[1] * (size_t) ne10_padded * sizeof(block_q8_1) / QK8_1;

    char * q8_plain = nullptr;
    char * q8_swz   = nullptr;
    if (!q8prod_claim_pair(ctx, key_tensor, q8_bytes, ne10_padded, scan, q8_plain, q8_swz)) {
        return false;
    }

    const int mode = ggml_cuda_q8prod_mode();
    ggml_cuda_pool_alloc<float> ref_f32(ctx.pool());
    if (mode == 2) {
        // Compute reference before our kernel in case out aliases x or gate in place.
        ref_f32.alloc((size_t) ggml_nelements(out));
        ggml_cuda_op_rms_norm_mul_gate(ctx, norm, weight, gate, ref_f32.get(), is_silu);
    }

    float eps = 0.0f;
    memcpy(&eps, norm->op_params, sizeof(float));
    const size_t ts = sizeof(float);

    const dim3 blocks_num((unsigned int) ((nrows_total + Q8PROD_GATED_ROWS_PER_BLOCK - 1) / Q8PROD_GATED_ROWS_PER_BLOCK), 1, 1);
    const dim3 block_dims(WARP_SIZE, Q8PROD_GATED_ROWS_PER_BLOCK, 1);
    const ggml_cuda_kernel_launch_params lp(blocks_num, block_dims, 0, ctx.stream());

    auto launch = [&](auto silu_c, auto plain_c, auto swz_c) {
        (void) silu_c;
        (void) plain_c;
        (void) swz_c;
        ggml_cuda_kernel_launch(
                q8prod_gated_norm_f32<decltype(silu_c)::value, decltype(plain_c)::value, decltype(swz_c)::value>,
                lp,
                (const float *) x->data, (float *) out->data,
                (block_q8_1 *) q8_plain, (block_q8_1 *) q8_swz,
                ncols, ib_row_stride, (uint32_t) nrows_total,
                init_fastdiv_values((uint32_t) x->ne[1]), init_fastdiv_values((uint32_t) x->ne[2]),
                (int64_t) (x->nb[1] / ts), (int64_t) (x->nb[2] / ts), (int64_t) (x->nb[3] / ts),
                eps, (const float *) weight->data, (const float *) gate->data,
                (int64_t) (gate->nb[1] / ts), (int64_t) (gate->nb[2] / ts), (int64_t) (gate->nb[3] / ts));
    };

    if (is_silu) {
        if (scan.need_plain && scan.need_swz) {
            launch(std::true_type{}, std::true_type{}, std::true_type{});
        } else if (scan.need_plain) {
            launch(std::true_type{}, std::true_type{}, std::false_type{});
        } else {
            launch(std::true_type{}, std::false_type{}, std::true_type{});
        }
    } else {
        if (scan.need_plain && scan.need_swz) {
            launch(std::false_type{}, std::true_type{}, std::true_type{});
        } else if (scan.need_plain) {
            launch(std::false_type{}, std::true_type{}, std::false_type{});
        } else {
            launch(std::false_type{}, std::false_type{}, std::true_type{});
        }
    }

    if (mode == 2) {
        const int64_t n_elems = ggml_nelements(out);
        q8prod_bits_check_u32<<<(unsigned int) ((n_elems + 255) / 256), 256, 0, ctx.stream()>>>(
                (const uint32_t *) out->data, (const uint32_t *) ref_f32.get(), n_elems);
        CUDA_CHECK(cudaGetLastError());
        if (scan.need_plain) {
            q8prod_verify_q8(ctx, key_tensor, q8_plain, GGML_TYPE_Q8_0, ne10_padded, q8_bytes);
        }
        if (scan.need_swz) {
            q8prod_verify_q8(ctx, key_tensor, q8_swz, GGML_TYPE_IQ4_XS, ne10_padded, q8_bytes);
        }
    }

    ctx.q8_cache.q8prod_eval_wired++;
    if (ctx.q8_cache.q8prod_eval_T == 0) {
        ctx.q8_cache.q8prod_eval_T = key_tensor->ne[1];
    }
    return true;
#else
    GGML_UNUSED_VARS(ctx, cgraph, i, norm, weight, gate, out, is_silu, classify);
    return false;
#endif
}
