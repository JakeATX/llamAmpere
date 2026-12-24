// Technique and code adapted from alesha-pro (MIT), Muse Glimmer 1.5 sm_86 engine
// (residual add + norm + int8 quant of norm_quant_sm86.cu; gated activation + quant of its activate kernel).
//
// MIT License
//
// Copyright (c) 2026 alesha-pro
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

#include "g15-fuse.cuh"
#include "unary.cuh"
#include <climits>

// ---- 1. sandwich residual norm ---------------------------------------------------------------------------------------
// Same arithmetic, order and block size as rms_norm_f32<1024,1,false,true,false> (n0,n1), rms_norm_f32<1024,1,false,true,true>
// (n2: scale*x*post + res, the expression keeps the same FMA contraction) and add_rms_norm_mul_f32<1024,q8> (n3,n4).
template <int q8_mode>
static __global__ void g15_sandwich_f32(const float * x, const float * post, const float * res, float * sum,
                                        const float * gamma, float * dst, block_q8_1 * q8,
                                        const int ncols, const int ncols_padded, const float eps1, const float eps2) {
    constexpr int block_size = 1024;
    static_assert(block_size % QK8_1 == 0, "q8_1 blocks must not straddle warps");
    ggml_cuda_pdl_lc();
    const int64_t row = blockIdx.x;
    const int     tid = threadIdx.x;
    x += row*ncols; res += row*ncols; sum += row*ncols; dst += row*ncols;

    extern __shared__ float s_sum[];
    float tmp = 0.0f;
    ggml_cuda_pdl_sync();
    for (int col = tid; col < ncols; col += block_size) {
        const float xi = x[col];
        tmp += xi * xi;
    }
    tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum);
    const float scale1 = rsqrtf(tmp / ncols + eps1);
    __syncthreads(); // s_sum is reused by the next block_reduce

    tmp = 0.0f;
    for (int col = tid; col < ncols; col += block_size) {
        const float xi = scale1 * x[col] * post[col] + res[col];
        sum[col] = xi;
        tmp += xi * xi;
    }
    tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum);
    const float scale2 = rsqrtf(tmp / ncols + eps2);

    if constexpr (q8_mode == 0) {
        for (int col = tid; col < ncols; col += block_size) {
            dst[col] = scale2 * sum[col] * gamma[col];
        }
    } else {
        const int    lane = tid % QK8_1;
        block_q8_1 * y    = q8 + row*(ncols_padded/QK8_1);
        for (int col = tid; col - lane < ncols_padded; col += block_size) {
            float xi = 0.0f;
            if (col < ncols) {
                xi = scale2 * sum[col] * gamma[col];
                dst[col] = xi;
            }
            float amax = fabsf(xi);
            amax = warp_reduce_max<QK8_1>(amax);
            const float  d = amax / 127.0f;
            const int8_t q = amax == 0.0f ? 0 : roundf(xi / d);
            const int ib = col / QK8_1;
            if constexpr (q8_mode == 2) {
                y[ib].qs[2*(lane % 16) + lane/16] = q;
            } else {
                y[ib].qs[lane] = q;
            }
            const float qsum = warp_reduce_sum<QK8_1>((float) q);
            if (lane == 0) {
                y[ib].ds = make_half2(d, d * qsum);
            }
        }
    }
}

static bool g15_range_disjoint_or_same(const ggml_tensor * p, const ggml_tensor * q, bool same_ok) {
    const char * p0 = (const char *) p->data; const char * p1 = p0 + ggml_nbytes(p);
    const char * q0 = (const char *) q->data; const char * q1 = q0 + ggml_nbytes(q);
    return p1 <= q0 || q1 <= p0 || (same_ok && p0 == q0 && p1 == q1);
}

bool ggml_cuda_g15_sandwich_ok(const ggml_tensor * n0, const ggml_tensor * n1, const ggml_tensor * n2,
                               const ggml_tensor * n3, const ggml_tensor * n4) {
    if (n0->op != GGML_OP_RMS_NORM || n1->op != GGML_OP_MUL || n2->op != GGML_OP_ADD || n3->op != GGML_OP_RMS_NORM ||
            n4->op != GGML_OP_MUL || n1->src[0] != n0 && n1->src[1] != n0 || n3->src[0] != n2 ||
            n4->src[0] != n3 && n4->src[1] != n3 || n2->src[0] != n1 && n2->src[1] != n1) {
        return false;
    }
    // the default scalar path (1024 threads, no float4) is what this kernel reproduces
    static const bool vec = [] { const char * e = getenv("GGML_CUDA_RMS_NORM_VEC"); return e && atoi(e) != 0; }();
    float e1 = 0.0f, e2 = 0.0f;
    memcpy(&e1, n0->op_params, sizeof(float));
    memcpy(&e2, n3->op_params, sizeof(float));
    if (!(e1 >= 0.0f) || !(e2 >= 0.0f)) {
        return false;   // the unfused entry points assert eps >= 0
    }
    const ggml_tensor * x    = n0->src[0];
    const ggml_tensor * post = n1->src[0] == n0 ? n1->src[1] : n1->src[0];
    const ggml_tensor * res  = n2->src[0] == n1 ? n2->src[1] : n2->src[0];
    const ggml_tensor * gam  = n4->src[0] == n3 ? n4->src[1] : n4->src[0];
    if (vec || x == nullptr || post == nullptr || res == nullptr || gam == nullptr || n2->src[0] == n2->src[1]) {
        return false;
    }
    // every external operand must be a materialized tensor outside the chain (no ADD(n1,n1), ADD(n1,n0), MUL(n3,n3), ...)
    for (const ggml_tensor * t : { x, post, res, gam }) {
        if (t == n0 || t == n1 || t == n2 || t == n3 || t == n4) {
            return false;
        }
    }
    if (n0->src[0] != x) {
        return false;
    }
    for (const ggml_tensor * t : { x, post, res, gam, n2, n4 }) {
        if (t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t)) {
            return false;
        }
    }
    const int64_t nc = n2->ne[0];
    if (nc < 1024 || nc > (1 << 24) || ggml_nrows(n2) > (1 << 24) || !ggml_are_same_shape(x, n2) || !ggml_are_same_shape(res, n2) ||
            !ggml_are_same_shape(n4, n2) || post->ne[0] != nc || ggml_nrows(post) != 1 || gam->ne[0] != nc || ggml_nrows(gam) != 1 ||
            n0->ne[2] != 1 || n0->ne[3] != 1) {
        return false;
    }
    // x, res: the sum may alias them exactly; the normed output may alias nothing it reads late (sum, gamma)
    return g15_range_disjoint_or_same(n2, x, true) && g15_range_disjoint_or_same(n2, res, true) &&
           g15_range_disjoint_or_same(n2, post, false) && g15_range_disjoint_or_same(n2, gam, false) &&
           g15_range_disjoint_or_same(n4, n2, false) && g15_range_disjoint_or_same(n4, gam, false) &&
           g15_range_disjoint_or_same(n4, post, false) && g15_range_disjoint_or_same(n4, x, true) &&
           g15_range_disjoint_or_same(n4, res, true);
}

void ggml_cuda_g15_sandwich(ggml_backend_cuda_context & ctx, ggml_tensor * n0, ggml_tensor * n1, ggml_tensor * n2,
                            ggml_tensor * n3, ggml_tensor * n4, void * q8_dst, ggml_type q8_type) {
    const ggml_tensor * post = n1->src[0] == n0 ? n1->src[1] : n1->src[0];
    const ggml_tensor * res  = n2->src[0] == n1 ? n2->src[1] : n2->src[0];
    const ggml_tensor * gam  = n4->src[0] == n3 ? n4->src[1] : n4->src[0];
    float eps1 = 0.0f, eps2 = 0.0f;
    memcpy(&eps1, n0->op_params, sizeof(float));
    memcpy(&eps2, n3->op_params, sizeof(float));
    const int ncols        = (int) n2->ne[0];
    const int ncols_padded = (int) GGML_PAD(n2->ne[0], MATRIX_ROW_PADDING);
    const dim3 grid((unsigned int) ggml_nrows(n2), 1, 1);
    const dim3 block(1024, 1, 1);
    const ggml_cuda_kernel_launch_params lp = {grid, block, 32 * sizeof(float), ctx.stream()};
    const float * x = (const float *) n0->src[0]->data;
    block_q8_1 * q8 = (block_q8_1 *) q8_dst;
    if (q8 == nullptr) {
        ggml_cuda_kernel_launch(g15_sandwich_f32<0>, lp, x, (const float *) post->data, (const float *) res->data, (float *) n2->data,
                                (const float *) gam->data, (float *) n4->data, (block_q8_1 *) nullptr, ncols, ncols_padded, eps1, eps2);
    } else if (q8_type == GGML_TYPE_IQ4_XS) {
        ggml_cuda_kernel_launch(g15_sandwich_f32<2>, lp, x, (const float *) post->data, (const float *) res->data, (float *) n2->data,
                                (const float *) gam->data, (float *) n4->data, q8, ncols, ncols_padded, eps1, eps2);
    } else {
        ggml_cuda_kernel_launch(g15_sandwich_f32<1>, lp, x, (const float *) post->data, (const float *) res->data, (float *) n2->data,
                                (const float *) gam->data, (float *) n4->data, q8, ncols, ncols_padded, eps1, eps2);
    }
}

// ---- 2/3. gated activation that also emits the consumer's q8_1 activation -------------------------------------------
template <int mode, int q8_mode>
static __global__ void g15_ew_q8_f32(const float * a, const float * b, float * dst, block_q8_1 * q8,
                                     const int ncols, const int ncols_padded) {
    constexpr int block_size = 256;
    ggml_cuda_pdl_lc();
    const int64_t row  = blockIdx.x;
    const int     tid  = threadIdx.x;
    const int     lane = tid % QK8_1;
    a += row*ncols; b += row*ncols; dst += row*ncols;
    block_q8_1 * y = q8 + row*(ncols_padded/QK8_1);
    ggml_cuda_pdl_sync();
    for (int col = tid; col - lane < ncols_padded; col += block_size) {
        float xi = 0.0f;
        if (col < ncols) {
            // same expressions as unary_gated_op_kernel<op_silu / op_sigmoid>: op(x) * g
            const float v = a[col];
            const float o = mode == 0 ? ggml_cuda_op_silu_single(v) : ggml_cuda_op_sigmoid_single(v);
            xi = o * b[col];
            dst[col] = xi;
        }
        float amax = fabsf(xi);
        amax = warp_reduce_max<QK8_1>(amax);
        const float  d = amax / 127.0f;
        const int8_t q = amax == 0.0f ? 0 : roundf(xi / d);
        const int ib = col / QK8_1;
        if constexpr (q8_mode == 2) {
            y[ib].qs[2*(lane % 16) + lane/16] = q;
        } else {
            y[ib].qs[lane] = q;
        }
        const float qsum = warp_reduce_sum<QK8_1>((float) q);
        if (lane == 0) {
            y[ib].ds = make_half2(d, d * qsum);
        }
    }
}

bool ggml_cuda_g15_ew_ok(const ggml_tensor * a, const ggml_tensor * b, const ggml_tensor * out) {
    for (const ggml_tensor * t : { a, b, out }) {
        if (t == nullptr || t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t)) {
            return false;
        }
    }
    if (a == out || b == out || !ggml_are_same_shape(a, b) || !ggml_are_same_shape(a, out) || a->ne[0] > (1 << 24) || ggml_nrows(a) > (1 << 24)) {
        return false;
    }
    // each element is read then written by one thread: out may alias an input exactly, nothing partially
    return g15_range_disjoint_or_same(out, a, true) && g15_range_disjoint_or_same(out, b, true);
}

void ggml_cuda_g15_ew_q8(ggml_backend_cuda_context & ctx, int mode, const ggml_tensor * a, const ggml_tensor * b,
                         ggml_tensor * out, void * q8_dst, ggml_type q8_type) {
    const int ncols        = (int) out->ne[0];
    const int ncols_padded = (int) GGML_PAD(out->ne[0], MATRIX_ROW_PADDING);
    const dim3 grid((unsigned int) ggml_nrows(out), 1, 1);
    const ggml_cuda_kernel_launch_params lp = {grid, dim3(256, 1, 1), 0, ctx.stream()};
    block_q8_1 * q8 = (block_q8_1 *) q8_dst;
    const float * pa = (const float *) a->data;
    const float * pb = (const float *) b->data;
    float * po = (float *) out->data;
    if (mode == 0) {
        if (q8_type == GGML_TYPE_IQ4_XS) ggml_cuda_kernel_launch(g15_ew_q8_f32<0, 2>, lp, pa, pb, po, q8, ncols, ncols_padded);
        else                             ggml_cuda_kernel_launch(g15_ew_q8_f32<0, 1>, lp, pa, pb, po, q8, ncols, ncols_padded);
    } else {
        if (q8_type == GGML_TYPE_IQ4_XS) ggml_cuda_kernel_launch(g15_ew_q8_f32<1, 2>, lp, pa, pb, po, q8, ncols, ncols_padded);
        else                             ggml_cuda_kernel_launch(g15_ew_q8_f32<1, 1>, lp, pa, pb, po, q8, ncols, ncols_padded);
    }
}
