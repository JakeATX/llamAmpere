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
#include <cstring>
#include <cstdio>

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

// Same arithmetic and order as g15_sandwich_f32, for rows of at most NPT * 1024 (padded) columns: each thread keeps its x and
// sum values in registers and the column loops are unrolled, so every pass issues its loads at once instead of one per trip.
// The per-thread sums, the block reductions and every expression are unchanged; the FMAs are spelled out because the guarded,
// unrolled loops otherwise compile to FMUL + FADD where g15_sandwich_f32 gets one FFMA (also for the two rms scales).
template <int q8_mode, int NPT>
static __global__ void __launch_bounds__(1024, 1) g15_sandwich_reg_f32(const float * x, const float * post, const float * res, float * sum,
                                            const float * gamma, float * dst, block_q8_1 * q8,
                                            const int ncols, const int ncols_padded, const float eps1, const float eps2) {
    constexpr int block_size = 1024;
    ggml_cuda_pdl_lc();
    const int64_t row = blockIdx.x;
    const int     tid = threadIdx.x;
    x += row*ncols; res += row*ncols; sum += row*ncols; dst += row*ncols;

    extern __shared__ float s_sum[];
    float xr[NPT];
    float sr[NPT];
    ggml_cuda_pdl_sync();
#pragma unroll
    for (int k = 0; k < NPT; ++k) {
        const int col = tid + k*block_size;
        xr[k] = col < ncols ? x[col] : 0.0f;
    }
    float tmp = 0.0f;
#pragma unroll
    for (int k = 0; k < NPT; ++k) {
        if (tid + k*block_size < ncols) {
            tmp = __fmaf_rn(xr[k], xr[k], tmp);
        }
    }
    tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum);
    // g15_sandwich_f32 compiles tmp / ncols + eps to FFMA(tmp, rcp(ncols), eps) (fast-math division = multiply by the approx
    // reciprocal, then contracted); here the unrolled body left scale2 as FMUL + FADD, a 1-ulp scale2 difference -> 1-ulp dst
    // differences in ~11% of the normed values (the 0.00083 KLD). Spell both FMAs out so the result does not depend on contraction.
    const float inv_n  = 1.0f / (float) ncols;
    const float scale1 = rsqrtf(__fmaf_rn(tmp, inv_n, eps1));
    __syncthreads(); // s_sum is reused by the next block_reduce

    float pr[NPT];
    float rr[NPT];
#pragma unroll
    for (int k = 0; k < NPT; ++k) {
        const int col = tid + k*block_size;
        pr[k] = col < ncols ? post[col] : 0.0f;
        rr[k] = col < ncols ? res[col]  : 0.0f;
    }
    tmp = 0.0f;
#pragma unroll
    for (int k = 0; k < NPT; ++k) {
        const int col = tid + k*block_size;
        if (col < ncols) {
            const float xi = __fmaf_rn(scale1 * xr[k], pr[k], rr[k]);
            sum[col] = xi;
            sr[k] = xi;
            tmp = __fmaf_rn(xi, xi, tmp);
        } else {
            sr[k] = 0.0f;
        }
    }
    tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum);
    const float scale2 = rsqrtf(__fmaf_rn(tmp, inv_n, eps2));

    float gr[NPT];
#pragma unroll
    for (int k = 0; k < NPT; ++k) {
        const int col = tid + k*block_size;
        gr[k] = col < ncols ? gamma[col] : 0.0f;
    }
    if constexpr (q8_mode == 0) {
#pragma unroll
        for (int k = 0; k < NPT; ++k) {
            const int col = tid + k*block_size;
            if (col < ncols) {
                dst[col] = scale2 * sr[k] * gr[k];
            }
        }
    } else {
        const int    lane = tid % QK8_1;
        block_q8_1 * y    = q8 + row*(ncols_padded/QK8_1);
#pragma unroll
        for (int k = 0; k < NPT; ++k) {
            const int col = tid + k*block_size;
            if (col - lane >= ncols_padded) {
                break;
            }
            float xi = 0.0f;
            if (col < ncols) {
                xi = scale2 * sr[k] * gr[k];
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

template <int NPT>
static void g15_sandwich_reg_launch(const ggml_cuda_kernel_launch_params & lp, int q8_mode, const float * x, const float * post,
                                    const float * res, float * sum, const float * gam, float * dst, block_q8_1 * q8,
                                    int ncols, int ncols_padded, float eps1, float eps2) {
    if (q8_mode == 0) {
        ggml_cuda_kernel_launch(g15_sandwich_reg_f32<0, NPT>, lp, x, post, res, sum, gam, dst, (block_q8_1 *) nullptr, ncols, ncols_padded, eps1, eps2);
    } else if (q8_mode == 2) {
        ggml_cuda_kernel_launch(g15_sandwich_reg_f32<2, NPT>, lp, x, post, res, sum, gam, dst, q8, ncols, ncols_padded, eps1, eps2);
    } else {
        ggml_cuda_kernel_launch(g15_sandwich_reg_f32<1, NPT>, lp, x, post, res, sum, gam, dst, q8, ncols, ncols_padded, eps1, eps2);
    }
}

static int g15_sandwich_reg_mode() {
    // default 1 (bit-identical to g15_sandwich_f32: in-graph shadow check 0 mismatches, whole-model KLD 0.000000); =0 off, =2 diagnostic
    static const int m = [] { const char * e = getenv("GGML_CUDA_G15_SW_REG"); return e && *e ? atoi(e) : 1; }();
    return m;
}
static bool g15_sandwich_reg_enabled() {
    return g15_sandwich_reg_mode() == 1;
}

// [W3-SWCHK] GGML_CUDA_G15_SW_REG=2 (diagnostic): run the register kernel on private copies of x/res (same alias pattern)
// beside the default kernel, compare sum/dst/q8 bytes on the device and report mismatches through mapped host memory.
struct g15_swchk_state {
    unsigned long long calls;
    unsigned long long bad_sum, bad_dst, bad_q8;
    int   first_row, first_col, first_what, alias;
    float a, b, x, r;
};
static __global__ void g15_swchk_cmp(const float * sum_a, const float * sum_b, const float * dst_a, const float * dst_b,
                                     const uint8_t * q8_a, const uint8_t * q8_b, int64_t n, int ncols, int64_t nq,
                                     const float * xs, const float * rs, int alias, g15_swchk_state * st) {
    const int64_t i = (int64_t) blockIdx.x*blockDim.x + threadIdx.x;
    if (i == 0) {
        atomicAdd(&st->calls, 1ull);
    }
    for (int64_t k = i; k < n; k += (int64_t) gridDim.x*blockDim.x) {
        const bool bs = __float_as_uint(sum_a[k]) != __float_as_uint(sum_b[k]);
        const bool bd = __float_as_uint(dst_a[k]) != __float_as_uint(dst_b[k]);
        if (bs || bd) {
            const unsigned long long prev = atomicAdd(bs ? &st->bad_sum : &st->bad_dst, 1ull);
            if (bs && bd) {
                atomicAdd(&st->bad_dst, 1ull);
            }
            if (prev == 0 && atomicCAS(&st->first_what, 0, bs ? 1 : 2) == 0) {
                st->first_row = (int) (k / ncols); st->first_col = (int) (k % ncols); st->alias = alias;
                st->a = bs ? sum_a[k] : dst_a[k]; st->b = bs ? sum_b[k] : dst_b[k]; st->x = xs[k]; st->r = rs[k];
            }
        }
    }
    for (int64_t k = i; k < nq; k += (int64_t) gridDim.x*blockDim.x) {
        if (q8_a[k] != q8_b[k]) {
            atomicAdd(&st->bad_q8, 1ull);
        }
    }
}
static g15_swchk_state * g15_swchk_host() {
    static g15_swchk_state * h = [] {
        g15_swchk_state * p = nullptr;
        CUDA_CHECK(cudaHostAlloc((void **) &p, sizeof(g15_swchk_state), cudaHostAllocMapped));
        memset(p, 0, sizeof(*p));
        std::atexit([] {
            const g15_swchk_state * s = g15_swchk_host();
            fprintf(stderr, "[W3-SWCHK] exit: calls %llu bad sum %llu dst %llu q8 %llu first what %d row %d col %d alias %d a %.9g b %.9g x %.9g r %.9g\n",
                    s->calls, s->bad_sum, s->bad_dst, s->bad_q8, s->first_what, s->first_row, s->first_col, s->alias, s->a, s->b, s->x, s->r);
        });
        return p;
    }();
    return h;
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
    const int q8_mode = q8 == nullptr ? 0 : (q8_type == GGML_TYPE_IQ4_XS ? 2 : 1);
    const int npt = (ncols_padded + 1023) / 1024;
    if (g15_sandwich_reg_mode() == 2 && npt >= 5 && npt <= 8) {
        // shadow copies: x and res are read by both kernels, the default kernel may overwrite them (sum/dst alias)
        const int64_t n = (int64_t) ncols * ggml_nrows(n2);
        const size_t  nq = q8 ? (size_t) ggml_nrows(n2) * (ncols_padded/QK8_1) * sizeof(block_q8_1) : 0;
        ggml_cuda_pool_alloc<float>   xs(ctx.pool(), n), rs(ctx.pool(), n), ss(ctx.pool(), n), ds(ctx.pool(), n);
        ggml_cuda_pool_alloc<uint8_t> qs(ctx.pool(), nq ? nq : 1);
        const float * rp = (const float *) res->data;
        CUDA_CHECK(cudaMemcpyAsync(xs.get(), x,  n*sizeof(float), cudaMemcpyDeviceToDevice, ctx.stream()));
        CUDA_CHECK(cudaMemcpyAsync(rs.get(), rp, n*sizeof(float), cudaMemcpyDeviceToDevice, ctx.stream()));
        const bool s_x = n2->data == (void *) x, s_r = n2->data == (const void *) rp;
        const bool d_x = n4->data == (void *) x, d_r = n4->data == (const void *) rp;
        const int alias = (s_x ? 1 : 0) | (s_r ? 2 : 0) | (d_x ? 4 : 0) | (d_r ? 8 : 0) | (x == rp ? 16 : 0);
        float * x2 = xs.get();
        float * r2 = x == rp ? xs.get() : rs.get();
        float * s2 = s_x ? x2 : s_r ? r2 : ss.get();
        float * d2 = d_x ? x2 : d_r ? r2 : ds.get();
        const float * pp = (const float *) post->data;
        const float * gp = (const float *) gam->data;
        block_q8_1 * q2 = q8 ? (block_q8_1 *) qs.get() : nullptr;
        switch (npt) {
            case 5: g15_sandwich_reg_launch<5>(lp, q8_mode, x2, pp, r2, s2, gp, d2, q2, ncols, ncols_padded, eps1, eps2); break;
            case 6: g15_sandwich_reg_launch<6>(lp, q8_mode, x2, pp, r2, s2, gp, d2, q2, ncols, ncols_padded, eps1, eps2); break;
            case 7: g15_sandwich_reg_launch<7>(lp, q8_mode, x2, pp, r2, s2, gp, d2, q2, ncols, ncols_padded, eps1, eps2); break;
            default: g15_sandwich_reg_launch<8>(lp, q8_mode, x2, pp, r2, s2, gp, d2, q2, ncols, ncols_padded, eps1, eps2); break;
        }
        // keep the original inputs for the report (x2/r2 may now hold sum/dst)
        ggml_cuda_pool_alloc<float> xo(ctx.pool(), n), ro(ctx.pool(), n);
        CUDA_CHECK(cudaMemcpyAsync(xo.get(), x,  n*sizeof(float), cudaMemcpyDeviceToDevice, ctx.stream()));
        CUDA_CHECK(cudaMemcpyAsync(ro.get(), rp, n*sizeof(float), cudaMemcpyDeviceToDevice, ctx.stream()));
        if (q8 == nullptr) {
            ggml_cuda_kernel_launch(g15_sandwich_f32<0>, lp, x, pp, rp, (float *) n2->data, gp, (float *) n4->data, (block_q8_1 *) nullptr, ncols, ncols_padded, eps1, eps2);
        } else if (q8_type == GGML_TYPE_IQ4_XS) {
            ggml_cuda_kernel_launch(g15_sandwich_f32<2>, lp, x, pp, rp, (float *) n2->data, gp, (float *) n4->data, q8, ncols, ncols_padded, eps1, eps2);
        } else {
            ggml_cuda_kernel_launch(g15_sandwich_f32<1>, lp, x, pp, rp, (float *) n2->data, gp, (float *) n4->data, q8, ncols, ncols_padded, eps1, eps2);
        }
        g15_swchk_state * st = nullptr;
        CUDA_CHECK(cudaHostGetDevicePointer((void **) &st, g15_swchk_host(), 0));
        g15_swchk_cmp<<<64, 256, 0, ctx.stream()>>>((const float *) n2->data, s2, (const float *) n4->data, d2,
            (const uint8_t *) q8, (const uint8_t *) qs.get(), n, ncols, (int64_t) nq, xo.get(), ro.get(), alias, st);
        CUDA_CHECK(cudaGetLastError());
        static int64_t ncall = 0;
        if ((++ncall & 1023) == 0) {
            const volatile g15_swchk_state * h = g15_swchk_host();
            GGML_LOG_INFO("[W3-SWCHK] host call %lld: kernel calls %llu bad sum %llu dst %llu q8 %llu first what %d row %d col %d alias %d a %.9g b %.9g\n",
                          (long long) ncall, h->calls, h->bad_sum, h->bad_dst, h->bad_q8, h->first_what, h->first_row, h->first_col, h->alias, h->a, h->b);
        }
        return;
    }
    if (g15_sandwich_reg_enabled() && npt >= 5 && npt <= 8) {
        const float * pp = (const float *) post->data;
        const float * rp = (const float *) res->data;
        const float * gp = (const float *) gam->data;
        float * sp = (float *) n2->data;
        float * dp = (float *) n4->data;
        switch (npt) {
            case 5: g15_sandwich_reg_launch<5>(lp, q8_mode, x, pp, rp, sp, gp, dp, q8, ncols, ncols_padded, eps1, eps2); return;
            case 6: g15_sandwich_reg_launch<6>(lp, q8_mode, x, pp, rp, sp, gp, dp, q8, ncols, ncols_padded, eps1, eps2); return;
            case 7: g15_sandwich_reg_launch<7>(lp, q8_mode, x, pp, rp, sp, gp, dp, q8, ncols, ncols_padded, eps1, eps2); return;
            default: g15_sandwich_reg_launch<8>(lp, q8_mode, x, pp, rp, sp, gp, dp, q8, ncols, ncols_padded, eps1, eps2); return;
        }
    }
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
