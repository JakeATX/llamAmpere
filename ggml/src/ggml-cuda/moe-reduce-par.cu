#include "ggml-defaults.h"
#include "moe-reduce-par.cuh"

#include <atomic>
#include <climits>
#include <cstdlib>

#define MOE_REDUCE_PAR_KP       16 // products per output: K <= 16, padded with +0 lanes as in the 32-lane butterfly
#define MOE_REDUCE_PAR_BLOCK    64
#define MOE_REDUCE_PAR_MAX_ROWS 8

static __device__ __forceinline__ float4 mrp_add(const float4 x, const float4 y) {
    return make_float4(__fadd_rn(x.x, y.x), __fadd_rn(x.y, y.y), __fadd_rn(x.z, y.z), __fadd_rn(x.w, y.w));
}

// grid (ceil(E/4 / block), T); a/b/w strides in floats; q: a factor ahead of w with its strides, or null
template <bool has_add, bool has_scale>
static __global__ void __launch_bounds__(MOE_REDUCE_PAR_BLOCK)
k_moe_reduce_par(const float * __restrict__ a, const float * __restrict__ b, const float * __restrict__ w,
                 float * __restrict__ dst, const int E4, const int K, const int64_t a_s1, const int64_t a_s2,
                 const int64_t b_s1, const int64_t b_s2, const int64_t w_s1, const int64_t w_s2, const int64_t d_s1,
                 const float * __restrict__ q, const int64_t q_s1, const int64_t q_s2) {
    const int e4 = blockIdx.x*blockDim.x + threadIdx.x;
    const int t  = blockIdx.y;
    ggml_cuda_pdl_sync();
    if (e4 >= E4) {
        return;
    }
    const float * at = a + t*a_s2 + 4*e4;
    const float * bt = has_add ? b + t*b_s2 + 4*e4 : nullptr;

    float4 va[MOE_REDUCE_PAR_KP];
    float4 vb[MOE_REDUCE_PAR_KP];
    float  wk[MOE_REDUCE_PAR_KP];
    float  qk[MOE_REDUCE_PAR_KP];
#pragma unroll
    for (int k = 0; k < MOE_REDUCE_PAR_KP; ++k) {
        if (k < K) {
            va[k] = *(const float4 *) (at + k*a_s1);
            if constexpr (has_add) {
                vb[k] = *(const float4 *) (bt + k*b_s1);
            }
            wk[k] = w[t*w_s2 + k*w_s1];
            if constexpr (has_scale) {
                qk[k] = q[t*q_s2 + k*q_s1];
            }
        }
    }
    ggml_cuda_pdl_lc();

    // lane k of reduce_rows_f32's 32-thread block holds 0.0f + (bank0 + bank1) * w_k (its first add turns -0 into +0),
    // lanes >= K hold +0
    float4 r[MOE_REDUCE_PAR_KP];
#pragma unroll
    for (int k = 0; k < MOE_REDUCE_PAR_KP; ++k) {
        if (k < K) {
            float4 s = va[k];
            if constexpr (has_add) {
                s = mrp_add(va[k], vb[k]);
            }
            if constexpr (has_scale) {
                s = make_float4(__fmul_rn(s.x, qk[k]), __fmul_rn(s.y, qk[k]), __fmul_rn(s.z, qk[k]), __fmul_rn(s.w, qk[k]));
            }
            const float4 p = make_float4(__fmul_rn(s.x, wk[k]), __fmul_rn(s.y, wk[k]), __fmul_rn(s.z, wk[k]), __fmul_rn(s.w, wk[k]));
            r[k] = mrp_add(make_float4(0.0f, 0.0f, 0.0f, 0.0f), p);
        } else {
            r[k] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    }
    // warp_reduce_sum seen from lane 0: the offset-16 step adds +0 (no-op on these values), then 8, 4, 2, 1
#pragma unroll
    for (int off = MOE_REDUCE_PAR_KP/2; off > 0; off >>= 1) {
#pragma unroll
        for (int l = 0; l < off; ++l) {
            r[l] = mrp_add(r[l], r[l + off]);
        }
    }
    *(float4 *) (dst + t*d_s1 + 4*e4) = r[0];
}

static bool mrp_f32_contig(const ggml_tensor * t) {
    return t && t->type == GGML_TYPE_F32 && ggml_is_contiguous(t);
}

static bool mrp_aligned(const ggml_tensor * t) {
    return t->data && ((uintptr_t) t->data) % 16 == 0;
}

// t = MUL(x, f) with a factor f [1, K, T] for each expert, in either order: the product commutes
static bool mrp_split(const ggml_tensor * t, const ggml_tensor *& x, const ggml_tensor *& f) {
    for (int s = 0; s < 2; ++s) {
        const ggml_tensor * a = t->src[s];
        const ggml_tensor * b = t->src[1 - s];
        if (mrp_f32_contig(a) && ggml_are_same_shape(a, t) && mrp_f32_contig(b) && b->ne[0] == 1 && b->ne[1] == t->ne[1] &&
                b->ne[2] == t->ne[2] && b->ne[3] == 1) {
            x = a;
            f = b;
            return true;
        }
    }
    return false;
}

// GGML_CUDA_MOE_REDUCE_SCALE (0 = off): one factor per expert ahead of the router weight (files that scale the output of the experts, as Gemma 4)
// joins the launch. The two products are rounded one after the other as the MUL kernel does it: the same bits
static bool mrp_scale_on() {
    static const bool on = [] { const char * e = getenv("GGML_CUDA_MOE_REDUCE_SCALE"); return e && *e ? atoi(e) != 0 : !ggml_defaults_legacy(); }();
    return on;
}

int ggml_cuda_match_moe_reduce_par(const ggml_cgraph * cgraph, const int i, const int nsm, ggml_cuda_moe_reduce_par_match & m) {
    const ggml_tensor * first = cgraph->nodes[i];
    const bool has_add = first->op == GGML_OP_ADD;
    if (!has_add && first->op != GGML_OP_MUL) {
        return 0;
    }
    const bool has_scale = !has_add && mrp_scale_on() && i + 1 < cgraph->n_nodes && cgraph->nodes[i + 1]->op == GGML_OP_MUL &&
            (cgraph->nodes[i + 1]->src[0] == first || cgraph->nodes[i + 1]->src[1] == first);
    const int n = has_add || has_scale ? 6 : 5;
    if (cgraph->n_nodes - i < n) {
        return 0;
    }
    const ggml_tensor * mul  = cgraph->nodes[i + n - 5];
    const ggml_tensor * perm = cgraph->nodes[i + n - 4];
    const ggml_tensor * cont = cgraph->nodes[i + n - 3];
    ggml_tensor *       sum  = cgraph->nodes[i + n - 2];
    const ggml_tensor * out  = cgraph->nodes[i + n - 1];
    if (mul->op != GGML_OP_MUL || perm->op != GGML_OP_PERMUTE || cont->op != GGML_OP_CONT || sum->op != GGML_OP_SUM_ROWS ||
            out->op != GGML_OP_RESHAPE) {
        return 0;
    }
    if (mul->view_src || !mrp_f32_contig(mul) || mul->ne[3] != 1) {
        return 0;
    }
    const int64_t E = mul->ne[0], K = mul->ne[1], T = mul->ne[2];
    if (E <= 0 || E % 4 != 0 || K < 2 || K > MOE_REDUCE_PAR_KP || T < 1 || T > MOE_REDUCE_PAR_MAX_ROWS ||
            E > INT_MAX / (K*T)) {
        return 0;
    }
    // MUL(experts, w) with w [1, K, T] broadcast over the channels
    const ggml_tensor * experts = nullptr;
    const ggml_tensor * w       = nullptr;
    if (!mrp_split(mul, experts, w)) {
        return 0;
    }
    const ggml_tensor * a = experts;
    const ggml_tensor * b = nullptr;
    const ggml_tensor * q = nullptr;
    if (has_scale && (experts != first || first->view_src || !mrp_split(first, a, q) || !q->data || (uintptr_t) q->data % sizeof(float))) {
        return 0;
    }
    if (has_add) {
        if (first->view_src || experts != first || !mrp_f32_contig(first->src[0]) || !mrp_f32_contig(first->src[1]) ||
                !ggml_are_same_shape(first->src[0], first) || !ggml_are_same_shape(first->src[1], first) ||
                !ggml_are_same_shape(first, mul)) {
            return 0;
        }
        a = first->src[0];
        b = first->src[1];
    }
    for (int axis = 0; axis < 4; ++axis) {
        if (ggml_get_op_params_i32(perm, axis) != (axis < 2 ? 1 - axis : axis)) {
            return 0;
        }
    }
    if (perm->src[0] != mul || perm->view_src != mul || perm->view_offs != 0 || perm->data != mul->data ||
            perm->type != GGML_TYPE_F32 || perm->ne[0] != K || perm->ne[1] != E || perm->ne[2] != T || perm->ne[3] != 1 ||
            perm->nb[0] != mul->nb[1] || perm->nb[1] != mul->nb[0] || perm->nb[2] != mul->nb[2] ||
            cont->src[0] != perm || cont->view_src || cont->ne[3] != 1 || sum->src[0] != cont || sum->view_src ||
            out->src[0] != sum || out->data != sum->data ||
            !mrp_f32_contig(cont) || !mrp_f32_contig(sum) || cont->ne[0] != K || cont->ne[1] != E || cont->ne[2] != T ||
            sum->ne[0] != 1 || sum->ne[1] != E || sum->ne[2] != T || sum->ne[3] != 1 ||
            out->type != GGML_TYPE_F32 || out->view_src != sum || out->view_offs != 0 || !ggml_is_contiguous(out) ||
            out->ne[0] != E || out->ne[1] != T || out->ne[2] != 1 || out->ne[3] != 1) {
        return 0;
    }
    // sum_rows_f32_cuda takes its 32-thread branch (whose order the kernel repeats) only for nrows / nsm >= 2
    if (nsm <= 0 || (E*T) / nsm < 2) {
        return 0;
    }
    if (!mrp_aligned(a) || (b && !mrp_aligned(b)) || !mrp_aligned(sum) || !w->data || (uintptr_t) w->data % sizeof(float)) {
        return 0;
    }
    const ggml_op ops[] = { has_scale ? GGML_OP_MUL : GGML_OP_ADD, GGML_OP_MUL, GGML_OP_PERMUTE, GGML_OP_CONT, GGML_OP_SUM_ROWS, GGML_OP_RESHAPE };
    // set_output(RESHAPE) also exposes its SUM_ROWS storage; the fused write produces both aliases
    const int outputs[2] = { i + n - 2, i + n - 1 };
    if (!ggml_can_fuse_subgraph(cgraph, i, n, ops + (n == 6 ? 0 : 1), outputs, 2)) {
        return 0;
    }
    m.a       = a;
    m.b       = b;
    m.weights = w;
    m.scale   = q;
    m.dst     = sum;
    m.n_nodes = n;
    return n;
}

void ggml_cuda_op_moe_reduce_par(ggml_backend_cuda_context & ctx, const ggml_cuda_moe_reduce_par_match & m) {
    const int64_t E = m.dst->ne[1], T = m.dst->ne[2];
    const int     K = (int) m.weights->ne[1];
    const int     E4 = (int) (E / 4);
    const int64_t fs = (int64_t) sizeof(float);
    const dim3 grid((E4 + MOE_REDUCE_PAR_BLOCK - 1) / MOE_REDUCE_PAR_BLOCK, (unsigned) T, 1);
    const ggml_cuda_kernel_launch_params lp(grid, dim3(MOE_REDUCE_PAR_BLOCK, 1, 1), 0, ctx.stream());
    const float * a = (const float *) m.a->data;
    const float * w = (const float *) m.weights->data;
    float * dst = (float *) m.dst->data;
    const int64_t w_s1 = m.weights->nb[1] / fs, w_s2 = m.weights->nb[2] / fs;
    if (m.b) {
        ggml_cuda_kernel_launch(k_moe_reduce_par<true, false>, lp, a, (const float *) m.b->data, w, dst, E4, K,
            (int64_t) (m.a->nb[1] / fs), (int64_t) (m.a->nb[2] / fs), (int64_t) (m.b->nb[1] / fs), (int64_t) (m.b->nb[2] / fs),
            w_s1, w_s2, (int64_t) E, (const float *) nullptr, (int64_t) 0, (int64_t) 0);
    } else if (m.scale) {
        ggml_cuda_kernel_launch(k_moe_reduce_par<false, true>, lp, a, (const float *) nullptr, w, dst, E4, K,
            (int64_t) (m.a->nb[1] / fs), (int64_t) (m.a->nb[2] / fs), (int64_t) 0, (int64_t) 0, w_s1, w_s2, (int64_t) E,
            (const float *) m.scale->data, (int64_t) (m.scale->nb[1] / fs), (int64_t) (m.scale->nb[2] / fs));
        static std::atomic<bool> told{false};
        if (!told.exchange(true)) {
            GGML_LOG_WARN("[MOE_REDUCE_SCALE] the scale and the router weight of the experts and their sum in one launch (first: %lld channels, %d experts, %lld rows); GGML_CUDA_MOE_REDUCE_SCALE=0 turns it off\n",
                          (long long) E, K, (long long) T);
        }
    } else {
        ggml_cuda_kernel_launch(k_moe_reduce_par<false, false>, lp, a, (const float *) nullptr, w, dst, E4, K,
            (int64_t) (m.a->nb[1] / fs), (int64_t) (m.a->nb[2] / fs), (int64_t) 0, (int64_t) 0, w_s1, w_s2, (int64_t) E,
            (const float *) nullptr, (int64_t) 0, (int64_t) 0);
    }
    static std::atomic<bool> logged{false};
    if (!logged.exchange(true)) {
        GGML_LOG_INFO("%s: GGML_CUDA_MOE_REDUCE_PAR engaged: %s expert sum, %lld ch x %d experts x %lld token(s)\n", __func__,
                      m.b ? "two-bank" : "one-bank", (long long) E, K, (long long) T);
    }
}
