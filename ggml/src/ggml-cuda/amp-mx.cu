// See amp-mx.cuh
#include "amp-mx.cuh"
#include "amp-mm2-kernel.cuh"
#include "amp-mm.cuh"
#include "amp-mm2.cuh"
#include "ggml-defaults.h"
#include "moe-prefill-var.cuh"
#include "prefill-glue.cuh"
#include "quantize.cuh"

#include <atomic>
#include <climits>
#include <cstdlib>

static bool amp_mx_on(const int cc) {
    static const bool on = [] {
        const char * e = getenv("GGML_CUDA_AMP_MX");
        return e && e[0] ? atoi(e) != 0 : !ggml_defaults_legacy();
    }();
    return on && ggml_cuda_moe_prefill_var_enabled() && ampere_mma_available(cc) && cc >= 800 && cc < 890;
}

static int amp_mx_f16() { // see amp-mx.cuh
    static const int bits = [] {
        const char * e = getenv("GGML_CUDA_AMP_MX_F16");
        return e ? atoi(e) : 0; // off until measured
    }();
    return bits;
}

static bool amp_mx_overlap(const ggml_tensor * a, const ggml_tensor * b) {
    const char * pa = (const char *) a->data;
    const char * pb = (const char *) b->data;
    return pa < pb + ggml_nbytes(b) && pb < pa + ggml_nbytes(a);
}

static bool amp_mx_type(const ggml_type type) {
    return type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K || ggml_cuda_amp_mm8(type);
}

bool ggml_cuda_moe_few_rows(const int64_t n_used, const int64_t n_tok, const int64_t n_experts) {
    static const int least = [] {
        const char * e = getenv("GGML_CUDA_MOE_PF_ROWS");
        return e && e[0] ? atoi(e) : ggml_defaults_legacy() ? 0 : 18;
    }();
    return n_used*n_tok < least*n_experts;
}

// The shapes the kernels take
static bool amp_mx_supported(const ggml_backend_cuda_context & ctx, const ggml_tensor * dst, amp_mx_is_local_fn is_local) {
    if (dst->op != GGML_OP_MUL_MAT_ID || dst->src[3] != nullptr) {
        return false;
    }
    const ggml_tensor * w   = dst->src[0];
    const ggml_tensor * x   = dst->src[1];
    const ggml_tensor * ids = dst->src[2];
    if (!w || !x || !ids || !amp_mx_type(w->type) || x->type != GGML_TYPE_F32 || ids->type != GGML_TYPE_I32 || dst->type != GGML_TYPE_F32) {
        return false;
    }
    const int64_t K = w->ne[0], M = w->ne[1], n_used = ids->ne[0], n_tok = ids->ne[1];
    if (n_tok < 64 || n_used <= 0 || n_used > 64 || n_used*n_tok > 65535 || ids->ne[2]*ids->ne[3] != 1 || // grid of the quantizing launch
            K <= 0 || K % 256 != 0 || K > INT_MAX/2 || M < 128 || M > INT_MAX/2 || w->ne[2] > 1024 || w->ne[3] != 1 ||
            x->ne[0] != K || (x->ne[1] != 1 && x->ne[1] != n_used) || x->ne[2] != n_tok || x->ne[3] != 1 ||
            dst->ne[0] != M || dst->ne[1] != n_used || dst->ne[2] != n_tok || dst->ne[3] != 1 ||
            !ggml_is_contiguous(x) || !ggml_is_contiguous(dst) || w->nb[1] != ggml_row_size(w->type, K) || w->nb[2] != w->nb[1]*M) {
        return false;
    }
    if (ggml_cuda_moe_few_rows(n_used, n_tok, w->ne[2])) {
        return false;
    }
    // Q6_K and Q8_0 have a kernel for tiles of 128 rows only: worth it from tiles that are half full
    if ((w->type == GGML_TYPE_Q6_K || w->type == GGML_TYPE_Q8_0) && n_used*n_tok < 64*w->ne[2]) {
        return false;
    }
    if (!is_local(ctx, w) || !is_local(ctx, x) || !is_local(ctx, ids) || !is_local(ctx, dst)) {
        return false;
    }
    return ((uintptr_t) w->data | (uintptr_t) x->data) % 16 == 0 && ((uintptr_t) ids->data | ids->nb[0] | ids->nb[1]) % 4 == 0;
}

static bool amp_mx_ready(const ggml_backend_cuda_context & ctx) {
    return amp_mx_on(ggml_cuda_info().devices[ctx.device].cc) && ctx.curr_stream_no == 0 && !ctx.scratch_borrowed && ctx.stream_context().concurrent_events.empty();
}

template <typename T, int OUT>
static void amp_mx_launch(const amp_mm_args & a, amp_mm_experts<OUT> e, const ggml_cuda_moe_route & r, cudaStream_t stream, const int from) { // from: first kind of tile
    typedef amp_mm_experts<OUT> E;
    const int mt = (a.m + 127)/128;
    e.exps = r.exps;
    e.off  = r.off;
    e.rows = r.rows;
    e.cols = r.cols;
    static_assert(AMP_MM_ROWS == 128 && amp_mm2::ROWS == 128 && AMP_MM_COLS == 64 && amp_mm2::COLS == 128, "tiles of the map");
    for (int b = from; b < 3; ++b) {
        e.n_tiles = r.hdr + 1 + b;
        e.tiles   = r.tiles[b];
        const dim3 grid((uint32_t) mt*r.max_tiles[b], 1, 1); // blocks beyond the tiles of the map return at once
        if constexpr (T::conv) {
            static constexpr auto kernel = amp_mm2::kernel<T, E>;
            constexpr int smem = amp_mm2::smem_bytes<T, E>;
            CUDA_SET_SHARED_MEMORY_LIMIT(kernel, smem);
            amp_mm2::kernel<T, E><<<grid, dim3(amp_mm2::NT, 1, 1), smem, stream>>>(a, e);
        } else if (b == 0) {
            static constexpr auto kernel = amp_mm2::kernel<T, E>;
            constexpr int smem = amp_mm2::smem_bytes<T, E>;
            CUDA_SET_SHARED_MEMORY_LIMIT(kernel, smem); // per device
            amp_mm2::kernel<T, E><<<grid, dim3(amp_mm2::NT, 1, 1), smem, stream>>>(a, e);
        } else {
            static constexpr auto kernel = amp_mm_kernel<T, E>;
            constexpr int smem = (int) sizeof(amp_mm_shared<T>) + amp_mm_shared<T>::extra;
            CUDA_SET_SHARED_MEMORY_LIMIT(kernel, smem);
            amp_mm_kernel<T, E><<<grid, dim3(AMP_MM_THREADS, 1, 1), smem, stream>>>(a, e);
        }
        CUDA_CHECK(cudaGetLastError());
    }
}

template <int OUT>
static void amp_mx_run(const ggml_type type, const amp_mm_args & a, const amp_mm_experts<OUT> & e, const ggml_cuda_moe_route & r, cudaStream_t stream, const int from = 0) {
    switch (type) {
        case GGML_TYPE_Q4_K: amp_mx_launch<amp_mm_q4_k,   OUT>(a, e, r, stream, from); break;
        case GGML_TYPE_Q5_K: amp_mx_launch<amp_mm_q5_k,   OUT>(a, e, r, stream, from); break;
        case GGML_TYPE_Q6_K: amp_mx_launch<amp_mm2::q6_k, OUT>(a, e, r, stream, from); break;
        default:             amp_mx_launch<amp_mm2::q8_0, OUT>(a, e, r, stream, from); break;
    }
}

static amp_mm_args amp_mx_args(const ggml_tensor * w, const char * y, const int64_t rows_y, float * dst) {
    amp_mm_args a{};
    a.x     = (const char *) w->data;
    a.nbx   = w->nb[1];
    a.y     = y;
    a.dst   = dst;
    a.ld    = w->ne[1];
    a.m     = (int) w->ne[1];
    a.n     = (int) rows_y;
    a.K     = (int) w->ne[0];
    a.panel = 1;
    return a;
}

// The 8-bit activation of x for the weights w: what an earlier launch left behind, else quantized into buf
static const char * amp_mx_activation(ggml_backend_cuda_context & ctx, const ggml_tensor * w, const ggml_tensor * x, ggml_cuda_pool_alloc<char> & buf) {
    const int64_t K = x->ne[0], rows = x->ne[1]*x->ne[2];
    const char * y = nullptr;
    if (ggml_cuda_prefill_mmq_take(ctx, x, rows, (int) K, K, (int) mmq_get_q8_1_ds_layout(w->type), false, y)) {
        return y;
    }
    ggml_cuda_prefill_assert_not_skipped(ctx, x);
    buf.alloc((size_t) (K/128)*rows*AMP_MM_YCHUNK);
    quantize_mmq_q8_1_cuda((const float *) x->data, nullptr, buf.get(), w->type, K, K, K*rows, K*rows, K, rows, 1, 1, ctx.stream());
    return buf.get();
}

bool ggml_cuda_amp_mx_sum_on() {
    return (amp_mx_f16() & 1) != 0;
}

// Sum of the experts' products of a token, y = AMP_MX_F16_DIV*sum over e of w[e]*x[e], in the order of the F32 kernels. A thread owns 8 values
static __global__ void amp_mx_sum_f16(const half * x, const float * weights, float * y, const int M, const int n_used) {
    const int64_t t = blockIdx.x;
    const int     m = 8*(blockIdx.y*blockDim.x + threadIdx.x);
    if (m >= M) {
        return;
    }
    float sum[8] = {};
    const half *  p = x + t*n_used*M + m;
    const float * w = weights + t*n_used;
    for (int e = 0; e < n_used; ++e) {
        const uint4 v = *reinterpret_cast<const uint4 *>(p + (int64_t) e*M);
        const float f = w[e]*AMP_MX_F16_DIV;
        const uint32_t u[4] = { v.x, v.y, v.z, v.w };
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            sum[2*i]     += f*amp_mm_half0(u[i]);
            sum[2*i + 1] += f*amp_mm_half1(u[i]);
        }
    }
    float4 * const o = reinterpret_cast<float4 *>(y + t*M + m);
    o[0] = make_float4(sum[0], sum[1], sum[2], sum[3]);
    o[1] = make_float4(sum[4], sum[5], sum[6], sum[7]);
}

static void amp_mx_down(ggml_backend_cuda_context & ctx, const ggml_tensor * dst, const char * y, const ggml_cuda_moe_route & r, const ggml_cuda_amp_mx_sum * sum) {
    const ggml_tensor * w = dst->src[0];
    const int M = (int) w->ne[1];
    const amp_mm_args a = amp_mx_args(w, y, dst->src[1]->ne[1]*dst->src[1]->ne[2], (float *) dst->data);
    ggml_cuda_moe_route_zero_skipped(r, dst->src[2], (int) w->ne[2], sum ? M/2 : M, (float *) dst->data, ctx.stream()); // F16: two values per float
    if (sum) {
        amp_mm_experts<AMP_MX_PRODUCT_F16> e{};
        e.nb2 = w->nb[2];
        amp_mx_run(w->type, a, e, r, ctx.stream());
        amp_mx_sum_f16<<<dim3((uint32_t) dst->ne[2], (M + 2047)/2048, 1), 256, 0, ctx.stream()>>>((const half *) dst->data, (const float *) sum->weights->data,
                (float *) sum->dst->data, M, (int) dst->ne[1]);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    amp_mm_experts<AMP_MX_PRODUCT> e{};
    e.nb2 = w->nb[2];
    amp_mx_run(w->type, a, e, r, ctx.stream());
}

static void amp_mx_log(const ggml_tensor * w, const int64_t n_tok, const int nodes) {
    static std::atomic_flag logged = ATOMIC_FLAG_INIT;
    if (!logged.test_and_set(std::memory_order_relaxed)) {
        GGML_LOG_WARN("[AMP_MX] tensor-core prompt mat-muls by experts (first: %s, K %d, %d rows, %d experts, %d tokens, %s); GGML_CUDA_AMP_MX=0 turns them off\n",
                ggml_type_name(w->type), (int) w->ne[0], (int) w->ne[1], (int) w->ne[2], (int) n_tok,
                nodes == 5 ? "gate, up, SwiGLU, down and sum with F16 between them" : nodes == 4 ? "gate, up, SwiGLU, down" : nodes == 3 ? "gate, up, SwiGLU" : "one mat-mul");
    }
}

int ggml_cuda_try_fuse_amp_mx(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, const int i, const ggml_cuda_amp_mx_sum & sum, amp_mx_is_local_fn is_local) {
    if (i + 2 >= cgraph->n_nodes || cgraph->nodes[i]->op != GGML_OP_MUL_MAT_ID || !amp_mx_type(cgraph->nodes[i]->src[0]->type) || !amp_mx_ready(ctx)) {
        return 0;
    }
    ggml_tensor * n0  = cgraph->nodes[i];
    ggml_tensor * n1  = cgraph->nodes[i + 1];
    ggml_tensor * glu = cgraph->nodes[i + 2];
    if (n1->op != GGML_OP_MUL_MAT_ID || glu->op != GGML_OP_GLU || ggml_get_glu_op(glu) != GGML_GLU_OP_SWIGLU || ggml_get_op_params_i32(glu, 1) != 0 ||
            !((glu->src[0] == n0 && glu->src[1] == n1) || (glu->src[0] == n1 && glu->src[1] == n0))) {
        return 0;
    }
    const ggml_tensor * gate = glu->src[0];
    const ggml_tensor * up   = glu->src[1];
    const ggml_tensor * wg   = gate->src[0];
    const ggml_tensor * wu   = up->src[0];
    const ggml_tensor * x    = gate->src[1];
    const ggml_tensor * ids  = gate->src[2];
    if (up->src[1] != x || up->src[2] != ids || !amp_mx_supported(ctx, gate, is_local) || !amp_mx_supported(ctx, up, is_local) ||
            wg->type != wu->type || !ggml_are_same_shape(wg, wu) || x->ne[1] != 1 || wg->ne[1] % 128 != 0 ||
            glu->type != GGML_TYPE_F32 || !ggml_are_same_shape(glu, gate) || !ggml_is_contiguous(glu) || !is_local(ctx, glu) ||
            ((n0->flags | n1->flags) & GGML_TENSOR_FLAG_OUTPUT) || ggml_node_get_use_count(cgraph, i) != 1 || ggml_node_get_use_count(cgraph, i + 1) != 1) {
        return 0;
    }
    // The gate product lies in gate's memory until the up product of its tile is done; ids is read by the kernels of this and of the next mat-mul
    if (amp_mx_overlap(gate, ids) || amp_mx_overlap(glu, ids) || (gate->data != glu->data && amp_mx_overlap(gate, glu))) {
        return 0;
    }
    // The down projection next, only reader of the GLU, by the same ids: its activation comes straight from this launch and the GLU's own output is left out
    ggml_tensor * down = i + 3 < cgraph->n_nodes ? cgraph->nodes[i + 3] : nullptr;
    if (down && (down->op != GGML_OP_MUL_MAT_ID || down->src[1] != glu || down->src[2] != ids || (glu->flags & GGML_TENSOR_FLAG_OUTPUT) ||
            ggml_node_get_use_count(cgraph, i + 2) != 1 || !amp_mx_supported(ctx, down, is_local) || amp_mx_overlap(down, ids))) {
        down = nullptr;
    }

    // the caller has checked that the sum is the only reader of the down projection
    const bool with_sum = down && sum.dst && down->ne[0] % 128 == 0 && is_local(ctx, sum.weights) && is_local(ctx, sum.dst) &&
        ((uintptr_t) down->data | (uintptr_t) sum.dst->data) % 16 == 0 && !amp_mx_overlap(down, sum.weights) && !amp_mx_overlap(down, sum.dst) &&
        !amp_mx_overlap(gate, sum.weights) && !amp_mx_overlap(sum.dst, sum.weights);

    ggml_cuda_moe_route r{};
    if (!ggml_cuda_moe_route_get(ctx, ids, 1, (int) wg->ne[2], r)) {
        return 0;
    }
    cudaStream_t stream = ctx.stream();
    const int64_t M = wg->ne[1], n_act = ids->ne[0]*ids->ne[1];
    ggml_cuda_pool_alloc<char> y(ctx.pool()), act(ctx.pool());
    const amp_mm_args a = amp_mx_args(wg, amp_mx_activation(ctx, wg, x, y), x->ne[2], (float *) gate->data);
    if (down) {
        act.alloc((size_t) (M/128)*n_act*AMP_MM_YCHUNK);
        const bool pair = (ggml_cuda_amp_mm_pair() & 2) != 0; // the full tiles
        if (pair) {
            amp_mm2::pair_experts e{};
            e.x2      = (const char *) wu->data;
            e.act     = act.get();
            e.op      = GGML_GLU_OP_SWIGLU;
            e.d4      = mmq_get_q8_1_ds_layout(down->src[0]->type) == MMQ_Q8_1_DS_LAYOUT_D4;
            e.n_tiles = r.hdr + 1;
            e.tiles   = r.tiles[0];
            e.exps    = r.exps;
            e.off     = r.off;
            e.rows    = r.rows;
            e.cols    = r.cols;
            e.nb2     = wg->nb[2];
            e.n_act   = (int) n_act;
            ggml_cuda_amp_mm_pair_experts(wg->type, a, e, (uint32_t) (M/64)*r.max_tiles[0], stream);
        }
        const auto gate_up = [&](auto e) {
            e.nb2   = wg->nb[2];
            e.x2    = (const char *) wu->data;
            e.act   = act.get();
            e.n_act = (int) n_act;
            e.gate16 = (amp_mx_f16() & 2) != 0;
            amp_mx_run(wg->type, a, e, r, stream, pair ? 1 : 0);
        };
        const ggml_type td = down->src[0]->type;
        if (td == GGML_TYPE_Q6_K || td == GGML_TYPE_Q8_0) {
            gate_up(amp_mm_experts<AMP_MX_CHUNKS_D4>{});
        } else {
            gate_up(amp_mm_experts<AMP_MX_CHUNKS>{});
        }
        r.rows = r.cols;
        amp_mx_down(ctx, down, act.get(), r, with_sum ? &sum : nullptr);
    } else {
        ggml_cuda_moe_route_zero_skipped(r, ids, (int) wg->ne[2], (int) M, (float *) glu->data, stream);
        amp_mm_experts<AMP_MX_GLU> e{};
        e.nb2   = wg->nb[2];
        e.x2    = (const char *) wu->data;
        e.act   = (char *) glu->data;
        e.n_act = (int) n_act;
        amp_mx_run(wg->type, a, e, r, stream);
    }
    amp_mx_log(wg, ids->ne[1], with_sum ? 5 : down ? 4 : 3);
    return with_sum ? 3 + sum.nodes : down ? 3 : 2;
}

bool ggml_cuda_amp_mx_reads_q8(const ggml_backend_cuda_context & ctx, const ggml_tensor * dst, amp_mx_is_local_fn is_local) {
    return amp_mx_ready(ctx) && amp_mx_supported(ctx, dst, is_local) && dst->src[1]->ne[1] == 1;
}

bool ggml_cuda_amp_mx_try(ggml_backend_cuda_context & ctx, const ggml_tensor * dst, amp_mx_is_local_fn is_local) {
    if (!amp_mx_type(dst->src[0]->type) || !amp_mx_ready(ctx) || !amp_mx_supported(ctx, dst, is_local) ||
            amp_mx_overlap(dst, dst->src[1]) || amp_mx_overlap(dst, dst->src[2])) {
        return false;
    }
    ggml_cuda_moe_route r{};
    if (!ggml_cuda_moe_route_get(ctx, dst->src[2], (int) dst->src[1]->ne[1], (int) dst->src[0]->ne[2], r)) {
        return false;
    }
    ggml_cuda_pool_alloc<char> y(ctx.pool());
    amp_mx_down(ctx, dst, amp_mx_activation(ctx, dst->src[0], dst->src[1], y), r, nullptr);
    amp_mx_log(dst->src[0], dst->src[2]->ne[1], 1);
    return true;
}
