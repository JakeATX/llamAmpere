// See amp-mx.cuh
#include "amp-mx.cuh"
#include "amp-mm2-iq.cuh"
#include "amp-mm.cuh"
#include "amp-mm2.cuh"
#include "amp-mv.cuh"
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

static bool amp_mx_n32(const ggml_type type) {
    return type == GGML_TYPE_MXFP4 ? ggml_cuda_amp_n32_on(4) : (type == GGML_TYPE_Q4_0 || type == GGML_TYPE_Q4_1 || type == GGML_TYPE_Q5_0 || type == GGML_TYPE_Q5_1) && ggml_cuda_amp_n32_on(2);
}

// GGML_CUDA_AMP_MX_IQ=1 (off until measured): experts of IQ4_XS and IQ3_S, as 8-bit values with a scale per 32
static bool amp_mx_iq(const ggml_type type) {
    static const bool on = [] {
        const char * e = getenv("GGML_CUDA_AMP_MX_IQ");
        return e && atoi(e) != 0;
    }();
    return on && (type == GGML_TYPE_IQ4_XS || type == GGML_TYPE_IQ3_S);
}

static bool amp_mx_type(const ggml_type type) {
    return type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K || ggml_cuda_amp_mm8(type) || amp_mx_n32(type) || amp_mx_iq(type);
}

bool ggml_cuda_amp_mx_d4(const ggml_type type) {
    return ggml_cuda_amp_mm8(type) || amp_mx_n32(type) || amp_mx_iq(type);
}

// Steps of 128 values: what a row lacks in the last one is zero in the activation. The kernels read the weights behind it (the next row, or the padding behind
// the last one, which nobody has cleared in a copy of a host weight) and give them a zero scale
static int64_t amp_mx_padded(const int64_t K) {
    return GGML_PAD(K, 128);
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
            K <= 0 || K % (w->type == GGML_TYPE_Q8_0 && ggml_cuda_amp_n32_on(2) ? 32 : amp_mx_n32(w->type) ? 32 : 256) != 0 || (K % 128 != 0 && w->view_src != nullptr) || K > INT_MAX/2 || M < 128 || M > INT_MAX/2 || w->ne[2] > 1024 || w->ne[3] != 1 ||
            x->ne[0] != K || (x->ne[1] != 1 && x->ne[1] != n_used) || x->ne[2] != n_tok || x->ne[3] != 1 ||
            dst->ne[0] != M || dst->ne[1] != n_used || dst->ne[2] != n_tok || dst->ne[3] != 1 ||
            !ggml_is_contiguous(x) || !ggml_is_contiguous(dst) || w->nb[1] != ggml_row_size(w->type, K) || w->nb[2] < w->nb[1]*M) {
        return false;
    }
    if (ggml_cuda_moe_few_rows(n_used, n_tok, w->ne[2])) {
        return false;
    }
    // weights that become 8-bit values on the way have a kernel for tiles of 128 rows only: worth it from tiles that are half full
    if (ggml_cuda_amp_mx_d4(w->type) && n_used*n_tok < 64*w->ne[2]) {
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

template <typename T, typename E>
static void amp_mx_launch(const amp_mm_args & a, E e, const ggml_cuda_moe_route & r, cudaStream_t stream, const int from) { // from: first kind of tile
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

static std::atomic<int64_t> g_amp_mx_launches[GGML_TYPE_COUNT];

int64_t ggml_cuda_amp_mx_launches(const int device, const ggml_type type) {
    return amp_mx_on(ggml_cuda_info().devices[device].cc) && type >= 0 && type < GGML_TYPE_COUNT ? g_amp_mx_launches[type].load(std::memory_order_relaxed) : -1;
}

template <typename E>
static void amp_mx_run(const ggml_type type, const amp_mm_args & a, const E & e, const ggml_cuda_moe_route & r, cudaStream_t stream, const int from = 0) {
    if (a.K % 128 != 0) {
        g_amp_mx_launches[type].fetch_add(1, std::memory_order_relaxed);
    }
    if constexpr (E::biased) {
        GGML_ASSERT(type == GGML_TYPE_MXFP4); // amp_mx_biases
        amp_mx_launch<amp_mm2::mxfp4>(a, e, r, stream, from);
    } else {
        switch (type) {
            case GGML_TYPE_Q4_K:  amp_mx_launch<amp_mm_q4_k>(a, e, r, stream, from); break;
            case GGML_TYPE_Q5_K:  amp_mx_launch<amp_mm_q5_k>(a, e, r, stream, from); break;
            case GGML_TYPE_Q6_K:  amp_mx_launch<amp_mm2::q6_k>(a, e, r, stream, from); break;
            case GGML_TYPE_Q4_0:  amp_mx_launch<amp_mm2::q4_0>(a, e, r, stream, from); break;
            case GGML_TYPE_Q4_1:  amp_mx_launch<amp_mm2::q4_1>(a, e, r, stream, from); break;
            case GGML_TYPE_Q5_0:  amp_mx_launch<amp_mm2::q5_0>(a, e, r, stream, from); break;
            case GGML_TYPE_Q5_1:  amp_mx_launch<amp_mm2::q5_1>(a, e, r, stream, from); break;
            case GGML_TYPE_MXFP4: amp_mx_launch<amp_mm2::mxfp4>(a, e, r, stream, from); break;
            case GGML_TYPE_IQ4_XS: amp_mx_launch<amp_mm2::iq4_xs_bytes>(a, e, r, stream, from); break;
            case GGML_TYPE_IQ3_S:  amp_mx_launch<amp_mm2::iq3_s>(a, e, r, stream, from); break;
            default:              amp_mx_launch<amp_mm2::q8_0>(a, e, r, stream, from); break;
        }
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
    const int64_t K = x->ne[0], rows = x->ne[1]*x->ne[2], KP = amp_mx_padded(K);
    const bool d4 = ggml_cuda_amp_mx_d4(w->type);
    const char * y = nullptr;
    if (ggml_cuda_prefill_mmq_take(ctx, x, rows, (int) K, KP, (int) (d4 ? MMQ_Q8_1_DS_LAYOUT_D4 : mmq_get_q8_1_ds_layout(w->type)), false, y)) {
        return y;
    }
    ggml_cuda_prefill_assert_not_skipped(ctx, x);
    buf.alloc((size_t) (KP/128)*rows*AMP_MM_YCHUNK);
    quantize_mmq_q8_1_cuda((const float *) x->data, nullptr, buf.get(), d4 ? GGML_TYPE_Q8_0 /* the layout */ : w->type, K, K, K*rows, K*rows, KP, rows, 1, 1, ctx.stream());
    return buf.get();
}

// The node that adds to every row of a product (node i) the bias of its expert, for the kernels to do on the way: MXFP4 weights only, else nullptr
static ggml_tensor * amp_mx_bias(const ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, const int i, amp_mx_is_local_fn is_local) {
    if (i + 1 >= cgraph->n_nodes || cgraph->nodes[i + 1]->op != GGML_OP_ADD_ID) {
        return nullptr;
    }
    const ggml_tensor * mm  = cgraph->nodes[i];
    ggml_tensor *       add = cgraph->nodes[i + 1];
    const ggml_tensor * b   = add->src[1];
    if (mm->op != GGML_OP_MUL_MAT_ID || mm->src[0]->type != GGML_TYPE_MXFP4 || add->src[0] != mm || add->src[2] != mm->src[2] || (mm->flags & GGML_TENSOR_FLAG_OUTPUT) ||
            ggml_node_get_use_count(cgraph, i) != 1 || b->type != GGML_TYPE_F32 || add->type != GGML_TYPE_F32 || b->ne[0] != mm->ne[0] || b->ne[1] != mm->src[0]->ne[2] ||
            b->ne[2]*b->ne[3] != 1 || b->nb[0] != sizeof(float) || !ggml_are_same_shape(add, mm) || !ggml_is_contiguous(add) || !is_local(ctx, add) || !is_local(ctx, b) ||
            (uintptr_t) add->data % 16 != 0 || amp_mx_overlap(add, mm->src[2]) || amp_mx_overlap(add, b)) {
        return nullptr;
    }
    return add;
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

static void amp_mx_down(ggml_backend_cuda_context & ctx, const ggml_tensor * dst, const char * y, const ggml_cuda_moe_route & r, const ggml_cuda_amp_mx_sum * sum,
        const ggml_tensor * biased = nullptr) { // biased: the node that adds the biases
    const ggml_tensor * w = dst->src[0];
    const int M = (int) w->ne[1];
    const amp_mm_args a = amp_mx_args(w, y, dst->src[1]->ne[1]*dst->src[1]->ne[2], (float *) dst->data);
    ggml_cuda_moe_route_zero_skipped(r, dst->src[2], (int) w->ne[2], sum ? M/2 : M, (float *) (biased ? biased : dst)->data, ctx.stream()); // F16: two values per float
    if (sum) {
        amp_mm_experts<AMP_MX_PRODUCT_F16> e{};
        e.nb2 = w->nb[2];
        amp_mx_run(w->type, a, e, r, ctx.stream());
        amp_mx_sum_f16<<<dim3((uint32_t) dst->ne[2], (M + 2047)/2048, 1), 256, 0, ctx.stream()>>>((const half *) dst->data, (const float *) sum->weights->data,
                (float *) sum->dst->data, M, (int) dst->ne[1]);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    if (biased) {
        amp_mm_args ab = a;
        ab.dst = (float *) biased->data;
        amp_mm_experts<AMP_MX_PRODUCT, true> e{};
        e.nb2  = w->nb[2];
        e.bias = (const float *) biased->src[1]->data;
        e.nbb  = biased->src[1]->nb[1];
        amp_mx_run(w->type, ab, e, r, ctx.stream());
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
                nodes == 5 ? "gate, up, GLU, down and sum with F16 between them" : nodes == 4 ? "gate, up, GLU, down" : nodes == 3 ? "gate, up, GLU" : "one mat-mul");
    }
    static std::atomic_flag logged_iq = ATOMIC_FLAG_INIT;
    if (amp_mx_iq(w->type) && !logged_iq.test_and_set(std::memory_order_relaxed)) {
        GGML_LOG_WARN("[AMP_MX_IQ] prompt mat-muls by experts of small weight types (first: %s, K %d, %d rows); GGML_CUDA_AMP_MX_IQ=0 turns them off\n",
                ggml_type_name(w->type), (int) w->ne[0], (int) w->ne[1]);
    }
}

// act(gate)*up of the experts and the products behind it. at: node of the GLU, gate: memory for the gate product. Nodes run after `at`, -1: not taken
static int amp_mx_net(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, const int at, const ggml_tensor * wg, const ggml_tensor * wu, const ggml_tensor * gate,
        const ggml_tensor * x, const ggml_tensor * ids, const ggml_cuda_amp_mx_sum & sum, amp_mx_is_local_fn is_local, const ggml_tensor * bg = nullptr,
        const ggml_tensor * bu = nullptr) { // bg, bu: biases of the experts, both or none
    ggml_tensor * glu = cgraph->nodes[at];
    const ggml_glu_op op = ggml_get_glu_op(glu);
    static_assert(GGML_GLU_OP_REGLU == 0 && GGML_GLU_OP_GEGLU == 1 && GGML_GLU_OP_SWIGLU == 2 && GGML_GLU_OP_SWIGLU_OAI == 3, "amp_mx_glu");
    if ((op != GGML_GLU_OP_REGLU && op != GGML_GLU_OP_GEGLU && op != GGML_GLU_OP_SWIGLU && !(op == GGML_GLU_OP_SWIGLU_OAI && bg)) || wg->type != wu->type || !ggml_are_same_shape(wg, wu) || x->ne[1] != 1 ||
            glu->type != GGML_TYPE_F32 || !ggml_is_contiguous(glu) || !is_local(ctx, glu)) {
        return -1;
    }
    // The gate product lies in gate's memory until the up product of its tile is done; ids is read by the kernels of this and of the next mat-mul
    if (amp_mx_overlap(gate, ids) || amp_mx_overlap(glu, ids) || (gate->data != glu->data && amp_mx_overlap(gate, glu))) {
        return -1;
    }
    // The down projection next, only reader of the GLU, by the same ids: its activation comes straight from this launch and the GLU's own output is left out
    ggml_tensor * down = at + 1 < cgraph->n_nodes ? cgraph->nodes[at + 1] : nullptr;
    if (down && (down->op != GGML_OP_MUL_MAT_ID || down->src[1] != glu || down->src[2] != ids || (glu->flags & GGML_TENSOR_FLAG_OUTPUT) ||
            ggml_node_get_use_count(cgraph, at) != 1 || !amp_mx_supported(ctx, down, is_local) || amp_mx_overlap(down, ids))) {
        down = nullptr;
    }
    const ggml_tensor * down_add = down && bg ? amp_mx_bias(ctx, cgraph, at + 1, is_local) : nullptr;
    if (bg && !down_add) {
        down = nullptr;
    }
    if (down == nullptr && gate->data == glu->data && wg->ne[1] % 128 != 0) {
        return -1; // the last tile shares rows with the one before it: one could write over gate values the other still reads
    }

    // the caller has checked that the sum is the only reader of the down projection
    const bool with_sum = down && sum.dst && down->ne[0] % 128 == 0 && is_local(ctx, sum.weights) && is_local(ctx, sum.dst) &&
        ((uintptr_t) down->data | (uintptr_t) sum.dst->data) % 16 == 0 && !amp_mx_overlap(down, sum.weights) && !amp_mx_overlap(down, sum.dst) &&
        !amp_mx_overlap(gate, sum.weights) && !amp_mx_overlap(sum.dst, sum.weights);

    ggml_cuda_moe_route r{};
    if (!ggml_cuda_moe_route_get(ctx, ids, 1, (int) wg->ne[2], r)) {
        return -1;
    }
    cudaStream_t stream = ctx.stream();
    const int64_t M = wg->ne[1], n_act = ids->ne[0]*ids->ne[1];
    ggml_cuda_pool_alloc<char> y(ctx.pool()), act(ctx.pool());
    const amp_mm_args a = amp_mx_args(wg, amp_mx_activation(ctx, wg, x, y), x->ne[2], (float *) gate->data);
    if (down) {
        act.alloc((size_t) ((M + 127)/128)*n_act*AMP_MM_YCHUNK);
        if (M % 128 != 0) { // values behind the end of a row
            CUDA_CHECK(cudaMemsetAsync(act.get() + (size_t) (M/128)*n_act*AMP_MM_YCHUNK, 0, (size_t) n_act*AMP_MM_YCHUNK, stream));
        }
        const bool pair = (ggml_cuda_amp_mm_pair() & 2) != 0 && !amp_mx_iq(wg->type) && wg->type != GGML_TYPE_MXFP4 && wg->type != GGML_TYPE_Q4_1 && wg->type != GGML_TYPE_Q5_0 && wg->type != GGML_TYPE_Q5_1; // the full tiles
        if (pair) {
            amp_mm2::pair_experts e{};
            e.x2      = (const char *) wu->data;
            e.act     = act.get();
            e.op      = op;
            e.d4      = ggml_cuda_amp_mx_d4(down->src[0]->type);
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
            e.op     = op;
            if (bg) {
                e.bias  = (const float *) bg->data;
                e.bias2 = (const float *) bu->data;
                e.nbb   = bg->nb[1];
                e.alpha = ggml_get_op_params_f32(glu, 2);
                e.limit = ggml_get_op_params_f32(glu, 3);
            }
            amp_mx_run(wg->type, a, e, r, stream, pair ? 1 : 0);
        };
        if (bg) {
            gate_up(amp_mm_experts<AMP_MX_CHUNKS_D4, true>{});
        } else if (ggml_cuda_amp_mx_d4(down->src[0]->type)) {
            gate_up(amp_mm_experts<AMP_MX_CHUNKS_D4>{});
        } else {
            gate_up(amp_mm_experts<AMP_MX_CHUNKS>{});
        }
        r.rows = r.cols;
        amp_mx_down(ctx, down, act.get(), r, with_sum ? &sum : nullptr, down_add);
    } else {
        ggml_cuda_moe_route_zero_skipped(r, ids, (int) wg->ne[2], (int) M, (float *) glu->data, stream);
        const auto gate_up = [&](auto e) {
            e.nb2   = wg->nb[2];
            e.x2    = (const char *) wu->data;
            e.act   = (char *) glu->data;
            e.n_act = (int) n_act;
            e.op    = op;
            if (bg) {
                e.bias  = (const float *) bg->data;
                e.bias2 = (const float *) bu->data;
                e.nbb   = bg->nb[1];
                e.alpha = ggml_get_op_params_f32(glu, 2);
                e.limit = ggml_get_op_params_f32(glu, 3);
            }
            amp_mx_run(wg->type, a, e, r, stream);
        };
        if (bg) {
            gate_up(amp_mm_experts<AMP_MX_GLU, true>{});
        } else {
            gate_up(amp_mm_experts<AMP_MX_GLU>{});
        }
    }
    amp_mx_log(wg, ids->ne[1], with_sum ? 5 : down ? 4 : 3);
    return with_sum ? 1 + sum.nodes : down_add ? 2 : down ? 1 : 0;
}

int ggml_cuda_try_fuse_amp_mx(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, const int i, const ggml_cuda_amp_mx_sum & sum, amp_mx_is_local_fn is_local) {
    if (i + 2 >= cgraph->n_nodes || cgraph->nodes[i]->op != GGML_OP_MUL_MAT_ID || !amp_mx_type(cgraph->nodes[i]->src[0]->type) || !amp_mx_ready(ctx)) {
        return 0;
    }
    const ggml_tensor * add0 = amp_mx_bias(ctx, cgraph, i, is_local); // gate and up have biases or neither
    const int step = add0 ? 2 : 1;
    if (i + 2*step >= cgraph->n_nodes) {
        return 0;
    }
    ggml_tensor * n0  = cgraph->nodes[i + step - 1]; // what the GLU reads: a product, or it and its bias
    ggml_tensor * n1  = cgraph->nodes[i + 2*step - 1];
    ggml_tensor * glu = cgraph->nodes[i + 2*step];
    if (cgraph->nodes[i + step]->op != GGML_OP_MUL_MAT_ID || (add0 && amp_mx_bias(ctx, cgraph, i + 2, is_local) != n1) ||
            glu->op != GGML_OP_GLU || (ggml_get_glu_op(glu) != GGML_GLU_OP_SWIGLU && ggml_get_glu_op(glu) != GGML_GLU_OP_SWIGLU_OAI) || ggml_get_op_params_i32(glu, 1) != 0 ||
            !((glu->src[0] == n0 && glu->src[1] == n1) || (glu->src[0] == n1 && glu->src[1] == n0))) {
        return 0;
    }
    const ggml_tensor * bg   = add0 ? glu->src[0]->src[1] : nullptr;
    const ggml_tensor * bu   = add0 ? glu->src[1]->src[1] : nullptr;
    const ggml_tensor * gate = add0 ? glu->src[0]->src[0] : glu->src[0];
    const ggml_tensor * up   = add0 ? glu->src[1]->src[0] : glu->src[1];
    const ggml_tensor * wg   = gate->src[0];
    const ggml_tensor * wu   = up->src[0];
    const ggml_tensor * x    = gate->src[1];
    const ggml_tensor * ids  = gate->src[2];
    if (up->src[1] != x || up->src[2] != ids || !amp_mx_supported(ctx, gate, is_local) || !amp_mx_supported(ctx, up, is_local) ||
            wg->ne[1] % (wg->type == GGML_TYPE_MXFP4 ? 64 : 128) != 0 || !ggml_are_same_shape(glu, gate) || (add0 && bg->nb[1] != bu->nb[1]) ||
            ((n0->flags | n1->flags) & GGML_TENSOR_FLAG_OUTPUT) || ggml_node_get_use_count(cgraph, i + step - 1) != 1 || ggml_node_get_use_count(cgraph, i + 2*step - 1) != 1) {
        return 0;
    }
    const int n = amp_mx_net(ctx, cgraph, i + 2*step, wg, wu, gate, x, ids, sum, is_local, bg, bu);
    return n < 0 ? 0 : 2*step + n;
}

int ggml_cuda_amp_mx_halves(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, const int at, const ggml_tensor * g, const ggml_tensor * u, const ggml_tensor * gate,
        const ggml_tensor * x, const ggml_tensor * ids, const ggml_cuda_amp_mx_sum & sum, amp_mx_is_local_fn is_local) {
    if (!amp_mx_type(g->type) || !amp_mx_ready(ctx) || g->ne[1] % 64 != 0) {
        return -1;
    }
    ggml_tensor d = *gate; // the product with one half
    d.ne[0] = g->ne[1];
    d.nb[1] = d.ne[0]*sizeof(float);
    d.nb[2] = d.nb[1]*d.ne[1];
    d.nb[3] = d.nb[2]*d.ne[2];
    d.src[0] = const_cast<ggml_tensor *>(g);
    return amp_mx_supported(ctx, &d, is_local) ? amp_mx_net(ctx, cgraph, at, g, u, gate, x, ids, sum, is_local) : -1;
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
