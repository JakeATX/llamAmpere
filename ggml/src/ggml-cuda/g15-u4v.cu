#include "g15-u4v.cuh"
#include "g15-q4u-s4.cuh"
#include "g15-u4v-kern.cuh"
#include "ggml-impl.h"

#include <atomic>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <vector>

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

static_assert(U4V_TILE_ROWS == G15_Q4U_TILE_ROWS && U4V_UNIT_K == G15_Q4U_GROUP_K && U4V_TILE_BYTES == G15_Q4U_TILE_BYTES &&
              U4V_DM_OFF == G15_Q4U_DM_OFFSET && U4V_SM_OFF == G15_Q4U_SM_OFFSET, "u4v and q4u tile layouts differ");

namespace {

static int u4v_env(const char * name, int defval) {
    const char * e = getenv(name);
    return (e && *e) ? atoi(e) : defval;
}

constexpr int U4V_MAX_COLS   = 8*U4V_MAX_NCG;
constexpr int U4V_ARRIVE_CAP = 8192;   // split-K row groups that can be in flight in one launch

// ---------------------------------------------------------------------------------------------------------------------
// Activation packs, shared by every packed-weight reader of one f32 activation inside one graph evaluation (q / gate / k /
// v of a layer read one norm output). Keyed by tensor, data pointer and graph epoch; buffers are only allocated outside
// stream capture, so a captured graph keeps the pointers it recorded.

struct u4v_slot {
    const ggml_tensor * src    = nullptr;
    const void *        data   = nullptr;
    uint64_t            epoch  = 0;
    int                 k      = 0;
    int                 cols   = 0;
    int                 ld     = 0;
    int                 planes = 0;
    int                 dev    = -1;
    uint64_t            used   = 0;
    char *              buf    = nullptr;
    size_t              cap    = 0;
};

struct u4v_ctx_state {
    u4v_slot       slots[4];
    uint64_t       clock  = 0;
    unsigned int * arrive = nullptr;   // zeroed once; each split-K launch leaves it zeroed again
};

std::mutex                                                 g_u4v_mu;
std::map<const ggml_backend_cuda_context *, u4v_ctx_state> g_u4v_state;
std::atomic_flag                                           g_u4v_logged     = ATOMIC_FLAG_INIT;
std::atomic_flag                                           g_u4v_glu_logged = ATOMIC_FLAG_INIT;
std::atomic_flag                                           g_u4v_grp_logged = ATOMIC_FLAG_INIT;

static bool u4v_capturing(cudaStream_t s) {
    cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
    return cudaStreamIsCapturing(s, &st) != cudaSuccess || st != cudaStreamCaptureStatusNone;
}

// Returns the pack buffer for (src1, planes); fresh = true when the caller must quantize into it. nullptr = no cached
// buffer available (the caller quantizes into pool memory).
static char * u4v_pack_slot(ggml_backend_cuda_context & ctx, const ggml_tensor * src1, int k, int cols, int ld, int planes,
                     size_t need, bool & fresh) {
    fresh = true;
    if (ctx.scratch_borrowed || ctx.curr_stream_no != 0 || src1->data == nullptr) {
        return nullptr;
    }
    std::lock_guard<std::mutex> lk(g_u4v_mu);
    u4v_ctx_state & st = g_u4v_state[&ctx];
    for (u4v_slot & s : st.slots) {
        if (s.buf != nullptr && s.epoch == ctx.graph_epoch && s.src == src1 && s.data == src1->data && s.k == k &&
                s.cols == cols && s.ld == ld && s.planes == planes && s.dev == ctx.device) {
            s.used = ++st.clock;
            fresh  = false;
            return s.buf;
        }
    }
    u4v_slot * v = &st.slots[0];
    for (u4v_slot & s : st.slots) {
        if (s.epoch != ctx.graph_epoch) {
            v = &s;
            break;
        }
        if (s.used < v->used) {
            v = &s;
        }
    }
    if (v->buf == nullptr || v->cap < need || v->dev != ctx.device) {
        if (u4v_capturing(ctx.stream())) {
            return nullptr;
        }
        char * nb = nullptr;
        const size_t cap = (need + 65535) & ~size_t(65535);
        if (cudaMalloc((void **) &nb, cap) != cudaSuccess) {
            (void) cudaGetLastError();
            return nullptr;
        }
        // the old buffer may still be referenced by captured graphs of this context: it is kept, not freed
        v->buf = nb;
        v->cap = cap;
        v->dev = ctx.device;
    }
    v->src    = src1;
    v->data   = src1->data;
    v->epoch  = ctx.graph_epoch;
    v->k      = k;
    v->cols   = cols;
    v->ld     = ld;
    v->planes = planes;
    v->used   = ++st.clock;
    return v->buf;
}

static unsigned int * u4v_arrive(ggml_backend_cuda_context & ctx) {
    std::lock_guard<std::mutex> lk(g_u4v_mu);
    u4v_ctx_state & st = g_u4v_state[&ctx];
    if (st.arrive == nullptr && !u4v_capturing(ctx.stream())) {
        unsigned int * p = nullptr;
        if (cudaMalloc((void **) &p, U4V_ARRIVE_CAP*sizeof(unsigned int)) != cudaSuccess) {
            (void) cudaGetLastError();
            return nullptr;
        }
        CUDA_CHECK(cudaMemsetAsync(p, 0, U4V_ARRIVE_CAP*sizeof(unsigned int), ctx.stream()));
        st.arrive = p;
    }
    return st.arrive;
}

// ---------------------------------------------------------------------------------------------------------------------
// Launch shapes, picked from a sweep on an RTX 3090 (300 W) over the Glimmer 30B shapes at 8 / 16 / 24 / 32 columns.

struct u4v_shape {
    int nt, nkw, nrw, ks;
};

static u4v_shape u4v_pick(int ncg, int n_rows, int n_units, bool glu) {
    if (glu) {
        return u4v_shape{ncg == 4 ? 4 : 2, 2, 2, 1};
    }
    if (n_rows <= 1024) {
        return {2, 4, 1, 4};
    }
    switch (ncg) {
        case 1:  return {2, 4, 2, 1};
        case 2:  return n_rows >= 16384 ? u4v_shape{4, 2, 1, 1} : u4v_shape{2, 4, 1, 1};
        case 3:  return n_units <= 16 ? u4v_shape{2, 4, 1, 1} : u4v_shape{2, 2, 2, 2};
        default: break;
    }
    if (n_units <= 16) {
        return {2, 4, 1, 1};
    }
    if (n_rows >= 16384) {
        return {4, 2, 2, 1};
    }
    return n_units >= 64 ? u4v_shape{4, 2, 2, 3} : u4v_shape{2, 2, 2, 3};
}

struct u4v_args {
    const uint8_t * w0;
    const uint8_t * w1;
    const void *    packs;
    float *         y;
    int             n_rt, n_units, ncols, y_ld, ncg;
};

template <int P, int NCG, int NT, int NKW, int NRW, bool GLU>
static void u4v_launch(ggml_backend_cuda_context & ctx, const u4v_args & a, int ks) {
    constexpr int NR = GLU ? NT/2 : NT;
    constexpr int NA = NT*NCG*4;
    const int groups = (a.n_rt + NR*NRW - 1)/(NR*NRW);
    cudaStream_t stream = ctx.stream();
    unsigned int * arrive = nullptr;
    // the arrival counters belong to the context's main stream: other streams run without split-K
    if (ks > 1 && groups <= U4V_ARRIVE_CAP && ctx.curr_stream_no == 0) {
        arrive = u4v_arrive(ctx);
    }
    if (arrive == nullptr) {
        ks = 1;
    }
    ks = std::max(1, std::min(ks, a.n_units));
    ggml_cuda_pool_alloc<float> part(ctx.pool());
    if (ks > 1) {
        part.alloc((size_t) groups*ks*NRW*NA*32);
    }
    k_u4v_gemm<P, NCG, NT, NKW, NRW, GLU><<<dim3(groups, ks), dim3(32, NKW, NRW), 0, stream>>>(
        a.w0, a.w1, (const u4v_pack<P> *) a.packs, a.y, ks > 1 ? part.get() : nullptr, arrive,
        a.n_rt, a.n_units, a.ncols, a.y_ld, a.ncg, 0);
}

// Only the shapes u4v_pick returns are instantiated (each one is checked for zero register spills).
template <int P, int NCG>
static void u4v_dispatch_ncg(ggml_backend_cuda_context & ctx, const u4v_args & a, const u4v_shape & s, bool glu) {
    if (glu) {
        if constexpr (NCG == 4 && P == 4) {
            u4v_launch<P, 4, 4, 2, 2, true>(ctx, a, s.ks);
        } else {
            u4v_launch<P, NCG, 2, 2, 2, true>(ctx, a, s.ks);
        }
        return;
    }
    if (s.nt == 2 && s.nkw == 4 && s.nrw == 1) {
        u4v_launch<P, NCG, 2, 4, 1, false>(ctx, a, s.ks);
        return;
    }
    if constexpr (NCG == 1) {
        u4v_launch<P, 1, 2, 4, 2, false>(ctx, a, s.ks);
    } else if constexpr (NCG == 2) {
        u4v_launch<P, 2, 4, 2, 1, false>(ctx, a, s.ks);
    } else if constexpr (NCG == 3) {
        u4v_launch<P, 3, 2, 2, 2, false>(ctx, a, s.ks);
    } else {
        if (s.nt == 4) {
            u4v_launch<P, 4, 4, 2, 2, false>(ctx, a, s.ks);
        } else {
            u4v_launch<P, 4, 2, 2, 2, false>(ctx, a, s.ks);
        }
    }
}

template <int P>
static void u4v_dispatch(ggml_backend_cuda_context & ctx, const u4v_args & a, bool glu) {
    const u4v_shape s = u4v_pick(a.ncg, a.n_rt*U4V_TILE_ROWS, a.n_units, glu);
    switch (a.ncg) {
        case 1:  u4v_dispatch_ncg<P, 1>(ctx, a, s, glu); break;
        case 2:  u4v_dispatch_ncg<P, 2>(ctx, a, s, glu); break;
        case 3:  u4v_dispatch_ncg<P, 3>(ctx, a, s, glu); break;
        default: u4v_dispatch_ncg<P, 4>(ctx, a, s, glu); break;
    }
}

// Quantizes src1 (or finds its packs from an earlier reader of this graph) and runs the GEMM.
static bool u4v_run(ggml_backend_cuda_context & ctx, const void * w0, const void * w1, int n_rows, int n_cols,
             const ggml_tensor * src1, ggml_tensor * out) {
    const int t_cols = (int) src1->ne[1];
    const int x_ld   = (int) (src1->nb[1]/sizeof(float));
    const int y_ld   = (int) (out->nb[1]/sizeof(float));
    if (t_cols < 1 || t_cols > U4V_MAX_COLS || (n_cols % U4V_UNIT_K) != 0 || (n_rows % U4V_TILE_ROWS) != 0 ||
            src1->ne[0] != n_cols || out->ne[0] != n_rows || out->ne[1] != t_cols ||
            src1->nb[0] != sizeof(float) || out->nb[0] != sizeof(float) || (src1->nb[1] % 16) != 0 ||
            (((uintptr_t) src1->data) % 16) != 0) {
        return false;
    }
    const int planes  = g15_u4v_planes();
    const int n_units = n_cols/U4V_UNIT_K;
    const int ncg     = (t_cols + 7)/8;
    const size_t pack_bytes = planes == 3 ? sizeof(u4v_pack<3>) : sizeof(u4v_pack<4>);
    const size_t need = (size_t) n_units*ncg*pack_bytes;

    cudaStream_t stream = ctx.stream();
    bool fresh = true;
    char * packs = u4v_pack_slot(ctx, src1, n_cols, t_cols, x_ld, planes, need, fresh);
    ggml_cuda_pool_alloc<char> pool_packs(ctx.pool());
    if (packs == nullptr) {
        packs = pool_packs.alloc(need);
    }
    const float * x = (const float *) src1->data;
    if (fresh) {
        if (planes == 3) {
            k_u4v_quant<3><<<dim3(n_units, ncg), dim3(32, 8), 0, stream>>>(x, (u4v_pack<3> *) packs, t_cols, x_ld, ncg);
        } else {
            k_u4v_quant<4><<<dim3(n_units, ncg), dim3(32, 8), 0, stream>>>(x, (u4v_pack<4> *) packs, t_cols, x_ld, ncg);
        }
    }
    const u4v_args a = {(const uint8_t *) w0, (const uint8_t *) (w1 ? w1 : w0), packs, (float *) out->data,
                        n_rows/U4V_TILE_ROWS, n_units, t_cols, y_ld, ncg};
    if (planes == 3) {
        u4v_dispatch<3>(ctx, a, w1 != nullptr);
    } else {
        u4v_dispatch<4>(ctx, a, w1 != nullptr);
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}

static bool u4v_glu_enabled() {
    static const bool on = u4v_env("GGML_CUDA_U4V_GLU", 1) != 0;
    return on;
}

// Match standalone u4v_launch effective (NKW, ks) so grouped launches preserve K-reduction order bit-identically.
static void u4v_effective_reduce(int ncg, int n_rows, int n_units, int curr_stream_no, int & nkw, int & eff_ks) {
    const u4v_shape s = u4v_pick(ncg, n_rows, n_units, false);
    const int n_rt    = n_rows / U4V_TILE_ROWS;
    const int groups  = (n_rt + s.nt * s.nrw - 1) / (s.nt * s.nrw);
    nkw    = s.nkw;
    eff_ks = (s.ks > 1 && groups <= U4V_ARRIVE_CAP && curr_stream_no == 0) ? std::max(1, std::min(s.ks, n_units)) : 1;
}

template <int P, int NCG, int NT, int NKW, int NRW>
static void u4v_launch_group(ggml_backend_cuda_context & ctx, const u4v_group_desc & desc,
                             const void * packs, int n_units, int ncols, int ncg_all, int ks) {
    constexpr int NA = NT*NCG*4;
    const int groups = desc.grp_end[desc.n_mem - 1];
    cudaStream_t stream = ctx.stream();
    unsigned int * arrive = nullptr;
    if (ks > 1 && groups <= U4V_ARRIVE_CAP && ctx.curr_stream_no == 0) {
        arrive = u4v_arrive(ctx);
    }
    if (arrive == nullptr) {
        ks = 1;
    }
    ks = std::max(1, std::min(ks, n_units));
    ggml_cuda_pool_alloc<float> part(ctx.pool());
    if (ks > 1) {
        part.alloc((size_t) groups*ks*NRW*NA*32);
    }
    k_u4v_gemm_group<P, NCG, NT, NKW, NRW><<<dim3(groups, ks), dim3(32, NKW, NRW), 0, stream>>>(
        desc, (const u4v_pack<P> *) packs, ks > 1 ? part.get() : nullptr, arrive,
        n_units, ncols, ncg_all, 0);
}

template <int P>
static bool u4v_run_group(ggml_backend_cuda_context & ctx, ggml_tensor * const * dsts, int n_mem, int nkw, int ks) {
    const ggml_tensor * src1 = dsts[0]->src[1];
    const int n_cols = (int) dsts[0]->src[0]->ne[0];
    const int t_cols = (int) src1->ne[1];
    const int x_ld   = (int) (src1->nb[1]/sizeof(float));
    if (t_cols < 1 || t_cols > U4V_MAX_COLS || (n_cols % U4V_UNIT_K) != 0 ||
            src1->ne[0] != n_cols || src1->nb[0] != sizeof(float) || (src1->nb[1] % 16) != 0 ||
            (((uintptr_t) src1->data) % 16) != 0) {
        return false;
    }
    const int n_units = n_cols/U4V_UNIT_K;
    const int ncg     = (t_cols + 7)/8;
    if (nkw == 2 && ncg == 1) {
        return false;
    }
    const int nt  = 2;
    const int nrw = (nkw == 2 && ncg >= 3) ? 2 : 1;

    u4v_group_desc desc = {};
    desc.n_mem = n_mem;
    int grp_acc = 0;
    for (int k = 0; k < n_mem; ++k) {
        const ggml_tensor * w   = dsts[k]->src[0];
        const ggml_tensor * out = dsts[k];
        const int n_rows = (int) w->ne[1];
        if (n_rows < U4V_TILE_ROWS || (n_rows % U4V_TILE_ROWS) != 0 ||
                out->ne[0] != n_rows || out->ne[1] != t_cols || out->nb[0] != sizeof(float)) {
            return false;
        }
        const int n_rt = n_rows / U4V_TILE_ROWS;
        grp_acc += (n_rt + nt*nrw - 1) / (nt*nrw);
        desc.w[k]       = (const uint8_t *) w->data;
        desc.y[k]       = (float *) out->data;
        desc.n_rt[k]    = n_rt;
        desc.y_ld[k]    = (int) (out->nb[1]/sizeof(float));
        desc.grp_end[k] = grp_acc;
    }
    // Decline rather than degrading ks if combined groups exceed the arrival-counter capacity.
    if (ks > 1 && (grp_acc > U4V_ARRIVE_CAP || ctx.curr_stream_no != 0)) {
        return false;
    }

    const size_t need = (size_t) n_units*ncg*sizeof(u4v_pack<P>);
    cudaStream_t stream = ctx.stream();
    bool fresh = true;
    char * packs = u4v_pack_slot(ctx, src1, n_cols, t_cols, x_ld, P, need, fresh);
    ggml_cuda_pool_alloc<char> pool_packs(ctx.pool());
    if (packs == nullptr) {
        packs = pool_packs.alloc(need);
    }
    if (fresh) {
        k_u4v_quant<P><<<dim3(n_units, ncg), dim3(32, 8), 0, stream>>>(
            (const float *) src1->data, (u4v_pack<P> *) packs, t_cols, x_ld, ncg);
    }

    if (nkw == 4) {
        switch (ncg) {
            case 1:  u4v_launch_group<P, 1, 2, 4, 1>(ctx, desc, packs, n_units, t_cols, ncg, ks); break;
            case 2:  u4v_launch_group<P, 2, 2, 4, 1>(ctx, desc, packs, n_units, t_cols, ncg, ks); break;
            case 3:  u4v_launch_group<P, 3, 2, 4, 1>(ctx, desc, packs, n_units, t_cols, ncg, ks); break;
            default: u4v_launch_group<P, 4, 2, 4, 1>(ctx, desc, packs, n_units, t_cols, ncg, ks); break;
        }
    } else {
        switch (ncg) {
            case 2:  u4v_launch_group<P, 2, 2, 2, 1>(ctx, desc, packs, n_units, t_cols, ncg, ks); break;
            case 3:  u4v_launch_group<P, 3, 2, 2, 2>(ctx, desc, packs, n_units, t_cols, ncg, ks); break;
            default: u4v_launch_group<P, 4, 2, 2, 2>(ctx, desc, packs, n_units, t_cols, ncg, ks); break;
        }
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}

static bool u4v_overlap(const ggml_tensor * a, const ggml_tensor * b) {
    if (!a || !b || !a->data || !b->data) {
        return false;
    }
    const uintptr_t a0 = (uintptr_t) a->data, a1 = a0 + ggml_nbytes(a);
    const uintptr_t b0 = (uintptr_t) b->data, b1 = b0 + ggml_nbytes(b);
    return a0 < b1 && b0 < a1;
}

} // namespace

bool g15_u4v_enabled() {
    static const bool on = u4v_env("GGML_CUDA_U4V", 1) != 0;
    return on;
}

bool g15_u4v_group_enabled() {
    static const bool on = u4v_env("GGML_CUDA_U4V_GROUP", 1) != 0;
    return on;
}

int g15_u4v_planes() {
    static const int p = u4v_env("GGML_CUDA_U4V_BITS", 16) == 12 ? 3 : 4;
    return p;
}

bool g15_u4v_mul_mat(ggml_backend_cuda_context & ctx, const void * w, int n_rows, int n_cols,
                     const ggml_tensor * src1, ggml_tensor * dst) {
    if (!g15_u4v_enabled() || !u4v_run(ctx, w, nullptr, n_rows, n_cols, src1, dst)) {
        return false;
    }
    if (!g_u4v_logged.test_and_set(std::memory_order_relaxed)) {
        GGML_LOG_INFO("g15-u4v: ENGAGED few-column verify GEMM (%d-bit activations, up to %d columns)\n",
                g15_u4v_planes()*4, U4V_MAX_COLS);
    }
    return true;
}

int g15_u4v_try_glu(ggml_backend_cuda_context & ctx, ggml_cgraph * cgraph, int i) {
    if (!g15_u4v_enabled() || !u4v_glu_enabled() || !g15_q4u_s4_active() || i + 2 >= cgraph->n_nodes ||
            ctx.curr_stream_no != 0 || !ctx.stream_context().concurrent_events.empty()) {
        return 0;
    }
    if (!ggml_can_fuse_subgraph(cgraph, i, { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_GLU }, { i + 2 })) {
        return 0;
    }
    ggml_tensor * glu = cgraph->nodes[i + 2];
    if (ggml_get_glu_op(glu) != GGML_GLU_OP_SWIGLU || glu->src[1] == nullptr || ggml_get_op_params_i32(glu, 1) != 0) {
        return 0;
    }
    ggml_tensor * gate = glu->src[0];
    ggml_tensor * up   = glu->src[1];
    if (!((gate == cgraph->nodes[i] && up == cgraph->nodes[i + 1]) || (gate == cgraph->nodes[i + 1] && up == cgraph->nodes[i]))) {
        return 0;
    }
    const ggml_tensor * wg = gate->src[0];
    const ggml_tensor * wu = up->src[0];
    const ggml_tensor * x  = gate->src[1];
    if (x == nullptr || x != up->src[1] || x->type != GGML_TYPE_F32 || glu->type != GGML_TYPE_F32 ||
            wg->type != GGML_TYPE_Q4_K || wu->type != GGML_TYPE_Q4_K || !ggml_are_same_shape(wg, wu) ||
            wg->ne[2] != 1 || wg->ne[3] != 1 || x->ne[2] != 1 || x->ne[3] != 1 || !ggml_is_contiguous(glu) ||
            glu->ne[0] != wg->ne[1] || glu->ne[1] != x->ne[1] || x->ne[1] > U4V_MAX_COLS) {
        return 0;
    }
    for (const ggml_tensor * w : { wg, wu }) {
        if (!w->buffer || ggml_backend_buffer_get_type(w->buffer) != ggml_backend_cuda_buffer_type(ctx.device)) {
            return 0;
        }
    }
    if (!g15_q4u_s4_is_packed(wg) || !g15_q4u_s4_is_packed(wu)) {
        return 0;
    }
    // glu may share memory with x (x is dead after its last reader): the activation is quantized into its packs before
    // the GEMM launch that writes glu, on the same stream.
    if (!u4v_run(ctx, wg->data, wu->data, (int) wg->ne[1], (int) wg->ne[0], x, glu)) {
        return 0;
    }
    if (!g_u4v_glu_logged.test_and_set(std::memory_order_relaxed)) {
        GGML_LOG_INFO("g15-u4v: ENGAGED fused gate + up + SwiGLU (%d-bit activations)\n", g15_u4v_planes()*4);
    }
    return 2;
}

int g15_u4v_try_group(ggml_backend_cuda_context & ctx, ggml_cgraph * cgraph, int i) {
    if (!g15_u4v_enabled() || !g15_u4v_group_enabled() || !g15_q4u_s4_active() ||
            ctx.curr_stream_no != 0 || !ctx.stream_context().concurrent_events.empty()) {
        return 0;
    }
    ggml_tensor * a = cgraph->nodes[i];
    if (!a || a->op != GGML_OP_MUL_MAT || !a->src[0] || !a->src[1] ||
            a->src[0]->type != GGML_TYPE_Q4_K || a->src[1]->type != GGML_TYPE_F32 || a->type != GGML_TYPE_F32 ||
            ggml_get_op_params_i32(a, 1) != 0 || (a->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
        return 0;
    }
    const ggml_tensor * src1 = a->src[1];
    if (src1->ne[1] < 1 || src1->ne[1] > U4V_MAX_COLS || src1->ne[2] != 1 || src1->ne[3] != 1) {
        return 0;
    }
    const auto buft = ggml_backend_cuda_buffer_type(ctx.device);
    auto member_ok = [&](const ggml_tensor * n) -> bool {
        if (!n || n->op != GGML_OP_MUL_MAT || !n->src[0] || !n->src[1] ||
                n->src[1] != src1 || n->type != GGML_TYPE_F32 ||
                ggml_get_op_params_i32(n, 1) != 0 || (n->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 ||
                n->ne[2] != 1 || n->ne[3] != 1) {
            return false;
        }
        const ggml_tensor * w = n->src[0];
        return w->type == GGML_TYPE_Q4_K && w->ne[0] == a->src[0]->ne[0] &&
               w->ne[2] == 1 && w->ne[3] == 1 &&
               w->buffer && ggml_backend_buffer_get_type(w->buffer) == buft &&
               g15_q4u_s4_is_packed(w);
    };
    if (!member_ok(a)) {
        return 0;
    }
    const int64_t n_cols64 = a->src[0]->ne[0];
    if (n_cols64 <= 0 || (n_cols64 % U4V_UNIT_K) != 0 || n_cols64 > INT_MAX ||
            a->src[0]->ne[1] < U4V_TILE_ROWS || (a->src[0]->ne[1] % U4V_TILE_ROWS) != 0 ||
            a->src[0]->ne[1] > INT_MAX) {
        return 0;
    }
    const int ncg     = (int) ((src1->ne[1] + 7) / 8);
    const int n_units = (int) (n_cols64 / U4V_UNIT_K);
    int nkw0 = 0, ks0 = 0;
    u4v_effective_reduce(ncg, (int) a->src[0]->ne[1], n_units, ctx.curr_stream_no, nkw0, ks0);

    ggml_tensor * dsts[U4V_GRP_MAX] = { a };
    int n = 1;
    while (i + n < cgraph->n_nodes && n < U4V_GRP_MAX && member_ok(cgraph->nodes[i + n])) {
        const ggml_tensor * wk = cgraph->nodes[i + n]->src[0];
        if (wk->ne[1] < U4V_TILE_ROWS || (wk->ne[1] % U4V_TILE_ROWS) != 0 || wk->ne[1] > INT_MAX) {
            break;
        }
        int nkw_k = 0, ks_k = 0;
        u4v_effective_reduce(ncg, (int) wk->ne[1], n_units, ctx.curr_stream_no, nkw_k, ks_k);
        if (nkw_k != nkw0 || ks_k != ks0) {
            break;
        }
        dsts[n] = cgraph->nodes[i + n];
        ++n;
    }
    // Never steal a trailing {gate, up} pair from a following GLU node (at any group size or boundary).
    if (n >= 2 && i + n < cgraph->n_nodes && cgraph->nodes[i + n]->op == GGML_OP_GLU) {
        const ggml_tensor * g = cgraph->nodes[i + n];
        if ((g->src[0] == dsts[n - 2] && g->src[1] == dsts[n - 1]) ||
                (g->src[1] == dsts[n - 2] && g->src[0] == dsts[n - 1])) {
            n -= 2;
        }
    } else if (n >= 2 && i + n + 1 < cgraph->n_nodes &&
            cgraph->nodes[i + n]->op == GGML_OP_MUL_MAT && cgraph->nodes[i + n + 1]->op == GGML_OP_GLU) {
        const ggml_tensor * g = cgraph->nodes[i + n + 1];
        if ((g->src[0] == dsts[n - 1] && g->src[1] == cgraph->nodes[i + n]) ||
                (g->src[1] == dsts[n - 1] && g->src[0] == cgraph->nodes[i + n])) {
            n -= 1;
        }
    }
    if (n < 2) {
        return 0;
    }
    for (int k = 0; k < n; ++k) {
        if (u4v_overlap(dsts[k], src1)) {
            return 0;
        }
        for (int l = k + 1; l < n; ++l) {
            if (u4v_overlap(dsts[k], dsts[l])) {
                return 0;
            }
        }
    }
    const int planes = g15_u4v_planes();
    const bool ok = (planes == 3) ? u4v_run_group<3>(ctx, dsts, n, nkw0, ks0) : u4v_run_group<4>(ctx, dsts, n, nkw0, ks0);
    if (!ok) {
        return 0;
    }
    if (!g_u4v_grp_logged.test_and_set(std::memory_order_relaxed)) {
        GGML_LOG_INFO("g15-u4v: ENGAGED segmented Q4U verify group (first: %d matmuls, K=%lld, %lld cols; GGML_CUDA_U4V_GROUP=0 disables)\n",
                n, (long long) a->src[0]->ne[0], (long long) src1->ne[1]);
    }
    return n - 1;
}

#else

bool g15_u4v_enabled() { return false; }
bool g15_u4v_group_enabled() { return false; }
int  g15_u4v_planes() { return 4; }
bool g15_u4v_mul_mat(ggml_backend_cuda_context &, const void *, int, int, const ggml_tensor *, ggml_tensor *) { return false; }
int  g15_u4v_try_glu(ggml_backend_cuda_context &, ggml_cgraph *, int) { return 0; }
int  g15_u4v_try_group(ggml_backend_cuda_context &, ggml_cgraph *, int) { return 0; }

#endif
