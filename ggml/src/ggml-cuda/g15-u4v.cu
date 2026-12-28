#include "g15-u4v.cuh"
#include "g15-q4u-s4.cuh"
#include "g15-u4v-kern.cuh"
#include "ctx-release.cuh"
#include "ggml-impl.h"

#include <atomic>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <vector>

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

static_assert(U4V_TILE_ROWS == G15_Q4U_TILE_ROWS && U4V_UNIT_K == G15_Q4U_GROUP_K && U4V_TILE_BYTES == G15_Q4U_TILE_BYTES &&
              U4V_DM_OFF == G15_Q4U_DM_OFFSET && U4V_M_OFF == G15_Q4U_M_OFFSET, "u4v and q4u tile layouts differ");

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
    std::vector<char *> retired;
};

std::mutex                                                 g_u4v_mu;
std::map<const ggml_backend_cuda_context *, u4v_ctx_state> & g_u4v_state = *new std::map<const ggml_backend_cuda_context *, u4v_ctx_state>; // never destroyed, see ctx-release.cuh
std::atomic_flag                                           g_u4v_logged     = ATOMIC_FLAG_INIT;
std::atomic_flag                                           g_u4v_glu_logged = ATOMIC_FLAG_INIT;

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
        // the old buffer may still be referenced by captured graphs of this context: it is kept until the context ends
        if (v->buf != nullptr) {
            st.retired.push_back(v->buf);
        }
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

static void u4v_ctx_free(const void * ctx) {
    std::lock_guard<std::mutex> lk(g_u4v_mu);
    const auto it = g_u4v_state.find(static_cast<const ggml_backend_cuda_context *>(ctx));
    if (it == g_u4v_state.end()) {
        return;
    }
    for (const u4v_slot & s : it->second.slots) {
        cudaFree(s.buf);
    }
    for (char * p : it->second.retired) {
        cudaFree(p);
    }
    cudaFree(it->second.arrive);
    g_u4v_state.erase(it);
}
const ggml_cuda_ctx_release g_u4v_release(u4v_ctx_free);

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

} // namespace

bool g15_u4v_enabled() {
    static const bool on = u4v_env("GGML_CUDA_U4V", 1) != 0;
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

#else

bool g15_u4v_enabled() { return false; }
int  g15_u4v_planes() { return 4; }
bool g15_u4v_mul_mat(ggml_backend_cuda_context &, const void *, int, int, const ggml_tensor *, ggml_tensor *) { return false; }
int  g15_u4v_try_glu(ggml_backend_cuda_context &, ggml_cgraph *, int) { return 0; }

#endif
