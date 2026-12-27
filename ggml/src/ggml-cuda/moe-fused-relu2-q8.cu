#include "moe-fused-relu2-q8.cuh"
#include "moe-fused-relu2-q8-kernels.cuh"
#include "amp-me.cuh"
#include "moe-coalesced-mmvq.cuh"
#include "moe-sparse-down.cuh"
#include "mmid-mxfp4-down.cuh"
#include "mmid-mxfp4-down-common.h"
#include "nano-mmid2.cuh"
#include "mmvq.cuh"
#include "nemotron-moe.cuh"
#include "ggml-defaults.h"

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <unordered_map>
#include <vector>

// from mmq.cuh, which would also instantiate the mmq kernels in this unit
bool ggml_cuda_should_use_mmq(enum ggml_type type, int cc, int64_t ne11, int64_t n_experts);

namespace {

constexpr size_t RELU2_Q8_BUF_CAP   = size_t(8) << 20;
constexpr size_t RELU2_Q8_BUF_GRAIN = size_t(1) << 20;

struct relu2_q8_record {
    uint64_t            epoch    = 0;
    const ggml_tensor * consumer = nullptr;
    const void        * act      = nullptr;
    const void        * ids      = nullptr;
    int                 layout   = MOE_FUSED_LAYOUT_NONE;
    size_t              bytes    = 0;
};

struct relu2_q8_state {
    int                 device = -1;
    char              * buf    = nullptr;
    size_t              cap    = 0;
    // Grown-out buffers stay alive until the context is freed: captured CUDA graphs may still point at them.
    std::vector<char *> retired;
    relu2_q8_record     rec;
};

std::mutex                                                              g_relu2_q8_mutex;
std::unordered_map<const ggml_backend_cuda_context *, relu2_q8_state>   g_relu2_q8_states;
std::atomic<uint32_t>                                                   g_relu2_q8_logged{0};
std::atomic<bool>                                                       g_relu2_q8_elide_off{false};

bool relu2_q8_env_on() {
    static const bool on = [] {
        const char * e = std::getenv("GGML_CUDA_FUSED_RELU2_Q8");
        if (e != nullptr && e[0] != '\0') {
            return std::atoi(e) != 0;
        }
        return !ggml_defaults_legacy();
    }();
    return on;
}

struct relu2_chain {
    int                 n       = 0;
    bool                softcap = false;
    float               scale   = 1.0f;
    float               cap     = 1.0f;
    const ggml_tensor * x       = nullptr;
    ggml_tensor       * out     = nullptr;
    const ggml_tensor * mmid    = nullptr;
};

bool is_unary(const ggml_tensor * t, ggml_unary_op op) {
    return t->op == GGML_OP_UNARY && ggml_get_unary_op(t) == op;
}

bool scale_no_bias(const ggml_tensor * t) {
    float bias;
    memcpy(&bias, (const float *) t->op_params + 1, sizeof(float));
    return t->op == GGML_OP_SCALE && bias == 0.0f;
}

int relu2_match(const ggml_cgraph * cg, int i, relu2_chain & c) {
    c = relu2_chain();
    const int n_nodes = cg->n_nodes;
    int r = -1;
    if (i + 2 < n_nodes && is_unary(cg->nodes[i], GGML_UNARY_OP_RELU)) {
        r = i;
    } else if (i + 5 < n_nodes && scale_no_bias(cg->nodes[i]) && is_unary(cg->nodes[i + 1], GGML_UNARY_OP_TANH) &&
            scale_no_bias(cg->nodes[i + 2]) && is_unary(cg->nodes[i + 3], GGML_UNARY_OP_RELU) &&
            cg->nodes[i + 1]->src[0] == cg->nodes[i] && cg->nodes[i + 2]->src[0] == cg->nodes[i + 1] &&
            cg->nodes[i + 3]->src[0] == cg->nodes[i + 2]) {
        r = i + 3;
        c.softcap = true;
        memcpy(&c.scale, cg->nodes[i]->op_params,     sizeof(float));
        memcpy(&c.cap,   cg->nodes[i + 2]->op_params, sizeof(float));
    } else {
        return 0;
    }
    const ggml_tensor * relu = cg->nodes[r];
    ggml_tensor       * sqr  = cg->nodes[r + 1];
    const ggml_tensor * mmid = cg->nodes[r + 2];
    if (sqr->op != GGML_OP_SQR || sqr->src[0] != relu || mmid->op != GGML_OP_MUL_MAT_ID || mmid->src[1] != sqr) {
        return 0;
    }
    c.x = c.softcap ? cg->nodes[i]->src[0] : relu->src[0];
    if (c.x->type != GGML_TYPE_F32 || sqr->type != GGML_TYPE_F32 || !ggml_is_contiguous(c.x) || !ggml_is_contiguous(sqr) ||
            ggml_nelements(c.x) != ggml_nelements(sqr) || sqr->ne[3] != 1 || mmid->src[2] == nullptr) {
        return 0;
    }
    c.out  = sqr;
    c.mmid = mmid;
    c.n    = r + 3 - i;
    return c.n;
}

bool aos_type_ok(ggml_type t) {
    switch (t) {
        case GGML_TYPE_MXFP4:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_IQ4_XS:
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_IQ3_S:
        case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_IQ2_S:
            return true;
        default:
            return false;
    }
}

// Which activation layout the MUL_MAT_ID dispatch is going to read; mirrors the order in ggml_cuda_mul_mat_id.
// A wrong guess only costs the extra quantized writes: the consumer misses the lookup and quantizes the f32 output.
int relu2_consumer_layout(ggml_backend_cuda_context & ctx, const ggml_tensor * mmid) {
    // Lossless channel-major sparse down-projection reads FP32 directly and never consumes Q8_1.
    if (ggml_cuda_moe_sparse_down_owns(mmid)) {
        return MOE_FUSED_LAYOUT_NONE;
    }
    if (ctx.nano_mmid2_force == 0 && ggml_cuda_mmid_mxfp4_down_would_claim(ctx, mmid)) {
        return MOE_FUSED_LAYOUT_SOA;
    }
    if (ggml_cuda_nano_mmid2_would_claim(ctx, mmid)) {
        return MOE_FUSED_LAYOUT_NONE;
    }
    const ggml_tensor * src0 = mmid->src[0];
    if (!aos_type_ok(src0->type) || mmid->type != GGML_TYPE_F32) {
        return MOE_FUSED_LAYOUT_NONE;
    }
    if (src0->ne[0] >= GGML_CUDA_AMP_ME_MIN_COLS && ggml_cuda_amp_me_can(ctx, src0, mmid->src[1], mmid->src[2])) {
        return MOE_FUSED_LAYOUT_NONE; // amp-me.cu reads the f32 activation
    }
    const int layout = src0->type == GGML_TYPE_IQ4_XS ? MOE_FUSED_LAYOUT_AOS_IQ4 : MOE_FUSED_LAYOUT_AOS;
    const int cc     = ggml_cuda_info().devices[ctx.device].cc;
    const int64_t ne2 = mmid->ne[2];
    // per-route MMVQ, or the coalesced matvec in its place: both read the AoS copy
    if (ne2 <= MMVQ_MAX_BATCH_SIZE && ne2 <= get_mmvq_mmid_max_batch(src0->type, cc)) {
        return layout;
    }
    if (!ggml_cuda_should_use_mmq(src0->type, cc, mmid->src[1]->ne[2], src0->ne[2]) && ggml_cuda_moe_coalesced_would_claim(ctx, mmid)) {
        return layout;
    }
    return MOE_FUSED_LAYOUT_NONE;
}

int64_t relu2_q8_cols(const ggml_tensor * act, int layout) {
    return layout == MOE_FUSED_LAYOUT_SOA ? act->ne[0] : GGML_PAD(act->ne[0], MATRIX_ROW_PADDING);
}

size_t relu2_q8_bytes(const ggml_tensor * act, int layout) {
    const int64_t rows = act->ne[1] * act->ne[2] * act->ne[3];
    if (layout == MOE_FUSED_LAYOUT_SOA) {
        return mmid_mxfp4_down_scratch_bytes(rows, act->ne[0] / QK8_1);
    }
    return (size_t) rows * relu2_q8_cols(act, layout) / QK8_1 * sizeof(block_q8_1);
}

// Caller holds g_relu2_q8_mutex. Returns nullptr when the buffer would have to grow during stream capture.
char * relu2_q8_reserve(relu2_q8_state & s, int device, size_t bytes, cudaStream_t stream) {
    if (bytes == 0 || bytes > RELU2_Q8_BUF_CAP) {
        return nullptr;
    }
    if (s.cap >= bytes) {
        return s.buf;
    }
    if (stream != nullptr) {
        cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
        CUDA_CHECK(cudaStreamIsCapturing(stream, &st));
        if (st != cudaStreamCaptureStatusNone) {
            return nullptr;
        }
    }
    const size_t want = (bytes + RELU2_Q8_BUF_GRAIN - 1) / RELU2_Q8_BUF_GRAIN * RELU2_Q8_BUF_GRAIN;
    ggml_cuda_set_device(device);
    char * p = nullptr;
    if (cudaMalloc((void **) &p, want) != cudaSuccess) {
        (void) cudaGetLastError();
        return nullptr;
    }
    if (s.buf != nullptr) {
        s.retired.push_back(s.buf);
    }
    s.device = device;
    s.buf    = p;
    s.cap    = want;
    return p;
}

void relu2_q8_log_once(int device, int layout, const relu2_chain & c, bool write_y) {
    if (device < 0 || device >= 32) {
        return;
    }
    const uint32_t bit = 1u << (unsigned) device;
    if ((g_relu2_q8_logged.fetch_or(bit, std::memory_order_relaxed) & bit) == 0u) {
        static const char * names[] = { "none", "soa", "aos", "aos-iq4" };
        fprintf(stderr, "[FUSED-RELU2-Q8] ENGAGED device %d: %s relu^2 -> q8_1 (%s%s) for %s type=%s K=%lld rows=%lld\n",
                device, c.softcap ? "softcap" : "plain", names[layout], write_y ? ", f32 written" : ", f32 skipped", c.mmid->name,
                ggml_type_name(c.mmid->src[0]->type), (long long) c.out->ne[0], (long long) (c.out->ne[1] * c.out->ne[2]));
    }
}

} // namespace

int ggml_cuda_moe_fused_relu2_q8_match(const ggml_cgraph * cgraph, int i) {
    relu2_chain c;
    return relu2_match(cgraph, i, c);
}

bool ggml_cuda_moe_fused_relu2_q8_elide_ok() {
    return !g_relu2_q8_elide_off.load(std::memory_order_relaxed) && !ggml_cuda_nemotron_moe_enabled();
}

bool ggml_cuda_moe_fused_relu2_q8_run(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i, int n_chain, bool write_y) {
    if (!relu2_q8_env_on() || ctx.curr_stream_no != 0) {
        return false;
    }
    relu2_chain c;
    if (relu2_match(cgraph, i, c) != n_chain || c.out->data == nullptr || c.x->data == nullptr) {
        return false;
    }
    const int layout = relu2_consumer_layout(ctx, c.mmid);
    if (layout == MOE_FUSED_LAYOUT_NONE) {
        return false;
    }
    const ggml_tensor * act = c.out;
    if (layout == MOE_FUSED_LAYOUT_SOA && act->ne[0] % QK8_1 != 0) {
        return false;
    }
    const size_t  bytes  = relu2_q8_bytes(act, layout);
    const int64_t n_rows = act->ne[1] * act->ne[2] * act->ne[3];
    cudaStream_t  stream = ctx.stream();

    char * buf = nullptr;
    {
        std::lock_guard<std::mutex> lock(g_relu2_q8_mutex);
        relu2_q8_state & s = g_relu2_q8_states[&ctx];
        buf = relu2_q8_reserve(s, ctx.device, bytes, stream);
        if (buf == nullptr) {
            return false;
        }
        s.rec.epoch    = ctx.graph_epoch;
        s.rec.consumer = c.mmid;
        s.rec.act      = act->data;
        s.rec.ids      = c.mmid->src[2]->data;
        s.rec.layout   = layout;
        s.rec.bytes    = bytes;
    }

    const ggml_tensor * ids = c.mmid->src[2];
    const bool route_rows = ids->type == GGML_TYPE_I32 && ids->nb[0] == sizeof(int32_t) && ids->ne[2] == 1 && ids->ne[3] == 1 &&
                            act->ne[1] == ids->ne[0] && act->ne[2] == ids->ne[1];

    moe_fused_q8_args a;
    a.x          = (const float *) c.x->data;
    a.y          = write_y ? (float *) act->data : nullptr;
    a.q          = buf;
    a.q_d        = layout == MOE_FUSED_LAYOUT_SOA ? (half *) (buf + mmid_mxfp4_down_q8_d_offset(n_rows, act->ne[0] / QK8_1)) : nullptr;
    a.ids        = route_rows ? (const int32_t *) ids->data : nullptr;
    a.ne0        = act->ne[0];
    a.ne0_q      = relu2_q8_cols(act, layout);
    a.scale      = c.scale;
    a.cap        = c.cap;
    a.n_exp      = (int) c.mmid->src[0]->ne[2];
    a.n_ids      = (int) ids->ne[0];
    a.ids_stride = (int) (ids->nb[1] / sizeof(int32_t));
    if (c.softcap) {
        moe_fused_relu2_q8_launch<true>(a, layout, n_rows, stream);
    } else {
        moe_fused_relu2_q8_launch<false>(a, layout, n_rows, stream);
    }
    CUDA_CHECK(cudaGetLastError());
    relu2_q8_log_once(ctx.device, layout, c, write_y);
    return true;
}

char * ggml_cuda_moe_fused_act_lookup(ggml_backend_cuda_context & ctx, const ggml_tensor * mmid, int layout, size_t bytes) {
    if (ctx.curr_stream_no != 0 || mmid == nullptr || mmid->src[1] == nullptr || mmid->src[2] == nullptr) {
        return nullptr;
    }
    std::lock_guard<std::mutex> lock(g_relu2_q8_mutex);
    auto it = g_relu2_q8_states.find(&ctx);
    if (it == g_relu2_q8_states.end()) {
        return nullptr;
    }
    relu2_q8_record & r = it->second.rec;
    const bool hit = r.consumer == mmid && r.epoch == ctx.graph_epoch && r.act == mmid->src[1]->data &&
                     r.ids == mmid->src[2]->data && r.layout == layout && r.bytes == bytes;
    if (!hit) {
        return nullptr;
    }
    r = relu2_q8_record();
    return it->second.buf;
}

bool ggml_cuda_moe_fused_act_unclaimed(ggml_backend_cuda_context & ctx, const ggml_tensor * mmid) {
    std::lock_guard<std::mutex> lock(g_relu2_q8_mutex);
    auto it = g_relu2_q8_states.find(&ctx);
    if (it == g_relu2_q8_states.end() || it->second.rec.consumer != mmid || it->second.rec.epoch != ctx.graph_epoch) {
        return false;
    }
    it->second.rec = relu2_q8_record();
    if (!g_relu2_q8_elide_off.exchange(true, std::memory_order_relaxed)) {
        fprintf(stderr, "[FUSED-RELU2-Q8] %s did not read the quantized activation: f32 relu^2 output written again from now on\n",
                mmid->name);
    }
    return true;
}

void ggml_cuda_moe_fused_prepare(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph) {
    ggml_cuda_moe_coalesced_prepare(ctx, cgraph);
    if (!relu2_q8_env_on()) {
        return;
    }
    size_t need = 0;
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        relu2_chain c;
        if (relu2_match(cgraph, i, c) == 0 || c.out->data == nullptr) {
            continue;
        }
        const int layout = relu2_consumer_layout(ctx, c.mmid);
        if (layout != MOE_FUSED_LAYOUT_NONE) {
            const size_t b = relu2_q8_bytes(c.out, layout);
            need = b <= RELU2_Q8_BUF_CAP && b > need ? b : need;
        }
    }
    if (need == 0) {
        return;
    }
    std::lock_guard<std::mutex> lock(g_relu2_q8_mutex);
    relu2_q8_reserve(g_relu2_q8_states[&ctx], ctx.device, need, nullptr);
}

void ggml_cuda_moe_fused_on_ctx_free(ggml_backend_cuda_context * ctx) {
    ggml_cuda_moe_coalesced_on_ctx_free(ctx);
    std::lock_guard<std::mutex> lock(g_relu2_q8_mutex);
    auto it = g_relu2_q8_states.find(ctx);
    if (it == g_relu2_q8_states.end()) {
        return;
    }
    relu2_q8_state & s = it->second;
    if (s.device >= 0) {
        ggml_cuda_set_device(s.device);
        if (s.buf != nullptr) {
            CUDA_CHECK(cudaFree(s.buf));
        }
        for (char * p : s.retired) {
            CUDA_CHECK(cudaFree(p));
        }
    }
    g_relu2_q8_states.erase(it);
}
