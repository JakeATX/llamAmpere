#include "moe-coalesced-mmvq.cuh"
#include "moe-coalesced-mmvq-kernels.cuh"
#include "moe-fused-relu2-q8.cuh"
#include "ggml-defaults.h"

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <unordered_map>

// from quantize.cuh, which would also instantiate the mmq kernels in this unit
void quantize_row_q8_1_cuda(
        const float * x, const int32_t * ids, void * vy,
        ggml_type type_src0, int64_t ne00, int64_t s01, int64_t s02, int64_t s03,
        int64_t ne0, int64_t ne1, int64_t ne2, int64_t ne3, cudaStream_t stream);

namespace {

constexpr int    COAL_MIN_TOK  = 2;
constexpr int    COAL_MAX_TOK  = 16;
constexpr size_t COAL_MAP_SIZE = 8192;
static_assert(MOE_COMPACT_HDR_BYTES + MOE_COMPACT_MAX_PAIRS * sizeof(moe_route_group) <= COAL_MAP_SIZE, "group map slot");

struct coal_map_key {
    const ggml_tensor * ids        = nullptr;
    const void        * ids_data   = nullptr;
    uint64_t            epoch      = 0;
    int                 n_exp      = 0;
    int                 n_ids      = 0;
    int                 n_tok      = 0;
    int                 ids_stride = 0;

    bool operator==(const coal_map_key & o) const {
        return ids == o.ids && ids_data == o.ids_data && epoch == o.epoch && n_exp == o.n_exp && n_ids == o.n_ids &&
               n_tok == o.n_tok && ids_stride == o.ids_stride;
    }
};

struct coal_state {
    int          device = -1;
    char       * map    = nullptr;
    coal_map_key key;
    bool         key_valid = false;
};

std::mutex                                                       g_coal_mutex;
std::unordered_map<const ggml_backend_cuda_context *, coal_state> g_coal_states;
std::atomic<uint32_t>                                            g_coal_logged{0};

bool coal_env_flag(const char * name) {
    const char * e = std::getenv(name);
    if (e != nullptr && e[0] != '\0') {
        return std::atoi(e) != 0;
    }
    return !ggml_defaults_legacy();
}

bool coal_enabled() {
    static const bool on = coal_env_flag("GGML_CUDA_MOE_SMEM_COMPACT");
    return on;
}

bool coal_route_reuse() {
    static const bool on = coal_env_flag("GGML_CUDA_MOE_ROUTE_REUSE");
    return on;
}

// Narrower rows leave lanes of the 32-lane row walk idle (K = 768 MXFP4: 24 blocks per row).
int64_t coal_min_k() {
    static const int64_t k = [] {
        const char * e = std::getenv("GGML_CUDA_MOE_SMEM_MIN_K");
        return e != nullptr && e[0] != '\0' ? (int64_t) std::atoll(e) : (int64_t) 1024;
    }();
    return k;
}

// Rows of 512 to 1,023 values in blocks of 32: the down matrices of small experts, which K-quant files store as Q5_0, Q5_1 or Q8_0 because 256 does not divide
// the row. Also those two Q5 types at any width.
bool coal_narrow() {
    static const bool on = [] { const char * e = std::getenv("GGML_CUDA_MOE_SMEM_NARROW"); return e != nullptr && std::atoi(e) != 0; }(); // off until measured
    return on;
}

bool coal_row_ok(ggml_type t, int64_t k) {
    const bool q5 = t == GGML_TYPE_Q5_0 || t == GGML_TYPE_Q5_1;
    if (k >= coal_min_k() && !q5) {
        return true;
    }
    return coal_narrow() && (q5 || t == GGML_TYPE_Q8_0 || t == GGML_TYPE_Q4_0 || t == GGML_TYPE_IQ4_NL) && k >= 512 && k % 64 == 0;
}

bool coal_type_ok(ggml_type t) {
    switch (t) {
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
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

// Caller holds g_coal_mutex. Returns nullptr when the buffer is missing and the stream is capturing.
char * coal_map_reserve(coal_state & s, int device, cudaStream_t stream) {
    if (s.map != nullptr) {
        return s.map;
    }
    if (stream != nullptr) {
        cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
        CUDA_CHECK(cudaStreamIsCapturing(stream, &st));
        if (st != cudaStreamCaptureStatusNone) {
            return nullptr;
        }
    }
    ggml_cuda_set_device(device);
    char * p = nullptr;
    if (cudaMalloc((void **) &p, COAL_MAP_SIZE) != cudaSuccess) {
        (void) cudaGetLastError();
        return nullptr;
    }
    s.device = device;
    s.map    = p;
    return p;
}

template <ggml_type type>
void coal_launch_typed(const moe_coal_args & a, int max_groups, cudaStream_t stream) {
    moe_coalesced_mmvq_launch<type>(a, max_groups, stream);
}

void coal_launch(ggml_type type, const moe_coal_args & a, int max_groups, cudaStream_t stream) {
    switch (type) {
        case GGML_TYPE_MXFP4:   coal_launch_typed<GGML_TYPE_MXFP4>  (a, max_groups, stream); break;
        case GGML_TYPE_Q8_0:    coal_launch_typed<GGML_TYPE_Q8_0>   (a, max_groups, stream); break;
        case GGML_TYPE_Q4_0:    coal_launch_typed<GGML_TYPE_Q4_0>   (a, max_groups, stream); break;
        case GGML_TYPE_Q5_0:    coal_launch_typed<GGML_TYPE_Q5_0>   (a, max_groups, stream); break;
        case GGML_TYPE_Q5_1:    coal_launch_typed<GGML_TYPE_Q5_1>   (a, max_groups, stream); break;
        case GGML_TYPE_Q4_K:    coal_launch_typed<GGML_TYPE_Q4_K>   (a, max_groups, stream); break;
        case GGML_TYPE_Q5_K:    coal_launch_typed<GGML_TYPE_Q5_K>   (a, max_groups, stream); break;
        case GGML_TYPE_Q6_K:    coal_launch_typed<GGML_TYPE_Q6_K>   (a, max_groups, stream); break;
        case GGML_TYPE_IQ4_XS:  coal_launch_typed<GGML_TYPE_IQ4_XS> (a, max_groups, stream); break;
        case GGML_TYPE_IQ4_NL:  coal_launch_typed<GGML_TYPE_IQ4_NL> (a, max_groups, stream); break;
        case GGML_TYPE_IQ3_S:   coal_launch_typed<GGML_TYPE_IQ3_S>  (a, max_groups, stream); break;
        case GGML_TYPE_IQ3_XXS: coal_launch_typed<GGML_TYPE_IQ3_XXS>(a, max_groups, stream); break;
        case GGML_TYPE_IQ2_S:   coal_launch_typed<GGML_TYPE_IQ2_S>  (a, max_groups, stream); break;
        default: GGML_ABORT("moe coalesced mmvq: unsupported type %s", ggml_type_name(type));
    }
}

void coal_log_once(int device, const ggml_tensor * src0, int n_ids, int n_tok) {
    if (device < 0 || device >= 32) {
        return;
    }
    const uint32_t bit = 1u << (unsigned) device;
    if ((g_coal_logged.fetch_or(bit, std::memory_order_relaxed) & bit) == 0u) {
        fprintf(stderr, "[MOE-COALESCED] ENGAGED device %d: grouped MUL_MAT_ID type=%s M=%lld K=%lld n_exp=%lld n_ids=%d n_tok=%d\n",
                device, ggml_type_name(src0->type), (long long) src0->ne[1], (long long) src0->ne[0], (long long) src0->ne[2],
                n_ids, n_tok);
    }
}

} // namespace

bool ggml_cuda_moe_coalesced_would_claim(ggml_backend_cuda_context & ctx, const ggml_tensor * dst) {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    (void) ctx;
    (void) dst;
    return false;
#else
    if (!coal_enabled() || ctx.curr_stream_no != 0 || dst == nullptr || dst->op != GGML_OP_MUL_MAT_ID) {
        return false;
    }
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (!GGML_CUDA_CC_IS_NVIDIA(cc) || cc < GGML_CUDA_CC_AMPERE || cc >= GGML_CUDA_CC_ADA_LOVELACE) {
        return false;
    }
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    const ggml_tensor * ids  = dst->src[2];
    if (src0 == nullptr || src1 == nullptr || ids == nullptr || dst->src[3] != nullptr || !coal_type_ok(src0->type)) {
        return false;
    }
    if (src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 || ids->type != GGML_TYPE_I32) {
        return false;
    }
    if (src0->buffer == nullptr || ggml_backend_buffer_is_host(src0->buffer) || src0->data == nullptr ||
            src1->data == nullptr || ids->data == nullptr || dst->data == nullptr) {
        return false;
    }
    const int64_t n_ids = ids->ne[0];
    const int64_t n_tok = ids->ne[1];
    if (n_tok < COAL_MIN_TOK || n_tok > COAL_MAX_TOK || !moe_compact_shape_ok((int) n_ids, (int) n_tok)) {
        return false;
    }
    if (src0->ne[3] != 1 || src1->ne[3] != 1 || dst->ne[3] != 1 || ids->ne[2] != 1 || ids->ne[3] != 1) {
        return false;
    }
    if (!coal_row_ok(src0->type, src0->ne[0])) {
        return false;
    }
    if (src1->ne[0] != src0->ne[0] || src0->ne[0] % ggml_blck_size(src0->type) != 0 || src1->ne[2] != n_tok ||
            (src1->ne[1] != n_ids && src1->ne[1] != 1) || dst->ne[0] != src0->ne[1] || dst->ne[1] != n_ids || dst->ne[2] != n_tok) {
        return false;
    }
    if (src0->nb[0] != ggml_type_size(src0->type) || src0->nb[1] != ggml_row_size(src0->type, src0->ne[0]) ||
            src0->nb[2] < src0->nb[1] * src0->ne[1] || src1->nb[0] != sizeof(float) || dst->nb[0] != sizeof(float) ||
            ids->nb[0] != sizeof(int32_t) || ids->nb[1] % sizeof(int32_t) != 0) {
        return false;
    }
    // per-expert block offsets and q8_1 offsets have to fit the int indices of vec_dot
    const int64_t row_blocks = src0->ne[0] / ggml_blck_size(src0->type);
    const int64_t y_blocks   = GGML_PAD(src1->ne[0], MATRIX_ROW_PADDING) / QK8_1 * src1->ne[1] * src1->ne[2];
    return row_blocks * src0->ne[1] < INT32_MAX && y_blocks < INT32_MAX &&
           dst->nb[2] / sizeof(float) * n_tok < INT32_MAX;
#endif
}

bool ggml_cuda_moe_coalesced_try(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    (void) ctx;
    (void) dst;
    return false;
#else
    if (!ggml_cuda_moe_coalesced_would_claim(ctx, dst)) {
        return false;
    }
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    const ggml_tensor * ids  = dst->src[2];
    cudaStream_t stream = ctx.stream();

    const int n_ids      = (int) ids->ne[0];
    const int n_tok      = (int) ids->ne[1];
    const int n_exp      = (int) src0->ne[2];
    const int ids_stride = (int) (ids->nb[1] / sizeof(int32_t));
    const int max_groups = n_ids * n_tok;

    coal_map_key key;
    key.ids        = ids;
    key.ids_data   = ids->data;
    key.epoch      = ctx.graph_epoch;
    key.n_exp      = n_exp;
    key.n_ids      = n_ids;
    key.n_tok      = n_tok;
    key.ids_stride = ids_stride;

    char * map = nullptr;
    bool   reuse = false;
    {
        std::lock_guard<std::mutex> lock(g_coal_mutex);
        coal_state & s = g_coal_states[&ctx];
        map = coal_map_reserve(s, ctx.device, stream);
        if (map == nullptr) {
            return false;
        }
        reuse       = coal_route_reuse() && s.key_valid && s.key == key;
        s.key       = key;
        s.key_valid = true;
    }
    int             * hdr    = (int *) map;
    moe_route_group * groups = (moe_route_group *) (map + MOE_COMPACT_HDR_BYTES);
    if (!reuse) {
        moe_compact_groups_launch((const int32_t *) ids->data, n_ids, n_tok, ids_stride, n_exp, hdr, groups, max_groups, stream);
        CUDA_CHECK(cudaGetLastError());
    }

    const int64_t ne10        = src1->ne[0];
    const int64_t ne11        = src1->ne[1];
    const int64_t ne12        = src1->ne[2];
    const int64_t ne10_padded = GGML_PAD(ne10, MATRIX_ROW_PADDING);
    const size_t  q8_bytes    = ne12 * ne11 * ne10_padded * sizeof(block_q8_1) / QK8_1;
    const int     layout      = src0->type == GGML_TYPE_IQ4_XS ? MOE_FUSED_LAYOUT_AOS_IQ4 : MOE_FUSED_LAYOUT_AOS;

    ggml_cuda_pool_alloc<char> q8_local(ctx.pool());
    char * q8 = ggml_cuda_moe_fused_act_lookup(ctx, dst, layout, q8_bytes);
    if (q8 == nullptr) {
        q8 = q8_local.alloc(q8_bytes);
        quantize_row_q8_1_cuda((const float *) src1->data, nullptr, q8, src0->type, ne10,
            src1->nb[1] / sizeof(float), src1->nb[2] / sizeof(float), src1->nb[3] / sizeof(float),
            ne10_padded, ne11, ne12, 1, stream);
    }

    moe_coal_args a;
    a.vx                 = (const char *) src0->data;
    a.vy                 = (const block_q8_1 *) q8;
    a.hdr                = hdr;
    a.groups             = groups;
    a.dst                = (float *) dst->data;
    a.expert_bytes       = (int64_t) src0->nb[2];
    a.ncols_x            = (int) src0->ne[0];
    a.nrows_x            = (int) src0->ne[1];
    a.stride_row_x       = (int) (src0->nb[1] / ggml_type_size(src0->type));
    a.stride_channel_y   = (int) (ne10_padded / QK8_1);
    a.stride_col_y       = (int) (ne11 * a.stride_channel_y);
    a.nchannels_y        = (int) ne11;
    a.stride_col_dst     = (int64_t) (dst->nb[2] / sizeof(float));
    a.stride_channel_dst = (int64_t) (dst->nb[1] / sizeof(float));
    coal_launch(src0->type, a, max_groups, stream);
    CUDA_CHECK(cudaGetLastError());
    coal_log_once(ctx.device, src0, n_ids, n_tok);
    return true;
#endif
}

void ggml_cuda_moe_coalesced_prepare(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph) {
    if (!coal_enabled()) {
        return;
    }
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        if (cgraph->nodes[i]->op == GGML_OP_MUL_MAT_ID && ggml_cuda_moe_coalesced_would_claim(ctx, cgraph->nodes[i])) {
            std::lock_guard<std::mutex> lock(g_coal_mutex);
            coal_map_reserve(g_coal_states[&ctx], ctx.device, nullptr);
            return;
        }
    }
}

void ggml_cuda_moe_coalesced_on_ctx_free(ggml_backend_cuda_context * ctx) {
    std::lock_guard<std::mutex> lock(g_coal_mutex);
    auto it = g_coal_states.find(ctx);
    if (it == g_coal_states.end()) {
        return;
    }
    if (it->second.map != nullptr) {
        ggml_cuda_set_device(it->second.device);
        CUDA_CHECK(cudaFree(it->second.map));
    }
    g_coal_states.erase(it);
}
