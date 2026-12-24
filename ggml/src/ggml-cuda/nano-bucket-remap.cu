// [NANO-BUCKET-REMAP] Opt-in single-launch B2 hot/cold MoE bucket ID remap.
// Collapses llama_moe_bucket_remap_ids() (CONT + CAST + SCALE_BIAS + STEP + MUL +
// SCALE_BIAS + SCALE + ADD + CAST + GET_ROWS + CAST) into one bit-exact CUDA kernel.
// Controlled by GGML_CUDA_NANO_BUCKET_REMAP=1 (default OFF).
//
// CUDA-graph safe: zero scratch allocation, zero memset, zero host sync, zero mutable device state.

#include "nano-bucket-remap.cuh"
#include "ggml-backend-impl.h"
#include "ggml-cuda.h"

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace {

static std::atomic<int>      g_nano_bucket_remap_logged[GGML_CUDA_MAX_DEVICES];
static std::atomic<uint64_t> g_nbr_cnt_small64{0};
static std::atomic<uint64_t> g_nbr_cnt_wide256{0};
static std::atomic<uint64_t> g_nbr_cnt_strided{0};
static std::atomic<uint64_t> g_nbr_cnt_contig{0};
static std::atomic<bool>     g_nbr_atexit_reg{false};

static void nbr_log_stats() {
    static std::atomic<bool> logged{false};
    if (logged.exchange(true, std::memory_order_relaxed)) {
        return;
    }
    const uint64_t small64 = g_nbr_cnt_small64.load(std::memory_order_relaxed);
    const uint64_t wide256 = g_nbr_cnt_wide256.load(std::memory_order_relaxed);
    const uint64_t strided = g_nbr_cnt_strided.load(std::memory_order_relaxed);
    const uint64_t contig  = g_nbr_cnt_contig.load(std::memory_order_relaxed);
    std::fprintf(stderr,
        "[NANO-BUCKET-REMAP] STATS total=%llu small64=%llu wide256=%llu strided=%llu contig=%llu\n",
        (unsigned long long) (small64 + wide256),
        (unsigned long long) small64,
        (unsigned long long) wide256,
        (unsigned long long) strided,
        (unsigned long long) contig);
    std::fflush(stderr);
}

static inline void nbr_register_atexit() {
    if (!g_nbr_atexit_reg.exchange(true, std::memory_order_relaxed)) {
        std::atexit(nbr_log_stats);
    }
}

static inline void nbr_init_logged() {
    static std::atomic<bool> init{false};
    if (!init.exchange(true, std::memory_order_relaxed)) {
        for (int d = 0; d < GGML_CUDA_MAX_DEVICES; ++d) {
            g_nano_bucket_remap_logged[d].store(-1, std::memory_order_relaxed);
        }
    }
}

static bool nbr_is_local_cuda(const ggml_backend_cuda_context & ctx, const ggml_tensor * t) {
    if (t == nullptr || t->data == nullptr) {
        return false;
    }
    if (((uintptr_t) t->data % sizeof(int32_t)) != 0) {
        return false;
    }
    const ggml_tensor * root = ggml_cuda_nano_bucket_remap_view_root(t);
    if (root == nullptr || root->buffer == nullptr) {
        return false;
    }
    return ggml_backend_buffer_get_type(root->buffer) == ggml_backend_cuda_buffer_type(ctx.device);
}

static size_t nbr_tensor_span(const ggml_tensor * t) {
    const size_t nb = ggml_nbytes(t);
    if (t->buffer != nullptr && t->buffer->buft != nullptr) {
        const size_t alloc_sz = ggml_backend_buft_get_alloc_size(t->buffer->buft, const_cast<ggml_tensor *>(t));
        return alloc_sz > nb ? alloc_sz : nb;
    }
    return nb;
}

static bool nbr_ranges_overlap(const ggml_tensor * a, const ggml_tensor * b) {
    if (a == nullptr || b == nullptr || a->data == nullptr || b->data == nullptr) {
        return true;
    }
    const uintptr_t a0 = (uintptr_t) a->data;
    const uintptr_t b0 = (uintptr_t) b->data;
    const size_t    al = nbr_tensor_span(a);
    const size_t    bl = nbr_tensor_span(b);
    if (al == 0 || bl == 0 || a0 > UINTPTR_MAX - al || b0 > UINTPTR_MAX - bl) {
        return true;
    }
    return a0 < b0 + bl && b0 < a0 + al;
}

// Note: id < 0 and id == n_expert map to sentinel index n_expert (-> -1) in both paths.
// Corrupt id > n_expert also clamps to sentinel n_expert (-> -1) here rather than performing
// an out-of-bounds GET_ROWS read as the unfused chain would.
static __global__ void __launch_bounds__(256, 4)
k_nano_bucket_remap(const int32_t * __restrict__ src_ids,
                    const float   * __restrict__ map_f32,
                    int32_t       * __restrict__ dst,
                    const int                    n_used,
                    const int                    n_elems,
                    const int                    src_s1,
                    const int                    n_expert) {
    const int idx = (int) blockIdx.x * (int) blockDim.x + (int) threadIdx.x;
    if (idx >= n_elems) {
        return;
    }
    const int row     = idx / n_used;
    const int col     = idx - row * n_used;
    const int32_t id  = src_ids[(int64_t) row * src_s1 + col];
    const int32_t sid = (id >= 0 && id < n_expert) ? id : n_expert;
    dst[idx]          = (int32_t) map_f32[sid];
}

} // namespace

bool ggml_cuda_nano_bucket_remap_enabled() {
    static const bool on = ggml_cuda_nano_bucket_remap_parse_env(getenv("GGML_CUDA_NANO_BUCKET_REMAP"));
    return on;
}

int ggml_cuda_try_fuse_nano_bucket_remap(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i) {
    if (!ggml_cuda_nano_bucket_remap_enabled()) {
        return 0;
    }
    if (ctx.curr_stream_no != 0 || !ctx.stream_context().concurrent_events.empty()) {
        return 0;
    }
    ggml_cuda_nano_bucket_remap_match m;
    const int n_nodes = ggml_cuda_match_nano_bucket_remap(cgraph, i, m);
    if (n_nodes < 11) {
        return 0;
    }
    if (!nbr_is_local_cuda(ctx, m.src_ids) || !nbr_is_local_cuda(ctx, m.map_f32) || !nbr_is_local_cuda(ctx, m.dst)) {
        return 0;
    }
    if (nbr_ranges_overlap(m.dst, m.src_ids) || nbr_ranges_overlap(m.dst, m.map_f32)) {
        return 0;
    }

    nbr_register_atexit();
    nbr_init_logged();
    if (ctx.device >= 0 && ctx.device < GGML_CUDA_MAX_DEVICES &&
            ggml_log_once(g_nano_bucket_remap_logged[ctx.device])) {
        GGML_LOG_INFO("%s: [NANO-BUCKET-REMAP] GGML_CUDA_NANO_BUCKET_REMAP=1 ENGAGED on CUDA%d (n_used=%lld, T=%lld, E=%lld, s1=%lld, nodes=%d)\n",
                __func__, ctx.device, (long long) m.n_used, (long long) m.n_tokens,
                (long long) m.n_expert, (long long) m.src_s1, m.n_nodes);
    }

    const int n_elems = (int) m.n_elems;
    const int bdim    = (n_elems <= 64) ? 64 : 256;
    const int gdim    = (n_elems + bdim - 1) / bdim;
    k_nano_bucket_remap<<<(unsigned int) gdim, (unsigned int) bdim, 0, ctx.stream()>>>(
            (const int32_t *) m.src_ids->data,
            (const float   *) m.map_f32->data,
            (int32_t       *) m.dst->data,
            (int) m.n_used,
            n_elems,
            (int) m.src_s1,
            (int) m.n_expert);
    CUDA_CHECK(cudaGetLastError());
    if (bdim == 64) {
        g_nbr_cnt_small64.fetch_add(1, std::memory_order_relaxed);
    } else {
        g_nbr_cnt_wide256.fetch_add(1, std::memory_order_relaxed);
    }
    if (m.src_s1 != m.n_used) {
        g_nbr_cnt_strided.fetch_add(1, std::memory_order_relaxed);
    } else {
        g_nbr_cnt_contig.fetch_add(1, std::memory_order_relaxed);
    }
    return n_nodes - 1;
}

void ggml_cuda_nano_bucket_remap_add_alloc_deps(
        const ggml_cgraph * cgraph,
        ggml_backend_graph_optimize_params * params) {
    if (!ggml_cuda_nano_bucket_remap_enabled() || cgraph == nullptr || params == nullptr || params->add_alloc_dep == nullptr) {
        return;
    }
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        ggml_cuda_nano_bucket_remap_match m;
        const int n_nodes = ggml_cuda_match_nano_bucket_remap(cgraph, i, m);
        if (n_nodes < 11) {
            continue;
        }
        if (m.src_ids != nullptr && m.dst != nullptr) {
            params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(m.src_ids), m.dst);
        }
        if (m.map_f32 != nullptr && m.dst != nullptr) {
            params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(m.map_f32), m.dst);
        }
        i += n_nodes - 1;
    }
}
