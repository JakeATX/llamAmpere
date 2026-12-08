#include "pf-wave1-cache.cuh"
#include "mmid.cuh"

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <unordered_map>

namespace {

constexpr size_t PF_IDS_CACHE_MAX_BYTES         = 8ULL   << 20; // 8 MiB safety cap per context
constexpr size_t PF_IDS_VRAM_HEADROOM           = 128ULL << 20; // require >= 128 MiB free VRAM after alloc
constexpr int    PF_ACT_DENSE_SLOTS             = 3;            // 3-slot LRU ring for dense/token-first prefill acts
constexpr size_t PF_ACT_DENSE_MAX_BYTES         = 24ULL  << 20; // 24 MiB cap per dense slot
constexpr size_t PF_ACT_DENSE_VRAM_HEADROOM     = 256ULL << 20; // require >= 256 MiB free VRAM after alloc
constexpr size_t PF_ACT_SCATTER_MAX_BYTES       = 96ULL  << 20; // 96 MiB cap for 1-slot MoE scatter cache
constexpr size_t PF_ACT_SCATTER_VRAM_HEADROOM   = 512ULL << 20; // require >= 512 MiB free VRAM after alloc

struct pf_act_entry {
    char *       ptr         = nullptr;
    size_t       cap         = 0;
    int          dev         = -1;
    bool         valid       = false;
    uint64_t     epoch       = 0;
    uint64_t     last_use    = 0;
    cudaStream_t stream      = nullptr;
    int          kind        = GGML_CUDA_PF_ACT_NONE;
    int          param       = 0;
    const void * src_data    = nullptr;
    size_t       src_nbytes  = 0;
    const void * dep_data    = nullptr;
    size_t       dep_nbytes  = 0;
    const void * dep_ptr2    = nullptr;
    int64_t      n_rows      = 0;
    int          k           = 0;
    int64_t      k_pad       = 0;
    size_t       valid_bytes = 0;
    size_t       aux_off     = 0;
};

struct pf_ai4_ids_entry {
    char *              ptr         = nullptr;
    size_t              cap         = 0;
    int                 dev         = -1;
    bool                valid       = false;
    uint64_t            epoch       = 0;
    cudaStream_t        stream      = nullptr;
    const ggml_tensor * ids         = nullptr;
    const void *        ids_data    = nullptr;
    size_t              ids_nbytes  = 0;
    size_t              nb0         = 0;
    size_t              nb1         = 0;
    int                 n_used      = 0;
    int                 n_tok       = 0;
    int                 cached_ne11 = 0;
    int                 n_expert    = 0;
    int                 bn          = 0;
    int                 max_tiles   = 0;
};

struct pf_mmq_ids_entry {
    char *              ptr           = nullptr;
    size_t              cap           = 0;
    int                 dev           = -1;
    bool                valid         = false;
    uint64_t            epoch         = 0;
    cudaStream_t        stream        = nullptr;
    const ggml_tensor * ids           = nullptr;
    const void *        ids_data      = nullptr;
    size_t              ids_nbytes    = 0;
    int                 n_experts     = 0;
    int                 n_tokens      = 0;
    int                 n_expert_used = 0;
    int                 J_best        = 0;
    int                 si1           = 0;
    bool                has_inverse   = false;
    size_t              off_dst       = 0;
    size_t              off_tile      = 0;
};

struct pf_wave1_ctx_state {
    pf_ai4_ids_entry ai4_ids;
    pf_mmq_ids_entry mmq_ids;
    pf_act_entry     act_dense[PF_ACT_DENSE_SLOTS];
    pf_act_entry     act_scatter;
    uint64_t         act_tick = 0;
};

static std::mutex g_pf_wave1_mu;
static std::unordered_map<const ggml_backend_cuda_context *, pf_wave1_ctx_state> g_pf_wave1_states;
// Lock-free count of currently valid cache entries across all contexts so decode / eager graphs
// with zero active prefill cache entries skip locking g_pf_wave1_mu on every graph node.
static std::atomic<uint32_t> g_pf_wave1_active_entries{0};

static inline void pf_set_valid(bool & field, bool next) {
    if (field == next) {
        return;
    }
    field = next;
    if (next) {
        g_pf_wave1_active_entries.fetch_add(1, std::memory_order_release);
    } else {
        g_pf_wave1_active_entries.fetch_sub(1, std::memory_order_release);
    }
}

static bool pf_stream_is_capturing(cudaStream_t stream) {
    cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
    const cudaError_t err = cudaStreamIsCapturing(stream, &cap_st);
    if (err != cudaSuccess) {
        (void) cudaGetLastError();
        return true;
    }
    return cap_st != cudaStreamCaptureStatusNone;
}

static void pf_free_buf(char * ptr, int dev) {
    if (ptr != nullptr && dev >= 0) {
        ggml_cuda_set_device(dev);
        CUDA_CHECK(cudaFree(ptr));
    }
}

// Allocate or geometrically grow a persistent cache buffer.
// Wave1 caches strictly bypass CUDA graph capture, so on the rare growth/device-switch path
// we sync the active stream and immediately free the replaced buffer instead of leaking VRAM.
static bool pf_ensure_buf(
        char * & ptr, size_t & cap, int & dev,
        int want_dev, size_t need_bytes, size_t max_bytes, cudaStream_t stream,
        size_t min_free_headroom) {
    if (need_bytes == 0 || need_bytes > max_bytes) {
        return false;
    }
    if (ptr != nullptr && dev == want_dev && cap >= need_bytes) {
        return true;
    }
    if (pf_stream_is_capturing(stream)) {
        return false;
    }

    size_t alloc_bytes = GGML_PAD(need_bytes, 4096);
    if (cap > 0 && dev == want_dev) {
        const size_t grown = std::min(max_bytes, cap * 2);
        if (grown > alloc_bytes) {
            alloc_bytes = GGML_PAD(grown, 4096);
        }
    }
    if (alloc_bytes > max_bytes) {
        alloc_bytes = max_bytes;
    }

    // Release any smaller / wrong-device buffer after completing in-flight work on it,
    // avoiding both unbounded retired-buffer leaks and temporary 2x VRAM spikes.
    if (ptr != nullptr) {
        ggml_cuda_set_device(dev);
        if (dev == want_dev) {
            CUDA_CHECK(cudaStreamSynchronize(stream));
        } else {
            CUDA_CHECK(cudaDeviceSynchronize());
        }
        CUDA_CHECK(cudaFree(ptr));
        ptr = nullptr;
        cap = 0;
        dev = -1;
    }

    if (min_free_headroom > 0) {
        size_t free_b = 0, total_b = 0;
        ggml_cuda_set_device(want_dev);
        if (ggml_cuda_mem_get_info_capped(&free_b, &total_b) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        if (free_b <= alloc_bytes || (free_b - alloc_bytes) < min_free_headroom) {
            return false;
        }
    }

    char * nptr = nullptr;
    if (ggml_cuda_device_malloc((void **) &nptr, alloc_bytes, want_dev) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    ptr = nptr;
    cap = alloc_bytes;
    dev = want_dev;
    return true;
}

static bool pf_ranges_overlap(const void * a, size_t na, const void * b, size_t nb) {
    if (!a || !b || na == 0 || nb == 0) {
        return false;
    }
    const uintptr_t a0 = (uintptr_t) a;
    const uintptr_t b0 = (uintptr_t) b;
    const uintptr_t a1 = a0 + na;
    const uintptr_t b1 = b0 + nb;
    return a0 < b1 && b0 < a1;
}

} // namespace

bool ggml_cuda_pf_ids_cache_on() {
    static const bool on = [] {
        const char * e = getenv("GGML_CUDA_PF_IDS_CACHE");
        return e == nullptr || atoi(e) != 0;
    }();
    return on;
}

bool ggml_cuda_pf_act_cache_on() {
    static const bool on = [] {
        const char * e = getenv("GGML_CUDA_PF_ACT_CACHE");
        return e == nullptr || atoi(e) != 0;
    }();
    return on;
}

void ggml_cuda_pf_wave1_reset(ggml_backend_cuda_context * ctx) {
    if (!ctx || g_pf_wave1_active_entries.load(std::memory_order_acquire) == 0) {
        return;
    }
    std::lock_guard<std::mutex> lock(g_pf_wave1_mu);
    auto it = g_pf_wave1_states.find(ctx);
    if (it == g_pf_wave1_states.end()) {
        return;
    }
    pf_set_valid(it->second.ai4_ids.valid, false);
    pf_set_valid(it->second.mmq_ids.valid, false);
    for (auto & e : it->second.act_dense) {
        pf_set_valid(e.valid, false);
    }
    pf_set_valid(it->second.act_scatter.valid, false);
}

void ggml_cuda_pf_wave1_free(ggml_backend_cuda_context * ctx) {
    if (!ctx) {
        return;
    }
    pf_wave1_ctx_state st;
    {
        std::lock_guard<std::mutex> lock(g_pf_wave1_mu);
        auto it = g_pf_wave1_states.find(ctx);
        if (it == g_pf_wave1_states.end()) {
            return;
        }
        pf_set_valid(it->second.ai4_ids.valid, false);
        pf_set_valid(it->second.mmq_ids.valid, false);
        for (auto & e : it->second.act_dense) {
            pf_set_valid(e.valid, false);
        }
        pf_set_valid(it->second.act_scatter.valid, false);
        st = std::move(it->second);
        g_pf_wave1_states.erase(it);
    }
    pf_free_buf(st.ai4_ids.ptr, st.ai4_ids.dev);
    pf_free_buf(st.mmq_ids.ptr, st.mmq_ids.dev);
    for (auto & e : st.act_dense) {
        pf_free_buf(e.ptr, e.dev);
    }
    pf_free_buf(st.act_scatter.ptr, st.act_scatter.dev);
}

void ggml_cuda_pf_wave1_invalidate_ptr(ggml_backend_cuda_context & ctx, const void * ptr, size_t nbytes) {
    if (!ptr || nbytes == 0 || g_pf_wave1_active_entries.load(std::memory_order_acquire) == 0) {
        return;
    }
    std::lock_guard<std::mutex> lock(g_pf_wave1_mu);
    auto it = g_pf_wave1_states.find(&ctx);
    if (it == g_pf_wave1_states.end()) {
        return;
    }
    auto & st = it->second;
    if (st.ai4_ids.valid && pf_ranges_overlap(ptr, nbytes, st.ai4_ids.ids_data, st.ai4_ids.ids_nbytes)) {
        pf_set_valid(st.ai4_ids.valid, false);
    }
    if (st.mmq_ids.valid && pf_ranges_overlap(ptr, nbytes, st.mmq_ids.ids_data, st.mmq_ids.ids_nbytes)) {
        pf_set_valid(st.mmq_ids.valid, false);
    }
    auto inv_act = [&](pf_act_entry & e) {
        if (!e.valid) {
            return;
        }
        if (pf_ranges_overlap(ptr, nbytes, e.src_data, e.src_nbytes) ||
                (e.dep_data != nullptr && pf_ranges_overlap(ptr, nbytes, e.dep_data, e.dep_nbytes))) {
            pf_set_valid(e.valid, false);
        }
    };
    for (auto & e : st.act_dense) {
        inv_act(e);
    }
    inv_act(st.act_scatter);
}

bool ggml_cuda_pf_ai4_ids_cache_get(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * ids,
        int n_used, int n_tok, int ne11, int n_expert, int bn, int max_tiles,
        int64_t nb02, bool aggregate, bool compact,
        ai4k::idmap & idm_out) {
    if (!ggml_cuda_pf_ids_cache_on() || ctx.scratch_borrowed || ctx.curr_stream_no != 0 ||
            ids == nullptr || ids->data == nullptr || n_tok < 32 || n_used <= 0 || n_expert <= 0 ||
            (ne11 != 1 && ne11 != n_used)) {
        return false;
    }
    const int64_t n_pairs = (int64_t) n_used * n_tok;
    const int64_t n_ints  = ai4k::ids_helper_ints(n_expert, n_pairs, max_tiles);
    if (n_ints <= 0) {
        return false;
    }
    const size_t need_bytes = (size_t) n_ints * sizeof(int);
    cudaStream_t stream = ctx.stream();
    if (pf_stream_is_capturing(stream)) {
        return false;
    }

    std::lock_guard<std::mutex> lock(g_pf_wave1_mu);
    auto & st = g_pf_wave1_states[&ctx];
    auto & c  = st.ai4_ids;

    const bool key_match = c.valid && c.ptr != nullptr && c.dev == ctx.device && c.epoch == ctx.graph_epoch &&
            c.stream == stream && c.ids == ids && c.ids_data == ids->data &&
            c.nb0 == ids->nb[0] && c.nb1 == ids->nb[1] &&
            c.n_used == n_used && c.n_tok == n_tok && c.n_expert == n_expert &&
            c.bn == bn && c.max_tiles == max_tiles;

    if (key_match && (ne11 == c.cached_ne11 || ne11 == n_used)) {
        const int * base = (const int *) c.ptr;
        ai4k::idmap m{};
        m.hdr   = base;
        m.exps  = base + 2;
        m.off   = m.exps + n_expert;
        const int * rows = m.off + n_expert + 1;
        const int * cols = rows + n_pairs;
        // When ne11 == n_used (ffn_down), rows[k] = t*n_used + u is bit-identical to cols[k].
        m.rows  = (ne11 == c.cached_ne11) ? rows : cols;
        m.cols  = cols;
        m.tiles = cols + n_pairs;
        m.nb02  = nb02;
        idm_out = m;
        return true;
    }

    pf_set_valid(c.valid, false);
    if (!pf_ensure_buf(c.ptr, c.cap, c.dev, ctx.device, need_bytes, PF_IDS_CACHE_MAX_BYTES, stream, PF_IDS_VRAM_HEADROOM)) {
        return false;
    }

    pf_set_valid(c.valid, true);
    c.epoch       = ctx.graph_epoch;
    c.stream      = stream;
    c.ids         = ids;
    c.ids_data    = ids->data;
    c.ids_nbytes  = ggml_nbytes(ids);
    c.nb0         = ids->nb[0];
    c.nb1         = ids->nb[1];
    c.n_used      = n_used;
    c.n_tok       = n_tok;
    c.cached_ne11 = ne11;
    c.n_expert    = n_expert;
    c.bn          = bn;
    c.max_tiles   = max_tiles;

    idm_out = ai4k::launch_ids_helper(
            ids->data, ids->nb[0], ids->nb[1], n_used, n_tok, ne11, n_expert, bn,
            max_tiles, nb02, (int *) c.ptr, stream, nullptr, 0, aggregate, compact);
    return true;
}

bool ggml_cuda_pf_mmq_ids_cache_get(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * ids,
        int n_experts, int n_tokens, int n_expert_used, int ne11, int J_best,
        int si1, int sis1, bool dedup_bcast,
        const int32_t * & ids_src1_out,
        const int32_t * & ids_dst_out,
        const ggml_cuda_mm_id_tile_spec * & tile_spec_out) {
    const bool down_ident = !dedup_bcast && ne11 == n_expert_used && sis1 == n_expert_used;
    if (!ggml_cuda_pf_ids_cache_on() || ctx.scratch_borrowed || ctx.curr_stream_no != 0 ||
            ids == nullptr || ids->data == nullptr || n_tokens < 32 || n_experts <= 0 ||
            n_expert_used <= 0 || J_best <= 0 || (!dedup_bcast && !down_ident)) {
        return false;
    }

    const int64_t ne_get_rows = (int64_t) n_tokens * n_expert_used;
    const int64_t ids_len     = ne_get_rows + J_best - 1;
    const int64_t ntj         = (ne_get_rows + J_best - 1) / J_best + n_experts;
    const size_t  sz_ids      = GGML_PAD((size_t) ids_len * sizeof(int32_t), 256);
    const size_t  sz_tile     = GGML_PAD((size_t) ntj * sizeof(ggml_cuda_mm_id_tile_spec), 256);
    const size_t  need_bytes  = 2 * sz_ids + sz_tile;
    cudaStream_t  stream      = ctx.stream();
    if (pf_stream_is_capturing(stream)) {
        return false;
    }

    std::lock_guard<std::mutex> lock(g_pf_wave1_mu);
    auto & st = g_pf_wave1_states[&ctx];
    auto & c  = st.mmq_ids;

    const bool key_match = c.valid && c.ptr != nullptr && c.dev == ctx.device && c.epoch == ctx.graph_epoch &&
            c.stream == stream && c.ids == ids && c.ids_data == ids->data &&
            c.n_experts == n_experts && c.n_tokens == n_tokens && c.n_expert_used == n_expert_used &&
            c.J_best == J_best && c.si1 == si1;

    if (key_match && ((dedup_bcast && c.has_inverse) || down_ident)) {
        const int32_t * base_src1 = (const int32_t *) c.ptr;
        const int32_t * base_dst  = (const int32_t *) (c.ptr + c.off_dst);
        const auto    * base_tile = (const ggml_cuda_mm_id_tile_spec *) (c.ptr + c.off_tile);
        // For down_ident (ne11 == n_expert_used && sis1 == n_expert_used), forward ids_src1[k] == it*n_expert_used + iex == ids_dst[k].
        ids_src1_out  = dedup_bcast ? base_src1 : base_dst;
        ids_dst_out   = base_dst;
        tile_spec_out = base_tile;
        return true;
    }

    pf_set_valid(c.valid, false);
    // Overwriting st.mmq_ids.ptr invalidates any scatter activation entry that depended on its contents.
    pf_set_valid(st.act_scatter.valid, false);
    if (!pf_ensure_buf(c.ptr, c.cap, c.dev, ctx.device, need_bytes, PF_IDS_CACHE_MAX_BYTES, stream, PF_IDS_VRAM_HEADROOM)) {
        return false;
    }

    int32_t * d_src1 = (int32_t *) c.ptr;
    int32_t * d_dst  = (int32_t *) (c.ptr + sz_ids);
    auto    * d_tile = (ggml_cuda_mm_id_tile_spec *) (c.ptr + 2 * sz_ids);

    // Zero tail padding for unconditional vector/tile reads under memcheck.
    if (J_best > 1) {
        const size_t tail_bytes = (size_t) (J_best - 1) * sizeof(int32_t);
        CUDA_CHECK(cudaMemsetAsync(d_src1 + ne_get_rows, 0, tail_bytes, stream));
        CUDA_CHECK(cudaMemsetAsync(d_dst  + ne_get_rows, 0, tail_bytes, stream));
    }

    ggml_cuda_launch_mm_ids_helper(
            (const int32_t *) ids->data, d_src1, d_dst, d_tile,
            n_experts, n_tokens, n_expert_used, ne11, J_best, si1, sis1,
            /*write_inverse =*/ dedup_bcast, stream, &ctx.pool());
    CUDA_CHECK(cudaGetLastError());

    pf_set_valid(c.valid, true);
    c.epoch         = ctx.graph_epoch;
    c.stream        = stream;
    c.ids           = ids;
    c.ids_data      = ids->data;
    c.ids_nbytes    = ggml_nbytes(ids);
    c.n_experts     = n_experts;
    c.n_tokens      = n_tokens;
    c.n_expert_used = n_expert_used;
    c.J_best        = J_best;
    c.si1           = si1;
    c.has_inverse   = dedup_bcast;
    c.off_dst       = sz_ids;
    c.off_tile      = 2 * sz_ids;

    ids_src1_out  = d_src1;
    ids_dst_out   = d_dst;
    tile_spec_out = d_tile;
    return true;
}

int ggml_cuda_pf_act_acquire(
        ggml_backend_cuda_context & ctx,
        int kind, int param,
        const void * src_data, size_t src_nbytes,
        int64_t n_rows, int K, int64_t k_pad,
        size_t need_bytes, size_t aux_off,
        char * & out_ptr,
        const void * dep_data, size_t dep_nbytes, const void * dep_ptr2) {
    out_ptr = nullptr;
    if (!ggml_cuda_pf_act_cache_on() || ctx.scratch_borrowed || ctx.curr_stream_no != 0 ||
            src_data == nullptr || src_nbytes == 0 || n_rows < 64 || K <= 0 || need_bytes == 0) {
        return -1;
    }
    const bool is_scatter = (kind == GGML_CUDA_PF_ACT_MMQ_SCATTER);
    const size_t max_bytes = is_scatter ? PF_ACT_SCATTER_MAX_BYTES : PF_ACT_DENSE_MAX_BYTES;
    const size_t headroom  = is_scatter ? PF_ACT_SCATTER_VRAM_HEADROOM : PF_ACT_DENSE_VRAM_HEADROOM;
    if (need_bytes > max_bytes) {
        return -1;
    }

    cudaStream_t stream = ctx.stream();
    if (pf_stream_is_capturing(stream)) {
        return -1;
    }
    std::lock_guard<std::mutex> lock(g_pf_wave1_mu);
    auto & st = g_pf_wave1_states[&ctx];

    auto matches = [&](const pf_act_entry & e) {
        return e.valid && e.ptr != nullptr && e.dev == ctx.device && e.epoch == ctx.graph_epoch &&
               e.stream == stream && e.kind == kind && e.param == param &&
               e.src_data == src_data && e.src_nbytes == src_nbytes &&
               e.dep_data == dep_data && e.dep_nbytes == dep_nbytes && e.dep_ptr2 == dep_ptr2 &&
               e.n_rows == n_rows && e.k == K && e.k_pad == k_pad &&
               e.aux_off == aux_off && e.valid_bytes >= need_bytes && e.cap >= need_bytes;
    };

    if (is_scatter) {
        auto & e = st.act_scatter;
        if (matches(e)) {
            e.last_use = ++st.act_tick;
            out_ptr = e.ptr;
            return 1;
        }
        pf_set_valid(e.valid, false);
        if (!pf_ensure_buf(e.ptr, e.cap, e.dev, ctx.device, need_bytes, max_bytes, stream, headroom)) {
            return -1;
        }
        pf_set_valid(e.valid, true);
        e.epoch       = ctx.graph_epoch;
        e.last_use    = ++st.act_tick;
        e.stream      = stream;
        e.kind        = kind;
        e.param       = param;
        e.src_data    = src_data;
        e.src_nbytes  = src_nbytes;
        e.dep_data    = dep_data;
        e.dep_nbytes  = dep_nbytes;
        e.dep_ptr2    = dep_ptr2;
        e.n_rows      = n_rows;
        e.k           = K;
        e.k_pad       = k_pad;
        e.valid_bytes = need_bytes;
        e.aux_off     = aux_off;
        out_ptr = e.ptr;
        return 0;
    }

    for (auto & e : st.act_dense) {
        if (matches(e)) {
            e.last_use = ++st.act_tick;
            out_ptr = e.ptr;
            return 1;
        }
    }

    // Pick an invalid / stale-epoch entry that already fits, else any invalid/stale entry, else LRU.
    pf_act_entry * victim = nullptr;
    for (auto & e : st.act_dense) {
        if ((!e.valid || e.epoch != ctx.graph_epoch) && e.ptr != nullptr && e.dev == ctx.device && e.cap >= need_bytes) {
            victim = &e;
            break;
        }
    }
    if (victim == nullptr) {
        for (auto & e : st.act_dense) {
            if (!e.valid || e.epoch != ctx.graph_epoch) {
                victim = &e;
                break;
            }
        }
    }
    if (victim == nullptr) {
        victim = &st.act_dense[0];
        for (auto & e : st.act_dense) {
            if (e.last_use < victim->last_use) {
                victim = &e;
            }
        }
    }

    pf_set_valid(victim->valid, false);
    if (!pf_ensure_buf(victim->ptr, victim->cap, victim->dev, ctx.device, need_bytes, max_bytes, stream, headroom)) {
        return -1;
    }

    pf_set_valid(victim->valid, true);
    victim->epoch       = ctx.graph_epoch;
    victim->last_use    = ++st.act_tick;
    victim->stream      = stream;
    victim->kind        = kind;
    victim->param       = param;
    victim->src_data    = src_data;
    victim->src_nbytes  = src_nbytes;
    victim->dep_data    = dep_data;
    victim->dep_nbytes  = dep_nbytes;
    victim->dep_ptr2    = dep_ptr2;
    victim->n_rows      = n_rows;
    victim->k           = K;
    victim->k_pad       = k_pad;
    victim->valid_bytes = need_bytes;
    victim->aux_off     = aux_off;
    out_ptr = victim->ptr;
    return 0;
}
