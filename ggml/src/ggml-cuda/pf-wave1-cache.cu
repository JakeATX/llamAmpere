#include "pf-wave1-cache.cuh"
#include "mmid.cuh"

#include <cstdlib>
#include <cstring>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace {

constexpr size_t PF_IDS_CACHE_MAX_BYTES = 8ULL << 20; // 8 MiB safety cap per context

struct pf_retired_buf {
    char * ptr = nullptr;
    int    dev = -1;
};

struct pf_ai4_ids_entry {
    char *              ptr        = nullptr;
    size_t              cap        = 0;
    int                 dev        = -1;
    bool                valid      = false;
    uint64_t            epoch      = 0;
    cudaStream_t        stream     = nullptr;
    const ggml_tensor * ids        = nullptr;
    const void *        ids_data   = nullptr;
    size_t              ids_nbytes = 0;
    size_t              nb0        = 0;
    size_t              nb1        = 0;
    int                 n_used     = 0;
    int                 n_tok      = 0;
    int                 cached_ne11 = 0;
    int                 n_expert   = 0;
    int                 bn         = 0;
    int                 max_tiles  = 0;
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
    std::vector<pf_retired_buf> retired;
};

static std::mutex g_pf_wave1_mu;
static std::unordered_map<const ggml_backend_cuda_context *, pf_wave1_ctx_state> g_pf_wave1_states;

static bool pf_stream_is_capturing(cudaStream_t stream) {
    cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
    const cudaError_t err = cudaStreamIsCapturing(stream, &cap_st);
    if (err != cudaSuccess) {
        (void) cudaGetLastError();
        return true;
    }
    return cap_st != cudaStreamCaptureStatusNone;
}

static bool pf_ensure_buf(
        char * & ptr, size_t & cap, int & dev,
        std::vector<pf_retired_buf> & retired,
        int want_dev, size_t need_bytes, size_t max_bytes, cudaStream_t stream) {
    if (need_bytes == 0 || need_bytes > max_bytes) {
        return false;
    }
    if (ptr != nullptr && dev == want_dev && cap >= need_bytes) {
        return true;
    }
    if (pf_stream_is_capturing(stream)) {
        return false;
    }
    const size_t alloc_bytes = GGML_PAD(need_bytes, 4096);
    char * nptr = nullptr;
    if (ggml_cuda_device_malloc((void **) &nptr, alloc_bytes, want_dev) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    if (ptr != nullptr) {
        retired.push_back({ ptr, dev });
    }
    ptr = nptr;
    cap = alloc_bytes;
    dev = want_dev;
    return true;
}

static void pf_free_buf(char * ptr, int dev) {
    if (ptr != nullptr && dev >= 0) {
        ggml_cuda_set_device(dev);
        CUDA_CHECK(cudaFree(ptr));
    }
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
    // Wired in Commit 3; keep false here so Commit 1 stays strictly scoped.
    return false;
}

void ggml_cuda_pf_wave1_reset(ggml_backend_cuda_context * ctx) {
    if (!ctx) {
        return;
    }
    std::lock_guard<std::mutex> lock(g_pf_wave1_mu);
    auto it = g_pf_wave1_states.find(ctx);
    if (it == g_pf_wave1_states.end()) {
        return;
    }
    it->second.ai4_ids.valid = false;
    it->second.mmq_ids.valid = false;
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
        st = std::move(it->second);
        g_pf_wave1_states.erase(it);
    }
    pf_free_buf(st.ai4_ids.ptr, st.ai4_ids.dev);
    pf_free_buf(st.mmq_ids.ptr, st.mmq_ids.dev);
    for (const auto & r : st.retired) {
        pf_free_buf(r.ptr, r.dev);
    }
}

void ggml_cuda_pf_wave1_invalidate_ptr(ggml_backend_cuda_context & ctx, const void * ptr, size_t nbytes) {
    if (!ptr || nbytes == 0) {
        return;
    }
    std::lock_guard<std::mutex> lock(g_pf_wave1_mu);
    auto it = g_pf_wave1_states.find(&ctx);
    if (it == g_pf_wave1_states.end()) {
        return;
    }
    auto & st = it->second;
    if (st.ai4_ids.valid && pf_ranges_overlap(ptr, nbytes, st.ai4_ids.ids_data, st.ai4_ids.ids_nbytes)) {
        st.ai4_ids.valid = false;
    }
    if (st.mmq_ids.valid && pf_ranges_overlap(ptr, nbytes, st.mmq_ids.ids_data, st.mmq_ids.ids_nbytes)) {
        st.mmq_ids.valid = false;
    }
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

    if (!pf_ensure_buf(c.ptr, c.cap, c.dev, st.retired, ctx.device, need_bytes, PF_IDS_CACHE_MAX_BYTES, stream)) {
        return false;
    }

    c.valid       = true;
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

    if (!pf_ensure_buf(c.ptr, c.cap, c.dev, st.retired, ctx.device, need_bytes, PF_IDS_CACHE_MAX_BYTES, stream)) {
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

    c.valid         = true;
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
