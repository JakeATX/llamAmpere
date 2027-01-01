#include "llama-kv-cache.h"
#include "llama-slot-gap.h"
#include "llama-ext.h"
#include "llama-hydra.h"
#include "../ggml/src/ggml-backend-impl.h" // ggml_backend_buft_is_meta (as llama-context.cpp)
#include "../ggml/src/ggml-sjkvarn-seal-keep.h"
#include "llama-memory-hybrid.h"
#include "llama-kv-cache-iswa.h"
#include "llama-split-buft.h"
#include "llama-inklsa.h"
#include "llama-kq-mask-bits.h"
#include "llama-kq-mask-pack.h"
#include "llama-pos-mask.h"
#include "ggml-inksj.h"
#include "ggml-fa-kqpos.h"
#include "ggml-fa-mask.h"
#include "llama-kv-stream-plan.h"
#include "llama-vmm-pool.h"
#include "llama-kv-moe-lend.h"
#include "llama-moe-cache.h"
#include "ggml-tree1seq.h"
#include "ggml-defaults.h"
#include "llama-kv-dryrun.h"

#include "llama-impl.h"
#include "llama-io.h"
#include "llama-model.h"
#include "llama-context.h"
#include "llama-lsa.h"
#include "llama-lsa-fit.h"

#include <algorithm>
#include <cassert>
#include <cinttypes>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <map>
#include <numeric>
#include <random>
#include <string>
#include <stdexcept>
#include <tuple>
#include <unordered_map>
#include <memory>
#include <chrono>
#include <thread>
#include <atomic>
#include <mutex>

// [PFDIAG] host timing of init_batch pieces (LLAMA_DECODE_HOST_US=1, batches >= 256 tokens)
namespace {
struct kv_host_us {
    bool on = false; std::chrono::steady_clock::time_point t;
    double split = 0, find = 0, cp = 0, apply = 0, restore = 0, ctor = 0;
    void begin(uint32_t n) {
        static const bool en = [](){ const char * e = std::getenv("LLAMA_DECODE_HOST_US"); return e && e[0] == '1'; }();
        on = en && n >= 256; split = find = cp = apply = restore = ctor = 0; t = std::chrono::steady_clock::now();
    }
    void add(double & acc) {
        if (!on) {
            return;
        }
        auto n = std::chrono::steady_clock::now();
        acc += std::chrono::duration<double, std::milli>(n - t).count(); t = n;
    }
};
thread_local kv_host_us g_kv_host_us;
}
// [PFDIAG] hooks for the hybrid_idx wrapper (the MTP draft context's memory)
void llama_pfdiag_kv_begin(uint32_t n) { g_kv_host_us.begin(n); }
void llama_pfdiag_kv_mark(int which) {
    double * f[] = { &g_kv_host_us.split, &g_kv_host_us.find, &g_kv_host_us.cp, &g_kv_host_us.apply, &g_kv_host_us.restore, &g_kv_host_us.ctor };
    if (which >= 0 && which < 6) g_kv_host_us.add(*f[which]);
}
void llama_pfdiag_kv_report(const char * tag, size_t n_ub) {
    if (!g_kv_host_us.on) return;
    LLAMA_LOG_WARN("kv init_batch host ms [%s] (%zu ubatches): split %.2f recr+find %.2f cp %.2f apply %.2f restore %.2f ctor %.2f\n", tag, n_ub,
        g_kv_host_us.split, g_kv_host_us.find, g_kv_host_us.cp, g_kv_host_us.apply, g_kv_host_us.restore, g_kv_host_us.ctor);
}

static bool ggml_is_power_of_2(int n) {
    return (n & (n - 1)) == 0;
}

// orthonormal Walsh-Hadamard rotation matrix
// note: res^2 == I
static void ggml_gen_hadamard(ggml_tensor * tensor) {
    assert(tensor->type == GGML_TYPE_F32);

    const int n = tensor->ne[0];

    assert(ggml_is_power_of_2(n));
    assert(tensor->ne[1] == n);
    assert(tensor->ne[2] == 1);
    assert(tensor->ne[3] == 1);

    std::vector<float> data_f32;

    float * data = (float *) tensor->data;

    if (tensor->type != GGML_TYPE_F32) {
        data_f32.resize(n*n);
        data = data_f32.data();
    }

    data[0*n + 0] = 1.0 / sqrtf(n);

    for (int s = 1; s < n; s *= 2) {
        for (int i = 0; i < s; i++) {
            for (int j = 0; j < s; j++) {
                const float val = data[i*n + j];

                data[(i + s)*n + (j    )] =  val;
                data[(i    )*n + (j + s)] =  val;
                data[(i + s)*n + (j + s)] = -val;
            }
        }
    }

    if (tensor->type != GGML_TYPE_F32) {
        ggml_quantize_chunk(tensor->type, data, tensor->data, 0, 1, n*n, nullptr);
    }
}

static ggml_tensor * ggml_mul_mat_aux(
        ggml_context * ctx,
        ggml_tensor * cur,
        ggml_tensor * rot) {
    const auto n = rot->ne[0];

    ggml_tensor * res;

    res = ggml_reshape_2d(ctx, cur, n, ggml_nelements(cur)/n);
    res = ggml_mul_mat   (ctx, rot, res);
    ggml_mul_mat_set_hint(res, GGML_HINT_SRC0_IS_HADAMARD);
    res = ggml_reshape_4d(ctx, res, cur->ne[0], cur->ne[1], cur->ne[2], cur->ne[3]);

    return res;
}

// InnerQ: cross-TU shared state for CUDA per-channel equalization.
// These are defined in ggml-cuda/turbo-innerq.cu (when CUDA is enabled).
// When CUDA is not available, we provide stub implementations.
#ifndef INNERQ_MAX_CHANNELS
#define INNERQ_MAX_CHANNELS 128
#endif

#ifdef GGML_USE_CUDA
#if defined(_WIN32) && !defined(__MINGW32__)
#  define TURBO_IQ_IMPORT __declspec(dllimport)
#else
#  define TURBO_IQ_IMPORT
#endif
extern TURBO_IQ_IMPORT bool  g_innerq_finalized;
extern TURBO_IQ_IMPORT float g_innerq_scale_inv_host[INNERQ_MAX_CHANNELS];
TURBO_IQ_IMPORT bool turbo_innerq_needs_tensor_update(void);
TURBO_IQ_IMPORT void turbo_innerq_mark_tensor_updated(void);
#else
[[maybe_unused]] static bool  g_innerq_finalized = false;
[[maybe_unused]] static float g_innerq_scale_inv_host[INNERQ_MAX_CHANNELS] = {};
[[maybe_unused]] static bool turbo_innerq_needs_tensor_update(void) { return false; }
[[maybe_unused]] static void turbo_innerq_mark_tensor_updated(void) {}
#endif

// SJ-KVaRN fused write rotation (#139): compile-time default GGML_SJKVARN_FUSED_ROT (1 in llamAmpere), runtime
// override with the GGML_SJKVARN_FUSED_ROT environment variable (0 = unfused graph rotation, 1 = fused)
#ifndef GGML_SJKVARN_FUSED_ROT
#define GGML_SJKVARN_FUSED_ROT 1
#endif
static bool llama_sj_kvarn_fused_rot_switch() {
    const char * e = getenv("GGML_SJKVARN_FUSED_ROT");
    return e != nullptr ? atoi(e) != 0 : GGML_SJKVARN_FUSED_ROT != 0;
}

static int32_t llama_sj_kvarn_seal_iters() {
    // 4 balancing iterations (LLAMA_SJ_KVARN_SEAL_ITERS=16 restores legacy 16-pass sealer)
    const char * e = getenv("LLAMA_SJ_KVARN_SEAL_ITERS");
    if (e && e[0] != '\0') {
        char * end = nullptr;
        const long v = strtol(e, &end, 10);
        if (end != e && *end == '\0' && v >= 1 && v <= 64) {
            return (int32_t) v;
        }
    }
    return 4;
}

// INKKV candidate A (opt-in, LLAMA_INKKV_KUNROT=1): K is stored un-rotated (V stays rotated) on a q8_0/f16 staging ring.
// The 4-bit body then quantizes K in its native per-channel basis (CPU attribution: body attention MSE -29%).
bool llama_inkkv_kunrot_switch() {
    static const bool on = [] {
        const char * e = getenv("LLAMA_INKKV_KUNROT");
        return e != nullptr && *e != '\0' && atoi(e) != 0;
    }();
    return on;
}

// LLAMA_INKKV_KUNROT=2: candidate A on the production TQ6 ring. K goes through ggml_set_rows_tq6_rotated with no
// WHT, so the TQ6 codebook codes raw K (the ring and seal decode it back un-rotated, no kernel change). Fused or unfused.
bool llama_inkkv_kunrot_tq6_ring() {
    static const bool on = [] {
        const char * e = getenv("LLAMA_INKKV_KUNROT");
        return e != nullptr && atoi(e) == 2;
    }();
    return on;
}

//
// llama_kv_cache
//

ggml_type llama_kv_cache_resolve_stream_type_k(
        const llama_model & model, const llama_hparams & hparams,
        ggml_type type_k, ggml_type type_v) {
    // turbo4, tq5_0 and tq6_0 K are deliberately left out: the evidence behind the rewrite is a
    // 3-bit K, and a 4-bit turbo4 K measured 0.0027 nats mean KLD (vs 0.0014 for q8_0 K over the
    // same turbo4 V) on a GQA-6 model at 77K tokens, i.e. a quality step, not a collapse. A requested
    // turbo4/turbo4, tq5_0/tq5_0 or tq6_0/tq6_0 cache is the cache that runs. turbo2 is a V-only type
    // (rejected as K in llama-context.cpp). The llama_kv_cache constructor and the block KV streaming
    // pre-scan in llama-context.cpp both go through this helper, so the two cannot diverge.
    const bool k_is_turbo = (type_k == GGML_TYPE_TURBO3_0);
    if (!k_is_turbo || hparams.is_mla()) {
        return type_k;
    }
    const uint32_t n_head    = hparams.n_head(0);
    const uint32_t n_head_kv = hparams.n_head_kv(0);
    const uint32_t gqa_ratio = (n_head_kv > 0) ? n_head / n_head_kv : 1;

    const char * env = getenv("TURBO_AUTO_ASYMMETRIC");
    const bool disabled = (env && env[0] == '0');

    const bool is_mla = hparams.is_mla() || model.arch == LLM_ARCH_DEEPSEEK4;

    if (!disabled && !is_mla && gqa_ratio >= 6 && type_k == type_v) {
        return GGML_TYPE_Q8_0;
    }
    return type_k;
}

int llama_kv_cache_turbo_layer_adaptive_mode(ggml_type type_v, uint32_t n_layer) {
    const char * env = getenv("TURBO_LAYER_ADAPTIVE");
    if (env) {
        return atoi(env);
    }
    if (type_v == GGML_TYPE_TURBO2_0 && n_layer >= 8) {
        return 7;
    }
    return 0;
}

ggml_type llama_kv_cache_turbo_layer_adaptive_type_k(
        int mode, ggml_type type_k, ggml_type /* type_v */, uint32_t il, uint32_t n_layer) {
    const bool is_turbo = (type_k == GGML_TYPE_TURBO3_0 || type_k == GGML_TYPE_TURBO4_0 || type_k == GGML_TYPE_TURBO2_0 || type_k == GGML_TYPE_TQ6_0 || type_k == GGML_TYPE_TQ5_0);
    if (is_turbo && n_layer >= 8) {
        if (mode == 1 && (il < 4 || il >= n_layer - 4)) {
            return GGML_TYPE_Q8_0;
        }
        if (mode == 2 && il >= n_layer - 8) {
            return GGML_TYPE_Q8_0;
        }
    }
    return type_k;
}

ggml_type llama_kv_cache_turbo_layer_adaptive_type_v(
        int mode, ggml_type type_k, ggml_type type_v, uint32_t il, uint32_t n_layer) {
    if (n_layer < 8) {
        return type_v;
    }
    const bool is_turbo   = (type_k == GGML_TYPE_TURBO3_0 || type_k == GGML_TYPE_TURBO4_0 || type_k == GGML_TYPE_TURBO2_0 || type_k == GGML_TYPE_TQ6_0 || type_k == GGML_TYPE_TQ5_0);
    const bool v_is_turbo = (type_v == GGML_TYPE_TURBO3_0 || type_v == GGML_TYPE_TURBO4_0 || type_v == GGML_TYPE_TURBO2_0 || type_v == GGML_TYPE_TQ6_0 || type_v == GGML_TYPE_TQ5_0);
    if (mode == 1 && is_turbo && (il < 4 || il >= n_layer - 4)) {
        return GGML_TYPE_Q8_0;
    }
    if (mode == 2 && is_turbo && il >= n_layer - 8) {
        return GGML_TYPE_Q8_0;
    }
    if (mode == 5 && v_is_turbo) {
        return (il < 2 || il >= n_layer - 2) ? GGML_TYPE_TURBO4_0 : GGML_TYPE_TURBO2_0;
    }
    if (mode == 6 && v_is_turbo) {
        return (il >= n_layer - 8) ? GGML_TYPE_TURBO4_0 : GGML_TYPE_TURBO2_0;
    }
    if (mode == 7 && v_is_turbo) {
        return (il < 2 || il >= n_layer - 2) ? GGML_TYPE_Q8_0 : GGML_TYPE_TURBO2_0;
    }
    return type_v;
}

static bool llama_buft_is_meta_host(ggml_backend_buffer_type_t buft) {
    const size_t n_sub = ggml_backend_meta_buft_n_bufts(buft);
    if (n_sub == 0) {
        return false;
    }
    for (size_t i = 0; i < n_sub; ++i) {
        ggml_backend_buffer_type_t sbuft = ggml_backend_meta_buft_simple_buft(buft, i);
        if (sbuft == nullptr || !ggml_backend_buft_is_host(sbuft)) {
            return false;
        }
    }
    return true;
}

static thread_local bool g_kv_rot_drafter = false;
llama_kv_rot_drafter_scope::llama_kv_rot_drafter_scope(bool on) : prev(g_kv_rot_drafter) { g_kv_rot_drafter = on; }
llama_kv_rot_drafter_scope::~llama_kv_rot_drafter_scope() { g_kv_rot_drafter = prev; }

static thread_local bool g_kv_lsa_off = false;
llama_kv_lsa_off_scope::llama_kv_lsa_off_scope(bool on) : prev(g_kv_lsa_off) { g_kv_lsa_off = on; }
llama_kv_lsa_off_scope::~llama_kv_lsa_off_scope() { g_kv_lsa_off = prev; }

// LLAMA_LSA_CKPT_KEEP (default on, 0 or LLAMA_DEFAULTS=legacy = off): the LSA index survives a chat that goes back to an
// exact checkpoint. Without it every such chat stays dense until it starts at position 0 again. Read each time: a restore is
// rare, and the tests switch it
static bool lsa_ckpt_keep_on() {
    const char * e = getenv("LLAMA_LSA_CKPT_KEEP");
    return (e != nullptr && *e != 0 ? atoi(e) != 0 : !ggml_defaults_legacy()) && llama_lsa_cfg().mode != llama_lsa_config::OFF && llama_lsa_cfg().idx_cache;
}

// a layer of the cache being built that LSA serves (none of a drafter's)
static bool llama_kv_lsa_map_layer(int32_t il) {
    return !g_kv_lsa_off && llama_lsa_map_has_layer(il);
}

// SJKV128: LLAMA_SJKV_PAIR128=0 turns the head-pair storage of 128-wide K/V heads off (the context then refuses them)
bool llama_sj_kvarn_pair128_enabled() {
    static const bool on = [] {
        const char * e = getenv("LLAMA_SJKV_PAIR128");
        return !(e && *e && atoi(e) == 0);
    }();
    return on;
}

// SJKV128: the SJ-KVaRN kernels, seal and rotation take 256- or 512-wide heads. A cache whose attention layers all have
// 128-wide K and V heads and an even KV head count stores each pair of neighbouring KV heads as one 256-wide head
// (2i in lanes [0, 128), 2i+1 in [128, 256)): the same bytes per token, one sealed record per pair, and the D 256 paths
// serve it unchanged; the graph pads each q head to its half (llm_graph_context::build_attn). Returns this cache's own
// hparams in that layout, or null when the cache keeps the given layout (no SJ-KVaRN, other or mixed head widths, an odd
// KV head count: the context refuses those first; or hparams already packed by the caller, as Inkling's iSWA cache does).
static std::unique_ptr<llama_hparams> llama_kv_cache_sj_pair128_hparams(
        const llama_hparams & hp, const llama_sj_kvarn_config & sj, const llama_kv_cache::layer_filter_cb & filter) {
    if (!sj.enabled() || !llama_sj_kvarn_pair128_enabled() || hp.mix_enabled) {
        return nullptr;
    }
    bool any = false, any_swa = false, any_full = false;
    for (uint32_t il = 0; il < hp.n_layer_all; ++il) {
        if ((filter && !filter(il)) || !hp.has_kv(il) || hp.is_recr(il)) {
            continue;
        }
        if (hp.n_embd_head_k(il) != 128 || hp.n_embd_head_v(il) != 128 || hp.n_head_kv(il) == 0 || hp.n_head_kv(il) % 2 != 0) {
            return nullptr;
        }
        any = true;
        (hp.is_swa(il) ? any_swa : any_full) = true;
    }
    if (!any) {
        return nullptr;
    }
    auto res = std::make_unique<llama_hparams>(hp);
    if (any_full) {
        res->n_embd_head_k_full = 256;
        res->n_embd_head_v_full = 256;
    }
    if (any_swa) {
        res->n_embd_head_k_swa = 256;
        res->n_embd_head_v_swa = 256;
    }
    for (uint32_t il = 0; il < hp.n_layer_all; ++il) {
        if ((filter && !filter(il)) || !hp.has_kv(il) || hp.is_recr(il)) {
            continue;
        }
        res->n_head_kv_arr[il] = hp.n_head_kv(il)/2;
    }
    return res;
}

llama_kv_cache::llama_kv_cache(
        const llama_model & model,
                     bool   no_alloc,
      const llama_hparams & hparams_in,
                ggml_type   type_k,
                ggml_type   type_v,
                     bool   v_trans,
                     bool   offload,
                     bool   unified,
                 uint32_t   kv_size,
                 uint32_t   n_seq_max,
                 uint32_t   n_swa,
           llama_swa_type   swa_type,
           llama_memory_t   mem_other,
    const layer_filter_cb & filter,
    const  layer_reuse_cb & reuse,
    const  layer_share_cb & share,
             const char *   name_tag,
                     size_t kv_stream_stage_bytes,
                     void * kv_stream_phase_arena,
                     size_t kv_stream_maximum_pool_bytes,
       llama_sj_kvarn_config   sj_kvarn,
                     bool   k_host_mapped,
                     bool   is_indexer,
       ggml_backend_dev_t   dev_override,
                 uint32_t   idx_ring_rows_in) :
    hparams_pair128(llama_kv_cache_sj_pair128_hparams(hparams_in, sj_kvarn, filter)),
    model(model), hparams(hparams_pair128 ? *hparams_pair128 : hparams_in), v_trans(v_trans),
    sj_kvarn(sj_kvarn), n_seq_max(n_seq_max), n_stream((unified && !sj_kvarn.enabled()) ? 1 : n_seq_max), n_swa(n_swa), is_indexer(is_indexer),
    idx_ring_rows(idx_ring_rows_in),
    attn_rot_bufs(no_alloc), swa_type(swa_type), ctxs_bufs(no_alloc),
    other(static_cast<llama_kv_cache *>(mem_other)),
    v_cells_impl(other ? other->v_cells_impl : std::make_shared<llama_kv_cells_vec>()),
    v_cells(*v_cells_impl) {

    // shared cells view the source cache's K/V tensors, so the cell count
    // follows the source allocation: a fitted target can be smaller than the
    // draft default and oversized views would overflow the source tensors
    if (other) {
        const uint32_t size_other = other->get_size();
        if (kv_size != size_other) {
            LLAMA_LOG_WARN("%s: kv_size = %u overridden to %u to match the shared source cache\n", __func__, kv_size, size_other);
            kv_size = size_other;
        }
    }

    if (other && other->sj_kvarn_pair128()) {
        // SJKV128: a shared-cell drafter would read the pair rows as 128-wide heads
        throw std::runtime_error("SJ-KVaRN 128-channel head pairs: a shared-cell draft cache over this cache is not supported "
                "(use a drafter with its own KV cache, or LLAMA_SJKV_PAIR128=0)");
    }
    if (hparams_pair128) {
        uint32_t il0 = 0;
        while (il0 + 1 < hparams_in.n_layer_all && ((filter && !filter(il0)) || !hparams_in.has_kv(il0) || hparams_in.is_recr(il0))) {
            ++il0;
        }
        LLAMA_LOG_INFO("%s: SJ-KVaRN: 128-channel K/V heads stored as head pairs (%u KV heads -> %u 256-channel heads per layer; "
                "LLAMA_SJKV_PAIR128=0 = off)\n", __func__, hparams_in.n_head_kv(il0), hparams.n_head_kv(il0));
    }

    if (this->sj_kvarn.enabled()) {
        GGML_ASSERT(!other && "SJ-KVaRN cache: shared-cell (draft) caches are not supported");
        GGML_ASSERT(type_k == type_v && (type_k == GGML_TYPE_F16 || type_k == GGML_TYPE_Q8_0 || type_k == GGML_TYPE_TQ6_0));
        GGML_ASSERT(!v_trans && "SJ-KVaRN cache requires flash attention");
        // one stream per sequence: --kv-unified keeps per-sequence sink/ring streams and shares the record pool
        sj_kvarn_swa = n_swa > 0 && swa_type == LLAMA_SWA_TYPE_STANDARD;
        GGML_ASSERT(sj_kvarn_swa || (n_swa == 0 && swa_type == LLAMA_SWA_TYPE_NONE));
        if (sj_kvarn_swa && (sj_kvarn.sink_type == GGML_TYPE_F16 || !sj_kvarn.transform.empty())) {
            throw std::runtime_error("SJ-KVaRN SWA requires staging-format slots and the standard rotation");
        }
        GGML_ASSERT(sj_kvarn.group == 128 && sj_kvarn.sink % 64 == 0 && sj_kvarn.tail % sj_kvarn.group == 0);
        GGML_ASSERT(kv_size % 256 == 0 && "SJ-KVaRN cache: the attention kernel needs n_kv padded to 256");
        // [#197/PCR1] restore grid (n_ubatch positions). The server puts SJ-KVaRN prompt checkpoints on it, so a cold
        // prefill and a prefill resumed from a checkpoint both start every ubatch on a grid line, and
        // llama_sj_kvarn_prefill_cut() reopens a restored cache to the sealed end a cold prefill has at the cut
        // (replay of the seal schedule over the grid). The live seal schedule (decode included) is unchanged.
        // LLAMA_SJKVARN_SEAL_GRID: unset/2 = this restore grid (default); 1 = also run the seal schedule on the grid
        // cells and cut ubatches at grid lines (#197 full mode: split-independent for any prefill split, changes the
        // decode seal timing); 0 = off (v0.5.2: group-floor checkpoints, no replay).
        {
            const char * e = getenv("LLAMA_SJKVARN_SEAL_GRID");
            const int mode = e ? atoi(e) : 2;
            // fork (UBLOAN): a cache created at ring_ubatch rows (the decode size) keeps the restore grid there too: a
            // cut on that grid stays within the reach of the decode-size ring and window (as with -ub ring_ubatch)
            if (llama_ubloan_kv_ok(sj_kvarn, n_stream)) {
                ubloan_dec = ubloan_cur = sj_kvarn.ring_ubatch;
                ubloan_top = sj_kvarn.n_ubatch;
            }
            const uint32_t grid_rows = ubloan_dec ? ubloan_dec : sj_kvarn.n_ubatch;
            sj_kvarn_grid       = mode == 0 ? 0 : grid_rows;
            sj_kvarn_split_grid = mode == 1 ? sj_kvarn.n_ubatch : 0;
        }
        // ring: tail + group + 2*n_ubatch rows (see apply_ubatch); the full grid schedule keeps the sealed end up to one
        // cell behind and a decode/verify ubatch (kept whole) may cross a grid line: one more group of rows
        sj_kvarn_cap           = ubloan_geom_cap(ubloan_dec ? ubloan_dec : sj_kvarn.n_ubatch); // see apply_ubatch
        // [NOSEAL] LLAMA_SJKVARN_NOSEAL: "all", a comma list of model layers / ranges (e.g. "3,7,11-23"), or "none"
        // (no layer: only the whole-context ring, the control for the ring size)
        if (const char * e = getenv("LLAMA_SJKVARN_NOSEAL"); e && *e) {
            const std::string spec = e;
            const uint32_t n_layer_model = hparams.n_layer();
            std::vector<bool> on(n_layer_model, false);
            if (spec == "all") {
                std::fill(on.begin(), on.end(), true);
            } else if (spec != "none") {
                size_t i = 0;
                while (i < spec.size()) {
                    size_t j = spec.find(',', i);
                    if (j == std::string::npos) {
                        j = spec.size();
                    }
                    const std::string tok = spec.substr(i, j - i);
                    const size_t dash = tok.find('-');
                    const int a = atoi(tok.substr(0, dash).c_str());
                    const int b = dash == std::string::npos ? a : atoi(tok.substr(dash + 1).c_str());
                    if (tok.empty() || a < 0 || b < a) {
                        throw std::runtime_error("LLAMA_SJKVARN_NOSEAL: bad layer list '" + spec + "'");
                    }
                    // layers past this model's trunk are ignored (a draft model's own cache has fewer layers)
                    for (int l = a; l <= b && (uint32_t) l < n_layer_model; ++l) {
                        on[l] = true;
                    }
                    i = j + 1;
                }
            }
            for (uint32_t l = 0; l < n_layer_model; ++l) {
                if (on[l]) {
                    sj_kvarn_noseal_il.push_back((int32_t) l);
                }
            }
            if (sj_kvarn.edge_layers > 0) {
                throw std::runtime_error("LLAMA_SJKVARN_NOSEAL cannot be combined with --sjkvarn-edge-layers");
            }
            sj_kvarn_noseal = true;
            // every position stays in its own ring row: [sink, kv_size) never wraps
            sj_kvarn_cap = GGML_PAD(std::max(sj_kvarn_cap, kv_size), 128);
        }
        if (sj_kvarn_swa) {
            // Slot indices stay below kv_size, so the SJ ring mapping is the identity. Normal SWA
            // eviction bounds storage; no old window is sealed or retained in the body.
            if (sj_kvarn_noseal) {
                throw std::runtime_error("SJ-KVaRN SWA cannot use LLAMA_SJKVARN_NOSEAL");
            }
            ubloan_dec = ubloan_cur = ubloan_top = 0; // fork (UBLOAN): SJ ring caches only (a plain window cache: SWA-GROW)
            // The first sink slots already live before the ring. Only the remaining slots need ring rows.
            sj_kvarn_cap = GGML_PAD(kv_size > sj_kvarn.sink ? kv_size - sj_kvarn.sink : 1u, 128);
            sj_kvarn_grid = sj_kvarn_split_grid = 0;
        }
        // Records the pool can ever hold: every seal target is sink + group*floor((end - tail - sink)/group) with
        // end <= kv_size (apply_ubatch: end = pos0 < kv_size; compress_sj_kvarn_idle: end = accepted_end <= kv_size),
        // so the newest `tail` positions never reach the body. Sizing for kv_size - sink kept `tail` positions'
        // worth of records (32 groups/head at tail 4096) that no path can seal.
        sj_kvarn_n_groups      = kv_size >= sj_kvarn.sink + sj_kvarn.tail + sj_kvarn.group ? (kv_size - sj_kvarn.sink - sj_kvarn.tail)/sj_kvarn.group : 1;
        sj_kvarn_n_groups_seal = (sj_kvarn.n_ubatch + sj_kvarn.group - 1)/sj_kvarn.group + 1;
        if (sj_kvarn.tail_max > sj_kvarn.tail) {
            sj_kvarn_n_groups_seal += (sj_kvarn.tail_max - sj_kvarn.tail)/sj_kvarn.group;
        }
        // multi-stream: page the pool. Per-stream contexts get every stream's full-length share; --kv-unified
        // (kv_size = the whole context per stream) shares one full-length pool between all streams.
        if (sj_kvarn_swa) {
            sj_kvarn_n_groups = 1; // unused body tensor keeps the common attention signature
            sj_kvarn_n_groups_seal = 1;
        }
        sj_kvarn_n_groups_seq = sj_kvarn_n_groups;
        sj_kvarn_paged        = n_stream > 1;
        sj_kvarn_shared_pool  = sj_kvarn_paged && (unified || sj_kvarn.shared_pool);
        if (sj_kvarn_paged && !sj_kvarn_shared_pool) {
            sj_kvarn_n_groups = n_stream*sj_kvarn_n_groups_seq;
        }
        sj_kvarn_st.assign(n_stream, sj_kvarn_stream{});
        for (uint32_t s = 0; s < n_stream; ++s) {
            sj_kvarn_reset_stream(s);
        }
        if (sj_kvarn_paged) {
            sj_kvarn_ref.assign(sj_kvarn_n_groups, 0);
            sj_kvarn_free.resize(sj_kvarn_n_groups);
            for (uint32_t r = 0; r < sj_kvarn_n_groups; ++r) {
                sj_kvarn_free[r] = (int32_t) (sj_kvarn_n_groups - 1 - r); // pop_back hands out record 0 first
            }
            LLAMA_LOG_INFO("%s: SJ-KVaRN multi-sequence: %u streams, paged record pool of %u groups/head (%s), %u groups/head addressable per stream\n",
                    __func__, n_stream, sj_kvarn_n_groups, sj_kvarn_shared_pool ? "shared" : "per-stream share", sj_kvarn_n_groups_seq);
        }
        LLAMA_LOG_INFO("%s: %s cache: K%u/V%u records, sink %u (%s), tail %u, group %u, ring %u rows (%s), pool %u groups/head\n",
                __func__, sj_kvarn.body_type == GGML_TYPE_TURBO4_0 ? "Tiered TQ" : sj_kvarn.body_type == GGML_TYPE_I16 ? "SJ-KVaRN (trellis body)" : "SJ-KVaRN", sj_kvarn.bits_k, sj_kvarn.bits_v, sj_kvarn.sink, ggml_type_name(sj_kvarn.sink_type == GGML_TYPE_COUNT ? type_k : sj_kvarn.sink_type), sj_kvarn.tail, sj_kvarn.group, sj_kvarn_cap, ggml_type_name(type_k), sj_kvarn_n_groups);
        if (sj_kvarn_swa) {
            LLAMA_LOG_INFO("%s: SJ-KVaRN SWA: %u-token window, %u staging slots; no sealed history\n",
                    __func__, n_swa, kv_size);
        }
        if (sj_kvarn_noseal) {
            std::string l;
            for (int32_t il : sj_kvarn_noseal_il) {
                l += (l.empty() ? "" : ",") + std::to_string(il);
            }
            if (l.empty()) {
                l = "(none)";
            }
            LLAMA_LOG_WARN("%s: [NOSEAL] SJ-KVaRN never-seal model layers %s (those that hold KV keep every position in the ring; "
                    "ring %u rows for all layers)\n", __func__, l.c_str(), sj_kvarn_cap);
        }
        if (sj_kvarn.edge_layers > 0) {
            LLAMA_LOG_INFO("%s: SJ-KVaRN tiered body: KV layers within the first %u and last %u model layers seal at K%u/V%u (%s), interior at K%u/V%u (%s)\n",
                    __func__, sj_kvarn.edge_layers, sj_kvarn.edge_layers, sj_kvarn.edge_bits_k, sj_kvarn.edge_bits_v, sj_kvarn.edge_body_type == GGML_TYPE_I16 ? "trellis" : "scalar",
                    sj_kvarn.bits_k, sj_kvarn.bits_v, sj_kvarn.body_type == GGML_TYPE_I16 ? "trellis" : "scalar");
        }
    }

    // Auto-asymmetric: when symmetric turbo3 K+V is requested and the model has
    // high GQA ratio (few KV heads serving many Q heads), upgrade K to q8_0.
    // Turbo K quantization error gets amplified by the GQA broadcast factor.
    // Qwen2.5: 4 KV heads / 28 Q heads = 7:1 → turbo3 K PPL catastrophic (2887 vs 7.4 baseline)
    // Mistral:  8 KV heads / 32 Q heads = 4:1 → turbo3 K works fine (+4.4% PPL)
    // Qwen2.5-0.5B (14 Q / 2 KV = 7:1): tq6 K PPL ~22, tq5 K ~31.6 vs 8.0 f16, so
    // the 5- and 6-bit types stay under the rule too.
    // Threshold: GQA ratio >= 6 triggers auto-asymmetric.
    // MLA models (DeepSeek-V4) have no separate V cache (V = view of K),
    // so K and V types must be identical — skip auto-asymmetric for MLA.
    {
        const ggml_type resolved_type_k = llama_kv_cache_resolve_stream_type_k(model, hparams, type_k, type_v);
        if (resolved_type_k != type_k) {
            const uint32_t n_head    = hparams.n_head(0);
            const uint32_t n_head_kv = hparams.n_head_kv(0);
            const uint32_t gqa_ratio = (n_head_kv > 0) ? n_head / n_head_kv : 1;
            LLAMA_LOG_WARN("%s: auto-asymmetric: GQA ratio %u:1 (n_head=%u, n_head_kv=%u) — "
                           "upgrading K from %s to q8_0 to prevent quality degradation. "
                           "Disable with TURBO_AUTO_ASYMMETRIC=0\n",
                           __func__, gqa_ratio, n_head, n_head_kv, ggml_type_name(type_k));
            type_k = resolved_type_k;
        }
    }

    // #24060/MTP fix: iterate ALL layers (incl. nextn) so an all-nextn draft
    // (gemma4-assistant: n_layer()==0) registers its KV layers; has_kv() still
    // gates per-layer. Upstream loops the full hparams.n_layer member here.
    const uint32_t n_layer = hparams.n_layer_all;

    auto check_set_rows_support = [](ggml_backend_dev_t dev, ggml_type type, int64_t ne0, int64_t ne1, const char * kv) {
        if (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU) {
            return;
        }
        ggml_init_params params = {
            /*.mem_size   =*/ 4*ggml_tensor_overhead(),
            /*.mem_buffer =*/ NULL,
            /*.no_alloc   =*/ true,
        };
        ggml_context_ptr ctx { ggml_init(params) };
        ggml_tensor * dst = ggml_new_tensor_2d(ctx.get(), type, ne0, ne1);
        ggml_tensor * src = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, ne0, 1);
        ggml_tensor * idx = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I64, 1);
        ggml_tensor * op  = ggml_set_rows(ctx.get(), dst, src, idx);
        if (!ggml_backend_dev_supports_op(dev, op)) {
            throw std::runtime_error(format("%s cache type %s is not supported on device %s (no SET_ROWS kernel for it); "
                                            "use a different cache type or keep the KV cache in host memory (-nkvo)",
                                            kv, ggml_type_name(type), ggml_backend_dev_name(dev)));
        }
    };

    // define a comparator for the buft -> ctx map to ensure that the order is well-defined:
    struct ggml_backend_buft_comparator {
        bool operator()(const ggml_backend_buffer_type_t & lhs, const ggml_backend_buffer_type_t & rhs) const {
            const int cmp = strcmp(ggml_backend_buft_name(lhs), ggml_backend_buft_name(rhs));
            return cmp != 0 ? cmp < 0 : lhs < rhs;
        }
    };
    std::map<ggml_backend_buffer_type_t, ggml_context_ptr, ggml_backend_buft_comparator> ctx_map;

    // create a context for each buffer type
    auto ctx_for_buft = [&](ggml_backend_buffer_type_t buft) -> ggml_context * {
        auto it = ctx_map.find(buft);
        if (it == ctx_map.end()) {
            ggml_init_params params = {
                // +3 for turbo rotation matrices (turbo_rotation + turbo_rotation_inv + turbo_innerq_scale_inv)
                // Size this for the actual layer loop below. Some models expose extra
                // KV-bearing layers through n_layer_all, and under-reserving tensor
                // metadata corrupts later KV/checkpoint operations.
                /*.mem_size   =*/ size_t((3u*(1 + n_stream)*n_layer + n_layer + 4u*n_layer + 3)*ggml_tensor_overhead()),
                /*.mem_buffer =*/ NULL,
                /*.no_alloc   =*/ true,
            };

            ggml_context * ctx = ggml_init(params);
            if (!ctx) {
                return nullptr;
            }

            ctx_map.emplace(buft, ctx);

            return ctx;
        }

        return it->second.get();
    };

    // Shared host RAM floor across ALL resident KV paths (explicit QSA, explicit LSA, and LSA auto). GH #237: same rule
    // as the Dynamic Tiered KV Stage 2 floor (5 GiB on >= 44 GiB hosts, scaled down to 2 GiB on 32 GiB / 1.5 GiB on
    // 16-24 GiB; LLAMA_KV_TIER_HOST_FLOOR_MIB overrides) instead of a hard-coded 5 GiB.
    const int64_t resident_host_floor = llama_kv_resident_host_floor_now();
    if (!no_alloc) {
        static std::atomic<int> resident_floor_logged{-1};
        if (llama_log_once(resident_floor_logged)) {
            LLAMA_LOG_INFO("%s: resident host RAM floor %lld MiB (%s; host RAM total %.0f MiB)\n", __func__,
                    (long long) (resident_host_floor >> 20),
                    llama_kv_tier_cfg().host_floor_env ? "env LLAMA_KV_TIER_HOST_FLOOR_MIB" : "scaled to total host RAM",
                    llama_kv_tier_host_mem_total() / (1024.0 * 1024.0));
        }
    }
    int64_t resident_host_planned = 0;
    llama_kv_resident_host_guard resident_host_guard; // reserves every pinned master below until construction ends
    auto read_host_mem_avail = []() -> int64_t {
        return llama_kv_tier_host_mem_available();
    };

    // LLAMA_LSA_RESIDENT=auto: eligible bodies wait in one context per (device, layout) until the layer loop has sized the rest of
    // the cache; then llama_lsa_resident_fit picks the slot count per physical card (or keeps them on the card) and fixes their buffer type
    struct lsa_auto_key {
        ggml_backend_dev_t dev;
        bool page;
        size_t rb;
        std::vector<uint32_t> card_heads;
        bool operator<(const lsa_auto_key & o) const {
            return std::tie(dev, page, rb, card_heads) < std::tie(o.dev, o.page, o.rb, o.card_heads);
        }
    };
    struct lsa_auto_layer {
        uint32_t il;
        lsa_auto_key key;
        ggml_backend_buffer_type_t card_buft;
        ggml_tensor * body;
    };
    std::vector<lsa_auto_layer> lsa_auto;
    std::map<lsa_auto_key, ggml_context_ptr> lsa_auto_ctx;
    int64_t lsa_res_tokens_min      = -1; // minimum on-card resident tokens across LSA resident layers (-1 = whole kv_size on card)
    int64_t lsa_adapt_reserve_bytes = 0;  // VRAM reserve for LLAMA_LSA_ADAPT=1
    int64_t lsa_adapt_span_bytes    = 0;  // VRAM headroom span for LLAMA_LSA_ADAPT=1
    auto lsa_auto_defer = [&](uint32_t il, ggml_backend_dev_t dev, ggml_backend_buffer_type_t card_buft, bool page,
            size_t rb, std::vector<uint32_t> card_heads) -> ggml_context * {
        lsa_auto_key key{ dev, page, rb, std::move(card_heads) };
        auto it = lsa_auto_ctx.find(key);
        if (it == lsa_auto_ctx.end()) {
            ggml_init_params params = { size_t((n_layer + 1)*ggml_tensor_overhead()), NULL, true };
            ggml_context * c = ggml_init(params);
            if (!c) {
                return nullptr;
            }
            it = lsa_auto_ctx.emplace(key, ggml_context_ptr(c)).first;
        }
        lsa_auto.push_back({ il, std::move(key), card_buft, nullptr });
        return it->second.get();
    };

    GGML_ASSERT(n_stream == 1 || n_stream == n_seq_max);

    v_heads.resize(n_stream);
    for (uint32_t s = 0; s < n_stream; ++s) {
        v_heads[s] = 0;
    }

    v_cells.resize(n_stream);
    for (uint32_t s = 0; s < n_stream; ++s) {
        v_cells[s].resize(kv_size);
    }

    if (idx_ring_rows > 0) {
        GGML_ASSERT(!other && !this->sj_kvarn.enabled() && kv_stream_runtime.runtime == nullptr);
        GGML_ASSERT(n_swa == 0 && swa_type == LLAMA_SWA_TYPE_NONE && !v_trans && hparams.is_mla());
        GGML_ASSERT(idx_ring_rows < kv_size);
        idx_ring_cell.resize(n_stream);
        for (uint32_t s = 0; s < n_stream; ++s) {
            idx_ring_cell[s].assign(idx_ring_rows, UINT32_MAX);
        }
    }

    // by default, all sequence ids are mapped to the 0th stream
    seq_to_stream.resize(LLAMA_MAX_SEQ, 0);

    if (n_stream > 1) {
        seq_to_stream.resize(n_stream, 0);
        for (uint32_t s = 0; s < n_stream; ++s) {
            seq_to_stream[s] = s;
        }
    }

    // [TAG_V_CACHE_VARIABLE]
    if (v_trans && hparams.is_n_embd_v_gqa_variable()) {
        LLAMA_LOG_WARN("%s: the V embeddings have different sizes across layers and FA is not enabled - padding V cache to %d\n",
                __func__, hparams.n_embd_v_gqa_max());
    }

    const bool is_mla = hparams.is_mla();

    // Layer-adaptive: use higher precision for quality-sensitive layers.
    // Config: TURBO_LAYER_ADAPTIVE env var controls the strategy
    //   0 = uniform (default)
    //   1 = q8_0 K+V for first+last 4 layers
    //   2 = q8_0 K+V for last 8 layers
    //   5 = Boundary V: first2+last2 V=turbo4, rest V=turbo2 (K unchanged)
    //   6 = V-only: last 8 V=turbo4, rest V=turbo2 (K unchanged)
    //   7 = Boundary V (recommended): first2+last2 V=q8_0, rest V=turbo2 (K unchanged)
    //
    // Resolved once per construction rather than as a function-local static:
    // a process that constructs caches for more than one type_v in turn (e.g.
    // llama-bench sweeping --cache-type-v) must not have the first
    // construction's mode silently pin the strategy for every later one.
    const int kv_adaptive_mode = llama_kv_cache_turbo_layer_adaptive_mode(type_v, hparams.n_layer());
    if (kv_adaptive_mode != 0 && kv_stream_stage_bytes != 0 && !no_alloc) {
        throw std::runtime_error("block KV streaming (--kv-stream-arena-mib) requires uniform KV types across all layers; TURBO_LAYER_ADAPTIVE is not supported");
    }
    if (this->sj_kvarn.enabled() && kv_stream_stage_bytes != 0 && !no_alloc) {
        // the streaming runtime pages only the K/V tensors; the SJ-KVaRN record pool and seal graphs are not paged
        throw std::runtime_error("block KV streaming (--kv-stream-arena-mib) does not support the SJ-KVaRN cache (-ctk/-ctv sj_kvarnN)");
    }

    if (kv_adaptive_mode > 0) {
        if (getenv("TURBO_LAYER_ADAPTIVE")) {
            LLAMA_LOG_INFO("llama_kv_cache: layer-adaptive mode %d enabled (env)\n", kv_adaptive_mode);
        } else {
            LLAMA_LOG_INFO("llama_kv_cache: Boundary V auto-enabled for turbo2-V (opt-out: TURBO_LAYER_ADAPTIVE=0)\n");
        }
    }

    ggml_backend_dev_t kv_stream_dev = nullptr;
    ggml_backend_buffer_type_t kv_stream_buft = nullptr;
    bool kv_stream_fallback_warned = false;
    uint32_t kv_stream_layer_count = 0;
    if (kv_stream_stage_bytes != 0) {
        for (uint32_t il = 0; il < n_layer; ++il) {
            if (hparams.has_kv(il) && (!filter || filter(il))) {
                ++kv_stream_layer_count;
            }
        }
    }

    // SJ-KVaRN tiered body: the edge tier is the first and last edge_layers MODEL layers (blocks of any type, user 2026-09-23:
    // no need to know the attention layout); whichever KV-bearing layers fall inside seal at the edge bits
    const uint32_t sj_kvarn_n_layers_model = hparams.n_layer(); // trunk only: nextn (MTP) layers live in their own context and cache

    // EXPERIMENTAL WUSH-KV (arXiv 2609.38121, --sjkvarn-transform): read the per-layer transform file. Format (LE):
    // char[4] "SJWU", u32 version 1, u32 head_dim, u32 n_head_kv, u32 n_layers, then per layer i32 il and
    // f32 AQ|AK|AV|AO [n_head_kv][head_dim][head_dim] (row-major, y = A x). Layers of this cache absent from the file
    // keep the Hadamard; file layers absent from this cache are ignored.
    if (sj_kvarn.enabled() && !sj_kvarn.transform.empty()) {
        std::ifstream f(sj_kvarn.transform, std::ios::binary);
        if (!f) {
            throw std::runtime_error("SJ-KVaRN transform: cannot open " + sj_kvarn.transform);
        }
        std::vector<char> raw((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
        uint32_t hdr[5] = {};
        if (raw.size() < 20 || memcmp(raw.data(), "SJWU", 4) != 0) {
            throw std::runtime_error("SJ-KVaRN transform: " + sj_kvarn.transform + " is not an SJWU file");
        }
        memcpy(hdr, raw.data() + 4, 16);
        const uint32_t D = hdr[1], H = hdr[2], NL = hdr[3];
        const size_t per = (size_t) 4*H*D*D;
        if (hdr[0] != 1 || D != 256 || raw.size() != 20 + (size_t) NL*(4 + per*sizeof(float))) {
            throw std::runtime_error("SJ-KVaRN transform: bad header or size in " + sj_kvarn.transform);
        }
        uint64_t h = 1469598103934665603ULL;
        for (char ch : raw) { h ^= (uint8_t) ch; h *= 1099511628211ULL; }
        sj_wush_hash = h;
        const char * p = raw.data() + 20;
        for (uint32_t i = 0; i < NL; ++i) {
            int32_t il;
            memcpy(&il, p, 4); p += 4;
            std::vector<float> m(per);
            memcpy(m.data(), p, per*sizeof(float)); p += per*sizeof(float);
            if (il >= 0 && (uint32_t) il < n_layer && hparams.has_kv(il) && (!filter || filter(il))) {
                if (hparams.n_head_kv(il) != H || hparams.n_embd_head_k(il) != D || hparams.n_embd_head_v(il) != D) {
                    throw std::runtime_error("SJ-KVaRN transform: layer " + std::to_string(il) + " geometry does not match the model");
                }
                sj_wush_host[il] = std::move(m);
            }
        }
        if (sj_wush_host.empty()) {
            sj_wush_hash = 0;
        }
        LLAMA_LOG_INFO("%s: SJ-KVaRN WUSH transform %s: %zu of %u file layers apply to this cache (hash %016llx)\n", __func__,
                sj_kvarn.transform.c_str(), sj_wush_host.size(), NL, (unsigned long long) sj_wush_hash);
    }

    bool sj_kvarn_gqa_warned = false;
    std::map<int32_t, kv_layer> shared_mirrored_layers;
    // LLAMA_TSPLIT_SJKV_HEADS / LLAMA_TSPLIT_MTP_SJKV_HEADS (-sm tensor): pre-scan trunk (or built-in MTP nextn)
    // SJ-KVaRN layers so every layer knows whether the cache has any head-split layers before creating tensors (keeps
    // multi-stream kv_rows alignment identical across split and replicated layers when a mixed-format model has an
    // unsplittable layer, e.g. an AIT4 1024-row attn_k).
    // Single-card draft overrides (GGML_TS_DRAFT_ONE_CARD / dev_override != META) keep the draft cache unsplit to
    // match the single-card gathered weights; external -md drafters have sjkv_heads_veto = true.
    std::unordered_map<uint32_t, uint32_t> sjkv_pre_hkv_local;
    const bool sjkv_is_mtp_draft = sj_kvarn.draft && model.arch != LLM_ARCH_GEMMA4_ASSISTANT &&
            hparams.n_layer() > 0 && hparams.n_layer_nextn > 0;
    const bool sjkv_draft_on_single_dev = sjkv_is_mtp_draft && dev_override != nullptr &&
            ggml_backend_dev_type(dev_override) != GGML_BACKEND_DEVICE_TYPE_META;
    const bool sjkv_heads_active = sjkv_is_mtp_draft
            ? (!sjkv_draft_on_single_dev && llama_tsplit_mtp_sjkv_heads_enabled(model))
            : (!sj_kvarn.draft && llama_tsplit_sjkv_heads_enabled(model));
    const bool sjkv_heads_explicit = sjkv_is_mtp_draft
            ? (!sjkv_draft_on_single_dev && llama_tsplit_mtp_sjkv_heads_explicit() && llama_tsplit_sjkv_heads_enabled(model))
            : (!sj_kvarn.draft && llama_tsplit_sjkv_heads_explicit());
    const bool sjkv_heads_vetoed = sjkv_is_mtp_draft
            ? (model.get_split_state_ud.sjkv_heads_veto || model.get_split_state_ud.mtp_sjkv_heads_veto)
            : model.get_split_state_ud.sjkv_heads_veto;
    const char * sjkv_flag_name = sjkv_is_mtp_draft ? "LLAMA_TSPLIT_MTP_SJKV_HEADS" : "LLAMA_TSPLIT_SJKV_HEADS";
    if (sj_kvarn.enabled() && (sjkv_heads_active || (sjkv_heads_explicit && !sjkv_heads_vetoed)) &&
            model.split_mode() == LLAMA_SPLIT_MODE_TENSOR && model.get_split_state_ud.n_devices > 1) {
        const size_t n_dev = model.get_split_state_ud.n_devices;
        uint32_t n_trunk = 0, n_split_pre = 0;
        uint32_t first_unsplit_il = 0;
        bool has_unsplit = false;
        bool hkv_mismatch = false;
        uint32_t full_hkv_ref = 0;
        for (uint32_t il = 0; il < n_layer; ++il) {
            if (!hparams.has_kv(il) || (filter && !filter(il)) || (share && other && share(il) >= 0) ||
                    (sjkv_is_mtp_draft ? il < hparams.n_layer() : il >= hparams.n_layer())) {
                continue;
            }
            ++n_trunk;
            const uint32_t dk = hparams.n_embd_head_k(il);
            uint32_t n_embd_k_eff = hparams.n_embd_k_gqa(il);
            const bool k_turbo = (type_k == GGML_TYPE_TURBO3_0 || type_k == GGML_TYPE_TURBO4_0 || type_k == GGML_TYPE_TURBO2_0 || type_k == GGML_TYPE_TQ6_0 || type_k == GGML_TYPE_TQ5_0);
            if (k_turbo && dk % 128 != 0) {
                n_embd_k_eff = (n_embd_k_eff / dk) * (((dk + 127) / 128) * 128);
            }
            ggml_init_params pp = { ggml_tensor_overhead(), nullptr, true };
            ggml_context_ptr pctx { ggml_init(pp) };
            ggml_tensor * probe = ggml_new_tensor_3d(pctx.get(), type_k, n_embd_k_eff, 1, n_stream);
            ggml_format_name(probe, "cache_%sk_l%d", name_tag, il);
            const ggml_backend_meta_split_state ss = llama_meta_device_get_split_state(probe,
                    const_cast<llama_meta_device_get_split_state_userdata *>(&model.get_split_state_ud));
            if (ss.axis == GGML_BACKEND_SPLIT_AXIS_0) {
                const int64_t D = dk;
                GGML_ASSERT(ss.n_segments == 1 && ss.nr[0] == 1);
                for (size_t j = 0; j < n_dev; ++j) {
                    if (ss.ne[j] % D != 0 || ss.ne[j] != ss.ne[0]) {
                        throw std::runtime_error(format("%s: layer %u K/V split is not whole, equal KV heads per device", sjkv_flag_name, il));
                    }
                }
                const uint32_t hkv_dev = (uint32_t) (ss.ne[0] / D);
                const char * why = sj_kvarn.edge_layers > 0 ? "--sjkvarn-edge-layers" :
                    sj_wush_host.count((int32_t) il) ? "--sjkvarn-transform (WUSH)" :
                    (llama_lsa_cfg().mode != llama_lsa_config::OFF && (!llama_lsa_cfg().headsplit || llama_lsa_cfg().per_head || llama_lsa_cfg().resident_sticky != 0.0)) ?
                        (!llama_lsa_cfg().headsplit ? "LSA (LLAMA_LSA_MODE)" :
                         llama_lsa_cfg().per_head ? "LSA per-head mode (LLAMA_LSA_PER_HEAD)" :
                         "LSA sticky residency (LLAMA_LSA_RESIDENT_STICKY)") :
                    (getenv("LLAMA_ELASTIC_KV") && atoi(getenv("LLAMA_ELASTIC_KV")) != 0) ? "LLAMA_ELASTIC_KV" : nullptr;
                if (why) {
                    throw std::runtime_error(format("%s does not support %s yet; set %s=0 to run this attention replicated", sjkv_flag_name, why, sjkv_flag_name));
                }
                if (sj_kvarn_hkv_local != 0 && sj_kvarn_hkv_local != hkv_dev) {
                    throw std::runtime_error(format("%s: head-split layers need the same KV heads per device", sjkv_flag_name));
                }
                sj_kvarn_hkv_local = hkv_dev;
                sjkv_pre_hkv_local[il] = hkv_dev;
                ++n_split_pre;
            } else if (!has_unsplit) {
                first_unsplit_il = il;
                has_unsplit = true;
            }
            if (full_hkv_ref == 0) {
                full_hkv_ref = hparams.n_head_kv(il);
            } else if (full_hkv_ref != hparams.n_head_kv(il)) {
                hkv_mismatch = true;
            }
        }
        if (n_split_pre > 0 && hkv_mismatch) {
            throw std::runtime_error(format("%s: %s SJ-KVaRN layers need the same KV head count",
                    sjkv_flag_name, sjkv_is_mtp_draft ? "MTP" : "trunk"));
        }
        if (n_trunk > 0 && n_split_pre == 0) {
            if (sjkv_heads_explicit) {
                throw std::runtime_error(format("%s=1: layer %u attention is not head-split (needs a Qwen 3.5 family or Gemma 4 "
                        "model, n_head_kv %u divisible by the AI+ head unit times %zu devices, and an even -ts); set %s=0 to run it replicated",
                        sjkv_flag_name, first_unsplit_il, hparams.n_head_kv(first_unsplit_il), n_dev, sjkv_flag_name));
            }
            if (!no_alloc) {
                LLAMA_LOG_INFO("%s: %sSJ-KVaRN attention runs replicated on every device (layer %u: n_head_kv %u does not split "
                        "evenly over %zu devices with this -ts)\n", __func__, sjkv_is_mtp_draft ? "MTP " : "",
                        first_unsplit_il, hparams.n_head_kv(first_unsplit_il), n_dev);
            }
        }
        sj_kvarn_mixed_split = n_split_pre > 0 && n_split_pre < n_trunk;
    }
    uint32_t n_sjkv_layers = 0, n_sjkv_split = 0;
    uint32_t clock_summary_layers   = 0;
    size_t   clock_summary_pages    = 0;
    uint32_t clock_summary_kv_rows  = 0;
    bool     clock_summary_spills   = false;
    double   clock_summary_res_b    = 0.0;
    double   clock_summary_pinned_b = 0.0;
    double   clock_summary_freed_b  = 0.0;

    // Opt-in single-range interleaved VMM KV pool (LLAMA_KV_VMM_POOL=1):
    // Pack per-device standard KV layers interleaved by cell into one CUDA VMM reservation
    // (or minimum <=1.9 GiB-total slabs) with 0 MiB mapped at boot.
    struct vmm_slab_build {
        ggml_backend_dev_t         dev         = nullptr;
        ggml_backend_buffer_type_t ebuft       = nullptr;
        ggml_context_ptr           ctx;
        ggml_tensor              * slab_tensor = nullptr;
        llama_vmm_slab_plan        plan;
    };
    struct vmm_layer_bind {
        size_t slab_idx = 0;
        size_t k_off    = 0;
        size_t v_off    = 0;
    };
    std::vector<vmm_slab_build>                  vmm_slabs_build;
    std::unordered_map<uint32_t, vmm_layer_bind> vmm_layer_map;
    const bool vmm_pool_eligible = llama_kv_vmm_pool_enabled() && !sj_kvarn.enabled() &&
            !v_trans && !other && offload && kv_stream_stage_bytes == 0 && idx_ring_rows == 0 &&
            !k_host_mapped && !is_indexer && kv_size > 0 &&
            (name_tag == nullptr || std::strcmp(name_tag, "idx_") != 0) &&
            model.arch != LLM_ARCH_DEEPSEEK4 && model.arch != LLM_ARCH_DEEPSEEK41 &&
            model.arch != LLM_ARCH_MINIMAX_M3;
    if (vmm_pool_eligible) {
        std::map<ggml_backend_dev_t, std::vector<llama_vmm_layer_spec>> dev_specs;
        for (uint32_t il = 0; il < n_layer; ++il) {
            if (!hparams.has_kv(il) || (filter && !filter(il))) {
                continue;
            }
            ggml_backend_dev_t dev = dev_override ? dev_override : model.dev_layer(il);
            if (llama_vmm_elastic_buft(dev) == nullptr) {
                continue;
            }
            const bool has_v = !is_mla;
            const ggml_type ltk = llama_kv_cache_turbo_layer_adaptive_type_k(kv_adaptive_mode, type_k, type_v, il, hparams.n_layer());
            const ggml_type ltv = llama_kv_cache_turbo_layer_adaptive_type_v(kv_adaptive_mode, type_k, type_v, il, hparams.n_layer());
            uint32_t ek = hparams.n_embd_k_gqa(il);
            const uint32_t hk = hparams.n_embd_head_k(il);
            const bool k_turbo = (ltk == GGML_TYPE_TURBO3_0 || ltk == GGML_TYPE_TURBO4_0 || ltk == GGML_TYPE_TURBO2_0 || ltk == GGML_TYPE_TQ6_0 || ltk == GGML_TYPE_TQ5_0);
            if (k_turbo && hk % 128 != 0) {
                ek = (ek / hk) * (((hk + 127) / 128) * 128);
            }
            uint32_t ev = has_v ? hparams.n_embd_v_gqa(il) : 0;
            if (has_v) {
                const uint32_t hv = hparams.n_embd_head_v(il);
                const bool v_turbo = (ltv == GGML_TYPE_TURBO3_0 || ltv == GGML_TYPE_TURBO4_0 || ltv == GGML_TYPE_TURBO2_0 || ltv == GGML_TYPE_TQ6_0 || ltv == GGML_TYPE_TQ5_0);
                if (v_turbo && hv % 128 != 0) {
                    ev = (ev / hv) * (((hv + 127) / 128) * 128);
                }
            }
            llama_vmm_layer_spec sp;
            sp.il          = il;
            sp.k_row_bytes = ggml_row_size(ltk, ek);
            sp.v_row_bytes = has_v ? ggml_row_size(ltv, ev) : 0;
            sp.k_type_size = ggml_type_size(ltk);
            sp.v_type_size = has_v ? ggml_type_size(ltv) : 1;
            sp.has_v       = has_v;
            dev_specs[dev].push_back(sp);
        }
        for (const auto & [dev, specs] : dev_specs) {
            auto * ebuft = llama_vmm_elastic_buft(dev);
            auto plans = llama_vmm_build_interleave_plan(specs, kv_size, n_stream);
            if (ctxs_bufs.no_alloc) {
                size_t plan_bytes = 0;
                for (const auto & pl : plans) {
                    plan_bytes += pl.total_bytes;
                }
                size_t raw_bytes = 0;
                if (!plans.empty()) {
                    for (const auto & sp : specs) {
                        raw_bytes += (size_t) kv_size * (size_t) n_stream * (sp.k_row_bytes + (sp.has_v ? sp.v_row_bytes : 0));
                    }
                    if (plan_bytes > raw_bytes) {
                        vmm_pool_no_alloc_pad[ggml_backend_dev_buffer_type(dev)] += (plan_bytes - raw_bytes);
                    }
                }
                continue;
            }
            for (size_t pi = 0; pi < plans.size(); ++pi) {
                const auto & pl = plans[pi];
                const size_t n_tensors = 1 + pl.layers.size() * (2 + 2 * (size_t) n_stream);
                ggml_init_params p = { n_tensors * ggml_tensor_overhead(), nullptr, true };
                ggml_context * sctx = ggml_init(p);
                if (!sctx) {
                    throw std::runtime_error("failed to create ggml context for VMM KV pool");
                }
                ggml_tensor * slab = ggml_new_tensor_1d(sctx, GGML_TYPE_I8, (int64_t) pl.total_bytes);
                ggml_format_name(slab, "cache_%svmm_pool_s%zu", name_tag, vmm_slabs_build.size());
                const size_t slab_idx = vmm_slabs_build.size();
                for (const auto & lp : pl.layers) {
                    vmm_layer_map[lp.il] = { slab_idx, lp.k_off, lp.v_off };
                }
                vmm_slab_build sb;
                sb.dev         = dev;
                sb.ebuft       = ebuft;
                sb.ctx.reset(sctx);
                sb.slab_tensor = slab;
                sb.plan        = pl;
                vmm_slabs_build.push_back(std::move(sb));
            }
        }
    }

    // Opt-in lazy per-stream SJ-KVaRN staging VMM (LLAMA_SLOT_STATE_LAZY=1 with n_stream > 1):
    // Keeps each layer's staging layout unchanged in a dedicated per-device elastic VMM buffer
    // (separate from any elastic sealed-record body buffer) while mapping pages only for active streams.
    const bool has_host_moe = model.hparams.n_expert > 0 && llama_moe_cache_host_expert_bytes(model) > 0;
    const bool kv_lend_req  = llama_kv_moe_lend_enabled() && has_host_moe;
    elastic_kv_lend_active  = kv_lend_req;
    const uint32_t idx_lend_step = llama_kv_moe_lend_step_pos();
    const bool is_tensor_split_mgpu = model.split_mode() == LLAMA_SPLIT_MODE_TENSOR &&
            model.get_split_state_ud.n_devices > 1;
    const bool elastic_cards_ok = llama_elastic_kv_cards_ok(model.devices.size(),
            std::getenv("LLAMA_ELASTIC_KV"), llama_env_01("LLAMA_ELASTIC_KV_MGPU", false));
    const bool elastic_idx_req = elastic_cards_ok && llama_kv_moe_lend_idx_enabled() && has_host_moe &&
            !sj_kvarn.enabled() && is_mla && !v_trans && !other && offload &&
            kv_stream_stage_bytes == 0 && idx_ring_rows == 0 && !k_host_mapped &&
            !is_indexer && !is_tensor_split_mgpu && kv_size > idx_lend_step &&
            name_tag != nullptr && std::strcmp(name_tag, "idx_") == 0;
#if defined(_WIN32)
    constexpr bool k_elastic_is_win = true;
#else
    constexpr bool k_elastic_is_win = false;
#endif
    // Contiguous elastic VMM backing for plain (non-SJ-KVaRN, non-SWA) long-context KV caches
    // (e.g. q8_0/f16 global layers on Muse Glimmer 1.5 across 1..N GPUs under -sm layer).
    // Preserves contiguous k->nb[1]/v->nb[1] strides (zero FA/kernel overhead, zero interleave padding bloat).
    const bool elastic_plain_req = elastic_cards_ok && !elastic_idx_req && !vmm_pool_eligible &&
            !sj_kvarn.enabled() && !is_mla && !v_trans && !other && offload &&
            swa_type == LLAMA_SWA_TYPE_NONE &&
            kv_stream_stage_bytes == 0 && idx_ring_rows == 0 && !k_host_mapped &&
            !is_indexer && !is_tensor_split_mgpu &&
            (name_tag == nullptr || std::strcmp(name_tag, "idx_") != 0) &&
            model.arch != LLM_ARCH_DEEPSEEK4 && model.arch != LLM_ARCH_DEEPSEEK41 &&
            model.arch != LLM_ARCH_MINIMAX_M3 &&
            llama_elastic_plain_kv_enabled_from(
                std::getenv("LLAMA_ELASTIC_KV"), ggml_defaults_legacy(), k_elastic_is_win, kv_size, idx_lend_step);
    if (elastic_idx_req || elastic_plain_req) {
        elastic_idx_step = idx_lend_step;
        elastic_plain_active = elastic_plain_req;
        const bool step_explicit = llama_elastic_kv_step_explicit(
                std::getenv("LLAMA_KV_MOE_LEND_STEP"), std::getenv("LLAMA_ELASTIC_KV_STEP"));
        elastic_idx_boot_target = elastic_plain_req
                ? llama_elastic_kv_boot_pos_from(idx_lend_step, step_explicit, /*kv_lend_active=*/false, kv_size)
                : std::min<uint32_t>(kv_size, idx_lend_step);
    }
    const bool sj_lazy_req = llama_slot_state_lazy_enabled() && sj_kvarn.enabled() && n_stream > 1 &&
            !ctxs_bufs.no_alloc && !other && offload && sj_wush_host.empty() && !k_host_mapped &&
            kv_stream_stage_bytes == 0;
    struct sj_lazy_ctx_entry {
        ggml_backend_dev_t         dev   = nullptr;
        ggml_backend_buffer_type_t ebuft = nullptr;
        ggml_context_ptr           ctx;
    };
    std::map<ggml_backend_dev_t, sj_lazy_ctx_entry> sj_lazy_ctx_map;
    auto sj_lazy_ctx_for_dev = [&](ggml_backend_dev_t dev) -> ggml_context * {
        if (!sj_lazy_req) {
            return nullptr;
        }
        auto * ebuft = llama_vmm_elastic_buft(dev);
        if (ebuft == nullptr) {
            return nullptr;
        }
        auto it = sj_lazy_ctx_map.find(dev);
        if (it != sj_lazy_ctx_map.end()) {
            return it->second.ctx.get();
        }
        const size_t n_tensors = (size_t) n_layer * (2 + 2 * (size_t) n_stream);
        ggml_init_params p = { n_tensors * ggml_tensor_overhead(), nullptr, true };
        ggml_context * lctx = ggml_init(p);
        if (!lctx) {
            throw std::runtime_error("failed to create ggml context for lazy SJ-KVaRN staging");
        }
        sj_lazy_ctx_entry ent;
        ent.dev   = dev;
        ent.ebuft = ebuft;
        ent.ctx.reset(lctx);
        auto [ins, _] = sj_lazy_ctx_map.emplace(dev, std::move(ent));
        return ins->second.ctx.get();
    };

    // Dynamic Tiered KV Cache (--kv-tier auto|on|off / LLAMA_KV_TIER):
    // Resolve per-context mode (avoids Windows DLL env-cache hazards) and, under `auto`,
    // check whether the full requested KV cache already fits cleanly in post-weights VRAM.
    // Stay on standard all-VRAM KV whenever the full requested context fits without needing
    // host spillover or a sub-context GPU KV ceiling.
    bool kv_tier_enabled     = false;
    bool kv_tier_explicit_on = false;
    bool kv_tier_force_on    = false;
    llama_kv_tier_resolve_mode(
            sj_kvarn.kv_tier_mode, std::getenv("LLAMA_KV_TIER"),
            llama_kv_tier_default_enabled(),
            kv_tier_enabled, kv_tier_explicit_on, kv_tier_force_on);
    if (sj_kvarn.kv_tier_mode < 0 && llama_kv_tier_effective_force_on() && kv_tier_enabled) {
        kv_tier_force_on = true;
    }
    bool kv_tier_auto_engage = kv_tier_force_on;
    if (kv_tier_enabled && !kv_tier_force_on && sj_kvarn.enabled() && offload && !other && !sj_kvarn_swa &&
            !sj_kvarn.draft && sj_kvarn.group == 128 && llama_kv_tier_host_mem_available() >= 0) {
        const auto & tc = llama_kv_tier_cfg();
        const uint64_t full_ctx_cells_pre = uint64_t(kv_size) * uint64_t(sj_kvarn_shared_pool ? 1u : n_stream);
        std::map<ggml_backend_dev_t, int64_t> full_kv_per_dev;
        int64_t full_body_bytes = 0; // the part of it that can move to host memory, all cards
        bool    has_sub_ctx_ceiling       = false;
        bool    any_eligible_gpu          = false;
        bool    all_eligible_qsa_eager    = true;
        int64_t eager_qsa_cold_host_bytes = 0;
        const char * clock_env_pre        = std::getenv("GGML_CUDA_QSA_RESIDENT_CLOCK");
        const bool   clock_pre            = !clock_env_pre || std::atoi(clock_env_pre) != 0;
        const uint64_t exact_cells_pre    = uint64_t(sj_kvarn.sink) + std::max(sj_kvarn.tail, sj_kvarn.tail_max);

        for (uint32_t il = 0; il < n_layer; ++il) {
            if (!hparams.has_kv(il) || (filter && !filter(il)) || (share && other && share(il) >= 0)) {
                continue;
            }
            ggml_backend_dev_t body_dev = dev_override ? dev_override : model.dev_layer(il);
            if (!body_dev) {
                continue;
            }
            const uint32_t D = hparams.n_embd_head_k(il);
            const bool edge = sj_kvarn.edge_layers > 0 && (il < sj_kvarn.edge_layers || il + sj_kvarn.edge_layers >= sj_kvarn_n_layers_model);
            const bool noseal = sj_kvarn_noseal &&
                    std::find(sj_kvarn_noseal_il.begin(), sj_kvarn_noseal_il.end(), (int32_t) il) != sj_kvarn_noseal_il.end();
            const uint32_t bits_k    = edge ? sj_kvarn.edge_bits_k : sj_kvarn.bits_k;
            const uint32_t bits_v    = edge ? sj_kvarn.edge_bits_v : sj_kvarn.bits_v;
            const ggml_type btype    = edge ? sj_kvarn.edge_body_type : sj_kvarn.body_type;
            const size_t rb = btype == GGML_TYPE_TURBO4_0
                    ? 2u * sj_kvarn.group * ggml_row_size(GGML_TYPE_TURBO4_0, D)
                    : ggml_sj_kvarn_rec_bytes(D, sj_kvarn.group, bits_k, bits_v);
            const uint32_t full_hkv = hparams.n_head_kv(il);
            uint32_t hkv_local = full_hkv;
            auto it_pre = sjkv_pre_hkv_local.find(il);
            if (it_pre != sjkv_pre_hkv_local.end() && it_pre->second > 0) {
                hkv_local = it_pre->second;
            }
            const size_t k_row_local = ggml_row_size(type_k, int64_t(hkv_local) * int64_t(D));
            const size_t v_row_local = ggml_row_size(type_v, int64_t(hkv_local) * int64_t(D));
            const size_t f16_row_local = size_t(hkv_local) * size_t(D) * sizeof(ggml_fp16_t);
            size_t per_stream_rows = size_t(sj_kvarn.sink + sj_kvarn_cap);
            if (sj_kvarn.sink_type == GGML_TYPE_F16 && k_row_local > 0) {
                per_stream_rows += (size_t(sj_kvarn.sink) * f16_row_local + k_row_local - 1) / k_row_local;
            }
            const size_t ring_rows = per_stream_rows * size_t(n_stream);
            const size_t ring_bytes_local = ring_rows * (k_row_local + v_row_local);
            const size_t body_raw_local = noseal ? 0 : (size_t(sj_kvarn_n_groups) * rb * size_t(hkv_local));
            const size_t body_bytes_local = body_raw_local > 0
                    ? (((body_raw_local + (size_t(2) << 20) - 1) / (size_t(2) << 20)) * (size_t(2) << 20))
                    : 0;

            const size_t n_meta = ggml_backend_meta_dev_n_devs(body_dev);
            const bool is_qsa_layer = hparams.dsv4_compress_ratios[il] > 0;
            const bool scalar44 = (bits_k == 4 && bits_v == 4 && btype == GGML_TYPE_F32);
            const bool is_qsa = scalar44 && hparams.indexer_top_k > 0 && hparams.dsv4_compress_ratios[il] == 4;
            if (!edge && !noseal && D == 256) {
                const bool lowbit = !scalar44 && btype != GGML_TYPE_TURBO4_0 && (bits_k < 4 || bits_v < 4) && (rb % 16 == 0);
                if (is_qsa || (!is_qsa_layer && (scalar44 || lowbit))) {
                    any_eligible_gpu = true;
                    const auto & lc_pre = llama_lsa_cfg();
                    const bool lsa_pre_on = lc_pre.mode != llama_lsa_config::OFF &&
                            lc_pre.layer_enabled((int) il) && llama_kv_lsa_map_layer((int32_t) il) &&
                            lc_pre.resident_mib <= 0.0 && (lc_pre.resident <= 0.0 || lc_pre.resident_auto);
                    if (!is_qsa_layer && lsa_pre_on) {
                        // Generalized Stage 1 auto-attach for LSA GPU layers: Stage 1 uses pure VMM with
                        // 0 MiB pinned host RAM and 0 runtime overhead while context fits in VRAM, and
                        // enables graceful Stage 1 -> Stage 2 -> Stage 3 cutover if VRAM tightens later
                        // (e.g. after SWA KV, drafter, LSA index, or long context growth).
                        has_sub_ctx_ceiling = true;
                    }
                    // GH #237: verify whether every eligible tier layer has a valid eager QSA CLOCK fallback
                    // (matching lines 2195-2262) and sum its exact pinned host master footprint.
                    bool layer_eager_ok = is_qsa && sj_kvarn.resident_cells > 0 &&
                            uint64_t(sj_kvarn.resident_cells) < full_ctx_cells_pre &&
                            ggml_backend_dev_type(body_dev) != GGML_BACKEND_DEVICE_TYPE_CPU &&
                            (clock_pre || n_stream == 1) &&
                            uint64_t(sj_kvarn.resident_cells) >= exact_cells_pre + uint64_t(sj_kvarn.group);
                    if (layer_eager_ok && clock_pre) {
                        const uint64_t res_groups = (uint64_t(sj_kvarn.resident_cells) - exact_cells_pre) / uint64_t(sj_kvarn.group);
                        const uint64_t have_pages = res_groups * uint64_t(sj_kvarn.group / 4);
                        const uint64_t min_pages  = 8 * ((uint64_t(hparams.indexer_top_k) + 3) / 4 + 1);
                        if (sj_kvarn.sink % 4 != 0 || have_pages < min_pages) {
                            layer_eager_ok = false;
                        }
                    }
                    if (layer_eager_ok) {
                        if (n_meta > 0) {
                            for (size_t d = 0; d < n_meta; ++d) {
                                ggml_backend_dev_t sdev = ggml_backend_meta_dev_simple_dev(body_dev, d);
                                if (!sdev || !ggml_backend_reg_get_proc_address(
                                        ggml_backend_dev_backend_reg(sdev), "ggml_backend_cuda_qsa_resident_buffer_type")) {
                                    layer_eager_ok = false;
                                    break;
                                }
                            }
                        } else if (!ggml_backend_reg_get_proc_address(
                                ggml_backend_dev_backend_reg(body_dev), "ggml_backend_cuda_qsa_resident_buffer_type")) {
                            layer_eager_ok = false;
                        }
                    }
                    if (layer_eager_ok) {
                        const bool head_split = (n_meta > 0 && it_pre != sjkv_pre_hkv_local.end() && it_pre->second > 0);
                        const uint64_t sum_card_hkv = (n_meta > 0 && !head_split)
                                ? (uint64_t(full_hkv) * uint64_t(n_meta))
                                : uint64_t(full_hkv);
                        const int64_t layer_cold_b = int64_t(sj_kvarn_n_groups) * int64_t(rb) * int64_t(sum_card_hkv);
                        eager_qsa_cold_host_bytes = (layer_cold_b > INT64_MAX - eager_qsa_cold_host_bytes)
                                ? INT64_MAX : (eager_qsa_cold_host_bytes + layer_cold_b);
                    } else {
                        all_eligible_qsa_eager = false;
                    }
                }
                if (is_qsa && sj_kvarn.resident_cells > 0 && uint64_t(sj_kvarn.resident_cells) < full_ctx_cells_pre) {
                    has_sub_ctx_ceiling = true;
                }
            }

            if (n_meta > 0) {
                for (size_t d = 0; d < n_meta; ++d) {
                    ggml_backend_dev_t sdev = ggml_backend_meta_dev_simple_dev(body_dev, d);
                    if (sdev && ggml_backend_dev_type(sdev) == GGML_BACKEND_DEVICE_TYPE_GPU) {
                        full_kv_per_dev[sdev] += int64_t(body_bytes_local + ring_bytes_local);
                        full_body_bytes += int64_t(body_bytes_local);
                    }
                }
            } else if (ggml_backend_dev_type(body_dev) == GGML_BACKEND_DEVICE_TYPE_GPU) {
                full_kv_per_dev[body_dev] += int64_t(body_bytes_local + ring_bytes_local);
                full_body_bytes += int64_t(body_bytes_local);
            }
        }

        if (any_eligible_gpu && !full_kv_per_dev.empty()) {
            // During no_alloc fit dry runs, model weights have not yet been allocated on GPUs;
            // subtract planned GPU weights from live dfree so auto-engage matches real load!
            std::map<ggml_backend_dev_t, int64_t> unalloc_weights_per_dev;
            if (ctxs_bufs.no_alloc || model.no_alloc()) {
                for (const auto & [wbuft, wbytes] : model.memory_breakdown()) {
                    if (wbytes == 0 || !wbuft || ggml_backend_buft_is_host(wbuft) || llama_buft_is_meta_host(wbuft)) {
                        continue;
                    }
                    ggml_backend_dev_t wdev = ggml_backend_buft_get_device(wbuft);
                    if (!wdev) {
                        continue;
                    }
                    const size_t n_meta = ggml_backend_meta_dev_n_devs(wdev);
                    if (n_meta > 0) {
                        // For Meta buffer types, model.memory_breakdown() already returns the single-card max alloc size!
                        const int64_t card_b = int64_t(wbytes);
                        for (size_t d = 0; d < n_meta; ++d) {
                            ggml_backend_dev_t sdev = ggml_backend_meta_dev_simple_dev(wdev, d);
                            if (sdev && ggml_backend_dev_type(sdev) == GGML_BACKEND_DEVICE_TYPE_GPU) {
                                unalloc_weights_per_dev[sdev] += card_b;
                            }
                        }
                    } else if (ggml_backend_dev_type(wdev) == GGML_BACKEND_DEVICE_TYPE_GPU) {
                        unalloc_weights_per_dev[wdev] += int64_t(wbytes);
                    }
                }
            }

            const char * mmproj_env = std::getenv("LLAMA_MOE_CACHE_AUTO_MMPROJ_MIB");
            const int64_t mmproj_bytes = (mmproj_env && mmproj_env[0])
                    ? int64_t(std::max(0.0, std::atof(mmproj_env)) * 1024.0 * 1024.0) : 0;

            constexpr int64_t MiB = 1ll << 20;
            const char * beside_env = std::getenv("LLAMA_KV_TIER_BESIDE");
            const bool count_beside = !(beside_env && beside_env[0] == '0');
            // host memory once the weights are loaded (a dry run has not loaded them)
            const auto host_avail_after_weights = [&]() -> int64_t {
                int64_t avail = read_host_mem_avail();
                if ((ctxs_bufs.no_alloc || model.no_alloc()) && avail >= 0) {
                    int64_t unalloc_host_w = 0;
                    for (const auto & [wbuft, wbytes] : model.memory_breakdown()) {
                        if (wbytes > 0 && wbuft && (ggml_backend_buft_is_host(wbuft) || llama_buft_is_meta_host(wbuft))) {
                            unalloc_host_w += int64_t(wbytes);
                        }
                    }
                    // Exclude lazy-read PLE n-gram table (mapped on demand from disk, not resident RAM at boot)
                    if (model.per_layer_tok_embd != nullptr) {
                        const int64_t ple_b = int64_t(ggml_nbytes(model.per_layer_tok_embd));
                        unalloc_host_w = std::max<int64_t>(0, unalloc_host_w - ple_b);
                    }
                    avail = std::max<int64_t>(0, avail - unalloc_host_w);
                }
                return avail;
            };
            // the fit asks for cells in host memory: only where they have room there, else it keeps what it had before
            bool fit_short = llama_kv_tier_fit_short();
            if (fit_short && ctxs_bufs.no_alloc && !sj_kvarn.draft) {
                int64_t have = 0;
                fit_short = llama_kv_tier_host_room(full_body_bytes, host_avail_after_weights(), llama_kv_tier_host_pinned_inflight(),
                        resident_host_floor, &have);
                llama_kv_tier_set_host_short(fit_short ? 0 : full_body_bytes, have);
            }
            ggml_backend_dev_t tight_dev = nullptr;
            int64_t tight_kv_bytes = 0, tight_free_bytes = 0, tight_guard_bytes = 0;
            for (const auto & [pdev, kv_b] : full_kv_per_dev) {
                size_t dfree = 0, dtotal = 0;
                ggml_backend_dev_memory(pdev, &dfree, &dtotal);
                if (dtotal == 0) {
                    continue;
                }
                const int64_t w_sub = unalloc_weights_per_dev.count(pdev) ? unalloc_weights_per_dev[pdev] : 0;
                int64_t beside = 0;
                for (const auto & [bdev, bytes] : sj_kvarn.beside) {
                    bool on_card = count_beside && bdev == pdev;
                    for (size_t d = 0; count_beside && d < ggml_backend_meta_dev_n_devs(bdev); ++d) {
                        on_card = on_card || ggml_backend_meta_dev_simple_dev(bdev, d) == pdev;
                    }
                    beside += on_card ? int64_t(bytes) : 0;
                }
                const int64_t free_after_w = std::max<int64_t>(0, int64_t(dfree) - w_sub - beside);
                int64_t hard_res = tc.reserve_mib << 20;
                if (int64_t(dtotal) >= 20480ll * MiB && int64_t(dtotal) <= 26624ll * MiB) {
                    hard_res = std::max<int64_t>(hard_res, std::max<int64_t>(0, int64_t(dtotal) - 23552ll * MiB));
                } else {
                    hard_res = std::max<int64_t>(hard_res, tc.headless ? (500ll * MiB) : (1024ll * MiB));
                }
                const int64_t base_slack = sj_kvarn.draft
                        ? (128ll * MiB)
                        : ((int64_t(dtotal) >= 16384ll * MiB) ? (1024ll * MiB) : (768ll * MiB));
                // the fixed 2 GiB hold a measured compute buffer (and drafter) of up to 1.5 GiB; a larger one keeps 512 MiB beside it
                // (not for the cache of a drafter: by then both are in place)
                const int64_t compute_min = count_beside && !sj_kvarn.draft && !ctxs_bufs.no_alloc && llama_kv_tier_compute() > 0 ? int64_t(llama_kv_tier_compute()) + 512ll*MiB : 0;
                const int64_t compute_slack = std::max(base_slack, compute_min - hard_res) + (sj_kvarn.draft ? 0ll : mmproj_bytes);
                if (llama_kv_tier_auto_needs_tier(kv_b, free_after_w, hard_res, compute_slack, has_sub_ctx_ceiling, fit_short)) {
                    kv_tier_auto_engage = true;
                    tight_dev = pdev;
                    tight_kv_bytes = kv_b;
                    tight_free_bytes = free_after_w;
                    tight_guard_bytes = hard_res + compute_slack;
                    break;
                }
                if (!tight_dev || (kv_b + hard_res + compute_slack - free_after_w) > (tight_kv_bytes + tight_guard_bytes - tight_free_bytes)) {
                    tight_dev = pdev;
                    tight_kv_bytes = kv_b;
                    tight_free_bytes = free_after_w;
                    tight_guard_bytes = hard_res + compute_slack;
                }
            }
            bool    kv_tier_auto_eager_qsa   = false;
            int64_t eager_host_avail_checked = -1;
            if (kv_tier_auto_engage && all_eligible_qsa_eager && has_sub_ctx_ceiling && eager_qsa_cold_host_bytes > 0) {
                const int64_t host_avail_pre = host_avail_after_weights();
                if (llama_kv_tier_auto_prefer_eager_qsa(
                        eager_qsa_cold_host_bytes, host_avail_pre, llama_kv_tier_host_pinned_inflight(),
                        resident_host_floor, /*eager_qsa_fallback_ok=*/true)) {
                    kv_tier_auto_engage      = false;
                    kv_tier_auto_eager_qsa   = true;
                    eager_host_avail_checked = host_avail_pre;
                }
            }
            if (!ctxs_bufs.no_alloc && tight_dev != nullptr) {
                if (kv_tier_auto_engage) {
                    LLAMA_LOG_INFO("%s: [KV-TIER] auto-engaged on %s (%s: full KV %.1f MiB + reserve/compute %.1f MiB vs %.1f MiB free)\n",
                            __func__, ggml_backend_dev_name(tight_dev),
                            has_sub_ctx_ceiling ? "sub-context GPU KV ceiling" : fit_short ? "no room for all of it in the memory fit" : "requested context exceeds VRAM",
                            double(tight_kv_bytes) / (1024.0 * 1024.0),
                            double(tight_guard_bytes) / (1024.0 * 1024.0),
                            double(tight_free_bytes) / (1024.0 * 1024.0));
                } else if (kv_tier_auto_eager_qsa) {
                    const int64_t drift_b = llama_kv_tier_auto_defer_drift_margin_bytes(eager_qsa_cold_host_bytes);
                    const int64_t surplus_b = std::max<int64_t>(0,
                            eager_host_avail_checked - eager_qsa_cold_host_bytes - resident_host_floor);
                    LLAMA_LOG_WARN("%s: [KV-TIER] auto-declined on %s: host RAM headroom after cold tier "
                            "(avail %.0f MiB - cold %.0f MiB - floor %.0f MiB = %.0f MiB < %.0f MiB drift margin) "
                            "is too tight for deferred Stage 2; committing eager QSA CLOCK pinned body at boot "
                            "(use --kv-tier on to force deferred tiering)\n",
                            __func__, ggml_backend_dev_name(tight_dev),
                            double(eager_host_avail_checked) / (1024.0 * 1024.0),
                            double(eager_qsa_cold_host_bytes) / (1024.0 * 1024.0),
                            double(resident_host_floor) / (1024.0 * 1024.0),
                            double(surplus_b) / (1024.0 * 1024.0),
                            double(drift_b) / (1024.0 * 1024.0));
                } else {
                    LLAMA_LOG_INFO("%s: [KV-TIER] inactive (--kv-tier auto): full requested KV (%.1f MiB + %.1f MiB reserve/compute) fits in %.1f MiB free on %s; using standard all-VRAM KV\n",
                            __func__,
                            double(tight_kv_bytes) / (1024.0 * 1024.0),
                            double(tight_guard_bytes) / (1024.0 * 1024.0),
                            double(tight_free_bytes) / (1024.0 * 1024.0),
                            ggml_backend_dev_name(tight_dev));
                }
            }
        }
    }

    for (uint32_t il = 0; il < n_layer; il++) {
        if (!hparams.has_kv(il)) {
            LLAMA_LOG_DEBUG("%s: layer %3d: does not have KV cache\n", __func__, il);
            continue;
        }

        if (filter && !filter(il)) {
            LLAMA_LOG_DEBUG("%s: layer %3d: filtered\n", __func__, il);
            continue;
        }

        if (reuse && reuse(il) >= 0 && llama_cal_single_kv_layer_current() >= 0) {
            LLAMA_LOG_DEBUG("%s: layer %3d: reuses layer %d (no alloc)\n", __func__, il, reuse(il));
            continue;
        }

        if (share && other) {
            const int32_t il_share = share(il);

            if (il_share >= 0) {
                const auto & layer_share = other->layers[other->map_layer_ids[il_share]];

                ggml_backend_dev_t dst_dev = offload ? (dev_override ? dev_override : model.dev_layer(il)) : nullptr;
                ggml_backend_dev_t src_dev = (layer_share.k && layer_share.k->buffer)
                        ? ggml_backend_buft_get_device(ggml_backend_buffer_get_type(layer_share.k->buffer))
                        : nullptr;
                if (other->has_sj_kvarn_mixed_split()) {
                    throw std::runtime_error("LLAMA_TSPLIT_SJKV_HEADS: shared-KV drafter is not supported over a mixed-split "
                            "SJ-KVaRN cache; set LLAMA_TSPLIT_SJKV_HEADS=0 to run replicated");
                }
                if (layer_share.sj_kvarn_hkv_local != 0 &&
                        src_dev != nullptr && ggml_backend_dev_type(src_dev) == GGML_BACKEND_DEVICE_TYPE_META &&
                        (dst_dev == nullptr || ggml_backend_dev_type(dst_dev) != GGML_BACKEND_DEVICE_TYPE_META)) {
                    throw std::runtime_error("LLAMA_TSPLIT_SJKV_HEADS: shared-KV drafter must stay on the -sm tensor Meta device "
                            "(unset GGML_TS_DRAFT_ONE_CARD / --device-draft, or set LLAMA_TSPLIT_SJKV_HEADS=0)");
                }
                const bool need_meta_mirror = (llama_ts_draft_one_card_env() || dev_override != nullptr) &&
                        src_dev != nullptr &&
                        ggml_backend_dev_type(src_dev) == GGML_BACKEND_DEVICE_TYPE_META &&
                        dst_dev != nullptr &&
                        ggml_backend_dev_type(dst_dev) != GGML_BACKEND_DEVICE_TYPE_META &&
                        layer_share.body == nullptr &&
                        layer_share.k_scale == nullptr &&
                        layer_share.v_scale == nullptr &&
                        // no mirror without flash attention (a transposed V would be copied whole every round)
                        // or over a streamed target KV (rows move outside apply_ubatch): keep the Meta read
                        !other->v_trans &&
                        other->kv_stream_runtime.runtime == nullptr;

                if (need_meta_mirror) {
                    auto mit = shared_mirrored_layers.find(il_share);
                    if (mit != shared_mirrored_layers.end()) {
                        map_layer_ids[il] = layers.size();
                        layers.push_back(mit->second);
                        layers.back().il = il;
                        continue;
                    }

                    // if the parent layer is already MIRRORED on Meta, alias this card's copy with 0 extra VRAM
                    ggml_tensor * alias_k = nullptr;
                    ggml_tensor * alias_v = nullptr;
                    if (!no_alloc) {
                        const size_t n_sub = ggml_backend_meta_device_n_devs(src_dev);
                        for (size_t j = 0; j < n_sub; ++j) {
                            if (ggml_backend_meta_device_simple_dev(src_dev, j) == dst_dev) {
                                alias_k = ggml_backend_meta_buffer_get_simple_tensor(layer_share.k, j, /*mirrored_only =*/ true);
                                alias_v = layer_share.v
                                        ? ggml_backend_meta_buffer_get_simple_tensor(layer_share.v, j, /*mirrored_only =*/ true)
                                        : nullptr;
                                if (layer_share.v && !alias_v) {
                                    alias_k = nullptr;
                                }
                                break;
                            }
                        }
                    }

                    if (alias_k != nullptr) {
                        kv_layer layer_alias = layer_share;
                        layer_alias.il = il;
                        layer_alias.k = alias_k;
                        layer_alias.v = alias_v;
                        layer_alias.k_stream.clear();
                        layer_alias.v_stream.clear();
                        layer_alias.k_rot = nullptr;
                        layer_alias.v_rot = nullptr;
                        layer_alias.shared = true;
                        shared_mirrored_layers[il_share] = layer_alias;
                        map_layer_ids[il] = layers.size();
                        layers.push_back(layer_alias);
                        continue;
                    }

                    // parent shared KV layer is split across Meta devices: allocate one local mirror on dst_dev
                    // (deduplicated per il_share) and sync only dirty rows before draft compute
                    ggml_backend_buffer_type_t dst_buft = ggml_backend_dev_buffer_type(dst_dev);
                    ggml_context * mctx = ctx_for_buft(dst_buft);
                    if (!mctx) {
                        throw std::runtime_error("failed to create ggml context for mirrored shared KV cache");
                    }

                    ggml_tensor * dst_k = ggml_new_tensor_3d(mctx, layer_share.k->type,
                            layer_share.k->ne[0], layer_share.k->ne[1], layer_share.k->ne[2]);
                    ggml_format_name(dst_k, "cache_%sk_l%d_mirror", name_tag, il_share);

                    ggml_tensor * dst_v = layer_share.v
                            ? ggml_new_tensor_3d(mctx, layer_share.v->type,
                                    layer_share.v->ne[0], layer_share.v->ne[1], layer_share.v->ne[2])
                            : nullptr;
                    if (dst_v) {
                        ggml_format_name(dst_v, "cache_%sv_l%d_mirror", name_tag, il_share);
                    }

                    std::vector<ggml_tensor *> k_stream;
                    std::vector<ggml_tensor *> v_stream;
                    const uint32_t ns = (uint32_t) dst_k->ne[2];
                    for (uint32_t s = 0; s < ns; ++s) {
                        k_stream.push_back(ggml_view_2d(mctx, dst_k, dst_k->ne[0], dst_k->ne[1], dst_k->nb[1], s*dst_k->nb[2]));
                        v_stream.push_back(dst_v ? ggml_view_2d(mctx, dst_v, dst_v->ne[0], dst_v->ne[1], dst_v->nb[1], s*dst_v->nb[2]) : nullptr);
                    }

                    kv_layer layer_mirror = layer_share;
                    layer_mirror.il = il;
                    layer_mirror.k = dst_k;
                    layer_mirror.v = dst_v;
                    layer_mirror.k_stream = std::move(k_stream);
                    layer_mirror.v_stream = std::move(v_stream);
                    layer_mirror.k_rot = nullptr;
                    layer_mirror.v_rot = nullptr;
                    layer_mirror.shared = false;

                    shared_kv_mirrors.push_back({ layer_share.k, layer_share.v, dst_k, dst_v, (uint32_t) il_share });
                    shared_kv_mirror_bytes += ggml_nbytes(dst_k) + (dst_v ? ggml_nbytes(dst_v) : 0);
                    shared_mirrored_layers[il_share] = layer_mirror;

                    map_layer_ids[il] = layers.size();
                    layers.push_back(layer_mirror);
                    continue;
                }

                if (src_dev != nullptr && ggml_backend_dev_type(src_dev) == GGML_BACKEND_DEVICE_TYPE_META &&
                        (dst_dev == nullptr || ggml_backend_dev_type(dst_dev) != GGML_BACKEND_DEVICE_TYPE_META)) {
                    shared_meta_unmirrored = true; // not mirrored (flag off, body/scales, ...): reads the Meta tensor
                }

                LLAMA_LOG_WARN("%s: layer %3d: sharing with layer %d. k = %p, v = %p\n", __func__, il, il_share,
                        layer_share.k->data, layer_share.v->data);

                map_layer_ids[il] = layers.size();

                layers.push_back(layer_share);
                layers.back().il = il;
                layers.back().shared = true;

                continue;
            }
        }

        if (n_embd_head_k_all == 0) {
            n_embd_head_k_all = (int32_t) hparams.n_embd_head_k(il);
        } else if (n_embd_head_k_all > 0 && n_embd_head_k_all != (int32_t) hparams.n_embd_head_k(il)) {
            n_embd_head_k_all = -1;
        }

        // MLA caches V in latent (compressed) form — n_embd_head_v is not the
        // head dimension of the stored values, so V-head-dim tracking and the
        // LLAMA_ATTN_ROT_V_OVERRIDE V-rotation path (which depends on
        // n_embd_head_v_all) are intentionally skipped. V-rotation on MLA latent
        // KV is numerically invalid.
        if (!is_mla) {
            if (n_embd_head_v_all == 0) {
                n_embd_head_v_all = (int32_t) hparams.n_embd_head_v(il);
            } else if (n_embd_head_v_all > 0 && n_embd_head_v_all != (int32_t) hparams.n_embd_head_v(il)) {
                n_embd_head_v_all = -1;
            }
        }

        // [TAG_V_CACHE_VARIABLE]
        const uint32_t n_embd_k_gqa =            hparams.n_embd_k_gqa(il);
        const uint32_t n_embd_v_gqa = !v_trans ? hparams.n_embd_v_gqa(il) : hparams.n_embd_v_gqa_max();

        const char * dev_name = "CPU";

        ggml_backend_buffer_type_t buft = ggml_backend_cpu_buffer_type();

        if (offload) {
            auto * dev = dev_override ? dev_override : model.dev_layer(il);
            buft = ggml_backend_dev_buffer_type(dev);

            dev_name = ggml_backend_dev_name(dev);

            if (k_host_mapped) {
                // the device reads and writes rows in place; a device without mapping keeps them in plain host memory.
                // Under -sm tensor (meta device), wrap each simple device's mapped pinned host buffer type into a
                // meta buffer type so raw writes and fused QSA pool updates stay on-device with zero CPU-GPU splits.
                // Kill switch: LLAMA_QSA_RAW_META=0 restores plain host CPU fallback on meta devices.
                using mapped_type_fn = ggml_backend_buffer_type_t (*)(ggml_backend_dev_t);
                ggml_backend_buffer_type_t mapped = nullptr;
                const size_t n_meta_devs = ggml_backend_meta_dev_n_devs(dev);
                const char * e_meta_raw  = std::getenv("LLAMA_QSA_RAW_META");
                const bool allow_meta_raw = (e_meta_raw == nullptr || std::atoi(e_meta_raw) != 0);
                if (n_meta_devs > 0 && allow_meta_raw) {
                    std::vector<ggml_backend_buffer_type_t> simple_bufts;
                    simple_bufts.reserve(n_meta_devs);
                    bool ok = true;
                    for (size_t d = 0; d < n_meta_devs; ++d) {
                        ggml_backend_dev_t sdev = ggml_backend_meta_dev_simple_dev(dev, d);
                        auto * s_get = sdev ? reinterpret_cast<mapped_type_fn>(ggml_backend_reg_get_proc_address(
                            ggml_backend_dev_backend_reg(sdev), "ggml_backend_cuda_qsa_raw_host_buffer_type")) : nullptr;
                        ggml_backend_buffer_type_t sbuft = s_get ? s_get(sdev) : nullptr;
                        if (!sbuft) {
                            ok = false;
                            break;
                        }
                        simple_bufts.push_back(sbuft);
                    }
                    if (ok) {
                        mapped = ggml_backend_meta_buffer_type_from_simple(dev, simple_bufts.data(), n_meta_devs);
                    }
                } else if (n_meta_devs == 0) {
                    auto * get_type = reinterpret_cast<mapped_type_fn>(ggml_backend_reg_get_proc_address(
                        ggml_backend_dev_backend_reg(dev), "ggml_backend_cuda_qsa_raw_host_buffer_type"));
                    mapped = get_type ? get_type(dev) : nullptr;
                }
                buft = mapped ? mapped : ggml_backend_cpu_buffer_type();
                dev_name = ggml_backend_buft_name(buft);
            }

            if (kv_stream_stage_bytes != 0 && !no_alloc) {
                if (kv_stream_dev != nullptr && kv_stream_dev != dev) {
                    throw std::runtime_error("block KV streaming requires every attention layer on one CUDA device");
                }

                if (kv_stream_runtime.runtime == nullptr) {
                    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
                    using type_pair_supported_fn_t = bool (*)(ggml_type, ggml_type);
                    using page_bytes_fn_t = bool (*)(
                        ggml_type, ggml_type, uint32_t, uint32_t, uint32_t, uint32_t, size_t *);
                    using runtime_new_fn_t = void * (*)(
                        ggml_backend_dev_t, size_t, size_t, size_t, uint32_t);
                    using arena_runtime_new_fn_t = void * (*)(
                        ggml_backend_dev_t, void *, size_t, size_t,
                        size_t, size_t, uint32_t);
                    using runtime_free_fn_t = void (*)(void *);
                    using buffer_type_fn_t = ggml_backend_buffer_type_t (*)(void *);
                    using feedback_fn_t = kv_stream_runtime_owner::feedback_fn_t;
                    using span_feedback_fn_t = kv_stream_runtime_owner::span_feedback_fn_t;
                    using reconfigure_fn_t = kv_stream_runtime_owner::reconfigure_fn_t;
                    using repartition_fn_t = kv_stream_runtime_owner::repartition_fn_t;
                    using decode_layout_fn_t = kv_stream_runtime_owner::decode_layout_fn_t;
                    using mark_dirty_rows_fn_t = kv_stream_runtime_owner::mark_dirty_rows_fn_t;

                    auto * type_pair_supported_fn = (type_pair_supported_fn_t) ggml_backend_reg_get_proc_address(
                        reg, "ggml_backend_cuda_kv_stream_type_pair_supported");
                    auto * type_pair_direct_fn = (type_pair_supported_fn_t) ggml_backend_reg_get_proc_address(
                        reg, "ggml_backend_cuda_kv_stream_type_pair_direct");
                    auto * page_bytes_fn = (page_bytes_fn_t) ggml_backend_reg_get_proc_address(
                        reg, "ggml_backend_cuda_kv_stream_page_bytes");
                    auto * workspace_bytes_fn = (page_bytes_fn_t) ggml_backend_reg_get_proc_address(
                        reg, "ggml_backend_cuda_kv_stream_workspace_bytes");
                    auto * runtime_new_fn = (runtime_new_fn_t) ggml_backend_reg_get_proc_address(
                        reg, "ggml_backend_cuda_kv_stream_runtime_new_for_device");
                    auto * arena_runtime_new_fn = (arena_runtime_new_fn_t) ggml_backend_reg_get_proc_address(
                        reg, "ggml_backend_cuda_kv_stream_runtime_new_for_device_in_phase_arena");
                    auto * runtime_free_fn = (runtime_free_fn_t) ggml_backend_reg_get_proc_address(
                        reg, "ggml_backend_cuda_kv_stream_runtime_free");
                    auto * buffer_type_fn = (buffer_type_fn_t) ggml_backend_reg_get_proc_address(
                        reg, "ggml_backend_cuda_kv_stream_buffer_type");
                    auto * feedback_fn = (feedback_fn_t) ggml_backend_reg_get_proc_address(
                        reg, "ggml_backend_cuda_kv_stream_feedback");
                    auto * span_feedback_fn = (span_feedback_fn_t) ggml_backend_reg_get_proc_address(
                        reg, "ggml_backend_cuda_kv_stream_observe_decode_latency");
                    auto * reconfigure_fn = (reconfigure_fn_t) ggml_backend_reg_get_proc_address(
                        reg, "ggml_backend_cuda_kv_stream_reconfigure");
                    auto * repartition_fn = (repartition_fn_t) ggml_backend_reg_get_proc_address(
                        reg, "ggml_backend_cuda_kv_stream_repartition");
                    auto * decode_layout_fn = (decode_layout_fn_t) ggml_backend_reg_get_proc_address(
                        reg, "ggml_backend_cuda_kv_stream_set_decode_layout");
                    auto * mark_dirty_rows_fn = (mark_dirty_rows_fn_t) ggml_backend_reg_get_proc_address(
                        reg, "ggml_backend_cuda_kv_stream_mark_dirty_rows");
                    auto * resize_pool_fn = (kv_stream_runtime_owner::resize_pool_fn_t)
                        ggml_backend_reg_get_proc_address(
                            reg, "ggml_backend_cuda_kv_stream_resize_pool");

                    if (type_pair_supported_fn == nullptr || page_bytes_fn == nullptr ||
                            workspace_bytes_fn == nullptr || runtime_new_fn == nullptr ||
                            (kv_stream_phase_arena != nullptr && arena_runtime_new_fn == nullptr) ||
                            runtime_free_fn == nullptr ||
                            buffer_type_fn == nullptr || feedback_fn == nullptr ||
                            span_feedback_fn == nullptr ||
                            repartition_fn == nullptr || decode_layout_fn == nullptr ||
                            reconfigure_fn == nullptr ||
                            mark_dirty_rows_fn == nullptr ||
                            resize_pool_fn == nullptr) {
                        throw std::runtime_error("block KV streaming requires the CUDA backend");
                    }

                    if (!type_pair_supported_fn(type_k, type_v)) {
                        throw std::runtime_error(
                            "block KV streaming does not support K " + std::string(ggml_type_name(type_k)) +
                            " and V " + ggml_type_name(type_v));
                    }

                    // The F16 fallback dequantizes every streamed page on every ubatch, so its
                    // cost grows with context rather than being a fixed factor: measured 8x
                    // slower prefill than direct attention at 40K tokens on one RTX 5090. It is
                    // selected silently by a build without GGML_CUDA_FA_ALL_QUANTS, which is the
                    // default, so say so once instead of letting it look like the feature itself
                    // is this slow.
                    if (type_pair_direct_fn != nullptr && !type_pair_direct_fn(type_k, type_v) &&
                            !kv_stream_fallback_warned) {
                        kv_stream_fallback_warned = true;
                        LLAMA_LOG_WARN(
                            "%s: block KV streaming: K %s / V %s has no native streamed attention "
                            "kernel in this build, falling back to F16 dequantization per page. "
                            "Rebuild with -DGGML_CUDA_FA_ALL_QUANTS=ON for full prefill speed "
                            "(see docs/kv-stream.md).\n",
                            __func__, ggml_type_name(type_k), ggml_type_name(type_v));
                    }

                    size_t page_bytes = 0;
                    if (!page_bytes_fn(
                            type_k, type_v,
                            hparams.n_embd_head_k(il), hparams.n_embd_head_v(il), hparams.n_head_kv(il),
                            256, &page_bytes)) {
                        throw std::runtime_error("invalid block KV streaming page geometry");
                    }
                    size_t conversion_bytes = 0;
                    if (!workspace_bytes_fn(
                            type_k, type_v,
                            hparams.n_embd_head_k(il), hparams.n_embd_head_v(il), hparams.n_head_kv(il),
                            256, &conversion_bytes)) {
                        throw std::runtime_error("invalid block KV streaming conversion workspace geometry");
                    }
                    kv_stream_runtime.runtime = kv_stream_phase_arena == nullptr ?
                        runtime_new_fn(
                            dev, kv_stream_stage_bytes, page_bytes,
                            conversion_bytes, kv_stream_layer_count) :
                        arena_runtime_new_fn(
                            dev, kv_stream_phase_arena,
                            kv_stream_stage_bytes, kv_stream_maximum_pool_bytes,
                            page_bytes, conversion_bytes, kv_stream_layer_count);
                    kv_stream_runtime.free_fn = runtime_free_fn;
                    kv_stream_runtime.feedback_fn = feedback_fn;
                    kv_stream_runtime.span_feedback_fn = span_feedback_fn;
                    kv_stream_runtime.repartition_fn = repartition_fn;
                    kv_stream_runtime.reconfigure_fn = reconfigure_fn;
                    kv_stream_runtime.decode_layout_fn = decode_layout_fn;
                    kv_stream_runtime.mark_dirty_rows_fn = mark_dirty_rows_fn;
                    kv_stream_runtime.resize_pool_fn = resize_pool_fn;
                    kv_stream_runtime.layer_count = kv_stream_layer_count;
                    if (kv_stream_runtime.runtime == nullptr) {
                        throw std::runtime_error("failed to create CUDA block KV streaming runtime");
                    }

                    kv_stream_buft = buffer_type_fn(kv_stream_runtime.runtime);
                    if (kv_stream_buft == nullptr) {
                        throw std::runtime_error("failed to obtain CUDA block KV streaming buffer type");
                    }
                    kv_stream_dev = dev;
                }

                buft = kv_stream_buft;
                dev_name = ggml_backend_buft_name(buft);
            }
        }

        ggml_backend_buffer_type_t cow_buft = nullptr;
        const char * cow = std::getenv("LLAMA_Q4_KV_COW");
        if (cow && std::atoi(cow) != 0 && (idx_ring_rows > 0 ||
                (sj_kvarn.enabled() && !is_mla && !sj_kvarn_swa && sj_kvarn.transform.empty() &&
                 type_k == GGML_TYPE_TQ6_0 && type_v == GGML_TYPE_TQ6_0 &&
                 llama_sj_kvarn_fused_rot_switch())) && n_stream > 1 &&
                !v_trans && !other && !ggml_backend_buft_is_host(buft) && model.devices.size() == 1 &&
                model.graph_family() == LLM_ARCH_QWEN4EXP && buft == ggml_backend_dev_buffer_type(model.devices.front().dev)) {
            auto * dev = ggml_backend_buft_get_device(buft);
            auto * reg = ggml_backend_dev_backend_reg(dev);
            using buffer_type_fn = ggml_backend_buffer_type_t (*)(ggml_backend_dev_t);
            auto * get_type = reinterpret_cast<buffer_type_fn>(ggml_backend_reg_get_proc_address(
                    reg, "ggml_backend_cuda_cow_buffer_type"));
            if (auto * elastic_type = get_type ? get_type(dev) : nullptr) {
                buft = elastic_type;
                cow_buft = elastic_type;
                cow_alias = reinterpret_cast<cow_alias_fn>(ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_elastic_alias"));
                cow_detach = reinterpret_cast<cow_detach_fn>(ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_elastic_detach"));
                cow_page = reinterpret_cast<cow_page_fn>(ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_elastic_page"));
                if (!cow_alias || !cow_detach || !cow_page) {
                    throw std::runtime_error("CUDA KV CoW backend operations are unavailable");
                }
            }
        }

        LLAMA_LOG_DEBUG("%s: layer %3d: dev = %s\n", __func__, il, dev_name);
        if (ggml_backend_buft_is_host(buft)) {
            kq_mask_defer_ok = false;   // a host-side attention reads the mask directly: no input copy would fill it
        }

        ggml_context * ctx = ctx_for_buft(buft);
        if (!ctx) {
            throw std::runtime_error("failed to create ggml context for kv cache");
        }

        // TurboQuant zero-padding: for models with non-128-aligned head_dim (e.g. DeepSeek
        // head_dim_k=192), pad each head to the next multiple of 128. The padded zeros don't
        // affect dot products since WHT preserves inner products:
        //   <WHT(Q_padded), WHT(K_padded)> = <Q_padded, K_padded> = <Q, K> + <0, 0> = <Q, K>
        const uint32_t n_embd_head_k = hparams.n_embd_head_k(il);


        const bool has_k = true;
        const bool has_v = !is_mla;

        // Layer-adaptive: use higher precision for quality-sensitive layers.
        // See kv_adaptive_mode above for the mode legend and env var.
        // SJ-KVaRN: every layer keeps the staging type; the sealed body carries the per-tier bits instead.
        const ggml_type layer_type_k = sj_kvarn.enabled() ? type_k : llama_kv_cache_turbo_layer_adaptive_type_k(
                kv_adaptive_mode, type_k, type_v, il, hparams.n_layer());
        const ggml_type layer_type_v = sj_kvarn.enabled() ? type_v : llama_kv_cache_turbo_layer_adaptive_type_v(
                kv_adaptive_mode, type_k, type_v, il, hparams.n_layer());
        if (il == 0 && !sj_kvarn.enabled()) {
            const bool v_is_turbo = (type_v == GGML_TYPE_TURBO3_0 || type_v == GGML_TYPE_TURBO4_0 || type_v == GGML_TYPE_TURBO2_0 || type_v == GGML_TYPE_TQ6_0 || type_v == GGML_TYPE_TQ5_0);
            if (v_is_turbo && hparams.n_layer() >= 8) {
                switch (kv_adaptive_mode) {
                    case 5: LLAMA_LOG_INFO("llama_kv_cache: Boundary V mode 5: first2+last2 V=turbo4, rest V=turbo2\n"); break;
                    case 6: LLAMA_LOG_INFO("llama_kv_cache: V-only LA mode 6: last8 V=turbo4, rest V=turbo2\n"); break;
                    case 7: LLAMA_LOG_INFO("llama_kv_cache: Boundary V mode 7: first2+last2 V=q8_0, rest V=turbo2\n"); break;
                }
            }
        }
        // For turbo types, pad K head_dim to next multiple of 128 for full WHT groups
        uint32_t n_embd_k_gqa_eff = n_embd_k_gqa;
        const bool k_is_turbo = (layer_type_k == GGML_TYPE_TURBO3_0 || layer_type_k == GGML_TYPE_TURBO4_0 || layer_type_k == GGML_TYPE_TURBO2_0 || layer_type_k == GGML_TYPE_TQ6_0 || layer_type_k == GGML_TYPE_TQ5_0);
        if (k_is_turbo && n_embd_head_k % 128 != 0) {
            const uint32_t padded_head_k = ((n_embd_head_k + 127) / 128) * 128;
            const uint32_t n_head_kv = n_embd_k_gqa / n_embd_head_k;
            n_embd_k_gqa_eff = n_head_kv * padded_head_k;
            if (il == 0) {
                LLAMA_LOG_INFO("%s: turbo zero-padding K head_dim %u -> %u (cache %u -> %u)\n",
                               __func__, n_embd_head_k, padded_head_k, n_embd_k_gqa, n_embd_k_gqa_eff);
            }
        }

        // For turbo types, pad V head_dim to next multiple of 128 if needed
        const uint32_t n_embd_head_v = hparams.n_embd_head_v(il);
        uint32_t n_embd_v_gqa_eff = n_embd_v_gqa;
        const bool v_is_turbo = (layer_type_v == GGML_TYPE_TURBO3_0 || layer_type_v == GGML_TYPE_TURBO4_0 || layer_type_v == GGML_TYPE_TURBO2_0 || layer_type_v == GGML_TYPE_TQ6_0 || layer_type_v == GGML_TYPE_TQ5_0);
        if (v_is_turbo && !is_mla && n_embd_head_v % 128 != 0) {
            const uint32_t padded_head_v = ((n_embd_head_v + 127) / 128) * 128;
            const uint32_t n_head_kv = n_embd_v_gqa / n_embd_head_v;
            n_embd_v_gqa_eff = n_head_kv * padded_head_v;
            if (il == 0) {
                LLAMA_LOG_INFO("%s: turbo zero-padding V head_dim %u -> %u (cache %u -> %u)\n",
                               __func__, n_embd_head_v, padded_head_v, n_embd_v_gqa, n_embd_v_gqa_eff);
            }
        }

        // LLAMA_TSPLIT_SJKV_HEADS / LLAMA_TSPLIT_MTP_SJKV_HEADS (-sm tensor): per-layer local KV head count from the pre-scan above (0 = replicated).
        uint32_t sjkv_hkv_local = 0;
        if (sj_kvarn.enabled() && sj_kvarn_hkv_local != 0 && model.split_mode() == LLAMA_SPLIT_MODE_TENSOR &&
                (sjkv_is_mtp_draft ? il >= hparams.n_layer() : (!sj_kvarn.draft && il < hparams.n_layer())) &&
                model.get_split_state_ud.n_devices > 1) {
            auto it_pre = sjkv_pre_hkv_local.find(il);
            if (it_pre != sjkv_pre_hkv_local.end()) {
                const size_t n_dev = model.get_split_state_ud.n_devices;
                const bool kv_on_meta = ggml_backend_meta_device_n_devs(ggml_backend_buft_get_device(buft)) == n_dev;
                if (!kv_on_meta) {
                    throw std::runtime_error(format("%s: layer %u attention is head-split but its KV cache is not on "
                            "the -sm tensor device (--no-kv-offload, a KV buffer override or KV streaming); set %s=0",
                            sjkv_flag_name, il, sjkv_flag_name));
                }
                sjkv_hkv_local = it_pre->second;
            }
        }
        if (sj_kvarn.enabled()) {
            n_sjkv_split  += sjkv_hkv_local ? 1 : 0;
            n_sjkv_layers += 1;
        }

        // SJ-KVaRN: the K/V tensors hold only the unsealed rows (sink + ring); the body is a separate record pool
        // Rolling indexer ring (QWG-IDXRING): K tensor holds idx_ring_rows raw F16 rows per stream while logical v_cells stays kv_size.
        uint32_t kv_rows = sj_kvarn.enabled() ? sj_kvarn.sink + sj_kvarn_cap : (idx_ring_rows > 0 ? idx_ring_rows : kv_size);
        if (sj_kvarn.enabled() && sj_kvarn.sink_type == GGML_TYPE_F16) {
            const size_t sink_bytes = (size_t) sj_kvarn.sink*n_embd_k_gqa_eff*sizeof(ggml_fp16_t);
            const size_t row_bytes = ggml_row_size(layer_type_k, n_embd_k_gqa_eff);
            GGML_ASSERT(layer_type_k == layer_type_v && n_embd_k_gqa_eff == n_embd_v_gqa_eff);
            kv_rows += (sink_bytes + row_bytes - 1)/row_bytes;
        }
        if (sj_kvarn.enabled() && n_stream > 1) {
            // multi-stream FA views stream s at s*kv_rows*row_bytes and the MMA tile loads are 16-byte:
            // pad the rows per stream so the stream stride is 256-byte aligned (an odd row count with
            // n_head_kv*196-byte tq6_0 rows gave 8 mod 16 -> misaligned global read, Xid 13).
            // Single-stream caches keep the release layout (state and identity unchanged).
            const size_t row_bytes = ggml_row_size(layer_type_k, n_embd_k_gqa_eff);
            // LLAMA_TSPLIT_SJKV_HEADS: align every layer's stream stride for both full and split-head devices so kv_rows
            // stays constant across split and replicated layers in a mixed-split cache
            const size_t row_bytes_dev = sj_kvarn_hkv_local ? ggml_row_size(layer_type_k, (int64_t) sj_kvarn_hkv_local*hparams.n_embd_head_k(il)) : row_bytes;
            while (((size_t) kv_rows*row_bytes) % 256 != 0 || ((size_t) kv_rows*row_bytes_dev) % 256 != 0) {
                kv_rows++;
            }
        }
        if (sj_kvarn.enabled()) {
            GGML_ASSERT((sj_kvarn_kv_rows == 0 || sj_kvarn_kv_rows == kv_rows) && "SJ-KVaRN cache: rows per stream must be constant across layers");
            sj_kvarn_kv_rows = kv_rows;
        }

        if (offload) {
            ggml_backend_dev_t dev = dev_override ? dev_override : model.dev_layer(il);
            if (has_k) {
                check_set_rows_support(dev, layer_type_k, n_embd_k_gqa_eff, kv_rows, "K");
            }
            if (has_v) {
                check_set_rows_support(dev, layer_type_v, n_embd_v_gqa_eff, kv_rows, "V");
            }
        }

        ggml_tensor * k = nullptr;
        ggml_tensor * v = nullptr;
        std::vector<ggml_tensor *> k_stream;
        std::vector<ggml_tensor *> v_stream;

        auto vmm_it = vmm_layer_map.find(il);
        if (vmm_it != vmm_layer_map.end()) {
            auto & sb = vmm_slabs_build[vmm_it->second.slab_idx];
            ggml_context * sctx = sb.ctx.get();
            auto make_vmm_view = [&](ggml_type type, int64_t ne0, size_t offset) -> ggml_tensor * {
                ggml_tensor * t = ggml_new_tensor_3d(sctx, type, ne0, kv_rows, n_stream);
                t->nb[1]     = sb.plan.cell_stride;
                t->nb[2]     = sb.plan.stream_stride;
                t->nb[3]     = sb.plan.stream_stride * (size_t) n_stream;
                t->view_src  = sb.slab_tensor;
                t->view_offs = offset;
                return t;
            };
            k = has_k ? make_vmm_view(layer_type_k, n_embd_k_gqa_eff, vmm_it->second.k_off) : nullptr;
            v = has_v ? make_vmm_view(layer_type_v, n_embd_v_gqa_eff, vmm_it->second.v_off) : nullptr;

            has_k && ggml_format_name(k, "cache_%sk_l%d", name_tag, il);
            has_v && ggml_format_name(v, "cache_%sv_l%d", name_tag, il);

            for (uint32_t s = 0; s < n_stream; ++s) {
                k_stream.push_back(has_k ? ggml_view_2d(sctx, k, n_embd_k_gqa_eff, kv_rows, k->nb[1], s*k->nb[2]) : nullptr);
                v_stream.push_back(has_v ? ggml_view_2d(sctx, v, n_embd_v_gqa_eff, kv_rows, v->nb[1], s*v->nb[2]) : nullptr);
            }
        } else {
            ggml_context * kv_ctx = ctx;
            const bool kv_pad_safe = (!ggml_is_quantized(layer_type_k) || n_embd_k_gqa_eff % 512 == 0) &&
                    (!has_v || !ggml_is_quantized(layer_type_v) || n_embd_v_gqa_eff % 512 == 0) &&
                    layer_type_k != GGML_TYPE_TQ4_1S && (!has_v || layer_type_v != GGML_TYPE_TQ4_1S);
            bool elastic_idx_layer = false;
            ggml_backend_dev_t dev_il_plain = offload ? (dev_override ? dev_override : model.dev_layer(il)) : nullptr;
            if (!cow_buft && !ggml_backend_buft_is_host(buft) && offload && dev_il_plain != nullptr &&
                    ((elastic_idx_req && has_k && !has_v) || (elastic_plain_req && has_k && has_v))) {
                if (auto * ebuft = llama_vmm_elastic_buft(dev_il_plain)) {
                    kv_ctx = ctx_for_buft(ebuft);
                    elastic_idx_layer = true;
                }
            } else if (!cow_buft && sj_lazy_req && offload && dev_il_plain != nullptr && kv_pad_safe) {
                if (ggml_context * lctx = sj_lazy_ctx_for_dev(dev_il_plain)) {
                    kv_ctx = lctx;
                }
            }
            if (elastic_idx_layer) {
                // Back elastic contiguous K/V tensors with 1D I8 raw tensors so
                // ggml_backend_cuda_buffer_init_tensor skips tail MATRIX_ROW_PADDING memset on unmapped VMM pages
                // while keeping k->nb[1]/v->nb[1] strictly contiguous with zero kernel changes.
                if (has_k) {
                    const size_t row_b = ggml_row_size(layer_type_k, n_embd_k_gqa_eff);
                    const size_t pad_b = ggml_is_quantized(layer_type_k) ? 512 : 0;
                    const size_t raw_b = (size_t) kv_rows * (size_t) n_stream * row_b + pad_b;
                    ggml_tensor * raw_k = ggml_new_tensor_1d(kv_ctx, GGML_TYPE_I8, (int64_t) raw_b);
                    ggml_format_name(raw_k, "cache_%sk_l%d_raw", name_tag, il);
                    k = ggml_new_tensor_3d(kv_ctx, layer_type_k, n_embd_k_gqa_eff, kv_rows, n_stream);
                    k->view_src  = raw_k;
                    k->view_offs = 0;
                    elastic_idx_raw_meta[raw_k] = { row_b, pad_b };
                    if (elastic_idx_req) {
                        GGML_ASSERT(elastic_idx_row_bytes == 0 || elastic_idx_row_bytes == row_b);
                        elastic_idx_row_bytes = row_b;
                    }
                }
                if (has_v) {
                    const size_t row_b = ggml_row_size(layer_type_v, n_embd_v_gqa_eff);
                    const size_t pad_b = ggml_is_quantized(layer_type_v) ? 512 : 0;
                    const size_t raw_b = (size_t) kv_rows * (size_t) n_stream * row_b + pad_b;
                    ggml_tensor * raw_v = ggml_new_tensor_1d(kv_ctx, GGML_TYPE_I8, (int64_t) raw_b);
                    ggml_format_name(raw_v, "cache_%sv_l%d_raw", name_tag, il);
                    v = ggml_new_tensor_3d(kv_ctx, layer_type_v, n_embd_v_gqa_eff, kv_rows, n_stream);
                    v->view_src  = raw_v;
                    v->view_offs = 0;
                    elastic_idx_raw_meta[raw_v] = { row_b, pad_b };
                }
            } else {
                k = has_k ? ggml_new_tensor_3d(kv_ctx, layer_type_k, n_embd_k_gqa_eff, kv_rows, n_stream) : nullptr;
                v = has_v ? ggml_new_tensor_3d(kv_ctx, layer_type_v, n_embd_v_gqa_eff, kv_rows, n_stream) : nullptr;
            }

            if (cow_buft && sj_kvarn.enabled()) {
                for (auto * tensor : {k, v}) {
                    if (tensor) {
                        tensor->nb[2] = GGML_PAD(tensor->nb[2], ggml_backend_buft_get_alignment(buft));
                        tensor->nb[3] = tensor->nb[2]*n_stream;
                    }
                }
            }

            has_k && ggml_format_name(k, "cache_%sk_l%d", name_tag, il);
            has_v && ggml_format_name(v, "cache_%sv_l%d", name_tag, il);

            for (uint32_t s = 0; s < n_stream; ++s) {
                k_stream.push_back(has_k ? ggml_view_2d(kv_ctx, k, n_embd_k_gqa_eff, kv_rows, k->nb[1], s*k->nb[2]) : nullptr);
                v_stream.push_back(has_v ? ggml_view_2d(kv_ctx, v, n_embd_v_gqa_eff, kv_rows, v->nb[1], s*v->nb[2]) : nullptr);
            }
        }

        ggml_tensor * body = nullptr;
        kv_layer layer_new = { il, k, v, model.layers[il].k_cache_s, model.layers[il].v_cache_s, k_stream, v_stream, nullptr };
        if (sj_kvarn.enabled()) {
            GGML_ASSERT(has_k && has_v);
            const uint32_t D = hparams.n_embd_head_k(il);
            GGML_ASSERT(hparams.n_embd_head_v(il) == D && n_embd_k_gqa_eff == n_embd_k_gqa && n_embd_v_gqa_eff == n_embd_v_gqa);
            // tier: a KV-bearing layer inside the first or last edge_layers model layers is the edge tier
            const bool edge = sj_kvarn.edge_layers > 0 && (il < sj_kvarn.edge_layers || il + sj_kvarn.edge_layers >= sj_kvarn_n_layers_model);
            // [NOSEAL] a never-seal layer is tier 1 with the interior codec (its records are never written or read)
            const bool noseal = sj_kvarn_noseal &&
                std::find(sj_kvarn_noseal_il.begin(), sj_kvarn_noseal_il.end(), (int32_t) il) != sj_kvarn_noseal_il.end();
            layer_new.sj_kvarn_tier      = edge || noseal ? 1 : 0;
            layer_new.sj_kvarn_bits_k    = edge ? sj_kvarn.edge_bits_k : sj_kvarn.bits_k;
            layer_new.sj_kvarn_bits_v    = edge ? sj_kvarn.edge_bits_v : sj_kvarn.bits_v;
            layer_new.sj_kvarn_body_type = edge ? sj_kvarn.edge_body_type : sj_kvarn.body_type;
            const size_t rb = layer_new.sj_kvarn_body_type == GGML_TYPE_TURBO4_0 ? 2*sj_kvarn.group*ggml_row_size(GGML_TYPE_TURBO4_0, D) : ggml_sj_kvarn_rec_bytes(D, sj_kvarn.group, layer_new.sj_kvarn_bits_k, layer_new.sj_kvarn_bits_v);
            layer_new.sj_kvarn_rec_bytes = rb;
            if (sj_kvarn_rec_bytes[layer_new.sj_kvarn_tier] == 0) {
                sj_kvarn_rec_bytes[layer_new.sj_kvarn_tier] = rb;
            }
            GGML_ASSERT(rb == sj_kvarn_rec_bytes[layer_new.sj_kvarn_tier] && "SJ-KVaRN cache: head size must be constant across layers");
            if (edge || noseal) {
                sj_kvarn_n_layers_edge++;
            }
            // the CUDA kernels of the low-bit pairs (every pair but 4/4) serve GQA ratios 5..8 only; at other ratios that
            // attention runs on the CPU, which works but is many times slower
            const uint32_t gqa = hparams.n_head(il)/std::max<uint32_t>(1, hparams.n_head_kv(il));
            if ((layer_new.sj_kvarn_bits_k != 4 || layer_new.sj_kvarn_bits_v != 4) && (gqa <= 4 || gqa > 8) && !sj_kvarn_gqa_warned) {
                sj_kvarn_gqa_warned = true;
                LLAMA_LOG_WARN("%s: SJ-KVaRN K%u/V%u: this model has %u query heads per KV head; the CUDA low-bit attention "
                        "kernels serve 5 to 8, so this attention runs on the CPU (it works, but much slower). Use -ctk sjkvarn4 "
                        "-ctv sjkvarn4 on this model.\n", __func__, layer_new.sj_kvarn_bits_k, layer_new.sj_kvarn_bits_v, gqa);
            }
            // Per-card local KV head counts for a sealed SJ-KVaRN body on `dev` (1 entry for a simple device,
            // n_devs entries for a -sm tensor Meta device: full H_kv when replicated, per-card split H_kv_local when head-split).
            auto get_body_card_heads = [&](ggml_backend_dev_t dev) -> std::vector<uint32_t> {
                const uint32_t full_hkv = hparams.n_head_kv(il);
                const size_t n_devs = ggml_backend_meta_dev_n_devs(dev);
                if (n_devs == 0) {
                    return { full_hkv };
                }
                if (sjkv_hkv_local == 0) {
                    return std::vector<uint32_t>(n_devs, full_hkv);
                }
                ggml_init_params pp = { ggml_tensor_overhead(), nullptr, true };
                ggml_context_ptr pctx { ggml_init(pp) };
                ggml_tensor * probe = ggml_new_tensor_2d(pctx.get(), GGML_TYPE_I8, (int64_t) rb * full_hkv, sj_kvarn_n_groups);
                ggml_format_name(probe, "cache_%ssj_kvarn_l%d", name_tag, il);
                const ggml_backend_meta_split_state ss = llama_meta_device_get_split_state(probe,
                        const_cast<llama_meta_device_get_split_state_userdata *>(&model.get_split_state_ud));
                if (ss.axis == GGML_BACKEND_SPLIT_AXIS_0) {
                    std::vector<uint32_t> h(n_devs, 0);
                    for (size_t d = 0; d < n_devs; ++d) {
                        int64_t bytes_d = 0;
                        for (size_t s = 0; s < ss.n_segments; ++s) {
                            bytes_d += ss.ne[s * n_devs + d] * ss.nr[s];
                        }
                        GGML_ASSERT(bytes_d > 0 && (size_t) bytes_d % rb == 0);
                        h[d] = (uint32_t) ((size_t) bytes_d / rb);
                    }
                    return h;
                }
                return std::vector<uint32_t>(n_devs, full_hkv);
            };
            auto dev_has_proc = [](ggml_backend_dev_t dev, const char * proc_name) -> bool {
                const size_t n_devs = ggml_backend_meta_dev_n_devs(dev);
                if (n_devs > 0) {
                    for (size_t d = 0; d < n_devs; ++d) {
                        ggml_backend_dev_t sdev = ggml_backend_meta_dev_simple_dev(dev, d);
                        if (!sdev || !ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(sdev), proc_name)) {
                            return false;
                        }
                    }
                    return true;
                }
                return dev != nullptr && ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(dev), proc_name) != nullptr;
            };
            ggml_backend_dev_t body_dev = dev_override ? dev_override : model.dev_layer(il);
            bool body_is_meta_tiered = false;
            // fork: split only CUDA QSA sealed bodies; exact ring storage remains on its layer backend.
            ggml_context * body_ctx = ctx;
            // LLAMA_LSA_J3 / LLAMA_LSA_RESIDENT_FIRST: resolve per-layer whole-on-card overrides BEFORE
            // dynamic KV-tier placement so leading whole-body layers stay whole on the card (M1).
            bool lsa_j3_whole = false;
            bool lsa_first_whole = false;
            if (llama_lsa_cfg().resident_first > 0 && llama_lsa_cfg().resident > 0.0 && llama_lsa_cfg().mode != llama_lsa_config::OFF &&
                    llama_kv_lsa_map_layer((int32_t) il)) {
                const auto & lc = llama_lsa_cfg();
                int before = 0;
                for (uint32_t jl = 0; jl < il; ++jl) {
                    before += !hparams.is_recr(jl) && lc.layer_enabled((int) jl) && llama_kv_lsa_map_layer((int) jl);
                }
                lsa_first_whole = !hparams.is_recr(il) && lc.layer_enabled((int) il) && before < lc.resident_first;
                if (lsa_first_whole) {
                    const auto card_heads = get_body_card_heads(body_dev);
                    uint32_t max_hkv = 0;
                    for (uint32_t h : card_heads) {
                        max_hkv = std::max(max_hkv, h);
                    }
                    LLAMA_LOG_WARN("%s: LLAMA_LSA_RESIDENT_FIRST: layer %u is mapped LSA layer %d of the first %d: whole body on the card (%.1f MiB/card)\n",
                        __func__, il, before, lc.resident_first, (double) sj_kvarn_n_groups*rb*max_hkv/(1024.0*1024.0));
                }
                static std::atomic<int> said_all{-1};
                int n_mapped = 0;
                for (uint32_t jl = 0; jl < hparams.n_layer(); ++jl) {
                    n_mapped += !hparams.is_recr(jl) && lc.layer_enabled((int) jl) && llama_kv_lsa_map_layer((int) jl);
                }
                if (lc.resident_first >= n_mapped && llama_log_once(said_all)) {
                    LLAMA_LOG_WARN("%s: LLAMA_LSA_RESIDENT_FIRST=%d covers all %d mapped LSA layers: every body stays whole on the card "
                        "(dense KV, no host offload)%s\n", __func__, lc.resident_first, n_mapped,
                        lc.j3 && lc.j3_lead ? "; LLAMA_LSA_J3_LEAD issues no prefetch" : "");
                }
            }
            if (llama_lsa_cfg().j3 && llama_lsa_cfg().mode != llama_lsa_config::OFF && llama_kv_lsa_map_layer((int32_t) il)) {
                const auto & lc = llama_lsa_cfg();
                int before = 0;
                for (uint32_t jl = 0; jl < il; ++jl) {
                    before += !hparams.is_recr(jl) && lc.layer_enabled((int) jl) && llama_kv_lsa_map_layer((int) jl);
                }
                lsa_j3_whole = !hparams.is_recr(il) && lc.layer_enabled((int) il) && before < lc.j3_first;
                if (lsa_j3_whole && llama_lsa_cfg().resident > 0.0) {
                    LLAMA_LOG_WARN("%s: LLAMA_LSA_J3: layer %u is mapped LSA layer %d of the first %d: whole body on the card\n",
                        __func__, il, before, lc.j3_first);
                }
            }
            // Dynamic Tiered KV Cache (--kv-tier auto|on|off / LLAMA_KV_TIER):
            // Under `auto`, engages ONLY when requested KV exceeds available post-weights VRAM
            // (or a sub-context GPU KV ceiling is active); `--kv-tier on` forces it on; `--kv-tier off` disables it.
            // Starts in Stage 1 (full CUDA VMM, 0 pinned RAM, 0 tracking overhead), cuts over gracefully to
            // Stage 2/3 under VRAM pressure. Unifies QSA 4-cell, LSA 16-cell 4/4 strips, and LSA 128-cell low-bit
            // across single-GPU, multi-GPU layer-split, and 2-card -sm tensor Meta devices.
            {
                const auto & tc = llama_kv_tier_cfg();
                const auto & lc = llama_lsa_cfg();
                // H4: On platforms without a supported host RAM probe, skip automatic default-ON tiering so
                // previous placement is preserved (force_on still allows testing fail-closed veto).
                const bool host_probe_ok = kv_tier_force_on || llama_kv_tier_host_mem_available() >= 0;
                if (kv_tier_enabled && kv_tier_auto_engage && host_probe_ok && offload && !other && !sj_kvarn_swa &&
                        D == 256 && sj_kvarn.group == 128 && layer_new.sj_kvarn_tier == 0 && body_dev != nullptr) {
                    const bool scalar44 = layer_new.sj_kvarn_bits_k == 4 && layer_new.sj_kvarn_bits_v == 4 &&
                            layer_new.sj_kvarn_body_type == GGML_TYPE_F32;
                    const bool lowbit = !scalar44 && layer_new.sj_kvarn_body_type != GGML_TYPE_TURBO4_0 &&
                            (layer_new.sj_kvarn_bits_k < 4 || layer_new.sj_kvarn_bits_v < 4) && (rb % 16 == 0);
                    // H1-R11: Separate QSA layer identity (any compress_ratio > 0) from 4-cell QSA codec eligibility
                    // so non-4-cell or low-bit QSA layers NEVER masquerade as LSA strips or bypass --kv-gpu-tokens!
                    const bool is_qsa_layer = hparams.dsv4_compress_ratios[il] > 0;
                    const bool is_qsa = scalar44 && hparams.indexer_top_k > 0 && hparams.dsv4_compress_ratios[il] == 4;
                    const bool is_lsa_layer = lc.mode != llama_lsa_config::OFF &&
                            lc.layer_enabled((int) il) && llama_kv_lsa_map_layer((int32_t) il);
                    // M1: Per-layer static LSA residency precedence (auto/default respects fixed LSA budgets such as
                    // 8/10/12dense and whole-body leading layers; force_on overrides; QSA layers are unaffected).
                    const bool defer_lsa_layer = is_lsa_layer && !kv_tier_force_on &&
                            (lsa_first_whole || (lsa_j3_whole && lc.resident > 0.0) || lc.resident_mib > 0.0 ||
                             (lc.resident > 0.0 && !lc.resident_auto));
                    // M2 + B1 + H1-R8 + H1-R11: Validate explicit --kv-gpu-tokens budgets BEFORE dynamic placement for ALL QSA layers!
                    if (is_qsa_layer && sj_kvarn.resident_cells > 0 && !scalar44) {
                        throw std::runtime_error("--kv-gpu-tokens > 0 needs CLOCK resident KV (or -np 1) and scalar SJ-KVaRN 4/4 with 256-channel QSA heads; "
                                "otherwise with -np >= 2 use --kv-gpu-tokens 0");
                    }
                    bool defer_qsa_small_budget = false;
                    bool has_ceil = false;
                    bool ceil_explicit = false;
                    bool explicit_full_gpu = false;
                    const uint64_t exact_cells64 = uint64_t(sj_kvarn.sink) + std::max(sj_kvarn.tail, sj_kvarn.tail_max);
                    const uint64_t full_ctx_cells = uint64_t(kv_size) * uint64_t(sj_kvarn_shared_pool ? 1u : n_stream);
                    int64_t ceil_cells = 0;
                    if (is_qsa && sj_kvarn.resident_cells > 0) {
                        if (uint64_t(sj_kvarn.resident_cells) >= full_ctx_cells) {
                            if (sj_kvarn.resident_cells_explicit) {
                                // GH #230: User explicitly requested --kv-gpu-tokens >= full context: keep full KV in GPU VRAM
                                // (no artificial ceiling below full ctx; reactive cutover acts only as an OOM safety net).
                                explicit_full_gpu = true;
                            }
                        } else {
                            if (sj_kvarn.resident_cells < exact_cells64 + sj_kvarn.group) {
                                throw std::runtime_error(format("--kv-gpu-tokens must be at least %" PRIu64 " cells for this sink and tail",
                                        exact_cells64 + sj_kvarn.group));
                            }
                            const uint64_t avail_body_cells = uint64_t(sj_kvarn.resident_cells) - exact_cells64;
                            const uint64_t avail_pages      = avail_body_cells / 4; // floor division!
                            const uint64_t min_pages        = hparams.indexer_top_k > 0
                                    ? 8 * ((uint64_t(hparams.indexer_top_k) + 3) / 4 + 1) : 0;
                            if (sj_kvarn.sink % 4 != 0 || avail_pages < min_pages) {
                                throw std::runtime_error(format(
                                        "LLAMA_KV_TIER QSA: --kv-gpu-tokens=%u leaves %" PRIu64 " body pages (sink+tail=%" PRIu64 "), "
                                        "below minimum %" PRIu64 " pages for top_k=%u",
                                        sj_kvarn.resident_cells, avail_pages, exact_cells64, min_pages, hparams.indexer_top_k));
                            }
                            has_ceil      = true;
                            ceil_explicit = sj_kvarn.resident_cells_explicit;
                            ceil_cells    = int64_t(avail_body_cells);
                        }
                    }
                    // Floor policy (B1 + H3-R2 + M1-R11): pass per-layer is_lsa_layer (never global lc.mode!)
                    // so a QSA layer excluded from LSA uses its 8,192-cell QSA floor instead of 51,072!
                    const int64_t eff_floor = llama_kv_tier_resolve_layer_floor(
                            tc.floor_cells, tc.floor_explicit,
                            is_qsa, int64_t(hparams.indexer_top_k),
                            is_lsa_layer, lc.keep_set, lc.keep,
                            lc.adapt, lc.keep_frac_for((int) il), !lc.keep_sched.empty());
                    // M4-R2 + M1-R5 + M1-R11 + M1-R12: Overflow-safe saturating min body cells using shared per-entry window!
                    const int64_t kv_cap_cells = int64_t(sj_kvarn_n_groups) * int64_t(sj_kvarn.group);
                    const int64_t win_cells = llama_kv_tier_entry_window_cells(
                            is_lsa_layer, int64_t(std::max(sj_kvarn.tail, sj_kvarn.tail_max)), lc.window);
                    const int64_t min_body_cells = llama_kv_tier_sat_min_cells(
                            eff_floor, int64_t(sj_kvarn.sink), win_cells, kv_cap_cells);
                    const uint32_t tier_unit_cells = is_qsa ? 4u : (scalar44 ? 16u : sj_kvarn.group);
                    const int64_t  tier_total_units = int64_t(sj_kvarn_n_groups) * int64_t(std::max<uint32_t>(1u, sj_kvarn.group / tier_unit_cells));
                    if (is_qsa && has_ceil &&
                            !llama_kv_tier_ceiling_fits_floor(min_body_cells, ceil_cells, tier_unit_cells, tier_total_units)) {
                        if (kv_tier_force_on) {
                            const int64_t avail_pages = ceil_cells / 4;
                            const int64_t tier_min_pages = std::max<int64_t>(1, std::min<int64_t>(tier_total_units, (min_body_cells + 3) / 4));
                            throw std::runtime_error(format(
                                    "LLAMA_KV_TIER QSA: --kv-gpu-tokens=%u leaves %" PRId64 " body pages (after sink+tail=%" PRIu64 "), "
                                    "below floor minimum (%" PRId64 " pages); raise --kv-gpu-tokens, "
                                    "set --kv-gpu-tokens 0, or lower LLAMA_KV_TIER_FLOOR_CELLS",
                                    sj_kvarn.resident_cells, avail_pages, exact_cells64, tier_min_pages));
                        }
                        // User explicitly requested a --kv-gpu-tokens budget whose unit-aligned ceiling cannot fit the floor:
                        // preserve legacy QSA CLOCK residency under automatic tiering.
                        defer_qsa_small_budget = true;
                    }
                    // M1-R3 + M3-R4 + H1-R11: Preserve explicit --kv-gpu-tokens 0 GPU-only contract for ALL QSA layers
                    // under automatic tiering (force_on overrides).
                    const bool defer_qsa_gpu_only = is_qsa_layer && !kv_tier_force_on &&
                            sj_kvarn.resident_cells_explicit && sj_kvarn.resident_cells == 0;
                    // M5-R3: Preserve explicit opt-in LLAMA_INKLSA_HOST=1 placement under automatic tiering (force_on overrides).
                    const bool defer_inklsa_host = !kv_tier_force_on && llama_inklsa_cfg().host &&
                            n_stream == 1 && n_seq_max == 1 && !sj_kvarn_paged &&
                            layer_new.sj_kvarn_bits_k == 4 && layer_new.sj_kvarn_bits_v == 4 &&
                            (model.graph_family() == LLM_ARCH_INKLING2 || model.graph_family() == LLM_ARCH_INKLING2_LOOP) &&
                            !hparams.is_swa(il) && (!hparams.is_lsa_any() || hparams.is_lsa_layer(il)) &&
                            ggml_backend_dev_type(model.dev_layer(il)) == GGML_BACKEND_DEVICE_TYPE_GPU;
                    // H1-R11: Non-4-cell QSA layers (e.g. ratio=8 or lowbit QSA) fall through cleanly to legacy QSA handling.
                    const bool codec_eligible = (is_qsa || (!is_qsa_layer && (scalar44 || lowbit))) &&
                            !defer_lsa_layer && !defer_qsa_small_budget && !defer_qsa_gpu_only && !defer_inklsa_host;
                    if (codec_eligible) {
                        auto make_spec = [&](uint32_t h_d) -> llama_kv_tier_spec {
                            const size_t rec_stride_d = rb * h_d;
                            if (is_qsa)   { return llama_kv_tier_spec_qsa(h_d, rec_stride_d); }
                            if (scalar44) { return llama_kv_tier_spec_lsa_strip(h_d, rec_stride_d); }
                            return llama_kv_tier_spec_lsa_page(h_d, rec_stride_d);
                        };
                        // H3-R2 + M2-R3 + M1-R13 + GH #230/#233: Aggregate winning complete (floor, window) pair & tightest ceiling!
                        auto register_pending = [&](ggml_backend_buffer_type_t bkey, ggml_backend_dev_t dkey,
                                const llama_kv_tier_spec & sp) {
                            auto it = kv_tier_pending.find(bkey);
                            if (it == kv_tier_pending.end()) {
                                kv_tier_pending[bkey] = { dkey, sp, ceil_cells, has_ceil, ceil_explicit, eff_floor, win_cells, is_lsa_layer, explicit_full_gpu };
                            } else {
                                llama_kv_tier_merge_budget(
                                        it->second.floor_cells, it->second.window_cells, it->second.hot_ceiling_cells,
                                        eff_floor, win_cells, ceil_cells, kv_cap_cells);
                                it->second.has_hot_ceiling      = it->second.has_hot_ceiling || has_ceil;
                                it->second.hot_ceiling_explicit = it->second.hot_ceiling_explicit || ceil_explicit;
                                it->second.lsa_active           = it->second.lsa_active || is_lsa_layer;
                                it->second.explicit_full_gpu_kv = it->second.explicit_full_gpu_kv || explicit_full_gpu;
                            }
                        };

                        static std::atomic<int> kv_tier_fb_warned{-1};
                        const size_t n_meta_devs = ggml_backend_meta_dev_n_devs(body_dev);
                        if (n_meta_devs > 0) {
                            if (lc.resident_sticky != 0.0) {
                                static std::atomic<int> sticky_warned_tier{-1};
                                if (llama_log_once(sticky_warned_tier)) {
                                    LLAMA_LOG_WARN("%s: LLAMA_LSA_RESIDENT_STICKY is disabled under -sm tensor to keep per-card block picks identical\n", __func__);
                                }
                            }
                            const auto card_heads = get_body_card_heads(body_dev);
                            std::vector<ggml_backend_buffer_type_t> simple_bufts;
                            std::vector<ggml_backend_dev_t>         simple_devs;
                            std::vector<llama_kv_tier_spec>         simple_specs;
                            simple_bufts.reserve(n_meta_devs);
                            simple_devs.reserve(n_meta_devs);
                            simple_specs.reserve(n_meta_devs);
                            bool all_ok = true;
                            for (size_t d = 0; d < n_meta_devs; ++d) {
                                ggml_backend_dev_t sdev = ggml_backend_meta_dev_simple_dev(body_dev, d);
                                if (!sdev || ggml_backend_dev_type(sdev) != GGML_BACKEND_DEVICE_TYPE_GPU ||
                                        !llama_kv_tier_dev_vmm_available(sdev)) {
                                    all_ok = false;
                                    break;
                                }
                                const llama_kv_tier_spec spec_d = make_spec(card_heads[d]);
                                ggml_backend_buffer_type_t sbuft = llama_kv_tier_get_buffer_type(sdev, spec_d);
                                if (!sbuft) {
                                    all_ok = false;
                                    break;
                                }
                                simple_bufts.push_back(sbuft);
                                simple_devs.push_back(sdev);
                                simple_specs.push_back(spec_d);
                            }
                            if (all_ok) {
                                if (ggml_backend_buffer_type_t mbuft = ggml_backend_meta_buffer_type_from_simple(
                                        body_dev, simple_bufts.data(), n_meta_devs)) {
                                    body_ctx = ctx_for_buft(mbuft);
                                    body_is_meta_tiered = true;
                                    for (size_t d = 0; d < n_meta_devs; ++d) {
                                        register_pending(simple_bufts[d], simple_devs[d], simple_specs[d]);
                                    }
                                }
                            } else if (llama_log_once(kv_tier_fb_warned)) {
                                LLAMA_LOG_WARN("%s: [KV-TIER] CUDA VMM unavailable on one or more Meta GPU devices; falling back to static residency/VRAM\n", __func__);
                            }
                        } else if (ggml_backend_dev_type(body_dev) == GGML_BACKEND_DEVICE_TYPE_GPU) {
                            if (!llama_kv_tier_dev_vmm_available(body_dev)) {
                                if (llama_log_once(kv_tier_fb_warned)) {
                                    LLAMA_LOG_WARN("%s: [KV-TIER] CUDA VMM unavailable on device; falling back to static residency/VRAM\n", __func__);
                                }
                            } else {
                                const llama_kv_tier_spec spec = make_spec(hparams.n_head_kv(il));
                                if (auto * tbuft = llama_kv_tier_get_buffer_type(body_dev, spec)) {
                                    body_ctx = ctx_for_buft(tbuft);
                                    register_pending(tbuft, body_dev, spec);
                                }
                            }
                        }
                    }
                }
            }
            if (body_ctx == ctx && sj_kvarn.resident_cells &&
                uint64_t(sj_kvarn.resident_cells) < uint64_t(kv_size) * uint64_t(sj_kvarn_shared_pool ? 1u : n_stream) &&
                hparams.dsv4_compress_ratios[il] > 0 && offload &&
                ggml_backend_dev_type(body_dev) != GGML_BACKEND_DEVICE_TYPE_CPU) {
                const char * clock_env = getenv("GGML_CUDA_QSA_RESIDENT_CLOCK");
                const bool clock = !clock_env || atoi(clock_env) != 0;
                if ((n_stream != 1 && !clock) || D != 256 || layer_new.sj_kvarn_bits_k != 4 || layer_new.sj_kvarn_bits_v != 4 ||
                    layer_new.sj_kvarn_body_type != GGML_TYPE_F32) {
                    throw std::runtime_error("--kv-gpu-tokens > 0 needs CLOCK resident KV (or -np 1) and scalar SJ-KVaRN 4/4 with 256-channel QSA heads; "
                            "otherwise with -np >= 2 use --kv-gpu-tokens 0");
                }
                const uint64_t exact_cells64 = uint64_t(sj_kvarn.sink) + std::max(sj_kvarn.tail, sj_kvarn.tail_max);
                if (sj_kvarn.resident_cells < exact_cells64 + sj_kvarn.group) {
                    throw std::runtime_error(format("--kv-gpu-tokens must be at least %" PRIu64 " cells for this sink and tail", exact_cells64 + sj_kvarn.group));
                }
                const uint32_t exact_cells = (uint32_t) exact_cells64;
                auto * dev = body_dev;
                using resident_type_fn = ggml_backend_buffer_type_t (*)(ggml_backend_dev_t, size_t, uint32_t);
                const uint32_t resident_groups = (sj_kvarn.resident_cells - exact_cells)/sj_kvarn.group;
                if (clock) {
                    const uint64_t group_pages = sj_kvarn.group / 4;
                    const uint64_t min_pages   = hparams.indexer_top_k > 0
                            ? 8 * ((uint64_t(hparams.indexer_top_k) + 3) / 4 + 1)
                            : 0;
                    const uint64_t have_pages  = uint64_t(resident_groups) * group_pages;
                    if (sj_kvarn.group != 128 || (hparams.indexer_top_k > 0 &&
                        (hparams.dsv4_compress_ratios[il] != 4 || sj_kvarn.sink % 4 || have_pages < min_pages))) {
                        if (sj_kvarn.group == 128 && hparams.dsv4_compress_ratios[il] == 4 && sj_kvarn.sink % 4 == 0 &&
                            have_pages < min_pages) {
                            const uint64_t min_groups = (min_pages + group_pages - 1) / group_pages;
                            const uint64_t min_cells  = uint64_t(exact_cells) + min_groups * sj_kvarn.group;
                            throw std::runtime_error(format(
                                "CLOCK resident KV needs at least %" PRIu64 " tokens (--kv-gpu-tokens) for sink+tail=%u and top_k=%u "
                                "(got %u -> %" PRIu64 " pages vs %" PRIu64 " minimum; raise --kv-gpu-tokens or lower --sjkvarn-tail-max)",
                                min_cells, exact_cells, hparams.indexer_top_k, sj_kvarn.resident_cells, have_pages, min_pages));
                        }
                        throw std::runtime_error("CLOCK resident KV requires G128, four-cell QSA pools, and enough pages for eight selections");
                    }
                }
                const auto card_heads = get_body_card_heads(dev);
                ggml_backend_buffer_type_t resident_buft = nullptr;
                const size_t n_meta_devs = ggml_backend_meta_dev_n_devs(dev);
                if (n_meta_devs > 0) {
                    std::vector<ggml_backend_buffer_type_t> simple_bufts;
                    simple_bufts.reserve(n_meta_devs);
                    bool ok = true;
                    for (size_t d = 0; d < n_meta_devs; ++d) {
                        ggml_backend_dev_t sdev = ggml_backend_meta_dev_simple_dev(dev, d);
                        auto * s_get = reinterpret_cast<resident_type_fn>(ggml_backend_reg_get_proc_address(
                            ggml_backend_dev_backend_reg(sdev), "ggml_backend_cuda_qsa_resident_buffer_type"));
                        ggml_backend_buffer_type_t sbuft = s_get ? s_get(sdev, rb * card_heads[d], resident_groups) : nullptr;
                        if (!sbuft) {
                            ok = false;
                            break;
                        }
                        simple_bufts.push_back(sbuft);
                    }
                    if (ok) {
                        resident_buft = ggml_backend_meta_buffer_type_from_simple(dev, simple_bufts.data(), n_meta_devs);
                    }
                } else {
                    auto * get_type = reinterpret_cast<resident_type_fn>(ggml_backend_reg_get_proc_address(
                        ggml_backend_dev_backend_reg(dev), "ggml_backend_cuda_qsa_resident_buffer_type"));
                    resident_buft = get_type ? get_type(dev, rb * card_heads[0], resident_groups) : nullptr;
                }
                if (!resident_buft) {
                    throw std::runtime_error("--kv-gpu-tokens requires the CUDA QSA resident backend");
                }
                uint32_t max_card_hkv = 0;
                uint64_t sum_card_hkv = 0;
                for (uint32_t h : card_heads) {
                    max_card_hkv = std::max(max_card_hkv, h);
                    sum_card_hkv += h;
                }
                const int64_t qsa_pinned_bytes = (int64_t) sj_kvarn_n_groups * (int64_t) rb * (int64_t) sum_card_hkv;
                if (!no_alloc) {
                    const int64_t host_avail = read_host_mem_avail();
                    if (!llama_kv_resident_host_admit(qsa_pinned_bytes, resident_host_guard)) {
                        throw std::runtime_error(format(
                            "--kv-gpu-tokens pinned host master needs %.0f MiB (%.0f MiB already planned) with %.0f MiB host RAM available "
                            "(must keep %.0f MiB free); lower context or use --kv-gpu-tokens 0",
                            qsa_pinned_bytes / (1024.0 * 1024.0), resident_host_planned / (1024.0 * 1024.0),
                            host_avail / (1024.0 * 1024.0), resident_host_floor / (1024.0 * 1024.0)));
                    }
                    resident_host_planned += qsa_pinned_bytes;
                }
                body_ctx = ctx_for_buft(resident_buft);
                if (n_meta_devs > 0) {
                    body_is_meta_tiered = true;
                }
                const size_t groups_card = std::min(resident_groups, sj_kvarn_n_groups);
                if (clock) {
                    const size_t pages_card = groups_card*(sj_kvarn.group/4);
                    const size_t resident_bytes = pages_card*(max_card_hkv*1048 + 5*sizeof(int32_t)) +
                        sj_kvarn_n_groups*(max_card_hkv*1536 + (sj_kvarn.group/4)*sizeof(int32_t)) + 256;
                    const double pinned_bytes   = double(sj_kvarn_n_groups) * double(rb) * double(sum_card_hkv);
                    const double card_full_b    = double(sj_kvarn_n_groups) * double(rb) * double(max_card_hkv);
                    const double bytes_freed    = card_full_b - double(resident_bytes);
                    clock_summary_layers++;
                    clock_summary_pages     = pages_card;
                    clock_summary_kv_rows   = kv_rows;
                    clock_summary_spills    = clock_summary_spills || (groups_card < sj_kvarn_n_groups);
                    clock_summary_res_b    += double(resident_bytes);
                    clock_summary_pinned_b += pinned_bytes;
                    clock_summary_freed_b  += bytes_freed;
                    LLAMA_LOG_INFO("%s: QSA layer %u: %zu four-cell CLOCK pages across %u stream(s) plus %u staging rows/stream, %.2f MiB pinned body, %.2f MiB VRAM freed per card for expert cache\n",
                        __func__, il, pages_card, n_stream, kv_rows, pinned_bytes/(1024*1024), bytes_freed/(1024*1024));
                } else {
                    const double pinned_bytes = double(sj_kvarn_n_groups) * double(rb) * double(sum_card_hkv);
                    const double bytes_freed  = double(sj_kvarn_n_groups - groups_card) * double(rb) * double(max_card_hkv);
                    LLAMA_LOG_INFO("%s: QSA layer %u: %zu resident body groups plus %u staging rows, %.2f MiB pinned body, %.2f MiB VRAM freed per card for expert cache\n",
                        __func__, il, groups_card, kv_rows, pinned_bytes/(1024*1024), bytes_freed/(1024*1024));
                }
            }
            // LLAMA_LSA_RESIDENT=<pct> (opt-in, LSA layers with a map): body master in pinned host RAM, <pct>% of its
            // 16-cell strips (scalar 4/4) or whole 128-cell records (3/3t, 3/2t and other low-bit bodies, whose
            // token-axis trellis payload moves only by record) in CLOCK slots on the card, filled before each decode attention.
            // (lsa_j3_whole and lsa_first_whole were resolved above before dynamic KV-tier placement.)
            // H1-R12: Never route QSA layers (dsv4_compress_ratios[il] > 0) into static 16-cell LSA strip residency.
            if (body_ctx == ctx && hparams.dsv4_compress_ratios[il] == 0 && llama_lsa_cfg().resident > 0.0 &&
                    offload && llama_kv_lsa_map_layer((int32_t) il) &&
                    !lsa_j3_whole && !lsa_first_whole && ggml_backend_dev_type(body_dev) != GGML_BACKEND_DEVICE_TYPE_CPU) {
                static std::atomic<int> warned{-1};
                if (llama_lsa_cfg().resident_sticky != 0.0 && ggml_backend_meta_dev_n_devs(body_dev) > 0) {
                    static std::atomic<int> sticky_warned{-1};
                    if (llama_log_once(sticky_warned)) {
                        LLAMA_LOG_WARN("%s: LLAMA_LSA_RESIDENT_STICKY is disabled under -sm tensor to keep per-card block picks identical\n", __func__);
                    }
                }
                // slots per layer: <pct> of the records, or LLAMA_LSA_RESIDENT_MIB split evenly over the layers that can
                // be resident (mapped, offloaded, interior tier), capped at the whole body
                auto lsa_res_groups = [&](double slot_bytes) -> uint32_t {
                    const auto & lc = llama_lsa_cfg();
                    if (lc.resident_mib <= 0.0) {
                        return (uint32_t) std::max<double>(1.0, std::ceil(lc.resident/100.0*sj_kvarn_n_groups));
                    }
                    uint32_t n_res = 0;
                    int n_lead = 0; // LLAMA_LSA_RESIDENT_FIRST: leading whole layers take no share of the slot budget
                    for (uint32_t jl = 0; jl < hparams.n_layer(); ++jl) {
                        const bool jedge = sj_kvarn.edge_layers > 0 && (jl < sj_kvarn.edge_layers || jl + sj_kvarn.edge_layers >= sj_kvarn_n_layers_model);
                        const bool lead = lc.resident_first > 0 && !hparams.is_recr(jl) && lc.layer_enabled((int) jl) &&
                            llama_kv_lsa_map_layer((int) jl) && n_lead++ < lc.resident_first;
                        n_res += !jedge && !lead && llama_kv_lsa_map_layer((int) jl) && model.dev_layer(jl) &&
                            ggml_backend_dev_type(model.dev_layer(jl)) != GGML_BACKEND_DEVICE_TYPE_CPU;
                    }
                    const double per = lc.resident_mib*1024.0*1024.0/std::max<uint32_t>(1, n_res);
                    const uint32_t g = (uint32_t) std::min<double>(sj_kvarn_n_groups, std::max(1.0, std::floor(per/slot_bytes)));
                    static std::atomic<int> logged{-1};
                    if (llama_log_once(logged)) {
                        LLAMA_LOG_WARN("%s: LLAMA_LSA_RESIDENT_MIB=%.0f over %u layers: %.1f MiB, %u of %u records per layer\n",
                            __func__, lc.resident_mib, n_res, per/(1024.0*1024.0), g, sj_kvarn_n_groups);
                    }
                    return g;
                };
                // one decode row reads sinks + window + keep cells at full context; a slot pool not clearly above that
                // makes CLOCK evict strips the same step needs again (rr3: 2,000 slots vs 2,008 picked strips per step)
                auto lsa_res_check = [&](uint32_t groups, uint32_t unit_cells) {
                    static std::atomic<int> said{-1};
                    const auto & lc = llama_lsa_cfg();
                    const int64_t kv = (int64_t) sj_kvarn_n_groups*sj_kvarn.group;
                    const double fs = lc.keep_frac_sched(kv);
                    const double f  = fs >= 0.0 ? fs : lc.keep_frac_for((int) il);
                    const int64_t need_keep = lc.adapt ? lc.keep_min_cells : (f > 0.0 ? (int64_t) (f*kv) : lc.keep);
                    const int64_t need = std::min<int64_t>(kv, need_keep + lc.window + lc.sinks);
                    const int64_t have = (int64_t) std::min(groups, sj_kvarn_n_groups)*sj_kvarn.group;
                    if (have < sj_kvarn_n_groups*(int64_t) sj_kvarn.group && 4*have < 5*need && llama_log_once(said)) {
                        LLAMA_LOG_WARN("%s: LLAMA_LSA_RESIDENT: %lld cells of slots per layer vs >= %lld cells one decode row reads at full context "
                            "(%u-cell units, more when picks scatter or rows differ): slots will thrash; raise LLAMA_LSA_RESIDENT or LLAMA_LSA_RESIDENT_MIB\n",
                            __func__, (long long) have, (long long) need, unit_cells);
                    }
                };
                const bool scalar44 = layer_new.sj_kvarn_bits_k == 4 && layer_new.sj_kvarn_bits_v == 4 && layer_new.sj_kvarn_body_type == GGML_TYPE_F32;
                const bool lowbit = !scalar44 && layer_new.sj_kvarn_body_type != GGML_TYPE_TURBO4_0 &&
                    (layer_new.sj_kvarn_bits_k < 4 || layer_new.sj_kvarn_bits_v < 4) && rb % 16 == 0;
                // several streams (one per sequence) share the layer's record pool: the CLOCK slots are keyed by pool
                // record, every per-stream FA node resolves its own records through its descriptor's group table, and
                // the per-stream seal refreshes the slots of the records it writes (LLAMA_LSA_MULTI=1, opt-in)
                const bool streams_ok = n_stream == 1 || llama_lsa_cfg().multi;
                if (!streams_ok || D != 256 || sj_kvarn.group != 128 || layer_new.sj_kvarn_tier != 0 || (!scalar44 && !lowbit)) {
                    if (llama_log_once(warned)) {
                        LLAMA_LOG_WARN("%s: LLAMA_LSA_RESIDENT needs one stream (or LLAMA_LSA_MULTI=1), SJ-KVaRN scalar 4/4 or a low-bit (3/3t, 3/2t) body, D 256, G 128; the body stays on the card\n", __func__);
                    }
                } else {
                    auto * dev = body_dev;
                    const char * proc_name = lowbit ? "ggml_backend_cuda_qsa_page_buffer_type" : "ggml_backend_cuda_qsa_strip_buffer_type";
                    const bool has_proc = dev_has_proc(dev, proc_name);
                    const auto card_heads = get_body_card_heads(dev);
                    const size_t n_meta_devs = ggml_backend_meta_dev_n_devs(dev);
                    ggml_context * defer_ctx = llama_lsa_cfg().resident_auto && has_proc ?
                        lsa_auto_defer(il, dev, buft, lowbit, rb, card_heads) : nullptr;
                    if (defer_ctx) {
                        body_ctx = defer_ctx;
                        if (n_meta_devs > 0) {
                            body_is_meta_tiered = true;
                        }
                    } else if (has_proc) {
                        using page_type_fn  = ggml_backend_buffer_type_t (*)(ggml_backend_dev_t, size_t, uint32_t, uint32_t);
                        using strip_type_fn = ggml_backend_buffer_type_t (*)(ggml_backend_dev_t, size_t, uint32_t);
                        auto make_simple_buft = [&](ggml_backend_dev_t sdev, uint32_t h_d, uint32_t groups_d) -> ggml_backend_buffer_type_t {
                            void * fn = ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(sdev), proc_name);
                            if (!fn) {
                                return nullptr;
                            }
                            return lowbit ? reinterpret_cast<page_type_fn>(fn)(sdev, rb * h_d, groups_d, h_d)
                                          : reinterpret_cast<strip_type_fn>(fn)(sdev, rb * h_d, groups_d);
                        };
                        ggml_backend_buffer_type_t res_buft = nullptr;
                        uint32_t min_groups = UINT32_MAX;
                        double max_slot_mib = 0.0, max_meta_mib = 0.0, max_body_mib = 0.0, total_pinned_mib = 0.0;
                        if (n_meta_devs > 0) {
                            std::vector<ggml_backend_buffer_type_t> simple_bufts;
                            simple_bufts.reserve(n_meta_devs);
                            bool ok = true;
                            for (size_t d = 0; d < n_meta_devs; ++d) {
                                ggml_backend_dev_t sdev = ggml_backend_meta_dev_simple_dev(dev, d);
                                const uint32_t h_d = card_heads[d];
                                const double slot_bytes_d = lowbit ? (double) rb * h_d : (double) (sj_kvarn.group / 16) * h_d * 4192;
                                const uint32_t groups_d = lsa_res_groups(slot_bytes_d);
                                ggml_backend_buffer_type_t sbuft = make_simple_buft(sdev, h_d, groups_d);
                                if (!sbuft) {
                                    ok = false;
                                    break;
                                }
                                simple_bufts.push_back(sbuft);
                                min_groups = std::min(min_groups, groups_d);
                                const double body_mib_d = (double) sj_kvarn_n_groups * rb * h_d / (1024.0 * 1024.0);
                                const double slot_mib_d = lowbit
                                    ? (double) std::min(groups_d, sj_kvarn_n_groups) * rb * h_d / (1024.0 * 1024.0)
                                    : (double) std::min(groups_d, sj_kvarn_n_groups) * (sj_kvarn.group / 16) * h_d * 4192 / (1024.0 * 1024.0);
                                const double meta_mib_d = lowbit ? 0.0
                                    : (double) sj_kvarn_n_groups * (h_d * 1536 + (sj_kvarn.group / 16) * 4) / (1024.0 * 1024.0);
                                max_slot_mib = std::max(max_slot_mib, slot_mib_d);
                                max_meta_mib = std::max(max_meta_mib, meta_mib_d);
                                max_body_mib = std::max(max_body_mib, body_mib_d);
                                total_pinned_mib += body_mib_d;
                            }
                            if (ok) {
                                res_buft = ggml_backend_meta_buffer_type_from_simple(dev, simple_bufts.data(), n_meta_devs);
                            }
                        } else {
                            const uint32_t h0 = card_heads[0];
                            const double slot_bytes = lowbit ? (double) rb * h0 : (double) (sj_kvarn.group / 16) * h0 * 4192;
                            const uint32_t groups = lsa_res_groups(slot_bytes);
                            res_buft = make_simple_buft(dev, h0, groups);
                            min_groups = groups;
                            max_body_mib = (double) sj_kvarn_n_groups * rb * h0 / (1024.0 * 1024.0);
                            total_pinned_mib = max_body_mib;
                            max_slot_mib = lowbit
                                ? (double) std::min(groups, sj_kvarn_n_groups) * rb * h0 / (1024.0 * 1024.0)
                                : (double) std::min(groups, sj_kvarn_n_groups) * (sj_kvarn.group / 16) * h0 * 4192 / (1024.0 * 1024.0);
                            max_meta_mib = lowbit ? 0.0
                                : (double) sj_kvarn_n_groups * (h0 * 1536 + (sj_kvarn.group / 16) * 4) / (1024.0 * 1024.0);
                        }
                        if (res_buft) {
                            int64_t layer_pinned_bytes = 0;
                            for (uint32_t h : card_heads) {
                                layer_pinned_bytes += (int64_t) sj_kvarn_n_groups * (int64_t) rb * (int64_t) h;
                            }
                            bool host_floor_ok = true;
                            if (!no_alloc) {
                                const int64_t host_avail = read_host_mem_avail();
                                if (!llama_kv_resident_host_admit(layer_pinned_bytes, resident_host_guard)) {
                                    host_floor_ok = false;
                                    static std::atomic<int> host_floor_warned{-1};
                                    if (llama_log_once(host_floor_warned)) {
                                        LLAMA_LOG_WARN("%s: LLAMA_LSA_RESIDENT: pinned host master needs %.0f MiB (%.0f MiB already planned) "
                                            "with %.0f MiB host RAM available (keeps %.0f MiB free); remaining bodies stay on the card\n",
                                            __func__, layer_pinned_bytes / (1024.0 * 1024.0), resident_host_planned / (1024.0 * 1024.0),
                                            host_avail / (1024.0 * 1024.0), resident_host_floor / (1024.0 * 1024.0));
                                    }
                                }
                            }
                            if (host_floor_ok) {
                                if (!no_alloc) {
                                    resident_host_planned += layer_pinned_bytes;
                                }
                                lsa_res_check(min_groups, lowbit ? 128 : 16);
                                if (min_groups < sj_kvarn_n_groups) {
                                    const int64_t rt = (int64_t) min_groups * sj_kvarn.group;
                                    lsa_res_tokens_min = lsa_res_tokens_min < 0 ? rt : std::min(lsa_res_tokens_min, rt);
                                }
                                body_ctx = ctx_for_buft(res_buft);
                                if (!ctxs_bufs.no_alloc) {
                                    lsa_has_resident = true;
                                }
                                if (no_alloc && lowbit) {
                                    using shared_bytes_fn = size_t (*)(ggml_backend_buffer_type_t, const ggml_context *);
                                    const char * sa_env = getenv("GGML_CUDA_LSA_RESIDENT_STAGE_ALL");
                                    const bool sa_on = sa_env && atoi(sa_env) > 0;
                                    const char * st_env = getenv("GGML_CUDA_LSA_RESIDENT_STAGE");
                                    const uint32_t env_st = st_env ? (uint32_t) std::max(0, atoi(st_env)) : 0u;
                                    const char * ah_env = getenv("GGML_CUDA_LSA_STAGE_AHEAD");
                                    const bool ah_on = ah_env == nullptr || atoi(ah_env) > 0;
                                    const char * pf_env = getenv("GGML_CUDA_LSA_PREFETCH");
                                    const bool pf_on = pf_env != nullptr && atoi(pf_env) > 0;
                                    const size_t n_sub_exp = ggml_backend_meta_buft_n_bufts(res_buft);
                                    const size_t n_cards_exp = n_sub_exp > 0 ? n_sub_exp : 1;
                                    for (size_t d = 0; d < n_cards_exp; ++d) {
                                        ggml_backend_buffer_type_t sbuft = n_sub_exp > 0
                                            ? ggml_backend_meta_buft_simple_buft(res_buft, d) : res_buft;
                                        const uint32_t h_d = card_heads[d];
                                        size_t sb = 0;
                                        if (sa_on) {
                                            // Query the CUDA backend for the compiled full-stage stride (ignores global auto-stage when STAGE_ALL is set).
                                            ggml_backend_dev_t sdev_exp = ggml_backend_buft_get_device(sbuft);
                                            auto * shared_b = sdev_exp ? reinterpret_cast<shared_bytes_fn>(ggml_backend_reg_get_proc_address(
                                                ggml_backend_dev_backend_reg(sdev_exp), "ggml_backend_cuda_qsa_resident_shared_bytes")) : nullptr;
                                            if (shared_b) {
                                                ggml_init_params pp = { ggml_tensor_overhead(), nullptr, true };
                                                ggml_context_ptr pctx { ggml_init(pp) };
                                                ggml_new_tensor_1d(pctx.get(), GGML_TYPE_I8, (int64_t) rb * h_d * sj_kvarn_n_groups);
                                                sb = shared_b(sbuft, pctx.get());
                                            } else {
                                                sb = (size_t) sj_kvarn_n_groups * (size_t) rb * h_d;
                                            }
                                        } else if (env_st > 0) {
                                            const size_t copies = (ah_on && !pf_on) ? 2u : 1u;
                                            sb = (size_t) env_st * (size_t) rb * h_d * copies;
                                        }
                                        auto & slot = dryrun_stage_bytes[{ body_ctx, sbuft }];
                                        slot = std::max(slot, sb);
                                    }
                                }
                                if (n_meta_devs > 0) {
                                    body_is_meta_tiered = true;
                                }
                                if (lowbit) {
                                    LLAMA_LOG_WARN("%s: LSA resident layer %u (K%u/V%u record pages%s): %u of %u records on card (%.1f%%), %.1f MiB slots vs %.1f MiB body/card, %.1f MiB pinned\n",
                                        __func__, il, layer_new.sj_kvarn_bits_k, layer_new.sj_kvarn_bits_v,
                                        n_meta_devs > 0 ? ", Meta" : "",
                                        std::min(min_groups, sj_kvarn_n_groups), sj_kvarn_n_groups,
                                        llama_lsa_cfg().resident, max_slot_mib, max_body_mib, total_pinned_mib);
                                } else {
                                    LLAMA_LOG_WARN("%s: LSA resident layer %u%s: %u of %u records' strips on card (%.1f%%), %.1f MiB slots + %.1f MiB meta vs %.1f MiB body/card, %.1f MiB pinned\n",
                                        __func__, il, n_meta_devs > 0 ? " (Meta)" : "",
                                        std::min(min_groups, sj_kvarn_n_groups), sj_kvarn_n_groups,
                                        llama_lsa_cfg().resident, max_slot_mib, max_meta_mib, max_body_mib, total_pinned_mib);
                                }
                            }
                        } else if (llama_log_once(warned)) {
                            LLAMA_LOG_WARN("%s: LLAMA_LSA_RESIDENT: this backend has no %s buffer type; the body stays on the card\n",
                                __func__, lowbit ? "record-page" : "strip");
                        }
                    } else if (llama_log_once(warned)) {
                        LLAMA_LOG_WARN("%s: LLAMA_LSA_RESIDENT: this backend has no %s buffer type; the body stays on the card\n",
                            __func__, lowbit ? "record-page" : "strip");
                    }
                }
            }
            // INKLSA-SJ P2 (LLAMA_INKLSA=1 LLAMA_INKLSA_HOST=1, opt-in): Inkling full-attention record body in mapped
            // pinned host RAM; the sparse far leg reads only the picked records through the host pointer
            if (body_ctx == ctx && llama_inklsa_cfg().host && offload && n_stream == 1 && n_seq_max == 1 && !sj_kvarn_paged && !other &&
                    layer_new.sj_kvarn_bits_k == 4 && layer_new.sj_kvarn_bits_v == 4 &&
                    (model.graph_family() == LLM_ARCH_INKLING2 || model.graph_family() == LLM_ARCH_INKLING2_LOOP) && !hparams.is_swa(il) &&
                    (!hparams.is_lsa_any() || hparams.is_lsa_layer(il)) &&
                    ggml_backend_dev_type(model.dev_layer(il)) == GGML_BACKEND_DEVICE_TYPE_GPU) {
                auto * dev = model.dev_layer(il);
                using host_type_fn = ggml_backend_buffer_type_t (*)(ggml_backend_dev_t);
                auto * get_type = reinterpret_cast<host_type_fn>(ggml_backend_reg_get_proc_address(
                    ggml_backend_dev_backend_reg(dev), "ggml_backend_cuda_inklsa_host_buffer_type"));
                if (auto * hbuft = get_type ? get_type(dev) : nullptr) {
                    body_ctx = ctx_for_buft(hbuft);
                    LLAMA_LOG_WARN("%s: INKLSA_HOST layer %u: SJ-KVaRN body %.2f MiB in pinned host RAM (%s), off the card (sparse decode needs an unrotated F16/Q8_0/Q4_0 SWA window copy, else every step reads the whole body over PCIe)\n",
                        __func__, il, (double) rb*hparams.n_head_kv(il)*sj_kvarn_n_groups/(1024.0*1024.0), ggml_backend_buft_name(hbuft));
                } else {
                    LLAMA_LOG_WARN("%s: LLAMA_INKLSA_HOST: this backend has no INKLSA host buffer type; layer %u body stays on the card\n",
                        __func__, il);
                }
            }
            // fork (SURGE-cache, elastic KV): puts the SJ-KVaRN record pools in per-GPU CUDA VMM buffers across N >= 1 GPUs
            // under -sm layer (>64K plain/dense paths are opt-in via LLAMA_ELASTIC_KV=1; multi-GPU: llama_elastic_kv_cards_ok).
            ggml_backend_dev_t dev_il_elastic = offload ? (dev_override ? dev_override : model.dev_layer(il)) : nullptr;
            // fork (ELASTICMEM): shared record pool is default ON for single-GPU target context (elastic_mu_owner:
            // LLAMA_CONTEXT_TYPE_DEFAULT with n_parallel > 1; off by default on Windows; on 2+ GPUs see llama_elastic_kv_cards_ok).
            // LLAMA_ELASTIC_KV=0 explicitly disables both single-seq and shared elastic KV; LLAMA_ELASTIC_KV_MU=0 also disables shared.
#if defined(_WIN32)
            bool elastic_mu_explicit = false;
            const bool elastic_mu = llama_elastic_kv_mu_enabled(&elastic_mu_explicit);
#else
            const bool elastic_mu = llama_elastic_kv_mu_enabled();
#endif
            const char * elastic_env = getenv("LLAMA_ELASTIC_KV");
            const bool elastic_env_set = elastic_env != nullptr && elastic_env[0] != '\0';
            const bool elastic_on_explicit = elastic_env_set && atoi(elastic_env) != 0;
            const bool elastic_off_explicit = elastic_env_set && atoi(elastic_env) == 0;
            const bool is_mgpu = model.devices.size() > 1;
            const bool elastic_single = n_stream == 1 && n_seq_max == 1 && !sj_kvarn_paged && !sj_kvarn_swa &&
                    sj_kvarn_hkv_local == 0;
            // LLAMA_TSPLIT_SJKV_HEADS: a head-split body stays a plain per-device pool (the elastic pool is not split-aware)
            const bool elastic_mu_eligible = sj_kvarn.elastic_mu_owner && sj_kvarn_paged && sj_kvarn_shared_pool && !sj_kvarn_swa &&
                    sj_kvarn_hkv_local == 0;
            const bool elastic_shared = elastic_mu && elastic_mu_eligible && !elastic_off_explicit &&
                    (!is_mgpu || elastic_on_explicit);
            if (elastic_cards_ok && body_ctx == ctx && offload && (elastic_single || elastic_shared) && !other &&
                    !is_tensor_split_mgpu && !ggml_backend_buft_is_host(buft) &&
                    ggml_backend_dev_type(dev_il_elastic) == GGML_BACKEND_DEVICE_TYPE_GPU) {
                const bool elastic = is_mgpu
                        ? elastic_on_explicit
                        : llama_elastic_kv_auto_enabled_from(
                                elastic_env, ggml_defaults_legacy(), k_elastic_is_win,
                                llama_kv_vmm_pool_enabled(), kv_lend_req, kv_size);
                if (elastic_single ? elastic : elastic_shared) {
                    auto * dev = dev_il_elastic;
                    using elastic_type_fn = ggml_backend_buffer_type_t (*)(ggml_backend_dev_t);
                    auto * get_type = reinterpret_cast<elastic_type_fn>(ggml_backend_reg_get_proc_address(
                        ggml_backend_dev_backend_reg(dev), "ggml_backend_cuda_elastic_buffer_type"));
                    if (auto * ebuft = get_type ? get_type(dev) : nullptr) {
                        body_ctx = ctx_for_buft(ebuft);
                    }
                }
            }
#if defined(_WIN32)
            else if (!ctxs_bufs.no_alloc && !elastic_mu && !elastic_mu_explicit && elastic_mu_eligible &&
                    body_ctx == ctx && offload && !other && !is_tensor_split_mgpu && !ggml_backend_buft_is_host(buft) &&
                    ggml_backend_dev_type(dev_il_elastic) == GGML_BACKEND_DEVICE_TYPE_GPU) {
                static std::atomic<int> win_mu_off_logged{-1};
                if (llama_log_once(win_mu_off_logged)) {
                    LLAMA_LOG_INFO("%s: [ELASTICKV-MU] shared elastic KV pool is off by default on Windows until VMM probe and Windows smoke exist (LLAMA_ELASTIC_KV_MU=1 to opt in)\n", __func__);
                }
            }
#endif
            if (sj_kvarn_hkv_local && body_ctx != ctx && !body_is_meta_tiered) {
                throw std::runtime_error("LLAMA_TSPLIT_SJKV_HEADS does not support this SJ-KVaRN body buffer type yet; set LLAMA_TSPLIT_SJKV_HEADS=0");
            }
            if (sjkv_hkv_local) {
                // one row per group, (group, head) records along it: an axis-0 head split leaves every device a
                // contiguous (group, local head) pool and keeps the host offsets (state, record table) in whole rows
                body = ggml_new_tensor_2d(body_ctx, GGML_TYPE_I8, (int64_t) rb * hparams.n_head_kv(il), sj_kvarn_n_groups);
            } else {
                body = ggml_new_tensor_1d(body_ctx, GGML_TYPE_I8, (int64_t) rb * hparams.n_head_kv(il) * sj_kvarn_n_groups);
            }
            if (!lsa_auto.empty() && lsa_auto.back().il == il && lsa_auto.back().body == nullptr) {
                lsa_auto.back().body = body;
            }
            body->op_params[1] = (int32_t) sj_kvarn.group;
            body->op_params[7] = layer_new.sj_kvarn_body_type;
            ggml_format_name(body, "cache_%ssj_kvarn_l%d", name_tag, il);
            layer_new.body = body;
            layer_new.sj_kvarn_hkv_local = sjkv_hkv_local;
            LLAMA_LOG_INFO("%s: SJ-KVaRN layer %u: D=%u, KV heads=%u, K%u/V%u, %s, staging=%u rows/stream, record=%zu bytes\n",
                    __func__, il, D, hparams.n_head_kv(il), layer_new.sj_kvarn_bits_k, layer_new.sj_kvarn_bits_v,
                    sj_kvarn_swa ? "sliding window" : "sealed body", kv_rows, rb);

            auto wit = sj_wush_host.find((int32_t) il);
            if (wit != sj_wush_host.end()) {
                const int64_t D = hparams.n_embd_head_k(il), H = hparams.n_head_kv(il);
                sj_wush_layer w;
                ggml_tensor ** dst[4] = { &w.aq, &w.ak, &w.av, &w.ao };
                static const char * nm[4] = { "aq", "ak", "av", "ao" };
                for (int j = 0; j < 4; ++j) {
                    *dst[j] = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, D, H);
                    ggml_format_name(*dst[j], "cache_%ssj_wush_%s_l%d", name_tag, nm[j], il);
                }
                sj_wush[(int32_t) il] = w;
            }
        }

        map_layer_ids[il] = layers.size();

        layers.push_back(layer_new);

        // TurboQuant: create rotation matrix tensors (once, shared across layers)
        if (!sj_kvarn.enabled() && turbo_rotation == nullptr &&
            (type_k == GGML_TYPE_TURBO3_0 || type_k == GGML_TYPE_TURBO4_0 || type_k == GGML_TYPE_TURBO2_0 || type_k == GGML_TYPE_TQ6_0 || type_k == GGML_TYPE_TQ5_0)) {
            // The KV-stream buffer is host-backed: WHT ops reading these tensors from it get
            // scheduled on the CPU, round-tripping Q and the FA output over PCIe every layer.
            ggml_context * turbo_ctx = ctx;
            if (kv_stream_buft != nullptr && buft == kv_stream_buft) {
                turbo_ctx = ctx_for_buft(ggml_backend_dev_buffer_type(kv_stream_dev));
                if (!turbo_ctx) {
                    throw std::runtime_error("failed to create ggml context for turbo rotation tensors");
                }
            }
            turbo_rotation = ggml_new_tensor_2d(turbo_ctx, GGML_TYPE_F32, 128, 128);
            ggml_format_name(turbo_rotation, "turbo_rotation");  // R^T
            turbo_rotation_inv = ggml_new_tensor_2d(turbo_ctx, GGML_TYPE_F32, 128, 128);
            ggml_format_name(turbo_rotation_inv, "turbo_rotation_inv");  // R

            // InnerQ: per-channel scale_inv tensor (128 floats, initialized to all 1.0)
            turbo_innerq_scale_inv = ggml_new_tensor_1d(turbo_ctx, GGML_TYPE_F32, INNERQ_MAX_CHANNELS);
            ggml_format_name(turbo_innerq_scale_inv, "turbo_innerq_scale_inv");
        }
    }

    if (clock_summary_layers > 0 && !no_alloc) {
        constexpr double mib_div = 1024.0 * 1024.0;
        const std::string freed_desc = !clock_summary_spills
            ? format("all context fits in GPU pages; host spill starts above %u cells", sj_kvarn.resident_cells)
            : (clock_summary_freed_b > 0.0
                ? format("%.1f MiB VRAM freed vs all-GPU body", clock_summary_freed_b / mib_div)
                : format("host spill starts above %u cells", sj_kvarn.resident_cells));
        if (!sj_kvarn.draft) {
            LLAMA_LOG_WARN("%s: QSA CLOCK host KV paging active across %u layer(s): %u hot cells in shared GPU pool "
                "(%zu four-cell pages + %u staging rows, %.1f MiB VRAM), %.1f MiB pinned body in host RAM (%s)\n",
                __func__, clock_summary_layers, sj_kvarn.resident_cells, clock_summary_pages, clock_summary_kv_rows,
                clock_summary_res_b / mib_div, clock_summary_pinned_b / mib_div, freed_desc.c_str());
        } else {
            LLAMA_LOG_INFO("%s: QSA CLOCK host KV paging active on draft (%u layer(s)): %u hot cells in shared GPU pool, "
                "%.1f MiB VRAM, %.1f MiB pinned host RAM\n",
                __func__, clock_summary_layers, sj_kvarn.resident_cells,
                clock_summary_res_b / mib_div, clock_summary_pinned_b / mib_div);
        }
    }

    if (n_sjkv_split > 0) {
        sj_kvarn_mixed_split = n_sjkv_split < n_sjkv_layers;
        if (sjkv_is_mtp_draft) {
            if (!no_alloc) {
                if (!sj_kvarn_mixed_split) {
                    LLAMA_LOG_INFO("%s: LLAMA_TSPLIT_MTP_SJKV_HEADS: %u MTP SJ-KVaRN layer(s) split by KV heads, %u of %u KV heads per device (LLAMA_TSPLIT_MTP_SJKV_HEADS=0 disables)\n",
                            __func__, n_sjkv_split, sj_kvarn_hkv_local, hparams.n_head_kv(layers[0].il));
                } else {
                    std::string rep_ids;
                    for (const auto & layer : layers) {
                        if (layer.sj_kvarn_hkv_local == 0) {
                            if (!rep_ids.empty()) {
                                rep_ids += ",";
                            }
                            rep_ids += std::to_string(layer.il);
                        }
                    }
                    LLAMA_LOG_INFO("%s: LLAMA_TSPLIT_MTP_SJKV_HEADS: %u of %u MTP SJ-KVaRN layer(s) split by KV heads, %u of %u KV heads per device (%u layer(s) kept replicated: %s; LLAMA_TSPLIT_MTP_SJKV_HEADS=0 disables)\n",
                            __func__, n_sjkv_split, n_sjkv_layers, sj_kvarn_hkv_local, hparams.n_head_kv(layers[0].il), n_sjkv_layers - n_sjkv_split, rep_ids.c_str());
                }
            }
        } else if (!sj_kvarn_mixed_split) {
            LLAMA_LOG_INFO("%s: LLAMA_TSPLIT_SJKV_HEADS: %u SJ-KVaRN layers split by KV heads, %u of %u KV heads per device\n",
                    __func__, n_sjkv_split, sj_kvarn_hkv_local, hparams.n_head_kv(layers[0].il));
        } else {
            std::string rep_ids;
            for (const auto & layer : layers) {
                if (layer.sj_kvarn_hkv_local == 0) {
                    if (!rep_ids.empty()) {
                        rep_ids += ",";
                    }
                    rep_ids += std::to_string(layer.il);
                }
            }
            LLAMA_LOG_INFO("%s: LLAMA_TSPLIT_SJKV_HEADS: %u of %u SJ-KVaRN layers split by KV heads, %u of %u KV heads per device (%u layer(s) kept replicated: %s)\n",
                    __func__, n_sjkv_split, n_sjkv_layers, sj_kvarn_hkv_local, hparams.n_head_kv(layers[0].il), n_sjkv_layers - n_sjkv_split, rep_ids.c_str());
        }
    } else if (!no_alloc && sjkv_is_mtp_draft && !sjkv_draft_on_single_dev && n_sjkv_layers > 0 &&
            model.split_mode() == LLAMA_SPLIT_MODE_TENSOR && model.get_split_state_ud.n_devices > 1) {
        if (llama_tsplit_mtp_sjkv_heads_env() == 0 && llama_tsplit_sjkv_heads_enabled(model)) {
            LLAMA_LOG_INFO("%s: LLAMA_TSPLIT_MTP_SJKV_HEADS=0: MTP SJ-KVaRN attention runs replicated on every device\n", __func__);
        } else if (llama_tsplit_mtp_sjkv_heads_env() == 1 && !llama_tsplit_sjkv_heads_enabled(model)) {
            LLAMA_LOG_WARN("%s: LLAMA_TSPLIT_MTP_SJKV_HEADS=1 ignored because trunk SJ-KVaRN KV head split is off (LLAMA_TSPLIT_SJKV_HEADS=0 or vetoed)\n", __func__);
        }
    }

    if (sj_kvarn.enabled()) {
        sj_kvarn_seal_iters = llama_sj_kvarn_seal_iters();
    }

    // SJ-KVaRN fused write rotation (#139, GGML_SJKVARN_FUSED_ROT): the TQ6_0 ring/sink write applies the SJ-KVaRN
    // Hadamard itself, so the graph drops its standalone K/V GGML_OP_TURBO_WHT nodes. Needs a backend kernel
    // for the fused SET_ROWS on every device that holds a layer; otherwise the unfused path stays. q8_0 rows only beside a separate F16 sink:
    // without one the write takes the rotation, the one by position, norm and bias together (GGML_CUDA_AMP_SJP_ROWS), from the unfused nodes.
    if (!sj_wush.empty()) {
        LLAMA_LOG_INFO("%s: SJ-KVaRN WUSH transform active on %zu layers: fused write rotation off\n", __func__, sj_wush.size());
    }
    if (sj_kvarn.enabled() && sj_wush.empty() && type_k == type_v &&
            (type_k == GGML_TYPE_TQ6_0 || (type_k == GGML_TYPE_Q8_0 && sj_kvarn.sink_type == GGML_TYPE_F16)) &&
            llama_sj_kvarn_fused_rot_switch()) {
        sj_kvarn_fused_rot_on = true;
        const int group = sj_kvarn_rot_group();
        for (const auto & layer : layers) {
            const int64_t ne0 = layer.k->ne[0];
            if (ne0 % group != 0 || (layer.sj_kvarn_hkv_local != 0 && ((int64_t) layer.sj_kvarn_hkv_local * hparams.n_embd_head_k(layer.il)) % group != 0)) {
                sj_kvarn_fused_rot_on = false;
                break;
            }
            if (!offload) { continue; }
            ggml_backend_dev_t dev = dev_override ? dev_override : model.dev_layer(layer.il);
            if (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU) { continue; }
            ggml_init_params params = { 4*ggml_tensor_overhead(), NULL, true };
            ggml_context_ptr tctx { ggml_init(params) };
            ggml_tensor * dst = ggml_new_tensor_2d(tctx.get(), type_k, ne0, 2);
            ggml_tensor * src = ggml_new_tensor_2d(tctx.get(), GGML_TYPE_F32, ne0, 1);
            ggml_tensor * idx = ggml_new_tensor_1d(tctx.get(), GGML_TYPE_I64, 1);
            if (!ggml_backend_dev_supports_op(dev, ggml_set_rows_sj_kvarn_rot(tctx.get(), dst, src, idx, group))) {
                LLAMA_LOG_WARN("%s: SJ-KVaRN fused write rotation (%s) not supported on %s, using the unfused path\n",
                        __func__, ggml_type_name(type_k), ggml_backend_dev_name(dev));
                sj_kvarn_fused_rot_on = false;
                break;
            }
        }
        LLAMA_LOG_INFO("%s: SJ-KVaRN K/V rotation (%s) %s the cache write (GGML_SJKVARN_FUSED_ROT)\n",
                __func__, ggml_type_name(type_k), sj_kvarn_fused_rot_on ? "fused into" : "NOT fused into");
    }

    if (sj_kvarn.enabled() && llama_inkkv_kunrot_switch() && (model.graph_family() == LLM_ARCH_INKLING2 || model.graph_family() == LLM_ARCH_INKLING2_LOOP)) {
        const bool tq6_ok = llama_inkkv_kunrot_tq6_ring();
        if ((!tq6_ok && (type_k == GGML_TYPE_TQ6_0 || type_v == GGML_TYPE_TQ6_0)) || !sj_wush.empty() || sj_kvarn.body_type == GGML_TYPE_TURBO4_0) {
            throw std::runtime_error("LLAMA_INKKV_KUNROT needs a q8_0/f16 SJ-KVaRN staging ring (=2: TQ6 ring, K coded raw) and the plain Hadamard body");
        }
        sj_kvarn_kunrot_on = true;
        LLAMA_LOG_INFO("%s: SJ-KVaRN K stored un-rotated, V rotated (LLAMA_INKKV_KUNROT, candidate A, %s ring)\n", __func__, ggml_type_name(type_k));
    }

    if (cow_alias && sj_kvarn.enabled() && !sj_kvarn_fused_rot_on) {
        throw std::runtime_error("CUDA KV CoW requires fused SJ-KVaRN staging writes");
    }

    if (reuse) {
        LLAMA_LOG_DEBUG("%s: reusing layers:\n", __func__);

        for (uint32_t il = 0; il < n_layer; il++) {
            const int32_t il_reuse = reuse(il);

            if (il_reuse < 0) {
                LLAMA_LOG_DEBUG("%s: - layer %3d: no reuse\n", __func__, il);
                continue;
            }

            if (filter && !filter(il)) {
                LLAMA_LOG_DEBUG("%s: - layer %3d: filtered\n", __func__, il);
                continue;
            }

            GGML_ASSERT(map_layer_ids.find(il_reuse) != map_layer_ids.end());

            map_layer_ids[il] = map_layer_ids[il_reuse];

            LLAMA_LOG_DEBUG("%s: - layer %3d: reuse layer %d, is_swa = %d\n", __func__, il, il_reuse, hparams.is_swa(il));
        }
    }

    struct alloc_item {
        ggml_backend_buffer_type_t buft;
        ggml_context_ptr ctx;
        std::vector<std::pair<ggml_backend_dev_t, uint32_t>> stage_devs; // per-layout exact auto-stage budgets
    };
    std::vector<alloc_item> alloc_list;
    for (auto & [b, c] : ctx_map) {
        std::vector<std::pair<ggml_backend_dev_t, uint32_t>> item_stages;
        if (!ctxs_bufs.no_alloc && llama_buft_is_lsa_page(b)) {
            const size_t n_sub = ggml_backend_meta_buft_n_bufts(b);
            if (n_sub > 0) {
                for (size_t d = 0; d < n_sub; ++d) {
                    ggml_backend_buffer_type_t sb = ggml_backend_meta_buft_simple_buft(b, d);
                    if (llama_buft_is_lsa_page(sb)) {
                        item_stages.emplace_back(ggml_backend_buft_get_device(sb), 0u);
                    }
                }
            } else {
                item_stages.emplace_back(ggml_backend_buft_get_device(b), 0u);
            }
        }
        alloc_list.push_back({ b, std::move(c), std::move(item_stages) });
    }
    // LLAMA_LSA_RESIDENT=auto: size the slots per physical card now that the rest of the cache is known
    const size_t base_alloc_count = alloc_list.size();
    int64_t lsa_auto_host_used  = resident_host_planned;
    bool    lsa_auto_any_res    = false;
    double  lsa_auto_keep_cap   = 0.0;
    std::map<ggml_backend_dev_t, int64_t> lsa_auto_vram_used;
    auto parse_free_mib_override = [](size_t card_idx) -> double {
        const char * fm = getenv("LLAMA_LSA_RESIDENT_FREE_MIB");
        if (!fm || !*fm) {
            return -1.0;
        }
        // Single value applies to every card; comma-separated values apply per card index (last repeats if shorter).
        const char * p = fm;
        double val = -1.0;
        for (size_t i = 0; ; ++i) {
            char * end = nullptr;
            const double v = strtod(p, &end);
            if (end == p) {
                break;
            }
            val = v;
            if (i == card_idx || *end != ',') {
                break;
            }
            p = end + 1;
        }
        return val;
    };
    for (auto & key_ctx : lsa_auto_ctx) {
        // plain references (not a structured binding): the lambdas below capture key, which is C++20 for a binding
        auto & key  = key_ctx.first;
        auto & dctx = key_ctx.second;
        constexpr double MiB = 1024.0*1024.0;
        const auto & lc = llama_lsa_cfg();
        ggml_backend_dev_t dev = key.dev;
        std::vector<const lsa_auto_layer *> L;
        for (const auto & e : lsa_auto) {
            if (e.key.dev == key.dev && e.key.page == key.page && e.key.rb == key.rb && e.key.card_heads == key.card_heads) {
                GGML_ASSERT(e.body != nullptr);
                L.push_back(&e);
            }
        }
        GGML_ASSERT(!L.empty());
        const auto & e0 = *L[0];
        const char * stage_all_env = getenv("GGML_CUDA_LSA_RESIDENT_STAGE_ALL");
        const bool stage_all = stage_all_env && atoi(stage_all_env) > 0;
        using page_type_fn      = ggml_backend_buffer_type_t (*)(ggml_backend_dev_t, size_t, uint32_t, uint32_t);
        using strip_type_fn     = ggml_backend_buffer_type_t (*)(ggml_backend_dev_t, size_t, uint32_t);
        using dev_bytes_fn      = size_t (*)(ggml_backend_buffer_type_t, const ggml_tensor *);
        using set_stage_fn      = void (*)(uint32_t);
        using set_stage_dev_fn  = void (*)(ggml_backend_dev_t, uint32_t);
        const char * proc_name = key.page ? "ggml_backend_cuda_qsa_page_buffer_type" : "ggml_backend_cuda_qsa_strip_buffer_type";

        auto fit_one_card = [&](ggml_backend_dev_t sdev, size_t card_idx, bool is_meta, uint32_t h_d,
                double & out_keep_cap, int64_t & out_vram_bytes, int64_t & out_body_bytes,
                int64_t & out_host_bytes, uint32_t & out_stage_records, size_t & out_dryrun_stage_bytes,
                uint32_t & out_res_groups) -> ggml_backend_buffer_type_t {
            out_keep_cap           = 0.0;
            out_vram_bytes         = 0;
            out_body_bytes         = 0;
            out_host_bytes         = 0;
            out_stage_records      = 0;
            out_dryrun_stage_bytes = 0;
            out_res_groups         = sj_kvarn_n_groups;
            const size_t stride_d = key.rb * h_d;
            void * fn = ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(sdev), proc_name);
            auto make_buft = [&](uint32_t g) -> ggml_backend_buffer_type_t {
                if (!fn) {
                    return nullptr;
                }
                return key.page ? reinterpret_cast<page_type_fn>(fn)(sdev, stride_d, g, h_d)
                                : reinterpret_cast<strip_type_fn>(fn)(sdev, stride_d, g);
            };
            auto * dev_bytes = reinterpret_cast<dev_bytes_fn>(ggml_backend_reg_get_proc_address(
                ggml_backend_dev_backend_reg(sdev), "ggml_backend_cuda_qsa_resident_device_bytes"));
            llama_lsa_resident_fit_in in;
            in.host_floor = resident_host_floor;
            int64_t per_rec = 0, fixed_layer = 0;
            if (dev_bytes) {
                // Probe 1 and 2 slots using a slice-sized tensor matching card d's local stride * n_groups
                ggml_init_params pp = { ggml_tensor_overhead(), nullptr, true };
                ggml_context_ptr pctx { ggml_init(pp) };
                ggml_tensor * probe_d = ggml_new_tensor_1d(pctx.get(), GGML_TYPE_I8, (int64_t) stride_d * sj_kvarn_n_groups);
                auto * b1 = make_buft(1);
                auto * b2 = make_buft(2);
                if (b1 && b2) {
                    const int64_t d1 = (int64_t) dev_bytes(b1, probe_d), d2 = (int64_t) dev_bytes(b2, probe_d);
                    per_rec = d2 - d1;
                    fixed_layer = d1 - per_rec;
                    // Full-stage reports use the aligned layout; its five slot maps also grow past 64 records.
                    if (key.page && stage_all) per_rec += 5*sizeof(int32_t);
                }
            }
            in.body_bytes  = (int64_t) stride_d * (int64_t) sj_kvarn_n_groups * (int64_t) L.size();
            in.slots_full  = per_rec*(int64_t) sj_kvarn_n_groups*(int64_t) L.size();
            in.fixed_bytes = fixed_layer*(int64_t) L.size();
            for (size_t ai = 0; ai < base_alloc_count; ++ai) {
                auto & item = alloc_list[ai];
                auto * b = item.buft;
                auto & c = item.ctx;
                ggml_backend_dev_t bdev = ggml_backend_buft_get_device(b);
                if ((bdev == sdev || (is_meta && bdev == dev)) && !ggml_backend_buft_is_host(b) &&
                        !llama_buft_is_meta_host(b) && !llama_buft_is_split_body(b)) {
                    in.other_bytes += (int64_t) ggml_backend_alloc_ctx_tensors_from_buft_size(c.get(), b);
                }
            }
            in.other_bytes += lsa_auto_vram_used[sdev];
            size_t dfree = 0, dtotal = 0;
            ggml_backend_dev_memory(sdev, &dfree, &dtotal);
            in.free_bytes = (int64_t) dfree;
            const double fm_override = parse_free_mib_override(card_idx);
            if (fm_override >= 0.0) { // test hook: emulate a smaller card's free VRAM
                in.free_bytes = (int64_t) (fm_override * MiB);
            }
            in.dry_run = ctxs_bufs.no_alloc;
            int64_t measured = 0;
            if (!in.dry_run) {
                measured = llama_lsa_measured_compute(sdev);
                if (measured == 0 && is_meta) {
                    measured = llama_lsa_measured_compute(dev);
                }
            }
            const auto rv = llama_lsa_resident_reserve((int64_t) (lc.resident_reserve_mib*MiB), (int64_t) (lc.resident_compute_mib*MiB),
                lc.resident_reserve_set, lc.resident_compute_set, measured,
                lc.resident_margin_mib >= 0.0 ? (int64_t) (lc.resident_margin_mib*MiB) : -1);
            in.reserve_bytes = rv.reserve_bytes;
            in.compute_bytes = rv.compute_bytes;
            in.target_share  = lc.resident_target/100.0;
            {
                const int64_t kv = (int64_t) sj_kvarn_n_groups*sj_kvarn.group;
                const double fs = lc.keep_frac_sched(kv);
                const double f  = fs >= 0.0 ? fs : lc.keep_frac_for((int) e0.il);
                const int64_t need_keep = lc.adapt ? lc.keep_min_cells : (f > 0.0 ? (int64_t) (f*kv) : lc.keep);
                const int64_t need = std::min<int64_t>(kv, need_keep + lc.window + lc.sinks);
                in.need_share = std::min(1.0, 1.25*(double) need/(double) std::max<int64_t>(1, kv));
                in.keep_fit       = lc.resident_keep_fit;
                in.keep_min       = lc.resident_keep_min;
                in.keep_min_cells = lc.keep_min_cells;
                in.kv_size        = kv;
                in.keep_now       = std::min(1.0, (double) need_keep/(double) std::max<int64_t>(1, kv));
                in.fixed_share    = (double) (lc.window + lc.sinks)/(double) std::max<int64_t>(1, kv);
            }
            auto * set_stage_dev = reinterpret_cast<set_stage_dev_fn>(ggml_backend_reg_get_proc_address(
                ggml_backend_dev_backend_reg(sdev), "ggml_backend_cuda_lsa_resident_set_stage_dev"));
            auto * set_stage = reinterpret_cast<set_stage_fn>(ggml_backend_reg_get_proc_address(
                ggml_backend_dev_backend_reg(sdev), "ggml_backend_cuda_lsa_resident_set_stage"));
            const char * stage_env = getenv("GGML_CUDA_LSA_RESIDENT_STAGE");
            const int64_t env_stage_n = stage_env ? (int64_t) std::max(0, atoi(stage_env)) : -1;
            const char * ahead_env = getenv("GGML_CUDA_LSA_STAGE_AHEAD");
            const bool ahead_on = ahead_env == nullptr || atoi(ahead_env) > 0;
            const char * pf_env = getenv("GGML_CUDA_LSA_PREFETCH");
            const bool prefetch_on = pf_env != nullptr && atoi(pf_env) > 0;
            int64_t explicit_stage_bytes = 0;
            if (key.page && (set_stage_dev || set_stage) && (lc.resident_stage_auto || stage_all)) {
                in.stage_auto      = true;
                in.stage_all       = stage_all;
                in.records         = (int64_t) sj_kvarn_n_groups;
                in.stage_rec_bytes = (int64_t) stride_d;
                // GGML_CUDA_LSA_STAGE_AHEAD (ggml-cuda, default on, =0 off): a second stage of the same size (off under STAGE_ALL or PREFETCH)
                in.stage_copies = (!stage_all && ahead_on && !prefetch_on) ? 2 : 1;
                if (stage_all) {
                    // Query the CUDA backend's compiled full-stage record stride (honors GGML_CUDA_LSA_STAGE_STRIPS_KERNEL).
                    using shared_bytes_fn = size_t (*)(ggml_backend_buffer_type_t, const ggml_context *);
                    auto * shared_b = reinterpret_cast<shared_bytes_fn>(ggml_backend_reg_get_proc_address(
                        ggml_backend_dev_backend_reg(sdev), "ggml_backend_cuda_qsa_resident_shared_bytes"));
                    auto * b1_stage = make_buft(1);
                    if (shared_b && b1_stage) {
                        ggml_init_params pp = { ggml_tensor_overhead(), nullptr, true };
                        ggml_context_ptr p1ctx { ggml_init(pp) };
                        ggml_new_tensor_1d(p1ctx.get(), GGML_TYPE_I8, (int64_t) stride_d);
                        const size_t sb1 = shared_b(b1_stage, p1ctx.get());
                        if (sb1 > 0) {
                            in.stage_rec_bytes = (int64_t) sb1;
                        }
                    }
                }
            } else if (key.page && !stage_all && env_stage_n > 0) {
                // Explicit GGML_CUDA_LSA_RESIDENT_STAGE disables resident_stage_auto; charge it as a resident-only fixed
                // cost so it is subtracted from the slot budget when residency turns on without blocking non-resident fit.
                const int64_t copies = (ahead_on && !prefetch_on) ? 2 : 1;
                const int64_t unit = (int64_t) stride_d * copies;
                if (unit > 0 && env_stage_n <= std::numeric_limits<int64_t>::max() / unit) {
                    explicit_stage_bytes = env_stage_n * unit;
                    in.fixed_bytes += explicit_stage_bytes;
                }
            }
            const int64_t host_avail_now = read_host_mem_avail();
            if (host_avail_now >= 0) {
                in.host_avail = std::max<int64_t>(0, host_avail_now - lsa_auto_host_used);
            }
            const auto r = llama_lsa_resident_fit(in);
            out_keep_cap   = r.keep_cap;
            out_body_bytes = in.body_bytes;
            uint32_t groups = r.on ? (uint32_t) std::min<double>(sj_kvarn_n_groups, std::max(1.0, std::floor(r.share*sj_kvarn_n_groups))) : 0;
            ggml_backend_buffer_type_t res_buft = r.on && groups < sj_kvarn_n_groups ? make_buft(groups) : nullptr;
            if (r.on && groups >= sj_kvarn_n_groups) {
                res_buft = nullptr; // every record would have a slot: plain card body is the same bytes, no host master
            }
            if (res_buft && !in.dry_run && !llama_kv_resident_host_admit(in.body_bytes, resident_host_guard)) {
                // another context (or an earlier pick) already holds the host RAM this master would need: keep the body on the card
                LLAMA_LOG_WARN("%s: LLAMA_LSA_RESIDENT=auto %s: pinned host master %.0f MiB refused by the shared host RAM admission; body stays on the card\n",
                    __func__, ggml_backend_dev_name(sdev), in.body_bytes/MiB);
                res_buft = nullptr;
            }
            if (res_buft && in.dry_run && key.page) {
                if (in.stage_all && r.stage_records > 0) {
                    out_dryrun_stage_bytes = (size_t) r.stage_records * (size_t) in.stage_rec_bytes;
                } else if (explicit_stage_bytes > 0) {
                    out_dryrun_stage_bytes = (size_t) explicit_stage_bytes;
                } else if (r.stage_records > 0) {
                    out_dryrun_stage_bytes = (size_t) r.stage_records * (size_t) in.stage_rec_bytes * (size_t) in.stage_copies;
                }
            }
            if (res_buft && in.stage_all) {
                LLAMA_LOG_WARN("%s: LSA full stage (%s): %lld records, %.1f MiB shared on the card; decode never reads host KV\n",
                    __func__, ggml_backend_dev_name(sdev), (long long) r.stage_records, r.stage_records*in.stage_rec_bytes/MiB);
            }
            if (res_buft && r.stage_records > 0 && (set_stage_dev || set_stage) && !in.dry_run && !in.stage_all) {
                out_stage_records = (uint32_t) r.stage_records;
            }
            char rvbuf[256];
            char mgbuf[96] = "";
            if (rv.margin_set) {
                snprintf(mgbuf, sizeof(mgbuf), ", margin %.0f MiB from %s", rv.margin_bytes/MiB,
                    lc.resident_margin_from.empty() ? "LLAMA_LSA_RESIDENT_MARGIN_MIB" : lc.resident_margin_from.c_str());
            }
            if (rv.measured) {
                snprintf(rvbuf, sizeof(rvbuf), "reserve %.0f / compute %.0f MiB from the memory-check pass's %.0f MiB compute buffer%s; ",
                    rv.reserve_bytes/MiB, rv.compute_bytes/MiB, measured/MiB, mgbuf);
            } else {
                snprintf(rvbuf, sizeof(rvbuf), "reserve %.0f / compute %.0f MiB (%s%s); ", rv.reserve_bytes/MiB, rv.compute_bytes/MiB,
                    measured > 0 ? "set by env" : "defaults, no memory-check measurement", mgbuf);
            }
            LLAMA_LOG_WARN("%s: LLAMA_LSA_RESIDENT=auto %s%s: %s%s -> %s (%zu layers, %u heads, %u of %u %s per layer, %.0f MiB card, %.0f MiB pinned)\n",
                __func__, ggml_backend_dev_name(sdev), is_meta ? " (Meta)" : "", rvbuf, r.why.c_str(),
                res_buft ? "resident" : "bodies on the card", L.size(), h_d,
                res_buft ? groups : sj_kvarn_n_groups, sj_kvarn_n_groups, key.page ? "records" : "record strip groups",
                (res_buft ? (double) r.card_bytes : (double) in.body_bytes)/MiB, res_buft ? in.body_bytes/MiB : 0.0);
            if (res_buft) {
                out_host_bytes = in.body_bytes;
                out_vram_bytes = r.card_bytes;
                out_res_groups = groups;
                lsa_auto_host_used += in.body_bytes;
            } else {
                out_vram_bytes = in.body_bytes;
            }
            lsa_adapt_reserve_bytes = std::max(lsa_adapt_reserve_bytes, rv.margin_bytes / 2);
            lsa_adapt_span_bytes    = std::max(lsa_adapt_span_bytes, in.body_bytes);
            return res_buft;
        };

        const size_t n_meta_devs = ggml_backend_meta_dev_n_devs(dev);
        if (n_meta_devs > 0) {
            std::vector<ggml_backend_buffer_type_t> card_bufts;
            std::vector<ggml_backend_dev_t> card_sdevs;
            std::vector<int64_t> card_vram;
            std::vector<int64_t> card_body;
            std::vector<uint32_t> card_stage;
            std::vector<size_t> card_dryrun_stage;
            card_bufts.reserve(n_meta_devs);
            card_sdevs.reserve(n_meta_devs);
            card_vram.reserve(n_meta_devs);
            card_body.reserve(n_meta_devs);
            card_stage.reserve(n_meta_devs);
            card_dryrun_stage.reserve(n_meta_devs);
            bool any_card_res = false;
            double min_keep_cap = 0.0;
            int64_t group_host_added = 0;
            uint32_t min_groups_meta = sj_kvarn_n_groups;
            for (size_t d = 0; d < n_meta_devs; ++d) {
                ggml_backend_dev_t sdev = ggml_backend_meta_dev_simple_dev(dev, d);
                double kc = 0.0;
                int64_t vram_d = 0, body_d = 0, host_d = 0;
                uint32_t stage_d = 0, groups_d = sj_kvarn_n_groups;
                size_t dryrun_stage_d = 0;
                ggml_backend_buffer_type_t rbuft = fit_one_card(sdev, d, true, key.card_heads[d], kc, vram_d, body_d, host_d, stage_d, dryrun_stage_d, groups_d);
                if (kc > 0.0 && (min_keep_cap == 0.0 || kc < min_keep_cap)) {
                    min_keep_cap = kc;
                }
                if (rbuft) {
                    min_groups_meta = std::min(min_groups_meta, groups_d);
                }
                card_sdevs.push_back(sdev);
                card_vram.push_back(vram_d);
                card_body.push_back(body_d);
                card_stage.push_back(stage_d);
                card_dryrun_stage.push_back(dryrun_stage_d);
                group_host_added += host_d;
                if (rbuft) {
                    any_card_res = true;
                    card_bufts.push_back(rbuft);
                } else {
                    card_bufts.push_back(ggml_backend_dev_buffer_type(sdev));
                }
            }
            ggml_backend_buffer_type_t chosen_buft = e0.card_buft;
            bool meta_ok = true;
            if (any_card_res) {
                ggml_backend_buffer_type_t meta_res_buft = ggml_backend_meta_buffer_type_from_simple(dev, card_bufts.data(), n_meta_devs);
                if (meta_res_buft) {
                    chosen_buft = meta_res_buft;
                    lsa_auto_any_res = true;
                } else {
                    LLAMA_LOG_WARN("%s: LLAMA_LSA_RESIDENT=auto %s: failed to wrap per-card resident buffer types; bodies stay on the card\n",
                        __func__, ggml_backend_dev_name(dev));
                    lsa_auto_host_used -= group_host_added;
                    llama_kv_resident_host_release(group_host_added, resident_host_guard);
                    meta_ok = false;
                }
            }
            std::vector<std::pair<ggml_backend_dev_t, uint32_t>> item_stages;
            for (size_t d = 0; d < n_meta_devs; ++d) {
                ggml_backend_dev_t sdev = card_sdevs[d];
                lsa_auto_vram_used[sdev] += meta_ok ? card_vram[d] : card_body[d];
                if (key.page && !ctxs_bufs.no_alloc && !stage_all) {
                    item_stages.emplace_back(sdev, meta_ok ? card_stage[d] : 0u);
                }
                if (meta_ok && ctxs_bufs.no_alloc && llama_buft_is_split_body(card_bufts[d])) {
                    dryrun_stage_bytes[{ dctx.get(), card_bufts[d] }] = card_dryrun_stage[d];
                }
            }
            if (meta_ok && min_keep_cap > 0.0 && (lsa_auto_keep_cap == 0.0 || min_keep_cap < lsa_auto_keep_cap)) {
                lsa_auto_keep_cap = min_keep_cap;
            }
            if (meta_ok && any_card_res && min_groups_meta < sj_kvarn_n_groups) {
                const int64_t rt = (int64_t) min_groups_meta * sj_kvarn.group;
                lsa_res_tokens_min = lsa_res_tokens_min < 0 ? rt : std::min(lsa_res_tokens_min, rt);
            }
            alloc_list.push_back({ chosen_buft, std::move(dctx), std::move(item_stages) });
        } else {
            double kc = 0.0;
            int64_t vram_0 = 0, body_0 = 0, host_0 = 0;
            uint32_t stage_0 = 0, groups_0 = sj_kvarn_n_groups;
            size_t dryrun_stage_0 = 0;
            ggml_backend_buffer_type_t res_buft = fit_one_card(dev, 0, false, key.card_heads[0], kc, vram_0, body_0, host_0, stage_0, dryrun_stage_0, groups_0);
            lsa_auto_vram_used[dev] += vram_0;
            std::vector<std::pair<ggml_backend_dev_t, uint32_t>> item_stages;
            if (key.page && !ctxs_bufs.no_alloc && !stage_all) {
                item_stages.emplace_back(dev, stage_0);
            }
            if (res_buft && ctxs_bufs.no_alloc) {
                dryrun_stage_bytes[{ dctx.get(), res_buft }] = dryrun_stage_0;
            }
            if (kc > 0.0 && (lsa_auto_keep_cap == 0.0 || kc < lsa_auto_keep_cap)) {
                lsa_auto_keep_cap = kc;
            }
            if (res_buft && groups_0 < sj_kvarn_n_groups) {
                const int64_t rt = (int64_t) groups_0 * sj_kvarn.group;
                lsa_res_tokens_min = lsa_res_tokens_min < 0 ? rt : std::min(lsa_res_tokens_min, rt);
            }
            lsa_auto_any_res = lsa_auto_any_res || res_buft != nullptr;
            alloc_list.push_back({ res_buft ? res_buft : e0.card_buft, std::move(dctx), std::move(item_stages) });
        }
    }

    lsa_res_auto_off = !lsa_auto_ctx.empty() && !lsa_auto_any_res;
    if (lsa_auto_any_res && !ctxs_bufs.no_alloc) {
        lsa_has_resident = true;
    }

    // allocate interleaved VMM KV pool slabs (0 MiB physical VRAM mapped at boot)
    for (auto & sb : vmm_slabs_build) {
        llama_vmm_first_ranges_guard first_guard(sb.ebuft, nullptr, nullptr, 0);
        ggml_backend_buffer_t buf = ctxs_bufs.emplace(std::move(sb.ctx), sb.ebuft, "kv vmm pool");
        vmm_kv_slab slab;
        slab.dev           = sb.dev;
        slab.buf           = buf;
        slab.slab_tensor   = sb.slab_tensor;
        slab.cell_stride   = sb.plan.cell_stride;
        slab.stream_stride = sb.plan.stream_stride;
        slab.kv_rows       = sb.plan.kv_rows;
        slab.mapped_cells.assign(n_stream, 0);
        vmm_slabs.push_back(std::move(slab));
        LLAMA_LOG_INFO("%s: %10s KV VMM pool slab = %8.2f MiB reserved (0.00 MiB mapped at boot, %zu layers, cell_stride=%zu B)\n",
                __func__, ggml_backend_buffer_name(buf), ggml_backend_buffer_get_size(buf)/1024.0/1024.0,
                sb.plan.layers.size(), sb.plan.cell_stride);
    }
    if (!vmm_slabs.empty()) {
        LLAMA_LOG_WARN("%s: [VMMKVPOOL] interleaved VMM KV pool on: %.2f/%.2f MiB mapped at boot across %zu slab(s), %u stream(s) (LLAMA_KV_VMM_POOL=1)\n",
                __func__, vmm_pool_mapped_bytes() / (1024.0 * 1024.0), vmm_pool_reserved_bytes() / (1024.0 * 1024.0),
                vmm_slabs.size(), n_stream);
    }

    // allocate dedicated lazy per-stream SJ-KVaRN staging VMM buffers (0 MiB mapped at boot)
    for (auto & [dev, ent] : sj_lazy_ctx_map) {
        if (ggml_get_first_tensor(ent.ctx.get()) == nullptr) {
            continue;
        }
        ggml_context * raw_ctx = ent.ctx.get();
        llama_vmm_first_ranges_guard sj_lazy_guard(ent.ebuft, nullptr, nullptr, 0);
        ggml_backend_buffer_t buf = ctxs_bufs.emplace(std::move(ent.ctx), ent.ebuft, "kv sj staging vmm");
        if (buf != nullptr && llama_vmm_buf_proc(buf, "ggml_backend_cuda_elastic_set_ranges") != nullptr) {
            sj_lazy_vmm_buf lb;
            lb.dev = dev;
            lb.buf = buf;
            lb.mapped_streams.assign(n_stream, 0);
            for (ggml_tensor * t = ggml_get_first_tensor(raw_ctx); t != nullptr; t = ggml_get_next_tensor(raw_ctx, t)) {
                if (t->view_src != nullptr || t->buffer != buf || t->ne[2] != (int64_t) n_stream) {
                    continue;
                }
                lb.tensors.push_back(t);
            }
            if (!lb.tensors.empty()) {
                sj_lazy_bufs.push_back(std::move(lb));
            }
        }
        LLAMA_LOG_INFO("%s: %10s KV SJ staging VMM size = %8.2f MiB (0.00 MiB mapped at boot)\n",
                __func__, ggml_backend_buffer_name(buf), ggml_backend_buffer_get_size(buf)/1024.0/1024.0);
    }

    // allocate the tensors and initialize the buffers to avoid NaNs in the padding
    // [HYDRA] the caches of the data-parallel layers are mirrored: every card holds all of their cells. Refuse cleanly (a load error naming the
    // range) when that plus the split share of the other caches cannot fit in the free memory of the card with the least, instead of the
    // allocation aborting inside the meta backend. The compute buffers come later, so the margin is only a floor.
    if (llama_hydra_active(model) && !model.no_alloc() && !model.devices.empty() && model.devices[0].is_meta) {
        size_t mirrored = 0, split = 0;
        int n_mirrored_layers = 0, n_cache_tensors = 0, n_trunk_tensors = 0;
        std::vector<char> seen_layer(model.hydra.dp.size(), 0);
        for (auto & item : alloc_list) {
            auto * buft = item.buft;
            auto & ctx  = item.ctx;
            if (!ggml_backend_buft_is_meta(buft) || llama_buft_is_meta_host(buft)) { continue; }
            if (llama_buft_is_kv_tier(buft)) {
                // Dynamic Tiered KV (Meta-wrapped CUDA_KV_Tier_*): charge actual per-card Stage 1 boot-mapped VMM bytes,
                // not the full logical virtual reservation (mirrors memory_breakdown() no_alloc accounting).
                const size_t n_sub = ggml_backend_meta_buft_n_bufts(buft);
                size_t n_nonview = 0;
                for (ggml_tensor * t = ggml_get_first_tensor(ctx.get()); t != nullptr; t = ggml_get_next_tensor(ctx.get(), t)) {
                    if (t->view_src == nullptr) { n_nonview++; }
                }
                size_t max_card_mirrored = 0, max_card_split = 0;
                for (size_t j = 0; j < n_sub; ++j) {
                    ggml_backend_buffer_type_t sbuft = ggml_backend_meta_buft_simple_buft(buft, j);
                    ggml_init_params sp = { std::max<size_t>(1, n_nonview) * ggml_tensor_overhead(), nullptr, true };
                    ggml_context_ptr sctx { ggml_init(sp) };
                    size_t log_mir = 0, log_spl = 0;
                    for (ggml_tensor * t = ggml_get_first_tensor(ctx.get()); t != nullptr; t = ggml_get_next_tensor(ctx.get(), t)) {
                        if (t->view_src != nullptr) { continue; }
                        int64_t ne[GGML_MAX_DIMS] = { t->ne[0], t->ne[1], t->ne[2], t->ne[3] };
                        if (ggml_nelements(t) != 0) {
                            const ggml_backend_meta_split_state ss = llama_meta_device_get_split_state(t,
                                    const_cast<llama_meta_device_get_split_state_userdata *>(&model.get_split_state_ud));
                            if (ss.axis >= 0 && ss.axis < GGML_MAX_DIMS) {
                                int64_t n = 0;
                                for (size_t s = 0; s < ss.n_segments; ++s) { n += ss.ne[s * n_sub + j] * ss.nr[s]; }
                                ne[ss.axis] = n;
                            } else if (ss.axis == GGML_BACKEND_SPLIT_AXIS_NONE && ss.ne[j] == 0) {
                                for (int k = 0; k < GGML_MAX_DIMS; ++k) { ne[k] = 0; }
                            }
                        }
                        ggml_tensor * tj = ggml_new_tensor(sctx.get(), t->type, GGML_MAX_DIMS, ne);
                        tj->op = t->op;
                        memcpy(tj->op_params, t->op_params, sizeof(t->op_params));
                        ggml_set_name(tj, t->name);
                        int il = -1;
                        const std::string tname(t->name);
                        const size_t pos_l = tname.rfind("_l");
                        if (tname.compare(0, 6, "cache_") == 0 && pos_l != std::string::npos && pos_l + 2 < tname.size() && isdigit((unsigned char) tname[pos_l + 2])) {
                            il = atoi(tname.c_str() + pos_l + 2);
                        }
                        if (il >= 0) {
                            if (j == 0) {
                                n_cache_tensors++;
                                if ((size_t) il < model.hydra.dp.size()) { n_trunk_tensors++; }
                            }
                            const size_t tb = ggml_nelements(tj) == 0 ? 0 : ggml_nbytes(tj);
                            if ((size_t) il < model.hydra.dp.size() && model.hydra.dp[il]) {
                                log_mir += tb;
                                if (!seen_layer[il]) { seen_layer[il] = 1; n_mirrored_layers++; }
                            } else {
                                log_spl += tb;
                            }
                        }
                    }
                    const size_t card_j = llama_buft_is_kv_tier_simple(sbuft)
                            ? kv_tier_fit_estimate(sctx.get(), sbuft)
                            : ggml_backend_alloc_ctx_tensors_from_buft_size(sctx.get(), sbuft);
                    const size_t log_tot = log_mir + log_spl;
                    const size_t card_mir = (log_tot > 0 && log_mir > 0)
                            ? (log_spl == 0 ? card_j : (size_t) ((double) card_j * ((double) log_mir / (double) log_tot)))
                            : 0;
                    const size_t card_spl = card_j - card_mir;
                    max_card_mirrored = std::max(max_card_mirrored, card_mir);
                    max_card_split    = std::max(max_card_split, card_spl);
                }
                mirrored += max_card_mirrored;
                split    += max_card_split;
                continue;
            }
            if (llama_buft_is_split_body(buft)) {
                // Resident Meta KV (pinned host master + per-card VRAM slots/meta/stage): charge actual per-card VRAM, not logical host bytes.
                const size_t n_sub = ggml_backend_meta_buft_n_bufts(buft);
                using bytes_fn = size_t (*)(ggml_backend_buffer_type_t, const ggml_tensor *);
                using shared_bytes_fn = size_t (*)(ggml_backend_buffer_type_t, const ggml_context *);
                size_t n_nonview = 0;
                for (ggml_tensor * t = ggml_get_first_tensor(ctx.get()); t != nullptr; t = ggml_get_next_tensor(ctx.get(), t)) {
                    if (t->view_src == nullptr) { n_nonview++; }
                }
                size_t max_card_mirrored = 0, max_card_split = 0;
                for (size_t j = 0; j < n_sub; ++j) {
                    ggml_backend_buffer_type_t sbuft = ggml_backend_meta_buft_simple_buft(buft, j);
                    ggml_backend_dev_t sdev = sbuft ? ggml_backend_buft_get_device(sbuft) : nullptr;
                    ggml_init_params sp = { (n_nonview + 1) * ggml_tensor_overhead(), nullptr, true };
                    ggml_context_ptr sctx { ggml_init(sp) };
                    std::vector<int> layer_ids;
                    for (ggml_tensor * t = ggml_get_first_tensor(ctx.get()); t != nullptr; t = ggml_get_next_tensor(ctx.get(), t)) {
                        if (t->view_src != nullptr) { continue; }
                        int64_t ne[GGML_MAX_DIMS] = { t->ne[0], t->ne[1], t->ne[2], t->ne[3] };
                        if (ggml_nelements(t) != 0) {
                            const ggml_backend_meta_split_state ss = llama_meta_device_get_split_state(t,
                                    const_cast<llama_meta_device_get_split_state_userdata *>(&model.get_split_state_ud));
                            if (ss.axis >= 0 && ss.axis < GGML_MAX_DIMS) {
                                int64_t n = 0;
                                for (size_t s = 0; s < ss.n_segments; ++s) { n += ss.ne[s * n_sub + j] * ss.nr[s]; }
                                ne[ss.axis] = n;
                            } else if (ss.axis == GGML_BACKEND_SPLIT_AXIS_NONE && ss.ne[j] == 0) {
                                for (int k = 0; k < GGML_MAX_DIMS; ++k) { ne[k] = 0; }
                            }
                        }
                        ggml_tensor * tj = ggml_new_tensor(sctx.get(), t->type, GGML_MAX_DIMS, ne);
                        tj->op = t->op;
                        memcpy(tj->op_params, t->op_params, sizeof(t->op_params));
                        ggml_set_name(tj, t->name);
                        int il = -1;
                        const std::string tname(t->name);
                        const size_t pos_l = tname.rfind("_l");
                        if (tname.compare(0, 6, "cache_") == 0 && pos_l != std::string::npos && pos_l + 2 < tname.size() && isdigit((unsigned char) tname[pos_l + 2])) {
                            il = atoi(tname.c_str() + pos_l + 2);
                        }
                        layer_ids.push_back(il);
                    }
                    auto * device_bytes = (sdev && llama_buft_is_split_body(sbuft))
                        ? reinterpret_cast<bytes_fn>(ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(sdev), "ggml_backend_cuda_qsa_resident_device_bytes"))
                        : nullptr;
                    auto * shared_bytes = (sdev && llama_buft_is_split_body(sbuft))
                        ? reinterpret_cast<shared_bytes_fn>(ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(sdev), "ggml_backend_cuda_qsa_resident_shared_bytes"))
                        : nullptr;
                    size_t card_mir = 0, card_spl = shared_bytes ? shared_bytes(sbuft, sctx.get()) : 0;
                    size_t idx = 0;
                    for (ggml_tensor * tj = ggml_get_first_tensor(sctx.get()); tj != nullptr; tj = ggml_get_next_tensor(sctx.get(), tj), ++idx) {
                        const int il = idx < layer_ids.size() ? layer_ids[idx] : -1;
                        if (il < 0) { continue; }
                        if (j == 0) {
                            n_cache_tensors++;
                            if ((size_t) il < model.hydra.dp.size()) { n_trunk_tensors++; }
                        }
                        const size_t tb = ggml_nelements(tj) == 0 ? 0 : (device_bytes ? device_bytes(sbuft, tj) : ggml_nbytes(tj));
                        if ((size_t) il < model.hydra.dp.size() && model.hydra.dp[il]) {
                            card_mir += tb;
                            if (!seen_layer[il]) { seen_layer[il] = 1; n_mirrored_layers++; }
                        } else {
                            card_spl += tb;
                        }
                    }
                    max_card_mirrored = std::max(max_card_mirrored, card_mir);
                    max_card_split    = std::max(max_card_split, card_spl);
                }
                mirrored += max_card_mirrored;
                split    += max_card_split;
                continue;
            }
            for (ggml_tensor * t = ggml_get_first_tensor(ctx.get()); t != nullptr; t = ggml_get_next_tensor(ctx.get(), t)) {
                if (t->view_src != nullptr) { continue; } // stream views of a cache tensor share its memory
                int il = -1;
                const std::string tname(t->name);
                const size_t pos_l = tname.rfind("_l");
                if (tname.compare(0, 6, "cache_") != 0 || pos_l == std::string::npos || pos_l + 2 >= tname.size() || !isdigit((unsigned char) tname[pos_l + 2])) { continue; }
                il = atoi(tname.c_str() + pos_l + 2);
                n_cache_tensors++;
                if ((size_t) il < model.hydra.dp.size()) { n_trunk_tensors++; }
                if ((size_t) il < model.hydra.dp.size() && model.hydra.dp[il]) {
                    mirrored += ggml_nbytes(t);
                    if (!seen_layer[il]) { seen_layer[il] = 1; n_mirrored_layers++; }
                } else {
                    split += ggml_nbytes(t) / 2;
                }
            }
        }
        size_t dfree = 0, dtotal = 0;
        ggml_backend_meta_device_get_memory_min(model.devices[0].dev, &dfree, &dtotal);
        // an MTP draft cache holds only layers il >= n_layer (n_trunk_tensors == 0) and allocates after the target context's
        // compute buffers, so it must not require the 1 GiB target-context floor; target sub-caches keep the 1 GiB floor
        const bool is_mtp_draft_cache = n_cache_tensors > 0 && n_trunk_tensors == 0;
        const size_t need = mirrored + split, floor_bytes = is_mtp_draft_cache ? 0 : ((size_t) 1024 << 20);
        if (need + floor_bytes > dfree) {
            throw std::runtime_error(format("LLAMA_TSPLIT_HYDRA=%s: the mirrored KV of the %d data-parallel layers needs %.0f MiB per card (+ %.0f MiB for the split caches), only %.0f MiB are free (%d cache tensors counted) "
                    "after the weights: use a shorter range (e.g. first:K), a smaller context / fewer users, or a smaller KV type",
                    llama_hydra_env() ? llama_hydra_env() : "?", n_mirrored_layers, mirrored / 1048576.0, split / 1048576.0, dfree / 1048576.0, n_cache_tensors));
        }
        LLAMA_LOG_INFO("%s: [HYDRA] mirrored KV of %d data-parallel layers: %.0f MiB per card (+ %.0f MiB split share), %.0f MiB free per card: fits\n",
                __func__, n_mirrored_layers, mirrored / 1048576.0, split / 1048576.0, dfree / 1048576.0);
    }

    // Serialize per-device stage budget publication with live LSA page buffer allocation so concurrent
    // llama_kv_cache constructors cannot overwrite each other's stage budget before qsa_clock_init snapshots it.
    static std::mutex lsa_stage_alloc_mutex;
    for (auto & item : alloc_list) {
        auto * buft = item.buft;
        auto & ctx  = item.ctx;
        // skip plain GPU contexts left empty when all their layers moved into VMM pool slabs / lazy staging
        if (ggml_get_first_tensor(ctx.get()) == nullptr) {
            continue;
        }
        std::unique_lock<std::mutex> stage_lock(lsa_stage_alloc_mutex, std::defer_lock);
        if (!ctxs_bufs.no_alloc && (!item.stage_devs.empty() || llama_buft_is_lsa_page(buft))) {
            stage_lock.lock();
        }
        if (!ctxs_bufs.no_alloc && !item.stage_devs.empty()) {
            using set_stage_dev_fn = void (*)(ggml_backend_dev_t, uint32_t);
            using set_stage_fn     = void (*)(uint32_t);
            for (const auto & [sdev, st_records] : item.stage_devs) {
                auto * set_stage_dev = reinterpret_cast<set_stage_dev_fn>(ggml_backend_reg_get_proc_address(
                    ggml_backend_dev_backend_reg(sdev), "ggml_backend_cuda_lsa_resident_set_stage_dev"));
                if (set_stage_dev) {
                    set_stage_dev(sdev, st_records);
                } else if (st_records > 0) {
                    auto * set_stage = reinterpret_cast<set_stage_fn>(ggml_backend_reg_get_proc_address(
                        ggml_backend_dev_backend_reg(sdev), "ggml_backend_cuda_lsa_resident_set_stage"));
                    if (set_stage) {
                        set_stage(st_records);
                    }
                }
            }
        }
        // fork (ELASTICMEM): map only the boot share of a paged shared elastic record pool at boot (first_ranges)
        struct elastic_first_guard {
            elastic_first_fn fn;
            ~elastic_first_guard() { if (fn) { fn(nullptr, nullptr, -1); } }
        } first_guard { elastic_arm_boot_ranges(ctx.get(), buft) };
        ggml_backend_buffer_t buf = ctxs_bufs.emplace(std::move(ctx), buft, "kv cache");
        if (stage_lock.owns_lock()) {
            stage_lock.unlock();
        }

        LLAMA_LOG_INFO("%s: %10s KV buffer size = %8.2f MiB\n", __func__, ggml_backend_buffer_name(buf), ggml_backend_buffer_get_size(buf)/1024.0/1024.0);

        // (llama_memory_bufs::emplace has already cleared the buffer)
        // Fill turbo rotation matrices AFTER buffer clear (clear zeroes everything)
        if (turbo_rotation != nullptr && turbo_rotation->buffer != nullptr && !ctxs_bufs.no_alloc) {
            #include "turbo-rotation-data.h"
            // ggml is column-major; C arrays are row-major. Storing a row-major matrix
            // into ggml implicitly transposes it. ggml_mul_mat(A, x) computes A^T @ x.
            // To get R @ q: store R^T → ggml sees (R^T)^T_col = R → mul_mat gives R @ q. Wait no —
            // store R so ggml col-major reads it as R^T, then mul_mat gives (R^T)^T = R. ✓
            // Store R for Q forward rotation, R^T for V inverse rotation
            // ggml_mul_mat(A,x) computes A@x for row-major stored A (verified by test)
            ggml_backend_tensor_set(turbo_rotation, TURBO_ROTATION_R, 0, 128 * 128 * sizeof(float));
            ggml_backend_tensor_set(turbo_rotation_inv, TURBO_ROTATION_RT, 0, 128 * 128 * sizeof(float));

            // Initialize InnerQ scale_inv to all 1.0 (identity scaling)
            if (turbo_innerq_scale_inv != nullptr && turbo_innerq_scale_inv->buffer != nullptr) {
                float ones[INNERQ_MAX_CHANNELS];
                for (int i = 0; i < INNERQ_MAX_CHANNELS; i++) ones[i] = 1.0f;
                ggml_backend_tensor_set(turbo_innerq_scale_inv, ones, 0, INNERQ_MAX_CHANNELS * sizeof(float));
            }

            LLAMA_LOG_INFO("%s: TurboQuant rotation matrices initialized (128x128)\n", __func__);
        }
    }

    // Publish (or explicitly reset to 0) the lossy auto-fit keep cap only after all KV allocations succeed,
    // and only for caches that actually ran LSA auto-sizing (so sibling non-LSA caches like ISWA SWA do not
    // erase the main cache's cap).
    if (!ctxs_bufs.no_alloc && !sj_kvarn.draft && !lsa_auto_ctx.empty()) {
        const int64_t kv = (int64_t) sj_kvarn_n_groups * sj_kvarn.group;
        llama_lsa_set_keep_cap(lsa_auto_keep_cap,
            lsa_auto_keep_cap > 0.0 ? (int64_t) (lsa_auto_keep_cap * (double) kv) : 0);
    }

    // LLAMA_LSA_ADAPT (default on when LSA is enabled; =0 off): initialize the per-KV-cache runtime start-max / shrink-to-floor keep controller
    if (!ctxs_bufs.no_alloc && !sj_kvarn_swa && llama_lsa_cfg().mode != llama_lsa_config::OFF && llama_lsa_cfg().adapt) {
        const auto & lc = llama_lsa_cfg();
        bool has_lsa_layer = false;
        for (const auto & layer : layers) {
            if (lc.layer_enabled((int) layer.il) && ((!g_kv_lsa_off && lc.mapless_probe()) || llama_kv_lsa_map_layer((int) layer.il))) {
                has_lsa_layer = true;
                break;
            }
        }
        if (has_lsa_layer) {
            std::vector<ggml_backend_dev_t> gpu_devs;
            auto push_phys_dev = [&](ggml_backend_dev_t d) {
                if (!d || ggml_backend_dev_type(d) == GGML_BACKEND_DEVICE_TYPE_CPU) {
                    return;
                }
                const size_t n_meta = ggml_backend_meta_dev_n_devs(d);
                if (n_meta > 0) {
                    for (size_t j = 0; j < n_meta; ++j) {
                        ggml_backend_dev_t sd = ggml_backend_meta_dev_simple_dev(d, j);
                        if (sd && ggml_backend_dev_type(sd) != GGML_BACKEND_DEVICE_TYPE_CPU &&
                                std::find(gpu_devs.begin(), gpu_devs.end(), sd) == gpu_devs.end()) {
                            gpu_devs.push_back(sd);
                        }
                    }
                    return;
                }
                if (std::find(gpu_devs.begin(), gpu_devs.end(), d) == gpu_devs.end()) {
                    gpu_devs.push_back(d);
                }
            };
            for (const auto & item : alloc_list) {
                auto * buft = item.buft;
                push_phys_dev(buft ? ggml_backend_buft_get_device(buft) : nullptr);
            }
            const int64_t adapt_kv = (int64_t) kv_size;
            int64_t res_per_stream = lsa_res_tokens_min;
            if (res_per_stream > 0 && sj_kvarn_paged && !sj_kvarn_shared_pool && n_stream > 1) {
                res_per_stream /= (int64_t) n_stream;
            }
            const int64_t adapt_res = res_per_stream > 0 ? std::min(res_per_stream, adapt_kv) : adapt_kv;
            if (lsa_adapt_reserve_bytes <= 0) {
                constexpr double MiB = 1024.0 * 1024.0;
                int64_t measured = 0;
                for (ggml_backend_dev_t d : gpu_devs) {
                    measured = std::max(measured, llama_lsa_measured_compute(d));
                }
                const auto rv = llama_lsa_resident_reserve((int64_t) (lc.resident_reserve_mib * MiB),
                    (int64_t) (lc.resident_compute_mib * MiB), lc.resident_reserve_set, lc.resident_compute_set,
                    measured, lc.resident_margin_mib >= 0.0 ? (int64_t) (lc.resident_margin_mib * MiB) : -1);
                lsa_adapt_reserve_bytes = rv.margin_bytes / 2;
            }
            if (lsa_adapt_span_bytes <= 0) {
                lsa_adapt_span_bytes = (int64_t) (size_k_bytes() + size_v_bytes());
            }
            lsa_adapt_span_bytes = std::max<int64_t>(512ll << 20, std::min<int64_t>(4096ll << 20, lsa_adapt_span_bytes));
            llama_lsa_adapt_init(this, adapt_kv, adapt_res, lsa_adapt_reserve_bytes, lsa_adapt_span_bytes,
                    gpu_devs.data(), gpu_devs.size());
        }
    }
    // EXPERIMENTAL WUSH-KV: the transforms share the cache buffers, so they are uploaded here and again after every
    // clear(data = true), which zeroes those buffers (the host copy is kept for that)
    sj_wush_upload();

    elastic_init(); // fork (SURGE-cache): no-op unless LLAMA_ELASTIC_KV=1 placed the record pools in a VMM buffer
    if (!sj_lazy_bufs.empty()) {
        LLAMA_LOG_WARN("%s: [SLOTLAZY] lazy per-stream SJ-KVaRN staging VMM on: %.2f/%.2f MiB mapped at boot across %u streams (LLAMA_SLOT_STATE_LAZY=1)\n",
                __func__, sj_lazy_mapped_bytes() / (1024.0 * 1024.0), sj_lazy_reserved_bytes() / (1024.0 * 1024.0), n_stream);
    }
    kv_tier_init(); // Dynamic Tiered KV Cache: no-op unless LLAMA_KV_TIER=auto placed bodies in tiered VMM buffers

    {
        const size_t memory_size_k = size_k_bytes();
        const size_t memory_size_v = size_v_bytes();

        LLAMA_LOG_INFO("%s: size = %7.2f MiB (%6u cells, %3d layers, %2u/%u seqs), K (%s): %7.2f MiB, V (%s): %7.2f MiB\n", __func__,
                (float)(memory_size_k + memory_size_v) / (1024.0f * 1024.0f), kv_size, (int) layers.size(), n_seq_max, n_stream,
                ggml_type_name(type_k), (float)memory_size_k / (1024.0f * 1024.0f),
                ggml_type_name(type_v), (float)memory_size_v / (1024.0f * 1024.0f));
    }

    // TODO: refactor [TAG_KV_CACHE_SHARE_CELLS]
    // KV-cache sharing (MTP draft): a shared cache inherits head dims and the
    // resolved rotation policy from its parent so draft and target agree.
    if (other) {
        n_embd_head_k_all = other->n_embd_head_k_all;
        n_embd_head_v_all = other->n_embd_head_v_all;

        n_rot_k = other->n_rot_k;
        n_rot_v = other->n_rot_v;

        attn_rot_k_full = other->attn_rot_k_full;

        if (!shared_kv_mirrors.empty()) {
            // one dirty list per mirroring drafter cache: a sync by one drafter never clears another's pending rows
            shared_mirror_slot = (int) other->shared_mirror_subs.size();
            other->shared_mirror_subs.emplace_back();
            other->shared_mirror_subs.back().active = true;
            other->shared_mirror_refs++;
        }
    } else {
        // KVROT (12-10): master's #21038 attention rotation is ON by default again for plain block-quantized K/V
        // (see kAttnRotDefaultOn below); TurboQuant/SJ-KVaRN types keep their own transform and are not touched.
        // LLAMA_ATTN_ROT_DEFAULT=0 restores the old default-off policy. Per side: LLAMA_ATTN_ROT_K/V_OVERRIDE.
        //
        // History, why the TurboQuant port had it OFF: empirical PPL+KLD testing on 7 model families
        // (gemma-4 26B-A4B/31B/E2B, Qwen2.5-7B, Qwen3.5-2B, Mistral-Small-24B,
        // phi-4, on q8/turbo4 KV) showed the optimal rotation policy is highly
        // model-and-quant specific:
        //
        //   • gemma-4 31B Q8 q8/turbo4: V-only rotation gives -43% PPL (huge win).
        //   • gemma-4 26B-A4B Q8 q8/turbo4: V-only gives -3.9%.
        //   • gemma-4 E2B Q4_K_L q8/turbo4: V-only HURTS by +6.7%.
        //   • phi-4 Q8 q8/turbo4: V-side rotation crashes (graph hash overflow).
        //   • Qwen2.5/3.5/Mistral: rotation effect is within standard error.
        //
        // No single default is correct everywhere, including within the same
        // architecture family (gemma-4 above shows three distinct optima across
        // three sizes). Per-arch heuristics in code would silently regress users
        // on variants we haven't tested. Default OFF + per-side env knobs lets
        // each user tune for their specific config; documented findings in the
        // README guide the choice.
        //
        // Reported by @erazortt (TheTom/turboquant_plus#88).
        //
        // LLAMA_ATTN_ROT_DISABLE retained as a hard lock-out: =1 forces rotation
        // off on both sides and blocks the per-side overrides below.
        // upstream: the model setting (llama_model_set_attn_rot) is a second hard lock-out, for the contexts of one model
        const char * LLAMA_ATTN_ROT_DISABLE = getenv("LLAMA_ATTN_ROT_DISABLE");
        const bool attn_rot_disable = !model.attn_rot || (LLAMA_ATTN_ROT_DISABLE ? (atoi(LLAMA_ATTN_ROT_DISABLE) != 0) : false);

        // fork KVROTDEF (NANBEIGE 12-10): default policy for master's #21038 rotation on PLAIN block-quantized KV
        // (q8_0 / q4_0 / q4_1 / q5_0 / q5_1 / iq4_nl). SJ-KVaRN and the TurboQuant types (turbo*, tq*) keep their own
        // transform and are never touched by this default. Measured (KVDECIDE/KVFLOOR, 5 models x q8_0/q4_0, -ub 512):
        // rotation OFF costs up to 3.5x stock's KV-quant KLD (Nanbeige q8_0 0.085 vs 0.024); ON matches stock within error
        // on Mellum/Qwen3.8-27B/Gemma 4/q4_0 (Gemma 4 q8_0 better: 0.019 vs 0.045) but Nanbeige q8_0 at ub 512 stays
        // +0.015 over stock (0.040 vs 0.024); decode cost -0.4..-0.9% (KVROTSPEED). The 07-31 TurboQuant port turned it
        // OFF citing V-side cases on q8 K + turbo4 V; those V caches are turbo types, which this default skips.
        //   LLAMA_ATTN_ROT_DEFAULT=1 on / =0 off (kill switch); unset -> kAttnRotDefaultOn (true since KVROT 12-10;
        //   the Nanbeige q8_0 residual at ub 512 is the int8 prefill attention I8QK, not the rotation: KVI8).
        // With the default on, K uses master's matrix size (largest power of 2 dividing the head) unless
        // LLAMA_ATTN_ROT_K_NROT says otherwise, V uses 64 (as master). Per-side LLAMA_ATTN_ROT_{K,V}_OVERRIDE, when set,
        // decide that side either way (=0 turns a side off); LLAMA_ATTN_ROT_DISABLE=1 stays the hard lock-out.
        static constexpr bool kAttnRotDefaultOn = true;
        const auto plain_block_quant = [](ggml_type t) {
            return t == GGML_TYPE_Q8_0 || t == GGML_TYPE_Q4_0 || t == GGML_TYPE_Q4_1 ||
                   t == GGML_TYPE_Q5_0 || t == GGML_TYPE_Q5_1 || t == GGML_TYPE_IQ4_NL;
        };
        const char * ROT_DEF = getenv("LLAMA_ATTN_ROT_DEFAULT");
        const bool rot_default_on = (ROT_DEF && *ROT_DEF) ? atoi(ROT_DEF) != 0 : kAttnRotDefaultOn;
        bool attn_rot_k_default = false;

        bool attn_rot_k = false;
        bool attn_rot_v = false;

        // KVROT review exemptions from the DEFAULT only (the per-side overrides below still apply):
        //  - drafter contexts (MTP / DFlash / EAGLE3; llama_kv_rot_drafter_scope): no output-quality effect, only cost;
        //  - Inkling SWA caches stored as q8_0, or typed via LLAMA_INKKV_SWA_TYPE (SJ-KVaRN base): rotating them turns off
        //    the fused rel-bias q8_0 decode kernel (INKATTN, SWA layers only) and the INKLSA-SJ sparse index refresh
        //    (llama-graph.cpp !rot checks). Other plain SWA types (q4_0 ...) never used those paths and still rotate
        //    (measured Inkling q4_0 KV-quant KLD 0.0107 -> 0.0054 with rotation); the Inkling base cache still rotates;
        //  - Inkling loop models (the shipped Inkling-2-Mini files are inkling2_loop) with LLAMA_INK_LOOPCD_MODE=coda: the
        //    read-only Coda pass (inkling2-loop.cpp, mode 4) asserts an unrotated cache (llama-graph.cpp Case C
        //    GGML_ASSERT(!rot ...)). Without coda mode loop models rotate like any other model.
        const bool ink_arch = model.graph_family() == LLM_ARCH_INKLING2 || model.graph_family() == LLM_ARCH_INKLING2_LOOP;
        const char * inkkv_swa_type = getenv("LLAMA_INKKV_SWA_TYPE");
        const char * loopcd_mode = getenv("LLAMA_INK_LOOPCD_MODE");
        const bool rot_default_exempt = g_kv_rot_drafter ||
            (model.graph_family() == LLM_ARCH_INKLING2_LOOP && loopcd_mode && strcmp(loopcd_mode, "coda") == 0) ||
            (ink_arch && swa_type != LLAMA_SWA_TYPE_NONE &&
             ((type_k == GGML_TYPE_Q8_0 && type_v == GGML_TYPE_Q8_0) || (inkkv_swa_type && *inkkv_swa_type))) ||
            (model.graph_family() == LLM_ARCH_MUSE_GLIMMER && !sj_kvarn.enabled() && swa_type == LLAMA_SWA_TYPE_NONE &&
             type_k == GGML_TYPE_Q8_0 && llama_lsa_cfg().mode != llama_lsa_config::OFF);
        if (rot_default_on && rot_default_exempt && !attn_rot_disable && !sj_kvarn.enabled() &&
                (plain_block_quant(type_k) || plain_block_quant(type_v))) {
            LLAMA_LOG_WARN("%s: KVROT: default KV rotation skipped for this %s cache (%s/%s; Inkling SWA fused-kernel or loop "
                    "exemption, or drafter cache; LLAMA_ATTN_ROT_K/V_OVERRIDE=1 still rotates)\n", __func__,
                    g_kv_rot_drafter ? "drafter" : (swa_type != LLAMA_SWA_TYPE_NONE ? "SWA" : "base"), ggml_type_name(type_k), ggml_type_name(type_v));
        }
        if (rot_default_on && !rot_default_exempt && !attn_rot_disable && !sj_kvarn.enabled()) {
            attn_rot_k_default =
                n_embd_head_k_all > 0 &&
                plain_block_quant(type_k) &&
                hparams.n_embd_head_k() % 64 == 0;
            attn_rot_k = attn_rot_k_default;
            attn_rot_v =
                n_embd_head_v_all > 0 &&
                plain_block_quant(type_v) &&
                hparams.n_embd_head_v() % 64 == 0;
        }

        // Per-side overrides. Set LLAMA_ATTN_ROT_K_OVERRIDE=1 / LLAMA_ATTN_ROT_V_OVERRIDE=1
        // to enable rotation (=0 disables that side under the default). The cache type and head-dim alignment
        // guards still apply: rotation only takes effect on quantized types with head_dim % 64 == 0 (master's #21038).
        const char * ROT_K_OV = getenv("LLAMA_ATTN_ROT_K_OVERRIDE");
        if (ROT_K_OV && *ROT_K_OV && !attn_rot_disable && !sj_kvarn.enabled()) {
            // =0 turns K off; =1 keeps the default's master-size K when the default already chose K, otherwise it is
            // the old opt-in (any quantized type, 64 unless LLAMA_ATTN_ROT_K_NROT)
            attn_rot_k_default = attn_rot_k_default && atoi(ROT_K_OV) != 0;
            attn_rot_k =
                atoi(ROT_K_OV) != 0 &&
                n_embd_head_k_all > 0 &&
                ggml_is_quantized(type_k) &&
                hparams.n_embd_head_k() % 64 == 0;
        }
        const char * ROT_V_OV = getenv("LLAMA_ATTN_ROT_V_OVERRIDE");
        if (ROT_V_OV && *ROT_V_OV && !attn_rot_disable && !sj_kvarn.enabled()) {
            attn_rot_v =
                atoi(ROT_V_OV) != 0 &&
                n_embd_head_v_all > 0 &&
                ggml_is_quantized(type_v) &&
                hparams.n_embd_head_v() % 64 == 0;
        }

        // always create Hadamard rotation tensors for DeepSeek V3.2 DSA lightning
        // indexer: this is a functional requirement for the model, not optional
        // tuning, so it overrides the default-off policy (still respects the hard
        // LLAMA_ATTN_ROT_DISABLE lock-out).
        // GLM_DSA (dropped by the TurboQuant port) and MISTRAL_LARGE4 (upstream 78feec062) as upstream lists them
        if (!attn_rot_disable && (model.arch == LLM_ARCH_DEEPSEEK32 || model.arch == LLM_ARCH_DEEPSEEK4 ||
                 model.arch == LLM_ARCH_GLM_DSA || model.arch == LLM_ARCH_DOTS3NOTE ||
                 model.arch == LLM_ARCH_MISTRAL_LARGE4) &&
            hparams.n_embd_head_k_full == hparams.indexer_head_size) {
            attn_rot_k      = true;
            attn_rot_k_full = true;
        }

        // the rotation sizes are fixed here (upstream #28498 saves them with the state); the K size keeps this fork's
        // policy, formerly computed in build_input_k_rot: the smallest matrix (64) unless LLAMA_ATTN_ROT_K_NROT says
        // otherwise, 0 = master's largest power of 2 dividing the head
        if (attn_rot_k) {
            // EXPERIMENT (master TODO): force smallest rotation matrix (nrot=64)
            // for K, mirroring V's choice. Master defaults to the largest power-of-2
            // that divides head_dim, but the upstream comment hypothesizes smaller
            // tiles preserve more local structure -> less PPL hit on sensitive models
            // (gemma-4 26B-A4B reportedly regresses with the largest tile).
            // ref: https://github.com/ggml-org/llama.cpp/pull/21038#issuecomment-4141323088
            const char * LLAMA_ATTN_ROT_K_NROT = getenv("LLAMA_ATTN_ROT_K_NROT");
            int nrot = LLAMA_ATTN_ROT_K_NROT ? atoi(LLAMA_ATTN_ROT_K_NROT) : (attn_rot_k_default ? 0 : 64); // KVROTDEF: default-on K = master size

            // the DSA lightning-indexer rotation is not tuning: the deepseek32/dots3note indexer graphs apply it with a
            // plain ggml_mul_mat over the whole indexer head, so it keeps master's size (the largest power of 2 dividing
            // the head, 128 for the DeepSeek V3.2 indexer); a 64x64 matrix there fails ggml_can_mul_mat
            if (attn_rot_k_full) {
                nrot = 0;
            }

            // Original master behavior (largest power-of-2): set LLAMA_ATTN_ROT_K_NROT=0
            if (nrot == 0) {
                nrot = 64;
                do {
                    nrot *= 2;
                } while (n_embd_head_k_all % nrot == 0);
                nrot /= 2;
            }

            n_rot_k = (uint32_t) nrot;
        }
        if (attn_rot_v) {
            n_rot_v = 64;
            // using smaller rotation matrices for V seems beneficial
            // ref: https://github.com/ggml-org/llama.cpp/pull/21038#issuecomment-4146397570
        }
    }

    LLAMA_LOG_INFO("%s: n_rot_k = %u, n_embd_head_k_all = %d\n", __func__, n_rot_k, n_embd_head_k_all);
    LLAMA_LOG_INFO("%s: n_rot_v = %u, n_embd_head_k_all = %d\n", __func__, n_rot_v, n_embd_head_v_all);

    // pre-compute the haramard matrices and keep them in host memory
    if (n_rot_k || n_rot_v) {
        for (int64_t n = 64; n <= std::max(n_embd_head_k_all, n_embd_head_v_all); n *= 2) {
            attn_rot_hadamard[n] = std::vector<float>(n*n);

            ggml_init_params params = {
                /* .mem_size   = */ 1*ggml_tensor_overhead(),
                /* .mem_buffer = */ nullptr,
                /* .no_alloc   = */ true,
            };

            ggml_context_ptr ctx { ggml_init(params) };

            ggml_tensor * tmp = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, n, n);
            tmp->data = attn_rot_hadamard[n].data();

            ggml_gen_hadamard(tmp);
        }
    }

    // block KV streaming: the cache buffer is host-backed; keep the rotation matrices on the streaming device
    init_rotation(name_tag, kv_stream_buft, kv_stream_dev);

    const char * LLAMA_KV_CACHE_DEBUG = getenv("LLAMA_KV_CACHE_DEBUG");
    debug = LLAMA_KV_CACHE_DEBUG ? atoi(LLAMA_KV_CACHE_DEBUG) : 0;
}

void llama_kv_cache::init_rotation(const char * name_tag, ggml_backend_buffer_type_t stream_buft, ggml_backend_dev_t stream_dev) {
    if (!(n_rot_k || n_rot_v) || layers.empty()) {
        return;
    }

    std::map<ggml_backend_buffer_type_t, ggml_context_ptr> ctx_map;
    for (auto & layer : layers) {
        for (bool is_k : { true, false }) {
            const uint32_t n_rot = is_k ? n_rot_k : n_rot_v;
            auto * cache = is_k ? layer.k : layer.v;
            if (!n_rot || !cache) {
                continue;
            }

            auto buft = ggml_backend_buffer_get_type(cache->buffer);
            if (stream_buft != nullptr && stream_dev != nullptr && buft == stream_buft) {
                // fork: same as the TurboQuant rotation tensors - WHT/mul_mat on a host-backed tensor would run on the CPU
                buft = ggml_backend_dev_buffer_type(stream_dev);
            }
            auto & ctx = ctx_map[buft];
            if (!ctx) {
                ggml_init_params params = { 2*layers.size()*ggml_tensor_overhead(), nullptr, true };
                ctx.reset(ggml_init(params));
                if (!ctx) {
                    throw std::runtime_error("failed to create ggml context for rotation matrices");
                }
            }

            auto * rot = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, n_rot, n_rot);
            ggml_format_name(rot, "cache_%s%s_rot_l%d", name_tag, is_k ? "k" : "v", layer.il);
            (is_k ? layer.k_rot : layer.v_rot) = rot;
        }
    }

    for (auto & [buft, ctx] : ctx_map) {
        auto * buf = attn_rot_bufs.emplace(std::move(ctx), buft, "rotation matrices");
        ggml_backend_buffer_set_usage(buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        LLAMA_LOG_INFO("%s: %10s rotation buffer size = %8.2f MiB\n", __func__,
                ggml_backend_buffer_name(buf), ggml_backend_buffer_get_size(buf)/1024.0/1024.0);
    }

    if (!attn_rot_bufs.no_alloc) {
        for (const auto & layer : layers) {
            for (auto * t : { layer.k_rot, layer.v_rot }) {
                if (t) {
                    ggml_backend_tensor_set(t, attn_rot_hadamard.at(t->ne[0]).data(), 0, ggml_nbytes(t));
                }
            }
        }
    }
}

void llama_kv_cache::vmm_pool_bind_backend(ggml_backend_t be) {
    if (be == nullptr) {
        return;
    }
    ggml_backend_dev_t dev = ggml_backend_get_device(be);
    for (auto & slab : vmm_slabs) {
        if (slab.dev == dev && slab.be == nullptr) {
            slab.be = be;
        }
    }
    for (auto & lb : sj_lazy_bufs) {
        if (lb.dev == dev && lb.be == nullptr) {
            lb.be = be;
        }
    }
    if (elastic_on() || elastic_idx_on()) {
        elastic_bind_backend(be);
    }
}

size_t llama_kv_cache::vmm_pool_mapped_bytes() const {
    size_t total = 0;
    for (const auto & slab : vmm_slabs) {
        total += llama_vmm_mapped_bytes(slab.buf);
    }
    return total;
}

size_t llama_kv_cache::vmm_pool_reserved_bytes() const {
    size_t total = 0;
    for (const auto & slab : vmm_slabs) {
        total += slab.buf ? ggml_backend_buffer_get_size(slab.buf) : 0;
    }
    return total;
}

size_t llama_kv_cache::sj_lazy_mapped_bytes() const {
    size_t total = 0;
    for (const auto & lb : sj_lazy_bufs) {
        total += llama_vmm_mapped_bytes(lb.buf);
    }
    return total;
}

size_t llama_kv_cache::sj_lazy_reserved_bytes() const {
    size_t total = 0;
    for (const auto & lb : sj_lazy_bufs) {
        total += lb.buf ? ggml_backend_buffer_get_size(lb.buf) : 0;
    }
    return total;
}

const llama_kv_cache::vmm_kv_slab * llama_kv_cache::vmm_pool_find_slab(const ggml_tensor * t) const {
    if (t == nullptr || vmm_slabs.empty()) {
        return nullptr;
    }
    const ggml_tensor * root = t;
    while (root->view_src != nullptr) {
        root = root->view_src;
    }
    for (const auto & slab : vmm_slabs) {
        if ((t->buffer != nullptr && t->buffer == slab.buf) || root == slab.slab_tensor) {
            return &slab;
        }
    }
    return nullptr;
}

bool llama_kv_cache::vmm_pool_sync(const slot_info * active_sinfo, bool allow_unmap) {
    if (vmm_slabs.empty()) {
        return true;
    }
    const uint32_t pad = std::max<uint32_t>(256u, nk_kv_pad_step());

    std::vector<uint32_t> want(n_stream, 0);
    for (uint32_t s = 0; s < n_stream; ++s) {
        const uint32_t used_end = v_cells[s].used_max_p1();
        if (used_end > 0) {
            const uint32_t padded = (uint32_t) std::min<uint64_t>(v_cells[s].size(),
                    std::max<uint64_t>(pad, (((uint64_t) used_end + pad - 1u) / pad) * pad));
            want[s] = padded;
        }
    }
    // Retain source streams referenced by pending deferred seq_cp() (including chained copies
    // such as 0 -> 1 -> 2 with intermediate removals) until update() finishes copying them.
    {
        std::vector<uint32_t> chain_need = want;
        for (size_t i = sc_info.ssrc.size(); i > 0; --i) {
            const size_t k = i - 1;
            const uint32_t ssrc = sc_info.ssrc[k];
            const uint32_t sdst = sc_info.sdst[k];
            if (ssrc < n_stream && sdst < n_stream) {
                const uint32_t copy_cells = (k < sc_info.n_cells.size())
                        ? sc_info.n_cells[k]
                        : v_cells[sdst].used_max_p1();
                const uint32_t need_cells = std::max(copy_cells, chain_need[sdst]);
                if (need_cells > 0) {
                    const uint32_t padded = (uint32_t) std::min<uint64_t>(v_cells[ssrc].size(),
                            std::max<uint64_t>(pad, (((uint64_t) need_cells + pad - 1u) / pad) * pad));
                    chain_need[ssrc] = std::max(chain_need[ssrc], padded);
                    want[ssrc]       = std::max(want[ssrc], padded);
                }
            }
        }
    }
    if (active_sinfo != nullptr && !active_sinfo->empty()) {
        const uint32_t n_tps = (uint32_t) active_sinfo->size_max();
        uint32_t sinfo_n_kv = get_n_kv(*active_sinfo);
        for (uint32_t k = 0; k < active_sinfo->n_stream(); ++k) {
            const uint32_t s = active_sinfo->strm[k];
            if (s >= n_stream) {
                continue;
            }
            uint32_t end_s = v_cells[s].used_max_p1();
            for (const uint32_t c : active_sinfo->idxs[k]) {
                end_s = std::max(end_s, c + 1u);
            }
            if (end_s > 0) {
                const uint32_t n_pad = std::max(pad, nk_kv_pad_for(end_s, n_tps));
                const uint32_t padded = (uint32_t) std::min<uint64_t>(v_cells[s].size(),
                        std::max<uint64_t>(n_pad, (((uint64_t) end_s + n_pad - 1u) / n_pad) * n_pad));
                sinfo_n_kv = std::max(sinfo_n_kv, padded);
            }
        }
        for (uint32_t k = 0; k < active_sinfo->n_stream(); ++k) {
            const uint32_t s = active_sinfo->strm[k];
            if (s < n_stream) {
                want[s] = std::min(v_cells[s].size(), std::max(want[s], sinfo_n_kv));
            }
        }
    }

    auto apply_slab = [&](vmm_kv_slab & slab, const std::vector<uint32_t> & cells_vec) -> bool {
        std::vector<size_t> offs;
        std::vector<size_t> lens;
        offs.reserve(n_stream);
        lens.reserve(n_stream);
        for (uint32_t s = 0; s < n_stream; ++s) {
            const uint32_t nc = std::min(cells_vec[s], slab.kv_rows);
            if (nc > 0) {
                offs.push_back((size_t) s * slab.stream_stride);
                lens.push_back((size_t) nc * slab.cell_stride);
            }
        }
        return llama_vmm_set_ranges(slab.buf, slab.be, offs.data(), lens.data(), (int) offs.size());
    };

    // Two-phase grow-then-reclaim: complete all growth across every slab first so an OOM rollback
    // only ever unmaps newly added pages and can never discard previously live pages.
    std::vector<std::vector<uint32_t>> prev_mapped(vmm_slabs.size());
    std::vector<uint8_t>               grew(vmm_slabs.size(), 0);
    for (size_t si = 0; si < vmm_slabs.size(); ++si) {
        auto & slab = vmm_slabs[si];
        std::vector<uint32_t> grow_target(n_stream, 0);
        bool need_grow = false;
        for (uint32_t s = 0; s < n_stream; ++s) {
            const uint32_t cur = s < slab.mapped_cells.size() ? slab.mapped_cells[s] : 0u;
            const uint32_t w   = std::min(want[s], slab.kv_rows);
            grow_target[s] = std::max(cur, w);
            if (grow_target[s] > cur) {
                need_grow = true;
            }
        }
        if (!need_grow) {
            continue;
        }
        if (!apply_slab(slab, grow_target)) {
            LLAMA_LOG_ERROR("%s: [VMMKVPOOL] failed to map VMM KV pool slab %zu\n", __func__, si);
            for (size_t prev = 0; prev < si; ++prev) {
                if (grew[prev] && apply_slab(vmm_slabs[prev], prev_mapped[prev])) {
                    vmm_slabs[prev].mapped_cells = std::move(prev_mapped[prev]);
                }
            }
            return false;
        }
        prev_mapped[si]   = std::move(slab.mapped_cells);
        slab.mapped_cells = std::move(grow_target);
        grew[si]          = 1;
    }

    if (allow_unmap) {
        for (size_t si = 0; si < vmm_slabs.size(); ++si) {
            auto & slab = vmm_slabs[si];
            std::vector<uint32_t> shrink_target(n_stream, 0);
            bool need_shrink = false;
            for (uint32_t s = 0; s < n_stream; ++s) {
                const uint32_t cur = s < slab.mapped_cells.size() ? slab.mapped_cells[s] : 0u;
                const uint32_t w   = std::min(want[s], slab.kv_rows);
                shrink_target[s] = w;
                if (shrink_target[s] != cur) {
                    need_shrink = true;
                }
            }
            if (!need_shrink) {
                continue;
            }
            if (apply_slab(slab, shrink_target)) {
                slab.mapped_cells = std::move(shrink_target);
            }
        }
    }
    return true;
}

bool llama_kv_cache::vmm_pool_ensure_stream_cells(uint32_t strm, uint32_t n_cells) {
    if (vmm_slabs.empty() || strm >= n_stream || n_cells == 0) {
        return true;
    }
    const uint32_t pad = std::max<uint32_t>(256u, nk_kv_pad_step());
    const uint32_t need = (uint32_t) std::min<uint64_t>(v_cells[strm].size(),
            std::max<uint64_t>(pad, (((uint64_t) n_cells + pad - 1u) / pad) * pad));
    auto apply_slab = [&](vmm_kv_slab & slab, const std::vector<uint32_t> & cells_vec) -> bool {
        std::vector<size_t> offs;
        std::vector<size_t> lens;
        offs.reserve(n_stream);
        lens.reserve(n_stream);
        for (uint32_t s = 0; s < n_stream; ++s) {
            if (cells_vec[s] > 0) {
                offs.push_back((size_t) s * slab.stream_stride);
                lens.push_back((size_t) cells_vec[s] * slab.cell_stride);
            }
        }
        return llama_vmm_set_ranges(slab.buf, slab.be, offs.data(), lens.data(), (int) offs.size());
    };
    std::vector<std::vector<uint32_t>> prev_mapped(vmm_slabs.size());
    std::vector<uint8_t>               modified(vmm_slabs.size(), 0);
    for (size_t si = 0; si < vmm_slabs.size(); ++si) {
        auto & slab = vmm_slabs[si];
        const uint32_t target_c = std::min(need, slab.kv_rows);
        if (slab.mapped_cells[strm] >= target_c) {
            continue;
        }
        std::vector<uint32_t> target = slab.mapped_cells;
        target[strm] = target_c;
        if (!apply_slab(slab, target)) {
            LLAMA_LOG_ERROR("%s: [VMMKVPOOL] failed to map stream %u (%u cells)\n", __func__, strm, target_c);
            for (size_t prev = 0; prev < si; ++prev) {
                if (modified[prev] && apply_slab(vmm_slabs[prev], prev_mapped[prev])) {
                    vmm_slabs[prev].mapped_cells = std::move(prev_mapped[prev]);
                }
            }
            return false;
        }
        prev_mapped[si]   = std::move(slab.mapped_cells);
        slab.mapped_cells = std::move(target);
        modified[si]      = 1;
    }
    return true;
}

bool llama_kv_cache::sj_lazy_sync(const slot_info * active_sinfo, bool allow_unmap) {
    if (sj_lazy_bufs.empty()) {
        return true;
    }
    std::vector<uint8_t> want(n_stream, 0);
    for (uint32_t s = 0; s < n_stream; ++s) {
        if (v_cells[s].get_used() > 0 || (s < sj_kvarn_st.size() && sj_kvarn_st[s].N > 0)) {
            want[s] = 1;
        }
    }
    // Retain source streams referenced by pending deferred seq_cp() until update() finishes copying them.
    for (size_t i = 0; i < sc_info.ssrc.size(); ++i) {
        if (sc_info.ssrc[i] < n_stream) {
            want[sc_info.ssrc[i]] = 1;
        }
    }
    if (active_sinfo != nullptr && !active_sinfo->empty()) {
        for (uint32_t k = 0; k < active_sinfo->n_stream(); ++k) {
            const uint32_t s = active_sinfo->strm[k];
            if (s < n_stream) {
                want[s] = 1;
            }
        }
    }
    auto apply_lb = [&](sj_lazy_vmm_buf & lb, const std::vector<uint8_t> & mask) -> bool {
        std::vector<size_t> offs;
        std::vector<size_t> lens;
        const uint8_t * base = (const uint8_t *) ggml_backend_buffer_get_base(lb.buf);
        for (ggml_tensor * t : lb.tensors) {
            const size_t t_off = (size_t) ((const uint8_t *) t->data - base);
            const size_t nb2   = t->nb[2];
            for (uint32_t s = 0; s < n_stream; ) {
                if (!mask[s]) {
                    ++s;
                    continue;
                }
                uint32_t s_end = s + 1;
                while (s_end < n_stream && mask[s_end]) {
                    ++s_end;
                }
                offs.push_back(t_off + (size_t) s * nb2);
                lens.push_back((size_t) (s_end - s) * nb2);
                s = s_end;
            }
        }
        return llama_vmm_set_ranges(lb.buf, lb.be, offs.data(), lens.data(), (int) offs.size());
    };
    // Two-phase grow-then-reclaim: complete all growth before unmapping any retired streams.
    std::vector<std::vector<uint8_t>> prev_mapped(sj_lazy_bufs.size());
    std::vector<uint8_t>              grew(sj_lazy_bufs.size(), 0);
    for (size_t bi = 0; bi < sj_lazy_bufs.size(); ++bi) {
        auto & lb = sj_lazy_bufs[bi];
        std::vector<uint8_t> grow_target(n_stream, 0);
        bool need_grow = false;
        for (uint32_t s = 0; s < n_stream; ++s) {
            const uint8_t cur = s < lb.mapped_streams.size() ? lb.mapped_streams[s] : 0;
            grow_target[s] = (uint8_t) (cur | want[s]);
            if (grow_target[s] > cur) {
                need_grow = true;
            }
        }
        if (!need_grow) {
            continue;
        }
        if (!apply_lb(lb, grow_target)) {
            LLAMA_LOG_ERROR("%s: [SLOTLAZY] failed to map SJ-KVaRN staging streams\n", __func__);
            for (size_t prev = 0; prev < bi; ++prev) {
                if (grew[prev] && apply_lb(sj_lazy_bufs[prev], prev_mapped[prev])) {
                    sj_lazy_bufs[prev].mapped_streams = std::move(prev_mapped[prev]);
                }
            }
            return false;
        }
        prev_mapped[bi]   = std::move(lb.mapped_streams);
        lb.mapped_streams = std::move(grow_target);
        grew[bi]          = 1;
    }
    if (allow_unmap) {
        for (size_t bi = 0; bi < sj_lazy_bufs.size(); ++bi) {
            auto & lb = sj_lazy_bufs[bi];
            bool need_shrink = false;
            for (uint32_t s = 0; s < n_stream; ++s) {
                const uint8_t cur = s < lb.mapped_streams.size() ? lb.mapped_streams[s] : 0;
                if (want[s] != cur) {
                    need_shrink = true;
                }
            }
            if (!need_shrink) {
                continue;
            }
            if (apply_lb(lb, want)) {
                lb.mapped_streams = want;
            }
        }
    }
    return true;
}

uint32_t llama_kv_cache::resolve_pending_copy_src(uint32_t strm) const {
    uint32_t data_strm = strm;
    for (size_t i = sc_info.sdst.size(); i > 0; --i) {
        if (sc_info.sdst[i - 1] == data_strm) {
            data_strm = sc_info.ssrc[i - 1];
        }
    }
    return data_strm;
}

void llama_kv_cache::prune_dead_sc_info() {
    if (sc_info.empty()) {
        return;
    }
    std::vector<uint8_t> live(n_stream, 0);
    for (uint32_t s = 0; s < n_stream; ++s) {
        if (v_cells[s].get_used() > 0 || (s < sj_kvarn_st.size() && sj_kvarn_st[s].N > 0)) {
            live[s] = 1;
        }
    }
    std::vector<uint8_t> keep(sc_info.ssrc.size(), 0);
    for (size_t i = sc_info.ssrc.size(); i > 0; --i) {
        const size_t k = i - 1;
        const uint32_t ssrc = sc_info.ssrc[k];
        const uint32_t sdst = sc_info.sdst[k];
        if (sdst < n_stream && live[sdst]) {
            keep[k] = 1;
            live[sdst] = 0;
            if (ssrc < n_stream) {
                live[ssrc] = 1;
            }
        }
    }
    stream_copy_info next;
    for (size_t k = 0; k < sc_info.ssrc.size(); ++k) {
        if (keep[k]) {
            next.ssrc.push_back(sc_info.ssrc[k]);
            next.sdst.push_back(sc_info.sdst[k]);
            if (k < sc_info.n_cells.size()) {
                next.n_cells.push_back(sc_info.n_cells[k]);
            }
        }
    }
    sc_info = std::move(next);
}

void llama_kv_cache::restore_sc_info(const stream_copy_info & pending) {
    if (pending.empty()) {
        return;
    }
    // Prepend unexecuted entries ahead of any newer copies queued since init_update().
    stream_copy_info merged = pending;
    merged.ssrc.insert(merged.ssrc.end(), sc_info.ssrc.begin(), sc_info.ssrc.end());
    merged.sdst.insert(merged.sdst.end(), sc_info.sdst.begin(), sc_info.sdst.end());
    merged.n_cells.insert(merged.n_cells.end(), sc_info.n_cells.begin(), sc_info.n_cells.end());
    sc_info = std::move(merged);
}

bool llama_kv_cache::vmm_preflight_sinfo(const slot_info & sinfo) {
    if (vmm_pool_on() && !vmm_pool_sync(&sinfo, /*allow_unmap=*/false)) {
        LLAMA_LOG_ERROR("%s: [VMMKVPOOL] out of VRAM mapping active context cells\n", __func__);
        return false;
    }
    if (sj_lazy_on() && !sj_lazy_sync(&sinfo, /*allow_unmap=*/false)) {
        LLAMA_LOG_ERROR("%s: [SLOTLAZY] out of VRAM mapping active SJ-KVaRN staging streams\n", __func__);
        return false;
    }
    if (elastic_idx_on() && !elastic_idx_sync(&sinfo, /*allow_unmap=*/false)) {
        LLAMA_LOG_ERROR("%s: [ELASTICKV-IDX] out of VRAM mapping active indexer KV cells\n", __func__);
        return false;
    }
    return true;
}

bool llama_kv_cache::sj_lazy_ensure_stream(uint32_t strm) {
    if (sj_lazy_bufs.empty() || strm >= n_stream) {
        return true;
    }
    slot_info tmp;
    tmp.s0 = strm;
    tmp.s1 = strm;
    tmp.strm.push_back((llama_seq_id) strm);
    tmp.idxs.resize(1);
    return sj_lazy_sync(&tmp, /*allow_unmap=*/false);
}

void llama_kv_cache::clear(bool data) {
    scratch_cancel();
    tree1.clear();
    if (cow_alias) {
        sc_info = {};
    }
    for (uint32_t s = 0; s < n_stream; ++s) {
        v_cells[s].reset();
        v_heads[s] = 0;
        if (idx_ring_rows > 0 && s < idx_ring_cell.size()) {
            std::fill(idx_ring_cell[s].begin(), idx_ring_cell[s].end(), UINT32_MAX);
        }
    }

    for (uint32_t s = 0; s < (uint32_t) sj_kvarn_st.size(); ++s) {
        sj_kvarn_reset_stream(s);
    }
    elastic_map_capped = false;
    elastic_oom_seq_id = -1;

    // cache is now empty: any previously invalidated INKLSA index will be populated fresh from pos 0
    {
        std::vector<const ggml_tensor *> ks;
        ks.reserve(layers.size());
        for (const auto & l : layers) {
            if (l.k) {
                ks.push_back(l.k);
            }
            for (const auto * t : l.k_stream) {
                ks.push_back(t);
            }
        }
        if (!ks.empty()) {
            llama_inklsa_reset_valid(ks.data(), ks.size());
        }
    }
    lsa_seal_reset(-1);

    shared_mirror_mark_all();
    if (other && shared_mirror_slot >= 0) {
        auto & sub = other->shared_mirror_subs[(size_t) shared_mirror_slot];
        sub.dirty_all = true;
        sub.rows.clear();
    }

    // Cancel any deferred stream copies before unmapping pages back to 0 MiB.
    sc_info.clear();

    // Unmap all VMM KV pool / lazy SJ-KVaRN staging / elastic KV / elastic indexer pages back to minimal state before clearing.
    (void) vmm_pool_sync(nullptr, /*allow_unmap=*/true);
    (void) sj_lazy_sync(nullptr, /*allow_unmap=*/true);
    if (elastic_idx_on()) {
        (void) elastic_idx_sync(nullptr, /*allow_unmap=*/true);
    }
    if (elastic_on()) {
        tree1seq_async_sync();
        if (sj_kvarn_paged && !sj_kvarn_free.empty()) {
            std::sort(sj_kvarn_free.begin(), sj_kvarn_free.end(), std::greater<int32_t>());
        }
        const uint32_t target_g = elastic_paged() ? elastic_floor_groups : elastic_boot_groups_count();
        if (elastic_n_groups > target_g) {
            (void) elastic_fit_groups(target_g, /*shrink=*/true);
        }
    }

    if (kv_tier.active()) {
        tree1seq_async_sync();
        // B3: Guarantee descending free-list order (lowest record ID at back()) after clear().
        if (sj_kvarn_paged && !sj_kvarn_free.empty()) {
            std::sort(sj_kvarn_free.begin(), sj_kvarn_free.end(), std::greater<int32_t>());
        }
        const uint32_t init_g = kv_tier_boot_groups();
        if (!kv_tier.reset(init_g, kv_tier_be)) {
            LLAMA_LOG_WARN("%s: [KV-TIER] clear() reset could not remap full boot share (%u groups); using surviving mapped prefix\n",
                    __func__, init_g);
        }
        if (llama_lsa_cfg().adapt) {
            llama_lsa_adapt_set_resident_tokens(this, (int64_t) get_size());
        }
    }
    if (data) {
        tree1seq_async_sync();
        for (auto & [_, buf] : ctxs_bufs) {
            ggml_backend_buffer_clear(buf.get(), 0);
        }

        sj_wush_upload(); // EXPERIMENTAL WUSH-KV transforms live in these buffers too

        // Re-initialize turbo rotation matrices after buffer clear (clear zeroes everything)
        if (turbo_rotation != nullptr && turbo_rotation->buffer != nullptr && !ctxs_bufs.no_alloc) {
            #include "turbo-rotation-data.h"
            ggml_backend_tensor_set(turbo_rotation, TURBO_ROTATION_R, 0, 128 * 128 * sizeof(float));
            ggml_backend_tensor_set(turbo_rotation_inv, TURBO_ROTATION_RT, 0, 128 * 128 * sizeof(float));

            // Re-initialize InnerQ scale_inv to all 1.0
            if (turbo_innerq_scale_inv != nullptr && turbo_innerq_scale_inv->buffer != nullptr) {
                float ones[INNERQ_MAX_CHANNELS];
                for (int i = 0; i < INNERQ_MAX_CHANNELS; i++) ones[i] = 1.0f;
                ggml_backend_tensor_set(turbo_innerq_scale_inv, ones, 0, INNERQ_MAX_CHANNELS * sizeof(float));
            }
        }
    }
}

// INKKV: the SJ-KVaRN seq_rm rules without changing anything (see seq_rm); p0/p1 already clamped. Fills the streams to
// reset / truncate when asked.
bool llama_kv_cache::sj_kvarn_rm_plan(llama_seq_id seq_id, llama_pos p0, llama_pos p1,
        std::vector<uint32_t> * s_reset, std::vector<uint32_t> * s_trunc) const {
    const uint32_t s_beg = seq_id >= 0 ? seq_to_stream[seq_id] : 0;
    const uint32_t s_end = seq_id >= 0 ? s_beg + 1 : n_stream;
    for (uint32_t strm = s_beg; strm < s_end; ++strm) {
        const auto & st = sj_kvarn_st[strm];
        const uint32_t n_present = v_cells[strm].used_max_p1();
        // the rules count cells: positions [p0, p1) are the cells [c0, c1)
        const uint32_t c0 = sj_kvarn_cell_of(strm, p0);
        const uint32_t c1 = sj_kvarn_cell_of(strm, p1);
        if (c0 == 0 && c1 >= n_present) {
            if (s_reset) { s_reset->push_back(strm); }
        } else if (c0 < n_present && c1 < n_present) {
            LLAMA_LOG_WARN("%s: SJ-KVaRN cache: cannot remove positions [%d, %d): cells [%u, %u) would remain behind a hole\n",
                    __func__, p0, p1, c1, n_present);
            return false;
        } else if (st.B > sj_kvarn.sink && c0 < n_present &&
                   (c0 < st.B || (sj_kvarn_split_grid && sj_kvarn_replay_B(c0) < st.B))) {
            // [#197] full grid schedule (restore grid: llama_sj_kvarn_prefill_cut()): a cut at or above B also reopens the groups a prefill of [0, p0) would not
            // have sealed yet (B ran ahead on the removed positions), so the re-prefill matches a cold one
            // a suffix below B goes through sj_kvarn_truncate_body(): groups whose staging rows are still in the
            // ring are reopened, below them only a cut on a group boundary works (whole records are dropped)
            uint32_t B_new = 0;
            const bool tgt = sj_kvarn_truncate_target(strm, c0, B_new);
            if (!tgt && c0 >= st.B) {
                continue; // [#197] grid reopen above B is best effort: the old suffix rule (B unchanged) applies
            }
            if (!tgt) {
                LLAMA_LOG_WARN("%s: SJ-KVaRN cache: cannot remove positions [%d, %d): cells below %u are sealed, the ring no "
                        "longer holds the rows below cell %u and it is not on a group boundary (truncate at llama_sj_kvarn_rm_floor())\n",
                        __func__, p0, p1, st.B, c0);
                return false;
            }
            if (s_trunc) { s_trunc->push_back(strm); }
        }
    }
    return true;
}

bool llama_kv_cache::sj_kvarn_swa_can_rm(llama_seq_id seq_id, llama_pos p0, llama_pos p1) const {
    if (!sj_kvarn_swa || p0 <= 0) { return true; }
    GGML_ASSERT(seq_id == -1 || (seq_id >= 0 && (size_t) seq_id < seq_to_stream.size()));
    const uint32_t first = seq_id >= 0 ? seq_to_stream[seq_id] : 0;
    const uint32_t last = seq_id >= 0 ? first + 1 : n_stream;
    for (uint32_t strm = first; strm < last; ++strm) {
        const llama_seq_id id = seq_id >= 0 ? seq_id : (llama_seq_id) strm;
        const auto & cells = v_cells[strm];
        const llama_pos end = cells.seq_pos_max(id);
        if (p0 <= end && (p1 < 0 || p1 > end) &&
            cells.seq_pos_min(id) > std::max<llama_pos>(0, p0 - (int64_t) n_swa + 1)) {
            return false;
        }
    }
    return true;
}

bool llama_kv_cache::sj_kvarn_can_seq_rm(llama_seq_id seq_id, llama_pos p0, llama_pos p1) const {
    if (other || !sj_kvarn.enabled()) {
        return true;
    }
    if (sj_kvarn_swa) {
        return sj_kvarn_swa_can_rm(seq_id, p0, p1); // bounded SJ sliding window: no sealed body, ring rules do not apply
    }
    GGML_ASSERT(seq_id == -1 || (seq_id >= 0 && (size_t) seq_id < seq_to_stream.size()));
    if (p0 < 0) {
        p0 = 0;
    }
    if (p1 < 0) {
        p1 = std::numeric_limits<llama_pos>::max();
    }
    return p1 <= p0 || sj_kvarn_rm_plan(seq_id, p0, p1, nullptr, nullptr);
}

bool llama_kv_cache::seq_rm(llama_seq_id seq_id, llama_pos p0, llama_pos p1) {
    // Safe while block KV streaming is active: this only edits cell bookkeeping (which
    // positions and sequence ids a slot holds). No K/V bytes move, so the host cache stays
    // authoritative and the resident GPU mirror stays valid - a freed slot is not attended
    // again until some later ubatch writes it through set_rows, which marks the row dirty
    // and refreshes the mirror exactly as it does for a slot that was never used.
    // seq_cp and seq_add (K-shift) still refuse: the first aliases one slot into a second
    // sequence, the second rewrites K in place on the GPU.

    // TODO: refactor [TAG_KV_CACHE_SHARE_CELLS]
    if (other) {
        return true;
    }

    // TODO: fix incosistent handling of `seq_id < 0` and `seq_id == -1` in the codebase [TAG_LLAMA_SEQ_ID_NEG]
    GGML_ASSERT(seq_id == -1 || (seq_id >= 0 && (size_t) seq_id < seq_to_stream.size()));

    if (p0 < 0) {
        p0 = 0;
    }

    if (p1 < 0) {
        p1 = std::numeric_limits<llama_pos>::max();
    }

    if (!sj_kvarn_swa_can_rm(seq_id, p0, p1)) {
        return false;
    }

    if (sj_kvarn.enabled() && !sj_kvarn_swa && p1 > p0) {
        // Cells sit at their positions (cell index == position), so besides a full clear only a suffix [p0, end) can
        // go: a hole or a prefix would let the next ubatch land in a freed cell below the frontier. A suffix at or
        // above the sealed end B leaves B, B_prev, B_pending and draining valid. A suffix below B goes through
        // sj_kvarn_truncate_body(): groups whose staging rows are still in the ring are reopened (they re-seal from
        // the same rows into the same records), below them only a cut on a group boundary works (whole records are
        // dropped). A cut at or below the sink drops every record.
        // Every stream holds one sequence, so the rules apply per stream: the sequence's own stream, or every
        // stream for seq_id == -1 (checked for all of them before any is changed).
        std::vector<uint32_t> s_reset;
        std::vector<uint32_t> s_trunc;
        if (!sj_kvarn_rm_plan(seq_id, p0, p1, &s_reset, &s_trunc)) {
            return false;
        }
        for (uint32_t s = seq_id >= 0 ? seq_to_stream[seq_id] : 0; s < (seq_id >= 0 ? seq_to_stream[seq_id] + 1 : n_stream); ++s) {
            if (!sj_kvarn_st[s].lsa_ckpts.empty()) {
                lsa_ckpt_drop(s, sj_kvarn_cell_of(s, p0));
            }
        }
        for (uint32_t strm : s_trunc) {
            const uint32_t c0 = sj_kvarn_cell_of(strm, p0);
            const bool ok = sj_kvarn_truncate_body(strm, c0);
            GGML_ASSERT(ok);
            // a deep truncation below the sealed end that splits a 256-aligned block invalidates any INKLSA-SJ index
            // immediately (before can_reuse) so the next decode falls back to dense instead of scoring a partial block
            if (c0 % 256 != 0 && lsa_ckpt_keep_on()) {
                llama_lsa_ctx_scope lsa_ctx(this);
                const auto ks = lsa_k_tensors(); // the LSA index has one row a cell: the cells below c0 keep theirs
                llama_seq_id seq = seq_id; // the one that lives in this stream
                for (llama_seq_id q = 0; seq < 0 && q < (llama_seq_id) seq_to_stream.size(); ++q) {
                    seq = seq_to_stream[q] == strm ? q : seq;
                }
                if (!llama_lsa_idx_cut_keep(ks.data(), ks.size(), seq, (int32_t) strm, c0)) {
                    lsa_idx_invalidate("seq_rm_trunc", llama_lsa_stream_of(seq)); // -1 without LLAMA_LSA_MULTI: the one index there is
                }
            } else if (c0 % 256 != 0) {
                lsa_idx_invalidate("seq_rm_trunc", (int32_t) strm);
            }
        }
        for (uint32_t strm : s_reset) {
            sj_kvarn_reset_stream(strm);
        }
    }

    if (!tree1.empty() && p1 > p0) {
        if (seq_id < 0) {
            tree1.clear();
        } else {
            tree1.erase(seq_id);
        }
    }

    if (seq_id >= 0) {
        auto & cells = v_cells[seq_to_stream[seq_id]];
        auto & head  = v_heads[seq_to_stream[seq_id]];

        uint32_t new_head = cells.size();

        // fork (bookkeep) = upstream #32380: visit only the cells of seq_id in the removed range (kv-cells seq_pos index),
        // not all cells. LLAMA_BOOKKEEP_KV=0 is the kill switch back to the scan; tests/test-kv-cache.cpp proves both
        // leave identical cell bookkeeping.
        static const bool bookkeep_kv = [] {
            const char * e = getenv("LLAMA_BOOKKEEP_KV");
            const bool on = !(e && strcmp(e, "0") == 0);  // default on (owner 2026-10-22); 0 turns it off
            LLAMA_LOG_INFO("[BOOKKEEP] seq_rm: %s\n", on ? "seq_pos index walk (upstream #32380)" : "O(n_cells) scan (LLAMA_BOOKKEEP_KV=0)");
            return on;
        }();
        const uint32_t strm = seq_to_stream[seq_id];
        const bool lsa_seal = !in_prepare && llama_lsa_cfg().page_sum;
        std::vector<uint32_t> emptied;
        auto on_empty = [&](uint32_t i) {
            if (!in_prepare) {
                invalidate_idx_ring_cell(strm, i);
            }
            if (lsa_seal) {
                emptied.push_back(i);
            }
        };
        if (bookkeep_kv) {
            new_head = cells.seq_rm(seq_id, p0, p1, on_empty);
        } else {
            // fork: SJ-KVaRN positions never decrease along the cells, so only the cells [cell_of(p0), cell_of(p1)) can match
            const uint32_t i_beg = sj_kvarn.enabled() && !sj_kvarn_swa ? sj_kvarn_cell_of(strm, p0) : 0;
            const uint32_t i_end = sj_kvarn.enabled() && !sj_kvarn_swa ? sj_kvarn_cell_of(strm, p1) : cells.size();
            new_head = cells.seq_rm_scan(seq_id, p0, p1, i_beg, i_end, on_empty);
        }
        lsa_seal_removed(strm, emptied);

        // If we freed up a slot, set head to it so searching can start there.
        if (new_head != cells.size() && new_head < head) {
            head = new_head;
        }
    } else {
        // match any sequence
        for (uint32_t s = 0; s < n_stream; ++s) {
            auto & cells = v_cells[s];
            auto & head  = v_heads[s];

            uint32_t new_head = cells.size();
            const bool lsa_seal = !in_prepare && llama_lsa_cfg().page_sum;
            std::vector<uint32_t> emptied;

            const uint32_t i_beg = sj_kvarn.enabled() && !sj_kvarn_swa ? sj_kvarn_cell_of(s, p0) : 0; // fork: SJ-KVaRN, see above
            const uint32_t i_end = sj_kvarn.enabled() && !sj_kvarn_swa ? sj_kvarn_cell_of(s, p1) : cells.size();
            for (uint32_t i = i_beg; i < i_end; ++i) {
                if (!cells.pos_in(i, p0, p1)) {
                    continue;
                }

                if (!cells.is_empty(i)) {
                    cells.rm(i);
                    if (!in_prepare) {
                        invalidate_idx_ring_cell(s, i);
                    }
                    if (lsa_seal) {
                        emptied.push_back(i);
                    }
                }

                if (new_head == cells.size()) {
                    new_head = i;
                }
            }
            lsa_seal_removed(s, emptied);

            // If we freed up a slot, set head to it so searching can start there.
            if (new_head != cells.size() && new_head < head) {
                head = new_head;
            }
        }
    }

    // Keep SJ-KVaRN's visible cell frontier st.N in sync after suffix trims above the sealed end B
    // (e.g. speculative draft / draft-ahead rollbacks via seq_rm(seq, base_pos, -1)).
    if (sj_kvarn.enabled() && !sj_kvarn_swa && p1 > p0) {
        const uint32_t s_beg = seq_id >= 0 ? seq_to_stream[seq_id] : 0;
        const uint32_t s_end = seq_id >= 0 ? s_beg + 1 : n_stream;
        for (uint32_t s = s_beg; s < s_end; ++s) {
            if (s < sj_kvarn_st.size()) {
                const uint32_t new_n = v_cells[s].used_max_p1();
                auto & st = sj_kvarn_st[s];
                if (st.N > new_n && (st.B_pending == st.B || st.B_pending <= new_n)) {
                    st.N        = new_n;
                    st.exact_at = -1;
                }
            }
        }
    }

    // re-validate INKLSA indices per stream whenever a stream becomes completely empty (e.g. llama-server slot reset via seq_rm(seq, 0, -1))
    {
        std::vector<const ggml_tensor *> ks;
        for (uint32_t s = 0; s < n_stream; ++s) {
            if (v_cells[s].get_used() > 0) {
                continue;
            }
            if (ks.empty()) {
                ks.reserve(layers.size());
                for (const auto & l : layers) {
                    if (l.k) {
                        ks.push_back(l.k);
                    }
                    for (const auto * t : l.k_stream) {
                        ks.push_back(t);
                    }
                }
                if (ks.empty()) {
                    break;
                }
            }
            llama_inklsa_reset_valid_stream(ks.data(), ks.size(), (int32_t) s);
            if (!in_prepare) {
                lsa_seal_reset((int32_t) s);
            }
        }
    }

    if (!in_prepare) {
        prune_dead_sc_info();
        (void) vmm_pool_sync(nullptr, /*allow_unmap=*/true);
        (void) sj_lazy_sync(nullptr, /*allow_unmap=*/true);
        if (elastic_plain_on()) {
            (void) elastic_idx_sync(nullptr, /*allow_unmap=*/true);
        }
        if (elastic_on() && !sj_kvarn_paged && !elastic_kv_lend_active) {
            const uint32_t want_g = elastic_groups_for(elastic_used_cells_max());
            if (elastic_n_groups > want_g) {
                tree1seq_async_sync();
                (void) elastic_fit_groups(want_g, /*shrink=*/true);
            }
        }
        kv_tier_reclaim_if_empty();
    }
    return true;
}

void llama_kv_cache::kv_tier_reclaim_if_empty() {
    if (!kv_tier.active()) {
        return;
    }
    const uint32_t init_g = kv_tier_boot_groups();
    bool need_reclaim = kv_tier.any_hybrid();
    if (!need_reclaim) {
        for (const auto & e : kv_tier.get_entries()) {
            const uint32_t entry_init = llama_kv_tier_boot_groups_capped(
                    init_g, e.total_records, e.spec.record_cells, e.hot_ceiling_cells);
            if (e.mapped_groups > entry_init) {
                need_reclaim = true;
                break;
            }
        }
    }
    if (!need_reclaim) {
        return;
    }
    for (uint32_t s = 0; s < n_stream; ++s) {
        if (v_cells[s].get_used() > 0) {
            return;
        }
        if (sj_kvarn.enabled() && s < sj_kvarn_st.size() &&
            (sj_kvarn_st[s].N > 0 || sj_kvarn_st[s].B > sj_kvarn.sink)) {
            return;
        }
    }
    if (sj_kvarn_paged) {
        for (uint32_t r = 0; r < sj_kvarn_ref.size(); ++r) {
            if (sj_kvarn_ref[r] > 0) {
                return;
            }
        }
    }
    tree1seq_async_sync();
    if (sj_kvarn_paged && !sj_kvarn_free.empty()) {
        std::sort(sj_kvarn_free.begin(), sj_kvarn_free.end(), std::greater<int32_t>());
    }
    if (!kv_tier.reset(init_g, kv_tier_be)) {
        LLAMA_LOG_WARN("%s: [KV-TIER] empty-cache reset could not remap full boot share (%u groups)\n",
                __func__, init_g);
    }
    if (llama_lsa_cfg().adapt) {
        llama_lsa_adapt_set_resident_tokens(this, (int64_t) get_size());
    }
}

static bool kv_copy_trace_enabled() {
    static const bool enabled = [] {
        const char * value = std::getenv("LLAMA_KV_COPY_TRACE");
        return value != nullptr && std::atoi(value) != 0;
    }();
    return enabled;
}

void llama_kv_cache::seq_cp(llama_seq_id seq_id_src, llama_seq_id seq_id_dst, llama_pos p0, llama_pos p1) {
    // [HYDRA] the two cards hold different cells of a data-parallel layer's cache: a copy across cards would miss its rows
    if (llama_hydra_active(model) && llama_hydra_seq_dev(seq_id_src) != llama_hydra_seq_dev(seq_id_dst)) {
        GGML_ABORT("LLAMA_TSPLIT_HYDRA: seq_cp between sequences of different cards is not supported (shared prefixes, parallel completions)");
    }
    scratch_cancel();
    if (kv_stream_runtime.runtime != nullptr) {
        throw std::runtime_error("seq_cp is not supported while block KV streaming is active");
    }
    // TODO: refactor [TAG_KV_CACHE_SHARE_CELLS]
    if (other) {
        if (kv_copy_trace_enabled()) {
            LLAMA_LOG_WARN("%s: KV fork %d -> %d skipped for borrowed cache\n", __func__, seq_id_src, seq_id_dst);
        }
        return;
    }

    GGML_ASSERT(seq_id_src >= 0 && (size_t) seq_id_src < seq_to_stream.size());
    GGML_ASSERT(seq_id_dst >= 0 && (size_t) seq_id_dst < seq_to_stream.size());

    const auto s0 = seq_to_stream[seq_id_src];
    const auto s1 = seq_to_stream[seq_id_dst];

    if (kv_copy_trace_enabled()) {
        LLAMA_LOG_WARN("%s: KV fork %d -> %d, stream %u -> %u, SJ-KVaRN %d\n",
                __func__, seq_id_src, seq_id_dst, s0, s1, sj_kvarn.enabled());
    }

    if (s0 == s1) {
        // since both sequences are in the same stream, no data copy is necessary
        // we just have to update the cells meta data

        auto & cells = v_cells[s0];

        if (seq_id_src == seq_id_dst) {
            return;
        }

        if (p0 < 0) {
            p0 = 0;
        }

        if (p1 < 0) {
            p1 = std::numeric_limits<llama_pos>::max();
        }

        for (uint32_t i = 0; i < cells.size(); ++i) {
            if (!cells.pos_in(i, p0, p1)) {
                continue;
            }

            if (cells.seq_has(i, seq_id_src)) {
                cells.seq_add(i, seq_id_dst);
            }
        }

        return;
    }

    // cross-stream sequence copies require to copy the actual buffer data

    bool is_full = true;

    if (p0 > 0 && p0 + 1 < (int) get_size()) {
        is_full = false;
    }

    if (p1 > 0 && p1 + 1 < (int) get_size()) {
        is_full = false;
    }

    if (!is_full) {
        // logged first: a caller that does not catch ends in std::terminate, which prints no location
        LLAMA_LOG_ERROR("%s: refused: seq %d -> %d, range [%d, %d): only whole sequences can be copied across streams\n",
                __func__, seq_id_src, seq_id_dst, p0, p1);
        throw std::runtime_error("seq_cp() is only supported for full KV buffers");
    }
    // Check before queuing a copy or changing destination metadata. The server
    // can abandon prefix reuse and read the prompt if a seal did not complete.
    if (sj_kvarn.enabled() && sj_kvarn_st[s0].B_pending != sj_kvarn_st[s0].B) {
        LLAMA_LOG_ERROR("%s: refused: seq %d -> %d while a seal of the source stream is pending\n", __func__, seq_id_src, seq_id_dst);
        throw std::runtime_error("SJ-KVaRN cache: seq_cp while a seal is pending");
    }

    // enqueue the copy operation - the buffer copy will be performed during the next update
    sc_info.ssrc.push_back(s0);
    sc_info.sdst.push_back(s1);

    v_cells[s1].reset();
    for (uint32_t i = 0; i < v_cells[s0].size(); ++i) {
        if (v_cells[s0].seq_has(i, seq_id_src)) {
            llama_pos pos   = v_cells[s0].pos_get(i);
            llama_pos shift = v_cells[s0].get_shift(i);

            llama_kv_cell_ext ext = v_cells[s0].ext_get(i);

            if (shift != 0) {
                pos -= shift;
                assert(pos >= 0);
            }

            v_cells[s1].pos_set(i, pos);
            v_cells[s1].seq_add(i, seq_id_dst);

            if (shift != 0) {
                v_cells[s1].pos_add(i, shift);
            }

            v_cells[s1].ext_set(i, ext);
        }
    }

    v_heads[s1] = v_heads[s0];
    sc_info.n_cells.push_back(v_cells[s1].used_max_p1());

    if (idx_ring_rows > 0) {
        idx_ring_cell[s1] = idx_ring_cell[s0];
    }

    if (sj_kvarn.enabled()) {
        // the ring/sink rows follow with the stream buffer copy in update(); sealed records are immutable, so
        // the destination shares them (reference counts) instead of copying the body
        const auto & src = sj_kvarn_st[s0];
        sj_kvarn_reset_stream(s1);
        auto & dst = sj_kvarn_st[s1];
        dst.B        = src.B;
        dst.B_prev   = src.B_prev;
        dst.B_pending = src.B_pending;
        dst.N        = src.N;
        dst.draining = src.draining;
        dst.ring_lo  = src.ring_lo;
        dst.row_hi   = src.row_hi;
        if (sj_kvarn_paged) {
            const uint32_t n_sealed = (src.B - sj_kvarn.sink)/sj_kvarn.group;
            for (uint32_t g = 0; g < n_sealed; ++g) {
                const int32_t r = src.table[g];
                GGML_ASSERT(r >= 0 && sj_kvarn_ref[r] > 0 && sj_kvarn_ref[r] < UINT16_MAX);
                dst.table[g] = r;
                sj_kvarn_ref[r]++;
            }
        }
        // cross-stream copy does not copy the INKLSA block-mean index slice for s1: invalidate s1 only
        lsa_idx_invalidate("seq_cp", (int32_t) s1);
    }

    //for (uint32_t s = 0; s < n_stream; ++s) {
    //    LLAMA_LOG_WARN("%s: seq %d: min = %d, max = %d\n", __func__, s, v_cells[s].seq_pos_min(s), v_cells[s].seq_pos_max(s));
    //}
}

void llama_kv_cache::seq_keep(llama_seq_id seq_id) {
    // TODO: refactor [TAG_KV_CACHE_SHARE_CELLS]
    if (other) {
        return;
    }

    GGML_ASSERT(seq_id >= 0 && (size_t) seq_id < seq_to_stream.size());

    if (!tree1.empty()) {
        for (auto it = tree1.begin(); it != tree1.end(); ) {
            if (it->first != seq_id) {
                it = tree1.erase(it);
            } else {
                ++it;
            }
        }
    }

    const uint32_t keep_strm = seq_to_stream[seq_id];
    const bool lsa_seal = !in_prepare && llama_lsa_cfg().page_sum;
    for (uint32_t s = 0; s < n_stream; ++s) {
        if (s == keep_strm) {
            continue;
        }
        v_cells[s].reset();
        v_heads[s] = 0;
        if (idx_ring_rows > 0 && s < idx_ring_cell.size()) {
            std::fill(idx_ring_cell[s].begin(), idx_ring_cell[s].end(), UINT32_MAX);
        }
        if (s < sj_kvarn_st.size()) {
            sj_kvarn_reset_stream(s);
        }
        if (lsa_seal) {
            lsa_seal_reset((int32_t) s);
        }
    }

    auto & cells = v_cells[keep_strm];
    auto & head  = v_heads[keep_strm];

    uint32_t new_head = cells.size();
    std::vector<uint32_t> emptied;

    for (uint32_t i = 0; i < cells.size(); ++i) {
        if (cells.seq_keep(i, seq_id)) {
            invalidate_idx_ring_cell(keep_strm, i);
            if (lsa_seal) {
                emptied.push_back(i);
            }
            if (new_head == cells.size()) {
                new_head = i;
            }
        }
    }
    if (lsa_seal && cells.get_used() == 0) {
        lsa_seal_reset((int32_t) keep_strm);
    } else {
        lsa_seal_removed(keep_strm, emptied, /*keep =*/ true);
    }

    // If we freed up a slot, set head to it so searching can start there.
    if (new_head != cells.size() && new_head < head) {
        head = new_head;
    }

    if (!in_prepare) {
        prune_dead_sc_info();
        (void) vmm_pool_sync(nullptr, /*allow_unmap=*/true);
        (void) sj_lazy_sync(nullptr, /*allow_unmap=*/true);
        if (elastic_plain_on()) {
            (void) elastic_idx_sync(nullptr, /*allow_unmap=*/true);
        }
        if (elastic_on() && !sj_kvarn_paged && !elastic_kv_lend_active) {
            const uint32_t want_g = elastic_groups_for(elastic_used_cells_max());
            if (elastic_n_groups > want_g) {
                tree1seq_async_sync();
                (void) elastic_fit_groups(want_g, /*shrink=*/true);
            }
        }
        kv_tier_reclaim_if_empty();
    }
}

void llama_kv_cache::seq_add(llama_seq_id seq_id, llama_pos p0, llama_pos p1, llama_pos shift) {
    if (kv_stream_runtime.runtime != nullptr) {
        throw std::runtime_error("seq_add (K-shift) is not supported while block KV streaming is active");
    }
    // TODO: refactor [TAG_KV_CACHE_SHARE_CELLS]
    if (other) {
        return;
    }

    GGML_ASSERT(seq_id >= 0 && (size_t) seq_id < seq_to_stream.size());
    GGML_ASSERT(hparams.n_pos_per_embd() == 1 && "seq_add() is only supported for n_pos_per_embd() == 1");

    auto & cells = v_cells[seq_to_stream[seq_id]];
    auto & head  = v_heads[seq_to_stream[seq_id]];

    if (shift == 0) {
        return;
    }

    uint32_t new_head = cells.size();

    if (p0 < 0) {
        p0 = 0;
    }

    if (p1 < 0) {
        p1 = std::numeric_limits<llama_pos>::max();
    }

    // If there is no range then return early to avoid looping over all cells.
    if (p0 == p1) {
        return;
    }

    for (uint32_t i = 0; i < cells.size(); ++i) {
        if (!cells.pos_in(i, p0, p1)) {
            continue;
        }

        if (cells.seq_has(i, seq_id)) {
            if (cells.pos_add(i, shift)) {
                invalidate_idx_ring_cell(seq_to_stream[seq_id], i);
                if (new_head == cells.size()) {
                    new_head = i;
                }
            }
        }
    }

    // If we freed up a slot, set head to it so searching can start there.
    // Otherwise we just start the next search from the beginning.
    head = new_head != cells.size() ? new_head : 0;
}

void llama_kv_cache::seq_div(llama_seq_id seq_id, llama_pos p0, llama_pos p1, int d) {
    // TODO: refactor [TAG_KV_CACHE_SHARE_CELLS]
    if (other) {
        return;
    }

    GGML_ASSERT(seq_id >= 0 && (size_t) seq_id < seq_to_stream.size());
    GGML_ASSERT(hparams.n_pos_per_embd() == 1 && "seq_div() is only supported for n_pos_per_embd() == 1");

    auto & cells = v_cells[seq_to_stream[seq_id]];

    if (d == 1) {
        return;
    }

    if (p0 < 0) {
        p0 = 0;
    }

    if (p1 < 0) {
        p1 = std::numeric_limits<llama_pos>::max();
    }

    // If there is no range then return early to avoid looping over the cache.
    if (p0 == p1) {
        return;
    }

    for (uint32_t i = 0; i < cells.size(); ++i) {
        if (!cells.pos_in(i, p0, p1)) {
            continue;
        }

        if (cells.seq_has(i, seq_id)) {
            cells.pos_div(i, d);
        }
    }
}

llama_pos llama_kv_cache::seq_pos_min(llama_seq_id seq_id) const {
    // TODO: refactor [TAG_KV_CACHE_SHARE_CELLS]
    if (other) {
        return other->seq_pos_min(seq_id);
    }

    GGML_ASSERT(seq_id >= 0 && (size_t) seq_id < seq_to_stream.size());

    const auto & cells = v_cells[seq_to_stream[seq_id]];

    return cells.seq_pos_min(seq_id);
}

llama_pos llama_kv_cache::seq_pos_max(llama_seq_id seq_id) const {
    // TODO: refactor [TAG_KV_CACHE_SHARE_CELLS]
    if (other) {
        return other->seq_pos_max(seq_id);
    }

    GGML_ASSERT(seq_id >= 0 && (size_t) seq_id < seq_to_stream.size());

    const auto & cells = v_cells[seq_to_stream[seq_id]];

    return cells.seq_pos_max(seq_id);
}

std::map<ggml_backend_buffer_type_t, size_t> llama_kv_cache::memory_breakdown() const {
    std::map<ggml_backend_buffer_type_t, size_t> ret;
    for (const auto & [ctx, buf] : ctxs_bufs) {
        ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(buf.get());

        // M2: Dynamic Tiered KV Cache (CUDA_KV_Tier_* or Meta-wrapped CUDA_KV_Tier_*) reports actual
        // mapped VRAM + metadata + pinned host RAM (and initial Stage 1 boot footprint in no_alloc fit mode).
        if (llama_buft_is_kv_tier(buft)) {
            auto * dev = ggml_backend_buft_get_device(buft);
            auto * dev_buft = dev ? ggml_backend_dev_buffer_type(dev) : buft;
            const size_t n_sub = ggml_backend_meta_buft_n_bufts(buft);
            if (n_sub > 0) {
                size_t max_card_bytes = 0;
                size_t total_host_bytes = 0;
                if (ctxs_bufs.no_alloc) {
                    size_t n_nonview = 0;
                    for (auto * t = ggml_get_first_tensor(ctx.get()); t; t = ggml_get_next_tensor(ctx.get(), t)) {
                        if (!t->view_src) { ++n_nonview; }
                    }
                    for (size_t j = 0; j < n_sub; ++j) {
                        ggml_backend_buffer_type_t sbuft = ggml_backend_meta_buft_simple_buft(buft, j);
                        ggml_init_params pp = { std::max<size_t>(1, n_nonview) * ggml_tensor_overhead(), nullptr, true };
                        ggml_context_ptr sctx { ggml_init(pp) };
                        for (auto * t = ggml_get_first_tensor(ctx.get()); t; t = ggml_get_next_tensor(ctx.get(), t)) {
                            if (t->view_src) { continue; }
                            int64_t ne[GGML_MAX_DIMS] = { t->ne[0], t->ne[1], t->ne[2], t->ne[3] };
                            if (ggml_nelements(t) != 0) {
                                const ggml_backend_meta_split_state ss = llama_meta_device_get_split_state(t,
                                        const_cast<llama_meta_device_get_split_state_userdata *>(&model.get_split_state_ud));
                                if (ss.axis >= 0 && ss.axis < GGML_MAX_DIMS) {
                                    int64_t n = 0;
                                    for (size_t s = 0; s < ss.n_segments; ++s) { n += ss.ne[s * n_sub + j] * ss.nr[s]; }
                                    ne[ss.axis] = n;
                                } else if (ss.axis == GGML_BACKEND_SPLIT_AXIS_NONE && ss.ne[j] == 0) {
                                    for (int k = 0; k < GGML_MAX_DIMS; ++k) { ne[k] = 0; }
                                }
                            }
                            ggml_tensor * tj = ggml_new_tensor(sctx.get(), t->type, GGML_MAX_DIMS, ne);
                            tj->op = t->op;
                            memcpy(tj->op_params, t->op_params, sizeof(t->op_params));
                            ggml_set_name(tj, t->name);
                        }
                        const size_t card_j = llama_buft_is_kv_tier_simple(sbuft)
                                ? kv_tier_fit_estimate(sctx.get(), sbuft)
                                : ggml_backend_alloc_ctx_tensors_from_buft_size(sctx.get(), sbuft);
                        max_card_bytes = std::max(max_card_bytes, card_j);
                    }
                } else {
                    const ggml_tensor * first_t = nullptr;
                    for (auto * t = ggml_get_first_tensor(ctx.get()); t; t = ggml_get_next_tensor(ctx.get(), t)) {
                        if (!t->view_src) { first_t = t; break; }
                    }
                    using stats_fn_t = bool (*)(ggml_backend_buffer_t, llama_kv_tier_stats *);
                    for (size_t j = 0; j < n_sub; ++j) {
                        ggml_backend_buffer_type_t sbuft = ggml_backend_meta_buft_simple_buft(buft, j);
                        ggml_backend_dev_t sdev = sbuft ? ggml_backend_buft_get_device(sbuft) : nullptr;
                        const ggml_tensor * st = first_t ? ggml_backend_meta_buffer_get_simple_tensor(first_t, j, /*mirrored_only =*/ false) : nullptr;
                        if (st && st->buffer && sdev && llama_buft_is_kv_tier_simple(sbuft)) {
                            auto * stats_fn = reinterpret_cast<stats_fn_t>(ggml_backend_reg_get_proc_address(
                                    ggml_backend_dev_backend_reg(sdev), "ggml_backend_cuda_kv_tier_get_stats"));
                            llama_kv_tier_stats ks{};
                            if (stats_fn && stats_fn(st->buffer, &ks)) {
                                max_card_bytes = std::max(max_card_bytes, ks.vmm_mapped + ks.meta_vram_bytes);
                                total_host_bytes += ks.pinned_host_bytes;
                            } else {
                                max_card_bytes = std::max(max_card_bytes, ggml_backend_buffer_get_size(st->buffer));
                            }
                        } else if (st && st->buffer) {
                            max_card_bytes = std::max(max_card_bytes, ggml_backend_buffer_get_size(st->buffer));
                        }
                    }
                }
                ret[dev_buft] += max_card_bytes;
                if (total_host_bytes > 0) {
                    ret[ggml_backend_cpu_buffer_type()] += total_host_bytes;
                }
            } else if (ctxs_bufs.no_alloc) {
                ret[dev_buft] += kv_tier_fit_estimate(ctx.get(), buft);
            } else {
                using stats_fn_t = bool (*)(ggml_backend_buffer_t, llama_kv_tier_stats *);
                auto * stats_fn = dev ? reinterpret_cast<stats_fn_t>(ggml_backend_reg_get_proc_address(
                        ggml_backend_dev_backend_reg(dev), "ggml_backend_cuda_kv_tier_get_stats")) : nullptr;
                llama_kv_tier_stats st{};
                if (stats_fn && stats_fn(buf.get(), &st)) {
                    ret[dev_buft] += st.vmm_mapped + st.meta_vram_bytes;
                    if (st.pinned_host_bytes > 0) {
                        ret[ggml_backend_cpu_buffer_type()] += st.pinned_host_bytes;
                    }
                } else {
                    ret[dev_buft] += ggml_backend_buffer_get_size(buf.get());
                }
            }
        } else if (llama_buft_is_split_body(buft)) {
            auto * dev = ggml_backend_buft_get_device(buft);
            using bytes_fn = size_t (*)(ggml_backend_buffer_type_t, const ggml_tensor *);
            using shared_bytes_fn = size_t (*)(ggml_backend_buffer_type_t, const ggml_context *);
            const size_t n_sub = ggml_backend_meta_buft_n_bufts(buft);
            if (n_sub > 0) {
                size_t n_nonview = 0;
                for (auto * t = ggml_get_first_tensor(ctx.get()); t; t = ggml_get_next_tensor(ctx.get(), t)) {
                    if (!t->view_src) {
                        ++n_nonview;
                    }
                }
                size_t max_card_bytes = 0;
                size_t total_host_bytes = 0;
                for (size_t j = 0; j < n_sub; ++j) {
                    ggml_backend_buffer_type_t sbuft = ggml_backend_meta_buft_simple_buft(buft, j);
                    ggml_backend_dev_t sdev = ggml_backend_buft_get_device(sbuft);
                    ggml_init_params pp = { std::max<size_t>(1, n_nonview) * ggml_tensor_overhead(), nullptr, true };
                    ggml_context_ptr sctx { ggml_init(pp) };
                    for (auto * t = ggml_get_first_tensor(ctx.get()); t; t = ggml_get_next_tensor(ctx.get(), t)) {
                        if (t->view_src) {
                            continue;
                        }
                        int64_t ne[GGML_MAX_DIMS];
                        for (int k = 0; k < GGML_MAX_DIMS; ++k) {
                            ne[k] = t->ne[k];
                        }
                        ggml_backend_buffer_t st_buf = nullptr;
                        if (!ctxs_bufs.no_alloc) {
                            if (const ggml_tensor * st = ggml_backend_meta_buffer_get_simple_tensor(t, j, /*mirrored_only =*/ false)) {
                                for (int k = 0; k < GGML_MAX_DIMS; ++k) {
                                    ne[k] = st->ne[k];
                                }
                                st_buf = st->buffer;
                            }
                        } else if (ggml_nelements(t) != 0) {
                            const ggml_backend_meta_split_state ss = llama_meta_device_get_split_state(t,
                                    const_cast<llama_meta_device_get_split_state_userdata *>(&model.get_split_state_ud));
                            if (ss.axis >= 0 && ss.axis < GGML_MAX_DIMS) {
                                int64_t n = 0;
                                for (size_t s = 0; s < ss.n_segments; ++s) {
                                    n += ss.ne[s * n_sub + j] * ss.nr[s];
                                }
                                ne[ss.axis] = n;
                            } else if (ss.axis == GGML_BACKEND_SPLIT_AXIS_NONE && ss.ne[j] == 0) {
                                for (int k = 0; k < GGML_MAX_DIMS; ++k) {
                                    ne[k] = 0;
                                }
                            }
                        }
                        ggml_tensor * tj = ggml_new_tensor(sctx.get(), t->type, GGML_MAX_DIMS, ne);
                        tj->op = t->op;
                        tj->buffer = st_buf; // live buffer handle lets shared_bytes read actual allocated stage/stage2 bytes
                        memcpy(tj->op_params, t->op_params, sizeof(t->op_params));
                        ggml_set_name(tj, t->name);
                    }
                    const size_t slice_bytes = ggml_backend_alloc_ctx_tensors_from_buft_size(sctx.get(), sbuft);
                    if (llama_buft_is_split_body(sbuft)) {
                        auto * device_bytes = reinterpret_cast<bytes_fn>(ggml_backend_reg_get_proc_address(
                            ggml_backend_dev_backend_reg(sdev), "ggml_backend_cuda_qsa_resident_device_bytes"));
                        GGML_ASSERT(device_bytes);
                        size_t card_j = 0;
                        if (ctxs_bufs.no_alloc) {
                            auto it = dryrun_stage_bytes.find({ ctx.get(), sbuft });
                            if (it != dryrun_stage_bytes.end()) {
                                card_j = it->second;
                            }
                        } else {
                            auto * shared_bytes = reinterpret_cast<shared_bytes_fn>(ggml_backend_reg_get_proc_address(
                                ggml_backend_dev_backend_reg(sdev), "ggml_backend_cuda_qsa_resident_shared_bytes"));
                            GGML_ASSERT(shared_bytes);
                            card_j = shared_bytes(sbuft, sctx.get());
                        }
                        for (auto * tj = ggml_get_first_tensor(sctx.get()); tj; tj = ggml_get_next_tensor(sctx.get(), tj)) {
                            if (ggml_nelements(tj) != 0) {
                                card_j += device_bytes(sbuft, tj);
                            }
                        }
                        max_card_bytes = std::max(max_card_bytes, card_j);
                        total_host_bytes += slice_bytes;
                    } else {
                        max_card_bytes = std::max(max_card_bytes, slice_bytes);
                    }
                }
                ret[ggml_backend_dev_buffer_type(dev)] += max_card_bytes;
                ret[ggml_backend_cpu_buffer_type()]    += total_host_bytes;
            } else {
                auto * device_bytes = reinterpret_cast<bytes_fn>(ggml_backend_reg_get_proc_address(
                    ggml_backend_dev_backend_reg(dev), "ggml_backend_cuda_qsa_resident_device_bytes"));
                GGML_ASSERT(device_bytes);
                if (ctxs_bufs.no_alloc) {
                    auto it = dryrun_stage_bytes.find({ ctx.get(), buft });
                    if (it != dryrun_stage_bytes.end()) {
                        ret[ggml_backend_dev_buffer_type(dev)] += it->second;
                    }
                } else {
                    auto * shared_bytes = reinterpret_cast<shared_bytes_fn>(ggml_backend_reg_get_proc_address(
                        ggml_backend_dev_backend_reg(dev), "ggml_backend_cuda_qsa_resident_shared_bytes"));
                    GGML_ASSERT(shared_bytes);
                    ret[ggml_backend_dev_buffer_type(dev)] += shared_bytes(buft, ctx.get());
                }
                ret[ggml_backend_cpu_buffer_type()] += ctxs_bufs.no_alloc ?
                    ggml_backend_alloc_ctx_tensors_from_buft_size(ctx.get(), buft) : ggml_backend_buffer_get_size(buf.get());
                for (auto * t = ggml_get_first_tensor(ctx.get()); t; t = ggml_get_next_tensor(ctx.get(), t)) {
                    if (!t->view_src) ret[ggml_backend_dev_buffer_type(dev)] += device_bytes(buft, t);
                }
            }
        } else if (llama_buft_is_meta_host(buft)) {
            // Host-backed Meta buffer (e.g. Meta(CUDA0_QSA_Raw_Host, CUDA1_QSA_Raw_Host)): consumes 0 VRAM,
            // only pinned host RAM across its simple devices.
            const size_t n_sub = ggml_backend_meta_buft_n_bufts(buft);
            const size_t slice_bytes = ctxs_bufs.no_alloc
                ? ggml_backend_alloc_ctx_tensors_from_buft_size(ctx.get(), buft)
                : ggml_backend_buffer_get_size(buf.get());
            ret[ggml_backend_cpu_buffer_type()] += n_sub * slice_bytes;
        } else if (ctxs_bufs.no_alloc) {
            GGML_ASSERT(ggml_backend_buffer_get_base(buf.get()) == nullptr);
            // fork (ELASTICMEM): in no_alloc mode (fit), count the paged shared elastic record pool at its boot share
            const char * bname = ggml_backend_buft_name(buft);
            if (sj_kvarn.elastic_mu_owner && sj_kvarn_paged && sj_kvarn_shared_pool && sj_kvarn_n_groups > 0 && bname != nullptr && strstr(bname, "_Elastic") != nullptr) {
                ret[buft] += elastic_boot_mapped_estimate(ctx.get(), buft);
            } else {
                ret[buft] += ggml_backend_alloc_ctx_tensors_from_buft_size(ctx.get(), buft);
            }
        } else {
            // GGML_ASSERT(ggml_backend_buffer_get_base(buf.get()) != nullptr); // multi_buffer does not have a defined base
            ret[buft] += ggml_backend_buffer_get_size(buf.get());
        }
    }

    // upstream fb5997274: the attention rotation constants live in their own buffers
    for (const auto & [buft, size] : attn_rot_bufs.memory_breakdown()) {
        ret[buft] += size;
    }

    if (ctxs_bufs.no_alloc) {
        for (const auto & [buft, extra] : vmm_pool_no_alloc_pad) {
            ret[buft] += extra;
        }
    }

    return ret;
}

std::map<ggml_backend_buffer_type_t, size_t> llama_kv_cache::kv_tier_unmapped_growth() const {
    auto live_unmapped_for = [&](ggml_backend_dev_t sdev, ggml_backend_buffer_type_t sbuft, ggml_backend_buffer_t target_buf) -> size_t {
        if (!sdev || !sbuft || !target_buf) {
            return 0;
        }
        using stats_fn_t = bool (*)(ggml_backend_buffer_t, llama_kv_tier_stats *);
        using est_fn_t   = bool (*)(ggml_backend_buffer_t, uint32_t, uint32_t, uint32_t, llama_kv_tier_budget_est *);
        auto * reg = ggml_backend_dev_backend_reg(sdev);
        auto * stats_fn = reinterpret_cast<stats_fn_t>(
                ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_kv_tier_get_stats"));
        llama_kv_tier_stats ks{};
        if (!stats_fn || !stats_fn(target_buf, &ks) || ks.stage != LLAMA_KV_TIER_STAGE1_FULL_VRAM) {
            return 0;
        }
        const uint32_t full_g = kv_tier_full_groups_for(sbuft);
        auto * est_fn = reinterpret_cast<est_fn_t>(
                ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_kv_tier_estimate_bytes"));
        llama_kv_tier_budget_est est{};
        if (est_fn && est_fn(target_buf, 1u, 0u, full_g, &est)) {
            return est.vmm_growth_delta_bytes;
        }
        const size_t full_b = ks.vmm_reserved > 0 ? ks.vmm_reserved : ggml_backend_buffer_get_size(target_buf);
        return full_b > ks.vmm_mapped ? (full_b - ks.vmm_mapped) : 0;
    };
    std::map<ggml_backend_buffer_type_t, size_t> ret;
    for (const auto & [ctx, buf] : ctxs_bufs) {
        ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(buf.get());
        if (!llama_buft_is_kv_tier(buft)) {
            continue;
        }
        auto * dev = ggml_backend_buft_get_device(buft);
        auto * dev_buft = dev ? ggml_backend_dev_buffer_type(dev) : buft;
        const size_t n_sub = ggml_backend_meta_buft_n_bufts(buft);
        if (n_sub > 0) {
            size_t max_card_unmapped = 0;
            if (ctxs_bufs.no_alloc) {
                size_t n_nonview = 0;
                for (auto * t = ggml_get_first_tensor(ctx.get()); t; t = ggml_get_next_tensor(ctx.get(), t)) {
                    if (!t->view_src) { ++n_nonview; }
                }
                for (size_t j = 0; j < n_sub; ++j) {
                    ggml_backend_buffer_type_t sbuft = ggml_backend_meta_buft_simple_buft(buft, j);
                    if (!llama_buft_is_kv_tier_simple(sbuft)) {
                        continue;
                    }
                    ggml_init_params pp = { std::max<size_t>(1, n_nonview) * ggml_tensor_overhead(), nullptr, true };
                    ggml_context_ptr sctx { ggml_init(pp) };
                    for (auto * t = ggml_get_first_tensor(ctx.get()); t; t = ggml_get_next_tensor(ctx.get(), t)) {
                        if (t->view_src) { continue; }
                        int64_t ne[GGML_MAX_DIMS] = { t->ne[0], t->ne[1], t->ne[2], t->ne[3] };
                        if (ggml_nelements(t) != 0) {
                            const ggml_backend_meta_split_state ss = llama_meta_device_get_split_state(t,
                                    const_cast<llama_meta_device_get_split_state_userdata *>(&model.get_split_state_ud));
                            if (ss.axis >= 0 && ss.axis < GGML_MAX_DIMS) {
                                int64_t n = 0;
                                for (size_t s = 0; s < ss.n_segments; ++s) { n += ss.ne[s * n_sub + j] * ss.nr[s]; }
                                ne[ss.axis] = n;
                            } else if (ss.axis == GGML_BACKEND_SPLIT_AXIS_NONE && ss.ne[j] == 0) {
                                for (int k = 0; k < GGML_MAX_DIMS; ++k) { ne[k] = 0; }
                            }
                        }
                        ggml_tensor * tj = ggml_new_tensor(sctx.get(), t->type, GGML_MAX_DIMS, ne);
                        tj->op = t->op;
                        memcpy(tj->op_params, t->op_params, sizeof(t->op_params));
                        ggml_set_name(tj, t->name);
                    }
                    max_card_unmapped = std::max(max_card_unmapped, kv_tier_unmapped_growth_estimate(sctx.get(), sbuft));
                }
            } else {
                const ggml_tensor * first_t = nullptr;
                for (auto * t = ggml_get_first_tensor(ctx.get()); t; t = ggml_get_next_tensor(ctx.get(), t)) {
                    if (!t->view_src) { first_t = t; break; }
                }
                for (size_t j = 0; j < n_sub; ++j) {
                    ggml_backend_buffer_type_t sbuft = ggml_backend_meta_buft_simple_buft(buft, j);
                    ggml_backend_dev_t sdev = sbuft ? ggml_backend_buft_get_device(sbuft) : nullptr;
                    const ggml_tensor * st = first_t ? ggml_backend_meta_buffer_get_simple_tensor(first_t, j, /*mirrored_only =*/ false) : nullptr;
                    if (st && st->buffer && sdev && llama_buft_is_kv_tier_simple(sbuft)) {
                        max_card_unmapped = std::max(max_card_unmapped, live_unmapped_for(sdev, sbuft, st->buffer));
                    }
                }
            }
            if (max_card_unmapped > 0) {
                ret[dev_buft] += max_card_unmapped;
            }
        } else if (ctxs_bufs.no_alloc) {
            const size_t unmapped = kv_tier_unmapped_growth_estimate(ctx.get(), buft);
            if (unmapped > 0) {
                ret[dev_buft] += unmapped;
            }
        } else {
            const size_t unmapped = live_unmapped_for(dev, buft, buf.get());
            if (unmapped > 0) {
                ret[dev_buft] += unmapped;
            }
        }
    }
    return ret;
}

bool llama_kv_cache::kv_tier_ub_headroom(
        ggml_backend_dev_t dev,
        uint32_t pending_tokens,
        const uint32_t * seq_pending,
        size_t n_seq_pending,
        size_t * full_stage1_out,
        size_t * min_headroom_out,
        bool   * stage1_active_out) const {
    if (full_stage1_out)   { *full_stage1_out   = 0; }
    if (min_headroom_out)  { *min_headroom_out  = 0; }
    if (stage1_active_out) { *stage1_active_out = false; }
    if (!kv_tier.active() || !dev) {
        return false;
    }
    // Split-independent upper bound on sealed groups across this batch (valid for every ubatch partition:
    // split_simple, split_equal, allow_seq_gap, n_keep_tail, rsplit, ragged verify, and split_pos_grid).
    uint32_t sealed_g = 0;
    uint32_t need_g   = 0;
    uint32_t delta_g  = 0;
    if (sj_kvarn.enabled() && sj_kvarn.group > 0) {
        const uint32_t n_strm = uint32_t(sj_kvarn_st.size());
        std::vector<uint32_t> stream_n(n_strm, 0u);
        for (uint32_t s = 0; s < n_strm; ++s) {
            stream_n[s] = sj_kvarn_st[s].N;
        }
        const std::vector<uint32_t> stream_pend = llama_kv_tier_stream_pending_tokens(
                n_strm, seq_to_stream, stream_n, pending_tokens, seq_pending, n_seq_pending);
        for (uint32_t s = 0; s < n_strm; ++s) {
            const auto & st = sj_kvarn_st[s];
            const uint32_t cur_g = st.B > sj_kvarn.sink ? (st.B - sj_kvarn.sink) / sj_kvarn.group : 0u;
            const uint32_t max_B = llama_kv_tier_max_seal_B(
                    st.B, st.draining, st.N, stream_pend[s],
                    sj_kvarn.sink, sj_kvarn.tail, sj_kvarn.tail_max,
                    sj_kvarn.group, sj_kvarn_split_grid);
            const uint32_t proj_B = std::max(st.B_pending, max_B);
            const uint32_t proj_g = proj_B > sj_kvarn.sink ? (proj_B - sj_kvarn.sink) / sj_kvarn.group : cur_g;
            if (sj_kvarn_paged) {
                if (proj_g > cur_g) {
                    delta_g += (proj_g - cur_g);
                }
            } else {
                sealed_g = std::max(sealed_g, cur_g);
                need_g   = std::max(need_g, proj_g);
            }
        }
        if (sj_kvarn_paged) {
            uint32_t hw = 0;
            for (const auto & st : sj_kvarn_st) {
                for (int32_t r : st.table) {
                    if (r >= 0) {
                        hw = std::max(hw, uint32_t(r) + 1u);
                    }
                }
            }
            uint32_t ceil_groups = 0;
            for (const auto & ent : kv_tier.get_entries()) {
                if (ent.hot_ceiling_cells > 0 && ent.spec.record_cells > 0) {
                    const uint32_t cg = uint32_t(std::min<int64_t>(
                            sj_kvarn_n_groups, ent.hot_ceiling_cells / int64_t(ent.spec.record_cells)));
                    ceil_groups = (ceil_groups == 0) ? cg : std::min(ceil_groups, cg);
                }
            }
            llama_kv_tier_project_paged_groups_batch(
                    hw, sj_kvarn_free, delta_g, ceil_groups, sealed_g, need_g);
        }
    }
    need_g = std::min(need_g, sj_kvarn_n_groups);

    const auto & lc = llama_lsa_cfg();
    const int64_t sinks    = int64_t(sj_kvarn.sink);
    const int64_t tail_win = int64_t(std::max(sj_kvarn.tail, sj_kvarn.tail_max));
    const int64_t lsa_win  = (lc.mode != llama_lsa_config::OFF) ? lc.window : 0;
    const size_t n_meta = ggml_backend_meta_dev_n_devs(dev);
    if (n_meta > 0) {
        bool any = false;
        bool any_s1 = false;
        size_t max_full = 0;
        size_t max_min  = 0;
        for (size_t j = 0; j < n_meta; ++j) {
            ggml_backend_dev_t sdev = ggml_backend_meta_dev_simple_dev(dev, j);
            size_t f = 0, m = 0;
            bool s1 = false;
            if (kv_tier.ub_headroom_bytes(sdev, sinks, tail_win, lsa_win, sealed_g, need_g, &f, &m, &s1)) {
                any      = true;
                any_s1   = any_s1 || s1;
                max_full = std::max(max_full, f);
                max_min  = std::max(max_min, m);
            }
        }
        if (full_stage1_out)   { *full_stage1_out   = max_full; }
        if (min_headroom_out)  { *min_headroom_out  = max_min; }
        if (stage1_active_out) { *stage1_active_out = any_s1; }
        return any;
    }
    return kv_tier.ub_headroom_bytes(dev, sinks, tail_win, lsa_win, sealed_g, need_g, full_stage1_out, min_headroom_out, stage1_active_out);
}

bool llama_kv_cache::has_kv_stream_targets() const {
    return kv_stream_runtime.runtime != nullptr;
}

std::vector<llama_kv_stream_target> llama_kv_cache::get_kv_stream_targets() const {
    if (kv_stream_runtime.runtime == nullptr) {
        return {};
    }
    return { { const_cast<llama_kv_cache *>(this) } };
}

bool llama_nc_seq_group_on(const llama_model & model) {
    static const int env = [] {
        const char * e = std::getenv("LLAMA_NC_SEQ_GROUP");
        return (e == nullptr || *e == '\0') ? -1 : (std::atoi(e) != 0 ? 1 : 0);
    }();
    // the multi-card partition of split_equal / split_simple has no grouped counterpart: keep split_seq there
    const bool on = env != 0 && model.arch == LLM_ARCH_DFLASH && !llama_hydra_active(model);
    static std::atomic<bool> logged[2] = { false, false }; // once per state, so an "off" context does not hide the "ON"
    if (!logged[on ? 1 : 0].exchange(true)) {
        LLAMA_LOG_INFO("%s: [NCGROUP] non-causal whole-sequence grouping %s (arch %s, LLAMA_NC_SEQ_GROUP=%d)\n", __func__,
                on ? "ON" : "off", llm_arch_name(model.arch), env);
    }
    return on;
}

llama_memory_context_ptr llama_kv_cache::init_batch(
            llama_batch_allocr & balloc,
            uint32_t n_ubatch,
            bool embd_all) {
    g_kv_host_us.begin(balloc.get_n_tokens());
    do {
        balloc.split_reset();
        balloc.set_split_pos_grid(sj_kvarn_split_grid); // [#197] full grid mode only

        const bool allow_seq_gap = is_sj_kvarn_nonseq_ok() &&
                (llama_hydra_active(model) || (llama_slot_gap_enabled() && model.devices.size() <= 1));
        std::vector<uint32_t> tree_seq_n;
        const llama_batch_allocr::seq_compat_fn tree_compat = (n_stream > 1 && !embd_all)
                ? tree1seq_mix_compat(balloc, n_ubatch, tree_seq_n)
                : nullptr;
        const uint32_t tree_cols_max = (n_stream > 1 && !embd_all) ? tree1seq_armed_cols() : 0u;
        const uint32_t tree_keep_tail = (tree_cols_max > 0 && tree_cols_max < n_ubatch) ? tree_cols_max : 0u;
        std::vector<llama_ubatch> ubatches;
        while (true) {
            auto ubatch = n_stream == 1 ? balloc.split_simple(n_ubatch)
                    : embd_all ? (llama_nc_seq_group_on(model) ? balloc.split_seq_group(n_ubatch) : balloc.split_seq(n_ubatch))
                    : balloc.split_equal(n_ubatch, true, tree_keep_tail, tree_compat, nullptr, 0, nullptr, allow_seq_gap);

            if (ubatch.n_tokens == 0) {
                break;
            }

            ubatches.push_back(std::move(ubatch)); // NOLINT
        }

        if (balloc.get_n_used() < balloc.get_n_tokens()) {
            // failed to find a suitable split
            break;
        }

        g_kv_host_us.add(g_kv_host_us.split);
        // fork (WIN0LOAN): a movable draft window takes the largest value its cells hold with this batch placed
        if (dwin_on()) {
            std::vector<uint32_t> n_new(n_seq_max, 0);
            for (const auto & ub : ubatches) {
                for (uint32_t i = 0; i < ub.n_tokens; ++i) {
                    for (int32_t j = 0; j < ub.n_seq_id[i]; ++j) {
                        const llama_seq_id s = ub.seq_id[i][j];
                        if (s >= 0 && (uint32_t) s < n_seq_max) {
                            n_new[s]++;
                        }
                    }
                }
            }
            dwin_apply(n_new, "batch");
        }
        auto sinfos = prepare(ubatches);
        if (sinfos.empty()) {
            break;
        }
        tree1seq_plan(ubatches, sinfos); // TREE1SEQ: no-op unless llama_tree1seq_set armed a tree

        const size_t n_ub_diag = ubatches.size();
        auto ctx_ret = std::make_unique<llama_kv_cache_context>(
                this, std::move(sinfos), std::move(ubatches));
        g_kv_host_us.add(g_kv_host_us.ctor);
        if (g_kv_host_us.on) {
            LLAMA_LOG_WARN("kv init_batch host ms (%u rows, %zu ubatches, %u cells, used %u): split %.2f find %.2f cp %.2f apply %.2f restore %.2f ctor %.2f\n",
                    balloc.get_n_tokens(), n_ub_diag, get_size(), v_cells.empty() ? 0u : v_cells[0].get_used(),
                    g_kv_host_us.split, g_kv_host_us.find, g_kv_host_us.cp, g_kv_host_us.apply, g_kv_host_us.restore, g_kv_host_us.ctor);
        }
        return ctx_ret;
    } while (false);

    return std::make_unique<llama_kv_cache_context>(LLAMA_MEMORY_STATUS_FAILED_PREPARE);
}

llama_memory_context_ptr llama_kv_cache::init_full() {
    return std::make_unique<llama_kv_cache_context>(this);
}

llama_memory_context_ptr llama_kv_cache::init_full_single_seq() {
    return std::make_unique<llama_kv_cache_context>(this, true);
}

llama_memory_context_ptr llama_kv_cache::init_update(llama_context * lctx, bool optimize) {
    GGML_UNUSED(optimize);

    bool do_shift = get_has_shift();
    if (do_shift || !sc_info.empty()) {
        scratch_cancel();
    }

    return std::make_unique<llama_kv_cache_context>(this, lctx, do_shift, std::move(sc_info));
}

// A window cache has room for the window and one ubatch. After a prompt in ubatches of 4096 rows the window of 1024 positions lies anywhere in 5120
// cells, and as every graph reads the cells up to the last used one, each decoded token read five windows. So batches of a few rows take the lowest
// cells that no position of the window needs; the cells behind it become empty, and the graphs of decode read little more than the window.
// The margin keeps the positions a rollback of drafted tokens needs. LLAMA_SWA_LOW_CELLS=<margin> (240 is enough for drafts) turns it on.
// Off by default: a request that changes the last turn finds the window in front of it gone and starts from a checkpoint far back (Gemma 4 31B,
// 8,000 tokens of raw text: 3,945 tokens read again instead of 331).
// Larger batches put their last 256 tokens into the lowest free cells, the 256 before them into the next, and so on: the window ends up in the first
// 1024 or 2048 cells, and the first small batch empties all cells behind it.
static uint32_t llama_kv_swa_low_margin() {
    static const uint32_t margin = [] {
        const char * e = getenv("LLAMA_SWA_LOW_CELLS");
        return e && *e ? (uint32_t) std::max(0, atoi(e)) : 0u;
    }();
    return margin;
}

llama_kv_cache::slot_info_vec_t llama_kv_cache::prepare(const std::vector<llama_ubatch> & ubatches, drafts mode) {
    llama_kv_cache::slot_info_vec_t res;

    // Drafts of one sequence in front of a prompt of another, in one stream: placed, they move the sequence's newest position ahead, and a later ubatch
    // took cells that lie outside the window counted from there. With the drafts rejected, the next token missed them. A batch of one ubatch cannot do that
    swa_certain.clear();
    swa_no_room = 0;
    uint32_t n_drafts = 0;
    if (mode != drafts::ignore && ubatches.size() > 1 && swa_type != LLAMA_SWA_TYPE_NONE && n_swa > 0 && n_stream < n_seq_max) {
        std::vector<int32_t> n_out(seq_to_stream.size(), 0);
        swa_certain.assign(seq_to_stream.size(), -1);
        for (const auto & ubatch : ubatches) {
            for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
                for (int32_t s = 0; ubatch.output[i] && s < ubatch.n_seq_id[i]; ++s) {
                    const llama_seq_id id = ubatch.seq_id[i][s];
                    swa_certain[id] = n_out[id]++ == 0 ? ubatch.pos[i] : std::min(swa_certain[id], ubatch.pos[i]);
                }
            }
        }
        for (size_t s = 0; s < n_out.size(); ++s) {
            if (n_out[s] < 2) {
                swa_certain[s] = -1;
            } else {
                n_drafts += n_out[s] - 1;
            }
        }
        if (n_drafts == 0) {
            swa_certain.clear();
        }
    }
    bool no_slot = false;

    struct state_t {
        slot_info sinfo; // slot info for the ubatch

        std::vector<uint32_t> v_heads_old; // old positions of the heads, before placing the ubatch

        std::vector<llama_kv_cells> v_cells; // copy of the old cells, before placing the ubatch

        // INKKV shared SWA staging: the cells saved per stream when they are more than sinfo.idxs (else empty)
        std::vector<std::vector<uint32_t>> idxs_saved;
    };

    // A ubatch that takes cells behind the window also purges the older positions of their owners, wherever these sit (apply_ubatch). The dry run has to
    // put those cells back as well (llama-kv-dryrun.h): with several sequences in one stream, an earlier ubatch of the same batch still has them in its
    // window and would run without them. LLAMA_INKKV_SWA_DRYRUN_KEEP=0 = only the cells the ubatch writes (for tests)
    static const bool dryrun_keep_env = [] {
        const char * e = getenv("LLAMA_INKKV_SWA_DRYRUN_KEEP");
        return !(e && *e && atoi(e) == 0);
    }();
    const bool dryrun_keep = (first_fit || swa_dryrun_keep || swa_type != LLAMA_SWA_TYPE_NONE) && dryrun_keep_env;

    // remember the old state of the cells so we can restore it in the end
    std::vector<state_t> states;

    // SJ-KVaRN: apply_ubatch advances the sealed-end bookkeeping; the dry run below must not keep it
    struct sj_kvarn_saved { uint32_t B, B_prev, N, B_pending, ring_lo; bool draining; };
    std::vector<sj_kvarn_saved> sj_kvarn_old;
    for (const auto & st : sj_kvarn_st) {
        sj_kvarn_old.push_back({ st.B, st.B_prev, st.N, st.B_pending, st.ring_lo, st.draining });
    }
    // paged pool: records the dry run has handed out (maintenance allocates them for real)
    int64_t sj_kvarn_free_left = (int64_t) sj_kvarn_free.size();
    // fork (ELASTICMEM): track mapped free records (< elastic_n_groups) and per-stream group deltas so an unmappable
    // growth stops only the chosen requester slot.
    elastic_oom_seq_id = -1;
    elastic_oom_seq_deltas.clear();
    kv_tier.clear_last_reject();
    int64_t elastic_mapped_free = 0;
    std::vector<int32_t> elastic_strm_delta;
    if (sj_kvarn_paged && elastic_buf != nullptr) {
        auto it = std::upper_bound(sj_kvarn_free.begin(), sj_kvarn_free.end(), (int32_t) elastic_n_groups,
                [](int32_t a, int32_t b) { return a > b; });
        elastic_mapped_free = (int64_t) (sj_kvarn_free.end() - it);
        elastic_strm_delta.assign(sj_kvarn_st.size(), 0);
    }
    int64_t elastic_mapped_free_left = elastic_mapped_free;

    if (sj_kvarn.enabled() && !tree1.empty()) {
        for (auto & [seq, t] : tree1) {
            if (t.armed && t.batch_checked && seq >= 0 && (size_t) seq < seq_to_stream.size()) {
                const uint32_t strm = seq_to_stream[seq];
                t.prep_cell0 = v_cells[strm].used_max_p1() + t.batch_n_pre;
            }
        }
    }

    bool success = true;
    in_prepare = true;

    // a small batch purges what its last ubatch pushes out of the window before the first one runs: few enough tokens in all stay inside the margin
    uint32_t n_tokens_all = 0;
    for (const auto & ubatch : ubatches) {
        n_tokens_all += ubatch.n_tokens;
    }
    const bool swa_place = swa_type == LLAMA_SWA_TYPE_STANDARD && n_swa > 0 && n_swa_sink == 0 && !swa_full && !first_fit && !swa_dryrun_keep && !other && tree1.empty() &&
        llama_kv_swa_low_margin() > 0 && !ubatches.empty() && !ubatches[0].is_pos_2d();
    swa_low     = swa_place && n_tokens_all <= std::min(128u, llama_kv_swa_low_margin()/2);
    swa_reverse = swa_place && !swa_low;
    if (swa_low) {
        static std::atomic<bool> logged { false };
        if (!logged.exchange(true)) {
            LLAMA_LOG_WARN("[SWA_LOW] decode keeps the window of %u positions in the lowest cells of %u; LLAMA_SWA_LOW_CELLS=0 turns it off\n", n_swa, get_size());
        }
    }

    for (const auto & ubatch : ubatches) {
        // only find a suitable slot for the ubatch. don't modify the cells yet
        g_kv_host_us.add(g_kv_host_us.apply);
        const auto sinfo_new = find_slot(ubatch, false);
        g_kv_host_us.add(g_kv_host_us.find);
        if (sinfo_new.empty()) {
            success = false;
            no_slot = true;
            break;
        }

        // remember the position that we found
        res.push_back(sinfo_new);

        // store the old state of the cells in the recovery stack
        {
            state_t state = { sinfo_new, v_heads, {}, {} };

            for (uint32_t s = 0; s < sinfo_new.n_stream(); ++s) {
                auto & cells = v_cells[sinfo_new.strm[s]];

                if (dryrun_keep) {
                    std::vector<uint32_t> extra;
                    llama_kv_cells_purge_extra(cells, sinfo_new.idxs[s], (llama_pos) n_swa_sink, extra);
                    std::vector<uint32_t> all = sinfo_new.idxs[s];
                    all.insert(all.end(), extra.begin(), extra.end());
                    state.v_cells.push_back(cells.cp(all));
                    state.idxs_saved.push_back(std::move(all));
                    continue;
                }

                state.v_cells.push_back(cells.cp(sinfo_new.idxs[s]));
            }

            states.push_back(std::move(state));
        }
        g_kv_host_us.add(g_kv_host_us.cp);

        // now emplace the ubatch
        apply_ubatch(sinfo_new, ubatch);
        for (size_t si = 0; si < sj_kvarn_st.size(); ++si) {
            auto & st = sj_kvarn_st[si];
            if (sj_kvarn_paged) {
                const int64_t delta = (int64_t) ((st.B_pending - st.B)/sj_kvarn.group);
                sj_kvarn_free_left -= delta;
                if (elastic_buf != nullptr && delta > 0) {
                    elastic_mapped_free_left -= delta;
                    elastic_strm_delta[si] += (int32_t) delta;
                }
            }
            st.B = st.B_pending; // dry-run future ubatches after simulated maintenance
        }
        if (sj_kvarn_paged && sj_kvarn_free_left < 0) {
            LLAMA_LOG_WARN("%s: SJ-KVaRN cache: the shared record pool is full (%u groups/head)\n", __func__, sj_kvarn_n_groups);
            success = false;
            break;
        }
    }
    const bool swa_purge = swa_low;
    in_prepare  = false;
    swa_low     = false;
    swa_reverse = false;

    // fork (ELASTICMEM): verify every record this batch will pop is mapped (outside graph capture); on OOM fail only
    // the chosen requester seq (server refines victim using --slot-ctx reservations and request age via oom_seq_delta).
    if (success && sj_kvarn_paged && elastic_buf != nullptr && elastic_mapped_free_left < 0) {
        const size_t need_total = (size_t) (elastic_mapped_free - elastic_mapped_free_left);
        const uint32_t target_g = (uint32_t) sj_kvarn_free[sj_kvarn_free.size() - need_total] + 1;
        const bool ok = target_g <= elastic_n_groups || (target_g < elastic_failed_g_call && elastic_try_map_groups(target_g, need_total));
        if (!ok) {
            const uint32_t failed_g = need_total <= sj_kvarn_free.size()
                    ? (uint32_t) sj_kvarn_free[sj_kvarn_free.size() - need_total] + 1 : target_g;
            elastic_set_map_failed(failed_g);
            elastic_oom_seq_deltas.assign(seq_to_stream.size(), 0);
            const uint32_t share_g = n_stream > 0 ? elastic_n_groups / n_stream : elastic_n_groups;
            int64_t best_over = -1;
            llama_seq_id best_seq = -1;
            for (size_t s = 0; s < seq_to_stream.size(); ++s) {
                const uint32_t si = seq_to_stream[s];
                if (si >= elastic_strm_delta.size() || elastic_strm_delta[si] <= 0) { continue; }
                elastic_oom_seq_deltas[s] = elastic_strm_delta[si];
                const uint32_t cur_g   = sj_kvarn_old[si].B > sj_kvarn.sink ? (sj_kvarn_old[si].B - sj_kvarn.sink) / sj_kvarn.group : 0;
                const uint32_t after_g = cur_g + (uint32_t) elastic_strm_delta[si];
                const int64_t  over    = after_g > share_g ? (int64_t) (after_g - share_g) : 0;
                if (best_seq < 0 || over > best_over || (over == best_over && (llama_seq_id) s > best_seq)) {
                    best_over = over;
                    best_seq  = (llama_seq_id) s;
                }
            }
            elastic_oom_seq_id = best_seq;
            success = false;
        }
    }

    // B2 + B3: Compute exact projected physical group demand from the dry-run BEFORE restoring state,
    // then restore v_cells / v_heads / sj_kvarn_st FIRST so kv_tier_evaluate_live() sees the TRUE
    // currently sealed record count (never fake post-dry-run sealed records that would trigger
    // premature cutover or D2H-evacuate unsealed VMM garbage into host_cpu!).
    uint32_t kv_tier_target_g  = 0;
    uint32_t kv_tier_extra_pop = 0;
    const bool kv_tier_check = success && kv_tier.active() && sj_kvarn.enabled();
    if (kv_tier_check) {
        if (sj_kvarn_paged) {
            const int64_t total_pop = (int64_t) sj_kvarn_free.size() - sj_kvarn_free_left;
            if (total_pop > 0) {
                kv_tier_extra_pop = (uint32_t) total_pop;
            }
            if (total_pop > 0 && (size_t) total_pop <= sj_kvarn_free.size()) {
                kv_tier_target_g = (uint32_t) sj_kvarn_free[sj_kvarn_free.size() - (size_t) total_pop] + 1u;
            }
            for (const auto & st : sj_kvarn_st) {
                for (int32_t r : st.table) {
                    if (r >= 0) {
                        kv_tier_target_g = std::max(kv_tier_target_g, uint32_t(r) + 1u);
                    }
                }
            }
        } else {
            for (const auto & st : sj_kvarn_st) {
                if (st.B_pending > sj_kvarn.sink) {
                    kv_tier_target_g = std::max(kv_tier_target_g, (st.B_pending - sj_kvarn.sink) / sj_kvarn.group);
                }
            }
        }
    }

    GGML_ASSERT(!states.empty() || !success);
    g_kv_host_us.add(g_kv_host_us.apply);

    // iterate backwards and restore the cells to their original state
    for (auto it = states.rbegin(); it != states.rend(); ++it) {
        const auto & sinfo = it->sinfo;

        for (uint32_t s = 0; s < sinfo.n_stream(); ++s) {
            auto & cells = v_cells[sinfo.strm[s]];
            auto & head  = v_heads[sinfo.strm[s]];

            cells.set(it->idxs_saved.empty() ? sinfo.idxs[s] : it->idxs_saved[s], it->v_cells[s]);
            head = it->v_heads_old[sinfo.strm[s]];
        }
    }

    g_kv_host_us.add(g_kv_host_us.restore);
    for (size_t i = 0; i < sj_kvarn_st.size(); ++i) {
        auto & st = sj_kvarn_st[i];
        const auto & o = sj_kvarn_old[i];
        st.B = o.B; st.B_prev = o.B_prev; st.N = o.N; st.B_pending = o.B_pending; st.ring_lo = o.ring_lo; st.draining = o.draining;
    }

    if (kv_tier_check) {
        const bool ok_tier = sj_kvarn_paged
                ? kv_tier_evaluate_live(0u, /*exact_demand=*/true, kv_tier_extra_pop)
                : kv_tier_evaluate_live(kv_tier_target_g);
        if (!ok_tier) {
            LLAMA_LOG_ERROR("%s: [KV-TIER] unable to secure physical backing for %u groups; rejecting batch\n",
                    __func__, kv_tier_target_g);
            success = false;
        }
    }

    swa_certain.clear();
    if (!success) {
        swa_no_room = no_slot ? n_drafts : 0;
        if (swa_no_room > 0 && mode == drafts::hold_if_room) { // a rejected draft may cost cells of the window
            static std::atomic<uint64_t> n_times { 0 };
            if (const uint64_t n = ++n_times; (n & (n - 1)) == 0) { // the 1st, 2nd, 4th, 8th, .. time
                LLAMA_LOG_WARN("%s: no room to keep the window in front of the drafts of a batch in %u cells (batch %llu of this kind)\n", __func__, get_size(),
                        (unsigned long long) n);
            }
            return prepare(ubatches, drafts::ignore);
        }
        return {};
    }

    if (swa_purge) { // the batch has its cells: empty those that no position from here on reads, see llama_kv_swa_low_margin
        std::vector<llama_pos> rm(seq_to_stream.size(), -1);
        for (const auto & ubatch : ubatches) {
            for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
                const llama_pos last = ubatch.pos[i] - (llama_pos) (n_swa + llama_kv_swa_low_margin() + n_tokens_all);
                for (int32_t s = 0; s < ubatch.n_seq_id[i]; ++s) {
                    rm[ubatch.seq_id[i][s]] = std::max(rm[ubatch.seq_id[i][s]], last);
                }
            }
        }
        for (size_t s = 0; s < rm.size(); ++s) {
            const llama_pos first = v_cells[seq_to_stream[s]].seq_pos_min((llama_seq_id) s);
            if (first >= 0 && first <= rm[s]) {
                seq_rm((llama_seq_id) s, first, rm[s] + 1);
            }
        }
    }

    return res;
}

// a sequence with several output rows: drafts behind its last token
bool llama_kv_draft_split::has_drafts(const llama_batch & batch) {
    std::vector<bool> seen;
    for (int32_t i = 0; batch.logits && i < batch.n_tokens; ++i) {
        for (int32_t k = 0; batch.logits[i] && k < batch.n_seq_id[i]; ++k) {
            const size_t s = (size_t) batch.seq_id[i][k];
            if (s >= seen.size()) {
                seen.resize(s + 1, false);
            }
            if (seen[s]) {
                return true;
            }
            seen[s] = true;
        }
    }
    return false;
}

void llama_kv_draft_split::log(uint32_t n_rows, uint32_t n_ub, uint32_t n_ubatch, bool fits) {
    LLAMA_LOG_DEBUG("%s: %u drafts beside prompts in a full window cache: ubatches of %u instead of %u rows%s\n", __func__, n_rows, n_ub, n_ubatch,
            fits ? "" : " do not fit either");
}

bool llama_kv_cache::update(llama_context * lctx, bool do_shift, const stream_copy_info & sc_info, bool * ok_out) {
    if (ok_out != nullptr) {
        *ok_out = true;
    }
    // TODO: refactor [TAG_KV_CACHE_SHARE_CELLS]
    if (other) {
        return true;
    }

    if (!sc_info.empty() || do_shift) {
        shared_mirror_mark_all();
        // K changes outside the graph: LSA index cache rebuilds on the next graph. LLAMA_LSA_MULTI=1 (stream = sequence):
        // only the shifted streams and the copy destinations, so one user's shift leaves the others' LSA on
        if (llama_lsa_cfg().multi && n_stream > 1) {
            for (uint32_t s = 0; s < n_stream; ++s) {
                const bool hit = (do_shift && v_cells[s].get_has_shift()) ||
                        std::find(sc_info.sdst.begin(), sc_info.sdst.end(), s) != sc_info.sdst.end();
                if (hit && llama_lsa_stream_of((int32_t) s) >= 0) {
                    lsa_idx_invalidate(do_shift ? "K shift" : "stream copy", (int32_t) s);
                }
            }
        } else {
            lsa_idx_invalidate(do_shift ? "K shift" : "stream copy");
        }
    }

    bool updated = false;

    auto * sched = lctx->get_sched();

    if (!sc_info.empty()) {
        assert(n_stream > 1 && "stream copy should never happen with a single stream");

        llama_synchronize(lctx);

        const size_t n_copy = sc_info.ssrc.size();

        for (size_t i = 0; i < n_copy; ++i) {
            const auto ssrc = sc_info.ssrc[i];
            const auto sdst = sc_info.sdst[i];

            assert(ssrc < n_stream);
            assert(sdst < n_stream);

            LLAMA_LOG_DEBUG("%s: copying KV buffer: stream %d to stream %d\n", __func__, ssrc, sdst);

            assert(ssrc != sdst);

            auto restore_remaining_copies = [&](size_t from_idx) {
                stream_copy_info rem;
                for (size_t j = from_idx; j < n_copy; ++j) {
                    rem.ssrc.push_back(sc_info.ssrc[j]);
                    rem.sdst.push_back(sc_info.sdst[j]);
                    if (j < sc_info.n_cells.size()) {
                        rem.n_cells.push_back(sc_info.n_cells[j]);
                    }
                }
                restore_sc_info(rem);
            };
            if (vmm_pool_on()) {
                const uint32_t n_cells = (i < sc_info.n_cells.size())
                        ? sc_info.n_cells[i]
                        : v_cells[sdst].used_max_p1();
                if (n_cells > 0) {
                    if (!vmm_pool_ensure_stream_cells(ssrc, n_cells) || !vmm_pool_ensure_stream_cells(sdst, n_cells)) {
                        LLAMA_LOG_ERROR("%s: [VMMKVPOOL] out of VRAM copying stream %u -> %u (%u cells)\n", __func__, ssrc, sdst, n_cells);
                        restore_remaining_copies(i);
                        if (ok_out != nullptr) {
                            *ok_out = false;
                        }
                        return updated;
                    }
                    ggml_init_params cp = { 2 * vmm_slabs.size() * ggml_tensor_overhead(), nullptr, true };
                    ggml_context_ptr cctx(ggml_init(cp));
                    for (const auto & slab : vmm_slabs) {
                        const size_t copy_bytes = (size_t) std::min(n_cells, slab.kv_rows) * slab.cell_stride;
                        ggml_tensor * src_v = ggml_view_1d(cctx.get(), slab.slab_tensor, (int64_t) copy_bytes, (size_t) ssrc * slab.stream_stride);
                        ggml_tensor * dst_v = ggml_view_1d(cctx.get(), slab.slab_tensor, (int64_t) copy_bytes, (size_t) sdst * slab.stream_stride);
                        ggml_backend_view_init(src_v);
                        ggml_backend_view_init(dst_v);
                        ggml_backend_tensor_copy(src_v, dst_v);
                    }
                }
            }
            if (elastic_idx_on()) {
                const uint32_t n_cells = (i < sc_info.n_cells.size())
                        ? sc_info.n_cells[i]
                        : v_cells[sdst].used_max_p1();
                if (n_cells > 0) {
                    if (!elastic_idx_ensure_stream_cells(ssrc, n_cells) || !elastic_idx_ensure_stream_cells(sdst, n_cells)) {
                        LLAMA_LOG_ERROR("%s: [%s] out of VRAM copying stream %u -> %u (%u cells)\n", __func__,
                                elastic_plain_active ? "ELASTICKV" : "ELASTICKV-IDX", ssrc, sdst, n_cells);
                        restore_remaining_copies(i);
                        if (ok_out != nullptr) {
                            *ok_out = false;
                        }
                        return updated;
                    }
                    ggml_init_params cp = { 4 * layers.size() * ggml_tensor_overhead(), nullptr, true };
                    ggml_context_ptr cctx(ggml_init(cp));
                    for (uint32_t il = 0; il < layers.size(); ++il) {
                        const std::pair<ggml_tensor *, const std::vector<ggml_tensor *> *> pairs[2] = {
                            { layers[il].k, &layers[il].k_stream },
                            { layers[il].v, &layers[il].v_stream },
                        };
                        for (const auto & [base_t, streams_ptr] : pairs) {
                            auto * src = (*streams_ptr)[ssrc];
                            auto * dst = (*streams_ptr)[sdst];
                            if (!base_t || !src || !dst || !is_elastic_idx_buf(base_t->buffer)) {
                                continue;
                            }
                            const uint32_t n_copy = std::min<uint32_t>(n_cells, (uint32_t) src->ne[1]);
                            if (n_copy == 0) {
                                continue;
                            }
                            ggml_tensor * src_v = ggml_view_2d(cctx.get(), base_t, base_t->ne[0], n_copy, base_t->nb[1], (size_t) ssrc * base_t->nb[2]);
                            ggml_tensor * dst_v = ggml_view_2d(cctx.get(), base_t, base_t->ne[0], n_copy, base_t->nb[1], (size_t) sdst * base_t->nb[2]);
                            ggml_backend_view_init(src_v);
                            ggml_backend_view_init(dst_v);
                            ggml_backend_tensor_copy(src_v, dst_v);
                        }
                    }
                }
            }
            if (sj_lazy_on()) {
                if (!sj_lazy_ensure_stream(ssrc) || !sj_lazy_ensure_stream(sdst)) {
                    LLAMA_LOG_ERROR("%s: [SLOTLAZY] out of VRAM copying SJ-KVaRN staging stream %u -> %u\n", __func__, ssrc, sdst);
                    restore_remaining_copies(i);
                    if (ok_out != nullptr) {
                        *ok_out = false;
                    }
                    return updated;
                }
            }
            const bool trace_copy = kv_copy_trace_enabled();
            size_t payload_bytes = 0;
            size_t shared_bytes = 0;
            for (uint32_t il = 0; il < layers.size(); ++il) {
                const auto & layer = layers[il];
                for (const auto * streams : { &layer.k_stream, &layer.v_stream }) {
                    auto * src = (*streams)[ssrc];
                    auto * dst = (*streams)[sdst];
                    if (!src || vmm_pool_find_slab(src->view_src) != nullptr ||
                            (src->view_src != nullptr && is_elastic_idx_buf(src->view_src->buffer))) {
                        continue;
                    }
                    const size_t size = ggml_nbytes(src);
                    if (cow_alias && cow_page(dst->view_src->buffer)) {
                        auto * buf = dst->view_src->buffer;
                        const auto * base = (char *) ggml_backend_buffer_get_base(buf);
                        const size_t dst_offset = (char *) dst->data - base;
                        const size_t page = cow_page(buf);
                        const size_t span = page ? GGML_PAD(size, page) : size;
                        if (span <= src->view_src->nb[2] && cow_alias(buf, (char *) src->data - base, dst_offset, span)) {
                            shared_bytes += size;
                            cow_forked = true;
                            continue;
                        }
                        if (!cow_detach(buf, dst_offset, size)) {
                            LLAMA_LOG_ERROR("%s: unable to detach CUDA KV stream %u for copy\n", __func__, sdst);
                            restore_remaining_copies(i);
                            if (ok_out != nullptr) {
                                *ok_out = false;
                            }
                            return updated;
                        }
                    }
                    ggml_backend_tensor_copy(src, dst);
                    payload_bytes += size;
                }
            }
            if (trace_copy) {
                LLAMA_LOG_WARN("%s: KV stream copy %u -> %u: %zu payload bytes, %zu shared bytes\n",
                        __func__, ssrc, sdst, payload_bytes, shared_bytes);
            }
        }
        // Reclaim any copy source streams that were removed while their deferred copy was pending.
        (void) vmm_pool_sync(nullptr, /*allow_unmap=*/true);
        (void) sj_lazy_sync(nullptr, /*allow_unmap=*/true);
        if (elastic_plain_on()) {
            (void) elastic_idx_sync(nullptr, /*allow_unmap=*/true);
        }
    }

    if (do_shift) {
        if (!get_can_shift()) {
            GGML_ABORT("The current KV cache / model configuration does not support K-shift");
        }

        LLAMA_LOG_DEBUG("%s: applying K-shift\n", __func__);

        // apply K-shift if needed
        if (hparams.rope_type != LLAMA_ROPE_TYPE_NONE &&
                std::any_of(layers.begin(), layers.end(), [&](const auto & layer) {
                    return hparams.has_rope(layer.il);
                })) {
            ggml_backend_sched_reset(sched);

            auto * res = lctx->get_gf_res_reserve();

            res->reset();

            auto * gf = build_graph_shift(res, lctx);
            if (!ggml_backend_sched_alloc_graph(sched, gf)) {
                LLAMA_LOG_ERROR("%s: failed to allocate compute graph for K-shift\n", __func__);
                return updated;
            }

            res->set_inputs(nullptr);

            if (lctx->graph_compute(gf, false) != GGML_STATUS_SUCCESS) {
                LLAMA_LOG_ERROR("%s: failed to compute K-shift\n", __func__);
                return updated;
            }

            updated = true;
        }

        for (uint32_t s = 0; s < n_stream; ++s) {
            auto & cells = v_cells[s];

            cells.reset_shift();
        }
    }

    return updated;
}

// fork: keep M-RoPE embedding rows distinct from text tokens that share their PLE token ID.
static constexpr llama_token sj_kvarn_ple_embd_marker = LLAMA_TOKEN_NULL - 1;

// upstream #32309 kill switch: LLAMA_KV_SWA_SHARED_REUSE=0 keeps SWA cells shared by several sequences occupied (old behaviour)
bool llama_kv_swa_shared_reuse_enabled() {
    static const bool on = [] {
        const char * e = getenv("LLAMA_KV_SWA_SHARED_REUSE");
        return !(e && strcmp(e, "0") == 0);
    }();
    return on;
}

// an occupied cell that the sliding window no longer attends for any of its sequences: find_slot() may hand it out, and
// apply_ubatch() then purges it (and the older positions) from its owners
inline bool llama_kv_cache::cell_swa_reusable(const llama_kv_cells & cells, uint32_t idx) const {
    const bool swa_shared_reuse = llama_kv_swa_shared_reuse_enabled();

    if (swa_type == LLAMA_SWA_TYPE_NONE) {
        return false; // no window: checked for every occupied cell a slot search passes
    }

    if (cells.seq_count(idx) == 1) {
        const llama_pos pos_cell = cells.pos_get(idx);
        const llama_seq_id seq_id_cell = cells.seq_get(idx);

        // SWA mask
        return pos_cell >= (llama_pos) n_swa_sink &&
            llama_hparams::is_masked_swa(n_swa, swa_type, pos_cell, swa_pos_last(cells, seq_id_cell) + 1);
    }

    if (!swa_shared_reuse || n_swa == 0 || swa_type == LLAMA_SWA_TYPE_NONE) {
        return false;
    }

    // upstream #32309: the cell is shared by several sequences (e.g. a common prompt copied with seq_cp in a
    // unified cache): reuse it once it is SWA-masked for every one of them. Without this the shared cells stay
    // occupied forever and the SWA cache runs out of slots once the shared prefix grows past the padding.
    // The attention sinks [0, n_swa_sink) are kept, as for a single owner. Kill switch LLAMA_KV_SWA_SHARED_REUSE=0.
    const llama_pos pos_cell = cells.pos_get(idx);
    const auto &    seq_set  = cells.seq_get_all(idx);

    bool can_use = pos_cell >= (llama_pos) n_swa_sink;
    for (uint32_t seq_id_cell = 0; can_use && seq_id_cell < LLAMA_MAX_SEQ; ++seq_id_cell) {
        if (seq_set.test(seq_id_cell) &&
            !llama_hparams::is_masked_swa(n_swa, swa_type, pos_cell, swa_pos_last(cells, (llama_seq_id) seq_id_cell) + 1)) {
            can_use = false;
        }
    }
    if (can_use) {
        static std::atomic<bool> logged { false };
        if (!logged.exchange(true)) {
            LLAMA_LOG_INFO("[SWASHARE] ENGAGED: reusing an SWA-masked cell shared by %d sequences (pos %d, upstream #32309)\n",
                    cells.seq_count(idx), pos_cell);
        }
    }

    return can_use;
}

bool llama_kv_cache::find_slot_swa_low(const llama_kv_cells & cells, uint32_t head, uint32_t n_tokens, std::vector<uint32_t> & idxs) const {
    const llama_pos margin = (llama_pos) llama_kv_swa_low_margin();
    const auto free = [&](const uint32_t i) {
        if (cells.is_empty(i)) {
            return true;
        }
        const llama_pos pos = cells.pos_get(i) + margin;
        if (cells.seq_count(i) == 1) {
            return llama_hparams::is_masked_swa(n_swa, swa_type, pos, swa_pos_last(cells, cells.seq_get(i)) + 1);
        }
        const auto & set = cells.seq_get_all(i);
        for (llama_seq_id s = 0; s < LLAMA_MAX_SEQ; ++s) {
            if (set.test(s) && !llama_hparams::is_masked_swa(n_swa, swa_type, pos, swa_pos_last(cells, s) + 1)) {
                return false;
            }
        }
        return true;
    };
    // one sequence settles on a ring over the first n_swa + margin cells: the next one is behind the last one, no need to search
    for (const uint32_t i0 : { head < n_swa + margin ? head : 0u, 0u }) {
        idxs.clear();
        for (uint32_t i = i0; i < cells.size() && idxs.size() < n_tokens; ++i) {
            if (free(i)) {
                idxs.push_back(i);
            } else if (i0 > 0) {
                break;
            }
        }
        if (idxs.size() == n_tokens) {
            return true;
        }
    }
    return false;
}

llama_kv_cache::slot_info llama_kv_cache::find_slot(const llama_ubatch & ubatch, bool cont) const {
    if (debug > 0) {
        for (uint32_t s = 0; s < ubatch.n_seqs_unq; ++s) {
            const auto seq_id = ubatch.seq_id_unq[s];
            const auto stream_id = seq_to_stream[seq_id];
            const auto & cells = v_cells[stream_id];
            const uint32_t head_cur = v_heads[stream_id];

            LLAMA_LOG_DEBUG("%s: stream[%d], n = %5d, used = %5d, head = %5d, size = %5d, n_swa = %5d\n",
                    __func__, stream_id, cells.used_max_p1(), cells.get_used(), head_cur, get_size(), n_swa);

            if ((debug == 2 && n_swa > 0) || debug > 2) {
                std::string ss;
                for (uint32_t i = 0; i < cells.size(); ++i) {
                    if (cells.is_empty(i)) {
                        ss += '.';
                    } else {
                        assert(cells.seq_count(i) >= 1);

                        if (cells.seq_count(i) == 1) {
                            ss += std::to_string(cells.seq_get(i));
                        } else {
                            ss += 'M';
                        }
                    }
                    if (i%256 == 255) {
                        ss += " *";
                        ss += '\n';
                    }
                }
                LLAMA_LOG_DEBUG("\n%s\n", ss.c_str());
            }

            if ((debug == 2 && n_swa > 0) || debug > 2) {
                std::string ss;
                for (uint32_t i = 0; i < cells.size(); ++i) {
                    std::string cur;
                    if (cells.is_empty(i)) {
                        cur = '.';
                    } else {
                        cur = std::to_string(cells.pos_get(i));
                    }
                    const int n = cur.size();
                    for (int j = 0; j < 5 - n; ++j) {
                        cur += ' ';
                    }
                    ss += cur;
                    if (i%256 == 255) {
                        ss += " *";
                    }
                    if (i%64 == 63) {
                        ss += '\n';
                    }
                }
                LLAMA_LOG_DEBUG("\n%s\n", ss.c_str());
            }

            for (int s = 0; s < LLAMA_MAX_SEQ; ++s) {
                if (cells.seq_pos_min(s) < 0) {
                    continue;
                }

                LLAMA_LOG_DEBUG("%s: stream[%d] min[%d] = %5d, max[%d] = %5d\n", __func__, stream_id, s, cells.seq_pos_min(s), s, cells.seq_pos_max(s));
            }
        }
    }

    uint32_t n_tps  = ubatch.n_tokens;
    uint32_t n_seqs = 1;

    // LLAMA_VERIFY_RAGGED: per-stream row counts (a one-stream cache takes the ragged ubatch as one run, as any multi-seq ubatch)
    const bool ragged = n_stream > 1 && ubatch.is_ragged();

    if (n_stream > 1) {
        GGML_ASSERT(ragged || n_tps % ubatch.n_seqs_unq == 0);

        n_seqs = ubatch.n_seqs_unq;
        n_tps  = n_tps / n_seqs;
    }

    slot_info res = {
        /*.s0   =*/ LLAMA_MAX_SEQ,
        /*.s1   =*/ 0,
        /*.strm =*/ { },
        /*.idxs =*/ { },
    };

    res.resize(n_seqs);
    res.ragged = ragged;

    uint32_t i_next = 0; // ragged: first ubatch row of stream s
    for (uint32_t s = 0; s < n_seqs; ++s) {
        // rows of this stream and its first row in the ubatch (equal: n_tps rows at s*n_tps)
        const uint32_t n_tokens = ragged ? ubatch.data->seq_rows[s] : n_tps;
        const uint32_t i0       = ragged ? i_next : s*n_tps;
        i_next += n_tokens;

        if (n_stream > 1) {
            GGML_ASSERT(ubatch.n_seq_id[i0] == 1);
        }
        // [HYDRA] with n_stream > 1 and card-0-first partitioning, row stream order may differ from ascending seq_id_unq
        const auto seq_id = n_stream > 1 ? ubatch.seq_id[i0][0] : ubatch.seq_id_unq[s];

        res.s0 = std::min<uint32_t>(res.s0, seq_to_stream[seq_id]);
        res.s1 = std::max<uint32_t>(res.s1, seq_to_stream[seq_id]);

        res.strm[s] = seq_to_stream[seq_id];
        res.idxs[s].reserve(n_tokens);

        const auto & cells = v_cells[seq_to_stream[seq_id]];

        if (sj_kvarn.enabled() && !sj_kvarn_swa) {
            // SJ-KVaRN: ring rows and sealed records are addressed by cell, and a sequence only grows at its end, so the ubatch takes the cells after the last one.
            // The positions must continue the sequence: +1 per text token; M-RoPE image tokens share a position, and the token after an image jumps ahead.
            // Contributed by Hash512 (PR #50)
            // A draft cache never holds the image tokens (the MTP driver skips them), so its text rows may jump ahead too: any larger position.
            // A ubatch that does not continue its sequence (for example tokens of a slot the server purged after building the batch) fails the slot search (decode returns 1).
            const uint32_t c_next = cells.used_max_p1();
            llama_pos p_prev    = cells.seq_pos_max(seq_id); // -1 for an empty sequence
            bool prev_embd = false;
            if (c_next > 0 && ubatch.is_pos_2d()) {
                const llama_token tok = cells.ext_get(c_next - 1).tok;
                prev_embd = tok == LLAMA_TOKEN_NULL || tok == sj_kvarn_ple_embd_marker;
            }
            const tree1seq_state * tr = nullptr;
            if (!tree1.empty()) {
                const auto tit = tree1.find(seq_id);
                if (tit != tree1.end() && tit->second.armed && tit->second.batch_checked) {
                    tr = &tit->second;
                }
            }
            for (uint32_t ii = 0; ii < n_tokens; ++ii) {
                const uint32_t  i    = i0 + ii;
                const llama_pos pos  = ubatch.pos[i];
                const uint32_t  idx  = c_next + ii;
                const bool      embd = !ubatch.token || (ubatch.is_mixed() && ubatch.type[i]);
                bool pos_ok = pos == p_prev + 1 || (prev_embd && (embd ? pos >= p_prev : pos > p_prev)) || (sj_kvarn.draft && pos > p_prev);
                if (tr != nullptr && idx >= tr->prep_cell0 && idx - tr->prep_cell0 < tr->depth.size()) {
                    const uint32_t c = idx - tr->prep_cell0;
                    if (c == 0) {
                        pos_ok = pos == tr->batch_pos0 && pos_ok;
                    } else {
                        // M-RoPE: a text column carries [p, p, p, 0] (llama_batch_allocr), so p alone places it
                        const bool text_pos = !ubatch.is_pos_2d() || (!embd && ubatch.pos[i + ubatch.n_tokens] == pos &&
                                ubatch.pos[i + 2*ubatch.n_tokens] == pos);
                        pos_ok = text_pos && pos == tr->batch_pos0 + tr->depth[c];
                    }
                }
                const bool ok = pos >= 0 && idx < cells.size() && cells.is_empty(idx) && pos_ok;
                if (!ok) {
                    LLAMA_LOG_WARN("%s: SJ-KVaRN cache: sequence %d: ubatch position %d does not continue the sequence (next %d)\n",
                            __func__, seq_id, pos, p_prev + 1);
                    return { };
                }
                res.idxs[s].push_back(idx);
                p_prev    = pos;
                prev_embd = embd && ubatch.is_pos_2d();
            }
            continue;
        }

        if (swa_low && !cont && scratch.limits.empty()) {
            if (find_slot_swa_low(cells, v_heads[seq_to_stream[seq_id]], n_tokens, res.idxs[s])) {
                continue;
            }
            res.idxs[s].clear();
        }

        uint32_t head_cur = v_heads[seq_to_stream[seq_id]];

        // if we have enough unused cells before the current head ->
        //   better to start searching from the beginning of the cache, hoping to fill it
        const bool reverse = swa_reverse && !cont && scratch.limits.empty();
        if (first_fit || reverse || head_cur > cells.get_used() + 2*n_tokens) {
            head_cur = 0;
        }

        if (n_tokens > cells.size()) {
            LLAMA_LOG_ERROR("%s: n_tokens = %d > size = %u\n", __func__, n_tokens, cells.size());
            return { };
        }

        uint32_t n_tested = 0;

        // for continuous slots, we test that all tokens in the ubatch fit, starting from the current head
        // for non-continuous slots, we test the tokens one by one
        const uint32_t n_test = cont ? n_tokens : 1;

        while (true) {
            if (head_cur + n_test > cells.size()) {
                n_tested += cells.size() - head_cur;
                head_cur = 0;
                continue;
            }

            for (uint32_t i = 0; i < n_test; i++) {
                const auto idx = head_cur;

                head_cur++;
                n_tested++;

                //const llama_pos    pos    = ubatch.pos[i];
                //const llama_seq_id seq_id = ubatch.seq_id[i][0];

                // can we use this cell? either:
                //  - the cell is empty
                //  - the cell is occupied only by one sequence:
                //    - (disabled) mask causally, if the sequence is the same as the one we are inserting
                //    - mask SWA, using current max pos for that sequence in the cache
                //                always insert in the cell with minimum pos
                bool can_use = cells.is_empty(idx) || cell_swa_reusable(cells, idx);

                if (!scratch.limits.empty() && idx >= scratch.limits[seq_to_stream[seq_id]]) {
                    can_use = false;
                }
                if (can_use) {
                    res.idxs[s].push_back(idx);
                } else {
                    if (cont) {
                        break;
                    }
                }
            }

            if (res.idxs[s].size() == n_tokens) {
                break;
            }

            if (cont) {
                res.idxs[s].clear();
            }

            if (n_tested >= cells.size()) {
                //LLAMA_LOG_ERROR("%s: failed to find a slot for %d tokens\n", __func__, n_tokens);
                return { };
            }
        }

        // we didn't find a suitable slot - return empty result
        if (res.idxs[s].size() < n_tokens) {
            return { };
        }
        if (reverse) { // block by block from the end, the tokens of a block in order: a sum in F16 takes the large weights of the newest tokens last
            auto & idx = res.idxs[s];
            std::reverse(idx.begin(), idx.end());
            for (size_t i = 0; i < idx.size(); i += 256) {
                std::reverse(idx.begin() + i, idx.begin() + std::min(i + 256, idx.size()));
            }
        }
    }

    assert(res.s1 >= res.s0);

    return res;
}

void llama_kv_cache::apply_ubatch(const slot_info & sinfo, const llama_ubatch & ubatch) {
    // TODO: refactor [TAG_KV_CACHE_SHARE_CELLS]
    if (other) {
        return;
    }

    if (elastic_buf != nullptr && !sj_kvarn_paged && ubatch.n_tokens > 0) {
        // fork (SURGE-cache): the context maps ahead of each decode call; this catches calls it did not see.
        // Size by physical KV cell end (not 1D temporal ubatch.pos[i], which lags on 2D/3D M-RoPE).
        uint32_t cell_end = 0;
        for (uint32_t s = 0; s < sinfo.n_stream(); ++s) {
            const uint32_t strm = sinfo.strm[s];
            cell_end = std::max(cell_end, elastic_stream_used_cells(strm));
            for (const uint32_t idx : sinfo.idxs[s]) {
                cell_end = std::max(cell_end, idx + 1u);
            }
        }
        elastic_require(cell_end);
    }

    // keep track of the max sequence position that we would overwrite with this ubatch
    // for non-SWA cache, this would be always empty
    llama_seq_id seq_pos_max_rm[LLAMA_MAX_SEQ];
    for (uint32_t s = 0; s < LLAMA_MAX_SEQ; ++s) {
        seq_pos_max_rm[s] = -1;
    }

    assert(ubatch.n_tokens == sinfo.n_tokens());

    for (uint32_t s = 0; s < sinfo.n_stream(); ++s) {
        const uint32_t n_s = sinfo.size_s(s); // LLAMA_VERIFY_RAGGED: rows of this stream, from ubatch row i0
        const uint32_t i0  = sinfo.off_s(s);
        for (uint32_t ii = 0; ii < n_s; ++ii) {
            const uint32_t i = i0 + ii;

            auto & cells = v_cells[sinfo.strm[s]];

            const auto idx = sinfo.idxs[s][ii];

            if (!cells.is_empty(idx)) {
                // the cell can be shared by several sequences (upstream #32309, see find_slot): every owner gets its
                // overwritten positions purged below (one owner: unchanged)
                const auto &    seq_set = cells.seq_get_all(idx);
                const llama_pos pos     = cells.pos_get(idx);

                for (uint32_t seq_id = 0; seq_id < LLAMA_MAX_SEQ; ++seq_id) {
                    if (seq_set.test(seq_id)) {
                        seq_pos_max_rm[seq_id] = std::max(seq_pos_max_rm[seq_id], pos);
                    }
                }

                cells.rm(idx);
            }

            cells.pos_set(idx, ubatch.pos[i]);

            if (ubatch.is_pos_2d() || ubatch.token || hparams.ple_n_heads > 0) {
                llama_kv_cell_ext ext;

                if (ubatch.is_pos_2d()) {
                    ext.x = ubatch.pos[i + ubatch.n_tokens*2];
                    ext.y = ubatch.pos[i + ubatch.n_tokens];
                }

                const bool is_embd = !ubatch.token || (ubatch.is_mixed() && ubatch.type[i]);

                if (!is_embd) {
                    ext.tok = ubatch.token[i];
                } else if (hparams.ple_n_heads > 0) {
                    // embd batch (multimodal input) has no token ids, need to pad it with the correct ID for PLE layers
                    // TODO @ngxson : check if we can do the same as gemma 3n / gemma 4
                    ext.tok = sj_kvarn.enabled() && !sj_kvarn_swa && !sj_kvarn.draft && ubatch.is_pos_2d()
                        ? sj_kvarn_ple_embd_marker : hparams.ple_embd_token;
                }

                cells.ext_set(idx, ext);
            }

            for (int32_t s = 0; s < ubatch.n_seq_id[i]; s++) {
                cells.seq_add(idx, ubatch.seq_id[i][s]);
            }
        }
    }

    // note: we want to preserve the invariant that all positions between [pos_min, pos_max] for each sequence
    //       will be present in the cache. so we have to purge any position which is less than those we would overwrite
    //       ref: https://github.com/ggml-org/llama.cpp/pull/13746#issuecomment-2916057092
    for (uint32_t s = 0; s < LLAMA_MAX_SEQ; ++s) {
        if (seq_pos_max_rm[s] == -1) {
            continue;
        }

        GGML_ASSERT(s < seq_to_stream.size());

        auto & cells = v_cells[seq_to_stream[s]];

        // attention sinks ([0, n_swa_sink), only set for the MTP drafter window) are kept: the purge starts above
        // them, which leaves a deliberate gap between the sinks and the window (n_swa_sink = 0: unchanged)
        const llama_pos p_purge = std::max(cells.seq_pos_min(s), (llama_pos) n_swa_sink);

        if (p_purge <= seq_pos_max_rm[s]) {
            LLAMA_LOG_DEBUG("%s: purging positions [%d, %d] of sequence %d from KV cache\n",
                    __func__, p_purge, seq_pos_max_rm[s], s);

            // seq_rm() drops the armed tree of the sequence (TREE1SEQ), which is right for a rollback. The purge takes only
            // positions behind the window, so the tree of this batch stays: without it the siblings would see each other
            std::map<llama_seq_id, tree1seq_state> trees;
            trees.swap(tree1);
            seq_rm(s, p_purge, seq_pos_max_rm[s] + 1);
            trees.swap(tree1);
        }
    }

    // move the head at the end of the slot
    for (uint32_t s = 0; s < sinfo.n_stream(); ++s) {
        auto & head = v_heads[sinfo.strm[s]];

        head = sinfo.idxs[s].back() + 1;
    }

    if (idx_ring_rows > 0 && !in_prepare) {
        for (uint32_t s = 0; s < sinfo.n_stream(); ++s) {
            const uint32_t strm = sinfo.strm[s];
            for (const uint32_t idx : sinfo.idxs[s]) {
                mark_idx_ring_cell(strm, idx);
            }
        }
    }

    if (shared_mirror_refs > 0 && !in_prepare) {
        for (auto & sub : shared_mirror_subs) {
            if (!sub.active || sub.dirty_all) {
                continue;
            }
            for (uint32_t s = 0; s < sinfo.n_stream(); ++s) {
                const uint32_t strm = sinfo.strm[s];
                for (const uint32_t idx : sinfo.idxs[s]) {
                    sub.rows.emplace_back(strm, idx);
                }
            }
        }
    }

    if (sj_kvarn.enabled() && !sj_kvarn_swa) {
        for (uint32_t s = 0; s < sinfo.n_stream(); ++s) {
            const uint32_t strm = sinfo.strm[s];
            const uint32_t nt   = sinfo.size_s(s); // tokens of this stream (a multi-stream ubatch is stream-major)
            auto & st = sj_kvarn_st[strm];

            // ring rows and sealed records are addressed by cell: the ubatch fills the cells after the last one (find_slot)
            for (uint32_t ii = 0; ii < nt; ++ii) {
                GGML_ASSERT(sinfo.idxs[s][ii] == sinfo.idxs[s][0] + ii && "SJ-KVaRN cache: a ubatch must fill consecutive cells");
            }

            const uint32_t N    = v_cells[strm].used_max_p1();
            const uint32_t pos0 = sinfo.idxs[s][0]; // cells present before this ubatch
            GGML_ASSERT(N == pos0 + nt && "SJ-KVaRN cache: a ubatch must continue at the end of its stream");

            // The sealed boundary advances from the ubatch START, so every query row keeps at least `tail` exact
            // positions behind it (a boundary set from the ubatch end would leave the first rows of a large prefill
            // ubatch with no exact tail at all). The ring is sized for that: tail + group + 2*n_ubatch rows.
            st.B_prev = st.B;
            sj_kvarn_step_seal(st.B, st.draining, pos0, nt, st.B_pending, st.draining);
            // ring rows hold [max(B_prev, sink), N); sink positions live in their own exact rows
            GGML_ASSERT(N <= st.B_prev + sj_kvarn_cap && "SJ-KVaRN cache: ring overflow (ubatch larger than n_ubatch?)");
            GGML_ASSERT(st.B_pending <= pos0 || st.B_pending == sj_kvarn.sink);
            GGML_ASSERT((st.B_pending - sj_kvarn.sink)/sj_kvarn.group <= sj_kvarn_n_groups_seq);

            st.N = N;
            st.exact_at = -1;
            if (!in_prepare) {
                lsa_ckpt_drop(strm, pos0);
            }
            if (N > sj_kvarn_cap) {
                // position p's ring row now holds p + cap
                st.ring_lo = std::max(st.ring_lo, N - sj_kvarn_cap);
            }
            if (!in_prepare) {
                st.row_hi = std::max(st.row_hi, N);
            }
        }
    }

    if (!in_prepare && kv_tier.active()) {
        // the graph of this ubatch runs whatever this returns, so no emergency move here (it could leave the cache
        // parked); the next prepare() does it and can refuse its batch
        kv_tier.set_emergency_allowed(false);
        (void) kv_tier_evaluate_live();
        kv_tier.set_emergency_allowed(true);
    }
}

void llama_kv_cache::kv_tier_init() {
    if (ctxs_bufs.no_alloc || kv_tier_pending.empty()) {
        return;
    }
    std::map<ggml_backend_buffer_t, std::pair<kv_tier_pending_info, uint32_t>> by_buf;
    for (const auto & layer : layers) {
        if (!layer.body || !layer.body->buffer) {
            continue;
        }
        ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(layer.body->buffer);
        const size_t n_sub = ggml_backend_meta_buft_n_bufts(buft);
        if (n_sub > 0) {
            for (size_t j = 0; j < n_sub; ++j) {
                ggml_tensor * st = ggml_backend_meta_buffer_get_simple_tensor(layer.body, j, /*mirrored_only =*/ false);
                if (!st || !st->buffer) {
                    continue;
                }
                ggml_backend_buffer_type_t sbuft = ggml_backend_buffer_get_type(st->buffer);
                auto it = kv_tier_pending.find(sbuft);
                if (it == kv_tier_pending.end()) {
                    continue;
                }
                auto & slot = by_buf[st->buffer];
                slot.first = it->second;
                slot.second += 1u;
            }
            continue;
        }
        auto it = kv_tier_pending.find(buft);
        if (it == kv_tier_pending.end()) {
            continue;
        }
        auto & slot = by_buf[layer.body->buffer];
        slot.first = it->second;
        slot.second += 1u;
    }
    // B3: Ensure paged free list starts in descending order (lowest ID at back()) for kv_tier!
    if (sj_kvarn_paged && !sj_kvarn_free.empty()) {
        std::sort(sj_kvarn_free.begin(), sj_kvarn_free.end(), std::greater<int32_t>());
    }
    for (const auto & [buf, info] : by_buf) {
        ggml_backend_buffer_type_t entry_buft = ggml_backend_buffer_get_type(buf);
        const uint32_t entry_init_groups = kv_tier_boot_groups_for(entry_buft);
        if (!kv_tier.attach(info.first.dev, buf, info.first.spec, info.second, sj_kvarn_n_groups,
                entry_init_groups, info.first.hot_ceiling_cells, info.first.has_hot_ceiling,
                info.first.floor_cells, info.first.lsa_active, info.first.window_cells,
                info.first.hot_ceiling_explicit
                        ? llama_kv_tier_ceiling_kind::user_explicit
                        : llama_kv_tier_ceiling_kind::auto_soft,
                info.first.explicit_full_gpu_kv)) {
            throw std::runtime_error(format(
                    "failed to map initial Dynamic Tiered KV boot pages (%u/%u groups) on %s",
                    entry_init_groups, sj_kvarn_n_groups,
                    info.first.dev ? ggml_backend_dev_name(info.first.dev) : "unknown"));
        }
    }
}

double llama_kv_cache::kv_tier_moe_reserve_mib(ggml_backend_dev_t dev, double moe_margin_mib, double * keep_part_mib) const {
    if (keep_part_mib) {
        *keep_part_mib = 0.0;
    }
    if (!kv_tier.active() || !dev) {
        return 0.0;
    }
    const auto & lc = llama_lsa_cfg();
    const int64_t sinks     = int64_t(sj_kvarn.sink);
    const int64_t tail_win  = int64_t(std::max(sj_kvarn.tail, sj_kvarn.tail_max));
    const int64_t lsa_win   = (lc.mode != llama_lsa_config::OFF) ? lc.window : 0;
    const int64_t margin_bytes = moe_margin_mib > 0.0 ? int64_t(moe_margin_mib * 1024.0 * 1024.0) : 0;
    const size_t n_meta = ggml_backend_meta_dev_n_devs(dev);
    size_t max_extra = 0;
    if (n_meta > 0) {
        for (size_t j = 0; j < n_meta; ++j) {
            ggml_backend_dev_t sdev = ggml_backend_meta_dev_simple_dev(dev, j);
            max_extra = std::max(max_extra, kv_tier.floor_reserve_extra_bytes(sdev, sinks, tail_win, margin_bytes, lsa_win));
        }
    } else {
        size_t keep_part = 0;
        max_extra = kv_tier.floor_reserve_extra_bytes(dev, sinks, tail_win, margin_bytes, lsa_win, &keep_part);
        if (keep_part_mib) {
            *keep_part_mib = double(keep_part) / (1024.0 * 1024.0);
        }
    }
    return double(max_extra) / (1024.0 * 1024.0);
}

bool llama_kv_cache::kv_tier_require_groups(uint32_t g) {
    if (!kv_tier.active() || g == 0) {
        return true;
    }
    return kv_tier.ensure_groups(std::min(g, sj_kvarn_n_groups), kv_tier_be);
}

bool llama_kv_cache::kv_tier_prepare_restore(uint32_t n_rec) {
    if (!kv_tier.active() || n_rec == 0) {
        return true;
    }
    // R5-B1 + R6-M2: Delegate exact physical high-water & free-list prefix calculation to shared helper!
    std::vector<uint32_t> stream_sealed_recs;
    if (!sj_kvarn_paged) {
        stream_sealed_recs.reserve(sj_kvarn_st.size());
        for (const auto & sst : sj_kvarn_st) {
            stream_sealed_recs.push_back(sst.B > sj_kvarn.sink ? (sst.B - sj_kvarn.sink) / sj_kvarn.group : 0u);
        }
    }
    uint32_t groups_needed    = 0;
    uint32_t live_sealed_recs = 0;
    if (!llama_kv_tier_plan_restore_groups(sj_kvarn_paged, sj_kvarn_ref, sj_kvarn_free,
            stream_sealed_recs, n_rec, &groups_needed, &live_sealed_recs)) {
        return false;
    }
    const auto & lc = llama_lsa_cfg();
    const int64_t kv_size_cells = int64_t(sj_kvarn.sink) + int64_t(sj_kvarn_n_groups) * int64_t(sj_kvarn.group);
    const int64_t n_kv_cells    = int64_t(sj_kvarn.sink) + int64_t(groups_needed) * int64_t(sj_kvarn.group);
    const int64_t sinks_cells   = int64_t(sj_kvarn.sink);
    const int64_t tail_win      = int64_t(std::max(sj_kvarn.tail, sj_kvarn.tail_max));
    const int64_t lsa_win       = (lc.mode != llama_lsa_config::OFF) ? lc.window : 0;
    return kv_tier.prepare_restore(groups_needed, live_sealed_recs,
            kv_size_cells, n_kv_cells, sinks_cells, tail_win, kv_tier_be, lsa_win);
}

bool llama_kv_cache::kv_tier_emergency_move() {
    if (!kv_tier.active() || !llama_kv_tier_cfg().emergency_cutover) {
        return false;
    }
    const size_t before = kv_tier.stage3_count();
    struct move_guard {
        llama_kv_tier_runtime & tier;
        explicit move_guard(llama_kv_tier_runtime & t) : tier(t) { tier.set_emergency_move(true); }
        ~move_guard() { tier.set_emergency_move(false); }
    } guard(kv_tier);
    // true only when a cache got to Stage 3 now: after a parked move the buffer must not take the room it needs
    const bool ok = kv_tier_evaluate_live(); // a refused or parked move: the next prepare() reports it
    return ok && kv_tier.stage3_count() > before;
}

bool llama_kv_cache::kv_tier_evaluate_live(uint32_t min_groups_needed, bool exact_demand, uint32_t extra_alloc_count) {
    if (!kv_tier.active() || !sj_kvarn.enabled()) {
        return true;
    }
    uint32_t n_active = 0;
    uint32_t max_n    = 0;
    uint32_t sealed_g = 0;
    uint32_t need_g   = min_groups_needed;
    uint32_t delta_g  = 0;
    for (uint32_t s = 0; s < (uint32_t) sj_kvarn_st.size(); ++s) {
        const auto & st = sj_kvarn_st[s];
        if (st.N > 0) {
            n_active++;
            max_n = std::max(max_n, st.N);
        }
        const uint32_t cur_g = st.B > sj_kvarn.sink ? (st.B - sj_kvarn.sink) / sj_kvarn.group : 0u;
        const uint32_t pend_g = st.B_pending > sj_kvarn.sink ? (st.B_pending - sj_kvarn.sink) / sj_kvarn.group : cur_g;
        if (sj_kvarn_paged) {
            // M2-R6: Do NOT sum logical cur_g across streams (seq_cp() shares physical records);
            // physical extent is derived from active table entries below.
            if (pend_g > cur_g) {
                delta_g += (pend_g - cur_g);
            }
        } else {
            sealed_g = std::max(sealed_g, cur_g);
            need_g   = std::max(need_g, pend_g);
        }
    }
    if (sj_kvarn_paged) {
        // B3 + H1-R6 + M2-R6: Compute physical high-water mark (immune to seq_cp() shared refcounts)
        // and project exact mandatory demand vs ceiling-respecting speculative lookahead.
        uint32_t hw = 0;
        for (const auto & st : sj_kvarn_st) {
            for (int32_t r : st.table) {
                if (r >= 0) {
                    hw = std::max(hw, uint32_t(r) + 1u);
                }
            }
        }
        uint32_t ceil_groups = 0;
        for (const auto & ent : kv_tier.get_entries()) {
            if (ent.hot_ceiling_cells > 0 && ent.spec.record_cells > 0) {
                const uint32_t cg = uint32_t(std::min<int64_t>(
                        sj_kvarn_n_groups, ent.hot_ceiling_cells / int64_t(ent.spec.record_cells)));
                ceil_groups = (ceil_groups == 0) ? cg : std::min(ceil_groups, cg);
            }
        }
        llama_kv_tier_project_paged_groups(
                hw, sj_kvarn_free,
                exact_demand ? extra_alloc_count : delta_g,
                exact_demand ? 0u : min_groups_needed,
                exact_demand, ceil_groups,
                sealed_g, need_g);
    }
    const auto & lc = llama_lsa_cfg();
    const auto & tc = llama_kv_tier_cfg();
    const int64_t kv_cells = int64_t(sj_kvarn_n_groups) * int64_t(sj_kvarn.group);
    // H6 + M4-R3: Connect live adaptive keep sizing via overflow-safe clamped production helper!
    // Pick the LSA-active entry's floor (not blindly entries[0], which may be a QSA entry in mixed caches).
    int64_t eff_floor_raw = tc.floor_cells;
    for (const auto & ent : kv_tier.get_entries()) {
        if (ent.lsa_active && ent.floor_cells > 0) {
            eff_floor_raw = ent.floor_cells;
            break;
        }
    }
    if (eff_floor_raw == tc.floor_cells && !kv_tier.get_entries().empty() && kv_tier.get_entries()[0].floor_cells > 0) {
        eff_floor_raw = kv_tier.get_entries()[0].floor_cells;
    }
    int64_t keep_cur = std::max<int64_t>(0, std::min<int64_t>(eff_floor_raw, kv_cells));
    if (kv_tier.any_lsa_active()) {
        double min_frac = 1.0;
        if (!kv_tier.get_entries().empty()) {
            for (const auto & ent : kv_tier.get_entries()) {
                size_t dfree = 0, dtotal = 0;
                if (ent.dev) {
                    llama_kv_tier_dev_memory(ent.dev, &dfree, &dtotal, ent.margin_off);
                    int64_t eff_res = 0, eff_span = 0;
                    llama_kv_tier_vram_band(tc.reserve_mib << 20, 1024ll << 20, ent.baseline_free,
                            int64_t(dtotal), tc.headless, &eff_res, &eff_span);
                    if (eff_span > 0 && int64_t(dfree) < eff_res + eff_span) {
                        const double frac = std::max(0.0, std::min(1.0,
                                double(int64_t(dfree) - eff_res) / double(eff_span)));
                        min_frac = std::min(min_frac, frac);
                    }
                }
            }
        }
        int64_t keep_hi = lc.keep;
        if (lc.adapt) {
            keep_hi = (lc.keep_max_cells > 0) ? std::min(lc.keep_max_cells, kv_cells) : kv_cells;
        } else if (lc.keep_frac > 0.0) {
            keep_hi = int64_t(lc.keep_frac * double(kv_cells));
        }
        keep_cur = llama_kv_tier_interp_keep_cells(eff_floor_raw, keep_hi, kv_cells, min_frac);
    }
    const int64_t tail_win = int64_t(std::max(sj_kvarn.tail, sj_kvarn.tail_max));
    const int64_t lsa_win  = (lc.mode != llama_lsa_config::OFF) ? lc.window : 0;
    const bool ok = kv_tier.evaluate(kv_cells, int64_t(max_n), sealed_g,
            std::min(need_g, sj_kvarn_n_groups), std::max<uint32_t>(1u, n_active),
            keep_cur, int64_t(sj_kvarn.sink), tail_win, kv_tier_be, lsa_win);
    if (ok && lc.adapt) {
        const int64_t live_body_cells = kv_tier.min_active_resident_cells();
        if (live_body_cells > 0) {
            // Stage 3 pooled on-card resident mode: sync live on-card token pool (body slots + exact sink/tail)
            // into llama_lsa_adapt so adaptive keep scales identically to static resident pools.
            int64_t live_total = live_body_cells + int64_t(sj_kvarn.sink) + tail_win;
            if (sj_kvarn_paged && !sj_kvarn_shared_pool && n_stream > 1) {
                live_total /= int64_t(n_stream);
            }
            llama_lsa_adapt_set_resident_tokens(this, std::min<int64_t>(live_total, (int64_t) get_size()));
        } else {
            llama_lsa_adapt_set_resident_tokens(this, (int64_t) get_size());
        }
    }
    return ok;
}

bool llama_kv_cache::get_can_shift() const {
    if (other != nullptr && !other->get_can_shift()) {
        return false;
    }
    if (vmm_pool_on() || elastic_idx_on()) {
        return false; // unmapped VMM tail pages must not run full-buffer RoPE shift
    }
    // Block KV streaming refuses seq_add: K-shift rewrites K in place on the GPU while the
    // host cache is authoritative. Report shifting as unsupported so callers disable context
    // shift up front (common_init_from_params does exactly that) instead of discovering it
    // mid-request when the context first fills.
    if (kv_stream_runtime.runtime != nullptr || cow_alias) {
        return false;
    }
    if (sj_kvarn.enabled()) {
        return false; // sealed records are position-addressed
    }
    // Step35 uses per-layer RoPE dims; K-shift assumes a single global n_rot.
    if (model.arch == LLM_ARCH_STEP35) {
        return false;
    }
    if (hparams.n_pos_per_embd() > 1) {
        return false;
    }
    return true;
}

uint32_t llama_kv_cache::get_size() const {
    const auto & cells = v_cells[seq_to_stream[0]];

    return cells.size();
}

uint32_t llama_kv_cache::get_n_seq_max() const {
    return n_seq_max;
}

uint32_t llama_kv_cache::get_n_stream() const {
    return n_stream;
}

bool llama_kv_cache::kv_stream_resize_pool(
        size_t pool_bytes, uint32_t active_tokens, uint32_t ring_slots) {
    auto & owner = kv_stream_runtime;
    if (owner.runtime == nullptr || owner.resize_pool_fn == nullptr ||
            ring_slots == 0) {
        return false;
    }
    const uint32_t active_pages =
        active_tokens/256U + (active_tokens%256U != 0);
    if (!owner.resize_pool_fn(
            owner.runtime, pool_bytes, active_pages, ring_slots)) {
        return false;
    }
    owner.minimum_ring_slots = ring_slots;
    owner.decode_layout_pages = active_pages;
    owner.previous_query_tokens = UINT32_MAX;
    owner.evaluations_since_repartition = UINT32_MAX;
    return true;
}

bool llama_kv_cache::kv_stream_adapt(uint32_t active_tokens, uint32_t query_tokens) {
    auto & owner = kv_stream_runtime;
    if (owner.runtime == nullptr || owner.feedback_fn == nullptr ||
            owner.span_feedback_fn == nullptr || owner.reconfigure_fn == nullptr ||
            owner.layer_count == 0) {
        return false;
    }

    constexpr uint32_t MAX_DECODE_QUERY_TOKENS = 32;
    constexpr double MAX_DECODE_INTERVAL_MS = 1000.0;
    const int64_t now_us = ggml_time_us();
    if (owner.previous_adapt_us != 0 &&
            owner.previous_query_tokens <= MAX_DECODE_QUERY_TOKENS &&
            query_tokens <= MAX_DECODE_QUERY_TOKENS) {
        const double elapsed_ms = (now_us - owner.previous_adapt_us)/1000.0;
        if (elapsed_ms > 0.0 && elapsed_ms <= MAX_DECODE_INTERVAL_MS) {
            (void) owner.span_feedback_fn(owner.runtime, elapsed_ms);
        }
    }
    owner.previous_adapt_us = now_us;
    owner.previous_query_tokens = query_tokens;

    uint64_t deadline_samples = 0;
    uint64_t deadline_misses = 0;
    double copy_busy_ratio = 0.0;
    uint32_t peak_occupancy = 0;
    uint32_t ring_slots = 0;
    uint32_t resident_pages = 0;
    uint32_t controlled_pages = 0;
    if (!owner.feedback_fn(owner.runtime,
            &deadline_samples, &deadline_misses, &copy_busy_ratio,
            &peak_occupancy, &ring_slots, &resident_pages, &controlled_pages)) {
        return false;
    }

    const auto delta = llama_kv_stream_feedback_delta_make(
        { deadline_samples, deadline_misses },
        { owner.previous_deadline_samples, owner.previous_deadline_misses });
    owner.previous_deadline_samples = deadline_samples;
    owner.previous_deadline_misses = deadline_misses;
    if (getenv("LLAMA_KV_STREAM_TRACE") != nullptr) {
        LLAMA_LOG_WARN("%s: active %u, resident %u, ring %u, samples %llu, misses %llu, copy busy %.1f%%, peak %u\n",
            __func__, active_tokens, resident_pages, ring_slots,
            (unsigned long long) delta.deadline_samples,
            (unsigned long long) delta.deadline_misses,
            100.0*copy_busy_ratio, peak_occupancy);
    }

    const uint32_t active_pages = (active_tokens + 255)/256;
    // Prompt chunks use the uniform layout because it grows without
    // repartitioning. Decode-like microbatches concentrate the same page
    // budget into fewer split layers, bounded by the ring working set so copy
    // and compute can still overlap. A zero target restores prefill.
    const uint32_t decode_layout_pages =
        query_tokens <= MAX_DECODE_QUERY_TOKENS && active_pages > resident_pages ?
            active_pages : 0;
    const bool entering_decode_layout =
        decode_layout_pages != 0 && decode_layout_pages != owner.decode_layout_pages;

    if (ring_slots != 0 && owner.minimum_ring_slots == 0) {
        owner.minimum_ring_slots = ring_slots;
    }
    if (!delta.valid) {
        owner.starved_evaluations = 0;
        owner.overprovisioned_evaluations = 0;
        LLAMA_LOG_WARN("%s: ignoring invalid CUDA feedback: %s\n",
            __func__, delta.error.c_str());
    }

    uint32_t target_ring_slots = ring_slots;
    uint32_t target_resident_pages = resident_pages;
    bool partition_changed = false;
    const bool fixed_ring =
        getenv("GGML_CUDA_KV_STREAM_FIXED_RING_SLOTS") != nullptr;

    // No streaming pressure exists while every active page fits in the
    // resident partition; preserve the current boundary without churn.
    if (active_pages <= resident_pages) {
        owner.starved_evaluations = 0;
        owner.overprovisioned_evaluations = 0;
    } else if (ring_slots != 0 && !fixed_ring &&
            (entering_decode_layout || (delta.valid && delta.has_evaluation))) {
        if (delta.has_evaluation && owner.evaluations_since_repartition != UINT32_MAX) {
            ++owner.evaluations_since_repartition;
        }

        llama_kv_stream_partition_params params;
        params.total_pool_pages = controlled_pages;
        params.layer_count = owner.layer_count;
        params.active_pages_per_layer = active_pages;
        params.minimum_ring_slots = owner.minimum_ring_slots;
        params.previous_resident_pages_per_layer = resident_pages;
        params.previous_ring_slots = ring_slots;
        params.deadline_miss_ratio = delta.valid ? delta.deadline_miss_ratio : 0.0;
        params.copy_engine_busy_ratio = copy_busy_ratio;
        params.ring_peak_occupancy_ratio =
            std::min(1.0, double(peak_occupancy)/double(ring_slots));
        params.starved_evaluations = owner.starved_evaluations;
        params.overprovisioned_evaluations = owner.overprovisioned_evaluations;
        params.evaluations_since_repartition = owner.evaluations_since_repartition;
        params.entering_decode_layout = entering_decode_layout;

        const auto partition = llama_kv_stream_partition_adapt(params);
        if (!partition.valid) {
            LLAMA_LOG_WARN("%s: ignoring invalid partition feedback: %s\n",
                __func__, partition.error.c_str());
        } else {
            owner.starved_evaluations = partition.starved_evaluations;
            owner.overprovisioned_evaluations = partition.overprovisioned_evaluations;
            partition_changed = partition.changed;
            target_ring_slots = partition.ring_slots;
            target_resident_pages = partition.resident_pages_per_layer;
        }
    }

    const bool layout_changed = decode_layout_pages != owner.decode_layout_pages;
    if ((layout_changed || partition_changed) && ring_slots != 0) {
        if (!owner.reconfigure_fn(
                owner.runtime, decode_layout_pages, target_ring_slots)) {
            LLAMA_LOG_WARN(
                "%s: failed to publish CUDA KV decode layout %u with ring %u\n",
                __func__, decode_layout_pages, target_ring_slots);
            return false;
        }
        owner.decode_layout_pages = decode_layout_pages;
    }

    if (!partition_changed) {
        return false;
    }
    owner.evaluations_since_repartition = 0;
    LLAMA_LOG_WARN("%s: adaptive KV partition: resident pages/layer %u -> %u, ring slots %u -> %u, miss %.1f%%, copy busy %.1f%%\n",
        __func__, resident_pages, target_resident_pages,
        ring_slots, target_ring_slots,
        100.0*(delta.valid ? delta.deadline_miss_ratio : 0.0),
        100.0*copy_busy_ratio);
    return true;
}

bool llama_kv_cache::get_has_shift() const {
    bool result = false;

    for (uint32_t s = 0; s < n_stream; ++s) {
        result |= v_cells[s].get_has_shift();
    }

    return result;
}

ggml_type llama_kv_cache::type_k() const {
    return layers.empty() ? GGML_TYPE_COUNT : layers[0].k->type; // DFlash drafter context has no KV layers
}

ggml_type llama_kv_cache::type_v() const {
    // a K-only cache (the DSA/qwen4exp indexer KV) has no V tensors: report GGML_TYPE_COUNT like an empty cache
    return layers.empty() || layers[0].v == nullptr ? GGML_TYPE_COUNT : layers[0].v->type;
}

std::vector<uint32_t> llama_kv_cache::get_layer_ids() const {
    std::vector<uint32_t> res;
    res.reserve(layers.size());

    for (const auto & layer : layers) {
        res.push_back(layer.il);
    }

    return res;
}

ggml_tensor * llama_kv_cache::get_k_storage(int32_t il) const {
    const int32_t ikv = map_layer_ids.at(il);

    return layers[ikv].k;
}

ggml_tensor * llama_kv_cache::get_v_storage(int32_t il) const {
    const int32_t ikv = map_layer_ids.at(il);

    return layers[ikv].v;
}

std::vector<ggml_backend_buffer_ptr> llama_kv_cache::b1_scratch_views(
        ggml_backend_buffer_type_t buft, int32_t first_unused_layer, uint32_t prompt_cells) const {
    std::vector<ggml_backend_buffer_ptr> result;
    if (!buft || n_stream != 1 || n_swa || other || kv_stream_runtime.runtime || get_has_shift() || !sc_info.empty() || idx_ring_rows > 0 || vmm_pool_on() || sj_lazy_on() || elastic_idx_on()) {
        return result;
    }
    const size_t alignment = ggml_backend_buft_get_alignment(buft);
    if (!alignment) { return result; }
    // B1 has applied every ubatch's cell metadata before borrowing. A reused plain
    // cache can place a cold sequence beyond cell zero; token count alone does not
    // bound those physical writes. Attention can read masked padding too: protect
    // the same padded frontier as get_n_kv(), not only the occupied cells.
    const uint32_t used_end = v_cells[0].used_max_p1();
    const uint32_t cell_pad = nk_kv_pad_for(used_end, /*n_tps=*/ 1u);
    const uint32_t padded_end = (uint32_t) ((((uint64_t) used_end + cell_pad - 1u) / cell_pad) * cell_pad);
    const uint32_t occupied_end = std::min(v_cells[0].size(), std::max(cell_pad, padded_end));
    const uint32_t protected_cells = std::max(prompt_cells, occupied_end);
    struct span { ggml_backend_buffer_t parent; size_t offset; size_t size; };
    std::vector<span> spans;
    auto add = [&](ggml_tensor * t, size_t offset) {
        if (!t || !t->buffer || !t->data || ggml_backend_buffer_get_type(t->buffer) != buft || offset >= ggml_nbytes(t)) { return; }
        auto * parent = t->buffer;
        const size_t base = (char *) t->data - (char *) ggml_backend_buffer_get_base(parent);
        const size_t size = ggml_nbytes(t) - offset;
        const size_t begin = base + offset;
        const size_t pad = (alignment - begin % alignment) % alignment;
        if (pad >= size) { return; }
        const size_t length = (size - pad) / alignment * alignment;
        if (length) { spans.push_back({parent, begin + pad, length}); }
    };
    for (const auto & layer : layers) {
        if ((int32_t) layer.il >= first_unused_layer) {
            add(layer.k, 0);
            add(layer.v, 0);
            add(layer.body, 0);
        } else if (!sj_kvarn.enabled()) {
            for (auto * t : {layer.k, v_trans ? nullptr : layer.v}) {
                if (t && protected_cells < t->ne[1]) { add(t, (size_t) protected_cells * t->nb[1]); }
            }
        } else if (!sj_kvarn_paged && layer.body) {
            const uint64_t end = prompt_cells > sj_kvarn.sink ? prompt_cells - sj_kvarn.sink : 0;
            const uint64_t groups = (end + sj_kvarn.group - 1) / sj_kvarn.group;
            if (groups < sj_kvarn_n_groups) {
                add(layer.body, (size_t) groups * layer.sj_kvarn_rec_bytes * hparams.n_head_kv(layer.il));
            }
        }
    }
    std::sort(spans.begin(), spans.end(), [](const span & a, const span & b) {
        if (a.parent != b.parent) { return std::less<ggml_backend_buffer_t>{}(a.parent, b.parent); }
        return a.offset < b.offset;
    });
    std::vector<span> merged;
    for (const auto & span : spans) {
        if (!merged.empty() && merged.back().parent == span.parent &&
                span.offset <= merged.back().offset + merged.back().size) {
            const size_t end = std::max(merged.back().offset + merged.back().size, span.offset + span.size);
            merged.back().size = end - merged.back().offset;
        } else {
            merged.push_back(span);
        }
    }
    for (const auto & span : merged) {
        ggml_backend_buffer_ptr view(ggml_backend_buffer_view(span.parent, span.offset, span.size));
        if (view) { result.push_back(std::move(view)); }
    }
    return result;
}

bool llama_kv_cache::get_v_transposed() const {
    return v_trans;
}

void llama_kv_cache::scratch_cancel() {
    if (scratch.cancel) {
        auto cancel = scratch.cancel;
        auto user = scratch.user;
        scratch.cancel = nullptr;
        cancel(user);
    }
}

void llama_kv_cache::scratch_release() {
    for (int32_t record : scratch.records) {
        GGML_ASSERT(sj_kvarn_ref[record] == 0);
    }
    sj_kvarn_free.insert(sj_kvarn_free.begin(), scratch.records.begin(), scratch.records.end());
    if (elastic_buf != nullptr && sj_kvarn_paged && !scratch.records.empty()) {
        // fork (ELASTICMEM): keep sj_kvarn_free descending after returning borrowed scratch records
        std::sort(sj_kvarn_free.begin(), sj_kvarn_free.end(), [](int32_t a, int32_t b) { return a > b; });
        elastic_map_capped = false;
    }
    scratch = {};
}

bool llama_kv_cache::scratch_safe(uint32_t n_tokens) const {
    if (!scratch.user) {
        return true;
    }
    if (get_has_shift() || !sc_info.empty()) {
        return false;
    }
    const uint64_t guard = (uint64_t) n_tokens + scratch.guard_tokens;
    if (sj_kvarn_paged) {
        return sj_kvarn_free.size() >= (guard / sj_kvarn.group + n_stream + 1) &&
                (sj_kvarn_free.size() + scratch.records.size()) * scratch.record_bytes >= scratch.min_free_bytes;
    }
    size_t free_bytes = 0;
    for (uint32_t s = 0; s < n_stream; ++s) {
        const uint64_t end = v_cells[s].used_max_p1() + guard;
        if (sj_kvarn.enabled()) {
            if (end > (uint64_t) sj_kvarn.sink + (uint64_t) scratch.first_group * sj_kvarn.group) {
                return false;
            }
            const uint64_t groups = std::min<uint64_t>(sj_kvarn_n_groups, (end + sj_kvarn.group - 1) / sj_kvarn.group);
            free_bytes += (sj_kvarn_n_groups - groups) * scratch.record_bytes;
        } else if (!scratch.limits.empty() && end > scratch.limits[s]) {
            return false;
        }
    }
    if (!sj_kvarn.enabled() && scratch.min_free_bytes) {
        for (const auto & layer : layers) {
            for (auto * tensor : {layer.k, v_trans ? nullptr : layer.v}) {
                if (!tensor || !tensor->buffer || ggml_backend_buffer_get_type(tensor->buffer) != scratch.buft) {
                    continue;
                }
                for (uint32_t s = 0; s < n_stream; ++s) {
                    const uint64_t end = std::min<uint64_t>(tensor->ne[1], v_cells[s].used_max_p1() + guard);
                    free_bytes += (tensor->ne[1] - end) * tensor->nb[1];
                }
            }
        }
    }
    return free_bytes >= scratch.min_free_bytes;
}

std::vector<ggml_backend_buffer_ptr> llama_kv_cache::scratch_borrow(
        ggml_backend_buffer_type_t buft, size_t chunk_bytes, size_t max_chunks, size_t min_free_bytes,
        uint32_t guard_tokens, void (*cancel)(void *), void * user) {
    std::vector<ggml_backend_buffer_ptr> result;
    // fork (Q4ARCH-G4): match GGML_VBUFFER_MAX_CHUNKS=32 so mixed KV-tail loans span all Qwen4 KV layers
    if (scratch.user || !cancel || !user || chunk_bytes == 0 || max_chunks == 0 || max_chunks > 32 ||
            other || kv_stream_runtime.runtime || n_swa || get_has_shift() || !sc_info.empty() || idx_ring_rows > 0 || vmm_pool_on() || sj_lazy_on() || elastic_idx_on()) {
        return result;
    }
    const size_t alignment = ggml_backend_buft_get_alignment(buft);
    if (chunk_bytes > SIZE_MAX - alignment || guard_tokens > UINT32_MAX - 512) {
        return result;
    }
    chunk_bytes = GGML_PAD(chunk_bytes, alignment);
    const uint64_t guard = (uint64_t) guard_tokens + 512;
    struct region {
        ggml_tensor * tensor;
        size_t offset;
        size_t size;
        uint32_t stream;
        uint32_t first_group;
    };
    std::vector<region> regions;
    size_t free_bytes = 0;
    size_t record_bytes = 0;
    uint32_t group_first = sj_kvarn_n_groups;
    if (sj_kvarn.enabled()) {
        if (sj_kvarn_paged) {
            // All layers use the same physical record IDs. Borrow one free suffix across those layers.
            while (group_first && sj_kvarn_ref[group_first - 1] == 0) {
                --group_first;
            }
        } else {
            const uint64_t end = v_cells[0].used_max_p1() + guard;
            const uint64_t groups = (end + sj_kvarn.group - 1) / sj_kvarn.group;
            group_first = (uint32_t) std::min<uint64_t>(groups, sj_kvarn_n_groups);
        }
        for (const auto & layer : layers) {
            auto * tensor = layer.body;
            if (!tensor || !tensor->buffer || ggml_backend_buffer_get_type(tensor->buffer) != buft) {
                continue;
            }
            const size_t stride = (size_t) hparams.n_head_kv(layer.il) * layer.sj_kvarn_rec_bytes;
            record_bytes += stride;
            // fork (WIN0LOAN): an elastic pool lends only its mapped pages
            const uint32_t g_end = is_elastic_buf(tensor->buffer) ? std::min(sj_kvarn_n_groups, elastic_n_groups) : sj_kvarn_n_groups;
            const size_t size = g_end > group_first ? (g_end - group_first) * stride : 0;
            regions.push_back({tensor, group_first * stride, size, 0, group_first});
            free_bytes += size;
        }
    } else {
        for (const auto & layer : layers) {
            // A transposed V tensor has no contiguous position suffix.
            for (auto * tensor : {layer.k, v_trans ? nullptr : layer.v}) {
                if (!tensor || !tensor->buffer || ggml_backend_buffer_get_type(tensor->buffer) != buft) {
                    continue;
                }
                for (uint32_t s = 0; s < n_stream; ++s) {
                    const uint64_t first = std::min<uint64_t>(tensor->ne[1], v_cells[s].used_max_p1() + guard);
                    const size_t size = (tensor->ne[1] - first) * tensor->nb[1];
                    regions.push_back({tensor, s * tensor->nb[2] + first * tensor->nb[1], size, s, UINT32_MAX});
                    free_bytes += size;
                }
            }
        }
    }
    if (free_bytes < min_free_bytes) {
        return result;
    }
    std::vector<uint32_t> limits(n_stream, UINT32_MAX);
    uint32_t reserved_first = sj_kvarn_n_groups;
    // Spread chunks across layers before taking a second chunk from any region.
    for (size_t pass = 0; result.size() < max_chunks; ++pass) {
        bool found = false;
        for (const auto & region : regions) {
            auto * tensor = region.tensor;
            auto * parent = tensor->buffer;
            const size_t base = (char *) tensor->data - (char *) ggml_backend_buffer_get_base(parent);
            const size_t end = base + region.offset + region.size;
            const size_t aligned_end = end - end % alignment;
            if (aligned_end <= base + region.offset ||
                    pass >= (aligned_end - (base + region.offset)) / chunk_bytes) {
                continue;
            }
            const size_t start = aligned_end - (pass + 1) * chunk_bytes;
            ggml_backend_buffer_ptr view(ggml_backend_buffer_view(parent, start, chunk_bytes));
            if (!view) {
                continue;
            }
            result.push_back(std::move(view));
            if (sj_kvarn.enabled()) {
                const size_t stride = (size_t) ggml_nbytes(tensor) / sj_kvarn_n_groups;
                reserved_first = std::min<uint32_t>(reserved_first, (start - base) / stride);
            } else {
                limits[region.stream] = std::min<uint32_t>(limits[region.stream],
                        (start - base - region.stream * tensor->nb[2]) / tensor->nb[1]);
            }
            found = true;
            if (result.size() == max_chunks) {
                break;
            }
        }
        if (!found) {
            break;
        }
    }
    if (result.empty()) {
        return result;
    }
    scratch.cancel = cancel;
    scratch.user = user;
    scratch.guard_tokens = guard_tokens + 512;
    scratch.min_free_bytes = min_free_bytes;
    scratch.record_bytes = record_bytes;
    scratch.buft = buft;
    if (sj_kvarn.enabled()) {
        scratch.first_group = reserved_first;
        if (sj_kvarn_paged) {
            auto & free = sj_kvarn_free;
            for (auto it = free.begin(); it != free.end();) {
                if ((uint32_t) *it >= reserved_first) {
                    scratch.records.push_back(*it);
                    it = free.erase(it);
                } else {
                    ++it;
                }
            }
        }
    } else {
        scratch.limits = std::move(limits);
    }
    LLAMA_LOG_INFO("%s: borrowed %zu x %.3f MiB from unused KV (%.3f MiB free, floor %.3f MiB)\n", __func__,
            result.size(), chunk_bytes / 1048576.0, free_bytes / 1048576.0, min_free_bytes / 1048576.0);
    return result;
}

// fork (UBSTEP): the regions of scratch_borrow above, measured only (no state change)
std::vector<size_t> llama_kv_cache::scratch_tails(ggml_backend_buffer_type_t buft, uint32_t guard_tokens, const char ** why) const {
    std::vector<size_t> tails;
    const char * reason = nullptr;
    if (scratch.user) {
        reason = "the KV tail is already lent";
    } else if (other) {
        reason = "KV cells shared with another cache";
    } else if (kv_stream_runtime.runtime) {
        reason = "block KV streaming";
    } else if (vmm_pool_on() || sj_lazy_on() || elastic_idx_on()) {
        reason = "VMM-backed KV pool";
    } else if (n_swa) {
        reason = "sliding-window cache";
    } else if (idx_ring_rows > 0) {
        reason = "rolling indexer ring";
    } else if (get_has_shift() || !sc_info.empty()) {
        reason = "a KV shift or copy is pending";
    } else if (guard_tokens > UINT32_MAX - 512) {
        reason = "guard too large";
    }
    if (reason) {
        if (why) { *why = reason; }
        return tails;
    }
    const size_t alignment = ggml_backend_buft_get_alignment(buft);
    const uint64_t guard = (uint64_t) guard_tokens + 512;
    auto add = [&](const ggml_tensor * tensor, size_t offset, size_t size) {
        const size_t base = (const char *) tensor->data - (const char *) ggml_backend_buffer_get_base(tensor->buffer);
        const size_t end = base + offset + size;
        const size_t aligned_end = end - end % alignment;
        tails.push_back(aligned_end > base + offset ? aligned_end - (base + offset) : 0);
    };
    if (sj_kvarn.enabled()) {
        uint32_t group_first = sj_kvarn_n_groups;
        if (sj_kvarn_paged) {
            while (group_first && sj_kvarn_ref[group_first - 1] == 0) {
                --group_first;
            }
        } else {
            const uint64_t end = v_cells[0].used_max_p1() + guard;
            const uint64_t groups = (end + sj_kvarn.group - 1) / sj_kvarn.group;
            group_first = (uint32_t) std::min<uint64_t>(groups, sj_kvarn_n_groups);
        }
        for (const auto & layer : layers) {
            const auto * tensor = layer.body;
            if (!tensor || !tensor->buffer || ggml_backend_buffer_get_type(tensor->buffer) != buft) {
                continue;
            }
            const size_t stride = (size_t) hparams.n_head_kv(layer.il) * layer.sj_kvarn_rec_bytes;
            const uint32_t g_end = is_elastic_buf(tensor->buffer) ? std::min(sj_kvarn_n_groups, elastic_n_groups) : sj_kvarn_n_groups;
            add(tensor, group_first * stride, g_end > group_first ? (g_end - group_first) * stride : 0);
        }
    } else {
        for (const auto & layer : layers) {
            for (const auto * tensor : {layer.k, v_trans ? nullptr : layer.v}) {
                if (!tensor || !tensor->buffer || ggml_backend_buffer_get_type(tensor->buffer) != buft) {
                    continue;
                }
                for (uint32_t s = 0; s < n_stream; ++s) {
                    const uint64_t first = std::min<uint64_t>(tensor->ne[1], v_cells[s].used_max_p1() + guard);
                    add(tensor, s * tensor->nb[2] + first * tensor->nb[1], (tensor->ne[1] - first) * tensor->nb[1]);
                }
            }
        }
    }
    if (tails.empty() && why) {
        *why = "no KV layer in this buffer type";
    }
    return tails;
}

const llama_kv_cells & llama_kv_cache::get_cells(llama_seq_id seq_id) const {
    GGML_ASSERT(seq_id >= 0 && (size_t) seq_id < seq_to_stream.size());

    return v_cells[seq_to_stream[seq_id]];
}

uint32_t llama_kv_cache::get_stream(llama_seq_id seq_id) const {
    GGML_ASSERT(seq_id >= 0 && (size_t) seq_id < seq_to_stream.size());

    return seq_to_stream[seq_id];
}

// NEONKERN: LLAMA_NK_KV_PAD=1|N (unset/0 -> base 256; the arch-defaults table sets 4096 for the Inkling family, common/arch-defaults.cpp): coarser n_kv padding step during deep-context
// full-attention decode (swa_type == NONE, n_tps <= 32, used >= 4096) to reduce 256-token graph rebuild and
// CUDA graph recapture spikes. =1 selects 2048 (8x fewer recaptures; stays <= 1 MiB upload ring even solo at 100K);
// explicit N >= 256 selects a multiple-of-256 step up to 16384 (e.g. 4096). Unset or =0 = exact base 256.
static bool llama_kv_q4p_mu_enabled() {
    auto is_on = [](const char * v) {
        if (!v || !*v) {
            return false;
        }
        return std::strcmp(v, "0") != 0 && std::strcmp(v, "off") != 0 && std::strcmp(v, "OFF") != 0 &&
               std::strcmp(v, "false") != 0 && std::strcmp(v, "FALSE") != 0 &&
               std::strcmp(v, "no") != 0 && std::strcmp(v, "NO") != 0;
    };
    const char * e = getenv("GGML_CUDA_Q4P_MU");
    if (e && *e) {
        return is_on(e);
    }
    return is_on(getenv("LLAMA_Q4P_MU"));
}

static std::pair<bool, uint32_t> llama_nk_kv_pad_env_cfg() {
    static const std::pair<bool, uint32_t> cfg = []() -> std::pair<bool, uint32_t> {
        const char * e = getenv("LLAMA_NK_KV_PAD");
        if (!e || !*e) {
            return { false, 0u };
        }
        const int v = atoi(e);
        if (v <= 0) {
            return { true, 0u };
        }
        if (v < 256) {
            return { true, 2048u };
        }
        const uint32_t clamped = (uint32_t) std::min(v, 16384);
        return { true, (clamped / 256u) * 256u };
    }();
    return cfg;
}

static uint32_t llama_nk_kv_pad_step_for(
        uint32_t n_stream,
        bool     sj_enabled,
        uint32_t sj_resident_cells,
        bool *   from_q4p_mu = nullptr) {
    const auto env = llama_nk_kv_pad_env_cfg();
    if (env.first) {
        if (from_q4p_mu) {
            *from_q4p_mu = false;
        }
        return env.second;
    }
    // [Q4P_MU] Restrict the automatic 2048-cell decode n_kv pad to multi-stream GPU-resident SJ-KVaRN
    // (n_stream > 1, resident_cells == 0), which runs fattn-sjkvarn-stream (non-stream-K). Single-user
    // (-np 1), F16 KV, and host-paged QSA CLOCK caches (resident_cells > 0 -> fattn-mma-sjkvarn stream_k)
    // keep the exact base 256-cell pad so stream-K block boundaries (iter_k = n_kv / nbatch_fa) never shift.
    if (llama_kv_q4p_mu_enabled() && n_stream > 1u && sj_enabled && sj_resident_cells == 0u) {
        if (from_q4p_mu) {
            *from_q4p_mu = true;
        }
        return 2048u;
    }
    if (from_q4p_mu) {
        *from_q4p_mu = false;
    }
    return 0u;
}

void llama_kv_cache::set_reserve_cap(uint32_t cells) {
    // a decode graph pads n_kv to the LLAMA_NK_KV_PAD step, so the cap is padded the same way
    const uint32_t step = std::max<uint32_t>(256u, nk_kv_pad_step());
    reserve_cap = ((cells + step - 1) / step) * step; // the step need not be a power of 2
}

uint32_t llama_kv_cache::nk_kv_pad_step() const {
    const llama_kv_cache * src = pad_peer ? pad_peer : this;
    return llama_nk_kv_pad_step_for(src->n_stream, src->sj_kvarn.enabled(), src->sj_kvarn.resident_cells);
}

uint32_t llama_kv_cache::nk_kv_pad_for(uint32_t used_max_p1, uint32_t n_tps) const {
    bool from_mu = false;
    const llama_kv_cache * src = pad_peer ? pad_peer : this;
    const uint32_t step = llama_nk_kv_pad_step_for(src->n_stream, src->sj_kvarn.enabled(), src->sj_kvarn.resident_cells, &from_mu);
    // SHORTCTX35: LLAMA_NK_KV_PAD_MIN=N lowers the used-cells floor below which decode keeps the base 256 pad (default 4096).
    // Below the floor every 256-cell n_kv crossing invalidates all per-width graph plan slots (one rebuild per width used).
    static const uint32_t pad_min_env = []() -> uint32_t {
        const char * e = getenv("LLAMA_NK_KV_PAD_MIN");
        if (!e || !*e) {
            return 4096u;
        }
        char * end = nullptr;
        const long v = strtol(e, &end, 10);
        // a non-number or negative value keeps the old floor (never silently turns the coarse pad on)
        return (end == e || *end != '\0' || v < 0) ? 4096u : (uint32_t) std::min<long>(v, 16384);
    }();
    const uint32_t min_used = from_mu ? 16384u : pad_min_env;
    if (step <= 256u || swa_type != LLAMA_SWA_TYPE_NONE || used_max_p1 < min_used || n_tps == 0u || n_tps > 32u) {
        return 256u;
    }
    static std::atomic<int> once_log{-1};
    if (llama_log_once(once_log)) {
        LLAMA_LOG_WARN("[NK_KV_PAD] active: decode n_kv pad=%u (LLAMA_NK_KV_PAD)\n", step);
    }
    return step;
}

static inline uint32_t nk_pad_up(uint32_t x, uint32_t n) {
    return (uint32_t) ((((uint64_t) x + n - 1u) / n) * n);
}

uint32_t llama_kv_cache::reserve_cells(uint32_t n_new) const {
    const uint32_t size = get_size();
    if (swa_type != LLAMA_SWA_TYPE_NONE) {
        return size;
    }
    // as get_n_kv(); with NEONKERN LLAMA_NK_KV_PAD a decode graph may pad n_kv to the coarser step, so the bound uses
    // that step too (it can never be below what get_n_kv() returns for the same cells)
    const uint32_t n_pad = std::max<uint32_t>(256u, nk_kv_pad_step());
    uint64_t result = 0;
    for (uint32_t s = 0; s < n_stream; ++s) {
        // new cells go to the first free cells from the head, so none lands past max(used end, head) + n_new
        const uint64_t end = (uint64_t) std::max(v_cells[s].used_max_p1(), v_heads[s]) + n_new;
        result = std::max<uint64_t>(result, std::min<uint64_t>(size, std::max<uint64_t>(n_pad, ((end + n_pad - 1) / n_pad) * n_pad)));
    }
    return (uint32_t) result;
}

uint32_t llama_kv_cache::get_n_kv(const slot_info & sinfo) const {
    uint32_t result = 0;

    // pad the n_kv value so that the graph remains constant across batches and can be reused
    // note: this also helps some backends with performance (f.ex https://github.com/ggml-org/llama.cpp/pull/16812#issuecomment-3455112220)
    const uint32_t n_tps = sinfo.empty() ? 0u : (uint32_t) sinfo.size_max();
    uint32_t max_pad = 256u;
    uint32_t max_used = 0u;

    for (uint32_t s = 0; s < sinfo.n_stream(); ++s) {
        const auto & cells = v_cells[sinfo.strm[s]];
        const uint32_t used_end = cells.used_max_p1();
        const uint32_t n_pad = nk_kv_pad_for(used_end, n_tps);
        max_pad = std::max(max_pad, n_pad);
        max_used = std::max(max_used, used_end);

        result = std::max(std::min(cells.size(), std::max(n_pad, nk_pad_up(used_end, n_pad))), result);
    }

    if (max_pad > 256u) {
        static const bool trace = [] {
            const char * e = getenv("GGML_CUDA_NK_TRACE");
            return e != nullptr && atoi(e) != 0;
        }();
        if (trace && nk_kv_pad_last_n_kv != result) {
            nk_kv_pad_last_n_kv = result;
            if (nk_kv_pad_trace_n < 32) {
                ++nk_kv_pad_trace_n;
                LLAMA_LOG_INFO("[NK_KV_PAD] cache=%p n_kv=%u (used=%u pad=%u n_tps=%u sj=%d)\n",
                        (const void *) this, result, max_used, max_pad, n_tps, sj_kvarn.enabled() ? 1 : 0);
            }
        }
    }

    return result;
}

// The ring of a sliding window has room for the window and one batch: with n_ubatch 4096 a token that sees 1,024 cells would read 5,120. Whole blocks of 256
// from the first visible cell on, always the same number, so the graph changes once every 256 tokens; all cells while the window goes round the end of the ring
uint32_t llama_kv_cache::window_view(const llama_ubatch & ubatch, const slot_info & sinfo, uint32_t & n_kv) const {
    static const bool on = [] {
        const char * e    = getenv("LLAMA_SWA_VIEW");
        const char * rows = getenv("LLAMA_KV_ROWS"); // lists of cells, read from the first cell of the cache on
        return e != nullptr && atoi(e) != 0 && (rows == nullptr || atoi(rows) == 0);
    }();
    const uint32_t n_view = GGML_PAD(n_swa + ubatch.n_tokens + 254, 256);
    if (!on || !window_view_ok || n_swa == 0 || swa_type != LLAMA_SWA_TYPE_STANDARD || n_swa_sink > 0 || ubatch.n_tokens == 0 || ubatch.n_tokens > 64 || ubatch.pos == nullptr ||
            n_kv < n_view + 256 || sinfo.empty() || sinfo.s0 != sinfo.s1 || sinfo.n_stream() != 1 || is_indexer || other != nullptr || v_trans || sj_kvarn.enabled() ||
            get_sj_src() != nullptr || hparams.use_alibi || kv_stream_runtime.runtime != nullptr || tree1seq_has_any()) {
        return 0;
    }
    const auto &      cells = v_cells[sinfo.strm[0]];
    const llama_pos * pos   = cells.pos_data();
    const llama_pos   lo    = std::max<llama_pos>(*std::min_element(ubatch.pos, ubatch.pos + ubatch.n_tokens) - (llama_pos) n_swa + 1, 0); // an empty cell has position -1
    const uint32_t    n     = std::min(cells.used_max_p1(), n_kv);
    uint32_t a = n, b = 0;
    for (uint32_t i = 0; i < n; ++i) {
        if (pos[i] >= lo) {
            a = std::min(a, i);
            b = i + 1;
        }
    }
    const uint32_t first = std::min(a/256*256, n_kv - n_view);
    if (a >= b || b > first + n_view) {
        return 0;
    }
    static std::atomic_flag logged = ATOMIC_FLAG_INIT;
    if (first > 0 && !logged.test_and_set(std::memory_order_relaxed)) {
        LLAMA_LOG_WARN("[SWA_VIEW] small batches attend to %u of the %u cells of a window of %u (LLAMA_SWA_VIEW=0 = all)\n", n_view, n_kv, n_swa);
    }
    n_kv = n_view;
    return first;
}

uint32_t llama_kv_cache::get_n_kv_bound(const slot_info_vec_t & sinfos, size_t i0, uint32_t extra) const {
    const uint32_t n_pad = 256; // as get_n_kv()
    uint32_t result = 0;
    for (size_t i = i0; i < sinfos.size(); ++i) {
        const auto & sinfo = sinfos[i];
        for (uint32_t s = 0; s < sinfo.n_stream(); ++s) {
            const auto & cells = v_cells[sinfo.strm[s]];
            uint64_t top = cells.used_max_p1();
            for (const uint32_t idx : sinfo.idxs[s]) {
                top = std::max<uint64_t>(top, uint64_t(idx) + 1);
            }
            top += extra;
            const uint64_t padded = std::max<uint64_t>(n_pad, (top + n_pad - 1) / n_pad * n_pad);
            result = std::max<uint32_t>(result, (uint32_t) std::min<uint64_t>(cells.size(), padded));
        }
    }
    return result;
}

uint32_t llama_kv_cache::get_n_kv_slices(const llama_ubatch & ubatch) {
    if (ubatch.n_seqs_unq == 1 || ubatch.is_ragged()) {
        return 1;
    }

    // each sequence set of an equal split is a single sequence
    if (ubatch.equal_seqs() && ubatch.n_seqs == ubatch.n_seqs_unq) {
        return ubatch.n_seqs;
    }

    // runs of equal length with a single sequence each, f.ex. one token per sequence or the drafts of several slots
    // there are n_seqs_unq runs, so each run has a different sequence
    if (ubatch.n_tokens % ubatch.n_seqs_unq == 0) {
        const uint32_t n_tps = ubatch.n_tokens/ubatch.n_seqs_unq;

        bool is_runs = true;
        for (uint32_t i = 0; i < ubatch.n_tokens && is_runs; ++i) {
            is_runs = ubatch.n_seq_id[i] == 1 && ubatch.seq_id[i][0] == ubatch.seq_id[i - i%n_tps][0];
        }

        if (is_runs) {
            return ubatch.n_seqs_unq;
        }
    }

    // cannot split into per-sequence slices - a single slice over the cells of all the sequences of the ubatch
    return 1;
}

// per slice: the sequences whose cells form the list of the slice and the min position of the cells that are not masked by the SWA
static std::vector<llama_kv_rows_slice> get_kv_rows_slices(const llama_ubatch & ubatch, uint32_t n_slices, uint32_t n_swa, llama_swa_type swa_type) {
    std::vector<llama_kv_rows_slice> res(n_slices);

    if (n_slices == 1) {
        res[0].seq_ids.assign(ubatch.seq_id_unq, ubatch.seq_id_unq + ubatch.n_seqs_unq);
    } else {
        const uint32_t n_tps = ubatch.n_tokens/n_slices;

        for (uint32_t s = 0; s < n_slices; ++s) {
            res[s].seq_ids = { ubatch.seq_id[s*n_tps][0] };
        }
    }

    // the cells below these positions are masked by the SWA for all tokens of the slice
    // only for SWA types that mask more cells as the token position grows
    if (n_swa == 0 || (swa_type != LLAMA_SWA_TYPE_STANDARD && swa_type != LLAMA_SWA_TYPE_CHUNKED)) {
        return res;
    }

    const uint32_t n_tps = ubatch.n_tokens/n_slices;

    for (uint32_t s = 0; s < n_slices; ++s) {
        llama_pos p = ubatch.pos[s*n_tps];
        for (uint32_t i = 1; i < n_tps; ++i) {
            p = std::min(p, ubatch.pos[s*n_tps + i]);
        }

        res[s].p_min = swa_type == LLAMA_SWA_TYPE_STANDARD ? p - (llama_pos) n_swa + 1 : (p/(llama_pos) n_swa)*(llama_pos) n_swa;
    }

    return res;
}

bool llama_kv_cache::kv_rows_supported() const {
    // the fork's KV paths have no kv_rows support: indexer caches never attend via kv_rows, SWA caches with attention
    // sinks cannot filter strictly by pos >= p_min without dropping [0, n_swa_sink), and SJ-KVaRN / block KV streaming /
    // TurboQuant K/V paths take contiguous n_kv cells; 0 rows keeps the dense mask.
    if (is_indexer || n_swa_sink > 0 || sj_kvarn.enabled() || get_sj_src() != nullptr || kv_stream_runtime.runtime != nullptr) {
        return false;
    }
    auto is_turbo = [](ggml_type t) {
        return t == GGML_TYPE_TURBO2_0 || t == GGML_TYPE_TURBO3_0 || t == GGML_TYPE_TURBO4_0 ||
               t == GGML_TYPE_TQ5_0    || t == GGML_TYPE_TQ6_0;
    };
    // per layer: TURBO_LAYER_ADAPTIVE and auto-asymmetric can give layers other types than the requested ones
    for (const auto & layer : layers) {
        if ((layer.k && is_turbo(layer.k->type)) || (layer.v && is_turbo(layer.v->type))) {
            return false;
        }
    }
    return !is_turbo(type_k()) && !is_turbo(type_v());
}

uint32_t llama_kv_cache::get_n_kv_rows(const llama_ubatch & ubatch) const {
    if (n_stream != 1) {
        return 0;
    }

    // fork: 0 (kv_rows off) on SJ-KVaRN, block KV streaming and TurboQuant/TQ K/V - see kv_rows_supported()
    if (!kv_rows_supported()) {
        return 0;
    }

    const uint32_t n_slices = get_n_kv_slices(ubatch);

    const auto & cells = v_cells[0];

    const uint32_t n_pad_cur = 256;

    uint32_t n_max = 0;

    const auto slices = get_kv_rows_slices(ubatch, n_slices, n_swa, swa_type);

    for (uint32_t s = 0; s < n_slices; ++s) {
        // a cell shared by several sequences of the slice is counted once per sequence, an upper bound is enough
        uint32_t n = 0;
        for (const llama_seq_id seq_id : slices[s].seq_ids) {
            n += slices[s].p_min < 0 ? cells.seq_n_cells(seq_id) : cells.seq_n_cells(seq_id, slices[s].p_min);
        }

        n_max = std::max(n_max, std::min(n, cells.used_max_p1()));
    }

    // pad like n_kv so that the graph can be reused
    // never 0 on a supported path (the fork's unsupported paths returned 0 above), 0 means that kv_rows are not used (f.ex. the sequences have no cells yet in a cache that shares the cells of another one)
    return std::min(std::max(n_pad_cur, GGML_PAD(n_max, n_pad_cur)), get_size());
}

ggml_tensor * llama_kv_cache::get_k(ggml_context * ctx, int32_t il, uint32_t n_kv, const slot_info & sinfo, uint32_t first) const {
    const int32_t ikv = map_layer_ids.at(il);

    auto * k = layers[ikv].k;

    const uint64_t n_embd_k_gqa = k->ne[0];

    if (sj_kvarn.enabled() || get_sj_src() != nullptr) { // SJMTP: a drafter reads the shared SJ rows the same way
        // the attention op walks positions itself (op_params n_kv_pad); hand it the whole sink + ring
        // (one stream per sequence: the streams s0..s1 of the ubatch, build_attn_mha runs one FA node per stream)
        const uint32_t head_k = hparams.n_embd_head_k(il);
        const uint64_t n_rows = k->ne[1];
        const uint32_t ns     = sinfo.s1 - sinfo.s0 + 1;
        return ggml_view_4d(ctx, k,
                head_k, hparams.n_head_kv(il), n_rows, ns,
                ggml_row_size(k->type, head_k),
                ggml_row_size(k->type, n_embd_k_gqa),
                k->nb[2], k->nb[2]*sinfo.s0);
    }

    // For turbo-padded caches, n_embd_k_gqa may be larger than hparams value
    const bool k_is_turbo = (k->type == GGML_TYPE_TURBO3_0 || k->type == GGML_TYPE_TURBO4_0 || k->type == GGML_TYPE_TURBO2_0 || k->type == GGML_TYPE_TQ6_0 || k->type == GGML_TYPE_TQ5_0);
    if (k_is_turbo) {
        assert(n_embd_k_gqa >= hparams.n_embd_k_gqa(il));
    } else {
        assert(n_embd_k_gqa == hparams.n_embd_k_gqa(il));
    }

    // Use padded head_dim for turbo types so the full padded data is returned
    const uint32_t head_k = hparams.n_embd_head_k(il);
    const uint32_t head_k_eff = (k_is_turbo && head_k % 128 != 0)
        ? ((head_k + 127) / 128) * 128 : head_k;

    const uint32_t ns = sinfo.s1 - sinfo.s0 + 1;

    return ggml_view_4d(ctx, k,
            head_k_eff, hparams.n_head_kv(il), n_kv, ns,
            ggml_row_size(k->type, head_k_eff),
            k->nb[1],
            k->nb[2],
            k->nb[2]*sinfo.s0 + k->nb[1]*first);
}

ggml_tensor * llama_kv_cache::get_v(ggml_context * ctx, int32_t il, uint32_t n_kv, const slot_info & sinfo, uint32_t first) const {
    const int32_t ikv = map_layer_ids.at(il);

    auto * v = layers[ikv].v;

    const uint64_t kv_size      = get_size();
    const uint64_t n_embd_v_gqa = v->ne[0];

    if (sj_kvarn.enabled() || get_sj_src() != nullptr) { // SJMTP: a drafter reads the shared SJ rows the same way
        const uint32_t head_v = hparams.n_embd_head_v(il);
        const uint64_t n_rows = v->ne[1];
        const uint32_t ns     = sinfo.s1 - sinfo.s0 + 1;
        return ggml_view_4d(ctx, v,
                head_v, hparams.n_head_kv(il), n_rows, ns,
                ggml_row_size(v->type, head_v),
                ggml_row_size(v->type, n_embd_v_gqa),
                v->nb[2], v->nb[2]*sinfo.s0);
    }

    // [TAG_V_CACHE_VARIABLE] — for turbo-padded V, cache may be larger
    assert(n_embd_v_gqa >= hparams.n_embd_v_gqa(il));

    // Use padded head_dim for turbo types
    const bool v_is_turbo = (v->type == GGML_TYPE_TURBO3_0 || v->type == GGML_TYPE_TURBO4_0 || v->type == GGML_TYPE_TURBO2_0 || v->type == GGML_TYPE_TQ6_0 || v->type == GGML_TYPE_TQ5_0);
    const uint32_t head_v = hparams.n_embd_head_v(il);
    const uint32_t head_v_eff = (v_is_turbo && head_v % 128 != 0)
        ? ((head_v + 127) / 128) * 128 : head_v;

    const uint32_t ns = sinfo.s1 - sinfo.s0 + 1;

    if (!v_trans) {
        // note: v->nb[1] <= v->nb[2]
        return ggml_view_4d(ctx, v,
                head_v_eff, hparams.n_head_kv(il), n_kv, ns,
                ggml_row_size(v->type, head_v_eff),                      // v->nb[1]
                v->nb[1],                                                // v->nb[2]
                v->nb[2],                                                // v->nb[3]
                v->nb[2]*sinfo.s0 + v->nb[1]*first);
    }

    GGML_ASSERT(first == 0);
    // note: v->nb[1] > v->nb[2]
    return ggml_view_4d(ctx, v,
            n_kv, hparams.n_head_kv(il), head_v_eff, ns,
            ggml_row_size(v->type, kv_size*head_v_eff),              // v->nb[1]
            ggml_row_size(v->type, kv_size),                         // v->nb[2]
            ggml_row_size(v->type, kv_size*n_embd_v_gqa),            // v->nb[3]
            ggml_row_size(v->type, kv_size*n_embd_v_gqa)*sinfo.s0);
}

static bool is_type_scaled(ggml_type type) {
    return type == GGML_TYPE_F8_E4M3;
}

ggml_tensor * llama_kv_cache::get_k_scale(int32_t il) const {
    if (!is_type_scaled(type_k())) {
        return nullptr;
    }

    const int32_t ikv = map_layer_ids.at(il);

    return layers[ikv].k_scale;
}

ggml_tensor * llama_kv_cache::get_v_scale(int32_t il) const {
    if (!is_type_scaled(type_v())) {
        return nullptr;
    }

    const int32_t ikv = map_layer_ids.at(il);

    return layers[ikv].v_scale;
}

ggml_tensor * llama_kv_cache::cpy_k(ggml_context * ctx, ggml_tensor * k_cur, ggml_tensor * k_idxs, int32_t il, const slot_info & sinfo) const {
    GGML_UNUSED(sinfo);

    const int32_t ikv = map_layer_ids.at(il);

    ggml_tensor * k = layers[ikv].k;

    int64_t n_embd_head = k_cur->ne[0];
    const int64_t n_head      = k_cur->ne[1];
    const int64_t n_tokens    = k_cur->ne[2];

    // Turbo zero-padding: pad each head to next multiple of 128 before merging dims.
    // k_cur shape here is (n_embd_head, n_head, n_tokens).
    // ggml_pad pads ne[0] with zeros — exactly what we need per-head.
    const bool k_is_turbo = (k->type == GGML_TYPE_TURBO3_0 || k->type == GGML_TYPE_TURBO4_0 || k->type == GGML_TYPE_TURBO2_0 || k->type == GGML_TYPE_TQ6_0 || k->type == GGML_TYPE_TQ5_0);
    const bool k_needs_pad = k_is_turbo && (n_embd_head % 128 != 0);
    if (k_needs_pad) {
        const int64_t pad_amount = ((n_embd_head + 127) / 128) * 128 - n_embd_head;
        k_cur = ggml_pad(ctx, k_cur, pad_amount, 0, 0, 0);
        n_embd_head = k_cur->ne[0];  // now 128-aligned
    }

    int64_t n_embd_gqa = n_embd_head * n_head;

    // we can merge dims 0 and 1
    // TODO: add ggml helper function for this?
    GGML_ASSERT(ggml_row_size(k_cur->type, n_embd_head) == k_cur->nb[1]);

    k_cur = ggml_view_2d(ctx, k_cur, n_embd_gqa, n_tokens, k_cur->nb[2], 0);

    const int64_t n_stream = k->ne[2];

    if (n_stream > 1) {
        // SJ-KVaRN: a stream holds sink + ring rows, not kv_size cells
        const int64_t kv_size = sj_kvarn.enabled() ? (int64_t) sj_kvarn_kv_rows :
                (idx_ring_rows > 0 ? (int64_t) idx_ring_rows : (int64_t) get_size());

        assert(n_embd_gqa == k->ne[0]);
        assert(kv_size    == k->ne[1]);

        // merge the buffer across all streams because the idxs are global
        if (!(sj_kvarn.enabled() && k->nb[2] != k->nb[1]*k->ne[1])) {
            if (k->nb[1] == ggml_row_size(k->type, n_embd_gqa)) {
                k = ggml_reshape_2d(ctx, k, n_embd_gqa, kv_size*n_stream);
            } else {
                GGML_ASSERT(k->nb[2] == (size_t) kv_size * k->nb[1]);
                k = ggml_view_2d(ctx, k, n_embd_gqa, kv_size*n_stream, k->nb[1], 0);
            }
        }
    }

    // store the current K values into the cache
    // INKKV candidate A on the TQ6 ring (LLAMA_INKKV_KUNROT=2): K is written raw (no WHT), V keeps the fused rotation
    ggml_tensor * result = sj_kvarn_fused_rot_on && !sj_kvarn_kunrot_on ? ggml_set_rows_sj_kvarn_rot(ctx, k, k_cur, k_idxs, sj_kvarn_rot_group())
        : (sj_kvarn.enabled() && k->type == GGML_TYPE_TQ6_0)
        ? ggml_set_rows_tq6_rotated(ctx, k, k_cur, k_idxs) : ggml_set_rows(ctx, k, k_cur, k_idxs);

    if (sj_kvarn.enabled()) {
        const bool padded_3d = n_stream > 1 && k->ne[2] > 1;
        if (sj_kvarn.sink_type == GGML_TYPE_F16) {
            result->op_params[2] = sj_kvarn.sink;
            result->op_params[3] = sj_kvarn.sink + sj_kvarn_cap;
            result->op_params[4] = (!padded_3d && n_stream > 1) ? (int32_t) sj_kvarn_kv_rows : 0; // rows per stream (0: one stream or 3D padded)
        }
        // only the kernels with an F16 sink or the rotation inside read this; a store without op params goes with its partner in one launch
        if (padded_3d && (sj_kvarn.sink_type == GGML_TYPE_F16 || sj_kvarn_fused_rot_on)) {
            result->op_params[5] = (int32_t) sj_kvarn_kv_rows;
        }
    }

    // For turbo: store WHT group size in op_params so the CUDA kernel knows.
    // With zero-padding, all groups are always full 128-element WHT groups.
    if (k_is_turbo) {
        int32_t wht_group = 128;  // always 128 with padding
        memcpy(result->op_params, &wht_group, sizeof(int32_t));
    }

    return result;
}

ggml_tensor * llama_kv_cache::cpy_v(ggml_context * ctx, ggml_tensor * v_cur, ggml_tensor * v_idxs, int32_t il, const slot_info & sinfo) const {
    GGML_UNUSED(sinfo);

    const int32_t ikv = map_layer_ids.at(il);

    auto * v = layers[ikv].v;

    int64_t n_embd_head = v_cur->ne[0];
    const int64_t n_head      = v_cur->ne[1];
    const int64_t n_tokens    = v_cur->ne[2];

    // Turbo zero-padding: pad V head_dim to next multiple of 128
    const bool v_is_turbo = (v->type == GGML_TYPE_TURBO3_0 || v->type == GGML_TYPE_TURBO4_0 || v->type == GGML_TYPE_TURBO2_0 || v->type == GGML_TYPE_TQ6_0 || v->type == GGML_TYPE_TQ5_0);
    const bool v_needs_pad = v_is_turbo && (n_embd_head % 128 != 0);
    if (v_needs_pad) {
        const int64_t pad_amount = ((n_embd_head + 127) / 128) * 128 - n_embd_head;
        v_cur = ggml_pad(ctx, v_cur, pad_amount, 0, 0, 0);
        n_embd_head = v_cur->ne[0];  // now 128-aligned
    }

    int64_t n_embd_gqa = n_embd_head * n_head;

    // we can merge dims 0 and 1
    GGML_ASSERT(ggml_row_size(v_cur->type, n_embd_head) == v_cur->nb[1]);

    const int64_t n_stream = v->ne[2];

    // take this branch when FA is enabled (the V cache is not transposed)
    if (!v_trans) {
        v_cur = ggml_view_2d(ctx, v_cur, n_embd_gqa, n_tokens, v_cur->nb[2], 0);

        if (n_stream > 1) {
            const int64_t kv_size = sj_kvarn.enabled() ? (int64_t) sj_kvarn_kv_rows : (int64_t) get_size();

            assert(n_embd_gqa == v->ne[0]);
            assert(kv_size    == v->ne[1]);

            // merge the buffer across all streams because the idxs are global
            if (!(sj_kvarn.enabled() && v->nb[2] != v->nb[1]*v->ne[1])) {
                if (v->nb[1] == ggml_row_size(v->type, n_embd_gqa)) {
                    v = ggml_reshape_2d(ctx, v, n_embd_gqa, kv_size*n_stream);
                } else {
                    GGML_ASSERT(v->nb[2] == (size_t) kv_size * v->nb[1]);
                    v = ggml_view_2d(ctx, v, n_embd_gqa, kv_size*n_stream, v->nb[1], 0);
                }
            }
        }

        ggml_tensor * result = sj_kvarn_fused_rot_on ? ggml_set_rows_sj_kvarn_rot(ctx, v, v_cur, v_idxs, sj_kvarn_rot_group())
            : (sj_kvarn.enabled() && v->type == GGML_TYPE_TQ6_0)
            ? ggml_set_rows_tq6_rotated(ctx, v, v_cur, v_idxs) : ggml_set_rows(ctx, v, v_cur, v_idxs);
        if (sj_kvarn.enabled()) {
            const bool padded_3d = n_stream > 1 && v->ne[2] > 1;
            if (sj_kvarn.sink_type == GGML_TYPE_F16) {
                result->op_params[2] = sj_kvarn.sink;
                result->op_params[3] = sj_kvarn.sink + sj_kvarn_cap;
                result->op_params[4] = (!padded_3d && n_stream > 1) ? (int32_t) sj_kvarn_kv_rows : 0; // rows per stream (0: one stream or 3D padded)
            }
            if (padded_3d && (sj_kvarn.sink_type == GGML_TYPE_F16 || sj_kvarn_fused_rot_on)) {
                result->op_params[5] = (int32_t) sj_kvarn_kv_rows;
            }
        }
        // With zero-padding, all groups are always full 128-element WHT groups
        if (v_is_turbo) {
            int32_t wht_group = 128;  // always 128 with padding
            memcpy(result->op_params, &wht_group, sizeof(int32_t));
        }
        return result;
    }

    if (ggml_row_size(v_cur->type, n_embd_gqa) == v_cur->nb[2]) {
        // we can merge dims 0, 1 and 2
        v_cur = ggml_reshape_2d(ctx, v_cur, n_embd_gqa, n_tokens);
    } else {
        // otherwise -> make a copy to get contiguous data
        v_cur = ggml_cont_2d   (ctx, v_cur, n_embd_gqa, n_tokens);
    }

    // [TAG_V_CACHE_VARIABLE]
    if (n_embd_gqa < v->ne[0]) {
        v_cur = ggml_pad(ctx, v_cur, v->ne[0] - n_embd_gqa, 0, 0, 0);
    }

    // in this branch the v_idxs are constructed in such a way that each row is a single head element
    ggml_tensor * v_view = ggml_reshape_2d(ctx, v, 1, ggml_nelements(v));

    v_cur = ggml_reshape_2d(ctx, v_cur, 1, ggml_nelements(v_cur));

    return ggml_set_rows(ctx, v_view, v_cur, v_idxs);
}

ggml_tensor * llama_kv_cache::build_input_k_idxs(ggml_context * ctx, const llama_ubatch & ubatch) const {
    const uint32_t n_tokens = ubatch.n_tokens;

    ggml_tensor * k_idxs = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, n_tokens);

    ggml_set_input(k_idxs);
    ggml_set_name(k_idxs, "attn_inp_k_idxs");

    return k_idxs;
}

ggml_tensor * llama_kv_cache::build_input_v_idxs(ggml_context * ctx, const llama_ubatch & ubatch) const {
    const uint32_t n_tokens = ubatch.n_tokens;

    ggml_tensor * v_idxs;

    if (!v_trans) {
        v_idxs = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, n_tokens);
    } else {
        v_idxs = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, n_tokens*hparams.n_embd_v_gqa_max());
    }

    ggml_set_input(v_idxs);
    ggml_set_name(v_idxs, "attn_inp_v_idxs");

    return v_idxs;
}

std::vector<ggml_tensor *> llama_kv_cache::get_k_rot() const {
    std::vector<ggml_tensor *> res(hparams.n_layer_all, nullptr);
    for (const auto & [il, idx] : map_layer_ids) {
        res[il] = layers[idx].k_rot;
    }
    return res;
}

std::vector<ggml_tensor *> llama_kv_cache::get_v_rot() const {
    std::vector<ggml_tensor *> res(hparams.n_layer_all, nullptr);
    for (const auto & [il, idx] : map_layer_ids) {
        res[il] = layers[idx].v_rot;
    }
    return res;
}

void llama_kv_cache::set_input_k_idxs(ggml_tensor * dst, const llama_ubatch * ubatch, const slot_info & sinfo) const {
    const uint32_t n_tokens = ubatch->n_tokens;
    GGML_ASSERT(n_tokens == (int64_t) sinfo.n_tokens());

    GGML_ASSERT(ggml_backend_buffer_is_host(dst->buffer));
    int64_t * data = (int64_t *) dst->data;

    if (sj_kvarn.enabled()) {
        if (n_stream == 1) {
            for (uint32_t i = 0; i < n_tokens; ++i) {
                data[i] = sj_kvarn_ring_row(sinfo.idxs[0][i]);
            }
            return;
        }
        for (uint32_t s = 0; s < sinfo.n_stream(); ++s) {
            const int64_t offs = (int64_t) sinfo.strm[s]*sj_kvarn_kv_rows;
            const uint32_t n_s = sinfo.size_s(s), i0 = sinfo.off_s(s); // LLAMA_VERIFY_RAGGED: per-stream rows
            for (uint32_t i = 0; i < n_s; ++i) {
                const uint32_t j = i0 + i;
                data[j] = offs + sj_kvarn_ring_row(sinfo.idxs[s][i]);
            }
        }
        if (cow_forked) {
            cow_detach_rows(data, n_tokens, sj_kvarn_kv_rows);
        }
        return;
    }

    const uint32_t row_stride = idx_ring_rows > 0 ? idx_ring_rows : get_size();
    for (uint32_t s = 0; s < sinfo.n_stream(); ++s) {
        const int64_t offs = (int64_t) sinfo.strm[s]*row_stride;
        const uint32_t n_s = sinfo.size_s(s), i0 = sinfo.off_s(s);

        for (uint32_t i = 0; i < n_s; ++i) {
            const uint32_t cell = sinfo.idxs[s][i];
            data[i0 + i] = offs + (idx_ring_rows > 0 ? (cell % idx_ring_rows) : cell);
        }
    }

    if (cow_forked) {
        cow_detach_rows(data, n_tokens, row_stride);
    }

    if (kv_stream_runtime.runtime != nullptr) {
        GGML_ASSERT(kv_stream_runtime.mark_dirty_rows_fn != nullptr);
        const bool marked = kv_stream_runtime.mark_dirty_rows_fn(
            kv_stream_runtime.runtime, data, n_tokens);
        GGML_ASSERT(marked);
    }
}

void llama_kv_cache::cow_detach_rows(const int64_t * rows, uint32_t count, uint32_t rows_per_stream) const {
    // Detach the rows SET_ROWS will touch before submitting GPU work. K and V
    // share index values in this layout; an F16 sink also has a mirror write.
    for (const auto & layer : layers) {
        for (auto * tensor : {layer.k, layer.v}) {
            if (!tensor) {
                continue;
            }
            auto * buf = tensor->buffer;
            const size_t page = cow_page(buf);
            if (!page) {
                continue;
            }
            const auto * base = (char *) ggml_backend_buffer_get_base(buf);
            const size_t offset = (char *) tensor->data - base;
            size_t previous = SIZE_MAX;
            for (uint32_t i = 0; i < count; ++i) {
                const size_t row = rows[i] % rows_per_stream;
                const size_t stream = offset + (rows[i] / rows_per_stream)*tensor->nb[2];
                const size_t write = stream + row*tensor->nb[1];
                const size_t first = write/page;
                const size_t last = (write + tensor->nb[1] - 1)/page;
                if ((first != previous || first != last) && !cow_detach(buf, write, tensor->nb[1])) {
                    throw std::runtime_error("unable to detach CUDA KV pages before decode");
                }
                previous = last;
                if (sj_kvarn.enabled() && sj_kvarn.sink_type == GGML_TYPE_F16 && row < sj_kvarn.sink) {
                    const size_t mirror_row_bytes = tensor->ne[0]*sizeof(ggml_fp16_t);
                    const size_t mirror = stream + (sj_kvarn.sink + sj_kvarn_cap)*tensor->nb[1] + row*mirror_row_bytes;
                    if (!cow_detach(buf, mirror, mirror_row_bytes)) {
                        throw std::runtime_error("unable to detach CUDA KV sink mirror before decode");
                    }
                }
            }
        }
    }
}

llama_seq_id llama_kv_cache::prepare_cow_writes(const slot_info_vec_t & slots) {
    if (!cow_forked) {
        return -1;
    }
    const uint32_t stride = sj_kvarn.enabled() ? sj_kvarn_kv_rows : idx_ring_rows;
    GGML_ASSERT(stride > 0);
    std::vector<int64_t> rows;
    for (const auto & slot : slots) {
        for (size_t s = 0; s < slot.n_stream(); ++s) {
            const llama_seq_id stream = slot.strm[s];
            rows.clear();
            for (uint32_t cell : slot.idxs[s]) {
                const uint32_t row = sj_kvarn.enabled() ? sj_kvarn_ring_row(cell) : cell % stride;
                rows.push_back((int64_t) stream*stride + row);
            }
            try {
                cow_detach_rows(rows.data(), rows.size(), stride);
            } catch (const std::runtime_error & err) {
                LLAMA_LOG_WARN("%s: stream %d: %s\n", __func__, stream, err.what());
                return stream; // CoW is restricted to one sequence per stream
            }
        }
    }
    return -1;
}

void llama_kv_cache::set_input_v_idxs(ggml_tensor * dst, const llama_ubatch * ubatch, const slot_info & sinfo) const {
    const uint32_t n_tokens = ubatch->n_tokens;
    GGML_ASSERT(n_tokens == (int64_t) sinfo.n_tokens());

    GGML_ASSERT(ggml_backend_buffer_is_host(dst->buffer));
    int64_t * data = (int64_t *) dst->data;

    if (sj_kvarn.enabled()) {
        if (n_stream == 1) {
            for (uint32_t i = 0; i < n_tokens; ++i) {
                data[i] = sj_kvarn_ring_row(sinfo.idxs[0][i]);
            }
            return;
        }
        for (uint32_t s = 0; s < sinfo.n_stream(); ++s) {
            const int64_t offs = (int64_t) sinfo.strm[s]*sj_kvarn_kv_rows;
            const uint32_t n_s = sinfo.size_s(s), i0 = sinfo.off_s(s); // LLAMA_VERIFY_RAGGED: per-stream rows
            for (uint32_t i = 0; i < n_s; ++i) {
                const uint32_t j = i0 + i;
                data[j] = offs + sj_kvarn_ring_row(sinfo.idxs[s][i]);
            }
        }
        return;
    }

    if (!v_trans) {
        for (uint32_t s = 0; s < sinfo.n_stream(); ++s) {
            const int64_t offs = sinfo.strm[s]*get_size();
            const uint32_t n_s = sinfo.size_s(s), i0 = sinfo.off_s(s);

            for (uint32_t i = 0; i < n_s; ++i) {
                data[i0 + i] = offs + sinfo.idxs[s][i];
            }
        }
    } else {
        // note: the V cache is transposed when not using flash attention
        const int64_t kv_size = get_size();

        const int64_t n_embd_v_gqa = hparams.n_embd_v_gqa_max();

        for (uint32_t s = 0; s < sinfo.n_stream(); ++s) {
            const int64_t offs = sinfo.strm[s]*kv_size*n_embd_v_gqa;

            const uint32_t n_s = sinfo.size_s(s), i0 = sinfo.off_s(s);
            for (uint32_t i = 0; i < n_s; ++i) {
                for (uint32_t j = 0; j < n_embd_v_gqa; ++j) {
                    data[i0*n_embd_v_gqa + i*n_embd_v_gqa + j] = offs + j*kv_size + sinfo.idxs[s][i];
                }
            }
        }
    }
}

ggml_tensor * llama_kv_cache::build_input_sj_kvarn_desc(ggml_context * ctx, const llama_ubatch & ubatch) const {
    GGML_ASSERT(sj_kvarn.enabled());
    ggml_tensor * desc = n_stream == 1 ? ggml_new_tensor_1d(ctx, GGML_TYPE_I32, GGML_SJKVARN_DESC_N_ENTRIES)
        : ggml_new_tensor_2d(ctx, GGML_TYPE_I32, GGML_SJKVARN_DESC_N_ENTRIES + sj_kvarn_n_groups_seq, std::max<uint32_t>(1, ubatch.n_seqs_unq));
    ggml_set_input(desc);
    return desc;
}

static bool sj_kvarn_tile_skip_env() {
    static const bool on = [] {
        const char * e = getenv("GGML_SJKVARN_TILE_SKIP");
        return e != nullptr && atoi(e) != 0;
    }();
    static std::atomic<int> logged{-1}; // outside the static init: the muted --fit pass must not use it up
    if (on && llama_log_once(logged)) {
        // WARN: llama-server logs drop INFO lines, gates grep for this one
        LLAMA_LOG_WARN("%s: GGML_SJKVARN_TILE_SKIP=1: the SJ-KVaRN low-bit tile kernel skips body tiles masked -inf for every query column\n", __func__);
    }
    return on;
}

// [SWA_ARC] The strips of 16 cells of a sliding window's ring in which a query at position q_min or later may see a cell, as the shorter of two arcs: from the
// first to the last, or round the end of the used cells past the widest gap. first | count << 16, 0: not known
uint32_t llama_kv_cache::sj_kvarn_window_arc(uint32_t strm, llama_pos q_min) const {
    const auto & cells = v_cells[strm];
    const uint32_t n        = cells.used_max_p1();
    const uint32_t n_strips = (n + 15)/16;
    if (n_strips > 0x7fff) {
        return 0;
    }
    const llama_pos   lo  = std::max<llama_pos>(q_min - (llama_pos) n_swa + 1, 0); // an empty cell has position -1
    const llama_pos * pos = cells.pos_data();
    uint32_t first = n_strips, last = 0, gap = 0, behind = 0;
    for (uint32_t u = 0; u < n_strips; ++u) {
        bool live = false;
        for (uint32_t i = 16*u; i < std::min(n, 16*u + 16); ++i) {
            live |= pos[i] >= lo || (pos[i] >= 0 && pos[i] < (llama_pos) n_swa_sink);
        }
        if (!live) {
            continue;
        }
        if (first == n_strips) {
            first = u;
        } else if (u - last - 1 > gap) {
            gap    = u - last - 1;
            behind = u;
        }
        last = u;
    }
    if (first == n_strips) {
        return 0;
    }
    const uint32_t line = last - first + 1, round = n_strips - gap;
    return round < line ? behind | round << 16 : first | line << 16;
}

void llama_kv_cache::set_input_sj_kvarn_desc(ggml_tensor * dst, const llama_ubatch * ubatch, const slot_info & sinfo, int tier, bool force_full_hkv) const {
    GGML_ASSERT(tier == 0 || tier == 1);
    GGML_ASSERT(sj_kvarn.enabled());
    GGML_ASSERT(ggml_backend_buffer_is_host(dst->buffer));
    GGML_ASSERT(dst->ne[0] >= GGML_SJKVARN_DESC_N_ENTRIES);

    const int64_t row = dst->ne[0];
    GGML_ASSERT(n_stream == 1 || (dst->ne[1] == (int64_t) sinfo.n_stream() && row == GGML_SJKVARN_DESC_N_ENTRIES + (int64_t) sj_kvarn_n_groups_seq));

    for (uint32_t s = 0; s < (n_stream == 1 ? 1u : sinfo.n_stream()); ++s) {
        const uint32_t strm = n_stream == 1 ? 0 : sinfo.strm[s];
        const auto & st = sj_kvarn_st[strm];
        int32_t * d = (int32_t *) dst->data + s*row;
        for (int i = 0; i < GGML_SJKVARN_DESC_N_ENTRIES; ++i) {
            d[i] = 0;
        }
        d[GGML_SJKVARN_DESC_S]        = (int32_t) sj_kvarn.sink;
        d[GGML_SJKVARN_DESC_CAP]      = (int32_t) sj_kvarn_cap;
        d[GGML_SJKVARN_DESC_B]        = (int32_t) st.B;
        d[GGML_SJKVARN_DESC_N]        = (int32_t) (sj_kvarn_swa ? v_cells[strm].used_max_p1() : st.N);
        d[GGML_SJKVARN_DESC_QPOS0]    = (int32_t) sinfo.idxs[s][0]; // cell of the first query row
        d[GGML_SJKVARN_DESC_G]        = (int32_t) sj_kvarn.group;
        d[GGML_SJKVARN_DESC_D]        = (int32_t) hparams.n_embd_head_k(layers[0].il);
        d[GGML_SJKVARN_DESC_RECBYTES] = (int32_t) sj_kvarn_rec_bytes[tier];
        d[GGML_SJKVARN_DESC_HKV]      = (int32_t) (force_full_hkv ? hparams.n_head_kv(layers[0].il) : sj_kvarn_desc_hkv());
        d[GGML_SJKVARN_DESC_B_OLD]    = (int32_t) st.B_prev;
        d[GGML_SJKVARN_DESC_BODY_TYPE] = tier == 1 ? sj_kvarn.edge_body_type : sj_kvarn.body_type;
        d[GGML_SJKVARN_DESC_TYPE_K]   = (int32_t) layers[0].k->type;
        d[GGML_SJKVARN_DESC_TYPE_V]   = (int32_t) layers[0].v->type;
        d[GGML_SJKVARN_DESC_SINK_TYPE] = sj_kvarn.sink_type == GGML_TYPE_F16 ? GGML_TYPE_F16 : 0;
        // fork: entry 15 = per-call kernel flags (fattn-sjkvarn-lowbits-common.cuh GGML_SJKVARN_DESC_FLAGS_FORK);
        // bit 0: GGML_SJKVARN_TILE_SKIP=1, the low-bit tile kernel skips body tiles whose mask is all -inf (opt-in)
        // LLAMA_LSA_RESIDENT also turns it on (exact): a fully masked tile of a record that is not on the card would
        // otherwise be read from pinned host RAM over the bus for nothing
        // R3-M4: Also enable exact masked-tile skipping when Dynamic Tiered KV Cache is in Stage 2/3 hybrid
        // so fully masked low-bit tiles never read cold pinned-host records over PCIe!
        d[15] = (sj_kvarn_tile_skip_env() || (llama_lsa_cfg().resident > 0.0 && !lsa_res_auto_off) || kv_tier.any_hybrid()) ? 1 : 0;
        // [SWA_ARC] after a long prompt the ring of a sliding window holds its cells of up to n_ubatch tokens more, and a decode step would read them all to see
        // one window. The decode launches (amp-sj.cuh) take the arc from here; the mask still decides. LLAMA_SJ_SWA_ARC=0 = every cell
        static const bool swa_arc = [] {
            const char * e = getenv("LLAMA_SJ_SWA_ARC");
            return e != nullptr && *e != '\0' ? atoi(e) != 0 : !ggml_defaults_legacy();
        }();
        const uint32_t n_q = sinfo.size_s(s);
        if (swa_arc && ubatch != nullptr && ubatch->pos != nullptr && sj_kvarn_swa && st.B <= (uint32_t) sj_kvarn.sink && n_q > 0 && n_q <= 64) {
            const llama_pos * pos = ubatch->pos + sinfo.off_s(s);
            const uint32_t arc = sj_kvarn_window_arc(strm, *std::min_element(pos, pos + n_q));
            if (arc != 0) {
                d[GGML_SJKVARN_DESC_B_OLD] = (int32_t) arc;
                d[GGML_INKSJ_DESC_FLAGS]  |= GGML_INKSJ_DESC_FLAG_ARC;
                static std::atomic<int> logged{-1};
                if ((arc >> 16) < ((v_cells[strm].used_max_p1() + 15)/16) && llama_log_once(logged)) {
                    LLAMA_LOG_WARN("[SWA_ARC] decode attention on the ring of a sliding window reads the cells it can see only (first: %u of %u); LLAMA_SJ_SWA_ARC=0 = all\n",
                            16*(arc >> 16), 16*((v_cells[strm].used_max_p1() + 15)/16));
                }
            }
        }
        if (tier == 1 && sj_kvarn_noseal) {
            // [NOSEAL] nothing of this layer is sealed: positions [sink, N) are all ring rows (the ring never wraps)
            d[GGML_SJKVARN_DESC_B]     = (int32_t) sj_kvarn.sink;
            d[GGML_SJKVARN_DESC_B_OLD] = (int32_t) sj_kvarn.sink;
            d[GGML_SJKVARN_DESC_BODY_TYPE] = sj_kvarn.body_type;
        }
        if (n_stream > 1) {
            d[GGML_SJKVARN_DESC_TABLE] = 1;
            // every sealed group must map to a live pool record: the kernels index the body with it unchecked
            const uint32_t n_sealed = st.B > (uint32_t) sj_kvarn.sink ? (st.B - (uint32_t) sj_kvarn.sink)/sj_kvarn.group : 0;
            for (uint32_t g = 0; g < sj_kvarn_n_groups_seq; ++g) {
                GGML_ASSERT(g >= n_sealed || (st.table[g] >= 0 && (size_t) st.table[g] < sj_kvarn_ref.size()));
                d[GGML_SJKVARN_DESC_N_ENTRIES + g] = std::max<int32_t>(0, st.table[g]); // unallocated groups are never read
            }
        }
    }
}

uint32_t llama_kv_cache::get_sj_kvarn_sealed_end(llama_seq_id seq_id) const {
    if (sj_kvarn_st.empty()) {
        return 0;
    }
    if (seq_id >= 0) {
        GGML_ASSERT((size_t) seq_id < seq_to_stream.size());
        return sj_kvarn_st[seq_to_stream[seq_id]].B;
    }
    uint32_t B = 0;
    for (const auto & st : sj_kvarn_st) {
        B = std::max(B, st.B);
    }
    return B;
}

uint32_t llama_kv_cache::get_sj_kvarn_n_kv_stream(uint32_t strm, uint32_t n_tps) const {
    const auto & cells = v_cells[strm];
    const uint32_t used_end = cells.used_max_p1();
    const uint32_t n_pad_cur = nk_kv_pad_for(used_end, n_tps);
    return std::min(cells.size(), std::max(n_pad_cur, nk_pad_up(used_end, n_pad_cur)));
}

void llama_kv_cache::sj_kvarn_release_groups(uint32_t strm, uint32_t g0) {
    auto & st = sj_kvarn_st[strm];
    for (uint32_t g = g0; g < (uint32_t) st.table.size(); ++g) {
        const int32_t r = st.table[g];
        if (r < 0) {
            continue;
        }
        GGML_ASSERT(sj_kvarn_ref[r] > 0);
        if (--sj_kvarn_ref[r] == 0) {
            sj_kvarn_free_put(r);
        }
        st.table[g] = -1;
    }
}

bool llama_kv_cache::sj_kvarn_alloc_groups(uint32_t strm, uint32_t g0, uint32_t g1) {
    auto & st = sj_kvarn_st[strm];
    GGML_ASSERT(g1 <= (uint32_t) st.table.size());
    uint32_t need = 0;
    for (uint32_t g = g0; g < g1; ++g) {
        need += st.table[g] < 0 ? 1 : 0;
    }
    if (need > sj_kvarn_free.size()) {
        return false;
    }
    std::vector<uint32_t> newly_assigned;
    newly_assigned.reserve(need);
    for (uint32_t g = g0; g < g1; ++g) {
        if (st.table[g] >= 0) {
            // only reachable for a group re-sealed in place: it must not be shared, or the seal would change
            // another stream's sealed record
            GGML_ASSERT(sj_kvarn_ref[st.table[g]] == 1);
            continue;
        }
        const int32_t r = sj_kvarn_free.back();
        if (elastic_buf != nullptr) {
            elastic_require_groups((uint32_t) r + 1); // fork (WIN0LOAN): the context maps ahead; this is the backstop
        }
        if (kv_tier.active() && !kv_tier_require_groups((uint32_t) r + 1u)) {
            // B2 + B3: Roll back partial allocations cleanly so no unmapped record is ever returned!
            for (auto it = newly_assigned.rbegin(); it != newly_assigned.rend(); ++it) {
                const int32_t prev_r = st.table[*it];
                st.table[*it] = -1;
                if (prev_r >= 0) {
                    sj_kvarn_ref[prev_r] = 0;
                    sj_kvarn_free_put(prev_r);
                }
            }
            return false;
        }
        sj_kvarn_free.pop_back();
        GGML_ASSERT(sj_kvarn_ref[r] == 0);
        sj_kvarn_ref[r] = 1;
        st.table[g] = r;
        newly_assigned.push_back(g);
    }
    return true;
}

void llama_kv_cache::sj_kvarn_reset_stream(uint32_t strm) {
    auto & st = sj_kvarn_st[strm];
    if (sj_kvarn_paged) {
        if (st.table.empty()) {
            st.table.assign(sj_kvarn_n_groups_seq, -1);
        }
        sj_kvarn_release_groups(strm, 0);
    }
    st.B = st.B_prev = st.B_pending = sj_kvarn.sink;
    st.draining = false;
    st.N = 0;
    st.ring_lo = 0;
    st.row_hi = 0;
    st.life = sj_kvarn_new_life();
    st.exact_at = -1;
    lsa_ckpt_drop(strm, 0);
}

ggml_tensor * llama_kv_cache::build_sj_kvarn_seal(ggml_context * ctx, ggml_tensor * k_store, ggml_tensor * v_store, ggml_tensor * desc, int32_t il) const {
    GGML_ASSERT(sj_kvarn.enabled());
    const int32_t ikv = map_layer_ids.at(il);
    ggml_tensor * body = layers[ikv].body;
    GGML_ASSERT(body != nullptr);
    const int32_t D = (int32_t) hparams.n_embd_head_k(il);
    return ggml_sj_kvarn_seal_dyn(ctx, body, k_store, v_store, desc, D, (int32_t) sj_kvarn.group,
            (int32_t) layers[ikv].sj_kvarn_bits_k, (int32_t) layers[ikv].sj_kvarn_bits_v, sj_kvarn_seal_iters, (int32_t) sj_kvarn_n_groups_seal);
}

int llama_kv_cache::get_sj_kvarn_layer_tier(int32_t il, uint32_t & bits_k, uint32_t & bits_v) const {
    const auto & layer = layers.at(map_layer_ids.at(il));
    bits_k = layer.sj_kvarn_bits_k;
    bits_v = layer.sj_kvarn_bits_v;
    return layer.sj_kvarn_tier;
}

bool llama_kv_cache::is_sj_kvarn_layer_split(int32_t il) const {
    auto it = map_layer_ids.find(il);
    return it != map_layer_ids.end() && layers[it->second].sj_kvarn_hkv_local != 0;
}

size_t llama_kv_cache::sj_kvarn_sink_io_bytes(uint32_t n_sink, const ggml_tensor * t, uint32_t hkv_local) const {
    const size_t bytes = (size_t) n_sink*t->ne[0]*sizeof(ggml_fp16_t);
    return hkv_local ? (bytes + t->nb[1] - 1)/t->nb[1]*t->nb[1] : bytes;
}

ggml_backend_dev_t llama_kv_cache::layer_k_dev(int32_t il) const {
    const auto it = map_layer_ids.find(il);
    if (it == map_layer_ids.end()) {
        return nullptr;
    }
    const ggml_tensor * k = layers[it->second].k;
    if (k != nullptr && k->buffer != nullptr) {
        return ggml_backend_buft_get_device(ggml_backend_buffer_get_type(k->buffer));
    }
    return model.dev_layer(il);
}

uint32_t llama_kv_cache::sj_kvarn_desc_hkv() const {
    return sj_kvarn_hkv_local ? sj_kvarn_hkv_local : hparams.n_head_kv(layers[0].il);
}

ggml_tensor * llama_kv_cache::get_sj_kvarn_body(int32_t il) const {
    return layers.at(map_layer_ids.at(il)).body;
}

bool llama_kv_cache::maintain_sj_kvarn(llama_context * lctx) {
    if (!sj_kvarn.enabled()) {
        return true;
    }
    bool ok = true;
    for (uint32_t strm = 0; strm < (uint32_t) sj_kvarn_st.size(); ++strm) {
        if (sj_kvarn_st[strm].B_pending > sj_kvarn_st[strm].B) {
            ok = maintain_sj_kvarn_stream(lctx, strm) && ok;
        }
    }
    return ok;
}

bool llama_kv_cache::maintain_sj_kvarn_stream(llama_context * lctx, uint32_t strm) {
    auto & st = sj_kvarn_st[strm];
    if (st.B_pending <= st.B) {
        return true;
    }
    const int64_t started = ggml_time_us();
    const uint32_t original_B = st.B;
    // fork SEALQ (see below). Default ON; LLAMA_SJ_KVARN_SEAL_QUEUE=0 restores synchronous waits.
    const bool seal_queue_env = []() -> bool {
        const char * e = getenv("LLAMA_SJ_KVARN_SEAL_QUEUE");
        if (e && e[0] != '\0') {
            return atoi(e) != 0;
        }
        return true;
    }();
    if (!seal_queue_env) {
        // The current batch is already queued for timing, but has not computed yet.
        ggml_backend_sched_synchronize(lctx->get_sched());
    }
    if (sj_kvarn_maintenance_graphs.size() < sj_kvarn_st.size()) {
        if (seal_queue_env) {
            // The current batch is already queued for timing, but has not computed yet.
            ggml_backend_sched_synchronize(lctx->get_sched());
        }
        sj_kvarn_maintenance_graphs.resize(sj_kvarn_st.size());
    }
    // multi-stream: the descriptor carries the stream's group table behind the fixed entries
    const int64_t desc_n = GGML_SJKVARN_DESC_N_ENTRIES + (sj_kvarn_paged ? (int64_t) sj_kvarn_n_groups_seq : 0);
    auto & graphs = sj_kvarn_maintenance_graphs[strm];
    if (graphs.empty()) {
        // These allocations and graphs do not use or reset the model scheduler.
        std::map<ggml_backend_t, std::vector<const kv_layer *>> groups;
        for (const auto & layer : layers) {
            auto backend = lctx->sj_kvarn_backend(layer.body->buffer);
            if (!backend) {
                LLAMA_LOG_ERROR("%s: no backend for the body buffer of layer %d\n", __func__, layer.il);
                st.B_pending = st.B;
                return false;
            }
            groups[backend].push_back(&layer);
        }
        std::vector<sj_kvarn_maintenance_graph> prepared;
        for (const auto & group : groups) {
            sj_kvarn_maintenance_graph job;
            const size_t nodes = 32 + 8*group.second.size();
            ggml_init_params ip = {nodes*ggml_tensor_overhead() + ggml_graph_overhead_custom(nodes, false), nullptr, true};
            job.ctx.reset(ggml_init(ip));
            if (!job.ctx) { LLAMA_LOG_ERROR("%s: ggml_init failed\n", __func__); st.B_pending = st.B; return false; }
            job.backend = group.first;
            for (int tier = 0; tier < 2; ++tier) {
                job.desc[tier] = ggml_new_tensor_1d(job.ctx.get(), GGML_TYPE_I32, desc_n);
                ggml_set_input(job.desc[tier]);
                if (sj_kvarn_mixed_split) {
                    job.desc_full[tier] = ggml_new_tensor_1d(job.ctx.get(), GGML_TYPE_I32, desc_n);
                    ggml_set_input(job.desc_full[tier]);
                }
            }
            job.graph = ggml_new_graph_custom(job.ctx.get(), nodes, false);
            for (const auto * layer : group.second) {
                ggml_tensor * ldesc = (sj_kvarn_mixed_split && layer->sj_kvarn_hkv_local == 0)
                        ? job.desc_full[layer->sj_kvarn_tier]
                        : job.desc[layer->sj_kvarn_tier];
                auto * seal = ggml_sj_kvarn_seal_dyn(job.ctx.get(), layer->body, layer->k_stream[strm], layer->v_stream[strm], ldesc,
                    hparams.n_embd_head_k(layer->il), sj_kvarn.group, layer->sj_kvarn_bits_k, layer->sj_kvarn_bits_v, sj_kvarn_seal_iters, sj_kvarn_n_groups_seal);
                if (!ggml_backend_supports_op(job.backend, seal)) { LLAMA_LOG_ERROR("%s: backend %s does not support the seal op (layer %d)\n", __func__, ggml_backend_name(job.backend), layer->il); st.B_pending = st.B; return false; }
                ggml_build_forward_expand(job.graph, seal);
            }
            job.buffer.reset(ggml_backend_alloc_ctx_tensors(job.ctx.get(), job.backend));
            if (!job.buffer) { LLAMA_LOG_ERROR("%s: maintenance buffer allocation failed\n", __func__); st.B_pending = st.B; return false; }
            prepared.push_back(std::move(job));
        }
        graphs = std::move(prepared);
    }
    // fork SEALQ: on one or more CUDA devices, each device's seal graph reads and writes only that device's KV
    // buffers and runs on its compute stream, behind the queued ubatch and before the next one, so no host wait is
    // needed: descriptors go through each device's stream-ordered upload ring and graphs are only queued. Otherwise
    // (other devices, no ring) the batch is finished first, as before. LLAMA_SJ_KVARN_SEAL_QUEUE=0 restores sync waits.
    using seal_upload_fn_t = bool (*)(ggml_backend_t, const void *, ggml_tensor *, size_t);
    std::vector<seal_upload_fn_t> seal_uploads;
    bool seal_all_async = false;
    {
        ggml_backend_sched_t sched = lctx->get_sched();
        std::vector<ggml_backend_t> cuda_backends;
        bool other = false;
        for (int i = 0; seal_queue_env && sched && i < ggml_backend_sched_get_n_backends(sched); ++i) {
            ggml_backend_t b = ggml_backend_sched_get_backend(sched, i);
            ggml_backend_dev_t dev = ggml_backend_get_device(b);
            const char * reg = dev ? ggml_backend_reg_name(ggml_backend_dev_backend_reg(dev)) : "";
            if (strcmp(reg, "CUDA") == 0) {
                cuda_backends.push_back(b);
            } else if (!dev || ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_CPU) {
                other = true;
            }
        }
        bool all_ok = seal_queue_env && !cuda_backends.empty() && !other && !graphs.empty();
        if (all_ok) {
            seal_uploads.assign(graphs.size(), nullptr);
            for (size_t gi = 0; gi < graphs.size(); ++gi) {
                ggml_backend_t jb = graphs[gi].backend;
                if (std::find(cuda_backends.begin(), cuda_backends.end(), jb) == cuda_backends.end()) {
                    all_ok = false;
                    break;
                }
                seal_uploads[gi] = (seal_upload_fn_t) ggml_backend_reg_get_proc_address(
                        ggml_backend_dev_backend_reg(ggml_backend_get_device(jb)),
                        "ggml_backend_cuda_upload_host_small");
                if (!seal_uploads[gi]) {
                    all_ok = false;
                    break;
                }
            }
        }
        if (all_ok) {
            seal_all_async = true;
            if (cuda_backends.size() > 1) {
                static std::atomic<int> logged_mgpu_seal{-1};
                if (llama_log_once(logged_mgpu_seal)) {
                    LLAMA_LOG_WARN("[SEALQ-MGPU] SJ-KVaRN stream-queued seal engaged across %zu CUDA devices (LLAMA_SJ_KVARN_SEAL_QUEUE=0 disables)\n",
                            graphs.size());
                }
            } else if (llama_selfcommit_enabled()) {
                static std::atomic<int> logged_selfcommit_seal{-1};
                if (llama_log_once(logged_selfcommit_seal)) {
                    LLAMA_LOG_WARN("[SELFCOMMIT] SJ-KVaRN stream-queued seal active\n");
                }
            }
        } else {
            seal_uploads.clear();
        }
        if (seal_queue_env && !seal_all_async) {
            // The current batch is already queued for timing, but has not computed yet.
            ggml_backend_sched_synchronize(sched);
        }
    }
    const uint32_t target = st.B_pending;
    if (sj_kvarn_paged && !sj_kvarn_alloc_groups(strm, (st.B - sj_kvarn.sink)/sj_kvarn.group, (target - sj_kvarn.sink)/sj_kvarn.group)) {
        // prepare() and compress_sj_kvarn_idle() check the free count first, so this means a bookkeeping bug
        LLAMA_LOG_ERROR("%s: SJ-KVaRN record pool exhausted (stream %u, B %u -> %u, %zu free)\n", __func__, strm, st.B, target, sj_kvarn_free.size());
        st.B_pending = st.B;
        return false;
    }
    if (elastic_buf != nullptr && !sj_kvarn_paged && target > sj_kvarn.sink) {
        elastic_require(target);
    }
    if (kv_tier.active()) {
        uint32_t req_g = 0;
        if (sj_kvarn_paged) {
            const uint32_t g0 = (st.B - sj_kvarn.sink) / sj_kvarn.group;
            const uint32_t g1 = (target - sj_kvarn.sink) / sj_kvarn.group;
            for (uint32_t g = g0; g < g1; ++g) {
                if (st.table[g] >= 0) {
                    req_g = std::max(req_g, uint32_t(st.table[g]) + 1u);
                }
            }
        } else if (target > sj_kvarn.sink) {
            req_g = (target - sj_kvarn.sink) / sj_kvarn.group;
        }
        if (req_g > 0 && !kv_tier_require_groups(req_g)) {
            LLAMA_LOG_ERROR("%s: [KV-TIER] failed to secure backing for %u groups before seal\n", __func__, req_g);
            st.B_pending = st.B;
            return false;
        }
    }
    std::vector<int32_t> d(desc_n, 0);
    if (sj_kvarn_paged) {
        d[GGML_SJKVARN_DESC_TABLE] = 1;
        for (uint32_t g = 0; g < sj_kvarn_n_groups_seq; ++g) {
            d[GGML_SJKVARN_DESC_N_ENTRIES + g] = std::max<int32_t>(0, st.table[g]);
        }
    }
    // Flushes may exceed the normal per-ubatch capacity. Keep a fixed graph and bounded chunks.
    for (uint32_t old = st.B; old < target;) {
        const uint32_t end = std::min(target, old + sj_kvarn.group*sj_kvarn_n_groups_seal);
        d[GGML_SJKVARN_DESC_S] = sj_kvarn.sink;
        d[GGML_SJKVARN_DESC_CAP] = sj_kvarn_cap;
        d[GGML_SJKVARN_DESC_B_OLD] = old;
        d[GGML_SJKVARN_DESC_B] = end;
        d[GGML_SJKVARN_DESC_N] = st.N;
        d[GGML_SJKVARN_DESC_G] = sj_kvarn.group;
        d[GGML_SJKVARN_DESC_D] = hparams.n_embd_head_k(layers[0].il);
        d[GGML_SJKVARN_DESC_HKV] = sj_kvarn_desc_hkv();
        d[GGML_SJKVARN_DESC_TYPE_K] = layers[0].k->type;
        d[GGML_SJKVARN_DESC_TYPE_V] = layers[0].v->type;
        bool success = true;
        for (size_t gi = 0; gi < graphs.size(); ++gi) {
            auto & job = graphs[gi];
            const seal_upload_fn_t seal_upload = seal_all_async ? seal_uploads[gi] : nullptr;
            if (seal_upload) {
                struct seal_tail_job {
                    ggml_backend_t backend;
                    ggml_cgraph * graph;
                    ggml_tensor * desc[2];
                    ggml_tensor * desc_full[2];
                    seal_upload_fn_t upload;
                    std::vector<int32_t> d;
                    int32_t rec_bytes[2];
                    int32_t body_type[2];
                    int32_t b_old[2];
                    int32_t hkv_desc;
                    int32_t hkv_full;
                };
                auto * sj = new seal_tail_job{
                    job.backend,
                    job.graph,
                    { job.desc[0], job.desc[1] },
                    { job.desc_full[0], job.desc_full[1] },
                    seal_upload,
                    d,
                    { (int32_t) sj_kvarn_rec_bytes[0], (int32_t) sj_kvarn_rec_bytes[1] },
                    { sj_kvarn.body_type, (int32_t) (sj_kvarn_noseal ? sj_kvarn.body_type : sj_kvarn.edge_body_type) },
                    { (int32_t) old, (int32_t) (sj_kvarn_noseal ? end : old) },
                    (int32_t) sj_kvarn_desc_hkv(),
                    (int32_t) hparams.n_head_kv(layers[0].il),
                };
                auto run_fn = [](void * p) -> bool {
                    auto * s = (seal_tail_job *) p;
                    for (int tier = 0; tier < 2; ++tier) {
                        s->d[GGML_SJKVARN_DESC_RECBYTES]  = s->rec_bytes[tier];
                        s->d[GGML_SJKVARN_DESC_BODY_TYPE] = s->body_type[tier];
                        s->d[GGML_SJKVARN_DESC_B_OLD]     = s->b_old[tier];
                        auto up = [&](ggml_tensor * dst_desc, int32_t hkv) {
                            if (!dst_desc) {
                                return;
                            }
                            s->d[GGML_SJKVARN_DESC_HKV] = hkv;
                            if (!s->upload(s->backend, s->d.data(), dst_desc, s->d.size() * sizeof(int32_t))) {
                                ggml_backend_synchronize(s->backend);
                                ggml_backend_tensor_set(dst_desc, s->d.data(), 0, s->d.size() * sizeof(int32_t));
                            }
                        };
                        up(s->desc[tier], s->hkv_desc);
                        if (s->desc_full[tier]) {
                            up(s->desc_full[tier], s->hkv_full);
                        }
                    }
                    return ggml_backend_graph_compute_async(s->backend, s->graph) == GGML_STATUS_SUCCESS;
                };
                auto destroy_fn = [](void * p) { delete (seal_tail_job *) p; };
                if (ggml_backend_sched_pipe_run_owned(lctx->get_sched(), job.backend, sj, run_fn, destroy_fn)) {
                    continue;
                }
                delete sj;
            }
            for (int tier = 0; tier < 2; ++tier) {
                d[GGML_SJKVARN_DESC_RECBYTES] = sj_kvarn_rec_bytes[tier];
                d[GGML_SJKVARN_DESC_BODY_TYPE] = tier == 1 && !sj_kvarn_noseal ? sj_kvarn.edge_body_type : sj_kvarn.body_type;
                // [NOSEAL] an empty seal range for the never-seal layers
                d[GGML_SJKVARN_DESC_B_OLD] = tier == 1 && sj_kvarn_noseal ? end : old;
                auto upload_desc = [&](ggml_tensor * dst_desc, uint32_t hkv) {
                    if (!dst_desc) {
                        return;
                    }
                    d[GGML_SJKVARN_DESC_HKV] = (int32_t) hkv;
                    if (!seal_upload || !seal_upload(job.backend, d.data(), dst_desc, d.size()*sizeof(int32_t))) {
                        if (seal_upload) {
                            ggml_backend_synchronize(job.backend);  // a queued seal may still read this descriptor
                        }
                        ggml_backend_tensor_set(dst_desc, d.data(), 0, d.size()*sizeof(int32_t));
                    }
                };
                upload_desc(job.desc[tier], sj_kvarn_desc_hkv());
                if (job.desc_full[tier]) {
                    upload_desc(job.desc_full[tier], hparams.n_head_kv(layers[0].il));
                }
            }
            d[GGML_SJKVARN_DESC_HKV] = sj_kvarn_desc_hkv();
            d[GGML_SJKVARN_DESC_B_OLD] = old;
            success = (seal_upload ? ggml_backend_graph_compute_async(job.backend, job.graph)
                                   : ggml_backend_graph_compute(job.backend, job.graph)) == GGML_STATUS_SUCCESS && success;
        }
        if (!success) {
            LLAMA_LOG_ERROR("%s: maintenance graph compute failed\n", __func__);
            st.B_pending = st.B; // partially written unpublished records are safe to overwrite on retry
            if (sj_kvarn_paged) {
                sj_kvarn_release_groups(strm, (st.B - sj_kvarn.sink)/sj_kvarn.group);
            }
            return false;
        }
        old = end;
    }
    st.B_prev = st.B;
    st.B = target;
    ++sj_kvarn_maintenance_count;
    sj_kvarn_maintenance_groups += (target - original_B)/sj_kvarn.group;
    LLAMA_LOG_DEBUG("%s: stream %u: B %u -> %u, %u groups, %.3f ms\n", __func__, strm, original_B, target,
        (target - original_B)/sj_kvarn.group, (ggml_time_us() - started)/1000.0);
    return true;
}

//
// [B1] SJ-KVaRN under layer-major prefill
//
// The normal order runs, per ubatch c: apply (proposes the sealed end B_c), seal [B_{c-1}, B_c) in every layer, then
// the graph (store c into the ring, attend). Layer-major order runs layer L for chunks 0..c-1 before chunk c, but
// before any later layer sees chunk 0. Every layer has its own ring rows and records, and a seal of layer L reads
// only layer L's ring rows of positions below the start of chunk c, which chunks < c wrote at layer L. So sealing
// layer L for chunk c right before the slice that stores chunk c at layer L leaves layer L in exactly the state the
// normal order has there, and the slice sees the same bookkeeping (restored per ubatch). The seal kernel encodes
// each group from that group's rows alone, so per-layer launches produce the same bytes as the all-layer graph.
//
void llama_kv_cache::b1_sj_begin(llama_seq_id seq_id) {
    if (!sj_kvarn.enabled()) {
        return;
    }
    GGML_ASSERT(seq_id >= 0 && (size_t) seq_id < seq_to_stream.size());
    b1_sj_strm = seq_to_stream[seq_id];
    b1_sj_pre  = sj_kvarn_st[b1_sj_strm];
    b1_sj.clear();
    b1_sj_new.clear();
    b1_sj_bad = false;
}

void llama_kv_cache::b1_sj_save(size_t i) {
    if (!sj_kvarn.enabled()) {
        return;
    }
    auto & st = sj_kvarn_st[b1_sj_strm];
    if (b1_sj.size() <= i) {
        b1_sj.resize(i + 1);
    }
    // apply() set B_prev = B (the sealed end after the previous ubatch) and proposed B_pending
    b1_sj[i] = { st.B, st.B_pending, st.N, st.ring_lo, st.draining };
    if (st.B_pending > st.B) {
        if (sj_kvarn_paged) {
            // the normal order takes these records from the free list in its maintenance right after this apply,
            // before the next apply: same order, so the same records
            const uint32_t g0 = (st.B - sj_kvarn.sink)/sj_kvarn.group, g1 = (st.B_pending - sj_kvarn.sink)/sj_kvarn.group;
            std::vector<uint32_t> fresh;
            for (uint32_t g = g0; g < g1; ++g) {
                if (st.table[g] < 0) { fresh.push_back(g); }
            }
            if (!sj_kvarn_alloc_groups(b1_sj_strm, g0, g1)) {
                LLAMA_LOG_ERROR("%s: [B1] SJ-KVaRN record pool exhausted (B %u -> %u)\n", __func__, st.B, st.B_pending);
                b1_sj_bad = true;
                return;
            }
            b1_sj_new.insert(b1_sj_new.end(), fresh.begin(), fresh.end());
        }
        ++sj_kvarn_maintenance_count;
        sj_kvarn_maintenance_groups += (st.B_pending - st.B)/sj_kvarn.group;
    }
    st.B = st.B_pending; // the next apply starts from this ubatch's sealed end, as after its maintenance
}

bool llama_kv_cache::b1_sj_seek(size_t i) {
    if (!sj_kvarn.enabled()) {
        return true;
    }
    if (b1_sj_bad || i >= b1_sj.size()) {
        return false;
    }
    auto & st = sj_kvarn_st[b1_sj_strm];
    const auto & v = b1_sj[i];
    st.B_prev    = v.B_old;
    st.B         = v.B;
    st.B_pending = v.B;
    st.N         = v.N;
    st.ring_lo   = v.ring_lo;
    st.draining  = v.draining;
    b1_sj_cur    = i;
    return true;
}

void llama_kv_cache::b1_sj_rewind() {
    if (!sj_kvarn.enabled()) {
        return;
    }
    // apply() only moved bookkeeping and cell metadata; nothing was sealed or stored yet. Give back the records this
    // call took, newest first, so the free list is back in its old order.
    auto & st = sj_kvarn_st[b1_sj_strm];
    for (auto it = b1_sj_new.rbegin(); it != b1_sj_new.rend(); ++it) {
        const int32_t r = st.table[*it];
        GGML_ASSERT(r >= 0 && sj_kvarn_ref[r] == 1);
        sj_kvarn_ref[r] = 0;
        sj_kvarn_free_put(r);
        st.table[*it] = -1;
    }
    std::vector<int32_t> table = std::move(st.table);
    st = b1_sj_pre;
    st.table = std::move(table);
    b1_sj.clear();
    b1_sj_new.clear();
}

bool llama_kv_cache::b1_sj_seal(llama_context * lctx, int32_t il0, int32_t il1) {
    if (!sj_kvarn.enabled() || b1_sj_cur >= b1_sj.size()) {
        return true;
    }
    const auto & v = b1_sj[b1_sj_cur];
    if (v.B <= v.B_old) {
        return true;
    }
    const uint32_t strm = b1_sj_strm;
    const auto & st = sj_kvarn_st[strm];
    const int32_t hi = il1 < 0 ? std::numeric_limits<int32_t>::max() : il1;
    // multi-stream: the descriptor carries the stream's group table behind the fixed entries
    const int64_t desc_n = GGML_SJKVARN_DESC_N_ENTRIES + (sj_kvarn_paged ? (int64_t) sj_kvarn_n_groups_seq : 0);
    if (b1_sj_graphs.size() < sj_kvarn_st.size()) {
        b1_sj_graphs.resize(sj_kvarn_st.size());
    }
    auto & graphs = b1_sj_graphs[strm];
    if (graphs.size() < layers.size()) {
        graphs.resize(layers.size());
    }
    std::vector<int32_t> d(desc_n, 0);
    if (sj_kvarn_paged) {
        // the records of this ubatch's groups were taken in b1_sj_save; later ubatches' records are taken too, but
        // the seal reads only the entries of [B_old, B)
        d[GGML_SJKVARN_DESC_TABLE] = 1;
        for (uint32_t g = 0; g < sj_kvarn_n_groups_seq; ++g) {
            d[GGML_SJKVARN_DESC_N_ENTRIES + g] = std::max<int32_t>(0, st.table[g]);
        }
    }
    if (elastic_buf != nullptr && !sj_kvarn_paged && v.B > sj_kvarn.sink) {
        elastic_require(v.B);
    }
    if (kv_tier.active()) {
        uint32_t req_g = 0;
        if (sj_kvarn_paged) {
            const uint32_t g0 = (v.B_old - sj_kvarn.sink) / sj_kvarn.group;
            const uint32_t g1 = (v.B - sj_kvarn.sink) / sj_kvarn.group;
            for (uint32_t g = g0; g < g1; ++g) {
                if (st.table[g] >= 0) {
                    req_g = std::max(req_g, uint32_t(st.table[g]) + 1u);
                }
            }
        } else if (v.B > sj_kvarn.sink) {
            req_g = (v.B - sj_kvarn.sink) / sj_kvarn.group;
        }
        if (req_g > 0 && !kv_tier_require_groups(req_g)) {
            LLAMA_LOG_ERROR("%s: [KV-TIER] failed to secure backing for %u groups before B1 seal\n", __func__, req_g);
            return false;
        }
    }
    bool synced = false;
    // LLAMA_SJ_SEAL_ASYNC=1 (opt-in): when the seal runs on one of the scheduler's own backends it is queued on the
    // same stream as the slices, which already orders it after the previous slice's ring writes and before the next
    // slice's reads; so the prompt seal neither drains the scheduler nor waits for its own kernel, and the host goes
    // on building the next graph while the card works. Other backends keep the synchronous path.
    static const bool seal_async = [] { const char * e = getenv("LLAMA_SJ_SEAL_ASYNC"); return e && atoi(e) != 0; }();
    for (size_t ikv = 0; ikv < layers.size(); ++ikv) {
        const auto & layer = layers[ikv];
        if ((int32_t) layer.il < il0 || (int32_t) layer.il >= hi) {
            continue;
        }
        auto & job = graphs[ikv];
        if (!job.graph) {
            job.backend = lctx->sj_kvarn_backend(layer.body->buffer);
            if (!job.backend) {
                return false;
            }
            const size_t nodes = 16;
            ggml_init_params ip = {nodes*ggml_tensor_overhead() + ggml_graph_overhead_custom(nodes, false), nullptr, true};
            job.ctx.reset(ggml_init(ip));
            if (!job.ctx) { LLAMA_LOG_ERROR("%s: ggml_init failed\n", __func__); return false; }
            job.desc[0] = ggml_new_tensor_1d(job.ctx.get(), GGML_TYPE_I32, desc_n);
            ggml_set_input(job.desc[0]);
            ggml_tensor * graph_seal = ggml_sj_kvarn_seal_dyn(job.ctx.get(), layer.body, layer.k_stream[strm], layer.v_stream[strm], job.desc[0],
                hparams.n_embd_head_k(layer.il), sj_kvarn.group, layer.sj_kvarn_bits_k, layer.sj_kvarn_bits_v, sj_kvarn_seal_iters, sj_kvarn_n_groups_seal);
            if (!ggml_backend_supports_op(job.backend, graph_seal)) {
                LLAMA_LOG_ERROR("%s: backend %s does not support the seal op (layer %d)\n", __func__, ggml_backend_name(job.backend), layer.il);
                return false;
            }
            ggml_cgraph * gf = ggml_new_graph_custom(job.ctx.get(), nodes, false);
            ggml_build_forward_expand(gf, graph_seal);
            job.buffer.reset(ggml_backend_alloc_ctx_tensors(job.ctx.get(), job.backend));
            if (!job.buffer) { LLAMA_LOG_ERROR("%s: seal buffer allocation failed\n", __func__); return false; }
            job.graph = gf;
        }
        bool async = false;
        if (seal_async) {
            ggml_backend_sched_t sched = lctx->get_sched();
            for (int b = 0; b < ggml_backend_sched_get_n_backends(sched); ++b) {
                if (ggml_backend_sched_get_backend(sched, b) == job.backend) {
                    async = ggml_backend_dev_type(ggml_backend_get_device(job.backend)) != GGML_BACKEND_DEVICE_TYPE_CPU;
                    break;
                }
            }
        }
        if (!synced && !async) {
            // this layer's ring rows were written by the previous slice, which may still be computing
            ggml_backend_sched_synchronize(lctx->get_sched());
            synced = true;
        }
        const int tier = layer.sj_kvarn_tier;
        // the same bounded chunks and descriptor as maintain_sj_kvarn_stream
        for (uint32_t old = v.B_old; old < v.B;) {
            const uint32_t end = std::min(v.B, old + sj_kvarn.group*sj_kvarn_n_groups_seal);
            d[GGML_SJKVARN_DESC_S]         = sj_kvarn.sink;
            d[GGML_SJKVARN_DESC_CAP]       = sj_kvarn_cap;
            d[GGML_SJKVARN_DESC_B_OLD]     = old;
            d[GGML_SJKVARN_DESC_B]         = end;
            d[GGML_SJKVARN_DESC_N]         = v.N;
            d[GGML_SJKVARN_DESC_G]         = sj_kvarn.group;
            d[GGML_SJKVARN_DESC_D]         = hparams.n_embd_head_k(layers[0].il);
            d[GGML_SJKVARN_DESC_HKV]       = layer.sj_kvarn_hkv_local ? layer.sj_kvarn_hkv_local : hparams.n_head_kv(layer.il);
            d[GGML_SJKVARN_DESC_TYPE_K]    = layers[0].k->type;
            d[GGML_SJKVARN_DESC_TYPE_V]    = layers[0].v->type;
            d[GGML_SJKVARN_DESC_RECBYTES]  = sj_kvarn_rec_bytes[tier];
            d[GGML_SJKVARN_DESC_BODY_TYPE] = tier == 1 ? sj_kvarn.edge_body_type : sj_kvarn.body_type;
            if (async) {
                // the stream copy reads d before returning (pageable source), and the next chunk's copy of the same
                // descriptor is queued behind this chunk's kernel
                ggml_backend_tensor_set_async(job.backend, job.desc[0], d.data(), 0, d.size()*sizeof(int32_t));
                if (ggml_backend_graph_compute_async(job.backend, job.graph) != GGML_STATUS_SUCCESS) {
                    LLAMA_LOG_ERROR("%s: seal of layer %d failed\n", __func__, layer.il);
                    return false;
                }
            } else {
                ggml_backend_tensor_set(job.desc[0], d.data(), 0, d.size()*sizeof(int32_t));
                if (ggml_backend_graph_compute(job.backend, job.graph) != GGML_STATUS_SUCCESS) {
                    LLAMA_LOG_ERROR("%s: seal of layer %d failed\n", __func__, layer.il);
                    return false;
                }
            }
            old = end;
        }
    }
    return true;
}

int32_t llama_kv_cache::compress_sj_kvarn_idle(llama_context * lctx, llama_seq_id seq_id, llama_pos accepted_end, llama_pos keep_from) {
    if (!sj_kvarn.enabled() || sj_kvarn.tail_max == 0 || seq_id < 0 || accepted_end < 0 ||
        (size_t) seq_id >= seq_to_stream.size()) {
        return -1;
    }
    const uint32_t strm = seq_to_stream[seq_id];
    auto & st = sj_kvarn_st[strm];
    if (st.B_pending != st.B) {
        return -1;
    }
    if (accepted_end == 0 && v_cells[strm].used_max_p1() == 0) { return 0; }
    // The caller resolved speculation. Refuse stale frontiers and an unremoved written suffix.
    // (the frontier one past the last position is the cell count)
    if (seq_pos_max(seq_id) < 0 || seq_pos_max(seq_id) + 1 != accepted_end ||
        sj_kvarn_cell_of(strm, accepted_end) != v_cells[strm].used_max_p1()) { return -1; }
    const uint32_t end = v_cells[strm].used_max_p1();
    if (end <= sj_kvarn.sink + sj_kvarn.tail) { return 0; }
    uint32_t target = sj_kvarn.sink + sj_kvarn.group*((end - sj_kvarn.tail - sj_kvarn.sink)/sj_kvarn.group);
    if (keep_from >= 0) {
        // keep_from and the `tail` positions behind it stay exact: a re-prefill from keep_from then sees the same
        // exact window as a fresh prefill would
        const uint32_t keep_c = sj_kvarn_cell_of(strm, keep_from);
        const uint32_t keep = sj_kvarn_grid ? sj_kvarn_replay_B(keep_c) : // [#197]
            keep_c <= sj_kvarn.sink + sj_kvarn.tail ? sj_kvarn.sink :
            sj_kvarn_floor_g(keep_c - sj_kvarn.tail);
        target = std::min(target, keep);
    }
    if (target <= st.B) { if (keep_from < 0) { st.draining = false; } return 0; }
    bool partial = keep_from >= 0;
    if (sj_kvarn_paged) {
        // shared pool: compress only as far as the free records reach; the rest stays exact in the ring
        const uint32_t can = st.B + sj_kvarn.group*(uint32_t) std::min<size_t>(sj_kvarn_free.size(), (target - st.B)/sj_kvarn.group);
        partial = partial || can < target;
        target  = can;
        if (target <= st.B) { return 0; }
    }
    st.B_pending = target;
    // M3-R7: Evaluate exact mandatory idle-seal demand BEFORE maintenance allocation so crossing
    // hot_ceiling_cells (or VRAM headroom) cleanly transitions to Stage 3 hybrid instead of failing!
    if (kv_tier.active()) {
        const uint32_t target_g = target > sj_kvarn.sink ? (target - sj_kvarn.sink) / sj_kvarn.group : 0u;
        const uint32_t cur_g    = st.B   > sj_kvarn.sink ? (st.B   - sj_kvarn.sink) / sj_kvarn.group : 0u;
        const uint32_t add_g    = target_g > cur_g ? (target_g - cur_g) : 0u;
        if (!kv_tier_evaluate_live(sj_kvarn_paged ? 0u : target_g, /*exact_demand=*/true, /*extra_alloc_count=*/add_g)) {
            st.B_pending = st.B;
            return -1;
        }
    }
    if (!maintain_sj_kvarn_stream(lctx, strm)) { return -1; }
    if (!partial) {
        st.draining = false; // the idle seal reached the full flush target
    }
    return 1;
}

//
// SJ-KVaRN truncation into the sealed body (seq_rm(p0, -1) with p0 < B)
//
// Every record encodes one group of G positions from that group's rows alone, so dropping whole records leaves the
// kept ones bit-identical and nothing is ever re-quantised. Two ways to cut at p0:
//  - reopen: the ring still holds the staging rows of [lo_g, p0) (lo_g = first group boundary at or above ring_lo).
//    B drops to max(lo_g, floor_g(p0 - tail)): the records of the reopened groups are discarded and the groups are
//    read from their original staging rows again, so a re-prefill from p0 keeps (up to) `tail` exact positions
//    behind it, as a fresh prefill does, and the reopened groups later re-seal from the same rows into the same
//    records. Any p0 >= lo_g works this way.
//  - group cut: below lo_g the rows are gone; p0 must sit on a group boundary and B = p0 (or sink).
// All of it is per stream (one sequence per stream); paged pools release the records of the dropped/reopened groups.
//
uint32_t llama_kv_cache::sj_kvarn_floor_g(uint32_t pos) const {
    return pos <= sj_kvarn.sink ? sj_kvarn.sink : sj_kvarn.sink + sj_kvarn.group*((pos - sj_kvarn.sink)/sj_kvarn.group);
}

uint32_t llama_kv_cache::sj_kvarn_next_B(uint32_t B, uint32_t G) const {
    // apply_ubatch without flush_chunk draining
    const bool due = sj_kvarn.tail_max == 0 || (G > B && G - B >= sj_kvarn.tail_max);
    if (due && G > sj_kvarn.sink + sj_kvarn.tail) {
        B = std::max(B, sj_kvarn.sink + sj_kvarn.group*((G - sj_kvarn.tail - sj_kvarn.sink)/sj_kvarn.group));
    }
    return B;
}

void llama_kv_cache::sj_kvarn_step_seal(
        uint32_t   B_in,
        bool       draining_in,
        uint32_t   pos0,
        uint32_t   nt,
        uint32_t & B_out,
        bool     & draining_out) const {
    B_out = B_in;
    // adaptive tail: a flush becomes due when the tail reaches tail_max and runs down to `tail`. With
    // flush_chunk set, a decode-sized ubatch seals at most flush_chunk groups and leaves the rest draining
    // for the next ubatches, so the flush is spread over steps instead of stalling one token. Each step
    // seals at least one group (group positions) while adding fewer than group, so the backlog shrinks
    // every step and N - B_prev stays within tail_max + n_tokens, inside the ring. Prefill-sized
    // ubatches take the whole remaining flush at once.
    // [#197] full grid mode: the cell start G stands in for pos0 (the splitter keeps a ubatch inside one cell)
    const uint32_t G = sj_kvarn_split_grid ? pos0 - pos0 % sj_kvarn_split_grid : pos0;
    const bool due = sj_kvarn.tail_max == 0 || draining_in || (G > B_in && G - B_in >= sj_kvarn.tail_max);
    draining_out = false;
    if (due && G > sj_kvarn.sink + sj_kvarn.tail) {
        uint32_t target = std::max(B_in, sj_kvarn.sink + sj_kvarn.group*((G - sj_kvarn.tail - sj_kvarn.sink)/sj_kvarn.group));
        if (sj_kvarn.tail_max > 0 && sj_kvarn.flush_chunk > 0 && nt < sj_kvarn.group) {
            const uint32_t limit = B_in + sj_kvarn.group*sj_kvarn.flush_chunk;
            if (target > limit) {
                target       = limit;
                draining_out = true;
            }
        }
        B_out = target;
    }
}

uint32_t llama_kv_cache::sj_kvarn_replay_B(uint32_t end) const {
    // a prefill of [0, end) visits every grid cell below `end` (full mode: the splitter cuts at each grid line, and
    // repeated ubatches inside one cell leave B unchanged; restore grid: the server's prefill ubatches start on the
    // grid lines), so B depends on `end` alone
    GGML_ASSERT(sj_kvarn_grid > 0);
    uint32_t B = sj_kvarn.sink;
    for (uint32_t G = 0; G < end; G += sj_kvarn_grid) {
        B = sj_kvarn_next_B(B, G);
    }
    return B;
}

bool llama_kv_cache::sj_kvarn_prefill_cut(llama_seq_id seq_id, llama_pos p0) {
    // [PCR1] the caller is about to re-prefill seq_id from p0 (a prompt restored from the RAM/disk prompt cache or a
    // checkpoint): put the cache into the state a cold prefill of [0, p0) has at p0, so the re-prefill computes the
    // same values. Seals that ran ahead of that point (later prompt ubatches, decode, idle seals) are reopened from
    // the ring rows (they re-seal from the same rows into the same records), and an unfinished decode flush is
    // dropped (a cold prefill has none in flight at a grid line).
    if (!sj_kvarn.enabled() || seq_id < 0 || (size_t) seq_id >= seq_to_stream.size()) {
        return false;
    }
    {
        // [#240] an exact checkpoint restored this stream at p0: it already is the state the prefill had there
        // (exact_at is the cell count the restore left, so compare it with the cell of p0)
        const uint32_t se_strm = seq_to_stream[seq_id];
        auto & se = sj_kvarn_st[se_strm];
        const bool exact = se.exact_at == (int64_t) sj_kvarn_cell_of(se_strm, p0);
        se.exact_at = -1;
        if (exact) {
            return false;
        }
    }
    if (sj_kvarn_grid == 0 || p0 <= 0) {
        return false;
    }
    const uint32_t strm = seq_to_stream[seq_id];
    auto & st = sj_kvarn_st[strm];
    const uint32_t c0 = sj_kvarn_cell_of(strm, p0); // the grid and the seal schedule count cells
    if (c0 % sj_kvarn_grid != 0 || c0 >= v_cells[strm].used_max_p1() || st.B_pending != st.B) {
        return false;
    }
    bool changed = false;
    if (!sj_kvarn_cut_in_reach(seq_id, p0)) {
        // the staging rows of [replay_B(p0), reopen_lo) were overwritten (the cache ran more than about the ring
        // capacity past p0) and the first re-prefill ubatch would still read them as exact rows in a cold prefill:
        // the cut reopens what the ring still holds, the re-prefill is close to a cold one but not identical
        LLAMA_LOG_DEBUG("%s: SJ-KVaRN cut at %d: the ring reaches back to %u, a cold prefill keeps rows from %u exact; "
                "the re-prefill will not be bit-identical to a cold one\n", __func__, (int) p0,
                sj_kvarn_reopen_lo(strm), sj_kvarn_replay_B(c0));
    }
    if (st.B > sj_kvarn.sink && sj_kvarn_replay_B(c0) < st.B) {
        uint32_t B_new = 0;
        if (sj_kvarn_truncate_target(strm, c0, B_new) && B_new < st.B) {
            const bool ok = sj_kvarn_truncate_body(strm, c0);
            GGML_ASSERT(ok);
            changed = true;
        }
    }
    if (st.draining) {
        st.draining = false;
        changed = true;
    }
    return changed;
}

bool llama_kv_cache::sj_kvarn_cut_in_reach(llama_seq_id seq_id, llama_pos p0) const {
    if (!sj_kvarn.enabled() || sj_kvarn_grid == 0 || p0 <= 0 || seq_id < 0 || (size_t) seq_id >= seq_to_stream.size()) {
        return true;
    }
    const uint32_t strm = seq_to_stream[seq_id];
    const uint32_t c0   = sj_kvarn_cell_of(strm, p0);
    const uint32_t want = sj_kvarn_replay_B(c0);
    if (sj_kvarn_st[strm].B <= want) {
        return true;
    }
    // the reopen stops at the ring's lower bound; groups below it stay sealed. That only matters when the first
    // re-prefill ubatch (at p0) would not seal them anyway: compare the sealed end both caches have at that ubatch.
    const uint32_t B_got = std::min(sj_kvarn_st[strm].B, std::max(sj_kvarn_reopen_lo(strm), want));
    return sj_kvarn_next_B(B_got, c0) == sj_kvarn_next_B(want, c0);
}

uint32_t llama_kv_cache::sj_kvarn_seq_stream(llama_seq_id seq_id) const {
    return seq_id >= 0 && (size_t) seq_id < seq_to_stream.size() ? seq_to_stream[seq_id] : 0;
}

uint32_t llama_kv_cache::sj_kvarn_reopen_lo(uint32_t s) const {
    const uint32_t lo = std::max(sj_kvarn_st[s].ring_lo, sj_kvarn.sink);
    return sj_kvarn.sink + sj_kvarn.group*((lo - sj_kvarn.sink + sj_kvarn.group - 1)/sj_kvarn.group);
}

uint32_t llama_kv_cache::sj_kvarn_cell_of(uint32_t s, llama_pos p) const {
    const auto & cells = v_cells[s];
    if (p <= 0) {
        return 0;
    }
    // lower bound: positions never decrease along the cells of a stream (find_slot)
    uint32_t lo = 0, hi = cells.used_max_p1();
    while (lo < hi) {
        const uint32_t mid = lo + (hi - lo)/2;
        if (cells.pos_get(mid) < p) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    return lo;
}

llama_pos llama_kv_cache::sj_kvarn_pos_of(uint32_t s, uint32_t c) const {
    const auto & cells = v_cells[s];
    const uint32_t n = cells.used_max_p1();
    if (c < n) {
        return cells.pos_get(c);
    }
    return (n > 0 ? cells.pos_get(n - 1) + 1 : 0) + (llama_pos) (c - n); // past the last cell, positions go up by 1
}

uint32_t llama_kv_cache::sj_kvarn_rm_floor_cell(uint32_t s, uint32_t c) const {
    if (c >= sj_kvarn_st[s].B || c <= sj_kvarn.sink || c >= sj_kvarn_reopen_lo(s)) {
        return c;
    }
    return sj_kvarn_floor_g(c);
}

llama_pos llama_kv_cache::sj_kvarn_rm_floor(llama_seq_id seq_id, llama_pos pos) const {
    if (!sj_kvarn.enabled() || pos < 0) {
        return pos;
    }
    const uint32_t s = sj_kvarn_seq_stream(seq_id);
    // seq_rm(p) removes the cells from cell_of(p). A floor cell inside an image (cells with one position) cannot be cut by position: take the floor again from the image start.
    llama_pos p = pos;
    uint32_t  c = sj_kvarn_cell_of(s, p);
    for (;;) {
        const uint32_t f = sj_kvarn_rm_floor_cell(s, c);
        if (f == c) {
            return p;
        }
        p = sj_kvarn_pos_of(s, f);
        c = sj_kvarn_cell_of(s, p); // <= f, so the loop stops at cell 0 at the latest
    }
}

bool llama_kv_cache::sj_kvarn_truncate_target(uint32_t s, uint32_t p0, uint32_t & B_new) const {
    const auto & st = sj_kvarn_st[s];
    GGML_ASSERT(sj_kvarn.enabled() && (p0 < st.B || sj_kvarn_grid));
    if (st.B_pending != st.B) {
        return false; // a seal is in flight; callers truncate between decodes
    }
    if (p0 <= sj_kvarn.sink) {
        B_new = sj_kvarn.sink;
    } else if (p0 >= sj_kvarn_reopen_lo(s)) {
        // [#197] grid schedule: reopen to the sealed end a prefill of [0, p0) leaves, so the re-prefill matches a cold one
        const uint32_t want = sj_kvarn_grid ? sj_kvarn_replay_B(p0) :
            p0 > sj_kvarn.sink + sj_kvarn.tail ? sj_kvarn_floor_g(p0 - sj_kvarn.tail) : sj_kvarn.sink;
        B_new = std::min(st.B, std::max(sj_kvarn_reopen_lo(s), want));
    } else if ((p0 - sj_kvarn.sink) % sj_kvarn.group == 0) {
        B_new = p0;
    } else {
        return false;
    }
    return true;
}

bool llama_kv_cache::sj_kvarn_truncate_body(uint32_t s, uint32_t p0) {
    uint32_t B_new = 0;
    if (!sj_kvarn_truncate_target(s, p0, B_new)) {
        return false;
    }
    auto & st = sj_kvarn_st[s];
    if (sj_kvarn_paged) {
        // the dropped and reopened groups give their records back; a reopened group re-seals into a fresh record
        sj_kvarn_release_groups(s, (B_new - sj_kvarn.sink)/sj_kvarn.group);
    }
    st.B = st.B_prev = st.B_pending = B_new;
    st.draining = false;
    st.N = std::min<uint32_t>(st.N, p0);
    // [W-REC-5 ring_lo] LLAMA_SJKVARN_RINGLO_RESET=1 (default off, own SJ-KVaRN identity gate): ring_lo is the lowest cell whose
    // staging rows the ring holds. After the cut nothing below N is held above a stale ring_lo, and the re-prefill rewrites the
    // rows from N up, so a ring_lo above the new N is lowered to N (without the reset it stays high: conservative, later cuts reopen less)
    static const bool ringlo_reset = [] { const char * e = getenv("LLAMA_SJKVARN_RINGLO_RESET"); return e && atoi(e) != 0; }();
    if (ringlo_reset && st.ring_lo > st.N) {
        st.ring_lo = st.N;
    }
    return true;
}

void llama_kv_cache::set_input_k_shift(ggml_tensor * dst) const {
    GGML_ASSERT(ggml_backend_buffer_is_host(dst->buffer));

    int32_t * data = (int32_t *) dst->data;

    for (uint32_t s = 0; s < n_stream; ++s) {
        const auto & cells = v_cells[s];

        for (uint32_t i = 0; i < cells.size(); ++i) {
            data[s*cells.size() + i] = cells.is_empty(i) ? 0 : cells.get_shift(i);
        }
    }
}

struct args_set_input_attn_mask {
    const llama_hparams & hparams;
    const llama_ubatch  * ubatch;

    const std::vector<llama_kv_cells> & v_cells;
    const std::vector<uint32_t>       & seq_to_stream;

    uint32_t       n_swa;
    llama_swa_type swa_type;
    uint32_t       n_swa_sink;

    int64_t n_kv;
    int64_t n_stream;
    int64_t n_tps;

    // cell of each mask column per stream, nullptr if the columns are the cells
    const int32_t * rows;

    // every token of a sequence reuses the mask row of the first one (dspark draft blocks)
    bool block_uniform;
};

template<typename T, bool causal, bool swa, bool is_2d, bool alibi>
static void set_input_attn_mask_impl(const args_set_input_attn_mask & args, T * data) {
  //const auto & hparams = args.hparams;
    const auto & ubatch  = args.ubatch;

    const auto & v_cells       = args.v_cells;
    const auto & seq_to_stream = args.seq_to_stream;

    const uint32_t       n_swa    = args.n_swa;
    const llama_swa_type swa_type = args.swa_type;

    const int64_t n_kv     = args.n_kv;
    const int64_t n_stream = args.n_stream;
    const int64_t n_tps    = args.n_tps;

    const int32_t * rows_all = args.rows;

    const T mask_keep = llama_cast<T>(0.0f);
    const T mask_drop = llama_cast<T>(-INFINITY);

    // the min position in the batch for each sequence
    llama_pos seq_pos_min[LLAMA_MAX_SEQ];
    std::fill(seq_pos_min, seq_pos_min + LLAMA_MAX_SEQ, INT32_MAX);

    // first token of each sequence, used when the mask rows are shared within a sequence
    uint32_t seq_first[LLAMA_MAX_SEQ];
    std::fill(seq_first, seq_first + LLAMA_MAX_SEQ, ubatch->n_tokens);

    for (uint32_t i = 0; i < ubatch->n_tokens; ++i) {
        const llama_seq_id seq_id = ubatch->seq_id[i][0];

        seq_pos_min[seq_id] = std::min(seq_pos_min[seq_id], ubatch->pos[i]);
        seq_first[seq_id]   = std::min(seq_first[seq_id],   i);
    }

    // causal rows in order of position differ in a few cells, all others in up to n_tokens + n_swa. LLAMA_KQ_MASK_STEP=0: always look at all of them
    struct mask_step {
        std::vector<std::pair<llama_pos, uint32_t>> cells; // (position, column) of the cells that can change, in order
        size_t    lo  = 0;  // first one that was not dropped by the window
        size_t    hi  = 0;  // first one behind the row
        llama_pos pos = -1; // of the row
    };
    static const bool step_on = [] {
        const char * e = getenv("LLAMA_KQ_MASK_STEP");
        return e && *e ? atoi(e) != 0 : !ggml_defaults_legacy();
    }();
    const bool stepped = step_on && causal && !is_2d && !alibi && (!swa || (swa_type == LLAMA_SWA_TYPE_STANDARD && args.n_swa_sink == 0));

    for (uint32_t s = 0; s < n_stream; ++s) {
        // bookkeeping of the KQ mask cells that could change for other tokens of the same sequence
        std::unordered_map<llama_seq_id, uint32_t>              seq_srct;
        std::unordered_map<llama_seq_id, std::vector<uint32_t>> seq_idxs;
        std::unordered_map<llama_seq_id, mask_step>             seq_step;

        const int32_t * rows = rows_all ? rows_all + s*n_kv : nullptr;

        for (uint32_t ii = 0; ii < n_tps; ++ii) {
            const uint32_t i = s*n_tps + ii;

            const llama_seq_id seq_id = ubatch->seq_id[i][0];

            const auto & cells = v_cells.at(seq_to_stream[seq_id]);

            // shared mask rows: every query of the sequence uses the row of its first token
            const uint32_t iq = args.block_uniform ? seq_first[seq_id] : i;

                  llama_pos p0 = -1;
            const llama_pos p1 = ubatch->pos[iq];

            // for M-RoPE
            const llama_pos p1_x = is_2d ? ubatch->pos[iq + ubatch->n_tokens*2] : 0;
            const llama_pos p1_y = is_2d ? ubatch->pos[iq + ubatch->n_tokens]   : 0;

            const uint64_t idst = n_kv*i;

            // for tokens of the same sequence, the mask is mostly the same, so we can reuse it
            // the only cells that could change are the ones that are with similar positions as the
            //   ones in the batch (i.e. due to causal masking, SWA, etc.)
            // keep track of those cells and shortcut the loop to save time
            // note: this optimization is not compatible with Alibi position encoding
            // ref:  https://github.com/ggml-org/llama.cpp/pull/18842
            bool prev = false;

            auto & idxs = seq_idxs[seq_id];

            if (!alibi) {
                if (seq_srct.find(seq_id) != seq_srct.end()) {
                    const uint32_t srct = seq_srct[seq_id];

                    const uint64_t idst_prev = n_kv*srct;

                    std::copy(data + idst_prev, data + idst_prev + n_kv, data + idst);

                    prev = true;

                    if (stepped) { // the row of the token before: some cells become visible, some leave the window
                        mask_step & st = seq_step[seq_id];
                        if (st.cells.empty()) {
                            for (const uint32_t c : idxs) {
                                st.cells.push_back({ cells.pos_get(rows ? rows[c] : (int32_t) c), c });
                            }
                            std::sort(st.cells.begin(), st.cells.end());
                            st.pos = ubatch->pos[srct];
                            st.hi  = std::upper_bound(st.cells.begin(), st.cells.end(), std::make_pair(st.pos, UINT32_MAX)) - st.cells.begin();
                        }
                        if (p1 >= st.pos) {
                            for (; st.hi < st.cells.size() && st.cells[st.hi].first <= p1; ++st.hi) {
                                data[idst + st.cells[st.hi].second] = mask_keep;
                            }
                            for (; swa && st.lo < st.hi && llama_hparams::is_masked_swa(n_swa, swa_type, st.cells[st.lo].first, p1); ++st.lo) {
                                data[idst + st.cells[st.lo].second] = mask_drop;
                            }
                            st.pos = p1;
                            seq_srct[seq_id] = i;
                            continue;
                        }
                    }
                } else {
                    idxs.clear();
                    idxs.reserve(ubatch->n_tokens + n_swa + 32);

                    seq_srct[seq_id] = i;
                }
            }

            for (uint32_t jj = 0; jj < n_kv; ++jj) {
                // column of the mask
                uint32_t c = jj;

                // we have an exiting mask for this sequence -> update just seq_idxs
                if (!alibi) {
                    if (prev) {
                        if (jj >= idxs.size()) {
                            break;
                        }

                        c = idxs[jj];
                    }
                }

                // cell of the column, negative for padding
                const int32_t j = rows ? rows[c] : (int32_t) c;

                if (j < 0 || cells.is_empty(j)) {
                    goto skip;
                }

                // mask the token if not the same sequence
                if (!cells.seq_has(j, seq_id)) {
                    goto skip;
                }

                p0 = cells.pos_get(j);

                if (!alibi) {
                    if (!prev) {
                        // record all cells for which: p0 >= seq_pos_min[seq_id] - n_swa - 32
                        if (p0 + (int32_t) (n_swa + 32) >= seq_pos_min[seq_id]) {
                            idxs.push_back(c);
                        }
                    }
                }

                if (causal) {
                    // mask future tokens
                    if (p0 > p1) {
                        goto skip;
                    }

                    // M-RoPE causal mask
                    if (is_2d) {
                        if (p0 == p1) {
                            const auto & p0_ext = cells.ext_get(j);

                            if (p0_ext.is_2d_gt(p1_x, p1_y)) {
                                goto skip;
                            }
                        }
                    }
                }

                // apply SWA if any
                if (swa) {
                    // see llama_non_causal_type
                    const bool in_span = !causal && args.hparams.non_causal_type == LLAMA_NON_CAUSAL_TYPE_SWA_FULL && p0 >= seq_pos_min[seq_id];
                    if (!in_span && p0 >= (llama_pos) args.n_swa_sink && llama_hparams::is_masked_swa(n_swa, swa_type, p0, p1)) {
                        goto skip;
                    }
                }

                if (alibi) {
                    data[idst + c] = llama_cast<T>(static_cast<float>(-std::abs(p0 - p1)));
                } else {
                    data[idst + c] = mask_keep;
                }

                continue;
skip:
                data[idst + c] = mask_drop;
            }
        }
    }
}

template<typename T, bool causal, bool swa, bool is_2d>
static void set_input_attn_mask_impl(const args_set_input_attn_mask & args, T * data) {
    const bool alibi = args.hparams.use_alibi;
    if (alibi) {
        set_input_attn_mask_impl<T, causal, swa, is_2d, true> (args, data);
    } else {
        set_input_attn_mask_impl<T, causal, swa, is_2d, false>(args, data);
    }
}

template<typename T, bool causal, bool swa>
static void set_input_attn_mask_impl(const args_set_input_attn_mask & args, T * data) {
    const bool is_2d = args.ubatch->is_pos_2d();
    if (is_2d) {
        set_input_attn_mask_impl<T, causal, swa, true> (args, data);
    } else {
        set_input_attn_mask_impl<T, causal, swa, false>(args, data);
    }
}

template<typename T, bool causal>
static void set_input_attn_mask_impl(const args_set_input_attn_mask & args, T * data) {
    const bool swa = args.swa_type != LLAMA_SWA_TYPE_NONE;
    if (swa) {
        set_input_attn_mask_impl<T, causal, true> (args, data);
    } else {
        set_input_attn_mask_impl<T, causal, false>(args, data);
    }
}

template<typename T>
static void set_input_attn_mask_impl(const args_set_input_attn_mask & args, T * data, bool causal_attn) {
    if (causal_attn) {
        set_input_attn_mask_impl<T, true> (args, data);
    } else {
        set_input_attn_mask_impl<T, false>(args, data);
    }
}

// [DSL L5] KQ mask fast path for a causal ubatch whose rows each belong to a sequence that owns every used cell of
// the stream (the single-slot server's trunk and MTP draft caches). A cell is then visible to row i iff it is used and
// its position is <= pos_i, and with M-RoPE a same-position cell is also hidden when its (y, x) is greater, exactly as
// in the general loop above. That loop tests the cell's sequence bitset per cell (~2.5 us per 1K cells for every
// decode on a 5800X3D, linear in depth); this is one branch-free pass over the positions with the same values.
// LLAMA_KQ_MASK_FAST=0 keeps the general loop (A/B and identity checks).
static bool kq_mask_fast_enabled() {
    static const bool v = [] {
        const char * e = getenv("LLAMA_KQ_MASK_FAST");
        return e == nullptr || strcmp(e, "0") != 0;
    }();
    return v;
}

// LLAMA_KQ_MASK_RUNS=N (default 0 = off): run-fill the sequence-prefix mask with N threads (1 = 8 threads).
static int kq_mask_runs_threads() {
    static const int v = [] {
        const char * e = getenv("LLAMA_KQ_MASK_RUNS");
        const int n = e ? atoi(e) : 0;
        return n <= 0 ? 0 : n == 1 ? 8 : std::min(n, 64);
    }();
    return v;
}

// [PPIMPL] LLAMA_KQ_MASK_DEVICE (default on, =0 turns it off): for an f16 sequence-prefix mask whose used cells are contiguous from 0
// and ascending in position, record only the visible-cell count of each row; the scheduler's input copy then fills the
// mask on the card (llama_context::sched_copy_mtp_inputs -> ggml_backend_cuda_fill_prefix_mask). If that copy is not
// taken, the host buffer is filled from the counts before the normal copy. Same values either way.
bool llama_kq_mask_device_enabled() {
    static const bool v = [] {
        const char * e = getenv("LLAMA_KQ_MASK_DEVICE");
        return !e || atoi(e) != 0;
    }();
    return v;
}

// NEONKERN: LLAMA_NK_DEV_MASK=1 (unset = off; the arch-defaults table sets it to 1 for the Inkling family, common/arch-defaults.cpp; =0 disables):
// defer non-causal dense F16 prefix masks (DSpark draft blocks)
// and SJ-KVaRN F16 far masks to a vectorized GPU prefix-fill kernel, eliminating ~2.6 MB/round of host mask
// builds and PCIe uploads at 100K decode. Unset or =0 = exact base behavior.
bool llama_nk_dev_mask_enabled() {
    static const bool v = [] {
        const char * e = getenv("LLAMA_NK_DEV_MASK");
        return e != nullptr && atoi(e) != 0;
    }();
    return v;
}

// NEONKERN: LLAMA_NK_DEV_MASK_CHECK=1 (default off, debug only): also build the base CPU mask for each
// deferred call, sync + D2H the GPU result in sched_copy_mtp_inputs, and memcmp byte-for-byte.
bool llama_nk_dev_mask_check_enabled() {
    static const bool v = [] {
        const char * e = getenv("LLAMA_NK_DEV_MASK_CHECK");
        return e != nullptr && atoi(e) != 0;
    }();
    return v;
}

namespace {
// a mask of n_kv cells per row, F16 or one bit per cell (I32)
bool kq_mask_row_is(const ggml_tensor * t, const int64_t n_kv) {
    return t->type == GGML_TYPE_F16 ? t->ne[0] == n_kv : t->type == GGML_TYPE_I32 && t->ne[0] == (n_kv + 31)/32;
}

struct kq_mask_deferred {
    const ggml_tensor *  t;
    void *               data;
    int64_t              n_kv;
    std::vector<int32_t> n_visible;
    const char *         tag          = "kq";
    bool                 has_host_ref = false;
    bool                 copied       = false;
};
std::mutex                    g_kq_deferred_mu;
std::vector<kq_mask_deferred> g_kq_deferred;

void kq_mask_deferred_drop(const ggml_tensor * t) {
    std::lock_guard<std::mutex> lock(g_kq_deferred_mu);
    for (size_t i = 0; i < g_kq_deferred.size(); ++i) {
        if (g_kq_deferred[i].t == t || g_kq_deferred[i].data == t->data) {
            g_kq_deferred[i] = std::move(g_kq_deferred.back());
            g_kq_deferred.pop_back();
            --i;
        }
    }
}

kq_mask_deferred * kq_mask_deferred_find(const ggml_tensor * t) {
    if (!t || !t->data || (t->type != GGML_TYPE_F16 && t->type != GGML_TYPE_I32) || !ggml_is_contiguous(t)) {
        return nullptr;
    }
    for (auto & d : g_kq_deferred) {
        if (d.t == t && d.data == t->data && kq_mask_row_is(t, d.n_kv) &&
                ggml_nrows(t) == (int64_t) d.n_visible.size()) {
            return &d;
        }
    }
    return nullptr;
}
} // namespace

// TREELITE-b: see llama-kv-cache.h
static thread_local const ggml_tensor * g_kq_defer_blocked[4] = { nullptr, nullptr, nullptr, nullptr };

void llama_kq_mask_defer_block(const ggml_tensor * const * masks, size_t n) {
    for (size_t i = 0; i < 4; ++i) {
        g_kq_defer_blocked[i] = i < n ? masks[i] : nullptr;
    }
}

bool llama_kq_mask_deferred_set(const ggml_tensor * t, int64_t n_kv, std::vector<int32_t> && n_visible,
                                const char * tag, bool has_host_ref) {
    for (const ggml_tensor * b : g_kq_defer_blocked) {
        if (b != nullptr && b == t) {
            return false; // the caller fills the mask on the host
        }
    }
    if (!t || !t->data || n_kv <= 0 || !kq_mask_row_is(t, n_kv) ||
            !ggml_is_contiguous(t) || ggml_nrows(t) != (int64_t) n_visible.size()) {
        return false;
    }
    for (int32_t count : n_visible) {
        if (count < 0 || count > n_kv) {
            return false;
        }
    }
    std::lock_guard<std::mutex> lock(g_kq_deferred_mu);
    // Keep pending masks until their copies run. Under LLAMA_NK_DEV_MASK=1, evict only the oldest entry
    // whose copy has already run (copied == true); never drop a pending uncopied entry. If all 64 slots
    // hold pending entries, return false so the caller falls back to the host fill safely.
    if (llama_nk_dev_mask_enabled()) {
        for (size_t i = 0; i < g_kq_deferred.size(); ++i) {
            if (g_kq_deferred[i].t == t || g_kq_deferred[i].data == t->data) {
                g_kq_deferred.erase(g_kq_deferred.begin() + i);
                --i;
            }
        }
        if (g_kq_deferred.size() >= 64) {
            auto it = std::find_if(g_kq_deferred.begin(), g_kq_deferred.end(),
                    [](const kq_mask_deferred & d) { return d.copied; });
            if (it == g_kq_deferred.end()) {
                return false;
            }
            g_kq_deferred.erase(it);
        }
    } else if (g_kq_deferred.size() >= 64) {
        return false;
    }
    g_kq_deferred.push_back({ t, t->data, n_kv, std::move(n_visible), tag ? tag : "kq", has_host_ref, false });
    return true;
}

static void kq_mask_deferred_fill_host_locked(kq_mask_deferred * d) {
    const ggml_fp16_t keep = ggml_fp32_to_fp16(0.0f), drop = ggml_fp32_to_fp16(-INFINITY);
    for (size_t i = 0; i < d->n_visible.size() && d->t->type == GGML_TYPE_I32; ++i) {
        const int64_t n_w = (d->n_kv + 31)/32;
        llama_kq_mask_prefix_bits((uint32_t *) d->data + n_w*i, n_w, d->n_visible[i]);
    }
    for (size_t i = 0; i < d->n_visible.size() && d->t->type == GGML_TYPE_F16; ++i) {
        ggml_fp16_t * row = (ggml_fp16_t *) d->data + (uint64_t) d->n_kv*i;
        std::fill(row, row + d->n_visible[i], keep);
        std::fill(row + d->n_visible[i], row + d->n_kv, drop);
    }
    // The host bytes now serve all later copies; keep slots only for pending fills.
    const size_t index = d - g_kq_deferred.data();
    if (index + 1 != g_kq_deferred.size()) {
        g_kq_deferred[index] = std::move(g_kq_deferred.back());
    }
    g_kq_deferred.pop_back();
}

bool llama_kq_mask_deferred_get(const ggml_tensor * t, std::vector<int32_t> & n_visible, int64_t * n_kv,
                                const char ** tag, bool * has_host_ref) {
    std::lock_guard<std::mutex> lock(g_kq_deferred_mu);
    auto * d = kq_mask_deferred_find(t);
    int64_t row0 = 0;
    int64_t n_rows = d ? (int64_t) d->n_visible.size() : 0;
    if (!d && t && t->view_src) {
        d = kq_mask_deferred_find(t->view_src);
        if (!d) {
            return false;
        }
        const size_t row_bytes = ggml_row_size(t->view_src->type, t->view_src->ne[0]);
        const bool ok = t->type == t->view_src->type && ggml_is_contiguous(t) && t->ne[0] == t->view_src->ne[0] &&
                t->nb[1] == row_bytes && t->view_offs % row_bytes == 0 &&
                (const char *) t->data == (const char *) d->data + t->view_offs;
        row0 = ok ? (int64_t) (t->view_offs / row_bytes) : -1;
        n_rows = ok ? ggml_nrows(t) : 0;
        if (!ok || row0 < 0 || n_rows <= 0 || row0 + n_rows > (int64_t) d->n_visible.size()) {
            kq_mask_deferred_fill_host_locked(d);
            return false;
        }
    }
    if (!d) {
        return false;
    }
    if (row0 + n_rows == (int64_t) d->n_visible.size()) {
        d->copied = true;
    }
    n_visible.assign(d->n_visible.begin() + row0, d->n_visible.begin() + row0 + n_rows);  // a copy: another context may replace the record after the lock is released
    *n_kv     = d->n_kv;
    if (tag) {
        *tag = d->tag;
    }
    if (has_host_ref) {
        *has_host_ref = d->has_host_ref;
    }
    return true;
}

void llama_kq_mask_deferred_fill_host(const ggml_tensor * t) {
    std::lock_guard<std::mutex> lock(g_kq_deferred_mu);
    auto * d = kq_mask_deferred_find(t && t->view_src ? t->view_src : t);
    if (d) {
        kq_mask_deferred_fill_host_locked(d);
    }
}

// [NANO-GPU-MASK] Generalized deferred GPU mask table (F16/F32, causal/non-causal/SWA + sinks, view-aware).
static_assert((int) LLAMA_SWA_TYPE_NONE      == (int) GGML_GPU_MASK_SWA_NONE,      "SWA_NONE mismatch");
static_assert((int) LLAMA_SWA_TYPE_STANDARD  == (int) GGML_GPU_MASK_SWA_STANDARD,  "SWA_STANDARD mismatch");
static_assert((int) LLAMA_SWA_TYPE_CHUNKED   == (int) GGML_GPU_MASK_SWA_CHUNKED,   "SWA_CHUNKED mismatch");
static_assert((int) LLAMA_SWA_TYPE_SYMMETRIC == (int) GGML_GPU_MASK_SWA_SYMMETRIC, "SWA_SYMMETRIC mismatch");

namespace {
struct gpu_mask_deferred {
    const ggml_tensor *            t            = nullptr;
    void *                         data         = nullptr;
    ggml_type                      type         = GGML_TYPE_F16;
    int64_t                        n_kv         = 0;
    std::vector<ggml_gpu_mask_row> rows;
    const char *                   tag          = "gpu_mask";
    bool                           has_host_ref = false;
    bool                           copied       = false;
};
std::mutex                     g_gm_deferred_mu;
std::atomic<bool>              g_gm_selfdraft { false };
std::vector<gpu_mask_deferred> g_gm_deferred;

gpu_mask_deferred * gpu_mask_deferred_find(const ggml_tensor * t) {
    if (!t || !t->data || (t->type != GGML_TYPE_F16 && t->type != GGML_TYPE_F32) || !ggml_is_contiguous(t)) {
        return nullptr;
    }
    for (auto & d : g_gm_deferred) {
        if (d.t == t && d.data == t->data && d.type == t->type && t->ne[0] == d.n_kv &&
                ggml_nrows(t) == (int64_t) d.rows.size()) {
            return &d;
        }
    }
    return nullptr;
}

void gpu_mask_deferred_fill_host_locked(gpu_mask_deferred * d) {
    if (d->type == GGML_TYPE_F16) {
        ggml_gpu_mask_fill_host_f16((uint16_t *) d->data, d->rows.data(), (int64_t) d->rows.size(), d->n_kv);
    } else {
        ggml_gpu_mask_fill_host_f32((uint32_t *) d->data, d->rows.data(), (int64_t) d->rows.size(), d->n_kv);
    }
    const size_t index = (size_t) (d - g_gm_deferred.data());
    if (index + 1 != g_gm_deferred.size()) {
        g_gm_deferred[index] = std::move(g_gm_deferred.back());
    }
    g_gm_deferred.pop_back();
}
} // namespace

bool llama_gpu_mask_in_use() {
    return ggml_gpu_mask_enabled() || g_gm_selfdraft.load(std::memory_order_relaxed);
}

void llama_gpu_mask_deferred_drop(const ggml_tensor * t) {
    if (!t) {
        return;
    }
    std::lock_guard<std::mutex> lock(g_gm_deferred_mu);
    for (size_t i = 0; i < g_gm_deferred.size(); ++i) {
        if (g_gm_deferred[i].t == t || (t->data != nullptr && g_gm_deferred[i].data == t->data)) {
            g_gm_deferred[i] = std::move(g_gm_deferred.back());
            g_gm_deferred.pop_back();
            --i;
        }
    }
}

bool llama_gpu_mask_deferred_set(const ggml_tensor * t, int64_t n_kv, std::vector<ggml_gpu_mask_row> && rows,
                                 const char * tag, bool has_host_ref) {
    for (const ggml_tensor * b : g_kq_defer_blocked) {
        if (b != nullptr && b == t) {
            return false;
        }
    }
    if (!t || !t->data || (t->type != GGML_TYPE_F16 && t->type != GGML_TYPE_F32) ||
            n_kv <= 0 || t->ne[0] != n_kv || !ggml_is_contiguous(t) ||
            ggml_nrows(t) != (int64_t) rows.size() || rows.empty()) {
        return false;
    }
    std::lock_guard<std::mutex> lock(g_gm_deferred_mu);
    for (size_t i = 0; i < g_gm_deferred.size(); ++i) {
        if (g_gm_deferred[i].t == t || g_gm_deferred[i].data == t->data) {
            g_gm_deferred.erase(g_gm_deferred.begin() + i);
            --i;
        }
    }
    if (g_gm_deferred.size() >= 64) {
        auto it = std::find_if(g_gm_deferred.begin(), g_gm_deferred.end(),
                [](const gpu_mask_deferred & d) { return d.copied; });
        if (it == g_gm_deferred.end()) {
            return false;
        }
        g_gm_deferred.erase(it);
    }
    g_gm_deferred.push_back({ t, t->data, t->type, n_kv, std::move(rows), tag ? tag : "gpu_mask", has_host_ref, false });
    return true;
}

bool llama_gpu_mask_deferred_get(const ggml_tensor * t, std::vector<ggml_gpu_mask_row> & rows, int64_t * n_kv,
                                 const char ** tag, bool * has_host_ref) {
    std::lock_guard<std::mutex> lock(g_gm_deferred_mu);
    auto * d = gpu_mask_deferred_find(t);
    int64_t row0   = 0;
    int64_t n_rows = d ? (int64_t) d->rows.size() : 0;
    if (!d && t && t->view_src) {
        d = gpu_mask_deferred_find(t->view_src);
        if (!d) {
            return false;
        }
        const size_t elem_bytes = d->type == GGML_TYPE_F16 ? sizeof(ggml_fp16_t) : sizeof(float);
        const size_t row_bytes  = (size_t) d->n_kv * elem_bytes;
        const bool ok = t->type == d->type && ggml_is_contiguous(t) && t->ne[0] == d->n_kv &&
                t->nb[1] == row_bytes && t->view_offs % row_bytes == 0 &&
                (const char *) t->data == (const char *) d->data + t->view_offs;
        row0   = ok ? (int64_t) (t->view_offs / row_bytes) : -1;
        n_rows = ok ? ggml_nrows(t) : 0;
        if (!ok || row0 < 0 || n_rows <= 0 || row0 + n_rows > (int64_t) d->rows.size()) {
            gpu_mask_deferred_fill_host_locked(d);
            return false;
        }
    }
    if (!d) {
        return false;
    }
    if (row0 + n_rows == (int64_t) d->rows.size()) {
        d->copied = true;
    }
    rows.assign(d->rows.begin() + row0, d->rows.begin() + row0 + n_rows);
    *n_kv = d->n_kv;
    if (tag) {
        *tag = d->tag;
    }
    if (has_host_ref) {
        *has_host_ref = d->has_host_ref;
    }
    return true;
}

void llama_gpu_mask_deferred_fill_host(const ggml_tensor * t) {
    if (!t) {
        return;
    }
    std::lock_guard<std::mutex> lock(g_gm_deferred_mu);
    auto * d = gpu_mask_deferred_find(t->view_src ? t->view_src : t);
    if (d) {
        gpu_mask_deferred_fill_host_locked(d);
    }
}

// LLAMA_KQ_POSMASK: deferred position-compare masks, expanded on the card at input copy (llama-pos-mask.h)
namespace {
struct pos_mask_deferred {
    const ggml_tensor *  t    = nullptr;
    void *               data = nullptr;
    ggml_pos_mask_params p    = {};
    std::vector<int32_t> desc;
};
std::mutex                     g_pm_deferred_mu;
std::vector<pos_mask_deferred> g_pm_deferred;

pos_mask_deferred * pos_mask_deferred_find(const ggml_tensor * t) {
    for (auto & d : g_pm_deferred) {
        if (d.t == t && d.data == t->data) {
            return &d;
        }
    }
    return nullptr;
}
} // namespace

void llama_pos_mask_deferred_drop(const ggml_tensor * t) {
    if (!t) {
        return;
    }
    std::lock_guard<std::mutex> lock(g_pm_deferred_mu);
    for (size_t i = 0; i < g_pm_deferred.size(); ++i) {
        if (g_pm_deferred[i].t == t || (t->data != nullptr && g_pm_deferred[i].data == t->data)) {
            g_pm_deferred[i] = std::move(g_pm_deferred.back());
            g_pm_deferred.pop_back();
            --i;
        }
    }
}

static bool llama_pos_mask_deferred_set(const ggml_tensor * t, const ggml_pos_mask_params & p, std::vector<int32_t> && desc) {
    for (const ggml_tensor * b : g_kq_defer_blocked) {
        if (b != nullptr && b == t) {
            return false;
        }
    }
    if (!t || !t->data || !ggml_is_contiguous(t) || ggml_nrows(t) != p.n_rows) {
        return false;
    }
    llama_pos_mask_deferred_drop(t);
    std::lock_guard<std::mutex> lock(g_pm_deferred_mu);
    if (g_pm_deferred.size() >= 64) {
        return false;
    }
    g_pm_deferred.push_back({ t, t->data, p, std::move(desc) });
    return true;
}

bool llama_pos_mask_deferred_get(const ggml_tensor * t, ggml_pos_mask_params & p, std::vector<int32_t> & desc) {
    if (!t) {
        return false;
    }
    std::lock_guard<std::mutex> lock(g_pm_deferred_mu);
    const auto * d = pos_mask_deferred_find(t);
    if (!d) {
        return false;
    }
    p    = d->p;
    desc = d->desc;
    return true;
}

void llama_pos_mask_deferred_fill_host(const ggml_tensor * t) {
    if (!t) {
        return;
    }
    std::lock_guard<std::mutex> lock(g_pm_deferred_mu);
    auto * d = pos_mask_deferred_find(t->view_src ? t->view_src : t);
    if (d) {
        const ggml_tensor * m = d->t;
        ggml_pos_mask_fill_host(d->p, d->desc.data(), d->data, (int) ggml_type_size(m->type), m->type == GGML_TYPE_I32);
        const size_t index = (size_t) (d - g_pm_deferred.data());
        if (index + 1 != g_pm_deferred.size()) {
            g_pm_deferred[index] = std::move(g_pm_deferred.back());
        }
        g_pm_deferred.pop_back();
    }
}

// the visible-cell count of each row, if the used cells are contiguous from 0 and ascending in position (no M-RoPE)
static bool kq_mask_mu_fast_enabled() {
    static const bool v = [] {
        const char * e = getenv("LLAMA_KQ_MASK_MU_FAST");
        return e == nullptr || strcmp(e, "0") != 0;
    }();
    return v;
}

static bool sj_nonseq_enabled() {
    static const bool v = [] {
        const char * e = getenv("LLAMA_SJ_NONSEQ");
        return e == nullptr || strcmp(e, "0") != 0;
    }();
    return v;
}

bool llama_kv_cache::is_sj_kvarn_nonseq_ok() const {
    return sj_kvarn.enabled() && !sj_kvarn_swa && n_stream > 1 &&
           llama_lsa_cfg().mode == llama_lsa_config::OFF && sj_nonseq_enabled();
}

bool llama_kv_cache::slot_gap_half_ok() const {
    if (n_stream <= 1 || model.devices.size() > 1 || other != nullptr || tree1seq_has_any() ||
            llama_lsa_cfg().mode != llama_lsa_config::OFF) {
        return false;
    }
    if (sj_kvarn.enabled()) {
        return sj_nonseq_enabled(); // several streams: one node a stream by the list of streams, the window half as well
    }
    // build_attn_mha takes the K/V views with a stride: flash attention over plain rows
    const auto plain = [](ggml_type t) { return t == GGML_TYPE_F16 || t == GGML_TYPE_BF16 || t == GGML_TYPE_Q8_0; };
    return !v_trans && plain(type_k()) && plain(type_v());
}

bool llama_kv_cache::is_hydra_active() const {
    return llama_hydra_active(model);
}

// the visible-cell count of each row, if the used cells are contiguous from 0 and ascending in position.
// For M-RoPE (is_pos_2d), a row is still an exact prefix iff no used cell at the same 1D position has a greater 2D (y, x).
static bool kq_mask_seq_prefix_counts(const llama_kv_cells & cells, const llama_ubatch * ubatch, int64_t n_kv,
                                      std::vector<int32_t> & out) {
    if (cells.used_min() != 0 || cells.used_max_p1() != cells.get_used()) {
        return false;
    }
    const llama_pos * pos = cells.pos_data();
    const int64_t n_prefix = std::min<int64_t>(n_kv, cells.used_max_p1());
    if (!cells.is_prefix_pos_ordered((uint32_t) n_prefix)) { // looks at new cells only
        return false;
    }
    const bool is_2d = ubatch->is_pos_2d();
    out.resize(ubatch->n_tokens);
    for (uint32_t i = 0; i < ubatch->n_tokens; ++i) {
        const llama_pos p1 = ubatch->pos[i];
        const int64_t hi = std::upper_bound(pos, pos + n_prefix, p1) - pos;
        if (is_2d) {
            const llama_pos p1_y = ubatch->pos[i + ubatch->n_tokens];
            const llama_pos p1_x = ubatch->pos[i + ubatch->n_tokens * 2];
            for (int64_t j = hi - 1; j >= 0 && pos[j] == p1; --j) {
                if (cells.ext_get((uint32_t) j).is_2d_gt(p1_x, p1_y)) {
                    return false;
                }
            }
        }
        out[i] = (int32_t) hi;
    }
    return true;
}

template<typename T>
static void set_input_kq_mask_seq_prefix(const llama_kv_cells & cells, const llama_ubatch * ubatch, int64_t n_kv, T * data) {
    const T mask_keep = llama_cast<T>(0.0f);
    const T mask_drop = llama_cast<T>(-INFINITY);

    const bool is_2d = ubatch->is_pos_2d();

    const llama_pos * pos = cells.pos_data();

    // LLAMA_KQ_MASK_RUNS: with the used cells contiguous from 0 and ascending in position, row i is one run of keep
    // (the cells up to the query position) and one run of drop, so it is written as two fills, split by rows across
    // threads. Same values as the loop below (the 100K B1 prompt refills this mask for every attention layer).
    const int runs = kq_mask_runs_threads();
    if (runs > 0 && !is_2d) {
        const int64_t n_prefix = std::min<int64_t>(n_kv, cells.used_max_p1());
        bool ordered = cells.used_min() == 0 && cells.used_max_p1() == cells.get_used();
        for (int64_t j = 1; ordered && j < n_prefix; ++j) {
            ordered = pos[j - 1] <= pos[j];
        }
        if (ordered) {
            const int64_t n_rows = ubatch->n_tokens;
            auto fill_rows = [&](int64_t r0, int64_t r1) {
                for (int64_t i = r0; i < r1; ++i) {
                    const int64_t n_visible = std::upper_bound(pos, pos + n_prefix, ubatch->pos[i]) - pos;
                    T * row = data + (uint64_t) n_kv*i;
                    std::fill(row, row + n_visible, mask_keep);
                    std::fill(row + n_visible, row + n_kv, mask_drop);
                }
            };
            const int64_t n_threads = std::min<int64_t>(runs, std::max<int64_t>(1, n_rows*n_kv/(1 << 20)));
            std::vector<std::thread> workers;
            for (int64_t t = 1; t < n_threads; ++t) {
                workers.emplace_back(fill_rows, n_rows*t/n_threads, n_rows*(t + 1)/n_threads);
            }
            fill_rows(0, n_rows/n_threads);
            for (auto & w : workers) {
                w.join();
            }
            return;
        }
    }

    for (uint32_t i = 0; i < ubatch->n_tokens; ++i) {
        const llama_pos p1 = ubatch->pos[i];

        T * row = data + (uint64_t) n_kv*i;

        // p1 >= 0 and empty cells hold -1, so one unsigned compare covers both "used" and "p0 <= p1"
        const uint32_t u1 = (uint32_t) p1;
        for (int64_t j = 0; j < n_kv; ++j) {
            row[j] = (uint32_t) pos[j] <= u1 ? mask_keep : mask_drop;
        }

        if (is_2d) {
            // the same-position cells, from the sequence's (pos, cell) set: every used cell carries the row's sequence
            const llama_pos p1_x = ubatch->pos[i + ubatch->n_tokens*2];
            const llama_pos p1_y = ubatch->pos[i + ubatch->n_tokens];
            const auto & sp = cells.seq_pos_get(ubatch->seq_id[i][0]);
            for (auto it = sp.lower_bound({ p1, 0u }); it != sp.end() && it->first == p1; ++it) {
                if ((int64_t) it->second < n_kv && cells.ext_get(it->second).is_2d_gt(p1_x, p1_y)) {
                    row[it->second] = mask_drop;
                }
            }
        }
    }
}

// LSA probe: positions of the KV cells (single stream) and of the query rows, for the sink/window keep rule
void llama_kv_cache::set_input_lsa_pos(ggml_tensor * cell_pos, ggml_tensor * q_pos, const llama_ubatch * ubatch) const {
    const int64_t n_kv     = cell_pos->ne[0];
    const int64_t n_tokens = q_pos->ne[1];
    GGML_ASSERT(cell_pos->type == GGML_TYPE_F32 && q_pos->type == GGML_TYPE_F32);
    GGML_ASSERT(n_tokens == (int64_t) ubatch->n_tokens);

    const auto & cells = v_cells.at(seq_to_stream[ubatch->seq_id[0][0]]);

    std::vector<float> cp(n_kv);
    for (int64_t j = 0; j < n_kv; ++j) {
        cp[j] = j < (int64_t) cells.size() && !cells.is_empty(j) ? (float) cells.pos_get(j) : 1e9f;
    }
    ggml_backend_tensor_set(cell_pos, cp.data(), 0, n_kv*sizeof(float));

    std::vector<float> qp(n_tokens);
    for (int64_t i = 0; i < n_tokens; ++i) {
        qp[i] = (float) ubatch->pos[i];
    }
    ggml_backend_tensor_set(q_pos, qp.data(), 0, n_tokens*sizeof(float));
}

// the dense (column = cell) KQ mask fill with this fork's fast paths; set_input_attn_mask() is the upstream entry point
// rows != nullptr: upstream kv_rows (column c is cell rows[c]); the fork's fast paths and the [#175] bit mask then stay off
// LLAMA_KQ_POSMASK_TREE: the drops of tree1seq_patch_mask (row of column ci hides the cell of every column cj >= 1
// that is not its ancestor) as keep bits over one 64-cell window; false if the columns' cells span more than 64
bool llama_kv_cache::tree1seq_pos_mask_keep(const llama_ubatch * ubatch, int64_t n_kv, ggml_pos_mask_params & p,
        std::vector<int32_t> & desc) const {
    int64_t c_min = INT64_MAX;
    int64_t c_max = -1;
    for (const auto & [seq, t] : tree1) {
        const size_t n = t.parent.size();
        if (!t.live) {
            continue;
        }
        if (t.anc.size() != n || t.col_ub.size() != n || t.col_ubpos.size() != n || t.col_cell.size() != n) {
            return false;
        }
        if (std::find(t.col_ubpos.begin(), t.col_ubpos.end(), ubatch->pos) != t.col_ubpos.end()) {
            llama_pos_mask_tree_span(t.col_cell.data(), (int32_t) n, n_kv, c_min, c_max);
        }
    }
    if (c_max < 0) {
        return true; // no column of a live tree in this ubatch: nothing to hide
    }
    if (c_max - c_min >= 64) {
        return false;
    }
    p.tail_c0 = (int32_t) c_min;
    auto * rows = (ggml_pos_mask_qrow *) (desc.data() + (size_t) p.n_groups*p.n_kv);
    std::vector<uint8_t> here;
    for (const auto & [seq, t] : tree1) {
        if (!t.live) {
            continue;
        }
        const size_t n = t.parent.size();
        here.resize(n);
        for (size_t ci = 0; ci < n; ++ci) {
            here[ci] = t.col_ubpos[ci] == ubatch->pos; // else a column of another ubatch (declined split)
        }
        if (!llama_pos_mask_tree_fold(t.anc.data(), t.col_ub.data(), t.col_cell.data(), here.data(),
                    (int32_t) n, n_kv, c_min, rows, p.n_rows)) {
            return false;
        }
    }
    return true;
}

bool llama_kv_cache::set_input_kq_mask_pos(ggml_tensor * dst, const llama_ubatch * ubatch, bool causal_attn, bool tree) const {
    if (ggml_pos_mask_mode() <= 0 || !kq_mask_defer_ok || hparams.use_alibi || ubatch == nullptr ||
            ubatch->n_tokens == 0 || ubatch->is_pos_2d() || ubatch->pos == nullptr || ubatch->seq_id == nullptr ||
            !dst->buffer || !ggml_backend_buffer_is_host(dst->buffer) || !ggml_is_contiguous(dst) ||
            ggml_nrows(dst) != (int64_t) ubatch->n_tokens || (swa_type != LLAMA_SWA_TYPE_NONE && n_swa == 0)) {
        return false;
    }
    if (!causal_attn && hparams.non_causal_type == LLAMA_NON_CAUSAL_TYPE_SWA_ONLY) {
        causal_attn = swa_type == LLAMA_SWA_TYPE_NONE;
    }
    if (!causal_attn && hparams.non_causal_type == LLAMA_NON_CAUSAL_TYPE_DENSE_ONLY) {
        causal_attn = swa_type != LLAMA_SWA_TYPE_NONE;
    }
    if (!causal_attn && swa_type != LLAMA_SWA_TYPE_NONE && hparams.non_causal_type == LLAMA_NON_CAUSAL_TYPE_SWA_FULL) {
        return false; // the window then depends on the sequence's first position in the ubatch
    }
    const bool packed = dst->type == GGML_TYPE_I32;
    const int64_t n_kv = packed ? (int64_t) dst->op_params[0] : dst->ne[0];
    if (packed ? dst->ne[0] != (n_kv + 31)/32 : (dst->type != GGML_TYPE_F16 && dst->type != GGML_TYPE_F32)) {
        return false;
    }

    const uint32_t n_tokens = ubatch->n_tokens;
    std::vector<llama_seq_id> q_seq(n_tokens);
    for (uint32_t i = 0; i < n_tokens; ++i) {
        q_seq[i] = ubatch->seq_id[i][0];
        if (q_seq[i] < 0 || (size_t) q_seq[i] >= seq_to_stream.size()) {
            return false;
        }
    }
    ggml_pos_mask_params p = {};
    p.causal     = causal_attn ? 1 : 0;
    p.n_swa      = (int32_t) n_swa;
    p.swa_type   = (int32_t) swa_type;
    p.n_swa_sink = (int32_t) n_swa_sink;
    std::vector<int32_t> desc;
    const auto cells_of = [&](llama_seq_id seq) -> const llama_kv_cells & { return v_cells.at(seq_to_stream[seq]); };
    if (!llama_pos_mask_build(ubatch->pos, q_seq.data(), n_tokens, n_kv, cells_of, p, desc)) {
        return false;
    }
    if (tree && !tree1seq_pos_mask_keep(ubatch, n_kv, p, desc)) {
        return false;
    }
    // mode 1: only where the descriptor is at most half the mask (decode rows keep the existing fills)
    if (ggml_pos_mask_mode() == 1 && 2*desc.size()*sizeof(int32_t) > ggml_nbytes(dst)) {
        return false;
    }
    return llama_pos_mask_deferred_set(dst, p, std::move(desc));
}

// LLAMA_KQ_MASKFREE: the KQPOS input is [ggml_pos_mask_params | kv_pos[n_groups][n_kv] | rows[n_rows]] (ggml-fa-mask.h).
// The graph only builds it where this fill cannot fail (llm_graph_kqpos_want), so a failure here is a gating bug.
void llama_kv_cache::set_input_kq_pos(ggml_tensor * dst, const llama_ubatch * ubatch, bool causal_attn, bool block_uniform) const {
    GGML_ASSERT(ggml_kqpos_input_is(dst) && ggml_backend_buffer_is_host(dst->buffer));
    GGML_ASSERT(!block_uniform && "LLAMA_KQ_MASKFREE: block-uniform masks keep the dense table");
    // a deferred dense fill recorded for a tensor that once sat at this address would overwrite the descriptor
    kq_mask_deferred_drop(dst);
    llama_gpu_mask_deferred_drop(dst);
    llama_pos_mask_deferred_drop(dst);
    const int64_t  n_kv     = dst->op_params[0];
    const uint32_t n_tokens = ubatch->n_tokens;
    GGML_ASSERT(dst->op_params[2] == (int32_t) n_tokens && n_tokens > 0 && ubatch->pos && ubatch->seq_id);
    GGML_ASSERT(!ubatch->is_pos_2d() && !hparams.use_alibi && (swa_type == LLAMA_SWA_TYPE_NONE || n_swa > 0));
    if (!causal_attn && hparams.non_causal_type == LLAMA_NON_CAUSAL_TYPE_SWA_ONLY) {
        causal_attn = swa_type == LLAMA_SWA_TYPE_NONE;
    }
    if (!causal_attn && hparams.non_causal_type == LLAMA_NON_CAUSAL_TYPE_DENSE_ONLY) {
        causal_attn = swa_type != LLAMA_SWA_TYPE_NONE;
    }
    GGML_ASSERT(!(!causal_attn && swa_type != LLAMA_SWA_TYPE_NONE && hparams.non_causal_type == LLAMA_NON_CAUSAL_TYPE_SWA_FULL));

    std::vector<llama_seq_id> q_seq(n_tokens);
    for (uint32_t i = 0; i < n_tokens; ++i) {
        q_seq[i] = ubatch->seq_id[i][0];
        GGML_ASSERT(q_seq[i] >= 0 && (size_t) q_seq[i] < seq_to_stream.size());
    }
    ggml_pos_mask_params p = {};
    p.causal     = causal_attn ? 1 : 0;
    p.n_swa      = (int32_t) n_swa;
    p.swa_type   = (int32_t) swa_type;
    p.n_swa_sink = (int32_t) n_swa_sink;
    std::vector<int32_t> desc;
    const auto cells_of = [&](llama_seq_id seq) -> const llama_kv_cells & { return v_cells.at(seq_to_stream[seq]); };
    bool ok = llama_pos_mask_build(ubatch->pos, q_seq.data(), n_tokens, n_kv, cells_of, p, desc);
    if (ok && tree1seq_live(ubatch)) {
        ok = tree1seq_pos_mask_keep(ubatch, n_kv, p, desc);
    }
    GGML_ASSERT(ok && "LLAMA_KQ_MASKFREE: position descriptor not buildable for this ubatch (set LLAMA_KQ_MASKFREE=0)");
    static_assert(sizeof(ggml_pos_mask_params) == GGML_KQPOS_HDR*sizeof(int32_t), "KQPOS header");
    GGML_ASSERT(p.n_groups <= dst->op_params[3] && GGML_KQPOS_HDR + (int64_t) desc.size() <= dst->ne[0]);
    int32_t * out = (int32_t *) dst->data;
    memcpy(out, &p, sizeof(p));
    memcpy(out + GGML_KQPOS_HDR, desc.data(), desc.size()*sizeof(int32_t));
}

void llama_kv_cache::set_input_kq_mask(ggml_tensor * dst, const llama_ubatch * ubatch, bool causal_attn,
        const int32_t * rows, bool block_uniform, bool allow_defer) const {
    const uint32_t n_tokens = ubatch->n_tokens;

    if (allow_defer && (llama_kq_mask_device_enabled() || llama_nk_dev_mask_enabled())) {
        kq_mask_deferred_drop(dst);  // a previous deferred fill of this tensor is stale now
    }
    if (llama_gpu_mask_in_use()) {
        // always: a TREE1SEQ ubatch (allow_defer == false) fills + patches the host mask, and a record kept
        // from an earlier ubatch of this tensor would otherwise overwrite it on the card
        llama_gpu_mask_deferred_drop(dst);
    }
    if (ggml_pos_mask_mode() > 0) {
        llama_pos_mask_deferred_drop(dst);
    }

    GGML_ASSERT(ggml_backend_buffer_is_host(dst->buffer));

    if (const int32_t first = ggml_kq_mask_first(dst); first > 0 && dst->type != GGML_TYPE_I32) { // [SWA_VIEW] column c is cell first + c
        GGML_ASSERT(rows == nullptr && dst->ne[3] == 1);
        thread_local std::vector<int32_t> cells_of;
        cells_of.resize(dst->ne[0]);
        std::iota(cells_of.begin(), cells_of.end(), first);
        ggml_tensor view = *dst;
        ggml_kq_mask_set_first(&view, 0);
        set_input_kq_mask(&view, ubatch, causal_attn, cells_of.data(), block_uniform, /*allow_defer=*/ false);
        return;
    }

    if (dst->type == GGML_TYPE_I32) {
        GGML_ASSERT(rows == nullptr && "kv_rows: not supported with the [#175] bit-packed KQ mask");
        // [#175] one bit per KV position (bit j%32 of word j/32 set = visible).
        // Positions past n_kv in the last word stay masked; general layouts use the F16 fallback below.
        const int64_t n_kv = dst->op_params[0];
        const int64_t n_w  = dst->ne[0];
        GGML_ASSERT(n_kv > 0 && n_w == (n_kv + 31)/32);
        static std::atomic_flag logged = ATOMIC_FLAG_INIT;
        if (n_tokens > 64 && !logged.test_and_set(std::memory_order_relaxed)) {
            LLAMA_LOG_WARN("[KQ_MASK_BITS] one-bit attention mask for prompt batches (first: %u tokens, %lld cells, %lld streams); LLAMA_KQ_MASK_PROMPT_BITS=0 = F16\n",
                    n_tokens, (long long) n_kv, (long long) dst->ne[3]);
        }

        // fork: pack the common sequence-prefix mask without an intermediate F16 allocation.
        if (dst->ne[3] == 1 && causal_attn && swa_type == LLAMA_SWA_TYPE_NONE && !hparams.use_alibi && !block_uniform &&
                n_tokens > 0 && !ubatch->is_pos_2d() && kq_mask_fast_enabled() && !ubatch->is_ragged()) {
            const llama_seq_id seq_id = ubatch->seq_id[0][0];
            const auto & cells = v_cells.at(seq_to_stream[seq_id]);
            bool ok = n_kv <= (int64_t) cells.size();
            for (uint32_t i = 0; ok && i < n_tokens; ++i) {
                const llama_seq_id seq = ubatch->seq_id[i][0];
                ok = ubatch->pos[i] >= 0 && (seq == seq_id || cells.seq_covers_used(seq));
            }
            if (ok && cells.seq_covers_used(seq_id)) {
                const llama_pos * pos = cells.pos_data();
                uint32_t * words = (uint32_t *) dst->data;
                // A contiguous used range rules out holes. A query at the maximum position sees every used cell.
                const int64_t n_prefix = std::min<int64_t>(n_kv, cells.used_max_p1());
                bool ordered = cells.used_min() == 0 && cells.used_max_p1() == cells.get_used();
                const bool all_visible = n_tokens == 1 && ubatch->pos[0] >= cells.seq_pos_max(seq_id);
                const auto & seq_pos = cells.seq_pos_get(seq_id);
                auto first_hidden = seq_pos.end();
                bool clear_tail = false;
                if (ordered && !all_visible && n_tokens <= 32) {
                    const llama_pos min_query = *std::min_element(ubatch->pos, ubatch->pos + n_tokens);
                    first_hidden = seq_pos.upper_bound({ min_query, UINT32_MAX });
                    auto tail_end = first_hidden;
                    for (uint32_t n = 0; tail_end != seq_pos.end() && n < 32; ++n) {
                        ++tail_end;
                    }
                    clear_tail = tail_end == seq_pos.end();
                }
                // Recent queries need only clear future cells; their physical order does not matter.
                if (ordered && !all_visible && !clear_tail) {
                    ordered = cells.is_prefix_pos_ordered((uint32_t) n_prefix); // looks at new cells only
                }
                if (ordered && allow_defer && n_tokens > 32 && kq_mask_defer_ok && llama_kq_mask_device_enabled() && dst->ne[1] == (int64_t) n_tokens) {
                    std::vector<int32_t> counts(n_tokens); // the card fills the rows of a prompt batch
                    for (uint32_t i = 0; i < n_tokens; ++i) {
                        counts[i] = (int32_t) (std::upper_bound(pos, pos + n_prefix, ubatch->pos[i]) - pos);
                    }
                    if (llama_kq_mask_deferred_set(dst, n_kv, std::move(counts), "kq_bits", false)) {
                        return;
                    }
                }
                if (ordered) {
                    for (uint32_t i = 0; i < n_tokens; ++i) {
                        const int64_t n_visible = all_visible || clear_tail ? n_prefix : std::upper_bound(pos, pos + n_prefix, ubatch->pos[i]) - pos;
                        uint32_t * row = words + i*n_w;
                        llama_kq_mask_prefix_bits(row, n_w, n_visible);
                        if (clear_tail) {
                            for (auto it = first_hidden; it != seq_pos.end(); ++it) {
                                if (it->first > ubatch->pos[i] && it->second < n_prefix) {
                                    row[it->second/32] &= ~(uint32_t(1) << (it->second%32));
                                }
                            }
                        }
                    }
                    return;
                }
                for (uint32_t i = 0; i < n_tokens; ++i) {
                    const uint32_t query_pos = (uint32_t) ubatch->pos[i];
                    for (int64_t iw = 0; iw < n_w; ++iw) {
                        uint32_t bits = 0;
                        const int64_t end = std::min<int64_t>(32, n_kv - 32*iw);
                        for (int64_t b = 0; b < end; ++b) {
                            bits |= uint32_t((uint32_t) pos[32*iw + b] <= query_pos) << b;
                        }
                        words[i*n_w + iw] = bits;
                    }
                }
                return;
            }
        }

        if (allow_defer && !block_uniform && ggml_kq_mask_first(dst) == 0 && set_input_kq_mask_pos(dst, ubatch, causal_attn)) {
            return;
        }

        if (swa_type == LLAMA_SWA_TYPE_NONE && !hparams.use_alibi && !block_uniform && n_tokens > 0 && !ubatch->is_ragged() &&
                n_kv <= (int64_t) v_cells[0].size() && ggml_nrows(dst) == (int64_t) n_tokens) {
            const bool causal = causal_attn || hparams.non_causal_type == LLAMA_NON_CAUSAL_TYPE_SWA_ONLY; // the F16 fill below says the same
            llama_kq_mask_seq_bits(v_cells, seq_to_stream, *ubatch, n_kv, n_w, causal, (uint32_t *) dst->data);
            return;
        }

        thread_local std::vector<ggml_fp16_t> scratch;
        const int64_t n_rows = dst->ne[1]*dst->ne[2]*dst->ne[3];
        scratch.resize((size_t) (n_kv*n_rows));

        ggml_tensor tmp = *dst;
        tmp.type  = GGML_TYPE_F16;
        tmp.ne[0] = n_kv;
        tmp.nb[0] = sizeof(ggml_fp16_t);
        tmp.nb[1] = tmp.nb[0]*tmp.ne[0];
        tmp.nb[2] = tmp.nb[1]*tmp.ne[1];
        tmp.nb[3] = tmp.nb[2]*tmp.ne[2];
        tmp.data  = scratch.data();
        set_input_kq_mask(&tmp, ubatch, causal_attn, nullptr, block_uniform, /*allow_defer=*/ false);

        const ggml_fp16_t keep = ggml_fp32_to_fp16(0.0f);
        const ggml_fp16_t drop = ggml_fp32_to_fp16(-INFINITY);
        uint32_t * words = (uint32_t *) dst->data;
        llama_kq_mask_pack_rows(scratch.data(), words, n_rows, n_kv, n_w, keep, drop);
        return;
    }

    const int64_t n_kv     = dst->ne[0];
    const int64_t n_stream = dst->ne[3]; // num streams in the current ubatch

    GGML_ASSERT(n_tokens%n_stream == 0);

    // LLAMA_VERIFY_RAGGED: one mask [n_kv, n_tokens, 1, 1], rows stream-major; the fill below masks every row against
    // its own sequence's stream (v_cells[seq_to_stream[seq]]), so one run over all rows is the per-stream fill
    const bool ragged = ubatch->is_ragged() && this->n_stream > 1;
    GGML_ASSERT(!ragged || (n_stream == 1 && rows == nullptr));

    // n_tps == n_tokens_per_stream
    const int64_t n_tps = n_tokens/n_stream;

    // see llama_non_causal_type
    // only the SWA cache (or the SWA layers of a single cache) become non-causal
    if (!causal_attn && hparams.non_causal_type == LLAMA_NON_CAUSAL_TYPE_SWA_ONLY) {
        causal_attn = swa_type == LLAMA_SWA_TYPE_NONE;
    }
    if (!causal_attn && hparams.non_causal_type == LLAMA_NON_CAUSAL_TYPE_DENSE_ONLY) {
        causal_attn = swa_type != LLAMA_SWA_TYPE_NONE;
    }

    //const int64_t t_start = ggml_time_us();

    const args_set_input_attn_mask args = {
        /*.hparams          =*/ hparams,
        /*.ubatch           =*/ ubatch,
        /*.v_cells          =*/ v_cells,
        /*.seq_to_stream    =*/ seq_to_stream,
        /*.n_swa            =*/ n_swa,
        /*.swa_type         =*/ swa_type,
        /*.n_swa_sink       =*/ n_swa_sink,
        /*.n_kv             =*/ n_kv,
        /*.n_stream         =*/ n_stream,
        /*.n_tps            =*/ n_tps,
        /*.rows             =*/ rows,
        /*.block_uniform    =*/ block_uniform,
    };

    // [NANO-GPU-MASK] LLAMA_NANO_GPU_MASK=1 / GGML_CUDA_GPU_MASK=1 (default OFF):
    // Generalized GPU-side F16/F32 causal, non-causal, and SWA (+sink) mask generation using
    // O(1) verified prefix monotonicity and O(T log n_kv) binary searches per pass.
    if (allow_defer && ggml_gpu_mask_enabled() && kq_mask_defer_ok &&
            (dst->type == GGML_TYPE_F16 || dst->type == GGML_TYPE_F32) &&
            !hparams.use_alibi && rows == nullptr && !block_uniform && !ragged &&
            !ubatch->is_pos_2d() && n_tokens > 0 && ubatch->pos != nullptr &&
            ubatch->seq_id != nullptr && ubatch->n_seq_id != nullptr &&
            ggml_is_contiguous(dst) && ggml_nrows(dst) == (int64_t) n_tokens &&
            !(swa_type != LLAMA_SWA_TYPE_NONE && n_swa == 0) &&
            !(!causal_attn && swa_type != LLAMA_SWA_TYPE_NONE &&
              hparams.non_causal_type == LLAMA_NON_CAUSAL_TYPE_SWA_FULL)) {
        std::vector<ggml_gpu_mask_row> gm_rows(n_tokens);
        bool ok = true;
        if (n_stream == 1) {
            if (ubatch->n_seq_id[0] <= 0) {
                ok = false;
            }
            const llama_seq_id seq0 = ok ? ubatch->seq_id[0][0] : -1;
            if (seq0 < 0 || (size_t) seq0 >= seq_to_stream.size()) {
                ok = false;
            }
            if (ok) {
                const auto & cells = v_cells.at(seq_to_stream[seq0]);
                const int64_t n_prefix = std::min<int64_t>(n_kv, cells.used_max_p1());
                ok = n_kv <= (int64_t) cells.size() && cells.seq_covers_used(seq0) &&
                     cells.used_min() == 0 && cells.used_max_p1() == cells.get_used() &&
                     cells.is_prefix_pos_ordered((uint32_t) n_prefix);
                const llama_pos * pos = cells.pos_data();
                for (uint32_t i = 0; ok && i < n_tokens; ++i) {
                    if (ubatch->n_seq_id[i] <= 0 || ubatch->pos[i] < 0) {
                        ok = false;
                        break;
                    }
                    const llama_seq_id s = ubatch->seq_id[i][0];
                    if (s != seq0 && !cells.seq_covers_used(s)) {
                        ok = false;
                        break;
                    }
                    ok = ggml_gpu_mask_row_from_pos(pos, n_prefix, n_kv, ubatch->pos[i], causal_attn,
                            n_swa, (int32_t) swa_type, n_swa_sink, gm_rows[i]);
                }
            }
        } else {
            for (int64_t s = 0; ok && s < n_stream; ++s) {
                const uint32_t i0 = (uint32_t) (s * n_tps);
                if (ubatch->n_seq_id[i0] != 1) {
                    ok = false;
                    break;
                }
                const llama_seq_id seq_id = ubatch->seq_id[i0][0];
                if (seq_id < 0 || (size_t) seq_id >= seq_to_stream.size()) {
                    ok = false;
                    break;
                }
                const auto & cells = v_cells.at(seq_to_stream[seq_id]);
                const int64_t n_prefix = std::min<int64_t>(n_kv, cells.used_max_p1());
                if (n_kv > (int64_t) cells.size() || !cells.seq_covers_used(seq_id) ||
                        cells.used_min() != 0 || cells.used_max_p1() != cells.get_used() ||
                        !cells.is_prefix_pos_ordered((uint32_t) n_prefix)) {
                    ok = false;
                    break;
                }
                const llama_pos * pos = cells.pos_data();
                for (int64_t ii = 0; ok && ii < n_tps; ++ii) {
                    const uint32_t i = i0 + (uint32_t) ii;
                    if (ubatch->n_seq_id[i] != 1 || ubatch->seq_id[i][0] != seq_id || ubatch->pos[i] < 0) {
                        ok = false;
                        break;
                    }
                    ok = ggml_gpu_mask_row_from_pos(pos, n_prefix, n_kv, ubatch->pos[i], causal_attn,
                            n_swa, (int32_t) swa_type, n_swa_sink, gm_rows[i]);
                }
            }
        }
        if (ok) {
            const bool check = ggml_gpu_mask_check_enabled();
            const char * tag = swa_type != LLAMA_SWA_TYPE_NONE ? "gm_swa" : (causal_attn ? "gm_causal" : "gm_noncausal");
            if (llama_gpu_mask_deferred_set(dst, n_kv, std::move(gm_rows), tag, check)) {
                if (check) {
                    if (dst->type == GGML_TYPE_F16) {
                        set_input_attn_mask_impl<ggml_fp16_t>(args, (ggml_fp16_t *) dst->data, causal_attn);
                    } else {
                        set_input_attn_mask_impl<float>(args, (float *) dst->data, causal_attn);
                    }
                }
                return;
            }
        }
    }

    if (n_stream == 1 && causal_attn && swa_type == LLAMA_SWA_TYPE_NONE && !hparams.use_alibi && n_tokens > 0 &&
            rows == nullptr && !block_uniform && kq_mask_fast_enabled() && !ragged) {
        const llama_seq_id seq_id = ubatch->seq_id[0][0];
        const auto & cells = v_cells.at(seq_to_stream[seq_id]);
        bool ok = n_kv <= (int64_t) cells.size();
        for (uint32_t i = 0; ok && i < n_tokens; ++i) {
            const llama_seq_id s = ubatch->seq_id[i][0];
            ok = ubatch->pos[i] >= 0 && (s == seq_id || cells.seq_covers_used(s));
        }
        if (ok && cells.seq_covers_used(seq_id)) {
            if (allow_defer && dst->type == GGML_TYPE_F16 && kq_mask_defer_ok && llama_kq_mask_device_enabled() && dst->ne[1] == (int64_t) n_tokens &&
                    ggml_is_contiguous(dst)) {
                std::vector<int32_t> counts;
                const bool check = llama_nk_dev_mask_enabled() && llama_nk_dev_mask_check_enabled();
                if (kq_mask_seq_prefix_counts(cells, ubatch, n_kv, counts) &&
                        llama_kq_mask_deferred_set(dst, n_kv, std::move(counts), "kq_causal", check)) {
                    if (check) {
                        set_input_attn_mask_impl<ggml_fp16_t>(args, (ggml_fp16_t *) dst->data, causal_attn);
                    }
                    return;
                }
            }
            if (dst->type == GGML_TYPE_F16) {
                set_input_kq_mask_seq_prefix<ggml_fp16_t>(cells, ubatch, n_kv, (ggml_fp16_t *) dst->data);
            } else {
                set_input_kq_mask_seq_prefix<float>(cells, ubatch, n_kv, (float *) dst->data);
            }

            return;
        }
    }

    if (n_stream > 1 && causal_attn && swa_type == LLAMA_SWA_TYPE_NONE && !hparams.use_alibi && n_tokens > 0 &&
            rows == nullptr && !block_uniform && kq_mask_fast_enabled() && !ragged &&
            (dst->type == GGML_TYPE_F16 || dst->type == GGML_TYPE_F32) &&
            ggml_is_contiguous(dst) && ggml_nrows(dst) == (int64_t) n_tokens && !ubatch->is_pos_2d() &&
            kq_mask_mu_fast_enabled()) {
        std::vector<int32_t> counts(n_tokens);
        bool ok = true;
        for (int64_t s = 0; ok && s < n_stream; ++s) {
            const uint32_t i0 = (uint32_t) (s * n_tps);
            if (ubatch->n_seq_id[i0] != 1) {
                ok = false;
                break;
            }
            const llama_seq_id seq_id = ubatch->seq_id[i0][0];
            if (seq_id < 0 || (size_t) seq_id >= seq_to_stream.size()) {
                ok = false;
                break;
            }
            const auto & cells = v_cells.at(seq_to_stream[seq_id]);
            if (n_kv > (int64_t) cells.size() || !cells.seq_covers_used(seq_id) ||
                    cells.used_min() != 0 || cells.used_max_p1() != cells.get_used()) {
                ok = false;
                break;
            }
            const llama_pos * pos = cells.pos_data();
            const int64_t n_prefix = std::min<int64_t>(n_kv, cells.used_max_p1());
            for (int64_t j = 1; j < n_prefix; ++j) {
                if (pos[j - 1] > pos[j]) {
                    ok = false;
                    break;
                }
            }
            for (int64_t ii = 0; ok && ii < n_tps; ++ii) {
                const uint32_t i = i0 + (uint32_t) ii;
                if (ubatch->n_seq_id[i] != 1) {
                    ok = false;
                    break;
                }
                const llama_seq_id seq = ubatch->seq_id[i][0];
                if (ubatch->pos[i] < 0 || seq != seq_id) {
                    ok = false;
                    break;
                }
                counts[i] = (int32_t) (std::upper_bound(pos, pos + n_prefix, ubatch->pos[i]) - pos);
            }
        }
        if (ok) {
            if (dst->type == GGML_TYPE_F16) {
                const ggml_fp16_t keep = ggml_fp32_to_fp16(0.0f);
                const ggml_fp16_t drop = ggml_fp32_to_fp16(-INFINITY);
                ggml_fp16_t * data = (ggml_fp16_t *) dst->data;
                for (uint32_t i = 0; i < n_tokens; ++i) {
                    ggml_fp16_t * row = data + (uint64_t) n_kv * i;
                    std::fill(row, row + counts[i], keep);
                    std::fill(row + counts[i], row + n_kv, drop);
                }
            } else {
                float * data = (float *) dst->data;
                for (uint32_t i = 0; i < n_tokens; ++i) {
                    float * row = data + (uint64_t) n_kv * i;
                    std::fill(row, row + counts[i], 0.0f);
                    std::fill(row + counts[i], row + n_kv, -INFINITY);
                }
            }
            return;
        }
    }

    // NEONKERN (LLAMA_NK_DEV_MASK=1): non-causal dense F16 prefix mask (e.g. DSpark draft block).
    // With !causal_attn, !swa, !alibi, rows == nullptr, and contiguous used cells [0, used_max_p1())
    // covered by each row's sequence, every row i is an exact prefix [0, min(n_kv, used_max_p1())) of 0.0f
    // followed by -INF. Defer to the GPU prefix-fill kernel (O(T) CPU, 0 bytes H2D).
    if (allow_defer && llama_nk_dev_mask_enabled() && !causal_attn && swa_type == LLAMA_SWA_TYPE_NONE &&
            !hparams.use_alibi && rows == nullptr && dst->type == GGML_TYPE_F16 && kq_mask_defer_ok &&
            n_tokens > 0 && ggml_is_contiguous(dst) && ggml_nrows(dst) == (int64_t) n_tokens) {
        std::vector<int32_t> counts(n_tokens);
        bool ok = true;
        for (uint32_t i = 0; i < n_tokens; ++i) {
            const llama_seq_id seq_id = ubatch->seq_id[i][0];
            const auto & cells = v_cells.at(seq_to_stream[seq_id]);
            if (n_kv > (int64_t) cells.size() || cells.used_min() != 0 ||
                    cells.used_max_p1() != cells.get_used() || !cells.seq_covers_used(seq_id)) {
                ok = false;
                break;
            }
            counts[i] = (int32_t) std::min<int64_t>(n_kv, cells.used_max_p1());
        }
        const bool check = llama_nk_dev_mask_check_enabled();
        if (ok && llama_kq_mask_deferred_set(dst, n_kv, std::move(counts), "kq_noncausal", check)) {
            if (check) {
                set_input_attn_mask_impl<ggml_fp16_t>(args, (ggml_fp16_t *) dst->data, causal_attn);
            }
            return;
        }
    }

    if (allow_defer && rows == nullptr && !block_uniform && set_input_kq_mask_pos(dst, ubatch, causal_attn)) {
        return;
    }

    if (dst->type == GGML_TYPE_F16) {
        set_input_attn_mask_impl<ggml_fp16_t>(args, (ggml_fp16_t *) dst->data, causal_attn);
    } else {
        set_input_attn_mask_impl<float>(args, (float *) dst->data, causal_attn);
    }

    //const int64_t t_end = ggml_time_us();

    //LLAMA_LOG_ERROR("%s: kq mask time: %0.3f ms\n", __func__, (t_end - t_start)/1000.0);
}

// Convert a non-SWA causal TREE1SEQ row's visible cells ([0, c0) plus vis_bits over contiguous
// tail cells [c0, c0 + n_tail)) into at most 2 disjoint intervals for ggml_gpu_mask_row:
//   (j < sink_end) || (j >= win_beg && j < win_end)
// Returns false if >2 disjoint visible intervals are required (caller falls back to host fill).
static bool llama_tree1seq_gpu_mask_row(
        int64_t c0, int64_t n_kv, int64_t n_tail, uint64_t vis_bits, ggml_gpu_mask_row & out) {
    if (n_kv <= 0 || c0 < 0 || n_tail < 0 || n_tail > 64) {
        return false;
    }
    const int64_t pre = std::min<int64_t>(c0, n_kv);
    int64_t cj = 0;
    while (cj < n_tail && ((vis_bits >> cj) & 1ull) != 0ull) {
        ++cj;
    }
    const int64_t k0 = cj;
    while (cj < n_tail && ((vis_bits >> cj) & 1ull) == 0ull) {
        ++cj;
    }
    ggml_gpu_mask_row r = { 0, 0, 0 };
    if (cj == n_tail) {
        r.win_end = (int32_t) (pre + k0);
    } else {
        const int64_t b = cj;
        while (cj < n_tail && ((vis_bits >> cj) & 1ull) != 0ull) {
            ++cj;
        }
        const int64_t e = cj;
        while (cj < n_tail) {
            if (((vis_bits >> cj) & 1ull) != 0ull) {
                return false;
            }
            ++cj;
        }
        r.sink_end = (int32_t) (pre + k0);
        r.win_beg  = (int32_t) (pre + b);
        r.win_end  = (int32_t) (pre + e);
    }
    out = ggml_gpu_mask_normalize_row(r, n_kv);
    return true;
}

// LLAMA_KQ_POSMASK_TREE=1 (default off, needs LLAMA_KQ_POSMASK): TREE1SEQ masks as position-compare descriptors
static bool llama_pos_mask_tree_enabled() {
    static const bool on = [] {
        const char * e = std::getenv("LLAMA_KQ_POSMASK_TREE");
        return e != nullptr && std::atoi(e) != 0;
    }();
    return on && ggml_pos_mask_mode() > 0;
}

static bool nano_gpu_mask_tree_enabled() {
    static const bool on = [] {
        const char * e = std::getenv("LLAMA_NANO_GPU_MASK_TREE");
        return e != nullptr && std::atoi(e) != 0;
    }();
    return on;
}

bool llama_kv_cache::can_use_causal_mrange(
        const llama_ubatch * ubatch,
        uint32_t             n_kv,
        bool                 causal_attn,
        bool                 is_reserve,
        const slot_info    * sinfo) const {
    if (!causal_attn || swa_type != LLAMA_SWA_TYPE_NONE || hparams.use_alibi ||
            ubatch == nullptr || ubatch->n_tokens == 0 || ubatch->is_ragged() ||
            n_kv == 0 || n_kv > (uint32_t) INT32_MAX) {
        return false;
    }

    const int64_t n_strm = (n_stream == 1) ? 1 : (int64_t) ubatch->n_seqs_unq;
    if (n_strm <= 0 || (ubatch->n_tokens % n_strm) != 0) {
        return false;
    }
    if (n_strm > 1 && !ubatch->equal_seqs()) {
        return false;
    }
    if (sinfo != nullptr) {
        const uint32_t ns = sinfo->s1 - sinfo->s0 + 1;
        if ((int64_t) ns != n_strm || (n_strm > 1 && sinfo->n_stream() != ns)) {
            return false;
        }
    }

    if (is_reserve) {
        return true;
    }

    if (tree1seq_live(ubatch) || ubatch->solo.active() || ubatch->is_pos_2d() ||
            ubatch->pos == nullptr || ubatch->seq_id == nullptr || ubatch->n_seq_id == nullptr) {
        return false;
    }

    const int64_t n_tps = (int64_t) ubatch->n_tokens / n_strm;
    if (n_strm == 1) {
        if (ubatch->n_seq_id[0] != 1) {
            return false;
        }
        const llama_seq_id seq0 = ubatch->seq_id[0][0];
        if (seq0 < 0 || (size_t) seq0 >= seq_to_stream.size()) {
            return false;
        }
        const auto & cells = v_cells.at(seq_to_stream[seq0]);
        const int64_t n_prefix = std::min<int64_t>((int64_t) n_kv, cells.used_max_p1());
        if ((int64_t) n_kv > (int64_t) cells.size() || !cells.seq_covers_used(seq0) ||
                cells.used_min() != 0 || cells.used_max_p1() != cells.get_used() ||
                !cells.is_prefix_pos_ordered((uint32_t) n_prefix)) {
            return false;
        }
        if (n_prefix > 0 && cells.pos_data()[0] < 0) {
            return false;
        }
        for (uint32_t i = 0; i < ubatch->n_tokens; ++i) {
            if (ubatch->n_seq_id[i] != 1 || ubatch->pos[i] < 0) {
                return false;
            }
            const llama_seq_id s = ubatch->seq_id[i][0];
            if (s != seq0 && !cells.seq_covers_used(s)) {
                return false;
            }
        }
        return true;
    }

    for (int64_t s = 0; s < n_strm; ++s) {
        const uint32_t i0 = (uint32_t) (s * n_tps);
        if (ubatch->n_seq_id[i0] != 1) {
            return false;
        }
        const llama_seq_id seq_id = ubatch->seq_id[i0][0];
        if (seq_id < 0 || (size_t) seq_id >= seq_to_stream.size()) {
            return false;
        }
        if (sinfo != nullptr && seq_to_stream[seq_id] != sinfo->s0 + (uint32_t) s) {
            return false;
        }
        const auto & cells = v_cells.at(seq_to_stream[seq_id]);
        const int64_t n_prefix = std::min<int64_t>((int64_t) n_kv, cells.used_max_p1());
        if ((int64_t) n_kv > (int64_t) cells.size() || !cells.seq_covers_used(seq_id) ||
                cells.used_min() != 0 || cells.used_max_p1() != cells.get_used() ||
                !cells.is_prefix_pos_ordered((uint32_t) n_prefix)) {
            return false;
        }
        if (n_prefix > 0 && cells.pos_data()[0] < 0) {
            return false;
        }
        for (int64_t ii = 0; ii < n_tps; ++ii) {
            const uint32_t i = i0 + (uint32_t) ii;
            if (ubatch->n_seq_id[i] != 1 || ubatch->seq_id[i][0] != seq_id || ubatch->pos[i] < 0) {
                return false;
            }
        }
    }
    return true;
}

bool llama_kv_cache::set_input_causal_mrange(
        ggml_tensor        * dst,
        const llama_ubatch * ubatch,
        uint32_t             n_kv,
        bool                 causal_attn,
        const slot_info    * sinfo) const {
    if (dst == nullptr || dst->buffer == nullptr ||
            !can_use_causal_mrange(ubatch, n_kv, causal_attn, /*is_reserve=*/ false, sinfo)) {
        return false;
    }

    const int64_t n_strm = (n_stream == 1) ? 1 : (int64_t) ubatch->n_seqs_unq;
    const int64_t n_tps  = (int64_t) ubatch->n_tokens / n_strm;
    GGML_ASSERT(dst->type == GGML_TYPE_I32 && dst->ne[0] == 2 &&
                dst->ne[1] == n_tps && dst->ne[2] == 1 && dst->ne[3] == n_strm &&
                ggml_is_contiguous(dst));

    std::vector<int32_t> tmp;
    int32_t * out = nullptr;
    const bool is_host = ggml_backend_buffer_is_host(dst->buffer);
    if (is_host) {
        out = (int32_t *) dst->data;
    } else {
        tmp.resize((size_t) ubatch->n_tokens * 2);
        out = tmp.data();
    }

    if (n_strm == 1) {
        const llama_seq_id seq0 = ubatch->seq_id[0][0];
        const auto & cells = v_cells.at(seq_to_stream[seq0]);
        const llama_pos * pos = cells.pos_data();
        const int64_t n_prefix = std::min<int64_t>((int64_t) n_kv, cells.used_max_p1());
        for (uint32_t i = 0; i < ubatch->n_tokens; ++i) {
            const int64_t hi = std::upper_bound(pos, pos + n_prefix, ubatch->pos[i]) - pos;
            out[2 * (size_t) i + 0] = 0;
            out[2 * (size_t) i + 1] = (int32_t) hi;
        }
    } else {
        for (int64_t s = 0; s < n_strm; ++s) {
            const uint32_t i0 = (uint32_t) (s * n_tps);
            const llama_seq_id seq_id = ubatch->seq_id[i0][0];
            const auto & cells = v_cells.at(seq_to_stream[seq_id]);
            const llama_pos * pos = cells.pos_data();
            const int64_t n_prefix = std::min<int64_t>((int64_t) n_kv, cells.used_max_p1());
            for (int64_t ii = 0; ii < n_tps; ++ii) {
                const uint32_t i = i0 + (uint32_t) ii;
                const int64_t hi = std::upper_bound(pos, pos + n_prefix, ubatch->pos[i]) - pos;
                out[2 * (size_t) i + 0] = 0;
                out[2 * (size_t) i + 1] = (int32_t) hi;
            }
        }
    }

    if (!is_host) {
        ggml_backend_tensor_set(dst, out, 0, tmp.size() * sizeof(int32_t));
    }
    return true;
}

void llama_kv_cache::set_input_kq_mask_solo(ggml_tensor * dst, const llama_ubatch * ubatch) const {
    const llama_solo_layout & lay = ubatch->solo;

    const bool    packed = dst->type == GGML_TYPE_I32;
    const int64_t n_kv   = packed ? (int64_t) dst->op_params[0] : dst->ne[0];
    const int64_t n_rows = lay.rows();

    GGML_ASSERT(packed || dst->type == GGML_TYPE_F16 || dst->type == GGML_TYPE_F32);
    GGML_ASSERT((int64_t) ubatch->n_tokens == n_rows && dst->ne[1] == n_rows && dst->ne[2] == 1 && dst->ne[3] == 1);
    GGML_ASSERT(ggml_backend_buffer_is_host(dst->buffer) && ggml_is_contiguous(dst));
    GGML_ASSERT(!packed || dst->ne[0] == (n_kv + 31)/32);

    kq_mask_deferred_drop(dst);
    llama_gpu_mask_deferred_drop(dst);
    llama_pos_mask_deferred_drop(dst);

    const llama_seq_id seq   = ubatch->seq_id[0][0];
    const auto &       cells = v_cells.at(seq_to_stream.at(seq));

    // the usual state: cells [0, c0) are the prefix in position order and the rows follow behind it
    const int64_t c0 = (int64_t) cells.used_max_p1() - n_rows;
    bool prefix = swa_type == LLAMA_SWA_TYPE_NONE && c0 >= 0 && n_kv <= (int64_t) cells.size() &&
            cells.seq_covers_used(seq) && cells.used_min() == 0 && cells.used_max_p1() == cells.get_used() &&
            cells.is_prefix_pos_ordered((uint32_t) c0) && (c0 == 0 || cells.pos_get((uint32_t) c0 - 1) < lay.base);
    for (int64_t i = 0; prefix && i < n_rows; ++i) {
        prefix = cells.pos_get((uint32_t) (c0 + i)) == lay.base + (llama_pos) i;
    }

    if (prefix && !packed && kq_mask_defer_ok) {
        std::vector<ggml_gpu_mask_row> gm_rows(n_rows);
        for (int64_t i = 0; i < n_rows; ++i) {
            gm_rows[i] = lay.mask_row((int32_t) i, c0, n_kv);
        }
        g_gm_selfdraft.store(true, std::memory_order_relaxed);
        if (llama_gpu_mask_deferred_set(dst, n_kv, std::move(gm_rows), "gm_selfdraft", false)) {
            return;
        }
    }

    const auto fill = [&](auto && keep) {
        for (int64_t i = 0; i < n_rows; ++i) {
            if (prefix) {
                const ggml_gpu_mask_row r = lay.mask_row((int32_t) i, c0, n_kv);
                keep(i, (int64_t) 0, (int64_t) r.sink_end);
                keep(i, (int64_t) r.win_beg, (int64_t) r.win_end);
                continue;
            }
            const llama_pos p1 = lay.logical((int32_t) i);
            for (int64_t j = 0; j < n_kv; ++j) {
                if (cells.is_empty(j) || !cells.seq_has(j, seq)) {
                    continue;
                }
                const llama_pos p0 = cells.pos_get(j);
                if (lay.visible((int32_t) i, p0) && (swa_type == LLAMA_SWA_TYPE_NONE || p0 < (llama_pos) n_swa_sink ||
                            !llama_hparams::is_masked_swa(n_swa, swa_type, p0, p1))) {
                    keep(i, j, j + 1);
                }
            }
        }
    };

    if (packed) {
        uint32_t * data = (uint32_t *) dst->data;
        std::fill(data, data + dst->ne[0]*n_rows, 0u);
        fill([&](int64_t i, int64_t b, int64_t e) {
            uint32_t * row = data + i*dst->ne[0];
            for (; b < e && b % 32 != 0; ++b) { row[b/32] |= 1u << (b % 32); }
            for (; b + 32 <= e; b += 32)      { row[b/32]  = 0xFFFFFFFFu; }
            for (; b < e; ++b)                { row[b/32] |= 1u << (b % 32); }
        });
    } else if (dst->type == GGML_TYPE_F16) {
        ggml_fp16_t * data = (ggml_fp16_t *) dst->data;
        std::fill(data, data + n_kv*n_rows, (ggml_fp16_t) GGML_GPU_MASK_F16_DROP);
        fill([&](int64_t i, int64_t b, int64_t e) {
            if (b < e) { std::fill(data + i*n_kv + b, data + i*n_kv + e, (ggml_fp16_t) GGML_GPU_MASK_F16_KEEP); }
        });
    } else {
        float * data = (float *) dst->data;
        std::fill(data, data + n_kv*n_rows, -INFINITY);
        fill([&](int64_t i, int64_t b, int64_t e) {
            if (b < e) { std::fill(data + i*n_kv + b, data + i*n_kv + e, 0.0f); }
        });
    }
}

void llama_kv_cache::set_input_attn_mask(const llm_attn_mask & attn_mask, const llama_ubatch * ubatch, bool causal_attn) const {
    // fill the cell rows of each slice (upstream kv_rows; get_n_kv_rows() keeps them off on the fork's KV paths)
    if (attn_mask.rows && attn_mask.rows->buffer) {
        GGML_ASSERT(ggml_backend_buffer_is_host(attn_mask.rows->buffer));
        GGML_ASSERT(n_stream == 1);
        GGML_ASSERT(kv_rows_supported() && "kv_rows: not supported with SJ-KVaRN, block KV streaming or TurboQuant/TQ K/V");

        const int64_t n_rows   = attn_mask.rows->ne[0];
        const int64_t n_slices = attn_mask.rows->ne[1];

        const auto & cells = v_cells[0];
        int32_t * data = (int32_t *) attn_mask.rows->data;

        cells.get_seq_cells(get_kv_rows_slices(*ubatch, n_slices, n_swa, swa_type), data, n_rows);
    }

    // the mask is left unallocated when the graph only stores K/V without attending
    if (attn_mask.raw && attn_mask.raw->buffer) {
        ggml_tensor * dst = attn_mask.raw;
        if (ggml_kqpos_input_is(dst)) {
            GGML_ASSERT(attn_mask.rows == nullptr);
            set_input_kq_pos(dst, ubatch, causal_attn, attn_mask.block_uniform);
            return;
        }
        const int32_t * rows = attn_mask.rows && attn_mask.rows->buffer ? (const int32_t *) attn_mask.rows->data : nullptr;

        if (ubatch->solo.active()) {
            GGML_ASSERT(rows == nullptr && !attn_mask.block_uniform);
            set_input_kq_mask_solo(dst, ubatch);
            return;
        }

        if (rows) {
            GGML_ASSERT(dst->type != GGML_TYPE_I32 && "kv_rows: not supported with the [#175] bit-packed KQ mask");
            GGML_ASSERT(attn_mask.rows->ne[0] == dst->ne[0] && attn_mask.rows->ne[1] == dst->ne[3]);
        }

        // TREE1SEQ: opt-in deferred GPU mask (LLAMA_NANO_GPU_MASK=1 + LLAMA_NANO_GPU_MASK_TREE=1, default OFF)
        // when non-SWA causal with <=2 visible intervals per row; otherwise fill on the host and patch ancestor bits.
        const bool tree = tree1seq_live(ubatch);
        const bool eff_causal = causal_attn ||
                (hparams.non_causal_type == LLAMA_NON_CAUSAL_TYPE_SWA_ONLY && swa_type == LLAMA_SWA_TYPE_NONE);
        if (tree && nano_gpu_mask_tree_enabled() && ggml_gpu_mask_enabled() && kq_mask_defer_ok &&
                (dst->type == GGML_TYPE_F16 || dst->type == GGML_TYPE_F32) &&
                swa_type == LLAMA_SWA_TYPE_NONE && eff_causal && !hparams.use_alibi &&
                rows == nullptr && !attn_mask.block_uniform && ubatch != nullptr &&
                !ubatch->is_pos_2d() && !(ubatch->is_ragged() && this->n_stream > 1) &&
                dst->ne[2] == 1 && dst->ne[3] == 1 && ggml_is_contiguous(dst) &&
                ggml_backend_buffer_is_host(dst->buffer) &&
                ubatch->n_tokens > 0 && ubatch->n_tokens <= 64 &&
                ggml_nrows(dst) == (int64_t) ubatch->n_tokens &&
                ubatch->pos != nullptr && ubatch->seq_id != nullptr && ubatch->n_seq_id != nullptr) {
            const uint32_t n_tokens = ubatch->n_tokens;
            const int64_t  n_kv     = dst->ne[0];
            llama_seq_id seq0 = -1;
            const tree1seq_state * live_t = nullptr;
            int live_cnt = 0;
            for (const auto & [seq, t] : tree1) {
                if (t.live && std::find(t.col_ubpos.begin(), t.col_ubpos.end(), ubatch->pos) != t.col_ubpos.end()) {
                    seq0   = seq;
                    live_t = &t;
                    ++live_cnt;
                }
            }
            bool ok = live_cnt == 1 && live_t != nullptr && n_kv > 0 &&
                    seq0 >= 0 && (size_t) seq0 < seq_to_stream.size() &&
                    live_t->parent.size() == n_tokens && live_t->anc.size() == n_tokens &&
                    live_t->col_ub.size() == n_tokens && live_t->col_ubpos.size() == n_tokens &&
                    live_t->col_cell.size() == n_tokens;
            std::vector<ggml_gpu_mask_row> gm_rows;
            if (ok) {
                const auto & cells = v_cells.at(seq_to_stream[seq0]);
                const uint32_t c0 = live_t->col_cell[0];
                ok = n_kv <= (int64_t) cells.size() && cells.seq_covers_used(seq0) &&
                     cells.used_min() == 0 && cells.used_max_p1() == cells.get_used() &&
                     c0 + n_tokens == cells.get_used();
                uint64_t seen_rows = 0ull;
                llama_pos min_q_pos = INT32_MAX;
                for (uint32_t ci = 0; ok && ci < n_tokens; ++ci) {
                    const int32_t r = live_t->col_ub[ci];
                    if (live_t->col_ubpos[ci] != ubatch->pos || live_t->col_cell[ci] != c0 + ci ||
                            r < 0 || (uint32_t) r >= n_tokens || ((seen_rows >> r) & 1ull) != 0ull ||
                            ubatch->n_seq_id[r] != 1 || ubatch->seq_id[r][0] != seq0 || ubatch->pos[r] < 0) {
                        ok = false;
                        break;
                    }
                    seen_rows |= (1ull << r);
                    min_q_pos = std::min(min_q_pos, ubatch->pos[r]);
                }
                if (ok && c0 > 0) {
                    ok = cells.is_prefix_pos_ordered(c0) && cells.pos_get(c0 - 1) <= min_q_pos;
                }
                if (ok) {
                    gm_rows.resize(n_tokens);
                    const int64_t n_tail = std::min<int64_t>(n_tokens, std::max<int64_t>(0, n_kv - (int64_t) c0));
                    for (uint32_t ci = 0; ok && ci < n_tokens; ++ci) {
                        const int32_t r = live_t->col_ub[ci];
                        uint64_t vis_bits = 0ull;
                        for (int64_t cj = 0; cj < n_tail; ++cj) {
                            const bool anc_ok = (cj == 0) || (((live_t->anc[ci] >> cj) & 1ull) != 0ull);
                            if (anc_ok && cells.pos_get(c0 + (uint32_t) cj) <= ubatch->pos[r]) {
                                vis_bits |= (1ull << cj);
                            }
                        }
                        ok = llama_tree1seq_gpu_mask_row((int64_t) c0, n_kv, n_tail, vis_bits, gm_rows[r]);
                    }
                }
            }
            if (ok) {
                const bool check = ggml_gpu_mask_check_enabled();
                if (check) {
                    set_input_kq_mask(dst, ubatch, causal_attn, rows, attn_mask.block_uniform, /*allow_defer=*/ false);
                    tree1seq_patch_mask(dst, ubatch);
                } else {
                    if (llama_kq_mask_device_enabled() || llama_nk_dev_mask_enabled()) {
                        kq_mask_deferred_drop(dst);
                    }
                    llama_gpu_mask_deferred_drop(dst);
                }
                if (llama_gpu_mask_deferred_set(dst, n_kv, std::move(gm_rows), "gm_tree1seq", check)) {
                    static std::atomic<bool> gm_tree_logged{false};
                    if (!gm_tree_logged.exchange(true)) {
                        LLAMA_LOG_INFO("%s: [NANO-GPU-MASK] TREE1SEQ deferred GPU mask active (gm_tree1seq; zero H2D mask upload)\n", __func__);
                    }
                    return;
                }
                if (check) {
                    return; // host mask already filled and patched above
                }
            }
        }
        if (tree && rows == nullptr && !attn_mask.block_uniform && llama_pos_mask_tree_enabled()) {
            if (llama_kq_mask_device_enabled() || llama_nk_dev_mask_enabled()) {
                kq_mask_deferred_drop(dst);
            }
            if (llama_gpu_mask_in_use()) {
                llama_gpu_mask_deferred_drop(dst);
            }
            if (set_input_kq_mask_pos(dst, ubatch, causal_attn, /*tree=*/ true)) {
                return;
            }
        }
        set_input_kq_mask(dst, ubatch, causal_attn, rows, attn_mask.block_uniform, /*allow_defer=*/ !tree);
        if (tree) {
            GGML_ASSERT(rows == nullptr && "TREE1SEQ: kv_rows not supported");
            tree1seq_patch_mask(dst, ubatch);
        }

        // INKKV debug (LLAMA_INKKV_SWA_CHECK=1, off by default): llama-kv-cache-swacheck.cpp (not on a TREE1SEQ mask)
        if (n_swa > 0 && rows == nullptr && causal_attn && !attn_mask.block_uniform && !tree) {
            check_swa_mask(dst, ubatch);
        }
    }
}


void llama_kv_cache::set_input_pos_bucket(ggml_tensor * dst, const llama_ubatch * ubatch) const {
    const int64_t n_tokens = ubatch->n_tokens;

    GGML_ASSERT(n_stream == 1 && "TODO: support multiple streams");
    const auto & cells = v_cells[0];

    GGML_ASSERT(ggml_backend_buffer_is_host(dst->buffer));
    GGML_ASSERT(!ubatch->equal_seqs()); // TODO: use ubatch->n_seqs instead of failing

    int32_t * data = (int32_t *) dst->data;

    const int32_t n_kv = dst->ne[0];

    for (int h = 0; h < 1; ++h) {
        for (int i = 0; i < n_tokens; ++i) {
            for (int j = 0; j < n_kv; ++j) {
                // the position when the cells is empty is irrelevant - it will be masked out later in the attention
                const llama_pos p0 = cells.is_empty(j) ? -1 : cells.pos_get(j);

                data[h*(n_kv*n_tokens) + i*n_kv + j] = llama_relative_position_bucket(p0, ubatch->pos[i], hparams.n_rel_attn_bkts, false);
            }
        }
    }
}

bool llama_kv_cache::has_cell_ext() const {
    // M-RoPE needs the 2D position, the PLE / Engram n-gram hashes need the token id
    return hparams.n_pos_per_embd() > 1 || hparams.ple_n_heads > 0;
}

void llama_kv_cache::set_input_relative_pos(ggml_tensor * dst, const llama_ubatch * ubatch, uint32_t extent) const {
    GGML_ASSERT(dst->type == GGML_TYPE_I32);
    const int64_t n_kv = dst->ne[0];
    std::vector<int32_t> data(n_kv * ubatch->n_tokens);
    for (uint32_t i = 0; i < ubatch->n_tokens; ++i) {
        const auto & cells = v_cells.at(seq_to_stream.at(ubatch->seq_id[i][0]));
        for (int64_t j = 0; j < n_kv; ++j) {
            const int64_t distance = cells.is_empty(j) ? -1 : int64_t(ubatch->pos[i]) - cells.pos_get(j);
            data[i*n_kv + j] = distance >= 0 && distance < extent ? distance : extent;
        }
    }
    ggml_backend_tensor_set(dst, data.data(), 0, ggml_nbytes(dst));
}

void llama_kv_cache::set_input_past_mask(ggml_tensor * dst, const llama_ubatch * ubatch, bool causal_attn) const {
    GGML_ASSERT(dst->type == GGML_TYPE_F16 || dst->type == GGML_TYPE_F32);
    GGML_ASSERT(ggml_backend_buffer_is_host(dst->buffer));
    const int64_t n_kv     = dst->ne[0];
    const int64_t n_tps    = dst->ne[1];
    const int64_t n_stream = dst->ne[3];
    const uint32_t n_tok   = ubatch->n_tokens;

    llama_pos seq_pos_min[LLAMA_MAX_SEQ];
    std::fill(seq_pos_min, seq_pos_min + LLAMA_MAX_SEQ, INT32_MAX);
    for (uint32_t i = 0; i < n_tok; ++i) {
        const llama_seq_id seq_id = ubatch->seq_id[i][0];
        seq_pos_min[seq_id] = std::min(seq_pos_min[seq_id], ubatch->pos[i]);
    }

    auto fill_past = [&](auto * data, auto mask_keep, auto mask_drop) {
        for (int64_t s = 0; s < n_stream; ++s) {
            for (int64_t ii = 0; ii < n_tps; ++ii) {
                const uint32_t i = (uint32_t) (s * n_tps + ii);
                const uint64_t idst = (uint64_t) n_kv * i;
                if (i >= n_tok) {
                    std::fill(data + idst, data + idst + n_kv, mask_drop);
                    continue;
                }
                const llama_seq_id seq_id = ubatch->seq_id[i][0];
                const auto & cells        = v_cells.at(seq_to_stream.at(seq_id));
                const llama_pos p1        = ubatch->pos[i];
                const llama_pos p_min     = seq_pos_min[seq_id];
                for (int64_t j = 0; j < n_kv; ++j) {
                    if (cells.is_empty(j) || !cells.seq_has(j, seq_id)) {
                        data[idst + j] = mask_drop;
                        continue;
                    }
                    const llama_pos p0 = cells.pos_get(j);
                    if (p0 >= p_min || (causal_attn && p0 > p1)) {
                        data[idst + j] = mask_drop;
                        continue;
                    }
                    if (swa_type != LLAMA_SWA_TYPE_NONE && p0 >= (llama_pos) n_swa_sink &&
                            llama_hparams::is_masked_swa(n_swa, swa_type, p0, p1)) {
                        data[idst + j] = mask_drop;
                        continue;
                    }
                    data[idst + j] = mask_keep;
                }
            }
        }
    };

    if (dst->type == GGML_TYPE_F16) {
        fill_past((ggml_fp16_t *) dst->data, ggml_fp32_to_fp16(0.0f), ggml_fp32_to_fp16(-INFINITY));
    } else {
        fill_past((float *) dst->data, 0.0f, -INFINITY);
    }
}

// INKKV v2: far mask of the SJ-KVaRN base: cells hold one sequence at their positions with no holes, so the cells at
// distance >= extent from row i are the prefix [0, cell_of(pos_i - extent + 1)) of the occupied cells
int64_t llama_kv_cache::set_input_sj_far_mask(ggml_tensor * dst, const llama_ubatch * ubatch, uint32_t extent) const {
    // F16 [n_kv, T] (0 / -inf) or packed I32 [(n_kv + 31)/32, T] with op_params[0] = n_kv (bit set = visible).
    // Several streams (INKKV multi-sequence split): [.., T/ns, 1, ns], the same row order (row i = token i, the tokens
    // of a stream contiguous, as the KQ mask), so the rows below are filled unchanged
    const bool packed = dst->type == GGML_TYPE_I32;
    GGML_ASSERT((packed || dst->type == GGML_TYPE_F16) && dst->ne[2] == 1 && sj_kvarn.enabled());
    if (llama_nk_dev_mask_enabled()) {
        kq_mask_deferred_drop(dst);
    }
    if (llama_gpu_mask_in_use()) {
        llama_gpu_mask_deferred_drop(dst);
    }
    const int64_t n_kv = packed ? dst->op_params[0] : dst->ne[0];
    const int64_t T    = dst->ne[1]*dst->ne[3];
    GGML_ASSERT(T >= (int64_t) ubatch->n_tokens);
    GGML_ASSERT(!packed || (n_kv > 0 && (n_kv + 31)/32 == dst->ne[0]));

    // NEONKERN (LLAMA_NK_DEV_MASK=1): SJ-KVaRN F16 far mask is a pure per-row prefix [0, c1) when the stream holds
    // contiguous used cells for one sequence in non-decreasing position order (the SJ-KVaRN invariant). Compute c1 via
    // O(log n_kv) sj_kvarn_cell_of and defer the 1 MB fill to the GPU prefix-fill kernel.
    // Under LLAMA_NK_DEV_MASK_CHECK=1 (debug), fall through to the exact base CPU fill and verify far_end + memcmp.
    bool nk_check_pending = false;
    std::vector<int32_t> nk_check_counts;
    int64_t nk_check_far_end = 0;
    // several streams (dst->ne[3] > 1): every stream's far node reads its own view of this mask, and the input copy
    // of a view never matches the deferred record of the whole tensor (the mask would reach the card unfilled:
    // non-finite logits with 2+ sequences in one decode). Those masks are filled on the host below. So is the one-plane
    // mask of a ragged ubatch (LLAMA_VERIFY_RAGGED): its stream nodes read row views of it.
    if (llama_nk_dev_mask_enabled() && !packed && kq_mask_defer_ok && !tree1seq_live(ubatch) && !ubatch->solo.active() && dst->buffer != nullptr && dst->ne[3] == 1 &&
            !ubatch->is_ragged() &&
            ggml_backend_buffer_is_host(dst->buffer) && ggml_is_contiguous(dst) && T > 0 && n_kv > 0) {
        std::vector<int32_t> counts((size_t) T, 0);
        int64_t far_end = 0;
        bool ok = true;
        for (uint32_t i = 0; i < ubatch->n_tokens; ++i) {
            const llama_seq_id seq = ubatch->seq_id[i][0];
            const uint32_t strm = seq_to_stream.at(seq);
            const auto & cells = v_cells.at(strm);
            const uint32_t used_end = cells.used_max_p1();
            if (cells.used_min() != 0 || used_end != cells.get_used() ||
                    !cells.seq_covers_used(seq) || cells.get_has_shift()) {
                ok = false;
                break;
            }
            const llama_pos pf = ubatch->pos[i] - (llama_pos) extent;
            if (pf < 0) {
                counts[i] = 0;
                continue;
            }
            const uint32_t c_bound = sj_kvarn_cell_of(strm, pf + 1);
            if ((c_bound > 0 && (cells.pos_get(0) > pf || cells.pos_get(c_bound - 1) > pf)) ||
                    (c_bound < used_end && cells.pos_get(c_bound) <= pf)) {
                ok = false;
                break;
            }
            const int64_t c1 = std::min<int64_t>(n_kv, std::min<int64_t>(used_end, c_bound));
            counts[i] = (int32_t) c1;
            far_end = std::max(far_end, c1);
        }
        if (ok) {
            if (llama_nk_dev_mask_check_enabled()) {
                nk_check_pending = true;
                nk_check_counts  = std::move(counts);
                nk_check_far_end = far_end;
            } else if (llama_kq_mask_deferred_set(dst, n_kv, std::move(counts), "sj_far", false)) {
                return far_end;
            }
        }
    }
    auto finish_nk_check = [&](int64_t cpu_far_end) -> int64_t {
        if (nk_check_pending) {
            if (nk_check_far_end != cpu_far_end) {
                LLAMA_LOG_ERROR("[NK_DEV_MASK_CHECK] MISMATCH tag=sj_far far_end dev=%lld cpu=%lld (n_kv=%lld T=%lld)\n",
                        (long long) nk_check_far_end, (long long) cpu_far_end, (long long) n_kv, (long long) T);
            }
            llama_kq_mask_deferred_set(dst, n_kv, std::move(nk_check_counts), "sj_far", /*has_host_ref=*/ true);
        }
        return cpu_far_end;
    };
    const ggml_fp16_t ninf = ggml_fp32_to_fp16(-INFINITY);
    const ggml_fp16_t zero = ggml_fp32_to_fp16(0.0f);
    // fork INKPF3: the same mask, built from one per-cell position table and filled by row on a few threads (the
    // per-cell is_empty/seq_has/pos_get loop over n_kv x T was a host stall between prefill ubatches at long depth).
    // LLAMA_INKPF3_FARMASK=0 = the original loop below.
    static const bool fast = [] { const char * e = getenv("LLAMA_INKPF3_FARMASK"); return !e || atoi(e) != 0; }();
    if (fast && !packed) {
        std::unique_ptr<ggml_fp16_t[]> data(new ggml_fp16_t[n_kv*T]);
        // cp[j]: the cell's position if it holds the row's sequence, else INT32_MAX (never <= pf); one table per seq
        std::vector<std::pair<llama_seq_id, std::vector<llama_pos>>> tabs;
        std::vector<const llama_pos *> row_cp(T, nullptr);
        std::vector<int64_t> row_c1(T, 0);
        std::vector<llama_pos> row_pf(T, -1);
        std::vector<int64_t> row_end(T, 0); // last visible cell + 1 per row (same as the loop below)
        for (uint32_t i = 0; i < ubatch->n_tokens; ++i) {
            const llama_seq_id seq = ubatch->seq_id[i][0];
            const uint32_t strm = seq_to_stream.at(seq);
            const auto & cells = v_cells.at(strm);
            const llama_pos pf = ubatch->pos[i] - (llama_pos) extent;
            if (pf < 0) {
                continue;
            }
            auto it = std::find_if(tabs.begin(), tabs.end(), [&](const auto & t) { return t.first == seq; });
            if (it == tabs.end()) {
                const int64_t lim = std::min<int64_t>(n_kv, cells.used_max_p1());
                std::vector<llama_pos> cp(lim);
                for (int64_t j = 0; j < lim; ++j) {
                    cp[j] = !cells.is_empty(j) && cells.seq_has(j, seq) ? cells.pos_get(j) : std::numeric_limits<llama_pos>::max();
                }
                tabs.emplace_back(seq, std::move(cp));
                it = tabs.end() - 1;
            }
            row_cp[i] = it->second.data();
            row_pf[i] = pf;
            row_c1[i] = std::min<int64_t>((int64_t) it->second.size(), sj_kvarn_cell_of(strm, pf + 1));
        }
        auto fill = [&](int64_t r0, int64_t r1) {
            for (int64_t i = r0; i < r1; ++i) {
                ggml_fp16_t * row = data.get() + i*n_kv;
                const int64_t c1 = row_cp[i] ? row_c1[i] : 0;
                const llama_pos * cp = row_cp[i];
                const llama_pos pf = row_pf[i];
                int64_t e = 0;
                for (int64_t j = 0; j < c1; ++j) {
                    const bool vis = cp[j] <= pf;
                    row[j] = vis ? zero : ninf;
                    e = vis ? j + 1 : e;
                }
                row_end[i] = e;
                std::fill(row + c1, row + n_kv, ninf);
            }
        };
        const int64_t n_thr = n_kv*T >= (int64_t) 1 << 22 ? std::min<int64_t>(8, T) : 1;
        if (n_thr > 1) {
            std::vector<std::thread> th;
            for (int64_t k = 1; k < n_thr; ++k) {
                th.emplace_back(fill, T*k/n_thr, T*(k + 1)/n_thr);
            }
            fill(0, T/n_thr);
            for (auto & t : th) {
                t.join();
            }
        } else {
            fill(0, T);
        }
        ggml_backend_tensor_set(dst, data.get(), 0, ggml_nbytes(dst));
        return finish_nk_check(T > 0 ? *std::max_element(row_end.begin(), row_end.end()) : 0);
    }
    std::vector<ggml_fp16_t> data(packed ? 0 : n_kv*T, ninf);
    std::vector<uint32_t>    bits(packed ? dst->ne[0]*T : 0, 0u);
    int64_t end = 0;
    // packed: per 32-cell word of the sequence's cells, the visible-candidate bits and their position range, so a row
    // costs O(n_kv/32) (whole words in or out) instead of O(n_kv); the same bits as the per-cell rule below
    const int64_t W = packed ? dst->ne[0] : 0;
    llama_seq_id w_seq = -1;
    std::vector<uint32_t>  w_valid;
    std::vector<llama_pos> w_pmin, w_pmax;
    for (uint32_t i = 0; i < ubatch->n_tokens; ++i) {
        const llama_seq_id seq = ubatch->seq_id[i][0];
        const uint32_t strm = seq_to_stream.at(seq);
        const auto & cells = v_cells.at(strm);
        const llama_pos pf = ubatch->pos[i] - (llama_pos) extent; // the last far position
        if (pf < 0) {
            continue;
        }
        const int64_t c1 = std::min<int64_t>(n_kv, std::min<int64_t>(cells.used_max_p1(), sj_kvarn_cell_of(strm, pf + 1)));
        if (packed) {
            if (seq != w_seq) {
                w_seq = seq;
                const int64_t nl = std::min<int64_t>(n_kv, cells.used_max_p1());
                w_valid.assign(W, 0u);
                w_pmin.assign(W, std::numeric_limits<llama_pos>::max());
                w_pmax.assign(W, std::numeric_limits<llama_pos>::min());
                for (int64_t j = 0; j < nl; ++j) {
                    if (!cells.is_empty(j) && cells.seq_has(j, seq)) {
                        const llama_pos p = cells.pos_get(j);
                        w_valid[j/32] |= 1u << (j % 32);
                        w_pmin[j/32] = std::min(w_pmin[j/32], p);
                        w_pmax[j/32] = std::max(w_pmax[j/32], p);
                    }
                }
            }
            uint32_t * row = bits.data() + i*W;
            for (int64_t w = 0; w*32 < c1; ++w) {
                uint32_t b = w_valid[w];
                if (b == 0u || w_pmin[w] > pf) {
                    continue;
                }
                if (w_pmax[w] > pf) {
                    for (int k = 0; k < 32; ++k) {
                        if (((b >> k) & 1u) && cells.pos_get(w*32 + k) > pf) {
                            b &= ~(1u << k);
                        }
                    }
                }
                if (c1 - w*32 < 32) {
                    b &= (1u << (c1 - w*32)) - 1u;
                }
                if (b != 0u) {
                    row[w] = b;
                    int hb = 31; // highest set bit of b (b != 0); portable, MSVC has no __builtin_clz
                    while (((b >> hb) & 1u) == 0u) {
                        --hb;
                    }
                    end = std::max<int64_t>(end, w*32 + hb + 1);
                }
            }
            continue;
        }
        for (int64_t j = 0; j < c1; ++j) {
            if (!cells.is_empty(j) && cells.seq_has(j, seq) && cells.pos_get(j) <= pf) {
                if (packed) {
                    bits[i*dst->ne[0] + j/32] |= 1u << (j % 32);
                } else {
                    data[i*n_kv + j] = zero;
                }
                end = std::max<int64_t>(end, j + 1);
            }
        }
    }
    if (packed) {
        ggml_backend_tensor_set(dst, bits.data(), 0, ggml_nbytes(dst));
    } else {
        ggml_backend_tensor_set(dst, data.data(), 0, ggml_nbytes(dst));
    }
    return finish_nk_check(end);
}

// INKREL (llama-inklsa.h): far mask over every cell, near cells (within extent of some row) with their bias rows
void llama_kv_cache::set_input_inkrel(const llama_inkrel_inputs & in, const llama_ubatch * ubatch, uint32_t extent) const {
    const int64_t T    = ubatch->n_tokens;
    const int64_t n_kv = in.far_mask->ne[0];
    const llama_seq_id seq = ubatch->seq_id[0][0];
    const auto & cells = v_cells.at(seq_to_stream.at(seq));
    GGML_ASSERT(in.far_mask->ne[1] == T && in.near_rel->ne[1] == T);

    llama_pos p0 = ubatch->pos[0], p1 = ubatch->pos[0];
    for (int64_t i = 0; i < T; ++i) {
        GGML_ASSERT(ubatch->seq_id[i][0] == seq && "INKREL: one sequence per ubatch");
        p0 = std::min(p0, ubatch->pos[i]);
        p1 = std::max(p1, ubatch->pos[i]);
    }

    // cell positions of this sequence (-1: empty or another sequence), the near cells and each row's own cell
    std::vector<llama_pos> cp(n_kv, -1);
    std::vector<int32_t> ids;
    ids.reserve(in.n_near);
    for (int64_t j = 0; j < n_kv; ++j) {
        if (!cells.is_empty(j) && cells.seq_has(j, seq)) {
            cp[j] = cells.pos_get(j);
            if (cp[j] > p0 - (llama_pos) extent && cp[j] <= p1) {
                ids.push_back((int32_t) j);
            }
        }
    }
    GGML_ASSERT(!ids.empty() && (int64_t) ids.size() <= in.n_near && "INKREL: more near cells than planned");
    const int64_t n_real = (int64_t) ids.size();
    while ((int64_t) ids.size() < in.n_near) {
        ids.push_back(ids[0]);
    }

    const ggml_fp16_t f16_zero = ggml_fp32_to_fp16(0.0f);
    const ggml_fp16_t f16_ninf = ggml_fp32_to_fp16(-INFINITY);
    const ggml_fp16_t f16_dead = ggml_fp32_to_fp16(-30000.0f);
    std::vector<ggml_fp16_t> far(n_kv*T);
    std::vector<int32_t> rel(in.n_near*T);
    std::vector<float>   msk(in.n_near*T);
    for (int64_t i = 0; i < T; ++i) {
        const llama_pos p = ubatch->pos[i];
        ggml_fp16_t * fr = far.data() + i*n_kv;
        int64_t own = -1;
        bool any = false;
        for (int64_t j = 0; j < n_kv; ++j) {
            const bool vis = cp[j] >= 0 && p - cp[j] >= (llama_pos) extent;
            fr[j] = vis ? f16_zero : f16_ninf;
            any |= vis;
            if (cp[j] == p) {
                own = j;
            }
        }
        if (!any) {
            // no far cell: the row's own cell at a logit the merge weighs as zero keeps the row finite
            GGML_ASSERT(own >= 0 && "INKREL: row without its own cell");
            fr[own] = f16_dead;
        }
        for (int64_t c = 0; c < in.n_near; ++c) {
            const llama_pos d = p - cp[ids[c]];
            const bool vis = c < n_real && d >= 0 && d < (llama_pos) extent;
            rel[i*in.n_near + c] = vis ? d : (int32_t) extent;
            msk[i*in.n_near + c] = vis ? 0.0f : -INFINITY;
        }
    }
    ggml_backend_tensor_set(in.far_mask,  far.data(), 0, ggml_nbytes(in.far_mask));
    ggml_backend_tensor_set(in.near_ids,  ids.data(), 0, ggml_nbytes(in.near_ids));
    ggml_backend_tensor_set(in.near_rel,  rel.data(), 0, ggml_nbytes(in.near_rel));
    ggml_backend_tensor_set(in.near_mask, msk.data(), 0, ggml_nbytes(in.near_mask));
}

// INKLSA (llama-inklsa.h): fixed cells, their bias rows and masks, block eligibility and the blocks this ubatch writes.
// One sequence per ubatch and cells == positions (the block structure is over cells); both are checked.
void llama_kv_cache::set_input_inklsa(const llama_inklsa_inputs & in, const llama_ubatch * ubatch, uint32_t extent) const {
    const auto & cfg = llama_inklsa_cfg();
    const int64_t T  = ubatch->n_tokens;
    const int64_t B  = in.B;
    const auto & cells = v_cells.at(seq_to_stream.at(ubatch->seq_id[0][0]));
    llama_pos p0 = ubatch->pos[0], p1 = ubatch->pos[0];
    for (int64_t i = 0; i < T; ++i) {
        GGML_ASSERT(ubatch->seq_id[i][0] == ubatch->seq_id[0][0] && "INKLSA: one sequence per ubatch");
        p0 = std::min(p0, ubatch->pos[i]);
        p1 = std::max(p1, ubatch->pos[i]);
        GGML_ASSERT((uint32_t) ubatch->pos[i] < cells.size() && !cells.is_empty(ubatch->pos[i]) &&
                cells.pos_get(ubatch->pos[i]) == ubatch->pos[i] && "INKLSA: needs cells == positions");
    }
    // blocks this ubatch writes (refresh)
    if (in.u_blk && in.u_blk->buffer) {
        std::vector<int32_t> u;
        for (int64_t i = 0; i < T; ++i) {
            const int32_t b = (int32_t) (ubatch->pos[i]/B);
            if (std::find(u.begin(), u.end(), b) == u.end()) {
                u.push_back(b);
            }
        }
        GGML_ASSERT((int64_t) u.size() <= in.n_u && "INKLSA: ubatch rows span more blocks than planned");
        while ((int64_t) u.size() < in.n_u) {
            u.push_back(u.back());
        }
        std::vector<int64_t> u64(u.begin(), u.end());
        ggml_backend_tensor_set(in.u_blk,   u.data(),   0, ggml_nbytes(in.u_blk));
        ggml_backend_tensor_set(in.u_blk64, u64.data(), 0, ggml_nbytes(in.u_blk64));
    }
    if (in.onehot && in.onehot->buffer) {
        const int64_t nkv = in.onehot->ne[1], nh = in.onehot->ne[2];
        std::vector<float> oh(nkv*nh, 0.0f);
        for (int64_t h = 0; h < nh; ++h) {
            oh[h*nkv + h/(nh/nkv)] = 1.0f;
        }
        ggml_backend_tensor_set(in.onehot, oh.data(), 0, ggml_nbytes(in.onehot));
    }
    if (!in.sparse || !in.fix_ids || !in.fix_ids->buffer) {
        return;
    }
    // eligible blocks [b_lo, b_hi): past the sinks, every cell at distance >= window from every row
    const int64_t sinks  = in.sinks >= 0 ? in.sinks : cfg.sinks;
    const int64_t window = in.window > 0 ? in.window : cfg.window;
    const int64_t b_lo = sinks/B;
    const int64_t b_hi = std::max<int64_t>(b_lo, ((int64_t) p0 - window + 1)/B);
    std::vector<float> elig(in.n_blk, -INFINITY);
    // every cell of the block is checked: a sequence removal or another sequence can leave holes inside a block
    for (int64_t b = b_lo; b < std::min(b_hi, in.n_blk); ++b) {
        bool ok = true;
        for (uint32_t c = b*B; ok && c < (uint32_t) (b*B + B); ++c) {
            ok = !cells.is_empty(c) && cells.pos_get(c) == (llama_pos) c && cells.seq_has(c, ubatch->seq_id[0][0]);
        }
        if (ok) {
            elig[b] = 0.0f;
        }
    }
    ggml_backend_tensor_set(in.elig, elig.data(), 0, ggml_nbytes(in.elig));
    // fixed cells: [0, min(sinks, b_hi*B)) and [b_hi*B, p1]
    std::vector<int32_t> ids;
    ids.reserve(in.n_fix);
    for (int64_t c = 0; c < std::min<int64_t>(sinks, b_hi*B); ++c) {
        ids.push_back((int32_t) c);
    }
    for (int64_t c = b_hi*B; c <= p1; ++c) {
        ids.push_back((int32_t) c);
    }
    GGML_ASSERT((int64_t) ids.size() <= in.n_fix && "INKLSA: fixed cells exceed the capacity");
    const int64_t n_real = ids.size();
    ids.resize(in.n_fix, 0);
    std::vector<int32_t> rel(in.n_fix*T, (int32_t) extent);
    std::vector<float>   msk(in.n_fix*T, -INFINITY);
    for (int64_t t = 0; t < T; ++t) {
        for (int64_t j = 0; j < n_real; ++j) {
            const uint32_t c = ids[j];
            if (cells.is_empty(c) || !cells.seq_has(c, ubatch->seq_id[t][0])) {
                continue;
            }
            const int64_t d = (int64_t) ubatch->pos[t] - cells.pos_get(c);
            if (d < 0) {
                continue;
            }
            rel[t*in.n_fix + j] = d < extent ? (int32_t) d : (int32_t) extent;
            msk[t*in.n_fix + j] = 0.0f;
        }
    }
    ggml_backend_tensor_set(in.fix_ids,  ids.data(), 0, ggml_nbytes(in.fix_ids));
    ggml_backend_tensor_set(in.fix_rel,  rel.data(), 0, ggml_nbytes(in.fix_rel));
    ggml_backend_tensor_set(in.fix_mask, msk.data(), 0, ggml_nbytes(in.fix_mask));
}

// SJ-KVaRN 4/4 INKLSA: populate completed-block gather indices from kv_swa (un-rotated F16/Q8_0 window copy),
// per-block eligibility, and the per-graph F16 far mask M3 (0 kept, -inf hidden, GGML_LSA_MASK_SEL droppable).
// Returns the highest visible far cell + 1 (far_end) when sj_m3 is populated, or -1 otherwise.
int64_t llama_kv_cache::set_input_inklsa_sj(
        const llama_inklsa_inputs & in,
        const llama_kv_cache * kv_swa,
        const llama_ubatch * ubatch,
        uint32_t extent) const {
    const int64_t T = ubatch->n_tokens;
    const int64_t B = in.B;
    if (T <= 0) {
        return -1;
    }
    GGML_ASSERT(in.sj_mode && kv_swa != nullptr && sj_kvarn.enabled());
    const bool    ragged = ubatch->is_ragged();
    const int64_t ns     = std::max<int64_t>(1, (int64_t) ubatch->n_seqs_unq);
    GGML_ASSERT(ns == (int64_t) in.active_streams.size() && ns == (int64_t) in.stream_n_kv.size() &&
            ns == (int64_t) in.stream_sparse.size());
    GGML_ASSERT(ragged || T % ns == 0);

    struct sj_stream_span {
        llama_seq_id seq      = 0;
        uint32_t     strm     = 0;
        uint32_t     strm_swa = 0;
        int64_t      r0       = 0;
        int64_t      nr       = 0;
        llama_pos    p0       = 0;
        llama_pos    p1       = 0;
    };
    std::vector<sj_stream_span> spans((size_t) ns);
    for (int64_t s = 0; s < ns; ++s) {
        auto & sp = spans[(size_t) s];
        sp.r0 = ragged ? (int64_t) ubatch->set_first((uint32_t) s) : s * (T / ns);
        sp.nr = ragged ? (int64_t) ubatch->set_rows((uint32_t) s)  : (T / ns);
        GGML_ASSERT(sp.nr > 0 && sp.r0 >= 0 && sp.r0 + sp.nr <= T);
        sp.seq      = ubatch->seq_id[sp.r0][0];
        sp.strm     = seq_to_stream.at(sp.seq);
        sp.strm_swa = kv_swa->seq_to_stream.at(sp.seq);
        GGML_ASSERT(sp.strm == in.active_streams[(size_t) s]);
        const auto & cells = v_cells.at(sp.strm);
        sp.p0 = ubatch->pos[sp.r0];
        sp.p1 = ubatch->pos[sp.r0];
        for (int64_t i = sp.r0; i < sp.r0 + sp.nr; ++i) {
            GGML_ASSERT(ubatch->seq_id[i][0] == sp.seq && "INKLSA-SJ: contiguous per-stream rows required");
            sp.p0 = std::min(sp.p0, ubatch->pos[i]);
            sp.p1 = std::max(sp.p1, ubatch->pos[i]);
            GGML_ASSERT((uint32_t) ubatch->pos[i] < cells.size() && !cells.is_empty(ubatch->pos[i]) &&
                    cells.pos_get(ubatch->pos[i]) == ubatch->pos[i] && "INKLSA-SJ: needs cells == positions");
        }
    }

    if (in.u_blk64 && in.u_blk64->buffer && in.u_cells && in.u_cells->buffer) {
        const int64_t kv_size_swa = (int64_t) kv_swa->get_size();
        std::vector<int64_t> u64;
        std::vector<int32_t> ucells;
        u64.reserve((size_t) in.n_u);
        ucells.reserve((size_t) (in.n_u * B));
        for (int64_t s = 0; s < ns; ++s) {
            const auto & sp        = spans[(size_t) s];
            const auto & cells_swa = kv_swa->v_cells.at(sp.strm_swa);
            const int64_t b0       = (int64_t) sp.p0 / B;
            const int64_t b1       = (int64_t) sp.p1 / B;
            const int64_t p_need_lo = b0 * B;
            const int64_t span_len  = (int64_t) sp.p1 - p_need_lo + 1;
            std::vector<int32_t> pos_to_swa((size_t) span_len, -1);
            const uint32_t swa_lim = cells_swa.used_max_p1();
            for (uint32_t j = 0; j < swa_lim; ++j) {
                if (!cells_swa.is_empty(j) && cells_swa.seq_has(j, sp.seq)) {
                    const llama_pos ps = cells_swa.pos_get(j);
                    if (ps >= p_need_lo && ps <= sp.p1) {
                        pos_to_swa[(size_t) (ps - p_need_lo)] = (int32_t) j;
                    }
                }
            }
            const int64_t idx_base = (int64_t) sp.strm * in.idx_cap;
            const int64_t swa_base = (int64_t) sp.strm_swa * kv_size_swa;
            bool missing_prefix = false;
            for (int64_t b = b0; b <= b1; ++b) {
                if (b * B + B - 1 > sp.p1) {
                    continue; // incomplete block: will be indexed when its last token arrives
                }
                bool complete = true;
                for (int64_t k = 0; k < B; ++k) {
                    if (pos_to_swa[(size_t) (b * B + k - p_need_lo)] < 0) {
                        complete = false;
                        break;
                    }
                }
                if (complete) {
                    u64.push_back(idx_base + b);
                    for (int64_t k = 0; k < B; ++k) {
                        ucells.push_back((int32_t) (swa_base + pos_to_swa[(size_t) (b * B + k - p_need_lo)]));
                    }
                } else {
                    missing_prefix = true;
                }
            }
            if (missing_prefix) {
                // deep mid-block seq_rm left kv_swa without this block's prefix: invalidate this stream's index only
                lsa_idx_invalidate("inklsa_sj_partial_block", (int32_t) sp.strm);
            }
        }
        GGML_ASSERT((int64_t) u64.size() <= in.n_u && "INKLSA-SJ: completed blocks exceed planned n_u");
        const int64_t dummy_row  = (int64_t) spans[0].strm * in.idx_cap + (in.idx_cap - 1);
        const int32_t dummy_cell = (int32_t) ((int64_t) spans[0].strm_swa * kv_size_swa);
        while ((int64_t) u64.size() < in.n_u) {
            u64.push_back(dummy_row);
            for (int64_t k = 0; k < B; ++k) {
                ucells.push_back(dummy_cell);
            }
        }
        ggml_backend_tensor_set(in.u_blk64, u64.data(),    0, ggml_nbytes(in.u_blk64));
        ggml_backend_tensor_set(in.u_cells, ucells.data(), 0, ggml_nbytes(in.u_cells));
    }

    if (in.onehot && in.onehot->buffer) {
        const int64_t nkv = in.onehot->ne[1], nh = in.onehot->ne[2];
        std::vector<float> oh((size_t) (nkv * nh), 0.0f);
        for (int64_t h = 0; h < nh; ++h) {
            oh[(size_t) (h * nkv + h / (nh / nkv))] = 1.0f;
        }
        ggml_backend_tensor_set(in.onehot, oh.data(), 0, ggml_nbytes(in.onehot));
    }

    if (!in.sparse || !in.elig || !in.elig->buffer || !in.sj_m3 || !in.sj_m3->buffer) {
        return -1;
    }

    const int64_t n_kv = in.sj_m3->ne[0];
    GGML_ASSERT(in.sj_m3->type == GGML_TYPE_F16 && in.sj_m3->ne[1] * in.sj_m3->ne[3] == T &&
            in.sj_m3->ne[2] == 1 && in.sj_m3->ne[3] == (ragged ? 1 : ns));
    GGML_ASSERT(in.elig->type == GGML_TYPE_F32 && in.elig->ne[0] == in.n_blk && in.elig->ne[1] == ns);

    const ggml_fp16_t f16_zero = ggml_fp32_to_fp16(0.0f);
    const ggml_fp16_t f16_ninf = ggml_fp32_to_fp16(-INFINITY);
    const ggml_fp16_t f16_sel  = ggml_fp32_to_fp16(GGML_LSA_MASK_SEL);
    std::vector<float>       elig((size_t) (in.n_blk * ns), -INFINITY);
    std::vector<ggml_fp16_t> m3((size_t) (n_kv * T), f16_ninf);
    int64_t far_end = 0;

    const int64_t b_lo = in.sinks / B;
    for (int64_t s = 0; s < ns; ++s) {
        const auto & sp        = spans[(size_t) s];
        const auto & cells     = v_cells.at(sp.strm);
        const int64_t n_kv_s   = std::min<int64_t>(n_kv, in.stream_n_kv[(size_t) s]);
        const int64_t n_blk_s  = n_kv_s / B;
        const bool    s_sparse = in.stream_sparse[(size_t) s];
        float *       elig_s   = elig.data() + s * in.n_blk;
        int64_t       b_hi     = b_lo;
        int64_t       n_elig   = 0;

        if (s_sparse) {
            b_hi = std::max<int64_t>(b_lo, ((int64_t) sp.p0 - in.window + 1) / B);
            for (int64_t b = b_lo; b < std::min(b_hi, n_blk_s); ++b) {
                bool ok = true;
                for (uint32_t c = (uint32_t) (b * B); ok && c < (uint32_t) (b * B + B); ++c) {
                    ok = c < cells.size() && !cells.is_empty(c) && cells.pos_get(c) == (llama_pos) c && cells.seq_has(c, sp.seq);
                }
                if (ok) {
                    elig_s[b] = 0.0f;
                    n_elig++;
                }
            }
        }

        for (int64_t t = sp.r0; t < sp.r0 + sp.nr; ++t) {
            const llama_pos pf = ubatch->pos[t] - (llama_pos) extent;
            if (pf < 0) {
                continue;
            }
            const int64_t c1 = std::min<int64_t>(n_kv_s, std::min<int64_t>(cells.used_max_p1(), sj_kvarn_cell_of(sp.strm, pf + 1)));
            ggml_fp16_t * row = m3.data() + t * n_kv;
            for (int64_t j = 0; j < c1; ++j) {
                if (!cells.is_empty(j) && cells.seq_has(j, sp.seq) && cells.pos_get(j) <= pf) {
                    if (s_sparse && j >= in.sinks && j < b_hi * B && elig_s[j / B] == 0.0f) {
                        row[j] = f16_sel;
                    } else {
                        row[j] = f16_zero;
                    }
                    far_end = std::max<int64_t>(far_end, j + 1);
                }
            }
        }

        if (n_elig == 0 && n_blk_s > 0) {
            // no droppable blocks exist (m3 has zero f16_sel entries): keep softmax finite (avoid 0/0 NaN in votes)
            elig_s[0] = 0.0f;
        }
    }

    ggml_backend_tensor_set(in.elig,  elig.data(), 0, ggml_nbytes(in.elig));
    ggml_backend_tensor_set(in.sj_m3, m3.data(),   0, ggml_nbytes(in.sj_m3));
    return far_end;
}

void llama_kv_cache::get_prev_tokens(const llama_ubatch & ubatch, uint32_t n, std::vector<llama_token> & res) const {
    const uint32_t n_tokens = ubatch.n_tokens;

    res.clear();
    res.resize(n_tokens*n, LLAMA_TOKEN_NULL);

    if (n == 0) {
        return;
    }

    // note: apply_ubatch() has already stored the current ubatch, so the cells cover the tokens
    //       of this very ubatch as well, which is what we want
    // the nearest cell at or before a position also resolves M-RoPE gaps, where multiple tokens
    // share the same temporal pos

    // an embd (multimodal) ubatch can repeat one position for a whole image, so positions
    // do not encode the token order; resolve its predecessors by ubatch order instead
    // same for a mixed ubatch
    const bool by_order = !ubatch.token || ubatch.is_mixed();

    std::vector<uint32_t> ord; // index among the ubatch tokens of the same seq
    std::unordered_map<llama_seq_id, std::vector<uint32_t>> seq_idx;

    if (by_order) {
        ord.resize(n_tokens);
        for (uint32_t i = 0; i < n_tokens; ++i) {
            auto & v = seq_idx[ubatch.seq_id[i][0]];
            ord[i] = v.size();
            v.push_back(i);
        }
    }

    // LLAMA_Q4S_TREE / TREE1SEQ: on a live tree verify ubatch (1 or more sequences), resolve each tree column's
    // predecessors along its own parent chain so sibling columns sharing a depth never contaminate PLE hashes.
    std::vector<const tree1seq_state *> row_tree;
    std::vector<int32_t>                row_col;
    if (!by_order && !tree1.empty()) {
        for (const auto & [seq, t] : tree1) {
            if (!t.live) {
                continue;
            }
            for (size_t c = 0; c < t.col_ubpos.size(); ++c) {
                if (t.col_ubpos[c] == ubatch.pos &&
                        t.col_ub[c] >= 0 && (uint32_t) t.col_ub[c] < n_tokens) {
                    if (row_tree.empty()) {
                        row_tree.assign(n_tokens, nullptr);
                        row_col.assign(n_tokens, -1);
                    }
                    row_tree[(uint32_t) t.col_ub[c]] = &t;
                    row_col[(uint32_t) t.col_ub[c]]  = (int32_t) c;
                }
            }
        }
    }

    for (uint32_t i = 0; i < n_tokens; ++i) {
        // TODO: a token that belongs to more than one sequence has an ambiguous history.
        //       the n-gram architectures have to reject such batches
        const llama_seq_id seq_id = ubatch.seq_id[i][0];

        if (!row_tree.empty() && row_tree[i] != nullptr && row_col[i] >= 0) {
            const tree1seq_state * tl = row_tree[i];
            int32_t cur   = row_col[i];
            int32_t above = 0;
            for (uint32_t d = 1; d <= n; ++d) {
                if (cur >= 0) {
                    cur = tl->parent[(size_t) cur];
                }
                if (cur >= 0 && tl->col_ubpos[(size_t) cur] == ubatch.pos) {
                    res[i*n + (n - d)] = ubatch.token[tl->col_ub[(size_t) cur]];
                } else {
                    above++;
                    const llama_pos p = tl->pos0 - (llama_pos) above;
                    if (p >= 0) {
                        res[i*n + (n - d)] = v_cells[seq_to_stream[seq_id]].seq_pos_tok_le(seq_id, p);
                    }
                }
            }
            continue;
        }

        for (uint32_t j = 0; j < n; ++j) {
            const llama_pos d = (llama_pos) (n - j);

            llama_pos p;
            if (by_order) {
                const auto & v = seq_idx[seq_id];
                const int64_t k = (int64_t) ord[i] - d;
                // k >= 0: an earlier token of this very ubatch; k < 0: before the chunk
                p = k >= 0 ? ubatch.pos[v[k]] : ubatch.pos[v[0]] + (llama_pos) k;
            } else {
                p = ubatch.pos[i] - d;
            }

            if (p < 0) {
                continue;
            }

            const llama_token tok = v_cells[seq_to_stream[seq_id]].seq_pos_tok_le(seq_id, p);
            res[i*n + j] = tok == sj_kvarn_ple_embd_marker ? hparams.ple_embd_token : tok;
        }
    }
}

void llama_kv_cache::get_cells_in_pos_range(
        llama_seq_id seq_id, llama_pos p0, llama_pos p1, uint32_t n_kv, std::vector<uint32_t> & res) const {
    res.clear();
    if (p0 >= p1) {
        return;
    }

    const auto & cells = v_cells.at(seq_to_stream[seq_id]);
    const uint32_t lim = std::min<uint32_t>(n_kv, cells.size());

    for (uint32_t c = 0; c < lim; ++c) {
        if (cells.is_empty(c) || !cells.seq_has(c, seq_id)) {
            continue;
        }
        const llama_pos p = cells.pos_get(c);
        if (p >= p0 && p < p1) {
            res.push_back(c);
        }
    }
}

size_t llama_kv_cache::total_size() const {
    size_t size = 0;

    for (const auto & [_, buf] : ctxs_bufs) {
        size += ggml_backend_buffer_get_size(buf.get());
    }

    return size;
}

size_t llama_kv_cache::size_k_bytes() const {
    size_t size_k_bytes = 0;

    for (const auto & layer : layers) {
        if (layer.k == nullptr) {
            continue;
        }
        const size_t row_b = ggml_row_size(layer.k->type, layer.k->ne[0]);
        size_k_bytes += layer.k->nb[1] == row_b ? ggml_nbytes(layer.k) : row_b * (size_t) layer.k->ne[1] * (size_t) layer.k->ne[2];
    }

    return size_k_bytes;
}

size_t llama_kv_cache::size_v_bytes() const {
    size_t size_v_bytes = 0;

    for (const auto & layer : layers) {
        if (layer.v == nullptr) {
            continue;
        }
        const size_t row_b = ggml_row_size(layer.v->type, layer.v->ne[0]);
        size_v_bytes += (!v_trans && layer.v->nb[1] != row_b) ? row_b * (size_t) layer.v->ne[1] * (size_t) layer.v->ne[2] : ggml_nbytes(layer.v);
    }

    return size_v_bytes;
}

ggml_tensor * llama_kv_cache::build_rope_shift(
        const llama_cparams & cparams,
               ggml_context * ctx,
                ggml_tensor * k,
                ggml_tensor * shift,
                ggml_tensor * rot,
                   uint32_t   il) const {
    const llama_rope_params rp = is_indexer ? model.get_rope_params_indexer(cparams, il) : model.get_rope_params(cparams, il);

    const auto rope_type = rp.type == LLAMA_ROPE_TYPE_MROPE || rp.type == LLAMA_ROPE_TYPE_IMROPE
                                // @ngxson : this is a workaround
                                // for M-RoPE, we want to rotate the whole vector when doing KV shift
                                // a normal RoPE should work, we just need to use the correct ordering
                                // ref: https://github.com/ggml-org/llama.cpp/pull/13870
                                ? LLAMA_ROPE_TYPE_NEOX
                                : rp.type;

    const int64_t n_head_kv     = hparams.n_head_kv(il);
    const int64_t n_embd_k_gqa  = hparams.n_embd_k_gqa(il);
    const int64_t n_embd_head_k = hparams.n_embd_head_k(il);
    const int64_t n_cells       = ggml_nelements(k)/n_embd_k_gqa;

    if (!ggml_is_quantized(k->type) && k->type != GGML_TYPE_F8_E4M3 && !rot && !rp.k_norm) {
        // we rotate only the n_rot dimensions
        ggml_tensor * k_rope =
            ggml_view_3d(ctx, k,
                rp.n_rot, n_head_kv, n_cells,
                ggml_row_size(k->type, n_embd_head_k),
                ggml_row_size(k->type, n_embd_k_gqa),
                ggml_row_size(k->type, rp.n_offs));

        return ggml_rope_ext_inplace(ctx, k_rope,
                shift, rp.factors, rp.n_rot, rope_type, rp.n_ctx_orig, rp.freq_base, rp.freq_scale,
                rp.ext_factor, rp.attn_factor, rp.beta_fast, rp.beta_slow);
    }

    // convert to f32 -> RoPE -> convert back, on whole rows as a head is not always a multiple of the block size
    ggml_tensor * tmp = ggml_reshape_3d(ctx, ggml_cast(ctx, k, GGML_TYPE_F32), n_embd_head_k, n_head_kv, n_cells);

    // rotate back
    if (rot) {
        tmp = llama_mul_mat_hadamard(ctx, tmp, rot);
    }

    // the RMS norm commutes with RoPE, but the weight does not
    if (rp.k_norm) {
        tmp = ggml_div(ctx, tmp, rp.k_norm);
    }

    tmp = ggml_rope_ext(ctx, tmp,
            shift, rp.factors, rp.n_rot, rope_type, rp.n_ctx_orig, rp.freq_base, rp.freq_scale,
            rp.ext_factor, rp.attn_factor, rp.beta_fast, rp.beta_slow);
    if (rp.n_offs > 0) {
        tmp = ggml_rope_set_offset(tmp, rp.n_offs);
    }

    if (rp.k_norm) {
        tmp = ggml_mul(ctx, tmp, rp.k_norm);
    }

    // rotate fwd
    if (rot) {
        tmp = llama_mul_mat_hadamard(ctx, tmp, rot);
    }

    return ggml_cpy(ctx, tmp, k);
}

class llm_graph_input_k_shift : public llm_graph_input_i {
public:
    llm_graph_input_k_shift(const llama_kv_cache * kv_self) : kv_self(kv_self) {}
    virtual ~llm_graph_input_k_shift() = default;

    void set_input(const llama_ubatch * ubatch) override;

    ggml_tensor * k_shift; // I32 [kv_size*n_stream]

    const llama_kv_cache * kv_self;
};

void llm_graph_input_k_shift::set_input(const llama_ubatch * ubatch) {
    GGML_UNUSED(ubatch);

    if (k_shift && k_shift->buffer) {
        kv_self->set_input_k_shift(k_shift);
    }
}

ggml_cgraph * llama_kv_cache::build_graph_shift(llm_graph_result * res, llama_context * lctx) const {
    // TODO: refactor [TAG_KV_CACHE_SHARE_CELLS]
    GGML_ASSERT(!other);

    auto * ctx = res->get_ctx();
    auto * gf  = res->get_gf();

    auto inp = std::make_unique<llm_graph_input_k_shift>(this);

    inp->k_shift = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, (int64_t) get_size()*n_stream);
    ggml_set_input(inp->k_shift);

    const auto & cparams = lctx->get_cparams();

    for (const auto & layer : layers) {
        const uint32_t il = layer.il;

        if (!hparams.has_rope(il)) {
            continue;
        }

        ggml_tensor * cur = build_rope_shift(cparams, ctx, layer.k, inp->k_shift, layer.k_rot, il);

        ggml_build_forward_expand(gf, cur);
    }

    res->add_input(std::move(inp));

    return gf;
}

void llama_kv_cache::state_write_stream_loop(
        llama_io_write_i & io,
        uint32_t n_stream,
        const llama_kv_cells_vec & v_cells,
        const std::vector<uint32_t> & v_heads,
        uint32_t n_swa,
        llama_swa_type swa_type,
        uint32_t n_swa_sink,
        bool keep_layout,
        llama_seq_id seq_id,
        const std::function<void(const cell_ranges_t &)> & write_meta_fn,
        const std::function<void(const cell_ranges_t &)> & write_data_fn,
        std::vector<std::vector<uint32_t>> * saved_cells_out,
        uint32_t back,
        bool drop_masked) {
    io.write(&n_stream, sizeof(n_stream));
    if (saved_cells_out) {
        saved_cells_out->assign(n_stream, {});
    }

    for (uint32_t s = 0; s < n_stream; ++s) {
        cell_ranges_t cr { s, {} };

        uint32_t cell_count = 0;
        const auto & cells = v_cells[s];
        uint32_t cell_range_begin = cells.size();

        for (uint32_t i = 0; i < cells.size(); ++i) {
            bool add_cell = !cells.is_empty(i) && (seq_id == -1 || cells.seq_has(i, seq_id));

            if (add_cell && seq_id != -1 && (!keep_layout || drop_masked || back > 0)) {
                const llama_pos p_max = cells.seq_pos_max(seq_id) - (llama_pos) back;
                const bool is_masked = (!keep_layout || drop_masked) && cells.pos_get(i) >= (llama_pos) n_swa_sink &&
                    llama_hparams::is_masked_swa(n_swa, swa_type, cells.pos_get(i), p_max);
                add_cell = !is_masked && cells.pos_get(i) <= p_max;
            }

            if (add_cell) {
                ++cell_count;
                if (saved_cells_out) {
                    (*saved_cells_out)[s].push_back(i);
                }
                if (cell_range_begin == cells.size()) {
                    cell_range_begin = i;
                }
            } else if (cell_range_begin != cells.size()) {
                cr.data.emplace_back(cell_range_begin, i);
                cell_range_begin = cells.size();
            }
        }

        if (cell_range_begin != cells.size()) {
            cr.data.emplace_back(cell_range_begin, cells.size());
        }

        uint32_t cell_count_check = 0;
        for (const auto & range : cr.data) {
            cell_count_check += range.second - range.first;
        }
        GGML_ASSERT(cell_count == cell_count_check);

        io.write(&cell_count, sizeof(cell_count));
        if (cell_count == 0) {
            continue;
        }

        if (keep_layout) {
            const uint32_t head_w = v_heads[s];
            io.write(&head_w, sizeof(head_w));
            for (const auto & range : cr.data) {
                for (uint32_t i = range.first; i < range.second; ++i) {
                    io.write(&i, sizeof(i));
                }
            }
        }

        write_meta_fn(cr);
        if (write_data_fn) {
            write_data_fn(cr);
        }
    }
}

// [ERPROB] LLAMA_CKPT_KEEP_LAYOUT=1 (default off = unchanged): a partial (context checkpoint) save of a sliding-window
// ring keeps the cell layout, as a slot save file does. The restored cells go back to their saved indices, so attention
// sums over the same cells in the same order as the run that took the checkpoint, and checkpoint reuse reads bit for bit
// like a cold run (without it, Inkling 2 F16 and Inkling 2 loop checkpoint reuse differ from cold by rounding).
// Opt-in because it changes the PARTIAL_ONLY blob of SWA caches: save and restore must use the same setting, and
// checkpoints persisted by an older build (disk prompt cache, eval cache, slot sidecars) do not load with it on.
// Only for a ring (cache smaller than the window per sequence + 16384 cells): a --swa-full cache would store every
// masked cell of the context.
llama_state_seq_flags llama_kv_cache::ckpt_keep_layout(llama_state_seq_flags flags, llama_seq_id seq_id) const {
    static const bool on = [] {
        const char * e = getenv("LLAMA_CKPT_KEEP_LAYOUT");
        return e != nullptr && atoi(e) != 0;
    }();
    if (!on || !(flags & LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) || seq_id < 0 || swa_type == LLAMA_SWA_TYPE_NONE ||
            v_cells.empty()) {
        return flags;
    }
    const uint64_t ring_max = (uint64_t) n_swa * std::max<size_t>(seq_to_stream.size(), 1) + 16384;
    if ((uint64_t) v_cells[0].size() > ring_max) {
        return flags;
    }
    return flags | LLAMA_STATE_SEQ_FLAGS_KEEP_LAYOUT;
}

void llama_kv_cache::state_write_idx_ring_meta(llama_io_write_i & io, llama_seq_id seq_id,
        llama_state_seq_flags flags, std::vector<std::vector<uint32_t>> & saved_cells_out) const {
    GGML_ASSERT(!other && idx_ring_rows > 0);
    tree1seq_async_sync();
    flags = ckpt_keep_layout(flags, seq_id);
    saved_cells_out.assign(n_stream, {});

    if ((flags & LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) && swa_type == LLAMA_SWA_TYPE_NONE) {
        return;
    }

    const bool keep_layout = (flags & LLAMA_STATE_SEQ_FLAGS_KEEP_LAYOUT) && seq_id != -1;
    const auto write_meta_fn = [&](const cell_ranges_t & cr) { state_write_meta(io, cr, seq_id); };
    state_write_stream_loop(
            io, n_stream, v_cells, v_heads, n_swa, swa_type, n_swa_sink, keep_layout, seq_id,
            write_meta_fn, {}, &saved_cells_out);
}

uint32_t llama_kv_cache::swa_back_max(llama_seq_id seq_id) const {
    if (other || idx_ring_rows > 0 || swa_type != LLAMA_SWA_TYPE_STANDARD || n_swa_sink != 0 || get_size() <= n_swa) {
        return 0;
    }
    const int64_t most = std::min<int64_t>(get_size() - n_swa, 255);
    if (seq_id < 0) {
        return (uint32_t) most;
    }
    if ((size_t) seq_id >= seq_to_stream.size()) {
        return 0;
    }
    const auto & cells = v_cells[seq_to_stream[seq_id]];
    const int64_t p0 = cells.seq_pos_min(seq_id), p1 = cells.seq_pos_max(seq_id);
    if (p0 < 0) {
        return 0;
    }
    // a window that ends at p1 - back begins at p1 - back + 1 - n_swa
    return (uint32_t) std::max<int64_t>(0, std::min(most, p0 == 0 ? p1 : p1 + 1 - (int64_t) n_swa - p0));
}

void llama_kv_cache::state_write(llama_io_write_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) const {
    flags = ckpt_keep_layout(flags, seq_id);
    if (llama_hydra_active(model) && seq_id < 0) {
        throw std::runtime_error("LLAMA_TSPLIT_HYDRA: whole-context state_write (seq_id == -1) is not supported; save per sequence");
    }
    llama_hydra_read_dev_guard hydra_read_guard(llama_hydra_active(model) ? seq_id : -1);
    // TODO: refactor [TAG_KV_CACHE_SHARE_CELLS]
    if (other) {
        return;
    }

    if (idx_ring_rows > 0) {
        throw std::runtime_error("rolling indexer ring cache state must be serialized via hybrid_idx");
    }

    if (sj_kvarn.enabled() && !sj_kvarn_swa) {
        if (flags & LLAMA_STATE_SEQ_FLAGS_SJ_EXACT) {
            state_write_sj_ckpt(io, seq_id, (flags & LLAMA_STATE_SEQ_FLAGS_SJ_LAZY) != 0, flags >> 24); // [#240] the exact checkpoint section alone
            return;
        }
        state_write_sj_kvarn(io, seq_id);
        return;
    }

    // upstream e467e5b5e: a non-SWA cache holds no partial state (after the SJ-KVaRN path, see state_read_sinfo)
    if ((flags & LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) && swa_type == LLAMA_SWA_TYPE_NONE) {
        return;
    }

    if (sj_kvarn_swa) {
        const auto cfg = sj_kvarn_swa_state_config();
        const uint32_t magic = 0x57534a53u, n_cfg = cfg.size(); // "SJSW"
        io.write(&magic, sizeof(magic));
        io.write(&n_cfg, sizeof(n_cfg));
        io.write(cfg.data(), cfg.size()*sizeof(int64_t));
    }

    // [EVALFLAG] keep the cell layout of the sequence: masked SWA cells are saved too, and each cell's index and the
    // stream head follow the cell count, so the load puts every cell back where it was and attention sums over the
    // cells in the same order as before the save
    const bool keep_layout = sj_kvarn_swa || ((flags & LLAMA_STATE_SEQ_FLAGS_KEEP_LAYOUT) && seq_id != -1);
    // [CKPTWIN] a context checkpoint of an SJ-KVaRN window cache leaves the masked cells out, as one of a plain window cache does: after a
    // long prompt the cache holds five windows (n_ubatch 4096) and the checkpoint was as large. The saved cells keep their index, so
    // attention sums in the same order. A slot file (no PARTIAL_ONLY) still takes every cell. LLAMA_CKPT_SJ_WINDOW=0 = every cell
    static const bool ckpt_window = [] {
        const char * e = getenv("LLAMA_CKPT_SJ_WINDOW");
        return e != nullptr && *e != '\0' ? atoi(e) != 0 : !ggml_defaults_legacy();
    }();
    const bool drop_masked = sj_kvarn_swa && ckpt_window && seq_id != -1 &&
        (flags & (LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY | LLAMA_STATE_SEQ_FLAGS_WINDOW));
    const auto write_meta_fn = [&](const cell_ranges_t & cr) { state_write_meta(io, cr, seq_id); };
    const auto write_data_fn = [&](const cell_ranges_t & cr) { state_write_data(io, cr); };
    state_write_stream_loop(
            io, n_stream, v_cells, v_heads, n_swa, swa_type, n_swa_sink, keep_layout, seq_id,
            write_meta_fn, write_data_fn, nullptr, seq_id < 0 ? 0 : flags >> 24, drop_masked);
}

void llama_kv_cache::state_read(llama_io_read_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) {
    flags = ckpt_keep_layout(flags, seq_id);
    scratch_cancel();
    // restored K bypasses the graph: LSA index cache rebuilds on the next graph. LLAMA_LSA_MULTI=1: only the restored
    // sequence's stream (its caches are keyed by the sequence id; the other slots keep theirs)
    // LLAMA_LSA_CKPT_KEEP: an exact checkpoint decides that itself, it knows which cells stay as they are
    const bool exact = sj_kvarn.enabled() && !sj_kvarn_swa && !other && (flags & LLAMA_STATE_SEQ_FLAGS_SJ_EXACT);
    if (!exact || !lsa_ckpt_keep_on()) lsa_idx_invalidate("state_read", llama_lsa_stream_of(seq_id)); // -1 (every stream) unless LLAMA_LSA_MULTI
    if (sj_kvarn.enabled() && !sj_kvarn_swa && !other) {
        // see the matching refusal in state_read_sinfo (block KV streaming is refused at construction anyway)
        if (kv_stream_runtime.runtime != nullptr) {
            throw std::runtime_error(
                "llama_state_*: loading KV cache state is not supported while block KV "
                "streaming is active (--kv-stream-arena-mib)");
        }
        if (flags & LLAMA_STATE_SEQ_FLAGS_SJ_EXACT) {
            state_read_sj_ckpt(io, seq_id); // [#240]
            return;
        }
        state_read_sj_kvarn(io, seq_id);
        return;
    }
    state_read_sinfo(io, seq_id, flags, nullptr, nullptr);
}

void llama_kv_cache::state_mirror_cell_ext(const llama_kv_cache & source, const slot_info_vec_t & slots) {
    // Raw indexer keys disable RoPE in their cache hparams, so their legacy
    // state section omits x/y. The attention section owns those positions.
    // Recover them after restoring the shared layout, without changing the
    // serialized format or touching unrelated cells.
    if (!source.has_cell_ext()) {
        return;
    }
    // an empty layout means the attention restore wrote no cells (partial-only restores of a cache without a
    // sliding window return early), so there is nothing to mirror
    if (slots.empty()) {
        return;
    }
    GGML_ASSERT(v_cells.size() == source.v_cells.size() && slots.size() == v_cells.size());
    for (const auto & slot : slots) {
        for (size_t s = 0; s < slot.n_stream(); ++s) {
            const uint32_t stream = slot.strm[s];
            GGML_ASSERT(stream < v_cells.size());
            auto & dst = v_cells[stream];
            const auto & src = source.v_cells[stream];
            for (uint32_t cell : slot.idxs[s]) {
                GGML_ASSERT(cell < dst.size() && cell < src.size());
                GGML_ASSERT(!dst.is_empty(cell) && !src.is_empty(cell) && dst.pos_get(cell) == src.pos_get(cell));
                dst.ext_set(cell, src.ext_get(cell));
            }
        }
    }
}

static bool kv_empty_restore_clear_enabled() {
    const char * env = getenv("LLAMA_KV_EMPTY_RESTORE_CLEAR");
    return env != nullptr && *env != '\0' ? atoi(env) != 0 : !ggml_defaults_legacy();
}

void llama_kv_cache::state_read_sinfo(
        llama_io_read_i & io,
           llama_seq_id   seq_id,
  llama_state_seq_flags   flags,
      slot_info_vec_t *   sinfos_out,
const slot_info_vec_t *   sinfos_in) {
    scratch_cancel();
    flags = ckpt_keep_layout(flags, seq_id); // [ERPROB] (also reached directly from hybrid_idx)
    // TODO: refactor [TAG_KV_CACHE_SHARE_CELLS]
    if (other) {
        return;
    }
    if (idx_ring_rows > 0) {
        // state_read_data() normally drains async tree1seq compaction; ring mode skips it and reads k_tensor in hybrid_idx
        tree1seq_async_sync();
    }

    // See the matching note in state_write() - the block-streamed KV buffer is
    // a full-size pinned host buffer, so the flat cell-order read/write used by
    // state_read_data is valid. Restoring runs between tasks with no batch in
    // flight; each write goes through the buffer interface, which memcpys into
    // the host storage and fully resets the GPU resident mirror (loaded pages,
    // dirty-row bookkeeping, layer maps) plus bumps the generation counter that
    // keys the graph cache, so a restored state is consistent for the runtime.

    if (sj_kvarn.enabled() && !sj_kvarn_swa) {
        if (sinfos_in) {
            throw std::runtime_error("SJ-KVaRN cache: an SJ-KVaRN cache cannot mirror another cache's restored layout");
        }
        const uint32_t n = state_read_sj_kvarn(io, seq_id);
        if (sinfos_out) {
            // a cache that mirrors this one (the qwen4exp QSA indexer) takes the restored layout: one stream per
            // sequence, position p at cell p, so the sequence's stream holds cells [0, n)
            sinfos_out->assign(n_stream, slot_info{});
            if (n > 0) {
                const uint32_t strm = sj_kvarn_seq_stream(seq_id);
                slot_info & si = (*sinfos_out)[strm];
                si.s0 = strm;
                si.s1 = strm;
                si.resize(1);
                si.strm[0] = strm;
                si.idxs[0].resize(n);
                for (uint32_t i = 0; i < n; ++i) {
                    si.idxs[0][i] = i;
                }
            }
        }
        return;
    }

    // upstream e467e5b5e: a non-SWA cache holds no partial state (after the SJ-KVaRN path, whose PARTIAL_ONLY
    // checkpoints the server takes on plain models too; the hybrid wrappers keep SJ-KVaRN attention out of them)
    if ((flags & LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) && swa_type == LLAMA_SWA_TYPE_NONE) {
        return;
    }

    if (sj_kvarn_swa) {
        const auto cfg = sj_kvarn_swa_state_config();
        uint32_t magic, n_cfg;
        io.read(&magic, sizeof(magic));
        io.read(&n_cfg, sizeof(n_cfg));
        if (magic != 0x57534a53u || n_cfg != cfg.size()) {
            throw std::runtime_error("SJ-KVaRN SWA: incompatible saved-state header");
        }
        for (int64_t value : cfg) {
            int64_t saved;
            io.read(&saved, sizeof(saved));
            if (saved != value) {
                throw std::runtime_error("SJ-KVaRN SWA: saved-state configuration differs");
            }
        }
    }

    // TODO: fix incosistent handling of `seq_id < 0` and `seq_id == -1` in the codebase [TAG_LLAMA_SEQ_ID_NEG]
    GGML_ASSERT(seq_id == -1 || (seq_id >= 0 && (size_t) seq_id < seq_to_stream.size()));

    if (sinfos_out) {
        sinfos_out->assign(n_stream, slot_info{});
    }

    if (sinfos_in && sinfos_in->size() != n_stream) {
        throw std::runtime_error("failed to restore kv cache: mirrored slot layout has the wrong stream count");
    }

    uint32_t n_stream_cur;
    io.read(&n_stream_cur, sizeof(n_stream_cur));
    // [EVALFLAG] a single sequence goes to its own stream whatever stream it was saved from, so its state also loads
    // into a cache with another stream count (another --parallel / --kv-unified); a whole-context restore still needs
    // the same layout. A mirrored pair (indexer cache) keys its slot infos by the stream the sequence lands in, so
    // both caches of the pair agree for any saved stream count
    const bool single_seq = seq_id != -1;
    if (n_stream_cur != n_stream && !single_seq) {
        throw std::runtime_error("n_stream mismatch");
    }
    if (n_stream_cur == 0 || n_stream_cur > LLAMA_MAX_SEQ) {
        throw std::runtime_error("failed to restore kv cache: bad stream count");
    }

    // a whole-context restore replaces every stream, so the cache is emptied once here. clear()
    // resets all streams at once, so doing this per stream below would throw away the streams
    // already read and leave only the last one
    if (seq_id == -1) {
        clear(true);
    }

    // the mirrored layout is keyed by the stream the cells land in (for one sequence: that sequence's stream,
    // whichever stream the file held it in), so the two caches agree even when the file came from another sequence
    // or from a server with another stream count
    bool mirror_used = false;

    for (uint32_t s = 0; s < n_stream_cur; ++s) {
        uint32_t cell_count;
        io.read(&cell_count, sizeof(cell_count));

        const uint32_t strm = seq_id == -1 ? s : seq_to_stream[seq_id];

        if (cell_count == 0) {
            // a mirrored cache must be empty here as well, or the two no longer agree cell for cell
            // (one sequence: the other streams of the file are empty, checked after the loop instead)
            if (seq_id == -1 && sinfos_in && !(*sinfos_in)[strm].empty()) {
                throw std::runtime_error("failed to restore kv cache: mirrored cache holds cells this one does not");
            }
            continue;
        }

        if (sj_kvarn_swa && cell_count > v_cells[strm].size()) {
            throw std::runtime_error("SJ-KVaRN SWA: saved cell count exceeds cache capacity");
        }
        if (sj_kvarn_swa && single_seq && mirror_used) {
            throw std::runtime_error("SJ-KVaRN SWA: a saved sequence has multiple populated streams");
        }

        slot_info sinfo;

        // [EVALFLAG] the saved cell layout (see state_write)
        std::vector<uint32_t> layout;
        uint32_t layout_head = 0;
        if (sj_kvarn_swa || ((flags & LLAMA_STATE_SEQ_FLAGS_KEEP_LAYOUT) && seq_id != -1)) {
            io.read(&layout_head, sizeof(layout_head));
            layout.resize(cell_count);
            for (uint32_t i = 0; i < cell_count; ++i) {
                io.read(&layout[i], sizeof(layout[i]));
            }
        }

        if (sj_kvarn_swa) {
            if (layout_head > v_cells[strm].size()) {
                throw std::runtime_error("SJ-KVaRN SWA: saved stream head exceeds cache capacity");
            }
            for (uint32_t i = 0; i < cell_count; ++i) {
                if (layout[i] >= v_cells[strm].size() || (i > 0 && layout[i] <= layout[i - 1])) {
                    throw std::runtime_error("SJ-KVaRN SWA: invalid saved cell layout");
                }
            }
        }

        // [KVRESTORE] masked cells of a KEEP_LAYOUT save that cannot go back to their saved indices are dropped (a cache
        // that mirrors this layout cell for cell drops the same ones)
        std::vector<bool> dropped;

        bool res = true;
        try {
            res = res && state_read_meta(io, strm, cell_count, sinfo, seq_id, sinfos_in ? &(*sinfos_in)[strm] : nullptr,
                    layout.empty() ? nullptr : &layout, layout_head, &dropped, sinfos_out != nullptr);
            mirror_used = true;

            if (idx_ring_rows == 0) {
                res = res && state_read_data(io, strm, cell_count, sinfo, dropped);
            }
        } catch (...) {
            res = false;
        }

        if (!res) {
            state_clear(seq_id, strm, sinfo);
            throw std::runtime_error("failed to restore kv cache");
        }

        if (sinfos_out) {
            (*sinfos_out)[strm] = sinfo;
        }
        lsa_seal_restored(strm);
    }

    // one sequence: the mirrored cache restored cells for it, so this cache must have restored some as well
    if (seq_id != -1 && sinfos_in && !mirror_used && !(*sinfos_in)[seq_to_stream[seq_id]].empty()) {
        throw std::runtime_error("failed to restore kv cache: mirrored cache holds cells this one does not");
    }

    // LLAMA_KV_EMPTY_RESTORE_CLEAR (default on; 0 or LLAMA_DEFAULTS=legacy off): a single-sequence state with no cells empties the destination
    // sequence, like a state with cells replaces it. Off: the destination keeps its old cells.
    // Only when no stream of the file held cells: an empty stream must not clear cells restored from an earlier one.
    // SJ-KVaRN sliding-window half: always (the full-attention SJ half clears its sequence too, see
    // state_read_sj_kvarn), so both halves of the iSWA pair stay consistent.
    if (sj_kvarn_swa && seq_id != -1 && !mirror_used) {
        seq_rm(seq_id, -1, -1);
    } else if (seq_id != -1 && !mirror_used && kv_empty_restore_clear_enabled()) {
        seq_rm(seq_id, -1, -1);
    }
}

//
// SJ-KVaRN sequence state
//
// An SJ-KVaRN cache has a single stream whose cell index equals the position, so a saved sequence always
// covers positions [0, n) of the cache. The stream starts like an ordinary cache stream (u32 n_stream = 1,
// u32 cell_count, then the per-cell meta of state_write_meta), followed by this block in place of the K/V
// row data:
//
//   u32 magic 'SJKV', u32 version
//   u32 n_cfg,  i64 cfg[n_cfg]   configuration that must match the restoring cache exactly (see sj_kvarn_state_cfg)
//   u32 n_info, i64 info[n_info] ring rows, pool groups per head, cells (capacity checks only)
//   u32 B, u32 B_prev, u32 sj_N, u32 draining   sealed end, previous sealed end, visible end, adaptive-tail flush state
//   u32 R                                       (version 2) first saved ring position, sink <= R <= B, on a group boundary
//   per cache layer, in layer order:
//     K then V staging rows of positions [0, min(sink, n))         (sink rows, staging type)
//     K then V fp16 sink rows of positions [0, min(sink, n))       (only with the separate F16 sink)
//     K then V staging rows of positions [R, n), in position order (ring rows; the ring offset is not saved)
//     sealed records [0, (B - sink)/group) x n_head_kv             (body, exactly the bytes the seal wrote)
//
// Ring rows of [R, B) are not read by attention, but a seq_rm below B reopens them (re-seals from the same rows).
// [#197] With the grid seal schedule R = the reopen bound of the live ring, so a restored state can be cut and
// re-prefilled exactly like the live cache it was saved from (a server checkpoint restore then matches a cold run);
// with LLAMA_SJKVARN_SEAL_GRID=0, R = B (version 1 layout, smaller state). Version 1 states (R = B) still load.
// The plain-cache reader fails on the magic (it reads it as the v_trans flag), and this reader fails on a plain
// stream for the same reason.
//
static constexpr uint32_t LLAMA_SJ_KVARN_STATE_MAGIC   = 0x564b4a53u; // "SJKV"
static constexpr uint32_t LLAMA_SJ_KVARN_STATE_VERSION = 2;

namespace {
struct sj_kvarn_state_field {
    std::string name;
    int64_t     value;
};
}

static std::vector<sj_kvarn_state_field> sj_kvarn_state_cfg(
        const llama_sj_kvarn_config & c, ggml_type type_k, ggml_type type_v, bool fused_rot, int32_t seal_iters,
        const size_t rec_bytes[2], uint32_t n_layers_edge, const std::vector<sj_kvarn_state_field> & layer_fields) {
    const bool edge = c.edge_layers > 0;
    std::vector<sj_kvarn_state_field> f = {
        { "bits_k",          c.bits_k },
        { "bits_v",          c.bits_v },
        { "body_type",       c.body_type },
        { "staging_type_k",  type_k },
        { "staging_type_v",  type_v },
        { "sink",            c.sink },
        { "sink_type",       c.sink_type == GGML_TYPE_F16 ? GGML_TYPE_F16 : -1 },
        { "group",           c.group },
        { "tail",            c.tail },
        { "tail_max",        c.tail_max },
        { "flush_chunk",     c.tail_max > 0 ? c.flush_chunk : 0 },
        { "edge_layers",     c.edge_layers },
        { "edge_bits_k",     edge ? c.edge_bits_k : 0 },
        { "edge_bits_v",     edge ? c.edge_bits_v : 0 },
        { "edge_body_type",  edge ? c.edge_body_type : -1 },
        { "fused_rotation",  fused_rot ? 1 : 0 },
        { "rec_bytes",       (int64_t) rec_bytes[0] },
        { "rec_bytes_edge",  (int64_t) rec_bytes[1] },
        { "n_layers_edge",   n_layers_edge },
    };
    f.insert(f.end(), layer_fields.begin(), layer_fields.end());
    if (seal_iters != 16) {
        // omit for legacy 16-pass sealer so older 16-pass saved states restore cleanly under LLAMA_SJ_KVARN_SEAL_ITERS=16;
        // tag with a reserved negative sentinel so it can never collide with positive trailing fields (e.g. k_domain_unrotated=1)
        f.push_back({ "seal_iters_tag", -0x5345414cLL });
        f.push_back({ "seal_iters",     seal_iters });
    }
    return f;
}

static const char * sj_kvarn_body_name(int64_t body_type) {
    switch (body_type) {
        case GGML_TYPE_F32:      return "scalar";
        case GGML_TYPE_I16:      return "trellis";
        case GGML_TYPE_TURBO4_0: return "turbo4 (tiered TQ)";
        default:                 return "?";
    }
}

std::vector<int64_t> llama_kv_cache::sj_kvarn_swa_state_config() const {
    const auto cfg = sj_kvarn_state_cfg(sj_kvarn, type_k(), type_v(), sj_kvarn_fused_rot_on, sj_kvarn_seal_iters,
            sj_kvarn_rec_bytes, sj_kvarn_n_layers_edge, {});
    std::vector<int64_t> values = { 1, n_swa, swa_type, get_size(), (int64_t) layers.size() };
    for (const auto & field : cfg) { values.push_back(field.value); }
    for (const auto & layer : layers) {
        values.insert(values.end(), { layer.il, hparams.n_head_kv(layer.il),
                (int64_t) layer.k->nb[1], (int64_t) layer.v->nb[1] });
    }
    return values;
}

void llama_kv_cache::state_write_sj_kvarn(llama_io_write_i & io, llama_seq_id seq_id) const {
    GGML_ASSERT(seq_id == -1 || (seq_id >= 0 && (size_t) seq_id < seq_to_stream.size()));
    if (seq_id == -1 && n_stream > 1) {
        throw std::runtime_error("SJ-KVaRN cache: with several sequences (--parallel > 1) the state is saved per sequence");
    }
    if (sj_kvarn_noseal) {
        // the never-seal layers keep [sink, sealed end) in ring rows that the saved state does not carry
        throw std::runtime_error("SJ-KVaRN cache: cannot save state with LLAMA_SJKVARN_NOSEAL (an investigation switch)");
    }

    // one sequence per stream: its stream holds exactly that sequence
    const uint32_t strm = sj_kvarn_seq_stream(seq_id);
    const auto & sst = sj_kvarn_st[strm];
    if (sst.B_pending != sst.B) {
        throw std::runtime_error("SJ-KVaRN cache: cannot save state while a seal is pending");
    }

    const auto & cells = v_cells[strm];

    // the sequence must hold exactly the cells [0, n) with positions from 0 that never decrease (position i at cell i without M-RoPE), and nothing may lie above it
    // (a draft cache may start later and skip positions: it has no image rows)
    uint32_t n = 0;
    for (uint32_t i = 0; i < cells.size(); ++i) {
        if (cells.is_empty(i) || (seq_id != -1 && !cells.seq_has(i, seq_id))) {
            continue;
        }
        const llama_pos pos = cells.pos_get(i);
        if (i != n || (i == 0 ? (sj_kvarn.draft ? pos < 0 : pos != 0) : pos < cells.pos_get(i - 1)) ||
                (!has_cell_ext() && !sj_kvarn.draft && pos != (llama_pos) i)) {
            throw std::runtime_error("SJ-KVaRN cache: cannot save state: the sequence does not hold a contiguous prefix [0, n)");
        }
        ++n;
    }
    if (n > 0 && cells.used_max_p1() != n) {
        throw std::runtime_error("SJ-KVaRN cache: cannot save state: other sequences hold cells beyond this one");
    }

    const uint32_t n_stream_w = 1;
    io.write(&n_stream_w, sizeof(n_stream_w));
    io.write(&n, sizeof(n));
    if (n == 0) {
        return;
    }

    const uint32_t S = sj_kvarn.sink;
    const uint32_t G = sj_kvarn.group;
    const uint32_t B = sst.B;
    if (B > S && B > n) {
        throw std::runtime_error("SJ-KVaRN cache: cannot save state: sealed end lies beyond the sequence");
    }

    cell_ranges_t cr { strm, { { 0, n } } };
    state_write_meta(io, cr, seq_id);

    io.write(&LLAMA_SJ_KVARN_STATE_MAGIC,   sizeof(uint32_t));
    io.write(&LLAMA_SJ_KVARN_STATE_VERSION, sizeof(uint32_t));

    std::vector<sj_kvarn_state_field> lf;
    for (const auto & layer : layers) {
        const std::string p = "layer" + std::to_string(layer.il) + ".";
        lf.push_back({ p + "il",        layer.il });
        lf.push_back({ p + "tier",      layer.sj_kvarn_tier });
        lf.push_back({ p + "bits_k",    layer.sj_kvarn_bits_k });
        lf.push_back({ p + "bits_v",    layer.sj_kvarn_bits_v });
        lf.push_back({ p + "body_type", layer.sj_kvarn_body_type });
        lf.push_back({ p + "rec_bytes", (int64_t) layer.sj_kvarn_rec_bytes });
        lf.push_back({ p + "n_head_kv", hparams.n_head_kv(layer.il) });
        lf.push_back({ p + "k_row",     (int64_t) layer.k->nb[1] });
        lf.push_back({ p + "v_row",     (int64_t) layer.v->nb[1] });
    }
    if (!sj_wush.empty()) { // EXPERIMENTAL WUSH-KV: the stored rows live in the transform's basis
        lf.push_back({ "wush_layers", (int64_t) sj_wush.size() });
        lf.push_back({ "wush_hash",   (int64_t) sj_wush_hash });
    }
    if (sj_kvarn_kunrot_on) { // INKKV candidate A: K rows in the un-rotated basis; absent = rotated (older states)
        lf.push_back({ "k_domain_unrotated", 1 });
    }
    if (sj_kvarn_hkv_local) { // LLAMA_TSPLIT_SJKV_HEADS: F16 sink rows are stored per device (head slice per row)
        lf.push_back({ "tsplit_sjkv_heads_local", (int64_t) sj_kvarn_hkv_local });
        if (sj_kvarn_mixed_split) {
            for (const auto & layer : layers) {
                lf.push_back({ "l" + std::to_string(layer.il) + "_tsplit_hkv_local", (int64_t) layer.sj_kvarn_hkv_local });
            }
        }
    }
    const auto cfg = sj_kvarn_state_cfg(sj_kvarn, layers[0].k->type, layers[0].v->type, sj_kvarn_fused_rot_on, sj_kvarn_seal_iters,
            sj_kvarn_rec_bytes, sj_kvarn_n_layers_edge, lf);
    const uint32_t n_cfg = cfg.size();
    io.write(&n_cfg, sizeof(n_cfg));
    for (const auto & f : cfg) {
        io.write(&f.value, sizeof(f.value));
    }
    const int64_t info[3] = { sj_kvarn_cap, sj_kvarn_n_groups_seq, cells.size() };
    const uint32_t n_info = 3;
    io.write(&n_info, sizeof(n_info));
    io.write(info, sizeof(info));

    // [#197] first saved ring position: the reopen bound of the live ring (grid schedule), else B
    const uint32_t R = sj_kvarn_grid && B > S ? std::min(B, sj_kvarn_reopen_lo(strm)) : B;
    const uint32_t st[5] = { B, sst.B_prev, sst.N, sst.draining ? 1u : 0u, R };
    io.write(st, sizeof(st));

    const uint32_t n_sink = std::min(S, n);
    const uint32_t n_rec  = (B - S)/G;

    tree1seq_async_sync();

    const uint32_t data_strm = resolve_pending_copy_src(strm);

    for (const auto & layer : layers) {
        ggml_tensor * tk = layer.k;
        ggml_tensor * tv = layer.v;
        const size_t rk = tk->nb[1], rv = tv->nb[1];
        const size_t ok = (size_t) data_strm*tk->nb[2], ov = (size_t) data_strm*tv->nb[2]; // the stream's live staging block
        io.write_tensor(tk, ok, (size_t) n_sink*rk);
        io.write_tensor(tv, ov, (size_t) n_sink*rv);
        if (sj_kvarn.sink_type == GGML_TYPE_F16) {
            // appended fp16 sink storage: position p at (S + cap)*row + p*n_embd*2 (see the sj_kvarn attention)
            // LLAMA_TSPLIT_SJKV_HEADS: every device packs its own heads' sinks, so whole rows move
            io.write_tensor(tk, ok + (size_t) (S + sj_kvarn_cap)*rk, sj_kvarn_sink_io_bytes(n_sink, tk, layer.sj_kvarn_hkv_local));
            io.write_tensor(tv, ov + (size_t) (S + sj_kvarn_cap)*rv, sj_kvarn_sink_io_bytes(n_sink, tv, layer.sj_kvarn_hkv_local));
        }
        for (int is_v = 0; is_v < 2; ++is_v) {
            ggml_tensor * t = is_v ? tv : tk;
            const size_t r = is_v ? rv : rk;
            const size_t o = is_v ? ov : ok;
            for (uint32_t p = std::max(R, S); p < n;) {
                const uint32_t row = sj_kvarn_ring_row(p);
                const uint32_t m   = std::min(n - p, S + sj_kvarn_cap - row);
                io.write_tensor(t, o + (size_t) row*r, (size_t) m*r);
                p += m;
            }
        }
        // records in group order; a paged pool holds group g at its table record
        const size_t rec_stride = (size_t) hparams.n_head_kv(layer.il)*layer.sj_kvarn_rec_bytes;
        if (!sj_kvarn_paged) {
            if (n_rec > 0) {
                io.write_tensor(layer.body, 0, (size_t) n_rec*rec_stride);
            }
        } else {
            for (uint32_t g = 0; g < n_rec; ++g) {
                GGML_ASSERT(sst.table[g] >= 0);
                io.write_tensor(layer.body, (size_t) sst.table[g]*rec_stride, rec_stride);
            }
        }
    }
}

uint32_t llama_kv_cache::state_read_sj_kvarn(llama_io_read_i & io, llama_seq_id seq_id) {
    GGML_ASSERT(seq_id == -1 || (seq_id >= 0 && (size_t) seq_id < seq_to_stream.size()));
    if (seq_id == -1 && n_stream > 1) {
        throw std::runtime_error("SJ-KVaRN cache: with several sequences (--parallel > 1) the state is restored per sequence");
    }

    const uint32_t strm = sj_kvarn_seq_stream(seq_id);
    auto & cells = v_cells[strm];

    uint32_t n_stream_r = 0;
    io.read(&n_stream_r, sizeof(n_stream_r));
    if (n_stream_r != 1) {
        throw std::runtime_error("SJ-KVaRN cache: state has " + std::to_string(n_stream_r) + " streams, expected 1");
    }
    uint32_t n = 0;
    io.read(&n, sizeof(n));

    // cells already held by other sequences would collide with positions [0, n) of the restored one
    auto check_free = [&]() {
        if (seq_id == -1) {
            return;
        }
        for (uint32_t i = 0; i < cells.size(); ++i) {
            if (!cells.is_empty(i) && !(cells.seq_has(i, seq_id) && cells.seq_count(i) == 1)) {
                throw std::runtime_error("SJ-KVaRN cache: cannot restore a sequence while other sequences hold cells");
            }
        }
    };

    if (n == 0) {
        if (seq_id == -1) {
            clear(true);
        } else if (sj_kvarn_empty_restore_clear) {
            seq_rm(seq_id, -1, -1); // full-attention half of an iSWA pair with an SJ-KVaRN sliding-window half
        } else if (kv_empty_restore_clear_enabled()) {
            check_free();
            seq_rm(seq_id, -1, -1);
        }
        return 0;
    }

    if (n > cells.size()) {
        throw std::runtime_error("SJ-KVaRN cache: state holds " + std::to_string(n) + " cells, the cache has " + std::to_string(cells.size()));
    }

    // per-cell meta (state_write_meta)
    std::vector<llama_kv_cell_ext> exts(has_cell_ext() ? n : 0);
    std::vector<llama_pos> poss(n);
    std::vector<std::vector<llama_seq_id>> seqs(n);
    for (uint32_t i = 0; i < n; ++i) {
        llama_pos pos;
        uint32_t  n_seq_id;
        io.read(&pos,      sizeof(pos));
        io.read(&n_seq_id, sizeof(n_seq_id));
        // as saved: positions from 0 that never decrease (position i at cell i without M-RoPE)
        if (i == 0 ? (sj_kvarn.draft ? pos < 0 : pos != 0) : (pos < poss[i - 1] || (!has_cell_ext() && !sj_kvarn.draft && pos != (llama_pos) i))) {
            throw std::runtime_error("SJ-KVaRN cache: state cell " + std::to_string(i) + " holds position " + std::to_string(pos));
        }
        poss[i] = pos;
        if (has_cell_ext()) {
            io.read(&exts[i], sizeof(exts[i]));
        }
        if (seq_id != -1 && n_seq_id != 1) {
            throw std::runtime_error("SJ-KVaRN cache: invalid seq_id-agnostic kv cell");
        }
        if (n_seq_id > n_seq_max) {
            throw std::runtime_error("SJ-KVaRN cache: invalid seq_id count in state");
        }
        seqs[i].resize(n_seq_id);
        for (uint32_t j = 0; j < n_seq_id; ++j) {
            io.read(&seqs[i][j], sizeof(llama_seq_id));
            if (seqs[i][j] < 0 || (uint32_t) seqs[i][j] >= n_seq_max) {
                throw std::runtime_error("SJ-KVaRN cache: invalid seq_id " + std::to_string(seqs[i][j]) + " in state");
            }
        }
    }

    uint32_t magic = 0, version = 0;
    io.read(&magic, sizeof(magic));
    if (magic != LLAMA_SJ_KVARN_STATE_MAGIC) {
        throw std::runtime_error("SJ-KVaRN cache: the state was not saved from an SJ-KVaRN cache (-ctk/-ctv sjkvarnN); "
                "restore it into a context with the cache types it was saved with");
    }
    io.read(&version, sizeof(version));
    if (version != LLAMA_SJ_KVARN_STATE_VERSION && version != 1) {
        throw std::runtime_error("SJ-KVaRN cache: state format version " + std::to_string(version) +
                " is not supported (this build reads version " + std::to_string(LLAMA_SJ_KVARN_STATE_VERSION) + ")");
    }

    std::vector<sj_kvarn_state_field> lf;
    for (const auto & layer : layers) {
        const std::string p = "layer" + std::to_string(layer.il) + ".";
        lf.push_back({ p + "il",        layer.il });
        lf.push_back({ p + "tier",      layer.sj_kvarn_tier });
        lf.push_back({ p + "bits_k",    layer.sj_kvarn_bits_k });
        lf.push_back({ p + "bits_v",    layer.sj_kvarn_bits_v });
        lf.push_back({ p + "body_type", layer.sj_kvarn_body_type });
        lf.push_back({ p + "rec_bytes", (int64_t) layer.sj_kvarn_rec_bytes });
        lf.push_back({ p + "n_head_kv", hparams.n_head_kv(layer.il) });
        lf.push_back({ p + "k_row",     (int64_t) layer.k->nb[1] });
        lf.push_back({ p + "v_row",     (int64_t) layer.v->nb[1] });
    }
    if (!sj_wush.empty()) { // EXPERIMENTAL WUSH-KV: the stored rows live in the transform's basis
        lf.push_back({ "wush_layers", (int64_t) sj_wush.size() });
        lf.push_back({ "wush_hash",   (int64_t) sj_wush_hash });
    }
    if (sj_kvarn_kunrot_on) { // INKKV candidate A: K rows in the un-rotated basis; absent = rotated (older states)
        lf.push_back({ "k_domain_unrotated", 1 });
    }
    if (sj_kvarn_hkv_local) { // LLAMA_TSPLIT_SJKV_HEADS: F16 sink rows are stored per device (head slice per row)
        lf.push_back({ "tsplit_sjkv_heads_local", (int64_t) sj_kvarn_hkv_local });
        if (sj_kvarn_mixed_split) {
            for (const auto & layer : layers) {
                lf.push_back({ "l" + std::to_string(layer.il) + "_tsplit_hkv_local", (int64_t) layer.sj_kvarn_hkv_local });
            }
        }
    }
    const auto cfg = sj_kvarn_state_cfg(sj_kvarn, layers[0].k->type, layers[0].v->type, sj_kvarn_fused_rot_on, sj_kvarn_seal_iters,
            sj_kvarn_rec_bytes, sj_kvarn_n_layers_edge, lf);

    uint32_t n_cfg = 0;
    io.read(&n_cfg, sizeof(n_cfg));
    if (n_cfg > 1u << 20) {
        throw std::runtime_error("SJ-KVaRN cache: corrupt state header");
    }
    std::vector<int64_t> saved(n_cfg);
    for (auto & v : saved) {
        io.read(&v, sizeof(v));
    }
    if (n_cfg != cfg.size() && (n_cfg == cfg.size() + 1 || n_cfg + 1 == cfg.size() || n_cfg == cfg.size() + 2 || n_cfg + 2 == cfg.size())) {
        // 1-2 fields apart: K basis (LLAMA_INKKV_KUNROT), uniform KV head-split (LLAMA_TSPLIT_SJKV_HEADS),
        // or sealer iteration count (LLAMA_SJ_KVARN_SEAL_ITERS; legacy 16-pass states omit seal_iters_tag + seal_iters)
        const char * split_flag = sj_kvarn.draft ? "LLAMA_TSPLIT_MTP_SJKV_HEADS" : "LLAMA_TSPLIT_SJKV_HEADS";
        throw std::runtime_error(std::string("SJ-KVaRN cache: state was saved with a different K basis, head-split layout, or sealer iteration count "
                "(LLAMA_INKKV_KUNROT ") + (sj_kvarn_kunrot_on ? "on" : "off") +
                ", " + split_flag + " " + (sj_kvarn_hkv_local ? "on" : "off") +
                ", LLAMA_SJ_KVARN_SEAL_ITERS " + std::to_string(sj_kvarn_seal_iters) + " here; " + std::to_string(n_cfg) +
                " config fields in the state, " + std::to_string(cfg.size()) + " in this cache)");
    }
    if (n_cfg != cfg.size()) {
        throw std::runtime_error("SJ-KVaRN cache: state was saved from a cache with a different layer layout (" +
                std::to_string(n_cfg) + " config fields, this cache has " + std::to_string(cfg.size()) + ")");
    }
    for (size_t i = 0; i < cfg.size(); ++i) {
        if (saved[i] != cfg[i].value) {
            std::string msg = "SJ-KVaRN cache: state was saved with a different SJ-KVaRN configuration: " + cfg[i].name +
                    " = " + std::to_string(saved[i]) + " in the state, " + std::to_string(cfg[i].value) + " in this cache";
            if (cfg[i].name == "body_type" || cfg[i].name == "edge_body_type") {
                msg += std::string(" (") + sj_kvarn_body_name(saved[i]) + " vs " + sj_kvarn_body_name(cfg[i].value) + ")";
            } else if (cfg[i].name.rfind("staging_type", 0) == 0) {
                msg += std::string(" (") + (saved[i] >= 0 && saved[i] < GGML_TYPE_COUNT ? ggml_type_name((ggml_type) saved[i]) : "?") +
                        " vs " + ggml_type_name((ggml_type) cfg[i].value) + ")";
            }
            throw std::runtime_error(msg);
        }
    }

    uint32_t n_info = 0;
    io.read(&n_info, sizeof(n_info));
    if (n_info > 64) {
        throw std::runtime_error("SJ-KVaRN cache: corrupt state header");
    }
    std::vector<int64_t> info(n_info);
    for (auto & v : info) {
        io.read(&v, sizeof(v));
    }

    uint32_t st[5];
    io.read(st, (version >= 2 ? 5 : 4)*sizeof(uint32_t));
    const uint32_t S = sj_kvarn.sink, G = sj_kvarn.group;
    const uint32_t B = st[0], B_prev = st[1], sj_N = st[2];
    const bool draining = st[3] != 0;
    const uint32_t R = version >= 2 ? st[4] : B; // first saved ring position
    if (B < S || (B - S) % G != 0 || (B > S && B > n) || B_prev < S || B_prev > B || (B_prev - S) % G != 0 || sj_N > cells.size() || st[3] > 1 ||
            R > B || (R < B && (R < S || (R - S) % G != 0))) {
        throw std::runtime_error("SJ-KVaRN cache: corrupt state (sealed end " + std::to_string(B) + ", " + std::to_string(n) + " cells)");
    }
    // ring rows of [R, R_keep) do not fit this cache's ring (smaller n_ubatch): read and drop them
    uint32_t R_keep = R;
    if (R < B && n - R > sj_kvarn_cap) {
        R_keep = std::min(B, S + G*((n - sj_kvarn_cap - S + G - 1)/G));
    }
    const uint32_t n_rec = (B - S)/G;
    if (ggml_sj_kvarn::seal_keep::state_restore_blocked_by_env(n_rec)) {
        throw std::runtime_error("SJ-KVaRN cache: restoring " + std::to_string(n_rec) +
                " sealed group(s) is not supported under phase-1 SEALTOP5 EMU with positive LLAMA_SJKVARN_SEAL_KEEP_PCT "
                "(side-buffer masks and TQ6 payloads are not serialized)");
    }
    if (n_rec > sj_kvarn_n_groups_seq) {
        throw std::runtime_error("SJ-KVaRN cache: state holds " + std::to_string(n_rec) + " sealed groups per head, this cache holds " +
                std::to_string(sj_kvarn_n_groups_seq) + " per sequence (context too small)");
    }
    if (n > B && n - B > sj_kvarn_cap) {
        throw std::runtime_error("SJ-KVaRN cache: state holds " + std::to_string(n - B) + " exact tail rows, this cache's ring holds " +
                std::to_string(sj_kvarn_cap) + " (smaller n_ubatch?)");
    }

    check_free();
    tree1seq_async_sync();

    // everything is validated: replace the cache contents
    if (seq_id == -1) {
        clear(true);
    } else {
        seq_rm(seq_id, -1, -1);
        if (cells.get_used() != 0) {
            throw std::runtime_error("SJ-KVaRN cache: cannot restore a sequence while other sequences hold cells");
        }
    }

    try {
        for (uint32_t i = 0; i < n; ++i) {
            cells.pos_set(i, poss[i]);
            if (has_cell_ext()) {
                cells.ext_set(i, exts[i]);
            }
            if (seq_id == -1) {
                for (const auto s : seqs[i]) {
                    cells.seq_add(i, s);
                }
            } else {
                cells.seq_add(i, seq_id);
            }
        }
        v_heads[strm] = n;
        // R4-H5 + H1-R5 + H1-R6: Plan exact restore residency (preserving peer streams, zero speculative overshoot)
        // BEFORE allocating paged records or reading checkpoint body so over-ceiling checkpoints cleanly transition
        // to Stage 3 host-backed storage while under-ceiling restores succeed in Stage 1 even under host RAM veto!
        if (n_rec > 0 && kv_tier.active() && !kv_tier_prepare_restore(n_rec)) {
            throw std::runtime_error("KV-tier: cannot prepare Stage 1/3 backing for " + std::to_string(n_rec) + " restored records");
        }
        if (sj_kvarn_paged && !sj_kvarn_alloc_groups(strm, 0, n_rec)) {
            throw std::runtime_error("SJ-KVaRN cache: the shared record pool has no room for " + std::to_string(n_rec) + " sealed groups");
        }

        const uint32_t n_sink = std::min(S, n);
        if (sj_lazy_on() && !sj_lazy_ensure_stream(strm)) {
            throw std::runtime_error("SJ-KVaRN cache: out of VRAM mapping lazy staging stream for state restore");
        }
        for (const auto & layer : layers) {
            ggml_tensor * tk = layer.k;
            ggml_tensor * tv = layer.v;
            const size_t rk = tk->nb[1], rv = tv->nb[1];
            const size_t ok = (size_t) strm*tk->nb[2], ov = (size_t) strm*tv->nb[2]; // the stream's block
            io.read_tensor(tk, ok, (size_t) n_sink*rk);
            io.read_tensor(tv, ov, (size_t) n_sink*rv);
            if (sj_kvarn.sink_type == GGML_TYPE_F16) {
                io.read_tensor(tk, ok + (size_t) (S + sj_kvarn_cap)*rk, sj_kvarn_sink_io_bytes(n_sink, tk, layer.sj_kvarn_hkv_local));
                io.read_tensor(tv, ov + (size_t) (S + sj_kvarn_cap)*rv, sj_kvarn_sink_io_bytes(n_sink, tv, layer.sj_kvarn_hkv_local));
            }
            for (int is_v = 0; is_v < 2; ++is_v) {
                ggml_tensor * t = is_v ? tv : tk;
                const size_t r = is_v ? rv : rk;
                const size_t o = is_v ? ov : ok;
                if (R_keep > R) {
                    std::vector<uint8_t> skip((size_t) (R_keep - std::max(R, S))*r);
                    io.read(skip.data(), skip.size());
                }
                for (uint32_t p = std::max(R_keep, S); p < n;) {
                    const uint32_t row = sj_kvarn_ring_row(p);
                    const uint32_t m   = std::min(n - p, S + sj_kvarn_cap - row);
                    io.read_tensor(t, o + (size_t) row*r, (size_t) m*r);
                    p += m;
                }
            }
            const size_t rec_stride = (size_t) hparams.n_head_kv(layer.il)*layer.sj_kvarn_rec_bytes;
            if (!sj_kvarn_paged) {
                if (n_rec > 0 && is_elastic_buf(layer.body->buffer)) {
                    elastic_require(sj_kvarn.sink + n_rec*sj_kvarn.group); // fork (SURGE-cache): pages for the records read
                }
                if (n_rec > 0 && kv_tier.active() && !kv_tier_require_groups(n_rec)) {
                    throw std::runtime_error("KV-tier: out of VRAM mapping records for state restore");
                }
                if (n_rec > 0) {
                    io.read_tensor(layer.body, 0, (size_t) n_rec*rec_stride);
                }
            } else {
                // Coalesce contiguous physical record IDs into a single io.read_tensor() call so
                // paged checkpoint restore does not issue tens of thousands of per-record CUDA syncs.
                for (uint32_t g = 0; g < n_rec; ) {
                    const int32_t base_r = sj_kvarn_st[strm].table[g];
                    uint32_t run = 1;
                    while (g + run < n_rec && sj_kvarn_st[strm].table[g + run] == base_r + (int32_t) run) {
                        ++run;
                    }
                    io.read_tensor(layer.body, (size_t) base_r * rec_stride, (size_t) run * rec_stride);
                    g += run;
                }
            }
        }
    } catch (...) {
        io.discard();
        if (seq_id == -1) {
            clear(true);
        } else {
            seq_rm(seq_id, -1, -1);
        }
        throw;
    }

    auto & sst = sj_kvarn_st[strm];
    sst.B         = B;
    sst.B_prev    = B_prev;
    sst.B_pending = B;
    sst.N         = std::max(sj_N, n);
    sst.ring_lo   = std::max(R_keep, S); // only the ring rows of [R_keep, n) were restored
    sst.row_hi    = n;
    sst.life      = sj_kvarn_new_life();
    sst.draining  = draining;

    LLAMA_LOG_DEBUG("%s: restored %u cells, sealed end %u (%u groups), tail %u rows\n", __func__, n, B, n_rec, n - std::min(n, B));

    return n;
}

//
// [#240] SJ-KVaRN exact checkpoint section. A prompt checkpoint of a hybrid model holds the recurrent state at n; the
// attention cache stays live in the slot and is cut back to n. Without this section an SJ-KVaRN cut can only resume
// where a cold prefill's sealed state is known (the restore grid, llama_sj_kvarn_prefill_cut()). With it, the
// checkpoint also stores the seal state at n and the staging (ring) rows of [B, n), so a restore puts the attention
// cache back exactly as it was at n: B and the drain flag as saved, the records of groups at or above B dropped (they
// re-seal later from the same rows), the ring rows rewritten (they may have been overwritten by a long answer). The
// records below B are taken from the live cache, which must still hold them (sealed end >= B; checked here and by
// the server through llama_sj_kvarn_ckpt_sealed_end()).
//   u32 magic "SJCK", u32 version 1, u32 n, B, B_prev, B_pending, draining, n_layers, per layer u64 k_row, v_row,
//   per layer: K rows [max(B, sink), n), V rows [max(B, sink), n) (ring order),
//   trailer: u32 B, u32 n, u32 magic "SJCE"
// version 2 ([SJLAZY], LLAMA_STATE_SEQ_FLAGS_SJ_LAZY): u64 life of the stream behind n_layers, and no rows: they are still
// in the ring, or sj_rows_put() brings them back before the section is read
// versions 3 and 4 (LLAMA_LSA_CKPT_KEEP): versions 1 and 2 with u64 lsa_id in front of the row sizes
// With LSA block means and a checkpoint inside a block a part of its own stands in front of the section, with the rows
// from the start of that block on out of the carry ring, from which its mean is computed when the block is full:
//   u32 magic "SJLC", u32 n_parts, u32 first cell, u32 n, per part u64 layer, k_row, v_row, per part: K rows, V rows
//
size_t llama_kv_cache::get_sj_kvarn_open_bytes(llama_seq_id seq_id, uint32_t n_new) const {
    if (seq_id < 0 || (size_t) seq_id >= seq_to_stream.size()) {
        return 0;
    }
    const uint32_t strm = seq_to_stream[seq_id];
    const uint32_t pos0 = v_cells[strm].used_max_p1();
    uint32_t B = 0;
    bool     draining = false;
    sj_kvarn_step_seal(sj_kvarn_st[strm].B, sj_kvarn_st[strm].draining, pos0, n_new, B, draining); // as apply_ubatch will
    size_t row = 0;
    for (const auto & layer : layers) {
        row += layer.k->nb[1] + layer.v->nb[1];
    }
    return row*std::min(pos0 + n_new - std::min(pos0 + n_new, std::max(B, sj_kvarn.sink)), sj_kvarn_cap);
}

static constexpr uint32_t SJ_ROWS_SPARE = 64; // rows a draft may write past the last counted cell

uint64_t llama_kv_cache::lsa_new_id() {
    static const uint64_t run = (uint64_t) std::random_device{}() << 32;
    return run ^ sj_kvarn_new_life();
}

uint64_t llama_kv_cache::sj_kvarn_new_life() {
    static std::atomic<uint64_t> n{0};
    return ++n;
}

bool llama_kv_cache::sj_rows_open(llama_seq_id seq_id, uint64_t & life, int32_t & lo, int32_t & hi) const {
    if (!sj_kvarn.enabled() || seq_id < 0 || (size_t) seq_id >= seq_to_stream.size()) {
        return false;
    }
    const uint32_t strm = seq_to_stream[seq_id];
    if (resolve_pending_copy_src(strm) != strm) {
        return false; // a deferred stream copy: the rows are still in the other stream
    }
    const auto & st = sj_kvarn_st[strm];
    life = st.life;
    lo   = (int32_t) std::max(st.B, sj_kvarn.sink);
    hi   = (int32_t) std::max(v_cells[strm].used_max_p1(), (uint32_t) lo);
    return hi == lo || sj_rows_left(seq_id, life, lo) >= 0;
}

int32_t llama_kv_cache::sj_rows_left(llama_seq_id seq_id, uint64_t life, int32_t lo) const {
    if (!sj_kvarn.enabled() || seq_id < 0 || (size_t) seq_id >= seq_to_stream.size()) {
        return -1;
    }
    const auto & st = sj_kvarn_st[seq_to_stream[seq_id]];
    if (st.life != life || lo < (int32_t) std::max(st.ring_lo, sj_kvarn.sink)) {
        return -1;
    }
    // draft rows are written past the end of the sequence before the cache counts them
    return (int32_t) std::clamp<int64_t>((int64_t) lo + sj_kvarn_cap - st.row_hi - SJ_ROWS_SPARE, -1, INT32_MAX);
}

void llama_kv_cache::sj_rows_copy(uint32_t strm, uint32_t from, uint32_t to, uint32_t a, uint32_t b, uint8_t * buf, bool put) const {
    for (const auto & layer : layers) {
        for (int is_v = 0; is_v < 2; ++is_v) {
            ggml_tensor * t = is_v ? layer.v : layer.k;
            const size_t r = t->nb[1], o = (size_t) strm*t->nb[2];
            for (uint32_t p = a; p < b;) {
                const uint32_t row = sj_kvarn_ring_row(p);
                const uint32_t m   = std::min(b - p, sj_kvarn.sink + sj_kvarn_cap - row);
                if (put) {
                    ggml_backend_tensor_set(t, buf + (size_t) (p - from)*r, o + (size_t) row*r, (size_t) m*r);
                } else {
                    ggml_backend_tensor_get(t, buf + (size_t) (p - from)*r, o + (size_t) row*r, (size_t) m*r);
                }
                p += m;
            }
            buf += (size_t) (to - from)*r;
        }
    }
}

size_t llama_kv_cache::sj_rows_get(llama_seq_id seq_id, uint64_t life, int32_t from, int32_t to, uint8_t * dst, size_t size) const {
    if (from >= to || sj_rows_left(seq_id, life, from) < 0) {
        return 0;
    }
    const uint32_t strm = seq_to_stream[seq_id];
    if (to > (int32_t) sj_kvarn_st[strm].row_hi || resolve_pending_copy_src(strm) != strm) {
        return 0;
    }
    size_t need = 0;
    for (const auto & layer : layers) {
        need += (size_t) (to - from)*(layer.k->nb[1] + layer.v->nb[1]);
    }
    if (dst != nullptr) {
        if (size < need) {
            return 0;
        }
        llama_hydra_read_dev_guard hydra_read_guard(llama_hydra_active(model) ? seq_id : -1);
        tree1seq_async_sync();
        sj_rows_copy(strm, from, to, from, to, dst, /*put =*/ false);
    }
    return need;
}

bool llama_kv_cache::sj_rows_put(llama_seq_id seq_id, uint64_t life, int32_t lo, int32_t hi, int32_t next, const llama_sj_kvarn_rows * rows, size_t n_rows) {
    if (!sj_kvarn.enabled() || seq_id < 0 || (size_t) seq_id >= seq_to_stream.size() || lo < (int32_t) sj_kvarn.sink ||
            hi - lo > (int32_t) sj_kvarn_cap || next < lo || next > hi || (next < hi && sj_rows_left(seq_id, life, next) < 0)) {
        return false;
    }
    int32_t end = lo;
    for (size_t i = 0; i < n_rows; ++i) {
        end = rows[i].from <= end ? std::max(end, rows[i].to) : end;
    }
    const uint32_t strm = seq_to_stream[seq_id];
    if (end < next || resolve_pending_copy_src(strm) != strm || (sj_lazy_on() && !sj_lazy_ensure_stream(strm))) {
        return false;
    }
    tree1seq_async_sync();
    end = lo;
    for (size_t i = 0; i < n_rows && end < next; ++i) {
        const int32_t b = std::min(next, rows[i].to);
        if (b > end) {
            sj_rows_copy(strm, rows[i].from, rows[i].to, end, b, const_cast<uint8_t *>(rows[i].data), /*put =*/ true);
            end = b;
        }
    }
    auto & st = sj_kvarn_st[strm];
    st.put_life = life;
    st.put_lo   = lo;
    st.put_hi   = hi;
    return true;
}

void llama_kv_cache::state_write_sj_ckpt(llama_io_write_i & io, llama_seq_id seq_id, bool lazy, uint32_t back) const {
    GGML_ASSERT(sj_kvarn.enabled());
    if (seq_id < 0 || (size_t) seq_id >= seq_to_stream.size()) {
        throw std::runtime_error("SJ-KVaRN exact checkpoint: needs one sequence");
    }
    llama_hydra_read_dev_guard hydra_read_guard(llama_hydra_active(model) ? seq_id : -1);
    const uint32_t strm = seq_to_stream[seq_id];
    const auto & st = sj_kvarn_st[strm];
    const auto & cells = v_cells[strm];
    const uint32_t n = cells.used_max_p1() - std::min(back, cells.used_max_p1());
    const uint32_t S = sj_kvarn.sink;
    if (st.B > S && st.B > n) {
        throw std::runtime_error("SJ-KVaRN exact checkpoint: sealed end lies beyond the sequence");
    }
    const uint32_t lo = std::max(st.B, S);
    if (n > lo && (n - lo > sj_kvarn_cap || lo < std::max(st.ring_lo, S))) {
        throw std::runtime_error("SJ-KVaRN exact checkpoint: the ring no longer holds the open rows");
    }
    const bool lsa = lsa_ckpt_keep_on();
    if (lsa && io.tensors_inline()) {
        tree1seq_async_sync();
        lsa_carry_write(io, seq_id, n);
    }
    const uint32_t hdr[8] = { LLAMA_SJ_KVARN_CKPT_MAGIC, (lazy ? 2u : 1u) + (lsa ? 2u : 0u), n, st.B, st.B_prev, st.B_pending, st.draining ? 1u : 0u, (uint32_t) layers.size() };
    io.write(hdr, sizeof(hdr));
    if (lazy) {
        io.write(&st.life, sizeof(st.life));
    }
    if (lsa) {
        if (std::none_of(st.lsa_ckpts.begin(), st.lsa_ckpts.end(), [&](const auto & c) { return c.n == n && c.lsa_id == st.lsa_id; })) {
            if (st.lsa_ckpts.size() >= 1024) {
                st.lsa_ckpts.erase(st.lsa_ckpts.begin());
                st.lsa_id = lsa_new_id(); // a cut that would have dropped only this record has to change the id, too
            }
            st.lsa_ckpts.push_back({ st.lsa_id, n });
        }
        io.write(&st.lsa_id, sizeof(st.lsa_id));
    }
    for (const auto & layer : layers) {
        const uint64_t rows[2] = { (uint64_t) layer.k->nb[1], (uint64_t) layer.v->nb[1] };
        io.write(rows, sizeof(rows));
    }
    tree1seq_async_sync();
    const uint32_t data_strm = resolve_pending_copy_src(strm);
    for (const auto & layer : layers) {
        for (int is_v = 0; is_v < 2 && !lazy; ++is_v) {
            ggml_tensor * t = is_v ? layer.v : layer.k;
            const size_t r = t->nb[1], o = (size_t) data_strm*t->nb[2];
            for (uint32_t p = lo; p < n;) {
                const uint32_t row = sj_kvarn_ring_row(p);
                const uint32_t m   = std::min(n - p, S + sj_kvarn_cap - row);
                io.write_tensor(t, o + (size_t) row*r, (size_t) m*r);
                p += m;
            }
        }
    }
    const uint32_t trl[3] = { st.B, n, LLAMA_SJ_KVARN_CKPT_END_MAGIC };
    io.write(trl, sizeof(trl));
}

void llama_kv_cache::state_read_sj_ckpt(llama_io_read_i & io, llama_seq_id seq_id) {
    GGML_ASSERT(sj_kvarn.enabled());
    if (seq_id < 0 || (size_t) seq_id >= seq_to_stream.size()) {
        throw std::runtime_error("SJ-KVaRN exact checkpoint: needs one sequence");
    }
    const uint32_t strm = seq_to_stream[seq_id];
    auto & st = sj_kvarn_st[strm];
    // LLAMA_LSA_CKPT_KEEP: a restore that ends early leaves no index behind
    struct lsa_guard {
        const llama_kv_cache * kv;
        int32_t strm;
        ~lsa_guard() {
            if (kv != nullptr) {
                kv->lsa_idx_invalidate("state_read_sj_ckpt", strm);
            }
        }
    } guard = { lsa_ckpt_keep_on() ? this : nullptr, llama_lsa_stream_of(seq_id) };
    uint32_t hdr[8];
    io.read(hdr, 2*sizeof(hdr[0]));
    lsa_carry carry;
    if (hdr[0] == LLAMA_SJ_KVARN_CKPT_CARRY_MAGIC) {
        lsa_carry_read(io, hdr[1], carry);
        io.read(hdr, 2*sizeof(hdr[0]));
    }
    io.read(hdr + 2, 6*sizeof(hdr[0]));
    const uint32_t n = hdr[2], B = hdr[3], B_prev = hdr[4], B_pending = hdr[5], n_layers = hdr[7];
    const uint32_t S = sj_kvarn.sink, G = sj_kvarn.group;
    if (hdr[0] != LLAMA_SJ_KVARN_CKPT_MAGIC || hdr[1] < 1u || hdr[1] > 4u) {
        throw std::runtime_error("SJ-KVaRN exact checkpoint: unknown section format");
    }
    const bool lazy = hdr[1] == 2u || hdr[1] == 4u; // [SJLAZY] the rows are still in the ring
    uint64_t life = 0;
    if (lazy) {
        io.read(&life, sizeof(life));
    }
    uint64_t lsa_id = 0;
    if (hdr[1] >= 3u) {
        io.read(&lsa_id, sizeof(lsa_id));
    }
    const bool lsa_same = hdr[1] >= 3u && std::any_of(st.lsa_ckpts.begin(), st.lsa_ckpts.end(), [&](const auto & c) {
        return c.n == n && c.lsa_id == lsa_id;
    });
    if (n_layers != layers.size()) {
        throw std::runtime_error("SJ-KVaRN exact checkpoint: saved from a cache with a different layer count");
    }
    for (const auto & layer : layers) {
        uint64_t rows[2];
        io.read(rows, sizeof(rows));
        if (rows[0] != (uint64_t) layer.k->nb[1] || rows[1] != (uint64_t) layer.v->nb[1]) {
            throw std::runtime_error("SJ-KVaRN exact checkpoint: saved from a cache with a different row layout");
        }
    }
    const uint32_t lo = std::max(B, S);
    // fork: before the sink is full, both seal bounds stay at S even when n < S.
    if (B < S || (B - S) % G != 0 || (B > S && B > n) || B_prev > B || B_pending < B || B_pending > std::max(n, S) ||
            (n > lo && n - lo > sj_kvarn_cap)) {
        throw std::runtime_error("SJ-KVaRN exact checkpoint: corrupt section (sealed end " + std::to_string(B) + ", n " + std::to_string(n) + ")");
    }
    // the live cache supplies the records below B and the cells of [0, n)
    if (st.B_pending != st.B || st.B < B || v_cells[strm].used_max_p1() < n) {
        throw std::runtime_error("SJ-KVaRN exact checkpoint: the live cache no longer holds the sealed records below " +
                std::to_string(B) + " (sealed end " + std::to_string(st.B) + ", " + std::to_string(v_cells[strm].used_max_p1()) + " cells)");
    }
    const bool put = st.put_life == life && st.put_lo == lo && st.put_hi == n; // sj_rows_put() brought them back
    if (lazy && n > lo && !put && sj_rows_left(seq_id, life, lo) < 0) {
        throw std::runtime_error("SJ-KVaRN exact checkpoint: its rows are no longer in the ring");
    }
    tree1seq_async_sync();
    if (resolve_pending_copy_src(strm) != strm) {
        throw std::runtime_error("SJ-KVaRN exact checkpoint: pending deferred seq_cp on destination stream; call llama_memory_update first");
    }
    if (sj_lazy_on() && !sj_lazy_ensure_stream(strm)) {
        throw std::runtime_error("SJ-KVaRN exact checkpoint: out of VRAM mapping lazy staging stream");
    }
    for (const auto & layer : layers) {
        for (int is_v = 0; is_v < 2 && !lazy; ++is_v) {
            ggml_tensor * t = is_v ? layer.v : layer.k;
            const size_t r = t->nb[1], o = (size_t) strm*t->nb[2];
            for (uint32_t p = lo; p < n;) {
                const uint32_t row = sj_kvarn_ring_row(p);
                const uint32_t m   = std::min(n - p, S + sj_kvarn_cap - row);
                io.read_tensor(t, o + (size_t) row*r, (size_t) m*r);
                p += m;
            }
        }
    }
    uint32_t trl[3];
    io.read(trl, sizeof(trl));
    if (trl[0] != B || trl[1] != n || trl[2] != LLAMA_SJ_KVARN_CKPT_END_MAGIC) {
        io.discard();
        throw std::runtime_error("SJ-KVaRN exact checkpoint: corrupt section trailer");
    }
    if (sj_kvarn_paged) {
        sj_kvarn_release_groups(strm, (B - S)/G); // groups at or above B re-seal later from the restored rows
    }
    // the cells below n are as they were when the checkpoint was made, and so are their rows of the LSA index
    if (!guard.kv) {
        lsa_idx_invalidate("state_read_sj_ckpt", (int32_t) strm);
    } else if (lsa_idx_restored(seq_id, strm, n, lsa_same, carry)) {
        guard.kv = nullptr; // else the guard invalidates it
    }
    // ring rows still valid: [B, n) were just rewritten; below B the live rows of [ring_lo, B) survive unless one of
    // the rewritten rows held them (positions below n - cap)
    if (!lazy) {
        st.ring_lo = std::min(lo, std::max(st.ring_lo, n > sj_kvarn_cap ? n - sj_kvarn_cap : 0u));
        st.life    = sj_kvarn_new_life(); // rows that other checkpoints left here may lie outside [B, n)
    } else {
        // no cell above n is left: the highest row written so far decides what the ring holds, from here on n does
        st.ring_lo = std::max(st.ring_lo, std::max(st.row_hi + SJ_ROWS_SPARE, sj_kvarn_cap) - sj_kvarn_cap);
        st.ring_lo = put ? std::min(st.ring_lo, lo) : st.ring_lo;
    }
    st.row_hi   = n;
    st.put_life = 0;
    st.B        = B;
    st.B_prev   = B_prev;
    st.B_pending = B_pending;
    st.draining = hdr[6] != 0;
    st.N        = n;
    st.exact_at = n;
    LLAMA_LOG_DEBUG("%s: stream %u restored at %u: sealed end %u, %u open rows\n", __func__, strm, n, B, n - std::min(n, lo));
}

void llama_kv_cache::state_write_meta(llama_io_write_i & io, const cell_ranges_t & cr, llama_seq_id seq_id) const {
    const auto & cells = v_cells[cr.strm];

    for (const auto & range : cr.data) {
        for (uint32_t i = range.first; i < range.second; ++i) {
            std::vector<llama_seq_id> seq_ids;

            for (llama_seq_id cur = 0; cur < (int) n_seq_max; ++cur) {
                if (cur == seq_id || seq_id == -1) {
                    if (cells.seq_has(i, cur)) {
                        seq_ids.push_back(cur);
                    }
                }
            }

            const llama_pos pos     = cells.pos_get(i);
            const uint32_t n_seq_id = seq_ids.size();

            io.write(&pos,      sizeof(pos));
            io.write(&n_seq_id, sizeof(n_seq_id));

            if (has_cell_ext()) {
                const llama_kv_cell_ext ext = cells.ext_get(i);
                io.write(&ext, sizeof(ext));
            }

            for (const auto & seq_id : seq_ids) {
                io.write(&seq_id, sizeof(seq_id));
            }
        }
    }
}

void llama_kv_cache::state_write_data(llama_io_write_i & io, const cell_ranges_t & cr) const {
    tree1seq_async_sync();
    const auto & cells = v_cells[cr.strm];

    const uint32_t v_trans = this->v_trans ? 1 : 0;
    const uint32_t n_layer = layers.size();

    io.write(&v_trans, sizeof(v_trans));
    io.write(&n_layer, sizeof(n_layer));
    io.write(&n_rot_k, sizeof(n_rot_k));
    io.write(&n_rot_v, sizeof(n_rot_v));

    // If a deferred seq_cp() targets cr.strm and update() has not run yet, read from the live source stream.
    const uint32_t data_strm = resolve_pending_copy_src(cr.strm);

    // Iterate and write all the keys first, each row is a cell
    // Get whole range at a time
    for (const auto & layer : layers) {
        auto * k = layer.k_stream[data_strm];

        // Use actual tensor width (may be padded for turbo types: e.g. 576→640)
        const uint32_t n_embd_k_gqa = (uint32_t) k->ne[0];

        // Write key type
        const int32_t k_type_i = (int32_t) k->type;
        io.write(&k_type_i, sizeof(k_type_i));

        // Write row size of key
        const uint64_t k_size_row = ggml_row_size(k->type, n_embd_k_gqa);
        io.write(&k_size_row, sizeof(k_size_row));

        // Read each range of cells of k_size length and write out
        for (const auto & range : cr.data) {
            if (k->nb[1] == k_size_row) {
                const size_t range_size = range.second - range.first;
                const size_t buf_size = range_size * k_size_row;
                io.write_tensor(k, range.first * k_size_row, buf_size);
            } else {
                for (uint32_t c = range.first; c < range.second; ++c) {
                    io.write_tensor(k, (size_t) c * k->nb[1], k_size_row);
                }
            }
        }
    }

    if (!v_trans) {
        for (const auto & layer : layers) {
            auto * v = layer.v_stream[data_strm];
            if (!v) {
                continue;
            }

            // Use actual tensor width (may be padded for turbo types)
            const uint32_t n_embd_v_gqa = (uint32_t) v->ne[0];

            // Write value type
            const int32_t v_type_i = (int32_t) v->type;
            io.write(&v_type_i, sizeof(v_type_i));

            // Write row size of value
            const uint64_t v_size_row = ggml_row_size(v->type, n_embd_v_gqa);
            io.write(&v_size_row, sizeof(v_size_row));

            // Read each range of cells of v_size length and write out
            for (const auto & range : cr.data) {
                if (v->nb[1] == v_size_row) {
                    const size_t range_size = range.second - range.first;
                    const size_t buf_size = range_size * v_size_row;
                    io.write_tensor(v, range.first * v_size_row, buf_size);
                } else {
                    for (uint32_t c = range.first; c < range.second; ++c) {
                        io.write_tensor(v, (size_t) c * v->nb[1], v_size_row);
                    }
                }
            }
        }
    } else {
        // When v is transposed, we also need the element size and get the element ranges from each row
        const uint32_t kv_size = cells.size();

        for (const auto & layer : layers) {
            const uint32_t il = layer.il;

            const uint32_t n_embd_v_gqa = hparams.n_embd_v_gqa(il);

            auto * v = layer.v_stream[data_strm];
            if (!v) {
                continue;
            }

            // Write value type
            const int32_t v_type_i = (int32_t) v->type;
            io.write(&v_type_i, sizeof(v_type_i));

            // Write element size
            const uint32_t v_size_el = ggml_type_size(v->type);
            io.write(&v_size_el, sizeof(v_size_el));

            // Write GQA embedding size
            io.write(&n_embd_v_gqa, sizeof(n_embd_v_gqa));

            // For each row, we get the element values of each cell
            for (uint32_t j = 0; j < n_embd_v_gqa; ++j) {
                // Read each range of cells of v_size_el length and write out
                for (const auto & range : cr.data) {
                    const size_t range_size = range.second - range.first;
                    const size_t src_offset = (range.first + j * kv_size) * v_size_el;
                    const size_t buf_size = range_size * v_size_el;
                    io.write_tensor(v, src_offset, buf_size);
                }
            }
        }
    }
}

static thread_local llama_pos g_kv_state_read_pos_end = 0;

llama_pos llama_kv_state_read_pos_end() {
    return g_kv_state_read_pos_end;
}

llama_kv_state_read_pos_end_scope::llama_kv_state_read_pos_end_scope(llama_pos pos_end) : prev(g_kv_state_read_pos_end) {
    g_kv_state_read_pos_end = pos_end;
}

llama_kv_state_read_pos_end_scope::~llama_kv_state_read_pos_end_scope() {
    g_kv_state_read_pos_end = prev;
}

bool llama_kv_cache::state_read_meta(llama_io_read_i & io, uint32_t strm, uint32_t cell_count, slot_info & sinfo, llama_seq_id dest_seq_id, const slot_info * sinfo_in,
        const std::vector<uint32_t> * layout, uint32_t layout_head, std::vector<bool> * dropped, bool mirrored) {
    auto & cells = v_cells[strm];
    auto & head  = v_heads[strm];

    if (dest_seq_id != -1) {
        // single sequence
        const llama_pos pos_end = llama_kv_state_read_pos_end();
        const bool may_trim = pos_end > 0 && swa_type == LLAMA_SWA_TYPE_NONE &&
                sinfo_in == nullptr && layout == nullptr && dropped != nullptr && !mirrored;
        const size_t meta_min = sizeof(llama_pos) + sizeof(uint32_t) +
                (has_cell_ext() ? sizeof(llama_kv_cell_ext) : 0) + sizeof(llama_seq_id);
        if (cell_count > cells.size() && (!may_trim || io.n_left() / meta_min < cell_count)) {
            LLAMA_LOG_ERROR("%s: not enough cells in kv cache\n", __func__);
            return false;
        }

        seq_rm(dest_seq_id, -1, -1);

        llama_batch_allocr balloc(hparams.n_pos_per_embd());

        llama_ubatch ubatch = balloc.ubatch_reserve(cell_count, 1);

        ubatch.seq_id_unq[0] = dest_seq_id;

        // the ext as it was saved, to put back after apply_ubatch()
        std::vector<llama_kv_cell_ext> exts;
        if (has_cell_ext()) {
            exts.resize(cell_count);
        }

        for (uint32_t i = 0; i < cell_count; ++i) {
            llama_pos pos;
            uint32_t n_seq_id;

            io.read(&pos,      sizeof(pos));
            io.read(&n_seq_id, sizeof(n_seq_id));

            if (n_seq_id != 1) {
                LLAMA_LOG_ERROR("%s: invalid seq_id-agnostic kv cell\n", __func__);
                return false;
            }

            if (has_cell_ext()) {
                llama_kv_cell_ext ext;
                io.read(&ext, sizeof(ext));

                if (hparams.n_pos_per_embd() > 1) {
                    ubatch.pos[i + ubatch.n_tokens]   = ext.y;
                    ubatch.pos[i + ubatch.n_tokens*2] = ext.x;
                }

                // apply_ubatch() below restores ext.tok from the ubatch tokens
                ubatch.token[i] = ext.tok;

                exts[i] = ext;
            }

            // read the sequence id, but directly discard it - we will use dest_seq_id instead
            {
                llama_seq_id seq_id;
                io.read(&seq_id, sizeof(seq_id));
            }

            ubatch.pos[i]      = pos;
            ubatch.n_seq_id[i] = n_seq_id;
            ubatch.seq_id[i]   = &dest_seq_id;
        }

        // keep the n_keep cells *dropped does not mark, in order (ubatch and exts are rebuilt without the others)
        const auto compact_dropped = [&](uint32_t n_keep) {
            const llama_ubatch full = ubatch;
            const uint32_t n_pos = hparams.n_pos_per_embd();
            ubatch = balloc.ubatch_reserve(n_keep, 1);
            ubatch.seq_id_unq[0] = dest_seq_id;
            for (uint32_t i = 0, k = 0; i < cell_count; ++i) {
                if ((*dropped)[i]) {
                    continue;
                }
                for (uint32_t d = 0; d < n_pos; ++d) {
                    ubatch.pos[k + d*n_keep] = full.pos[i + d*cell_count];
                }
                ubatch.token[k]    = full.token[i];
                ubatch.n_seq_id[k] = 1;
                ubatch.seq_id[k]   = &dest_seq_id;
                if (!exts.empty()) {
                    exts[k] = exts[i];
                }
                ++k;
            }
            if (!exts.empty()) {
                exts.resize(n_keep);
            }
        };

        // [KVRESTORE] leave out the cells the sliding window masks (the rule state_write applies to a save without
        // KEEP_LAYOUT)
        const auto drop_masked = [&]() {
            if (dropped == nullptr || swa_type == LLAMA_SWA_TYPE_NONE) {
                return;
            }
            llama_pos pos_max = -1;
            for (uint32_t i = 0; i < cell_count; ++i) {
                pos_max = std::max(pos_max, ubatch.pos[i]);
            }
            dropped->assign(cell_count, false);
            uint32_t n_keep = 0;
            for (uint32_t i = 0; i < cell_count; ++i) {
                (*dropped)[i] = ubatch.pos[i] >= (llama_pos) n_swa_sink &&
                    llama_hparams::is_masked_swa(n_swa, swa_type, ubatch.pos[i], pos_max);
                n_keep += (*dropped)[i] ? 0 : 1;
            }
            if (n_keep == cell_count) {
                dropped->clear();
            } else {
                compact_dropped(n_keep);
                LLAMA_LOG_INFO("%s: %u of %u saved cells are outside the attention window and are not restored\n",
                        __func__, cell_count - n_keep, cell_count);
            }
        };

        if (sinfo_in) {
            // the other cache left the masked cells out (its saved layout did not fit): leave out the same ones here
            if (layout != nullptr && sinfo_in->n_stream() == 1 && sinfo_in->idxs[0].size() < cell_count) {
                drop_masked();
            }

            // this cache mirrors another one, so it takes that cache's restored layout rather
            // than searching for cells of its own
            if (sinfo_in->empty() || sinfo_in->n_stream() != 1 || sinfo_in->idxs[0].size() != ubatch.n_tokens) {
                LLAMA_LOG_ERROR("%s: mirrored slot layout holds %d cells, this cache restores %d\n", __func__,
                        sinfo_in->empty() ? 0 : (int) sinfo_in->idxs[0].size(), ubatch.n_tokens);
                return false;
            }

            sinfo = *sinfo_in;

            // the layout is addressed by cell index, so it only means the same thing in both
            // caches while their streams line up
            sinfo.s0 = strm;
            sinfo.s1 = strm;
            sinfo.strm[0] = strm;

            // seq_rm above freed exactly the cells this sequence held. the other cache's find_slot() may also have taken
            // cells the sliding window masks, which this cache still holds too: apply_ubatch() below purges them here as
            // it did there. anything else in the way is a cache that had already drifted, which this restore must not
            // paper over
            for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
                const uint32_t idx = sinfo.idxs[0][i];

                if (idx >= cells.size() || (!cells.is_empty(idx) && !cell_swa_reusable(cells, idx))) {
                    LLAMA_LOG_ERROR("%s: cell %u of the mirrored slot layout is not free\n", __func__, idx);
                    return false;
                }
            }
        } else {
            // [EVALFLAG] put the cells back at their saved indices when all of them are free in this stream
            bool use_layout = layout != nullptr && layout->size() == cell_count && layout_head <= cells.size();
            for (uint32_t i = 0; use_layout && i < cell_count; ++i) {
                const uint32_t idx = (*layout)[i];
                use_layout = idx < cells.size() && cells.is_empty(idx) && (i == 0 || idx > (*layout)[i - 1]);
            }

            if (use_layout) {
                sinfo = {};
                sinfo.s0 = strm;
                sinfo.s1 = strm;
                sinfo.resize(1);
                sinfo.strm[0] = strm;
                sinfo.idxs[0] = *layout;
            } else {
                if (layout != nullptr) {
                    LLAMA_LOG_WARN("%s: the saved cell layout does not fit this cache, the cells are placed anew\n", __func__);

                    // [KVRESTORE] the masked SWA cells a KEEP_LAYOUT save carries only matter at their saved indices.
                    // Placed anew they hold nothing the sequence attends again, and they may not fit: a ring shared
                    // by several sequences (MTP draft window, --kv-unified) lets one sequence fill the whole ring
                    // while the others are idle, and after another sequence wrote its window the restore of such
                    // a checkpoint needs more cells than are free. Drop them (state_read_data skips their rows).
                    drop_masked();
                }
                // [RADIX-PFX] llama_state_seq_set_data_upto: cells at or past the read end are not placed (their rows
                // are read and discarded). Only for a plain non-SWA single-sequence read that no other cache mirrors.
                if (may_trim && dropped->empty()) {
                    dropped->assign(cell_count, false);
                    uint32_t n_keep = 0;
                    for (uint32_t i = 0; i < cell_count; ++i) {
                        (*dropped)[i] = ubatch.pos[i] >= pos_end;
                        n_keep += (*dropped)[i] ? 0 : 1;
                    }
                    if (n_keep == cell_count || n_keep == 0) {
                        dropped->clear(); // nothing past the end, or nothing before it: the whole state as before
                    } else {
                        compact_dropped(n_keep);
                        LLAMA_LOG_DEBUG("%s: %u of %u saved cells are at or past the read end %d and are not restored\n",
                                __func__, cell_count - n_keep, cell_count, (int) pos_end);
                    }
                }
                // fork (WIN0LOAN): the draft window may have moved since the save. Refit it with this sequence back,
                // then drop the saved cells it masks (the KVRESTORE rule above): they hold nothing the drafter attends
                // again, and with a smaller window than at the save they need not fit the cells
                if (dwin_on() && !mirrored && dropped != nullptr && dropped->empty() && ubatch.n_tokens > 0) {
                    llama_pos pos_max = -1;
                    for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
                        pos_max = std::max(pos_max, ubatch.pos[i]);
                    }
                    std::vector<uint32_t> n_new(n_seq_max, 0);
                    if (dest_seq_id >= 0 && (uint32_t) dest_seq_id < n_seq_max) {
                        n_new[dest_seq_id] = (uint32_t) (pos_max + 1);
                    }
                    dwin_apply(n_new, "state read");
                    const uint32_t n_cur = ubatch.n_tokens;
                    dropped->assign(n_cur, false);
                    uint32_t n_keep = 0;
                    for (uint32_t i = 0; i < n_cur; ++i) {
                        (*dropped)[i] = ubatch.pos[i] >= (llama_pos) n_swa_sink &&
                            llama_hparams::is_masked_swa(n_swa, swa_type, ubatch.pos[i], pos_max);
                        n_keep += (*dropped)[i] ? 0 : 1;
                    }
                    if (n_keep == n_cur) {
                        dropped->clear();
                    } else {
                        compact_dropped(n_keep);
                        LLAMA_LOG_INFO("%s: [DLOAN] %u of %u saved draft cells are outside the draft window %u and are not restored\n",
                                __func__, n_cur - n_keep, n_cur, n_swa);
                    }
                }
                if (ubatch.n_tokens > cells.size()) {
                    LLAMA_LOG_ERROR("%s: not enough cells in kv cache\n", __func__);
                    return false;
                }
                sinfo = find_slot(ubatch, false);
            }
            if (sinfo.empty()) {
                LLAMA_LOG_ERROR("%s: failed to find %d available cells in kv cache\n", __func__,  ubatch.n_tokens);
                return false;
            }
        }

        // Preflight VMM mappings before mutating cell metadata so OOM leaves cache state untouched.
        if (!vmm_preflight_sinfo(sinfo)) {
            return false;
        }

        // note: apply_ubatch() rebuilds llama_kv_cell_ext from the ubatch
        //       only ext.tok and the M-RoPE 2D position round-trip through it
        //       see: https://github.com/ggml-org/llama.cpp/pull/16825#issuecomment-3460868350
        apply_ubatch(sinfo, ubatch);

        // apply_ubatch() takes the 2D position from the ubatch, and that ubatch is built with this
        // cache's own n_pos_per_embd. a cache that does not use M-RoPE itself but mirrors one that
        // does (the qwen4exp QSA indexer) would drop x and y. put the saved ext back instead, which
        // is what the whole-context path below already does.
        for (uint32_t i = 0; i < (uint32_t) exts.size(); ++i) {
            cells.ext_set(sinfo.idxs[0][i], exts[i]);
        }

        if (layout != nullptr && layout_head <= cells.size() && sinfo.idxs[0] == *layout) {
            head = layout_head;
        }

        LLAMA_LOG_DEBUG("%s: cell_count = %d, dest_seq_id = %d\n", __func__, cell_count, dest_seq_id);

        // DEBUG CHECK: verify that all cells were allocated and have correct seq_id and pos values
        GGML_ASSERT(sinfo.n_stream() == 1);
        GGML_ASSERT(sinfo.idxs[0].size() == ubatch.n_tokens);
        for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
            const uint32_t idx = sinfo.idxs[0][i];
            GGML_ASSERT(cells.pos_get(idx) == ubatch.pos[i]);
            GGML_ASSERT(cells.seq_has(idx, dest_seq_id));
        }
    } else {
        // whole KV cache restore

        if (cell_count > cells.size()) {
            LLAMA_LOG_ERROR("%s: not enough cells in kv cache\n", __func__);
            return false;
        }

        // the cells go in from 0, so a mirrored cache lands on the same ones as long as it
        // restores the same count. the layout itself carries no more information here
        if (sinfo_in && (sinfo_in->empty() || sinfo_in->n_stream() != 1 || sinfo_in->idxs[0].size() != cell_count)) {
            LLAMA_LOG_ERROR("%s: mirrored slot layout holds %d cells, this cache restores %d\n", __func__,
                    sinfo_in->empty() ? 0 : (int) sinfo_in->idxs[0].size(), cell_count);
            return false;
        }

        if (layout) {
            if (layout->size() != cell_count || layout_head > cells.size()) { return false; }
            for (uint32_t i = 0; i < cell_count; ++i) {
                if ((*layout)[i] >= cells.size() || (i > 0 && (*layout)[i] <= (*layout)[i - 1])) { return false; }
            }
        }
        for (uint32_t i = 0; i < cell_count; ++i) {
            const uint32_t idx = layout ? (*layout)[i] : i;
            llama_pos pos;
            uint32_t  n_seq_id;

            io.read(&pos,      sizeof(pos));
            io.read(&n_seq_id, sizeof(n_seq_id));

            cells.pos_set(idx, pos);

            if (has_cell_ext()) {
                llama_kv_cell_ext ext;
                io.read(&ext, sizeof(ext));
                cells.ext_set(idx, ext);
            }

            for (uint32_t j = 0; j < n_seq_id; ++j) {
                llama_seq_id seq_id;
                io.read(&seq_id, sizeof(seq_id));

                if (seq_id < 0 || (uint32_t) seq_id >= n_seq_max) {
                    LLAMA_LOG_ERROR("%s: invalid seq_id, %d is out of range [0, %u)\n", __func__, seq_id, n_seq_max);
                    return false;
                }

                cells.seq_add(idx, seq_id);
            }
        }

        // Preserve saved slot order when present, otherwise use contiguous slots
        sinfo.s0 = strm;
        sinfo.s1 = strm;
        sinfo.resize(1);
        sinfo.strm[0] = strm;
        sinfo.idxs[0].resize(cell_count);
        for (uint32_t i = 0; i < cell_count; ++i) {
            sinfo.idxs[0][i] = layout ? (*layout)[i] : i;
        }

        head = layout ? layout_head : 0;
    }

    return true;
}

std::vector<const ggml_tensor *> llama_kv_cache::lsa_k_tensors() const {
    std::vector<const ggml_tensor *> ks;
    ks.reserve(layers.size());
    for (const auto & l : layers) {
        if (l.k) {
            ks.push_back(l.k);
        }
        for (const auto * t : l.k_stream) {
            ks.push_back(t);
        }
    }
    return ks;
}

void llama_kv_cache::lsa_idx_invalidate(const char * why, int32_t strm) const {
    llama_lsa_ctx_scope lsa_ctx(this);
    const std::vector<const ggml_tensor *> ks = lsa_k_tensors();
    if (ks.empty()) {
        return; // no layers here: nothing of this cache is indexed (never the global rule, see llama_lsa_idx_invalidate)
    }
    llama_lsa_idx_invalidate(ks.data(), ks.size(), why, strm);
    for (uint32_t s = 0; s < sj_kvarn_st.size(); ++s) {
        if (strm < 0 || (size_t) strm >= sj_kvarn_st.size() || !llama_lsa_cfg().multi || s == (uint32_t) strm) {
            lsa_ckpt_drop(s, 0);
        }
    }
}

void llama_kv_cache::lsa_ckpt_drop(uint32_t strm, uint32_t c0) const {
    auto & st = sj_kvarn_st[strm];
    if (st.lsa_ckpts.empty()) {
        return;
    }
    const auto end = std::remove_if(st.lsa_ckpts.begin(), st.lsa_ckpts.end(), [&](const auto & c) { return c.n > c0; });
    if (end != st.lsa_ckpts.end()) {
        st.lsa_ckpts.erase(end, st.lsa_ckpts.end());
        st.lsa_id = lsa_new_id();
    }
}

bool llama_kv_cache::lsa_carry_write(llama_io_write_i & io, llama_seq_id seq_id, uint32_t n) const {
    llama_lsa_ctx_scope    lsa_ctx(this);
    llama_lsa_stream_scope lsa_scope(std::max<int32_t>(0, llama_lsa_stream_of(seq_id)));
    const uint32_t blk = n - n % (uint32_t) llama_lsa_block_cells();
    struct part { uint32_t il; ggml_tensor * t[2]; int64_t row; };
    std::vector<part> parts;
    for (uint32_t il = 0; il < layers.size() && blk < n; ++il) {
        part p = { il, { nullptr, nullptr }, 0 };
        if (!llama_lsa_mean_carry(layers[il].k, &p.t[0], &p.t[1])) {
            continue; // no means
        }
        if (!llama_lsa_mean_carry_holds(layers[il].k, seq_id, blk, n, &p.row)) {
            return false;
        }
        parts.push_back(p);
    }
    if (parts.empty()) {
        return false;
    }
    const uint32_t hdr[4] = { LLAMA_SJ_KVARN_CKPT_CARRY_MAGIC, (uint32_t) parts.size(), blk, n };
    io.write(hdr, sizeof(hdr));
    for (const auto & p : parts) {
        const uint64_t e[3] = { p.il, p.t[0]->nb[1], p.t[1]->nb[1] };
        io.write(e, sizeof(e));
    }
    for (const auto & p : parts) {
        for (ggml_tensor * t : p.t) {
            io.write_tensor(t, (size_t) p.row*t->nb[1], (size_t) (n - blk)*t->nb[1]);
        }
    }
    return true;
}

void llama_kv_cache::lsa_carry_read(llama_io_read_i & io, uint32_t n_parts, lsa_carry & carry) const {
    uint32_t at[2];
    io.read(at, sizeof(at));
    carry.blk = at[0];
    carry.n   = at[1];
    if (n_parts > layers.size() || carry.n <= carry.blk || carry.n - carry.blk > 4096u) {
        throw std::runtime_error("SJ-KVaRN exact checkpoint: corrupt rows of the block means");
    }
    carry.parts.resize(n_parts);
    size_t left = io.n_left(); // 0: not known
    for (auto & p : carry.parts) {
        uint64_t e[3];
        io.read(e, sizeof(e));
        if (e[0] >= layers.size() || e[1] > (1u << 20) || e[2] > (1u << 20)) {
            throw std::runtime_error("SJ-KVaRN exact checkpoint: corrupt rows of the block means");
        }
        p.il = (uint32_t) e[0];
        for (int v = 0; v < 2; ++v) {
            const size_t size = (size_t) (carry.n - carry.blk)*e[1 + v];
            if (left > 0 && size >= left) {
                throw std::runtime_error("SJ-KVaRN exact checkpoint: corrupt rows of the block means");
            }
            left -= left > 0 ? size : 0;
            p.rows[v].resize(size);
        }
    }
    for (auto & p : carry.parts) {
        for (auto & r : p.rows) {
            io.read(r.data(), r.size());
        }
    }
}

bool llama_kv_cache::lsa_idx_restored(llama_seq_id seq_id, uint32_t strm, uint32_t n, bool same, const lsa_carry & carry) const {
    llama_lsa_ctx_scope lsa_ctx(this);
    const auto ks = lsa_k_tensors();
    const uint32_t blk = n - n % (uint32_t) llama_lsa_block_cells();
    struct put { ggml_tensor * t; const std::vector<uint8_t> * rows; };
    std::vector<put> puts;
    bool rows = true; // of the block that the checkpoint cuts, for every layer with means
    {
        llama_lsa_stream_scope lsa_scope(std::max<int32_t>(0, llama_lsa_stream_of(seq_id)));
        for (uint32_t il = 0; il < layers.size() && blk < n; ++il) {
            ggml_tensor * t[2] = { nullptr, nullptr };
            if (!llama_lsa_mean_carry(layers[il].k, &t[0], &t[1])) {
                continue;
            }
            const auto p = std::find_if(carry.parts.begin(), carry.parts.end(), [&](const auto & e) { return e.il == il; });
            rows = rows && p != carry.parts.end() && carry.blk == blk && carry.n == n;
            for (int v = 0; v < 2 && rows; ++v) {
                rows = t[v] && p->rows[v].size() == (size_t) (n - blk)*t[v]->nb[1] && blk % t[v]->ne[1] + (n - blk) <= t[v]->ne[1];
                puts.push_back({ t[v], &p->rows[v] });
            }
        }
    }
    const int kept = llama_lsa_idx_restore_keep(ks.data(), ks.size(), seq_id, (int32_t) strm, same, n, blk, rows);
    if (kept == 1) {
        for (const auto & p : puts) {
            ggml_backend_tensor_set(p.t, p.rows->data(), (size_t) (blk % p.t->ne[1])*p.t->nb[1], p.rows->size());
        }
        lsa_ckpt_drop(strm, n);
        static std::atomic<bool> said{false};
        if (!said.exchange(true)) {
            LLAMA_LOG_INFO("%s: the chat went back to a checkpoint at %u tokens, sparse attention stays on (LLAMA_LSA_CKPT_KEEP)\n", __func__, n);
        }
    }
    return kept != 0;
}

// the LSA store of KV stream s: its own with LLAMA_LSA_MULTI, else the single store when the cache has one stream.
// Without LLAMA_LSA_MULTI several KV streams share one store and no cell index of one stream describes it: -2, skip.
static int32_t lsa_seal_stream(uint32_t s, uint32_t n_stream) {
    if (llama_lsa_cfg().multi) {
        return (int32_t) s;
    }
    return n_stream == 1 ? -1 : -2;
}

void llama_kv_cache::lsa_seal_removed(uint32_t s, const std::vector<uint32_t> & cells, bool keep) const {
    const int32_t strm = lsa_seal_stream(s, n_stream);
    if (cells.empty() || strm == -2 || !llama_lsa_cfg().page_sum) {
        return;
    }
    llama_lsa_ctx_scope lsa_ctx(this);
    const std::vector<const ggml_tensor *> ks = lsa_k_tensors();
    llama_lsa_idx_removed(ks.data(), ks.size(), cells.data(), cells.size(), (int64_t) v_cells[s].used_max_p1(), strm, keep);
}

void llama_kv_cache::lsa_seal_reset(int32_t s) const {
    const int32_t strm = s < 0 ? -1 : lsa_seal_stream((uint32_t) s, n_stream);
    if (strm == -2 || !llama_lsa_cfg().page_sum) {
        return;
    }
    llama_lsa_ctx_scope lsa_ctx(this);
    const std::vector<const ggml_tensor *> ks = lsa_k_tensors();
    llama_lsa_idx_reset(ks.data(), ks.size(), strm);
}

// a restore puts cells back in the saved order (packed, or at the saved indices) and may leave holes or a page whose
// first cell no longer holds its oldest position: the stream is fragmented then (llama_lsa_seal_state::on_restore_cells)
void llama_kv_cache::lsa_seal_restored(uint32_t s) const {
    const int32_t strm = lsa_seal_stream(s, n_stream);
    if (strm == -2 || !llama_lsa_cfg().page_sum) {
        return;
    }
    const auto & cells = v_cells[s];
    std::vector<llama_pos> pos(cells.used_max_p1());
    for (uint32_t i = 0; i < (uint32_t) pos.size(); ++i) {
        pos[i] = cells.is_empty(i) ? -1 : cells.pos_get(i);
    }
    llama_lsa_ctx_scope lsa_ctx(this);
    const std::vector<const ggml_tensor *> ks = lsa_k_tensors();
    llama_lsa_idx_restored(ks.data(), ks.size(), pos.data(), (int64_t) pos.size(), strm);
}

void llama_kv_cache::lsa_idx_forget() const {
    llama_lsa_ctx_scope lsa_ctx(this);
    std::vector<const ggml_tensor *> ks;
    for (const auto & l : layers) {
        if (l.shared) {
            continue;
        }
        if (l.k) {
            ks.push_back(l.k);
        }
        for (const auto * t : l.k_stream) {
            ks.push_back(t);
        }
    }
    llama_lsa_idx_forget(ks.data(), ks.size());
    llama_lsa_ctx_forget(this);
}

bool llama_kv_cache::state_read_data(llama_io_read_i & io, uint32_t strm, uint32_t cell_count, const slot_info & sinfo,
        const std::vector<bool> & dropped) {
    tree1seq_async_sync();
    lsa_idx_invalidate("state_read_data");
    auto & cells = v_cells[strm];

    if (!dropped.empty() && dropped.size() != cell_count) {
        LLAMA_LOG_ERROR("%s: dropped-cell mask has %zu entries for %u cells\n", __func__, dropped.size(), cell_count);
        return false;
    }
    const auto is_dropped = [&](uint32_t i) { return !dropped.empty() && dropped[i]; };

    // batch the scatter reads per contiguous run of destination indices
    // from inclusive, to exclusive - same convention as cell_ranges_t
    // contiguous cells yield a single run covering the whole block
    // [KVRESTORE] a skip run covers to - from saved cells that were dropped: their bytes are read and discarded
    struct cell_run { uint32_t from; uint32_t to; bool skip; };
    std::vector<cell_run> runs;
    if (cell_count > 0) {
        const auto & idxs = sinfo.idxs[0];
        uint32_t i0 = 0;
        uint32_t k  = 0; // next placed cell
        while (i0 < cell_count) {
            uint32_t i1 = i0 + 1;
            if (is_dropped(i0)) {
                while (i1 < cell_count && is_dropped(i1)) {
                    ++i1;
                }
                runs.push_back({0, i1 - i0, true});
                i0 = i1;
                continue;
            }
            if (k >= idxs.size()) {
                LLAMA_LOG_ERROR("%s: the slot holds %zu cells, fewer than the restored cells\n", __func__, idxs.size());
                return false;
            }
            const uint32_t k0 = k++;
            while (i1 < cell_count && !is_dropped(i1) && k < idxs.size() && idxs[k] == idxs[k - 1] + 1) {
                ++i1;
                ++k;
            }
            runs.push_back({idxs[k0], idxs[k - 1] + 1, false});
            i0 = i1;
        }
        if (k != idxs.size()) {
            LLAMA_LOG_ERROR("%s: the slot holds %zu cells, %u were restored\n", __func__, idxs.size(), k);
            return false;
        }
    }

    std::vector<uint8_t> skip_buf;
    const auto read_run = [&](ggml_tensor * t, const cell_run & r, size_t offset, size_t size) {
        if (!r.skip) {
            io.read_tensor(t, offset, size);
            return;
        }
        skip_buf.resize(std::min<size_t>(size, 1u << 20));
        for (size_t done = 0; done < size; ) {
            const size_t n = std::min(size - done, skip_buf.size());
            io.read(skip_buf.data(), n);
            done += n;
        }
    };

    uint32_t v_trans;
    uint32_t n_layer;
    uint32_t n_rot_k_ref;
    uint32_t n_rot_v_ref;

    io.read(&v_trans, sizeof(v_trans));
    io.read(&n_layer, sizeof(n_layer));
    io.read(&n_rot_k_ref, sizeof(n_rot_k_ref));
    io.read(&n_rot_v_ref, sizeof(n_rot_v_ref));

    if (v_trans == LLAMA_SJ_KVARN_STATE_MAGIC) {
        LLAMA_LOG_ERROR("%s: the state was saved by an SJ-KVaRN cache (-ctk/-ctv sjkvarnN); this cache is %s/%s\n",
                __func__, ggml_type_name(type_k()), ggml_type_name(type_v()));
        return false;
    }

    if (n_layer != layers.size()) {
        LLAMA_LOG_ERROR("%s: mismatched layer count (%u instead of %u)\n", __func__, n_layer, (uint32_t) layers.size());
        return false;
    }

    const uint32_t n_placed = dropped.empty() ? cell_count : (uint32_t) sinfo.idxs[0].size();
    if (n_placed > cells.size()) {
        LLAMA_LOG_ERROR("%s: not enough cells in kv cache to restore state (%u > %u)\n", __func__, n_placed, cells.size());
        return false;
    }

    if (this->v_trans != (bool) v_trans) {
        LLAMA_LOG_ERROR("%s: incompatible V transposition\n", __func__);
        return false;
    }

    if (n_rot_k_ref != n_rot_k) {
        LLAMA_LOG_ERROR("%s: incompatible key rotation (%u instead of %u)\n", __func__, n_rot_k_ref, n_rot_k);
        return false;
    }

    if (n_rot_v_ref != n_rot_v) {
        LLAMA_LOG_ERROR("%s: incompatible value rotation (%u instead of %u)\n", __func__, n_rot_v_ref, n_rot_v);
        return false;
    }

    if (vmm_pool_on()) {
        uint32_t max_cell_end = 0;
        for (const auto & r : runs) {
            if (!r.skip) {
                max_cell_end = std::max(max_cell_end, r.to);
            }
        }
        if (max_cell_end > 0 && !vmm_pool_ensure_stream_cells(strm, max_cell_end)) {
            LLAMA_LOG_ERROR("%s: [VMMKVPOOL] out of VRAM mapping restored cells for stream %u\n", __func__, strm);
            return false;
        }
    }
    if (elastic_idx_on()) {
        uint32_t max_cell_end = 0;
        for (const auto & r : runs) {
            if (!r.skip) {
                max_cell_end = std::max(max_cell_end, r.to);
            }
        }
        if (max_cell_end > 0 && !elastic_idx_ensure_stream_cells(strm, max_cell_end)) {
            LLAMA_LOG_ERROR("%s: [ELASTICKV-IDX] out of VRAM mapping restored indexer cells for stream %u\n", __func__, strm);
            return false;
        }
    }
    if (sj_lazy_on() && cell_count > 0) {
        if (!sj_lazy_ensure_stream(strm)) {
            LLAMA_LOG_ERROR("%s: [SLOTLAZY] out of VRAM mapping restored SJ-KVaRN staging stream %u\n", __func__, strm);
            return false;
        }
    }

    // For each layer, read the keys for each cell, one row is one cell, read as one contiguous block
    for (const auto & layer : layers) {
        const uint32_t il = layer.il;

        auto * k = layer.k_stream[strm];

        // Use actual tensor width (may be padded for turbo types)
        const uint32_t n_embd_k_gqa = (uint32_t) k->ne[0];

        // Read type of key
        int32_t k_type_i_ref;
        io.read(&k_type_i_ref, sizeof(k_type_i_ref));
        const int32_t k_type_i = (int32_t) k->type;
        if (k_type_i != k_type_i_ref) {
            LLAMA_LOG_ERROR("%s: mismatched key type (%d != %d, layer %d)\n", __func__, k_type_i, k_type_i_ref, il);
            return false;
        }

        // Read row size of key
        uint64_t k_size_row_ref;
        io.read(&k_size_row_ref, sizeof(k_size_row_ref));
        const size_t k_size_row = ggml_row_size(k->type, n_embd_k_gqa);
        if (k_size_row != k_size_row_ref) {
            LLAMA_LOG_ERROR("%s: mismatched key row size (%zu != %zu, layer %d)\n", __func__, k_size_row, (size_t) k_size_row_ref, il);
            return false;
        }

        for (const auto & r : runs) {
            if (r.skip || k->nb[1] == k_size_row) {
                read_run(k, r, (size_t) r.from * k_size_row, (size_t) (r.to - r.from) * k_size_row);
            } else {
                for (uint32_t c = r.from; c < r.to; ++c) {
                    io.read_tensor(k, (size_t) c * k->nb[1], k_size_row);
                }
            }
        }
    }

    if (!this->v_trans) {
        for (const auto & layer : layers) {
            const uint32_t il = layer.il;

            auto * v = layer.v_stream[strm];
            if (!v) {
                continue;
            }

            // Use actual tensor width (may be padded for turbo types)
            const uint32_t n_embd_v_gqa = (uint32_t) v->ne[0];

            // Read type of value
            int32_t v_type_i_ref;
            io.read(&v_type_i_ref, sizeof(v_type_i_ref));
            const int32_t v_type_i = (int32_t) v->type;
            if (v_type_i != v_type_i_ref) {
                LLAMA_LOG_ERROR("%s: mismatched value type (%d != %d, layer %d)\n", __func__, v_type_i, v_type_i_ref, il);
                return false;
            }

            // Read row size of value
            uint64_t v_size_row_ref;
            io.read(&v_size_row_ref, sizeof(v_size_row_ref));
            const size_t v_size_row = ggml_row_size(v->type, n_embd_v_gqa);
            if (v_size_row != v_size_row_ref) {
                LLAMA_LOG_ERROR("%s: mismatched value row size (%zu != %zu, layer %d)\n", __func__, v_size_row, (size_t) v_size_row_ref, il);
                return false;
            }

            for (const auto & r : runs) {
                if (r.skip || v->nb[1] == v_size_row) {
                    read_run(v, r, (size_t) r.from * v_size_row, (size_t) (r.to - r.from) * v_size_row);
                } else {
                    for (uint32_t c = r.from; c < r.to; ++c) {
                        io.read_tensor(v, (size_t) c * v->nb[1], v_size_row);
                    }
                }
            }
        }
    } else {
        // For each layer, read the values for each cell (transposed)
        for (const auto & layer : layers) {
            const uint32_t il = layer.il;

            const uint32_t n_embd_v_gqa = hparams.n_embd_v_gqa(il);

            auto * v = layer.v_stream[strm];
            if (!v) {
                continue;
            }

            // Read type of value
            int32_t v_type_i_ref;
            io.read(&v_type_i_ref, sizeof(v_type_i_ref));
            const int32_t v_type_i = (int32_t) v->type;
            if (v_type_i != v_type_i_ref) {
                LLAMA_LOG_ERROR("%s: mismatched value type (%d != %d, layer %d)\n", __func__, v_type_i, v_type_i_ref, il);
                return false;
            }

            // Read element size of value
            uint32_t v_size_el_ref;
            io.read(&v_size_el_ref, sizeof(v_size_el_ref));
            const size_t v_size_el = ggml_type_size(v->type);
            if (v_size_el != v_size_el_ref) {
                LLAMA_LOG_ERROR("%s: mismatched value element size (%zu != %zu, layer %d)\n", __func__, v_size_el, (size_t) v_size_el_ref, il);
                return false;
            }

            // Read GQA embedding size
            uint32_t n_embd_v_gqa_ref;
            io.read(&n_embd_v_gqa_ref, sizeof(n_embd_v_gqa_ref));
            if (n_embd_v_gqa != n_embd_v_gqa_ref) {
                LLAMA_LOG_ERROR("%s: mismatched GQA embedding size (%u != %u, layer %d)\n", __func__, n_embd_v_gqa, n_embd_v_gqa_ref, il);
                return false;
            }

            for (uint32_t j = 0; j < n_embd_v_gqa; ++j) {
                for (const auto & r : runs) {
                    const size_t dst_offset = ((size_t) r.from + j * cells.size()) * v_size_el;
                    read_run(v, r, dst_offset, (size_t) (r.to - r.from) * v_size_el);
                }
            }
        }
    }

    shared_mirror_mark_all();

    return true;
}

void llama_kv_cache::state_clear(llama_seq_id seq_id) {
    if (seq_id == -1) {
        clear(true);
        return;
    }

    GGML_ASSERT(seq_id >= 0 && (size_t) seq_id < seq_to_stream.size());

    const uint32_t strm = seq_to_stream[seq_id];

    const auto & cells = v_cells[strm];

    slot_info sinfo;
    sinfo.s0 = strm;
    sinfo.s1 = strm;
    sinfo.resize(1);
    sinfo.strm[0] = strm;

    // a cell that another sequence still uses keeps its data
    for (uint32_t i = 0; i < cells.size(); ++i) {
        if (cells.seq_has(i, seq_id) && cells.seq_count(i) == 1) {
            sinfo.idxs[0].push_back(i);
        }
    }

    state_clear(seq_id, strm, sinfo);
}

// the cleared ranges mirror the write pattern of state_read_data() - keep both in sync
void llama_kv_cache::state_clear(llama_seq_id seq_id, uint32_t strm, const slot_info & sinfo) {
    if (seq_id == -1) {
        clear(true);
        return;
    }

    seq_rm(seq_id, -1, -1);
    tree1seq_async_sync();

    // SJ-KVaRN cells are positions, not k/v_stream rows: the row clear below would write out of bounds.
    // Rolling indexer ring cells alias physical ring rows: clearing metadata skips physical row zeroing.
    if (sj_kvarn.enabled() || idx_ring_rows > 0) {
        return;
    }

    // zero the K/V data of the failed restore attempt - the attention can still read the data of free cells
    if (sinfo.empty() || sinfo.size() == 0) {
        return;
    }

    const auto & cells = v_cells[strm];

    const uint32_t cell_count = sinfo.size();

    const bool is_contiguous = sinfo.is_contiguous();

    for (const auto & layer : layers) {
        auto * k = layer.k_stream[strm];

        const size_t k_size_row = ggml_row_size(k->type, k->ne[0]);
        if (const auto * slab = vmm_pool_find_slab(k)) {
            const uint32_t mapped = strm < slab->mapped_cells.size() ? slab->mapped_cells[strm] : 0u;
            for (uint32_t i = 0; i < cell_count; ++i) {
                const uint32_t c = sinfo.idxs[0][i];
                if (c < mapped) {
                    llama_clear_tensor_data(k, (size_t) c * k->nb[1], k_size_row);
                }
            }
        } else if (is_contiguous) {
            llama_clear_tensor_data(k, sinfo.head() * k_size_row, cell_count * k_size_row);
        } else {
            for (uint32_t i = 0; i < cell_count; ++i) {
                llama_clear_tensor_data(k, sinfo.idxs[0][i] * k_size_row, k_size_row);
            }
        }
    }

    for (const auto & layer : layers) {
        const uint32_t il = layer.il;

        const uint32_t n_embd_v_gqa = hparams.n_embd_v_gqa(il);

        auto * v = layer.v_stream[strm];
        if (!v) {
            continue;
        }

        if (!v_trans) {
            const size_t v_size_row = ggml_row_size(v->type, v->ne[0]);
            if (const auto * slab = vmm_pool_find_slab(v)) {
                const uint32_t mapped = strm < slab->mapped_cells.size() ? slab->mapped_cells[strm] : 0u;
                for (uint32_t i = 0; i < cell_count; ++i) {
                    const uint32_t c = sinfo.idxs[0][i];
                    if (c < mapped) {
                        llama_clear_tensor_data(v, (size_t) c * v->nb[1], v_size_row);
                    }
                }
            } else if (is_contiguous) {
                llama_clear_tensor_data(v, sinfo.head() * v_size_row, cell_count * v_size_row);
            } else {
                for (uint32_t i = 0; i < cell_count; ++i) {
                    llama_clear_tensor_data(v, sinfo.idxs[0][i] * v_size_row, v_size_row);
                }
            }
        } else {
            const size_t v_size_el = ggml_type_size(v->type);

            if (is_contiguous) {
                const uint32_t h = sinfo.head();

                for (uint32_t j = 0; j < n_embd_v_gqa; ++j) {
                    llama_clear_tensor_data(v, (h + j * cells.size()) * v_size_el, cell_count * v_size_el);
                }
            } else {
                for (uint32_t j = 0; j < n_embd_v_gqa; ++j) {
                    for (uint32_t i = 0; i < cell_count; ++i) {
                        llama_clear_tensor_data(v, (sinfo.idxs[0][i] + j * cells.size()) * v_size_el, v_size_el);
                    }
                }
            }
        }
    }

    shared_mirror_mark_all();
}

void llama_kv_cache::shared_mirror_mark_all() {
    if (shared_mirror_refs <= 0) {
        return;
    }
    for (auto & sub : shared_mirror_subs) {
        if (sub.active) {
            sub.dirty_all = true;
            sub.rows.clear();
        }
    }
}

bool llama_kv_cache::sync_shared_mirrors(llama_context * ctx_other) {
    if (shared_kv_mirrors.empty() || other == nullptr || ctxs_bufs.no_alloc || shared_mirror_slot < 0) {
        return false;
    }
    auto & sub = other->shared_mirror_subs[(size_t) shared_mirror_slot];
    if (!sub.dirty_all && sub.rows.empty()) {
        return false;
    }
    if (ctx_other != nullptr) {
        ctx_other->synchronize();
    }

    auto copy_range = [&](ggml_tensor * src, ggml_tensor * dst, size_t off, size_t sz) {
        if (src == nullptr || dst == nullptr || sz == 0) {
            return;
        }
        if (shared_mirror_tmp.size() < sz) {
            shared_mirror_tmp.resize(sz);
        }
        ggml_backend_tensor_get(src, shared_mirror_tmp.data(), off, sz);
        ggml_backend_tensor_set(dst, shared_mirror_tmp.data(), off, sz);
    };

    const bool full_sync = sub.dirty_all || other->v_trans; // v_trans targets are not mirrored (refused at init)
    if (full_sync) {
        for (const auto & m : shared_kv_mirrors) {
            if (m.src_k && m.dst_k) {
                for (uint32_t strm = 0; strm < other->n_stream && strm < (uint32_t) m.src_k->ne[2]; ++strm) {
                    const uint32_t used = std::min<uint32_t>(other->v_cells[strm].used_max_p1(), (uint32_t) m.src_k->ne[1]);
                    if (used > 0) {
                        copy_range(m.src_k, m.dst_k, (size_t) strm * m.src_k->nb[2], (size_t) used * m.src_k->nb[1]);
                    }
                }
            }
            if (m.src_v && m.dst_v) {
                if (other->v_trans) {
                    copy_range(m.src_v, m.dst_v, 0, ggml_nbytes(m.src_v));
                } else {
                    for (uint32_t strm = 0; strm < other->n_stream && strm < (uint32_t) m.src_v->ne[2]; ++strm) {
                        const uint32_t used = std::min<uint32_t>(other->v_cells[strm].used_max_p1(), (uint32_t) m.src_v->ne[1]);
                        if (used > 0) {
                            copy_range(m.src_v, m.dst_v, (size_t) strm * m.src_v->nb[2], (size_t) used * m.src_v->nb[1]);
                        }
                    }
                }
            }
        }
    } else {
        auto & dirty = sub.rows;
        std::sort(dirty.begin(), dirty.end());
        dirty.erase(std::unique(dirty.begin(), dirty.end()), dirty.end());

        size_t i = 0;
        while (i < dirty.size()) {
            const uint32_t strm  = dirty[i].first;
            const uint32_t cell0 = dirty[i].second;
            size_t j = i + 1;
            while (j < dirty.size() && dirty[j].first == strm && dirty[j].second == dirty[j - 1].second + 1) {
                ++j;
            }
            const uint32_t count = (uint32_t) (j - i);
            for (const auto & m : shared_kv_mirrors) {
                if (m.src_k && m.dst_k && strm < (uint32_t) m.src_k->ne[2] && cell0 + count <= (uint32_t) m.src_k->ne[1]) {
                    copy_range(m.src_k, m.dst_k,
                            (size_t) strm * m.src_k->nb[2] + (size_t) cell0 * m.src_k->nb[1],
                            (size_t) count * m.src_k->nb[1]);
                }
                if (m.src_v && m.dst_v && strm < (uint32_t) m.src_v->ne[2] && cell0 + count <= (uint32_t) m.src_v->ne[1]) {
                    copy_range(m.src_v, m.dst_v,
                            (size_t) strm * m.src_v->nb[2] + (size_t) cell0 * m.src_v->nb[1],
                            (size_t) count * m.src_v->nb[1]);
                }
            }
            i = j;
        }
    }

    sub.dirty_all = false;
    sub.rows.clear();
    return true;
}

//
// llama_kv_cache_context
//

thread_local const llama_kv_cache * g_reserve_bound_kv = nullptr;
thread_local uint32_t g_reserve_bound_cells = 0;

llama_kv_reserve_bound::llama_kv_reserve_bound(const llama_kv_cache * kv, uint32_t cells) :
        prev_kv(g_reserve_bound_kv), prev_cells(g_reserve_bound_cells) {
    g_reserve_bound_kv = kv;
    g_reserve_bound_cells = kv ? cells : 0;
}

llama_kv_reserve_bound::~llama_kv_reserve_bound() {
    g_reserve_bound_kv = prev_kv;
    g_reserve_bound_cells = prev_cells;
}

llama_kv_cache_context::llama_kv_cache_context(llama_memory_status status) : status(status) {}

llama_kv_cache_context::llama_kv_cache_context(
        llama_kv_cache * kv, bool single_seq) : status(LLAMA_MEMORY_STATUS_SUCCESS), kv(kv) {
    n_kv = kv->get_size();
    if (kv->get_reserve_cap() > 0) {
        // --slot-ctx: no sequence holds more cells than the largest slot cap
        n_kv = std::min<int64_t>(n_kv, kv->get_reserve_cap());
    }
    if ((g_reserve_bound_kv == kv ||
                (kv->get_reserve_bound_alias() != nullptr && g_reserve_bound_kv == kv->get_reserve_bound_alias())) &&
            g_reserve_bound_cells > 0) {
        n_kv = std::min<int64_t>(n_kv, g_reserve_bound_cells);
    }

    // worst case for graph reservation, only a unified cache splits into per-sequence lists
    // (never on the fork's KV paths: SJ-KVaRN, block KV streaming, TurboQuant/TQ K/V - see get_n_kv_rows)
    n_kv_rows = kv->get_n_stream() == 1 && kv->kv_rows_supported() ? n_kv : 0;

    const uint32_t n_stream = single_seq ? 1 : kv->get_n_stream();

    // create a dummy slot info - the actual data is irrelevant. we just need to build the graph
    sinfos.resize(1);
    sinfos[0].s0 = 0;
    sinfos[0].s1 = n_stream - 1;
    sinfos[0].idxs.resize(n_stream);
    for (uint32_t s = 0; s < n_stream; ++s) {
        sinfos[0].strm.push_back(s);
        sinfos[0].idxs[s].resize(1, 0);
    }
}

llama_kv_cache_context::llama_kv_cache_context(
        llama_kv_cache * kv,
        llama_context * lctx,
        bool do_shift,
        stream_copy_info sc_info) : status(LLAMA_MEMORY_STATUS_SUCCESS), kv(kv), lctx(lctx), do_shift(do_shift), sc_info(std::move(sc_info)) {
    if (!do_shift && this->sc_info.empty()) {
        status = LLAMA_MEMORY_STATUS_NO_UPDATE;
    }
}

llama_kv_cache_context::llama_kv_cache_context(
        llama_kv_cache * kv,
        llama_kv_cache::slot_info_vec_t sinfos,
        std::vector<llama_ubatch> ubatches) : status(LLAMA_MEMORY_STATUS_SUCCESS), kv(kv), sinfos(std::move(sinfos)), ubatches(std::move(ubatches)) {
}

llama_kv_cache_context::~llama_kv_cache_context() {
    if (kv != nullptr && !sc_info.empty()) {
        kv->restore_sc_info(sc_info);
        sc_info.clear();
    }
    if (kv != nullptr && !ubatches.empty()) {
        kv->tree1seq_end(ubatches); // TREE1SEQ: no later graph (reserve or other decode) is built as a tree graph
    }
}

bool llama_kv_cache_context::next() {
    assert(status == LLAMA_MEMORY_STATUS_SUCCESS);

    if (++i_cur >= ubatches.size()) {
        return false;
    }

    return true;
}

bool llama_kv_cache_context::apply() {
    assert(!llama_memory_status_is_fail(status));

    // no ubatches -> this is a KV cache update
    if (ubatches.empty()) {
        bool ok = true;
        kv->update(lctx, do_shift, sc_info, &ok);
        sc_info.clear();

        return ok;
    }

    if (!kv->vmm_preflight_sinfo(sinfos[i_cur])) {
        return false;
    }

    kv->tree1seq_sj_capture_pre(sinfos[i_cur], ubatches[i_cur]); // TREE1SEQ N3: no-op unless SJ-KVaRN tree armed
    kv->apply_ubatch(sinfos[i_cur], ubatches[i_cur]);
    kv->tree1seq_record(sinfos[i_cur], ubatches[i_cur]); // TREE1SEQ: no-op unless llama_tree1seq_set armed a tree
    uint32_t n_cells = kv->get_n_kv(sinfos[i_cur]);
    kv_first  = kv->window_view(ubatches[i_cur], sinfos[i_cur], n_cells);
    n_kv      = n_cells;
    kv_first_n_kv = n_kv;
    n_kv_rows = kv->get_n_kv_rows(ubatches[i_cur]);

    // InnerQ: check if CUDA calibration finalized and tensor needs update
    if (kv->get_turbo_innerq_scale_inv() != nullptr && turbo_innerq_needs_tensor_update()) {
        ggml_tensor * t = kv->get_turbo_innerq_scale_inv();
        if (t->buffer != nullptr) {
            ggml_backend_tensor_set(t, g_innerq_scale_inv_host, 0, INNERQ_MAX_CHANNELS * sizeof(float));
            turbo_innerq_mark_tensor_updated();
            LLAMA_LOG_INFO("%s: InnerQ scale_inv tensor updated\n", __func__);
        }
    }

    return true;
}

bool llama_kv_cache_context::b1_supported() const {
    // b1_seek() only moves the counters, which is right as long as later ubatches only add cells. A sliding-window cache
    // drops and reuses them: the iSWA memory asks b1_ready() for its window half and seeks that with b1_seek_cells()
    return kv->get_swa_type() == LLAMA_SWA_TYPE_NONE && b1_ready();
}

bool llama_kv_cache_context::b1_ready() const {
    // block streaming switches phases inside apply(), which is not a pure function of the ubatch. SJ-KVaRN keeps its
    // seal bookkeeping per ubatch (b1_sj_*).
    return status == LLAMA_MEMORY_STATUS_SUCCESS && !ubatches.empty() && !has_kv_stream_targets() && !kv->tree1seq_has_any();
}

void llama_kv_cache_context::b1_save() {
    if (b1_n_kv.size() <= i_cur) {
        b1_n_kv.resize(i_cur + 1, 0);
        b1_kv_first.resize(i_cur + 1, 0);
    }
    b1_n_kv[i_cur]     = n_kv;
    b1_kv_first[i_cur] = kv_first;
    kv->b1_sj_save(i_cur);
    kv->tree1seq_b1_decline(); // TREE1SEQ: masks still patched per ubatch; commit takes the chain only
}

bool llama_kv_cache_context::b1_seek(size_t i) {
    if (i >= b1_n_kv.size() || i >= ubatches.size()) {
        return false;
    }
    // the cells of later ubatches stay stored: they hold larger positions than every token of ubatch i, so the
    // causal rule hides them exactly like the empty cells the normal order would see
    i_cur = i;
    n_kv  = b1_n_kv[i];
    kv_first      = b1_kv_first[i];
    kv_first_n_kv = n_kv;
    return kv->b1_sj_seek(i);
}

void llama_kv_cache_context::b1_save_cells() {
    b1_save();
    if (b1_cells.size() <= i_cur) {
        b1_cells.resize(i_cur + 1);
        b1_n_kv_rows.resize(i_cur + 1, 0);
    }
    b1_cells[i_cur]     = kv->b1_cells_copy();
    b1_n_kv_rows[i_cur] = n_kv_rows;
    b1_cells_live       = i_cur; // the cache holds the cells after this apply
}

bool llama_kv_cache::b1_undo_mark(const slot_info_vec_t & sinfos, bool whole) {
    b1_undo_st = {};
    if (other) {
        return false;
    }
    if (!whole) {
        for (const auto & sinfo : sinfos) {
            for (uint32_t s = 0; s < sinfo.n_stream(); ++s) {
                const uint32_t strm = sinfo.strm[s];
                for (const uint32_t idx : sinfo.idxs[s]) {
                    if (!v_cells[strm].is_empty(idx)) {
                        b1_undo_st = {};
                        return false;
                    }
                    b1_undo_st.filled.emplace_back(strm, idx);
                }
            }
        }
        auto sorted = b1_undo_st.filled;
        std::sort(sorted.begin(), sorted.end());
        if (std::adjacent_find(sorted.begin(), sorted.end()) != sorted.end()) {
            b1_undo_st = {};
            return false;
        }
    } else {
        b1_undo_st.cells = v_cells;
    }
    b1_undo_st.heads = v_heads;
    if (idx_ring_rows > 0) {
        b1_undo_st.idx_ring_cell = idx_ring_cell;
    }
    b1_undo_st.whole = whole;
    b1_undo_st.on    = true;
    return true;
}

void llama_kv_cache::b1_undo() {
    if (!b1_undo_st.on) {
        return;
    }
    shared_mirror_mark_all(); // cells change outside apply_ubatch
    if (b1_undo_st.whole) {
        std::swap(v_cells, b1_undo_st.cells);
    } else {
        for (const auto & [strm, idx] : b1_undo_st.filled) {
            if (!v_cells[strm].is_empty(idx)) {
                v_cells[strm].rm(idx);
            }
        }
    }
    std::swap(v_heads, b1_undo_st.heads);
    if (idx_ring_rows > 0 && b1_undo_st.idx_ring_cell.size() == idx_ring_cell.size()) {
        std::swap(idx_ring_cell, b1_undo_st.idx_ring_cell);
    }
    b1_undo_st = {};
    (void) vmm_pool_sync(nullptr, /*allow_unmap=*/true);
    (void) sj_lazy_sync(nullptr, /*allow_unmap=*/true);
}

bool llama_kv_cache_context::b1_seek_cells(size_t i) {
    if (i >= b1_cells.size() || b1_cells_live >= b1_cells.size() || !b1_seek(i)) {
        return false;
    }
    if (i != b1_cells_live) {
        // every other entry holds its ubatch's cells: park the live ones, take ubatch i's (two O(1) swaps)
        kv->b1_cells_swap(b1_cells[b1_cells_live]);
        kv->b1_cells_swap(b1_cells[i]);
        kv->shared_mirror_mark_all(); // swapped-in cells were written without apply_ubatch
        b1_cells_live = i;
    }
    n_kv_rows = b1_n_kv_rows[i];
    return true;
}

llama_memory_status llama_kv_cache_context::get_status() const {
    return status;
}

const llama_ubatch & llama_kv_cache_context::get_ubatch() const {
    assert(status == LLAMA_MEMORY_STATUS_SUCCESS);

    return ubatches[i_cur];
}

uint32_t llama_kv_cache_context::get_n_stream_cache() const {
    return kv->get_n_stream();
}

uint32_t llama_kv_cache_context::get_n_kv() const {
    return n_kv;
}

uint32_t llama_kv_cache_context::get_kv_first() const {
    return n_kv == kv_first_n_kv ? kv_first : 0;
}

uint32_t llama_kv_cache_context::n_kv_ahead(uint32_t extra) const {
    if (ubatches.empty() || sinfos.empty() || i_cur >= sinfos.size()) {
        return 0;
    }
    return kv->get_n_kv_bound(sinfos, i_cur, extra);
}

uint32_t llama_kv_cache_context::set_n_kv_plan(uint32_t v) {
    const uint32_t old = (uint32_t) n_kv;
    n_kv = (int32_t) v;
    return old;
}

uint32_t llama_kv_cache_context::get_kv_size() const {
    return kv->get_size();
}

// fork (Q4ARCH-G4): expose SWA window size to graph builders
uint32_t llama_kv_cache_context::get_n_swa() const {
    return kv->get_n_swa();
}

bool llama_kv_cache_context::has_kv_stream_targets() const {
    return kv->has_kv_stream_targets();
}

std::vector<llama_kv_stream_active_target> llama_kv_cache_context::get_kv_stream_active_targets() const {
    if (kv->get_kv_stream_targets().empty()) {
        return {};
    }
    return { { kv, (uint32_t) n_kv } };
}

uint32_t llama_kv_cache_context::get_n_kv_rows() const {
    return n_kv_rows;
}

ggml_type llama_kv_cache_context::type_k() const {
    return kv->type_k();
}

ggml_type llama_kv_cache_context::type_v() const {
    return kv->type_v();
}

ggml_tensor * llama_kv_cache_context::get_k(ggml_context * ctx, int32_t il) const {
    return kv->get_k(ctx, il, n_kv, sinfos[i_cur], get_kv_first());
}

ggml_tensor * llama_kv_cache_context::get_v(ggml_context * ctx, int32_t il) const {
    return kv->get_v(ctx, il, n_kv, sinfos[i_cur], get_kv_first());
}

ggml_tensor * llama_kv_cache_context::get_turbo_rotation() const {
    return kv->get_turbo_rotation();
}

ggml_tensor * llama_kv_cache_context::get_turbo_rotation_inv() const {
    return kv->get_turbo_rotation_inv();
}

ggml_tensor * llama_kv_cache_context::get_turbo_rot_forward() const {
    return kv->get_turbo_rotation();
}

ggml_tensor * llama_kv_cache_context::get_turbo_rot_inverse() const {
    return kv->get_turbo_rotation_inv();
}

ggml_tensor * llama_kv_cache_context::get_turbo_innerq_scale_inv() const {
    return kv->get_turbo_innerq_scale_inv();
}

bool llama_kv_cache_context::is_sj_kvarn() const {
    return kv->is_sj_kvarn();
}

const llama_sj_kvarn_config & llama_kv_cache_context::get_sj_kvarn() const {
    return kv->get_sj_kvarn();
}

bool llama_kv_cache_context::kv_tier_on() const {
    return kv->kv_tier_on();
}

bool llama_kv_cache_context::sj_kvarn_fused_rot() const {
    return kv->sj_kvarn_fused_rot();
}

bool llama_kv_cache_context::sj_kvarn_kunrot() const {
    return kv->sj_kvarn_kunrot();
}

int llama_kv_cache_context::sj_kvarn_rot_group() const {
    return kv->sj_kvarn_rot_group();
}

bool llama_kv_cache_context::sj_kvarn_pair128() const {
    return kv->sj_kvarn_pair128();
}

void llama_kv_cache::sj_wush_upload() {
    if (ctxs_bufs.no_alloc) {
        return;
    }
    for (auto & [il, w] : sj_wush) {
        const auto & m = sj_wush_host.at(il);
        const size_t n = m.size()/4;
        ggml_backend_tensor_set(w.aq, m.data() + 0*n, 0, n*sizeof(float));
        ggml_backend_tensor_set(w.ak, m.data() + 1*n, 0, n*sizeof(float));
        ggml_backend_tensor_set(w.av, m.data() + 2*n, 0, n*sizeof(float));
        ggml_backend_tensor_set(w.ao, m.data() + 3*n, 0, n*sizeof(float));
    }
}

const llama_kv_cache::sj_wush_layer * llama_kv_cache_context::get_sj_wush(int32_t il) const {
    return kv->get_sj_wush(il);
}

ggml_tensor * llama_kv_cache_context::build_input_sj_kvarn_desc(ggml_context * ctx, const llama_ubatch & ubatch) const {
    return kv->build_input_sj_kvarn_desc(ctx, ubatch);
}

void llama_kv_cache_context::set_input_sj_kvarn_desc(ggml_tensor * dst, const llama_ubatch * ubatch, int tier, bool force_full_hkv) const {
    kv->set_input_sj_kvarn_desc(dst, ubatch, sinfos[i_cur], tier, force_full_hkv);
}

bool llama_kv_cache_context::is_sj_kvarn_swa() const {
    return kv->is_sj_kvarn_swa();
}

llama_swa_type llama_kv_cache_context::get_swa_type() const {
    return kv->get_swa_type();
}

bool llama_kv_cache_context::sj_swa_plain_first_use(int which) const {
    return kv->sj_swa_plain_first_use(which);
}

const llama_kv_cache * llama_kv_cache_context::get_sj_src() const {
    return kv->get_sj_src();
}

void llama_kv_cache_context::set_input_sj_src_desc(ggml_tensor * dst, const llama_ubatch * ubatch, int tier) const {
    // the drafter has the streams of the source (iswa ctor): its slot (query cells) names the source's streams
    GGML_UNUSED(ubatch); // its positions go with the drafter's window, not with that of the source: no arc ([SWA_ARC])
    kv->get_sj_src()->set_input_sj_kvarn_desc(dst, nullptr, sinfos[i_cur], tier);
}

std::vector<uint32_t> llama_kv_cache_context::get_sj_kvarn_n_kv_streams() const {
    std::vector<uint32_t> res;
    if ((!kv->is_sj_kvarn() && kv->get_sj_src() == nullptr) || kv->get_n_stream() == 1) {
        return res;
    }
    const auto & sinfo = sinfos[i_cur];
    const uint32_t n_tps = ubatches.empty() || sinfo.empty() ? 0u : (uint32_t) sinfo.size_max();
    for (uint32_t s = 0; s < sinfo.n_stream(); ++s) {
        // the graph-reserve context (n_kv = kv size) attends the whole stream
        res.push_back(ubatches.empty() ? n_kv : std::min<uint32_t>(n_kv, kv->get_sj_kvarn_n_kv_stream(sinfo.strm[s], n_tps)));
    }
    return res;
}

std::vector<uint32_t> llama_kv_cache_context::get_active_streams() const {
    if (kv->get_n_stream() <= 1 || ubatches.empty() || sinfos[i_cur].empty()) {
        return {};
    }
    const auto & src = sinfos[i_cur].strm;
    std::vector<uint32_t> out;
    out.reserve(src.size());
    for (int s : src) {
        GGML_ASSERT(s >= 0);
        out.push_back((uint32_t) s);
    }
    return out;
}

int llama_kv_cache_context::get_sj_kvarn_layer_tier(int32_t il, uint32_t & bits_k, uint32_t & bits_v) const {
    return kv->get_sj_kvarn_layer_tier(il, bits_k, bits_v);
}

bool llama_kv_cache_context::has_sj_kvarn_edge_tier() const {
    return kv->has_sj_kvarn_edge_tier();
}

bool llama_kv_cache_context::has_sj_kvarn_mixed_split() const {
    return kv->has_sj_kvarn_mixed_split();
}

bool llama_kv_cache_context::is_sj_kvarn_layer_split(int32_t il) const {
    return kv->is_sj_kvarn_layer_split(il);
}

bool llama_kv_cache_context::has_lsa_resident() const {
    return kv->has_lsa_resident();
}

bool llama_kv_cache_context::kv_tier_enabled() const {
    return kv->kv_tier_enabled();
}

bool llama_kv_cache_context::kv_tier_stage3_hybrid() const {
    return kv->kv_tier_stage3_hybrid();
}

int64_t llama_kv_cache::kv_tier_resident_cells() const {
    const int64_t full_cells = (int64_t) get_size();
    if (!kv_tier.any_stage3_hybrid()) {
        return full_cells;
    }
    const int64_t live_body_cells = kv_tier.min_active_resident_cells();
    if (live_body_cells <= 0) {
        return full_cells;
    }
    const int64_t tail_win = int64_t(std::max(sj_kvarn.tail, sj_kvarn.tail_max));
    int64_t live_total = live_body_cells + int64_t(sj_kvarn.sink) + tail_win;
    if (sj_kvarn_paged && !sj_kvarn_shared_pool && n_stream > 1) {
        live_total /= int64_t(n_stream);
    }
    return std::min<int64_t>(live_total, full_cells);
}

int64_t llama_kv_cache_context::kv_tier_resident_cells() const {
    return kv->kv_tier_resident_cells();
}

ggml_tensor * llama_kv_cache_context::build_sj_kvarn_seal(ggml_context * ctx, ggml_tensor * k_store, ggml_tensor * v_store, ggml_tensor * desc, int32_t il) const {
    return kv->build_sj_kvarn_seal(ctx, k_store, v_store, desc, il);
}
ggml_tensor * llama_kv_cache_context::get_k_scale(int32_t il) const {
    return kv->get_k_scale(il);
}

ggml_tensor * llama_kv_cache_context::get_v_scale(int32_t il) const {
    return kv->get_v_scale(il);
}

ggml_tensor * llama_kv_cache_context::cpy_k(ggml_context * ctx, ggml_tensor * k_cur, ggml_tensor * k_idxs, int32_t il) const {
    return kv->cpy_k(ctx, k_cur, k_idxs, il, sinfos[i_cur]);
}

ggml_tensor * llama_kv_cache_context::cpy_v(ggml_context * ctx, ggml_tensor * v_cur, ggml_tensor * v_idxs, int32_t il) const {
    return kv->cpy_v(ctx, v_cur, v_idxs, il, sinfos[i_cur]);
}

ggml_tensor * llama_kv_cache_context::build_input_k_idxs(ggml_context * ctx, const llama_ubatch & ubatch) const {
    return kv->build_input_k_idxs(ctx, ubatch);
}

ggml_tensor * llama_kv_cache_context::build_input_v_idxs(ggml_context * ctx, const llama_ubatch & ubatch) const {
    return kv->build_input_v_idxs(ctx, ubatch);
}

std::vector<ggml_tensor *> llama_kv_cache_context::get_k_rot() const {
    return kv->get_k_rot();
}

std::vector<ggml_tensor *> llama_kv_cache_context::get_v_rot() const {
    return kv->get_v_rot();
}

void llama_kv_cache_context::set_input_k_shift(ggml_tensor * dst) const {
    kv->set_input_k_shift(dst);
}

void llama_kv_cache_context::set_input_k_idxs(ggml_tensor * dst, const llama_ubatch * ubatch) const {
    kv->set_input_k_idxs(dst, ubatch, sinfos[i_cur]);
}

void llama_kv_cache_context::set_input_v_idxs(ggml_tensor * dst, const llama_ubatch * ubatch) const {
    kv->set_input_v_idxs(dst, ubatch, sinfos[i_cur]);
}

void llama_kv_cache_context::set_input_attn_mask(const llm_attn_mask & attn_mask, const llama_ubatch * ubatch, bool causal_attn) const {
    kv->set_input_attn_mask(attn_mask, ubatch, causal_attn);
}

uint32_t llama_kv_cache_context::get_n_stream_cur() const {
    if (sinfos.empty() || i_cur >= sinfos.size()) {
        return 1;
    }
    return sinfos[i_cur].s1 - sinfos[i_cur].s0 + 1;
}

bool llama_kv_cache_context::can_use_causal_mrange(const llama_ubatch * ubatch, bool causal_attn, bool is_reserve) const {
    const auto * sinfo = (!sinfos.empty() && i_cur < sinfos.size()) ? &sinfos[i_cur] : nullptr;
    return kv->can_use_causal_mrange(ubatch, n_kv, causal_attn, is_reserve, sinfo);
}

bool llama_kv_cache_context::set_input_causal_mrange(ggml_tensor * dst, const llama_ubatch * ubatch, bool causal_attn) const {
    const auto * sinfo = (!sinfos.empty() && i_cur < sinfos.size()) ? &sinfos[i_cur] : nullptr;
    return kv->set_input_causal_mrange(dst, ubatch, n_kv, causal_attn, sinfo);
}

bool llama_kv_cache_context::tree1seq_live(const llama_ubatch * ubatch) const {
    // a self-draft ubatch needs what a tree needs from the graph: a dense mask of any shape and no sparse attention
    return kv != nullptr && ((ubatch != nullptr && ubatch->solo.active()) || kv->tree1seq_live(ubatch));
}

void llama_kv_cache_context::set_input_kq_mask(ggml_tensor * dst, const llama_ubatch * ubatch, bool causal_attn) const {
    if (ubatch->solo.active()) {
        kv->set_input_kq_mask_solo(dst, ubatch);
        return;
    }
    // fork compat: the dense mask without kv_rows (callers not yet on set_input_attn_mask)
    const bool tree = kv->tree1seq_live(ubatch);
    kv->set_input_kq_mask(dst, ubatch, causal_attn, nullptr, false, /*allow_defer=*/ !tree);
    if (tree) {
        kv->tree1seq_patch_mask(dst, ubatch);
    }
}

void llama_kv_cache_context::set_input_pos_bucket(ggml_tensor * dst, const llama_ubatch * ubatch) const {
    kv->set_input_pos_bucket(dst, ubatch);
}

void llama_kv_cache_context::set_input_lsa_pos(ggml_tensor * cell_pos, ggml_tensor * q_pos, const llama_ubatch * ubatch) const {
    kv->set_input_lsa_pos(cell_pos, q_pos, ubatch);
}

int64_t llama_kv_cache_context::set_input_sj_far_mask(ggml_tensor * dst, const llama_ubatch * ubatch, uint32_t extent) const {
    return kv->set_input_sj_far_mask(dst, ubatch, extent);
}

bool llama_kv_cache_context::has_layer(int32_t il) const {
    return kv->has_layer(il);
}

llama_pos llama_kv_cache_context::get_seq_pos_min(llama_seq_id seq_id) const {
    return kv->seq_pos_min(seq_id);
}

void llama_kv_cache_context::set_input_relative_pos(ggml_tensor * dst, const llama_ubatch * ubatch, uint32_t extent) const {
    kv->set_input_relative_pos(dst, ubatch, extent);
}

void llama_kv_cache_context::set_input_past_mask(ggml_tensor * dst, const llama_ubatch * ubatch, bool causal_attn) const {
    kv->set_input_past_mask(dst, ubatch, causal_attn);
}

void llama_kv_cache_context::set_input_inklsa(const llama_inklsa_inputs & in, const llama_ubatch * ubatch, uint32_t extent) const {
    kv->set_input_inklsa(in, ubatch, extent);
}

int64_t llama_kv_cache_context::set_input_inklsa_sj(const llama_inklsa_inputs & in, const llama_kv_cache_context * mswa, const llama_ubatch * ubatch, uint32_t extent) const {
    return kv->set_input_inklsa_sj(in, mswa ? mswa->kv : nullptr, ubatch, extent);
}

void llama_kv_cache_context::set_input_inkrel(const llama_inkrel_inputs & in, const llama_ubatch * ubatch, uint32_t extent) const {
    kv->set_input_inkrel(in, ubatch, extent);
}

void llama_kv_cache_context::get_prev_tokens(const llama_ubatch & ubatch, uint32_t n, std::vector<llama_token> & res) const {
    kv->get_prev_tokens(ubatch, n, res);
}

ggml_tensor * llama_kv_cache_context::get_sj_kvarn_body(int32_t il) const {
    return kv->get_sj_kvarn_body(il);
}

//
// TREE1SEQ: tree verify in one sequence (see llama_tree1seq_set in llama.h)
//

// kill switch LLAMA_TREE1SEQ_SWA=0: refuse trees on the SWA half of an iSWA cache (the pre-port behaviour)
static bool tree1seq_swa_enabled() {
    static const bool on = [] {
        const char * e = getenv("LLAMA_TREE1SEQ_SWA");
        return e == nullptr || atoi(e) != 0;
    }();
    return on;
}

const char * llama_kv_cache::tree1seq_unsupported() const {
    if (other) {
        return "shared-cell KV cache";
    }
    if (llama_lsa_cfg().mode != llama_lsa_config::OFF) {
        // the rows of a tree never reach the LSA index, so it would stay valid without the tokens that are kept
        return "sparse attention is on (--attn-sparse / LLAMA_LSA_MODE)";
    }
    if (vmm_pool_on()) {
        return "interleaved VMM KV pool";
    }
    if (kv_stream_runtime.runtime != nullptr) {
        return "block KV streaming";
    }
    if (v_cells.empty()) {
        return "empty KV cache";
    }
    if (swa_type != LLAMA_SWA_TYPE_NONE) {
        // the SWA half of an iSWA cache (llama_kv_cache_iswa::tree1seq_*): a standard window wider than any tree
        // hides only cells further back than the tree depth, so the ancestor drops patch over the window mask as on
        // a full-attention cache. Chunked / symmetric windows and SJ-KVaRN rings over a window stay refused.
        if (swa_type != LLAMA_SWA_TYPE_STANDARD || n_swa <= (uint32_t) (2*GGML_TREE1SEQ_MAX_DEPTH_KV) || sj_kvarn.enabled() ||
                !tree1seq_swa_enabled()) {
            return "sliding-window KV";
        }
    }
    if (v_trans) {
        return "transposed V (flash attention off)";
    }
    if (hparams.n_relative > 0) {
        return "relative-position attention bias (INKREL)";
    }
    if (sj_kvarn.enabled()) {
        if (sj_kvarn.bits_k != 4 || sj_kvarn.bits_v != 4 || sj_kvarn.body_type != GGML_TYPE_F32) {
            return "SJ-KVaRN non-4/4 or non-scalar body";
        }
        if (sj_kvarn.edge_layers != 0 || sj_kvarn_n_layers_edge != 0) {
            return "SJ-KVaRN tiered edge layers";
        }
        if (sj_kvarn_noseal) {
            return "SJ-KVaRN noseal cache";
        }
        if (!sj_wush.empty()) {
            return "SJ-KVaRN WUSH transform";
        }
        // M-RoPE: text only (the server refuses a tree with a projector; find_slot refuses image columns)
        if (sj_kvarn.sink == 0 || sj_kvarn.group == 0 || sj_kvarn_cap == 0) {
            return "SJ-KVaRN invalid geometry";
        }
        for (const auto & l : layers) {
            const bool cell_scale = (l.k_scale && ggml_nelements(l.k_scale) != 1) || (l.v_scale && ggml_nelements(l.v_scale) != 1);
            if (cell_scale || l.shared || !l.k || !l.v || !l.body ||
                    l.sj_kvarn_tier != 0 || l.sj_kvarn_bits_k != 4 || l.sj_kvarn_bits_v != 4 ||
                    l.sj_kvarn_body_type != GGML_TYPE_F32) {
                return "SJ-KVaRN unsupported layer layout";
            }
            if (l.body->buffer && (llama_buft_is_split_body(ggml_backend_buffer_get_type(l.body->buffer)) ||
                                   llama_buft_is_kv_tier(ggml_backend_buffer_get_type(l.body->buffer)))) {
                return "SJ-KVaRN split/tiered resident body (LSA/QSA)";
            }
        }
        return nullptr;
    }
    for (const auto & l : layers) {
        // the FP8 cache scales are one value per layer ({1}), not per cell: the row moves of commit keep them valid
        const bool cell_scale = (l.k_scale && ggml_nelements(l.k_scale) != 1) || (l.v_scale && ggml_nelements(l.v_scale) != 1);
        if (cell_scale || l.body || l.shared) {
            return "KV layout with per-cell side tensors";
        }
    }
    return nullptr;
}

bool llama_kv_cache::tree1seq_arm(llama_seq_id seq, const int32_t * parent, int32_t n_cols) {
    tree1.erase(seq);
    if (tree1seq_unsupported() || seq < 0 || (size_t) seq >= seq_to_stream.size() || n_cols < 1 || n_cols > GGML_TREE1SEQ_MAX_COLS || parent == nullptr || parent[0] != -1) {
        return false;
    }
    tree1seq_state t;
    t.parent.assign(parent, parent + n_cols);
    t.depth.assign(n_cols, 0);
    t.anc.assign(n_cols, 1);
    for (int32_t c = 1; c < n_cols; ++c) {
        const int32_t p = parent[c];
        if (p < 0 || p >= c) {
            return false;
        }
        t.depth[c] = t.depth[p] + 1;
        if (t.depth[c] > GGML_TREE1SEQ_MAX_DEPTH_KV) {
            return false;
        }
        t.anc[c]   = t.anc[p] | (uint64_t(1) << c);
    }
    while (t.n_chain < n_cols && parent[t.n_chain] == t.n_chain - 1) {
        t.n_chain++;
    }
    t.strm  = seq_to_stream[seq];
    t.armed = true;
    tree1[seq] = std::move(t);
    return true;
}

uint32_t llama_kv_cache::tree1seq_armed_cols() const {
    uint32_t mx = 0;
    for (const auto & [seq, t] : tree1) {
        if (t.armed) {
            mx = std::max<uint32_t>(mx, (uint32_t) t.parent.size());
        }
    }
    return mx;
}

llama_batch_allocr::seq_compat_fn llama_kv_cache::tree1seq_mix_compat(
        const llama_batch_allocr & balloc,
        uint32_t n_ubatch,
        std::vector<uint32_t> & seq_n,
        const llama_batch_allocr::seq_compat_fn & prev) const {
    bool any_armed = false;
    for (const auto & [seq, t] : tree1) {
        if (t.armed) {
            any_armed = true;
            break;
        }
    }
    if (!any_armed) {
        return prev;
    }
    seq_n.clear();
    const llama_batch & b = balloc.get_batch();
    for (int32_t i = 0; i < b.n_tokens; ++i) {
        for (int32_t k = 0; k < b.n_seq_id[i]; ++k) {
            const llama_seq_id s = b.seq_id[i][k];
            if (s >= 0) {
                if ((size_t) s >= seq_n.size()) {
                    seq_n.resize((size_t) s + 1, 0);
                }
                seq_n[(size_t) s]++;
            }
        }
    }
    return [this, &seq_n, n_ubatch, prev](llama_seq_id a, llama_seq_id b) {
        if (prev && !prev(a, b)) {
            return false;
        }
        if (a == b) {
            return true;
        }
        const bool ta = tree1seq_armed(a);
        const bool tb = tree1seq_armed(b);
        if (!ta && !tb) {
            return true;
        }
        const uint32_t na = (a >= 0 && (size_t) a < seq_n.size()) ? seq_n[(size_t) a] : 0u;
        const uint32_t nb = (b >= 0 && (size_t) b < seq_n.size()) ? seq_n[(size_t) b] : 0u;
        return na == nb && na > 0 && 2u * na <= n_ubatch;
    };
}

// one log line per reason and process: a declined tree falls back to its chain, which is a normal (slower) round
static void tree1seq_decline_note(const char * why) {
    static std::mutex mtx;
    static std::vector<std::string> seen;
    std::lock_guard<std::mutex> lock(mtx);
    if (std::find(seen.begin(), seen.end(), why) == seen.end()) {
        seen.emplace_back(why);
        LLAMA_LOG_WARN("[TREE1SEQ] declined: %s\n", why);
    }
}

// llama_decode entry (before any split): the tree is the LAST n_cols rows of seq in the batch, each in seq only, at
// column 0's position + depth. A batch that breaks that drops the arm (the plain decode then takes or refuses it).
void llama_kv_cache::tree1seq_check_batch(const llama_batch & batch) {
    for (auto it = tree1.begin(); it != tree1.end(); ) {
        tree1seq_state & t = it->second;
        if (!t.armed) {
            ++it;
            continue;
        }
        t.batch_checked = false;
        const llama_seq_id seq = it->first;
        std::vector<int32_t> rows;
        for (int32_t i = 0; i < batch.n_tokens; ++i) {
            for (int32_t k = 0; k < batch.n_seq_id[i]; ++k) {
                if (batch.seq_id[i][k] == seq) {
                    rows.push_back(i);
                    break;
                }
            }
        }
        if (rows.empty()) {
            ++it;
            continue; // the tree is in a later decode
        }
        const int32_t n = (int32_t) t.parent.size();
        const char * why = nullptr;
        int32_t   r0   = 0;
        llama_pos pos0 = -1;
        if ((int32_t) rows.size() < n) {
            why = "split (the tree spans llama_decode calls)";
        } else {
            r0   = (int32_t) rows.size() - n;
            pos0 = batch.pos[rows[r0]];
            for (int32_t c = 0; c < n && why == nullptr; ++c) {
                const int32_t i = rows[r0 + c];
                if (batch.n_seq_id[i] != 1) {
                    why = "a tree row is in more than one sequence";
                } else if (batch.pos[i] != pos0 + t.depth[c]) {
                    why = "a column's position is not column 0's + its depth";
                }
            }
        }
        if (why) {
            tree1seq_decline_note(why);
            it = tree1.erase(it);
            continue;
        }
        t.batch_checked = true;
        t.batch_pos0    = pos0;
        t.batch_n_pre   = (uint32_t) r0;
        ++it;
    }
}

// init_batch, after prepare placed every ubatch: map each column to its ubatch row and cell. A tree split across
// ubatches or on non-consecutive cells is declined: the mask still hides every non-ancestor column from each row
// (so the chain rows are exact), and commit then takes a chain prefix only (no K/V row moves).
void llama_kv_cache::tree1seq_plan(const std::vector<llama_ubatch> & ubatches, const slot_info_vec_t & sinfos) {
    for (auto it = tree1.begin(); it != tree1.end(); ) {
        tree1seq_state & t = it->second;
        t.planned = false;
        t.live    = false;
        if (!t.armed) {
            ++it;
            continue;
        }
        const llama_seq_id seq = it->first;
        std::vector<std::pair<size_t, int32_t>> rows; // (ubatch, row)
        for (size_t u = 0; u < ubatches.size(); ++u) {
            for (uint32_t i = 0; i < ubatches[u].n_tokens; ++i) {
                if (ubatches[u].n_seq_id[i] == 1 && ubatches[u].seq_id[i][0] == seq) {
                    rows.emplace_back(u, (int32_t) i);
                }
            }
        }
        if (rows.empty()) {
            ++it;
            continue;
        }
        const int32_t n = (int32_t) t.parent.size();
        if ((int32_t) rows.size() < n || sinfos.size() != ubatches.size()) {
            tree1seq_decline_note("split (the tree is not in this decode)");
            it = tree1.erase(it); // unreachable after tree1seq_check_batch
            continue;
        }
        t.col_ub.assign(n, 0);
        t.col_ubpos.assign(n, nullptr);
        t.col_cell.assign(n, 0);
        t.strm = seq_to_stream[seq];
        const size_t r0 = rows.size() - n;
        t.declined = nullptr;
        auto cell_at = [](const slot_info & si, uint32_t row, uint32_t & strm_out) -> uint32_t {
            uint32_t off = 0;
            for (uint32_t s = 0; s < si.n_stream(); ++s) {
                const uint32_t len = si.size_s(s);
                if (row < off + len) {
                    strm_out = si.strm[s];
                    return si.idxs[s][row - off];
                }
                off += len;
            }
            GGML_ABORT("TREE1SEQ: row %u out of range for slot_info", row);
        };
        for (int32_t c = 0; c < n; ++c) {
            const auto [u, i] = rows[r0 + c];
            uint32_t strm_c = 0;
            t.col_ub[c]    = i;
            t.col_ubpos[c] = ubatches[u].pos;
            t.col_cell[c]  = cell_at(sinfos[u], (uint32_t) i, strm_c);
            if (strm_c != t.strm && t.declined == nullptr) {
                t.declined = "tree column mapped to unexpected KV stream";
            }
        }
        t.cell0    = t.col_cell[0];
        t.pos0     = ubatches[rows[r0].first].pos[rows[r0].second];
        for (int32_t c = 1; c < n && t.declined == nullptr; ++c) {
            if (t.col_ubpos[c] != t.col_ubpos[0]) {
                t.declined = "split (the tree columns span ubatches: n_ubatch too small or other rows before it)";
            } else if (sj_kvarn.enabled() && t.col_cell[c] != t.cell0 + (uint32_t) c) {
                t.declined = "non-consecutive KV cells for the tree columns (fragmented cache)";
            }
        }
        if (!sj_kvarn.enabled() && t.declined == nullptr) {
            // plain KV (incl. --kv-unified and SWA ring wrap): commit compacts via t.col_cell[c] directly,
            // so columns only need distinct physical rows (no consecutive-cell requirement)
            for (int32_t c = 0; c < n && t.declined == nullptr; ++c) {
                const uint32_t rc = idx_ring_rows > 0 ? t.col_cell[c] % idx_ring_rows : t.col_cell[c];
                for (int32_t j = 0; j < c; ++j) {
                    const uint32_t rj = idx_ring_rows > 0 ? t.col_cell[j] % idx_ring_rows : t.col_cell[j];
                    if (rc == rj) {
                        t.declined = "duplicate KV cell for tree columns";
                        break;
                    }
                }
            }
        }
        if (sj_kvarn.enabled() && t.declined == nullptr) {
            // an F16 sink mirror holds pre-quantization sink rows only for cells < sink, so a tree straddling
            // sink cannot move ring columns (>= sink) into sink slots bit-identically
            if (sj_kvarn_hkv_local && sj_kvarn.sink_type == GGML_TYPE_F16 && t.cell0 < sj_kvarn.sink) {
                // LLAMA_TSPLIT_SJKV_HEADS: the F16 sink rows are packed per device; the in-sink column move is not ported
                t.declined = "SJ-KVaRN tree inside the F16 sink with LLAMA_TSPLIT_SJKV_HEADS (per-device sink rows)";
            } else if (sj_kvarn.sink_type == GGML_TYPE_F16 && t.cell0 < sj_kvarn.sink && t.cell0 + (uint32_t) n > sj_kvarn.sink) {
                t.declined = "SJ-KVaRN tree straddles the F16 sink boundary";
            } else if ((uint32_t) n > sj_kvarn_cap) {
                t.declined = "SJ-KVaRN tree exceeds ring capacity";
            }
        }
        if (t.declined) {
            tree1seq_decline_note(t.declined);
        }
        t.sj_pre_valid = false;
        t.planned = true;
        t.live    = true;
        ++it;
    }
}

void llama_kv_cache::tree1seq_sj_capture_pre(const slot_info & sinfo, const llama_ubatch & ubatch) {
    if (!sj_kvarn.enabled() || tree1.empty() || sinfo.empty() || sinfo.idxs.empty()) {
        return;
    }
    for (auto & [seq, t] : tree1) {
        if (t.armed && t.planned && !t.sj_pre_valid && !t.col_ubpos.empty() && ubatch.pos == t.col_ubpos[0]) {
            uint32_t s_idx = UINT32_MAX;
            for (uint32_t s = 0; s < sinfo.n_stream(); ++s) {
                if (sinfo.strm[s] == t.strm && !sinfo.idxs[s].empty()) {
                    s_idx = s;
                    break;
                }
            }
            if (s_idx == UINT32_MAX) {
                continue;
            }
            const auto & st = sj_kvarn_st[t.strm];
            t.sj_pre_B        = st.B;
            t.sj_pre_draining = st.draining;
            t.sj_ub_pos0      = sinfo.idxs[s_idx][0];
            t.sj_n_pre        = t.cell0 >= t.sj_ub_pos0 ? t.cell0 - t.sj_ub_pos0 : 0u;
            t.sj_pre_valid    = true;
        }
    }
}

void llama_kv_cache::tree1seq_record(const slot_info & sinfo, const llama_ubatch & ubatch) {
    GGML_UNUSED(sinfo); // tree1seq_plan mapped the cells of every ubatch
    for (auto & [seq, t] : tree1) {
        if (t.armed && t.planned && ubatch.pos == t.col_ubpos.back()) {
            t.armed         = false; // the last ubatch with tree columns is in: commit may follow
            t.batch_checked = false;
            t.recorded      = true;
        }
    }
}

// keyed to the ubatches of the running decode (not to the last applied one): INKB1's all-up-front apply and a
// reserve graph built after the decode both see the right answer
bool llama_kv_cache::tree1seq_live(const llama_ubatch * ubatch) const {
    for (const auto & [seq, t] : tree1) {
        if (t.live && ubatch && std::find(t.col_ubpos.begin(), t.col_ubpos.end(), ubatch->pos) != t.col_ubpos.end()) {
            return true;
        }
    }
    return false;
}

bool llama_kv_cache::tree1seq_get_live(const llama_ubatch * ubatch, tree1seq_view & out) const {
    if (ubatch == nullptr) {
        return false;
    }
    for (const auto & [seq, t] : tree1) {
        if (!t.live || t.parent.empty() || t.col_ubpos.size() != t.parent.size()) {
            continue;
        }
        bool all_here = true;
        for (const llama_pos * p : t.col_ubpos) {
            if (p != ubatch->pos) {
                all_here = false;
                break;
            }
        }
        if (all_here) {
            out.seq      = seq;
            out.pos0     = t.pos0;
            out.parent   = t.parent.data();
            out.depth    = t.depth.data();
            out.col_ub   = t.col_ub.data();
            out.col_cell = t.col_cell.data();
            out.n_cols   = (int32_t) t.parent.size();
            return true;
        }
    }
    return false;
}

llama_pos llama_kv_cache::tree1seq_pos0(llama_seq_id seq) const {
    auto it = tree1.find(seq);
    return it != tree1.end() && it->second.recorded ? it->second.pos0 : -1;
}

void llama_kv_cache::tree1seq_set_declined(llama_seq_id seq, const char * why) {
    auto it = tree1.find(seq);
    if (it != tree1.end() && it->second.declined == nullptr) {
        it->second.declined = why;
    }
}

void llama_kv_cache::tree1seq_end(const std::vector<llama_ubatch> & ubatches) {
    for (auto & [seq, t] : tree1) {
        for (const auto & ub : ubatches) {
            if (t.live && std::find(t.col_ubpos.begin(), t.col_ubpos.end(), ub.pos) != t.col_ubpos.end()) {
                t.live = false;
            }
        }
    }
}

void llama_kv_cache::tree1seq_b1_decline() {
    for (auto & [seq, t] : tree1) {
        if (t.live && t.declined == nullptr) {
            t.declined = "INKB1 replay (every ubatch applied up front)";
            tree1seq_decline_note(t.declined);
        }
    }
}

void llama_kv_cache::tree1seq_patch_mask(ggml_tensor * dst, const llama_ubatch * ubatch) const {
    GGML_ASSERT(dst->ne[2] == 1 && "TREE1SEQ: mask broadcast over heads");
    if (llama_kq_mask_device_enabled() || llama_nk_dev_mask_enabled()) {
        kq_mask_deferred_drop(dst);
    }
    const int64_t n_kv  = dst->type == GGML_TYPE_I32 ? (int64_t) dst->op_params[0] : dst->ne[0];
    const int64_t n_tps = dst->ne[1];
    const ggml_fp16_t drop16 = ggml_fp32_to_fp16(-INFINITY);
    for (const auto & [seq, t] : tree1) {
        if (!t.live || ubatch == nullptr) {
            continue;
        }
        const int32_t n = (int32_t) t.parent.size();
        for (int32_t ci = 0; ci < n; ++ci) {
            if (t.col_ubpos[ci] != ubatch->pos) {
                continue; // a column of another ubatch (declined split)
            }
            const int64_t r     = t.col_ub[ci];
            const int64_t s_idx = r / n_tps;
            const int64_t r_loc = r % n_tps;
            GGML_ASSERT(s_idx >= 0 && s_idx < dst->ne[3]);
            char * row = (char *) dst->data + (size_t) s_idx * dst->nb[3] + (size_t) r_loc * dst->nb[1];
            for (int32_t cj = 1; cj < n; ++cj) {
                const int64_t cell = (int64_t) t.col_cell[cj];
                if ((t.anc[ci] >> cj & 1) || cell >= n_kv) {
                    continue;
                }
                switch (dst->type) {
                    case GGML_TYPE_I32: ((uint32_t *) row)[cell / 32] &= ~(uint32_t(1) << (cell % 32)); break;
                    case GGML_TYPE_F16: ((ggml_fp16_t *) row)[cell] = drop16; break;
                    case GGML_TYPE_F32: ((float *) row)[cell] = -INFINITY; break;
                    default: GGML_ABORT("TREE1SEQ: mask type %s", ggml_type_name(dst->type));
                }
            }
        }
    }
}

void llama_kv_cache::tree1seq_async_sync() const {
    if (tree1_async_backends.empty()) {
        return;
    }
    for (ggml_backend_t be : tree1_async_backends) {
        ggml_backend_synchronize(be);
    }
    tree1_async_backends.clear();
}

void llama_kv_cache::tree1seq_compact_rows(
        llama_context               * lctx,
        uint32_t                      strm,
        const std::vector<uint32_t> & src_rows,
        const std::vector<uint32_t> & dst_rows,
        bool                          move_f16_sink) {
    GGML_ASSERT(src_rows.size() == dst_rows.size());
    GGML_ASSERT(strm < n_stream);
    if (src_rows.empty()) {
        return;
    }
    if (shared_mirror_refs > 0) {
        // tree commit moves KV rows outside apply_ubatch: the mirrors must re-copy the destinations
        if (sj_kvarn.enabled()) {
            shared_mirror_mark_all(); // ring rows are not cell indices
        } else {
            for (auto & sub : shared_mirror_subs) {
                if (sub.active && !sub.dirty_all) {
                    for (const uint32_t r : dst_rows) {
                        sub.rows.emplace_back(strm, r);
                    }
                }
            }
        }
    }

    struct compact_group {
        std::vector<ggml_tensor *> tensors;
        std::vector<size_t>        base_offs;
        std::vector<size_t>        row_bytes;
    };
    std::map<ggml_backend_t, compact_group> groups;
    for (const auto & l : layers) {
        for (ggml_tensor * x : { l.k, l.v }) {
            if (x == nullptr || x->buffer == nullptr) {
                continue;
            }
            const size_t strm_off = (size_t) strm * x->nb[2];
            ggml_backend_t be = lctx != nullptr ? lctx->sj_kvarn_backend(x->buffer) : nullptr;
            auto & g = groups[be];
            g.tensors.push_back(x);
            g.base_offs.push_back(strm_off);
            g.row_bytes.push_back(x->nb[1]);
            if (move_f16_sink) {
                if (sj_kvarn_hkv_local) {
                    GGML_ABORT("LLAMA_TSPLIT_SJKV_HEADS=1: tree commit inside the F16 sink reached commit (the plan declines it)");
                }
                // when cell0 + n_cols <= sink, sj_kvarn_ring_row(cell) == cell for both staging and F16 sink
                g.tensors.push_back(x);
                g.base_offs.push_back(strm_off + (size_t) (sj_kvarn.sink + sj_kvarn_cap) * x->nb[1]);
                g.row_bytes.push_back((size_t) x->ne[0] * sizeof(ggml_fp16_t));
            }
        }
    }

    using compact_fn_t = bool (*)(
            ggml_backend_t, ggml_tensor * const *, const size_t *, const size_t *,
            int, const uint32_t *, const uint32_t *, int);

    const char * host_env = getenv("LLAMA_TREE1SEQ_COMPACT_HOST");
    const bool force_host = host_env != nullptr && atoi(host_env) != 0;

    std::vector<uint8_t> buf;
    for (auto & [be, g] : groups) {
        bool ok = false;
        if (!force_host && be != nullptr) {
            ggml_backend_dev_t dev = ggml_backend_get_device(be);
            auto compact_fn = dev != nullptr
                ? (compact_fn_t) ggml_backend_reg_get_proc_address(
                        ggml_backend_dev_backend_reg(dev), "ggml_backend_cuda_sj_kvarn_compact_rows")
                : nullptr;
            if (compact_fn != nullptr) {
                ok = compact_fn(be, g.tensors.data(), g.base_offs.data(), g.row_bytes.data(),
                        (int) g.tensors.size(), src_rows.data(), dst_rows.data(), (int) src_rows.size());
                if (ok && std::find(tree1_async_backends.begin(), tree1_async_backends.end(), be) == tree1_async_backends.end()) {
                    tree1_async_backends.push_back(be);
                }
            }
        }
        if (!ok) {
            if (be != nullptr) {
                ggml_backend_synchronize(be);
                auto it = std::find(tree1_async_backends.begin(), tree1_async_backends.end(), be);
                if (it != tree1_async_backends.end()) {
                    tree1_async_backends.erase(it);
                }
            }
            for (size_t i = 0; i < g.tensors.size(); ++i) {
                ggml_tensor * x = g.tensors[i];
                const size_t base = g.base_offs[i];
                const size_t rb   = g.row_bytes[i];
                buf.resize(rb);
                for (size_t m = 0; m < src_rows.size(); ++m) {
                    ggml_backend_tensor_get(x, buf.data(), base + (size_t) src_rows[m] * rb, rb);
                    ggml_backend_tensor_set(x, buf.data(), base + (size_t) dst_rows[m] * rb, rb);
                }
            }
        }
    }
}

bool llama_kv_cache::tree1seq_commit(llama_seq_id seq, const int32_t * path_cols, int32_t n, llama_context * lctx) {
    llama_hydra_read_dev_guard hydra_read_guard(llama_hydra_active(model) ? seq : -1);
    auto it = tree1.find(seq);
    if (it == tree1.end() || !it->second.recorded || n < 1 || path_cols == nullptr || path_cols[0] != 0) {
        return false;
    }
    const tree1seq_state t = std::move(it->second);
    tree1.erase(it);
    const int32_t n_cols = (int32_t) t.parent.size();
    if (n > n_cols) {
        return false;
    }
    for (int32_t d = 1; d < n; ++d) {
        if (path_cols[d] <= 0 || path_cols[d] >= n_cols || t.parent[path_cols[d]] != path_cols[d - 1]) {
            return false;
        }
    }
    const uint32_t strm = t.strm;
    auto & cells = v_cells[strm];

    if (t.declined) {
        // declined tree: the chain columns already sit at their positions; free every column past the kept prefix.
        // Only a chain prefix is exact here: a branch path is refused, and the tree cells are freed all the same
        // (the caller drops those positions and decodes them again).
        bool chain = n <= t.n_chain;
        for (int32_t d = 0; d < n && chain; ++d) {
            chain = path_cols[d] == d;
        }
        const int32_t keep = chain ? n : 1;
        for (int32_t c = keep; c < n_cols; ++c) {
            const uint32_t i = t.col_cell[c];
            if (!cells.is_empty(i) && cells.seq_has(i, seq)) {
                cells.rm(i);
                invalidate_idx_ring_cell(strm, i);
                v_heads[strm] = std::min<uint32_t>(v_heads[strm], i);
            }
        }
        if (sj_kvarn.enabled()) {
            const uint32_t new_end = t.cell0 + (uint32_t) keep;
            auto & st = sj_kvarn_st[strm];
            v_heads[strm] = std::min<uint32_t>(v_heads[strm], new_end);
            if (st.B > sj_kvarn.sink && st.B > new_end) {
                const bool ok = sj_kvarn_truncate_body(strm, new_end);
                GGML_ASSERT(ok);
            } else if (t.sj_pre_valid && chain && t.col_ubpos[0] == t.col_ubpos.back() && st.B_pending == st.B) {
                uint32_t B_chain = 0;
                bool draining_chain = false;
                sj_kvarn_step_seal(t.sj_pre_B, t.sj_pre_draining, t.sj_ub_pos0, t.sj_n_pre + (uint32_t) keep, B_chain, draining_chain);
                if (B_chain <= st.B) {
                    if (sj_kvarn_paged && B_chain < st.B) {
                        sj_kvarn_release_groups(strm, (B_chain - sj_kvarn.sink) / sj_kvarn.group);
                    }
                    st.B         = B_chain;
                    st.B_pending = B_chain;
                    st.B_prev    = t.sj_pre_B;
                    st.draining  = draining_chain;
                }
            }
            st.N        = new_end;
            st.exact_at = -1;
        }
        return chain;
    }

    if (sj_kvarn.enabled()) {
        auto & st = sj_kvarn_st[strm];
        GGML_ASSERT(st.B_pending == st.B);
        const bool move_f16_sink = sj_kvarn.sink_type == GGML_TYPE_F16 &&
                t.cell0 + (uint32_t) n_cols <= sj_kvarn.sink;
        std::vector<uint32_t> src_rows;
        std::vector<uint32_t> dst_rows;
        src_rows.reserve((size_t) n);
        dst_rows.reserve((size_t) n);
        for (int32_t d = 1; d < n; ++d) {
            if (path_cols[d] == d) {
                continue;
            }
            src_rows.push_back(sj_kvarn_ring_row(t.cell0 + (uint32_t) path_cols[d]));
            dst_rows.push_back(sj_kvarn_ring_row(t.cell0 + (uint32_t) d));
        }
        tree1seq_compact_rows(lctx, strm, src_rows, dst_rows, move_f16_sink);
        if (!src_rows.empty()) {
            lsa_idx_invalidate("tree1seq_commit", (int32_t) strm); // rows moved: the LSA index/means of these cells are stale
        }

        std::vector<llama_kv_cell_ext> ext(n);
        for (int32_t d = 1; d < n; ++d) {
            ext[d] = cells.ext_get(t.cell0 + (uint32_t) path_cols[d]);
        }
        for (int32_t c = 1; c < n_cols; ++c) {
            const uint32_t i = t.cell0 + (uint32_t) c;
            if (!cells.is_empty(i)) {
                cells.rm(i);
            }
        }
        for (int32_t d = 1; d < n; ++d) {
            const uint32_t i = t.cell0 + (uint32_t) d;
            cells.pos_set(i, t.pos0 + d);
            cells.ext_set(i, ext[d]);
            cells.seq_add(i, seq);
        }
        const uint32_t new_end = t.cell0 + (uint32_t) n;
        v_heads[strm] = new_end;
        if (t.sj_pre_valid) {
            uint32_t B_chain = 0;
            bool draining_chain = false;
            sj_kvarn_step_seal(t.sj_pre_B, t.sj_pre_draining, t.sj_ub_pos0, t.sj_n_pre + (uint32_t) n, B_chain, draining_chain);
            GGML_ASSERT(B_chain <= st.B);
            if (sj_kvarn_paged && B_chain < st.B) {
                sj_kvarn_release_groups(strm, (B_chain - sj_kvarn.sink) / sj_kvarn.group);
            }
            st.B         = B_chain;
            st.B_pending = B_chain;
            st.B_prev    = t.sj_pre_B;
            st.draining  = draining_chain;
        }
        st.N        = new_end;
        st.exact_at = -1;
        return true;
    }

    // K/V rows: depth d takes column path_cols[d] (>= d, rising along the path: in-place safe in increasing d)
    std::vector<uint32_t> src_rows;
    std::vector<uint32_t> dst_rows;
    src_rows.reserve((size_t) n);
    dst_rows.reserve((size_t) n);
    for (int32_t d = 1; d < n; ++d) {
        if (path_cols[d] == d) {
            continue;
        }
        src_rows.push_back(idx_ring_rows > 0 ? t.col_cell[path_cols[d]] % idx_ring_rows : t.col_cell[path_cols[d]]); // per-column cells (multi-slot / ring wrap: not consecutive)
        dst_rows.push_back(idx_ring_rows > 0 ? t.col_cell[d] % idx_ring_rows : t.col_cell[d]);
    }
    tree1seq_compact_rows(lctx, strm, src_rows, dst_rows, /*move_f16_sink=*/ false);
    if (!src_rows.empty()) {
        lsa_idx_invalidate("tree1seq_commit", (int32_t) strm); // rows moved: the LSA index/means of these cells are stale
    }

    // cell metadata: free every tree cell but column 0, then put the path back at depths 1..n-1
    std::vector<llama_kv_cell_ext> ext(n);
    for (int32_t d = 1; d < n; ++d) {
        ext[d] = cells.ext_get(t.col_cell[path_cols[d]]);
    }
    for (int32_t c = 1; c < n_cols; ++c) {
        const uint32_t i = t.col_cell[c];
        if (!cells.is_empty(i)) {
            cells.rm(i);
        }
        invalidate_idx_ring_cell(strm, i);
    }
    for (int32_t d = 1; d < n; ++d) {
        const uint32_t i = t.col_cell[d];
        cells.pos_set(i, t.pos0 + d);
        cells.ext_set(i, ext[d]);
        cells.seq_add(i, seq);
        mark_idx_ring_cell(strm, i);
    }
    for (int32_t c = n; c < n_cols; ++c) {
        v_heads[strm] = std::min<uint32_t>(v_heads[strm], t.col_cell[c]);
    }
    return true;
}

bool llama_kv_cache::ahead_can_stage(llama_seq_id seq_id, llama_pos base_pos, int32_t n_extra) const {
    if (seq_id != 0 || base_pos < 0 || n_extra < 1 || n_stream != 1 || v_cells.empty() ||
            cow_forked || kv_stream_runtime.runtime != nullptr || idx_ring_rows > 0 ||
            !tree1.empty() || n_swa > 0) {
        return false;
    }
    const auto & cells = v_cells[0];
    if ((int64_t) base_pos + (int64_t) n_extra > (int64_t) cells.size()) {
        return false;
    }
    if (cells.get_has_shift() || cells.get_used() != (uint32_t) base_pos || cells.used_max_p1() != (uint32_t) base_pos) {
        return false;
    }
    // find_slot() starts at v_heads[0] unless it is more than 2*n_tokens past the used count: a head in
    // (base_pos, base_pos + 2*n_rows] would place the staging rows off base_pos, so the GPU mask / scratch_cell
    // (cell == pos) would not match the written cells (silent draft KV corruption; SJ-KVaRN asserts instead).
    if (v_heads[0] > (uint32_t) base_pos) {
        return false;
    }
    if (base_pos > 0) {
        if (!cells.seq_covers_used(seq_id) ||
                cells.seq_pos_min(seq_id) != 0 ||
                cells.seq_pos_max(seq_id) != base_pos - 1 ||
                cells.pos_get(0) != 0 ||
                cells.pos_get((uint32_t) (base_pos - 1)) != base_pos - 1 ||
                !cells.is_prefix_pos_ordered((uint32_t) base_pos)) {
            return false;
        }
    }
    for (int32_t i = 0; i < n_extra; ++i) {
        if (!cells.is_empty((uint32_t) (base_pos + i))) {
            return false;
        }
    }
    if (sj_kvarn.enabled()) {
        if (sj_kvarn_st.empty() || has_sj_kvarn_maintenance()) {
            return false;
        }
        const auto & st = sj_kvarn_st[0];
        if ((uint32_t) base_pos < sj_kvarn.sink ||
                (uint32_t) base_pos < st.B ||
                st.B_pending != st.B ||
                st.draining ||
                st.N != (uint32_t) base_pos ||
                ((uint32_t) base_pos - st.B) + (uint32_t) n_extra >= sj_kvarn_cap) {
            return false;
        }
        // Speculative staging runs decode(b) and immediately rolls back CPU KV metadata via seq_rm(),
        // so the staged batch must not trigger a seal (handles both fixed-tail tail_max == 0 and adaptive tail).
        uint32_t B_next        = st.B;
        bool     draining_next = st.draining;
        sj_kvarn_step_seal(st.B, st.draining, (uint32_t) base_pos, (uint32_t) n_extra, B_next, draining_next);
        if (B_next != st.B || draining_next) {
            return false;
        }
    }
    return true;
}

bool llama_kv_cache::ahead_commit_rows(llama_seq_id seq_id, llama_pos base_pos, int32_t n_keep_catchup,
        int32_t scratch_cell, bool keep_draft_row, llama_context * lctx) {
    if (n_keep_catchup < 1 || (keep_draft_row && scratch_cell < base_pos + n_keep_catchup)) {
        return false;
    }
    const int32_t total = n_keep_catchup + (keep_draft_row ? 1 : 0);
    if (!ahead_can_stage(seq_id, base_pos, total)) {
        return false;
    }
    const int32_t dst_draft_cell = base_pos + n_keep_catchup;
    if (keep_draft_row && scratch_cell != dst_draft_cell) {
        if ((uint32_t) scratch_cell >= v_cells[0].size()) {
            return false;
        }
        const uint32_t src_row = sj_kvarn.enabled()
                ? sj_kvarn_ring_row((uint32_t) scratch_cell)
                : (uint32_t) scratch_cell;
        const uint32_t dst_row = sj_kvarn.enabled()
                ? sj_kvarn_ring_row((uint32_t) dst_draft_cell)
                : (uint32_t) dst_draft_cell;
        if (src_row != dst_row) {
            const std::vector<uint32_t> src_rows = { src_row };
            const std::vector<uint32_t> dst_rows = { dst_row };
            tree1seq_compact_rows(lctx, 0u, src_rows, dst_rows, /*move_f16_sink=*/ false);
            lsa_idx_invalidate("ahead_commit_rows");
        }
    }
    auto & cells = v_cells[0];
    for (int32_t i = 0; i < total; ++i) {
        const uint32_t cell = (uint32_t) (base_pos + i);
        cells.pos_set(cell, base_pos + i);
        cells.seq_add(cell, seq_id);
        mark_idx_ring_cell(0, cell);
    }
    const uint32_t new_end = (uint32_t) (base_pos + total);
    v_heads[0] = new_end;
    if (sj_kvarn.enabled()) {
        auto & st = sj_kvarn_st[0];
        st.N        = new_end;
        st.exact_at = -1;
        st.row_hi   = std::max(st.row_hi, new_end);
        if (new_end > sj_kvarn_cap) {
            st.ring_lo = std::max(st.ring_lo, new_end - sj_kvarn_cap); // as apply_ubatch: these rows did not go through it
        }
    }
    return true;
}

bool llama_tree1seq_armed(const llama_memory_i * mem, llama_seq_id seq) {
    if (const auto * kv = dynamic_cast<const llama_kv_cache *>(mem)) {
        return kv->tree1seq_armed(seq);
    }
    if (const auto * iswa = dynamic_cast<const llama_kv_cache_iswa *>(mem)) {
        return iswa->tree1seq_armed(seq);
    }
    if (const auto * hyb = dynamic_cast<const llama_memory_hybrid *>(mem)) {
        return hyb->tree1seq_armed(seq);
    }
    return false;
}

void llama_tree1seq_check_batch(const llama_memory_i * mem, const llama_batch & batch) {
    // the memory module is the context's (non-const) one; the batch allocator only holds a const view of it
    if (auto * kv = const_cast<llama_kv_cache *>(dynamic_cast<const llama_kv_cache *>(mem))) {
        kv->tree1seq_check_batch(batch);
        return;
    }
    if (auto * iswa = const_cast<llama_kv_cache_iswa *>(dynamic_cast<const llama_kv_cache_iswa *>(mem))) {
        iswa->tree1seq_check_batch(batch);
        return;
    }
    if (auto * hyb = const_cast<llama_memory_hybrid *>(dynamic_cast<const llama_memory_hybrid *>(mem))) {
        hyb->tree1seq_check_batch(batch);
    }
}
