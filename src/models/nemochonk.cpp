#include "../llama-head-tiers.h"
#include "models.h"
#include "../../ggml/src/ggml-sparse-mqa.h" // ggml_smqa_dims_ok_impl: the op's size limits, shared with the validator
#include "ggml-nano-q8mv.h"
#include "llama-ext.h"
#include "ggml-gpu-mask.h"
#include "llama-memory-hybrid-idx.h"
#include "llama-memory-recurrent.h"
#include "llama-moe-cache.h"
#include "llama-moe-og-exact.h"
#include "ggml-moe-onegraph.h"
#include "ggml-top-k-mr.h"
#include "ggml-defaults.h"
#include "llama-nano-draft-shortlist.h"

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <mutex>

// Mistral 5 NemoChonk. Ported by hand from the upstream NemoChonk pull requests (MIT; Xuan Son Nguyen, Theophile Lafargue)
// and adapted to this tree: the sparse attention path follows qwen4exp's store / SJ-KVaRN / attention sequence, the MoE
// cache, RAM tier and hot/cold buckets are reached through the generic build_moe_ffn. UNCOMPILED beyond -fsyntax-only.
//
// LLAMA_M5_GDP_FUSED=1 (default 0, chosen at load because it sizes the recurrent state): linear attention runs the fused
// ggml_gdp_net op of lane M5-GDP. It needs the op in ggml; define LLAMA_M5_HAVE_GDP_NET (models.h) once that branch is merged.

static bool nc_gdp_fused_requested() {
    const char * e = getenv("LLAMA_M5_GDP_FUSED");
    return e != nullptr && e[0] != '\0' && strcmp(e, "0") != 0;
}

static bool nc_gdp_tapefold_requested() {
    const char * e = getenv("LLAMA_M5_GDP_TAPEFOLD");
    return e != nullptr && e[0] != '\0' && strcmp(e, "0") != 0;
}

// LLAMA_M5_SMQA (default 1; =0 or LLAMA_DEFAULTS=legacy off): sparse MQA op for the 8 sparse attention layers (lane M5-ATTN, wired by M5-WIRE-ATTN).
// Strict values: unset/"" = 1 (0 under LLAMA_DEFAULTS=legacy), "0" = off, "1" = decode/draft (<= 8 tokens/stream, single & multi-stream), "2" = decode + prefill. Any other value warns once and stays off.
static int nc_smqa_mode() {
    const char * e = getenv("LLAMA_M5_SMQA");
    if (e == nullptr || e[0] == '\0') {
        return ggml_defaults_legacy() ? 0 : 1;
    }
    if (strcmp(e, "0") == 0) {
        return 0;
    }
    if (strcmp(e, "1") == 0) {
        return 1;
    }
    if (strcmp(e, "2") == 0) {
        return 2;
    }
    static std::atomic<int> n_bad{-1};
    if (llama_log_once(n_bad)) {
        LLAMA_LOG_WARN("%s: [M5-WIRE-ATTN] ignoring invalid LLAMA_M5_SMQA='%s' (expected 0, 1, or 2); staying off\n", __func__, e);
    }
    return 0;
}

static bool nc_smqa_width_once(uint32_t bit) {
    static std::mutex mtx;
    static int eng_epoch = -1;
    static uint32_t eng_mask = 0;
    const int epoch = ggml_log_once_epoch();
    std::lock_guard<std::mutex> lock(mtx);
    if (eng_epoch != epoch) {
        eng_epoch = epoch;
        eng_mask = 0;
    }
    const bool first = (eng_mask & bit) == 0;
    eng_mask |= bit;
    return first;
}

static bool nc_smqa_reason_once(const char * why) {
    static std::mutex mtx;
    static int seen_epoch = -1;
    static const char * seen[24];
    static size_t n_seen = 0;
    const int epoch = ggml_log_once_epoch();
    std::lock_guard<std::mutex> lock(mtx);
    if (seen_epoch != epoch) {
        seen_epoch = epoch;
        n_seen = 0;
    }
    for (size_t i = 0; i < n_seen; ++i) {
        if (seen[i] == why || strcmp(seen[i], why) == 0) {
            return false;
        }
    }
    if (n_seen < sizeof(seen) / sizeof(seen[0])) {
        seen[n_seen++] = why;
        return true;
    }
    return false;
}

static bool nc_fuse_tail_enabled() {
    static const bool on = [] {
        const char * e = getenv("LLAMA_NANO_FUSE_TAIL");
        if (e == nullptr || e[0] == '\0') {
            return false;
        }
        char * end = nullptr;
        const long v = strtol(e, &end, 10);
        if (end != e && *end == '\0') {
            return v != 0;
        }
        auto eq_ci = [](const char * a, const char * b) -> bool {
            while (*a != '\0' && *b != '\0') {
                const char ca = (*a >= 'A' && *a <= 'Z') ? (char) (*a - 'A' + 'a') : *a;
                if (ca != *b) {
                    return false;
                }
                ++a;
                ++b;
            }
            return *a == '\0' && *b == '\0';
        };
        return eq_ci(e, "true") || eq_ci(e, "yes") || eq_ci(e, "on");
    }();
    return on;
}

// Structural fingerprint of Mistral 5 NemoChonk Nano (shared with Unit A for clean integration;
// excludes Flash, which has 8 indexer heads and larger hidden/layer/SSM geometry, and any unrelated variant).
static bool nc_is_nano_variant(const llama_hparams & hparams) {
    return hparams.n_embd == 3072 &&
           hparams.n_layer() == 40 &&
           hparams.n_head() == 16 &&
           hparams.n_embd_head_k() == 256 &&
           hparams.dsv4_hc_mult == 3 &&
           hparams.indexer_n_head == 4 &&
           hparams.ssm_n_group == 24 &&
           hparams.ssm_d_inner == 1536 &&
           hparams.moe_latent_size == 768 &&
           hparams.n_expert == 512;
}

bool llama_model_nano_hc_tail_enabled(const llama_model * model) {
    return model && model->arch == LLM_ARCH_NEMOCHONK && nc_fuse_tail_enabled() && nc_is_nano_variant(model->hparams);
}

static bool nc_mtp_narrow_requested(const llm_graph_params & params) {
    const auto & cp = params.cparams;
    if (params.gtype != LLM_GRAPH_TYPE_DECODER_MTP || params.n_outputs != 0 || params.ubatch.n_tokens == 0 ||
            cp.embeddings || cp.mtp_chain || cp.training || (cp.embeddings_nextn && !cp.embeddings_nextn_masked)) {
        return false;
    }
    const char * e = getenv("LLAMA_NANO_MTP_NARROW");
    if (e == nullptr || e[0] == '\0') {
        e = getenv("LLAMA_MTP_NARROW");
    }
    if (e != nullptr && e[0] != '\0') {
        return strcmp(e, "0") != 0 && atoi(e) != 0;
    }
    return !ggml_defaults_legacy() && cp.n_seq_max == 1;
}

// DSA prefill indexer path (LLAMA_NANO_IDX_PREFILL, default ON; =0 or LLAMA_DEFAULTS=legacy disables):
//   1. Causal dead-tile skipping via compact I32 [2, n_tok_s, 1, n_stream] range mask (mrange) instead of dense F16 mask
//   2. Sub-tiled score + top-k (LLAMA_NANO_IDX_TILE, default 32 rows) + 1-bit packed selection mask (saves ~3 GiB @ 512K)
//   3. Batched multi-pass histogram radix top-2048 with exact lowest-column tie-breaking
// Prefill-only cutoff (n_tok_s > 16): aligned with SJ_KVARN_ROWSPLIT_MAX=16 in ggml/src/ggml-cuda/fattn.cu for default
// single-stream routing (opt-in GGML_SJKVARN_MU_SPLIT / GGML_SJKVARN_DIRECT_VERIFY expand packed masks cleanly). At
// n_tok_s <= 16, SJ-KVaRN 4/4 decode/rowsplit requires F16 masks, GPU-resident mrange triggers sync_before_set_inputs()
// host sync, and radix_hint routes n_kv > 16384 through 4-launch topk_hist_direct instead of Nano's decode top-k path.
static constexpr int64_t NC_IDX_PREFILL_MIN_TOKENS = 16;

static bool nc_idx_prefill_enabled() {
    const char * e = getenv("LLAMA_NANO_IDX_PREFILL");
    if (e != nullptr && e[0] != '\0') {
        return atoi(e) != 0;
    }
    return !ggml_defaults_legacy();
}

static bool nc_idx_prefill_active(int64_t n_tok_s) {
    return nc_idx_prefill_enabled() && n_tok_s > NC_IDX_PREFILL_MIN_TOKENS;
}

static int64_t nc_idx_prefill_tile(int64_t n_kv, int64_t n_stream, bool b1_slice) {
    const char * e = getenv("LLAMA_NANO_IDX_TILE");
    if (e != nullptr && e[0] != '\0') {
        char * end = nullptr;
        const long v = strtol(e, &end, 10);
        if (end != e && *end == '\0' && v >= 1) {
            return std::max<int64_t>((int64_t) 16, std::min<int64_t>((int64_t) v, 4096));
        }
        return 32;
    }
    const char * adapt_e = getenv("LLAMA_NANO_IDX_ADAPT_TILE");
    const bool adapt_on = (adapt_e != nullptr && adapt_e[0] != '\0')
            ? (atoi(adapt_e) != 0)
            : !ggml_defaults_legacy();
    if (!adapt_on) {
        return 32;
    }
    // Size the indexer score sub-tile adaptively so [n_kv, tile, 1, n_stream] F32 stays bounded while collapsing
    // 1,187-node tile=32 graphs and routing tile > 32 to single-launch 11-bit histogram Top-K (zero pool scratch).
    // B1 slices run with MoE cache suspended (128 MiB -> tile=256 @ 104K, 512 @ 64K, 64 @ 512K);
    // normal/reserve/small-card graphs keep a 32 MiB budget (tile=32 @ >=200K -> zero extra reserve VRAM).
    const int64_t budget_bytes = b1_slice ? (128LL << 20) : (32LL << 20);
    const int64_t row_bytes    = std::max<int64_t>(1, n_kv) * std::max<int64_t>(1, n_stream) * (int64_t) sizeof(float);
    const int64_t raw_rows     = budget_bytes / row_bytes;
    const int64_t rounded      = (raw_rows / 32) * 32;
    return std::max<int64_t>((int64_t) 32, std::min<int64_t>(rounded, 512));
}

static bool nc_idx_want_mrange(
        const llama_memory_hybrid_idx_context * mctx,
        const llama_ubatch                    & ubatch,
        const llama_cparams                   & cparams,
        uint32_t                                indexer_top_k,
        int64_t                                 d,
        int64_t                                 h,
        bool                                    mtp_ahead_active,
        bool                                    is_reserve) {
    if (mtp_ahead_active || cparams.training || !cparams.causal_attn ||
            !cparams.fused_lid || !llama_nc_indexer_fused_ok(d, h) || mctx == nullptr ||
            mctx->get_idx() == nullptr || mctx->get_attn() == nullptr) {
        return false;
    }
    // Unified single-stream KV with multiple slots (n_seq_max > 1) can serve interleaved multi-sequence batches
    // that fall back to the dense mask; decline mrange so reserve sizing matches the worst-case dense path
    // while keeping sub-tiling + radix top-k available for n_tok_s > NC_IDX_PREFILL_MIN_TOKENS.
    if (cparams.kv_unified && cparams.n_seq_max > 1) {
        return false;
    }
    if (mctx->get_idx()->get_n_kv() <= indexer_top_k ||
            mctx->get_idx()->get_n_kv() != mctx->get_attn()->get_n_kv()) {
        return false;
    }
    const int64_t ns_idx  = (int64_t) mctx->get_idx()->get_n_stream_cur();
    const int64_t ns_attn = (int64_t) mctx->get_attn()->get_n_stream_cur();
    if (ns_idx <= 0 || ns_idx != ns_attn || (ubatch.n_tokens % ns_idx) != 0) {
        return false;
    }
    const int64_t n_tok_s = (int64_t) ubatch.n_tokens / ns_idx;
    if (!nc_idx_prefill_active(n_tok_s)) {
        return false;
    }
    return mctx->get_attn()->can_use_causal_mrange(&ubatch, cparams.causal_attn, is_reserve);
}

// the rows of the indexer cache that this ubatch writes. The attention cache of an SJ-KVaRN context addresses its ring by
// its own row numbers, so the indexer cache has its own index input (same as qwen4exp's k-pool store)
class llm_graph_input_nc_idx : public llm_graph_input_i {
public:
    explicit llm_graph_input_nc_idx(const llama_memory_hybrid_idx_context * mctx) : mctx(mctx) {}
    virtual ~llm_graph_input_nc_idx() = default;

    void set_input(const llama_ubatch * ubatch) override {
        if (k_idxs && k_idxs->buffer) {
            mctx->get_idx()->set_input_k_idxs(k_idxs, ubatch);
        }
        if (mrange != nullptr && mrange->buffer != nullptr) {
            const bool ok = mctx->get_attn()->set_input_causal_mrange(mrange, ubatch, causal_attn);
            GGML_ASSERT(ok && "nc_idx_mrange: causal range precondition violated");
        }
    }

    bool sync_before_set_inputs() const override {
        return mrange != nullptr && mrange->buffer != nullptr && !ggml_backend_buffer_is_host(mrange->buffer);
    }

    bool can_reuse(const llm_graph_params & params) override {
        mctx = static_cast<const llama_memory_hybrid_idx_context *>(params.mctx);
        const int64_t cur_n_stream = (int64_t) mctx->get_idx()->get_n_stream_cur();
        const int64_t cur_n_tok_s  = cur_n_stream > 0 ? (int64_t) params.ubatch.n_tokens / cur_n_stream : 0;
        const bool want_idx_pf = nc_idx_prefill_active(cur_n_tok_s);
        const bool want_mrange = nc_idx_want_mrange(
                mctx, params.ubatch, params.cparams, indexer_top_k, d, h,
                params.mtp_ahead_active, params.is_reserve);
        return k_idxs->ne[0] == params.ubatch.n_tokens &&
                n_kv == mctx->get_idx()->get_n_kv() &&
                n_stream == cur_n_stream &&
                narrow_requested == nc_mtp_narrow_requested(params) &&
                idx_pf_active == want_idx_pf &&
                use_mrange == want_mrange;
    }

    ggml_tensor * k_idxs = nullptr; // I64 [n_tokens]
    ggml_tensor * mrange = nullptr; // I32 [2, n_tok_s, 1, n_stream] (LLAMA_NANO_IDX_PREFILL, default ON for n_tok_s > 16)
    const llama_memory_hybrid_idx_context * mctx;
    uint32_t n_kv = 0;
    uint32_t indexer_top_k = 0;
    int64_t  n_stream = 1;
    int64_t  d = 0;
    int64_t  h = 0;
    bool narrow_requested = false;
    bool idx_pf_active = false;
    bool use_mrange = false;
    bool causal_attn = true;
};

// Per-step control input for LLAMA_M5_GDP_TAPEFOLD=1 (I32 [GGML_GDP_TF_CTRL_STRIDE, n_seqs]).
// Keeps graph topology and CUDA graphs 100% static across varying accept lengths and ping-pong tape banks.
class llm_graph_input_gdp_tapefold : public llm_graph_input_i {
public:
    llm_graph_input_gdp_tapefold(const llama_memory_recurrent_context * mctx, uint32_t n_seqs, uint32_t n_seq_tokens)
        : mctx(mctx), n_seqs(n_seqs), n_seq_tokens(n_seq_tokens) {}
    virtual ~llm_graph_input_gdp_tapefold() = default;

    void set_input(const llama_ubatch * ubatch) override {
        if (ctrl == nullptr || ctrl->buffer == nullptr || ubatch == nullptr) {
            return;
        }
        std::vector<int32_t> host((size_t) ubatch->n_seqs * GGML_GDP_TF_CTRL_STRIDE, 0);
        mctx->fill_gdp_tapefold_ctrl(host.data(), *ubatch);
        ggml_backend_tensor_set(ctrl, host.data(), 0, host.size() * sizeof(int32_t));
    }

    bool sync_before_set_inputs() const override {
        return ctrl != nullptr && ctrl->buffer != nullptr && !ggml_backend_buffer_is_host(ctrl->buffer);
    }

    bool can_reuse(const llm_graph_params & params) override {
        const auto * mctx_hyb = static_cast<const llama_memory_hybrid_idx_context *>(params.mctx);
        const auto * mctx_new = mctx_hyb ? mctx_hyb->get_recr() : nullptr;
        if (mctx_new == nullptr || !mctx_new->is_gdp_tapefold_live()) {
            return false;
        }
        mctx = mctx_new;
        return params.ubatch.equal_seqs() &&
               params.ubatch.n_seqs == n_seqs &&
               params.ubatch.n_seq_tokens == n_seq_tokens;
    }

    ggml_tensor * ctrl = nullptr;
    const llama_memory_recurrent_context * mctx = nullptr;
    uint32_t n_seqs = 0;
    uint32_t n_seq_tokens = 0;
};

void llama_model_nemochonk::load_arch_hparams(llama_model_loader & ml) {
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS,  hparams.f_norm_rms_eps);
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_EPS,      hparams.f_norm_eps);
    ml.get_key(LLM_KV_ATTENTION_INDEXER_HEAD_COUNT, hparams.indexer_n_head);
    ml.get_key(LLM_KV_ATTENTION_INDEXER_KEY_LENGTH, hparams.indexer_head_size);
    ml.get_key(LLM_KV_ATTENTION_INDEXER_TOP_K,      hparams.indexer_top_k);
    ml.get_key(LLM_KV_SSM_CONV_KERNEL,              hparams.ssm_d_conv);
    ml.get_key(LLM_KV_SSM_INNER_SIZE,               hparams.ssm_d_inner);
    ml.get_key(LLM_KV_SSM_STATE_SIZE,               hparams.ssm_d_state);
    ml.get_key(LLM_KV_SSM_TIME_STEP_RANK,           hparams.ssm_dt_rank);
    ml.get_key(LLM_KV_SSM_GROUP_COUNT,              hparams.ssm_n_group);
    ml.get_key(LLM_KV_SSM_DECAY_MIN,                hparams.ssm_decay_min, false);
    ml.get_key(LLM_KV_HYPER_CONNECTION_COUNT,       hparams.dsv4_hc_mult);
    ml.get_key(LLM_KV_MOE_LATENT_SIZE,              hparams.moe_latent_size);
    ml.get_key(LLM_KV_EXPERT_SHARED_COUNT,          hparams.n_expert_shared);
    ml.get_key(LLM_KV_EXPERT_WEIGHTS_SCALE,         hparams.expert_weights_scale);
    ml.get_key(LLM_KV_EXPERT_WEIGHTS_NORM,          hparams.expert_weights_norm);
    ml.get_key(LLM_KV_EXPERT_GATING_FUNC,           hparams.expert_gating_func);
    ml.get_key_or_arr(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, hparams.n_ff_exp_arr, hparams.n_layer_all);

    hparams.ssm_householder_count = 3;
    hparams.relu_clamp            = 16.0f;

    std::string bias;
    ml.get_key(LLM_KV_ROUTER_BIAS_SPACE, bias);
    if (bias != "score" && bias != "logit") {
        throw std::runtime_error("unsupported NemoChonk router bias space");
    }
    hparams.router_bias_on_logits = bias == "logit";
    if (hparams.ssm_d_state != 128 || hparams.ssm_dt_rank != hparams.ssm_n_group ||
        hparams.ssm_n_group == 0 || hparams.ssm_n_group > 256 ||
        hparams.ssm_d_inner != 64*hparams.ssm_n_group ||
        hparams.ssm_d_conv != 4 || hparams.dsv4_hc_mult != 3 ||
        hparams.expert_gating_func != LLAMA_EXPERT_GATING_FUNC_TYPE_SIGMOID ||
        hparams.n_expert_shared != 1 || hparams.indexer_top_k == 0) {
        throw std::runtime_error("unsupported NemoChonk configuration");
    }
    if (hparams.n_embd == 0 || hparams.n_embd > INT32_MAX) {
        throw std::runtime_error("invalid NemoChonk embedding length");
    }
    const uint64_t max_elements = INT64_MAX / sizeof(float);
    const uint64_t max_width    = std::min<uint64_t>(INT32_MAX, max_elements / hparams.n_embd);
    if (hparams.indexer_head_size == 0 || hparams.indexer_n_head == 0 ||
            hparams.indexer_n_head > max_width / hparams.indexer_head_size) {
        throw std::runtime_error("invalid NemoChonk indexer dimensions");
    }
    if (hparams.n_head() == 0 || hparams.n_embd_head_k() == 0 ||
            hparams.n_embd_head_k() != hparams.n_embd_head_v() ||
            hparams.n_head() > max_width / hparams.n_embd_head_k()) {
        throw std::runtime_error("invalid NemoChonk attention dimensions");
    }
    if (hparams.n_layer_nextn > 1 || hparams.n_layer() == 0) {
        throw std::runtime_error("invalid NemoChonk layer count");
    }
    // the MTP layer is an attention + MoE block, the trunk mixes linear and sparse attention
    for (uint32_t i = 0; i < hparams.n_layer_all; ++i) {
        hparams.is_recr_impl[i] = hparams.n_head_kv(i) == 0;
        if (i >= hparams.n_layer() && (hparams.is_recr(i) || !hparams.n_ff_exp(i) || hparams.n_ff(i))) {
            throw std::runtime_error("expected a NemoChonk MTP attention and MoE layer");
        }
        if (!hparams.is_recr(i) && (hparams.n_head_kv(i) != 1 || hparams.n_head(i) != hparams.n_head())) {
            throw std::runtime_error(format("invalid NemoChonk attention head counts in layer %u", i));
        }
        if (hparams.n_ff(i) > max_width) {
            throw std::runtime_error(format("invalid NemoChonk FFN size in layer %u", i));
        }
        if (hparams.n_ff_exp(i) == 0) {
            continue;
        }
        if (hparams.n_expert_used(i) == 0 || hparams.n_expert_used(i) > hparams.n_expert) {
            throw std::runtime_error(format("invalid NemoChonk active expert count in layer %u", i));
        }
        if (hparams.moe_latent_size == 0 || hparams.moe_latent_size > max_width ||
                hparams.n_ff_exp(i) > max_width ||
                hparams.n_ff_exp(i) > max_elements / hparams.moe_latent_size / hparams.n_expert) {
            throw std::runtime_error(format("invalid NemoChonk expert dimensions in layer %u", i));
        }
    }

    // the fused linear-attention op keeps a 128 x 64 state per head instead of the padded 128 x 128; the choice sizes the
    // recurrent cache rows, so it is made here and not per graph. Under -sm tensor, GDP layers split 50/50 by whole
    // 4-head units (falling back cleanly to mirrored GDP if H is not divisible by 4 * n_devices).
    hparams.ssm_gdp_tapefold = nc_gdp_tapefold_requested();
    hparams.ssm_gdp_fused    = nc_gdp_fused_requested() || hparams.ssm_gdp_tapefold;
    if (hparams.ssm_gdp_fused) {
#ifdef LLAMA_M5_HAVE_GDP_NET
        if (hparams.ssm_gdp_tapefold) {
            LLAMA_LOG_INFO("%s: [GDP-TAPEFOLD] LLAMA_M5_GDP_TAPEFOLD=1: deferred tape-fold + SMEM-fused GDP, 1-plane state %u x %u x %u per layer (max_tape=%d)\n",
                    __func__, hparams.ssm_d_state, hparams.ssm_d_inner/hparams.ssm_n_group, hparams.ssm_n_group, GGML_GDP_TAPE_MAX_TOK);
        } else {
            LLAMA_LOG_INFO("%s: [M5-PORT] LLAMA_M5_GDP_FUSED=1: fused gdp_net linear attention, recurrent state %u x %u x %u per layer\n",
                    __func__, hparams.ssm_d_state, hparams.ssm_d_inner/hparams.ssm_n_group, hparams.ssm_n_group);
        }
#else
        throw std::runtime_error("LLAMA_M5_GDP_FUSED / LLAMA_M5_GDP_TAPEFOLD needs a build with ggml_gdp_net (define LLAMA_M5_HAVE_GDP_NET)");
#endif
    }
}

void llama_model_nemochonk::load_arch_tensors(llama_model_loader & ml) {
    LLAMA_LOAD_LOCALS;

    const auto nf = nextn_flags(ml);
    const int trunk_flags = nf.trunk;
    const int mtp_flags   = nf.mtp;

    const int64_t n_stream = hparams.dsv4_hc_mult;
    // Mark only eligible Q8_0 trunk dense weights of NemoChonk Nano when LLAMA_NANO_Q8MV is active.
    // Flag off leaves all tensor metadata untouched (literal metadata identity); Flash and MTP layers stay unmarked.
    const bool mark_q8mv_on = ggml_nano_q8mv_active_from_env(getenv("LLAMA_NANO_Q8MV"), getenv("GGML_CUDA_Q8P")) &&
                              nc_is_nano_variant(hparams);
    auto mark_q8mv = [&](ggml_tensor * t) {
        if (mark_q8mv_on && t != nullptr && t->type == GGML_TYPE_Q8_0 &&
                t->ne[0] >= 256 && (t->ne[0] % 256) == 0 && t->ne[2] == 1 && t->ne[3] == 1) {
            ggml_set_nano_q8mv_weight(t);
        }
    };
    auto mark_q8mv_head = [&](ggml_tensor * t) {
        if (mark_q8mv_on && t != nullptr && t->type == GGML_TYPE_Q8_0 &&
                t->ne[0] >= 256 && (t->ne[0] % 256) == 0 && t->ne[2] == 1 && t->ne[3] == 1) {
            ggml_set_nano_q8mv_head_weight(t);
        }
    };
    // Mark only eligible NemoChonk Nano trunk weights and only when LLAMA_NANO_FUSE_TAIL=1 is active
    // so flag-off builds keep literal tensor-metadata identity and Flash/MTP never match.
    const bool mark_nano_tail = llama_model_nano_hc_tail_enabled(this);

    // the input embedding is a GET_ROWS tensor: it stays in host RAM unless a preset moves it (8-bit in shipped files)
    tok_embd     = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD,   "weight"), {n_embd, n_vocab}, 0);
    // [HEADTIERS] frequency-tiered output head (output_tier0..2 + output_tier_map, no output.weight) loads only with LLAMA_HEAD_TIERS=1
    const bool tiered = ml.get_tensor_meta(tn(LLM_TENSOR_OUTPUT_TIER_MAP).str().c_str()) != nullptr;
    if (tiered && !llama_head_tiers_enabled()) {
        throw std::runtime_error("nemochonk: this file has a frequency-tiered output head (output_tier*); load it with LLAMA_HEAD_TIERS=1");
    }
    if (tiered) {
        int64_t n_rows = 0;
        for (int t = 0; t < 3; ++t) {
            const LLM_TN_IMPL tt = tn((llm_tensor) (LLM_TENSOR_OUTPUT_TIER0 + t));
            const ggml_tensor * meta = ml.get_tensor_meta(tt.str().c_str());
            if (meta == nullptr) break;
            output_tier[t] = create_tensor(tt, { n_embd, meta->ne[1] }, 0);
            n_rows += meta->ne[1];
        }
        output_tier_map = create_tensor(tn(LLM_TENSOR_OUTPUT_TIER_MAP), { n_vocab }, 0);
        if (output_tier[0] == nullptr || output_tier_map->type != GGML_TYPE_I32 || n_rows < n_vocab) {
            throw std::runtime_error("nemochonk: tiered output head needs output_tier0 and an I32 output_tier_map covering the vocabulary");
        }
        LLAMA_LOG_INFO("%s: [HEADTIERS] nemochonk output head in %d tier(s): %s%s%s (%lld rows)\n", __func__,
                       output_tier[2] ? 3 : output_tier[1] ? 2 : 1, ggml_type_name(output_tier[0]->type),
                       output_tier[1] ? (std::string("/") + ggml_type_name(output_tier[1]->type)).c_str() : "",
                       output_tier[2] ? (std::string("/") + ggml_type_name(output_tier[2]->type)).c_str() : "", (long long) n_rows);
    } else {
        output = create_tensor(tn(LLM_TENSOR_OUTPUT, "weight"), {n_embd, n_vocab}, 0);
        mark_q8mv_head(output);
    }
    output_norm  = create_tensor(tn(LLM_TENSOR_OUTPUT_NORM,  "weight"), {n_embd}, trunk_flags);
    hc_head_read = create_tensor(tn(LLM_TENSOR_HC_HEAD_READ, "weight"), {n_stream}, trunk_flags);

    // the MTP head is one more block after the trunk: sparse attention and an expert FFN on a single residual stream
    for (int i = 0; i < n_layer_all; ++i) {
        auto & l = layers[i];

        const bool is_mtp = i >= n_layer;
        const int  flags  = is_mtp ? mtp_flags : trunk_flags;

        l.attn_norm = create_tensor(tn(LLM_TENSOR_ATTN_NORM, "weight", i), {n_embd}, flags);
        if (!is_mtp) {
            l.hc_attn_read  = create_tensor(tn(LLM_TENSOR_HC_ATTN_READ,  "weight", i), {n_stream}, flags);
            l.hc_attn_write = create_tensor(tn(LLM_TENSOR_HC_ATTN_WRITE, "weight", i), {n_stream}, flags);
            l.hc_attn_mix   = create_tensor(tn(LLM_TENSOR_HC_ATTN_MIX,   "weight", i), {n_stream, n_stream}, flags);
            if (mark_nano_tail) {
                ggml_set_nano_hc_tail(l.hc_attn_write);
            }
        } else {
            l.nextn.eh_proj          = create_tensor(tn(LLM_TENSOR_NEXTN_EH_PROJ,          "weight", i), {2*n_embd, n_embd}, flags);
            l.nextn.enorm            = create_tensor(tn(LLM_TENSOR_NEXTN_ENORM,            "weight", i), {n_embd}, flags);
            l.nextn.hnorm            = create_tensor(tn(LLM_TENSOR_NEXTN_HNORM,            "weight", i), {n_embd}, flags);
            l.nextn.shared_head_norm = create_tensor(tn(LLM_TENSOR_NEXTN_SHARED_HEAD_NORM, "weight", i), {n_embd}, flags);
        }

        if (hparams.is_recr(i)) {
            const int64_t h = hparams.ssm_n_group;
            const int64_t d = hparams.ssm_d_state*h;
            const int64_t v = hparams.ssm_d_inner;
            const int64_t r = hparams.ssm_householder_count;
            const int64_t k = hparams.ssm_d_conv;

            l.wq         = create_tensor(tn(LLM_TENSOR_ATTN_Q,       "weight", i), {n_embd, d}, flags);
            l.wk         = create_tensor(tn(LLM_TENSOR_ATTN_K,       "weight", i), {n_embd, d*r}, flags);
            l.wv         = create_tensor(tn(LLM_TENSOR_ATTN_V,       "weight", i), {n_embd, v*r}, flags);
            l.wo         = create_tensor(tn(LLM_TENSOR_ATTN_OUT,     "weight", i), {v, n_embd}, flags);
            l.wg         = create_tensor(tn(LLM_TENSOR_ATTN_GATE,    "weight", i), {n_embd, v}, flags);
            if (!is_mtp) {
                mark_q8mv(l.wq);
                mark_q8mv(l.wk);
                mark_q8mv(l.wv);
                mark_q8mv(l.wo);
                mark_q8mv(l.wg);
            }
            l.ssm_conv1d = create_tensor(tn(LLM_TENSOR_SSM_CONV1D,   "weight", i), {k, d + r*(d + v)}, flags);
            l.ssm_alpha  = create_tensor(tn(LLM_TENSOR_SSM_ALPHA,    "weight", i), {n_embd, h}, flags);
            l.ssm_beta   = create_tensor(tn(LLM_TENSOR_SSM_BETA,     "weight", i), {n_embd, h*r}, flags);
            l.ssm_a      = create_tensor(tn(LLM_TENSOR_SSM_A_NOSCAN, "weight", i), {h}, flags);
            l.ssm_dt_b   = create_tensor(tn(LLM_TENSOR_SSM_DT,       "bias",   i), {h}, flags);
            l.ssm_norm   = create_tensor(tn(LLM_TENSOR_SSM_NORM,     "weight", i), {v}, flags);
        } else {
            const int64_t h = hparams.indexer_n_head;
            const int64_t d = hparams.indexer_head_size;

            l.wq = create_tensor(tn(LLM_TENSOR_ATTN_Q,   "weight", i), {n_embd, n_embd_head_k*n_head}, flags);
            l.wk = create_tensor(tn(LLM_TENSOR_ATTN_K,   "weight", i), {n_embd, hparams.n_embd_k_gqa(i)}, flags);
            l.wv = create_tensor(tn(LLM_TENSOR_ATTN_V,   "weight", i), {n_embd, hparams.n_embd_v_gqa(i)}, flags);
            l.wo = create_tensor(tn(LLM_TENSOR_ATTN_OUT, "weight", i), {n_embd_head_v*n_head, n_embd}, flags);
            if (!is_mtp) {
                mark_q8mv(l.wq);
                mark_q8mv(l.wk);
                mark_q8mv(l.wv);
                mark_q8mv(l.wo);
            }

            l.indexer_q_norm   = create_tensor(tn(LLM_TENSOR_INDEXER_Q_NORM,   "weight", i), {n_embd}, flags);
            l.indexer_q_norm_b = create_tensor(tn(LLM_TENSOR_INDEXER_Q_NORM,   "bias",   i), {n_embd}, flags);
            l.indexer_k_norm   = create_tensor(tn(LLM_TENSOR_INDEXER_K_NORM,   "weight", i), {d}, flags);
            l.indexer_k_norm_b = create_tensor(tn(LLM_TENSOR_INDEXER_K_NORM,   "bias",   i), {d}, flags);
            l.indexer_attn_q_b = create_tensor(tn(LLM_TENSOR_INDEXER_ATTN_Q_B, "weight", i), {n_embd, d*h}, flags);
            l.indexer_attn_k   = create_tensor(tn(LLM_TENSOR_INDEXER_ATTN_K,   "weight", i), {n_embd, d}, flags);
            l.indexer_proj     = create_tensor(tn(LLM_TENSOR_INDEXER_PROJ,     "weight", i), {n_embd, h}, flags);
        }

        if (!hparams.n_ff(i) && !hparams.n_ff_exp(i)) {
            continue;
        }

        l.ffn_norm = create_tensor(tn(LLM_TENSOR_FFN_NORM, "weight", i), {n_embd}, flags);
        if (!is_mtp) {
            l.hc_ffn_read  = create_tensor(tn(LLM_TENSOR_HC_FFN_READ,  "weight", i), {n_stream}, flags);
            l.hc_ffn_write = create_tensor(tn(LLM_TENSOR_HC_FFN_WRITE, "weight", i), {n_stream}, flags);
            l.hc_ffn_mix   = create_tensor(tn(LLM_TENSOR_HC_FFN_MIX,   "weight", i), {n_stream, n_stream}, flags);
            if (mark_nano_tail) {
                ggml_set_nano_hc_tail(l.hc_ffn_write);
            }
        }

        if (!hparams.n_ff_exp(i)) {
            l.ffn_up   = create_tensor(tn(LLM_TENSOR_FFN_UP,   "weight", i), {n_embd, hparams.n_ff(i)}, flags);
            l.ffn_down = create_tensor(tn(LLM_TENSOR_FFN_DOWN, "weight", i), {hparams.n_ff(i), n_embd}, flags);
            if (!is_mtp) {
                mark_q8mv(l.ffn_up);
                mark_q8mv(l.ffn_down);
            }
            continue;
        }

        const int64_t d = hparams.moe_latent_size;
        const int64_t f = hparams.n_ff_exp(i);

        if (!is_mtp) {
            l.hc_moe_read = create_tensor(tn(LLM_TENSOR_HC_MOE_READ, "weight", i), {n_stream}, flags);
        }
        // the MTP head of Flash has no shortcut: its routed experts read the same input as the shared one
        l.ffn_pre_exp_norm = create_tensor(tn(LLM_TENSOR_FFN_PRE_EXP_NORM, "weight", i), {n_embd}, flags | (is_mtp ? TENSOR_NOT_REQUIRED : 0));
        if (!is_mtp && mark_nano_tail) {
            ggml_set_nano_hc_tail(l.attn_norm);
            ggml_set_nano_hc_tail(l.ffn_pre_exp_norm);
        }
        l.ffn_gate_inp     = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP,     "weight", i), {n_embd, n_expert}, flags);
        l.ffn_exp_probs_b  = create_tensor(tn(LLM_TENSOR_FFN_EXP_PROBS_B,  "bias",   i), {n_expert}, flags);
        l.ffn_latent_down  = create_tensor(tn(LLM_TENSOR_FFN_LATENT_DOWN,  "weight", i), {n_embd, d}, flags);
        l.ffn_latent_up    = create_tensor(tn(LLM_TENSOR_FFN_LATENT_UP,    "weight", i), {d, n_embd}, flags);
        l.ffn_routed_norm  = create_tensor(tn(LLM_TENSOR_FFN_ROUTED_NORM,  "weight", i), {d}, flags);
        l.ffn_up_shexp     = create_tensor(tn(LLM_TENSOR_FFN_UP_SHEXP,     "weight", i), {n_embd, f}, flags);
        l.ffn_down_shexp   = create_tensor(tn(LLM_TENSOR_FFN_DOWN_SHEXP,   "weight", i), {f, n_embd}, flags);
        if (!is_mtp) {
            mark_q8mv(l.ffn_latent_down);
            mark_q8mv(l.ffn_latent_up);
            mark_q8mv(l.ffn_up_shexp);
            mark_q8mv(l.ffn_down_shexp);
        }

        // routed experts: one tensor per layer, [N-BUCKET] _b0.._b7 (up to 8 tiers, optional independent perm_up/perm_down),
        // or [B2] legacy hot/cold group per layer (llama-moe-bucket.h). Ungated: up (latent -> f), clamped squared ReLU, down (f -> latent).
        static const llm_tensor k_up_b[LLAMA_MOE_MAX_BUCKETS] = {
            LLM_TENSOR_FFN_UP_EXPS_B0, LLM_TENSOR_FFN_UP_EXPS_B1, LLM_TENSOR_FFN_UP_EXPS_B2, LLM_TENSOR_FFN_UP_EXPS_B3,
            LLM_TENSOR_FFN_UP_EXPS_B4, LLM_TENSOR_FFN_UP_EXPS_B5, LLM_TENSOR_FFN_UP_EXPS_B6, LLM_TENSOR_FFN_UP_EXPS_B7,
        };
        static const llm_tensor k_dn_b[LLAMA_MOE_MAX_BUCKETS] = {
            LLM_TENSOR_FFN_DOWN_EXPS_B0, LLM_TENSOR_FFN_DOWN_EXPS_B1, LLM_TENSOR_FFN_DOWN_EXPS_B2, LLM_TENSOR_FFN_DOWN_EXPS_B3,
            LLM_TENSOR_FFN_DOWN_EXPS_B4, LLM_TENSOR_FFN_DOWN_EXPS_B5, LLM_TENSOR_FFN_DOWN_EXPS_B6, LLM_TENSOR_FFN_DOWN_EXPS_B7,
        };
        if (ml.get_tensor_meta(tn(k_dn_b[0], "weight", i).str().c_str())) {
            int n_b = 0;
            for (int b = 0; b < LLAMA_MOE_MAX_BUCKETS; ++b) {
                if (ml.get_tensor_meta(tn(k_dn_b[b], "weight", i).str().c_str())) n_b = b + 1;
                else break;
            }
            if (n_b < 2) {
                throw std::runtime_error(format("nemochonk: layer %d: N-bucket mode requires at least b0 and b1", i));
            }
            const bool has_split_perm = ml.get_tensor_meta(tn(LLM_TENSOR_FFN_EXPS_PERM_DOWN, "weight", i).str().c_str()) != nullptr;
            if (has_split_perm) {
                l.ffn_exps_perm_down = create_tensor(tn(LLM_TENSOR_FFN_EXPS_PERM_DOWN, "weight", i), {n_expert}, flags);
                l.ffn_exps_perm_up   = create_tensor(tn(LLM_TENSOR_FFN_EXPS_PERM_UP,   "weight", i), {n_expert}, flags);
            } else {
                l.ffn_exps_perm      = create_tensor(tn(LLM_TENSOR_FFN_EXPS_PERM,      "weight", i), {n_expert}, flags);
            }
            l.ffn_exps_n_buckets = n_b;
            l.ffn_exps_legacy_b2 = false;
            int64_t sum_dn = 0, sum_up = 0;
            for (int b = 0; b < n_b; ++b) {
                const ggml_tensor * dn_meta = ml.get_tensor_meta(tn(k_dn_b[b], "weight", i).str().c_str());
                const ggml_tensor * up_meta = ml.get_tensor_meta(tn(k_up_b[b], "weight", i).str().c_str());
                if (!dn_meta || !up_meta) {
                    throw std::runtime_error(format("nemochonk: layer %d: missing up/down meta for bucket %d", i, b));
                }
                const int64_t nb_dn = dn_meta->ne[2];
                const int64_t nb_up = up_meta->ne[2];
                sum_dn += nb_dn;
                sum_up += nb_up;
                l.ffn_up_exps_bk[b]   = create_tensor(tn(k_up_b[b], "weight", i), {d, f, nb_up}, flags);
                l.ffn_down_exps_bk[b] = create_tensor(tn(k_dn_b[b], "weight", i), {f, d, nb_dn}, flags);
            }
            if (sum_dn != n_expert || sum_up != n_expert) {
                throw std::runtime_error(format("nemochonk: layer %d: N-bucket expert counts (dn=%lld, up=%lld) != n_expert (%lld)",
                        i, (long long) sum_dn, (long long) sum_up, (long long) n_expert));
            }
        } else if (ml.get_tensor_meta(tn(LLM_TENSOR_FFN_EXPS_PERM, "weight", i).str().c_str())) {
            const ggml_tensor * hot_dn_meta  = ml.get_tensor_meta(tn(LLM_TENSOR_FFN_DOWN_EXPS_HOT,  "weight", i).str().c_str());
            const ggml_tensor * cold_dn_meta = ml.get_tensor_meta(tn(LLM_TENSOR_FFN_DOWN_EXPS_COLD, "weight", i).str().c_str());
            if (!hot_dn_meta || !cold_dn_meta) {
                throw std::runtime_error(format("nemochonk: layer %d: ffn_exps_perm present without hot/cold down experts", i));
            }
            const int64_t n_hot  = hot_dn_meta->ne[2];
            const int64_t n_cold = cold_dn_meta->ne[2];
            if (n_hot <= 0 || n_cold <= 0 || n_hot + n_cold != n_expert) {
                throw std::runtime_error(format("nemochonk: layer %d: hot (%lld) + cold (%lld) != n_expert (%lld)",
                        i, (long long) n_hot, (long long) n_cold, (long long) n_expert));
            }
            l.ffn_exps_perm      = create_tensor(tn(LLM_TENSOR_FFN_EXPS_PERM,      "weight", i), {n_expert}, flags);
            l.ffn_up_exps_hot    = create_tensor(tn(LLM_TENSOR_FFN_UP_EXPS_HOT,    "weight", i), {d, f, n_hot},  flags);
            l.ffn_down_exps_hot  = create_tensor(tn(LLM_TENSOR_FFN_DOWN_EXPS_HOT,  "weight", i), {f, d, n_hot},  flags);
            l.ffn_up_exps_cold   = create_tensor(tn(LLM_TENSOR_FFN_UP_EXPS_COLD,   "weight", i), {d, f, n_cold}, flags);
            l.ffn_down_exps_cold = create_tensor(tn(LLM_TENSOR_FFN_DOWN_EXPS_COLD, "weight", i), {f, d, n_cold}, flags);
        } else {
            l.ffn_up_exps   = create_tensor(tn(LLM_TENSOR_FFN_UP_EXPS,   "weight", i), {d, f, n_expert}, flags);
            l.ffn_down_exps = create_tensor(tn(LLM_TENSOR_FFN_DOWN_EXPS, "weight", i), {f, d, n_expert}, flags);
        }
    }
}

std::unique_ptr<llm_graph_context> llama_model_nemochonk::build_arch_graph(const llm_graph_params & params) const {
    if (params.gtype == LLM_GRAPH_TYPE_DECODER_MTP) {
        return std::make_unique<graph_mtp>(params);
    }
    return std::make_unique<graph>(params);
}

llm_build_nemochonk_base::llm_build_nemochonk_base(const llm_graph_params & params) :
    llm_build_delta_net_base(params) {}

llm_graph_input_nc_idx * llm_build_nemochonk_base::build_inp_nc_idx(
        const llama_memory_hybrid_idx_context * mctx_hyb,
        bool                                    mtp_ahead_active) {
    GGML_ASSERT(mctx_hyb->get_idx() != nullptr && "NemoChonk needs the indexer cache");
    auto inp = std::make_unique<llm_graph_input_nc_idx>(mctx_hyb);
    inp->n_kv          = mctx_hyb->get_idx()->get_n_kv();
    inp->indexer_top_k = hparams.indexer_top_k;
    inp->n_stream      = (int64_t) mctx_hyb->get_idx()->get_n_stream_cur();
    inp->d             = hparams.indexer_head_size;
    inp->h             = hparams.indexer_n_head;
    inp->causal_attn   = cparams.causal_attn;
    inp->k_idxs        = mctx_hyb->get_idx()->build_input_k_idxs(ctx0, ubatch);
    const int64_t n_tok_s = inp->n_stream > 0 ? (int64_t) ubatch.n_tokens / inp->n_stream : 0;
    inp->idx_pf_active = nc_idx_prefill_active(n_tok_s);
    inp->use_mrange    = nc_idx_want_mrange(
            mctx_hyb, ubatch, cparams, hparams.indexer_top_k,
            hparams.indexer_head_size, hparams.indexer_n_head,
            mtp_ahead_active, is_reserve);
    if (inp->use_mrange) {
        inp->mrange = ggml_new_tensor_4d(ctx0, GGML_TYPE_I32, 2, n_tok_s, 1, inp->n_stream);
        ggml_set_input(inp->mrange);
        ggml_set_name(inp->mrange, "nc_idx_mrange");
    }
    return (llm_graph_input_nc_idx *) res->add_input(std::move(inp));
}

// shortcut latent MoE. The router and the latent projection read `routed`; the shared expert reads x. The routed experts run
// in the 768-wide latent space; their weighted sum is normed in that space and projected back up before it joins the shared one.
// fork (NANOPF): the router logits of the layer being built when the layer loop already built them for the router-first prefetch
// (consumed and cleared by build_latent_moe, so a graph never reuses another graph's tensor). Graphs are built on one thread.
static thread_local ggml_tensor * nanopf_logits = nullptr;

// fork (NANO-EXACT-PF, LLAMA_NANO_EXACT_PF=1): exact router-first handoff (ids, weights, exact_begin) from
// nemochonk::graph::graph (before attention) to build_latent_moe (after attention). Consumed and cleared once per layer.
struct nanopf_exact_handoff {
    ggml_tensor * ids     = nullptr;
    ggml_tensor * ids_1d  = nullptr;
    ggml_tensor * weights = nullptr;
    ggml_tensor * begin   = nullptr;
};
static thread_local nanopf_exact_handoff nanopf_exact;

ggml_tensor * llm_build_nemochonk_base::build_latent_moe(ggml_tensor * const & x, ggml_tensor * routed, int il) {
    const auto & l = lw(il);

    const nanopf_exact_handoff ex = nanopf_exact;
    nanopf_exact = {};
    if (ex.begin != nullptr) {
        nanopf_logits = nullptr;
        // Compute shared expert (~50.3 MB BF16, ~60 us) and latent_down (~4.7 MB BF16) BEFORE waiting on the
        // exact-PF copy stream so both execute inside the PCIe miss-copy overlap window.
        auto * shared = build_ffn(x,
                l.ffn_up_shexp,   nullptr, nullptr,
                nullptr,          nullptr, nullptr,
                l.ffn_down_shexp, nullptr, nullptr,
                nullptr,
                LLM_FFN_RELU_SQR, LLM_FFN_PAR, il);
        cb(shared, "ffn_shexp", il);
        ggml_build_forward_expand(gf, shared);

        auto * latent = build_lora_mm(l.ffn_latent_down, routed);
        ggml_build_forward_expand(gf, latent);

        moe_early_weights    = ex.weights;
        moe_og_exact_pending = ex.begin;
        moe_og_exact_ids_1d  = ex.ids_1d;
        latent = build_moe_ffn(latent,
                l.ffn_gate_inp,
                l.ffn_up_exps,
                nullptr,
                l.ffn_down_exps,
                l.ffn_exp_probs_b,
                hparams.n_expert, hparams.n_expert_used(il),
                LLM_FFN_RELU_SQR, hparams.expert_weights_norm,
                hparams.expert_weights_scale,
                (llama_expert_gating_func_type) hparams.expert_gating_func,
                il, /*probs_in=*/nullptr,
                /*gate_up_exps=*/nullptr, /*up_exps_s=*/nullptr, /*gate_exps_s=*/nullptr, /*down_exps_s=*/nullptr,
                /*selected_experts_in=*/ex.ids);
        GGML_ASSERT(moe_early_weights == nullptr && moe_og_exact_pending == nullptr &&
                    moe_og_exact_ids_1d == nullptr && moe_og_exact_wait_down == nullptr);
        latent = build_norm(latent, l.ffn_routed_norm, nullptr, LLM_NORM_RMS, il);
        return ggml_add(ctx0, shared, build_lora_mm(l.ffn_latent_up, latent));
    }

    ggml_tensor * logits = nanopf_logits;
    nanopf_logits = nullptr;
    if (logits == nullptr) {
        logits = build_lora_mm(l.ffn_gate_inp, routed);
        cb(logits, "ffn_moe_logits", il);
    }
    auto * latent = build_lora_mm(l.ffn_latent_down, routed);

    // [B2 / N-BUCKET] hot/cold or N-tier expert groups of the layer: each bucket is a fixed-stride bank
    if (l.has_moe_bucket_split()) {
        const int n_b = l.bucket_count();
        moe_bucket.n_buckets = n_b;
        for (int b = 0; b < n_b; ++b) {
            moe_bucket.up[b]     = l.bucket_up(b);
            moe_bucket.down[b]   = l.bucket_down(b);
            moe_bucket.map[b]    = l.bucket_map(b);
            moe_bucket.map_up[b] = l.bucket_map_up(b);
        }
    }

    latent = build_moe_ffn(latent,
            l.ffn_gate_inp,
            l.ffn_up_exps,
            nullptr,
            l.ffn_down_exps,
            l.ffn_exp_probs_b,
            hparams.n_expert, hparams.n_expert_used(il),
            LLM_FFN_RELU_SQR, hparams.expert_weights_norm,
            hparams.expert_weights_scale,
            (llama_expert_gating_func_type) hparams.expert_gating_func,
            il, logits);
    latent = build_norm(latent, l.ffn_routed_norm, nullptr, LLM_NORM_RMS, il);

    auto * shared = build_ffn(x,
            l.ffn_up_shexp,   nullptr, nullptr,
            nullptr,          nullptr, nullptr,
            l.ffn_down_shexp, nullptr, nullptr,
            nullptr,
            LLM_FFN_RELU_SQR, LLM_FFN_PAR, il);
    cb(shared, "ffn_shexp", il);
    return ggml_add(ctx0, shared, build_lora_mm(l.ffn_latent_up, latent));
}

ggml_tensor * llm_build_nemochonk_base::build_dsa(
        llm_graph_input_attn_kv *               inp,
        const llama_memory_hybrid_idx_context * mctx_hyb,
        llm_graph_input_nc_idx *                inp_idx,
        ggml_tensor * x,
        ggml_tensor * q,
        ggml_tensor * k,
        ggml_tensor * v,
        int           il) {
    const auto & l = lw(il);
    const auto * mctx_cur = inp->mctx;
    const auto * mctx_idx = mctx_hyb->get_idx();
    GGML_ASSERT(mctx_idx != nullptr && mctx_idx->get_n_kv() == mctx_cur->get_n_kv() &&
            "the indexer cache must track the attention cache cell for cell");

    const int64_t h = hparams.indexer_n_head;
    const int64_t d = hparams.indexer_head_size;
    const float kq_scale = 1.0f/sqrtf(float(n_embd_head_k));

    // the indexer key of every token is stored whether or not the layer selects (the cache feeds the later tokens)
    auto * ik_cur = build_norm(build_lora_mm(l.indexer_attn_k, x), l.indexer_k_norm, l.indexer_k_norm_b, LLM_NORM, il);
    ik_cur = ggml_reshape_3d(ctx0, ik_cur, d, 1, n_tokens);
    cb(ik_cur, "indexer_k", il);
    ggml_build_forward_expand(gf, mctx_idx->cpy_k(ctx0, ik_cur, inp_idx->k_idxs, il));

    // fork (NANO-MTPNARROW): q == nullptr asks for the cache stores only (the MTP catch-up rows); see graph_mtp.
    // Supports both F16/plain KV and SJ-KVaRN 4/4 (via build_attn_store) and both dense and sparse n_kv regimes.
    const bool store_only = q == nullptr;
    if (store_only) {
        const auto keep_projection = [&](const ggml_tensor * w) {
            // Quantized consumers can select scalar fused RMSNorm even when the standalone norm uses a different float4 reduction.
            if (ggml_is_quantized(w->type)) {
                const char * vec = getenv("GGML_CUDA_RMS_NORM_VEC");
                if (vec && atoi(vec) != 0) {
                    return true;
                }
            }
            // CUDA groups same-type projections of x. Dropping a partner can switch the remaining product to split-K.
            return w->ne[1] >= 16 && (w->type == GGML_TYPE_AI65NL || w->type == GGML_TYPE_AIT5_U) &&
                    (w->type == l.wk->type || w->type == l.wv->type || w->type == l.indexer_attn_k->type);
        };
        if (keep_projection(l.wq)) {
            ggml_build_forward_expand(gf, ggml_reshape_3d(ctx0, build_lora_mm(l.wq, x), n_embd_head_k, n_head, n_tokens));
        }
        build_attn_store(inp, k, v, il);
        if (mctx_cur->get_n_kv() > hparams.indexer_top_k && keep_projection(l.indexer_proj)) {
            ggml_build_forward_expand(gf, build_lora_mm(l.indexer_proj, x));
        }
        return nullptr;
    }

    // with at most top-k cells every visible cell is selected: plain attention, which stores K/V itself
    if (mctx_cur->get_n_kv() <= hparams.indexer_top_k) {
        auto * out = build_attn(inp, l.wo, nullptr, nullptr, q, k, v, nullptr, nullptr, nullptr, kq_scale, il);
        cb(out, "attn_out", il);
        return out;
    }

    // lightning indexer: 4 (Nano) or 8 (Flash) query heads of 128, one shared key; q reads the same normed input
    auto * iq = build_norm(x, l.indexer_q_norm, l.indexer_q_norm_b, LLM_NORM, il);
    iq = ggml_reshape_3d(ctx0, build_lora_mm(l.indexer_attn_q_b, iq), d, h, n_tokens);
    cb(iq, "indexer_q", il);
    // pre-scaled, so that the score tensor is not scaled afterwards
    auto * iw = ggml_scale(ctx0, build_lora_mm(l.indexer_proj, x), 1.0f/sqrtf(float(d*h)));

    // store K/V as build_attn does: Hadamard rotation of rotated caches, SJ-KVaRN rotation, cache writes, SJ-KVaRN records
    if (inp->self_k_rot[il]) {
        q = llama_mul_mat_hadamard(ctx0, q, inp->self_k_rot[il]);
        k = llama_mul_mat_hadamard(ctx0, k, inp->self_k_rot[il]);
    }
    if (inp->self_v_rot[il]) {
        v = llama_mul_mat_hadamard(ctx0, v, inp->self_v_rot[il]);
    }
    const bool sj = inp->self_sj_kvarn_desc != nullptr;
    bool sj_fused = false;
    if (sj) {
        sj_fused = build_attn_sj_kvarn_rot(inp, q, k, v, il);
    }
    ggml_build_forward_expand(gf, q);
    ggml_build_forward_expand(gf, v);
    ggml_build_forward_expand(gf, k);
    ggml_build_forward_expand(gf, mctx_cur->cpy_k(ctx0, k, inp->get_k_idxs(), il));
    ggml_build_forward_expand(gf, mctx_cur->cpy_v(ctx0, v, inp->get_v_idxs(), il));
    if (sj) {
        build_attn_sj_kvarn_pend(inp, sj_fused, il);
    }

    auto * ik = mctx_idx->get_k(ctx0, il); // [d, 1, n_kv, n_stream]
    auto * K  = mctx_cur->get_k(ctx0, il);
    auto * V  = mctx_cur->get_v(ctx0, il);

    // split the ubatch into its streams: the caches carry one row set per stream
    const int64_t n_stream = ik->ne[3];
    const int64_t n_tok_s  = n_tokens/n_stream;
    iq = ggml_view_4d(ctx0, iq, d, h, n_tok_s, n_stream, iq->nb[1], iq->nb[2], iq->nb[3]/n_stream, 0);
    iw = ggml_view_4d(ctx0, iw, h, n_tok_s, 1, n_stream, iw->nb[1], iw->nb[2]/n_stream, iw->nb[2]/n_stream, 0);

    // the CUDA scorer takes 128 x {4, 16, 32, 64} heads; Flash has 8, which scores with plain ops
    const int64_t n_kv_i    = ik->ne[2];
    const int64_t n_top_k   = std::min<int64_t>(n_kv_i, hparams.indexer_top_k);
    const bool    fused_lid = cparams.fused_lid && llama_nc_indexer_fused_ok(d, h);
    const bool    idx_pf_on = nc_idx_prefill_active(n_tok_s);
    const bool    use_mrange = idx_pf_on && fused_lid && inp_idx->use_mrange && inp_idx->mrange != nullptr &&
            inp_idx->mrange->ne[1] == n_tok_s && inp_idx->mrange->ne[3] == n_stream;
    // Only emit a 1-bit packed selection mask when FlashAttention consumes it natively without pool expansion
    // (SJ-KVaRN 4/4 prompt batches or plain F16 K/V with head dim 256).
    const bool    packed_fa_native = sj ||
            (K->type == GGML_TYPE_F16 && V->type == GGML_TYPE_F16 &&
             n_embd_head_k == 256 && n_embd_head_v == 256);
    const bool    use_packed_sel = use_mrange && packed_fa_native &&
            cparams.fused_top_k_mask && cparams.flash_attn && (n_kv_i % 128 == 0);

    // Dense causal / per-sequence mask is only needed when not using compact mrange + 1-bit packed selection mask.
    // Leaving inp->self_attn_mask.raw unreferenced avoids allocating or uploading the [n_kv, n_tok_s] F16 mask (1.0 GiB @ 512K).
    ggml_tensor * mask = nullptr;
    if (!use_packed_sel) {
        mask = inp->self_attn_mask.raw;
        GGML_ASSERT(mask->type != GGML_TYPE_I32 && inp->self_attn_mask.rows == nullptr);
        if (ggml_gpu_mask_enabled()) {
            // Avoid creating 8 duplicate per-layer reshape views of inp->self_attn_mask.raw when its shape already
            // matches [n_kv, n_tok_s, 1, n_stream] (otherwise share one view across all sparse attention layers).
            // This eliminates 7x redundant GPU mask copies and enables direct GPU-side mask fill without host staging.
            if (mask->ne[1] != n_tok_s || mask->ne[2] != 1 || mask->ne[3] != n_stream) {
                if (!cached_dsa_mask || cached_dsa_mask->view_src != mask ||
                        cached_dsa_mask->ne[1] != n_tok_s || cached_dsa_mask->ne[3] != n_stream) {
                    cached_dsa_mask = ggml_reshape_4d(ctx0, mask, mask->ne[0], n_tok_s, 1, n_stream);
                }
                mask = cached_dsa_mask;
            }
        } else {
            mask = ggml_reshape_4d(ctx0, mask, mask->ne[0], n_tok_s, 1, n_stream);
        }
    }

    ggml_tensor * top_k = nullptr;
    if (fused_lid) {
        ggml_tensor * lid_mask = use_mrange
                ? inp_idx->mrange
                : (mask->type == GGML_TYPE_F16 ? mask : ggml_cast(ctx0, mask, GGML_TYPE_F16));
        const bool    b1_slice = !(b1_il0 == 0 && (b1_il1 < 0 || b1_il1 == (int) n_layer));
        const uint32_t plan_n_kv = res->get_pp_plan_n_kv();
        const int64_t  tile_n_kv = plan_n_kv > 0 ? std::max<int64_t>(n_kv_i, (int64_t) plan_n_kv) : n_kv_i;
        const int64_t  idx_tile  = nc_idx_prefill_tile(tile_n_kv, n_stream, b1_slice);
        const bool    sub_tile = idx_pf_on && n_tok_s > idx_tile &&
                ((uint64_t) n_tok_s * (uint64_t) n_top_k * sizeof(int32_t) < (uint64_t) (1u << 30));

        if (idx_pf_on && !is_reserve && !model.no_alloc()) {
            static std::atomic<bool> logged_idx_pf{false};
            if (!logged_idx_pf.exchange(true, std::memory_order_relaxed)) {
                LLAMA_LOG_INFO("%s: [NANO-IDX-PREFILL] engaged (n_tok_s=%lld, n_kv=%lld, n_stream=%lld, tile=%lld, sub_tile=%d, mrange=%d, packed_sel=%d)\n",
                        __func__, (long long) n_tok_s, (long long) n_kv_i, (long long) n_stream,
                        (long long) idx_tile, sub_tile ? 1 : 0, use_mrange ? 1 : 0, use_packed_sel ? 1 : 0);
            }
        }

        if (sub_tile) {
            // Sub-tile indexer score + top-k along the query axis so only [n_kv, idx_tile] F32 scores exist at once
            // (e.g. 64 MiB @ 512K, tile=32 instead of 2.0 GiB @ 512K, ub=1024).
            // Under -sm tensor with alternating-card DSA (ALT_ATTN=1), tk_t is SPLIT_AXIS_NONE on the owning GPU;
            // concatenate tiles on that GPU instead of SET-ing into a MIRRORED pre-allocated tensor.
            const bool alt_tensor = model.split_mode() == LLAMA_SPLIT_MODE_TENSOR && llama_nemochonk_alt_attn_enabled();
            if (!alt_tensor) {
                top_k = ggml_fill_inplace(ctx0, ggml_new_tensor_4d(ctx0, GGML_TYPE_I32, n_top_k, n_tok_s, 1, n_stream), 0.0f);
            }
            for (int64_t t0 = 0; t0 < n_tok_s; t0 += idx_tile) {
                const int64_t tt = std::min<int64_t>(idx_tile, n_tok_s - t0);
                auto * iq_t = ggml_view_4d(ctx0, iq, d, h, tt, n_stream,
                        iq->nb[1], iq->nb[2], iq->nb[3], t0 * iq->nb[2]);
                auto * iw_t = ggml_view_4d(ctx0, iw, h, tt, 1, n_stream,
                        iw->nb[1], iw->nb[2], iw->nb[3], t0 * iw->nb[1]);
                auto * mk_t = ggml_view_4d(ctx0, lid_mask, lid_mask->ne[0], tt, 1, lid_mask->ne[3],
                        lid_mask->nb[1], lid_mask->nb[2], lid_mask->nb[3], t0 * lid_mask->nb[1]);
                auto * sc_t = ggml_lightning_indexer(ctx0, iq_t, ik, iw_t, mk_t);
                res->add_fused_node({LLM_FUSED_OP_LIGHTNING_INDEXER, sc_t, il});
                auto * tk_t = ggml_top_k(ctx0, sc_t, n_top_k);
                ggml_top_k_radix_hint(tk_t);
                if (alt_tensor) {
                    top_k = top_k ? ggml_concat(ctx0, top_k, tk_t, 1) : tk_t;
                } else {
                    top_k = ggml_set_inplace(ctx0, top_k, tk_t, top_k->nb[1], top_k->nb[2], top_k->nb[3], t0 * top_k->nb[1]);
                    ggml_build_forward_expand(gf, top_k);
                }
            }
        } else {
            auto * score = ggml_lightning_indexer(ctx0, iq, ik, iw, lid_mask);
            res->add_fused_node({LLM_FUSED_OP_LIGHTNING_INDEXER, score, il});
            cb(score, "indexer_score", il);

            top_k = ggml_top_k(ctx0, score, n_top_k);
            if (idx_pf_on) {
                ggml_top_k_radix_hint(top_k);
            } else if (llama_arch_is_nano(model.arch, hparams.indexer_n_head)) {
                ggml_top_k_mr_hint(top_k);
            }
            top_k = ggml_cont(ctx0, top_k);
        }
    } else {
        // plain-op scorer (Flash: 8 heads). The h x tokens x cells intermediate is 16 GiB for 2048 tokens over 262144 cells
        // and its element count overflows the int of the CUDA unary kernels, so it is built per tile of query tokens
        // (at most 2^28 elements, 1 GiB, per intermediate) and the tiles are concatenated along the token axis
        if (!is_reserve && model.split_mode() == LLAMA_SPLIT_MODE_TENSOR && llama_nemochonk_alt_attn_enabled()) {
            static std::atomic<int> logged_unfused_lid{-1};
            if (llama_log_once(logged_unfused_lid)) {
                LLAMA_LOG_WARN("%s: alternating-card DSA running plain-op indexer fallback (d=%lld, h=%lld); "
                        "extra per-tile AllReduce occurs unless fused lightning indexer is active\n",
                        __func__, (long long) d, (long long) h);
            }
        }
        ggml_tensor * score = nullptr;
        const int64_t tile  = llama_nc_indexer_tile(n_tok_s, h, n_kv_i, n_stream);
        auto * k_p = ggml_permute(ctx0, ik, 0, 2, 1, 3); // [d, n_kv, 1, n_stream]
        for (int64_t t0 = 0; t0 < n_tok_s; t0 += tile) {
            const int64_t tt = std::min<int64_t>(tile, n_tok_s - t0);
            auto * iq_t = ggml_view_4d(ctx0, iq, d, h, tt, n_stream, iq->nb[1], iq->nb[2], iq->nb[3], t0*iq->nb[2]);
            auto * iw_t = ggml_view_4d(ctx0, iw, h, tt, 1, n_stream, iw->nb[1], iw->nb[2], iw->nb[3], t0*iw->nb[1]);
            auto * mk_t = ggml_view_4d(ctx0, mask, n_kv_i, tt, 1, n_stream, mask->nb[1], mask->nb[2], mask->nb[3], t0*mask->nb[1]);
            auto * q_p  = ggml_permute(ctx0, iq_t, 0, 2, 1, 3);                       // [d, tt, h, n_stream]
            auto * kq   = ggml_mul_mat(ctx0, k_p, q_p);                               // [n_kv, tt, h, n_stream]
            kq = ggml_cont(ctx0, ggml_permute(ctx0, kq, 2, 1, 0, 3));                  // [h, tt, n_kv, n_stream]
            auto * sc = ggml_mul(ctx0, ggml_relu(ctx0, kq), iw_t);                     // iw broadcasts over the cells
            sc = ggml_sum_rows(ctx0, sc);                                              // [1, tt, n_kv, n_stream]
            sc = ggml_cont(ctx0, ggml_permute(ctx0, sc, 2, 1, 0, 3));                  // [n_kv, tt, 1, n_stream]
            sc = ggml_add(ctx0, sc, mk_t);
            score = score ? ggml_concat(ctx0, score, sc, 1) : sc;
        }
        cb(score, "indexer_score", il);

        top_k = ggml_top_k(ctx0, score, n_top_k);
        if (llama_arch_is_nano(model.arch, hparams.indexer_n_head)) {
            ggml_top_k_mr_hint(top_k);
        }
        top_k = ggml_cont(ctx0, top_k);
    }
    cb(top_k, "indexer_top_k", il);
    // LLAMA_M5_SMQA (default 1; =0 or LLAMA_DEFAULTS=legacy off): the sparse MQA op reads only the picked rows of the cache (lane M5-ATTN). Any shape it
    // does not take falls back to the masked flash attention below, which is the unchanged plain graph.
    const int smqa_mode = nc_smqa_mode();
    if (smqa_mode != 0) {
        const char * why = nullptr;
        ggml_tensor * out = build_dsa_smqa(inp, q, K, V, top_k, n_stream, il, &why);
        if (out != nullptr) {
            const uint32_t width_bit = n_tok_s == 1 ? 1u : (n_tok_s <= 8 ? 2u : 4u);
            const uint32_t bit = n_stream > 1 ? (width_bit << 3) : width_bit;
            if (nc_smqa_width_once(bit)) {
                LLAMA_LOG_WARN("%s: [M5-WIRE-ATTN] graph SELECTED sparse MQA (LLAMA_M5_SMQA=%d, width=%s; chosen at graph build, not proof of a run): reads the top-%lld rows of the SJ-KVaRN cache (layer %d, K %s, %lld tokens [%lld streams x %lld tok/stream], cache rows %lld; logged once per width class)\n",
                        __func__, smqa_mode, n_tok_s == 1 ? "decode-1" : (n_tok_s <= 8 ? "draft-2..8" : "prefill"),
                        (long long) n_top_k, il, ggml_type_name(K->type), (long long) n_tokens,
                        (long long) n_stream, (long long) n_tok_s, (long long) K->ne[2]);
            }
            return finish_dsa_out(inp, out, V, il);
        }
        const char * reason = why ? why : "unsupported shape";
        if (nc_smqa_reason_once(reason)) {
            LLAMA_LOG_WARN("%s: [M5-WIRE-ATTN] NOT ENGAGED, plain masked attention: %s (layer %d, %lld tokens, first occurrence of this reason)\n",
                    __func__, reason, il, (long long) n_tokens);
        }
    }

    ggml_tensor * sel = nullptr;
    if (use_packed_sel) {
        sel = ggml_top_k_mask_packed_mrange(ctx0, inp_idx->mrange, top_k, n_kv_i);
        res->add_fused_node({LLM_FUSED_OP_TOP_K_MASK, sel, il});
    } else {
        sel = build_top_k_mask(mask, top_k, il);
    }
    cb(sel, "kq_mask_dsa", il);

    // n_kv_max lets the CUDA flash attention gather the visible cells.
    q = build_attn_turbo_q(q, K, mctx_cur);
    auto * out = build_attn_mha(q, K, V, nullptr, sel, nullptr, nullptr, nullptr, n_top_k, kq_scale, il);
    cb(out, "kqv_out", il);
    GGML_ASSERT(sj_kvarn_pending.body == nullptr && "SJ-KVaRN cache requires the flash-attention path");

    return finish_dsa_out(inp, out, V, il);
}

ggml_tensor * llm_build_nemochonk_base::finish_dsa_out(
        llm_graph_input_attn_kv * inp, ggml_tensor * out, ggml_tensor * V, int il) {
    const auto & l = lw(il);
    out = build_attn_turbo_v_out(out, V, il);
    // the rotation is its own inverse, so undo it on the value side of the output
    if (inp->self_v_rot[il]) {
        out = llama_mul_mat_hadamard(ctx0, out, inp->self_v_rot[il]);
    }
    return build_lora_mm(l.wo, out);
}

// The sparse MQA path of build_dsa. Returns the attention output [256*16, n_tokens] (cache basis undone), or nullptr with *why
// set when this layer / ubatch shape is not supported (the caller then builds the plain masked attention; nothing has been
// added to the graph in that case). Single or multi-stream (1:1 equal streams, contiguous stream ids), SJ-KVaRN scalar 4/4 body,
// F16 or Q8_0 ring.
ggml_tensor * llm_build_nemochonk_base::build_dsa_smqa(
        llm_graph_input_attn_kv * inp, ggml_tensor * q, ggml_tensor * K, ggml_tensor * V, ggml_tensor * top_k,
        int64_t n_stream, int il, const char ** why) {
    const auto * mctx_cur = inp->mctx;
    auto & p = sj_kvarn_pending;
    if (p.body == nullptr)                                { *why = "no SJ-KVaRN body (plain cache)"; return nullptr; }
    if (p.selected != nullptr || p.wush_ao != nullptr || p.kunrot || p.inksj || p.half_side >= 0 || p.swa_plain || mctx_cur->is_sj_kvarn_swa()) {
                                                            *why = "SJ-KVaRN variant (QSA / WUSH / INKKV / half / SWA) not covered"; return nullptr; }
    if (p.bits_k != 4 || p.bits_v != 4 || p.body->op_params[7] != 0) {
                                                            *why = "body is not scalar 4/4"; return nullptr; }
    const int32_t sj_group = (int32_t) mctx_cur->get_sj_kvarn().group;
    if (sj_group != 128)                                  { *why = "SJ-KVaRN group size is not 128 (CUDA op requires G=128)"; return nullptr; }
    if (n_stream < 1 || n_tokens % n_stream != 0 || !ubatch.equal_seqs() || ubatch.is_ragged() || ubatch.is_pos_2d()) {
                                                            *why = "ragged, unequal streams, or 2D pos in the ubatch"; return nullptr; }
    if (ubatch.n_seqs != (uint32_t) n_stream || ubatch.n_seqs_unq != (uint32_t) n_stream) {
                                                            *why = "sequence-to-stream mapping is not 1:1"; return nullptr; }
    if (p.n_kv_streams != nullptr && !p.n_kv_streams->empty() && (int64_t) p.n_kv_streams->size() != n_stream) {
                                                            *why = "SJ-KVaRN stream count mismatch"; return nullptr; }
    if (p.stream_ids != nullptr && !p.stream_ids->empty()) {
        if ((int64_t) p.stream_ids->size() != n_stream)   { *why = "active stream count mismatch"; return nullptr; }
        const uint32_t strm_min = p.strm_min != UINT32_MAX
                ? p.strm_min
                : *std::min_element(p.stream_ids->begin(), p.stream_ids->end());
        for (int64_t s = 0; s < n_stream; ++s) {
            if ((*p.stream_ids)[(size_t) s] != strm_min + (uint32_t) s) {
                                                            *why = "non-contiguous or reordered stream ids"; return nullptr;
            }
        }
    }
    const int64_t T = n_tokens / n_stream;
    if (K->type != GGML_TYPE_F16 && K->type != GGML_TYPE_Q8_0) { *why = "ring/sink K type is not F16 or Q8_0"; return nullptr; }
    if (V->type != K->type)                               { *why = "K and V ring types differ"; return nullptr; }
    if (q->ne[0] != 256 || q->ne[1] != 16 || K->ne[0] != 256 || V->ne[0] != 256 ||
            K->ne[1] != 1 || V->ne[1] != 1 || K->ne[2] < 1 || V->ne[2] != K->ne[2] || K->ne[3] != n_stream || V->ne[3] != n_stream) {
                                                            *why = "head layout is not 16 x 256 with one K/V head per stream"; return nullptr; }
    // tiered KV (--kv-tier): the body may sit in hybrid storage whose evicted records need the tier's device-map lookup; the sparse
    // kernel reads the body pointer directly. Refuse for the whole tier-enabled lifetime so a captured graph cannot turn unsafe.
    if (mctx_cur->kv_tier_on())                           { *why = "tiered KV storage (--kv-tier) is on"; return nullptr; }
    if (!cparams.causal_attn)                             { *why = "non-causal attention (the op always applies the causal bound)"; return nullptr; }
    if (!ggml_smqa_dims_ok_impl(top_k->ne[0], T, n_stream)) { *why = "top-k or token/stream count outside the op limits (top-k <= 4096, T/ns <= 65535, scratch)"; return nullptr; }
    if (T > 8 && nc_smqa_mode() != 2)                     { *why = "prefill gather is opt-in (LLAMA_M5_SMQA=2): larger compute buffer"; return nullptr; }
    if (!ggml_sparse_mqa_prefer_gather((int64_t) mctx_cur->get_n_kv(), T, top_k->ne[0])) {
                                                            *why = "masked tiled pass preferred at this depth (GGML_SMQA_XOVER)"; return nullptr; }
    if (p.desc == nullptr || p.desc->ne[1] != n_stream || mctx_cur->tree1seq_live(&ubatch)) { *why = "descriptor/tree mask"; return nullptr; }
    if (inp->skip_kq_mask) {
        // MTP draft-ahead supplies a GPU-filled F16 mask [0..base_pos+k] U {scratch_cell} (at most n_tokens-1
        // rejected cells masked to -inf). Lightning indexer forces masked cells to -inf before top_k, so when
        // every query row has strictly > top_k unmasked cells (base_pos >= top_k, padded n_kv >= top_k + 512 for
        // graph reuse safety), top_k never selects a rejected cell and SMQA's causal bound (<= scratch_cell) is exact.
        if (n_stream != 1 || !res->mtp_ahead_input || !ubatch.pos ||
                (int64_t) ubatch.pos[0] < top_k->ne[0] ||
                (int64_t) mctx_cur->get_n_kv() < top_k->ne[0] + 512) {
            *why = "custom attention mask (MTP draft-ahead)";
            return nullptr;
        }
    }
    // Mirror the CUDA backend checks (ggml_sparse_mqa_cuda_ok) before adding any node so an unsupported view/body falls back
    // to masked flash attention instead of silently running the op on the CPU backend.
    const size_t kv_row_bytes = ggml_row_size(K->type, 256);
    const size_t k_span = (size_t) (K->ne[2] - 1)*K->nb[2] + kv_row_bytes;
    const size_t v_span = (size_t) (V->ne[2] - 1)*V->nb[2] + kv_row_bytes;
    if (K->nb[0] != ggml_type_size(K->type) || V->nb[0] != ggml_type_size(V->type) ||
            K->nb[2] < kv_row_bytes || V->nb[2] < kv_row_bytes ||
            (n_stream > 1 && (K->nb[3] < k_span || V->nb[3] < v_span)) ||
            !ggml_smqa_view_ok(K, 16) || !ggml_smqa_view_ok(V, 16)) {
                                                            *why = "K/V ring layout or alignment rejected by CUDA op"; return nullptr; }
    if (top_k->type != GGML_TYPE_I32 || top_k->nb[0] != sizeof(int32_t) ||
            top_k->ne[1] != T || top_k->ne[2] != 1 || top_k->ne[3] != n_stream || !ggml_smqa_view_ok(top_k, 4) ||
            p.desc->type != GGML_TYPE_I32 || p.desc->nb[0] != sizeof(int32_t) || p.desc->ne[0] < GGML_SJKVARN_DESC_N_ENTRIES ||
            !ggml_smqa_view_ok(p.desc, 4)) {
                                                            *why = "indices/descriptor alignment or type rejected by CUDA op"; return nullptr; }
    const size_t rec_bytes = ggml_sj_kvarn_rec_bytes(256, sj_group, p.bits_k, p.bits_v);
    if (p.body->type != GGML_TYPE_I8 || !ggml_is_contiguous(p.body) || !ggml_smqa_view_ok(p.body, 4) ||
            rec_bytes == 0 || ggml_nbytes(p.body) == 0 || ggml_nbytes(p.body) % rec_bytes != 0) {
                                                            *why = "SJ-KVaRN body storage rejected by CUDA op"; return nullptr; }
    if (!p.fused_rot && ggml_is_contiguous(q) && q->type == GGML_TYPE_F32 && !ggml_smqa_view_ok(q, 16)) {
                                                            *why = "q alignment or stride rejected by CUDA op"; return nullptr; }

    const int group = p.rot_group ? p.rot_group : 256;
    // q is in the cache basis already unless the FA node would have rotated it itself (fused rotation)
    if (p.fused_rot) {
        q = ggml_turbo_wht(ctx0, ggml_is_contiguous(q) ? q : ggml_cont(ctx0, q), 0, group, nullptr);
    }
    if (!ggml_is_contiguous(q)) { q = ggml_cont(ctx0, q); }
    if (q->type != GGML_TYPE_F32) { q = ggml_cast(ctx0, q, GGML_TYPE_F32); }
    q = ggml_reshape_4d(ctx0, q, 256, 16, T, n_stream);
    // K/V [d, 1, rows, ns] -> [d, rows, 1, ns], the layout of the op
    auto * k = ggml_permute(ctx0, K, 0, 2, 1, 3);
    auto * v = ggml_permute(ctx0, V, 0, 2, 1, 3);
    auto * idx = ggml_is_contiguous(top_k) ? ggml_reshape_4d(ctx0, top_k, top_k->ne[0], T, 1, n_stream) : top_k;
    auto * op = ggml_sparse_mqa(ctx0, q, k, v, idx, p.desc, 1.0f/sqrtf(float(n_embd_head_k)));
    ggml_sparse_mqa_set_sj_kvarn(op, p.body, p.bits_k, p.bits_v, sj_group);
    cb(op, "smqa_out", il);
    p = {}; // consumed, as build_attn_mha does
    // output is in the cache basis: undo the rotation (3D contiguous view matches single-stream WHT)
    ggml_tensor * out = ggml_turbo_wht(ctx0, ggml_reshape_3d(ctx0, op, 256, 16, n_tokens), 1, group, nullptr);
    return ggml_reshape_2d(ctx0, out, 256*16, n_tokens);
}

// linear attention layer. Three chained delta updates per token (Householder-style), one q read after the last.
ggml_tensor * llm_build_nemochonk_base::build_gdp(llm_graph_input_rs * inp, ggml_tensor * x, int il) {
    const auto & l = model.layers[il];
    const int64_t h = hparams.ssm_n_group;
    const int64_t d = hparams.ssm_d_state;
    const int64_t v = hparams.ssm_d_inner/h;
    const int64_t r = hparams.ssm_householder_count;
    const int64_t t = ubatch.n_seq_tokens;
    const int64_t s = ubatch.n_seqs;
    const int64_t channels = h*(d + r*(d + v));
    GGML_ASSERT(ubatch.equal_seqs() && t*s == n_tokens);

#ifdef LLAMA_M5_HAVE_GDP_NET
    // [GDP-TAPEFOLD] Single-kernel SMEM-fused deferred tape-folding path for verify/decode (1 <= T <= 8).
    // Eliminates concat, conv snapshot writes, ssm_conv, silu, q/k L2Norm, gate elementwise ops, state snapshots,
    // rollback copies, and post-GDP gated RMSNorm launches (0 extra prefill allocation; T > 8 falls through below).
    if (gdp_tf_ctrl != nullptr && hparams.ssm_gdp_tapefold && inp->mctx->get_gdp_tapefold() &&
            t >= 1 && t <= GGML_GDP_TAPE_MAX_TOK &&
            inp->mctx->get_gdp_tape_l(il) != nullptr && inp->mctx->get_gdp_params_l(il) != nullptr) {
        auto * raw_q     = build_lora_mm(l.wq, x);
        auto * raw_k     = build_lora_mm(l.wk, x);
        auto * raw_v     = build_lora_mm(l.wv, x);
        auto * raw_beta  = build_lora_mm(l.ssm_beta, x);
        auto * raw_alpha = build_lora_mm(l.ssm_alpha, x);
        auto * raw_wg    = build_lora_mm(l.wg, x);

        auto * out_tf = ggml_gdp_net_tapefold(ctx0,
                inp->mctx->get_s_l(il),
                inp->mctx->get_r_l(il),
                inp->mctx->get_gdp_tape_l(il),
                l.ssm_conv1d,
                gdp_tf_ctrl,
                inp->mctx->get_gdp_params_l(il),
                raw_q, raw_k, raw_v, raw_beta, raw_alpha, raw_wg,
                h, d, v, r, t, GGML_GDP_TAPE_MAX_TOK,
                1e-6f, hparams.f_norm_rms_eps, hparams.ssm_decay_min);
        return build_lora_mm(l.wo, out_tf);
    }
#endif

    // q, k (r per token), v (r per token) in one conv; the converter put the updates of k, v and beta update-major
    auto * qkv = ggml_concat(ctx0, build_lora_mm(l.wq, x), build_lora_mm(l.wk, x), 0);
    qkv = ggml_concat(ctx0, qkv, build_lora_mm(l.wv, x), 0);
    qkv = ggml_reshape_3d(ctx0, qkv, channels, t, s);
    auto * conv  = build_conv_state(inp, inp->mctx->get_r_l(il), qkv, hparams.ssm_d_conv, channels, il);
    auto * mixed = ggml_silu(ctx0, ggml_ssm_conv(ctx0, conv, l.ssm_conv1d));

    auto part = [&](int64_t offset, int64_t width, int64_t steps) {
        return ggml_view_4d(ctx0, mixed, width, h, steps, n_tokens,
                width*mixed->nb[0], width*h*mixed->nb[0], mixed->nb[1], offset*mixed->nb[0]);
    };
    auto * q     = build_gdn_l2_norm(ctx0, part(0,   d, 1), 1e-6f);
    auto * k     = build_gdn_l2_norm(ctx0, part(h*d, d, r), 1e-6f);
    auto * value = part(h*d*(1 + r), v, r);
    auto * beta = ggml_sigmoid(ctx0, build_lora_mm(l.ssm_beta, x));
    auto * g = ggml_softplus(ctx0, ggml_add(ctx0, build_lora_mm(l.ssm_alpha, x), l.ssm_dt_b));
    g = ggml_mul(ctx0, g, l.ssm_a);
    if (hparams.ssm_decay_min < 0.0f) {
        g = ggml_clamp(ctx0, g, hparams.ssm_decay_min, 0.0f);
    }

    auto * states = inp->mctx->get_s_l(il);
    ggml_tensor * out = nullptr; // [v, h, n_tokens]: the output of the last update of every token

    if (hparams.ssm_gdp_fused) {
#ifdef LLAMA_M5_HAVE_GDP_NET
        // fused op (lane M5-GDP, handoffs/M5-GDP.md section 0): q [d,h,n], k [d,h,r,n], v [v,h,r,n] (no pad), beta [h,r,n],
        // decay [h,n] (log factor, no pad), state [d,v,h,n_seqs]. Result [v*h, n + n_snap*d*n_seqs]: the n attention rows,
        // then n_snap state snapshots, most recent first, counted in TOKENS.
        // Sequential arithmetic (default) matches the unfused exact F32 CUDA kernel order (GGML_CUDA_GDN_CHUNKED=0);
        // with default GGML_CUDA_GDN_CHUNKED=1 the unfused path switches to FP16 chunked tensor-core MMA at t >= 22.
        // the memory decides how many groups this ubatch writes: min(t, K), or fewer under the ring layout / LLAMA_RS_KEEP_BASE
        // (inp->n_written, the number of destination rows of rs_wr per sequence), as build_recurrent_attn_upd does
        const bool tf_prefill_1plane = inp->mctx->get_gdp_tapefold();
        const int64_t K = (int64_t) cparams.n_rs_seq + 1;
        const int64_t n_written = tf_prefill_1plane ? 1 : (inp->rs_wr != nullptr ? (int64_t) inp->n_written : std::min<int64_t>(t, K));
        GGML_ASSERT(n_written >= 1 && n_written <= t);
        auto * state = ggml_reshape_4d(ctx0, build_rs(inp, states, hparams.n_embd_s(il), s), d, v, h, s);
        auto * res_g = ggml_gdp_net(ctx0,
                ggml_reshape_3d(ctx0, q, d, h, n_tokens),
                k, value,
                ggml_reshape_3d(ctx0, beta, h, r, n_tokens),
                g, state, (int) n_written);
        const size_t es = ggml_element_size(res_g);
        out = ggml_view_2d(ctx0, res_g, v*h, n_tokens, res_g->nb[1], 0);
        out = ggml_cont(ctx0, out);
        const int64_t D = hparams.n_embd_s(il);
        auto * snaps = ggml_view_3d(ctx0, res_g, D, s, n_written, D*es, D*s*es, (size_t) n_tokens*v*h*es);
        if (cparams.n_rs_seq == 0 || tf_prefill_1plane) {
            ggml_build_forward_expand(gf, ggml_cpy(ctx0, snaps,
                    ggml_view_2d(ctx0, states, D, s, states->nb[1], inp->head_eff()*ggml_row_size(states->type, D))));
        } else {
            write_state_snapshots(inp, states, snaps, t, il);
        }
#else
        GGML_ABORT("LLAMA_M5_GDP_FUSED needs ggml_gdp_net (define LLAMA_M5_HAVE_GDP_NET)");
#endif
    } else {
        // padded plain-op form (the reference maths): decay on the first update, read on the last one
        q = ggml_pad_ext(ctx0, q, 0, 0, 0, 0, r - 1, 0, 0, 0);
        g = ggml_pad(ctx0, ggml_reshape_3d(ctx0, g, h, 1, n_tokens), 0, r - 1, 0, 0);

        // the delta-net kernel expects a square state: values padded 64 -> 128 stay 0 for ever
        value = ggml_pad(ctx0, value, d - v, 0, 0, 0);
        auto * state = ggml_reshape_4d(ctx0, build_rs(inp, states, hparams.n_embd_s(il), s), d, d, h, s);
        out = build_recurrent_attn_upd(inp, states,
                ggml_reshape_4d(ctx0, q,     d, h, t*r, s),
                ggml_reshape_4d(ctx0, k,     d, h, t*r, s),
                ggml_reshape_4d(ctx0, value, d, h, t*r, s),
                ggml_reshape_4d(ctx0, g,     1, h, t*r, s),
                ggml_reshape_4d(ctx0, beta,  1, h, t*r, s), state, il, r);
        // the last update of every token, first 64 value columns. out is contiguous (S_v, H, steps, n_seqs) here
        // (build_recurrent_attn_upd guarantees it), so r*nb[2] is the true stride between tokens across sequences too
        GGML_ASSERT(ggml_is_contiguous(out));
        out = ggml_view_3d(ctx0, out, v, h, n_tokens, out->nb[1], r*out->nb[2], (r - 1)*out->nb[2]);
        out = ggml_cont_2d(ctx0, out, v*h, n_tokens);
    }

    // mamba2-style output gate, per-head RMS norm, output projection
    out = ggml_mul(ctx0, out, ggml_silu(ctx0, build_lora_mm(l.wg, x)));
    out = ggml_rms_norm(ctx0, ggml_reshape_3d(ctx0, out, v, h, n_tokens), hparams.f_norm_rms_eps);
    out = ggml_mul(ctx0, ggml_reshape_2d(ctx0, out, v*h, n_tokens), l.ssm_norm);
    return build_lora_mm(l.wo, out);
}

llama_model_nemochonk::graph::graph(const llm_graph_params & params) :
    llm_build_nemochonk_base(params) {
    // [B1] layer range of this graph: the whole model unless layer-major prefill builds one slice [b1_l0, b1_l1)
    const int  b1_l0    = b1_il0;
    const int  b1_l1    = b1_il1 < 0 ? (int) n_layer : b1_il1;
    const bool b1_full  = b1_l0 == 0 && b1_l1 == (int) n_layer;
    const bool b1_first = b1_l0 == 0;
    const bool b1_last  = b1_l1 == (int) n_layer;
    GGML_ASSERT(0 <= b1_l0 && b1_l0 < b1_l1 && b1_l1 <= (int) n_layer);
    GGML_ASSERT((b1_first && b1_last) || b1_carry != nullptr);

    bool b1_has_dsa = false;
    for (int il = b1_l0; il < b1_l1; ++il) {
        if (!hparams.is_recr(il)) {
            b1_has_dsa = true;
            break;
        }
    }

    auto * inp = build_inp_mem_hybrid();
    auto * ids = b1_last  ? build_inp_out_ids()           : nullptr;
    auto * x   = b1_first ? build_inp_embd(model.tok_embd) : nullptr;

    // the indexer cache sits next to the attention cache and shares its cells
    const auto * mctx_hyb = static_cast<const llama_memory_hybrid_idx_context *>(inp->mctx);
    llm_graph_input_nc_idx * inp_idx = b1_has_dsa ? build_inp_nc_idx(mctx_hyb) : nullptr;

    // [GDP-TAPEFOLD] Allocate shared per-step control input for T <= 8 verify/decode batches (0 prefill overhead)
    const auto * mctx_recr = inp->get_recr() ? inp->get_recr()->mctx : nullptr;
    const bool use_gdp_tf = b1_full && hparams.ssm_gdp_tapefold && mctx_recr != nullptr && mctx_recr->get_gdp_tapefold() &&
            ubatch.equal_seqs() && ubatch.n_seq_tokens >= 1 && ubatch.n_seq_tokens <= (uint32_t) GGML_GDP_TAPE_MAX_TOK &&
            (is_reserve || mctx_recr->is_gdp_tapefold_live());
    if (use_gdp_tf) {
        auto inp_tf = std::make_unique<llm_graph_input_gdp_tapefold>(mctx_recr, ubatch.n_seqs, ubatch.n_seq_tokens);
        inp_tf->ctrl = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, GGML_GDP_TF_CTRL_STRIDE, ubatch.n_seqs);
        ggml_set_input(inp_tf->ctrl);
        gdp_tf_ctrl = inp_tf->ctrl;
        res->add_input(std::move(inp_tf));
        // Keep s_copy allocated for llm_graph_input_rs::set_input even when all recurrent layers take tapefold
        ggml_build_forward_expand(gf, inp->get_recr()->s_copy);
    }

    // three residual streams, all starting from the embedding. Read: one scalar per stream, then the layer norm. Write: the
    // streams keep their own residual (a diagonal 3 x 3) plus the layer update scaled by one scalar per stream.
    const int64_t n_stream = hparams.dsv4_hc_mult;
    // [NANO-CLIMB Unit B] LLAMA_NANO_FUSE_TAIL=1 (default OFF): N=1 decode only. Emits the two independent MoE
    // pre-attention/shortcut reads before both RMSNorms so {RMS_NORM_0, MUL_0, RMS_NORM_1, MUL_1} are strictly
    // adjacent for the bit-exact 2-CTA dual RMSNorm kernel; residual write+add fuses directly on the unchanged
    // {MUL_MAT(w, u), ADD} pattern. Flag-off and N > 1 keep the exact unmodified plain graph.
    const bool fuse_tail_n1 = b1_full && n_tokens == 1 && llama_model_nano_hc_tail_enabled(&model);
    if (fuse_tail_n1 && !is_reserve) {
        static std::atomic<int> logged{-1};
        if (llama_log_once(logged)) {
            LLAMA_LOG_INFO("%s: [NANO-TAIL] LLAMA_NANO_FUSE_TAIL=1 (N=1): bit-exact write_add + dual_rms_norm scheduling active\n", __func__);
        }
    }

    // streams are [n_stream, n_embd*n_tokens]: the stream index runs fastest
    ggml_tensor * streams = nullptr;
    if (b1_first) {
        streams = ggml_repeat_4d(ctx0, ggml_reshape_2d(ctx0, x, 1, n_embd*n_tokens), n_stream, n_embd*n_tokens, 1, 1);
    } else {
        GGML_ASSERT(b1_carry->type == GGML_TYPE_F32 && b1_carry->ne[0] == n_stream &&
                    b1_carry->ne[1] == n_embd * n_tokens && b1_carry->ne[2] == 1 && b1_carry->ne[3] == 1 &&
                    ggml_is_contiguous(b1_carry));
        streams = b1_carry;
    }
    auto read = [&](ggml_tensor * weights, ggml_tensor * norm, int il) {
        auto * sum = build_lora_mm(weights, streams);
        return build_norm(ggml_reshape_2d(ctx0, sum, n_embd, n_tokens), norm, nullptr, LLM_NORM_RMS, il);
    };
    auto write = [&](ggml_tensor * mix, ggml_tensor * weights, ggml_tensor * update) {
        auto * w = ggml_reshape_2d(ctx0, weights, 1, n_stream);
        auto * u = ggml_reshape_2d(ctx0, update, 1, n_embd*n_tokens);
        streams = ggml_add(ctx0, build_lora_mm(mix, streams), build_lora_mm(w, u));
    };

    for (int il = b1_l0; il < b1_l1; ++il) {
        const auto & l = model.layers[il];
        nanopf_exact = {};
        nanopf_exact_handoff exact_early;
        ggml_tensor * logits_early = nullptr;

        // Blocker #2: decide exact-PF eligibility BEFORE building cur or shortcut so ALL disabled and
        // ineligible paths (including legacy prefetch) keep the exact base construction and expansion order.
        const int64_t exact_n_used = hparams.n_expert_used(il);
        int32_t exact_cache_il = -1;
        if (b1_full && llama_moe_og_exact_enabled() &&
                l.hc_moe_read && l.ffn_norm && l.ffn_gate_inp && l.ffn_up_exps && l.ffn_down_exps &&
                !l.has_moe_bucket_split() && moe_cache != nullptr && !cparams.cb_eval &&
                !cparams.embeddings && n_tokens == 1 && ubatch.n_seqs == 1 && n_outputs == 1 &&
                cparams.ctx_type == LLAMA_CONTEXT_TYPE_DEFAULT &&
                hparams.n_expert_groups <= 1 &&
                exact_n_used > 0 && exact_n_used <= GGML_MOE_OG_MAX_IDS &&
                !moe_cache->ssd_skip_enabled() &&
                (loras == nullptr || loras->empty()) &&
                (hadamard_rotations == nullptr || hadamard_rotations->empty()) &&
                moe_stream == nullptr &&
                !(getenv("GGML_MOE_SKIP_POLICY") || getenv("GGML_MOE_SKIP_TRACE"))) {
            const int32_t cand_il = moe_cache->layer_for_experts(l.ffn_down_exps, il);
            if (cand_il >= 0 && moe_cache->og_exact_supports_layer(cand_il, l.ffn_up_exps, l.ffn_down_exps, exact_n_used)) {
                exact_cache_il = cand_il;
            }
        }

        ggml_tensor * cur      = nullptr;
        ggml_tensor * shortcut = nullptr;
        if (exact_cache_il >= 0) {
            // fork (NANO-EXACT-PF, LLAMA_NANO_EXACT_PF=1, N=1 eligible layer only):
            // Emit shortcut -> exact router -> EXACT_BEGIN BEFORE hc_attn_read + attn_norm so the pre-attention
            // read also runs inside the copy overlap window.
            shortcut = read(l.hc_moe_read, l.ffn_pre_exp_norm, il);

            ggml_tensor * logits_e = build_lora_mm(l.ffn_gate_inp, shortcut);
            if (hparams.expert_router_f32) {
                ggml_prec_set_acc(logits_e, GGML_PREC_F32);
            }
            cb(logits_e, "ffn_moe_logits", il);

            ggml_tensor * probs_e = ggml_sigmoid(ctx0, logits_e);
            cb(probs_e, "ffn_moe_probs", il);

            ggml_tensor * sel_probs_e = probs_e;
            if (l.ffn_exp_probs_b != nullptr) {
                sel_probs_e = ggml_add(ctx0, hparams.router_bias_on_logits ? logits_e : probs_e, l.ffn_exp_probs_b);
                cb(sel_probs_e, "ffn_moe_probs_biased", il);
            }

            ggml_tensor * sel_e = ggml_argsort_top_k(ctx0, sel_probs_e, exact_n_used);
            cb(sel_e->src[0], "ffn_moe_argsort", il);
            cb(sel_e, "ffn_moe_topk", il);

            ggml_tensor * probs_3d = ggml_reshape_3d(ctx0, probs_e, 1, hparams.n_expert, n_tokens);
            ggml_tensor * weights_e = ggml_get_rows(ctx0, probs_3d, sel_e);
            cb(weights_e, "ffn_moe_weights", il);

            if (hparams.expert_weights_norm) {
                weights_e = ggml_reshape_2d(ctx0, weights_e, exact_n_used, n_tokens);
                ggml_tensor * w_sum = ggml_sum_rows(ctx0, weights_e);
                cb(w_sum, "ffn_moe_weights_sum", il);
                if (hparams.expert_weights_norm_eps > 0.0f) {
                    w_sum = ggml_scale_bias(ctx0, w_sum, 1.0f, hparams.expert_weights_norm_eps);
                } else {
                    w_sum = ggml_clamp(ctx0, w_sum, 6.103515625e-5, INFINITY);
                }
                cb(w_sum, "ffn_moe_weights_sum_clamped", il);
                weights_e = ggml_div(ctx0, weights_e, w_sum);
                cb(weights_e, "ffn_moe_weights_norm", il);
                weights_e = ggml_reshape_3d(ctx0, weights_e, 1, exact_n_used, n_tokens);
            }
            if (hparams.expert_weights_scale != 0.0f && hparams.expert_weights_scale != 1.0f) {
                weights_e = ggml_scale(ctx0, weights_e, hparams.expert_weights_scale);
                cb(weights_e, "ffn_moe_weights_scaled", il);
            }
            ggml_build_forward_expand(gf, weights_e);

            ggml_tensor * og_ids_1d = ggml_reshape_1d(ctx0, sel_e, exact_n_used);
            const bool proj_pipe = llama_moe_og_exact_proj_enabled();
            ggml_tensor * begin_node = moe_cache->og_exact_begin(ctx0, og_ids_1d, exact_cache_il, 1, exact_n_used, proj_pipe);
            GGML_ASSERT(begin_node != nullptr && "[NANO-EXACT-PF] og_exact_begin failed after og_exact_supports_layer succeeded");
            ggml_backend_sched_set_tensor_backend(sched, begin_node, moe_cache->backend(exact_cache_il));
            cb(begin_node, "ffn_moe_og_exact_begin", il);
            ggml_build_forward_expand(gf, begin_node);
            exact_early.ids     = sel_e;
            exact_early.ids_1d  = og_ids_1d;
            exact_early.weights = weights_e;
            exact_early.begin   = begin_node;

            cur = read(l.hc_attn_read, l.attn_norm, il);
            cb(cur, "attn_norm", il);
            ggml_build_forward_expand(gf, cur);
        } else if (fuse_tail_n1 && l.hc_moe_read != nullptr) {
            // [NANO-CLIMB Unit B] both stream reads first so the two RMSNorms are adjacent (dual_rms_norm)
            auto * ra = ggml_reshape_2d(ctx0, build_lora_mm(l.hc_attn_read, streams), n_embd, n_tokens);
            auto * rs = ggml_reshape_2d(ctx0, build_lora_mm(l.hc_moe_read,  streams), n_embd, n_tokens);
            ggml_build_forward_expand(gf, ra);
            ggml_build_forward_expand(gf, rs);
            cur      = build_norm(ra, l.attn_norm,        nullptr, LLM_NORM_RMS, il);
            shortcut = build_norm(rs, l.ffn_pre_exp_norm, nullptr, LLM_NORM_RMS, il);
            cb(cur, "attn_norm", il);
            ggml_build_forward_expand(gf, cur);
            ggml_build_forward_expand(gf, shortcut);
        }
        if (exact_cache_il < 0) {
            if (!(fuse_tail_n1 && l.hc_moe_read != nullptr)) {
                // Exact base order (a7ae48a9d): cur first, then shortcut, unconditionally expand cur before legacy prefetch.
                cur      = read(l.hc_attn_read, l.attn_norm, il);
                // the shortcut reads the streams before the attention update of this layer
                shortcut = l.hc_moe_read ? read(l.hc_moe_read, l.ffn_pre_exp_norm, il) : nullptr;
                cb(cur, "attn_norm", il);
                ggml_build_forward_expand(gf, cur);
            }
            // fork (NANOPF): router-first expert prefetch (verbatim base path when exact-PF is off or ineligible).
            if (b1_full && shortcut && l.ffn_gate_inp && moe_cache != nullptr && (cparams.moe_prefetch != 0 || moe_cache->og_idle_prefetch_active()) && !cparams.cb_eval &&
                    n_tokens > 0 && n_tokens <= 8 && n_tokens*hparams.n_expert_used(il) <= GGML_MOE_OG_MAX_IDS && cparams.ctx_type == LLAMA_CONTEXT_TYPE_DEFAULT &&
                    moe_cache->og_prefetch_active()) {
                logits_early = build_lora_mm(l.ffn_gate_inp, shortcut);
                cb(logits_early, "ffn_moe_logits", il);
                // rank the experts the way the router selects them (gate, then the selection bias), not by the raw logits
                ggml_tensor * pf_scores = logits_early;
                if (l.ffn_exp_probs_b) {
                    pf_scores = ggml_add(ctx0, hparams.router_bias_on_logits ? logits_early : ggml_sigmoid(ctx0, logits_early), l.ffn_exp_probs_b);
                }
                if (l.has_moe_bucket_split()) {
                    // fork (PFPRIOR): submit prefetch per bucket (coldest first), skipping earlier buckets sharing a tail.
                    const int n_b = l.bucket_count();
                    auto submit = [&](int32_t row, const char * name) {
                        if (!moe_cache->get_slot_map(row, n_tokens, hparams.n_expert_used(il), false)) {
                            return false;
                        }
                        ggml_tensor * node = moe_cache->og_prefetch(ctx0, pf_scores, row);
                        if (!node) {
                            return false;
                        }
                        ggml_backend_sched_set_tensor_backend(sched, node, moe_cache->backend(row));
                        cb(node, name, il);
                        ggml_build_forward_expand(gf, node);
                        return true;
                    };
                    int32_t last_submitted_row = -1;
                    for (int b = n_b - 1; b >= 0; --b) {
                        const int32_t row = moe_cache->layer_for_experts(l.bucket_down(b), il);
                        if (last_submitted_row >= 0 && moe_cache->og_prefetch_shares_tail(row, last_submitted_row)) {
                            continue;
                        }
                        const char * pname = (n_b == 2)
                            ? (b == 1 ? "ffn_moe_nanopf_cold" : "ffn_moe_nanopf_hot")
                            : "ffn_moe_nanopf_bucket";
                        if (submit(row, pname)) {
                            last_submitted_row = row;
                        }
                    }
                } else if (ggml_tensor * pf_node = moe_cache->og_prefetch(ctx0, pf_scores, il)) {
                    ggml_backend_sched_set_tensor_backend(sched, pf_node, moe_cache->backend(il));
                    cb(pf_node, "ffn_moe_nanopf", il);
                    ggml_build_forward_expand(gf, pf_node);
                }
            }
        }
        if ((size_t) il < cparams.embeddings_layer_inp.size() && cparams.embeddings_layer_inp[il]) {
            // Keep cur's "attn_norm-<il>" name intact for CUDA Q/K/V concurrency fusion (cur is already expanded above).
            res->t_layer_inp[il] = cur;
        }
        auto attention = [&] {
            if (hparams.is_recr(il)) {
                cur = build_gdp(inp->get_recr(), cur, il);
            } else {
                auto * q = ggml_reshape_3d(ctx0, build_lora_mm(l.wq, cur), n_embd_head_k, n_head, n_tokens);
                auto * k = ggml_reshape_3d(ctx0, build_lora_mm(l.wk, cur), n_embd_head_k, hparams.n_head_kv(il), n_tokens);
                auto * v = ggml_reshape_3d(ctx0, build_lora_mm(l.wv, cur), n_embd_head_v, hparams.n_head_kv(il), n_tokens);
                cur = build_dsa(inp->get_attn(), mctx_hyb, inp_idx, cur, q, k, v, il);
            }
            write(l.hc_attn_mix, l.hc_attn_write, cur);
            if (l.ffn_norm) {
                cur = read(l.hc_ffn_read, l.ffn_norm, il);
            }
        };
        // Exact prefetch already started the lookup and builds the shared expert before entering build_moe_ffn.
        // Fallback collection needs exactly one route output per layer even if an early lookup would decline.
        if (b1_full && exact_cache_il < 0 && !ubatch.verify_collect_ids && shortcut && l.ffn_norm && moe_cache && moe_cache->og_early_demand() && !cparams.cb_eval &&
                !moe_stream && n_tokens > 0 && n_tokens <= 8 && n_tokens*hparams.n_expert_used(il) <= moe_cache->og_id_limit() &&
                cparams.ctx_type == LLAMA_CONTEXT_TYPE_DEFAULT) {
            // The shared expert reads cur after attention. The router and routed projections only need shortcut.
            moe_overlap = [&] {
                attention();
                ggml_build_forward_expand(gf, cur);
            };
        } else {
            attention();
        }
        if (l.ffn_norm) {
            if (shortcut) {
                nanopf_exact  = exact_early;
                nanopf_logits = logits_early;
                cur = build_latent_moe(cur, shortcut, il);
            } else {
                cur = build_ffn(cur,
                        l.ffn_up,   nullptr, nullptr,
                        nullptr,    nullptr, nullptr,
                        l.ffn_down, nullptr, nullptr,
                        nullptr,
                        LLM_FFN_RELU_SQR, LLM_FFN_PAR, il);
            }
            write(l.hc_ffn_mix, l.hc_ffn_write, cur);
        }
        if (cvec && cvec_rows_mode != LLAMA_CVEC_ROWS_NONE && cvec->tensor_for(il) != nullptr) {
            // streams is [n_stream, n_embd * n_tokens]; project each stream along n_embd then restore layout
            auto * s_in   = ggml_is_contiguous(streams) ? streams : ggml_cont(ctx0, streams);
            auto * s3     = ggml_reshape_3d(ctx0, s_in, n_stream, n_embd, n_tokens);
            auto * s_embd = ggml_cont(ctx0, ggml_permute(ctx0, s3, 1, 0, 2, 3));
            s_embd        = build_cvec(s_embd, il);
            auto * s_back = ggml_cont(ctx0, ggml_permute(ctx0, s_embd, 1, 0, 2, 3));
            streams       = ggml_reshape_2d(ctx0, s_back, n_stream, n_embd * n_tokens);
        }
        cb(streams, "l_out", il);
    }
    if (!b1_last) {
        // [B1] hand the wide residual streams to the next layer range; this graph has no outputs
        GGML_ASSERT(streams->type == b1_carry->type && b1_carry->ne[0] == streams->ne[0] &&
                    b1_carry->ne[1] == streams->ne[1] && b1_carry->ne[2] == streams->ne[2] &&
                    b1_carry->ne[3] == streams->ne[3]);
        ggml_build_forward_expand(gf, ggml_cpy(ctx0, streams, b1_carry));
        return;
    }
    x = read(model.hc_head_read, model.output_norm, -1);
    if ((size_t) n_layer < cparams.embeddings_layer_inp.size() && cparams.embeddings_layer_inp[n_layer]) {
        res->t_layer_inp[n_layer] = x;
        cb(res->t_layer_inp[n_layer], "layer_inp", n_layer);
        ggml_build_forward_expand(gf, res->t_layer_inp[n_layer]);
    }

    // the MTP head reads the normed output of every token
    if (crop_before_nextn(ids)) {
        x = ggml_get_rows(ctx0, x, ids);
    }
    cb(x, "h_nextn", -1);
    res->t_h_nextn = x;
    if (crop_after_nextn(ids)) {
        x = ggml_get_rows(ctx0, x, ids);
    }
    cb(x, "result_norm", -1);
    res->t_embd = x;
    if (model.output_tier[0] != nullptr) {
        const int n_tiers = model.output_tier[2] ? 3 : model.output_tier[1] ? 2 : 1;
        for (int t = 0; t < n_tiers; ++t) {
            if (hadamard_rotations != nullptr && hadamard_rotations->count(model.output_tier[t])) {
                GGML_ABORT("nemochonk: a Hadamard rotation on the frequency-tiered output head is not supported");
            }
        }
        res->t_logits = llama_head_tiers_logits(ctx0, model.output_tier, n_tiers, model.output_tier_map, x);
    } else {
        const bool allow_q8mv_head = n_tokens == 1 && ggml_is_nano_q8mv_head_weight(model.output);
        res->t_logits = build_lora_mm(model.output, x, model.output_s, allow_q8mv_head);
    }
    cb(res->t_logits, "result_output", -1);
}

// draft head: [enorm(e) ; hnorm(h)] -> eh_proj, then one sparse attention and one expert block on a single residual stream.
// Same sparse attention as the trunk, on the draft context's own hybrid memory (attention + indexer cache, no recurrent layer).
llama_model_nemochonk::graph_mtp::graph_mtp(const llm_graph_params & params) :
    llm_build_nemochonk_base(params) {
    nanopf_exact  = {};
    nanopf_logits = nullptr;
    LLM_MTP_REQUIRE(hparams.n_layer_nextn == 1 && "NemoChonk MTP has a single block");
    ASSERT_EMBD_OR_TOKEN(ubatch);

    const int il = hparams.n_layer();
    if (weight_remap != nullptr && !weight_remap->empty()) {
        mtp_layer_il = il;
        mtp_layer_remapped = model.layers[il];
        auto rm = [&](ggml_tensor *& t) { t = remap_weight(t); };
        auto & lr = mtp_layer_remapped;
        rm(lr.attn_norm);
        rm(lr.wq); rm(lr.wk); rm(lr.wv); rm(lr.wo);
        rm(lr.indexer_q_norm); rm(lr.indexer_q_norm_b);
        rm(lr.indexer_k_norm); rm(lr.indexer_k_norm_b);
        rm(lr.indexer_attn_q_b); rm(lr.indexer_attn_k); rm(lr.indexer_proj);
        rm(lr.ffn_norm); rm(lr.ffn_pre_exp_norm);
        rm(lr.ffn_gate_inp); rm(lr.ffn_exp_probs_b);
        rm(lr.ffn_latent_down); rm(lr.ffn_latent_up); rm(lr.ffn_routed_norm);
        rm(lr.ffn_up_shexp); rm(lr.ffn_down_shexp);
        rm(lr.ffn_up_exps); rm(lr.ffn_down_exps);
        rm(lr.ffn_exps_perm);
        rm(lr.ffn_exps_perm_up); rm(lr.ffn_exps_perm_down);
        rm(lr.ffn_up_exps_hot); rm(lr.ffn_down_exps_hot);
        rm(lr.ffn_up_exps_cold); rm(lr.ffn_down_exps_cold);
        rm(lr.ffn_exps_bucket_hot_map); rm(lr.ffn_exps_bucket_cold_map);
        for (int b = 0; b < LLAMA_MOE_MAX_BUCKETS; ++b) {
            rm(lr.ffn_up_exps_bk[b]); rm(lr.ffn_down_exps_bk[b]);
            rm(lr.ffn_exps_bucket_map_bk[b]); rm(lr.ffn_exps_bucket_map_up_bk[b]);
        }
        rm(lr.nextn.eh_proj); rm(lr.nextn.enorm); rm(lr.nextn.hnorm);
        rm(lr.nextn.shared_head_norm);
    }
    const auto & l = lw(il);
    ggml_tensor * tok_embd_w = remap_weight(model.tok_embd);
    ggml_tensor * head_w     = remap_weight(model.output);
    ggml_tensor * head_s     = remap_weight(model.output_s);

    LLM_MTP_REQUIRE(l.nextn.eh_proj && l.nextn.enorm && l.nextn.hnorm && l.nextn.shared_head_norm &&
            "MTP block missing, load the model with MTP enabled");

    const bool use_ahead = params.mtp_ahead_active && params.mtp_ahead_h != nullptr && params.mtp_ahead_mask != nullptr;

    ggml_tensor * e = nullptr;
    ggml_tensor * h = nullptr;
    if (use_ahead) {
        if (params.mtp_ahead_embd != nullptr) {
            e = ggml_view_2d(ctx0, params.mtp_ahead_embd, hparams.n_embd_inp(), n_tokens,
                    params.mtp_ahead_embd->nb[1], 0);
        } else {
            LLM_MTP_REQUIRE(params.mtp_ahead_tokens != nullptr);
            ggml_tensor * tok_v = ggml_view_1d(ctx0, params.mtp_ahead_tokens, n_tokens, 0);
            e = ggml_get_rows(ctx0, tok_embd_w, tok_v);
        }
        cb(e, "mtp_tok_embd", il);
        h = ggml_view_2d(ctx0, params.mtp_ahead_h, hparams.n_embd, n_tokens,
                params.mtp_ahead_h->nb[1], 0);
    } else {
        auto inp = std::make_unique<llm_graph_input_embd_h>(hparams.n_embd_inp(), hparams.n_embd);

        inp->tokens = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tokens);
        ggml_set_input(inp->tokens);

        inp->embd = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, hparams.n_embd_inp(), n_tokens);
        ggml_set_input(inp->embd);

        e = ubatch.token ? ggml_get_rows(ctx0, tok_embd_w, inp->tokens) : inp->embd;
        cb(e, "mtp_tok_embd", il);

        inp->h = build_inp_embd_state(inp.get(), hparams.n_embd);
        h = inp->h;

        res->add_input(std::move(inp));
    }

    auto * inp_hyb = build_inp_mem_hybrid();
    const auto * mctx_hyb = static_cast<const llama_memory_hybrid_idx_context *>(inp_hyb->mctx);
    // the draft memory has no recurrent layer, but its input still has to be allocated
    ggml_build_forward_expand(gf, inp_hyb->get_recr()->s_copy);
    if (use_ahead) {
        auto * inp_attn = inp_hyb->get_attn();
        const int64_t n_kv_ahead = (int64_t) mctx_hyb->get_attn()->get_n_kv();
        LLM_MTP_REQUIRE(params.mtp_ahead_mask->type == GGML_TYPE_F16 &&
                params.mtp_ahead_mask->ne[0] >= n_kv_ahead &&
                params.mtp_ahead_mask->ne[1] >= n_tokens);
        inp_attn->skip_kq_mask = true;
        inp_attn->self_attn_mask.raw = ggml_view_2d(ctx0, params.mtp_ahead_mask, n_kv_ahead, n_tokens,
                (size_t) n_kv_ahead * ggml_type_size(GGML_TYPE_F16), 0);
        inp_attn->self_attn_mask.rows = nullptr;
        res->mtp_ahead_input = true;
    }
    auto * inp_idx = build_inp_nc_idx(mctx_hyb, use_ahead);

    // fork: only K/V and indexer keys survive a catch-up with no output or hidden-row reader.
    // Works for both F16/plain KV and SJ-KVaRN 4/4 via build_attn_store. Keep the flag in the per-width plan's reuse check.
    inp_idx->narrow_requested = nc_mtp_narrow_requested(params);
    const bool kv_only = inp_idx->narrow_requested;
    if (kv_only) {
        static std::atomic_flag noted = ATOMIC_FLAG_INIT;
        if (!noted.test_and_set()) {
            LLAMA_LOG_INFO("%s: [NANO-MTPNARROW] MTP catch-up decodes store K/V + indexer keys only (LLAMA_NANO_MTP_NARROW=0 disables)\n", __func__);
        }
    }
    auto * ids = kv_only ? nullptr : build_inp_out_ids();

    e = build_norm(e, l.nextn.enorm, nullptr, LLM_NORM_RMS, il);
    h = build_norm(h, l.nextn.hnorm, nullptr, LLM_NORM_RMS, il);

    auto * x = build_lora_mm(l.nextn.eh_proj, ggml_concat(ctx0, e, h, 0));
    cb(x, "mtp_eh_proj", il);

    auto * cur = build_norm(x, l.attn_norm, nullptr, LLM_NORM_RMS, il);
    if (kv_only) {
        // the K/V projections and the cache stores of build_dsa, in its order; no q (store-only)
        auto * k = ggml_reshape_3d(ctx0, build_lora_mm(l.wk, cur), n_embd_head_k, hparams.n_head_kv(il), n_tokens);
        auto * v = ggml_reshape_3d(ctx0, build_lora_mm(l.wv, cur), n_embd_head_v, hparams.n_head_kv(il), n_tokens);
        build_dsa(inp_hyb->get_attn(), mctx_hyb, inp_idx, cur, nullptr, k, v, il);
        return;
    }
    {
        auto * q = ggml_reshape_3d(ctx0, build_lora_mm(l.wq, cur), n_embd_head_k, n_head, n_tokens);
        auto * k = ggml_reshape_3d(ctx0, build_lora_mm(l.wk, cur), n_embd_head_k, hparams.n_head_kv(il), n_tokens);
        auto * v = ggml_reshape_3d(ctx0, build_lora_mm(l.wv, cur), n_embd_head_v, hparams.n_head_kv(il), n_tokens);
        cur = build_dsa(inp_hyb->get_attn(), mctx_hyb, inp_idx, cur, q, k, v, il);
    }
    auto * attn_out = ggml_add(ctx0, x, cur);
    cb(attn_out, "mtp_attn_residual", il);

    // [NANO-FUSE-DRAFT0] In a fused catch-up + draft-0 batch (n_outputs < n_tokens, masked h_nextn),
    // only K/V + indexer keys of catch-up rows survive past build_dsa(). Slice attn_out and x to the
    // selected output rows BEFORE ffn_norm / build_latent_moe so we skip MoE FFN on all catch-up rows
    // (bit-exact; kill switches: LLAMA_NANO_FUSE_DRAFT0=0 or LLAMA_DEFAULTS=legacy).
    const bool pre_ffn_slice = [&]() {
        if (ids == nullptr || !cparams.embeddings_nextn_masked || n_outputs <= 0 || n_outputs >= n_tokens) {
            return false;
        }
        const char * e = std::getenv("LLAMA_NANO_FUSE_DRAFT0");
        if (e != nullptr && (std::strcmp(e, "0") == 0 || std::strcmp(e, "off") == 0 || std::strcmp(e, "false") == 0)) {
            return false;
        }
        const char * def = std::getenv("LLAMA_DEFAULTS");
        if (def != nullptr && std::strcmp(def, "legacy") == 0 && !(e != nullptr && std::strcmp(e, "1") == 0)) {
            return false;
        }
        return true;
    }();
    if (pre_ffn_slice && !is_reserve) {
        static std::atomic_flag fused_noted = ATOMIC_FLAG_INIT;
        if (!fused_noted.test_and_set()) {
            LLAMA_LOG_WARN("%s: [NANO-FUSE-DRAFT0] ENGAGED pre-FFN output slice in MTP catch-up+draft0 "
                    "(n_tokens=%lld -> n_outputs=%lld, skipping MoE FFN on %lld catch-up rows; "
                    "LLAMA_NANO_FUSE_DRAFT0=0 disables)\n",
                    __func__, (long long) n_tokens, (long long) n_outputs, (long long) (n_tokens - n_outputs));
        }
    }
    ggml_tensor * ffn_in = pre_ffn_slice ? ggml_get_rows(ctx0, attn_out, ids) : attn_out;
    ggml_tensor * x_ffn  = pre_ffn_slice ? ggml_get_rows(ctx0, x, ids)        : x;

    cur = build_norm(ffn_in, l.ffn_norm, nullptr, LLM_NORM_RMS, il);
    // the shortcut reads the input of the block; without one, the routed experts read the same input as the shared ones
    auto * shortcut = l.ffn_pre_exp_norm ? build_norm(x_ffn, l.ffn_pre_exp_norm, nullptr, LLM_NORM_RMS, il) : cur;
    cur = ggml_add(ctx0, ffn_in, build_latent_moe(cur, shortcut, il));

    // the next draft step reads this normed output as its h
    cur = build_norm(cur, l.nextn.shared_head_norm, nullptr, LLM_NORM_RMS, -1);
    cb(cur, "h_nextn", -1);
    res->t_h_nextn = cur;

    if (ids && !pre_ffn_slice) {
        cur = ggml_get_rows(ctx0, cur, ids);
        // fork: keep masked MTP carries aligned with the selected draft output rows
        if (cparams.embeddings_nextn_masked) {
            res->t_h_nextn = cur;
        }
    }
    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    // draft-only vocabulary shortlist (LLAMA_NANO_DRAFT_SHORTLIST=<K|file> or explicit --spec-draft-vocab-map);
    // target verify graph always scores the full 262,144-token head so p/q stays exact
    if (!head_w && model.output_tier[0] != nullptr) {
        ggml_tensor * tiers[3] = {
            remap_weight(model.output_tier[0]),
            remap_weight(model.output_tier[1]),
            remap_weight(model.output_tier[2]),
        };
        ggml_tensor * tmap = remap_weight(model.output_tier_map);
        const int n_tiers = tiers[2] ? 3 : tiers[1] ? 2 : 1;
        ggml_tensor * logits = (draft_vocab_ids != nullptr) ? build_draft_vocab_logits(tiers[0], nullptr, cur) : nullptr;
        res->t_logits = logits ? logits : llama_head_tiers_logits(ctx0, tiers, n_tiers, tmap, cur);
    } else {
        ggml_tensor * logits = (draft_vocab_ids != nullptr) ? build_draft_vocab_logits(head_w, head_s, cur) : nullptr;
        res->t_logits = logits ? logits : build_lora_mm(head_w, cur, head_s);
    }
    cb(res->t_logits, "result_output", -1);
}

void llama_model_nemochonk::load_arch_data_post() {
    if (output_tier_map == nullptr || output_tier_map->buffer == nullptr) return;
    int64_t n_rows = 0;
    for (const ggml_tensor * t : output_tier) n_rows += t ? t->ne[1] : 0;
    std::vector<int32_t> m(ggml_nelements(output_tier_map));
    ggml_backend_tensor_get(output_tier_map, m.data(), 0, m.size() * sizeof(int32_t));
    for (size_t i = 0; i < m.size(); ++i) {
        if (m[i] < 0 || m[i] >= n_rows) {
            throw std::runtime_error("nemochonk: output_tier_map[" + std::to_string(i) + "] = " + std::to_string(m[i]) +
                    " is outside the " + std::to_string(n_rows) + " tier rows");
        }
    }
}
