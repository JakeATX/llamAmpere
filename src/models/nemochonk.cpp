#include "models.h"
#include "../../ggml/src/ggml-sparse-mqa.h" // ggml_smqa_dims_ok_impl: the op's size limits, shared with the validator
#include "llama-memory-hybrid-idx.h"
#include "llama-memory-recurrent.h"
#include "llama-m5-moe.h"
#include "m5-res-graph.h"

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

// LLAMA_M5_SMQA=1 (default 0): sparse MQA op for the 8 sparse attention layers (lane M5-ATTN, wired by M5-WIRE-ATTN)
static bool nc_smqa_requested() {
    const char * e = getenv("LLAMA_M5_SMQA");
    return e != nullptr && e[0] != '\0' && strcmp(e, "0") != 0;
}

static bool nc_smqa_prefill_requested() {
    const char * e = getenv("LLAMA_M5_SMQA");
    return e != nullptr && strcmp(e, "2") == 0;
}

// the rows of the indexer cache that this ubatch writes. The attention cache of an SJ-KVaRN context addresses its ring by
// its own row numbers, so the indexer cache has its own index input (same as qwen4exp's k-pool store)
class llm_graph_input_nc_idx : public llm_graph_input_i {
public:
    explicit llm_graph_input_nc_idx(const llama_memory_hybrid_idx_context * mctx) : mctx(mctx) {}
    virtual ~llm_graph_input_nc_idx() = default;

    void set_input(const llama_ubatch * ubatch) override {
        mctx->get_idx()->set_input_k_idxs(k_idxs, ubatch);
    }

    bool can_reuse(const llm_graph_params & params) override {
        mctx = static_cast<const llama_memory_hybrid_idx_context *>(params.mctx);
        return k_idxs->ne[0] == params.ubatch.n_tokens && n_kv == mctx->get_idx()->get_n_kv();
    }

    ggml_tensor * k_idxs = nullptr; // I64 [n_tokens]
    const llama_memory_hybrid_idx_context * mctx;
    uint32_t n_kv = 0;
};

void llama_model_nemochonk::load_arch_hparams(llama_model_loader & ml) {
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS,  hparams.f_norm_rms_eps);
    if (!llama_m5_eps_ok(hparams.f_norm_rms_eps)) {
        throw std::runtime_error("nemochonk: attention.layer_norm_rms_epsilon must be finite and >= 0");
    }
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
    // recurrent cache rows, so it is made here and not per graph
    hparams.ssm_gdp_fused = nc_gdp_fused_requested();
    if (hparams.ssm_gdp_fused) {
#ifdef LLAMA_M5_HAVE_GDP_NET
        LLAMA_LOG_INFO("%s: [M5-PORT] LLAMA_M5_GDP_FUSED=1: fused gdp_net linear attention, recurrent state %u x %u x %u per layer\n",
                __func__, hparams.ssm_d_state, hparams.ssm_d_inner/hparams.ssm_n_group, hparams.ssm_n_group);
#else
        throw std::runtime_error("LLAMA_M5_GDP_FUSED=1 needs a build with ggml_gdp_net (define LLAMA_M5_HAVE_GDP_NET)");
#endif
    }
}

void llama_model_nemochonk::load_arch_tensors(llama_model_loader & ml) {
    LLAMA_LOAD_LOCALS;

    const auto nf = nextn_flags(ml);
    const int trunk_flags = nf.trunk;
    const int mtp_flags   = nf.mtp;

    const int64_t n_stream = hparams.dsv4_hc_mult;

    // the input embedding is a GET_ROWS tensor: it stays in host RAM unless a preset moves it (8-bit in shipped files)
    tok_embd     = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD,   "weight"), {n_embd, n_vocab}, 0);
    output       = create_tensor(tn(LLM_TENSOR_OUTPUT,       "weight"), {n_embd, n_vocab}, 0);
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
        }

        if (!hparams.n_ff_exp(i)) {
            l.ffn_up   = create_tensor(tn(LLM_TENSOR_FFN_UP,   "weight", i), {n_embd, hparams.n_ff(i)}, flags);
            l.ffn_down = create_tensor(tn(LLM_TENSOR_FFN_DOWN, "weight", i), {hparams.n_ff(i), n_embd}, flags);
            continue;
        }

        const int64_t d = hparams.moe_latent_size;
        const int64_t f = hparams.n_ff_exp(i);

        if (!is_mtp) {
            l.hc_moe_read = create_tensor(tn(LLM_TENSOR_HC_MOE_READ, "weight", i), {n_stream}, flags);
        }
        // the MTP head of Flash has no shortcut: its routed experts read the same input as the shared one
        l.ffn_pre_exp_norm = create_tensor(tn(LLM_TENSOR_FFN_PRE_EXP_NORM, "weight", i), {n_embd}, flags | (is_mtp ? TENSOR_NOT_REQUIRED : 0));
        l.ffn_gate_inp     = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP,     "weight", i), {n_embd, n_expert}, flags);
        l.ffn_exp_probs_b  = create_tensor(tn(LLM_TENSOR_FFN_EXP_PROBS_B,  "bias",   i), {n_expert}, flags);
        l.ffn_latent_down  = create_tensor(tn(LLM_TENSOR_FFN_LATENT_DOWN,  "weight", i), {n_embd, d}, flags);
        l.ffn_latent_up    = create_tensor(tn(LLM_TENSOR_FFN_LATENT_UP,    "weight", i), {d, n_embd}, flags);
        l.ffn_routed_norm  = create_tensor(tn(LLM_TENSOR_FFN_ROUTED_NORM,  "weight", i), {d}, flags);
        l.ffn_up_shexp     = create_tensor(tn(LLM_TENSOR_FFN_UP_SHEXP,     "weight", i), {n_embd, f}, flags);
        l.ffn_down_shexp   = create_tensor(tn(LLM_TENSOR_FFN_DOWN_SHEXP,   "weight", i), {f, n_embd}, flags);

        // routed experts: one tensor per layer, or [B2] a hot and a cold group per layer (llama-moe-bucket.h) with the
        // expert -> (group, slot) table ffn_exps_perm. Ungated: up (latent -> f), clamped squared ReLU, down (f -> latent).
        if (ml.get_tensor_meta(tn(LLM_TENSOR_FFN_EXPS_PERM, "weight", i).str().c_str())) {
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

llm_graph_input_nc_idx * llm_build_nemochonk_base::build_inp_nc_idx(const llama_memory_hybrid_idx_context * mctx_hyb) {
    GGML_ASSERT(mctx_hyb->get_idx() != nullptr && "NemoChonk needs the indexer cache");
    auto inp = std::make_unique<llm_graph_input_nc_idx>(mctx_hyb);
    inp->n_kv   = mctx_hyb->get_idx()->get_n_kv();
    inp->k_idxs = mctx_hyb->get_idx()->build_input_k_idxs(ctx0, ubatch);
    return (llm_graph_input_nc_idx *) res->add_input(std::move(inp));
}

// shortcut latent MoE. The router and the latent projection read `routed`; the shared expert reads x. The routed experts run
// in the 768-wide latent space; their weighted sum is normed in that space and projected back up before it joins the shared one.
ggml_tensor * llm_build_nemochonk_base::build_latent_moe(ggml_tensor * x, ggml_tensor * routed, int il) {
    const auto & l = model.layers[il];

    auto * logits = build_lora_mm(l.ffn_gate_inp, routed);
    cb(logits, "ffn_moe_logits", il);
    auto * latent = build_lora_mm(l.ffn_latent_down, routed);

    // [B2] hot/cold expert groups of the layer: the hot group is a fixed-stride bucket beside the cold one
    if (l.has_moe_bucket_split()) {
        moe_bucket.up[0]   = l.ffn_up_exps_hot;
        moe_bucket.down[0] = l.ffn_down_exps_hot;
        moe_bucket.up[1]   = l.ffn_up_exps_cold;
        moe_bucket.down[1] = l.ffn_down_exps_cold;
        moe_bucket.map[0]  = l.ffn_exps_bucket_hot_map;
        moe_bucket.map[1]  = l.ffn_exps_bucket_cold_map;
    }

    // [M5-WIRE-MOE] ask build_moe_ffn for the fused routed experts + weighting + latent norm (LLAMA_M5_MOE_FUSED=1); it answers
    // through m5_moe.done and leaves everything else (cache, host experts, banks, prefill batches) to the plain chain
    if (llama_m5_moe_fused_enabled()) {
        m5_moe.norm_w = l.ffn_routed_norm;
        m5_moe.eps    = hparams.f_norm_rms_eps;
        m5_moe.limit  = hparams.relu_clamp;
        m5_moe.done   = false;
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
    const bool m5_moe_done = m5_moe.done;
    m5_moe = {};
    if (!m5_moe_done) {
        latent = build_norm(latent, l.ffn_routed_norm, nullptr, LLM_NORM_RMS, il);
    }

    auto * shared = build_ffn(x,
            l.ffn_up_shexp,   nullptr, nullptr,
            nullptr,          nullptr, nullptr,
            l.ffn_down_shexp, nullptr, nullptr,
            nullptr,
            LLM_FFN_RELU_SQR, LLM_FFN_PAR, il);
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
    const auto & l = model.layers[il];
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

    // the plain causal / per-sequence mask of the ubatch (F16 for flash attention); packed masks are off for this arch
    auto * mask = inp->self_attn_mask.raw;
    GGML_ASSERT(mask->type != GGML_TYPE_I32 && inp->self_attn_mask.rows == nullptr);
    mask = ggml_reshape_4d(ctx0, mask, mask->ne[0], n_tok_s, 1, n_stream);

    ggml_tensor * score = nullptr;
    // the CUDA scorer takes 128 x {4, 16, 32, 64} heads; Flash has 8, which scores with plain ops
    const bool fused_lid = cparams.fused_lid && llama_nc_indexer_fused_ok(d, h);
    if (fused_lid) {
        auto * mask_f16 = mask->type == GGML_TYPE_F16 ? mask : ggml_cast(ctx0, mask, GGML_TYPE_F16);
        score = ggml_lightning_indexer(ctx0, iq, ik, iw, mask_f16);
        res->add_fused_node({LLM_FUSED_OP_LIGHTNING_INDEXER, score, il});
    } else {
        // plain-op scorer (Flash: 8 heads). The h x tokens x cells intermediate is 16 GiB for 2048 tokens over 262144 cells
        // and its element count overflows the int of the CUDA unary kernels, so it is built per tile of query tokens
        // (at most 2^28 elements, 1 GiB, per intermediate) and the tiles are concatenated along the token axis
        const int64_t n_kv_i = ik->ne[2];
        const int64_t tile   = llama_nc_indexer_tile(n_tok_s, h, n_kv_i, n_stream);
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
    }
    cb(score, "indexer_score", il);

    // only the top-k cells of each token stay visible
    const int64_t n_top_k = std::min<int64_t>(score->ne[0], hparams.indexer_top_k);
    auto * top_k = ggml_cont(ctx0, ggml_top_k(ctx0, score, n_top_k));
    cb(top_k, "indexer_top_k", il);

    // LLAMA_M5_SMQA=1 (default off): the sparse MQA op reads only the picked rows of the cache (lane M5-ATTN). Any shape it
    // does not take falls back to the masked flash attention below, which is the unchanged plain graph.
    if (nc_smqa_requested()) {
        const char * why = nullptr;
        ggml_tensor * out = build_dsa_smqa(inp, q, K, V, top_k, n_stream, il, &why);
        if (out != nullptr) {
            static std::atomic<int> n_eng{-1};
            if (llama_log_once(n_eng)) {
                LLAMA_LOG_WARN("%s: [M5-WIRE-ATTN] graph SELECTED sparse MQA (LLAMA_M5_SMQA=%s; chosen at graph build, not proof of a run): reads the top-%lld rows of the SJ-KVaRN cache (layer %d, K %s, %lld tokens, cache rows %lld; logged once)\n",
                        __func__, nc_smqa_prefill_requested() ? "2" : "1", (long long) n_top_k, il, ggml_type_name(K->type), (long long) n_tokens, (long long) K->ne[2]);
            }
            return finish_dsa_out(inp, out, V, il);
        }
        static std::atomic<int> n_fb{-1};
        if (llama_log_once(n_fb)) {
            LLAMA_LOG_WARN("%s: [M5-WIRE-ATTN] NOT ENGAGED, plain masked attention: %s (layer %d, first occurrence, logged once)\n",
                    __func__, why ? why : "unsupported shape", il);
        }
    }

    auto * sel = build_top_k_mask(mask, top_k, il);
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
    const auto & l = model.layers[il];
    out = build_attn_turbo_v_out(out, V, il);
    // the rotation is its own inverse, so undo it on the value side of the output
    if (inp->self_v_rot[il]) {
        out = llama_mul_mat_hadamard(ctx0, out, inp->self_v_rot[il]);
    }
    return build_lora_mm(l.wo, out);
}

// The sparse MQA path of build_dsa. Returns the attention output [256*16, n_tokens] (cache basis undone), or nullptr with *why
// set when this layer / ubatch shape is not supported (the caller then builds the plain masked attention; nothing has been
// added to the graph in that case). Single stream, single sequence, SJ-KVaRN scalar 4/4 body, F16 or Q8_0 ring.
ggml_tensor * llm_build_nemochonk_base::build_dsa_smqa(
        llm_graph_input_attn_kv * inp, ggml_tensor * q, ggml_tensor * K, ggml_tensor * V, ggml_tensor * top_k,
        int64_t n_stream, int il, const char ** why) {
    const auto * mctx_cur = inp->mctx;
    auto & p = sj_kvarn_pending;
    if (p.body == nullptr)                                { *why = "no SJ-KVaRN body (plain cache)"; return nullptr; }
    if (p.selected != nullptr || p.wush_ao != nullptr || p.kunrot || p.inksj || p.half_side >= 0 || p.swa_plain) {
                                                            *why = "SJ-KVaRN variant (QSA / WUSH / INKKV / half) not covered"; return nullptr; }
    if (p.bits_k != 4 || p.bits_v != 4 || p.body->op_params[7] != 0) {
                                                            *why = "body is not scalar 4/4"; return nullptr; }
    if (n_stream != 1 || (p.n_kv_streams && p.n_kv_streams->size() > 1) || ubatch.n_seqs_unq > 1 || ubatch.is_ragged()) {
                                                            *why = "more than one stream or sequence in the ubatch"; return nullptr; }
    if (K->type != GGML_TYPE_F16 && K->type != GGML_TYPE_Q8_0) { *why = "ring/sink K type is not F16 or Q8_0"; return nullptr; }
    if (V->type != K->type)                               { *why = "K and V ring types differ"; return nullptr; }
    if (q->ne[0] != 256 || q->ne[1] != 16 || K->ne[0] != 256 || K->ne[1] != 1 || V->ne[1] != 1 || K->ne[3] != 1) {
                                                            *why = "head layout is not 16 x 256 with one K/V head"; return nullptr; }
    // tiered KV (--kv-tier): the body may sit in hybrid storage whose evicted records need the tier's device-map lookup; the sparse
    // kernel reads the body pointer directly. Refuse for the whole tier-enabled lifetime so a captured graph cannot turn unsafe.
    if (mctx_cur->kv_tier_on())                           { *why = "tiered KV storage (--kv-tier) is on"; return nullptr; }
    if (!cparams.causal_attn)                             { *why = "non-causal attention (the op always applies the causal bound)"; return nullptr; }
    if (!ggml_smqa_dims_ok_impl(top_k->ne[0], n_tokens, 1)) { *why = "top-k or token count outside the op limits (top-k <= 4096, tokens <= 65535, scratch)"; return nullptr; }
    // The gather graph reserves about 0.7 GB more compute buffer than the masked pass at every ubatch size (measured: compute buffer
    // 1,644 MiB at ub 128 and 1,680 MiB at ub 512 against 869 and 1,019 MiB plain; cause not found), which does not fit a 24 GB card
    // beside the Nano weights. Multi-token (prefill) gather is therefore opt-in: LLAMA_M5_SMQA=2. Decode and draft rounds (<= 8 tokens) gather with 1.
    if (n_tokens > 8 && !nc_smqa_prefill_requested()) { *why = "prefill gather is opt-in (LLAMA_M5_SMQA=2): larger compute buffer"; return nullptr; }
    if (!ggml_sparse_mqa_prefer_gather((int64_t) mctx_cur->get_n_kv(), n_tokens, top_k->ne[0])) {
                                                            *why = "masked tiled pass preferred at this depth (GGML_SMQA_XOVER)"; return nullptr; }
    if (p.desc == nullptr || p.desc->ne[1] != 1 || mctx_cur->tree1seq_live(&ubatch)) { *why = "descriptor/tree mask"; return nullptr; }

    const int group = p.rot_group ? p.rot_group : 256;
    const int64_t T = n_tokens;
    // q is in the cache basis already unless the FA node would have rotated it itself (fused rotation)
    if (p.fused_rot) {
        q = ggml_turbo_wht(ctx0, ggml_is_contiguous(q) ? q : ggml_cont(ctx0, q), 0, group, nullptr);
    }
    if (!ggml_is_contiguous(q)) { q = ggml_cont(ctx0, q); }
    if (q->type != GGML_TYPE_F32) { q = ggml_cast(ctx0, q, GGML_TYPE_F32); }
    q = ggml_reshape_4d(ctx0, q, 256, 16, T, 1);
    // K/V [d, 1, rows, 1] -> [d, rows, 1, 1], the layout of the op
    auto * k = ggml_permute(ctx0, K, 0, 2, 1, 3);
    auto * v = ggml_permute(ctx0, V, 0, 2, 1, 3);
    auto * idx = ggml_reshape_4d(ctx0, top_k, top_k->ne[0], T, 1, 1);
    auto * op = ggml_sparse_mqa(ctx0, q, k, v, idx, p.desc, 1.0f/sqrtf(float(n_embd_head_k)));
    ggml_sparse_mqa_set_sj_kvarn(op, p.body, p.bits_k, p.bits_v, (int32_t) mctx_cur->get_sj_kvarn().group);
    cb(op, "smqa_out", il);
    p = {}; // consumed, as build_attn_mha does
    // output is in the cache basis: undo the rotation
    ggml_tensor * out = ggml_turbo_wht(ctx0, op, 1, group, nullptr);
    return ggml_reshape_2d(ctx0, out, 256*16, T);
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
        // the memory decides how many groups this ubatch writes: min(t, K), or fewer under the ring layout / LLAMA_RS_KEEP_BASE
        // (inp->n_written, the number of destination rows of rs_wr per sequence), as build_recurrent_attn_upd does
        const int64_t K = (int64_t) cparams.n_rs_seq + 1;
        const int64_t n_written = inp->rs_wr != nullptr ? (int64_t) inp->n_written : std::min<int64_t>(t, K);
        GGML_ASSERT(n_written >= 1 && n_written <= t);
        {
            static std::atomic<int> n_eng{-1};
            if (llama_log_once(n_eng)) {
                LLAMA_LOG_WARN("%s: [M5-WIRE-ATTN] graph SELECTED LLAMA_M5_GDP_FUSED=1 (chosen at graph build; the M5-GDP kernel line shows the launch): ggml_gdp_net linear attention (layer %d, %lld tokens, %lld seqs, n_snap %lld; logged once)\n",
                        __func__, il, (long long) n_tokens, (long long) s, (long long) n_written);
            }
        }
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
        if (cparams.n_rs_seq == 0) {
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
    auto * inp = build_inp_mem_hybrid();
    auto * ids = build_inp_out_ids();
    auto * x   = build_inp_embd(model.tok_embd);

    // the indexer cache sits next to the attention cache and shares its cells
    const auto * mctx_hyb = static_cast<const llama_memory_hybrid_idx_context *>(inp->mctx);
    auto * inp_idx = build_inp_nc_idx(mctx_hyb);

    // three residual streams, all starting from the embedding. Read: one scalar per stream, then the layer norm. Write: the
    // streams keep their own residual (a diagonal 3 x 3) plus the layer update scaled by one scalar per stream.
    // streams are [n_stream, n_embd*n_tokens]: the stream index runs fastest
    const int64_t n_stream = hparams.dsv4_hc_mult;
    auto * streams = ggml_repeat_4d(ctx0, ggml_reshape_2d(ctx0, x, 1, n_embd*n_tokens), n_stream, n_embd*n_tokens, 1, 1);
    auto read = [&](ggml_tensor * weights, ggml_tensor * norm, int il) {
        auto * sum = build_lora_mm(weights, streams);
        return build_norm(ggml_reshape_2d(ctx0, sum, n_embd, n_tokens), norm, nullptr, LLM_NORM_RMS, il);
    };
    auto write = [&](ggml_tensor * mix, ggml_tensor * weights, ggml_tensor * update) {
        auto * w = ggml_reshape_2d(ctx0, weights, 1, n_stream);
        auto * u = ggml_reshape_2d(ctx0, update, 1, n_embd*n_tokens);
        streams = ggml_add(ctx0, build_lora_mm(mix, streams), build_lora_mm(w, u));
    };

    // [M5-WIRE-MOE] fused residual (LLAMA_M5_RES_FUSED=1, lane M5-RES): every write and the read(s) that follow it are one
    // GGML_OP_M5_RES node (73 launches per token instead of about 520). Used only when every stream tensor of every layer is
    // F32 of the documented shape, no LoRA is attached and the embedding is F32; else the plain loop below runs unchanged.
    bool m5_res_ok = llama_m5_res_fused_enabled() && model.split_mode() != LLAMA_SPLIT_MODE_TENSOR && llama_m5_eps_ok(hparams.f_norm_rms_eps) && n_stream == 3 && x->type == GGML_TYPE_F32 && ggml_is_contiguous(x) &&
        (loras == nullptr || loras->empty()) && n_layer > 0 &&
        model.hc_head_read != nullptr && model.output_norm != nullptr;
    if (m5_res_ok) {
        llama_m5_read hd = { model.hc_head_read, model.output_norm };
        m5_res_ok = llama_m5_res_tensors_ok(nullptr, nullptr, hd, n_embd);
        for (int il = 0; m5_res_ok && il < n_layer; ++il) {
            const auto & l = model.layers[il];
            llama_m5_read a = { l.hc_attn_read, l.attn_norm };
            m5_res_ok = llama_m5_res_tensors_ok(l.hc_attn_mix, l.hc_attn_write, a, n_embd);
            if (m5_res_ok && l.hc_moe_read) {
                llama_m5_read sc = { l.hc_moe_read, l.ffn_pre_exp_norm };
                m5_res_ok = llama_m5_res_tensors_ok(nullptr, nullptr, sc, n_embd);
            }
            if (m5_res_ok && l.ffn_norm) {
                llama_m5_read f = { l.hc_ffn_read, l.ffn_norm };
                m5_res_ok = llama_m5_res_tensors_ok(l.hc_ffn_mix, l.hc_ffn_write, f, n_embd);
            }
        }
        static std::atomic<int> logged{-1};
        if (llama_log_once(logged)) {
            LLAMA_LOG_INFO("%s: [M5-RES] LLAMA_M5_RES_FUSED=1: %s\n", __func__,
                    m5_res_ok ? "graph built with the fused residual nodes (the CUDA op prints its own execution line)" :
                                "a stream tensor or the embedding is not F32 of the expected shape (or a LoRA is attached): plain graph");
        }
    }
    if (m5_res_ok) {
        llama_m5_res_fused res_s(ctx0, x, hparams.f_norm_rms_eps);
        auto attn_read = [&](int il) { return llama_m5_read{ model.layers[il].hc_attn_read, model.layers[il].attn_norm }; };
        auto sc_read   = [&](int il) { return llama_m5_read{ model.layers[il].hc_moe_read,  model.layers[il].ffn_pre_exp_norm }; };
        ggml_tensor * xa = nullptr;
        ggml_tensor * xs = nullptr;
        {
            const llama_m5_read a = attn_read(0);
            const llama_m5_read b = sc_read(0);
            res_s.read(a, model.layers[0].hc_moe_read ? &b : nullptr, &xa, &xs);
            xa = llama_m5_res_rows(ctx0, xa);
            xs = llama_m5_res_rows(ctx0, xs);
        }
        for (int il = 0; il < n_layer; ++il) {
            const auto & l = model.layers[il];
            auto * cur      = xa;
            auto * shortcut = xs;
            cb(cur, "attn_norm", il);
            ggml_build_forward_expand(gf, cur);
            if (hparams.is_recr(il)) {
                cur = build_gdp(inp->get_recr(), cur, il);
            } else {
                auto * q = ggml_reshape_3d(ctx0, build_lora_mm(l.wq, cur), n_embd_head_k, n_head, n_tokens);
                auto * k = ggml_reshape_3d(ctx0, build_lora_mm(l.wk, cur), n_embd_head_k, hparams.n_head_kv(il), n_tokens);
                auto * v = ggml_reshape_3d(ctx0, build_lora_mm(l.wv, cur), n_embd_head_v, hparams.n_head_kv(il), n_tokens);
                cur = build_dsa(inp->get_attn(), mctx_hyb, inp_idx, cur, q, k, v, il);
            }
            // the read(s) that follow a write: the FFN read after the attention write, else the next block's reads (or the head)
            auto next_reads = [&](ggml_tensor * u, ggml_tensor * mix, ggml_tensor * wsc, bool ffn_follows, ggml_tensor ** r0, ggml_tensor ** r1) {
                if (ffn_follows) {
                    res_s.write_read(mix, wsc, u, { l.hc_ffn_read, l.ffn_norm }, nullptr, r0, nullptr);
                    *r1 = nullptr;
                } else if (il + 1 < n_layer) {
                    const llama_m5_read a = attn_read(il + 1);
                    const llama_m5_read b = sc_read(il + 1);
                    res_s.write_read(mix, wsc, u, a, model.layers[il + 1].hc_moe_read ? &b : nullptr, r0, r1);
                } else {
                    res_s.write_read(mix, wsc, u, { model.hc_head_read, model.output_norm }, nullptr, r0, nullptr);
                    *r1 = nullptr;
                }
            };
            ggml_tensor * rf = nullptr;
            ggml_tensor * unused = nullptr;
            next_reads(cur, l.hc_attn_mix, l.hc_attn_write, l.ffn_norm != nullptr, l.ffn_norm ? &rf : &xa, l.ffn_norm ? &unused : &xs);
            if (!l.ffn_norm) {
                xa = llama_m5_res_rows(ctx0, xa);
                xs = llama_m5_res_rows(ctx0, xs);
            }
            if (l.ffn_norm) {
                cur = llama_m5_res_rows(ctx0, rf);
                if (shortcut) {
                    cur = build_latent_moe(cur, shortcut, il);
                } else {
                    cur = build_ffn(cur,
                            l.ffn_up,   nullptr, nullptr,
                            nullptr,    nullptr, nullptr,
                            l.ffn_down, nullptr, nullptr,
                            nullptr,
                            LLM_FFN_RELU_SQR, LLM_FFN_PAR, il);
                }
                next_reads(cur, l.hc_ffn_mix, l.hc_ffn_write, false, &xa, &xs);
                xa = llama_m5_res_rows(ctx0, xa);
                xs = llama_m5_res_rows(ctx0, xs);
            }
            cb(res_s.streams, "l_out", il);
        }
        x = xa; // the last write read {hc_head_read, output_norm}: the head input
    } else {
    for (int il = 0; il < n_layer; ++il) {
        const auto & l = model.layers[il];
        auto * cur      = read(l.hc_attn_read, l.attn_norm, il);
        // the shortcut reads the streams before the attention update of this layer
        auto * shortcut = l.hc_moe_read ? read(l.hc_moe_read, l.ffn_pre_exp_norm, il) : nullptr;
        cb(cur, "attn_norm", il);
        ggml_build_forward_expand(gf, cur);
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
            if (shortcut) {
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
        cb(streams, "l_out", il);
    }
    x = read(model.hc_head_read, model.output_norm, -1);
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
    res->t_logits = build_lora_mm(model.output, x, model.output_s);
    cb(res->t_logits, "result_output", -1);
}

// draft head: [enorm(e) ; hnorm(h)] -> eh_proj, then one sparse attention and one expert block on a single residual stream.
// Same sparse attention as the trunk, on the draft context's own hybrid memory (attention + indexer cache, no recurrent layer).
llama_model_nemochonk::graph_mtp::graph_mtp(const llm_graph_params & params) :
    llm_build_nemochonk_base(params) {
    GGML_ASSERT(hparams.n_layer_nextn == 1 && "NemoChonk MTP has a single block");
    ASSERT_EMBD_OR_TOKEN(ubatch);

    const int il = hparams.n_layer();
    const auto & l = model.layers[il];

    GGML_ASSERT(l.nextn.eh_proj && l.nextn.enorm && l.nextn.hnorm && l.nextn.shared_head_norm &&
            "MTP block missing, load the model with MTP enabled");

    auto inp = std::make_unique<llm_graph_input_embd_h>(hparams.n_embd_inp(), hparams.n_embd);

    inp->tokens = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tokens);
    ggml_set_input(inp->tokens);

    inp->embd = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, hparams.n_embd_inp(), n_tokens);
    ggml_set_input(inp->embd);

    ggml_tensor * e = ubatch.token ? ggml_get_rows(ctx0, model.tok_embd, inp->tokens) : inp->embd;
    cb(e, "mtp_tok_embd", il);

    inp->h = build_inp_embd_state(inp.get(), hparams.n_embd);
    ggml_tensor * h = inp->h;

    res->add_input(std::move(inp));

    auto * inp_hyb = build_inp_mem_hybrid();
    const auto * mctx_hyb = static_cast<const llama_memory_hybrid_idx_context *>(inp_hyb->mctx);
    // the draft memory has no recurrent layer, but its input still has to be allocated
    ggml_build_forward_expand(gf, inp_hyb->get_recr()->s_copy);
    auto * inp_idx = build_inp_nc_idx(mctx_hyb);
    auto * ids     = build_inp_out_ids();

    e = build_norm(e, l.nextn.enorm, nullptr, LLM_NORM_RMS, il);
    h = build_norm(h, l.nextn.hnorm, nullptr, LLM_NORM_RMS, il);

    auto * x = build_lora_mm(l.nextn.eh_proj, ggml_concat(ctx0, e, h, 0));
    cb(x, "mtp_eh_proj", il);

    auto * cur = build_norm(x, l.attn_norm, nullptr, LLM_NORM_RMS, il);
    {
        auto * q = ggml_reshape_3d(ctx0, build_lora_mm(l.wq, cur), n_embd_head_k, n_head, n_tokens);
        auto * k = ggml_reshape_3d(ctx0, build_lora_mm(l.wk, cur), n_embd_head_k, hparams.n_head_kv(il), n_tokens);
        auto * v = ggml_reshape_3d(ctx0, build_lora_mm(l.wv, cur), n_embd_head_v, hparams.n_head_kv(il), n_tokens);
        cur = build_dsa(inp_hyb->get_attn(), mctx_hyb, inp_idx, cur, q, k, v, il);
    }
    auto * attn_out = ggml_add(ctx0, x, cur);
    cb(attn_out, "mtp_attn_residual", il);

    cur = build_norm(attn_out, l.ffn_norm, nullptr, LLM_NORM_RMS, il);
    // the shortcut reads the input of the block; without one, the routed experts read the same input as the shared ones
    auto * shortcut = l.ffn_pre_exp_norm ? build_norm(x, l.ffn_pre_exp_norm, nullptr, LLM_NORM_RMS, il) : cur;
    cur = ggml_add(ctx0, attn_out, build_latent_moe(cur, shortcut, il));

    // the next draft step reads this normed output as its h
    cur = build_norm(cur, l.nextn.shared_head_norm, nullptr, LLM_NORM_RMS, -1);
    cb(cur, "h_nextn", -1);
    res->t_h_nextn = cur;

    if (ids) {
        cur = ggml_get_rows(ctx0, cur, ids);
        // fork: keep masked MTP carries aligned with the selected draft output rows
        if (cparams.embeddings_nextn_masked) {
            res->t_h_nextn = cur;
        }
    }
    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    res->t_logits = build_lora_mm(model.output, cur, model.output_s);
    cb(res->t_logits, "result_output", -1);
}
