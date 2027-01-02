#include "models.h"

#include "llama-impl.h"
#include "llama-kv-cache.h"
#include "llama-kv-cache-iswa.h"
#include "../llama-head-tiers.h"
#include "../llama-nano-draft-shortlist.h"

#include <atomic>
#include <cstdlib>
#include <cstring>

void llama_model_dflash::load_arch_hparams(llama_model_loader & ml) {

    ml.get_key(LLM_KV_EMBEDDING_SCALE, hparams.f_embedding_scale, false);
    ml.get_key(LLM_KV_ATTENTION_SCALE, hparams.f_attention_scale, false);
    ml.get_key(LLM_KV_ATTENTION_VALUE_SCALE, hparams.f_attn_value_scale, false);

    hparams.llm_ffn_op = LLM_FFN_SILU;
    std::string hidden_act;
    if (ml.get_key(LLM_KV_HIDDEN_ACT, hidden_act, false)) {
        if (hidden_act == "gelu" || hidden_act == "gelu_pytorch_tanh") {
            hparams.llm_ffn_op = LLM_FFN_GELU;
        } else if (hidden_act != "silu") {
            throw std::runtime_error("unsupported DFlash hidden activation: " + hidden_act);
        }
    }

    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, hparams.f_norm_rms_eps);
    ml.get_key(LLM_KV_LOGIT_SCALE,                 hparams.f_logit_scale, false);
    hparams.f_final_logit_softcapping = 0.0f;
    ml.get_key(LLM_KV_FINAL_LOGIT_SOFTCAPPING,     hparams.f_final_logit_softcapping, false);

    // drafts for M-RoPE targets carry degenerate sections [n_rot/2, 0, 0, 0]
    ml.get_key_or_arr(LLM_KV_ROPE_DIMENSION_SECTIONS, hparams.rope_sections, 4, false);

    ml.get_key(LLM_KV_DFLASH_BLOCK_SIZE,       hparams.dflash_block_size,       false);
    ml.get_key(LLM_KV_DFLASH_CONV_KERNEL_SIZE, hparams.dflash_conv_kernel_size, false);
    ml.get_key(LLM_KV_DFLASH_CONV_GROUP_SIZE,  hparams.dflash_conv_group_size,  false);
    ml.get_key(LLM_KV_DFLASH_SELECTOR_RANK,    hparams.dflash_selector_rank,    false);
    ml.get_key(LLM_KV_DFLASH_SELECTOR_TOP_K,   hparams.dflash_selector_top_k,   false);
    ml.get_key(LLM_KV_DFLASH_TAP_MODE,         tap_mode,                        false);
    if (!tap_mode.empty()) {
        if (tap_mode != "default" && tap_mode != "block_readout" && tap_mode != "hc_mean") {
            LLAMA_LOG_WARN("%s: unrecognized DFlash tap_mode '%s' (keeping default target taps)\n", __func__, tap_mode.c_str());
        } else {
            LLAMA_LOG_INFO("%s: DFlash tap_mode = %s\n", __func__, tap_mode.c_str());
        }
    }
    const bool has_lilicorr = ml.get_key(LLM_KV_LILICORR_HIDDEN_SIZE, hparams.lilicorr_hidden_size, false);
    ml.get_key(LLM_KV_LILICORR_CANDIDATE_TOPK, hparams.lilicorr_candidate_topk, has_lilicorr);
    ml.get_key(LLM_KV_LILICORR_NUM_HEADS,      hparams.lilicorr_num_heads,      has_lilicorr);
    ml.get_key(LLM_KV_LILICORR_NUM_LAYERS,     hparams.lilicorr_layers,         has_lilicorr);
    ml.get_key(LLM_KV_LILICORR_VECTOR_EPS,     hparams.lilicorr_vector_eps,     has_lilicorr);
    ml.get_key(LLM_KV_LILICORR_LOGIT_SCALE,    hparams.lilicorr_logit_scale,    has_lilicorr);
    if (has_lilicorr && (hparams.dflash_block_size < 2 || hparams.lilicorr_hidden_size == 0 ||
            hparams.lilicorr_num_heads == 0 || hparams.lilicorr_hidden_size % hparams.lilicorr_num_heads ||
            hparams.lilicorr_candidate_topk == 0 || hparams.lilicorr_layers == 0 ||
            hparams.dflash_selector_top_k > 0 ||
            (uint64_t) hparams.lilicorr_candidate_topk * (hparams.lilicorr_candidate_topk + 1) > hparams.n_embd)) {
        throw std::runtime_error("invalid LiLiCorr DFlash metadata");
    }

    if (!ml.get_arr(LLM_KV_TARGET_LAYERS, target_layer_ids, false)) {
        throw std::runtime_error("DFlash model requires 'target_layers' in GGUF metadata");
    }
    if (target_layer_ids.empty() || target_layer_ids.size() > LLAMA_MAX_LAYERS + 1) {
        throw std::runtime_error("invalid DFlash target_layers count");
    }
    for (const auto id : target_layer_ids) {
        if (id < 0) {
            throw std::runtime_error(format("invalid DFlash target layer id: %d", id));
        }
    }
    const uint64_t n_embd_inp_enc = (uint64_t) target_layer_ids.size() * hparams.n_embd;
    if (n_embd_inp_enc == 0 || n_embd_inp_enc > (1u << 22)) {
        throw std::runtime_error("invalid DFlash target feature dimensions");
    }

    hparams.n_embd_inp_enc_impl = (uint32_t) n_embd_inp_enc;

    std::string layers;
    const char * sep = "";
    for (const auto id : target_layer_ids) {
        layers += sep;
        layers += std::to_string(id);
        sep = ", ";
    }
    LLAMA_LOG_INFO("%s: DFlash extract_layers = [%s]\n", __func__, layers.c_str());

    // Inkling2 DSpark backbone: per-layer target feature mixtures, separate context K/V projections, recurrent markov head
    ml.get_key(LLM_KV_DSPARK_MARKOV_RANK, hparams.dspark_markov_rank, false);
    if (hparams.dspark_markov_rank > 0) {
        if (target_layer_ids.empty() || target_layer_ids.size() > LLAMA_MAX_LAYERS + 1 ||
                target_layer_ids.size() * (uint64_t) hparams.n_embd > UINT32_MAX) {
            throw std::runtime_error("invalid DFlash target feature dimensions");
        }
        ml.get_key(LLM_KV_VOCAB_SIZE, hparams.n_vocab_padded);
        ml.get_key(LLM_KV_VOCAB_SIZE_UNPADDED, hparams.n_vocab_unpadded);
        ml.get_key(LLM_KV_ATTENTION_SLIDING_WINDOW, hparams.n_swa);
        ml.get_arr(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN, hparams.is_swa_impl);
        uint32_t n_pattern = 0;
        ml.get_arr_n(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN, n_pattern);
        if (hparams.dflash_block_size != 8 ||
                hparams.dspark_markov_rank > hparams.n_embd || !hparams.n_swa || hparams.n_swa >= INT32_MAX ||
                n_pattern != hparams.n_layer() || target_layer_ids.size() < 2 ||
                target_layer_ids.front() < 0 || target_layer_ids.back() > LLAMA_MAX_LAYERS ||
                std::adjacent_find(target_layer_ids.begin(), target_layer_ids.end(), std::greater_equal<int32_t>()) != target_layer_ids.end() ||
                !hparams.n_vocab_unpadded || hparams.n_vocab_unpadded > hparams.n_vocab_padded || hparams.n_vocab_unpadded > (1u << 24) ||
                !std::isfinite(hparams.f_norm_rms_eps) || hparams.f_norm_rms_eps <= 0 ||
                !std::isfinite(hparams.f_final_logit_softcapping) || hparams.f_final_logit_softcapping <= 0) {
            throw std::runtime_error("invalid Inkling2 DSpark metadata");
        }
        for (uint32_t il = 0; il < hparams.n_layer(); ++il) {
            if (!hparams.n_head_kv(il) || hparams.n_head(il) % hparams.n_head_kv(il) ||
                    hparams.n_embd_head_k(il) != hparams.n_embd_head_v(il) || !hparams.n_ff(il) ||
                    hparams.n_rot(il) != hparams.n_embd_head_k(il) || hparams.n_rot(il) % 2) {
                throw std::runtime_error("invalid Inkling2 DSpark attention dimensions");
            }
        }
        // the anchor row includes the anchor and the window before it
        hparams.n_swa += 1;
        hparams.swa_type = LLAMA_SWA_TYPE_STANDARD;
        hparams.rope_freq_base_train_swa  = hparams.rope_freq_base_train;
        hparams.rope_freq_scale_train_swa = hparams.rope_freq_scale_train;

        type = LLM_TYPE_UNKNOWN;
        return;
    }

    // DeepSeek-V4 DSpark backbone: stages are full DSV4 blocks, uniform sliding window (the draft KV ring)
    ml.get_key(LLM_KV_HYPER_CONNECTION_COUNT, hparams.dsv4_hc_mult, false);
    if (hparams.dsv4_hc_mult > 0) {
        ml.get_key(LLM_KV_ATTENTION_Q_LORA_RANK,                hparams.n_lora_q);
        ml.get_key(LLM_KV_ATTENTION_SLIDING_WINDOW,             hparams.n_swa);
        ml.get_key_or_arr(LLM_KV_EXPERT_FEED_FORWARD_LENGTH,    hparams.n_ff_exp_arr, hparams.n_layer_all);
        ml.get_key(LLM_KV_EXPERT_SHARED_COUNT,                  hparams.n_expert_shared);
        ml.get_key(LLM_KV_EXPERT_WEIGHTS_SCALE,                 hparams.expert_weights_scale);
        ml.get_key(LLM_KV_EXPERT_WEIGHTS_NORM,                  hparams.expert_weights_norm);
        ml.get_key(LLM_KV_EXPERT_GATING_FUNC,                   hparams.expert_gating_func);
        ml.get_key_or_arr(LLM_KV_SWIGLU_CLAMP_EXP,              hparams.swiglu_clamp_exp, hparams.n_layer_all);
        if (!ml.get_key_or_arr(LLM_KV_SWIGLU_CLAMP_SHEXP,       hparams.swiglu_clamp_shexp, hparams.n_layer_all, 0)) {
            hparams.swiglu_clamp_shexp = hparams.swiglu_clamp_exp;
        }
        ml.get_key(LLM_KV_ATTENTION_OUTPUT_GROUP_COUNT,         hparams.dsv4_o_group_count);
        ml.get_key(LLM_KV_ATTENTION_OUTPUT_LORA_RANK,           hparams.dsv4_o_lora_rank);
        ml.get_key(LLM_KV_HYPER_CONNECTION_SINKHORN_ITERATIONS, hparams.dsv4_hc_sinkhorn_iters);
        ml.get_key(LLM_KV_HYPER_CONNECTION_EPSILON,             hparams.dsv4_hc_eps);
        ml.get_arr(LLM_KV_ATTENTION_COMPRESS_RATIOS,            hparams.dsv4_compress_ratios, false);
        ml.get_key(LLM_KV_HYPER_CONNECTION_SINGLE_PASS,         hparams.dsv4_hc_single_pass, false);

        GGML_ASSERT(hparams.dsv4_o_group_count > 0); // avoid div by zero

        if (hparams.expert_gating_func != LLAMA_EXPERT_GATING_FUNC_TYPE_SQRT_SOFTPLUS) {
            throw std::runtime_error("DSpark DSV4 draft expects sqrtsoftplus MoE scoring");
        }
        for (uint32_t il = 0; il < hparams.n_layer_all; ++il) {
            if (hparams.dsv4_compress_ratios[il] != 0) {
                throw std::runtime_error("DSpark DSV4 draft expects uncompressed attention on all stages");
            }
        }

        GGML_ASSERT(hparams.n_swa > 0);
        if (hparams.dsv4_hc_single_pass) {
            // DeepSeek-V4.1 DSpark: block queries see the main-KV ring plus the block via the mask row of the
            // first query, so that row's SWA window must reach window_size positions before the anchor
            hparams.n_swa += 1;
        }
        hparams.swa_type = LLAMA_SWA_TYPE_STANDARD;
        hparams.set_swa_pattern(0);
        for (uint32_t il = 0; il < hparams.n_layer_all; ++il) {
            hparams.is_swa_impl[il] = true;
        }
        hparams.rope_freq_base_train_swa  = hparams.rope_freq_base_train;
        hparams.rope_freq_scale_train_swa = hparams.rope_freq_scale_train;

        type = LLM_TYPE_UNKNOWN;
        return;
    }

    // Mistral Large 4 DSpark: dense MLA stages, one sliding window, plain YaRN
    if (ml.get_key(LLM_KV_ATTENTION_KV_LORA_RANK, hparams.n_lora_kv, false)) {
        ml.get_key(LLM_KV_ATTENTION_KEY_LENGTH_MLA,   hparams.n_embd_head_k_mla_impl);
        ml.get_key(LLM_KV_ATTENTION_VALUE_LENGTH_MLA, hparams.n_embd_head_v_mla_impl);
        ml.get_key(LLM_KV_ROPE_SCALING_YARN_LOG_MUL,  hparams.rope_yarn_log_mul, false);
        ml.get_key(LLM_KV_ATTENTION_SLIDING_WINDOW,   hparams.n_swa);

        if (hparams.n_swa == 0) {
            throw std::runtime_error("DSpark Mistral Large 4 draft expects a sliding window");
        }
        if (hparams.n_embd_head_k_full != hparams.n_lora_kv + hparams.n_rot()) {
            throw std::runtime_error("DSpark Mistral Large 4 draft expects key_length == kv_lora_rank + rope dim");
        }

        // same as DSV4.1 DSpark: block uses the window of the anchor
        hparams.n_swa += 1;
        hparams.swa_type = LLAMA_SWA_TYPE_STANDARD;
        hparams.set_swa_pattern(0);
        for (uint32_t il = 0; il < hparams.n_layer_all; ++il) {
            hparams.is_swa_impl[il] = true;
        }
        hparams.rope_freq_base_train_swa  = hparams.rope_freq_base_train;
        hparams.rope_freq_scale_train_swa = hparams.rope_freq_scale_train;

        type = LLM_TYPE_UNKNOWN;
        return;
    }

    // optional interleaved sliding-window attention with per-layer pattern array.
    // DFlash has a single rope, so the SWA rope == main rope.
    if (ml.get_key(LLM_KV_ATTENTION_SLIDING_WINDOW, hparams.n_swa, false) && hparams.n_swa > 0) {
        hparams.swa_type = LLAMA_SWA_TYPE_STANDARD;
        ml.get_arr(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN, hparams.is_swa_impl);
        hparams.rope_freq_base_train_swa  = hparams.rope_freq_base_train;
        hparams.rope_freq_scale_train_swa = hparams.rope_freq_scale_train;
    }
    if (ml.get_arr(LLM_KV_ATTENTION_ROPE_PATTERN, hparams.rope_pattern, false)) {
        uint32_t n_rope = 0;
        ml.get_arr_n(LLM_KV_ATTENTION_ROPE_PATTERN, n_rope);
        if (n_rope != hparams.n_layer()) {
            throw std::runtime_error(format("invalid DFlash rope_pattern length %u (expected %u)", n_rope, hparams.n_layer()));
        }
    }
    // Laguna drafters follow the target-architecture decoder contract; see the
    // decoder_laguna member for the behavioral differences.
    std::string decoder_arch;
    ml.get_key(LLM_KV_DECODER_ARCH, decoder_arch, false);
    decoder_laguna = decoder_arch == "laguna";

    type = LLM_TYPE_UNKNOWN;
}

void llama_model_dflash::load_arch_tensors(llama_model_loader &) {
    LLAMA_LOAD_LOCALS;

    // Inkling2 DSpark shares the target's embeddings and lm head and has no fc encoder
    if (hparams.dspark_markov_rank > 0) {
        const int64_t rank = hparams.dspark_markov_rank;
        if (hparams.n_vocab_unpadded != (uint32_t) n_vocab) {
            throw std::runtime_error("Inkling2 DSpark vocabulary size mismatch");
        }
        output_norm         = create_tensor(tn(LLM_TENSOR_OUTPUT_NORM,        "weight"), {n_embd}, 0);
        dspark_mask_embd    = create_tensor(tn(LLM_TENSOR_DSPARK_MASK_EMBD,   "weight"), {n_embd}, 0);
        dspark_fuse         = create_tensor(tn(LLM_TENSOR_DSPARK_FUSE,        "weight"), {(int64_t) target_layer_ids.size(), n_layer + 1}, 0);
        dspark_norm         = create_tensor(tn(LLM_TENSOR_DSPARK_NORM,        "weight"), {n_embd}, 0);
        dspark_markov_w1    = create_tensor(tn(LLM_TENSOR_DSPARK_MARKOV_W1,   "weight"), {rank, hparams.n_vocab_padded}, 0);
        dspark_joint_proj   = create_tensor(tn(LLM_TENSOR_DSPARK_JOINT_PROJ,  "weight"), {2*rank + 2*n_embd, 3*rank}, 0);
        dspark_joint_proj_b = create_tensor(tn(LLM_TENSOR_DSPARK_JOINT_PROJ,  "bias"),   {3*rank}, 0);
        dspark_hidden_out   = create_tensor(tn(LLM_TENSOR_DSPARK_HIDDEN_OUT,  "weight"), {rank, n_embd}, 0);
        dspark_hidden_out_b = create_tensor(tn(LLM_TENSOR_DSPARK_HIDDEN_OUT,  "bias"),   {n_embd}, 0);
        // optional, offline: the target lm head folded through hidden_out (ink_dspark_fold.py)
        dspark_head_fold    = create_tensor(tn(LLM_TENSOR_DSPARK_HIDDEN_OUT,  "fold"),   {rank, hparams.n_vocab_padded}, TENSOR_NOT_REQUIRED);
        dspark_head_fold_b  = create_tensor(tn(LLM_TENSOR_DSPARK_HIDDEN_OUT,  "fold_bias"), {hparams.n_vocab_padded}, dspark_head_fold ? 0 : TENSOR_NOT_REQUIRED);
        for (int i = 0; i < n_layer; ++i) {
            auto & l = layers[i];
            const int64_t hd = hparams.n_embd_head_k(i);
            const int64_t q  = hd*hparams.n_head(i);
            const int64_t kv = hd*hparams.n_head_kv(i);
            l.attn_norm       = create_tensor(tn(LLM_TENSOR_ATTN_NORM,       "weight", i), {n_embd}, 0);
            l.ffn_norm        = create_tensor(tn(LLM_TENSOR_FFN_NORM,        "weight", i), {n_embd}, 0);
            l.dflare_norm     = create_tensor(tn(LLM_TENSOR_DFLARE_NORM,     "weight", i), {n_embd}, 0);
            l.wq              = create_tensor(tn(LLM_TENSOR_ATTN_Q,          "weight", i), {n_embd, q}, 0);
            l.wk              = create_tensor(tn(LLM_TENSOR_ATTN_K,          "weight", i), {n_embd, kv}, 0);
            l.wv              = create_tensor(tn(LLM_TENSOR_ATTN_V,          "weight", i), {n_embd, kv}, 0);
            l.wo              = create_tensor(tn(LLM_TENSOR_ATTN_OUT,        "weight", i), {q, n_embd}, 0);
            l.attn_k_ctx      = create_tensor(tn(LLM_TENSOR_ATTN_K_CTX,      "weight", i), {n_embd, kv}, 0);
            l.attn_v_ctx      = create_tensor(tn(LLM_TENSOR_ATTN_V_CTX,      "weight", i), {n_embd, kv}, 0);
            l.attn_q_norm     = create_tensor(tn(LLM_TENSOR_ATTN_Q_NORM,     "weight", i), {hd}, 0);
            l.attn_k_norm     = create_tensor(tn(LLM_TENSOR_ATTN_K_NORM,     "weight", i), {hd}, 0);
            l.attn_k_ctx_norm = create_tensor(tn(LLM_TENSOR_ATTN_K_CTX_NORM, "weight", i), {hd}, 0);
            l.ffn_gate        = create_tensor(tn(LLM_TENSOR_FFN_GATE,        "weight", i), {n_embd, hparams.n_ff(i)}, 0);
            l.ffn_up          = create_tensor(tn(LLM_TENSOR_FFN_UP,          "weight", i), {n_embd, hparams.n_ff(i)}, 0);
            l.ffn_down        = create_tensor(tn(LLM_TENSOR_FFN_DOWN,        "weight", i), {hparams.n_ff(i), n_embd}, 0);
        }
        return;
    }

    const int64_t n_embd_inp = hparams.n_embd_inp_enc();

    tok_embd        = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD,       "weight"), { n_embd, n_vocab }, TENSOR_NOT_REQUIRED);

    // reduced draft vocab (optional): d2t maps draft rows to target token ids
    int64_t n_vocab_draft = n_vocab;
    const struct ggml_tensor * d2t_meta = ml->get_tensor_meta("d2t");
    if (d2t_meta) {
        n_vocab_draft = d2t_meta->ne[0];
        d2t = create_tensor(tn(LLM_TENSOR_D2T), { n_vocab_draft }, 0);
        LLAMA_LOG_INFO("%s: DFlash using d2t mapping (draft_vocab_size = %lld)\n", __func__, (long long) n_vocab_draft);
    }

    // DSpark = DFlash + a semi-autoregressive Markov head and Confidence head
    const struct ggml_tensor * markov_meta = ml->get_tensor_meta("markov_w1.weight");
    if (markov_meta) {
        const int64_t dspark_markov_rank = markov_meta->ne[0];

        dspark_markov_w1   = create_tensor(tn(LLM_TENSOR_DSPARK_MARKOV_W1, "weight"), { dspark_markov_rank, n_vocab }, 0);
        dspark_markov_w2   = create_tensor(tn(LLM_TENSOR_DSPARK_MARKOV_W2, "weight"), { dspark_markov_rank, n_vocab_draft }, 0);
        dspark_markov_w2_s = create_tensor(tn(LLM_TENSOR_DSPARK_MARKOV_W2, "scale"),  { 1 }, TENSOR_NOT_REQUIRED);

        dspark_conf_proj   = create_tensor(tn(LLM_TENSOR_DSPARK_CONF_PROJ, "weight"), { n_embd + dspark_markov_rank, 1 }, TENSOR_NOT_REQUIRED);
        dspark_conf_proj_b = create_tensor(tn(LLM_TENSOR_DSPARK_CONF_PROJ, "bias"),   { 1 },             TENSOR_NOT_REQUIRED);

        dspark_joint_proj   = create_tensor(tn(LLM_TENSOR_DSPARK_JOINT_PROJ, "weight"), { n_embd + 2*dspark_markov_rank, 3*dspark_markov_rank }, TENSOR_NOT_REQUIRED);
        dspark_joint_proj_b = create_tensor(tn(LLM_TENSOR_DSPARK_JOINT_PROJ, "bias"),   { 3*dspark_markov_rank }, dspark_joint_proj ? 0 : TENSOR_NOT_REQUIRED);

        LLAMA_LOG_INFO("%s: DFlash with DSpark markov head (rank = %lld)\n", __func__, (long long) dspark_markov_rank);
    }

    const struct ggml_tensor * selector_meta = ml->get_tensor_meta("selector_hidden.weight");
    const bool conv_meta = hparams.dflash_conv_kernel_size > 0 && hparams.dflash_conv_group_size > 0;
    if (conv_meta && n_embd % hparams.dflash_conv_group_size != 0) {
        throw std::runtime_error("DFlash hidden size must be divisible by conv_group_size");
    }
    if (selector_meta) {
        const int64_t rank = hparams.dflash_selector_rank;
        if (rank <= 0 || hparams.dflash_block_size <= 0 || hparams.dflash_selector_top_k <= 0 ||
                hparams.dflash_conv_kernel_size <= 0 || hparams.dflash_conv_group_size <= 0) {
            throw std::runtime_error("DFlash2 model is missing conv/selector metadata");
        }
        if (n_embd % hparams.dflash_conv_group_size != 0) {
            throw std::runtime_error("DFlash2 hidden size must be divisible by conv_group_size");
        }
        if (n_embd < hparams.dflash_selector_top_k * (hparams.dflash_selector_top_k + 1)) {
            throw std::runtime_error("DFlash2 hidden size is too small for the selector lattice");
        }

        dflash_selector_prev   = create_tensor(tn(LLM_TENSOR_DFLASH_SELECTOR_PREV,   "weight"), { rank, n_vocab }, 0);
        dflash_selector_next   = create_tensor(tn(LLM_TENSOR_DFLASH_SELECTOR_NEXT,   "weight"), { rank, n_vocab }, 0);
        dflash_selector_hidden = create_tensor(tn(LLM_TENSOR_DFLASH_SELECTOR_HIDDEN, "weight"), { n_embd, rank }, 0);

        LLAMA_LOG_INFO("%s: DFlash2 conv kernel = %u, group = %u, selector rank = %u, top-k = %u\n", __func__,
                hparams.dflash_conv_kernel_size, hparams.dflash_conv_group_size,
                hparams.dflash_selector_rank, hparams.dflash_selector_top_k);
    }

    if (hparams.lilicorr_layers > 0) {
        const int64_t hidden = hparams.lilicorr_hidden_size;
        const int64_t top_k  = hparams.lilicorr_candidate_topk;
        const int64_t heads  = hparams.lilicorr_num_heads;
        uint32_t factor = 0, mlp = 0;
        ml->get_key(LLM_KV_LILICORR_FACTOR_DIM, factor);
        ml->get_key(LLM_KV_LILICORR_MLP_HIDDEN_SIZE, mlp);
        const int64_t slots = hparams.dflash_block_size - 1;
        const int feature_bid = n_layer_all + hparams.lilicorr_layers;
        if (factor == 0 || mlp == 0 || hparams.lilicorr_layers > layers.size()) {
            throw std::runtime_error("invalid LiLiCorr head dimensions");
        }
        if (hidden != n_embd) {
            lilicorr_token_proj         = create_tensor(tn(LLM_TENSOR_LILICORR_TOKEN_PROJ, "weight"), { n_embd, hidden }, 0);
            lilicorr_token_proj_b       = create_tensor(tn(LLM_TENSOR_LILICORR_TOKEN_PROJ, "bias"),   { hidden },         0);
            lilicorr_token_proj_s       = create_tensor(tn(LLM_TENSOR_LILICORR_TOKEN_PROJ, "scale"),  { 1 }, TENSOR_NOT_REQUIRED);
        }
        lilicorr_pass_hidden_proj       = create_tensor(tn(LLM_TENSOR_LILICORR_PASS_HIDDEN_PROJ, "weight"), { hparams.n_embd, hidden }, 0);
        lilicorr_pass_hidden_proj_b     = create_tensor(tn(LLM_TENSOR_LILICORR_PASS_HIDDEN_PROJ, "bias"),   { hidden },                 0);
        lilicorr_pass_hidden_proj_s     = create_tensor(tn(LLM_TENSOR_LILICORR_PASS_HIDDEN_PROJ, "scale"),  { 1 }, TENSOR_NOT_REQUIRED);
        lilicorr_feature_norm           = create_tensor(tn(LLM_TENSOR_FFN_NORM, "weight", feature_bid), { 5 }, 0);
        lilicorr_feature_norm_b         = create_tensor(tn(LLM_TENSOR_FFN_NORM, "bias", feature_bid),   { 5 }, 0);
        lilicorr_feature_mlp_1          = create_tensor(tn(LLM_TENSOR_FFN_UP, "weight", feature_bid), { 5, hidden }, 0);
        lilicorr_feature_mlp_1_b        = create_tensor(tn(LLM_TENSOR_FFN_UP, "bias", feature_bid),   { hidden },    0);
        lilicorr_feature_mlp_3          = create_tensor(tn(LLM_TENSOR_FFN_DOWN, "weight", feature_bid), { hidden, hidden }, 0);
        lilicorr_feature_mlp_3_b        = create_tensor(tn(LLM_TENSOR_FFN_DOWN, "bias", feature_bid),   { hidden },         0);
        lilicorr_slot_embedding         = create_tensor(tn(LLM_TENSOR_LILICORR_SLOT_EMBD, "weight"), { hidden, slots }, 0);
        lilicorr_rank_embedding         = create_tensor(tn(LLM_TENSOR_LILICORR_RANK_EMBD, "weight"), { hidden, top_k }, 0);
        lilicorr_attention_bias         = create_tensor(tn(LLM_TENSOR_LILICORR_ATTN_BIAS, "bias"), { slots * top_k, slots * top_k, heads }, 0);
        lilicorr_context_proj           = create_tensor(tn(LLM_TENSOR_LILICORR_CONTEXT_PROJ, "weight"), { n_embd, hidden }, 0);
        lilicorr_context_proj_b         = create_tensor(tn(LLM_TENSOR_LILICORR_CONTEXT_PROJ, "bias"),   { hidden },         0);
        lilicorr_context_proj_s         = create_tensor(tn(LLM_TENSOR_LILICORR_CONTEXT_PROJ, "scale"),  { 1 }, TENSOR_NOT_REQUIRED);
        for (uint32_t i = 0; i < hparams.lilicorr_layers; ++i) {
            const int bid = n_layer_all + i;
            layers[i].lilicorr_attn_norm       = create_tensor(tn(LLM_TENSOR_ATTN_NORM, "weight", bid), { hidden }, 0);
            layers[i].lilicorr_mlp_norm        = create_tensor(tn(LLM_TENSOR_FFN_NORM, "weight", bid), { hidden },  0);
            layers[i].lilicorr_attn_in_proj    = create_tensor(tn(LLM_TENSOR_LILICORR_ATTN_IN_PROJ, "weight", i), { hidden, 3 * hidden }, 0);
            layers[i].lilicorr_attn_in_proj_b  = create_tensor(tn(LLM_TENSOR_LILICORR_ATTN_IN_PROJ, "bias", i), { 3 * hidden },           0);
            layers[i].lilicorr_attn_out_proj   = create_tensor(tn(LLM_TENSOR_ATTN_OUT, "weight", bid), { hidden, hidden }, 0);
            layers[i].lilicorr_attn_out_proj_b = create_tensor(tn(LLM_TENSOR_ATTN_OUT, "bias", bid), { hidden },           0);
            layers[i].lilicorr_attn_out_proj_s = create_tensor(tn(LLM_TENSOR_ATTN_OUT, "scale", bid), { 1 }, TENSOR_NOT_REQUIRED);
            layers[i].lilicorr_mlp_0           = create_tensor(tn(LLM_TENSOR_FFN_UP, "weight", bid), { hidden, mlp }, 0);
            layers[i].lilicorr_mlp_0_b         = create_tensor(tn(LLM_TENSOR_FFN_UP, "bias", bid), { mlp },           0);
            layers[i].lilicorr_mlp_0_s         = create_tensor(tn(LLM_TENSOR_FFN_UP, "scale", bid), { 1 }, TENSOR_NOT_REQUIRED);
            layers[i].lilicorr_mlp_2           = create_tensor(tn(LLM_TENSOR_FFN_DOWN, "weight", bid), { mlp, hidden }, 0);
            layers[i].lilicorr_mlp_2_b         = create_tensor(tn(LLM_TENSOR_FFN_DOWN, "bias", bid), { hidden },        0);
            layers[i].lilicorr_mlp_2_s         = create_tensor(tn(LLM_TENSOR_FFN_DOWN, "scale", bid), { 1 }, TENSOR_NOT_REQUIRED);
        }
        lilicorr_output_norm            = create_tensor(tn(LLM_TENSOR_LILICORR_OUTPUT_NORM, "weight"), { hidden }, 0);
        lilicorr_anchor_norm            = create_tensor(tn(LLM_TENSOR_LILICORR_ANCHOR_NORM, "weight"), { hidden }, 0);
        lilicorr_factor_input_proj      = create_tensor(tn(LLM_TENSOR_LILICORR_FACTOR_INPUT_PROJ, "weight"), { 3 * hidden, hidden }, 0);
        lilicorr_factor_input_proj_b    = create_tensor(tn(LLM_TENSOR_LILICORR_FACTOR_INPUT_PROJ, "bias"), { hidden },               0);
        lilicorr_out_head               = create_tensor(tn(LLM_TENSOR_LILICORR_OUT_HEAD, "weight"), { hidden, factor }, 0);
        lilicorr_out_head_b             = create_tensor(tn(LLM_TENSOR_LILICORR_OUT_HEAD, "bias"), { factor },           0);
        lilicorr_in_head                = create_tensor(tn(LLM_TENSOR_LILICORR_IN_HEAD, "weight"), { hidden, factor }, 0);
        lilicorr_in_head_b              = create_tensor(tn(LLM_TENSOR_LILICORR_IN_HEAD, "bias"), { factor },           0);
        lilicorr_anchor_out_head        = create_tensor(tn(LLM_TENSOR_LILICORR_ANCHOR_OUT_HEAD, "weight"), { hidden, factor }, 0);
        lilicorr_anchor_out_head_b      = create_tensor(tn(LLM_TENSOR_LILICORR_ANCHOR_OUT_HEAD, "bias"), { factor },           0);
    }

    fc              = create_tensor(tn(LLM_TENSOR_FC,              "weight"), { n_embd_inp, n_embd }, 0);
    fc_s            = create_tensor(tn(LLM_TENSOR_FC,              "scale"),  { 1 }, TENSOR_NOT_REQUIRED);
    fc_in_s         = create_tensor(tn(LLM_TENSOR_FC,              "input_scale"), { 1 }, TENSOR_NOT_REQUIRED);
    output_norm_enc = create_tensor(tn(LLM_TENSOR_ENC_OUTPUT_NORM, "weight"), { n_embd }, 0); // encoder hidden_norm (after fc)
    output_norm     = create_tensor(tn(LLM_TENSOR_OUTPUT_NORM,    "weight"), { n_embd }, 0); // decoder final norm

    // Laguna drafters norm each captured target feature before concat + fc;
    // the per-aux weights are stacked to [n_embd, n_aux] at conversion time
    if (decoder_laguna) {
        aux_norm = create_tensor(tn(LLM_TENSOR_ENC_AUX_NORM, "weight"), { n_embd, (int64_t) target_layer_ids.size() }, 0);
    }

    // optional: reduced-vocab drafts ship their own lm head, full-vocab drafts can share the target's via ctx_other
    // a draft with its own embeddings + head references no target tensors and can run on devices the target does not use (e.g. -devd with a tensor-split target)
    output   = create_tensor(tn(LLM_TENSOR_OUTPUT,     "weight"), { n_embd, n_vocab_draft }, TENSOR_NOT_REQUIRED);

    if (hparams.n_lora_kv > 0) {
        const int64_t kv_lora_rank      = hparams.n_lora_kv;
        const int64_t n_embd_head_k_mla = hparams.n_embd_head_k_mla();
        const int64_t n_embd_head_v_mla = hparams.n_embd_head_v_mla();
        const int64_t n_embd_head_nope  = n_embd_head_k_mla - n_rot;

        dspark_mask_embd = create_tensor(tn(LLM_TENSOR_DSPARK_MASK_EMBD, "weight"), { n_embd, hparams.dflash_block_size - 1 }, 0);

        for (int i = 0; i < n_layer; ++i) {
            auto & layer = layers[i];

            layer.attn_norm      = create_tensor(tn(LLM_TENSOR_ATTN_NORM,      "weight", i), { n_embd }, 0);
            layer.wq             = create_tensor(tn(LLM_TENSOR_ATTN_Q,         "weight", i), { n_embd, n_head * n_embd_head_k_mla }, 0);
            layer.wkv_a_mqa      = create_tensor(tn(LLM_TENSOR_ATTN_KV_A_MQA,  "weight", i), { n_embd, kv_lora_rank + n_rot }, 0);
            layer.attn_kv_a_norm = create_tensor(tn(LLM_TENSOR_ATTN_KV_A_NORM, "weight", i), { kv_lora_rank }, 0);
            layer.wk_b           = create_tensor(tn(LLM_TENSOR_ATTN_K_B,       "weight", i), { n_embd_head_nope, kv_lora_rank, n_head }, 0);
            layer.wv_b           = create_tensor(tn(LLM_TENSOR_ATTN_V_B,       "weight", i), { kv_lora_rank, n_embd_head_v_mla, n_head }, 0);
            layer.wo             = create_tensor(tn(LLM_TENSOR_ATTN_OUT,       "weight", i), { n_head * n_embd_head_v_mla, n_embd }, 0);

            layer.ffn_norm = create_tensor(tn(LLM_TENSOR_FFN_NORM, "weight", i), { n_embd }, 0);
            layer.ffn_gate = create_tensor(tn(LLM_TENSOR_FFN_GATE, "weight", i), { n_embd, n_ff }, 0);
            layer.ffn_down = create_tensor(tn(LLM_TENSOR_FFN_DOWN, "weight", i), { n_ff, n_embd }, 0);
            layer.ffn_up   = create_tensor(tn(LLM_TENSOR_FFN_UP,   "weight", i), { n_embd, n_ff }, 0);
        }
        return;
    }

    if (hparams.dsv4_hc_mult > 0) {
        const int64_t q_lora_rank     = hparams.n_lora_q;
        const int64_t n_ff_exp        = hparams.n_ff_exp();
        const int64_t n_expert_shared = hparams.n_expert_shared;
        const int64_t n_embd_head     = hparams.n_embd_head_k();
        const int64_t o_groups        = hparams.dsv4_o_group_count;
        const int64_t o_lora_rank     = hparams.dsv4_o_lora_rank;
        const int64_t hc_mult         = hparams.dsv4_hc_mult;
        const int64_t hc_dim          = hc_mult * n_embd;
        const int64_t hc_mix_dim      = (2 + hc_mult) * hc_mult;

        // single-pass mHC: collapse with the last FFN pre-mix, no hc_head
        if (!hparams.dsv4_hc_single_pass) {
            hc_head_fn    = create_tensor(tn(LLM_TENSOR_HC_HEAD_FN,    "weight"), {hc_dim, hc_mult}, 0);
            hc_head_base  = create_tensor(tn(LLM_TENSOR_HC_HEAD_BASE,  "weight"), {hc_mult}, 0);
            hc_head_scale = create_tensor(tn(LLM_TENSOR_HC_HEAD_SCALE, "weight"), {1}, 0);
        }

        for (int i = 0; i < n_layer; ++i) {
            auto & layer = layers[i];

            layer.attn_norm     = create_tensor(tn(LLM_TENSOR_ATTN_NORM,     "weight", i), {n_embd}, 0);
            layer.attn_sinks    = create_tensor(tn(LLM_TENSOR_ATTN_SINKS,    "weight", i), {n_head}, 0);
            layer.wq_a          = create_tensor(tn(LLM_TENSOR_ATTN_Q_A,      "weight", i), {n_embd, q_lora_rank}, 0);
            layer.attn_q_a_norm = create_tensor(tn(LLM_TENSOR_ATTN_Q_A_NORM, "weight", i), {q_lora_rank}, 0);
            layer.wq_b          = create_tensor(tn(LLM_TENSOR_ATTN_Q_B,      "weight", i), {q_lora_rank, n_head * n_embd_head}, 0);
            layer.wkv           = create_tensor(tn(LLM_TENSOR_ATTN_KV,       "weight", i), {n_embd, n_embd_head}, 0);
            layer.attn_kv_norm  = create_tensor(tn(LLM_TENSOR_ATTN_KV_NORM,  "weight", i), {n_embd_head}, 0);
            layer.wo_a          = create_tensor(tn(LLM_TENSOR_ATTN_OUT_A,    "weight", i), {n_head * n_embd_head / o_groups, o_lora_rank * o_groups}, 0);
            layer.wo_b          = create_tensor(tn(LLM_TENSOR_ATTN_OUT_B,    "weight", i), {o_groups * o_lora_rank, n_embd}, 0);

            layer.hc_attn_fn    = create_tensor(tn(LLM_TENSOR_HC_ATTN_FN,    "weight", i), {hc_dim, hc_mix_dim}, 0);
            layer.hc_attn_base  = create_tensor(tn(LLM_TENSOR_HC_ATTN_BASE,  "weight", i), {hc_mix_dim}, 0);
            layer.hc_attn_scale = create_tensor(tn(LLM_TENSOR_HC_ATTN_SCALE, "weight", i), {3}, 0);
            layer.hc_ffn_fn     = create_tensor(tn(LLM_TENSOR_HC_FFN_FN,     "weight", i), {hc_dim, hc_mix_dim}, 0);
            layer.hc_ffn_base   = create_tensor(tn(LLM_TENSOR_HC_FFN_BASE,   "weight", i), {hc_mix_dim}, 0);
            layer.hc_ffn_scale  = create_tensor(tn(LLM_TENSOR_HC_FFN_SCALE,  "weight", i), {3}, 0);

            layer.ffn_gate_inp    = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP,    "weight", i), {n_embd, n_expert}, 0);
            layer.ffn_exp_probs_b = create_tensor(tn(LLM_TENSOR_FFN_EXP_PROBS_B, "bias",   i), {n_expert}, 0);
            layer.ffn_norm        = create_tensor(tn(LLM_TENSOR_FFN_NORM,        "weight", i), {n_embd}, 0);

            layer.ffn_gate_exps = create_tensor(tn(LLM_TENSOR_FFN_GATE_EXPS, "weight", i), {n_embd,   n_ff_exp, n_expert}, 0);
            layer.ffn_down_exps = create_tensor(tn(LLM_TENSOR_FFN_DOWN_EXPS, "weight", i), {n_ff_exp, n_embd,   n_expert}, 0);
            layer.ffn_up_exps   = create_tensor(tn(LLM_TENSOR_FFN_UP_EXPS,   "weight", i), {n_embd,   n_ff_exp, n_expert}, 0);

            layer.ffn_gate_shexp = create_tensor(tn(LLM_TENSOR_FFN_GATE_SHEXP, "weight", i), {n_embd,                     n_ff_exp * n_expert_shared}, 0);
            layer.ffn_down_shexp = create_tensor(tn(LLM_TENSOR_FFN_DOWN_SHEXP, "weight", i), {n_ff_exp * n_expert_shared, n_embd                    }, 0);
            layer.ffn_up_shexp   = create_tensor(tn(LLM_TENSOR_FFN_UP_SHEXP,   "weight", i), {n_embd,                     n_ff_exp * n_expert_shared}, 0);
        }
        return;

    }

    for (int i = 0; i < n_layer; ++i) {
        auto & layer = layers[i];

        layer.attn_norm = create_tensor(tn(LLM_TENSOR_ATTN_NORM, "weight", i), { n_embd }, 0);

        layer.wq = create_tensor(tn(LLM_TENSOR_ATTN_Q,   "weight", i), { n_embd, n_embd_head_k * n_head }, 0);
        layer.wk = create_tensor(tn(LLM_TENSOR_ATTN_K,   "weight", i), { n_embd, n_embd_k_gqa }, 0);
        layer.wv = create_tensor(tn(LLM_TENSOR_ATTN_V,   "weight", i), { n_embd, n_embd_v_gqa }, TENSOR_NOT_REQUIRED);
        layer.wo = create_tensor(tn(LLM_TENSOR_ATTN_OUT, "weight", i), { n_embd_head_k * n_head, n_embd }, 0);

        layer.attn_q_norm = create_tensor(tn(LLM_TENSOR_ATTN_Q_NORM, "weight", i), { n_embd_head_k }, 0);
        layer.attn_k_norm = create_tensor(tn(LLM_TENSOR_ATTN_K_NORM, "weight", i), { n_embd_head_k }, 0);

        // Optional attention output gate (Laguna drafters). Per-head or
        // per-element, distinguished by the stored width, same as the Laguna
        // target arch. Absent on generic DFlash drafters.
        if (decoder_laguna) {
            const ggml_tensor * gate_meta = ml->get_tensor_meta(tn(LLM_TENSOR_ATTN_GATE, "weight", i).str().c_str());
            if (gate_meta != nullptr) {
                const int64_t n_gate_out = gate_meta->ne[1];
                if (n_gate_out != n_head && n_gate_out != n_embd_head_k * n_head) {
                    GGML_ABORT("DFlash: unexpected attention gate width %lld at layer %d "
                               "(expected %lld per-head or %lld per-element)",
                               (long long) n_gate_out, i, (long long) n_head, (long long) (n_embd_head_k * n_head));
                }
                layer.wqkv_gate = create_tensor(tn(LLM_TENSOR_ATTN_GATE, "weight", i), { n_embd, n_gate_out }, 0);
            }
        }
        layer.attn_post_norm = create_tensor(tn(LLM_TENSOR_ATTN_POST_NORM, "weight", i), { n_embd }, TENSOR_NOT_REQUIRED);
        layer.ffn_post_norm  = create_tensor(tn(LLM_TENSOR_FFN_POST_NORM,  "weight", i), { n_embd }, TENSOR_NOT_REQUIRED);
        layer.out_scale      = create_tensor(tn(LLM_TENSOR_LAYER_OUT_SCALE, "weight", i), { 1 }, TENSOR_NOT_REQUIRED);
        layer.rope_freqs     = create_tensor(tn(LLM_TENSOR_ROPE_FREQS, "weight", i), { n_embd_head_k/2 }, TENSOR_NOT_REQUIRED | (i > 0 ? TENSOR_DUPLICATED : 0));

        // optional per-head attention sinks (e.g. Nemotron DSpark)
        layer.attn_sinks = create_tensor(tn(LLM_TENSOR_ATTN_SINKS, "weight", i), { n_head }, TENSOR_NOT_REQUIRED);

        layer.ffn_norm = create_tensor(tn(LLM_TENSOR_FFN_NORM, "weight", i), { n_embd }, 0);
        layer.ffn_gate = create_tensor(tn(LLM_TENSOR_FFN_GATE, "weight", i), { n_embd, n_ff }, 0);
        layer.ffn_down = create_tensor(tn(LLM_TENSOR_FFN_DOWN, "weight", i), { n_ff, n_embd }, 0);
        layer.ffn_up   = create_tensor(tn(LLM_TENSOR_FFN_UP,   "weight", i), { n_embd, n_ff }, 0);

        if (conv_meta) {
            const int64_t kernel = hparams.dflash_conv_kernel_size;
            const int64_t groups = n_embd / hparams.dflash_conv_group_size;
            const int64_t projected = 2 * kernel * groups;
            layer.dflash_attn_conv_base = create_tensor(tn(LLM_TENSOR_DFLASH_ATTN_CONV_BASE, i), { n_embd, kernel, 2 }, 0);
            layer.dflash_attn_conv_proj = create_tensor(tn(LLM_TENSOR_DFLASH_ATTN_CONV_PROJ, "weight", i), { n_embd, projected }, 0);
            layer.dflash_ffn_conv_base  = create_tensor(tn(LLM_TENSOR_DFLASH_FFN_CONV_BASE, i), { n_embd, kernel, 2 }, 0);
            layer.dflash_ffn_conv_proj  = create_tensor(tn(LLM_TENSOR_DFLASH_FFN_CONV_PROJ,  "weight", i), { n_embd, projected }, 0);
        }
    }

    // DSpine: code bridge after every layer, its last write is refined over the top-k lattice
    const struct ggml_tensor * dspine_codebook_meta = ml->get_tensor_meta("dspine_codebook.weight");
    const struct ggml_tensor * dspine_gate_meta     = ml->get_tensor_meta("dspine_gate.weight");
    {
        // [DSPINE-V07] a file with any DSpine tensor must carry the whole code bridge
        const char * dspine_names[] = { "dspine_codebook.weight", "dspine_gate.weight", "dspine_gate.bias",
                                        "dspine_pred_gate.weight", "dspine_prev.weight" };
        int n_found = 0;
        for (const char * name : dspine_names) {
            n_found += ml->get_tensor_meta(name) ? 1 : 0;
        }
        for (int i = 0; i < n_layer; ++i) {
            n_found += ml->get_tensor_meta(tn(LLM_TENSOR_DSPINE_READ,  "weight", i).str().c_str()) ? 1 : 0;
            n_found += ml->get_tensor_meta(tn(LLM_TENSOR_DSPINE_WRITE, "weight", i).str().c_str()) ? 1 : 0;
        }
        const int n_want = 5 + 2 * n_layer;
        if (n_found != 0 && n_found != n_want) {
            throw std::runtime_error(format("incomplete DSpine drafter: %d of %d dspine tensors present", n_found, n_want));
        }
    }
    if (dspine_codebook_meta && dspine_gate_meta) {
        if (ggml_n_dims(dspine_codebook_meta) != 2 || ggml_n_dims(dspine_gate_meta) != 2) {
            throw std::runtime_error("invalid DSpine tensors: codebook and gate must be 2-D");
        }
        const int64_t code = dspine_codebook_meta->ne[0];
        const int64_t rank = dspine_gate_meta->ne[1];
        const int64_t top_k = hparams.dflash_selector_top_k;
        if (top_k < 2 || top_k > n_vocab || n_embd < top_k * (top_k + 1) || selector_meta || hparams.dflash_block_size < 2) {
            throw std::runtime_error("invalid DSpine metadata");
        }
        // the code bridge carries each position's predecessor, so the block must be causal; a file converted without
        // dflash.attention.causal = true would run non-causal (still exact, but acceptance collapses silently)
        bool dspine_causal = false;
        ml->get_key(LLM_KV_ATTENTION_CAUSAL, dspine_causal, false);
        if (!dspine_causal) {
            throw std::runtime_error("DSpine drafter requires dflash.attention.causal = true");
        }

        dspine_codebook  = create_tensor(tn(LLM_TENSOR_DSPINE_CODEBOOK,  "weight"), { code, n_vocab }, 0);
        dspine_gate      = create_tensor(tn(LLM_TENSOR_DSPINE_GATE,      "weight"), { code, rank }, 0);
        dspine_gate_b    = create_tensor(tn(LLM_TENSOR_DSPINE_GATE,      "bias"),   { rank }, 0);
        dspine_pred_gate = create_tensor(tn(LLM_TENSOR_DSPINE_PRED_GATE, "weight"), { code, rank }, 0);
        dspine_prev      = create_tensor(tn(LLM_TENSOR_DSPINE_PREV,      "weight"), { code, rank }, 0);
        for (int i = 0; i < n_layer; ++i) {
            layers[i].dspine_read  = create_tensor(tn(LLM_TENSOR_DSPINE_READ,  "weight", i), { n_embd, code }, 0);
            layers[i].dspine_write = create_tensor(tn(LLM_TENSOR_DSPINE_WRITE, "weight", i), { rank, n_embd }, 0);
        }

        LLAMA_LOG_INFO("%s: DSpine code bridge (code = %lld, rank = %lld, top-k = %lld)\n", __func__,
                (long long) code, (long long) rank, (long long) top_k);
    }
}

template <>
ggml_tensor * llama_model_dflash::graph<true>::build_inp_embd_enc() const {
    const int64_t n_embd_inp = hparams.n_embd_inp_enc();
    auto inp_target = std::make_unique<llm_graph_input_embd>(n_embd_inp);

    inp_target->embd = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_embd_inp, n_tokens);
    ggml_set_input(inp_target->embd);

    ggml_tensor * cur = inp_target->embd;
    cb(cur, "inp_embd", -1);

    res->add_input(std::move(inp_target));

    return cur;
}

// DFlash Encoder: processes target model features through feature fusion layer
template <>
llama_model_dflash::graph<true>::graph(const llm_graph_params & params) : llm_graph_context(params) {
    const auto & model_df = static_cast<const llama_model_dflash &>(model);

    ggml_tensor * cur = build_inp_embd_enc();

    // Laguna drafters RMS-norm each captured feature before concat + fc.
    // View the concatenated input as [n_feat, n_aux, n_tokens], norm over
    // n_feat, and multiply by the stacked per-aux weights [n_feat, n_aux].
    if (model_df.aux_norm != nullptr) {
        const int64_t n_aux  = model_df.aux_norm->ne[1];
        const int64_t n_feat = hparams.n_embd_inp_enc() / n_aux;

        cur = ggml_reshape_3d(ctx0, cur, n_feat, n_aux, n_tokens);
        cur = ggml_rms_norm(ctx0, cur, hparams.f_norm_rms_eps);
        cur = ggml_mul(ctx0, cur, model_df.aux_norm);
        cur = ggml_reshape_2d(ctx0, cur, n_feat * n_aux, n_tokens);
        cb(cur, "enc_aux_norm", -1);
    }

    cur = build_lora_mm(model.fc, cur, model.fc_s);
    cb(cur, "fc_out", -1);

    cur = build_norm(cur, model.output_norm_enc, NULL, LLM_NORM_RMS, -1);
    cb(cur, "enc_norm_out", -1);

    ggml_set_output(cur);
    res->t_h_nextn = cur;

    ggml_build_forward_expand(gf, cur);
}

// target features of an injection batch: host embd rows, or rows of the target's layer input device buffer
// [HEADTIERS] the borrowed target head: the single head as before, or (frequency-tiered target, LLAMA_HEAD_TIERS=1) the
// tiered logits zero-padded to the single head's padded width, so every view, trim and the fused DSpark head see the
// same shape. Every reader takes only the first n_vocab_unpadded columns; the real columns are the same row dot products.
static ggml_tensor * build_target_head(llm_graph_context & g, const llama_model & target, ggml_tensor * cur) {
    if (target.output != nullptr) {
        return g.build_lora_mm(target.output, cur, target.output_s);
    }
    GGML_ASSERT(target.output_tier[0] != nullptr && target.output_tier_map != nullptr && "draft model: the target has no output head");
    const int n_tiers = target.output_tier[2] ? 3 : target.output_tier[1] ? 2 : 1;
    return llama_head_tiers_logits_padded(g.ctx0, target.output_tier, n_tiers, target.output_tier_map, cur,
            (int64_t) target.hparams.n_vocab_padded);
}

static ggml_tensor * build_inp_target_features(llm_graph_context & g, llm_graph_input_embd & inp, int64_t n_embd_inp) {
    if (g.ubatch.embd_row) {
        GGML_ASSERT(g.layer_inp_src != nullptr && g.layer_inp_src->ne[0] == n_embd_inp);

        inp.embd_rows = ggml_new_tensor_1d(g.ctx0, GGML_TYPE_I32, g.n_tokens);
        ggml_set_input(inp.embd_rows);

        ggml_tensor * rows = ggml_get_rows(g.ctx0, g.layer_inp_src, inp.embd_rows);

        // Gather on the device owning the target buffer so only the selected rows cross devices.
        if (g.layer_inp_src->buffer != nullptr) {
            ggml_backend_dev_t dev_src = ggml_backend_buft_get_device(ggml_backend_buffer_get_type(g.layer_inp_src->buffer));
            if (dev_src != nullptr) {
                for (int i = 0; i < ggml_backend_sched_get_n_backends(g.sched); ++i) {
                    ggml_backend_t backend = ggml_backend_sched_get_backend(g.sched, i);
                    if (ggml_backend_get_device(backend) == dev_src) {
                        ggml_backend_sched_set_tensor_backend(g.sched, rows, backend);
                        break;
                    }
                }
            }
        }

        return rows;
    }

    inp.embd = ggml_new_tensor_2d(g.ctx0, GGML_TYPE_F32, n_embd_inp, g.n_tokens);
    ggml_set_input(inp.embd);

    return inp.embd;
}

// DSpark (DFlash + Markov & Confidence head): Markov bias on the draft logits, chained per block position
static void build_dspark_markov_head(llm_graph_context & g, const llama_model & model, ggml_tensor * tokens, ggml_tensor * hidden = nullptr) {
    ggml_context * ctx0 = g.ctx0;
    auto         & res  = g.res;

    ggml_tensor * w1 = model.dspark_markov_w1;
    ggml_tensor * w2 = model.dspark_markov_w2;
    GGML_ASSERT(w1 && w2 && "DSpark markov weights not loaded");

    // confidence head is optional
    const bool has_conf = model.dspark_conf_proj != nullptr;

    // rnn head: gated state carried across block positions
    const bool is_rnn = model.dspark_joint_proj != nullptr;
    GGML_ASSERT(!is_rnn || hidden != nullptr);

    ggml_tensor * base = res->t_logits; // [n_vocab, n_tokens]
    const int64_t n_vocab = base->ne[0];
    const int64_t n_tok   = base->ne[1];

    const auto it = model.gguf_kv.find("dflash.block_size");
    GGML_ASSERT(it != model.gguf_kv.end() && "DSpark draft requires 'dflash.block_size' in GGUF metadata");
    const int64_t block_size = std::stoi(it->second);
    GGML_ASSERT(block_size > 0);

    // bonus anchor (SpecForge exports): slot 0 is a bonus token, not a prediction slot
    const auto it_anchor          = model.gguf_kv.find("dflash.sample_from_anchor");
    const bool sample_from_anchor = it_anchor == model.gguf_kv.end() || it_anchor->second == "true";
    const int64_t i_draft_beg    = sample_from_anchor ? 0 : 1;

    const int64_t n_blocks = g.ubatch.n_seqs_unq;
    GGML_ASSERT(n_blocks > 0 && n_tok % n_blocks == 0 && "DSpark markov head requires equal-size blocks");
    // runtime tokens per block in this ubatch (anchor + drafted positions), bounded by training block_size
    const int64_t block_drafts = n_tok / n_blocks;
    if (block_drafts > block_size) {
        return;
    }

    // anchor (committed last) token of every block: token 0 of each block, i.e. a strided view
    const size_t token_stride = (size_t) block_drafts * tokens->nb[0];
    const size_t base_stride = (size_t) block_drafts * base->nb[1];

    ggml_tensor * prev = ggml_view_2d(ctx0, tokens, 1, n_blocks, token_stride, 0);
    prev = ggml_cont_1d(ctx0, prev, n_blocks);

    ggml_tensor * cat      = nullptr;
    ggml_tensor * cat_conf = nullptr;

    if (!sample_from_anchor) {
        // bonus anchor slot: pass the logits through unbiased, pad the (unread) confidence column
        cat = ggml_cont(ctx0, ggml_view_2d(ctx0, base, n_vocab, n_blocks, base_stride, 0));
        if (has_conf) {
            cat_conf = ggml_sigmoid(ctx0, ggml_view_2d(ctx0, base, 1, n_blocks, base_stride, 0));
        }
    }

    ggml_tensor * state = nullptr; // [R, n_blocks]

    // TODO: the in-graph chain is greedy (argmax); sampling params affect only the final
    //       token pick, not the Markov conditioning path
    for (int64_t i = i_draft_beg; i < block_drafts; ++i) {
        ggml_tensor * w1_prev = ggml_get_rows(ctx0, w1, prev); // [R, n_blocks]
        ggml_tensor * markov  = w1_prev;

        if (is_rnn) {
            const int64_t rank = w1_prev->ne[0];
            if (state == nullptr) {
                state = ggml_fill(ctx0, ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, rank, n_blocks), 0.0f);
            }

            ggml_tensor * hidden_i = ggml_view_2d(ctx0, hidden, hidden->ne[0], n_blocks,
                                                  (size_t) block_drafts * hidden->nb[1], i*hidden->nb[1]);
            ggml_tensor * joint = ggml_concat(ctx0, ggml_concat(ctx0, state, w1_prev, 0), ggml_cont(ctx0, hidden_i), 0);
            joint = ggml_add(ctx0, ggml_mul_mat(ctx0, model.dspark_joint_proj, joint), model.dspark_joint_proj_b); // [3R, n_blocks]

            const auto chunk = [&](int64_t k) {
                return ggml_cont(ctx0, ggml_view_2d(ctx0, joint, rank, n_blocks, joint->nb[1], k*rank*ggml_element_size(joint)));
            };
            ggml_tensor * gate = ggml_sigmoid(ctx0, chunk(0));
            ggml_tensor * cand = ggml_tanh(ctx0, chunk(1));

            // state = gate * state + (1 - gate) * cand
            state  = ggml_add(ctx0, cand, ggml_mul(ctx0, gate, ggml_sub(ctx0, state, cand)));
            markov = ggml_tanh(ctx0, chunk(2));
        }

        ggml_tensor * bias = g.build_lora_mm(w2, markov, model.dspark_markov_w2_s); // [n_vocab_draft, n_blocks]
        if (model.d2t) {
            // reduced draft vocab: scatter the bias to the target rows (base is -inf on the others)
            const int64_t n_draft_vocab = bias->ne[0];
            ggml_tensor * full = ggml_fill(ctx0, ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, 1, n_vocab, n_blocks), 0.0f);
            bias = ggml_set_rows(ctx0, full,
                    ggml_reshape_3d(ctx0, bias,      1,             n_draft_vocab, n_blocks),
                    ggml_reshape_3d(ctx0, model.d2t, n_draft_vocab, 1,             1));
            bias = ggml_reshape_2d(ctx0, bias, n_vocab, n_blocks);
        }

        // position i of every block: strided view [n_vocab, n_blocks]
        ggml_tensor * base_i = ggml_view_2d(ctx0, base, n_vocab, n_blocks, base_stride, i*base->nb[1]);
        ggml_tensor * col    = ggml_add(ctx0, base_i, bias);

        cat = cat ? ggml_concat(ctx0, cat, col, 1) : col;

        if (has_conf) {
            // confidence head input: predicts per-position acceptance
            ggml_tensor * conf_inp   = res->t_embd; // [n_embd, n_tok]
            // conf(i) = sigmoid(conf_proj . [conf_inp(i); markov_w1[prev(i)]] + b)  -- [1, n_blocks]
            ggml_tensor * conf_inp_i = ggml_view_2d(ctx0, conf_inp, conf_inp->ne[0], n_blocks,
                                                    (size_t) block_drafts * conf_inp->nb[1], i*conf_inp->nb[1]);
            ggml_tensor * feat = ggml_concat(ctx0, ggml_cont(ctx0, conf_inp_i), markov, 0);
            ggml_tensor * conf = ggml_mul_mat(ctx0, model.dspark_conf_proj, feat);
            if (model.dspark_conf_proj_b) {
                conf = ggml_add(ctx0, conf, model.dspark_conf_proj_b);
            }
            conf = ggml_sigmoid(ctx0, conf);

            cat_conf = cat_conf ? ggml_concat(ctx0, cat_conf, conf, 1) : conf;
        }

        if (i + 1 < block_drafts) {
            prev = ggml_argmax(ctx0, col);
        }
    }

    // cat is position-major; restore ubatch block-major order
    ggml_tensor * out = ggml_reshape_3d(ctx0, cat, n_vocab, n_blocks, block_drafts);
    out = ggml_cont(ctx0, ggml_permute(ctx0, out, 0, 2, 1, 3)); // [n_vocab, block_drafts, n_blocks]
    out = ggml_reshape_2d(ctx0, out, n_vocab, n_tok);

    if (has_conf) {
        ggml_tensor * conf = ggml_reshape_3d(ctx0, cat_conf, 1, n_blocks, block_drafts);
        conf = ggml_cont(ctx0, ggml_permute(ctx0, conf, 0, 2, 1, 3));
        conf = ggml_reshape_2d(ctx0, conf, 1, n_tok);

        // note: broadcast the [1, n_tok] confidences to n_embd-wide rows to be able to reuse `llama_get_embeddings_nextn`
        conf = ggml_repeat(ctx0, conf, res->t_embd);
        res->t_h_nextn = conf;
        ggml_build_forward_expand(g.gf, conf);
    }

    res->t_logits = out;
    ggml_build_forward_expand(g.gf, out);
}

static ggml_tensor * build_dflash2_conv(
        llm_graph_context & g,
        ggml_tensor * hidden,
        ggml_tensor * dynamic,
        ggml_tensor * base,
        int side) {
    const auto & hparams = g.hparams;
    const int64_t hidden_size = hidden->ne[0];
    const int64_t n_tokens    = hidden->ne[1];
    const int64_t n_blocks    = g.ubatch.n_seqs_unq;
    const int64_t kernel_size = hparams.dflash_conv_kernel_size;
    const int64_t group_size  = hparams.dflash_conv_group_size;
    const int64_t n_groups    = hidden_size / group_size;

    GGML_ASSERT(n_blocks > 0 && n_tokens % n_blocks == 0);
    GGML_ASSERT(dynamic && base && side >= 0 && side < 2);

    const int64_t block_size = n_tokens / n_blocks;
    ggml_context * ctx0 = g.ctx0;
    // ggml_cont copies even when the tensor is already contiguous
    if (!ggml_is_contiguous(hidden) || hidden->ne[1] != n_tokens) {
        hidden = ggml_cont_2d(ctx0, hidden, hidden_size, n_tokens);
    }
    if (!ggml_is_contiguous(dynamic) || dynamic->ne[1] != n_tokens) {
        dynamic = ggml_cont_2d(ctx0, dynamic, dynamic->ne[0], n_tokens);
    }

    if (base->type != GGML_TYPE_F32) {
        base = ggml_cast(ctx0, base, GGML_TYPE_F32);
    }

    static const bool fused_conv = [] {
        const char * e = std::getenv("LLAMA_DFLASH2_FUSED_CONV");
        return e == nullptr || std::atoi(e) != 0;
    }();
    if (fused_conv && hidden->type == GGML_TYPE_F32 && dynamic->type == GGML_TYPE_F32 && base->type == GGML_TYPE_F32 && ggml_is_contiguous(base)) {
        return ggml_dflash2_conv(ctx0, hidden, dynamic, base,
                (int32_t) n_blocks, (int32_t) kernel_size, (int32_t) group_size, (int32_t) side);
    }
    ggml_tensor * blocks = ggml_reshape_3d(ctx0, hidden, hidden_size, block_size, n_blocks);
    ggml_tensor * coeffs = ggml_reshape_4d(ctx0, dynamic, n_groups, kernel_size, 2, n_tokens);
    ggml_tensor * coeffs_side = ggml_view_3d(ctx0, coeffs, n_groups, kernel_size, n_tokens,
            coeffs->nb[1], coeffs->nb[3], side * coeffs->nb[2]);

    ggml_tensor * coeff_all = ggml_cont(ctx0, coeffs_side);
    coeff_all = ggml_reshape_4d(ctx0, coeff_all, 1, n_groups, kernel_size, n_tokens);
    coeff_all = ggml_repeat_4d(ctx0, coeff_all, group_size, n_groups, kernel_size, n_tokens);

    ggml_tensor * base_side = ggml_reshape_4d(ctx0,
            ggml_view_1d(ctx0, base, hidden_size * kernel_size, side * base->nb[2]),
            group_size, n_groups, kernel_size, 1);

    ggml_tensor * weight_all = ggml_add(ctx0, coeff_all, base_side);

    // taps at or past block_size only read the left padding and add nothing
    const int64_t n_taps = std::min(kernel_size, block_size);

    ggml_tensor * result = nullptr;
    for (int64_t tap = 0; tap < n_taps; ++tap) {
        ggml_tensor * values = blocks;
        if (tap > 0) {
            ggml_tensor * previous = ggml_view_3d(ctx0, blocks, hidden_size, block_size - tap, n_blocks,
                    blocks->nb[1], blocks->nb[2], 0);
            values = ggml_pad_ext(ctx0, previous, 0, 0, tap, 0, 0, 0, 0, 0);
        }
        values = ggml_reshape_2d(ctx0, values, hidden_size, n_tokens);

        ggml_tensor * weight = ggml_reshape_2d(ctx0,
                ggml_cont(ctx0, ggml_view_4d(ctx0, weight_all, group_size, n_groups, 1, n_tokens,
                        weight_all->nb[1], weight_all->nb[2], weight_all->nb[3], tap * weight_all->nb[2])),
                hidden_size, n_tokens);

        ggml_tensor * term = ggml_mul(ctx0, weight, values);
        result = result ? ggml_add(ctx0, result, term) : term;
    }
    return result;
}

// DFlash2 selector: top-k candidates per block position plus the pairwise
// transition scores, packed into the nextn output slot for the CPU-side walk.
// When lattice_only is true, res->t_embd / res->t_logits hold only block rows 1..block-1
// (row 0 is the anchor, which has zero output in the packed lattice and needs no head/top-k pass).
static void build_dflash2_selector(
        llm_graph_context & g,
        const llama_model & model,
        ggml_tensor * tokens,
        ggml_tensor * short_ids = nullptr,
        bool lattice_only = false) {
    ggml_context * ctx0 = g.ctx0;
    auto         & res  = g.res;

    const auto & hparams = g.hparams;
    const int64_t n_tokens = g.n_tokens;
    const int64_t n_embd   = g.n_embd;

    const int64_t top_k    = hparams.dflash_selector_top_k;
    const int64_t rank     = hparams.dflash_selector_rank;
    const int64_t n_blocks = g.ubatch.n_seqs_unq;
    GGML_ASSERT(n_blocks > 0 && n_tokens % n_blocks == 0);
    if (!tokens) {
        return;
    }

    const int64_t tokens_per_block = n_tokens / n_blocks;
    const int64_t block_size       = std::min<int64_t>(tokens_per_block, hparams.dflash_block_size);
    const int64_t expect_n_pos     = g.cparams.dspark_walk > 0
            ? std::min<int64_t>(tokens_per_block - 1, g.cparams.dspark_walk)
            : (tokens_per_block - 1);
    const int64_t n_score_rows     = lattice_only ? expect_n_pos : tokens_per_block;
    const int64_t score_block_size = lattice_only
            ? (n_score_rows + 1)
            : (g.cparams.dspark_walk > 0 ? std::min<int64_t>(block_size, (int64_t) g.cparams.dspark_walk + 1) : block_size);
    const int64_t score_tokens     = n_score_rows * n_blocks;
    const int64_t row_off          = lattice_only ? 1 : 0;
    GGML_ASSERT(!lattice_only || (tokens_per_block >= 2 && tokens_per_block <= hparams.dflash_block_size &&
            n_score_rows >= 1 && n_score_rows <= tokens_per_block - 1));
    GGML_ASSERT(res->t_logits->ne[1] == score_tokens);
    GGML_ASSERT(res->t_embd->ne[1]   == score_tokens);
    const int64_t row_used         = top_k + top_k * top_k;

    // Expand the selector gate projection and Stage A top-k + unary gather cleanly before
    // building Stage B's selector pack graph so GPU fusion matches Stage A & Stage B contiguously.
    ggml_tensor * gate        = g.build_lora_mm(model.dflash_selector_hidden, res->t_embd);
    ggml_build_forward_expand(g.gf, gate);

    ggml_tensor * candidates  = ggml_top_k(ctx0, res->t_logits, top_k);
    ggml_tensor * logits_rows = ggml_reshape_3d(ctx0, res->t_logits, 1, res->t_logits->ne[0], score_tokens);
    ggml_tensor * unary       = ggml_reshape_2d(ctx0,
            ggml_get_rows(ctx0, logits_rows, candidates), top_k, score_tokens);
    if (short_ids != nullptr && short_ids->ne[1] > 1) {
        // one id list per row [n_ids, score_tokens]
        GGML_ASSERT(short_ids->type == GGML_TYPE_I32 && short_ids->ne[0] == res->t_logits->ne[0] && short_ids->ne[1] == score_tokens);
        ggml_tensor * id_rows = ggml_reshape_3d(ctx0, short_ids, 1, short_ids->ne[0], score_tokens);
        candidates = ggml_reshape_2d(ctx0, ggml_get_rows(ctx0, id_rows, candidates), top_k, score_tokens);
    } else if (short_ids != nullptr) {
        GGML_ASSERT(short_ids->type == GGML_TYPE_I32 && short_ids->ne[0] == res->t_logits->ne[0]);
        if (!ggml_is_contiguous(candidates)) {
            candidates = ggml_cont(ctx0, candidates);
        }
        ggml_tensor * flat_cand = ggml_reshape_1d(ctx0, candidates, top_k * score_tokens);
        ggml_tensor * ids_2d    = ggml_reshape_2d(ctx0, short_ids, 1, short_ids->ne[0]);
        candidates = ggml_reshape_2d(ctx0, ggml_get_rows(ctx0, ids_2d, flat_cand), top_k, score_tokens);
    }
    ggml_build_forward_expand(g.gf, unary);
    ggml_build_forward_expand(g.gf, candidates);

    // Everything below indexes [.., n_score_rows, n_blocks]: the block
    // position varies fastest, sequences are the outer dimension.
    ggml_tensor * cand_blk  = ggml_reshape_3d(ctx0, candidates, top_k, n_score_rows, n_blocks);
    ggml_tensor * unary_blk = ggml_reshape_3d(ctx0, unary,      top_k, n_score_rows, n_blocks);
    ggml_tensor * gate_blk  = ggml_reshape_3d(ctx0, gate,       rank,  n_score_rows, n_blocks);

    // a position's score reads only the candidate sets at pos-1 and pos, so a run
    // of positions has no internal dependency and scores in one batched matmul
    auto score_run = [&](int64_t beg_pos, int64_t n_pos, ggml_tensor * pred_ids) {
        ggml_tensor * cand_run = ggml_cont(ctx0, ggml_view_3d(ctx0, cand_blk, top_k, n_pos, n_blocks,
                    cand_blk->nb[1], cand_blk->nb[2], beg_pos * cand_blk->nb[1]));
        ggml_tensor * unary_run = ggml_cont(ctx0, ggml_view_3d(ctx0, unary_blk, top_k, n_pos, n_blocks,
                    unary_blk->nb[1], unary_blk->nb[2], beg_pos * unary_blk->nb[1]));
        ggml_tensor * gate_run = ggml_cont(ctx0, ggml_view_3d(ctx0, gate_blk, rank, n_pos, n_blocks,
                    gate_blk->nb[1], gate_blk->nb[2], beg_pos * gate_blk->nb[1]));

        const int64_t n_pred = pred_ids->ne[0] / (n_pos * n_blocks);

        ggml_tensor * successor = ggml_reshape_4d(ctx0,
                ggml_get_rows(ctx0, model.dflash_selector_next, ggml_reshape_1d(ctx0, cand_run, top_k * n_pos * n_blocks)),
                rank, top_k, n_pos, n_blocks);
        ggml_tensor * predecessor = ggml_reshape_4d(ctx0,
                ggml_get_rows(ctx0, model.dflash_selector_prev, pred_ids),
                rank, n_pred, n_pos, n_blocks);

        ggml_tensor * gate_bcast = ggml_reshape_4d(ctx0, gate_run, rank, 1, n_pos, n_blocks);
        ggml_tensor * cond  = ggml_mul(ctx0, predecessor, ggml_repeat(ctx0, gate_bcast, predecessor));
        ggml_tensor * score = ggml_mul_mat(ctx0, successor, cond);
        if (n_pred == 1) {
            score = ggml_repeat_4d(ctx0, score, top_k, top_k, n_pos, n_blocks);
        }
        ggml_tensor * unary_bcast = ggml_reshape_4d(ctx0, unary_run, top_k, 1, n_pos, n_blocks);
        score = ggml_add(ctx0, score, ggml_repeat(ctx0, unary_bcast, score));

        ggml_tensor * row = ggml_concat(ctx0,
                ggml_cast(ctx0, cand_run, GGML_TYPE_F32),
                ggml_reshape_3d(ctx0, score, top_k * top_k, n_pos, n_blocks), 0);
        return ggml_pad(ctx0, row, n_embd - row_used, 0, 0, 0);
    };

    ggml_tensor * packed = ggml_fill(ctx0,
            ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, n_embd, 1, n_blocks), 0.0f);

    if (score_block_size > 1) {
        // Position 1 alone: its predecessor is the anchor token, one id per
        // sequence rather than a candidate set.
        ggml_tensor * anchor_ids = ggml_cont_1d(ctx0,
                ggml_view_2d(ctx0, tokens, 1, n_blocks, tokens_per_block * tokens->nb[0], 0), n_blocks);
        packed = ggml_concat(ctx0, packed, score_run(1 - row_off, 1, anchor_ids), 1);
    }
    if (score_block_size > 2) {
        ggml_tensor * prev_ids = ggml_reshape_1d(ctx0,
                ggml_cont(ctx0, ggml_view_3d(ctx0, cand_blk, top_k, score_block_size - 2, n_blocks,
                        cand_blk->nb[1], cand_blk->nb[2], (1 - row_off) * cand_blk->nb[1])),
                top_k * (score_block_size - 2) * n_blocks);
        packed = ggml_concat(ctx0, packed, score_run(2 - row_off, score_block_size - 2, prev_ids), 1);
    }
    if (score_block_size < block_size) {
        // Keep t_h_nextn sized to [n_embd, block_size * n_blocks] for unmasked nextn extraction
        // while skipping selector (and in lattice-only mode, LM-head) compute on unscored trailing positions.
        packed = ggml_pad_ext(ctx0, packed, 0, 0, 0, block_size - score_block_size, 0, 0, 0, 0);
    }

    packed = ggml_reshape_2d(ctx0, packed, n_embd, block_size * n_blocks);
    g.cb(packed, "dflash2_lattice", -1);
    res->t_h_nextn = packed;
    ggml_build_forward_expand(g.gf, packed);
}

// Low-rank screen of the full head (llama_context::init_draft_head_pca): every vocabulary row is scored in the basis, the
// best `pick` rows of each position are scored again with the head itself. Returns the logits [pick, n] of ids [pick, n].
static ggml_tensor * build_draft_head_pca(llm_graph_context & g, ggml_tensor * output, ggml_tensor * output_s, ggml_tensor * cur, ggml_tensor ** ids) {
    ggml_context * ctx0 = g.ctx0;

    const auto  & pca  = g.draft_head_pca;
    const int64_t n    = cur->ne[1];
    const int64_t pick = pca.pick;

    ggml_tensor * low   = ggml_mul_mat(ctx0, pca.basis, cur);
    ggml_tensor * score = ggml_mul_mat(ctx0, pca.screen, low);
    g.cb(score, "draft_head_pca_score", -1);

    ggml_tensor * cand = ggml_top_k(ctx0, score, (int) pick);
    cand->op_params[1] = 1; // CUDA: histogram select instead of a full sort of the row, other backends ignore it
    g.cb(cand, "draft_head_pca_cand", -1);

    // each vocabulary row is a one-row expert of the existing head; 8 rows is what the CUDA indexed kernels take at once
    ggml_tensor * rows   = ggml_reshape_3d(ctx0, output, output->ne[0], 1, output->ne[1]);
    ggml_tensor * logits = nullptr;
    for (int64_t i = 0; i < n; i += 8) {
        const int64_t m = std::min<int64_t>(8, n - i);
        ggml_tensor * x_i   = ggml_view_3d(ctx0, cur, cur->ne[0], 1, m, cur->nb[1], cur->nb[1], i*cur->nb[1]);
        ggml_tensor * ids_i = ggml_view_2d(ctx0, cand, pick, m, cand->nb[1], i*cand->nb[1]);
        ggml_tensor * l_i   = ggml_reshape_2d(ctx0, ggml_mul_mat_id(ctx0, rows, x_i, ids_i), pick, m);
        logits = logits ? ggml_concat(ctx0, logits, l_i, 1) : l_i;
    }
    if (output_s) {
        logits = ggml_mul(ctx0, logits, output_s);
    }
    *ids = cand;
    return logits;
}

static void build_lilicorr_scores(llm_graph_context & g, const llama_model & model,
        ggml_tensor * tok_embd, ggml_tensor * anchors) {
    ggml_context * ctx0 = g.ctx0;
    auto         & res  = g.res;

    const auto & hparams = g.hparams;
    const int64_t n_tokens = g.n_tokens;
    const int64_t n_embd   = g.n_embd;

    const int64_t hidden   = hparams.lilicorr_hidden_size;
    const int64_t top_k    = hparams.lilicorr_candidate_topk;
    const int64_t heads    = hparams.lilicorr_num_heads;
    const int64_t n_blocks = g.ubatch.n_seqs_unq;
    GGML_ASSERT(n_blocks > 0 && n_tokens % n_blocks == 0);
    GGML_ASSERT(res->t_logits->ne[1] == n_tokens);
    GGML_ASSERT(anchors && tok_embd);

    const int64_t tokens_per_block = n_tokens / n_blocks;
    const int64_t block_size = hparams.dflash_block_size;
    const int64_t row_used   = top_k + top_k * top_k;
    const int64_t slots  = block_size - 1;
    const int64_t nodes  = slots * top_k;
    const int64_t factor_dim = model.lilicorr_out_head->ne[1];
    GGML_ASSERT(tokens_per_block == block_size);

    ggml_tensor * candidates = ggml_top_k(ctx0, res->t_logits, top_k);
    ggml_tensor * logits_rows = ggml_reshape_3d(ctx0, res->t_logits, 1, res->t_logits->ne[0], n_tokens);
    ggml_tensor * candidate_logits = ggml_reshape_2d(ctx0,
            ggml_get_rows(ctx0, logits_rows, candidates), top_k, n_tokens);
    // Rank features and embeddings require candidates in descending logit order.
    ggml_tensor * order = ggml_argsort(ctx0, candidate_logits, GGML_SORT_ORDER_DESC);
    ggml_tensor * candidate_rows = ggml_reshape_3d(ctx0, candidates, 1, top_k, n_tokens);
    candidates = ggml_reshape_2d(ctx0, ggml_get_rows(ctx0, candidate_rows, order), top_k, n_tokens);
    ggml_tensor * prob_rows   = ggml_reshape_3d(ctx0, ggml_soft_max(ctx0, res->t_logits), 1, res->t_logits->ne[0], n_tokens);
    ggml_tensor * probs       = ggml_reshape_2d(ctx0,
            ggml_get_rows(ctx0, prob_rows, candidates), top_k, n_tokens);

    ggml_tensor * cand_run  = ggml_reshape_3d(ctx0, candidates, top_k, n_tokens / n_blocks, n_blocks);
    ggml_tensor * probs_run = ggml_reshape_3d(ctx0, probs,      top_k, n_tokens / n_blocks, n_blocks);
    cand_run = ggml_cont(ctx0, ggml_view_3d(ctx0, cand_run, top_k, slots, n_blocks,
            cand_run->nb[1], cand_run->nb[2], cand_run->nb[1]));
    probs_run = ggml_cont(ctx0, ggml_view_3d(ctx0, probs_run, top_k, slots, n_blocks,
            probs_run->nb[1], probs_run->nb[2], probs_run->nb[1]));

    ggml_tensor * lp = ggml_log(ctx0, probs_run);
    ggml_tensor * lp_blk = ggml_reshape_3d(ctx0, lp, top_k, slots, n_blocks);
    ggml_tensor * top_lp = ggml_view_3d(ctx0, lp_blk, 1, slots, n_blocks,
            lp_blk->nb[1], lp_blk->nb[2], 0);
    ggml_tensor * relative = ggml_sub(ctx0, lp_blk, top_lp);
    ggml_tensor * feature = ggml_reshape_4d(ctx0, lp_blk, 1, top_k, slots, n_blocks);

    ggml_tensor * rank = ggml_arange(ctx0, 0, top_k, 1);
    rank = ggml_repeat(ctx0, ggml_reshape_3d(ctx0, rank, top_k, 1, 1), lp_blk);
    ggml_tensor * first = ggml_scale_bias(ctx0, ggml_step(ctx0, rank), -1.0f, 1.0f);

    for (ggml_tensor * item : { probs_run, relative,
            ggml_scale(ctx0, rank, top_k == 1 ? 0.0f : 1.0f / (top_k - 1)), first }) {
        feature = ggml_concat(ctx0, feature, ggml_reshape_4d(ctx0, item, 1, top_k, slots, n_blocks), 0);
    }
    feature = ggml_reshape_2d(ctx0, feature, 5, nodes * n_blocks);

    ggml_tensor * embeds = ggml_get_rows(ctx0, tok_embd, ggml_reshape_1d(ctx0, cand_run, nodes * n_blocks));
    ggml_tensor * token_states = n_embd == hidden ? embeds : ggml_add(ctx0, g.build_lora_mm(model.lilicorr_token_proj, embeds, model.lilicorr_token_proj_s), model.lilicorr_token_proj_b);

    ggml_tensor * pass_blk = ggml_reshape_3d(ctx0, res->t_embd, n_embd, block_size, n_blocks);
    ggml_tensor * passes = ggml_reshape_2d(ctx0, ggml_cont(ctx0, ggml_view_3d(ctx0, pass_blk, n_embd, slots, n_blocks,
                pass_blk->nb[1], pass_blk->nb[2], pass_blk->nb[1])),
            n_embd, slots * n_blocks);

    ggml_tensor * pass_states = ggml_add(ctx0, g.build_lora_mm(model.lilicorr_pass_hidden_proj, passes, model.lilicorr_pass_hidden_proj_s), model.lilicorr_pass_hidden_proj_b);

    pass_states = ggml_reshape_4d(ctx0, pass_states, hidden, 1, slots, n_blocks);
    pass_states = ggml_reshape_2d(ctx0, ggml_repeat_4d(ctx0, pass_states, hidden, top_k, slots, n_blocks), hidden, nodes * n_blocks);

    ggml_tensor * feature_states = ggml_norm(ctx0, feature, 1.0e-5f);
    feature_states = ggml_add(ctx0, ggml_mul(ctx0, feature_states, model.lilicorr_feature_norm), model.lilicorr_feature_norm_b);
    feature_states = ggml_silu(ctx0, ggml_add(ctx0, g.build_lora_mm(model.lilicorr_feature_mlp_1, feature_states), model.lilicorr_feature_mlp_1_b));
    feature_states = ggml_add(ctx0, g.build_lora_mm(model.lilicorr_feature_mlp_3, feature_states), model.lilicorr_feature_mlp_3_b);

    ggml_tensor * slot = ggml_reshape_4d(ctx0, model.lilicorr_slot_embedding, hidden, 1, slots, 1);
    ggml_tensor * rank_embd = ggml_reshape_4d(ctx0, model.lilicorr_rank_embedding, hidden, top_k, 1, 1);
    ggml_tensor * pos = ggml_add(ctx0, ggml_repeat_4d(ctx0, slot, hidden, top_k, slots, n_blocks), ggml_repeat_4d(ctx0, rank_embd, hidden, top_k, slots, n_blocks));
    pos = ggml_reshape_2d(ctx0, pos, hidden, nodes * n_blocks);

    ggml_tensor * x = ggml_add(ctx0, ggml_add(ctx0, token_states, pass_states), feature_states);
    x = ggml_add(ctx0, x, pos);
    ggml_tensor * anchor_blk = ggml_reshape_3d(ctx0, anchors, n_embd, block_size, n_blocks);
    ggml_tensor * anchor = ggml_reshape_2d(ctx0,
            ggml_cont(ctx0, ggml_view_3d(ctx0, anchor_blk, n_embd, 1, n_blocks,
                    anchor_blk->nb[1], anchor_blk->nb[2], 0)), n_embd, n_blocks);
    ggml_tensor * anchor_state = ggml_add(ctx0, g.build_lora_mm(model.lilicorr_context_proj, anchor, model.lilicorr_context_proj_s), model.lilicorr_context_proj_b);

    const int64_t head_dim = hidden / heads;
    for (uint32_t layer = 0; layer < hparams.lilicorr_layers; ++layer) {
        const auto & weights = model.layers[layer];
        ggml_tensor * attn_input = ggml_mul(ctx0, ggml_rms_norm(ctx0, x, hparams.f_norm_rms_eps), weights.lilicorr_attn_norm);
        ggml_tensor * qkv = ggml_add(ctx0, g.build_lora_mm(weights.lilicorr_attn_in_proj, attn_input), weights.lilicorr_attn_in_proj_b);
        qkv = ggml_reshape_3d(ctx0, qkv, 3 * hidden, nodes, n_blocks);
        ggml_tensor * q = ggml_cont(ctx0, ggml_view_4d(ctx0, qkv, head_dim, nodes, heads, n_blocks,
                qkv->nb[1], head_dim * qkv->nb[0], qkv->nb[2], 0));
        ggml_tensor * k = ggml_cont(ctx0, ggml_view_4d(ctx0, qkv, head_dim, nodes, heads, n_blocks,
                qkv->nb[1], head_dim * qkv->nb[0], qkv->nb[2], hidden * qkv->nb[0]));
        ggml_tensor * v = ggml_view_4d(ctx0, qkv, head_dim, nodes, heads, n_blocks,
                qkv->nb[1], head_dim * qkv->nb[0], qkv->nb[2], 2 * hidden * qkv->nb[0]);
        ggml_tensor * attn = ggml_soft_max_ext(ctx0, ggml_mul_mat(ctx0, k, q), model.lilicorr_attention_bias,
                1.0f / std::sqrt(static_cast<float>(head_dim)), 0.0f);
        ggml_tensor * joined = ggml_out_prod(ctx0, v, ggml_transpose(ctx0, attn));
        joined = ggml_permute(ctx0, joined, 0, 2, 1, 3);
        ggml_tensor * attn_output = ggml_cont_2d(ctx0, joined, hidden, nodes * n_blocks);
        attn_output = ggml_add(ctx0, g.build_lora_mm(weights.lilicorr_attn_out_proj, attn_output, weights.lilicorr_attn_out_proj_s), weights.lilicorr_attn_out_proj_b);
        x = ggml_add(ctx0, x, attn_output);
        ggml_tensor * mlp = ggml_mul(ctx0, ggml_rms_norm(ctx0, x, hparams.f_norm_rms_eps), weights.lilicorr_mlp_norm);
        mlp = ggml_silu(ctx0, ggml_add(ctx0, g.build_lora_mm(weights.lilicorr_mlp_0, mlp, weights.lilicorr_mlp_0_s), weights.lilicorr_mlp_0_b));
        mlp = ggml_add(ctx0, g.build_lora_mm(weights.lilicorr_mlp_2, mlp, weights.lilicorr_mlp_2_s), weights.lilicorr_mlp_2_b);
        x = ggml_add(ctx0, x, mlp);
    }

    x = ggml_mul(ctx0, ggml_rms_norm(ctx0, x, hparams.f_norm_rms_eps), model.lilicorr_output_norm);
    anchor_state = ggml_mul(ctx0, ggml_rms_norm(ctx0, anchor_state, hparams.f_norm_rms_eps), model.lilicorr_anchor_norm);
    ggml_tensor * anchor_nodes = ggml_reshape_3d(ctx0, anchor_state, hidden, 1, n_blocks);
    anchor_nodes = ggml_reshape_2d(ctx0, ggml_repeat_4d(ctx0, anchor_nodes, hidden, nodes, n_blocks, 1), hidden, nodes * n_blocks);
    ggml_tensor * factor_in = ggml_concat(ctx0, x, anchor_nodes, 0);
    factor_in = ggml_concat(ctx0, factor_in, ggml_mul(ctx0, x, anchor_nodes), 0);
    ggml_tensor * factors = ggml_add(ctx0, g.build_lora_mm(model.lilicorr_factor_input_proj, factor_in), model.lilicorr_factor_input_proj_b);
    factors = ggml_silu(ctx0, factors);

    ggml_tensor * out = ggml_add(ctx0, g.build_lora_mm(model.lilicorr_out_head, factors), model.lilicorr_out_head_b);
    out = ggml_reshape_4d(ctx0, ggml_l2_norm(ctx0, out, hparams.lilicorr_vector_eps), factor_dim, top_k, slots, n_blocks);

    ggml_tensor * in = ggml_add(ctx0, g.build_lora_mm(model.lilicorr_in_head, factors), model.lilicorr_in_head_b);
    in = ggml_reshape_4d(ctx0, ggml_l2_norm(ctx0, in, hparams.lilicorr_vector_eps), factor_dim, top_k, slots, n_blocks);

    ggml_tensor * anchor_out = ggml_add(ctx0, g.build_lora_mm(model.lilicorr_anchor_out_head, anchor_state), model.lilicorr_anchor_out_head_b);
    anchor_out = ggml_l2_norm(ctx0, anchor_out, hparams.lilicorr_vector_eps);
    anchor_out = ggml_reshape_3d(ctx0, anchor_out, factor_dim, 1, n_blocks);

    ggml_tensor * first_in = ggml_cont(ctx0, ggml_view_4d(ctx0, in, factor_dim, top_k, 1, n_blocks,
            in->nb[1], in->nb[2], in->nb[3], 0));
    ggml_tensor * first_score = ggml_scale(ctx0,
            ggml_mul_mat(ctx0, first_in, ggml_reshape_4d(ctx0, anchor_out, factor_dim, 1, 1, n_blocks)),
            hparams.lilicorr_logit_scale);
    ggml_tensor * scores = ggml_pad(ctx0,
            ggml_reshape_3d(ctx0, first_score, top_k, 1, n_blocks), top_k * top_k - top_k, 0, 0, 0);
    if (slots > 1) {
        ggml_tensor * next = ggml_cont(ctx0, ggml_view_4d(ctx0, in, factor_dim, top_k, slots - 1, n_blocks,
                in->nb[1], in->nb[2], in->nb[3], in->nb[2]));
        ggml_tensor * previous = ggml_cont(ctx0, ggml_view_4d(ctx0, out, factor_dim, top_k, slots - 1, n_blocks,
                out->nb[1], out->nb[2], out->nb[3], 0));
        ggml_tensor * score = ggml_scale(ctx0, ggml_mul_mat(ctx0, next, previous), hparams.lilicorr_logit_scale);
        scores = ggml_concat(ctx0, scores,
                ggml_reshape_3d(ctx0, score, top_k * top_k, slots - 1, n_blocks), 1);
    }

    ggml_tensor * row = ggml_concat(ctx0, ggml_cast(ctx0, ggml_reshape_3d(ctx0, cand_run, top_k, slots, n_blocks),
            GGML_TYPE_F32), scores, 0);
    ggml_tensor * packed = ggml_pad_ext(ctx0, row, 0, n_embd - row_used, 1, 0, 0, 0, 0, 0);
    packed = ggml_reshape_2d(ctx0, packed, n_embd, n_tokens);
    g.cb(packed, "lilicorr_lattice", -1);
    res->t_h_nextn = packed;
    ggml_build_forward_expand(g.gf, packed);
}

// DSpine pre-write state of the last layer, read again by the lattice
struct dspine_stash {
    ggml_tensor * raw = nullptr; // [n_embd, n_tokens] (or [n_embd, n_pos, n_blocks] when pos_only)
    ggml_tensor * rms = nullptr; // [1, n_tokens] (or [1, n_pos, n_blocks] when pos_only)
    ggml_tensor * q   = nullptr; // [rank, n_tokens] (or [rank, n_pos, n_blocks] when pos_only)
    bool pos_only     = false;
};

// anchor (token 0) of every block
static ggml_tensor * dspine_anchor_ids(llm_graph_context & g, ggml_tensor * tokens, int64_t block, int64_t n_blocks) {
    return ggml_cont_1d(g.ctx0, ggml_view_2d(g.ctx0, tokens, 1, n_blocks, block * tokens->nb[0], 0), n_blocks);
}

static bool llama_dspine_fast_enabled() {
    static const bool enabled = []() {
        const char * e = std::getenv("LLAMA_DSPINE_FAST");
        if (e == nullptr || *e == '\0') {
            return false;
        }
        if (std::strcmp(e, "1") == 0) {
            return true;
        }
        if (std::strcmp(e, "0") == 0) {
            return false;
        }
        LLAMA_LOG_WARN("LLAMA_DSPINE_FAST: invalid value \"%s\" (expected 0 or 1); using 0\n", e);
        return false;
    }();
    return enabled;
}

// slice rows [beg, beg + len) of every block from a contiguous [ne0, block, n_blocks] tensor
static ggml_tensor * dspine_slice_block_rows(ggml_context * ctx0, ggml_tensor * t3, int64_t beg, int64_t len, int64_t n_blocks) {
    if (n_blocks == 1) {
        ggml_tensor * t2 = ggml_reshape_2d(ctx0, t3, t3->ne[0], t3->ne[1]);
        ggml_tensor * v2 = ggml_view_2d(ctx0, t2, t3->ne[0], len, t2->nb[1], beg * t2->nb[1]);
        return ggml_reshape_3d(ctx0, v2, t3->ne[0], len, 1);
    }
    return ggml_cont(ctx0, ggml_view_3d(ctx0, t3, t3->ne[0], len, n_blocks, t3->nb[1], t3->nb[2], beg * t3->nb[1]));
}

// Lossless DSpine bridge write fast path (LLAMA_DSPINE_FAST=1): skips dead row 0 on read/gate,
// dead last row on pred_gate/prev, reuses hoisted anchor_codes, and keeps the epilogue contiguous.
static ggml_tensor * build_dspine_write_fast(llm_graph_context & g, const llama_model & model,
        ggml_tensor * cur, ggml_tensor * anchor_codes, int il, dspine_stash * stash) {
    ggml_context * ctx0 = g.ctx0;
    const auto & layer  = model.layers[il];

    const int64_t n_embd   = cur->ne[0];
    const int64_t n_tokens = cur->ne[1];
    const int64_t n_blocks = g.ubatch.n_seqs_unq;
    const int64_t code     = model.dspine_codebook->ne[0];
    const int64_t rank     = model.dspine_gate->ne[1];
    const float   eps      = g.hparams.f_norm_rms_eps;

    GGML_ASSERT(n_blocks > 0 && n_tokens % n_blocks == 0);
    const int64_t block = n_tokens / n_blocks;
    if (block < 2) {
        return cur;
    }
    GGML_ASSERT(anchor_codes != nullptr);
    const int64_t n_pos = block - 1;

    ggml_tensor * cur3     = ggml_reshape_3d(ctx0, cur, n_embd, block, n_blocks);
    ggml_tensor * cur_pos3 = dspine_slice_block_rows(ctx0, cur3, 1, n_pos, n_blocks);
    ggml_tensor * cur_pos  = ggml_reshape_2d(ctx0, cur_pos3, n_embd, n_pos * n_blocks);

    ggml_tensor * codes_pos = g.build_lora_mm(layer.dspine_read, ggml_rms_norm(ctx0, cur_pos, eps));
    codes_pos = ggml_scale(ctx0, ggml_l2_norm(ctx0, codes_pos, eps), sqrtf((float) code));
    g.cb(codes_pos, "dspine_codes", il);

    ggml_tensor * q_pos = g.build_lora_mm(model.dspine_gate, codes_pos);

    ggml_tensor * pred_codes = anchor_codes;
    if (n_pos > 1) {
        ggml_tensor * codes_pos3 = ggml_reshape_3d(ctx0, codes_pos, code, n_pos, n_blocks);
        ggml_tensor * prev_codes = dspine_slice_block_rows(ctx0, codes_pos3, 0, n_pos - 1, n_blocks);
        pred_codes = ggml_concat(ctx0, anchor_codes, prev_codes, 1);
    }
    pred_codes = ggml_reshape_2d(ctx0, pred_codes, code, n_pos * n_blocks);

    ggml_tensor * s_pos = g.build_lora_mm(model.dspine_pred_gate, pred_codes);
    ggml_tensor * v_pos = g.build_lora_mm(model.dspine_prev,      pred_codes);

    ggml_tensor * gate  = ggml_sigmoid(ctx0, ggml_add(ctx0, ggml_add(ctx0, q_pos, s_pos), model.dspine_gate_b));
    ggml_tensor * msg   = ggml_mul(ctx0, gate, v_pos);
    ggml_tensor * delta = g.build_lora_mm(layer.dspine_write, msg);

    ggml_tensor * rms_pos = ggml_sqrt(ctx0, ggml_scale(ctx0, ggml_sum_rows(ctx0, ggml_sqr(ctx0, cur_pos)), 1.0f / n_embd));
    delta = ggml_mul(ctx0, delta, rms_pos);
    delta = ggml_pad_ext(ctx0, ggml_reshape_3d(ctx0, delta, n_embd, n_pos, n_blocks), 0, 0, 1, 0, 0, 0, 0, 0);
    delta = ggml_reshape_2d(ctx0, delta, n_embd, n_tokens);

    if (stash) {
        stash->raw      = cur_pos3;
        stash->rms      = ggml_reshape_3d(ctx0, rms_pos, 1, n_pos, n_blocks);
        stash->q        = ggml_reshape_3d(ctx0, q_pos,   rank, n_pos, n_blocks);
        stash->pos_only = true;
    }

    return ggml_add(ctx0, cur, delta);
}

// DSpine code bridge write after layer il: every row reads a unit code from its hidden state (the anchor row
// uses its token's codebook row), then row t gets a gated message from the code of row t-1
static ggml_tensor * build_dspine_write(llm_graph_context & g, const llama_model & model,
        ggml_tensor * cur, ggml_tensor * tokens, int il, dspine_stash * stash) {
    ggml_context * ctx0 = g.ctx0;

    const auto & layer = model.layers[il];

    const int64_t n_embd   = cur->ne[0];
    const int64_t n_tokens = cur->ne[1];
    const int64_t n_blocks = g.ubatch.n_seqs_unq;
    const int64_t code     = model.dspine_codebook->ne[0];
    const int64_t rank     = model.dspine_gate->ne[1];
    const float   eps      = g.hparams.f_norm_rms_eps;

    GGML_ASSERT(n_blocks > 0 && n_tokens % n_blocks == 0);
    const int64_t block = n_tokens / n_blocks;
    if (block < 2) {
        return cur;
    }

    // codes are L2-normalized, so the read is scale-invariant and only the rms is kept for the write
    ggml_tensor * rms = ggml_sqrt(ctx0, ggml_scale(ctx0, ggml_sum_rows(ctx0, ggml_sqr(ctx0, cur)), 1.0f/n_embd));

    ggml_tensor * codes = g.build_lora_mm(layer.dspine_read, ggml_rms_norm(ctx0, cur, eps));
    codes = ggml_scale(ctx0, ggml_l2_norm(ctx0, codes, eps), sqrtf((float) code));
    g.cb(codes, "dspine_codes", il);

    ggml_tensor * anchor_codes = ggml_get_rows(ctx0, model.dspine_codebook, dspine_anchor_ids(g, tokens, block, n_blocks));
    anchor_codes = ggml_scale(ctx0, ggml_reshape_3d(ctx0, anchor_codes, code, 1, n_blocks), sqrtf((float) code));

    codes = ggml_reshape_3d(ctx0, codes, code, block, n_blocks);
    codes = ggml_concat(ctx0, anchor_codes,
            ggml_cont(ctx0, ggml_view_3d(ctx0, codes, code, block - 1, n_blocks, codes->nb[1], codes->nb[2], codes->nb[1])), 1);
    codes = ggml_reshape_2d(ctx0, codes, code, n_tokens);

    ggml_tensor * q = ggml_reshape_3d(ctx0, g.build_lora_mm(model.dspine_gate,      codes), rank, block, n_blocks);
    ggml_tensor * s = ggml_reshape_3d(ctx0, g.build_lora_mm(model.dspine_pred_gate, codes), rank, block, n_blocks);
    ggml_tensor * v = ggml_reshape_3d(ctx0, g.build_lora_mm(model.dspine_prev,      codes), rank, block, n_blocks);

    const auto rows = [&](ggml_tensor * t, int64_t beg) {
        return ggml_view_3d(ctx0, t, rank, block - 1, n_blocks, t->nb[1], t->nb[2], beg * t->nb[1]);
    };

    // message(t) = sigmoid(Wg c_t + Wp c_(t-1) + b) * (Wv c_(t-1)), nothing for the anchor row
    ggml_tensor * gate = ggml_sigmoid(ctx0, ggml_add(ctx0, ggml_add(ctx0, rows(q, 1), rows(s, 0)), model.dspine_gate_b));
    ggml_tensor * msg  = ggml_mul(ctx0, gate, rows(v, 0));

    ggml_tensor * delta = g.build_lora_mm(layer.dspine_write, ggml_reshape_2d(ctx0, msg, rank, (block - 1) * n_blocks));
    delta = ggml_pad_ext(ctx0, ggml_reshape_3d(ctx0, delta, n_embd, block - 1, n_blocks), 0, 0, 1, 0, 0, 0, 0, 0);
    delta = ggml_mul(ctx0, ggml_reshape_2d(ctx0, delta, n_embd, n_tokens), rms);

    if (stash) {
        stash->raw = cur;
        stash->rms = rms;
        stash->q   = ggml_reshape_2d(ctx0, q, rank, n_tokens);
    }

    return ggml_add(ctx0, cur, delta);
}

// DSpine serial refinement: redo the last bridge write once per exact predecessor candidate and score the top-k
// candidates of every row, packed like the DFlash2 lattice: [cand (k), scores (k x k, predecessor-major)]
static void build_dspine_lattice(llm_graph_context & g, const llama_model & model, ggml_tensor * tokens,
        ggml_tensor * output, const dspine_stash & stash, ggml_tensor * vocab_ids) {
    ggml_context * ctx0 = g.ctx0;
    auto         & res  = g.res;

    const int64_t n_embd   = g.n_embd;
    const int64_t n_tokens = g.n_tokens;
    const int64_t n_blocks = g.ubatch.n_seqs_unq;
    const int64_t top_k    = g.hparams.dflash_selector_top_k;
    const int64_t code     = model.dspine_codebook->ne[0];
    const int64_t rank     = model.dspine_gate->ne[1];

    GGML_ASSERT(n_blocks > 0 && n_tokens % n_blocks == 0);
    const int64_t block = n_tokens / n_blocks;
    const int64_t n_pos = block - 1;
    if (block < 2 || block > (int64_t) g.hparams.dflash_block_size || stash.raw == nullptr) {
        return;
    }

    // rows 1..block-1 of every block, with a broadcast candidate dim: [ne0, 1, n_pos, n_blocks]
    const auto pos_rows = [&](ggml_tensor * t) {
        ggml_tensor * t3 = ggml_reshape_3d(ctx0, t, t->ne[0], block, n_blocks);
        t3 = ggml_cont(ctx0, ggml_view_3d(ctx0, t3, t->ne[0], n_pos, n_blocks, t3->nb[1], t3->nb[2], t3->nb[1]));
        return ggml_reshape_4d(ctx0, t3, t->ne[0], 1, n_pos, n_blocks);
    };

    ggml_tensor * cand = ggml_top_k(ctx0, res->t_logits, top_k); // [top_k, n_tokens]
    if (vocab_ids) {
        // [DSPINE2] top-k positions in the shortlist -> token ids (GET_ROWS of the I32 map viewed as [1, n_sel] rows)
        GGML_ASSERT(res->t_logits->ne[0] == vocab_ids->ne[0]);
        ggml_tensor * id_rows = ggml_reshape_2d(ctx0, vocab_ids, 1, vocab_ids->ne[0]);
        cand = ggml_reshape_2d(ctx0, ggml_get_rows(ctx0, id_rows, ggml_reshape_1d(ctx0, cand, top_k * n_tokens)), top_k, n_tokens);
    }
    cand = ggml_reshape_3d(ctx0, cand, top_k, block, n_blocks);
    ggml_tensor * cand_run = ggml_cont(ctx0, ggml_view_3d(ctx0, cand, top_k, n_pos, n_blocks, cand->nb[1], cand->nb[2], cand->nb[1]));

    // exact predecessor codes: the anchor for row 1, the candidates of row t-1 for row t
    ggml_tensor * pred = ggml_get_rows(ctx0, model.dspine_codebook, dspine_anchor_ids(g, tokens, block, n_blocks));
    pred = ggml_repeat_4d(ctx0, ggml_reshape_4d(ctx0, pred, code, 1, 1, n_blocks), code, top_k, 1, n_blocks);
    if (n_pos > 1) {
        ggml_tensor * prev_ids = ggml_cont(ctx0, ggml_view_3d(ctx0, cand_run, top_k, n_pos - 1, n_blocks, cand_run->nb[1], cand_run->nb[2], 0));
        ggml_tensor * prev = ggml_get_rows(ctx0, model.dspine_codebook, ggml_reshape_1d(ctx0, prev_ids, top_k * (n_pos - 1) * n_blocks));
        pred = ggml_concat(ctx0, pred, ggml_reshape_4d(ctx0, prev, code, top_k, n_pos - 1, n_blocks), 2);
    }
    pred = ggml_scale(ctx0, ggml_reshape_2d(ctx0, pred, code, top_k * n_pos * n_blocks), sqrtf((float) code));

    ggml_tensor * gp = ggml_reshape_4d(ctx0, g.build_lora_mm(model.dspine_pred_gate, pred), rank, top_k, n_pos, n_blocks);
    ggml_tensor * pv = ggml_reshape_4d(ctx0, g.build_lora_mm(model.dspine_prev,      pred), rank, top_k, n_pos, n_blocks);

    ggml_tensor * gate = ggml_sigmoid(ctx0, ggml_add(ctx0, ggml_add(ctx0, gp, pos_rows(stash.q)), model.dspine_gate_b));
    ggml_tensor * msg  = ggml_mul(ctx0, gate, pv);

    const auto & last = model.layers[g.n_layer - 1];
    ggml_tensor * delta = g.build_lora_mm(last.dspine_write, ggml_reshape_2d(ctx0, msg, rank, top_k * n_pos * n_blocks));
    delta = ggml_reshape_4d(ctx0, delta, n_embd, top_k, n_pos, n_blocks);

    ggml_tensor * refined = ggml_add(ctx0, ggml_mul(ctx0, delta, pos_rows(stash.rms)), pos_rows(stash.raw));
    refined = g.build_norm(refined, model.output_norm, NULL, LLM_NORM_RMS, -1);
    g.cb(refined, "dspine_refined", -1);

    // table[k][j]: logit of candidate k after the write with predecessor candidate j
    ggml_tensor * head = ggml_get_rows(ctx0, output, ggml_reshape_1d(ctx0, cand_run, top_k * n_pos * n_blocks));
    head = ggml_reshape_4d(ctx0, head, n_embd, top_k, n_pos, n_blocks);
    ggml_tensor * table = ggml_mul_mat(ctx0, head, refined);

    ggml_tensor * row = ggml_concat(ctx0,
            ggml_cast(ctx0, cand_run, GGML_TYPE_F32),
            ggml_reshape_3d(ctx0, table, top_k * top_k, n_pos, n_blocks), 0);
    row = ggml_pad(ctx0, row, n_embd - top_k - top_k * top_k, 0, 0, 0);

    ggml_tensor * packed = ggml_fill(ctx0, ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, n_embd, 1, n_blocks), 0.0f);
    packed = ggml_reshape_2d(ctx0, ggml_concat(ctx0, packed, row, 1), n_embd, n_tokens);
    g.cb(packed, "dspine_lattice", -1);

    res->t_h_nextn = packed;
    ggml_build_forward_expand(g.gf, packed);
}

// Lossless DSpine lattice fast path (LLAMA_DSPINE_FAST=1): deduplicates the repeated anchor predecessor
// at pos 0 (1 + top_k*(n_pos-1) rows instead of top_k*n_pos) and orders refine/scoring subgraphs contiguously.
static void build_dspine_lattice_fast(llm_graph_context & g, const llama_model & model,
        ggml_tensor * anchor_codes, ggml_tensor * output, const dspine_stash & stash,
        ggml_tensor * vocab_ids, bool logits_pos_only) {
    ggml_context * ctx0 = g.ctx0;
    auto         & res  = g.res;

    const int64_t n_embd   = g.n_embd;
    const int64_t n_tokens = g.n_tokens;
    const int64_t n_blocks = g.ubatch.n_seqs_unq;
    const int64_t top_k    = g.hparams.dflash_selector_top_k;
    const int64_t code     = model.dspine_codebook->ne[0];
    const int64_t rank     = model.dspine_gate->ne[1];

    GGML_ASSERT(n_blocks > 0 && n_tokens % n_blocks == 0);
    const int64_t block = n_tokens / n_blocks;
    const int64_t n_pos = block - 1;
    if (block < 2 || block > (int64_t) g.hparams.dflash_block_size || stash.raw == nullptr || anchor_codes == nullptr) {
        return;
    }
    GGML_ASSERT(stash.pos_only);

    const int64_t n_logit_rows = logits_pos_only ? (n_pos * n_blocks) : n_tokens;
    ggml_tensor * cand = ggml_top_k(ctx0, res->t_logits, top_k);
    if (vocab_ids) {
        GGML_ASSERT(res->t_logits->ne[0] == vocab_ids->ne[0]);
        ggml_tensor * id_rows = ggml_reshape_2d(ctx0, vocab_ids, 1, vocab_ids->ne[0]);
        cand = ggml_reshape_2d(ctx0, ggml_get_rows(ctx0, id_rows, ggml_reshape_1d(ctx0, cand, top_k * n_logit_rows)), top_k, n_logit_rows);
    }
    ggml_tensor * cand_run = nullptr;
    if (logits_pos_only) {
        cand_run = ggml_reshape_3d(ctx0, cand, top_k, n_pos, n_blocks);
    } else {
        cand = ggml_reshape_3d(ctx0, cand, top_k, block, n_blocks);
        cand_run = dspine_slice_block_rows(ctx0, cand, 1, n_pos, n_blocks);
    }

    const int64_t n_u = 1 + top_k * (n_pos - 1);
    ggml_tensor * pred = anchor_codes;
    if (n_pos > 1) {
        ggml_tensor * prev_ids = dspine_slice_block_rows(ctx0, cand_run, 0, n_pos - 1, n_blocks);
        ggml_tensor * prev = ggml_get_rows(ctx0, model.dspine_codebook, ggml_reshape_1d(ctx0, prev_ids, top_k * (n_pos - 1) * n_blocks));
        prev = ggml_scale(ctx0, ggml_reshape_3d(ctx0, prev, code, top_k * (n_pos - 1), n_blocks), sqrtf((float) code));
        pred = ggml_concat(ctx0, anchor_codes, prev, 1);
    }
    pred = ggml_reshape_2d(ctx0, pred, code, n_u * n_blocks);

    ggml_tensor * gp = ggml_reshape_3d(ctx0, g.build_lora_mm(model.dspine_pred_gate, pred), rank, n_u, n_blocks);
    ggml_tensor * pv = ggml_reshape_3d(ctx0, g.build_lora_mm(model.dspine_prev,      pred), rank, n_u, n_blocks);

    ggml_tensor * q0   = ggml_reshape_4d(ctx0, dspine_slice_block_rows(ctx0, stash.q, 0, 1, n_blocks), rank, 1, 1, n_blocks);
    ggml_tensor * gp0  = ggml_reshape_4d(ctx0, dspine_slice_block_rows(ctx0, gp,      0, 1, n_blocks), rank, 1, 1, n_blocks);
    ggml_tensor * pv0  = ggml_reshape_4d(ctx0, dspine_slice_block_rows(ctx0, pv,      0, 1, n_blocks), rank, 1, 1, n_blocks);
    ggml_tensor * msg0 = ggml_mul(ctx0, ggml_sigmoid(ctx0, ggml_add(ctx0, ggml_add(ctx0, gp0, q0), model.dspine_gate_b)), pv0);
    ggml_tensor * msg  = ggml_reshape_3d(ctx0, msg0, rank, 1, n_blocks);
    if (n_pos > 1) {
        const int64_t n_rest = top_k * (n_pos - 1);
        ggml_tensor * qr   = ggml_reshape_4d(ctx0, dspine_slice_block_rows(ctx0, stash.q, 1, n_pos - 1, n_blocks), rank, 1,     n_pos - 1, n_blocks);
        ggml_tensor * gpr  = ggml_reshape_4d(ctx0, dspine_slice_block_rows(ctx0, gp,      1, n_rest,    n_blocks), rank, top_k, n_pos - 1, n_blocks);
        ggml_tensor * pvr  = ggml_reshape_4d(ctx0, dspine_slice_block_rows(ctx0, pv,      1, n_rest,    n_blocks), rank, top_k, n_pos - 1, n_blocks);
        ggml_tensor * msgr = ggml_mul(ctx0, ggml_sigmoid(ctx0, ggml_add(ctx0, ggml_add(ctx0, gpr, qr), model.dspine_gate_b)), pvr);
        msg = ggml_concat(ctx0, msg, ggml_reshape_3d(ctx0, msgr, rank, n_rest, n_blocks), 1);
    }

    const auto & last = model.layers[g.n_layer - 1];
    ggml_tensor * delta  = g.build_lora_mm(last.dspine_write, ggml_reshape_2d(ctx0, msg, rank, n_u * n_blocks));
    ggml_tensor * delta3 = ggml_reshape_3d(ctx0, delta, n_embd, n_u, n_blocks);

    ggml_tensor * d0   = ggml_reshape_4d(ctx0, dspine_slice_block_rows(ctx0, delta3,    0, 1, n_blocks), n_embd, 1, 1, n_blocks);
    ggml_tensor * rms0 = ggml_reshape_4d(ctx0, dspine_slice_block_rows(ctx0, stash.rms, 0, 1, n_blocks), 1,      1, 1, n_blocks);
    ggml_tensor * raw0 = ggml_reshape_4d(ctx0, dspine_slice_block_rows(ctx0, stash.raw, 0, 1, n_blocks), n_embd, 1, 1, n_blocks);
    ggml_build_forward_expand(g.gf, d0);
    ggml_build_forward_expand(g.gf, rms0);
    ggml_build_forward_expand(g.gf, raw0);
    ggml_tensor * ref0 = g.build_norm(ggml_add(ctx0, ggml_mul(ctx0, d0, rms0), raw0), model.output_norm, NULL, LLM_NORM_RMS, -1);
    ggml_build_forward_expand(g.gf, ref0);

    ggml_tensor * refr = nullptr;
    if (n_pos > 1) {
        const int64_t n_rest = top_k * (n_pos - 1);
        ggml_tensor * dr   = ggml_reshape_4d(ctx0, dspine_slice_block_rows(ctx0, delta3,    1, n_rest,    n_blocks), n_embd, top_k, n_pos - 1, n_blocks);
        ggml_tensor * rmsr = ggml_reshape_4d(ctx0, dspine_slice_block_rows(ctx0, stash.rms, 1, n_pos - 1, n_blocks), 1,      1,     n_pos - 1, n_blocks);
        ggml_tensor * rawr = ggml_reshape_4d(ctx0, dspine_slice_block_rows(ctx0, stash.raw, 1, n_pos - 1, n_blocks), n_embd, 1,     n_pos - 1, n_blocks);
        ggml_build_forward_expand(g.gf, dr);
        ggml_build_forward_expand(g.gf, rmsr);
        ggml_build_forward_expand(g.gf, rawr);
        refr = g.build_norm(ggml_add(ctx0, ggml_mul(ctx0, dr, rmsr), rawr), model.output_norm, NULL, LLM_NORM_RMS, -1);
        g.cb(refr, "dspine_refined", -1);
        ggml_build_forward_expand(g.gf, refr);
    } else {
        g.cb(ref0, "dspine_refined", -1);
    }

    ggml_build_forward_expand(g.gf, cand_run);

    ggml_tensor * head = ggml_get_rows(ctx0, output, ggml_reshape_1d(ctx0, cand_run, top_k * n_pos * n_blocks));
    head = ggml_reshape_4d(ctx0, head, n_embd, top_k, n_pos, n_blocks);

    ggml_tensor * table = nullptr;
    if (n_pos == 1) {
        ggml_tensor * t0 = ggml_mul_mat(ctx0, head, ref0);
        table = ggml_repeat_4d(ctx0, t0, top_k, top_k, 1, n_blocks);
    } else {
        ggml_tensor * head3 = ggml_reshape_3d(ctx0, head, n_embd * top_k, n_pos, n_blocks);
        ggml_tensor * head0 = ggml_reshape_4d(ctx0, dspine_slice_block_rows(ctx0, head3, 0, 1,         n_blocks), n_embd, top_k, 1,         n_blocks);
        ggml_tensor * headr = ggml_reshape_4d(ctx0, dspine_slice_block_rows(ctx0, head3, 1, n_pos - 1, n_blocks), n_embd, top_k, n_pos - 1, n_blocks);
        ggml_tensor * t0 = ggml_repeat_4d(ctx0, ggml_mul_mat(ctx0, head0, ref0), top_k, top_k, 1, n_blocks);
        ggml_tensor * tr = ggml_mul_mat(ctx0, headr, refr);
        table = ggml_concat(ctx0, t0, tr, 2);
    }

    ggml_tensor * row = ggml_concat(ctx0,
            ggml_cast(ctx0, cand_run, GGML_TYPE_F32),
            ggml_reshape_3d(ctx0, table, top_k * top_k, n_pos, n_blocks), 0);
    row = ggml_pad(ctx0, row, n_embd - top_k - top_k * top_k, 0, 0, 0);

    ggml_tensor * packed = ggml_fill(ctx0, ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, n_embd, 1, n_blocks), 0.0f);
    packed = ggml_reshape_2d(ctx0, ggml_concat(ctx0, packed, row, 1), n_embd, n_tokens);
    g.cb(packed, "dspine_lattice", -1);

    res->t_h_nextn = packed;
    ggml_build_forward_expand(g.gf, packed);
}


// DFlash decoder, dual-mode by batch type:
//   * embd batch  -> fused target features: project + inject K/V into the cache.
//   * token batch -> noise-block diffusion: attend over [committed, MASK...] to generate draft tokens
// Verify that ubatch consists of contiguous equal-width sequence blocks, partitioned 1:1 across n_seqs_unq distinct sequences.
static bool dflash_has_uniform_blocks(const llama_ubatch & ubatch, int64_t n_tokens) {
    if (ubatch.n_seqs_unq == 0 || n_tokens <= 0 || n_tokens % ubatch.n_seqs_unq != 0) {
        return false;
    }
    const int64_t n_blocks = (int64_t) ubatch.n_seqs_unq;
    const int64_t block    = n_tokens / n_blocks;
    if (ubatch.is_ragged()) {
        if (!ubatch.data || ubatch.data->seq_rows.size() != (size_t) n_blocks) {
            return false;
        }
        for (int64_t b = 0; b < n_blocks; ++b) {
            if ((int64_t) ubatch.data->seq_rows[b] != block) {
                return false;
            }
        }
    }
    if (ubatch.n_seq_id == nullptr || ubatch.seq_id == nullptr) {
        return false;
    }
    for (int64_t b = 0; b < n_blocks; ++b) {
        const int64_t row0 = b * block;
        if (ubatch.n_seq_id[row0] != 1 || ubatch.seq_id[row0] == nullptr) {
            return false;
        }
        const llama_seq_id seq0 = ubatch.seq_id[row0][0];
        for (int64_t prev = 0; prev < b; ++prev) {
            if (ubatch.seq_id[prev * block][0] == seq0) {
                return false;
            }
        }
        for (int64_t r = 1; r < block; ++r) {
            if (ubatch.n_seq_id[row0 + r] != 1 || ubatch.seq_id[row0 + r] == nullptr ||
                    ubatch.seq_id[row0 + r][0] != seq0) {
                return false;
            }
        }
    }
    return true;
}

template <>
llama_model_dflash::graph<false>::graph(const llm_graph_params & params) : llm_graph_context(params) {
    const int64_t n_embd_inp = hparams.n_embd_inp_enc();
    const int64_t n_embd_head = hparams.n_embd_head_v();

    GGML_ASSERT(n_embd_head == hparams.n_embd_head_k());

    ggml_tensor * inp_pos  = build_inp_pos();

    // optional iSWA: pick the matching attention input
    const bool use_iswa = hparams.swa_type != LLAMA_SWA_TYPE_NONE;

    llm_graph_input_attn_kv      * inp_attn      = nullptr;
    llm_graph_input_attn_kv_iswa * inp_attn_iswa = nullptr;
    if (use_iswa) {
        inp_attn_iswa = build_attn_inp_kv_iswa();
    } else {
        inp_attn = build_attn_inp_kv();
    }

    const float kq_scale = hparams.f_attention_scale != 0.0f ? hparams.f_attention_scale : 1.0f/sqrtf(float(n_embd_head));

    // drafts for M-RoPE targets use degenerate sections (temporal dim only)
    int sections[4];
    std::copy(std::begin(hparams.rope_sections), std::begin(hparams.rope_sections) + 4, sections);

    auto build_rope = [&](ggml_tensor * cur, ggml_tensor * pos) {
        return rope_type == GGML_ROPE_TYPE_MROPE
            ? ggml_rope_multi(ctx0, cur, pos, nullptr,
                    n_rot, sections, rope_type, n_ctx_orig, freq_base, freq_scale,
                    ext_factor, attn_factor, beta_fast, beta_slow)
            : ggml_rope_ext(ctx0, cur, pos, model.layers[0].rope_freqs,
                    n_rot, rope_type, n_ctx_orig, freq_base, freq_scale,
                    ext_factor, attn_factor, beta_fast, beta_slow);
    };

    // KV cache injection
    ASSERT_EMBD_OR_TOKEN(ubatch);
    if (ubatch.embd || ubatch.embd_row) {
        auto inp = std::make_unique<llm_graph_input_embd>(n_embd_inp);

        ggml_tensor * inp_target = build_inp_target_features(*this, *inp, n_embd_inp);
        cb(inp_target, "inp_target_features", -1);

        res->add_input(std::move(inp));

        const auto & model_df = static_cast<const llama_model_dflash &>(model);

        // fuse the target features through the encoder
        ggml_tensor * inp_g = build_lora_mm(model.fc, inp_target, model.fc_s);
        inp_g = build_norm(inp_g, model.output_norm_enc, NULL, LLM_NORM_RMS, -1);
        cb(inp_g, "inp_g_embeddings", -1);

        for (int il = 0; il < n_layer; ++il) {
            const auto & layer = model.layers[il];

            // Laguna draft layers project context K/V from the input_layernorm
            // output, matching the query path (generic DFlash projects raw).
            ggml_tensor * kv_inp = inp_g;
            if (model_df.decoder_laguna) {
                kv_inp = build_norm(inp_g, layer.attn_norm, NULL, LLM_NORM_RMS, il);
                cb(kv_inp, "kv_inp_normed", il);
            }

            ggml_tensor * Kcur = build_lora_mm(layer.wk, kv_inp, layer.wk_s);
            const bool shared_kv = layer.wv == nullptr;
            ggml_tensor * Vcur = shared_kv ? Kcur : build_lora_mm(layer.wv, kv_inp, layer.wv_s);

            Kcur = ggml_reshape_3d(ctx0, Kcur, n_embd_head, n_head_kv, n_tokens);
            Vcur = ggml_reshape_3d(ctx0, Vcur, n_embd_head, n_head_kv, n_tokens);

            Kcur = build_norm(Kcur, layer.attn_k_norm, NULL, LLM_NORM_RMS, il);
            if (shared_kv) {
                Vcur = ggml_rms_norm(ctx0, Vcur, hparams.f_norm_rms_eps);
            }
            if (hparams.has_rope(il)) {
                Kcur = build_rope(Kcur, inp_pos);
            }
            cb(Kcur, "Kcur_injected", il);
            cb(Vcur, "Vcur_injected", il);

            if (use_iswa) {
                // route each layer's K/V to its sub-cache: SWA layers -> sliding cache, full -> dense
                const bool    is_swa = hparams.is_swa(il);
                const auto  * kv     = is_swa ? inp_attn_iswa->mctx->get_swa() : inp_attn_iswa->mctx->get_base();
                ggml_tensor * k_idxs = is_swa ? inp_attn_iswa->get_k_idxs_swa() : inp_attn_iswa->get_k_idxs();
                ggml_tensor * v_idxs = is_swa ? inp_attn_iswa->get_v_idxs_swa() : inp_attn_iswa->get_v_idxs();
                // rotate K/V into the cache's rotated space
                ggml_tensor * k_rot  = is_swa ? inp_attn_iswa->self_k_rot_swa[il] : inp_attn_iswa->self_k_rot[il];
                ggml_tensor * v_rot  = is_swa ? inp_attn_iswa->self_v_rot_swa[il] : inp_attn_iswa->self_v_rot[il];
                if (k_rot) {
                    Kcur = llama_mul_mat_hadamard(ctx0, Kcur, k_rot);
                }
                if (v_rot) {
                    Vcur = llama_mul_mat_hadamard(ctx0, Vcur, v_rot);
                }
                ggml_build_forward_expand(gf, kv->cpy_k(ctx0, Kcur, k_idxs, il));
                ggml_build_forward_expand(gf, kv->cpy_v(ctx0, Vcur, v_idxs, il));
            } else {
                // rotate K/V into the cache's rotated space
                if (inp_attn->self_k_rot[il]) {
                    Kcur = llama_mul_mat_hadamard(ctx0, Kcur, inp_attn->self_k_rot[il]);
                }
                if (inp_attn->self_v_rot[il]) {
                    Vcur = llama_mul_mat_hadamard(ctx0, Vcur, inp_attn->self_v_rot[il]);
                }
                ggml_build_forward_expand(gf, inp_attn->mctx->cpy_k(ctx0, Kcur, inp_attn->get_k_idxs(), il));
                ggml_build_forward_expand(gf, inp_attn->mctx->cpy_v(ctx0, Vcur, inp_attn->get_v_idxs(), il));
            }
        }

        res->t_embd = inp_g;
        if (model.lilicorr_pass_hidden_proj) {
            // Expose context features for retrieval by LiliCorr
            res->t_h_nextn = inp_g;
        }

        ggml_build_forward_expand(gf, inp_g);
        return;
    }

    // tok_embd from the target model (shared via ctx_other)
    auto * tok_embd = model.tok_embd;
    if (tok_embd == nullptr) {
        GGML_ASSERT(cparams.ctx_other != nullptr);
        const auto * model_other = llama_get_model(cparams.ctx_other);

        GGML_ASSERT(model_other->tok_embd != nullptr && "DFlash decoder requires the target model's token embeddings");
        tok_embd = cparams.tok_embd_dev ? cparams.tok_embd_dev : model_other->tok_embd;
    }

    ggml_tensor * inp_tokens = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tokens);
    ggml_set_input(inp_tokens);
    res->t_inp_tokens = inp_tokens;

    ggml_tensor * inp_anchor = nullptr;
    if (model.lilicorr_pass_hidden_proj && ubatch.embd_state && n_tokens == (int64_t) hparams.dflash_block_size * ubatch.n_seqs_unq) {
        // LiliCorr sets inp_anchor to pass the context features to the lattice scorer
        auto inp = std::make_unique<llm_graph_input_embd_h>(n_embd, n_embd);
        inp->tokens = inp_tokens;
        inp->h = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_embd, n_tokens);
        ggml_set_input(inp->h);
        inp_anchor = inp->h;
        res->add_input(std::move(inp));
    } else {
        auto inp = std::make_unique<llm_graph_input_embd>(n_embd);
        inp->tokens = inp_tokens;
        res->add_input(std::move(inp));
    }

    ggml_tensor * inpL = ggml_get_rows(ctx0, tok_embd, inp_tokens);
    if (hparams.f_embedding_scale != 0.0f) {
        inpL = ggml_scale(ctx0, inpL, hparams.f_embedding_scale);
    }
    cb(inpL, "inp_noise_embd", -1);

    dspine_stash dspine;
    const bool dspine_fast = model.dspine_codebook != nullptr && llama_dspine_fast_enabled();
    ggml_tensor * dspine_anchor_codes = nullptr;
    if (dspine_fast) {
        const int64_t n_blocks = ubatch.n_seqs_unq;
        GGML_ASSERT(n_blocks > 0 && n_tokens % n_blocks == 0);
        const int64_t block = n_tokens / n_blocks;
        if (block >= 2) {
            const int64_t code = model.dspine_codebook->ne[0];
            ggml_tensor * anchor = ggml_get_rows(ctx0, model.dspine_codebook, dspine_anchor_ids(*this, inp_tokens, block, n_blocks));
            dspine_anchor_codes = ggml_scale(ctx0, ggml_reshape_3d(ctx0, anchor, code, 1, n_blocks), sqrtf((float) code));
        }
    }

    for (int il = 0; il < n_layer; ++il) {
        const auto & layer = model.layers[il];

        ggml_tensor * noise_norm = build_norm(inpL, layer.attn_norm, NULL, LLM_NORM_RMS, il);
        cb(noise_norm, "noise_norm", il);

        ggml_tensor * attn_dynamic = nullptr;
        if (layer.dflash_attn_conv_proj) {
            attn_dynamic = build_lora_mm(layer.dflash_attn_conv_proj, noise_norm);
            noise_norm = build_dflash2_conv(*this, noise_norm, attn_dynamic, layer.dflash_attn_conv_base, 0);
            cb(noise_norm, "attn_conv_in", il);
        }

        ggml_tensor * Qcur = build_lora_mm(layer.wq, noise_norm, layer.wq_s);
        ggml_tensor * Kcur = build_lora_mm(layer.wk, noise_norm, layer.wk_s);
        const bool shared_kv = layer.wv == nullptr;
        ggml_tensor * Vcur = shared_kv ? Kcur : build_lora_mm(layer.wv, noise_norm, layer.wv_s);

        Qcur = ggml_reshape_3d(ctx0, Qcur, n_embd_head, n_head,    n_tokens);
        Kcur = ggml_reshape_3d(ctx0, Kcur, n_embd_head, n_head_kv, n_tokens);
        Vcur = ggml_reshape_3d(ctx0, Vcur, n_embd_head, n_head_kv, n_tokens);

        Qcur = build_norm(Qcur, layer.attn_q_norm, NULL, LLM_NORM_RMS, il);
        Kcur = build_norm(Kcur, layer.attn_k_norm, NULL, LLM_NORM_RMS, il);
        if (shared_kv) {
            Vcur = ggml_rms_norm(ctx0, Vcur, hparams.f_norm_rms_eps);
        }

        if (hparams.has_rope(il)) {
            Qcur = build_rope(Qcur, inp_pos);
            Kcur = build_rope(Kcur, inp_pos);
        }
        cb(Qcur, "Qcur", il);
        cb(Kcur, "Kcur", il);
        cb(Vcur, "Vcur", il);

        // cache-aware attention (non-causal for generic DFlash, causal for
        // Laguna -- the mask is controlled by the context's causal_attn flag).
        // With a gate present, o_proj is deferred until after gating.
        const bool    gated = layer.wqkv_gate != nullptr;
        ggml_tensor * wo    = gated ? NULL : layer.wo;

        ggml_tensor * cur = use_iswa
            ? build_attn(inp_attn_iswa, wo, NULL, layer.wo_s, Qcur, Kcur, Vcur, nullptr, layer.attn_sinks, nullptr, kq_scale, il)
            : build_attn(inp_attn,      wo, NULL, layer.wo_s, Qcur, Kcur, Vcur, nullptr, layer.attn_sinks, nullptr, kq_scale, il);

        if (gated) {
            // Softplus output gate on the pre-attention hidden state, per-head
            // (broadcast over head_dim) or per-element -- same as the Laguna
            // target arch.
            ggml_tensor * gate = build_lora_mm(layer.wqkv_gate, noise_norm);
            gate = ggml_softplus(ctx0, gate);
            cb(gate, "attn_gate_softplus", il);

            const int64_t n_tok = cur->ne[1];
            if (layer.wqkv_gate->ne[1] == n_head) {
                cur  = ggml_reshape_3d(ctx0, cur,  n_embd_head, n_head, n_tok);
                gate = ggml_reshape_3d(ctx0, gate, 1,           n_head, n_tok);
                cur  = ggml_mul(ctx0, cur, gate);
                cur  = ggml_reshape_2d(ctx0, cur, n_embd_head * n_head, n_tok);
            } else {
                cur = ggml_mul(ctx0, cur, gate);
            }
            cb(cur, "attn_gated", il);

            cur = build_lora_mm(layer.wo, cur, layer.wo_s);
        }

        if (hparams.f_attn_value_scale != 0.0f) {
            cur = ggml_scale(ctx0, cur, hparams.f_attn_value_scale);
            cb(cur, "attn_out_scaled", il);
        }

        if (attn_dynamic) {
            cur = build_dflash2_conv(*this, cur, attn_dynamic, layer.dflash_attn_conv_base, 1);
            cb(cur, "attn_conv_out", il);
        }

        if (layer.attn_post_norm) {
            cur = build_norm(cur, layer.attn_post_norm, NULL, LLM_NORM_RMS, il);
            cb(cur, "attn_post_norm", il);
        }

        ggml_tensor * ffn_inp = ggml_add(ctx0, cur, inpL);
        cb(ffn_inp, "ffn_inp", il);

        cur = build_norm(ffn_inp, layer.ffn_norm, NULL, LLM_NORM_RMS, il);
        cb(cur, "ffn_norm", il);

        ggml_tensor * ffn_dynamic = nullptr;
        if (layer.dflash_ffn_conv_proj) {
            ffn_dynamic = build_lora_mm(layer.dflash_ffn_conv_proj, cur);
            cur = build_dflash2_conv(*this, cur, ffn_dynamic, layer.dflash_ffn_conv_base, 0);
            cb(cur, "ffn_conv_in", il);
        }

        cur = build_ffn(cur,
                layer.ffn_up,   NULL, layer.ffn_up_s,
                layer.ffn_gate, NULL, layer.ffn_gate_s,
                layer.ffn_down, NULL, layer.ffn_down_s,
                NULL,
                hparams.llm_ffn_op, LLM_FFN_PAR, il);
        cb(cur, "ffn_out", il);

        if (ffn_dynamic) {
            cur = build_dflash2_conv(*this, cur, ffn_dynamic, layer.dflash_ffn_conv_base, 1);
            cb(cur, "ffn_conv_out", il);
        }

        if (layer.ffn_post_norm) {
            cur = build_norm(cur, layer.ffn_post_norm, NULL, LLM_NORM_RMS, il);
            cb(cur, "ffn_post_norm", il);
        }

        cur = ggml_add(ctx0, cur, ffn_inp);
        if (layer.out_scale) {
            cur = ggml_mul(ctx0, cur, layer.out_scale);
        }

        if (layer.dspine_write) {
            if (dspine_fast) {
                cur = build_dspine_write_fast(*this, model, cur, dspine_anchor_codes, il, il == n_layer - 1 ? &dspine : nullptr);
            } else {
                cur = build_dspine_write(*this, model, cur, inp_tokens, il, il == n_layer - 1 ? &dspine : nullptr);
            }
        }
        cb(cur, "l_out", il);

        inpL = cur;
    }

    static const bool dflash2_fast = []() {
        const char * e = std::getenv("LLAMA_DFLASH2_FAST");
        return e == nullptr || *e == '\0' || std::atoi(e) != 0;
    }();
    const bool uniform_blocks = dflash_has_uniform_blocks(ubatch, n_tokens);
    const int64_t block_df    = uniform_blocks ? (n_tokens / ubatch.n_seqs_unq) : 0;
    const bool dspine_lattice_only = dspine_fast &&
            !cparams.embeddings && !model.d2t && n_outputs == 0 &&
            !model.dflash_selector_hidden && !model.dspark_markov_w1 && !model.lilicorr_pass_hidden_proj &&
            dspine.raw != nullptr && uniform_blocks &&
            block_df <= (int64_t) hparams.dflash_block_size;
    const bool dflash2_lattice_only = dflash2_fast &&
            model.dflash_selector_hidden != nullptr &&
            !cparams.embeddings && !model.d2t && n_outputs == 0 &&
            !model.dspine_codebook && !model.dspark_markov_w1 && !model.lilicorr_pass_hidden_proj &&
            ubatch.token != nullptr && uniform_blocks && block_df >= 2 &&
            block_df <= (int64_t) hparams.dflash_block_size;

    if (dspine_fast && dspine.raw != nullptr) {
        static std::atomic<int> logged_mode{0};
        const int mode_bit = dspine_lattice_only ? 2 : 1;
        if ((logged_mode.fetch_or(mode_bit, std::memory_order_relaxed) & mode_bit) == 0) {
            const int64_t n_blocks = ubatch.n_seqs_unq;
            const int64_t block    = n_blocks > 0 ? (n_tokens / n_blocks) : 0;
            LLAMA_LOG_INFO("DSPINE FAST: active (block=%lld, n_blocks=%lld, lattice_only=%d)\n",
                    (long long) block, (long long) n_blocks, (int) dspine_lattice_only);
        }
    }

    ggml_tensor * norm_in = inpL;
    if (dspine_lattice_only || dflash2_lattice_only) {
        const int64_t n_blocks = ubatch.n_seqs_unq;
        const int64_t block    = n_tokens / n_blocks;
        const int64_t n_pos    = (dflash2_lattice_only && cparams.dspark_walk > 0)
                ? std::min<int64_t>(block - 1, cparams.dspark_walk)
                : (block - 1);
        ggml_tensor * inpL3 = ggml_reshape_3d(ctx0, inpL, n_embd, block, n_blocks);
        norm_in = ggml_reshape_2d(ctx0, dspine_slice_block_rows(ctx0, inpL3, 1, n_pos, n_blocks), n_embd, n_pos * n_blocks);
    }

    ggml_tensor * cur = build_norm(norm_in, model.output_norm, NULL, LLM_NORM_RMS, -1);
    cb(cur, "result_norm", -1);

    res->t_embd = cur;

    // lm_head from the target model (shared via ctx_other)
    auto * output   = model.output;
    auto * output_s = model.output_s;
    const llama_model * head_tiers = nullptr; // [HEADTIERS] tiered target head (full-head scoring only)
    if (output == nullptr) {
        GGML_ASSERT(cparams.ctx_other != nullptr);
        const auto * model_other = llama_get_model(cparams.ctx_other);
        if (cparams.output_dev == nullptr && model_other->output == nullptr && model_other->output_tier[0] != nullptr && !model.dspine_codebook) {
            head_tiers = model_other;
        } else {
            GGML_ASSERT((cparams.output_dev != nullptr || model_other->output != nullptr) &&
                    "DFlash decoder requires the target model's output projection");
        }
        output   = cparams.output_dev ? cparams.output_dev : model_other->output;
        output_s = cparams.output_s_dev ? cparams.output_s_dev : model_other->output_s;
    }

    // [DSPINE2] DSpine / DFlash2 with a draft vocabulary shortlist: every block row scores only the shortlisted rows
    // (compact head, see llama_context::init_draft_vocab); DSpine maps top-k back in the lattice builder while DFlash2
    // maps top-k back inside build_dflash2_selector after gathering the shortlisted unary logits.
    const bool dspine_short = output != nullptr && model.dspine_codebook && draft_vocab_ids && draft_vocab_compact &&
            draft_vocab_compact_src == output && !model.d2t && n_outputs == 0 &&
            !model.dflash_selector_hidden && !model.dspark_markov_w1 && !model.lilicorr_pass_hidden_proj; // lattice-only decode: no logits read back
    const bool dflash2_short = output != nullptr && model.dflash_selector_hidden != nullptr && draft_vocab_ids && draft_vocab_compact &&
            draft_vocab_compact_src == output && !model.d2t && n_outputs == 0 &&
            !model.dspine_codebook && !model.dspark_markov_w1 && !model.lilicorr_pass_hidden_proj;
    // [NANO-SHORTLIST] zero-copy prefix view [0, n_sel) of target output head for DFlash2 (0 extra weight VRAM);
    // prefix row indices are identity token IDs, so build_dflash2_selector needs no remap gather.
    bool dflash2_prefix = output != nullptr && model.dflash_selector_hidden != nullptr && draft_vocab_ids && !draft_vocab_compact &&
            draft_vocab_prefix_src == output && !model.d2t && n_outputs == 0 &&
            draft_vocab_ids->ne[0] >= (int64_t) hparams.dflash_selector_top_k &&
            draft_vocab_ids->ne[0] < output->ne[1] &&
            (!loras || loras->empty()) &&
            (!output_s || ggml_nelements(output_s) == 1) &&
            ggml_n_dims(output) == 2 && ggml_is_contiguous(output) &&
            !model.dspine_codebook && !model.dspark_markov_w1 && !model.lilicorr_pass_hidden_proj;
    if (dflash2_prefix) {
        const char * why = nullptr;
        if (!llama_nano_draft_shortlist_prefix_type_ok(
                output->type, output->ne[0], output->ne[1], draft_vocab_ids->ne[0], output->nb[1], &why)) {
            dflash2_prefix = false;
        }
        if (dflash2_prefix && output->type == GGML_TYPE_Q8_0) {
            using head2_reg_fn = bool (*)(const ggml_tensor *);
            ggml_backend_reg_t reg = ggml_backend_reg_by_name("CUDA");
            head2_reg_fn is_h2 = reg ? (head2_reg_fn) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_head2_is_registered") : nullptr;
            if (is_h2 != nullptr && is_h2(output)) {
                dflash2_prefix = false;
            }
        }
    }
    // the screen covers the whole vocabulary, so it goes before a shortlist
    const bool dflash2_pca = output != nullptr && model.dflash_selector_hidden != nullptr && draft_head_pca.screen != nullptr &&
            draft_head_pca.src == output && !model.d2t && n_outputs == 0 && (!loras || loras->empty()) &&
            draft_head_pca.pick >= (int64_t) hparams.dflash_selector_top_k && ggml_is_contiguous(cur) &&
            !model.dspine_codebook && !model.dspark_markov_w1 && !model.lilicorr_pass_hidden_proj;
    ggml_tensor * dflash2_pca_ids = nullptr;
    if (!is_reserve && output != nullptr && model.dflash_selector_hidden != nullptr && !dflash2_pca &&
            draft_vocab_ids != nullptr && !dflash2_short && !dflash2_prefix && !model.d2t && n_outputs == 0) {
        static std::atomic<int> told_inactive{-1};
        if (llama_log_once(told_inactive)) {
            LLAMA_LOG_WARN("%s: [NANO-SHORTLIST] draft shortlist (%lld ids) is loaded but inactive on DFlash2 "
                    "(neither compact head nor prefix view matched %s); scoring full %lld-row head "
                    "(use an integer/prefix shortlist or set LLAMA_DRAFT_VOCAB_COMPACT=1)\n",
                    __func__, (long long) draft_vocab_ids->ne[0], ggml_get_name(output), (long long) output->ne[1]);
        }
    }
    if (dflash2_pca) {
        cur = build_draft_head_pca(*this, output, output_s, cur, &dflash2_pca_ids); // [pick, n_tokens]
    } else if (dspine_short || dflash2_short) {
        cur = build_draft_vocab_compact(output, output_s, cur); // [n_sel, n_tokens]
        if (dspine_short) {
            res->t_logits_ids = draft_vocab_ids;
        }
    } else if (dflash2_prefix) {
        const int64_t n_sel = draft_vocab_ids->ne[0];
        ggml_tensor * head_sub = ggml_view_2d(ctx0, output, output->ne[0], n_sel, output->nb[1], 0);
        ggml_set_name(head_sub, "draft_vocab_prefix_head");
        cur = ggml_mul_mat(ctx0, head_sub, cur);
        if (output_s) {
            cur = ggml_mul(ctx0, cur, output_s);
        }
        if (!is_reserve) {
            static std::atomic<int> told{-1};
            if (llama_log_once(told)) {
                const double read_mib = (double) n_sel * (double) output->nb[1] / 1048576.0;
                const double full_mib = (double) ggml_nbytes(output) / 1048576.0;
                LLAMA_LOG_WARN("%s: [NANO-SHORTLIST] ENGAGED zero-copy DFlash2 prefix shortlist: "
                        "scoring %lld of %lld rows of %s (%s, %.1f of %.1f MiB read/step, 0.0 MiB extra weight VRAM)\n",
                        __func__, (long long) n_sel, (long long) output->ne[1],
                        ggml_get_name(output), ggml_type_name(output->type), read_mib, full_mib);
            }
        }
    } else if (head_tiers) {
        cur = build_target_head(*this, *head_tiers, cur);
    } else {
        cur = build_lora_mm(output, cur, output_s);
    }

    // DFlash2 feeds these logits to the selector, so they need the target's output
    // transforms; DFlash1 and DSpark read them through the sampler instead
    if (model.dflash_selector_hidden) {
        if (hparams.f_logit_scale != 0.0f) {
            cur = ggml_scale(ctx0, cur, hparams.f_logit_scale);
        }
        if (hparams.f_final_logit_softcapping > 0.0f) {
            cur = ggml_scale(ctx0, cur, 1.0f / hparams.f_final_logit_softcapping);
            cur = ggml_tanh(ctx0, cur);
            cur = ggml_scale(ctx0, cur, hparams.f_final_logit_softcapping);
        }
    }

    // reduced-draft-vocab exports: scatter the draft logits to the target vocabulary via d2t
    if (model.d2t) {
        const int64_t n_draft_vocab = cur->ne[0];
        const int64_t n_outputs     = cur->ne[1];
        const int64_t n_vocab       = (int64_t) model.vocab.n_tokens();

        GGML_ASSERT(model.d2t->type == GGML_TYPE_I64);
        GGML_ASSERT(model.d2t->ne[0] == n_draft_vocab);

        ggml_tensor * logits = ggml_fill(ctx0, ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, 1, n_vocab, n_outputs), -INFINITY);
        cur = ggml_set_rows(ctx0, logits,
                ggml_reshape_3d(ctx0, cur,       1,             n_draft_vocab, n_outputs),
                ggml_reshape_3d(ctx0, model.d2t, n_draft_vocab, 1,             1));
        cur = ggml_reshape_2d(ctx0, cur, n_vocab, n_outputs);
    }
    cb(cur, "result_output", -1);
    res->t_logits = cur;

    // DSpark: bias the draft logits with the Markov head
    if (model.dspark_markov_w1) {
        build_dspark_markov_head(*this, model, inp_tokens);
    }

    if (model.dflash_selector_hidden) {
        if (!cparams.embeddings && n_outputs == 0) {
            res->logits_internal = true;
        }
        build_dflash2_selector(*this, model, inp_tokens, dflash2_pca ? dflash2_pca_ids : dflash2_short ? draft_vocab_ids : nullptr, dflash2_lattice_only);
    } else if (model.lilicorr_pass_hidden_proj && ubatch.embd_state && n_tokens == (int64_t) hparams.dflash_block_size * ubatch.n_seqs_unq) {
        build_lilicorr_scores(*this, model, tok_embd, inp_anchor);
    } else if (model.dspine_codebook && output && !ggml_type_is_exl3_nt(output->type)) {
        if (dspine_fast) {
            build_dspine_lattice_fast(*this, model, dspine_anchor_codes, output, dspine,
                    dspine_short ? draft_vocab_ids : nullptr, dspine_lattice_only);
        } else {
            build_dspine_lattice(*this, model, inp_tokens, output, dspine, dspine_short ? draft_vocab_ids : nullptr);
        }
    }
}

// DSV4 DSpark decoder, dual-mode by batch type (see the DFlash decoder above):
//   * embd batch  -> project main_x through each stage's wkv and inject K into the ring cache
//   * token batch -> noise block through 3 full DSV4 stages (hc + MLA + MoE), markov + confidence heads
llama_model_dflash::graph_dsv4::graph_dsv4(const llm_graph_params & params) :
    llama_model_deepseek4::graph(params, no_build{}) {
    const int64_t n_embd_inp       = hparams.n_embd_inp_enc();
    const int64_t n_embd_head      = hparams.n_embd_head_k();
    const int64_t n_embd_head_rope = hparams.n_rot();
    const int64_t n_embd_head_nope = n_embd_head - n_embd_head_rope;

    ggml_tensor * inp_pos = build_inp_pos();

    llm_graph_input_attn_k_iswa * inp_attn = build_attn_inp_k_iswa();

    // KV cache injection: fused target features from the encoder
    ASSERT_EMBD_OR_TOKEN(ubatch);
    if (ubatch.embd || ubatch.embd_row) {
        auto inp = std::make_unique<llm_graph_input_embd>(n_embd_inp);

        ggml_tensor * inp_target = build_inp_target_features(*this, *inp, n_embd_inp);
        cb(inp_target, "inp_target_features", -1);

        res->add_input(std::move(inp));

        // fuse the target features through the encoder
        ggml_tensor * inp_g = build_lora_mm(model.fc, inp_target, model.fc_s);
        inp_g = build_norm(inp_g, model.output_norm_enc, nullptr, LLM_NORM_RMS, -1);
        cb(inp_g, "inp_g_embeddings", -1);

        for (int il = 0; il < n_layer; ++il) {
            const auto & layer = model.layers[il];

            // main-track KV: kv_norm(wkv(main_x)) with rope on the trailing dims, same
            // rope parameters as the uncompressed layers in build_attention_impl
            ggml_tensor * kv = build_lora_mm(layer.wkv, inp_g);
            kv = build_norm(kv, layer.attn_kv_norm, nullptr, LLM_NORM_RMS, il);
            kv = ggml_reshape_3d(ctx0, kv, n_embd_head, 1, n_tokens);

            kv = ggml_rope_ext(ctx0, kv, inp_pos, nullptr, n_embd_head_rope, rope_type, 0,
                    freq_base, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
            kv = ggml_rope_set_offset(kv, n_embd_head_nope);
            cb(kv, "kv_injected", il);

            if (inp_attn->self_k_rot_swa[il]) {
                kv = llama_mul_mat_hadamard(ctx0, kv, inp_attn->self_k_rot_swa[il]);
            }
            ggml_build_forward_expand(gf, inp_attn->mctx->get_swa()->cpy_k(ctx0, kv, inp_attn->get_k_idxs_swa(), il));
        }

        res->t_embd = inp_g;

        ggml_build_forward_expand(gf, inp_g);
        return;
    }

    // tok_embd from the target model (shared via ctx_other)
    auto * tok_embd = model.tok_embd;
    if (tok_embd == nullptr) {
        GGML_ASSERT(cparams.ctx_other != nullptr);
        const auto * model_other = llama_get_model(cparams.ctx_other);

        GGML_ASSERT(model_other->tok_embd != nullptr && "DSpark decoder requires the target model's token embeddings");
        tok_embd = cparams.tok_embd_dev ? cparams.tok_embd_dev : model_other->tok_embd;
    }

    auto inp = std::make_unique<llm_graph_input_embd>(n_embd);

    inp->tokens = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tokens);
    ggml_set_input(inp->tokens);

    ggml_tensor * inp_tokens = inp->tokens;

    ggml_tensor * inpL = ggml_get_rows(ctx0, tok_embd, inp->tokens);
    cb(inpL, "inp_noise_embd", -1);

    res->add_input(std::move(inp));

    const int64_t hc = hparams.dsv4_hc_mult;
    inpL = ggml_reshape_3d(ctx0, inpL, n_embd, 1, n_tokens);
    inpL = ggml_repeat_4d(ctx0, inpL, n_embd, hc, n_tokens, 1);
    cb(inpL, "hc_init", -1);

    for (int il = 0; il < n_layer; ++il) {
        const auto & layer = model.layers[il];

        ggml_tensor * residual = inpL;
        hc_pre attn_hc = build_hc_pre(inpL,
                layer.hc_attn_fn,
                layer.hc_attn_scale,
                layer.hc_attn_base,
                il);
        ggml_tensor * cur = attn_hc.cur;
        cb(cur, "hc_attn_pre", il);

        cur = build_norm(cur, layer.attn_norm, nullptr, LLM_NORM_RMS, il);
        cb(cur, "attn_norm", il);

        cur = build_attention(inp_attn, cur, inp_pos, il);

        inpL = build_hc_post(cur, residual, attn_hc.post, attn_hc.comb, il);
        cb(inpL, "hc_attn_post", il);

        residual = inpL;
        hc_pre ffn_hc = build_hc_pre(inpL,
                layer.hc_ffn_fn,
                layer.hc_ffn_scale,
                layer.hc_ffn_base,
                il);
        cur = ffn_hc.cur;
        cb(cur, "hc_ffn_pre", il);

        cur = build_norm(cur, layer.ffn_norm, nullptr, LLM_NORM_RMS, il);
        cb(cur, "ffn_norm", il);

        ggml_tensor * moe_out = build_moe_ffn(cur,
                layer.ffn_gate_inp,
                layer.ffn_up_exps,
                layer.ffn_gate_exps,
                layer.ffn_down_exps,
                layer.ffn_exp_probs_b,
                n_expert, hparams.n_expert_used(),
                LLM_FFN_SILU, hparams.expert_weights_norm,
                hparams.expert_weights_scale,
                (llama_expert_gating_func_type) hparams.expert_gating_func,
                il);
        cb(moe_out, "ffn_moe_out", il);

        ggml_tensor * ffn_shexp = build_ffn(cur,
                layer.ffn_up_shexp, nullptr, nullptr,
                layer.ffn_gate_shexp, nullptr, nullptr,
                layer.ffn_down_shexp, nullptr, nullptr,
                nullptr, LLM_FFN_SILU, LLM_FFN_PAR, il);
        cb(ffn_shexp, "ffn_shexp", il);

        cur = ggml_add(ctx0, moe_out, ffn_shexp);
        cb(cur, "ffn_out", il);

        inpL = build_hc_post(cur, residual, ffn_hc.post, ffn_hc.comb, il);
        cb(inpL, "l_out", il);
    }

    ggml_tensor * cur = build_hc_head(inpL, model.hc_head_fn, model.hc_head_scale, model.hc_head_base);
    cb(cur, "hc_head", -1);

    // confidence head input: the reference scores the pre-norm collapsed hidden state
    res->t_embd = cur;

    cur = build_norm(cur, model.output_norm, nullptr, LLM_NORM_RMS, -1);
    cb(cur, "result_norm", -1);

    // lm_head from the target model (shared via ctx_other)
    auto * output   = model.output;
    auto * output_s = model.output_s;
    if (output == nullptr) {
        GGML_ASSERT(cparams.ctx_other != nullptr);
        const auto * model_other = llama_get_model(cparams.ctx_other);
        GGML_ASSERT((cparams.output_dev != nullptr || model_other->output != nullptr) && "DSpark decoder requires the target model's output projection");
        output   = cparams.output_dev ? cparams.output_dev : model_other->output;
        output_s = cparams.output_s_dev ? cparams.output_s_dev : model_other->output_s;
    }

    cur = build_lora_mm(output, cur, output_s);
    cb(cur, "result_output", -1);
    res->t_logits = cur;

    if (model.dspark_markov_w1) {
        build_dspark_markov_head(*this, model, inp_tokens);
    }
}

// DeepSeek-V4.1 DSpark decoder (mtp.0..2), dual-mode by batch type like graph_dsv4:
//   * embd batch  -> writes every stage's kv_norm(wkv(main_proj(target features))) into its window ring
//   * token batch -> [anchor, noise...] block through the stages, single-pass mHC, no per-head q norm
// window of a block = window of its first query, see n_swa

llama_model_dflash::graph_dsv41::graph_dsv41(const llm_graph_params & params) :
    llama_model_deepseek41::graph(params, no_build{}) {
    const int64_t n_embd_inp       = hparams.n_embd_inp_enc();
    const int64_t n_embd_head      = hparams.n_embd_head_k();
    const int64_t n_embd_head_rope = hparams.n_rot();
    const int64_t n_embd_head_nope = n_embd_head - n_embd_head_rope;

    GGML_ASSERT(hparams.dsv4_hc_single_pass);

    ggml_tensor * inp_pos = build_inp_pos();

    llm_graph_input_attn_k_iswa * inp_attn = build_attn_inp_k_iswa();

    // ratio-0 layers: plain rope at rope_theta, no YaRN (original_seq_len 0)
    const auto rope = [&](ggml_tensor * t) {
        t = ggml_rope_ext(ctx0, t, inp_pos, nullptr, n_embd_head_rope, rope_type, 0,
                freq_base, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
        return ggml_rope_set_offset(t, n_embd_head_nope);
    };

    ASSERT_EMBD_OR_TOKEN(ubatch);
    if (ubatch.embd || ubatch.embd_row) {
        auto inp = std::make_unique<llm_graph_input_embd>(n_embd_inp);

        ggml_tensor * inp_target = build_inp_target_features(*this, *inp, n_embd_inp);
        cb(inp_target, "inp_target_features", -1);

        res->add_input(std::move(inp));

        ggml_tensor * inp_g = build_lora_mm(model.fc, inp_target, model.fc_s);
        inp_g = build_norm(inp_g, model.output_norm_enc, nullptr, LLM_NORM_RMS, -1);
        cb(inp_g, "main_x", -1);

        for (int il = 0; il < n_layer; ++il) {
            const auto & layer = model.layers[il];

            ggml_tensor * kv = build_lora_mm(layer.wkv, inp_g);
            kv = build_norm(kv, layer.attn_kv_norm, nullptr, LLM_NORM_RMS, il);
            kv = ggml_reshape_3d(ctx0, kv, n_embd_head, 1, n_tokens);
            kv = rope(kv);
            cb(kv, "kv_injected", il);

            if (inp_attn->self_k_rot_swa[il]) {
                kv = llama_mul_mat_hadamard(ctx0, kv, inp_attn->self_k_rot_swa[il]);
            }
            ggml_build_forward_expand(gf, inp_attn->mctx->get_swa()->cpy_k(ctx0, kv, inp_attn->get_k_idxs_swa(), il));
        }

        res->t_embd = inp_g;

        ggml_build_forward_expand(gf, inp_g);
        return;
    }

    auto * tok_embd = model.tok_embd;
    if (tok_embd == nullptr) {
        GGML_ASSERT(cparams.ctx_other != nullptr);
        const auto * model_other = llama_get_model(cparams.ctx_other);
        GGML_ASSERT(model_other->tok_embd != nullptr && "DSpark decoder requires the target model's token embeddings");
        tok_embd = cparams.tok_embd_dev ? cparams.tok_embd_dev : model_other->tok_embd;
    }

    auto inp = std::make_unique<llm_graph_input_embd>(n_embd);

    inp->tokens = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tokens);
    ggml_set_input(inp->tokens);

    ggml_tensor * inp_tokens = inp->tokens;

    ggml_tensor * inpL = ggml_get_rows(ctx0, tok_embd, inp->tokens);
    cb(inpL, "inp_noise_embd", -1);

    res->add_input(std::move(inp));

    const int64_t hc            = hparams.dsv4_hc_mult;
    const int64_t n_groups      = hparams.dsv4_o_group_count;
    const int64_t n_heads_group = n_head / n_groups;
    const int64_t o_lora_rank   = hparams.dsv4_o_lora_rank;
    const int64_t o_group_dim   = n_heads_group*n_embd_head;
    const float   kq_scale      = 1.0f/sqrtf(float(n_embd_head));

    GGML_ASSERT(n_embd_head == n_embd_head_v);
    GGML_ASSERT(n_head % n_groups == 0);

    inpL = ggml_reshape_3d(ctx0, inpL, n_embd, 1, n_tokens);
    inpL = ggml_repeat_4d(ctx0, inpL, n_embd, hc, n_tokens, 1);
    cb(inpL, "hc_init", -1);

    // the whole block shares the mask row of its first query (the anchor)
    inp_attn->self_attn_mask_swa.block_uniform = true;

    ggml_tensor * pre_prev = nullptr;

    for (int il = 0; il < n_layer; ++il) {
        const auto & layer = model.layers[il];

        ggml_tensor * residual = inpL;
        const hc_mixes attn_mix = build_hc_mixes(inpL, layer.hc_attn_fn, layer.hc_attn_scale, layer.hc_attn_base, il);

        ggml_tensor * cur;
        if (pre_prev == nullptr) {
            // identity pre-mix of the first stage: copy 0
            cur = ggml_cont(ctx0, ggml_view_2d(ctx0, inpL, n_embd, n_tokens, inpL->nb[2], 0));
        } else {
            cur = build_hc_pre(inpL, pre_prev, il);
        }
        cb(cur, "hc_attn_pre", il);

        cur = build_norm(cur, layer.attn_norm, nullptr, LLM_NORM_RMS, il);
        cb(cur, "attn_norm", il);

        // non-causal draft context: block queries see the main-KV ring plus every block key
        {
            ggml_tensor * qr = build_lora_mm(layer.wq_a, cur);
            qr = build_norm(qr, layer.attn_q_a_norm, nullptr, LLM_NORM_RMS, il);
            cb(qr, "qr_norm", il);

            ggml_tensor * q = build_lora_mm(layer.wq_b, qr);
            q = ggml_reshape_3d(ctx0, q, n_embd_head, n_head, n_tokens);
            q = rope(q);
            cb(q, "q", il);

            ggml_tensor * kv = build_lora_mm(layer.wkv, cur);
            kv = build_norm(kv, layer.attn_kv_norm, nullptr, LLM_NORM_RMS, il);
            kv = ggml_reshape_3d(ctx0, kv, n_embd_head, 1, n_tokens);
            kv = rope(kv);
            cb(kv, "kv", il);

            ggml_tensor * out = build_attn(inp_attn,
                    nullptr, nullptr, nullptr,
                    q, kv, kv,
                    nullptr, layer.attn_sinks, nullptr,
                    kq_scale, il);
            cb(out, "attn_raw", il);

            out = ggml_reshape_3d(ctx0, out, n_embd_head, n_head, n_tokens);
            out = ggml_rope_ext_back(ctx0, out, inp_pos, nullptr, n_embd_head_rope, rope_type, 0,
                    freq_base, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
            out = ggml_rope_set_offset(out, n_embd_head_nope);
            cb(out, "attn_derope", il);

            out = ggml_reshape_3d(ctx0, out, o_group_dim, n_groups, n_tokens);
            out = ggml_permute(ctx0, out, 0, 2, 1, 3);
            ggml_tensor * oa = ggml_mul_mat(ctx0, ggml_reshape_3d(ctx0, layer.wo_a, layer.wo_a->ne[0], o_lora_rank, n_groups), out);
            cb(oa, "attn_wo_a", il);
            oa = ggml_permute(ctx0, oa, 0, 2, 1, 3);
            oa = ggml_cont_2d(ctx0, oa, o_lora_rank*n_groups, n_tokens);

            cur = build_lora_mm(layer.wo_b, oa);
            cb(cur, "attn_out", il);
        }

        inpL = build_hc_post(cur, residual, attn_mix.post, attn_mix.comb, il);
        cb(inpL, "hc_attn_post", il);

        residual = inpL;
        const hc_mixes ffn_mix = build_hc_mixes(inpL, layer.hc_ffn_fn, layer.hc_ffn_scale, layer.hc_ffn_base, il);
        pre_prev = ffn_mix.pre;

        cur = build_hc_pre(inpL, attn_mix.pre, il);
        cb(cur, "hc_ffn_pre", il);

        cur = build_norm(cur, layer.ffn_norm, nullptr, LLM_NORM_RMS, il);
        cb(cur, "ffn_norm", il);

        ggml_tensor * moe_out = build_moe_ffn(cur,
                layer.ffn_gate_inp,
                layer.ffn_up_exps,
                layer.ffn_gate_exps,
                layer.ffn_down_exps,
                layer.ffn_exp_probs_b,
                n_expert, hparams.n_expert_used(),
                LLM_FFN_SILU, hparams.expert_weights_norm,
                hparams.expert_weights_scale,
                (llama_expert_gating_func_type) hparams.expert_gating_func,
                il);
        cb(moe_out, "ffn_moe_out", il);

        ggml_tensor * ffn_shexp = build_ffn(cur,
                layer.ffn_up_shexp, nullptr, nullptr,
                layer.ffn_gate_shexp, nullptr, nullptr,
                layer.ffn_down_shexp, nullptr, nullptr,
                nullptr, LLM_FFN_SILU, LLM_FFN_PAR, il);
        cb(ffn_shexp, "ffn_shexp", il);

        cur = ggml_add(ctx0, moe_out, ffn_shexp);
        cb(cur, "ffn_out", il);

        inpL = build_hc_post(cur, residual, ffn_mix.post, ffn_mix.comb, il);

        ggml_tensor * l_out = ggml_reshape_2d(ctx0, inpL, n_embd*hc, n_tokens);
        cb(l_out, "l_out", il);
        ggml_build_forward_expand(gf, l_out);
    }

    // no hc_head: collapse with the last FFN's pre-mix
    ggml_tensor * cur = build_hc_pre(inpL, pre_prev, -1);
    cb(cur, "hc_out", -1);

    // confidence head takes the un-normed collapsed state
    res->t_embd = cur;

    cur = build_norm(cur, model.output_norm, nullptr, LLM_NORM_RMS, -1);
    cb(cur, "result_norm", -1);

    auto * output   = model.output;
    auto * output_s = model.output_s;
    if (output == nullptr) {
        GGML_ASSERT(cparams.ctx_other != nullptr);
        const auto * model_other = llama_get_model(cparams.ctx_other);
        GGML_ASSERT((cparams.output_dev != nullptr || model_other->output != nullptr) && "DSpark decoder requires the target model's output projection");
        output   = cparams.output_dev ? cparams.output_dev : model_other->output;
        output_s = cparams.output_s_dev ? cparams.output_s_dev : model_other->output_s;
    }

    cur = build_lora_mm(output, cur, output_s);
    cb(cur, "result_output", -1);
    res->t_logits = cur;

    if (model.dspark_markov_w1) {
        build_dspark_markov_head(*this, model, inp_tokens);
    }
}

// Mistral Large 4 DSpark, dual-mode like graph_dsv41:
// - embd batch: write latent K of target_norm(fc(features)) to the cache, no attn norm
// - token batch: decode [anchor, mask_1, ...] block, non-causal
llama_model_dflash::graph_mistral_large4::graph_mistral_large4(const llm_graph_params & params) : llm_graph_context(params) {
    const int64_t n_embd_inp        = hparams.n_embd_inp_enc();
    const int64_t kv_lora_rank      = hparams.n_lora_kv;
    const int64_t n_embd_head_k_mla = hparams.n_embd_head_k_mla();
    const int64_t n_embd_head_v_mla = hparams.n_embd_head_v_mla();
    const int64_t n_embd_head_nope  = n_embd_head_k_mla - n_rot;

    const float kq_scale = 1.0f/sqrtf(float(n_embd_head_k_mla));

    ggml_tensor * inp_pos = build_inp_pos();

    llm_graph_input_attn_k_iswa * inp_attn = build_attn_inp_k_iswa();

    // no LeRoPE in the draft
    const auto rope = [&](ggml_tensor * t) {
        return ggml_rope_ext(ctx0, t, inp_pos, nullptr, n_rot, rope_type, n_ctx_orig, freq_base, freq_scale,
                ext_factor, attn_factor, beta_fast, beta_slow);
    };

    const auto build_kv = [&](ggml_tensor * x, int il) -> std::pair<ggml_tensor *, ggml_tensor *> {
        const auto & layer = model.layers[il];

        ggml_tensor * kv_cmpr_pe = ggml_mul_mat(ctx0, layer.wkv_a_mqa, x);
        cb(kv_cmpr_pe, "kv_cmpr_pe", il);

        ggml_tensor * kv_cmpr = ggml_view_2d(ctx0, kv_cmpr_pe, kv_lora_rank, n_tokens,
                ggml_row_size(kv_cmpr_pe->type, kv_lora_rank + n_rot), 0);
        kv_cmpr = build_norm(kv_cmpr, layer.attn_kv_a_norm, nullptr, LLM_NORM_RMS, il);
        kv_cmpr = ggml_reshape_3d(ctx0, kv_cmpr, kv_lora_rank, 1, n_tokens);
        cb(kv_cmpr, "kv_cmpr", il);

        ggml_tensor * k_pe = ggml_view_3d(ctx0, kv_cmpr_pe, n_rot, 1, n_tokens,
                ggml_row_size(kv_cmpr_pe->type, kv_lora_rank + n_rot),
                ggml_row_size(kv_cmpr_pe->type, kv_lora_rank + n_rot),
                ggml_row_size(kv_cmpr_pe->type, kv_lora_rank));
        k_pe = rope(k_pe);
        cb(k_pe, "k_pe", il);

        return { ggml_concat(ctx0, kv_cmpr, k_pe, 0), kv_cmpr };
    };

    ASSERT_EMBD_OR_TOKEN(ubatch);
    if (ubatch.embd || ubatch.embd_row) {
        auto inp = std::make_unique<llm_graph_input_embd>(n_embd_inp);

        ggml_tensor * inp_target = build_inp_target_features(*this, *inp, n_embd_inp);
        cb(inp_target, "inp_target_features", -1);

        res->add_input(std::move(inp));

        ggml_tensor * inp_g = build_lora_mm(model.fc, inp_target, model.fc_s);
        inp_g = build_norm(inp_g, model.output_norm_enc, nullptr, LLM_NORM_RMS, -1);
        cb(inp_g, "main_x", -1);

        for (int il = 0; il < n_layer; ++il) {
            ggml_tensor * kv = build_kv(inp_g, il).first;
            cb(kv, "kv_injected", il);

            if (inp_attn->self_k_rot_swa[il]) {
                kv = llama_mul_mat_hadamard(ctx0, kv, inp_attn->self_k_rot_swa[il]);
            }
            ggml_build_forward_expand(gf, inp_attn->mctx->get_swa()->cpy_k(ctx0, kv, inp_attn->get_k_idxs_swa(), il));
        }

        res->t_embd = inp_g;

        ggml_build_forward_expand(gf, inp_g);
        return;
    }

    auto * tok_embd = model.tok_embd;
    if (tok_embd == nullptr) {
        GGML_ASSERT(cparams.ctx_other != nullptr);
        const auto * model_other = llama_get_model(cparams.ctx_other);
        GGML_ASSERT(model_other->tok_embd != nullptr && "DSpark decoder requires the target model's token embeddings");
        tok_embd = cparams.tok_embd_dev ? cparams.tok_embd_dev : model_other->tok_embd;
    }

    auto inp = std::make_unique<llm_graph_input_embd>(n_embd);

    inp->tokens = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tokens);
    ggml_set_input(inp->tokens);

    ggml_tensor * inp_tokens = inp->tokens;

    res->add_input(std::move(inp));

    const int64_t n_blocks     = ubatch.n_seqs_unq;
    const int64_t block_drafts = n_blocks > 0 ? n_tokens / n_blocks : 0;

    ggml_tensor * inpL;
    if (block_drafts > 0 && n_tokens % n_blocks == 0 && block_drafts <= (int64_t) hparams.dflash_block_size) {
        // slot k > 0 uses mask row k - 1
        ggml_tensor * anchors = ggml_view_2d(ctx0, inp_tokens, 1, n_blocks, (size_t) block_drafts * inp_tokens->nb[0], 0);
        anchors = ggml_get_rows(ctx0, tok_embd, ggml_cont_1d(ctx0, anchors, n_blocks));
        inpL = ggml_reshape_3d(ctx0, anchors, n_embd, 1, n_blocks);
        if (block_drafts > 1) {
            ggml_tensor * masks = ggml_view_3d(ctx0, model.dspark_mask_embd, n_embd, block_drafts - 1, 1,
                    model.dspark_mask_embd->nb[1], model.dspark_mask_embd->nb[2], 0);
            masks = ggml_repeat_4d(ctx0, ggml_cast(ctx0, masks, GGML_TYPE_F32), n_embd, block_drafts - 1, n_blocks, 1);
            inpL = ggml_concat(ctx0, inpL, masks, 1);
        }
        inpL = ggml_reshape_2d(ctx0, inpL, n_embd, n_tokens);
    } else {
        // not a draft block (e.g. graph reserve)
        inpL = ggml_get_rows(ctx0, tok_embd, inp_tokens);
    }
    cb(inpL, "inp_noise_embd", -1);

    // the whole block shares the mask row of its first query (the anchor)
    inp_attn->self_attn_mask_swa.block_uniform = true;

    for (int il = 0; il < n_layer; ++il) {
        const auto & layer = model.layers[il];

        ggml_tensor * cur = build_norm(inpL, layer.attn_norm, nullptr, LLM_NORM_RMS, il);
        cb(cur, "attn_norm", il);

        {
            ggml_tensor * q = ggml_mul_mat(ctx0, layer.wq, cur);
            cb(q, "q", il);

            // {n_embd_head_nope, n_tokens, n_head}
            ggml_tensor * q_nope = ggml_view_3d(ctx0, q, n_embd_head_nope, n_head, n_tokens,
                    ggml_row_size(q->type, n_embd_head_k_mla),
                    ggml_row_size(q->type, n_embd_head_k_mla) * n_head, 0);
            q_nope = ggml_permute(ctx0, q_nope, 0, 2, 1, 3);

            // {kv_lora_rank, n_head, n_tokens}
            ggml_tensor * q_nope_absorbed = ggml_mul_mat(ctx0, layer.wk_b, q_nope);
            q_nope_absorbed = ggml_permute(ctx0, q_nope_absorbed, 0, 2, 1, 3);
            cb(q_nope_absorbed, "q_nope_absorbed", il);

            ggml_tensor * q_pe = ggml_view_3d(ctx0, q, n_rot, n_head, n_tokens,
                    ggml_row_size(q->type, n_embd_head_k_mla),
                    ggml_row_size(q->type, n_embd_head_k_mla) * n_head,
                    ggml_row_size(q->type, n_embd_head_nope));
            q_pe = rope(q_pe);
            cb(q_pe, "q_pe", il);

            ggml_tensor * Qcur = ggml_concat(ctx0, q_nope_absorbed, q_pe, 0);
            cb(Qcur, "Qcur", il);

            auto [Kcur, Vcur] = build_kv(cur, il);
            cb(Kcur, "Kcur", il);

            // apply wv_b after attn, so the K rotation is already undone
            ggml_tensor * out = build_attn(inp_attn,
                    nullptr, nullptr, nullptr,
                    Qcur, Kcur, Vcur,
                    nullptr, nullptr, nullptr,
                    kq_scale, il);
            cb(out, "attn_latent", il);

            // {kv_lora_rank, n_tokens, n_head} -> {n_embd_head_v_mla, n_tokens, n_head}
            out = ggml_reshape_3d(ctx0, out, kv_lora_rank, n_head, n_tokens);
            out = ggml_mul_mat(ctx0, layer.wv_b, ggml_permute(ctx0, out, 0, 2, 1, 3));
            out = ggml_cont_2d(ctx0, ggml_permute(ctx0, out, 0, 2, 1, 3), n_embd_head_v_mla*n_head, n_tokens);

            cur = build_lora_mm(layer.wo, out, layer.wo_s);
            cb(cur, "attn_out", il);
        }

        ggml_tensor * ffn_inp = ggml_add(ctx0, cur, inpL);
        cb(ffn_inp, "ffn_inp", il);

        cur = build_norm(ffn_inp, layer.ffn_norm, nullptr, LLM_NORM_RMS, il);
        cb(cur, "ffn_norm", il);

        cur = build_ffn(cur,
                layer.ffn_up,   nullptr, nullptr,
                layer.ffn_gate, nullptr, nullptr,
                layer.ffn_down, nullptr, nullptr,
                nullptr, LLM_FFN_SILU, LLM_FFN_PAR, il);
        cb(cur, "ffn_out", il);

        inpL = ggml_add(ctx0, cur, ffn_inp);
        cb(inpL, "l_out", il);
    }

    ggml_tensor * cur = build_norm(inpL, model.output_norm, nullptr, LLM_NORM_RMS, -1);
    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    auto * output   = model.output;
    auto * output_s = model.output_s;
    if (output == nullptr) {
        GGML_ASSERT(cparams.ctx_other != nullptr);
        const auto * model_other = llama_get_model(cparams.ctx_other);
        GGML_ASSERT((cparams.output_dev != nullptr || model_other->output != nullptr) && "DSpark decoder requires the target model's output projection");
        output   = cparams.output_dev ? cparams.output_dev : model_other->output;
        output_s = cparams.output_s_dev ? cparams.output_s_dev : model_other->output_s;
    }

    ggml_tensor * logits = build_lora_mm(output, cur, output_s);

    // softcap does not apply to the markov bias
    if (hparams.f_final_logit_softcapping) {
        logits = ggml_scale(ctx0, logits, 1.0f / hparams.f_final_logit_softcapping);
        logits = ggml_tanh(ctx0, logits);
        logits = ggml_scale(ctx0, logits, hparams.f_final_logit_softcapping);
    }
    cb(logits, "result_output", -1);
    res->t_logits = logits;

    if (model.dspark_markov_w1) {
        build_dspark_markov_head(*this, model, inp_tokens, cur);
    }
}

// Inkling2 DSpark markov head step: GRU-style recurrent cell over [state, w1[prev], hidden, context], its latent
// is projected to n_embd and scored by the target's lm head as a bias on the backbone logits, then softcapped.
// When shortlist_ids != nullptr, scores only the shortlisted rows of dspark_head_fold (via MUL_MAT_ID, fused by
// ggml-cuda dspark-head.cu with zero duplicate weight copies) using pre-gathered fold_bias_sl and base_sl.
// build_inkling2_latent: the recurrent step; updates state, returns the latent [rank, nb]
static ggml_tensor * build_inkling2_latent(llm_graph_context & g, const llama_model & model,
        ggml_tensor * prev, ggml_tensor * & state, ggml_tensor * hidden, ggml_tensor * context, bool fast_graph = false) {
    auto * ctx0 = g.ctx0;
    const int64_t rank = model.hparams.dspark_markov_rank;
    auto * joint = ggml_concat(ctx0, state, ggml_get_rows(ctx0, model.dspark_markov_w1, prev), 0);
    joint = ggml_concat(ctx0, joint, ggml_concat(ctx0, hidden, context, 0), 0);
    auto * joint_raw = g.build_lora_mm(model.dspark_joint_proj, joint);
    auto * joint_b   = ggml_add(ctx0, joint_raw, model.dspark_joint_proj_b);
    const auto chunk = [&](int64_t j) {
        return ggml_cont(ctx0, ggml_view_2d(ctx0, joint_b, rank, joint_b->ne[1], joint_b->nb[1], j*rank*joint_b->nb[0]));
    };
    auto * gate      = ggml_sigmoid(ctx0, chunk(0));
    auto * candidate = ggml_tanh(ctx0, chunk(1));
    state = ggml_add(ctx0, candidate, ggml_mul(ctx0, gate, ggml_sub(ctx0, state, candidate)));
    auto * latent     = ggml_tanh(ctx0, chunk(2));
    if (fast_graph) {
        // Keep the GRU update run contiguous in cgraph so ggml-cuda dspark-head.cu fuses it into 1 launch.
        ggml_build_forward_expand(g.gf, state);
        ggml_build_forward_expand(g.gf, latent);
    }
    return latent;
}

// INKDEPTH (LLAMA_DSPARK_CAND=C, opt-in): score the markov bias only on the base logits' top C candidates
// [C, nb] (cand) of this slot; returns the softcapped candidate logits [C, nb]. Rows come from the folded head, so the
// slot reads C rows instead of the whole [rank, n_vocab] fold.
static ggml_tensor * build_inkling2_head_cand(llm_graph_context & g, const llama_model & model, const llama_model & target,
        ggml_tensor * prev, ggml_tensor * & state, ggml_tensor * hidden, ggml_tensor * base, ggml_tensor * context,
        ggml_tensor * cand) {
    GGML_UNUSED(target);
    auto * ctx0 = g.ctx0;
    const int64_t C  = cand->ne[0];
    const int64_t nb = cand->ne[1];
    auto * latent = build_inkling2_latent(g, model, prev, state, hidden, context);
    auto * flat   = ggml_reshape_1d(ctx0, cand, C*nb);
    GGML_ASSERT(model.dspark_head_fold && model.dspark_head_fold_b);
    auto * rows = ggml_get_rows(ctx0, model.dspark_head_fold, flat);                            // [rank, C*nb]
    rows = ggml_reshape_3d(ctx0, rows, rows->ne[0], C, nb);
    ggml_tensor * bias = ggml_mul_mat(ctx0, rows, ggml_reshape_3d(ctx0, latent, latent->ne[0], 1, nb)); // [C, 1, nb]
    auto * fb = model.dspark_head_fold_b;
    bias = ggml_add(ctx0, ggml_reshape_2d(ctx0, bias, C, nb),
            ggml_reshape_2d(ctx0, ggml_get_rows(ctx0, ggml_reshape_2d(ctx0, fb, 1, fb->ne[0]), flat), C, nb));
    auto * bv = ggml_reshape_2d(ctx0, ggml_get_rows(ctx0, ggml_reshape_3d(ctx0, base, 1, base->ne[0], nb), cand), C, nb);
    auto * logits = ggml_add(ctx0, bv, bias);
    const float cap = model.hparams.f_final_logit_softcapping;
    return ggml_scale(ctx0, ggml_tanh(ctx0, ggml_scale(ctx0, logits, 1.0f/cap)), cap);
}

static ggml_tensor * build_inkling2_head(llm_graph_context & g, const llama_model & model, const llama_model & target,
        ggml_tensor * prev, ggml_tensor * & state, ggml_tensor * hidden, ggml_tensor * base, ggml_tensor * context,
        ggml_tensor * shortlist_ids = nullptr, ggml_tensor * fold_bias_sl = nullptr, bool fast_graph = false) {
    auto * ctx0 = g.ctx0;
    auto * latent = build_inkling2_latent(g, model, prev, state, hidden, context, fast_graph);
    // folded head (lm_head . hidden_out, precomputed): reads [rank, n_vocab] instead of the whole lm head per step
    static const bool use_fold = [] { const char * e = getenv("LLAMA_DSPARK_HEAD_FOLD"); return !e || atoi(e) != 0; }();
    ggml_tensor * bias = nullptr;
    if (use_fold && model.dspark_head_fold) {
        if (shortlist_ids != nullptr && fold_bias_sl != nullptr) {
            const int64_t n_sel = shortlist_ids->ne[0];
            const int64_t nb    = latent->ne[1];
            ggml_tensor * fold_rows = ggml_reshape_3d(ctx0, model.dspark_head_fold,
                    model.dspark_head_fold->ne[0], 1, model.dspark_head_fold->ne[1]);
            ggml_tensor * ids_b = ggml_view_2d(ctx0, shortlist_ids, n_sel, 1, shortlist_ids->nb[1], 0);
            if (nb > 1) {
                ids_b->ne[1] = nb; // broadcast shortlist ids across sequences
                ids_b->nb[1] = 0;
            }
            ggml_tensor * lat_3d = ggml_reshape_3d(ctx0, latent, latent->ne[0], 1, nb);
            bias = ggml_reshape_2d(ctx0, ggml_mul_mat_id(ctx0, fold_rows, lat_3d, ids_b), n_sel, nb);
            ggml_prec_set_acc(bias, GGML_PREC_F32);
            bias = ggml_add(ctx0, bias, fold_bias_sl);
        } else {
            bias = g.build_lora_mm(model.dspark_head_fold, latent);
            ggml_prec_set_acc(bias, GGML_PREC_F32);
            bias = ggml_add(ctx0, bias, model.dspark_head_fold_b);
        }
    } else {
        auto * correction = ggml_add(ctx0, g.build_lora_mm(model.dspark_hidden_out, latent), model.dspark_hidden_out_b);
        bias = build_target_head(g, target, correction);
        ggml_prec_set_acc(bias, GGML_PREC_F32);
    }
    if (bias->ne[0] != base->ne[0]) {
        bias = ggml_cont(ctx0, ggml_view_2d(ctx0, bias, base->ne[0], bias->ne[1], bias->nb[1], 0));
    }
    auto * logits = ggml_add(ctx0, base, bias);
    const float cap = model.hparams.f_final_logit_softcapping;
    return ggml_scale(ctx0, ggml_tanh(ctx0, ggml_scale(ctx0, logits, 1.0f/cap)), cap);
}

// token input of an Inkling2 draft block; the context feature rows (embd_state) are only read when the batch has them
// (warmup / backbone-only batches carry none), and a graph is never reused across the two kinds
class llm_graph_input_inkling2_draft : public llm_graph_input_embd_h {
public:
    llm_graph_input_inkling2_draft(int64_t n_embd, bool has_state) : llm_graph_input_embd_h(n_embd, n_embd), has_state(has_state) {}

    void set_input(const llama_ubatch * ubatch) override {
        if (noise && noise_src) {
            ggml_backend_tensor_set(noise, noise_src, 0, ggml_nbytes(noise));
        }
        if (has_state) {
            llm_graph_input_embd_h::set_input(ubatch);
            return;
        }
        GGML_ASSERT(ubatch->token);
        ggml_backend_tensor_set(tokens, ubatch->token, 0, ubatch->n_tokens*ggml_element_size(tokens));
    }

    bool can_reuse(const llm_graph_params & params) override {
        const bool state = params.ubatch.embd_state != nullptr || (params.ubatch.data && !params.ubatch.data->embd_state_row.empty());
        if (state != has_state || !params.ubatch.token || tokens->ne[0] != params.ubatch.n_tokens) {
            return false;
        }
        if ((params.cparams.dspark_noise != nullptr) != (noise != nullptr)) {
            return false;
        }
        if (has_state && !llm_graph_input_embd_h::can_reuse(params)) {
            return false;
        }
        // [T5-IDLE] H4: refresh noise pointer on graph reuse (dspark_noise buffer may reallocate or update per round)
        if (noise != nullptr) {
            noise_src = params.cparams.dspark_noise;
        }
        return true;
    }

    const bool has_state;
    // INKSPEC sampled walk: Gumbel noise F32 [K, n_blocks, walk], copied from the context at set_input
    ggml_tensor * noise = nullptr;
    const float * noise_src = nullptr;
};

// Inkling2 DSpark (#32218, greedy path):
// - embd batch: mix the target features per draft layer (softmax fuse weights), write context K/V to the cache,
//   output the f_rnn mixture (h_nextn) that the driver keeps per position as the markov head's context
// - token batch: decode the [anchor, mask_1, ...] block non-causally, then walk the markov head over the block
//   slots with the first-maximum token of each slot as the next slot's previous token
llama_model_dflash::graph_inkling2::graph_inkling2(const llm_graph_params & params) : llm_graph_context(params) {
    auto * positions = build_inp_pos();
    auto * attn = build_attn_inp_kv_iswa();
    const int64_t rank    = hparams.dspark_markov_rank;
    const int64_t ntarget = model.target_layer_ids.size();
    const auto mix = [&](ggml_tensor * features, int row, ggml_tensor * norm) {
        auto * weights = ggml_soft_max(ctx0, ggml_view_1d(ctx0, model.dspark_fuse, ntarget, row*model.dspark_fuse->nb[1]));
        auto * x = ggml_reshape_3d(ctx0, features, n_embd, ntarget, n_tokens);
        x = ggml_cont(ctx0, ggml_permute(ctx0, x, 1, 0, 2, 3));
        x = ggml_sum_rows(ctx0, ggml_mul(ctx0, x, weights));
        return build_norm(ggml_reshape_2d(ctx0, x, n_embd, n_tokens), norm, nullptr, LLM_NORM_RMS, row == n_layer ? -1 : row);
    };

    static const bool fast_graph = [] { const char * e = getenv("LLAMA_DSPARK_FAST_GRAPH"); return !e || atoi(e) != 0; }();
    static const bool use_shortlist_env = [] { const char * e = getenv("LLAMA_DSPARK_SHORTLIST"); return !e || atoi(e) != 0; }();
    static const bool use_fold_env = [] { const char * e = getenv("LLAMA_DSPARK_HEAD_FOLD"); return !e || atoi(e) != 0; }();

    ASSERT_EMBD_OR_TOKEN(ubatch);
    if (ubatch.embd || ubatch.embd_row) {
        auto inp = std::make_unique<llm_graph_input_embd>(hparams.n_embd_inp_enc());
        auto * features = build_inp_target_features(*this, *inp, hparams.n_embd_inp_enc());
        res->add_input(std::move(inp));
        for (int il = 0; il < n_layer; ++il) {
            const auto & l = model.layers[il];
            const int64_t hd = hparams.n_embd_head_k(il);
            const int64_t nk = hparams.n_head_kv(il);
            auto * context = mix(features, il, l.dflare_norm);
            cb(context, "dspark_context", il);
            auto * k_mm = build_lora_mm(l.attn_k_ctx, context);
            auto * v_mm = build_lora_mm(l.attn_v_ctx, context);
            if (fast_graph && (n_tokens == 1 || (n_tokens >= 5 && n_tokens <= 8))) {
                // Keep k_ctx and v_ctx adjacent after dflare_norm so INKGLUE NORMQ/MMGV fuses both in one launch.
                ggml_build_forward_expand(gf, k_mm);
                ggml_build_forward_expand(gf, v_mm);
            }
            auto * k = ggml_reshape_3d(ctx0, k_mm, hd, nk, n_tokens);
            auto * v = ggml_reshape_3d(ctx0, v_mm, hd, nk, n_tokens);
            k = build_norm(k, l.attn_k_ctx_norm, nullptr, LLM_NORM_RMS, il);
            k = build_rope(k, positions, il);
            const bool swa = hparams.is_swa(il);
            if (!swa && attn->self_sj_kvarn_desc != nullptr) {
                // INKKV: SJ-KVaRN full-attention half, 128-wide heads stored as 256-wide pairs
                build_sj_pair_store(attn, k, v, il);
                continue;
            }
            const auto * kv = swa ? attn->mctx->get_swa() : attn->mctx->get_base();
            auto * k_rot = swa ? attn->self_k_rot_swa[il] : attn->self_k_rot[il];
            auto * v_rot = swa ? attn->self_v_rot_swa[il] : attn->self_v_rot[il];
            if (k_rot) {
                k = llama_mul_mat_hadamard(ctx0, k, k_rot);
            }
            if (v_rot) {
                v = llama_mul_mat_hadamard(ctx0, v, v_rot);
            }
            ggml_build_forward_expand(gf, kv->cpy_k(ctx0, k, swa ? attn->get_k_idxs_swa() : attn->get_k_idxs(), il));
            ggml_build_forward_expand(gf, kv->cpy_v(ctx0, v, swa ? attn->get_v_idxs_swa() : attn->get_v_idxs(), il));
        }
        res->t_embd = res->t_h_nextn = mix(features, n_layer, model.dspark_norm);
        cb(res->t_h_nextn, "dspark_f_rnn", -1);
        ggml_build_forward_expand(gf, res->t_h_nextn);
        return;
    }

    GGML_ASSERT(cparams.ctx_other);
    const auto * target = llama_get_model(cparams.ctx_other);
    GGML_ASSERT(target->tok_embd && target->tok_norm && (target->output || target->output_tier[0]));

    const bool has_state = ubatch.embd_state != nullptr || (ubatch.data && !ubatch.data->embd_state_row.empty());
    auto inp = std::make_unique<llm_graph_input_inkling2_draft>(n_embd, has_state);
    ggml_tensor * tokens = inp->tokens = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tokens);
    ggml_set_input(tokens);
    ggml_tensor * f_rnn = has_state ? (inp->h = build_inp_embd_state(inp.get(), n_embd)) : nullptr;
    // INKSPEC sampled walk (ids_out only; the slot row must hold state + id + K ids + K logits)
    const int64_t nb_s    = std::max<int64_t>(1, ubatch.n_seqs_unq);
    const int64_t block_s = n_tokens/nb_s;
    const int64_t walk_s  = cparams.dspark_walk > 0 ? std::min<int64_t>(block_s - 1, cparams.dspark_walk) : block_s - 1;
    const int64_t sk      = cparams.dspark_sample_k;
    const bool sampled = has_state && cparams.dspark_ids_out && sk > 0 && cparams.dspark_noise != nullptr && walk_s > 0 &&
            block_s <= (int64_t) hparams.dflash_block_size && hparams.dspark_markov_rank + 1 + 2*sk <= n_embd &&
            sk*nb_s*walk_s <= 64*16*64;
    ggml_tensor * noise = nullptr;
    if (sampled) {
        noise = inp->noise = ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, sk, nb_s, walk_s);
        ggml_set_input(noise);
        inp->noise_src = cparams.dspark_noise;
    }
    res->add_input(std::move(inp));

    // one block per sequence; the anchor is the target's normed token embedding, the other slots the mask embedding
    const int64_t nb    = std::max<int64_t>(1, ubatch.n_seqs_unq);
    const int64_t block = n_tokens/nb;
    GGML_ASSERT(block*nb == n_tokens);
    auto * ids = ggml_cont_1d(ctx0, ggml_view_2d(ctx0, tokens, 1, nb, block*tokens->nb[0], 0), nb);
    auto * anchors = ggml_get_rows(ctx0, cparams.tok_embd_dev ? cparams.tok_embd_dev : target->tok_embd, ids);
    anchors = ggml_mul(ctx0, ggml_rms_norm(ctx0, anchors, target->hparams.f_norm_rms_eps), target->tok_norm);
    auto * cur = ggml_reshape_3d(ctx0, anchors, n_embd, 1, nb);
    if (block > 1) {
        // [T5-IDLE] H3: skip redundant F32->F32 cast on dspark_mask_embd (LLAMA_DSPARK_MASK_GPU=0 restores cast)
        static const bool skip_noop_cast = [] {
            const char * e = getenv("LLAMA_DSPARK_MASK_GPU");
            return e == nullptr || atoi(e) != 0;
        }();
        ggml_tensor * mask_f32 = (skip_noop_cast && model.dspark_mask_embd->type == GGML_TYPE_F32)
            ? model.dspark_mask_embd
            : ggml_cast(ctx0, model.dspark_mask_embd, GGML_TYPE_F32);
        auto * masks = ggml_repeat_4d(ctx0, mask_f32, n_embd, block - 1, nb, 1);
        cur = ggml_concat(ctx0, cur, masks, 1);
    }
    cur = ggml_reshape_2d(ctx0, cur, n_embd, n_tokens);
    attn->self_attn_mask_swa.block_uniform = true;
    if (cparams.draft_attn_window > 0 && attn->mctx->get_base()->get_kv_size() < cparams.n_ctx_seq) {
        // DSPARKWIN: a windowed full-attention half uses the anchor's window for the whole block, as the SWA half
        attn->self_attn_mask.block_uniform = true;
    }
    for (int il = 0; il < n_layer; ++il) {
        const auto & l = model.layers[il];
        const int64_t hd = hparams.n_embd_head_k(il);
        auto * residual = cur;
        cur = build_norm(cur, l.attn_norm, nullptr, LLM_NORM_RMS, il);
        auto * q_mm = build_lora_mm(l.wq, cur);
        auto * k_mm = build_lora_mm(l.wk, cur);
        auto * v_mm = build_lora_mm(l.wv, cur);
        if (fast_graph && (n_tokens == 1 || (n_tokens >= 5 && n_tokens <= 8))) {
            // Keep wq, wk, wv adjacent after attn_norm so INKGLUE NORMQ/MMGV fuses all three with one Q8_1 quantize.
            ggml_build_forward_expand(gf, q_mm);
            ggml_build_forward_expand(gf, k_mm);
            ggml_build_forward_expand(gf, v_mm);
        }
        auto * q = ggml_reshape_3d(ctx0, q_mm, hd, hparams.n_head(il),    n_tokens);
        auto * k = ggml_reshape_3d(ctx0, k_mm, hd, hparams.n_head_kv(il), n_tokens);
        auto * v = ggml_reshape_3d(ctx0, v_mm, hd, hparams.n_head_kv(il), n_tokens);
        q = build_rope(build_norm(q, l.attn_q_norm, nullptr, LLM_NORM_RMS, il), positions, il);
        k = build_rope(build_norm(k, l.attn_k_norm, nullptr, LLM_NORM_RMS, il), positions, il);
        cur = build_attn(attn, l.wo, nullptr, nullptr, q, k, v, nullptr, nullptr, nullptr, 1.0f/sqrtf(hd), il);
        residual = ggml_add(ctx0, residual, cur);
        cur = build_norm(residual, l.ffn_norm, nullptr, LLM_NORM_RMS, il);
        cur = build_ffn(cur, l.ffn_up, nullptr, nullptr, l.ffn_gate, nullptr, nullptr,
                l.ffn_down, nullptr, nullptr, nullptr, LLM_FFN_SILU, LLM_FFN_PAR, il);
        cur = ggml_add(ctx0, residual, cur);
        cb(cur, "dspark_layer", il);
    }
    cur = build_norm(cur, model.output_norm, nullptr, LLM_NORM_RMS, -1);
    res->t_embd = cur;

    // the driver reads slots 1..n_max only (llama_set_dspark_walk); later slots carry the backbone logits, unused
    const int64_t walk = cparams.dspark_walk > 0 ? std::min<int64_t>(block - 1, cparams.dspark_walk) : block - 1;
    // ids_out: a walked slot carries its argmax id (as float, exact below 2^24) in state element `rank`, and the graph
    // returns no logits, so the driver skips the [n_vocab, block] copy and the host argmax
    const bool ids_out = cparams.dspark_ids_out && rank + 1 <= n_embd;

    if (!has_state || block > (int64_t) hparams.dflash_block_size) {
        // backbone logits only (warmup, graph reserve)
        auto * base = build_target_head(*this, *target, cur);
        ggml_prec_set_acc(base, GGML_PREC_F32);
        res->t_h_nextn = cur;
        res->t_logits = ggml_cont(ctx0, ggml_view_2d(ctx0, base, hparams.n_vocab_unpadded, n_tokens, base->nb[1], 0));
        ggml_build_forward_expand(gf, res->t_logits);
        return;
    }

    // Slice cur to ONLY the `walk` walked columns (cols 1..walk) when ids_out is on: skips scoring unused anchor
    // (col 0) and tail (cols walk+1..block-1) through the 490 MB target LM head.
    const bool slice_walk = fast_graph && ids_out && walk > 0 && walk < block;
    ggml_tensor * cur_base = cur;
    int64_t base_cols_per_seq = block;
    if (slice_walk) {
        if (nb == 1) {
            cur_base = ggml_view_2d(ctx0, cur, n_embd, walk, cur->nb[1], cur->nb[1]);
        } else {
            ggml_tensor * cur3 = ggml_reshape_3d(ctx0, cur, n_embd, block, nb);
            cur_base = ggml_reshape_2d(ctx0,
                    ggml_cont(ctx0, ggml_view_3d(ctx0, cur3, n_embd, walk, nb, cur3->nb[1], cur3->nb[2], cur3->nb[1])),
                    n_embd, walk * nb);
        }
        base_cols_per_seq = walk;
    }

    // DSpark Draft-Vocabulary Shortlist (when --spec-draft-vocab-map is active on ctx_dft):
    // Scores ONLY the `n_sel` shortlisted rows of BOTH target->output (base) AND dspark_head_fold (markov bias),
    // with zero duplicate weight copies for quantized target heads + full adaptive hot-slot support.
    // Strictly gated to CUDA buffers (never CPU drafter -ngld 0, which would allocate a huge MUL_MAT_ID workspace)
    // and bounded to nb <= 8 && cur_base->ne[1] <= 8 (avoids any 201K-expert host-sync path at --parallel > 8).
    auto tensor_on_cuda = [](const ggml_tensor * t) -> bool {
        if (!t || !t->buffer || !ggml_is_contiguous(t)) {
            return false;
        }
        auto * buft = ggml_backend_buffer_get_type(t->buffer);
        auto * dev  = ggml_backend_buft_get_device(buft);
        if (!dev || buft != ggml_backend_dev_buffer_type(dev)) {
            return false;
        }
        auto * reg = ggml_backend_dev_backend_reg(dev);
        return reg != nullptr && std::strcmp(ggml_backend_reg_name(reg), "CUDA") == 0;
    };
    // [HEADTIERS] a tiered target's compact shortlist head is keyed on its first tier (llama_context::init_draft_vocab)
    ggml_tensor * target_head = target->output ? target->output : target->output_tier[0];
    const bool has_compact = draft_vocab_compact != nullptr && draft_vocab_compact_src == target_head &&
            tensor_on_cuda(draft_vocab_compact);
    const bool target_head_direct = !has_compact && tensor_on_cuda(target->output) &&
            ggml_is_quantized(target->output->type) &&
            ggml_ai4_rate(target->output->type) == 0 && ggml_ait_rate(target->output->type) == 0 &&
            ggml_exl3_bits(target->output->type) == 0 && !ggml_type_is_exl3_nt(target->output->type) &&
            !(hadamard_rotations && hadamard_rotations->count(target->output));
    const bool use_shortlist = use_shortlist_env && ids_out && use_fold_env &&
            nb <= 8 && cur_base->ne[1] >= 1 && cur_base->ne[1] <= 8 && ggml_is_contiguous(cur_base) &&
            tensor_on_cuda(model.dspark_head_fold) && model.dspark_head_fold_b != nullptr &&
            draft_vocab_ids != nullptr && draft_vocab_ids->type == GGML_TYPE_I32 &&
            draft_vocab_ids->ne[0] > 0 && draft_vocab_ids->ne[0] < (int64_t) hparams.n_vocab_unpadded &&
            draft_vocab_ids->ne[1] == 1 && draft_vocab_ids->ne[2] == 1 && draft_vocab_ids->ne[3] == 1 &&
            ggml_is_contiguous(draft_vocab_ids) &&
            (!noise || draft_vocab_ids->ne[0] >= sk) &&
            (!target->output_s || ggml_nelements(target->output_s) == 1) &&
            (!loras || loras->empty()) &&
            (has_compact || target_head_direct);
    // [DRAFTVOCAB] engagement: once per context, on a decode graph with a shortlist loaded, say how the draft scores it
    if (draft_vocab_ids != nullptr && draft_vocab_warned != nullptr && !is_reserve) {
        const uint32_t bit = use_shortlist ? (has_compact ? 1u << 31 : 1u << 30) : 1u << 29;
        if ((draft_vocab_warned->fetch_or(bit) & bit) == 0) {
            if (use_shortlist) {
                LLAMA_LOG_WARN("%s: [DRAFTVOCAB] DSpark draft graph scores the shortlist: %s (n_sel %lld)\n", __func__,
                        has_compact ? "compact head" : "head rows by id", (long long) draft_vocab_ids->ne[0]);
            } else {
                LLAMA_LOG_WARN("%s: draft vocabulary shortlist not applied (dspark_graph: %s), the draft scores the full head; "
                        "logged once per context\n", __func__,
                        !(has_compact || target_head_direct) ? "no compact head for this target head and no direct head path"
                                                             : "graph conditions (env, head fold, batch shape, LoRA or head scale)");
            }
        }
    }

    ggml_tensor * base = nullptr;
    ggml_tensor * fold_bias_sl = nullptr;
    ggml_tensor * ids_2d = nullptr;
    if (use_shortlist) {
        const int64_t n_sel   = draft_vocab_ids->ne[0];
        const int64_t n_out_b = cur_base->ne[1];
        if (has_compact) {
            base = build_draft_vocab_compact(target_head, target->output_s, cur_base);
        } else {
            ggml_tensor * rows = ggml_reshape_3d(ctx0, target->output, target->output->ne[0], 1, target->output->ne[1]);
            if (n_out_b >= 1 && n_out_b <= 8 && ggml_is_contiguous(cur_base)) {
                ggml_tensor * ids_b = ggml_view_2d(ctx0, draft_vocab_ids, n_sel, 1, draft_vocab_ids->nb[1], 0);
                if (n_out_b > 1) {
                    ids_b->ne[1] = n_out_b; // broadcast id list across all walked columns
                    ids_b->nb[1] = 0;
                }
                ggml_tensor * x3 = ggml_reshape_3d(ctx0, cur_base, cur_base->ne[0], 1, n_out_b);
                base = ggml_reshape_2d(ctx0, ggml_mul_mat_id(ctx0, rows, x3, ids_b), n_sel, n_out_b);
            } else {
                for (int64_t c = 0; c < n_out_b; ++c) {
                    ggml_tensor * h_c = ggml_view_2d(ctx0, cur_base, cur_base->ne[0], 1, cur_base->nb[1], c * cur_base->nb[1]);
                    ggml_tensor * l_c = ggml_reshape_2d(ctx0, ggml_mul_mat_id(ctx0, rows, h_c, draft_vocab_ids), n_sel, 1);
                    base = base ? ggml_concat(ctx0, base, l_c, 1) : l_c;
                }
            }
            if (target->output_s) {
                base = ggml_mul(ctx0, base, target->output_s);
            }
        }
        ggml_prec_set_acc(base, GGML_PREC_F32);
        // Gather fold_bias ONCE before the Markov walk loop (indexed by shortlist position 0..n_sel-1)
        fold_bias_sl = ggml_reshape_1d(ctx0,
                ggml_get_rows(ctx0, ggml_reshape_2d(ctx0, model.dspark_head_fold_b, 1, model.dspark_head_fold_b->ne[0]), draft_vocab_ids),
                n_sel);
        ids_2d = ggml_reshape_2d(ctx0, draft_vocab_ids, 1, n_sel);
    } else {
        base = build_target_head(*this, *target, cur_base);
        ggml_prec_set_acc(base, GGML_PREC_F32);
    }

    auto * state  = ggml_fill(ctx0, ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, rank, nb), 0.0f);
    auto * states = ggml_pad(ctx0, state, n_embd - rank, 0, 0, 0);
    auto * logits = ids_out ? nullptr : ggml_cont(ctx0, ggml_view_2d(ctx0, base, base->ne[0], nb, block*base->nb[1], 0));
    const auto column = [&](ggml_tensor * t, int64_t stride_cols, int64_t i) {
        if (nb == 1 && fast_graph) {
            // Single-sequence decode: column i is already contiguous -> skip redundant cpy_scalar!
            return ggml_view_2d(ctx0, t, t->ne[0], 1, t->nb[1], i * t->nb[1]);
        }
        return ggml_cont(ctx0, ggml_view_2d(ctx0, t, t->ne[0], nb, stride_cols * t->nb[1], i * t->nb[1]));
    };
    auto * context  = column(f_rnn, block, 0);
    auto * prev = ids;
    // LLAMA_DSPARK_CAND=C (opt-in, sampled walk only, 0 = off): the base logits' top C per slot, one launch for the block
    // (folded head only: the lm-head fallback would need the head's scales/rotations, see build_lora_mm; not with the
    // draft-vocabulary shortlist or the walk-sliced base, whose base columns are not the full vocabulary per slot)
    static const int64_t n_cand_env = [] { const char * e = getenv("LLAMA_DSPARK_CAND"); return e ? (int64_t) atoi(e) : (int64_t) 0; }();
    static const bool fold_env = [] { const char * e = getenv("LLAMA_DSPARK_HEAD_FOLD"); return !e || atoi(e) != 0; }();
    const int64_t n_cand = noise && !use_shortlist && !slice_walk && model.dspark_head_fold && fold_env && n_cand_env >= sk &&
            n_cand_env < (int64_t) hparams.n_vocab_unpadded ? n_cand_env : 0;
    ggml_tensor * cand_all = nullptr;
    if (n_cand > 0) {
        cand_all = ggml_top_k(ctx0, ggml_cont(ctx0, ggml_view_2d(ctx0, base, hparams.n_vocab_unpadded, n_tokens, base->nb[1], 0)), n_cand); // I32 [C, n_tokens]
    }
    for (int64_t i = 1; i < block; ++i) {
        if (i > walk) {
            states = ggml_concat(ctx0, states, ggml_pad(ctx0, state, n_embd - rank, 0, 0, 0), 1);
            if (!ids_out) {
                logits = ggml_concat(ctx0, logits, column(base, block, i), 1);
            }
            continue;
        }
        if (noise && cand_all) {
            // sampled slot over the candidates: Gumbel-max over the top K of the C candidate logits
            auto * cid    = column(cand_all, block, i);                                                        // I32 [C, nb]
            auto * base_c = column(base, block, i);
            auto * lc     = build_inkling2_head_cand(*this, model, *target, prev, state, column(cur, block, i),
                    ggml_cont(ctx0, ggml_view_2d(ctx0, base_c, hparams.n_vocab_unpadded, nb, base_c->nb[1], 0)), context, cid);
            auto * sel  = ggml_cont(ctx0, ggml_top_k(ctx0, lc, sk));                                           // I32 [K, nb] into C
            auto * vals = ggml_reshape_2d(ctx0, ggml_get_rows(ctx0, ggml_reshape_3d(ctx0, lc, 1, n_cand, nb), sel), sk, nb);
            auto * cand = ggml_reshape_2d(ctx0, ggml_get_rows(ctx0, ggml_reshape_3d(ctx0, cid, 1, n_cand, nb), sel), sk, nb);
            auto * g    = ggml_view_2d(ctx0, noise, sk, nb, noise->nb[1], (i - 1)*noise->nb[2]);
            auto * pick = ggml_argmax(ctx0, ggml_add(ctx0, ggml_scale(ctx0, vals, 1.0f/cparams.dspark_sample_t), g)); // [nb]
            prev = ggml_reshape_1d(ctx0, ggml_get_rows(ctx0, ggml_reshape_3d(ctx0, cand, 1, sk, nb), ggml_reshape_2d(ctx0, pick, 1, nb)), nb);
            auto * row = ggml_concat(ctx0, state, ggml_reshape_2d(ctx0, ggml_cast(ctx0, prev, GGML_TYPE_F32), 1, nb), 0);
            row = ggml_concat(ctx0, row, ggml_cast(ctx0, cand, GGML_TYPE_F32), 0);
            row = ggml_concat(ctx0, row, vals, 0);
            states = ggml_concat(ctx0, states, ggml_pad(ctx0, row, n_embd - rank - 1 - 2*sk, 0, 0, 0), 1);
            continue;
        }
        ggml_tensor * base_i = column(base, base_cols_per_seq, slice_walk ? (i - 1) : i);
        ggml_tensor * hid_i  = column(cur, block, i);
        auto * col = build_inkling2_head(*this, model, *target, prev, state, hid_i, base_i, context,
                use_shortlist ? draft_vocab_ids : nullptr, fold_bias_sl, fast_graph);
        if (noise) {
            // sampled slot: Gumbel-max over the top K logits = one exact draw from softmax(logit/T) over those K
            ggml_tensor * lv = use_shortlist
                ? col
                : ggml_cont(ctx0, ggml_view_2d(ctx0, col, hparams.n_vocab_unpadded, nb, col->nb[1], 0));
            auto * cand_local = ggml_cont(ctx0, ggml_top_k(ctx0, lv, sk));                                              // I32 [K, nb]
            auto * vals = ggml_reshape_2d(ctx0, ggml_get_rows(ctx0, ggml_reshape_3d(ctx0, lv, 1, lv->ne[0], nb), cand_local), sk, nb);
            ggml_tensor * cand = use_shortlist
                ? ggml_reshape_2d(ctx0, ggml_get_rows(ctx0, ids_2d, ggml_reshape_1d(ctx0, cand_local, sk * nb)), sk, nb)
                : cand_local;
            auto * g    = ggml_view_2d(ctx0, noise, sk, nb, noise->nb[1], (i - 1)*noise->nb[2]);
            auto * pick = ggml_argmax(ctx0, ggml_add(ctx0, ggml_scale(ctx0, vals, 1.0f/cparams.dspark_sample_t), g)); // [nb]
            prev = ggml_reshape_1d(ctx0, ggml_get_rows(ctx0, ggml_reshape_3d(ctx0, cand, 1, sk, nb), ggml_reshape_2d(ctx0, pick, 1, nb)), nb);
            if (fast_graph) {
                // Keep head -> softcap -> top_k -> remap -> gumbel-max contiguous for dspark-head.cu fusion.
                ggml_build_forward_expand(gf, cand);
                ggml_build_forward_expand(gf, vals);
                ggml_build_forward_expand(gf, prev);
            }
            auto * row = ggml_concat(ctx0, state, ggml_reshape_2d(ctx0, ggml_cast(ctx0, prev, GGML_TYPE_F32), 1, nb), 0);
            row = ggml_concat(ctx0, row, ggml_cast(ctx0, cand, GGML_TYPE_F32), 0);
            row = ggml_concat(ctx0, row, vals, 0);
            states = ggml_concat(ctx0, states, ggml_pad(ctx0, row, n_embd - rank - 1 - 2*sk, 0, 0, 0), 1);
            continue;
        }
        // first maximum of the slot (the CUDA and CPU argmax both keep the lowest index on ties, like the host argmax)
        if (use_shortlist) {
            auto * argmax_sl = ggml_argmax(ctx0, col);
            prev = ggml_reshape_1d(ctx0, ggml_get_rows(ctx0, ids_2d, argmax_sl), nb);
        } else {
            prev = ggml_argmax(ctx0, ggml_cont(ctx0, ggml_view_2d(ctx0, col, hparams.n_vocab_unpadded, nb, col->nb[1], 0)));
        }
        if (fast_graph && ids_out) {
            ggml_build_forward_expand(gf, prev);
        }
        if (ids_out) {
            auto * id = ggml_reshape_2d(ctx0, ggml_cast(ctx0, prev, GGML_TYPE_F32), 1, nb);
            states = ggml_concat(ctx0, states, ggml_pad(ctx0, ggml_concat(ctx0, state, id, 0), n_embd - rank - 1, 0, 0, 0), 1);
        } else {
            states = ggml_concat(ctx0, states, ggml_pad(ctx0, state, n_embd - rank, 0, 0, 0), 1);
            logits = ggml_concat(ctx0, logits, col, 1);
        }
    }
    const auto block_order = [&](ggml_tensor * t) {
        t = ggml_reshape_3d(ctx0, t, t->ne[0], nb, block);
        return ggml_reshape_2d(ctx0, ggml_cont(ctx0, ggml_permute(ctx0, t, 0, 2, 1, 3)), t->ne[0], n_tokens);
    };
    res->t_h_nextn = block_order(states);
    cb(res->t_h_nextn, "dspark_chain_state", -1);
    ggml_build_forward_expand(gf, res->t_h_nextn);
    if (ids_out) {
        res->t_logits = nullptr;
        return;
    }
    logits = block_order(logits);
    res->t_logits = ggml_cont(ctx0, ggml_view_2d(ctx0, logits, hparams.n_vocab_unpadded, n_tokens, logits->nb[1], 0));
}

std::unique_ptr<llm_graph_context> llama_model_dflash::build_arch_graph(const llm_graph_params & params) const {
    switch (params.gtype) {
        case LLM_GRAPH_TYPE_ENCODER:
            return std::make_unique<graph<true>>(params);
        case LLM_GRAPH_TYPE_DEFAULT:
        case LLM_GRAPH_TYPE_DECODER:
            if (hparams.dflash_uses_generic_graph()) {
                return std::make_unique<graph<false>>(params);
            }
            if (hparams.dspark_markov_rank > 0) {
                return std::make_unique<graph_inkling2>(params);
            }
            if (hparams.n_lora_kv > 0) {
                return std::make_unique<graph_mistral_large4>(params);
            }
            if (hparams.dsv4_hc_mult > 0 && hparams.dsv4_hc_single_pass) {
                return std::make_unique<graph_dsv41>(params);
            }
            GGML_ASSERT(hparams.dsv4_hc_mult > 0);
            return std::make_unique<graph_dsv4>(params);
        default:
            GGML_ABORT("invalid graph type");
    };
}
