#include "../llama-head-tiers.h"
#include "models.h"

#include "../llama-pass-scale.h"
#include "../llama-ink-headloan.h"
#include "../llama-memory-hybrid-iswa.h"
#include "../llama-spec-leaf.h"
#include "../llama-impl.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

// [HEADTIERS] every map entry must name a row of the tiers (the graph's GET_ROWS does not check).
// Called from load_arch_data_post (shared with EXPMIX, below).
static void inkling2_check_output_tier_map(const llama_model_inkling2 & model) {
    const ggml_tensor * output_tier_map = model.output_tier_map;
    if (output_tier_map == nullptr || output_tier_map->buffer == nullptr) {
        return;
    }
    int64_t n_rows = 0;
    for (const ggml_tensor * t : model.output_tier) {
        n_rows += t ? t->ne[1] : 0;
    }
    std::vector<int32_t> m(ggml_nelements(output_tier_map));
    ggml_backend_tensor_get(output_tier_map, m.data(), 0, m.size() * sizeof(int32_t));
    for (size_t i = 0; i < m.size(); ++i) {
        if (m[i] < 0 || m[i] >= n_rows) {
            throw std::runtime_error("inkling2: output_tier_map[" + std::to_string(i) + "] = " + std::to_string(m[i]) +
                    " is outside the " + std::to_string(n_rows) + " tier rows");
        }
    }
}

void llama_model_inkling2::load_arch_hparams(llama_model_loader & ml) {
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, hparams.f_norm_rms_eps);
    ml.get_key(LLM_KV_ATTENTION_QK_CLIP,           hparams.f_qk_clip);
    ml.get_key(LLM_KV_ATTN_RES_BLOCK_SIZE,         hparams.attn_res_block_size);
    ml.get_key(LLM_KV_SHORTCONV_L_CACHE,           hparams.n_shortconv_l_cache);

    // relative-position bias, and the log-scaled positions of the full-attention layers
    ml.get_key(LLM_KV_ATTENTION_RELATIVE_LENGTH, hparams.n_relative);
    ml.get_key(LLM_KV_ATTENTION_RELATIVE_EXTENT, hparams.n_relative_extent);
    ml.get_key(LLM_KV_ATTENTION_RELATIVE_CLIP,   hparams.f_relative_clip);
    ml.get_key(LLM_KV_ATTENTION_LOG_SCALE_FLOOR, hparams.n_log_scale_floor);
    ml.get_key(LLM_KV_ATTENTION_LOG_SCALE_ALPHA, hparams.f_log_scale_alpha);

    // the embedding and output tensors are padded past the vocabulary
    ml.get_key(LLM_KV_VOCAB_SIZE,          hparams.n_vocab_padded);
    ml.get_key(LLM_KV_VOCAB_SIZE_UNPADDED, hparams.n_vocab_unpadded);

    // MoE
    ml.get_key_or_arr(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, hparams.n_ff_exp_arr, hparams.n_layer_all);

    ml.get_key(LLM_KV_ACTIVATION_SITU_BETA,        hparams.situ_beta);
    ml.get_key(LLM_KV_ACTIVATION_SITU_LINEAR_BETA, hparams.situ_linear_beta);
    ml.get_key(LLM_KV_EXPERT_WEIGHTS_SCALE,        hparams.expert_weights_scale, false);

    hparams.f_final_logit_softcapping = 0.0f;
    ml.get_key(LLM_KV_FINAL_LOGIT_SOFTCAPPING, hparams.f_final_logit_softcapping, false);

    // sliding window
    ml.get_key(LLM_KV_ATTENTION_SLIDING_WINDOW,         hparams.n_swa);
    ml.get_arr(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN, hparams.is_swa_impl);

    uint32_t n_pattern = 0;
    ml.get_arr_n(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN, n_pattern);

    if (n_pattern != hparams.n_layer() || !hparams.n_relative || !hparams.n_relative_extent || !hparams.n_swa ||
        !hparams.attn_res_block_size || !hparams.n_log_scale_floor || hparams.n_shortconv_l_cache < 2 ||
        hparams.n_shortconv_l_cache > 64 || hparams.n_relative_extent > INT32_MAX || hparams.n_swa > INT32_MAX ||
        !hparams.n_vocab_unpadded || hparams.n_vocab_unpadded > hparams.n_vocab_padded) {
        throw std::runtime_error("inkling2: invalid dimensions, vocabulary, or layer pattern");
    }

    // optional multi-window SWA + per-layer LSA metadata (absent in stock 5:1 GGUFs)
    for (uint32_t il = 0; il < hparams.n_layer(); ++il) {
        hparams.attn_mode_impl[il] = hparams.is_swa_impl[il] ? LLAMA_ATTN_MODE_SWA : LLAMA_ATTN_MODE_GLOBAL;
    }
    ml.get_key(LLM_KV_ATTENTION_SLIDING_WINDOW_MID, hparams.n_swa_mid, false);
    hparams.n_relative_extent_mid = hparams.n_relative_extent;
    ml.get_key(LLM_KV_ATTENTION_RELATIVE_EXTENT_MID, hparams.n_relative_extent_mid, false);
    if (!hparams.n_relative_extent_mid || hparams.n_relative_extent_mid > INT32_MAX) {
        throw std::runtime_error("inkling2: invalid relative_extent_mid");
    }
    {
        uint32_t v = 0;
        if (ml.get_key(LLM_KV_ATTENTION_LSA_KEEP_MIN, v, false)) { hparams.lsa_keep_min = (int32_t) v; }
        ml.get_key(LLM_KV_ATTENTION_LSA_KEEP_FRAC, hparams.lsa_keep_frac, false);
        if (ml.get_key(LLM_KV_ATTENTION_LSA_KEEP_MAX, v, false)) { hparams.lsa_keep_max = (int32_t) v; }
        if (ml.get_key(LLM_KV_ATTENTION_LSA_BLOCK,    v, false)) { hparams.lsa_block    = (int32_t) v; }
        if (ml.get_key(LLM_KV_ATTENTION_LSA_SINKS,    v, false)) { hparams.lsa_sinks    = (int32_t) v; }
    }
    {
        uint32_t n_modes = 0;
        if (ml.get_arr_n(LLM_KV_ATTENTION_LAYER_MODES, n_modes, false)) {
            if (n_modes != hparams.n_layer()) {
                throw std::runtime_error("inkling2: attention.layer_modes length must equal layer count");
            }
            std::vector<uint32_t> modes(n_modes);
            ml.get_arr(LLM_KV_ATTENTION_LAYER_MODES, modes);
            for (uint32_t il = 0; il < n_modes; ++il) {
                if (modes[il] > LLAMA_ATTN_MODE_LSA) {
                    throw std::runtime_error("inkling2: invalid attention.layer_modes entry");
                }
                hparams.attn_mode_impl[il] = (uint8_t) modes[il];
            }
            hparams.has_attn_modes = true;
            if (hparams.n_swa_mid == 0 && hparams.is_swa_mid_any()) {
                hparams.n_swa_mid = 4096;
            }
        }
    }
    {
        uint32_t n_fb = 0;
        if (ml.get_arr_n(LLM_KV_ATTENTION_LSA_FAR_BIAS, n_fb, false)) {
            if (n_fb != hparams.n_layer()) {
                throw std::runtime_error("inkling2: attention.lsa_far_bias length must equal layer count");
            }
            ml.get_arr(LLM_KV_ATTENTION_LSA_FAR_BIAS, hparams.lsa_far_bias_impl);
            for (uint32_t il = 0; il < n_fb; ++il) {
                if (!std::isfinite(hparams.lsa_far_bias_impl[il])) {
                    throw std::runtime_error("inkling2: non-finite attention.lsa_far_bias entry");
                }
            }
        }
    }
    // runtime diagnostic override for zero-shot probes on unmodified GGUFs (default OFF)
    if (const char * pat = getenv("LLAMA_INK_MIXED_PATTERN"); pat && *pat) {
        const uint32_t block = hparams.attn_res_block_size;
        uint32_t s_mid = 1;
        uint32_t s_lsa = 3;
        if (const char * sl = getenv("LLAMA_INK_MIXED_SLOTS"); sl && *sl) {
            unsigned a = 0, b = 0;
            const int n_parsed = std::sscanf(sl, "%u,%u", &a, &b);
            if (n_parsed >= 1) {
                s_mid = a;
            }
            if (n_parsed >= 2) {
                s_lsa = b;
            }
        }
        uint32_t swa_mid_sz = hparams.n_swa_mid > 0 ? hparams.n_swa_mid : 4096u;
        if (const char * sm = getenv("LLAMA_INK_SWA_MID"); sm && *sm) {
            const long long v = atoll(sm);
            if (v > 0 && v <= INT32_MAX) {
                swa_mid_sz = (uint32_t) v;
            }
        }
        const bool pat_a = (pat[0] == 'A' || pat[0] == 'a') && pat[1] == '\0';
        const bool pat_b = (pat[0] == 'B' || pat[0] == 'b') && pat[1] == '\0';
        if (!pat_a && !pat_b) {
            throw std::runtime_error("inkling2: LLAMA_INK_MIXED_PATTERN must be A or B");
        }
        if (s_mid >= block || (pat_a && (s_lsa >= block || s_mid == s_lsa))) {
            throw std::runtime_error("inkling2: invalid LLAMA_INK_MIXED_SLOTS for block size");
        }
        for (uint32_t il = 0; il < hparams.n_layer(); ++il) {
            const uint32_t r = il % block;
            const bool orig_swa = hparams.is_swa_impl[il] != 0;
            if (pat_a) {
                if (!orig_swa) {
                    hparams.attn_mode_impl[il] = LLAMA_ATTN_MODE_GLOBAL;
                } else if (r == s_mid) {
                    hparams.attn_mode_impl[il] = LLAMA_ATTN_MODE_SWA_MID;
                } else if (r == s_lsa) {
                    hparams.attn_mode_impl[il] = LLAMA_ATTN_MODE_LSA;
                } else {
                    hparams.attn_mode_impl[il] = LLAMA_ATTN_MODE_SWA;
                }
            } else {
                if (!orig_swa) {
                    hparams.attn_mode_impl[il] = LLAMA_ATTN_MODE_LSA;
                } else if (r == s_mid) {
                    hparams.attn_mode_impl[il] = LLAMA_ATTN_MODE_SWA_MID;
                } else {
                    hparams.attn_mode_impl[il] = LLAMA_ATTN_MODE_SWA;
                }
            }
        }
        hparams.n_swa_mid = swa_mid_sz;
        hparams.has_attn_modes = true;
    }
    if (hparams.has_attn_modes) {
        if (hparams.n_swa != hparams.n_relative_extent) {
            throw std::runtime_error("inkling2: mixed attention modes require sliding_window == relative_extent");
        }
        if (hparams.n_swa_mid > INT32_MAX || (hparams.is_swa_mid_any() && (hparams.n_swa_mid == 0 || hparams.n_relative_extent_mid > hparams.n_swa_mid))) {
            throw std::runtime_error("inkling2: invalid sliding_window_mid or relative_extent_mid");
        }
        uint32_t c_glob = 0, c_swa = 0, c_mid = 0, c_lsa = 0;
        for (uint32_t il = 0; il < hparams.n_layer(); ++il) {
            const auto m = (llama_attn_mode) hparams.attn_mode_impl[il];
            hparams.is_swa_impl[il] = (m == LLAMA_ATTN_MODE_SWA || m == LLAMA_ATTN_MODE_SWA_MID) ? 1u : 0u;
            c_glob += (m == LLAMA_ATTN_MODE_GLOBAL);
            c_swa  += (m == LLAMA_ATTN_MODE_SWA);
            c_mid  += (m == LLAMA_ATTN_MODE_SWA_MID);
            c_lsa  += (m == LLAMA_ATTN_MODE_LSA);
        }
        LLAMA_LOG_WARN("%s: inkling2 mixed attention modes active (phys layers: %u SWA(%u), %u SWA_MID(%u), %u LSA, %u Global)\n",
                __func__, c_swa, hparams.n_swa, c_mid, hparams.n_swa_mid, c_lsa, c_glob);
    }

    for (float value : {hparams.f_norm_rms_eps, hparams.f_qk_clip, hparams.f_relative_clip, hparams.situ_beta, hparams.situ_linear_beta}) {
        if (!std::isfinite(value) || value <= 0.0f) {
            throw std::runtime_error("inkling2: normalization, clipping and scaling parameters must be finite and positive");
        }
    }

    if (!std::isfinite(hparams.f_log_scale_alpha) || hparams.f_log_scale_alpha < 0.0f) {
        throw std::runtime_error("inkling2: invalid logarithmic scale");
    }

    hparams.swa_type                = LLAMA_SWA_TYPE_STANDARD;
    hparams.expert_router_f32       = true;
    hparams.expert_weights_norm_eps = 1e-20f;

    // no RoPE, the relative-position bias carries the positions
    hparams.rope_pattern.fill(false);

    // the convolution state keeps K, V, the attention output and the FFN output of the widest layer
    uint64_t n_channels_max = 0;

    for (uint32_t il = 0; il < hparams.n_layer(); ++il) {
        if (!hparams.n_head_kv(il) || hparams.n_head(il) % hparams.n_head_kv(il) ||
            hparams.n_embd_head_k(il) != hparams.n_embd_head_v(il) || !hparams.n_expert_used(il) ||
            hparams.n_expert_used(il) > hparams.n_expert || !hparams.n_ff_exp(il)) {
            throw std::runtime_error("inkling2: invalid attention or expert dimensions");
        }

        n_channels_max = std::max<uint64_t>(n_channels_max, 2ull * hparams.n_embd_k_gqa(il) + 2ull * hparams.n_embd);
    }

    if (n_channels_max * (hparams.n_shortconv_l_cache - 1) > UINT32_MAX) {
        throw std::runtime_error("inkling2: convolution state is too large");
    }

    hparams.n_sconv_channels = n_channels_max;

    type = LLM_TYPE_UNKNOWN;
}

void llama_model_inkling2::load_arch_tensors(llama_model_loader & ml) {
    LLAMA_LOAD_LOCALS;

    if (hparams.n_vocab_unpadded != vocab.n_tokens()) {
        throw std::runtime_error("inkling2: tokenizer size must equal the unpadded vocabulary size");
    }

    const int64_t n_vocab_padded = hparams.n_vocab_padded;
    const int64_t n_rel          = hparams.n_relative;
    const int64_t n_conv         = hparams.n_shortconv_l_cache;

    tok_embd = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD,      "weight"),    {n_embd, n_vocab_padded}, 0);
    tok_norm = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD_NORM, "weight", 0), {n_embd}, 0);

    // output
    // [HEADTIERS] a frequency-tiered head (output_tier0..2 + output_tier_map, no output.weight) loads only with
    // LLAMA_HEAD_TIERS=1; a single-head file loads as before with the flag on or off
    const bool tiered = ml.get_tensor_meta(tn(LLM_TENSOR_OUTPUT_TIER_MAP).str().c_str()) != nullptr;
    if (tiered && !llama_head_tiers_enabled()) {
        throw std::runtime_error("inkling2: this file has a frequency-tiered output head (output_tier*); load it with LLAMA_HEAD_TIERS=1");
    }
    if (tiered) {
        int64_t n_rows = 0;
        for (int t = 0; t < 3; ++t) {
            const LLM_TN_IMPL tt = tn((llm_tensor) (LLM_TENSOR_OUTPUT_TIER0 + t));
            const ggml_tensor * meta = ml.get_tensor_meta(tt.str().c_str());
            if (meta == nullptr) {
                break;
            }
            output_tier[t] = create_tensor(tt, {n_embd, meta->ne[1]}, 0);
            n_rows += meta->ne[1];
        }
        output_tier_map = create_tensor(tn(LLM_TENSOR_OUTPUT_TIER_MAP), {(int64_t) hparams.n_vocab_unpadded}, 0);
        if (output_tier[0] == nullptr || output_tier_map->type != GGML_TYPE_I32 || n_rows < (int64_t) hparams.n_vocab_unpadded) {
            throw std::runtime_error("inkling2: tiered output head needs output_tier0 and an I32 output_tier_map covering the vocabulary");
        }
        LLAMA_LOG_INFO("%s: [HEADTIERS] output head in %d tier(s): %s%s%s (%lld rows)\n", __func__,
                       output_tier[2] ? 3 : output_tier[1] ? 2 : 1, ggml_type_name(output_tier[0]->type),
                       output_tier[1] ? (std::string("/") + ggml_type_name(output_tier[1]->type)).c_str() : "",
                       output_tier[2] ? (std::string("/") + ggml_type_name(output_tier[2]->type)).c_str() : "", (long long) n_rows);
    } else {
        output       = create_tensor(tn(LLM_TENSOR_OUTPUT,           "weight"), {n_embd, n_vocab_padded}, 0);
    }
    output_norm      = create_tensor(tn(LLM_TENSOR_OUTPUT_NORM,      "weight"), {n_embd}, 0);
    output_res_query = create_tensor(tn(LLM_TENSOR_OUTPUT_RES_QUERY, "weight"), {n_embd}, TENSOR_NO_SCALE);

    for (int i = 0; i < n_layer_phys(); ++i) {
        auto & layer = layers[i];

        const int64_t n_head      = hparams.n_head(i);
        const int64_t n_head_kv   = hparams.n_head_kv(i);
        const int64_t n_embd_head = hparams.n_embd_head_k(i);
        const int64_t n_ff_exp    = hparams.n_ff_exp(i);

        // probe attn_norm first so widened SWA layers (SWA_MID / LSA) work without adding split Q/K/V norm or conv_proj tensors
        layer.attn_norm = create_tensor(tn(LLM_TENSOR_ATTN_NORM, "weight", i), {n_embd}, TENSOR_NOT_REQUIRED);
        const bool has_shared_norm = layer.attn_norm != nullptr;
        const int64_t n_extent     = hparams.is_swa_mid(i) ? hparams.n_relative_extent_mid :
                                     (has_shared_norm ? hparams.n_swa : hparams.n_relative_extent);

        // attention
        layer.wq        = create_tensor(tn(LLM_TENSOR_ATTN_Q,    "weight", i), {n_embd, n_embd_head*n_head}, 0);
        layer.wk        = create_tensor(tn(LLM_TENSOR_ATTN_K,    "weight", i), {n_embd, n_embd_head*n_head_kv}, 0);
        layer.wv        = create_tensor(tn(LLM_TENSOR_ATTN_V,    "weight", i), {n_embd, n_embd_head*n_head_kv}, 0);
        layer.wo        = create_tensor(tn(LLM_TENSOR_ATTN_OUT,  "weight", i), {n_embd_head*n_head, n_embd}, 0);
        layer.wqkv_gate = create_tensor(tn(LLM_TENSOR_ATTN_GATE, "weight", i), {n_embd, n_embd_head*n_head}, 0);

        layer.attn_q_clip    = create_tensor(tn(LLM_TENSOR_ATTN_Q_CLIP,    "weight", i), {n_embd_head, n_head}, 0);
        layer.attn_sink_proj = create_tensor(tn(LLM_TENSOR_ATTN_SINK_PROJ, "weight", i), {n_embd, n_head}, 0);

        // relative-position bias
        layer.attn_rel      = create_tensor(tn(LLM_TENSOR_ATTN_REL,      "weight", i), {n_embd, n_rel*n_head}, 0);
        // [FARBIASQD] LLAMA_INK_FARBIAS_QD=1 (default off): an LSA layer may carry a (n_rel, n_extent + 1) bias table whose
        // last column is a learned query-dependent far-bias row (it replaces the zero pad row); off = the plain table only
        static const bool far_qd = [] { const char * e = getenv("LLAMA_INK_FARBIAS_QD"); return e && atoi(e) != 0; }();
        const auto rel_bias_tn = tn(LLM_TENSOR_ATTN_REL_BIAS, "weight", i);
        int64_t n_rel_extent = n_extent;
        if (far_qd && hparams.is_lsa_layer(i)) {
            if (const ggml_tensor * rb_meta = ml.get_tensor_meta(rel_bias_tn.str().c_str())) {
                if (rb_meta->ne[1] == n_extent + 1) {
                    n_rel_extent = n_extent + 1;
                }
            }
        }
        layer.attn_rel_bias = create_tensor(rel_bias_tn, {n_rel, n_rel_extent}, TENSOR_NO_SCALE);
        layer.attn_rel_clip = create_tensor(tn(LLM_TENSOR_ATTN_REL_CLIP, "weight", i), {n_rel, n_head}, 0);

        // short convolutions
        layer.attn_k_conv    = create_tensor(tn(LLM_TENSOR_ATTN_K_CONV,    "weight", i), {n_conv, n_embd_head*n_head_kv}, 0);
        layer.attn_v_conv    = create_tensor(tn(LLM_TENSOR_ATTN_V_CONV,    "weight", i), {n_conv, n_embd_head*n_head_kv}, 0);
        layer.attn_post_conv = create_tensor(tn(LLM_TENSOR_ATTN_POST_CONV, "weight", i), {n_conv, n_embd}, 0);
        layer.ffn_post_conv  = create_tensor(tn(LLM_TENSOR_FFN_POST_CONV,  "weight", i), {n_conv, n_embd}, 0);

        if (!has_shared_norm) {
            // full-attention layers: separate Q, K and V input norms, and input-dependent taps for the K and V convolutions
            layer.attn_q_inp_norm  = create_tensor(tn(LLM_TENSOR_ATTN_Q_INP_NORM,  "weight", i), {n_embd}, 0);
            layer.attn_k_inp_norm  = create_tensor(tn(LLM_TENSOR_ATTN_K_INP_NORM,  "weight", i), {n_embd}, 0);
            layer.attn_v_inp_norm  = create_tensor(tn(LLM_TENSOR_ATTN_V_INP_NORM,  "weight", i), {n_embd}, 0);
            layer.attn_k_conv_proj = create_tensor(tn(LLM_TENSOR_ATTN_K_CONV_PROJ, "weight", i), {n_embd, n_conv*n_head_kv}, 0);
            layer.attn_v_conv_proj = create_tensor(tn(LLM_TENSOR_ATTN_V_CONV_PROJ, "weight", i), {n_embd, n_conv*n_head_kv}, 0);
        }

        // block attention residuals
        if (i > 0) {
            layer.attn_res_query = create_tensor(tn(LLM_TENSOR_ATTN_RES_QUERY, "weight", i), {n_embd, has_shared_norm ? 1 : 3}, TENSOR_NO_SCALE);
        }
        layer.ffn_res_query = create_tensor(tn(LLM_TENSOR_FFN_RES_QUERY, "weight", i), {n_embd}, TENSOR_NO_SCALE);

        // MoE
        layer.ffn_norm         = create_tensor(tn(LLM_TENSOR_FFN_NORM,         "weight", i), {n_embd}, 0);
        layer.ffn_gate_inp     = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP,     "weight", i), {n_embd, n_expert}, 0);
        layer.ffn_exp_probs_b  = create_tensor(tn(LLM_TENSOR_FFN_EXP_PROBS_B,  "bias",   i), {n_expert}, TENSOR_NOT_REQUIRED);
        // fork (EXPMIX): a split layer stores its experts as a hot and a cold bank plus the expert maps (llama-expmix.h)
        if (ml.get_tensor_meta(tn(LLM_TENSOR_FFN_EXPS_COLD_SLOT, "weight", i).str().c_str())) {
            if (!llama_expmix_enabled()) {
                throw std::runtime_error(format("inkling2: layer %d has hot/cold expert banks; run it with LLAMA_INK_EXPMIX=1", i));
            }
            if ((int) expmix.size() < n_layer_phys()) {
                expmix.resize(n_layer_phys());
            }
            auto & b = expmix[i];
            const llm_tensor gu[2] = { LLM_TENSOR_FFN_GATE_UP_EXPS_HOT, LLM_TENSOR_FFN_GATE_UP_EXPS_COLD };
            const llm_tensor dn[2] = { LLM_TENSOR_FFN_DOWN_EXPS_HOT,    LLM_TENSOR_FFN_DOWN_EXPS_COLD    };
            const llm_tensor mp[2] = { LLM_TENSOR_FFN_EXPS_HOT_MAP,     LLM_TENSOR_FFN_EXPS_COLD_SLOT    };
            for (int s = 0; s < 2; ++s) {
                const ggml_tensor * meta = ml.get_tensor_meta(tn(dn[s], "weight", i).str().c_str());
                if (!meta) {
                    throw std::runtime_error(format("inkling2: layer %d: missing %s", i, tn(dn[s], "weight", i).str().c_str()));
                }
                const int64_t n_bank = meta->ne[2];
                b.gate_up[s]   = create_tensor(tn(gu[s], "weight", i), {n_embd, 2*n_ff_exp, n_bank}, 0);
                b.down[s]      = create_tensor(tn(dn[s], "weight", i), {n_ff_exp, n_embd, n_bank}, 0);
                b.gate_up_s[s] = create_tensor(tn(gu[s], "scale",  i), {n_bank}, TENSOR_NOT_REQUIRED);
                b.down_s[s]    = create_tensor(tn(dn[s], "scale",  i), {n_bank}, TENSOR_NOT_REQUIRED);
                b.map[s]       = create_tensor(tn(mp[s], "weight", i), {n_expert}, 0);
                if (b.map[s]->type != GGML_TYPE_F32 || n_bank < 2*(int64_t) hparams.n_expert_used(i) ||
                        (b.gate_up_s[s] && b.gate_up_s[s]->type != GGML_TYPE_F32) ||
                        (b.down_s[s] && b.down_s[s]->type != GGML_TYPE_F32)) {
                    throw std::runtime_error(format("inkling2: layer %d: bank %d needs an F32 map/scales and >= 2*n_expert_used experts (has %lld)",
                            i, s, (long long) n_bank));
                }
            }
            if (b.down[0]->ne[2] + b.down[1]->ne[2] != n_expert) {
                throw std::runtime_error(format("inkling2: layer %d: the banks hold %lld + %lld experts of %lld",
                        i, (long long) b.down[0]->ne[2], (long long) b.down[1]->ne[2], (long long) n_expert));
            }
            continue;
        }
        layer.ffn_gate_up_exps = create_tensor(tn(LLM_TENSOR_FFN_GATE_UP_EXPS, "weight", i), {n_embd, 2*n_ff_exp, n_expert}, 0);
        layer.ffn_down_exps    = create_tensor(tn(LLM_TENSOR_FFN_DOWN_EXPS,    "weight", i), {n_ff_exp, n_embd, n_expert}, 0);
    }
}

// fork (EXPMIX): every expert in exactly one bank, at a slot inside it, each slot used once
void llama_model_inkling2::load_arch_data_post() {
    inkling2_check_output_tier_map(*this); // [HEADTIERS]
    int n_split = 0;
    for (size_t i = 0; i < expmix.size(); ++i) {
        const auto & b = expmix[i];
        if (!b.on()) {
            continue;
        }
        n_split++;
        const int64_t n_expert = b.map[0]->ne[0];
        std::vector<float> m[2];
        std::vector<int> seen[2];
        for (int s = 0; s < 2; ++s) {
            m[s].resize(n_expert);
            ggml_backend_tensor_get(b.map[s], m[s].data(), 0, n_expert*sizeof(float));
            seen[s].assign(b.down[s]->ne[2], 0);
        }
        for (int64_t e = 0; e < n_expert; ++e) {
            int n_in = 0;
            for (int s = 0; s < 2; ++s) {
                const float v = m[s][e];
                if (v == -1.0f) {
                    continue;
                }
                if (!std::isfinite(v) || v < 0.0f || v >= (float) seen[s].size()) {
                    throw std::runtime_error(format("inkling2: layer %zu: expert %lld has a bad or repeated slot %g in bank %d",
                            i, (long long) e, v, s));
                }
                const int64_t k = (int64_t) v;
                if ((float) k != v || seen[s][k]++) {
                    throw std::runtime_error(format("inkling2: layer %zu: expert %lld has a bad or repeated slot %g in bank %d",
                            i, (long long) e, v, s));
                }
                n_in++;
            }
            if (n_in != 1) {
                throw std::runtime_error(format("inkling2: layer %zu: expert %lld is in %d banks", i, (long long) e, n_in));
            }
        }
    }
    if (n_split > 0 || llama_expmix_selftest() > 0) {
        LLAMA_LOG_INFO("%s: [EXPMIX] split layers %d, selftest hot experts %lld\n", __func__, n_split, (long long) llama_expmix_selftest());
    }
}

std::unique_ptr<llm_graph_context> llama_model_inkling2::build_arch_graph(const llm_graph_params & params) const {
    return std::make_unique<graph>(params);
}

// scale each row down to an L2 norm of at most threshold, after the optional per-channel scale
ggml_tensor * llama_model_inkling2::graph::clip(ggml_tensor * cur, ggml_tensor * scale, float threshold) {
    if (scale) {
        cur = ggml_mul(ctx0, cur, scale);
    }

    // fork (INKFLAGS): x * min(1, t/(|x| + 1e-6)) == t * x / max(|x|, t) up to the 1e-6 (below f32 rounding for |x| >= t),
    // i.e. t * l2_norm(x, eps = t): 2 kernels instead of 8 per clip, 3 clips per layer visit. LLAMA_INKLING2_CLIP_L2=0 = old graph.
    static const bool clip_l2 = [] { const char * e = getenv("LLAMA_INKLING2_CLIP_L2"); return !e || atoi(e) != 0; }();
    if (clip_l2) {
        return ggml_scale(ctx0, ggml_l2_norm(ctx0, cur, threshold), threshold);
    }

    ggml_tensor * norm = ggml_sqrt(ctx0, ggml_sum_rows(ctx0, ggml_sqr(ctx0, cur)));
    norm = ggml_scale_bias(ctx0, norm, 1.0f, 1e-6f);

    ggml_tensor * factor = ggml_div(ctx0, ggml_fill(ctx0, norm, threshold), norm);

    return ggml_mul(ctx0, cur, ggml_clamp(ctx0, factor, 0.0f, 1.0f));
}

// attention over the depth: mix the earlier block outputs and cur with learned queries
// the normed blocks in mix order (newest first), each block normed and appended once per graph instead of once per mix
ggml_tensor * llama_model_inkling2::graph::mix_stack(const std::vector<ggml_tensor *> & blocks) {
    auto it = mix_stacks.find(blocks);
    if (it != mix_stacks.end()) {
        return it->second;
    }
    ggml_tensor * normed = ggml_rms_norm(ctx0, ggml_reshape_3d(ctx0, blocks.back(), n_embd, 1, n_tokens), 1e-6f);
    ggml_tensor * stack  = normed;
    if (blocks.size() > 1) {
        stack = ggml_concat(ctx0, normed, mix_stack(std::vector<ggml_tensor *>(blocks.begin(), blocks.end() - 1)), 1);
    }
    mix_stacks.emplace(blocks, stack);
    return stack;
}

ggml_tensor * llama_model_inkling2::graph::mix(const std::vector<ggml_tensor *> & blocks, ggml_tensor * cur, ggml_tensor * query) {
    ggml_tensor * states;
    // fork (INKFLAGS): rms_norm is per row, so norming the cached block stack and cur apart is bit-identical to the old
    // concat chain + one norm, with 1 concat per mix instead of one per block. LLAMA_INKLING2_MIX_STACK=0 = old graph.
    static const bool mix_cache = [] { const char * e = getenv("LLAMA_INKLING2_MIX_STACK"); return !e || atoi(e) != 0; }();
    // fork (INKFLAGS): the norm of cur, the scores, the softmax and the weighted sum in one op (GGML_OP_DEPTH_MIX), 1 kernel
    // per mix instead of 7 at decode. LLAMA_INKLING2_MIX_FUSED=0 = the unfused graph below.
    static const bool mix_fused = [] { const char * e = getenv("LLAMA_INKLING2_MIX_FUSED"); return !e || atoi(e) != 0; }();
    if (mix_fused && mix_cache && query->type == GGML_TYPE_F32 && (query->ne[1] <= 4 || query->ne[1] % 4 == 0)) {
        return ggml_depth_mix(ctx0, blocks.empty() ? nullptr : mix_stack(blocks), ggml_reshape_2d(ctx0, cur, n_embd, n_tokens),
            query, 1e-6f, 1.0f/sqrtf(n_embd));
    }
    if (mix_cache) {
        states = ggml_rms_norm(ctx0, ggml_reshape_3d(ctx0, cur, n_embd, 1, n_tokens), 1e-6f);
        if (!blocks.empty()) {
            states = ggml_concat(ctx0, mix_stack(blocks), states, 1);
        }
    } else {
        states = ggml_reshape_3d(ctx0, cur, n_embd, 1, n_tokens);
        for (ggml_tensor * block : blocks) {
            states = ggml_concat(ctx0, ggml_reshape_3d(ctx0, block, n_embd, 1, n_tokens), states, 1);
        }
        states = ggml_rms_norm(ctx0, states, 1e-6f);
    }

    ggml_tensor * queries = ggml_repeat(ctx0, query, ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, n_embd, query->ne[1], n_tokens));

    ggml_tensor * scores = ggml_mul_mat(ctx0, states, queries);
    scores = ggml_soft_max_ext(ctx0, scores, nullptr, 1.0f/sqrtf(n_embd), 0.0f);

    return ggml_mul_mat(ctx0, ggml_cont(ctx0, ggml_transpose(ctx0, states)), scores);
}

// causal short convolution with a residual; dynamic adds input-dependent taps per head
// the last n_conv - 1 inputs of each sequence live in the recurrent state at channel offset `offset`
ggml_tensor * llama_model_inkling2::graph::convolve(
        ggml_tensor * cur,
        ggml_tensor * weight,
        ggml_tensor * dynamic,
        ggml_tensor * state,
        ggml_tensor * history,
        llm_graph_input_rs * inp,
        int64_t offset) {
    const int64_t n_conv       = hparams.n_shortconv_l_cache;
    const int64_t n_channels   = cur->ne[0];
    const int64_t n_seq_tokens = ubatch.n_seq_tokens;
    const int64_t n_seqs       = ubatch.n_seqs;

    ggml_tensor * past = ggml_view_3d(ctx0, history, n_conv - 1, n_channels, n_seqs, history->nb[1], history->nb[2], offset*history->nb[1]);

    ggml_tensor * x;
    if (rag) {
        // LLAMA_VERIFY_RAGGED: each stream's [past | rows] right-aligned in n_conv - 1 + n_seq_tokens (the widest) columns,
        // so the state store below and the conv see the equal-split layout; rag->out picks each stream's kept outputs
        GGML_ASSERT(rag->n_past == (uint32_t) (n_conv - 1) && (int64_t) rag->rows.size() == n_seqs);
        // the CUDA conv-ring fusions (ring, FUSE-WO, kvconv, inkcomb) match only ssm_conv(concat(state, x)) with one width for
        // every stream: the gather below is refused there ("input not a dim-0 concat") and runs as plain ssm_conv + get_rows
        static std::atomic<int> logged{-1};
        if (llama_log_once(logged)) {
            LLAMA_LOG_WARN("[VERIFY-RAGGED] short conv: gather layout on ragged ubatches, CUDA conv-ring fusions not used there\n");
        }
        ggml_tensor * src = ggml_cont(ctx0, ggml_permute(ctx0, past, 1, 0, 2, 3));              // [C, n_conv - 1, S]
        src = ggml_concat(ctx0, ggml_reshape_2d(ctx0, src, n_channels, (n_conv - 1)*n_seqs), cur, 1);
        x = ggml_get_rows(ctx0, src, rag->pad);                                                  // [C, S*(n_conv - 1 + T_max)]
        x = ggml_reshape_3d(ctx0, x, n_channels, n_conv - 1 + n_seq_tokens, n_seqs);
        x = ggml_cont(ctx0, ggml_transpose(ctx0, x));
    } else {
        x = ggml_transpose(ctx0, ggml_reshape_3d(ctx0, cur, n_channels, n_seq_tokens, n_seqs));
        x = ggml_concat(ctx0, past, x, 0);
    }
    // [C, n_seq_tokens, S] conv columns -> [C, n_tokens] ubatch rows (ragged: the kept columns only)
    auto rows_of = [&](ggml_tensor * t) {
        return rag ? ggml_get_rows(ctx0, ggml_reshape_2d(ctx0, t, n_channels, n_seq_tokens*n_seqs), rag->out) :
                     ggml_reshape_2d(ctx0, t, n_channels, n_tokens);
    };

    // [INKGLUE SLOTCPY] per-slot CPY stores at verify widths (the conv ring folds them); LLAMA_INKLING2_SLOT_CPY=0 = SET_ROWS
    static const bool slot_cpy = [] { const char * e = getenv("LLAMA_INKLING2_SLOT_CPY"); return !e || atoi(e) != 0; }();
    // [CONVRING4U] LLAMA_INKLING2_SLOT_CPY_MU=1 (default off): multi-sequence ubatches use the CPY stores up to 8 tokens per
    // sequence (the CUDA ring's widest; Kw <= 8 windows) instead of up to 16 tokens in all, so 4-user draft verify
    // (4 x 5 = 20 tokens) keeps the form the ring folds. Same cache bytes as the SET_ROWS form.
    static const bool slot_cpy_mu = [] { const char * e = getenv("LLAMA_INKLING2_SLOT_CPY_MU"); return e && atoi(e) != 0; }();
    const bool use_slot_cpy = slot_cpy && (n_tokens <= 16 || (slot_cpy_mu && n_seqs > 1 && n_seq_tokens <= 8));
    if (inp->conv_span) { // [CONVSPAN] LLAMA_INKLING2_CONV_SPAN=1: one span store per conv slice
        build_conv_state_span_store(inp, state, x, n_conv - 1, offset);
    } else {
        build_conv_state_store(inp, state, x, n_conv - 1, offset*(n_conv - 1)*ggml_element_size(state), use_slot_cpy);
    }

    // GGML_CUDA_CONV_RING_LEAF=1 (default off): compute the leaf conv window in SSM_CONV via op_params[0]
    static const bool conv_ring_leaf = [] { const char * e = getenv("GGML_CUDA_CONV_RING_LEAF"); return e != nullptr && atoi(e) != 0; }();
    const bool use_ring_leaf = conv_ring_leaf && n_seq_tokens == n_tokens &&
            ggml_is_contiguous(cur) && ggml_is_contiguous(weight) &&
            llama_spec_leaf_conv_ring_eligible(n_conv, n_channels, n_tokens, n_seqs, ubatch.leaf_skip,
                                               dynamic != nullptr, cur->type, history->type, weight->type);

    ggml_tensor * out = ggml_ssm_conv(ctx0, x, weight);
    if (use_ring_leaf) {
        const llama_spec_leaf_layout lay = { (int32_t) n_tokens, ubatch.leaf_skip };
        out->op_params[0] = (int32_t) llama_spec_leaf_conv_param(lay);
        static std::atomic<int> logged_leaf{-1};
        if (llama_log_once(logged_leaf)) {
            LLAMA_LOG_INFO("[CONV-RING-LEAF] leaf window in the ring kernel ENGAGED (T %d, parent %d)\n",
                           (int) lay.n_tokens, (int) lay.parent());
        }
    }
    out = rows_of(out);

    if (dynamic) {
        const int64_t n_heads = dynamic->ne[0]/n_conv;

        dynamic = ggml_reshape_3d(ctx0, dynamic, n_conv, n_heads, n_tokens);

        for (int64_t lag = 0; lag < n_conv; ++lag) {
            ggml_tensor * tap    = ggml_view_3d(ctx0, dynamic, 1, n_heads, n_tokens, dynamic->nb[1], dynamic->nb[2], lag*dynamic->nb[0]);
            ggml_tensor * window = ggml_view_3d(ctx0, x, n_seq_tokens, n_channels, n_seqs, x->nb[1], x->nb[2], (n_conv - 1 - lag)*x->nb[0]);

            window = rows_of(ggml_cont(ctx0, ggml_transpose(ctx0, window)));
            window = ggml_reshape_3d(ctx0, window, n_channels/n_heads, n_heads, n_tokens);

            ggml_tensor * term = ggml_reshape_2d(ctx0, ggml_mul(ctx0, window, tap), n_channels, n_tokens);

            out = ggml_add(ctx0, out, term);
        }
    }

    ggml_tensor * res = ggml_scale(ctx0, ggml_add(ctx0, cur, out), 1.0f/sqrtf((dynamic ? 2 : 1)*n_conv + 1));
    if (ubatch.leaf_skip > 0 && !use_ring_leaf) {
        res = convolve_leaf(cur, weight, dynamic, history, offset, res); // TREELITE-b, never set on a chain ubatch
    }
    return res;
}

// TREELITE-b (llama-spec-leaf.h): the last row of the ubatch is a tree leaf, its conv window is its parent chain and
// not the rows right before it. The chain rows keep the graph above (same nodes, same fused kernels); the leaf's
// column of its result is replaced (llama_spec_leaf_conv). `dynamic` is the reshaped [n_conv, n_heads, n_tokens] tap
// tensor or null.
ggml_tensor * llama_model_inkling2::graph::convolve_leaf(
        ggml_tensor * cur,
        ggml_tensor * weight,
        ggml_tensor * dynamic,
        ggml_tensor * history,
        int64_t offset,
        ggml_tensor * res) {
    const llama_spec_leaf_layout lay = { (int32_t) n_tokens, ubatch.leaf_skip };
    GGML_ASSERT(ubatch.n_seqs == 1 && llama_spec_leaf_layout::valid(lay.n_tokens, lay.n_skip) && cur->ne[1] == n_tokens);
    return llama_spec_leaf_conv(ctx0, cur, weight, dynamic, history, offset, res, hparams.n_shortconv_l_cache, lay);
}

// pure read-only causal short convolution (for LoopCD Coda pass): reads pre-step history, ZERO conv-state writes
ggml_tensor * llama_model_inkling2::graph::convolve_readonly(
        ggml_tensor * cur,
        ggml_tensor * weight,
        ggml_tensor * dynamic,
        ggml_tensor * history,
        int64_t offset) {
    const int64_t n_conv       = hparams.n_shortconv_l_cache;
    const int64_t n_channels   = cur->ne[0];
    const int64_t n_seq_tokens = ubatch.n_seq_tokens;
    const int64_t n_seqs       = ubatch.n_seqs;

    ggml_tensor * past = ggml_view_3d(ctx0, history, n_conv - 1, n_channels, n_seqs, history->nb[1], history->nb[2], offset*history->nb[1]);

    ggml_tensor * x = ggml_transpose(ctx0, ggml_reshape_3d(ctx0, cur, n_channels, n_seq_tokens, n_seqs));
    x = ggml_concat(ctx0, past, x, 0);

    ggml_tensor * out = ggml_ssm_conv(ctx0, x, weight);
    out = ggml_reshape_2d(ctx0, out, n_channels, n_tokens);

    if (dynamic) {
        const int64_t n_heads = dynamic->ne[0]/n_conv;

        dynamic = ggml_reshape_3d(ctx0, dynamic, n_conv, n_heads, n_tokens);

        for (int64_t lag = 0; lag < n_conv; ++lag) {
            ggml_tensor * tap    = ggml_view_3d(ctx0, dynamic, 1, n_heads, n_tokens, dynamic->nb[1], dynamic->nb[2], lag*dynamic->nb[0]);
            ggml_tensor * window = ggml_view_3d(ctx0, x, n_seq_tokens, n_channels, n_seqs, x->nb[1], x->nb[2], (n_conv - 1 - lag)*x->nb[0]);

            window = ggml_cont(ctx0, ggml_transpose(ctx0, window));
            window = ggml_reshape_3d(ctx0, window, n_channels/n_heads, n_heads, n_tokens);

            ggml_tensor * term = ggml_reshape_2d(ctx0, ggml_mul(ctx0, window, tap), n_channels, n_tokens);

            out = ggml_add(ctx0, out, term);
        }
    }

    return ggml_scale(ctx0, ggml_add(ctx0, cur, out), 1.0f/sqrtf((dynamic ? 2 : 1)*n_conv + 1));
}

// mix a cross-pass message into a looped layer input: (1 - forget)*cur + gain*message, both gated on cur and message
ggml_tensor * llama_model_inkling2::graph::control(ggml_tensor * cur, ggml_tensor * message, const loop_layer & loop, int ctrl) {
    // fork (INKFLAGS): the whole gate in one op (2 kernels instead of 12) at decode/verify widths, with the weights read in
    // their stored type. LLAMA_INKLING2_GATE_FUSED=0 = the graph below.
    static const bool gate_fused = [] { const char * e = getenv("LLAMA_INKLING2_GATE_FUSED"); return !e || atoi(e) != 0; }();
    // fork: the same op at prompt widths (2 kernels per gate instead of ~16, F32 math instead of BF16 GEMMs), for rank
    // <= 64 (LGP_RMAX in ggml-cuda/inklg_pp.cu), without LoRA adapters (the graph below applies them). Default on (0.8);
    // LLAMA_INKLING2_GATE_PP=0 = the graph below at prompt widths (kill switch)
    static const bool gate_pp = [] { const char * e = getenv("LLAMA_INKLING2_GATE_PP"); return !e || atoi(e) != 0; }();
    // W-WSTABLE-GRAPH: GGML_CUDA_WSTABLE 128 | 32 keeps the fused op at 9..64 tokens; ggml-cuda bit 32 then runs it as
    // <= 8-token chunks (loop-gate.cu ggml_cuda_loop_gate_split), the same per-token math as a <= 8-token verify.
    // Rank <= 64: the CUDA op support at > 8 tokens (inklg_pp.cu LGP_RMAX), else the op would leave the GPU.
    const bool ws_gate = (llama_wstable_mask() & LLAMA_WSTABLE_HEAD_MISC) != 0u && loop.ctrl_down[ctrl]->ne[1] <= 64 &&
        llama_wstable_graph(n_tokens, "loop gate (LOOP_GATE)");
    if (gate_fused && (n_tokens <= 8 || ws_gate || (gate_pp && (loras == nullptr || loras->empty()) && loop.ctrl_down[ctrl]->ne[1] <= 64)) &&
            loop.ctrl_gain[ctrl]->type == loop.ctrl_forget[ctrl]->type &&
            loop.ctrl_down[ctrl]->type == loop.ctrl_gain[ctrl]->type && ggml_is_contiguous(loop.ctrl_down[ctrl]) &&
            (loop.ctrl_down[ctrl]->type == GGML_TYPE_F32 || loop.ctrl_down[ctrl]->type == GGML_TYPE_F16 ||
             loop.ctrl_down[ctrl]->type == GGML_TYPE_BF16)) {
        static std::atomic<int> logged_pp{-1};
        if (n_tokens > 8 && !ws_gate && llama_log_once(logged_pp)) {
            LLAMA_LOG_INFO("[GATE-PP] prompt-width fused loop gate ENGAGED (T %d, rank %d)\n", (int) n_tokens,
                           (int) loop.ctrl_down[ctrl]->ne[1]);
        }
        return ggml_loop_gate(ctx0, cur, message, loop.ctrl_down[ctrl], loop.ctrl_gain[ctrl], loop.ctrl_forget[ctrl], 1e-6f);
    }
    ggml_tensor * gate = ggml_concat(ctx0, ggml_rms_norm(ctx0, cur, 1e-6f), ggml_rms_norm(ctx0, message, 1e-6f), 0);
    gate = build_lora_mm(loop.ctrl_down[ctrl], gate);
    // fork (GATEPPF32 test flag, default off): LLAMA_INKLING2_GATE_F32PREC=1 asks for F32 accumulate on the 3 gate GEMMs
    // (cuBLAS F32 compute instead of BF16 activations; TF32 tensor-op math mode still applies), as a KLD reference
    static const bool gate_f32 = [] { const char * e = getenv("LLAMA_INKLING2_GATE_F32PREC"); const bool on = e && atoi(e) != 0;
        if (on) { LLAMA_LOG_INFO("%s: GATE_F32PREC on: F32 accumulate on the unfused loop-gate GEMMs\n", __func__); } return on; }();
    auto f32prec = [&](ggml_tensor * t) { if (gate_f32 && t->op == GGML_OP_MUL_MAT) ggml_prec_set_acc(t, GGML_PREC_F32); return t; };
    gate = f32prec(gate);

    ggml_tensor * gain   = ggml_tanh(ctx0, f32prec(build_lora_mm(loop.ctrl_gain[ctrl],   gate)));
    ggml_tensor * forget = ggml_tanh(ctx0, f32prec(build_lora_mm(loop.ctrl_forget[ctrl], gate)));

    return ggml_add(ctx0, ggml_sub(ctx0, cur, ggml_mul(ctx0, forget, cur)), ggml_mul(ctx0, gain, message));
}

ggml_tensor * llama_model_inkling2::graph::build_inputs(bool embd, bool out_ids, bool want_loopcd_coda) {
    inp  = build_inp_mem_hybrid_iswa_rel(hparams.n_relative_extent, hparams.n_swa, hparams.n_relative_extent_mid, want_loopcd_coda);
    attn = inp->get_attn();
    recr = inp->get_recr();

    ggml_tensor * inp_pos = build_inp_pos();
    inp_out_ids = out_ids ? build_inp_out_ids() : nullptr;
    rag = build_inp_ragged((uint32_t) hparams.n_shortconv_l_cache - 1);

    // log-scaled positions: 1 + alpha*log(max(1, (pos + 1)/floor)), multiplies q and r of the full-attention layers
    tau = ggml_scale_bias(ctx0, ggml_cast(ctx0, inp_pos, GGML_TYPE_F32), 1.0f, 1.0f);
    tau = ggml_log(ctx0, ggml_clamp(ctx0, ggml_scale(ctx0, tau, 1.0f/hparams.n_log_scale_floor), 1.0f, INFINITY));
    tau = ggml_reshape_3d(ctx0, ggml_scale_bias(ctx0, tau, hparams.f_log_scale_alpha, 1.0f), 1, 1, n_tokens);

    if (!embd) {
        return nullptr;
    }

    ggml_tensor * cur = build_inp_embd(model.tok_embd);

    // important: do not normalize raw embeddings input (i.e. encoded image embeddings)
    if (ubatch.token) {
        cur = build_norm(cur, model.tok_norm, nullptr, LLM_NORM_RMS, -1);
    }

    return cur;
}

ggml_tensor * llama_model_inkling2::graph::build_layer(int il, int ip, ggml_tensor * cur, std::vector<ggml_tensor *> & blocks,
        ggml_tensor * messages, const loop_layer * loop,
        ggml_tensor ** history_out, ggml_tensor ** sj_idx_out, bool * sj_is_cuda_out) {
    GGML_ASSERT(!messages == !loop);

    const auto & layer = model.layers[il];

    const bool    is_swa       = hparams.is_swa(il);
    const int64_t n_head       = hparams.n_head(il);
    const int64_t n_head_kv    = hparams.n_head_kv(il);
    const int64_t n_embd_head  = hparams.n_embd_head_k(il);
    const int64_t n_embd_k_gqa = n_embd_head*n_head_kv;

    // the message of controller ctrl, [n_embd, n_tokens]
    // fork (INKFLAGS): the strided row views feed only rms_norm and binary ops, which take row strides, so the copies
    // are dropped (same values). LLAMA_INKLING2_VIEW_INPUTS=0 = old graph with ggml_cont.
    static const bool view_inputs = [] { const char * e = getenv("LLAMA_INKLING2_VIEW_INPUTS"); return !e || atoi(e) != 0; }();
    auto row_view = [&](ggml_tensor * t, int j) {
        ggml_tensor * v = ggml_view_2d(ctx0, t, n_embd, n_tokens, t->nb[2], j*t->nb[1]);
        return view_inputs ? v : ggml_cont(ctx0, v);
    };
    auto message = [&](int ctrl) {
        return row_view(messages, ctrl);
    };

    ggml_tensor * state   = recr->mctx->get_r_l(il);
    ggml_tensor * history = nullptr;
    if (recr->conv_span) {
        history = build_rs_conv_span(recr, state, hparams.n_sconv_channels, hparams.n_shortconv_l_cache - 1, ubatch.n_seqs);
    } else {
        // [CONVGATHER] LLAMA_INKLING2_CONV_GATHER=1: one gather of every layer's conv history per graph (a view of it here)
        history = build_rs_all(recr, state, hparams.n_embd_r(), ubatch.n_seqs);
        if (!history) {
            history = build_rs(recr, state, hparams.n_embd_r(), ubatch.n_seqs);
        }
        history = ggml_reshape_3d(ctx0, history, hparams.n_shortconv_l_cache - 1, hparams.n_sconv_channels, ubatch.n_seqs);
    }
    if (history_out) {
        *history_out = history;
    }

    res->t_layer_inp[n_visit++] = cur;

    ggml_tensor * inpSA = cur;

    // attention inputs: shared-norm layers mix one, split-norm layers one each for Q, K and V
    const bool has_shared_norm = layer.attn_norm != nullptr;
    ggml_tensor * inputs[3] = {cur, cur, cur};
    if (layer.attn_res_query) {
        ggml_tensor * mixed = mix(blocks, cur, layer.attn_res_query);
        for (int j = 0; j < 3; ++j) {
            inputs[j] = row_view(mixed, layer.attn_res_query->ne[1] == 1 ? 0 : j);
        }
    }

    // fork (INKGLUE): at decode the Q, K and V gates, then the three input norms, are put back to back so the CUDA backend
    // runs each set in one launch (same values). LLAMA_INKLING2_MM_ORDER=0 = old node order
    static const bool in_order = [] { const char * e = getenv("LLAMA_INKLING2_MM_ORDER"); return !e || atoi(e) != 0; }();
    // [INKGLUE VORDER] the same decode order at verify widths (2..8 tokens), so the per-visit fusions see the same runs
    // there; LLAMA_INKLING2_VERIFY_ORDER=0 = decode only
    static const bool verify_order = [] { const char * e = getenv("LLAMA_INKLING2_VERIFY_ORDER"); return !e || atoi(e) != 0; }();
    // [WST256] GGML_CUDA_WSTABLE bit 256: the same order at 9..64 tokens, so the grouped products run as <= 8-column
    // slices of the grouped launch (ggml-cuda ink_mmgroup) and match a <= 8-token verify column for column
    const bool small_batch = n_tokens == 1 ||
        (verify_order && (n_tokens <= 8 || llama_wstable_group(n_tokens, "inkling2 verify order (grouped products)")));
    const bool group_inputs = in_order && small_batch;

    if (messages) {
        // the messages make the Q, K and V inputs of a SWA layer differ
        for (int j = 0; j < 3; ++j) {
            inputs[j] = control(inputs[j], message(LOOP_CTRL_Q + j), *loop, LOOP_CTRL_Q + j);
        }
        if (group_inputs) {
            for (int j = 0; j < 3; ++j) {
                ggml_build_forward_expand(gf, inputs[j]);
            }
        }
    }

    if (has_shared_norm && messages) {
        for (int j = 0; j < 3; ++j) {
            inputs[j] = build_norm(inputs[j], layer.attn_norm, nullptr, LLM_NORM_RMS, il);
        }
    } else if (has_shared_norm) {
        inputs[0] = build_norm(inputs[0], layer.attn_norm, nullptr, LLM_NORM_RMS, il);
        inputs[1] = inputs[2] = inputs[0];
    } else {
        inputs[0] = build_norm(inputs[0], layer.attn_q_inp_norm, nullptr, LLM_NORM_RMS, il);
        inputs[1] = build_norm(inputs[1], layer.attn_k_inp_norm, nullptr, LLM_NORM_RMS, il);
        inputs[2] = build_norm(inputs[2], layer.attn_v_inp_norm, nullptr, LLM_NORM_RMS, il);
    }
    if (group_inputs) {
        for (int j = 0; j < 3; ++j) {
            ggml_build_forward_expand(gf, inputs[j]);
        }
    }

    // self-attention
    {
        // fork (INKGLUE): the projections that read the same input are made first and back to back, so the CUDA backend
        // runs each such set as one grouped matvec (same products and values). LLAMA_INKLING2_MM_ORDER=0 = old node order
        static const bool mm_order = [] { const char * e = getenv("LLAMA_INKLING2_MM_ORDER"); return !e || atoi(e) != 0; }();
        ggml_tensor * q_mm  = build_lora_mm(layer.wq, inputs[0]);
        ggml_tensor * r_mm  = build_lora_mm(layer.attn_rel, inputs[0]);
        ggml_tensor * s_mm  = build_lora_mm(layer.attn_sink_proj, inputs[0]);
        ggml_tensor * g_mm  = build_lora_mm(layer.wqkv_gate, inputs[0]);
        ggml_tensor * k_mm  = build_lora_mm(layer.wk, inputs[1]);
        ggml_tensor * kp_mm = layer.attn_k_conv_proj ? build_lora_mm(layer.attn_k_conv_proj, inputs[1]) : nullptr;
        ggml_tensor * v_mm  = build_lora_mm(layer.wv, inputs[2]);
        ggml_tensor * vp_mm = layer.attn_v_conv_proj ? build_lora_mm(layer.attn_v_conv_proj, inputs[2]) : nullptr;
        // [SINKLAST] LLAMA_INKLING2_SINK_LAST=1 (default off): the sink projection goes last, so a run of same-format
        // q/r/gate/k/v products (e.g. AI8H next to a Q8_0 sink_proj) stays back to back for the grouped kernels
        static const bool sink_last = [] { const char * e = getenv("LLAMA_INKLING2_SINK_LAST"); return e && atoi(e) != 0; }();
        if (mm_order && small_batch && sink_last) {
            for (ggml_tensor * t : { q_mm, r_mm, g_mm, k_mm, kp_mm, v_mm, vp_mm, s_mm }) {
                if (t) {
                    ggml_build_forward_expand(gf, t);
                }
            }
        } else if (mm_order && small_batch) {
            for (ggml_tensor * t : { q_mm, r_mm, s_mm, g_mm, k_mm, kp_mm, v_mm, vp_mm }) {
                if (t) {
                    ggml_build_forward_expand(gf, t);
                }
            }
        }

        ggml_tensor * Qcur = q_mm;
        ggml_tensor * Kconv = convolve(k_mm, layer.attn_k_conv, kp_mm, state, history, recr, 0);
        ggml_tensor * Vconv = convolve(v_mm, layer.attn_v_conv, vp_mm, state, history, recr, n_embd_k_gqa);
        ggml_tensor * Kcur = Kconv;
        ggml_tensor * Vcur = Vconv;
        ggml_tensor * Rcur = r_mm;

        Qcur = clip(ggml_reshape_3d(ctx0, Qcur, n_embd_head, n_head,    n_tokens), layer.attn_q_clip, hparams.f_qk_clip);
        Kcur = clip(ggml_reshape_3d(ctx0, Kcur, n_embd_head, n_head_kv, n_tokens), nullptr,           hparams.f_qk_clip);
        Vcur = ggml_rms_norm(ctx0, ggml_reshape_3d(ctx0, Vcur, n_embd_head, n_head_kv, n_tokens), hparams.f_norm_rms_eps);
        Rcur = clip(ggml_reshape_3d(ctx0, Rcur, hparams.n_relative, n_head, n_tokens), layer.attn_rel_clip, hparams.f_relative_clip);

        if (!is_swa) {
            Qcur = ggml_mul(ctx0, Qcur, tau);
            Rcur = ggml_mul(ctx0, Rcur, tau);
        }

        // fork (INKGLUE): at decode the k / v convs first, then the q, k, v and r per-head steps back to back, so the CUDA
        // backend runs the per-head steps (and the k / v cache stores) as one launch; same ops. LLAMA_INKLING2_MM_ORDER=0 = off
        if (group_inputs) {
            for (ggml_tensor * t : { Kconv, Vconv, Qcur, Kcur, Vcur, Rcur }) {
                ggml_build_forward_expand(gf, t);
            }
        }

        cb(Qcur, "Qcur", il);
        cb(Kcur, "Kcur", il);
        cb(Vcur, "Vcur", il);
        cb(Rcur, "Rcur", il);

        ggml_tensor * sinks = s_mm;
        cb(sinks, "attn_sinks", il);

        // fork (INKGLUE): r and the sink logits first, so the bias chain below (pad, table, sub, permute, gather, permute,
        // mask add, cast) is one contiguous run of graph nodes that the CUDA backend can launch as one kernel; same ops.
        // LLAMA_INKLING2_REL_ORDER=0 = old node order
        static const bool rel_order = [] { const char * e = getenv("LLAMA_INKLING2_REL_ORDER"); return !e || atoi(e) != 0; }();
        ggml_tensor * sinks_3d = ggml_reshape_3d(ctx0, sinks, 1, n_head, n_tokens);
        if (rel_order) {
            ggml_build_forward_expand(gf, Rcur);
            ggml_build_forward_expand(gf, sinks_3d);
        }

        // project r on the bias table first, then gather by distance: only the gathered bias is n_kv x n_tokens x n_head
        // [FARBIASQD] a table loaded with the far column (LLAMA_INK_FARBIAS_QD=1 only) is used as is instead of padded
        static const bool far_qd_g = [] { const char * e = getenv("LLAMA_INK_FARBIAS_QD"); return e && atoi(e) != 0; }();
        ggml_tensor * rel_bias_pad = (far_qd_g && hparams.is_lsa_layer(il) && layer.attn_rel_bias->ne[1] == (int64_t) hparams.n_relative_extent + 1)
            ? layer.attn_rel_bias
            : ggml_pad(ctx0, layer.attn_rel_bias, 0, 1, 0, 0);
        ggml_tensor * table = ggml_mul_mat(ctx0, rel_bias_pad, Rcur);

        // the sink logit t is per query: exp(s - t)/(1 + sum(exp(s - t))) = exp(s)/(exp(t) + sum(exp(s))), with a zero sink
        table = ggml_sub(ctx0, table, sinks_3d);
        table = ggml_cont(ctx0, ggml_permute(ctx0, table, 1, 0, 2, 3)); // [n_head, extent + 1, n_tokens]

        // per-layer far-distance scalar offset on modified SWA_MID / LSA layers (LLAMA_INK_FAR_BIAS overrides GGUF metadata)
        static const bool far_bias_env_set = [] { const char * e = getenv("LLAMA_INK_FAR_BIAS"); return e && *e; }();
        static const float far_bias_env = [] {
            const char * e = getenv("LLAMA_INK_FAR_BIAS");
            return e && *e ? (float) atof(e) : 0.0f;
        }();
        const float far_bias = far_bias_env_set ? far_bias_env : hparams.lsa_far_bias(il);
        if (far_bias != 0.0f && (hparams.is_swa_mid(il) || hparams.is_lsa_layer(il))) {
            const int64_t E_near = std::min<int64_t>(hparams.n_relative_extent, table->ne[1] - 1);
            const int64_t n_far  = table->ne[1] - E_near;
            ggml_tensor * near_rows = ggml_cont(ctx0, ggml_view_3d(ctx0, table, n_head, E_near, n_tokens, table->nb[1], table->nb[2], 0));
            ggml_tensor * far_rows  = ggml_cont(ctx0, ggml_view_3d(ctx0, table, n_head, n_far,  n_tokens, table->nb[1], table->nb[2], E_near*table->nb[1]));
            far_rows = ggml_scale_bias(ctx0, far_rows, 1.0f, far_bias);
            table = ggml_concat(ctx0, near_rows, far_rows, 1);
        }

        // fork (INKGLUE): one zero-sink fill per graph instead of one per visit (same values). LLAMA_INKLING2_SINK_ONCE=0 = old
        static const bool sink_once = [] { const char * e = getenv("LLAMA_INKLING2_SINK_ONCE"); return !e || atoi(e) != 0; }();
        if (!sink_once) {
            sinks = ggml_fill(ctx0, ggml_new_tensor_1d(ctx0, GGML_TYPE_F32, n_head), 0.0f);
        } else {
            if (!zero_sinks || zero_sinks->ne[0] != n_head) {
                zero_sinks = ggml_fill(ctx0, ggml_new_tensor_1d(ctx0, GGML_TYPE_F32, n_head), 0.0f);
            }
            sinks = zero_sinks;
        }

        // gathers the bias by distance (dense) or attends over the INKLSA compact set (full-attention visits)
        // the output gate: out * sigmoid(gate), inside the attention when INKATTN takes the visit (g_mm is made early, INKGLUE order)
        cur = build_attn_rel(inp, Qcur, Kcur, Vcur, table, sinks, 1.0f/sqrtf(n_embd_head), il, g_mm, sj_idx_out, sj_is_cuda_out);
        cur = convolve(build_lora_mm(layer.wo, cur), layer.attn_post_conv, nullptr, state, history, recr, 2*n_embd_k_gqa);
        cb(cur, "attn_out", il);
    }

    // the first layer of each block starts a new residual stream, the earlier one joins the mixed blocks
    if (ip % hparams.attn_res_block_size == 0) {
        blocks.push_back(inpSA);
    } else {
        cur = ggml_add(ctx0, inpSA, cur);
    }

    ggml_tensor * ffn_inp = cur;
    cb(ffn_inp, "ffn_inp", il);

    // MoE
    cur = ggml_reshape_2d(ctx0, mix(blocks, cur, layer.ffn_res_query), n_embd, n_tokens);
    if (messages) {
        cur = control(cur, message(LOOP_CTRL_FFN), *loop, LOOP_CTRL_FFN);
    }
    cur = build_norm(cur, layer.ffn_norm, nullptr, LLM_NORM_RMS, il);

    // fork (LOOPSCALE): the per-pass expert row scales of this visit, consumed by the next build_moe_ffn
    {
        const auto * im = dynamic_cast<const llama_model_inkling2 *>(&model);
        ggml_tensor * ps_gate_up = nullptr;
        ggml_tensor * ps_down    = nullptr;
        int pass = 0;
        if (im && im->pass_scales(il, ip, &ps_gate_up, &ps_down, &pass)) {
            moe_pass_scale_gate_up = llama_pass_scale_plane(ctx0, ps_gate_up, pass);
            moe_pass_scale_down    = llama_pass_scale_plane(ctx0, ps_down, pass);
        }
    }

    // fork (EXPMIX): the hot/cold banks of a split layer, or the selftest views of a one-bank layer
    {
        const auto * im = dynamic_cast<const llama_model_inkling2 *>(&model);
        if (im && ip < (int) im->expmix.size() && im->expmix[ip].on()) {
            moe_split = im->expmix[ip];
        } else if (llama_expmix_selftest() > 0 && layer.ffn_gate_up_exps && layer.ffn_down_exps) {
            moe_split = llama_expmix_self_bank(ctx0, layer.ffn_gate_up_exps, layer.ffn_down_exps,
                    layer.ffn_up_exps_s, layer.ffn_down_exps_s, llama_expmix_selftest());
        }
    }

    cur = build_moe_ffn(cur,
            layer.ffn_gate_inp,
            nullptr,
            nullptr,
            layer.ffn_down_exps,
            layer.ffn_exp_probs_b,
            hparams.n_expert,
            hparams.n_expert_used(il),
            LLM_FFN_SITU, true,
            hparams.expert_weights_scale,
            LLAMA_EXPERT_GATING_FUNC_TYPE_SIGMOID,
            il,
            nullptr,
            layer.ffn_gate_up_exps,
            layer.ffn_up_exps_s,
            layer.ffn_gate_exps_s,
            layer.ffn_down_exps_s);

    cur = convolve(cur, layer.ffn_post_conv, nullptr, state, history, recr, 2*n_embd_k_gqa + n_embd);
    cb(cur, "ffn_out", il);

    cur = ggml_add(ctx0, ffn_inp, cur);
    cur = build_cvec(cur, il);
    cb(cur, "l_out", il);

    // fork (INKGLUE): at decode the FFN tail (weighted sum, conv, residual) is made before the next layer's state reads,
    // so it is one contiguous run that the CUDA backend can launch as one kernel; same ops. LLAMA_INKLING2_MM_ORDER=0 = off
    if (group_inputs) {
        ggml_build_forward_expand(gf, cur);
    }

    return cur;
}

ggml_tensor * llama_model_inkling2::graph::build_layer_readonly(int il, int ip, ggml_tensor * cur, std::vector<ggml_tensor *> & blocks,
        ggml_tensor * history, ggml_tensor * sj_idx_readonly, bool sj_is_cuda) {
    const auto & layer = model.layers[il];

    const bool    is_swa       = hparams.is_swa(il);
    const int64_t n_head       = hparams.n_head(il);
    const int64_t n_head_kv    = hparams.n_head_kv(il);
    const int64_t n_embd_head  = hparams.n_embd_head_k(il);
    const int64_t n_embd_k_gqa = n_embd_head*n_head_kv;

    static const bool view_inputs = [] { const char * e = getenv("LLAMA_INKLING2_VIEW_INPUTS"); return !e || atoi(e) != 0; }();
    auto row_view = [&](ggml_tensor * t, int j) {
        ggml_tensor * v = ggml_view_2d(ctx0, t, n_embd, n_tokens, t->nb[2], j*t->nb[1]);
        return view_inputs ? v : ggml_cont(ctx0, v);
    };

    ggml_tensor * inpSA = cur;

    const bool has_shared_norm = layer.attn_norm != nullptr;
    ggml_tensor * inputs[3] = {cur, cur, cur};
    if (layer.attn_res_query) {
        ggml_tensor * mixed = mix(blocks, cur, layer.attn_res_query);
        for (int j = 0; j < 3; ++j) {
            inputs[j] = row_view(mixed, layer.attn_res_query->ne[1] == 1 ? 0 : j);
        }
    }

    if (has_shared_norm) {
        inputs[0] = build_norm(inputs[0], layer.attn_norm, nullptr, LLM_NORM_RMS, il);
        inputs[1] = inputs[2] = inputs[0];
    } else {
        inputs[0] = build_norm(inputs[0], layer.attn_q_inp_norm, nullptr, LLM_NORM_RMS, il);
        inputs[1] = build_norm(inputs[1], layer.attn_k_inp_norm, nullptr, LLM_NORM_RMS, il);
        inputs[2] = build_norm(inputs[2], layer.attn_v_inp_norm, nullptr, LLM_NORM_RMS, il);
    }

    // self-attention (read-only: zero KV/SJ-KVaRN/INKLSA/conv-state writes)
    {
        ggml_tensor * q_mm  = build_lora_mm(layer.wq, inputs[0]);
        ggml_tensor * r_mm  = build_lora_mm(layer.attn_rel, inputs[0]);
        ggml_tensor * s_mm  = build_lora_mm(layer.attn_sink_proj, inputs[0]);
        ggml_tensor * g_mm  = build_lora_mm(layer.wqkv_gate, inputs[0]);
        ggml_tensor * k_mm  = build_lora_mm(layer.wk, inputs[1]);
        ggml_tensor * kp_mm = layer.attn_k_conv_proj ? build_lora_mm(layer.attn_k_conv_proj, inputs[1]) : nullptr;
        ggml_tensor * v_mm  = build_lora_mm(layer.wv, inputs[2]);
        ggml_tensor * vp_mm = layer.attn_v_conv_proj ? build_lora_mm(layer.attn_v_conv_proj, inputs[2]) : nullptr;

        ggml_tensor * Qcur  = q_mm;
        ggml_tensor * Kcur  = convolve_readonly(k_mm, layer.attn_k_conv, kp_mm, history, 0);
        ggml_tensor * Vcur  = convolve_readonly(v_mm, layer.attn_v_conv, vp_mm, history, n_embd_k_gqa);
        ggml_tensor * Rcur  = r_mm;

        Qcur = clip(ggml_reshape_3d(ctx0, Qcur, n_embd_head, n_head,    n_tokens), layer.attn_q_clip, hparams.f_qk_clip);
        Kcur = clip(ggml_reshape_3d(ctx0, Kcur, n_embd_head, n_head_kv, n_tokens), nullptr,           hparams.f_qk_clip);
        Vcur = ggml_rms_norm(ctx0, ggml_reshape_3d(ctx0, Vcur, n_embd_head, n_head_kv, n_tokens), hparams.f_norm_rms_eps);
        Rcur = clip(ggml_reshape_3d(ctx0, Rcur, hparams.n_relative, n_head, n_tokens), layer.attn_rel_clip, hparams.f_relative_clip);

        if (!is_swa) {
            Qcur = ggml_mul(ctx0, Qcur, tau);
            Rcur = ggml_mul(ctx0, Rcur, tau);
        }

        ggml_tensor * sinks_3d = ggml_reshape_3d(ctx0, s_mm, 1, n_head, n_tokens);
        ggml_tensor * rel_bias_pad = (hparams.is_lsa_layer(il) && layer.attn_rel_bias->ne[1] == (int64_t) hparams.n_relative_extent + 1)
            ? layer.attn_rel_bias
            : ggml_pad(ctx0, layer.attn_rel_bias, 0, 1, 0, 0);
        ggml_tensor * table = ggml_mul_mat(ctx0, rel_bias_pad, Rcur);
        table = ggml_sub(ctx0, table, sinks_3d);
        table = ggml_cont(ctx0, ggml_permute(ctx0, table, 1, 0, 2, 3)); // [n_head, extent + 1, n_tokens]

        static const bool far_bias_env_set = [] { const char * e = getenv("LLAMA_INK_FAR_BIAS"); return e && *e; }();
        static const float far_bias_env = [] {
            const char * e = getenv("LLAMA_INK_FAR_BIAS");
            return e && *e ? (float) atof(e) : 0.0f;
        }();
        const float far_bias = far_bias_env_set ? far_bias_env : hparams.lsa_far_bias(il);
        if (far_bias != 0.0f && (hparams.is_swa_mid(il) || hparams.is_lsa_layer(il))) {
            const int64_t E_near = std::min<int64_t>(hparams.n_relative_extent, table->ne[1] - 1);
            const int64_t n_far  = table->ne[1] - E_near;
            ggml_tensor * near_rows = ggml_cont(ctx0, ggml_view_3d(ctx0, table, n_head, E_near, n_tokens, table->nb[1], table->nb[2], 0));
            ggml_tensor * far_rows  = ggml_cont(ctx0, ggml_view_3d(ctx0, table, n_head, n_far,  n_tokens, table->nb[1], table->nb[2], E_near*table->nb[1]));
            far_rows = ggml_scale_bias(ctx0, far_rows, 1.0f, far_bias);
            table = ggml_concat(ctx0, near_rows, far_rows, 1);
        }

        if (!zero_sinks || zero_sinks->ne[0] != n_head) {
            zero_sinks = ggml_fill(ctx0, ggml_new_tensor_1d(ctx0, GGML_TYPE_F32, n_head), 0.0f);
        }
        ggml_tensor * sinks = zero_sinks;

        cur = build_attn_rel_readonly(inp, Qcur, Kcur, Vcur, table, sinks, 1.0f/sqrtf(n_embd_head), il, g_mm, sj_idx_readonly, sj_is_cuda);
        cur = convolve_readonly(build_lora_mm(layer.wo, cur), layer.attn_post_conv, nullptr, history, 2*n_embd_k_gqa);
    }

    if (ip % hparams.attn_res_block_size == 0) {
        blocks.push_back(inpSA);
    } else {
        cur = ggml_add(ctx0, inpSA, cur);
    }

    ggml_tensor * ffn_inp = cur;

    cur = ggml_reshape_2d(ctx0, mix(blocks, cur, layer.ffn_res_query), n_embd, n_tokens);
    cur = build_norm(cur, layer.ffn_norm, nullptr, LLM_NORM_RMS, il);

    cur = build_moe_ffn(cur,
            layer.ffn_gate_inp,
            nullptr,
            nullptr,
            layer.ffn_down_exps,
            layer.ffn_exp_probs_b,
            hparams.n_expert,
            hparams.n_expert_used(il),
            LLM_FFN_SITU, true,
            hparams.expert_weights_scale,
            LLAMA_EXPERT_GATING_FUNC_TYPE_SIGMOID,
            il,
            nullptr,
            layer.ffn_gate_up_exps,
            layer.ffn_up_exps_s,
            layer.ffn_gate_exps_s,
            layer.ffn_down_exps_s);

    cur = convolve_readonly(cur, layer.ffn_post_conv, nullptr, history, 2*n_embd_k_gqa + n_embd);
    cur = ggml_add(ctx0, ffn_inp, cur);
    cur = build_cvec(cur, il);

    return cur;
}

// [LOOPCD] the lm-head projection of build_output, split out so the LoopCD-Logits reference pass can reuse it; with
// LoopCD off build_output calls it once on the same tensor as before (identical graph)
ggml_tensor * llama_model_inkling2::graph::project_lm_head(ggml_tensor * cur) {
    // [HEADTIERS] tiered head: the logits come out in vocabulary order over the real tokens only (no trim needed)
    if (model.output_tier[0] != nullptr) {
        const int n_tiers = model.output_tier[2] ? 3 : model.output_tier[1] ? 2 : 1;
        // a LoRA (refused at adapter load) or a Hadamard rotation keyed on a tier would be silently dropped here
        for (int t = 0; t < n_tiers; ++t) {
            if (hadamard_rotations != nullptr && hadamard_rotations->count(model.output_tier[t])) {
                GGML_ABORT("inkling2: a Hadamard rotation on the frequency-tiered output head is not supported");
            }
        }
        cur = llama_head_tiers_logits(ctx0, model.output_tier, n_tiers, model.output_tier_map, cur);
        if (hparams.f_final_logit_softcapping != 0.0f) {
            const float cap = hparams.f_final_logit_softcapping;
            cur = ggml_scale(ctx0, ggml_tanh(ctx0, ggml_scale(ctx0, cur, 1.0f/cap)), cap);
        }
        return cur;
    }

    // lm_head. fork (INKSTACK): only the n_vocab_unpadded real rows go through the matmul (the 966 padded rows were
    // computed and then dropped). Lossless: every kept logit is the same row dot product. Off with LLAMA_INK_HEAD_FULL=1,
    // and skipped when a LoRA or a Hadamard rotation is keyed on the full head tensor.
    static const bool head_full = [] { const char * e = getenv("LLAMA_INK_HEAD_FULL"); return e && atoi(e) != 0; }();
    ggml_tensor * head = model.output;
    // [HEADLOAN] keep model.output unwrapped while lent in host memory so the scheduler sees its weights buffer
    // directly and runs the head on CPU instead of copying a view back to CUDA compute memory
    const bool head_host_lent = llama_ink_headloan_wanted(model.arch) && head->buffer && ggml_backend_buffer_is_host(head->buffer);
    if (!head_full && !head_host_lent && hparams.n_vocab_unpadded > 0 && hparams.n_vocab_unpadded < head->ne[1] &&
            (loras == nullptr || loras->empty()) &&
            (hadamard_rotations == nullptr || hadamard_rotations->find(head) == hadamard_rotations->end())) {
        int64_t n_rows = hparams.n_vocab_unpadded;
        // 16-row slab formats (AIT*_U, AIF25_U, AIT*_U2, AIF*_U2, AI6.5NL, AIF25_V3, and upcoming AI8H) require row counts aligned to 16
        if (ggml_ai4_is_unit(head->type) || head->type == GGML_TYPE_AIF25_U || ggml_ai4v2_rate(head->type) > 0 ||
                head->type == GGML_TYPE_AIF25_U2 || head->type == GGML_TYPE_AIF175_U2 || head->type == GGML_TYPE_AIF25_U2_512 ||
                head->type == GGML_TYPE_AI65NL || head->type == GGML_TYPE_AI8H || head->type == GGML_TYPE_S4G64 ||
                head->type == GGML_TYPE_AIF25_V3 || head->type == GGML_TYPE_AIF25_V3_128 ||
                head->type == GGML_TYPE_AIF35_V3 || head->type == GGML_TYPE_AIF35_V3_128) {
            n_rows = std::min<int64_t>(head->ne[1], GGML_PAD(n_rows, 16));
        }
        if (n_rows < head->ne[1]) {
            head = ggml_view_2d(ctx0, head, head->ne[0], n_rows, head->nb[1], 0);
        }
    }
    ggml_tensor * head_in = cur;
    cur = build_lora_mm(head, cur);
    ggml_prec_set_acc(cur, GGML_PREC_F32);
    cur = build_head_hotword(cur, head_in); // HOTWORD-ROWS (LLAMA_HEAD_HOTWORD; unchanged when unset)

    if (hparams.f_final_logit_softcapping != 0.0f) {
        const float cap = hparams.f_final_logit_softcapping;

        cur = ggml_scale(ctx0, ggml_tanh(ctx0, ggml_scale(ctx0, cur, 1.0f/cap)), cap);
    }

    // drop the padded vocabulary
    if (cur->ne[0] != (int64_t) hparams.n_vocab_unpadded) {
        cur = ggml_cont(ctx0, ggml_view_2d(ctx0, cur, hparams.n_vocab_unpadded, cur->ne[1], cur->nb[1], 0));
    }

    return cur;
}

void llama_model_inkling2::graph::build_output(ggml_tensor * cur, const std::vector<ggml_tensor *> & blocks,
        ggml_tensor * h_ref, const std::vector<ggml_tensor *> * blocks_ref,
        int loopcd_mode, float loopcd_w, bool loopcd_head_raw) {
    cur = ggml_reshape_2d(ctx0, mix(blocks, cur, model.output_res_query), n_embd, n_tokens);
    if (loopcd_mode == 1 && loopcd_w != 0.0f && h_ref != nullptr) {
        ggml_tensor * h_ref_m = (!loopcd_head_raw && blocks_ref != nullptr)
                ? ggml_reshape_2d(ctx0, mix(*blocks_ref, h_ref, model.output_res_query), n_embd, n_tokens)
                : h_ref;
        cur = ggml_add(ctx0, cur, ggml_scale(ctx0, ggml_sub(ctx0, cur, h_ref_m), loopcd_w));
    }
    cur = build_norm(cur, model.output_norm, nullptr, LLM_NORM_RMS, -1);

    // after the last visit: the final normed state
    GGML_ASSERT(n_visit == n_layer);
    res->t_layer_inp[n_layer] = cur;

    if (inp_out_ids) {
        cur = ggml_get_rows(ctx0, cur, inp_out_ids);
    }

    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    cur = project_lm_head(cur);

    cb(cur, "result_output", -1);
    res->t_logits = cur;

    if (loopcd_mode == 2 && loopcd_w != 0.0f && h_ref != nullptr && n_outputs > 0) {
        ggml_tensor * h_ref_m = (!loopcd_head_raw && blocks_ref != nullptr)
                ? ggml_reshape_2d(ctx0, mix(*blocks_ref, h_ref, model.output_res_query), n_embd, n_tokens)
                : h_ref;
        if (inp_out_ids) {
            h_ref_m = ggml_get_rows(ctx0, h_ref_m, inp_out_ids);
        }
        h_ref_m = build_norm(h_ref_m, model.output_norm, nullptr, LLM_NORM_RMS, -1);
        ggml_tensor * ref_logits = project_lm_head(h_ref_m);
        cb(ref_logits, "result_output_ref", -1);
        res->t_logits_ref = ref_logits;
    }
}

void llama_model_inkling2::graph::build_output_ref(ggml_tensor * cur_ref, const std::vector<ggml_tensor *> & blocks_ref) {
    if (n_outputs <= 0 || cur_ref == nullptr) {
        return;
    }
    ggml_tensor * h = ggml_reshape_2d(ctx0, mix(blocks_ref, cur_ref, model.output_res_query), n_embd, n_tokens);
    h = build_norm(h, model.output_norm, nullptr, LLM_NORM_RMS, -1);
    if (inp_out_ids) {
        h = ggml_get_rows(ctx0, h, inp_out_ids);
    }
    ggml_tensor * ref_logits = project_lm_head(h);
    cb(ref_logits, "result_output_ref", -1);
    res->t_logits_ref = ref_logits;
}

llama_model_inkling2::graph::graph(const llm_graph_params & params) : llm_graph_context(params) {
    ggml_tensor * cur = build_inputs();

    std::vector<ggml_tensor *> blocks;
    for (int il = 0; il < n_layer; ++il) {
        cur = build_layer(il, il, cur, blocks);
    }

    build_output(cur, blocks);
}
