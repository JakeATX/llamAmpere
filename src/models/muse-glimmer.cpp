#include "../llama-head-tiers.h"
#include "../llama-impl.h"
#include "models.h"

#include <stdexcept>
#include <string>
#include <vector>

// [HEADTIERS] every map entry must name a row of the tiers (the graph's GET_ROWS does not check).
static void muse_glimmer_check_output_tier_map(const llama_model_muse_glimmer & model) {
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
            throw std::runtime_error("muse-glimmer: output_tier_map[" + std::to_string(i) + "] = " + std::to_string(m[i]) +
                    " is outside the " + std::to_string(n_rows) + " tier rows");
        }
    }
}

void llama_model_muse_glimmer::load_arch_data_post() {
    muse_glimmer_check_output_tier_map(*this);
}

void llama_model_muse_glimmer::load_arch_hparams(llama_model_loader & ml) {
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, hparams.f_norm_rms_eps);
    ml.get_key(LLM_KV_ATTENTION_SLIDING_WINDOW,    hparams.n_swa);
    ml.get_key(LLM_KV_FINAL_LOGIT_SOFTCAPPING,     hparams.f_final_logit_softcapping, false);
    ml.get_key(LLM_KV_LOGIT_SCALE,                 hparams.f_logit_scale);
    ml.get_key(LLM_KV_ROPE_HALF_LAYOUT,            hparams.rope_half_layout, false);

    hparams.rope_freq_base_train_swa = hparams.rope_freq_base_train;
    ml.get_key(LLM_KV_ROPE_FREQ_BASE_SWA, hparams.rope_freq_base_train_swa, false);

    hparams.swa_type = LLAMA_SWA_TYPE_STANDARD;
    load_swa_pattern(ml, 4);
    hparams.rope_pattern = hparams.is_swa_impl;

    switch (hparams.n_layer()) {
        case 52: type = LLM_TYPE_30B; break;
        default: type = LLM_TYPE_UNKNOWN;
    }
}

void llama_model_muse_glimmer::load_arch_tensors(llama_model_loader & ml) {
    LLAMA_LOAD_LOCALS;

    tok_embd    = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD,  "weight"), {n_embd, n_vocab}, 0);
    output_norm = create_tensor(tn(LLM_TENSOR_OUTPUT_NORM, "weight"), {n_embd}, 0);

    // [HEADTIERS] a frequency-tiered head (output_tier0..2 + output_tier_map, no output.weight) loads only with
    // LLAMA_HEAD_TIERS=1; a single-head file loads as before with the flag on or off.
    const bool tiered = ml.get_tensor_meta(tn(LLM_TENSOR_OUTPUT_TIER_MAP).str().c_str()) != nullptr;
    if (tiered && !llama_head_tiers_enabled()) {
        throw std::runtime_error("muse-glimmer: this file has a frequency-tiered output head (output_tier*); load it with LLAMA_HEAD_TIERS=1");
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
        output_tier_map = create_tensor(tn(LLM_TENSOR_OUTPUT_TIER_MAP), {n_vocab}, 0);
        if (output_tier[0] == nullptr || output_tier_map->type != GGML_TYPE_I32 || n_rows < n_vocab) {
            throw std::runtime_error("muse-glimmer: tiered output head needs output_tier0 and an I32 output_tier_map covering the vocabulary");
        }
        LLAMA_LOG_INFO("%s: [HEADTIERS] output head in %d tier(s): %s%s%s (%lld rows)\n", __func__,
                       output_tier[2] ? 3 : output_tier[1] ? 2 : 1, ggml_type_name(output_tier[0]->type),
                       output_tier[1] ? (std::string("/") + ggml_type_name(output_tier[1]->type)).c_str() : "",
                       output_tier[2] ? (std::string("/") + ggml_type_name(output_tier[2]->type)).c_str() : "", (long long) n_rows);
    } else {
        output = create_tensor(tn(LLM_TENSOR_OUTPUT, "weight"), {n_embd, n_vocab}, 0);
    }

    for (int i = 0; i < n_layer; ++i) {
        auto & layer = layers[i];

        // Pre/post-attention norms (Muse Glimmer's `weight + 1` applied at conversion time).
        layer.attn_norm      = create_tensor(tn(LLM_TENSOR_ATTN_NORM,      "weight", i), {n_embd}, 0);
        layer.attn_post_norm = create_tensor(tn(LLM_TENSOR_ATTN_POST_NORM, "weight", i), {n_embd}, 0);

        // Q/K/V/O projections.
        create_tensor_qkv(layer, i, n_embd, n_embd_head_k * n_head, n_embd_k_gqa, n_embd_v_gqa, 0);
        layer.wo = create_tensor(tn(LLM_TENSOR_ATTN_OUT, "weight", i), {n_embd_head_k * n_head, n_embd}, 0);

        // QK-norm. Weights are synthesized at conversion time to absorb `qk_scale_factor`.
        layer.attn_q_norm = create_tensor(tn(LLM_TENSOR_ATTN_Q_NORM, "weight", i), {n_embd_head_k}, 0);
        layer.attn_k_norm = create_tensor(tn(LLM_TENSOR_ATTN_K_NORM, "weight", i), {n_embd_head_k}, 0);

        // Attention output gate: sigmoid(gate) * attn_out before o_proj (same as afmoe).
        layer.wqkv_gate = create_tensor(tn(LLM_TENSOR_ATTN_GATE, "weight", i), {n_embd, n_embd_head_k * n_head}, 0);

        // Pre/post-FFN norms (FFN_PRE_NORM is aliased to LLM_TENSOR_FFN_NORM).
        layer.ffn_norm      = create_tensor(tn(LLM_TENSOR_FFN_NORM,      "weight", i), {n_embd}, 0);
        layer.ffn_post_norm = create_tensor(tn(LLM_TENSOR_FFN_POST_NORM, "weight", i), {n_embd}, 0);

        // Dense FFN (unlike afmoe, no MoE branches). The size can differ from layer to layer.
        const int64_t n_ff_il = hparams.n_ff(i);
        layer.ffn_gate = create_tensor(tn(LLM_TENSOR_FFN_GATE, "weight", i), {n_embd, n_ff_il}, 0);
        layer.ffn_down = create_tensor(tn(LLM_TENSOR_FFN_DOWN, "weight", i), {n_ff_il, n_embd}, 0);
        layer.ffn_up   = create_tensor(tn(LLM_TENSOR_FFN_UP,   "weight", i), {n_embd, n_ff_il}, 0);
    }
}

llama_model_muse_glimmer::graph::graph(const llm_graph_params & params)
    : llm_graph_context(params) {
    const int64_t n_embd_head = hparams.n_embd_head_v();
    GGML_ASSERT(n_embd_head == hparams.n_embd_head_k());

    // Different to f_norm_rms_eps for post-attn / post-FFN norms
    const float post_norm_eps = 1e-8f;

    ggml_tensor * cur;
    ggml_tensor * inpL;

    inpL = build_inp_embd(model.tok_embd);
    inpL = build_norm(inpL, nullptr, nullptr, LLM_NORM_RMS, -1);
    cb(inpL, "embd_norm", -1);

    ggml_tensor * inp_pos = build_inp_pos();
    auto * inp_attn = build_attn_inp_kv_iswa();
    ggml_tensor * inp_out_ids = build_inp_out_ids();

    const float kq_scale = 1.0f / sqrtf(float(n_embd_head));

    // Generalized look-ahead predictive KV fetch-ahead across global LSA layers (zero overhead in Stage 1/2;
    // fires automatically 3 layers ahead during intervening SWA layers once Dynamic Tiered KV enters Stage 3).
    const auto j3_plan = build_attn_lsa_j3_plan(inp_attn ? inp_attn->sj_base.get() : nullptr);
    auto stale_query = [&](ggml_tensor * resid, int target) -> ggml_tensor * {
        const auto & layer = model.layers[target];
        ggml_tensor * hn = build_norm(resid, layer.attn_norm, nullptr, LLM_NORM_RMS, target);
        ggml_tensor * sq = nullptr;
        if (layer.wq) {
            sq = build_lora_mm(layer.wq, hn, layer.wq_s);
            if (layer.bq) {
                sq = ggml_add(ctx0, sq, layer.bq);
            } else if (layer.wq_b) {
                sq = ggml_add(ctx0, sq, layer.wq_b);
            }
        } else if (layer.wqkv) {
            ggml_tensor * qkv = build_lora_mm(layer.wqkv, hn, layer.wqkv_s);
            if (layer.wqkv_b) {
                qkv = ggml_add(ctx0, qkv, layer.wqkv_b);
            }
            sq = ggml_view_2d(ctx0, qkv, n_embd_head * n_head, n_tokens, qkv->nb[1], 0);
        } else {
            return nullptr;
        }
        sq = ggml_reshape_3d(ctx0, ggml_cont(ctx0, sq), n_embd_head, n_head, n_tokens);
        sq = build_norm(sq, layer.attn_q_norm, nullptr, LLM_NORM_RMS, target);
        return build_rope(sq, inp_pos, target);
    };

    for (int il = 0; il < n_layer; ++il) {
        // expose per-layer residual for speculative drafts (see LLM_KV_TARGET_LAYERS).
        res->t_layer_inp[il] = inpL;

        build_attn_lsa_j3_step(j3_plan, il, inpL, stale_query);

        ggml_tensor * inpSA = inpL;

        // pre-attention norm (weight+1 folded at conversion time)
        cur = build_norm(inpL, model.layers[il].attn_norm, NULL, LLM_NORM_RMS, il);
        cb(cur, "attn_norm", il);

        // self-attention: attention output gate around SDPA (afmoe.cpp:147-191)
        {
            ggml_tensor * attn_inp = cur;  // save input for gate computation

            auto [Qcur, Kcur, Vcur] = build_qkv(model.layers[il], cur,
                    n_embd_head, n_head, n_head_kv, il);

            // QK-norm. attn_q_norm weight was synthesized at conversion to broadcast
            // qk_scale_factor across head_dim; attn_k_norm is identity (ones).
            Qcur = build_norm(Qcur, model.layers[il].attn_q_norm, NULL, LLM_NORM_RMS, il);
            Kcur = build_norm(Kcur, model.layers[il].attn_k_norm, NULL, LLM_NORM_RMS, il);
            cb(Qcur, "Qcur_normed", il);
            cb(Kcur, "Kcur_normed", il);

            Qcur = build_rope(Qcur, inp_pos, il);
            cb(Qcur, "Qcur_rope", il);

            Kcur = build_rope(Kcur, inp_pos, il);
            cb(Kcur, "Kcur_rope", il);

            // SDPA. wo is deferred; the gate goes between attn_out and o_proj.
            cur = build_attn(inp_attn,
                    NULL, NULL, NULL,
                    Qcur, Kcur, Vcur, nullptr, nullptr, nullptr, kq_scale, il);
            cb(cur, "attn_out", il);

            if (il == n_layer - 1 && inp_out_ids) {
                cur      = ggml_get_rows(ctx0, cur,      inp_out_ids);
                attn_inp = ggml_get_rows(ctx0, attn_inp, inp_out_ids);
                inpSA    = ggml_get_rows(ctx0, inpSA,    inp_out_ids);
            }

            // gate = wqkv_gate @ attn_inp (from pre-attn hidden state)
            ggml_tensor * gate = build_lora_mm(model.layers[il].wqkv_gate, attn_inp, model.layers[il].wqkv_gate_s);
            cb(gate, "attn_gate_proj", il);

            gate = ggml_sigmoid(ctx0, gate);
            cb(gate, "attn_gate_sig", il);
            cur = ggml_mul(ctx0, cur, gate);
            cb(cur, "attn_gated", il);

            cur = build_lora_mm(model.layers[il].wo, cur, model.layers[il].wo_s);
            cb(cur, "attn_o_proj", il);
        }

        cur = ggml_rms_norm(ctx0, cur, post_norm_eps);
        cur = ggml_mul(ctx0, cur, model.layers[il].attn_post_norm);
        cb(cur, "attn_post_norm", il);

        ggml_tensor * ffn_inp = ggml_add(ctx0, cur, inpSA);
        cb(ffn_inp, "ffn_inp", il);

        // pre-FFN norm
        cur = build_norm(ffn_inp, model.layers[il].ffn_norm, NULL, LLM_NORM_RMS, il);
        cb(cur, "ffn_norm", il);

        // SwiGLU dense FFN
        cur = build_ffn(cur,
                model.layers[il].ffn_up,   NULL, model.layers[il].ffn_up_s,
                model.layers[il].ffn_gate, NULL, model.layers[il].ffn_gate_s,
                model.layers[il].ffn_down, NULL, model.layers[il].ffn_down_s,
                NULL,
                LLM_FFN_SILU, LLM_FFN_PAR, il);
        cb(cur, "ffn_out", il);

        cur = ggml_rms_norm(ctx0, cur, post_norm_eps);
        cur = ggml_mul(ctx0, cur, model.layers[il].ffn_post_norm);
        cb(cur, "ffn_post_norm", il);

        cur = ggml_add(ctx0, cur, ffn_inp);
        cur = build_cvec(cur, il);
        cb(cur, "l_out", il);

        inpL = cur;
    }

    cur = inpL;

    // final norm
    cur = build_norm(cur, model.output_norm, NULL, LLM_NORM_RMS, -1);
    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    // lm_head, followed by output multiplier
    if (model.output_tier[0] != nullptr) {
        const int n_tiers = model.output_tier[2] ? 3 : model.output_tier[1] ? 2 : 1;
        for (int t = 0; t < n_tiers; ++t) {
            if (hadamard_rotations != nullptr && hadamard_rotations->count(model.output_tier[t])) {
                GGML_ABORT("muse-glimmer: a Hadamard rotation on the frequency-tiered output head is not supported");
            }
        }
        cur = llama_head_tiers_logits(ctx0, model.output_tier, n_tiers, model.output_tier_map, cur);
    } else {
        cur = build_lora_mm(model.output, cur, model.output_s);
    }
    cur = ggml_scale(ctx0, cur, hparams.f_logit_scale);

    // Final logit tanh softcap (from gemma3.cpp).
    if (hparams.f_final_logit_softcapping) {
        cur = ggml_scale(ctx0, cur, 1.0f / hparams.f_final_logit_softcapping);
        cur = ggml_tanh(ctx0, cur);
        cur = ggml_scale(ctx0, cur, hparams.f_final_logit_softcapping);
    }

    cb(cur, "result_output", -1);
    res->t_logits = cur;
}

std::unique_ptr<llm_graph_context> llama_model_muse_glimmer::build_arch_graph(const llm_graph_params & params) const {
    return std::make_unique<graph>(params);
}
