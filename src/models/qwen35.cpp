#include "../llama-head-tiers.h"
#include "models.h"
#include "ggml-tree1seq.h"
#include "llama-impl.h"
#include "llama-hydra.h"
#include "llama-lsa.h"
#include "llama-kv-cache.h"
#include "llama-memory-recurrent.h"
#include "llama-mtp-chain-sample.h"

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <vector>

// Output-row gather indices, or nullptr when every row is an output (decode, speculative verify,
// MTP drafts): the gather would then be an identity copy. The graph topology still depends only on
// n_outputs vs n_tokens, which graph reuse already compares. Pipeline parallelism keeps the gather
// for a constant topology (see build_inp_out_ids()).
static ggml_tensor * qwen35_build_inp_out_ids(const llm_graph_context & g) {
    if (g.n_outputs == g.n_tokens && !g.cparams.pipeline_parallel) {
        return nullptr;
    }
    return g.build_inp_out_ids();
}

void llama_model_qwen35::load_arch_hparams(llama_model_loader & ml) {
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS,       hparams.f_norm_rms_eps);
    ml.get_key_or_arr(LLM_KV_ROPE_DIMENSION_SECTIONS,    hparams.rope_sections, 4, true);

    // Load linear attention (gated delta net) parameters
    ml.get_key(LLM_KV_SSM_CONV_KERNEL,    hparams.ssm_d_conv);
    ml.get_key(LLM_KV_SSM_INNER_SIZE,     hparams.ssm_d_inner);
    ml.get_key(LLM_KV_SSM_STATE_SIZE,     hparams.ssm_d_state);
    ml.get_key(LLM_KV_SSM_TIME_STEP_RANK, hparams.ssm_dt_rank);
    ml.get_key(LLM_KV_SSM_GROUP_COUNT,    hparams.ssm_n_group);

    // Mark recurrent layers (linear attention layers). MTP layers are dense
    // attention-only and must be flagged non-recurrent.
    if (!ml.get_key_or_arr(LLM_KV_ATTENTION_RECURRENT_LAYERS, hparams.is_recr_impl, hparams.n_layer_all, false)) {
        uint32_t full_attn_interval = 4;
        ml.get_key(LLM_KV_FULL_ATTENTION_INTERVAL, full_attn_interval, false);
        for (uint32_t i = 0; i < hparams.n_layer_all; ++i) {
            hparams.is_recr_impl[i] = (i < hparams.n_layer()) && ((i + 1) % full_attn_interval != 0);
        }
    }

    // Mixed-shape pruned model (ngprune): per-layer GDN value heads, sublayer kinds, rank/span widths. All seven keys are
    // present together; a plain Qwen3.5 file has none of them and takes none of the paths gated on hparams.mix_enabled.
    {
        const uint32_t nl = hparams.n_layer();
        std::array<uint32_t, LLAMA_MAX_LAYERS> v_heads{}, mixer_kind{}, mlp_kind{}, mixer_width{}, mlp_width{}, mixer_span{}, mlp_span{};
        if (ml.get_key_or_arr(LLM_KV_MIX_MIXER_KIND, mixer_kind, nl, false)) {
            if (hparams.ssm_dt_rank == 0 || hparams.ssm_d_inner % hparams.ssm_dt_rank != 0) {
                throw std::runtime_error("invalid mixed-shape GDN head count");
            }
            ml.get_key_or_arr(LLM_KV_MIX_SSM_V_HEADS,  v_heads,     nl, true);
            ml.get_key_or_arr(LLM_KV_MIX_MLP_KIND,     mlp_kind,    nl, true);
            ml.get_key_or_arr(LLM_KV_MIX_MIXER_WIDTH,  mixer_width, nl, true);
            ml.get_key_or_arr(LLM_KV_MIX_MLP_WIDTH,    mlp_width,   nl, true);
            ml.get_key_or_arr(LLM_KV_MIX_MIXER_SPAN,   mixer_span,  nl, true); // span id + 1, 0 = none
            ml.get_key_or_arr(LLM_KV_MIX_MLP_SPAN,     mlp_span,    nl, true);

            hparams.mix_ssm_k_heads.fill(hparams.ssm_n_group);
            hparams.mix_ssm_k_dim.fill(hparams.ssm_d_state);
            hparams.mix_ssm_v_dim.fill(hparams.ssm_d_inner / hparams.ssm_dt_rank);
            hparams.mix_attn_k_dim.fill(hparams.n_embd_head_k_full);
            hparams.mix_attn_v_dim.fill(hparams.n_embd_head_v_full);
            ml.get_key_or_arr(LLM_KV_MIX_SSM_K_HEADS, hparams.mix_ssm_k_heads, nl, false);
            ml.get_key_or_arr(LLM_KV_MIX_SSM_K_DIM, hparams.mix_ssm_k_dim, nl, false);
            ml.get_key_or_arr(LLM_KV_MIX_SSM_V_DIM, hparams.mix_ssm_v_dim, nl, false);
            ml.get_key_or_arr(LLM_KV_MIX_ATTN_K_DIM, hparams.mix_attn_k_dim, nl, false);
            ml.get_key_or_arr(LLM_KV_MIX_ATTN_V_DIM, hparams.mix_attn_v_dim, nl, false);

            hparams.mix_enabled = true;
            for (uint32_t il = 0; il < hparams.n_layer_all; ++il) {
                const bool trunk = il < nl;
                hparams.mix_ssm_v_heads[il] = trunk ? v_heads[il] : hparams.ssm_dt_rank;
                hparams.mix_mixer_kind [il] = trunk ? mixer_kind [il] : (uint32_t) llama_hparams::MIX_FULL;
                hparams.mix_mlp_kind   [il] = trunk ? mlp_kind   [il] : (uint32_t) llama_hparams::MIX_FULL;
                hparams.mix_mixer_width[il] = trunk ? mixer_width[il] : hparams.n_embd;
                hparams.mix_mlp_width  [il] = trunk ? mlp_width  [il] : hparams.n_embd;
                hparams.mix_mixer_span [il] = trunk ? (int32_t) mixer_span[il] - 1 : -1;
                hparams.mix_mlp_span   [il] = trunk ? (int32_t) mlp_span  [il] - 1 : -1;

                if (hparams.mix_mixer_kind[il] != llama_hparams::MIX_REMOVED && (hparams.mix_ssm_k_heads[il] == 0 || hparams.mix_ssm_k_heads[il] > hparams.ssm_n_group ||
                    hparams.mix_ssm_k_dim[il] == 0 || hparams.mix_ssm_k_dim[il] > hparams.ssm_d_state ||
                    hparams.mix_ssm_v_dim[il] == 0 || hparams.mix_ssm_v_dim[il] > hparams.ssm_d_inner / hparams.ssm_dt_rank ||
                    hparams.mix_attn_k_dim[il] < hparams.n_rot_full || hparams.mix_attn_k_dim[il] > hparams.n_embd_head_k_full ||
                    hparams.mix_attn_v_dim[il] == 0 || hparams.mix_attn_v_dim[il] > hparams.n_embd_head_v_full ||
                    hparams.mix_ssm_v_heads[il] > hparams.ssm_dt_rank)) {
                    throw std::runtime_error(format("invalid mixed-shape head dimensions in layer %u", il));
                }
                if (hparams.mix_mixer_kind[il] > llama_hparams::MIX_SPAN || hparams.mix_mlp_kind[il] > llama_hparams::MIX_SPAN) {
                    throw std::runtime_error(format("invalid mixed-shape sublayer kind in layer %u", il));
                }
                if (trunk) {
                    for (bool mixer : {true, false}) {
                        const uint32_t kind = mixer ? mixer_kind[il] : mlp_kind[il];
                        const uint32_t width = mixer ? mixer_width[il] : mlp_width[il];
                        const uint32_t span = mixer ? mixer_span[il] : mlp_span[il];
                        if ((kind != llama_hparams::MIX_REMOVED && (width == 0 || width > hparams.n_embd)) ||
                            (kind == llama_hparams::MIX_FULL && width != hparams.n_embd) || span > LLAMA_MAX_LAYERS) {
                            throw std::runtime_error(format("invalid mixed-shape width or span in layer %u", il));
                        }
                    }
                }
                if (trunk && hparams.is_recr(il) && hparams.mix_mixer_kind[il] != llama_hparams::MIX_REMOVED && hparams.mix_ssm_v_heads[il] == 0) {
                    throw std::runtime_error(format("mixed-shape layer %u has a GDN mixer with no value heads", il));
                }
                if (trunk && (hparams.mix_mixer_kind[il] == llama_hparams::MIX_SPAN) != (hparams.mix_mixer_span[il] >= 0)) {
                    throw std::runtime_error(format("mixed-shape layer %u: mixer span id does not match its kind", il));
                }
                if (trunk && (hparams.mix_mlp_kind[il] == llama_hparams::MIX_SPAN) != (hparams.mix_mlp_span[il] >= 0)) {
                    throw std::runtime_error(format("mixed-shape layer %u: mlp span id does not match its kind", il));
                }
            }
        }
    }

    switch (hparams.n_layer()) {
        case 24: type = hparams.n_embd == 1024 ? LLM_TYPE_0_8B : LLM_TYPE_2B; break;
        case 32: type = hparams.n_embd == 2560 ? LLM_TYPE_4B : LLM_TYPE_9B; break;
        case 64: type = LLM_TYPE_27B; break;
        default: type = LLM_TYPE_UNKNOWN;
    }

    // fork (LOOPQ): looped core, opt-in by the file's loop keys; T = 1 leaves every count and slot as in a stock file
    if (arch == LLM_ARCH_QWEN35) {
        llama_lsa_clear_layer_alias(); // fork (LOOPSC): no alias left over from an earlier looped load in this process
    }
    if (arch == LLM_ARCH_QWEN35 && ml.get_key(LLM_KV_LOOP_START, loop_start, false)) {
        ml.get_key(LLM_KV_LOOP_END,              loop_end);
        ml.get_key(LLM_KV_LOOP_COUNT,            loop_T);
        ml.get_key(LLM_KV_LOOP_MAX_PASSES,       loop_max_passes);
        ml.get_key(LLM_KV_LOOP_N_COMBO,          loop_n_combo);
        ml.get_key(LLM_KV_LOOP_CODA_LORA_LAYERS, loop_coda_n);
        ml.get_key(LLM_KV_LOOP_CD_OMEGA,         loop_cd_omega,     false);
        ml.get_key(LLM_KV_LOOP_CD_REF_FIRST,     loop_cd_ref_first, false);
        ml.get_key(LLM_KV_LOOP_CD_RMS_MATCH,     loop_cd_rms_match, false);
        if (const char * e = getenv("LLAMA_LOOP_PASSES"); e && *e) {
            loop_T = (uint32_t) atoi(e);
        }
        // omega: env, else the file's value (the plugin's runtime default 0.15, applied from T = 3 on as the plugin does)
        if (const char * e = getenv("LLAMA_LOOP_CD_OMEGA"); e && *e) {
            loop_cd_omega = (float) atof(e);
            loop_cd_omega_env = true;
        } else if (loop_T < 3) {
            loop_cd_omega = 0.0f;
        }
        loop_n_phys = (int) hparams.n_layer();
        uint32_t fai = 4;
        ml.get_key(LLM_KV_FULL_ATTENTION_INTERVAL, fai, false);
        if (loop_T < 1 || loop_T > loop_max_passes || loop_n_combo != loop_max_passes*(loop_max_passes - 1)/2 ||
                !loop_start || loop_start >= loop_end || loop_end > (uint32_t) loop_n_phys || !fai || loop_start % fai ||
                loop_end % fai || loop_end + loop_coda_n > (uint32_t) loop_n_phys || hparams.n_layer_nextn > 1 ||
                hparams.mix_enabled) {
            throw std::runtime_error(format("qwen35 loop: invalid core [%u, %u), T = %u (max %u), %u combos, coda %u, "
                    "%u nextn layers, mixed shape %d", loop_start, loop_end, loop_T, loop_max_passes, loop_n_combo,
                    loop_coda_n, hparams.n_layer_nextn, (int) hparams.mix_enabled));
        }
        const uint32_t n_core = loop_end - loop_start;
        const uint32_t n_slot = hparams.n_layer_all + (loop_T - 1)*n_core;
        if (n_slot > LLAMA_MAX_LAYERS) {
            throw std::runtime_error(format("qwen35 loop: %u cache slots exceed the maximum of %d", n_slot, LLAMA_MAX_LAYERS));
        }
        LLAMA_LOG_INFO("%s: [LOOPQ] looped core [%u, %u) x %u passes, coda LoRA %u layers, LoopCD omega %.3f (%s%s), %u slots\n",
                __func__, loop_start, loop_end, loop_T, loop_T > 1 ? loop_coda_n : 0, loop_T >= 2 ? loop_cd_omega : 0.0f,
                loop_cd_ref_first ? "ref first" : "ref prev", loop_cd_rms_match ? ", rms match" : "", n_slot);
        if (loop_T > 1) {
            // move the MTP block's per-layer values to its new slot n_layer(), then fill the pass slots from the core
            const int mtp_old = loop_n_phys, mtp_new = (int) n_slot - 1;
            auto copy_slot = [&](int dst, int src) {
                hparams.n_head_arr[dst]        = hparams.n_head_arr[src];
                hparams.n_head_kv_arr[dst]     = hparams.n_head_kv_arr[src];
                hparams.n_ff_arr[dst]          = hparams.n_ff_arr[src];
                hparams.n_ff_exp_arr[dst]      = hparams.n_ff_exp_arr[src];
                hparams.n_expert_used_arr[dst] = hparams.n_expert_used_arr[src];
                hparams.is_swa_impl[dst]       = hparams.is_swa_impl[src];
                hparams.attn_mode_impl[dst]    = hparams.attn_mode_impl[src];
                hparams.lsa_far_bias_impl[dst] = hparams.lsa_far_bias_impl[src];
                hparams.is_recr_impl[dst]      = hparams.is_recr_impl[src];
            };
            if (hparams.n_layer_nextn) {
                copy_slot(mtp_new, mtp_old);
            }
            hparams.n_layer_all = n_slot;
            n_layer_loop_slots = (loop_T - 1)*n_core;
            for (int il = loop_n_phys; il < (int) hparams.n_layer(); ++il) {
                copy_slot(il, loop_phys(il));
            }
            // fork (LOOPSC): LSA on the pass slots: each slot reads the map rows (and LSA layer list / keep overrides) of
            // the core layer it repeats, so its KV takes that layer's sparse long-context path (host body, resident slots).
            // The map was fit on pass-0 keys/queries; pass slots add the loop LoRA and the mixer input.
            // v0.8.0.2: on by default when LSA runs with a map (the 8/10/12/16dense presets set LLAMA_LSA_MODE + LLAMA_LSA_MAP),
            // because without it the pass slots run dense attention with the whole body on the card and the preset context
            // does not fit at 3 passes. LLAMA_LOOP_LSA=0 turns it off, =1 forces it on. No LSA (24dense, no preset): off.
            const char * le = getenv("LLAMA_LOOP_LSA");
            const auto & lsa_cfg = llama_lsa_cfg();
            const bool lsa_with_map = lsa_cfg.mode != llama_lsa_config::OFF && !lsa_cfg.map_path.empty();
            // explicit value: 1/on/true/yes forces it on, 0/off/false/no turns it off; anything else is ignored (default kept)
            int le_val = -1;
            if (le && le[0]) {
                const std::string v = le;
                if (v == "1" || v == "on" || v == "true" || v == "yes") { le_val = 1; }
                else if (v == "0" || v == "off" || v == "false" || v == "no") { le_val = 0; }
                else { LLAMA_LOG_WARN("%s: [LOOPSC] LLAMA_LOOP_LSA='%s' not understood (use 1 or 0); keeping the default\n", __func__, le); }
            }
            const bool loop_lsa = le_val >= 0 ? le_val == 1 : lsa_with_map;
            if (loop_lsa) {
                for (int il = loop_n_phys; il < (int) hparams.n_layer(); ++il) {
                    llama_lsa_set_layer_alias(il, loop_phys(il));
                }
            }
            LLAMA_LOG_WARN("%s: [LOOPSC] LSA map alias %s for pass slots %d..%d (core layers %u..%u)\n", __func__,
                    loop_lsa ? (le_val >= 0 ? "on (LLAMA_LOOP_LSA set)" : "on (default with an LSA map; LLAMA_LOOP_LSA=0 turns it off)")
                             : (le_val >= 0 ? "off (LLAMA_LOOP_LSA set)" : "off (no LSA map; LLAMA_LOOP_LSA=1 turns it on)"), loop_n_phys, (int) hparams.n_layer() - 1, loop_start, loop_end - 1);
        }
    }
}

void llama_model_qwen35::load_arch_tensors(llama_model_loader & ml) {
    LLAMA_LOAD_LOCALS;

    const auto nf = nextn_flags(ml);
    const int trunk_flags = nf.trunk;
    const int mtp_flags   = nf.mtp;



    tok_embd = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), { n_embd, n_vocab }, 0);

    // output
    output_norm = create_tensor(tn(LLM_TENSOR_OUTPUT_NORM, "weight"), { n_embd }, 0);
    // [HEADTIERS] frequency-tiered output head (output_tier0..2 + output_tier_map, no output.weight) loads only with LLAMA_HEAD_TIERS=1
    const bool tiered = ml.get_tensor_meta(tn(LLM_TENSOR_OUTPUT_TIER_MAP).str().c_str()) != nullptr;
    if (tiered && !llama_head_tiers_enabled()) {
        throw std::runtime_error("qwen35: this file has a frequency-tiered output head (output_tier*); load it with LLAMA_HEAD_TIERS=1");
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
            throw std::runtime_error("qwen35: tiered output head needs output_tier0 and an I32 output_tier_map covering the vocabulary");
        }
        LLAMA_LOG_INFO("%s: [HEADTIERS] qwen35 output head in %d tier(s): %s%s%s (%lld rows)\n", __func__,
                       output_tier[2] ? 3 : output_tier[1] ? 2 : 1, ggml_type_name(output_tier[0]->type),
                       output_tier[1] ? (std::string("/") + ggml_type_name(output_tier[1]->type)).c_str() : "",
                       output_tier[2] ? (std::string("/") + ggml_type_name(output_tier[2]->type)).c_str() : "", (long long) n_rows);
    } else {
        output = create_tensor(tn(LLM_TENSOR_OUTPUT, "weight"), { n_embd, n_vocab }, TENSOR_NOT_REQUIRED);
    }

    // optional projection of the embeddings output
    cls_out   = create_tensor(tn(LLM_TENSOR_CLS_OUT, "weight"), { n_embd, hparams.n_embd_out() }, TENSOR_NOT_REQUIRED);
    cls_out_b = create_tensor(tn(LLM_TENSOR_CLS_OUT, "bias"),   { hparams.n_embd_out() },         TENSOR_NOT_REQUIRED);

    // if output is NULL (and not tiered), init from the input tok embed
    if (!tiered && output == NULL) {
        output = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), { n_embd, n_vocab }, TENSOR_DUPLICATED);
    }

    auto load_block_trunk = [&](int il, int flags) {
        auto & layer = layers[il];

        // Calculate dimensions from hyperparameters
        const int64_t head_k_dim = hparams.ssm_d_state;
        const int64_t head_v_dim = hparams.ssm_d_state;
        const int64_t n_k_heads  = hparams.ssm_n_group;
        const int64_t n_v_heads  = hparams.ssm_dt_rank;
        const int64_t key_dim    = head_k_dim * n_k_heads;
        const int64_t value_dim  = head_v_dim * n_v_heads;
        const int64_t conv_dim   = key_dim * 2 + value_dim;

        layer.attn_norm      = create_tensor(tn(LLM_TENSOR_ATTN_NORM,      "weight", il), { n_embd }, flags);
        layer.attn_post_norm = create_tensor(tn(LLM_TENSOR_ATTN_POST_NORM, "weight", il), { n_embd }, flags);

        if (!hparams.is_recr(il)) {
            // Attention layers
            create_tensor_qkv(layer, il, n_embd, n_embd_head_k * n_head * 2, n_embd_k_gqa, n_embd_v_gqa, flags);
            layer.wo = create_tensor(tn(LLM_TENSOR_ATTN_OUT, "weight", il), { n_embd_head_k * n_head, n_embd }, flags);

            // Q/K normalization for attention layers
            layer.attn_q_norm = create_tensor(tn(LLM_TENSOR_ATTN_Q_NORM, "weight", il), { n_embd_head_k }, flags);
            layer.attn_k_norm = create_tensor(tn(LLM_TENSOR_ATTN_K_NORM, "weight", il), { n_embd_head_k }, flags);
        } else {
            // Linear attention (gated delta net) specific tensors
            // Create tensors with calculated dimensions
            // three layouts: upstream merged attn_qkv_gate (wqkv_z), our EXL3 fused attn_qkv = [in_proj_qkv | in_proj_z]
            // (ne1 = conv_dim + value_dim, attn_gate absent; the graph splits it with views in build_qkvz), or separate
            const int separate_flags = flags & TENSOR_SKIP ? flags | TENSOR_NOT_REQUIRED : flags;
            layer.wqkv_z = create_tensor(tn(LLM_TENSOR_ATTN_QKV_GATE, "weight", il), { n_embd, key_dim * 2 + value_dim * 2 }, flags | TENSOR_NOT_REQUIRED | TENSOR_SKIP_IF_VIRTUAL);
            if (!layer.wqkv_z) {
                const ggml_tensor * qkv_meta = ml.get_tensor_meta(tn(LLM_TENSOR_ATTN_QKV, "weight", il).str().c_str());
                const bool fused_qkvz = qkv_meta != nullptr && qkv_meta->ne[1] == conv_dim + value_dim;
                layer.wqkv           = create_tensor(tn(LLM_TENSOR_ATTN_QKV,       "weight", il), { n_embd, fused_qkvz ? conv_dim + value_dim : conv_dim }, separate_flags | TENSOR_NOT_REQUIRED);
                layer.wqkv_gate      = create_tensor(tn(LLM_TENSOR_ATTN_GATE,      "weight", il), { n_embd, value_dim }, separate_flags | TENSOR_NOT_REQUIRED);
                GGML_ASSERT(!fused_qkvz || layer.wqkv_gate == nullptr);
            }
            layer.ssm_conv1d     = create_tensor(tn(LLM_TENSOR_SSM_CONV1D,     "weight", il), { hparams.ssm_d_conv, conv_dim }, flags);
            layer.ssm_dt         = create_tensor(tn(LLM_TENSOR_SSM_DT,         "bias",   il), { hparams.ssm_dt_rank }, flags);
            layer.ssm_a          = create_tensor(tn(LLM_TENSOR_SSM_A_NOSCAN,             il), { hparams.ssm_dt_rank }, flags);
            layer.ssm_beta_alpha_cat = create_tensor(tn(LLM_TENSOR_SSM_BETA_ALPHA_CAT, "weight", il), { n_embd, n_v_heads * 2 }, flags | TENSOR_NOT_REQUIRED | TENSOR_SKIP_IF_VIRTUAL);
            if (!layer.ssm_beta_alpha_cat) {
                layer.ssm_beta  = create_tensor(tn(LLM_TENSOR_SSM_BETA,  "weight", il), { n_embd, n_v_heads }, separate_flags);
                layer.ssm_alpha = create_tensor(tn(LLM_TENSOR_SSM_ALPHA, "weight", il), { n_embd, n_v_heads }, separate_flags);
            }
            layer.ssm_norm       = create_tensor(tn(LLM_TENSOR_SSM_NORM,       "weight", il), { head_v_dim }, flags);
            layer.ssm_out        = create_tensor(tn(LLM_TENSOR_SSM_OUT,        "weight", il), { value_dim, n_embd }, flags);
        }

        // EXL3 fused layout: ffn_up = [ffn_gate | ffn_up] (ne1 = 2*n_ff) and ffn_gate absent (the FFN uses swiglu).
        const ggml_tensor * up_meta = ml.get_tensor_meta(tn(LLM_TENSOR_FFN_UP, "weight", il).str().c_str());
        const bool fused_gate_up = up_meta != nullptr && up_meta->ne[1] == 2 * n_ff;
        layer.ffn_gate = create_tensor(tn(LLM_TENSOR_FFN_GATE, "weight", il), {n_embd,   n_ff}, fused_gate_up ? (flags | TENSOR_NOT_REQUIRED) : flags);
        layer.ffn_down = create_tensor(tn(LLM_TENSOR_FFN_DOWN, "weight", il), {  n_ff, n_embd}, flags);
        layer.ffn_up   = create_tensor(tn(LLM_TENSOR_FFN_UP,   "weight", il), {n_embd, fused_gate_up ? 2 * n_ff : n_ff}, flags);
        GGML_ASSERT(!fused_gate_up || layer.ffn_gate == nullptr);

        // Require every tensor when the parallel branch is enabled.
        if (hparams.n_ff_par > 0) {
            const int64_t n_ff_par = hparams.n_ff_par;
            layer.ffn_gate_par = create_tensor(tn(LLM_TENSOR_FFN_GATE_PAR, "weight", il), {n_embd,   n_ff_par}, flags);
            layer.ffn_down_par = create_tensor(tn(LLM_TENSOR_FFN_DOWN_PAR, "weight", il), {n_ff_par, n_embd}, flags);
            layer.ffn_up_par   = create_tensor(tn(LLM_TENSOR_FFN_UP_PAR,   "weight", il), {n_embd,   n_ff_par}, flags);
        }
    };

    // Mixed-shape pruned layer (ngprune, hparams.mix_enabled): per-layer head / neuron counts, absent sublayers, rank and
    // span read/write ramps. A full sublayer of this path has the same tensors as load_block_trunk() creates.
    mix_span_read.clear();
    mix_span_write.clear();

    auto load_block_trunk_mix = [&](int il, int flags) {
        auto & layer = layers[il];

        const uint32_t mixer_kind = hparams.mixer_kind(il);
        const uint32_t mlp_kind   = hparams.mlp_kind(il);

        // the read/write ramps of a sublayer: a rank sublayer owns them, a span sublayer shares them with the layers of its
        // span (created once, at the first layer that uses the span, so they sit on that layer's device)
        auto load_ramps = [&](uint32_t kind, int32_t span, int64_t width, bool is_mixer) {
            if (kind == llama_hparams::MIX_RANK) {
                ggml_tensor * rd = create_tensor(tn(is_mixer ? LLM_TENSOR_MIX_MIXER_READ  : LLM_TENSOR_MIX_MLP_READ,  "weight", il), { n_embd, width }, flags);
                ggml_tensor * wr = create_tensor(tn(is_mixer ? LLM_TENSOR_MIX_MIXER_WRITE : LLM_TENSOR_MIX_MLP_WRITE, "weight", il), { width, n_embd }, flags);
                (is_mixer ? layer.mixer_read  : layer.mlp_read)  = rd;
                (is_mixer ? layer.mixer_write : layer.mlp_write) = wr;
            } else if (kind == llama_hparams::MIX_SPAN) {
                GGML_ASSERT(span >= 0);
                if ((size_t) span >= mix_span_read.size()) {
                    mix_span_read .resize(span + 1, nullptr);
                    mix_span_write.resize(span + 1, nullptr);
                }
                if (mix_span_read[span] == nullptr) {
                    mix_span_read [span] = create_tensor(tn(LLM_TENSOR_MIX_SPAN_READ,  "weight", il, span), { n_embd, width }, flags);
                    mix_span_write[span] = create_tensor(tn(LLM_TENSOR_MIX_SPAN_WRITE, "weight", il, span), { width, n_embd }, flags);
                }
                if (mix_span_read[span] != nullptr && mix_span_read[span]->ne[1] != width) {
                    throw std::runtime_error(format("mixed-shape span %d has mismatched widths", span));
                }
            }
        };

        // ---- mixer (GDN or attention)
        if (mixer_kind != llama_hparams::MIX_REMOVED) {
            const int64_t mw = hparams.mix_mixer_width[il]; // width the sublayer weights read and write
            GGML_ASSERT(mixer_kind != llama_hparams::MIX_FULL || mw == n_embd);

            // a span sublayer has no norm: its weight is folded into the input projections
            if (mixer_kind != llama_hparams::MIX_SPAN) {
                layer.attn_norm = create_tensor(tn(LLM_TENSOR_ATTN_NORM, "weight", il), { n_embd }, flags);
            }
            load_ramps(mixer_kind, hparams.mix_mixer_span[il], mw, true);

            if (!hparams.is_recr(il)) {
                const int64_t n_q  = hparams.n_head(il);
                const int64_t n_kv = hparams.n_head_kv(il);
                const int64_t dk = hparams.mix_attn_k_dim[il];
                const int64_t dv = hparams.mix_attn_v_dim[il];
                create_tensor_qkv(layer, il, mw, (dk + dv) * n_q, dk * n_kv, dv * n_kv, flags);
                layer.wo = create_tensor(tn(LLM_TENSOR_ATTN_OUT, "weight", il), { dv * n_q, mw }, flags);

                layer.attn_q_norm = create_tensor(tn(LLM_TENSOR_ATTN_Q_NORM, "weight", il), { dk }, flags);
                layer.attn_k_norm = create_tensor(tn(LLM_TENSOR_ATTN_K_NORM, "weight", il), { dk }, flags);

                // uneven GQA groups: the converter pads every KV group to the largest group (see build_layer_attn)
                const ggml_tensor * pad_meta = ml.get_tensor_meta(tn(LLM_TENSOR_MIX_ATTN_Q_PAD_IDX, "weight", il).str().c_str());
                const ggml_tensor * inv_meta = ml.get_tensor_meta(tn(LLM_TENSOR_MIX_ATTN_Q_INV_IDX, "weight", il).str().c_str());
                if (pad_meta != nullptr && inv_meta != nullptr) {
                    if (pad_meta->type != GGML_TYPE_I32 || inv_meta->type != GGML_TYPE_I32 ||
                        n_kv == 0 || pad_meta->ne[0] <= 0 || pad_meta->ne[0] % n_kv != 0 || pad_meta->ne[0] > n_q * n_kv) {
                        throw std::runtime_error(format("invalid mixed-shape attention head map in layer %d", il));
                    }
                    layer.attn_q_pad_idx = create_tensor(tn(LLM_TENSOR_MIX_ATTN_Q_PAD_IDX, "weight", il), { pad_meta->ne[0] }, flags);
                    layer.attn_q_inv_idx = create_tensor(tn(LLM_TENSOR_MIX_ATTN_Q_INV_IDX, "weight", il), { n_q }, flags);
                } else {
                    if (pad_meta != nullptr || inv_meta != nullptr || n_kv == 0 || n_q == 0 || n_q % n_kv != 0) {
                        throw std::runtime_error(format("missing mixed-shape attention head map in layer %d", il));
                    }
                }
            } else {
                const int64_t head_k_dim = hparams.ssm_k_dim_l(il);
                const int64_t head_v_dim = hparams.ssm_v_dim_l(il);
                const int64_t n_k_heads  = hparams.ssm_k_heads_l(il);
                const int64_t n_v_heads  = hparams.mix_ssm_v_heads[il];
                const int64_t key_dim    = head_k_dim * n_k_heads;
                const int64_t value_dim  = head_v_dim * n_v_heads;
                const int64_t conv_dim   = key_dim * 2 + value_dim;

                layer.wqkv       = create_tensor(tn(LLM_TENSOR_ATTN_QKV,   "weight", il), { mw, conv_dim }, flags);
                layer.wqkv_gate  = create_tensor(tn(LLM_TENSOR_ATTN_GATE,  "weight", il), { mw, value_dim }, flags);
                layer.ssm_conv1d = create_tensor(tn(LLM_TENSOR_SSM_CONV1D, "weight", il), { hparams.ssm_d_conv, conv_dim }, flags);
                layer.ssm_dt     = create_tensor(tn(LLM_TENSOR_SSM_DT,     "bias",   il), { n_v_heads }, flags);
                layer.ssm_a      = create_tensor(tn(LLM_TENSOR_SSM_A_NOSCAN,         il), { n_v_heads }, flags);
                layer.ssm_beta   = create_tensor(tn(LLM_TENSOR_SSM_BETA,   "weight", il), { mw, n_v_heads }, flags);
                layer.ssm_alpha  = create_tensor(tn(LLM_TENSOR_SSM_ALPHA,  "weight", il), { mw, n_v_heads }, flags);
                layer.ssm_norm   = create_tensor(tn(LLM_TENSOR_SSM_NORM,   "weight", il), { head_v_dim }, flags);
                layer.ssm_out    = create_tensor(tn(LLM_TENSOR_SSM_OUT,    "weight", il), { value_dim, mw }, flags);

                // value head -> key head map; absent when the layer keeps every value head (the usual tiled mapping applies)
                const ggml_tensor * kidx_meta = ml.get_tensor_meta(tn(LLM_TENSOR_MIX_SSM_KEY_IDX, "weight", il).str().c_str());
                if (kidx_meta != nullptr) {
                    if (kidx_meta->type != GGML_TYPE_I32) {
                        throw std::runtime_error(format("invalid mixed-shape GDN head map type in layer %d", il));
                    }
                    layer.ssm_key_idx = create_tensor(tn(LLM_TENSOR_MIX_SSM_KEY_IDX, "weight", il), { n_v_heads }, flags);
                }
            }
        }

        // ---- MLP
        if (mlp_kind != llama_hparams::MIX_REMOVED) {
            const int64_t fw   = hparams.mix_mlp_width[il];
            const int64_t n_ff_l = hparams.n_ff(il);
            GGML_ASSERT(n_ff_l > 0);
            GGML_ASSERT(mlp_kind != llama_hparams::MIX_FULL || fw == n_embd);

            if (mlp_kind != llama_hparams::MIX_SPAN) {
                layer.attn_post_norm = create_tensor(tn(LLM_TENSOR_ATTN_POST_NORM, "weight", il), { n_embd }, flags);
            }
            load_ramps(mlp_kind, hparams.mix_mlp_span[il], fw, false);

            layer.ffn_gate = create_tensor(tn(LLM_TENSOR_FFN_GATE, "weight", il), { fw, n_ff_l }, flags);
            layer.ffn_down = create_tensor(tn(LLM_TENSOR_FFN_DOWN, "weight", il), { n_ff_l, fw }, flags);
            layer.ffn_up   = create_tensor(tn(LLM_TENSOR_FFN_UP,   "weight", il), { fw, n_ff_l }, flags);
        } else {
            GGML_ASSERT(hparams.n_ff(il) == 0);
        }
    };

    auto load_block_mtp = [&](int il) {
        auto & layer = layers[il];
        const int64_t n_head = hparams.n_head(il);
        const int64_t n_embd_head_k = hparams.n_embd_head_k(il);
        const int64_t n_embd_head_v = hparams.n_embd_head_v(il);
        const int64_t n_embd_k_gqa = n_embd_head_k * hparams.n_head_kv(il);
        const int64_t n_embd_v_gqa = n_embd_head_v * hparams.n_head_kv(il);
        const int64_t n_ff = hparams.n_ff(il);

        // MTP block looks like a full-attention Qwen3.5 decoder block.
        layer.attn_norm      = create_tensor(tn(LLM_TENSOR_ATTN_NORM,      "weight", il), { n_embd }, mtp_flags);
        layer.attn_post_norm = create_tensor(tn(LLM_TENSOR_ATTN_POST_NORM, "weight", il), { n_embd }, mtp_flags);

        create_tensor_qkv(layer, il, n_embd, n_embd_head_k * n_head * 2, n_embd_k_gqa, n_embd_v_gqa, mtp_flags);
        layer.wo          = create_tensor(tn(LLM_TENSOR_ATTN_OUT,    "weight", il), { n_embd_head_k * n_head, n_embd }, mtp_flags);
        layer.attn_q_norm = create_tensor(tn(LLM_TENSOR_ATTN_Q_NORM, "weight", il), { n_embd_head_k }, mtp_flags);
        layer.attn_k_norm = create_tensor(tn(LLM_TENSOR_ATTN_K_NORM, "weight", il), { n_embd_head_k }, mtp_flags);

        // EXL3 fused layout: ffn_up = [ffn_gate | ffn_up] (ne1 = 2*n_ff) and ffn_gate absent (the FFN uses swiglu).
        const ggml_tensor * up_meta = ml.get_tensor_meta(tn(LLM_TENSOR_FFN_UP, "weight", il).str().c_str());
        const bool fused_gate_up = up_meta != nullptr && up_meta->ne[1] == 2 * n_ff;
        layer.ffn_gate = create_tensor(tn(LLM_TENSOR_FFN_GATE, "weight", il), {n_embd,   n_ff}, fused_gate_up ? (mtp_flags | TENSOR_NOT_REQUIRED) : mtp_flags);
        layer.ffn_down = create_tensor(tn(LLM_TENSOR_FFN_DOWN, "weight", il), {  n_ff, n_embd}, mtp_flags);
        layer.ffn_up   = create_tensor(tn(LLM_TENSOR_FFN_UP,   "weight", il), {n_embd, fused_gate_up ? 2 * n_ff : n_ff}, mtp_flags);
        GGML_ASSERT(!fused_gate_up || layer.ffn_gate == nullptr);

        // NextN-specific tensors that define the MTP block.
        layer.nextn.eh_proj          = create_tensor(tn(LLM_TENSOR_NEXTN_EH_PROJ,          "weight", il), { 2 * n_embd, n_embd }, mtp_flags);
        layer.nextn.enorm            = create_tensor(tn(LLM_TENSOR_NEXTN_ENORM,            "weight", il), { n_embd },              mtp_flags);
        layer.nextn.hnorm            = create_tensor(tn(LLM_TENSOR_NEXTN_HNORM,            "weight", il), { n_embd },              mtp_flags);
        layer.nextn.embed_tokens     = create_tensor(tn(LLM_TENSOR_NEXTN_EMBED_TOKENS,     "weight", il), { n_embd, n_vocab },     mtp_flags|TENSOR_NOT_REQUIRED);
        layer.nextn.shared_head_head = create_tensor(tn(LLM_TENSOR_NEXTN_SHARED_HEAD_HEAD, "weight", il), { n_embd, n_vocab },     mtp_flags|TENSOR_NOT_REQUIRED);
        layer.nextn.shared_head_norm = create_tensor(tn(LLM_TENSOR_NEXTN_SHARED_HEAD_NORM, "weight", il), { n_embd },              mtp_flags|TENSOR_NOT_REQUIRED);
    };

    if (!loop_on()) {
        for (int i = 0; i < n_layer; ++i) {
            if (hparams.mix_enabled) {
                load_block_trunk_mix(i, trunk_flags);
            } else {
                load_block_trunk(i, trunk_flags);
            }
        }
        for (int i = n_layer; i < n_layer_all; ++i) {
            load_block_mtp(i);
        }
    } else {
        for (int i = 0; i < loop_n_phys; ++i) {
            load_block_trunk(i, trunk_flags);
        }
        // the MTP block keeps its file names (blk.<n_phys>) and moves to slot n_layer() behind the pass slots
        if (hparams.n_layer_nextn) {
            // the MTP shapes come from its own slot values (now at n_layer()): every one of them is checked equal
            // to the core layer that took over slot n_phys, so the file-index load sees the MTP's real shapes
            const int c = loop_phys(loop_n_phys);
            if (hparams.n_head(n_layer) != hparams.n_head(c) || hparams.n_head_kv(n_layer) != hparams.n_head_kv(c) ||
                    hparams.n_ff(n_layer) != hparams.n_ff(c)) {
                throw std::runtime_error("qwen35 loop: MTP block shapes differ from the core layers");
            }
            if (!ml.get_tensor_meta(tn(LLM_TENSOR_NEXTN_EH_PROJ, "weight", loop_n_phys).str().c_str())) {
                throw std::runtime_error("qwen35 loop: nextn_predict_layers = 1 but the MTP block is missing");
            }
            // weights on the MTP slot's device (slot n_phys is a pass slot placed with its core layer under -sm layer)
            create_bid_from = loop_n_phys;
            create_bid_to   = n_layer;
            load_block_mtp(loop_n_phys);
            create_bid_from = create_bid_to = -1;
            layers[n_layer] = layers[loop_n_phys];
        }
    }

    // fork (LOOPQ): the adapter tensors, loaded only when the loop runs (T > 1); a T = 1 run skips them
    if (loop_start) {
        const int lf = loop_on() ? 0 : (TENSOR_NOT_REQUIRED | TENSOR_SKIP);
        const int64_t nc = loop_n_combo;
        const int il0 = (int) loop_start;
        const ggml_tensor * m_ws = ml.get_tensor_meta(tn(LLM_TENSOR_LOOPQ_WS_ENTRY_A, "weight", il0).str().c_str());
        if (!m_ws) {
            throw std::runtime_error("qwen35 loop: loop keys without the adapter tensors");
        }
        const int64_t r_ws = m_ws->ne[1];
        loop_ws_norm_s  = create_tensor(tn(LLM_TENSOR_LOOPQ_WS_NORM_S,  "weight", il0), {n_embd}, lf);
        loop_ws_norm_a  = create_tensor(tn(LLM_TENSOR_LOOPQ_WS_NORM_A,  "weight", il0), {n_embd}, lf);
        loop_ws_entry_a = create_tensor(tn(LLM_TENSOR_LOOPQ_WS_ENTRY_A, "weight", il0), {2*n_embd, r_ws}, lf);
        loop_ws_entry_b = create_tensor(tn(LLM_TENSOR_LOOPQ_WS_ENTRY_B, "weight", il0), {r_ws, n_embd}, lf);
        loop_ws_gs      = create_tensor(tn(LLM_TENSOR_LOOPQ_WS_GS,      "weight", il0), {n_embd, nc}, lf);
        loop_ws_gm      = create_tensor(tn(LLM_TENSOR_LOOPQ_WS_GM,      "weight", il0), {n_embd, nc}, lf);

        static const char * tgt_name[LOOPQ_N_TARGET] = { "q", "k", "v", "o", "qkv", "beta", "alpha", "ssm_out", "up", "down" };
        // LoRA A {in, r}, B {r, out}; shapes come from the file (rank is the adapter's), checked against the layer
        auto load_lora = [&](loop_lora & l, llm_tensor ta, llm_tensor tb, const llm_tensor * tg, int il, int t, int64_t n_in, int64_t n_out) {
            const ggml_tensor * ma = ml.get_tensor_meta(tn(ta, tgt_name[t], il).str().c_str());
            if (!ma) {
                throw std::runtime_error(format("qwen35 loop: missing %s", tn(ta, tgt_name[t], il).str().c_str()));
            }
            const int64_t r = ma->ne[1];
            l.a = create_tensor(tn(ta, tgt_name[t], il), {n_in, r}, lf);
            l.b = create_tensor(tn(tb, tgt_name[t], il), {r, n_out}, lf);
            if (tg) {
                l.g = create_tensor(tn(*tg, tgt_name[t], il), {r, nc}, lf);
            }
        };
        const int64_t n_ff_l    = hparams.n_ff(il0);
        const int64_t qkv_dim   = 2*hparams.ssm_d_state*hparams.ssm_n_group + hparams.ssm_d_inner;
        const int64_t n_v_heads = hparams.ssm_dt_rank;
        const int64_t q_dim     = 2*hparams.n_embd_head_k(il0)*hparams.n_head(il0);
        const int64_t kv_dim    = hparams.n_embd_head_k(il0)*hparams.n_head_kv(il0);
        const int64_t o_in      = hparams.n_embd_head_v(il0)*hparams.n_head(il0);
        auto load_set = [&](loop_lora * set, llm_tensor ta, llm_tensor tb, const llm_tensor * tg, int il) {
            if (hparams.is_recr(il)) {
                load_lora(set[LOOPQ_QKV],     ta, tb, tg, il, LOOPQ_QKV,     n_embd, qkv_dim);
                load_lora(set[LOOPQ_BETA],    ta, tb, tg, il, LOOPQ_BETA,    n_embd, n_v_heads);
                load_lora(set[LOOPQ_ALPHA],   ta, tb, tg, il, LOOPQ_ALPHA,   n_embd, n_v_heads);
                load_lora(set[LOOPQ_SSM_OUT], ta, tb, tg, il, LOOPQ_SSM_OUT, hparams.ssm_d_inner, n_embd);
            } else {
                load_lora(set[LOOPQ_Q], ta, tb, tg, il, LOOPQ_Q, n_embd, q_dim);
                load_lora(set[LOOPQ_K], ta, tb, tg, il, LOOPQ_K, n_embd, kv_dim);
                load_lora(set[LOOPQ_V], ta, tb, tg, il, LOOPQ_V, n_embd, kv_dim);
                load_lora(set[LOOPQ_O], ta, tb, tg, il, LOOPQ_O, o_in,   n_embd);
            }
            load_lora(set[LOOPQ_UP],   ta, tb, tg, il, LOOPQ_UP,   n_embd, n_ff_l);
            load_lora(set[LOOPQ_DOWN], ta, tb, tg, il, LOOPQ_DOWN, n_ff_l, n_embd);
        };

        loop_cores.assign(loop_end - loop_start, {});
        for (uint32_t il = loop_start; il < loop_end; ++il) {
            auto & c = loop_cores[il - loop_start];
            const ggml_tensor * ma = ml.get_tensor_meta(tn(LLM_TENSOR_LOOPQ_MIX_A, "weight", il).str().c_str());
            if (!ma) {
                throw std::runtime_error(format("qwen35 loop: missing mixer of core layer %u", il));
            }
            const int64_t r_mix = ma->ne[1];
            c.mix_norm = create_tensor(tn(LLM_TENSOR_LOOPQ_MIX_NORM, "weight", il), {n_embd}, lf);
            c.mix_a    = create_tensor(tn(LLM_TENSOR_LOOPQ_MIX_A,    "weight", il), {n_embd, r_mix}, lf);
            c.mix_b    = create_tensor(tn(LLM_TENSOR_LOOPQ_MIX_B,    "weight", il), {r_mix, n_embd}, lf);
            c.mix_g    = create_tensor(tn(LLM_TENSOR_LOOPQ_MIX_G,    "weight", il), {n_embd, nc}, lf);
            c.mix_dk   = create_tensor(tn(LLM_TENSOR_LOOPQ_MIX_DK,   "weight", il), {n_embd, nc}, lf);
            const llm_tensor tg = LLM_TENSOR_LOOPQ_LORA_G;
            load_set(c.lora, LLM_TENSOR_LOOPQ_LORA_A, LLM_TENSOR_LOOPQ_LORA_B, &tg, il);
        }
        loop_codas.assign(loop_coda_n, {});
        for (uint32_t j = 0; j < loop_coda_n; ++j) {
            load_set(loop_codas[j].lora, LLM_TENSOR_LOOPQ_CODA_A, LLM_TENSOR_LOOPQ_CODA_B, nullptr, loop_end + j);
        }
        if (!loop_on()) {
            loop_cores.clear();
            loop_codas.clear();
        }
    }

    if (loop_on()) {
        // the pass slots share the physical core weights; each keeps its own KV and recurrent state
        for (int il = loop_n_phys; il < n_layer; ++il) {
            layers[il] = layers[loop_phys(il)];
        }
        for (int il = 0; il < loop_n_phys; ++il) {
            const auto & l = layers[il];
            const bool ok = !l.wqkv_z && !l.ssm_beta_alpha_cat && l.ffn_gate && !l.ffn_up_par &&
                    (hparams.is_recr(il) ? (l.wqkv && l.wqkv_gate && l.ssm_beta && l.ssm_alpha) : (l.wq && l.wk && l.wv));
            if (!ok) {
                throw std::runtime_error(format("qwen35 loop: layer %d has a fused or parallel projection layout the loop LoRA does not hook", il));
            }
            for (const char * sfx : { "attn_k.k_scale", "attn_v.v_scale", "attn_qkv.suh", "attn_qkv.svh", "ffn_up.suh", "ssm_out.suh", "attn_q.suh" }) {
                if (ml.get_tensor_meta(format("blk.%d.%s", il, sfx).c_str())) {
                    throw std::runtime_error(format("qwen35 loop: per-slot side tensor blk.%d.%s (EXL3 / KV scale base) is not supported", il, sfx));
                }
            }
        }
    }
}

void llama_model_qwen35::load_arch_tensors_post(llama_model_loader & ml) {
    GGML_UNUSED(ml);
    if (!loop_on()) {
        return;
    }
    // the generic pass creates optional .scale tensors by slot index after load_arch_tensors: copy the core again, and
    // refuse an MTP block whose .scale tensors that pass looked up under the moved slot's name
    for (int il = loop_n_phys; il < (int) hparams.n_layer(); ++il) {
        layers[il] = layers[loop_phys(il)];
    }
    if (hparams.n_layer_nextn) {
        const auto & m = layers[hparams.n_layer()];
        for (const ggml_tensor * t : { m.wq_s, m.wk_s, m.wv_s, m.wo_s, m.ffn_gate_s, m.ffn_up_s, m.ffn_down_s }) {
            if (t) {
                throw std::runtime_error("qwen35 loop: MTP block with per-tensor scales is not supported");
            }
        }
        for (const char * sfx : { "attn_q.scale", "attn_k.scale", "attn_v.scale", "attn_output.scale", "ffn_gate.scale", "ffn_up.scale", "ffn_down.scale" }) {
            if (ml.get_tensor_meta(format("blk.%d.%s", loop_n_phys, sfx).c_str())) {
                throw std::runtime_error("qwen35 loop: MTP block with per-tensor scales is not supported");
            }
        }
    }
}

std::unique_ptr<llm_graph_context> llama_model_qwen35::build_arch_graph(const llm_graph_params & params) const {
    if (params.gtype == LLM_GRAPH_TYPE_DECODER_MTP) {
        return std::make_unique<graph_mtp>(params);
    }
    return std::make_unique<graph>(params);
}

llama_model_qwen35::graph::graph(const llm_graph_params & params) :
    llm_build_delta_net_base(params) {
    const int64_t n_embd_head = hparams.n_embd_head_v();

    GGML_ASSERT(n_embd_head == hparams.n_embd_head_k());

    ggml_tensor * cur = nullptr; // (initialised only for -Wmaybe-uninitialized)
    ggml_tensor * inpL;

    inpL = build_inp_embd(model.tok_embd);

    cb(inpL, "model.input_embed", -1);

    auto * inp = build_inp_mem_hybrid();

    ggml_tensor * inp_pos     = build_inp_pos();
    ggml_tensor * inp_out_ids = qwen35_build_inp_out_ids(*this);

    // Target layer -> predictions captured one to three attention layers earlier (graph-local only).
    const auto & lsa = llama_lsa_cfg();
    // Mixed-shape files (hparams.mix_enabled) take the recall probe and J3 only when every attention layer keeps a full
    // mixer with full head counts and dims (stale_query reads that layer's own norm and wq straight off the residual and
    // views it with the model-wide n_head / n_embd_head); otherwise both
    // are off for this graph, with one warning. Either way the attention itself stays exact (J3 only prefetches).
    bool lsa_side_ok = true;
    if (hparams.mix_enabled && (lsa.spec_recall || lsa.j3) && lsa.mode != llama_lsa_config::OFF) {
        for (int jl = 0; jl < n_layer; ++jl) {
            if (!hparams.is_recr(jl) && (hparams.mixer_kind(jl) != llama_hparams::MIX_FULL ||
                    hparams.mix_attn_k_dim[jl] != hparams.n_embd_head_k_full || hparams.mix_attn_v_dim[jl] != hparams.n_embd_head_v_full ||
                    hparams.n_head(jl) != (uint32_t) n_head || hparams.n_head_kv(jl) != (uint32_t) n_head_kv ||
                    model.layers[jl].attn_q_pad_idx != nullptr)) {
                lsa_side_ok = false;
            }
        }
        if (!lsa_side_ok) {
            static std::atomic<int> warned{-1};
            if (llama_log_once(warned)) {
                LLAMA_LOG_WARN("%s: mixed-shape model with a cut attention layer: LLAMA_LSA_SPEC_RECALL and LLAMA_LSA_J3 off\n", __func__);
            }
        }
    }
    // fork (LOOPQ): the looped core runs (T-1) extra passes over the core slots; the LSA side hooks stay off there
    const auto & qm = static_cast<const llama_model_qwen35 &>(model);
    const bool loop_loaded = qm.loop_on();
    const int  loop_T_active = (loop_loaded && params.n_loop_passes > 0)
        ? std::clamp<int>(params.n_loop_passes, 1, (int) qm.loop_T)
        : (int) qm.loop_T;
    const bool loop = loop_loaded && loop_T_active > 1;
    std::vector<int> order;
    if (!loop_loaded) {
        for (int il = 0; il < n_layer; ++il) {
            order.push_back(il);
        }
    } else {
        const int cs = (int) qm.loop_start, ce = (int) qm.loop_end, nc = ce - cs, np = qm.loop_n_phys;
        for (int il = 0; il < ce; ++il) {
            order.push_back(il);
        }
        for (int p = 1; p < loop_T_active; ++p) {
            for (int j = 0; j < nc; ++j) {
                order.push_back(np + (p - 1)*nc + j);
            }
        }
        for (int il = ce; il < np; ++il) {
            order.push_back(il);
        }
        if (lsa.mode != llama_lsa_config::OFF && (lsa.spec_recall || lsa.j3)) {
            static std::atomic<int> warned{-1};
            if (llama_log_once(warned)) {
                LLAMA_LOG_WARN("%s: [LOOPQ] looped core: LLAMA_LSA_SPEC_RECALL and LLAMA_LSA_J3 off\n", __func__);
            }
        }
    }
    const int il_last = order.back();
    const bool spec_probe = !loop_loaded && lsa.spec_recall && lsa.mode != llama_lsa_config::OFF && lsa_side_ok;
    std::vector<ggml_tensor *> spec_q1(spec_probe ? n_layer : 0, nullptr), spec_q2(spec_probe ? n_layer : 0, nullptr);
    std::vector<ggml_tensor *> spec_q3(spec_probe ? n_layer : 0, nullptr);
    if (spec_probe) {
        // Match the rs3 record pick or its 16-cell refinement, per row/union. Reject other arms, never silently
        // measure a different predictor. No prefetch, slot-map write or change to the real attention is made.
        GGML_ASSERT(lsa.mode == llama_lsa_config::KEY && lsa.idx_cache && !lsa.per_head &&
                lsa.block == 128 && (lsa.refine == 128 || lsa.refine == 16) && lsa.fused_sel && !lsa.unit_op && !lsa.rec_blk &&
                !lsa.block_sum && !lsa.fast && lsa.topp <= 0.0 && lsa.pick_every == 1 && !lsa.pick_check &&
                !lsa.blk_list && !lsa.vk && !lsa.sj_compact && lsa.resident_sticky == 0.0 &&
                lsa.slice == 0 && lsa.window >= 8192 && lsa.sinks >= 128 && (!lsa.shared || lsa.shared_union));
    }

    // Query of LSA layer `target` from an earlier layer's residual: its norm, projection, q-norm and rope.
    auto stale_query = [&](ggml_tensor * resid, int target) -> ggml_tensor * {
        const auto & layer = model.layers[target];
        GGML_ASSERT(layer.wq && !layer.wqkv); // Swift's separate joint query/gate projection
        ggml_tensor * sq = build_norm(resid, layer.attn_norm, nullptr, LLM_NORM_RMS, target);
        sq = build_lora_mm(layer.wq, sq, layer.wq_s);
        if (layer.wq_b) {
            sq = ggml_add(ctx0, sq, layer.wq_b);
        }
        sq = ggml_view_3d(ctx0, sq, n_embd_head, n_head, n_tokens,
                ggml_element_size(sq)*n_embd_head*2, ggml_element_size(sq)*n_embd_head*2*n_head, 0);
        sq = build_norm(sq, layer.attn_q_norm, nullptr, LLM_NORM_RMS, target);
        return build_rope(sq, inp_pos, target); // the same rope the target layer applies to its own Q
    };

    // LLAMA_LSA_J3 (opt-in): at mapped LSA layer i, prefetch into the slots of mapped layer i+1 (top-up) and i+3
    // (look-ahead, with the target's previous-step pick) on the side stream; mapped layers before j3_first keep the
    // whole body on the card. Decode-sized single-sequence ubatches with the record pick the stale query predicts.
    std::vector<int> j3_mapped;
    // LLAMA_LSA_J3_LEAD: also several streams under LLAMA_LSA_MULTI (at most 8 rows each), built per stream
    const bool j3_rows = ubatch.n_seqs_unq == 1 ? n_tokens <= 8 : lsa.j3_lead && lsa.multi &&
            n_tokens % ubatch.n_seqs_unq == 0 && n_tokens/ubatch.n_seqs_unq <= 8;
    if (!loop_loaded && lsa.j3 && lsa.mode != llama_lsa_config::OFF && lsa_side_ok && j3_rows) {
        const bool j3_cfg = lsa.mode == llama_lsa_config::KEY && lsa.idx_cache && !lsa.per_head &&
                lsa.block == 128 && (lsa.refine == 128 || lsa.refine == 16) && lsa.fused_sel && !lsa.unit_op && !lsa.rec_blk &&
                !lsa.block_sum && !lsa.fast && lsa.topp <= 0.0 && lsa.pick_every == 1 && !lsa.pick_check &&
                !lsa.blk_list && !lsa.vk && !lsa.sj_compact && lsa.resident_sticky == 0.0 && lsa.slice == 0 &&
                (!lsa.shared || lsa.shared_union);
        if (j3_cfg) {
            for (int jl = 0; jl < n_layer; ++jl) {
                if (!hparams.is_recr(jl) && lsa.layer_enabled(jl) && llama_lsa_map_has_layer(jl)) {
                    j3_mapped.push_back(jl);
                }
            }
        } else {
            static std::atomic<int> warned{-1};
            if (llama_log_once(warned)) {
                LLAMA_LOG_WARN("%s: LLAMA_LSA_J3 needs the key-mode fused record pick (BLOCK 128, REFINE 16/128, FUSED_SEL, "
                        "IDX_CACHE, SHARED 0/3, no PER_HEAD/UNIT_OP/BLOCK_SUM/PICK_EVERY/VK/SJ_COMPACT/STICKY/SLICE): J3 off\n", __func__);
            }
        }
    }
    auto * j3_inp = j3_mapped.empty() ? nullptr : inp->get_attn();

    // fork (LOOPQ) loop state: anchor = prelude output, m_prev / m_penult = the last two pass outputs, m_first = pass 0
    ggml_tensor * loop_anchor = nullptr, * loop_m_prev = nullptr, * loop_m_penult = nullptr, * loop_m_first = nullptr;
    ggml_tensor * loop_m_norm = nullptr; // rms_norm(m_prev) (eps 1e-5), shared by the pass's mixers
    const float loop_eps = 1e-5f, loop_match_eps = 1e-6f;
    // src * sqrt(mean(ref^2) + eps) / sqrt(mean(src^2) + eps), per token
    auto rms_match = [&](ggml_tensor * src, ggml_tensor * ref) {
        ggml_tensor * ms = ggml_sqrt(ctx0, ggml_scale_bias(ctx0, ggml_mean(ctx0, ggml_sqr(ctx0, ref)), 1.0f, loop_match_eps));
        return ggml_mul(ctx0, ggml_rms_norm(ctx0, src, loop_match_eps), ms);
    };
    auto col = [&](ggml_tensor * t, int c) {
        return ggml_view_1d(ctx0, t, t->ne[0], c*t->nb[1]);
    };

    // MTP/NextN layers are loaded as extra decoder blocks but not executed in the main pass.
    int hydra_until = -1; // [HYDRA] layers below this were built by a data-parallel block
    for (int il : order) {
        if (il < hydra_until) {
            continue;
        }
        if (llama_hydra_dp_layer(model, il)) {
            // a block of data-parallel layers: each card runs whole layers over the rows of its own sequences (llama-hydra.h).
            // The side hooks of the layer loop (looped core, mixed-shape, LSA probes / J3) stay out of v1: refuse them
            GGML_ASSERT(!loop_loaded && !hparams.mix_enabled && !j3_inp && !spec_probe && "HYDRA: looped / mixed-shape / LSA side hooks are not supported in a data-parallel block");
            int il_end = il;
            while (il_end < n_layer && llama_hydra_dp_layer(model, il_end)) {
                il_end++;
            }
            res->t_layer_inp[il] = inpL; // the block's input; intermediate layers inside a DP block do not record t_layer_inp
            for (int jl = il + 1; jl < il_end; ++jl) {
                GGML_ASSERT(!cparams.embeddings_layer_inp[jl] && "HYDRA: layer input extraction inside a DP block is not supported");
            }
            inpL = build_hydra_block(inpL, il, il_end, inp->get_attn(), inp->get_recr(), inp_pos,
                [&](ggml_tensor * x, int jl, llm_graph_input_attn_kv * sub_attn, llm_graph_input_rs * sub_rs, ggml_tensor * pos) -> ggml_tensor * {
                    ggml_tensor * res_in = x;
                    ggml_tensor * c = build_norm(x, layer_of(jl).attn_norm, nullptr, LLM_NORM_RMS, jl);
                    cb(c, "attn_norm", jl);
                    c = hparams.is_recr(jl) ? build_layer_attn_linear(sub_rs, c, jl) : build_layer_attn(sub_attn, c, pos, jl);
                    c = ggml_add(ctx0, c, res_in);
                    cb(c, "attn_residual", jl);
                    ggml_tensor * ffn_res = c;
                    ggml_tensor * pn = build_norm(c, layer_of(jl).attn_post_norm, nullptr, LLM_NORM_RMS, jl);
                    cb(pn, "attn_post_norm", jl);
                    c = build_layer_ffn(pn, jl);
                    cb(c, "ffn_out", jl);
                    c = ggml_add(ctx0, c, ffn_res);
                    cb(c, "post_ffn", jl);
                    c = build_cvec(c, jl);
                    cb(c, "l_out", jl);
                    return c;
                });
            hydra_until = il_end;
            continue;
        }
        if (loop) {
            const int cs = (int) qm.loop_start, ce = (int) qm.loop_end, nc = ce - cs, np = qm.loop_n_phys;
            const int T = loop_T_active;
            loop_cur = nullptr;
            loop_combo = -1;
            if (il == cs) {
                loop_anchor = inpL;
            }
            if (il >= np) {
                const int p = 1 + (il - np)/nc, j = (il - np) % nc;
                loop_combo = (T - 1)*(T - 2)/2 + (p - 1);
                if (j == 0) {
                    // workspace entry: anchor + tanh(gs) (rms_match(ns, anchor) - anchor) + gm B_e A_e [ns; na]
                    loop_m_norm = ggml_rms_norm(ctx0, loop_m_prev, loop_eps);
                    ggml_tensor * ns = ggml_mul(ctx0, loop_m_norm, qm.loop_ws_norm_s);
                    ggml_tensor * na = ggml_mul(ctx0, ggml_rms_norm(ctx0, loop_anchor, loop_eps), qm.loop_ws_norm_a);
                    ggml_tensor * s_hat = rms_match(ns, loop_anchor);
                    ggml_tensor * delta = ggml_mul_mat(ctx0, qm.loop_ws_entry_b,
                            ggml_mul_mat(ctx0, qm.loop_ws_entry_a, ggml_concat(ctx0, ns, na, 0)));
                    ggml_tensor * x = ggml_add(ctx0, loop_anchor,
                            ggml_mul(ctx0, ggml_sub(ctx0, s_hat, loop_anchor), col(qm.loop_ws_gs, loop_combo)));
                    inpL = ggml_add(ctx0, x, ggml_mul(ctx0, delta, col(qm.loop_ws_gm, loop_combo)));
                    cb(inpL, "loop_ws_out", il);
                }
                // cross-pass mixer: x + dk x + g B_m A_m (norm_j(m_prev))
                const auto & c = qm.loop_cores[j];
                ggml_tensor * u = ggml_mul(ctx0, loop_m_norm, c.mix_norm);
                ggml_tensor * delta = ggml_mul_mat(ctx0, c.mix_b, ggml_mul_mat(ctx0, c.mix_a, u));
                inpL = ggml_add(ctx0, ggml_add(ctx0, inpL, ggml_mul(ctx0, inpL, col(c.mix_dk, loop_combo))),
                        ggml_mul(ctx0, delta, col(c.mix_g, loop_combo)));
                cb(inpL, "loop_mix_out", il);
                loop_cur = c.lora;
            } else {
                const float eff_cd_omega = (T >= 3 || qm.loop_cd_omega_env) ? qm.loop_cd_omega : 0.0f;
                if (il == ce && eff_cd_omega != 0.0f) {
                    // LoopCD-hidden before the coda: m + omega (m - ref), rms-matched to m
                    ggml_tensor * ref = qm.loop_cd_ref_first ? loop_m_first : loop_m_penult;
                    ggml_tensor * h = ggml_add(ctx0, loop_m_prev,
                            ggml_scale(ctx0, ggml_sub(ctx0, loop_m_prev, ref), eff_cd_omega));
                    inpL = qm.loop_cd_rms_match ? rms_match(h, loop_m_prev) : h;
                    cb(inpL, "loop_cd_out", il);
                }
                if (il >= ce && il < ce + (int) qm.loop_coda_n) {
                    loop_cur = qm.loop_codas[il - ce].lora;
                }
            }
        }

        res->t_layer_inp[il] = inpL;

        ggml_tensor * inpSA = inpL;

        if (!hparams.mix_enabled) {
            cur = build_norm(inpL, layer_of(il).attn_norm, nullptr, LLM_NORM_RMS, il);
            cb(cur, "attn_norm", il);

            ggml_build_forward_expand(gf, cur);
        }

        lsa_spec_q = spec_probe ? spec_q1[il] : nullptr;
        lsa_spec_q2 = spec_probe ? spec_q2[il] : nullptr;
        lsa_spec_q3 = spec_probe ? spec_q3[il] : nullptr;
        lsa_spec_sel = nullptr;
        if (spec_probe && !hparams.is_recr(il) &&
                lsa.layer_enabled(il) && llama_lsa_map_has_layer(il) && n_tokens <= 8 && ubatch.n_seqs_unq == 1) {
            int next = il;
            for (int ahead = 1; ahead <= 3; ++ahead) {
                do { ++next; } while (next < n_layer && (hparams.is_recr(next) ||
                        !lsa.layer_enabled(next) || !llama_lsa_map_has_layer(next)));
                if (next == n_layer) { break; }
                ggml_tensor * sq = stale_query(inpL, next);
                (ahead == 1 ? spec_q1 : ahead == 2 ? spec_q2 : spec_q3)[next] = sq;
                cb(sq, ahead == 1 ? "lsa_spec_q" : ahead == 2 ? "lsa_spec_q2" : "lsa_spec_q3", next);
                ggml_build_forward_expand(gf, sq); // capture before this source layer runs
            }
        }

        if (j3_inp) {
            const auto it = std::find(j3_mapped.begin(), j3_mapped.end(), il);
            if (it != j3_mapped.end()) {
                const int i = (int) (it - j3_mapped.begin()), first = lsa.j3_first, n_map = (int) j3_mapped.size();
                const int protect = lsa.j3_prev ? GGML_LSA_PREFETCH_PROTECT_PREV : 0;
                const int ahead = lsa.j3_lead ? lsa.j3_ahead : 3; // LLAMA_LSA_J3_LEAD: RESIDENT_FIRST layers ahead
                // nearest target first: the side stream runs the passes in issue order
                // LLAMA_LSA_J3_LEAD with J3_A1 0 (its default): no top-up at all (it would queue behind the far passes)
                if (ahead > 1 && (!lsa.j3_lead || lsa.j3_a1 > 0) && i + 1 < n_map && i + 1 >= first) {
                    const int t = j3_mapped[i + 1];
                    const bool prev_here = lsa.j3_prev && i + 1 < ahead; // no look-ahead source for this target
                    build_attn_lsa_j3(j3_inp, lsa.j3_a1 > 0 ? stale_query(inpL, t) : nullptr, t, lsa.j3_a1,
                            protect | (prev_here ? GGML_LSA_PREFETCH_PREV : 0), 1);
                }
                if (i + ahead < n_map && i + ahead >= first) {
                    const int t = j3_mapped[i + ahead];
                    build_attn_lsa_j3(j3_inp, lsa.j3_a3 > 0 ? stale_query(inpL, t) : nullptr, t, lsa.j3_a3,
                            protect | (lsa.j3_prev ? GGML_LSA_PREFETCH_PREV : 0), 0);
                }
            }
        }

        if (hparams.mix_enabled) {
            // the recall-probe / J3 hooks above ran on this layer's input residual exactly as for a plain layer
            inpL = build_layer_mix(inp, inpL, inp_pos, inp_out_ids, il);
            continue;
        }

        // Determine layer type and build appropriate attention mechanism
        if (hparams.is_recr(il)) {
            // Linear attention layer (gated delta net)
            cur = build_layer_attn_linear(inp->get_recr(), cur, il);
        } else {
            // Full attention layer
            cur = build_layer_attn(inp->get_attn(), cur, inp_pos, il);
        }

        if (il == il_last && crop_before_nextn(inp_out_ids)) {
            cur   = ggml_get_rows(ctx0, cur,   inp_out_ids);
            inpSA = ggml_get_rows(ctx0, inpSA, inp_out_ids);
        }

        // Residual connection
        cur = ggml_add(ctx0, cur, inpSA);
        cb(cur, "attn_residual", il);

        // Save the tensor before post-attention norm for residual connection
        ggml_tensor * ffn_residual = cur;

        // Post-attention norm
        ggml_tensor * attn_post_norm = build_norm(cur, layer_of(il).attn_post_norm, nullptr, LLM_NORM_RMS, il);
        cb(attn_post_norm, "attn_post_norm", il);

        // Dense FFN layer - without residual connection
        cur = build_layer_ffn(attn_post_norm, il);
        cb(cur, "ffn_out", il);

        // Residual connection for FFN - add to the tensor from before post_attention_layernorm
        cur = ggml_add(ctx0, cur, ffn_residual);
        cb(cur, "post_ffn", il);

        cur = build_cvec(cur, il);
        cb(cur, "l_out", il);

        // Input for next layer
        inpL = cur;

        if (loop && (il == (int) qm.loop_end - 1 ||
                (il >= qm.loop_n_phys && (il - qm.loop_n_phys) % (int) (qm.loop_end - qm.loop_start) == (int) (qm.loop_end - qm.loop_start) - 1))) {
            loop_m_penult = il < qm.loop_n_phys ? inpL : loop_m_prev;
            loop_m_prev   = inpL;
            if (il < qm.loop_n_phys) {
                loop_m_first = inpL;
            }
        }
    }
    loop_cur = nullptr;
    cur = inpL;

    cur = build_norm(cur, model.output_norm, nullptr, LLM_NORM_RMS, -1);

    cb(cur, "h_nextn", -1);
    res->t_h_nextn = cur;

    if (crop_after_nextn(inp_out_ids)) {
        cur = ggml_get_rows(ctx0, cur, inp_out_ids);
    }

    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    if (model.cls_out) {
        ggml_tensor * embd = build_lora_mm(model.cls_out, cur);
        if (model.cls_out_b) {
            embd = ggml_add(ctx0, embd, model.cls_out_b);
        }
        cb(embd, "result_embd_proj", -1);
        res->t_embd = embd;
        ggml_build_forward_expand(gf, embd);
    }

    // LM head
    ggml_tensor * head_in = cur;
    if (model.output_tier[0] != nullptr) {
        const int n_tiers = model.output_tier[2] ? 3 : model.output_tier[1] ? 2 : 1;
        for (int t = 0; t < n_tiers; ++t) {
            if (hadamard_rotations != nullptr && hadamard_rotations->count(model.output_tier[t])) {
                GGML_ABORT("qwen35: a Hadamard rotation on the frequency-tiered output head is not supported");
            }
        }
        cur = llama_head_tiers_logits(ctx0, model.output_tier, n_tiers, model.output_tier_map, cur);
    } else {
        cur = build_lora_mm(model.output, cur, model.output_s);
    }
    cur = build_head_hotword(cur, head_in); // HOTWORD-ROWS (LLAMA_HEAD_HOTWORD; unchanged when unset)

    cb(cur, "result_output", -1);
    res->t_logits = cur;
}

// Heads of x [d, n_heads, ...] picked by idx [n_out] (I32), giving [d, n_out, ...]. ggml_get_rows picks along dim 1 of a
// 2D view, so the head dim is moved to the outside, picked, and moved back.
static ggml_tensor * qwen35_mix_gather_heads(ggml_context * ctx0, ggml_tensor * x, ggml_tensor * idx) {
    GGML_ASSERT(x->ne[3] >= 1 && idx->type == GGML_TYPE_I32);
    const int64_t d = x->ne[0], t = x->ne[2], sq = x->ne[3], n_out = idx->ne[0];

    ggml_tensor * xp = ggml_cont(ctx0, ggml_permute(ctx0, x, 0, 3, 1, 2));          // [d, t, sq, n_heads]
    xp = ggml_reshape_2d(ctx0, xp, d * t * sq, x->ne[1]);
    xp = ggml_get_rows(ctx0, xp, idx);                                               // [d*t*sq, n_out]
    xp = ggml_reshape_4d(ctx0, xp, d, t, sq, n_out);
    return ggml_cont(ctx0, ggml_permute(ctx0, xp, 0, 2, 3, 1));                      // [d, n_out, t, sq]
}

ggml_tensor * llama_model_qwen35::graph::build_mix_read(
        ggml_tensor * h,
        ggml_tensor * norm,
        ggml_tensor * rank_read,
           uint32_t   kind,
            int32_t   span,
                int   il) {
    if (kind == llama_hparams::MIX_SPAN) {
        // y = (h D_r) * rs(h): the span's norm weight is folded into the sublayer's input projections, so the
        // read is a plain (weightless) rms scale of h followed by D_r^T
        GGML_ASSERT(norm == nullptr && (size_t) span < model.mix_span_read.size() && model.mix_span_read[span] != nullptr);
        ggml_tensor * y = build_norm(h, nullptr, nullptr, LLM_NORM_RMS, il);
        cb(y, "mix_span_rms", il);
        y = build_lora_mm(model.mix_span_read[span], y);
        cb(y, "mix_span_read", il);
        return y;
    }

    ggml_tensor * y = build_norm(h, norm, nullptr, LLM_NORM_RMS, il);
    if (kind == llama_hparams::MIX_RANK) {
        GGML_ASSERT(rank_read != nullptr);
        y = build_lora_mm(rank_read, y);
        cb(y, "mix_rank_read", il);
    }
    return y;
}

ggml_tensor * llama_model_qwen35::graph::build_mix_write(
        ggml_tensor * out,
        ggml_tensor * rank_write,
           uint32_t   kind,
            int32_t   span,
                int   il) {
    if (kind == llama_hparams::MIX_SPAN) {
        GGML_ASSERT((size_t) span < model.mix_span_write.size() && model.mix_span_write[span] != nullptr);
        out = build_lora_mm(model.mix_span_write[span], out);
        cb(out, "mix_span_write", il);
    } else if (kind == llama_hparams::MIX_RANK) {
        GGML_ASSERT(rank_write != nullptr);
        out = build_lora_mm(rank_write, out);
        cb(out, "mix_rank_write", il);
    }
    return out;
}

ggml_tensor * llama_model_qwen35::graph::build_layer_mix(
        llm_graph_input_mem_hybrid * inp,
                      ggml_tensor * inpL,
                      ggml_tensor * inp_pos,
                      ggml_tensor * inp_out_ids,
                              int   il) {
    const auto & layer = layer_of(il);

    const uint32_t mixer_kind = hparams.mixer_kind(il);
    const uint32_t mlp_kind   = hparams.mlp_kind(il);

    ggml_tensor * h   = inpL;
    ggml_tensor * cur = nullptr;

    const bool crop = il == n_layer - 1 && crop_before_nextn(inp_out_ids);

    // ---- mixer (GDN or attention) with its residual; a removed mixer leaves the residual stream untouched
    if (mixer_kind != llama_hparams::MIX_REMOVED) {
        cur = build_mix_read(h, layer.attn_norm, layer.mixer_read, mixer_kind, hparams.mix_mixer_span[il], il);
        cb(cur, "attn_norm", il);

        ggml_build_forward_expand(gf, cur);

        if (hparams.is_recr(il)) {
            cur = build_layer_attn_linear(inp->get_recr(), cur, il);
        } else {
            cur = build_layer_attn(inp->get_attn(), cur, inp_pos, il);
        }

        cur = build_mix_write(cur, layer.mixer_write, mixer_kind, hparams.mix_mixer_span[il], il);

        if (crop) {
            cur = ggml_get_rows(ctx0, cur, inp_out_ids);
            h   = ggml_get_rows(ctx0, h,   inp_out_ids);
        }

        h = ggml_add(ctx0, cur, h);
        cb(h, "attn_residual", il);
    } else if (crop) {
        h = ggml_get_rows(ctx0, h, inp_out_ids);
    }

    // ---- MLP with its residual
    if (mlp_kind != llama_hparams::MIX_REMOVED) {
        ggml_tensor * y = build_mix_read(h, layer.attn_post_norm, layer.mlp_read, mlp_kind, hparams.mix_mlp_span[il], il);
        cb(y, "attn_post_norm", il);

        cur = build_layer_ffn(y, il);
        cb(cur, "ffn_out", il);

        cur = build_mix_write(cur, layer.mlp_write, mlp_kind, hparams.mix_mlp_span[il], il);

        h = ggml_add(ctx0, cur, h);
        cb(h, "post_ffn", il);
    }

    h = build_cvec(h, il);
    cb(h, "l_out", il);

    return h;
}

// fork (LOOPQ): y + B (g (A x)) with the per-pass gate column g (core) or none (coda: B carries alpha/r)
ggml_tensor * llama_model_qwen35::graph::loop_lora_add(ggml_tensor * y, ggml_tensor * x, int target, int il) {
    if (!loop_cur || !loop_cur[target].a) {
        return y;
    }
    const auto & l = loop_cur[target];
    ggml_tensor * t = ggml_mul_mat(ctx0, l.a, x);
    if (l.g) {
        GGML_ASSERT(loop_combo >= 0 && loop_combo < l.g->ne[1]);
        t = ggml_mul(ctx0, t, ggml_view_1d(ctx0, l.g, l.g->ne[0], loop_combo*l.g->nb[1]));
    }
    ggml_tensor * d = ggml_mul_mat(ctx0, l.b, t);
    cb(d, "loop_lora", il);
    GGML_ASSERT(ggml_nelements(d) == ggml_nelements(y));
    return ggml_add(ctx0, y, ggml_reshape(ctx0, d, y));
}

std::pair<ggml_tensor *, ggml_tensor *> llama_model_qwen35::graph::build_qkvz(
                ggml_tensor * input,
                        int   il) {
    const int64_t n_seqs       = n_seqs_eff(); // [HYDRA] the sequences of the data-parallel pass
    const int64_t n_seq_tokens = ubatch.n_seq_tokens;

    if (layer_of(il).wqkv_z) {
        ggml_tensor * qkvz = build_lora_mm(layer_of(il).wqkv_z, input);
        cb(qkvz, "linear_attn_qkvz", il);

        const int64_t n_z   = hparams.ssm_d_state * hparams.ssm_dt_rank;
        const int64_t n_qkv = qkvz->ne[0] - n_z;

        ggml_tensor * qkv_mixed = ggml_view_3d(ctx0, qkvz, n_qkv, n_seq_tokens, n_seqs, qkvz->nb[1], qkvz->nb[1] * n_seq_tokens, 0);
        cb(qkv_mixed, "linear_attn_qkv_mixed", il);

        ggml_tensor * z = ggml_view_2d(ctx0, qkvz, n_z, n_seq_tokens * n_seqs, qkvz->nb[1], ggml_row_size(qkvz->type, n_qkv));
        cb(z, "z", il);

        return { qkv_mixed, z };
    }

    if (layer_of(il).wqkv_gate == nullptr) {
        // EXL3 fused [in_proj_qkv | in_proj_z]: one matmul, split by views
        const int64_t n_tok     = n_seq_tokens * n_seqs;
        const int64_t value_dim = hparams.ssm_d_state * hparams.ssm_dt_rank;
        const int64_t conv_dim  = layer_of(il).wqkv->ne[1] - value_dim;
        GGML_ASSERT(layer_of(il).wqkv_s == nullptr && layer_of(il).wqkv_gate_s == nullptr);

        ggml_tensor * qkvz = build_lora_mm(layer_of(il).wqkv, input, nullptr);
        cb(qkvz, "linear_attn_qkvz", il);
        const size_t es = ggml_element_size(qkvz);

        ggml_tensor * qkv_mixed = ggml_view_2d(ctx0, qkvz, conv_dim, n_tok, qkvz->nb[1], 0);
        qkv_mixed = ggml_cont_3d(ctx0, qkv_mixed, conv_dim, n_seq_tokens, n_seqs);
        cb(qkv_mixed, "linear_attn_qkv_mixed", il);

        ggml_tensor * z = ggml_view_2d(ctx0, qkvz, value_dim, n_tok, qkvz->nb[1], conv_dim * es);
        z = ggml_cont(ctx0, z);
        cb(z, "z", il);

        return { qkv_mixed, z };
    }

    ggml_tensor * qkv_mixed = build_lora_mm(layer_of(il).wqkv, input, layer_of(il).wqkv_s);
    qkv_mixed = ggml_reshape_3d(ctx0, qkv_mixed, qkv_mixed->ne[0], n_seq_tokens, n_seqs);
    cb(qkv_mixed, "linear_attn_qkv_mixed", il);

    ggml_tensor * z = build_lora_mm(layer_of(il).wqkv_gate, input, layer_of(il).wqkv_gate_s);
    cb(z, "z", il);

    return { qkv_mixed, z };
}

ggml_tensor * llama_model_qwen35::graph::build_norm_gated(
        ggml_tensor * input,
        ggml_tensor * weights,
        ggml_tensor * gate,
        int           layer) {
    ggml_tensor * normalized = build_norm(input, weights, nullptr, LLM_NORM_RMS, layer);
    ggml_tensor * gated_silu = ggml_silu(ctx0, gate);

    return ggml_mul(ctx0, normalized, gated_silu);
}

// Dense SwiGLU FFN of a layer: separate gate/up (silu(gate)*up), or (EXL3 fused layout) one ffn_up = [gate | up]
// matmul followed by ggml_swiglu (silu of the first half times the second half).
static ggml_tensor * qwen35_build_dense_ffn(llm_graph_context & g, const llama_layer & layer, ggml_tensor * cur, int il) {
    if (layer.ffn_gate == nullptr) {
        GGML_ASSERT(layer.ffn_up_s == nullptr && layer.ffn_gate_s == nullptr);
        return g.build_ffn(cur,
            layer.ffn_up,   nullptr, nullptr,
            nullptr,        nullptr, nullptr,
            layer.ffn_down, nullptr, layer.ffn_down_s,
            nullptr,
            LLM_FFN_SWIGLU, LLM_FFN_SEQ, il);
    }
    return g.build_ffn(cur,
        layer.ffn_up,   nullptr, layer.ffn_up_s,
        layer.ffn_gate, nullptr, layer.ffn_gate_s,
        layer.ffn_down, nullptr, layer.ffn_down_s,
        nullptr,
        LLM_FFN_SILU, LLM_FFN_PAR, il);
}

// Q(+gate)/K/V projections for a row range that is not the whole ubatch (the batched MTP draft block), where
// llm_graph_context::build_qkv cannot be used because it views n_tokens rows. Separate wq/wk/wv, or (EXL3 fused
// layout) one wqkv matmul [attn_q(with gate) | attn_k | attn_v] split by views. Qfull is [(n_embd_head*2)*n_head, n_tok]
// (row stride in nb[1]), K/V are [n_embd_head, n_head_kv, n_tok] views.
static void qwen35_build_qkv_rows(
        llm_graph_context & g,
        const llama_layer & layer,
        ggml_tensor *       cur,
        int64_t             n_tok,
        ggml_tensor *&      Qfull,
        ggml_tensor *&      K,
        ggml_tensor *&      V,
        int                 il) {
    ggml_context * ctx0 = g.ctx0;
    const int64_t n_head      = g.n_head;
    const int64_t n_head_kv   = g.n_head_kv;
    const int64_t n_embd_head = g.hparams.n_embd_head_v();

    if (layer.wqkv != nullptr) {
        GGML_ASSERT(layer.wqkv_s == nullptr && layer.wqkv_b == nullptr);
        const int64_t n_q = n_embd_head * 2 * n_head;
        const int64_t n_k = n_embd_head * n_head_kv;
        const int64_t n_v = n_embd_head * n_head_kv;
        GGML_ASSERT(layer.wqkv->ne[1] == n_q + n_k + n_v);

        ggml_tensor * qkv = g.build_lora_mm(layer.wqkv, cur, nullptr);
        g.cb(qkv, "qkv_fused", il);
        const size_t es = ggml_element_size(qkv);

        Qfull = ggml_view_2d(ctx0, qkv, n_q, n_tok, qkv->nb[1], 0);
        K     = ggml_view_3d(ctx0, qkv, n_embd_head, n_head_kv, n_tok, es * n_embd_head, qkv->nb[1], es * n_q);
        V     = ggml_view_3d(ctx0, qkv, n_embd_head, n_head_kv, n_tok, es * n_embd_head, qkv->nb[1], es * (n_q + n_k));
        return;
    }

    Qfull = g.build_lora_mm(layer.wq, cur, layer.wq_s);
    K = g.build_lora_mm(layer.wk, cur, layer.wk_s);
    K = ggml_reshape_3d(ctx0, K, n_embd_head, n_head_kv, n_tok);
    V = g.build_lora_mm(layer.wv, cur, layer.wv_s);
    V = ggml_reshape_3d(ctx0, V, n_embd_head, n_head_kv, n_tok);
}

ggml_tensor * llama_model_qwen35::graph::build_layer_attn(
        llm_graph_input_attn_kv * inp,
        ggml_tensor *             cur,
        ggml_tensor *             inp_pos,
        int                       il) {
    const int64_t dk = hparams.mix_enabled ? hparams.mix_attn_k_dim[il] : hparams.n_embd_head_k(il);
    const int64_t dv = hparams.mix_enabled ? hparams.mix_attn_v_dim[il] : hparams.n_embd_head_v(il);
    const int64_t cache_dim = hparams.n_embd_head_k(il);

    // Order: joint QG projection, QG split, Q norm, KV projection, K norm, RoPE, attention

    // Qwen3Next uses a single Q projection that outputs query + gate
    // mixed-shape pruned models cut query heads per layer (KV heads are never cut)
    const int64_t n_head_l    = hparams.mix_enabled ? hparams.n_head(il)    : n_head;
    const int64_t n_head_kv_l = hparams.mix_enabled ? hparams.n_head_kv(il) : n_head_kv;

    auto [Qcur_full0, Kcur0, Vcur0] = build_qkv(layer_of(il), cur,
            dk + dv, n_head_l,
            dk,             n_head_kv_l,
            dv,             n_head_kv_l,
            il, false);
    // fork (LOOPQ): the loop LoRA on the Q(+gate), K and V projections (pass >= 1 / coda only; else the same tensors)
    ggml_tensor * Qcur_full = loop_lora_add(Qcur_full0, cur, LOOPQ_Q, il);
    ggml_tensor * Kcur      = loop_lora_add(Kcur0,      cur, LOOPQ_K, il);
    ggml_tensor * Vcur      = loop_lora_add(Vcur0,      cur, LOOPQ_V, il);
    cb(Qcur_full, "Qcur_full", il);
    cb(Kcur, "Kcur", il);
    cb(Vcur, "Vcur", il);

    ggml_tensor * Qcur = ggml_view_3d(ctx0, Qcur_full, dk, n_head_l, n_tokens,
        ggml_element_size(Qcur_full) * (dk + dv),
        ggml_element_size(Qcur_full) * (dk + dv) * n_head_l, 0);
    cb(Qcur, "Qcur_reshaped", il);

    // Apply Q normalization
    Qcur = build_norm(Qcur, layer_of(il).attn_q_norm, nullptr, LLM_NORM_RMS, il);
    cb(Qcur, "Qcur_normed", il);

    // Apply K normalization
    Kcur = ggml_reshape_3d(ctx0, Kcur, dk, n_head_kv_l, n_tokens);
    Kcur = build_norm(Kcur, layer_of(il).attn_k_norm, nullptr, LLM_NORM_RMS, il);
    cb(Kcur, "Kcur_normed", il);

    ggml_tensor * gate = ggml_view_3d(ctx0, Qcur_full, dv, n_head_l, n_tokens,
        ggml_element_size(Qcur_full) * (dk + dv),
        ggml_element_size(Qcur_full) * (dk + dv) * n_head_l,
        ggml_element_size(Qcur_full) * dk);
    gate = ggml_cont_2d(ctx0, gate, dv * n_head_l, n_tokens);
    cb(gate, "gate_reshaped", il);

    Vcur = ggml_reshape_3d(ctx0, Vcur, dv, n_head_kv_l, n_tokens);

    // Apply MRoPE
    Qcur = build_rope(Qcur, inp_pos, il);
    Kcur = build_rope(Kcur, inp_pos, il);

    cb(Qcur, "Qcur", il);
    cb(Kcur, "Kcur", il);
    cb(Vcur, "Vcur", il);

    // Uneven GQA groups (a mixed-shape model whose kept query heads are not the same count for every KV group): attention
    // broadcasts KV head g over query heads [g*m, (g+1)*m), so every group is padded to the largest group size m. The
    // padded slots repeat a real head of their group and their outputs are dropped again after attention.
    const bool padded_q = layer_of(il).attn_q_pad_idx != nullptr;
    GGML_ASSERT(padded_q || n_head_l % n_head_kv_l == 0);
    if (padded_q) {
        GGML_ASSERT(layer_of(il).attn_q_inv_idx != nullptr);
        Qcur = qwen35_mix_gather_heads(ctx0, ggml_reshape_4d(ctx0, Qcur, dk, n_head_l, n_tokens, 1), layer_of(il).attn_q_pad_idx);
        Qcur = ggml_reshape_3d(ctx0, Qcur, dk, Qcur->ne[1], n_tokens);
        cb(Qcur, "Qcur_padded", il);
    }

    // Attention computation
    const float kq_scale = hparams.f_attention_scale == 0.0f ? 1.0f / sqrtf(float(dk)) : hparams.f_attention_scale;

    if (dk != cache_dim) {
        Qcur = ggml_pad(ctx0, Qcur, cache_dim - dk, 0, 0, 0);
        Kcur = ggml_pad(ctx0, Kcur, cache_dim - dk, 0, 0, 0);
    }
    if (dv != cache_dim) {
        Vcur = ggml_pad(ctx0, Vcur, cache_dim - dv, 0, 0, 0);
    }

    cur = build_attn(inp,
                nullptr, nullptr, nullptr,
                Qcur, Kcur, Vcur, nullptr, nullptr, nullptr, kq_scale, il);
    cb(cur, "attn_pregate", il);

    if (dv != cache_dim) {
        cur = ggml_reshape_3d(ctx0, cur, cache_dim, cur->ne[0] / cache_dim, n_tokens);
        cur = ggml_cont(ctx0, ggml_view_3d(ctx0, cur, dv, cur->ne[1], n_tokens, cur->nb[1], cur->nb[2], 0));
        cur = ggml_reshape_2d(ctx0, cur, dv * cur->ne[1], n_tokens);
    }

    if (padded_q) {
        cur = ggml_reshape_4d(ctx0, cur, dv, cur->ne[0] / dv, n_tokens, 1);
        cur = qwen35_mix_gather_heads(ctx0, cur, layer_of(il).attn_q_inv_idx);
        cur = ggml_reshape_2d(ctx0, cur, dv * n_head_l, n_tokens);
        cb(cur, "attn_unpadded", il);
    }

    ggml_tensor * gate_sigmoid = ggml_sigmoid(ctx0, gate);
    cb(gate_sigmoid, "gate_sigmoid", il);

    cur = ggml_mul(ctx0, cur, gate_sigmoid);
    cb(cur, "attn_gated", il);

    ggml_tensor * o_in = cur;
    cur = build_lora_mm(layer_of(il).wo, cur, layer_of(il).wo_s);
    cur = loop_lora_add(cur, o_in, LOOPQ_O, il);
    cb(cur, "attn_output", il);

    return cur;
}

ggml_tensor * llama_model_qwen35::graph::build_layer_attn_linear(
        llm_graph_input_rs * inp,
        ggml_tensor *        cur,
        int                  il) {
    const auto * mctx_cur = inp->mctx;

    // a mixed-shape pruned model cuts value heads per layer (the key heads are never cut)
    const int64_t d_inner      = hparams.ssm_d_inner_l(il);
    const int64_t n_seqs       = n_seqs_eff(); // [HYDRA] the sequences of the data-parallel pass
    const int64_t head_k_dim   = hparams.ssm_k_dim_l(il);
    const int64_t num_k_heads  = hparams.ssm_k_heads_l(il);
    const int64_t num_v_heads  = hparams.mix_enabled ? hparams.mix_ssm_v_heads[il] : hparams.ssm_dt_rank;
    const int64_t head_v_dim   = d_inner / num_v_heads;
    const int64_t state_dim    = hparams.ssm_state_dim_l(il);
    const int64_t n_seq_tokens = ubatch.n_seq_tokens;

    GGML_ASSERT(n_seqs != 0);
    GGML_ASSERT(ubatch.equal_seqs());
    GGML_ASSERT(n_tokens == n_seq_tokens * n_seqs);

    // Input projections
    auto qkvz = build_qkvz(cur, il);
    ggml_tensor * qkv_mixed = loop_lora_add(qkvz.first, cur, LOOPQ_QKV, il); // fork (LOOPQ): pass >= 1 / coda only
    ggml_tensor * z         = qkvz.second;

    ggml_tensor * beta  = nullptr;
    ggml_tensor * alpha = nullptr;
    if (layer_of(il).ssm_beta_alpha_cat) {
        ggml_tensor * ba = build_lora_mm(layer_of(il).ssm_beta_alpha_cat, cur);
        cb(ba, "beta_alpha", il);

        beta  = ggml_view_4d(ctx0, ba, 1, num_v_heads, n_seq_tokens, n_seqs,
                ggml_element_size(ba), ba->nb[1], ba->nb[1] * n_seq_tokens, 0);
        alpha = ggml_view_3d(ctx0, ba, num_v_heads, n_seq_tokens, n_seqs,
                ba->nb[1], ba->nb[1] * n_seq_tokens, ggml_row_size(ba->type, num_v_heads));
    } else {
        beta = build_lora_mm(layer_of(il).ssm_beta, cur, layer_of(il).ssm_beta_s);
        beta = loop_lora_add(beta, cur, LOOPQ_BETA, il);
        beta = ggml_reshape_4d(ctx0, beta, 1, num_v_heads, n_seq_tokens, n_seqs);
    }
    cb(beta, "beta", il);

    beta = ggml_sigmoid(ctx0, beta);
    cb(beta, "beta_sigmoid", il);

    if (!layer_of(il).ssm_beta_alpha_cat) {   // separate tensors: same node order as before the v1.0 merge
        alpha = build_lora_mm(layer_of(il).ssm_alpha, cur, layer_of(il).ssm_alpha_s);
        alpha = loop_lora_add(alpha, cur, LOOPQ_ALPHA, il);
        alpha = ggml_reshape_3d(ctx0, alpha, num_v_heads, n_seq_tokens, n_seqs);
    }
    cb(alpha, "alpha", il);

    ggml_tensor * alpha_biased   = ggml_add(ctx0, alpha, layer_of(il).ssm_dt);
    ggml_tensor * alpha_softplus = ggml_softplus(ctx0, alpha_biased);
    cb(alpha_softplus, "a_softplus", il);

    ggml_tensor * gate = ggml_mul(ctx0, alpha_softplus, layer_of(il).ssm_a);  // -A_log.exp() * softplus
    cb(gate, "gate", il);

    gate = ggml_reshape_4d(ctx0, gate, 1, num_v_heads, n_seq_tokens, n_seqs);

    ggml_tensor * conv_states_all = mctx_cur->get_r_l(il);
    ggml_tensor * ssm_states_all  = mctx_cur->get_s_l(il);

    ggml_tensor * conv_kernel      = layer_of(il).ssm_conv1d;
    const int64_t conv_kernel_size = conv_kernel->ne[0];
    const int64_t conv_channels    = d_inner + 2 * num_k_heads * head_k_dim;

    ggml_tensor * conv_input = build_conv_state(inp, conv_states_all, qkv_mixed, conv_kernel_size, conv_channels, il);

    // [GDNGETTER] LLAMA_GDN_STATE_GETTER=1: own GET_ROWS(cache, s_copy_main) for the ubatch states, so the CUDA #87
    // plan can let the gdn read the cache rows in place (see qwen4exp.cpp). Same rows, same bytes; default off.
    static const bool gdn_getter = [] { const char * e = getenv("LLAMA_GDN_STATE_GETTER"); return e != nullptr && atoi(e) != 0; }();
    GGML_ASSERT(!(gdn_getter && hydra_n_seqs >= 0) && "HYDRA: LLAMA_GDN_STATE_GETTER is not supported");
    ggml_tensor * state = gdn_getter ?
        build_rs(inp, ssm_states_all, hparams.n_embd_s(il), n_seqs,
                 [](ggml_context * ctx, ggml_tensor * states, ggml_tensor * ids) { return ggml_get_rows(ctx, states, ids); }) :
        build_rs(inp, ssm_states_all, hparams.n_embd_s(il), n_seqs);
    state = ggml_reshape_4d(ctx0, state, state_dim, state_dim, num_v_heads, n_seqs);
    cb(state, "state_predelta", il);

    ggml_tensor * conv_output_proper = ggml_ssm_conv(ctx0, conv_input, conv_kernel);
    if (inp->tree_parent != nullptr) {
        ggml_ssm_conv_set_tree_parent(conv_output_proper, inp->tree_parent);
    }
    cb(conv_output_proper, "conv_output_raw", il);

    ggml_tensor * conv_output_silu = ggml_silu(ctx0, conv_output_proper);
    cb(conv_output_silu, "conv_output_silu", il);

    ggml_tensor * conv_qkv_mix = conv_output_silu;

    // Calculate the total conv dimension
    int64_t qkv_dim = head_k_dim * num_k_heads * 2 + head_v_dim * num_v_heads;
    int64_t nb1_qkv = ggml_row_size(conv_qkv_mix->type, qkv_dim);

    // Extract the convolved Q, K, V from conv_output
    ggml_tensor * q_conv = ggml_view_4d(ctx0, conv_qkv_mix, head_k_dim, num_k_heads, n_seq_tokens, n_seqs,
            ggml_row_size(conv_qkv_mix->type, head_k_dim),
            nb1_qkv,
            nb1_qkv * n_seq_tokens,
            0);

    ggml_tensor * k_conv = ggml_view_4d(ctx0, conv_qkv_mix, head_k_dim, num_k_heads, n_seq_tokens, n_seqs,
            ggml_row_size(conv_qkv_mix->type, head_k_dim),
            nb1_qkv,
            nb1_qkv * n_seq_tokens,
            head_k_dim * num_k_heads * ggml_element_size(conv_qkv_mix));

    ggml_tensor * v_conv = ggml_view_4d(ctx0, conv_qkv_mix, head_v_dim, num_v_heads, n_seq_tokens, n_seqs,
            ggml_row_size(conv_qkv_mix->type, head_v_dim),
            nb1_qkv,
            nb1_qkv * n_seq_tokens,
            ggml_row_size(conv_qkv_mix->type, 2 * head_k_dim * num_k_heads));

    cb(q_conv, "q_conv", il);
    cb(k_conv, "k_conv", il);
    cb(v_conv, "v_conv", il);


    const float eps_norm = hparams.f_norm_rms_eps;

    q_conv = build_gdn_l2_norm(ctx0, q_conv, eps_norm);
    k_conv = build_gdn_l2_norm(ctx0, k_conv, eps_norm);

    //q_conv = ggml_cont_4d(ctx0, q_conv, head_k_dim, num_k_heads, n_seq_tokens, n_seqs);
    //k_conv = ggml_cont_4d(ctx0, k_conv, head_k_dim, num_k_heads, n_seq_tokens, n_seqs);
    //v_conv = ggml_cont_4d(ctx0, v_conv, head_v_dim, num_v_heads, n_seq_tokens, n_seqs);

    // a layer that lost value heads keeps an explicit value head -> key head map (the surviving heads no longer follow the
    // tiled pattern): pick each kept head's key head here, after the per-key-head L2 norm, so the delta rule sees one
    // key head per value head
    bool keys_per_value = false;
    if (layer_of(il).ssm_key_idx != nullptr) {
        q_conv = qwen35_mix_gather_heads(ctx0, q_conv, layer_of(il).ssm_key_idx);
        k_conv = qwen35_mix_gather_heads(ctx0, k_conv, layer_of(il).ssm_key_idx);
        keys_per_value = true;
    }

    // if head keys and value keys are different, repeat to force tensors into matching shapes
    // note: need explicit repeat only if we are not using the fused GDN.
    if (!keys_per_value && num_k_heads != num_v_heads && (!cparams.fused_gdn_ar || !cparams.fused_gdn_ch)) {
        GGML_ASSERT(num_v_heads % num_k_heads == 0);
        q_conv = ggml_repeat_4d(ctx0, q_conv, head_k_dim, num_v_heads, n_seq_tokens, n_seqs);
        k_conv = ggml_repeat_4d(ctx0, k_conv, head_k_dim, num_v_heads, n_seq_tokens, n_seqs);
    }

    cb(q_conv, "q_conv_predelta", il);
    cb(k_conv, "k_conv_predelta", il);
    cb(v_conv, "v_conv_predelta", il);

    if (head_k_dim != state_dim) {
        q_conv = ggml_pad(ctx0, q_conv, state_dim - head_k_dim, 0, 0, 0);
        k_conv = ggml_pad(ctx0, k_conv, state_dim - head_k_dim, 0, 0, 0);
        q_conv = ggml_scale(ctx0, q_conv, sqrtf(float(state_dim) / head_k_dim));
    }
    if (head_v_dim != state_dim) {
        v_conv = ggml_pad(ctx0, v_conv, state_dim - head_v_dim, 0, 0, 0);
    }

    ggml_tensor * output = build_recurrent_attn(inp, ssm_states_all, q_conv, k_conv, v_conv, gate, beta, state, il);

    if (head_v_dim != state_dim) {
        output = ggml_cont(ctx0, ggml_view_4d(ctx0, output, head_v_dim, num_v_heads, n_seq_tokens, n_seqs,
            output->nb[1], output->nb[2], output->nb[3], 0));
    }

    // z: [head_dim, n_heads, n_tokens, n_seqs] -> [n_heads * n_tokens * n_seqs, head_dim]
    // z is a strided view of the merged qkv_gate output with wqkv_z (upstream layout), contiguous otherwise (graph as before)
    ggml_tensor * z_2d = layer_of(il).wqkv_z
        ? ggml_view_4d(ctx0, z, head_v_dim, num_v_heads, n_seq_tokens, n_seqs,
            ggml_row_size(z->type, head_v_dim), z->nb[1], z->nb[1] * n_seq_tokens, 0)
        : ggml_reshape_4d(ctx0, z, head_v_dim, num_v_heads, n_seq_tokens, n_seqs);

    // Apply gated normalization: self.norm(core_attn_out, z)
    ggml_tensor * attn_out_norm = build_norm_gated(output, layer_of(il).ssm_norm, z_2d, il);

    // Final reshape: [head_dim, n_heads, n_tokens, n_seqs] -> [n_heads * head_dim , n_tokens * n_seqs ]
    ggml_tensor * final_output = ggml_reshape_2d(ctx0, attn_out_norm, head_v_dim * num_v_heads, n_seq_tokens * n_seqs);
    cb(final_output, "final_output", il);

    // Output projection
    cur = build_lora_mm(layer_of(il).ssm_out, final_output, layer_of(il).ssm_out_s);
    cur = loop_lora_add(cur, final_output, LOOPQ_SSM_OUT, il);
    cb(cur, "linear_attn_out", il);

    return cur;
}

ggml_tensor * llama_model_qwen35::graph::build_layer_ffn(ggml_tensor * cur, const int il) {
    // Qwen3.5 does not use MoE FFN
    GGML_ASSERT(layer_of(il).ffn_gate_inp == nullptr);

    ggml_tensor * inp = cur;

    if (loop_cur && loop_cur[LOOPQ_UP].a) {
        // fork (LOOPQ): gate, up + LoRA, SwiGLU, down + LoRA (the stock path keeps build_ffn)
        const auto & l = layer_of(il);
        ggml_tensor * g = build_lora_mm(l.ffn_gate, inp, l.ffn_gate_s);
        ggml_tensor * u = build_lora_mm(l.ffn_up,   inp, l.ffn_up_s);
        u = loop_lora_add(u, inp, LOOPQ_UP, il);
        ggml_tensor * h = ggml_swiglu_split(ctx0, g, u);
        cb(h, "ffn_swiglu", il);
        cur = build_lora_mm(l.ffn_down, h, l.ffn_down_s);
        cur = loop_lora_add(cur, h, LOOPQ_DOWN, il);
        cb(cur, "ffn_out", il);
        return cur;
    }

    cur = qwen35_build_dense_ffn(*this, layer_of(il), inp, il);

    // Run the parallel FFN on the same input as the main FFN.
    if (layer_of(il).ffn_up_par != nullptr) {
        ggml_tensor * par = build_ffn(inp,
            layer_of(il).ffn_up_par, NULL, NULL,
            layer_of(il).ffn_gate_par, NULL, NULL,
            layer_of(il).ffn_down_par, NULL, NULL,
            NULL,
            LLM_FFN_SILU, LLM_FFN_PAR, il);
        cb(par, "ffn_par_out", il);
        cur = ggml_add(ctx0, cur, par);
    }

    cb(cur, "ffn_out", il);

    return cur;
}

// LLM_GRAPH_TYPE_DECODER_MTP draft head for Qwen3.5/3.6 dense series
llama_model_qwen35::graph_mtp::graph_mtp(const llm_graph_params & params)
    : llm_graph_context(params) {
    GGML_ASSERT(hparams.n_layer_nextn > 0 && "QWEN35 MTP requires n_layer_nextn > 0");
    GGML_ASSERT(hparams.n_layer_nextn == 1 && "QWEN35 MTP currently only supports a single MTP block");

    // hparams.n_layer includes both main model layers and MTP layers. The MTP
    // layer is stored immediately after the main layers in model.layers[].
    const int il = hparams.n_layer();
    llama_layer layer = layer_of(il);
    if (weight_remap != nullptr && !weight_remap->empty()) {
        auto rm = [&](ggml_tensor *& t) { t = remap_weight(t); };
        rm(layer.attn_norm);
        rm(layer.attn_post_norm);
        rm(layer.attn_q_norm);
        rm(layer.attn_k_norm);
        rm(layer.wqkv);   rm(layer.wqkv_s);   rm(layer.wqkv_b);
        rm(layer.wq);     rm(layer.wq_s);     rm(layer.wq_b);
        rm(layer.wk);     rm(layer.wk_s);     rm(layer.wk_b);
        rm(layer.wv);     rm(layer.wv_s);     rm(layer.wv_b);
        rm(layer.wo);     rm(layer.wo_s);     rm(layer.wo_b);
        rm(layer.ffn_gate); rm(layer.ffn_gate_s);
        rm(layer.ffn_up);   rm(layer.ffn_up_s);
        rm(layer.ffn_down); rm(layer.ffn_down_s);
        rm(layer.nextn.eh_proj);          rm(layer.nextn.eh_proj_s);
        rm(layer.nextn.enorm);
        rm(layer.nextn.hnorm);
        rm(layer.nextn.embed_tokens);
        rm(layer.nextn.shared_head_norm);
        rm(layer.nextn.shared_head_head); rm(layer.nextn.shared_head_head_s);
    }
    ggml_tensor * output_norm_w = remap_weight(model.output_norm);
    ggml_tensor * output_w      = remap_weight(model.output);
    ggml_tensor * output_s_w    = remap_weight(model.output_s);
    const int64_t n_embd_head = hparams.n_embd_head_v(il);
    const int64_t n_head = hparams.n_head(il);
    const int64_t n_head_kv = hparams.n_head_kv(il);
    GGML_ASSERT(n_embd_head == hparams.n_embd_head_k(il));

    GGML_ASSERT(layer.nextn.eh_proj && "MTP block missing nextn.eh_proj");
    GGML_ASSERT(layer.nextn.enorm   && "MTP block missing nextn.enorm");
    GGML_ASSERT(layer.nextn.hnorm   && "MTP block missing nextn.hnorm");

    // TODO: extract in a common llm_graph_context::build_inp_embd_h()
    auto inp = std::make_unique<llm_graph_input_embd_h>(hparams.n_embd_inp(), hparams.n_embd);

    inp->tokens = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tokens);
    ggml_set_input(inp->tokens);

    inp->embd = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, hparams.n_embd_inp(), n_tokens);
    ggml_set_input(inp->embd);

    // TODO: make static using `ggml_build_forward_select()`
    //       see llm_graph_context::build_inp_embd() for reference
    ggml_tensor * tok_embd;
    ASSERT_EMBD_OR_TOKEN(ubatch);
    if (ubatch.token) {
        ggml_tensor * tok_embd_w = layer.nextn.embed_tokens ? layer.nextn.embed_tokens : model.tok_embd;

        tok_embd = ggml_get_rows(ctx0, tok_embd_w, inp->tokens);
        tok_embd = build_hadamard_inverse(tok_embd_w, tok_embd);
    } else {
        tok_embd = inp->embd;
    }
    cb(tok_embd, "mtp_tok_embd", il);

    inp->h = build_inp_embd_state(inp.get(), hparams.n_embd);

    ggml_tensor * h_embd = inp->h;

    res->add_input(std::move(inp));

    // [#91] a decode without output rows (the MTP catch-up update) only has to store the MTP layer's K/V;
    // its query, attention, FFN and head are never read. On by default; LLAMA_MTP_UPDATE_KV_ONLY=0 builds the full graph.
    // An unmasked nextn-embedding read copies every row even without outputs, so it keeps the full graph.
    static const bool update_kv_only = [] {
        const char * value = getenv("LLAMA_MTP_UPDATE_KV_ONLY");
        return value == nullptr || strcmp(value, "0") != 0;
    }();
    const bool kv_only = update_kv_only && n_outputs == 0 && !cparams.mtp_chain && !cparams.embeddings &&
        (!cparams.embeddings_nextn || cparams.embeddings_nextn_masked);
    if (kv_only) {
        static std::atomic_flag noted = ATOMIC_FLAG_INIT;
        if (!noted.test_and_set()) {
            LLAMA_LOG_INFO("%s: MTP update builds the KV-only graph (LLAMA_MTP_UPDATE_KV_ONLY=0 disables)\n", __func__);
        }
    }

    ggml_tensor * inp_pos = build_inp_pos();
    // flag off: out ids built in the base order (before the attention inputs), so res->inputs is unchanged
    const bool mixed_flag = llama_mtp_mixed_kvonly_enabled();
    ggml_tensor * inp_out_ids = (kv_only || mixed_flag) ? nullptr : qwen35_build_inp_out_ids(*this);

    auto * inp_attn = build_attn_inp_kv();

    // [MTPKVC] LLAMA_MTP_MIXED_KVONLY=1 (opt-in): when deferred catch-up rows lead the output rows in a
    // sequential single-stream MTP batch, compute only K/V + cache store for the catch-up rows and run Q,
    // attention, output projection, FFN and head on the trailing output rows only.
    bool outputs_trailing = false;
    if (n_outputs > 0 && n_outputs < n_tokens && ubatch.output != nullptr) {
        const int64_t n_catchup_chk = n_tokens - n_outputs;
        outputs_trailing = true;
        for (int64_t i = 0; i < n_catchup_chk; ++i) {
            if (ubatch.output[i] != 0) {
                outputs_trailing = false;
                break;
            }
        }
        for (int64_t i = n_catchup_chk; outputs_trailing && i < n_tokens; ++i) {
            if (ubatch.output[i] == 0) {
                outputs_trailing = false;
                break;
            }
        }
    }
    const bool mixed_kvonly = mixed_flag &&
            !kv_only && !cparams.mtp_chain &&
            outputs_trailing &&
            !cparams.embeddings &&
            (!cparams.embeddings_nextn || cparams.embeddings_nextn_masked) &&
            !cparams.training &&
            !cparams.pipeline_parallel &&
            !ubatch.is_ragged() &&
            inp_attn->mctx != nullptr &&
            inp_attn->mctx->get_n_stream_cache() == 1 &&
            inp_attn->self_attn_mask.rows == nullptr &&
            inp_attn->self_attn_mask.raw != nullptr &&
            inp_attn->self_attn_mask.raw->ne[2] == 1 &&
            inp_attn->self_attn_mask.raw->ne[3] == 1 &&
            inp_attn->self_attn_mask.raw->ne[1] == n_tokens &&
            inp_attn->lsa_cell_pos == nullptr &&
            inp_attn->lsa_streams.empty();

    auto note_mixed = [&](int64_t n_catchup_m, int64_t n_out_m) {
        res->mtp_mixed_kvonly  = true;
        res->mtp_mixed_catchup = n_catchup_m;
        res->mtp_mixed_outputs = n_out_m;
        static std::atomic<int> logged_mixed{-1};
        if (!is_reserve && llama_log_once(logged_mixed)) {
            LLAMA_LOG_WARN("[MTPKVC] mixed MTP graph: K/V only for %d catch-up rows, full for %d output rows\n",
                    (int) n_catchup_m, (int) n_out_m);
        }
    };

    if (mixed_flag && !kv_only && !mixed_kvonly) {
        inp_out_ids = qwen35_build_inp_out_ids(*this);
    }

    const float kq_scale = hparams.f_attention_scale == 0.0f
            ? 1.0f / sqrtf(float(n_embd_head)) : hparams.f_attention_scale;

    // chained drafting: rows 1..n-1 take their inputs from the previous row's
    // in-graph argmax/sampled token and hidden state, so one decode drafts all steps.
    // With LLAMA_MTP_BATCH_DRAFT=1, S >= 2 active slots are batched step-major in one graph.
    if (params.cparams.mtp_chain && ubatch.token && (ubatch.n_seqs_unq == 1 || !is_reserve)) {
        const auto * mctx_kv = static_cast<const llama_kv_cache_context *>(mctx);

        // per-step causal masks: row j of the stock kq mask (the mask builder pads
        // masks to exactly n_tokens rows, so plain row views work)
        GGML_ASSERT(inp_attn->self_attn_mask.rows == nullptr && "the MTP chain needs the plain [n_kv, n_tokens] mask");
        ggml_tensor * kq_mask = inp_attn->self_attn_mask.raw;
        GGML_ASSERT(kq_mask != nullptr && kq_mask->ne[3] == 1 && "the MTP chain needs a unified [n_kv, n_tokens] mask");
        const int64_t n_kv = kq_mask->ne[0];

        ggml_tensor * tok_embd_w = layer.nextn.embed_tokens ? layer.nextn.embed_tokens : model.tok_embd;

        ggml_tensor * k_idxs = inp_attn->get_k_idxs();
        ggml_tensor * v_idxs = inp_attn->get_v_idxs();

        // normalize and project the token/hidden inputs into the block input
        // (norm -> eh_proj); rows are independent through this projection
        auto build_proj = [&](ggml_tensor * tok_in, ggml_tensor * h_in) -> ggml_tensor * {
            ggml_tensor * h_norm_b = build_norm(h_in, layer.nextn.hnorm, nullptr, LLM_NORM_RMS, il);
            ggml_tensor * e_norm_b = build_norm(tok_in, layer.nextn.enorm, nullptr, LLM_NORM_RMS, il);

            return build_lora_mm(layer.nextn.eh_proj, ggml_concat(ctx0, e_norm_b, h_norm_b, 0), layer.nextn.eh_proj_s);
        };

        // one MTP block over `width` projected rows starting at batch row `row0`;
        // returns the post-ffn hidden state. The K/V stores are expanded, so a
        // caller that only needs the rows' cache side effects can ignore the result.
        auto build_block = [&](ggml_tensor * cur_in, int64_t row0, int64_t width) -> ggml_tensor * {
            ggml_tensor * cur_b = cur_in;

            ggml_tensor * inpSA_b = cur_b;

            cur_b = build_norm(cur_b, layer.attn_norm, nullptr, LLM_NORM_RMS, il);

            ggml_tensor * Qfull_b = nullptr;
            ggml_tensor * K_b     = nullptr;
            ggml_tensor * V_b     = nullptr;
            qwen35_build_qkv_rows(*this, layer, cur_b, width, Qfull_b, K_b, V_b, il);

            ggml_tensor * Q_b = ggml_view_3d(ctx0, Qfull_b,
                    n_embd_head, n_head, width,
                    ggml_element_size(Qfull_b) * n_embd_head * 2,
                    Qfull_b->nb[1],
                    0);
            Q_b = build_norm(Q_b, layer.attn_q_norm, nullptr, LLM_NORM_RMS, il);

            ggml_tensor * gate_b = ggml_view_3d(ctx0, Qfull_b,
                    n_embd_head, n_head, width,
                    ggml_element_size(Qfull_b) * n_embd_head * 2,
                    Qfull_b->nb[1],
                    ggml_element_size(Qfull_b) * n_embd_head);
            gate_b = ggml_cont_2d(ctx0, gate_b, n_embd_head * n_head, width);

            K_b = build_norm(K_b, layer.attn_k_norm, nullptr, LLM_NORM_RMS, il);

            // M-RoPE positions are section-major: [dim0 x n_tokens, dim1 x n_tokens, ...]
            ggml_tensor * pos_b = ggml_cont(ctx0, ggml_view_2d(ctx0, inp_pos, width, 4,
                    (size_t) n_tokens*inp_pos->nb[0], (size_t) row0*inp_pos->nb[0]));
            pos_b = ggml_reshape_1d(ctx0, pos_b, 4*width);

            // the same rope as the single-row path (build_rope: rope_multi with the M-RoPE sections)
            Q_b = build_rope(Q_b, pos_b, il);
            K_b = build_rope(K_b, pos_b, il);

            // attention below reads the cache through build_attn_mha directly, so it applies the
            // same rotations build_attn(llm_graph_input_attn_kv *) does, in the same order
            if (inp_attn->self_k_rot[il]) {
                Q_b = llama_mul_mat_hadamard(ctx0, Q_b, inp_attn->self_k_rot[il]);
                K_b = llama_mul_mat_hadamard(ctx0, K_b, inp_attn->self_k_rot[il]);
            }

            if (inp_attn->self_v_rot[il]) {
                V_b = llama_mul_mat_hadamard(ctx0, V_b, inp_attn->self_v_rot[il]);
            }

            // Contributed by Hash512 (PR #109)
            // SJ-KVaRN: the same Q/K/V rotation build_attn applies; the FA node gets the cache's descriptor below
            const bool sj       = inp_attn->self_sj_kvarn_desc != nullptr;
            const bool sj_fused = sj && build_attn_sj_kvarn_rot(inp_attn, Q_b, K_b, V_b, il);

            ggml_build_forward_expand(gf, Q_b);
            ggml_build_forward_expand(gf, V_b);
            ggml_build_forward_expand(gf, K_b);

            // store these rows' K/V so later rows attend to them through the cache
            ggml_tensor * k_idx_b = ggml_view_1d(ctx0, k_idxs, width, row0*k_idxs->nb[0]);
            // the V cache is transposed without flash attention, making v_idxs
            // per-head (n_embd_gqa rows per token, contiguous); k_idxs is always
            // per-token. scale the view to the actual per-token stride.
            const int64_t v_stride = v_idxs->ne[0] / n_tokens;
            ggml_tensor * v_idx_b = ggml_view_1d(ctx0, v_idxs, width*v_stride, row0*v_stride*v_idxs->nb[0]);
            ggml_build_forward_expand(gf, mctx_kv->cpy_k(ctx0, K_b, k_idx_b, il));
            ggml_build_forward_expand(gf, mctx_kv->cpy_v(ctx0, V_b, v_idx_b, il));

            ggml_tensor * k_view = mctx_kv->get_k(ctx0, il);
            ggml_tensor * v_view = mctx_kv->get_v(ctx0, il);

            ggml_tensor * mask_b = ggml_view_2d(ctx0, kq_mask, n_kv, width, kq_mask->nb[1], (size_t) row0*kq_mask->nb[1]);

            // SJ-KVaRN: build_attn_mha reads the sealed records and un-rotates the output through this descriptor
            if (sj) {
                build_attn_sj_kvarn_pend(inp_attn, sj_fused, il);
            }

            // TurboQuant/TQ K caches hold WHT-rotated K: Q must be rotated to match
            Q_b = build_attn_turbo_q(Q_b, k_view, mctx_kv);

            cur_b = build_attn_mha(Q_b, k_view, v_view, nullptr, mask_b, nullptr /* kv_rows */, nullptr, nullptr, 0, kq_scale, il);

            cur_b = build_attn_turbo_v_out(cur_b, v_view, il);

            if (inp_attn->self_v_rot[il]) {
                cur_b = llama_mul_mat_hadamard(ctx0, cur_b, inp_attn->self_v_rot[il]);
            }

            cur_b = ggml_mul(ctx0, cur_b, ggml_sigmoid(ctx0, gate_b));
            cur_b = build_lora_mm(layer.wo, cur_b, layer.wo_s);

            cur_b = ggml_add(ctx0, cur_b, inpSA_b);

            ggml_tensor * ffn_res_b = cur_b;
            cur_b = build_norm(cur_b, layer.attn_post_norm, nullptr, LLM_NORM_RMS, il);

            cur_b = qwen35_build_dense_ffn(*this, layer, cur_b, il);

            cur_b = ggml_add(ctx0, cur_b, ffn_res_b);

            return cur_b;
        };

        // leading rows without outputs are deferred catch-up rows carrying real batch
        // inputs; they only contribute their K/V. The chain starts at the first output row.
        int64_t n_catchup = 0;
        while (n_catchup < n_tokens && ubatch.output && ubatch.output[n_catchup] == 0) {
            n_catchup++;
        }
        const int64_t n_chain_rows = n_tokens - n_catchup;
        GGML_ASSERT(n_chain_rows >= 1);

        int64_t n_chain_seqs = 1;
        if (ubatch.n_seqs_unq > 1) {
            GGML_ASSERT(ubatch.seq_id && ubatch.n_seq_id && ubatch.output);
            const llama_seq_id first_seq = ubatch.seq_id[n_catchup][0];
            while (n_catchup + n_chain_seqs < n_tokens &&
                    ubatch.seq_id[n_catchup + n_chain_seqs][0] != first_seq) {
                ++n_chain_seqs;
            }
            GGML_ASSERT(n_chain_seqs >= 1 && n_chain_rows % n_chain_seqs == 0);
        }
        const int64_t n_chain = n_chain_rows / n_chain_seqs;
        GGML_ASSERT(n_chain >= 1);
        if (n_chain_seqs > 1) {
            for (int64_t j = 0; j < n_chain; ++j) {
                for (int64_t s = 0; s < n_chain_seqs; ++s) {
                    const int64_t row = n_catchup + j * n_chain_seqs + s;
                    GGML_ASSERT(ubatch.output[row] != 0 && ubatch.n_seq_id[row] == 1 &&
                            ubatch.seq_id[row][0] == ubatch.seq_id[n_catchup + s][0]);
                }
            }
        }

        // project the whole ubatch in one pass, exactly like the stock path: the
        // host-buffer inputs must reach split ops as full leaf tensors, not views.
        // Slices of the projected result are sched-allocated and safe to split.
        ggml_tensor * proj_all = build_proj(tok_embd, h_embd);

        // [V08-M] LLAMA_MTP_CHAIN_MERGE=1: the catch-up rows and the first chain row run as one causal block (one
        // Q/K/V + store pass instead of two). The block's width changes, so the draft head's numbers can move by
        // rounding; the target still verifies every draft token.
        const bool merge_first = params.cparams.mtp_chain_merge && n_catchup > 0 && n_chain_seqs == 1;
        ggml_tensor * merged_first = nullptr;
        if (merge_first) {
            ggml_tensor * proj_c = ggml_view_2d(ctx0, proj_all, proj_all->ne[0], n_catchup + 1, proj_all->nb[1], 0);
            ggml_tensor * cur_c = build_block(proj_c, 0, n_catchup + 1);
            merged_first = ggml_view_2d(ctx0, cur_c, cur_c->ne[0], 1, cur_c->nb[1], (size_t) n_catchup*cur_c->nb[1]);
            // named after slicing, so the row view does not inherit the block's name
            ggml_set_name(cur_c, "mtp_chain_merged_first");
            static std::atomic<int> logged_merge{-1};
            if (!is_reserve && llama_log_once(logged_merge)) {
                // WARN, not INFO: the common log callback maps library INFO to trace verbosity, so an INFO line never
                // reaches a default server log and the gate's ENGAGED count reads 0 even when the merge runs
                LLAMA_LOG_WARN("%s: MTP chain merge ENGAGED (LLAMA_MTP_CHAIN_MERGE=1): %lld catch-up rows + the first chain "
                               "row in one block (logged once)\n", __func__, (long long) n_catchup);
            }
        } else if (n_catchup > 0) {
            ggml_tensor * proj_c = ggml_view_2d(ctx0, proj_all, proj_all->ne[0], n_catchup, proj_all->nb[1], 0);
            // [MTPKVC] the chained catch-up block already drops attention/wo/FFN (never added to the graph); only the
            // query side would be saved and its K/V store path differs (FP8 scales), so it stays on build_block.
            build_block(proj_c, 0, n_catchup);
        }

        ggml_tensor * proj_cur = ggml_view_2d(ctx0, proj_all, proj_all->ne[0], n_chain_seqs, proj_all->nb[1], (size_t) n_catchup*proj_all->nb[1]);

        ggml_tensor * logits_all = nullptr;
        ggml_tensor * h_all      = nullptr;

        // [#69] sampled chain: each step draws in-graph over its top chain_k candidates against a
        // host-drawn uniform (llama-mtp-chain-sample.h); 0 keeps the argmax chain
        const int32_t chain_k = params.cparams.mtp_chain_top_k;
        ggml_tensor * chain_samp = nullptr;
        ggml_tensor * chain_u    = nullptr;
        if (chain_k > 0) {
            auto inp_s = std::make_unique<llm_graph_input_mtp_chain_samp>(mtp_chain_samp);
            inp_s->samp = ggml_new_tensor_1d(ctx0, GGML_TYPE_F32, LLAMA_MTP_CHAIN_SAMP_N);
            ggml_set_input(inp_s->samp);
            ggml_set_name(inp_s->samp, "mtp_chain_samp");
            inp_s->u = ggml_new_tensor_1d(ctx0, GGML_TYPE_F32, n_chain_rows);
            ggml_set_input(inp_s->u);
            ggml_set_name(inp_s->u, "mtp_chain_u");
            chain_samp = inp_s->samp;
            chain_u    = inp_s->u;
            res->add_input(std::move(inp_s));
        }

        for (int64_t j = 0; j < n_chain; ++j) {
            ggml_tensor * cur_j = j == 0 && merge_first ? merged_first : build_block(proj_cur, n_catchup + j * n_chain_seqs, n_chain_seqs);

            ggml_tensor * head_norm_w2 = layer.nextn.shared_head_norm
                    ? layer.nextn.shared_head_norm
                    : output_norm_w;
            ggml_tensor * h_next_j = build_norm(cur_j, head_norm_w2, nullptr, LLM_NORM_RMS, -1);

            ggml_tensor * head_w2 = layer.nextn.shared_head_head ? layer.nextn.shared_head_head : output_w;
            ggml_tensor * head_s2 = layer.nextn.shared_head_head ? layer.nextn.shared_head_head_s : output_s_w;

            static const int64_t n_sub_env = [] {
                const char * env = getenv("LLAMA_SPEC_CHAIN_SUB");
                return env != nullptr ? atoll(env) : 32768;
            }();

            // [BL7c] a loaded draft vocabulary shortlist replaces the leading-rows cut: logit positions are
            // then map rows, translated back to token ids through draft_vocab_ids
            ggml_tensor * id_map   = nullptr;
            ggml_tensor * logits_j = build_draft_vocab_logits_chain(head_w2, head_s2, h_next_j);
            // an EXL3 head is K-major tiled and needs the suh/svh glue (build_lora_mm): a leading-rows view of it
            // is not its first rows, so it scores the full head as with LLAMA_SPEC_CHAIN_SUB=0
            const bool sub_exl3 = ggml_exl3_bits(head_w2->type) != 0 || ggml_type_is_exl3_nt(head_w2->type);
            if (logits_j != nullptr) {
                id_map = draft_vocab_ids;
            } else if (n_sub_env > 0 && n_sub_env < head_w2->ne[1] &&
                    !(hadamard_rotations && hadamard_rotations->count(head_w2)) && !sub_exl3) {
                ggml_tensor * head_sub = ggml_view_2d(ctx0, head_w2,
                        head_w2->ne[0], n_sub_env, head_w2->nb[1], 0);
                logits_j = ggml_mul_mat(ctx0, head_sub, h_next_j);
                if (head_s2 != nullptr) {
                    logits_j = ggml_mul(ctx0, logits_j, head_s2);
                }
            } else {
                static std::atomic<int> logged_sub_exl3{-1};
                if (sub_exl3 && n_sub_env > 0 && n_sub_env < head_w2->ne[1] && llama_log_once(logged_sub_exl3)) {
                    LLAMA_LOG_INFO("%s: MTP chain: the output head is EXL3, the %lld-row sub-head cut does not apply; "
                                   "the chain scores the full head (logged once)\n", __func__, (long long) n_sub_env);
                }
                logits_j = build_lora_mm(head_w2, h_next_j, head_s2);
            }

            ggml_tensor * id_j  = nullptr;
            ggml_tensor * out_j = nullptr;
            if (n_chain_seqs == 1) {
                if (chain_k > 0) {
                    ggml_tensor * u_j = ggml_view_1d(ctx0, chain_u, 1, (size_t) j*chain_u->nb[0]);
                    out_j = llama_mtp_chain_sample_graph(ctx0, logits_j, chain_k, chain_samp, u_j, id_map, &id_j);
                } else {
                    ggml_tensor * pos_j = ggml_argmax(ctx0, logits_j);
                    ggml_tensor * probs_j = ggml_soft_max(ctx0, logits_j);
                    ggml_tensor * p_j = ggml_get_rows(ctx0,
                            ggml_reshape_2d(ctx0, probs_j, 1, probs_j->ne[0]), pos_j);
                    p_j = ggml_reshape_2d(ctx0, p_j, 1, 1);
                    id_j = id_map == nullptr ? pos_j
                        : ggml_reshape_1d(ctx0, ggml_get_rows(ctx0, ggml_reshape_2d(ctx0, id_map, 1, id_map->ne[0]), pos_j), 1);
                    ggml_tensor * id_f = ggml_cast(ctx0, ggml_reshape_2d(ctx0, id_j, 1, 1), GGML_TYPE_F32);
                    out_j = ggml_concat(ctx0, id_f, p_j, 0);
                }
            } else {
                for (int64_t s = 0; s < n_chain_seqs; ++s) {
                    ggml_tensor * logits_js = ggml_view_2d(ctx0, logits_j, logits_j->ne[0], 1, logits_j->nb[1], (size_t) s * logits_j->nb[1]);
                    ggml_tensor * id_js;
                    ggml_tensor * out_js;
                    if (chain_k > 0) {
                        ggml_tensor * u_js = ggml_view_1d(ctx0, chain_u, 1, (size_t) (j * n_chain_seqs + s) * chain_u->nb[0]);
                        out_js = llama_mtp_chain_sample_graph(ctx0, logits_js, chain_k, chain_samp, u_js, id_map, &id_js);
                    } else {
                        ggml_tensor * pos_js = ggml_argmax(ctx0, logits_js);
                        ggml_tensor * probs_js = ggml_soft_max(ctx0, logits_js);
                        ggml_tensor * p_js = ggml_get_rows(ctx0,
                                ggml_reshape_2d(ctx0, probs_js, 1, probs_js->ne[0]), pos_js);
                        p_js = ggml_reshape_2d(ctx0, p_js, 1, 1);
                        id_js = id_map == nullptr ? pos_js
                            : ggml_reshape_1d(ctx0, ggml_get_rows(ctx0, ggml_reshape_2d(ctx0, id_map, 1, id_map->ne[0]), pos_js), 1);
                        ggml_tensor * id_f = ggml_cast(ctx0, ggml_reshape_2d(ctx0, id_js, 1, 1), GGML_TYPE_F32);
                        out_js = ggml_concat(ctx0, id_f, p_js, 0);
                    }
                    id_j  = id_j  == nullptr ? id_js  : ggml_concat(ctx0, id_j,  id_js,  0);
                    out_j = out_j == nullptr ? out_js : ggml_concat(ctx0, out_j, out_js, 1);
                }
            }

            logits_all = logits_all == nullptr ? out_j : ggml_concat(ctx0, logits_all, out_j, 1);
            h_all      = h_all      == nullptr ? h_next_j : ggml_concat(ctx0, h_all, h_next_j, 1);

            if (j + 1 < n_chain) {
                ggml_tensor * tok_j = ggml_get_rows(ctx0, tok_embd_w, id_j);
                tok_j = build_hadamard_inverse(tok_embd_w, tok_j);
                proj_cur = build_proj(tok_j, h_next_j);
            }
        }

        cb(h_all, "h_nextn", -1);
        res->t_h_nextn = h_all;
        ggml_build_forward_expand(gf, h_all);

        if (inp_out_ids) {
            ggml_build_forward_expand(gf, ggml_view_1d(ctx0, inp_out_ids, inp_out_ids->ne[0], 0));
        }

        cb(logits_all, "result_output", -1);
        res->t_logits = logits_all;
        ggml_build_forward_expand(gf, logits_all);

        return;
    }

    ggml_tensor * h_norm = build_norm(h_embd, layer.nextn.hnorm, nullptr, LLM_NORM_RMS, il);
    cb(h_norm, "mtp_hnorm", il);

    ggml_tensor * e_norm = build_norm(tok_embd, layer.nextn.enorm, nullptr, LLM_NORM_RMS, il);
    cb(e_norm, "mtp_enorm", il);

    ggml_tensor * concat = ggml_concat(ctx0, e_norm, h_norm, /*dim=*/ 0);
    cb(concat, "mtp_concat", il);

    ggml_tensor * cur = build_lora_mm(layer.nextn.eh_proj, concat, layer.nextn.eh_proj_s);
    cb(cur, "mtp_eh_proj", il);

    ggml_tensor * inpSA = cur;

    cur = build_norm(cur, layer.attn_norm, nullptr, LLM_NORM_RMS, il);
    cb(cur, "mtp_attn_norm", il);

    ggml_tensor * gate = nullptr;
    if (mixed_kvonly) {
        const int64_t n_catchup = n_tokens - n_outputs;
        ggml_tensor * cur_out = ggml_view_2d(ctx0, cur, cur->ne[0], n_outputs,
                cur->nb[1], (size_t) n_catchup * cur->nb[1]);
        inpSA = ggml_view_2d(ctx0, inpSA, inpSA->ne[0], n_outputs,
                inpSA->nb[1], (size_t) n_catchup * inpSA->nb[1]);

        ggml_tensor * Qcur_full = nullptr;
        ggml_tensor * Kcur      = nullptr;
        ggml_tensor * Vcur      = nullptr;
        if (layer.wqkv != nullptr) {
            auto [Qall, Kall, Vall] = build_qkv(layer, cur,
                    n_embd_head * 2, n_head,
                    n_embd_head,     n_head_kv,
                    n_embd_head,     n_head_kv,
                    il, false);
            Qcur_full = ggml_view_2d(ctx0, Qall, Qall->ne[0], n_outputs,
                    Qall->nb[1], (size_t) n_catchup * Qall->nb[1]);
            Kcur = Kall;
            Vcur = Vall;
        } else {
            Kcur = build_lora_mm(layer.wk, cur, layer.wk_s);
            if (layer.wk_b) {
                Kcur = ggml_add(ctx0, Kcur, layer.wk_b);
            }
            Vcur = build_lora_mm(layer.wv, cur, layer.wv_s);
            if (layer.wv_b) {
                Vcur = ggml_add(ctx0, Vcur, layer.wv_b);
            }
        }

        Kcur = ggml_reshape_3d(ctx0, Kcur, n_embd_head, n_head_kv, n_tokens);
        Kcur = build_norm(Kcur, layer.attn_k_norm, nullptr, LLM_NORM_RMS, il);
        cb(Kcur, "mtp_Kcur_normed", il);

        Vcur = ggml_reshape_3d(ctx0, Vcur, n_embd_head, n_head_kv, n_tokens);
        cb(Vcur, "mtp_Vcur", il);

        Kcur = build_rope(Kcur, inp_pos, il);

        // store K/V for all n_tokens rows (catch-up + output) before output rows attend
        build_attn_store(inp_attn, Kcur, Vcur, il);

        if (Qcur_full == nullptr) {
            Qcur_full = build_lora_mm(layer.wq, cur_out, layer.wq_s);
            if (layer.wq_b) {
                Qcur_full = ggml_add(ctx0, Qcur_full, layer.wq_b);
            }
        }
        cb(Qcur_full, "mtp_Qcur_full", il);

        ggml_tensor * Qcur = ggml_view_3d(ctx0, Qcur_full,
                n_embd_head, n_head, n_outputs,
                ggml_element_size(Qcur_full) * n_embd_head * 2,
                Qcur_full->nb[1],
                0);
        Qcur = build_norm(Qcur, layer.attn_q_norm, nullptr, LLM_NORM_RMS, il);
        cb(Qcur, "mtp_Qcur_normed", il);

        gate = ggml_view_3d(ctx0, Qcur_full,
                n_embd_head, n_head, n_outputs,
                ggml_element_size(Qcur_full) * n_embd_head * 2,
                Qcur_full->nb[1],
                ggml_element_size(Qcur_full) * n_embd_head);
        gate = ggml_cont_2d(ctx0, gate, n_embd_head * n_head, n_outputs);
        cb(gate, "mtp_gate", il);

        const int64_t n_pos = hparams.n_pos_per_embd();
        ggml_tensor * pos_out = n_pos == 1
                ? ggml_view_1d(ctx0, inp_pos, n_outputs, (size_t) n_catchup * inp_pos->nb[0])
                : ggml_reshape_1d(ctx0, ggml_cont(ctx0, ggml_view_2d(ctx0, inp_pos, n_outputs, n_pos,
                        (size_t) n_tokens * inp_pos->nb[0], (size_t) n_catchup * inp_pos->nb[0])), n_pos * n_outputs);
        Qcur = build_rope(Qcur, pos_out, il);

        ggml_tensor * kq_mask = inp_attn->self_attn_mask.raw;
        ggml_tensor * mask_out = ggml_view_2d(ctx0, kq_mask, kq_mask->ne[0], n_outputs,
                kq_mask->nb[1], (size_t) n_catchup * kq_mask->nb[1]);

        cur = build_attn_read(inp_attn, Qcur, mask_out, kq_scale, il);
        cb(cur, "mtp_attn_pregate", il);
        note_mixed(n_catchup, n_outputs);
    } else {
        auto [Qcur_full, Kcur, Vcur] = build_qkv(layer, cur,
                n_embd_head * 2, n_head,
                n_embd_head,     n_head_kv,
                n_embd_head,     n_head_kv,
                il, false);
        cb(Qcur_full, "mtp_Qcur_full", il);

        ggml_tensor * Qcur = ggml_view_3d(ctx0, Qcur_full,
                n_embd_head, n_head, n_tokens,
                ggml_element_size(Qcur_full) * n_embd_head * 2,
                ggml_element_size(Qcur_full) * n_embd_head * 2 * n_head,
                0);
        Qcur = build_norm(Qcur, layer.attn_q_norm, nullptr, LLM_NORM_RMS, il);
        cb(Qcur, "mtp_Qcur_normed", il);

        gate = ggml_view_3d(ctx0, Qcur_full,
                n_embd_head, n_head, n_tokens,
                ggml_element_size(Qcur_full) * n_embd_head * 2,
                ggml_element_size(Qcur_full) * n_embd_head * 2 * n_head,
                ggml_element_size(Qcur_full) * n_embd_head);
        gate = ggml_cont_2d(ctx0, gate, n_embd_head * n_head, n_tokens);
        cb(gate, "mtp_gate", il);

        Kcur = ggml_reshape_3d(ctx0, Kcur, n_embd_head, n_head_kv, n_tokens);
        Kcur = build_norm(Kcur, layer.attn_k_norm, nullptr, LLM_NORM_RMS, il);
        cb(Kcur, "mtp_Kcur_normed", il);

        Vcur = ggml_reshape_3d(ctx0, Vcur, n_embd_head, n_head_kv, n_tokens);
        cb(Vcur, "mtp_Vcur", il);

        Qcur = build_rope(Qcur, inp_pos, il);
        Kcur = build_rope(Kcur, inp_pos, il);

        if (kv_only) {
            // the Q/gate nodes built above are not expanded, so they drop out of the graph
            build_attn_store(inp_attn, Kcur, Vcur, il);
            return;
        }

        cur = build_attn(inp_attn,
                nullptr, nullptr, nullptr,
                Qcur, Kcur, Vcur, nullptr, nullptr, nullptr, kq_scale, il);
        cb(cur, "mtp_attn_pregate", il);
    }

    cur = ggml_mul(ctx0, cur, ggml_sigmoid(ctx0, gate));
    cur = build_lora_mm(layer.wo, cur, layer.wo_s);
    cb(cur, "mtp_attn_out", il);

    cur = ggml_add(ctx0, cur, inpSA);
    cb(cur, "mtp_attn_residual", il);

    ggml_tensor * ffn_residual = cur;
    cur = build_norm(cur, layer.attn_post_norm, nullptr, LLM_NORM_RMS, il);
    cb(cur, "mtp_attn_post_norm", il);

    cur = qwen35_build_dense_ffn(*this, layer, cur, il);
    cb(cur, "mtp_ffn_out", il);

    cur = ggml_add(ctx0, cur, ffn_residual);
    cb(cur, "mtp_post_ffn", il);

    ggml_tensor * head_norm_w = layer.nextn.shared_head_norm
            ? layer.nextn.shared_head_norm
            : output_norm_w;
    GGML_ASSERT(head_norm_w && "QWEN35 MTP: missing both nextn.shared_head_norm and output_norm");
    cur = build_norm(cur, head_norm_w, nullptr, LLM_NORM_RMS, -1);

    cb(cur, "h_nextn", -1);
    res->t_h_nextn = cur;

    if (inp_out_ids) {
        cur = ggml_get_rows(ctx0, cur, inp_out_ids);
    }
    // fork: Masked MTP carries must select the draft rows, not preceding catch-up rows.
    if (cparams.embeddings_nextn_masked) {
        res->t_h_nextn = cur;
    }
    cb(cur, "mtp_shared_head_norm", -1);

    ggml_tensor * head_w = layer.nextn.shared_head_head ? layer.nextn.shared_head_head : output_w;
    ggml_tensor * head_s = layer.nextn.shared_head_head ? layer.nextn.shared_head_head_s : output_s_w;
    if (!head_w && model.output_tier[0] != nullptr) {
        ggml_tensor * tiers[3] = {
            remap_weight(model.output_tier[0]),
            remap_weight(model.output_tier[1]),
            remap_weight(model.output_tier[2]),
        };
        ggml_tensor * tmap = remap_weight(model.output_tier_map);
        const int n_tiers = tiers[2] ? 3 : tiers[1] ? 2 : 1;
        ggml_tensor * logits = build_draft_vocab_logits(tiers[0], nullptr, cur);
        cur = logits ? logits : llama_head_tiers_logits(ctx0, tiers, n_tiers, tmap, cur);
    } else {
        GGML_ASSERT(head_w && "QWEN35 MTP: missing LM head (nextn.shared_head_head or model.output)");
        // draft-only vocabulary shortlist (when the context carries a map): score only the
        // shortlisted head rows; the backend sampler maps its picks back to token ids
        ggml_tensor * logits = build_draft_vocab_logits(head_w, head_s, cur);
        cur = logits ? logits : build_lora_mm(head_w, cur, head_s);
    }
    cb(cur, "result_output", -1);

    res->t_logits = cur;
}

void llama_model_qwen35::load_arch_data_post() {
    if (output_tier_map == nullptr || output_tier_map->buffer == nullptr) return;
    int64_t n_rows = 0;
    for (const ggml_tensor * t : output_tier) n_rows += t ? t->ne[1] : 0;
    std::vector<int32_t> m(ggml_nelements(output_tier_map));
    ggml_backend_tensor_get(output_tier_map, m.data(), 0, m.size() * sizeof(int32_t));
    for (size_t i = 0; i < m.size(); ++i) {
        if (m[i] < 0 || m[i] >= n_rows) {
            throw std::runtime_error("qwen35: output_tier_map[" + std::to_string(i) + "] = " + std::to_string(m[i]) +
                    " is outside the " + std::to_string(n_rows) + " tier rows");
        }
    }
}
