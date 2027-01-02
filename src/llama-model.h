#pragma once

#include "llama.h"
#include "llama-arch.h"
#include "llama-graph.h"
#include "llama-hparams.h"
#include "llama-memory.h"
#include "llama-vocab.h"
#include "llama-d1.h"
#include "llama-hilo.h"

#include "ggml-cpp.h"
#include <map>
#include <atomic>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

struct llama_cparams;
struct llama_ubatch;
struct llama_ple_cache;
struct llama_ple_warm;
struct llama_model_loader;
struct llama_model;
struct llama_ink_host_buffer;
struct ggml_moe_cache_tensor_desc;

// available models
enum llm_type {
    LLM_TYPE_UNKNOWN,
    LLM_TYPE_14M,
    LLM_TYPE_17M,
    LLM_TYPE_22M,
    LLM_TYPE_33M,
    LLM_TYPE_47M,
    LLM_TYPE_60M,
    LLM_TYPE_70M,
    LLM_TYPE_80M,
    LLM_TYPE_109M,
    LLM_TYPE_137M,
    LLM_TYPE_140M,
    LLM_TYPE_149M,
    LLM_TYPE_160M,
    LLM_TYPE_190M,
    LLM_TYPE_220M,
    LLM_TYPE_230M,
    LLM_TYPE_250M,
    LLM_TYPE_256M,
    LLM_TYPE_270M,
    LLM_TYPE_335M,
    LLM_TYPE_350M,
    LLM_TYPE_360M,
    LLM_TYPE_395M,
    LLM_TYPE_410M,
    LLM_TYPE_450M,
    LLM_TYPE_475M,
    LLM_TYPE_558M,
    LLM_TYPE_700M,
    LLM_TYPE_770M,
    LLM_TYPE_780M,
    LLM_TYPE_950M,
    LLM_TYPE_0_3B,
    LLM_TYPE_0_5B,
    LLM_TYPE_0_6B,
    LLM_TYPE_0_8B,
    LLM_TYPE_1B,
    LLM_TYPE_1_2B,
    LLM_TYPE_1_3B,
    LLM_TYPE_1_4B,
    LLM_TYPE_1_5B,
    LLM_TYPE_1_6B,
    LLM_TYPE_1_7B,
    LLM_TYPE_1_8B,
    LLM_TYPE_2B,
    LLM_TYPE_2_6B,
    LLM_TYPE_2_8B,
    LLM_TYPE_2_9B,
    LLM_TYPE_3B,
    LLM_TYPE_4B,
    LLM_TYPE_6B,
    LLM_TYPE_6_9B,
    LLM_TYPE_7B,
    LLM_TYPE_8B,
    LLM_TYPE_9B,
    LLM_TYPE_10B,
    LLM_TYPE_11B,
    LLM_TYPE_12B,
    LLM_TYPE_13B,
    LLM_TYPE_14B,
    LLM_TYPE_15B,
    LLM_TYPE_16B,
    LLM_TYPE_20B,
    LLM_TYPE_26B,
    LLM_TYPE_27B,
    LLM_TYPE_30B,
    LLM_TYPE_31B,
    LLM_TYPE_32B,
    LLM_TYPE_34B,
    LLM_TYPE_35B,
    LLM_TYPE_36B,
    LLM_TYPE_40B,
    LLM_TYPE_65B,
    LLM_TYPE_70B,
    LLM_TYPE_120B,
    LLM_TYPE_142B,
    LLM_TYPE_236B,
    LLM_TYPE_290B,
    LLM_TYPE_314B,
    LLM_TYPE_405B,
    LLM_TYPE_456B,
    LLM_TYPE_671B,
    LLM_TYPE_SMALL,
    LLM_TYPE_MEDIUM,
    LLM_TYPE_LARGE,
    LLM_TYPE_XL,
    LLM_TYPE_A1_7B,
    LLM_TYPE_A2_7B,
    LLM_TYPE_8x7B,
    LLM_TYPE_8x22B,
    LLM_TYPE_16x12B,
    LLM_TYPE_16x3_8B,
    LLM_TYPE_10B_128x3_66B,
    LLM_TYPE_57B_A14B,
    LLM_TYPE_816B_A42B,
    LLM_TYPE_78B_A3_5B,  // Bienenelfe1
    LLM_TYPE_17B_16E, // llama4 Scout
    LLM_TYPE_17B_128E, // llama4 Maverick
    LLM_TYPE_A13B,
    LLM_TYPE_1B_A400M, // Granite3 MoE
    LLM_TYPE_3B_A800M, // Granite3 MoE
    LLM_TYPE_7B_A1B,
    LLM_TYPE_8B_A1B, // lfm2moe
    LLM_TYPE_7_9B_A1_3B, // Ling-3.0-tiny
    LLM_TYPE_12B_A2_5B,
    LLM_TYPE_16B_A1B,
    LLM_TYPE_21B_A3B, // Ernie MoE small
    LLM_TYPE_24B_A2B, // lfm2moe
    LLM_TYPE_26B_A4B, // Gemma4
    LLM_TYPE_29B_A4B, // Raon-1 mini
    LLM_TYPE_30B_A3B,
    LLM_TYPE_118B_A8B,
    LLM_TYPE_31B_A3_5B,
    LLM_TYPE_32B_A9B, // Granite4 Hybrid
    LLM_TYPE_35B_A3B, // Qwen3.5
    LLM_TYPE_48B_A3B, // Kimi Linear
    LLM_TYPE_75B_A9B, // Nemotron 3 Puzzle
    LLM_TYPE_80B_A3B, // Qwen3 Next
    LLM_TYPE_A3B,     // Qwen3.8 Flash Next
    LLM_TYPE_100B_A6B,
    LLM_TYPE_102B_A12B, // Solar-Open
    LLM_TYPE_106B_A12B, // GLM-4.5-Air
    LLM_TYPE_120B_A12B, // Nemotron 3 Super
    LLM_TYPE_122B_A10B, // Qwen3.5
    LLM_TYPE_124B_A5_1B, // Ling-3.0-flash
    LLM_TYPE_196B_A11B, // Step3.5-Flash
    LLM_TYPE_230B_A10B, // Minimax M2
    LLM_TYPE_428B_A23B, // Minimax M3
    LLM_TYPE_235B_A22B,
    LLM_TYPE_288B_A19B, // dots3-note
    LLM_TYPE_300B_A47B, // Ernie MoE big
    LLM_TYPE_310B_A15B, // /MiMo-V2-Flash
    LLM_TYPE_355B_A32B, // GLM-4.5
    LLM_TYPE_397B_A17B, // Qwen3.5
    LLM_TYPE_685B_A37B, // DeepSeek V3.2
    LLM_TYPE_744B_A40B, // GLM-5
    LLM_TYPE_2_8T_A50B, // Kimi-K3
    LLM_TYPE_320B_A18B, // GLM-5.3-Flash
    LLM_TYPE_E2B,
    LLM_TYPE_E4B,
};

std::string llama_rope_scaling_type_name(llama_rope_scaling_type rope_scaling_type);
std::string llama_rope_section_order_name(llama_rope_section_order rope_section_order);

// Map a GGUF activation-name string to llm_ffn_op_type. Returns `fallback` if
// the string is empty or not recognized.
llm_ffn_op_type llm_ffn_op_type_from_string(const std::string & name, llm_ffn_op_type fallback);

struct llama_layer_posnet {
    // resnet
    struct ggml_tensor * norm1   = nullptr;
    struct ggml_tensor * norm1_b = nullptr;

    struct ggml_tensor * conv1   = nullptr;
    struct ggml_tensor * conv1_b = nullptr;

    struct ggml_tensor * norm2   = nullptr;
    struct ggml_tensor * norm2_b = nullptr;

    struct ggml_tensor * conv2   = nullptr;
    struct ggml_tensor * conv2_b = nullptr;

    // attention
    struct ggml_tensor * attn_norm   = nullptr;
    struct ggml_tensor * attn_norm_b = nullptr;

    struct ggml_tensor * attn_q   = nullptr;
    struct ggml_tensor * attn_q_b = nullptr;

    struct ggml_tensor * attn_k   = nullptr;
    struct ggml_tensor * attn_k_b = nullptr;

    struct ggml_tensor * attn_v   = nullptr;
    struct ggml_tensor * attn_v_b = nullptr;

    struct ggml_tensor * attn_o   = nullptr;
    struct ggml_tensor * attn_o_b = nullptr;

    // normalize
    struct ggml_tensor * norm   = nullptr;
    struct ggml_tensor * norm_b = nullptr;
};

struct llama_layer_convnext {
    struct ggml_tensor * dw   = nullptr;
    struct ggml_tensor * dw_b = nullptr;

    struct ggml_tensor * norm   = nullptr;
    struct ggml_tensor * norm_b = nullptr;

    struct ggml_tensor * pw1   = nullptr;
    struct ggml_tensor * pw1_b = nullptr;

    struct ggml_tensor * pw2   = nullptr;
    struct ggml_tensor * pw2_b = nullptr;

    struct ggml_tensor * gamma = nullptr;
};

struct llama_layer_shortconv {
    struct ggml_tensor * in_proj  = nullptr;
    struct ggml_tensor * conv     = nullptr;
    struct ggml_tensor * out_proj = nullptr;
};

struct llama_layer_zaya1 {
    struct ggml_tensor * cca_conv_grp   = nullptr;
    struct ggml_tensor * cca_conv_grp_b = nullptr;
    struct ggml_tensor * cca_temp       = nullptr;

    struct ggml_tensor * attn_res_hs = nullptr;
    struct ggml_tensor * ffn_res_hs  = nullptr;

    struct ggml_tensor * router_eda     = nullptr;
    struct ggml_tensor * router_norm    = nullptr;
    struct ggml_tensor * router_fc1     = nullptr;
    struct ggml_tensor * router_fc1_b   = nullptr;
    struct ggml_tensor * router_fc2     = nullptr;
    struct ggml_tensor * router_fc2_b   = nullptr;
    struct ggml_tensor * router_out     = nullptr;
};

struct llama_layer_nextn {
    struct ggml_tensor * eh_proj               = nullptr;
    struct ggml_tensor * eh_proj_in_s          = nullptr;
    struct ggml_tensor * eh_proj_s             = nullptr;
    struct ggml_tensor * eh_proj_embd          = nullptr;
    struct ggml_tensor * eh_proj_hidden        = nullptr;
    struct ggml_tensor * embed_tokens          = nullptr;
    struct ggml_tensor * enorm                 = nullptr;
    struct ggml_tensor * hnorm                 = nullptr;
    struct ggml_tensor * shared_head_head      = nullptr;
    struct ggml_tensor * shared_head_head_in_s = nullptr;
    struct ggml_tensor * shared_head_head_s    = nullptr;
    struct ggml_tensor * shared_head_norm      = nullptr;

    // qwen4exp: the MTP head's own final hyper-connection mixer, which stands in for both
    // the stream collapse and the output norm (the trunk has no separate output_norm either)
    struct ggml_tensor * hc_head_norm          = nullptr;
    struct ggml_tensor * hc_head_down          = nullptr;
    struct ggml_tensor * hc_head_up            = nullptr;
};

struct llama_layer_switch_lora {
    struct ggml_tensor * a_q    = nullptr;
    struct ggml_tensor * b_q    = nullptr;
    struct ggml_tensor * a_k    = nullptr;
    struct ggml_tensor * b_k    = nullptr;
    struct ggml_tensor * a_v    = nullptr;
    struct ggml_tensor * b_v    = nullptr;
    struct ggml_tensor * a_o    = nullptr;
    struct ggml_tensor * b_o    = nullptr;

    struct ggml_tensor * a_gate = nullptr;
    struct ggml_tensor * b_gate = nullptr;
    struct ggml_tensor * a_up   = nullptr;
    struct ggml_tensor * b_up   = nullptr;
    struct ggml_tensor * a_down = nullptr;
    struct ggml_tensor * b_down = nullptr;
};

struct llama_layer {
    // normalization
    struct ggml_tensor * attn_norm       = nullptr;
    struct ggml_tensor * attn_norm_b     = nullptr;
    struct ggml_tensor * attn_norm_2     = nullptr;
    struct ggml_tensor * attn_norm_2_b   = nullptr;
    struct ggml_tensor * attn_q_norm     = nullptr;
    struct ggml_tensor * attn_q_norm_b   = nullptr;
    struct ggml_tensor * attn_k_norm     = nullptr;
    struct ggml_tensor * attn_k_norm_b   = nullptr;
    struct ggml_tensor * attn_out_norm   = nullptr;
    struct ggml_tensor * attn_out_norm_b = nullptr;
    struct ggml_tensor * attn_q_a_norm   = nullptr;
    struct ggml_tensor * attn_kv_a_norm  = nullptr;
    struct ggml_tensor * attn_sub_norm   = nullptr;
    struct ggml_tensor * attn_post_norm  = nullptr;
    struct ggml_tensor * ffn_sub_norm    = nullptr;
    struct ggml_tensor * attn_norm_cross = nullptr;
    struct ggml_tensor * attn_q_norm_cross = nullptr;
    struct ggml_tensor * attn_k_norm_cross = nullptr;
    struct ggml_tensor * attn_norm_enc   = nullptr;
    struct ggml_tensor * ssm_norm        = nullptr;
    struct ggml_tensor * ssm_dt_norm     = nullptr;
    struct ggml_tensor * ssm_b_norm      = nullptr;
    struct ggml_tensor * ssm_c_norm      = nullptr;

    // attention
    struct ggml_tensor * wq        = nullptr;
    struct ggml_tensor * wk        = nullptr;
    struct ggml_tensor * wv        = nullptr;
    struct ggml_tensor * k_cache_s = nullptr;
    struct ggml_tensor * v_cache_s = nullptr;
    struct ggml_tensor * wo        = nullptr;
    struct ggml_tensor * wqkv      = nullptr;
    struct ggml_tensor * wg        = nullptr;
    struct ggml_tensor * wq_a      = nullptr;
    struct ggml_tensor * wq_b      = nullptr;
    struct ggml_tensor * wkv_a_mqa = nullptr;
    struct ggml_tensor * wkv_b     = nullptr;
    struct ggml_tensor * wkv       = nullptr;
    struct ggml_tensor * wk_b      = nullptr;
    struct ggml_tensor * wv_b      = nullptr;
    struct ggml_tensor * wqkv_b    = nullptr;
    struct ggml_tensor * wo_a      = nullptr;
    struct ggml_tensor * wo_b      = nullptr;
    // DFlash: separate Q/K/V/O bias tensors
    struct ggml_tensor * bq   = nullptr;
    struct ggml_tensor * bk   = nullptr;
    struct ggml_tensor * bv   = nullptr;
    struct ggml_tensor * bo   = nullptr;
    struct ggml_tensor * wq_cross  = nullptr;
    struct ggml_tensor * wk_cross  = nullptr;
    struct ggml_tensor * wv_cross  = nullptr;
    struct ggml_tensor * wo_cross  = nullptr;
    struct ggml_tensor * wq_enc    = nullptr;
    struct ggml_tensor * wk_enc    = nullptr;
    struct ggml_tensor * wv_enc    = nullptr;
    struct ggml_tensor * wo_enc    = nullptr;
    struct ggml_tensor * wqkv_gate = nullptr;
    struct ggml_tensor * wqkv_gate_b = nullptr;
    // K2 Horizon MoVA
    struct ggml_tensor * attn_v_gate   = nullptr;
    struct ggml_tensor * attn_v_gate_b = nullptr;
    struct ggml_tensor * attn_v_exps   = nullptr;

    // relative position bias
    struct ggml_tensor * attn_rel_b       = nullptr;
    struct ggml_tensor * attn_rel_b_enc   = nullptr;
    struct ggml_tensor * attn_rel_b_cross = nullptr;

    // normalization
    struct ggml_tensor * ffn_norm         = nullptr;
    struct ggml_tensor * ffn_norm_b       = nullptr;
    struct ggml_tensor * ffn_post_norm    = nullptr;
    struct ggml_tensor * ffn_post_norm_1  = nullptr; // gemma4
    struct ggml_tensor * ffn_post_norm_2  = nullptr; // gemma4
    struct ggml_tensor * ffn_pre_norm_2   = nullptr; // gemma4
    struct ggml_tensor * ffn_norm_ada_down = nullptr; // voxtral realtime
    struct ggml_tensor * ffn_norm_ada_up   = nullptr; // voxtral realtime
    struct ggml_tensor * layer_out_norm   = nullptr;
    struct ggml_tensor * layer_out_norm_b = nullptr;
    struct ggml_tensor * ffn_norm_exps    = nullptr;
    struct ggml_tensor * ffn_norm_enc     = nullptr;

    // ff
    struct ggml_tensor * ffn_gate     = nullptr; // w1
    struct ggml_tensor * ffn_down     = nullptr; // w2
    struct ggml_tensor * ffn_up       = nullptr; // w3

    struct ggml_tensor * ffn_gate_par = nullptr;
    struct ggml_tensor * ffn_down_par = nullptr;
    struct ggml_tensor * ffn_up_par   = nullptr;
    struct ggml_tensor * ffn_gate_enc = nullptr;
    struct ggml_tensor * ffn_down_enc = nullptr;
    struct ggml_tensor * ffn_up_enc   = nullptr;

    // ff MoE
    struct ggml_tensor * ffn_gate_inp      = nullptr;
    struct ggml_tensor * ffn_gate_inp_s    = nullptr; // gemma4
    struct ggml_tensor * ffn_gate_exps     = nullptr;
    struct ggml_tensor * ffn_down_exps     = nullptr;
    struct ggml_tensor * ffn_up_exps       = nullptr;
    struct ggml_tensor * ffn_gate_up_exps  = nullptr;
    // hot experts kept in their own always-resident bank (qwen4exp; optional)
    struct ggml_tensor * ffn_gate_exps_hot = nullptr;
    struct ggml_tensor * ffn_up_exps_hot   = nullptr;
    struct ggml_tensor * ffn_down_exps_hot = nullptr;
    struct ggml_tensor * ffn_exps_hot_map  = nullptr;
    struct ggml_tensor * ffn_exps_cold_map = nullptr;
    // [B2] static 2-bucket fixed-stride hot/cold expert split (disjoint E_hot + E_cold == E)
    struct ggml_tensor * ffn_gate_exps_cold       = nullptr;
    struct ggml_tensor * ffn_up_exps_cold         = nullptr;
    struct ggml_tensor * ffn_down_exps_cold       = nullptr;
    struct ggml_tensor * ffn_gate_up_exps_hot     = nullptr;
    struct ggml_tensor * ffn_gate_up_exps_cold    = nullptr;
    struct ggml_tensor * ffn_exps_perm            = nullptr; // I16 [n_expert] from GGUF
    struct ggml_tensor * ffn_exps_bucket_hot_map  = nullptr; // derived F32 [n_expert + 1]: hot slot or -1 (sentinel [n_expert] = -1)
    struct ggml_tensor * ffn_exps_bucket_cold_map = nullptr; // derived F32 [n_expert + 1]: cold slot or -1 (sentinel [n_expert] = -1)
    // [N-BUCKET] Generalization up to 8 buckets (3-bit bucket + 13-bit slot in I16 [n_expert]); legacy _hot/_cold keep legacy_b2=true.
    int                  ffn_exps_n_buckets          = 0;
    bool                 ffn_exps_legacy_b2          = false;
    struct ggml_tensor * ffn_gate_exps_bk[8]         = {};
    struct ggml_tensor * ffn_up_exps_bk[8]           = {};
    struct ggml_tensor * ffn_down_exps_bk[8]         = {};
    struct ggml_tensor * ffn_gate_up_exps_bk[8]      = {};
    struct ggml_tensor * ffn_exps_perm_up            = nullptr; // optional independent up/gate perm I16 [n_expert]
    struct ggml_tensor * ffn_exps_perm_down          = nullptr; // optional independent down perm I16 [n_expert]
    struct ggml_tensor * ffn_exps_bucket_map_bk[8]   = {};      // derived F32 [n_expert + 1]
    struct ggml_tensor * ffn_exps_bucket_map_up_bk[8]= {};      // optional derived F32 [n_expert + 1] for independent up perm
    bool has_moe_bucket_split() const { return ffn_exps_perm != nullptr || ffn_exps_perm_down != nullptr; }
    int  bucket_count() const {
        if (ffn_exps_n_buckets >= 2) return ffn_exps_n_buckets;
        return has_moe_bucket_split() ? 2 : 0;
    }
    struct ggml_tensor * bucket_gate(int b) const {
        if (b < 0 || b >= 8) return nullptr;
        if (ffn_exps_n_buckets >= 2 && ffn_down_exps_bk[0] != nullptr) return ffn_gate_exps_bk[b];
        return b == 0 ? ffn_gate_exps_hot : (b == 1 ? ffn_gate_exps_cold : nullptr);
    }
    struct ggml_tensor * bucket_up(int b) const {
        if (b < 0 || b >= 8) return nullptr;
        if (ffn_exps_n_buckets >= 2 && ffn_down_exps_bk[0] != nullptr) return ffn_up_exps_bk[b];
        return b == 0 ? ffn_up_exps_hot : (b == 1 ? ffn_up_exps_cold : nullptr);
    }
    struct ggml_tensor * bucket_gate_up(int b) const {
        if (b < 0 || b >= 8) return nullptr;
        if (ffn_exps_n_buckets >= 2 && ffn_down_exps_bk[0] != nullptr) return ffn_gate_up_exps_bk[b];
        return b == 0 ? ffn_gate_up_exps_hot : (b == 1 ? ffn_gate_up_exps_cold : nullptr);
    }
    struct ggml_tensor * bucket_down(int b) const {
        if (b < 0 || b >= 8) return nullptr;
        if (ffn_exps_n_buckets >= 2 && ffn_down_exps_bk[0] != nullptr) return ffn_down_exps_bk[b];
        return b == 0 ? ffn_down_exps_hot : (b == 1 ? ffn_down_exps_cold : nullptr);
    }
    struct ggml_tensor * bucket_map(int b) const {
        if (b < 0 || b >= 8) return nullptr;
        if (ffn_exps_bucket_map_bk[b] != nullptr) return ffn_exps_bucket_map_bk[b];
        return b == 0 ? ffn_exps_bucket_hot_map : (b == 1 ? ffn_exps_bucket_cold_map : nullptr);
    }
    struct ggml_tensor * bucket_map_up(int b) const {
        if (b < 0 || b >= 8) return nullptr;
        return ffn_exps_bucket_map_up_bk[b] != nullptr ? ffn_exps_bucket_map_up_bk[b] : bucket_map(b);
    }
    struct ggml_tensor * ffn_gate_inp_b    = nullptr;
    struct ggml_tensor * ffn_gate_exps_b   = nullptr;
    struct ggml_tensor * ffn_down_exps_b   = nullptr;
    struct ggml_tensor * ffn_up_exps_b     = nullptr;
    struct ggml_tensor * ffn_gate_up_exps_b = nullptr;

    // ff MoE per-expert scales (NVFP4 per-tensor scale2)
    struct ggml_tensor * ffn_gate_exps_s   = nullptr;
    struct ggml_tensor * ffn_down_exps_s   = nullptr;
    struct ggml_tensor * ffn_up_exps_s     = nullptr;

    // ff MoE latent proj
    struct ggml_tensor * ffn_latent_down = nullptr;
    struct ggml_tensor * ffn_latent_up   = nullptr;

    // ff MoE norms around the experts, in latent space
    struct ggml_tensor * ffn_pre_exp_norm  = nullptr;
    struct ggml_tensor * ffn_post_exp_norm = nullptr;

    // ff shared expert output norm
    struct ggml_tensor * ffn_post_shexp_norm = nullptr;

    // norm preserving residual coefficients
    struct ggml_tensor * attn_resid_alpha = nullptr;
    struct ggml_tensor * attn_resid_beta  = nullptr;
    struct ggml_tensor * ffn_resid_alpha  = nullptr;
    struct ggml_tensor * ffn_resid_beta   = nullptr;

    // value residual mix
    struct ggml_tensor * attn_vres_lambda = nullptr;

    // ff shared expert (shexp)
    struct ggml_tensor * ffn_gate_inp_shexp = nullptr;
    struct ggml_tensor * ffn_gate_shexp     = nullptr;
    struct ggml_tensor * ffn_down_shexp     = nullptr;
    struct ggml_tensor * ffn_up_shexp       = nullptr;

    // ff adjugate experts (chexps)
    struct ggml_tensor * ffn_gate_chexps     = nullptr;
    struct ggml_tensor * ffn_down_chexps     = nullptr;
    struct ggml_tensor * ffn_up_chexps       = nullptr;

    // ff bias
    struct ggml_tensor * ffn_gate_b = nullptr;
    struct ggml_tensor * ffn_down_b = nullptr; // b2
    struct ggml_tensor * ffn_up_b   = nullptr; // b3
    struct ggml_tensor * ffn_act    = nullptr;
    struct ggml_tensor * ffn_exp_probs_b = nullptr;
    struct ggml_tensor * ffn_exp_probs_b_vl = nullptr; // deepseek4 vision (bias for image tokens)
    struct ggml_tensor * ffn_gate_tid2eid = nullptr;

    struct ggml_tensor * dflash_attn_conv_base = nullptr;
    struct ggml_tensor * dflash_attn_conv_proj = nullptr;
    struct ggml_tensor * dflash_ffn_conv_base  = nullptr;
    struct ggml_tensor * dflash_ffn_conv_proj  = nullptr;

    // per-layer context K/V from mixed target features (Inkling2 DSpark)
    struct ggml_tensor * dflash_ctx_mix         = nullptr;
    struct ggml_tensor * dflash_ctx_norm        = nullptr;
    struct ggml_tensor * dflash_wk_ctx          = nullptr;
    struct ggml_tensor * dflash_wv_ctx          = nullptr;
    struct ggml_tensor * dflash_attn_k_ctx_norm = nullptr;

    struct ggml_tensor * lilicorr_attn_norm       = nullptr;
    struct ggml_tensor * lilicorr_mlp_norm        = nullptr;
    struct ggml_tensor * lilicorr_attn_in_proj    = nullptr;
    struct ggml_tensor * lilicorr_attn_in_proj_b  = nullptr;
    struct ggml_tensor * lilicorr_attn_out_proj   = nullptr;
    struct ggml_tensor * lilicorr_attn_out_proj_s = nullptr;
    struct ggml_tensor * lilicorr_attn_out_proj_b = nullptr;
    struct ggml_tensor * lilicorr_mlp_0           = nullptr;
    struct ggml_tensor * lilicorr_mlp_0_s         = nullptr;
    struct ggml_tensor * lilicorr_mlp_0_b         = nullptr;
    struct ggml_tensor * lilicorr_mlp_2           = nullptr;
    struct ggml_tensor * lilicorr_mlp_2_s         = nullptr;
    struct ggml_tensor * lilicorr_mlp_2_b         = nullptr;

    struct ggml_tensor * dspine_read  = nullptr;
    struct ggml_tensor * dspine_write = nullptr;

    // mamba proj
    struct ggml_tensor * ssm_in  = nullptr;
    struct ggml_tensor * ssm_x   = nullptr;
    struct ggml_tensor * ssm_dt  = nullptr;
    struct ggml_tensor * ssm_out = nullptr;

    // mamba
    struct ggml_tensor * ssm_conv1d = nullptr;
    struct ggml_tensor * ssm_a      = nullptr;
    struct ggml_tensor * ssm_d      = nullptr;

    // mamba bias
    struct ggml_tensor * ssm_conv1d_b = nullptr;
    struct ggml_tensor * ssm_dt_b     = nullptr;

    // qwen3next
    struct ggml_tensor * ssm_beta_alpha = nullptr;

    // qwen3.5
    struct ggml_tensor * ssm_alpha = nullptr;

    // rwkv
    struct ggml_tensor * time_mix_w1         = nullptr;
    struct ggml_tensor * time_mix_w2         = nullptr;
    struct ggml_tensor * time_mix_lerp_x     = nullptr;
    struct ggml_tensor * time_mix_lerp_w     = nullptr;
    struct ggml_tensor * time_mix_lerp_k     = nullptr;
    struct ggml_tensor * time_mix_lerp_v     = nullptr;
    struct ggml_tensor * time_mix_lerp_r     = nullptr;
    struct ggml_tensor * time_mix_lerp_g     = nullptr;
    struct ggml_tensor * time_mix_lerp_fused = nullptr;

    struct ggml_tensor * time_mix_first        = nullptr;
    struct ggml_tensor * time_mix_decay        = nullptr;
    struct ggml_tensor * time_mix_decay_w1     = nullptr;
    struct ggml_tensor * time_mix_decay_w2     = nullptr;
    struct ggml_tensor * time_mix_key          = nullptr;
    struct ggml_tensor * time_mix_key_b        = nullptr;
    struct ggml_tensor * time_mix_value        = nullptr;
    struct ggml_tensor * time_mix_value_b      = nullptr;
    struct ggml_tensor * time_mix_receptance   = nullptr;
    struct ggml_tensor * time_mix_receptance_b = nullptr;
    struct ggml_tensor * time_mix_gate         = nullptr;

    // rwkv7
    struct ggml_tensor * time_mix_w0         = nullptr;
    struct ggml_tensor * time_mix_a0         = nullptr;
    struct ggml_tensor * time_mix_a1         = nullptr;
    struct ggml_tensor * time_mix_a2         = nullptr;
    struct ggml_tensor * time_mix_v0         = nullptr;
    struct ggml_tensor * time_mix_v1         = nullptr;
    struct ggml_tensor * time_mix_v2         = nullptr;
    struct ggml_tensor * time_mix_g1         = nullptr;
    struct ggml_tensor * time_mix_g2         = nullptr;
    struct ggml_tensor * time_mix_k_k        = nullptr;
    struct ggml_tensor * time_mix_k_a        = nullptr;
    struct ggml_tensor * time_mix_r_k        = nullptr;

    struct ggml_tensor * time_mix_ln     = nullptr;
    struct ggml_tensor * time_mix_ln_b   = nullptr;
    struct ggml_tensor * time_mix_output = nullptr;

    struct ggml_tensor * channel_mix_lerp_k = nullptr;
    struct ggml_tensor * channel_mix_lerp_r = nullptr;

    struct ggml_tensor * channel_mix_key        = nullptr;
    struct ggml_tensor * channel_mix_receptance = nullptr;
    struct ggml_tensor * channel_mix_value      = nullptr;

    // long rope factors
    struct ggml_tensor * rope_long  = nullptr;
    struct ggml_tensor * rope_short = nullptr;
    struct ggml_tensor * rope_freqs = nullptr;

    // bitnet scale
    struct ggml_tensor * wq_s       = nullptr;
    struct ggml_tensor * wk_s       = nullptr;
    struct ggml_tensor * wv_s       = nullptr;
    struct ggml_tensor * wo_s       = nullptr;
    struct ggml_tensor * wqkv_s     = nullptr;
    struct ggml_tensor * wqkv_gate_s = nullptr;
    struct ggml_tensor * ffn_gate_s = nullptr;
    struct ggml_tensor * ffn_up_s   = nullptr;
    struct ggml_tensor * ffn_down_s = nullptr;
    struct ggml_tensor * ffn_gate_shexp_s = nullptr;
    struct ggml_tensor * ffn_up_shexp_s   = nullptr;
    struct ggml_tensor * ffn_down_shexp_s = nullptr;
    struct ggml_tensor * ssm_in_s    = nullptr;
    struct ggml_tensor * ssm_out_s   = nullptr;
    struct ggml_tensor * ssm_alpha_s = nullptr;
    struct ggml_tensor * ssm_beta_s  = nullptr;

    // input scales
    struct ggml_tensor * wq_in_s            = nullptr;
    struct ggml_tensor * wk_in_s            = nullptr;
    struct ggml_tensor * wv_in_s            = nullptr;
    struct ggml_tensor * wo_in_s            = nullptr;
    struct ggml_tensor * wqkv_in_s          = nullptr;
    struct ggml_tensor * wqkv_gate_in_s     = nullptr;
    struct ggml_tensor * ffn_gate_in_s      = nullptr;
    struct ggml_tensor * ffn_up_in_s        = nullptr;
    struct ggml_tensor * ffn_down_in_s      = nullptr;
    struct ggml_tensor * ffn_gate_exps_in_s = nullptr;
    struct ggml_tensor * ffn_down_exps_in_s = nullptr;
    struct ggml_tensor * ffn_up_exps_in_s   = nullptr;
    struct ggml_tensor * ffn_gate_shexp_in_s= nullptr;
    struct ggml_tensor * ffn_up_shexp_in_s  = nullptr;
    struct ggml_tensor * ffn_down_shexp_in_s= nullptr;
    struct ggml_tensor * ssm_in_in_s        = nullptr;
    struct ggml_tensor * ssm_out_in_s       = nullptr;
    struct ggml_tensor * ssm_alpha_in_s     = nullptr;
    struct ggml_tensor * ssm_beta_in_s      = nullptr;

    // altup & laurel
    struct ggml_tensor * per_layer_inp_gate   = nullptr;
    struct ggml_tensor * per_layer_proj       = nullptr;
    struct ggml_tensor * per_layer_post_norm  = nullptr;
    struct ggml_tensor * altup_correct_coef   = nullptr;
    struct ggml_tensor * altup_correct_scale  = nullptr;
    struct ggml_tensor * altup_predict_coef   = nullptr;
    struct ggml_tensor * altup_router         = nullptr;
    struct ggml_tensor * altup_router_norm    = nullptr;
    struct ggml_tensor * laurel_l             = nullptr;
    struct ggml_tensor * laurel_r             = nullptr;
    struct ggml_tensor * laurel_post_norm     = nullptr;

    // openai-moe
    struct ggml_tensor * attn_sinks = nullptr;

    // DeepSeek-V4
    struct ggml_tensor * attn_kv_norm = nullptr;
    struct ggml_tensor * hc_attn_fn   = nullptr;
    struct ggml_tensor * hc_attn_base = nullptr;
    struct ggml_tensor * hc_attn_scale = nullptr;
    struct ggml_tensor * hc_ffn_fn    = nullptr;
    struct ggml_tensor * hc_ffn_base  = nullptr;
    struct ggml_tensor * hc_ffn_scale = nullptr;
    struct ggml_tensor * attn_comp_wkv   = nullptr;
    struct ggml_tensor * attn_comp_wgate = nullptr;
    struct ggml_tensor * attn_comp_ape   = nullptr;
    struct ggml_tensor * attn_comp_norm  = nullptr;
    struct ggml_tensor * indexer_comp_wkv   = nullptr;
    struct ggml_tensor * indexer_comp_wgate = nullptr;
    struct ggml_tensor * indexer_comp_ape   = nullptr;
    struct ggml_tensor * indexer_comp_norm  = nullptr;

    // cogvlm
    struct ggml_tensor * visexp_attn_wqkv = nullptr;
    struct ggml_tensor * visexp_attn_wo   = nullptr;
    struct ggml_tensor * visexp_ffn_gate  = nullptr;
    struct ggml_tensor * visexp_ffn_down  = nullptr;
    struct ggml_tensor * visexp_ffn_up    = nullptr;

    // xIELU activation parameters for Apertus
    struct ggml_tensor * ffn_act_alpha_n = nullptr;
    struct ggml_tensor * ffn_act_alpha_p = nullptr;
    struct ggml_tensor * ffn_act_beta    = nullptr;
    struct ggml_tensor * ffn_act_eps     = nullptr;

    // Kimi Linear KDA (using ssm_ prefix for consistency)
    // Note: ssm_dt_b already exists above (mamba bias), reused for Kimi dt_bias
    struct ggml_tensor * ssm_q_conv = nullptr;
    struct ggml_tensor * ssm_k_conv = nullptr;
    struct ggml_tensor * ssm_v_conv = nullptr;
    struct ggml_tensor * ssm_f_a    = nullptr;
    struct ggml_tensor * ssm_f_b    = nullptr;
    struct ggml_tensor * ssm_beta   = nullptr;

    // mixed-shape pruned qwen35 (ngprune): own read/write matmuls of a rank sublayer, and head index maps (int32)
    struct ggml_tensor * mixer_read  = nullptr; // [n_embd -> k]
    struct ggml_tensor * mixer_write = nullptr; // [k -> n_embd]
    struct ggml_tensor * mlp_read    = nullptr;
    struct ggml_tensor * mlp_write   = nullptr;
    struct ggml_tensor * ssm_key_idx     = nullptr; // [n_v_l] GDN value head -> key head (cut GDN layers)
    struct ggml_tensor * attn_q_pad_idx  = nullptr; // [n_kv * m_max] padded slot -> q head (uneven GQA groups)
    struct ggml_tensor * attn_q_inv_idx  = nullptr; // [n_q_l] q head -> padded slot
    struct ggml_tensor * ssm_rda    = nullptr;
    struct ggml_tensor * ssm_g_a    = nullptr;
    struct ggml_tensor * ssm_g_b    = nullptr;
    struct ggml_tensor * ssm_o_norm = nullptr;

    // kimi-k3
    struct ggml_tensor * ssm_g           = nullptr; // full-rank KDA gate (replaces ssm_g_a/ssm_g_b)
    struct ggml_tensor * attn_res_score  = nullptr; // fused res_norm*res_proj, pre-attention
    struct ggml_tensor * ffn_res_score   = nullptr; // fused res_norm*res_proj, pre-FFN
    struct ggml_tensor * ffn_routed_down = nullptr; // latent MoE: n_embd -> n_expert_latent
    struct ggml_tensor * ffn_routed_up   = nullptr; // latent MoE: n_expert_latent -> n_embd
    struct ggml_tensor * ffn_routed_norm = nullptr;

    // DSA (deepseek sparse attention)
    struct ggml_tensor * indexer_k_norm   = nullptr;
    struct ggml_tensor * indexer_k_norm_b = nullptr;
    struct ggml_tensor * indexer_proj     = nullptr;
    struct ggml_tensor * indexer_attn_k   = nullptr;
    struct ggml_tensor * indexer_attn_q_b = nullptr; // note: for lora a/b, not bias
    struct ggml_tensor * indexer_q_norm   = nullptr;
    struct ggml_tensor * indexer_q_norm_b = nullptr;

    // SSMax: per-head query scale s * log(pos + 1) + b
    struct ggml_tensor * attn_ssmax_s    = nullptr;
    struct ggml_tensor * attn_ssmax_b    = nullptr;
    struct ggml_tensor * indexer_ssmax_s = nullptr;
    struct ggml_tensor * indexer_ssmax_b = nullptr;

    // glm5-next k-pool indexer
    struct ggml_tensor * indexer_kpool_gate = nullptr;
    struct ggml_tensor * indexer_kpool_ape  = nullptr;
    // hy_v4_flash: what the k-pool pools
    struct ggml_tensor * indexer_kpool_value = nullptr;

    // deepseek41
    struct ggml_tensor * engram_kv   = nullptr;
    struct ggml_tensor * engram_gate = nullptr; // q_weight*k_weight folded
    // hy_v4_flash: engram_kv bias, per-head norm of the looked-up rows, scale and offset of the delta
    struct ggml_tensor * engram_kv_b        = nullptr;
    struct ggml_tensor * engram_lookup_norm = nullptr;
    struct ggml_tensor * engram_pre_gamma   = nullptr;
    struct ggml_tensor * engram_hc_scale    = nullptr;

    // MSA
    struct ggml_tensor * index_q_proj = nullptr;
    struct ggml_tensor * index_k_proj = nullptr;
    struct ggml_tensor * index_q_norm = nullptr;
    struct ggml_tensor * index_k_norm = nullptr;

    struct ggml_tensor * hc_attn_norm   = nullptr;
    struct ggml_tensor * hc_attn_down   = nullptr;
    struct ggml_tensor * hc_attn_up     = nullptr;
    struct ggml_tensor * hc_attn_inject = nullptr;
    struct ggml_tensor * hc_ffn_norm    = nullptr;
    struct ggml_tensor * hc_ffn_down    = nullptr;
    struct ggml_tensor * hc_ffn_up      = nullptr;
    struct ggml_tensor * hc_ffn_inject  = nullptr;
    struct ggml_tensor * hc_attn_down_inject = nullptr; // [hc_attn_down | hc_attn_inject] in one weight
    struct ggml_tensor * hc_ffn_down_inject  = nullptr; // [hc_ffn_down | hc_ffn_inject] in one weight
    struct ggml_tensor * wqkv_z              = nullptr; // [wqkv | wqkv_gate] in one weight
    struct ggml_tensor * ssm_beta_alpha_cat  = nullptr; // [ssm_beta | ssm_alpha] in one weight, unlike the grouped ssm_beta_alpha

    struct ggml_tensor * ple_key        = nullptr;
    struct ggml_tensor * ple_value      = nullptr;
    struct ggml_tensor * ple_norm_key   = nullptr;
    struct ggml_tensor * ple_norm_query = nullptr;
    struct ggml_tensor * ple_norm_conv  = nullptr;
    struct ggml_tensor * ple_conv1d     = nullptr;

    // gemma4 layer output scale, reused for talkie embedding skip scale
    struct ggml_tensor * out_scale = nullptr;
    // EAGLE3 hidden norm (per-layer)
    struct ggml_tensor * eagle3_hidden_norm = nullptr;




    // metis16 per-pass hyper-connection mixes, attention pass LoRA, expert route embeddings
    struct ggml_tensor * hc_attn_mix         = nullptr;
    struct ggml_tensor * hc_moe_read         = nullptr; // nemochonk: stream read of the shortcut MoE input
    struct ggml_tensor * hc_attn_read        = nullptr;
    struct ggml_tensor * hc_attn_write       = nullptr;
    struct ggml_tensor * hc_ffn_mix          = nullptr;
    struct ggml_tensor * hc_ffn_read         = nullptr;
    struct ggml_tensor * hc_ffn_write        = nullptr;
    struct ggml_tensor * attn_pass_lora_down = nullptr;
    struct ggml_tensor * attn_pass_lora_up   = nullptr;
    struct ggml_tensor * attn_pass_gate      = nullptr;
    struct ggml_tensor * ffn_exp_embd        = nullptr;

    // limite
    struct ggml_tensor * attn_ve_gate     = nullptr;
    struct ggml_tensor * attn_xsa_alpha   = nullptr;
    struct ggml_tensor * attn_resid_scale   = nullptr;
    struct ggml_tensor * attn_resid_scale_b = nullptr;
    struct ggml_tensor * ffn_resid_scale    = nullptr;
    struct ggml_tensor * ffn_resid_scale_b  = nullptr;
    struct ggml_tensor * mudd_down        = nullptr;
    struct ggml_tensor * mudd_up          = nullptr;
    struct ggml_tensor * mudd_up_b        = nullptr;

    // inkling2
    struct ggml_tensor * attn_rel         = nullptr;
    struct ggml_tensor * attn_rel_bias    = nullptr;
    struct ggml_tensor * attn_q_clip      = nullptr;
    struct ggml_tensor * attn_rel_clip    = nullptr;
    struct ggml_tensor * attn_sink_proj   = nullptr;
    struct ggml_tensor * attn_q_inp_norm  = nullptr;
    struct ggml_tensor * attn_k_inp_norm  = nullptr;
    struct ggml_tensor * attn_v_inp_norm  = nullptr;
    struct ggml_tensor * attn_k_conv      = nullptr;
    struct ggml_tensor * attn_v_conv      = nullptr;
    struct ggml_tensor * attn_k_conv_proj = nullptr;
    struct ggml_tensor * attn_v_conv_proj = nullptr;
    struct ggml_tensor * attn_post_conv   = nullptr;
    struct ggml_tensor * attn_res_query   = nullptr;
    struct ggml_tensor * ffn_post_conv    = nullptr;
    struct ggml_tensor * ffn_res_query    = nullptr;

    // inkling2 dspark
    struct ggml_tensor * attn_k_ctx      = nullptr;
    struct ggml_tensor * attn_v_ctx      = nullptr;
    struct ggml_tensor * attn_k_ctx_norm = nullptr;
    struct ggml_tensor * dflare_norm     = nullptr;

    struct llama_layer_posnet posnet;

    struct llama_layer_convnext convnext;

    struct llama_layer_shortconv shortconv;

    struct llama_layer_zaya1 zaya1;

    struct llama_layer_nextn nextn;

    struct llama_layer_switch_lora switch_lora;
};

// HYDRA (llama-hydra.h): the data-parallel layers of the policy and the second weight copy their rows run with
struct llama_hydra_cfg {
    bool on = false;
    std::vector<uint8_t> dp;                              // per layer: 1 = data-parallel
    std::unordered_set<const struct ggml_tensor *> twins; // the copy of every DP-layer weight that lives on card 1 (the originals sit on card 0)
    std::vector<llama_layer> twin_layers;                 // per layer (DP layers only): layers[il] with every weight swapped for its twin
    ggml_context_ptr         twin_ctx;
    ggml_backend_buffer_ptr  twin_buf;
};

struct llama_device {
    bool is_meta;

    ggml_backend_dev_t dev;
};

struct llama_meta_device_get_split_state_userdata {
    size_t                     n_devices;
    const struct llama_model * model;
    bool                       sj_kvarn = false;
    bool                       sjkv_heads_veto = false; // the default head split is off for this load (see llama_tsplit_sjkv_heads_enabled)
    bool                       mtp_sjkv_heads_veto = false; // built-in MTP nextn head split is off for this load without vetoing the trunk
    // Latched LLAMA_TSPLIT_HALF_SYNC decision for this model instance:
    // -1 = unchecked, 0 = off/ineligible, 1 = active (immutable across weights and caches).
    mutable int                half_sync_state = -1;
};

struct ggml_backend_meta_split_state llama_meta_device_get_split_state(const struct ggml_tensor * tensor, void * userdata);

// LLAMA_TSPLIT_SJKV_HEADS (-sm tensor + SJ-KVaRN): split the attention layers and their SJ-KVaRN cache (ring K/V and the
// sealed body) by whole KV heads instead of running that attention replicated on every device. Default: on for Qwen 3.5
// and Gemma 4 (and its assistant drafter), opt-in (=1) for other supported arches; =0 is the kill switch.
int  llama_tsplit_sjkv_heads_env(); // -1 = unset (arch default), 0 = explicit off, 1 = explicit on
bool llama_tsplit_sjkv_heads_enabled(const llama_model & model);
bool llama_tsplit_sjkv_heads_explicit(); // LLAMA_TSPLIT_SJKV_HEADS=1 set by the user
bool llama_tsplit_sjkv_heads_arch_supported(llm_arch arch);

// LLAMA_TSPLIT_MTP_SJKV_HEADS (-sm tensor + SJ-KVaRN built-in MTP nextn layers): split the built-in MTP drafter's
// attention and SJ-KVaRN cache by whole KV heads alongside the trunk. Default: on for Qwen 3.5 when trunk head-split
// is active; =0 is the kill switch (MTP stays replicated while trunk stays split); =1 opts in for other supported
// arches with built-in nextn layers. External -md drafters and Gemma 4 assistant are never affected.
int  llama_tsplit_mtp_sjkv_heads_env(); // -1 = unset (arch default), 0 = explicit off, 1 = explicit on
bool llama_tsplit_mtp_sjkv_heads_enabled(const llama_model & model);
bool llama_tsplit_mtp_sjkv_heads_explicit(); // LLAMA_TSPLIT_MTP_SJKV_HEADS=1 set by the user

// LLAMA_TSPLIT_HALF_SYNC=1 (opt-in, default off): on Qwen3.5 Dense (-sm tensor), replicate
// Attention + GDN weights and KV/GDN caches identically on every GPU (0 AllReduce after
// Attention/GDN) while keeping dense FFN split (1 AllReduce/layer after ffn_down -> 128 -> 64 syncs).
// LLAMA_TSPLIT_HALF_SYNC=1 takes precedence over the default SJ-KVaRN head split (load_tensors turns the head split off
// for that load); sjkv_heads_on is the effective head-split decision, true only when LLAMA_TSPLIT_SJKV_HEADS=1 forces it.
// Returns nullptr when eligible, else a static human-readable reason string.
const char * llama_tsplit_half_sync_check(
    llm_arch arch,
    size_t   n_devices,
    bool     mix_enabled,
    int64_t  n_ff_par,
    uint32_t n_layer_loop_slots,
    bool     sjkv_heads_on,
    bool     exact_on,
    size_t   est_per_card_weight_bytes,
    size_t   min_dev_total_bytes);

// Returns true iff `tensor_name` stays tensor-split (FFN / output head) under LLAMA_TSPLIT_HALF_SYNC=1.
bool llama_tsplit_half_sync_keep_split(const std::string & tensor_name);

// NemoChonk alternating-card DSA attention under -sm tensor (LLAMA_NC_ALT_ATTN, default ON; =0 restores mirrored DSA).
// Trunk DSA layers alternate across devices (for 2x GPU: GPU0={3,12,22,32}, GPU1={7,17,27,36}); MTP DSA (blk.40) pins
// to the last device (GPU1). indexer.q_norm.{weight,bias} stays MIRRORED to prevent false double-NONE AllReduce.
bool llama_nemochonk_alt_attn_enabled();
int  llama_nemochonk_alt_attn_owner(const llama_hparams & hparams, uint32_t il, size_t n_devices);
bool llama_nemochonk_alt_attn_is_owner_tensor(const std::string & tensor_name, uint32_t * il_out = nullptr);

// Returns true when NemoChonk -sm tensor with SJ-KVaRN and --kv-unified would allocate n_seq_max separate
// full-context indexer streams (n_seq_max x waste) because mem_idx does not yet share a unified pool.
bool llama_nemochonk_idx_unified_trap(
    llm_arch         arch,
    llama_split_mode split_mode,
    bool             unified,
    bool             sj_kvarn_enabled,
    bool             sj_kvarn_shared_pool,
    uint32_t         n_seq_max);

struct llama_prec_policy {
    // the key is the weight tensor `res->src[0]`, stores the recommended accumulation type of the op
    std::unordered_map<const ggml_tensor *, ggml_prec> prec_acc;

    // the key is the weight tensor `res->src[0]`, stores the recommended activation precision type
    std::unordered_map<const ggml_tensor *, ggml_prec> prec_src1;

    bool apply(ggml_tensor * res, const ggml_tensor * w = nullptr) const;

    void set_acc(const ggml_tensor * w, ggml_prec prec) {
        if (w) {
            prec_acc[w] = prec;
        }
    }

    void set_src1(const ggml_tensor * w, ggml_prec prec) {
        if (w) {
            prec_src1[w] = prec;
        }
    }

    ggml_prec get_src1(const ggml_tensor * w) const {
        const auto it = prec_src1.find(w);
        return it != prec_src1.end() ? it->second : GGML_PREC_UNDEFINED;
    }

    void load(llama_model_loader & ml, const llama_model & model);
};

// [B1] where an expert tensor's bytes live in its GGUF file (see llama_model::b1_src)
struct llama_b1_file_src {
    int    fd   = -1;
    size_t offs = 0;
    size_t alignment = 1;
};

// llama_hadamard_transform / llama_hadamard_rotations are defined in llama-graph.h (the graph reads them)

// ".scale" / ".input_scale" tensors of the matmul weights, keyed by weight
struct llama_weight_scales {
    std::unordered_map<const ggml_tensor *, ggml_tensor *> scale;
    std::unordered_map<const ggml_tensor *, ggml_tensor *> input_scale;

    ggml_tensor * get(const ggml_tensor * w) const {
        auto it = scale.find(w);
        if (it == scale.end() && w->view_src) {
            it = scale.find(w->view_src);
            // only per-tensor scales are supported for views of a weight
            GGML_ASSERT(it == scale.end() || ggml_nelements(it->second) == 1);
        }
        return it == scale.end() ? nullptr : it->second;
    }

    ggml_tensor * get_input(const ggml_tensor * w) const {
        auto it = input_scale.find(w);
        if (it == input_scale.end() && w->view_src) {
            it = input_scale.find(w->view_src);
            // only per-tensor scales are supported for views of a weight
            GGML_ASSERT(it == input_scale.end() || ggml_nelements(it->second) == 1);
        }
        return it == input_scale.end() ? nullptr : it->second;
    }
};

struct llama_hadamard {
    // names and sign data come from the GGUF metadata in load_hparams, the transforms are made in load_tensors
    std::unordered_map<std::string, uint32_t> weight_blocks;
    std::unordered_map<std::string, uint32_t> inverse_blocks;

    std::map<uint32_t, std::vector<int32_t>> sign_data;

    bool gdn_v_grouped = false;
    bool tied_output = false;

    llama_hadamard_rotations rot; // folded weight -> activation transform
    llama_hadamard_rotations inv; // latent lookup table -> inverse transform
};

struct llama_rope_params {
    int32_t n_rot      = 0; // 0 if the layer has no RoPE
    int32_t n_offs     = 0; // first rotated dim in a cached K head
    int32_t type       = LLAMA_ROPE_TYPE_NONE;
    int32_t n_ctx_orig = 0;

    float freq_base   = 0.0f;
    float freq_scale  = 0.0f;
    float ext_factor  = 0.0f;
    float attn_factor = 0.0f;
    float beta_fast   = 0.0f;
    float beta_slow   = 0.0f;

    ggml_tensor * factors = nullptr;
    ggml_tensor * k_norm  = nullptr; // K norm weight applied after RoPE, a K-shift has to undo it
};

struct llama_model {
    llm_type type = LLM_TYPE_UNKNOWN;
    llm_arch arch = LLM_ARCH_UNKNOWN;

    std::string name = "n/a";

    llama_hparams hparams = {};
    llama_vocab   vocab;

    // per-tensor activation precision policy
    llama_prec_policy prec_policy;

    llama_hadamard hdmd;

    llama_weight_scales w_scales;
    // [UPSYNC] every ".scale" / ".input_scale" tensor made so far, by name: the automatic per-weight load in create_tensor
    // and this fork's explicit *_s loads of the same tensor share one instance
    std::unordered_map<std::string, ggml_tensor *> scales_by_name;

    // see llama_model_set_attn_rot
    bool attn_rot = true;

    // for classifier models
    std::vector<std::string> classifier_labels;
    std::vector<std::string> decision_labels;

    // deepseek41 Engram: token id -> id of its normalized form, hashed into the n-grams
    std::vector<int32_t> engram_token_map;
    // hy_v4_flash Engram: n_modules*ngram_size hash multipliers, more than hparams.ple_layer_multipliers holds
    std::vector<uint64_t> engram_multipliers;

    struct ggml_tensor * tok_embd   = nullptr;
    struct ggml_tensor * type_embd  = nullptr;
    struct ggml_tensor * pos_embd   = nullptr;
    struct ggml_tensor * tok_norm   = nullptr;
    struct ggml_tensor * tok_norm_b = nullptr;

    struct ggml_tensor * output_norm     = nullptr;
    struct ggml_tensor * output_res_score = nullptr; // kimi-k3: final cross-layer residual mix
    struct ggml_tensor * output_res_query = nullptr; // inkling2: query of the final attention-residual mix
    struct ggml_tensor * output_norm_b   = nullptr;
    struct ggml_tensor * output          = nullptr;
    // [HEADTIERS] LLAMA_HEAD_TIERS=1: the head as 1-3 row tiers in their own types + a token -> row map (output == nullptr)
    struct ggml_tensor * output_tier[3]  = {};
    struct ggml_tensor * output_tier_map = nullptr;
    mutable bool output_borrowed = false; // [HEADLOAN] a draft model shares this head tensor (set through its const donor pointer)
    mutable bool output_loaned   = false; // [HEADLOAN] a context owns the head's VRAM loan
    bool         output_host_loan = false; // [HEADLOAN] the loader kept the head in host memory for a VRAM loan (#247-FIT)
    struct ggml_tensor * output_b        = nullptr;
    struct ggml_tensor * output_norm_enc = nullptr;

    // NVFP4 per-tensor scale2, input_scale for LM head
    struct ggml_tensor * output_s    = nullptr;

    // HOTWORD-ROWS (LLAMA_HEAD_HOTWORD=<side file>, llama-hotword.cpp): Q8_0 head rows of frequent tokens [n_embd, K] and
    // their token ids [K, 1] (I32, ascending); the graph writes these K logits over the file head's (build_head_hotword)
    struct ggml_tensor * output_hot     = nullptr;
    struct ggml_tensor * output_hot_ids = nullptr;
    int32_t              output_hot_max = -1; // largest hot token id

    // EXL3 (exllamav3 trellis) weights: per-weight .suh [K] / .svh [N] f32 side vectors and the shared 128-block
    // Hadamard (exl3_had128.weight). Applied around the mul_mat in llm_graph_context::build_lora_mm:
    //   y = svh * H128( W_trellis . H128( suh * x ) )
    struct exl3_side {
        struct ggml_tensor * suh = nullptr;
        struct ggml_tensor * svh = nullptr;
    };
    struct ggml_tensor * exl3_had128 = nullptr;
    std::unordered_map<const struct ggml_tensor *, exl3_side> exl3_sides;
    const exl3_side * exl3_side_of(const struct ggml_tensor * w) const;

    // [HILO] row-split weights (llama-hilo.h): the data-less proxy the graphs use -> its .hi / .lo / .row_perm tensors
    llama_hilo_weights hilo_weights;
    ggml_context_ptr   hilo_ctx; // holds the proxies
    const llama_hilo_weight * hilo_of(const struct ggml_tensor * w) const;
    void hilo_check_loaded(); // validates every row_perm after the data load
    struct ggml_tensor * output_in_s = nullptr;

    // NextN/MTP model-level projections
    struct ggml_tensor * nextn_proj_pre  = nullptr;
    struct ggml_tensor * nextn_proj_post = nullptr;

    // hrm-text initial low-cycle state
    struct ggml_tensor * hrm_z_l_init = nullptr;

    // metis16 hyper-connection stream embeddings, depth memory and continuation head
    struct ggml_tensor * stream_embd             = nullptr;
    struct ggml_tensor * depth_mem_state_write   = nullptr;
    struct ggml_tensor * depth_mem_meta_write    = nullptr;
    struct ggml_tensor * depth_mem_entry_bias    = nullptr;
    struct ggml_tensor * depth_mem_query         = nullptr;
    struct ggml_tensor * depth_mem_query_b       = nullptr;
    struct ggml_tensor * depth_mem_key           = nullptr;
    struct ggml_tensor * depth_mem_key_b         = nullptr;
    struct ggml_tensor * depth_mem_value         = nullptr;
    struct ggml_tensor * depth_mem_value_b       = nullptr;
    struct ggml_tensor * depth_mem_out           = nullptr;
    struct ggml_tensor * depth_mem_out_b         = nullptr;
    struct ggml_tensor * depth_mem_route_state   = nullptr;
    struct ggml_tensor * depth_mem_route_retr    = nullptr;
    struct ggml_tensor * depth_mem_route_diff    = nullptr;
    struct ggml_tensor * depth_mem_route_hist    = nullptr;
    struct ggml_tensor * depth_mem_route_b       = nullptr;
    struct ggml_tensor * depth_mem_stream_gate   = nullptr;
    struct ggml_tensor * depth_mem_stream_gate_b = nullptr;
    struct ggml_tensor * cont_hidden_state       = nullptr;
    struct ggml_tensor * cont_hidden_retr        = nullptr;
    struct ggml_tensor * cont_hidden_diff        = nullptr;
    struct ggml_tensor * cont_hidden_route       = nullptr;
    struct ggml_tensor * cont_hidden_b           = nullptr;
    struct ggml_tensor * cont_output             = nullptr;
    struct ggml_tensor * cont_output_b           = nullptr;

    // DeepSeek-V4
    struct ggml_tensor * hc_head_fn    = nullptr;
    struct ggml_tensor * hc_head_read  = nullptr; // nemochonk: final stream read
    struct ggml_tensor * hc_head_base  = nullptr;
    struct ggml_tensor * hc_head_scale = nullptr;

    // qwen4exp final hyper-connection mixer
    struct ggml_tensor * hc_head_norm = nullptr;
    struct ggml_tensor * hc_head_down = nullptr;
    struct ggml_tensor * hc_head_up   = nullptr;

    // classifier
    struct ggml_tensor * cls       = nullptr;
    struct ggml_tensor * cls_b     = nullptr;
    struct ggml_tensor * cls_out   = nullptr;
    struct ggml_tensor * cls_out_b = nullptr;
    struct ggml_tensor * cls_norm  = nullptr;
    struct ggml_tensor * cls_norm_b = nullptr;

    struct ggml_tensor * conv1d   = nullptr;
    struct ggml_tensor * conv1d_b = nullptr;

    // gemma3n altup
    struct ggml_tensor * altup_proj           = nullptr;
    struct ggml_tensor * altup_unembd_proj    = nullptr;
    struct ggml_tensor * per_layer_tok_embd   = nullptr;
    std::unique_ptr<llama_ple_cache> ple_cache;
    std::unique_ptr<llama_ple_warm>  ple_warm;
    struct ggml_tensor * per_layer_tok_embd_s = nullptr; // optional scalar scale of an FP8 table
    struct ggml_tensor * per_layer_tok_embd_b = nullptr; // optional [ple_head_dim, ple_n_heads] per-head bias of an EXL3 n-gram table (removed before quantization)
    float per_layer_tok_embd_scale            = 1.0f;    // value of per_layer_tok_embd_s, read after load

    // limite value embeddings
    struct ggml_tensor * value_embd = nullptr;
    struct ggml_tensor * per_layer_model_proj = nullptr;
    struct ggml_tensor * per_layer_proj_norm  = nullptr;

    // eagle3 / dflash feature fusion layer
    struct ggml_tensor * fc   = nullptr;
    struct ggml_tensor * fc_in_s = nullptr;
    struct ggml_tensor * fc_s    = nullptr;
    struct ggml_tensor * d2t = nullptr;  // draft to target vocabulary mapping

    // dspark
    struct ggml_tensor * fc_norm = nullptr;
    struct ggml_tensor * dspark_markov_w1   = nullptr;
    struct ggml_tensor * dspark_markov_w2   = nullptr;
    struct ggml_tensor * dspark_markov_w2_s = nullptr;
    struct ggml_tensor * dspark_conf_proj   = nullptr;
    struct ggml_tensor * dspark_conf_proj_b = nullptr;
    struct ggml_tensor * dspark_joint_proj   = nullptr; // rnn markov head
    struct ggml_tensor * dspark_joint_proj_b = nullptr;
    struct ggml_tensor * dspark_mask_embd    = nullptr; // per-slot mask embeddings
    struct ggml_tensor * dspark_fuse         = nullptr; // inkling2: per-layer target feature mixture logits
    struct ggml_tensor * dspark_norm         = nullptr;
    struct ggml_tensor * dspark_hidden_out   = nullptr;
    struct ggml_tensor * dspark_hidden_out_b = nullptr;
    struct ggml_tensor * dspark_head_fold    = nullptr; // Inkling2: target lm head x hidden_out [rank, n_vocab], F16
    struct ggml_tensor * dspark_head_fold_b  = nullptr; // Inkling2: target lm head x hidden_out bias [n_vocab]
    struct ggml_tensor * dspark_markov_w2_b      = nullptr;
    struct ggml_tensor * dspark_markov_ctx_mix   = nullptr; // rnn markov head: f_rnn from target features
    struct ggml_tensor * dspark_markov_ctx_norm  = nullptr;

    // zaya1
    struct ggml_tensor * res_scale_in   = nullptr;
    struct ggml_tensor * res_scale_in_b = nullptr;

    struct ggml_tensor * dflash_selector_prev   = nullptr;
    struct ggml_tensor * dflash_selector_next   = nullptr;
    struct ggml_tensor * dflash_selector_hidden = nullptr;

    struct ggml_tensor * lilicorr_token_proj          = nullptr;
    struct ggml_tensor * lilicorr_token_proj_s        = nullptr;
    struct ggml_tensor * lilicorr_token_proj_b        = nullptr;
    struct ggml_tensor * lilicorr_pass_hidden_proj    = nullptr;
    struct ggml_tensor * lilicorr_pass_hidden_proj_s  = nullptr;
    struct ggml_tensor * lilicorr_pass_hidden_proj_b  = nullptr;
    struct ggml_tensor * lilicorr_feature_norm        = nullptr;
    struct ggml_tensor * lilicorr_feature_norm_b      = nullptr;
    struct ggml_tensor * lilicorr_feature_mlp_1       = nullptr;
    struct ggml_tensor * lilicorr_feature_mlp_1_b     = nullptr;
    struct ggml_tensor * lilicorr_feature_mlp_3       = nullptr;
    struct ggml_tensor * lilicorr_feature_mlp_3_b     = nullptr;
    struct ggml_tensor * lilicorr_slot_embedding      = nullptr;
    struct ggml_tensor * lilicorr_rank_embedding      = nullptr;
    struct ggml_tensor * lilicorr_attention_bias      = nullptr;
    struct ggml_tensor * lilicorr_context_proj        = nullptr;
    struct ggml_tensor * lilicorr_context_proj_s      = nullptr;
    struct ggml_tensor * lilicorr_context_proj_b      = nullptr;
    struct ggml_tensor * lilicorr_output_norm         = nullptr;
    struct ggml_tensor * lilicorr_anchor_norm         = nullptr;
    struct ggml_tensor * lilicorr_factor_input_proj   = nullptr;
    struct ggml_tensor * lilicorr_factor_input_proj_b = nullptr;
    struct ggml_tensor * lilicorr_out_head            = nullptr;
    struct ggml_tensor * lilicorr_out_head_b          = nullptr;
    struct ggml_tensor * lilicorr_in_head             = nullptr;
    struct ggml_tensor * lilicorr_in_head_b           = nullptr;
    struct ggml_tensor * lilicorr_anchor_out_head     = nullptr;
    struct ggml_tensor * lilicorr_anchor_out_head_b   = nullptr;

    // DSpine code bridge
    struct ggml_tensor * dspine_codebook  = nullptr;
    struct ggml_tensor * dspine_gate      = nullptr;
    struct ggml_tensor * dspine_gate_b    = nullptr;
    struct ggml_tensor * dspine_pred_gate = nullptr;
    struct ggml_tensor * dspine_prev      = nullptr;


    // unified vector to store target-model extracted layer ids in eagle3, dflash, etc.
    std::vector<int32_t> target_layer_ids;
    // dflash
    struct ggml_tensor * dflash_hidden_norm = nullptr;
    struct ggml_tensor * target_output = nullptr;  // reference to target model's lm_head

    // Reference to target model's embedding layer
    // This allows EAGLE3 to use target model's embeddings without copying
    struct ggml_tensor * target_tok_embd = nullptr;


    std::vector<llama_layer> layers;

    // mixed-shape pruned qwen35: read/write matmuls shared by the layers of a span, indexed by span id (nullptr = unused id)
    std::vector<struct ggml_tensor *> mix_span_read;
    std::vector<struct ggml_tensor *> mix_span_write;

    //Dense linear projections for SentenceTransformers models like embeddinggemma
    // For Sentence Transformers models structure see
    // https://sbert.net/docs/sentence_transformer/usage/custom_models.html#structure-of-sentence-transformer-models
    struct ggml_tensor * dense_2_out_layers   = nullptr;
    struct ggml_tensor * dense_2_out_layers_b = nullptr;
    struct ggml_tensor * dense_3_out_layers   = nullptr;

    // gguf metadata
    std::unordered_map<std::string, std::string> gguf_kv;

    // Hadamard-folded weights: the state lives in hdmd (upstream layout, filled by load_hparams_hadamard and
    // load_tensors_hadamard). The fork's graph/context code reads it under these older names; they alias
    // hdmd.rot and hdmd.inv, so there is one copy (llama_model is never copied or assigned).
    llama_hadamard_rotations & hadamard_rotations = hdmd.rot;
    llama_hadamard_rotations & hadamard_inverses  = hdmd.inv;
    // the gguf metadata string arrays kept after load, see load_hparams()
    std::unordered_map<std::string, std::vector<std::string>> gguf_kv_arr;

    // list of devices used in this model
    std::vector<llama_device> devices;

    // the model files memory mapped in host memory
    struct mapping {
        std::string  path;
        const void * addr;
        size_t       size;
    };
    std::vector<mapping> get_mappings() const;

    // for quantize-stats only
    std::vector<std::pair<std::string, struct ggml_tensor *>> tensors_by_name;

    // [B1] where each expert tensor's bytes live in the GGUF files (filled by the loader only when LLAMA_B1 is set,
    // so the layer-major prefill can borrow resident expert VRAM and copy the weights back from the file)
    std::unordered_map<std::string, llama_b1_file_src> b1_src;
    std::vector<int> b1_fds; // dup()ed file descriptors, closed by the destructor
    // [D1] LLAMA_D1_HEAD: the exact-row sidecar, opened once and shared by every context of this model
    mutable llama_d1_model_slot d1;
    std::vector<const void *> moe_bank_registered; // expert tensors registered with ggml_moe_bank_register

    // for keeping track of associated LoRA adapters
    std::unordered_set<llama_adapter_lora *> loras;

    // which tensors can be prefetched - driven by TENSOR_READ_LAZY
    std::unordered_set<const ggml_tensor *> can_prefetch;
    // Shared by all contexts: optional later read-ahead cannot reuse spent RAM.
    mutable std::atomic<size_t> prefetch_remaining{SIZE_MAX};
    mutable std::atomic<size_t> prefetch_inflight{0};
    mutable std::mutex prefetch_mtx;

    // statically allocated context for assigning
    struct llama_meta_device_get_split_state_userdata get_split_state_ud;

    // HYDRA (LLAMA_TSPLIT_HYDRA), see llama-hydra.h
    llama_hydra_cfg hydra;

    int64_t t_load_us  = 0;
    int64_t t_start_us = 0;

    bool has_moe_bucket_splits = false;
    int  moe_bucket_max_count  = 0;
    int  max_moe_buckets() const { return moe_bucket_max_count >= 2 ? moe_bucket_max_count : (has_moe_bucket_splits ? 2 : 1); }

    bool nano_og_auto = false; // fork (NANOOG): the loader chose the anonymous load for this model, so ONEGRAPH defaults on (per model, not per process)
    void init_moe_bucket_splits(bool no_alloc = false);

    explicit llama_model(const llama_model_params & params);
    virtual ~llama_model();

    std::string arch_name() const;
    std::string type_name() const;

    std::string desc() const;

    llama_ftype ftype() const;

    size_t size() const; // file size
    size_t moe_arena_size() const;
    // fork (FNFALLBACK): expert bytes the arena could not pin and left in file pages, with the usable RAM the pin
    // needed and had at load (all 0 when the experts are pinned or the model has no expert arena)
    size_t moe_unpinned_bytes = 0;
    size_t moe_unpinned_need  = 0; // 0 with moe_unpinned_bytes set: the system cannot pin (not a RAM shortfall)
    size_t moe_unpinned_avail = 0;
    bool ram_fit_enabled() const { return params.fit_ram; }
    void moe_resident_init(ggml_backend_dev_t device, const ggml_moe_cache_tensor_desc * tensors, int count) const;
    size_t n_tensors() const;
    size_t n_devices() const;

    // One MTP block behind the trunk, whose draft graph takes the hidden row through build_inp_embd_state() and gives back only
    // the rows it was asked for: its draft rounds can keep these rows on the card and store keys and values alone when they only
    // catch up. With experts this needs trunk and block in one file. LLAMA_MTP_ROUNDS_MOE=0 = hidden rows through the host and
    // the whole block, 1 = also for a block in a file of its own (not measured)
    bool mtp_rounds() const;
    const float * tensor_split() const;

    uint32_t n_gpu_layers() const;
    // fork (LOOPQ): cache slots that repeat physical layers (looped core); -ngl counts physical layers, see n_gpu_layers()
    uint32_t n_layer_loop_slots = 0;
    // Dynamic loop-adapter pass bounds (1 when no scalable loop adapter is loaded)
    virtual uint32_t loop_passes_min() const { return 1; }
    // fork V1-GENERIC: which tuned graph family this model's builder belongs to. Defaults and fast paths that depend on what
    // the graph builder does (MTP chain, hybrid memory, kernel pairs) ask this, not `arch`: a new architecture registered
    // with one of the tuned builder classes gets them all. Equal to `arch` for every architecture without such a class.
    virtual llm_arch graph_family() const { return arch; }

    // the builder has an LLM_GRAPH_TYPE_DECODER_MTP branch: declared by the builder class that builds it
    virtual bool has_mtp_graph() const { return false; }
    // the most MTP blocks (nextn layers) that branch takes; a builder that indexes several heads says so
    virtual uint32_t mtp_graph_max_layers() const { return has_mtp_graph() ? 1 : 0; }
    virtual uint32_t loop_passes_default() const { return 1; }
    virtual uint32_t loop_passes_max() const { return 1; }
    llama_split_mode split_mode() const;
    llama_load_mode  load_mode()  const;
    bool no_alloc() const;
    bool no_host()  const;

    std::map<ggml_backend_buffer_type_t, size_t> memory_breakdown() const;

    // total number of parameters in the model
    uint64_t n_elements() const;

    void print_info() const;

    LLAMA_API ggml_backend_dev_t dev_layer(int il) const;
    ggml_backend_dev_t dev_output() const;
    int32_t placement_digest(char * buf, size_t buf_size) const;

    ggml_backend_buffer_type_t select_buft(int il) const;

    bool has_tensor_overrides() const;

    const struct ggml_tensor * get_tensor(const char * name) const;

    // the RoPE of a layer, used by both the model graph and the K-shift
    virtual llama_rope_params get_rope_params(const llama_cparams & cparams, int il) const;

    // same, for the keys of the lightning indexer
    virtual llama_rope_params get_rope_params_indexer(const llama_cparams & cparams, int il) const;

    // the YaRN attention factor before the ggml cancellation and rope_attn_factor multiplier
    // models override it to interpret legacy GGUF rope.scaling.* keys
    virtual float get_yarn_attn_factor(const llama_cparams & cparams) const;

    float get_rope_freq_base (const llama_cparams & cparams, int il) const;
    float get_rope_freq_scale(const llama_cparams & cparams, int il) const;

    ggml_tensor * get_rope_factors(const llama_cparams & cparams, int il) const;

    llama_memory_i * create_memory(const llama_memory_params & params, const llama_cparams & cparams) const;

    // graph size budget: max graph nodes per model tensor
    virtual uint32_t graph_nodes_per_tensor() const { return 8; }

    // apply Hadamard transform to the lightning indexer keys
    virtual bool lid_k_hdmd() const { return false; }

    ggml_cgraph * build_graph(const llm_graph_params & params) const;

    void pin_borrowed_host_tensor(ggml_tensor * tensor) const;
    void register_moe_bank();
    // fork: drops the --numa tp shards for good, also those shared with another model, for callers that change the weights in place
    void release_numa_tp_shards();
    // HOTWORD-ROWS: LLAMA_HEAD_HOTWORD side file (no-op when unset). head2_state: 1 = the LLAMA_HEAD2 two-stage head is on,
    // 0 = off, -1 = unknown (no_alloc pass: its conditions are checked)
    void load_head_hotword(int head2_state);
    size_t drop_moe_bank_host_copies(); // arena bytes released

    // fork (PINHOST): direct expert buffer and its registration; both live in pimpl for the whole model/borrower lifetime
    const llama_ink_host_buffer * ink_host_buffer() const;
    std::shared_ptr<void> ink_host_pin() const;
    void ink_host_pin_set(std::shared_ptr<void> state) const;

    virtual void load_stats  (llama_model_loader & ml) = 0;
    virtual void load_hparams(llama_model_loader & ml) = 0;
    virtual void load_vocab  (llama_model_loader & ml) = 0;
    virtual bool load_tensors(llama_model_loader & ml) = 0; // returns false if cancelled by progress_callback

    // model must define these
    virtual void load_arch_hparams(llama_model_loader & ml) = 0;
    virtual void load_arch_tensors(llama_model_loader & ml) = 0;
    // fork (INKFLAGS): after the generic optional-tensor pass (.scale etc.), e.g. to re-share aliased layer slots
    virtual void load_arch_tensors_post(llama_model_loader & ml) { GGML_UNUSED(ml); }
    // fork (INKFLAGS): after the weights are loaded, e.g. to build derived weights with create_derived_tensor
    virtual void load_arch_data_post() {}
    // fork (INKB1): layer-major prompt of a looped model (LLAMA_INK_B1): the F32 rows per token of the carry its
    // one-visit graphs keep between visits (0 = the model has no one-visit graphs), and the cache slot of the visit at
    // graph position p
    virtual int32_t ink_b1_carry_rows() const { return 0; }
    virtual int32_t ink_b1_visit_slot(int32_t p) const { return p; }
    // fork (LOOPSPLIT): the physical layer whose weights cache slot il runs (il itself unless the slot repeats a looped
    // core layer). -sm layer splits the devices over the physical layers and puts each repeat slot (KV, graph) on the
    // device of the layer it repeats; read in load_tensors, after load_arch_hparams.
    virtual int32_t layer_weight_slot(int32_t il) const { return il; }
    // fork (LOOPSPLIT): while >= 0, create_tensor places block create_bid_from's weights on block create_bid_to's device
    // (a looped file's MTP block loads under its file index, which is also the first pass slot, but runs at slot n_layer)
    int32_t create_bid_from = -1;
    int32_t create_bid_to   = -1;
    virtual std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const = 0;

    // optional, runs after the scale pass
    virtual void post_arch_tensors(llama_model_loader &) {}

protected:
    llama_model_params params;

    // fork (INKFLAGS): a weight-usage tensor of its own buffer (kept by the model), for weights derived after loading
    ggml_tensor * create_derived_tensor(ggml_backend_buffer_type_t buft, ggml_type type, int64_t ne0, int64_t ne1, const char * name);

    struct impl;
    std::shared_ptr<impl> pimpl;
};

llama_model * llama_model_create(llm_arch arch, const llama_model_params & params);
llama_model * llama_model_create(llama_model_loader & ml, const llama_model_params & params);

// model must inherit from this
struct llama_model_base : public llama_model {
    friend struct llama_model;

    llama_model * model;
    llama_model_loader * ml = nullptr;
    const LLM_TN tn;

    // llama_model_loader is not yet defined at this point, so we will set it after construction
    const int TENSOR_DUPLICATED;
    const int TENSOR_NOT_REQUIRED;
    const int TENSOR_SKIP;
    const int TENSOR_SKIP_IF_VIRTUAL;
    const int TENSOR_ALLOW_RESHAPE;
    const int TENSOR_READ_LAZY;
    const int TENSOR_NO_SCALE;

    explicit llama_model_base(const llama_model_params & params);
    virtual ~llama_model_base() = default;

    ggml_tensor * create_tensor(llama_model_loader & ml, const LLM_TN_IMPL & tn, const std::initializer_list<int64_t> & ne, int flags);

    // [HILO] the proxy of a weight stored as .hi / .lo / .row_perm siblings, or nullptr when the file has no such split
    ggml_tensor * create_hilo_tensor(llama_model_loader & ml, const LLM_TN_IMPL & tn, const std::initializer_list<int64_t> & ne, int flags);

    // convenience overload of create_tensor that doesn't require llama_model_loader
    ggml_tensor * create_tensor(const LLM_TN_IMPL & tn, const std::initializer_list<int64_t> & ne, int flags);

    // helper: try merged gate_up_exps first, fall back to separate gate and up
    void create_tensor_gate_up_exps(llama_layer & layer, int bid, int64_t n_embd_,
                int64_t n_ff_, int64_t n_expert_, int flags);

    // helper: try to load merged qkv first, fall back to separate q, k, v
    void create_tensor_qkv(llama_layer & layer, int bid,
                int64_t n_embd_, int64_t n_embd_q_, int64_t n_embd_k_, int64_t n_embd_v_,
                int flags);

    // helper: tensor flags for a file that holds the trunk, the NextN layers, or both
    struct nextn_flags_t {
        int trunk; // TENSOR_NOT_REQUIRED when the file holds only the NextN layers
        int mtp;   // TENSOR_NOT_REQUIRED when the file holds only the trunk, TENSOR_SKIP when MTP is not loaded
    };
    nextn_flags_t nextn_flags(llama_model_loader & ml, llm_tensor trunk_probe = LLM_TENSOR_ATTN_NORM) const;

    // helper: read the prism.hadamard metadata and record which weights are folded
    void load_hparams_hadamard(llama_model_loader & ml);

    // helper: make the prism.hadamard rotation and sign tensors for the folded weights
    void load_tensors_hadamard();

    // helper: read the SWA pattern as one flag per layer, or as a period expanded by set_swa_pattern
    void load_swa_pattern(llama_model_loader & ml, uint32_t n_pattern, bool dense_first = false);

    void load_stats  (llama_model_loader & ml) override;
    void load_hparams(llama_model_loader & ml) override;
    void load_vocab  (llama_model_loader & ml) override;
    bool load_tensors(llama_model_loader & ml) override;
    void load_prec_policy(llama_model_loader & ml);

    // HYDRA (llama-hydra.cpp): read the policy before the buffers are allocated; make the card-1 weight copies after the load
    void hydra_setup();
    void hydra_make_twins();
    void hydra_pick_auto(const std::string & spec, std::vector<uint8_t> & dp);

    // model must define these
    void load_arch_hparams(llama_model_loader & ml) override = 0;
    void load_arch_tensors(llama_model_loader & ml) override = 0;
    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override = 0;
};

const char * llm_type_name(llm_type type);

// convenience macro for loading local variables for load_tensors() in llama_model_base
// note: cast to int64_t since we will use these for the tensor dimensions
#define LLAMA_LOAD_LOCALS \
    const int     n_layer        = hparams.n_layer();        GGML_UNUSED(n_layer); \
    const int     n_layer_all    = hparams.n_layer_all;      GGML_UNUSED(n_layer_all); \
    const int     n_layer_nextn  = hparams.n_layer_nextn;    GGML_UNUSED(n_layer_nextn); \
    const int64_t n_head         = hparams.n_head();         GGML_UNUSED(n_head); \
    const int64_t n_head_kv      = hparams.n_head_kv();      GGML_UNUSED(n_head_kv); \
    const int64_t n_embd         = hparams.n_embd;           GGML_UNUSED(n_embd); \
    const int64_t n_embd_k_gqa   = hparams.n_embd_k_gqa();   GGML_UNUSED(n_embd_k_gqa); \
    const int64_t n_embd_v_gqa   = hparams.n_embd_v_gqa();   GGML_UNUSED(n_embd_v_gqa); \
    const int64_t n_embd_head_k  = hparams.n_embd_head_k();  GGML_UNUSED(n_embd_head_k); \
    const int64_t n_embd_head_v  = hparams.n_embd_head_v();  GGML_UNUSED(n_embd_head_v); \
    const int64_t n_ff           = hparams.n_ff();           GGML_UNUSED(n_ff); \
    const int64_t n_embd_gqa     = n_embd_v_gqa;             GGML_UNUSED(n_embd_gqa); \
    const int64_t n_vocab        = vocab.n_tokens();         GGML_UNUSED(n_vocab); \
    const int64_t n_token_types  = vocab.n_token_types();    GGML_UNUSED(n_token_types); \
    const int64_t n_rot          = hparams.n_rot();          GGML_UNUSED(n_rot); \
    const int64_t n_expert       = hparams.n_expert;         GGML_UNUSED(n_expert); \
    const int64_t n_expert_used  = hparams.n_expert_used();  GGML_UNUSED(n_expert_used); \
    const int64_t n_ctx_train    = hparams.n_ctx_train;      GGML_UNUSED(n_ctx_train);

// For internal test use
// TODO: remove
const std::vector<std::pair<std::string, ggml_tensor *>> & llama_internal_get_tensor_map(const llama_model * model);

// fork (NANODEF): the Mistral 5 Nano 95B-A7B variant of the NemoChonk arch (4 indexer heads; Flash has 8; unknown variants fail closed). The ONE
// predicate behind every Nano-only default (ONEGRAPH auto load, ub ceiling with host experts, cache reserve floor); llama_model_is_nano() in llama-ext.h
static inline bool llama_arch_is_nano(llm_arch arch, uint32_t indexer_n_head) {
    return arch == LLM_ARCH_NEMOCHONK && indexer_n_head == 4;
}
