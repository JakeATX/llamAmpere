#include "../llama-head-tiers.h"
#include "models.h"
#include "llama-hydra.h"
#include "ggml-tree1seq.h"
#include "llama-impl.h"
#include "llama-lsa.h"
#include "llama-split-buft.h"
#include "llama-kv-tier.h"
#include "llama-memory-hybrid-idx.h"
#include "llama-memory-recurrent.h"
#include "llama-moe-bucket.h"
#include "llama-moe-cache.h"
#include "llama-ink-stream.h"
#include "llama-mtp-chain-sample.h"
#include "llama-ple-prefetch.h"
#include "llama-ple-cache.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cinttypes>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <thread>
#include <vector>

// bad metadata must be catchable: GGML_ASSERT aborts the whole process
static void qwen4exp_require_nonzero(const llama_model_loader & ml, llm_kv kid, uint32_t value) {
    if (value == 0) {
        throw std::runtime_error(format("%s must be greater than zero, got %u", ml.llm_kv(kid).c_str(), value));
    }
}

// get_arr() copies a short array as-is, leaving a zero tail the n-gram hash silently drops
static void qwen4exp_require_arr_len(llama_model_loader & ml, llm_kv kid, uint32_t n_min) {
    uint32_t n_arr = 0;
    ml.get_arr_n(kid, n_arr, true);
    if (n_arr < n_min) {
        throw std::runtime_error(format("%s has %u entries, but at least %u are required",
                                        ml.llm_kv(kid).c_str(), n_arr, n_min));
    }
}

void llama_model_qwen4exp::load_arch_hparams(llama_model_loader & ml) {
    ml.get_key_or_arr(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, hparams.n_ff_exp_arr, hparams.n_layer_all, false);
    ml.get_key(LLM_KV_EXPERT_SHARED_FEED_FORWARD_LENGTH, hparams.n_ff_shexp, false);
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS,       hparams.f_norm_rms_eps);

    ml.get_key_or_arr(LLM_KV_ROPE_DIMENSION_SECTIONS,    hparams.rope_sections, 4, true);

    ml.get_key(LLM_KV_SSM_CONV_KERNEL,    hparams.ssm_d_conv);
    ml.get_key(LLM_KV_SSM_INNER_SIZE,     hparams.ssm_d_inner);
    ml.get_key(LLM_KV_SSM_STATE_SIZE,     hparams.ssm_d_state);
    ml.get_key(LLM_KV_SSM_TIME_STEP_RANK, hparams.ssm_dt_rank);
    ml.get_key(LLM_KV_SSM_GROUP_COUNT,    hparams.ssm_n_group);
    qwen4exp_require_nonzero(ml, LLM_KV_SSM_CONV_KERNEL,    hparams.ssm_d_conv);
    qwen4exp_require_nonzero(ml, LLM_KV_SSM_INNER_SIZE,     hparams.ssm_d_inner);
    qwen4exp_require_nonzero(ml, LLM_KV_SSM_STATE_SIZE,     hparams.ssm_d_state);
    qwen4exp_require_nonzero(ml, LLM_KV_SSM_TIME_STEP_RANK, hparams.ssm_dt_rank);
    qwen4exp_require_nonzero(ml, LLM_KV_SSM_GROUP_COUNT,    hparams.ssm_n_group);

    // Legacy Flash-Next GGUFs omit output_gate_type and expect "sigmoid"; HF converters write the resolved value explicitly.
    std::string output_gate_type = "sigmoid";
    ml.get_key(LLM_KV_SSM_OUTPUT_GATE_TYPE, output_gate_type, false);
    if (output_gate_type == "silu") {
        hparams.ssm_output_gate_silu = true;
    } else if (output_gate_type == "sigmoid") {
        hparams.ssm_output_gate_silu = false;
    } else {
        throw std::runtime_error(format("unsupported qwen4exp output_gate_type: %s", output_gate_type.c_str()));
    }

    // HC; low_rank is qwen4exp-specific, DeepSeek-V4 leaves it absent (full rank)
    ml.get_key(LLM_KV_HYPER_CONNECTION_COUNT,    hparams.dsv4_hc_mult);
    ml.get_key(LLM_KV_HYPER_CONNECTION_LOW_RANK, hparams.hc_low_rank);
    // a count of 1 has nothing to mix: transformers configuration_qwen4_exp.py:196, vLLM
    // config.py:49 and SGLang configs/qwen4_exp.py:38 all raise on hc_count <= 1
    if (hparams.dsv4_hc_mult <= 1) {
        throw std::runtime_error(format("%s must be greater than one, got %u",
                                        ml.llm_kv(LLM_KV_HYPER_CONNECTION_COUNT).c_str(), hparams.dsv4_hc_mult));
    }
    qwen4exp_require_nonzero(ml, LLM_KV_HYPER_CONNECTION_LOW_RANK, hparams.hc_low_rank);
    hparams.n_embd_nextn_impl = hparams.dsv4_hc_mult * hparams.n_embd;
    hparams.n_embd_out_impl   = 0;

    if (ml.get_key(LLM_KV_ATTENTION_INDEXER_HEAD_COUNT, hparams.indexer_n_head, false)) {
        ml.get_key(LLM_KV_ATTENTION_INDEXER_KEY_LENGTH, hparams.indexer_head_size);
        ml.get_key(LLM_KV_ATTENTION_INDEXER_TOP_K,      hparams.indexer_top_k);
        qwen4exp_require_nonzero(ml, LLM_KV_ATTENTION_INDEXER_HEAD_COUNT, hparams.indexer_n_head);
        qwen4exp_require_nonzero(ml, LLM_KV_ATTENTION_INDEXER_KEY_LENGTH, hparams.indexer_head_size);
        qwen4exp_require_nonzero(ml, LLM_KV_ATTENTION_INDEXER_TOP_K,      hparams.indexer_top_k);
        ml.get_key_or_arr(LLM_KV_ATTENTION_COMPRESS_RATIOS, hparams.dsv4_compress_ratios, hparams.n_layer_all, false);
    } else {
        hparams.indexer_n_head    = 0;
        hparams.indexer_head_size = 0;
        hparams.indexer_top_k     = 0;
        hparams.dsv4_compress_ratios.fill(0);
    }

    // QSA pools the indexer keys of blocks of compress_ratio cells, one block size for the whole model
    hparams.indexer_kpool = 0;
    for (uint32_t il = 0; il < hparams.n_layer_all; ++il) {
        const uint32_t r = hparams.dsv4_compress_ratios[il];
        if (r == 0) {
            continue;
        }
        if (hparams.indexer_kpool != 0 && r != hparams.indexer_kpool) {
            throw std::runtime_error(format("QSA layers must share one compress ratio, got %u and %u", hparams.indexer_kpool, r));
        }
        hparams.indexer_kpool = r;
    }
    if (hparams.indexer_kpool == 1 || (hparams.indexer_kpool > 0 && hparams.indexer_top_k % hparams.indexer_kpool != 0)) {
        throw std::runtime_error(format("QSA needs a compress ratio above 1 that divides the budget, got %u and %u",
                                        hparams.indexer_kpool, hparams.indexer_top_k));
    }
    // the reference groups the visible tokens in cache order and always keeps the tail
    hparams.indexer_kpool_row         = 2; // raw key | pooled key
    hparams.indexer_kpool_by_order    = true;
    hparams.indexer_kpool_select_tail = true;

    // PLE n-gram hash embeddings; if the key group is absent every field stays zero
    hparams.is_ple_impl.reset();
    hparams.ple_n_heads = 0;

    uint32_t n_ple = 0;
    ml.get_arr_n(LLM_KV_PLE_LAYERS, n_ple, false);
    if (n_ple > 0) {
        std::vector<uint32_t> ple_layers;
        ml.get_arr(LLM_KV_PLE_LAYERS, ple_layers);
        if (n_ple != 1) {
            // hparams holds one set of hash constants, so several PLE modules cannot be represented
            throw std::runtime_error(format("%s lists %u layers, but only one PLE layer is supported",
                                            ml.llm_kv(LLM_KV_PLE_LAYERS).c_str(), n_ple));
        }
        for (uint32_t il : ple_layers) {
            if (il >= hparams.n_layer_all) {
                throw std::runtime_error(format("PLE layer %u is out of range", il));
            }
            hparams.is_ple_impl.set(il);
        }

        ml.get_key(LLM_KV_PLE_NGRAM_SIZE,      hparams.ple_ngram_size);
        ml.get_key(LLM_KV_PLE_HEADS_PER_NGRAM, hparams.ple_heads_per_ngram);
        ml.get_key(LLM_KV_PLE_CONV_KERNEL,     hparams.ple_conv_kernel);
        ml.get_key(LLM_KV_PLE_EOS_TOKEN_ID,    hparams.ple_eos_token_id);
        // optional: files written before this key fall back to the EOS token
        ml.get_key(LLM_KV_PLE_IMAGE_TOKEN_ID,  hparams.ple_image_token_id, false);
        ml.get_key(LLM_KV_EMBEDDING_LENGTH_PER_LAYER, hparams.n_embd_per_layer);
        qwen4exp_require_nonzero(ml, LLM_KV_PLE_CONV_KERNEL,             hparams.ple_conv_kernel);
        qwen4exp_require_nonzero(ml, LLM_KV_EMBEDDING_LENGTH_PER_LAYER,  hparams.n_embd_per_layer);

        if (hparams.ple_ngram_size < 2 || hparams.ple_ngram_size > LLAMA_MAX_PLE_NGRAM) {
            throw std::runtime_error(format("PLE n-gram size %u is out of range", hparams.ple_ngram_size));
        }
        const uint64_t ple_n_heads_u64 = (uint64_t) (hparams.ple_ngram_size - 1) * hparams.ple_heads_per_ngram;
        if (ple_n_heads_u64 == 0 || ple_n_heads_u64 > LLAMA_MAX_PLE_HEADS) {
            throw std::runtime_error(format("PLE head count %" PRIu64 " is out of range", ple_n_heads_u64));
        }
        hparams.ple_n_heads  = (uint32_t) ple_n_heads_u64;
        hparams.ple_head_dim = hparams.n_embd_per_layer;
        hparams.ple_embd_token = hparams.ple_image_token_id != 0
            ? (llama_token) hparams.ple_image_token_id
            : (llama_token) hparams.ple_eos_token_id;

        qwen4exp_require_arr_len(ml, LLM_KV_PLE_LAYER_MULTIPLIERS, hparams.ple_ngram_size);
        qwen4exp_require_arr_len(ml, LLM_KV_PLE_HEAD_OFFSETS,      hparams.ple_n_heads);
        qwen4exp_require_arr_len(ml, LLM_KV_PLE_HEAD_VOCAB_SIZES,  hparams.ple_n_heads);

        ml.get_arr(LLM_KV_PLE_LAYER_MULTIPLIERS, hparams.ple_layer_multipliers);

        // the file stores the head ranges as uint64, so read at that width and narrow to the int32 the gather uses
        std::array<uint64_t, LLAMA_MAX_PLE_HEADS> head_offsets     = {};
        std::array<uint64_t, LLAMA_MAX_PLE_HEADS> head_vocab_sizes = {};
        ml.get_arr(LLM_KV_PLE_HEAD_OFFSETS,     head_offsets);
        ml.get_arr(LLM_KV_PLE_HEAD_VOCAB_SIZES, head_vocab_sizes);
        for (uint32_t h = 0; h < hparams.ple_n_heads; ++h) {
            if (head_vocab_sizes[h] == 0 ||
                head_offsets[h]     > INT32_MAX ||
                head_vocab_sizes[h] > INT32_MAX ||
                head_offsets[h] + head_vocab_sizes[h] > INT32_MAX) {
                throw std::runtime_error(format("PLE head %u range does not fit the int32 row index", h));
            }
            hparams.ple_head_offsets[h]     = (uint32_t) head_offsets[h];
            hparams.ple_head_vocab_sizes[h] = (uint32_t) head_vocab_sizes[h];
        }

        // each head owns its own rows; overlap means corrupt metadata (e.g. values rounded to bf16 by the converter)
        for (uint32_t a = 0; a < hparams.ple_n_heads; ++a) {
            for (uint32_t b = a + 1; b < hparams.ple_n_heads; ++b) {
                if (head_offsets[a] < head_offsets[b] + head_vocab_sizes[b] &&
                    head_offsets[b] < head_offsets[a] + head_vocab_sizes[a]) {
                    throw std::runtime_error(format(
                        "PLE heads %u and %u have overlapping row ranges [%" PRIu64 ", %" PRIu64 ") and [%" PRIu64 ", %" PRIu64 "); "
                        "the PLE metadata is corrupt (integers rounded through a float type during conversion?)",
                        a, b, head_offsets[a], head_offsets[a] + head_vocab_sizes[a],
                        head_offsets[b], head_offsets[b] + head_vocab_sizes[b]));
                }
            }
        }
    }

    // linear attention everywhere except every full_attention_interval-th layer
    if (!ml.get_key_or_arr(LLM_KV_ATTENTION_RECURRENT_LAYERS, hparams.is_recr_impl, hparams.n_layer_all, false)) {
        uint32_t full_attn_interval = 4;
        ml.get_key(LLM_KV_FULL_ATTENTION_INTERVAL, full_attn_interval, false);
        qwen4exp_require_nonzero(ml, LLM_KV_FULL_ATTENTION_INTERVAL, full_attn_interval);
        for (uint32_t i = 0; i < hparams.n_layer_all; ++i) {
            hparams.is_recr_impl[i] = (i < hparams.n_layer()) && ((i + 1) % full_attn_interval != 0);
        }
    }

    // the PLE conv history is a row of the recurrent cache, which linear layers alone have
    for (uint32_t i = 0; i < hparams.n_layer_all; ++i) {
        if (hparams.is_ple(i) && !hparams.is_recr(i)) {
            throw std::runtime_error(format("PLE layer %u is not a linear attention layer", i));
        }
    }

    if (hparams.n_expert > 0) {
        switch (hparams.n_layer()) {
            case 40: type = LLM_TYPE_35B_A3B; break;
            case 48: type = LLM_TYPE_A3B; break;
            default: type = LLM_TYPE_UNKNOWN;
        }
    } else {
        switch (hparams.n_layer()) {
            case 64: type = LLM_TYPE_27B; break;
            default: type = LLM_TYPE_UNKNOWN;
        }
    }

    // fork (LOOPQFN): looped core, opt-in by the loop keys (LLAMA_LOOP_ADAPTER merges them in); without them nothing
    // below runs.
    // Looped Qwen3.8 Flash-Next loop support ported from alesha-pro's looped-qwen4exp work (MIT), adapter: https://huggingface.co/alesha-pro/Looped-Qwen3.8-Flash-Next. Loop design: Jason Titus.
    if (ml.get_key(LLM_KV_LOOP_START, loop_start, false)) {
        ml.get_key(LLM_KV_LOOP_END,              loop_end);
        ml.get_key(LLM_KV_LOOP_COUNT,            loop_T);
        ml.get_key(LLM_KV_LOOP_MAX_PASSES,       loop_max_passes);
        ml.get_key(LLM_KV_LOOP_N_COMBO,          loop_n_combo);
        ml.get_key(LLM_KV_LOOP_CODA_LORA_LAYERS, loop_coda_n);
        ml.get_key(LLM_KV_LOOP_CD_OMEGA,         loop_cd_omega,     false);
        // loop design and adapter: Jason Titus (loopedqwen, MIT)
        ml.get_key(LLM_KV_LOOP_DELTA_RMS_MATCH,  loop_delta_rms,    false);
        ml.get_key(LLM_KV_LOOP_LORA,             loop_lora_on,      false);
        loop_n_mixer = loop_end - loop_start;
        ml.get_key(LLM_KV_LOOP_MIXERS,           loop_n_mixer,      false);
        if (const char * e = getenv("LLAMA_LOOP_PASSES"); e && *e) {
            loop_T = (uint32_t) atoi(e);
        }
        loop_n_phys = (int) hparams.n_layer();
        bool ple_in_loop = false;
        for (int il = (int) loop_start; il < loop_n_phys; ++il) {
            ple_in_loop = ple_in_loop || hparams.is_ple(il);
        }
        // the reference runs PLE in the prelude only, so a PLE layer at or after the core has no defined loop
        if (loop_T < 1 || loop_T > loop_max_passes || loop_n_combo != loop_max_passes*(loop_max_passes - 1)/2 ||
                !loop_start || loop_start >= loop_end || loop_end + loop_coda_n > (uint32_t) loop_n_phys ||
                hparams.n_layer_nextn > 1 || ple_in_loop || (loop_T > 1 && loop_cd_omega != 0.0f)) {
            // LoopCD (omega != 0) is not ported: the reference gates it per token with an outlier guard
            throw std::runtime_error(format("qwen4exp loop: invalid core [%u, %u), T = %u (max %u), %u combos, coda %u, "
                    "%u nextn layers, PLE in the loop %d, LoopCD omega %g (only 0)", loop_start, loop_end, loop_T,
                    loop_max_passes, loop_n_combo, loop_coda_n, hparams.n_layer_nextn, (int) ple_in_loop, loop_cd_omega));
        }
        const uint32_t n_core = loop_end - loop_start;
        const uint32_t n_slot = hparams.n_layer_all + (loop_T - 1)*n_core;
        if (n_slot > LLAMA_MAX_LAYERS) {
            throw std::runtime_error(format("qwen4exp loop: %u cache slots exceed the maximum of %d", n_slot, LLAMA_MAX_LAYERS));
        }
        LLAMA_LOG_WARN("%s: [LOOPQFN] looped core [%u, %u) x %u passes, coda LoRA %u layers, %u slots\n",
                __func__, loop_start, loop_end, loop_T, loop_T > 1 ? loop_coda_n : 0, loop_T > 1 ? n_slot : hparams.n_layer_all);
        // fork (LOOPQ4): what each extra pass adds per sequence (KV grows with the context, the recurrent states do not)
        uint32_t n_core_attn = 0, n_attn = 0;
        for (int il = 0; il < loop_n_phys; ++il) {
            const bool attn = !hparams.is_recr(il);
            n_attn      += attn ? 1 : 0;
            n_core_attn += attn && il >= (int) loop_start && il < (int) loop_end ? 1 : 0;
        }
        LLAMA_LOG_WARN("%s: [LOOPQ4] each extra pass adds %u attention layers with KV (+%u%% of %u trunk attention layers) and %u recurrent states\n",
                __func__, n_core_attn, 100*n_core_attn/std::max(1u, n_attn), n_attn, n_core - n_core_attn);
        // loop design and adapter: Jason Titus (loopedqwen, MIT)
        LLAMA_LOG_WARN("%s: [LOOPQ4B] loop adapter: delta_rms_match %d, cross-pass mixer on %u of %u core layers, LoRA %s, default %u passes (LLAMA_LOOP_PASSES)\n",
                __func__, (int) loop_delta_rms, loop_n_mixer, n_core, loop_lora_on ? "on" : "none (all B zero)", loop_T);
        if (loop_T > 1) {
            // move the MTP block's per-layer values to its new slot n_layer(), then fill the pass slots from the core
            if (hparams.n_layer_nextn) {
                loop_copy_slot((int) n_slot - 1, loop_n_phys);
            }
            hparams.n_layer_all = n_slot;
            n_layer_loop_slots = (loop_T - 1)*n_core;
            for (int il = loop_n_phys; il < (int) hparams.n_layer(); ++il) {
                loop_copy_slot(il, loop_phys(il));
            }
        }
    }
}

void llama_model_qwen4exp::loop_copy_slot(int dst, int src) {
    hparams.n_head_arr[dst]           = hparams.n_head_arr[src];
    hparams.n_head_kv_arr[dst]        = hparams.n_head_kv_arr[src];
    hparams.n_ff_arr[dst]             = hparams.n_ff_arr[src];
    hparams.n_ff_exp_arr[dst]         = hparams.n_ff_exp_arr[src];
    hparams.n_expert_used_arr[dst]    = hparams.n_expert_used_arr[src];
    hparams.is_swa_impl[dst]          = hparams.is_swa_impl[src];
    hparams.attn_mode_impl[dst]       = hparams.attn_mode_impl[src];
    hparams.lsa_far_bias_impl[dst]    = hparams.lsa_far_bias_impl[src];
    hparams.is_recr_impl[dst]         = hparams.is_recr_impl[src];
    hparams.is_indexer_full_impl[dst] = hparams.is_indexer_full_impl[src];
    hparams.dsv4_compress_ratios[dst] = hparams.dsv4_compress_ratios[src];
    hparams.swiglu_clamp_exp[dst]     = hparams.swiglu_clamp_exp[src];
    hparams.swiglu_clamp_shexp[dst]   = hparams.swiglu_clamp_shexp[src];
    hparams.swiglu_clamp[dst]         = hparams.swiglu_clamp[src];
    hparams.is_ple_impl[dst]          = hparams.is_ple_impl[src];
}

void llama_model_qwen4exp::load_arch_tensors(llama_model_loader & ml) {
    LLAMA_LOAD_LOCALS;

    const int64_t hc     = hparams.dsv4_hc_mult;
    const int64_t hc_dim = hc * n_embd;
    const int64_t hc_lr  = hparams.hc_low_rank;

    const auto nf = nextn_flags(ml, LLM_TENSOR_HC_ATTN_NORM);
    const int trunk_flags = nf.trunk;
    const int mtp_flags   = nf.mtp;

    tok_embd = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), { n_embd, n_vocab }, trunk_flags);

    // there is no output_norm: the final hyper-connection mixer carries it
    // the gammas load as [n_embd, hc] so the grouped norm multiplies them without a graph reshape
    hc_head_norm = create_tensor(tn(LLM_TENSOR_HC_HEAD_NORM, "weight"), { n_embd, hc }, trunk_flags | TENSOR_ALLOW_RESHAPE);
    hc_head_down = create_tensor(tn(LLM_TENSOR_HC_HEAD_DOWN, "weight"), { hc_dim, hc_lr }, trunk_flags);
    hc_head_up   = create_tensor(tn(LLM_TENSOR_HC_HEAD_UP,   "weight"), { hc_lr, hc_dim }, trunk_flags);

    // [HEADTIERS] frequency-tiered output head (output_tier0..2 + output_tier_map, no output.weight) loads only with LLAMA_HEAD_TIERS=1
    const bool tiered = ml.get_tensor_meta(tn(LLM_TENSOR_OUTPUT_TIER_MAP).str().c_str()) != nullptr;
    if (tiered && !llama_head_tiers_enabled()) {
        throw std::runtime_error("qwen4exp: this file has a frequency-tiered output head (output_tier*); load it with LLAMA_HEAD_TIERS=1");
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
            throw std::runtime_error("qwen4exp: tiered output head needs output_tier0 and an I32 output_tier_map covering the vocabulary");
        }
        LLAMA_LOG_INFO("%s: [HEADTIERS] qwen4exp output head in %d tier(s): %s%s%s (%lld rows)\n", __func__,
                       output_tier[2] ? 3 : output_tier[1] ? 2 : 1, ggml_type_name(output_tier[0]->type),
                       output_tier[1] ? (std::string("/") + ggml_type_name(output_tier[1]->type)).c_str() : "",
                       output_tier[2] ? (std::string("/") + ggml_type_name(output_tier[2]->type)).c_str() : "", (long long) n_rows);
    } else {
        output = create_tensor(tn(LLM_TENSOR_OUTPUT, "weight"), { n_embd, n_vocab }, TENSOR_NOT_REQUIRED);
        if (output == NULL && tok_embd != NULL) {
            output = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), { n_embd, n_vocab }, TENSOR_DUPLICATED);
        }
    }

    // flat [ple_head_dim, n_rows] gather target
    if (hparams.ple_n_heads > 0) {
        // the head ranges are what the gather indexes, so they set the minimum row count
        int64_t ple_rows = 0;
        for (uint32_t h = 0; h < hparams.ple_n_heads; ++h) {
            ple_rows = std::max(ple_rows, (int64_t) hparams.ple_head_offsets[h] + hparams.ple_head_vocab_sizes[h]);
        }

        // the converter pads the table; a model synthesised from metadata has no tensor to ask
        const std::string ple_name = tn(LLM_TENSOR_PER_LAYER_TOKEN_EMBD, "weight").str();
        if (const auto * ple_w = ml.get_weight(ple_name.c_str())) {
            if (ple_w->tensor->ne[1] < ple_rows) {
                throw std::runtime_error(format("%s has %" PRId64 " rows, too few for the PLE head ranges (%" PRId64 ")",
                                                ple_name.c_str(), ple_w->tensor->ne[1], ple_rows));
            }
            ple_rows = ple_w->tensor->ne[1];
        } else {
            // a safetensors directory has no GGUF weight, but its n-gram shards are padded the same way
            // (summed shard rows exceed the head ranges): follow the source table, or the shape check
            // refuses the model ("dimension 1 is 160003584, expected 160003086", issue #242)
            ggml_type ple_type = GGML_TYPE_COUNT;
            std::array<int64_t, GGML_MAX_DIMS> ple_ne{};
            if (ml.get_tensor_info(ple_name.c_str(), ple_type, ple_ne) && ple_ne[1] > ple_rows) {
                ple_rows = ple_ne[1];
            }
        }

        per_layer_tok_embd = create_tensor(tn(LLM_TENSOR_PER_LAYER_TOKEN_EMBD, "weight"),
                                           { hparams.ple_head_dim, ple_rows }, TENSOR_READ_LAZY);
        per_layer_tok_embd_s = create_tensor(tn(LLM_TENSOR_PER_LAYER_TOKEN_EMBD, "scale"), { 1 }, TENSOR_NOT_REQUIRED);
        if (per_layer_tok_embd_s && per_layer_tok_embd_s->type != GGML_TYPE_F32) {
            throw std::runtime_error(format("%s must be f32", per_layer_tok_embd_s->name));
        }
        // exllamav3 n-gram tables are stored with a per-hash-head mean removed; the importer exposes it as this tensor.
        // A GGUF table is the original table and has none. Without it every gathered row is short by that mean (GH244).
        per_layer_tok_embd_b = create_tensor(tn(LLM_TENSOR_PER_LAYER_TOKEN_EMBD, "bias"),
                                             { hparams.ple_head_dim, (int64_t) hparams.ple_n_heads }, TENSOR_NOT_REQUIRED);
        if (per_layer_tok_embd_b && per_layer_tok_embd_b->type != GGML_TYPE_F32) {
            throw std::runtime_error(format("%s must be f32", per_layer_tok_embd_b->name));
        }
    }

    auto load_block = [&](int il, int flags) {
        auto & layer = layers[il];

        const int64_t n_ff_exp   = hparams.n_ff_exp() ? hparams.n_ff_exp() : n_ff / std::max<int64_t>(n_expert_used, 1);
        const int64_t n_ff_shexp = hparams.n_ff_shexp ? hparams.n_ff_shexp : n_ff;

        const int64_t head_k_dim = hparams.ssm_d_state;
        const int64_t head_v_dim = hparams.ssm_d_state;
        const int64_t n_k_heads  = hparams.ssm_n_group;
        const int64_t n_v_heads  = hparams.ssm_dt_rank;
        const int64_t key_dim    = head_k_dim * n_k_heads;
        const int64_t value_dim  = head_v_dim * n_v_heads;
        const int64_t conv_dim   = key_dim * 2 + value_dim;

        // matmuls that read the same input: try the merged [a | b] weight the converter writes, else the separate ones
        auto create_merged = [&](llm_tensor t_merged, llm_tensor t_a, llm_tensor t_b, int64_t n_in, int64_t n_a, int64_t n_b,
                ggml_tensor *& merged, ggml_tensor *& a, ggml_tensor *& b) {
            if (flags & TENSOR_SKIP) {
                const int skip = TENSOR_NOT_REQUIRED | TENSOR_SKIP;
                create_tensor(tn(t_merged, "weight", il), { n_in, n_a + n_b }, skip | TENSOR_SKIP_IF_VIRTUAL);
                create_tensor(tn(t_a,      "weight", il), { n_in, n_a },       skip);
                create_tensor(tn(t_b,      "weight", il), { n_in, n_b },       skip);
                return;
            }
            merged = create_tensor(tn(t_merged, "weight", il), { n_in, n_a + n_b }, flags | TENSOR_NOT_REQUIRED | TENSOR_SKIP_IF_VIRTUAL);
            if (!merged) {
                a = create_tensor(tn(t_a, "weight", il), { n_in, n_a }, flags);
                b = create_tensor(tn(t_b, "weight", il), { n_in, n_b }, flags);
            }
        };

        // two HC modules per layer: before the token mixer, before the MoE
        layer.hc_attn_norm   = create_tensor(tn(LLM_TENSOR_HC_ATTN_NORM,   "weight", il), { n_embd, hc }, flags | TENSOR_ALLOW_RESHAPE);
        layer.hc_attn_up     = create_tensor(tn(LLM_TENSOR_HC_ATTN_UP,     "weight", il), { hc_lr, hc_dim }, flags);
        create_merged(LLM_TENSOR_HC_ATTN_DOWN_INJECT, LLM_TENSOR_HC_ATTN_DOWN, LLM_TENSOR_HC_ATTN_INJECT, hc_dim, hc_lr, hc,
                layer.hc_attn_down_inject, layer.hc_attn_down, layer.hc_attn_inject);
        layer.hc_ffn_norm    = create_tensor(tn(LLM_TENSOR_HC_FFN_NORM,    "weight", il), { n_embd, hc }, flags | TENSOR_ALLOW_RESHAPE);
        layer.hc_ffn_up      = create_tensor(tn(LLM_TENSOR_HC_FFN_UP,      "weight", il), { hc_lr, hc_dim }, flags);
        create_merged(LLM_TENSOR_HC_FFN_DOWN_INJECT, LLM_TENSOR_HC_FFN_DOWN, LLM_TENSOR_HC_FFN_INJECT, hc_dim, hc_lr, hc,
                layer.hc_ffn_down_inject, layer.hc_ffn_down, layer.hc_ffn_inject);

        if (!hparams.is_recr(il)) {
            // full attention: wq holds [q|gate] interleaved per head
            create_tensor_qkv(layer, il, n_embd, n_embd_head_k * n_head * 2, n_embd_k_gqa, n_embd_v_gqa, flags);
            layer.wo = create_tensor(tn(LLM_TENSOR_ATTN_OUT, "weight", il), { n_embd_head_k * n_head, n_embd }, flags);

            layer.attn_q_norm = create_tensor(tn(LLM_TENSOR_ATTN_Q_NORM, "weight", il), { n_embd_head_k }, flags);
            layer.attn_k_norm = create_tensor(tn(LLM_TENSOR_ATTN_K_NORM, "weight", il), { n_embd_head_k }, flags);

            if (hparams.indexer_head_size > 0) {
                const int64_t idx_dim = hparams.indexer_head_size;
                const int idx_flags = hparams.dsv4_compress_ratios[il] == 0 ? (flags | TENSOR_NOT_REQUIRED | TENSOR_SKIP) : flags;
                layer.index_q_proj = create_tensor(tn(LLM_TENSOR_INDEXER_Q_PROJ, "weight", il), { n_embd, hparams.indexer_n_head * idx_dim }, idx_flags);
                layer.index_k_proj = create_tensor(tn(LLM_TENSOR_INDEXER_K_PROJ, "weight", il), { n_embd, idx_dim }, idx_flags);
                layer.index_q_norm = create_tensor(tn(LLM_TENSOR_INDEXER_Q_NORM, "weight", il), { idx_dim }, idx_flags);
                layer.index_k_norm = create_tensor(tn(LLM_TENSOR_INDEXER_K_NORM, "weight", il), { idx_dim }, idx_flags);
            }
        } else {
            create_merged(LLM_TENSOR_ATTN_QKV_GATE, LLM_TENSOR_ATTN_QKV, LLM_TENSOR_ATTN_GATE, n_embd, key_dim * 2 + value_dim, value_dim,
                    layer.wqkv_z, layer.wqkv, layer.wqkv_gate);
            layer.ssm_conv1d = create_tensor(tn(LLM_TENSOR_SSM_CONV1D, "weight", il), { hparams.ssm_d_conv, conv_dim }, flags);
            layer.ssm_dt     = create_tensor(tn(LLM_TENSOR_SSM_DT,     "bias",   il), { hparams.ssm_dt_rank }, flags);
            layer.ssm_a      = create_tensor(tn(LLM_TENSOR_SSM_A_NOSCAN,         il), { hparams.ssm_dt_rank }, flags);
            create_merged(LLM_TENSOR_SSM_BETA_ALPHA_CAT, LLM_TENSOR_SSM_BETA, LLM_TENSOR_SSM_ALPHA, n_embd, n_v_heads, n_v_heads,
                    layer.ssm_beta_alpha_cat, layer.ssm_beta, layer.ssm_alpha);
            layer.ssm_norm   = create_tensor(tn(LLM_TENSOR_SSM_NORM,   "weight", il), { head_v_dim }, flags);
            layer.ssm_out    = create_tensor(tn(LLM_TENSOR_SSM_OUT,    "weight", il), { value_dim, n_embd }, flags);
        }

        if (hparams.is_ple(il)) {
            layer.ple_key        = create_tensor(tn(LLM_TENSOR_PLE_KEY,        "weight", il), { n_embd, hc_dim }, flags);
            layer.ple_value      = create_tensor(tn(LLM_TENSOR_PLE_VALUE,      "weight", il), { n_embd, n_embd }, flags);
            layer.ple_norm_key   = create_tensor(tn(LLM_TENSOR_PLE_NORM_KEY,   "weight", il), { n_embd, hc }, flags | TENSOR_ALLOW_RESHAPE);
            layer.ple_norm_query = create_tensor(tn(LLM_TENSOR_PLE_NORM_QUERY, "weight", il), { n_embd, hc }, flags | TENSOR_ALLOW_RESHAPE);
            layer.ple_norm_conv  = create_tensor(tn(LLM_TENSOR_PLE_NORM_CONV,  "weight", il), { n_embd, hc }, flags | TENSOR_ALLOW_RESHAPE);
            layer.ple_conv1d     = create_tensor(tn(LLM_TENSOR_PLE_CONV1D,     "weight", il), { hparams.ple_conv_kernel, hc_dim }, flags | TENSOR_ALLOW_RESHAPE);
        }

        if (n_expert == 0) {
            layer.ffn_gate = create_tensor(tn(LLM_TENSOR_FFN_GATE, "weight", il), { n_embd, hparams.n_ff(il) }, flags);
            layer.ffn_up   = create_tensor(tn(LLM_TENSOR_FFN_UP,   "weight", il), { n_embd, hparams.n_ff(il) }, flags);
            layer.ffn_down = create_tensor(tn(LLM_TENSOR_FFN_DOWN, "weight", il), { hparams.n_ff(il), n_embd }, flags);
            return;
        }

        layer.ffn_gate_inp = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP, "weight", il), { n_embd, n_expert }, flags);
        static const llm_tensor k_gt_b[LLAMA_MOE_MAX_BUCKETS] = {
            LLM_TENSOR_FFN_GATE_EXPS_B0, LLM_TENSOR_FFN_GATE_EXPS_B1, LLM_TENSOR_FFN_GATE_EXPS_B2, LLM_TENSOR_FFN_GATE_EXPS_B3,
            LLM_TENSOR_FFN_GATE_EXPS_B4, LLM_TENSOR_FFN_GATE_EXPS_B5, LLM_TENSOR_FFN_GATE_EXPS_B6, LLM_TENSOR_FFN_GATE_EXPS_B7,
        };
        static const llm_tensor k_up_b[LLAMA_MOE_MAX_BUCKETS] = {
            LLM_TENSOR_FFN_UP_EXPS_B0, LLM_TENSOR_FFN_UP_EXPS_B1, LLM_TENSOR_FFN_UP_EXPS_B2, LLM_TENSOR_FFN_UP_EXPS_B3,
            LLM_TENSOR_FFN_UP_EXPS_B4, LLM_TENSOR_FFN_UP_EXPS_B5, LLM_TENSOR_FFN_UP_EXPS_B6, LLM_TENSOR_FFN_UP_EXPS_B7,
        };
        static const llm_tensor k_gu_b[LLAMA_MOE_MAX_BUCKETS] = {
            LLM_TENSOR_FFN_GATE_UP_EXPS_B0, LLM_TENSOR_FFN_GATE_UP_EXPS_B1, LLM_TENSOR_FFN_GATE_UP_EXPS_B2, LLM_TENSOR_FFN_GATE_UP_EXPS_B3,
            LLM_TENSOR_FFN_GATE_UP_EXPS_B4, LLM_TENSOR_FFN_GATE_UP_EXPS_B5, LLM_TENSOR_FFN_GATE_UP_EXPS_B6, LLM_TENSOR_FFN_GATE_UP_EXPS_B7,
        };
        static const llm_tensor k_dn_b[LLAMA_MOE_MAX_BUCKETS] = {
            LLM_TENSOR_FFN_DOWN_EXPS_B0, LLM_TENSOR_FFN_DOWN_EXPS_B1, LLM_TENSOR_FFN_DOWN_EXPS_B2, LLM_TENSOR_FFN_DOWN_EXPS_B3,
            LLM_TENSOR_FFN_DOWN_EXPS_B4, LLM_TENSOR_FFN_DOWN_EXPS_B5, LLM_TENSOR_FFN_DOWN_EXPS_B6, LLM_TENSOR_FFN_DOWN_EXPS_B7,
        };
        if (ml.get_tensor_meta(tn(k_dn_b[0], "weight", il).str().c_str())) {
            // [N-BUCKET] Static per-expert mixed-precision buckets (_b0.._b7, up to LLAMA_MOE_MAX_BUCKETS=8 tiers):
            // each bucket shares gate/up bit-width while down_proj may hold an independent higher bit-width.
            int n_b = 0;
            for (int b = 0; b < LLAMA_MOE_MAX_BUCKETS; ++b) {
                if (ml.get_tensor_meta(tn(k_dn_b[b], "weight", il).str().c_str())) {
                    n_b = b + 1;
                } else {
                    break;
                }
            }
            for (int b = n_b; b < LLAMA_MOE_MAX_BUCKETS; ++b) {
                if (ml.get_tensor_meta(tn(k_dn_b[b], "weight", il).str().c_str()) ||
                    ml.get_tensor_meta(tn(k_gt_b[b], "weight", il).str().c_str()) ||
                    ml.get_tensor_meta(tn(k_up_b[b], "weight", il).str().c_str()) ||
                    ml.get_tensor_meta(tn(k_gu_b[b], "weight", il).str().c_str())) {
                    throw std::runtime_error(format("qwen4exp: layer %d: non-contiguous N-bucket tensor at bucket %d (expected 0..%d)", il, b, n_b - 1));
                }
            }
            if (n_b < 2) {
                throw std::runtime_error(format("qwen4exp: layer %d: N-bucket mode requires at least b0 and b1", il));
            }
            const bool has_split_perm = ml.get_tensor_meta(tn(LLM_TENSOR_FFN_EXPS_PERM_DOWN, "weight", il).str().c_str()) != nullptr;
            if (has_split_perm) {
                layer.ffn_exps_perm_down = create_tensor(tn(LLM_TENSOR_FFN_EXPS_PERM_DOWN, "weight", il), { n_expert }, flags);
                layer.ffn_exps_perm_up   = create_tensor(tn(LLM_TENSOR_FFN_EXPS_PERM_UP,   "weight", il), { n_expert }, flags);
            } else {
                layer.ffn_exps_perm      = create_tensor(tn(LLM_TENSOR_FFN_EXPS_PERM,      "weight", il), { n_expert }, flags);
            }
            layer.ffn_exps_n_buckets = n_b;
            layer.ffn_exps_legacy_b2 = false;
            int64_t sum_dn = 0;
            int64_t sum_up = 0;
            for (int b = 0; b < n_b; ++b) {
                const ggml_tensor * dn_meta = ml.get_tensor_meta(tn(k_dn_b[b], "weight", il).str().c_str());
                const ggml_tensor * gu_meta = ml.get_tensor_meta(tn(k_gu_b[b], "weight", il).str().c_str());
                const ggml_tensor * gt_meta = ml.get_tensor_meta(tn(k_gt_b[b], "weight", il).str().c_str());
                const ggml_tensor * up_meta = ml.get_tensor_meta(tn(k_up_b[b], "weight", il).str().c_str());
                if (!dn_meta || dn_meta->ne[2] <= 0) {
                    throw std::runtime_error(format("qwen4exp: layer %d: missing/empty down experts for bucket %d", il, b));
                }
                const int64_t nb_dn = dn_meta->ne[2];
                int64_t nb_up = 0;
                if (gu_meta) {
                    nb_up = gu_meta->ne[2];
                    if (nb_up <= 0) {
                        throw std::runtime_error(format("qwen4exp: layer %d: empty merged gate_up experts for bucket %d", il, b));
                    }
                    layer.ffn_gate_up_exps_bk[b] = create_tensor(tn(k_gu_b[b], "weight", il), { n_embd, 2 * n_ff_exp, nb_up }, flags);
                } else {
                    if (!gt_meta || !up_meta) {
                        throw std::runtime_error(format("qwen4exp: layer %d: missing gate/up experts for bucket %d", il, b));
                    }
                    if (gt_meta->ne[2] <= 0 || gt_meta->ne[2] != up_meta->ne[2]) {
                        throw std::runtime_error(format("qwen4exp: layer %d: bucket %d gate (%lld) / up (%lld) expert count mismatch",
                                il, b, (long long) gt_meta->ne[2], (long long) up_meta->ne[2]));
                    }
                    nb_up = up_meta->ne[2];
                    layer.ffn_gate_exps_bk[b] = create_tensor(tn(k_gt_b[b], "weight", il), { n_embd, n_ff_exp, nb_up }, flags);
                    layer.ffn_up_exps_bk[b]   = create_tensor(tn(k_up_b[b], "weight", il), { n_embd, n_ff_exp, nb_up }, flags);
                }
                if (!has_split_perm && nb_up != nb_dn) {
                    throw std::runtime_error(format("qwen4exp: layer %d: bucket %d up (%lld) != down (%lld) expert count",
                            il, b, (long long) nb_up, (long long) nb_dn));
                }
                layer.ffn_down_exps_bk[b] = create_tensor(tn(k_dn_b[b], "weight", il), { n_ff_exp, n_embd, nb_dn }, flags);
                sum_dn += nb_dn;
                sum_up += nb_up;
            }
            if (sum_dn != n_expert || sum_up != n_expert) {
                throw std::runtime_error(format("qwen4exp: layer %d: N-bucket expert counts (dn=%lld, up=%lld) != n_expert (%lld)",
                        il, (long long) sum_dn, (long long) sum_up, (long long) n_expert));
            }
        } else if (ml.get_tensor_meta(tn(LLM_TENSOR_FFN_EXPS_PERM, "weight", il).str().c_str())) {
            // [B2] Static 2-bucket fixed-stride hot/cold expert split (disjoint E_hot + E_cold == n_expert)
            const ggml_tensor * hot_dn_meta  = ml.get_tensor_meta(tn(LLM_TENSOR_FFN_DOWN_EXPS_HOT,  "weight", il).str().c_str());
            const ggml_tensor * cold_dn_meta = ml.get_tensor_meta(tn(LLM_TENSOR_FFN_DOWN_EXPS_COLD, "weight", il).str().c_str());
            if (!hot_dn_meta || !cold_dn_meta) {
                throw std::runtime_error(format("qwen4exp: layer %d: ffn_exps_perm present without hot/cold down experts", il));
            }
            const int64_t n_hot  = hot_dn_meta->ne[2];
            const int64_t n_cold = cold_dn_meta->ne[2];
            if (n_hot <= 0 || n_cold <= 0 || n_hot + n_cold != n_expert) {
                throw std::runtime_error(format("qwen4exp: layer %d: hot (%lld) + cold (%lld) != n_expert (%lld)",
                        il, (long long) n_hot, (long long) n_cold, (long long) n_expert));
            }
            layer.ffn_exps_perm      = create_tensor(tn(LLM_TENSOR_FFN_EXPS_PERM,      "weight", il), { n_expert }, flags);
            layer.ffn_down_exps_hot  = create_tensor(tn(LLM_TENSOR_FFN_DOWN_EXPS_HOT,  "weight", il), { n_ff_exp, n_embd, n_hot  }, flags);
            layer.ffn_down_exps_cold = create_tensor(tn(LLM_TENSOR_FFN_DOWN_EXPS_COLD, "weight", il), { n_ff_exp, n_embd, n_cold }, flags);
            if (ml.get_tensor_meta(tn(LLM_TENSOR_FFN_GATE_UP_EXPS_HOT, "weight", il).str().c_str())) {
                layer.ffn_gate_up_exps_hot  = create_tensor(tn(LLM_TENSOR_FFN_GATE_UP_EXPS_HOT,  "weight", il), { n_embd, 2 * n_ff_exp, n_hot  }, flags);
                layer.ffn_gate_up_exps_cold = create_tensor(tn(LLM_TENSOR_FFN_GATE_UP_EXPS_COLD, "weight", il), { n_embd, 2 * n_ff_exp, n_cold }, flags);
            } else {
                layer.ffn_gate_exps_hot  = create_tensor(tn(LLM_TENSOR_FFN_GATE_EXPS_HOT,  "weight", il), { n_embd, n_ff_exp, n_hot  }, flags);
                layer.ffn_up_exps_hot    = create_tensor(tn(LLM_TENSOR_FFN_UP_EXPS_HOT,    "weight", il), { n_embd, n_ff_exp, n_hot  }, flags);
                layer.ffn_gate_exps_cold = create_tensor(tn(LLM_TENSOR_FFN_GATE_EXPS_COLD, "weight", il), { n_embd, n_ff_exp, n_cold }, flags);
                layer.ffn_up_exps_cold   = create_tensor(tn(LLM_TENSOR_FFN_UP_EXPS_COLD,   "weight", il), { n_embd, n_ff_exp, n_cold }, flags);
            }
        } else {
            layer.ffn_down_exps = create_tensor(tn(LLM_TENSOR_FFN_DOWN_EXPS, "weight", il), { n_ff_exp, n_embd, n_expert }, flags);
            create_tensor_gate_up_exps(layer, il, n_embd, n_ff_exp, n_expert, flags);

            // optional always-resident hot-expert bank: the expert -> slot map here; the n_hot experts (own tensor type)
            // are created by load_hot() after the whole block range, so the bank is one contiguous VRAM range that B1 can
            // lend as a few large regions instead of one small region per layer
            if (ml.get_tensor_meta(tn(LLM_TENSOR_FFN_DOWN_EXPS_HOT, "weight", il).str().c_str())) {
                layer.ffn_exps_hot_map  = create_tensor(tn(LLM_TENSOR_FFN_EXPS_HOT_MAP,  "weight", il), { n_expert }, flags);
                layer.ffn_exps_cold_map = create_tensor(tn(LLM_TENSOR_FFN_EXPS_COLD_MAP, "weight", il), { n_expert }, flags | TENSOR_NOT_REQUIRED);
            }
        }

        layer.ffn_gate_inp_shexp = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP_SHEXP, "weight", il), { n_embd }, flags);
        layer.ffn_gate_shexp     = create_tensor(tn(LLM_TENSOR_FFN_GATE_SHEXP,     "weight", il), { n_embd, n_ff_shexp }, flags);
        layer.ffn_up_shexp       = create_tensor(tn(LLM_TENSOR_FFN_UP_SHEXP,       "weight", il), { n_embd, n_ff_shexp }, flags);
        layer.ffn_down_shexp     = create_tensor(tn(LLM_TENSOR_FFN_DOWN_SHEXP,     "weight", il), { n_ff_shexp, n_embd }, flags);
    };

    auto load_hot = [&](int il, int flags) {
        auto & layer = layers[il];
        if (layer.has_moe_bucket_split()) {
            return;
        }
        const int64_t n_ff_exp = hparams.n_ff_exp() ? hparams.n_ff_exp() : n_ff / n_expert_used;
        if (const ggml_tensor * hot_meta = ml.get_tensor_meta(tn(LLM_TENSOR_FFN_DOWN_EXPS_HOT, "weight", il).str().c_str())) {
            const int64_t n_hot = hot_meta->ne[2];
            layer.ffn_gate_exps_hot = create_tensor(tn(LLM_TENSOR_FFN_GATE_EXPS_HOT, "weight", il), { n_embd, n_ff_exp, n_hot }, flags);
            layer.ffn_up_exps_hot   = create_tensor(tn(LLM_TENSOR_FFN_UP_EXPS_HOT,   "weight", il), { n_embd, n_ff_exp, n_hot }, flags);
            layer.ffn_down_exps_hot = create_tensor(tn(LLM_TENSOR_FFN_DOWN_EXPS_HOT, "weight", il), { n_ff_exp, n_embd, n_hot }, flags);
        }
    };

    // fork (LOOPQFN): with the loop on, only the physical layers load here; the pass slots copy the core below
    const int n_trunk = loop_on() ? loop_n_phys : n_layer;
    for (int il = 0; il < n_trunk; ++il) {
        load_block(il, trunk_flags);
    }
    if (n_expert > 0) {
        for (int il = 0; il < n_trunk; ++il) {
            load_hot(il, trunk_flags);
        }
    }

    // the MTP block: one full-attention QSA layer fed by [enorm(e) ; hnorm(h)_s] -> eh_proj per hc stream
    auto load_mtp = [&](int il) {
        load_block(il, mtp_flags);

        auto & nextn = layers[il].nextn;
        nextn.eh_proj          = create_tensor(tn(LLM_TENSOR_NEXTN_EH_PROJ,          "weight", il), { 2*n_embd, n_embd }, mtp_flags | TENSOR_NOT_REQUIRED);
        nextn.eh_proj_embd     = create_tensor(tn(LLM_TENSOR_NEXTN_EH_PROJ_EMBD,     "weight", il), { n_embd, n_embd },   mtp_flags | TENSOR_NOT_REQUIRED);
        nextn.eh_proj_hidden   = create_tensor(tn(LLM_TENSOR_NEXTN_EH_PROJ_HIDDEN,   "weight", il), { n_embd, n_embd },   mtp_flags | TENSOR_NOT_REQUIRED);
        if (ml.load_mtp && !nextn.eh_proj && !(nextn.eh_proj_embd && nextn.eh_proj_hidden)) {
            throw std::runtime_error("qwen4exp MTP block needs nextn.eh_proj or nextn.eh_proj_embd + nextn.eh_proj_hidden");
        }
        nextn.enorm            = create_tensor(tn(LLM_TENSOR_NEXTN_ENORM,            "weight", il), { n_embd }, mtp_flags);
        // RMS per hc stream of the trunk residual, so the gammas load as [n_embd, hc] like the mixer norms
        nextn.hnorm            = create_tensor(tn(LLM_TENSOR_NEXTN_HNORM,            "weight", il), { n_embd, hc }, mtp_flags | TENSOR_ALLOW_RESHAPE);
        nextn.embed_tokens     = create_tensor(tn(LLM_TENSOR_NEXTN_EMBED_TOKENS,     "weight", il), { n_embd, n_vocab }, mtp_flags | TENSOR_NOT_REQUIRED | TENSOR_SKIP_IF_VIRTUAL);
        nextn.shared_head_head = create_tensor(tn(LLM_TENSOR_NEXTN_SHARED_HEAD_HEAD, "weight", il), { n_embd, n_vocab }, mtp_flags | TENSOR_NOT_REQUIRED | TENSOR_SKIP_IF_VIRTUAL);
        nextn.hc_head_norm     = create_tensor(tn(LLM_TENSOR_NEXTN_HC_HEAD_NORM,     "weight", il), { n_embd, hc }, mtp_flags | TENSOR_ALLOW_RESHAPE | TENSOR_NOT_REQUIRED);
        nextn.hc_head_down     = create_tensor(tn(LLM_TENSOR_NEXTN_HC_HEAD_DOWN,     "weight", il), { hc_dim, hc_lr }, mtp_flags | TENSOR_NOT_REQUIRED);
        nextn.hc_head_up       = create_tensor(tn(LLM_TENSOR_NEXTN_HC_HEAD_UP,       "weight", il), { hc_lr, hc_dim }, mtp_flags | TENSOR_NOT_REQUIRED);
        if (!nextn.hc_head_norm) {
            nextn.hc_head_norm = create_tensor(tn(LLM_TENSOR_NEXTN_SHARED_HEAD_NORM, "weight", il), { n_embd, hc }, mtp_flags | TENSOR_ALLOW_RESHAPE | TENSOR_NOT_REQUIRED | TENSOR_SKIP_IF_VIRTUAL);
        }
        if (!(mtp_flags & TENSOR_SKIP)) {
            if (!nextn.hc_head_norm) {
                nextn.hc_head_norm = hc_head_norm;
            }
            if (!nextn.hc_head_down) {
                nextn.hc_head_down = hc_head_down;
            }
            if (!nextn.hc_head_up) {
                nextn.hc_head_up = hc_head_up;
            }
        }
    };
    if (!loop_on()) {
        for (int il = n_layer; il < n_layer_all; ++il) {
            load_mtp(il);
        }
    } else if (hparams.n_layer_nextn) {
        // the MTP block keeps its file names (blk.<n_phys>) and moves to slot n_layer(); its per-layer values sit at
        // n_layer() now, so slot n_phys takes them for the load and the core's back after it
        const int np = loop_n_phys;
        for (const char * sfx : { "attn_q.scale", "attn_k.scale", "attn_v.scale", "attn_output.scale", "attn_k.k_scale",
                                  "attn_v.v_scale", "ffn_gate_shexp.scale", "ffn_up_shexp.scale", "ffn_down_shexp.scale",
                                  "ffn_gate_exps.scale", "ffn_up_exps.scale", "ffn_down_exps.scale" }) {
            if (ml.get_tensor_meta(format("blk.%d.%s", np, sfx).c_str())) {
                throw std::runtime_error(format("qwen4exp loop: MTP block with scale tensors (blk.%d.%s) is not supported", np, sfx));
            }
        }
        loop_copy_slot(np, n_layer);
        // weights on the MTP slot's device (slot np is a pass slot placed with its core layer under -sm layer)
        create_bid_from = np;
        create_bid_to   = n_layer;
        load_mtp(np);
        create_bid_from = create_bid_to = -1;
        layers[n_layer] = layers[np];
        loop_copy_slot(np, loop_phys(np));
    }

    // fork (LOOPQFN): the adapter tensors, loaded only when the loop runs (T > 1); a T = 1 run skips them
    if (loop_start) {
        const int lf = loop_on() ? 0 : (TENSOR_NOT_REQUIRED | TENSOR_SKIP);
        const int64_t nc = loop_n_combo;
        const int il0 = (int) loop_start;
        const ggml_tensor * m_ws = ml.get_tensor_meta(tn(LLM_TENSOR_LOOPQ_WS_ENTRY_A, "weight", il0).str().c_str());
        if (!m_ws) {
            throw std::runtime_error("qwen4exp loop: loop keys without the adapter tensors");
        }
        const int64_t r_ws = m_ws->ne[1];
        loop_ws_norm_s  = create_tensor(tn(LLM_TENSOR_LOOPQ_WS_NORM_S,  "weight", il0), {n_embd, hc}, lf);
        loop_ws_norm_a  = create_tensor(tn(LLM_TENSOR_LOOPQ_WS_NORM_A,  "weight", il0), {n_embd, hc}, lf);
        loop_ws_entry_a = create_tensor(tn(LLM_TENSOR_LOOPQ_WS_ENTRY_A, "weight", il0), {2*hc_dim, r_ws}, lf);
        loop_ws_entry_b = create_tensor(tn(LLM_TENSOR_LOOPQ_WS_ENTRY_B, "weight", il0), {r_ws, hc_dim}, lf);
        loop_ws_gs      = create_tensor(tn(LLM_TENSOR_LOOPQ_WS_GS,      "weight", il0), {hc_dim, nc}, lf);
        loop_ws_gm      = create_tensor(tn(LLM_TENSOR_LOOPQ_WS_GM,      "weight", il0), {hc_dim, nc}, lf);

        // per group: A {n_in, sum r} (targets stacked in this order), gate {sum r, nc} (core only), B_k {r_k, n_out_k}
        static const char * grp_name[LQFN_N_GROUP] = { "att", "ffn", "out", "down" };
        static const char * tgt_gdn[4] = { "qkv", "z", "beta", "alpha" };
        static const char * tgt_qsa[4] = { "q", "k", "v", nullptr };
        static const char * tgt_ffn[4] = { "router", "sh_gate", "sh_up", nullptr };
        static const char * tgt_out[4] = { "out", nullptr, nullptr, nullptr };
        static const char * tgt_dn[4]  = { "sh_down", nullptr, nullptr, nullptr };
        const int64_t n_ff_sh  = hparams.n_ff_shexp ? hparams.n_ff_shexp : n_ff;
        const int64_t key_dim  = hparams.ssm_d_state*hparams.ssm_n_group;
        const int64_t val_dim  = hparams.ssm_d_state*hparams.ssm_dt_rank;
        const int64_t n_v      = hparams.ssm_dt_rank;
        const int64_t q_dim    = 2*n_embd_head_k*n_head;
        const int64_t kv_dim   = n_embd_head_k*hparams.n_head_kv(il0);
        const int64_t o_in     = n_embd_head_k*n_head;
        auto load_grp = [&](loop_lora_grp & l, llm_tensor ta, llm_tensor tb, const llm_tensor * tg, int il, int grp,
                const char * const * tgt, const int64_t * n_out, int64_t n_in) {
            const ggml_tensor * ma = ml.get_tensor_meta(tn(ta, grp_name[grp], il).str().c_str());
            if (!ma) {
                throw std::runtime_error(format("qwen4exp loop: missing %s", tn(ta, grp_name[grp], il).str().c_str()));
            }
            int64_t r_sum = 0;
            for (l.n = 0; l.n < 4 && tgt[l.n]; ++l.n) {
                const ggml_tensor * mb = ml.get_tensor_meta(tn(tb, tgt[l.n], il).str().c_str());
                if (!mb) {
                    throw std::runtime_error(format("qwen4exp loop: missing %s", tn(tb, tgt[l.n], il).str().c_str()));
                }
                l.b[l.n] = create_tensor(tn(tb, tgt[l.n], il), {mb->ne[0], n_out[l.n]}, lf);
                r_sum += mb->ne[0];
            }
            l.a = create_tensor(tn(ta, grp_name[grp], il), {n_in, r_sum}, lf);
            if (tg) {
                l.g = create_tensor(tn(*tg, grp_name[grp], il), {r_sum, nc}, lf);
            }
        };
        auto load_set = [&](loop_lora_grp * set, llm_tensor ta, llm_tensor tb, const llm_tensor * tg, int il) {
            // fork (LOOPQ4): the FFN LoRA hooks sit in the routed-expert branch (router + shared expert); a dense-FFN layer
            // (the qwen4 dense branch) would silently skip them, so refuse it
            if (!layers[il].ffn_gate_inp || !layers[il].ffn_up_shexp) {
                throw std::runtime_error(format("qwen4exp loop: layer %d has no routed experts + shared expert, the loop LoRA path needs them", il));
            }
            const bool recr = hparams.is_recr(il);
            const int64_t out_gdn[4] = { key_dim*2 + val_dim, val_dim, n_v, n_v };
            const int64_t out_qsa[4] = { q_dim, kv_dim, kv_dim, 0 };
            const int64_t out_ffn[4] = { (int64_t) n_expert, n_ff_sh, n_ff_sh, 0 };
            const int64_t out_e[4]   = { n_embd, 0, 0, 0 };
            load_grp(set[LQFN_ATT],  ta, tb, tg, il, LQFN_ATT,  recr ? tgt_gdn : tgt_qsa, recr ? out_gdn : out_qsa, n_embd);
            load_grp(set[LQFN_FFN],  ta, tb, tg, il, LQFN_FFN,  tgt_ffn, out_ffn, n_embd);
            load_grp(set[LQFN_OUT],  ta, tb, tg, il, LQFN_OUT,  tgt_out, out_e, recr ? val_dim : o_in);
            load_grp(set[LQFN_DOWN], ta, tb, tg, il, LQFN_DOWN, tgt_dn,  out_e, n_ff_sh);
            if (hparams.swiglu_clamp_shexp[il] > 1e-6f) {
                throw std::runtime_error(format("qwen4exp loop: layer %d clamps its shared expert, the loop LoRA path does not", il));
            }
        };

        loop_cores.assign(loop_end - loop_start, {});
        uint32_t n_mixer_found = 0;
        for (uint32_t il = loop_start; il < loop_end; ++il) {
            auto & c = loop_cores[il - loop_start];
            const ggml_tensor * ma = ml.get_tensor_meta(tn(LLM_TENSOR_LOOPQ_MIX_A, "weight", il).str().c_str());
            if (ma) {
                n_mixer_found++;
                const int64_t r_mix = ma->ne[1];
                c.mix_norm = create_tensor(tn(LLM_TENSOR_LOOPQ_MIX_NORM, "weight", il), {n_embd, hc}, lf);
                c.mix_a    = create_tensor(tn(LLM_TENSOR_LOOPQ_MIX_A,    "weight", il), {hc_dim, r_mix}, lf);
                c.mix_b    = create_tensor(tn(LLM_TENSOR_LOOPQ_MIX_B,    "weight", il), {r_mix, hc_dim}, lf);
                c.mix_g    = create_tensor(tn(LLM_TENSOR_LOOPQ_MIX_G,    "weight", il), {hc_dim, nc}, lf);
                c.mix_dk   = create_tensor(tn(LLM_TENSOR_LOOPQ_MIX_DK,   "weight", il), {hc_dim, nc}, lf);
            }
            if (loop_lora_on) {
                const llm_tensor tg = LLM_TENSOR_LOOPQ_LORA_G;
                load_set(c.lora, LLM_TENSOR_LOOPQ_LORA_A, LLM_TENSOR_LOOPQ_LORA_B, &tg, il);
            }
        }
        // an adapter names how many core layers carry a mixer (default: all); a count that does not match is a broken file
        if (n_mixer_found != loop_n_mixer) {
            throw std::runtime_error(format("qwen4exp loop: the adapter names %u mixer layers, the file holds %u", loop_n_mixer, n_mixer_found));
        }
        loop_codas.assign(loop_coda_n, {});
        for (uint32_t j = 0; j < loop_coda_n && loop_lora_on; ++j) {
            load_set(loop_codas[j].lora, LLM_TENSOR_LOOPQ_CODA_A, LLM_TENSOR_LOOPQ_CODA_B, nullptr, loop_end + j);
        }
        if (!loop_on()) {
            loop_cores.clear();
            loop_codas.clear();
        }
    }

    if (loop_on()) {
        // the pass slots share the physical core weights; each keeps its own KV, indexer and recurrent state
        for (int il = loop_n_phys; il < n_layer; ++il) {
            layers[il] = layers[loop_phys(il)];
        }
    }
}

void llama_model_qwen4exp::load_arch_tensors_post(llama_model_loader & ml) {
    GGML_UNUSED(ml);
    // fork (LOOPQFN): the generic pass looks up optional .scale tensors by slot index after load_arch_tensors: copy the
    // core again so every slot holds exactly its physical layer
    if (loop_on()) {
        for (int il = loop_n_phys; il < (int) hparams.n_layer(); ++il) {
            layers[il] = layers[loop_phys(il)];
        }
    }
}

std::unique_ptr<llm_graph_context> llama_model_qwen4exp::build_arch_graph(const llm_graph_params & params) const {
    if (params.gtype == LLM_GRAPH_TYPE_DECODER_MTP) {
        return std::make_unique<graph_mtp>(params);
    }
    return std::make_unique<graph>(params);
}

// Hyper-connections keep hc parallel residual streams [n_embd, hc, T] in place of layer norms.
// build_hc_mix returns the mixed [n_embd, T] stream and the [hc, T] scatter weights.
llama_model_qwen4exp::graph::hc_mix
llama_model_qwen4exp::graph::build_hc_mix(
        ggml_tensor *  x,
        ggml_tensor *  w_norm,
        ggml_tensor *  w_down,
        ggml_tensor *  w_up,
        ggml_tensor *  w_inject,
        ggml_tensor *  w_down_inject,
        int            il) {
    const int64_t hc     = hparams.dsv4_hc_mult;
    const int64_t hc_dim = hc * n_embd;
    const int64_t nt     = x->ne[2];

    // grouped RMSNorm: reduce over one stream, then scale all streams with the [n_embd, hc] gamma
    // the converter folded each gamma to (1 + w)
    ggml_tensor * w_norm_f32 = w_norm->type == GGML_TYPE_F32 ? w_norm : ggml_cast(ctx0, w_norm, GGML_TYPE_F32);
    ggml_tensor * xn = ggml_mul(ctx0, ggml_rms_norm(ctx0, x, hparams.f_norm_rms_eps), w_norm_f32);
    xn = ggml_reshape_2d(ctx0, xn, hc_dim, nt);
    cb(xn, "hc_norm", il);

    // lo: the [hc_lr, T] down projection, inject: the [hc, T] scatter weights, both already scaled by 1/hc
    // (build_hc_combine takes inject pre-scaled, as upstream does)
    ggml_tensor * lo_mm      = nullptr; // raw build_lora_mm product before 1/hc scale
    ggml_tensor * lo         = nullptr;
    ggml_tensor * inject     = nullptr;
    ggml_tensor * w_down_arg = w_down;
    ggml_tensor * w_inj_arg  = w_inject;
    if (w_down_inject) {
        // one matmul for both: the hc_down rows, then the hc_inject rows
        const int64_t n_lo = w_down_inject->ne[1] - hc;
        ggml_tensor * lo_inject = build_lora_mm(w_down_inject, xn);
        lo_mm = lo_inject;
        // scale the combined rows before the split; both lo and inject use 1/hc
        lo_inject = ggml_scale(ctx0, lo_inject, 1.0f / (float) hc);
        lo     = ggml_view_2d(ctx0, lo_inject, n_lo, nt, lo_inject->nb[1], 0);
        inject = ggml_view_2d(ctx0, lo_inject, hc, nt, lo_inject->nb[1], ggml_row_size(lo_inject->type, n_lo));
        cb(inject, "hc_inject", il);
        if (n_lo > 0 && w_down_inject->ne[2] == 1 && w_down_inject->ne[3] == 1 && ggml_is_contiguous(w_down_inject)) {
            w_down_arg = ggml_view_2d(ctx0, w_down_inject, hc_dim, n_lo, w_down_inject->nb[1], 0);
            w_inj_arg  = ggml_view_2d(ctx0, w_down_inject, hc_dim, hc,   w_down_inject->nb[1], (size_t) n_lo * w_down_inject->nb[1]);
        } else {
            lo_mm = nullptr;
        }
    } else {
        lo_mm = build_lora_mm(w_down, xn);
        lo    = ggml_scale(ctx0, lo_mm, 1.0f / (float) hc);
    }
    lo = ggml_silu(ctx0, lo);
    ggml_tensor * gate = build_lora_mm(w_up, lo);
    cb(gate, "hc_gate", il);

    // [HCFUSED] LLAMA_HC_FUSED (default on 2026-10-22: verify -3.5..-5.4%/round on 3 trios, KLD inside ub4 noise; 0 = off): at 1..8 tokens (1..32 for Q8_0 on Ampere via wide IMMA2) run the whole mix as two ops, ggml_dsv4_hc_down (norm folded
    // into one split-K pass over W_down and W_inject, then silu and the 2*sigmoid scatter weights) and ggml_dsv4_hc_up
    // (W_up, sigmoid gate and the mean over the streams). Only plain BF16 (or Q8_0 with LLAMA_HC_FUSED=1 set) matmuls on xn / lo qualify (no LoRA, Hadamard
    // fold, scale tensor or precision policy). The activations stay f32 throughout. The unfused nodes above are left unreferenced.
    // Supports both split (w_down, w_inject) and merged (w_down_inject via contiguous 2D views) HC weights.
    if (lo_mm != nullptr && w_down_arg != nullptr) {
        static const bool hc_fused = [] { const char * e = getenv("LLAMA_HC_FUSED"); return !e || atoi(e) != 0; }();
        // [HCQ8] Q8_0 HC weights take the fused path only with LLAMA_HC_FUSED=1 set explicitly (default: unfused, as before HCQ8).
        // W-FN-3's GGML_CUDA_HC_Q8W=1 is an alias: the same cand HCQ8 kernels (cand9 merge: one Q8_0 HC implementation).
        static const bool hc_fused_q8 = [] {
            const char * e = getenv("LLAMA_HC_FUSED");
            const char * w = getenv("GGML_CUDA_HC_Q8W");
            return (e && atoi(e) != 0) || (w && atoi(w) != 0);
        }();
        // [Q4P-HC] GGML_CUDA_Q4P_HC=1 (default off): enable fused HC for Q8_0 down/inject + Q6_K/Q8_0 up.
        static const bool q4p_hc = [] {
            const char * e = getenv("GGML_CUDA_Q4P_HC");
            return e != nullptr && atoi(e) != 0;
        }();
        // [Q4-HC-Q8-EXACT] GGML_CUDA_Q4_HC_Q8_EXACT=1 (default off, =1 on): enable 0-ULP bit-exact fused HC for Q8_0 decoupled from Q4P_HC.
        static const bool q4_hc_q8_exact = [] {
            const char * e = getenv("GGML_CUDA_Q4_HC_Q8_EXACT");
            return e != nullptr && atoi(e) != 0;
        }();
        // [Q4F-MTP-HC] GGML_CUDA_Q4F_MTP_HC=1 (default off): enable fused Q5_K HC for MTP draft (blk.40) only.
        static const bool q4f_mtp_hc = [] {
            const char * e = getenv("GGML_CUDA_Q4F_MTP_HC");
            return e != nullptr && atoi(e) != 0;
        }();
        const bool is_mtp_layer = il >= (int) n_layer;
        const auto plain_hc_mm = [is_mtp_layer](const ggml_tensor * t, const ggml_tensor * w, const ggml_tensor * src, const bool is_up) {
            const bool w_ok = w->type == GGML_TYPE_BF16 ||
                (w->type == GGML_TYPE_Q8_0 && (hc_fused_q8 || q4p_hc || q4_hc_q8_exact)) ||
                (w->type == GGML_TYPE_Q5_K && q4f_mtp_hc && is_mtp_layer) ||
                (is_up && w->type == GGML_TYPE_Q6_K && q4p_hc);
            if (t->op != GGML_OP_MUL_MAT || t->src[0] != w || t->src[1] != src || !w_ok ||
                    t->src[2] != nullptr || t->src[3] != nullptr) {
                return false;
            }
            for (int i = 0; i < 4; ++i) {
                if (t->op_params[i] != 0) {
                    return false;
                }
            }
            return true;
        };
        const ggml_tensor * w_down_check = w_down_inject ? w_down_inject : w_down;
        const int64_t R = w_down_arg->ne[1];
        // [B1] the FFN phases copy the injection weights to b1_ffn->inject and combine them in another graph,
        // which expects the non-activated (pre-sigmoid) weights
        const int64_t hc_fused_max_t = (w_down_arg->type == GGML_TYPE_Q8_0 && w_up->type == GGML_TYPE_Q8_0 && R == 256) ? 32 : 8;
        bool ok = hc_fused && !hc_fused_blocked && nt >= 1 && nt <= hc_fused_max_t && hc == 4 && n_embd % 512 == 0 && R % 64 == 0 &&
            R % ggml_blck_size(w_up->type) == 0 &&
            x->type == GGML_TYPE_F32 && ggml_is_contiguous(x) && x->ne[0] == n_embd && x->ne[1] == hc &&
            w_norm->type == GGML_TYPE_F32 && ggml_is_contiguous(w_norm) && ggml_nelements(w_norm) == hc_dim &&
            plain_hc_mm(lo_mm, w_down_check, xn, false) && plain_hc_mm(gate, w_up, lo, true);
        if (ok && !w_down_inject && w_inject) {
            ggml_tensor * inj_mm = build_lora_mm(w_inject, xn);
            ok = plain_hc_mm(inj_mm, w_inject, xn, false) && w_inject->type == w_down_arg->type;
        }
        if (ok) {
            const bool need_dev_check = (w_down_arg->type != GGML_TYPE_BF16 || w_up->type != GGML_TYPE_BF16);
            ggml_backend_dev_t dev = nullptr;
            if (need_dev_check) {
                dev = (w_up->buffer != nullptr)
                        ? ggml_backend_buft_get_device(ggml_backend_buffer_get_type(w_up->buffer))
                        : (il >= 0 ? model.dev_layer(il) : model.dev_output());
                if (dev == nullptr) {
                    ok = false;
                }
            }
            if (ok) {
                ggml_tensor * x3 = ggml_reshape_3d(ctx0, x, n_embd, hc, nt);
                ggml_tensor * wn = ggml_reshape_2d(ctx0, w_norm, n_embd, hc);
                ggml_tensor * dn = ggml_dsv4_hc_down(ctx0, x3, wn, w_down_arg, w_inj_arg,
                        hparams.f_norm_rms_eps, 1.0f / (float) hc, 1.0f / (float) hc);
                // [BC-245] Quantized weights: the layer's device decides (its supports check owns kernel eligibility,
                // so the graph cannot drift from it). Declined = the unfused graph below on the same device, never a
                // CPU run of the fused ops. BF16 weights skip the check and build exactly as before.
                ggml_tensor * mixed_q = nullptr;
                if (need_dev_check) {
                    mixed_q = ggml_dsv4_hc_up(ctx0, x3, wn, dn, w_up, 1.0f / (float) hc);
                    ok = ggml_backend_dev_supports_op(dev, dn) && ggml_backend_dev_supports_op(dev, mixed_q);
                }
                if (ok) {
                    cb(dn, "hc_fused_down", il);
                    ggml_tensor * inj = nullptr;
                    if (w_inj_arg) {
                        // already 2*sigmoid(inject/hc): build_hc_combine sees the HC_DOWN view and skips its activation
                        inj = ggml_view_2d(ctx0, dn, hc, nt, hc*sizeof(float), R*nt*sizeof(float));
                        cb(inj, "hc_inject", il);
                    }
                    ggml_tensor * mixed = mixed_q ? mixed_q : ggml_dsv4_hc_up(ctx0, x3, wn, dn, w_up, 1.0f / (float) hc);
                    cb(mixed, "hc_mixed", il);
                    return { mixed, inj };
                }
            }
        }
    }

    ggml_tensor * mixed = nullptr;
    if (cparams.fused_dsv4_hc_pre && il >= 0) {
        // sigmoid gate and mean over the streams in one op
        mixed = ggml_dsv4_hc_pre_gated(ctx0,
                ggml_reshape_3d(ctx0, xn,   n_embd, hc, nt),
                ggml_reshape_3d(ctx0, gate, n_embd, hc, nt), 1.0f / (float) hc);
        res->add_fused_node({LLM_FUSED_OP_DSV4_HC_PRE, mixed, il});
    } else {
        ggml_tensor * gated = ggml_mul(ctx0, xn, ggml_sigmoid(ctx0, gate));
        gated = ggml_reshape_3d(ctx0, gated, n_embd, hc, nt);

        // collapse the streams by their mean
        mixed = ggml_view_2d(ctx0, gated, n_embd, nt,
                ggml_row_size(gated->type, n_embd) * hc, 0);
        mixed = ggml_cont(ctx0, mixed);
        for (int64_t c = 1; c < hc; ++c) {
            ggml_tensor * s = ggml_view_2d(ctx0, gated, n_embd, nt,
                    ggml_row_size(gated->type, n_embd) * hc,
                    ggml_row_size(gated->type, n_embd) * c);
            mixed = ggml_add(ctx0, mixed, s);
        }
        mixed = ggml_scale(ctx0, mixed, 1.0f / (float) hc);
    }
    cb(mixed, "hc_mixed", il);

    if (!w_down_inject && w_inject) {
        ggml_tensor * inj_mm = build_lora_mm(w_inject, xn);
        inject = ggml_scale(ctx0, inj_mm, 1.0f / (float) hc);
        cb(inject, "hc_inject", il);

        // LLAMA_HC_BF16_ONCE=1 (opt-in): the down and inject weights are BF16, so the CUDA cuBLAS path rounds xn to
        // BF16 once per matmul; cast it once and feed both, the same rounding (round to nearest even) and the same GEMM.
        // Only plain default-precision matmuls on xn qualify (no LoRA, Hadamard fold or precision policy), and only at
        // 32+ tokens: small batches take the vector / mmf kernels, which read xn in f32 and must keep doing so.
        static const bool bf16_once = [] { const char * e = getenv("LLAMA_HC_BF16_ONCE"); return e && atoi(e) != 0; }();
        const auto plain_bf16_mm = [&](const ggml_tensor * t, const ggml_tensor * w) {
            if (t->op != GGML_OP_MUL_MAT || t->src[0] != w || t->src[1] != xn || w->type != GGML_TYPE_BF16) {
                return false;
            }
            for (int i = 0; i < 4; ++i) {
                if (t->op_params[i] != 0) {
                    return false;
                }
            }
            return true;
        };
        if (bf16_once && nt >= 32 && lo_mm && plain_bf16_mm(lo_mm, w_down) && plain_bf16_mm(inj_mm, w_inject)) {
            ggml_tensor * xb = ggml_cast(ctx0, xn, GGML_TYPE_BF16);
            cb(xb, "hc_norm_bf16", il);
            lo_mm->src[1]  = xb;
            inj_mm->src[1] = xb;
        }
    }

    return { mixed, inject };
}

ggml_tensor * llama_model_qwen4exp::graph::build_hc_mean(ggml_context * ctx, ggml_tensor * x) {
    GGML_ASSERT(x != nullptr && x->ne[1] > 0);
    const int64_t hc = x->ne[1];
    ggml_tensor * acc = ggml_view_2d(ctx, x, x->ne[0], x->ne[2], x->nb[2], 0);
    for (int64_t s = 1; s < hc; ++s) {
        acc = ggml_add(ctx, acc, ggml_view_2d(ctx, x, x->ne[0], x->ne[2], x->nb[2], s*x->nb[1]));
    }
    return ggml_scale(ctx, acc, 1.0f / (float) hc);
}

ggml_tensor * llama_model_qwen4exp::graph::build_hc_mean(ggml_tensor * x) const {
    GGML_ASSERT(x->ne[0] == n_embd);
    GGML_ASSERT(x->ne[1] == hparams.dsv4_hc_mult);
    return build_hc_mean(ctx0, x);
}

bool llama_model_qwen4exp::graph::resolve_tap_hc_mean(bool cparams_hc_mean, const char * env_tap_mode) {
    if (env_tap_mode != nullptr && env_tap_mode[0] != '\0') {
        if (std::strcmp(env_tap_mode, "hc_mean") == 0 || std::strcmp(env_tap_mode, "1") == 0) {
            return true;
        }
        if (std::strcmp(env_tap_mode, "default") == 0 || std::strcmp(env_tap_mode, "0") == 0) {
            return false;
        }
    }
    return cparams_hc_mean;
}

ggml_tensor * llama_model_qwen4exp::graph::build_hc_combine(
        ggml_tensor * residual,
        ggml_tensor * block_out,
        ggml_tensor * inject,
        int           il) {
    const int64_t hc = hparams.dsv4_hc_mult;
    const int64_t nt = residual->ne[2];

    // 2*sigmoid centres the scatter weights on 1, so a zero injection is a plain residual add
    // ([HCFUSED] the ggml_dsv4_hc_down injection segment already holds the activated weights; it may reach here
    // through the last layer's crop to the output rows, so look through row gathers and views, not only the view)
    const auto activated = [](const ggml_tensor * t) {
        while (t) {
            if (t->op == GGML_OP_DSV4_HC_DOWN) {
                return true;
            }
            if (t->op != GGML_OP_VIEW && t->op != GGML_OP_RESHAPE && t->op != GGML_OP_GET_ROWS && t->op != GGML_OP_CONT) {
                return false;
            }
            t = t->src[0];
        }
        return false;
    };
    ggml_tensor * w = inject;
    if (!activated(inject)) {
        // inject is pre-scaled by 1/hc (build_hc_mix)
        w = ggml_sigmoid(ctx0, inject);
        w = ggml_scale(ctx0, w, 2.0f);
    }

    ggml_tensor * cur = nullptr;
    if (cparams.fused_dsv4_hc_post && il >= 0) {
        // identity comb: every stream adds the same block output, scaled by its own weight
        cur = ggml_dsv4_hc_post(ctx0, block_out, residual, w, nullptr);
        res->add_fused_node({LLM_FUSED_OP_DSV4_HC_POST, cur, il});
    } else {
        w = ggml_reshape_3d(ctx0, w, 1, hc, nt);

        ggml_tensor * b = ggml_reshape_3d(ctx0, block_out, n_embd, 1, nt);
        b = ggml_repeat_4d(ctx0, b, n_embd, hc, nt, 1);

        cur = ggml_add(ctx0, residual, ggml_mul(ctx0, b, w));
    }
    cb(cur, "hc_combine", il);

    return cur;
}

class llm_graph_input_b1_rows : public llm_graph_input_i {
public:
    ggml_tensor * rows;
    ggml_tensor * weights;
    const std::vector<int32_t> * row_data;
    const std::vector<float> * weight_data;
    size_t offset;
    size_t count;

    void set_input(const llama_ubatch *) override {
        ggml_backend_tensor_set(rows, row_data->data() + offset, 0, count * sizeof(int32_t));
        ggml_backend_tensor_set(weights, weight_data->data() + offset, 0, count * sizeof(float));
    }
};

class llm_graph_input_b1_bucket : public llm_graph_input_i {
public:
    ggml_tensor * rows;
    ggml_tensor * experts;
    ggml_tensor * weights;
    const llm_b1_ffn_bucket * bucket;
    std::vector<int32_t> local_experts;

    void set_input(const llama_ubatch *) override {
        const size_t count = bucket->rows.size();
        ggml_backend_tensor_set(rows, bucket->rows.data(), 0, count * sizeof(int32_t));
        ggml_backend_tensor_set(experts, local_experts.data(), 0, count * sizeof(int32_t));
        ggml_backend_tensor_set(weights, bucket->weights.data(), 0, count * sizeof(float));
    }
};

// [Q4S-WIN] Check whether a host-resident 2D embedding table can be staged as raw quantized rows
// and dequantized on CUDA via ggml_get_rows (eliminating the CPU split on decode/verify windows).
static bool q4s_win_raw_get_rows_ok(const ggml_tensor * table, int64_t packed_ne0) {
    if (!table || !table->data || !table->buffer || !ggml_backend_buffer_is_host(table->buffer)) {
        return false;
    }
    if (!ggml_is_contiguous(table) || table->ne[2] != 1 || table->ne[3] != 1 || packed_ne0 <= 0) {
        return false;
    }
    const ggml_type tp = table->type;
    const int64_t bs = ggml_blck_size(tp);
    if (bs <= 0 || packed_ne0 % bs != 0) {
        return false;
    }
    switch (tp) {
        case GGML_TYPE_F32:
        case GGML_TYPE_F16:
        case GGML_TYPE_BF16:
            return true;
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q8_0:
            return packed_ne0 % 2 == 0;
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_IQ2_S:
        case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_IQ3_S:
        case GGML_TYPE_IQ1_S:
        case GGML_TYPE_IQ1_M:
        case GGML_TYPE_IQ4_XS:
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_MXFP4:
            return packed_ne0 % 256 == 0;
        default:
            return false;
    }
}

static bool llama_pf_packed_inputs_enabled() {
    static const bool on = [] {
        const char * e = getenv("LLAMA_PF_PACKED_INPUTS");
        return e == nullptr || atoi(e) != 0;
    }();
    return on;
}

static ggml_backend_t q4_find_backend_for_dev(ggml_backend_sched_t sched, ggml_backend_dev_t dev) {
    if (!sched || !dev) {
        return nullptr;
    }
    for (int b = 0; b < ggml_backend_sched_get_n_backends(sched); ++b) {
        ggml_backend_t be = ggml_backend_sched_get_backend(sched, b);
        if (ggml_backend_get_device(be) == dev) {
            return be;
        }
    }
    return nullptr;
}

class llm_graph_input_win_tok_raw : public llm_graph_input_i {
public:
    llm_graph_input_win_tok_raw(const ggml_tensor * table, int64_t n_tok,
                                llama_pinned_upload_ring * pf_upload = nullptr,
                                ggml_backend_t gpu_be = nullptr)
        : table(table), n_tok(n_tok), pf_upload(pf_upload), gpu_be(gpu_be) {}

    void set_input(const llama_ubatch * ubatch) override {
        GGML_ASSERT(ubatch && ubatch->token && !ubatch->is_mixed() && (int64_t) ubatch->n_tokens == n_tok);
        GGML_ASSERT(table && table->data && raw && raw->buffer && raw_ids && raw_ids->buffer);

        const size_t row_bytes = table->nb[1];
        GGML_ASSERT(raw->nb[1] == row_bytes && raw->ne[1] == n_tok);
        const int64_t n_vocab = table->ne[1];
        const uint8_t * src_base = (const uint8_t *) table->data;
        const size_t raw_bytes = (size_t) n_tok * row_bytes;
        const size_t ids_bytes = (size_t) n_tok * sizeof(int32_t);

        const bool raw_on_gpu = !ggml_backend_buffer_is_host(raw->buffer);
        const bool ids_on_gpu = !ggml_backend_buffer_is_host(raw_ids->buffer);
        if (pf_upload != nullptr && gpu_be != nullptr && raw_on_gpu && ids_on_gpu) {
            const size_t ids_off = (raw_bytes + 255) & ~size_t(255);
            uint8_t * stage = nullptr;
            const int slot = pf_upload->acquire(gpu_be, ids_off + ids_bytes, stage);
            if (slot >= 0) {
                for (int64_t i = 0; i < n_tok; ++i) {
                    const int64_t r = ubatch->token[i];
                    GGML_ASSERT(r >= 0 && r < n_vocab);
                    std::memcpy(stage + (size_t) i * row_bytes, src_base + (size_t) r * row_bytes, row_bytes);
                }
                int32_t * stage_ids = (int32_t *) (stage + ids_off);
                for (int64_t i = 0; i < n_tok; ++i) {
                    stage_ids[i] = (int32_t) i;
                }
                pf_upload->commit_async2(slot, gpu_be, raw, raw_bytes, raw_ids, ids_off, ids_bytes);
                return;
            }
            // Pinned staging fallback: sync compute stream before cudaStreamPerThread set_tensor.
            ggml_backend_synchronize(gpu_be);
        }

        if (!raw_on_gpu) {
            uint8_t * dst_base = (uint8_t *) raw->data;
            for (int64_t i = 0; i < n_tok; ++i) {
                const int64_t r = ubatch->token[i];
                GGML_ASSERT(r >= 0 && r < n_vocab);
                std::memcpy(dst_base + (size_t) i * row_bytes, src_base + (size_t) r * row_bytes, row_bytes);
            }
        } else {
            raw_buf.resize(raw_bytes);
            for (int64_t i = 0; i < n_tok; ++i) {
                const int64_t r = ubatch->token[i];
                GGML_ASSERT(r >= 0 && r < n_vocab);
                std::memcpy(raw_buf.data() + (size_t) i * row_bytes, src_base + (size_t) r * row_bytes, row_bytes);
            }
            ggml_backend_tensor_set(raw, raw_buf.data(), 0, raw_buf.size());
        }

        if (!ids_on_gpu) {
            int32_t * dst_ids = (int32_t *) raw_ids->data;
            for (int64_t i = 0; i < n_tok; ++i) {
                dst_ids[i] = (int32_t) i;
            }
        } else {
            raw_iota.resize((size_t) n_tok);
            for (int64_t i = 0; i < n_tok; ++i) {
                raw_iota[i] = (int32_t) i;
            }
            ggml_backend_tensor_set(raw_ids, raw_iota.data(), 0, raw_iota.size() * sizeof(int32_t));
        }
    }

    bool can_reuse(const llm_graph_params & params) override {
        return (int64_t) params.ubatch.n_tokens == n_tok &&
                params.ubatch.token != nullptr &&
                !params.ubatch.is_mixed() &&
                !params.mtp_tok_row &&
                !params.cparams.mtp_chain;
    }

    bool sync_before_set_inputs() const override {
        const bool raw_on_gpu = raw && raw->buffer && !ggml_backend_buffer_is_host(raw->buffer);
        const bool ids_on_gpu = raw_ids && raw_ids->buffer && !ggml_backend_buffer_is_host(raw_ids->buffer);
        if (pf_upload != nullptr && gpu_be != nullptr && raw_on_gpu && ids_on_gpu) {
            return false; // stream-ordered async H2D via pf_upload
        }
        return raw_on_gpu || ids_on_gpu;
    }

    const ggml_tensor * table   = nullptr;
    ggml_tensor       * raw     = nullptr; // [ne0, n_tok] in table->type
    ggml_tensor       * raw_ids = nullptr; // I32 [n_tok] = {0..n_tok-1}
    int64_t             n_tok   = 0;
    llama_pinned_upload_ring * pf_upload = nullptr;
    ggml_backend_t      gpu_be  = nullptr;
    std::vector<uint8_t> raw_buf;
    std::vector<int32_t> raw_iota;
};

llama_model_qwen4exp::graph::graph(const llm_graph_params & params) :
    llm_build_delta_net_base(params) {
    const int64_t hc = hparams.dsv4_hc_mult;
    const auto * b1_ffn = params.b1_ffn;
    const int b1_ffn_phase = params.b1_ffn_phase;
    hc_fused_blocked = b1_ffn != nullptr && b1_ffn_phase != 0;

    GGML_ASSERT(hparams.n_embd_head_v() == hparams.n_embd_head_k());

    if (b1_ffn_phase == 2 && b1_ffn) {
        GGML_ASSERT(b1_il1 == b1_il0 + 1 && loras->empty());
        const auto & layer = model.layers[b1_il0];
        ggml_tensor * accumulator = b1_ffn->output;
        if (b1_ffn->grouped_mmid) {
            const auto & bucket = b1_ffn->buckets.at(b1_ffn->bucket_index);
            const int64_t count = (int64_t) bucket.rows.size();
            GGML_ASSERT(count > 0 && bucket.experts.size() == (size_t) count);
            // Buckets are expert-major. Restrict the bank to the experts
            // actually present so indexed MMQ sizes its launch from their
            // real row count rather than averaging across the entire model.
            static const bool interval_views = !std::getenv("LLAMA_B1_FFN_INTERVAL") ||
                    std::atoi(std::getenv("LLAMA_B1_FFN_INTERVAL")) != 0;
            const int64_t first_expert = interval_views ? bucket.experts.front() : 0;
            const int64_t expert_count = interval_views ? bucket.experts.back() - first_expert + 1 : hparams.n_expert;
            GGML_ASSERT(first_expert >= 0 && expert_count > 0 && first_expert + expert_count <= hparams.n_expert);
            const auto bank_view = [&](ggml_tensor * w) {
                GGML_ASSERT(w && first_expert + expert_count <= w->ne[2]);
                auto * v = ggml_view_3d(ctx0, w, w->ne[0], w->ne[1], expert_count,
                        w->nb[1], w->nb[2], first_expert * w->nb[2]);
                ggml_set_name(v, ggml_get_name(w));
                return v;
            };
            const auto scale_view = [&](ggml_tensor * scale) {
                return scale ? ggml_view_1d(ctx0, scale, expert_count, first_expert * scale->nb[0]) : nullptr;
            };
            auto input = std::make_unique<llm_graph_input_b1_bucket>();
            input->bucket = &bucket;
            input->local_experts.reserve(count);
            for (int32_t e : bucket.experts) {
                GGML_ASSERT(e >= first_expert && e < first_expert + expert_count);
                input->local_experts.push_back((int32_t) (e - first_expert));
            }
            input->rows = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, count);
            input->experts = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, 1, count);
            input->weights = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, 1, count);
            ggml_set_input(input->rows);
            ggml_set_input(input->experts);
            ggml_set_input(input->weights);
            ggml_tensor * row_ids = input->rows;
            ggml_tensor * expert_ids = input->experts;
            ggml_tensor * row_weights = input->weights;
            res->add_input(std::move(input));
            ggml_tensor * x = ggml_get_rows(ctx0, b1_ffn->input, row_ids);
            x = ggml_reshape_3d(ctx0, x, n_embd, 1, count);
            ggml_tensor * gate;
            ggml_tensor * up;
            if (layer.ffn_gate_up_exps) {
                ggml_tensor * both = build_lora_mm_id(bank_view(layer.ffn_gate_up_exps), x, expert_ids, scale_view(layer.ffn_up_exps_s));
                const int64_t hidden = both->ne[0] / 2;
                gate = ggml_view_3d(ctx0, both, hidden, 1, count, both->nb[1], both->nb[2], 0);
                up = ggml_view_3d(ctx0, both, hidden, 1, count, both->nb[1], both->nb[2], hidden * both->nb[0]);
            } else {
                up = build_lora_mm_id(bank_view(layer.ffn_up_exps), x, expert_ids, scale_view(layer.ffn_up_exps_s));
                gate = build_lora_mm_id(bank_view(layer.ffn_gate_exps), x, expert_ids, scale_view(layer.ffn_gate_exps_s));
            }
            const float limit = hparams.swiglu_clamp_exp[b1_il0];
            ggml_tensor * activated;
            if (layer.ffn_gate_exps && limit > 1e-6f) {
                up = ggml_clamp(ctx0, up, -limit, limit);
                gate = ggml_clamp(ctx0, ggml_silu(ctx0, gate), -INFINITY, limit);
                activated = ggml_mul(ctx0, gate, up);
            } else {
                activated = ggml_swiglu_split(ctx0, gate, up);
            }
            ggml_tensor * down = build_lora_mm_id(bank_view(layer.ffn_down_exps), activated, expert_ids, scale_view(layer.ffn_down_exps_s));
            down = ggml_reshape_2d(ctx0, down, n_embd, count);
            down = ggml_mul(ctx0, down, row_weights);
            // All expert GEMMs share the bucket, while each scatter span keeps
            // unique rows. Chaining the accumulator orders overlapping spans.
            for (const auto & span : bucket.spans) {
                auto * ids = ggml_view_1d(ctx0, row_ids, span.count, span.offset * sizeof(int32_t));
                auto * values = ggml_view_2d(ctx0, down, n_embd, span.count, down->nb[1], span.offset * down->nb[1]);
                auto * previous = ggml_get_rows(ctx0, accumulator, ids);
                accumulator = ggml_set_rows(ctx0, accumulator, ggml_add(ctx0, previous, values), ids);
                ggml_build_forward_expand(gf, accumulator);
            }
            return;
        }
        const auto expert_view = [&](ggml_tensor * w, size_t e) {
            auto * v = ggml_view_2d(ctx0, w, w->ne[0], w->ne[1], w->nb[1], e * w->nb[2]);
            ggml_set_name(v, ggml_get_name(w));
            return v;
        };
        const auto expert_scale = [&](ggml_tensor * scale, size_t e) {
            return scale ? ggml_view_1d(ctx0, scale, 1, e * scale->nb[0]) : nullptr;
        };
        size_t piece = 0;
        for (size_t e = 0; e < b1_ffn->expert_rows.size(); ++e) {
            const auto & rows = b1_ffn->expert_rows[e];
            const auto & weights = b1_ffn->expert_weights[e];
            for (size_t offset = 0; offset < rows.size(); offset += b1_ffn->max_rows, ++piece) {
                if (piece < b1_ffn->piece_first || piece - b1_ffn->piece_first >= b1_ffn->piece_count) {
                    continue;
                }
                const size_t count = std::min<size_t>(b1_ffn->max_rows, rows.size() - offset);
                auto input = std::make_unique<llm_graph_input_b1_rows>();
                input->row_data = &rows;
                input->weight_data = &weights;
                input->offset = offset;
                input->count = count;
                input->rows = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, count);
                input->weights = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, 1, count);
                ggml_set_input(input->rows);
                ggml_set_input(input->weights);
                ggml_tensor * row_ids = input->rows;
                ggml_tensor * row_weights = input->weights;
                res->add_input(std::move(input));
                ggml_tensor * x = ggml_get_rows(ctx0, b1_ffn->input, row_ids);
                ggml_tensor * gate;
                ggml_tensor * up;
                if (layer.ffn_gate_up_exps) {
                    ggml_tensor * gate_up = build_lora_mm(expert_view(layer.ffn_gate_up_exps, e), x, expert_scale(layer.ffn_up_exps_s, e));
                    const int64_t hidden = gate_up->ne[0] / 2;
                    gate = ggml_view_2d(ctx0, gate_up, hidden, count, gate_up->nb[1], 0);
                    up = ggml_view_2d(ctx0, gate_up, hidden, count, gate_up->nb[1], hidden * gate_up->nb[0]);
                } else {
                    up = build_lora_mm(expert_view(layer.ffn_up_exps, e), x, expert_scale(layer.ffn_up_exps_s, e));
                    gate = build_lora_mm(expert_view(layer.ffn_gate_exps, e), x, expert_scale(layer.ffn_gate_exps_s, e));
                }
                const float limit = hparams.swiglu_clamp_exp[b1_il0];
                ggml_tensor * activated;
                if (layer.ffn_gate_exps && limit > 1e-6f) {
                    up = ggml_clamp(ctx0, up, -limit, limit);
                    gate = ggml_clamp(ctx0, ggml_silu(ctx0, gate), -INFINITY, limit);
                    activated = ggml_mul(ctx0, gate, up);
                } else {
                    activated = ggml_swiglu_split(ctx0, gate, up);
                }
                ggml_tensor * down = build_lora_mm(expert_view(layer.ffn_down_exps, e), activated, expert_scale(layer.ffn_down_exps_s, e));
                down = ggml_mul(ctx0, down, row_weights);
                // Expert-major order changes only the order of the exact weighted additions.
                ggml_tensor * previous = ggml_get_rows(ctx0, accumulator, row_ids);
                accumulator = ggml_set_rows(ctx0, accumulator, ggml_add(ctx0, previous, down), row_ids);
                ggml_build_forward_expand(gf, accumulator);
            }
        }
        return;
    }
    if (b1_ffn_phase == 4 && b1_ffn) {
        res->t_embd = build_layer_ffn(b1_ffn->input, b1_il0);
        ggml_build_forward_expand(gf, res->t_embd);
        return;
    }
    if (b1_ffn_phase == 3 && b1_ffn) {
        GGML_ASSERT(b1_il1 == b1_il0 + 1);
        ggml_tensor * combined = build_hc_combine(b1_carry, b1_ffn->output, b1_ffn->inject, b1_il0);
        combined = build_cvec(combined, b1_il0);
        ggml_build_forward_expand(gf, ggml_cpy(ctx0, combined, b1_carry));
        return;
    }

    // [B1] layer range of this graph: the whole model unless the layer-major prefill builds one slice of it
    const int  b1_l0    = b1_il0;
    const int  b1_l1    = b1_il1 < 0 ? (int) n_layer : b1_il1;
    const bool b1_full  = b1_l0 == 0 && b1_l1 == (int) n_layer;
    const bool b1_first = b1_l0 == 0;
    const bool b1_last  = b1_l1 == (int) n_layer;
    GGML_ASSERT(0 <= b1_l0 && b1_l0 < b1_l1 && b1_l1 <= (int) n_layer);
    GGML_ASSERT((b1_first && b1_last) || b1_carry != nullptr);

    bool b1_has_qsa = false;
    bool b1_has_ple = b1_full;
    for (int il = b1_l0; il < b1_l1; ++il) {
        b1_has_qsa = b1_has_qsa || (!hparams.is_recr(il) && hparams.dsv4_compress_ratios[il] > 0);
        b1_has_ple = b1_has_ple || hparams.is_ple(il);
    }

    // fork (Q4ARCH-G4): in-graph MTP prompt pass (LLAMA_MTP_PROMPT_INGRAPH=1)
    const bool mtp_ig_skip   = b1_last && b1_ffn_phase == 0 && mtp_ingraph.mode == llm_mtp_ingraph_params::MODE_SKIP;
    const bool mtp_ig_keep   = b1_last && b1_ffn_phase == 0 && mtp_ingraph.mode == llm_mtp_ingraph_params::MODE_KEEP;
    const bool mtp_ig_active = mtp_ig_skip || mtp_ig_keep;
    const bool mtp_ig_no_out_ids = (mtp_ig_active && n_outputs == 0) || (mtp_ig_skip && mtp_ingraph.crop_to_carry_only);

    const ggml_backend_dev_t dev0_tok = llama_model_dev_layer(&model, 0);
    const bool dev0_tok_gpu = dev0_tok && ggml_backend_dev_type(dev0_tok) != GGML_BACKEND_DEVICE_TYPE_CPU;
    const bool pf_tok_raw_eligible = llama_pf_packed_inputs_enabled() && n_tokens >= 64 &&
            dev0_tok_gpu && model.split_mode() != LLAMA_SPLIT_MODE_TENSOR;
    const bool win_tok_raw = ((llama_q4s_win_enabled() && n_tokens >= 1 && n_tokens <= 16) || pf_tok_raw_eligible) &&
            cparams.ctx_type == LLAMA_CONTEXT_TYPE_DEFAULT &&
            !cparams.training && b1_full && !mtp_ig_active &&
            ubatch.token != nullptr && !ubatch.is_mixed() &&
            q4s_win_raw_get_rows_ok(model.tok_embd, model.tok_embd->ne[0]) &&
            hparams.n_embd_inp() == hparams.n_embd &&
            hparams.f_embedding_scale == 0.0f &&
            (!loras || loras->empty()) &&
            (!hadamard_inverses || !hadamard_inverses->count(model.tok_embd)) &&
            (!hdmd || !hdmd->inv.count(model.tok_embd));

    ggml_tensor * inpL = nullptr;
    if (b1_first) {
        if (win_tok_raw) {
            ggml_backend_t gpu_be = pf_tok_raw_eligible ? q4_find_backend_for_dev(sched, dev0_tok) : nullptr;
            auto win_inp = std::make_unique<llm_graph_input_win_tok_raw>(
                    model.tok_embd, n_tokens, pf_tok_raw_eligible ? pf_upload : nullptr, gpu_be);
            win_inp->raw = ggml_new_tensor_2d(ctx0, model.tok_embd->type, model.tok_embd->ne[0], n_tokens);
            ggml_set_input(win_inp->raw);
            cb(win_inp->raw, "win_tok_raw", -1);
            win_inp->raw_ids = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tokens);
            ggml_set_input(win_inp->raw_ids);
            cb(win_inp->raw_ids, "win_tok_raw_ids", -1);
            if (gpu_be != nullptr) {
                ggml_backend_sched_set_tensor_backend(sched, win_inp->raw, gpu_be);
                ggml_backend_sched_set_tensor_backend(sched, win_inp->raw_ids, gpu_be);
            }
            ggml_tensor * raw = win_inp->raw;
            ggml_tensor * ids = win_inp->raw_ids;
            res->add_input(std::move(win_inp));
            inpL = ggml_get_rows(ctx0, raw, ids);
            if (gpu_be != nullptr) {
                ggml_backend_sched_set_tensor_backend(sched, inpL, gpu_be);
            }
            res->t_inp_embd = inpL;
            cb(inpL, "embd", -1);
        } else {
            inpL = build_inp_embd(model.tok_embd);
        }
        cb(inpL, "model.input_embed", -1);
        ggml_build_forward_expand(gf, inpL);
    }

    auto * inp = build_inp_mem_hybrid();

    // qwen4exp always builds llama_memory_hybrid_idx, so this downcast is safe
    // the indexer cache inside it is absent when the GGUF has no indexer tensors
    const auto * mctx_hyb = static_cast<const llama_memory_hybrid_idx_context *>(inp->mctx);

    const llama_kv_cache_context * mctx_idx = mctx_hyb->get_idx();
    if (mctx_idx) {
        GGML_ASSERT(mctx_idx->get_n_kv() == inp->mctx->get_attn()->get_n_kv() &&
                "the indexer cache must track the attention cache cell for cell");
    }

    // the QSA layers share one set of k-pool inputs
    // the CUDA lightning indexer takes 32 or 64 heads, QSA has a few, so it scores with plain ops
    llm_graph_input_kpool * inp_kpool = nullptr;
    if (mctx_idx && hparams.indexer_kpool > 0 && b1_has_qsa) {
        inp_kpool = build_inp_kpool(mctx_hyb);
    }

    ggml_tensor * inp_pos     = build_inp_pos();
    ggml_tensor * inp_out_ids = (b1_last && !mtp_ig_no_out_ids) ? build_inp_out_ids() : nullptr;

    ggml_tensor * ple_emb = nullptr;
    if (hparams.ple_n_heads > 0 && b1_has_ple) {
        ple_emb = build_inp_ple(mctx_hyb);
        // make sure ple_emb and build_inp_embd are in the same graph split
        ggml_build_forward_expand(gf, ple_emb);
    }

    if (llama_q4s_win_enabled() && cparams.ctx_type == LLAMA_CONTEXT_TYPE_DEFAULT && b1_full && n_tokens >= 1 && n_tokens <= 16) {
        static std::atomic<bool> logged_win{false};
        if (!logged_win.exchange(true)) {
            LLAMA_LOG_WARN("[Q4S-WIN] target single-graph window active (tok_raw=%d, dev_kpool=%d, n_tokens=%lld)\n",
                    win_tok_raw ? 1 : 0, (inp_kpool && mctx_hyb->has_dev_kpool()) ? 1 : 0, (long long) n_tokens);
        }
    }

    ggml_tensor * res_hc = nullptr;
    if (b1_first) {
        // the wide residual starts as hc identical copies of the embedding
        res_hc = ggml_repeat_4d(ctx0,
                ggml_reshape_3d(ctx0, inpL, n_embd, 1, n_tokens),
                n_embd, hc, n_tokens, 1);
        cb(res_hc, "hc_init", -1);
        // make sure hc_init is in the same graph split as the first layer (-sm tensor)
        ggml_build_forward_expand(gf, res_hc);
    } else {
        // [B1] the hidden state the previous layer range left for this ubatch
        GGML_ASSERT(b1_carry->type == GGML_TYPE_F32 && b1_carry->ne[0] == n_embd && b1_carry->ne[1] == hc &&
                    b1_carry->ne[2] == n_tokens);
        res_hc = b1_carry;
    }

    // fork (LOOPQFN): execution order. Loop off: the layer range as before. Loop on (whole graph only, B1 refuses it):
    // prelude + core pass 0, the (T-1) pass slots, then the coda.
    // Looped Qwen3.8 Flash-Next loop support ported from alesha-pro's looped-qwen4exp work (MIT), adapter: https://huggingface.co/alesha-pro/Looped-Qwen3.8-Flash-Next. Loop design: Jason Titus.
    const auto & qm = static_cast<const llama_model_qwen4exp &>(model);
    const bool loop_loaded = qm.loop_on();
    const int  loop_T_active = (loop_loaded && params.n_loop_passes > 0)
        ? std::clamp<int>(params.n_loop_passes, 1, (int) qm.loop_T)
        : (int) qm.loop_T;
    const bool loop = loop_loaded && loop_T_active > 1;
    GGML_ASSERT(!loop_loaded || (b1_full && b1_ffn == nullptr));
    std::vector<int> order;
    if (!loop_loaded) {
        for (int il = b1_l0; il < b1_l1; ++il) {
            order.push_back(il);
        }
    } else {
        const int ce = (int) qm.loop_end, nc = ce - (int) qm.loop_start, np = qm.loop_n_phys;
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
    }
    const int il_last = loop_loaded ? order.back() : (int) n_layer - 1;
    // loop state: anchor = prelude output, m_prev = the last pass output (with its per-stream norm)
    ggml_tensor * loop_anchor = nullptr, * loop_m_prev = nullptr, * loop_m_norm = nullptr;
    const float loop_eps = hparams.f_norm_rms_eps;
    // a gate-table column as an [n_embd, hc] row that broadcasts over the tokens
    auto col = [&](ggml_tensor * t, int c) {
        return ggml_view_2d(ctx0, t, n_embd, hc, n_embd*t->nb[0], c*t->nb[1]);
    };
    // per-stream sqrt(mean(x^2) + eps), [1, hc, T]
    auto rms_stream = [&](ggml_tensor * x) {
        return ggml_sqrt(ctx0, ggml_scale_bias(ctx0, ggml_mean(ctx0, ggml_sqr(ctx0, x)), 1.0f, loop_eps));
    };
    auto flat = [&](ggml_tensor * x) {
        return ggml_reshape_2d(ctx0, x, n_embd*hc, x->ne[2]);
    };
    // loop design and adapter: Jason Titus (loopedqwen, MIT). delta_rms_match: each stream of the low-rank delta is scaled
    // to the RMS of the state stream it joins, d * rms(ref) / rms(d)
    auto match_rms = [&](ggml_tensor * d, ggml_tensor * ref) {
        return ggml_mul(ctx0, d, ggml_div(ctx0, rms_stream(ref), rms_stream(d)));
    };

    const bool tap_hc_mean = resolve_tap_hc_mean(cparams.embeddings_layer_inp_hc_mean, std::getenv("LLAMA_DFLASH_TAP_MODE"));
    const bool tap_n_layer = tap_hc_mean && b1_last && b1_ffn_phase == 0 &&
            (size_t) n_layer < cparams.embeddings_layer_inp.size() && cparams.embeddings_layer_inp[n_layer];
    bool deferred_crop_before_nextn = false;

    bool mtp_ig_cropped_carry = false;
    int hydra_until = -1; // [HYDRA] layers below this were built by a data-parallel block
    for (size_t oi = 0; oi < order.size(); ++oi) {
        const int il = order[oi];
        if (il < hydra_until) {
            continue;
        }
        if (llama_hydra_dp_layer(model, il)) {
            // a run of data-parallel layers (GDN / QSA attention, MoE, PLE; llama-hydra.h): each card runs whole layers over the rows of
            // its own sequences. Plain K/V only (no SJ-KVaRN), no MoE cache, no MTP
            GGML_ASSERT(!loop_loaded && b1_full && b1_first && !mtp_ig_active && "HYDRA: looped / B1 / in-graph MTP graphs are not supported");
            GGML_ASSERT(moe_cache == nullptr && moe_stream == nullptr && moe_route_skip == nullptr && moe_onechain_bank == nullptr && "HYDRA: the MoE cache / streamer is off in a data-parallel block");
            GGML_ASSERT((!loras || loras->empty()) && "HYDRA: LoRA is not supported in a data-parallel block");
            GGML_ASSERT(cparams.ctx_type == LLAMA_CONTEXT_TYPE_DEFAULT && "HYDRA: target context only");
            int il_end = il;
            while (il_end < (int) n_layer && llama_hydra_dp_layer(model, il_end) && il_end - il < 64) {
                GGML_ASSERT(!hparams.is_ple(il_end) || ple_emb != nullptr);
                GGML_ASSERT(!((size_t) il_end < cparams.embeddings_layer_inp.size() && cparams.embeddings_layer_inp[il_end]) && "HYDRA: layer-input capture");
                il_end++;
            }
            res_hc = build_hydra_block(res_hc, il, il_end, inp->get_attn(), inp->get_recr(), inp_pos,
                [&](ggml_tensor * x, int jl, llm_graph_input_attn_kv * sub_attn, llm_graph_input_rs * sub_rs, ggml_tensor * pos) -> ggml_tensor * {
                    rs_rows.clear(); // the conv-state gather is cached per state tensor and graph; each pass gathers its own sequences
                    const auto & ly = layer_of(jl);
                    if (hparams.is_ple(jl)) {
                        // the pass's rows of the per-layer-embedding input (mirrored, row r = ubatch token r)
                        ggml_tensor * e = ggml_view_2d(ctx0, ple_emb, ple_emb->ne[0], n_tokens, ple_emb->nb[1], hydra_off * ple_emb->nb[1]);
                        x = build_ple(sub_rs, e, x, jl);
                    }
                    hc_mix amix = build_hc_mix(x, ly.hc_attn_norm, ly.hc_attn_down, ly.hc_attn_up, ly.hc_attn_inject, ly.hc_attn_down_inject, jl);
                    ggml_tensor * c = hparams.is_recr(jl) ? build_layer_attn_linear(sub_rs, amix.cur, jl) :
                            build_layer_attn_dp(sub_attn, mctx_hyb, inp_kpool, amix.cur, pos, jl);
                    ggml_tensor * r = build_hc_combine(x, c, amix.inject, jl);
                    hc_mix fmix = build_hc_mix(r, ly.hc_ffn_norm, ly.hc_ffn_down, ly.hc_ffn_up, ly.hc_ffn_inject, ly.hc_ffn_down_inject, jl);
                    c = build_layer_ffn(fmix.cur, jl);
                    cb(c, "ffn_out", jl);
                    r = build_hc_combine(r, c, fmix.inject, jl);
                    r = build_cvec(r, jl);
                    cb(r, "l_last", jl);
                    return r;
                }, 2);
            hydra_until = il_end;
            continue;
        }
        if (loop) {
            const int cs = (int) qm.loop_start, ce = (int) qm.loop_end, nc = ce - cs, np = qm.loop_n_phys;
            const int T = loop_T_active;
            loop_cur = nullptr;
            loop_combo = -1;
            if (il == cs) {
                loop_anchor = res_hc;
            }
            if (il >= np) {
                const int p = 1 + (il - np)/nc, j = (il - np) % nc;
                loop_combo = (T - 1)*(T - 2)/2 + (p - 1);
                if (j == 0) {
                    // workspace entry: anchor + tanh(gs) (s_hat - anchor) + gm B_e A_e [ns; na],
                    // ns = norm_s(m_prev), s_hat = ns * rms(anchor) per stream
                    loop_m_prev = res_hc;
                    loop_m_norm = ggml_rms_norm(ctx0, loop_m_prev, loop_eps);
                    ggml_tensor * ns = ggml_mul(ctx0, loop_m_norm, qm.loop_ws_norm_s);
                    ggml_tensor * na = ggml_mul(ctx0, ggml_rms_norm(ctx0, loop_anchor, loop_eps), qm.loop_ws_norm_a);
                    ggml_tensor * s_hat = ggml_mul(ctx0, ns, rms_stream(loop_anchor));
                    ggml_tensor * delta = ggml_mul_mat(ctx0, qm.loop_ws_entry_b,
                            ggml_mul_mat(ctx0, qm.loop_ws_entry_a, ggml_concat(ctx0, flat(ns), flat(na), 0)));
                    if (qm.loop_delta_rms) {
                        delta = match_rms(ggml_reshape(ctx0, delta, loop_anchor), loop_anchor);
                    }
                    ggml_tensor * x = ggml_add(ctx0, loop_anchor,
                            ggml_mul(ctx0, ggml_sub(ctx0, s_hat, loop_anchor), col(qm.loop_ws_gs, loop_combo)));
                    res_hc = ggml_add(ctx0, x, ggml_mul(ctx0, ggml_reshape(ctx0, delta, x), col(qm.loop_ws_gm, loop_combo)));
                    cb(res_hc, "loop_ws_out", il);
                }
                // cross-pass mixer: x + dk x + g B_m A_m (norm_j(m_prev))
                const auto & c = qm.loop_cores[j];
                if (c.mix_a) { // a core layer without a mixer slot keeps its input (the Qwen4 adapter has them at the QSA layers)
                    ggml_tensor * u = ggml_mul(ctx0, loop_m_norm, c.mix_norm);
                    ggml_tensor * delta = ggml_mul_mat(ctx0, c.mix_b, ggml_mul_mat(ctx0, c.mix_a, flat(u)));
                    delta = ggml_reshape(ctx0, delta, res_hc);
                    if (qm.loop_delta_rms) {
                        delta = match_rms(delta, res_hc);
                    }
                    res_hc = ggml_add(ctx0, ggml_add(ctx0, res_hc, ggml_mul(ctx0, res_hc, col(c.mix_dk, loop_combo))),
                            ggml_mul(ctx0, delta, col(c.mix_g, loop_combo)));
                    cb(res_hc, "loop_mix_out", il);
                }
                loop_cur = c.lora;
            } else {
                if (il >= ce && il < ce + (int) qm.loop_coda_n) {
                    loop_cur = qm.loop_codas[il - ce].lora;
                }
            }
        }

        // fork (LOOPQ4): LLAMA_LOOP_ANCHOR_LAYER=N names the full 4-stream input of layer N "loop_anchor-N" and keeps it
        // as an output, so llama-loop-anchors can write the shipped runtime's prelude output (the loop trainer's anchor).
        // The rename hides the previous layer's l_last name (cvec / imatrix): set it for the anchors tool only.
        static const int loop_anchor_layer = [] {
            const char * v = getenv("LLAMA_LOOP_ANCHOR_LAYER");
            return v && *v ? atoi(v) : -1;
        }();
        if (il == loop_anchor_layer && !loop_loaded) {
            cb(res_hc, "loop_anchor", il);
            ggml_set_output(res_hc);
            ggml_build_forward_expand(gf, res_hc);
        }

        // Opt-in hc_mean tap mode (dflash.tap_mode=hc_mean or LLAMA_DFLASH_TAP_MODE=hc_mean):
        // tap the mean of the completed wide residual stream across HC streams after layer (il - 1)'s FFN write
        // and before layer il's PLE, instead of the pre-normed folded attention input.
        if (tap_hc_mean && (size_t) il < cparams.embeddings_layer_inp.size() && cparams.embeddings_layer_inp[il]) {
            res->t_layer_inp[il] = build_hc_mean(res_hc);
            cb(res->t_layer_inp[il], "layer_inp", il);
            ggml_build_forward_expand(gf, res->t_layer_inp[il]);
        }

        if (hparams.is_ple(il)) {
            res_hc = build_ple(inp->get_recr(), ple_emb, res_hc, il);
        }

        hc_mix attn_mix = build_hc_mix(res_hc,
                model.layers[il].hc_attn_norm,
                model.layers[il].hc_attn_down,
                model.layers[il].hc_attn_up,
                model.layers[il].hc_attn_inject,
                model.layers[il].hc_attn_down_inject,
                il);
        ggml_tensor * cur = attn_mix.cur;

        // Default tap mode: DFlash drafters read the normalized + HC-mixed attention input [n_embd, T]
        if (!tap_hc_mean && (size_t) il < cparams.embeddings_layer_inp.size() && cparams.embeddings_layer_inp[il]) {
            res->t_layer_inp[il] = cur;
            cb(res->t_layer_inp[il], "layer_inp", il);
            ggml_build_forward_expand(gf, res->t_layer_inp[il]);
        }

        auto cache_serves_layer = [&](int layer_idx) {
            const auto & ly = model.layers[layer_idx];
            const bool is_bucket = ly.has_moe_bucket_split();
            const bool by_cache = moe_cache != nullptr && (is_bucket || moe_cache->get_slot_map(layer_idx, n_tokens, n_expert_used, false));
            const bool by_stream = !is_bucket && moe_stream && moe_stream->get_map(layer_idx) != nullptr &&
                    (!loras || loras->empty()) && moe_onechain_bank == nullptr && moe_route_skip == nullptr;
            if (!by_cache && !by_stream) {
                return false;
            }
            if (by_cache) {
                if (is_bucket) {
                    bool all_cached = true;
                    for (int b = 0; b < ly.bucket_count() && all_cached; ++b) {
                        for (const ggml_tensor * w : { ly.bucket_up(b), ly.bucket_gate(b), ly.bucket_down(b), ly.bucket_gate_up(b) }) {
                            if (w == nullptr) {
                                continue;
                            }
                            const int32_t cil = moe_cache->layer_for_experts(w, layer_idx);
                            if (!moe_cache->get_slot_map(cil, n_tokens, n_expert_used, false) ||
                                    moe_cache->get_experts(w) == nullptr) {
                                all_cached = false;
                                break;
                            }
                        }
                    }
                    if (all_cached) {
                        return true;
                    }
                } else {
                    bool all_cached = true;
                    for (const ggml_tensor * w : { ly.ffn_up_exps, ly.ffn_gate_exps, ly.ffn_down_exps, ly.ffn_gate_up_exps }) {
                        if (w != nullptr && moe_cache->get_experts(w) == nullptr) {
                            all_cached = false;
                            break;
                        }
                    }
                    if (all_cached) {
                        return true;
                    }
                }
            }
            if (by_stream) {
                bool all_streamed = true;
                for (const ggml_tensor * w : { ly.ffn_up_exps, ly.ffn_gate_exps, ly.ffn_down_exps, ly.ffn_gate_up_exps }) {
                    if (w != nullptr && moe_stream->get_experts(w, layer_idx) == nullptr) {
                        all_streamed = false;
                        break;
                    }
                }
                if (all_streamed) {
                    return true;
                }
            }
            return false;
        };
        const bool prefetch_async_top = []() {
            const char * v = getenv("GGML_MOE_PREFETCH_ASYNC");
            const int m = v ? atoi(v) : 1;
            return m == 1 || m == 2;
        }();
        if (cparams.moe_prefetch != 0 && !prefetch_async_top && b1_full && n_tokens > 0 && n_tokens <= 8 &&
                cparams.ctx_type == LLAMA_CONTEXT_TYPE_DEFAULT && !cache_serves_layer(il)) {
            cb(cur, "moe_prefetch_layer_start", il);
        }
        ggml_build_forward_expand(gf, cur);

        if (hparams.is_recr(il)) {
            cur = build_layer_attn_linear(inp->get_recr(), cur, il);
        } else {
            cur = build_layer_attn(inp->get_attn(), mctx_hyb, inp_kpool, cur, inp_pos, il);
        }

        if (il == il_last && mtp_ig_skip && mtp_ingraph.crop_to_carry_only && !tap_n_layer) {
            // fork (Q4ARCH-G4): skipped prompt chunk needs only the final carry row
            const int64_t last = n_tokens - 1;
            cur = ggml_view_2d(ctx0, cur, cur->ne[0], 1, cur->nb[1], last * cur->nb[1]);
            if (attn_mix.inject) {
                attn_mix.inject = ggml_view_2d(ctx0, attn_mix.inject, attn_mix.inject->ne[0], 1,
                        attn_mix.inject->nb[1], last * attn_mix.inject->nb[1]);
            }
            res_hc = ggml_view_3d(ctx0, res_hc, n_embd, hc, 1, res_hc->nb[1], res_hc->nb[2], last * res_hc->nb[2]);
            mtp_ig_cropped_carry = true;
        } else if (il == il_last && crop_before_nextn(inp_out_ids)) {
            if (tap_n_layer) {
                // Keep all n_tokens rows through the final layer FFN so layer_inp[n_layer] captures every token.
                deferred_crop_before_nextn = true;
            } else {
                // everything below is per token, so drop the rows that produce no output
                cur = ggml_get_rows(ctx0, cur, inp_out_ids);
                attn_mix.inject = ggml_get_rows(ctx0, attn_mix.inject, inp_out_ids);

                res_hc = ggml_reshape_2d(ctx0, res_hc, n_embd*hc, res_hc->ne[2]);
                res_hc = ggml_get_rows(ctx0, res_hc, inp_out_ids);
                res_hc = ggml_reshape_3d(ctx0, res_hc, n_embd, hc, res_hc->ne[1]);
            }
        }

        res_hc = build_hc_combine(res_hc, cur, attn_mix.inject, il);

        hc_mix ffn_mix = build_hc_mix(res_hc,
                model.layers[il].hc_ffn_norm,
                model.layers[il].hc_ffn_down,
                model.layers[il].hc_ffn_up,
                model.layers[il].hc_ffn_inject,
                model.layers[il].hc_ffn_down_inject,
                il);
        cur = ffn_mix.cur;

        // Predictions use this layer's post-attention FFN input and never feed model math.
        // LLAMA_MOE_PREFETCH_AFTER_FFN defaults on when unset so layer L+1 copies never compete with layer L's own misses.
        static const bool prefetch_after_ffn = [] {
            const char * v = getenv("LLAMA_MOE_PREFETCH_AFTER_FFN");
            return !v || strcmp(v, "0") != 0;
        }();
        std::vector<ggml_tensor *> prefetch_pending;
        const bool og_pf_on = cparams.moe_prefetch != 0 && moe_cache && moe_cache->og_prefetch_active() &&
                !cparams.cb_eval && n_tokens > 0 && n_tokens <= 8 && cparams.ctx_type == LLAMA_CONTEXT_TYPE_DEFAULT;
        if (!og_pf_on && cparams.moe_prefetch != 0 && b1_full && n_tokens > 0 && n_tokens <= 8 &&
                cparams.ctx_type == LLAMA_CONTEXT_TYPE_DEFAULT &&
                strncmp(ggml_backend_dev_name(model.dev_layer(il)), "CUDA", 4) == 0) {
            // The asynchronous path predicts one distance (--moe-prefetch N, -1 = 1) with up to LLAMA_MOE_PREFETCH_K candidates.
            static const int prefetch_k_env = [] {
                const char * v = getenv("LLAMA_MOE_PREFETCH_K");
                return v && v[0] ? std::max(1, std::min(atoi(v), 64)) : 0;
            }();
            const int64_t prefetch_k = prefetch_k_env > 0 ? prefetch_k_env : (cparams.moe_prefetch < 0 ? 12 : 32);
            const int lead = cparams.moe_prefetch < 0 ? (prefetch_async_top ? 1 : 3) : cparams.moe_prefetch;
            for (int d = prefetch_async_top ? lead : 1; d <= lead && oi + d < order.size(); ++d) {
                // fork (LOOPQFN): the layer d steps ahead in execution order. Slot ids throughout, as the MoE cache
                // and the expert streamer plan each visit by its slot; a jump in slot ids (core -> pass slots -> coda) predicts nothing
                const int src = il;
                const int tgt = order[oi + d];
                if (tgt - src != d || cache_serves_layer(tgt)) {
                    continue;
                }
                const auto & future = model.layers[tgt];
                if (!future.ffn_gate_inp) {
                    continue;
                }
                bool supported = true;
                auto gpu = [&](ggml_tensor * t) {
                    supported &= ggml_backend_dev_supports_op(model.dev_layer(il), t);
                    cb(t, "moe_prefetch_gpu", il);
                    return t;
                };
                // Qwen4Exp routes with softmax and has no routing bias.
                ggml_tensor * scores = gpu(ggml_soft_max(ctx0, gpu(build_lora_mm(future.ffn_gate_inp, cur))));
                if (scores->ne[1] > 1) {
                    const int64_t tokens = scores->ne[1];
                    scores = gpu(ggml_cont(ctx0, ggml_transpose(ctx0, scores)));
                    scores = gpu(ggml_pool_2d(ctx0, scores, GGML_OP_POOL_MAX, tokens, 1, tokens, 1, 0, 0));
                    scores = ggml_reshape_1d(ctx0, scores, n_expert);
                }
                ggml_tensor * ids = gpu(ggml_cont(ctx0, gpu(ggml_argsort_top_k(ctx0, scores, std::min<int64_t>(prefetch_async_top ? prefetch_k : 32, n_expert)))));
                // An unsupported predictor must not fall back to CPU execution.
                if (!supported) {
                    continue;
                }
                ggml_format_name(ids, "moe_prefetch-%d-%d", src, tgt);
                ggml_set_output(ids);
                if (prefetch_after_ffn) {
                    prefetch_pending.push_back(ids);
                } else {
                    ggml_build_forward_expand(gf, ids);
                }
            }
        }

        if (b1_ffn_phase == 1 && b1_ffn) {
            GGML_ASSERT(b1_l1 == b1_l0 + 1 && il == b1_l0);
            ggml_build_forward_expand(gf, ggml_cpy(ctx0, res_hc, b1_carry));
            ggml_build_forward_expand(gf, ggml_cpy(ctx0, cur, b1_ffn->input));
            ggml_build_forward_expand(gf, ggml_cpy(ctx0, ffn_mix.inject, b1_ffn->inject));
            // The shared expert initializes the accumulator while the routed experts wait for all prompt rows.
            cur = build_layer_ffn(cur, il);
            ggml_build_forward_expand(gf, ggml_cpy(ctx0, cur, b1_ffn->output));
            return;
        }

        cur = build_layer_ffn(cur, il);
        cb(cur, "ffn_out", il);
        if (!prefetch_pending.empty()) {
            ggml_build_forward_expand(gf, cur);
            for (ggml_tensor * ids : prefetch_pending) {
                ggml_build_forward_expand(gf, ids);
            }
        }

        res_hc = build_hc_combine(res_hc, cur, ffn_mix.inject, il);
        res_hc = build_cvec(res_hc, il);

        // "l_last" is the layer output name that build_cvec and imatrix look for
        cb(res_hc, "l_last", il);

        // Post-FFN async layer-ahead expert prefetch for ONEGRAPH: run target layer's own HC mix + router
        // on the updated post-FFN residual stream so cold experts copy over PCIe during target layer's attention.
        // LLAMA_MOE_PF_LAYERS=all prefetches all layers; default ("full") targets full-attention layers whose
        // 200-400 us compute window hides PCIe copy latency without adding graph overhead to fast GDN layers.
        static const bool og_pf_all_layers = [] {
            const char * e = getenv("LLAMA_MOE_PF_LAYERS");
            return e && strcmp(e, "all") == 0;
        }();
        if (og_pf_on && b1_full && oi + 1 < order.size() &&
                strncmp(ggml_backend_dev_name(model.dev_layer(il)), "CUDA", 4) == 0) {
            const int src = il;
            const int tgt = order[oi + 1];
            const auto & future = model.layers[tgt];
            if (tgt - src == 1 && (og_pf_all_layers || !hparams.is_recr(tgt)) &&
                    future.ffn_gate_inp && future.hc_ffn_norm &&
                    (future.hc_ffn_down_inject || future.hc_ffn_down) && future.hc_ffn_up &&
                    moe_cache->get_slot_map(tgt, n_tokens, n_expert_used, false) != nullptr) {
                hc_mix pred_mix = build_hc_mix(res_hc,
                        future.hc_ffn_norm,
                        future.hc_ffn_down,
                        future.hc_ffn_up,
                        future.hc_ffn_inject,
                        future.hc_ffn_down_inject,
                        tgt);
                ggml_tensor * scores = build_lora_mm(future.ffn_gate_inp, pred_mix.cur);
                if (ggml_backend_dev_supports_op(model.dev_layer(il), scores)) {
                    if (ggml_tensor * pf_node = moe_cache->og_prefetch(ctx0, scores, tgt)) {
                        ggml_backend_sched_set_tensor_backend(sched, pf_node, moe_cache->backend(tgt));
                        ggml_build_forward_expand(gf, pf_node);
                    }
                }
            }
        }
    }

    if (!b1_last) {
        // [B1] hand the hidden state to the next layer range; this graph has no outputs
        GGML_ASSERT(res_hc->type == b1_carry->type && b1_carry->ne[0] == res_hc->ne[0] && b1_carry->ne[1] == res_hc->ne[1] &&
                    b1_carry->ne[2] == res_hc->ne[2]);
        ggml_build_forward_expand(gf, ggml_cpy(ctx0, res_hc, b1_carry));
        return;
    }

    if (tap_n_layer) {
        res->t_layer_inp[n_layer] = build_hc_mean(res_hc);
        cb(res->t_layer_inp[n_layer], "layer_inp", n_layer);
        ggml_build_forward_expand(gf, res->t_layer_inp[n_layer]);
    }
    if (deferred_crop_before_nextn && !mtp_ig_active && inp_out_ids != nullptr) {
        res_hc = ggml_reshape_2d(ctx0, res_hc, n_embd*hc, res_hc->ne[2]);
        res_hc = ggml_get_rows(ctx0, res_hc, inp_out_ids);
        res_hc = ggml_reshape_3d(ctx0, res_hc, n_embd, hc, res_hc->ne[1]);
    }

    if (mtp_ig_skip) {
        // fork (Q4ARCH-G4): skipped prompt chunk updates only the persistent 1-row device carry
        GGML_ASSERT(mtp_ingraph.carry != nullptr);
        ggml_tensor * h_flat = ggml_reshape_2d(ctx0, res_hc, n_embd*hc, res_hc->ne[2]);
        ggml_tensor * h_last = res_hc->ne[2] == 1
                ? h_flat
                : ggml_view_2d(ctx0, h_flat, n_embd*hc, 1, h_flat->nb[1], (res_hc->ne[2] - 1)*h_flat->nb[1]);
        ggml_build_forward_expand(gf, ggml_cpy(ctx0, h_last, mtp_ingraph.carry));
        if (n_outputs == 0) {
            return;
        }
        if (!mtp_ig_cropped_carry) {
            if (inp_out_ids != nullptr) {
                res_hc = ggml_reshape_2d(ctx0, res_hc, n_embd*hc, res_hc->ne[2]);
                res_hc = ggml_get_rows(ctx0, res_hc, inp_out_ids);
                res_hc = ggml_reshape_3d(ctx0, res_hc, n_embd, hc, res_hc->ne[1]);
            } else if (mtp_ingraph.crop_to_carry_only && res_hc->ne[2] > 1) {
                res_hc = ggml_view_3d(ctx0, res_hc, n_embd, hc, 1, res_hc->nb[1], res_hc->nb[2], (res_hc->ne[2] - 1)*res_hc->nb[2]);
            }
        }
    } else if (mtp_ig_keep) {
        // fork (Q4ARCH-G4): kept prompt chunk runs the MTP K/V-only block inside this target graph
        GGML_ASSERT(mtp_ingraph.carry != nullptr && mtp_ingraph.mctx_dft != nullptr);
        GGML_ASSERT(hparams.n_layer_nextn == 1 && "in-graph MTP prompt pass requires a single MTP block");
        const int il_mtp = (int) hparams.n_layer();
        const auto & mtp_layer = model.layers[il_mtp];
        ggml_tensor * tok_embd_w = mtp_layer.nextn.embed_tokens ? mtp_layer.nextn.embed_tokens : model.tok_embd;
        GGML_ASSERT(tok_embd_w && (mtp_layer.nextn.eh_proj || (mtp_layer.nextn.eh_proj_embd && mtp_layer.nextn.eh_proj_hidden)) && mtp_layer.nextn.enorm && mtp_layer.nextn.hnorm);

        ggml_tensor * h_tgt = ggml_reshape_2d(ctx0, res_hc, n_embd*hc, n_tokens);
        ggml_tensor * h_mtp = n_tokens == 1
                ? mtp_ingraph.carry
                : ggml_concat(ctx0, mtp_ingraph.carry,
                        ggml_view_2d(ctx0, h_tgt, n_embd*hc, n_tokens - 1, h_tgt->nb[1], 0), 1);

        // Reuse inpL when tok_embd sits on host (avoids a second CPU split); otherwise gather on device right before MTP
        ggml_tensor * mtp_tok = nullptr;
        if (b1_first && !mtp_layer.nextn.embed_tokens && inpL &&
                tok_embd_w->buffer && ggml_backend_buffer_is_host(tok_embd_w->buffer)) {
            mtp_tok = inpL;
        } else if (b1_first && res->t_inp_tokens != nullptr) {
            mtp_tok = ggml_get_rows(ctx0, tok_embd_w, res->t_inp_tokens);
        } else {
            mtp_tok = build_inp_embd(tok_embd_w);
        }
        cb(mtp_tok, "mtp_tok_embd", il_mtp);

        static const bool qwen4_mtp_comb_fused = [] {
            const char * e = std::getenv("LLAMA_QWEN4_MTP_COMB_FUSED");
            return e == nullptr || std::strcmp(e, "0") != 0;
        }();
        ggml_tensor * mtp_hc = nullptr;
        if (!mtp_layer.nextn.eh_proj) {
            ggml_tensor * hn = build_norm(ggml_reshape_3d(ctx0, h_mtp, n_embd, hc, n_tokens),
                    mtp_layer.nextn.hnorm, nullptr, LLM_NORM_RMS, il_mtp);
            ggml_tensor * en = build_norm(mtp_tok, mtp_layer.nextn.enorm, nullptr, LLM_NORM_RMS, il_mtp);
            en = ggml_repeat_4d(ctx0, ggml_reshape_3d(ctx0, en, n_embd, 1, n_tokens), n_embd, hc, n_tokens, 1);
            ggml_tensor * e2 = ggml_reshape_2d(ctx0, ggml_cont(ctx0, en), n_embd, hc*n_tokens);
            ggml_tensor * h2 = ggml_reshape_2d(ctx0, ggml_cont(ctx0, hn), n_embd, hc*n_tokens);
            mtp_hc = ggml_reshape_3d(ctx0, ggml_add(ctx0,
                    build_lora_mm(mtp_layer.nextn.eh_proj_embd, e2),
                    build_lora_mm(mtp_layer.nextn.eh_proj_hidden, h2)), n_embd, hc, n_tokens);
        } else {
            ggml_tensor * eh_input = nullptr;
            const bool can_fuse = qwen4_mtp_comb_fused &&
                mtp_tok->type == GGML_TYPE_F32 && h_mtp->type == GGML_TYPE_F32 &&
                ggml_is_contiguous(mtp_tok) && ggml_is_contiguous(h_mtp) &&
                (mtp_layer.nextn.enorm->type == GGML_TYPE_F32 || mtp_layer.nextn.enorm->type == GGML_TYPE_F16 || mtp_layer.nextn.enorm->type == GGML_TYPE_BF16) &&
                (mtp_layer.nextn.hnorm->type == GGML_TYPE_F32 || mtp_layer.nextn.hnorm->type == GGML_TYPE_F16 || mtp_layer.nextn.hnorm->type == GGML_TYPE_BF16) &&
                ggml_is_contiguous(mtp_layer.nextn.enorm) && ggml_is_contiguous(mtp_layer.nextn.hnorm);
            if (can_fuse) {
                eh_input = ggml_qwen4_mtp_comb(ctx0, mtp_tok, h_mtp, mtp_layer.nextn.enorm, mtp_layer.nextn.hnorm,
                        nullptr, hparams.f_norm_rms_eps, (int32_t) hc);
            } else {
                ggml_tensor * hn = build_norm(ggml_reshape_3d(ctx0, h_mtp, n_embd, hc, n_tokens),
                        mtp_layer.nextn.hnorm, nullptr, LLM_NORM_RMS, il_mtp);
                ggml_tensor * en = build_norm(mtp_tok, mtp_layer.nextn.enorm, nullptr, LLM_NORM_RMS, il_mtp);
                en = ggml_repeat_4d(ctx0, ggml_reshape_3d(ctx0, en, n_embd, 1, n_tokens), n_embd, hc, n_tokens, 1);
                eh_input = ggml_concat(ctx0, en, hn, 0);
            }

            // Match graph_mtp semantics: batch [2*n_embd, hc, T] -> [2*n_embd, hc*T] only when LLAMA_MTP_EH_BATCH=1
            static const bool batch_eh = [] {
                const char * value = std::getenv("LLAMA_MTP_EH_BATCH");
                return value != nullptr && std::strcmp(value, "1") == 0;
            }();
            const bool eh_batched = (batch_eh || mtp_layer.nextn.eh_proj->type == GGML_TYPE_Q8_0) && n_tokens > 1 && ggml_is_contiguous(eh_input);
            if (eh_batched) {
                eh_input = ggml_reshape_2d(ctx0, eh_input, 2*n_embd, hc*n_tokens);
            }
            mtp_hc = build_lora_mm(mtp_layer.nextn.eh_proj, eh_input, mtp_layer.nextn.eh_proj_s);
            if (eh_batched) {
                mtp_hc = ggml_reshape_3d(ctx0, mtp_hc, n_embd, hc, n_tokens);
            }
        }
        cb(mtp_hc, "mtp_eh_proj", il_mtp);

        hc_mix mtp_attn_mix = build_hc_mix(mtp_hc, mtp_layer.hc_attn_norm, mtp_layer.hc_attn_down,
                mtp_layer.hc_attn_up, mtp_layer.hc_attn_inject, mtp_layer.hc_attn_down_inject, il_mtp);
        ggml_tensor * mtp_cur = mtp_attn_mix.cur;

        const auto * mctx_dft_hyb = static_cast<const llama_memory_hybrid_idx_context *>(mtp_ingraph.mctx_dft);
        if (mctx_dft_hyb->get_idx() && hparams.indexer_kpool > 0 && hparams.dsv4_compress_ratios[il_mtp] > 0) {
            GGML_ASSERT(mctx_dft_hyb->get_idx()->get_n_kv() == mctx_dft_hyb->get_attn()->get_n_kv() &&
                    "the indexer cache must track the attention cache cell for cell");
            auto * inp_dft_kpool = build_inp_kpool(mctx_dft_hyb, /*store_only=*/ true, /*for_mtp_ingraph=*/ true);
            build_qsa_store(mctx_dft_hyb, inp_dft_kpool, mtp_cur, il_mtp);
        }

        auto * inp_dft_attn = build_attn_inp_kv_store(mctx_dft_hyb->get_attn());
        ggml_tensor * Kcur = build_lora_mm(mtp_layer.wk, mtp_cur, mtp_layer.wk_s);
        cb(Kcur, "Kcur", il_mtp);
        ggml_tensor * Vcur = build_lora_mm(mtp_layer.wv, mtp_cur, mtp_layer.wv_s);
        cb(Vcur, "Vcur", il_mtp);
        Kcur = ggml_reshape_3d(ctx0, Kcur, hparams.n_embd_head_k(), n_head_kv, n_tokens);
        Kcur = build_norm(Kcur, mtp_layer.attn_k_norm, nullptr, LLM_NORM_RMS, il_mtp);
        cb(Kcur, "Kcur_normed", il_mtp);
        Vcur = ggml_reshape_3d(ctx0, Vcur, hparams.n_embd_head_v(), n_head_kv, n_tokens);
        Kcur = build_rope(Kcur, inp_pos, il_mtp);
        cb(Kcur, "Kcur", il_mtp);
        cb(Vcur, "Vcur", il_mtp);
        build_attn_store(inp_dft_attn, Kcur, Vcur, il_mtp);

        // Update device carry AFTER MTP stores are expanded into gf so h_mtp reads the prior carry first
        ggml_tensor * h_last = ggml_view_2d(ctx0, h_tgt, n_embd*hc, 1, h_tgt->nb[1], (n_tokens - 1)*h_tgt->nb[1]);
        ggml_build_forward_expand(gf, ggml_cpy(ctx0, h_last, mtp_ingraph.carry));

        if (n_outputs == 0) {
            return;
        }
        if (inp_out_ids != nullptr) {
            res_hc = ggml_reshape_2d(ctx0, res_hc, n_embd*hc, res_hc->ne[2]);
            res_hc = ggml_get_rows(ctx0, res_hc, inp_out_ids);
            res_hc = ggml_reshape_3d(ctx0, res_hc, n_embd, hc, res_hc->ne[1]);
        }
    } else {
        // the MTP head reads the hc-wide residual, before the final mixer
        res->t_h_nextn = ggml_reshape_2d(ctx0, res_hc, n_embd*hc, res_hc->ne[2]);
        cb(res->t_h_nextn, "h_nextn", -1);
        ggml_build_forward_expand(gf, res->t_h_nextn);

        if (crop_after_nextn(inp_out_ids)) {
            res_hc = ggml_reshape_2d(ctx0, res_hc, n_embd*hc, res_hc->ne[2]);
            res_hc = ggml_get_rows(ctx0, res_hc, inp_out_ids);
            res_hc = ggml_reshape_3d(ctx0, res_hc, n_embd, hc, res_hc->ne[1]);
        }
    }

    // the final mixer is the output norm: there is no separate one
    hc_mix head_mix = build_hc_mix(res_hc,
            model.hc_head_norm, model.hc_head_down, model.hc_head_up,
            nullptr, nullptr, -1);
    ggml_tensor * cur = head_mix.cur;

    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    ggml_tensor * head_in = cur;
    if (model.output_tier[0] != nullptr) {
        const int n_tiers = model.output_tier[2] ? 3 : model.output_tier[1] ? 2 : 1;
        for (int t = 0; t < n_tiers; ++t) {
            if (hadamard_rotations != nullptr && hadamard_rotations->count(model.output_tier[t])) {
                GGML_ABORT("qwen4exp: a Hadamard rotation on the frequency-tiered output head is not supported");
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

// QSA k-pool inputs, shared by the QSA layers: blocks of compress_ratio cells in sequence order, see llama_memory_hybrid_idx
class llama_model_qwen4exp::llm_graph_input_kpool : public llm_graph_input_i {
public:
    llm_graph_input_kpool(const llama_memory_hybrid_idx_context * mctx, uint32_t kpool) : mctx(mctx), kpool(kpool) {}
    virtual ~llm_graph_input_kpool() = default;

    void set_input(const llama_ubatch * ubatch) override {
        if (source) {
            if (!new_pool_idxs || !new_pool_idxs->buffer || !source->new_pool_idxs || !source->new_pool_idxs->buffer ||
                    !new_pool_rep || !new_pool_rep->buffer || !source->new_pool_rep || !source->new_pool_rep->buffer ||
                    !source->k_idxs || !source->k_idxs->buffer) {
                return;
            }
            const bool has_pos = new_pool_pos && new_pool_pos->buffer;
            GGML_ASSERT(!has_pos || (source->new_pool_pos && source->new_pool_pos->buffer));
            const auto * src_idx = (const int32_t *) source->new_pool_idxs->data;
            const auto * src_rep = (const int64_t *) source->new_pool_rep->data;
            const auto * src_pos = has_pos ? (const int32_t *) source->new_pool_pos->data : nullptr;
            auto * dst_idx = (int32_t *) new_pool_idxs->data;
            auto * dst_rep = (int64_t *) new_pool_rep->data;
            auto * dst_pos = has_pos ? (int32_t *) new_pool_pos->data : nullptr;
            const int64_t dummy = ((const int64_t *) source->k_idxs->data)[row0];
            for (uint32_t i = 0; i < n_new; ++i) {
                const bool ready = source->new_ready[i] < row0 + width;
                for (uint32_t k = 0; k < kpool; ++k) {
                    dst_idx[(size_t) i*kpool + k] = ready ? src_idx[(size_t) i*kpool + k] : (pad_neg1 ? 0 : (int32_t) dummy);
                }
                dst_rep[i] = ready ? src_rep[i] : (pad_neg1 ? -1 : source->new_dummy[i]);
                if (has_pos) {
                    for (uint32_t d = 0; d < 4; ++d) {
                        dst_pos[(size_t) d*n_new + i] = ready ? src_pos[(size_t) d*n_new + i] : 0;
                    }
                }
            }
            return;
        }
        if (k_idxs && k_idxs->buffer) {
            mctx->get_idx()->set_input_k_idxs(k_idxs, ubatch);
        }
        if (store_only) {
            GGML_ASSERT(!pool_cells && !pool_idxs && !pool_mask && !tail_idxs && storage_cells == 0);
            if (new_pool_idxs && new_pool_idxs->buffer && new_pool_rep && new_pool_rep->buffer) {
                mctx->set_input_kpool_store(new_pool_idxs, new_pool_rep, ubatch,
                        (new_pool_pos && new_pool_pos->buffer) ? new_pool_pos : nullptr, pad_neg1);
            }
            return;
        }
        const int32_t * cells = nullptr;
        const int32_t * idxs  = nullptr;
        int64_t n_pool_scan   = 0;
        if (dev_kpool_backend != nullptr) {
            if (!pool_mask || !pool_mask->buffer || !tail_idxs || !tail_idxs->buffer ||
                    !new_pool_idxs || !new_pool_idxs->buffer || !new_pool_rep || !new_pool_rep->buffer) {
                return;
            }
            mctx->set_input_kpool_dev(dev_kpool_backend, pool_mask, tail_idxs, new_pool_idxs, new_pool_rep,
                                      ubatch, (new_pool_pos && new_pool_pos->buffer) ? new_pool_pos : nullptr, pad_neg1);
            if (storage_cells <= 0) {
                return;
            }
            cells = mctx->get_dev_kpool_host_cells();
            idxs  = mctx->get_dev_kpool_host_idxs();
            n_pool_scan = (int64_t) mctx->get_dev_kpool_n_pool_real();
            GGML_ASSERT(cells != nullptr && idxs != nullptr && n_pool_scan <= pool_cells->ne[0]);
        } else {
            if (!pool_cells || !pool_cells->buffer || !pool_idxs || !pool_idxs->buffer ||
                    !pool_mask || !pool_mask->buffer || !tail_idxs || !tail_idxs->buffer ||
                    !new_pool_idxs || !new_pool_idxs->buffer || !new_pool_rep || !new_pool_rep->buffer) {
                return;
            }
            mctx->set_input_kpool(pool_cells, pool_idxs, pool_mask, tail_idxs, nullptr, new_pool_idxs, new_pool_rep,
                                  ubatch, (new_pool_pos && new_pool_pos->buffer) ? new_pool_pos : nullptr, pad_neg1);
            if (storage_cells <= 0) {
                return;
            }
            cells = (const int32_t *) pool_cells->data;
            idxs  = (const int32_t *) pool_idxs->data;
            n_pool_scan = pool_cells->ne[0];
        }
        if (storage_cells > 0) {
            // A future chain row has no raw key yet. Pool it only after its last member is written.
            const auto * reps = (const int64_t *) new_pool_rep->data;
            auto pool_visible_row = [&](int32_t ip) -> uint32_t {
                for (uint32_t row = 0; ip >= 0 && row < ubatch->n_tokens; ++row) {
                    bool visible;
                    if (pool_mask->type == GGML_TYPE_I32) {
                        const int64_t stride = pool_mask->ne[0];
                        const auto * range = (const int32_t *) pool_mask->data + stride*row;
                        visible = (ip >= range[0] && ip < range[1]) ||
                                (stride == 4 && ip >= range[2] && ip < range[3]);
                    } else {
                        GGML_ASSERT(pool_mask->type == GGML_TYPE_F16);
                        const auto * mask = (const ggml_fp16_t *) ((const char *) pool_mask->data + row*pool_mask->nb[1]);
                        visible = std::isfinite(ggml_fp16_to_fp32(mask[ip]));
                    }
                    if (visible) {
                        return row;
                    }
                }
                return ubatch->n_tokens;
            };
            if (pad_neg1) {
                // Backward lookup from the end for newly appended pools (avoids 524 KiB rep_pool memset + full scan).
                new_ready.assign(n_new, ubatch->n_tokens);
                new_dummy.assign(n_new, -1);
                for (uint32_t i = 0; i < n_new; ++i) {
                    if (reps[i] < 0) {
                        continue;
                    }
                    GGML_ASSERT(reps[i] < storage_cells);
                    int32_t found_ip = -1;
                    for (int64_t ip = n_pool_scan - 1; ip >= 0; --ip) {
                        if (cells[ip] == reps[i] && idxs[ip * kpool] != (int32_t) n_kv) {
                            found_ip = (int32_t) ip;
                            break;
                        }
                    }
                    new_ready[i] = pool_visible_row(found_ip);
                }
            } else {
                rep_pool.assign(storage_cells, -1);
                for (int64_t ip = 0; ip < pool_cells->ne[0]; ++ip) {
                    GGML_ASSERT(cells[ip] >= 0 && cells[ip] < storage_cells);
                    const auto * members = idxs + ip*kpool;
                    if (members[0] != (int32_t) n_kv) {
                        rep_pool[cells[ip]] = (int32_t) ip;
                    } else if (rep_pool[cells[ip]] == -1) {
                        rep_pool[cells[ip]] = -2;
                    }
                }
                new_ready.assign(n_new, ubatch->n_tokens);
                new_dummy.resize(n_new);
                int64_t dummy = 0;
                for (uint32_t i = 0; i < n_new; ++i) {
                    GGML_ASSERT(reps[i] >= 0 && reps[i] < storage_cells);
                    new_ready[i] = pool_visible_row(rep_pool[reps[i]]);
                    // Dummy destinations are distinct and never hold a real pooled key.
                    while (dummy < storage_cells && rep_pool[dummy] != -1) {
                        ++dummy;
                    }
                    GGML_ASSERT(dummy < storage_cells);
                    new_dummy[i] = dummy++;
                }
            }
        }
    }

    bool can_reuse(const llm_graph_params & params) override {
        if (for_mtp_ingraph) {
            // fork (Q4ARCH-G4): rebind draft hybrid-idx memory context on graph reuse
            if (params.mtp_ingraph.mode != llm_mtp_ingraph_params::MODE_KEEP ||
                    params.mtp_ingraph.mctx_dft == nullptr) {
                return false;
            }
            mctx = static_cast<const llama_memory_hybrid_idx_context *>(params.mtp_ingraph.mctx_dft);
        } else {
            mctx = static_cast<const llama_memory_hybrid_idx_context *>(params.mctx);
        }

        const auto * idx = mctx->get_idx();
        if (idx == nullptr) {
            return false;
        }

        if (source) {
            return row0 + width <= params.ubatch.n_tokens && n_new == mctx->get_n_kpool_new();
        }
        if (store_only) {
            // fork: the KV-only graph addresses fixed cache storage, not history-sized pool maps or a n_kv sentinel.
            return !params.cparams.mtp_chain && (for_mtp_ingraph || params.n_outputs == 0) &&
                k_idxs->ne[0] == params.ubatch.n_tokens && n_new == mctx->get_n_kpool_new();
        }
        bool res = true;

        res &= k_idxs->ne[0]     == params.ubatch.n_tokens;
        res &= pool_cells->ne[0] == mctx->get_n_kpool();
        res &= pool_mask->ne[1]  == params.ubatch.n_tokens;
        res &= tail_idxs->ne[1]  == params.ubatch.n_tokens;
        // the scatter mask shape follows n_kv
        res &= n_kv              == idx->get_n_kv();
        res &= n_new             == mctx->get_n_kpool_new();
        res &= tree1seq_live     == mctx->tree1seq_live(&params.ubatch);
        if (dev_kpool_backend != nullptr) {
            res &= mctx->has_dev_kpool() && pool_cells->view_src == mctx->get_dev_pool_cells();
        }

        return res;
    }

    ggml_tensor * k_idxs        = nullptr; // I64 [n_tokens]
    ggml_tensor * pool_cells    = nullptr; // I32 [n_pool]         cell caching each block's pooled key
    ggml_tensor * pool_idxs     = nullptr; // I32 [kpool, n_pool]  member cells per block, n_kv sentinel for the padded blocks
    ggml_tensor * pool_mask     = nullptr; // F16 [n_pool, n_tokens], or I32 [2, n_tokens] = [lo, hi) of the visible blocks
    ggml_tensor * tail_idxs     = nullptr; // I32 [kpool - 1, n_tokens]
    ggml_tensor * new_pool_idxs = nullptr; // I32 [kpool, n_new]   members of the blocks to re-pool this ubatch
    ggml_tensor * new_pool_flat = nullptr; // I32 [kpool*n_new]    view of new_pool_idxs, shared by the QSA layers
    ggml_tensor * new_pool_rep  = nullptr; // I64 [n_new]          cell to write each new pooled key into
    ggml_tensor * new_pool_pos  = nullptr; // I32 [4*n_new]        M-RoPE position of each new block's first member

    const llama_memory_hybrid_idx_context * mctx;
    const uint32_t kpool;
    uint32_t n_new = 0; // padded to a stable bound, never below 1
    uint32_t n_sel = 0;
    uint32_t n_kv  = 0;
    bool store_only = false; // fork: genuine KV-only graph; chain roots still need the full pool metadata
    bool for_mtp_ingraph = false; // fork (Q4ARCH-G4): bound to params.mtp_ingraph.mctx_dft instead of params.mctx
    bool pad_neg1 = false;
    bool use_pool_update = false;
    bool tree1seq_live = false;
    ggml_backend_t dev_kpool_backend = nullptr;
    llm_graph_input_kpool * source = nullptr;
    uint32_t row0 = 0;
    uint32_t width = 0;
    int64_t storage_cells = 0;
    std::vector<int32_t> rep_pool;
    std::vector<uint32_t> new_ready;
    std::vector<int64_t> new_dummy;
};

class llm_graph_input_mtp_tok_raw : public llm_graph_input_i {
public:
    llm_graph_input_mtp_tok_raw(const ggml_tensor * table, int64_t n_init)
        : table(table), n_init(n_init) {}

    void set_input(const llama_ubatch * ubatch) override {
        GGML_ASSERT(ubatch && ubatch->token && (int64_t) ubatch->n_tokens >= n_init);
        GGML_ASSERT(table && table->data && raw && raw->buffer && raw_ids && raw_ids->buffer);

        const size_t row_bytes = table->nb[1];
        GGML_ASSERT(raw->nb[1] == row_bytes);
        const int64_t n_vocab = table->ne[1];
        const uint8_t * src_base = (const uint8_t *) table->data;

        if (ggml_backend_buffer_is_host(raw->buffer)) {
            uint8_t * dst_base = (uint8_t *) raw->data;
            for (int64_t i = 0; i < n_init; ++i) {
                int64_t r = ubatch->token[i];
                if (r < 0 || r >= n_vocab) {
                    r = 0;
                }
                std::memcpy(dst_base + (size_t) i * row_bytes, src_base + (size_t) r * row_bytes, row_bytes);
            }
        } else {
            raw_buf.resize((size_t) n_init * row_bytes);
            for (int64_t i = 0; i < n_init; ++i) {
                int64_t r = ubatch->token[i];
                if (r < 0 || r >= n_vocab) {
                    r = 0;
                }
                std::memcpy(raw_buf.data() + (size_t) i * row_bytes, src_base + (size_t) r * row_bytes, row_bytes);
            }
            ggml_backend_tensor_set(raw, raw_buf.data(), 0, raw_buf.size());
        }

        if (ggml_backend_buffer_is_host(raw_ids->buffer)) {
            int32_t * dst_ids = (int32_t *) raw_ids->data;
            for (int64_t i = 0; i < n_init; ++i) {
                dst_ids[i] = (int32_t) i;
            }
        } else {
            raw_iota.resize((size_t) n_init);
            for (int64_t i = 0; i < n_init; ++i) {
                raw_iota[i] = (int32_t) i;
            }
            ggml_backend_tensor_set(raw_ids, raw_iota.data(), 0, raw_iota.size() * sizeof(int32_t));
        }
    }

    bool can_reuse(const llm_graph_params & params) override {
        if (!params.cparams.mtp_chain || !params.ubatch.token || params.mtp_tok_row) {
            return false;
        }
        int64_t n_catchup = 0;
        while (n_catchup < (int64_t) params.ubatch.n_tokens && params.ubatch.output && !params.ubatch.output[n_catchup]) {
            ++n_catchup;
        }
        return n_catchup + 1 == n_init;
    }

    const ggml_tensor * table   = nullptr;
    ggml_tensor       * raw     = nullptr; // [ne0, n_init] in table->type
    ggml_tensor       * raw_ids = nullptr; // I32 [n_init] = {0..n_init-1}
    int64_t             n_init  = 0;
    std::vector<uint8_t> raw_buf;
    std::vector<int32_t> raw_iota;
};

llama_model_qwen4exp::graph_mtp::graph_mtp(const llm_graph_params & params) :
    graph(params, no_build{}) {
    GGML_ASSERT(hparams.n_layer_nextn == 1 && "qwen4exp MTP has a single block");
    ASSERT_EMBD_OR_TOKEN(ubatch);

    const int64_t hc = hparams.dsv4_hc_mult;
    GGML_ASSERT(hparams.n_embd_nextn() == (uint32_t) (n_embd*hc) && "qwen4exp MTP hidden width mismatch");

    const int il = hparams.n_layer();
    if (weight_remap != nullptr && !weight_remap->empty()) {
        mtp_layer_il = il;
        mtp_layer_remapped = model.layers[il];
        auto rm = [&](ggml_tensor *& t) { t = remap_weight(t); };
        auto & l = mtp_layer_remapped;
        rm(l.attn_norm); rm(l.attn_post_norm); rm(l.attn_q_norm); rm(l.attn_k_norm);
        rm(l.wqkv); rm(l.wqkv_s); rm(l.wqkv_b);
        rm(l.wq);   rm(l.wq_s);   rm(l.wq_b);
        rm(l.wk);   rm(l.wk_s);   rm(l.wk_b);
        rm(l.wv);   rm(l.wv_s);   rm(l.wv_b);
        rm(l.wo);   rm(l.wo_s);   rm(l.wo_b);
        rm(l.hc_attn_norm); rm(l.hc_attn_down); rm(l.hc_attn_up); rm(l.hc_attn_inject); rm(l.hc_attn_down_inject);
        rm(l.hc_ffn_norm);  rm(l.hc_ffn_down);  rm(l.hc_ffn_up);  rm(l.hc_ffn_inject);  rm(l.hc_ffn_down_inject);
        rm(l.index_q_proj); rm(l.index_k_proj); rm(l.index_q_norm); rm(l.index_k_norm);
        rm(l.ffn_gate_inp);
        rm(l.ffn_gate); rm(l.ffn_gate_s);
        rm(l.ffn_up);   rm(l.ffn_up_s);
        rm(l.ffn_down); rm(l.ffn_down_s);
        rm(l.ffn_gate_exps);    rm(l.ffn_gate_exps_s);
        rm(l.ffn_up_exps);      rm(l.ffn_up_exps_s);
        rm(l.ffn_down_exps);    rm(l.ffn_down_exps_s);
        rm(l.ffn_gate_up_exps);
        rm(l.ffn_exps_perm);
        rm(l.ffn_exps_perm_up); rm(l.ffn_exps_perm_down);
        rm(l.ffn_gate_exps_hot);    rm(l.ffn_up_exps_hot);    rm(l.ffn_down_exps_hot);    rm(l.ffn_gate_up_exps_hot);
        rm(l.ffn_gate_exps_cold);   rm(l.ffn_up_exps_cold);   rm(l.ffn_down_exps_cold);   rm(l.ffn_gate_up_exps_cold);
        rm(l.ffn_exps_bucket_hot_map); rm(l.ffn_exps_bucket_cold_map);
        for (int b = 0; b < LLAMA_MOE_MAX_BUCKETS; ++b) {
            rm(l.ffn_gate_exps_bk[b]); rm(l.ffn_up_exps_bk[b]); rm(l.ffn_down_exps_bk[b]); rm(l.ffn_gate_up_exps_bk[b]);
            rm(l.ffn_exps_bucket_map_bk[b]); rm(l.ffn_exps_bucket_map_up_bk[b]);
        }
        rm(l.ffn_gate_inp_shexp);
        rm(l.ffn_gate_shexp); rm(l.ffn_gate_shexp_s);
        rm(l.ffn_up_shexp);   rm(l.ffn_up_shexp_s);
        rm(l.ffn_down_shexp); rm(l.ffn_down_shexp_s);
        rm(l.nextn.eh_proj);          rm(l.nextn.eh_proj_s);
        rm(l.nextn.enorm);
        rm(l.nextn.hnorm);
        rm(l.nextn.embed_tokens);
        rm(l.nextn.shared_head_norm);
        rm(l.nextn.shared_head_head); rm(l.nextn.shared_head_head_s);
        rm(l.nextn.hc_head_norm);     rm(l.nextn.hc_head_down); rm(l.nextn.hc_head_up);
    }
    const auto & layer = lw(il);
    const llama_model * other_model = cparams.ctx_other ? llama_get_model(cparams.ctx_other) : nullptr;
    const char * full_head_env = std::getenv("LLAMA_MTP_CHAIN_FULL_HEAD");
    const bool full_head_mode = full_head_env && std::strcmp(full_head_env, "1") == 0;
    const char * q4p_round_env = std::getenv("GGML_CUDA_Q4P_ROUND");
    const bool q4p_round_on = q4p_round_env && std::atoi(q4p_round_env) != 0;
    const char * mtp_fast_env = std::getenv("GGML_CUDA_MTP_DRAFT_FAST");
    const bool mtp_fast_on = mtp_fast_env && mtp_fast_env[0] != '\0' &&
            std::strcmp(mtp_fast_env, "0") != 0 &&
            std::strcmp(mtp_fast_env, "off") != 0 && std::strcmp(mtp_fast_env, "OFF") != 0 &&
            std::strcmp(mtp_fast_env, "false") != 0 && std::strcmp(mtp_fast_env, "FALSE") != 0 &&
            std::strcmp(mtp_fast_env, "no") != 0 && std::strcmp(mtp_fast_env, "NO") != 0;

    ggml_tensor * tok_embd_w = layer.nextn.embed_tokens ? layer.nextn.embed_tokens :
        remap_weight(model.tok_embd ? model.tok_embd : (other_model ? other_model->tok_embd : nullptr));
    ggml_tensor * head_w = layer.nextn.shared_head_head ? layer.nextn.shared_head_head :
        remap_weight(model.output ? model.output : (other_model ? other_model->output : nullptr));
    ggml_tensor * head_s = layer.nextn.shared_head_head ? layer.nextn.shared_head_head_s :
        remap_weight(model.output ? model.output_s : (other_model ? other_model->output_s : nullptr));
    const llama_model * tier_src = (!head_w && model.output_tier[0] != nullptr) ? &model
                                 : (!head_w && other_model && other_model->output_tier[0] != nullptr) ? other_model
                                 : nullptr;
    ggml_tensor * head_tiers[3] = {
        tier_src ? remap_weight(tier_src->output_tier[0]) : nullptr,
        tier_src ? remap_weight(tier_src->output_tier[1]) : nullptr,
        tier_src ? remap_weight(tier_src->output_tier[2]) : nullptr,
    };
    ggml_tensor * head_tier_map = tier_src ? remap_weight(tier_src->output_tier_map) : nullptr;
    const int head_n_tiers = head_tiers[2] ? 3 : head_tiers[1] ? 2 : head_tiers[0] ? 1 : 0;
    auto eval_full_head = [&](ggml_tensor * h_in) -> ggml_tensor * {
        if (head_w) return build_lora_mm(head_w, h_in, head_s);
        GGML_ASSERT(head_n_tiers > 0 && head_tier_map != nullptr && "MTP block missing LM head");
        return llama_head_tiers_logits(ctx0, head_tiers, head_n_tiers, head_tier_map, h_in);
    };
    ggml_tensor * w_head_norm = layer.nextn.hc_head_norm ? layer.nextn.hc_head_norm : remap_weight(other_model ? other_model->hc_head_norm : model.hc_head_norm);
    ggml_tensor * w_head_down = layer.nextn.hc_head_down ? layer.nextn.hc_head_down : remap_weight(other_model ? other_model->hc_head_down : model.hc_head_down);
    ggml_tensor * w_head_up   = layer.nextn.hc_head_up   ? layer.nextn.hc_head_up   : remap_weight(other_model ? other_model->hc_head_up   : model.hc_head_up);

    GGML_ASSERT(layer.nextn.eh_proj && layer.nextn.enorm && layer.nextn.hnorm &&
            w_head_norm && w_head_down && w_head_up &&
            "MTP block missing, load the model with MTP enabled");

    auto inp = std::make_unique<llm_graph_input_embd_h>(hparams.n_embd_inp(), hparams.n_embd_nextn());

    inp->tokens = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tokens);
    ggml_set_input(inp->tokens);

    inp->embd = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, hparams.n_embd_inp(), n_tokens);
    ggml_set_input(inp->embd);

    inp->h = build_inp_embd_state(inp.get(), hparams.n_embd_nextn());
    ggml_tensor * inp_tokens = inp->tokens;
    ggml_tensor * inp_h_rows = inp->h_rows;

    int64_t n_chain_catchup = 0;
    if (cparams.mtp_chain) {
        while (n_chain_catchup < n_tokens && ubatch.output && !ubatch.output[n_chain_catchup]) {
            ++n_chain_catchup;
        }
    }
    const int64_t n_chain_init = n_chain_catchup + 1;
    const bool stage_chain_tok = cparams.mtp_chain && q4p_round_on && ubatch.token && !mtp_tok_row &&
        n_chain_init <= n_tokens &&
        tok_embd_w && tok_embd_w->data && tok_embd_w->buffer &&
        ggml_backend_buffer_is_host(tok_embd_w->buffer) &&
        ggml_is_contiguous(tok_embd_w) &&
        tok_embd_w->ne[2] == 1 && tok_embd_w->ne[3] == 1;

    ggml_tensor * tok_embd = nullptr;
    if (mtp_tok_row) {
        // [RTPORT] LLAMA_MTP_PIPELINE: the context writes this step's token row on the stream (same f32 values the
        // host get_rows produces), so the step can be queued before its token is known
        GGML_ASSERT(n_tokens == 1 && tok_embd_w);
        inp->tok_row = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, tok_embd_w->ne[0], 1);
        ggml_set_input(inp->tok_row);
        ggml_set_name(inp->tok_row, "mtp_tok_row");
        tok_embd = inp->tok_row;
    } else if (stage_chain_tok) {
        // Stage only the n_catchup + 1 initial token rows as a small host input so the batched upload kernel
        // copies them once into device memory instead of reading pinned host memory over PCIe inside the graph.
        auto tok_raw = std::make_unique<llm_graph_input_mtp_tok_raw>(tok_embd_w, n_chain_init);
        tok_raw->raw = ggml_new_tensor_2d(ctx0, tok_embd_w->type, tok_embd_w->ne[0], n_chain_init);
        ggml_set_input(tok_raw->raw);
        ggml_set_name(tok_raw->raw, "mtp_tok_raw");
        tok_raw->raw_ids = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_chain_init);
        ggml_set_input(tok_raw->raw_ids);
        ggml_set_name(tok_raw->raw_ids, "mtp_tok_raw_ids");
        tok_embd = ggml_get_rows(ctx0, tok_raw->raw, tok_raw->raw_ids);
        cb(tok_embd, "mtp_tok_embd", il);
        res->add_input(std::move(tok_raw));
        // Keep inp->tokens allocated on host so llm_graph_input_embd_h::set_input can write to it.
        ggml_build_forward_expand(gf, inp_tokens);
    } else if (llama_q4s_win_enabled() && !cparams.mtp_chain && !mtp_tok_row &&
            ubatch.token != nullptr && !ubatch.is_mixed() &&
            n_tokens >= 1 && n_tokens <= 16 &&
            q4s_win_raw_get_rows_ok(tok_embd_w, tok_embd_w->ne[0])) {
        // [Q4S-WIN] Stage the small draft/catch-up token rows as a host input so CUDA get_rows runs in split 0 (0 CPU splits).
        auto win_tok = std::make_unique<llm_graph_input_win_tok_raw>(tok_embd_w, n_tokens);
        win_tok->raw = ggml_new_tensor_2d(ctx0, tok_embd_w->type, tok_embd_w->ne[0], n_tokens);
        ggml_set_input(win_tok->raw);
        ggml_set_name(win_tok->raw, "win_mtp_tok_raw");
        win_tok->raw_ids = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tokens);
        ggml_set_input(win_tok->raw_ids);
        ggml_set_name(win_tok->raw_ids, "win_mtp_tok_raw_ids");
        tok_embd = ggml_get_rows(ctx0, win_tok->raw, win_tok->raw_ids);
        cb(tok_embd, "mtp_tok_embd", il);
        res->add_input(std::move(win_tok));
        // Keep inp->tokens allocated on host so llm_graph_input_embd_h::set_input can write to it.
        ggml_build_forward_expand(gf, inp_tokens);
    } else if (ubatch.token) {
        GGML_ASSERT(tok_embd_w && "MTP block missing token embeddings");
        tok_embd = ggml_get_rows(ctx0, tok_embd_w, inp->tokens);
        cb(tok_embd, "mtp_tok_embd", il);
    } else {
        // embedding input (e.g. mtmd image embeddings)
        tok_embd = inp->embd;
        cb(tok_embd, "mtp_tok_embd", il);
    }

    ggml_tensor * h = inp->h;

    res->add_input(std::move(inp));

    auto * inp_hyb = build_inp_mem_hybrid();
    const auto * mctx_hyb = static_cast<const llama_memory_hybrid_idx_context *>(inp_hyb->mctx);

    // the draft memory has no recurrent layer, but its input still has to be allocated
    ggml_build_forward_expand(gf, inp_hyb->get_recr()->s_copy);

    // A catch-up call supplies the TARGET's previous hidden row for every
    // token. With one MTP block, only that block's attention/indexer K/V
    // survive into the next call. Its queries, attention output and FFN are
    // not inputs to later prompt positions. An unmasked hidden-state reader
    // still needs those outputs and therefore keeps the complete graph.
    static const bool update_kv_only = [] {
        const char * value = std::getenv("LLAMA_MTP_UPDATE_KV_ONLY");
        return value == nullptr || std::strcmp(value, "0") != 0;
    }();
    const bool kv_only = update_kv_only && hparams.n_layer_nextn == 1 &&
        n_outputs == 0 && !cparams.embeddings && !cparams.mtp_chain && !cparams.training &&
        (!cparams.embeddings_nextn || cparams.embeddings_nextn_masked);
    if (kv_only) {
        static std::atomic_flag noted = ATOMIC_FLAG_INIT;
        if (!noted.test_and_set()) {
            LLAMA_LOG_INFO("%s: MTP catch-up stores exact K/V only (LLAMA_MTP_UPDATE_KV_ONLY=0 restores full graph)\n", __func__);
        }
    }

    llm_graph_input_kpool * inp_kpool = nullptr;
    if (mctx_hyb->get_idx() && hparams.indexer_kpool > 0 && hparams.dsv4_compress_ratios[il] > 0) {
        GGML_ASSERT(mctx_hyb->get_idx()->get_n_kv() == mctx_hyb->get_attn()->get_n_kv() &&
                "the indexer cache must track the attention cache cell for cell");
        inp_kpool = build_inp_kpool(mctx_hyb, kv_only || cparams.mtp_chain);
    }

    ggml_tensor * inp_pos     = build_inp_pos();
    ggml_tensor * inp_out_ids = kv_only ? nullptr : build_inp_out_ids();

    static const bool qwen4_mtp_comb_fused = [] {
        const char * e = std::getenv("LLAMA_QWEN4_MTP_COMB_FUSED");
        return e == nullptr || std::strcmp(e, "0") != 0;
    }();
    auto build_eh_input = [&](ggml_tensor * token, ggml_tensor * hidden, int64_t width) -> ggml_tensor * {
        const bool can_fuse = qwen4_mtp_comb_fused &&
            token->type == GGML_TYPE_F32 && hidden->type == GGML_TYPE_F32 &&
            ggml_is_contiguous(token) && ggml_is_contiguous(hidden) &&
            (layer.nextn.enorm->type == GGML_TYPE_F32 || layer.nextn.enorm->type == GGML_TYPE_F16 || layer.nextn.enorm->type == GGML_TYPE_BF16) &&
            (layer.nextn.hnorm->type == GGML_TYPE_F32 || layer.nextn.hnorm->type == GGML_TYPE_F16 || layer.nextn.hnorm->type == GGML_TYPE_BF16) &&
            ggml_is_contiguous(layer.nextn.enorm) && ggml_is_contiguous(layer.nextn.hnorm);
        if (can_fuse) {
            return ggml_qwen4_mtp_comb(ctx0, token, hidden, layer.nextn.enorm, layer.nextn.hnorm,
                    nullptr, hparams.f_norm_rms_eps, (int32_t) hc);
        }
        ggml_tensor * hn = build_norm(ggml_reshape_3d(ctx0, hidden, n_embd, hc, width),
                layer.nextn.hnorm, nullptr, LLM_NORM_RMS, il);
        cb(hn, "mtp_hnorm", il);
        ggml_tensor * en = build_norm(token, layer.nextn.enorm, nullptr, LLM_NORM_RMS, il);
        en = ggml_repeat_4d(ctx0, ggml_reshape_3d(ctx0, en, n_embd, 1, width), n_embd, hc, width, 1);
        cb(en, "mtp_enorm", il);
        return ggml_concat(ctx0, en, hn, 0);
    };

    if (cparams.mtp_chain) {
        const char * enabled = std::getenv("LLAMA_MTP_QWEN4EXP_CHAIN");
        const char * q4p_round = std::getenv("GGML_CUDA_Q4P_ROUND");
        const bool chain_ok = (enabled && std::strcmp(enabled, "1") == 0) ||
            (q4p_round && std::atoi(q4p_round) != 0 && !(enabled && std::strcmp(enabled, "0") == 0));
        GGML_ASSERT(chain_ok);
        GGML_ASSERT(ubatch.n_seqs_unq == 1 && mctx_hyb->get_n_stream() == 1 && !cparams.training && !cparams.embeddings);
        GGML_ASSERT(!cparams.embeddings_nextn || cparams.embeddings_nextn_masked);
        int64_t n_catchup = 0;
        while (n_catchup < n_tokens && ubatch.output && !ubatch.output[n_catchup]) {
            ++n_catchup;
        }
        const int64_t n_chain = n_tokens - n_catchup;
        GGML_ASSERT(n_chain >= 1 && n_chain <= LLAMA_MTP_QWEN4EXP_CHAIN_MAX && n_chain == n_outputs);
        for (int64_t row = n_catchup; row < n_tokens; ++row) {
            GGML_ASSERT(!ubatch.output || ubatch.output[row]);
        }

        auto build_proj = [&](ggml_tensor * token, ggml_tensor * hidden, int64_t width) {
            if (!layer.nextn.eh_proj) {
                ggml_tensor * hn = build_norm(ggml_reshape_3d(ctx0, hidden, n_embd, hc, width),
                        layer.nextn.hnorm, nullptr, LLM_NORM_RMS, il);
                ggml_tensor * en = build_norm(token, layer.nextn.enorm, nullptr, LLM_NORM_RMS, il);
                en = ggml_repeat_4d(ctx0, ggml_reshape_3d(ctx0, en, n_embd, 1, width), n_embd, hc, width, 1);
                ggml_tensor * e2 = ggml_reshape_2d(ctx0, ggml_cont(ctx0, en), n_embd, hc*width);
                ggml_tensor * h2 = ggml_reshape_2d(ctx0, ggml_cont(ctx0, hn), n_embd, hc*width);
                ggml_tensor * out = ggml_add(ctx0,
                        build_lora_mm(layer.nextn.eh_proj_embd, e2),
                        build_lora_mm(layer.nextn.eh_proj_hidden, h2));
                return ggml_reshape_3d(ctx0, out, n_embd, hc, width);
            }
            ggml_tensor * eh_in = build_eh_input(token, hidden, width);
            const bool flat_eh = (cparams.mtp_chain_merge || layer.nextn.eh_proj->type == GGML_TYPE_Q8_0) && width > 1 && ggml_is_contiguous(eh_in);
            if (flat_eh) {
                eh_in = ggml_reshape_2d(ctx0, eh_in, 2*n_embd, hc*width);
            }
            ggml_tensor * out = build_lora_mm(layer.nextn.eh_proj, eh_in, layer.nextn.eh_proj_s);
            return flat_eh ? ggml_reshape_3d(ctx0, out, n_embd, hc, width) : out;
        };
        auto build_pos = [&](int64_t row0, int64_t width) {
            ggml_tensor * pos = ggml_cont(ctx0, ggml_view_2d(ctx0, inp_pos, width, 4,
                    n_tokens*inp_pos->nb[0], row0*inp_pos->nb[0]));
            return ggml_reshape_1d(ctx0, pos, 4*width);
        };
        auto build_front = [&](ggml_tensor * projected_in, int64_t row0, int64_t width) -> hc_mix {
            llm_graph_input_attn_kv attn = *inp_hyb->get_attn();
            attn.self_k_idxs = ggml_view_1d(ctx0, attn.self_k_idxs, width, row0*attn.self_k_idxs->nb[0]);
            const int64_t v_stride = attn.self_v_idxs->ne[0]/n_tokens;
            attn.self_v_idxs = ggml_view_1d(ctx0, attn.self_v_idxs, width*v_stride, row0*v_stride*attn.self_v_idxs->nb[0]);
            ggml_tensor * pos = build_pos(row0, width);
            llm_graph_input_kpool * pool = inp_kpool ? build_inp_kpool_slice(inp_kpool, row0, width) : nullptr;
            hc_mix attn_mix = build_hc_mix(projected_in, layer.hc_attn_norm, layer.hc_attn_down,
                    layer.hc_attn_up, layer.hc_attn_inject, layer.hc_attn_down_inject, il);
            ggml_tensor * cur = attn_mix.cur;
            if (pool && hparams.dsv4_compress_ratios[il] > 0) {
                build_qsa_store(mctx_hyb, pool, cur, il);
            }
            ggml_tensor * k = build_lora_mm(layer.wk, cur, layer.wk_s);
            ggml_tensor * v = build_lora_mm(layer.wv, cur, layer.wv_s);
            k = build_norm(ggml_reshape_3d(ctx0, k, hparams.n_embd_head_k(), n_head_kv, width),
                    layer.attn_k_norm, nullptr, LLM_NORM_RMS, il);
            // the same rope as build_layer_attn
            k = build_rope(k, pos, il);
            v = ggml_reshape_3d(ctx0, v, hparams.n_embd_head_v(), n_head_kv, width);
            build_attn_store(&attn, k, v, il);
            return attn_mix;
        };
        auto build_block = [&](ggml_tensor * projected_in, int64_t row0, int64_t width, bool front_only,
                const hc_mix * pre_attn_mix = nullptr) -> ggml_tensor * {
            if (front_only) {
                (void) build_front(projected_in, row0, width);
                return nullptr;
            }
            llm_graph_input_attn_kv attn = *inp_hyb->get_attn();
            attn.self_k_idxs = ggml_view_1d(ctx0, attn.self_k_idxs, width, row0*attn.self_k_idxs->nb[0]);
            const int64_t v_stride = attn.self_v_idxs->ne[0]/n_tokens;
            attn.self_v_idxs = ggml_view_1d(ctx0, attn.self_v_idxs, width*v_stride, row0*v_stride*attn.self_v_idxs->nb[0]);
            ggml_tensor * mask = attn.self_attn_mask.raw;
            GGML_ASSERT(attn.self_attn_mask.rows == nullptr && "qwen4exp MTP chain needs the plain [n_kv, n_tokens] mask");
            GGML_ASSERT(mask->ne[2] == 1 && mask->ne[3] == 1);
            attn.self_attn_mask.raw = ggml_view_4d(ctx0, mask, mask->ne[0], width, 1, 1,
                    mask->nb[1], mask->nb[2], mask->nb[3], row0*mask->nb[1]);
            ggml_tensor * pos = build_pos(row0, width);
            llm_graph_input_kpool * pool = inp_kpool ? build_inp_kpool_slice(inp_kpool, row0, width) : nullptr;
            const bool skip_store = (pre_attn_mix != nullptr);
            hc_mix attn_mix = skip_store
                    ? *pre_attn_mix
                    : build_hc_mix(projected_in, layer.hc_attn_norm, layer.hc_attn_down,
                            layer.hc_attn_up, layer.hc_attn_inject, layer.hc_attn_down_inject, il);
            ggml_tensor * cur = build_layer_attn(&attn, mctx_hyb, pool, attn_mix.cur, pos, il, skip_store);
            ggml_tensor * residual = build_hc_combine(projected_in, cur, attn_mix.inject, il);
            hc_mix ffn_mix = build_hc_mix(residual, layer.hc_ffn_norm, layer.hc_ffn_down,
                    layer.hc_ffn_up, layer.hc_ffn_inject, layer.hc_ffn_down_inject, il);
            cur = build_layer_ffn(ffn_mix.cur, il);
            return build_hc_combine(residual, cur, ffn_mix.inject, il);
        };

        // Keep the host input leaves whole across scheduler splits, as in the Qwen3.5 chain.
        ggml_tensor * projected = nullptr;
        if (q4p_round_on) {
            const int64_t n_init = n_catchup + 1;
            ggml_tensor * tok_init = tok_embd;
            if (tok_init->ne[1] > n_init) {
                tok_init = ggml_view_2d(ctx0, tok_init, tok_init->ne[0], n_init, tok_init->nb[1], 0);
            }
            ggml_tensor * h_init = h;
            if (n_init < n_tokens) {
                if (inp_h_rows != nullptr) {
                    h_init = ggml_get_rows(ctx0, h_nextn_src, ggml_view_1d(ctx0, inp_h_rows, n_init, 0));
                } else {
                    h_init = ggml_view_2d(ctx0, h, h->ne[0], n_init, h->nb[1], 0);
                }
            }
            projected = build_proj(tok_init, h_init, n_init);
        } else {
            projected = build_proj(tok_embd, h, n_tokens);
        }
        // [MTP-DRAFT-FAST] LLAMA_MTP_CHAIN_MERGE=1: merge catch-up rows + step j=0 into ONE attention-front
        // pass (hc_attn_mix + qsa_store + wk/wv/k_norm/k_rope/attn_store) instead of running them twice.
        const bool merge_first = cparams.mtp_chain_merge && n_catchup > 0 &&
                inp_kpool != nullptr && hparams.dsv4_compress_ratios[il] > 0 &&
                inp_hyb->get_attn()->mctx->get_sj_wush(il) == nullptr &&
                inp_hyb->get_attn()->mctx->get_k_scale(il) == nullptr &&
                inp_hyb->get_attn()->mctx->get_v_scale(il) == nullptr;
        hc_mix merged_step0_mix{};
        if (merge_first) {
            ggml_tensor * front = ggml_view_3d(ctx0, projected, n_embd, hc, n_catchup + 1,
                    projected->nb[1], projected->nb[2], 0);
            hc_mix full_mix = build_front(front, 0, n_catchup + 1);
            merged_step0_mix.cur = ggml_view_2d(ctx0, full_mix.cur, full_mix.cur->ne[0], 1,
                    full_mix.cur->nb[1], (size_t) n_catchup * full_mix.cur->nb[1]);
            merged_step0_mix.inject = full_mix.inject
                    ? ggml_view_2d(ctx0, full_mix.inject, full_mix.inject->ne[0], 1,
                            full_mix.inject->nb[1], (size_t) n_catchup * full_mix.inject->nb[1])
                    : nullptr;
            static std::atomic<int> logged_merge{-1};
            if (!is_reserve && llama_log_once(logged_merge)) {
                LLAMA_LOG_WARN("%s: qwen4exp MTP chain merge ENGAGED (LLAMA_MTP_CHAIN_MERGE=1): %lld catch-up + step 0 front merged\n",
                        __func__, (long long) n_catchup);
            }
        } else if (n_catchup > 0) {
            ggml_tensor * front = ggml_view_3d(ctx0, projected, n_embd, hc, n_catchup,
                    projected->nb[1], projected->nb[2], 0);
            build_block(front, 0, n_catchup, true);
        }
        ggml_tensor * projected_cur = ggml_view_3d(ctx0, projected, n_embd, hc, 1,
                projected->nb[1], projected->nb[2], n_catchup*projected->nb[2]);
        const int32_t chain_k = cparams.mtp_chain_top_k;
        // FULL_HEAD always emits the full-vocabulary q, even when a mapped rollout cannot be built.
        // Only the bounded sampled rollout uses the map, solely to guess its next conditioning token.
        GGML_ASSERT((head_w || head_n_tiers > 0) && "MTP block missing LM head");
        bool batch_full_head = full_head_mode && chain_k > 0 && chain_k <= LLAMA_MTP_CHAIN_TOP_K_MAX &&
                hparams.n_layer_nextn == 1 && n_chain <= LLAMA_MTP_QWEN4EXP_CHAIN_MAX &&
                head_w && head_w->ne[0] == n_embd && head_w->ne[2] == 1 &&
                head_w->ne[3] == 1 && ggml_is_contiguous(head_w) &&
                draft_vocab_ids && draft_vocab_ids->type == GGML_TYPE_I32 &&
                draft_vocab_ids->ne[0] >= chain_k && draft_vocab_ids->ne[0] < head_w->ne[1] &&
                draft_vocab_ids->ne[1] == 1 && draft_vocab_ids->ne[2] == 1 && draft_vocab_ids->ne[3] == 1 &&
                ggml_is_contiguous(draft_vocab_ids) &&
                (!head_s || ggml_nelements(head_s) == 1) && (!loras || loras->empty()) &&
                (!hadamard_rotations || !hadamard_rotations->count(head_w));
        std::vector<int32_t> test_ids;
        if (batch_full_head && !is_reserve) {
            // Test-only fault injection. Fresh contexts are required when changing this environment value:
            // it is consumed while building the graph and is not part of the graph-reuse key.
            const char * next = std::getenv("LLAMA_MTP_CHAIN_TEST_IDS");
            if (next && *next) {
                for (;;) {
                    char * end = nullptr;
                    errno = 0;
                    const long long token = std::strtoll(next, &end, 10);
                    GGML_ASSERT(errno != ERANGE && end != next && token >= 0 && token < head_w->ne[1]);
                    GGML_ASSERT(*end == '\0' || *end == ',');
                    test_ids.push_back((int32_t) token);
                    GGML_ASSERT(test_ids.size() <= (size_t) n_chain);
                    if (*end == '\0') {
                        break;
                    }
                    next = end + 1;
                }
                GGML_ASSERT(test_ids.size() == (size_t) (n_chain - 1) || test_ids.size() == (size_t) n_chain);
            }
        }
        ggml_tensor * chain_samp = nullptr;
        ggml_tensor * chain_u = nullptr;
        if (chain_k > 0) {
            auto sample = std::make_unique<llm_graph_input_mtp_chain_samp>(mtp_chain_samp);
            sample->samp = ggml_new_tensor_1d(ctx0, GGML_TYPE_F32, LLAMA_MTP_CHAIN_SAMP_N);
            sample->u = ggml_new_tensor_1d(ctx0, GGML_TYPE_F32, n_chain);
            ggml_set_input(sample->samp);
            ggml_set_input(sample->u);
            chain_samp = sample->samp;
            chain_u = sample->u;
            res->add_input(std::move(sample));
        }
        ggml_tensor * logits_all = nullptr;
        ggml_tensor * hidden_all = nullptr;
        ggml_tensor * head_all = nullptr;
        std::vector<ggml_tensor *> conditioned_ids;
        if (batch_full_head) {
            conditioned_ids.reserve(n_chain - 1);
        }
        for (int64_t j = 0; j < n_chain; ++j) {
            ggml_tensor * residual = build_block(projected_cur, n_catchup + j, 1, false,
                    (j == 0 && merge_first) ? &merged_step0_mix : nullptr);
            ggml_tensor * hidden = ggml_reshape_2d(ctx0, residual, n_embd*hc, 1);
            hidden_all = hidden_all ? ggml_concat(ctx0, hidden_all, hidden, 1) : hidden;
            ggml_tensor * head = build_hc_mix(residual, w_head_norm, w_head_down,
                    w_head_up, nullptr, nullptr, layer.nextn.hc_head_down ? il : -1).cur;
            ggml_tensor * id = nullptr;
            ggml_tensor * provisional_logits = nullptr;
            if (batch_full_head && j + 1 < n_chain) {
                provisional_logits = build_draft_vocab_logits_chain(head_w, head_s, head);
                if (!provisional_logits) {
                    // Layout/backend eligibility is checked by the existing map helper. It is invariant across
                    // these columns, so only the first step may fall back, before any provisional conditioning.
                    GGML_ASSERT(j == 0);
                    batch_full_head = false;
                }
            }
            if (batch_full_head) {
                // Save the already computed post-HC head input without batching any of the autoregressive block.
                head_all = head_all ? ggml_concat(ctx0, head_all, head, 1) : head;
                if (j + 1 < n_chain) {
                    GGML_ASSERT(provisional_logits->ne[0] == draft_vocab_ids->ne[0]);
                    ggml_tensor * u = ggml_view_1d(ctx0, chain_u, 1, j*chain_u->nb[0]);
                    (void) llama_mtp_chain_sample_graph(ctx0, provisional_logits, chain_k, chain_samp, u, draft_vocab_ids, &id, true);
                    if (!test_ids.empty()) {
                        // Keep the real mapped projection in the test graph while replacing the exact ID used
                        // by both the next embedding lookup and the emitted conditioning-history field.
                        id = ggml_cast(ctx0, ggml_scale_bias(ctx0, ggml_cast(ctx0, id, GGML_TYPE_F32),
                                0.0f, (float) test_ids[j]), GGML_TYPE_I32);
                    }
                    conditioned_ids.push_back(id);
                }
            } else {
                ggml_tensor * logits = full_head_mode ? nullptr :
                        build_draft_vocab_logits_chain(head_w ? head_w : head_tiers[0], head_w ? head_s : nullptr, head);
                ggml_tensor * id_map = logits ? draft_vocab_ids : nullptr;
                if (!logits) {
                    logits = eval_full_head(head);
                    if (logits && logits->op == GGML_OP_MUL_MAT) {
                        logits->op_params[4] = chain_k > 0 ? (int32_t) chain_k : -1;
                    }
                }
                ggml_tensor * output = nullptr;
                if (chain_k > 0) {
                    ggml_tensor * u = ggml_view_1d(ctx0, chain_u, 1, j*chain_u->nb[0]);
                    output = llama_mtp_chain_sample_graph(ctx0, logits, chain_k, chain_samp, u, id_map, &id, true);
                    if (q4p_round_on || mtp_fast_on) {
                        // Keep each step's LM-head + top_k + sampling ops contiguous in the graph so CUDA can fuse them.
                        ggml_build_forward_expand(gf, output);
                    }
                } else {
                    ggml_tensor * pick = ggml_argmax(ctx0, logits);
                    ggml_tensor * probs = ggml_soft_max(ctx0, logits);
                    ggml_tensor * prob = ggml_get_rows(ctx0, ggml_reshape_2d(ctx0, probs, 1, probs->ne[0]), pick);
                    id = id_map ? ggml_reshape_1d(ctx0, ggml_get_rows(ctx0,
                            ggml_reshape_2d(ctx0, id_map, 1, id_map->ne[0]), pick), 1) : pick;
                    output = ggml_concat(ctx0, ggml_reshape_2d(ctx0, ggml_cast(ctx0, id, GGML_TYPE_F32), 1, 1),
                            ggml_reshape_2d(ctx0, prob, 1, 1), 0);
                }
                logits_all = logits_all ? ggml_concat(ctx0, logits_all, output, 1) : output;
            }
            if (j + 1 < n_chain) {
                GGML_ASSERT(id && tok_embd_w);
                projected_cur = build_proj(ggml_get_rows(ctx0, tok_embd_w, id), hidden, 1);
            }
        }
        if (batch_full_head) {
            // One full-vocabulary projection covers all saved head columns. Do not use
            // build_draft_vocab_logits[_chain]: the loaded map is provisional-only in this mode.
            ggml_tensor * full_logits = build_lora_mm(head_w, head_all, head_s);
            if (full_logits && full_logits->op == GGML_OP_MUL_MAT) {
                full_logits->op_params[4] = chain_k > 0 ? (int32_t) chain_k : -1;
            }
            GGML_ASSERT(full_logits->ne[0] == head_w->ne[1] && full_logits->ne[1] == n_chain);
            cb(full_logits, "mtp_chain_full_logits", il);
            for (int64_t j = 0; j < n_chain; ++j) {
                ggml_tensor * logits = ggml_view_2d(ctx0, full_logits, full_logits->ne[0], 1,
                        full_logits->nb[1], j*full_logits->nb[1]);
                ggml_tensor * u = ggml_view_1d(ctx0, chain_u, 1, j*chain_u->nb[0]);
                ggml_tensor * output = llama_mtp_chain_sample_graph(ctx0, logits, chain_k, chain_samp, u, nullptr, nullptr, true);
                if (j + 1 < n_chain || test_ids.size() == (size_t) n_chain) {
                    // row[0] records the token that actually conditioned the next residual. The full candidate
                    // IDs/logits and row[1] remain untouched; the host compares token IDs before using later rows.
                    ggml_tensor * provisional_id;
                    if (j + 1 < n_chain) {
                        provisional_id = ggml_reshape_2d(ctx0,
                                ggml_cast(ctx0, conditioned_ids[j], GGML_TYPE_F32), 1, 1);
                    } else {
                        // The optional Nth test ID changes only the final comparison field; there is no next row.
                        provisional_id = ggml_scale_bias(ctx0,
                                ggml_view_2d(ctx0, output, 1, 1, output->nb[1], 0), 0.0f, (float) test_ids[j]);
                    }
                    ggml_tensor * rest = ggml_view_2d(ctx0, output, LLAMA_MTP_CHAIN_ROW(chain_k) - 1, 1,
                            output->nb[1], sizeof(float));
                    output = ggml_concat(ctx0, provisional_id, rest, 0);
                }
                logits_all = logits_all ? ggml_concat(ctx0, logits_all, output, 1) : output;
            }
        }
        res->t_h_nextn = hidden_all;
        res->t_logits = logits_all;
        cb(hidden_all, "h_nextn", il);
        cb(logits_all, "result_output", -1);
        ggml_build_forward_expand(gf, hidden_all);
        if (inp_out_ids) {
            ggml_build_forward_expand(gf, inp_out_ids);
        }
        ggml_build_forward_expand(gf, logits_all);
        return;
    }

    ggml_tensor * res_hc = nullptr;
    if (!layer.nextn.eh_proj) {
        ggml_tensor * hn = build_norm(ggml_reshape_3d(ctx0, h, n_embd, hc, n_tokens),
                layer.nextn.hnorm, nullptr, LLM_NORM_RMS, il);
        cb(hn, "mtp_hnorm", il);
        ggml_tensor * en = build_norm(tok_embd, layer.nextn.enorm, nullptr, LLM_NORM_RMS, il);
        en = ggml_repeat_4d(ctx0, ggml_reshape_3d(ctx0, en, n_embd, 1, n_tokens), n_embd, hc, n_tokens, 1);
        cb(en, "mtp_enorm", il);
        ggml_tensor * e2 = ggml_reshape_2d(ctx0, ggml_cont(ctx0, en), n_embd, hc*n_tokens);
        ggml_tensor * h2 = ggml_reshape_2d(ctx0, ggml_cont(ctx0, hn), n_embd, hc*n_tokens);
        res_hc = ggml_reshape_3d(ctx0, ggml_add(ctx0,
                build_lora_mm(layer.nextn.eh_proj_embd, e2),
                build_lora_mm(layer.nextn.eh_proj_hidden, h2)), n_embd, hc, n_tokens);
    } else {
        ggml_tensor * eh_input = build_eh_input(tok_embd, h, n_tokens);
        // The original [2*n_embd, hc, n_tokens] shape dispatches a separate
        // hc-column projection per token. Flattening the contiguous token/HC
        // columns lets prompt catch-up reuse the same weights in a large GEMM.
        // LLAMA_MTP_EH_BATCH=1 (kv_only catch-up) is still opt-in; a Q8_0 eh_proj always takes the flat 2D form (the planar Q8P kernel aborts on the 3D shape).
        static const bool batch_eh = [] {
            const char * value = std::getenv("LLAMA_MTP_EH_BATCH");
            return value != nullptr && std::strcmp(value, "1") == 0;
        }();
        const bool eh_batched = ((batch_eh && kv_only) || layer.nextn.eh_proj->type == GGML_TYPE_Q8_0) && n_tokens > 1 && ggml_is_contiguous(eh_input);
        if (eh_batched) {
            GGML_ASSERT(ggml_is_contiguous(eh_input));
            eh_input = ggml_reshape_2d(ctx0, eh_input, 2*n_embd, hc*n_tokens);
            static std::atomic_flag noted = ATOMIC_FLAG_INIT;
            if (!noted.test_and_set()) {
                LLAMA_LOG_INFO("%s: MTP catch-up EH projection batches HC/token columns (LLAMA_MTP_EH_BATCH=1 or a Q8_0 eh_proj)\n", __func__);
            }
        }
        res_hc = build_lora_mm(layer.nextn.eh_proj, eh_input, layer.nextn.eh_proj_s);
        if (eh_batched) {
            res_hc = ggml_reshape_3d(ctx0, res_hc, n_embd, hc, n_tokens);
        }
    }
    cb(res_hc, "mtp_eh_proj", il);

    hc_mix attn_mix = build_hc_mix(res_hc, layer.hc_attn_norm, layer.hc_attn_down, layer.hc_attn_up, layer.hc_attn_inject, layer.hc_attn_down_inject, il);
    ggml_tensor * cur = attn_mix.cur;
    if (kv_only) {
        if (inp_kpool && hparams.dsv4_compress_ratios[il] > 0) {
            // The next output query needs every raw indexer key and pooled key,
            // but no catch-up row consumes the indexer scores or selection.
            build_qsa_store(mctx_hyb, inp_kpool, cur, il);
        }
        // Match build_layer_attn's consumed K/V operations and their order.
        // Keep the normal HC mix above, including its BF16 cast decision.
        ggml_tensor * Kcur = build_lora_mm(layer.wk, cur, layer.wk_s);
        cb(Kcur, "Kcur", il);
        ggml_tensor * Vcur = build_lora_mm(layer.wv, cur, layer.wv_s);
        cb(Vcur, "Vcur", il);
        Kcur = ggml_reshape_3d(ctx0, Kcur, hparams.n_embd_head_k(), n_head_kv, n_tokens);
        Kcur = build_norm(Kcur, layer.attn_k_norm, nullptr, LLM_NORM_RMS, il);
        cb(Kcur, "Kcur_normed", il);
        Vcur = ggml_reshape_3d(ctx0, Vcur, hparams.n_embd_head_v(), n_head_kv, n_tokens);
        Kcur = build_rope(Kcur, inp_pos, il);
        cb(Kcur, "Kcur", il);
        cb(Vcur, "Vcur", il);
        build_attn_store(inp_hyb->get_attn(), Kcur, Vcur, il);
        return;
    }
    cur    = build_layer_attn(inp_hyb->get_attn(), mctx_hyb, inp_kpool, cur, inp_pos, il);
    res_hc = build_hc_combine(res_hc, cur, attn_mix.inject, il);

    // [Q4S-WIN] When only a strict subset of tokens are outputs (e.g. fused catch-up + draft step 0),
    // blk.40 is the sole MTP layer and the FFN is token-independent: slice to inp_out_ids before the
    // MoE FFN so non-output catch-up tokens skip routed expert reads.
    const bool slice_before_ffn = llama_q4s_win_enabled() && hparams.n_layer_nextn == 1 &&
            cparams.embeddings_nextn_masked && inp_out_ids != nullptr &&
            n_outputs > 0 && n_outputs < n_tokens &&
            !cparams.embeddings && !cparams.mtp_chain && !cparams.training;
    if (slice_before_ffn) {
        ggml_tensor * pre_flat = ggml_reshape_2d(ctx0, res_hc, n_embd*hc, n_tokens);
        ggml_tensor * pre_out  = ggml_get_rows(ctx0, pre_flat, inp_out_ids);
        res_hc = ggml_reshape_3d(ctx0, pre_out, n_embd, hc, n_outputs);
    }

    hc_mix ffn_mix = build_hc_mix(res_hc, layer.hc_ffn_norm, layer.hc_ffn_down, layer.hc_ffn_up, layer.hc_ffn_inject, layer.hc_ffn_down_inject, il);
    cur    = ffn_mix.cur;
    cur    = build_layer_ffn(cur, il);
    res_hc = build_hc_combine(res_hc, cur, ffn_mix.inject, il);

    // the next draft step reads this residual as its h
    ggml_tensor * flat     = ggml_reshape_2d(ctx0, res_hc, n_embd*hc, slice_before_ffn ? n_outputs : n_tokens);
    ggml_tensor * flat_out = (!slice_before_ffn && inp_out_ids) ? ggml_get_rows(ctx0, flat, inp_out_ids) : flat;
    res->t_h_nextn = cparams.embeddings_nextn_masked ? flat_out : flat;
    cb(res->t_h_nextn, "h_nextn", il);
    ggml_build_forward_expand(gf, res->t_h_nextn);

    // The full catch-up fallback has no output head. Unmasked nextn readers
    // still use its complete residual above; sampling/embedding requests keep the head.
    if (n_outputs == 0 && !cparams.embeddings && !cparams.mtp_chain) {
        return;
    }

    hc_mix head_mix = build_hc_mix(ggml_reshape_3d(ctx0, flat_out, n_embd, hc, flat_out->ne[1]),
            w_head_norm, w_head_down, w_head_up,
            nullptr, nullptr, layer.nextn.hc_head_down ? il : -1);
    cur = head_mix.cur;
    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    GGML_ASSERT((head_w || head_n_tiers > 0) && "MTP block missing LM head");
    // draft-only vocabulary shortlist (when the context carries a map, e.g. the built-in flash-next-65536):
    // score only the shortlisted head rows; the backend sampler maps its picks back to token ids.
    // head_s is null except for an NVFP4 head; both calls accept a null scale.
    // (ported from bl/grok-242 cbafc8c3f; before this the map was loaded but the draft scored all 248,320 rows)
    // Repair and unsupported-chain fallbacks must retain full q while the provisional map remains loaded.
    ggml_tensor * logits = full_head_mode ? nullptr : build_draft_vocab_logits(head_w ? head_w : head_tiers[0], head_w ? head_s : nullptr, cur);
    cur = logits ? logits : eval_full_head(cur);
    cb(cur, "result_output", -1);
    res->t_logits = cur;
}

void llama_model_qwen4exp::load_arch_data_post() {
    if (output_tier_map == nullptr || output_tier_map->buffer == nullptr) return;
    int64_t n_rows = 0;
    for (const ggml_tensor * t : output_tier) n_rows += t ? t->ne[1] : 0;
    std::vector<int32_t> m(ggml_nelements(output_tier_map));
    ggml_backend_tensor_get(output_tier_map, m.data(), 0, m.size() * sizeof(int32_t));
    for (size_t i = 0; i < m.size(); ++i) {
        if (m[i] < 0 || m[i] >= n_rows) {
            throw std::runtime_error("qwen4exp: output_tier_map[" + std::to_string(i) + "] = " + std::to_string(m[i]) +
                    " is outside the " + std::to_string(n_rows) + " tier rows");
        }
    }
}

// fork (LOOPQFN): t = g (A x) for the group's stacked A, then B_k on rows [off_k, off_k + r_k) of t
std::array<ggml_tensor *, 4> llama_model_qwen4exp::graph::loop_lora(int group, ggml_tensor * x) {
    std::array<ggml_tensor *, 4> d{};
    if (!loop_cur || !loop_cur[group].a) {
        return d;
    }
    const auto & l = loop_cur[group];
    ggml_tensor * t = ggml_mul_mat(ctx0, l.a, ggml_reshape_2d(ctx0, x, x->ne[0], ggml_nelements(x)/x->ne[0]));
    if (l.g) {
        GGML_ASSERT(loop_combo >= 0 && loop_combo < l.g->ne[1]);
        t = ggml_mul(ctx0, t, ggml_view_1d(ctx0, l.g, l.g->ne[0], loop_combo*l.g->nb[1]));
    }
    int64_t off = 0;
    for (int k = 0; k < l.n; ++k) {
        const int64_t r = l.b[k]->ne[0];
        ggml_tensor * tk = l.n == 1 ? t : ggml_cont(ctx0, ggml_view_2d(ctx0, t, r, t->ne[1], t->nb[1], off*t->nb[0]));
        d[k] = ggml_mul_mat(ctx0, l.b[k], tk);
        off += r;
    }
    GGML_ASSERT(off == t->ne[0]);
    return d;
}

ggml_tensor * llama_model_qwen4exp::graph::loop_add(ggml_tensor * y, ggml_tensor * d) {
    if (!d) {
        return y;
    }
    GGML_ASSERT(ggml_nelements(d) == ggml_nelements(y));
    return ggml_add(ctx0, y, ggml_reshape(ctx0, d, y));
}

std::pair<ggml_tensor *, ggml_tensor *> llama_model_qwen4exp::graph::build_qkvz(
                ggml_tensor * input,
                        int   il) {
    const int64_t n_seqs       = n_seqs_eff(); // [HYDRA] the sequences of the data-parallel pass
    const int64_t n_seq_tokens = ubatch.n_seq_tokens;

    if (layer_of(il).wqkv_z) {
        // qkv and z read the same input: one matmul, then the qkv rows and the z rows
        ggml_tensor * qkvz = build_lora_mm(layer_of(il).wqkv_z, input);
        if (loop_att[0]) {
            // fork (LOOPQFN): the merged weight's rows are [qkv | z], so are the deltas
            qkvz = loop_add(qkvz, ggml_concat(ctx0, loop_att[0], loop_att[1], 0));
        }
        cb(qkvz, "linear_attn_qkvz", il);

        const int64_t n_z   = hparams.ssm_d_state * hparams.ssm_dt_rank;
        const int64_t n_qkv = qkvz->ne[0] - n_z;

        ggml_tensor * qkv_mixed = ggml_view_3d(ctx0, qkvz, n_qkv, n_seq_tokens, n_seqs, qkvz->nb[1], qkvz->nb[1] * n_seq_tokens, 0);
        cb(qkv_mixed, "linear_attn_qkv_mixed", il);

        ggml_tensor * z = ggml_view_2d(ctx0, qkvz, n_z, n_seq_tokens * n_seqs, qkvz->nb[1], ggml_row_size(qkvz->type, n_qkv));
        cb(z, "z", il);

        return { qkv_mixed, z };
    }

    ggml_tensor * qkv_mixed = loop_add(build_lora_mm(layer_of(il).wqkv, input, layer_of(il).wqkv_s), loop_att[0]);
    qkv_mixed = ggml_reshape_3d(ctx0, qkv_mixed, qkv_mixed->ne[0], n_seq_tokens, n_seqs);
    cb(qkv_mixed, "linear_attn_qkv_mixed", il);

    ggml_tensor * z = loop_add(build_lora_mm(layer_of(il).wqkv_gate, input, layer_of(il).wqkv_gate_s), loop_att[1]);
    cb(z, "z", il);

    return { qkv_mixed, z };
}

ggml_tensor * llama_model_qwen4exp::graph::build_norm_gated(
        ggml_tensor * input,
        ggml_tensor * weights,
        ggml_tensor * gate,
        int           layer) {
    ggml_tensor * normalized = build_norm(input, weights, nullptr, LLM_NORM_RMS, layer);
    ggml_tensor * gated = hparams.ssm_output_gate_silu ? ggml_silu(ctx0, gate) : ggml_sigmoid(ctx0, gate);

    return ggml_mul(ctx0, normalized, gated);
}

llama_model_qwen4exp::llm_graph_input_kpool * llama_model_qwen4exp::graph::build_inp_kpool(const llama_memory_hybrid_idx_context * mctx_hyb, bool store_only, bool for_mtp_ingraph) {
    const auto * mctx_idx = mctx_hyb->get_idx();
    GGML_ASSERT(mctx_idx != nullptr);

    const uint32_t kpool  = hparams.indexer_kpool;
    const uint32_t n_pool = mctx_hyb->get_n_kpool();

    auto inp = std::make_unique<llm_graph_input_kpool>(mctx_hyb, kpool);
    inp->for_mtp_ingraph = for_mtp_ingraph;

    bool qsa_cuda = false;
    bool can_pool_update = hparams.indexer_head_size > 0 && hparams.indexer_head_size <= 4096 &&
                           (hparams.indexer_head_size % 2) == 0 &&
                           (!mctx_hyb->has_pool_q8() || (hparams.indexer_head_size % ggml_blck_size(GGML_TYPE_Q8_0)) == 0);
    const bool is_mtp_ctx = cparams.ctx_type == LLAMA_CONTEXT_TYPE_MTP || for_mtp_ingraph;
    const int il_beg = for_mtp_ingraph ? (int) hparams.n_layer() : 0;
    for (int il = il_beg; il < (int) hparams.n_layer_all; ++il) {
        if ((!hparams.is_recr(il) || (is_mtp_ctx && il >= (int) hparams.n_layer())) && hparams.dsv4_compress_ratios[il] > 0) {
            if (model.get_rope_params(cparams, il).type == GGML_ROPE_TYPE_VISION) {
                can_pool_update = false;
            }
            auto * dev = model.dev_layer(il);
            if (dev && ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_GPU) {
                if (std::strncmp(ggml_backend_dev_name(dev), "CUDA", 4) == 0) {
                    qsa_cuda = true;
                } else if (mctx_hyb->has_host_raw() && cparams.offload_kqv) {
                    can_pool_update = false;
                }
            } else if (dev && ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_META) {
                const size_t n_sub = ggml_backend_meta_device_n_devs(dev);
                bool all_cuda = n_sub > 0;
                for (size_t j = 0; j < n_sub; ++j) {
                    ggml_backend_dev_t sub = ggml_backend_meta_device_simple_dev(dev, j);
                    if (!sub || std::strncmp(ggml_backend_dev_name(sub), "CUDA", 4) != 0) {
                        all_cuda = false;
                        break;
                    }
                }
                qsa_cuda = qsa_cuda || all_cuda;
            }
            // fork (Q4ARCH-G4): probe only layers present in mctx_hyb (MTP context holds il >= n_layer(), trunk holds il < n_layer())
            const bool layer_in_mctx = is_mtp_ctx ? (il >= (int) hparams.n_layer()) : (il < (int) hparams.n_layer());
            if (can_pool_update && layer_in_mctx) {
                // The fused op reads F16 / Q8_0 key history only. Any other indexer type (the encoder's KL polish runs an
                // exact F32 cache so its backward is not contaminated by KV rounding) takes the unfused pooling graph,
                // which the reverse tape can differentiate. No env switch needed.
                auto kpt = mctx_hyb->get_kpool_access(ctx0, il, hparams.indexer_head_size);
                if (!ggml_qsa_pool_update_types_ok(kpt.get_key_gate()->type, kpt.get_pooled()->type)) {
                    can_pool_update = false;
                }
            }
            if (can_pool_update && mctx_hyb->has_host_raw() && layer_in_mctx) {
                // Only emit -1 padded pool entries when pool and raw buffers resolve to the same backend (otherwise
                // build_qsa_store takes the SET_ROWS fallback, which cannot accept -1 destination indices).
                auto kpc = mctx_hyb->get_kpool_access(ctx0, il, hparams.indexer_head_size);
                auto * p_buf = kpc.get_pooled()->buffer;
                auto * r_buf = kpc.get_key_gate()->view_src ? kpc.get_key_gate()->view_src->buffer : nullptr;
                if (p_buf && r_buf) {
                    const auto pool_buft = ggml_backend_buffer_get_type(p_buf);
                    const auto raw_buft  = ggml_backend_buffer_get_type(r_buf);
                    ggml_backend_t pool_be = nullptr;
                    for (int b = 0; b < ggml_backend_sched_get_n_backends(sched); ++b) {
                        auto * backend = ggml_backend_sched_get_backend(sched, b);
                        const bool same_dev = ggml_backend_buft_is_host(pool_buft) ? backend == backend_cpu :
                                ggml_backend_get_device(backend) == ggml_backend_buft_get_device(pool_buft);
                        if (same_dev && ggml_backend_supports_buft(backend, pool_buft)) {
                            pool_be = backend;
                            break;
                        }
                    }
                    if (!pool_be || !ggml_backend_supports_buft(pool_be, raw_buft)) {
                        can_pool_update = false;
                    }
                }
            }
        }
    }
    const char * e_pool_update = std::getenv("LLAMA_QSA_POOL_UPDATE");
    inp->use_pool_update = can_pool_update && (e_pool_update == nullptr || std::atoi(e_pool_update) != 0);
    inp->pad_neg1        = inp->use_pool_update;

    const bool tree_live = mctx_hyb->tree1seq_live(&ubatch);
    inp->tree1seq_live = tree_live;

    // fork: chain roots also pass store_only, but their row-readiness inputs still need every pool.
    // Without the incremental layout, keep both allocation and fill on the original full path.
    inp->store_only = store_only && !cparams.mtp_chain && !tree_live && mctx_hyb->use_kpool_store_only();
    inp->k_idxs = mctx_idx->build_input_k_idxs(ctx0, ubatch);
    if (!inp->store_only) {
        ggml_backend_t dev_kpool_be = nullptr;
        const bool b1_full_graph = b1_carry == nullptr && b1_il0 == 0 && (b1_il1 < 0 || b1_il1 == (int) n_layer);
        const bool dev_kpool_ctx_ok = llama_q4s_win_enabled() ? (!for_mtp_ingraph && !store_only && !cparams.mtp_chain)
                                                              : (!store_only && !is_mtp_ctx && !cparams.mtp_chain);
        if (dev_kpool_ctx_ok && !tree_live && b1_full_graph &&
                mctx_hyb->has_dev_kpool() && n_pool <= mctx_hyb->get_dev_kpool_cap() && sched != nullptr) {
            ggml_backend_dev_t want_dev = mctx_hyb->get_dev_kpool_dev();
            int n_gpu = 0;
            bool other = false;
            ggml_backend_t cand = nullptr;
            for (int b = 0; b < ggml_backend_sched_get_n_backends(sched); ++b) {
                ggml_backend_t be = ggml_backend_sched_get_backend(sched, b);
                ggml_backend_dev_t dev = ggml_backend_get_device(be);
                if (!dev) {
                    other = true;
                } else if (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU) {
                    continue;
                } else if (dev == want_dev) {
                    cand = be;
                    ++n_gpu;
                } else {
                    other = true;
                }
            }
            if (n_gpu == 1 && !other && cand != nullptr) {
                ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(want_dev);
                if (ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_upload_host_small_offset") != nullptr) {
                    dev_kpool_be = cand;
                }
            }
        }
        if (dev_kpool_be != nullptr) {
            ggml_tensor * dev_cells = mctx_hyb->get_dev_pool_cells();
            ggml_tensor * dev_idxs  = mctx_hyb->get_dev_pool_idxs();
            inp->pool_cells = ggml_view_1d(ctx0, dev_cells, n_pool, 0);
            inp->pool_idxs  = ggml_view_2d(ctx0, dev_idxs, kpool, n_pool, dev_idxs->nb[1], 0);
            inp->dev_kpool_backend = dev_kpool_be;
        } else {
            inp->pool_cells = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_pool);
            inp->pool_idxs  = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, kpool, n_pool);
            ggml_set_input(inp->pool_cells);
            ggml_set_input(inp->pool_idxs);
        }
        // LLAMA_QSA_POOL_RANGE=1 (default ON on CUDA): each token's visible blocks are one run [lo, hi) of the block order, so the mask
        // can be two numbers per token instead of a row of n_pool 0/-inf values (the CPU fill and the copy of that row cost
        // seconds per 100K prompt). On windowed QSA MTP rings, mem_idx already holds only sink + window cells and mem_attn's
        // kq_mask enforces exact SWA masking, so keeping the I32 [2, n_tokens] range mask preserves fast range-aware CUDA
        // indexer/top-k kernels and eliminates multi-hundred-MiB F16 mask bloat at 100K-256K draft windows.
        // TREE1SEQ: per-column ancestor candidate pools are non-contiguous, so use the F16 mask while a tree is live.
        const char * e_pool_range = std::getenv("LLAMA_QSA_POOL_RANGE");
        const bool pool_range = !tree_live && (e_pool_range != nullptr ? std::atoi(e_pool_range) != 0 : (qsa_cuda && cparams.offload_kqv));
        const bool is_swa_idx = mctx_hyb->get_idx() != nullptr && mctx_hyb->get_idx()->get_n_swa() > 0;
        const int64_t range_ne0 = is_swa_idx ? 4 : 2;
        inp->pool_mask  = pool_range ? ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, range_ne0, n_tokens) :
                                       ggml_new_tensor_2d(ctx0, GGML_TYPE_F16, n_pool, n_tokens);
        inp->tail_idxs  = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, kpool - 1, n_tokens);
        ggml_set_input(inp->pool_mask);
        ggml_set_input(inp->tail_idxs);

        // set_input fills them all. Store-only has no later readers, so pin
        // their lifetime against aliasing other inputs. A VIEW node also keeps
        // growing leaf sizes visible to the allocator's node/source validation.
        const auto expand_input = [&](ggml_tensor * tensor) {
            if (store_only) {
                ggml_set_output(tensor);
                ggml_tensor * input = tensor;
                tensor = ggml_view_4d(ctx0, tensor, tensor->ne[0], tensor->ne[1], tensor->ne[2], tensor->ne[3],
                        tensor->nb[1], tensor->nb[2], tensor->nb[3], 0);
                GGML_ASSERT(tensor->op == GGML_OP_VIEW && tensor->src[0] == input);
                ggml_set_output(tensor);
            }
            ggml_build_forward_expand(gf, tensor);
        };
        if (dev_kpool_be == nullptr) {
            expand_input(inp->pool_cells);
            expand_input(inp->pool_idxs);
        } else {
            ggml_build_forward_expand(gf, inp->pool_cells);
            ggml_build_forward_expand(gf, inp->pool_idxs);
        }
        expand_input(inp->pool_mask);
        expand_input(inp->tail_idxs);

        // the top blocks plus the tail
        inp->n_sel = kpool*std::min<uint32_t>(n_pool, hparams.indexer_top_k / kpool) + kpool - 1;
    }
    inp->n_kv  = mctx_idx->get_n_kv();
    inp->n_new = mctx_hyb->get_n_kpool_new();

    inp->new_pool_idxs = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, kpool, inp->n_new);
    ggml_set_input(inp->new_pool_idxs);
    // one view for all layers: each view of a host input is a separate upload
    inp->new_pool_flat = ggml_reshape_1d(ctx0, inp->new_pool_idxs, kpool*inp->n_new);
    // one scatter row per new pool, each a distinct rep row (see kpool_build_state)
    inp->new_pool_rep = ggml_new_tensor_1d(ctx0, GGML_TYPE_I64, inp->n_new);
    ggml_set_input(inp->new_pool_rep);
    inp->new_pool_pos = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, 4*inp->n_new);
    ggml_set_input(inp->new_pool_pos);

    if (cparams.mtp_chain) {
        inp->storage_cells = mctx_hyb->get_kpool_access(ctx0, hparams.n_layer(), hparams.indexer_head_size).get_n_cells();
        for (ggml_tensor * tensor : {inp->new_pool_idxs, inp->new_pool_rep, inp->new_pool_pos}) {
            ggml_set_output(tensor);
            ggml_build_forward_expand(gf, tensor);
        }
    }

    return (llm_graph_input_kpool *) res->add_input(std::move(inp));
}

llama_model_qwen4exp::llm_graph_input_kpool * llama_model_qwen4exp::graph::build_inp_kpool_slice(
        llm_graph_input_kpool * source, int64_t row0, int64_t width) {
    auto inp = std::make_unique<llm_graph_input_kpool>(source->mctx, source->kpool);
    inp->source = source;
    inp->row0 = row0;
    inp->width = width;
    inp->n_kv = source->n_kv;
    inp->n_sel = source->n_sel;
    inp->n_new = source->n_new;
    inp->pad_neg1 = source->pad_neg1;
    inp->use_pool_update = source->use_pool_update;
    inp->tree1seq_live = source->tree1seq_live;
    inp->pool_cells = source->pool_cells;
    inp->pool_idxs = source->pool_idxs;
    inp->k_idxs = ggml_view_1d(ctx0, source->k_idxs, width, row0*source->k_idxs->nb[0]);
    inp->pool_mask = ggml_view_2d(ctx0, source->pool_mask, source->pool_mask->ne[0], width,
            source->pool_mask->nb[1], row0*source->pool_mask->nb[1]);
    inp->tail_idxs = ggml_view_2d(ctx0, source->tail_idxs, source->tail_idxs->ne[0], width,
            source->tail_idxs->nb[1], row0*source->tail_idxs->nb[1]);
    inp->new_pool_idxs = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, inp->kpool, inp->n_new);
    inp->new_pool_rep = ggml_new_tensor_1d(ctx0, GGML_TYPE_I64, inp->n_new);
    inp->new_pool_pos = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, 4*inp->n_new);
    ggml_set_input(inp->new_pool_idxs);
    ggml_set_input(inp->new_pool_rep);
    ggml_set_input(inp->new_pool_pos);
    return (llm_graph_input_kpool *) res->add_input(std::move(inp));
}

ggml_tensor * llama_model_qwen4exp::graph::build_layer_attn_dp(
        llm_graph_input_attn_kv * inp_attn,
        const llama_memory_hybrid_idx_context * mctx_hyb,
        llm_graph_input_kpool * inp_kpool,
        ggml_tensor *           cur,
        ggml_tensor *           inp_pos,
        int                     il) {
    if (inp_kpool == nullptr) {
        return build_layer_attn(inp_attn, mctx_hyb, nullptr, cur, inp_pos, il);
    }
    GGML_ASSERT(inp_kpool->source == nullptr && inp_kpool->dev_kpool_backend == nullptr && !inp_kpool->store_only &&
            !inp_kpool->tree1seq_live && !inp_kpool->for_mtp_ingraph && "HYDRA: only the plain host k-pool inputs of the target graph");
    const int64_t n = n_tokens, off = hydra_off;
    GGML_ASSERT(off + n <= inp_kpool->k_idxs->ne[0]);
    llm_graph_input_kpool sub(*inp_kpool); // a copy that is never registered: the originals' set_input fills every shared tensor
    sub.k_idxs    = ggml_view_1d(ctx0, inp_kpool->k_idxs, n, off * inp_kpool->k_idxs->nb[0]);
    sub.pool_mask = ggml_view_2d(ctx0, inp_kpool->pool_mask, inp_kpool->pool_mask->ne[0], n,
            inp_kpool->pool_mask->nb[1], off * inp_kpool->pool_mask->nb[1]);
    sub.tail_idxs = ggml_view_2d(ctx0, inp_kpool->tail_idxs, inp_kpool->tail_idxs->ne[0], n,
            inp_kpool->tail_idxs->nb[1], off * inp_kpool->tail_idxs->nb[1]);
    return build_layer_attn(inp_attn, mctx_hyb, &sub, cur, inp_pos, il);
}

// Persist the indexer state shared by ordinary attention and no-output MTP catch-up.
// Queries/scores/selection below do not contribute to these cache writes.
void llama_model_qwen4exp::graph::build_qsa_store(
        const llama_memory_hybrid_idx_context * mctx_hyb,
        llm_graph_input_kpool *                 inp_kpool,
        ggml_tensor *                           cur,
        int                                     il) {
    const int64_t n_tokens = cur->ne[1];
    const llama_kv_cache_context * mctx_idx = mctx_hyb->get_idx();

    const int64_t idx_dim = hparams.indexer_head_size;
    const int64_t kpool   = inp_kpool->kpool;
    const int64_t n_new   = inp_kpool->n_new;

    GGML_ASSERT(hparams.dsv4_compress_ratios[il] == kpool);

    // cache rows store raw key | pooled key: pooling precedes norm and rotation, so the raw key gets neither
    ggml_tensor * k_raw = build_lora_mm(lw(il).index_k_proj, cur);
    cb(k_raw, "indexer_k_raw", il);

    ggml_tensor * packed = k_raw;
    if (!mctx_hyb->has_compact_pool()) {
        ggml_tensor * pzero = ggml_fill(ctx0, ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, idx_dim, n_tokens), 0.0f);
        packed = ggml_concat(ctx0, k_raw, pzero, 0);
    }
    packed = ggml_reshape_3d(ctx0, packed, packed->ne[0], 1, n_tokens);
    auto * raw_write = mctx_idx->cpy_k(ctx0, packed, inp_kpool->k_idxs, il);
    ggml_build_forward_expand(gf, raw_write);

    // the raw keys and the persistent pooled slots, see llama_memory_hybrid_idx::mem_idx_stale
    auto kpool_cache = mctx_hyb->get_kpool_access(ctx0, il, idx_dim);

    ggml_backend_t pool_backend = nullptr;
    ggml_backend_t raw_backend  = nullptr;
    if (mctx_hyb->has_host_raw()) {
        const auto pool_buft = kpool_cache.get_pool_buffer_type();
        for (int b = 0; b < ggml_backend_sched_get_n_backends(sched); ++b) {
            auto * backend = ggml_backend_sched_get_backend(sched, b);
            // CPU buffer types need not expose a device handle.
            const bool same_device = ggml_backend_buft_is_host(pool_buft) ? backend == backend_cpu :
                    ggml_backend_get_device(backend) == ggml_backend_buft_get_device(pool_buft);
            if (same_device && ggml_backend_supports_buft(backend, pool_buft)) {
                pool_backend = backend;
                break;
            }
        }
        GGML_ASSERT(pool_backend);
        // Device-mapped history: the pool's device writes fresh keys and gathers new pool members in place.
        // Plain host history: only fresh keys cross to the host and only gathered members visit the device.
        raw_backend = ggml_backend_supports_buft(pool_backend, kpool_cache.get_raw_buffer_type()) ?
                pool_backend : backend_cpu;
        ggml_backend_sched_set_tensor_backend(sched, raw_write, raw_backend);
    }

    const auto rp = model.get_rope_params(cparams, il);
    if (inp_kpool->use_pool_update && (!pool_backend || pool_backend == raw_backend) &&
            rp.type != GGML_ROPE_TYPE_VISION) {
        int32_t rope_sections[GGML_MROPE_SECTIONS] = {};
        if (rp.type & GGML_ROPE_TYPE_MROPE) {
            std::copy(hparams.rope_sections.begin(), hparams.rope_sections.end(), rope_sections);
        }
        ggml_tensor * pooled_out = ggml_qsa_pool_update(
                ctx0,
                kpool_cache.get_pooled(),
                kpool_cache.get_key_gate(),
                lw(il).index_k_norm,
                inp_kpool->new_pool_idxs,
                inp_kpool->new_pool_rep,
                inp_kpool->new_pool_pos,
                rp.factors,
                hparams.f_norm_rms_eps,
                rp.n_rot,
                rp.type,
                rp.n_ctx_orig,
                rp.freq_base,
                rp.freq_scale,
                rp.ext_factor,
                rp.attn_factor,
                rp.beta_fast,
                rp.beta_slow,
                rope_sections,
                /*n_offs =*/ 0,
                /*truncate =*/ true);
        if (mctx_hyb->has_pool_q8_rot()) {
            pooled_out->op_params[3] |= 2;
        }
        if (pool_backend) {
            ggml_backend_sched_set_tensor_backend(sched, pooled_out, pool_backend);
        }
        cb(pooled_out, "indexer_pool_k_new", il);
        ggml_build_forward_expand(gf, pooled_out);
        return;
    }

    // pool only the blocks this ubatch completes or regroups
    if (mctx_hyb->has_pool_q8_rot()) {
        // [QSAHOSTROT] Q8_0 + WHT-128 pooled keys (default on at >= 1M ctx) but the fused op cannot read the raw history
        // in place, e.g. raw history in host memory the pool's device cannot map (2-GPU layer split at 1M). Copy only
        // the member rows this ubatch names off the raw backend (F16 -> F32 -> F16 is exact), then run the same fused
        // op on that dense copy with identity indices: every live pool slot gets the same bytes as the in-place path.
        // pad_neg1 padding is safe here: padded members name raw cell 0 and the fused op skips rep -1.
        GGML_ASSERT(rp.type != GGML_ROPE_TYPE_VISION && "LLAMA_QSA_POOL_Q8_ROT: fused pool update has no vision RoPE");
        GGML_ASSERT(kpool_cache.get_key_gate()->type == GGML_TYPE_F16);
        static std::atomic<int> logged{-1}; // once per log epoch: the fit step mutes its pass
        const int log_epoch = ggml_log_once_epoch();
        if (logged.exchange(log_epoch, std::memory_order_relaxed) != log_epoch) {
            LLAMA_LOG_INFO("%s: [QSAHOSTROT] layer %d: fused pool update cannot read the raw key history in place "
                    "(fused=%d, pool on %s, raw on %s): copying the named rows, then the fused Q8_0+WHT-128 update\n",
                    __func__, il, (int) inp_kpool->use_pool_update,
                    pool_backend ? ggml_backend_name(pool_backend) : "graph default",
                    raw_backend ? ggml_backend_name(raw_backend) : "graph default");
        }
        const int64_t n_rows = kpool*n_new;
        if (n_rows == 0) {
            return; // no pool completes or regroups in this ubatch
        }
        ggml_tensor * rows = kpool_cache.gather_key_gate(ggml_reshape_1d(ctx0, inp_kpool->new_pool_idxs, n_rows));
        if (raw_backend) {
            ggml_backend_sched_set_tensor_backend(sched, rows, raw_backend);
        }
        rows = ggml_cast(ctx0, rows, GGML_TYPE_F16);
        if (raw_backend) {
            ggml_backend_sched_set_tensor_backend(sched, rows, raw_backend);
        }
        cb(rows, "indexer_pool_rows", il);
        ggml_tensor * ids = ggml_cast(ctx0, ggml_arange(ctx0, 0.0f, (float) n_rows, 1.0f), GGML_TYPE_I32);
        ids = ggml_reshape_2d(ctx0, ids, kpool, n_new);
        int32_t rope_sections[GGML_MROPE_SECTIONS] = {};
        if (rp.type & GGML_ROPE_TYPE_MROPE) {
            std::copy(hparams.rope_sections.begin(), hparams.rope_sections.end(), rope_sections);
        }
        ggml_tensor * pooled_out = ggml_qsa_pool_update(
                ctx0,
                kpool_cache.get_pooled(),
                rows,
                lw(il).index_k_norm,
                ids,
                inp_kpool->new_pool_rep,
                inp_kpool->new_pool_pos,
                rp.factors,
                hparams.f_norm_rms_eps,
                rp.n_rot,
                rp.type,
                rp.n_ctx_orig,
                rp.freq_base,
                rp.freq_scale,
                rp.ext_factor,
                rp.attn_factor,
                rp.beta_fast,
                rp.beta_slow,
                rope_sections,
                /*n_offs =*/ 0,
                /*truncate =*/ true);
        pooled_out->op_params[3] |= 2;
        if (pool_backend) {
            ggml_backend_sched_set_tensor_backend(sched, pooled_out, pool_backend);
        }
        cb(pooled_out, "indexer_pool_k_new", il);
        ggml_build_forward_expand(gf, pooled_out);
        return;
    }
    GGML_ASSERT(!inp_kpool->pad_neg1 && "kpool SET_ROWS fallback requires non-negative indices");
    ggml_tensor * rows = kpool_cache.gather_key_gate(ggml_reshape_1d(ctx0, inp_kpool->new_pool_idxs, kpool*n_new));
    if (raw_backend) {
        ggml_backend_sched_set_tensor_backend(sched, rows, raw_backend);
    }
    rows = ggml_reshape_3d(ctx0, rows, idx_dim, kpool, n_new);

    // mean over the members; kpool is small, so summing slices beats a transpose plus sum_rows
    ggml_tensor * pooled_new = nullptr;
    for (int64_t i = 0; i < kpool; ++i) {
        ggml_tensor * slice = ggml_view_2d(ctx0, rows, idx_dim, n_new, rows->nb[2], i*rows->nb[1]);
        pooled_new = pooled_new ? ggml_add(ctx0, pooled_new, slice) : ggml_cont(ctx0, slice);
        if (pool_backend) {
            ggml_backend_sched_set_tensor_backend(sched, pooled_new, pool_backend);
        }
    }
    pooled_new = ggml_scale(ctx0, pooled_new, 1.0f/(float) kpool);
    if (pool_backend) {
        ggml_backend_sched_set_tensor_backend(sched, pooled_new, pool_backend);
    }
    pooled_new = build_norm(pooled_new, lw(il).index_k_norm, nullptr, LLM_NORM_RMS, il);

    pooled_new = ggml_reshape_3d(ctx0, pooled_new, idx_dim, 1, n_new);
    pooled_new = build_rope(pooled_new, inp_kpool->new_pool_pos, il);
    // Keep as a VIEW so fallback ROPE + VIEW + SET_ROWS fuses cleanly.
    pooled_new = ggml_view_2d(ctx0, pooled_new, idx_dim, n_new, pooled_new->nb[2], 0);
    cb(pooled_new, "indexer_pool_k_new", il);

    // Preserve fresh pooled keys for the next query, including after a cache reload.
    ggml_build_forward_expand(gf, kpool_cache.scatter_pooled(pooled_new, inp_kpool->new_pool_rep));
}

// Gather complete quantized cells without decoding or requantizing them. GET_ROWS copies I32 words;
// the surrounding VIEW nodes only change byte interpretation and retain their source dependencies.
ggml_tensor * llama_model_qwen4exp::graph::build_qsa_gather_bytes(
        ggml_context * ctx, ggml_tensor * cache, ggml_tensor * ids) {
    GGML_ASSERT(cache->type == GGML_TYPE_TQ5_0 || cache->type == GGML_TYPE_TURBO4_0);
    GGML_ASSERT(cache->ne[0] == 256 && cache->ne[1] > 0 && cache->ne[2] > 0 && cache->ne[3] == 1);
    GGML_ASSERT(ids->type == GGML_TYPE_I32 && ggml_is_contiguous(ids));
    GGML_ASSERT(ids->ne[0] > 0 && ids->ne[1] == 1 && ids->ne[2] == 1 && ids->ne[3] == 1);

    const size_t row_bytes = ggml_row_size(cache->type, cache->ne[0]);
    GGML_ASSERT(cache->nb[0] == ggml_type_size(cache->type) && cache->nb[1] == row_bytes);
    GGML_ASSERT(row_bytes % sizeof(int32_t) == 0);
    GGML_ASSERT((uint64_t) cache->ne[1] <= SIZE_MAX / row_bytes);
    const size_t cell_bytes = row_bytes * cache->ne[1];
    GGML_ASSERT(cache->nb[2] >= cell_bytes && cache->nb[2] % sizeof(int32_t) == 0);
    GGML_ASSERT(cache->nb[3] % sizeof(int32_t) == 0);
    GGML_ASSERT(cache->data == nullptr || (uintptr_t) cache->data % alignof(int32_t) == 0);
    GGML_ASSERT(cell_bytes / sizeof(int32_t) <= INT64_MAX);
    GGML_ASSERT((uint64_t) ids->ne[0] <= SIZE_MAX / cell_bytes);

    ggml_tensor * words = ggml_view_4d(ctx, cache, cache->ne[0], cache->ne[1], cache->ne[2], 1,
            cache->nb[1], cache->nb[2], cache->nb[3], 0);
    words->type  = GGML_TYPE_I32;
    words->ne[0] = cell_bytes / sizeof(int32_t);
    words->ne[1] = cache->ne[2];
    words->ne[2] = 1;
    words->nb[0] = sizeof(int32_t);
    words->nb[1] = cache->nb[2];
    words->nb[2] = cache->nb[3];
    GGML_ASSERT(ggml_nbytes(words) == ggml_nbytes(cache));

    ggml_tensor * gathered = ggml_get_rows(ctx, words, ids);
    GGML_ASSERT(gathered->type == GGML_TYPE_I32 && ggml_is_contiguous(gathered));
    ggml_tensor * result = ggml_view_4d(ctx, gathered, gathered->ne[0], gathered->ne[1], 1, 1,
            gathered->nb[1], gathered->nb[2], gathered->nb[3], 0);
    result->type  = cache->type;
    result->ne[0] = cache->ne[0];
    result->ne[1] = cache->ne[1];
    result->ne[2] = ids->ne[0];
    result->nb[0] = cache->nb[0];
    result->nb[1] = row_bytes;
    result->nb[2] = cell_bytes;
    result->nb[3] = cell_bytes * ids->ne[0];
    GGML_ASSERT(ggml_nbytes(result) == ggml_nbytes(gathered) && ggml_is_contiguous(result));
    return result;
}

// Gather complete Q8_0 pooled indexer rows (136 B/row for d=128) as raw I32 words without widening to F32,
// keeping the gathered tensor in GGML_TYPE_Q8_0 for direct Ampere INT8 Tensor-Core scoring (3.76x less prefill scratch).
static ggml_tensor * build_qsa_gather_q8_pooled(
        ggml_context * ctx, ggml_tensor * cache, ggml_tensor * ids) {
    GGML_ASSERT(cache->type == GGML_TYPE_Q8_0);
    GGML_ASSERT(cache->ne[0] > 0 && cache->ne[1] > 0 && cache->ne[2] == 1 && cache->ne[3] == 1);
    GGML_ASSERT(ids->type == GGML_TYPE_I32 && ggml_is_contiguous(ids));
    GGML_ASSERT(ids->ne[0] > 0 && ids->ne[1] == 1 && ids->ne[2] == 1 && ids->ne[3] == 1);

    const size_t row_bytes = ggml_row_size(cache->type, cache->ne[0]);
    GGML_ASSERT(cache->nb[0] == ggml_type_size(cache->type) && cache->nb[1] == row_bytes);
    GGML_ASSERT(row_bytes % sizeof(int32_t) == 0);
    GGML_ASSERT(cache->data == nullptr || (uintptr_t) cache->data % alignof(int32_t) == 0);

    ggml_tensor * words = ggml_view_4d(ctx, cache, cache->ne[0], cache->ne[1], 1, 1,
            cache->nb[1], cache->nb[2], cache->nb[3], 0);
    words->type  = GGML_TYPE_I32;
    words->ne[0] = (int64_t) (row_bytes / sizeof(int32_t));
    words->ne[1] = cache->ne[1];
    words->nb[0] = sizeof(int32_t);
    words->nb[1] = row_bytes;
    words->nb[2] = row_bytes * cache->ne[1];
    words->nb[3] = words->nb[2];
    GGML_ASSERT(ggml_nbytes(words) == ggml_nbytes(cache));

    ggml_tensor * gathered = ggml_get_rows(ctx, words, ids);
    GGML_ASSERT(gathered->type == GGML_TYPE_I32 && ggml_is_contiguous(gathered));

    ggml_tensor * result = ggml_view_4d(ctx, gathered, gathered->ne[0], gathered->ne[1], 1, 1,
            gathered->nb[1], gathered->nb[2], gathered->nb[3], 0);
    result->type  = GGML_TYPE_Q8_0;
    result->ne[0] = cache->ne[0];
    result->ne[1] = 1;
    result->ne[2] = ids->ne[0];
    result->nb[0] = cache->nb[0];
    result->nb[1] = row_bytes;
    result->nb[2] = row_bytes;
    result->nb[3] = row_bytes * ids->ne[0];
    GGML_ASSERT(ggml_nbytes(result) == ggml_nbytes(gathered) && ggml_is_contiguous(result));
    return result;
}

// QSA attends to the top blocks of compress_ratio cells plus the incomplete tail, like the glm5-next k-pool indexer
// a block is scored by one pooled key: the mean of its raw indexer keys, normed and rotated to its first member
ggml_tensor * llama_model_qwen4exp::graph::build_qsa_sel(
        const llama_memory_hybrid_idx_context * mctx_hyb,
        llm_graph_input_kpool *                 inp_kpool,
        ggml_tensor *                           cur,
        ggml_tensor *                           inp_pos,
        ggml_tensor *                           kq_mask,
        ggml_tensor **                          sel_ids,
        ggml_tensor **                          union_ids,
        ggml_tensor **                          rows_packed,
        int32_t                                 sel_group,
        int                                     il,
        bool                                    skip_store) {
    const int64_t n_tokens = cur->ne[1];
    if (!skip_store) {
        build_qsa_store(mctx_hyb, inp_kpool, cur, il);
    }
    const int64_t idx_dim = hparams.indexer_head_size;
    const int64_t n_idx_h = hparams.indexer_n_head;
    const int64_t kpool   = inp_kpool->kpool;
    const int64_t n_pool  = inp_kpool->pool_cells->ne[0];
    auto kpool_cache = mctx_hyb->get_kpool_access(ctx0, il, idx_dim);
    // Fresh pooled keys were written above; older pools retain earlier ubatch values.
    ggml_tensor * pool_cells = inp_kpool->pool_cells;
    if (cparams.mtp_chain) {
        GGML_ASSERT(n_tokens == 1);
        ggml_tensor * cells = ggml_cast(ctx0, pool_cells, GGML_TYPE_F32);
        ggml_tensor * live;
        if (inp_kpool->pool_mask->type == GGML_TYPE_I32) {
            ggml_tensor * range = ggml_cast(ctx0, inp_kpool->pool_mask, GGML_TYPE_F32);
            ggml_tensor * lo = ggml_view_1d(ctx0, range, 1, 0);
            ggml_tensor * hi = ggml_view_1d(ctx0, range, 1, sizeof(float));
            ggml_tensor * rank = ggml_scale_bias(ctx0, ggml_cumsum(ctx0, ggml_fill(ctx0, cells, 1.0f)), 1.0f, -1.0f);
            live = ggml_mul(ctx0,
                    ggml_clamp(ctx0, ggml_scale_bias(ctx0, ggml_sub(ctx0, rank, lo), 1.0f, 1.0f), 0.0f, 1.0f),
                    ggml_clamp(ctx0, ggml_neg(ctx0, ggml_sub(ctx0, rank, hi)), 0.0f, 1.0f));
            if (inp_kpool->pool_mask->ne[0] == 4) {
                ggml_tensor * lo1 = ggml_view_1d(ctx0, range, 1, 2*sizeof(float));
                ggml_tensor * hi1 = ggml_view_1d(ctx0, range, 1, 3*sizeof(float));
                ggml_tensor * live1 = ggml_mul(ctx0,
                        ggml_clamp(ctx0, ggml_scale_bias(ctx0, ggml_sub(ctx0, rank, lo1), 1.0f, 1.0f), 0.0f, 1.0f),
                        ggml_clamp(ctx0, ggml_neg(ctx0, ggml_sub(ctx0, rank, hi1)), 0.0f, 1.0f));
                live = ggml_clamp(ctx0, ggml_add(ctx0, live, live1), 0.0f, 1.0f);
            }
        } else {
            live = ggml_reshape_1d(ctx0, ggml_cast(ctx0, inp_kpool->pool_mask, GGML_TYPE_F32), n_pool);
            live = ggml_clamp(ctx0, ggml_scale_bias(ctx0, live, 1.0f, 1.0f), 0.0f, 1.0f);
        }
        // The padded last cell is the first batch row: its raw write also zeros its pooled half.
        // Masked future pools must not feed uninitialized values to a dot product before the mask is added.
        ggml_tensor * dummy = ggml_view_1d(ctx0, cells, 1, (n_pool - 1)*sizeof(float));
        pool_cells = ggml_cast(ctx0, ggml_add(ctx0, ggml_mul(ctx0, ggml_sub(ctx0, cells, dummy), live), dummy), GGML_TYPE_I32);
    }
    ggml_tensor * pooled = nullptr;
    static const bool lid_gather_off = [] {
        const char * e = std::getenv("GGML_CUDA_LID_GATHER");
        const char * df = std::getenv("GGML_CUDA_DISABLE_FUSION");
        return (e && std::atoi(e) == 0) || (df && std::atoi(df) != 0);
    }();
    const bool rot_needs_q8_tensor =
            mctx_hyb->has_pool_q8_rot() &&
            (lid_gather_off || cparams.cb_eval != nullptr || mctx_hyb->get_n_stream() > 1);
    const bool direct_q8_gather =
            mctx_hyb->has_pool_q8() &&
            (n_tokens >= 8 || rot_needs_q8_tensor) &&
            kpool_cache.get_pooled()->type == GGML_TYPE_Q8_0 &&
            idx_dim == 128 &&
            (ggml_row_size(GGML_TYPE_Q8_0, idx_dim) % sizeof(int32_t)) == 0 &&
            kpool_cache.get_pooled()->nb[1] == ggml_row_size(GGML_TYPE_Q8_0, idx_dim);
    if (direct_q8_gather) {
        pooled = build_qsa_gather_q8_pooled(ctx0, kpool_cache.get_pooled(), pool_cells);
    } else {
        pooled = kpool_cache.gather_pooled(pool_cells);
        if (hydra_n_seqs >= 0) {
            // [HYDRA] pin pass-local gather to its owning card so the other card skips it and LID_GATHER fuses it
            ggml_format_name(pooled, "hydra_dp%d_kpool_%d", hydra_twin ? 1 : 0, il);
        }
        pooled = ggml_reshape_3d(ctx0, pooled, idx_dim, 1, n_pool);
    }
    cb(pooled, "indexer_k", il);

    ggml_tensor * q = build_lora_mm(lw(il).index_q_proj, cur);
    q = ggml_reshape_3d(ctx0, q, idx_dim, n_idx_h, n_tokens);
    q = build_norm(q, lw(il).index_q_norm, nullptr, LLM_NORM_RMS, il);
    q = build_rope(q, inp_pos, il);
    cb(q, "indexer_q", il);

    // the reference sums the rectified head scores unweighted, scaled by 1/sqrt(head_dim),
    // which is the lightning indexer with every head weight set to that scale
    ggml_tensor * weights = ggml_fill(ctx0, ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_idx_h, n_tokens), 1.0f/sqrtf((float) idx_dim));
    ggml_tensor * score = ggml_lightning_indexer(ctx0, q, pooled, weights, inp_kpool->pool_mask); // [n_pool, n_tokens]
    if (mctx_hyb->has_pool_q8_rot()) {
        score->op_params[0] = 1;
    }
    res->add_fused_node({LLM_FUSED_OP_LIGHTNING_INDEXER, score, il});
    cb(score, "indexer_score", il);
    auto bind_qsa_tier_scores = [&](const ggml_tensor * pool_idxs_node, int pool_idxs_src) {
        if (llama_kv_tier_cfg().enabled && mctx_hyb != nullptr && mctx_hyb->get_attn() != nullptr) {
            if (const ggml_tensor * body_il = mctx_hyb->get_attn()->get_sj_kvarn_body(il)) {
                if (body_il->buffer && ggml_backend_meta_buft_n_bufts(ggml_backend_buffer_get_type(body_il->buffer)) == 0) {
                    const auto & sj = mctx_hyb->get_attn()->get_sj_kvarn();
                    const bool is_paged = mctx_hyb->get_attn()->get_n_stream_cache() > 1;
                    llama_kv_tier_bind_qsa_scores(score, body_il, (uint32_t) kpool, sj.sink, is_paged,
                            inp_kpool->pool_idxs, pool_idxs_node, pool_idxs_src, (uint32_t) inp_kpool->n_kv);
                    if (res) {
                        res->add_kv_tier_score(
                                ggml_backend_buft_get_device(ggml_backend_buffer_get_type(body_il->buffer)), score);
                    }
                }
            }
        }
    };

    const int64_t n_top_pool = std::min<int64_t>(n_pool, hparams.indexer_top_k / kpool);
    ggml_tensor * top_k = ggml_top_k(ctx0, score, n_top_pool); // [n_top_pool, n_tokens], unordered
    cb(top_k, "indexer_top_k", il);

    if (rows_packed != nullptr) {
        GGML_ASSERT(sel_ids == nullptr && union_ids == nullptr &&
                "LLAMA_QSA_ROWS_PACKED cannot be combined with compact sel_ids or union_ids");
        GGML_ASSERT(sel_group >= 1 && sel_group <= 8);
        const int64_t n_kv = inp_kpool->n_kv;
        GGML_ASSERT(n_kv > 0);
        const int64_t n_grp1 = (n_tokens + sel_group - 1) / sel_group;
        const int64_t pad    = n_grp1 * sel_group - n_tokens;
        const int64_t n_res  = GGML_PAD(std::min<int64_t>(n_kv, (int64_t) sel_group * inp_kpool->n_sel), 256);

        ggml_tensor * tk_in    = top_k;
        ggml_tensor * sc_in    = score;
        ggml_tensor * extra_in = kpool > 1 ? inp_kpool->tail_idxs : nullptr;
        if (pad > 0) {
            ggml_tensor * tk_pad = ggml_fill(ctx0, ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, n_top_pool, pad), -1.0f);
            ggml_tensor * sc_pad = ggml_fill(ctx0, ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_pool,     pad), -INFINITY);
            tk_in = ggml_concat(ctx0, top_k, tk_pad, 1);
            sc_in = ggml_concat(ctx0, score, sc_pad, 1);
            if (extra_in) {
                ggml_tensor * ex_pad = ggml_fill(ctx0, ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, kpool - 1, pad), -1.0f);
                extra_in = ggml_concat(ctx0, extra_in, ex_pad, 1);
            }
        }
        // Expand pool_idxs and extra_in before top_k so ggml_cuda_try_qsa_topk_rows_packed sees (top_k, packed) adjacent.
        ggml_build_forward_expand(gf, inp_kpool->pool_idxs);
        if (extra_in) {
            ggml_build_forward_expand(gf, extra_in);
        }
        *rows_packed = ggml_top_k_rows_packed(
                ctx0, tk_in, sc_in, inp_kpool->pool_idxs, extra_in,
                n_kv, n_res, sel_group, sel_group > 1);
        bind_qsa_tier_scores(*rows_packed, 2);
        cb(*rows_packed, "indexer_rows_packed", il);
        ggml_build_forward_expand(gf, *rows_packed);
        return *rows_packed;
    }

    // [UPSYNC] upstream's fused ggml_top_k_mask path (a selection without the kq_mask) is not used here: this
    // selection keeps the kq_mask folded in, which the compact / in-place / SJ-KVaRN consumers below rely on

    // the top blocks, then the incomplete tail with n_kv for missing cells
    ggml_tensor * sel_idx_gather = ggml_get_rows(ctx0, inp_kpool->pool_idxs,
            ggml_reshape_1d(ctx0, top_k, n_top_pool*n_tokens)); // [kpool, n_top_pool*n_tokens]
    bind_qsa_tier_scores(sel_idx_gather, 0);
    ggml_tensor * sel_idx = ggml_reshape_2d(ctx0, sel_idx_gather, kpool*n_top_pool, n_tokens);
    sel_idx = ggml_concat(ctx0, sel_idx, inp_kpool->tail_idxs, 0);
    const int64_t n_sel = sel_idx->ne[0];
    GGML_ASSERT(n_sel == inp_kpool->n_sel);

    ggml_build_forward_expand(gf, sel_idx);

    // TODO: figure out to reduce the large copmute buffer that this creates
    // LLAMA_QSA_SEL_INPLACE=1 (opt-in) lowers the peak by ~3 GiB at ub 8192 and 128K context, same values:
    //  - the final slot indices (the last reads of the score) are queued before the n_kv-wide buffers exist;
    //  - the causal mask is added in place, so the selection stays a row-strided view of mask_all instead of a
    //    second n_kv x n_tokens buffer
    // LLAMA_QSA_SEL_DIRECT=1 (opt-in, implies the in-place ordering and padded rows) passes the selection to attention
    // without adding the causal mask, same values: every live selected cell is already visible to its token (a pool is
    // live only when it belongs to the token's sequence and ends at or before it, a tail cell is the token's own or an
    // earlier position of its sequence, and every dead slot goes to a dump row outside the n_kv-wide view), so the add
    // only ever adds 0 to 0 or something to -inf. Nothing then reads the n_kv x n_tokens causal mask, so it is never
    // filled on the host, uploaded or kept in the compute buffer (3 GiB at ub 12288 and 128K context)
    // fork (Q4ARCH-G4): windowed rings keep kq_mask folded into the selection so boundary-straddling pools never leak SWA-masked cells
    const bool is_swa_idx = mctx_hyb->get_idx() != nullptr && mctx_hyb->get_idx()->get_n_swa() > 0;
    static const bool sel_direct_env  = [] { const char * e = getenv("LLAMA_QSA_SEL_DIRECT"); return e && atoi(e) != 0; }();
    static const bool sel_inplace_env = [] { const char * e = getenv("LLAMA_QSA_SEL_INPLACE"); return e && atoi(e) != 0; }();
    const bool sel_direct  = !is_swa_idx && sel_direct_env;
    const bool sel_inplace = sel_direct || sel_inplace_env;
    const bool eff_sel_direct = sel_direct && !inp_kpool->tree1seq_live;

    // scatter zeros for the selected cells into an all -inf row, each dead slot into its own dump row n_kv + slot
    // seeding from sel_idx ties the scatter storage lifetime to this layer
    const int64_t n_kv = inp_kpool->n_kv;

    // live slots address disjoint cells, but padded pools and missing tail cells share the n_kv sentinel, and
    // top_k fills a short selection with invisible pools that can overlap the tail, so the scatter would write
    // some cells from several threads: map every dead slot to its own dump row, idx = dump + live*(idx - dump)
    // a picked pool is live when visible: a visible score is a rectified sum >= 0, an invisible one is -inf
    ggml_tensor * top_score = ggml_get_rows(ctx0, ggml_reshape_3d(ctx0, score, 1, n_pool, n_tokens), top_k); // [1, n_top_pool, n_tokens]
    ggml_tensor * live_pool = ggml_clamp(ctx0, ggml_scale_bias(ctx0, top_score, 1.0f, 1.0f), 0.0f, 1.0f);
    live_pool = ggml_reshape_2d(ctx0, ggml_repeat_4d(ctx0, live_pool, kpool, n_top_pool, n_tokens, 1), kpool*n_top_pool, n_tokens);
    // a tail cell is live unless it is the n_kv sentinel
    ggml_tensor * live_tail = ggml_cast(ctx0, inp_kpool->tail_idxs, GGML_TYPE_F32);
    live_tail = ggml_clamp(ctx0, ggml_scale_bias(ctx0, live_tail, -1.0f, (float) n_kv), 0.0f, 1.0f);
    ggml_tensor * live = ggml_concat(ctx0, live_pool, live_tail, 0); // [n_sel, n_tokens]

    if (sel_ids) {
        GGML_ASSERT(n_tokens == 1 && n_kv > 0 && n_kv <= (1 << 24));
        GGML_ASSERT(n_sel > 0 && n_sel <= INT32_MAX - 255);
        GGML_ASSERT(kq_mask->ne[0] == n_kv && ggml_nelements(kq_mask) == n_kv);
        const int64_t n_compact = GGML_PAD(n_sel, 256);
        const int pad = (int) (n_compact - n_sel);
        ggml_tensor * idx_f = ggml_cast(ctx0, sel_idx, GGML_TYPE_F32);

        // Preserve original cell order among live selections; invisible slots sort after every real cell.
        ggml_tensor * sort_key = ggml_scale_bias(ctx0,
                ggml_mul(ctx0, ggml_scale_bias(ctx0, idx_f, 1.0f, -(float) n_kv), live), 1.0f, (float) n_kv);
        ggml_tensor * order = ggml_argsort(ctx0, sort_key, GGML_SORT_ORDER_ASC);
        ggml_tensor * ordered_idx = ggml_reshape_1d(ctx0,
                ggml_get_rows(ctx0, ggml_reshape_2d(ctx0, idx_f, 1, n_sel), order), n_sel);
        ggml_tensor * ordered_live = ggml_reshape_1d(ctx0,
                ggml_get_rows(ctx0, ggml_reshape_2d(ctx0, live, 1, n_sel), order), n_sel);

        // There is always a visible current cell, in either a complete pool or the incomplete tail.
        // Reuse a live cell for dead slots and FA padding: even masked slots must not decode uninitialized KV bytes.
        ggml_tensor * safe_idx = ggml_get_rows(ctx0, ggml_reshape_2d(ctx0, idx_f, 1, n_sel), ggml_argmax(ctx0, live));
        ggml_tensor * delta = ggml_mul(ctx0, ggml_sub(ctx0, ordered_idx, safe_idx), ordered_live);
        ggml_tensor * live_pad = ggml_pad(ctx0, ordered_live, pad, 0, 0, 0);
        *sel_ids = ggml_cast(ctx0, ggml_add(ctx0, ggml_pad(ctx0, delta, pad, 0, 0, 0), safe_idx), GGML_TYPE_I32);
        cb(*sel_ids, "indexer_compact_ids", il);

        // log(1) = 0 and log(0) = -inf, avoiding 0 * -inf for dead slots. DIRECT deliberately omits the
        // host causal input; otherwise retain every original mask value by gathering the same selected cells.
        ggml_tensor * mask = ggml_log(ctx0, live_pad);
        if (!eff_sel_direct) {
            ggml_tensor * causal = ggml_get_rows(ctx0, ggml_reshape_2d(ctx0, kq_mask, 1, n_kv), *sel_ids);
            mask = ggml_add(ctx0, mask, ggml_reshape_1d(ctx0, causal, n_compact));
        }
        mask = ggml_reshape_4d(ctx0, ggml_cast(ctx0, mask, kq_mask->type), n_compact, 1, 1, 1);
        cb(mask, "indexer_sel_compact", il);
        return mask;
    }

    // dump rows n_kv + slot as a cumulative sum: the meta backend cannot split an arange, which has no source
    ggml_tensor * dump  = ggml_scale_bias(ctx0, ggml_cumsum(ctx0, ggml_fill(ctx0, live, 1.0f)), 1.0f, (float) (n_kv - 1));
    ggml_tensor * idx_f = ggml_cast(ctx0, sel_idx, GGML_TYPE_F32);
    idx_f   = ggml_add(ctx0, ggml_mul(ctx0, ggml_sub(ctx0, idx_f, dump), live), dump);
    sel_idx = ggml_cast(ctx0, idx_f, GGML_TYPE_I32);
    if (union_ids) {
        *union_ids = sel_idx;
    }
    // LLAMA_QSA_DIRECT_LISTS=1 (opt-in, needs DIRECT): a live slot holds a cell < n_kv and a dead one its dump row >= n_kv,
    // so the finite cells of the selection below are exactly the slots < n_kv; the attention node gets these rows too
    // (src[8]) and the CUDA sparse path builds its per-tile cell lists from them without reading the mask
    // LLAMA_LEAN_PROMPT (llama_context turns it on for small cards only; =0/=1 force it) sets DIRECT_LISTS, ROWS_MASK and LLAMA_MOE_WEIGHT_INPLACE together; an explicit flag wins
    // read per graph build: a no_alloc fit context runs before the real llama_context sets LLAMA_LEAN_PROMPT
    const int direct_lists = [] { const char * e = getenv("LLAMA_QSA_DIRECT_LISTS"); if (e) return atoi(e); const char * l = getenv("LLAMA_LEAN_PROMPT"); return l && atoi(l) != 0 ? 1 : 0; }();
    const bool rows_mask = [] { const char * e = getenv("LLAMA_QSA_ROWS_MASK"); if (e) return atoi(e) != 0; const char * l = getenv("LLAMA_LEAN_PROMPT"); return l && atoi(l) != 0; }();
    // [Q4_SJKVARN_COMPACT_DIRECT_SEL] Allow T=1 SJ-KVaRN decode (union_ids != nullptr) to pass sel_idx via src[8] + packed mask
    // only when rows_mask is active and context is deep enough for compact eligibility (avoids short-context scatter+expand).
    // Mode: -1 (unset/auto) = engage at n_kv > 229376 (224K), 0 = off, 1/2 = force on.
    static const int compact_direct_sel_mode = [] {
        const char * c = getenv("GGML_SJKVARN_COMPACT");
        const bool compact_mode1 = !c || !*c || strcmp(c, "1") == 0;
        if (!compact_mode1) {
            return 0;
        }
        const char * e = getenv("GGML_CUDA_Q4_SJKVARN_COMPACT_DIRECT_SEL");
        if (!e || !*e || strcmp(e, "auto") == 0 || strcmp(e, "AUTO") == 0) {
            return -1;
        }
        char lo[8] = {};
        for (size_t i = 0; e[i] && i + 1 < sizeof(lo); ++i) {
            char ch = e[i];
            lo[i] = (ch >= 'A' && ch <= 'Z') ? (char) (ch + ('a' - 'A')) : ch;
        }
        if (strcmp(lo, "off") == 0 || strcmp(lo, "false") == 0 || strcmp(lo, "no") == 0) {
            return 0;
        }
        char * end = nullptr;
        const long val = strtol(e, &end, 10);
        if (end != e && val == 0) {
            return 0;
        }
        return 1;
    }();
    const bool compact_direct_sel = compact_direct_sel_mode > 0 || (compact_direct_sel_mode == -1 && n_kv > 229376);
    const bool use_rows_t1 = compact_direct_sel && rows_mask && n_tokens == 1 && union_ids != nullptr &&
            n_kv % 256 == 0 && GGML_PAD(std::min<int64_t>(n_kv, n_sel), 256) < n_kv / 2;
    const bool single_stream_ub = n_seqs_eff() == 1 || mctx_hyb->get_attn()->get_n_stream_cache() == 1;
    const bool use_rows = single_stream_ub && direct_lists > 0 && eff_sel_direct &&
            (n_tokens > 1 || use_rows_t1) &&
            kq_mask->ne[2] == 1 && kq_mask->ne[3] == 1 && n_seqs_unq_eff() == 1;
    if (use_rows) {
        static std::atomic<bool> logged{false};  // engagement line for gates (LEANAUTO): first graph of a real context (reserve or prompt)
        if (!model.no_alloc() && !logged.exchange(true)) {  // the muted -fit no_alloc trial pass must not use up the one-shot
            LLAMA_LOG_WARN("%s: lean prompt engaged: QSA direct lists (%d-token batch)\n", __func__, (int) n_tokens);
        }
        GGML_ASSERT(fa_sel_rows == nullptr);
        fa_sel_rows = sel_idx;
    }
    if (sel_inplace) {
        ggml_build_forward_expand(gf, sel_idx);
    }

    // LLAMA_QSA_ROWS_MASK=1 (opt-in, needs DIRECT_LISTS + DIRECT): with the rows on the attention node, a prompt batch gets
    // a zero-filled one-bit mask (n_kv/32 I32 words per token, ~0.15 GB at 100K x 12288) instead of the f16 selection
    // (~2.4 GB filled, repeated and scattered every attention ubatch); the CUDA attention node sets the bit of each row
    // cell < n_kv before any route reads the mask (ggml_cuda_flash_attn_ext_rows_mask): the same visible cells
    // the packed mask only exists with direct lists (use_rows); without them the f16 selection is built as before
    static bool warned = false;
    if (!warned && rows_mask && direct_lists <= 0) {
        LLAMA_LOG_WARN("%s: LLAMA_QSA_ROWS_MASK ignored: needs QSA direct lists (LLAMA_QSA_DIRECT_LISTS / LLAMA_LEAN_PROMPT)\n", __func__);
        warned = true;
    }
    if (rows_mask && use_rows && n_kv % 128 == 0 && kq_mask->ne[0] == n_kv && kq_mask->ne[1] == n_tokens) {
        ggml_tensor * bits = ggml_fill_inplace(ctx0, ggml_new_tensor_4d(ctx0, GGML_TYPE_I32, n_kv/32, n_tokens, 1, 1), 0.0f);
        cb(bits, "indexer_sel_bits", il);
        return bits;
    }

    // In place, the selection is a row-strided view of mask_all: keep the stride a multiple of 16 bytes for FA.
    // Compact attention above never constructs these history-wide mask buffers.
    const int64_t n_row = sel_inplace ? GGML_PAD(n_kv + n_sel, 64) : n_kv + n_sel;
    ggml_tensor * mask_all = ggml_new_tensor_4d(ctx0, kq_mask->type, n_row, 1, 1, 1);
    mask_all = ggml_fill(ctx0, mask_all, -INFINITY);
    mask_all = ggml_repeat_4d(ctx0, mask_all, n_row, n_tokens, 1, 1);
    mask_all = ggml_reshape_3d(ctx0, mask_all, 1, n_row, n_tokens);

    ggml_tensor * zeros = ggml_new_tensor_4d(ctx0, kq_mask->type, n_sel, 1, 1, 1);
    zeros = ggml_fill(ctx0, zeros, 0.0f);
    zeros = ggml_repeat_4d(ctx0, zeros, n_sel, n_tokens, 1, 1);
    zeros = ggml_reshape_3d(ctx0, zeros, 1, n_sel, n_tokens);

    ggml_tensor * sel = ggml_set_rows(ctx0, mask_all, zeros, ggml_reshape_3d(ctx0, sel_idx, n_sel, n_tokens, 1));

    GGML_ASSERT(kq_mask->ne[0] == n_kv && kq_mask->ne[1]*kq_mask->ne[2]*kq_mask->ne[3] == n_tokens);
    const size_t row = sel->nb[2];
    sel = ggml_view_4d(ctx0, sel, n_kv, kq_mask->ne[1], kq_mask->ne[2], kq_mask->ne[3],
            row, row*kq_mask->ne[1], row*kq_mask->ne[1]*kq_mask->ne[2], 0);
    if (!eff_sel_direct) {
        sel = sel_inplace ? ggml_add_inplace(ctx0, sel, kq_mask) : ggml_add(ctx0, sel, kq_mask);
    }
    cb(sel, "indexer_sel", il);

    return sel;
}

// Dense GQA self-attention over the cells that the QSA mask keeps.
ggml_tensor * llama_model_qwen4exp::graph::build_attn_qsa(
        llm_graph_input_attn_kv * inp,
        ggml_tensor *             q_cur,
        ggml_tensor *             k_cur,
        ggml_tensor *             v_cur,
        ggml_tensor *             sel,
        ggml_tensor *             sel_ids,
        ggml_tensor *             union_ids,
        ggml_tensor *             rows_packed,
        int32_t                   sel_group,
        int64_t                   n_sel,
        float                     kq_scale,
        int                       il) {
    // rotate q/k/v before they reach a quantized cache, as the dense path does. the indexer
    // has already scored with its own query in build_qsa_sel, so the selection is unaffected.
    const bool skip_store = (k_cur == nullptr || v_cur == nullptr);
    GGML_ASSERT((k_cur == nullptr) == (v_cur == nullptr));
    if (inp->self_k_rot[il]) {
        q_cur = llama_mul_mat_hadamard(ctx0, q_cur, inp->self_k_rot[il]);
        if (!skip_store) {
            k_cur = llama_mul_mat_hadamard(ctx0, k_cur, inp->self_k_rot[il]);
        }
    }

    if (inp->self_v_rot[il] && !skip_store) {
        v_cur = llama_mul_mat_hadamard(ctx0, v_cur, inp->self_v_rot[il]);
    }

    // SJ-KVaRN: the same Q/K/V rotation build_attn applies; the FA node gets the sealed records attached below
    const bool sj = inp->self_sj_kvarn_desc != nullptr;
    bool sj_fused = false;
    if (sj) {
        if (!skip_store) {
            sj_fused = build_attn_sj_kvarn_rot(inp, q_cur, k_cur, v_cur, il);
        } else {
            const auto * mctx_cur = inp->mctx;
            GGML_ASSERT(!mctx_cur->sj_kvarn_kunrot() && "LLAMA_INKKV_KUNROT: Inkling pair path only");
            const auto * sj_wush = mctx_cur->get_sj_wush(il);
            GGML_ASSERT(sj_wush == nullptr && "skip_store does not support WUSH-KV");
            sj_fused = mctx_cur->get_sj_kvarn().body_type != GGML_TYPE_TURBO4_0 &&
                    ggml_sj_kvarn_fused_rot_enabled();
            if (!sj_fused && !ggml_is_contiguous(q_cur)) {
                q_cur = ggml_cont(ctx0, q_cur);
            }
            const int group = mctx_cur->get_sj_kvarn().body_type == GGML_TYPE_TURBO4_0 ? 128 : 256;
            if (!sj_fused) {
                q_cur = ggml_turbo_wht(ctx0, q_cur, 0, group, nullptr);
                cb(q_cur, "q_sj_kvarn_rot", il);
            }
        }
    }

    // these nodes are added to the graph together so that they are not reordered
    // by doing so, the number of splits in the graph is reduced
    // expand k later to enable rope fusion which directly writes into k-v cache
    ggml_build_forward_expand(gf, q_cur);
    if (!skip_store) {
        ggml_build_forward_expand(gf, v_cur);
        ggml_build_forward_expand(gf, k_cur);
    }

    const auto * mctx_cur = inp->mctx;

    // store to KV cache
    if (!skip_store) {
        const auto & k_idxs = inp->get_k_idxs();
        const auto & v_idxs = inp->get_v_idxs();

        ggml_build_forward_expand(gf, mctx_cur->cpy_k(ctx0, k_cur, k_idxs, il));
        ggml_build_forward_expand(gf, mctx_cur->cpy_v(ctx0, v_cur, v_idxs, il));
    }

    if (sj) {
        build_attn_sj_kvarn_pend(inp, sj_fused, il);
        sj_kvarn_pending.selected = union_ids;
    }

    ggml_tensor * q = q_cur;
    ggml_tensor * k = mctx_cur->get_k(ctx0, il);
    ggml_tensor * v = mctx_cur->get_v(ctx0, il);

    if (rows_packed != nullptr) {
        GGML_ASSERT(!sel_ids && !union_ids && sel_group >= 1 && sel_group <= 8);
        const int64_t n_tokens = q_cur->ne[2];
        const int64_t n_grp1   = (n_tokens + sel_group - 1) / sel_group;
        const int64_t pad      = n_grp1 * sel_group - n_tokens;

        ggml_tensor * kv_rows    = ggml_top_k_rows_packed_rows(ctx0, rows_packed);
        ggml_tensor * sel_counts = ggml_top_k_rows_packed_counts(ctx0, rows_packed);
        ggml_tensor * mask       = nullptr;
        if (sel_group > 1) {
            ggml_tensor * bits = ggml_top_k_rows_packed_bits(ctx0, rows_packed);
            mask = ggml_reshape_4d(ctx0, bits, bits->ne[0], sel_group, 1, n_grp1);
        }
        cb(kv_rows, "kv_rows_qsa", il);
        if (mask) {
            cb(mask, "kq_mask_qsa", il);
        }

        // Pad query slices only after Q rotation/cache writes so KV stores never see dummy positions.
        q = build_attn_turbo_q(q, k, mctx_cur);
        if (pad > 0) {
            q = ggml_pad(ctx0, q, 0, 0, (int) pad, 0);
        }

        GGML_ASSERT(fa_sel_rows == nullptr && fa_kv_rows_counts == nullptr);
        fa_kv_rows_counts = sel_counts;

        ggml_tensor * cur = build_attn_mha(q, k, v, nullptr, mask, kv_rows, nullptr, nullptr, 0, kq_scale, il);
        GGML_ASSERT(fa_kv_rows_counts == nullptr && "QSA kv_rows counts must attach to this layer's attention node");
        GGML_ASSERT(sj_kvarn_pending.body == nullptr && "SJ-KVaRN cache requires the flash-attention path");
        if (pad > 0) {
            cur = ggml_cont(ctx0, ggml_view_2d(ctx0, cur, cur->ne[0], n_tokens, cur->nb[1], 0));
        }
        cb(cur, "kqv_out", il);

        cur = build_attn_turbo_v_out(cur, v, il);
        if (inp->self_v_rot[il]) {
            cur = llama_mul_mat_hadamard(ctx0, cur, inp->self_v_rot[il]);
        }
        return cur;
    }

    // the selection mask already carries the causal mask
    GGML_ASSERT(inp->self_attn_mask.rows == nullptr && "QSA needs the plain [n_kv, n_tokens] mask, not the per-sequence rows");
    ggml_tensor * kq_mask = inp->self_attn_mask.raw;
    // an in-place selection is a row-strided view that already has the mask shape
    GGML_ASSERT(sel_ids || ggml_is_contiguous(sel) || ggml_are_same_shape(sel, kq_mask));
    // LLAMA_QSA_ROWS_MASK: a packed I32 selection is already [n_kv/32, n_tokens]
    ggml_tensor * mask = sel_ids || sel->type == GGML_TYPE_I32 ? sel : ggml_is_contiguous(sel) ?
            ggml_reshape_4d(ctx0, sel, kq_mask->ne[0], kq_mask->ne[1], kq_mask->ne[2], kq_mask->ne[3]) : sel;
    cb(mask, "kq_mask_qsa", il);

    if (sel_ids) {
        GGML_ASSERT(!sj && q_cur->ne[2] == 1);
        k = build_qsa_gather_bytes(ctx0, k, sel_ids);
        v = build_qsa_gather_bytes(ctx0, v, sel_ids);
        cb(k, "K_cache_compact", il);
        cb(v, "V_cache_compact", il);
    }

    // TurboQuant/TQ K caches hold WHT-rotated K: rotate Q to match, as the dense path does
    q = build_attn_turbo_q(q, k, mctx_cur);

    ggml_tensor * cur = build_attn_mha(q, k, v, nullptr, mask, nullptr /* kv_rows */, nullptr, nullptr, n_sel, kq_scale, il);
    cb(cur, "kqv_out", il);
    GGML_ASSERT(fa_sel_rows == nullptr && "QSA selection rows must attach to this layer's attention node");

    GGML_ASSERT(sj_kvarn_pending.body == nullptr && "SJ-KVaRN cache requires the flash-attention path");

    cur = build_attn_turbo_v_out(cur, v, il);

    // the rotation is its own inverse, so undo it on the value side of the output
    if (inp->self_v_rot[il]) {
        cur = llama_mul_mat_hadamard(ctx0, cur, inp->self_v_rot[il]);
    }

    return cur;
}

ggml_tensor * llama_model_qwen4exp::graph::build_layer_attn(
        llm_graph_input_attn_kv * inp,
        const llama_memory_hybrid_idx_context * mctx_hyb,
        llm_graph_input_kpool *   inp_kpool,
        ggml_tensor *             cur,
        ggml_tensor *             inp_pos,
        int                       il,
        bool                      skip_store) {
    const int64_t n_tokens = cur->ne[1];
    const int64_t n_embd_head = hparams.n_embd_head_v();
    GGML_ASSERT(n_embd_head == hparams.n_embd_head_k());

    // indexer reads the same block input as q/k/v; no cache or no ratio means dense
    const bool qsa = inp_kpool != nullptr && hparams.dsv4_compress_ratios[il] > 0;

    static const bool compact = [] { const char * e = getenv("LLAMA_MTP_QSA_COMPACT"); return e && atoi(e) != 0; }();
    bool use_compact = compact && qsa && cparams.ctx_type == LLAMA_CONTEXT_TYPE_MTP && n_tokens == 1 &&
            cparams.flash_attn && n_embd_head == 256 && inp->self_sj_kvarn_desc == nullptr &&
            inp_kpool->n_kv > 0 && inp_kpool->n_kv <= (1 << 24);
    if (use_compact) {
        // Only native, non-transposed compressed KV cells are eligible. Other layouts retain the dense mask path.
        auto eligible = [](const ggml_tensor * t) {
            return (t->type == GGML_TYPE_TQ5_0 || t->type == GGML_TYPE_TURBO4_0) &&
                    t->ne[0] == 256 && t->ne[1] > 0 && t->ne[2] > 0 && t->ne[3] == 1 &&
                    t->nb[0] == ggml_type_size(t->type) && t->nb[1] == ggml_row_size(t->type, 256) &&
                    t->nb[2] >= t->nb[1]*(size_t) t->ne[1] && t->nb[2] % sizeof(int32_t) == 0 &&
                    t->nb[3] % sizeof(int32_t) == 0;
        };
        use_compact = eligible(inp->mctx->get_k(ctx0, il)) && eligible(inp->mctx->get_v(ctx0, il));
    }
    const int64_t n_seqs_unq = std::max<int64_t>(1, n_seqs_unq_eff());
    int32_t sel_group = 1;
    if (n_tokens == 1 || (n_seqs_unq > 1 && n_tokens <= 8 * n_seqs_unq)) {
        sel_group = 1;
    } else if (n_seqs_unq == 1 && n_tokens <= 8) {
        sel_group = (int32_t) n_tokens;
    } else {
        sel_group = 8;
    }
    // QWEN4DAY0 12-04: default OFF. The route only started engaging with 846f596f3 (head-count fix); on UD-IQ4_XS (HOME 3090 Ti
    // 350 W, -c 131072) it peaked at 23,874 MiB, over the 23,552 MiB cap (a 3K screen was also slower; no 100K gate yet). =1 opts in.
    static const bool rows_packed_env = [] {
        const char * e = getenv("LLAMA_QSA_ROWS_PACKED");
        if (e == nullptr || *e == '\0') {
            return false;
        }
        return std::strcmp(e, "0") != 0 && std::strcmp(e, "off") != 0 &&
               std::strcmp(e, "false") != 0 && std::strcmp(e, "no") != 0;
    }();
    // [Q4P_QSATOPK] Opt-in decode/verify (T = 1..8) pool-direct radix top-k + Split-K pool attention (default OFF).
    // Restricted to T <= 8 so prefill/reserve graphs never grow compute VRAM past the 23,552 MiB cap.
    static const bool q4p_qsatopk_env = [] {
        const char * e = getenv("GGML_CUDA_Q4P_QSATOPK");
        if (e == nullptr || *e == '\0') {
            return false;
        }
        return std::strcmp(e, "0") != 0 && std::strcmp(e, "off") != 0 &&
               std::strcmp(e, "false") != 0 && std::strcmp(e, "no") != 0;
    }();
    // [Q4_SJQSA_FUSED] Opt-in fused sparse QSA SJ-KVaRN 4/4 decode/verify attention (T = 1..8, default OFF).
    // Bypasses the dense 100K-token SJ-KVaRN fallback and global F16 scratch gather for both trunk QSA and MTP layers.
    static const bool q4_sjqsa_fused_env = [] {
        const char * e = getenv("GGML_CUDA_Q4_SJQSA_FUSED");
        if (e == nullptr || *e == '\0') {
            return false;
        }
        return std::strcmp(e, "0") != 0 && std::strcmp(e, "off") != 0 &&
               std::strcmp(e, "false") != 0 && std::strcmp(e, "no") != 0;
    }();
    const bool q4_sjqsa_fused_wants = q4_sjqsa_fused_env && n_tokens >= 1 && n_tokens <= 8 &&
            n_embd_head == 256 && qsa && inp->self_sj_kvarn_desc != nullptr &&
            inp_kpool->n_kv <= (1 << 24);
    const bool q4p_qsatopk_wants = q4p_qsatopk_env && n_tokens >= 1 && n_tokens <= 8 &&
            n_embd_head == 256 && qsa && inp_kpool->n_kv <= (1 << 24) &&
            inp_kpool->pool_cells != nullptr && inp_kpool->pool_cells->ne[0] <= 65536;
    bool use_rows_packed = (rows_packed_env || q4p_qsatopk_wants || q4_sjqsa_fused_wants) && qsa && !use_compact &&
            cparams.flash_attn && !cparams.training && cparams.kv_stream_arena_mib == 0 &&
            cparams.offload_kqv && llama_lsa_cfg().mode == llama_lsa_config::OFF &&
            !mctx_hyb->tree1seq_live(&ubatch) &&
            (mctx_hyb->get_idx() == nullptr || mctx_hyb->get_idx()->get_n_swa() == 0) &&
            inp->self_attn_mask.rows == nullptr && inp_kpool->n_kv > 0;
    if (use_rows_packed) {
        auto * layer_dev = model.dev_layer(il);
        const bool layer_cuda = layer_dev && ggml_backend_dev_type(layer_dev) == GGML_BACKEND_DEVICE_TYPE_GPU &&
                std::strncmp(ggml_backend_dev_name(layer_dev), "CUDA", 4) == 0;
        const ggml_tensor * k_cache = inp->mctx->get_k(ctx0, il);
        const ggml_tensor * v_cache = inp->mctx->get_v(ctx0, il);
        const int64_t hkv_k = k_cache ? k_cache->ne[1] : 0;
        use_rows_packed = layer_cuda && k_cache != nullptr && v_cache != nullptr &&
                k_cache->ne[3] == 1 && v_cache->ne[3] == 1 &&
                v_cache->nb[1] <= v_cache->nb[2] &&
                hkv_k > 0 && hkv_k <= 65535 &&
                hkv_k == v_cache->ne[1] && n_head % hkv_k == 0 &&
                k_cache->ne[2] == v_cache->ne[2];
        // QWEN4DAY0 review 20261204T045238Z item 2: the SJ-KVaRN rows route can read never-written scratch rows when a
        // stream-K block starts past KV_max, and the fixup no longer drops a NaN partial. Until that has a test, SJ caches
        // keep the cand36 QSA path; LLAMA_QSA_ROWS_PACKED_SJ=1 opts in (GGML_CUDA_Q4P_QSATOPK=1 uses its own Split-K kernel).
        static const bool rows_packed_sj = [] { const char * e = getenv("LLAMA_QSA_ROWS_PACKED_SJ"); return e && atoi(e) != 0; }();
        if (use_rows_packed && inp->self_sj_kvarn_desc != nullptr && !rows_packed_sj && !q4p_qsatopk_wants && !q4_sjqsa_fused_wants) {
            use_rows_packed = false;
        }
        if (use_rows_packed && inp->self_sj_kvarn_desc != nullptr) {
            uint32_t bk = 0, bv = 0;
            inp->mctx->get_sj_kvarn_layer_tier(il, bk, bv);
            const ggml_tensor * body = inp->mctx->get_sj_kvarn_body(il);
            const bool body_is_resident = [&]() -> bool {
                const ggml_tensor * r = body;
                while (r && r->view_src) {
                    r = r->view_src;
                }
                if (!r || !r->buffer) {
                    return false;
                }
                auto * btype = ggml_backend_buffer_get_type(r->buffer);
                return llama_buft_is_split_body(btype) || llama_buft_is_kv_tier(btype);
            }();
            const bool q4_sjqsa_fused_ok = q4_sjqsa_fused_wants && !body_is_resident;
            if (!rows_packed_sj && !q4p_qsatopk_wants && !q4_sjqsa_fused_ok) {
                use_rows_packed = false;
            }
            use_rows_packed = use_rows_packed && bk == 4 && bv == 4 && body != nullptr &&
                    body->op_params[7] == GGML_TYPE_F32 &&
                    n_embd_head == 256 && k_cache->type == v_cache->type &&
                    (k_cache->type == GGML_TYPE_F16 || k_cache->type == GGML_TYPE_Q8_0 || k_cache->type == GGML_TYPE_TQ6_0);
            if (use_rows_packed && !q4p_qsatopk_wants && !q4_sjqsa_fused_ok) {
                const int64_t n_kv = inp_kpool->n_kv;
                const auto is_prefill_shape = [&](int32_t sg) -> bool {
                    const int64_t n_slices = (n_tokens + sg - 1) / sg;
                    const int64_t total_q  = (int64_t) sg * n_slices;
                    return sg > 16 || (sg > 1 && n_slices > 1 && total_q > 16) || n_slices > 32;
                };
                const auto sj_slice_bytes = [&](int32_t sg) -> size_t {
                    const int64_t n_res_try = GGML_PAD(std::min<int64_t>(n_kv, (int64_t) sg * inp_kpool->n_sel), 256);
                    const size_t kv_slice   = 2 * GGML_PAD((size_t) n_res_try * (size_t) hkv_k * 256 * sizeof(uint16_t), 128);
                    const size_t mask_slice = GGML_PAD((size_t) sg * (size_t) (n_res_try / 32) * sizeof(uint32_t), 128);
                    const size_t meta_slice = GGML_PAD((size_t) sg * sizeof(int32_t), 128);
                    return kv_slice + mask_slice + meta_slice;
                };
                while (sel_group > 1 && is_prefill_shape(sel_group) && sj_slice_bytes(sel_group) > (size_t(40) << 20)) {
                    sel_group /= 2;
                }
                if (is_prefill_shape(sel_group) && sj_slice_bytes(sel_group) > (size_t(40) << 20)) {
                    use_rows_packed = false;
                }
            }
        } else if (use_rows_packed) {
            const auto kt = k_cache->type;
            const auto vt = v_cache->type;
            const bool pair_ok =
                (kt == GGML_TYPE_F16 && vt == GGML_TYPE_F16 &&
                    (n_embd_head == 64 || n_embd_head == 80 || n_embd_head == 96 ||
                     n_embd_head == 112 || n_embd_head == 128 || n_embd_head == 256)) ||
                (rows_packed_env && (
                (n_embd_head == 256 && kt == GGML_TYPE_Q8_0 &&
                    (vt == GGML_TYPE_Q8_0 || vt == GGML_TYPE_TURBO3_0 || vt == GGML_TYPE_TURBO4_0 || vt == GGML_TYPE_Q5_1)) ||
                ((n_embd_head == 128 || n_embd_head == 256) &&
                    ((kt == GGML_TYPE_TQ6_0 && (vt == GGML_TYPE_TQ6_0 || vt == GGML_TYPE_TURBO3_0)) ||
                     (kt == GGML_TYPE_TQ5_0 && (vt == GGML_TYPE_TQ5_0 || vt == GGML_TYPE_TURBO3_0)) ||
                     (kt == GGML_TYPE_TURBO4_0 && vt == GGML_TYPE_TURBO4_0) ||
                     (kt == GGML_TYPE_TURBO3_0 && vt == GGML_TYPE_TURBO3_0) ||
                     (kt == GGML_TYPE_TURBO2_0 && vt == GGML_TYPE_TURBO2_0))) ||
                (n_embd_head == 256 &&
                    ((kt == GGML_TYPE_TQ6_0 && (vt == GGML_TYPE_TQ5_0 || vt == GGML_TYPE_TURBO4_0)) ||
                     (kt == GGML_TYPE_TQ5_0 && vt == GGML_TYPE_TURBO4_0)))));
            use_rows_packed = pair_ok;
        }
        if (use_rows_packed && !model.no_alloc()) {
            static std::atomic<bool> logged_rows_packed{false};
            if (!logged_rows_packed.exchange(true, std::memory_order_relaxed)) {
                LLAMA_LOG_INFO("[%s] active (layer=%d, sj=%d, n_tokens=%lld, sel_group=%d, hkv=%lld, type=%s/%s)\n",
                        q4_sjqsa_fused_wants && !rows_packed_env ? "Q4_SJQSA_FUSED" :
                        (q4p_qsatopk_wants && !rows_packed_env ? "Q4P_QSATOPK" : "QSA-ROWS"),
                        il, inp->self_sj_kvarn_desc != nullptr ? 1 : 0, (long long) n_tokens, sel_group, (long long) hkv_k,
                        ggml_type_name(k_cache->type), ggml_type_name(v_cache->type));
            }
        }
    }

    ggml_tensor * sel_ids = nullptr;
    ggml_tensor * union_ids = nullptr;
    ggml_tensor * rows_packed = nullptr;
    const char * clock = getenv("GGML_CUDA_QSA_RESIDENT_CLOCK");
    const bool clock_ok = !clock || atoi(clock) != 0;
    const bool sj_clock_active = mctx_hyb != nullptr && mctx_hyb->get_attn() != nullptr &&
            (mctx_hyb->get_attn()->get_sj_kvarn().resident_cells > 0 || mctx_hyb->get_attn()->kv_tier_on());
    const bool single_seq_union = (cparams.n_seq_max == 1 || sj_clock_active) && n_tokens <= 8 && n_seqs_eff() == 1;
    int64_t max_seq_rows = n_tokens;
    const bool multi_seq_split_ok = hydra_n_seqs < 0 && ubatch.n_seqs_unq > 1 && ubatch.n_seqs == ubatch.n_seqs_unq && // [HYDRA] not inside a pass (SJ-KVaRN clock union only)
            (ubatch.is_ragged() || (n_tokens % (int64_t) ubatch.n_seqs_unq) == 0);
    if (multi_seq_split_ok) {
        max_seq_rows = 0;
        for (uint32_t s = 0; s < ubatch.n_seqs_unq; ++s) {
            max_seq_rows = std::max<int64_t>(max_seq_rows, (int64_t) ubatch.set_rows(s));
        }
    }
    const bool multi_seq_clock_union = sj_clock_active && n_embd_head == 256 &&
            multi_seq_split_ok && max_seq_rows >= 1 && max_seq_rows <= 8;
    const bool use_union = clock_ok && qsa && !use_rows_packed &&
            inp->self_sj_kvarn_desc != nullptr && cparams.flash_attn &&
            (single_seq_union || multi_seq_clock_union);
    ggml_tensor * sel = qsa ? build_qsa_sel(mctx_hyb, inp_kpool, cur, inp_pos, inp->self_attn_mask.raw,
            use_compact ? &sel_ids : nullptr, use_union ? &union_ids : nullptr,
            use_rows_packed ? &rows_packed : nullptr, sel_group, il, skip_store) : nullptr;

    // Qwen3Next uses a single Q projection that outputs query + gate
    // fork (LOOPQFN): q, k and v read cur: one stacked LoRA A (all null when no loop LoRA runs here)
    const auto & l = lw(il);
    const auto loop_qkv = loop_lora(LQFN_ATT, cur);
    ggml_tensor * Qcur_full = loop_add(build_lora_mm(l.wq, cur, l.wq_s), loop_qkv[0]); // [ (n_embd_head * 2) * n_head, n_tokens ]
    cb(Qcur_full, "Qcur_full", il);

    ggml_tensor * Qcur = ggml_view_3d(ctx0, Qcur_full, n_embd_head, n_head, n_tokens,
        ggml_element_size(Qcur_full) * n_embd_head * 2,
        ggml_element_size(Qcur_full) * n_embd_head * 2 * n_head, 0);
    cb(Qcur, "Qcur_reshaped", il);

    Qcur = build_norm(Qcur, l.attn_q_norm, nullptr, LLM_NORM_RMS, il);
    cb(Qcur, "Qcur_normed", il);

    ggml_tensor * Kcur = nullptr;
    ggml_tensor * Kcur_mm = nullptr;
    ggml_tensor * Vcur = nullptr;
    ggml_tensor * Vcur_mm = nullptr;
    if (!skip_store) {
        Kcur = loop_add(build_lora_mm(l.wk, cur, l.wk_s), loop_qkv[1]);
        Kcur_mm = Kcur;
        cb(Kcur, "Kcur", il);

        Vcur = loop_add(build_lora_mm(l.wv, cur, l.wv_s), loop_qkv[2]);
        Vcur_mm = Vcur;
        cb(Vcur, "Vcur", il);

        Kcur = ggml_reshape_3d(ctx0, Kcur, n_embd_head, n_head_kv, n_tokens);
        Kcur = build_norm(Kcur, l.attn_k_norm, nullptr, LLM_NORM_RMS, il);
        cb(Kcur, "Kcur_normed", il);

        Vcur = ggml_reshape_3d(ctx0, Vcur, n_embd_head, n_head_kv, n_tokens);
    }

    // Apply IMRoPE
    Qcur = build_rope(Qcur, inp_pos, il);
    if (!skip_store) {
        Kcur = build_rope(Kcur, inp_pos, il);
    }

    cb(Qcur, "Qcur", il);
    if (!skip_store) {
        cb(Kcur, "Kcur", il);
        cb(Vcur, "Vcur", il);
    }

    // [Q4P-QKNR] Opt-in (GGML_CUDA_Q4P_QKNR=1|check, default off): expand wq/wk/wv ahead of the Q/K
    // norms so Q(norm+rope), K(norm+rope), and cpy_k/cpy_v form one contiguous fusion window while
    // keeping every [QKVSIDE] seed tensor and node name unchanged.
    static const bool q4p_qknr = [] {
        const char * e = std::getenv("GGML_CUDA_Q4P_QKNR");
        return e == nullptr || e[0] == '\0' || std::strcmp(e, "check") == 0 || std::atoi(e) != 0; // q4/perf-int: default ON
    }();
    if (q4p_qknr) {
        ggml_build_forward_expand(gf, Qcur_full);
        if (!skip_store) {
            ggml_build_forward_expand(gf, Kcur_mm);
            ggml_build_forward_expand(gf, Vcur_mm);
        }
    }

    const float kq_scale = hparams.f_attention_scale == 0.0f ? 1.0f / sqrtf(float(n_embd_head)) : hparams.f_attention_scale;

    if (sel) {
        cur = build_attn_qsa(inp, Qcur, Kcur, Vcur, sel, sel_ids, union_ids, rows_packed, sel_group, inp_kpool->n_sel, kq_scale, il);
    } else {
        GGML_ASSERT(!skip_store && "skip_store requires QSA path");
        cur = build_attn(inp,
                    nullptr, nullptr, nullptr,
                    Qcur, Kcur, Vcur, nullptr, nullptr, nullptr, kq_scale, il);
    }
    cb(cur, "attn_pregate", il);

    static const bool qwen4_attn_gate_fused = [] {
        const char * e = std::getenv("LLAMA_QWEN4_ATTN_GATE_FUSED");
        return e == nullptr || std::strcmp(e, "0") != 0;
    }();
    if (qwen4_attn_gate_fused && model.split_mode() != LLAMA_SPLIT_MODE_TENSOR &&
            cur->type == GGML_TYPE_F32 && Qcur_full->type == GGML_TYPE_F32 &&
            ggml_is_contiguous(cur) && ggml_is_contiguous(Qcur_full) &&
            Qcur_full->ne[0] == 2 * cur->ne[0] &&
            Qcur_full->ne[1] == cur->ne[1] && Qcur_full->ne[2] == cur->ne[2] && Qcur_full->ne[3] == cur->ne[3]) {
        cur = ggml_qwen4_attn_gate_mul(ctx0, cur, Qcur_full, (int32_t) n_embd_head);
        cb(cur, "attn_gated", il);
    } else {
        ggml_tensor * gate = ggml_view_3d(ctx0, Qcur_full, n_embd_head, n_head, n_tokens,
            ggml_element_size(Qcur_full) * n_embd_head * 2,
            ggml_element_size(Qcur_full) * n_embd_head * 2 * n_head,
            ggml_element_size(Qcur_full) * n_embd_head);
        gate = ggml_cont_2d(ctx0, gate, n_embd_head * n_head, n_tokens);
        cb(gate, "gate_reshaped", il);

        ggml_tensor * gate_sigmoid = ggml_sigmoid(ctx0, gate);
        cb(gate_sigmoid, "gate_sigmoid", il);

        cur = ggml_mul(ctx0, cur, gate_sigmoid);
        cb(cur, "attn_gated", il);
    }

    ggml_tensor * attn_in = cur;
    cur = build_lora_mm(l.wo, cur, l.wo_s);
    cur = loop_add(cur, loop_lora(LQFN_OUT, attn_in)[0]);
    cb(cur, "attn_output", il);

    return cur;
}

ggml_tensor * llama_model_qwen4exp::graph::build_layer_attn_linear(
        llm_graph_input_rs * inp,
        ggml_tensor *        cur,
        int                  il) {
    const auto * mctx_cur = inp->mctx;

    const int64_t d_inner      = hparams.ssm_d_inner;
    const int64_t n_seqs       = n_seqs_eff(); // [HYDRA] the sequences of the data-parallel pass
    const int64_t head_k_dim   = hparams.ssm_d_state;
    const int64_t num_k_heads  = hparams.ssm_n_group;
    const int64_t num_v_heads  = hparams.ssm_dt_rank;
    const int64_t head_v_dim   = hparams.ssm_d_state;
    const int64_t n_seq_tokens = ubatch.n_seq_tokens;

    GGML_ASSERT(n_seqs != 0);
    GGML_ASSERT(ubatch.equal_seqs());
    GGML_ASSERT(n_tokens == n_seq_tokens * n_seqs);
    GGML_ASSERT(head_v_dim * num_v_heads == d_inner);

    loop_att = loop_lora(LQFN_ATT, cur);
    auto qkvz = build_qkvz(cur, il);
    ggml_tensor * qkv_mixed = qkvz.first;
    ggml_tensor * z         = qkvz.second;

    ggml_tensor * beta  = nullptr;
    ggml_tensor * alpha = nullptr;
    if (layer_of(il).ssm_beta_alpha_cat) {
        // beta and alpha read the same input: one matmul, then the beta rows and the alpha rows
        ggml_tensor * ba = build_lora_mm(layer_of(il).ssm_beta_alpha_cat, cur);
        if (loop_att[2]) {
            ba = loop_add(ba, ggml_concat(ctx0, loop_att[2], loop_att[3], 0));
        }
        cb(ba, "beta_alpha", il);

        beta  = ggml_view_4d(ctx0, ba, 1, num_v_heads, n_seq_tokens, n_seqs,
                ggml_element_size(ba), ba->nb[1], ba->nb[1] * n_seq_tokens, 0);
        alpha = ggml_view_3d(ctx0, ba, num_v_heads, n_seq_tokens, n_seqs,
                ba->nb[1], ba->nb[1] * n_seq_tokens, ggml_row_size(ba->type, num_v_heads));
    } else {
        beta = loop_add(build_lora_mm(layer_of(il).ssm_beta, cur, layer_of(il).ssm_beta_s), loop_att[2]);
        beta = ggml_reshape_4d(ctx0, beta, 1, num_v_heads, n_seq_tokens, n_seqs);

        alpha = loop_add(build_lora_mm(layer_of(il).ssm_alpha, cur, layer_of(il).ssm_alpha_s), loop_att[3]);
        alpha = ggml_reshape_3d(ctx0, alpha, num_v_heads, n_seq_tokens, n_seqs);
    }
    cb(beta, "beta", il);
    cb(alpha, "alpha", il);

    beta = ggml_sigmoid(ctx0, beta);
    cb(beta, "beta_sigmoid", il);

    // [GDNBF16] ssm_beta and ssm_alpha are BF16, so at 32+ tokens the CUDA cuBLAS path rounds cur to BF16 once per
    // matmul; cast it once and feed both: the same rounding (round to nearest even) and the same GEMM. Plain matmuls on
    // cur only (no LoRA or precision policy); small batches take the vector / mmf kernels, which read cur in f32.
    // LLAMA_NO_GDN_BF16_ONCE=1 keeps the two conversions. The merged [beta | alpha] weight is one matmul already.
    if (!layer_of(il).ssm_beta_alpha_cat) {
        static const bool no_once = [] { const char * e = getenv("LLAMA_NO_GDN_BF16_ONCE"); return e && atoi(e) != 0; }();
        const auto plain_bf16_mm = [&](const ggml_tensor * t, const ggml_tensor * w) {
            if (t->op != GGML_OP_MUL_MAT || t->src[0] != w || t->src[1] != cur || w->type != GGML_TYPE_BF16) {
                return false;
            }
            for (int i = 0; i < 4; ++i) {
                if (t->op_params[i] != 0) {
                    return false;
                }
            }
            return true;
        };
        ggml_tensor * beta_mm = beta->src[0]; // beta = sigmoid(reshape(mm))
        while (beta_mm != nullptr && beta_mm->op == GGML_OP_RESHAPE) {
            beta_mm = beta_mm->src[0];
        }
        ggml_tensor * alpha_mm = alpha; // alpha = reshape(mm)
        while (alpha_mm != nullptr && alpha_mm->op == GGML_OP_RESHAPE) {
            alpha_mm = alpha_mm->src[0];
        }
        if (!no_once && n_tokens >= 32 && cur->type == GGML_TYPE_F32 && ggml_is_contiguous(cur) &&
                beta_mm != nullptr && plain_bf16_mm(beta_mm, layer_of(il).ssm_beta) &&
                alpha_mm != nullptr && plain_bf16_mm(alpha_mm, layer_of(il).ssm_alpha)) {
            ggml_tensor * xb = ggml_cast(ctx0, cur, GGML_TYPE_BF16);
            cb(xb, "gdn_in_bf16", il);
            beta_mm->src[1]  = xb;
            alpha_mm->src[1] = xb;
        }
    }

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

    // the channels must match how load_arch_tensors sizes wqkv, not ssm_d_inner
    const int64_t conv_channels    = head_k_dim * num_k_heads * 2 + head_v_dim * num_v_heads;

    ggml_tensor * conv_input = build_conv_state_at(inp, conv_states_all, qkv_mixed,
            conv_kernel_size - 1, conv_channels, il);

    // [GDNGETTER] LLAMA_GDN_STATE_GETTER=1: gather the ubatch states with their own GET_ROWS(cache, s_copy_main)
    // instead of a view of the one combined gather, so that GET_ROWS has the gdn as its only reader and the CUDA
    // #87 plan (gdn reads the cache rows in place) can take it. Same rows, same bytes; default off.
    static const bool gdn_getter = [] { const char * e = getenv("LLAMA_GDN_STATE_GETTER"); return e != nullptr && atoi(e) != 0; }();
    GGML_ASSERT(!(gdn_getter && hydra_n_seqs >= 0) && "HYDRA: LLAMA_GDN_STATE_GETTER is not supported");
    ggml_tensor * state = gdn_getter ?
        build_rs(inp, ssm_states_all, hparams.n_embd_s(), n_seqs,
                 [](ggml_context * ctx, ggml_tensor * states, ggml_tensor * ids) { return ggml_get_rows(ctx, states, ids); }) :
        build_rs(inp, ssm_states_all, hparams.n_embd_s(), n_seqs);
    state = ggml_reshape_4d(ctx0, state, head_v_dim, head_v_dim, num_v_heads, n_seqs);
    cb(state, "state_predelta", il);

    ggml_tensor * conv_output_proper = ggml_ssm_conv(ctx0, conv_input, conv_kernel);
    if (inp->tree_parent != nullptr) {
        ggml_ssm_conv_set_tree_parent(conv_output_proper, inp->tree_parent);
    }
    cb(conv_output_proper, "conv_output_raw", il);

    ggml_tensor * conv_output_silu = ggml_silu(ctx0, conv_output_proper);
    cb(conv_output_silu, "conv_output_silu", il);

    ggml_tensor * conv_qkv_mix = conv_output_silu;

    int64_t nb1_qkv = ggml_row_size(conv_qkv_mix->type, conv_channels);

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

    // repeat to match shapes when head keys != value keys; unneeded with the fused GDN
    if (num_k_heads != num_v_heads && (!cparams.fused_gdn_ar || !cparams.fused_gdn_ch)) {
        GGML_ASSERT(num_v_heads % num_k_heads == 0);
        q_conv = ggml_repeat_4d(ctx0, q_conv, head_k_dim, num_v_heads, n_seq_tokens, n_seqs);
        k_conv = ggml_repeat_4d(ctx0, k_conv, head_k_dim, num_v_heads, n_seq_tokens, n_seqs);
    }

    cb(q_conv, "q_conv_predelta", il);
    cb(k_conv, "k_conv_predelta", il);
    cb(v_conv, "v_conv_predelta", il);

    ggml_tensor * output = build_recurrent_attn(inp, ssm_states_all, q_conv, k_conv, v_conv, gate, beta, state, il);

    ggml_tensor * z_2d = ggml_view_4d(ctx0, z, head_v_dim, num_v_heads, n_seq_tokens, n_seqs,
            ggml_row_size(z->type, head_v_dim), z->nb[1], z->nb[1] * n_seq_tokens, 0);

    // [GATEDNORM] z ahead of the norm, so RMS_NORM, MUL, SIGMOID, MUL are adjacent nodes the CUDA backend runs as one
    // kernel (z used to be computed between the norm and the sigmoid)
    ggml_build_forward_expand(gf, output);
    ggml_build_forward_expand(gf, z_2d);

    // gated normalization, as self.norm(core_attn_out, z) in the reference
    ggml_tensor * attn_out_norm = build_norm_gated(output, layer_of(il).ssm_norm, z_2d, il);

    ggml_tensor * final_output = ggml_reshape_2d(ctx0, attn_out_norm, head_v_dim * num_v_heads, n_seq_tokens * n_seqs);
    cb(final_output, "final_output", il);

    cur = build_lora_mm(layer_of(il).ssm_out, final_output, layer_of(il).ssm_out_s);
    cur = loop_add(cur, loop_lora(LQFN_OUT, final_output)[0]);
    loop_att = {};
    cb(cur, "linear_attn_out", il);

    return cur;
}

ggml_tensor * llama_model_qwen4exp::graph::build_layer_ffn(ggml_tensor * cur, const int il) {
    const auto & fl = lw(il);
    if (fl.ffn_gate_inp == nullptr) {
        cur = build_ffn(cur,
            fl.ffn_up,   NULL, fl.ffn_up_s,
            fl.ffn_gate, NULL, fl.ffn_gate_s,
            fl.ffn_down, NULL, fl.ffn_down_s,
            NULL,
            LLM_FFN_SILU, LLM_FFN_PAR, il);
        cb(cur, "ffn_out", il);
        return cur;
    }

    // fork A3B083 SWP-DRAFTEXP (flag-off screen): LLAMA_MTP_DRAFT_NEXP=k routes the MTP block (il >= n_layer(), run only to
    // draft and to fill the draft cache, never by the target verify) through its top k experts instead of n_expert_used. The
    // target output is unchanged; only draft acceptance and draft time move. Unset/0/invalid/>= n_expert_used = off.
    int64_t n_used = n_expert_used;
    if (il >= (int) hparams.n_layer()) {
        static const int64_t k_draft = [] {
            const char * e = getenv("LLAMA_MTP_DRAFT_NEXP");
            if (!e || !*e) {
                return (int64_t) 0;
            }
            char * end = nullptr;
            const long long v = std::strtoll(e, &end, 10);
            return (end && *end == '\0' && v > 0) ? (int64_t) v : (int64_t) 0;
        }();
        if (k_draft > 0 && k_draft < n_used) {
            static std::atomic_flag noted = ATOMIC_FLAG_INIT;
            if (!noted.test_and_set()) {
                LLAMA_LOG_INFO("%s: SWP-DRAFTEXP: MTP block %d uses %lld of %lld routed experts (LLAMA_MTP_DRAFT_NEXP)\n",
                        __func__, il, (long long) k_draft, (long long) n_used);
            }
            n_used = k_draft;
        }
    }
    // SWP-DRAFTEXP: LLAMA_SPEC_DRAFT_TOPK (cparams.moe_draft_topk, MTP draft context only, logged at context creation) caps
    // it the same way here, so the cache-serve check below sizes for the k that build_moe_ffn routes
    if (cparams.ctx_type == LLAMA_CONTEXT_TYPE_MTP && cparams.moe_draft_topk > 0 && cparams.moe_draft_topk < n_used &&
            n_expert_used < n_expert) {
        n_used = cparams.moe_draft_topk;
    }

    if (fl.has_moe_bucket_split()) {
        const int n_b = fl.bucket_count();
        moe_bucket.n_buckets = n_b;
        for (int b = 0; b < n_b; ++b) {
            moe_bucket.gate[b]    = fl.bucket_gate(b);
            moe_bucket.up[b]      = fl.bucket_up(b);
            moe_bucket.gate_up[b] = fl.bucket_gate_up(b);
            moe_bucket.down[b]    = fl.bucket_down(b);
            moe_bucket.map[b]     = fl.bucket_map(b);
            moe_bucket.map_up[b]  = fl.bucket_map_up(b);
        }
    } else if (fl.ffn_exps_hot_map != nullptr) {
        moe_hot.up       = fl.ffn_up_exps_hot;
        moe_hot.gate     = fl.ffn_gate_exps_hot;
        moe_hot.down     = fl.ffn_down_exps_hot;
        moe_hot.hot_map  = fl.ffn_exps_hot_map;
    }

    // fork (LOOPQFN): router, shared gate and shared up read cur: one stacked LoRA A. The router's delta goes on its
    // logits, built here as build_moe_ffn builds them (F32 accumulation for a BF16 router) and passed in as probs_in
    const auto loop_ffn = loop_lora(LQFN_FFN, cur);
    ggml_tensor * loop_logits = nullptr;
    if (loop_ffn[0]) {
        loop_logits = build_lora_mm(fl.ffn_gate_inp, cur);
        if (hparams.expert_router_f32 || fl.ffn_gate_inp->type == GGML_TYPE_BF16) {
            ggml_prec_set_acc(loop_logits, GGML_PREC_F32);
        }
        loop_logits = loop_add(loop_logits, loop_ffn[0]);
        cb(loop_logits, "ffn_moe_logits", il);
    }

    // fork (LOOPQFN): a pass slot whose batch the MoE cache does not serve gets its own host-expert leaves (same data,
    // strides, buffer and name). The scheduler copies a host weight to the GPU once per graph and keeps that copy until
    // its last use, so shared leaves would hold every core layer's experts on the GPU from pass 0 to pass 1 (+13.7 GB
    // measured for 16 layers) and pass 1 would read the experts pass 0 uploaded; own leaves are copied again and freed
    // per visit. The hot bank and the arena key on the data pointer and still match; the Hadamard table keys on the
    // tensor, so Hadamard-rotated experts are refused with the loop. Cache lookups by tensor (in-card copies, PEERX)
    // miss the new leaves: prompt speed only.
    const auto & qmf = static_cast<const llama_model_qwen4exp &>(model);
    ggml_tensor * exps[4] = { fl.ffn_up_exps, fl.ffn_gate_exps, fl.ffn_down_exps,
                              fl.ffn_gate_up_exps };
    ggml_tensor ** all_exp_slots[4 + 4 * LLAMA_MOE_MAX_BUCKETS];
    all_exp_slots[0] = &exps[0];
    all_exp_slots[1] = &exps[1];
    all_exp_slots[2] = &exps[2];
    all_exp_slots[3] = &exps[3];
    for (int b = 0; b < LLAMA_MOE_MAX_BUCKETS; ++b) {
        all_exp_slots[4 + 4 * b + 0] = &moe_bucket.up[b];
        all_exp_slots[4 + 4 * b + 1] = &moe_bucket.gate[b];
        all_exp_slots[4 + 4 * b + 2] = &moe_bucket.down[b];
        all_exp_slots[4 + 4 * b + 3] = &moe_bucket.gate_up[b];
    }
    // same questions as build_moe_cache_slots except its two supports_op checks (always true on CUDA); if those ever
    // fail, the shared leaves come back and so does the held copy
    bool cache_serves = moe_cache != nullptr;
    for (ggml_tensor ** wp : all_exp_slots) {
        ggml_tensor * w = *wp;
        if (w == nullptr) {
            continue;
        }
        const int32_t cil = moe_cache ? moe_cache->layer_for_experts(w, il) : il;
        cache_serves = cache_serves && moe_cache->get_slot_map(cil, cur->ne[1], n_used, false) &&
                       moe_cache->get_experts(w) != nullptr;
    }
    bool stream_serves = moe_stream && moe_stream->get_map(il) != nullptr &&
        (!loras || loras->empty()) && moe_onechain_bank == nullptr && moe_route_skip == nullptr &&
        !fl.has_moe_bucket_split();
    for (ggml_tensor ** wp : all_exp_slots) {
        ggml_tensor * w = *wp;
        stream_serves = stream_serves && (w == nullptr || moe_stream->get_experts(w, il) != nullptr);
    }
    if (qmf.loop_phys(il) != il && !cache_serves && !stream_serves) {
        for (ggml_tensor ** wp : all_exp_slots) {
            const ggml_tensor * w = *wp;
            if (w != nullptr && model.hadamard_rotations.count(w) != 0) {
                GGML_ABORT("qwen4exp loop: Hadamard-rotated experts are not supported with the looped core");
            }
        }
        for (ggml_tensor ** wp : all_exp_slots) {
            ggml_tensor *& w = *wp;
            if (w == nullptr || w->buffer == nullptr || !ggml_backend_buffer_is_host(w->buffer)) {
                continue;
            }
            ggml_tensor * a = ggml_new_tensor(ctx0, w->type, GGML_MAX_DIMS, w->ne);
            memcpy(a->nb, w->nb, sizeof(a->nb));
            a->data   = w->data;
            a->buffer = w->buffer;
            a->extra  = w->extra;
            ggml_set_name(a, w->name);
            w = a;
        }
    }

    ggml_tensor * moe_out =
        build_moe_ffn(cur,
            fl.ffn_gate_inp,
            exps[0],
            exps[1],
            exps[2],
            nullptr,
            n_expert, n_used,
            LLM_FFN_SILU, true,
            hparams.expert_weights_scale,
            LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX, il,
            loop_logits, exps[3],
            fl.ffn_up_exps_s,
            fl.ffn_gate_exps_s,
            fl.ffn_down_exps_s);
    if (moe_out) {
        cb(moe_out, "ffn_moe_out", il);
    }

    // shared experts, as in the Qwen3Next reference
    if (fl.ffn_up_shexp != nullptr) {
        ggml_tensor * ffn_shexp = nullptr;
        if (loop_ffn[1]) {
            // fork (LOOPQFN): the shared expert with its LoRA deltas on gate, up and down (no clamp: checked at load)
            ggml_tensor * up   = loop_add(build_lora_mm(fl.ffn_up_shexp,   cur, fl.ffn_up_shexp_s),   loop_ffn[2]);
            ggml_tensor * gate = loop_add(build_lora_mm(fl.ffn_gate_shexp, cur, fl.ffn_gate_shexp_s), loop_ffn[1]);
            ggml_tensor * act  = ggml_swiglu_split(ctx0, gate, up);
            ffn_shexp = loop_add(build_lora_mm(fl.ffn_down_shexp, act, fl.ffn_down_shexp_s), loop_lora(LQFN_DOWN, act)[0]);
        } else {
            ffn_shexp =
            build_ffn(cur,
                fl.ffn_up_shexp, NULL, fl.ffn_up_shexp_s,
                fl.ffn_gate_shexp, NULL, fl.ffn_gate_shexp_s,
                fl.ffn_down_shexp, NULL, fl.ffn_down_shexp_s,
                NULL,
                LLM_FFN_SILU, LLM_FFN_PAR, il);
        }
        cb(ffn_shexp, "ffn_shexp", il);

        // shared expert has its own sigmoided gate (ffn_gate_inp_shexp, one value per token)
        ggml_tensor * shared_gate = build_lora_mm(fl.ffn_gate_inp_shexp, cur);
        cb(shared_gate, "shared_expert_gate", il);

        shared_gate = ggml_sigmoid(ctx0, shared_gate);
        cb(shared_gate, "shared_expert_gate_sigmoid", il);

        ffn_shexp = ggml_mul(ctx0, ffn_shexp, shared_gate);
        cb(ffn_shexp, "ffn_shexp_gated", il);

        cur = moe_out ? ggml_add(ctx0, moe_out, ffn_shexp) : ffn_shexp;
        cb(cur, "ffn_out", il);
    } else {
        cur = moe_out ? moe_out : ggml_scale(ctx0, cur, 0.0f);
    }

    return cur;
}

// PLE n-gram hash embedding: each token gathers ple_n_heads rows of a shared table.
//   mixed_n = (t[p]*m[0]) ^ ... ^ (t[p-n+1]*m[n-1]);  row = mixed_n % vocab[h] + offset[h]
// The hash runs host-side because ggml has no int64 and no xor. EOS resets the window.

class llm_graph_input_qwen4exp_ple : public llm_graph_input_i {
public:
    llm_graph_input_qwen4exp_ple(const llama_model & model,
                        const llama_kv_cache_context * mctx) : model(model), mctx(mctx) {}
    virtual ~llm_graph_input_qwen4exp_ple() = default;

    void set_input(const llama_ubatch * ubatch) override;

    bool can_reuse(const llm_graph_params & params) override {
        mctx = static_cast<const llama_memory_hybrid_idx_context *>(params.mctx)->get_attn();
        const int64_t n = (int64_t) model.hparams.ple_n_heads * params.ubatch.n_tokens;
        const bool want_emb_in = pf && pf->is_running() && pf->decode_enabled() && !model.ple_cache &&
                !(model.ple_warm && model.ple_warm->is_complete()) &&
                (uint32_t) params.ubatch.n_tokens >= pf->decode_min();
        if (raw) {
            if (raw_packed) {
                return !want_emb_in && raw->ne[1] == (int64_t) params.ubatch.n_tokens;
            }
            return !want_emb_in && raw->ne[1] == n;
        }
        return emb_in ? (want_emb_in && emb_in->ne[1] == n) : (!want_emb_in && rows->ne[0] == n);
    }

    bool sync_before_set_inputs() const override {
        const bool raw_on_gpu = raw && raw->buffer && !ggml_backend_buffer_is_host(raw->buffer);
        const bool ids_on_gpu = raw_ids && raw_ids->buffer && !ggml_backend_buffer_is_host(raw_ids->buffer);
        if (pf_upload != nullptr && gpu_be != nullptr && raw_on_gpu && ids_on_gpu && !emb_in) {
            return false; // stream-ordered async H2D via pf_upload
        }
        return raw_on_gpu || ids_on_gpu ||
               (emb_in && emb_in->buffer && !ggml_backend_buffer_is_host(emb_in->buffer));
    }

    // fork LLAMA_PLE_RAW_ROWS / LLAMA_Q4S_WIN: the gathered rows in the table's own type
    // ([row elements, ple_n_heads * n_tokens] unpacked, or [row elements * ple_n_heads, n_tokens] packed when raw_packed),
    // and the I32 row order 0..n-1 the device get_rows reads them by; when set, rows is null
    ggml_tensor * raw = nullptr;
    ggml_tensor * raw_ids = nullptr;
    bool raw_packed = false;
    llama_pinned_upload_ring * pf_upload = nullptr;
    ggml_backend_t gpu_be = nullptr;
    std::vector<uint8_t> raw_buf;
    std::vector<int32_t> raw_iota;

    ggml_tensor * rows = nullptr;   // I32 [ple_n_heads * n_tokens]
    ggml_tensor * emb_in = nullptr; // fork LLAMA_PLE_DECODE: F32 [row elements, ple_n_heads * n_tokens], replaces rows

    const llama_model & model;

    // the predecessor tokens live in the attention KV cells (ext.tok)
    const llama_kv_cache_context * mctx;

    // [PLEPF] the context's page prefetch, null when off
    llama_ple_prefetch * pf = nullptr;

    // scratch, reused across set_input() calls
    std::vector<llama_token> prev;
    std::vector<int32_t>     idx_buf;
    std::vector<int64_t>     ctx_buf;
};

void llm_graph_input_qwen4exp_ple::set_input(const llama_ubatch * ubatch) {
    const auto & hparams = model.hparams;

    // an image arrives as an embd batch, so ubatch->token is null, but every position still needs a row for ggml_get_rows
    // stand in the image token id that the reference hashes, or EOS if the file has no such key
    // gemma3n and gemma4 do the same with a hardcoded row 0 of per_layer_token_embd.
    const llama_token img_tok = hparams.ple_image_token_id != 0
        ? (llama_token) hparams.ple_image_token_id
        : (llama_token) hparams.ple_eos_token_id;
    auto tok_of = [&](int64_t k) -> llama_token {
        const bool is_embd = !ubatch->token || (ubatch->is_mixed() && ubatch->type[k]);
        return is_embd ? img_tok : ubatch->token[k];
    };

    const int64_t n_tokens = ubatch->n_tokens;
    const int64_t n_gram   = hparams.ple_ngram_size;
    const int64_t n_heads  = hparams.ple_n_heads;
    const int64_t per_gram = hparams.ple_heads_per_ngram;
    const int64_t eos      = hparams.ple_eos_token_id;
    const int64_t n_prev   = n_gram - 1;

    GGML_ASSERT(n_prev * per_gram == n_heads);

    idx_buf.resize((size_t) (n_heads * n_tokens));
    auto & idx = idx_buf;

    GGML_ASSERT(mctx != nullptr);

    for (int64_t i = 0; i < n_tokens; ++i) {
        // the preceding tokens would be ambiguous, see get_prev_tokens()
        GGML_ASSERT(ubatch->n_seq_id[i] == 1 && "PLE n-gram embeddings do not support tokens shared by multiple sequences");
    }

    // predecessors come from the KV cells (ext.tok); apply_ubatch() already stored this ubatch, so its own tokens count too
    mctx->get_prev_tokens(*ubatch, n_prev, prev);

    // fork: reuse each unsigned hash prefix; keep the original path until exact-row gates pass.
    static const bool hash_prefix = [] {
        const char * v = getenv("LLAMA_PLE_HASH_PREFIX");
        return v && atoi(v) != 0;
    }();
    if (!hash_prefix) {
        ctx_buf.resize((size_t) n_gram);
    }
    for (int64_t i = 0; i < n_tokens; ++i) {
        if (hash_prefix) {
            llama_ple_hash_rows(hparams, tok_of(i), prev.data() + i*n_prev, idx.data() + i*n_heads);
            continue;
        }
        // an EOS in the window resets everything at or before it
        // a missing predecessor (before the sequence start, or no cached cell) reads as EOS
        // the EOS of the token itself does not cut its own context, as in the reference
        auto & ctx = ctx_buf;
        ctx[0] = tok_of(i);
        bool cut = false;
        for (int64_t s = 1; s < n_gram; ++s) {
            // predecessor s positions back; prev[] is oldest-first, missing entries are LLAMA_TOKEN_NULL
            const llama_token t = cut ? LLAMA_TOKEN_NULL : prev[i*n_prev + (n_prev - s)];
            cut = cut || t < 0 || t == eos;
            ctx[s] = cut ? eos : t;
        }

        for (int64_t n = 2; n <= n_gram; ++n) {
            uint64_t mixed = (uint64_t) ctx[0] * hparams.ple_layer_multipliers[0];
            for (int64_t j = 1; j < n; ++j) {
                mixed ^= (uint64_t) ctx[j] * hparams.ple_layer_multipliers[j];
            }
            const int64_t base = (n - 2) * per_gram;
            for (int64_t g = 0; g < per_gram; ++g) {
                const int64_t h_i = base + g;
                idx[i * n_heads + h_i] =
                    (int32_t) (mixed % hparams.ple_head_vocab_sizes[h_i] + hparams.ple_head_offsets[h_i]);
            }
        }
    }

    if (model.ple_cache && !model.ple_cache->remap(idx.data(), idx.size())) {
        GGML_ABORT("PLE startup profile is incomplete; stopping before the gather");
    }

    {
        ggml_tensor * ple = model.per_layer_tok_embd;

        // [RTPORT] LLAMA_PLE_PREFETCH_MIN_ROWS=N (default 0 = always): skip the page prefetch for calls gathering fewer
        // than N rows. A check or guess batch gathers 16 rows per token, one madvise(MADV_WILLNEED) system call each
        // (~250 us per 5-token check on resident pages, card idle meanwhile). The prefetch is only advice to the
        // kernel: the gather reads the same bytes either way.
        static const size_t min_rows = [] {
            const char * v = getenv("LLAMA_PLE_PREFETCH_MIN_ROWS");
            if (v != nullptr) {
                return (size_t) std::max(0, atoi(v));
            }
            auto env_on = [](const char * e) {
                return e != nullptr && e[0] != '\0' && std::strcmp(e, "0") != 0 &&
                       std::strcmp(e, "off") != 0 && std::strcmp(e, "OFF") != 0 &&
                       std::strcmp(e, "false") != 0 && std::strcmp(e, "FALSE") != 0 &&
                       std::strcmp(e, "no") != 0 && std::strcmp(e, "NO") != 0;
            };
            const char * q4p_mu = getenv("GGML_CUDA_Q4P_MU");
            const bool mu_on = (q4p_mu && q4p_mu[0]) ? env_on(q4p_mu) : env_on(getenv("LLAMA_Q4P_MU"));
            if (mu_on || llama_q4s_win_enabled()) {
                return (size_t) 512;
            }
            const char * q4p_round = getenv("GGML_CUDA_Q4P_ROUND");
            return (q4p_round != nullptr && atoi(q4p_round) != 0) ? (size_t) 256 : (size_t) 0;
        }();
        const bool warm_complete = model.ple_warm && model.ple_warm->is_complete();
        const bool prefetch = !warm_complete && model.can_prefetch.count(ple) && idx.size() >= min_rows;
        // [PLEPF] keep consume() active whenever pf is currently running (even if background warm-up
        // completes mid-call) so coord/readers never freeze waiting for allowed_chunks.
        const bool covered = pf && pf->consume((uint32_t) n_tokens, idx.data(), idx.size());
        if (prefetch && !covered) {
            llama_prefetch_rows(ple, idx.data(), idx.size(), model.ram_fit_enabled() ? &model.prefetch_remaining : nullptr);
        }
    }

    if (emb_in) {
        pf->gather((uint32_t) n_tokens, idx.data(), idx.size(), emb_in);
        return;
    }

    if (raw) {
        // copy each row's bytes as stored (no dequantization); the card expands them with get_rows, the same values
        ggml_tensor * table = model.per_layer_tok_embd;
        const size_t    rb  = ggml_row_size(table->type, table->ne[0]);
        const size_t    nr  = idx.size();
        if (raw_packed) {
            GGML_ASSERT(raw->ne[0] == table->ne[0] * n_heads && raw->ne[1] == n_tokens &&
                    raw->nb[1] == (size_t) n_heads * rb);
        } else {
            GGML_ASSERT(rb == raw->nb[1] && (int64_t) nr == raw->ne[1]);
        }
        const size_t n_ids = raw_packed ? (size_t) n_tokens : nr;
        const size_t raw_bytes = nr * rb;
        const size_t ids_bytes = n_ids * sizeof(int32_t);
        const bool raw_on_gpu = raw->buffer && !ggml_backend_buffer_is_host(raw->buffer);
        const bool ids_on_gpu = raw_ids->buffer && !ggml_backend_buffer_is_host(raw_ids->buffer);
        if (pf_upload != nullptr && gpu_be != nullptr && raw_on_gpu && ids_on_gpu) {
            const size_t ids_off = (raw_bytes + 255) & ~size_t(255);
            uint8_t * stage = nullptr;
            const int slot = pf_upload->acquire(gpu_be, ids_off + ids_bytes, stage);
            if (slot >= 0) {
                llama_ple_copy_rows(model.ple_warm.get(), table, idx.data(), nr, stage);
                int32_t * stage_ids = (int32_t *) (stage + ids_off);
                for (size_t i = 0; i < n_ids; ++i) {
                    stage_ids[i] = (int32_t) i;
                }
                pf_upload->commit_async2(slot, gpu_be, raw, raw_bytes, raw_ids, ids_off, ids_bytes);
                return;
            }
            // Pinned staging fallback: sync compute stream before cudaStreamPerThread set_tensor.
            ggml_backend_synchronize(gpu_be);
        }
        uint8_t * dst = nullptr;
        const bool direct = !raw_on_gpu;
        if (direct) {
            dst = (uint8_t *) raw->data;
        } else {
            raw_buf.resize(raw_bytes);
            dst = raw_buf.data();
        }
        llama_ple_copy_rows(model.ple_warm.get(), table, idx.data(), nr, dst);
        if (!direct) {
            ggml_backend_tensor_set(raw, raw_buf.data(), 0, raw_bytes);
        }
        if (!ids_on_gpu) {
            int32_t * dst_ids = (int32_t *) raw_ids->data;
            for (size_t i = 0; i < n_ids; ++i) {
                dst_ids[i] = (int32_t) i;
            }
        } else {
            if (raw_iota.size() != n_ids) {
                raw_iota.resize(n_ids);
                for (size_t i = 0; i < n_ids; ++i) {
                    raw_iota[i] = (int32_t) i;
                }
            }
            ggml_backend_tensor_set(raw_ids, raw_iota.data(), 0, ids_bytes);
        }
        return;
    }

    ggml_backend_tensor_set(rows, idx.data(), 0, idx.size()*ggml_element_size(rows));
}

// Read a conv history out of its own recurrent row and write the new tail back.
// The shared build_conv_state cannot do this: qwen4exp has two such rows per layer.
ggml_tensor * llama_model_qwen4exp::graph::build_conv_state_at(
        llm_graph_input_rs * inp,
        ggml_tensor *        conv_states_all,
        ggml_tensor *        x,
        int64_t              state_cols,
        int64_t              channels,
        int                  il,
        bool                 chan_major) {
    const auto * mctx_cur = inp->mctx;

    const auto kv_head = inp->head_eff(); // [HYDRA] moved by the sequences before a data-parallel pass

    const int64_t n_seqs    = n_seqs_eff();
    const int64_t row_total = conv_states_all->ne[0];

    // the row is exactly this convolution's state, so the gather is reused as a whole
    GGML_ASSERT(state_cols * channels == row_total);

    auto it = rs_rows.find(conv_states_all);
    const bool first_use = it == rs_rows.end();
    std::vector<ggml_tensor *> older;
    if (first_use) {
        // the older rollback slots, read before build_rs writes the extra and the cleared cells: one of those can be the
        // cell a seq of this ubatch comes from. plane0 follows build_conv_state (the pending replay in replay mode,
        // s_copy_shift carries rs_idx otherwise)
        snapshot_shift_gather(ctx0, gf, inp, conv_states_all, row_total, mctx_cur->get_replay_len(), mctx_cur->get_size(), older);

        // replay mode keeps rs_idx at 0 and records the pending rollback as replay_len, so the history
        // group is picked here, as build_conv_state does: group 0 would still hold the rejected draft tokens.
        ggml_tensor * conv_src = conv_states_all;
        const uint32_t conv_rollback = inp->s_copy_conv != nullptr ? 0 : mctx_cur->get_replay_len(); // else s_copy_conv carries it
        if (conv_rollback > 0) {
            const uint32_t n_cells = mctx_cur->get_size();
            GGML_ASSERT((uint32_t) conv_states_all->ne[1] >= (conv_rollback + 1) * n_cells);
            conv_src = ggml_view_2d(ctx0, conv_states_all, row_total, n_cells, conv_states_all->nb[1],
                    (size_t) conv_rollback * n_cells * conv_states_all->nb[1]);
        }
        it = rs_rows.emplace(conv_states_all, build_rs_conv(inp, conv_src, row_total, n_seqs)).first;
    }
    ggml_tensor * rows = it->second;

    ggml_tensor * state = ggml_reshape_3d(ctx0, rows, state_cols, channels, n_seqs);
    cb(state, "conv_state_at", il);

    // chan_major: x is [channels, T, n_seqs] and the result stays channel-major ([channels, state_cols + T, n_seqs]),
    // so only the small history is transposed instead of every new column; the cache rows keep their layout
    ggml_tensor * conv_input = chan_major
        ? ggml_concat(ctx0, ggml_cont(ctx0, ggml_permute(ctx0, state, 1, 0, 2, 3)), x, 1)
        : ggml_concat(ctx0, state, ggml_transpose(ctx0, x), 0);

    // LLAMA_Q4S_TREE stage 1: stage [state_cols + n_seq_tokens, channels] for llama_tree1seq_commit()
    // without touching committed r_l[il] or p_l[il].
    if (inp->tree_parent != nullptr) {
        GGML_ASSERT(n_seqs == 1 && !chan_major);
        ggml_tensor * stage_dst = (conv_states_all == mctx_cur->get_p_l(il))
            ? mctx_cur->get_p_tree_l(il)
            : mctx_cur->get_r_tree_l(il);
        GGML_ASSERT(stage_dst != nullptr);
        GGML_ASSERT(stage_dst->ne[0] >= conv_input->ne[0] && stage_dst->ne[1] == channels);
        ggml_tensor * r_src = ggml_reshape_2d(ctx0, conv_input, conv_input->ne[0], channels);
        ggml_tensor * r_dst = ggml_view_2d(ctx0, stage_dst, conv_input->ne[0], channels, stage_dst->nb[1], 0);
        ggml_build_forward_expand(gf, ggml_cpy(ctx0, r_src, r_dst));
        return conv_input;
    }

    // [TAG_RECURRENT_ROLLBACK_SPLITS] keep the last state_cols columns once per rollback slot,
    // slot s ending s tokens earlier so a rollback of s tokens reads a history that never saw them
    const size_t row_size = ggml_row_size(conv_states_all->type, row_total);
    const uint32_t mem_size = mctx_cur->get_size();

    const int64_t n_slots   = (int64_t) cparams.n_rs_seq + 1;
    const int64_t n_written = std::min<int64_t>(ubatch.n_seq_tokens, n_slots);

    // only this ubatch's windows are written (slot < min(n, K)); the older slots move back by n
    // ([TAG_RECURRENT_ROLLBACK_SHIFT], no-op for n >= K). Writing every slot with the window clamped to
    // the pre-ubatch one filled the slots past n with it while rs_valid counted them as older history.
    // The shift runs once per state tensor and graph, on the call that also builds its rows (rs_rows):
    // a second shift of the same tensor would move the history back twice.

    for (int64_t slot = 0; slot < n_written; ++slot) {
        const int64_t s_idx = conv_input->ne[chan_major ? 1 : 0] - state_cols - slot; // = n_seq_tokens - slot >= 1

        ggml_tensor * tail = chan_major
            ? ggml_permute(ctx0, ggml_view_3d(ctx0, conv_input,
                    channels, state_cols, n_seqs,
                    conv_input->nb[1], conv_input->nb[2],
                    s_idx * conv_input->nb[1]), 1, 0, 2, 3)
            : ggml_view_3d(ctx0, conv_input,
                state_cols, channels, n_seqs,
                conv_input->nb[1], conv_input->nb[2],
                ggml_row_size(conv_input->type, s_idx));

        ggml_tensor * dst = ggml_view_2d(ctx0, conv_states_all,
                state_cols * channels, n_seqs,
                conv_states_all->nb[1],
                (slot * mem_size + kv_head) * row_size);

        // [CONVNOCONT] LLAMA_CONV_NOCONT=1 copies the strided window straight into the cache row (the copy
        // takes any source strides, so the bytes are the same) instead of making it contiguous first. That is
        // one launch less per slot, and it is the CPY(VIEW(concat)) form the CUDA conv ring fusion
        // (ggml_cuda_conv_ring_match_at) recognizes, so the concat and every window copy fold into the
        // ssm_conv launch. Default on (byte-identical tokens, 100K verify -1.2/-1.4 ms at w3/w4); LLAMA_CONV_NOCONT=0 turns it off.
        static const bool no_cont = [] {
            const char * e = getenv("LLAMA_CONV_NOCONT");
            return e == nullptr || atoi(e) != 0;
        }();
        ggml_build_forward_expand(gf, ggml_cpy(ctx0, no_cont ? tail : ggml_cont(ctx0, tail), dst));
    }

    snapshot_shift_write(ctx0, gf, inp, conv_states_all, row_total, ubatch.n_seq_tokens, kv_head, mem_size, older);

    return conv_input;
}

// LLAMA_PLE_RAW_ROWS=1: only a quantized table read in place from host memory (mmap), without the PLE row cache
static bool ple_raw_rows_ok(const ggml_tensor * table) {
    static const bool on = [] {
        const char * e = getenv("LLAMA_PLE_RAW_ROWS");
        return e != nullptr && atoi(e) != 0;
    }();
    return on && table && table->data && table->buffer && ggml_backend_buffer_is_host(table->buffer) &&
           ggml_is_quantized(table->type) && ggml_is_contiguous(table);
}

ggml_tensor * llama_model_qwen4exp::graph::build_inp_ple(
        const llama_memory_hybrid_idx_context * mctx_hyb) {
    const int64_t n_heads = hparams.ple_n_heads;

    // the attention cells see every ubatch regardless of the layer types
    auto ple_inp = std::make_unique<llm_graph_input_qwen4exp_ple>(model, mctx_hyb->get_attn());
    ple_inp->pf = ple_pf;

    ggml_tensor * table = model.ple_cache ? model.ple_cache->tensor : model.per_layer_tok_embd;
    ggml_tensor * emb = nullptr;
    // fork LLAMA_PLE_DECODE=1: prompt ubatches take rows the context decoded ahead on the host (same values)
    const ggml_backend_dev_t dev0 = llama_model_dev_layer(&model, 0);
    const bool dev0_is_gpu = dev0 && ggml_backend_dev_type(dev0) != GGML_BACKEND_DEVICE_TYPE_CPU;
    static const bool ple_win_pack_env = [] {
        const char * e = getenv("LLAMA_PLE_WIN_PACKED");
        return e == nullptr || atoi(e) != 0;
    }();
    const bool pf_ple_packed_eligible = llama_pf_packed_inputs_enabled() && n_tokens >= 64 &&
            dev0_is_gpu && model.split_mode() != LLAMA_SPLIT_MODE_TENSOR;
    const bool ple_pack_eligible = (llama_q4s_win_enabled() && n_tokens <= 16) ||
            (ple_win_pack_env && n_tokens <= 32 && dev0_is_gpu && model.split_mode() != LLAMA_SPLIT_MODE_TENSOR) ||
            pf_ple_packed_eligible;
    const bool win_ple_packed = cparams.ctx_type == LLAMA_CONTEXT_TYPE_DEFAULT &&
            !model.ple_cache &&
            n_tokens >= 1 && ple_pack_eligible &&
            table && table->ne[0] == hparams.ple_head_dim &&
            q4s_win_raw_get_rows_ok(table, table->ne[0] * n_heads) &&
            ggml_row_size(table->type, table->ne[0] * n_heads) == (size_t) n_heads * ggml_row_size(table->type, table->ne[0]);
    const bool warm_complete = model.ple_warm && model.ple_warm->is_complete();
    if (ple_pf && ple_pf->is_running() && ple_pf->decode_enabled() && !model.ple_cache && !warm_complete &&
            (uint32_t) n_tokens >= ple_pf->decode_min()) {
        ple_inp->emb_in = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, table->ne[0], n_heads * n_tokens);
        ggml_set_input(ple_inp->emb_in);
        emb = ple_inp->emb_in;
        res->add_input(std::move(ple_inp));
    } else if (win_ple_packed) {
        // [Q4S-WIN / PF-WAVE1] Pack the n_heads raw quantized PLE rows of each token into one [ple_head_dim * n_heads, n_tokens]
        // tensor so ne[0] is a multiple of QK_K (256) for IQ4_NL/MXFP4 and CUDA get_rows executes in split 0 (0 CPU splits).
        ggml_backend_t gpu_be = pf_ple_packed_eligible ? q4_find_backend_for_dev(sched, dev0) : nullptr;
        ple_inp->raw = ggml_new_tensor_2d(ctx0, table->type, table->ne[0] * n_heads, n_tokens);
        ggml_set_input(ple_inp->raw);
        ple_inp->raw_ids = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tokens);
        ggml_set_input(ple_inp->raw_ids);
        ple_inp->raw_packed = true;
        if (gpu_be != nullptr) {
            ple_inp->pf_upload = pf_upload;
            ple_inp->gpu_be = gpu_be;
            ggml_backend_sched_set_tensor_backend(sched, ple_inp->raw, gpu_be);
            ggml_backend_sched_set_tensor_backend(sched, ple_inp->raw_ids, gpu_be);
        }
        ggml_tensor * raw = ple_inp->raw;
        ggml_tensor * ids = ple_inp->raw_ids;
        res->add_input(std::move(ple_inp));
        emb = ggml_get_rows(ctx0, raw, ids);
        if (gpu_be != nullptr) {
            ggml_backend_sched_set_tensor_backend(sched, emb, gpu_be);
        }
    } else if (!model.ple_cache && ple_raw_rows_ok(table)) {
        // fork LLAMA_PLE_RAW_ROWS=1 (opt-in): the host copies the rows as stored and the device expands them, so the
        // upload is the table's row size (90 B for the 160-wide IQ4_NL table) instead of 640 B of F32 per row, and
        // the CPU does no dequantization. Same dequantization formula on the device, so the same values.
        ple_inp->raw = ggml_new_tensor_2d(ctx0, table->type, table->ne[0], n_heads * n_tokens);
        ggml_set_input(ple_inp->raw);
        ple_inp->raw_ids = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_heads * n_tokens);
        ggml_set_input(ple_inp->raw_ids);
        ggml_tensor * raw = ple_inp->raw;
        ggml_tensor * ids = ple_inp->raw_ids;
        res->add_input(std::move(ple_inp));
        emb = ggml_get_rows(ctx0, raw, ids);
    } else {
        ple_inp->rows = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_heads * n_tokens);
        ggml_set_input(ple_inp->rows);
        ggml_tensor * rows = ple_inp->rows;
        res->add_input(std::move(ple_inp));

        // gather then flatten the heads: get_rows lays the head dimension out slowest, as the reference does
        emb = ggml_get_rows(ctx0, table, rows);
    }
    emb = ggml_reshape_2d(ctx0, emb, hparams.ple_head_dim * n_heads, n_tokens);
    if (model.per_layer_tok_embd_b) {
        // row (token, head) lands at h * ple_head_dim + d of the flattened column, the bias tensor's own layout
        emb = ggml_add(ctx0, emb, ggml_reshape_2d(ctx0, model.per_layer_tok_embd_b, hparams.ple_head_dim * n_heads, 1));
    }
    if (model.per_layer_tok_embd_s) {
        emb = ggml_scale(ctx0, emb, model.per_layer_tok_embd_scale);
    }
    cb(emb, "ple_embd", -1);

    return emb;
}

ggml_tensor * llama_model_qwen4exp::graph::build_ple(
        llm_graph_input_rs * inp,
        ggml_tensor *        emb,
        ggml_tensor *        hidden,
        int                  il) {
    const int64_t hc      = hparams.dsv4_hc_mult;
    const int64_t hc_dim  = hc * n_embd;

    ggml_tensor * key   = build_lora_mm(layer_of(il).ple_key,   emb);
    ggml_tensor * value = build_lora_mm(layer_of(il).ple_value, emb);

    // both norms group over one hc stream, with a [n_embd, hc] weight
    auto grouped_norm = [&](ggml_tensor * x, ggml_tensor * w) {
        ggml_tensor * t = ggml_reshape_3d(ctx0, x, n_embd, hc, n_tokens);
        return ggml_mul(ctx0, ggml_rms_norm(ctx0, t, hparams.f_norm_rms_eps), w);
    };

    key = grouped_norm(key, layer_of(il).ple_norm_key);
    ggml_tensor * query = grouped_norm(hidden, layer_of(il).ple_norm_query);

    // per-stream dot product, then a signed square root before the sigmoid
    ggml_tensor * s = ggml_sum_rows(ctx0, ggml_mul(ctx0, key, query));
    s = ggml_scale(ctx0, s, 1.0f / sqrtf((float) n_embd));

    ggml_tensor * mag  = ggml_sqrt(ctx0, ggml_clamp(ctx0, ggml_abs(ctx0, s), 1e-6f, INFINITY));
    ggml_tensor * gate = ggml_sigmoid(ctx0, ggml_mul(ctx0, ggml_sgn(ctx0, s), mag));
    cb(gate, "ple_gate", il);

    // [n_embd, 1, T] value broadcast across the hc streams, scaled by the gate
    // LLAMA_PLE_GATE_BCAST=1 (opt-in): read the value through a stride-0 view over the hc axis instead of
    // materializing the [n_embd, hc, T] repeat (~0.5 GB written and read back per 12,288-token ubatch). The mul
    // sees the same value for every stream, so the same products and the same bits.
    static const bool gate_bcast = [] {
        const char * e = getenv("LLAMA_PLE_GATE_BCAST");
        return e != nullptr && atoi(e) != 0;
    }();
    ggml_tensor * v3 = nullptr;
    if (gate_bcast && ggml_is_contiguous(value)) {
        // created at [n_embd, 1, T] (the view size check needs the extent to fit), then the hc axis is widened with
        // stride 0; ggml_nbytes of the result still equals the value's
        v3 = ggml_view_4d(ctx0, value, n_embd, 1, n_tokens, 1, value->nb[1], value->nb[1], value->nb[1] * n_tokens, 0);
        v3->ne[1] = hc;
        v3->nb[1] = 0;
    } else {
        v3 = ggml_repeat_4d(ctx0, ggml_reshape_3d(ctx0, value, n_embd, 1, n_tokens), n_embd, hc, n_tokens, 1);
    }

    ggml_tensor * gated = ggml_mul(ctx0, v3, gate);
    cb(gated, "ple_gated_value", il);

    ggml_tensor * normalized = grouped_norm(
            ggml_reshape_2d(ctx0, gated, hc_dim, n_tokens),
            layer_of(il).ple_norm_conv);
    normalized = ggml_reshape_2d(ctx0, normalized, hc_dim, n_tokens);

    // depthwise causal conv, dilated by the n-gram size, as a sum of shifted copies
    // ggml_conv_1d_dw is documented as unreliable:
    //   out[c, t] = sum_k w[k, c] * x[c, t - (K-1-k)*dilation]
    // The history of the earlier ubatches is prepended, so a chunked prefill matches a single-shot one.
    const int64_t kern = hparams.ple_conv_kernel;
    const int64_t dil  = hparams.ple_ngram_size;
    const int64_t hist = (kern - 1) * dil;

    // the conv history is per sequence, so the input carries the sequence axis too
    const int64_t n_seqs       = n_seqs_eff(); // [HYDRA] the sequences of the data-parallel pass
    const int64_t n_seq_tokens = ubatch.n_seq_tokens;

    // LLAMA_PLE_CONV_CM=1 (opt-in): keep the padded input channel-major, [hc_dim, hist + n_seq_tokens, n_seqs], so
    // each tap is a plain column-offset view instead of a transposed copy of the whole ubatch (4 per ubatch, the
    // first ~13 ms at 12,288 tokens). Same products in the same order, so the same bits.
    static const bool conv_cm = [] {
        const char * e = getenv("LLAMA_PLE_CONV_CM");
        return e != nullptr && atoi(e) != 0;
    }();

    // LLAMA_PLE_CONV_SSM=1 (opt-in, overrides LLAMA_PLE_CONV_CM): the dilated conv is one ssm_conv over the
    // token-major padded input with a (kern-1)*dil+1 wide kernel that is zero between the taps (tap k sits at
    // column k*dil), so the 4 shifted transposed copies, 4 muls, 3 adds and the final cont become one launch
    // (CUDA fuses the silu). Same taps; the sum gains exact zero terms and may use FMA, so valid-math, not same bits.
    static const bool conv_ssm = [] {
        const char * e = getenv("LLAMA_PLE_CONV_SSM");
        return e != nullptr && atoi(e) != 0;
    }();

    // LLAMA_Q4S_TREE stage 1: parent-indexed dilated PLE conv on 1-sequence tree verify ubatches
    if (inp->tree_parent != nullptr) {
        ggml_tensor * padded = build_conv_state_at(inp, inp->mctx->get_p_l(il),
                ggml_reshape_3d(ctx0, normalized, hc_dim, n_seq_tokens, n_seqs),
                hist, hc_dim, il, /*chan_major=*/ false);
        ggml_tensor * w = layer_of(il).ple_conv1d; // [kern, hc_dim]
        w = w->type == GGML_TYPE_F32 ? w : ggml_cast(ctx0, w, GGML_TYPE_F32);
        ggml_tensor * conv_raw = ggml_ssm_conv_tree_dilated(ctx0, padded, w, inp->tree_parent, (int32_t) dil);
        ggml_tensor * conv_out = ggml_silu(ctx0, conv_raw); // [hc_dim, n_seq_tokens, n_seqs]
        conv_out = ggml_reshape_3d(ctx0, conv_out, n_embd, hc, n_tokens);
        cb(conv_out, "ple_conv_out", il);

        return ggml_add(ctx0, hidden, ggml_add(ctx0, gated, conv_out));
    }

    // default: [hist + n_seq_tokens, hc_dim, n_seqs], tokens on ne[0]
    ggml_tensor * padded = build_conv_state_at(inp, inp->mctx->get_p_l(il),
            ggml_reshape_3d(ctx0, normalized, hc_dim, n_seq_tokens, n_seqs),
            hist, hc_dim, il, conv_cm && !conv_ssm);

    if (conv_ssm) {
        ggml_tensor * w = layer_of(il).ple_conv1d;  // [kern, hc_dim]
        w = w->type == GGML_TYPE_F32 ? w : ggml_cast(ctx0, w, GGML_TYPE_F32);
        // dil-1 zero columns between taps: 0 * w keeps the shape and is exactly zero for finite weights
        ggml_tensor * gap = dil > 1
            ? ggml_scale(ctx0, ggml_cont(ctx0, ggml_view_2d(ctx0, w, dil - 1, hc_dim, w->nb[1], 0)), 0.0f)
            : nullptr;
        ggml_tensor * wide = nullptr;
        for (int64_t k = 0; k < kern; ++k) {
            ggml_tensor * col = ggml_view_2d(ctx0, w, 1, hc_dim, w->nb[1], k * w->nb[0]);
            wide = wide ? ggml_concat(ctx0, gap ? ggml_concat(ctx0, wide, gap, 0) : wide, col, 0) : col;
        }
        wide = ggml_cont(ctx0, wide);  // [hist + 1, hc_dim]
        GGML_ASSERT(wide->ne[0] == hist + 1);

        ggml_tensor * conv_out = ggml_silu(ctx0, ggml_ssm_conv(ctx0, padded, wide));  // [hc_dim, n_seq_tokens, n_seqs]
        conv_out = ggml_reshape_3d(ctx0, conv_out, n_embd, hc, n_tokens);
        cb(conv_out, "ple_conv_out", il);

        return ggml_add(ctx0, hidden, ggml_add(ctx0, gated, conv_out));
    }

    ggml_tensor * conv_out = nullptr;
    for (int64_t k = 0; k < kern; ++k) {
        // tap k reads (kern-1-k)*dilation positions back
        const int64_t start = hist - (kern - 1 - k) * dil;

        ggml_tensor * shifted = conv_cm
            ? ggml_view_3d(ctx0, padded, hc_dim, n_seq_tokens, n_seqs,
                    padded->nb[1], padded->nb[2], start * padded->nb[1])
            : ggml_cont(ctx0,
                ggml_transpose(ctx0,
                        ggml_view_3d(ctx0, padded, n_seq_tokens, hc_dim, n_seqs,
                                padded->nb[1], padded->nb[2],
                                ggml_row_size(padded->type, start))));

        // column k of the [kern, hc_dim] kernel is one weight per channel
        ggml_tensor * wk = ggml_cont(ctx0,
                ggml_view_2d(ctx0, layer_of(il).ple_conv1d, 1, hc_dim,
                        layer_of(il).ple_conv1d->nb[1],
                        k * layer_of(il).ple_conv1d->nb[0]));
        // this kernel keeps the file type, so cast it before it multiplies an f32 activation
        wk = ggml_reshape_1d(ctx0, wk, hc_dim);
        if (wk->type != GGML_TYPE_F32) {
            wk = ggml_cast(ctx0, wk, GGML_TYPE_F32);
        }

        ggml_tensor * term = ggml_mul(ctx0, shifted, wk);
        conv_out = conv_out ? ggml_add(ctx0, conv_out, term) : term;
    }

    conv_out = ggml_silu(ctx0, conv_out);
    conv_out = ggml_reshape_3d(ctx0, ggml_cont(ctx0, conv_out), n_embd, hc, n_tokens);
    cb(conv_out, "ple_conv_out", il);

    return ggml_add(ctx0, hidden, ggml_add(ctx0, gated, conv_out));
}
