#include "llama-model.h"
#include "llama-b1.h"
#include "llama-ink-headloan.h"
#include "llama-ink-host.h"
#include "llama-ink-stream.h"
#include "llama-ple-cache.h"
#include "llama-ple-prefetch.h"

#include "llama-arch.h"
#include "llama-ext.h"
#include "llama-mtp-vocab-builtin.h"
#include "llama-mtp-vocab.h"

#include <fstream>
#include "llama-hparams.h"
#include "llama-impl.h"
#include "llama-mmap.h"
#include "llama-cparams.h"
#include "llama-model-loader.h"
#include "llama-moe-bucket.h"
#include "llama-moe-host-pin-plan.h"
#include "llama-moe-nvme.h"
#include "llama-moe-ram-tier.h"
#include "llama-numa-tp.h"

#include "llama-kv-cache.h"
#include "llama-kv-cache-iswa.h"
#include "llama-kv-cache-dsa.h"
#include "llama-kv-cache-dsa-iswa.h"
#include "llama-kv-cache-msa.h"
#include "llama-kv-cache-dsv4.h"
#include "llama-memory-hybrid.h"
#include "llama-memory-hybrid-iswa.h"
#include "llama-memory-hybrid-idx.h"
#include "llama-memory-recurrent.h"

#include "llama.h"
#include "models/models.h"

#include "ggml.h"
#include "ggml-cpp.h"
#include "ggml-aitvl.h"
#include "ggml-nano-q8mv.h"
#include "../ggml/src/ggml-backend-impl.h"
#include "../ggml/src/ggml-backend-moe-cache.h"

#include <algorithm>
#include <cassert>
#if defined(__linux__)
#include <unistd.h>
#endif
#include <cctype>
#include <cfloat>
#include <cinttypes>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <cmath>
#include <functional>
#include <map>
#include <mutex>
#include <numeric>
#include <regex>
#include "llama-lsa.h"
#include <sstream>
#include <stdexcept>
#include <set>
#include <string>
#include <unordered_map>
#include "llama-moe-arena.h"
#include "llama-moe-onegraph.h"
#include <vector>
#include <mutex>
#include <cerrno>

#ifndef _WIN32
#include <unistd.h>
#endif

static llama_model * llama_model_mapping(llm_arch arch, const llama_model_params & params) {
    switch (arch) {
        case LLM_ARCH_CLIP:
            return new llama_model_clip(params);
        case LLM_ARCH_LLAMA:
            return new llama_model_llama(params);
        case LLM_ARCH_LLAMA4:
            return new llama_model_llama4(params);
        case LLM_ARCH_LLAMA_EMBED:
            return new llama_model_llama_embed(params);
        case LLM_ARCH_MAINCODER:
            return new llama_model_maincoder(params);
        case LLM_ARCH_MAION_CODER:
            return new llama_model_maion_coder(params);
        case LLM_ARCH_TALKIE:
            return new llama_model_talkie(params);
        case LLM_ARCH_DECI:
            return new llama_model_deci(params);
        case LLM_ARCH_BAICHUAN:
            return new llama_model_baichuan(params);
        case LLM_ARCH_FALCON:
            return new llama_model_falcon(params);
        case LLM_ARCH_GROK:
            return new llama_model_grok(params);
        case LLM_ARCH_STARCODER:
            return new llama_model_starcoder(params);
        case LLM_ARCH_REFACT:
            return new llama_model_refact(params);
        case LLM_ARCH_BERT:
            return new llama_model_bert(params);
        case LLM_ARCH_JINA_BERT_V2:
            return new llama_model_jina_bert_v2(params);
        case LLM_ARCH_JINA_BERT_V3:
            return new llama_model_jina_bert_v3(params);
        case LLM_ARCH_NOMIC_BERT:
            return new llama_model_nomic_bert(params);
        case LLM_ARCH_NOMIC_BERT_MOE:
            return new llama_model_nomic_bert_moe(params);
        case LLM_ARCH_MODERN_BERT:
            return new llama_model_modern_bert(params);
        case LLM_ARCH_NEO_BERT:
            return new llama_model_neo_bert(params);
        case LLM_ARCH_EUROBERT:
            return new llama_model_eurobert(params);
        case LLM_ARCH_BLOOM:
            return new llama_model_bloom(params);
        case LLM_ARCH_MPT:
            return new llama_model_mpt(params);
        case LLM_ARCH_STABLELM:
            return new llama_model_stablelm(params);
        case LLM_ARCH_MELLUM:
            return new llama_model_mellum(params);
        case LLM_ARCH_NANBEIGE:
            return new llama_model_nanbeige(params);
        case LLM_ARCH_QWEN:
            return new llama_model_qwen(params);
        case LLM_ARCH_QWEN2:
            return new llama_model_qwen2(params);
        case LLM_ARCH_DREAM:
            return new llama_model_dream(params);
        case LLM_ARCH_LLADA:
            return new llama_model_llada(params);
        case LLM_ARCH_LLADA_MOE:
            return new llama_model_llada_moe(params);
        case LLM_ARCH_RND1:
            return new llama_model_rnd1(params);
        case LLM_ARCH_QWEN2VL:
            return new llama_model_qwen2vl(params);
        case LLM_ARCH_QWEN2MOE:
            return new llama_model_qwen2moe(params);
        case LLM_ARCH_SENSENOVA_U1:
            return new llama_model_sensenova_u1(params);
        case LLM_ARCH_QWEN3:
            return new llama_model_qwen3(params);
        case LLM_ARCH_FLINT:
            return new llama_model_flint(params);
        case LLM_ARCH_QWEN3MOE:
            return new llama_model_qwen3moe(params);
        case LLM_ARCH_QWEN3VL:
            return new llama_model_qwen3vl(params);
        case LLM_ARCH_QWEN3VLMOE:
            return new llama_model_qwen3vlmoe(params);
        case LLM_ARCH_QWEN3TTS:
            return new llama_model_qwen3tts(params);
        case LLM_ARCH_POCKETTTS:
            return new llama_model_pockettts(params);
        case LLM_ARCH_PHI2:
            return new llama_model_phi2(params);
        case LLM_ARCH_PHI3:
            return new llama_model_phi3(params);
        case LLM_ARCH_PHIMOE:
            return new llama_model_phimoe(params);
        case LLM_ARCH_PLAMO:
            return new llama_model_plamo(params);
        case LLM_ARCH_PLAMO2:
            return new llama_model_plamo2(params);
        case LLM_ARCH_PLAMO3:
            return new llama_model_plamo3(params);
        case LLM_ARCH_GPT2:
            return new llama_model_gpt2(params);
        case LLM_ARCH_CODESHELL:
            return new llama_model_codeshell(params);
        case LLM_ARCH_ORION:
            return new llama_model_orion(params);
        case LLM_ARCH_INTERNLM2:
            return new llama_model_internlm2(params);
        case LLM_ARCH_MINICPM3:
            return new llama_model_minicpm3(params);
        case LLM_ARCH_MINICPM5_MOE:
            return new llama_model_minicpm5_moe(params);
        case LLM_ARCH_GEMMA:
            return new llama_model_gemma(params);
        case LLM_ARCH_GEMMA2:
            return new llama_model_gemma2(params);
        case LLM_ARCH_GEMMA3:
            return new llama_model_gemma3(params);
        case LLM_ARCH_GEMMA3N:
            return new llama_model_gemma3n(params);
        case LLM_ARCH_GEMMA4:
            return new llama_model_gemma4(params);
        case LLM_ARCH_GEMMA4_ASSISTANT:
            return new llama_model_gemma4_assistant(params);
        case LLM_ARCH_GEMMA_EMBEDDING:
            return new llama_model_gemma_embedding(params);
        case LLM_ARCH_GEMMA_EMBEDDING2:
            return new llama_model_gemma_embedding2(params);
        case LLM_ARCH_STARCODER2:
            return new llama_model_starcoder2(params);
        case LLM_ARCH_MAMBA:
            return new llama_model_mamba(params);
        case LLM_ARCH_MAMBA2:
            return new llama_model_mamba2(params);
        case LLM_ARCH_MAPLE:
            return new llama_model_maple(params);
        case LLM_ARCH_JAMBA:
            return new llama_model_jamba(params);
        case LLM_ARCH_XVERSE:
            return new llama_model_xverse(params);
        case LLM_ARCH_COMMAND_R:
            return new llama_model_command_r(params);
        case LLM_ARCH_COHERE2:
            return new llama_model_cohere2(params);
        case LLM_ARCH_COHERE2MOE:
            return new llama_model_cohere2moe(params);
        case LLM_ARCH_DBRX:
            return new llama_model_dbrx(params);
        case LLM_ARCH_OLMO:
            return new llama_model_olmo(params);
        case LLM_ARCH_OLMO2:
            return new llama_model_olmo2(params);
        case LLM_ARCH_OLMOE:
            return new llama_model_olmoe(params);
        case LLM_ARCH_MUSE_GLIMMER:
            return new llama_model_muse_glimmer(params);
        case LLM_ARCH_MUSE_SPARK:
            return new llama_model_muse_spark(params);
        case LLM_ARCH_OPENELM:
            return new llama_model_openelm(params);
        case LLM_ARCH_GPTNEOX:
            return new llama_model_gptneox(params);
        case LLM_ARCH_ARCTIC:
            return new llama_model_arctic(params);
        case LLM_ARCH_DEEPSEEK:
            return new llama_model_deepseek(params);
        case LLM_ARCH_DEEPSEEK2:
            return new llama_model_deepseek2(params);
        case LLM_ARCH_DEEPSEEK2OCR:
            return new llama_model_deepseek2ocr(params);
        case LLM_ARCH_DEEPSEEK32:
            return new llama_model_deepseek32(params);
        case LLM_ARCH_DOTS3NOTE:
            return new llama_model_dots3note(params);
        case LLM_ARCH_DEEPSEEK4:
            return new llama_model_deepseek4(params);
        case LLM_ARCH_DEEPSEEK41:
            return new llama_model_deepseek41(params);
        case LLM_ARCH_XING4_0:
            return new llama_model_xing4_0(params);
        case LLM_ARCH_GLM_DSA:
            return new llama_model_glm_dsa(params);
        case LLM_ARCH_MISTRAL4:
            return new llama_model_mistral4(params);
        case LLM_ARCH_MISTRAL_LARGE4:
            return new llama_model_mistral_large4(params);
        case LLM_ARCH_CHATGLM:
            return new llama_model_chatglm(params);
        case LLM_ARCH_GLM4:
            return new llama_model_glm4(params);
        case LLM_ARCH_GLM4_MOE:
            return new llama_model_glm4_moe(params);
        case LLM_ARCH_BITNET:
            return new llama_model_bitnet(params);
        case LLM_ARCH_T5:
            return new llama_model_t5(params);
        case LLM_ARCH_T5ENCODER:
            return new llama_model_t5encoder(params);
        // LLM_ARCH_COHERE_ASR_V2: upstream model code (src/models/cohere-asr-v2.cpp) not ported yet (upstream graph signatures, audio mtmd; UPSYNC09 pass 2)
        case LLM_ARCH_JAIS:
            return new llama_model_jais(params);
        case LLM_ARCH_JAIS2:
            return new llama_model_jais2(params);
        case LLM_ARCH_NEMOTRON:
            return new llama_model_nemotron(params);
        case LLM_ARCH_NEMOTRON_H:
            return new llama_model_nemotron_h(params);
        case LLM_ARCH_NEMOTRON_H_MOE:
            return new llama_model_nemotron_h_moe(params);
        case LLM_ARCH_METIS16:
            return new llama_model_metis16(params);
        case LLM_ARCH_EXAONE:
            return new llama_model_exaone(params);
        case LLM_ARCH_EXAONE4:
            return new llama_model_exaone4(params);
        case LLM_ARCH_EXAONE_MOE:
            return new llama_model_exaone_moe(params);
        case LLM_ARCH_RWKV6:
            return new llama_model_rwkv6(params);
        case LLM_ARCH_RWKV6QWEN2:
            return new llama_model_rwkv6qwen2(params);
        case LLM_ARCH_RWKV7:
            return new llama_model_rwkv7(params);
        case LLM_ARCH_ARWKV7:
            return new llama_model_arwkv7(params);
        case LLM_ARCH_GRANITE:
            return new llama_model_granite(params);
        case LLM_ARCH_GRANITE_MOE:
            return new llama_model_granite_moe(params);
        case LLM_ARCH_GRANITE_SWITCH:
            return new llama_model_granite_switch(params);
        case LLM_ARCH_MINICPM:
            return new llama_model_minicpm(params);
        case LLM_ARCH_GRANITE_HYBRID:
            return new llama_model_granite_hybrid(params);
        case LLM_ARCH_GRANITE_SWA:
            return new llama_model_granite_swa(params);
        case LLM_ARCH_CHAMELEON:
            return new llama_model_chameleon(params);
        case LLM_ARCH_WAVTOKENIZER_DEC:
            return new llama_model_wavtokenizer_dec(params);
        case LLM_ARCH_PLM:
            return new llama_model_plm(params);
        case LLM_ARCH_BAILINGMOE:
            return new llama_model_bailingmoe(params);
        case LLM_ARCH_BAILINGMOE2:
            return new llama_model_bailingmoe2(params);
        case LLM_ARCH_BAILINGMOE3:
            return new llama_model_bailingmoe3(params);
        case LLM_ARCH_SEED_OSS:
            return new llama_model_seed_oss(params);
        case LLM_ARCH_DOTS1:
            return new llama_model_dots1(params);
        case LLM_ARCH_ARCEE:
            return new llama_model_arcee(params);
        case LLM_ARCH_AFMOE:
            return new llama_model_afmoe(params);
        case LLM_ARCH_LAGUNA:
            return new llama_model_laguna(params);
        case LLM_ARCH_RICURSIVE:
            return new llama_model_ricursive(params);
        case LLM_ARCH_ERNIE4_5:
            return new llama_model_ernie4_5(params);
        case LLM_ARCH_ERNIE4_5_MOE:
            return new llama_model_ernie4_5_moe(params);
        case LLM_ARCH_PADDLEOCR:
            return new llama_model_paddleocr(params);
        case LLM_ARCH_HUNYUAN_MOE:
            return new llama_model_hunyuan_moe(params);
        case LLM_ARCH_HUNYUAN_VL:
            return new llama_model_hunyuan_vl(params);
        case LLM_ARCH_HUNYUAN_DENSE:
            return new llama_model_hunyuan_dense(params);
        case LLM_ARCH_HY_V3:
            return new llama_model_hy_v3(params);
        case LLM_ARCH_HY_V4:
            return new llama_model_hy_v4(params);
        case LLM_ARCH_SMOLLM3:
            return new llama_model_smollm3(params);
        case LLM_ARCH_OPENAI_MOE:
            return new llama_model_openai_moe(params);
        case LLM_ARCH_FALCON_H1:
            return new llama_model_falcon_h1(params);
        case LLM_ARCH_INKLING2:
            return new llama_model_inkling2(params);
        case LLM_ARCH_INKLING2_LOOP:
            return new llama_model_inkling2_loop(params);
        case LLM_ARCH_LFM2:
            return new llama_model_lfm2(params);
        case LLM_ARCH_LFM2MOE:
            return new llama_model_lfm2moe(params);
        case LLM_ARCH_LFM3:
            return new llama_model_lfm3(params);
        case LLM_ARCH_SMALLTHINKER:
            return new llama_model_smallthinker(params);
        case LLM_ARCH_GROVEMOE:
            return new llama_model_grovemoe(params);
        case LLM_ARCH_APERTUS:
            return new llama_model_apertus(params);
        case LLM_ARCH_MINIMAX_01:
            return new llama_model_minimax_01(params);
        case LLM_ARCH_MINIMAX_M2:
            return new llama_model_minimax_m2(params);
        case LLM_ARCH_MINIMAX_M3:
            return new llama_model_minimax_m3(params);
        case LLM_ARCH_HRM_TEXT:
            return new llama_model_hrm_text(params);
        case LLM_ARCH_BEAM:
            return new llama_model_beam(params);
        // LLM_ARCH_ERGO: upstream model code (src/models/ergo.cpp) not ported yet, it needs upstream's build_attn/build_ffn signatures (UPSYNC09 pass 2)
        case LLM_ARCH_LIMITE:
            return new llama_model_limite(params);
        case LLM_ARCH_COGVLM:
            return new llama_model_cogvlm(params);
        case LLM_ARCH_PANGU_EMBED:
            return new llama_model_pangu_embed(params);
        case LLM_ARCH_QWEN3NEXT:
            return new llama_model_qwen3next(params);
        case LLM_ARCH_QWEN35:
            return new llama_model_qwen35(params);
        case LLM_ARCH_QWEN35MOE:
            return new llama_model_qwen35moe(params);
        case LLM_ARCH_CLEF:
            return new llama_model_clef(params);
        case LLM_ARCH_VLLM_DECISION2:
            return new llama_model_vllm_decision2(params);
        case LLM_ARCH_CLOVER_MOE:
            return new llama_model_clover_moe(params);
        case LLM_ARCH_NEMOCHONK:
            return new llama_model_nemochonk(params);
        case LLM_ARCH_QWEN4EXP:
            return new llama_model_qwen4exp(params);
        case LLM_ARCH_MISTRAL3:
            return new llama_model_mistral3(params);
        case LLM_ARCH_EAGLE3:
            return new llama_model_eagle3(params);
        case LLM_ARCH_DFLASH:
            return new llama_model_dflash(params);
        case LLM_ARCH_MIMO2:
            return new llama_model_mimo2(params);
        case LLM_ARCH_KIMI_LINEAR:
            return new llama_model_kimi_linear(params);
        case LLM_ARCH_KIMI_K3:
            return new llama_model_kimi_k3(params);
        case LLM_ARCH_KIMI_K31:
            return new llama_model_kimi_k31(params);
        case LLM_ARCH_GLM5_NEXT:
            return new llama_model_glm5_next(params);
        case LLM_ARCH_STEP35:
            return new llama_model_step35(params);
        case LLM_ARCH_SPARK2_5:
            return new llama_model_spark2_5(params);
        case LLM_ARCH_K2_HORIZON:
            return new llama_model_k2_horizon(params);
        case LLM_ARCH_KOLIBRI1:
            return new llama_model_kolibri1(params);
        case LLM_ARCH_BIENENELFE1:
            return new llama_model_bienenelfe1(params);
        // LLM_ARCH_DOMYN_EDGE: upstream-only arch, not ported (UPSYNC09 pass 2)
        default:
            throw std::runtime_error(std::string("unsupported model architecture: '") + llm_arch_name(arch) + "'");
    }

}

llama_model * llama_model_create(llm_arch arch, const llama_model_params & params) {
    std::unique_ptr<llama_model> model(llama_model_mapping(arch, params));

    if (model != nullptr) {
        model->arch = arch;
        if (params.split_mode == LLAMA_SPLIT_MODE_REPLICA) {
            throw std::runtime_error("LLAMA_SPLIT_MODE_REPLICA is only supported in llama-server multi-replica mode");
        }
        if (params.split_mode == LLAMA_SPLIT_MODE_TENSOR && !llm_arch_supports_sm_tensor(model->graph_family())) {
            const bool ink = model->graph_family() == LLM_ARCH_INKLING2 || model->graph_family() == LLM_ARCH_INKLING2_LOOP;
            throw std::runtime_error(std::string("LLAMA_SPLIT_MODE_TENSOR not implemented for architecture '") + llm_arch_name(arch) + "'" +
                (ink ? " (Inkling 2 tensor split is opt-in: LLAMA_INK_TSPLIT=1)" : ""));
        }
        // GEMFUSE: on -sm tensor, Gemma 4 fuses each reduce with its sandwich norms by default (bit-identical to the unfused
        // graph, 2-card screen 12-10). GGML_CUDA_AR_FUSE_SANDWICH=0 is the kill switch: a value the user set is never replaced.
        // Read later by the meta backend and the CUDA AllReduce pipeline when the context is created. The variable is
        // process-wide: a second model on -sm tensor in the same process gets the fusion too (the matcher declines any
        // graph that is not the exact pattern, and the fused result is bit-identical where it matches).
        if (params.split_mode == LLAMA_SPLIT_MODE_TENSOR && model->graph_family() == LLM_ARCH_GEMMA4 && getenv("GGML_CUDA_AR_FUSE_SANDWICH") == nullptr) {
#ifdef _WIN32
            _putenv_s("GGML_CUDA_AR_FUSE_SANDWICH", "1");
#else
            setenv("GGML_CUDA_AR_FUSE_SANDWICH", "1", 0);
#endif
        }
        // [EP2 / NEMOCHONK] Multi-stream mHC residual (DeepSeek-V4.1, NemoChonk) requires full FP32 precision
        // across AllReduce (BF16 wire truncation diverges greedy output on mHC; FP32 P2P AllReduce preserves
        // 100% parity with Layer-Split). User-set GGML_CUDA_AR_BF16_THRESHOLD still wins.
        if (params.split_mode == LLAMA_SPLIT_MODE_TENSOR &&
                ((arch == LLM_ARCH_DEEPSEEK41 && llm_dsv41_ep2_on()) || model->graph_family() == LLM_ARCH_NEMOCHONK) &&
                getenv("GGML_CUDA_AR_BF16_THRESHOLD") == nullptr) {
#ifdef _WIN32
            _putenv_s("GGML_CUDA_AR_BF16_THRESHOLD", "0");
#else
            setenv("GGML_CUDA_AR_BF16_THRESHOLD", "0", 0);
#endif
        }
    }

    return model.release();
}

llama_model * llama_model_create(llama_model_loader & ml, const llama_model_params & params) {
    llm_arch arch = ml.get_arch();
    if (arch == LLM_ARCH_UNKNOWN) {
        throw std::runtime_error("unknown model architecture: '" + ml.get_arch_name() + "'");
    }

    return llama_model_create(arch, params);
}

static int llama_parse_bool_env(const char * e) {
    if (!e || !*e) {
        return -1;
    }
    std::string s(e);
    for (char & c : s) {
        c = (char) std::tolower((unsigned char) c);
    }
    if (s == "0" || s == "false" || s == "off" || s == "no") {
        return 0;
    }
    if (s == "1" || s == "true" || s == "on" || s == "yes") {
        return 1;
    }
    return atoi(e) != 0 ? 1 : 0;
}

// -1 = unset, 0 = off (kill switch), 1 = on
int llama_tsplit_sjkv_heads_env() {
    return llama_parse_bool_env(getenv("LLAMA_TSPLIT_SJKV_HEADS"));
}

// Default-ON architectures:
// - Qwen 3.5 (LLM_ARCH_QWEN35): lossless KLD, -9.2% ms/round at 100K on 2x RTX 3090
// - Gemma 4 (and its assistant drafter): both iSWA caches split by KV heads, drafter reads main cache in place
static bool llama_tsplit_sjkv_default_arch(llm_arch arch) {
    return arch == LLM_ARCH_QWEN35 || arch == LLM_ARCH_GEMMA4 || arch == LLM_ARCH_GEMMA4_ASSISTANT;
}

// Opt-in architectures (require explicit LLAMA_TSPLIT_SJKV_HEADS=1 until individually verified):
static bool llama_tsplit_sjkv_optin_arch(llm_arch arch) {
    return arch == LLM_ARCH_QWEN3NEXT || arch == LLM_ARCH_QWEN35MOE || arch == LLM_ARCH_QWEN4EXP;
}

bool llama_tsplit_sjkv_heads_arch_supported(llm_arch arch) {
    return llama_tsplit_sjkv_default_arch(arch) || llama_tsplit_sjkv_optin_arch(arch);
}

bool llama_tsplit_sjkv_heads_enabled(const llama_model & model) {
    const int v = llama_tsplit_sjkv_heads_env();
    if (v == 0) {
        return false;
    }
    if (model.get_split_state_ud.sjkv_heads_veto) {
        return false;
    }
    if (v == 1) {
        return llama_tsplit_sjkv_heads_arch_supported(model.graph_family());
    }
    // default ON for Qwen 3.5 and Gemma 4: SJ attention no longer runs replicated on every card;
    // LLAMA_TSPLIT_SJKV_HEADS=0 restores replicated attention. Settings the split cannot serve were found before
    // the load (common: -nkvo, edge layers, WUSH, elastic KV, drafter; load_tensors: partial -ngl, -ot on
    // attention, LSA, elastic KV) and set sjkv_heads_veto so the default stays replicated instead of a load error.
    return llama_tsplit_sjkv_default_arch(model.graph_family());
}

bool llama_model_sj_kvarn_planned(const llama_model * model) {
    return model != nullptr && model->get_split_state_ud.sj_kvarn;
}

bool llama_model_sjkv_heads_split(const llama_model * model) {
    return model != nullptr && model->get_split_state_ud.sj_kvarn && model->split_mode() == LLAMA_SPLIT_MODE_TENSOR &&
           model->get_split_state_ud.n_devices > 1 && llama_tsplit_sjkv_heads_enabled(*model);
}

bool llama_tsplit_sjkv_heads_explicit() {
    return llama_tsplit_sjkv_heads_env() == 1;
}

int llama_tsplit_mtp_sjkv_heads_env() {
    return llama_parse_bool_env(getenv("LLAMA_TSPLIT_MTP_SJKV_HEADS"));
}

bool llama_tsplit_mtp_sjkv_heads_enabled(const llama_model & model) {
    const int v = llama_tsplit_mtp_sjkv_heads_env();
    if (v == 0) {
        return false;
    }
    if (model.get_split_state_ud.mtp_sjkv_heads_veto) {
        return false;
    }
    if (!llama_tsplit_sjkv_heads_enabled(model)) {
        return false;
    }
    if (model.arch == LLM_ARCH_GEMMA4_ASSISTANT || model.hparams.n_layer() == 0 || model.hparams.n_layer_nextn == 0) {
        return false;
    }
    if (v == 1) {
        return llama_tsplit_sjkv_heads_arch_supported(model.graph_family());
    }
    // default ON for Qwen 3.5 built-in MTP when trunk SJ-KVaRN head-split is active;
    // LLAMA_TSPLIT_MTP_SJKV_HEADS=0 keeps MTP attention replicated while trunk stays split.
    return model.graph_family() == LLM_ARCH_QWEN35;
}

bool llama_tsplit_mtp_sjkv_heads_explicit() {
    return llama_tsplit_mtp_sjkv_heads_env() == 1;
}

const char * llama_tsplit_half_sync_check(
        llm_arch arch,
        size_t   n_devices,
        bool     mix_enabled,
        int64_t  n_ff_par,
        uint32_t n_layer_loop_slots,
        bool     sjkv_heads_on,
        bool     exact_on,
        size_t   est_per_card_weight_bytes,
        size_t   min_dev_total_bytes) {
    if (n_devices < 2) {
        return "requires >= 2 devices";
    }
    if (arch != LLM_ARCH_QWEN35) {
        return "unsupported arch (qwen35 dense only)";
    }
    if (mix_enabled) {
        return "mixed-shape pruned model not supported";
    }
    if (n_ff_par != 0) {
        return "parallel FFN (n_ff_par > 0) not supported";
    }
    if (n_layer_loop_slots != 0) {
        return "looped core not supported";
    }
    // exact first: load_tensors only vetoes the default head split when every static check above and EXACT pass, so a
    // head split still on here was forced by LLAMA_TSPLIT_SJKV_HEADS=1
    if (exact_on) {
        return "conflicts with LLAMA_SM_TENSOR_EXACT=1";
    }
    if (sjkv_heads_on) {
        return "conflicts with the active SJ-KVaRN KV head split (forced by LLAMA_TSPLIT_SJKV_HEADS=1; unset it or set it to 0)";
    }
    // Reserve at least 3 GiB per card for KV cache, GDN recurrent state, and compute scratch.
    constexpr size_t k_min_headroom_bytes = 3ull << 30;
    if (min_dev_total_bytes > 0) {
        if (min_dev_total_bytes <= k_min_headroom_bytes ||
                est_per_card_weight_bytes > min_dev_total_bytes - k_min_headroom_bytes) {
            return "insufficient VRAM headroom for replicated Attention/GDN";
        }
    }
    return nullptr;
}

bool llama_tsplit_half_sync_keep_split(const std::string & tensor_name) {
    static const std::regex hs_ffn_up_weight      ("blk\\.\\d*\\.ffn_up\\.weight");
    static const std::regex hs_ffn_up_bias        ("blk\\.\\d*\\.ffn_up\\.bias");
    static const std::regex hs_ffn_gate_weight    ("blk\\.\\d*\\.ffn_gate\\.weight");
    static const std::regex hs_ffn_gate_bias      ("blk\\.\\d*\\.ffn_gate\\.bias");
    static const std::regex hs_ffn_gate_up_weight ("blk\\.\\d*\\.ffn_gate_up\\.weight");
    static const std::regex hs_ffn_down_weight    ("blk\\.\\d*\\.ffn_down\\.weight");
    static const std::regex hs_ffn_down_bias      ("blk\\.\\d*\\.ffn_down\\.bias");
    static const std::regex hs_output_weight      ("output\\.weight");
    static const std::regex hs_output_bias        ("output\\.bias");

    return std::regex_match(tensor_name, hs_ffn_up_weight)      ||
           std::regex_match(tensor_name, hs_ffn_up_bias)        ||
           std::regex_match(tensor_name, hs_ffn_gate_weight)    ||
           std::regex_match(tensor_name, hs_ffn_gate_bias)      ||
           std::regex_match(tensor_name, hs_ffn_gate_up_weight) ||
           std::regex_match(tensor_name, hs_ffn_down_weight)    ||
           std::regex_match(tensor_name, hs_ffn_down_bias)      ||
           std::regex_match(tensor_name, hs_output_weight)      ||
           std::regex_match(tensor_name, hs_output_bias);
}

bool llama_nemochonk_alt_attn_enabled() {
    const int parsed = llama_parse_bool_env(getenv("LLAMA_NC_ALT_ATTN"));
    return parsed != 0; // default ON; LLAMA_NC_ALT_ATTN=0 restores mirrored DSA
}

int llama_nemochonk_alt_attn_owner(const llama_hparams & hparams, uint32_t il, size_t n_devices) {
    if (n_devices < 2 || il >= hparams.n_layer_all || hparams.is_recr(il) || hparams.n_head_kv(il) == 0) {
        return -1;
    }
    if (il >= hparams.n_layer()) {
        // Pin MTP DSA block(s) (e.g. blk.40) starting from the last GPU (GPU1 on 2x3090).
        const size_t mtp_idx = (size_t) (il - hparams.n_layer());
        return (int) ((n_devices - 1 - (mtp_idx % n_devices)) % n_devices);
    }
    size_t dsa_idx = 0;
    for (uint32_t jl = 0; jl < il; ++jl) {
        if (!hparams.is_recr(jl) && hparams.n_head_kv(jl) > 0) {
            ++dsa_idx;
        }
    }
    return (int) (dsa_idx % n_devices);
}

bool llama_nemochonk_alt_attn_is_owner_tensor(const std::string & tensor_name, uint32_t * il_out) {
    auto parse_u32 = [](const std::string & s, size_t pos, size_t len, uint32_t & out) -> bool {
        if (len == 0 || pos + len > s.size()) {
            return false;
        }
        uint64_t val = 0;
        for (size_t i = 0; i < len; ++i) {
            const char c = s[pos + i];
            if (c < '0' || c > '9') {
                return false;
            }
            val = val * 10 + (uint64_t) (c - '0');
            if (val > UINT32_MAX) {
                return false;
            }
        }
        out = (uint32_t) val;
        return true;
    };

    if (tensor_name.compare(0, 4, "blk.") == 0) {
        const size_t dot = tensor_name.find('.', 4);
        if (dot == std::string::npos) {
            return false;
        }
        uint32_t il = 0;
        if (!parse_u32(tensor_name, 4, dot - 4, il)) {
            return false;
        }
        const std::string suf = tensor_name.substr(dot + 1);
        // indexer.q_norm.{weight,bias} MUST stay MIRRORED so iq_norm stays MIRRORED before
        // mul_mat(indexer.attn_q_b [NONE], iq_norm [MIRRORED]), avoiding a false double-NONE AllReduce.
        if (suf == "attn_q.weight" ||
            suf == "attn_k.weight" ||
            suf == "attn_v.weight" ||
            suf == "attn_output.weight" ||
            suf == "indexer.attn_q_b.weight" ||
            suf == "indexer.attn_k.weight" ||
            suf == "indexer.proj.weight" ||
            suf == "indexer.k_norm.weight" ||
            suf == "indexer.k_norm.bias") {
            if (il_out) { *il_out = il; }
            return true;
        }
        return false;
    }

    static const char * cache_prefixes[] = {
        "cache_k_l",
        "cache_v_l",
        "cache_sj_kvarn_l",
        "cache_idx_k_l",
        "cache_idx_v_l",
    };
    for (const char * pfx : cache_prefixes) {
        const size_t plen = strlen(pfx);
        if (tensor_name.compare(0, plen, pfx) == 0) {
            uint32_t il = 0;
            if (parse_u32(tensor_name, plen, tensor_name.size() - plen, il)) {
                if (il_out) { *il_out = il; }
                return true;
            }
        }
    }
    return false;
}

bool llama_nemochonk_idx_unified_trap(
        llm_arch         arch,
        llama_split_mode split_mode,
        bool             unified,
        bool             sj_kvarn_enabled,
        bool             sj_kvarn_shared_pool,
        uint32_t         n_seq_max) {
    return arch == LLM_ARCH_NEMOCHONK &&
           split_mode == LLAMA_SPLIT_MODE_TENSOR &&
           sj_kvarn_enabled &&
           (unified || sj_kvarn_shared_pool) &&
           n_seq_max > 1;
}

struct ggml_backend_meta_split_state llama_meta_device_get_split_state(const struct ggml_tensor * tensor, void * userdata) {
    const llama_meta_device_get_split_state_userdata * ud = (const llama_meta_device_get_split_state_userdata *) userdata;
    const llama_hparams & hparams = ud->model->hparams;
    std::string tensor_name = tensor->name;

    // [INKTSPLIT] MoE cache banks ("moe_cache.<group>.<weight>", llama-moe-cache.cpp; their views "moe_cache.<weight>"
    // follow the bank through the view rule of the meta backend) hold slots of the experts of <weight>
    // {ne0, ne1, n_slots}: the rules below see the weight's name, so a bank gets the axis, segments and granularity of
    // the experts it caches and every card holds its slice of every cached expert. The split axes are 0 / 1 and the
    // bank itself stays the reference for ne and type, so the slot count on the last dim does not enter.
    // Only reached with LLAMA_INK_TSPLIT=1: the cache refuses -sm tensor otherwise.
    if (tensor_name.compare(0, 10, "moe_cache.") == 0) {
        const size_t pos_blk = tensor_name.find("blk.", 10);
        if (pos_blk != std::string::npos) {
            tensor_name = tensor_name.substr(pos_blk);
        }
    }

    // [HYDRA] weights of a data-parallel layer live whole on one card (originals on card 0, the copy on card 1; NONE with
    // ne[dev] == 2 marks the data-parallel flavor, see ggml_backend_meta_split_state_is_dp); its K/V cache is mirrored so each
    // card keeps the rows of its own users
    if (ud->model->hydra.on) {
        int il_dp = -1;
        bool is_cache = false;
        if (tensor_name.compare(0, 4, "blk.") == 0) {
            if (sscanf(tensor_name.c_str() + 4, "%d.", &il_dp) != 1) { il_dp = -1; }
        } else if (tensor_name.compare(0, 6, "cache_") == 0) {
            // matches cache_k_l%d, cache_v_l%d, cache_r_l%d, cache_s_l%d, cache_s2_l%d, cache_ingr_l%d,
            // cache_s_ckpt_l%d, cache_ple_r_l%d, cache_idx_k_l%d, cache_idx_v_l%d, cache_sj_kvarn_l%d,
            // cache_sj_wush_*_l%d, cache_k_rot_l%d, cache_v_rot_l%d, cache_k_l%d_mirror, etc.
            const size_t pos = tensor_name.rfind("_l");
            if (pos != std::string::npos && pos + 2 < tensor_name.size() &&
                    std::isdigit((unsigned char) tensor_name[pos + 2])) {
                il_dp = atoi(tensor_name.c_str() + pos + 2);
                is_cache = true;
            }
        }
        if (il_dp >= 0 && (size_t) il_dp < ud->model->hydra.dp.size() && ud->model->hydra.dp[il_dp]) {
            if (is_cache) {
                return {GGML_BACKEND_SPLIT_AXIS_MIRRORED, {0}, {1}, 1};
            }
            ggml_backend_meta_split_state ss = {GGML_BACKEND_SPLIT_AXIS_NONE, {0}, {1}, 1};
            ss.ne[ud->model->hydra.twins.count(tensor) ? 1 : 0] = 2;
            return ss;
        }
    }

    if (ggml_type_is_exl3_mixed(tensor->type)) {
        return {GGML_BACKEND_SPLIT_AXIS_MIRRORED, {0}, {1}, 1};
    }

    // EXL3 side vectors: .suh [K] scales the input of the weight W[K, N], .svh [N] its output (see build_lora_mm).
    // Every rule below is written for the weight, so a side vector takes its weight's name and reference tensor
    // and its axis is mapped afterwards: split on its only axis where it follows the weight's split axis, mirrored
    // otherwise.
    enum exl3_side_kind { EXL3_SIDE_NONE, EXL3_SIDE_SUH, EXL3_SIDE_SVH };
    exl3_side_kind exl3_side = EXL3_SIDE_NONE;
    const ggml_tensor * self_ref = tensor; // the tensor the rules see when no reference tensor is named
    if (tensor_name.size() > 4 && (tensor_name.compare(tensor_name.size() - 4, 4, ".suh") == 0 ||
                                   tensor_name.compare(tensor_name.size() - 4, 4, ".svh") == 0)) {
        const std::string weight_name = tensor_name.substr(0, tensor_name.size() - 4) + ".weight";
        const ggml_tensor * w = ud->model->get_tensor(weight_name.c_str());
        if (w != nullptr && ggml_exl3_bits(w->type) != 0) {
            exl3_side   = tensor_name.compare(tensor_name.size() - 4, 4, ".suh") == 0 ? EXL3_SIDE_SUH : EXL3_SIDE_SVH;
            tensor_name = weight_name;
            self_ref    = w;
        }
    }
    const bool is_dsv4 = ud->model->arch == LLM_ARCH_DEEPSEEK4 || ud->model->arch == LLM_ARCH_DEEPSEEK41 ||
        (ud->model->arch == LLM_ARCH_DFLASH && hparams.dsv4_hc_mult > 0);
    const bool is_glm5_next = ud->model->arch == LLM_ARCH_GLM5_NEXT;
    const bool is_nemochonk = ud->model->graph_family() == LLM_ARCH_NEMOCHONK;
    // [INKTSPLIT] only reached with LLAMA_INK_TSPLIT=1 (llm_arch_supports_sm_tensor refuses the load otherwise)
    const bool is_inkling2 = ud->model->graph_family() == LLM_ARCH_INKLING2 || ud->model->graph_family() == LLM_ARCH_INKLING2_LOOP;

    // [NANO-HYBRID-TP] Alternating-card DSA attention (Variant A): assign each n_head_kv=1 DSA layer's
    // weights and KV/SJ-KVaRN/indexer caches to a single owning GPU via SPLIT_AXIS_NONE (0 bytes on peer GPUs),
    // while keeping indexer.q_norm.{weight,bias} MIRRORED. LLAMA_NC_ALT_ATTN=0 restores mirrored DSA.
    // Opt-in LLAMA_NC_MTP_LOCAL=1 also pins all blk.<n_layer>.* MTP weights to the MTP owner GPU so
    // GGML_TS_DRAFT_ONE_CARD can zero-copy alias them with zero extra VRAM and zero cross-card P2P ARs.
    if (is_nemochonk && ud->n_devices >= 2) {
        static const bool nc_mtp_local = [] {
            const char * e = getenv("LLAMA_NC_MTP_LOCAL");
            return e != nullptr && atoi(e) != 0;
        }();
        if (nc_mtp_local && hparams.n_layer_nextn > 0 && tensor_name.compare(0, 4, "blk.") == 0) {
            const size_t dot = tensor_name.find('.', 4);
            if (dot != std::string::npos) {
                char * end = nullptr;
                const unsigned long il_val = strtoul(tensor_name.c_str() + 4, &end, 10);
                if (end == tensor_name.c_str() + dot && il_val >= hparams.n_layer() && il_val < hparams.n_layer_all) {
                    const std::string suf = tensor_name.substr(dot + 1);
                    if (suf != "indexer.q_norm.weight" && suf != "indexer.q_norm.bias") {
                        const int owner = llama_nemochonk_alt_attn_owner(hparams, (uint32_t) il_val, ud->n_devices);
                        if (owner >= 0 && (size_t) owner < ud->n_devices) {
                            ggml_backend_meta_split_state ss = {GGML_BACKEND_SPLIT_AXIS_NONE, {0}, {1}, 1};
                            ss.ne[owner] = 1;
                            return ss;
                        }
                    }
                }
            }
        }
        if (llama_nemochonk_alt_attn_enabled()) {
            uint32_t il_dsa = 0;
            if (llama_nemochonk_alt_attn_is_owner_tensor(tensor_name, &il_dsa)) {
                const int owner = llama_nemochonk_alt_attn_owner(hparams, il_dsa, ud->n_devices);
                if (owner >= 0 && (size_t) owner < ud->n_devices) {
                    ggml_backend_meta_split_state ss = {GGML_BACKEND_SPLIT_AXIS_NONE, {0}, {1}, 1};
                    ss.ne[owner] = 1;
                    return ss;
                }
            }
        }
    }

    // Native safetensors EXL3 side vectors (.input_scale [K]/[K,E] = suh, .scale [N]/[N,E] = svh) and
    // legacy per-output-channel .scale ([N]): follow the owning weight's exact split shard.
    const size_t dot_pos = tensor_name.rfind('.');
    const std::string dot_suffix = dot_pos == std::string::npos ? std::string() : tensor_name.substr(dot_pos + 1);
    if (dot_suffix == "scale" || dot_suffix == "input_scale") {
        const std::string weight_name = tensor_name.substr(0, dot_pos + 1) + "weight";
        const ggml_tensor * w = ud->model->get_tensor(weight_name.c_str());
        if (w != nullptr && ggml_type_is_exl3_nt(w->type)) {
            if (ggml_type_is_exl3_mixed(w->type)) {
                return {GGML_BACKEND_SPLIT_AXIS_MIRRORED, {0}, {1}, 1};
            }
            ggml_backend_meta_split_state ws = llama_meta_device_get_split_state(w, userdata);
            const int vector_axis = dot_suffix == "input_scale" ? GGML_BACKEND_SPLIT_AXIS_0 : GGML_BACKEND_SPLIT_AXIS_1;
            if (ws.axis == vector_axis) {
                ws.axis = GGML_BACKEND_SPLIT_AXIS_0;
                return ws;
            }
            if (ws.axis == GGML_BACKEND_SPLIT_AXIS_2 && tensor->ne[1] == w->ne[2]) {
                ws.axis = GGML_BACKEND_SPLIT_AXIS_1;
                return ws;
            }
            return {GGML_BACKEND_SPLIT_AXIS_MIRRORED, {0}, {1}, 1};
        }
        if (dot_suffix == "scale") {
            if (w != nullptr) {
                ggml_backend_meta_split_state ws = llama_meta_device_get_split_state(w, userdata);
                if (ws.axis == GGML_BACKEND_SPLIT_AXIS_1 && tensor->ne[0] == w->ne[1]) {
                    ws.axis = GGML_BACKEND_SPLIT_AXIS_0;
                    return ws;
                }
            }
            return {GGML_BACKEND_SPLIT_AXIS_MIRRORED, {0}, {1}, 1};
        }
    }

    static const std::regex pattern_q_weight        ("blk\\.\\d*\\.attn_q.weight");
    static const std::regex pattern_kv_weight       ("blk\\.\\d*\\.attn_(k|v).weight");
    static const std::regex pattern_v_exps_weight   ("blk\\.\\d*\\.attn_v_exps.weight"); // K2 Horizon MoVA
    static const std::regex pattern_qkv_weight      ("blk\\.\\d*\\.attn_qkv.weight");
    static const std::regex pattern_ds4_q_a_kv_weight ("blk\\.\\d*\\.attn_(q_a|kv)\\.weight");
    static const std::regex pattern_ds4_q_b_weight    ("blk\\.\\d*\\.attn_q_b\\.weight");
    static const std::regex pattern_qkv_gate_weight ("blk\\.\\d*\\.attn_qkv_gate.weight");
    static const std::regex pattern_q_bias          ("blk\\.\\d*\\.attn_q\\.bias");
    static const std::regex pattern_kv_bias         ("blk\\.\\d*\\.attn_(k|v)\\.bias");
    static const std::regex pattern_qkv_bias        ("blk\\.\\d*\\.attn_qkv.bias");
    static const std::regex pattern_qk_norm         ("blk\\.\\d*\\.attn_(q|k)_norm\\.weight");
    static const std::regex pattern_kv_cache        ("cache_(k|v)_l\\d*");
    static const std::regex pattern_sj_body         ("cache_sj_kvarn_l\\d+"); // SJ-KVaRN sealed record pool of a trunk or built-in MTP layer
    static const std::regex pattern_lsa_map         ("lsa\\.\\d+\\.(wq|wk)"); // LLAMA_LSA_HEADSPLIT: per-KV-head slice of LSA map
    static const std::regex pattern_lsa_mean        ("lsa_(kmean|vmean|kring|vring)_cache_.*_l\\d+"); // LLAMA_LSA_HEADSPLIT: per-KV-head block means / staging ring
    static const std::regex pattern_lsa_lse         ("lsa_lse-\\d+(-s\\d+)?"); // LLAMA_LSA_HEADSPLIT: per-Q-head FA LSE output
    static const std::regex pattern_idx_cache       ("cache_idx_(k|v)_l\\d*");
    static const std::regex pattern_dsv4_state      ("dsv4_(csa|hca|lid)_state_(kv|score)_l\\d*");
    static const std::regex pattern_attn_sinks      ("blk\\.\\d*\\.attn_sinks.weight");
    static const std::regex pattern_attn_gate_bias  ("blk\\.\\d*\\.attn_gate\\.bias");
    static const std::regex pattern_attn_out_weight ("blk\\.\\d*\\.attn_output(_[ab])?\\.weight");
    static const std::regex pattern_attn_out_bias   ("blk\\.\\d*\\.attn_output.bias");
    static const std::regex pattern_attn_out_a_weight("blk\\.\\d*\\.attn_output_a\\.weight");
    static const std::regex pattern_attn_out_b_weight("blk\\.\\d*\\.attn_output_b\\.weight");
    static const std::regex pattern_attn_q_b_weight ("blk\\.\\d*\\.attn_q_b\\.weight");
    static const std::regex pattern_attn_kv_b_weight("blk\\.\\d*\\.attn_(k|v)_b\\.weight");
    static const std::regex pattern_attn_gate_weight("blk\\.\\d*\\.attn_gate.weight");

    static const std::regex pattern_ssm_dt          ("blk\\.\\d*\\.ssm_dt.bias");
    static const std::regex pattern_ssm_a           ("blk\\.\\d*\\.ssm_a(\\.weight)?");
    static const std::regex pattern_ssm_alpha       ("blk\\.\\d*\\.ssm_alpha.weight");
    static const std::regex pattern_ssm_beta        ("blk\\.\\d*\\.ssm_beta.weight");
    static const std::regex pattern_ssm_beta_alpha  ("blk\\.\\d*\\.ssm_ba.weight");
    static const std::regex pattern_ssm_beta_alpha_cat("blk\\.\\d*\\.ssm_beta_alpha.weight");
    static const std::regex pattern_r_cache         ("cache_r_l\\d*");
    static const std::regex pattern_ple_r_cache     ("cache_ple_r_l\\d*");
    static const std::regex pattern_s_cache         ("cache_s_l\\d*");
    static const std::regex pattern_spk_cache       ("cache_spk_l\\d*");
    static const std::regex pattern_spv_cache       ("cache_spv_l\\d*");
    static const std::regex pattern_spgb_cache      ("cache_spgb_l\\d*");
    static const std::regex pattern_ssm_conv1d      ("blk\\.\\d*\\.ssm_conv1d.weight");
    static const std::regex pattern_ssm_out_weight  ("blk\\.\\d*\\.ssm_out.weight");
    static const std::regex pattern_ssm_norm        ("blk\\.\\d*\\.ssm_norm\\.weight");
    static const std::regex pattern_gdp_tape_cache  ("cache_gdp_tape_l\\d+");
    static const std::regex pattern_gdp_params_cache("cache_gdp_params_l\\d+");
    static const std::regex pattern_kda_conv1d      ("blk\\.\\d*\\.ssm_conv1d_(q|k|v)\\.weight");
    static const std::regex pattern_kda_gate_b      ("blk\\.\\d*\\.ssm_(f|g)_b\\.weight");

    static const std::regex pattern_ffn_up_weight     ("blk\\.\\d*\\.ffn_up(_exps(_hot|_cold|_b[0-7])?)?.weight");
    static const std::regex pattern_ffn_up_bias       ("blk\\.\\d*\\.ffn_up(_exps)?.bias");
    static const std::regex pattern_ffn_gate_weight   ("blk\\.\\d*\\.ffn_gate(_exps(_hot|_cold|_b[0-7])?)?.weight");
    static const std::regex pattern_ffn_gate_bias     ("blk\\.\\d*\\.ffn_gate(_exps)?.bias");
    static const std::regex pattern_ffn_gate_up_weight("blk\\.\\d*\\.ffn_gate_up(_exps(_hot|_cold|_b[0-7])?)?.weight");
    static const std::regex pattern_ffn_down_weight   ("blk\\.\\d*\\.ffn_down(_exps(_hot|_cold|_b[0-7])?)?.weight");
    static const std::regex pattern_ffn_down_bias         ("blk\\.\\d*\\.ffn_down.bias");
    static const std::regex pattern_ffn_down_exps_bias    ("blk\\.\\d*\\.ffn_down_exps.bias");
    static const std::regex pattern_ffn_up_shexp_weight   ("blk\\.\\d*\\.ffn_up_shexp.weight");
    static const std::regex pattern_ffn_gate_shexp_weight ("blk\\.\\d*\\.ffn_gate_shexp.weight");
    static const std::regex pattern_ffn_down_shexp_weight ("blk\\.\\d*\\.ffn_down_shexp.weight");

    static const std::regex pattern_output_weight("output\\.weight");
    static const std::regex pattern_output_bias  ("output\\.bias");

    // LLAMA_SM_TENSOR_EXACT=1 (default off): mirror reduce-side weights on dense/hybrid Qwen3.5
    // so the meta backend runs exact all-gather instead of split-K partial-sum all-reduce.
    const char * exact_env_str = getenv("LLAMA_SM_TENSOR_EXACT");
    bool exact_active = false;
    if (exact_env_str != nullptr && atoi(exact_env_str) != 0) {
        auto ends_with = [](const std::string & s, const char * suf) {
            const size_t n = strlen(suf);
            return s.size() >= n && s.compare(s.size() - n, n, suf) == 0;
        };
        const char * exact_refuse = nullptr;
        if (ud->model->graph_family() != LLM_ARCH_QWEN35) {
            exact_refuse = "unsupported arch";
        } else if (hparams.mix_enabled) {
            exact_refuse = "mixed-shape pruned model not supported";
        } else if (hparams.n_ff_par != 0) {
            exact_refuse = "parallel FFN (n_ff_par > 0) not supported";
        }
        size_t n_mirrored = 0;
        for (const auto & [name, t] : ud->model->tensors_by_name) {
            if (exact_refuse != nullptr) { break; }
            if (name.compare(0, 4, "blk.") == 0 && (ends_with(name, ".attn_output.weight") ||
                    ends_with(name, ".ssm_out.weight") || ends_with(name, ".ffn_down.weight"))) {
                if (ggml_exl3_bits(t->type) != 0 || ggml_type_is_exl3_nt(t->type)) {
                    exact_refuse = "EXL3 reduce-side weights not supported";
                    break;
                }
                n_mirrored++;
            }
        }
        exact_active = exact_refuse == nullptr;
        if (!ud->model->no_alloc()) {
            static std::mutex exact_log_mu;
            static const llama_model * exact_logged_model = nullptr;
            std::lock_guard<std::mutex> lock(exact_log_mu);
            if (exact_logged_model != ud->model) {
                exact_logged_model = ud->model;
                if (exact_active) {
                    LLAMA_LOG_WARN("LLAMA_SM_TENSOR_EXACT=1: reduce-side weights mirrored (%zu tensors), exact all-gather on\n", n_mirrored);
                } else {
                    LLAMA_LOG_WARN("LLAMA_SM_TENSOR_EXACT=1: %s (arch=%s), falling back to normal tensor split\n",
                        exact_refuse, ud->model->arch_name().c_str());
                }
            }
        }
    }

    // LLAMA_TSPLIT_HALF_SYNC=1 (default off): on Qwen3.5 Dense (-sm tensor), replicate
    // Attention + GDN weights and KV/GDN caches identically on every device (0 AllReduce
    // after Attention/GDN) while keeping dense FFN split (1 AllReduce/layer after ffn_down).
    // Decision is latched once per model instance so every weight and cache tensor observes
    // the exact same split contract.
    bool half_sync_active = false;
    {
        static std::mutex half_sync_mu;
        std::lock_guard<std::mutex> lock(half_sync_mu);
        if (ud->half_sync_state < 0) {
            const char * hs_env = getenv("LLAMA_TSPLIT_HALF_SYNC");
            if (hs_env == nullptr || atoi(hs_env) == 0) {
                ud->half_sync_state = 0;
            } else {
                const bool exact_req = exact_env_str != nullptr && atoi(exact_env_str) != 0;
                // the effective head-split decision (default ON for Qwen 3.5): load_tensors already vetoed the default
                // split for this load when HALF_SYNC=1 asked, so this is true only when LLAMA_TSPLIT_SJKV_HEADS=1 forces it
                const bool sjkv_req = ud->sj_kvarn && llama_tsplit_sjkv_heads_enabled(*ud->model);

                size_t split_bytes    = 0;
                size_t mirrored_bytes = 0;
                std::unordered_set<const ggml_tensor *> seen_tensors;
                for (const auto & [name, t] : ud->model->tensors_by_name) {
                    if (t == nullptr || !seen_tensors.insert(t).second) {
                        continue;
                    }
                    // Exclude host-resident input embeddings (dev_input is CPU) and already host-bound tensors.
                    if (t == ud->model->tok_embd) {
                        continue;
                    }
                    if (t->buffer != nullptr && ggml_backend_buffer_is_host(t->buffer)) {
                        continue;
                    }
                    std::string base_name = name;
                    bool is_exl3_suh = false;
                    if (base_name.size() > 6 && base_name.compare(base_name.size() - 6, 6, ".scale") == 0) {
                        base_name = base_name.substr(0, base_name.size() - 6) + ".weight";
                    } else if (base_name.size() > 12 && base_name.compare(base_name.size() - 12, 12, ".input_scale") == 0) {
                        base_name = base_name.substr(0, base_name.size() - 12) + ".weight";
                        const ggml_tensor * wt = ud->model->get_tensor(base_name.c_str());
                        is_exl3_suh = wt != nullptr && ggml_type_is_exl3_nt(wt->type);
                    } else if (base_name.size() > 4 && base_name.compare(base_name.size() - 4, 4, ".suh") == 0) {
                        is_exl3_suh = true;
                        base_name = base_name.substr(0, base_name.size() - 4) + ".weight";
                    } else if (base_name.size() > 4 && base_name.compare(base_name.size() - 4, 4, ".svh") == 0) {
                        base_name = base_name.substr(0, base_name.size() - 4) + ".weight";
                    }
                    const size_t nb = ggml_nbytes(t);
                    const bool suh_on_axis1 = is_exl3_suh && base_name.find(".ffn_down.") == std::string::npos;
                    if (!suh_on_axis1 && llama_tsplit_half_sync_keep_split(base_name)) {
                        split_bytes += nb;
                    } else {
                        mirrored_bytes += nb;
                    }
                }

                // Compute peak single-card split fraction (handles both equal and uneven -ts).
                double max_split_frac = ud->n_devices > 0 ? 1.0 / (double) ud->n_devices : 1.0;
                if (const float * ts = ud->model->tensor_split(); ts != nullptr && ud->n_devices > 0) {
                    double ts_sum = 0.0;
                    double ts_max = 0.0;
                    for (size_t j = 0; j < ud->n_devices; ++j) {
                        const double v = ts[j] > 0.0f ? (double) ts[j] : 0.0;
                        ts_sum += v;
                        if (v > ts_max) {
                            ts_max = v;
                        }
                    }
                    if (ts_sum > 0.0) {
                        max_split_frac = ts_max / ts_sum;
                    }
                }
                const size_t est_split_per_card = (size_t) std::ceil((double) split_bytes * max_split_frac);
                const size_t est_per_card_weights = mirrored_bytes + est_split_per_card;

                size_t min_dev_avail = 0;
                for (const auto & d : ud->model->devices) {
                    if (d.is_meta && d.dev != nullptr) {
                        const size_t n_sub = ggml_backend_meta_device_n_devs(d.dev);
                        for (size_t j = 0; j < n_sub; ++j) {
                            ggml_backend_dev_t sub = ggml_backend_meta_device_simple_dev(d.dev, j);
                            if (sub != nullptr && ggml_backend_dev_type(sub) == GGML_BACKEND_DEVICE_TYPE_GPU) {
                                size_t free_b = 0, total_b = 0;
                                ggml_backend_dev_memory(sub, &free_b, &total_b);
                                const size_t avail_b = (free_b > 0 && total_b > 0) ? std::min(free_b, total_b) : total_b;
                                if (avail_b > 0 && (min_dev_avail == 0 || avail_b < min_dev_avail)) {
                                    min_dev_avail = avail_b;
                                }
                            }
                        }
                        break;
                    }
                }

                const char * refuse = llama_tsplit_half_sync_check(
                    ud->model->graph_family(),
                    ud->n_devices,
                    hparams.mix_enabled,
                    hparams.n_ff_par,
                    ud->model->n_layer_loop_slots,
                    sjkv_req,
                    exact_req,
                    est_per_card_weights,
                    min_dev_avail);
                ud->half_sync_state = (refuse == nullptr) ? 1 : 0;

                if (!ud->model->no_alloc()) {
                    if (refuse == nullptr) {
                        LLAMA_LOG_WARN("LLAMA_TSPLIT_HALF_SYNC=1: engaged for %s (%zu devices): "
                                       "replicated Attention+GDN=%.1f MiB + split FFN/head=%.1f MiB/card "
                                       "(est %.1f MiB/card vs %.1f MiB min free GPU VRAM); AllReduce syncs halved (1/layer)\n",
                                       ud->model->arch_name().c_str(), ud->n_devices,
                                       mirrored_bytes / 1048576.0, est_split_per_card / 1048576.0,
                                       est_per_card_weights / 1048576.0, min_dev_avail / 1048576.0);
                    } else {
                        LLAMA_LOG_WARN("LLAMA_TSPLIT_HALF_SYNC=1: %s (arch=%s, est=%.1f MiB/card, min_vram=%.1f MiB); "
                                       "falling back to normal tensor split%s\n",
                                       refuse, ud->model->arch_name().c_str(),
                                       est_per_card_weights / 1048576.0, min_dev_avail / 1048576.0,
                                       ud->sj_kvarn && ud->sjkv_heads_veto ?
                                           " (SJ-KVaRN attention stays replicated: the KV head split is off for this load)" : "");
                    }
                }
            }
        }
        half_sync_active = (ud->half_sync_state == 1);
    }

    struct tensor_config {
        ggml_backend_meta_split_axis axis;

        const ggml_tensor * tensor_axis_0;

        uint32_t il;
        size_t   rotation; // when assigning tensor slices, rotate how the rounding is done for more even allocation
    };

    auto get_tensor_config_impl = [&](
                const ggml_backend_meta_split_axis axis, const std::string & suffix = "", const std::string & suffix_fallback = "") -> tensor_config {
        // the layers in a tensor can be inhomogeneous, if the pattern is cleanly divided by the number of GPUs there can be aliasing effects,
        //     count only the same type of previous layers to avoid this
        auto get_il_eff = [&](const size_t il){
            size_t ret = 0;
            const bool il_is_recr = hparams.is_recr(il);
            const bool il_is_swa  = hparams.is_swa(il);
            for (size_t il_prev = 0; il_prev < il; il_prev++) {
                ret += hparams.is_recr(il_prev) == il_is_recr && hparams.is_swa(il_prev) == il_is_swa;
            }
            return ret;
        };

        // a Gemma 4 assistant (MTP) model shares the KV cache of the last target layer with own KV of each SWA type,
        //     but it cannot see the target's layer layout when its weights are split,
        //     so count the layers with own KV from the end for the target: the shared layers then always get rotation 0
        auto get_il_eff_kv = [&](const size_t il){
            if (ud->model->graph_family() != LLM_ARCH_GEMMA4) {
                return get_il_eff(il);
            }
            size_t ret = 0;
            const bool il_is_swa = hparams.is_swa(il);
            for (size_t il_next = il + 1; il_next < hparams.n_layer(); il_next++) {
                ret += hparams.has_kv(il_next) && hparams.is_swa(il_next) == il_is_swa;
            }
            return ret;
        };

        uint32_t il;
        std::string prefix;
        size_t rotation;
        if (tensor_name.substr(0, 4) == "blk.") {
            const size_t length_prefix = tensor_name.find('.', 4);
            GGML_ASSERT(length_prefix != std::string::npos);
            prefix = tensor_name.substr(0, length_prefix + 1);
            il = std::stoull(tensor_name.substr(4, length_prefix));
            const bool is_attn = tensor_name.compare(prefix.size(), 5, "attn_") == 0;
            if (is_attn && ud->model->arch == LLM_ARCH_GEMMA4_ASSISTANT) {
                // the assistant reads the KV of the last target layer with own KV and the same SWA type, see get_il_eff_kv
                rotation = 0;
            } else {
                // attention heads must be on the same device as the KV of the source layer
                rotation = (is_attn ? get_il_eff_kv(hparams.kv_source(il)) : get_il_eff(il)) % ud->n_devices;
            }
        } else if (tensor_name.substr(0, 6) == "cache_") {
            const size_t layer_index_start = tensor_name.find("_l", 6);
            GGML_ASSERT(layer_index_start != std::string::npos);
            il = std::stoull(tensor_name.substr(layer_index_start + 2));
            prefix = "blk." + std::to_string(il) + ".";
            rotation = get_il_eff_kv(il) % ud->n_devices;
        } else if (tensor_name.compare(0, 4, "lsa.") == 0) {
            const size_t dot = tensor_name.find('.', 4);
            GGML_ASSERT(dot != std::string::npos);
            il = std::stoull(tensor_name.substr(4, dot - 4));
            prefix = "blk." + std::to_string(il) + ".";
            rotation = get_il_eff_kv(hparams.kv_source(il)) % ud->n_devices;
        } else if (tensor_name.compare(0, 10, "lsa_kmean_") == 0 || tensor_name.compare(0, 10, "lsa_vmean_") == 0 ||
                   tensor_name.compare(0, 10, "lsa_kring_") == 0 || tensor_name.compare(0, 10, "lsa_vring_") == 0) {
            const size_t layer_index_start = tensor_name.rfind("_l");
            GGML_ASSERT(layer_index_start != std::string::npos);
            il = std::stoull(tensor_name.substr(layer_index_start + 2));
            prefix = "blk." + std::to_string(il) + ".";
            rotation = get_il_eff_kv(hparams.kv_source(il)) % ud->n_devices;
        } else if (tensor_name.compare(0, 8, "lsa_lse-") == 0) {
            const size_t dash = tensor_name.find('-', 8);
            il = std::stoull(tensor_name.substr(8, dash == std::string::npos ? std::string::npos : dash - 8));
            prefix = "blk." + std::to_string(il) + ".";
            rotation = get_il_eff_kv(hparams.kv_source(il)) % ud->n_devices;
        } else {
            il = 0;
            rotation = hparams.n_layer() % ud->n_devices;
        }
        const ggml_tensor * tensor_axis_0 = suffix.empty() ? self_ref : ud->model->get_tensor((prefix + suffix).c_str());
        if (tensor_axis_0 == nullptr) {
            GGML_ASSERT(!suffix_fallback.empty());
            tensor_axis_0 = ud->model->get_tensor((prefix + suffix_fallback).c_str());
        }
        GGML_ASSERT(tensor_axis_0 != nullptr);
        return {axis, tensor_axis_0, il, rotation};
    };

    auto get_tensor_config = [&]() -> tensor_config {
        if (ud->model->arch == LLM_ARCH_HRM_TEXT || ud->model->arch == LLM_ARCH_METIS16 ||
                ud->model->arch == LLM_ARCH_DFLASH) {
            // aliased cache slots, DSpine lattice/top-k draft ops, DSpark attn_k_ctx/attn_v_ctx
            // (unmatched by pattern_kv_weight -> SET_ROWS mismatch against split cache_k/v),
            // 3D ffn_down_exps/wo_a tensors incompatible with meta 2D splits, and Markov
            // argmax/top-k cannot satisfy meta-split invariants, so replicate all DFLASH tensors
            return {GGML_BACKEND_SPLIT_AXIS_MIRRORED, tensor, 0, 0};
        }
        if (half_sync_active) {
            if (!llama_tsplit_half_sync_keep_split(tensor_name)) {
                return {GGML_BACKEND_SPLIT_AXIS_MIRRORED, tensor, 0, 0};
            }
        }
        if (is_inkling2) {
            // [INKTSPLIT] Inkling 2 split map. Only the routed experts are cut, on the hidden axis:
            //   ffn_gate_up_exps {n_embd, 2*n_ff_exp, n_expert}: AXIS_1 in two segments (gate | up), exact slices, no reduce
            //   ffn_down_exps    {n_ff_exp, n_embd, n_expert}:   AXIS_0, per-card partial sums + one reduce per layer visit
            // (the generic FFN rules below, with their block / 128 granularity). Everything else is replicated:
            //   - attention (Q/K/V/O, output gate, q clip, sink proj, rel-pos projection + bias table + clip, the K/V and
            //     post convs, the conv taps) and its caches: SJ-KVaRN seals whole KV heads into a mirrored body, and the
            //     rel-pos table and the sink logits are indexed from head 0;
            //   - the conv state (cache_r: K, V, attention-out and FFN-out channels of the replicated stream);
            //   - the router (ffn_gate_inp, F32 logits) so every card picks the same experts;
            //   - norms, depth-mix queries, loop control tensors, token embedding;
            //   - the output head: the graph reads a row view of it (unpadded vocabulary), which a row split cannot follow.
            if (!std::regex_match(tensor_name, pattern_ffn_gate_up_weight) && !std::regex_match(tensor_name, pattern_ffn_down_weight)) {
                return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_MIRRORED);
            }
        }
        if (is_dsv4) {
            if (std::regex_match(tensor_name, pattern_kv_cache) ||
                    std::regex_match(tensor_name, pattern_dsv4_state)) {
                return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_MIRRORED);
            }
            if (ud->model->arch == LLM_ARCH_DEEPSEEK41 && llm_dsv41_ep2_on()) {
                static const std::regex pattern_dsv41_exps_weight("blk\\.\\d*\\.ffn_(up|gate|gate_up|down)_exps(_hot|_cold)?\\.weight");
                if (std::regex_match(tensor_name, pattern_dsv41_exps_weight)) {
                    // [EP2] routed experts stay intact (un-sliced) on each GPU; even experts run on GPU 0 and
                    // odd experts run on GPU 1 via MUL_MAT_ID id < 0 skip, with zero duplicate VRAM storage.
                    return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_MIRRORED);
                }
            }
            if (std::regex_match(tensor_name, pattern_attn_sinks)) {
                return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_0, "attn_output_a.weight");
            }
            if (std::regex_match(tensor_name, pattern_attn_q_b_weight)) {
                return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_1, "attn_output_a.weight");
            }
            if (std::regex_match(tensor_name, pattern_attn_out_a_weight)) {
                return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_2);
            }
            if (std::regex_match(tensor_name, pattern_attn_out_b_weight)) {
                return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_0);
            }
        }
        if (is_glm5_next) {
            // split the KDA and MLA heads, the MLA latent cache and the indexer stay mirrored
            if (std::regex_match(tensor_name, pattern_kv_cache)) {
                return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_MIRRORED);
            }
            if (std::regex_match(tensor_name, pattern_attn_q_b_weight) || std::regex_match(tensor_name, pattern_kda_gate_b) ||
                    std::regex_match(tensor_name, pattern_ssm_beta)) {
                return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_1, "attn_output.weight");
            }
            if (std::regex_match(tensor_name, pattern_attn_kv_b_weight) || std::regex_match(tensor_name, pattern_kda_conv1d)) {
                return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_2, "attn_output.weight");
            }
            if (std::regex_match(tensor_name, pattern_ssm_dt) || std::regex_match(tensor_name, pattern_ssm_a) ||
                    std::regex_match(tensor_name, pattern_r_cache) || std::regex_match(tensor_name, pattern_s_cache) ||
                    std::regex_match(tensor_name, pattern_spk_cache) || std::regex_match(tensor_name, pattern_spv_cache) ||
                    std::regex_match(tensor_name, pattern_spgb_cache)) {
                return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_0, "attn_output.weight");
            }
        }
        static const bool nc_mirror_shexp = [] {
            const char * e = getenv("LLAMA_NC_MIRROR_SHEXP");
            return e != nullptr && atoi(e) != 0;
        }();
        if (is_dsv4 || is_glm5_next || (is_nemochonk && !nc_mirror_shexp)) {
            if (std::regex_match(tensor_name, pattern_ffn_up_shexp_weight) ||
                    std::regex_match(tensor_name, pattern_ffn_gate_shexp_weight)) {
                return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_1, "ffn_down_shexp.weight");
            }
            if (std::regex_match(tensor_name, pattern_ffn_down_shexp_weight)) {
                return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_0, "ffn_down_shexp.weight");
            }
        }
        if (is_nemochonk) {
            // NemoChonk GDP linear-attention layers use attn_output.weight (not ssm_out.weight) as their output projection.
            if (std::regex_match(tensor_name, pattern_ssm_alpha) ||
                    std::regex_match(tensor_name, pattern_ssm_beta) ||
                    std::regex_match(tensor_name, pattern_ssm_conv1d)) {
                return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_1, "attn_output.weight");
            }
            if (std::regex_match(tensor_name, pattern_ssm_dt) ||
                    std::regex_match(tensor_name, pattern_ssm_a) ||
                    std::regex_match(tensor_name, pattern_ssm_norm) ||
                    std::regex_match(tensor_name, pattern_r_cache) ||
                    std::regex_match(tensor_name, pattern_s_cache) ||
                    std::regex_match(tensor_name, pattern_gdp_tape_cache) ||
                    std::regex_match(tensor_name, pattern_gdp_params_cache)) {
                return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_0, "attn_output.weight");
            }
        }

        // the qsa indexer has one key head and its projections are mirrored, so its cache cannot be split
        if (std::regex_match(tensor_name, pattern_idx_cache)) {
            return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_MIRRORED);
        }

        // the PLE table is model-level and its conv is mirrored, so every device runs the whole conv and needs the whole history
        if (std::regex_match(tensor_name, pattern_ple_r_cache)) {
            return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_MIRRORED);
        }

        // LLAMA_TSPLIT_SJKV_HEADS: the 2-D SJ-KVaRN body [rec_bytes*n_head_kv, n_groups] splits on axis 0 like cache_k
        // (same reference tensor, so the same KV-head units); the rule after the mirror rules keeps it mirrored unless
        // the layer's attention is head-split
        if (llama_tsplit_sjkv_heads_enabled(*ud->model) && std::regex_match(tensor_name, pattern_sj_body)) {
            return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_0, "attn_output.weight", "attn_output_a.weight");
        }
        // LLAMA_LSA_HEADSPLIT: split LSA map (wq/wk), block means/rings (kmean/vmean/kring/vring), and FA LSE
        // along the head axis matching cache_k / attn_output.weight; non-head-split layers fall back to MIRRORED below.
        if (ud->sj_kvarn && llama_tsplit_sjkv_heads_enabled(*ud->model) && llama_lsa_cfg().headsplit &&
                (std::regex_match(tensor_name, pattern_lsa_map) ||
                 std::regex_match(tensor_name, pattern_lsa_mean) ||
                 std::regex_match(tensor_name, pattern_lsa_lse))) {
            return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_0, "attn_output.weight", "attn_output_a.weight");
        }

        // standard attention
        if (std::regex_match(tensor_name, pattern_q_weight) || std::regex_match(tensor_name, pattern_kv_weight)) {
            return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_1, "attn_output.weight", "ssm_out.weight");
        }
        // routed value experts {n_embd, n_embd_v_gqa, n_expert} produce V, so they split like attn_v
        if (std::regex_match(tensor_name, pattern_v_exps_weight)) {
            return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_1, "attn_output.weight");
        }
        if (std::regex_match(tensor_name, pattern_q_bias) || std::regex_match(tensor_name, pattern_kv_bias)) {
            return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_0, "attn_output.weight", "ssm_out.weight");
        }
        if (std::regex_match(tensor_name, pattern_qkv_weight) || std::regex_match(tensor_name, pattern_qkv_gate_weight)) {
            return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_1, "attn_output.weight", "ssm_out.weight");
        }
        if (std::regex_match(tensor_name, pattern_ds4_q_a_kv_weight)) {
            // DS4 q_a/kv are low-rank down-projections feeding per-row norms; column split would split the norm row, so mirror them
            return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_MIRRORED);
        }
        if (std::regex_match(tensor_name, pattern_ds4_q_b_weight)) {
            // DS4 q_b is the up-projection; pair it with the attn_output_a output tensor
            return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_1, "attn_output_a.weight", "attn_output_b.weight");
        }
        if ( std::regex_match(tensor_name, pattern_qkv_bias)) {
            return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_0, "attn_output.weight", "ssm_out.weight");
        }
        if (std::regex_match(tensor_name, pattern_qk_norm)) {
            return get_tensor_config_impl(tensor->ne[1] == 1 ? GGML_BACKEND_SPLIT_AXIS_MIRRORED : GGML_BACKEND_SPLIT_AXIS_1, "attn_output.weight");
        }
        if (std::regex_match(tensor_name, pattern_kv_cache) || std::regex_match(tensor_name, pattern_attn_sinks) ||
                std::regex_match(tensor_name, pattern_attn_gate_bias)) {
            return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_0, "attn_output.weight", "attn_output_a.weight");
        }
        if (std::regex_match(tensor_name, pattern_attn_out_weight)) {
            return get_tensor_config_impl(exact_active ? GGML_BACKEND_SPLIT_AXIS_MIRRORED : GGML_BACKEND_SPLIT_AXIS_0);
        }
        if (std::regex_match(tensor_name, pattern_attn_out_bias)) {
            return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_MIRRORED);
        }

        if (std::regex_match(tensor_name, pattern_attn_gate_weight)) {
            return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_1, "attn_output.weight", "ssm_out.weight");
        }
        if (std::regex_match(tensor_name, pattern_ssm_dt) || std::regex_match(tensor_name, pattern_ssm_a)) {
            return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_0, "ssm_out.weight");
        }
        if (std::regex_match(tensor_name, pattern_ssm_alpha) || std::regex_match(tensor_name, pattern_ssm_beta) ||
                std::regex_match(tensor_name, pattern_ssm_beta_alpha) || std::regex_match(tensor_name, pattern_ssm_beta_alpha_cat)) {
            return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_1, "ssm_out.weight");
        }
        if (std::regex_match(tensor_name, pattern_r_cache) || std::regex_match(tensor_name, pattern_s_cache) ||
                std::regex_match(tensor_name, pattern_spk_cache) || std::regex_match(tensor_name, pattern_spv_cache) ||
                std::regex_match(tensor_name, pattern_spgb_cache)) {
            if (ud->model->arch == LLM_ARCH_LFM2 || ud->model->arch == LLM_ARCH_LFM2MOE || ud->model->arch == LLM_ARCH_LFM3) {
                // the LFM2 shortconv block runs fully mirrored, so its conv state must be mirrored too
                return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_MIRRORED, "");
            }
            return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_0, "ssm_out.weight");
        }
        if (std::regex_match(tensor_name, pattern_ssm_conv1d)) {
            return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_1, "ssm_out.weight");
        }
        if (std::regex_match(tensor_name, pattern_ssm_out_weight)) {
            return get_tensor_config_impl(exact_active ? GGML_BACKEND_SPLIT_AXIS_MIRRORED : GGML_BACKEND_SPLIT_AXIS_0);
        }

        // FFN (including [B2] _exps_hot/_exps_cold and [N-BUCKET] _exps_b0.._b7 tensors)
        auto ffn_down_ref = [&]() -> const char * {
            static const char * k_dn_bk[LLAMA_MOE_MAX_BUCKETS] = {
                "ffn_down_exps_b0.weight", "ffn_down_exps_b1.weight", "ffn_down_exps_b2.weight", "ffn_down_exps_b3.weight",
                "ffn_down_exps_b4.weight", "ffn_down_exps_b5.weight", "ffn_down_exps_b6.weight", "ffn_down_exps_b7.weight",
            };
            if (tensor_name.size() >= 10 && tensor_name.compare(tensor_name.size() - 10, 2, "_b") == 0 &&
                    tensor_name[tensor_name.size() - 8] >= '0' && tensor_name[tensor_name.size() - 8] < '0' + LLAMA_MOE_MAX_BUCKETS &&
                    tensor_name.compare(tensor_name.size() - 7, 7, ".weight") == 0) {
                return k_dn_bk[tensor_name[tensor_name.size() - 8] - '0'];
            }
            if (tensor_name.size() >= 11 && tensor_name.compare(tensor_name.size() - 11, 11, "_hot.weight") == 0) {
                return "ffn_down_exps_hot.weight";
            }
            if (tensor_name.size() >= 12 && tensor_name.compare(tensor_name.size() - 12, 12, "_cold.weight") == 0) {
                return "ffn_down_exps_cold.weight";
            }
            return "ffn_down_exps.weight";
        };
        if (std::regex_match(tensor_name, pattern_ffn_up_weight) || std::regex_match(tensor_name, pattern_ffn_gate_weight)) {
            return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_1, "ffn_down.weight", ffn_down_ref());
        }
        if (std::regex_match(tensor_name, pattern_ffn_up_bias) || std::regex_match(tensor_name, pattern_ffn_gate_bias)) {
            return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_0, "ffn_down.weight", "ffn_down_exps.weight");
        }
        if (std::regex_match(tensor_name, pattern_ffn_gate_up_weight)) {
            return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_1, "ffn_down.weight", ffn_down_ref());
        }
        if (std::regex_match(tensor_name, pattern_ffn_down_weight)) {
            return get_tensor_config_impl(exact_active ? GGML_BACKEND_SPLIT_AXIS_MIRRORED : GGML_BACKEND_SPLIT_AXIS_0, "ffn_down.weight", ffn_down_ref());
        }
        if (std::regex_match(tensor_name, pattern_ffn_down_bias)) {
            return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_MIRRORED);
        }
        if (std::regex_match(tensor_name, pattern_ffn_down_exps_bias)) {
            return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_PARTIAL, "ffn_down_exps.weight");
        }

        // output
        if (std::regex_match(tensor_name, pattern_output_weight)) {
            if (is_dsv4) {
                return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_MIRRORED);
            }
            return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_1);
        }
        if (std::regex_match(tensor_name, pattern_output_bias)) {
            const ggml_tensor * output_weight = ud->model->get_tensor("output.weight");
            GGML_ASSERT(output_weight != nullptr);
            return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_0);
        }

        // everything else
        return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_MIRRORED);
    };

    // if a model has fused tensors they need to be separated into "segments", see the comments on ggml_backend_meta_split_state struct
    auto get_split_segments = [&](int axis, uint32_t il) -> std::vector<std::pair<int64_t, uint32_t>> {
        if (is_nemochonk && hparams.is_recr(il)) {
            // NemoChonk GDP linear attention: H heads (24), D=128, Dv=64, R=3 update-major repeats, k_conv=4.
            const int64_t H      = hparams.ssm_n_group;
            const int64_t D      = hparams.ssm_d_state;
            const int64_t Dv     = hparams.ssm_d_inner / H;
            const int64_t R      = hparams.ssm_householder_count;
            const int64_t k_hist = hparams.ssm_d_conv - 1;
            const int64_t d_h    = D * H;
            const int64_t dv_h   = Dv * H;
            if (std::regex_match(tensor_name, pattern_kv_weight)) {
                if (tensor_name.find("attn_k.") != std::string::npos) {
                    GGML_ASSERT(tensor->ne[axis] == d_h * R);
                    return {{d_h, (uint32_t) R}};
                }
                GGML_ASSERT(tensor->ne[axis] == dv_h * R);
                return {{dv_h, (uint32_t) R}};
            }
            if (std::regex_match(tensor_name, pattern_ssm_beta)) {
                GGML_ASSERT(tensor->ne[axis] == H * R);
                return {{H, (uint32_t) R}};
            }
            if (std::regex_match(tensor_name, pattern_ssm_conv1d)) {
                GGML_ASSERT(tensor->ne[axis] == d_h * (1 + R) + dv_h * R);
                return {{d_h, (uint32_t) (1 + R)}, {dv_h, (uint32_t) R}};
            }
            if (std::regex_match(tensor_name, pattern_r_cache)) {
                GGML_ASSERT(tensor->ne[axis] == k_hist * (d_h * (1 + R) + dv_h * R));
                return {{k_hist * d_h, (uint32_t) (1 + R)}, {k_hist * dv_h, (uint32_t) R}};
            }
            if (std::regex_match(tensor_name, pattern_gdp_tape_cache)) {
                const int64_t tape_tok = ggml_gdp_tapefold_tape_elems_per_tok(H, D, Dv, R);
                GGML_ASSERT(tape_tok > 0 && tensor->ne[axis] % tape_tok == 0);
                return {{tape_tok, (uint32_t) (tensor->ne[axis] / tape_tok)}};
            }
            if (std::regex_match(tensor_name, pattern_gdp_params_cache)) {
                GGML_ASSERT(tensor->ne[axis] == dv_h + 2 * H);
                return {{dv_h, 1}, {H, 2}};
            }
            return {{tensor->ne[axis], 1}};
        }
        if (is_glm5_next && std::regex_match(tensor_name, pattern_r_cache)) {
            // the conv state holds the q, k and v windows one after the other
            const int64_t d_inner         = hparams.n_head(il) * hparams.n_embd_head_kda;
            const int64_t conv_state_size = (hparams.ssm_d_conv - 1) * d_inner;
            if (tensor->ne[axis] != 3*conv_state_size) {
                // replay: q, k and v histories [d_inner, window + pending], every column is a block of heads
                GGML_ASSERT(tensor->ne[axis] % (3*d_inner) == 0);
                return {{d_inner, uint32_t(tensor->ne[axis] / d_inner)}};
            }
            return {{conv_state_size, 3}};
        }
        if (is_glm5_next && (std::regex_match(tensor_name, pattern_spk_cache) || std::regex_match(tensor_name, pattern_spv_cache) ||
                std::regex_match(tensor_name, pattern_spgb_cache))) {
            // replay pending inputs, per token: k [S_k, H], v [S_v, H], then the gates [S_v, H] and the betas (in element 0)
            const int64_t d_inner = hparams.n_head(il) * hparams.n_embd_head_kda;
            GGML_ASSERT(tensor->ne[axis] % d_inner == 0);
            return {{d_inner, uint32_t(tensor->ne[axis] / d_inner)}};
        }
        // TODO: deduplicate condition [TAG_SPLIT_QGATE_QWEN]
        // zonos3 has the qwen35 GDN layout, its attention layers have no fused qkv
        if (ud->model->arch == LLM_ARCH_QWEN3NEXT || ud->model->graph_family() == LLM_ARCH_QWEN35 || ud->model->graph_family() == LLM_ARCH_QWEN35MOE || ud->model->arch == LLM_ARCH_CLEF || ud->model->arch == LLM_ARCH_CLOVER_MOE ||
                ud->model->graph_family() == LLM_ARCH_QWEN4EXP || ud->model->arch == LLM_ARCH_ZONOS3) {

            // fused full attention layers with Q gate tensors that need n_embd doubled:
            if (!hparams.is_recr(il) && (std::regex_match(tensor_name, pattern_qkv_weight) || std::regex_match(tensor_name, pattern_qkv_bias))) {
                const int64_t n_embd      = hparams.n_head(il) * hparams.n_embd_head_k(il) * 2;
                const int64_t n_embd_gqa  = hparams.n_embd_v_gqa(il);
                GGML_ASSERT(hparams.n_embd_k_gqa(il) == n_embd_gqa);
                GGML_ASSERT(tensor->ne[axis] == n_embd + 2*n_embd_gqa);
                return {{n_embd, 1}, {n_embd_gqa, 2}};
            }

            const int64_t head_k_dim = hparams.ssm_d_state;
            const int64_t head_v_dim = hparams.ssm_d_state;
            const int64_t n_k_heads  = hparams.ssm_n_group;
            const int64_t n_v_heads  = hparams.ssm_dt_rank;
            const int64_t key_dim    = head_k_dim * n_k_heads;
            const int64_t value_dim  = head_v_dim * n_v_heads;

            // both Qwen 3 Next and Qwen 3.5 support n_v_heads > n_k_heads but the broadcasting pattern is different:
            //   - Qwen 3 Next: [k0_v0, k0_v1, k1_v2, k1_v3] (this is the default split pattern)
            //   - Qwen 3.5:    [k0_v0, k1_v1, k0_v2, k1_v3] (needs segmenting of V on the scale of K to get the correct pattern)
            if (ud->model->arch == LLM_ARCH_QWEN3NEXT) {
                if (std::regex_match(tensor_name, pattern_qkv_weight) || std::regex_match(tensor_name, pattern_ssm_conv1d)) {
                    GGML_ASSERT(tensor->ne[axis] == 2*key_dim + value_dim);
                    return {{key_dim, 2}, {value_dim, 1}};
                }
                if (std::regex_match(tensor_name, pattern_r_cache)) {
                    // the replay layouts need the Qwen 3.5 pattern, llama_context keeps Qwen 3 Next on snapshots
                    GGML_ASSERT(tensor->ne[axis] == (2*key_dim + value_dim) * (hparams.ssm_d_conv - 1));
                    return {{key_dim * (hparams.ssm_d_conv - 1), 2}, {value_dim * (hparams.ssm_d_conv - 1), 1}};
                }
            } else {
                const int64_t head_ratio = n_v_heads / n_k_heads;
                if (std::regex_match(tensor_name, pattern_qkv_weight) && tensor->ne[axis] == 2*key_dim + 2*value_dim) {
                    // EXL3 fused GDN projection [in_proj_qkv | in_proj_z] (attn_gate absent): z is split like v
                    return {{key_dim, 2 + 2*head_ratio}};
                }
                if (std::regex_match(tensor_name, pattern_qkv_gate_weight)) {
                    GGML_ASSERT(tensor->ne[axis] == 2*key_dim + 2*value_dim);
                    return {{key_dim, 2 + 2*head_ratio}};
                }
                if (std::regex_match(tensor_name, pattern_ssm_beta_alpha_cat)) {
                    GGML_ASSERT(tensor->ne[axis] == 2*n_v_heads);
                    return {{n_k_heads, 2*head_ratio}};
                }
                if (std::regex_match(tensor_name, pattern_qkv_weight) || std::regex_match(tensor_name, pattern_ssm_conv1d)) {
                    GGML_ASSERT(tensor->ne[axis] == 2*key_dim + value_dim);
                    return {{key_dim, 2 + head_ratio}};
                }
                if ((hparams.is_recr(il) && std::regex_match(tensor_name, pattern_attn_gate_weight)) || std::regex_match(tensor_name, pattern_ssm_out_weight)) {
                    return {{key_dim, head_ratio}};
                }
                if (std::regex_match(tensor_name, pattern_ssm_dt) || std::regex_match(tensor_name, pattern_ssm_a) ||
                        std::regex_match(tensor_name, pattern_ssm_alpha) || std::regex_match(tensor_name, pattern_ssm_beta)) {
                    return {{n_k_heads, head_ratio}};
                }
                if (std::regex_match(tensor_name, pattern_r_cache)) {
                    const int64_t n_conv_ch = 2*key_dim + value_dim;
                    if (tensor->ne[axis] != n_conv_ch * (hparams.ssm_d_conv - 1)) {
                        // replay: [channels, window + pending] per cell, every column is a q, k, v block
                        GGML_ASSERT(tensor->ne[axis] % n_conv_ch == 0);
                        return {{key_dim, uint32_t((2 + head_ratio) * (tensor->ne[axis] / n_conv_ch))}};
                    }
                    return {{key_dim * (hparams.ssm_d_conv - 1), 2 + head_ratio}};
                }
                if (std::regex_match(tensor_name, pattern_s_cache)) {
                    return {{n_k_heads * head_v_dim * head_v_dim, head_ratio}};
                }
                // replay pending inputs, per token: k [S_k, H_k], v [S_v, H_v], then the gates and betas [H_v]
                if (std::regex_match(tensor_name, pattern_spk_cache) || std::regex_match(tensor_name, pattern_spv_cache)) {
                    GGML_ASSERT(tensor->ne[axis] % key_dim == 0);
                    return {{key_dim, uint32_t(tensor->ne[axis] / key_dim)}};
                }
                if (std::regex_match(tensor_name, pattern_spgb_cache)) {
                    GGML_ASSERT(tensor->ne[axis] % n_k_heads == 0);
                    return {{n_k_heads, uint32_t(tensor->ne[axis] / n_k_heads)}};
                }
            }

            // the FFN is the same for Qwen 3 Next and Qwen 3.5:
            if (std::regex_match(tensor_name, pattern_ffn_gate_up_weight)) {
                const int64_t n_ff_exp = hparams.n_ff_exp(il);
                GGML_ASSERT(tensor->ne[axis] == 2*n_ff_exp);
                return {{n_ff_exp, 2}};
            }
            if (std::regex_match(tensor_name, pattern_ffn_up_weight) && tensor->ne[axis] == 2*hparams.n_ff(il)) {
                // EXL3 fused dense FFN [ffn_gate | ffn_up] (ffn_gate absent)
                return {{hparams.n_ff(il), 2}};
            }
            return {{tensor->ne[axis], 1}};
        }

        if (std::regex_match(tensor_name, pattern_qkv_weight) || std::regex_match(tensor_name, pattern_qkv_bias)) {
            const int64_t n_embd_q = hparams.n_head(il) * hparams.n_embd_head_k(il);
            const int64_t n_embd_k = hparams.n_embd_k_gqa(il);
            const int64_t n_embd_v = hparams.n_embd_v_gqa(il);
            GGML_ASSERT(tensor->ne[axis] == n_embd_q + n_embd_k + n_embd_v);
            if (n_embd_k == n_embd_v) {
                return {{n_embd_q, 1}, {n_embd_k, 2}};
            }
            // uneven K/V head sizes (e.g. MiMo d_k=192 d_v=128): split K and V as separate
            // segments so each device gets whole heads of both
            return {{n_embd_q, 1}, {n_embd_k, 1}, {n_embd_v, 1}};
        }
        if (std::regex_match(tensor_name, pattern_ffn_up_weight) || std::regex_match(tensor_name, pattern_ffn_up_bias)) {
            const int64_t n_ff = hparams.n_ff(il);
            // some models such as Phi 3 have fused up + gate tensors named "up" tensors, which need to be segmented
            if (tensor->ne[axis] == 2*n_ff) {
                return {{n_ff, 2}};
            }
            return {{tensor->ne[axis], 1}};
        }
        if (std::regex_match(tensor_name, pattern_ffn_gate_up_weight)) {
            const int64_t n_ff_exp = hparams.n_ff_exp(il);
            GGML_ASSERT(tensor->ne[axis] == 2*n_ff_exp);
            return {{n_ff_exp, 2}};
        }
        return {{tensor->ne[axis], 1}};
    };

    // AI+ weights (ggml.h) put extra constraints on a tensor-split slice, in elements along the split axis:
    //   - AITk tiles (32 x 512 chunks): K slices in whole 1024-K row-scale blocks (the kernels need K % 1024 == 0); M slices
    //     in whole 1024-row groups, because every 32 row tiles carry one full copy of the column scales and the kernels
    //     read them from rows 0..1023 of the slice (M >= 1024).
    //   - unit / U2 / AIF types (16-row units): M slices in whole 16-row units; K slices in whole blocks and whole rotation
    //     blocks (H256 when K % 256 == 0, so a slice must keep K % 256 == 0; an H128 tensor cannot be K-split safely).
    // The constraint must hold for every tensor of a split group (FFN, linear attention, attention), so it is folded into
    // the group granularity below. LLAMA_SM_TENSOR_AI_GRAN=0 turns this off (old behaviour, aborts in the AIT kernels).
    static const bool ai_gran_on = [] { const char * e = getenv("LLAMA_SM_TENSOR_AI_GRAN"); return !(e && e[0] == '0'); }();
    auto ai_split_req = [&](const ggml_tensor * t, int axis) -> int64_t {
        if (!ai_gran_on || t == nullptr) {
            return 1;
        }
        const ggml_type type = t->type;
        if (ggml_ait_rate(type) != 0) {
            return 1024;
        }
        if (type == GGML_TYPE_AIF25_V3 || type == GGML_TYPE_AIF25_V3_128) {
            return axis == 1 ? 16 : (type == GGML_TYPE_AIF25_V3 ? 256 : 128);
        }
        if (type == GGML_TYPE_AIF35_V3 || type == GGML_TYPE_AIF35_V3_128) {
            return axis == 1 ? 16 : (type == GGML_TYPE_AIF35_V3 ? 256 : 128);
        }
        // rotated 8-bit formats: a K slice must hold whole rotation blocks.
        //   AI8H: 16-row slabs on M; on K the rotation is H256 when K % 256 == 0, else H128, chosen from the slice's own K
        //   (same rule as the AI4 branch below), so a K slice must keep K % 256 == 0, and an H128 tensor stays whole.
        //   ConvRot Q8_CR/Q5_CR/Q6_CR: rows rotated in groups of QK8_CR = 256 along K.
        // Other axes (3-D group/head splits) carry no rotation constraint.
        if (type == GGML_TYPE_AI8H) {
            if (axis == 1) {
                return 16;
            }
            if (axis != 0) {
                return 1;
            }
            return t->ne[0] % 256 != 0 ? t->ne[0] : 256;
        }
        if (type == GGML_TYPE_S4G64) {
            return axis == 1 ? 16 : (axis == 0 ? 64 : 1);
        }
        if (type == GGML_TYPE_Q8_CR || type == GGML_TYPE_Q5_CR || type == GGML_TYPE_Q6_CR) {
            return axis == 0 ? 256 : 1;
        }
        if (ggml_ai4_rate(type) != 0 || type == GGML_TYPE_AIF25_U || type == GGML_TYPE_AIF25_U2 || type == GGML_TYPE_AIF175_U2 ||
                type == GGML_TYPE_AIF25_U2_512 || type == GGML_TYPE_AIT5V_U2_512 || type == GGML_TYPE_AIT4V_U2_512 || type == GGML_TYPE_AI65NL ||
                type == GGML_TYPE_AIT2V || type == GGML_TYPE_AIT25V || type == GGML_TYPE_AIT3V || type == GGML_TYPE_AIT35V ||
                type == GGML_TYPE_AIT175V || type == GGML_TYPE_AIT3V2 || type == GGML_TYPE_AIT35V2 || type == GGML_TYPE_AIT25V2 || type == GGML_TYPE_AIT1V_T2B) {
            if (axis == 1) {
                return 16;
            }
            if (t->ne[0] % 256 != 0) {
                return t->ne[0]; // H128 rotation: a slice with K % 256 == 0 would switch to H256, keep it whole
            }
            return std::lcm<int64_t>(256, ggml_blck_size(type));
        }
        return 1;
    };
    auto ai_layer_req = [&](uint32_t il, std::initializer_list<std::pair<const char *, int>> names) -> int64_t {
        int64_t req = 1;
        for (const auto & [name, axis] : names) {
            req = std::lcm(req, ai_split_req(ud->model->get_tensor(("blk." + std::to_string(il) + "." + name).c_str()), axis));
        }
        return req;
    };
    // standard attention: the smallest number of KV heads per split unit that meets the AI+ constraints of every
    // attention tensor of the layer (the Q rows are counted without a Q gate, which is stricter)
    auto ai_attn_heads = [&](uint32_t il) -> int64_t {
        if (!ai_gran_on || hparams.is_recr(il) || hparams.n_head_kv(il) == 0) {
            return 1;
        }
        const int64_t hd_k = hparams.n_embd_head_k(il), hd_v = hparams.n_embd_head_v(il), n_gqa = hparams.n_gqa(il);
        const std::pair<const char *, int64_t> rows[] = {   // tensor, elements per KV head along its split axis
            {"attn_q.weight", n_gqa*hd_k}, {"attn_k.weight", hd_k}, {"attn_v.weight", hd_v}, {"attn_qkv.weight", hd_k},
            {"attn_output.weight", n_gqa*hd_v},
        };
        int64_t h = 1;
        for (const auto & [name, per_head] : rows) {
            const ggml_tensor * t = ud->model->get_tensor(("blk." + std::to_string(il) + "." + name).c_str());
            const int64_t req = ai_split_req(t, std::string(name) == "attn_output.weight" ? 0 : 1);
            h = std::lcm(h, req / std::gcd(req, per_head));
        }
        return h;
    };
    // LLAMA_TSPLIT_SJKV_HEADS / LLAMA_TSPLIT_MTP_SJKV_HEADS: a trunk or built-in MTP full-attention layer of an
    // SJ-KVaRN model keeps its attention split by KV heads when every device gets the same whole number of AI+ head
    // units (the descriptor carries one per-device head count)
    const bool sjkv_enabled     = llama_tsplit_sjkv_heads_enabled(*ud->model);
    const bool sjkv_mtp_enabled = llama_tsplit_mtp_sjkv_heads_enabled(*ud->model);
    auto sjkv_heads = [&](uint32_t il) -> bool {
        // the Gemma 4 assistant is all nextn layers (n_layer() == 0): its attention layers count up to n_layer_all
        const uint32_t n_layer_sjkv = ud->model->arch == LLM_ARCH_GEMMA4_ASSISTANT ? hparams.n_layer_all : hparams.n_layer();
        const bool is_mtp_nextn = ud->model->arch != LLM_ARCH_GEMMA4_ASSISTANT &&
                il >= hparams.n_layer() && il < hparams.n_layer_all;
        if (!ud->sj_kvarn || ud->n_devices < 2 || hparams.is_recr(il) || hparams.n_head_kv(il) == 0) {
            return false;
        }
        if (is_mtp_nextn) {
            if (!sjkv_mtp_enabled) {
                return false;
            }
        } else if (!sjkv_enabled || il >= n_layer_sjkv) {
            return false;
        }
        // Every full-attention layer in this group (trunk or built-in MTP nextn) must sit on the -sm tensor Meta
        // device (keeps partial -ngl on the replicated path and prevents reused-KV source/consumer split mismatches),
        // and every layer in the same KV cache class (SWA vs global) must share one KV head count.
        const uint32_t jl_lo = is_mtp_nextn ? hparams.n_layer() : 0;
        const uint32_t jl_hi = is_mtp_nextn ? hparams.n_layer_all : n_layer_sjkv;
        for (uint32_t jl = jl_lo; jl < jl_hi; ++jl) {
            if (!hparams.is_recr(jl) && hparams.n_head_kv(jl) > 0) {
                ggml_backend_dev_t dev_jl = ud->model->dev_layer(jl);
                if (!dev_jl || ggml_backend_dev_type(dev_jl) != GGML_BACKEND_DEVICE_TYPE_META) {
                    return false;
                }
                if (hparams.is_swa(jl) == hparams.is_swa(il) &&
                        hparams.n_head_kv(jl) != hparams.n_head_kv(il)) {
                    return false;
                }
            }
        }
        // Reused-KV layers (e.g. Gemma 4 E-series shared_kv_layers) must agree with both their own Q/O and
        // their KV source layer's AI+ head granularity so split Q never reads replicated K/V.
        const uint32_t il_src = hparams.kv_source(il);
        const int64_t req_heads = il_src != il ? std::lcm(ai_attn_heads(il), ai_attn_heads(il_src)) : ai_attn_heads(il);
        if (int64_t(hparams.n_head_kv(il)) % (req_heads * int64_t(ud->n_devices)) != 0) {
            return false;
        }
        if (hparams.n_embd_head_k(il) == 128) {
            return false; // SJKV128: 128-wide heads live in the cache as head pairs, which must not straddle two devices
        }
        if (const float * ts = ud->model->tensor_split(); ts != nullptr) {
            for (size_t j = 1; j < ud->n_devices; j++) {
                if (ts[j] != ts[0]) {
                    return false; // uneven -ts: per-device head counts would differ
                }
            }
        }
        return true;
    };

    // NemoChonk GDP head-split unit (default h_unit=4 heads so Dv*4=256 satisfies AI65NL K-alignment on attn_output).
    auto nc_gdp_h_unit = [&](uint32_t il) -> int64_t {
        const int64_t H  = hparams.ssm_n_group;
        const int64_t D  = hparams.ssm_d_state;
        const int64_t Dv = H > 0 ? hparams.ssm_d_inner / H : 0;
        if (H <= 0 || Dv <= 0) {
            return 1;
        }
        int64_t h_unit = 4;
        const ggml_tensor * wo = ud->model->get_tensor(("blk." + std::to_string(il) + ".attn_output.weight").c_str());
        if (wo != nullptr) {
            const int64_t blck_wo = ggml_blck_size(wo->type);
            h_unit = std::lcm(h_unit, blck_wo / std::gcd(blck_wo, Dv));
        }
        if (ai_gran_on) {
            const std::pair<const char *, std::pair<int, int64_t>> weights[] = {
                {"attn_q.weight",      {1, D}},
                {"attn_k.weight",      {1, D}},
                {"attn_v.weight",      {1, Dv}},
                {"attn_gate.weight",   {1, Dv}},
                {"attn_output.weight", {0, Dv}},
                {"ssm_alpha.weight",   {1, 1}},
                {"ssm_beta.weight",    {1, 1}},
            };
            for (const auto & w : weights) {
                const ggml_tensor * t = ud->model->get_tensor(("blk." + std::to_string(il) + "." + w.first).c_str());
                const int64_t req = ai_split_req(t, w.second.first);
                if (req > 1) {
                    h_unit = std::lcm(h_unit, req / std::gcd(req, w.second.second));
                }
            }
        }
        return h_unit;
    };

    auto get_split_granularity = [&](int64_t blck_size, uint32_t il, const std::vector<std::pair<int64_t, uint32_t>> & segments) -> std::vector<int64_t> {
        // for better performance it may make sense to round up blck_size to a higher power of 2 so that more efficient kernels can be used
        if (is_nemochonk && hparams.is_recr(il)) {
            const int64_t H      = hparams.ssm_n_group;
            const int64_t D      = hparams.ssm_d_state;
            const int64_t Dv     = hparams.ssm_d_inner / H;
            const int64_t R      = hparams.ssm_householder_count;
            const int64_t k_hist = hparams.ssm_d_conv - 1;
            const int64_t h_unit = nc_gdp_h_unit(il);
            if (std::regex_match(tensor_name, pattern_q_weight)) {
                return {h_unit * D};
            }
            if (std::regex_match(tensor_name, pattern_kv_weight)) {
                return {tensor_name.find("attn_k.") != std::string::npos ? h_unit * D : h_unit * Dv};
            }
            if (std::regex_match(tensor_name, pattern_attn_gate_weight) ||
                    std::regex_match(tensor_name, pattern_attn_out_weight) ||
                    std::regex_match(tensor_name, pattern_ssm_norm)) {
                return {h_unit * Dv};
            }
            if (std::regex_match(tensor_name, pattern_ssm_alpha) ||
                    std::regex_match(tensor_name, pattern_ssm_beta) ||
                    std::regex_match(tensor_name, pattern_ssm_dt) ||
                    std::regex_match(tensor_name, pattern_ssm_a)) {
                return {h_unit};
            }
            if (std::regex_match(tensor_name, pattern_ssm_conv1d)) {
                GGML_ASSERT(segments.size() == 2);
                return {h_unit * D, h_unit * Dv};
            }
            if (std::regex_match(tensor_name, pattern_r_cache)) {
                GGML_ASSERT(segments.size() == 2);
                return {k_hist * h_unit * D, k_hist * h_unit * Dv};
            }
            if (std::regex_match(tensor_name, pattern_s_cache)) {
                GGML_ASSERT(tensor->ne[0] % H == 0);
                return {h_unit * (tensor->ne[0] / H)};
            }
            if (std::regex_match(tensor_name, pattern_gdp_tape_cache)) {
                const int64_t tape_head = ggml_gdp_tapefold_tape_elems_per_tok(1, D, Dv, R);
                return {h_unit * tape_head};
            }
            if (std::regex_match(tensor_name, pattern_gdp_params_cache)) {
                GGML_ASSERT(segments.size() == 2);
                return {h_unit * Dv, h_unit};
            }
        } else if (is_glm5_next && hparams.is_recr(il)) {
            // KDA, each device holds whole heads
            const int64_t head_dim        = hparams.n_embd_head_kda;
            const int64_t blck_size_perf  = std::lcm(blck_size, 128);
            const int64_t granularity_qkv = std::lcm(blck_size_perf, head_dim);
            if (std::regex_match(tensor_name, pattern_q_weight) || std::regex_match(tensor_name, pattern_kv_weight) ||
                    std::regex_match(tensor_name, pattern_kda_conv1d) || std::regex_match(tensor_name, pattern_kda_gate_b) ||
                    std::regex_match(tensor_name, pattern_ssm_dt) || std::regex_match(tensor_name, pattern_attn_out_weight)) {
                return {granularity_qkv};
            }
            if (std::regex_match(tensor_name, pattern_ssm_a) || std::regex_match(tensor_name, pattern_ssm_beta)) {
                return {granularity_qkv / head_dim};
            }
            if (std::regex_match(tensor_name, pattern_r_cache)) {
                // replay: channels first, each segment is a single conv column
                const int64_t conv_state_size = (hparams.ssm_d_conv - 1) * hparams.n_head(il) * head_dim;
                const bool    replay          = tensor->ne[0] != 3*conv_state_size;
                return std::vector<int64_t>(segments.size(), granularity_qkv * (replay ? 1 : hparams.ssm_d_conv - 1));
            }
            if (std::regex_match(tensor_name, pattern_spk_cache) || std::regex_match(tensor_name, pattern_spv_cache) ||
                    std::regex_match(tensor_name, pattern_spgb_cache)) {
                return std::vector<int64_t>(segments.size(), granularity_qkv);
            }
            if (std::regex_match(tensor_name, pattern_s_cache)) {
                return {granularity_qkv * head_dim};
            }
        } else if (is_glm5_next) {
            // MLA, each device holds whole heads
            // an even number of heads per device, the HIP tile FA kernel for D=512 needs an even GQA ratio
            const int64_t granularity_head = std::lcm(std::lcm(hparams.n_embd_head_v_mla(), blck_size) / hparams.n_embd_head_v_mla(), int64_t(2));
            if (std::regex_match(tensor_name, pattern_attn_q_b_weight)) {
                return {granularity_head * hparams.n_embd_head_k_mla()};
            }
            if (std::regex_match(tensor_name, pattern_attn_kv_b_weight)) {
                return {granularity_head};
            }
            if (std::regex_match(tensor_name, pattern_attn_out_weight)) {
                return {granularity_head * hparams.n_embd_head_v_mla()};
            }
        } else if (hparams.is_recr(il)) {
            // linear attention
            const int64_t head_dim        = hparams.ssm_d_state;
            const int64_t blck_size_perf  = std::lcm(std::lcm(blck_size, int64_t(128)), ai_layer_req(il,
                {{"attn_qkv.weight", 1}, {"attn_gate.weight", 1}, {"attn_qkv_gate.weight", 1}, {"ssm_out.weight", 0}}));
            const int64_t granularity_qkv = std::lcm(blck_size_perf, head_dim);
            if (std::regex_match(tensor_name, pattern_qkv_weight) || std::regex_match(tensor_name, pattern_attn_gate_weight) ||
                    std::regex_match(tensor_name, pattern_ssm_conv1d) || std::regex_match(tensor_name, pattern_ssm_out_weight) ||
                    std::regex_match(tensor_name, pattern_qkv_gate_weight)) {
                return std::vector<int64_t>(segments.size(), granularity_qkv);
            }
            if (std::regex_match(tensor_name, pattern_ssm_dt) || std::regex_match(tensor_name, pattern_ssm_a) ||
                    std::regex_match(tensor_name, pattern_ssm_alpha) || std::regex_match(tensor_name, pattern_ssm_beta) ||
                    std::regex_match(tensor_name, pattern_ssm_beta_alpha_cat)) {
                return std::vector<int64_t>(segments.size(), granularity_qkv / head_dim);
            }
            if (std::regex_match(tensor_name, pattern_ssm_beta_alpha)) {
                return std::vector<int64_t>(segments.size(), 2 * (granularity_qkv / head_dim));
            }
            if (std::regex_match(tensor_name, pattern_r_cache)) {
                // replay: [channels, window + pending], each segment is a single conv column
                const int64_t n_conv_ch = 2*hparams.ssm_n_group*hparams.ssm_d_state + hparams.ssm_d_inner;
                const bool    replay    = tensor->ne[0] != n_conv_ch * (hparams.ssm_d_conv - 1);
                return std::vector<int64_t>(segments.size(), granularity_qkv * (replay ? 1 : hparams.ssm_d_conv - 1));
            }
            if (std::regex_match(tensor_name, pattern_s_cache)) {
                return std::vector<int64_t>(segments.size(), granularity_qkv * head_dim);
            }
            if (std::regex_match(tensor_name, pattern_spk_cache) || std::regex_match(tensor_name, pattern_spv_cache)) {
                return std::vector<int64_t>(segments.size(), granularity_qkv);
            }
            if (std::regex_match(tensor_name, pattern_spgb_cache)) {
                return std::vector<int64_t>(segments.size(), granularity_qkv / head_dim);
            }
        } else {
            // regular attention
            const uint32_t n_gqa    = hparams.n_gqa(il);
            const uint32_t n_embd_q = n_gqa * hparams.n_embd_head_k(il);

            // to handle head sizes like 80, only increase granularity while it doesn't cause underutilization
            int64_t blck_size_perf = blck_size;
            while (blck_size_perf < 128 && blck_size_perf*ud->n_devices < n_embd_q) {
                blck_size_perf *= 2;
            }
            const int64_t ai_h = ai_attn_heads(il);
            if (ai_h > 1) {
                blck_size_perf = std::lcm(blck_size_perf, ai_h*int64_t(n_embd_q));
            }

            const int64_t granularity_q    = std::lcm(n_embd_q, blck_size_perf);
            // gated Q (Q and gate interleaved per head): twice the Q unit, so the gated Q keeps the same KV-head groups as
            // K/V. With an AI+ head unit the old lcm(2*n_embd_q, blck_size_perf) can be half the K/V groups (h even).
            const int64_t granularity_qg   = ai_h > 1 ? 2*granularity_q : std::lcm(2*int64_t(n_embd_q), blck_size_perf);
            const int64_t granularity_head = granularity_q / hparams.n_embd_head_k(il); // for tensors with one value per head
            if (std::regex_match(tensor_name, pattern_attn_gate_bias) ||
                std::regex_match(tensor_name, pattern_lsa_lse)) {
                GGML_ASSERT(segments.size() == 1);
                return {granularity_head};
            }
            if (std::regex_match(tensor_name, pattern_attn_sinks)) {
                GGML_ASSERT(segments.size() == 1);
                if (is_dsv4) {
                    return {hparams.n_head(il) / hparams.dsv4_o_group_count};
                }
                return {granularity_head};
            }

            if (is_dsv4) {
                if (std::regex_match(tensor_name, pattern_attn_q_b_weight)) {
                    GGML_ASSERT(segments.size() == 1);
                    // the grouped output projection requires each device to hold whole groups of heads
                    const int64_t n_head_group = hparams.n_head(il) / hparams.dsv4_o_group_count;
                    return {n_head_group * hparams.n_embd_head_k(il)};
                }
                if (std::regex_match(tensor_name, pattern_attn_out_a_weight)) {
                    GGML_ASSERT(segments.size() == 1);
                    return {1};
                }
                if (std::regex_match(tensor_name, pattern_attn_out_b_weight)) {
                    GGML_ASSERT(segments.size() == 1);
                    // the boundaries must align with wo_a's per-group split, so quant blocks must not straddle groups
                    GGML_ASSERT(hparams.dsv4_o_lora_rank % blck_size == 0);
                    return {hparams.dsv4_o_lora_rank};
                }
            }
            if (std::regex_match(tensor_name, pattern_q_weight) || std::regex_match(tensor_name, pattern_q_bias)) {
                GGML_ASSERT(segments.size() == 1);
                // some models have Q gate tensors, for those cases the granularity needs to be doubled:
                // TODO: deduplicate condition [TAG_SPLIT_QGATE_QWEN]
                if (ud->model->arch == LLM_ARCH_QWEN3NEXT || ud->model->graph_family() == LLM_ARCH_QWEN35 || ud->model->graph_family() == LLM_ARCH_QWEN35MOE || ud->model->arch == LLM_ARCH_CLEF || ud->model->arch == LLM_ARCH_CLOVER_MOE ||
                        ud->model->graph_family() == LLM_ARCH_QWEN4EXP) {
                    return {granularity_qg};
                }
                return {granularity_q};
            }
            if (std::regex_match(tensor_name, pattern_attn_out_weight)) {
                GGML_ASSERT(segments.size() == 1);
                return {granularity_head * hparams.n_embd_head_v(il)};
            }
            if (std::regex_match(tensor_name, pattern_attn_gate_weight)) {
                GGML_ASSERT(segments.size() == 1);
                if (tensor->ne[1] == hparams.n_head(il)) {
                    return {granularity_head};
                }
                return {granularity_q};
            }

            const int64_t granularity_kv = granularity_q / n_gqa;
            // the V head size can differ from the K head size (e.g. MiMo d_k=192 d_v=128):
            // align V tensors to whole V heads at the same head-index scale as Q and K so all
            // three stay in lockstep per device
            const int64_t granularity_v  = (granularity_kv / hparams.n_embd_head_k(il)) * hparams.n_embd_head_v(il);
            if (std::regex_match(tensor_name, pattern_kv_weight) ||
                std::regex_match(tensor_name, pattern_v_exps_weight) ||
                std::regex_match(tensor_name, pattern_kv_bias) ||
                std::regex_match(tensor_name, pattern_kv_cache) ||
                std::regex_match(tensor_name, pattern_lsa_map) ||
                std::regex_match(tensor_name, pattern_lsa_mean)) {
                GGML_ASSERT(segments.size() == 1);
                const bool is_v = tensor_name.find("attn_v") != std::string::npos ||
                    tensor_name.find("cache_v") != std::string::npos ||
                    tensor_name.find("lsa_vmean_") != std::string::npos ||
                    tensor_name.find("lsa_vring_") != std::string::npos;
                return {is_v ? granularity_v : granularity_kv};
            }
            if (std::regex_match(tensor_name, pattern_sj_body)) {
                // whole KV-head units of records: the heads of one cache_k unit times the record bytes per head
                GGML_ASSERT(segments.size() == 1 && tensor->ne[0] % hparams.n_head_kv(il) == 0);
                return {(granularity_kv / hparams.n_embd_head_k(il)) * (tensor->ne[0] / hparams.n_head_kv(il))};
            }
            if (std::regex_match(tensor_name, pattern_qkv_weight) || std::regex_match(tensor_name, pattern_qkv_bias)) {
                // fused full attention layers need Q gate tensors handled like above:
                // TODO: deduplicate condition [TAG_SPLIT_QGATE_QWEN]
                if (ud->model->arch == LLM_ARCH_QWEN3NEXT || ud->model->graph_family() == LLM_ARCH_QWEN35 || ud->model->graph_family() == LLM_ARCH_QWEN35MOE || ud->model->arch == LLM_ARCH_CLEF || ud->model->arch == LLM_ARCH_CLOVER_MOE ||
                        ud->model->graph_family() == LLM_ARCH_QWEN4EXP) {
                    return {granularity_qg, granularity_kv};
                }
                if (segments.size() == 3) {
                    // uneven K/V head sizes: per-segment granularity, V aligned to whole V heads
                    return {granularity_q, granularity_kv, granularity_v};
                }
                GGML_ASSERT(segments.size() == 2);
                return {granularity_q, granularity_kv};
            }
        }

        // FFN
        const bool is_shexp =
                std::regex_match(tensor_name, pattern_ffn_up_shexp_weight) ||
                std::regex_match(tensor_name, pattern_ffn_gate_shexp_weight) ||
                std::regex_match(tensor_name, pattern_ffn_down_shexp_weight);
        const bool is_exps =
                (std::regex_match(tensor_name, pattern_ffn_up_weight) ||
                 std::regex_match(tensor_name, pattern_ffn_up_bias) ||
                 std::regex_match(tensor_name, pattern_ffn_gate_weight) ||
                 std::regex_match(tensor_name, pattern_ffn_gate_bias) ||
                 std::regex_match(tensor_name, pattern_ffn_gate_up_weight) ||
                 std::regex_match(tensor_name, pattern_ffn_down_weight)) &&
                (tensor_name.find("_exps.") != std::string::npos ||
                 tensor_name.find("_exps_hot.") != std::string::npos ||
                 tensor_name.find("_exps_cold.") != std::string::npos ||
                 tensor_name.find("_exps_b") != std::string::npos);
        if (is_shexp ||
                std::regex_match(tensor_name, pattern_ffn_up_weight) || std::regex_match(tensor_name, pattern_ffn_up_bias) ||
                std::regex_match(tensor_name, pattern_ffn_gate_weight) || std::regex_match(tensor_name, pattern_ffn_gate_bias) ||
                std::regex_match(tensor_name, pattern_ffn_gate_up_weight) ||
                std::regex_match(tensor_name, pattern_ffn_down_weight)) {
            // [INKTSPLIT] R9: Inkling 2 Mini has n_ff_exp = 1152 = 2 x 576 (NVFP4 blck_size = 64).
            // The generic 128-col perf floor forces an uneven 512 | 640 cut (making the 512 card wait at every
            // AllReduce and sizing MoE cache slots for 640). Every NVFP4 kernel on the Inkling path (A1 fused
            // decode/verify, A2 prefill nk-pf-mm with GGML_CUDA_NVFP4PF_SPLIT=1, stock MMVQ, stock MMQ) accepts
            // K = 576 (% 64 == 0), so use 64-col granularity for Inkling NVFP4 routed experts to get a balanced
            // 576 | 576 split; AI+/EXL3/other formats still enforce 128 via blck_size / ai_layer_req.
            const ggml_tensor * ink_dn = is_inkling2 ? ud->model->get_tensor(("blk." + std::to_string(il) + ".ffn_down_exps.weight").c_str()) : nullptr;
            const ggml_tensor * ink_gu = is_inkling2 ? ud->model->get_tensor(("blk." + std::to_string(il) + ".ffn_gate_up_exps.weight").c_str()) : nullptr;
            const bool ink_nvfp4_64 = is_inkling2 && ink_dn != nullptr && ink_dn->type == GGML_TYPE_NVFP4 &&
                (ink_gu == nullptr || ink_gu->type == GGML_TYPE_NVFP4);
            // Isolate AI+ layer granularity per FFN group so a wide-block shared expert (e.g. AIT4_U2_512 on a 512-dim
            // shexp) cannot inflate the granularity requirement of routed or dense FFN projections.
            const int64_t ffn_ai_req = is_shexp
                ? ai_layer_req(il, {{"ffn_gate_shexp.weight", 1}, {"ffn_up_shexp.weight", 1}, {"ffn_down_shexp.weight", 0}})
                : is_exps
                ? ai_layer_req(il, {
                    {"ffn_gate_exps.weight", 1}, {"ffn_up_exps.weight", 1}, {"ffn_gate_up_exps.weight", 1}, {"ffn_down_exps.weight", 0},
                    {"ffn_gate_exps_hot.weight", 1}, {"ffn_up_exps_hot.weight", 1}, {"ffn_gate_up_exps_hot.weight", 1}, {"ffn_down_exps_hot.weight", 0},
                    {"ffn_gate_exps_cold.weight", 1}, {"ffn_up_exps_cold.weight", 1}, {"ffn_gate_up_exps_cold.weight", 1}, {"ffn_down_exps_cold.weight", 0},
                    {"ffn_gate_exps_b0.weight", 1}, {"ffn_up_exps_b0.weight", 1}, {"ffn_gate_up_exps_b0.weight", 1}, {"ffn_down_exps_b0.weight", 0},
                    {"ffn_gate_exps_b1.weight", 1}, {"ffn_up_exps_b1.weight", 1}, {"ffn_gate_up_exps_b1.weight", 1}, {"ffn_down_exps_b1.weight", 0},
                    {"ffn_gate_exps_b2.weight", 1}, {"ffn_up_exps_b2.weight", 1}, {"ffn_gate_up_exps_b2.weight", 1}, {"ffn_down_exps_b2.weight", 0},
                    {"ffn_gate_exps_b3.weight", 1}, {"ffn_up_exps_b3.weight", 1}, {"ffn_gate_up_exps_b3.weight", 1}, {"ffn_down_exps_b3.weight", 0},
                    {"ffn_gate_exps_b4.weight", 1}, {"ffn_up_exps_b4.weight", 1}, {"ffn_gate_up_exps_b4.weight", 1}, {"ffn_down_exps_b4.weight", 0},
                    {"ffn_gate_exps_b5.weight", 1}, {"ffn_up_exps_b5.weight", 1}, {"ffn_gate_up_exps_b5.weight", 1}, {"ffn_down_exps_b5.weight", 0},
                    {"ffn_gate_exps_b6.weight", 1}, {"ffn_up_exps_b6.weight", 1}, {"ffn_gate_up_exps_b6.weight", 1}, {"ffn_down_exps_b6.weight", 0},
                    {"ffn_gate_exps_b7.weight", 1}, {"ffn_up_exps_b7.weight", 1}, {"ffn_gate_up_exps_b7.weight", 1}, {"ffn_down_exps_b7.weight", 0},
                  })
                : ai_layer_req(il, {{"ffn_gate.weight", 1}, {"ffn_up.weight", 1}, {"ffn_gate_up.weight", 1}, {"ffn_down.weight", 0}});
            const int64_t blck_size_perf = std::lcm(std::lcm(blck_size, ink_nvfp4_64 ? int64_t(64) : int64_t(128)), ffn_ai_req);
            GGML_ASSERT(segments.size() == 1);
            return {blck_size_perf};
        }

        if (ud->model->arch == LLM_ARCH_STEP35 || ud->model->arch == LLM_ARCH_LAGUNA) {
            GGML_ASSERT(segments.size() == 1);
            if (std::regex_match(tensor_name, pattern_attn_gate_weight)) {
                return {hparams.n_head(il) / hparams.n_head_kv(il)};
            }
        }

        // everything else
        GGML_ASSERT(segments.size() == 1);
        return {1};
    };

    ggml_backend_meta_split_state split_state;
    memset(&split_state, 0, sizeof(split_state));
    tensor_config tc = get_tensor_config();

    const bool arch_splits_attention_by_kv_group =
            ud->model->arch == LLM_ARCH_QWEN3NEXT ||
            ud->model->graph_family() == LLM_ARCH_QWEN35     ||
            ud->model->graph_family() == LLM_ARCH_QWEN35MOE  ||
            ud->model->graph_family() == LLM_ARCH_QWEN4EXP   ||
            ud->model->graph_family() == LLM_ARCH_GEMMA4     ||
            ud->model->arch == LLM_ARCH_GEMMA4_ASSISTANT;
    const bool is_attention_tensor =
            std::regex_match(tensor_name, pattern_q_weight)        ||
            std::regex_match(tensor_name, pattern_kv_weight)       ||
            std::regex_match(tensor_name, pattern_qkv_weight)      ||
            std::regex_match(tensor_name, pattern_q_bias)          ||
            std::regex_match(tensor_name, pattern_kv_bias)         ||
            std::regex_match(tensor_name, pattern_qkv_bias)        ||
            std::regex_match(tensor_name, pattern_qk_norm)         ||
            std::regex_match(tensor_name, pattern_kv_cache)        ||
            std::regex_match(tensor_name, pattern_attn_sinks)      ||
            std::regex_match(tensor_name, pattern_attn_gate_weight) ||
            std::regex_match(tensor_name, pattern_attn_out_weight) ||
            std::regex_match(tensor_name, pattern_attn_out_bias);

    // Dense GQA attention is split in whole KV groups. If there are fewer groups than devices,
    // the rounded split contains zero-width slices. The meta backend cannot execute that graph
    // correctly, so replicate only the affected attention subgraph and keep the rest of the
    // layer tensor-split.
    if (arch_splits_attention_by_kv_group && is_attention_tensor && !hparams.is_recr(tc.il) &&
            hparams.n_head_kv(tc.il) < ud->n_devices) {
        tc.axis = GGML_BACKEND_SPLIT_AXIS_MIRRORED;
    }

    // AI+ attention weights whose constraints leave fewer split units than devices (e.g. an AITk attn_k with 4 KV heads
    // x 256 = 1024 rows: a slice needs 1024 rows, so 4 heads per unit) run the attention of that layer replicated.
    // Skip for is_dsv4 / is_glm5_next: those architectures intentionally mirror their 1-head compressed/latent KV
    // while splitting Q heads and attn_sinks across devices.
    if (!is_dsv4 && !is_glm5_next && is_attention_tensor && !hparams.is_recr(tc.il) && hparams.n_head_kv(tc.il) > 0 &&
            (int64_t(hparams.n_head_kv(tc.il)) < ai_attn_heads(tc.il) * int64_t(ud->n_devices) ||
             int64_t(hparams.n_head_kv(tc.il)) % ai_attn_heads(tc.il) != 0)) {
        tc.axis = GGML_BACKEND_SPLIT_AXIS_MIRRORED;
    }

    // AI+ recurrent/GDN weights whose constraints leave fewer split units than devices (e.g. AI8H ssm_beta_alpha
    // with 16 KV-head segments) mirror the layer's recurrent subgraph rather than aborting tensor-split load.
    const bool is_recr_tensor = hparams.is_recr(tc.il) && (
            is_attention_tensor ||
            std::regex_match(tensor_name, pattern_qkv_gate_weight) ||
            std::regex_match(tensor_name, pattern_kda_conv1d) ||
            std::regex_match(tensor_name, pattern_kda_gate_b) ||
            std::regex_match(tensor_name, pattern_ssm_conv1d) ||
            std::regex_match(tensor_name, pattern_ssm_out_weight) ||
            std::regex_match(tensor_name, pattern_ssm_norm) ||
            std::regex_match(tensor_name, pattern_ssm_dt) ||
            std::regex_match(tensor_name, pattern_ssm_a) ||
            std::regex_match(tensor_name, pattern_ssm_alpha) ||
            std::regex_match(tensor_name, pattern_ssm_beta) ||
            std::regex_match(tensor_name, pattern_ssm_beta_alpha) ||
            std::regex_match(tensor_name, pattern_ssm_beta_alpha_cat) ||
            std::regex_match(tensor_name, pattern_r_cache) ||
            std::regex_match(tensor_name, pattern_s_cache) ||
            std::regex_match(tensor_name, pattern_gdp_tape_cache) ||
            std::regex_match(tensor_name, pattern_gdp_params_cache) ||
            std::regex_match(tensor_name, pattern_spk_cache) ||
            std::regex_match(tensor_name, pattern_spv_cache) ||
            std::regex_match(tensor_name, pattern_spgb_cache));
    static const bool nc_mirror_gdp = [] {
        const char * e = getenv("LLAMA_NC_MIRROR_GDP");
        return e != nullptr && atoi(e) != 0;
    }();
    if (is_nemochonk && is_recr_tensor && tc.axis >= 0 && tc.axis < GGML_MAX_DIMS) {
        if (nc_mirror_gdp) {
            tc.axis = GGML_BACKEND_SPLIT_AXIS_MIRRORED;
        } else {
            const int64_t H      = hparams.ssm_n_group;
            const int64_t h_unit = nc_gdp_h_unit(tc.il);
            bool can_split = H > 0 && h_unit > 0 && ud->n_devices > 0 &&
                             (H % (h_unit * (int64_t) ud->n_devices) == 0);
            if (can_split) {
                if (const float * ts = ud->model->tensor_split(); ts != nullptr) {
                    double ts_sum = 0.0;
                    for (size_t j = 0; j < ud->n_devices; ++j) {
                        ts_sum += ts[j] > 0.0f ? (double) ts[j] : 0.0;
                    }
                    if (ts_sum > 0.0) {
                        int64_t low = 0;
                        double scan = 0.0;
                        for (size_t j = 0; j < ud->n_devices; ++j) {
                            scan += ts[(j + tc.rotation) % ud->n_devices] > 0.0f ? (double) ts[(j + tc.rotation) % ud->n_devices] : 0.0;
                            int64_t high = (j + 1 == ud->n_devices) ? H : (int64_t) (H * scan / ts_sum);
                            high -= high % h_unit;
                            if (high - low < h_unit) {
                                can_split = false;
                                break;
                            }
                            low = high;
                        }
                    }
                }
            }
            if (!can_split) {
                if (!ud->model->no_alloc()) {
                    static std::mutex nc_gdp_log_mu;
                    static const llama_model * nc_gdp_logged_model = nullptr;
                    std::lock_guard<std::mutex> lock(nc_gdp_log_mu);
                    if (nc_gdp_logged_model != ud->model) {
                        nc_gdp_logged_model = ud->model;
                        LLAMA_LOG_WARN("%s: nemochonk GDP layer %u falling back to MIRRORED "
                                "(H=%lld, h_unit=%lld, n_devices=%zu; requires H %% (h_unit * n_devices) == 0 and non-zero slices)\n",
                                __func__, tc.il, (long long) H, (long long) h_unit, ud->n_devices);
                    }
                }
                tc.axis = GGML_BACKEND_SPLIT_AXIS_MIRRORED;
            }
        }
    } else if (is_recr_tensor && ai_gran_on && tc.axis >= 0 && tc.axis < GGML_MAX_DIMS) {
        const int64_t n_k_heads = is_glm5_next ? (int64_t) hparams.n_head(tc.il) : (int64_t) hparams.ssm_n_group;
        const int64_t head_dim  = is_glm5_next ? (int64_t) hparams.n_embd_head_kda : (int64_t) hparams.ssm_d_state;
        const int64_t key_dim   = n_k_heads * head_dim;
        const std::pair<const char *, std::pair<int, int64_t>> recr_checks[] = {
            {"ssm_beta_alpha.weight", {1, n_k_heads}},
            {"ssm_ba.weight",         {1, 2 * n_k_heads}},
            {"ssm_beta.weight",       {1, n_k_heads}},
            {"ssm_alpha.weight",      {1, n_k_heads}},
            {"attn_qkv.weight",       {1, key_dim}},
            {"attn_gate.weight",      {1, key_dim}},
            {"attn_qkv_gate.weight",  {1, key_dim}},
            {"ssm_out.weight",        {0, key_dim}},
        };
        for (const auto & rc : recr_checks) {
            if (rc.second.second <= 0) {
                continue;
            }
            const ggml_tensor * rt = ud->model->get_tensor(("blk." + std::to_string(tc.il) + "." + rc.first).c_str());
            const int64_t g_ai = ai_split_req(rt, rc.second.first);
            if (g_ai > 1 && (rc.second.second % g_ai != 0 || rc.second.second / g_ai < (int64_t) ud->n_devices)) {
                tc.axis = GGML_BACKEND_SPLIT_AXIS_MIRRORED;
                break;
            }
        }
    }

    // SJ-KVaRN seals whole KV heads into a mirrored body and its attention kernels index records from head 0,
    // so the attention subgraph runs replicated on every device; the FFN stays tensor-split
    // LLAMA_TSPLIT_SJKV_HEADS=1: head-split layers keep the split (the KV cache sizes the body per device and gives the
    // attention a per-device head count)
    const bool sjkv_split = sjkv_heads(tc.il);
    if (ud->sj_kvarn && is_attention_tensor && !hparams.is_recr(tc.il) && !sjkv_split) {
        tc.axis = GGML_BACKEND_SPLIT_AXIS_MIRRORED;
    }
    if (sjkv_enabled && !sjkv_split &&
            (std::regex_match(tensor_name, pattern_sj_body) ||
             std::regex_match(tensor_name, pattern_lsa_map) ||
             std::regex_match(tensor_name, pattern_lsa_mean) ||
             std::regex_match(tensor_name, pattern_lsa_lse))) {
        tc.axis = GGML_BACKEND_SPLIT_AXIS_MIRRORED;
    }

    if (exl3_side != EXL3_SIDE_NONE) {
        const bool follows = exl3_side == EXL3_SIDE_SUH ? tc.axis == GGML_BACKEND_SPLIT_AXIS_0 : tc.axis == GGML_BACKEND_SPLIT_AXIS_1;
        tc.axis = follows ? GGML_BACKEND_SPLIT_AXIS_0 : GGML_BACKEND_SPLIT_AXIS_MIRRORED;
    }

    // Shared experts and [B2] static 2-bucket routed experts whose intermediate dimension cannot split cleanly across
    // ud->n_devices mirror cleanly as a cohesive FFN group rather than aborting layer load.
    const bool is_shexp_tensor =
            std::regex_match(tensor_name, pattern_ffn_up_shexp_weight) ||
            std::regex_match(tensor_name, pattern_ffn_gate_shexp_weight) ||
            std::regex_match(tensor_name, pattern_ffn_down_shexp_weight);
    const bool is_bucket_exps_tensor =
            (std::regex_match(tensor_name, pattern_ffn_up_weight) ||
             std::regex_match(tensor_name, pattern_ffn_gate_weight) ||
             std::regex_match(tensor_name, pattern_ffn_gate_up_weight) ||
             std::regex_match(tensor_name, pattern_ffn_down_weight)) &&
            (tensor_name.find("_exps_hot.") != std::string::npos ||
             tensor_name.find("_exps_cold.") != std::string::npos ||
             tensor_name.find("_exps_b") != std::string::npos);
    if ((is_shexp_tensor || is_bucket_exps_tensor) && tc.axis >= 0 && tc.axis < GGML_MAX_DIMS) {
        const int64_t blck_s = ggml_blck_size(tc.tensor_axis_0->type);
        const std::vector<std::pair<int64_t, uint32_t>> segs_s = get_split_segments(tc.axis, tc.il);
        const std::vector<int64_t> gran_s = get_split_granularity(blck_s, tc.il, segs_s);
        const int64_t self_ai_s = ai_split_req(self_ref, tc.axis);
        for (size_t is = 0; is < segs_s.size(); ++is) {
            const int64_t g_s = std::lcm(gran_s[is], self_ai_s);
            const int64_t ne_s = segs_s[is].first;
            if ((self_ai_s > 1 && ne_s % g_s != 0) || (ne_s + g_s - 1) / g_s < (int64_t) ud->n_devices) {
                tc.axis = GGML_BACKEND_SPLIT_AXIS_MIRRORED;
                break;
            }
        }
    }

    // If any routed MoE weight in this layer is EXL3_MIX (opaque multi-bit blob, mirrored), keep the whole
    // routed MoE group in that layer mirrored so MUL_MAT_ID / SwiGLU never mix split and mirrored activations.
    if (tc.tensor_axis_0 != nullptr && tc.tensor_axis_0->ne[2] > 1 && tc.axis >= 0 && tc.axis < GGML_MAX_DIMS) {
        const std::string pfx = "blk." + std::to_string(tc.il) + ".";
        for (const char * suf : { "ffn_up_exps.weight", "ffn_gate_exps.weight", "ffn_gate_up_exps.weight", "ffn_down_exps.weight" }) {
            const ggml_tensor * mt = ud->model->get_tensor((pfx + suf).c_str());
            if (mt != nullptr && ggml_type_is_exl3_mixed(mt->type)) {
                tc.axis = GGML_BACKEND_SPLIT_AXIS_MIRRORED;
                break;
            }
        }
    }

    split_state.axis = tc.axis;
    if (split_state.axis >= 0 && split_state.axis < GGML_MAX_DIMS) {
        const int64_t blck_size = ggml_blck_size(tc.tensor_axis_0->type);
        const float * tensor_split = ud->model->tensor_split();
        std::vector<float> tensor_split_scan;
        tensor_split_scan.reserve(ud->n_devices);
        for (size_t j = 0; j < ud->n_devices; j++) {
            tensor_split_scan.push_back(tensor_split == nullptr ? 0.0f : tensor_split[(j + tc.rotation) % ud->n_devices]);
            if (j > 0) {
                tensor_split_scan[j] += tensor_split_scan[j - 1];
            }
        }
        const std::vector<std::pair<int64_t, uint32_t>> segments = get_split_segments(split_state.axis, tc.il);
        std::vector<int64_t> granularity = get_split_granularity(blck_size, tc.il, segments);
        if (ggml_exl3_bits(self_ref->type) != 0 ||
                (ggml_type_is_exl3_nt(self_ref->type) && !ggml_type_is_exl3_mixed(self_ref->type) &&
                 (split_state.axis == GGML_BACKEND_SPLIT_AXIS_0 || split_state.axis == GGML_BACKEND_SPLIT_AXIS_1))) {
            // EXL3 weights are stored as 16x16 trellis tiles with a 128-wide glue Hadamard on both axes, and the meta
            // backend slices them (and the side vectors that follow them) in whole tiles: every per-device slice must
            // be a whole number of quant blocks (and 128-aligned for H128 on n-tile-major) on either axis
            const int64_t g_exl3 = ggml_type_is_exl3_nt(self_ref->type)
                ? std::lcm(int64_t(128), ggml_blck_size(self_ref->type))
                : ggml_blck_size(self_ref->type);
            for (int64_t & g : granularity) {
                g = std::lcm(g, g_exl3);
            }
        }
        // the tensor's own AI+ constraint; a no-op for the grouped tensors above, needed for the ungrouped ones (output)
        if (const int64_t g_ai = ai_split_req(self_ref, split_state.axis); g_ai > 1) {
            for (int64_t & g : granularity) {
                g = std::lcm(g, g_ai);
            }
        }
        const int64_t g_self_ai = ai_split_req(self_ref, split_state.axis);
        for (size_t is = 0; is < segments.size(); is++) {
            const int64_t  ne_s = segments[is].first;
            const uint32_t nr_s = segments[is].second;
            const int64_t  g_s  = granularity[is];

            GGML_ASSERT(g_s > 0);
            if (g_self_ai > 1 && ne_s % g_s != 0) {
                // a partial last unit would start the next segment's slices off an AI+ unit boundary
                GGML_ABORT("cannot tensor-split %s: segment %zu (%lld) is not a multiple of its AI+ split unit %lld",
                        tensor_name.c_str(), is, (long long) ne_s, (long long) g_s);
            }
            const int64_t n_units = (ne_s + g_s - 1) / g_s;
            if (n_units < (int64_t) ud->n_devices) {
                if (n_units == 1) {
                    GGML_ABORT("cannot tensor-split %s: segment %zu has only one splittable unit for %zu devices; "
                            "this tensor must be mirrored or use a different split mode",
                            tensor_name.c_str(), is, ud->n_devices);
                }
                GGML_ABORT("cannot tensor-split %s: segment %zu has only %lld splittable units for %zu devices; "
                            "use at most %lld devices or a different split mode",
                            tensor_name.c_str(), is, (long long) n_units, ud->n_devices, (long long) n_units);
            }

            int64_t low = 0;
            size_t j = 0;
            for (; j < ud->n_devices - 1; j++) {
                int64_t high = tensor_split_scan.back() == 0.0f ?
                    ne_s * (j+1)/ud->n_devices : ne_s * tensor_split_scan[j]/tensor_split_scan.back();
                if (high % g_s != 0) {
                    high -= high % g_s;
                }
                split_state.ne[is*ud->n_devices + (j + tc.rotation) % ud->n_devices] = high - low;
                low = high;
            }
            split_state.ne[is*ud->n_devices + (j + tc.rotation) % ud->n_devices] = ne_s - low;
            split_state.nr[is] = nr_s;
        }
        split_state.n_segments = segments.size();
    } else {
        memset(split_state.ne, 0, sizeof(split_state.ne));
        split_state.nr[0] = 1;
        split_state.n_segments = 1;
        if (split_state.axis == GGML_BACKEND_SPLIT_AXIS_PARTIAL) {
            GGML_ASSERT(tc.tensor_axis_0 != tensor);
            const ggml_backend_meta_split_state source_split_state = llama_meta_device_get_split_state(tc.tensor_axis_0, userdata);
            GGML_ASSERT(source_split_state.axis >= 0 && source_split_state.axis < GGML_MAX_DIMS);
            for (size_t j = 0; j < ud->n_devices; j++) {
                for (size_t is = 0; is < source_split_state.n_segments; is++) {
                    split_state.ne[j] += source_split_state.ne[is*ud->n_devices + j] * source_split_state.nr[is];
                }
            }
        }
    }
    if (is_inkling2 && split_state.axis >= 0 && split_state.axis < GGML_MAX_DIMS && (tc.il == 0 || tc.il == 1) &&
            (std::regex_match(tensor_name, pattern_ffn_gate_up_weight) || std::regex_match(tensor_name, pattern_ffn_down_weight))) {
        // [INKTSPLIT] R9: print the real hidden-axis cut of the routed experts once per tensor of layers 0 and 1 (the two
        // rotations), so a run shows whether the shard is 576 | 576 or 512 | 640 (128-column units) and which card has which
        static std::mutex mtx;
        static std::set<std::string> seen;
        std::lock_guard<std::mutex> lock(mtx);
        if (seen.insert(tensor_name).second) {
            std::string cut;
            for (uint32_t is = 0; is < split_state.n_segments; is++) {
                for (size_t j = 0; j < ud->n_devices; j++) {
                    cut += (j == 0 ? (is == 0 ? "" : " ; ") : " | ") + std::to_string(split_state.ne[is*ud->n_devices + j]);
                }
                cut += " x" + std::to_string(split_state.nr[is]);
            }
            LLAMA_LOG_WARN("%s: [INKTSPLIT] R9 cut %s (%s, axis %d): %s\n", __func__, tensor_name.c_str(),
                ggml_type_name(tensor->type), (int) split_state.axis, cut.c_str());
        }
    }
    return split_state;
    GGML_UNUSED(userdata);
}

const char * llm_type_name(llm_type type) {
    switch (type) {
        case LLM_TYPE_14M:           return "14M";
        case LLM_TYPE_17M:           return "17M";
        case LLM_TYPE_22M:           return "22M";
        case LLM_TYPE_33M:           return "33M";
        case LLM_TYPE_47M:           return "47M";
        case LLM_TYPE_60M:           return "60M";
        case LLM_TYPE_70M:           return "70M";
        case LLM_TYPE_80M:           return "80M";
        case LLM_TYPE_109M:          return "109M";
        case LLM_TYPE_137M:          return "137M";
        case LLM_TYPE_140M:          return "140M";
        case LLM_TYPE_149M:          return "149M";
        case LLM_TYPE_160M:          return "160M";
        case LLM_TYPE_190M:          return "190M";
        case LLM_TYPE_220M:          return "220M";
        case LLM_TYPE_230M:          return "230M";
        case LLM_TYPE_250M:          return "250M";
        case LLM_TYPE_256M:          return "256M";
        case LLM_TYPE_270M:          return "270M";
        case LLM_TYPE_335M:          return "335M";
        case LLM_TYPE_350M:          return "350M";
        case LLM_TYPE_360M:          return "360M";
        case LLM_TYPE_395M:          return "395M";
        case LLM_TYPE_410M:          return "410M";
        case LLM_TYPE_450M:          return "450M";
        case LLM_TYPE_475M:          return "475M";
        case LLM_TYPE_558M:          return "558M";
        case LLM_TYPE_700M:          return "700M";
        case LLM_TYPE_770M:          return "770M";
        case LLM_TYPE_780M:          return "780M";
        case LLM_TYPE_950M:          return "950M";
        case LLM_TYPE_0_3B:          return "0.3B";
        case LLM_TYPE_0_5B:          return "0.5B";
        case LLM_TYPE_0_6B:          return "0.6B";
        case LLM_TYPE_0_8B:          return "0.8B";
        case LLM_TYPE_1B:            return "1B";
        case LLM_TYPE_1_2B:          return "1.2B";
        case LLM_TYPE_1_3B:          return "1.3B";
        case LLM_TYPE_1_4B:          return "1.4B";
        case LLM_TYPE_1_5B:          return "1.5B";
        case LLM_TYPE_1_6B:          return "1.6B";
        case LLM_TYPE_1_7B:          return "1.7B";
        case LLM_TYPE_1_8B:          return "1.8B";
        case LLM_TYPE_2B:            return "2B";
        case LLM_TYPE_2_6B:          return "2.6B";
        case LLM_TYPE_2_8B:          return "2.8B";
        case LLM_TYPE_2_9B:          return "2.9B";
        case LLM_TYPE_3B:            return "3B";
        case LLM_TYPE_4B:            return "4B";
        case LLM_TYPE_6B:            return "6B";
        case LLM_TYPE_6_9B:          return "6.9B";
        case LLM_TYPE_7B:            return "7B";
        case LLM_TYPE_8B:            return "8B";
        case LLM_TYPE_9B:            return "9B";
        case LLM_TYPE_10B:           return "10B";
        case LLM_TYPE_11B:           return "11B";
        case LLM_TYPE_12B:           return "12B";
        case LLM_TYPE_13B:           return "13B";
        case LLM_TYPE_14B:           return "14B";
        case LLM_TYPE_15B:           return "15B";
        case LLM_TYPE_16B:           return "16B";
        case LLM_TYPE_20B:           return "20B";
        case LLM_TYPE_26B:           return "26B";
        case LLM_TYPE_27B:           return "27B";
        case LLM_TYPE_30B:           return "30B";
        case LLM_TYPE_31B:           return "31B";
        case LLM_TYPE_32B:           return "32B";
        case LLM_TYPE_34B:           return "34B";
        case LLM_TYPE_35B:           return "35B";
        case LLM_TYPE_36B:           return "36B";
        case LLM_TYPE_40B:           return "40B";
        case LLM_TYPE_65B:           return "65B";
        case LLM_TYPE_70B:           return "70B";
        case LLM_TYPE_120B:          return "120B";
        case LLM_TYPE_142B:          return "142B";
        case LLM_TYPE_236B:          return "236B";
        case LLM_TYPE_290B:          return "290B";
        case LLM_TYPE_314B:          return "314B";
        case LLM_TYPE_405B:          return "405B";
        case LLM_TYPE_456B:          return "456B";
        case LLM_TYPE_671B:          return "671B";
        case LLM_TYPE_SMALL:         return "0.1B";
        case LLM_TYPE_MEDIUM:        return "0.4B";
        case LLM_TYPE_LARGE:         return "0.8B";
        case LLM_TYPE_XL:            return "1.5B";
        case LLM_TYPE_A1_7B:         return "A1.7B";
        case LLM_TYPE_A2_7B:         return "A2.7B";
        case LLM_TYPE_8x7B:          return "8x7B";
        case LLM_TYPE_8x22B:         return "8x22B";
        case LLM_TYPE_16x12B:        return "16x12B";
        case LLM_TYPE_16x3_8B:       return "16x3.8B";
        case LLM_TYPE_10B_128x3_66B: return "10B+128x3.66B";
        case LLM_TYPE_57B_A14B:      return "57B.A14B";
        case LLM_TYPE_816B_A42B:     return "816B.A42B";
        case LLM_TYPE_78B_A3_5B:     return "78B.A3.5B";
        case LLM_TYPE_17B_16E:       return "17Bx16E (Scout)";
        case LLM_TYPE_17B_128E:      return "17Bx128E (Maverick)";
        case LLM_TYPE_A13B:          return "A13B";
        case LLM_TYPE_1B_A400M:      return "1B.A400M";
        case LLM_TYPE_3B_A800M:      return "3B.A800M";
        case LLM_TYPE_7B_A1B:        return "7B.A1B";
        case LLM_TYPE_8B_A1B:        return "8B.A1B";
        case LLM_TYPE_7_9B_A1_3B:    return "7.9B.A1.3B";
        case LLM_TYPE_12B_A2_5B:     return "12B.A2.5B";
        case LLM_TYPE_16B_A1B:       return "16B.A1B";
        case LLM_TYPE_21B_A3B:       return "21B.A3B";
        case LLM_TYPE_24B_A2B:       return "24B.A2B";
        case LLM_TYPE_26B_A4B:       return "26B.A4B";
        case LLM_TYPE_29B_A4B:       return "29B.A4B";
        case LLM_TYPE_30B_A3B:       return "30B.A3B";
        case LLM_TYPE_118B_A8B:      return "118B.A8B";
        case LLM_TYPE_31B_A3_5B:     return "31B.A3.5B";
        case LLM_TYPE_32B_A9B:       return "32B.A9B";
        case LLM_TYPE_35B_A3B:       return "35B.A3B";
        case LLM_TYPE_48B_A3B:       return "48B.A3B";
        case LLM_TYPE_75B_A9B:       return "75B.A9B";
        case LLM_TYPE_80B_A3B:       return "80B.A3B";
        case LLM_TYPE_A3B:           return "A3B";
        case LLM_TYPE_100B_A6B:      return "100B.A6B";
        case LLM_TYPE_102B_A12B:     return "102B.A12B";
        case LLM_TYPE_106B_A12B:     return "106B.A12B";
        case LLM_TYPE_120B_A12B:     return "120B.A12B";
        case LLM_TYPE_122B_A10B:     return "122B.A10B";
        case LLM_TYPE_124B_A5_1B:    return "124B.A5.1B";
        case LLM_TYPE_196B_A11B:     return "196B.A11B";
        case LLM_TYPE_230B_A10B:     return "230B.A10B";
        case LLM_TYPE_428B_A23B:     return "428B.A23B";
        case LLM_TYPE_235B_A22B:     return "235B.A22B";
        case LLM_TYPE_288B_A19B:     return "288B.A19B";
        case LLM_TYPE_300B_A47B:     return "300B.A47B";
        case LLM_TYPE_310B_A15B:     return "310B.A15B";
        case LLM_TYPE_355B_A32B:     return "355B.A32B";
        case LLM_TYPE_397B_A17B:     return "397B.A17B";
        case LLM_TYPE_685B_A37B:     return "685B.A37B";
        case LLM_TYPE_744B_A40B:     return "744B.A40B";
        case LLM_TYPE_2_8T_A50B:     return "2.8T.A50B";
        case LLM_TYPE_320B_A18B:     return "320B.A18B";
        case LLM_TYPE_E2B:           return "E2B";
        case LLM_TYPE_E4B:           return "E4B";
        default:                     return "?B";
    }
}

static const char * llama_expert_gating_func_name(llama_expert_gating_func_type type) {
    switch (type) {
        case LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX: return "softmax";
        case LLAMA_EXPERT_GATING_FUNC_TYPE_SIGMOID: return "sigmoid";
        case LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX_WEIGHT: return "softmax_weight";
        case LLAMA_EXPERT_GATING_FUNC_TYPE_SQRT_SOFTPLUS: return "sqrtsoftplus";
        default:                                    return "unknown";
    }
}

static const std::map<llama_rope_scaling_type, const char *> LLAMA_ROPE_SCALING_TYPES = {
    { LLAMA_ROPE_SCALING_TYPE_NONE,       "none"       },
    { LLAMA_ROPE_SCALING_TYPE_LINEAR,     "linear"     },
    { LLAMA_ROPE_SCALING_TYPE_YARN,       "yarn"       },
    { LLAMA_ROPE_SCALING_TYPE_LONGROPE,   "longrope"   },
};

std::string llama_rope_scaling_type_name(llama_rope_scaling_type rope_scaling_type) {
    return LLAMA_ROPE_SCALING_TYPES.at(rope_scaling_type);
}

static llama_rope_scaling_type llama_rope_scaling_type_from_string(const std::string & name) {
    for (const auto & kv : LLAMA_ROPE_SCALING_TYPES) {
        if (kv.second == name) {
            return (llama_rope_scaling_type) kv.first;
        }
    }

    return LLAMA_ROPE_SCALING_TYPE_UNSPECIFIED;
}

static const std::map<llama_rope_section_order, const char *> LLAMA_ROPE_SECTION_ORDERS = {
    { LLAMA_ROPE_SECTION_ORDER_TYXZ, "tyxz" },
    { LLAMA_ROPE_SECTION_ORDER_ZYXT, "zyxt" },
};

std::string llama_rope_section_order_name(llama_rope_section_order rope_section_order) {
    return LLAMA_ROPE_SECTION_ORDERS.at(rope_section_order);
}

static llama_rope_section_order llama_rope_section_order_from_string(const std::string & name) {
    for (const auto & kv : LLAMA_ROPE_SECTION_ORDERS) {
        if (kv.second == name) {
            return kv.first;
        }
    }

    return LLAMA_ROPE_SECTION_ORDER_UNSPECIFIED;
}

// Maps GGUF activation names to the FFN op type used by the graph builders.
static const std::map<std::string, llm_ffn_op_type> LLM_FFN_OP_TYPES_FROM_STRING = {
    { "gelu",              LLM_FFN_GEGLU_ERF },
    { "gelu_python",       LLM_FFN_GEGLU_ERF },
    { "gelu_pytorch_tanh", LLM_FFN_GEGLU     },
    { "gelu_new",          LLM_FFN_GEGLU     },
    { "gelu_fast",         LLM_FFN_GEGLU     },
    { "gelu_accurate",     LLM_FFN_GEGLU     },
    { "gelu_python_tanh",  LLM_FFN_GEGLU     },
    { "geglu",             LLM_FFN_GEGLU     },
    { "silu",              LLM_FFN_SWIGLU    },
    { "swish",             LLM_FFN_SWIGLU    },
    { "swiglu",            LLM_FFN_SWIGLU    },
    { "relu",              LLM_FFN_RELU      },
    { "reglu",             LLM_FFN_REGLU     },
};

// transformers names, "gelu" is the exact (erf) variant
static const std::map<std::string, ggml_unary_op> LLM_CLS_ACT_TYPES_FROM_STRING = {
    { "gelu", GGML_UNARY_OP_GELU_ERF },
    { "silu", GGML_UNARY_OP_SILU     },
    { "tanh", GGML_UNARY_OP_TANH     },
};

llm_ffn_op_type llm_ffn_op_type_from_string(const std::string & name, llm_ffn_op_type fallback) {
    const auto it = LLM_FFN_OP_TYPES_FROM_STRING.find(name);
    if (it != LLM_FFN_OP_TYPES_FROM_STRING.end()) {
        return it->second;
    }
    return fallback;
}

// CPU: ACCEL -> GPU host -> CPU extra -> CPU
static buft_list_t make_cpu_buft_list(const std::vector<llama_device> & devices, bool use_extra_bufts, bool no_host) {
    buft_list_t buft_list;

    // add ACCEL buffer types
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        if (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_ACCEL) {
            auto * buft = ggml_backend_dev_buffer_type(dev);
            // skip
            if (buft != ggml_backend_cpu_buffer_type()) {
                buft_list.emplace_back(dev, buft);
            }
        }
    }

    // add a host buffer type
    // storing the tensors in a host buffer is useful when the processing of large batches
    // is offloaded to a GPU device, since it reduces the time spent on data transfers
    // generally, this will be done using the first device in the list
    // a better approach would be to handle this on a weight-by-weight basis using the offload_op
    // function of the device to determine if it would benefit from being stored in a host buffer
    if (!no_host) {
        for (const auto & dev : devices) {
            ggml_backend_buffer_type_t buft = ggml_backend_dev_host_buffer_type(dev.dev);
            if (buft) {
                buft_list.emplace_back(dev.dev, buft);
                break;
            }
        }
    }

    // add extra buffer types
    if (use_extra_bufts) {
        auto * cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
        if (cpu_dev == nullptr) {
            throw std::runtime_error(format("%s: no CPU backend found", __func__));
        }

        auto * cpu_reg = ggml_backend_dev_backend_reg(cpu_dev);
        auto ggml_backend_dev_get_extra_bufts_fn = (ggml_backend_dev_get_extra_bufts_t)
            ggml_backend_reg_get_proc_address(cpu_reg, "ggml_backend_dev_get_extra_bufts");
        if (ggml_backend_dev_get_extra_bufts_fn) {
            ggml_backend_buffer_type_t * extra_bufts = ggml_backend_dev_get_extra_bufts_fn(cpu_dev);
            while (extra_bufts && *extra_bufts) {
                buft_list.emplace_back(cpu_dev, *extra_bufts);
                ++extra_bufts;
            }
        }
    }

    // add the CPU buffer type
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        if (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU) {
            buft_list.emplace_back(dev, ggml_backend_dev_buffer_type(dev));
        }
    }

    return buft_list;
}

// GPU: split if LLAMA_SPLIT_MODE_ROW -> GPU
static buft_list_t make_gpu_buft_list(ggml_backend_dev_t dev, llama_split_mode split_mode, const float * tensor_split) {
    buft_list_t buft_list;

    // add the device split buffer type if requested and available
    if (split_mode == LLAMA_SPLIT_MODE_ROW) {
        ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
        auto ggml_backend_split_buffer_type_fn = (ggml_backend_split_buffer_type_t)
            ggml_backend_reg_get_proc_address(reg, "ggml_backend_split_buffer_type");
        if (ggml_backend_split_buffer_type_fn) {
            size_t dev_index = [&]() {
                auto * reg = ggml_backend_dev_backend_reg(dev);
                for (size_t i = 0; i < ggml_backend_reg_dev_count(reg); ++i) {
                    if (ggml_backend_reg_dev_get(reg, i) == dev) {
                        return i;
                    }
                }
                throw std::runtime_error(format("device %s not found in its backend reg", ggml_backend_dev_name(dev)));
            }();
            auto * buft = ggml_backend_split_buffer_type_fn(dev_index, tensor_split);
            if (buft != nullptr) {
                buft_list.emplace_back(dev, buft);
            }
        } else {
            throw std::runtime_error(format("device %s does not support split buffers", ggml_backend_dev_name(dev)));
        }
    }

    // add the device default buffer type
    buft_list.emplace_back(dev, ggml_backend_dev_buffer_type(dev));

    // add the device extra buffer type (if any)
    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
    if (reg) {
        auto ggml_backend_dev_get_extra_bufts_fn = (ggml_backend_dev_get_extra_bufts_t)
            ggml_backend_reg_get_proc_address(reg, "ggml_backend_dev_get_extra_bufts");

        if (ggml_backend_dev_get_extra_bufts_fn) {
            ggml_backend_buffer_type_t * extra_bufts = ggml_backend_dev_get_extra_bufts_fn(dev);
            while (extra_bufts && *extra_bufts) {
                buft_list.emplace_back(dev, *extra_bufts);
                ++extra_bufts;
            }
        }
    }

    return buft_list;
}

struct llama_borrowed_host_pin {
    std::unique_ptr<llama_mlock> locked;
    void * data = nullptr;
    void (*unpin)(void *) = nullptr;
    ~llama_borrowed_host_pin() {
        if (unpin) { unpin(data); }
    }
};

struct llama_model::impl {
    std::shared_ptr<impl> tensor_donor;

    impl() = default;
    ~impl() {
        if (moe_resident) { moe_resident_api.resident_destroy(moe_resident); }
    }

    uint64_t n_elements = 0;

    size_t n_bytes = 0;

    std::string desc_str;

    llama_ftype ftype = LLAMA_FTYPE_ALL_F32;

    // model memory mapped files
    llama_mmaps mappings;
    std::unique_ptr<llama_moe_arena> moe_arena;
    std::mutex moe_resident_mutex;
    ggml_moe_cache_api moe_resident_api = {};
    void * moe_resident = nullptr;
    bool moe_resident_attempted = false;

    // fork (PINHOST): backing RAM lives with the donor pimpl and outlives both kinds of memory locks.
    std::unique_ptr<llama_ink_host_buffer> ink_host;
    std::vector<std::string> mapping_paths;

    // objects representing data potentially being locked in memory
    llama_mlocks mlock_bufs;
    llama_mlocks mlock_mmaps;

    // Release buffer wrappers first, then CUDA registration, OS locks, and backing RAM.
    std::shared_ptr<void> ink_host_pin;

    // contexts where the model tensors metadata is stored as well as the corresponding buffers:
    std::vector<std::pair<ggml_context_ptr, std::vector<ggml_backend_buffer_ptr>>> ctxs_bufs;
    std::mutex borrowed_host_mutex;
    std::map<const ggml_tensor *, std::unique_ptr<llama_borrowed_host_pin>> borrowed_host_locks;

    buft_list_t cpu_buft_list;
    std::map<ggml_backend_dev_t, buft_list_t> gpu_buft_list;

    struct layer_dev {
        ggml_backend_dev_t dev;
        buft_list_t * buft_list;
    };

    layer_dev dev_input = {};
    layer_dev dev_output = {};
    std::vector<layer_dev> dev_layer;

    bool has_tensor_overrides;

    std::vector<float> tensor_split_owned;

    // last: unregistered before the weights they were copied from are freed
    llama_numa_tp_shards numa_tp_shards;
};

bool llama_prec_policy::apply(ggml_tensor * res, const ggml_tensor * w) const {
    if (!res) {
        return false;
    }

    const ggml_tensor * key = w ? w : res->src[0];
    if (!key) {
        return false;
    }

    bool applied = false;

    const auto it_acc = prec_acc.find(key);
    if (it_acc != prec_acc.end()) {
        applied |= ggml_prec_set_acc(res, it_acc->second);
    }

    const auto it_src1 = prec_src1.find(key);
    if (it_src1 != prec_src1.end()) {
        applied |= ggml_prec_set_src(res, it_src1->second, 1);
    }

    return applied;
}

void llama_prec_policy::load(llama_model_loader & ml, const llama_model & model) {
    std::vector<std::string> tensor_names;
    if (!ml.get_arr(LLM_KV_GENERAL_TENSOR_EXTRA_NAME, tensor_names, false)) {
        return;
    }

    const gguf_context * ctx = ml.metadata;
    const std::string key = ml.llm_kv(LLM_KV_GENERAL_TENSOR_EXTRA_PREC_A4);
    const int kid = gguf_find_key(ctx, key.c_str());
    if (kid < 0 || gguf_get_kv_type(ctx, kid) != GGUF_TYPE_ARRAY || gguf_get_arr_type(ctx, kid) != GGUF_TYPE_BOOL) {
        throw std::runtime_error(format("%s must be a bool array", key.c_str()));
    }

    const size_t n_values = gguf_get_arr_n(ctx, kid);
    if (n_values != tensor_names.size()) {
        throw std::runtime_error(format(
            "%s tensor/value length mismatch (%zu vs %zu)",
            key.c_str(), tensor_names.size(), n_values));
    }

    // tensors that can not use 4-bit activations, keep src1 at higher precision
    const int8_t * values = (const int8_t *) gguf_get_arr_data(ctx, kid);
    std::unordered_set<std::string> want;
    for (size_t i = 0; i < n_values; ++i) {
        if (values[i] == 0) {
            want.insert(tensor_names[i]);
        }
    }

    // resolve names to tensor pointers
    for (const auto & [name, w] : model.tensors_by_name) {
        if (want.count(name)) {
            prec_src1.emplace(w, GGML_PREC_Q8);
        }
    }
}

static void llama_head2_release(const ggml_tensor * output);
static void llama_hotcold_head_release(const ggml_tensor * output);
static void llama_outcold_release(const llama_model * model, const ggml_tensor * output);

llama_model::llama_model(const llama_model_params & params) : params(params), pimpl(std::make_shared<impl>()) {
    if (params.tensor_borrow_from) {
        pimpl->tensor_donor = params.tensor_borrow_from->pimpl;
    }
    if (params.tensor_split != nullptr) {
        // llama_model_params stores tensor_split as a borrowed pointer, but the model
        // may need it later for tensor-parallel KV-cache split metadata.
        pimpl->tensor_split_owned.assign(params.tensor_split, params.tensor_split + llama_max_devices());
        this->params.tensor_split = pimpl->tensor_split_owned.data();
    }
    pimpl->has_tensor_overrides = params.tensor_buft_overrides && params.tensor_buft_overrides[0].pattern;
}

void llama_model::init_moe_bucket_splits(bool no_alloc) {
    std::vector<size_t> split_layers;
    for (size_t il = 0; il < layers.size(); ++il) {
        if (layers[il].has_moe_bucket_split()) {
            split_layers.push_back(il);
        }
    }
    if (split_layers.empty()) {
        return;
    }

    if (hydra.on) {
        throw std::runtime_error(
            "moe-bucket: LLAMA_TSPLIT_HYDRA is not supported with static bucket split MoE models; unset LLAMA_TSPLIT_HYDRA");
    }

    struct pending_map_n {
        size_t                          il = 0;
        int                             n_buckets = 2;
        bool                            is_up = false;
        ggml_tensor *                   maps[LLAMA_MOE_MAX_BUCKETS] = {};
        std::vector<std::vector<float>> vals;
    };

    struct perm_map_key_n {
        const ggml_tensor        * perm_t;
        ggml_backend_buffer_type_t buft;
        int                        n_buckets;
        bool                       legacy_b2;
        int64_t                    counts[LLAMA_MOE_MAX_BUCKETS];
        bool operator==(const perm_map_key_n & o) const {
            if (perm_t != o.perm_t || buft != o.buft || n_buckets != o.n_buckets || legacy_b2 != o.legacy_b2) return false;
            for (int b = 0; b < n_buckets; ++b) if (counts[b] != o.counts[b]) return false;
            return true;
        }
    };
    struct perm_map_key_n_hash {
        size_t operator()(const perm_map_key_n & k) const {
            size_t h = std::hash<const void *>{}(k.perm_t);
            h ^= std::hash<const void *>{}(k.buft) + 0x9e3779b9u + (h << 6) + (h >> 2);
            h ^= std::hash<int>{}(k.n_buckets * 2 + (k.legacy_b2 ? 1 : 0)) + 0x9e3779b9u + (h << 6) + (h >> 2);
            for (int b = 0; b < k.n_buckets; ++b) {
                h ^= std::hash<int64_t>{}(k.counts[b]) + 0x9e3779b9u + (h << 6) + (h >> 2);
            }
            return h;
        }
    };

    std::unordered_map<ggml_backend_buffer_type_t, ggml_context_ptr> buft_ctxs;
    std::unordered_map<ggml_backend_buffer_type_t, std::vector<pending_map_n>> buft_maps;
    std::unordered_map<perm_map_key_n, std::array<ggml_tensor *, LLAMA_MOE_MAX_BUCKETS>, perm_map_key_n_hash> shared_perm_maps;

    size_t n_unique = 0;
    int max_b = 2;
    for (size_t il : split_layers) {
        auto & layer = layers[il];
        const bool is_n_mode = (layer.ffn_exps_n_buckets >= 2 && layer.ffn_down_exps_bk[0] != nullptr);
        const bool legacy_b2 = !is_n_mode;
        const int  n_b       = is_n_mode ? layer.ffn_exps_n_buckets : 2;
        if (n_b < 2 || n_b > LLAMA_MOE_MAX_BUCKETS) {
            throw std::runtime_error(format("moe-bucket: layer %zu: invalid bucket count %d", il, n_b));
        }
        max_b = std::max(max_b, n_b);

        ggml_tensor * perm_dn = layer.ffn_exps_perm_down ? layer.ffn_exps_perm_down : layer.ffn_exps_perm;
        ggml_tensor * perm_up = layer.ffn_exps_perm_up;
        if (!perm_dn || perm_dn->type != GGML_TYPE_I16 || ggml_n_dims(perm_dn) != 1 || perm_dn->ne[0] <= 0) {
            throw std::runtime_error(format("moe-bucket: layer %zu: ffn_exps_perm(_down) must be 1D I16 [n_expert]", il));
        }
        if (perm_up && (perm_up->type != GGML_TYPE_I16 || ggml_n_dims(perm_up) != 1 || perm_up->ne[0] != perm_dn->ne[0])) {
            throw std::runtime_error(format("moe-bucket: layer %zu: ffn_exps_perm_up must match ffn_exps_perm_down shape", il));
        }
        const int64_t n_expert = perm_dn->ne[0];

        int64_t counts_dn[LLAMA_MOE_MAX_BUCKETS] = {};
        int64_t counts_up[LLAMA_MOE_MAX_BUCKETS] = {};
        int64_t sum_dn = 0;
        for (int b = 0; b < n_b; ++b) {
            ggml_tensor * dn = layer.bucket_down(b);
            if (!dn) {
                throw std::runtime_error(format("moe-bucket: layer %zu: missing down tensor for bucket %d", il, b));
            }
            counts_dn[b] = dn->ne[2];
            sum_dn += dn->ne[2];

            ggml_tensor * g  = layer.bucket_gate(b);
            ggml_tensor * u  = layer.bucket_up(b);
            ggml_tensor * gu = layer.bucket_gate_up(b);
            const bool has_split_gu  = (g != nullptr && u != nullptr);
            const bool has_merged_gu = (gu != nullptr);
            const bool has_up_only   = (g == nullptr && gu == nullptr && u != nullptr);
            if (!has_split_gu && !has_merged_gu && !has_up_only) {
                throw std::runtime_error(format("moe-bucket: layer %zu: incomplete gate/up expert tensors for bucket %d", il, b));
            }
            counts_up[b] = has_merged_gu ? gu->ne[2] : u->ne[2];
            if (has_split_gu && g->ne[2] != u->ne[2]) {
                throw std::runtime_error(format("moe-bucket: layer %zu: bucket %d gate/up expert counts mismatch", il, b));
            }
            if (!perm_up && counts_up[b] != counts_dn[b]) {
                throw std::runtime_error(format("moe-bucket: layer %zu: bucket %d up/down counts mismatch without ffn_exps_perm_up", il, b));
            }
        }
        if (sum_dn != n_expert) {
            throw std::runtime_error(format("moe-bucket: layer %zu: down bucket counts sum to %lld != %lld",
                    il, (long long) sum_dn, (long long) n_expert));
        }

        // the graph looks up the slot of an expert once and uses it for its up and its down matrix, so the two tables have to agree
        if (perm_up) {
            bool same = true;
            for (int b = 0; b < n_b; ++b) {
                same = same && counts_up[b] == counts_dn[b];
            }
            if (same && !no_alloc) {
                std::vector<uint16_t> pu((size_t) n_expert);
                std::vector<uint16_t> pd((size_t) n_expert);
                ggml_backend_tensor_get(perm_up, pu.data(), 0, pu.size() * sizeof(uint16_t));
                ggml_backend_tensor_get(perm_dn, pd.data(), 0, pd.size() * sizeof(uint16_t));
                same = pu == pd;
            }
            if (!same) {
                throw std::runtime_error(format("moe-bucket: layer %zu: the up and the down experts are sorted into tiers differently "
                        "(ffn_exps_perm_up and ffn_exps_perm_down differ), which this version cannot run", il));
            }
        }

        ggml_backend_buffer_type_t buft = nullptr;
        for (int b = 0; b < n_b && buft == nullptr; ++b) {
            for (const ggml_tensor * cand : { layer.bucket_down(b), layer.bucket_gate(b), layer.bucket_gate_up(b), layer.bucket_up(b) }) {
                if (cand != nullptr && cand->buffer != nullptr) {
                    ggml_backend_buffer_type_t cb = ggml_backend_buffer_get_type(cand->buffer);
                    if (cb != nullptr && !ggml_backend_buft_is_host(cb)) {
                        ggml_backend_dev_t dev = ggml_backend_buft_get_device(cb);
                        if (dev != nullptr && ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_CPU) { buft = cb; break; }
                    }
                }
            }
        }
        if (buft == nullptr && layer.ffn_gate_inp != nullptr && layer.ffn_gate_inp->buffer != nullptr) {
            ggml_backend_buffer_type_t cb = ggml_backend_buffer_get_type(layer.ffn_gate_inp->buffer);
            if (cb != nullptr && !ggml_backend_buft_is_host(cb)) {
                ggml_backend_dev_t dev = ggml_backend_buft_get_device(cb);
                if (dev != nullptr && ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_CPU) buft = cb;
            }
        }
        if (buft == nullptr) {
            buft = ggml_backend_cpu_buffer_type();
        }

        auto build_or_reuse_maps = [&](ggml_tensor * perm_t, const int64_t * counts, bool is_up) -> std::array<ggml_tensor *, LLAMA_MOE_MAX_BUCKETS> {
            perm_map_key_n key{};
            key.perm_t    = perm_t;
            key.buft      = buft;
            key.n_buckets = n_b;
            key.legacy_b2 = legacy_b2;
            for (int b = 0; b < n_b; ++b) key.counts[b] = counts[b];
            auto sit = shared_perm_maps.find(key);
            if (sit != shared_perm_maps.end()) {
                return sit->second;
            }
            std::vector<uint16_t> perm;
            if (!no_alloc) {
                perm.resize((size_t) n_expert);
                ggml_backend_tensor_get(perm_t, perm.data(), 0, (size_t) n_expert * sizeof(uint16_t));
                std::string err;
                if (!llama_moe_bucket_validate_perm_n(perm.data(), n_expert, counts, n_b, legacy_b2, &err)) {
                    throw std::runtime_error(format("moe-bucket: layer %zu: invalid %s: %s",
                            il, is_up ? "ffn_exps_perm_up" : "ffn_exps_perm(_down)", err.c_str()));
                }
            }
            auto & ctx_ptr = buft_ctxs[buft];
            if (!ctx_ptr) {
                const size_t max_tensors = 2 * LLAMA_MOE_MAX_BUCKETS * split_layers.size() + 8;
                ggml_init_params ip = { max_tensors * ggml_tensor_overhead(), nullptr, true };
                ctx_ptr.reset(ggml_init(ip));
                if (!ctx_ptr) {
                    throw std::runtime_error("moe-bucket: failed to allocate ggml context for derived bucket maps");
                }
            }
            pending_map_n pm;
            pm.il        = il;
            pm.n_buckets = n_b;
            pm.is_up     = is_up;
            std::array<ggml_tensor *, LLAMA_MOE_MAX_BUCKETS> out{};
            for (int b = 0; b < n_b; ++b) {
                ggml_tensor * mt = ggml_new_tensor_1d(ctx_ptr.get(), GGML_TYPE_F32, n_expert + 1);
                if (legacy_b2 && !is_up) {
                    ggml_format_name(mt, b == 0 ? "blk.%zu.ffn_exps_bucket_hot_map" : "blk.%zu.ffn_exps_bucket_cold_map", il);
                } else {
                    ggml_format_name(mt, is_up ? "blk.%zu.ffn_exps_bucket_up_map_b%d" : "blk.%zu.ffn_exps_bucket_map_b%d", il, b);
                }
                pm.maps[b] = mt;
                out[(size_t) b] = mt;
            }
            if (!no_alloc) {
                llama_moe_bucket_expand_maps_n(perm.data(), n_expert, n_b, legacy_b2, pm.vals);
            }
            shared_perm_maps[key] = out;
            buft_maps[buft].push_back(std::move(pm));
            if (!is_up) ++n_unique;
            return out;
        };

        const auto dn_maps = build_or_reuse_maps(perm_dn, counts_dn, false);
        for (int b = 0; b < n_b; ++b) {
            layer.ffn_exps_bucket_map_bk[b] = dn_maps[(size_t) b];
        }
        if (legacy_b2) {
            layer.ffn_exps_bucket_hot_map  = dn_maps[0];
            layer.ffn_exps_bucket_cold_map = dn_maps[1];
        }
        layer.ffn_exps_n_buckets = n_b;
        layer.ffn_exps_legacy_b2 = legacy_b2;
        if (perm_up) {
            const auto up_maps = build_or_reuse_maps(perm_up, counts_up, true);
            for (int b = 0; b < n_b; ++b) {
                layer.ffn_exps_bucket_map_up_bk[b] = up_maps[(size_t) b];
            }
        }
    }

    for (auto & [buft, ctx_ptr] : buft_ctxs) {
        ggml_backend_buffer_ptr buf;
        if (no_alloc) {
            buf.reset(ggml_backend_buft_alloc_buffer(buft, /*size=*/ 0));
            if (!buf) {
                throw std::runtime_error("moe-bucket: failed to allocate placeholder buffer for derived bucket maps");
            }
            ggml_backend_buffer_set_usage(buf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            for (const auto & pm : buft_maps[buft]) {
                for (int b = 0; b < pm.n_buckets; ++b) {
                    pm.maps[b]->buffer = buf.get();
                }
            }
        } else {
            buf.reset(ggml_backend_alloc_ctx_tensors_from_buft(ctx_ptr.get(), buft));
            if (!buf) {
                throw std::runtime_error("moe-bucket: failed to allocate device buffer for derived bucket maps");
            }
            ggml_backend_buffer_set_usage(buf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            for (const auto & pm : buft_maps[buft]) {
                for (int b = 0; b < pm.n_buckets; ++b) {
                    ggml_backend_tensor_set(pm.maps[b], pm.vals[(size_t) b].data(), 0, pm.vals[(size_t) b].size() * sizeof(float));
                }
            }
        }
        std::vector<ggml_backend_buffer_ptr> bufs;
        bufs.push_back(std::move(buf));
        pimpl->ctxs_bufs.emplace_back(std::move(ctx_ptr), std::move(bufs));
    }

    if (!no_alloc) {
        if (!has_moe_bucket_splits) {
            has_moe_bucket_splits = true;
            moe_bucket_max_count  = max_b;
            ggml_moe_bucket_split_add_ref(+1);
        }
        LLAMA_LOG_INFO("[moe-bucket] loaded %zu static %d-bucket fixed-stride MoE layers\n", n_unique, max_b);
    }
}

static void llama_hilo_forget(const llama_model * model);

llama_model::~llama_model() {
    llama_hilo_forget(this);
    // Join any background PLE warm-up threads while tensor buffers and mappings are still intact.
    ple_warm.reset();
    llama_head2_release(output);        // release two-stage head CUDA/host state before tearing down model buffers
    llama_hotcold_head_release(output); // release split hot/cold CUDA state before tearing down model buffers
    llama_outcold_release(this, output); // [OUTCOLD] counters + cold copy (the last model using the head)
    // Unpin host experts before moe_bank unregister and before pimpl destroys backing buffers/mappings.
    // When a tensor borrower shares pimpl, ~impl() preserves the exact reverse teardown order.
    if (pimpl && pimpl.use_count() == 1) {
        pimpl->ink_host_pin.reset();
    }
    llama_moe_nvme_global_release(this); // fork (NVMETIER): no-op unless LLAMA_MOE_NVME_TIER=1
    llama_moe_ram_tier_global_release(this); // fork (MOE-RAM-TIER): zero-overhead no-op when inactive
    if (has_moe_bucket_splits) {
        ggml_moe_bucket_split_add_ref(-1);
    }
    for (const void * data : moe_bank_registered) {
        ggml_moe_bank_unregister(data);
    }
    for (auto * lora : loras) {
        delete lora;
    }
#ifndef _WIN32
    for (int fd : b1_fds) {
        close(fd);
    }
#endif
}

void llama_model_base::load_stats(llama_model_loader & ml) {
    pimpl->n_elements = ml.n_elements;
    pimpl->n_bytes = ml.n_bytes;
}

void llama_model_base::load_hparams(llama_model_loader & ml) {
    const gguf_context * ctx = ml.metadata;

    // get metadata as string
    for (int i = 0; i < gguf_get_n_kv(ctx); i++) {
        gguf_type type = gguf_get_kv_type(ctx, i);
        if (type == GGUF_TYPE_ARRAY) {
            // only the string arrays listed here are kept, see llama_model_meta_arr_str()
            static const char * const kept_prefixes[] = { "tokenizer.tts_dict" };
            const std::string arr_name = gguf_get_key(ctx, i);
            const bool is_kept = std::any_of(std::begin(kept_prefixes), std::end(kept_prefixes), [&](const char * prefix) {
                return arr_name.rfind(prefix, 0) == 0;
            });
            if (is_kept && gguf_get_arr_type(ctx, i) == GGUF_TYPE_STRING) {
                auto & arr = gguf_kv_arr[arr_name];
                const size_t n = gguf_get_arr_n(ctx, i);
                arr.reserve(n);
                for (size_t j = 0; j < n; j++) {
                    arr.emplace_back(gguf_get_arr_str(ctx, i, j));
                }
            }
            continue;
        }
        const char * name = gguf_get_key(ctx, i);
        const std::string value = gguf_kv_to_str(ctx, i);
        gguf_kv.emplace(name, value);
    }

    // FITQ blobs cannot be cut into device slices: refuse the splits that would, before any buffer is made
    if (split_mode() == LLAMA_SPLIT_MODE_TENSOR || split_mode() == LLAMA_SPLIT_MODE_ROW) {
        for (const auto & [name, weight] : ml.weights_map) {
            if (ggml_type_is_fitq(weight.tensor->type)) {
                throw std::runtime_error(std::string(split_mode() == LLAMA_SPLIT_MODE_TENSOR ? "-sm tensor" : "-sm row") +
                    " is not supported for FITQ models, use -sm layer or one card");
            }
        }
    }
    load_hparams_hadamard(ml);

    // get general kv
    ml.get_key(LLM_KV_GENERAL_NAME, name, false);

    // everything past this point is not vocab-related
    // for CLIP models, we only need to load tensors, no hparams
    if (hparams.vocab_only || ml.get_arch() == LLM_ARCH_CLIP) {
        return;
    }

    ml.get_key(LLM_KV_CONTEXT_LENGTH,          hparams.n_ctx_train);
    ml.get_key(LLM_KV_VOCAB_SIZE_OUT,          hparams.n_vocab_out_impl, false);
    ml.get_key(LLM_KV_EMBEDDING_LENGTH,        hparams.n_embd);
    ml.get_key(LLM_KV_EMBEDDING_LENGTH_OUT,    hparams.n_embd_out_impl, false);
    ml.get_key(LLM_KV_ATTENTION_CAUSAL,        hparams.causal_attn,     false);
    ml.get_key(LLM_KV_POOLING_TYPE,            hparams.pooling_type,    false);
    ml.get_key(LLM_KV_CLASSIFIER_POOLING_TYPE, hparams.pooling_type_cls, false);
    ml.get_key(LLM_KV_CLASSIFIER_FREE_GUIDANCE, hparams.classifier_free_guidance, false);
    std::string act_cls;
    if (ml.get_key(LLM_KV_CLASSIFIER_ACTIVATION, act_cls, false)) {
        const auto it = LLM_CLS_ACT_TYPES_FROM_STRING.find(act_cls);
        GGML_ASSERT(it != LLM_CLS_ACT_TYPES_FROM_STRING.end() && "unsupported classifier activation");
        hparams.act_cls = it->second;
    }
    ml.get_key(LLM_KV_BLOCK_COUNT,             hparams.n_layer_all);
    GGML_ASSERT(hparams.n_layer_all > 0 && hparams.n_layer_all <= LLAMA_MAX_LAYERS);
    ml.get_key(LLM_KV_NEXTN_PREDICT_LAYERS,    hparams.n_layer_nextn,   false);
    GGML_ASSERT(hparams.n_layer_nextn <= hparams.n_layer_all);
    ml.get_key(LLM_KV_EXPERT_COUNT,            hparams.n_expert,        false);
    std::fill(hparams.n_expert_used_arr.begin(), hparams.n_expert_used_arr.end(), 0);
    ml.get_key_or_arr(LLM_KV_EXPERT_USED_COUNT, hparams.n_expert_used_arr, hparams.n_layer_all, false);
    ml.get_key(LLM_KV_EXPERT_GROUP_COUNT,      hparams.n_expert_groups, false);
    ml.get_key(LLM_KV_EXPERT_GROUP_USED_COUNT, hparams.n_group_used,    false);

    if (arch == LLM_ARCH_HUNYUAN_VL || arch == LLM_ARCH_HUNYUAN_DENSE) {
        if (hparams.n_expert <= 1) {
            hparams.n_expert = 0;
            std::fill(hparams.n_expert_used_arr.begin(), hparams.n_expert_used_arr.end(), 0);
        }
    }

    if (arch == LLM_ARCH_WAVTOKENIZER_DEC) {
        ml.get_key(LLM_KV_FEATURES_LENGTH,  hparams.n_embd);
        ml.get_key(LLM_KV_EMBEDDING_LENGTH, hparams.n_embd_out_impl);

        ml.get_key(LLM_KV_POSNET_EMBEDDING_LENGTH, hparams.posnet.n_embd);
        ml.get_key(LLM_KV_POSNET_BLOCK_COUNT,      hparams.posnet.n_layer);

        ml.get_key(LLM_KV_CONVNEXT_EMBEDDING_LENGTH, hparams.convnext.n_embd);
        ml.get_key(LLM_KV_CONVNEXT_BLOCK_COUNT,      hparams.convnext.n_layer);

        GGML_ASSERT(hparams.posnet.n_layer   <= hparams.n_layer_all);
        GGML_ASSERT(hparams.convnext.n_layer <= hparams.n_layer_all);
    }

    // models may route a different number of experts per layer, so validate the maximum
    uint32_t n_expert_used_max = hparams.n_expert_used_max();

    GGML_ASSERT(hparams.n_expert <= LLAMA_MAX_EXPERTS);
    GGML_ASSERT(n_expert_used_max <= hparams.n_expert);
    if (hparams.n_expert > 0) {
        GGML_ASSERT(n_expert_used_max > 0);
        GGML_ASSERT(hparams.n_expert_groups < hparams.n_expert);
        if (hparams.n_expert_groups > 1) {
            GGML_ASSERT(hparams.n_expert % hparams.n_expert_groups == 0);
            GGML_ASSERT(hparams.n_group_used > 0);
            GGML_ASSERT(hparams.n_group_used < hparams.n_expert_groups);
        }
    } else {
        GGML_ASSERT(n_expert_used_max == 0);
        GGML_ASSERT(hparams.n_expert_groups == 0);
    }

    std::fill(hparams.n_head_arr.begin(),       hparams.n_head_arr.end(),       0);
    std::fill(hparams.n_head_kv_arr.begin(),    hparams.n_head_kv_arr.end(),    0);
    std::fill(hparams.n_ff_arr.begin(),         hparams.n_ff_arr.end(),         0);
    std::fill(hparams.n_ff_exp_arr.begin(),     hparams.n_ff_exp_arr.end(),     0);

    std::fill(hparams.rope_sections.begin(), hparams.rope_sections.end(), 0);
    std::fill(hparams.rope_pattern.begin(),  hparams.rope_pattern.end(), 1);
    std::fill(hparams.is_swa_impl.begin(),   hparams.is_swa_impl.end(), 0);
    std::fill(hparams.is_recr_impl.begin(),  hparams.is_recr_impl.end(),  llm_arch_is_recurrent(ml.get_arch()) ? 1 : 0);
    std::fill(hparams.is_indexer_full_impl.begin(), hparams.is_indexer_full_impl.end(), 0);
    std::iota(hparams.kv_source_impl.begin(), hparams.kv_source_impl.end(), 0);

    std::fill(hparams.xielu_alpha_n.begin(), hparams.xielu_alpha_n.end(), 0.0f);
    std::fill(hparams.xielu_alpha_p.begin(), hparams.xielu_alpha_p.end(), 0.0f);
    std::fill(hparams.xielu_beta.begin(),    hparams.xielu_beta.end(), 0.0f);
    std::fill(hparams.xielu_eps.begin(),     hparams.xielu_eps.end(), 0.0f);

    std::fill(hparams.swiglu_clamp_exp.begin(),   hparams.swiglu_clamp_exp.end(),   0.0f);
    std::fill(hparams.swiglu_clamp_shexp.begin(), hparams.swiglu_clamp_shexp.end(), 0.0f);
    std::fill(hparams.swiglu_clamp.begin(),       hparams.swiglu_clamp.end(),       0.0f);

        ml.get_key_or_arr(LLM_KV_FEED_FORWARD_LENGTH,  hparams.n_ff_arr,   hparams.n_layer_all, false);
        ml.get_key(LLM_KV_FEED_FORWARD_PARALLEL_LENGTH, hparams.n_ff_par, false);
        ml.get_key_or_arr(LLM_KV_ATTENTION_HEAD_COUNT, hparams.n_head_arr, hparams.n_layer_all, false);

    // Populate deepstack_mapping_arr - initialized to -1 (no deepstack)
    std::fill(hparams.deepstack_mapping_arr.begin(), hparams.deepstack_mapping_arr.end(), -1);

    // n_head_kv is optional, default to n_head
    hparams.n_head_kv_arr = hparams.n_head_arr;

    ml.get_key_or_arr(LLM_KV_ATTENTION_HEAD_COUNT_KV, hparams.n_head_kv_arr, hparams.n_layer_all, false);

    // If a qwen4exp NextN layer omitted trailing array entries, mirror the final trunk layer's head counts.
    if (graph_family() == LLM_ARCH_QWEN4EXP && hparams.n_layer_nextn > 0 && hparams.n_layer() > 0) {
        const uint32_t last_trunk = hparams.n_layer() - 1;
        for (uint32_t il = hparams.n_layer(); il < hparams.n_layer_all; ++il) {
            if (hparams.n_head_arr[il] == 0 && hparams.n_head_arr[last_trunk] > 0) {
                hparams.n_head_arr[il] = hparams.n_head_arr[last_trunk];
            }
            if (hparams.n_head_kv_arr[il] == 0 && hparams.n_head_kv_arr[last_trunk] > 0) {
                hparams.n_head_kv_arr[il] = hparams.n_head_kv_arr[last_trunk];
            }
        }
    }

    bool rope_finetuned = false;
    ml.get_key(LLM_KV_ROPE_SCALING_FINETUNED, rope_finetuned, false);
    hparams.rope_finetuned = rope_finetuned;

    hparams.n_ctx_orig_yarn = hparams.n_ctx_train;
    ml.get_key(LLM_KV_ROPE_SCALING_ORIG_CTX_LEN, hparams.n_ctx_orig_yarn, false);

    // rope_freq_base (optional)
    hparams.rope_freq_base_train = 10000.0f;
    ml.get_key(LLM_KV_ROPE_FREQ_BASE, hparams.rope_freq_base_train, false);

    std::string rope_scaling("linear");
    ml.get_key(LLM_KV_ROPE_SCALING_TYPE, rope_scaling, false);
    hparams.rope_scaling_type_train = llama_rope_scaling_type_from_string(rope_scaling);
    GGML_ASSERT(hparams.rope_scaling_type_train != LLAMA_ROPE_SCALING_TYPE_UNSPECIFIED);

    std::string rope_section_order("tyxz");
    ml.get_key(LLM_KV_ROPE_SECTION_ORDER, rope_section_order, false);
    hparams.rope_section_order = llama_rope_section_order_from_string(rope_section_order);
    if (hparams.rope_section_order == LLAMA_ROPE_SECTION_ORDER_UNSPECIFIED) {
        throw std::runtime_error("unknown rope section order: " + rope_section_order);
    }

    // TODO: Handle SWA metadata similarly when models start implementing it
    // rope_freq_scale (inverse of the kv) is optional
    float ropescale = 0.0f;
    if (!ml.get_key(LLM_KV_ROPE_SCALING_FACTOR, ropescale, false)) {
        // try the old key name
        ml.get_key(LLM_KV_ROPE_SCALE_LINEAR, ropescale, false);
    }
    hparams.rope_freq_scale_train = ropescale == 0.0f ? 1.0f : 1.0f/ropescale;

    ml.get_key(LLM_KV_ROPE_SCALING_ATTN_FACTOR,      hparams.rope_attn_factor,   false);
    ml.get_key(LLM_KV_ROPE_SCALING_ALPHA,            hparams.rope_scaling_alpha, false);
    // [UPSYNC] upstream reads the YaRN keys for every arch; the RC reads them only in the per-arch code (grok, k2-horizon,
    // laguna, mistral3). Opt-in LLAMA_YARN_KEYS_ALL=1 (it changes outputs of other YaRN-converted models).
    if (const char * e = getenv("LLAMA_YARN_KEYS_ALL"); e && atoi(e) != 0) {
        ml.get_key(LLM_KV_ROPE_SCALING_YARN_EXT_FACTOR,  hparams.yarn_ext_factor,    false);
        ml.get_key(LLM_KV_ROPE_SCALING_YARN_ATTN_FACTOR, hparams.yarn_attn_factor,   false);
        ml.get_key(LLM_KV_ROPE_SCALING_YARN_BETA_FAST,   hparams.yarn_beta_fast,     false);
        ml.get_key(LLM_KV_ROPE_SCALING_YARN_BETA_SLOW,   hparams.yarn_beta_slow,     false);
    }

    // non-transformer models do not have attention heads
    if (hparams.n_head() > 0) {
        // gpt-neox n_rot = rotary_pct * (n_embd / n_head)
        // gpt-j n_rot = rotary_dim

        hparams.n_embd_head_k_full = hparams.n_embd / hparams.n_head();
        ml.get_key(LLM_KV_ATTENTION_KEY_LENGTH, hparams.n_embd_head_k_full, false);

        hparams.n_embd_head_v_full = hparams.n_embd / hparams.n_head();
        ml.get_key(LLM_KV_ATTENTION_VALUE_LENGTH, hparams.n_embd_head_v_full, false);

        // sanity check for n_rot (optional)
        hparams.n_rot_full = hparams.n_embd_head_k_full;

        ml.get_key(LLM_KV_ROPE_DIMENSION_COUNT, hparams.n_rot_full, false);

        if (arch == LLM_ARCH_LLAMA || arch == LLM_ARCH_DECI || arch == LLM_ARCH_FALCON || arch == LLM_ARCH_LLAMA_EMBED) {
            if (hparams.n_rot_full != hparams.n_embd_head_k_full) {
                throw std::runtime_error(format("invalid n_rot: %u, expected %u", hparams.n_rot_full, hparams.n_embd_head_k_full));
            }
        }
    } else {
        hparams.n_rot_full = 0;
        hparams.n_embd_head_k_full = 0;
        hparams.n_embd_head_v_full = 0;
    }

    // head size and n_rot for SWA layers
    {
        hparams.n_embd_head_k_swa = hparams.n_embd_head_k_full;
        hparams.n_embd_head_v_swa = hparams.n_embd_head_v_full;
        ml.get_key(LLM_KV_ATTENTION_KEY_LENGTH_SWA, hparams.n_embd_head_k_swa, false);
        ml.get_key(LLM_KV_ATTENTION_VALUE_LENGTH_SWA, hparams.n_embd_head_v_swa, false);

        hparams.n_rot_swa = hparams.n_rot_full;
        ml.get_key(LLM_KV_ROPE_DIMENSION_COUNT_SWA, hparams.n_rot_swa, false);
    }

    // for classifier models
    ml.get_arr(LLM_KV_CLASSIFIER_OUTPUT_LABELS, classifier_labels, false);
    if (!classifier_labels.empty()) {
        hparams.n_cls_out = classifier_labels.size();
    }

    // for decision models
    ml.get_arr(LLM_KV_DECISION_LABELS, decision_labels, false);

    // per-arch hparams
    load_arch_hparams(ml);

    // looped core (qwen35 / qwen4exp loop.count T > 1): the pass slots run the core layers' weights under their own
    // KV / recurrent-state slots, which the -sm tensor split map does not know (it looks weights up by slot index), so a
    // tensor-split load would abort. Refuse with a named reason; llama-server's automatic 2-GPU tensor split skips these
    // files and keeps the layer split.
    if (n_layer_loop_slots > 0 && split_mode() == LLAMA_SPLIT_MODE_TENSOR) {
        throw std::runtime_error(format("-sm tensor does not support looped-core files yet (%u pass slots); "
                "use -sm layer, or LLAMA_LOOP_PASSES=1 for the stock single-pass model", n_layer_loop_slots));
    }

    pimpl->n_bytes = ml.n_bytes;

    pimpl->desc_str = arch_name() + " " + type_name() + " " + ml.ftype_name();

    pimpl->ftype = ml.ftype;

    if (hparams.f_max_alibi_bias > 0.0f) {
        hparams.use_alibi = true;
    }

    hparams.rope_type = llama_model_rope_type(this);

    if (hparams.rope_section_order != LLAMA_ROPE_SECTION_ORDER_TYXZ && hparams.n_pos_per_embd() != 4) {
        throw std::runtime_error("rope section order " + llama_rope_section_order_name(hparams.rope_section_order) + " requires M-RoPE");
    }
}

void llama_model_base::load_vocab(llama_model_loader & ml) {
    const auto kv = LLM_KV(arch);

    vocab.load(ml, kv);
}

ggml_tensor * llama_model::create_derived_tensor(ggml_backend_buffer_type_t buft, ggml_type type, int64_t ne0, int64_t ne1, const char * name) {
    ggml_init_params ip = { /*.mem_size =*/ ggml_tensor_overhead(), /*.mem_buffer =*/ NULL, /*.no_alloc =*/ true };
    ggml_context_ptr ctx { ggml_init(ip) };
    if (!ctx) {
        throw std::runtime_error("failed to create a derived tensor context");
    }
    ggml_tensor * t = ggml_new_tensor_2d(ctx.get(), type, ne0, ne1);
    ggml_set_name(t, name);
    // no_alloc (memory-fit dry run): a 0-size placeholder buffer like the loader's weights; memory_breakdown sizes the
    // context from its tensors. The caller must not read or write the tensor.
    ggml_backend_buffer_ptr buf { no_alloc() ? ggml_backend_buft_alloc_buffer(buft, /*size =*/ 0) :
            ggml_backend_alloc_ctx_tensors_from_buft(ctx.get(), buft) };
    if (!buf) {
        throw std::runtime_error(format("unable to allocate the %s buffer for %s", ggml_backend_buft_name(buft), name));
    }
    if (no_alloc()) {
        t->buffer = buf.get();
    }
    ggml_backend_buffer_set_usage(buf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    std::vector<ggml_backend_buffer_ptr> bufs;
    bufs.emplace_back(std::move(buf));
    pimpl->ctxs_bufs.emplace_back(std::move(ctx), std::move(bufs));
    return t;
}

static bool llama_head2_prepare(ggml_tensor * output, const ggml_tensor * tok_embd, float softcap, int64_t n_vocab);
static bool llama_hotcold_head_prepare(const llama_model * model, ggml_tensor * output, const ggml_tensor * tok_embd);
static bool llama_outcold_prepare(const llama_model * model, ggml_tensor * output, const ggml_tensor * tok_embd);
static void llama_outcold_add_user(const llama_model * model, const ggml_tensor * output);
static bool llama_outcold_is_prepared(const ggml_tensor * output);
static void llama_head2_release(const ggml_tensor * output);
static void llama_hotcold_head_release(const ggml_tensor * output);
static void llama_outcold_release(const llama_model * model, const ggml_tensor * output);
static void llama_q8p_prepare(const std::vector<ggml_context *> & ctxs, const std::unordered_set<const ggml_tensor *> & not_weights);
void llama_model_base::load_prec_policy(llama_model_loader & ml) {
    // the reference computes the router in F32: https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash/blob/60d8d70770c6776ff598c94bb586a859a38244f1/inference/model.py#L565
    if (hparams.expert_gating_func == LLAMA_EXPERT_GATING_FUNC_TYPE_SQRT_SOFTPLUS || hparams.expert_router_f32) {
        for (const auto & layer : layers) {
            prec_policy.set_acc(layer.ffn_gate_inp, GGML_PREC_F32);
        }
    }

    if (getenv("LLAMA_MOE_AMAX_SKIP") != nullptr) {
        LLAMA_LOG_WARN("LLAMA_MOE_AMAX_SKIP is set - the MoE amax rescaling is disabled\n");

        if (llm_arch_mmid_down_bf16(arch)) {
            for (const auto & layer : layers) {
                if (layer.ffn_down_exps) {
                    prec_policy.set_src1(layer.ffn_down_exps, GGML_PREC_BF16);
                }
            }
        }
    }

    // per-tensor activation precision policy
    prec_policy.load(ml, *this);
}

struct ink_host_load {
    // A non-null state records an early decision, even if the weights stay on the normal load path.
    std::unique_ptr<llama_ink_host_buffer> state;
    ggml_context * ctx = nullptr;
    ggml_backend_buffer_ptr buffer;
};

static ink_host_load prepare_ink_host_load(const llama_model & model, llama_model_loader & ml, int n_gpu_layers, bool use_mlock) {
    // fork (PINHOST-PARTIAL): an explicit planner cap opts into the direct path; LLAMA_PINHOST=0 and
    // LLAMA_PINHOST_DIRECT=0 still turn it off
    auto pin_cfg = llama_moe_host_pin_config::from_env();
    const char * pinhost_env = getenv("LLAMA_PINHOST");
    const bool pinhost_unset = !pinhost_env || !*pinhost_env;
    const char * direct_env = getenv("LLAMA_PINHOST_DIRECT");
    const bool plan_explicit = pin_cfg.explicitly_requested() && !(pin_cfg.is_windows && !pin_cfg.windows_opt_in) &&
            (pinhost_unset || llama_ink_host_mode() != llama_pinhost_mode::off) &&
            !(direct_env && *direct_env && atoi(direct_env) == 0);
    if (pin_cfg.any_invalid() && !ml.no_alloc) {
        LLAMA_LOG_WARN("%s: [PINHOST-PARTIAL] ignored invalid LLAMA_MOE_HOST_PIN_*:%s%s%s%s%s\n", __func__,
                pin_cfg.budget_invalid ? " BUDGET_GIB" : "", pin_cfg.layers_invalid ? " LAYERS" : "",
                pin_cfg.reserve_invalid ? " RESERVE_MIB" : "", pin_cfg.order_invalid ? " ORDER" : "",
                pin_cfg.windows_invalid ? " WINDOWS" : "");
    }
    const auto log_wddm_guard = []() {
        static std::atomic<int> said{-1};
        if (llama_log_once(said)) {
            LLAMA_LOG_WARN("%s: [PINHOST-PARTIAL] WDDM guard: partial pinning skipped on Windows "
                    "(LLAMA_MOE_HOST_PIN_WINDOWS=1 opts in)\n", "prepare_ink_host_load");
        }
    };

    if ((!llama_ink_host_direct_enabled() && !plan_explicit) || llama_ink_host_has_overrides() || ml.no_alloc || ml.files.empty() ||
            ml.use_moe_arena || llama_moe_nvme_enabled() || llama_moe_ram_tier_explicit() || ml.overlay_idx >= 0 || n_gpu_layers <= 0 ||
            model.hparams.n_expert == 0 || model.n_devices() != 1 || model.devices.empty() ||
            !llama_ink_stream::wanted(model) || (ml.use_mmap && use_mlock)) {
        if (plan_explicit && !ml.no_alloc) {
            LLAMA_LOG_WARN("%s: [PINHOST-PARTIAL] LLAMA_MOE_HOST_PIN_* caps do not apply to this load "
                    "(direct expert buffer not available)\n", __func__);
        }
        return {};
    }
    const auto dev = model.devices.front().dev;
    if (ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_GPU ||
            strcmp(ggml_backend_reg_name(ggml_backend_dev_backend_reg(dev)), "CUDA") != 0) {
        return {};
    }

    if (pin_cfg.explicitly_requested() && pin_cfg.is_windows && !pin_cfg.windows_opt_in) {
        log_wddm_guard();
    }

    const auto pin_mode = plan_explicit && pinhost_unset ? llama_pinhost_mode::on : llama_ink_host_mode();
    ink_host_load load;
    if (ml.use_mmap && pin_mode == llama_pinhost_mode::off) {
        load.state = std::make_unique<llama_ink_host_buffer>();
        return load;
    }

    std::unordered_map<const ggml_tensor *, ggml_context *> host_ctx;
    for (const auto & [key, ctx] : ml.ctx_map) {
        if (key.lazy || key.buft != ggml_backend_cpu_buffer_type()) {
            continue;
        }
        for (auto * t = ggml_get_first_tensor(ctx.get()); t; t = ggml_get_next_tensor(ctx.get(), t)) {
            host_ctx.emplace(t, ctx.get());
        }
    }

    // Respect n_trunk (skip MTP layers unless compact partial MoE drafter placed MTP routed experts on host)
    // and skip hot-bank layers and strided interleaved experts.
    const int n_trunk = std::min((int) model.layers.size(), (int) model.hparams.n_layer());
    const bool compact_mtp_host = ml.load_mtp && (ml.compact_draft_moe_mode == 1 || ml.compact_draft_moe_mode == 5);
    const bool compact_ext_host = ml.compact_draft_moe_mode == 2 || ml.compact_draft_moe_mode == 6;
    const int n_pin_layers = (compact_mtp_host || compact_ext_host) ? (int) model.layers.size() : n_trunk;
    std::vector<std::vector<ggml_tensor *>> groups;
    std::vector<int> group_layer; // first layer of each group
    std::vector<int> group_visits; // looped layers share the group's tensors
    for (int il = 0; il < n_pin_layers; ++il) {
        const auto & layer = model.layers[il];
        if (layer.ffn_exps_hot_map != nullptr) {
            continue;
        }
        auto experts = llama_ink_host_layer_experts(layer);
        ggml_context * ctx = nullptr;
        bool eligible = !experts.empty();
        for (const auto * t : experts) {
            const auto it = host_ctx.find(t);
            if (it == host_ctx.end() || t->data || t->buffer || t->view_src || t->extra || !ggml_is_contiguous(t) ||
                    (ctx && ctx != it->second)) {
                eligible = false;
                break;
            }
            ctx = it->second;
        }
        if (!eligible) {
            continue;
        }
        const auto dup = std::find(groups.begin(), groups.end(), experts);
        if (dup != groups.end()) {
            ++group_visits[dup - groups.begin()];
            continue;
        }
        if (load.ctx && load.ctx != ctx) {
            return {};
        }
        load.ctx = ctx;
        groups.push_back(std::move(experts));
        group_layer.push_back(il);
        group_visits.push_back(1);
    }
    if (groups.empty()) {
        return {};
    }

    const auto gpu_buft = ggml_backend_dev_buffer_type(dev);
    const size_t page = llama_ink_host_page_size();
    const size_t align = std::max<size_t>(256, ggml_backend_buft_get_alignment(gpu_buft));
    struct ink_place { ggml_tensor * tensor; size_t offset; };
    struct ink_group { std::vector<ink_place> places; size_t offset = 0; size_t span = 0; };
    std::vector<llama_ink_host_layer_layout> layouts(groups.size());
    std::set<const ggml_tensor *> packed_tensors;
    size_t total = 0;
    for (size_t g = 0; g < groups.size(); ++g) {
        if (total > SIZE_MAX - page) {
            return {};
        }
        total = GGML_PAD(total, page);
        llama_ink_host_layout_layer(groups[g], gpu_buft, align, layouts[g]);
        if (layouts[g].span == 0 || total > SIZE_MAX - layouts[g].span) {
            return {};
        }
        for (const auto * t : groups[g]) {
            if (!packed_tensors.insert(t).second) {
                return {};
            }
        }
        total += layouts[g].span;
    }
    if (total > SIZE_MAX - page) {
        return {};
    }
    total = GGML_PAD(total, page);

    load.state = std::make_unique<llama_ink_host_buffer>();
    bool partial = plan_explicit;
    if (ml.use_mmap && pin_mode == llama_pinhost_mode::automatic) {
        const size_t avail_ram = llama_moe_arena::available_memory();
        size_t ram_total = llama_moe_arena::total_memory();
        if (ram_total == 0) {
            ram_total = llama_moe_host_total_ram_bytes();
        }
        const auto fit = llama_ink_host_auto_fit(
                total, avail_ram, ram_total, llama_ink_host_headroom(), /*check_avail_with_bytes=*/ true, pin_cfg.is_windows);
        if (!partial && fit.wddm_capped) {
            LLAMA_LOG_WARN("%s: [PINHOST] auto %s (WDDM cap): %.2f GiB of host experts exceeds %.2f GiB "
                    "Windows WDDM pinned-RAM cap (%.1f GiB total RAM, free RAM %.1f GiB, need %.1f GiB); LLAMA_PINHOST=1 forces\n",
                    __func__, pin_cfg.windows_opt_in ? "defers to the host pin planner" : "keeps mmap",
                    total / 1073741824.0, fit.wddm_cap / 1073741824.0,
                    ram_total / 1073741824.0, avail_ram / 1073741824.0, fit.need_bytes / 1073741824.0);
        } else {
            LLAMA_LOG_WARN("%s: [PINHOST] auto %s: %.2f GiB of host experts, free RAM %.1f GiB, need %.1f GiB\n",
                    __func__, partial ? "defers to the host pin planner" : fit.ok ? "uses the final direct buffer" : "keeps mmap",
                    total / 1073741824.0, avail_ram / 1073741824.0, fit.need_bytes / 1073741824.0);
        }
        if (!fit.ok && !partial) {
            if (pin_cfg.is_windows && !pin_cfg.windows_opt_in) {
                log_wddm_guard();
                return load;
            }
            partial = true;
        }
    }

    std::vector<ink_group> chosen(groups.size()); // an empty group stays on the normal path
    std::vector<char> use(groups.size(), partial ? 0 : 1);
    llama_moe_pin_plan plan;
    if (partial) {
        std::vector<llama_moe_pin_layer_cand> cands(groups.size());
        for (size_t g = 0; g < groups.size(); ++g) {
            cands[g] = { group_layer[g], GGML_PAD(layouts[g].span, page), (double) group_visits[g] };
        }
        pin_cfg.use_mmap  = ml.use_mmap;
        pin_cfg.no_host   = model.no_host();
        pin_cfg.n_devices = model.n_devices();
        // never keep less free than the PINHOST headroom (LLAMA_PINHOST_HEADROOM_MIB)
        const uint64_t headroom_mib = (uint64_t) (llama_ink_host_headroom() / 1048576.0);
        pin_cfg.reserve_mib = std::max(pin_cfg.has_reserve ? pin_cfg.reserve_mib : 0, headroom_mib);
        pin_cfg.has_reserve = true;
        size_t ram_total = llama_moe_arena::total_memory(); // cgroup-aware
        if (ram_total == 0) {
            ram_total = llama_moe_host_total_ram_bytes();
        }
        const auto budget = compute_safe_pin_budget_bytes(pin_cfg, ram_total, llama_moe_arena::available_memory(), 0);
        plan = plan_moe_host_pinning(cands, budget.budget,
                pin_cfg.has_layers ? (size_t) std::min<uint64_t>(pin_cfg.max_layers, SIZE_MAX) : SIZE_MAX, pin_cfg.order);
        LLAMA_LOG_WARN("%s: [PINHOST-PARTIAL] selected=%d/%d layers pinned=%.1f MiB budget=%.1f MiB reserve=%.1f MiB order=%s\n",
                __func__, (int) plan.selected_layers.size(), (int) groups.size(), plan.planned_bytes / 1048576.0,
                budget.budget / 1048576.0, budget.effective_reserve / 1048576.0, llama_moe_pin_order_name(pin_cfg.order));
        if (plan.selected_layers.empty()) {
            return load;
        }
        for (const int32_t il : plan.selected_layers) {
            use[std::find(group_layer.begin(), group_layer.end(), il) - group_layer.begin()] = 1;
        }
    }

    // pack the chosen layers in layer order
    total = 0;
    for (size_t g = 0; g < groups.size(); ++g) {
        if (!use[g]) {
            continue;
        }
        total = GGML_PAD(total, page);
        chosen[g].offset = total;
        chosen[g].span = layouts[g].span;
        for (size_t i = 0; i < groups[g].size(); ++i) {
            chosen[g].places.push_back({ groups[g][i], total + layouts[g].offs[i] });
        }
        total += layouts[g].span;
    }
    total = GGML_PAD(total, page);

    void * raw = llama_ink_host_alloc(total);
    if (!raw) {
        LLAMA_LOG_WARN("%s: [PINHOST] cannot allocate a %.2f GiB direct expert buffer; using the normal path\n",
                __func__, total / 1073741824.0);
        return load;
    }
    std::shared_ptr<void> mem(raw, [total](void * ptr) { llama_ink_host_free(ptr, total); });
    ggml_backend_buffer_ptr buffer(ggml_backend_cpu_buffer_from_ptr(raw, total));
    if (!buffer) {
        LLAMA_LOG_WARN("%s: [PINHOST] no CPU buffer for the direct expert block; using the normal path\n", __func__);
        return load;
    }
    ggml_backend_buffer_set_usage(buffer.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

    const auto unassign = [](const ink_group & group) {
        for (const auto & assigned : group.places) {
            assigned.tensor->data = nullptr;
            assigned.tensor->buffer = nullptr;
        }
    };
    const auto assign = [&](const ink_group & group) {
        for (const auto & place : group.places) {
            if (ggml_backend_tensor_alloc(buffer.get(), place.tensor, (char *) raw + place.offset) != GGML_STATUS_SUCCESS) {
                unassign(group);
                return false;
            }
        }
        return true;
    };
    bool assigned_ok = true;
    if (partial) {
        // a failed layer and all of lower priority keep the normal path
        plan.execute_alloc([&](int32_t il, size_t) {
            return assign(chosen[std::find(group_layer.begin(), group_layer.end(), il) - group_layer.begin()]);
        });
        assigned_ok = !plan.selected_layers.empty();
        if (plan.fallback_triggered) {
            LLAMA_LOG_WARN("%s: [PINHOST-PARTIAL] cannot assign %zu layers; they use the normal path\n",
                    __func__, plan.reverted_layers.size());
            for (const int32_t il : plan.reverted_layers) {
                use[std::find(group_layer.begin(), group_layer.end(), il) - group_layer.begin()] = 0;
            }
        }
    } else {
        for (const auto & group : chosen) {
            if (!assign(group)) {
                assigned_ok = false;
                break;
            }
        }
        if (!assigned_ok) {
            for (const auto & group : chosen) {
                unassign(group);
            }
        }
    }
    if (!assigned_ok) {
        LLAMA_LOG_WARN("%s: [PINHOST] cannot assign the direct expert tensors; using the normal path\n", __func__);
        return load;
    }

    packed_tensors.clear();
    std::vector<std::pair<size_t, size_t>> spans;
    for (size_t g = 0; g < groups.size(); ++g) {
        if (use[g]) {
            packed_tensors.insert(groups[g].begin(), groups[g].end());
            spans.emplace_back(chosen[g].offset, chosen[g].span);
        }
    }
    const size_t n_layers = spans.size();

    load.state->mem = std::move(mem);
    load.state->size = total;
    load.state->spans = std::move(spans);
    load.state->mlocked = use_mlock;
    load.state->pin_mode = pin_mode;
    load.buffer = std::move(buffer);
    ml.ink_host_tensors.swap(packed_tensors);
    LLAMA_LOG_WARN("%s: [PINHOST] %zu expert tensors preassigned to one %.2f GiB direct host buffer (%zu layers, pin %d)\n",
            __func__, ml.ink_host_tensors.size(), total / 1073741824.0, n_layers, static_cast<int>(pin_mode));
    return load;
}

bool llama_model_base::load_tensors(llama_model_loader & ml) {
    const auto & split_mode   = params.split_mode;
    const bool use_mlock      = params.load_mode == LLAMA_LOAD_MODE_MLOCK || params.load_mode == LLAMA_LOAD_MODE_MMAP_MLOCK;
    const auto & tensor_split = params.tensor_split;

    const int n_layer_all = hparams.n_layer_all;
    const int n_gpu_layers = this->n_gpu_layers();

    const bool use_mmap_buffer = true;

    this->ml = &ml; // to be used by create_tensor() and load_arch_tensors()

    if (params.moe_keep_on_gpu && ml.use_moe_arena) {
        std::vector<size_t> gpu_free;
        const auto add_gpu = [&](ggml_backend_dev_t dev) {
            size_t free, total;
            ggml_backend_dev_memory(dev, &free, &total);
            gpu_free.push_back(free);
        };
        if (devices.size() == 1 && ggml_backend_dev_type(devices[0].dev) == GGML_BACKEND_DEVICE_TYPE_META) {
            // -sm tensor: every GPU holds a slice of every layer, equal ones without --tensor-split, so the fullest GPU decides
            for (size_t i = 0; i < ggml_backend_meta_dev_n_devs(devices[0].dev); ++i) {
                add_gpu(ggml_backend_meta_dev_simple_dev(devices[0].dev, i));
            }
            if (!gpu_free.empty() && (tensor_split == nullptr || std::all_of(tensor_split, tensor_split + gpu_free.size(), [](float x) { return x == 0.0f; }))) {
                gpu_free.assign(gpu_free.size(), *std::min_element(gpu_free.begin(), gpu_free.end()));
            }
        } else {
            for (const auto & dev : devices) {
                if (ggml_backend_dev_type(dev.dev) != GGML_BACKEND_DEVICE_TYPE_GPU) {
                    gpu_free.clear();
                    break;
                }
                add_gpu(dev.dev);
            }
        }
        ml.keep_experts_on_gpu(n_layer_all, n_gpu_layers, gpu_free, tensor_split);
    } else {
        ml.keep_placed_merged_experts(n_layer_all, n_gpu_layers);
    }
    if (params.moe_lock_host_experts) {
        ml.lock_host_experts(n_layer_all, n_gpu_layers);
    }

    if (ml.use_mmap && params.load_mode == LLAMA_LOAD_MODE_AUTO) {
        for (const auto & dev : devices) {
            ggml_backend_dev_props props;
            ggml_backend_dev_get_props(dev.dev, &props);
            if (!props.caps.mmap_support) {
                ml.use_mmap = false;
                break;
            }
        }
    }

    // fork (NANOOG, LLAMA_NANO_OG_AUTO=1, off by default): Nano with host experts reads into anonymous memory when it fits the free
    // RAM so the experts can be page-locked for ONEGRAPH (a read-only file mapping cannot be). One log line either way.
    nano_og_auto = false; // per model: another model loaded later never changes this one
    if (llama_arch_is_nano(arch, hparams.indexer_n_head) && llama_moe_og_nano_auto_wanted()) { // Nano only (Flash: 8 indexer heads): the one predicate
        const bool has_ot = params.tensor_buft_overrides && params.tensor_buft_overrides[0].pattern;
        const char * skip = nullptr; // why the auto decision does not apply at all (one log line either way)
        if (!ml.use_mmap || params.load_mode != LLAMA_LOAD_MODE_AUTO) { skip = "-lm / --load-mode none / --mlock given"; }
        else if (ml.no_alloc)                     { skip = "dry run (no_alloc, --fit)"; }
        else if (ml.use_moe_arena)                { skip = "the expert arena is on"; }
        else if (llama_moe_ram_tier_explicit())   { skip = "the RAM tier is explicit"; }
        else if (llama_moe_nvme_enabled())        { skip = "the NVMe tier is on"; }
        else if (!has_ot || n_gpu_layers <= 0)    { skip = "no host experts (--cpu-moe / -ot) or no GPU layers"; }
        else if ((uint32_t) n_gpu_layers < (uint32_t) n_layer_all + 1) { skip = "partial -ngl (layers left on the CPU)"; } // full offload = n_layer_all + 1
        else if (devices.size() != 1)             { skip = "more than one device (use one card or -sm none)"; }
        else if ([&] { ggml_backend_dev_props dp; ggml_backend_dev_get_props(devices[0].dev, &dp); return !dp.caps.host_buffer; }()) { skip = "the device has no pinned host buffers (GGML_CUDA_NO_PINNED / backend)"; }
        else if (ggml_backend_dev_type(devices[0].dev) != GGML_BACKEND_DEVICE_TYPE_GPU ||
                 strcmp(ggml_backend_reg_name(ggml_backend_dev_backend_reg(devices[0].dev)), "CUDA") != 0) { skip = "the device is not a CUDA GPU (ONEGRAPH page-locks through CUDA)"; }
        else if (!params.moe_cache_expected) { skip = "the caller did not confirm an expert cache for this load (only the server path does; --moe-cache off / trace / ...)"; }
        if (skip) {
            if (!ml.no_alloc) {
                LLAMA_LOG_INFO("%s: [NANOOG] off: %s: mmap, regular lookups\n", __func__, skip);
            }
        } else {
            // the pinned footprint: the tensors that really land in host memory (an -ot / --cpu-moe override with a host buffer type
            // matches them by name: experts placed on the GPU and the MTP layer's on the GPU are not counted) plus the token embedding
            // same rule as the loader: the FIRST override (in order) whose pattern matches the tensor decides its buffer, device overrides
            // included; Nano hot-bucket names match by their cold name; MTP-block tensors only take an override that names them (nextn / the
            // block id), like the loader's MTP exception. Routed experts are counted on both sides of the coverage ratio (same name test the
            // RAM tier uses, no routing tables); every other host allocation goes to host_other.
            struct ov_rule { std::regex re; bool host; std::string pat; ggml_backend_buffer_type_t buft; };
            std::vector<ov_rule> rules;
            for (const auto * o = params.tensor_buft_overrides; o->pattern != nullptr; ++o) {
                const bool host = o->buft && (ggml_backend_buft_is_host(o->buft) || strncmp(ggml_backend_buft_name(o->buft), "CPU", 3) == 0); // CPU_REPACK is host memory too
                rules.push_back({ std::regex(o->pattern), host, o->pattern, o->buft });
            }
            size_t exp_bytes = 0, host_other = 0, exp_all = 0; // host routed experts, other host tensors, all routed experts
            bool overflow = false;
            auto add = [&](size_t & acc, size_t nb) { if (nb > SIZE_MAX - acc) { overflow = true; } else { acc += nb; } };
            const int n_main_layers = (int) (ml.n_phys_trunk_layers != UINT32_MAX ? ml.n_phys_trunk_layers : hparams.n_layer()); // the loader's trunk boundary
            size_t foot_base = 0; // the a7ae48a9d admission figure: every tensor matched by ANY host override (no order, no MTP rule) + the embedding
            // placement of one tensor name by the loader's rules (first match in order; MTP exception); name = the tensor, mtp/bid its block
            auto host_of = [&](const std::string & name, bool mtp_gpu, int bid) {
                std::string match = name;
                if (const size_t pos = match.find("_exps_hot."); pos != std::string::npos) {
                    match = match.substr(0, pos) + "_exps_cold." + match.substr(pos + 10);
                }
                for (const auto & r : rules) {
                    if (mtp_gpu && llama_ot_skipped_for_kept_mtp(r.pat.c_str(), r.buft, bid)) {
                        continue; // the loader's rule: a broad host override does not move a kept-on-GPU MTP block (device overrides do apply)
                    }
                    if (std::regex_search(match, r.re)) { return r.host; } // first match wins, host or device
                }
                return false;
            };
            for (const auto & kv : ml.weights_map) {
                if (!kv.second.tensor) { continue; }
                const size_t nb = ggml_nbytes(kv.second.tensor);
                if (kv.first.find("token_embd.weight") != std::string::npos) { add(host_other, nb); add(foot_base, nb); continue; }
                { // baseline admission: any host rule matching the (normalized) name counts, in or out of the MTP block
                    std::string bm = kv.first;
                    if (const size_t pos = bm.find("_exps_hot."); pos != std::string::npos) { bm = bm.substr(0, pos) + "_exps_cold." + bm.substr(pos + 10); }
                    for (const auto & r : rules) { if (r.host && std::regex_search(bm, r.re)) { add(foot_base, nb); break; } }
                }
                const bool is_exp = llama_moe_ram_tier_is_expert_name(kv.first.c_str());
                int bid = -1;
                const bool has_bid = sscanf(kv.first.c_str(), "blk.%d.", &bid) == 1;
                const bool is_mtp = has_bid && n_main_layers > 0 && bid >= n_main_layers;
                if (is_mtp && !ml.load_mtp) { continue; } // TENSOR_SKIP: the loader discards the MTP block, it is neither host nor GPU memory
                const bool compact_mtp_exp_host = (params.compact_draft_moe_mode == 1 || params.compact_draft_moe_mode == 5) &&
                        ml.load_mtp && is_mtp && is_exp;
                const bool mtp_gpu = !compact_mtp_exp_host && llama_mtp_kept_on_gpu(ml.load_mtp, is_mtp, /*layer_has_gpu=*/ true); // full offload here: the MTP layer is on a GPU
                // S1: the loader puts a .scale / .input_scale beside its weight before it looks at the overrides: follow the weight
                std::string place_name = kv.first;
                for (const char * suf : { ".input_scale", ".scale" }) {
                    const size_t sl = strlen(suf);
                    if (place_name.size() > sl && place_name.compare(place_name.size() - sl, sl, suf) == 0) {
                        place_name = place_name.substr(0, place_name.size() - sl) + ".weight";
                        break;
                    }
                }
                const bool host = compact_mtp_exp_host || host_of(place_name, mtp_gpu, bid);
                if (is_exp) { add(exp_all, nb); }
                if (host) { add(is_exp ? exp_bytes : host_other, nb); }
            }
            // admission uses the larger of the accurate placement and the baseline figure: never engages where a7ae48a9d declined
            const size_t foot_acc = (overflow || host_other > SIZE_MAX - exp_bytes) ? SIZE_MAX : exp_bytes + host_other;
            const size_t foot = std::max(foot_acc, foot_base);
            // headroom (Jake 12-19: "We don't need that much safe floor for nano let it have actual space to run"): 3 GiB by default;
            // the RAMSAFE value applies only when the user set RAMSAFE (LLAMA_MOE_RAM_HEADROOM[_MIB]); LLAMA_NANO_OG_HEADROOM_GIB overrides
            size_t headroom = llama_moe_arena::ram_headroom_custom() ? llama_moe_arena::ram_headroom() : ((size_t) 3 << 30);
            if (const char * hv = getenv("LLAMA_NANO_OG_HEADROOM_GIB"); hv && hv[0]) {
                char * end = nullptr;
                const double g = strtod(hv, &end);
                if (end != hv && *end == '\0' && g >= 0.0 && g <= 1024.0) { // N5: no inf / overflow
                    headroom = (size_t) (g * 1073741824.0);
                } else {
                    LLAMA_LOG_WARN("%s: [NANOOG] LLAMA_NANO_OG_HEADROOM_GIB=%s is not a number in [0, 1024]: using the default %.1f GiB\n",
                            __func__, hv, headroom / 1073741824.0);
                }
            }
            size_t avail = llama_moe_arena::available_memory();
#ifdef _WIN32
            // an anonymous load is private commit: the commit budget must hold it too (-1 = unknown: mmap)
            const int64_t commit_mib = llama_moe_arena::commit_headroom_mib();
            const size_t  commit     = commit_mib < 0 ? 0 : (size_t) commit_mib << 20;
            avail = std::min(avail, commit);
#endif
            // --fit (or a hand -ot) that leaves some experts on the GPU also turns the expert cache off: the anonymous load would be pure RAM cost.
            // Full offload (--cpu-moe) leaves only the MTP layer's experts off the host (a few %): require >= 90% of the expert bytes on the host.
            if (exp_all == 0 || overflow) {
                LLAMA_LOG_INFO("%s: [NANOOG] off: cannot size the routed experts (total %zu bytes%s): mmap, regular lookups\n",
                        __func__, exp_all, overflow ? ", size overflow" : "");
            } else if (exp_bytes == 0) {
                LLAMA_LOG_INFO("%s: [NANOOG] off: no routed expert is placed in host memory: mmap, regular lookups\n", __func__);
            } else
            if (exp_bytes > 0 && exp_all > 0 && exp_bytes < exp_all - exp_all/10) {
                LLAMA_LOG_INFO("%s: [NANOOG] off: partial expert offload (%.1f of %.1f GiB of experts on the host: --fit / -ot): mmap, regular lookups\n",
                        __func__, exp_bytes / 1073741824.0, exp_all / 1073741824.0);
            } else
            if (exp_bytes > 0 && foot != SIZE_MAX && avail > 1 && headroom <= SIZE_MAX - foot && avail >= foot + headroom) {
                ml.use_mmap = false;
                nano_og_auto = true;
                LLAMA_LOG_INFO("%s: [NANOOG] pinned footprint %.1f GiB (experts %.1f + host %.1f) + %.1f GiB headroom fit the free RAM (%.1f GiB): anonymous load, ONEGRAPH on\n",
                        __func__, foot / 1073741824.0, exp_bytes / 1073741824.0, host_other / 1073741824.0, headroom / 1073741824.0, avail / 1073741824.0);
            } else {
                LLAMA_LOG_INFO("%s: [NANOOG] off: pinned footprint %.1f GiB + %.1f GiB headroom do not fit the free RAM (%.1f GiB): mmap, regular lookups\n",
                        __func__, foot / 1073741824.0, headroom / 1073741824.0, avail / 1073741824.0);
            }
        }
    }

    // resolve AUTO on systems without mmap support (e.g. iGPUs): fall back to OFF unless mmap is in use; see #28160, #31943
    if (ml.lazy.mode == LLAMA_LAZY_MODE_AUTO && !ml.use_mmap) {
        for (const auto & dev : devices) {
            ggml_backend_dev_props props;
            ggml_backend_dev_get_props(dev.dev, &props);
            if (!props.caps.mmap_support) {
                ml.lazy.mode = LLAMA_LAZY_MODE_OFF;
                break;
            }
        }
    }

    const char * load_mode_name = params.load_mode == LLAMA_LOAD_MODE_AUTO
        ? llama_load_mode_name(ml.use_mmap ? LLAMA_LOAD_MODE_MMAP : LLAMA_LOAD_MODE_NONE)
        : llama_load_mode_name(params.load_mode);

    LLAMA_LOG_INFO("%s: loading model tensors, this can take a while... (load_mode = %s)\n",
        __func__, load_mode_name);

    // build a list of buffer types for the CPU and GPU devices
    // fork: --numa tp shards the plain row layout, which a repacked weight does not have
    const bool numa_tp = llama_numa_tp() != nullptr;
    if (numa_tp && params.use_extra_bufts) {
        LLAMA_LOG_INFO("%s: --numa tp: weight repacking is off\n", __func__);
    }
    pimpl->cpu_buft_list = make_cpu_buft_list(devices, params.use_extra_bufts && !numa_tp, params.no_host);
    for (const auto & dev : devices) {
        buft_list_t buft_list = make_gpu_buft_list(dev.dev, split_mode, tensor_split);
        // add CPU buffer types as a fallback
        buft_list.insert(buft_list.end(), pimpl->cpu_buft_list.begin(), pimpl->cpu_buft_list.end());
        pimpl->gpu_buft_list.emplace(dev.dev, std::move(buft_list));
    }

    ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    if (cpu_dev == nullptr) {
        throw std::runtime_error(format("%s: no CPU backend found", __func__));
    }

    // calculate the split points
    bool all_zero = tensor_split == nullptr || std::all_of(tensor_split, tensor_split + n_devices(), [](float x) { return x == 0.0f; });
    std::vector<float> splits(n_devices());
    if (all_zero) {
        // default split, by free memory
        for (size_t i = 0; i < n_devices(); ++i) {
            ggml_backend_dev_t dev = devices[i].dev;
            size_t total;
            size_t free;
            ggml_backend_dev_memory(dev, &free, &total);

            // devices can return 0 bytes for free and total memory if they do not
            // have any to report. in this case, we will use the host memory as a fallback
            // fixes: https://github.com/ggml-org/llama.cpp/issues/18577
            if (free == 0 && total == 0) {
                ggml_backend_dev_memory(cpu_dev, &free, &total);
            }
            splits[i] = free;
        }
    } else {
        std::copy(tensor_split, tensor_split + n_devices(), splits.begin());
    }

    // sum and normalize the splits to get the split points
    float split_sum = 0.0f;
    for (size_t i = 0; i < n_devices(); ++i) {
        split_sum += splits[i];
        splits[i] = split_sum;
    }
    if (split_sum <= 0.0f) {
        // all devices reported zero free memory (e.g. a fitted primary model packed
        // the GPU before a draft model load) - normalizing would produce NaN split
        // points and an out-of-range device index below. fall back to a uniform split.
        LLAMA_LOG_WARN("%s: all device split weights are zero, falling back to a uniform split\n", __func__);
        for (size_t i = 0; i < n_devices(); ++i) {
            splits[i] = float(i + 1) / n_devices();
        }
    } else {
        for (size_t i = 0; i < n_devices(); ++i) {
            splits[i] /= split_sum;
        }
    }

    const int i_gpu_start = std::max(n_layer_all + 1 - n_gpu_layers, 0);
    const int act_gpu_layers = devices.empty() ? 0 : std::min(n_gpu_layers, n_layer_all + 1);
    // [PP-PIPE-BAL] Optional 50/50 transformer-layer split on 2-GPU -sm layer (LLAMA_MOE_CACHE_PP_PIPE_BAL=1, default OFF).
    // Default auto-split includes the output head slot in act_gpu_layers, yielding e.g. 15/13 (54/46) on 28-layer Nano;
    // shifting one layer to GPU1 balances pipelined stages at 14/14 (50/50). Confirm GPU1 <= 23,552 MiB before enabling.
    if (all_zero && n_devices() == 2 && split_mode == LLAMA_SPLIT_MODE_LAYER &&
            n_layer_loop_slots == 0 && i_gpu_start == 0 && act_gpu_layers == n_layer_all + 1 && n_layer_all >= 2) {
        const char * bal_env = getenv("LLAMA_MOE_CACHE_PP_PIPE_BAL");
        if (bal_env && bal_env[0] && atoi(bal_env) != 0) {
            const int half = n_layer_all / 2;
            splits[0] = (float(half) - 0.5f) / float(act_gpu_layers);
            splits[1] = 1.0f;
            if (!no_alloc()) {
                LLAMA_LOG_WARN("%s: [PP-PIPE-BAL] balanced 2-GPU layer split: %d/%d transformer layers (output on %s; LLAMA_MOE_CACHE_PP_PIPE_BAL=1)\n",
                        __func__, half, n_layer_all - half, ggml_backend_dev_name(devices.at(1).dev));
            }
        }
    }
    auto get_layer_buft_list = [&](int il) -> llama_model::impl::layer_dev {
        const bool is_swa = il < n_layer_all && hparams.is_swa(il);
        if (il < i_gpu_start || (il - i_gpu_start) >= act_gpu_layers) {
            LLAMA_LOG_DEBUG("load_tensors: layer %3d assigned to device %s, is_swa = %d\n", il, ggml_backend_dev_name(cpu_dev), is_swa);
            return {cpu_dev, &pimpl->cpu_buft_list};
        }
        const int layer_gpu = std::min<int>(
            std::upper_bound(splits.begin(), splits.begin() + n_devices(), float(il - i_gpu_start)/act_gpu_layers) - splits.begin(),
            (int) n_devices() - 1);
        auto * dev = devices.at(layer_gpu).dev;
        LLAMA_LOG_DEBUG("load_tensors: layer %3d assigned to device %s, is_swa = %d\n", il, ggml_backend_dev_name(dev), is_swa);
        return {dev, &pimpl->gpu_buft_list.at(dev)};
    };

    // assign the input layer
    // there is very little benefit to offloading the input layer, so always keep it on the CPU
    pimpl->dev_input = { cpu_dev, &pimpl->cpu_buft_list };

    // assign the repeating layers to the devices according to the splits
    pimpl->dev_layer.resize(n_layer_all);
    for (int il = 0; il < n_layer_all; ++il) {
        pimpl->dev_layer[il] = get_layer_buft_list(il);
    }

    // assign the output layer
    pimpl->dev_output = get_layer_buft_list(n_layer_all);

    // LLAMA_TSPLIT_HALF_SYNC=1 (opt-in) takes precedence over the default head split: replicated Attention/GDN and a
    // head-split attention cannot both hold, so a Qwen 3.5 load that passes the static half-sync checks keeps attention
    // replicated (the VRAM headroom check runs later, in the latch). LLAMA_TSPLIT_SJKV_HEADS=1 still forces the split, and
    // then half sync falls back with a named reason.
    if (get_split_state_ud.sj_kvarn && !get_split_state_ud.sjkv_heads_veto && split_mode == LLAMA_SPLIT_MODE_TENSOR &&
            get_split_state_ud.n_devices > 1 && !llama_tsplit_sjkv_heads_explicit() && llama_tsplit_sjkv_heads_enabled(*this)) {
        const char * hs_env    = getenv("LLAMA_TSPLIT_HALF_SYNC");
        const char * exact_env = getenv("LLAMA_SM_TENSOR_EXACT");
        if (hs_env != nullptr && atoi(hs_env) != 0 &&
                llama_tsplit_half_sync_check(arch, get_split_state_ud.n_devices, hparams.mix_enabled, hparams.n_ff_par,
                    n_layer_loop_slots, /*sjkv_heads_on =*/ false, exact_env != nullptr && atoi(exact_env) != 0, 0, 0) == nullptr) {
            get_split_state_ud.sjkv_heads_veto = true;
            if (!no_alloc()) {
                LLAMA_LOG_WARN("%s: LLAMA_TSPLIT_HALF_SYNC=1 takes precedence: SJ-KVaRN KV head split off for this load "
                        "(attention runs replicated; LLAMA_TSPLIT_SJKV_HEADS=1 forces the split and disables half sync)\n", __func__);
            }
        }
    }

    // fork (SJKV-HEADS): the default (LLAMA_TSPLIT_SJKV_HEADS unset) head-split SJ-KVaRN attention (Qwen 3.5, Gemma 4)
    // needs every full-attention layer and its weights on the -sm tensor device and no LSA/elastic KV; otherwise it stays replicated
    if (get_split_state_ud.sj_kvarn && !get_split_state_ud.sjkv_heads_veto && llama_tsplit_sjkv_heads_enabled(*this) &&
            !llama_tsplit_sjkv_heads_explicit() && split_mode == LLAMA_SPLIT_MODE_TENSOR) {
        std::string why;
        const int n_check = arch == LLM_ARCH_GEMMA4_ASSISTANT ? n_layer_all : (int) hparams.n_layer();
        for (int il = 0; il < n_check && why.empty(); ++il) {
            if (hparams.is_recr(il) || hparams.n_head_kv(il) == 0) {
                continue;
            }
            const ggml_backend_dev_t d = pimpl->dev_layer[il].dev;
            if (d == nullptr || ggml_backend_dev_type(d) != GGML_BACKEND_DEVICE_TYPE_META) {
                why = format("layer %d is not on the -sm tensor device (-ngl below all layers)", il);
            }
        }
        if (why.empty() && params.tensor_buft_overrides) {
            static const char * names[] = { "attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_qkv.weight",
                                            "attn_output.weight", "attn_q_norm.weight", "attn_k_norm.weight", "rope_freqs.weight" };
            for (const auto * o = params.tensor_buft_overrides; o->pattern != nullptr && why.empty(); ++o) {
                const std::regex re(o->pattern);
                for (int il = 0; il < n_check && why.empty(); ++il) {
                    if (hparams.is_recr(il) || hparams.n_head_kv(il) == 0) {
                        continue;
                    }
                    for (const char * n : names) {
                        if (std::regex_search("blk." + std::to_string(il) + "." + n, re)) {
                            why = format("-ot '%s' moves attention weights", o->pattern);
                            break;
                        }
                    }
                }
            }
        }
        if (why.empty() && llama_lsa_cfg().mode != llama_lsa_config::OFF &&
                (!llama_lsa_cfg().headsplit || llama_lsa_cfg().per_head || llama_lsa_cfg().resident_sticky != 0.0)) {
            why = !llama_lsa_cfg().headsplit ? "LSA (LLAMA_LSA_MODE) is on (set LLAMA_LSA_HEADSPLIT=1 to enable head split)"
                : llama_lsa_cfg().per_head ? "LSA per-head mode (LLAMA_LSA_PER_HEAD)"
                : "LSA sticky residency (LLAMA_LSA_RESIDENT_STICKY)";
        }
        if (why.empty()) {
            if (const char * ee = getenv("LLAMA_ELASTIC_KV"); ee && atoi(ee) != 0) {
                why = "LLAMA_ELASTIC_KV is on";
            }
        }
        const size_t n_dev_ss = get_split_state_ud.n_devices;
        if (why.empty() && params.tensor_split != nullptr) {
            for (size_t j = 1; j < n_dev_ss; ++j) {
                if (params.tensor_split[j] != params.tensor_split[0]) {
                    why = "uneven -ts";
                    break;
                }
            }
        }
        for (int il = 0; il < n_check && why.empty(); ++il) {
            if (!hparams.is_recr(il) && hparams.n_head_kv(il) > 0 && n_dev_ss > 0 && hparams.n_head_kv(il) % n_dev_ss != 0) {
                why = format("layer %d has %u KV heads, not a multiple of %zu devices", il, hparams.n_head_kv(il), n_dev_ss);
            }
        }
        if (!why.empty()) {
            get_split_state_ud.sjkv_heads_veto = true;
            LLAMA_LOG_INFO("%s: SJ-KVaRN attention runs replicated on every device (the default head split is off: %s; "
                    "LLAMA_TSPLIT_SJKV_HEADS=1 forces it)\n", __func__, why.c_str());
        }
    }

    // fork (MTP-SJKV-HEADS): built-in MTP nextn layers stay independently vetted so partial -ngl or -ot on nextn
    // layers falls back to replicated MTP without vetoing the trunk head split.
    if (ml.load_mtp && get_split_state_ud.sj_kvarn && !get_split_state_ud.mtp_sjkv_heads_veto &&
            split_mode == LLAMA_SPLIT_MODE_TENSOR && get_split_state_ud.n_devices > 1 &&
            arch != LLM_ARCH_GEMMA4_ASSISTANT && hparams.n_layer_nextn > 0 &&
            llama_tsplit_mtp_sjkv_heads_enabled(*this)) {
        const bool mtp_explicit = llama_tsplit_mtp_sjkv_heads_explicit();
        std::string ot_why;
        if (params.tensor_buft_overrides) {
            static const char * names[] = { "attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_qkv.weight",
                                            "attn_output.weight", "attn_q_norm.weight", "attn_k_norm.weight", "rope_freqs.weight" };
            for (const auto * o = params.tensor_buft_overrides; o->pattern != nullptr && ot_why.empty(); ++o) {
                const std::regex re(o->pattern);
                for (int il = (int) hparams.n_layer(); il < n_layer_all && ot_why.empty(); ++il) {
                    if (hparams.is_recr(il) || hparams.n_head_kv(il) == 0) {
                        continue;
                    }
                    for (const char * n : names) {
                        if (std::regex_search("blk." + std::to_string(il) + "." + n, re)) {
                            ot_why = format("-ot '%s' moves MTP attention weights", o->pattern);
                            break;
                        }
                    }
                }
            }
        }
        if (!ot_why.empty()) {
            if (mtp_explicit) {
                throw std::runtime_error(format("LLAMA_TSPLIT_MTP_SJKV_HEADS=1 cannot split MTP attention when %s; "
                        "set LLAMA_TSPLIT_MTP_SJKV_HEADS=0 to run MTP attention replicated", ot_why.c_str()));
            }
            get_split_state_ud.mtp_sjkv_heads_veto = true;
            if (!no_alloc()) {
                LLAMA_LOG_INFO("%s: MTP SJ-KVaRN attention runs replicated on every device (default MTP head split is off: %s; "
                        "LLAMA_TSPLIT_MTP_SJKV_HEADS=0 disables explicitly)\n", __func__, ot_why.c_str());
            }
        } else if (!mtp_explicit) {
            std::string why;
            for (int il = (int) hparams.n_layer(); il < n_layer_all && why.empty(); ++il) {
                if (hparams.is_recr(il) || hparams.n_head_kv(il) == 0) {
                    continue;
                }
                const ggml_backend_dev_t d = pimpl->dev_layer[il].dev;
                if (d == nullptr || ggml_backend_dev_type(d) != GGML_BACKEND_DEVICE_TYPE_META) {
                    why = format("MTP layer %d is not on the -sm tensor device (-ngl below all layers)", il);
                }
            }
            if (why.empty() && llama_lsa_cfg().mode != llama_lsa_config::OFF &&
                    (!llama_lsa_cfg().headsplit || llama_lsa_cfg().per_head || llama_lsa_cfg().resident_sticky != 0.0)) {
                why = !llama_lsa_cfg().headsplit ? "LSA (LLAMA_LSA_MODE) is on (set LLAMA_LSA_HEADSPLIT=1 to enable head split)"
                    : llama_lsa_cfg().per_head ? "LSA per-head mode (LLAMA_LSA_PER_HEAD)"
                    : "LSA sticky residency (LLAMA_LSA_RESIDENT_STICKY)";
            }
            if (why.empty()) {
                if (const char * ee = getenv("LLAMA_ELASTIC_KV"); ee && atoi(ee) != 0) {
                    why = "LLAMA_ELASTIC_KV is on";
                }
            }
            const size_t n_dev_ss = get_split_state_ud.n_devices;
            if (why.empty() && params.tensor_split != nullptr) {
                for (size_t j = 1; j < n_dev_ss; ++j) {
                    if (params.tensor_split[j] != params.tensor_split[0]) {
                        why = "uneven -ts";
                        break;
                    }
                }
            }
            for (int il = (int) hparams.n_layer(); il < n_layer_all && why.empty(); ++il) {
                if (!hparams.is_recr(il) && hparams.n_head_kv(il) > 0 && n_dev_ss > 0 && hparams.n_head_kv(il) % n_dev_ss != 0) {
                    why = format("MTP layer %d has %u KV heads, not a multiple of %zu devices", il, hparams.n_head_kv(il), n_dev_ss);
                }
            }
            if (!why.empty()) {
                get_split_state_ud.mtp_sjkv_heads_veto = true;
                if (!no_alloc()) {
                    LLAMA_LOG_INFO("%s: MTP SJ-KVaRN attention runs replicated on every device (default MTP head split is off: %s; "
                            "LLAMA_TSPLIT_MTP_SJKV_HEADS=1 forces it)\n", __func__, why.c_str());
                }
            }
        }
    }

    // fork (LOOPSPLIT): a looped core's repeat slots reuse the weights of the physical layer they repeat. Splitting by slot
    // put every physical layer (all weights) on the first devices and the repeat slots' KV and graph on the last ones, so
    // each pass slot ran across cards (Inkling 2 Mini -sm layer on 2x RTX 3090: ~1 s per verify round at ~1% GPU util vs
    // 18 ms with -ts 1,0). With a full offload, split over the physical layers + output instead and give each repeat slot
    // its physical layer's device. A partial offload keeps the slot split (the fit's per-device growth assumes it);
    // LLAMA_LOOP_SPLIT_PHYS=0 = old slot split everywhere.
    {
        const char * e = getenv("LLAMA_LOOP_SPLIT_PHYS");
        const bool on = !e || !e[0] || atoi(e) != 0;
        std::vector<int> rank(n_layer_all, -1); // position of each physical layer among the physical layers
        int n_phys = 0;
        bool looped = false;
        for (int il = 0; il < n_layer_all; ++il) {
            const int ip = layer_weight_slot(il);
            if (ip == il) {
                rank[il] = n_phys++;
            } else if (ip < 0 || ip >= il) {
                throw std::runtime_error(format("%s: slot %d repeats layer %d, not an earlier layer", __func__, il, ip));
            } else {
                looped = true;
            }
        }
        const bool full = i_gpu_start == 0 && act_gpu_layers == n_layer_all + 1;
        if (on && looped && full && n_devices() > 1 && split_mode == LLAMA_SPLIT_MODE_LAYER) {
            auto dev_at = [&](int pos) -> llama_model::impl::layer_dev {
                const int layer_gpu = std::min<int>(
                    std::upper_bound(splits.begin(), splits.begin() + n_devices(), float(pos)/(n_phys + 1)) - splits.begin(),
                    (int) n_devices() - 1);
                auto * dev = devices.at(layer_gpu).dev;
                return {dev, &pimpl->gpu_buft_list.at(dev)};
            };
            for (int il = 0; il < n_layer_all; ++il) {
                if (rank[il] >= 0) {
                    pimpl->dev_layer[il] = dev_at(rank[il]);
                }
            }
            pimpl->dev_output = dev_at(n_phys);
            int n_moved = 0;
            for (int il = 0; il < n_layer_all; ++il) {
                const int ip = layer_weight_slot(il);
                if (ip != il) {
                    n_moved += pimpl->dev_layer[il].dev != pimpl->dev_layer[ip].dev;
                    pimpl->dev_layer[il] = pimpl->dev_layer[ip];
                }
            }
            int n_dev1 = 0;
            for (int il = 0; il < n_layer_all; ++il) {
                n_dev1 += rank[il] >= 0 && pimpl->dev_layer[il].dev != pimpl->dev_layer[0].dev;
            }
            LLAMA_LOG_WARN("%s: [LOOPSPLIT] -sm layer over %zu devices: %d physical layers split, %d of them off the first "
                    "layer's device; %d repeat slots follow their layer (%d moved); output on %s (LLAMA_LOOP_SPLIT_PHYS=0 = slot "
                    "split)\n", __func__, n_devices(), n_phys, n_dev1, n_layer_all - n_phys, n_moved,
                    ggml_backend_dev_name(pimpl->dev_output.dev));
        }
        // a looped core spread over 2+ GPUs crosses the cards on every pass; without peer access each crossing is staged
        // through the host (Taichi 2x RTX 3090, no P2P: Inkling 2 Mini decode ~5x slower than one card even with the
        // physical split above). Say so and name the fast options.
        if (looped && split_mode == LLAMA_SPLIT_MODE_LAYER) {
            ggml_backend_dev_t gpu0 = nullptr;
            bool multi = false;
            for (int il = 0; il < n_layer_all; ++il) {
                ggml_backend_dev_t d = pimpl->dev_layer[il].dev;
                if (d == cpu_dev) {
                    continue;
                }
                if (!gpu0) {
                    gpu0 = d;
                } else if (d != gpu0) {
                    multi = true;
                    break;
                }
            }
            if (multi) {
                LLAMA_LOG_WARN("%s: [LOOPSPLIT] looped core split over several GPUs with -sm layer: every pass crosses the "
                        "cards (host-staged without P2P), decode can be several times slower than one card. Use one card "
                        "(-ts 1,0 or --device CUDA0) when the model fits%s\n", __func__,
                        arch == LLM_ARCH_INKLING2_LOOP ? ", or LLAMA_INK_TSPLIT=1 -sm tensor for two cards" : "");
            }
        }
    }

    const auto TENSOR_NOT_REQUIRED = llama_model_loader::TENSOR_NOT_REQUIRED;

    // create tensors for the weights
    {
        // TODO: move to a separate function
        const auto tn = LLM_TN(arch);

        const int64_t n_expert = hparams.n_expert;

        if (n_expert > 0 && hparams.n_expert_used_max() == 0) {
            throw std::runtime_error("model has expert layers but no expert layers are used");
        }

        layers.resize(n_layer_all);

        // call the per-model loading function
        load_arch_tensors(ml);

        for (int i = 0; i < n_layer_all; ++i) {
            auto & layer = layers[i];

            if (hparams.has_kv(i)) {
                const bool attn_skipped = !layer.wk && !layer.wqkv && !layer.wq_a && !layer.wkv && !layer.wkv_a_mqa;
                const int kv_scale_flags = TENSOR_NOT_REQUIRED | (attn_skipped ? llama_model_loader::TENSOR_SKIP : 0);
                layer.k_cache_s = create_tensor(tn(LLM_TENSOR_ATTN_K, "k_scale", i), {1}, kv_scale_flags);
                layer.v_cache_s = create_tensor(tn(LLM_TENSOR_ATTN_V, "v_scale", i), {1}, kv_scale_flags);

                if ((layer.k_cache_s && layer.k_cache_s->type != GGML_TYPE_F32) ||
                    (layer.v_cache_s && layer.v_cache_s->type != GGML_TYPE_F32)) {
                    throw std::runtime_error(format("KV cache scales for layer %d must be F32", i));
                }
            }

            // attention weight scales (per-tensor, shape {1})
            if (!layer.wq_s && layer.wq) {
                layer.wq_s = create_tensor(tn(LLM_TENSOR_ATTN_Q,   "scale", i), {1}, TENSOR_NOT_REQUIRED);
            }
            if (!layer.wk_s && layer.wk) {
                layer.wk_s = create_tensor(tn(LLM_TENSOR_ATTN_K,   "scale", i), {1}, TENSOR_NOT_REQUIRED);
            }
            if (!layer.wv_s && layer.wv) {
                layer.wv_s = create_tensor(tn(LLM_TENSOR_ATTN_V,   "scale", i), {1}, TENSOR_NOT_REQUIRED);
            }
            if (!layer.wo_s && layer.wo) {
                layer.wo_s = create_tensor(tn(LLM_TENSOR_ATTN_OUT, "scale", i), {1}, TENSOR_NOT_REQUIRED);
            }
            if (!layer.wqkv_s && layer.wqkv) {
                layer.wqkv_s = create_tensor(tn(LLM_TENSOR_ATTN_QKV, "scale", i), {1}, TENSOR_NOT_REQUIRED);
            }
            if (!layer.wqkv_gate_s && layer.wqkv_gate) {
                layer.wqkv_gate_s = create_tensor(tn(LLM_TENSOR_ATTN_GATE, "scale", i), {1}, TENSOR_NOT_REQUIRED);
            }

            // dense FFN weight scales (per-tensor, shape {1})
            if (!layer.ffn_gate_s && layer.ffn_gate) {
                layer.ffn_gate_s = create_tensor(tn(LLM_TENSOR_FFN_GATE, "scale", i), {1}, TENSOR_NOT_REQUIRED);
            }
            if (!layer.ffn_down_s && layer.ffn_down) {
                layer.ffn_down_s = create_tensor(tn(LLM_TENSOR_FFN_DOWN, "scale", i), {1}, TENSOR_NOT_REQUIRED);
            }
            if (!layer.ffn_up_s && layer.ffn_up) {
                layer.ffn_up_s = create_tensor(tn(LLM_TENSOR_FFN_UP, "scale", i), {1}, TENSOR_NOT_REQUIRED);
            }
            if (!layer.ffn_gate_shexp_s && layer.ffn_gate_shexp) {
                layer.ffn_gate_shexp_s = create_tensor(tn(LLM_TENSOR_FFN_GATE_SHEXP, "scale", i), {1}, TENSOR_NOT_REQUIRED);
            }
            if (!layer.ffn_down_shexp_s && layer.ffn_down_shexp) {
                layer.ffn_down_shexp_s = create_tensor(tn(LLM_TENSOR_FFN_DOWN_SHEXP, "scale", i), {1}, TENSOR_NOT_REQUIRED);
            }
            if (!layer.ffn_up_shexp_s && layer.ffn_up_shexp) {
                layer.ffn_up_shexp_s = create_tensor(tn(LLM_TENSOR_FFN_UP_SHEXP, "scale", i), {1}, TENSOR_NOT_REQUIRED);
            }

            // MoE expert weight scales (per-expert, shape {n_expert})
            if (!layer.ffn_gate_exps_s && layer.ffn_gate_exps) {
                layer.ffn_gate_exps_s = create_tensor(tn(LLM_TENSOR_FFN_GATE_EXPS, "scale", i), {n_expert}, TENSOR_NOT_REQUIRED);
            }
            if (!layer.ffn_down_exps_s && layer.ffn_down_exps) {
                layer.ffn_down_exps_s = create_tensor(tn(LLM_TENSOR_FFN_DOWN_EXPS, "scale", i), {n_expert}, TENSOR_NOT_REQUIRED);
            }
            if (!layer.ffn_up_exps_s && layer.ffn_up_exps) {
                layer.ffn_up_exps_s = create_tensor(tn(LLM_TENSOR_FFN_UP_EXPS, "scale", i), {n_expert}, TENSOR_NOT_REQUIRED);
                if (layer.ffn_up_exps_s && layer.ffn_gate_up_exps) {
                    throw std::runtime_error(format("ffn_up_exps.scale and ffn_gate_up_exps.weight both exist for layer %d", i));
                }
            }
            if (!layer.ffn_up_exps_s && layer.ffn_gate_up_exps) {
                layer.ffn_up_exps_s = create_tensor(tn(LLM_TENSOR_FFN_GATE_UP_EXPS, "scale", i), {n_expert}, TENSOR_NOT_REQUIRED);
            }

            // recurrent / linear-attention weight scales (per-tensor, shape {1})
            if (!layer.ssm_in_s && layer.ssm_in) {
                layer.ssm_in_s = create_tensor(tn(LLM_TENSOR_SSM_IN, "scale", i), {1}, TENSOR_NOT_REQUIRED);
            }
            if (!layer.ssm_out_s && layer.ssm_out) {
                layer.ssm_out_s = create_tensor(tn(LLM_TENSOR_SSM_OUT, "scale", i), {1}, TENSOR_NOT_REQUIRED);
            }
            if (!layer.ssm_alpha_s && layer.ssm_alpha) {
                layer.ssm_alpha_s = create_tensor(tn(LLM_TENSOR_SSM_ALPHA, "scale", i), {1}, TENSOR_NOT_REQUIRED);
            }
            if (!layer.ssm_beta_s && layer.ssm_beta) {
                layer.ssm_beta_s = create_tensor(tn(LLM_TENSOR_SSM_BETA, "scale", i), {1}, TENSOR_NOT_REQUIRED);
            }
            if (!layer.nextn.eh_proj_s && layer.nextn.eh_proj) {
                layer.nextn.eh_proj_s = create_tensor(tn(LLM_TENSOR_NEXTN_EH_PROJ, "scale", i), {1}, TENSOR_NOT_REQUIRED);
            }
            if (!layer.nextn.shared_head_head_s && layer.nextn.shared_head_head) {
                layer.nextn.shared_head_head_s = create_tensor(tn(LLM_TENSOR_NEXTN_SHARED_HEAD_HEAD, "scale", i), {1}, TENSOR_NOT_REQUIRED);
            }

            // input scales
            if (!layer.wq_in_s && layer.wq) {
                layer.wq_in_s = create_tensor(tn(LLM_TENSOR_ATTN_Q,   "input_scale", i), {1}, TENSOR_NOT_REQUIRED);
            }
            if (!layer.wk_in_s && layer.wk) {
                layer.wk_in_s = create_tensor(tn(LLM_TENSOR_ATTN_K,   "input_scale", i), {1}, TENSOR_NOT_REQUIRED);
            }
            if (!layer.wv_in_s && layer.wv) {
                layer.wv_in_s = create_tensor(tn(LLM_TENSOR_ATTN_V,   "input_scale", i), {1}, TENSOR_NOT_REQUIRED);
            }
            if (!layer.wo_in_s && layer.wo) {
                layer.wo_in_s = create_tensor(tn(LLM_TENSOR_ATTN_OUT, "input_scale", i), {1}, TENSOR_NOT_REQUIRED);
            }
            if (!layer.wqkv_in_s && layer.wqkv) {
                layer.wqkv_in_s = create_tensor(tn(LLM_TENSOR_ATTN_QKV, "input_scale", i), {1}, TENSOR_NOT_REQUIRED);
            }
            if (!layer.wqkv_gate_in_s && layer.wqkv_gate) {
                layer.wqkv_gate_in_s = create_tensor(tn(LLM_TENSOR_ATTN_GATE, "input_scale", i), {1}, TENSOR_NOT_REQUIRED);
            }
            if (!layer.ffn_gate_in_s && layer.ffn_gate) {
                layer.ffn_gate_in_s = create_tensor(tn(LLM_TENSOR_FFN_GATE, "input_scale", i), {1}, TENSOR_NOT_REQUIRED);
            }
            if (!layer.ffn_down_in_s && layer.ffn_down) {
                layer.ffn_down_in_s = create_tensor(tn(LLM_TENSOR_FFN_DOWN, "input_scale", i), {1}, TENSOR_NOT_REQUIRED);
            }
            if (!layer.ffn_up_in_s && layer.ffn_up) {
                layer.ffn_up_in_s = create_tensor(tn(LLM_TENSOR_FFN_UP, "input_scale", i), {1}, TENSOR_NOT_REQUIRED);
            }
            if (!layer.ffn_gate_exps_in_s && layer.ffn_gate_exps) {
                layer.ffn_gate_exps_in_s = create_tensor(tn(LLM_TENSOR_FFN_GATE_EXPS, "input_scale", i), {n_expert}, TENSOR_NOT_REQUIRED);
            }
            if (!layer.ffn_down_exps_in_s && layer.ffn_down_exps) {
                layer.ffn_down_exps_in_s = create_tensor(tn(LLM_TENSOR_FFN_DOWN_EXPS, "input_scale", i), {n_expert}, TENSOR_NOT_REQUIRED);
            }
            if (!layer.ffn_up_exps_in_s && layer.ffn_up_exps) {
                layer.ffn_up_exps_in_s = create_tensor(tn(LLM_TENSOR_FFN_UP_EXPS, "input_scale", i), {n_expert}, TENSOR_NOT_REQUIRED);
            }
            if (!layer.ffn_gate_shexp_in_s && layer.ffn_gate_shexp) {
                layer.ffn_gate_shexp_in_s = create_tensor(tn(LLM_TENSOR_FFN_GATE_SHEXP, "input_scale", i), {1}, TENSOR_NOT_REQUIRED);
            }
            if (!layer.ffn_down_shexp_in_s && layer.ffn_down_shexp) {
                layer.ffn_down_shexp_in_s = create_tensor(tn(LLM_TENSOR_FFN_DOWN_SHEXP, "input_scale", i), {1}, TENSOR_NOT_REQUIRED);
            }
            if (!layer.ffn_up_shexp_in_s && layer.ffn_up_shexp) {
                layer.ffn_up_shexp_in_s = create_tensor(tn(LLM_TENSOR_FFN_UP_SHEXP, "input_scale", i), {1}, TENSOR_NOT_REQUIRED);
            }
            if (!layer.ssm_in_in_s && layer.ssm_in) {
                layer.ssm_in_in_s = create_tensor(tn(LLM_TENSOR_SSM_IN, "input_scale", i), {1}, TENSOR_NOT_REQUIRED);
            }
            if (!layer.ssm_out_in_s && layer.ssm_out) {
                layer.ssm_out_in_s = create_tensor(tn(LLM_TENSOR_SSM_OUT, "input_scale", i), {1}, TENSOR_NOT_REQUIRED);
            }
            if (!layer.ssm_alpha_in_s && layer.ssm_alpha) {
                layer.ssm_alpha_in_s = create_tensor(tn(LLM_TENSOR_SSM_ALPHA, "input_scale", i), {1}, TENSOR_NOT_REQUIRED);
            }
            if (!layer.ssm_beta_in_s && layer.ssm_beta) {
                layer.ssm_beta_in_s = create_tensor(tn(LLM_TENSOR_SSM_BETA, "input_scale", i), {1}, TENSOR_NOT_REQUIRED);
            }
            if (!layer.nextn.eh_proj_in_s && layer.nextn.eh_proj) {
                layer.nextn.eh_proj_in_s = create_tensor(tn(LLM_TENSOR_NEXTN_EH_PROJ, "input_scale", i), {1}, TENSOR_NOT_REQUIRED);
            }
            if (!layer.nextn.shared_head_head_in_s && layer.nextn.shared_head_head) {
                layer.nextn.shared_head_head_in_s = create_tensor(tn(LLM_TENSOR_NEXTN_SHARED_HEAD_HEAD, "input_scale", i), {1}, TENSOR_NOT_REQUIRED);
            }
        }
        // output scales
        if (output) {
            // weight scale
            if (!output_s && (ml.get_weight(tn(LLM_TENSOR_OUTPUT, "scale").str().c_str()) ||
                              gguf_find_tensor(ml.metadata, tn(LLM_TENSOR_OUTPUT, "scale").str().c_str()) >= 0)) {
                output_s = create_tensor(tn(LLM_TENSOR_OUTPUT, "scale"), {1}, TENSOR_NOT_REQUIRED);
            }
            // input scale
            if (!output_in_s && (ml.get_weight(tn(LLM_TENSOR_OUTPUT, "input_scale").str().c_str()) ||
                                 gguf_find_tensor(ml.metadata, tn(LLM_TENSOR_OUTPUT, "input_scale").str().c_str()) >= 0)) {
                output_in_s = create_tensor(tn(LLM_TENSOR_OUTPUT, "input_scale"), {1}, TENSOR_NOT_REQUIRED);
            }
        }
        post_arch_tensors(ml);
    }
    load_arch_tensors_post(ml);
    // fork: EXL3 W[K,N,E] carries F16/F32 side tensors .suh[K,E] and .svh[N,E].
    // The file also carries the shared 128x128 Hadamard exl3_had128.weight. See build_lora_mm.
    {
        auto exl3_side_tensors = [&](ggml_tensor * w, llm_tensor t, int bid) {
            // decide from the FILE, not the field: a weight this context skips (e.g. the nextn layer in the main
            // context, or the trunk in the MTP context) still has .suh/.svh in the file that must be counted
            const ggml_tensor * meta = ml.get_tensor_meta(tn(t, "weight", bid).str().c_str());
            if (!meta || ggml_exl3_bits(meta->type) == 0) {
                return;
            }
            if (!w) {
                const int skip = TENSOR_NOT_REQUIRED | TENSOR_SKIP;
                create_tensor(tn(t, "suh", bid), {meta->ne[0], meta->ne[2]}, skip);
                create_tensor(tn(t, "svh", bid), {meta->ne[1], meta->ne[2]}, skip);
                return;
            }
            GGML_ASSERT(ggml_exl3_bits(w->type) != 0);
            exl3_side side;
            side.suh = create_tensor(tn(t, "suh", bid), {w->ne[0], w->ne[2]}, 0);
            side.svh = create_tensor(tn(t, "svh", bid), {w->ne[1], w->ne[2]}, 0);
            exl3_sides[w] = side;
        };
        exl3_side_tensors(output, LLM_TENSOR_OUTPUT, -1);
        for (int i = 0; i < n_layer_all; ++i) {
            auto & layer = layers[i];
            exl3_side_tensors(layer.wq,                 LLM_TENSOR_ATTN_Q,            i);
            exl3_side_tensors(layer.wk,                 LLM_TENSOR_ATTN_K,            i);
            exl3_side_tensors(layer.wv,                 LLM_TENSOR_ATTN_V,            i);
            exl3_side_tensors(layer.wo,                 LLM_TENSOR_ATTN_OUT,          i);
            exl3_side_tensors(layer.wqkv,               LLM_TENSOR_ATTN_QKV,          i);
            exl3_side_tensors(layer.wqkv_gate,          LLM_TENSOR_ATTN_GATE,         i);
            exl3_side_tensors(layer.wqkv_z,             LLM_TENSOR_ATTN_QKV_GATE,     i);
            exl3_side_tensors(layer.index_q_proj,       LLM_TENSOR_INDEXER_Q_PROJ,    i);
            exl3_side_tensors(layer.index_k_proj,       LLM_TENSOR_INDEXER_K_PROJ,    i);
            exl3_side_tensors(layer.ple_key,            LLM_TENSOR_PLE_KEY,           i);
            exl3_side_tensors(layer.ple_value,          LLM_TENSOR_PLE_VALUE,         i);
            exl3_side_tensors(layer.hc_attn_down,       LLM_TENSOR_HC_ATTN_DOWN,      i);
            exl3_side_tensors(layer.hc_attn_up,         LLM_TENSOR_HC_ATTN_UP,        i);
            exl3_side_tensors(layer.hc_attn_inject,     LLM_TENSOR_HC_ATTN_INJECT,    i);
            exl3_side_tensors(layer.hc_attn_down_inject, LLM_TENSOR_HC_ATTN_DOWN_INJECT, i);
            exl3_side_tensors(layer.hc_ffn_down,        LLM_TENSOR_HC_FFN_DOWN,       i);
            exl3_side_tensors(layer.hc_ffn_up,          LLM_TENSOR_HC_FFN_UP,         i);
            exl3_side_tensors(layer.hc_ffn_inject,      LLM_TENSOR_HC_FFN_INJECT,     i);
            exl3_side_tensors(layer.hc_ffn_down_inject, LLM_TENSOR_HC_FFN_DOWN_INJECT, i);
            exl3_side_tensors(layer.ffn_gate,           LLM_TENSOR_FFN_GATE,          i);
            exl3_side_tensors(layer.ffn_up,             LLM_TENSOR_FFN_UP,            i);
            exl3_side_tensors(layer.ffn_down,           LLM_TENSOR_FFN_DOWN,          i);
            exl3_side_tensors(layer.ffn_gate_shexp,     LLM_TENSOR_FFN_GATE_SHEXP,    i);
            exl3_side_tensors(layer.ffn_up_shexp,       LLM_TENSOR_FFN_UP_SHEXP,      i);
            exl3_side_tensors(layer.ffn_down_shexp,     LLM_TENSOR_FFN_DOWN_SHEXP,    i);
            const char * cpu_exl3 = getenv("GGML_CPU_EXL3");
            if (cpu_exl3 && strcmp(cpu_exl3, "1") == 0) {
                exl3_side_tensors(layer.ffn_gate_exps,    LLM_TENSOR_FFN_GATE_EXPS,    i);
                exl3_side_tensors(layer.ffn_up_exps,      LLM_TENSOR_FFN_UP_EXPS,      i);
                exl3_side_tensors(layer.ffn_down_exps,    LLM_TENSOR_FFN_DOWN_EXPS,    i);
                exl3_side_tensors(layer.ffn_gate_up_exps, LLM_TENSOR_FFN_GATE_UP_EXPS, i);
            }
            exl3_side_tensors(layer.ssm_in,             LLM_TENSOR_SSM_IN,            i);
            exl3_side_tensors(layer.ssm_out,            LLM_TENSOR_SSM_OUT,           i);
            exl3_side_tensors(layer.ssm_alpha,          LLM_TENSOR_SSM_ALPHA,         i);
            exl3_side_tensors(layer.ssm_beta,           LLM_TENSOR_SSM_BETA,          i);
            exl3_side_tensors(layer.ssm_beta_alpha_cat, LLM_TENSOR_SSM_BETA_ALPHA_CAT, i);
            exl3_side_tensors(layer.nextn.eh_proj,          LLM_TENSOR_NEXTN_EH_PROJ,          i);
            exl3_side_tensors(layer.nextn.shared_head_head, LLM_TENSOR_NEXTN_SHARED_HEAD_HEAD, i);
            exl3_side_tensors(layer.nextn.hc_head_down,     LLM_TENSOR_NEXTN_HC_HEAD_DOWN,     i);
            exl3_side_tensors(layer.nextn.hc_head_up,       LLM_TENSOR_NEXTN_HC_HEAD_UP,       i);
        }
        if (ml.get_tensor_meta(tn(LLM_TENSOR_EXL3_HAD128, "weight").str().c_str()) != nullptr) {
            exl3_had128 = create_tensor(tn(LLM_TENSOR_EXL3_HAD128, "weight"), {128, 128}, exl3_sides.empty() ? (TENSOR_NOT_REQUIRED | TENSOR_SKIP) : 0);
            LLAMA_LOG_INFO("%s: EXL3 weights: %zu tensors with .suh/.svh side vectors, shared 128-block Hadamard loaded\n",
                    __func__, exl3_sides.size());
        }
    }

    ml.done_getting_tensors();

    if (per_layer_tok_embd && ml.lazy.has(per_layer_tok_embd)) {
        LLAMA_LOG_INFO("%s: enabling prefetch for '%s'\n", __func__, per_layer_tok_embd->name);

        can_prefetch.insert(per_layer_tok_embd);
    }

    // populate tensors_by_name
    for (auto & [_, ctx_ptr] : ml.ctx_map) {
        for (auto * cur = ggml_get_first_tensor(ctx_ptr.get()); cur != NULL; cur = ggml_get_next_tensor(ctx_ptr.get(), cur)) {
            tensors_by_name.emplace_back(ggml_get_name(cur), cur);
        }
    }

    hydra_setup(); // HYDRA: after the tensor list exists (the auto picker sizes layers), before any buffer is allocated (the split-state callback reads the policy)

    // -sm tensor: the AITxV weights hold one code stream per row (or per ring) and one set of row scales behind it, so they
    // cannot be cut along the row. Say so before the file is read.
    if (params.split_mode == LLAMA_SPLIT_MODE_TENSOR) {
        for (const auto & [name, t] : tensors_by_name) {
            if (!ggml_is_aitvl(t->type) || t->buffer != nullptr) {
                continue;
            }
            const auto it = std::find_if(ml.ctx_map.begin(), ml.ctx_map.end(), [&](const auto & e) {
                return ggml_get_tensor(e.second.get(), name.c_str()) == t;
            });
            ggml_backend_dev_t dev = it == ml.ctx_map.end() ? nullptr : ggml_backend_buft_get_device(it->first.buft);
            if (dev == nullptr || ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_META) {
                continue;
            }
            const ggml_backend_meta_split_state ss = llama_meta_device_get_split_state(t, &get_split_state_ud);
            size_t n_parts = 0; // devices with a part of the row; one that holds the whole row is fine
            for (size_t j = 0; ss.axis == GGML_BACKEND_SPLIT_AXIS_0 && j < get_split_state_ud.n_devices; j++) {
                bool part = false;
                for (size_t is = 0; is < ss.n_segments; is++) {
                    part = part || ss.ne[is*get_split_state_ud.n_devices + j] != 0;
                }
                n_parts += part;
            }
            if (n_parts > 1) {
                throw std::runtime_error(format("tensor '%s' (%s) cannot be split over several devices with -sm tensor; use -sm layer",
                        name.c_str(), ggml_type_name(t->type)));
            }
        }
    }

    load_prec_policy(ml);

    const char * pin_borrowed = std::getenv("LLAMA_MTP_PIN_BORROWED_HOST");
    const bool private_dense = pin_borrowed && std::strcmp(pin_borrowed, "1") == 0 && !devices.empty() &&
        std::strcmp(ggml_backend_reg_name(ggml_backend_dev_backend_reg(devices.front().dev)), "CUDA") == 0;
    const bool private_embd = !private_dense && llama_model_loader::embd_host_enabled() &&
        ml.use_mmap && n_gpu_layers > 0 && !devices.empty() &&
        std::strcmp(ggml_backend_reg_name(ggml_backend_dev_backend_reg(devices.front().dev)), "CUDA") == 0 &&
        (ml.get_weight("output.weight") != nullptr || ml.get_weight("output.weight.hi") != nullptr ||
         ml.get_weight("output_tier_map") != nullptr);

    // Decide direct host expert placement before the loader maps or prefetches the file.
    auto ink_load = prepare_ink_host_load(*this, ml, n_gpu_layers, use_mlock);
    pimpl->ink_host = std::move(ink_load.state);
    ml.init_mappings(true, use_mlock ? &pimpl->mlock_mmaps : nullptr, private_dense, params.fit_ram,
            params.progress_callback, params.progress_callback_user_data, private_embd);
    prefetch_remaining.store(ml.prefetch_remaining, std::memory_order_relaxed);
    pimpl->mappings.reserve(ml.mappings.size());
    pimpl->moe_arena = ml.load_moe_arena(params.progress_callback, params.progress_callback_user_data, params.fit_ram,
            params.fit_ram_full_arena);
    moe_unpinned_bytes = pimpl->moe_arena ? 0 : ml.moe_unpinned_bytes;
    moe_unpinned_need  = pimpl->moe_arena ? 0 : ml.moe_unpinned_need;
    moe_unpinned_avail = pimpl->moe_arena ? 0 : ml.moe_unpinned_avail;

    // create the backend buffers
    // note: the buffers are owned by pimpl->ctxs_bufs, this is a raw-pointer view used to load the data
    std::vector<std::pair<ggml_context *, std::vector<ggml_backend_buffer_t>>> ctx_bufs;
    ctx_bufs.reserve(ml.ctx_map.size());

    // reserve hint: each context creates one buffer per file, or more when its tensors are spread
    //     across disjoint ranges of a file (see get_mapping_ranges)
    pimpl->ctxs_bufs.reserve(ml.ctx_map.size() * ml.files.size());

    for (auto & [ctx_key, ctx_ptr] : ml.ctx_map) {
        ggml_backend_buffer_type_t buft = ctx_key.buft;
        ggml_context * ctx = ctx_ptr.get();

        // skip contexts without tensors
        if (ggml_get_first_tensor(ctx) == nullptr) {
            continue;
        }
        bool allocated = true;
        for (auto * t = ggml_get_first_tensor(ctx); t; t = ggml_get_next_tensor(ctx, t)) {
            allocated = allocated && t->data != nullptr;
        }
        const bool has_ink_buffer = ink_load.buffer && ctx == ink_load.ctx;
        if (allocated && !has_ink_buffer) {
            pimpl->ctxs_bufs.emplace_back(std::move(ctx_ptr), std::vector<ggml_backend_buffer_ptr>{});
            ctx_bufs.emplace_back(ctx, std::vector<ggml_backend_buffer_t>{});
            continue;
        }

        // check if it is possible to use buffer_from_host_ptr with this buffer type
        ggml_backend_dev_t dev = ggml_backend_buft_get_device(buft);
        if (!dev) {
            // FIXME: workaround for CPU backend buft having a NULL device
            dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
            if (!dev) {
                throw std::runtime_error(format("%s: no CPU backend found", __func__));
            }
        }
        ggml_backend_dev_props props;
        ggml_backend_dev_get_props(dev, &props);
        bool buffer_from_host_ptr_supported = props.caps.buffer_from_host_ptr;
        bool is_default_buft = buft == ggml_backend_dev_buffer_type(dev);

        std::vector<ggml_backend_buffer_ptr> bufs;

        // a lazy context is mapped whatever the load mode, but the memory-fit pass maps nothing;
        // compact drafter host experts use a dedicated non-mmap host buffer so ONEGRAPH pin ranges
        // never overlap the trunk's mmap pages on a shared 4 KiB boundary.
        const bool is_lazy_mapped = ctx_key.lazy && !ml.no_alloc;
        const bool mapped_context = ctx_key.compact_draft_private
                ? false
                : (ml.tensor_source ? ctx_key.source_mapped : (ml.use_mmap || is_lazy_mapped));

        if (!allocated && !ml.files.empty() && mapped_context && use_mmap_buffer && buffer_from_host_ptr_supported && is_default_buft) {
            GGML_ASSERT(!ml.no_alloc);
            const size_t max_size = ggml_get_max_tensor_size(ctx);

            for (uint32_t idx = 0; idx < ml.files.size(); idx++) {
                // map the mmap regions that contain the tensors of this context
                // this is important for metal with apple silicon: a backend buffer pins everything it
                //     wraps, so the regions owned by the other contexts (lazy tensors read on demand
                //     from disk, MoE tensors kept on the CPU, etc) are left out and stay out of RAM
                // this also allows using partial offloading when the model size exceeds the metal buffer
                //     size, but not the RAM size
                void * addr = ml.mappings.at(idx)->addr();

                for (const auto & range : ml.get_mapping_ranges(idx, ctx)) {
                    ggml_backend_buffer_t buf = ggml_backend_dev_buffer_from_host_ptr(dev, (char *) addr + range.first, range.last - range.first, max_size);
                    if (buf == nullptr) {
                        throw std::runtime_error(format("unable to allocate %s buffer", ggml_backend_buft_name(buft)));
                    }
                    bufs.emplace_back(buf);
                }
            }
        } else if (!allocated) {
            ggml_backend_buffer_t buf;
            if (ml.no_alloc) {
                buf = ggml_backend_buft_alloc_buffer(buft, /*size =*/ 0); // dummy buffer
                for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
                    t->buffer = buf; // set dummy buffer for weights so that the backend scheduler won't try to allocate them
                }
            } else {
                buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft); // real buffer
            }
            if (buf == nullptr) {
                throw std::runtime_error(format("unable to allocate %s buffer", ggml_backend_buft_name(buft)));
            }
            // lock the buffers that hold the tensors: a multi_buffer has no base, and its parts are pageable memory when pinning fails
            if (use_mlock && !ml.no_alloc && ggml_backend_buffer_is_host(buf)) {
                std::vector<ggml_backend_buffer_t> lock_bufs;
                for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
                    if (t->buffer != nullptr && t->buffer != ink_load.buffer.get() &&
                            std::find(lock_bufs.begin(), lock_bufs.end(), t->buffer) == lock_bufs.end()) {
                        lock_bufs.push_back(t->buffer);
                    }
                }
                for (ggml_backend_buffer_t lock_buf : lock_bufs) {
                    pimpl->mlock_bufs.emplace_back(new llama_mlock);
                    auto & mlock_buf = pimpl->mlock_bufs.back();
                    mlock_buf->init   (ggml_backend_buffer_get_base(lock_buf));
                    mlock_buf->grow_to(ggml_backend_buffer_get_size(lock_buf));
                }
            }
            bufs.emplace_back(buf);
        }

        if (has_ink_buffer) {
            if (use_mlock) {
                auto mlock_buf = std::make_unique<llama_mlock>();
                mlock_buf->init   (ggml_backend_buffer_get_base(ink_load.buffer.get()));
                mlock_buf->grow_to(ggml_backend_buffer_get_size(ink_load.buffer.get()));
                pimpl->mlock_bufs.emplace_back(std::move(mlock_buf));
            }
            bufs.emplace_back(std::move(ink_load.buffer));
        }

        std::vector<ggml_backend_buffer_t> buf_ptrs;
        buf_ptrs.reserve(bufs.size());

        for (auto & buf : bufs) {
            // indicate that this buffer contains weights
            // this is used by ggml_backend_sched to improve op scheduling: ops that use a weight are preferably scheduled to the backend that contains the weight
            ggml_backend_buffer_set_usage(buf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

            buf_ptrs.emplace_back(buf.get());
        }

        pimpl->ctxs_bufs.emplace_back(std::move(ctx_ptr), std::move(bufs));

        ctx_bufs.emplace_back(ctx, std::move(buf_ptrs));
    }

    if (ink_load.buffer) {
        // The direct tensors were assigned and the mapping/CPU allocation already skipped them. Stop instead of
        // leaving a half-assigned model.
        throw std::runtime_error(format("%s: [PINHOST] direct expert buffer was not attached to its context", __func__));
    }


    if (llama_supports_gpu_offload()) {
        const int n_gpu = std::min(n_gpu_layers, n_layer_all);

        int n_repeating = n_gpu;
        if (n_repeating > 0) {
            LLAMA_LOG_INFO("%s: offloading output layer to GPU\n", __func__);
            n_repeating--;
        }
        LLAMA_LOG_INFO("%s: offloading %d repeating layers to GPU\n", __func__, n_repeating);

        const int max_backend_supported_layers = n_layer_all + 1;
        const int max_offloadable_layers       = n_layer_all + 1;

        LLAMA_LOG_INFO("%s: offloaded %d/%d layers to GPU\n", __func__, std::min(n_gpu_layers, max_offloadable_layers), max_backend_supported_layers);
    }

    // print memory requirements per buffer type
    for (auto & [_, bufs] : pimpl->ctxs_bufs) {
        for (auto & buf: bufs) {
            LLAMA_LOG_INFO("%s: %12s model buffer size = %8.2f MiB\n",
                __func__, ggml_backend_buffer_name(buf.get()), ggml_backend_buffer_get_size(buf.get()) / 1024.0 / 1024.0);
        }
    }

    if (ml.no_alloc) {
        init_moe_bucket_splits(/*no_alloc=*/true); // [B2] placeholder derived maps for fit/reserve graph
        load_head_hotword(-1); // HOTWORD-ROWS: placeholder tensors so the fit counts them (no-op when unset)
        hydra_make_twins(); // HYDRA: placeholder card-1 copies, so the reserve graph of the fit run has them (no-op without the policy)
        return true;
    }

    if (arch == LLM_ARCH_DEEPSEEK41 && split_mode == LLAMA_SPLIT_MODE_TENSOR && llm_dsv41_ep2_on()) {
        for (const auto & layer : layers) {
            for (const ggml_tensor * t : { layer.ffn_up_exps, layer.ffn_gate_exps, layer.ffn_down_exps, layer.ffn_gate_up_exps }) {
                if (t != nullptr && !ggml_backend_meta_ep2_type_supported(t->type)) {
                    throw std::runtime_error(format(
                        "LLAMA_DSV41_EP2=1 does not support expert weight type %s; unset LLAMA_DSV41_EP2 and use -sm layer",
                        ggml_type_name(t->type)));
                }
            }
        }
    }

    // without mmap, load non-host buffers first: their tensors go through a staging buffer, which is cheapest while the fewest weights are resident
    if (!ml.use_mmap) {
        std::stable_partition(ctx_bufs.begin(), ctx_bufs.end(), [](const auto & x) {
            const auto & bufs = x.second;
            return !bufs.empty() && !ggml_backend_buffer_is_host(bufs[0]);
        });
    }

    // load tensor data
    for (auto & [ctx, bufs] : ctx_bufs) {
        if (!ml.load_all_data(ctx, bufs, use_mlock ? &pimpl->mlock_mmaps : NULL, params.progress_callback, params.progress_callback_user_data)) {
            return false;
        }
    }
    if (ml.tensor_source != nullptr) {
        ml.tensor_source->validate_complete();
    }
    hilo_check_loaded();
    init_moe_bucket_splits();
    load_arch_data_post();
    hydra_make_twins(); // HYDRA: the card-1 copies of the data-parallel layers' weights (no-op without the policy)
    if (llama_moe_nvme_enabled()) {
        llama_moe_nvme_setup(*this, ml); // fork (NVMETIER)
    } else {
        llama_moe_ram_tier_setup(*this, ml, params.moe_mirror_dir); // fork (MOE-RAM-TIER): bounded hot-expert RAM tier
    }

    // Transfer mmap ownership into pimpl before background PLE warm-up threads start so any later error during load
    // joins warm workers via ~llama_model() before pimpl unmaps the backing table.
    if (use_mmap_buffer) {
        for (size_t idx = 0; idx < ml.mappings.size(); idx++) {
            pimpl->mapping_paths.emplace_back(ml.files.at(idx)->path());
            pimpl->mappings.emplace_back(std::move(ml.mappings[idx]));
        }
        ml.mappings.clear();
    }

    // [EMBD_HOST] Default ON (disable with --embd-gpu / --no-embd-host / LLAMA_EMBD_HOST=0):
    // pin untied host-resident token_embd.weight read-only so small CUDA GET_ROWS lookups read zero-copy
    // over PCIe with zero extra VRAM and no CPU graph split.
    // Stored in pimpl->borrowed_host_locks so teardown unpins before ctxs_bufs and mappings are freed.
    const bool output_is_cuda = n_gpu_layers > 0 && pimpl->dev_output.dev != nullptr &&
            ggml_backend_dev_type(pimpl->dev_output.dev) != GGML_BACKEND_DEVICE_TYPE_CPU &&
            std::strcmp(ggml_backend_reg_name(ggml_backend_dev_backend_reg(pimpl->dev_output.dev)), "CUDA") == 0;
    if (llama_model_loader::embd_host_enabled() && output_is_cuda && tok_embd != nullptr) {
        const bool has_separate_output =
                (output != nullptr && output != tok_embd && output->data != tok_embd->data &&
                        std::strcmp(output->name, tok_embd->name) != 0) ||
                output_tier[0] != nullptr;
        const bool is_cuda_host = tok_embd->buffer != nullptr &&
                std::strstr(ggml_backend_buft_name(ggml_backend_buffer_get_type(tok_embd->buffer)), "CUDA_Host") != nullptr;
        // Host experts are page-locked later (ONEGRAPH, streaming). The embedding can share a page with them, and an
        // overlapping registration is refused: Nano then lost ONEGRAPH and 15% of its decode speed.
        const bool host_experts = std::any_of(tensors_by_name.begin(), tensors_by_name.end(), [](const auto & it) {
            const ggml_tensor * t = it.second;
            return it.first.find("_exps") != std::string::npos && t != nullptr && t->buffer != nullptr &&
                    ggml_backend_buffer_is_host(t->buffer);
        });
        if (host_experts) {
            LLAMA_LOG_INFO("%s: [EMBD_HOST] experts are in host RAM; skipping CUDA host pin for %s\n", __func__, tok_embd->name);
        } else if (!has_separate_output) {
            LLAMA_LOG_INFO("%s: [EMBD_HOST] tied or missing separate output head; skipping CUDA host pin for %s\n",
                    __func__, tok_embd->name);
        } else if (tok_embd->buffer == nullptr || !ggml_backend_buffer_is_host(tok_embd->buffer)) {
            LLAMA_LOG_INFO("%s: [EMBD_HOST] %s is not in a host buffer (explicit override); skipping CUDA host pin\n",
                    __func__, tok_embd->name);
        } else if (is_cuda_host) {
            LLAMA_LOG_INFO("%s: [EMBD_HOST] %s is in CUDA_Host buffer (already pinned); skipping duplicate host registration\n",
                    __func__, tok_embd->name);
        } else if (tok_embd->data != nullptr && tok_embd->ne[2] == 1 &&
                (tok_embd->ne[3] == 1 || tok_embd->type == GGML_TYPE_FITQ_ROWS) && // there ne[3] is the size of the data
                tok_embd->nb[0] == ggml_type_size(tok_embd->type) &&
                std::strcmp(tok_embd->name, "token_embd.weight") == 0 && !devices.empty() &&
                std::strcmp(ggml_backend_reg_name(ggml_backend_dev_backend_reg(devices.front().dev)), "CUDA") == 0) {
            auto reg      = ggml_backend_dev_backend_reg(devices.front().dev);
            auto contains = (bool (*)(const void *, size_t)) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_host_pin_contains");
            auto pin_ro   = (bool (*)(void *, size_t))         ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_host_pin_ro");
            auto unpin    = (void (*)(void *))                 ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_host_unpin");
            const size_t bytes = ggml_nbytes(tok_embd);
            if (contains && contains(tok_embd->data, bytes)) {
                LLAMA_LOG_INFO("%s: [EMBD_HOST] %s (%.1f MiB) already pinned for CUDA zero-copy GET_ROWS\n",
                        __func__, tok_embd->name, bytes / 1048576.0);
            } else if (pin_ro && unpin) {
                void * pin_ptr  = tok_embd->data;
                size_t pin_size = bytes;
#if defined(__linux__)
                // Align outward to OS page bounds only when fully covered by an owned mmap region.
                const long pg_raw = sysconf(_SC_PAGESIZE);
                if (pg_raw > 0 && bytes > 0) {
                    const uintptr_t page  = (uintptr_t) pg_raw;
                    const uintptr_t begin = (uintptr_t) tok_embd->data;
                    if (bytes <= UINTPTR_MAX - begin && begin + bytes <= UINTPTR_MAX - (page - 1)) {
                        const uintptr_t p_beg = begin & ~(page - 1);
                        const uintptr_t p_end = (begin + bytes + page - 1) & ~(page - 1);
                        for (const auto & mp : pimpl->mappings) {
                            const uintptr_t m_beg = (uintptr_t) mp->addr();
                            if (mp->size() <= UINTPTR_MAX - m_beg) {
                                const uintptr_t m_end = m_beg + mp->size();
                                if (p_beg >= m_beg && p_end <= m_end) {
                                    pin_ptr  = (void *) p_beg;
                                    pin_size = (size_t) (p_end - p_beg);
                                    break;
                                }
                            }
                        }
                    }
                }
#endif
                const bool can_pin_rw = !ml.use_mmap || ml.token_embd_remapped_private;
                auto pin_rw = can_pin_rw
                        ? (bool (*)(void *, size_t)) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_host_pin")
                        : nullptr;
                auto pinned = std::make_unique<llama_borrowed_host_pin>();
                void * pinned_ptr = nullptr;
                // Windows charges the pinned bytes to the commit limit at the next GPU work: get the page-file room first
                // (see llama_moe_og::pin_room), or the CUDA context can be lost.
                const bool room = llama_moe_arena::commit_room(pin_size + ((size_t) 1 << 30), 15000);
                if (room && pin_ro(pin_ptr, pin_size)) {
                    pinned_ptr = pin_ptr;
                } else if (room && pin_rw && pin_rw(pin_ptr, pin_size)) {
                    pinned_ptr = pin_ptr;
                }
                if (pinned_ptr != nullptr) {
                    pinned->data  = pinned_ptr;
                    pinned->unpin = unpin;
                    std::lock_guard<std::mutex> lock(pimpl->borrowed_host_mutex);
                    pimpl->borrowed_host_locks.emplace(tok_embd, std::move(pinned));
                    LLAMA_LOG_INFO("%s: [EMBD_HOST] pinned untied %s (%.1f MiB %s) for zero-copy CUDA GET_ROWS\n",
                            __func__, tok_embd->name, bytes / 1048576.0, ggml_type_name(tok_embd->type));
                } else {
                    LLAMA_LOG_WARN("%s: [EMBD_HOST] failed to pin %s (%.1f MiB); falling back to CPU GET_ROWS%s\n",
                            __func__, tok_embd->name, bytes / 1048576.0,
                            ml.use_mmap ? " (try --load-mode none if driver rejects file-backed mmap)" : "");
                }
            }
        }
    }

    // fork [PLERAM] (Jake 12-04: the n-gram table belongs in host RAM, not VRAM and not read lazily from disk). The
    // lazily mapped qwen4exp per_layer_token_embd (14-22 GB) stays a CPU tensor at the same address; its pages are
    // replaced in place by anonymous RAM holding the same bytes, so every gather path is unchanged and no request ever
    // waits on a disk read or loses the table to page-cache eviction. On by default when the table fits with the RAM
    // headroom left free; otherwise (or LLAMA_PLE_RESIDENT=0) the old on-demand reads stay. LLAMA_PLE_RESIDENT=1 skips
    // the RAM check. A LLAMA_PLE_PROFILE row cache takes precedence.
    if (per_layer_tok_embd && (graph_family() == LLM_ARCH_QWEN4EXP || arch == LLM_ARCH_DEEPSEEK41) &&
            can_prefetch.count(per_layer_tok_embd) &&
            !(getenv("LLAMA_PLE_PROFILE") && *getenv("LLAMA_PLE_PROFILE"))) {
        const char * env = getenv("LLAMA_PLE_RESIDENT");
        const bool force = env && atoi(env) == 1;
        const bool off   = env && (strcmp(env, "0") == 0 || strcmp(env, "off") == 0);
        const size_t bytes = ggml_nbytes(per_layer_tok_embd);
        const size_t avail = llama_moe_arena::available_memory();
        const size_t floor = llama_moe_arena::ram_headroom();
        const bool fits = avail > 1 && avail > floor && bytes <= avail - floor;
        if (force) {
            if (llama_ple_make_resident(per_layer_tok_embd)) {
                can_prefetch.erase(per_layer_tok_embd); // resident: page read-ahead has nothing to do
                LLAMA_LOG_INFO("%s: [PLERAM] n-gram table '%s' %zu MiB resident in host RAM (not VRAM, no disk reads; "
                        "LLAMA_PLE_RESIDENT=0 = non-blocking warm/on-demand reads)\n", __func__, per_layer_tok_embd->name, bytes >> 20);
            }
        } else {
            // When the bounded hot-expert RAM tier is active (or on DeepSeek-V4.1 with LLAMA_PLE_RESIDENT=0 or a
            // large >32 GiB Engram file), never try to background-warm the whole table into OS page cache; cap
            // [PLEWARM] to the bounded <=2 GiB 4-way hot-row RAM cache instead so it never starves host experts.
            const bool ram_tier_on = llama_moe_ram_tier_global() != nullptr;
            const bool hot_only = ram_tier_on || (arch == LLM_ARCH_DEEPSEEK41 && (off || bytes > (32ull << 30)));
            ple_warm = llama_ple_warm::create(per_layer_tok_embd, hot_only, hot_only ? 2048 : 0);
            if (!ple_warm) {
                if (off) {
                    LLAMA_LOG_INFO("%s: [PLERAM] n-gram table read on demand (LLAMA_PLE_RESIDENT=0)\n", __func__);
                } else if (!fits) {
                    LLAMA_LOG_WARN("%s: [PLERAM] n-gram table %zu MiB read on demand from the file: %zu MiB RAM available, "
                            "%zu MiB kept free (LLAMA_PLE_RESIDENT=1 forces it into RAM)\n",
                            __func__, bytes >> 20, avail >> 20, floor >> 20);
                }
            }
        }
    }

    if (const char * profile = getenv("LLAMA_PLE_PROFILE"); profile && *profile && per_layer_tok_embd) {
        if (graph_family() != LLM_ARCH_QWEN4EXP || !can_prefetch.count(per_layer_tok_embd)) {
            throw std::runtime_error("PLE RAM profile requires a lazily mapped qwen4exp table");
        }
        ple_cache = llama_ple_cache::load(per_layer_tok_embd, profile);
        can_prefetch.erase(per_layer_tok_embd);
    }

    // [B1] remember where the expert tensors live in the files, so the layer-major prefill can copy borrowed resident
    // experts back from there (the loader closes its files when it returns)
    const char * b1_env_load = getenv("LLAMA_B1");
    const bool want_b1_src = (b1_env_load && atoi(b1_env_load) != 0) ||
            (llama_arch_is_nano(arch, hparams.indexer_n_head) &&
             llama_b1::nano_prefill_enabled() &&
             llama_b1::nano_model_single_gpu(*this));
    if (want_b1_src) {
#ifndef _WIN32
        std::map<uint16_t, int> fd_of;
        for (const auto & [name, w] : ml.weights_map) {
            if (name.find("_exps") == std::string::npos ||
                    (graph_family() == LLM_ARCH_NEMOCHONK && name.find("_exps_perm") != std::string::npos)) {
                continue;
            }
            auto it = fd_of.find(w.idx);
            if (it == fd_of.end()) {
                const int fd = dup(ml.files.at(w.idx)->file_id());
                if (fd < 0) {
                    LLAMA_LOG_WARN("%s: [B1] dup of model file %u failed, resident experts cannot be lent\n", __func__, w.idx);
                    b1_src.clear();
                    break;
                }
                b1_fds.push_back(fd);
                it = fd_of.emplace(w.idx, fd).first;
            }
            b1_src[name] = { it->second, w.offs, ml.files.at(w.idx)->read_alignment() };
        }
#endif
    }

    if (per_layer_tok_embd_s) {
        ggml_backend_tensor_get(per_layer_tok_embd_s, &per_layer_tok_embd_scale, 0, sizeof(per_layer_tok_embd_scale));
    }

    // fork (LOOPSPLIT): a looped file's MTP block runs at slot n_layer(); report where its weights landed vs that slot's device
    if (n_layer_loop_slots > 0 && hparams.n_layer_nextn > 0 && !no_alloc() && (size_t) hparams.n_layer() < layers.size()) {
        const int im = (int) hparams.n_layer();
        const llama_layer & m = layers[im];
        const ggml_tensor * w = m.wq ? m.wq : (m.wqkv ? m.wqkv : m.ffn_down);
        if (w != nullptr && w->buffer != nullptr) {
            ggml_backend_dev_t dw = ggml_backend_buft_get_device(ggml_backend_buffer_get_type(w->buffer));
            ggml_backend_dev_t ds = pimpl->dev_layer.at(im).dev;
            LLAMA_LOG_INFO("%s: [LOOPSPLIT] MTP block (slot %d) weights on %s, its KV and graph on %s%s\n", __func__, im,
                    dw ? ggml_backend_dev_name(dw) : "?", ds ? ggml_backend_dev_name(ds) : "?",
                    dw != ds ? " (MISMATCH: drafting crosses devices)" : "");
        }
    }

    load_tensors_hadamard();

    register_moe_bank();

    const bool head2_on   = llama_head2_prepare(output, tok_embd, hparams.f_final_logit_softcapping, (int64_t) vocab.n_tokens());
    const bool hotcold_on = !head2_on && llama_hotcold_head_prepare(this, output, tok_embd);
    const bool outcold_on = !head2_on && !hotcold_on &&
                            (llama_outcold_prepare(this, output, tok_embd) || llama_outcold_is_prepared(output));
    load_head_hotword((head2_on || hotcold_on || outcold_on) ? 1 : 0); // HOTWORD-ROWS (no-op when LLAMA_HEAD_HOTWORD is unset)

    if (const char * q8p_env = getenv("GGML_CUDA_Q8P"); q8p_env != nullptr && atoi(q8p_env) != 0) {
        std::vector<ggml_context *> q8p_ctxs;
        q8p_ctxs.reserve(pimpl->ctxs_bufs.size());
        for (const auto & [ctx, _] : pimpl->ctxs_bufs) {
            if (ctx != nullptr) {
                q8p_ctxs.push_back(ctx.get());
            }
        }
        llama_q8p_prepare(q8p_ctxs, ml.non_matmul_tensors);
    }

    // after every step that may still change the host weights
    const char * ink_arena_env = getenv("LLAMA_INK_HOST_ARENA"); // llama_ink_host_prepare will move the experts
    const bool ink_arena_forced = ink_arena_env != nullptr && atoi(ink_arena_env) != 0;
    const bool experts_managed = ink_arena_forced || pimpl->moe_arena != nullptr || llama_moe_nvme_enabled() || llama_moe_ram_tier_global() != nullptr;
    // a GPU may still upload weights from the mapping (op offload, expert cache, prompt streaming)
    const bool drop_source = ml.use_mmap && !use_mlock && devices.empty();
    pimpl->numa_tp_shards.create(tensors_by_name, experts_managed, drop_source);

    return true;
}

void llama_model::release_numa_tp_shards() {
    llama_numa_tp_shards::invalidate(tensors_by_name);
}

// [HEAD2] LLAMA_HEAD2=1|2 (default off): relayout a Q8_0 output head into bit planes for the exact two-stage head of
// the CUDA backend (ggml-cuda/head2.cu). 1 = planes in VRAM; 2 = low planes in pinned host memory (load the head with
// -ot output.weight=CPU to free their VRAM). LLAMA_HEAD2_TOPK (default 64): the logits that can reach each column's
// top K are exact and the rest are -inf, which is exact for samplers that keep at most K tokens after logit-lowering
// steps (top_k <= K - penalty_last_n with penalties on). LLAMA_HEAD2_TOPK=0: mass mode, rows whose softmax share after
// the softcap can reach V e^-LLAMA_HEAD2_DELTA are exact, the rest get their upper bound (exact for any sampler at
// temperature <= 1). Grammar and positive logit biases are not covered: leave the flag unset for them.
// returns true when the two-stage head is on (HOTWORD-ROWS refuses its hot rows then)
static bool llama_head2_prepare(ggml_tensor * output, const ggml_tensor * tok_embd, float softcap, int64_t n_vocab) {
    const char * env = getenv("LLAMA_HEAD2");
    const int mode = env ? atoi(env) : 0;
    if (mode == 0) {
        return false;
    }
    const char * why = nullptr;
    if (mode != 1 && mode != 2) {
        why = "LLAMA_HEAD2 is not 0, 1 or 2";
    } else if (output == nullptr || output == tok_embd) {
        why = "no separate output head";
    } else if (output->type != GGML_TYPE_Q8_0 && output->type != GGML_TYPE_Q6_K) {
        why = "the head is not Q8_0 or Q6_K";
    } else if (getenv("LLAMA_D1_HEAD") && *getenv("LLAMA_D1_HEAD")) {
        why = "LLAMA_D1_HEAD reads the head";
    }
    using prepare_fn = bool (*)(ggml_tensor *, int, int, int, float, float);
    prepare_fn fn = nullptr;
    if (why == nullptr) {
        ggml_backend_reg_t reg = ggml_backend_reg_by_name("CUDA");
        fn = reg ? (prepare_fn) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_head2_prepare") : nullptr;
        if (fn == nullptr) {
            why = "no CUDA backend";
        }
    }
    if (why != nullptr) {
        LLAMA_LOG_WARN("%s: LLAMA_HEAD2=%s ignored: %s\n", __func__, env, why);
        return false;
    }
    const auto env_f = [](const char * name, double def) {
        const char * v = getenv(name);
        return v && *v ? atof(v) : def;
    };
    const int   top_k  = (int) env_f("LLAMA_HEAD2_TOPK", 64);
    const float delta  = (float) env_f("LLAMA_HEAD2_DELTA", std::log((double) std::max<int64_t>(n_vocab, 2)) + 53.0*std::log(2.0) + 1.0);
    const float cap    = (float) env_f("LLAMA_HEAD2_SOFTCAP", softcap > 0.0f ? softcap : 0.0f);
    const int   device = (int) env_f("LLAMA_HEAD2_DEVICE", 0);
    if (!fn(output, mode, device, top_k < 0 ? 0 : top_k, delta, cap)) {
        LLAMA_LOG_WARN("%s: LLAMA_HEAD2=%d: the CUDA backend refused %s; head2 off\n", __func__, mode, output->name);
        return false;
    }
    return true;
}

// [Q4-HOTCOLD-HEAD] GGML_CUDA_Q4_HOTCOLD_HEAD=1|2 (default 0): 2-stage split hot/cold AI65NL output head.
// Mode 1: exact zero-reencode bit-exact row permutation of AI65NL output.weight into [hot_slabs | cold_slabs_sorted],
//         scoring hot rows first and certifying cold slabs via an exact subspace Cauchy-Schwarz bound.
// Mode 2: hot rows in AI65NL (6.625 bpw) + rare cold tail packed into OUTCOLD (2.125 bpw) in rotated basis.
static bool llama_hotcold_head_prepare(const llama_model * model, ggml_tensor * output, const ggml_tensor * tok_embd) {
    const char * env = getenv("GGML_CUDA_Q4_HOTCOLD_HEAD");
    const int mode = env ? atoi(env) : 0;
    if (mode == 0 || model == nullptr || model->no_alloc()) {
        return false;
    }
    bool has_gpu = false;
    for (const auto & d : model->devices) {
        if (!d.is_meta && ggml_backend_dev_type(d.dev) == GGML_BACKEND_DEVICE_TYPE_GPU) {
            has_gpu = true;
            break;
        }
    }
    const char * why = nullptr;
    if (mode != 1 && mode != 2) {
        why = "GGML_CUDA_Q4_HOTCOLD_HEAD is not 0, 1 or 2";
    } else if (!has_gpu) {
        why = "model has no GPU device";
    } else if (output == nullptr || output == tok_embd) {
        why = "no separate output head";
    } else if (output->type != GGML_TYPE_AI65NL) {
        why = "the head is not AI65NL";
    } else if (model->output_s != nullptr) {
        why = "head has external row scale tensor";
    } else if (model->split_mode() == LLAMA_SPLIT_MODE_TENSOR) {
        why = "tensor split heads are not supported";
    } else if (model->hadamard_rotations.count(output) || model->hadamard_inverses.count(output)) {
        why = "the output head has external Hadamard rotation";
    } else if (getenv("LLAMA_D1_HEAD") && *getenv("LLAMA_D1_HEAD")) {
        why = "LLAMA_D1_HEAD reads the head";
    }
    using prepare_fn = bool (*)(ggml_tensor *, int, int, const int32_t *, int64_t, int, float, int);
    prepare_fn fn = nullptr;
    if (why == nullptr) {
        ggml_backend_reg_t reg = ggml_backend_reg_by_name("CUDA");
        fn = reg ? (prepare_fn) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_hotcold_head_prepare") : nullptr;
        if (fn == nullptr) {
            why = "no CUDA backend";
        }
    }
    if (why != nullptr) {
        LLAMA_LOG_WARN("%s: GGML_CUDA_Q4_HOTCOLD_HEAD=%s ignored: %s\n", __func__, env, why);
        return false;
    }

    const int64_t n_vocab = (int64_t) model->vocab.n_tokens();
    const int64_t M       = output->ne[1];
    const auto env_f = [](const char * name, double def) {
        const char * v = getenv(name);
        return v && *v ? atof(v) : def;
    };
    const int64_t n_hot_req = (int64_t) env_f("GGML_CUDA_Q4_HOTCOLD_NHOT", 81920.0);
    const int     top_k     = (int) env_f("GGML_CUDA_Q4_HOTCOLD_TOPK", 20.0);
    const float   delta     = (float) env_f("GGML_CUDA_Q4_HOTCOLD_DELTA",
                                  std::log((double) std::max<int64_t>(M, 2)) + std::log(1e6));
    const int     sub_r     = (int) env_f("GGML_CUDA_Q4_HOTCOLD_SUBSPACE", 1.0);
    const int     device    = (int) env_f("GGML_CUDA_Q4_HOTCOLD_DEVICE", 0.0);

    // Hot vocabulary ordering priority:
    //   1) Control / EOG tokens (ensuring special/EOS tokens stay in hot slabs regardless of high IDs)
    //   2) Matching built-in high-frequency shortlist (e.g. flash-next-65536)
    //   3) Remaining token IDs in ascending BPE rank order up to n_hot_req
    std::vector<uint8_t> seen((size_t) M, 0);
    std::vector<int32_t> hot_ids;
    hot_ids.reserve((size_t) std::min(M, std::max<int64_t>(n_hot_req, 16)));
    for (int64_t id = 0; id < std::min(M, n_vocab); ++id) {
        if (model->vocab.is_control((llama_token) id) || model->vocab.is_eog((llama_token) id)) {
            seen[id] = 1;
            hot_ids.push_back((int32_t) id);
        }
    }
    const llama_mtp_vocab_builtin * builtin = llama_mtp_vocab_builtin_find(
        llama_model_tokenizer_fingerprint(model), n_vocab, llm_arch_name(model->arch), 0);
    if (builtin != nullptr) {
        for (int32_t id : llama_mtp_vocab_builtin_ids(*builtin)) {
            if (id >= 0 && id < M && !seen[id]) {
                seen[id] = 1;
                hot_ids.push_back(id);
            }
        }
    }
    for (int64_t id = 0; id < M && (int64_t) hot_ids.size() < n_hot_req; ++id) {
        if (!seen[id]) {
            seen[id] = 1;
            hot_ids.push_back((int32_t) id);
        }
    }

    if (!fn(output, mode, device, hot_ids.data(), std::min<int64_t>(n_hot_req, (int64_t) hot_ids.size()),
            top_k < 0 ? 0 : top_k, delta, sub_r)) {
        LLAMA_LOG_WARN("%s: GGML_CUDA_Q4_HOTCOLD_HEAD=%d: CUDA backend refused %s\n", __func__, mode, output->name);
        return false;
    }
    return true;
}

static void llama_head2_release(const ggml_tensor * output) {
    if (output == nullptr) {
        return;
    }
    using release_fn = void (*)(const ggml_tensor *);
    ggml_backend_reg_t reg = ggml_backend_reg_by_name("CUDA");
    release_fn fn = reg ? (release_fn) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_head2_release") : nullptr;
    if (fn != nullptr) {
        fn(output);
    }
}

static void llama_hotcold_head_release(const ggml_tensor * output) {
    if (output == nullptr) {
        return;
    }
    using release_fn = void (*)(const ggml_tensor *);
    ggml_backend_reg_t reg = ggml_backend_reg_by_name("CUDA");
    release_fn fn = reg ? (release_fn) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_hotcold_head_release") : nullptr;
    if (fn != nullptr) {
        fn(output);
    }
}

// prepared heads and the models that use them (the preparing model + models that borrow the head via tensor_borrow_from);
// the last user to go releases the cold copy, so a lender freed before its borrower keeps the head consistent
static std::mutex                                                      g_outcold_users_mu;
static std::map<const ggml_tensor *, std::set<const llama_model *>>   g_outcold_users;

static bool llama_outcold_is_prepared(const ggml_tensor * output) {
    std::lock_guard<std::mutex> lock(g_outcold_users_mu);
    return output != nullptr && g_outcold_users.count(output) > 0;
}

static void llama_outcold_add_user(const llama_model * model, const ggml_tensor * output) {
    std::lock_guard<std::mutex> lock(g_outcold_users_mu);
    auto it = g_outcold_users.find(output);
    if (it != g_outcold_users.end()) {
        it->second.insert(model);
    }
}

// [OUTCOLD] GGML_CUDA_OUTCOLD=1 (default off): usage-ranked hot/cold AI8H output head, runtime only (no file change).
// Hot rows (control/EOG, then the usage ranking: GGML_CUDA_OUTCOLD_RANK=<llama-mtp-vocab-v1 file> or the built-in calibrated
// list for the tokenizer) keep their AI8H rows; cold rows get a 4-bit (or 2-bit) copy and are rescored exactly from the
// original rows whenever they could matter (sampler top-k, or p >= e^-L). Knobs: GGML_CUDA_OUTCOLD_NHOT (65536),
// _BITS (4|2), _Z (6), _L (12), _TOPK (20, counters only), _CMAX (4096), _VERIFY (0).
static bool llama_outcold_prepare(const llama_model * model, ggml_tensor * output, const ggml_tensor * tok_embd) {
    const char * env = getenv("GGML_CUDA_OUTCOLD");
    if (env == nullptr || atoi(env) == 0 || model == nullptr || model->no_alloc()) {
        return false;
    }
    {
        std::lock_guard<std::mutex> lock(g_outcold_users_mu);
        if (g_outcold_users.count(output)) {
            return false; // borrowed head, already prepared by the lender (user added at borrow time)
        }
    }
    const char * why = nullptr;
    if (output == nullptr || output == tok_embd) {
        why = "no separate output head";
    } else if (output->type != GGML_TYPE_AI8H) {
        why = "only AI8H heads are supported (AI65NL heads: GGML_CUDA_Q4_HOTCOLD_HEAD)";
    } else if (model->output_s != nullptr) {
        why = "head has an external row scale tensor";
    } else if (model->split_mode() == LLAMA_SPLIT_MODE_TENSOR) {
        why = "tensor split heads are not supported";
    } else if (model->hadamard_rotations.count(output) || model->hadamard_inverses.count(output)) {
        why = "the output head has an external Hadamard rotation";
    } else if (getenv("LLAMA_D1_HEAD") && *getenv("LLAMA_D1_HEAD")) {
        why = "LLAMA_D1_HEAD reads the head";
    }
    using prepare_fn = bool (*)(ggml_tensor *, const int32_t *, int64_t, int64_t, int, float, float, int, int, int);
    prepare_fn fn = nullptr;
    if (why == nullptr) {
        ggml_backend_reg_t reg = ggml_backend_reg_by_name("CUDA");
        fn = reg ? (prepare_fn) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_outcold_prepare") : nullptr;
        if (fn == nullptr) {
            why = "no CUDA backend";
        }
    }
    if (why != nullptr) {
        LLAMA_LOG_WARN("%s: GGML_CUDA_OUTCOLD=%s ignored: %s\n", __func__, env, why);
        return false;
    }
    const auto env_f = [](const char * name, double def) {
        const char * v = getenv(name);
        return v && *v ? atof(v) : def;
    };
    const int64_t M       = output->ne[1];
    const int64_t n_tok   = (int64_t) model->vocab.n_tokens();
    const int64_t n_hot   = (int64_t) env_f("GGML_CUDA_OUTCOLD_NHOT", 65536.0);

    std::vector<int32_t> hot_ids;
    for (int64_t id = 0; id < std::min(M, n_tok); ++id) {
        if (model->vocab.is_control((llama_token) id) || model->vocab.is_eog((llama_token) id)) {
            hot_ids.push_back((int32_t) id);
        }
    }
    std::string rank_src;
    if (const char * rank = getenv("GGML_CUDA_OUTCOLD_RANK"); rank && *rank) {
        try {
            std::ifstream in(rank);
            if (!in) {
                throw std::runtime_error("cannot open the file");
            }
            const llama_mtp_vocab_map map = llama_mtp_vocab_read(in, n_tok);
            if (map.n_vocab != n_tok) {
                throw std::runtime_error("vocabulary size does not match the model");
            }
            hot_ids.insert(hot_ids.end(), map.ids.begin(), map.ids.end());
            rank_src = rank;
        } catch (const std::exception & ex) {
            LLAMA_LOG_WARN("%s: GGML_CUDA_OUTCOLD ignored: GGML_CUDA_OUTCOLD_RANK=%s: %s\n", __func__, rank, ex.what());
            return false;
        }
    } else {
        const uint64_t fp = llama_model_tokenizer_fingerprint(model);
        int32_t tag_hot = 0;
        const llama_mtp_vocab_builtin * b = llama_mtp_vocab_builtin_find_tagged(fp, n_tok, llm_arch_name(model->arch), "nano64h", tag_hot);
        if (b == nullptr) {
            b = llama_mtp_vocab_builtin_find(fp, n_tok, llm_arch_name(model->arch), 0);
        }
        if (b != nullptr) {
            const std::vector<int32_t> ids = llama_mtp_vocab_builtin_ids(*b);
            hot_ids.insert(hot_ids.end(), ids.begin(), ids.end());
            rank_src = b->name;
        } else {
            rank_src = "ascending token ids (no usage ranking for this tokenizer)";
        }
    }
    if (!fn(output, hot_ids.data(), (int64_t) hot_ids.size(), n_hot, (int) env_f("GGML_CUDA_OUTCOLD_BITS", 4.0),
            (float) env_f("GGML_CUDA_OUTCOLD_Z", 6.0), (float) env_f("GGML_CUDA_OUTCOLD_L", 12.0),
            (int) env_f("GGML_CUDA_OUTCOLD_TOPK", 20.0), (int) env_f("GGML_CUDA_OUTCOLD_CMAX", 4096.0),
            (int) env_f("GGML_CUDA_OUTCOLD_VERIFY", 0.0))) {
        return false;
    }
    {
        std::lock_guard<std::mutex> lock(g_outcold_users_mu);
        g_outcold_users[output].insert(model);
    }
    LLAMA_LOG_INFO("%s: [OUTCOLD] on for %s (%" PRId64 " hot rows requested), hot ranking: %s\n", __func__, output->name, n_hot,
                   rank_src.c_str());
    return true;
}

static void llama_outcold_release(const llama_model * model, const ggml_tensor * output) {
    if (output == nullptr) {
        return;
    }
    {
        std::lock_guard<std::mutex> lock(g_outcold_users_mu);
        auto it = g_outcold_users.find(output);
        if (it == g_outcold_users.end() || it->second.erase(model) == 0 || !it->second.empty()) {
            return;
        }
        g_outcold_users.erase(it);
    }
    using release_fn = void (*)(const ggml_tensor *);
    ggml_backend_reg_t reg = ggml_backend_reg_by_name("CUDA");
    release_fn fn = reg ? (release_fn) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_outcold_release") : nullptr;
    if (fn != nullptr) {
        fn(output);
    }
}

// [Q8P] GGML_CUDA_Q8P=1 (default off): lossless in-place load-time repack of eligible Q8_0 matrices into row-local planes.
static void llama_q8p_prepare(const std::vector<ggml_context *> & ctxs, const std::unordered_set<const ggml_tensor *> & not_weights) {
    using prepare_fn = void (*)(ggml_tensor * const *, size_t);
    ggml_backend_reg_t reg = ggml_backend_reg_by_name("CUDA");
    prepare_fn fn = reg ? (prepare_fn) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_q8p_prepare_tensors") : nullptr;
    if (fn == nullptr) {
        return;
    }
    std::vector<ggml_tensor *> q8_tensors;
    for (ggml_context * ctx : ctxs) {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
            if (t->type == GGML_TYPE_Q8_0 && !not_weights.count(t)) {
                q8_tensors.push_back(t);
            }
        }
    }
    if (!q8_tensors.empty()) {
        fn(q8_tensors.data(), q8_tensors.size());
    }
}

// read and check the prism.hadamard metadata, and record the folded weights (load_tensors_hadamard makes the tensors)
void llama_model_base::load_hparams_hadamard(llama_model_loader & ml) {
    uint32_t hadamard_version = 0;
    ml.get_key(LLM_KV_PRISM_HADAMARD_TIED_OUTPUT, hdmd.tied_output, false);
    if (ml.get_key(LLM_KV_PRISM_HADAMARD_VERSION, hadamard_version, false)) {
        if (hadamard_version != 1 && hadamard_version != 2) {
            throw std::runtime_error(format("unsupported prism.hadamard.version: %u", hadamard_version));
        }

        // the rotation blocks of the inputs of ffn_down, attn_output and ssm_out would straddle the device slices,
        // and the sign vectors and the grouped GDN head order of ssm_out have no tensor split state
        if (split_mode() == LLAMA_SPLIT_MODE_TENSOR) {
            throw std::runtime_error("LLAMA_SPLIT_MODE_TENSOR is not supported for models with Hadamard-folded weights (prism.hadamard), use -sm layer");
        }

        if ((hadamard_version == 2) != hdmd.tied_output) {
            throw std::runtime_error("prism.hadamard version 2 requires tied_output=true; version 1 forbids it");
        }
        if (hdmd.tied_output && ml.get_weight("output.weight")) {
            throw std::runtime_error("prism.hadamard.tied_output requires output.weight to be absent");
        }

        uint32_t block_size = 0;
        std::string transform;
        std::string axis;
        std::string sign_mode;
        std::vector<std::string> weight_names;

        ml.get_key(LLM_KV_PRISM_HADAMARD_BLOCK_SIZE, block_size);
        ml.get_key(LLM_KV_PRISM_HADAMARD_TRANSFORM, transform);
        ml.get_key(LLM_KV_PRISM_HADAMARD_AXIS, axis);
        ml.get_key(LLM_KV_PRISM_HADAMARD_SIGN_MODE, sign_mode);
        ml.get_arr(LLM_KV_PRISM_HADAMARD_WEIGHT_NAMES, weight_names);

        if (block_size == 0 || (block_size & (block_size - 1)) != 0) {
            throw std::runtime_error(format("invalid prism.hadamard.block_size: %u", block_size));
        }
        if (transform != "normalized-sylvester-walsh-hadamard") {
            throw std::runtime_error(format("unsupported prism.hadamard.transform: %s", transform.c_str()));
        }
        if (axis != "input-last-dimension") {
            throw std::runtime_error(format("unsupported prism.hadamard.axis: %s", axis.c_str()));
        }
        if (sign_mode != "identity" && sign_mode != "explicit") {
            throw std::runtime_error(format("unsupported prism.hadamard.sign_mode: %s", sign_mode.c_str()));
        }
        if (weight_names.empty()) {
            throw std::runtime_error("prism.hadamard.weight_names is empty");
        }

        if (sign_mode == "explicit") {
            std::vector<int32_t> sign_widths;
            std::vector<int32_t> sign_values;
            ml.get_arr(LLM_KV_PRISM_HADAMARD_SIGN_WIDTHS, sign_widths);
            ml.get_arr(LLM_KV_PRISM_HADAMARD_SIGN_VALUES, sign_values);
            // explicit mode with no widths gives an empty sign table, which acts as identity and changes the model
            if (sign_widths.empty()) {
                throw std::runtime_error("prism.hadamard.sign_mode is explicit but sign_widths is empty");
            }
            size_t off = 0;
            for (const int32_t width : sign_widths) {
                if (width <= 0 || (uint32_t) width % block_size != 0 || off + width > sign_values.size()) {
                    throw std::runtime_error(format("invalid prism.hadamard sign width: %d", width));
                }
                if (hdmd.sign_data.count(width)) {
                    throw std::runtime_error(format("duplicate prism.hadamard sign width: %d", width));
                }
                auto & vec = hdmd.sign_data[width];
                vec.assign(sign_values.begin() + off, sign_values.begin() + off + width);
                for (const int32_t v : vec) {
                    if (v != 1 && v != -1) {
                        throw std::runtime_error("prism.hadamard sign values must be +/-1");
                    }
                }
                off += width;
            }
            if (off != sign_values.size()) {
                throw std::runtime_error("prism.hadamard.sign_values length mismatch");
            }
        }

        ml.get_key(LLM_KV_PRISM_HADAMARD_GDN_V_GROUPED, hdmd.gdn_v_grouped, false);

        // only build_lora_mm/build_lora_mm_id apply the transform: refuse archs and tensor kinds that can skip them
        switch (graph_family()) {
            case LLM_ARCH_LFM3:
            case LLM_ARCH_LLAMA:
            case LLM_ARCH_QWEN3:
            case LLM_ARCH_QWEN3MOE:
            case LLM_ARCH_QWEN35:
            case LLM_ARCH_QWEN35MOE:
            case LLM_ARCH_QWEN3NEXT:
                break;
            default:
                throw std::runtime_error(format(
                    "prism.hadamard: arch '%s' is not verified to apply the activation transform to all folded weights",
                    llm_arch_name(arch)));
        }

        // a folded weight W_f = W*D*H is the weight W with the +1/-1 signs D and the normalized block Hadamard H folded in
        // H*H = I and D*D = I, so W*x = W_f*(H*(D*x)): the graph applies D, then H, to the matmul input
        const auto is_foldable_weight = [](const std::string & name) {
            static const char * kinds[] = {
                "attn_q", "attn_k", "attn_v", "attn_qkv", "attn_gate", "attn_output",
                "ffn_gate", "ffn_up", "ffn_down",
                "ffn_gate_exps", "ffn_up_exps", "ffn_down_exps", "ffn_gate_up_exps",
                "ffn_gate_exps_hot", "ffn_gate_exps_cold", "ffn_up_exps_hot", "ffn_up_exps_cold",
                "ffn_down_exps_hot", "ffn_down_exps_cold", "ffn_gate_up_exps_hot", "ffn_gate_up_exps_cold",
                "ffn_gate_shexp", "ffn_up_shexp", "ffn_down_shexp",
                "ssm_out",
                "shortconv.in_proj", "shortconv.out_proj",
            };
            if (name == "output.weight") {
                return true; // the output head is built through build_lora_mm in every arch
            }
            if (name.compare(0, 4, "blk.") != 0) {
                return false;
            }
            size_t pos = 4;
            while (pos < name.size() && isdigit((unsigned char) name[pos])) {
                pos++;
            }
            if (pos == 4 || pos >= name.size() || name[pos] != '.') {
                return false;
            }
            pos++;
            for (const char * kind : kinds) {
                const std::string suffix = std::string(kind) + ".weight";
                if (name.compare(pos, std::string::npos, suffix) == 0) {
                    return true;
                }
            }
            for (const char * exps_kind : { "ffn_gate_exps_b", "ffn_up_exps_b", "ffn_down_exps_b", "ffn_gate_up_exps_b" }) {
                const size_t klen = std::strlen(exps_kind);
                if (name.size() == pos + klen + 8 &&
                        name.compare(pos, klen, exps_kind) == 0 &&
                        name[pos + klen] >= '0' && name[pos + klen] < '0' + LLAMA_MOE_MAX_BUCKETS &&
                        name.compare(pos + klen + 1, 7, ".weight") == 0) {
                    return true;
                }
            }
            return false;
        };

        for (const auto & weight_name : weight_names) {
            if (!is_foldable_weight(weight_name)) {
                throw std::runtime_error(format(
                    "prism.hadamard: weight '%s' is not on a verified Hadamard-aware matmul path", weight_name.c_str()));
            }
            if (!hdmd.weight_blocks.emplace(weight_name, block_size).second) {
                throw std::runtime_error(format("duplicate prism.hadamard weight: %s", weight_name.c_str()));
            }
        }

        // tables read by row lookup store latent rows: the inverse transform goes on the lookup result
        std::vector<std::string> inverse_names;
        ml.get_arr(LLM_KV_PRISM_HADAMARD_INVERSE_WEIGHT_NAMES, inverse_names, false);
        for (const auto & name : inverse_names) {
            // the graph applies the inverse only after the token-embedding lookup, other latent tables stay rotated
            if (name != "token_embd.weight") {
                throw std::runtime_error(format(
                    "prism.hadamard: weight '%s' is not a verified inverse-after-lookup table", name.c_str()));
            }
            if (hdmd.weight_blocks.count(name) || !hdmd.inverse_blocks.emplace(name, block_size).second) {
                throw std::runtime_error(format("duplicate prism.hadamard inverse weight: %s", name.c_str()));
            }
        }
    }

    if (hdmd.tied_output) {
        if (hadamard_version != 2) {
            throw std::runtime_error("prism.hadamard.tied_output requires version 2");
        }
        const auto it = hdmd.inverse_blocks.find("token_embd.weight");
        if (it == hdmd.inverse_blocks.end()) {
            throw std::runtime_error("prism.hadamard.tied_output requires a latent token embedding");
        }
        hdmd.weight_blocks.emplace("token_embd.weight", it->second);
    } else if (hdmd.inverse_blocks.count("token_embd.weight") && !ml.get_weight("output.weight")) {
        throw std::runtime_error("a tied Hadamard output requires version 2 and tied_output=true");
    }
}

// make one Hadamard matrix per block size and one sign vector per width (the GGUF does not contain them)
// each tensor goes on the buffer type of its weights (never a CPU extra type), and each transform goes in hdmd.rot or hdmd.inv
void llama_model_base::load_tensors_hadamard() {
    if (hdmd.weight_blocks.empty() && hdmd.inverse_blocks.empty()) {
        return;
    }

    struct hadamard_rotation {
        uint32_t block_size;
        ggml_backend_buffer_type_t buft;
        ggml_tensor * tensor;
    };

    std::vector<hadamard_rotation> rotations;
    std::map<std::pair<uint32_t, ggml_backend_buffer_type_t>, ggml_tensor *> sign_tensors;

    const std::pair<const std::unordered_map<std::string, uint32_t> *, llama_hadamard_rotations *> groups[] = {
        { &hdmd.weight_blocks,  &hdmd.rot },
        { &hdmd.inverse_blocks, &hdmd.inv  },
    };
    // inverse transforms use the buffer type of the forward rotations, not the host type of a CPU-mapped table (no PCIe round trip per token)
    ggml_backend_buffer_type_t preferred_buft = nullptr;

    for (const auto & [blocks, target] : groups) {
        for (const auto & entry : *blocks) {
            const std::string & weight_name = entry.first;
            const uint32_t block_size = entry.second;
            const ggml_tensor * weight = get_tensor(weight_name.c_str());
            if (hdmd.tied_output && weight_name == "token_embd.weight") {
                weight = target == &hdmd.rot ? output : tok_embd;
                if (!weight || strcmp(weight->name, "token_embd.weight") != 0) {
                    throw std::runtime_error("prism.hadamard.tied_output is not bound to the token embedding");
                }
            }
            if (weight == nullptr) {
                if (ml && ml->is_tensor_skipped(weight_name)) {
                    continue;
                }
                throw std::runtime_error(format("prism.hadamard weight not found: %s", weight_name.c_str()));
            }
            if (weight->ne[0] % block_size != 0) {
                throw std::runtime_error(format(
                    "prism.hadamard block size %u does not divide input dimension %lld for %s",
                    block_size, (long long) weight->ne[0], weight_name.c_str()));
            }
            if (weight->buffer == nullptr) {
                throw std::runtime_error(format("prism.hadamard weight has no buffer: %s", weight_name.c_str()));
            }

            ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(weight->buffer);
            // CPU extra buffer types (e.g. CPU_REPACK) only accept tensors they can repack
            if (ggml_backend_dev_t dev = ggml_backend_buft_get_device(buft)) {
                if (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU) {
                    buft = ggml_backend_dev_buffer_type(dev);
                }
            }
            if (target == &hdmd.rot) {
                preferred_buft = buft;
            } else if (preferred_buft) {
                buft = preferred_buft;
            }
            auto it = std::find_if(rotations.begin(), rotations.end(),
                    [block_size, buft](const hadamard_rotation & rotation) {
                        return rotation.block_size == block_size && rotation.buft == buft;
                    });

            if (it == rotations.end()) {
                ggml_init_params params = {
                    /*.mem_size   =*/ ggml_tensor_overhead(),
                    /*.mem_buffer =*/ NULL,
                    /*.no_alloc   =*/ true,
                };
                ggml_context_ptr ctx { ggml_init(params) };
                if (!ctx) {
                    throw std::runtime_error("failed to create Hadamard rotation context");
                }

                ggml_tensor * rotation = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, block_size, block_size);
                char rotation_name[GGML_MAX_NAME];
                snprintf(rotation_name, sizeof(rotation_name), "prism.hadamard.%u", block_size);
                ggml_set_name(rotation, rotation_name);

                ggml_backend_buffer_ptr buffer { ggml_backend_alloc_ctx_tensors_from_buft(ctx.get(), buft) };
                if (!buffer) {
                    throw std::runtime_error(format("unable to allocate %s Hadamard rotation buffer", ggml_backend_buft_name(buft)));
                }
                ggml_backend_buffer_set_usage(buffer.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

                std::vector<float> data((size_t) block_size * block_size);
                const float scale = 1.0f / sqrtf((float) block_size);
                for (uint32_t row = 0; row < block_size; ++row) {
                    for (uint32_t col = 0; col < block_size; ++col) {
                        uint32_t parity = row & col;
                        parity ^= parity >> 16;
                        parity ^= parity >> 8;
                        parity ^= parity >> 4;
                        parity ^= parity >> 2;
                        parity ^= parity >> 1;
                        data[(size_t) row * block_size + col] = (parity & 1) ? -scale : scale;
                    }
                }
                ggml_backend_tensor_set(rotation, data.data(), 0, data.size() * sizeof(float));

                std::vector<ggml_backend_buffer_ptr> buffers;
                buffers.emplace_back(std::move(buffer));
                pimpl->ctxs_bufs.emplace_back(std::move(ctx), std::move(buffers));
                rotations.push_back({ block_size, buft, rotation });
                it = std::prev(rotations.end());
            }

            ggml_tensor * sign_tensor = nullptr;
            if (!hdmd.sign_data.empty()) {
                const uint32_t width = (uint32_t) weight->ne[0];
                const auto sd = hdmd.sign_data.find(width);
                if (sd == hdmd.sign_data.end()) {
                    throw std::runtime_error(format(
                        "prism.hadamard has no sign vector for width %u (%s)", width, weight_name.c_str()));
                }
                const auto key = std::make_pair(width, buft);
                auto st = sign_tensors.find(key);
                if (st == sign_tensors.end()) {
                    ggml_init_params params = {
                        /*.mem_size   =*/ ggml_tensor_overhead(),
                        /*.mem_buffer =*/ NULL,
                        /*.no_alloc   =*/ true,
                    };
                    ggml_context_ptr ctx { ggml_init(params) };
                    if (!ctx) {
                        throw std::runtime_error("failed to create Hadamard sign context");
                    }

                    ggml_tensor * signs = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, width);
                    char sign_name[GGML_MAX_NAME];
                    snprintf(sign_name, sizeof(sign_name), "prism.hadamard.signs.%u", width);
                    ggml_set_name(signs, sign_name);

                    ggml_backend_buffer_ptr buffer { ggml_backend_alloc_ctx_tensors_from_buft(ctx.get(), buft) };
                    if (!buffer) {
                        throw std::runtime_error(format("unable to allocate %s Hadamard sign buffer", ggml_backend_buft_name(buft)));
                    }
                    ggml_backend_buffer_set_usage(buffer.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

                    std::vector<float> data(width);
                    for (uint32_t i = 0; i < width; ++i) {
                        data[i] = (float) sd->second[i];
                    }
                    ggml_backend_tensor_set(signs, data.data(), 0, data.size() * sizeof(float));

                    std::vector<ggml_backend_buffer_ptr> buffers;
                    buffers.emplace_back(std::move(buffer));
                    pimpl->ctxs_bufs.emplace_back(std::move(ctx), std::move(buffers));
                    st = sign_tensors.emplace(key, signs).first;
                }
                sign_tensor = st->second;
            }

            llama_hadamard_transform transform { it->tensor, sign_tensor };
            // the GDN output projection reads its value heads in tiled order [hd, nk, rep], the fold used grouped order
            if (hdmd.gdn_v_grouped && weight_name.find(".ssm_out.") != std::string::npos) {
                const int64_t n_v = hparams.ssm_dt_rank;
                const int64_t n_k = hparams.ssm_n_group;
                if (n_k <= 0 || n_v <= 0 || n_v % n_k != 0 || weight->ne[0] % n_v != 0) {
                    throw std::runtime_error(format("prism.hadamard: bad GDN head geometry for %s", weight_name.c_str()));
                }
                transform.perm_hd  = weight->ne[0] / n_v;
                transform.perm_nk  = n_k;
                transform.perm_rep = n_v / n_k;
            }
            target->emplace(weight, transform);
        }
    }

    LLAMA_LOG_INFO("%s: loaded %zu Hadamard-folded weight(s) (%zu inverse-lookup) using %zu rotation(s) and %zu sign vector(s)\n",
            __func__, hdmd.rot.size() + hdmd.inv.size(), hdmd.inv.size(), rotations.size(), sign_tensors.size());
}

// Tell ggml which experts of each regular expert tensor also live in the always-resident hot bank, so the regular
// (cold) call leaves them out and the expert cache never plans them; every main-layer expert tensor is registered
// so the cache's resident census can name its layer. Data pointers are final here (buffers allocated and loaded).
void llama_model::register_moe_bank() {
    const char * dbg = getenv("GGML_MOE_HOT_DBG");
    const bool   hot_dbg = dbg && atoi(dbg) != 0; // debug modes run the bank's experts in the regular call
    // fork (LOOPQFN): looped-core slots repeat physical layers; register each expert tensor under its physical layer once
    const int    n_main  = (int) std::min<uint32_t>(hparams.n_layer() - n_layer_loop_slots, (uint32_t) layers.size());
    int    n_bank_layers = 0;
    size_t n_bank = 0, bank_bytes = 0;
    // LLAMA_MOE_BANK_KEEP loads a prefix of each bank (llama-model-loader.cpp): the slots past it leave the hot map,
    // so their experts are regular ones everywhere (graph, cache, arena)
    for (int il = 0; il < n_main; ++il) {
        const auto & layer = layers[il];
        ggml_tensor * map = layer.ffn_exps_hot_map;
        if (!map || map->type != GGML_TYPE_F32 || !layer.ffn_down_exps_hot) {
            continue;
        }
        std::vector<float> slot(ggml_nelements(map));
        ggml_backend_tensor_get(map, slot.data(), 0, ggml_nbytes(map));
        bool cut = false;
        for (float & s : slot) {
            if (s >= (float) layer.ffn_down_exps_hot->ne[2]) {
                s = -1.0f;
                cut = true;
            }
        }
        if (cut) {
            ggml_backend_tensor_set(map, slot.data(), 0, ggml_nbytes(map));
        }
    }
    for (int il = 0; il < n_main; ++il) {
        const auto & layer = layers[il];
        ggml_tensor * regular[] = { layer.ffn_up_exps, layer.ffn_gate_exps, layer.ffn_down_exps, layer.ffn_gate_up_exps };
        ggml_tensor * any = layer.ffn_down_exps ? layer.ffn_down_exps : layer.ffn_gate_up_exps;
        if (!any || any->ne[2] <= 0 || any->ne[2] > 512) {
            continue;
        }
        const int32_t n_expert = (int32_t) any->ne[2];
        std::vector<uint8_t> in_bank;
        std::vector<int32_t> bank_slot;
        const ggml_tensor * map = layer.ffn_exps_hot_map;
        // the graph runs a bank smaller than 2 x n_expert_used on the regular tensors alone (llama-graph.cpp)
        if (!hot_dbg && map && map->type == GGML_TYPE_F32 && ggml_nelements(map) == n_expert && layer.ffn_down_exps_hot &&
                layer.ffn_down_exps_hot->ne[2] >= 2 * (int64_t) hparams.n_expert_used(il)) {
            std::vector<float> slot(n_expert);
            ggml_backend_tensor_get(map, slot.data(), 0, n_expert * sizeof(float));
            in_bank.resize(n_expert);
            bank_slot.assign(n_expert, -1);
            size_t n = 0;
            for (int32_t e = 0; e < n_expert; ++e) {
                in_bank[e] = slot[e] >= 0.0f;
                n += in_bank[e];
                bank_slot[e] = in_bank[e] ? (int32_t) slot[e] : -1;
            }
            if (n > 0) {
                n_bank_layers++;
                n_bank += n;
                for (const ggml_tensor * t : { layer.ffn_up_exps_hot, layer.ffn_gate_exps_hot, layer.ffn_down_exps_hot }) {
                    bank_bytes += t ? ggml_nbytes(t) : 0;
                }
            } else {
                in_bank.clear();
            }
        }
        // fork AIPFIX ONEPATH: the expert cache also learns where each bank expert's rows are (device bank tensors)
        ggml_tensor * hot[] = { layer.ffn_up_exps_hot, layer.ffn_gate_exps_hot, layer.ffn_down_exps_hot, nullptr };
        for (int k = 0; k < 4; ++k) {
            ggml_tensor * t = regular[k];
            if (t && t->data && t->ne[2] == n_expert) {
                ggml_moe_bank_register(t->data, il, n_expert, in_bank.empty() ? nullptr : in_bank.data());
                moe_bank_registered.push_back(t->data);
                if (!in_bank.empty() && hot[k] && hot[k]->data && hot[k]->buffer &&
                        !ggml_backend_buffer_is_host(hot[k]->buffer) &&
                        hot[k]->ne[0] == t->ne[0] && hot[k]->ne[1] == t->ne[1] &&
                        *std::max_element(bank_slot.begin(), bank_slot.end()) < hot[k]->ne[2]) {
                    ggml_moe_bank_register_rows(t->data, hot[k]->data, hot[k]->type, hot[k]->nb[2], bank_slot.data());
                }
            }
        }
    }
    if (n_bank > 0) {
        LLAMA_LOG_INFO("[moe-bank] %zu experts in %d layers always resident (%.1f MiB)\n", n_bank, n_bank_layers, bank_bytes / 1048576.0);
        // fork AIPFIX BANKDET: with a bank, which experts the prompt leaves in the expert cache follows fill timing,
        // so an expert may be computed from its cache slot in one run and from the just-copied path in another.
        // Both use the same weights; only the summation order differs, so reruns can differ in last-digit rounding
        // (quality unchanged). LLAMA_MOE_BANK_DET=1 selects the deterministic cache mode (GGML_MOE_CACHE_DET) with
        // prompt queue limits that never bind, for identical reruns. It also selects GGML_MOE_BANK_P2_SAME=1 (copied
        // routes run the same 3XS kernel as cached ones): with the miss-list kernel instead, reruns still differed
        // (home dw1 identity, 11-04: P2_SAME=0 reruns diverged at token 71, P2_SAME=1 reruns 256/256 identical).
        // Off by default to keep the timing-driven fill and its speed. Explicit GGML_* settings win.
        const char * bd = getenv("LLAMA_MOE_BANK_DET");
        if (bd && atoi(bd) != 0) {
#ifdef _WIN32
            if (!getenv("GGML_MOE_CACHE_DET"))           { _putenv_s("GGML_MOE_CACHE_DET", "1"); }
            if (!getenv("GGML_CUDA_MOE_CACHE_QUEUE"))    { _putenv_s("GGML_CUDA_MOE_CACHE_QUEUE", "65536"); }
            if (!getenv("GGML_CUDA_MOE_CACHE_QUEUE_MB")) { _putenv_s("GGML_CUDA_MOE_CACHE_QUEUE_MB", "1024"); }
            if (!getenv("GGML_MOE_BANK_P2_SAME"))        { _putenv_s("GGML_MOE_BANK_P2_SAME", "1"); }
#else
            setenv("GGML_MOE_CACHE_DET", "1", 0);
            setenv("GGML_CUDA_MOE_CACHE_QUEUE", "65536", 0);
            setenv("GGML_CUDA_MOE_CACHE_QUEUE_MB", "1024", 0);
            setenv("GGML_MOE_BANK_P2_SAME", "1", 0);
#endif
            LLAMA_LOG_INFO("[moe-bank] deterministic expert cache: det=%s queue=%s/%s MiB p2_same=%s\n", getenv("GGML_MOE_CACHE_DET"),
                    getenv("GGML_CUDA_MOE_CACHE_QUEUE"), getenv("GGML_CUDA_MOE_CACHE_QUEUE_MB"), getenv("GGML_MOE_BANK_P2_SAME"));
        } else {
            LLAMA_LOG_INFO("[moe-bank] bank: reruns may differ in last-digit rounding; LLAMA_MOE_BANK_DET=1 for identical reruns\n");
        }
    }
    const size_t released = drop_moe_bank_host_copies();

    // fork AIPFIX BANKKEEP: every regular expert is served from the pinned arena, never from NVMe while decoding, so
    // a smaller bank (more regular copies kept) costs RAM here. With LLAMA_MOE_BANK_KEEP set, MemAvailable under
    // LLAMA_MOE_RAM_FLOOR_MIB (default 5120) stops the load.
    const auto * arena = pimpl->moe_arena.get();
    long long avail_kib = -1;
#ifdef __linux__
    // the shared usable-RAM reader: sees a cgroup limit, and an exhausted group (1 byte) stops the load
    if (const size_t avail = llama_moe_arena::available_memory()) { avail_kib = (long long) (avail >> 10); }
#endif
    long long majflt = -1;
    if (std::FILE * f = std::fopen("/proc/self/stat", "r")) {
        char buf[1024];
        const size_t n = std::fread(buf, 1, sizeof(buf) - 1, f);
        buf[n] = 0;
        std::fclose(f);
        // field 12 (majflt) counts from the end of the comm field "(...)"
        if (const char * p = std::strrchr(buf, ')')) {
            long long v[10] = {};
            if (std::sscanf(p + 1, " %*c %lld %lld %lld %lld %lld %lld %lld %lld %lld %lld",
                        &v[0], &v[1], &v[2], &v[3], &v[4], &v[5], &v[6], &v[7], &v[8], &v[9]) == 10) {
                majflt = v[8];
            }
        }
    }
    const size_t arena_bytes = arena && arena->data ? arena->size : 0;
    const char * keep = getenv("LLAMA_MOE_BANK_KEEP");
    if (!arena_bytes && !(keep && *keep)) {
        return;
    }
    LLAMA_LOG_INFO("[moe-bank] ram: arena %.2f GiB held (%.2f GiB released), MemAvailable %.2f GiB, major faults %lld\n",
            (arena_bytes - std::min(released, arena_bytes)) / 1073741824.0, released / 1073741824.0,
            avail_kib / 1048576.0, majflt);
    if (keep && *keep && avail_kib >= 0) {
        const char * floor_env = getenv("LLAMA_MOE_RAM_FLOOR_MIB");
        const long long floor_mib = floor_env && *floor_env ? atoll(floor_env) : 5120;
        if (avail_kib / 1024 < floor_mib) {
            throw std::runtime_error(format("[moe-bank] LLAMA_MOE_BANK_KEEP=%s leaves %.2f GiB of RAM available, under the %.2f GiB floor",
                    keep, avail_kib / 1048576.0, floor_mib / 1024.0));
        }
    }
}

// fork AIPNEXTK BANKDROP: one copy of each weight in use. A bank expert's regular (IQ3/Q2) bytes in the pinned expert
// arena are never needed: the bank call computes the expert and the regular call routes it with weight 0 (the hit/miss
// kernels skip it, and device uploads of its range write zeros). Their arena pages are released here; the bytes stay
// on NVMe in the model file. LLAMA_MOE_BANK_DROP=0 keeps them.
size_t llama_model::drop_moe_bank_host_copies() {
    const char * setting = getenv("LLAMA_MOE_BANK_DROP");
    if (setting && strcmp(setting, "0") == 0) { return 0; }
    const char * permanent = getenv("LLAMA_MOE_PERMANENT_MIB");
    if (permanent && *permanent && strcmp(permanent, "0") != 0) { return 0; } // the permanent-expert discard owns the arena
    auto * arena = pimpl->moe_arena.get();
    if (!arena || !arena->data || !arena->size) { return 0; }
    const uintptr_t base = (uintptr_t) arena->data;
    std::vector<std::pair<size_t, size_t>> ranges;
    std::vector<ggml_moe_bank_hole> holes;
    const int n_main = (int) std::min<uint32_t>(hparams.n_layer(), (uint32_t) layers.size());
    for (int il = 0; il < n_main; ++il) {
        const auto & layer = layers[il];
        for (const ggml_tensor * t : { layer.ffn_up_exps, layer.ffn_gate_exps, layer.ffn_down_exps, layer.ffn_gate_up_exps }) {
            if (!t || !t->data) { continue; }
            const uint8_t * in_bank = ggml_moe_bank_lookup(t->data);
            const uintptr_t data = (uintptr_t) t->data;
            if (!in_bank || data < base || data - base > arena->size || ggml_nbytes(t) > arena->size - (data - base)) { continue; }
            const size_t stride = t->nb[2];
            // fork: interleaved expert strides include other projections, which must stay intact.
            GGML_ASSERT(ggml_is_contiguous_2(t));
            const size_t bytes = ggml_row_size(t->type, t->ne[0]) * (size_t) t->ne[1];
            for (int64_t e = 0; e < t->ne[2]; ++e) {
                if (!in_bank[e]) { continue; }
                const size_t off = (data - base) + (size_t) e * stride;
                if (!ranges.empty() && ranges.back().first + ranges.back().second == off) {
                    ranges.back().second += bytes;
                    holes.back().end += bytes;
                } else {
                    ranges.emplace_back(off, bytes);
                    holes.push_back({ base + off, base + off + bytes });
                }
            }
        }
    }
    if (ranges.empty()) { return 0; }
    // register the holes first: from here on every device upload of these bytes writes zeros
    ggml_moe_bank_holes_set(holes.data(), holes.size());
    const int64_t t0 = ggml_time_us();
    try {
        const size_t released = arena->discard(ranges);
        LLAMA_LOG_INFO("[moe-bank] released %.2f GiB of arena RAM holding bank experts' regular copies (%zu ranges, %.1f ms)\n",
                released / 1073741824.0, ranges.size(), (ggml_time_us() - t0) / 1000.0);
        return released;
    } catch (const std::exception & error) {
        // nothing was released; the uploads still write zeros for these routes, which is the same math (weight 0)
        LLAMA_LOG_WARN("[moe-bank] arena release failed, bank experts' regular copies stay in RAM: %s\n", error.what());
    }
    return 0;
}

void llama_model::pin_borrowed_host_tensor(ggml_tensor * tensor) const {
    if (!ggml_backend_buffer_is_host(tensor->buffer)) {
        return;
    }
    std::lock_guard<std::mutex> lock(pimpl->borrowed_host_mutex);
    if (pimpl->borrowed_host_locks.count(tensor)) {
        return;
    }
    const size_t bytes = ggml_nbytes(tensor);
    auto pinned = std::make_unique<llama_borrowed_host_pin>();
    const char * method = "mlock";
    if (!devices.empty() && std::strcmp(ggml_backend_reg_name(ggml_backend_dev_backend_reg(devices.front().dev)), "CUDA") == 0) {
        auto reg = ggml_backend_dev_backend_reg(devices.front().dev);
        auto pin = (bool (*)(void *, size_t)) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_host_pin");
        auto unpin = (void (*)(void *)) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_host_unpin");
        if (!pin || !unpin || !pin(tensor->data, bytes)) {
#ifndef __linux__
            LLAMA_LOG_WARN("%s: cannot page-lock borrowed host %s on this platform; leaving it unpinned\n", __func__, tensor->name);
            return;
#else
            throw std::runtime_error(format("cannot pin borrowed host tensor %s via CUDA; request-time weight residency is required", tensor->name));
#endif
        }
        pinned->data = tensor->data;
        pinned->unpin = unpin;
        method = "CUDA host registration (private dense pages)";
    } else {
        pinned->locked = std::make_unique<llama_mlock>();
        pinned->locked->init(tensor->data);
        pinned->locked->grow_to(bytes);
        if (pinned->locked->locked_size() < bytes) {
            throw std::runtime_error(format("cannot pin borrowed host tensor %s; request-time weight residency is required", tensor->name));
        }
    }
    pimpl->borrowed_host_locks.emplace(tensor, std::move(pinned));
    LLAMA_LOG_INFO("%s: pinned borrowed host %s (%.2f MiB) via %s; donor-owned, no second weight allocation\n", __func__, tensor->name, bytes / 1048576.0, method);
}

// [Q8TC-PT] weight role tag from the tensor kind (what the graph uses the weight for); drafter weights get the draft
// bit. Only ".weight" tensors of a block are tagged; the tag is read by opt-in kernel selectors (GGML_CUDA_Q8TC_M1).
static void llama_tag_weight_role(llm_arch arch, const LLM_TN_IMPL & tn, ggml_tensor * t) {
    if (t == nullptr || tn.bid < 0 || tn.suffix == nullptr || strcmp(tn.suffix, "weight") != 0) {
        return;
    }
    ggml_weight_role role = GGML_WEIGHT_ROLE_NONE;
    switch (tn.tensor) {
        case LLM_TENSOR_ATTN_Q: case LLM_TENSOR_ATTN_K: case LLM_TENSOR_ATTN_V: case LLM_TENSOR_ATTN_QKV:
        case LLM_TENSOR_ATTN_GATE: case LLM_TENSOR_ATTN_REL: case LLM_TENSOR_ATTN_SINK_PROJ:
        case LLM_TENSOR_ATTN_K_CONV_PROJ: case LLM_TENSOR_ATTN_V_CONV_PROJ:
            role = GGML_WEIGHT_ROLE_ATTN_QKV; break;
        case LLM_TENSOR_ATTN_OUT:
            role = GGML_WEIGHT_ROLE_ATTN_OUT; break;
        case LLM_TENSOR_FFN_GATE: case LLM_TENSOR_FFN_UP: case LLM_TENSOR_FFN_DOWN:
        case LLM_TENSOR_FFN_GATE_SHEXP: case LLM_TENSOR_FFN_UP_SHEXP: case LLM_TENSOR_FFN_DOWN_SHEXP:
            role = GGML_WEIGHT_ROLE_FFN; break;
        default:
            return;
    }
    ggml_set_weight_role(t, role, arch == LLM_ARCH_DFLASH);
}

ggml_tensor * llama_model_base::create_tensor(llama_model_loader & ml, const LLM_TN_IMPL & tn, const std::initializer_list<int64_t> & ne, int flags) {
    const bool is_scale = tn.suffix != nullptr && (strcmp(tn.suffix, "scale") == 0 || strcmp(tn.suffix, "input_scale") == 0);
    if (is_scale) {
        const auto it = scales_by_name.find(tn.str());
        if (it != scales_by_name.end()) {
            // [UPSYNC] the scale was already loaded with its weight (auto scale). Hand it out only in the shape asked for;
            // otherwise an optional explicit scale declines and the graph applies the auto scale in its own shape.
            ggml_tensor * s = it->second;
            bool same = true;
            size_t i = 0;
            for (const int64_t d : ne) { same = same && i < GGML_MAX_DIMS && s->ne[i] == d; ++i; }
            for (; i < GGML_MAX_DIMS; ++i) { same = same && s->ne[i] == 1; }
            if (same) {
                return s;
            }
            // decline only where the graph's auto scale will apply it instead (F8_E4M3 by default, every type with
            // LLAMA_AUTO_WEIGHT_SCALES=1, none with =0); otherwise a mismatch fails loudly as in the RC
            ggml_type w_type = GGML_TYPE_COUNT;
            std::array<int64_t, GGML_MAX_DIMS> w_ne{};
            const bool has_w = ml.get_tensor_info(LLM_TN_IMPL(tn.arch, tn.tensor, "weight", tn.bid, tn.xid).str().c_str(), w_type, w_ne);
            const char * ae = getenv("LLAMA_AUTO_WEIGHT_SCALES");
            const int amode = ae == nullptr ? 1 : atoi(ae) != 0 ? 2 : 0;
            const bool is_exl3_nt = has_w && ggml_type_is_exl3_nt(w_type);
            const bool auto_applies = is_exl3_nt || (strcmp(tn.suffix, "scale") == 0 && has_w &&
                (amode == 2 || (amode == 1 && w_type == GGML_TYPE_F8_E4M3)));
            const bool is_input_scale = strcmp(tn.suffix, "input_scale") == 0; // never applied by our graphs (except EXL3)
            if ((flags & TENSOR_NOT_REQUIRED) && (auto_applies || is_input_scale)) {
                return nullptr;
            }
            throw std::runtime_error(format("%s: scale tensor '%s' has shape [%lld, %lld, %lld, %lld], not the shape this model expects",
                __func__, tn.str().c_str(), (long long) s->ne[0], (long long) s->ne[1], (long long) s->ne[2], (long long) s->ne[3]));
        }
    }
    if (tn.suffix != nullptr && strcmp(tn.suffix, "weight") == 0 && !ml.files.empty() && !(flags & TENSOR_DUPLICATED)) {
        const ggml_op op = llm_tensor_info_for(tn.tensor).op;
        if (op == GGML_OP_MUL_MAT || op == GGML_OP_MUL_MAT_ID) {
            if (ggml_tensor * proxy = create_hilo_tensor(ml, tn, ne, flags)) {
                return proxy;
            }
        }
    }
    // fork: Reuse only dense, byte-identical tensors. The donor retains their buffers and metadata.
    if (params.tensor_borrow_from && n_devices() <= 1 && params.tensor_borrow_from->n_devices() <= 1 &&
            dev_output() == params.tensor_borrow_from->dev_output() && split_mode() != LLAMA_SPLIT_MODE_TENSOR &&
            params.tensor_borrow_from->split_mode() != LLAMA_SPLIT_MODE_TENSOR && !(flags & (TENSOR_SKIP | TENSOR_DUPLICATED | TENSOR_ALLOW_RESHAPE)) &&
            (tn.tensor == LLM_TENSOR_OUTPUT || tn.tensor == LLM_TENSOR_TOKEN_EMBD)) {
        auto * donor = tn.tensor == LLM_TENSOR_OUTPUT ? params.tensor_borrow_from->output : params.tensor_borrow_from->tok_embd;
        if (donor && ml.try_borrow_tensor(tn, ne, donor)) {
            // fork: Keep shared CPU weights resident without locking the PLE table.
            const char * pin = std::getenv("LLAMA_MTP_PIN_BORROWED_HOST");
            const char * q4p_round = std::getenv("GGML_CUDA_Q4P_ROUND");
            if ((pin && std::atoi(pin) != 0) || (q4p_round && std::atoi(q4p_round) != 0 && (!pin || std::atoi(pin) != 0))) {
                params.tensor_borrow_from->pin_borrowed_host_tensor(donor);
            }
            if (tn.tensor == LLM_TENSOR_OUTPUT) {
                params.tensor_borrow_from->output_borrowed = true; // [HEADLOAN] a borrowed head is never lent
                llama_outcold_add_user(this, donor);                 // [OUTCOLD] no-op unless the lender prepared it
            }
            tensors_by_name.emplace_back(donor->name, donor);
            return donor;
        }
    }
    // [HEADLOAN] (#247) LLAMA_INK_HEAD_LOAN=1: the head goes to host memory (no CPU repack); the context uploads
    // it into a VRAM buffer of its own and lends that buffer to streamed prompts (llama-ink-headloan.h)
    if (tn.tensor == LLM_TENSOR_OUTPUT && tn.bid == -1 && !no_alloc() && llama_ink_headloan_wanted(arch) && pimpl->dev_output.dev &&
            ggml_backend_dev_type(pimpl->dev_output.dev) == GGML_BACKEND_DEVICE_TYPE_GPU && n_devices() == 1 &&
            split_mode() != LLAMA_SPLIT_MODE_TENSOR && ggml_backend_dev_host_buffer_type(pimpl->dev_output.dev)) {
        // the CPU runs a matmul from a host buffer (the GPU device rejects a weight in it); with mmap the loader keeps
        // the head in a plain CPU buffer instead of the pinned one
        const buft_list_t host_list = { { ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU), ggml_backend_dev_host_buffer_type(pimpl->dev_output.dev) } };
        output_host_loan = true;
        return ml.create_tensor(hparams, &pimpl->cpu_buft_list, pimpl->dev_input.buft_list, &host_list, nullptr, tn, ne, flags);
    }
    const buft_list_t * buft_list_layer = nullptr;
    if (tn.bid != -1) {
        // blocks that are not model layers (e.g. the blocks of a head) go with the output
        const int bid = tn.bid == create_bid_from && create_bid_to >= 0 ? create_bid_to : tn.bid;
        buft_list_layer = (size_t) bid < pimpl->dev_layer.size() ? pimpl->dev_layer.at(bid).buft_list : pimpl->dev_output.buft_list;
    }
    ggml_tensor * t = ml.create_tensor(
        hparams, &pimpl->cpu_buft_list, pimpl->dev_input.buft_list, pimpl->dev_output.buft_list, buft_list_layer,
        tn, ne, flags);

    llama_tag_weight_role(arch, tn, t); // [Q8TC-PT] TESTABLE88 resolve: tag before the scale early returns
    if (is_scale && t != nullptr) {
        scales_by_name[tn.str()] = t;
    }
    if (tn.suffix == nullptr || strcmp(tn.suffix, "weight") != 0 || (flags & llama_model_loader::TENSOR_NO_SCALE)) {
        return t;
    }
    const ggml_op op = llm_tensor_info_for(tn.tensor).op;
    if (op != GGML_OP_MUL_MAT && op != GGML_OP_MUL_MAT_ID) {
        return t;
    }
    if (t == nullptr && !(flags & llama_model_loader::TENSOR_SKIP)) {
        return t;
    }

    const int scale_flags = TENSOR_NOT_REQUIRED | (flags & (TENSOR_SKIP | TENSOR_DUPLICATED));
    const std::pair<const char *, std::unordered_map<const ggml_tensor *, ggml_tensor *> *> scale_suffixes[] = {
        { "scale",       &w_scales.scale       },
        { "input_scale", &w_scales.input_scale },
    };
    for (const auto & [suffix, map] : scale_suffixes) {
        const LLM_TN_IMPL tn_s(tn.arch, tn.tensor, suffix, tn.bid, tn.xid);
        const std::string name = tn_s.str();
        std::array<int64_t, GGML_MAX_DIMS> s_ne = { 1, 1, 1, 1 };
        ggml_type s_type = GGML_TYPE_COUNT;
        if (!ml.get_tensor_info(name.c_str(), s_type, s_ne)) {
            continue;
        }
        const int64_t * ne = s_ne.data();
        ggml_tensor * s = nullptr;
        if (const auto it = scales_by_name.find(name); it != scales_by_name.end()) {
            s = it->second;
        } else {
            s = ml.create_tensor(
                hparams, &pimpl->cpu_buft_list, pimpl->dev_input.buft_list, pimpl->dev_output.buft_list, buft_list_layer,
                tn_s, {ne[0], ne[1], ne[2], ne[3]}, scale_flags);
            if (s != nullptr) {
                scales_by_name[name] = s;
            }
        }
        if (t != nullptr && s != nullptr) {
            if (ggml_type_is_exl3_nt(t->type)) {
                if (s->type != GGML_TYPE_F16) {
                    throw std::runtime_error(format("EXL3 side tensor %s must be F16", s->name));
                }
            } else {
                if (s->type != GGML_TYPE_F32) {
                    throw std::runtime_error(format("scale tensor %s must be F32", s->name));
                }
                if (strcmp(suffix, "input_scale") == 0 && !ggml_is_scalar(s) &&
                        !(op == GGML_OP_MUL_MAT_ID && ggml_is_vector(s) && s->ne[0] == t->ne[2])) {
                    throw std::runtime_error(format("input scale tensor %s must be scalar or have one value per expert", s->name));
                }
            }
            (*map)[t] = s;
        }
    }

    return t;
}

ggml_tensor * llama_model_base::create_hilo_tensor(llama_model_loader & ml, const LLM_TN_IMPL & tn, const std::initializer_list<int64_t> & ne, int flags) {
    const std::string base = tn.str();
    ggml_type t_hi = GGML_TYPE_COUNT, t_lo = GGML_TYPE_COUNT, t_perm = GGML_TYPE_COUNT, t_base = GGML_TYPE_COUNT;
    std::array<int64_t, GGML_MAX_DIMS> ne_hi = { 1, 1, 1, 1 }, ne_lo = { 1, 1, 1, 1 }, ne_perm = { 1, 1, 1, 1 }, ne_base = { 1, 1, 1, 1 };
    const bool has_hi   = ml.get_tensor_info(llama_hilo_name(base, "hi").c_str(), t_hi, ne_hi);
    const bool has_lo   = ml.get_tensor_info(llama_hilo_name(base, "lo").c_str(), t_lo, ne_lo);
    const bool has_perm = ml.get_tensor_info(llama_hilo_name(base, "row_perm").c_str(), t_perm, ne_perm);
    if (!has_hi && !has_lo && !has_perm) {
        return nullptr;
    }
    if (!has_hi || !has_lo || !has_perm) {
        throw std::runtime_error(format("HiLo tensor '%s': the file has only some of .hi / .lo / .row_perm", base.c_str()));
    }
    const bool base_present = ml.get_tensor_info(base.c_str(), t_base, ne_base);

    const int64_t m_packed = ne_hi[1] + ne_lo[1];
    int64_t m_logical = m_packed;
    const std::string key = llama_hilo_logical_rows_key(base);
    const int64_t kid = gguf_find_key(ml.metadata, key.c_str());
    if (kid >= 0) {
        if (gguf_get_kv_type(ml.metadata, kid) != GGUF_TYPE_UINT32) {
            throw std::runtime_error(format("HiLo tensor '%s': %s must be a uint32", base.c_str(), key.c_str()));
        }
        m_logical = gguf_get_val_u32(ml.metadata, kid);
    }
    const std::string err = llama_hilo_validate_meta(base, base_present, t_hi, ne_hi.data(), t_lo, ne_lo.data(), t_perm, ne_perm.data(), m_logical);
    if (!err.empty()) {
        throw std::runtime_error(err);
    }

    const int64_t K = ne_hi[0];
    const int64_t E = ne_hi[2];
    std::array<int64_t, GGML_MAX_DIMS> want = { 1, 1, 1, 1 };
    size_t nd = 0;
    for (const int64_t d : ne) {
        if (nd < GGML_MAX_DIMS) {
            want[nd] = d;
        }
        ++nd;
    }
    if (nd > GGML_MAX_DIMS || want[0] != K || want[1] != m_logical || want[2] != E || want[3] != 1) {
        throw std::runtime_error(format("HiLo tensor '%s' has logical shape [%lld, %lld, %lld], the model expects [%lld, %lld, %lld, %lld]",
                base.c_str(), (long long) K, (long long) m_logical, (long long) E,
                (long long) want[0], (long long) want[1], (long long) want[2], (long long) want[3]));
    }

    const buft_list_t * buft_list_layer = nullptr;
    if (tn.bid != -1) {
        const int bid = tn.bid == create_bid_from && create_bid_to >= 0 ? create_bid_to : tn.bid;
        buft_list_layer = (size_t) bid < pimpl->dev_layer.size() ? pimpl->dev_layer.at(bid).buft_list : pimpl->dev_output.buft_list;
    }
    const int sflags = llama_model_loader::TENSOR_HILO | (flags & TENSOR_SKIP);
    auto make = [&](const char * suffix, const std::array<int64_t, GGML_MAX_DIMS> & n) {
        return ml.create_tensor(hparams, &pimpl->cpu_buft_list, pimpl->dev_input.buft_list, pimpl->dev_output.buft_list, buft_list_layer,
                LLM_TN_IMPL(tn.arch, tn.tensor, suffix, tn.bid, tn.xid), { n[0], n[1], n[2] }, sflags);
    };
    ggml_tensor * hi = make("weight.hi", ne_hi);
    ggml_tensor * lo = make("weight.lo", ne_lo);
    if (flags & TENSOR_SKIP) {
        make("weight.row_perm", ne_perm);
        return nullptr;
    }
    if (hi == nullptr || lo == nullptr) {
        throw std::runtime_error(format("HiLo tensor '%s': failed to create its tiers", base.c_str()));
    }
    ggml_tensor * perm = ml.create_tensor_beside(llama_hilo_name(base, "row_perm"), hi);

    if (!hilo_ctx) {
        ggml_init_params ip = { ggml_tensor_overhead() * (size_t) (ml.n_tensors + 1), nullptr, true };
        hilo_ctx.reset(ggml_init(ip));
        if (!hilo_ctx) {
            throw std::runtime_error("failed to create the HiLo proxy context");
        }
    }
    ggml_tensor * proxy = ggml_new_tensor_3d(hilo_ctx.get(), t_hi, K, m_logical, E);
    ggml_set_name(proxy, base.c_str());
    llama_tag_weight_role(arch, tn, proxy);
    hilo_weights[proxy] = { hi, lo, perm, m_logical, false };
    LLAMA_LOG_DEBUG("%s: %s = HiLo %s x %lld + %s x %lld rows (%lld logical, %s map)\n", __func__, base.c_str(),
            ggml_type_name(t_hi), (long long) ne_hi[1], ggml_type_name(t_lo), (long long) ne_lo[1], (long long) m_logical,
            ne_perm[1] > 1 ? "per-expert" : "shared");
    return proxy;
}

namespace {
std::mutex                        g_hilo_models_mutex;
std::vector<const llama_model *>  g_hilo_models; // live models with HiLo weights: a graph may read another model's weights
}

const llama_hilo_weight * llama_model::hilo_of(const ggml_tensor * w) const {
    if (hilo_weights.empty() || w == nullptr) {
        return nullptr;
    }
    const auto it = hilo_weights.find(w);
    return it == hilo_weights.end() ? nullptr : &it->second;
}

void llama_model::hilo_check_loaded() {
    if (hilo_weights.empty()) {
        return;
    }
    size_t n_sorted = 0;
    for (auto & [proxy, hw] : hilo_weights) {
        if (hw.row_perm->buffer == nullptr) {
            continue;
        }
        std::vector<int32_t> perm((size_t) ggml_nelements(hw.row_perm));
        ggml_backend_tensor_get(hw.row_perm, perm.data(), 0, perm.size() * sizeof(int32_t));
        bool sorted = false;
        const std::string err = llama_hilo_validate_perm(perm.data(), hw.hi->ne[1], hw.row_perm->ne[0], hw.row_perm->ne[1], hw.m_logical, &sorted);
        if (!err.empty()) {
            throw std::runtime_error(std::string(ggml_get_name(proxy)) + ": " + err);
        }
        hw.sorted_within_tiers = sorted;
        n_sorted += sorted;
    }
    LLAMA_LOG_INFO("%s: %zu HiLo row-split weights (%zu with sorted tiers)\n", __func__, hilo_weights.size(), n_sorted);
    std::lock_guard<std::mutex> lock(g_hilo_models_mutex);
    if (std::find(g_hilo_models.begin(), g_hilo_models.end(), this) == g_hilo_models.end()) {
        g_hilo_models.push_back(this);
    }
}

static void llama_hilo_forget(const llama_model * model) {
    std::lock_guard<std::mutex> lock(g_hilo_models_mutex);
    g_hilo_models.erase(std::remove(g_hilo_models.begin(), g_hilo_models.end(), model), g_hilo_models.end());
}

static void llama_hilo_rewrite(const llama_model & model, ggml_cgraph * gf) {
    std::unique_lock<std::mutex> lock(g_hilo_models_mutex);
    if (g_hilo_models.empty() && model.hilo_weights.empty()) {
        return;
    }
    const std::vector<const llama_model *> models = g_hilo_models;
    lock.unlock();
    llama_hilo_rewrite_graph(gf, [&](const ggml_tensor * t) -> const llama_hilo_weight * {
        if (const llama_hilo_weight * hw = model.hilo_of(t)) {
            return hw;
        }
        for (const llama_model * m : models) {
            if (const llama_hilo_weight * hw = m->hilo_of(t)) {
                return hw;
            }
        }
        return nullptr;
    });
}

const llama_model::exl3_side * llama_model::exl3_side_of(const ggml_tensor * w) const {
    if (exl3_sides.empty() || w == nullptr) {
        return nullptr;
    }
    const auto it = exl3_sides.find(w);
    return it == exl3_sides.end() ? nullptr : &it->second;
}

std::string llama_model::arch_name() const {
    return llm_arch_name(arch);
}

std::string llama_model::type_name() const {
    return llm_type_name(type);
}

std::string llama_model::desc() const {
    return pimpl->desc_str;
}

llama_ftype llama_model::ftype() const {
    return pimpl->ftype;
}

size_t llama_model::size() const {
    return pimpl->n_bytes;
}

size_t llama_model::n_tensors() const {
    return tensors_by_name.size();
}

size_t llama_model::n_devices() const {
    return devices.size();
}

const float * llama_model::tensor_split() const {
    return params.tensor_split;
}

uint32_t llama_model::n_gpu_layers() const {
    // note: plus 1 for the "output" layer
    if (params.n_gpu_layers < 0) {
        return hparams.n_layer_all + 1;
    }
    if (n_layer_loop_slots > 0) {
        // fork (LOOPQ): the repeat slots share the physical weights, so -ngl counts physical layers; a full offload
        // covers every slot, a partial one would put whole physical layers on the CPU behind the slot count
        const uint32_t n_phys_all = hparams.n_layer_all + 1 - n_layer_loop_slots;
        if ((uint32_t) params.n_gpu_layers >= n_phys_all) {
            return hparams.n_layer_all + 1;
        }
        if (params.n_gpu_layers > 0) {
            throw std::runtime_error(format("looped core: partial offload (-ngl %d of %u layers) is not supported",
                    params.n_gpu_layers, n_phys_all));
        }
    }
    return params.n_gpu_layers;
}

llama_split_mode llama_model::split_mode() const {
    return params.split_mode;
}

llama_load_mode llama_model::load_mode() const {
    return params.load_mode;
}

std::vector<llama_model::mapping> llama_model::get_mappings() const {
    std::vector<mapping> res;
    for (size_t i = 0; i < pimpl->mappings.size(); i++) {
        res.push_back({ pimpl->mapping_paths[i], pimpl->mappings[i]->addr(), pimpl->mappings[i]->size() });
    }
    return res;
}

bool llama_model::no_alloc() const {
    return params.no_alloc;
}

const llama_ink_host_buffer * llama_model::ink_host_buffer() const {
    return pimpl->ink_host.get();
}

std::shared_ptr<void> llama_model::ink_host_pin() const {
    return pimpl->ink_host_pin;
}

void llama_model::ink_host_pin_set(std::shared_ptr<void> state) const {
    pimpl->ink_host_pin = std::move(state);
}

bool llama_model::no_host() const {
    return params.no_host;
}

std::map<ggml_backend_buffer_type_t, size_t> llama_model::memory_breakdown() const {
    std::map<ggml_backend_buffer_type_t, size_t> ret;
    if (pimpl->moe_arena) {
        ret[ggml_backend_buffer_get_type(pimpl->moe_arena->buffer.get())] += pimpl->moe_arena->size;
    }
    for (const auto & [ctx, bufs] : pimpl->ctxs_bufs) {
        if (no_alloc()) {
            GGML_ASSERT(bufs.size() == 1);
            ggml_backend_buffer_t buf = bufs[0].get();
            GGML_ASSERT(ggml_backend_buffer_get_base(buf) == nullptr);
            ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(buf);
            ret[buft] += ggml_backend_alloc_ctx_tensors_from_buft_size(ctx.get(), buft);
        } else {
            for (const auto & buf : bufs) {
                // GGML_ASSERT(ggml_backend_buffer_get_base(buf.get()) != nullptr); // multi_buffer does not have a defined base
                ret[ggml_backend_buffer_get_type(buf.get())] += ggml_backend_buffer_get_size(buf.get());
            }
        }
    }
    return ret;
}

uint64_t llama_model::n_elements() const {
    return pimpl->n_elements;
}

void llama_model::print_info() const {
    const std::string rope_scaling_type = llama_rope_scaling_type_name(hparams.rope_scaling_type_train);

    auto print_f = [](const std::function<int32_t(uint32_t)> & f, uint32_t n) {
        bool is_var = false;

        std::vector<int32_t> v;
        for (uint32_t i = 0; i < n; ++i) {
            v.push_back(f(i));
            if (v[i] != v[0]) {
                is_var = true;
            }
        }

        std::stringstream ss;

        if (is_var) {
            ss << "[";
            for (uint32_t i = 0; i < n; ++i) {
                ss << v[i];
                if (i < n - 1) {
                    ss << ", ";
                }
            }
            ss << "]";
        } else {
            ss << v[0];
        }

        return ss.str();
    };

    // hparams
    LLAMA_LOG_INFO("%s: arch                  = %s\n",     __func__, arch_name().c_str());
    LLAMA_LOG_INFO("%s: vocab_only            = %d\n",     __func__, hparams.vocab_only);
    LLAMA_LOG_INFO("%s: no_alloc              = %d\n",     __func__, no_alloc());

    if (!hparams.vocab_only) {
        LLAMA_LOG_INFO("%s: n_ctx_train           = %u\n",     __func__, hparams.n_ctx_train);
        LLAMA_LOG_INFO("%s: n_embd_inp            = %u\n",     __func__, hparams.n_embd_inp());
        LLAMA_LOG_INFO("%s: n_embd                = %u\n",     __func__, hparams.n_embd);
        LLAMA_LOG_INFO("%s: n_embd_out            = %u\n",     __func__, hparams.n_embd_out());
        LLAMA_LOG_INFO("%s: n_layer               = %u\n",     __func__, hparams.n_layer());
        LLAMA_LOG_INFO("%s: n_layer_all           = %u\n",     __func__, hparams.n_layer_all);
        LLAMA_LOG_INFO("%s: n_head                = %s\n",     __func__, print_f([&](uint32_t il) { return hparams.n_head(il);    }, hparams.n_layer_all).c_str());
        LLAMA_LOG_INFO("%s: n_head_kv             = %s\n",     __func__, print_f([&](uint32_t il) { return hparams.n_head_kv(il); }, hparams.n_layer_all).c_str());
        LLAMA_LOG_INFO("%s: n_rot                 = %u\n",     __func__, hparams.n_rot_full);
        LLAMA_LOG_INFO("%s: n_swa                 = %u\n",     __func__, hparams.n_swa);
        LLAMA_LOG_INFO("%s: is_swa_any            = %u\n",     __func__, hparams.is_swa_any());
        LLAMA_LOG_INFO("%s: non_causal_type       = %d\n",     __func__, hparams.non_causal_type);
        LLAMA_LOG_INFO("%s: n_embd_head_k         = %u\n",     __func__, hparams.n_embd_head_k_full);
        LLAMA_LOG_INFO("%s: n_embd_head_v         = %u\n",     __func__, hparams.n_embd_head_v_full);
        LLAMA_LOG_INFO("%s: n_gqa                 = %s\n",     __func__, print_f([&](uint32_t il) { return hparams.n_gqa(il);        }, hparams.n_layer_all).c_str());
        LLAMA_LOG_INFO("%s: n_embd_k_gqa          = %s\n",     __func__, print_f([&](uint32_t il) { return hparams.n_embd_k_gqa(il); }, hparams.n_layer_all).c_str());
        LLAMA_LOG_INFO("%s: n_embd_v_gqa          = %s\n",     __func__, print_f([&](uint32_t il) { return hparams.n_embd_v_gqa(il); }, hparams.n_layer_all).c_str());
        LLAMA_LOG_INFO("%s: f_norm_eps            = %.1e\n",   __func__, hparams.f_norm_eps);
        LLAMA_LOG_INFO("%s: f_norm_rms_eps        = %.1e\n",   __func__, hparams.f_norm_rms_eps);
        LLAMA_LOG_INFO("%s: f_clamp_kqv           = %.1e\n",   __func__, hparams.f_clamp_kqv);
        LLAMA_LOG_INFO("%s: f_max_alibi_bias      = %.1e\n",   __func__, hparams.f_max_alibi_bias);
        LLAMA_LOG_INFO("%s: f_logit_scale         = %.1e\n",   __func__, hparams.f_logit_scale);
        LLAMA_LOG_INFO("%s: f_attn_scale          = %.1e\n",   __func__, hparams.f_attention_scale);
        LLAMA_LOG_INFO("%s: f_attn_value_scale    = %.4f\n",   __func__, hparams.f_attn_value_scale);
        LLAMA_LOG_INFO("%s: n_ff                  = %s\n",     __func__, print_f([&](uint32_t il) { return hparams.n_ff(il); }, hparams.n_layer_all).c_str());
        LLAMA_LOG_INFO("%s: n_expert              = %u\n",     __func__, hparams.n_expert);
        LLAMA_LOG_INFO("%s: n_expert_used         = %u\n",     __func__, hparams.n_expert_used());
        LLAMA_LOG_INFO("%s: n_expert_groups       = %d\n",     __func__, hparams.n_expert_groups);
        LLAMA_LOG_INFO("%s: n_group_used          = %d\n",     __func__, hparams.n_group_used);
        LLAMA_LOG_INFO("%s: causal attn           = %d\n",     __func__, hparams.causal_attn);
        LLAMA_LOG_INFO("%s: pooling type          = %d\n",     __func__, hparams.pooling_type);
        LLAMA_LOG_INFO("%s: rope type             = %d\n",     __func__, hparams.rope_type);
        LLAMA_LOG_INFO("%s: rope scaling          = %s\n",     __func__, rope_scaling_type.c_str());
        LLAMA_LOG_INFO("%s: freq_base_train       = %.1f\n",   __func__, hparams.rope_freq_base_train);
        LLAMA_LOG_INFO("%s: freq_scale_train      = %g\n",     __func__, hparams.rope_freq_scale_train);
        if (hparams.swa_type != LLAMA_SWA_TYPE_NONE) {
            LLAMA_LOG_INFO("%s: freq_base_swa         = %.1f\n",   __func__, hparams.rope_freq_base_train_swa);
            LLAMA_LOG_INFO("%s: freq_scale_swa        = %g\n",     __func__, hparams.rope_freq_scale_train_swa);
            LLAMA_LOG_INFO("%s: n_embd_head_k_swa     = %u\n",     __func__, hparams.n_embd_head_k_swa);
            LLAMA_LOG_INFO("%s: n_embd_head_v_swa     = %u\n",     __func__, hparams.n_embd_head_v_swa);
            LLAMA_LOG_INFO("%s: n_rot_swa             = %u\n",     __func__, hparams.n_rot_swa);
        }
        LLAMA_LOG_INFO("%s: n_ctx_orig_yarn       = %u\n",     __func__, hparams.n_ctx_orig_yarn);
        LLAMA_LOG_INFO("%s: rope_yarn_log_mul     = %.4f\n",   __func__, hparams.rope_yarn_log_mul);
        LLAMA_LOG_INFO("%s: rope_finetuned        = %s\n",     __func__, hparams.rope_finetuned ? "yes" : "unknown");
        if (arch == LLM_ARCH_GRANITE &&
            std::any_of(hparams.deepstack_mapping_arr.begin(),
                        hparams.deepstack_mapping_arr.end(),
                        [](const auto & entry) { return entry >= 0; })) {
            LLAMA_LOG_INFO("%s: deepstack_mapping_arr = %s\n", __func__,
                           print_f([&](uint32_t il) { return hparams.deepstack_mapping_arr[il]; },
                           hparams.n_layer_all).c_str());
        }
        // MRoPE (Multi-axis Rotary Position Embedding) sections
        if (const auto & s = hparams.rope_sections; s[0] || s[1] || s[2] || s[3]) {
            LLAMA_LOG_INFO("%s: mrope sections        = [%d, %d, %d, %d]\n", __func__, s[0], s[1], s[2], s[3]);
        }
        if (hparams.rope_section_order != LLAMA_ROPE_SECTION_ORDER_TYXZ) {
            LLAMA_LOG_INFO("%s: rope section order    = %s\n", __func__, llama_rope_section_order_name(hparams.rope_section_order).c_str());
        }
        if (!classifier_labels.empty()) {
            LLAMA_LOG_INFO("%s: n_cls_out             = %u\n", __func__, hparams.n_cls_out);

            size_t i = 0;
            for (const auto & label : classifier_labels) {
                LLAMA_LOG_INFO("%s: cls_label[%2zu]         = %s\n", __func__, i++, label.c_str());
            }
        }

        if (arch == LLM_ARCH_MAMBA ||
                arch == LLM_ARCH_MAMBA2 ||
                arch == LLM_ARCH_JAMBA ||
                arch == LLM_ARCH_FALCON_H1 ||
                arch == LLM_ARCH_PLAMO2 ||
                arch == LLM_ARCH_GRANITE_HYBRID ||
                arch == LLM_ARCH_QWEN3NEXT ||
                graph_family() == LLM_ARCH_QWEN35 ||
                graph_family() == LLM_ARCH_QWEN35MOE ||
                arch == LLM_ARCH_CLOVER_MOE ||
                arch == LLM_ARCH_ZONOS3 ||
                arch == LLM_ARCH_NEMOTRON_H ||
                arch == LLM_ARCH_NEMOTRON_H_MOE) {
            LLAMA_LOG_INFO("%s: ssm_d_conv            = %u\n",     __func__, hparams.ssm_d_conv);
            LLAMA_LOG_INFO("%s: ssm_d_inner           = %u\n",     __func__, hparams.ssm_d_inner);
            LLAMA_LOG_INFO("%s: ssm_d_state           = %u\n",     __func__, hparams.ssm_d_state);
            LLAMA_LOG_INFO("%s: ssm_dt_rank           = %u\n",     __func__, hparams.ssm_dt_rank);
            LLAMA_LOG_INFO("%s: ssm_n_group           = %u\n",     __func__, hparams.ssm_n_group);
            LLAMA_LOG_INFO("%s: ssm_dt_b_c_rms        = %d\n",     __func__, hparams.ssm_dt_b_c_rms);
        }

        LLAMA_LOG_INFO("%s: model type            = %s\n",     __func__, type_name().c_str());
        if (pimpl->n_elements >= 1e12) {
            LLAMA_LOG_INFO("%s: model params          = %.2f T\n", __func__, pimpl->n_elements*1e-12);
        } else if (pimpl->n_elements >= 1e9) {
            LLAMA_LOG_INFO("%s: model params          = %.2f B\n", __func__, pimpl->n_elements*1e-9);
        } else if (pimpl->n_elements >= 1e6) {
            LLAMA_LOG_INFO("%s: model params          = %.2f M\n", __func__, pimpl->n_elements*1e-6);
        } else {
            LLAMA_LOG_INFO("%s: model params          = %.2f K\n", __func__, pimpl->n_elements*1e-3);
        }

        // general kv
        LLAMA_LOG_INFO("%s: general.name          = %s\n",    __func__, name.c_str());

        if (arch == LLM_ARCH_DEEPSEEK) {
            LLAMA_LOG_INFO("%s: n_layer_dense_lead    = %d\n",     __func__, hparams.n_layer_dense_lead);
            LLAMA_LOG_INFO("%s: n_ff_exp              = %d\n",     __func__, hparams.n_ff_exp());
            LLAMA_LOG_INFO("%s: n_expert_shared       = %d\n",     __func__, hparams.n_expert_shared);
            LLAMA_LOG_INFO("%s: expert_weights_scale  = %.1f\n",   __func__, hparams.expert_weights_scale);
        }

        if (arch == LLM_ARCH_DEEPSEEK2 || arch == LLM_ARCH_DEEPSEEK2OCR ||
                arch == LLM_ARCH_DEEPSEEK32 || arch == LLM_ARCH_GLM_DSA ||
                arch == LLM_ARCH_DOTS3NOTE || arch == LLM_ARCH_MISTRAL4 ||
                arch == LLM_ARCH_MISTRAL_LARGE4 || arch == LLM_ARCH_HY_V4 ||
                arch == LLM_ARCH_HY_V4_FLASH) {
            LLAMA_LOG_INFO("%s: n_layer_dense_lead    = %d\n",     __func__, hparams.n_layer_dense_lead);
            LLAMA_LOG_INFO("%s: n_lora_q              = %d\n",     __func__, hparams.n_lora_q);
            LLAMA_LOG_INFO("%s: n_lora_kv             = %d\n",     __func__, hparams.n_lora_kv);
            LLAMA_LOG_INFO("%s: n_embd_head_k_mla     = %d\n",     __func__, hparams.n_embd_head_k_mla());
            LLAMA_LOG_INFO("%s: n_embd_head_v_mla     = %d\n",     __func__, hparams.n_embd_head_v_mla());
            LLAMA_LOG_INFO("%s: n_ff_exp              = %d\n",     __func__, hparams.n_ff_exp());
            LLAMA_LOG_INFO("%s: n_expert_shared       = %d\n",     __func__, hparams.n_expert_shared);
            LLAMA_LOG_INFO("%s: expert_weights_scale  = %.1f\n",   __func__, hparams.expert_weights_scale);
            LLAMA_LOG_INFO("%s: expert_weights_norm   = %d\n",     __func__, hparams.expert_weights_norm);
            LLAMA_LOG_INFO("%s: expert_gating_func    = %s\n",     __func__, llama_expert_gating_func_name((llama_expert_gating_func_type) hparams.expert_gating_func));
        }

        if (arch == LLM_ARCH_QWEN2MOE) {
            LLAMA_LOG_INFO("%s: n_ff_exp              = %d\n",     __func__, hparams.n_ff_exp());
            LLAMA_LOG_INFO("%s: n_ff_shexp            = %d\n",     __func__, hparams.n_ff_shexp);
        }

        if (arch == LLM_ARCH_MELLUM ||
                arch == LLM_ARCH_COHERE2MOE ||
                arch == LLM_ARCH_QWEN3MOE ||
                arch == LLM_ARCH_OPENAI_MOE ||
                arch == LLM_ARCH_QWEN3VLMOE ||
                arch == LLM_ARCH_RND1) {
            LLAMA_LOG_INFO("%s: n_ff_exp              = %d\n",     __func__, hparams.n_ff_exp());
        }

        if (arch == LLM_ARCH_MINICPM ||
                arch == LLM_ARCH_GRANITE ||
                arch == LLM_ARCH_GRANITE_MOE ||
                arch == LLM_ARCH_GRANITE_HYBRID ||
                arch == LLM_ARCH_GRANITE_SWITCH ||
                arch == LLM_ARCH_NEMOTRON_H_MOE) {
            LLAMA_LOG_INFO("%s: f_embedding_scale     = %f\n", __func__, hparams.f_embedding_scale);
            LLAMA_LOG_INFO("%s: f_residual_scale      = %f\n", __func__, hparams.f_residual_scale);
            LLAMA_LOG_INFO("%s: f_attention_scale     = %f\n", __func__, hparams.f_attention_scale);
            LLAMA_LOG_INFO("%s: n_ff_shexp            = %d\n", __func__, hparams.n_ff_shexp);
        }

        if (arch == LLM_ARCH_BAILINGMOE) {
            LLAMA_LOG_INFO("%s: n_layer_dense_lead    = %d\n",     __func__, hparams.n_layer_dense_lead);
            LLAMA_LOG_INFO("%s: n_ff_exp              = %d\n",     __func__, hparams.n_ff_exp());
            LLAMA_LOG_INFO("%s: n_expert_shared       = %d\n",     __func__, hparams.n_expert_shared);
            LLAMA_LOG_INFO("%s: expert_weights_scale  = %.1f\n",   __func__, hparams.expert_weights_scale);
            LLAMA_LOG_INFO("%s: expert_weights_norm   = %d\n",     __func__, hparams.expert_weights_norm);
        }

        if (arch == LLM_ARCH_BAILINGMOE2 || arch == LLM_ARCH_BAILINGMOE3) {
            LLAMA_LOG_INFO("%s: n_layer_dense_lead    = %d\n",     __func__, hparams.n_layer_dense_lead);
            LLAMA_LOG_INFO("%s: n_ff_exp              = %d\n",     __func__, hparams.n_ff_exp());
            LLAMA_LOG_INFO("%s: n_ff_shexp            = %d\n",     __func__, hparams.n_ff_shexp);
            LLAMA_LOG_INFO("%s: n_expert_shared       = %d\n",     __func__, hparams.n_expert_shared);
            LLAMA_LOG_INFO("%s: expert_weights_scale  = %.1f\n",   __func__, hparams.expert_weights_scale);
            LLAMA_LOG_INFO("%s: expert_weights_norm   = %d\n",     __func__, hparams.expert_weights_norm);
            LLAMA_LOG_INFO("%s: expert_gating_func    = %s\n",     __func__, llama_expert_gating_func_name((llama_expert_gating_func_type) hparams.expert_gating_func));
            LLAMA_LOG_INFO("%s: n_layer_nextn         = %d\n",     __func__, hparams.n_layer_nextn);
        }

        if (arch == LLM_ARCH_SMALLTHINKER || arch == LLM_ARCH_LFM2MOE) {
            LLAMA_LOG_INFO("%s: n_ff_exp              = %d\n",     __func__, hparams.n_ff_exp());
            LLAMA_LOG_INFO("%s: expert_gating_func    = %s\n",     __func__, llama_expert_gating_func_name((llama_expert_gating_func_type) hparams.expert_gating_func));
        }

        if (arch == LLM_ARCH_GROVEMOE) {
            LLAMA_LOG_INFO("%s: n_ff_exp              = %d\n",     __func__, hparams.n_ff_exp());
            LLAMA_LOG_INFO("%s: n_ff_chexp            = %d\n",     __func__, hparams.n_ff_chexp);
            LLAMA_LOG_INFO("%s: n_group_experts       = %d\n",     __func__, hparams.n_group_experts);
            LLAMA_LOG_INFO("%s: expert_group_scale    = %.2f\n",   __func__, hparams.expert_group_scale);
        }
    }

    vocab.print_info();
}

ggml_backend_dev_t llama_model::dev_layer(int il) const {
    return pimpl->dev_layer.at(il).dev;
}

ggml_backend_dev_t llama_model::dev_output() const {
    return pimpl->dev_output.dev;
}

int32_t llama_model::placement_digest(char * buf, size_t buf_size) const {
    if (buf == nullptr || buf_size < 48 || no_alloc() || tensors_by_name.empty()) {
        return -1;
    }

    uint64_t h1 = 0xcbf29ce484222325ull;
    uint64_t h2 = 0x9e3779b97f4a7c15ull;
    auto feed_bytes = [&](const void * data, size_t n) {
        const auto * p = static_cast<const uint8_t *>(data);
        for (size_t i = 0; i < n; ++i) {
            h1 ^= p[i];
            h1 *= 0x100000001b3ull;
            h2 ^= (uint64_t) p[i] + 0x9eu + (h2 >> 12);
            h2 *= 0x100000001b3ull;
        }
    };
    auto feed_u64 = [&](uint64_t v) {
        feed_bytes(&v, sizeof(v));
    };
    auto feed_str = [&](const char * s) {
        const char * p = s ? s : "";
        const size_t n = std::strlen(p);
        feed_u64((uint64_t) n);
        feed_bytes(p, n);
    };
    auto feed_dev = [&](ggml_backend_dev_t dev) {
        if (dev == nullptr) {
            feed_u64(0u);
            return;
        }
        feed_u64(1u);
        feed_u64((uint64_t) (int) ggml_backend_dev_type(dev));
        feed_str(ggml_backend_dev_name(dev));
        feed_str(ggml_backend_dev_description(dev));
    };

    feed_u64((uint64_t) (int) split_mode());
    feed_u64((uint64_t) n_gpu_layers());
    const size_t nd = n_devices();
    feed_u64((uint64_t) nd);
    const float * ts = tensor_split();
    for (size_t i = 0; i < nd; ++i) {
        const float f = (ts != nullptr && ts[i] != 0.0f) ? ts[i] : 0.0f;
        uint32_t bits = 0u;
        std::memcpy(&bits, &f, sizeof(bits));
        feed_u64((uint64_t) bits);
    }

    feed_u64((uint64_t) pimpl->dev_layer.size());
    for (const auto & ld : pimpl->dev_layer) {
        feed_dev(ld.dev);
    }
    feed_dev(pimpl->dev_output.dev);

    std::vector<std::pair<const char *, const ggml_tensor *>> sorted;
    sorted.reserve(tensors_by_name.size());
    for (const auto & kv : tensors_by_name) {
        sorted.emplace_back(kv.first.c_str(), kv.second);
    }
    std::sort(sorted.begin(), sorted.end(), [](const auto & a, const auto & b) {
        return std::strcmp(a.first, b.first) < 0;
    });

    feed_u64((uint64_t) sorted.size());
    for (const auto & kv : sorted) {
        const ggml_tensor * t = kv.second;
        if (t == nullptr || t->buffer == nullptr) {
            return -1;
        }
        ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(t->buffer);
        ggml_backend_dev_t dev = buft != nullptr ? ggml_backend_buft_get_device(buft) : nullptr;
        feed_str(kv.first);
        feed_u64((uint64_t) (int) t->type);
        feed_u64((uint64_t) (t->flags & (GGML_WEIGHT_FLAG_NANO_Q8MV | GGML_WEIGHT_FLAG_NANO_Q8MV_HEAD)));
        feed_str(buft != nullptr ? ggml_backend_buft_name(buft) : "null");
        feed_dev(dev);
    }

    const int n = std::snprintf(buf, buf_size, "%016" PRIx64 "%016" PRIx64 ":%zu:%zu",
                                h1, h2, pimpl->dev_layer.size(), sorted.size());
    if (n <= 0 || (size_t) n >= buf_size) {
        return -1;
    }
    return (int32_t) n;
}

template<typename F>
static bool buft_supported(ggml_backend_buffer_type_t buft, ggml_backend_dev_t dev, F & fn) {
    ggml_init_params params = {
        /*.mem_size   =*/ ggml_tensor_overhead()*8,
        /*.mem_buffer =*/ NULL,
        /*.no_alloc   =*/ true,
    };

    ggml_context_ptr ctx { ggml_init(params) };
    if (!ctx) {
        throw std::runtime_error(format("failed to create ggml context"));
    }

    ggml_backend_buffer_ptr buf { ggml_backend_buft_alloc_buffer(buft, 0) };
    ggml_tensor * op_tensor = fn(ctx.get());
    for (int i = 0; i < GGML_MAX_SRC; i++) {
        if (op_tensor->src[i] != nullptr) {
            assert(op_tensor->src[i]->buffer == nullptr);
            op_tensor->src[i]->buffer = buf.get();
        }
    }

    bool op_supported = ggml_backend_dev_supports_op(dev, op_tensor);

    return op_supported;
}

template<typename F>
static ggml_backend_buffer_type_t select_buft(const buft_list_t & buft_list, const F & fn) {
    for (const auto & cur : buft_list) {
        ggml_backend_dev_t cur_dev = cur.first;
        ggml_backend_buffer_type_t cur_buft = cur.second;
        if (buft_supported(cur_buft, cur_dev, fn)) {
            return cur_buft;
        }
    }

    throw std::runtime_error(format("no suitable buffer type found"));
}

ggml_backend_buffer_type_t llama_model::select_buft(int il) const {
    return ::select_buft(
            *pimpl->dev_layer.at(il).buft_list,
            [&](ggml_context * ctx) {
                ggml_tensor * cur = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, hparams.n_embd);
                ggml_tensor * layer_dir = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, hparams.n_embd);
                return ggml_add(ctx, cur, layer_dir);
            });
}

bool llama_model::has_tensor_overrides() const {
    return pimpl->has_tensor_overrides;
}

const ggml_tensor * llama_model::get_tensor(const char * name) const {
    auto it = std::find_if(tensors_by_name.begin(), tensors_by_name.end(),
            [name](const std::pair<std::string, ggml_tensor *> & it) {
                return it.first == name;
            });
    if (it == tensors_by_name.end()) {
        return nullptr;
    }

    return it->second;
}

llama_rope_params llama_model::get_rope_params(const llama_cparams & cparams, int il) const {
    llama_rope_params res;

    res.n_rot       = hparams.has_rope(il) ? hparams.n_rot(il) : 0;
    res.n_offs      = hparams.n_lora_kv > 0 ? hparams.n_embd_head_k(il) - hparams.n_rot(il) : 0;
    res.type        = hparams.rope_type;
    res.n_ctx_orig  = cparams.n_ctx_orig_yarn;
    res.freq_base   = get_rope_freq_base (cparams, il);
    res.freq_scale  = get_rope_freq_scale(cparams, il);
    res.ext_factor  = cparams.yarn_ext_factor;
    res.attn_factor = cparams.yarn_attn_factor;
    res.beta_fast   = cparams.yarn_beta_fast;
    res.beta_slow   = cparams.yarn_beta_slow;
    res.factors     = get_rope_factors(cparams, il);

    return res;
}

llama_rope_params llama_model::get_rope_params_indexer(const llama_cparams & cparams, int il) const {
    llama_rope_params res = get_rope_params(cparams, il);

    res.n_offs     = 0;
    res.type       = LLAMA_ROPE_TYPE_NEOX;
    res.freq_base  = cparams.rope_freq_base;
    res.freq_scale = cparams.rope_freq_scale;
    res.factors    = nullptr;

    return res;
}

float llama_model::get_yarn_attn_factor(const llama_cparams & cparams) const {
    auto get_mscale = [](float scale, float mscale) {
        return scale <= 1.0f ? 1.0f : (0.1f * mscale * logf(scale) + 1.0f);
    };

    if (cparams.yarn_ext_factor == 0.0f) {
        return cparams.yarn_attn_factor;
    }

    const float factor = 1.0f / cparams.rope_freq_scale;

    float yarn;
    if (hparams.rope_yarn_log_mul != 0.0f) {
        // ref: https://github.com/huggingface/transformers/blob/6d00f6b0a5679c36510f203e4226e36f517c3032/src/transformers/modeling_rope_utils.py#L336-L348
        // note: we assume mscale == 1.0f
        // TODO: start reading the actual value of mscale and handle the case where it is not 1.0f
        const float mscale          = 1.0f;
        const float mscale_all_dims = hparams.rope_yarn_log_mul;

        yarn = get_mscale(factor, mscale) / get_mscale(factor, mscale_all_dims);

        LLAMA_LOG_WARN("%s: setting new yarn_attn_factor = %.4f (mscale == %.1f, mscale_all_dim = %.1f)\n",
                __func__, yarn, mscale, mscale_all_dims);
    } else {
        yarn = get_mscale(factor, 1.0f);
    }

    return yarn;
}

float llama_model::get_rope_freq_base (const llama_cparams & cparams, int il) const {
    return hparams.is_swa(il) ? hparams.rope_freq_base_train_swa : cparams.rope_freq_base;
}

float llama_model::get_rope_freq_scale(const llama_cparams & cparams, int il) const {
    return hparams.is_swa(il) ? hparams.rope_freq_scale_train_swa : cparams.rope_freq_scale;
}

ggml_tensor * llama_model::get_rope_factors(const llama_cparams & cparams, int il) const {
    const uint32_t n_ctx_seq = cparams.n_ctx_seq;

    // choose long/short freq factors based on the context size
    if (layers[il].rope_freqs != nullptr) {
        return layers[il].rope_freqs;
    }

    if (n_ctx_seq > hparams.n_ctx_orig_yarn) {
        return layers[il].rope_long;
    }

    return layers[il].rope_short;
}

llama_memory_i * llama_model::create_memory(const llama_memory_params & params, const llama_cparams & cparams) const {
    const llm_arch arch = graph_family(); // the memory type follows the graph builder
    llama_memory_i * res;

    // KVROT: caches built here for a drafter context skip the KV rotation default (llama-kv-cache.h)
    const llama_kv_rot_drafter_scope kvrot_drafter_scope(params.ctx_type == LLAMA_CONTEXT_TYPE_MTP ||
            arch == LLM_ARCH_DFLASH || arch == LLM_ARCH_EAGLE3);
    // DRAFTLSA: no LSA state on a drafter's caches (MTP contexts keep their own rule)
    const llama_kv_lsa_off_scope lsa_off_scope(cparams.no_lsa);

    // the non-causal LFM2 and LFM3 decision graphs read the whole prompt in one batch, nothing is kept
    if (arch == LLM_ARCH_LFM2 && !hparams.causal_attn && hparams.n_layer_decision > 0) {
        return nullptr;
    }
    if (arch == LLM_ARCH_LFM3 && !hparams.causal_attn) {
        return nullptr;
    }

    switch (arch) {
        // Models that need specific instantiation should be handled in the
        // switch statement
        case LLM_ARCH_BERT:
        case LLM_ARCH_JINA_BERT_V2:
        case LLM_ARCH_JINA_BERT_V3:
        case LLM_ARCH_NOMIC_BERT:
        case LLM_ARCH_NOMIC_BERT_MOE:
        case LLM_ARCH_NEO_BERT:
        case LLM_ARCH_EUROBERT:
        case LLM_ARCH_WAVTOKENIZER_DEC:
        case LLM_ARCH_MODERN_BERT:
        case LLM_ARCH_GEMMA_EMBEDDING:
        case LLM_ARCH_GEMMA_EMBEDDING2:
        case LLM_ARCH_DREAM:
        case LLM_ARCH_LLADA:
        case LLM_ARCH_LLADA_MOE:
        case LLM_ARCH_RND1:
        case LLM_ARCH_CLEF:
        case LLM_ARCH_CLEF_OMNI:
        case LLM_ARCH_KOKORO:
        case LLM_ARCH_TINY_VOCA:
            {
                res = nullptr;
            } break;
        case LLM_ARCH_MINIMAX_M3:
            {
                // sparse (MSA) layers carry an indexer key cache, but leading dense layers do not
                // [UPSYNC] RC filter: matches this fork's minimax-m3 graph (upstream's is_indexer_full filter pairs with their graph)
                llama_kv_cache::layer_filter_cb filter_idx =
                    [&](int32_t il) { return (uint32_t) il >= hparams.n_layer_dense_lead; };

                res = new llama_kv_cache_msa(
                        *this,
                        params.no_alloc,
                        params.type_k,
                        params.type_v,
                        !cparams.flash_attn,
                        cparams.offload_kqv,
                        cparams.kv_unified,
                        cparams.n_ctx_seq,
                        cparams.n_seq_max,
                        hparams.n_swa,
                        hparams.swa_type,
                        nullptr,
                        filter_idx,
                        nullptr);
            } break;
        case LLM_ARCH_GLM_DSA:
        case LLM_ARCH_DEEPSEEK32:
            {
                if (params.ctx_type == LLAMA_CONTEXT_TYPE_MTP && hparams.n_layer_nextn > 0) {
                    // The NextN/MTP draft head runs dense MLA (no DSA indexer), so the
                    // MTP context uses a plain attention KV cache holding only the
                    // nextn layer(s) - same pattern as the hybrid Qwen3.5 MTP context.
                    llama_kv_cache::layer_filter_cb filter =
                        [&](uint32_t il) { return il >= hparams.n_layer(); };

                    res = new llama_kv_cache(
                            *this,
                            params.no_alloc,
                            hparams,
                            params.type_k,
                            params.type_v,
                            !cparams.flash_attn,
                            cparams.offload_kqv,
                            cparams.kv_unified,
                            cparams.n_ctx_seq,
                            cparams.n_seq_max,
                            hparams.n_swa,
                            hparams.swa_type,
                            nullptr,
                            filter,
                            nullptr,
                            nullptr,
                            "",
                            0, nullptr, 0, // no block KV streaming (as on the v0.4 side)
                            params.sj_kvarn);
                } else {
                    // Main context: DSA cache for the trunk layers only - the nextn
                    // layer(s) are never attended by the trunk graph.
                    llama_kv_cache::layer_filter_cb filter_mla = nullptr;
                    if (hparams.n_layer_nextn > 0) {
                        filter_mla = [&](uint32_t il) { return il < hparams.n_layer(); };
                    }
                    llama_kv_cache::layer_filter_cb filter_lid = [&](uint32_t il) { return il < hparams.n_layer() && (arch != LLM_ARCH_GLM_DSA || hparams.is_indexer_full(il)); };

                    res = new llama_kv_cache_dsa(
                            *this,
                            params.no_alloc,
                            params.type_k,
                            params.type_v,
                            !cparams.flash_attn,
                            cparams.offload_kqv,
                            cparams.kv_unified,
                            cparams.n_ctx_seq,
                            cparams.n_seq_max,
                            hparams.n_swa,
                            hparams.swa_type,
                            filter_mla,
                            filter_lid,
                            nullptr);
                }
            } break;
        case LLM_ARCH_MISTRAL_LARGE4:
            {
                // only "full" layers own an indexer, so the shared layers need no indexer cache
                llama_kv_cache::layer_filter_cb filter_lid = [&](uint32_t il) { return hparams.is_indexer_full(il); };

                // layers without own KV read the MLA cache of their source layer
                llama_kv_cache::layer_reuse_cb reuse = [&](int32_t il) -> int32_t {
                    return hparams.has_kv(il) ? -1 : (int32_t) hparams.kv_source(il);
                };

                res = new llama_kv_cache_dsa(
                        *this,
                        params.no_alloc,
                        params.type_k,
                        params.type_v,
                        !cparams.flash_attn,
                        cparams.offload_kqv,
                        cparams.kv_unified,
                        cparams.n_ctx_seq,
                        cparams.n_seq_max,
                        hparams.n_swa,
                        hparams.swa_type,
                        nullptr,
                        filter_lid,
                        reuse);
            } break;
        case LLM_ARCH_GLM5_NEXT:
            {
                // KDA layers are recurrent, the DSA layers use a K-only MLA cache plus an indexer cache.
                // tThe Nextn block is never attended by the trunk graph
                llama_memory_hybrid_idx::layer_filter_cb filter_attn = [&](uint32_t il) {
                    return il < hparams.n_layer() && !hparams.is_recr(il);
                };
                llama_memory_hybrid_idx::layer_filter_cb filter_idx = [&](uint32_t il) {
                    return il < hparams.n_layer() && !hparams.is_recr(il) && hparams.is_indexer_full(il);
                };
                llama_memory_hybrid_idx::layer_filter_cb filter_recr = [&](uint32_t il) {
                    return il < hparams.n_layer() && hparams.is_recr(il);
                };

                // the draft head is a single DSA layer
                if (params.ctx_type == LLAMA_CONTEXT_TYPE_MTP) {
                    if (hparams.n_layer_nextn == 0) {
                        throw std::runtime_error("GLM5-Next MTP requires the NextN block, convert without --no-mtp");
                    }
                    filter_attn = [&](uint32_t il) { return il >= hparams.n_layer(); };
                    filter_idx  = [&](uint32_t il) { return il >= hparams.n_layer(); };
                    filter_recr = [&](uint32_t)    { return false; };
                }

                res = new llama_memory_hybrid_idx(
                    /* model             */ *this,
                    /* no_alloc          */ params.no_alloc,
                    /* attn_type_k       */ params.type_k,
                    /* attn_type_v       */ params.type_v,
                    /* attn_v_trans      */ !cparams.flash_attn,
                    /* attn_kv_size      */ cparams.n_ctx_seq,
                    /* attn_n_swa        */ hparams.n_swa,
                    /* attn_swa_type     */ hparams.swa_type,
                    /* recurrent_type_r  */ GGML_TYPE_F32,
                    /* recurrent_type_s  */ GGML_TYPE_F32,
                    /* recurrent_rs_size */ std::max((uint32_t) 1, cparams.n_seq_max),
                    /* n_seq_max         */ cparams.n_seq_max,
                    /* n_rs_seq          */ cparams.n_rs_seq,
                    /* gdn_replay_req    */ cparams.gdn_replay,
                    /* offload           */ cparams.offload_kqv,
                    /* unified           */ cparams.kv_unified,
                    /* filter_attn       */ std::move(filter_attn),
                    /* filter_recr       */ std::move(filter_recr),
                    /* filter_idx        */ std::move(filter_idx));
            } break;
        case LLM_ARCH_MOSHI:
            {
                // every layer attends to the same sliding window: one cache that masks it, the cells past the window are reused
                res = new llama_kv_cache(
                        *this,
                        params.no_alloc,
                        hparams,
                        params.type_k,
                        params.type_v,
                        !cparams.flash_attn,
                        cparams.offload_kqv,
                        cparams.kv_unified,
                        cparams.n_ctx_seq,
                        cparams.n_seq_max,
                        hparams.n_swa,
                        LLAMA_SWA_TYPE_STANDARD,
                        nullptr,
                        nullptr,
                        nullptr,
                        nullptr);
            } break;
        case LLM_ARCH_HY_V4:
            {
                if (hparams.indexer_top_k == 0) {
                    // full-attention checkpoint: no indexer, so no indexer key cache
                    res = new llama_kv_cache(
                            *this,
                            params.no_alloc,
                            hparams,
                            params.type_k,
                            params.type_v,
                            !cparams.flash_attn,
                            cparams.offload_kqv,
                            cparams.kv_unified,
                            cparams.n_ctx_seq,
                            cparams.n_seq_max,
                            hparams.n_swa,
                            hparams.swa_type,
                            nullptr,
                            nullptr,
                            nullptr,
                            nullptr,
                            "",
                            0, nullptr, 0, // no block KV streaming (as on the v0.4 side)
                            params.sj_kvarn);
                } else {
                    // only "full" layers own an indexer, so the shared layers need no indexer cache
                    llama_kv_cache::layer_filter_cb filter_lid = [&](uint32_t il) { return hparams.is_indexer_full(il); };

                    res = new llama_kv_cache_dsa(
                            *this,
                            params.no_alloc,
                            params.type_k,
                            params.type_v,
                            !cparams.flash_attn,
                            cparams.offload_kqv,
                            cparams.kv_unified,
                            cparams.n_ctx_seq,
                            cparams.n_seq_max,
                            hparams.n_swa,
                            hparams.swa_type,
                            nullptr,
                            filter_lid,
                            nullptr);
                }
            } break;
        case LLM_ARCH_DOTS3NOTE:
        case LLM_ARCH_HY_V4_FLASH:
            {
                GGML_ASSERT(hparams.swa_type != LLAMA_SWA_TYPE_NONE);

                if (params.ctx_type == LLAMA_CONTEXT_TYPE_MTP && hparams.n_layer_nextn > 0) {
                    // MTP draft context: plain attention KV cache holding only the nextn layer
                    llama_kv_cache::layer_filter_cb filter =
                        [&](uint32_t il) { return il >= hparams.n_layer(); };

                    res = new llama_kv_cache(
                            *this,
                            params.no_alloc,
                            hparams,
                            params.type_k,
                            params.type_v,
                            !cparams.flash_attn,
                            cparams.offload_kqv,
                            cparams.kv_unified,
                            cparams.n_ctx_seq,
                            cparams.n_seq_max,
                            hparams.n_swa,
                            hparams.swa_type,
                            nullptr,
                            filter,
                            nullptr,
                            nullptr,
                            "",
                            0, nullptr, 0, // no block KV streaming (as on the v0.4 side)
                            params.sj_kvarn);
                } else {
                    // main context: DSA cache for the trunk full-attention layers plus a window-sized SWA cache
                    llama_kv_cache::layer_filter_cb filter_mla = nullptr;
                    if (hparams.n_layer_nextn > 0) {
                        filter_mla = [&](uint32_t il) { return il < hparams.n_layer(); };
                    }
                    llama_kv_cache::layer_filter_cb filter_lid = [&](uint32_t il) { return il < hparams.n_layer() && hparams.is_indexer_full(il); };

                    res = new llama_kv_cache_dsa_iswa(
                            *this,
                            params.no_alloc,
                            params.type_k,
                            params.type_v,
                            !cparams.flash_attn,
                            cparams.offload_kqv,
                            params.swa_full,
                            cparams.kv_unified,
                            cparams.n_ctx_seq,
                            cparams.n_seq_max,
                            cparams.n_ubatch,
                            filter_mla,
                            filter_lid,
                            nullptr);
                }
            } break;
        case LLM_ARCH_DEEPSEEK41:
        case LLM_ARCH_DEEPSEEK4:
            {

                GGML_ASSERT(hparams.swa_type != LLAMA_SWA_TYPE_NONE);

                if (params.ctx_type == LLAMA_CONTEXT_TYPE_MTP) {
                    const llama_memory_i::layer_filter_cb filter_mtp = [&](int32_t il) {
                        return il >= (int32_t) hparams.n_layer();
                    };

                    res = new llama_kv_cache_iswa(
                            *this,
                            params.no_alloc,
                            params.type_k,
                            params.type_v,
                            !cparams.flash_attn,
                            cparams.offload_kqv,
                            params.swa_full,
                            cparams.kv_unified,
                            cparams.n_ctx_seq,
                            cparams.n_seq_max,
                            cparams.n_ubatch,
                            nullptr,
                            filter_mtp,
                            nullptr,
                            nullptr);
                } else {
                    res = new llama_kv_cache_dsv4(
                            *this,
                            params.no_alloc,
                            params.type_k,
                            params.type_v,
                            !cparams.flash_attn,
                            cparams.offload_kqv,
                            params.swa_full,
                            cparams.kv_unified,
                            cparams.n_ctx_seq,
                            cparams.n_seq_max,
                            cparams.n_ubatch,
                            cparams.n_rs_seq,
                            nullptr,
                            nullptr,
                            params.kv_stream_stage_bytes,
                            params.kv_stream_phase_arena,
                            params.kv_stream_maximum_pool_bytes);
                }
            } break;
        case LLM_ARCH_DFLASH:
            {
                // DSV4 and ML4 DSpark stages store a single MLA-style K per position (window = the draft ring)
                if (hparams.dsv4_hc_mult > 0 || hparams.n_lora_kv > 0) {
                    GGML_ASSERT(hparams.swa_type != LLAMA_SWA_TYPE_NONE);

                    res = new llama_kv_cache_iswa(
                            *this,
                            params.no_alloc,
                            params.type_k,
                            params.type_v,
                            !cparams.flash_attn,
                            cparams.offload_kqv,
                            params.swa_full,
                            cparams.kv_unified,
                            cparams.n_ctx_seq,
                            cparams.n_seq_max,
                            cparams.n_ubatch,
                            nullptr,
                            nullptr,
                            nullptr,
                            nullptr);
                    break;
                }
            }
            [[fallthrough]];

        // Models that need standard caching should rely on recurrent/hybrid
        // checks
        default:
            {
                // Dense MTP heads use a plain attention KV cache instead of the hybrid wrapper.
                const bool mtp_on_hybrid_qwen =
                    params.ctx_type == LLAMA_CONTEXT_TYPE_MTP &&
                    (arch == LLM_ARCH_QWEN3NEXT || arch == LLM_ARCH_QWEN35 || arch == LLM_ARCH_QWEN35MOE ||
                     arch == LLM_ARCH_BAILINGMOE3);
                // qwen4exp is not in this list: its MTP graph (graph_mtp) reads a hybrid memory, built below with
                // filters that keep only the MTP block's attention and indexer (a plain KV cache crashes in build_inp_mem_hybrid)

                const bool mtp_on_hybrid_nemotron =
                    params.ctx_type == LLAMA_CONTEXT_TYPE_MTP && arch == LLM_ARCH_NEMOTRON_H_MOE;

                if (llm_arch_is_recurrent(arch)) {
                    res = new llama_memory_recurrent(
                            *this,
                            params.no_alloc,
                            GGML_TYPE_F32,
                            GGML_TYPE_F32,
                            cparams.offload_kqv,
                            std::max((uint32_t) 1, cparams.n_seq_max),
                            cparams.n_seq_max,
                            cparams.n_rs_seq,
                            cparams.gdn_replay,
                            nullptr);
                } else if (llm_arch_is_hybrid(arch) && !mtp_on_hybrid_qwen && !mtp_on_hybrid_nemotron) {
                    // --cache-type-s: a bf16/f16/q8_0 recurrent state is stored by the gated delta-net writers
                    // (llm_build_delta_net_base::build_recurrent_attn, kimi-linear's state cpy), which
                    // convert on store, and read back as F32 through build_rs's get_rows. The other
                    // recurrent ops (ssm_scan, rwkv_wkv*, lightning attention) keep an F32 state.
                    ggml_type recr_type_s = GGML_TYPE_F32;
                    if (params.type_s != GGML_TYPE_F32) {
                        switch (arch) {
                            case LLM_ARCH_QWEN3NEXT:
                            case LLM_ARCH_QWEN35:
                            case LLM_ARCH_QWEN35MOE:
                            case LLM_ARCH_QWEN4EXP:
                            case LLM_ARCH_BAILINGMOE3:
                            case LLM_ARCH_KIMI_LINEAR:
                            case LLM_ARCH_KIMI_K3:
                                recr_type_s = params.type_s;
                                break;
                            default:
                                LLAMA_LOG_WARN("%s: recurrent state type %s is not supported for %s, using f32\n",
                                        __func__, ggml_type_name(params.type_s), llm_arch_name(arch));
                                break;
                        }
                    }

                    // The main difference between hybrid architectures is the
                    // layer filters, so pick the right one here
                    llama_memory_hybrid::layer_filter_cb filter_attn = nullptr;
                    llama_memory_hybrid::layer_filter_cb filter_recr = nullptr;
                    // only the sparse-attention architectures use llama_memory_hybrid_idx
                    // a null filter_idx means the GGUF has no indexer tensors
                    llama_memory_hybrid::layer_filter_cb filter_idx  = nullptr;
                    const bool needs_mem_idx = (arch == LLM_ARCH_QWEN4EXP || arch == LLM_ARCH_KIMI_K31 || arch == LLM_ARCH_NEMOCHONK);
                    if (arch == LLM_ARCH_KIMI_K31) {
                        // DSA layers keep a K-only MLA cache plus a per-token indexer key cache,
                        // the KDA layers stay recurrent
                        filter_attn = [&](uint32_t il) {
                            return il < hparams.n_layer() && !hparams.is_recr(il);
                        };
                        filter_recr = [&](uint32_t il) {
                            return il < hparams.n_layer() && hparams.is_recr(il);
                        };
                        filter_idx = [&](uint32_t il) {
                            return il < hparams.n_layer() && !hparams.is_recr(il) && hparams.is_indexer_full(il);
                        };
                    } else if (arch == LLM_ARCH_FALCON_H1 || arch == LLM_ARCH_INKLING2 || arch == LLM_ARCH_INKLING2_LOOP || arch == LLM_ARCH_ZAYA1) {
                        filter_attn = [&](uint32_t) { return true; };
                        filter_recr = [&](uint32_t) { return true; };
                    } else if (arch == LLM_ARCH_NEMOTRON_H || arch == LLM_ARCH_NEMOTRON_H_MOE) {
                        filter_attn = [&](uint32_t il) {
                            return !hparams.is_recr(il) && hparams.n_ff(il) == 0;
                        };
                        filter_recr = [&](uint32_t il) {
                            return hparams.is_recr(il) && hparams.n_ff(il) == 0;
                        };
                    } else if (arch == LLM_ARCH_QWEN3NEXT || arch == LLM_ARCH_QWEN35 || arch == LLM_ARCH_QWEN35MOE || arch == LLM_ARCH_CLOVER_MOE || arch == LLM_ARCH_QWEN4EXP || arch == LLM_ARCH_MINIMAX_01 ||
                               arch == LLM_ARCH_ZONOS3 || arch == LLM_ARCH_NEMOCHONK) {
                        filter_attn = [&](uint32_t il) {
                            return il < hparams.n_layer() && !hparams.is_recr(il) && hparams.mixer_kind(il) != llama_hparams::MIX_REMOVED;
                        };
                        filter_recr = [&](uint32_t il) {
                            return il < hparams.n_layer() && hparams.is_recr(il) && hparams.mixer_kind(il) != llama_hparams::MIX_REMOVED;
                        };

                        if (arch == LLM_ARCH_NEMOCHONK && hparams.indexer_head_size > 0) {
                            // every sparse-attention layer has its own indexer and its own cache row per token
                            filter_idx = filter_attn;
                        }

                        // the NemoChonk MTP draft context holds the MTP block alone: sparse attention with its own indexer
                        if (arch == LLM_ARCH_NEMOCHONK && params.ctx_type == LLAMA_CONTEXT_TYPE_MTP) {
                            filter_attn = [&](uint32_t il) { return il >= hparams.n_layer(); };
                            filter_recr = [&](uint32_t)    { return false; };
                            filter_idx  = hparams.indexer_head_size > 0 ? llama_memory_hybrid::layer_filter_cb(filter_attn) : nullptr;
                        }

                        if (arch == LLM_ARCH_QWEN4EXP && hparams.indexer_head_size > 0) {
                            bool trunk_has_qsa = false;
                            for (uint32_t il = 0; il < hparams.n_layer(); ++il) {
                                if (!hparams.is_recr(il) && hparams.dsv4_compress_ratios[il] > 0) {
                                    trunk_has_qsa = true;
                                    break;
                                }
                            }
                            if (trunk_has_qsa) {
                                // QSA runs on the dense-attention layers with nonzero compress ratio
                                filter_idx = [&](uint32_t il) {
                                    return il < hparams.n_layer() && !hparams.is_recr(il) && hparams.dsv4_compress_ratios[il] > 0;
                                };
                            }
                        }

                        // the MTP draft context holds the MTP block alone: its attention and optional indexer, no recurrent layer
                        if (arch == LLM_ARCH_QWEN4EXP && params.ctx_type == LLAMA_CONTEXT_TYPE_MTP) {
                            filter_attn = [&](uint32_t il) { return il >= hparams.n_layer(); };
                            filter_recr = [&](uint32_t)    { return false; };
                            bool mtp_has_qsa = false;
                            if (hparams.indexer_head_size > 0) {
                                for (uint32_t il = hparams.n_layer(); il < hparams.n_layer_all; ++il) {
                                    if (!hparams.is_recr(il) && hparams.dsv4_compress_ratios[il] > 0) {
                                        mtp_has_qsa = true;
                                        break;
                                    }
                                }
                            }
                            if (mtp_has_qsa) {
                                filter_idx = [&](uint32_t il) { return il >= hparams.n_layer() && hparams.dsv4_compress_ratios[il] > 0; };
                            } else {
                                filter_idx = nullptr;
                            }
                        }
                    }

                    if (hparams.swa_type != LLAMA_SWA_TYPE_NONE) {
                        // Use hybrid-iswa for hybrid models with SWA
                        res = new llama_memory_hybrid_iswa(
                            /* model             */ *this,
                            /* no_alloc          */ params.no_alloc,
                            /* attn_type_k       */ params.type_k,
                            /* attn_type_v       */ params.type_v,
                            /* attn_v_trans      */ !cparams.flash_attn,
                            /* attn_swa_full     */ params.swa_full,
                            /* attn_kv_size      */ cparams.n_ctx_seq,
                            /* attn_n_ubatch     */ cparams.n_ubatch,
                            /* recurrent_type_r  */ GGML_TYPE_F32,
                            /* recurrent_type_s  */ recr_type_s,
                            /* recurrent_rs_size */ std::max((uint32_t) 1, cparams.n_seq_max),
                            /* n_seq_max         */ cparams.n_seq_max,
                            /* n_rs_seq          */ cparams.n_rs_seq,
                            /* gdn_replay_req    */ cparams.gdn_replay,
                            /* offload           */ cparams.offload_kqv,
                            /* unified           */ cparams.kv_unified,
                            /* filter_attn       */ std::move(filter_attn),
                            /* filter_recr       */ std::move(filter_recr),
                            /* kv_stream_stage_bytes */ params.kv_stream_stage_bytes,
                            /* kv_stream_phase_arena */ params.kv_stream_phase_arena,
                            /* kv_stream_maximum_pool_bytes */ params.kv_stream_maximum_pool_bytes,
                            /* sj_kvarn (INKKV)  */ (arch == LLM_ARCH_INKLING2 || arch == LLM_ARCH_INKLING2_LOOP) ?
                                                    params.sj_kvarn : llama_sj_kvarn_config());
                    } else if (needs_mem_idx) {
                        // fork (Q4ARCH-G4): wire --spec-draft-window into llama_memory_hybrid_idx so qwen4exp MTP
                        // gets a fixed-size sliding-window + sink ring for both attention and QSA indexer caches.
                        // When draft_attn_window >= n_ctx_seq (e.g. default 256K window at -c 131072), no token is
                        // ever evicted; keeping n_swa=0 preserves full attention while allowing compact indexer pools
                        // and KV-tail loans (LLAMA_Q4_MTP_UB=0 restores prior tagging).
                        const char * q4_mtp_ub_env = std::getenv("LLAMA_Q4_MTP_UB");
                        const bool q4_mtp_ub_on = !(q4_mtp_ub_env && std::strcmp(q4_mtp_ub_env, "0") == 0);
                        const bool draft_window =
                            (arch == LLM_ARCH_QWEN4EXP || arch == LLM_ARCH_NEMOCHONK) &&
                            params.ctx_type == LLAMA_CONTEXT_TYPE_MTP &&
                            cparams.draft_attn_window > 0 &&
                            (!q4_mtp_ub_on || cparams.draft_attn_window < cparams.n_ctx_seq);

                        uint32_t       kv_size_cur  = cparams.n_ctx_seq;
                        uint32_t       n_swa_cur    = hparams.n_swa;
                        llama_swa_type swa_type_cur = hparams.swa_type;

                        if (draft_window) {
                            // a SJ-KVaRN cache addresses its rows by position, which a recycled ring breaks
                            GGML_ASSERT(!params.sj_kvarn.enabled() && "the MTP draft attention window needs a plain KV cache");

                            const uint64_t n_seq_ring = cparams.kv_unified ? cparams.n_seq_max : 1;
                            const uint64_t ring = GGML_PAD(
                                    (std::min<uint64_t>(cparams.draft_attn_window, cparams.n_ctx_seq) + cparams.draft_attn_sink)*n_seq_ring +
                                    cparams.n_ubatch, 256);

                            kv_size_cur  = (uint32_t) std::min<uint64_t>(cparams.n_ctx_seq, ring);
                            n_swa_cur    = cparams.draft_attn_window;
                            swa_type_cur = LLAMA_SWA_TYPE_STANDARD;

                            LLAMA_LOG_INFO("%s: MTP draft attention window (hybrid-idx): n_swa = %u, sink = %u, kv_size = %u (ctx %u)\n",
                                    __func__, n_swa_cur, cparams.draft_attn_sink, kv_size_cur, cparams.n_ctx_seq);
                        }

                        // sparse attention over a per-token indexer cache, in its own memory type
                        auto * mem = new llama_memory_hybrid_idx(
                            /* model             */ *this,
                            /* no_alloc          */ params.no_alloc,
                            /* attn_type_k       */ params.type_k,
                            /* attn_type_v       */ params.type_v,
                            /* attn_v_trans      */ !cparams.flash_attn,
                            /* attn_kv_size      */ kv_size_cur,
                            /* attn_n_swa        */ n_swa_cur,
                            /* attn_swa_type     */ swa_type_cur,
                            /* recurrent_type_k  */ GGML_TYPE_F32,
                            /* recurrent_type_v  */ recr_type_s,
                            /* recurrent_kv_size */ std::max((uint32_t) 1, cparams.n_seq_max),
                            /* n_seq_max         */ cparams.n_seq_max,
                            /* n_rs_seq          */ cparams.n_rs_seq,
                            /* gdn_replay_req    */ cparams.gdn_replay,
                            /* offload           */ cparams.offload_kqv,
                            /* unified           */ cparams.kv_unified,
                            /* filter_attn       */ std::move(filter_attn),
                            /* filter_recr       */ std::move(filter_recr),
                            /* filter_idx        */ std::move(filter_idx),
                            /* sj_kvarn          */ params.sj_kvarn,
                            /* idx_ring_win      */ std::max(cparams.n_ubatch, cparams.n_batch),
                            /* dev_override      */ params.dev_override);

                        if (draft_window) {
                            mem->set_swa_sink(cparams.draft_attn_sink);
                        }

                        res = mem;
                    } else {
                        res = new llama_memory_hybrid(
                            /* model             */ *this,
                            /* no_alloc          */ params.no_alloc,
                            /* attn_type_k       */ params.type_k,
                            /* attn_type_v       */ params.type_v,
                            /* attn_v_trans      */ !cparams.flash_attn,
                            /* attn_kv_size      */ cparams.n_ctx_seq,
                            /* attn_n_swa        */ hparams.n_swa,
                            /* attn_swa_type     */ hparams.swa_type,
                            /* recurrent_type_k  */ GGML_TYPE_F32,
                            /* recurrent_type_v  */ recr_type_s,
                            /* recurrent_kv_size */ std::max((uint32_t) 1, cparams.n_seq_max),
                            /* n_seq_max         */ cparams.n_seq_max,
                            /* n_rs_seq          */ cparams.n_rs_seq,
                            /* gdn_replay_req    */ cparams.gdn_replay,
                            /* offload           */ cparams.offload_kqv,
                            /* unified           */ cparams.kv_unified,
                            /* filter_attn       */ std::move(filter_attn),
                            /* filter_recr       */ std::move(filter_recr),
                            /* kv stream stage   */ params.kv_stream_stage_bytes,
                            /* kv stream arena   */ params.kv_stream_phase_arena,
                            /* kv stream maximum */ params.kv_stream_maximum_pool_bytes,
                            /* sj_kvarn          */ params.sj_kvarn,
                            /* dev_override      */ params.dev_override);
                    }
                } else {
                    llama_kv_cache::layer_filter_cb filter = nullptr;
                    llama_memory_i::layer_reuse_cb reuse = nullptr;
                    llama_kv_cache::layer_share_cb share = nullptr;

                    if (arch == LLM_ARCH_GEMMA3N || arch == LLM_ARCH_GEMMA4) {
                        reuse = [&](int32_t il) -> int32_t {
                            return hparams.has_kv(il) ? -1 : (int32_t) hparams.kv_source(il);
                        };
                    }

                    if (mtp_on_hybrid_qwen || mtp_on_hybrid_nemotron) {
                        filter = [&](uint32_t il) { return il >= hparams.n_layer(); };
                    }

                    // don't filter when n_layer_nextn is repurposed for a router layer the trunk attends
                    // or when a model is entirely n_layer_nextn layers and has no trunk
                    if (hparams.n_layer_nextn > 0 && hparams.n_layer() > 0 && hparams.router_layer < 0) {
                        if (params.ctx_type == LLAMA_CONTEXT_TYPE_MTP) {
                            filter = [&](uint32_t il) { return il >= hparams.n_layer(); };
                        } else {
                            filter = [&](uint32_t il) { return il <  hparams.n_layer(); };
                        }
                    }

                    const int32_t cal_kv_il = llama_cal_single_kv_layer_current();
                    if (cal_kv_il >= 0 && (uint32_t) cal_kv_il < hparams.n_layer()) {
                        auto prev_reuse = reuse;
                        reuse = [prev_reuse, cal_kv_il](int32_t il) -> int32_t {
                            if (il == cal_kv_il) {
                                return -1;
                            }
                            return prev_reuse ? prev_reuse(il) : cal_kv_il;
                        };
                    }

                    if (hparams.swa_type != LLAMA_SWA_TYPE_NONE) {
                        GGML_ASSERT(hparams.is_swa_any());

                        if (arch == LLM_ARCH_GEMMA4_ASSISTANT) {
                            llama_memory_t mem_other = llama_get_memory(cparams.ctx_other);

                            share = [&](int32_t il) {
                                const llama_model * model_other = llama_get_model(cparams.ctx_other);

                                if (hparams.is_swa(il)) {
                                    return llama_model_n_layer(model_other) - 2;
                                }

                                return llama_model_n_layer(model_other) - 1;
                            };

                            res = new llama_kv_cache_iswa(
                                    *this,
                                    params.no_alloc,
                                    params.type_k,
                                    params.type_v,
                                    !cparams.flash_attn,
                                    cparams.offload_kqv,
                                    params.swa_full,
                                    cparams.kv_unified,
                                    cparams.n_ctx_seq,
                                    cparams.n_seq_max,
                                    cparams.n_ubatch,
                                    mem_other,
                                    filter,
                                    reuse,
                                    share,
                                    params.kv_stream_stage_bytes,
                                    params.kv_stream_phase_arena,
                                    params.kv_stream_maximum_pool_bytes,
                                    params.sj_kvarn);
                        } else {
                            res = new llama_kv_cache_iswa(
                                    *this,
                                    params.no_alloc,
                                    params.type_k,
                                    params.type_v,
                                    !cparams.flash_attn,
                                    cparams.offload_kqv,
                                    params.swa_full,
                                    cparams.kv_unified,
                                    cparams.n_ctx_seq,
                                    cparams.n_seq_max,
                                    cparams.n_ubatch,
                                    nullptr,
                                    filter,
                                    reuse,
                                    share,
                                    params.kv_stream_stage_bytes,
                                    params.kv_stream_phase_arena,
                                    params.kv_stream_maximum_pool_bytes,
                                    // fork (INKKV): the Inkling DSpark drafter keeps its full-attention layer on the
                                    // trunk's SJ-KVaRN 4/4 (pair-packed heads, common_base_params_to_speculative)
                                    // other iSWA models (no DFLASH): SJ-KVaRN on both halves (llama_kv_cache_iswa)
                                    arch != LLM_ARCH_DFLASH || hparams.dspark_markov_rank > 0 ?
                                            params.sj_kvarn : llama_sj_kvarn_config(),
                                    // fork (DSPARKWIN): --spec-dspark-window makes the Inkling DSpark drafter's
                                    // full-attention layer a ring (common_speculative_dspark_cparams); 0 = full context
                                    (arch == LLM_ARCH_DFLASH && hparams.dspark_markov_rank > 0) ? cparams.draft_attn_window : 0,
                                    (arch == LLM_ARCH_DFLASH && hparams.dspark_markov_rank > 0) ? cparams.draft_attn_sink : 0,
                                    // drafts a batch may hold: known only if the caller limits the outputs of a sequence
                                    cparams.n_outputs_max_per_seq > 1 && cparams.n_outputs_max_per_seq < cparams.n_batch ?
                                            std::min(cparams.n_seq_max*(cparams.n_outputs_max_per_seq - 1), cparams.n_outputs_max) : 0);
                        }
                    } else {
                        GGML_ASSERT(!hparams.is_swa_any());

                        // optional MTP drafter attention window: the draft KV cache becomes a sliding-window
                        // ring holding the last draft_attn_window positions + draft_attn_sink sink positions
                        // (+ one ubatch of headroom, as for the SWA half of llama_kv_cache_iswa)
                        const bool draft_window =
                            params.ctx_type == LLAMA_CONTEXT_TYPE_MTP && cparams.draft_attn_window > 0;

                        uint32_t       kv_size_cur  = cparams.n_ctx_seq;
                        uint32_t       n_swa_cur    = hparams.n_swa;
                        llama_swa_type swa_type_cur = hparams.swa_type;

                        if (draft_window) {
                            // a SJ-KVaRN cache addresses its rows by position, which a recycled ring breaks
                            GGML_ASSERT(!params.sj_kvarn.enabled() && "the MTP draft attention window needs a plain KV cache");

                            // in a unified cache every sequence keeps its own window + sinks (as llama_kv_cache_iswa
                            // sizes its SWA half); 64-bit math and the context cap keep absurd values from wrapping
                            const uint64_t n_seq_ring = cparams.kv_unified ? cparams.n_seq_max : 1;
                            const uint64_t ring = GGML_PAD(
                                    (std::min<uint64_t>(cparams.draft_attn_window, cparams.n_ctx_seq) + cparams.draft_attn_sink)*n_seq_ring +
                                    cparams.n_ubatch, 256);

                            kv_size_cur  = (uint32_t) std::min<uint64_t>(cparams.n_ctx_seq, ring);
                            n_swa_cur    = cparams.draft_attn_window;
                            swa_type_cur = LLAMA_SWA_TYPE_STANDARD;

                            LLAMA_LOG_INFO("%s: MTP draft attention window: n_swa = %u, sink = %u, kv_size = %u (ctx %u)\n",
                                    __func__, n_swa_cur, cparams.draft_attn_sink, kv_size_cur, cparams.n_ctx_seq);
                        }

                        auto * kv = new llama_kv_cache(
                                *this,
                                params.no_alloc,
                                hparams,
                                params.type_k,
                                params.type_v,
                                !cparams.flash_attn,
                                cparams.offload_kqv,
                                cparams.kv_unified,
                                kv_size_cur,
                                cparams.n_seq_max,
                                n_swa_cur,
                                swa_type_cur,
                                nullptr,
                                filter,
                                (cal_kv_il >= 0) ? reuse : nullptr,
                                nullptr,
                                "",
                                params.kv_stream_stage_bytes,
                                params.kv_stream_phase_arena,
                                params.kv_stream_maximum_pool_bytes,
                                params.sj_kvarn,
                                /* k_host_mapped = */ false,
                                /* is_indexer    = */ false,
                                params.dev_override);

                        if (draft_window) {
                            kv->set_swa_sink(cparams.draft_attn_sink);
                            // fork (WIN0LOAN): a ceiling above the floor window makes the window (and the ring) movable
                            // at runtime; the boot size above is the floor's, which is what the fit counted
                            if (cparams.draft_attn_window_max > cparams.draft_attn_window && cparams.kv_unified &&
                                    cparams.n_seq_max > 1) {
                                const uint64_t w_max = std::min<uint64_t>(cparams.draft_attn_window_max, cparams.n_ctx_seq);
                                const uint64_t cap_max = std::min<uint64_t>(cparams.n_ctx_seq, GGML_PAD(
                                        (w_max + cparams.draft_attn_sink)*cparams.n_seq_max + cparams.n_ubatch, 256));
                                kv->dwin_init(cparams.draft_attn_window, (uint32_t) w_max, cparams.n_ubatch, (uint32_t) cap_max);
                            }
                        }

                        res = kv;
                    }
                }
            }
    }

    return res;
}

ggml_cgraph * llama_model::build_graph(const llm_graph_params & params) const {
    std::unique_ptr<llm_graph_context> llm = build_arch_graph(params);

    // add on pooling layer
    llm->build_pooling(cls, cls_b, cls_out, cls_out_b, cls_norm);

    // add the LM head (if the context outputs logits)
    llm->build_logits();

    llm->build_solo_draft();

    // add backend sampling layers (if any)
    // [TSPLITBS] with a single-card sampler backend under tensor split the sampler nodes go last: the scheduler gives
    // unassigned nodes the backend of the node before them, and nothing but the sampler belongs on that card
    if (!params.backend_sampler) {
        llm->build_sampling();
    }

    // if the gguf model was converted with --sentence-transformers-dense-modules
    // there will be two additional dense projection layers
    // dense linear projections are applied after pooling
    // TODO: move reranking logic here and generalize
    llm->build_dense_out(dense_2_out_layers, dense_2_out_layers_b, dense_3_out_layers);

    llm->build_layer_inp_dev();

    llm->build_h_nextn_dev();

    if (params.backend_sampler) {
        llm->build_sampling();
    }

    llm->res->set_outputs(params);

    llama_hilo_rewrite(*this, llm->res->get_gf());

    return llm->res->get_gf();
}


//
// interface implementation
//

llama_model_params llama_model_default_params() {
    llama_model_params result = {
        /*.devices                     =*/ nullptr,
        /*.tensor_buft_overrides       =*/ nullptr,
        /*.n_gpu_layers                =*/ -1,
        /*.split_mode                  =*/ LLAMA_SPLIT_MODE_LAYER,
        /*.load_mode                   =*/ LLAMA_LOAD_MODE_AUTO,
        /*.lazy_mode                   =*/ LLAMA_LAZY_MODE_AUTO,
        /*.main_gpu                    =*/ 0,
        /*.tensor_split                =*/ nullptr,
        /*.progress_callback           =*/ nullptr,
        /*.progress_callback_user_data =*/ nullptr,
        /*.kv_overrides                =*/ nullptr,
        /*.tensor_borrow_from          =*/ nullptr,
        /*.repack_cache                =*/ nullptr,
        /*.moe_mirror_dir              =*/ nullptr,
        /*.vocab_only                  =*/ false,
        /*.check_tensors               =*/ false,
        /*.use_extra_bufts             =*/ true,
        /*.no_host                     =*/ false,
        /*.no_alloc                    =*/ false,
        /*.load_mtp                    =*/ false,
        /*.fit_ram                     =*/ false,
        /*.fit_ram_full_arena          =*/ false,
        /*.sj_kvarn                    =*/ false,
        /*.sjkv_heads_veto             =*/ false,
        /*.moe_cache_expected          =*/ false,
        /*.compact_draft_moe_mode      =*/ 0,
        /*.moe_keep_on_gpu             =*/ true,
        /*.moe_lock_host_experts       =*/ false,
    };

    return result;
}

const llama_vocab * llama_model_get_vocab(const llama_model * model) {
    return &model->vocab;
}

void llama_model_free(llama_model * model) {
    delete model;
}

int32_t llama_model_n_ctx_train(const llama_model * model) {
    return model->hparams.n_ctx_train;
}

int32_t llama_model_n_embd(const llama_model * model) {
    return model->hparams.n_embd;
}

int32_t llama_model_n_embd_inp(const llama_model * model) {
    return model->hparams.n_embd_inp();
}

int32_t llama_model_n_embd_out(const llama_model * model) {
    return model->hparams.n_embd_out();
}

int32_t llama_model_n_embd_nextn(const llama_model * model) {
    return model->hparams.n_embd_nextn();
}

int32_t llama_model_n_layer(const llama_model * model) {
    return model->hparams.n_layer();
}

int32_t llama_model_n_layer_nextn(const llama_model * model) {
    return model->hparams.n_layer_nextn;
}

int32_t llama_model_n_residual_streams(const llama_model * model) {
    return (int32_t) std::max(1u, model->hparams.dsv4_hc_mult);
}

int32_t llama_model_loop_passes_min(const llama_model * model) {
    return model ? (int32_t) model->loop_passes_min() : 1;
}

int32_t llama_model_loop_passes_default(const llama_model * model) {
    return model ? (int32_t) model->loop_passes_default() : 1;
}

int32_t llama_model_loop_passes_max(const llama_model * model) {
    return model ? (int32_t) model->loop_passes_max() : 1;
}

// [UPSYNC] upstream API; this fork's DFlash drafter reads the head from the file (selector top-k, DSpark markov rank)
int32_t llama_model_n_layer_swa(const llama_model * model) {
    int32_t n_layer_swa = 0;
    for (uint32_t il = 0; il < model->hparams.n_layer(); ++il) {
        n_layer_swa += model->hparams.is_swa(il);
    }
    return n_layer_swa;
}

llama_dflash_variant llama_model_dflash_variant(const llama_model * model) {
    if (dynamic_cast<const llama_model_dflash *>(model) == nullptr) {
        return LLAMA_DFLASH_VARIANT_NONE;
    }
    char buf[32] = {};
    if (llama_model_meta_val_str(model, "lilicorr.candidate_topk", buf, sizeof(buf)) >= 0 && std::atoi(buf) > 0) {
        return LLAMA_DFLASH_VARIANT_LILICORR;
    }
    if (model->hparams.dflash_selector_top_k > 0) {
        return LLAMA_DFLASH_VARIANT_DFLASH2;
    }
    if (model->hparams.dspark_markov_rank > 0) {
        return LLAMA_DFLASH_VARIANT_DSPARK;
    }
    return LLAMA_DFLASH_VARIANT_DFLASH;
}

ggml_backend_dev_t llama_model_dev_layer(const llama_model * model, int32_t il) {
    if (model == nullptr || il < 0) {
        return nullptr;
    }
    try {
        return model->dev_layer(il);
    } catch (const std::out_of_range &) {
        return nullptr;
    }
}

int32_t llama_model_placement_digest(const llama_model * model, char * buf, size_t buf_size) {
    if (model == nullptr) {
        return -1;
    }
    return model->placement_digest(buf, buf_size);
}

int32_t llama_model_dflash_selector_top_k(const llama_model * model) {
    return model->hparams.dflash_selector_top_k;
}

bool llama_model_dflash_has_selector(const llama_model * model) {
    return model->dflash_selector_hidden != nullptr;
}

int32_t llama_model_n_head(const llama_model * model) {
    return model->hparams.n_head();
}

int32_t llama_model_n_head_kv(const llama_model * model) {
    return model->hparams.n_head_kv();
}

int32_t llama_model_n_swa(const llama_model * model) {
    // dsv4 kv-cache has SWA but it cannot be used as a rollback because of
    // other compression ratios, so we return 0 here
    if (model->arch == LLM_ARCH_DEEPSEEK4 || model->arch == LLM_ARCH_DEEPSEEK41) {
        return 0;
    }
    return model->hparams.n_swa;
}

uint32_t llama_model_n_cls_out(const struct llama_model * model) {
    return model->hparams.n_cls_out;
}

const char * llama_model_cls_label(const struct llama_model * model, uint32_t i) {
    if (i < model->classifier_labels.size()) {
        return model->classifier_labels[i].c_str();
    }

    return nullptr;
}

const char * llama_model_decision_label(const struct llama_model * model, uint32_t i) {
    if (i < model->decision_labels.size()) {
        return model->decision_labels[i].c_str();
    }

    return nullptr;
}

llama_rope_type llama_model_rope_type(const llama_model * model) {
    if (model->hparams.rope_half_layout) {
        return LLAMA_ROPE_TYPE_NEOX;
    }
    switch (model->graph_family()) {
        // these models do not use RoPE
        case LLM_ARCH_CLIP:
        case LLM_ARCH_GPT2:
        case LLM_ARCH_GPTJ:
        case LLM_ARCH_MPT:
        case LLM_ARCH_REFACT:
        case LLM_ARCH_BLOOM:
        case LLM_ARCH_MAMBA:
        case LLM_ARCH_MAMBA2:
        case LLM_ARCH_JAMBA:
        case LLM_ARCH_JINA_BERT_V2:
        case LLM_ARCH_T5:
        case LLM_ARCH_T5ENCODER:
        case LLM_ARCH_JAIS:
        case LLM_ARCH_RWKV6:
        case LLM_ARCH_RWKV6QWEN2:
        case LLM_ARCH_RWKV7:
        case LLM_ARCH_ARWKV7:
        case LLM_ARCH_WAVTOKENIZER_DEC:
        case LLM_ARCH_NEMOCHONK:
        case LLM_ARCH_NEMOTRON_H:
        case LLM_ARCH_NEMOTRON_H_MOE:
        case LLM_ARCH_METIS16:
        case LLM_ARCH_KIMI_LINEAR:
        case LLM_ARCH_KIMI_K3:
        case LLM_ARCH_KIMI_K31:
        case LLM_ARCH_RAON1_MINI:
        case LLM_ARCH_GLM5_NEXT:
        case LLM_ARCH_STARCODER:
        case LLM_ARCH_INKLING2:
        case LLM_ARCH_INKLING2_LOOP:
        case LLM_ARCH_KOKORO:
            return LLAMA_ROPE_TYPE_NONE;

        // use what we call a normal RoPE, operating on pairs of consecutive head values
        case LLM_ARCH_LLAMA:
        case LLM_ARCH_LLADA:
        case LLM_ARCH_LLAMA4:
        case LLM_ARCH_DECI:
        case LLM_ARCH_BAICHUAN:
        case LLM_ARCH_INTERNLM2:
        case LLM_ARCH_MINICPM:
        case LLM_ARCH_XVERSE:
        case LLM_ARCH_COMMAND_R:
        case LLM_ARCH_COHERE2:
        case LLM_ARCH_COHERE2MOE:
        case LLM_ARCH_OLMO:
        case LLM_ARCH_ARCTIC:
        case LLM_ARCH_DEEPSEEK:
        case LLM_ARCH_DEEPSEEK2:
        case LLM_ARCH_DEEPSEEK2OCR:
        case LLM_ARCH_DEEPSEEK32:
        case LLM_ARCH_DEEPSEEK4:
        case LLM_ARCH_DEEPSEEK41:
        case LLM_ARCH_MUSE_GLIMMER:
        case LLM_ARCH_XING4_0:
        case LLM_ARCH_MUSE_SPARK:
        case LLM_ARCH_PLM:
        case LLM_ARCH_CHATGLM:
        case LLM_ARCH_GRANITE:
        case LLM_ARCH_GRANITE_MOE:
        case LLM_ARCH_GRANITE_HYBRID:
        case LLM_ARCH_GRANITE_SWITCH:
        case LLM_ARCH_GRANITE_SWA:
        case LLM_ARCH_CHAMELEON:
        case LLM_ARCH_BAILINGMOE:
        case LLM_ARCH_NEO_BERT:
        case LLM_ARCH_SMOLLM3:
        case LLM_ARCH_ARCEE:
        case LLM_ARCH_ERNIE4_5:
        case LLM_ARCH_ERNIE4_5_MOE:
        case LLM_ARCH_MISTRAL3:
        case LLM_ARCH_EAGLE3:
        case LLM_ARCH_MISTRAL4:
        case LLM_ARCH_MISTRAL_LARGE4:
        case LLM_ARCH_LLAMA_EMBED:
        case LLM_ARCH_MAINCODER:
        case LLM_ARCH_GLM_DSA:
        case LLM_ARCH_DOTS3NOTE:
        case LLM_ARCH_NANBEIGE:
        case LLM_ARCH_POCKETTTS:
        case LLM_ARCH_MOSHI:
        case LLM_ARCH_ZONOS3:
        case LLM_ARCH_LIMITE:
        case LLM_ARCH_TINY_VOCA:
        case LLM_ARCH_ERGO:
            return LLAMA_ROPE_TYPE_NORM;
        case LLM_ARCH_BAILINGMOE3:
            // VL files carry mrope sections; text-only files keep NORM rope
            return model->hparams.use_mrope() ? LLAMA_ROPE_TYPE_MROPE : LLAMA_ROPE_TYPE_NORM;
        // HY_V4 rotates consecutive pairs, matching the reference implementation
        case LLM_ARCH_HY_V4:
            return LLAMA_ROPE_TYPE_NORM;
        // HY_V4_FLASH keeps the interleaved rope rows and reorders them in the graph for M-RoPE (see src/models/hy-v4-flash.cpp)
        case LLM_ARCH_HY_V4_FLASH:
            return model->hparams.use_mrope() ? LLAMA_ROPE_TYPE_IMROPE : LLAMA_ROPE_TYPE_NORM;

        // the pairs of head values are offset by n_rot/2
        case LLM_ARCH_FALCON:
        case LLM_ARCH_FALCON_H1:
        case LLM_ARCH_GROK:
        case LLM_ARCH_DBRX:
        case LLM_ARCH_BERT:
        case LLM_ARCH_JINA_BERT_V3:
        case LLM_ARCH_MODERN_BERT:
        case LLM_ARCH_NOMIC_BERT:
        case LLM_ARCH_NOMIC_BERT_MOE:
        case LLM_ARCH_EUROBERT:
        case LLM_ARCH_STABLELM:
        case LLM_ARCH_BITNET:
        case LLM_ARCH_QWEN:
        case LLM_ARCH_QWEN2:
        case LLM_ARCH_DREAM:
        case LLM_ARCH_QWEN2MOE:
        case LLM_ARCH_QWEN3:
        case LLM_ARCH_VLLM_DECISION2:
        case LLM_ARCH_FLINT:
        case LLM_ARCH_QWEN3MOE:
        case LLM_ARCH_LLADA_MOE:
        case LLM_ARCH_RND1:
        case LLM_ARCH_RICURSIVE:
        case LLM_ARCH_OLMO2:
        case LLM_ARCH_OLMOE:
        case LLM_ARCH_PHI2:
        case LLM_ARCH_PHI3:
        case LLM_ARCH_PHIMOE:
        case LLM_ARCH_PLAMO:
        case LLM_ARCH_PLAMO2:
        case LLM_ARCH_PLAMO3:
        case LLM_ARCH_GEMMA:
        case LLM_ARCH_GEMMA2:
        case LLM_ARCH_GEMMA3:
        case LLM_ARCH_GEMMA3N:
        case LLM_ARCH_GEMMA4:
        case LLM_ARCH_MAION_CODER:
        case LLM_ARCH_GEMMA4_ASSISTANT:
        case LLM_ARCH_GEMMA_EMBEDDING:
        case LLM_ARCH_GEMMA_EMBEDDING2:
        case LLM_ARCH_STARCODER2:
        case LLM_ARCH_OPENELM:
        case LLM_ARCH_GPTNEOX:
        case LLM_ARCH_CODESHELL:
        case LLM_ARCH_ORION:
        case LLM_ARCH_NEMOTRON:
        case LLM_ARCH_EXAONE:
        case LLM_ARCH_EXAONE4:
        case LLM_ARCH_EXAONE_MOE:
        case LLM_ARCH_MINICPM3:
        case LLM_ARCH_BAILINGMOE2:
        case LLM_ARCH_DOTS1:
        case LLM_ARCH_HUNYUAN_MOE:
        case LLM_ARCH_JAIS2:
        case LLM_ARCH_OPENAI_MOE:
        case LLM_ARCH_HUNYUAN_DENSE:
        case LLM_ARCH_HY_V3:
        case LLM_ARCH_LFM2:
        case LLM_ARCH_LFM2MOE:
        case LLM_ARCH_LFM3:
        case LLM_ARCH_ZAYA1:
        case LLM_ARCH_SMALLTHINKER:
        case LLM_ARCH_SEED_OSS:
        case LLM_ARCH_GROVEMOE:
        case LLM_ARCH_APERTUS:
        case LLM_ARCH_MINIMAX_01:
        case LLM_ARCH_MINIMAX_M2:
        case LLM_ARCH_MINIMAX_M3:
        case LLM_ARCH_COGVLM:
        case LLM_ARCH_PANGU_EMBED:
        case LLM_ARCH_AFMOE:
        case LLM_ARCH_MINICPM5_MOE:
        case LLM_ARCH_LAGUNA:
        case LLM_ARCH_QWEN3NEXT:
        case LLM_ARCH_CLOVER_MOE:
        case LLM_ARCH_MIMO2:
        case LLM_ARCH_STEP35:
        case LLM_ARCH_SPARK2_5:
        case LLM_ARCH_TALKIE:
        case LLM_ARCH_K2_HORIZON:
        case LLM_ARCH_MELLUM:
        case LLM_ARCH_MAPLE:
        case LLM_ARCH_HRM_TEXT:
        case LLM_ARCH_BEAM:
        case LLM_ARCH_BIENENELFE1:
        case LLM_ARCH_KOLIBRI1:
        case LLM_ARCH_DOMYN_EDGE:
        case LLM_ARCH_COHERE_ASR_V2:
            return LLAMA_ROPE_TYPE_NEOX;

        case LLM_ARCH_DFLASH:
            // drafts for M-RoPE targets carry rope sections and follow the target's temporal dim
            if (const auto & s = model->hparams.rope_sections; s[0] || s[1] || s[2] || s[3]) {
                return LLAMA_ROPE_TYPE_MROPE;
            }
            // DSV4 and ML4 DSpark drafters use normal RoPE; legacy DFlash backbones are NeoX
            return model->hparams.dsv4_hc_mult > 0 || model->hparams.n_lora_kv > 0 ? LLAMA_ROPE_TYPE_NORM : LLAMA_ROPE_TYPE_NEOX;

        case LLM_ARCH_SENSENOVA_U1:
        case LLM_ARCH_QWEN2VL:
        case LLM_ARCH_PADDLEOCR:
            return LLAMA_ROPE_TYPE_MROPE;
        case LLM_ARCH_QWEN3VL:
        case LLM_ARCH_QWEN3VLMOE:
        case LLM_ARCH_QWEN35:
        case LLM_ARCH_CLEF:
        case LLM_ARCH_CLEF_OMNI:
        case LLM_ARCH_QWEN4EXP:
        case LLM_ARCH_QWEN3TTS:
            return LLAMA_ROPE_TYPE_IMROPE;

        case LLM_ARCH_QWEN35MOE:
            if (const auto & s = model->hparams.rope_sections; s[0] || s[1] || s[2] || s[3]) {
                return LLAMA_ROPE_TYPE_IMROPE;
            }
            return LLAMA_ROPE_TYPE_NEOX;

        case LLM_ARCH_GLM4:
            return model->hparams.use_mrope() ? LLAMA_ROPE_TYPE_MROPE : LLAMA_ROPE_TYPE_NORM;
        case LLM_ARCH_GLM4_MOE:
            return model->hparams.use_mrope() ? LLAMA_ROPE_TYPE_MROPE : LLAMA_ROPE_TYPE_NEOX;

        case LLM_ARCH_HUNYUAN_VL:
            return model->hparams.use_mrope() ? LLAMA_ROPE_TYPE_MROPE : LLAMA_ROPE_TYPE_NEOX;

        // all model arches should be listed explicitly here
        case LLM_ARCH_UNKNOWN:
            GGML_ABORT("unknown architecture");
    }

    return LLAMA_ROPE_TYPE_NONE;
}

float llama_model_rope_freq_scale_train(const llama_model * model) {
    return model->hparams.rope_freq_scale_train;
}

int32_t llama_model_meta_val_str(const llama_model * model, const char * key, char * buf, size_t buf_size) {
    const auto & it = model->gguf_kv.find(key);
    if (it == model->gguf_kv.end()) {
        if (buf_size > 0) {
            buf[0] = '\0';
        }
        return -1;
    }
    return snprintf(buf, buf_size, "%s", it->second.c_str());
}

int32_t llama_model_meta_count(const llama_model * model) {
    return (int)model->gguf_kv.size();
}

const char * llama_model_meta_key_str(llama_model_meta_key key) {
    switch (key) {
        case LLAMA_MODEL_META_KEY_SAMPLING_SEQUENCE:        return "general.sampling.sequence";
        case LLAMA_MODEL_META_KEY_SAMPLING_TOP_K:           return "general.sampling.top_k";
        case LLAMA_MODEL_META_KEY_SAMPLING_TOP_P:           return "general.sampling.top_p";
        case LLAMA_MODEL_META_KEY_SAMPLING_MIN_P:           return "general.sampling.min_p";
        case LLAMA_MODEL_META_KEY_SAMPLING_XTC_PROBABILITY: return "general.sampling.xtc_probability";
        case LLAMA_MODEL_META_KEY_SAMPLING_XTC_THRESHOLD:   return "general.sampling.xtc_threshold";
        case LLAMA_MODEL_META_KEY_SAMPLING_TEMP:            return "general.sampling.temp";
        case LLAMA_MODEL_META_KEY_SAMPLING_PENALTY_LAST_N:  return "general.sampling.penalty_last_n";
        case LLAMA_MODEL_META_KEY_SAMPLING_PENALTY_REPEAT:  return "general.sampling.penalty_repeat";
        case LLAMA_MODEL_META_KEY_SAMPLING_MIROSTAT:        return "general.sampling.mirostat";
        case LLAMA_MODEL_META_KEY_SAMPLING_MIROSTAT_TAU:    return "general.sampling.mirostat_tau";
        case LLAMA_MODEL_META_KEY_SAMPLING_MIROSTAT_ETA:    return "general.sampling.mirostat_eta";
        default:                                            return nullptr;
    }
}

int32_t llama_model_meta_key_by_index(const llama_model * model, int i, char * buf, size_t buf_size) {
    if (i < 0 || i >= (int)model->gguf_kv.size()) {
        if (buf_size > 0) {
            buf[0] = '\0';
        }
        return -1;
    }
    auto it = model->gguf_kv.begin();
    std::advance(it, i);
    return snprintf(buf, buf_size, "%s", it->first.c_str());
}

int32_t llama_model_meta_val_str_by_index(const llama_model * model, int32_t i, char * buf, size_t buf_size) {
    if (i < 0 || i >= (int)model->gguf_kv.size()) {
        if (buf_size > 0) {
            buf[0] = '\0';
        }
        return -1;
    }
    auto it = model->gguf_kv.begin();
    std::advance(it, i);
    return snprintf(buf, buf_size, "%s", it->second.c_str());
}

int32_t llama_model_meta_arr_n(const llama_model * model, const char * key) {
    const auto it = model->gguf_kv_arr.find(key);
    if (it == model->gguf_kv_arr.end() || it->second.size() > (size_t) INT32_MAX) {
        return -1;
    }
    return (int32_t) it->second.size();
}

const char * llama_model_meta_arr_str(const llama_model * model, const char * key, int32_t i) {
    const auto it = model->gguf_kv_arr.find(key);
    if (it == model->gguf_kv_arr.end() || i < 0 || (size_t) i >= it->second.size()) {
        return nullptr;
    }
    return it->second[i].c_str();
}

int32_t llama_model_desc(const llama_model * model, char * buf, size_t buf_size) {
    return snprintf(buf, buf_size, "%s", model->desc().c_str());
}

llama_ftype llama_model_ftype(const llama_model * model) {
    return model->ftype();
}

bool llama_type_is_trellis_or_ampint(enum ggml_type type) {
    // GGUF-native EXL3 (k-tile-major)
    if (type >= GGML_TYPE_EXL3_2 && type <= GGML_TYPE_EXL3_8) {
        return true;
    }
    // Native safetensors EXL3, codebooks, half-integer, mixed-K stack, and n-gram trellis rows (61..101).
    // Excludes GGML_TYPE_F8_E4M3 (60) and GGML_TYPE_F8_E8M0 (102).
    if (type >= GGML_TYPE_EXL3B_1 && type <= GGML_TYPE_EXL3N128_8) {
        return true;
    }
    switch (type) {
        // AI+ tile and unit trellis formats
        case GGML_TYPE_AIT2:
        case GGML_TYPE_AIT3:
        case GGML_TYPE_AIT4:
        case GGML_TYPE_AIT2P:
        case GGML_TYPE_AIT5_U:
        case GGML_TYPE_AIT2_U:
        case GGML_TYPE_AIT3_U:
        case GGML_TYPE_AIT4_U:
        case GGML_TYPE_AIF25_U:
        case GGML_TYPE_AIT2P_U:
        case GGML_TYPE_AIT2_U2:
        case GGML_TYPE_AIT3_U2:
        case GGML_TYPE_AIT4_U2:
        case GGML_TYPE_AIF25_U2:
        case GGML_TYPE_AIF175_U2:
        case GGML_TYPE_AIF25_U2_512:
        case GGML_TYPE_AIT2_U2_512:
        case GGML_TYPE_AIT3_U2_512:
        case GGML_TYPE_AIT4_U2_512:
        // AI6.5NL and Vernier trellis formats
        case GGML_TYPE_AI65NL:
        case GGML_TYPE_AIT5V_U2_512:
        case GGML_TYPE_AIT4V_U2_512:
        case GGML_TYPE_AIT2V:
        case GGML_TYPE_AIT25V:
        case GGML_TYPE_AIT3V:
        case GGML_TYPE_AIT35V:
        case GGML_TYPE_AIT175V:
        case GGML_TYPE_AIT3V2:
        case GGML_TYPE_AIT35V2:
        case GGML_TYPE_AIT25V2:
        case GGML_TYPE_AIT1V:
        case GGML_TYPE_AIT1V_T2B:
        // AmpInteger rotated integer and Irwin-Hall V3 formats
        case GGML_TYPE_AI8H:
        case GGML_TYPE_S4G64:
        case GGML_TYPE_AIF25_V3:
        case GGML_TYPE_AIF25_V3_128:
        case GGML_TYPE_AIF35_V3:
        case GGML_TYPE_AIF35_V3_128:
            return true;
        default:
            return false;
    }
}

bool llama_type_is_low_bit_legacy_scalar_quant(enum ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_IQ1_S:
        case GGML_TYPE_IQ3_S:
        case GGML_TYPE_IQ2_S:
        case GGML_TYPE_IQ4_XS:
        case GGML_TYPE_IQ1_M:
            return true;
        default:
            return false;
    }
}

bool llama_model_is_scalar_quant(const llama_model * model) {
    if (model == nullptr) {
        return false;
    }
    bool saw_legacy_low_bit = false;
    for (const auto & [name, t] : model->tensors_by_name) {
        if (t == nullptr || name.compare(0, 4, "blk.") != 0) {
            continue;
        }
        if (llama_type_is_trellis_or_ampint(t->type)) {
            return false;
        }
        if (llama_type_is_low_bit_legacy_scalar_quant(t->type)) {
            saw_legacy_low_bit = true;
        }
    }
    return saw_legacy_low_bit;
}

size_t llama_model::moe_arena_size() const {
    return pimpl->moe_arena ? pimpl->moe_arena->size : 0;
}

void llama_model::moe_resident_init(ggml_backend_dev_t device, const ggml_moe_cache_tensor_desc * tensors, int count) const {
    const char * setting = getenv("LLAMA_MOE_PERMANENT_MIB");
    if (!setting || !*setting || strcmp(setting, "0") == 0) { return; }
    std::lock_guard<std::mutex> lock(pimpl->moe_resident_mutex);
    if (pimpl->moe_resident_attempted) { return; }
    pimpl->moe_resident_attempted = true;
    char * end = nullptr;
    errno = 0;
    const unsigned long long mib = strtoull(setting, &end, 10);
    if (errno || !end || *end || !mib || mib > 3072) {
        throw std::runtime_error("LLAMA_MOE_PERMANENT_MIB must be in [1,3072]");
    }
    auto * arena = pimpl->moe_arena.get();
    if (!arena || !device || !tensors || count <= 0) {
        throw std::runtime_error("permanent experts require a pinned model arena and GPU");
    }
    const auto api = ggml_moe_cache_get(ggml_backend_dev_backend_reg(device));
    if (!api.resident_create || !api.resident_destroy || !api.resident_spans || !api.resident_dropped || !api.host_restore) {
        throw std::runtime_error("permanent expert provider is unavailable");
    }
    void * resident = api.resident_create(device, tensors, count, (size_t) mib << 20);
    if (!resident) { throw std::runtime_error("cannot create permanent profile expert storage"); }
    pimpl->moe_resident_api = api;
    pimpl->moe_resident = resident;
    try {
        const size_t n = api.resident_spans(resident, nullptr, 0);
        if (!n || n > (size_t) count * hparams.n_expert) {
            throw std::runtime_error("invalid permanent expert span count");
        }
        std::vector<ggml_moe_resident_span> spans(n);
        if (api.resident_spans(resident, spans.data(), n) != n) {
            throw std::runtime_error("permanent expert spans changed at startup");
        }
        std::vector<std::pair<size_t, size_t>> covered;
        covered.reserve(n);
        const uintptr_t base = (uintptr_t) arena->data;
        for (const auto & span : spans) {
            const uintptr_t host = (uintptr_t) span.host;
            if (host < base || host - base > arena->size || span.size > arena->size - (host - base) || !span.device) {
                throw std::runtime_error("permanent expert span is outside its model arena");
            }
            covered.emplace_back(host - base, span.size);
        }
        api.resident_dropped(resident, +[](void * opaque) -> int {
            try { static_cast<llama_moe_arena *>(opaque)->pin_restored(); return 1; }
            catch (const std::exception & error) {
                LLAMA_LOG_ERROR("permanent expert host restore failed: %s\n", error.what());
                return 0;
            }
        }, arena);
        const size_t released = arena->discard(covered);
        if (!released) { throw std::runtime_error("permanent experts did not release any host pages"); }
        LLAMA_LOG_INFO("%s: permanent expert host pages released=%zu bytes (%.2f MiB), original GPU spans=%zu arena_base=%p arena_bytes=%zu\n",
                __func__, released, released / 1048576.0, n, arena->data, arena->size);
    } catch (...) {
        // A partial discard must restore bytes before an outer caller can recover.
        if (!api.host_restore(arena->data, arena->size)) {
            GGML_ABORT("cannot restore permanent expert host pages after startup failure");
        }
        api.resident_destroy(resident);
        pimpl->moe_resident = nullptr;
        throw;
    }
}

uint64_t llama_model_moe_arena_size(const llama_model * model) {
    return model ? model->moe_arena_size() : 0;
}

uint64_t llama_model_moe_unpinned_size(const llama_model * model) {
    return model ? model->moe_unpinned_bytes : 0;
}

uint64_t llama_model_size(const llama_model * model) {
    return model->size();
}

const char * llama_model_chat_template(const llama_model * model, const char * name) {
    const auto key = name ? LLM_KV(model->arch, name)(LLM_KV_TOKENIZER_CHAT_TEMPLATE)
        : LLM_KV(model->arch)(LLM_KV_TOKENIZER_CHAT_TEMPLATE);
    const auto & it = model->gguf_kv.find(key);
    if (it == model->gguf_kv.end()) {
        // one-off fix for very popular models (so we are not flooded with issues)
        // do not extend this list unless absolutely necessary
        // Mistral-Small-2503 does not have built-in chat template
        llama_vocab_pre_type pre_type = model->vocab.get_pre_type();
        if (!name && pre_type == LLAMA_VOCAB_PRE_TYPE_TEKKEN && model->layers.size() == 40) {
            return "mistral-v7-tekken";
        }

        return nullptr;
    }

    return it->second.c_str();
}

uint64_t llama_model_n_params(const llama_model * model) {
    return model->n_elements();
}

bool llama_model_has_encoder(const llama_model * model) {
    switch (model->graph_family()) {
        case LLM_ARCH_T5:
        case LLM_ARCH_T5ENCODER:
        case LLM_ARCH_COHERE_ASR_V2:
        case LLM_ARCH_EAGLE3:
        case LLM_ARCH_DFLASH:    return true;
        default:                 return false;
    }
}

bool llama_model_has_decoder(const llama_model * model) {
    switch (model->graph_family()) {
        case LLM_ARCH_T5ENCODER: return false;
        default:                 return true;
    }
}

llama_token llama_model_decoder_start_token(const llama_model * model) {
    return model->hparams.dec_start_token_id;
}

bool llama_model_is_recurrent(const llama_model * model) {
    return llm_arch_is_recurrent(model->graph_family());
}

bool llama_model_is_hybrid(const llama_model * model) {
    return llm_arch_is_hybrid(model->graph_family());
}

bool llama_model_is_diffusion(const llama_model * model) {
    return llm_arch_is_diffusion(model->graph_family());
}

const std::vector<std::pair<std::string, ggml_tensor *>> & llama_internal_get_tensor_map(const llama_model * model) {
    return model->tensors_by_name;
}

bool llama_model_attn_k_bias(const struct llama_model * model) {
    return std::any_of(model->layers.begin(), model->layers.end(), [](const llama_layer & l) { return l.wk_b != nullptr || l.bk != nullptr; });
}

int32_t llama_model_n_expert(const struct llama_model * model) {
    return model->hparams.n_expert;
}

ggml_tensor * llama_model_get_weight_tensor(const llama_model * model, const char * name) {
    if (model == nullptr || name == nullptr) {
        return nullptr;
    }
    for (const auto & entry : model->tensors_by_name) {
        if (entry.first == name) {
            return entry.second;
        }
    }
    return nullptr;
}

size_t llama_model_get_moe_tensor_info(
        const llama_model * model,
        llama_moe_tensor_info * info,
        size_t capacity) {
    size_t count = 0;
    for (const auto & entry : model->tensors_by_name) {
        const std::string & name = entry.first;
        const ggml_tensor * tensor = entry.second;
        const char * suffix = nullptr;
        const size_t pos_tier = name.find("_exps_b");
        const bool is_tier = pos_tier != std::string::npos && name.size() == pos_tier + strlen("_exps_b0.weight") &&
            name[pos_tier + 7] >= '0' && name[pos_tier + 7] < '0' + LLAMA_MOE_MAX_BUCKETS && name.compare(pos_tier + 8, std::string::npos, ".weight") == 0;
        if (is_tier) {
            suffix = "_exps.weight"; // experts split into tiers, one of which may hold a single expert
        } else if (name.size() >= strlen("_exps.weight") &&
            name.compare(name.size() - strlen("_exps.weight"), strlen("_exps.weight"), "_exps.weight") == 0) {
            suffix = "_exps.weight";
        } else if (name.size() >= strlen("_chexps.weight") &&
                   name.compare(name.size() - strlen("_chexps.weight"), strlen("_chexps.weight"), "_chexps.weight") == 0) {
            suffix = "_chexps.weight";
        } else if (name.find("_exps_hot.weight") != std::string::npos || name.find("_exps_cold.weight") != std::string::npos) {
            suffix = "_exps.weight"; // experts split into a hot and a cold tensor are routed experts too
        }
        if (!suffix || name.find(".ffn_") == std::string::npos ||
            (is_tier ? tensor->ne[3] != 1 : ggml_n_dims(tensor) != 3) || tensor->ne[0] <= 0 ||
            tensor->ne[1] <= 0 || tensor->ne[2] <= 0 || tensor->nb[2] == 0) {
            continue;
        }

        int64_t layer = -1;
        if (name.compare(0, 4, "blk.") == 0) {
            char * end = nullptr;
            const long parsed = strtol(name.c_str() + 4, &end, 10);
            if (end != name.c_str() + 4) {
                layer = parsed;
            }
        }

        if (info && count < capacity) {
            info[count] = {
                tensor->type,
                tensor->nb[2],
                tensor->ne[0],
                tensor->ne[1],
                tensor->ne[2],
                layer,
            };
        }
        count++;
    }
    return count;
}

int32_t llama_model_n_devices(const struct llama_model * model) {
    return (int32_t)model->devices.size();
}

ggml_backend_dev_t llama_model_get_device(const struct llama_model * model, int i) {
    if (i < 0 || i >= (int)model->devices.size()) {
        return nullptr;
    }
    return model->devices[i].dev;
}

void llama_model_set_attn_rot(struct llama_model * model, bool value) {
    model->attn_rot = value;
}

//
// llama_model_base
//

llama_model_base::llama_model_base(const struct llama_model_params & params) : llama_model(params), model(this), tn(model->arch),
    TENSOR_DUPLICATED     (llama_model_loader::TENSOR_DUPLICATED),
    TENSOR_NOT_REQUIRED   (llama_model_loader::TENSOR_NOT_REQUIRED),
    TENSOR_SKIP           (llama_model_loader::TENSOR_SKIP),
    TENSOR_SKIP_IF_VIRTUAL(llama_model_loader::TENSOR_SKIP_IF_VIRTUAL),
    TENSOR_ALLOW_RESHAPE  (llama_model_loader::TENSOR_ALLOW_RESHAPE),
    TENSOR_READ_LAZY      (llama_model_loader::TENSOR_READ_LAZY),
    TENSOR_NO_SCALE       (llama_model_loader::TENSOR_NO_SCALE) {}

ggml_tensor * llama_model_base::create_tensor(const LLM_TN_IMPL & tn, const std::initializer_list<int64_t> & ne, int flags) {
    GGML_ASSERT(ml != nullptr);
    return create_tensor(*ml, tn, ne, flags);
}

void llama_model_base::create_tensor_gate_up_exps(llama_layer & layer, int bid, int64_t n_embd_, int64_t n_ff_, int64_t n_expert_, int flags) {
    if (flags & TENSOR_SKIP) {
        const int skip = TENSOR_NOT_REQUIRED | TENSOR_SKIP;

        create_tensor(tn(LLM_TENSOR_FFN_GATE_UP_EXPS, "weight", bid), {n_embd_, n_ff_ * 2, n_expert_}, skip | TENSOR_SKIP_IF_VIRTUAL);
        create_tensor(tn(LLM_TENSOR_FFN_GATE_EXPS,    "weight", bid), {n_embd_, n_ff_,     n_expert_}, skip);
        create_tensor(tn(LLM_TENSOR_FFN_UP_EXPS,      "weight", bid), {n_embd_, n_ff_,     n_expert_}, skip);
        return;
    }

    layer.ffn_gate_up_exps = create_tensor(tn(LLM_TENSOR_FFN_GATE_UP_EXPS, "weight", bid), {n_embd_, n_ff_ * 2, n_expert_}, TENSOR_NOT_REQUIRED);
    if (layer.ffn_gate_up_exps == nullptr) {
        layer.ffn_gate_exps = create_tensor(tn(LLM_TENSOR_FFN_GATE_EXPS, "weight", bid), {n_embd_, n_ff_, n_expert_}, flags);
        layer.ffn_up_exps   = create_tensor(tn(LLM_TENSOR_FFN_UP_EXPS,   "weight", bid), {n_embd_, n_ff_, n_expert_}, flags);
    }
}

void llama_model_base::create_tensor_qkv(llama_layer & layer, int bid,
        int64_t n_embd_, int64_t n_embd_q_, int64_t n_embd_k_, int64_t n_embd_v_,
        int flags) {
    const int64_t n_embd_qkv = n_embd_q_ + n_embd_k_ + n_embd_v_;

    if (flags & TENSOR_SKIP) {
        const int skip = TENSOR_NOT_REQUIRED | TENSOR_SKIP;

        create_tensor(tn(LLM_TENSOR_ATTN_QKV, "weight", bid), {n_embd_, n_embd_qkv}, skip | TENSOR_SKIP_IF_VIRTUAL);
        create_tensor(tn(LLM_TENSOR_ATTN_QKV, "bias",   bid), {n_embd_qkv},          skip | TENSOR_SKIP_IF_VIRTUAL);
        create_tensor(tn(LLM_TENSOR_ATTN_Q,   "weight", bid), {n_embd_, n_embd_q_},  skip);
        create_tensor(tn(LLM_TENSOR_ATTN_K,   "weight", bid), {n_embd_, n_embd_k_},  skip);
        create_tensor(tn(LLM_TENSOR_ATTN_V,   "weight", bid), {n_embd_, n_embd_v_},  skip);
        create_tensor(tn(LLM_TENSOR_ATTN_Q,   "bias",   bid), {n_embd_q_},           skip);
        create_tensor(tn(LLM_TENSOR_ATTN_K,   "bias",   bid), {n_embd_k_},           skip);
        create_tensor(tn(LLM_TENSOR_ATTN_V,   "bias",   bid), {n_embd_v_},           skip);
        return;
    }

    layer.wqkv = create_tensor(tn(LLM_TENSOR_ATTN_QKV, "weight", bid), {n_embd_, n_embd_qkv}, TENSOR_NOT_REQUIRED | TENSOR_SKIP_IF_VIRTUAL);
    if (layer.wqkv) {
        layer.wqkv_b = create_tensor(tn(LLM_TENSOR_ATTN_QKV, "bias", bid), {n_embd_qkv}, TENSOR_NOT_REQUIRED | TENSOR_SKIP_IF_VIRTUAL);
        // Fused weights may coexist with separate Q/K/V biases in legacy or custom GGUFs.
        if (!layer.wqkv_b) {
            layer.wq_b = create_tensor(tn(LLM_TENSOR_ATTN_Q, "bias", bid), {n_embd_q_}, TENSOR_NOT_REQUIRED);
            layer.wk_b = create_tensor(tn(LLM_TENSOR_ATTN_K, "bias", bid), {n_embd_k_}, TENSOR_NOT_REQUIRED);
            layer.wv_b = create_tensor(tn(LLM_TENSOR_ATTN_V, "bias", bid), {n_embd_v_}, TENSOR_NOT_REQUIRED);
        }
    } else {
        layer.wq = create_tensor(tn(LLM_TENSOR_ATTN_Q, "weight", bid), {n_embd_, n_embd_q_}, flags);
        layer.wk = create_tensor(tn(LLM_TENSOR_ATTN_K, "weight", bid), {n_embd_, n_embd_k_}, flags);
        layer.wv = create_tensor(tn(LLM_TENSOR_ATTN_V, "weight", bid), {n_embd_, n_embd_v_}, flags);
        layer.wq_b = create_tensor(tn(LLM_TENSOR_ATTN_Q, "bias", bid), {n_embd_q_}, TENSOR_NOT_REQUIRED);
        layer.wk_b = create_tensor(tn(LLM_TENSOR_ATTN_K, "bias", bid), {n_embd_k_}, TENSOR_NOT_REQUIRED);
        layer.wv_b = create_tensor(tn(LLM_TENSOR_ATTN_V, "bias", bid), {n_embd_v_}, TENSOR_NOT_REQUIRED);
    }
}

bool llama_model::mtp_rounds() const {
    if (graph_family() == LLM_ARCH_QWEN35 || graph_family() == LLM_ARCH_QWEN4EXP) {
        return true;
    }
    if (graph_family() != LLM_ARCH_QWEN35MOE) {
        return false;
    }
    static const int env = [] {
        const char * e = getenv("LLAMA_MTP_ROUNDS_MOE");
        return e != nullptr && *e ? (atoi(e) == 1 ? 1 : 0) : ggml_defaults_legacy() ? 0 : -1;
    }();
    if (env >= 0) {
        return env == 1;
    }
    const size_t il = hparams.n_layer();
    return hparams.n_layer_nextn == 1 && il > 0 && layers.size() > il &&
        layers[0].attn_norm != nullptr && layers[il].nextn.eh_proj != nullptr;
}

llama_model_base::nextn_flags_t llama_model_base::nextn_flags(llama_model_loader & ml, llm_tensor trunk_probe) const {
    int trunk = 0;
    int mtp   = 0;

    // a file without the first trunk layer is MTP-only, a file without the first NextN layer is trunk-only
    if (hparams.n_layer_nextn > 0) {
        if (ml.get_weight(tn(trunk_probe, "weight", 0).str().c_str()) == nullptr) {
            trunk = TENSOR_NOT_REQUIRED;
        }
        if (ml.get_weight(tn(LLM_TENSOR_NEXTN_EH_PROJ, "weight", hparams.n_layer()).str().c_str()) == nullptr) {
            mtp = TENSOR_NOT_REQUIRED;
        }
    }

    if (!ml.load_mtp) {
        mtp |= TENSOR_SKIP;
    }

    return { trunk, mtp };
}

void llama_model_base::load_swa_pattern(llama_model_loader & ml, uint32_t n_pattern, bool dense_first) {
    if (ml.get_arr(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN, hparams.is_swa_impl, false)) {
        return;
    }

    ml.get_key(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN, n_pattern, false);
    hparams.set_swa_pattern(n_pattern, dense_first);
}

const int32_t * llama_model_target_layer_ids(const struct llama_model * model) {
    const auto & v = model->target_layer_ids;
    return v.empty() ? nullptr : v.data();
}

uint32_t llama_model_target_layer_ids_n(const struct llama_model * model) {
    return (uint32_t) model->target_layer_ids.size();
}

// read rows [row0, row0 + n_rows) of a 2D tensor as F32
static void llama_tensor_rows_to_f32(const ggml_tensor * tensor, int64_t row0, int64_t n_rows, float * out) {
    const size_t   nelements = (size_t) n_rows * tensor->ne[0];
    const size_t   offset    = (size_t) row0 * tensor->nb[1];
    const size_t   nbytes    = ggml_row_size(tensor->type, tensor->ne[0]) * n_rows;

    if (tensor->type == GGML_TYPE_F32) {
        ggml_backend_tensor_get(tensor, out, offset, nbytes);
        return;
    }

    std::vector<uint8_t> buf(nbytes);
    ggml_backend_tensor_get(tensor, buf.data(), offset, nbytes);

    const ggml_type_traits * traits = ggml_get_type_traits(tensor->type);
    if (tensor->type == GGML_TYPE_F16) {
        ggml_fp16_to_fp32_row((const ggml_fp16_t *) buf.data(), out, nelements);
    } else if (tensor->type == GGML_TYPE_BF16) {
        ggml_bf16_to_fp32_row((const ggml_bf16_t *) buf.data(), out, nelements);
    } else if (ggml_is_quantized(tensor->type) && traits->to_float != nullptr) {
        traits->to_float(buf.data(), out, nelements);
    } else {
        GGML_ABORT("unsupported tensor type for dequantization: %s", ggml_type_name(tensor->type));
    }
}

uint32_t llama_model_get_tok_embd(const struct llama_model * model, float * out) {
    if (model->vocab.n_tokens() == 0 || model->tok_embd == nullptr) {
        return 0;
    }

    const ggml_tensor * tensor = model->tok_embd;
    const size_t nelements = ggml_nelements(tensor);
    GGML_ASSERT(nelements <= UINT32_MAX); // for the return type

    if (out == nullptr) {
        return (uint32_t) nelements;
    }

    llama_tensor_rows_to_f32(tensor, 0, tensor->ne[1], out);

    return (uint32_t) nelements;
}

uint32_t llama_model_n_tokens_delay(const struct llama_model * model) {
    return model->hparams.n_tokens_delay;
}

bool llama_model_classifier_free_guidance(const struct llama_model * model) {
    return model->hparams.classifier_free_guidance;
}

uint32_t llama_model_get_tok_embd_rows(const struct llama_model * model, const llama_token * tokens, uint32_t n_tokens, float * out) {
    if (model->vocab.n_tokens() == 0 || model->tok_embd == nullptr || tokens == nullptr || out == nullptr) {
        return 0;
    }

    const ggml_tensor * tensor = model->tok_embd;
    for (uint32_t i = 0; i < n_tokens; i++) {
        if (tokens[i] < 0 || tokens[i] >= tensor->ne[1]) {
            return 0;
        }
        llama_tensor_rows_to_f32(tensor, tokens[i], 1, out + (size_t) i * tensor->ne[0]);
    }

    return n_tokens * (uint32_t) tensor->ne[0];
}

void llama_ple_refresh_prefetch_budget(const struct llama_model * model) {
    if (model) {
        llama_ple_prefetch::refresh_budget(*model);
    }
}

bool llama_model_is_nano(const struct llama_model * model) {
    return model != nullptr && llama_arch_is_nano(model->graph_family(), model->hparams.indexer_n_head);
}

bool llama_model_nano_anon_loaded(const struct llama_model * model) {
    return model != nullptr && model->nano_og_auto;
}

bool llama_cal_get_layer_tensors(struct llama_model * model, int32_t layer_idx, std::vector<struct ggml_tensor *> & out) {
    out.clear();
    if (!model) {
        return false;
    }
    const int32_t n_layer = (int32_t) model->hparams.n_layer();
    std::unordered_set<struct ggml_tensor *> seen;
    auto push = [&](struct ggml_tensor * t) {
        if (t && seen.insert(t).second) {
            out.push_back(t);
        }
    };
    if (layer_idx == n_layer) {
        // Final norm + output head tensors.
        push(model->output_norm);
        push(model->output_norm_b);
        push(model->output);
        push(model->output_b);
        push(model->output_s);
        return !out.empty();
    }
    if (layer_idx < 0 || layer_idx >= n_layer) {
        return false;
    }
    const std::string prefix = "blk." + std::to_string(layer_idx) + ".";
    for (const auto & kv : model->tensors_by_name) {
        if (kv.first.compare(0, prefix.size(), prefix) == 0) {
            push(kv.second);
        }
    }
    return !out.empty();
}

bool llama_arch_byname() {
    const char * env = std::getenv("LLAMA_ARCH_BYNAME");
    return !(env && std::strcmp(env, "0") == 0);
}

static uint32_t llama_arch_mtp_graph_max(const std::string & arch_name) {
    const llm_arch arch = llm_arch_from_string(arch_name);
    if (arch == LLM_ARCH_UNKNOWN) {
        return 0;
    }
    try {
        const std::unique_ptr<llama_model> model(llama_model_create(arch, llama_model_default_params()));
        return model ? model->mtp_graph_max_layers() : 0;
    } catch (const std::exception &) {
        return 0; // no text model builder
    }
}

bool llama_arch_has_mtp_graph(const std::string & arch_name) {
    return llama_arch_mtp_graph_max(arch_name) > 0;
}

bool llama_arch_mtp_graph_takes(const std::string & arch_name, uint32_t n_layers) {
    return n_layers > 0 && n_layers <= llama_arch_mtp_graph_max(arch_name);
}

std::string llama_arch_graph_family(const std::string & arch_name) {
    const llm_arch arch = llm_arch_from_string(arch_name);
    if (arch == LLM_ARCH_UNKNOWN) {
        return "";
    }
    try {
        const std::unique_ptr<llama_model> model(llama_model_create(arch, llama_model_default_params()));
        return model ? llm_arch_name(model->graph_family()) : arch_name;
    } catch (const std::exception &) {
        return arch_name; // no text model builder (e.g. clip)
    }
}
