#include "common.h"
#include "log.h"
#include "ggml-backend.h"
#include "ggml.h"
#include "ggml-defaults.h"
#include "gguf.h"
#include "ggml-cpp.h"
#include "llama.h"
#include "llama-cpp.h"
#include "../src/llama-ext.h"
#include "../src/llama-b1.h"

#include <algorithm>
#include <cinttypes>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <memory>
#include <random>
#include <regex>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

static bool arch_matches(const std::string & filter, llm_arch arch) {
    if (filter.empty()) {
        return true;
    }
    return std::regex_search(llama_arch_name(arch), std::regex(filter));
}

// normalized mean squared error = mse(a, b) / mse(a, 0)
static double nmse(const std::vector<float> & a, const std::vector<float> & b) {
    GGML_ASSERT(a.size() == b.size());
    double mse_a_b = 0.0;
    double mse_a_0 = 0.0;

    for (size_t i = 0; i < a.size(); i++) {
        float a_i = a[i];
        float b_i = b[i];

        mse_a_b += (a_i - b_i) * (a_i - b_i);
        mse_a_0 += a_i * a_i;
    }

    return mse_a_b / mse_a_0;
}

struct tensor_data_params {
    size_t seed;
    float  stdev;
    bool   pos_invariant; // remove the dependency on the absolute position where weights allow it
};

// fills the values of one tensor, the name carries whatever the property needs
typedef void (*tensor_filler)(std::vector<float> & dst, const char * name, const tensor_data_params & params);

// a pool of normal draws, generated once and reused for every model
static std::vector<float> g_normal_pool;
static const size_t NORMAL_POOL_SIZE = 16 * 1024 * 1024;

// fill the pool once; each tensor copies a slice of it
static void init_normal_pool(const size_t seed, const float stdev) {
    g_normal_pool.resize(NORMAL_POOL_SIZE);
    std::mt19937 gen(seed);
    std::normal_distribution<float> dist(0.0f, stdev);
    for (float & v : g_normal_pool) {
        v = dist(gen);
    }
}

// a normal draw keyed on a name, so that tensors which share a draw ask for the same key
static void fill_normal(std::vector<float> & dst, const char * key, const tensor_data_params &) {
    const size_t n = dst.size();
    const size_t pool_size = g_normal_pool.size();
    const size_t start = std::hash<std::string>{}(key) % pool_size;

    // copy a cyclic slice of the pool, so a tensor larger than the pool still fills
    size_t i = 0;
    size_t pos = start;
    while (i < n) {
        const size_t chunk = std::min(pool_size - pos, n - i);
        std::memcpy(dst.data() + i, g_normal_pool.data() + pos, chunk * sizeof(float));
        i += chunk;
        pos = 0;
    }
}

// Mamba A must be negative (state decay)
static void fill_ssm_a(std::vector<float> & dst, const char * name, const tensor_data_params & params) {
    fill_normal(dst, name, params);
    for (float & v : dst) {
        v = -fabsf(v);
    }
}

// RoPE factors divide the frequencies, a value close to 0 gives angles too large for F32 sin/cos to stay accurate
static void fill_rope_factors(std::vector<float> & dst, const char * name, const tensor_data_params & params) {
    fill_normal(dst, name, params);
    for (float & v : dst) {
        v = 1.0f + fabsf(v);
    }
}

// FFN act scales divide the activation, a value close to 0 overflows the F16 staging of the Metal mul-mat kernel
static void fill_ffn_act(std::vector<float> & dst, const char * name, const tensor_data_params & params) {
    fill_normal(dst, name, params);
    for (float & v : dst) {
        v = copysignf(1.0f + fabsf(v), v);
    }
}

// a norm preserving residual gate holds alpha^2 + beta^2 == 1, and the conversion resolves both from one raw weight
// the alpha and the beta of a block share that weight, so the key drops the suffix and keeps the block
static void fill_resid_gate(std::vector<float> & dst, const char * name, const tensor_data_params & params) {
    const char * suffix = strstr(name, "_resid_");
    const bool is_beta = strstr(suffix, "_resid_beta") != nullptr;
    fill_normal(dst, std::string(name, suffix - name).c_str(), params);
    for (float & v : dst) {
        const float beta = 1.0f / (1.0f + expf(-v));
        v = is_beta ? beta : sqrtf(1.0f - beta*beta);
    }
}

// a random router bias can tie within the noise between the backends, a ramp keeps the top-k selection the same
static void fill_exp_probs_b(std::vector<float> & dst, const char *, const tensor_data_params &) {
    for (size_t i = 0; i < dst.size(); i++) {
        dst[i] = 2.0f*i;
    }
}

// SSMax scales Q by s * log(pos + 1) + b, a zero slope keeps it constant
static void fill_ssmax_s(std::vector<float> & dst, const char * name, const tensor_data_params & params) {
    if (params.pos_invariant) {
        std::fill(dst.begin(), dst.end(), 0.0f);
    } else {
        fill_normal(dst, name, params);
    }
}

// a tensor whose values hold a property of their own, matched on a substring of its name, first match wins
static const struct { const char * match; tensor_filler fill; } TENSOR_FILLERS[] = {
    { "ssmax.weight", fill_ssmax_s      },
    { "ssm_a",        fill_ssm_a        },
    { "_resid_",      fill_resid_gate   },
    { "exp_probs_b",  fill_exp_probs_b  },
    { "ffn.act",      fill_ffn_act      },
    { "rope_freqs",   fill_rope_factors },
    { "rope_factors", fill_rope_factors },
};

static void set_tensor_data(struct ggml_tensor * tensor, void * userdata) {
    const tensor_data_params & params = *(const tensor_data_params *) userdata;

    tensor_filler fill = fill_normal;
    for (const auto & filler : TENSOR_FILLERS) {
        if (strstr(tensor->name, filler.match) != nullptr) {
            fill = filler.fill;
            break;
        }
    }

    std::vector<float> tmp(ggml_nelements(tensor));
    fill(tmp, tensor->name, params);

    if (tensor->type == GGML_TYPE_F32) {
        ggml_backend_tensor_set(tensor, tmp.data(), 0, ggml_nbytes(tensor));
    } else if (tensor->type == GGML_TYPE_F16) {
        std::vector<ggml_fp16_t> tmp16(tmp.size());
        for (size_t i = 0; i < tmp.size(); i++) {
            tmp16[i] = ggml_fp32_to_fp16(tmp[i]);
        }
        ggml_backend_tensor_set(tensor, tmp16.data(), 0, ggml_nbytes(tensor));
    } else {
        GGML_ABORT("fatal error");
    }
}

static void usage(char ** argv) {
    LOG("Usage: %s [options]\n\n", argv[0]);
    LOG("Options:\n");
    LOG("  -a, --arch <arch|regex>  Run only matching LLM architectures (default: all supported)\n");
    LOG("  -s, --seed <seed>        Set the random seed for tensor initialization and token generation\n");
    LOG("  -d, --stdev <stdev>      Set the standard deviation of the tensor initialization distribution (default: 0.1f)\n");
    LOG("  -o, --out <dir>          Save generated test models to <dir> instead of running backend tests\n");
    LOG("  -v <N>                   Set log verbosity level\n");
    LOG("  -b, --backend <backend>  Run only on the given backend device\n");
    LOG("  --kv-shift               Check K-shift against a decode at the shifted positions (CPU only)\n");
    LOG("  --b1                     Check the layer-major prompt order (LLAMA_B1) against the normal one (CPU only)\n");
    LOG("  --ckpt-restore           Check checkpoint reuse and save/erase/restore against a cold read, bit for bit (CPU only)\n");
    LOG("  -h, --help               Show this help message\n\n");
    LOG("Examples:\n");
    LOG("  %s\n", argv[0]);
    LOG("  %s -a qwen35moe\n", argv[0]);
    LOG("  %s -a deepseek4 -o tests/test-models/\n", argv[0]);
    LOG("  %s -a cohere2moe -v 5\n", argv[0]);
}

static std::vector<llama_token> get_tokens(const uint32_t n_tokens, const uint32_t n_vocab, const size_t seed){
    std::mt19937 gen(seed);
    std::uniform_int_distribution<> dis(0, n_vocab - 1);
    std::vector<llama_token> ret;
    ret.reserve(n_tokens);
    for (uint32_t i = 0; i < n_tokens; i++) {
        ret.push_back(dis(gen));
    }
    return ret;
}

// MoE archs that are also tested with the experts in host memory
static bool host_experts_test(const llm_arch arch) {
    switch (arch) {
        case LLM_ARCH_DEEPSEEK2:
            return true;
        default:
            return false;
    }
}

// writes arch-resolved GGUF keys into the fixture context, the test-side equivalent of llama_model_saver
struct kv_writer {
    struct gguf_context * gguf_ctx;
    const llm_arch        arch;

    kv_writer(enum llm_arch arch, struct gguf_context * gguf_ctx) : gguf_ctx(gguf_ctx), arch(arch) {}

    void add_kv(enum llm_kv key, uint32_t     value) { gguf_set_val_u32 (gguf_ctx, llama_arch_kv_name(arch, key).c_str(), value); }
    void add_kv(enum llm_kv key, int32_t      value) { gguf_set_val_i32 (gguf_ctx, llama_arch_kv_name(arch, key).c_str(), value); }
    void add_kv(enum llm_kv key, uint64_t     value) { gguf_set_val_u64 (gguf_ctx, llama_arch_kv_name(arch, key).c_str(), value); }
    void add_kv(enum llm_kv key, float        value) { gguf_set_val_f32 (gguf_ctx, llama_arch_kv_name(arch, key).c_str(), value); }
    void add_kv(enum llm_kv key, bool         value) { gguf_set_val_bool(gguf_ctx, llama_arch_kv_name(arch, key).c_str(), value); }
    void add_kv(enum llm_kv key, const char * value) { gguf_set_val_str (gguf_ctx, llama_arch_kv_name(arch, key).c_str(), value); }

    template <typename T>
    void add_kv(enum llm_kv key, const std::vector<T> & value) {
        if (value.empty()) {
            return;
        }
        if (std::is_same<T, uint32_t>::value) {
            gguf_set_arr_data(gguf_ctx, llama_arch_kv_name(arch, key).c_str(), GGUF_TYPE_UINT32, value.data(), value.size());
        } else if (std::is_same<T, int32_t>::value) {
            gguf_set_arr_data(gguf_ctx, llama_arch_kv_name(arch, key).c_str(), GGUF_TYPE_INT32, value.data(), value.size());
        } else if (std::is_same<T, uint64_t>::value) {
            gguf_set_arr_data(gguf_ctx, llama_arch_kv_name(arch, key).c_str(), GGUF_TYPE_UINT64, value.data(), value.size());
        } else if (std::is_same<T, float>::value) {
            gguf_set_arr_data(gguf_ctx, llama_arch_kv_name(arch, key).c_str(), GGUF_TYPE_FLOAT32, value.data(), value.size());
        } else {
            GGML_ABORT("fatal error");
        }
    }

    void add_kv(enum llm_kv key, const std::vector<std::string> & value) {
        std::vector<const char *> tmp(value.size());
        for (size_t i = 0; i < value.size(); ++i) {
            tmp[i] = value[i].c_str();
        }
        gguf_set_arr_str(gguf_ctx, llama_arch_kv_name(arch, key).c_str(), tmp.data(), tmp.size());
    }
};

static gguf_context_ptr get_gguf_ctx(const llm_arch arch, const bool moe, const uint32_t n_layer_min = 0) {
    gguf_context_ptr ret(gguf_init_empty());
    kv_writer ms(arch, ret.get());
    const uint32_t n_ctx = 256;

    uint32_t n_vocab = 128;
    uint32_t n_embd  = 256;
    uint32_t n_head  = 2;
    uint32_t n_ff    = 384;
    uint32_t n_layer = 2;
    if (arch == LLM_ARCH_LLAMA4) {
        n_layer = 4; // hparams.n_no_rope_layer_step is hard-coded to 4
    } else if (arch == LLM_ARCH_MAION_CODER) {
        n_head = 4;
        n_layer = 4; // dense and MoE layers, each with local and full attention
    } else if (arch == LLM_ARCH_GEMMA4) {
        // TODO: expand coverage to both GQA and MQA (see https://github.com/ggml-org/llama.cpp/pull/31401#pullrequestreview-5710165130)
        n_head = 4;
        n_layer = 10; // last 5 layers reuse KV, both SWA and full attention
    } else if (arch == LLM_ARCH_GEMMA3N) {
        n_embd = 64;
        n_head = 1;
        n_ff   = 96;
        n_layer = 22; // hparams.n_layer_kv_from_start = 20 is hardcoded
    } else if (arch == LLM_ARCH_LFM3) {
        n_layer = 3;
    } else if (arch == LLM_ARCH_DEEPSEEK4) {
        // head size 64 so that GPU flash attention kernels support the model
        n_embd  = 512;
        n_head  = 8;
        n_ff    = 1024;
        n_layer = 4;
    } else if (arch == LLM_ARCH_DEEPSEEK41) {
        // window-only, Engram, ratio-2 and ratio-1 sources, top-k reuse and a candidate-masked index layer
        n_embd  = 512;
        n_head  = 8;
        n_ff    = 1024;
        n_layer = 6;
    } else if (arch == LLM_ARCH_STEP35 || arch == LLM_ARCH_LAGUNA) {
        n_embd = 160; // exercise per-head tensor split granularity with head size 80
    } else if (arch == LLM_ARCH_QWEN3 || arch == LLM_ARCH_MUSE_GLIMMER || arch == LLM_ARCH_AFMOE || arch == LLM_ARCH_RICURSIVE) {
        n_head = 4;
    } else if (arch == LLM_ARCH_LIMITE) {
        n_head  = 4;
        n_layer = 4; // dense connections on the last two layers
    } else if (arch == LLM_ARCH_DEEPSEEK2
            || arch == LLM_ARCH_DEEPSEEK32
            || arch == LLM_ARCH_GLM_DSA
            || arch == LLM_ARCH_DOTS3NOTE
            || arch == LLM_ARCH_KIMI_LINEAR
            || arch == LLM_ARCH_BAILINGMOE3
            || arch == LLM_ARCH_KIMI_K3
            || arch == LLM_ARCH_KIMI_K31
            || arch == LLM_ARCH_MISTRAL4
            || arch == LLM_ARCH_MISTRAL_LARGE4
            || arch == LLM_ARCH_HY_V4
            || arch == LLM_ARCH_XING4_0) {
        n_embd = 128;
        n_head = 1;
        n_ff   = 192;
        if (arch == LLM_ARCH_MISTRAL_LARGE4) {
            n_layer = 4; // cover NoPE, shared indexer and KV sharing layers
        }
    } else if (arch == LLM_ARCH_GLM5_NEXT) {
        // several heads so that -sm tensor can split them and the MLA flash attention has GQA > 1
        n_embd = 128;
        n_head = 16;
        n_ff   = 192;
    } else if (arch == LLM_ARCH_NEMOTRON_H || arch == LLM_ARCH_NEMOTRON_H_MOE) {
        n_layer = 3;
    } else if (arch == LLM_ARCH_METIS16) {
        n_layer = 4; // 2 passes over 2 physical layers, one attention and one Mamba-2
    } else if (arch == LLM_ARCH_CHAMELEON) {
        n_vocab = 10240;
    } else if (arch == LLM_ARCH_QWEN3TTS) {
        //n_vocab = 4096; // must be >= the hard-coded codec head size (3072)
        n_vocab = 3072; // TODO: should be 4096, but user code cannot get `n_vocab_out` yet [TAG_LLAMA_N_VOCAB_OUT]
    } else if (arch == LLM_ARCH_HRM_TEXT) {
        n_layer = 6; // 1 layer per stack x 2 h-cycles x (2 l-cycles + 1) cache slots
    } else if (arch == LLM_ARCH_INKLING2 || arch == LLM_ARCH_INKLING2_LOOP) {
        n_embd  = 128;
        n_head  = 4;
        n_ff    = 24;
        n_layer = 3;
    }

    uint32_t n_head_kv = n_head;
    if (arch == LLM_ARCH_QWEN3) {
        n_head_kv = 1; // MQA coverage
    } else if (arch == LLM_ARCH_MUSE_GLIMMER || arch == LLM_ARCH_MUSE_SPARK || arch == LLM_ARCH_AFMOE || arch == LLM_ARCH_MAION_CODER ||
            arch == LLM_ARCH_KOLIBRI1 || arch == LLM_ARCH_LIMITE || arch == LLM_ARCH_GEMMA4 || arch == LLM_ARCH_RICURSIVE) {
        n_head_kv = 2; // GQA coverage
    }
    if (arch == LLM_ARCH_BEAM) {
        n_head    = 4;
        n_head_kv = 2;
        n_layer   = 4;
    }
    n_layer = std::max(n_layer, n_layer_min);
    // generated-model shape overrides (default unset = unchanged): wider heads for caches that need 128/256/512-channel
    // heads (SJ-KVaRN), used by the erase/restore exactness repro (--ckpt-restore)
    if (const char * e = getenv("TEST_ARCHS_N_EMBD")) { n_embd  = (uint32_t) atoi(e); }
    if (const char * e = getenv("TEST_ARCHS_N_HEAD")) { n_head  = (uint32_t) atoi(e); n_head_kv = std::min(n_head_kv, n_head); }
    const uint32_t n_embd_head = n_embd / n_head;

    ms.add_kv(LLM_KV_GENERAL_ARCHITECTURE,      llama_arch_name(arch));
    ms.add_kv(LLM_KV_VOCAB_SIZE,                n_vocab);
    ms.add_kv(LLM_KV_CONTEXT_LENGTH,            n_ctx);
    ms.add_kv(LLM_KV_EMBEDDING_LENGTH,          n_embd);
    ms.add_kv(LLM_KV_FEATURES_LENGTH,           n_embd);
    ms.add_kv(LLM_KV_BLOCK_COUNT,               n_layer);
    ms.add_kv(LLM_KV_LEADING_DENSE_BLOCK_COUNT, uint32_t(1));

    if (arch == LLM_ARCH_K2_HORIZON) {
        ms.add_kv(LLM_KV_ROPE_SCALING_YARN_BETA_FAST, 128.0f);
        ms.add_kv(LLM_KV_ROPE_SCALING_YARN_BETA_SLOW,   4.0f);
    }

    if (arch == LLM_ARCH_NEMOTRON_H || arch == LLM_ARCH_NEMOTRON_H_MOE) {
        std::vector<uint32_t> n_ff_per_layer;
        n_ff_per_layer.reserve(n_layer);
        for (uint32_t il = 0; il < n_layer; il++) {
            n_ff_per_layer.push_back(il <= 1 ? 0 : n_ff);
        }
        ms.add_kv(LLM_KV_FEED_FORWARD_LENGTH, n_ff_per_layer);
    } else {
        ms.add_kv(LLM_KV_FEED_FORWARD_LENGTH, n_ff);
    }

    ms.add_kv(LLM_KV_USE_PARALLEL_RESIDUAL,   false);
    ms.add_kv(LLM_KV_LOGIT_SCALE,             1.0f);
    ms.add_kv(LLM_KV_TIME_MIX_EXTRA_DIM,      uint32_t(64));
    ms.add_kv(LLM_KV_TIME_DECAY_EXTRA_DIM,    uint32_t(128));
    ms.add_kv(LLM_KV_FULL_ATTENTION_INTERVAL, uint32_t(2));

    if (arch == LLM_ARCH_PLAMO2 || arch == LLM_ARCH_JAMBA || arch == LLM_ARCH_NEMOTRON_H || arch == LLM_ARCH_NEMOTRON_H_MOE ||
            arch == LLM_ARCH_GRANITE_HYBRID || arch == LLM_ARCH_LFM2 || arch == LLM_ARCH_LFM2MOE || arch == LLM_ARCH_LFM3 ||
            arch == LLM_ARCH_KIMI_LINEAR || arch == LLM_ARCH_BAILINGMOE3 || arch == LLM_ARCH_KIMI_K3 || arch == LLM_ARCH_KIMI_K31 ||
            arch == LLM_ARCH_GLM5_NEXT
            ) {
        GGML_ASSERT(n_layer >= 2);
        std::vector<uint32_t> n_head_per_layer;
        n_head_per_layer.reserve(n_layer);
        for (uint32_t il = 0; il < n_layer; il++) {
            n_head_per_layer.push_back(il == 1 ? 0 : n_head);
        }
        // GLM5 next KDA heads come from the uniform head count, only head_count_kv is per layer.
        if (arch == LLM_ARCH_GLM5_NEXT) {
            ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT, n_head);
            // the MLA cache holds one latent head
            for (uint32_t & n : n_head_per_layer) {
                n = std::min(n, uint32_t(1));
            }
        } else {
            ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT, n_head_per_layer);
        }
        ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT_KV, n_head_per_layer);
    } else if (arch == LLM_ARCH_METIS16) {
        // the layer types repeat in every pass
        std::vector<uint32_t> n_head_kv_per_layer;
        n_head_kv_per_layer.reserve(n_layer);
        for (uint32_t il = 0; il < n_layer; il++) {
            n_head_kv_per_layer.push_back(il % 2 == 0 ? n_head_kv : 0);
        }
        ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT, n_head);
        ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT_KV, n_head_kv_per_layer);
    } else {
        ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT, n_head);
        ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT_KV, (arch == LLM_ARCH_DEEPSEEK4 || arch == LLM_ARCH_DEEPSEEK41) ? uint32_t(1) : n_head_kv);
    }

    ms.add_kv(LLM_KV_ATTENTION_MAX_ALIBI_BIAS, 8.0f);
    if (arch == LLM_ARCH_DEEPSEEK4 || arch == LLM_ARCH_DEEPSEEK41) {
        ms.add_kv(LLM_KV_ATTENTION_KEY_LENGTH,   n_embd_head);
        ms.add_kv(LLM_KV_ATTENTION_VALUE_LENGTH, n_embd_head);
        ms.add_kv(LLM_KV_ROPE_DIMENSION_COUNT,   n_embd_head/2);
    } else if (arch == LLM_ARCH_DEEPSEEK2
            || arch == LLM_ARCH_DEEPSEEK32
            || arch == LLM_ARCH_GLM_DSA
            || arch == LLM_ARCH_DOTS3NOTE
            || arch == LLM_ARCH_KIMI_LINEAR
            || arch == LLM_ARCH_BAILINGMOE3
            || arch == LLM_ARCH_KIMI_K3
            || arch == LLM_ARCH_KIMI_K31
            || arch == LLM_ARCH_GLM5_NEXT
            || arch == LLM_ARCH_HY_V4
            || arch == LLM_ARCH_MISTRAL4
            || arch == LLM_ARCH_MISTRAL_LARGE4
            || arch == LLM_ARCH_XING4_0) {
        // GLM5 next MLA is nope only, the cache row is the compressed latent alone.
        ms.add_kv(LLM_KV_ATTENTION_KEY_LENGTH,       arch == LLM_ARCH_GLM5_NEXT ? uint32_t(512) : uint32_t(576));
        ms.add_kv(LLM_KV_ATTENTION_VALUE_LENGTH,     uint32_t(512));
        ms.add_kv(LLM_KV_ROPE_DIMENSION_COUNT,       arch == LLM_ARCH_GLM5_NEXT ? uint32_t(0) : uint32_t(64));
        ms.add_kv(LLM_KV_ATTENTION_KEY_LENGTH_MLA,   uint32_t(192));
        ms.add_kv(LLM_KV_ATTENTION_VALUE_LENGTH_MLA, uint32_t(128));
        if (arch == LLM_ARCH_DOTS3NOTE) {
            // SWA layers reuse the same MLA geometry as the full layers in this fixture
            ms.add_kv(LLM_KV_ATTENTION_KV_LORA_RANK_SWA,     uint32_t(512));
            ms.add_kv(LLM_KV_ATTENTION_KEY_LENGTH_SWA,       uint32_t(576));
            ms.add_kv(LLM_KV_ATTENTION_VALUE_LENGTH_SWA,     uint32_t(512));
            ms.add_kv(LLM_KV_ATTENTION_KEY_LENGTH_MLA_SWA,   uint32_t(192));
            ms.add_kv(LLM_KV_ATTENTION_VALUE_LENGTH_MLA_SWA, uint32_t(128));
            ms.add_kv(LLM_KV_ROPE_FREQ_BASE_SWA,             10000.0f);
            // indexer on the full-attention layers (inverse of the swa pattern)
            std::vector<uint32_t> indexer_types;
            indexer_types.reserve(n_layer);
            for (uint32_t il = 0; il < n_layer; il++) {
                indexer_types.push_back(il % 2 ? 0 : 1);
            }
            ms.add_kv(LLM_KV_ATTENTION_INDEXER_TYPES, indexer_types);
        }
    } else if (arch == LLM_ARCH_MINIMAX_M3) {
        // partial rotary: n_rot must not exceed the indexer key length (64)
        ms.add_kv(LLM_KV_ROPE_DIMENSION_COUNT,       uint32_t(64));
    }
    if (arch == LLM_ARCH_SENSENOVA_U1) {
        ms.add_kv(LLM_KV_ROPE_FREQ_BASE_SPATIAL, 10000.0f);
    }

    if (arch == LLM_ARCH_XING4_0) {
        // Manifold-Constrained Hyper-Connections (MHC) multi-residual-stream blocks
        ms.add_kv(LLM_KV_HYPER_CONNECTION_COUNT,               uint32_t(4));
        ms.add_kv(LLM_KV_HYPER_CONNECTION_SINKHORN_ITERATIONS, uint32_t(20));
        ms.add_kv(LLM_KV_HYPER_CONNECTION_EPSILON,             1e-6f);
    }
    ms.add_kv(LLM_KV_ATTENTION_CLAMP_KQV,              1.0f);
    ms.add_kv(LLM_KV_ATTENTION_LAYERNORM_EPS,          1e-5f);
    ms.add_kv(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS,      1e-5f);
    ms.add_kv(LLM_KV_ATTENTION_GROUPNORM_EPS,          1e-5f);
    ms.add_kv(LLM_KV_ATTENTION_GROUPNORM_GROUPS,       uint32_t(8));
    ms.add_kv(LLM_KV_ATTENTION_Q_LORA_RANK,            (arch == LLM_ARCH_DEEPSEEK4 || arch == LLM_ARCH_DEEPSEEK41) ? uint32_t(64) : uint32_t(512));
    ms.add_kv(LLM_KV_ATTENTION_KV_LORA_RANK,           uint32_t(512));
    ms.add_kv(LLM_KV_ATTENTION_RELATIVE_BUCKETS_COUNT, uint32_t(8));
    // Inkling 2: the window equals the relative-bias extent as in every released file (1024 / 1024). The dummy also gets
    // the optional shared attn_norm on its full-attention layers, which then size their bias table by the window
    // (models/inkling2.cpp n_extent); a window != extent gives those layers a table the INKREL split does not take
    ms.add_kv(LLM_KV_ATTENTION_SLIDING_WINDOW,         (arch == LLM_ARCH_INKLING2 || arch == LLM_ARCH_INKLING2_LOOP) ? uint32_t(16) : n_ctx/8);

    if (arch == LLM_ARCH_MAION_CODER) {
        ms.add_kv(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN, std::vector<uint32_t>{1, 1, 0, 0});
    } else if (arch == LLM_ARCH_GEMMA4) {
        ms.add_kv(LLM_KV_EMBEDDING_LENGTH_PER_LAYER,      n_embd/2);
        ms.add_kv(LLM_KV_ATTENTION_SHARED_KV_LAYERS,      uint32_t(5));
        ms.add_kv(LLM_KV_ATTENTION_KEY_LENGTH_SWA,        n_embd_head);
        ms.add_kv(LLM_KV_ATTENTION_VALUE_LENGTH_SWA,      n_embd_head);
        ms.add_kv(LLM_KV_ROPE_FREQ_BASE_SWA,              10000.0f);
        // SWA pattern: every 5th layer is full attention (matches E2B layer_types)
        std::vector<uint32_t> pattern;
        pattern.reserve(n_layer);
        for (uint32_t il = 0; il < n_layer; il++) {
            pattern.push_back((il + 1) % 5 != 0);
        }
        ms.add_kv(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN, pattern);
    } else if (arch == LLM_ARCH_COHERE2MOE || arch == LLM_ARCH_MIMO2 || arch == LLM_ARCH_STEP35 || arch == LLM_ARCH_SPARK2_5 ||
            arch == LLM_ARCH_MUSE_GLIMMER || arch == LLM_ARCH_MUSE_SPARK || arch == LLM_ARCH_GRANITE_SWA || arch == LLM_ARCH_DOTS3NOTE ||
            arch == LLM_ARCH_KOLIBRI1 || arch == LLM_ARCH_MAPLE || arch == LLM_ARCH_FLINT || arch == LLM_ARCH_BEAM || arch == LLM_ARCH_RICURSIVE) {
        std::vector<uint32_t> pattern;
        pattern.reserve(n_layer);
        for (uint32_t il = 0; il < n_layer; il++) {
            pattern.push_back(il % 2);
        }
        ms.add_kv(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN, pattern);
        if (arch == LLM_ARCH_FLINT) {
            ms.add_kv(LLM_KV_ATTENTION_ROPE_PATTERN, pattern);
        }
    } else if (arch == LLM_ARCH_LFM3) {
        ms.add_kv(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN, std::vector<uint32_t>({0, 0, 1}));
        ms.add_kv(LLM_KV_ROPE_FREQ_BASE_SWA,               10000.0f);
    } else {
        ms.add_kv(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN, uint32_t(2));
    }

    if (arch == LLM_ARCH_MUSE_SPARK) {
        ms.add_kv(LLM_KV_POST_NORM_EPS,           1e-5f);
        ms.add_kv(LLM_KV_ROPE_FREQ_BASE_SWA,      10000.0f);
        ms.add_kv(LLM_KV_FINAL_LOGIT_SOFTCAPPING, 30.0f);
        ms.add_kv(LLM_KV_MOE_LATENT_SIZE,         n_embd/2);
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_SCALE,    1.0f);
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_NORM,     true);
    }

    if (arch == LLM_ARCH_BIENENELFE1 || arch == LLM_ARCH_LIMITE) {
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_NORM, false);
    }

    // MSA requires one indexer head per GQA (KV) head, unlike the DSA archs where the
    // indexer head count is independent of the main attention head count.
    if (arch == LLM_ARCH_QWEN4EXP || arch == LLM_ARCH_GLM5_NEXT) {
        ms.add_kv(LLM_KV_HYPER_CONNECTION_COUNT,    uint32_t(4));
        ms.add_kv(LLM_KV_HYPER_CONNECTION_SINKHORN_ITERATIONS, uint32_t(2));
        ms.add_kv(LLM_KV_HYPER_CONNECTION_EPSILON,  1.0e-6f);
        ms.add_kv(LLM_KV_HYPER_CONNECTION_LOW_RANK, uint32_t(8));
        // without this the QSA layers fall back to dense and go uncovered
        ms.add_kv(LLM_KV_ATTENTION_COMPRESS_RATIOS, std::vector<uint32_t>(n_layer, 4));

        // has_cell_ext() needs ple_n_heads here: the indexer cache serializes no ext without it
        const uint32_t ple_ngram_size      = 3;
        const uint32_t ple_heads_per_ngram = 2;
        const uint32_t ple_n_heads         = (ple_ngram_size - 1)*ple_heads_per_ngram;
        GGML_ASSERT(n_embd % ple_n_heads == 0);
        const uint32_t ple_head_dim = n_embd/ple_n_heads;

        std::vector<uint64_t> ple_head_offsets(ple_n_heads);
        std::vector<uint64_t> ple_head_vocab_sizes(ple_n_heads, n_vocab);
        for (uint32_t h = 0; h < ple_n_heads; h++) {
            ple_head_offsets[h] = uint64_t(h)*n_vocab;
        }

        // the PLE history lives in the recurrent cache, so it must sit on a linear attention layer
        ms.add_kv(LLM_KV_PLE_LAYERS,                  std::vector<uint32_t>({ 0 }));
        ms.add_kv(LLM_KV_PLE_NGRAM_SIZE,              ple_ngram_size);
        ms.add_kv(LLM_KV_PLE_HEADS_PER_NGRAM,         ple_heads_per_ngram);
        ms.add_kv(LLM_KV_PLE_CONV_KERNEL,             uint32_t(4));
        ms.add_kv(LLM_KV_PLE_EOS_TOKEN_ID,            uint32_t(0));
        ms.add_kv(LLM_KV_EMBEDDING_LENGTH_PER_LAYER,  ple_head_dim);
        ms.add_kv(LLM_KV_PLE_LAYER_MULTIPLIERS,       std::vector<uint64_t>({ 1, 3, 5 }));
        ms.add_kv(LLM_KV_PLE_HEAD_OFFSETS,            ple_head_offsets);
        ms.add_kv(LLM_KV_PLE_HEAD_VOCAB_SIZES,        ple_head_vocab_sizes);
    }

    // minimax-m3 keeps one indexer head per GQA head; the rest use a fixed 64 to match the fused
    ms.add_kv(LLM_KV_ATTENTION_INDEXER_HEAD_COUNT,   arch == LLM_ARCH_MINIMAX_M3 || arch == LLM_ARCH_DEEPSEEK4 ? n_head : uint32_t(64));
    // qwen4exp ropes indexer keys with the main rotary width, so its head can't be < n_rot
    ms.add_kv(LLM_KV_ATTENTION_INDEXER_KEY_LENGTH,
              arch == LLM_ARCH_QWEN4EXP ? n_embd_head : uint32_t(128));

    // note: using a realistic top-k here makes the results unstable and hard to match between CPU and GPU
    //       a large value makes things deterministic since all data is selected by the indexer
    //ms.add_kv(LLM_KV_ATTENTION_INDEXER_TOP_K,        uint32_t(8));
    ms.add_kv(LLM_KV_ATTENTION_INDEXER_TOP_K,        uint32_t(131072));

    ms.add_kv(LLM_KV_ATTENTION_INDEXER_BLOCK_SIZE,   uint32_t(4));
    ms.add_kv(LLM_KV_ATTENTION_INDEXER_KPOOL,        uint32_t(4));
    ms.add_kv(LLM_KV_ATTENTION_INDEXER_KPOOL_SELECT_TAIL, true);
    ms.add_kv(LLM_KV_ATTENTION_INDEXER_LOCAL_BLOCKS, uint32_t(1));
    // mrope sections count rope pairs; Ling 3.0 VL files carry [t, h, w] sections
    // summing to n_rot / 2 (n_rot is 64 in this fixture)
    if (arch == LLM_ARCH_BAILINGMOE3) {
        ms.add_kv(LLM_KV_ROPE_DIMENSION_SECTIONS, std::vector<uint32_t>({8, 12, 12, 0}));
    } else {
        ms.add_kv(LLM_KV_ROPE_DIMENSION_SECTIONS, std::vector<uint32_t>({n_embd_head/4, n_embd_head/4, n_embd_head/4, n_embd_head/4}));
    }

    if (arch == LLM_ARCH_HY_V4) {
        ms.add_kv(LLM_KV_HYPER_CONNECTION_COUNT,     uint32_t(4));
        ms.add_kv(LLM_KV_HYPER_CONNECTION_EPSILON,   1.0e-6f);
        ms.add_kv(LLM_KV_HYPER_CONNECTION_MAGNITUDE, 2.0f);
        ms.add_kv(LLM_KV_SWIGLU_CLAMP_EXP,           10.0f);
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_SCALE,       1.0f);
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_NORM,        true);
        // layer 0 must own an indexer, the odd layers share it
        std::vector<uint32_t> indexer_types;
        indexer_types.reserve(n_layer);
        for (uint32_t il = 0; il < n_layer; il++) {
            indexer_types.push_back(il % 2 ? 0 : 1);
        }
        ms.add_kv(LLM_KV_ATTENTION_INDEXER_TYPES, indexer_types);
    }

    if (arch == LLM_ARCH_MISTRAL_LARGE4) {
        // layer 3 reads the KV cache of layer 2, both are NoPE
        ms.add_kv(LLM_KV_ATTENTION_ROPE_PATTERN,     std::vector<uint32_t>({1, 1, 0, 0}));
        ms.add_kv(LLM_KV_ATTENTION_INDEXER_TYPES,    std::vector<uint32_t>({1, 0, 1, 1}));
        ms.add_kv(LLM_KV_ATTENTION_KV_SOURCE_MAP,    std::vector<uint32_t>({0, 1, 2, 2}));
        ms.add_kv(LLM_KV_FINAL_LOGIT_SOFTCAPPING,    30.0f);
    }

    if (arch == LLM_ARCH_DEEPSEEK4) {
        ms.add_kv(LLM_KV_ATTENTION_OUTPUT_GROUP_COUNT,          uint32_t(8));
        ms.add_kv(LLM_KV_ATTENTION_OUTPUT_LORA_RANK,            uint32_t(32));
        ms.add_kv(LLM_KV_ATTENTION_COMPRESS_RATIOS,             std::vector<uint32_t>({0, 0, 4, 128}));
        ms.add_kv(LLM_KV_ATTENTION_COMPRESS_ROPE_FREQ_BASE,     160000.0f);
        ms.add_kv(LLM_KV_HYPER_CONNECTION_COUNT,                uint32_t(4));
        ms.add_kv(LLM_KV_HYPER_CONNECTION_SINKHORN_ITERATIONS,  uint32_t(2));
        ms.add_kv(LLM_KV_HYPER_CONNECTION_EPSILON,              1.0e-6f);
        ms.add_kv(LLM_KV_HASH_LAYER_COUNT,                      uint32_t(0));
        ms.add_kv(LLM_KV_SWIGLU_CLAMP_EXP,                      10.0f);
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_SCALE,                  1.0f);
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_NORM,                   true);
    }

    if (arch == LLM_ARCH_DEEPSEEK41) {
        ms.add_kv(LLM_KV_ATTENTION_OUTPUT_GROUP_COUNT,          uint32_t(8));
        ms.add_kv(LLM_KV_ATTENTION_OUTPUT_LORA_RANK,            uint32_t(32));
        ms.add_kv(LLM_KV_ATTENTION_COMPRESS_RATIOS,             std::vector<uint32_t>({0, 0, 2, 2, 1, 1}));
        ms.add_kv(LLM_KV_ATTENTION_COMPRESS_ROPE_FREQ_BASE,     160000.0f);
        ms.add_kv(LLM_KV_ATTENTION_KV_SOURCE_LAYERS,            std::vector<uint32_t>({2, 4}));
        ms.add_kv(LLM_KV_ATTENTION_INDEXER_SOURCE_LAYERS,       std::vector<uint32_t>({2, 4, 5}));
        ms.add_kv(LLM_KV_ATTENTION_INDEXER_CANDIDATE_SOURCE_LAYER, int32_t(4));
        ms.add_kv(LLM_KV_ATTENTION_INDEXER_CANDIDATE_TOP_K_BLOCKS, uint32_t(4096));
        ms.add_kv(LLM_KV_ATTENTION_INDEXER_CANDIDATE_BLOCK_SIZE,   uint32_t(4));
        ms.add_kv(LLM_KV_HYPER_CONNECTION_COUNT,                uint32_t(4));
        ms.add_kv(LLM_KV_HYPER_CONNECTION_SINKHORN_ITERATIONS,  uint32_t(2));
        ms.add_kv(LLM_KV_HYPER_CONNECTION_EPSILON,              1.0e-6f);
        ms.add_kv(LLM_KV_HASH_LAYER_COUNT,                      uint32_t(0));
        ms.add_kv(LLM_KV_SWIGLU_CLAMP_EXP,                      10.0f);
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_SCALE,                  1.0f);
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_NORM,                   true);
        std::vector<int32_t> token_map(n_vocab);
        for (uint32_t i = 0; i < n_vocab; ++i) {
            token_map[i] = (int32_t) (i % 61);
        }
        ms.add_kv(LLM_KV_PLE_LAYERS,                   std::vector<uint32_t>({1, 3}));
        ms.add_kv(LLM_KV_PLE_NGRAM_SIZE,               uint32_t(3));
        ms.add_kv(LLM_KV_PLE_HEADS_PER_NGRAM,          uint32_t(2));
        ms.add_kv(LLM_KV_EMBEDDING_LENGTH_PER_LAYER,   uint32_t(64));
        ms.add_kv(LLM_KV_PLE_LAYER_MULTIPLIERS,        std::vector<uint64_t>({ 76632096046245ull, 4839876093313ull, 35959672319349ull,
                                                                               67716810739261ull, 51510806800915ull, 30921347202721ull }));
        ms.add_kv(LLM_KV_PLE_HEAD_OFFSETS,             std::vector<uint64_t>({0, 101, 204, 311, 420, 533, 660, 791}));
        ms.add_kv(LLM_KV_PLE_HEAD_VOCAB_SIZES,         std::vector<uint64_t>({101, 103, 107, 109, 113, 127, 131, 137}));
        ms.add_kv(LLM_KV_ENGRAM_PAD_TOKEN_ID,          uint32_t(2));
        ms.add_kv(LLM_KV_ENGRAM_TOKEN_MAP,             token_map);
    }

    if (arch == LLM_ARCH_HRM_TEXT) {
        // 6 cache slots alias 2 physical blocks: 1 low-stack layer + 1 high-stack layer
        ms.add_kv(LLM_KV_HRM_LAYERS_PER_STACK, uint32_t(1));
        ms.add_kv(LLM_KV_HRM_H_CYCLES,         uint32_t(2));
        ms.add_kv(LLM_KV_HRM_L_CYCLES,         uint32_t(2));
    }

    if (arch == LLM_ARCH_MAPLE) {
        ms.add_kv(LLM_KV_SWIGLU_CLAMP_EXP, 7.0f);
    }

    if (arch == LLM_ARCH_RICURSIVE) {
        std::vector<float> swiglu_clamp;
        swiglu_clamp.reserve(n_layer);
        for (uint32_t il = 0; il < n_layer; il++) {
            // the random weight scales keep the FFN activations small, a small limit still clamps so the roundtrip checks the per-layer values
            swiglu_clamp.push_back(il % 3 == 1 ? 0.0f : 1e-3f);
        }
        ms.add_kv(LLM_KV_EMBEDDING_SCALE, 16.0f);
        ms.add_kv(LLM_KV_SWIGLU_CLAMP,    swiglu_clamp);
    }

    if (arch == LLM_ARCH_METIS16) {
        ms.add_kv(LLM_KV_METIS_PASS_COUNT,               uint32_t(2));
        ms.add_kv(LLM_KV_HYPER_CONNECTION_COUNT,         uint32_t(4));
        ms.add_kv(LLM_KV_METIS_MEMORY_LENGTH,            uint32_t(64));
        ms.add_kv(LLM_KV_METIS_ROUTE_LENGTH,             uint32_t(32));
        ms.add_kv(LLM_KV_ATTENTION_PASS_LORA_RANK,       uint32_t(8));
        ms.add_kv(LLM_KV_METIS_CONTINUATION_LOGIT_LIMIT, 4.0f);
        ms.add_kv(LLM_KV_SSM_NORM_EPS,                   1e-5f);
        ms.add_kv(LLM_KV_MOE_LATENT_SIZE,                n_embd/2);
    }

    if (arch == LLM_ARCH_LIMITE) {
        ms.add_kv(LLM_KV_ATTENTION_SCALE,             0.1f);
        ms.add_kv(LLM_KV_ATTENTION_XSA_EPS,           1e-4f);
        ms.add_kv(LLM_KV_FINAL_LOGIT_SIGMOID_CAPPING, std::vector<float>({23.0f, 5.0f, 7.5f}));
        ms.add_kv(LLM_KV_MUDD_FEED_FORWARD_LENGTH,    uint32_t(8));
        ms.add_kv(LLM_KV_MUDD_TAP_COUNT,              uint32_t(2));
        ms.add_kv(LLM_KV_MUDD_TAP_INDICES,            std::vector<int32_t>({-1, -1, -1, -1, 0, 2, 1, 3}));
    }

    if (arch == LLM_ARCH_INKLING2 || arch == LLM_ARCH_INKLING2_LOOP) {
        const bool loop = arch == LLM_ARCH_INKLING2_LOOP;
        ms.add_kv(LLM_KV_ATTENTION_RELATIVE_LENGTH,   uint32_t(4));
        ms.add_kv(LLM_KV_ATTENTION_RELATIVE_EXTENT,   uint32_t(16));
        ms.add_kv(LLM_KV_ATTENTION_QK_CLIP,           0.25f);
        ms.add_kv(LLM_KV_ATTENTION_RELATIVE_CLIP,     0.1f);
        ms.add_kv(LLM_KV_ATTENTION_LOG_SCALE_FLOOR,   uint32_t(4));
        ms.add_kv(LLM_KV_ATTENTION_LOG_SCALE_ALPHA,   0.1f);
        ms.add_kv(LLM_KV_ATTN_RES_BLOCK_SIZE,         uint32_t(2));
        if (loop) {
            // prelude 0, core 1, coda 2; the loader adds slot 3 for the second pass over the core
            ms.add_kv(LLM_KV_LOOP_START,     uint32_t(1));
            ms.add_kv(LLM_KV_LOOP_END,       uint32_t(2));
            ms.add_kv(LLM_KV_LOOP_COUNT,     uint32_t(2));
            ms.add_kv(LLM_KV_LOOP_GATE_RANK, uint32_t(8));
            ms.add_kv(LLM_KV_LOOP_VARYING,   false);
        }
        ms.add_kv(LLM_KV_SHORTCONV_L_CACHE,           uint32_t(4));
        ms.add_kv(LLM_KV_VOCAB_SIZE,                  n_vocab + 2);
        ms.add_kv(LLM_KV_VOCAB_SIZE_UNPADDED,         n_vocab);
        ms.add_kv(LLM_KV_ACTIVATION_SITU_BETA,        0.2f);
        ms.add_kv(LLM_KV_ACTIVATION_SITU_LINEAR_BETA, 0.3f);
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_SCALE,        8.0f);
        ms.add_kv(LLM_KV_FINAL_LOGIT_SOFTCAPPING,     30.0f);
        ms.add_kv(LLM_KV_EXPERT_COUNT,                uint32_t(4));
        ms.add_kv(LLM_KV_EXPERT_USED_COUNT,           uint32_t(2));
        std::vector<bool> pattern(n_layer);
        for (uint32_t i = 0; i < n_layer; ++i) {
            pattern[i] = i % 2 == 0;
        }
        std::vector<uint8_t> values(pattern.begin(), pattern.end());
        gguf_set_arr_data(ret.get(), llama_arch_kv_name(arch, LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN).c_str(), GGUF_TYPE_BOOL, values.data(), values.size());
    }

    // dummy tokenizer: token ids are derived from fixed-size chunks and detokenized as hex ids
    {
        std::vector<std::string> tokenizer_list(n_vocab);
        std::vector<float>       tokenizer_scores(n_vocab, 0.0f);

        ms.add_kv(LLM_KV_TOKENIZER_MODEL,         "test");
        for (uint32_t i = 0; i < n_vocab; i++) {
            tokenizer_list[i] = "tok_" + std::to_string(i);
        }
        ms.add_kv(LLM_KV_TOKENIZER_LIST,   tokenizer_list);
        ms.add_kv(LLM_KV_TOKENIZER_SCORES, tokenizer_scores);
    }

    // ms.add_kv(LLM_KV_DENSE_2_FEAT_OUT,     n_embd);
    // ms.add_kv(LLM_KV_DENSE_3_FEAT_IN,      n_embd);

    if (moe) {
        ms.add_kv(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, n_ff);
        ms.add_kv(LLM_KV_EXPERT_SHARED_FEED_FORWARD_LENGTH, n_ff / 2);  // distinct from n_ff so a saver key-clobber surfaces on reload
        ms.add_kv(LLM_KV_EXPERT_LATENT_LENGTH,       n_ff);
        ms.add_kv(LLM_KV_INTERLEAVE_MOE_LAYER_STEP,  uint32_t(2));
        // with more experts than a ubatch uses, the copy of the used experts in host memory skips some of them
        ms.add_kv(LLM_KV_EXPERT_COUNT,               uint32_t(host_experts_test(arch) ? 64 : arch == LLM_ARCH_CLOVER_MOE ? 4 : 2));
        ms.add_kv(LLM_KV_EXPERT_USED_COUNT,          uint32_t(2));
        ms.add_kv(LLM_KV_EXPERT_SHARED_COUNT,        uint32_t(1));

        uint32_t gating_func = 2;
        switch (arch) {
            case LLM_ARCH_MELLUM:
                gating_func = 1;
                break;
            case LLM_ARCH_DEEPSEEK4:
            case LLM_ARCH_DEEPSEEK41:
                gating_func = 4;
                break;
            default:
                break;
        }

        ms.add_kv(LLM_KV_EXPERT_GATING_FUNC,         gating_func); // sigmoid : softmax : sqrtsoftplus
        ms.add_kv(LLM_KV_EXPERT_GROUP_SCALE,         1.0f);
        ms.add_kv(LLM_KV_EXPERTS_PER_GROUP,          uint32_t(1));
        if (arch == LLM_ARCH_FLINT) {
            ms.add_kv(LLM_KV_EXPERT_WEIGHTS_NORM, true);
        }
        if (arch == LLM_ARCH_K2_HORIZON) {
            ms.add_kv(LLM_KV_ATTENTION_VALUE_EXPERT_COUNT,      uint32_t(2));
            ms.add_kv(LLM_KV_ATTENTION_VALUE_EXPERT_USED_COUNT, uint32_t(2));
        }
    }

    if (arch == LLM_ARCH_BEAM) {
        ms.add_kv(LLM_KV_EXPERT_COUNT,            uint32_t(8));
        ms.add_kv(LLM_KV_EXPERT_GROUP_COUNT,      uint32_t(4));
        ms.add_kv(LLM_KV_EXPERT_GROUP_USED_COUNT, uint32_t(2));
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_SCALE,    2.5f);
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_NORM,     true);
    }

    if (arch == LLM_ARCH_ERGO) {
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_SCALE, 2.5f);
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_NORM,  true);
    }

    if (arch == LLM_ARCH_MAION_CODER) {
        ms.add_kv(LLM_KV_MOE_LATENT_SIZE, n_embd / 2);
        ms.add_kv(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, std::vector<uint32_t>{n_ff, n_ff / 2, n_ff, n_ff});
    }

    ms.add_kv(LLM_KV_POSNET_EMBEDDING_LENGTH,   n_embd);
    ms.add_kv(LLM_KV_POSNET_BLOCK_COUNT,        n_layer);
    ms.add_kv(LLM_KV_CONVNEXT_EMBEDDING_LENGTH, n_embd);
    ms.add_kv(LLM_KV_CONVNEXT_BLOCK_COUNT,      n_layer);
    ms.add_kv(LLM_KV_XIELU_ALPHA_N,             1.0f);
    ms.add_kv(LLM_KV_XIELU_ALPHA_P,             1.0f);
    ms.add_kv(LLM_KV_XIELU_BETA,                1.0f);
    ms.add_kv(LLM_KV_XIELU_EPS,                 1.0e-7f);
    ms.add_kv(LLM_KV_SSM_INNER_SIZE,            arch == LLM_ARCH_QWEN3NEXT || arch == LLM_ARCH_QWEN35 || arch == LLM_ARCH_QWEN35MOE || arch == LLM_ARCH_QWEN4EXP || arch == LLM_ARCH_CLOVER_MOE ? 256 : 2*n_embd);
    ms.add_kv(LLM_KV_SSM_CONV_KERNEL,           uint32_t(4));
    ms.add_kv(LLM_KV_SSM_STATE_SIZE,            uint32_t(128));
    ms.add_kv(LLM_KV_SSM_TIME_STEP_RANK,        n_head);
    ms.add_kv(LLM_KV_SSM_GROUP_COUNT,           arch == LLM_ARCH_PLAMO2 ? 0 : uint32_t(2));
    if (arch == LLM_ARCH_NEMOCHONK) {
        // layer 0: linear attention + dense FFN, layer 1: sparse attention + shortcut MoE (hyper-connection streams, latent experts)
        std::vector<uint32_t> kv(n_layer), ff(n_layer), ff_exp(n_layer);
        kv[1] = 1;
        ff[0] = ff_exp[1] = n_ff;
        ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT_KV, kv);
        ms.add_kv(LLM_KV_FEED_FORWARD_LENGTH, ff);
        ms.add_kv(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, ff_exp);
        ms.add_kv(LLM_KV_SSM_INNER_SIZE,        n_head*64);
        ms.add_kv(LLM_KV_HYPER_CONNECTION_COUNT, uint32_t(3));
        ms.add_kv(LLM_KV_ROUTER_BIAS_SPACE,     "score");
        ms.add_kv(LLM_KV_MOE_LATENT_SIZE,       n_embd/2);
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_SCALE,  3.16f);
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_NORM,   true);
    }
    ms.add_kv(LLM_KV_KDA_HEAD_DIM,              uint32_t(128));
    ms.add_kv(LLM_KV_KDA_SAFE_GATE,             true);
    ms.add_kv(LLM_KV_KDA_GATE_LOWER_BOUND,      -5.0f);
    if (arch == LLM_ARCH_BAILINGMOE3) {
        std::vector<float> clamp_exp;
        std::vector<float> clamp_shexp;
        for (uint32_t il = 0; il < n_layer; il++) {
            clamp_exp  .push_back(il % 2 ? 4.0f : 0.0f);
            clamp_shexp.push_back(il % 2 ? 5.0f : 0.0f);
        }
        ms.add_kv(LLM_KV_SWIGLU_CLAMP_EXP,   clamp_exp);
        ms.add_kv(LLM_KV_SWIGLU_CLAMP_SHEXP, clamp_shexp);
    }
    ms.add_kv(LLM_KV_WKV_HEAD_SIZE,               n_embd/n_head);
    ms.add_kv(LLM_KV_SHORTCONV_L_CACHE,           uint32_t(3));
    ms.add_kv(LLM_KV_RESIDUAL_SCALE,              3.5565588200778455f);
    // the inkling2_loop core boundaries must be multiples of the block size
    ms.add_kv(LLM_KV_ATTN_RES_BLOCK_SIZE,         uint32_t(arch == LLM_ARCH_INKLING2_LOOP ? 1 : 12));
    ms.add_kv(LLM_KV_ACTIVATION_SITU_BETA,        4.0f);
    ms.add_kv(LLM_KV_ACTIVATION_SITU_LINEAR_BETA, 25.0f);
    ms.add_kv(LLM_KV_KDA_GATE_LOWER_BOUND,        -5.0f);

    for (uint32_t il = 0; il < n_layer; il++) {
        ggml_tensor t;
        memset(&t, 0, sizeof(ggml_tensor));
        t.type = GGML_TYPE_F16;
        ggml_format_name(&t, "conv%" PRIu32 "d.weight", il);
        gguf_add_tensor(ms.gguf_ctx, &t);
        ggml_format_name(&t, "posnet.%" PRIu32 ".conv1.weight", il);
        gguf_add_tensor(ms.gguf_ctx, &t);
        ggml_format_name(&t, "posnet.%" PRIu32 ".conv2.weight", il);
        gguf_add_tensor(ms.gguf_ctx, &t);
        ggml_format_name(&t, "convnext.%" PRIu32 ".dw.weight", il);
        gguf_add_tensor(ms.gguf_ctx, &t);
    }
    return ret;
}

static bool silent_model_load_progress(float /*progress*/, void * /*user_data*/) {
    return true;
}

static std::string get_tmp_gguf_path() {
    static size_t id = 0;
    return (std::filesystem::temp_directory_path() / ("test-llama-archs-" + std::to_string(++id) + ".gguf")).string();
}

static llama_model_ptr get_model(
        struct gguf_context * gguf_ctx, FILE * file, const size_t seed, const float stdev,
        const std::vector<ggml_backend_dev_t> & devs,
        const llama_split_mode split_mode = LLAMA_SPLIT_MODE_LAYER,
        const llama_model_tensor_buft_override * tensor_buft_overrides = nullptr, bool pos_invariant = false, bool load_mtp = false) {
    GGML_ASSERT((gguf_ctx == nullptr) != (file == nullptr));
    llama_model_params model_params = llama_model_default_params();
    model_params.load_mtp = load_mtp;
    model_params.progress_callback = silent_model_load_progress;
    std::vector<ggml_backend_dev_t> devs_copy = devs;
    devs_copy.push_back(nullptr);
    model_params.devices = devs_copy.data();
    model_params.split_mode = split_mode;
    model_params.tensor_buft_overrides = tensor_buft_overrides;

    tensor_data_params tensor_params = { seed, stdev, pos_invariant };
    llama_model_ptr model(gguf_ctx != nullptr ?
        llama_model_init_from_user(gguf_ctx, set_tensor_data, &tensor_params, model_params) :
        llama_model_load_from_file_ptr(file, model_params));
    if (!model) {
        throw std::runtime_error("failed to create llama model");
    }
    return model;
}

static std::pair<llama_model_ptr, llama_context_ptr> get_model_and_ctx(
        struct gguf_context * gguf_ctx, FILE * file, const size_t seed, const float stdev,
        const std::vector<ggml_backend_dev_t> & devs,
        const llama_split_mode split_mode = LLAMA_SPLIT_MODE_LAYER, bool encode = false,
        const llama_model_tensor_buft_override * tensor_buft_overrides = nullptr, const size_t moe_cache_size = 0) {
    llama_model_ptr model = get_model(gguf_ctx, file, seed, stdev, devs, split_mode, tensor_buft_overrides);

    llama_context_params ctx_params = llama_context_default_params();
    ctx_params.n_ctx = 0;
    ctx_params.n_threads = 4;
    ctx_params.n_threads_batch = 4;
    if (!encode) {
        ctx_params.n_ubatch = 64;
    }
    if (moe_cache_size > 0) {
        // the MoE cache is only used for small ubatches
        ctx_params.moe_cache_size = moe_cache_size;
        ctx_params.n_ubatch = 2;
    }

    llama_context_ptr lctx(llama_init_from_model(model.get(), ctx_params));
    if (!lctx) {
        throw std::runtime_error("failed to create llama context");
    }
    return std::make_pair(std::move(model), std::move(lctx));
}

static std::vector<float> get_logits(
        llama_model * model, llama_context * lctx, const std::vector<llama_token> & tokens, bool encode = false) {
    const uint32_t n_vocab  = llama_vocab_n_tokens(llama_model_get_vocab(model));
    const uint32_t n_ctx    = llama_n_ctx(lctx);
    const uint32_t n_tokens = tokens.size();
    common_batch batch(lctx);
    GGML_ASSERT(n_tokens <= n_ctx);
    for (uint32_t pos = 0; pos < n_tokens; pos++) {
        batch.add(tokens[pos], pos, 0, true);
    }
    if (encode) {
        if (llama_process(lctx, LLAMA_PROCESS_TYPE_ENCODE, batch.get())) {
            throw std::runtime_error("failed to encode batch");
        }
    }
    if (llama_process(lctx, LLAMA_PROCESS_TYPE_DECODE, batch.get())) {
        throw std::runtime_error("failed to decode batch");
    }

    std::vector<float> ret;
    ret.reserve(n_tokens*n_vocab);
    for (uint32_t i = 0; i < n_tokens; i++) {
        const float * logits_ith = llama_get_logits_ith(lctx, i);
        for (uint32_t j = 0; j < n_vocab; j++) {
            ret.push_back(logits_ith[j]);
        }
    }
    return ret;
}

// entries [n/4, n/2) are embd rows, decoded either as token/embd/token chunks or as one mixed batch
// returns the llama_process() error code
static int32_t get_logits_mixed(
        llama_model * model, llama_context * lctx, const std::vector<llama_token> & tokens, const std::vector<float> & embd, bool mixed,
        std::vector<float> & ret) {
    const uint32_t n_vocab  = llama_vocab_n_tokens(llama_model_get_vocab(model));
    const uint32_t n_embd   = llama_model_n_embd_inp(model);
    const uint32_t n_tokens = tokens.size();
    const uint32_t i_embd_0 = n_tokens/4;
    const uint32_t i_embd_1 = n_tokens/2;

    const std::vector<uint32_t> bounds = mixed
        ? std::vector<uint32_t>{0, n_tokens}
        : std::vector<uint32_t>{0, i_embd_0, i_embd_1, n_tokens};

    llama_memory_clear(llama_get_memory(lctx), true);
    llama_batch_ext_ptr batch(llama_batch_ext_init(lctx));

    ret.clear();
    ret.reserve(n_tokens*n_vocab);
    for (size_t c = 0; c + 1 < bounds.size(); c++) {
        llama_batch_ext_clear(batch.get());
        for (uint32_t i = bounds[c]; i < bounds[c + 1]; i++) {
            const bool is_embd = i >= i_embd_0 && i < i_embd_1;
            const int32_t idx = is_embd
                ? llama_batch_ext_add_embd(batch.get(), 0, { embd.data() + (size_t) (i - i_embd_0)*n_embd, 1, n_embd })
                : llama_batch_ext_add_token(batch.get(), 0, tokens[i]);
            GGML_ASSERT(idx >= 0);
            const llama_pos pos[4] = { (llama_pos) i, (llama_pos) i, (llama_pos) i, 0 };
            llama_batch_ext_set_pos(batch.get(), idx, pos);
            llama_batch_ext_set_output_logits(batch.get(), idx, true);
        }
        const int32_t err = llama_process(lctx, LLAMA_PROCESS_TYPE_DECODE, batch.get());
        if (err != 0) {
            return err;
        }
        for (uint32_t i = 0; i < bounds[c + 1] - bounds[c]; i++) {
            const float * logits_ith = llama_get_logits_ith(lctx, i);
            ret.insert(ret.end(), logits_ith, logits_ith + n_vocab);
        }
    }
    return 0;
}

static bool check_causal_attn_toggle(
        llama_model * model, llama_context * lctx, const std::vector<llama_token> & tokens) {
    const uint32_t n_vocab  = llama_vocab_n_tokens(llama_model_get_vocab(model));
    const uint32_t n_past   = tokens.size();
    const uint32_t n_ubatch = llama_n_ubatch(lctx);

    GGML_ASSERT(n_past + n_ubatch/2 + n_ubatch <= llama_n_ctx(lctx));

    llama_set_causal_attn(lctx, false);

    common_batch batch(lctx);

    bool ok = true;
    uint32_t pos = n_past;
    for (const uint32_t n_tokens : { n_ubatch/2, n_ubatch }) {
        batch.clear();
        for (uint32_t i = 0; i < n_tokens; i++) {
            batch.add(tokens[i], pos++, 0, true);
        }

        const int32_t rc = llama_process(lctx, LLAMA_PROCESS_TYPE_DECODE, batch.get());
        if (rc != 0) {
            LOG_ERR("%s: n_tokens=%u: llama_process returned %d\n", __func__, n_tokens, rc);
            ok = false;
            break;
        }

        const float * logits = llama_get_logits_ith(lctx, n_tokens - 1);
        if (logits == nullptr) {
            LOG_ERR("%s: n_tokens=%u: no logits\n", __func__, n_tokens);
            ok = false;
            break;
        }
        for (uint32_t j = 0; j < n_vocab; j++) {
            if (std::isnan(logits[j])) {
                LOG_ERR("%s: n_tokens=%u: nan logit\n", __func__, n_tokens);
                ok = false;
                break;
            }
        }
    }

    return ok;
}

static bool moe_mandatory(const llm_arch arch) {
    switch (arch) {
        case LLM_ARCH_FLINT:
        case LLM_ARCH_LLAMA4:
        case LLM_ARCH_MAION_CODER:
        case LLM_ARCH_COHERE2MOE:
        case LLM_ARCH_GROK:
        case LLM_ARCH_QWEN2MOE:
        case LLM_ARCH_QWEN3MOE:
        case LLM_ARCH_QWEN3NEXT:
        case LLM_ARCH_QWEN3VLMOE:
        case LLM_ARCH_QWEN35MOE:
        case LLM_ARCH_CLOVER_MOE:
        case LLM_ARCH_QWEN4EXP:
        case LLM_ARCH_PHIMOE:
        case LLM_ARCH_DBRX:
        case LLM_ARCH_OLMOE:
        case LLM_ARCH_ARCTIC:
        case LLM_ARCH_DEEPSEEK:
        case LLM_ARCH_DEEPSEEK2:
        case LLM_ARCH_DEEPSEEK32:
        case LLM_ARCH_DOTS3NOTE:
        case LLM_ARCH_DEEPSEEK4:
        case LLM_ARCH_DEEPSEEK41:
        case LLM_ARCH_XING4_0:
        case LLM_ARCH_GLM4_MOE:
        case LLM_ARCH_GLM_DSA:
        case LLM_ARCH_EXAONE_MOE:
        case LLM_ARCH_BAILINGMOE:
        case LLM_ARCH_BAILINGMOE2:
        case LLM_ARCH_BAILINGMOE3:
        case LLM_ARCH_DOTS1:
        case LLM_ARCH_AFMOE:
        case LLM_ARCH_BEAM:
        case LLM_ARCH_ERNIE4_5:
        case LLM_ARCH_ERNIE4_5_MOE:
        case LLM_ARCH_HUNYUAN_MOE:
        case LLM_ARCH_HY_V3:
        case LLM_ARCH_HY_V4:
        case LLM_ARCH_OPENAI_MOE:
        case LLM_ARCH_LFM2MOE:
        case LLM_ARCH_SMALLTHINKER:
        case LLM_ARCH_LLADA_MOE:
        case LLM_ARCH_GROVEMOE:
        case LLM_ARCH_MINIMAX_01:
        case LLM_ARCH_MINIMAX_M2:
        case LLM_ARCH_MINIMAX_M3:
        case LLM_ARCH_RND1:
        case LLM_ARCH_PADDLEOCR:
        case LLM_ARCH_MIMO2:
        case LLM_ARCH_KIMI_LINEAR:
        case LLM_ARCH_KIMI_K3:
        case LLM_ARCH_KIMI_K31:
        case LLM_ARCH_GLM5_NEXT:
        case LLM_ARCH_STEP35:
        case LLM_ARCH_MISTRAL4:
        case LLM_ARCH_MISTRAL_LARGE4:
        case LLM_ARCH_NEMOCHONK:
        case LLM_ARCH_MELLUM:
        case LLM_ARCH_LAGUNA:
        case LLM_ARCH_MAPLE:
        case LLM_ARCH_MUSE_SPARK:
        case LLM_ARCH_BIENENELFE1:
        case LLM_ARCH_METIS16:
        case LLM_ARCH_INKLING2:
        case LLM_ARCH_INKLING2_LOOP:
        case LLM_ARCH_ERGO:
            return true;
        default:
            return false;
    }
}

static bool moe_implemented(const llm_arch arch) {
    if (moe_mandatory(arch)) {
        return true;
    }
    switch (arch) {
        case LLM_ARCH_LLAMA:
        case LLM_ARCH_REFACT:
        case LLM_ARCH_MINICPM:
        case LLM_ARCH_GRANITE:
        case LLM_ARCH_GRANITE_MOE:
        case LLM_ARCH_MISTRAL3:
        case LLM_ARCH_LLAMA_EMBED:
        case LLM_ARCH_K2_HORIZON:
            return true;
        default:
            return false;
    }
}

static bool arch_supported(const llm_arch arch) {
    if (arch == LLM_ARCH_CLIP || arch == LLM_ARCH_GPTJ || arch == LLM_ARCH_UNKNOWN) {
        return false; // These models don't have usable implementations.
    }
    if (arch == LLM_ARCH_CHAMELEON) {
        return false; // Only half-implemented and to be removed in the future.
    }
    if (arch == LLM_ARCH_CLEF_OMNI || arch == LLM_ARCH_MINICPM5_MOE || arch == LLM_ARCH_HY_V4_FLASH || arch == LLM_ARCH_ZAYA1 ||
        arch == LLM_ARCH_RAON1_MINI || arch == LLM_ARCH_MOSHI || arch == LLM_ARCH_ZONOS3 || arch == LLM_ARCH_KOKORO ||
        arch == LLM_ARCH_TINY_VOCA || arch == LLM_ARCH_DOMYN_EDGE) {
        return false; // [UPSYNC] upstream arch names only; the model code is backlog row UPSYNC-P2a
    }
    if (arch == LLM_ARCH_WAVTOKENIZER_DEC) {
        return false; // FIXME CUDA backend crashes.
    }
    if (arch == LLM_ARCH_GRANITE_SWITCH) {
        return false; // FIXME adapter fixture
    }
    if (arch == LLM_ARCH_LLAMA_EMBED || arch == LLM_ARCH_GEMMA_EMBEDDING || arch == LLM_ARCH_GEMMA_EMBEDDING2 || arch == LLM_ARCH_T5ENCODER) {
        return false; // FIXME Embedding (?) models produce inconsistent results.
    }
    if (arch == LLM_ARCH_RWKV6 || arch == LLM_ARCH_RWKV6QWEN2 || arch == LLM_ARCH_RWKV7 || arch == LLM_ARCH_ARWKV7) {
        return false; // FIXME RWKV models hang indefinitely.
    }
    if (arch == LLM_ARCH_BERT || arch == LLM_ARCH_MODERN_BERT || arch == LLM_ARCH_NOMIC_BERT || arch == LLM_ARCH_NOMIC_BERT_MOE ||
            arch == LLM_ARCH_NEO_BERT || arch == LLM_ARCH_JINA_BERT_V2 || arch == LLM_ARCH_JINA_BERT_V3 || arch == LLM_ARCH_EUROBERT) {
        return false; // TODO vocab
    }
    if (arch == LLM_ARCH_PLM) {
        return false; // TODO tensor shapes
    }
    if (arch == LLM_ARCH_CLEF || arch == LLM_ARCH_VLLM_DECISION2) {
        return false; // TODO decision head tensors
    }
    if (arch == LLM_ARCH_DEEPSEEK2OCR) {
        return false;
    }
    if (arch == LLM_ARCH_KOLIBRI1) {
        return false;
    }
    // FIXME: these hit scheduler/view-backed-output issues with WebGPU on CI.
#ifdef GGML_USE_WEBGPU
    if (arch == LLM_ARCH_DEEPSEEK32 || arch == LLM_ARCH_GLM_DSA || arch == LLM_ARCH_DOTS3NOTE || arch == LLM_ARCH_QWEN4EXP ||
            arch == LLM_ARCH_HY_V4 || arch == LLM_ARCH_MINIMAX_M3) {
        return false;
    }
#endif // GGML_USE_WEBGPU

    // FIXME: jamba produces incorrect output (~0.55 NMSE vs CPU) on the HIP
    // backend on RDNA3.5 (gfx1151); the SSM kernels need investigation.
#ifdef GGML_USE_HIP
    if (arch == LLM_ARCH_JAMBA) {
        return false;
    }
#endif // GGML_USE_HIP

    return true;
}

static int save_models(const std::string & arch_filter, const size_t seed, const float stdev, const int verbosity, const std::string & dir) {
    struct user_data_t {
        struct {
            ggml_log_callback callback;
            void * user_data;
        } log_old;

        int verbosity;

        user_data_t(int verbosity) : verbosity(verbosity) {
            llama_log_get(&log_old.callback, &log_old.user_data);
        }
    };
    user_data_t ud(verbosity);

    llama_log_set([](ggml_log_level level, const char * text, void * user_data) {
        const user_data_t * ud = (const user_data_t *) user_data;
        int verbosity = common_log_get_verbosity(level);
        if (verbosity <= ud->verbosity) {
            ud->log_old.callback(level, text, ud->log_old.user_data);
        }
    }, &ud);

    for (const llm_arch & arch : llama_arch_all()) {
        if (arch == LLM_ARCH_UNKNOWN) {
            continue;
        }
        if (!arch_matches(arch_filter, arch)) {
            continue;
        }
        if (arch == LLM_ARCH_EAGLE3 || arch == LLM_ARCH_DFLASH || arch == LLM_ARCH_GEMMA4_ASSISTANT) {
            continue;
        }
        for (bool moe : {false, true}) {
            if (moe && !moe_implemented(arch)) {
                continue;
            }
            if (!moe && moe_mandatory(arch)) {
                continue;
            }
            if (!llama_arch_supports_save(arch) || !arch_supported(arch)) {
                LOG_INF("%s: %s model (%s) is unsupported, skipping\n", __func__, llama_arch_name(arch), moe ? "MoE" : "dense");
                continue;
            }
            gguf_context_ptr gguf_ctx = get_gguf_ctx(arch, moe);
            llama_model_ptr model = get_model(gguf_ctx.get(), nullptr, seed, stdev, {});
            const std::string path = dir + "/" + llama_arch_name(arch) + (moe ? "-moe.gguf" : "-dense.gguf");
            LOG_INF("%s: '%s %s' -> %s ...", __func__, llama_arch_name(arch), moe ? "MoE" : "dense", path.c_str());
            llama_model_save_to_file(model.get(), path.c_str());
            const std::uintmax_t size = std::filesystem::file_size(path);
            LOG_CNT(" (%.2f MB)\n", (double) size / (1024.0 * 1024.0));
        }
    }
    llama_log_set(ud.log_old.callback, ud.log_old.user_data);
    return 0;
}

// the CPU and the GPU of an Apple SoC carry the same description, the name tells them apart (CPU, MTL0)
static std::string get_device_label(ggml_backend_dev_t dev) {
    const char * desc = ggml_backend_dev_description(dev);
    const char * name = ggml_backend_dev_name(dev);

    if (strcmp(desc, name) == 0) {
        return desc;
    }

    return std::string(desc) + " (" + name + ")";
}

static int test_backends(const std::string & arch_filter, const size_t seed, const float stdev, const int verbosity, const char * target_backend) {
    struct user_data_t {
        struct {
            ggml_log_callback callback;
            void * user_data;
        } log_old;

        int verbosity;

        user_data_t(int verbosity) : verbosity(verbosity) {
            llama_log_get(&log_old.callback, &log_old.user_data);
        }
    };
    user_data_t ud(verbosity);

    llama_log_set([](ggml_log_level level, const char * text, void * user_data) {
        const user_data_t * ud = (const user_data_t *) user_data;
        int verbosity = common_log_get_verbosity(level);
        if (verbosity <= ud->verbosity) {
            ud->log_old.callback(level, text, ud->log_old.user_data);
        }
    }, &ud);

    const std::vector<llama_token> tokens = get_tokens(128, 128, seed);

    struct device_config {
        std::vector<ggml_backend_dev_t> devs;
        std::string                     label;
        llama_split_mode                split_mode;
        bool                            host_experts; // keep the experts in host memory, see host_experts_test
        size_t                          moe_cache_size;

        device_config(std::vector<ggml_backend_dev_t> devs, std::string name, llama_split_mode split_mode, bool host_experts = false, size_t moe_cache_size = 0)
            : devs(std::move(devs)), label(std::move(name)), split_mode(split_mode), host_experts(host_experts), moe_cache_size(moe_cache_size) {}
    };

    const llama_model_tensor_buft_override host_experts_overrides[] = {
        { LLM_FFN_EXPS_REGEX, ggml_backend_cpu_buffer_type() },
        { nullptr, nullptr },
    };

    std::vector<device_config> dev_configs;
    size_t max_device_label_length = 4;
    {
        std::vector<ggml_backend_dev_t> devices_meta;
        {
            const size_t device_count = ggml_backend_dev_count();
            for (size_t i = 0; i < device_count; i++) {
                ggml_backend_dev_t dev = ggml_backend_dev_get(i);
                if (target_backend != nullptr && strcmp(target_backend, ggml_backend_dev_name(dev)) != 0) {
                    continue;
                }
                dev_configs.emplace_back(std::vector<ggml_backend_dev_t>{dev}, get_device_label(dev), LLAMA_SPLIT_MODE_LAYER);
                max_device_label_length = std::max(max_device_label_length, dev_configs.back().label.length());

                // cpu-based devices cannot be used in tensor split mode
                if (ggml_backend_dev_buffer_type(dev) != ggml_backend_cpu_buffer_type()) {
                    devices_meta.push_back(dev);
                }
            }
        }

        if (target_backend == nullptr) {
            dev_configs.emplace_back(devices_meta, "Meta", LLAMA_SPLIT_MODE_TENSOR);
        }

        // the ops that use the experts are offloaded to the first device and the scheduler copies the used experts
        if (!devices_meta.empty()) {
            dev_configs.emplace_back(devices_meta, "Host experts", LLAMA_SPLIT_MODE_LAYER, true);
            max_device_label_length = std::max(max_device_label_length, dev_configs.back().label.length());
        }

        // the ops that use the host experts run on a GPU and read the experts from a cache
        // the cache has only a few slots (4 for 288 KiB experts), so the experts are evicted and uploaded again
        if (!devices_meta.empty()) {
            const enum ggml_backend_dev_type type = ggml_backend_dev_type(devices_meta[0]);
            if (type == GGML_BACKEND_DEVICE_TYPE_GPU || type == GGML_BACKEND_DEVICE_TYPE_IGPU) {
                dev_configs.emplace_back(std::vector<ggml_backend_dev_t>{devices_meta[0]}, "MoE cache", LLAMA_SPLIT_MODE_LAYER, true, 1536*1024);
                max_device_label_length = std::max(max_device_label_length, dev_configs.back().label.length());
                // room for all the experts that are used, so after the first tokens every lookup is a hit
                dev_configs.emplace_back(std::vector<ggml_backend_dev_t>{devices_meta[0]}, "MoE cache, no eviction", LLAMA_SPLIT_MODE_LAYER, true, 4096*1024);
                max_device_label_length = std::max(max_device_label_length, dev_configs.back().label.length());
                // each GPU caches the layers assigned to it, the budget is split between the GPUs
                if (devices_meta.size() > 1) {
                    dev_configs.emplace_back(devices_meta, "MoE cache, layer split", LLAMA_SPLIT_MODE_LAYER, true, 1536*1024*devices_meta.size());
                    max_device_label_length = std::max(max_device_label_length, dev_configs.back().label.length());
                }
            }
        }
    }

    size_t max_arch_name_length = 0;
    for (const llm_arch & arch : llama_arch_all()) {
        max_arch_name_length = std::max(max_arch_name_length, strlen(llama_arch_name(arch)));
    }

    const std::string template_header  = std::string("|%" + std::to_string(max_arch_name_length) + "s|%") + std::to_string(max_device_label_length) + "s|%6s|%15s|%9s|%15s|\n";
    const std::string template_row_cfg = std::string("|%" + std::to_string(max_arch_name_length) + "s|%") + std::to_string(max_device_label_length) + "s|%6s|";
    const std::string template_row_res = "%15s %10s|%20s|%15s %10s|\n";

    bool all_ok = true;
    size_t n_tests = 0;
    size_t n_failed = 0;
    common_log_flush(common_log_main());
    LOG(template_header.c_str(), "Model arch.", "Device", "Config", "NMSE vs. CPU", "Roundtrip", "Mixed batch");
    LOG("|");
    for (size_t i = 0; i < max_arch_name_length; i++) {
        LOG("-");
    }
    LOG("|");
    for (size_t i = 0; i < max_device_label_length; i++) {
        LOG("-");
    }
    LOG("|------|---------------|---------|---------------|\n");
    for (const llm_arch & arch : llama_arch_all()) {
        if (arch == LLM_ARCH_UNKNOWN) {
            continue;
        }
        if (!arch_matches(arch_filter, arch)) {
            continue;
        }
        if (arch == LLM_ARCH_EAGLE3 || arch == LLM_ARCH_DFLASH || arch == LLM_ARCH_GEMMA4_ASSISTANT) {
            continue;
        }

        const bool encode = arch == LLM_ARCH_T5 || arch == LLM_ARCH_COHERE_ASR_V2 || arch == LLM_ARCH_DREAM || arch == LLM_ARCH_LLADA || arch == LLM_ARCH_LLADA_MOE || arch == LLM_ARCH_RND1;
        for (bool moe : {false, true}) {
            if (moe && !moe_implemented(arch)) {
                continue;
            }
            if (!moe && moe_mandatory(arch)) {
                continue;
            }
            const std::string config_name = moe ? "MoE" : "Dense";
            // the router picks the same experts for every token (see fill_exp_probs_b) and the layers share the MoE cache:
            // the experts of 3 MoE layers do not fit, so the cache fills and evicts
            gguf_context_ptr gguf_ctx = get_gguf_ctx(arch, moe, moe && host_experts_test(arch) ? 4 : 0);
            if (arch == LLM_ARCH_BAILINGMOE3) {
                GGML_ASSERT(gguf_remove_key(gguf_ctx.get(), "bailingmoe3.kda.safe_gate") >= 0);
            }
            std::pair<llama_model_ptr, llama_context_ptr> model_and_ctx_cpu;
            std::vector<float> logits_cpu;
            for (device_config & dc : dev_configs) {
                if (dc.host_experts && (!moe || !host_experts_test(arch))) {
                    continue;
                }
                const llama_model_tensor_buft_override * overrides = dc.host_experts ? host_experts_overrides : nullptr;

                // print test config first; should anything fail during model loading or inference, at least we know which test case caused it
                LOG(template_row_cfg.c_str(), llama_arch_name(arch), dc.label.c_str(), config_name.c_str());
                fflush(stdout);

                std::pair<llama_model_ptr, llama_context_ptr> model_and_ctx_dev;
                std::vector<float> logits_dev;
                std::string status_nmse      = "\033[1;33mSKIP\033[0m";
                std::string status_roundtrip = "\033[1;33mSKIP\033[0m";
                std::string status_mixed     = "\033[1;33mSKIP\033[0m";
                char nmse_str[12] = {0};
                char mixed_str[12] = {0};

                bool skip = !arch_supported(arch) || (dc.split_mode == LLAMA_SPLIT_MODE_TENSOR && dc.devs.empty());
                bool test_executed = false;
                bool test_ok = true;
                if (!skip) {
                    if (logits_cpu.empty()) {
                        model_and_ctx_cpu = get_model_and_ctx(gguf_ctx.get(), nullptr, seed, stdev, {}, LLAMA_SPLIT_MODE_LAYER, encode);
                        logits_cpu = get_logits(model_and_ctx_cpu.first.get(), model_and_ctx_cpu.second.get(), tokens, encode);
                    }
                    if (dc.split_mode != LLAMA_SPLIT_MODE_TENSOR || llama_arch_supports_sm_tensor(arch)) {
                        test_executed = true;
                        model_and_ctx_dev = get_model_and_ctx(gguf_ctx.get(), nullptr, seed, stdev, dc.devs, dc.split_mode, encode, overrides, dc.moe_cache_size);
                        logits_dev = get_logits(model_and_ctx_dev.first.get(), model_and_ctx_dev.second.get(), tokens, encode);
                        const double nmse_val = nmse(logits_cpu, logits_dev);
                        snprintf(nmse_str, sizeof(nmse_str), "(%.2e)", nmse_val);
                        status_nmse = "\033[1;32mOK\033[0m";
                        if (nmse_val > 1e-4) {
                            test_ok = false;
                            status_nmse = "\033[1;31mFAIL\033[0m";
                        }

                        // chunked decode matches a single batch only with causal attention over a memory
                        llama_context * lctx_dev = model_and_ctx_dev.second.get();
                        if (!encode && llama_get_memory(lctx_dev) != nullptr) {
                            std::vector<float> embd_mixed((size_t) llama_model_n_embd_inp(model_and_ctx_dev.first.get())*tokens.size()/4);
                            std::mt19937 gen(seed);
                            std::normal_distribution<float> dis(0.0f, stdev);
                            for (float & v : embd_mixed) {
                                v = dis(gen);
                            }
                            std::vector<float> logits_mixed;
                            std::vector<float> logits_chunks;
                            if (llama_arch_supports_mixed_batch(arch)) {
                                if (get_logits_mixed(model_and_ctx_dev.first.get(), lctx_dev, tokens, embd_mixed, false, logits_chunks) != 0 ||
                                    get_logits_mixed(model_and_ctx_dev.first.get(), lctx_dev, tokens, embd_mixed, true,  logits_mixed)  != 0) {
                                    throw std::runtime_error("failed to decode mixed batch");
                                }
                                const double nmse_mixed = nmse(logits_chunks, logits_mixed);
                                snprintf(mixed_str, sizeof(mixed_str), "(%.2e)", nmse_mixed);
                                status_mixed = "\033[1;32mOK\033[0m";
                                if (nmse_mixed > 1e-4) {
                                    test_ok = false;
                                    status_mixed = "\033[1;31mFAIL\033[0m";
                                }
                            } else {
                                // must be rejected as an invalid batch, mute the expected error log
                                ud.verbosity = LOG_LEVEL_OUTPUT;
                                const int32_t err = get_logits_mixed(model_and_ctx_cpu.first.get(), model_and_ctx_cpu.second.get(), tokens, embd_mixed, true, logits_mixed);
                                ud.verbosity = verbosity;
                                if (err != -1) {
                                    test_ok = false;
                                    status_mixed = "\033[1;31mFAIL\033[0m";
                                }
                            }
                        }

                        // runs after the mixed batch check, as it leaves the context with non-causal attention
                        if (!encode && !check_causal_attn_toggle(model_and_ctx_dev.first.get(), model_and_ctx_dev.second.get(), tokens)) {
                            if (test_ok) {
                                status_nmse = "\033[1;31mFAIL\033[0m (toggle)";
                            }
                            test_ok = false;
                        }
                    }

                    if (llama_arch_supports_save(arch) && dc.split_mode != LLAMA_SPLIT_MODE_TENSOR) {
                        test_executed = true;
                        GGML_ASSERT(model_and_ctx_dev.first && model_and_ctx_dev.second);
                        // FIXME: when adding a tensor to a gguf_context a copy is made, this changes the pointer which the meta backend
                        //     in turn uses to map the tensors to their simple equivalents - this is fundamentally incompatible
                        const std::string path = get_tmp_gguf_path();
                        llama_model_save_to_file(model_and_ctx_dev.first.get(), path.c_str());
                        FILE * file = fopen(path.c_str(), "rb");
                        GGML_ASSERT(file != nullptr);

                        {
                            auto model_and_ctx_roundtrip = get_model_and_ctx(nullptr, file, seed, stdev, dc.devs, dc.split_mode, encode, overrides, dc.moe_cache_size);
                            const std::vector<float> logits_roundtrip = get_logits(
                                model_and_ctx_roundtrip.first.get(), model_and_ctx_roundtrip.second.get(), tokens, encode);
                            status_roundtrip = "\033[1;32mOK\033[0m";
                            GGML_ASSERT(logits_roundtrip.size() == logits_dev.size());
                            for (size_t i = 0; i < logits_roundtrip.size(); i++) {
                                if (logits_roundtrip[i] != logits_dev[i]) {
                                    test_ok = false;
                                    status_roundtrip = "\033[1;31mFAIL\033[0m";
                                    break;
                                }
                            }
                        }

                        fclose(file);
                        std::filesystem::remove(path);
                    }
                }

                if (test_executed) {
                    n_tests++;
                    if (!test_ok) {
                        n_failed++;
                        all_ok = false;
                    }
                }

                // log the results for this test case
                LOG(template_row_res.c_str(), status_nmse.c_str(), nmse_str, status_roundtrip.c_str(), status_mixed.c_str(), mixed_str);
            }
        }
    }

    if (n_tests == 0) {
        LOG("Summary: no tests executed\n");
    } else if (n_failed == 0) {
        LOG("Summary: all %zu test(s) passed\n", n_tests);
    } else {
        LOG("Summary: %zu test(s) executed, %zu failed\n", n_tests, n_failed);
    }

    llama_log_set(ud.log_old.callback, ud.log_old.user_data);
    return all_ok ? 0 : 1;
}

#ifndef LLAMA_ARCH_FIXTURE_ONLY
struct kv_shift_move {
    llama_pos p0;
    llama_pos p1;
    llama_pos delta;
};

static void decode_range(llama_context * lctx, const llama_token * tokens, uint32_t n_tokens, llama_pos pos0, llama_seq_id seq_id, bool output) {
    common_batch batch(lctx);
    for (uint32_t i = 0; i < n_tokens; i++) {
        batch.add(tokens[i], pos0 + i, seq_id, output || i == n_tokens - 1);
    }
    if (llama_process(lctx, LLAMA_PROCESS_TYPE_DECODE, batch.get())) {
        throw std::runtime_error("failed to decode batch");
    }
}

// the raw attention scores of each layer are linear in K, unlike the logits they do not depend on how sharp the attention is
struct kq_capture {
    bool active = false;
    std::vector<std::pair<std::string, std::vector<float>>> data;
};

// the scores are compared cell by cell, so the cells of the probe must match: prefix and probe fit in the SWA window,
// otherwise the probe can reuse a masked SWA cell in one run and not in the other
static bool kq_capture_cb(struct ggml_tensor * t, bool ask, void * user_data) {
    kq_capture * cap = (kq_capture *) user_data;
    const char * name = ggml_get_name(t);
    const bool want = cap->active && t->type == GGML_TYPE_F32 && ggml_is_contiguous(t) &&
        (strncmp(name, "kq-", 3) == 0 || strncmp(name, "indexer_kq-", 11) == 0 || strncmp(name, "indexer_score-", 14) == 0);
    if (ask) {
        return want;
    }
    if (want) {
        std::vector<float> buf(ggml_nelements(t));
        ggml_backend_tensor_get(t, buf.data(), 0, ggml_nbytes(t));
        auto it = std::find_if(cap->data.begin(), cap->data.end(), [&](const auto & e) { return e.first == name; });
        if (it == cap->data.end()) {
            cap->data.emplace_back(name, std::move(buf));
        } else {
            it->second = std::move(buf);
        }
    }
    return true;
}

struct kq_diff {
    double      worst = 0.0;
    std::string first_bad; // first tensor above the threshold, later layers can inherit its error through Q
    std::string bad;       // all tensors above the threshold, with their nmse
};

static kq_diff compare_kq(const std::vector<std::pair<std::string, std::vector<float>>> & ref,
                          const std::vector<std::pair<std::string, std::vector<float>>> & cur, double thold) {
    if (ref.size() != cur.size()) {
        throw std::runtime_error("kq tensor count mismatch");
    }
    kq_diff res;
    for (size_t i = 0; i < ref.size(); i++) {
        if (ref[i].first != cur[i].first || ref[i].second.size() != cur[i].second.size()) {
            throw std::runtime_error("kq tensor mismatch: " + ref[i].first);
        }
        double mse_a_b = 0.0;
        double mse_a_0 = 0.0;
        for (size_t j = 0; j < ref[i].second.size(); j++) {
            const double a = ref[i].second[j];
            const double b = cur[i].second[j];
            // masked rows may hold -inf in both
            if (!std::isfinite(a) && a == b) {
                continue;
            }
            mse_a_b += (a - b)*(a - b);
            mse_a_0 += a*a;
        }
        const double val = mse_a_b == 0.0 ? 0.0 : mse_a_0 == 0.0 ? INFINITY : mse_a_b/mse_a_0;
        res.worst = std::max(res.worst, std::isnan(val) ? INFINITY : val);
        if (!(val <= thold)) {
            if (res.first_bad.empty()) {
                res.first_bad = ref[i].first;
            }
            char buf[64];
            snprintf(buf, sizeof(buf), " %s=%.1e", ref[i].first.c_str(), val);
            res.bad += buf;
        }
    }
    return res;
}

// decodes the prefix at pos_prefix, applies each step of moves with its own K-shift and returns the logits of the probe at pos_probe
static std::vector<float> get_logits_kv_shift(
        llama_model * model, llama_context * lctx, kq_capture & cap, const std::vector<llama_token> & prefix, const std::vector<llama_token> & probe,
        llama_pos pos_prefix, const std::vector<std::vector<kv_shift_move>> & steps, llama_pos pos_probe) {
    const uint32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    llama_memory_t mem = llama_get_memory(lctx);

    cap.data.clear();
    llama_memory_clear(mem, true);
    decode_range(lctx, prefix.data(), prefix.size(), pos_prefix, 0, false);

    for (size_t i = 0; i < steps.size(); i++) {
        for (const kv_shift_move & mv : steps[i]) {
            llama_memory_seq_add(mem, 0, mv.p0, mv.p1, mv.delta);
        }
        // there is no public API to apply a pending shift, a decode of a throwaway token in seq 1 does it
        if (i + 1 < steps.size()) {
            decode_range(lctx, probe.data(), 1, 0, 1, false);
            llama_memory_seq_rm(mem, 1, -1, -1);
        }
    }

    cap.active = true;
    decode_range(lctx, probe.data(), probe.size(), pos_probe, 0, true);
    cap.active = false;

    std::vector<float> ret;
    ret.reserve(probe.size()*n_vocab);
    for (uint32_t i = 0; i < probe.size(); i++) {
        const float * logits_ith = llama_get_logits_ith(lctx, i);
        ret.insert(ret.end(), logits_ith, logits_ith + n_vocab);
    }
    return ret;
}

// a K-shift is correct if decoding at [d, d+n) and shifting by -d gives the same probe logits as decoding at [0, n)
static int test_kv_shift(const std::string & arch_filter, const size_t seed, const float stdev, const int verbosity) {
    struct user_data_t {
        struct {
            ggml_log_callback callback;
            void * user_data;
        } log_old;

        int verbosity;

        user_data_t(int verbosity) : verbosity(verbosity) {
            llama_log_get(&log_old.callback, &log_old.user_data);
        }
    };
    user_data_t ud(verbosity);

    llama_log_set([](ggml_log_level level, const char * text, void * user_data) {
        const user_data_t * ud = (const user_data_t *) user_data;
        int verbosity = common_log_get_verbosity(level);
        if (verbosity <= ud->verbosity) {
            ud->log_old.callback(level, text, ud->log_old.user_data);
        }
    }, &ud);

    // n_prefix + n_probe stays below the fixture SWA window (n_ctx/8 = 32)
    const uint32_t  n_prefix = 20;
    const uint32_t  n_probe  = 8;
    const llama_pos d        = 64;
    const llama_pos gap      = 4;

    const std::vector<llama_token> tokens = get_tokens(n_prefix + n_probe, 128, seed);
    const std::vector<llama_token> prefix(tokens.begin(), tokens.begin() + n_prefix);
    const std::vector<llama_token> probe (tokens.begin() + n_prefix, tokens.end());

    const std::vector<std::vector<kv_shift_move>> steps_shift  = { { { d, d + (llama_pos) n_prefix, -d } } };
    const std::vector<std::vector<kv_shift_move>> steps_shift2 = { { { d, d + (llama_pos) n_prefix, -d/2 } }, { { d/2, d/2 + (llama_pos) n_prefix, -d/2 } } };
    // control: the second half of the prefix ends up gap positions too far, which tells if the probe is sensitive to K positions at all
    const std::vector<std::vector<kv_shift_move>> steps_ctrl   = { {
        { d,                           d + (llama_pos) n_prefix/2, -d       },
        { d + (llama_pos) n_prefix/2,  d + (llama_pos) n_prefix,   -d + gap },
    } };

    size_t max_arch_name_length = 0;
    for (const llm_arch & arch : llama_arch_all()) {
        max_arch_name_length = std::max(max_arch_name_length, strlen(llama_arch_name(arch)));
    }
    const std::string template_row = "|%" + std::to_string(max_arch_name_length) + "s|%6s|%10s|%10s|%10s|%10s|%s\n";

    size_t n_tests  = 0;
    size_t n_failed = 0;
    common_log_flush(common_log_main());
    LOG(template_row.c_str(), "Model arch.", "Config", "Shift kq", "Shift2 kq", "Logits", "Control kq", "Status");

    for (const llm_arch & arch : llama_arch_all()) {
        if (arch == LLM_ARCH_UNKNOWN || !arch_matches(arch_filter, arch) || !arch_supported(arch)) {
            continue;
        }
        if (arch == LLM_ARCH_EAGLE3 || arch == LLM_ARCH_DFLASH || arch == LLM_ARCH_GEMMA4_ASSISTANT) {
            continue;
        }
        const bool encode = arch == LLM_ARCH_T5 || arch == LLM_ARCH_COHERE_ASR_V2 || arch == LLM_ARCH_DREAM || arch == LLM_ARCH_LLADA || arch == LLM_ARCH_LLADA_MOE || arch == LLM_ARCH_RND1;
        if (encode) {
            continue;
        }
        for (bool moe : {false, true}) {
            if (moe && !moe_implemented(arch)) {
                continue;
            }
            if (!moe && moe_mandatory(arch)) {
                continue;
            }
            const char * config_name = moe ? "MoE" : "Dense";

            // the attention scale depends on the absolute position, so the hidden states of the prefix do too
            const double thold = arch == LLM_ARCH_MISTRAL_LARGE4 ? 1e-4 : 1e-6;

            // at least 4 layers, so that "every 4th layer" patterns (NoPE, full attention) are covered
            // exaone4 is SWA only with 64 layers, smallthinker always ropes with 4
            const uint32_t n_layer_min = arch == LLM_ARCH_EXAONE4 ? 64 : arch == LLM_ARCH_SMALLTHINKER ? 8 : 4;
            gguf_context_ptr gguf_ctx = get_gguf_ctx(arch, moe, n_layer_min);
            // different bases, so that a shift using the wrong one is caught
            gguf_set_val_f32(gguf_ctx.get(), llama_arch_kv_name(arch, LLM_KV_ROPE_FREQ_BASE).c_str(),     20000.0f);
            gguf_set_val_f32(gguf_ctx.get(), llama_arch_kv_name(arch, LLM_KV_ROPE_FREQ_BASE_SWA).c_str(), 10000.0f);
            if (arch == LLM_ARCH_BAILINGMOE3) {
                GGML_ASSERT(gguf_remove_key(gguf_ctx.get(), "bailingmoe3.kda.safe_gate") >= 0);
            }

            llama_model_ptr model;
            try {
                model = get_model(gguf_ctx.get(), nullptr, seed, stdev, {}, LLAMA_SPLIT_MODE_LAYER, nullptr, true);
            } catch (const std::exception & err) {
                LOG(template_row.c_str(), llama_arch_name(arch), config_name, "", "", "", "", "\033[1;31mERROR\033[0m (model load)");
                n_tests++;
                n_failed++;
                continue;
            }
            // absolute position embeddings are not translation invariant, the comparison does not hold
            if (llama_model_rope_type(model.get()) == LLAMA_ROPE_TYPE_NONE) {
                LOG(template_row.c_str(), llama_arch_name(arch), config_name, "", "", "", "", "\033[1;33mSKIP\033[0m (no rope)");
                continue;
            }

            LOG("|%*s|%6s|", (int) max_arch_name_length, llama_arch_name(arch), config_name);
            fflush(stdout);

            llama_context_params ctx_params = llama_context_default_params();
            ctx_params.n_ctx           = 0;
            ctx_params.n_threads       = 4;
            ctx_params.n_threads_batch = 4;
            ctx_params.n_seq_max       = 2;
            ctx_params.kv_unified      = true;
            ctx_params.type_k          = GGML_TYPE_F32;
            ctx_params.type_v          = GGML_TYPE_F32;
            ctx_params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
            // differs from the SWA default, so that a shift using the wrong scale is caught
            ctx_params.rope_scaling_type = LLAMA_ROPE_SCALING_TYPE_LINEAR;
            ctx_params.rope_freq_scale   = 0.5f;
            kq_capture cap;
            ctx_params.cb_eval           = kq_capture_cb;
            ctx_params.cb_eval_user_data = &cap;

            ud.verbosity = LOG_LEVEL_OUTPUT;
            llama_context_ptr lctx(llama_init_from_model(model.get(), ctx_params));
            ud.verbosity = verbosity;
            if (!lctx) {
                LOG("%10s|%10s|%10s|%10s|\033[1;33mSKIP\033[0m (context)\n", "", "", "", "");
                continue;
            }
            llama_memory_t mem = llama_get_memory(lctx.get());
            if (mem == nullptr || !llama_memory_can_shift(mem)) {
                LOG("%10s|%10s|%10s|%10s|\033[1;33mSKIP\033[0m (no shift)\n", "", "", "", "");
                continue;
            }

            std::string status;
            char shift_str[16]  = "";
            char shift2_str[16] = "";
            char logits_str[16] = "";
            char ctrl_str[16]   = "";
            n_tests++;
            try {
                const std::vector<float> logits_ref = get_logits_kv_shift(model.get(), lctx.get(), cap, prefix, probe, 0, {}, n_prefix);
                const auto kq_ref = cap.data;
                if (verbosity >= LOG_LEVEL_INFO) {
                    for (const auto & e : kq_ref) {
                        LOG("[%s: %zu] ", e.first.c_str(), e.second.size());
                    }
                }
                const std::vector<float> logits_shift = get_logits_kv_shift(model.get(), lctx.get(), cap, prefix, probe, d, steps_shift, n_prefix);
                const kq_diff diff_shift = compare_kq(kq_ref, cap.data, thold);
                get_logits_kv_shift(model.get(), lctx.get(), cap, prefix, probe, d, steps_shift2, n_prefix);
                const kq_diff diff_shift2 = compare_kq(kq_ref, cap.data, thold);
                const std::vector<float> logits_ctrl = get_logits_kv_shift(model.get(), lctx.get(), cap, prefix, probe, d, steps_ctrl, n_prefix + gap);
                const kq_diff diff_ctrl = compare_kq(kq_ref, cap.data, thold);

                const double nmse_logits = nmse(logits_ref, logits_shift);
                snprintf(shift_str,  sizeof(shift_str),  "%.2e", diff_shift.worst);
                snprintf(shift2_str, sizeof(shift2_str), "%.2e", diff_shift2.worst);
                snprintf(logits_str, sizeof(logits_str), "%.2e", nmse_logits);
                snprintf(ctrl_str,   sizeof(ctrl_str),   "%.2e", diff_ctrl.worst);

                if (kq_ref.empty()) {
                    status = "\033[1;33mSKIP\033[0m (no kq captured)";
                } else if (!diff_shift.first_bad.empty() || !diff_shift2.first_bad.empty()) {
                    n_failed++;
                    status = "\033[1;31mFAIL\033[0m" + (diff_shift.bad.empty() ? " x2:" + diff_shift2.bad : diff_shift.bad);
                } else if (!(diff_ctrl.worst > 10*thold)) {
                    status = "\033[1;33mOK\033[0m (low sensitivity)";
                } else {
                    status = "\033[1;32mOK\033[0m";
                }
            } catch (const std::exception & err) {
                n_failed++;
                status = std::string("\033[1;31mERROR\033[0m (") + err.what() + ")";
            }
            LOG("%10s|%10s|%10s|%10s|%s\n", shift_str, shift2_str, logits_str, ctrl_str, status.c_str());
        }
    }

    if (n_tests == 0) {
        LOG("Summary: no tests executed\n");
    } else if (n_failed == 0) {
        LOG("Summary: all %zu test(s) passed\n", n_tests);
    } else {
        LOG("Summary: %zu test(s) executed, %zu failed\n", n_tests, n_failed);
    }

    llama_log_set(ud.log_old.callback, ud.log_old.user_data);
    return n_failed == 0 ? 0 : 1;
}

// [M5-PORT] NemoChonk with two sequences: one joint batch against each sequence decoded alone. The graph indexes the
// per-sequence outputs of the linear-attention layers by the real sequence stride, which only a ubatch of several
// sequences (and, with LLAMA_M5_GDN_PLAIN=1, the unfused chunking builder) can get wrong. Also runs with a tiny top-k so
// that the sparse branch (indexer, mask, selection) is executed instead of the dense one.
static int test_nemochonk_multiseq(const size_t seed, const float stdev) {
    const llm_arch arch = LLM_ARCH_NEMOCHONK;
    int n_fail = 0;
    for (const uint32_t top_k : { 131072u, 8u }) {
        std::vector<float> joint_by_mode[2]; // fused op vs the unfused builders: two independent implementations
        for (const char * plain : { "0", "1" }) {
#ifdef _WIN32
            _putenv_s("LLAMA_M5_GDN_PLAIN", plain);
#else
            setenv("LLAMA_M5_GDN_PLAIN", plain, 1);
#endif
            gguf_context_ptr gguf_ctx = get_gguf_ctx(arch, true);
            gguf_set_val_u32(gguf_ctx.get(), llama_arch_kv_name(arch, LLM_KV_ATTENTION_INDEXER_TOP_K).c_str(), top_k);
            llama_model_ptr model = get_model(gguf_ctx.get(), nullptr, seed, stdev, {});
            llama_context_params cp = llama_context_default_params();
            cp.n_ctx = 0; cp.n_threads = 4; cp.n_threads_batch = 4; cp.n_seq_max = 2; cp.n_ubatch = 64;
            llama_context_ptr lctx(llama_init_from_model(model.get(), cp));
            if (!lctx) {
                throw std::runtime_error("failed to create llama context");
            }
            const uint32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model.get()));
            const uint32_t n = 12;
            std::vector<llama_token> tok[2];
            for (uint32_t i = 0; i < n; i++) {
                tok[0].push_back((llama_token) ((7*i + 3) % n_vocab));
                tok[1].push_back((llama_token) ((11*i + 5) % n_vocab));
            }
            auto run = [&](const std::vector<int> & seqs) {
                llama_memory_clear(llama_get_memory(lctx.get()), true);
                common_batch batch(lctx.get());
                for (int sq : seqs) {
                    for (uint32_t i = 0; i < n; i++) {
                        batch.add(tok[sq][i], i, sq, true);
                    }
                }
                if (llama_process(lctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get())) {
                    throw std::runtime_error("failed to decode batch");
                }
                std::vector<float> out;
                for (uint32_t i = 0; i < n*seqs.size(); i++) {
                    const float * l = llama_get_logits_ith(lctx.get(), i);
                    out.insert(out.end(), l, l + n_vocab);
                }
                return out;
            };
            const std::vector<float> joint = run({0, 1});
            joint_by_mode[plain[0] == '1'] = joint;
            std::vector<float> alone = run({0});
            const std::vector<float> alone1 = run({1});
            alone.insert(alone.end(), alone1.begin(), alone1.end());
            const double e = nmse(alone, joint);
            const bool ok = e <= 1e-4;
            printf("nemochonk two sequences, top-k %u, plain gdn %s: nmse %.2e %s\n", top_k, plain, e, ok ? "OK" : "FAIL");
            n_fail += !ok;
        }
        const double e_modes = nmse(joint_by_mode[0], joint_by_mode[1]);
        const bool ok_modes = e_modes <= 1e-4;
        printf("nemochonk top-k %u, fused delta-net vs unfused builders: nmse %.2e %s\n", top_k, e_modes, ok_modes ? "OK" : "FAIL");
        n_fail += !ok_modes;
    }
    // graph reservation at a large ubatch with the unfused builders forced (many 64-step chunks per layer): the node budget
    // (llama_context::graph_max_nodes, NemoChonk branch) must hold, creating the context reserves the worst-case graph
    {
#ifdef _WIN32
        _putenv_s("LLAMA_M5_GDN_PLAIN", "1");
#else
        setenv("LLAMA_M5_GDN_PLAIN", "1", 1);
#endif
        gguf_context_ptr gguf_ctx = get_gguf_ctx(arch, true);
        gguf_set_val_u32(gguf_ctx.get(), llama_arch_kv_name(arch, LLM_KV_ATTENTION_INDEXER_TOP_K).c_str(), 8);
        llama_model_ptr model = get_model(gguf_ctx.get(), nullptr, seed, stdev, {});
        llama_context_params cp = llama_context_default_params();
        cp.n_ctx = 2048; cp.n_threads = 4; cp.n_threads_batch = 4; cp.n_ubatch = 1024; cp.n_batch = 1024; cp.n_rs_seq = 3;
        llama_context_ptr lctx(llama_init_from_model(model.get(), cp));
        printf("nemochonk graph reservation, ubatch 1024, unfused builders, rollback on: %s\n", lctx ? "OK" : "FAIL");
        n_fail += !lctx;
    }
#ifdef _WIN32
    _putenv_s("LLAMA_M5_GDN_PLAIN", "0");
#else
    unsetenv("LLAMA_M5_GDN_PLAIN");
#endif
    return n_fail;
}

// [M5-PORT] NemoChonk rollback: decode a prefix and a 5-token "draft", roll back to 2 accepted tokens (partial seq_rm inside
// the n_rs_seq window), decode the real continuation, and compare with a fresh decode of the accepted prefix + continuation.
// Snapshot ordering (group g = g TOKENS back) is what this catches. The layout is the shift one (the ring layout is only
// allocated for the qwen archs). Plain and fused delta-net builders both.
static int test_nemochonk_rollback(const size_t seed, const float stdev) {
    const llm_arch arch = LLM_ARCH_NEMOCHONK;
    int n_fail = 0;
    for (const char * plain : { "0", "1" }) {
#ifdef _WIN32
        _putenv_s("LLAMA_M5_GDN_PLAIN", plain);
#else
        setenv("LLAMA_M5_GDN_PLAIN", plain, 1);
#endif
        gguf_context_ptr gguf_ctx = get_gguf_ctx(arch, true);
        llama_model_ptr model = get_model(gguf_ctx.get(), nullptr, seed, stdev, {});
        llama_context_params cp = llama_context_default_params();
        cp.n_ctx = 0; cp.n_threads = 4; cp.n_threads_batch = 4; cp.n_ubatch = 64; cp.n_rs_seq = 3;
        llama_context_ptr lctx(llama_init_from_model(model.get(), cp));
        if (!lctx) {
            throw std::runtime_error("failed to create llama context");
        }
        const uint32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model.get()));
        std::vector<llama_token> pre, draft, real;
        for (uint32_t i = 0; i < 8; i++) { pre.push_back((llama_token) ((5*i + 1) % n_vocab)); }
        for (uint32_t i = 0; i < 5; i++) { draft.push_back((llama_token) ((13*i + 2) % n_vocab)); }
        for (uint32_t i = 0; i < 3; i++) { real.push_back((llama_token) ((17*i + 9) % n_vocab)); }
        auto decode = [&](const std::vector<llama_token> & toks, llama_pos p0, bool want_logits, std::vector<float> * out) {
            common_batch batch(lctx.get());
            for (size_t i = 0; i < toks.size(); i++) {
                batch.add(toks[i], p0 + (llama_pos) i, 0, true);
            }
            if (llama_process(lctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get())) {
                throw std::runtime_error("failed to decode batch");
            }
            if (want_logits) {
                for (size_t i = 0; i < toks.size(); i++) {
                    const float * l = llama_get_logits_ith(lctx.get(), (int32_t) i);
                    out->insert(out->end(), l, l + n_vocab);
                }
            }
        };
        llama_memory_t mem = llama_get_memory(lctx.get());
        // rolled back: prefix, 5 drafted tokens, keep the first 2, continue with the real tokens at position 10
        llama_memory_clear(mem, true);
        decode(pre, 0, false, nullptr);
        decode(draft, (llama_pos) pre.size(), false, nullptr);
        const bool rm_ok = llama_memory_seq_rm(mem, 0, (llama_pos) pre.size() + 2, -1);
        std::vector<float> rolled;
        decode(real, (llama_pos) pre.size() + 2, true, &rolled);
        // fresh: prefix + the 2 accepted tokens in one decode, then the same continuation
        llama_memory_clear(mem, true);
        std::vector<llama_token> acc = pre;
        acc.insert(acc.end(), draft.begin(), draft.begin() + 2);
        decode(acc, 0, false, nullptr);
        std::vector<float> fresh;
        decode(real, (llama_pos) acc.size(), true, &fresh);
        const double e = rm_ok ? nmse(fresh, rolled) : 1.0;
        const bool ok = rm_ok && e <= 1e-4;
        printf("nemochonk rollback (3 of 5 drafted tokens removed, n_rs_seq 3), plain gdn %s: seq_rm %s, nmse %.2e %s\n",
                plain, rm_ok ? "ok" : "REFUSED", e, ok ? "OK" : "FAIL");
        n_fail += !ok;
    }
#ifdef _WIN32
    _putenv_s("LLAMA_M5_GDN_PLAIN", "0");
#else
    unsetenv("LLAMA_M5_GDN_PLAIN");
#endif
    return n_fail;
}

// [M5-PORT] NemoChonk MTP block (a third layer: sparse attention + expert FFN on one stream), trunk + draft contexts. The draft
// context decodes (token i+1, trunk hidden state i) for a run of positions in ONE batch and one position per batch; the two
// must agree, which exercises the draft graph, its own attention + indexer cache and the sparse selection (top-k 8).
static int test_nemochonk_mtp(const size_t seed, const float stdev) {
    const llm_arch arch = LLM_ARCH_NEMOCHONK;
    gguf_context_ptr gguf_ctx = get_gguf_ctx(arch, true);
    {
        kv_writer ms(arch, gguf_ctx.get());
        const uint32_t n_layer = 3;
        const uint32_t n_ff = 384;
        std::vector<uint32_t> kv(n_layer), ff(n_layer), ff_exp(n_layer);
        kv[1] = kv[2] = 1;
        ff[0] = n_ff;
        ff_exp[1] = ff_exp[2] = n_ff;
        ms.add_kv(LLM_KV_BLOCK_COUNT, n_layer);
        ms.add_kv(LLM_KV_NEXTN_PREDICT_LAYERS, uint32_t(1));
        ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT_KV, kv);
        ms.add_kv(LLM_KV_FEED_FORWARD_LENGTH, ff);
        ms.add_kv(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, ff_exp);
        ms.add_kv(LLM_KV_ATTENTION_INDEXER_TOP_K, uint32_t(8));
    }
    llama_model_ptr model = get_model(gguf_ctx.get(), nullptr, seed, stdev, {}, LLAMA_SPLIT_MODE_LAYER, nullptr, false, true);
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 0; cp.n_threads = 4; cp.n_threads_batch = 4; cp.n_ubatch = 64;
    llama_context_ptr trunk(llama_init_from_model(model.get(), cp));
    cp.ctx_type = LLAMA_CONTEXT_TYPE_MTP;
    llama_context_ptr draft(llama_init_from_model(model.get(), cp));
    if (!trunk || !draft) {
        throw std::runtime_error("failed to create the trunk or the MTP context");
    }
    const uint32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model.get()));
    const uint32_t n_embd  = llama_model_n_embd(model.get());
    const uint32_t n = 12;
    std::vector<llama_token> tok;
    for (uint32_t i = 0; i <= n; i++) { tok.push_back((llama_token) ((7*i + 3) % n_vocab)); }
    llama_set_embeddings_nextn(trunk.get(), true, false);
    {
        common_batch batch(trunk.get());
        for (uint32_t i = 0; i < n; i++) { batch.add(tok[i], i, 0, true); }
        if (llama_process(trunk.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get())) {
            throw std::runtime_error("failed to decode the trunk batch");
        }
    }
    std::vector<float> h((size_t) n*n_embd);
    for (uint32_t i = 0; i < n; i++) {
        const float * r = llama_get_embeddings_nextn_ith(trunk.get(), (int32_t) i);
        if (r == nullptr) {
            throw std::runtime_error("the trunk returned no nextn embedding");
        }
        std::copy(r, r + n_embd, h.begin() + (size_t) i*n_embd);
    }
    auto step = [&](uint32_t i0, uint32_t cnt, std::vector<float> & out) {
        llama_batch_ext_ptr batch(llama_batch_ext_init(draft.get()));
        for (uint32_t i = i0; i < i0 + cnt; i++) {
            const int32_t idx = llama_batch_ext_add_token(batch.get(), 0, tok[i + 1]);
            GGML_ASSERT(idx >= 0);
            const llama_pos pos[4] = { (llama_pos) i, (llama_pos) i, (llama_pos) i, 0 };
            llama_batch_ext_set_pos(batch.get(), idx, pos);
            GGML_ASSERT(llama_batch_ext_set_embd_state(batch.get(), idx, { h.data() + (size_t) i*n_embd, 1, n_embd }));
            llama_batch_ext_set_output_logits(batch.get(), idx, true);
        }
        if (llama_process(draft.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get())) {
            throw std::runtime_error("failed to decode the MTP batch");
        }
        for (uint32_t i = 0; i < cnt; i++) {
            const float * l = llama_get_logits_ith(draft.get(), (int32_t) i);
            out.insert(out.end(), l, l + n_vocab);
        }
    };
    std::vector<float> joint, single;
    step(0, n, joint);
    llama_memory_clear(llama_get_memory(draft.get()), true);
    for (uint32_t i = 0; i < n; i++) { step(i, 1, single); }
    bool finite = true;
    for (float x : joint) { finite &= std::isfinite(x); }
    const double e = nmse(single, joint);
    const bool ok = finite && e <= 1e-4;
    printf("nemochonk MTP block, joint vs one position per batch: finite %d, nmse %.2e %s\n", (int) finite, e, ok ? "OK" : "FAIL");
    return !ok;
}

// [SWP-DRAFTEXP] LLAMA_SPEC_DRAFT_TOPK=N: the MTP draft context routes its MoE block through the top N experts (weights
// renormalised: to 1 with expert_weights_norm, to the full top-k sum without it); the trunk (verify) context is untouched.
// Checks: unset / "0" / N >= k build the draft exactly as before (bit-identical logits); N < k changes the draft logits, the
// draft graph selects N experts while the trunk still selects k, the trunk logits stay bit-identical with the flag set, and
// the kept weights sum to 1 (norm) or to the probability sum of the full top-k (no norm).
static int draftexp_setenv(const char * v) {
#ifdef _WIN32
    return _putenv_s("LLAMA_SPEC_DRAFT_TOPK", v ? v : "");
#else
    return v ? setenv("LLAMA_SPEC_DRAFT_TOPK", v, 1) : unsetenv("LLAMA_SPEC_DRAFT_TOPK");
#endif
}

struct draftexp_cb_state {
    int64_t            mtp_il   = -1;
    int64_t            n_topk   = -1; // ne[0] of ffn_moe_topk of the MTP layer (draft) or the trunk MoE layer
    std::vector<float> probs;         // ffn_moe_probs  [n_expert, T]
    std::vector<int32_t> sorted;      // ffn_moe_argsort [n_expert, T], descending
    std::vector<float> kept;          // ffn_moe_weights_norm (norm) / ffn_moe_weights_draft_topk (no norm) [N, T]
    int64_t            n_expert = 0;
    int64_t            n_tok    = 0;
};

static bool draftexp_cb(struct ggml_tensor * t, bool ask, void * user_data) {
    auto * st = (draftexp_cb_state *) user_data;
    const std::string sfx = "-" + std::to_string(st->mtp_il);
    const std::string name = t->name;
    auto is = [&](const char * base) { return name == std::string(base) + sfx; };
    const bool hit = is("ffn_moe_topk") || is("ffn_moe_probs") || is("ffn_moe_argsort") || is("ffn_moe_weights_norm") ||
            is("ffn_moe_weights_draft_topk");
    if (ask || !hit) {
        return true;
    }
    auto get = [&](auto & out) {
        GGML_ASSERT(ggml_is_contiguous(t));
        out.resize(ggml_nelements(t));
        ggml_backend_tensor_get(t, out.data(), 0, ggml_nbytes(t));
    };
    if (is("ffn_moe_topk")) {
        st->n_topk = t->ne[0];
    } else if (is("ffn_moe_probs")) {
        st->n_expert = t->ne[0];
        st->n_tok    = t->ne[1];
        get(st->probs);
    } else if (is("ffn_moe_argsort")) {
        get(st->sorted);
    } else {
        get(st->kept);
    }
    return true;
}

static int test_nemochonk_mtp_draft_topk(const size_t seed, const float stdev, const bool norm_w) {
    const char * env = std::getenv("LLAMA_SPEC_DRAFT_TOPK");
    struct restore_env {
        bool present;
        std::string value;
        ~restore_env() { GGML_ASSERT(draftexp_setenv(present ? value.c_str() : nullptr) == 0); }
    } restore { env != nullptr, env ? env : "" };

    const llm_arch arch = LLM_ARCH_NEMOCHONK;
    const uint32_t n_expert = 8, n_used = 4;
    gguf_context_ptr gguf_ctx = get_gguf_ctx(arch, true);
    {
        kv_writer ms(arch, gguf_ctx.get());
        const uint32_t n_layer = 3;
        const uint32_t n_ff = 384;
        std::vector<uint32_t> kv(n_layer), ff(n_layer), ff_exp(n_layer);
        kv[1] = kv[2] = 1;
        ff[0] = n_ff;
        ff_exp[1] = ff_exp[2] = n_ff;
        ms.add_kv(LLM_KV_BLOCK_COUNT, n_layer);
        ms.add_kv(LLM_KV_NEXTN_PREDICT_LAYERS, uint32_t(1));
        ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT_KV, kv);
        ms.add_kv(LLM_KV_FEED_FORWARD_LENGTH, ff);
        ms.add_kv(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, ff_exp);
        ms.add_kv(LLM_KV_ATTENTION_INDEXER_TOP_K, uint32_t(8));
        ms.add_kv(LLM_KV_EXPERT_COUNT, n_expert);
        ms.add_kv(LLM_KV_EXPERT_USED_COUNT, n_used);
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_NORM, norm_w);
    }
    llama_model_ptr model = get_model(gguf_ctx.get(), nullptr, seed, stdev, {}, LLAMA_SPLIT_MODE_LAYER, nullptr, false, true);
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 0; cp.n_threads = 4; cp.n_threads_batch = 4; cp.n_ubatch = 64;

    const uint32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model.get()));
    const uint32_t n_embd  = llama_model_n_embd(model.get());
    const uint32_t n = 12;
    std::vector<llama_token> tok;
    for (uint32_t i = 0; i <= n; i++) { tok.push_back((llama_token) ((7*i + 3) % n_vocab)); }

    // trunk: logits of every position + nextn hidden states; flag set or not, with the trunk MoE layer's top-k width
    auto run_trunk = [&](const char * flag, std::vector<float> & logits, std::vector<float> * h, int64_t & n_topk) {
        GGML_ASSERT(draftexp_setenv(flag) == 0);
        draftexp_cb_state st;
        st.mtp_il = 1;
        llama_context_params tp = cp;
        tp.cb_eval = draftexp_cb;
        tp.cb_eval_user_data = &st;
        llama_context_ptr trunk(llama_init_from_model(model.get(), tp));
        if (!trunk) {
            throw std::runtime_error("failed to create the trunk context");
        }
        llama_set_embeddings_nextn(trunk.get(), true, false);
        common_batch batch(trunk.get());
        for (uint32_t i = 0; i < n; i++) { batch.add(tok[i], i, 0, true); }
        if (llama_process(trunk.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get())) {
            throw std::runtime_error("failed to decode the trunk batch");
        }
        for (uint32_t i = 0; i < n; i++) {
            const float * l = llama_get_logits_ith(trunk.get(), (int32_t) i);
            logits.insert(logits.end(), l, l + n_vocab);
            if (h) {
                const float * r = llama_get_embeddings_nextn_ith(trunk.get(), (int32_t) i);
                if (r == nullptr) {
                    throw std::runtime_error("the trunk returned no nextn embedding");
                }
                h->insert(h->end(), r, r + n_embd);
            }
        }
        n_topk = st.n_topk;
    };
    std::vector<float> trunk_off, trunk_on, h;
    int64_t trunk_k_off = -1, trunk_k_on = -1;
    run_trunk(nullptr, trunk_off, &h, trunk_k_off);
    run_trunk("1", trunk_on, nullptr, trunk_k_on);

    // draft: (token i+1, trunk hidden i) for all positions in one batch, all logits
    auto run_draft = [&](const char * flag, std::vector<float> & logits, draftexp_cb_state & st) {
        GGML_ASSERT(draftexp_setenv(flag) == 0);
        st = {};
        st.mtp_il = 2;
        llama_context_params dp = cp;
        dp.ctx_type = LLAMA_CONTEXT_TYPE_MTP;
        dp.cb_eval = draftexp_cb;
        dp.cb_eval_user_data = &st;
        llama_context_ptr draft(llama_init_from_model(model.get(), dp));
        if (!draft) {
            throw std::runtime_error("failed to create the MTP context");
        }
        llama_batch_ext_ptr batch(llama_batch_ext_init(draft.get()));
        for (uint32_t i = 0; i < n; i++) {
            const int32_t idx = llama_batch_ext_add_token(batch.get(), 0, tok[i + 1]);
            GGML_ASSERT(idx >= 0);
            const llama_pos pos[4] = { (llama_pos) i, (llama_pos) i, (llama_pos) i, 0 };
            llama_batch_ext_set_pos(batch.get(), idx, pos);
            GGML_ASSERT(llama_batch_ext_set_embd_state(batch.get(), idx, { h.data() + (size_t) i*n_embd, 1, n_embd }));
            llama_batch_ext_set_output_logits(batch.get(), idx, true);
        }
        if (llama_process(draft.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get())) {
            throw std::runtime_error("failed to decode the MTP batch");
        }
        for (uint32_t i = 0; i < n; i++) {
            const float * l = llama_get_logits_ith(draft.get(), (int32_t) i);
            logits.insert(logits.end(), l, l + n_vocab);
        }
    };
    auto same_bits = [](const std::vector<float> & a, const std::vector<float> & b) {
        return a.size() == b.size() && !a.empty() && std::memcmp(a.data(), b.data(), a.size()*sizeof(float)) == 0;
    };

    draftexp_cb_state st_off, st_tmp, st_on;
    std::vector<float> d_off, d_zero, d_eq, d_big, d_on;
    run_draft(nullptr, d_off, st_off);
    run_draft("0", d_zero, st_tmp);
    run_draft(std::to_string(n_used).c_str(), d_eq, st_tmp);
    run_draft("64", d_big, st_tmp);
    const int32_t n_keep = 2;
    run_draft(std::to_string(n_keep).c_str(), d_on, st_on);

    bool finite = true;
    for (float x : d_on) { finite &= std::isfinite(x); }

    // the kept weights: sum to 1 per token (norm) or to the full top-k probability sum (no norm)
    double max_err = 0.0;
    bool sums_ok = st_on.n_tok > 0 && st_on.kept.size() == (size_t) n_keep*st_on.n_tok &&
            st_on.probs.size() == (size_t) st_on.n_expert*st_on.n_tok && st_on.sorted.size() == st_on.probs.size();
    for (int64_t t = 0; sums_ok && t < st_on.n_tok; t++) {
        double kept = 0.0, want = 1.0;
        for (int32_t j = 0; j < n_keep; j++) { kept += st_on.kept[(size_t) t*n_keep + j]; }
        if (!norm_w) {
            want = 0.0;
            for (uint32_t j = 0; j < n_used; j++) {
                want += st_on.probs[(size_t) t*st_on.n_expert + st_on.sorted[(size_t) t*st_on.n_expert + j]];
            }
        }
        max_err = std::max(max_err, std::fabs(kept - want)/std::max(1e-6, std::fabs(want)));
    }
    sums_ok = sums_ok && max_err <= 1e-5;

    const bool off_same   = same_bits(d_off, d_zero) && same_bits(d_off, d_eq) && same_bits(d_off, d_big);
    const bool engaged    = !same_bits(d_off, d_on) && st_off.n_topk == n_used && st_on.n_topk == n_keep;
    const bool trunk_same = same_bits(trunk_off, trunk_on) && trunk_k_off == n_used && trunk_k_on == n_used;
    const bool ok = off_same && engaged && trunk_same && finite && sums_ok;
    printf("nemochonk MTP draft top-k (norm_w %d): off/0/%u/64 identical %d, N=%d engaged %d (draft k %lld -> %lld, nmse %.2e), "
           "trunk identical %d (k %lld), weight sums %d (max rel err %.1e), finite %d %s\n",
           (int) norm_w, n_used, (int) off_same, n_keep, (int) engaged, (long long) st_off.n_topk, (long long) st_on.n_topk,
           nmse(d_off, d_on), (int) trunk_same, (long long) trunk_k_on, (int) sums_ok, max_err, (int) finite, ok ? "OK" : "FAIL");
    return !ok;
}

// [NANO-MTPNARROW] Compare the cache after each catch-up, before a draft can overwrite a row or top-k can hide a changed key.
static int nanonarrow_setenv(const char * v) {
#ifdef _WIN32
    return _putenv_s("LLAMA_NANO_MTP_NARROW", v ? v : "");
#else
    return v ? setenv("LLAMA_NANO_MTP_NARROW", v, 1) : unsetenv("LLAMA_NANO_MTP_NARROW");
#endif
}

struct nanonarrow_cb_state {
    bool    counting = false;
    int64_t n_score  = 0; // indexer_score / kqv_out / attention-residual tensors seen while counting
};

static bool nanonarrow_cb(struct ggml_tensor * t, bool ask, void * user_data) {
    auto * st = (nanonarrow_cb_state *) user_data;
    const bool hit = std::strncmp(t->name, "indexer_score", 13) == 0 || std::strncmp(t->name, "kqv_out", 7) == 0 ||
            std::strncmp(t->name, "mtp_attn_residual", 17) == 0;
    if (ask) {
        return hit;
    }
    if (hit && st->counting) {
        st->n_score++;
    }
    return true;
}

static int test_nemochonk_mtp_narrow_mode(
        const size_t seed, const float stdev, const uint32_t indexer_top_k, const bool sj_kvarn, const char * mode_label) {
    const char * env = std::getenv("LLAMA_NANO_MTP_NARROW");
    struct restore_env {
        bool present;
        std::string value;
        ~restore_env() { GGML_ASSERT(nanonarrow_setenv(present ? value.c_str() : nullptr) == 0); }
    } restore { env != nullptr, env ? env : "" };

    const llm_arch arch = LLM_ARCH_NEMOCHONK;
    gguf_context_ptr gguf_ctx = get_gguf_ctx(arch, true);
    {
        kv_writer ms(arch, gguf_ctx.get());
        const uint32_t n_layer = 3;
        const uint32_t n_ff = 384;
        std::vector<uint32_t> kv(n_layer), ff(n_layer), ff_exp(n_layer);
        kv[1] = kv[2] = 1;
        ff[0] = n_ff;
        ff_exp[1] = ff_exp[2] = n_ff;
        ms.add_kv(LLM_KV_BLOCK_COUNT, n_layer);
        ms.add_kv(LLM_KV_NEXTN_PREDICT_LAYERS, uint32_t(1));
        ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT_KV, kv);
        ms.add_kv(LLM_KV_FEED_FORWARD_LENGTH, ff);
        ms.add_kv(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, ff_exp);
        ms.add_kv(LLM_KV_ATTENTION_INDEXER_TOP_K, indexer_top_k);
        if (sj_kvarn) {
            ms.add_kv(LLM_KV_CONTEXT_LENGTH,          uint32_t(512));
            ms.add_kv(LLM_KV_ATTENTION_KEY_LENGTH,    uint32_t(256));
            ms.add_kv(LLM_KV_ATTENTION_VALUE_LENGTH,  uint32_t(256));
        }
    }
    llama_model_ptr model = get_model(gguf_ctx.get(), nullptr, seed, stdev, {}, LLAMA_SPLIT_MODE_LAYER, nullptr, false, true);
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 0; cp.n_threads = 4; cp.n_threads_batch = 4; cp.n_ubatch = 64;
    llama_context_ptr trunk(llama_init_from_model(model.get(), cp));
    if (!trunk) {
        throw std::runtime_error("failed to create the trunk context");
    }
    const uint32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model.get()));
    const uint32_t n_embd  = llama_model_n_embd(model.get());
    const uint32_t n = 24;
    std::vector<llama_token> tok;
    for (uint32_t i = 0; i <= n; i++) { tok.push_back((llama_token) ((11*i + 5) % n_vocab)); }
    llama_set_embeddings_nextn(trunk.get(), true, false);
    {
        common_batch batch(trunk.get());
        for (uint32_t i = 0; i < n; i++) { batch.add(tok[i], i, 0, true); }
        if (llama_process(trunk.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get())) {
            throw std::runtime_error("failed to decode the trunk batch");
        }
    }
    std::vector<float> h((size_t) n*n_embd);
    for (uint32_t i = 0; i < n; i++) {
        const float * r = llama_get_embeddings_nextn_ith(trunk.get(), (int32_t) i);
        if (r == nullptr) {
            throw std::runtime_error("the trunk returned no nextn embedding");
        }
        std::copy(r, r + n_embd, h.begin() + (size_t) i*n_embd);
    }

    struct result {
        std::vector<float> logits;
        std::vector<std::vector<uint8_t>> states;
        int64_t n_attn = 0;
    };

    // nextn: 0 = masked (as common/speculative.cpp sets the draft context), 1 = unmasked reader, 2 = not requested
    auto run = [&](const char * flag, int nextn, bool toggle = false) {
        result out;
        GGML_ASSERT(nanonarrow_setenv(flag) == 0);
        nanonarrow_cb_state st;
        llama_context_params dp = cp;
        dp.ctx_type = LLAMA_CONTEXT_TYPE_MTP;
        dp.cb_eval = nanonarrow_cb;
        dp.cb_eval_user_data = &st;
        if (sj_kvarn) {
            dp.flash_attn_type       = LLAMA_FLASH_ATTN_TYPE_ENABLED;
            dp.sj_kvarn_bits_k       = 4;
            dp.sj_kvarn_bits_v       = 4;
            dp.sj_kvarn_sink         = 64;
            dp.sj_kvarn_tail         = 128;
            dp.sj_kvarn_tail_max     = 0;
            dp.sj_kvarn_body_type    = GGML_TYPE_F32;
            dp.sj_kvarn_staging_type = GGML_TYPE_Q8_0;
            dp.sj_kvarn_sink_type    = GGML_TYPE_COUNT;
        }
        llama_context_ptr draft(llama_init_from_model(model.get(), dp));
        if (!draft) {
            throw std::runtime_error("failed to create the MTP context");
        }
        if (nextn != 2) {
            llama_set_embeddings_nextn(draft.get(), true, /*masked*/ nextn == 0);
        }
        auto decode = [&](uint32_t i0, uint32_t cnt, bool logits) {
            llama_batch_ext_ptr batch(llama_batch_ext_init(draft.get()));
            for (uint32_t i = i0; i < i0 + cnt; i++) {
                const int32_t idx = llama_batch_ext_add_token(batch.get(), 0, tok[i + 1]);
                GGML_ASSERT(idx >= 0);
                const llama_pos pos[4] = { (llama_pos) i, (llama_pos) i, (llama_pos) i, 0 };
                llama_batch_ext_set_pos(batch.get(), idx, pos);
                GGML_ASSERT(llama_batch_ext_set_embd_state(batch.get(), idx, { h.data() + (size_t) i*n_embd, 1, n_embd }));
                llama_batch_ext_set_output_logits(batch.get(), idx, logits);
            }
            st.counting = !logits;
            if (llama_process(draft.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get())) {
                throw std::runtime_error("failed to decode the MTP batch");
            }
            st.counting = false;
            if (logits) {
                const float * l = llama_get_logits_ith(draft.get(), (int32_t) cnt - 1);
                if (!l) {
                    throw std::runtime_error("missing MTP draft logits");
                }
                out.logits.insert(out.logits.end(), l, l + n_vocab);
            } else {
                // Full hybrid sequence state includes the attention K/V and the separate indexer cache.
                auto & state = out.states.emplace_back(llama_state_seq_get_size(draft.get(), 0));
                if (state.empty() || llama_state_seq_get_data(draft.get(), state.data(), state.size(), 0) != state.size()) {
                    throw std::runtime_error("failed to save MTP catch-up state");
                }
            }
        };
        if (toggle) {
            // Once the recurrent input layout settles, successive rows can reuse the same catch-up plan.
            decode(0, 1, false);
            for (uint32_t i = 1; i <= 3; ++i) {
                const bool narrow = i == 2;
                GGML_ASSERT(nanonarrow_setenv(narrow ? "1" : "0") == 0);
                const auto before = st.n_score;
                decode(i, 1, false);
                if ((st.n_score == before) != narrow) {
                    throw std::runtime_error("MTP catch-up reused the wrong graph after a flag change");
                }
            }
            return out;
        }

        // M1 advances by one row on rejection and two on acceptance.
        decode(0, 4, false);
        for (uint32_t i = 4, cnt = 1; i + cnt < n; cnt = 3 - cnt) {
            decode(i, cnt, false);
            i += cnt;
            decode(i, 1, true);
            if (!llama_memory_seq_rm(llama_get_memory(draft.get()), 0, (llama_pos) i, -1)) {
                throw std::runtime_error("failed to remove the MTP draft row");
            }
        }
        out.n_attn = st.n_score;
        return out;
    };

    int rc = 0;
    const bool def_narrow = !ggml_defaults_legacy();
    static const char * nextn_name[3] = { "masked", "unmasked", "off" };
    for (const int nextn : { 0, 1, 2 }) {
        const auto off = run("0", nextn);
        const auto on  = run("1", nextn);
        const auto def = run(nullptr, nextn); // default-ON unless LLAMA_DEFAULTS=legacy
        bool finite = !off.logits.empty() && off.logits.size() == on.logits.size() && def.logits.size() == on.logits.size();
        for (float x : on.logits) { finite &= std::isfinite(x); }
        const bool same = finite && std::memcmp(off.logits.data(), on.logits.data(), off.logits.size()*sizeof(float)) == 0 &&
                std::memcmp(off.logits.data(), def.logits.data(), off.logits.size()*sizeof(float)) == 0;
        const bool same_cache = !off.states.empty() && off.states == on.states && off.states == def.states;
        // masked or no nextn: the narrow graph must engage when enabled; unmasked nextn reader keeps the full graph
        const bool def_engaged_ok = (nextn != 1 && def_narrow) ? (def.n_attn == 0) : (def.n_attn == off.n_attn);
        const bool engaged_ok = off.n_attn > 0 && (nextn != 1 ? (on.n_attn == 0) : (on.n_attn == off.n_attn)) && def_engaged_ok;
        const bool ok = same && same_cache && engaged_ok;
        printf("nemochonk MTP narrow catch-up (%s, top_k=%u, sj=%d), nextn %s: %zu draft rows bit-identical %s, %zu cache states bit-identical %s, catch-up attention tensors off %" PRId64 " on %" PRId64 " def %" PRId64 " %s\n",
                mode_label, indexer_top_k, (int) sj_kvarn, nextn_name[nextn], off.logits.size()/n_vocab, same ? "yes" : "NO", off.states.size(), same_cache ? "yes" : "NO", off.n_attn, on.n_attn, def.n_attn, ok ? "OK" : "FAIL");
        rc |= !ok;
    }
    run("0", 0, true);
    return rc;
}

static int test_nemochonk_mtp_narrow(const size_t seed, const float stdev) {
    int rc = 0;
    rc |= test_nemochonk_mtp_narrow_mode(seed, stdev, 8,   false, "sparse-f16");
    rc |= test_nemochonk_mtp_narrow_mode(seed, stdev, 512, false, "dense-f16");
    rc |= test_nemochonk_mtp_narrow_mode(seed, stdev, 8,   true,  "sparse-sjkvarn44");
    return rc;
}

static int nanoidxpf_setenv(const char * val) {
#ifdef _WIN32
    return _putenv_s("LLAMA_NANO_IDX_PREFILL", val ? val : "");
#else
    return val ? setenv("LLAMA_NANO_IDX_PREFILL", val, 1) : unsetenv("LLAMA_NANO_IDX_PREFILL");
#endif
}

static int llamadefaults_setenv(const char * val) {
#ifdef _WIN32
    return _putenv_s("LLAMA_DEFAULTS", val ? val : "");
#else
    return val ? setenv("LLAMA_DEFAULTS", val, 1) : unsetenv("LLAMA_DEFAULTS");
#endif
}

struct nanoidxpf_cb_state {
    int64_t n_lid_mrange     = 0;
    int64_t n_lid_dense      = 0;
    int64_t n_topk_radix     = 0;
    int64_t n_topk_mr        = 0;
    int64_t n_topk_plain     = 0;
    int64_t n_sel_packed     = 0;
    int64_t n_sel_dense      = 0;

    void reset() { *this = {}; }
};

static bool nanoidxpf_cb(struct ggml_tensor * t, bool ask, void * user_data) {
    auto * st = (nanoidxpf_cb_state *) user_data;
    const bool is_lid = t->op == GGML_OP_LIGHTNING_INDEXER;
    const bool is_tk  = t->op == GGML_OP_TOP_K && t->src[0] != nullptr && t->src[0]->op == GGML_OP_LIGHTNING_INDEXER;
    const bool is_sel = t->op == GGML_OP_TOP_K_MASK;
    if (ask) {
        return is_lid || is_tk || is_sel;
    }
    if (is_lid) {
        if (t->src[3] != nullptr && t->src[3]->type == GGML_TYPE_I32 && t->src[3]->ne[0] == 2) {
            st->n_lid_mrange++;
        } else {
            st->n_lid_dense++;
        }
    } else if (is_tk) {
        if (t->op_params[1] == 1) {
            st->n_topk_radix++;
        } else if (t->op_params[0] == 1) {
            st->n_topk_mr++;
        } else {
            st->n_topk_plain++;
        }
    } else if (is_sel) {
        if (t->type == GGML_TYPE_I32 && t->op_params[0] == 3) {
            st->n_sel_packed++;
        } else {
            st->n_sel_dense++;
        }
    }
    return true;
}

// Verify LLAMA_NANO_IDX_PREFILL (default ON; =0 or LLAMA_DEFAULTS=legacy off) engages mrange + packed_sel + radix_hint
// strictly for prefill (n_tok_s > 16) while decode/verify batches (n_tok_s <= 16) stay on the zero-cost dense path
// (mrange=0, packed_sel=0, radix_hint=0), and unified multi-slot contexts (kv_unified && n_seq_max > 1) keep
// mrange=0 / packed_sel=0 while retaining sub-tiling + radix top-k above 16 rows. Checks routing via cb_eval and graph
// reuse via n_reused.
static int test_nemochonk_idx_prefill_threshold(const size_t seed, const float stdev) {
    const char * env = std::getenv("LLAMA_NANO_IDX_PREFILL");
    const char * env_def = std::getenv("LLAMA_DEFAULTS");
    struct restore_env {
        bool present;
        std::string value;
        bool def_present;
        std::string def_value;
        ~restore_env() {
            GGML_ASSERT(nanoidxpf_setenv(present ? value.c_str() : nullptr) == 0);
            GGML_ASSERT(llamadefaults_setenv(def_present ? def_value.c_str() : nullptr) == 0);
        }
    } restore { env != nullptr, env ? env : "", env_def != nullptr, env_def ? env_def : "" };

    const llm_arch arch = LLM_ARCH_NEMOCHONK;
    gguf_context_ptr gguf_ctx = get_gguf_ctx(arch, true);
    {
        kv_writer ms(arch, gguf_ctx.get());
        ms.add_kv(LLM_KV_CONTEXT_LENGTH,               uint32_t(256));
        ms.add_kv(LLM_KV_ATTENTION_KEY_LENGTH,         uint32_t(256));
        ms.add_kv(LLM_KV_ATTENTION_VALUE_LENGTH,       uint32_t(256));
        ms.add_kv(LLM_KV_ATTENTION_INDEXER_HEAD_COUNT, uint32_t(4));
        ms.add_kv(LLM_KV_ATTENTION_INDEXER_KEY_LENGTH, uint32_t(128));
        ms.add_kv(LLM_KV_ATTENTION_INDEXER_TOP_K,      uint32_t(16));
    }
    llama_model_ptr model = get_model(gguf_ctx.get(), nullptr, seed, stdev, {});
    const uint32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model.get()));
    const bool check_sub_tile = std::getenv("LLAMA_NANO_IDX_TILE") == nullptr;

    auto verify_step_ops = [&](const char * label, size_t step, uint32_t w, bool expect_pf, const nanoidxpf_cb_state & st) {
        const bool ok_step = expect_pf
                ? (st.n_lid_mrange > 0 && st.n_lid_dense == 0 &&
                   st.n_topk_radix > 0 && st.n_topk_mr == 0 && st.n_topk_plain == 0 &&
                   st.n_sel_packed > 0 && st.n_sel_dense == 0 &&
                   (!check_sub_tile || w <= 32 || st.n_lid_mrange >= 2))
                : (st.n_lid_mrange == 0 && st.n_lid_dense > 0 &&
                   st.n_topk_radix == 0 && (st.n_topk_mr + st.n_topk_plain) > 0 &&
                   st.n_sel_packed == 0 && st.n_sel_dense > 0);
        if (!ok_step) {
            fprintf(stderr,
                    "nemochonk idx-prefill %s step %zu (w=%u, expect_pf=%d) FAILED: "
                    "lid(mrange=%lld, dense=%lld) topk(radix=%lld, mr=%lld, plain=%lld) sel(packed=%lld, dense=%lld)\n",
                    label, step, w, (int) expect_pf,
                    (long long) st.n_lid_mrange, (long long) st.n_lid_dense,
                    (long long) st.n_topk_radix, (long long) st.n_topk_mr, (long long) st.n_topk_plain,
                    (long long) st.n_sel_packed, (long long) st.n_sel_dense);
            throw std::runtime_error("nemochonk idx-prefill threshold routing mismatch");
        }
    };

    // 1. Single-sequence boundary & transition test:
    //    48 (>32 sub_tile+mrange), 17 (exact lower prefill boundary), 16 (exact upper dense boundary),
    //    8 (verify dense), 3 repeated (verify reuse), 1 repeated (decode reuse), 20 repeated (prefill reuse).
    const std::vector<uint32_t> widths = { 48, 17, 16, 8, 3, 3, 1, 1, 20, 20 };
    uint32_t total_tok = 0;
    for (uint32_t w : widths) { total_tok += w; }
    std::vector<llama_token> toks(total_tok);
    for (uint32_t i = 0; i < total_tok; ++i) {
        toks[i] = (llama_token) ((13 * i + 7) % n_vocab);
    }

    auto run_single = [&](const char * flag, bool idx_pf_enabled) -> std::vector<float> {
        GGML_ASSERT(nanoidxpf_setenv(flag) == 0);
        nanoidxpf_cb_state st;
        llama_context_params cp = llama_context_default_params();
        cp.n_ctx             = 256;
        cp.n_batch           = 64;
        cp.n_ubatch          = 64;
        cp.n_seq_max         = 1;
        cp.n_threads         = 4;
        cp.n_threads_batch   = 4;
        cp.flash_attn_type   = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        cp.cb_eval           = nanoidxpf_cb;
        cp.cb_eval_user_data = &st;
        llama_context_ptr lctx(llama_init_from_model(model.get(), cp));
        if (!lctx) {
            throw std::runtime_error("failed to create nemochonk idx-prefill threshold context");
        }

        std::vector<float> logits;
        uint32_t pos = 0;
        for (size_t step = 0; step < widths.size(); ++step) {
            const uint32_t w = widths[step];
            const int32_t reused_before = llama_perf_context(lctx.get()).n_reused;
            st.reset();
            common_batch batch(lctx.get());
            for (uint32_t i = 0; i < w; ++i) {
                batch.add(toks[pos + i], (llama_pos) (pos + i), 0, i + 1 == w);
            }
            if (llama_process(lctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get())) {
                throw std::runtime_error("failed to decode nemochonk idx-prefill threshold batch");
            }
            pos += w;

            const float * l = llama_get_logits_ith(lctx.get(), (int32_t) w - 1);
            if (!l) {
                throw std::runtime_error("missing logits in nemochonk idx-prefill threshold test");
            }
            logits.insert(logits.end(), l, l + n_vocab);

            verify_step_ops(idx_pf_enabled ? "single-on" : "single-off", step, w, idx_pf_enabled && w > 16, st);

            // Repeated identical-width steps (w=3, w=1, w=20) must reuse the cached compute graph.
            if (step > 0 && widths[step] == widths[step - 1]) {
                const int32_t reused_after = llama_perf_context(lctx.get()).n_reused;
                if (reused_after <= reused_before) {
                    fprintf(stderr, "nemochonk idx-prefill step %zu (w=%u) FAILED graph reuse: n_reused %d -> %d\n",
                            step, w, reused_before, reused_after);
                    throw std::runtime_error("nemochonk idx-prefill graph reuse failed");
                }
            }
        }
        return logits;
    };

    GGML_ASSERT(llamadefaults_setenv(nullptr) == 0);
    const std::vector<float> off = run_single("0", false);
    const std::vector<float> on  = run_single("1", true);
    const std::vector<float> def = run_single(nullptr, true); // default ON when LLAMA_DEFAULTS is unset
    // Note: toggling LLAMA_DEFAULTS mid-process only affects per-call flags (like nc_idx_prefill_enabled);
    // CUDA static-latched defaults are unaffected in-process, which is fine for this IDX routing assertion.
    GGML_ASSERT(llamadefaults_setenv("legacy") == 0);
    const std::vector<float> leg = run_single(nullptr, false); // LLAMA_DEFAULTS=legacy turns default OFF
    GGML_ASSERT(llamadefaults_setenv(nullptr) == 0);
    bool finite = !off.empty() && off.size() == on.size() && def.size() == on.size() && leg.size() == on.size();
    for (float x : on)  { finite &= std::isfinite(x); }
    for (float x : def) { finite &= std::isfinite(x); }
    for (float x : leg) { finite &= std::isfinite(x); }
    const double e = finite ? std::max({ nmse(off, on), nmse(off, def), nmse(off, leg) }) : 1.0;

    // 2. Multi-stream (kv_unified=false, n_seq_max=2): 2 x 12 = 24 total tokens has n_tok_s = 12 <= 16 -> dense.
    //    Then 2 x 20 = 40 total tokens has n_tok_s = 20 > 16 -> mrange + packed + radix.
    GGML_ASSERT(nanoidxpf_setenv("1") == 0);
    {
        nanoidxpf_cb_state st;
        llama_context_params cp = llama_context_default_params();
        cp.n_ctx             = 512; // 256 per stream (% 128 == 0, > top_k=16)
        cp.n_batch           = 64;
        cp.n_ubatch          = 64;
        cp.n_seq_max         = 2;
        cp.kv_unified        = false;
        cp.n_threads         = 4;
        cp.n_threads_batch   = 4;
        cp.flash_attn_type   = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        cp.cb_eval           = nanoidxpf_cb;
        cp.cb_eval_user_data = &st;
        llama_context_ptr lctx(llama_init_from_model(model.get(), cp));
        if (!lctx) {
            throw std::runtime_error("failed to create nemochonk multi-stream idx-prefill context");
        }
        uint32_t pos = 0;
        size_t ms_step = 0;
        for (const uint32_t w_per_seq : { 12u, 20u }) {
            st.reset();
            common_batch batch(lctx.get());
            for (int32_t s = 0; s < 2; ++s) {
                for (uint32_t i = 0; i < w_per_seq; ++i) {
                    batch.add((llama_token) ((17 * (pos + i) + s + 3) % n_vocab), (llama_pos) (pos + i), s, i + 1 == w_per_seq);
                }
            }
            if (llama_process(lctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get())) {
                throw std::runtime_error("failed to decode nemochonk multi-stream idx-prefill batch");
            }
            pos += w_per_seq;
            verify_step_ops("multistream", ms_step++, w_per_seq, w_per_seq > 16, st);
        }
    }

    // 3. Unified multi-sequence (kv_unified=true, n_seq_max=20): mrange & packed_sel stay OFF for reserve/interleaving
    //    safety, while n_tok_s > 16 still retains radix top-k and sub-tiling (saving score VRAM on multi-slot server prefill).
    {
        nanoidxpf_cb_state st;
        llama_context_params cp = llama_context_default_params();
        cp.n_ctx             = 256;
        cp.n_batch           = 64;
        cp.n_ubatch          = 64;
        cp.n_seq_max         = 20;
        cp.kv_unified        = true;
        cp.n_threads         = 4;
        cp.n_threads_batch   = 4;
        cp.flash_attn_type   = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        cp.cb_eval           = nanoidxpf_cb;
        cp.cb_eval_user_data = &st;
        llama_context_ptr lctx(llama_init_from_model(model.get(), cp));
        if (!lctx) {
            throw std::runtime_error("failed to create nemochonk unified multi-seq idx-prefill context");
        }
        // (a) 20 single-token slots: dense mask (mrange=0, packed_sel=0) + radix top-k (n_tok_s=20 > 16)
        st.reset();
        {
            common_batch batch(lctx.get());
            for (int32_t s = 0; s < 20; ++s) {
                batch.add((llama_token) ((19 * s + 1) % n_vocab), 0, s, true);
            }
            if (llama_process(lctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get())) {
                throw std::runtime_error("failed to decode nemochonk unified multi-seq batch");
            }
        }
        if (!(st.n_lid_mrange == 0 && st.n_lid_dense > 0 &&
              st.n_topk_radix > 0 && st.n_topk_mr == 0 && st.n_topk_plain == 0 &&
              st.n_sel_packed == 0 && st.n_sel_dense > 0)) {
            fprintf(stderr,
                    "nemochonk unified-20seq FAILED: lid(mrange=%lld, dense=%lld) topk(radix=%lld, mr=%lld, plain=%lld) sel(packed=%lld, dense=%lld)\n",
                    (long long) st.n_lid_mrange, (long long) st.n_lid_dense,
                    (long long) st.n_topk_radix, (long long) st.n_topk_mr, (long long) st.n_topk_plain,
                    (long long) st.n_sel_packed, (long long) st.n_sel_dense);
            throw std::runtime_error("nemochonk unified multi-seq routing mismatch");
        }
        // (b) 48-token single-slot prefill in unified multi-slot server: dense mask (mrange=0, packed_sel=0) + sub-tiled radix top-k
        st.reset();
        {
            common_batch batch(lctx.get());
            for (uint32_t i = 0; i < 48; ++i) {
                batch.add((llama_token) ((23 * i + 5) % n_vocab), (llama_pos) (i + 1), 0, i + 1 == 48);
            }
            if (llama_process(lctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get())) {
                throw std::runtime_error("failed to decode nemochonk unified 48-tok prefill batch");
            }
        }
        if (!(st.n_lid_mrange == 0 && st.n_lid_dense >= (check_sub_tile ? 2 : 1) &&
              st.n_topk_radix >= (check_sub_tile ? 2 : 1) && st.n_topk_mr == 0 && st.n_topk_plain == 0 &&
              st.n_sel_packed == 0 && st.n_sel_dense > 0)) {
            fprintf(stderr,
                    "nemochonk unified-48pf FAILED: lid(mrange=%lld, dense=%lld) topk(radix=%lld, mr=%lld, plain=%lld) sel(packed=%lld, dense=%lld)\n",
                    (long long) st.n_lid_mrange, (long long) st.n_lid_dense,
                    (long long) st.n_topk_radix, (long long) st.n_topk_mr, (long long) st.n_topk_plain,
                    (long long) st.n_sel_packed, (long long) st.n_sel_dense);
            throw std::runtime_error("nemochonk unified 48-tok prefill sub-tile mismatch");
        }
        // (c) 8-token decode in unified multi-slot server: dense mask + non-radix decode top-k (n_tok_s=8 <= 16)
        st.reset();
        {
            common_batch batch(lctx.get());
            for (int32_t s = 0; s < 8; ++s) {
                batch.add((llama_token) ((29 * s + 3) % n_vocab), (llama_pos) (s == 0 ? 49 : 1), s, true);
            }
            if (llama_process(lctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get())) {
                throw std::runtime_error("failed to decode nemochonk unified 8-seq batch");
            }
        }
        verify_step_ops("unified-8seq", 2, 8, false, st);
    }

    const bool ok = finite && e <= 1e-6;
    printf("nemochonk idx-prefill threshold (single >16/<=16 + reuse + multistream + unified-20/48/8): %zu steps nmse %.2e %s\n",
            widths.size(), e, ok ? "OK" : "FAIL");
    return ok ? 0 : 1;
}

// [B1] the layer-major prompt order (LLAMA_B1) against the normal one on the CPU: every ubatch applied first, then
// each layer range over all ubatches (llama_b1_reference_decode). The expert streaming of llama_b1 needs a GPU and is
// not run here; what is checked is what the order changes: the layer-range graphs, the hidden state and side rows
// handed between ranges, and the memory's per-ubatch views (masks, window ring, compressor state). The prompt is
// longer than the window cache ring (later ubatches reuse the cells of earlier ones), with odd ubatch boundaries (ratio-2
// blocks split between ubatches), then single-token steps decode from the memory the prompt left
// [B1KEEP] llama_b1::kept_runs on random slot maps: the device-to-device runs taken from the kept cache bank plus the
// pieces for the experts left in `rest` must put every wanted expert's bytes (and nothing else) at its place in the
// layer slot, as a whole read from the host would
static bool test_b1_kept_runs(const size_t seed) {
    std::mt19937 rng((uint32_t) seed + 7u);
    const size_t eb = 8; // bytes per expert
    for (int it = 0; it < 4000; ++it) {
        const uint32_t n_exp   = 1 + rng() % 64;
        const int32_t  n_slots = 1 + (int32_t) (rng() % 80);
        const int32_t  n_keep  = (int32_t) (rng() % (n_slots + 1));
        std::vector<uint8_t> host(n_exp*eb), bank((size_t) n_slots*eb), dst(n_exp*eb), want(n_exp);
        for (auto & b : host) { b = (uint8_t) rng(); }
        for (auto & b : bank) { b = (uint8_t) rng(); }
        for (auto & b : dst)  { b = (uint8_t) rng(); }
        const std::vector<uint8_t> dst0 = dst;
        std::vector<int32_t> slots(n_exp, it % 2 ? n_slots : -1); // uncached: n_slots or past it (or -1)
        std::vector<int32_t> free_slots((size_t) n_slots);
        for (int32_t s = 0; s < n_slots; ++s) { free_slots[s] = s; }
        std::shuffle(free_slots.begin(), free_slots.end(), rng);
        if (it % 3 == 0) {
            std::sort(free_slots.begin(), free_slots.end()); // consecutive experts in consecutive slots: long runs
        }
        size_t next = 0;
        for (uint32_t e = 0; e < n_exp; ++e) {
            want[e] = rng() % 3 != 0;
            if (next < free_slots.size() && rng() % 4 != 0) {
                slots[e] = free_slots[next++];
                memcpy(bank.data() + (size_t) slots[e]*eb, host.data() + e*eb, eb);
            }
        }
        std::vector<uint8_t> rest = want;
        const auto runs = llama_b1::kept_runs(slots.data(), n_keep, rest);
        for (const auto & r : runs) {
            if (r.s0 < 0 || r.s0 + (int32_t) r.n > n_keep || r.e0 + r.n > n_exp) {
                return false;
            }
            memcpy(dst.data() + r.e0*eb, bank.data() + (size_t) r.s0*eb, r.n*eb);
        }
        for (const auto & [first, count] : llama_b1::expert_runs(rest)) {
            memcpy(dst.data() + first*eb, host.data() + first*eb, count*eb);
        }
        for (uint32_t e = 0; e < n_exp; ++e) {
            const bool kept = slots[e] >= 0 && slots[e] < n_keep;
            const uint8_t * expect = want[e] ? host.data() + e*eb : dst0.data() + e*eb;
            if (memcmp(dst.data() + e*eb, expect, eb) != 0 || rest[e] != (want[e] && !kept)) {
                return false;
            }
        }
    }
    return true;
}

static int test_b1_layer_major(const std::string & arch_filter, const size_t seed, const float stdev, const int verbosity) {
    struct user_data_t {
        struct {
            ggml_log_callback callback;
            void * user_data;
        } log_old;

        int verbosity;

        user_data_t(int verbosity) : verbosity(verbosity) {
            llama_log_get(&log_old.callback, &log_old.user_data);
        }
    };
    user_data_t ud(verbosity);

    llama_log_set([](ggml_log_level level, const char * text, void * user_data) {
        const user_data_t * ud = (const user_data_t *) user_data;
        int verbosity = common_log_get_verbosity(level);
        if (verbosity <= ud->verbosity) {
            ud->log_old.callback(level, text, ud->log_old.user_data);
        }
    }, &ud);

    const uint32_t n_prompt = 333; // the window ring holds 256 cells (n_swa + n_ubatch, padded)
    const uint32_t n_probe  = 3;
    const uint32_t n_ubatch = 13;

    size_t n_tests  = 0;
    size_t n_failed = 0;
    {
        const bool ok = test_b1_kept_runs(seed);
        n_tests++;
        n_failed += ok ? 0 : 1;
        LOG("|%15s|%30s|%4s|\n", "b1-keep", "kept-cache device copy runs", ok ? "OK" : "FAIL");
    }
    for (const llm_arch arch : { LLM_ARCH_DEEPSEEK41, LLM_ARCH_QWEN4EXP }) {
        if (!arch_matches(arch_filter, arch)) {
            continue;
        }
        gguf_context_ptr gguf_ctx = get_gguf_ctx(arch, true);
        // a top-k and a candidate count below the compressed rows of the prompt, so that the selections matter
        gguf_set_val_u32(gguf_ctx.get(), llama_arch_kv_name(arch, LLM_KV_ATTENTION_INDEXER_TOP_K).c_str(), 8);
        gguf_set_val_u32(gguf_ctx.get(), llama_arch_kv_name(arch, LLM_KV_ATTENTION_INDEXER_CANDIDATE_TOP_K_BLOCKS).c_str(), 3);
        llama_model_ptr model = get_model(gguf_ctx.get(), nullptr, seed, stdev, {});
        const uint32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model.get()));
        const int32_t  n_layer = llama_model_n_layer(model.get());
        const std::vector<llama_token> tokens_all = get_tokens(n_prompt + n_probe, n_vocab, seed);

        // [B1R] a model with more experts than a short-vocabulary prompt routes to (deepseek41 routed-only case)
        llama_model_ptr model_sparse;
        std::vector<llama_token> tokens_sparse;
        if (arch == LLM_ARCH_DEEPSEEK41) {
            gguf_context_ptr gguf_sparse = get_gguf_ctx(arch, true);
            gguf_set_val_u32(gguf_sparse.get(), llama_arch_kv_name(arch, LLM_KV_ATTENTION_INDEXER_TOP_K).c_str(), 8);
            gguf_set_val_u32(gguf_sparse.get(), llama_arch_kv_name(arch, LLM_KV_ATTENTION_INDEXER_CANDIDATE_TOP_K_BLOCKS).c_str(), 3);
            gguf_set_val_u32(gguf_sparse.get(), llama_arch_kv_name(arch, LLM_KV_EXPERT_COUNT).c_str(), 32);
            model_sparse = get_model(gguf_sparse.get(), nullptr, seed, stdev, {});
            for (uint32_t i = 0; i < n_prompt + n_probe; ++i) {
                tokens_sparse.push_back(tokens_all[i % 3]);
            }
        }

        std::vector<std::vector<int32_t>> splits = { {} };
        std::vector<int32_t> each;
        for (int32_t il = 1; il < n_layer; ++il) {
            each.push_back(il);
        }
        splits.push_back(each);
        if (arch == LLM_ARCH_DEEPSEEK41) {
            splits.push_back({ 3 });    // the second range reuses a top-k and the KV of layer 2
            splits.push_back({ 1, 5 }); // the candidate source and its consumer in one range
        }

        for (const bool fa : { false, true }) {
            if (!fa && arch == LLM_ARCH_QWEN4EXP) {
                continue; // its sparse attention needs flash attention
            }
            llama_context_params ctx_params = llama_context_default_params();
            ctx_params.n_ctx           = 1024;
            ctx_params.n_batch         = 1024;
            ctx_params.swa_full        = false;
            ctx_params.n_ubatch        = n_ubatch;
            ctx_params.n_threads       = 4;
            ctx_params.n_threads_batch = 4;
            ctx_params.flash_attn_type = fa ? LLAMA_FLASH_ATTN_TYPE_ENABLED : LLAMA_FLASH_ATTN_TYPE_DISABLED;

            // the normal order, then the single-token steps
            auto run = [&](const std::vector<int32_t> * ranges, std::vector<float> & out, bool packed = false,
                    int64_t * skipped = nullptr, llama_model * mdl = nullptr, const std::vector<llama_token> * toks = nullptr) -> int {
                const std::vector<llama_token> & tokens = toks ? *toks : tokens_all;
                llama_context_ptr lctx(llama_init_from_model(mdl ? mdl : model.get(), ctx_params));
                if (!lctx) {
                    return -100;
                }
                out.clear();
                llama_batch_ext_ptr batch(llama_batch_ext_init(lctx.get()));
                for (uint32_t i = 0; i < n_prompt; ++i) {
                    const int32_t idx = llama_batch_ext_add_token(batch.get(), 0, tokens[i]);
                    const llama_pos pos[4] = { (llama_pos) i, (llama_pos) i, (llama_pos) i, 0 };
                    llama_batch_ext_set_pos(batch.get(), idx, pos);
                    llama_batch_ext_set_output_logits(batch.get(), idx, true);
                }
                if (ranges) {
                    const int ret = llama_b1_reference_decode(lctx.get(), batch.get(), *ranges, out, packed, skipped);
                    if (ret != 0) {
                        return ret;
                    }
                } else {
                    const int ret = llama_process(lctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get());
                    if (ret != 0) {
                        return ret;
                    }
                    for (uint32_t i = 0; i < n_prompt; ++i) {
                        const float * l = llama_get_logits_ith(lctx.get(), i);
                        out.insert(out.end(), l, l + n_vocab);
                    }
                }
                for (uint32_t i = n_prompt; i < n_prompt + n_probe; ++i) {
                    llama_batch_ext_clear(batch.get());
                    const int32_t idx = llama_batch_ext_add_token(batch.get(), 0, tokens[i]);
                    const llama_pos pos[4] = { (llama_pos) i, (llama_pos) i, (llama_pos) i, 0 };
                    llama_batch_ext_set_pos(batch.get(), idx, pos);
                    llama_batch_ext_set_output_logits(batch.get(), idx, true);
                    const int ret = llama_process(lctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get());
                    if (ret != 0) {
                        return ret;
                    }
                    const float * l = llama_get_logits_ith(lctx.get(), 0);
                    out.insert(out.end(), l, l + n_vocab);
                }
                return 0;
            };

            ud.verbosity = verbosity;
            std::vector<float> ref;
            const int ret_ref = run(nullptr, ref);
            if (ret_ref != 0) {
                LOG("%s FA=%d: the normal decode failed (%d)\n", llama_arch_name(arch), fa, ret_ref);
                n_tests++;
                n_failed++;
                continue;
            }
            // the packed whole-group FFN (deepseek41): every layer its own range; the routed experts run once over all
            // rows and their outputs are added in expert order, so the result matches up to rounding, not bit for bit
            std::vector<std::vector<int32_t>> runs = splits;
            const size_t n_exact = runs.size();
            if (arch == LLM_ARCH_DEEPSEEK41) {
                runs.push_back(each);
            }
            for (size_t si = 0; si < runs.size(); ++si) {
                const auto & ranges = runs[si];
                const bool packed = si >= n_exact;
                std::string name;
                for (int32_t e : ranges) {
                    name += (name.empty() ? "" : ",") + std::to_string(e);
                }
                if (packed) {
                    name += " packed FFN";
                }
                std::vector<float> got;
                const int ret = run(&ranges, got, packed);
                n_tests++;
                if (ret != 0 || got.size() != ref.size()) {
                    n_failed++;
                    LOG("%s FA=%d ranges [%s]: \033[1;31mERROR\033[0m (%d, %zu of %zu logits)\n", llama_arch_name(arch), fa,
                            name.c_str(), ret, got.size(), ref.size());
                    continue;
                }
                // same ops on the same rows: the CPU result is expected to be bit-identical
                double max_diff = 0.0;
                size_t first_bad = SIZE_MAX;
                for (size_t i = 0; i < ref.size(); ++i) {
                    const double d = std::fabs((double) ref[i] - (double) got[i]);
                    if (!(d <= max_diff)) {
                        max_diff = std::isnan(d) ? INFINITY : d;
                    }
                    if (first_bad == SIZE_MAX && !(d == 0.0)) {
                        first_bad = i;
                    }
                }
                const bool ok = packed ? nmse(ref, got) < 1e-6 : first_bad == SIZE_MAX;
                n_failed += !ok;
                LOG("%s FA=%d ranges [%s]: prompt + %u steps, max |diff| %.3e, nmse %.3e%s%s\n", llama_arch_name(arch), fa,
                        name.c_str(), n_probe, max_diff, nmse(ref, got), ok ? " \033[1;32mOK\033[0m" : " \033[1;31mFAIL\033[0m",
                        ok || packed ? "" : (" (first at row " + std::to_string(first_bad / n_vocab) + ")").c_str());
            }

            if (arch != LLM_ARCH_DEEPSEEK41) {
                continue;
            }
            // LLAMA_B1_ROUTED_ONLY: the experts no token of the call is routed to are not read (here: poisoned with NaN
            // for each layer's expert GEMMs), which must leave the packed FFN bit for bit as it was. On this model
            // (2 experts, top-2) every expert is routed; the second model has 32 experts and a prompt of 3 distinct
            // tokens, so that most experts are unused and the skipped set is exercised.
            auto routed_case = [&](const char * label, llama_model * mdl, const std::vector<llama_token> * toks, bool need_skip) {
                std::vector<float> base, got;
                int64_t skipped = 0;
                const int ret0 = run(&each, base, true, nullptr, mdl, toks);
                const int ret1 = ret0 == 0 ? run(&each, got, true, &skipped, mdl, toks) : ret0;
                n_tests++;
                if (ret0 != 0 || ret1 != 0 || got.size() != base.size()) {
                    n_failed++;
                    LOG("%s FA=%d %s packed FFN routed-only: \033[1;31mERROR\033[0m (%d, %d)\n", llama_arch_name(arch), fa, label,
                            ret0, ret1);
                    return;
                }
                size_t first_bad = SIZE_MAX;
                for (size_t i = 0; i < base.size() && first_bad == SIZE_MAX; ++i) {
                    if (std::memcmp(&base[i], &got[i], sizeof(float)) != 0) {
                        first_bad = i;
                    }
                }
                const bool ok = first_bad == SIZE_MAX && (!need_skip || skipped > 0);
                n_failed += !ok;
                LOG("%s FA=%d %s packed FFN routed-only: %lld (layer, expert) pairs skipped, %s%s\n", llama_arch_name(arch), fa,
                        label, (long long) skipped, first_bad == SIZE_MAX ? "bit-identical" :
                        ("differs at row " + std::to_string(first_bad / n_vocab)).c_str(),
                        ok ? " \033[1;32mOK\033[0m" : " \033[1;31mFAIL\033[0m");
            };
            routed_case("random prompt", nullptr, nullptr, false);
            routed_case("3-token prompt, 32 experts", model_sparse.get(), &tokens_sparse, true);
            // LLAMA_B1_EARLY_READS: the expert set is the union of the per-ubatch routings, built as the ids land; the
            // reference checks it equals the routed set and poisons its complement
#if !defined(_WIN32)
            {
                const char * prev = getenv("LLAMA_B1_EARLY_READS");
                const std::string saved = prev ? prev : "";
                setenv("LLAMA_B1_EARLY_READS", "1", 1);
                routed_case("random prompt, early per-ubatch union", nullptr, nullptr, false);
                routed_case("3-token prompt, 32 experts, early per-ubatch union", model_sparse.get(), &tokens_sparse, true);
                if (prev) {
                    setenv("LLAMA_B1_EARLY_READS", saved.c_str(), 1);
                } else {
                    unsetenv("LLAMA_B1_EARLY_READS");
                }
            }
#endif
            // [B1F] the last layer: its FFN runs on the output rows only (deepseek41 crops it), so a prompt with one
            // output needs only that row's routed experts of the last layer. A normal decode records the last layer's
            // routing (rows and experts) and expert tensors; then every other expert of that layer is poisoned with
            // NaN for the prompt (restored for the decode steps), and the normal and the layer-major (packed FFN,
            // routed-only) orders must give the same logits bit for bit as unpoisoned.
            {
                struct final_obs_t {
                    std::string topk_name;
                    std::string exps_prefix;
                    bool        record = false;
                    int64_t     rows   = 0;
                    std::vector<uint8_t> routed;
                    std::vector<ggml_tensor *> exps;
                };
                final_obs_t obs;
                obs.topk_name   = "ffn_moe_topk-" + std::to_string(n_layer - 1);
                obs.exps_prefix = "blk." + std::to_string(n_layer - 1) + ".ffn_";
                auto obs_cb = [](ggml_tensor * t, bool ask, void * ud) -> bool {
                    auto * o = (final_obs_t *) ud;
                    const bool topk = o->record && o->topk_name == t->name;
                    const bool mmid = o->record && t->op == GGML_OP_MUL_MAT_ID && t->src[0] &&
                        strncmp(t->src[0]->name, o->exps_prefix.c_str(), o->exps_prefix.size()) == 0;
                    if (ask) {
                        return topk || mmid;
                    }
                    if (mmid && std::find(o->exps.begin(), o->exps.end(), t->src[0]) == o->exps.end()) {
                        o->exps.push_back(t->src[0]);
                    }
                    if (topk && t->type == GGML_TYPE_I32 && ggml_nelements(t) > 0) {
                        // the top-k is a view of the argsort rows: read it with its strides
                        o->rows += t->ne[1];
                        std::vector<uint8_t> raw(ggml_nbytes(t));
                        ggml_backend_tensor_get(t, raw.data(), 0, raw.size());
                        for (int64_t r = 0; r < t->ne[1]; ++r) {
                            for (int64_t k = 0; k < t->ne[0]; ++k) {
                                int32_t e;
                                std::memcpy(&e, raw.data() + r*t->nb[1] + k*t->nb[0], sizeof(e));
                                if (e >= 0 && e < (1 << 20)) {
                                    o->routed.resize(std::max<size_t>(o->routed.size(), (size_t) e + 1), 0);
                                    o->routed[e] = 1;
                                }
                            }
                        }
                    }
                    return true;
                };
                llama_model * mdl = model_sparse.get();
                // random tokens: the whole prompt routes to most of the 32 experts, the output row to its top-k
                const std::vector<llama_token> & toks = tokens_all;
                struct poison_t { ggml_tensor * t; size_t offs; std::vector<uint8_t> saved; };
                std::vector<poison_t> poisoned;
                auto restore = [&]() {
                    for (const auto & pz : poisoned) {
                        ggml_backend_tensor_set(pz.t, pz.saved.data(), pz.offs, pz.saved.size());
                    }
                    poisoned.clear();
                };
                // prompt with one output (the last token), then the decode steps
                auto run_last = [&](const std::vector<int32_t> * ranges, std::vector<float> & out, bool poison,
                        int64_t * skipped) -> int {
                    llama_context_params cp = ctx_params;
                    cp.cb_eval           = obs_cb;
                    cp.cb_eval_user_data = &obs;
                    llama_context_ptr lctx(llama_init_from_model(mdl, cp));
                    if (!lctx) {
                        return -100;
                    }
                    out.clear();
                    llama_batch_ext_ptr batch(llama_batch_ext_init(lctx.get()));
                    for (uint32_t i = 0; i < n_prompt; ++i) {
                        const int32_t idx = llama_batch_ext_add_token(batch.get(), 0, toks[i]);
                        const llama_pos pos[4] = { (llama_pos) i, (llama_pos) i, (llama_pos) i, 0 };
                        llama_batch_ext_set_pos(batch.get(), idx, pos);
                        llama_batch_ext_set_output_logits(batch.get(), idx, i + 1 == n_prompt);
                    }
                    if (poison) {
                        for (ggml_tensor * t : obs.exps) {
                            for (int64_t e = 0; e < t->ne[2]; ++e) {
                                if ((size_t) e < obs.routed.size() && obs.routed[e]) {
                                    continue;
                                }
                                poisoned.push_back({ t, (size_t) e*t->nb[2], std::vector<uint8_t>(t->nb[2]) });
                                auto & pz = poisoned.back();
                                ggml_backend_tensor_get(t, pz.saved.data(), pz.offs, pz.saved.size());
                                const std::vector<uint8_t> nan_bytes(pz.saved.size(), 0xff);
                                ggml_backend_tensor_set(t, nan_bytes.data(), pz.offs, nan_bytes.size());
                            }
                        }
                    }
                    obs.record = !poison;
                    int ret = 0;
                    if (ranges) {
                        ret = llama_b1_reference_decode(lctx.get(), batch.get(), *ranges, out, true, skipped);
                    } else {
                        ret = llama_process(lctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get());
                        if (ret == 0) {
                            const float * l = llama_get_logits_ith(lctx.get(), -1);
                            out.insert(out.end(), l, l + n_vocab);
                        }
                    }
                    obs.record = false;
                    restore();
                    for (uint32_t i = n_prompt; ret == 0 && i < n_prompt + n_probe; ++i) {
                        llama_batch_ext_clear(batch.get());
                        const int32_t idx = llama_batch_ext_add_token(batch.get(), 0, toks[i]);
                        const llama_pos pos[4] = { (llama_pos) i, (llama_pos) i, (llama_pos) i, 0 };
                        llama_batch_ext_set_pos(batch.get(), idx, pos);
                        llama_batch_ext_set_output_logits(batch.get(), idx, true);
                        ret = llama_process(lctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get());
                        if (ret == 0) {
                            const float * l = llama_get_logits_ith(lctx.get(), 0);
                            out.insert(out.end(), l, l + n_vocab);
                        }
                    }
                    return ret;
                };
                auto same_bits = [](const std::vector<float> & a, const std::vector<float> & b) {
                    return a.size() == b.size() && !a.empty() && std::memcmp(a.data(), b.data(), a.size()*sizeof(float)) == 0;
                };
                // the normal order: records the routing of the output row, then the poisoned run
                std::vector<float> base_n, got_n, base_b, got_b;
                const int r0 = run_last(nullptr, base_n, false, nullptr);
                const int64_t rows_n = obs.rows;
                size_t n_routed = 0;
                for (uint8_t r : obs.routed) {
                    n_routed += r;
                }
                const int r1 = r0 == 0 && !obs.exps.empty() ? run_last(nullptr, got_n, true, nullptr) : -1;
                const size_t n_pois = (size_t) obs.exps.size()*(size_t) (obs.exps.empty() ? 0 : obs.exps[0]->ne[2]) - n_routed*obs.exps.size();
                const bool ok_n = r0 == 0 && r1 == 0 && rows_n == 1 && n_routed > 0 && n_pois > 0 && same_bits(base_n, got_n);
                n_tests++;
                n_failed += !ok_n;
                LOG("%s FA=%d final layer, 1 output: last-layer FFN rows %lld, %zu routed experts, %zu (tensor, expert) "
                        "poisoned, normal order %s%s\n", llama_arch_name(arch), fa, (long long) rows_n, n_routed, n_pois,
                        r0 || r1 ? "ERROR" : same_bits(base_n, got_n) ? "bit-identical" : "differs",
                        ok_n ? " \033[1;32mOK\033[0m" : " \033[1;31mFAIL\033[0m");
                // the layer-major order (packed FFN, routed-only below the last layer): the last range is cropped too
                obs.rows = 0;
                obs.routed.clear();
                int64_t skipped = 0;
                const int r2 = run_last(&each, base_b, false, nullptr);
                const int64_t rows_b = obs.rows;
                size_t n_routed_b = 0;
                for (uint8_t r : obs.routed) {
                    n_routed_b += r;
                }
                const int r3 = r2 == 0 ? run_last(&each, got_b, true, &skipped) : -1;
                const bool ok_b = r2 == 0 && r3 == 0 && rows_b == 1 && n_routed_b > 0 && skipped > 0 && same_bits(base_b, got_b) &&
                    nmse(base_n, base_b) < 1e-6;
                n_tests++;
                n_failed += !ok_b;
                LOG("%s FA=%d final layer, 1 output: layer-major packed routed-only, last-layer FFN rows %lld, %zu routed "
                        "experts, %lld earlier (layer, expert) pairs skipped, %s, nmse vs normal %.3e%s\n", llama_arch_name(arch), fa,
                        (long long) rows_b, n_routed_b, (long long) skipped,
                        r2 || r3 ? "ERROR" : same_bits(base_b, got_b) ? "bit-identical" : "differs", nmse(base_n, base_b),
                        ok_b ? " \033[1;32mOK\033[0m" : " \033[1;31mFAIL\033[0m");
            }
        }
    }

    if (n_tests == 0) {
        LOG("Summary: no tests executed\n");
    } else if (n_failed == 0) {
        LOG("Summary: all %zu test(s) passed\n", n_tests);
    } else {
        LOG("Summary: %zu test(s) executed, %zu failed\n", n_tests, n_failed);
    }

    llama_log_set(ud.log_old.callback, ud.log_old.user_data);
    return n_failed == 0 ? 0 : 1;
}

// [ERASE-RESTORE-PROB] erase/restore exactness, the server's prompt-cache path in library calls. A prompt of N tokens is
// read cold (batches of n_batch, one batch boundary at the checkpoint spot c, as the server ends a batch at a checkpoint),
// then K tokens are decoded greedily. The same prompt is then read again with a partial checkpoint taken at c, the reply
// decoded, and the server's reuse done: restore the checkpoint (PARTIAL_ONLY), the SJ-KVaRN prefill cut at c, seq_rm(c, -1),
// read [c, N) again and decode the reply. A third pass saves the whole sequence, erases it, restores it and repeats the
// checkpoint reuse (slot save -> erase -> restore). Every logits row of the reply must be bit-identical to the cold pass.
// env: CKR_N (prompt, default 1000), CKR_K (reply, 8), CKR_UB (n_ubatch, 128), CKR_B (n_batch, 256), CKR_C (checkpoint
// spot, default the last multiple of n_ubatch at or below N - 4 - n_ubatch, like the server's near-end spot).
struct ckr_case { llm_arch arch; bool moe; uint32_t n_embd; uint32_t n_head; bool sj; };

static int ckr_env(const char * k, int d) { const char * e = getenv(k); return e ? atoi(e) : d; }

static void ckr_setenv(const char * k, const char * v) {
#ifdef _WIN32
    _putenv_s(k, v ? v : "");
#else
    if (v) { setenv(k, v, 1); } else { unsetenv(k); }
#endif
}

static int test_ckpt_restore_exact(const std::string & arch_filter, const size_t seed, const float stdev) {
    // [ERPROB] the exact checkpoint layout is opt-in in the library; this test checks it (=0 shows the base behaviour)
    if (getenv("LLAMA_CKPT_KEEP_LAYOUT") == nullptr) {
        ckr_setenv("LLAMA_CKPT_KEEP_LAYOUT", "1");
    }
    const int N  = ckr_env("CKR_N", 1000);
    const int K  = ckr_env("CKR_K", 8);
    const int UB = ckr_env("CKR_UB", 128);
    const int NB = ckr_env("CKR_B", 256);
    int C = ckr_env("CKR_C", -1);
    if (C < 0) {
        C = ((N - 4 - UB) / UB) * UB;
    }
    const ckr_case cases[] = {
        { LLM_ARCH_QWEN35,        false, 512, 2, false }, // 27B family, plain KV
        { LLM_ARCH_QWEN35,        false, 512, 2, true  },
        { LLM_ARCH_QWEN35MOE,     true,  512, 2, false },
        { LLM_ARCH_QWEN35MOE,     true,  512, 2, true  },
        { LLM_ARCH_INKLING2,      true,  512, 4, false },
        { LLM_ARCH_INKLING2,      true,  512, 4, true  }, // Inkling ships SJ-KVaRN 4/4
        { LLM_ARCH_INKLING2_LOOP, true,  512, 4, false },
        { LLM_ARCH_INKLING2_LOOP, true,  512, 4, true  },
        { LLM_ARCH_NEMOCHONK,     true,  0,   0, false }, // Nano
        { LLM_ARCH_NEMOCHONK,     true,  512, 2, true  }, // Nano ships SJ-KVaRN 4/4 (256-channel heads)
    };
    int n_fail = 0, n_run = 0;
    for (const auto & cs : cases) {
        if (!arch_matches(arch_filter, cs.arch)) {
            continue;
        }
        if (cs.sj && ckr_env("CKR_SJ", 1) == 0) {
            continue;
        }
        if (cs.n_embd > 0) {
            ckr_setenv("TEST_ARCHS_N_EMBD", std::to_string(cs.n_embd).c_str());
            ckr_setenv("TEST_ARCHS_N_HEAD", std::to_string(cs.n_head).c_str());
        }
        gguf_context_ptr gguf_ctx = get_gguf_ctx(cs.arch, cs.moe);
        ckr_setenv("TEST_ARCHS_N_EMBD", nullptr);
        ckr_setenv("TEST_ARCHS_N_HEAD", nullptr);
        llama_model_ptr model = get_model(gguf_ctx.get(), nullptr, seed, stdev, {});
        llama_context_params cp = llama_context_default_params();
        cp.n_ctx = GGML_PAD(N + K + 2*UB, 256); cp.n_threads = 4; cp.n_threads_batch = 4;
        cp.n_ubatch = UB; cp.n_batch = NB; cp.n_seq_max = 1;
        cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        if (cs.sj) {
            cp.sj_kvarn_bits_k = cp.sj_kvarn_bits_v = 4;
            cp.sj_kvarn_sink = 64;
            cp.sj_kvarn_tail = (uint32_t) ckr_env("CKR_TAIL", 256);
            cp.sj_kvarn_tail_max = (uint32_t) ckr_env("CKR_TAIL_MAX", 384);
        }
        llama_context_ptr lctx(llama_init_from_model(model.get(), cp));
        const char * name = llama_arch_name(cs.arch);
        if (!lctx) {
            printf("ckpt-restore %-14s %-5s: context refused (skipped)\n", name, cs.sj ? "sj44" : "plain");
            continue;
        }
        llama_context * ctx = lctx.get();
        llama_memory_t mem = llama_get_memory(ctx);
        const uint32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model.get()));
        std::vector<llama_token> prompt(N);
        for (int i = 0; i < N; i++) {
            prompt[i] = (llama_token) ((7*i*i + 3*i + 11) % (int) n_vocab);
        }
        // read prompt[from, to) in batches of nb (default NB), breaking at `brk`; the last token's logits only
        auto read = [&](int from, int to, int brk, int nb = 0) {
            nb = nb > 0 ? nb : NB;
            int p = from;
            while (p < to) {
                int end = std::min(to, p + nb);
                if (brk > p && brk < end) {
                    end = brk;
                }
                common_batch batch(ctx);
                for (int i = p; i < end; i++) {
                    batch.add(prompt[i], i, 0, i == to - 1);
                }
                if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get())) {
                    throw std::runtime_error("decode failed");
                }
                p = end;
            }
        };
        // greedy reply of K tokens from the last logits row; returns every logits row
        auto reply = [&](std::vector<float> & rows) {
            rows.clear();
            const float * l = llama_get_logits_ith(ctx, -1);
            for (int k = 0; k < K; k++) {
                rows.insert(rows.end(), l, l + n_vocab);
                const llama_token t = (llama_token) (std::max_element(l, l + n_vocab) - l);
                common_batch batch(ctx);
                batch.add(t, N + k, 0, true);
                if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get())) {
                    throw std::runtime_error("decode failed");
                }
                l = llama_get_logits_ith(ctx, -1);
            }
        };
        auto cmp = [&](const std::vector<float> & a, const std::vector<float> & b, const char * what) {
            double md = 0.0;
            size_t nd = 0;
            for (size_t i = 0; i < std::min(a.size(), b.size()); i++) {
                if (memcmp(&a[i], &b[i], sizeof(float)) != 0) {
                    nd++;
                    md = std::max(md, (double) fabsf(a[i] - b[i]));
                }
            }
            const bool ok = a.size() == b.size() && nd == 0;
            printf("ckpt-restore %-14s %-5s N=%d c=%d ub=%d b=%d cold_b=%d: %-34s %s (%zu of %zu logits differ, max |d| %.3g)\n",
                    name, cs.sj ? "sj44" : "plain", N, C, UB, NB, ckr_env("CKR_COLD_B", NB), what, ok ? "EXACT" : "DIFFERS", nd, a.size(), md);
            n_fail += !ok;
        };
        // a server context checkpoint (LLAMA_CKPT_KEEP_LAYOUT decides the SWA layout, on in this test unless set)
        const llama_state_seq_flags PART = LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY;
        // cold; CKR_COLD_B: the cold reads use smaller batches (a prompt ubatch the dynamic ub ladder stepped down)
        const int cold_b = ckr_env("CKR_COLD_B", NB);
        std::vector<float> cold, cold2, got;
        llama_memory_clear(mem, true);
        read(0, N, C, cold_b);
        reply(cold);
        llama_memory_clear(mem, true);
        read(0, N, C, cold_b);
        reply(cold2);
        cmp(cold, cold2, "cold vs cold (control)");
        // first request with a checkpoint at C
        llama_memory_clear(mem, true);
        read(0, C, -1);
        std::vector<uint8_t> ckpt(llama_state_seq_get_size_ext(ctx, 0, PART));
        ckpt.resize(llama_state_seq_get_data_ext(ctx, ckpt.data(), ckpt.size(), 0, PART));
        read(C, N, -1);
        reply(got);
        cmp(cold, got, "first request (checkpoint taken)");
        auto reuse = [&](const char * what) {
            if (llama_state_seq_set_data_ext(ctx, ckpt.data(), ckpt.size(), 0, PART) != ckpt.size()) {
                throw std::runtime_error("checkpoint restore failed");
            }
            llama_sj_kvarn_prefill_cut(ctx, 0, C);
            if (!llama_memory_seq_rm(mem, 0, C, -1)) {
                printf("ckpt-restore %-14s %-5s: seq_rm(%d, -1) refused\n", name, cs.sj ? "sj44" : "plain", C);
                n_fail++;
                return;
            }
            read(C, N, -1);
            reply(got);
            cmp(cold, got, what);
        };
        reuse("checkpoint reuse (cache on, P)");
        // slot save -> erase -> restore, then the same reuse
        std::vector<uint8_t> full(llama_state_seq_get_size(ctx, 0));
        full.resize(llama_state_seq_get_data(ctx, full.data(), full.size(), 0));
        llama_memory_seq_rm(mem, 0, -1, -1);
        if (llama_state_seq_set_data(ctx, full.data(), full.size(), 0) != full.size()) {
            throw std::runtime_error("full restore failed");
        }
        reuse("save, erase, restore + reuse (R)");
        n_run++;
    }
    printf("ckpt-restore: %d case(s), %d failure(s)\n", n_run, n_fail);
    if (n_run == 0) {
        printf("ckpt-restore: no case ran (FAIL)\n");
        return 1;
    }
    return n_fail;
}

int main(int argc, char ** argv) {
    // init the logger at max verbosity. filter with a custom callback respecting the user-configure verbosity
    common_log_set_verbosity_thold(LOG_LEVEL_DEBUG);
    common_init();
    llama_backend_init();

    std::random_device rd;

    std::string arch_filter;
    size_t seed = rd();
    float stdev = 0.1f;
    std::string out;
    const char * target_backend = nullptr;
    bool kv_shift = false;
    bool b1_check = false;
    bool ckpt_restore = false;

    int verbosity = LOG_LEVEL_ERROR;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "-h") == 0 || strcmp(argv[i], "--help") == 0) {
            usage(argv);
            return 0;
        } else if (strcmp(argv[i], "-a") == 0 || strcmp(argv[i], "--arch") == 0) {
            if (i + 1 < argc) {
                const std::string arch_name = argv[++i];
                if (llama_arch_from_string(arch_name) != LLM_ARCH_UNKNOWN) {
                    // exact architecture name
                    arch_filter = "^" + arch_name + "$";
                } else {
                    try {
                        std::regex re(arch_name);
                        arch_filter = arch_name;
                    } catch (const std::regex_error & err) {
                        LOG_ERR("%s: invalid architecture regex: %s (%s)\n", __func__, arch_name.c_str(), err.what());
                        return 1;
                    }
                }
            } else {
                usage(argv);
                return 1;
            }
        } else if (strcmp(argv[i], "-s") == 0 || strcmp(argv[i], "--seed") == 0) {
            if (i + 1 < argc) {
                seed = std::stoull(argv[++i]);
            } else {
                usage(argv);
                return 1;
            }
        } else if (strcmp(argv[i], "-d") == 0 || strcmp(argv[i], "--stdev") == 0) {
            if (i + 1 < argc) {
                stdev = std::stof(argv[++i]);
            } else {
                usage(argv);
                return 1;
            }
        } else if (strcmp(argv[i], "-v") == 0) {
            if (i + 1 < argc) {
                verbosity = std::stoull(argv[++i]);
            } else {
                usage(argv);
                return 1;
            }
        } else if (strcmp(argv[i], "-o") == 0 || strcmp(argv[i], "--out") == 0) {
            if (i + 1 < argc) {
                out = argv[++i];
            } else {
                usage(argv);
                return 1;
            }
        } else if (strcmp(argv[i], "-b") == 0 || strcmp(argv[i], "--backend") == 0) {
            if (i + 1 < argc) {
                const char * backend_name = argv[++i];
                ggml_backend_dev_t dev = ggml_backend_dev_by_name(backend_name);
                if (dev == nullptr) {
                    LOG_ERR("%s: unknown backend device: %s\n", __func__, backend_name);
                    return 1;
                }
                target_backend = ggml_backend_dev_name(dev);
            } else {
                usage(argv);
                return 1;
            }
        } else if (strcmp(argv[i], "--kv-shift") == 0) {
            kv_shift = true;
        } else if (strcmp(argv[i], "--b1") == 0) {
            b1_check = true;
        } else if (strcmp(argv[i], "--ckpt-restore") == 0) {
            ckpt_restore = true;
        } else {
            LOG_ERR("%s: unknown argument: %s\n", __func__, argv[i]);
            usage(argv);
            return 1;
        }
    }
    if (stdev <= 0.0f) {
        LOG_ERR("%s: stdev must be > 0\n", __func__);
        return 1;
    }
    LOG_INF("%s: using seed %zu, stdev %f\n", __func__, seed, stdev);

    init_normal_pool(seed, stdev);

    try {
        if (!out.empty()) {
            return save_models(arch_filter, seed, stdev, verbosity, out);
        }
        if (kv_shift) {
            return test_kv_shift(arch_filter, seed, stdev, verbosity);
        }
        if (b1_check) {
            return test_b1_layer_major(arch_filter, seed, stdev, verbosity);
        }
        if (ckpt_restore) {
            return test_ckpt_restore_exact(arch_filter, seed, stdev);
        }
        int rc = test_backends(arch_filter, seed, stdev, verbosity, target_backend);
        if (arch_matches(arch_filter, LLM_ARCH_NEMOCHONK)) {
            rc |= test_nemochonk_multiseq(seed, stdev) != 0;
            rc |= test_nemochonk_rollback(seed, stdev) != 0;
            rc |= test_nemochonk_mtp(seed, stdev) != 0;
            rc |= test_nemochonk_mtp_draft_topk(seed, stdev, true) != 0;
            rc |= test_nemochonk_mtp_draft_topk(seed, stdev, false) != 0;
            rc |= test_nemochonk_mtp_narrow(seed, stdev) != 0;
            rc |= test_nemochonk_idx_prefill_threshold(seed, stdev) != 0;
        }
        return rc;
    } catch (const std::exception & err) {
        fprintf(stderr, "encountered runtime error: %s\n", err.what());
        return -1;
    }
}
#endif
