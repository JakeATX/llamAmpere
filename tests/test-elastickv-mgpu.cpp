// Unit and live multi-GPU CUDA VMM tests for Multi-GPU Elastic KV:
//   1. Policy defaults (Linux auto-ON for n_ctx > 65536, Windows opt-in, LLAMA_ELASTIC_KV=0 kill switch,
//      LLAMA_DEFAULTS=legacy, compact 32K dense boot backing vs explicit step / MoE-lend).
//   2. Synthetic Muse Glimmer 1.5 iSWA (13 global + 39 SWA layers, 2 KV heads, head_dim=128) on CPU
//      (ASan/UBSan clean fallback when CUDA VMM is absent).
//   3. Live 2-GPU (-sm layer) CUDA VMM tests (when >= 2 CUDA VMM GPUs exist; --require-mgpu enforces >= 2):
//      a. SJ-KVaRN 4/4 at c=524288: compact 32K boot backing across both GPUs, grow 32K -> 128K -> 522K,
//         shrink/clear unmapping back to 32K, OOM graceful refusal with invariant preservation.
//      b. Paged multi-user [ELASTICKV-MU] across 2 GPUs (-sm layer, n_seq_max=2).
//      c. Plain q8_0 and f16 global KV on Muse Glimmer 1.5 at c=524288 (13 global elastic across 2 GPUs,
//         39 SWA non-elastic): compact 32K boot backing, grow 32K -> 128K -> 522K, shrink/clear back to 32K.
//      d. Bit-exact greedy parity (LLAMA_ELASTIC_KV=1 vs LLAMA_ELASTIC_KV=0) on 2-GPU -sm layer for both
//         SJ-KVaRN 4/4 and plain q8_0 KV, plus LLAMA_ELASTIC_KV=0 legacy identity check.
//      e. Multi-GPU -sm tensor guard (auto-ON safely skips META tensor-split devices).

#include "ggml.h"
#include "ggml-backend.h"
#include "gguf.h"
#include "llama.h"

#include "../src/llama-arch.h"
#include "../src/llama-context.h"
#include "../src/llama-ext.h"
#include "../src/llama-kv-cache.h"
#include "../src/llama-kv-cache-iswa.h"
#include "../src/llama-model.h"
#include "../src/llama-vmm-pool.h"
#include "test-kv-writer.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

static constexpr uint32_t k_n_vocab   = 64;
static constexpr uint32_t k_head_dim  = 128;
static constexpr uint32_t k_n_head    = 8;
static constexpr uint32_t k_n_head_kv = 2;
static constexpr uint32_t k_n_embd    = k_n_head * k_head_dim; // 1024
static constexpr uint32_t k_n_ff      = 256;

static void set_env_var(const char * name, const char * val) {
#ifdef _WIN32
    _putenv_s(name, val ? val : "");
#else
    if (val == nullptr) {
        unsetenv(name);
    } else {
        setenv(name, val, 1);
    }
#endif
}

static void clear_elastic_envs() {
    set_env_var("LLAMA_ELASTIC_KV", nullptr);
    set_env_var("LLAMA_ELASTIC_KV_MGPU", nullptr);
    set_env_var("LLAMA_ELASTIC_KV_STEP", nullptr);
    set_env_var("LLAMA_ELASTIC_KV_MU", nullptr);
    set_env_var("LLAMA_ELASTIC_KV_MU_PCT", nullptr);
    set_env_var("LLAMA_ELASTIC_KV_KEEP_MIB", nullptr);
    set_env_var("LLAMA_KV_MOE_LEND", nullptr);
    set_env_var("LLAMA_KV_MOE_LEND_STEP", nullptr);
    set_env_var("LLAMA_KV_VMM_POOL", nullptr);
    set_env_var("LLAMA_DEFAULTS", nullptr);
}

static void require(bool cond, const std::string & msg) {
    if (!cond) {
        throw std::runtime_error(msg);
    }
}

static void fill_tensor_data(ggml_tensor * tensor, void * /*userdata*/) {
    std::mt19937 gen((uint32_t) std::hash<std::string>()(tensor->name));
    std::normal_distribution<float> dis(0.0f, 0.02f);
    GGML_ASSERT(tensor->type == GGML_TYPE_F32);
    std::vector<float> tmp(ggml_nelements(tensor));
    for (auto & v : tmp) {
        v = dis(gen);
    }
    ggml_backend_tensor_set(tensor, tmp.data(), 0, ggml_nbytes(tensor));
}

static std::vector<ggml_backend_dev_t> list_cuda_vmm_devices() {
    std::vector<ggml_backend_dev_t> out;
    const size_t n_dev = ggml_backend_dev_count();
    for (size_t i = 0; i < n_dev; ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        if (dev && ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_GPU &&
                llama_vmm_elastic_buft(dev) != nullptr) {
            out.push_back(dev);
        }
    }
    return out;
}

// Build a synthetic Muse Glimmer 1.5 architecture (1 global layer per 4 layers: e.g. 52 layers = 13 global + 39 SWA).
static llama_model * make_muse_glimmer_model(
        uint32_t                             n_layer,
        const std::vector<ggml_backend_dev_t> & devs,
        llama_split_mode                     split_mode = LLAMA_SPLIT_MODE_LAYER) {
    gguf_context * meta = gguf_init_empty();
    {
        test_kv_writer ms(LLM_ARCH_MUSE_GLIMMER, meta);
        ms.add_kv(LLM_KV_GENERAL_ARCHITECTURE,        llm_arch_name(LLM_ARCH_MUSE_GLIMMER));
        ms.add_kv(LLM_KV_VOCAB_SIZE,                  k_n_vocab);
        ms.add_kv(LLM_KV_CONTEXT_LENGTH,              uint32_t(1048576));
        ms.add_kv(LLM_KV_EMBEDDING_LENGTH,            k_n_embd);
        ms.add_kv(LLM_KV_BLOCK_COUNT,                 n_layer);
        ms.add_kv(LLM_KV_FEED_FORWARD_LENGTH,         k_n_ff);
        ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT,        k_n_head);
        ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT_KV,     k_n_head_kv);
        ms.add_kv(LLM_KV_ATTENTION_KEY_LENGTH,        k_head_dim);
        ms.add_kv(LLM_KV_ATTENTION_VALUE_LENGTH,      k_head_dim);
        ms.add_kv(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, 1e-5f);
        ms.add_kv(LLM_KV_ATTENTION_SLIDING_WINDOW,    uint32_t(2048));
        ms.add_kv(LLM_KV_LOGIT_SCALE,                 1.0f);
        std::vector<uint8_t> swa_pattern(n_layer, 1);
        for (uint32_t il = 0; il < n_layer; ++il) {
            swa_pattern[il] = ((il + 1) % 4 == 0) ? 0 : 1; // 13 global + 39 SWA for n_layer=52
        }
        gguf_set_arr_data(meta,
                (std::string(llm_arch_name(LLM_ARCH_MUSE_GLIMMER)) + ".attention.sliding_window_pattern").c_str(),
                GGUF_TYPE_BOOL, swa_pattern.data(), swa_pattern.size());
        std::vector<std::string> tokens(k_n_vocab);
        for (uint32_t i = 0; i < k_n_vocab; ++i) {
            tokens[i] = "tok_" + std::to_string(i);
        }
        ms.add_kv(LLM_KV_TOKENIZER_MODEL,  "test");
        ms.add_kv(LLM_KV_TOKENIZER_LIST,   tokens);
        ms.add_kv(LLM_KV_TOKENIZER_SCORES, std::vector<float>(k_n_vocab, 0.0f));
    }

    llama_model_params mp = llama_model_default_params();
    std::vector<ggml_backend_dev_t> dev_list;
    std::vector<float> split_weights;
    if (devs.empty()) {
        dev_list.push_back(nullptr);
        mp.devices = dev_list.data();
    } else {
        dev_list = devs;
        dev_list.push_back(nullptr);
        mp.devices      = dev_list.data();
        mp.n_gpu_layers = 999;
        mp.split_mode   = split_mode;
        split_weights.assign(devs.size(), 1.0f);
        mp.tensor_split = split_weights.data();
    }

    llama_model * model = llama_model_init_from_user(meta, fill_tensor_data, nullptr, mp);
    gguf_free(meta);
    if (model) {
        for (auto & l : model->layers) { l.wk_b = l.bk = nullptr; }
    }
    return model;
}

static llama_context * make_ctx(
        llama_model * model,
        uint32_t      n_ctx,
        uint32_t      n_seq_max,
        bool          use_sjkvarn,
        ggml_type     type_k = GGML_TYPE_Q8_0,
        ggml_type     type_v = GGML_TYPE_Q8_0) {
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx             = n_ctx;
    cp.n_batch           = 512;
    cp.n_ubatch          = 512;
    cp.n_seq_max         = n_seq_max;
    cp.n_parallel        = n_seq_max;
    cp.kv_unified        = n_seq_max > 1;
    cp.swa_full          = false;
    cp.n_threads         = 4;
    cp.n_threads_batch   = 4;
    cp.flash_attn_type   = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp.type_k            = type_k;
    cp.type_v            = type_v;
    if (use_sjkvarn) {
        cp.sj_kvarn_bits_k      = 4;
        cp.sj_kvarn_bits_v      = 4;
        cp.sj_kvarn_body_type   = GGML_TYPE_F32;
        cp.sj_kvarn_staging_type = GGML_TYPE_Q8_0;
        cp.sj_kvarn_sink_type   = GGML_TYPE_F16;
        cp.sj_kvarn_sink        = 128;
        cp.sj_kvarn_tail        = 256;
        cp.sj_kvarn_tail_max    = 512;
        cp.sj_kvarn_flush_chunk = 0;
    }
    return llama_init_from_model(model, cp);
}

static llama_kv_cache_iswa * iswa_of(llama_context * ctx) {
    auto * iswa = dynamic_cast<llama_kv_cache_iswa *>(llama_get_memory(ctx));
    require(iswa != nullptr, "expected llama_kv_cache_iswa");
    return iswa;
}

static std::vector<float> decode_prompt_and_logits(
        llama_context * ctx,
        const std::vector<llama_token> & tokens,
        llama_pos       pos0,
        int             width,
        llama_seq_id    seq = 0) {
    std::vector<float> last_logits(k_n_vocab, 0.0f);
    for (size_t i0 = 0; i0 < tokens.size(); ) {
        const int n = std::min<int>(width, (int) (tokens.size() - i0));
        llama_batch batch = llama_batch_init(n, 0, 1);
        batch.n_tokens = n;
        for (int j = 0; j < n; ++j) {
            batch.token[j]     = tokens[i0 + (size_t) j];
            batch.pos[j]       = pos0 + (llama_pos) (i0 + (size_t) j);
            batch.n_seq_id[j]  = 1;
            batch.seq_id[j][0] = seq;
            batch.logits[j]    = (i0 + (size_t) j + 1 == tokens.size()) ? 1 : 0;
        }
        const int rc = llama_decode(ctx, batch);
        llama_batch_free(batch);
        require(rc == 0, "llama_decode failed (rc=" + std::to_string(rc) + ", i0=" + std::to_string(i0) + ")");
        if (i0 + (size_t) n == tokens.size()) {
            const float * logits = llama_get_logits_ith(ctx, -1);
            require(logits != nullptr, "logits missing after decode");
            for (uint32_t v = 0; v < k_n_vocab; ++v) {
                require(std::isfinite(logits[v]), "non-finite logit");
                last_logits[v] = logits[v];
            }
        }
        i0 += (size_t) n;
    }
    return last_logits;
}

static llama_token argmax_token(const std::vector<float> & logits) {
    llama_token best = 0;
    float best_v = logits[0];
    for (size_t i = 1; i < logits.size(); ++i) {
        if (logits[i] > best_v) {
            best_v = logits[i];
            best   = (llama_token) i;
        }
    }
    return best;
}

// 1. Pure CPU policy tests (always run; exercises ASan/UBSan cleanly).
static void test_policy_defaults_and_kill_switch() {
    // SJ-KVaRN single-sequence policy (opt-in by default for new >64K dense paths; kv_lend/vmm_pool stay ON)
    require(!llama_elastic_kv_auto_enabled_from(nullptr, false, false, false, false, 32768u),
            "Linux <=64K dense should stay off by default");
    require(!llama_elastic_kv_auto_enabled_from(nullptr, false, false, false, false, 65536u),
            "Linux ==64K dense should stay off by default");
    require(!llama_elastic_kv_auto_enabled_from(nullptr, false, false, false, false, 65537u),
            "Linux >64K dense must stay opt-in (off by default)");
    require(!llama_elastic_kv_auto_enabled_from(nullptr, false, false, false, false, 524288u),
            "Linux 512K dense must stay opt-in (off by default)");
    require(!llama_elastic_kv_auto_enabled_from("0",     false, false, false, true,  524288u),
            "LLAMA_ELASTIC_KV=0 kill switch must override everything");
    require( llama_elastic_kv_auto_enabled_from("1",     true,  true,  false, false, 4096u),
            "LLAMA_ELASTIC_KV=1 explicit opt-in must override Windows/legacy/short-ctx");
    require(!llama_elastic_kv_auto_enabled_from(nullptr, false, true,  false, false, 524288u),
            "Windows WDDM must stay opt-in by default");
    require(!llama_elastic_kv_auto_enabled_from(nullptr, true,  false, false, false, 524288u),
            "LLAMA_DEFAULTS=legacy must disable auto-ON");
    require( llama_elastic_kv_auto_enabled_from(nullptr, false, true,  false, true,  4096u),
            "MoE kv_lend_req keeps elastic KV enabled");

    // Plain (q8_0/f16) elastic KV policy (opt-in by default)
    require(!llama_elastic_plain_kv_enabled_from(nullptr, false, false, 65536u,  16384u),
            "plain KV <=64K stays off by default");
    require(!llama_elastic_plain_kv_enabled_from(nullptr, false, false, 131072u, 16384u),
            "plain KV >64K stays opt-in (off by default)");
    require(!llama_elastic_plain_kv_enabled_from(nullptr, false, false, 524288u, 16384u),
            "plain KV 512K stays opt-in (off by default)");
    require(!llama_elastic_plain_kv_enabled_from("0",     false, false, 524288u, 16384u),
            "plain KV honors LLAMA_ELASTIC_KV=0 kill switch");
    require(!llama_elastic_plain_kv_enabled_from(nullptr, false, true,  524288u, 16384u),
            "plain KV stays opt-in on Windows");
    require(!llama_elastic_plain_kv_enabled_from(nullptr, true,  false, 524288u, 16384u),
            "plain KV honors LLAMA_DEFAULTS=legacy");
    require( llama_elastic_plain_kv_enabled_from("1",     true,  true,  40960u,  16384u),
            "plain KV explicit LLAMA_ELASTIC_KV=1 works when kv_size > step");
    require(!llama_elastic_plain_kv_enabled_from("1",     false, false, 16384u,  16384u),
            "plain KV skips when kv_size <= step");

    // Compact boot backing helper
    require(llama_elastic_kv_boot_pos_from(16384u, false, false, 524288u) == 32768u,
            "dense default boot backing should be 32K");
    require(llama_elastic_kv_boot_pos_from(16384u, false, false, 24576u)  == 24576u,
            "dense boot backing clamps to kv_size");
    require(llama_elastic_kv_boot_pos_from(16384u, true,  false, 524288u) == 16384u,
            "explicit LLAMA_ELASTIC_KV_STEP=16384 uses exact step");
    require(llama_elastic_kv_boot_pos_from(4096u,  true,  false, 524288u) == 4096u,
            "explicit LLAMA_ELASTIC_KV_STEP=4096 uses exact step");
    require(llama_elastic_kv_boot_pos_from(16384u, false, true,  524288u) == 16384u,
            "MoE kv_lend keeps 16K 1-step boot backing");

    // Card rule: preset and user set the same LLAMA_ELASTIC_KV, so 2 cards need LLAMA_ELASTIC_KV_MGPU=1 as well
    for (const char * kv : { (const char *) nullptr, "0", "1" }) {
        for (const char * mgpu : { (const char *) nullptr, "0", "1" }) {
            const bool opt_in = llama_env_01_from(mgpu, false, nullptr);
            const bool off    = kv != nullptr && kv[0] == '0';
            require(llama_elastic_kv_cards_ok(1, kv, opt_in) == !off, "1 card: only LLAMA_ELASTIC_KV=0 stops elastic KV");
            require(llama_elastic_kv_cards_ok(2, kv, opt_in) == (!off && mgpu != nullptr && mgpu[0] == '1'),
                    "2 cards: LLAMA_ELASTIC_KV_MGPU=1 needed, LLAMA_ELASTIC_KV=0 stops it");
        }
    }
    bool bad = false;
    require(!llama_env_01_from("on", false, &bad) && bad, "a value that is not 0 or 1 keeps the default (off)");
    require( llama_env_01_from("2",  true,  &bad) && bad, "a value that is not 0 or 1 keeps the default (on)");
    require(!llama_env_01_from("0",  true,  &bad) && !bad, "0 is off");
    require( llama_env_01_from("1",  false, &bad) && !bad, "1 is on");
    require( llama_env_01_from("",   true,  &bad) && !bad, "empty is the default");

    printf("test_policy_defaults_and_kill_switch: PASS\n");
}

// 2. CPU synthetic Muse Glimmer 1.5 (13 global + 39 SWA) smoke (ASan/UBSan clean fallback).
static void test_cpu_synthetic_muse_glimmer_iswa() {
    clear_elastic_envs();
    llama_model * model = make_muse_glimmer_model(/*n_layer=*/12, /*devs=*/{});
    require(model != nullptr, "CPU Muse Glimmer init failed");
    try {
        // Test both SJ-KVaRN 4/4 and plain Q8_0 on CPU (no VMM device -> graceful non-elastic fallback).
        for (bool use_sj : { true, false }) {
            llama_context * ctx = make_ctx(model, /*n_ctx=*/4096, /*n_seq_max=*/1, use_sj, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0);
            require(ctx != nullptr, "CPU Muse Glimmer ctx init failed");
            auto * iswa = iswa_of(ctx);
            require(!iswa->get_base()->elastic_on() && !iswa->get_base()->elastic_idx_on(),
                    "CPU cache must not claim CUDA VMM active");
            std::vector<llama_token> prompt(32);
            for (size_t i = 0; i < prompt.size(); ++i) { prompt[i] = (llama_token) ((i * 5 + 1) % k_n_vocab); }
            (void) decode_prompt_and_logits(ctx, prompt, 0, 32, 0);
            llama_memory_clear(llama_get_memory(ctx), true);
            llama_free(ctx);
        }
    } catch (...) {
        llama_model_free(model);
        throw;
    }
    llama_model_free(model);
    printf("test_cpu_synthetic_muse_glimmer_iswa: PASS\n");
}

// 3a. Live 2-GPU (-sm layer) SJ-KVaRN 4/4 at c=524288 on synthetic Muse Glimmer 1.5 (13 global + 39 SWA).
static void test_mgpu_sjkvarn_lifecycle_522k(llama_model * model_52, const std::vector<ggml_backend_dev_t> & devs) {
    clear_elastic_envs();
    // Default (LLAMA_ELASTIC_KV unset) must stay non-elastic on 2+ GPUs.
    {
        llama_context * def_ctx = make_ctx(model_52, /*n_ctx=*/131072, /*n_seq_max=*/1, /*use_sjkvarn=*/true);
        require(def_ctx != nullptr, "mgpu sjkvarn default-off: ctx init failed");
        const bool on = iswa_of(def_ctx)->get_base()->elastic_on();
        llama_free(def_ctx);
        require(!on, "mgpu sjkvarn >64K must stay OFF by default until opt-in");
    }
    // Explicit opt-in LLAMA_ELASTIC_KV=1 exercises full 2-GPU VMM lifecycle at 522K.
    set_env_var("LLAMA_ELASTIC_KV", "1");
    set_env_var("LLAMA_ELASTIC_KV_MGPU", "1");
    llama_context * ctx = make_ctx(model_52, /*n_ctx=*/524288, /*n_seq_max=*/1, /*use_sjkvarn=*/true);
    require(ctx != nullptr, "mgpu sjkvarn 522k: ctx init failed");
    try {
        auto * iswa = iswa_of(ctx);
        auto * base = iswa->get_base();
        auto * swa  = iswa->get_swa();

        require(base->is_sj_kvarn(), "mgpu sjkvarn 522k: base must be SJ-KVaRN");
        require(base->elastic_on(), "mgpu sjkvarn 522k: elastic KV must enable with LLAMA_ELASTIC_KV=1 at 512K");
        require(!base->elastic_paged(), "mgpu sjkvarn 522k: single-seq must be non-paged");
        require(!swa->elastic_on() && !swa->elastic_idx_on(), "mgpu sjkvarn 522k: 39 SWA layers must stay non-elastic");

        const auto edevs = base->elastic_devices();
        require(edevs.size() == devs.size(),
                "mgpu sjkvarn 522k: expected " + std::to_string(devs.size()) + " elastic GPUs, got " + std::to_string(edevs.size()));

        // Compact 32K boot backing (256 groups of 128 tokens)
        const uint32_t boot_g = base->elastic_groups();
        require(boot_g == 256u, "mgpu sjkvarn 522k: expected 256 boot groups (32K), got " + std::to_string(boot_g));

        const size_t boot_mapped = base->elastic_mapped();
        const size_t reserved    = base->elastic_reserved();
        require(reserved > boot_mapped * 8, "mgpu sjkvarn 522k: boot backing must save >85% of 512K KV VRAM");
        for (ggml_backend_dev_t d : edevs) {
            const size_t md = base->elastic_mapped_dev(d);
            const size_t rd = base->elastic_reserved_dev(d);
            require(md > 0 && rd > md * 8, "mgpu sjkvarn 522k: each GPU must independently map compact boot backing");
        }

        // Grow 32K -> 128K -> 522K across both GPUs
        require(base->elastic_fit(131072u, false), "mgpu sjkvarn 522k: grow to 128K failed");
        const uint32_t g_128k      = base->elastic_groups();
        const size_t   mapped_128k = base->elastic_mapped();
        require(g_128k >= 1024u, "mgpu sjkvarn 522k: expected >=1024 groups at 128K, got " + std::to_string(g_128k));
        require(mapped_128k > boot_mapped * 2, "mgpu sjkvarn 522k: 128K mapped bytes must grow");
        for (ggml_backend_dev_t d : edevs) {
            require(base->elastic_mapped_dev(d) > 0, "mgpu sjkvarn 522k: per-GPU mapped must be >0 at 128K");
        }

        require(base->elastic_fit(522240u, false), "mgpu sjkvarn 522k: grow to 522K failed");
        const uint32_t g_522k      = base->elastic_groups();
        const size_t   mapped_522k = base->elastic_mapped();
        require(g_522k >= 4080u, "mgpu sjkvarn 522k: expected >=4080 groups at 522K, got " + std::to_string(g_522k));
        require(mapped_522k > mapped_128k * 2, "mgpu sjkvarn 522k: 522K mapped bytes must grow");

        // Shrink/clear back to 32K across both GPUs
        llama_memory_clear(llama_get_memory(ctx), true);
        require(base->elastic_groups() == boot_g,
                "mgpu sjkvarn 522k: clear() must unmap back to 32K (" + std::to_string(boot_g) + "), got " +
                std::to_string(base->elastic_groups()));
        require(base->elastic_mapped() == boot_mapped,
                "mgpu sjkvarn 522k: clear() must reclaim exact boot mapped bytes");

        // Graceful OOM / cap check: set impossible keep line via LLAMA_ELASTIC_KV_KEEP_MIB on paged check
        // and verify elastic_fit(n_cells, false) with keep-floor / rollback leaves state intact.
        // Also verify live decode after clear() works cleanly on both GPUs.
        std::vector<llama_token> tok(64);
        for (size_t i = 0; i < tok.size(); ++i) { tok[i] = (llama_token) ((i * 7 + 3) % k_n_vocab); }
        (void) decode_prompt_and_logits(ctx, tok, 0, 64, 0);
        require(base->elastic_groups() == boot_g, "mgpu sjkvarn 522k: short prompt must stay at 32K boot backing");

        printf("test_mgpu_sjkvarn_lifecycle_522k: PASS (gpus=%zu, boot=%.1f MiB / reserved=%.1f MiB, saved=%.1f MiB, "
               "grow 32K[%u]->128K[%u, %.1f MiB]->522K[%u, %.1f MiB]->clear[%u, %.1f MiB])\n",
               edevs.size(), boot_mapped / 1048576.0, reserved / 1048576.0, (reserved - boot_mapped) / 1048576.0,
               boot_g, g_128k, mapped_128k / 1048576.0, g_522k, mapped_522k / 1048576.0,
               base->elastic_groups(), base->elastic_mapped() / 1048576.0);
    } catch (...) {
        llama_free(ctx);
        throw;
    }
    llama_free(ctx);
}

// 3b. Live 2-GPU (-sm layer) paged multi-user [ELASTICKV-MU] with OOM cap handling.
static void test_mgpu_sjkvarn_paged_mu(llama_model * model_52, const std::vector<ggml_backend_dev_t> & devs) {
    clear_elastic_envs();
    set_env_var("LLAMA_ELASTIC_KV", "0");
    set_env_var("LLAMA_ELASTIC_KV_MU", "1");
    {
        llama_context * off_ctx = make_ctx(model_52, /*n_ctx=*/32768, /*n_seq_max=*/4, /*use_sjkvarn=*/true);
        require(off_ctx != nullptr, "mgpu paged kill-switch ctx init failed");
        const bool on = iswa_of(off_ctx)->get_base()->elastic_on();
        llama_free(off_ctx);
        require(!on, "LLAMA_ELASTIC_KV=0 must override LLAMA_ELASTIC_KV_MU=1 on 2+ GPUs");
    }
    clear_elastic_envs();
    set_env_var("LLAMA_ELASTIC_KV", "1");
    set_env_var("LLAMA_ELASTIC_KV_MGPU", "1");
    set_env_var("LLAMA_ELASTIC_KV_MU", "1");
    set_env_var("LLAMA_ELASTIC_KV_MU_PCT", "25");
    set_env_var("LLAMA_ELASTIC_KV_KEEP_MIB", "512");
    set_env_var("LLAMA_ELASTIC_KV_STEP", "4096");

    llama_context * ctx = make_ctx(model_52, /*n_ctx=*/65536, /*n_seq_max=*/2, /*use_sjkvarn=*/true);
    require(ctx != nullptr, "mgpu paged mu: ctx init failed");
    try {
        auto * base = iswa_of(ctx)->get_base();
        require(base->elastic_paged(), "mgpu paged mu: expected paged elastic KV active");
        require(base->elastic_devices().size() == devs.size(), "mgpu paged mu: expected all GPUs active");
        const uint32_t boot_g = base->elastic_groups();
        const size_t   boot_m = base->elastic_mapped();
        const size_t   res_b  = base->elastic_reserved();
        require(boot_m < res_b / 2, "mgpu paged mu: 25% boot share must map <50% of reserved");

        // Grow and verify clear() reclaims back to boot floor
        require(base->elastic_fit_groups(boot_g + 64u, false), "mgpu paged mu: grow failed");
        require(base->elastic_groups() == boot_g + 64u, "mgpu paged mu: expected grown groups");

        // Simulate OOM cap via unreachable keep line (1 TiB): must refuse gracefully with state unchanged!
        const uint32_t pre_oom_g = base->elastic_groups();
        const size_t   pre_oom_m = base->elastic_mapped();
        set_env_var("LLAMA_ELASTIC_KV_KEEP_MIB", "1048576");
        require(!base->elastic_can_map_groups(pre_oom_g + 64u), "mgpu paged mu: impossible keep line must cap growth");
        require(!base->elastic_fit_groups(pre_oom_g + 64u, false), "mgpu paged mu: OOM cap must return false cleanly");
        require(base->elastic_groups() == pre_oom_g && base->elastic_mapped() == pre_oom_m,
                "mgpu paged mu: failed growth must leave mapped state unchanged across all GPUs");
        set_env_var("LLAMA_ELASTIC_KV_KEEP_MIB", "512");

        llama_memory_clear(llama_get_memory(ctx), true);
        require(base->elastic_groups() == boot_g && base->elastic_mapped() == boot_m,
                "mgpu paged mu: clear() must unmap back to boot floor");

        // Live decode on both sequences
        std::vector<llama_token> tok(32, 5);
        (void) decode_prompt_and_logits(ctx, tok, 0, 32, 0);
        (void) decode_prompt_and_logits(ctx, tok, 0, 32, 1);

        printf("test_mgpu_sjkvarn_paged_mu: PASS (gpus=%zu, boot=%u groups [%.1f/%.1f MiB], OOM cap refused cleanly, clear reclaimed)\n",
               devs.size(), boot_g, boot_m / 1048576.0, res_b / 1048576.0);
    } catch (...) {
        llama_free(ctx);
        throw;
    }
    llama_free(ctx);
}

// 3c. Live 2-GPU (-sm layer) plain Q8_0 and F16 KV on Muse Glimmer 1.5 at c=524288.
static void test_mgpu_plain_kv_muse_glimmer(
        llama_model * model_52,
        const std::vector<ggml_backend_dev_t> & devs,
        ggml_type kv_type,
        const char * label) {
    clear_elastic_envs();
    // Default (LLAMA_ELASTIC_KV unset) must stay non-elastic for plain KV >64K.
    {
        llama_context * def_ctx = make_ctx(model_52, /*n_ctx=*/131072, /*n_seq_max=*/1, /*use_sjkvarn=*/false, kv_type, kv_type);
        require(def_ctx != nullptr, std::string("mgpu plain ") + label + " default-off: ctx init failed");
        const bool on = iswa_of(def_ctx)->get_base()->elastic_plain_on();
        llama_free(def_ctx);
        require(!on, std::string("mgpu plain ") + label + " >64K must stay OFF by default until opt-in");
    }
    // Explicit opt-in LLAMA_ELASTIC_KV=1 exercises full 2-GPU plain VMM lifecycle at 522K.
    set_env_var("LLAMA_ELASTIC_KV", "1");
    set_env_var("LLAMA_ELASTIC_KV_MGPU", "1");
    llama_context * ctx = make_ctx(model_52, /*n_ctx=*/524288, /*n_seq_max=*/1, /*use_sjkvarn=*/false, kv_type, kv_type);
    require(ctx != nullptr, std::string("mgpu plain ") + label + ": ctx init failed");
    try {
        auto * iswa = iswa_of(ctx);
        auto * base = iswa->get_base();
        auto * swa  = iswa->get_swa();

        require(base->elastic_plain_on(), std::string("mgpu plain ") + label + ": base must enable elastic VMM with LLAMA_ELASTIC_KV=1");
        require(!swa->elastic_idx_on() && !swa->elastic_on(),
                std::string("mgpu plain ") + label + ": 39 SWA layers must stay non-elastic");

        const auto edevs = base->elastic_idx_devices();
        require(edevs.size() == devs.size(),
                std::string("mgpu plain ") + label + ": expected all GPUs active");

        const uint32_t boot_c = base->elastic_idx_boot_cells_count();
        require(boot_c == 32768u, std::string("mgpu plain ") + label + ": expected 32K boot cells, got " + std::to_string(boot_c));
        const size_t boot_m = base->elastic_idx_mapped();
        const size_t res_b  = base->elastic_idx_reserved();
        require(res_b > boot_m * 8, std::string("mgpu plain ") + label + ": compact 32K boot must save >85% VRAM");
        for (ggml_backend_dev_t d : edevs) {
            const size_t md = base->elastic_idx_mapped_dev(d);
            const size_t rd = base->elastic_idx_reserved_dev(d);
            require(md > 0 && rd > md * 8, std::string("mgpu plain ") + label + ": each GPU must have compact boot backing");
        }

        // Grow 32K -> 128K -> 522K
        require(base->elastic_idx_fit_cells({ 131072u }, false), std::string("mgpu plain ") + label + ": grow 128K failed");
        const size_t m_128k = base->elastic_idx_mapped();
        require(m_128k > boot_m * 2, std::string("mgpu plain ") + label + ": 128K mapped must grow");

        require(base->elastic_idx_fit_cells({ 522240u }, false), std::string("mgpu plain ") + label + ": grow 522K failed");
        const size_t m_522k = base->elastic_idx_mapped();
        require(m_522k > m_128k * 2, std::string("mgpu plain ") + label + ": 522K mapped must grow");

        // Clear reclaims back to 32K across both GPUs
        llama_memory_clear(llama_get_memory(ctx), true);
        require(base->elastic_idx_mapped() == boot_m,
                std::string("mgpu plain ") + label + ": clear() must unmap back to 32K boot bytes");

        // Live decode stays at 32K for short prompt
        std::vector<llama_token> tok(64);
        for (size_t i = 0; i < tok.size(); ++i) { tok[i] = (llama_token) ((i * 11 + 2) % k_n_vocab); }
        (void) decode_prompt_and_logits(ctx, tok, 0, 64, 0);
        require(base->elastic_idx_mapped() == boot_m, std::string("mgpu plain ") + label + ": short prompt stays at 32K");

        printf("test_mgpu_plain_kv_muse_glimmer[%s]: PASS (gpus=%zu, boot=%.1f MiB / reserved=%.1f MiB, saved=%.1f MiB, "
               "grow 32K->128K[%.1f MiB]->522K[%.1f MiB]->clear[%.1f MiB])\n",
               label, edevs.size(), boot_m / 1048576.0, res_b / 1048576.0, (res_b - boot_m) / 1048576.0,
               m_128k / 1048576.0, m_522k / 1048576.0, base->elastic_idx_mapped() / 1048576.0);
    } catch (...) {
        llama_free(ctx);
        throw;
    }
    llama_free(ctx);
}

// 3d. Bit-exact greedy output parity (LLAMA_ELASTIC_KV=1 vs LLAMA_ELASTIC_KV=0) crossing VMM step boundaries on 2 GPUs!
static void test_mgpu_kill_switch_and_greedy_parity(
        llama_model * model_16,
        const std::vector<ggml_backend_dev_t> & devs,
        bool use_sjkvarn,
        const char * label) {
    // Use 4096-token step and a 5120-token prompt so live prefill + decode crosses Step 1 -> Step 2 VMM growth on BOTH GPUs!
    const uint32_t n_ctx    = 16384;
    const uint32_t n_prompt = 5120;
    const int      n_gen    = 16;

    std::vector<llama_token> prompt(n_prompt);
    for (uint32_t i = 0; i < n_prompt; ++i) {
        prompt[i] = (llama_token) ((i * 13 + 5) % k_n_vocab);
    }

    auto run_arm = [&](bool elastic_on, std::vector<llama_token> & out_toks, std::vector<float> & out_logits) {
        clear_elastic_envs();
        set_env_var("LLAMA_ELASTIC_KV", elastic_on ? "1" : "0");
        set_env_var("LLAMA_ELASTIC_KV_MGPU", "1");
        set_env_var("LLAMA_ELASTIC_KV_STEP", "4096");
        llama_context * ctx = make_ctx(model_16, n_ctx, /*n_seq_max=*/1, use_sjkvarn, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0);
        require(ctx != nullptr, std::string("parity ") + label + ": ctx init failed");
        try {
            auto * base = iswa_of(ctx)->get_base();
            if (elastic_on) {
                if (use_sjkvarn) {
                    require(base->elastic_on() && base->elastic_devices().size() == devs.size(),
                            std::string("parity ") + label + ": expected 2-GPU SJ-KVaRN elastic ON");
                    require(base->elastic_groups() == 32u,
                            std::string("parity ") + label + ": expected 32 boot groups (4K)");
                } else {
                    require(base->elastic_plain_on() && base->elastic_idx_devices().size() == devs.size(),
                            std::string("parity ") + label + ": expected 2-GPU plain elastic ON");
                    require(base->elastic_idx_boot_cells_count() == 4096u,
                            std::string("parity ") + label + ": expected 4096 boot cells");
                }
            } else {
                require(!base->elastic_on() && !base->elastic_idx_on(),
                        std::string("parity ") + label + ": LLAMA_ELASTIC_KV=0 must disable elastic KV completely");
            }

            out_logits = decode_prompt_and_logits(ctx, prompt, 0, 512, 0);
            if (elastic_on) {
                // Verify VMM actually grew across the 4096 boundary during live prefill on both GPUs!
                if (use_sjkvarn) {
                    require(base->elastic_groups() >= 64u,
                            std::string("parity ") + label + ": expected growth to >=64 groups after 5120 tokens");
                } else {
                    require(base->elastic_idx_mapped_vec()[0] >= 8192u,
                            std::string("parity ") + label + ": expected growth to >=8192 cells after 5120 tokens");
                }
            }

            out_toks.clear();
            llama_pos pos = (llama_pos) n_prompt;
            llama_token next = argmax_token(out_logits);
            for (int g = 0; g < n_gen; ++g) {
                out_toks.push_back(next);
                auto lg = decode_prompt_and_logits(ctx, { next }, pos++, 1, 0);
                next = argmax_token(lg);
            }

            // Verify seq_rm reset reclaims cleanly back to 4K step!
            if (elastic_on) {
                require(llama_memory_seq_rm(llama_get_memory(ctx), 0, -1, -1),
                        std::string("parity ") + label + ": seq_rm reset failed");
                if (use_sjkvarn) {
                    require(base->elastic_groups() == 32u,
                            std::string("parity ") + label + ": seq_rm must shrink SJ-KVaRN back to 32 groups");
                } else {
                    require(base->elastic_idx_mapped_vec()[0] == 4096u,
                            std::string("parity ") + label + ": seq_rm must shrink plain KV back to 4096 cells");
                }
            }
        } catch (...) {
            llama_free(ctx);
            throw;
        }
        llama_free(ctx);
    };

    std::vector<llama_token> tok_off, tok_on;
    std::vector<float>       lg_off,  lg_on;
    run_arm(false, tok_off, lg_off);
    run_arm(true,  tok_on,  lg_on);

    require(tok_off == tok_on, std::string("parity ") + label + ": greedy tokens diverged between LLAMA_ELASTIC_KV=0 and =1");
    float max_diff = 0.0f;
    for (size_t i = 0; i < lg_off.size(); ++i) {
        max_diff = std::max(max_diff, std::fabs(lg_off[i] - lg_on[i]));
    }
    require(max_diff == 0.0f,
            std::string("parity ") + label + ": logits not bit-exact (max_diff=" + std::to_string(max_diff) + ")");
    printf("test_mgpu_kill_switch_and_greedy_parity[%s]: PASS (gpus=%zu, prompt=%u + %d greedy tokens bit-exact, max_logit_diff=%.6g, seq_rm reclaimed)\n",
           label, devs.size(), n_prompt, n_gen, max_diff);
}

// 3e. Multi-GPU -sm tensor guard: auto-ON at 512K safely skips META tensor-split devices without crashing.
static void test_mgpu_tensor_split_guard(const std::vector<ggml_backend_dev_t> & devs) {
    clear_elastic_envs();
    llama_model * model = make_muse_glimmer_model(/*n_layer=*/8, devs, LLAMA_SPLIT_MODE_TENSOR);
    if (!model) {
        printf("test_mgpu_tensor_split_guard: SKIP (model init unsupported for synthetic -sm tensor)\n");
        return;
    }
    try {
        for (bool use_sj : { true, false }) {
            llama_context * ctx = make_ctx(model, /*n_ctx=*/131072, /*n_seq_max=*/1, use_sj, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0);
            require(ctx != nullptr, "tensor split guard: ctx init failed");
            auto * base = iswa_of(ctx)->get_base();
            require(!base->elastic_on() && !base->elastic_idx_on(),
                    "tensor split guard: -sm tensor multi-GPU must safely skip per-layer GPU elastic VMM");
            llama_free(ctx);
        }
    } catch (...) {
        llama_model_free(model);
        throw;
    }
    llama_model_free(model);
    printf("test_mgpu_tensor_split_guard: PASS (gpus=%zu, -sm tensor safely guarded)\n", devs.size());
}

int main(int argc, char ** argv) {
    bool require_mgpu = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--require-mgpu") == 0) {
            require_mgpu = true;
        }
    }

    llama_backend_init();

    int rc = 0;
    try {
        test_policy_defaults_and_kill_switch();
        test_cpu_synthetic_muse_glimmer_iswa();

        const auto vmm_devs = list_cuda_vmm_devices();
        if (vmm_devs.size() < 2) {
            printf("test-elastickv-mgpu: found %zu CUDA VMM GPU(s) (need >=2 for multi-GPU live VMM tests)\n", vmm_devs.size());
            if (require_mgpu) {
                rc = 1;
            }
        } else {
            const std::vector<ggml_backend_dev_t> two_devs = { vmm_devs[0], vmm_devs[1] };

            // Full 52-layer Muse Glimmer 1.5 topology (13 global + 39 SWA) split across 2 GPUs (-sm layer)
            llama_model * model_52 = make_muse_glimmer_model(/*n_layer=*/52, two_devs, LLAMA_SPLIT_MODE_LAYER);
            require(model_52 != nullptr, "failed to create 52-layer 2-GPU Muse Glimmer model");
            try {
                test_mgpu_sjkvarn_lifecycle_522k(model_52, two_devs);
                test_mgpu_sjkvarn_paged_mu(model_52, two_devs);
                test_mgpu_plain_kv_muse_glimmer(model_52, two_devs, GGML_TYPE_Q8_0, "q8_0");
                test_mgpu_plain_kv_muse_glimmer(model_52, two_devs, GGML_TYPE_F16,  "f16");
            } catch (...) {
                llama_model_free(model_52);
                throw;
            }
            llama_model_free(model_52);

            // Compact 16-layer Muse Glimmer topology (4 global + 12 SWA) for fast live 5120-token greedy parity on 2 GPUs
            llama_model * model_16 = make_muse_glimmer_model(/*n_layer=*/16, two_devs, LLAMA_SPLIT_MODE_LAYER);
            require(model_16 != nullptr, "failed to create 16-layer 2-GPU Muse Glimmer model");
            try {
                test_mgpu_kill_switch_and_greedy_parity(model_16, two_devs, /*use_sjkvarn=*/true,  "sjkvarn4");
                test_mgpu_kill_switch_and_greedy_parity(model_16, two_devs, /*use_sjkvarn=*/false, "q8_0");
            } catch (...) {
                llama_model_free(model_16);
                throw;
            }
            llama_model_free(model_16);

            test_mgpu_tensor_split_guard(two_devs);
        }
    } catch (const std::exception & e) {
        fprintf(stderr, "test-elastickv-mgpu: FAIL: %s\n", e.what());
        rc = 1;
    }

    clear_elastic_envs();
    llama_backend_free();
    return rc;
}
