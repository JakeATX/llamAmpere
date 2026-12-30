// Exercise real MTP cache restoration with a generated CPU model, split prefill, deferred rows, and adaptive draft widths.
// Restore into a fresh driver and a different destination sequence.
// --save-model PATH exports the fixture for other state tests.
// --memoryless-state-only PATH checks shared Gemma KV and memoryless sequence files.
// --bookkeep-output-only checks the experimental sampler output snapshot using only the CPU fixture.
// --bookkeep-sampler-only emits an exact common-sampler digest for fresh-process environment comparisons.
// --reserve-probe CTX PARALLEL [MODEL] measures production graph geometry without allocating weights or running kernels.
// --kept-graphs-users[-cuda]-only: check passes of four users with changing row counts under LLAMA_SPEC_VGRAPH_USERS=1.
// --slot-gap-draft[-old][-cuda]-only: draft steps of the users 0, 2 and 3 of four, LLAMA_SLOT_GAP=3 (-old: 2, nothing kept).
// --device-feedback[-cuda]-only and --qwen4exp-chain[-cuda]-only exercise the generated Qwen4exp helper.
// --moe-rounds[-cuda]-only: the MTP block of a model with experts by default, catch-up passes and feedback.
// --qwen4exp-compact[-cuda]-only additionally uses compact QSA and TQ5/TURBO4 helper KV.
// --qwen4exp-pool-only checks incremental pool metadata with the differential validator enabled.
// --qwen4exp-pool-store[-cuda]-only checks specialized KV-only pool inputs and full-graph continuation.
// --qwen4exp-indexer-layout[-cuda]-only compares compact and full indexer storage with identical target inputs.
// --qwen4exp-idx-ring[-cuda]-only checks rolling raw indexer key ring wrap, seq_cp CoW, QSPC state save/restore, and Q8 compact pools.
// --qwen4exp-selfcommit[-cuda]-only checks LLAMA_SELFCOMMIT persistent device kpool delta uploads, sync hold, and SJ-KVaRN seal queue.
// --qwen4exp-full-head[-cuda]-only checks batched full-head proposals and exact sequential suffix repair.
// --tail-chunks checks ragged prefill and restoration; add --device CUDA0 to run that matrix on CUDA.
// --empty-seq-restore-only checks empty single-sequence restores on CPU; add --device CUDA0 to run the SJ-KVaRN 4/4 case on CUDA.

#include "common.h"
#include "log.h"
#include "sampling.h"
#include "speculative.h"
#include "ggml-backend.h"
#include "ggml-alloc.h"
#include "ggml-cpu.h"
#include "gguf.h"
#include "llama.h"

#include "../ggml/src/ggml-impl.h"
#include "../ggml/src/ggml-backend-impl.h"
#include "../src/llama-arch.h"
#include "../src/llama-batch.h"
#include "../src/llama-context.h"
#include "../src/llama-ext.h"
#include "../src/llama-graph.h"
#include "../src/llama-kv-cache.h"
#include "../src/llama-kv-cache-iswa.h"
#include "../src/llama-memory.h"
#include "../src/llama-memory-hybrid.h"
#include "../src/llama-memory-hybrid-idx.h"
#include "../src/llama-moe-cache.h"
#include "../src/llama-mtp-chain-sample.h"
#include "../src/llama-model.h"
#include "../src/llama-mmap.h"
#include "../src/llama-model-saver.h"
#include "test-kv-writer.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <stdexcept>
#include <set>
#include <string>
#include <thread>
#include <vector>
#ifndef _WIN32
#include <sys/resource.h>
#include <sys/mman.h>
#include <unistd.h>
#endif

static constexpr uint32_t n_vocab = 32, n_embd = 256;
static size_t scratch_borrows = 0, scratch_releases = 0, scratch_fallbacks = 0, compute_shares = 0;
static size_t borrowed_host_pins = 0, borrowed_host_pin_failures = 0;
static bool bookkeep_sequential = false;
static size_t half_vocab_maps = 0;
static size_t half_vocab_compact_heads = 0;
static size_t pool_store_fills = 0;
static size_t graph_reservations = 0;
static size_t gemma_fb_engaged = 0, gemma_fb_ready = 0;
static bool force_no_flash_attn = false; // the Gemma fixture only: see run_gemma4_device_feedback

static void require(bool condition, const char * message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

// Check the rendered owning batch, rather than the source row buffer. This
// catches borrowed-row reuse that otherwise changes inputs when batch width changes.
static uint64_t check_teacher_batch(const llama_batch_ext & batch, size_t width, uint64_t digest) {
    const bool use_state = !batch.tokens.empty() && batch.tokens[0].has_state;
    const size_t batch_width = use_state ? batch.n_embd_state : batch.n_embd;
    const auto & vec = use_state ? batch.state : batch.embd;
    require(batch_width == width, "teacher batch embedding width");
    auto observe = [&](const void * data, size_t size) {
        const auto * p = static_cast<const uint8_t *>(data);
        for (size_t i = 0; i < size; ++i) { digest = (digest ^ p[i]) * UINT64_C(1099511628211); }
    };
    for (const auto & token : batch.tokens) {
        const bool has_row = use_state ? token.has_state : token.has_embd;
        const size_t off   = use_state ? token.state_off : token.embd_off;
        require(has_row && off + width <= vec.size(), "teacher row is retained");
        const auto * row = vec.data() + off;
        for (size_t j = 0; j < width; ++j) {
            require(row[j] == float((int) ((j + token.pos[0]) % 19) - 9) / 19.0f,
                    "serialized teacher row matches its logical position");
        }
        observe(&token.id, sizeof(token.id));
        observe(token.pos.data(), sizeof(llama_pos) * token.pos.size());
        observe(row, width * sizeof(float));
    }
    return digest;
}

static void embedding_input_u64(std::vector<uint8_t> & bytes, uint64_t value) {
    for (int j = 0; j < 8; ++j) { bytes.push_back(uint8_t(value >> (8*j))); }
}

static uint64_t embedding_input_digest(const std::vector<uint8_t> & bytes) {
    uint64_t result = UINT64_C(14695981039346656037);
    for (uint8_t value : bytes) { result = (result ^ value)*UINT64_C(1099511628211); }
    return result;
}

// Check the rendered owning batch, not the non-owning common_batch row views.
// The transcript contains actual row data and metadata without batch boundaries,
// so concatenated singleton materializations compare exactly with merged rows.
static llama_batch_ext * checked_embedding_batch(common_batch & input, const std::vector<float> & expected,
        size_t width, std::vector<uint8_t> * transcript = nullptr, size_t transcript_rows = SIZE_MAX) {
    const size_t rows = input.size();
    require(width > 0 && expected.size() >= rows*width, "embedding oracle has every intended logical row");
    auto * result = input.get();
    require(result && result->tokens.size() == rows, "rendered embedding batch owns all token rows");
    const bool use_state = rows > 0 && result->tokens[0].has_state;
    const size_t batch_width = use_state ? result->n_embd_state : result->n_embd;
    const auto & vec = use_state ? result->state : result->embd;
    require(batch_width == width && vec.size() == rows*width,
            "rendered embedding batch owns the complete row matrix");
    for (size_t row = 0; row < rows; ++row) {
        const auto & want = input.tokens[row];
        const auto & actual = result->tokens[row];
        const bool has_row    = use_state ? actual.has_state : actual.has_embd;
        const size_t off      = use_state ? actual.state_off : actual.embd_off;
        const float * src_ptr = use_state ? want.state.data : want.embd.data;
        require(has_row && off == row*width && off + width <= vec.size(),
                "rendered embedding row has its own bounded offset");
        const float * data = vec.data() + off;
        require(data != src_ptr && std::memcmp(data, expected.data() + row*width, width*sizeof(float)) == 0,
                "actual owning batch preserves every intended embedding bit after get");
        std::vector<llama_seq_id> seq_ids(actual.seq_ids.begin(), actual.seq_ids.end());
        std::sort(seq_ids.begin(), seq_ids.end());
        std::vector<llama_seq_id> expected_seq_ids { want.seq_id };
        expected_seq_ids.insert(expected_seq_ids.end(), want.seq_ids_extra.begin(), want.seq_ids_extra.end());
        std::sort(expected_seq_ids.begin(), expected_seq_ids.end());
        expected_seq_ids.erase(std::unique(expected_seq_ids.begin(), expected_seq_ids.end()), expected_seq_ids.end());
        require(actual.id == want.id && actual.pos == want.pos && actual.output == want.output &&
                    actual.decision_order == want.decision_order && seq_ids == expected_seq_ids,
                "actual owning batch preserves token, position, sequence and output metadata");
        if (transcript && row < transcript_rows) {
            embedding_input_u64(*transcript, uint32_t(actual.id));
            for (llama_pos pos : actual.pos) { embedding_input_u64(*transcript, uint32_t(pos)); }
            embedding_input_u64(*transcript, actual.output);
            embedding_input_u64(*transcript, uint32_t(actual.decision_order));
            embedding_input_u64(*transcript, seq_ids.size());
            for (llama_seq_id seq : seq_ids) { embedding_input_u64(*transcript, uint32_t(seq)); }
            embedding_input_u64(*transcript, width);
            for (size_t j = 0; j < width; ++j) {
                uint32_t bits;
                std::memcpy(&bits, data + j, sizeof(bits));
                for (int k = 0; k < 4; ++k) { transcript->push_back(uint8_t(bits >> (8*k))); }
            }
        }
    }
    return result;
}

static void tensor_data(ggml_tensor * tensor, void * user_data) {
    std::mt19937 rng(std::hash<std::string>()(tensor->name));
    std::normal_distribution<float> dist(0.0f, 0.1f);
    require(tensor->type == GGML_TYPE_F32, "fixture tensor type");
    const std::string name = tensor->name;
    const bool fold_ssm_a = user_data && *static_cast<const bool *>(user_data) &&
            name.size() >= 6 && name.compare(name.size() - 6, 6, ".ssm_a") == 0;
    std::vector<float> data(ggml_nelements(tensor));
    for (auto & value : data) {
        value = dist(rng);
        // The converter folds -exp(A_log); positive decay makes long recurrence grow.
        if (fold_ssm_a) { value = -std::exp(value); }
    }
    ggml_backend_tensor_set(tensor, data.data(), 0, ggml_nbytes(tensor));
}

struct model_geometry {
    uint32_t vocab = n_vocab, embd = n_embd, layers = 3, ff = 128;
    uint32_t heads = 1, heads_kv = 1, head_dim = n_embd, attention_interval = 2;
    uint32_t ssm_inner = 128, ssm_rank = 1, ssm_groups = 1;
    uint32_t rope_dim = n_embd;
    uint32_t kpool = 0;
    uint32_t indexer_top_k = 131072;
    uint32_t indexer_head_dim = 0;
    bool fold_ssm_a = false;
    std::vector<uint32_t> rope_sections = {64, 64, 64, 64};
};

static llama_model * make_model(bool no_alloc = false, const model_geometry & g = {}, llm_arch arch = LLM_ARCH_QWEN35, ggml_backend_dev_t device = nullptr,
        const llama_model_tensor_buft_override * overrides = nullptr, llama_split_mode split_mode = LLAMA_SPLIT_MODE_LAYER) {
    gguf_context * meta = gguf_init_empty();
    test_kv_writer ms(arch, meta); // the saver no longer takes (arch, ctx)
    ms.add_kv(LLM_KV_GENERAL_ARCHITECTURE, llm_arch_name(arch));
    ms.add_kv(LLM_KV_VOCAB_SIZE, g.vocab);
    ms.add_kv(LLM_KV_CONTEXT_LENGTH, uint32_t(2048));
    ms.add_kv(LLM_KV_EMBEDDING_LENGTH, g.embd);
    ms.add_kv(LLM_KV_BLOCK_COUNT, g.layers);
    ms.add_kv(LLM_KV_NEXTN_PREDICT_LAYERS, arch == LLM_ARCH_GEMMA4 ? uint32_t(0) :
            arch == LLM_ARCH_GEMMA4_ASSISTANT ? g.layers : uint32_t(1));
    ms.add_kv(LLM_KV_FEED_FORWARD_LENGTH, g.ff);
    ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT, g.heads);
    ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT_KV, g.heads_kv);
    ms.add_kv(LLM_KV_ATTENTION_KEY_LENGTH, g.head_dim);
    ms.add_kv(LLM_KV_ATTENTION_VALUE_LENGTH, g.head_dim);
    ms.add_kv(LLM_KV_ROPE_DIMENSION_COUNT, g.rope_dim);
    ms.add_kv(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, 1e-5f);
    ms.add_kv(LLM_KV_ROPE_DIMENSION_SECTIONS, g.rope_sections);
    ms.add_kv(LLM_KV_FULL_ATTENTION_INTERVAL, g.attention_interval);
    ms.add_kv(LLM_KV_SSM_CONV_KERNEL, uint32_t(4));
    ms.add_kv(LLM_KV_SSM_INNER_SIZE, g.ssm_inner);
    ms.add_kv(LLM_KV_SSM_STATE_SIZE, uint32_t(128));
    ms.add_kv(LLM_KV_SSM_TIME_STEP_RANK, g.ssm_rank);
    ms.add_kv(LLM_KV_SSM_GROUP_COUNT, g.ssm_groups);
    if (arch == LLM_ARCH_GEMMA4 || arch == LLM_ARCH_GEMMA4_ASSISTANT) {
        ms.add_kv(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN, std::vector<uint32_t> { 1, 0 });
        ms.add_kv(LLM_KV_ATTENTION_SLIDING_WINDOW, uint32_t(64));
        ms.add_kv(LLM_KV_ATTENTION_KEY_LENGTH_SWA, g.head_dim);
        ms.add_kv(LLM_KV_ATTENTION_VALUE_LENGTH_SWA, g.head_dim);
        ms.add_kv(LLM_KV_EMBEDDING_LENGTH_PER_LAYER, uint32_t(0));
        if (arch == LLM_ARCH_GEMMA4_ASSISTANT) {
            ms.add_kv(LLM_KV_EMBEDDING_LENGTH_OUT, uint32_t(n_embd));
        }
    }
    if (arch == LLM_ARCH_QWEN4EXP) {
        ms.add_kv(LLM_KV_HYPER_CONNECTION_COUNT, uint32_t(4));
        ms.add_kv(LLM_KV_HYPER_CONNECTION_LOW_RANK, uint32_t(8));
        ms.add_kv(LLM_KV_ATTENTION_INDEXER_HEAD_COUNT, uint32_t(1));
        ms.add_kv(LLM_KV_ATTENTION_INDEXER_KEY_LENGTH, g.indexer_head_dim ? g.indexer_head_dim : g.head_dim);
        ms.add_kv(LLM_KV_ATTENTION_INDEXER_TOP_K, g.indexer_top_k);
        ms.add_kv(LLM_KV_ATTENTION_COMPRESS_RATIOS, std::vector<uint32_t>(g.layers, g.kpool));
        ms.add_kv(LLM_KV_EXPERT_COUNT, uint32_t(4));
        ms.add_kv(LLM_KV_EXPERT_USED_COUNT, uint32_t(2));
        ms.add_kv(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, g.ff);
        ms.add_kv(LLM_KV_EXPERT_SHARED_FEED_FORWARD_LENGTH, g.ff);
    }
    if (arch == LLM_ARCH_QWEN35MOE) {
        ms.add_kv(LLM_KV_EXPERT_COUNT, uint32_t(4));
        ms.add_kv(LLM_KV_EXPERT_USED_COUNT, uint32_t(2));
        ms.add_kv(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, g.ff);
        ms.add_kv(LLM_KV_EXPERT_SHARED_FEED_FORWARD_LENGTH, g.ff);
    }
    ms.add_kv(LLM_KV_TOKENIZER_MODEL, "test");
    std::vector<std::string> tokens;
    for (uint32_t i = 0; i < g.vocab; ++i) {
        tokens.push_back("tok_" + std::to_string(i));
    }
    ms.add_kv(LLM_KV_TOKENIZER_LIST, tokens);
    ms.add_kv(LLM_KV_TOKENIZER_SCORES, std::vector<float>(g.vocab, 0.0f));
    llama_model_params mp = llama_model_default_params();
    ggml_backend_dev_t dev0 = device;
    if (!dev0 && split_mode == LLAMA_SPLIT_MODE_TENSOR) {
        dev0 = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    }
    ggml_backend_dev_t devices[] = { dev0, nullptr };
    mp.n_gpu_layers = device ? 999 : 0;
    mp.split_mode = split_mode;
    mp.devices = devices;
    mp.load_mtp = true;
    mp.no_alloc = no_alloc;
    mp.tensor_buft_overrides = overrides;
    bool fold_ssm_a = g.fold_ssm_a;
    llama_model * model = llama_model_init_from_user(meta, tensor_data, &fold_ssm_a, mp);
    gguf_free(meta);
    require(model != nullptr, "create fixture model");
    return model;
}

struct cache_config {
    const char * name;
    ggml_type k, v;
    uint32_t sj_k = 0, sj_v = 0;
    ggml_type body = GGML_TYPE_F32;
    bool sj_draft = false; // the draft cache inherits the trunk's SJ-KVaRN (--spec-draft-sjkvarn)
    bool sequential = false; // the draft decodes one token at a time (no chained drafting)
};

struct contexts {
    llama_context * tgt = nullptr;
    llama_context * dft = nullptr;
    common_speculative * spec = nullptr;

    contexts(llama_model * model, const cache_config & config, uint32_t batch_size = 128,
            common_speculative_type type = COMMON_SPECULATIVE_TYPE_DRAFT_MTP_ADAPTIVE, uint32_t ubatch_size = 0, uint32_t parallel = 2, uint32_t context_per_seq = 4096, llama_model * draft_model = nullptr,
            const char * draft_vocab_map = nullptr, bool backend_sampling = true,
            ggml_backend_sched_eval_callback eval_callback = nullptr, void * eval_user_data = nullptr, int draft_max = 4,
            bool tail_chunks = false, uint32_t draft_window = 0, bool kv_unified = false) {
        llama_context_params cp = llama_context_default_params();
        cp.cb_eval = eval_callback;
        cp.cb_eval_user_data = eval_user_data;
        cp.n_batch = batch_size;
        cp.n_ubatch = ubatch_size ? ubatch_size : batch_size;
        cp.n_seq_max = parallel;
        cp.n_ctx = context_per_seq * parallel;
        cp.kv_unified = kv_unified;
        cp.n_rs_seq = tail_chunks ? 8 : 4;
        cp.n_threads = cp.n_threads_batch = 2;
        cp.offload_kqv = model->n_devices() > 0;
        cp.flash_attn_type = force_no_flash_attn ? LLAMA_FLASH_ATTN_TYPE_DISABLED : LLAMA_FLASH_ATTN_TYPE_ENABLED;
        cp.type_k = config.k;
        cp.type_v = config.v;
        if (config.sj_k) {
            cp.sj_kvarn_bits_k = config.sj_k;
            cp.sj_kvarn_bits_v = config.sj_v;
            cp.sj_kvarn_body_type = config.body;
            cp.sj_kvarn_staging_type = GGML_TYPE_TQ6_0;
            cp.sj_kvarn_sink_type = GGML_TYPE_F16;
            cp.sj_kvarn_sink = 128;
            cp.sj_kvarn_tail = tail_chunks ? 4096 : 128;
            cp.sj_kvarn_tail_max = tail_chunks ? 8192 : 256;
        }
        tgt = llama_init_from_model(model, cp);
        require(tgt != nullptr, "create target context");
        cp.ctx_type = LLAMA_CONTEXT_TYPE_MTP;
        cp.ctx_other = tgt;
        cp.draft_vocab_map = draft_vocab_map;
        cp.draft_attn_window = (int32_t) draft_window;
        cp.draft_attn_sink = draft_window ? 4 : 0;
        cp.n_rs_seq = 0;
        if (tail_chunks) {
            cp.n_outputs_max = 8;
        }
        if (!config.sj_draft) {
            cp.sj_kvarn_bits_k = cp.sj_kvarn_bits_v = 0;
        }
        if (config.sj_k && !config.sj_draft) {
            cp.type_k = COMMON_SJKVARN_MTP_DRAFT_KV[0];
            cp.type_v = COMMON_SJKVARN_MTP_DRAFT_KV[1];
        }
        dft = llama_init_from_model(draft_model ? draft_model : model, cp);
        require(dft != nullptr, "create draft context");
        common_params_speculative params;
        params.types = { type };
        params.draft.ctx_tgt = tgt;
        params.draft.ctx_dft = dft;
        params.draft.n_max = draft_max;
        params.draft.n_min_adaptive = tail_chunks ? 8 : 3;
        params.draft.p_min = 0.0f;
        params.draft.chain = (tail_chunks || !bookkeep_sequential) && !config.sequential;
        params.draft.backend_sampling = backend_sampling;
        spec = common_speculative_init(params, parallel);
        require(spec != nullptr, "create MTP driver");
    }

    ~contexts() {
        common_speculative_free(spec);
        llama_free(dft);
        llama_free(tgt);
    }
};

static llama_token token_at(llama_pos pos) {
    return (pos * 7 + 3) % n_vocab;
}

static void process(contexts & ctx, const llama_tokens & tokens, llama_pos pos, llama_seq_id seq, bool all_outputs = true) {
    common_batch batch(ctx.tgt);
    for (size_t i = 0; i < tokens.size(); ++i) {
        batch.add(tokens[i], pos++, seq, all_outputs || i + 1 == tokens.size());
    }
    require(llama_process(ctx.tgt, LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0, "target decode");
    require(common_speculative_process(ctx.spec, batch), "MTP process");
}

static void prefill(contexts & ctx, llama_pos from, llama_pos to, llama_seq_id seq) {
    while (from < to) {
        llama_tokens tokens;
        const llama_pos end = std::min(from + (llama_pos) llama_n_batch(ctx.tgt), to);
        for (llama_pos pos = from; pos < end; ++pos) {
            tokens.push_back(token_at(pos));
        }
        process(ctx, tokens, from, seq);
        from = end;
    }
}

struct snapshot {
    std::vector<uint8_t> tgt, dft, spec;
};

static std::vector<uint8_t> save(llama_context * ctx, llama_seq_id seq) {
    const auto flags = LLAMA_STATE_SEQ_FLAGS_KEEP_LAYOUT;
    std::vector<uint8_t> state(llama_state_seq_get_size_ext(ctx, seq, flags));
    require(!state.empty(), "sequence state exists");
    require(llama_state_seq_get_data_ext(ctx, state.data(), state.size(), seq, flags) == state.size(), "save sequence state");
    return state;
}

static snapshot save(contexts & ctx, llama_seq_id seq) {
    snapshot state { save(ctx.tgt, seq), save(ctx.dft, seq), {} };
    const size_t predicted = common_speculative_get_state_size(ctx.spec, seq);
    require(predicted > 0 && predicted != SIZE_MAX, "MTP size preflight has a finite snapshot size");
    require(common_speculative_get_state(ctx.spec, seq, state.spec) && !state.spec.empty(), "MTP snapshot contains carry and adaptive state");
    require(predicted == state.spec.size(), "MTP size preflight matches carry, deferred rows and adaptive state");
    require(common_speculative_get_state_size(ctx.spec, -1) == 0, "invalid MTP sequence has no serialized bytes");
    return state;
}

static void check_rejected_state(contexts & ctx, llama_seq_id seq, const std::vector<uint8_t> & valid) {
    for (int test = 0; test < 3; ++test) {
        auto invalid = valid;
        if (test == 0) {
            invalid.clear();
        } else if (test == 1) {
            invalid.pop_back();
        } else {
            invalid.front() ^= 0xff;
        }
        require(!common_speculative_restore_state(ctx.spec, seq, invalid), "invalid MTP state is rejected");
        std::vector<uint8_t> after;
        require(common_speculative_get_state(ctx.spec, seq, after) && after == valid, "invalid MTP state leaves sequence unchanged");
    }
}

static void restore(contexts & ctx, const snapshot & state, llama_seq_id seq) {
    const auto flags = LLAMA_STATE_SEQ_FLAGS_KEEP_LAYOUT;
    require(llama_state_seq_set_data_ext(ctx.tgt, state.tgt.data(), state.tgt.size(), seq, flags) == state.tgt.size(), "restore target state");
    require(llama_state_seq_set_data_ext(ctx.dft, state.dft.data(), state.dft.size(), seq, flags) == state.dft.size(), "restore draft state");
    require(common_speculative_restore_state(ctx.spec, seq, state.spec), "restore MTP host state");
    std::vector<uint8_t> round_trip;
    require(common_speculative_get_state(ctx.spec, seq, round_trip) && round_trip == state.spec, "MTP snapshot round trip across sequences");
    check_rejected_state(ctx, seq, round_trip);
}

struct schedule {
    std::vector<size_t> widths;
    std::vector<llama_tokens> tokens;

    bool operator==(const schedule & other) const {
        return widths == other.widths && tokens == other.tokens;
    }
};

static void require_schedule(const schedule & actual, const schedule & expected, const char * message) {
    if (actual == expected) {
        return;
    }
    fprintf(stderr, "%s: reference widths", message);
    for (size_t width : expected.widths) {
        fprintf(stderr, " %zu", width);
    }
    fprintf(stderr, "; restored widths");
    for (size_t width : actual.widths) {
        fprintf(stderr, " %zu", width);
    }
    fprintf(stderr, "\n");
    for (size_t round = 0; round < std::min(actual.tokens.size(), expected.tokens.size()); ++round) {
        const auto & got = actual.tokens[round];
        const auto & ref = expected.tokens[round];
        if (got != ref) {
            fprintf(stderr, "first differing draft round %zu: reference", round);
            for (llama_token token : ref) {
                fprintf(stderr, " %d", token);
            }
            fprintf(stderr, "; restored");
            for (llama_token token : got) {
                fprintf(stderr, " %d", token);
            }
            fprintf(stderr, "\n");
            break;
        }
    }
    require(false, message);
}

static schedule generate(contexts & ctx, llama_seq_id seq, llama_pos & pos, int first, int count, bool sampled_chain = false,
        bool require_chain_decode = true) {
    schedule result;
    common_params_sampling sampling;
    sampling.temp = sampled_chain ? 1.0f : 0.0f;
    if (sampled_chain) {
        sampling.seed = 9127;
        sampling.top_k = 10;
        sampling.top_p = 0.95f;
        sampling.min_p = 0.0f;
        sampling.min_keep = 1;
        sampling.dynatemp_range = 0.0f;
        sampling.samplers = { COMMON_SAMPLER_TYPE_TOP_K, COMMON_SAMPLER_TYPE_TOP_P,
            COMMON_SAMPLER_TYPE_MIN_P, COMMON_SAMPLER_TYPE_TEMPERATURE };
    }
    for (int round = first; round < first + count; ++round) {
        llama_tokens prompt, draft;
        std::vector<std::vector<llama_token_data>> proposal_q;
        auto & dp = common_speculative_get_draft_params(ctx.spec, seq);
        dp = {};
        dp.drafting = true;
        dp.pos0 = pos;
        dp.id_last = token_at(pos);
        dp.prompt = &prompt;
        dp.result = &draft;
        dp.sampling = &sampling;
        dp.result_q = sampled_chain ? &proposal_q : nullptr;
        llama_synchronize(ctx.dft);
        const auto before = llama_perf_context(ctx.dft);
        common_speculative_draft(ctx.spec);
        require(!draft.empty(), "MTP drafted tokens");
        if (sampled_chain) {
            llama_synchronize(ctx.dft);
            const auto after = llama_perf_context(ctx.dft);
            require(!require_chain_decode || (after.n_eval == before.n_eval && after.n_p_eval >= before.n_p_eval + (int) draft.size()),
                    "sampled chain drafts in one multi-token decode without sequential single-token evaluations");
            require(proposal_q.size() == draft.size() &&
                    std::all_of(proposal_q.begin(), proposal_q.end(), [](const std::vector<llama_token_data> & q) { return !q.empty(); }),
                    "sampled chain returns a proposal distribution for every token");
        }
        result.widths.push_back(draft.size());
        result.tokens.push_back(draft);
        llama_tokens verify { dp.id_last };
        verify.insert(verify.end(), draft.begin(), draft.end());
        process(ctx, verify, pos, seq);
        // The sequential BOOKKEEP fixture also rejects the entire draft prefix.
        // The current input still commits one row; deferred speculative rows must
        // not survive to the next draft or to a saved/restored continuation.
        // Six consecutive full accepts are required to climb from width 3.
        // Follow them with partial and zero acceptance rather than resetting
        // the streak before this fixture has exercised width 4.
        const int accepted = bookkeep_sequential
            ? (round % 8 == 7 ? 0 : (round % 8 == 6 ? 1 : (int) draft.size()))
            : (round % 7 == 6 ? 1 : (int) draft.size());
        common_speculative_accept(ctx.spec, seq, accepted);
        pos += accepted + 1;
        require(llama_memory_seq_rm(llama_get_memory(ctx.tgt), seq, pos, -1), "target rollback");
        require(llama_memory_seq_rm(llama_get_memory(ctx.dft), seq, pos, -1), "draft rollback");
    }
    return result;
}

// [KVRESTORE] Two sequences share one unified MTP draft ring (--spec-draft-window with --kv-unified). Sequence 0
// prefills alone and fills the whole ring; its server-style checkpoint (target PARTIAL_ONLY, drafter PARTIAL_ONLY |
// KEEP_LAYOUT) then carries every ring cell, masked ones included. Sequence 1 prefills next and takes most of the
// ring. Restoring sequence 0 must still succeed (it used to fail: "failed to find N available cells") and draft
// exactly what an uninterrupted sequence 0 drafts.
// LLAMA_SPEC_VGRAPH_USERS: four users whose drafts change their length every round, one of them pausing at times. Kept check
// graphs must give the same bits as graphs built anew, and must really be used again.
static void run_kept_graphs_users(bool cuda) {
    ggml_backend_dev_t gpu = cuda ? ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU) : nullptr;
    require(!cuda || gpu != nullptr, "kept graphs: no card");
    llama_model * model = make_model(false, {}, LLM_ARCH_QWEN35, gpu);
    const cache_config config{"F16", GGML_TYPE_F16, GGML_TYPE_F16};
    const std::vector<std::array<int, 4>> rounds = { // rows per user
        {4, 4, 4, 4}, {5, 5, 5, 5}, {4, 4, 4, 4}, {5, 5, 5, 5}, {4, 4, 4, 0}, {4, 4, 4, 4}, {4, 4, 4, 0}, {4, 0, 4, 4},
        {5, 5, 5, 5}, {4, 0, 4, 4}, {3, 3, 3, 3}, {4, 4, 4, 4}, {3, 3, 3, 3}, {5, 5, 5, 5}, {2, 2, 2, 2}, {4, 4, 4, 4},
        {1, 0, 1, 1}, {1, 0, 1, 1}, {1, 1, 1, 1}, {1, 0, 1, 1}, {1, 0, 1, 0}, {1, 0, 1, 0}, {4, 4, 4, 4}, {1, 0, 1, 0},
    };
    std::vector<float> logits[2];
    int reused[2] = {};
    for (int kept = 0; kept < 2; ++kept) {
        // on a card of 16 GiB or more the switch alone turns it on, elsewhere LLAMA_SPEC_VGRAPH=1 has to
        common_set_env("LLAMA_SPEC_VGRAPH", !kept ? "0" : cuda ? "" : "1");
        contexts ctx(model, config, 128, COMMON_SPECULATIVE_TYPE_DRAFT_MTP_ADAPTIVE, 0, 4);
        std::array<llama_pos, 4> pos = {};
        for (int s = 0; s < 4; ++s) {
            prefill(ctx, 0, 16 + s, s);
            pos[s] = 16 + s;
        }
        const int before = llama_perf_context(ctx.tgt).n_reused;
        for (const auto & rows : rounds) {
            common_batch batch(ctx.tgt);
            int n = 0;
            for (int s = 0; s < 4; ++s) {
                for (int i = 0; i < rows[s]; ++i, ++n) {
                    batch.add(token_at(pos[s] + s), pos[s], s, true);
                    pos[s]++;
                }
            }
            require(llama_process(ctx.tgt, LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0, "kept graphs: decode");
            for (int i = 0; i < n; ++i) {
                const float * row = llama_get_logits_ith(ctx.tgt, i);
                require(row != nullptr, "kept graphs: logits");
                logits[kept].insert(logits[kept].end(), row, row + n_vocab);
            }
        }
        reused[kept] = llama_perf_context(ctx.tgt).n_reused - before;
    }
    common_set_env("LLAMA_SPEC_VGRAPH", "");
    llama_model_free(model);
    size_t differ = 0;
    require(logits[0].size() == logits[1].size() && !logits[0].empty(), "kept graphs: rows");
    for (size_t i = 0; i < logits[0].size(); ++i) {
        differ += !std::isfinite(logits[0][i]) || std::memcmp(&logits[0][i], &logits[1][i], sizeof(float)) != 0;
    }
    std::printf("kept graphs, 4 users, %zu rounds: %d used again without, %d with kept graphs, %zu of %zu values differ\n",
            rounds.size(), reused[0], reused[1], differ, logits[0].size());
    require(differ == 0, "kept graphs: other values");
    require(reused[1] >= reused[0] + 8, "kept graphs: not used again");
}

// Draft steps of the users 0, 2 and 3 of four (user 1 idle): the cache of the drafter splits them into {0} and {2, 3}. The
// reference decodes the two parts as steps of their own, the bits must be the same. With LLAMA_SLOT_GAP=3 both parts keep
// their graph and are used again, before that they took turns in one kept graph and every step built both.
static void run_slot_gap_draft(bool cuda) {
    ggml_backend_dev_t gpu = cuda ? ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU) : nullptr;
    require(!cuda || gpu != nullptr, "slot gap draft: no card");
    llama_model * model = make_model(false, {}, LLM_ARCH_QWEN35, gpu);
    const cache_config config{"F16", GGML_TYPE_F16, GGML_TYPE_F16};
    const int n_embd = llama_model_n_embd(model);
    const int steps  = 24;
    std::vector<float> logits[2];
    int reused = 0;
    for (int split = 0; split < 2; ++split) { // 0 = one step of three users, 1 = the reference
        contexts ctx(model, config, 128, COMMON_SPECULATIVE_TYPE_DRAFT_MTP_ADAPTIVE, 0, 4);
        std::array<llama_pos, 4> pos = {};
        std::array<llama_token, 64>    token;
        std::array<llama_pos, 64>      batch_pos;
        std::array<int32_t, 64>        n_seq_id;
        std::array<llama_seq_id, 64>   seq;
        std::array<llama_seq_id *, 64> seq_id;
        std::array<int8_t, 64>         output;
        std::vector<float>             hidden((size_t) 64*n_embd);
        for (int i = 0; i < 64; ++i) {
            n_seq_id[i] = 1;
            seq_id[i]   = &seq[i];
        }
        llama_batch batch = {
            0, token.data(), hidden.data(), batch_pos.data(), n_seq_id.data(), seq_id.data(), output.data(),
        };
        const auto add = [&](llama_seq_id s, bool read) {
            const int i  = batch.n_tokens++;
            token[i]     = token_at(pos[s] + s);
            batch_pos[i] = pos[s]++;
            seq[i]       = s;
            output[i]    = read;
            for (int k = 0; k < n_embd; ++k) {
                hidden[(size_t) i*n_embd + k] = 0.01f*(float) ((pos[s]*31 + k*7 + s) % 97 - 48);
            }
        };
        const auto decode = [&](bool keep) {
            require(llama_decode(ctx.dft, batch) == 0, "slot gap draft: decode");
            for (int i = 0; keep && i < batch.n_tokens; ++i) {
                const float * row = llama_get_logits_ith(ctx.dft, i);
                require(row != nullptr, "slot gap draft: logits");
                logits[split].insert(logits[split].end(), row, row + n_vocab);
            }
            batch.n_tokens = 0;
        };
        for (int s = 0; s < 4; ++s) {
            for (int i = 0; i < 16 + s; ++i) {
                add(s, false);
            }
            decode(false);
        }
        const int before = llama_perf_context(ctx.dft).n_reused;
        for (int i = 0; i < steps; ++i) {
            add(0, true);
            if (split) {
                decode(true);
            }
            add(2, true);
            add(3, true);
            decode(true);
        }
        if (!split) {
            reused = llama_perf_context(ctx.dft).n_reused - before;
        }
    }
    llama_model_free(model);
    size_t differ = 0;
    require(logits[0].size() == logits[1].size() && !logits[0].empty(), "slot gap draft: rows");
    for (size_t i = 0; i < logits[0].size(); ++i) {
        differ += !std::isfinite(logits[0][i]) || std::memcmp(&logits[0][i], &logits[1][i], sizeof(float)) != 0;
    }
    const bool on = atoi(common_get_env("LLAMA_SLOT_GAP").c_str()) >= 3;
    std::printf("slot gap, draft steps of users 0, 2 and 3: %d of %d graphs used again (%s), %zu of %zu values differ\n",
            reused, 2*steps, on ? "kept" : "not kept", differ, logits[0].size());
    require(differ == 0, "slot gap draft: other values");
    require(on ? reused >= 2*steps - 8 : reused <= 8, "slot gap draft: graphs used again");
}

static void run_draft_ring_restore(llama_model * model) {
    const cache_config config { "draft ring", GGML_TYPE_F16, GGML_TYPE_F16 };
    const uint32_t window = 64;
    const llama_pos n_prompt = 384;
    const auto flags_tgt = LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY;
    const auto flags_dft = LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY | LLAMA_STATE_SEQ_FLAGS_KEEP_LAYOUT;
    const auto get = [](llama_context * ctx, llama_seq_id seq, llama_state_seq_flags flags) {
        std::vector<uint8_t> state(llama_state_seq_get_size_ext(ctx, seq, flags));
        require(!state.empty(), "ring checkpoint state exists");
        require(llama_state_seq_get_data_ext(ctx, state.data(), state.size(), seq, flags) == state.size(), "save ring checkpoint");
        return state;
    };

    schedule reference;
    {
        contexts ctx(model, config, 32, COMMON_SPECULATIVE_TYPE_DRAFT_MTP, 0, 2, 1024, nullptr, nullptr, true,
                nullptr, nullptr, 4, false, window, true);
        prefill(ctx, 0, n_prompt - 1, 0);
        llama_pos pos = n_prompt - 1;
        reference = generate(ctx, 0, pos, 0, 6);
    }

    contexts ctx(model, config, 32, COMMON_SPECULATIVE_TYPE_DRAFT_MTP, 0, 2, 1024, nullptr, nullptr, true,
            nullptr, nullptr, 4, false, window, true);
    prefill(ctx, 0, n_prompt - 1, 0);
    const auto tgt0 = get(ctx.tgt, 0, flags_tgt);
    const auto dft0 = get(ctx.dft, 0, flags_dft);
    std::vector<uint8_t> spec0;
    require(common_speculative_get_state(ctx.spec, 0, spec0), "save MTP host state");

    // sequence 1 takes the ring cells sequence 0 no longer attends to
    for (llama_pos from = 0; from < n_prompt; ) {
        llama_tokens tokens;
        const llama_pos end = std::min<llama_pos>(from + 32, n_prompt);
        for (llama_pos p = from; p < end; ++p) {
            tokens.push_back(token_at(p + 5));
        }
        process(ctx, tokens, from, 1);
        from = end;
    }

    // what the server does on a rollback: load the checkpoint over the live caches
    require(llama_state_seq_set_data_ext(ctx.tgt, tgt0.data(), tgt0.size(), 0, flags_tgt) == tgt0.size(),
            "restore the target checkpoint of sequence 0");
    require(llama_state_seq_set_data_ext(ctx.dft, dft0.data(), dft0.size(), 0, flags_dft) == dft0.size(),
            "restore the draft ring checkpoint of sequence 0 after sequence 1 wrote the ring");
    require(common_speculative_restore_state(ctx.spec, 0, spec0), "restore MTP host state");
    require(llama_memory_seq_pos_max(llama_get_memory(ctx.dft), 1) == n_prompt - 1, "sequence 1 keeps its draft window");

    llama_pos pos = n_prompt - 1;
    const schedule restored = generate(ctx, 0, pos, 0, 6);
    require_schedule(restored, reference, "restored ring drafts like an uninterrupted sequence");
    printf("DRAFT_RING_RESTORE PASS: window %u, prompt %d, checkpoint %zu bytes\n", window, n_prompt - 1, dft0.size());
}

// A failed decode of the drafter with two sequences whose accepted tokens wait for the next draft decode; only sequence 1
// drafts in that round. Both have lost their waiting rows, so both must be reported, once. No sequence may stay marked for
// drafting, also when the decode throws: the next round of another sequence would draft for it, too.
static void run_draft_failure(llama_model * model) {
    const std::string defer_before = common_get_env("LLAMA_SPEC_DEFER_CATCHUP");
    const bool sequential_before = bookkeep_sequential;
    common_set_env("LLAMA_SPEC_DEFER_CATCHUP", "1");
    bookkeep_sequential = true;
    for (const int fail : { 0, 1, 2 }) { // none, the decode returns an error, it throws
        contexts ctx(model, { "draft failure", GGML_TYPE_F16, GGML_TYPE_F16 }, /*batch_size=*/ 64, COMMON_SPECULATIVE_TYPE_DRAFT_MTP,
                /*ubatch_size=*/ 64, /*parallel=*/ 2, /*context_per_seq=*/ 512);
        llama_tokens prompt;
        for (llama_pos pos = 0; pos < 20; ++pos) {
            prompt.push_back(token_at(pos));
        }
        for (llama_seq_id seq = 0; seq < 2; ++seq) {
            common_speculative_begin(ctx.spec, seq, prompt);
            process(ctx, prompt, 0, seq);
        }
        common_params_sampling greedy;
        greedy.temp = 0.0f;
        llama_tokens drafts[2];
        const auto draft = [&](bool first, llama_pos pos) {
            for (llama_seq_id seq = 0; seq < 2; ++seq) {
                drafts[seq].clear();
                auto & dp = common_speculative_get_draft_params(ctx.spec, seq);
                dp = {};
                dp.drafting = seq == 1 || first;
                dp.pos0     = pos;
                dp.id_last  = token_at(pos);
                dp.prompt   = &prompt;
                dp.result   = &drafts[seq];
                dp.sampling = &greedy;
            }
            try {
                common_speculative_draft(ctx.spec);
            } catch (const std::exception &) {
                return false;
            }
            return true;
        };
        // a round of both sequences, nothing accepted: the row of its first token waits in both
        llama_pos pos = 20;
        require(draft(true, pos) && !drafts[0].empty() && !drafts[1].empty(), "both sequences draft");
        common_batch verify(ctx.tgt);
        for (llama_seq_id seq = 0; seq < 2; ++seq) {
            verify.add(token_at(pos), pos, seq, true);
            for (size_t i = 0; i < drafts[seq].size(); ++i) {
                verify.add(drafts[seq][i], pos + 1 + (llama_pos) i, seq, true);
            }
        }
        require(llama_process(ctx.tgt, LLAMA_PROCESS_TYPE_DECODE, verify.get()) == 0, "verify decode");
        require(common_speculative_process(ctx.spec, verify), "verify MTP process");
        pos++;
        for (llama_seq_id seq = 0; seq < 2; ++seq) {
            common_speculative_accept(ctx.spec, seq, 0);
            require(llama_memory_seq_rm(llama_get_memory(ctx.tgt), seq, pos, -1), "target rollback");
            require(llama_memory_seq_rm(llama_get_memory(ctx.dft), seq, pos, -1), "draft rollback");
        }
        require(common_speculative_rows_lost(ctx.spec).empty(), "no rows are lost without a failure");

        llama_test_fail_nth(ctx.dft, fail > 0 ? 1 : 0, fail == 2);
        const bool returned = draft(false, pos);
        require(returned == (fail != 2), "the failure is the one that was asked for");
        require(llama_test_fail_left(ctx.dft) == 0, "the failure was used");
        for (llama_seq_id seq = 0; seq < 2; ++seq) {
            require(!common_speculative_get_draft_params(ctx.spec, seq).drafting, "no sequence stays marked for drafting");
        }
        const std::vector<llama_seq_id> lost = common_speculative_rows_lost(ctx.spec);
        const std::vector<llama_seq_id> want = fail > 0 ? std::vector<llama_seq_id>{ 0, 1 } : std::vector<llama_seq_id>{};
        require(lost == want, "every sequence whose rows were in the failed decode is reported");
        require(common_speculative_rows_lost(ctx.spec).empty(), "lost rows are reported once");
        require(fail > 0 || (drafts[0].empty() && !drafts[1].empty()), "only the sequence that asked gets a draft");
    }
    bookkeep_sequential = sequential_before;
    common_set_env("LLAMA_SPEC_DEFER_CATCHUP", defer_before);
    printf("PASS draft failure: lost rows of all sequences reported, none stays marked for drafting\n");
}

struct prefill_env_restore {
    std::string overlap = common_get_env("GGML_MTP_PREFILL_OVERLAP");
    std::string async = common_get_env("GGML_MTP_PREFILL_ASYNC");
    std::string device = common_get_env("GGML_MTP_PREFILL_DEVICE");
    std::string tight = common_get_env("LLAMA_MTP_RESERVE_TIGHT");
    std::string scratch = common_get_env("LLAMA_MTP_PREFILL_SCRATCH");
    std::string shared = common_get_env("LLAMA_SHARED_COMPUTE");
    std::string kv_only = common_get_env("LLAMA_MTP_UPDATE_KV_ONLY");
    std::string pool_store_only = common_get_env("LLAMA_MTP_POOL_STORE_ONLY");
    std::string eh_batch = common_get_env("LLAMA_MTP_EH_BATCH");

    ~prefill_env_restore() {
        common_set_env("GGML_MTP_PREFILL_OVERLAP", overlap);
        common_set_env("GGML_MTP_PREFILL_ASYNC", async);
        common_set_env("GGML_MTP_PREFILL_DEVICE", device);
        common_set_env("LLAMA_MTP_RESERVE_TIGHT", tight);
        common_set_env("LLAMA_MTP_PREFILL_SCRATCH", scratch);
        common_set_env("LLAMA_SHARED_COMPUTE", shared);
        common_set_env("LLAMA_MTP_UPDATE_KV_ONLY", kv_only);
        common_set_env("LLAMA_MTP_POOL_STORE_ONLY", pool_store_only);
        common_set_env("LLAMA_MTP_EH_BATCH", eh_batch);
    }

    void set(bool use_overlap, bool use_async, bool use_device, bool use_tight = false, bool use_scratch = false) {
        common_set_env("GGML_MTP_PREFILL_OVERLAP", use_overlap ? "1" : "0");
        common_set_env("GGML_MTP_PREFILL_ASYNC", use_async ? "1" : "0");
        common_set_env("GGML_MTP_PREFILL_DEVICE", use_device ? "1" : "0");
        common_set_env("LLAMA_MTP_RESERVE_TIGHT", use_tight ? "1" : "0");
        common_set_env("LLAMA_MTP_PREFILL_SCRATCH", use_scratch ? "1" : "0");
    }
};

struct feedback_env_restore {
    std::string feedback = common_get_env("LLAMA_MTP_DEVICE_FEEDBACK");
    std::string deferred = common_get_env("LLAMA_SPEC_DEFER_CATCHUP");
    std::string chain = common_get_env("LLAMA_MTP_QWEN4EXP_CHAIN");
    std::string compact = common_get_env("LLAMA_MTP_QSA_COMPACT");
    std::string indexer_compact = common_get_env("LLAMA_QSA_POOL_COMPACT");
    std::string sampled = common_get_env("LLAMA_SPEC_CHAIN_SAMPLED");
    std::string pq = common_get_env("LLAMA_SPEC_PQ");
    std::string full_head = common_get_env("LLAMA_MTP_CHAIN_FULL_HEAD");
    std::string test_ids = common_get_env("LLAMA_MTP_CHAIN_TEST_IDS");
    std::string vocab = common_get_env("LLAMA_SPEC_DRAFT_VOCAB");
    std::string compact_head = common_get_env("LLAMA_DRAFT_VOCAB_COMPACT");
    std::string compact_head_type = common_get_env("LLAMA_DRAFT_VOCAB_COMPACT_TYPE");
    std::string draft_temp_mult = common_get_env("LLAMA_SPEC_DRAFT_TEMP_MULT");
    ~feedback_env_restore() {
        common_set_env("LLAMA_MTP_DEVICE_FEEDBACK", feedback);
        common_set_env("LLAMA_SPEC_DEFER_CATCHUP", deferred);
        common_set_env("LLAMA_MTP_QWEN4EXP_CHAIN", chain);
        common_set_env("LLAMA_MTP_QSA_COMPACT", compact);
        common_set_env("LLAMA_QSA_POOL_COMPACT", indexer_compact);
        common_set_env("LLAMA_SPEC_CHAIN_SAMPLED", sampled);
        common_set_env("LLAMA_SPEC_PQ", pq);
        common_set_env("LLAMA_MTP_CHAIN_FULL_HEAD", full_head);
        common_set_env("LLAMA_MTP_CHAIN_TEST_IDS", test_ids);
        common_set_env("LLAMA_SPEC_DRAFT_VOCAB", vocab);
        common_set_env("LLAMA_DRAFT_VOCAB_COMPACT", compact_head);
        common_set_env("LLAMA_DRAFT_VOCAB_COMPACT_TYPE", compact_head_type);
        common_set_env("LLAMA_SPEC_DRAFT_TEMP_MULT", draft_temp_mult);
    }
};

static void run_device_feedback(bool cuda, llm_arch arch = LLM_ARCH_QWEN4EXP) {
    prefill_env_restore prefill_env;
    prefill_env.set(false, false, false);
    feedback_env_restore feedback_env;
    common_set_env("LLAMA_SPEC_DEFER_CATCHUP", "0");
    common_set_env("LLAMA_MTP_QWEN4EXP_CHAIN", "0");
    auto * device = cuda ? ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU) : nullptr;
    require(!cuda || device, "feedback GPU backend is available");
    llama_model_ptr model(make_model(false, {}, arch, device));
    const cache_config config { "device feedback", GGML_TYPE_Q8_0, GGML_TYPE_Q8_0 };
    {
        common_set_env("LLAMA_MTP_DEVICE_FEEDBACK", "0");
        contexts reference(model.get(), config, 8, COMMON_SPECULATIVE_TYPE_DRAFT_MTP, 8, 1, 512);
        require(!llama_mtp_device_feedback_init(reference.dft), "feedback is opt-in");
        common_set_env("LLAMA_MTP_DEVICE_FEEDBACK", "1");
        contexts feedback(model.get(), config, 8, COMMON_SPECULATIVE_TYPE_DRAFT_MTP, 8, 1, 512);
        require(llama_mtp_device_feedback_init(feedback.dft), "backend supports feedback");
        // This direct op comparison covers all vocabulary logits. The separate
        // common-driver checks below retain real backend top-k sampling.
        require(llama_set_sampler(reference.dft, 0, nullptr) && llama_set_sampler(feedback.dft, 0, nullptr),
                "detach backend samplers for full-vocabulary feedback comparison");
        const size_t width = llama_model_n_embd_nextn(model.get());
        std::vector<float> hidden(width), poison(width, 1000.0f), saved_hidden;
        for (size_t j = 0; j < width; ++j) {
            hidden[j] = float((int) (j % 17) - 8) / 17.0f;
        }
        llama_token token = 0;
        llama_pos pos = 0;
        int32_t n_seq_id = 1;
        llama_seq_id seq = 0;
        llama_seq_id * seq_id = &seq;
        int8_t output = 1;
        llama_batch batch = { 1, &token, hidden.data(), &pos, &n_seq_id, &seq_id, &output };
        require(llama_mtp_device_feedback_decode(feedback.dft, batch, true) == -4, "feedback rejects an unseeded previous row");
        std::vector<uint8_t> reference_state, feedback_state;
        for (int round = 0; round < 3; ++round) {
            if (round == 2) {
                require(llama_state_seq_set_data_ext(reference.dft, reference_state.data(), reference_state.size(), 0,
                            LLAMA_STATE_SEQ_FLAGS_KEEP_LAYOUT) == reference_state.size(), "restore reference helper state");
                require(llama_state_seq_set_data_ext(feedback.dft, feedback_state.data(), feedback_state.size(), 0,
                            LLAMA_STATE_SEQ_FLAGS_KEEP_LAYOUT) == feedback_state.size(), "restore feedback helper state");
                hidden = saved_hidden;
            }
            for (int step = 0; step < 4; ++step) {
                pos = (round == 0 ? 0 : 4) + step;
                token = token_at(pos);
                batch.embd = hidden.data();
                require(llama_decode(reference.dft, batch) == 0, "reference helper step");
                const float * expected = llama_get_logits_ith(reference.dft, 0);
                batch.embd = step == 0 ? hidden.data() : poison.data();
                require(llama_mtp_device_feedback_decode(feedback.dft, batch, step > 0) == 0, "feedback helper step");
                const float * actual = llama_get_logits_ith(feedback.dft, 0);
                require(std::memcmp(expected, actual, n_vocab * sizeof(float)) == 0, "feedback logits are bit-identical with poisoned host continuation rows");
                const float * next = llama_get_embeddings_nextn_ith(reference.dft, 0);
                std::copy(next, next + width, hidden.begin());
                pos += 2;
                require(llama_mtp_device_feedback_decode(feedback.dft, batch, true) == -4, "feedback rejects a nonconsecutive position");
            }
            if (round == 0) {
                reference_state = save(reference.dft, 0);
                feedback_state = save(feedback.dft, 0);
                saved_hidden = hidden;
            }
        }
    }
    common_set_env("LLAMA_MTP_DEVICE_FEEDBACK", "0");
    contexts reference(model.get(), config, 16, COMMON_SPECULATIVE_TYPE_DRAFT_MTP_ADAPTIVE, 16, 1, 512);
    common_set_env("LLAMA_MTP_DEVICE_FEEDBACK", "1");
    contexts feedback(model.get(), config, 16, COMMON_SPECULATIVE_TYPE_DRAFT_MTP_ADAPTIVE, 16, 1, 512);
    prefill(reference, 0, 8, 0);
    prefill(feedback, 0, 8, 0);
    llama_pos reference_pos = 8, feedback_pos = 8;
    const schedule initial = generate(reference, 0, reference_pos, 0, 3);
    require_schedule(generate(feedback, 0, feedback_pos, 0, 3), initial, "feedback preserves sequential proposal tokens");
    const snapshot cached = save(feedback, 0);
    require(cached.spec == save(reference, 0).spec, "feedback preserves the accepted-target hidden sidecar");
    const schedule expected = generate(reference, 0, reference_pos, 3, 3);
    contexts resumed(model.get(), config, 16, COMMON_SPECULATIVE_TYPE_DRAFT_MTP_ADAPTIVE, 16, 1, 512);
    restore(resumed, cached, 0);
    require_schedule(generate(resumed, 0, feedback_pos, 3, 3), expected, "feedback resumes from CPU sidecar without device carry state");
    printf("PASS %s %s sequential feedback: bit-identical logits, poisoned host continuation, repeated rounds, state restore, target sidecar, position guards\n",
            arch == LLM_ARCH_QWEN4EXP ? "Qwen4exp" : llm_arch_name(arch), cuda ? "GPU" : "CPU");
}

// The MTP block of a model with experts: a catch-up pass (no output row) stores the keys and values the whole
// block stores, and a draft step behind both reads the same logits
static void run_moe_rounds(bool cuda) {
    auto * device = cuda ? ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU) : nullptr;
    require(!cuda || device, "GPU backend is available");
    llama_model_ptr model(make_model(false, {}, LLM_ARCH_QWEN35MOE, device));
    require(llama_model_mtp_rounds(model.get()), "on by default for a model with its own MTP block");
    {   // the parts in files of their own: a trunk without the block, a block without the trunk
        auto & layers = model->layers;
        const size_t il = model->hparams.n_layer();
        std::swap(layers[il].nextn.eh_proj, layers[0].nextn.eh_proj);
        require(!llama_model_mtp_rounds(model.get()), "off without the block");
        std::swap(layers[il].nextn.eh_proj, layers[0].nextn.eh_proj);
        ggml_tensor * norm = nullptr;
        std::swap(layers[0].attn_norm, norm);
        require(!llama_model_mtp_rounds(model.get()), "off without the trunk");
        std::swap(layers[0].attn_norm, norm);
        require(llama_model_mtp_rounds(model.get()), "on again");
    }
    const cache_config config { "moe rounds", GGML_TYPE_Q8_0, GGML_TYPE_Q8_0 };
    // counts the expert parts of the block that really run
    const auto count = [](ggml_tensor * t, bool ask, void * user) {
        if (ask && std::strncmp(t->name, "mtp_ffn_out", 11) == 0) {
            ++*static_cast<int *>(user);
        }
        return !ask;
    };
    int n_whole = 0, n_store = 0;
    contexts whole(model.get(), config, 16, COMMON_SPECULATIVE_TYPE_DRAFT_MTP, 16, 1, 512, nullptr, nullptr, true, count, &n_whole);
    contexts store(model.get(), config, 16, COMMON_SPECULATIVE_TYPE_DRAFT_MTP, 16, 1, 512, nullptr, nullptr, true, count, &n_store);
    const size_t width = llama_model_n_embd_nextn(model.get());
    std::vector<float> hidden(8*width);
    for (size_t j = 0; j < hidden.size(); ++j) {
        hidden[j] = float((int) (j*7 % 31) - 15) / 31.0f;
    }
    llama_token token[8]; llama_pos pos[8]; int32_t n_seq_id[8]; llama_seq_id seq = 0; llama_seq_id * seq_id[8]; int8_t output[8];
    for (int round = 0, at = 0; round < 3; ++round) {
        const int n = round == 0 ? 8 : round == 1 ? 3 : 1;
        for (int i = 0; i < n; ++i) {
            token[i] = token_at(at + i); pos[i] = at + i; n_seq_id[i] = 1; seq_id[i] = &seq; output[i] = 0;
        }
        llama_batch batch = { n, token, hidden.data(), pos, n_seq_id, seq_id, output };
        require(llama_decode(store.dft, batch) == 0, "catch-up pass");
        output[n - 1] = 1; // one output row = the whole block
        require(llama_decode(whole.dft, batch) == 0, "whole block");
        at += n;
        require(save(whole.dft, 0) == save(store.dft, 0), "a catch-up pass leaves the drafter's cache of the whole block");
    }
    require(n_whole == 3 && n_store == 0, "a catch-up pass leaves the experts out, the whole block does not");
    pos[0] = 12; token[0] = token_at(12); output[0] = 1;
    llama_batch batch = { 1, token, hidden.data(), pos, n_seq_id, seq_id, output };
    require(llama_decode(whole.dft, batch) == 0 && llama_decode(store.dft, batch) == 0, "draft step");
    require(std::memcmp(llama_get_logits_ith(whole.dft, 0), llama_get_logits_ith(store.dft, 0), n_vocab*sizeof(float)) == 0, "same logits behind both");
    printf("PASS qwen35moe %s catch-up: the cache of the whole block after 8, 3 and 1 rows, same logits behind it\n", cuda ? "GPU" : "CPU");
}

// LLAMA_GEMMA4_DEVICE_FEEDBACK=1: the Gemma 4 assistant keeps its own hidden row on the card between the draft steps of a
// round (all steps at one position). Compared against the ordinary host route on a second assistant context over the
// same target: bit-identical logits with the host continuation rows poisoned, across rounds with partial accepts, a
// target rollback and a plain decode in between; the fall-back cases must refuse (-4) or not engage.
static void run_gemma4_device_feedback(bool cuda) {
    struct env_guard {
        std::string fb = common_get_env("LLAMA_GEMMA4_DEVICE_FEEDBACK");
        std::string cpu = common_get_env("LLAMA_GEMMA4_DEVICE_FEEDBACK_CPU");
        ~env_guard() {
            common_set_env("LLAMA_GEMMA4_DEVICE_FEEDBACK", fb);
            common_set_env("LLAMA_GEMMA4_DEVICE_FEEDBACK_CPU", cpu);
        }
    } guard;
    auto * device = cuda ? ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU) : nullptr;
    require(!cuda || device, "gemma feedback GPU backend is available");
    require(!cuda || std::strncmp(ggml_backend_dev_name(device), "CUDA", 4) == 0, "gemma feedback test device is CUDA");
    model_geometry g;
    g.layers = 2;
    g.head_dim = g.rope_dim = 128;
    llama_model_ptr target_model(make_model(false, g, LLM_ARCH_GEMMA4, device));
    g.embd = 128;
    llama_model_ptr draft_model(make_model(false, g, LLM_ARCH_GEMMA4_ASSISTANT, device));
    auto cp = llama_context_default_params();
    cp.n_ctx = 512;
    cp.n_batch = cp.n_ubatch = 32;
    cp.n_seq_max = 1;
    cp.n_threads = cp.n_threads_batch = 2;
    cp.offload_kqv = target_model->n_devices() > 0;
    // the CPU flash-attention kernel reads an unset base mask on this tiny fixture and returns NaN (logits compare equal
    // as NaN bits), so the fixture runs the plain attention path; the feedback route does not touch attention
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    llama_context_ptr target(llama_init_from_model(target_model.get(), cp));
    require(target != nullptr, "create Gemma target context");
    auto dcp = cp;
    dcp.ctx_other = target.get();
    dcp.ctx_type = LLAMA_CONTEXT_TYPE_MTP;
    // the test-only CPU exception is never set in CUDA mode: there the assistant must really sit on the GPU
    auto make_draft = [&](const char * env, const char * cpu_env) {
        common_set_env("LLAMA_GEMMA4_DEVICE_FEEDBACK", env);
        common_set_env("LLAMA_GEMMA4_DEVICE_FEEDBACK_CPU", cuda ? "0" : cpu_env);
        llama_context_ptr ctx(llama_init_from_model(draft_model.get(), dcp));
        require(ctx != nullptr, "create Gemma assistant context");
        llama_set_embeddings_nextn(ctx.get(), true, /*masked*/ true);
        return ctx;
    };
    llama_context_ptr reference = make_draft("0", "1");
    require(!llama_mtp_device_feedback_init(reference.get()), "gemma feedback is opt-in");
    llama_context_ptr feedback = make_draft("1", "1");
    require(llama_mtp_device_feedback_init(feedback.get()), "Gemma assistant backend supports feedback");
    require(llama_set_sampler(reference.get(), 0, nullptr) && llama_set_sampler(feedback.get(), 0, nullptr),
            "detach backend samplers for full-vocabulary gemma feedback comparison");

    auto decode_target = [&](llama_pos from, llama_pos to) {
        llama_tokens tokens;
        for (llama_pos pos = from; pos < to; ++pos) {
            tokens.push_back(token_at(pos));
        }
        common_batch batch(target.get());
        for (size_t i = 0; i < tokens.size(); ++i) {
            batch.add(tokens[i], from + (llama_pos) i, 0, i + 1 == tokens.size());
        }
        require(llama_process(target.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0, "Gemma target decode");
        // the production driver synchronizes the target when it copies the verify row to the host; the fixture must too,
        // so both assistant contexts read finished KV
        llama_synchronize(target.get());
    };
    decode_target(0, 8);

    const size_t width = llama_model_n_embd_nextn(draft_model.get());
    std::vector<float> hidden(width), poison(width, 1000.0f);
    llama_token token = 0;
    llama_pos pos = 0;
    int32_t n_seq_id = 1;
    llama_seq_id seq = 0;
    llama_seq_id * seq_id = &seq;
    int8_t output = 1;
    llama_batch batch = { 1, &token, hidden.data(), &pos, &n_seq_id, &seq_id, &output };
    require(llama_mtp_device_feedback_decode(feedback.get(), batch, true) == -4, "gemma feedback rejects an unseeded previous row");

    size_t steps_total = 0, differing = 0, rounds_total = 0;
    // one round: n_steps draft steps at position p, step 0 fed from the host, later steps from the card
    auto round = [&](llama_pos p, int n_steps, int seed) {
        ++rounds_total;
        for (size_t j = 0; j < width; ++j) {
            hidden[j] = float((int) ((j + seed) % 17) - 8) / 17.0f;
        }
        for (int step = 0; step < n_steps; ++step) {
            pos = p;
            token = token_at(p + 5 * step + seed);
            batch.embd = hidden.data();
            uint32_t x_ref0 = 0, x_ref1 = 0, x_fb0 = 0, x_fb1 = 0;
            llama_mtp_device_feedback_stats(reference.get(), nullptr, nullptr, &x_ref0);
            require(llama_decode(reference.get(), batch) == 0, "gemma reference helper step");
            llama_mtp_device_feedback_stats(reference.get(), nullptr, nullptr, &x_ref1);
            const std::vector<float> expected(llama_get_logits_ith(reference.get(), 0), llama_get_logits_ith(reference.get(), 0) + n_vocab);
            batch.embd = step == 0 ? hidden.data() : poison.data();
            llama_mtp_device_feedback_stats(feedback.get(), nullptr, nullptr, &x_fb0);
            require(llama_mtp_device_feedback_decode(feedback.get(), batch, step > 0) == 0, "gemma feedback helper step");
            llama_mtp_device_feedback_stats(feedback.get(), nullptr, nullptr, &x_fb1);
            if (step > 0) {
                // the staged row replaces the host download: the reference (ordinary path) extracts the hidden row at every step,
                // a continuation step on the feedback context must not (restoring the extraction fails here)
                require(x_ref1 > x_ref0, "the reference decode extracts the hidden row to the host (the counter can count)");
                require(x_fb1 == x_fb0, "a continuation step does not download the hidden row");
            }
            const float * actual = llama_get_logits_ith(feedback.get(), 0);
            for (uint32_t k = 0; k < n_vocab; ++k) {
                require(std::isfinite(expected[k]) && std::isfinite(actual[k]), "gemma fixture logits are finite");
            }
            require(std::memcmp(expected.data(), actual, n_vocab * sizeof(float)) == 0,
                    "gemma feedback logits are bit-identical with poisoned host continuation rows");
            if (step > 0) {
                // control: the poisoned row fed through the ordinary route must differ, so the comparison can tell
                batch.embd = poison.data();
                require(llama_decode(reference.get(), batch) == 0, "gemma poisoned control step");
                differing += std::memcmp(expected.data(), llama_get_logits_ith(reference.get(), 0), n_vocab * sizeof(float)) != 0;
                // restore the reference's own last output row (the control overwrote it)
                batch.embd = hidden.data();
                require(llama_decode(reference.get(), batch) == 0, "gemma reference helper step (re-run)");
            }
            const float * next = llama_get_embeddings_nextn_ith(reference.get(), 0);
            std::copy(next, next + width, hidden.begin());
            ++steps_total;
            // the position guard: the previous row belongs to this position only
            pos = p + 1;
            batch.embd = poison.data();
            require(llama_mtp_device_feedback_decode(feedback.get(), batch, true) == -4,
                    "gemma feedback refuses a different position");
            pos = p;
        }
    };
    round(8, 4, 0);
    require(differing > 0, "the poisoned control differs from the real continuation");
    round(8, 4, 3);                       // the same position again (everything rejected)
    decode_target(8, 11);                 // partial accept: three tokens accepted
    round(11, 3, 5);
    decode_target(11, 12);
    round(12, 1, 7);                      // a round that stops after one step
    round(12, 5, 11);
    {
        // rollback: the target drops two accepted tokens and re-decodes different ones
        llama_synchronize(target.get());
        require(llama_memory_seq_rm(llama_get_memory(target.get()), 0, 10, -1), "Gemma target rollback");
        llama_tokens tokens = { token_at(40), token_at(41) };
        common_batch rb(target.get());
        for (size_t i = 0; i < tokens.size(); ++i) {
            rb.add(tokens[i], 10 + (llama_pos) i, 0, i + 1 == tokens.size());
        }
        require(llama_process(target.get(), LLAMA_PROCESS_TYPE_DECODE, rb.get()) == 0, "Gemma target re-decode");
        llama_synchronize(target.get());
    }
    round(12, 4, 13);
    {
        // a plain decode in between ends the stage: the next continuation step is refused, a fresh step 0 works again
        for (size_t j = 0; j < width; ++j) { hidden[j] = float((int) (j % 5) - 2) / 5.0f; }
        pos = 12; token = token_at(3); batch.embd = hidden.data();
        require(llama_mtp_device_feedback_decode(feedback.get(), batch, false) == 0, "gemma step 0 before the plain decode");
        require(llama_decode(feedback.get(), batch) == 0, "gemma plain decode on the feedback context");
        require(llama_mtp_device_feedback_decode(feedback.get(), batch, true) == -4, "a plain decode clears the staged row");
        require(llama_mtp_device_feedback_decode(feedback.get(), batch, false) == 0, "gemma step 0 after the plain decode");
    }
    // fall-back cases last: extra assistant contexts on this target are created and dropped only after the comparison
    llama_context_ptr off = make_draft("", "1");
    require(!llama_mtp_device_feedback_init(off.get()), "gemma feedback stays off when the variable is unset");
    llama_context_ptr off2 = make_draft("true", "1");
    require(!llama_mtp_device_feedback_init(off2.get()), "gemma feedback engages only on exactly 1");
    {
        // an evaluation callback makes the scheduler stop at every node: the staged row has no consumer ordering then, so a
        // context with a callback keeps the host path (the same assistant is otherwise eligible: it passes without one)
        require(llama_mtp_device_feedback_init(make_draft("1", "1").get()), "the assistant without a callback is eligible");
        auto cbp = dcp;
        cbp.cb_eval = [](struct ggml_tensor *, bool, void *) { return false; };
        cbp.cb_eval_user_data = nullptr;
        common_set_env("LLAMA_GEMMA4_DEVICE_FEEDBACK", "1");
        common_set_env("LLAMA_GEMMA4_DEVICE_FEEDBACK_CPU", cuda ? "0" : "1");
        llama_context_ptr with_cb(llama_init_from_model(draft_model.get(), cbp));
        require(with_cb != nullptr, "create Gemma assistant context with an evaluation callback");
        llama_set_embeddings_nextn(with_cb.get(), true, true);
        require(!llama_mtp_device_feedback_init(with_cb.get()), "an evaluation callback keeps the host path");
    }
    if (!cuda) {
        llama_context_ptr cpu_drafter = make_draft("1", "0");
        require(!llama_mtp_device_feedback_init(cpu_drafter.get()), "a CPU-side assistant keeps the host path");
    }
    {
        auto cp2 = dcp;
        cp2.n_seq_max = 2;
        cp2.n_ctx = 1024;
        common_set_env("LLAMA_GEMMA4_DEVICE_FEEDBACK", "1");
        common_set_env("LLAMA_GEMMA4_DEVICE_FEEDBACK_CPU", cuda ? "0" : "1");
        auto cpt = cp;
        cpt.n_seq_max = 2;
        cpt.n_ctx = 1024;
        llama_context_ptr target2(llama_init_from_model(target_model.get(), cpt));
        require(target2 != nullptr, "create two-slot Gemma target context");
        cp2.ctx_other = target2.get();
        llama_context_ptr multi(llama_init_from_model(draft_model.get(), cp2));
        require(multi != nullptr, "create two-slot Gemma assistant context");
        llama_set_embeddings_nextn(multi.get(), true, true);
        require(!llama_mtp_device_feedback_init(multi.get()), "two users keep the host path");
        cp2.n_seq_max = 1; // one-slot assistant on the same two-slot target: only the target-side check can refuse it
        cp2.n_ctx     = 512;
        llama_context_ptr single(llama_init_from_model(draft_model.get(), cp2));
        if (single) { // creating it may already be refused
            llama_set_embeddings_nextn(single.get(), true, true);
            require(!llama_mtp_device_feedback_init(single.get()), "a two-slot target keeps the host path");
        } else {
            printf("NOTE: a one-slot assistant on a two-slot target cannot be created\n");
        }
    }
    {
        uint32_t n_continue = 0, n_small = 0;
        llama_mtp_device_feedback_stats(feedback.get(), &n_continue, &n_small, nullptr);
        require(n_continue == steps_total - rounds_total, "every continuation step (all steps but step 0 of each round) ran from the staged row");
        // CUDA mode: step 0 must have used the stream-ordered small upload, not the synchronous fallback
        require(!cuda || n_small > 0, "the stream-ordered small upload ran at step 0 (needs GGML_SCHED_UPLOAD_KERNEL unset or 1)");
    }
    if (cuda) {
        // a post-projection weight overridden onto the CPU must keep the host path (the scheduler would run it there)
        // pinned host memory names the GPU as its device, but the projection still runs on the CPU
        for (ggml_backend_buffer_type_t cpu_buft : { ggml_backend_dev_buffer_type(ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU)),
                                                     ggml_backend_dev_host_buffer_type(device) }) {
        require(cpu_buft != nullptr, "host buffer type is available");
        for (const char * name : { "nextn\\.post_projection", "nextn\\.pre_projection" }) {
        const llama_model_tensor_buft_override overrides[] = { { name, cpu_buft }, { nullptr, nullptr } };
        model_geometry g2;
        g2.layers = 2;
        g2.head_dim = g2.rope_dim = 128;
        g2.embd = 128;
        llama_model_ptr cpu_proj_model(make_model(false, g2, LLM_ARCH_GEMMA4_ASSISTANT, device, overrides));
        common_set_env("LLAMA_GEMMA4_DEVICE_FEEDBACK", "1");
        common_set_env("LLAMA_GEMMA4_DEVICE_FEEDBACK_CPU", "0");
        llama_context_ptr cpu_proj(llama_init_from_model(cpu_proj_model.get(), dcp));
        require(cpu_proj != nullptr, "create assistant context with a CPU post-projection");
        llama_set_embeddings_nextn(cpu_proj.get(), true, true);
        require(!llama_mtp_device_feedback_init(cpu_proj.get()), "a CPU-overridden projection keeps the host path");
        }
        }
    }
    printf("PASS Gemma4 assistant %s device feedback: %zu draft steps bit-identical (poisoned host rows, %zu control steps differ), "
           "partial accepts, rollback, short rounds, off/opt-in/CPU/two-user fall-backs, stage cleared by a plain decode\n",
           cuda ? "GPU" : "CPU", steps_total, differing);
}

// The same switch through the real draft driver (common_speculative, same-position drafting): one run with the variable
// off, one with it on, over the same prompt and the same accept schedule (full accepts, a one-token partial accept and a
// target/draft rollback every seventh round). The proposals must be identical.
static void run_gemma4_driver_feedback() {
    struct env_guard {
        std::string fb = common_get_env("LLAMA_GEMMA4_DEVICE_FEEDBACK");
        std::string cpu = common_get_env("LLAMA_GEMMA4_DEVICE_FEEDBACK_CPU");
        ~env_guard() {
            common_set_env("LLAMA_GEMMA4_DEVICE_FEEDBACK", fb);
            common_set_env("LLAMA_GEMMA4_DEVICE_FEEDBACK_CPU", cpu);
            force_no_flash_attn = false;
        }
    } guard;
    force_no_flash_attn = true;
    model_geometry g;
    g.layers = 2;
    g.head_dim = g.rope_dim = 128;
    llama_model_ptr target_model(make_model(false, g, LLM_ARCH_GEMMA4));
    g.embd = 128;
    llama_model_ptr draft_model(make_model(false, g, LLM_ARCH_GEMMA4_ASSISTANT));
    const cache_config config { "gemma feedback driver", GGML_TYPE_F16, GGML_TYPE_F16 };
    schedule expected, actual;
    const size_t engaged0 = gemma_fb_engaged, ready0 = gemma_fb_ready;
    for (int arm = 0; arm < 2; ++arm) {
        common_set_env("LLAMA_GEMMA4_DEVICE_FEEDBACK", arm ? "1" : "0");
        common_set_env("LLAMA_GEMMA4_DEVICE_FEEDBACK_CPU", "1");
        contexts ctx(target_model.get(), config, 32, COMMON_SPECULATIVE_TYPE_DRAFT_MTP, 32, 1, 512, draft_model.get(),
                nullptr, true, nullptr, nullptr, 5);
        require(gemma_fb_ready == ready0 + (arm ? 1 : 0), arm ? "the on arm logs one READY line at init" : "the off arm is never ready");
        require(gemma_fb_engaged == engaged0, "no ENGAGED line before a continuation step has run");
        prefill(ctx, 0, 8, 0);
        llama_pos pos = 8;
        (arm ? actual : expected) = generate(ctx, 0, pos, 0, 15);
        require(gemma_fb_engaged == engaged0 + (arm ? 1 : 0),
                arm ? "the on arm logs ENGAGED once, after generation ran continuation steps" : "the off arm never engages");
        uint32_t n_continue = 0;
        llama_mtp_device_feedback_stats(ctx.dft, &n_continue, nullptr, nullptr);
        require(arm ? n_continue > 0 : n_continue == 0, "continuation steps from the staged row ran only in the on arm");
    }
    size_t steps = 0;
    for (size_t w : expected.widths) { steps += w; }
    require(steps > expected.widths.size(), "the rounds draft more than one token, so feedback steps run");
    require_schedule(actual, expected, "device feedback proposes the same draft tokens through the driver");
    std::set<llama_token> distinct;
    for (const auto & round : expected.tokens) { distinct.insert(round.begin(), round.end()); }
    require(distinct.size() >= 3, "the draft tokens vary, so an identical schedule is not a constant");
    printf("PASS Gemma4 assistant CPU driver feedback: %zu rounds, %zu draft tokens identical with the switch on and off "
           "(partial accepts + rollback), one READY line at init, one ENGAGED line after the first continuation step\n", expected.widths.size(), steps);
}

// [RTPORT] LLAMA_MTP_PIPELINE: a guess step queued before its token is known must give the same logits as the
// ordinary feedback step, across repeated rounds, a released (cancelled) step, a rollback, and the common driver.
static void run_mtp_pipe() {
    prefill_env_restore prefill_env;
    prefill_env.set(false, false, false);
    feedback_env_restore feedback_env;
    const std::string pipe_env = common_get_env("LLAMA_MTP_PIPELINE");
    common_set_env("LLAMA_SPEC_DEFER_CATCHUP", "0");
    common_set_env("LLAMA_MTP_QWEN4EXP_CHAIN", "0");
    common_set_env("LLAMA_MTP_DEVICE_FEEDBACK", "1");
    require(common_get_env("GGML_SCHED_UPLOAD_KERNEL") == "1", "pipe gate runs with GGML_SCHED_UPLOAD_KERNEL=1");
    auto * device = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
    require(device, "pipe GPU backend is available");
    llama_model_ptr model(make_model(false, {}, LLM_ARCH_QWEN4EXP, device));
    const cache_config config { "pipe", GGML_TYPE_Q8_0, GGML_TYPE_Q8_0 };
    {
        common_set_env("LLAMA_MTP_PIPELINE", "0");
        contexts reference(model.get(), config, 8, COMMON_SPECULATIVE_TYPE_DRAFT_MTP, 8, 1, 512);
        require(!llama_mtp_pipe_init(reference.dft), "pipeline is opt-in");
        common_set_env("LLAMA_MTP_PIPELINE", "1");
        contexts pipe(model.get(), config, 8, COMMON_SPECULATIVE_TYPE_DRAFT_MTP, 8, 1, 512);
        require(llama_mtp_pipe_init(pipe.dft), "Qwen4exp CUDA helper supports the pipeline");
        require(llama_set_sampler(reference.dft, 0, nullptr) && llama_set_sampler(pipe.dft, 0, nullptr),
                "detach backend samplers for full-vocabulary pipe comparison");
        const size_t width = llama_model_n_embd_nextn(model.get());
        std::vector<float> hidden(width), poison(width, 1000.0f);
        for (size_t j = 0; j < width; ++j) {
            hidden[j] = float((int) (j % 13) - 6) / 13.0f;
        }
        llama_token token = 0;
        llama_pos pos = 0;
        int32_t n_seq_id = 1;
        llama_seq_id seq = 0;
        llama_seq_id * seq_id = &seq;
        int8_t output = 1;
        llama_batch batch = { 1, &token, hidden.data(), &pos, &n_seq_id, &seq_id, &output };
        int where_round = 0, where_step = 0;
        auto compare = [&](const char * what) {
            const float * expected = llama_get_logits_ith(reference.dft, 0);
            const float * actual = llama_get_logits_ith(pipe.dft, 0);
            require(expected && actual, what);
            if (std::memcmp(expected, actual, n_vocab * sizeof(float)) != 0) {
                float worst = 0.0f;
                for (int v = 0; v < (int) n_vocab; ++v) {
                    worst = std::max(worst, std::fabs(expected[v] - actual[v]));
                }
                fprintf(stderr, "pipe mismatch round %d step %d: max |diff| %g (expected[0] %g actual[0] %g)\n",
                        where_round, where_step, worst, expected[0], actual[0]);
                require(false, what);
            }
        };
        llama_pos pos0 = 0;
        for (int round = 0; round < 3; ++round) {
            // step 0: token known up front
            pos = pos0;
            token = token_at(pos);
            batch.embd = hidden.data();
            require(llama_decode(reference.dft, batch) == 0, "reference step 0");
            require(llama_mtp_pipe_decode(pipe.dft, batch, false, false) == 0, "pipe step 0");
            where_round = round;
            where_step = -1;
            compare("pipe step 0 logits are bit-identical (nothing queued behind it)");
            for (int step = 1; step < 4; ++step) {
                where_step = step - 1;
                // queue step `step` before its token exists; read step - 1 while it waits
                pos = pos0 + step;
                token = 0;
                batch.embd = poison.data();
                require(llama_mtp_pipe_decode(pipe.dft, batch, true, true) == 0, "pipe queues the next step ahead");
                require(llama_mtp_pipe_decode(pipe.dft, batch, true, true) == -4, "pipe refuses a second queued step");
                compare("pipe logits are bit-identical while the next step waits on the card");
                require(llama_mtp_pipe_step_ok(pipe.dft), "queued step did not time out");
                const float * next = llama_get_embeddings_nextn_ith(reference.dft, 0);
                std::copy(next, next + width, hidden.begin());
                token = token_at(pos);
                batch.embd = hidden.data();
                require(llama_decode(reference.dft, batch) == 0, "reference step");
                require(llama_mtp_pipe_supply(pipe.dft, token_at(pos)), "pipe supplies the drawn token");
            }
            compare("pipe last-step logits are bit-identical");
            require(llama_mtp_pipe_step_ok(pipe.dft), "last step did not time out");
            // queue one more step and release it unused, then roll both back past it
            pos = pos0 + 4;
            token = 0;
            batch.embd = poison.data();
            require(llama_mtp_pipe_decode(pipe.dft, batch, true, true) == 0, "pipe queues a step it will release");
            llama_mtp_pipe_cancel(pipe.dft);
            // a released step still runs (token 0, previous hidden row) and writes its K/V row; the reference writes
            // the same row so both roll back the same cells
            {
                const float * next = llama_get_embeddings_nextn_ith(reference.dft, 0);
                std::copy(next, next + width, hidden.begin());
                batch.embd = hidden.data();
                require(llama_decode(reference.dft, batch) == 0, "reference released step");
                compare("released step logits are bit-identical");
            }
            const llama_pos keep = pos0 + 2 + round; // accepted prefix differs per round
            require(llama_memory_seq_rm(llama_get_memory(reference.dft), 0, keep, -1), "reference rollback");
            require(llama_memory_seq_rm(llama_get_memory(pipe.dft), 0, keep, -1), "pipe rollback");
            pos0 = keep;
            const float * next = llama_get_embeddings_nextn_ith(reference.dft, 0);
            std::copy(next, next + width, hidden.begin());
        }
        uint64_t n_steps = 0, n_deferred = 0, n_cancel = 0;
        require(llama_mtp_pipe_stats(pipe.dft, &n_steps, &n_deferred, &n_cancel) && n_steps == 15 && n_deferred == 12 &&
                n_cancel == 3, "pipe counts its steps");
        // a queued step that never gets its token times out on the card; the context then runs unpipelined
        pos = pos0;
        token = token_at(pos);
        batch.embd = hidden.data();
        require(llama_mtp_pipe_decode(pipe.dft, batch, false, false) == 0, "pipe step before the timeout");
        pos = pos0 + 1;
        token = 0;
        require(llama_mtp_pipe_decode(pipe.dft, batch, true, true) == 0, "pipe queues a step that will time out");
        std::this_thread::sleep_for(std::chrono::milliseconds(400));
        require(llama_mtp_pipe_supply(pipe.dft, token_at(pos)), "late token");
        require(!llama_mtp_pipe_step_ok(pipe.dft), "timeout is reported");
        require(llama_mtp_pipe_decode(pipe.dft, batch, true, false) == -4, "pipeline stays off after a timeout");
        require(llama_mtp_pipe_step_ok(pipe.dft), "after a timeout the steps run unpipelined");
    }
    // common driver: same proposal schedule with and without the pipeline, greedy and sampled (exact p/q) drafting
    for (const bool sampled : { false, true }) {
        common_set_env("LLAMA_MTP_PIPELINE", "0");
        contexts reference(model.get(), config, 16, COMMON_SPECULATIVE_TYPE_DRAFT_MTP_ADAPTIVE, 16, 1, 512);
        common_set_env("LLAMA_MTP_PIPELINE", "1");
        contexts pipe(model.get(), config, 16, COMMON_SPECULATIVE_TYPE_DRAFT_MTP_ADAPTIVE, 16, 1, 512);
        require(llama_mtp_pipe_init(pipe.dft), "driver context has the pipeline");
        prefill(reference, 0, 8, 0);
        prefill(pipe, 0, 8, 0);
        llama_pos reference_pos = 8, pipe_pos = 8;
        const schedule expected = generate(reference, 0, reference_pos, 0, 12, sampled, false);
        require_schedule(generate(pipe, 0, pipe_pos, 0, 12, sampled, false), expected,
                sampled ? "pipe preserves sampled p/q proposals" : "pipe preserves greedy proposals");
        uint64_t n_steps = 0, n_deferred = 0, n_cancel = 0;
        require(llama_mtp_pipe_stats(pipe.dft, &n_steps, &n_deferred, &n_cancel) && n_deferred > 0 && n_cancel == 0,
                "driver queued steps ahead and released none");
        printf("pipe driver %s: %llu steps, %llu queued ahead\n", sampled ? "sampled" : "greedy",
                (unsigned long long) n_steps, (unsigned long long) n_deferred);
    }
    common_set_env("LLAMA_MTP_PIPELINE", pipe_env);
    printf("PASS Qwen4exp GPU pipelined guess steps: bit-identical logits with the next step queued, released step, rollback, timeout fallback, driver schedules\n");
}

// fork: exercise production pooling, attention and serialization without an evaluation callback that changes CUDA fusion.
static void run_qwen4exp_indexer_layout(bool cuda) {
    const char * host_env = std::getenv("LLAMA_QSA_RAW_HOST");
    const bool host_requested = !host_env || std::atoi(host_env) != 0;
    prefill_env_restore prefill_env;
    prefill_env.set(false, false, false);
    feedback_env_restore feedback_env;
    common_set_env("LLAMA_MTP_QSA_COMPACT", "0");
    common_set_env("LLAMA_MTP_QWEN4EXP_CHAIN", "0");
    auto * device = cuda ? ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU) : nullptr;
    require(!cuda || device, "indexer layout GPU backend is available");
    model_geometry geometry;
    geometry.indexer_head_dim = 128;
    geometry.fold_ssm_a = true;
    geometry.rope_dim = 64;
    geometry.rope_sections = {11, 11, 10, 0};
    geometry.kpool = 4;
    geometry.indexer_top_k = 8;
    llama_model_ptr model(make_model(false, geometry, LLM_ARCH_QWEN4EXP, device));
    auto make_context = [&](bool compact, uint32_t parallel, llama_model * source = nullptr) {
        require(model->hparams.n_embd_head_k_full == 256 && model->hparams.n_embd_head_v_full == 256 &&
                model->hparams.indexer_head_size == 128, "indexer fixture separates main and indexer head widths");
        common_set_env("LLAMA_QSA_POOL_COMPACT", compact ? "1" : "0");
        auto cp = llama_context_default_params();
        cp.n_ctx = 4096*parallel;
        cp.n_batch = cp.n_ubatch = 512;
        cp.n_seq_max = parallel;
        cp.kv_unified = false;
        cp.n_rs_seq = 8;
        cp.n_threads = cp.n_threads_batch = 2;
        cp.offload_kqv = cuda;
        cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        cp.type_k = cp.type_v = GGML_TYPE_F16;
        cp.sj_kvarn_bits_k = cp.sj_kvarn_bits_v = 4;
        cp.sj_kvarn_staging_type = GGML_TYPE_TQ6_0;
        cp.sj_kvarn_sink_type = GGML_TYPE_F16;
        cp.sj_kvarn_sink = 128;
        cp.sj_kvarn_tail = 128;
        cp.sj_kvarn_tail_max = 256;
        llama_context_ptr ctx(llama_init_from_model(source ? source : model.get(), cp));
        require(ctx != nullptr, "create indexer layout target");
        auto * mem = dynamic_cast<llama_memory_hybrid_idx *>(llama_get_memory(ctx.get()));
        require(mem && mem->has_host_raw() == (host_requested && compact),
                "host history follows compact target eligibility");
        if (mem->has_host_raw()) {
            require(ggml_backend_buffer_is_host(mem->get_mem_idx()->get_k_storage(1)->buffer),
                    "original F16 history is allocated on the host");
            require(mem->get_pool_storage(1) &&
                    ggml_backend_buffer_is_host(mem->get_pool_storage(1)->buffer) == !cuda,
                    "scored pools keep their original compute backend");
        }
        return ctx;
    };
    for (uint32_t parallel : { 1u, 2u }) {
        auto full = make_context(false, parallel);
        auto compact = make_context(true, parallel);
        const auto indexer_bytes = [](llama_context * ctx) {
            auto * mem = dynamic_cast<llama_memory_hybrid_idx *>(llama_get_memory(ctx));
            require(mem && mem->get_mem_idx(), "target has an indexer cache");
            auto * pooled = mem->get_pool_storage(1);
            return ggml_nbytes(mem->get_mem_idx()->get_k_storage(1)) + (pooled ? ggml_nbytes(pooled) : 0);
        };
        const size_t full_bytes = indexer_bytes(full.get()), compact_bytes = indexer_bytes(compact.get());
        require(compact_bytes < full_bytes, "compact mode reduces the indexer allocation across single and parallel streams");
        {
            llama_model_ptr probe_model(make_model(true, geometry, LLM_ARCH_QWEN4EXP, device));
            auto probe = make_context(true, parallel, probe_model.get());
            require(llama_get_memory(probe.get())->memory_breakdown() == llama_get_memory(compact.get())->memory_breakdown(),
                    "no-allocation fit probe accounts for all compact pool buffers");
        }
        size_t checked = 0;
        auto decode = [&](llama_context * ctx, llama_seq_id seq, llama_pos from, int count, int salt) {
            common_batch batch(ctx);
            for (int i = 0; i < count; ++i) {
                batch.add(token_at(from + i + salt), from + i, seq, i == count - 1);
            }
            require(llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0, "decode indexer layout target");
            const float * logits = llama_get_logits_ith(ctx, -1);
            require(logits != nullptr, "indexer layout output exists");
            size_t nonfinite = 0;
            for (size_t i = 0; i < n_vocab; ++i) { nonfinite += !std::isfinite(logits[i]); }
            if (nonfinite) {
                fprintf(stderr, "INDEXER_NONFINITE arm=%s streams=%u seq=%d from=%d count=%d output_pos=%d bad_logits=%zu/%u\n",
                        ctx == full.get() ? "full" : "compact", parallel, seq, from, count,
                        from + count - 1, nonfinite, n_vocab);
            }
            return std::vector<float>(logits, logits + n_vocab);
        };
        const auto compare = [&](const std::vector<float> & a, const std::vector<float> & b) {
            for (size_t i = 0; i < a.size(); ++i) {
                require(std::isfinite(a[i]) && std::isfinite(b[i]), "finite indexer layout logits");
                if (std::memcmp(&a[i], &b[i], sizeof(float)) != 0) {
                    fprintf(stderr, "INDEXER_LAYOUT_MISMATCH check=%zu token=%zu full=%.9g compact=%.9g\n", checked, i, a[i], b[i]);
                    require(false, "compact layout preserves target logits exactly");
                }
            }
            ++checked;
        };
        size_t pools_checked = 0;
        const auto compare_pools = [&](llama_context * reference, llama_context * candidate) {
            if (parallel != 1) { return; }
            auto * ref = dynamic_cast<llama_memory_hybrid_idx *>(llama_get_memory(reference));
            auto * got = dynamic_cast<llama_memory_hybrid_idx *>(llama_get_memory(candidate));
            auto * raw = ref->get_mem_idx()->get_k_storage(1);
            auto * pooled = got->get_pool_storage(1);
            require(pooled && pooled->type == GGML_TYPE_F16, "compact pooled keys retain F16 storage");
            const auto & cells = ref->get_mem_idx()->get_cells(0).seq_pos_get(0);
            const size_t row_bytes = ggml_row_size(GGML_TYPE_F16, geometry.indexer_head_dim);
            std::vector<uint8_t> before(ggml_nbytes(raw)), after(cells.size()/geometry.kpool*row_bytes);
            ggml_backend_tensor_get(raw, before.data(), 0, before.size());
            if (!after.empty()) { ggml_backend_tensor_get(pooled, after.data(), 0, after.size()); }
            size_t rank = 0;
            for (const auto & cell : cells) {
                if (++rank % geometry.kpool != 0) { continue; }
                const size_t pool = rank/geometry.kpool - 1;
                require(std::memcmp(before.data() + cell.second*raw->nb[1] + row_bytes,
                            after.data() + pool*row_bytes, row_bytes) == 0,
                        "compact and full pooled keys match byte for byte");
                ++pools_checked;
            }
        };
        auto append = [&](llama_seq_id seq, llama_pos from, int count, int salt = 0) {
            compare(decode(full.get(), seq, from, count, salt), decode(compact.get(), seq, from, count, salt));
            compare_pools(full.get(), compact.get());
        };
        // Ragged chunks cross partial-pool and seal boundaries with many more raw cells than pooled slots.
        llama_pos pos = 0;
        const int widths[] = { 257, 1, 3, 511, 5, 127, 8, 256 };
        for (size_t i = 0; pos < 3073; ++i) {
            const int count = std::min<int>(widths[i % 8], 3073 - pos);
            append(0, pos, count);
            pos += count;
            if (parallel > 1 && i == 2) { append(1, 0, 137, 19); }
        }
        if (parallel > 1) { append(1, 137, 5, 19); }
        for (int suffix : { 1, 3, 7 }) {
            // Shift-skip rollback retains only this ubatch's previous states.
            append(0, pos, suffix + 1);
            pos += suffix + 1;
            for (auto * ctx : { full.get(), compact.get() }) {
                const bool removed = llama_memory_seq_rm(llama_get_memory(ctx), 0, pos - suffix, -1);
                fprintf(stderr, "INDEXER_ROLLBACK arm=%s streams=%u pos=%d suffix=%d removed=%d\n",
                        ctx == full.get() ? "full" : "compact", parallel, pos, suffix, removed);
                require(removed, "rollback partial indexer pool");
            }
            append(0, pos - suffix, suffix, suffix);
        }
        if (parallel > 1) {
            for (auto * ctx : { full.get(), compact.get() }) {
                require(llama_memory_seq_rm(llama_get_memory(ctx), 1, -1, -1), "clear second indexer stream");
                llama_memory_seq_cp(llama_get_memory(ctx), 0, 1, -1, -1);
            }
            append(1, pos, 3, 31);
        }
        append(0, pos, 5, 7);
        std::array<std::vector<uint8_t>, 2> states { save(full.get(), 0), save(compact.get(), 0) };
        const auto expected_full = decode(full.get(), 0, pos + 5, 8, 11);
        const auto expected_compact = decode(compact.get(), 0, pos + 5, 8, 11);
        compare(expected_full, expected_compact);
        auto restored_full = make_context(false, parallel);
        auto restored_compact = make_context(true, parallel);
        size_t mode = 0;
        for (auto * ctx : { restored_full.get(), restored_compact.get() }) {
            const auto & state = states[mode++];
            require(llama_state_seq_set_data_ext(ctx, state.data(), state.size(), 0, LLAMA_STATE_SEQ_FLAGS_KEEP_LAYOUT) == state.size(),
                    "restore indexer layout into a fresh context");
            require(save(ctx, 0) == state, "indexer layout state round trip is byte exact");
        }
        const auto resumed_full = decode(restored_full.get(), 0, pos + 5, 8, 11);
        const auto resumed_compact = decode(restored_compact.get(), 0, pos + 5, 8, 11);
        compare(resumed_full, resumed_compact);
        compare_pools(restored_full.get(), restored_compact.get());
        float restore_error = 0;
        for (size_t i = 0; i < resumed_full.size(); ++i) {
            restore_error = std::max(restore_error, std::abs(expected_full[i] - resumed_full[i]));
        }
        if (parallel > 1) {
            // Borrow 0 into 1, then overwrite donor 0 before receiver decode, as queued slot restores can do.
            // The reference donor stays intact; a deferred copy would read the replacement KV.
            const auto replacement = save(compact.get(), 1);
            for (auto * ctx : { full.get(), compact.get() }) {
                require(llama_memory_seq_rm(llama_get_memory(ctx), 1, -1, -1), "clear borrowed receiver");
                llama_memory_seq_cp(llama_get_memory(ctx), 0, 1, -1, -1);
                const size_t reserves_before = graph_reservations;
                if (ctx == full.get()) {
                    require(ctx->memory_update(false), "legacy copy update runs");
                    llama_synchronize(ctx);
                    require(graph_reservations > reserves_before, "legacy copy update still reserves its graph");
                } else {
                    // LLAMA_MEMCP_NORESERVE=1 (default off): a copy-only update keeps the graph reserve
                    const char * noreserve = std::getenv("LLAMA_MEMCP_NORESERVE");
                    require(llama_memory_update(ctx), "finish borrowed KV copy before donor restore");
                    if (noreserve && noreserve[0] == '1') {
                        require(graph_reservations == reserves_before, "copy completion skips graph reservation");
                    } else {
                        require(graph_reservations > reserves_before, "copy completion reserves its graph by default");
                    }
                }
                const auto copied = save(ctx, 1);
                require(llama_memory_update(ctx), "empty memory update succeeds");
                require(save(ctx, 1) == copied, "empty memory update preserves borrowed KV bytes");
            }
            const auto borrowed_before = save(compact.get(), 1);
            // Compact layout stores 128-dim raw indexer rows vs 256-dim [raw|pooled] in full layout, so
            // verify explicit vs legacy copy byte-equality on a matching full context, plus compact copy round-trip.
            {
                auto explicit_full = make_context(false, parallel);
                const auto full_donor = save(full.get(), 0);
                require(llama_state_seq_set_data_ext(explicit_full.get(), full_donor.data(), full_donor.size(), 0,
                            LLAMA_STATE_SEQ_FLAGS_KEEP_LAYOUT) == full_donor.size(), "seed explicit full donor");
                llama_memory_seq_cp(llama_get_memory(explicit_full.get()), 0, 1, -1, -1);
                require(llama_memory_update(explicit_full.get()), "finish explicit full copy");
                require(save(explicit_full.get(), 1) == save(full.get(), 1), "explicit and legacy copies preserve the same receiver KV bytes");

                auto restored_compact_copy = make_context(true, parallel);
                require(llama_state_seq_set_data_ext(restored_compact_copy.get(), borrowed_before.data(), borrowed_before.size(), 1,
                            LLAMA_STATE_SEQ_FLAGS_KEEP_LAYOUT) == borrowed_before.size(), "restore compact borrowed receiver");
                require(save(restored_compact_copy.get(), 1) == borrowed_before, "compact borrowed receiver round-trip is byte exact");
            }
            require(llama_state_seq_set_data_ext(compact.get(), replacement.data(), replacement.size(), 0,
                        LLAMA_STATE_SEQ_FLAGS_KEEP_LAYOUT) == replacement.size(), "replace donor before borrowed decode");
            require(llama_memory_seq_pos_max(llama_get_memory(compact.get()), 0) !=
                    llama_memory_seq_pos_max(llama_get_memory(full.get()), 0), "donor really changed before receiver decode");
            require(save(compact.get(), 1) == borrowed_before, "donor restore leaves borrowed KV bytes unchanged");
            compare(decode(full.get(), 1, pos + 13, 3, 31), decode(compact.get(), 1, pos + 13, 3, 31));
            printf("PASS borrowed prefix survives donor restore before decode: exact KV bytes and logits\n");
        }
        printf("PASS indexer layout %s streams=%u checks=%zu pools=%zu full_bytes=%zu compact_bytes=%zu baseline_restore_error=%.9g host_raw=%d: ragged prefill, rollback, restore and exact logits\n",
                cuda ? "GPU" : "CPU", parallel, checked, pools_checked, full_bytes, compact_bytes, restore_error,
                host_requested);
    }
}

// [SELFCOMMIT] Verify LLAMA_SELFCOMMIT=1 / GGML_CUDA_SELFCOMMIT=1 / =check: persistent device kpool delta
// uploads (0 B / 68 B), SJ-KVaRN stream-queued seal, sync hold, seq_rm rollback, clear + re-prefill, and compact pool.
static void run_qwen4exp_selfcommit(bool cuda) {
    prefill_env_restore prefill_env;
    prefill_env.set(false, false, false);
    feedback_env_restore feedback_env;
    auto save_env = [](const char * name) -> std::string {
        const char * v = std::getenv(name);
        return v ? std::string(v) : std::string();
    };
    const std::string saved_sc   = save_env("LLAMA_SELFCOMMIT");
    const std::string saved_gsc  = save_env("GGML_CUDA_SELFCOMMIT");
    const std::string saved_cmp  = save_env("LLAMA_QSA_POOL_COMPACT");
    const std::string saved_sq   = save_env("LLAMA_SJ_KVARN_SEAL_QUEUE");
    struct sc_env_guard {
        std::string sc, gsc, cmp, sq;
        ~sc_env_guard() {
            common_set_env("LLAMA_SELFCOMMIT", sc);
            common_set_env("GGML_CUDA_SELFCOMMIT", gsc);
            common_set_env("LLAMA_QSA_POOL_COMPACT", cmp);
            common_set_env("LLAMA_SJ_KVARN_SEAL_QUEUE", sq);
        }
    } env_guard{saved_sc, saved_gsc, saved_cmp, saved_sq};

    common_set_env("LLAMA_MTP_QSA_COMPACT", "0");
    common_set_env("LLAMA_MTP_QWEN4EXP_CHAIN", "0");
    common_set_env("LLAMA_SJ_KVARN_SEAL_QUEUE", "");

    auto * device = cuda ? ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU) : nullptr;
    require(!cuda || device, "selfcommit GPU backend is available");

    model_geometry geometry;
    geometry.indexer_head_dim = 128;
    geometry.fold_ssm_a = true;
    geometry.rope_dim = 64;
    geometry.rope_sections = {11, 11, 10, 0};
    geometry.kpool = 16;
    geometry.indexer_top_k = 64;
    llama_model_ptr model(make_model(false, geometry, LLM_ARCH_QWEN4EXP, device));
    llama_model_ptr probe_model(make_model(true, geometry, LLM_ARCH_QWEN4EXP, device));

    struct sc_case {
        const char * name;
        bool sj_kvarn;
        bool compact;
        uint32_t n_rs_seq;
    };
    const std::vector<sc_case> cases = {
        { "f16_plain_nrs0",   false, false, 0 },
        { "f16_rollback",     false, false, 8 },
        { "sjkvarn4_seal",    true,  false, 8 },
        { "f16_compact",      false, true,  8 },
    };

    auto make_ctx = [&](const sc_case & tc, const char * sc_val, const char * gsc_val, llama_model * mdl = nullptr) {
        common_set_env("LLAMA_SELFCOMMIT", sc_val);
        common_set_env("GGML_CUDA_SELFCOMMIT", gsc_val);
        common_set_env("LLAMA_QSA_POOL_COMPACT", tc.compact ? "1" : "0");
        auto cp = llama_context_default_params();
        cp.n_ctx = 4096;
        cp.n_batch = cp.n_ubatch = 512;
        cp.n_seq_max = 1;
        cp.kv_unified = !tc.sj_kvarn;
        cp.n_rs_seq = tc.n_rs_seq;
        cp.n_threads = cp.n_threads_batch = 2;
        cp.offload_kqv = cuda;
        cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        cp.type_k = cp.type_v = GGML_TYPE_F16;
        if (tc.sj_kvarn) {
            cp.sj_kvarn_bits_k = cp.sj_kvarn_bits_v = 4;
            cp.sj_kvarn_staging_type = GGML_TYPE_TQ6_0;
            cp.sj_kvarn_sink_type = GGML_TYPE_F16;
            cp.sj_kvarn_sink = 128;
            cp.sj_kvarn_tail = 128;
            cp.sj_kvarn_tail_max = 256;
        }
        llama_context_ptr ctx(llama_init_from_model(mdl ? mdl : model.get(), cp));
        require(ctx != nullptr, "create selfcommit target context");
        return ctx;
    };

    auto decode_step = [&](llama_context * ctx, llama_pos from, int count, int salt, bool use_sync_hold) {
        common_batch batch(ctx);
        for (int i = 0; i < count; ++i) {
            batch.add(token_at(from + i + salt), from + i, 0, i == count - 1);
        }
        require(llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0, "selfcommit decode failed");
        if (use_sync_hold) {
            llama_synchronize_hold(ctx, true);
        }
        const float * logits = llama_get_logits_ith(ctx, -1);
        require(logits != nullptr, "selfcommit logits missing");
        std::vector<float> out(logits, logits + n_vocab);
        if (use_sync_hold) {
            llama_synchronize_hold(ctx, false);
        }
        return out;
    };

    auto check_exact = [&](const char * tag, llama_pos pos, const std::vector<float> & ref, const std::vector<float> & got) {
        require(ref.size() == got.size(), "logit size match");
        for (size_t i = 0; i < ref.size(); ++i) {
            require(std::isfinite(ref[i]) && std::isfinite(got[i]), "finite selfcommit logits");
            if (std::memcmp(&ref[i], &got[i], sizeof(float)) != 0) {
                fprintf(stderr, "SELFCOMMIT_MISMATCH case=%s pos=%d tok=%zu ref=%.9g got=%.9g\n",
                        tag, (int) pos, i, ref[i], got[i]);
                require(false, "selfcommit logits must be bit-identical");
            }
        }
    };

    // Verify GGML_CUDA_SELFCOMMIT=1 alias when LLAMA_SELFCOMMIT is unset.
    {
        auto alias_ctx = make_ctx(cases[0], "", "1");
        auto * mem = dynamic_cast<llama_memory_hybrid_idx *>(llama_get_memory(alias_ctx.get()));
        require(mem && mem->has_dev_kpool() == cuda, "GGML_CUDA_SELFCOMMIT=1 alias engages dev_kpool on CUDA");
    }

    for (const auto & tc : cases) {
        auto ctx_off = make_ctx(tc, "0", "0");
        auto ctx_on  = make_ctx(tc, "1", "");
        auto ctx_chk = make_ctx(tc, "check", "");

        auto * mem_off = dynamic_cast<llama_memory_hybrid_idx *>(llama_get_memory(ctx_off.get()));
        auto * mem_on  = dynamic_cast<llama_memory_hybrid_idx *>(llama_get_memory(ctx_on.get()));
        auto * mem_chk = dynamic_cast<llama_memory_hybrid_idx *>(llama_get_memory(ctx_chk.get()));
        require(mem_off && !mem_off->has_dev_kpool(), "selfcommit=0 leaves dev_kpool off");
        require(mem_on  && mem_on->has_dev_kpool()  == cuda, "selfcommit=1 enables dev_kpool on CUDA");
        require(mem_chk && mem_chk->has_dev_kpool() == cuda, "selfcommit=check enables dev_kpool on CUDA");

        // No-alloc fit probe matches memory_breakdown() with dev_kpool enabled.
        {
            auto probe = make_ctx(tc, "1", "", probe_model.get());
            require(llama_get_memory(probe.get())->memory_breakdown() == llama_get_memory(ctx_on.get())->memory_breakdown(),
                    "selfcommit no-alloc fit probe matches memory_breakdown");
        }

        auto run_and_check = [&](llama_pos from, int count, int salt, bool hold_on_t1) {
            const auto r_off = decode_step(ctx_off.get(), from, count, salt, false);
            const auto r_on  = decode_step(ctx_on.get(),  from, count, salt, hold_on_t1);
            const auto r_chk = decode_step(ctx_chk.get(), from, count, salt, false);
            check_exact(tc.name, from + count - 1, r_off, r_on);
            check_exact(tc.name, from + count - 1, r_off, r_chk);
        };

        // 1. Prefill 295 tokens (18 complete kpool=16 pools + 7 tail tokens; triggers SJ-KVaRN seal).
        run_and_check(0, 295, 0, false);

        // 2. 39 plain T=1 decode steps (pos 295..333): crosses kpool=16 boundaries at 303 and 319 + SJ-KVaRN seal.
        for (llama_pos p = 295; p < 334; ++p) {
            run_and_check(p, 1, 0, true);
        }

        // 3. Rollback across a completed pool boundary when n_rs_seq >= 8 (erases pool [320..335]).
        if (tc.n_rs_seq >= 8) {
            run_and_check(334, 6, 3, false); // pos 334..339, completes pool [320..335]
            for (auto * ctx : { ctx_off.get(), ctx_on.get(), ctx_chk.get() }) {
                require(llama_memory_seq_rm(llama_get_memory(ctx), 0, 335, -1), "selfcommit rollback across pool boundary");
            }
            for (llama_pos p = 335; p < 355; ++p) {
                run_and_check(p, 1, 17, true);
            }
        }

        // 4. Full memory clear + re-prefill + 20 T=1 steps.
        for (auto * ctx : { ctx_off.get(), ctx_on.get(), ctx_chk.get() }) {
            llama_memory_clear(llama_get_memory(ctx), true);
        }
        run_and_check(0, 20, 29, false);
        for (llama_pos p = 20; p < 40; ++p) {
            run_and_check(p, 1, 29, true);
        }
    }

    printf("PASS Qwen4exp selfcommit (%s): F16 + SJ-KVaRN 4/4 + compact, 0-ULP bit-exact logits across prefill, T=1 delta uploads, seq_rm rollback, clear+reprefill, sync_hold, and =check GPU readback\n",
            cuda ? "CUDA" : "CPU");
}

static void run_qwen4exp_pool(bool cuda = false, bool store_only = false) {
    require((common_get_env("LLAMA_MTP_POOL_INCREMENTAL") == "1" ||
                (!store_only && common_get_env("LLAMA_MTP_POOL_INCREMENTAL") == "0")) &&
                common_get_env("LLAMA_MTP_POOL_VALIDATE") == "1",
            "pool regression requires explicit LLAMA_MTP_POOL_INCREMENTAL=0/1 and LLAMA_MTP_POOL_VALIDATE=1");
    prefill_env_restore prefill_env;
    prefill_env.set(false, false, false);
    feedback_env_restore feedback_env;
    // fork: set these before any model/context graph is made; both gates are cached per process.
    common_set_env("LLAMA_MTP_UPDATE_KV_ONLY", "1");
    common_set_env("LLAMA_MTP_POOL_STORE_ONLY", store_only ? "1" : "0");
    common_set_env("LLAMA_MTP_EH_BATCH", "0");
    common_set_env("LLAMA_MTP_DEVICE_FEEDBACK", "0");
    common_set_env("LLAMA_MTP_QWEN4EXP_CHAIN", "0");
    common_set_env("LLAMA_MTP_QSA_COMPACT", "0");
    auto * device = cuda ? ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU) : nullptr;
    require(!cuda || device, "pool GPU backend is available");
    model_geometry geometry;
    geometry.kpool = 4;
    geometry.indexer_top_k = 8;
    llama_model_ptr model(make_model(false, geometry, LLM_ARCH_QWEN4EXP, device));
    auto make_context = [&](uint32_t batch_size = 8) {
        auto cp = llama_context_default_params();
        cp.ctx_type = LLAMA_CONTEXT_TYPE_MTP;
        cp.n_ctx = 128;
        cp.n_batch = cp.n_ubatch = batch_size;
        cp.n_seq_max = 2;
        cp.kv_unified = true;
        cp.n_threads = cp.n_threads_batch = 2;
        cp.offload_kqv = cuda;
        cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        cp.type_k = cp.type_v = GGML_TYPE_Q8_0;
        llama_context_ptr ctx(llama_init_from_model(model.get(), cp));
        require(ctx != nullptr, "create pool helper");
        return ctx;
    };
    auto pool_memory = [](llama_context * ctx) {
        auto * mem = dynamic_cast<llama_memory_hybrid_idx *>(llama_get_memory(ctx));
        require(mem && mem->get_mem_idx() && mem->get_kpool() == 4 && mem->get_kpool_by_order(),
                "Qwen4exp helper has pools of four cells in sequence order");
        require(mem->get_mem_idx()->get_n_stream() == 1, "pool helper shares a unified indexer stream");
        return mem;
    };
    const size_t width = llama_model_n_embd_nextn(model.get());
    size_t store_decodes = 0;
    uint64_t digest = UINT64_C(14695981039346656037);
    auto observe = [&](const void * data, size_t size) {
        // fork: all fresh-process modes record the same requested output/cache schedule.
        // Include byte counts so missing rows or cache observations change the digest.
        const uint64_t count = size;
        const auto bytes = [&](const void * source, size_t n) {
            const auto * value = (const uint8_t *) source;
            for (size_t i = 0; i < n; ++i) {
                digest = (digest ^ value[i])*UINT64_C(1099511628211);
            }
        };
        bytes(&count, sizeof(count));
        bytes(data, size);
    };
    auto decode = [&](llama_context * ctx, llama_seq_id seq, llama_pos from, llama_pos to, bool output) {
        common_batch batch(ctx);
        std::vector<float> hidden(size_t(to - from)*width);
        for (llama_pos pos = from; pos < to; ++pos) {
            float * hidden_row = hidden.data() + size_t(pos - from)*width;
            for (size_t j = 0; j < width; ++j) {
                hidden_row[j] = float((int) ((j + pos) % 19) - 9) / 19.0f;
            }
            const int row = batch.add(token_at(pos), pos, seq, output);
            require(batch.set_embd_state(row, { hidden_row, 1, width }), "attach deterministic pool helper input");
        }
        std::vector<uint8_t> merged_input, scalar_input;
        auto * rendered = checked_embedding_batch(batch, hidden, width, &merged_input);
        // This is an input-materialization oracle; the pool test still decodes
        // the original merged batch and retains all existing cache assertions.
        for (llama_pos pos = from; pos < to; ++pos) {
            const auto first = hidden.begin() + size_t(pos - from)*width;
            const std::vector<float> row_hidden(first, first + width);
            common_batch scalar(ctx);
            const int row = scalar.add(token_at(pos), pos, seq, output);
            require(scalar.set_embd_state(row, { row_hidden.data(), 1, width }), "attach scalar pool input oracle");
            checked_embedding_batch(scalar, row_hidden, width, &scalar_input);
        }
        require(scalar_input == merged_input, "scalar and merged pool batches serialize identical logical inputs");
        printf("DRAFTRW_POOL_INPUT seq=%d from=%d to=%d output=%d rows=%d scalar=%016llx merged=%016llx\n",
                seq, from, to, int(output), to - from,
                (unsigned long long) embedding_input_digest(scalar_input),
                (unsigned long long) embedding_input_digest(merged_input));
        // fork: validation compares the new inputs byte-for-byte with the generic fill, including padded rows.
        const size_t before = pool_store_fills;
        require(llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, rendered) == 0, "decode pool helper");
        llama_synchronize(ctx);
        if (!output) {
            require(store_only && pool_store_fills > before, "no-output decode used and validated the specialized pool fill");
            ++store_decodes;
            return std::vector<float>();
        }
        require(pool_store_fills == before, "logits decode keeps the full pool inputs");
        const float * logits = llama_get_logits(ctx);
        require(logits != nullptr, "pool helper returns logits");
        return std::vector<float>(logits, logits + (to - from)*n_vocab);
    };
    auto original = make_context();
    // A logits-producing helper uses the generic full graph under the same static env settings.
    llama_context_ptr reference = store_only ? make_context() : llama_context_ptr();
    auto append = [&](llama_seq_id seq, llama_pos from, llama_pos to, bool want_logits) {
        const bool output = !store_only || want_logits;
        std::vector<float> expected;
        if (reference) {
            expected = decode(reference.get(), seq, from, to, true);
        }
        auto actual = decode(original.get(), seq, from, to, output);
        if (reference) {
            require(save(original.get(), seq) == save(reference.get(), seq),
                    "KV-only pool writes preserve the full-graph helper cache bytes");
            require(!output || (actual.size() == expected.size() &&
                        std::memcmp(actual.data(), expected.data(), actual.size()*sizeof(float)) == 0),
                    "KV-only catch-up preserves subsequent full-graph logits exactly");
        }
        if (want_logits) { observe(actual.data(), actual.size()*sizeof(float)); }
        return actual;
    };
    auto * mem = pool_memory(original.get());
    auto * idx = mem->get_mem_idx();
    append(0, 0, 3, false);
    append(0, 3, 4, true);
    const int32_t reused = llama_perf_context(original.get()).n_reused;
    append(0, 4, 6, false);
    append(0, 6, 8, false);
    require(!store_only || llama_perf_context(original.get()).n_reused > reused,
            "specialized pool graph reuses its allocation across partial/complete boundaries");
    const auto shared = idx->get_cells(0).seq_pos_get(0);
    require(shared.size() == 8, "pool source has two complete pools");
    llama_memory_seq_cp(mem, 0, 1, -1, -1);
    if (reference) { llama_memory_seq_cp(llama_get_memory(reference.get()), 0, 1, -1, -1); }
    require(idx->get_cells(1).seq_pos_get(1) == shared, "sequence copy shares the physical pool representatives");
    append(0, 8, 9, true);
    append(1, 8, 9, false);
    require(llama_memory_seq_rm(mem, 1, -1, -1), "delete copied pool sequence");
    if (reference) { require(llama_memory_seq_rm(llama_get_memory(reference.get()), 1, -1, -1), "delete copied reference sequence"); }
    require(idx->get_cells(1).seq_pos_get(1).empty(), "copied pool sequence is empty");
    append(0, 9, 11, false);
    require(llama_memory_seq_rm(mem, 0, 6, -1), "rollback through a complete and partial pool");
    if (reference) { require(llama_memory_seq_rm(llama_get_memory(reference.get()), 0, 6, -1), "rollback reference pools"); }
    require(idx->get_cells(0).seq_pos_get(0).size() == 6 && llama_memory_seq_pos_max(mem, 0) == 5,
            "pool rollback preserves the prefix");
    append(0, 6, 8, false);
    append(0, 8, 11, false);
    const auto state = save(original.get(), 0);
    observe(state.data(), state.size());
    auto restore_pool = [&](llama_context * ctx, const std::vector<uint8_t> & data, llama_seq_id seq) {
        require(llama_state_seq_set_data_ext(ctx, data.data(), data.size(), seq,
                    LLAMA_STATE_SEQ_FLAGS_KEEP_LAYOUT) == data.size(), "restore pool cache bytes with the saved physical layout");
    };
    auto normalized_state = [&](llama_context * ctx, llama_seq_id seq) {
        auto data = save(ctx, seq);
        if (seq == 0) { return data; }
        // Serialized sequence IDs differ. Normalize through the public state API, never by masking bytes.
        auto normalized = make_context();
        restore_pool(normalized.get(), data, 0);
        return save(normalized.get(), 0);
    };
    auto resumed = make_context();
    auto same_seq = make_context();
    // Both restored trajectories start from the identical saved byte vector and use identical batch widths.
    restore_pool(resumed.get(), state, 1);
    restore_pool(same_seq.get(), state, 0);
    auto * restored = pool_memory(resumed.get());
    require(restored->get_mem_idx()->get_cells(0).seq_pos_get(0).empty(), "pool restore leaves the other sequence empty");
    require(restored->get_mem_idx()->get_cells(1).seq_pos_get(1) == idx->get_cells(0).seq_pos_get(0),
            "pool restore keeps the saved physical layout");
    require(normalized_state(resumed.get(), 1) == state && save(same_seq.get(), 0) == state,
            "same- and different-sequence pool restore round-trip every normalized cache byte exactly");
    llama_context_ptr restored_reference = store_only ? make_context() : llama_context_ptr();
    if (restored_reference) { restore_pool(restored_reference.get(), state, 0); }
    size_t restore_rows = 0, restore_exact_rows = 0, restore_top1_equal = 0, restored_store_calls = 0;
    double restore_kld_sum = 0.0, restore_kld_max = 0.0, restore_max_error = 0.0;
    llama_pos from = 11;
    for (llama_pos to : { 12, 15, 16, 20, 21, 24 }) {
        const bool want_logits = to != 16 && to != 21;
        const bool output = !store_only || want_logits;
        const auto expected = append(0, from, to, want_logits);
        const auto actual = decode(resumed.get(), 1, from, to, output);
        const auto same_actual = decode(same_seq.get(), 0, from, to, output);
        require(actual.size() == same_actual.size() && (actual.empty() ||
                    std::memcmp(actual.data(), same_actual.data(), actual.size()*sizeof(float)) == 0),
                "same- and different-sequence restored pool continuation logits are bit-identical");
        const auto normalized = normalized_state(resumed.get(), 1);
        require(normalized == save(same_seq.get(), 0),
                "same-state restored trajectories preserve every normalized cache byte after continuation");
        observe(normalized.data(), normalized.size());
        // Keep the causal boundary strict: historical re-pooling may round differently after restore,
        // but neither serialized physical membership nor any raw indexer key may change.
        auto * restored_idx = pool_memory(same_seq.get())->get_mem_idx();
        const auto & physical = idx->get_cells(0).seq_pos_get(0);
        require(physical == restored_idx->get_cells(0).seq_pos_get(0),
                "restored and unrestored pool continuation keeps the saved physical cells");
        auto * keys = idx->get_k_storage(model->hparams.n_layer());
        auto * restored_keys = restored_idx->get_k_storage(model->hparams.n_layer());
        require(keys->type == restored_keys->type && keys->nb[1] == restored_keys->nb[1],
                "restored indexer key geometry");
        const size_t raw_bytes = ggml_row_size(keys->type, model->hparams.indexer_head_size);
        require(keys->ne[0] == 2*model->hparams.indexer_head_size && restored_keys->ne[0] == keys->ne[0] &&
                    raw_bytes > 0 && 2*raw_bytes == keys->nb[1], "packed raw and pooled indexer key rows");
        std::vector<uint8_t> before_row(2*raw_bytes), after_row(2*raw_bytes);
        size_t changed_pooled_rows = 0;
        for (const auto & pc : physical) {
            ggml_backend_tensor_get(keys, before_row.data(), pc.second*keys->nb[1], before_row.size());
            ggml_backend_tensor_get(restored_keys, after_row.data(), pc.second*restored_keys->nb[1], after_row.size());
            require(std::memcmp(before_row.data(), after_row.data(), raw_bytes) == 0,
                    "restored continuation preserves every raw indexer key exactly");
            changed_pooled_rows += std::memcmp(before_row.data() + raw_bytes, after_row.data() + raw_bytes, raw_bytes) != 0;
        }
        printf("DRAFTRW_POOL_RESTORE_CACHE to=%d cells=%zu raw_equal=1 pooled_changed=%zu\n",
                to, physical.size(), changed_pooled_rows);
        if (!output) { restored_store_calls += 2; }
        if (restored_reference) {
            const auto full = decode(restored_reference.get(), 0, from, to, true);
            require(normalized == save(restored_reference.get(), 0),
                    "restored store-only pool writes preserve restored full-graph cache bytes exactly");
            require(!output || (same_actual.size() == full.size() &&
                        std::memcmp(same_actual.data(), full.data(), full.size()*sizeof(float)) == 0),
                    "restored store-only continuation matches restored full-graph logits exactly");
        }
        if (want_logits) {
            observe(actual.data(), actual.size()*sizeof(float));
            require(actual.size() == expected.size(), "restored pool output row count");
            // fork: state_read invalidates historical pools; re-pooling at a different width changes legacy rounding.
            // The KLD cell and exact cache/logit digest must match across fresh-process legacy/incremental/store-only runs.
            for (size_t row = 0; row < actual.size()/n_vocab; ++row) {
                const size_t first = row*n_vocab;
                const auto pa = expected.begin() + first;
                const auto qa = actual.begin() + first;
                const double ma = *std::max_element(pa, pa + n_vocab);
                const double mb = *std::max_element(qa, qa + n_vocab);
                double za = 0.0, zb = 0.0, kld = 0.0, max_error = 0.0;
                for (size_t j = first; j < first + n_vocab; ++j) {
                    require(std::isfinite(expected[j]) && std::isfinite(actual[j]), "finite restored pool logits");
                    max_error = std::max(max_error, std::abs(double(actual[j]) - expected[j]));
                    za += std::exp(expected[j] - ma);
                    zb += std::exp(actual[j] - mb);
                }
                for (size_t j = first; j < first + n_vocab; ++j) {
                    const double logp = expected[j] - ma - std::log(za);
                    const double logq = actual[j] - mb - std::log(zb);
                    kld += std::exp(logp)*(logp - logq);
                }
                require(std::isfinite(kld) && kld >= -1e-12, "finite restored pool KLD");
                const bool exact = std::memcmp(expected.data() + first, actual.data() + first, n_vocab*sizeof(float)) == 0;
                const bool top1_equal = std::max_element(pa, pa + n_vocab) - pa == std::max_element(qa, qa + n_vocab) - qa;
                ++restore_rows;
                restore_exact_rows += exact;
                restore_top1_equal += top1_equal;
                restore_kld_sum += kld;
                restore_kld_max = std::max(restore_kld_max, kld);
                restore_max_error = std::max(restore_max_error, max_error);
                printf("DRAFTRW_POOL_RESTORE_KLD pos=%d exact=%d top1_equal=%d kld=%.17g max_logit_error=%.17g\n",
                        from + int(row), int(exact), int(top1_equal), kld, max_error);
            }
        }
        from = to;
    }
    require(!store_only || restored_store_calls == 4,
            "restored pool cache exercises two real no-output continuations before exact output checks");
    require(!store_only || store_decodes >= 9, "store-only pool regression exercises real specialized fills throughout edits and restore");
    // fork: one real prefill ubatch creates 17 pools, crossing the sparse marker's stack16/hash threshold.
    // Repeated member marks also exercise hash deduplication.
    auto large = make_context(80);
    llama_context_ptr large_reference = store_only ? make_context(80) : llama_context_ptr();
    std::vector<float> large_expected;
    if (large_reference) { decode(large_reference.get(), 0, 0, 68, true); }
    const size_t large_store_before = pool_store_fills;
    decode(large.get(), 0, 0, 68, !store_only);
    require(!store_only || pool_store_fills == large_store_before + 1, "large sparse-mark prefill executes as one store-only ubatch");
    require(pool_memory(large.get())->get_mem_idx()->get_cells(0).seq_pos_get(0).size() == 68,
            "large pool fixture prefills 17 complete pools in one ubatch");
    if (large_reference) {
        require(save(large.get(), 0) == save(large_reference.get(), 0),
                "sparse hash marks preserve the generic full-graph prefill cache bytes");
        large_expected = decode(large_reference.get(), 0, 68, 72, true);
    }
    const auto large_actual = decode(large.get(), 0, 68, 72, true);
    observe(large_actual.data(), large_actual.size()*sizeof(float));
    require(!large_reference || (large_actual.size() == large_expected.size() &&
                std::memcmp(large_actual.data(), large_expected.data(), large_actual.size()*sizeof(float)) == 0),
            "sparse hash prefill preserves subsequent full-graph logits exactly");
    printf("DRAFTRW_POOL digest=%016llx\n", (unsigned long long) digest);
    printf("DRAFTRW_POOL_RESTORE rows=%zu exact_rows=%zu top1_equal=%zu kld_mean=%.17g kld_max=%.17g max_logit_error=%.17g\n",
            restore_rows, restore_exact_rows, restore_top1_equal, restore_kld_sum/restore_rows, restore_kld_max, restore_max_error);
    printf("PASS Qwen4exp %s pool fixture%s: partial boundaries, suffix rollback/reappend, shared representatives, copied sequence deletion, normalized restore bytes, identical restored cache/logits, post-restore KV-only continuation, stack16/hash prefill; unrestored rounding is a separate KLD cell requiring fresh-process legacy comparison (%zu specialized fills)\n",
            cuda ? "GPU" : "CPU", store_only ? " store-only" : "", store_decodes);
}

static void run_qwen4exp_compact_pool(bool cuda) {
    auto * device = cuda ? ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU) : nullptr;
    require(!cuda || device, "compact pool GPU backend is available");
    model_geometry geometry;
    geometry.kpool = 4;
    geometry.indexer_top_k = 8;
    geometry.attention_interval = 1;
    llama_model_ptr model(make_model(false, geometry, LLM_ARCH_QWEN4EXP, device));
    const std::string old_env = common_get_env("LLAMA_QSA_POOL_COMPACT");
    const std::string old_mtp_ub = common_get_env("LLAMA_Q4_MTP_UB");
    struct env_guard {
        std::string c, m;
        ~env_guard() {
            common_set_env("LLAMA_QSA_POOL_COMPACT", c);
            common_set_env("LLAMA_Q4_MTP_UB", m);
        }
    } guard { old_env, old_mtp_ub };
    auto make_context = [&](bool compact, uint32_t sequences = 1, bool draft = false, bool mtp_ub = true) {
        common_set_env("LLAMA_QSA_POOL_COMPACT", compact ? "1" : "0");
        common_set_env("LLAMA_Q4_MTP_UB", mtp_ub ? "1" : "0");
        auto cp = llama_context_default_params();
        cp.ctx_type = draft ? LLAMA_CONTEXT_TYPE_MTP : LLAMA_CONTEXT_TYPE_DEFAULT;
        cp.n_ctx = 128;
        cp.n_batch = cp.n_ubatch = 32;
        cp.n_seq_max = sequences;
        cp.kv_unified = true;
        cp.n_threads = cp.n_threads_batch = 2;
        cp.offload_kqv = cuda;
        cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        cp.type_k = cp.type_v = GGML_TYPE_F16;
        llama_context_ptr ctx(llama_init_from_model(model.get(), cp));
        require(ctx != nullptr, "create compact pool context");
        auto * mem = dynamic_cast<llama_memory_hybrid_idx *>(llama_get_memory(ctx.get()));
        const bool expect_compact = compact && (!draft || (cuda && mtp_ub));
        require(mem && mem->has_compact_pool() == expect_compact,
                "compact pool applies to supported non-draft targets");
        return ctx;
    };
    auto legacy = make_context(false);
    auto compact = make_context(true);
    auto multi_legacy = make_context(false, 2);
    auto multi_compact = make_context(true, 2);
    auto draft = make_context(true, 1, true, true);
    auto draft_ub0 = make_context(true, 1, true, false);
    auto memory = [](llama_context * ctx) {
        return dynamic_cast<llama_memory_hybrid_idx *>(llama_get_memory(ctx));
    };
    size_t legacy_bytes = 0, compact_bytes = 0, multi_legacy_bytes = 0, multi_compact_bytes = 0;
    for (const auto & entry : memory(legacy.get())->memory_breakdown()) { legacy_bytes += entry.second; }
    for (const auto & entry : memory(compact.get())->memory_breakdown()) { compact_bytes += entry.second; }
    for (const auto & entry : memory(multi_legacy.get())->memory_breakdown()) { multi_legacy_bytes += entry.second; }
    for (const auto & entry : memory(multi_compact.get())->memory_breakdown()) { multi_compact_bytes += entry.second; }
    require(compact_bytes < legacy_bytes, "compact pool reduces allocated cache bytes");
    require(multi_compact_bytes < multi_legacy_bytes, "multi-sequence compact pool reduces allocated cache bytes");
    size_t rows = 0, exact = 0;
    float max_error = 0;
    auto decode = [&](llama_context * ctx, llama_pos from, llama_pos to) {
        common_batch batch(ctx);
        for (llama_pos pos = from; pos < to; ++pos) { batch.add(token_at(pos), pos, 0, true); }
        require(llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0, "decode compact pool target");
        std::vector<float> output;
        for (llama_pos pos = from; pos < to; ++pos) {
            const auto * logits = llama_get_logits_ith(ctx, pos - from);
            require(logits != nullptr, "compact pool output row exists");
            output.insert(output.end(), logits, logits + n_vocab);
        }
        return output;
    };
    auto compare = [&](llama_pos from, llama_pos to) {
        const auto expected = decode(legacy.get(), from, to);
        const auto actual = decode(compact.get(), from, to);
        require(expected.size() == actual.size(), "compact pool output shape");
        for (size_t i = 0; i < expected.size(); ++i) {
            require(std::isfinite(actual[i]) && std::isfinite(expected[i]), "finite compact pool logits");
            max_error = std::max(max_error, std::abs(expected[i] - actual[i]));
            exact += std::memcmp(&expected[i], &actual[i], sizeof(float)) == 0;
        }
        rows += to - from;
        require(std::memcmp(expected.data(), actual.data(), expected.size()*sizeof(float)) == 0,
                "compact and legacy pool output bytes match");
        const auto * raw = memory(compact.get())->get_mem_idx()->get_k_storage(0);
        require(raw->ne[0] == geometry.head_dim, "compact pool retains one exact raw row per token");
        return actual;
    };
    compare(0, 3);
    compare(3, 8);
    compare(8, 17);
    for (auto * ctx : {legacy.get(), compact.get()}) {
        require(llama_memory_seq_rm(llama_get_memory(ctx), 0, 6, -1), "compact pool suffix rollback");
    }
    compare(6, 13);
    compare(13, 32);
    auto saved = save(compact.get(), 0);
    auto saved_legacy = save(legacy.get(), 0);
    auto resumed = make_context(true);
    auto resumed_legacy = make_context(false);
    require(llama_state_seq_set_data_ext(resumed.get(), saved.data(), saved.size(), 0,
                LLAMA_STATE_SEQ_FLAGS_KEEP_LAYOUT) == saved.size(), "restore compact pool raw cache");
    require(llama_state_seq_set_data_ext(resumed_legacy.get(), saved_legacy.data(), saved_legacy.size(), 0,
                LLAMA_STATE_SEQ_FLAGS_KEEP_LAYOUT) == saved_legacy.size(), "restore legacy pool control cache");
    require(save(resumed.get(), 0) == saved, "compact raw cache round-trips exactly");
    require(save(resumed_legacy.get(), 0) == saved_legacy, "legacy control cache round-trips exactly");
    const auto continuation = compare(32, 37);
    const auto restored = decode(resumed.get(), 32, 37);
    const auto restored_legacy = decode(resumed_legacy.get(), 32, 37);
    require(continuation.size() == restored.size(), "restored compact output shape");
    require(restored_legacy.size() == restored.size(), "restored compact and legacy output shape");
    float restore_error = 0;
    for (size_t i = 0; i < restored.size(); ++i) {
        require(std::isfinite(restored[i]), "finite compact restored logits");
        restore_error = std::max(restore_error, std::abs(continuation[i] - restored[i]));
    }
    require(std::memcmp(restored_legacy.data(), restored.data(), restored.size()*sizeof(float)) == 0,
            "compact and legacy restored continuation bytes match");
    compare(37, 64);
    const auto capacity = memory(compact.get())->get_mem_idx()->get_size();
    require(capacity == memory(legacy.get())->get_mem_idx()->get_size(), "compact pool raw capacity unchanged");
    for (uint32_t pos = 64; pos < capacity; pos += 32) {
        compare(pos, std::min(pos + 32, capacity));
    }
    for (auto * ctx : {legacy.get(), compact.get()}) {
        require(llama_memory_seq_rm(llama_get_memory(ctx), 0, 5, 11), "compact pool interior removal");
    }
    // Regroup every retained suffix pool without assuming contiguous physical cells.
    compare(capacity, capacity + 1);
    // Wrapped multi-user MTP SWA ring regression test: verifies bit-exact logit parity (compact vs legacy AND
    // I32[4] two-range mask vs F16 full SWA mask with lazy-evicted expired pools), sink preservation, zero full
    // kpool rebuilds across interleaved rollback + SWA front eviction, forced Step 1D full-rebuild compact-slot
    // preservation, and per-width catch-up plan slot reuse (zero n_diff after warmup).
    {
        const std::string old_range = common_get_env("LLAMA_QSA_POOL_RANGE");
        struct range_guard {
            std::string r;
            ~range_guard() { common_set_env("LLAMA_QSA_POOL_RANGE", r); }
        } rg { old_range };

        auto make_wrapped_mtp = [&](bool use_compact, bool use_range) {
            common_set_env("LLAMA_QSA_POOL_COMPACT", use_compact ? "1" : "0");
            common_set_env("LLAMA_Q4_MTP_UB", "1");
            common_set_env("LLAMA_QSA_POOL_RANGE", use_range ? "1" : "0");
            auto cp = llama_context_default_params();
            cp.ctx_type = LLAMA_CONTEXT_TYPE_MTP;
            cp.n_ctx = 512;
            cp.n_batch = cp.n_ubatch = 32;
            cp.n_seq_max = 2;
            cp.kv_unified = true;
            cp.n_threads = cp.n_threads_batch = 2;
            // offload_kqv = true engages mtp_compact even on CPU models (model.dev_layer is CPU when device == nullptr).
            cp.offload_kqv = true;
            cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
            cp.type_k = cp.type_v = GGML_TYPE_F16;
            cp.draft_attn_window = 32;
            cp.draft_attn_sink = 8;
            llama_context_ptr ctx(llama_init_from_model(model.get(), cp));
            require(ctx != nullptr, "create wrapped SWA MTP context");
            auto * mem = dynamic_cast<llama_memory_hybrid_idx *>(llama_get_memory(ctx.get()));
            require(mem && mem->is_kpool_windowed() && mem->has_compact_pool() == use_compact,
                    "wrapped SWA MTP compact_pool state matches");
            // GH #252: neither windowed MTP attention (n_swa_sink > 0) nor indexer (is_indexer) uses kv_rows.
            require(!mem->get_mem_attn()->kv_rows_supported(), "windowed SWA MTP attention disables kv_rows");
            require(!mem->get_mem_idx()->kv_rows_supported(), "indexer cache disables kv_rows");
            return ctx;
        };

        // Reference: legacy uncompacted + F16 full SWA mask; Candidate: compact pool + I32[4] two-range mask!
        auto w_legacy  = make_wrapped_mtp(false, false);
        auto w_compact = make_wrapped_mtp(true,  true);
        const size_t h_width = llama_model_n_embd_nextn(model.get());

        auto decode_mtp = [&](llama_context * ctx,
                const std::vector<std::tuple<llama_seq_id, llama_pos, bool>> & items) {
            common_batch batch(ctx);
            std::vector<float> hidden(items.size() * h_width);
            size_t n_out = 0;
            for (size_t i = 0; i < items.size(); ++i) {
                const auto [seq, pos, out] = items[i];
                float * hrow = hidden.data() + i * h_width;
                for (size_t j = 0; j < h_width; ++j) {
                    hrow[j] = float((int) ((j * 7 + pos * 3 + seq * 11) % 23) - 11) / 23.0f;
                }
                const int row = batch.add(token_at(pos + seq * 13), pos, seq, out);
                require(batch.set_embd_state(row, { hrow, 1, h_width }), "attach wrapped MTP hidden");
                if (out) { ++n_out; }
            }
            require(llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0, "decode wrapped SWA MTP");
            std::vector<float> out_logits;
            if (n_out > 0) {
                for (size_t i = 0; i < items.size(); ++i) {
                    if (std::get<2>(items[i])) {
                        const auto * logits = llama_get_logits_ith(ctx, (int32_t) i);
                        require(logits != nullptr, "wrapped SWA MTP output row exists");
                        out_logits.insert(out_logits.end(), logits, logits + n_vocab);
                    }
                }
            }
            return out_logits;
        };

        auto check_parity = [&](const std::vector<std::tuple<llama_seq_id, llama_pos, bool>> & items) {
            common_set_env("LLAMA_QSA_POOL_RANGE", "0");
            const auto exp = decode_mtp(w_legacy.get(), items);
            common_set_env("LLAMA_QSA_POOL_RANGE", "1");
            const auto got = decode_mtp(w_compact.get(), items);
            require(exp.size() == got.size(), "wrapped SWA MTP output shape matches");
            if (!exp.empty()) {
                for (size_t i = 0; i < exp.size(); ++i) {
                    require(std::isfinite(exp[i]) && std::isfinite(got[i]), "wrapped SWA MTP logits finite");
                }
                require(std::memcmp(exp.data(), got.data(), exp.size() * sizeof(float)) == 0,
                        "wrapped SWA MTP compact+I32[4] vs legacy+F16 logits match bit-for-bit");
            }
        };

        // 1. Staggered single-seq deep prefill (pos 0..96 on seq 0 while seq 1 is empty) so mem_idx retains
        // ~56 lazy-evicted SWA-expired tokens between sinks [0..7] and active window [65..96] -> proves I32[4]
        // excludes expired pools bit-for-bit with the F16 SWA mask before the ring even fills!
        llama_pos pos_seq[2] = { 0, 0 };
        for (int chunk = 0; chunk < 12; ++chunk) {
            std::vector<std::tuple<llama_seq_id, llama_pos, bool>> items;
            for (int k = 0; k < 8; ++k) {
                items.emplace_back(0, pos_seq[0]++, false);
            }
            check_parity(items);
        }
        check_parity({ { 0, pos_seq[0]++, true } });

        // Fill seq 1 past draft_attn_window + fill the 256-cell unified ring so both sequences actively wrap!
        for (int chunk = 0; chunk < 22; ++chunk) {
            std::vector<std::tuple<llama_seq_id, llama_pos, bool>> items;
            for (int k = 0; k < 8; ++k) {
                items.emplace_back(1, pos_seq[1]++, false);
            }
            check_parity(items);
        }
        check_parity({ { 0, pos_seq[0]++, true }, { 1, pos_seq[1]++, true } });

        // 2. Run 40 wrapped speculative rounds with varying accept widths, seq_rm rollbacks, store_only catch-up,
        // and multi-seq draft outputs — asserting ZERO full rebuilds and bit-exact compact+I32[4] vs legacy+F16 logits.
        const uint64_t rebuilds_before = memory(w_compact.get())->get_kpool_full_rebuilds();
        int n_diff_after_warmup = -1;
        for (int r = 0; r < 40; ++r) {
            for (int step = 0; step < 2; ++step) {
                check_parity({
                    { 0, pos_seq[0]++, true },
                    { 1, pos_seq[1]++, true },
                });
            }
            const llama_pos rej0 = 1 + (r % 2);
            const llama_pos rej1 = 1 + ((r + 1) % 2);
            pos_seq[0] -= rej0;
            pos_seq[1] -= rej1;
            for (auto * ctx : { w_legacy.get(), w_compact.get() }) {
                require(llama_memory_seq_rm(llama_get_memory(ctx), 0, pos_seq[0], -1), "wrapped SWA rollback seq 0");
                require(llama_memory_seq_rm(llama_get_memory(ctx), 1, pos_seq[1], -1), "wrapped SWA rollback seq 1");
            }
            const int acc0 = 1 + (r % 3);
            const int acc1 = 1 + ((r + 2) % 3);
            std::vector<std::tuple<llama_seq_id, llama_pos, bool>> catchup;
            for (int k = 0; k < acc0; ++k) { catchup.emplace_back(0, pos_seq[0]++, false); }
            for (int k = 0; k < acc1; ++k) { catchup.emplace_back(1, pos_seq[1]++, false); }
            check_parity(catchup);
            check_parity({
                { 0, pos_seq[0]++, true },
                { 1, pos_seq[1]++, true },
            });
            if (r == 12) {
                n_diff_after_warmup = llama_perf_context(w_compact.get()).n_reallocs_diff;
            }
        }
        const uint64_t rebuilds_after = memory(w_compact.get())->get_kpool_full_rebuilds();
        require(rebuilds_after == rebuilds_before, "wrapped SWA speculative rounds perform zero full kpool rebuilds");
        const int n_diff_final = llama_perf_context(w_compact.get()).n_reallocs_diff;
        require(n_diff_final == n_diff_after_warmup, "wrapped SWA multi-width catch-up causes zero n_diff reallocs after warmup");

        // 3. Force an actual Step 1D fallback full rebuild (removing at pos 0 changes pos_min -> same_origin == false)
        // and verify surviving compact slots still match legacy+F16 bit-for-bit!
        for (auto * ctx : { w_legacy.get(), w_compact.get() }) {
            require(llama_memory_seq_rm(llama_get_memory(ctx), 0, 0, 2), "wrapped SWA pos_min edit to force Step 1D");
        }
        check_parity({
            { 0, pos_seq[0]++, true },
            { 1, pos_seq[1]++, true },
        });
        const uint64_t rebuilds_forced = memory(w_compact.get())->get_kpool_full_rebuilds();
        require(rebuilds_forced > rebuilds_after, "wrapped SWA pos_min edit exercised Step 1D fallback rebuild");
        printf("PASS wrapped SWA compact+I32[4] MTP %s rounds=40 full_rebuilds=%llu forced_step1d=%llu n_diff_post_warmup=%d->%d\n",
                cuda ? "GPU" : "CPU", (unsigned long long) (rebuilds_after - rebuilds_before),
                (unsigned long long) (rebuilds_forced - rebuilds_after),
                n_diff_after_warmup, n_diff_final);
    }

    // GH #264: -sm tensor + --moe-cache on must report tensor-parallelism unsupported before GPU-backend check.
    if (!cuda) {
        llama_model_ptr tsplit_model(make_model(false, geometry, LLM_ARCH_QWEN4EXP, nullptr, nullptr, LLAMA_SPLIT_MODE_TENSOR));
        ggml_backend_t cpu_be = ggml_backend_cpu_init();
        require(cpu_be != nullptr, "GH #264 cpu backend init");
        std::vector<ggml_backend_t> bes = { cpu_be };
        std::vector<ggml_backend_buffer_type_t> bufts = { ggml_backend_get_default_buffer_type(cpu_be) };
        std::string err_tsplit;
        try {
            llama_moe_cache mc(*tsplit_model, false, bes, bufts, 64ull << 20, 0.0f);
        } catch (const std::exception & e) {
            err_tsplit = e.what();
        }
        require(err_tsplit.find("tensor parallelism") != std::string::npos,
                "GH #264: -sm tensor --moe-cache on throws tensor-parallelism error (not missing GPU)");

        std::string err_nogpu;
        try {
            llama_moe_cache mc(*model, false, bes, bufts, 64ull << 20, 0.0f);
        } catch (const std::exception & e) {
            err_nogpu = e.what();
        }
        require(err_nogpu.find("requires a GPU backend") != std::string::npos,
                "GH #264: -sm layer CPU-only --moe-cache on still reports missing GPU backend");
        ggml_backend_free(cpu_be);
        printf("PASS GH #264 MoE cache error order: tsplit='%s' nogpu='%s'\n", err_tsplit.c_str(), err_nogpu.c_str());
    }

    common_set_env("LLAMA_QSA_POOL_COMPACT", old_env);
    printf("PASS compact pool %s rows=%zu exact_values=%zu max_logit_error=%.9g restore_error=%.9g cache_bytes=%zu->%zu\n",
            cuda ? "GPU" : "CPU", rows, exact, max_error, restore_error, legacy_bytes, compact_bytes);
}

static void run_qwen4exp_idx_ring(bool cuda) {
    auto * device = cuda ? ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU) : nullptr;
    require(!cuda || device, "idx ring GPU backend is available");
    model_geometry geometry;
    geometry.kpool = 4;
    geometry.indexer_top_k = 8;
    geometry.attention_interval = 1;
    llama_model_ptr model(make_model(false, geometry, LLM_ARCH_QWEN4EXP, device));

    const std::string old_compact  = common_get_env("LLAMA_QSA_POOL_COMPACT");
    const std::string old_ring     = common_get_env("LLAMA_QSA_IDX_RING");
    const std::string old_pool_q8  = common_get_env("LLAMA_QSA_POOL_Q8");
    const std::string old_validate = common_get_env("LLAMA_MTP_POOL_VALIDATE");
    struct env_guard {
        std::string c, r, q, v;
        ~env_guard() {
            common_set_env("LLAMA_QSA_POOL_COMPACT", c);
            common_set_env("LLAMA_QSA_IDX_RING", r);
            common_set_env("LLAMA_QSA_POOL_Q8", q);
            common_set_env("LLAMA_MTP_POOL_VALIDATE", v);
        }
    } guard { old_compact, old_ring, old_pool_q8, old_validate };

    auto make_ctx = [&](bool idx_ring, bool pool_q8, uint32_t parallel = 1, bool unified = false, bool fa = true) {
        common_set_env("LLAMA_QSA_POOL_COMPACT", "1");
        common_set_env("LLAMA_QSA_IDX_RING", idx_ring ? "1" : "0");
        common_set_env("LLAMA_QSA_POOL_Q8", pool_q8 ? "1" : "0");
        common_set_env("LLAMA_MTP_POOL_VALIDATE", "1");
        auto cp = llama_context_default_params();
        cp.n_ctx = (unified ? 1u : parallel) * 10240u;
        cp.n_batch = cp.n_ubatch = 512;
        cp.n_seq_max = parallel;
        cp.kv_unified = unified;
        cp.n_threads = cp.n_threads_batch = 2;
        cp.offload_kqv = cuda;
        cp.flash_attn_type = fa ? LLAMA_FLASH_ATTN_TYPE_ENABLED : LLAMA_FLASH_ATTN_TYPE_DISABLED;
        cp.type_k = cp.type_v = GGML_TYPE_F16;
        llama_context_ptr ctx(llama_init_from_model(model.get(), cp));
        require(ctx != nullptr, "create idx ring context");
        auto * mem = dynamic_cast<llama_memory_hybrid_idx *>(llama_get_memory(ctx.get()));
        require(mem != nullptr && mem->has_compact_pool(), "compact pool enabled for idx ring test");
        const bool expect_ring = idx_ring && !(unified && parallel > 1);
        require(mem->has_idx_ring() == expect_ring, "idx ring state matches requested mode");
        require(mem->has_pool_q8() == pool_q8, "pool q8 state matches requested mode");
        if (expect_ring) {
            require(mem->get_idx_ring_rows() == 8192u, "idx ring rows default to 8192 for 512 ubatch");
            require(mem->get_mem_idx()->get_k_storage(0)->ne[1] == 8192, "raw key tensor height matches idx_ring_rows");
        }
        return ctx;
    };

    auto memory = [](llama_context * ctx) {
        return dynamic_cast<llama_memory_hybrid_idx *>(llama_get_memory(ctx));
    };

    auto total_mem_bytes = [&](llama_context * ctx) {
        size_t sum = 0;
        for (const auto & e : memory(ctx)->memory_breakdown()) {
            sum += e.second;
        }
        return sum;
    };

    auto decode_seq = [&](llama_context * ctx, llama_seq_id seq, llama_pos from, llama_pos to, llama_token salt = 0) {
        std::vector<float> logits_out;
        while (from < to) {
            const llama_pos end = std::min<llama_pos>(from + (llama_pos) llama_n_batch(ctx), to);
            common_batch batch(ctx);
            for (llama_pos pos = from; pos < end; ++pos) {
                batch.add((token_at(pos) + salt) % n_vocab, pos, seq, pos + 1 >= to - 4);
            }
            require(llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0, "idx ring decode batch");
            for (int i = 0; i < (int) (end - from); ++i) {
                const llama_pos pos = from + i;
                if (pos + 1 >= to - 4) {
                    const float * l = llama_get_logits_ith(ctx, i);
                    require(l != nullptr, "idx ring logits available");
                    logits_out.insert(logits_out.end(), l, l + n_vocab);
                }
            }
            from = end;
        }
        return logits_out;
    };

    auto require_logits_equal = [&](const std::vector<float> & a, const std::vector<float> & b, const char * msg) {
        require(a.size() == b.size() && !a.empty(), msg);
        for (size_t i = 0; i < a.size(); ++i) {
            require(std::isfinite(a[i]) && std::isfinite(b[i]), msg);
        }
        if (cuda) {
            for (size_t i = 0; i < a.size(); ++i) {
                require(std::abs(a[i] - b[i]) <= 1e-4f, msg);
            }
        } else {
            require(std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0, msg);
        }
    };

    // 0. Non-flash-attention (-fa off) rejection on QSA & multi-user --kv-unified safety
    {
        auto cp_fa_off = llama_context_default_params();
        cp_fa_off.n_ctx = 10240u;
        cp_fa_off.n_batch = cp_fa_off.n_ubatch = 512;
        cp_fa_off.n_seq_max = 1;
        cp_fa_off.offload_kqv = cuda;
        cp_fa_off.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
        cp_fa_off.type_k = cp_fa_off.type_v = GGML_TYPE_F16;
        llama_context_ptr fa_off(llama_init_from_model(model.get(), cp_fa_off));
        require(fa_off == nullptr, "Qwen4 QSA rejects -fa off cleanly");
        auto unified_multi = make_ctx(true, false, 2, true, true);
        require(!memory(unified_multi.get())->has_idx_ring(), "multi-user unified disables rolling idx ring safely");
    }

    // 1. Dense control vs idx_ring past raw ring wrap (9002 tokens -> 2 tail tokens across 8192 wrap)
    {
        auto dense = make_ctx(false, false);
        auto ring  = make_ctx(true, false);
        require(total_mem_bytes(ring.get()) < total_mem_bytes(dense.get()), "idx ring reduces memory footprint");

        decode_seq(dense.get(), 0, 0, 9002);
        decode_seq(ring.get(),  0, 0, 9002);
        const auto ref = decode_seq(dense.get(), 0, 9002, 9010);
        const auto got = decode_seq(ring.get(),  0, 9002, 9010);
        require_logits_equal(ref, got, "idx ring matches dense control across 8192 wrap");

        // Guard checks at 9010 (expired range [0..817]): off-boundary, low-cell interior, & expired seq_add must fail cleanly without mutating
        require(!llama_memory_seq_rm(memory(ring.get()), 0, 101, -1), "off-boundary expired suffix seq_rm rejected");
        require(!llama_memory_seq_rm(memory(ring.get()), 0, 4, 100), "low-cell interior seq_rm past half-ring rejected");
        require(!llama_memory_seq_rm(memory(ring.get()), 0, 100, 200), "interior expired seq_rm rejected");
        auto require_seq_add_throws = [&](llama_context * c, llama_seq_id seq, llama_pos p0, llama_pos p1, llama_pos sh, const char * msg) {
            bool threw = false;
            try {
                llama_memory_seq_add(memory(c), seq, p0, p1, sh);
            } catch (const std::exception &) {
                threw = true;
            }
            require(threw, msg);
        };
        require_seq_add_throws(ring.get(), 0, 0, 200, -200, "seq_add negative drop past half-ring throws cleanly");
        require_seq_add_throws(ring.get(), 0, 0, 100, 8500, "seq_add finite-range reorder past half-ring throws cleanly");
        require(llama_memory_seq_pos_max(memory(ring.get()), 0) == 9009, "rejected edits preserve sequence");

        // Live-ring suffix rollback (within recent 8192 window) + continuation parity
        require(llama_memory_seq_rm(memory(dense.get()), 0, 9003, -1), "dense live tail rollback");
        require(llama_memory_seq_rm(memory(ring.get()),  0, 9003, -1), "idx ring live tail rollback");
        const auto ref2 = decode_seq(dense.get(), 0, 9003, 9012, 11);
        const auto got2 = decode_seq(ring.get(),  0, 9003, 9012, 11);
        require_logits_equal(ref2, got2, "idx ring rollback + continuation matches dense control");

        // Exact kpool=4 boundary cut in expired region must succeed cleanly
        require(llama_memory_seq_rm(memory(dense.get()), 0, 400, -1), "dense exact boundary cut");
        require(llama_memory_seq_rm(memory(ring.get()),  0, 400, -1), "idx ring exact kpool=4 boundary cut succeeds even below raw ring");
        const auto ref3 = decode_seq(dense.get(), 0, 400, 408, 5);
        const auto got3 = decode_seq(ring.get(),  0, 400, 408, 5);
        require_logits_equal(ref3, got3, "post-exact-boundary continuation matches dense control");
        require_seq_add_throws(ring.get(), 0, 0, -1, 4, "seq_add over expired cells after boundary trim throws cleanly");

        // Live-ring interior / prefix edit + immediate QSPC save/restore (is_clean=0, stale_pos>0 and stale_pos=0, n_pools=0)
        {
            auto dense_small = make_ctx(false, false);
            auto ring_small  = make_ctx(true, false);
            decode_seq(dense_small.get(), 0, 0, 408);
            decode_seq(ring_small.get(),  0, 0, 408);
            require(llama_memory_seq_rm(memory(dense_small.get()), 0, 2, 6), "dense_small interior hole");
            require(llama_memory_seq_rm(memory(ring_small.get()),  0, 2, 6), "ring_small interior hole");
            std::vector<uint8_t> stale_state(llama_state_seq_get_size_ext(ring_small.get(), 0, 0));
            require(llama_state_seq_get_data_ext(ring_small.get(), stale_state.data(), stale_state.size(), 0, 0) == stale_state.size(), "save stale QSPC state");
            auto ctx_stale = make_ctx(true, false);
            require(llama_state_seq_set_data_ext(ctx_stale.get(), stale_state.data(), stale_state.size(), 0, 0) == stale_state.size(), "restore stale QSPC state");
            const auto ref_hole = decode_seq(dense_small.get(), 0, 408, 420, 9);
            const auto got_hole = decode_seq(ctx_stale.get(),   0, 408, 420, 9);
            require_logits_equal(ref_hole, got_hole, "restored post-interior-seq_rm QSPC state matches dense control");

            // Prefix removal shifting pos_min -> mem_idx_stale[0]=0, n_pools=0 at save time
            auto dense_pfx = make_ctx(false, false);
            auto ring_pfx  = make_ctx(true, false);
            decode_seq(dense_pfx.get(), 0, 0, 408);
            decode_seq(ring_pfx.get(),  0, 0, 408);
            require(llama_memory_seq_rm(memory(dense_pfx.get()), 0, 0, 4), "dense_pfx prefix trim");
            require(llama_memory_seq_rm(memory(ring_pfx.get()),  0, 0, 4), "ring_pfx prefix trim");
            std::vector<uint8_t> pfx_state(llama_state_seq_get_size_ext(ring_pfx.get(), 0, 0));
            require(llama_state_seq_get_data_ext(ring_pfx.get(), pfx_state.data(), pfx_state.size(), 0, 0) == pfx_state.size(), "save zero-pool stale QSPC state");
            auto ctx_pfx = make_ctx(true, false);
            require(llama_state_seq_set_data_ext(ctx_pfx.get(), pfx_state.data(), pfx_state.size(), 0, 0) == pfx_state.size(), "restore zero-pool stale QSPC state");
            const auto ref_pfx = decode_seq(dense_pfx.get(), 0, 408, 420, 13);
            const auto got_pfx = decode_seq(ctx_pfx.get(),   0, 408, 420, 13);
            require_logits_equal(ref_pfx, got_pfx, "restored zero-pool stale QSPC state matches dense control");
        }
    }

    // 2. Multi-stream (-np 2) CoW seq_cp past wrap + independent clone truncation + QSPC state round-trip
    for (bool pool_q8 : { false, true }) {
        auto ctx = make_ctx(true, pool_q8, 2, false);
        auto ref_ctx = make_ctx(false, pool_q8, 2, false);

        decode_seq(ctx.get(),     0, 0, 9002);
        decode_seq(ref_ctx.get(), 0, 0, 9002);

        // Save seq 0 at 9002 (2 unpooled tail tokens in ring!) BEFORE CoW copy
        std::vector<uint8_t> seq_state(llama_state_seq_get_size_ext(ctx.get(), 0, 0));
        require(!seq_state.empty(), "seq state size non-zero");
        require(llama_state_seq_get_data_ext(ctx.get(), seq_state.data(), seq_state.size(), 0, 0) == seq_state.size(), "save QSPC single-seq state");

        // Cross-stream CoW seq_cp past ring wrap (would fail without CoW layout sharing!)
        llama_memory_seq_cp(memory(ctx.get()),     0, 1, -1, -1);
        llama_memory_seq_cp(memory(ref_ctx.get()), 0, 1, -1, -1);

        // Advance clone seq 1 across pool boundary so it owns its own recurrent tail cell and clone-only pool slot while keeping CoW shared prefix
        const auto cow_pre_ref = decode_seq(ref_ctx.get(), 1, 9002, 9004, 17);
        const auto cow_pre_got = decode_seq(ctx.get(),     1, 9002, 9004, 17);
        require_logits_equal(cow_pre_ref, cow_pre_got, "cow clone advance across pool boundary matches ref");

        // Diverge clone seq 1 (truncate inside live ring, re-decode different tokens) while seq 0 advances unchanged
        require(llama_memory_seq_rm(memory(ctx.get()),     1, 8996, -1), "cow clone suffix trim succeeds");
        require(llama_memory_seq_rm(memory(ref_ctx.get()), 1, 8996, -1), "ref clone suffix trim succeeds");

        const auto ref_s0 = decode_seq(ref_ctx.get(), 0, 9002, 9010);
        const auto got_s0 = decode_seq(ctx.get(),     0, 9002, 9010);
        require_logits_equal(ref_s0, got_s0, "cow parent logits unaffected by clone trim/edit");

        const auto ref_s1 = decode_seq(ref_ctx.get(), 1, 8996, 9010, 19);
        const auto got_s1 = decode_seq(ctx.get(),     1, 8996, 9010, 19);
        require_logits_equal(ref_s1, got_s1, "cow clone divergent continuation matches ref");

        // Whole-context (seq_id == -1) state save & restore preserving multi-stream CoW sharing
        std::vector<uint8_t> full_state(llama_state_get_size(ctx.get()));
        require(llama_state_get_data(ctx.get(), full_state.data(), full_state.size()) == full_state.size(), "save full QSPC CoW context");

        auto ctx_full = make_ctx(true, pool_q8, 2, false);
        require(llama_state_set_data(ctx_full.get(), full_state.data(), full_state.size()) == full_state.size(), "restore full QSPC CoW context");
        const auto full_s0 = decode_seq(ctx_full.get(), 0, 9010, 9016, 3);
        const auto live_s0 = decode_seq(ctx.get(),      0, 9010, 9016, 3);
        const auto full_s1 = decode_seq(ctx_full.get(), 1, 9010, 9016, 7);
        const auto live_s1 = decode_seq(ctx.get(),      1, 9010, 9016, 7);
        require_logits_equal(live_s0, full_s0, "whole-context restored CoW stream 0 matches live");
        require_logits_equal(live_s1, full_s1, "whole-context restored CoW stream 1 matches live");

        // Restore saved seq 0 (9002 tokens, saved with flags=0) into seq 1 of fresh --parallel 2 context AND into --parallel 1 context
        auto ctx_p2 = make_ctx(true, pool_q8, 2, false);
        require(llama_state_seq_set_data_ext(ctx_p2.get(), seq_state.data(), seq_state.size(), 1, 0) == seq_state.size(), "restore QSPC seq0 into seq1");
        const auto p2_s1 = decode_seq(ctx_p2.get(), 1, 9002, 9010);
        require_logits_equal(ref_s0, p2_s1, "cross-stream QSPC single-seq restore matches continuation across pool boundary");

        // Overwrite existing full seq 1 with seq_state (verifies old slot release BEFORE capacity check)
        require(llama_state_seq_set_data_ext(ctx_p2.get(), seq_state.data(), seq_state.size(), 1, 0) == seq_state.size(), "overwrite existing seq QSPC state");

        // Restore into --parallel 1 context
        auto ctx_p1 = make_ctx(true, pool_q8, 1, false);
        require(llama_state_seq_set_data_ext(ctx_p1.get(), seq_state.data(), seq_state.size(), 0, 0) == seq_state.size(), "restore 2-stream QSPC seq into 1-stream context");
        const auto p1_s0 = decode_seq(ctx_p1.get(), 0, 9002, 9010);
        require_logits_equal(ref_s0, p1_s0, "cross-parallel QSPC restore matches continuation");

        // Corrupt state & mismatched pool_q8 type must be rejected cleanly
        {
            auto bad_trunc = seq_state;
            bad_trunc.pop_back();
            require(llama_state_seq_set_data_ext(ctx_p1.get(), bad_trunc.data(), bad_trunc.size(), 0, 0) == 0, "truncated QSPC state rejected");
            auto bad_trailer = seq_state;
            bad_trailer.back() ^= 0xff;
            require(llama_state_seq_set_data_ext(ctx_p1.get(), bad_trailer.data(), bad_trailer.size(), 0, 0) == 0, "corrupt QSPC trailer rejected");
            auto ctx_mismatch = make_ctx(true, !pool_q8, 1, false);
            require(llama_state_seq_set_data_ext(ctx_mismatch.get(), seq_state.data(), seq_state.size(), 0, 0) == 0, "F16/Q8 pool mismatch rejected");
            // Spoof QSPC header fields (is_clean, stale_pos=POS_CLEAN, and n_raw=0 tail omission)
            auto bad_qspc = seq_state;
            const uint8_t qspc_bytes[4] = { 0x51, 0x53, 0x50, 0x43 }; // "QSPC" LE
            auto qspc_it = std::search(bad_qspc.begin(), bad_qspc.end(), std::begin(qspc_bytes), std::end(qspc_bytes));
            require(qspc_it != bad_qspc.end(), "locate QSPC magic in test state");
            const size_t qoff = (size_t) (qspc_it - bad_qspc.begin());
            require(qoff + 45 <= bad_qspc.size(), "QSPC seq_record in bounds");
            bad_qspc[qoff + 44] = 2;
            require(llama_state_seq_set_data_ext(ctx_p1.get(), bad_qspc.data(), bad_qspc.size(), 0, 0) == 0, "spoofed QSPC is_clean rejected");
            bad_qspc[qoff + 44] = 0; // is_clean=0 with stale_pos=0x7fffffff -> spoofed POS_CLEAN
            const int64_t spoof_clean = (int64_t) INT32_MAX;
            std::memcpy(bad_qspc.data() + qoff + 45, &spoof_clean, sizeof(spoof_clean));
            require(llama_state_seq_set_data_ext(ctx_p1.get(), bad_qspc.data(), bad_qspc.size(), 0, 0) == 0, "spoofed QSPC POS_CLEAN stale_pos rejected");
            // Spoof n_raw = 0 for stream 0 on 9002-token state (2 unpooled tail cells)
            auto bad_noraw = seq_state;
            const size_t n_raw_off = qoff + 36u + 21u + (9002u / 4u) * 20u + 8u;
            require(n_raw_off + 4u <= bad_noraw.size(), "QSPC n_raw offset in bounds");
            uint32_t old_n_raw = 0;
            std::memcpy(&old_n_raw, bad_noraw.data() + n_raw_off, sizeof(old_n_raw));
            require(n_raw_off + 4u + (size_t) old_n_raw * 4u <= bad_noraw.size(), "QSPC raw_ords in bounds");
            const uint32_t zero_u32 = 0;
            std::memcpy(bad_noraw.data() + n_raw_off, &zero_u32, sizeof(zero_u32));
            bad_noraw.erase(bad_noraw.begin() + n_raw_off + 4u, bad_noraw.begin() + n_raw_off + 4u + (size_t) old_n_raw * 4u);
            require(llama_state_seq_set_data_ext(ctx_p1.get(), bad_noraw.data(), bad_noraw.size(), 0, 0) == 0, "spoofed QSPC n_raw=0 rejected");
        }
    }

    printf("PASS idx ring %s wrap_9002_parity seq_rm_guards cow_seq_cp_clone_trim qspc_single_and_cow_roundtrip q8_pool corrupt_rejected\n",
            cuda ? "GPU" : "CPU");
}

static void run_qwen4exp_chain(bool cuda, bool compact = false) {
    prefill_env_restore prefill_env;
    prefill_env.set(false, false, false);
    feedback_env_restore feedback_env;
    common_set_env("LLAMA_SPEC_DEFER_CATCHUP", "0");
    common_set_env("LLAMA_MTP_DEVICE_FEEDBACK", "0");
    common_set_env("LLAMA_MTP_QWEN4EXP_CHAIN", "0");
    common_set_env("LLAMA_MTP_QSA_COMPACT", compact ? "1" : "0");
    auto * device = cuda ? ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU) : nullptr;
    require(!cuda || device, "chain GPU backend is available");
    model_geometry geometry;
    geometry.kpool = 4;
    // Two selected pools force real ranking once catch-up plus depth completes the third pool.
    geometry.indexer_top_k = 8;
    llama_model_ptr model(make_model(false, geometry, LLM_ARCH_QWEN4EXP, device));
    require(!llama_model_supports_mtp_chain(model.get()), "Qwen4exp chain is opt-in");
    const cache_config config { "Qwen4exp chain", compact ? GGML_TYPE_TQ5_0 : GGML_TYPE_Q8_0,
        compact ? GGML_TYPE_TURBO4_0 : GGML_TYPE_Q8_0 };
    const int depth = 3, top_k = 10;
    const float top_p = 0.95f;
    const float uniforms[depth] = { 0.173f, 0.619f, 0.937f };
    const size_t width = llama_model_n_embd_nextn(model.get());
    for (int catchup : { 0, 2 }) {
        common_set_env("LLAMA_MTP_QWEN4EXP_CHAIN", "0");
        contexts reference(model.get(), config, 16, COMMON_SPECULATIVE_TYPE_DRAFT_MTP, 16, 1, 512);
        contexts chained(model.get(), config, 16, COMMON_SPECULATIVE_TYPE_DRAFT_MTP, 16, 1, 512);
        // The scalar oracle reads full raw logits. Backend top-k sampling skips
        // that download, so detach it before any oracle decode.
        require(llama_set_sampler(reference.dft, 0, nullptr), "detach raw-logit reference backend sampler");
        // These direct graph calls use packed chain outputs, not the driver's
        // single-row top-k backend sampler installed while chain mode was off.
        require(llama_set_sampler(chained.dft, 0, nullptr), "detach direct-chain backend sampler");
        prefill(reference, 0, 7, 0);
        prefill(chained, 0, 7, 0);
        std::vector<float> seed((catchup + 1) * width), poison(width, 1000.0f);
        const float * last = llama_get_embeddings_nextn_ith(reference.tgt, 6);
        std::copy(last, last + width, seed.begin());
        if (catchup) {
            common_batch target(reference.tgt);
            for (int j = 0; j < catchup; ++j) {
                target.add(token_at(7 + j), 7 + j, 0, true);
            }
            require(llama_process(reference.tgt, LLAMA_PROCESS_TYPE_DECODE, target.get()) == 0, "chain target catch-up residuals");
            for (int j = 0; j < catchup; ++j) {
                const float * row = llama_get_embeddings_nextn_ith(reference.tgt, j);
                std::copy(row, row + width, seed.begin() + (j + 1) * width);
            }
        }
        const auto reference_state = save(reference.dft, 0);
        const auto chain_state = save(chained.dft, 0);
        common_set_env("LLAMA_MTP_QWEN4EXP_CHAIN", "1");
        require(llama_model_supports_mtp_chain(model.get()), "Qwen4exp chain capability is enabled");
        for (int trial = 0; trial < 3; ++trial) {
            std::vector<uint8_t> scalar_input, merged_input;
            if (trial == 1) {
                require(llama_memory_seq_rm(llama_get_memory(reference.dft), 0, 7, -1), "rollback sequential helper");
                require(llama_memory_seq_rm(llama_get_memory(chained.dft), 0, 7, -1), "rollback chained helper");
            } else if (trial == 2) {
                require(llama_state_seq_set_data_ext(reference.dft, reference_state.data(), reference_state.size(), 0,
                            LLAMA_STATE_SEQ_FLAGS_KEEP_LAYOUT) == reference_state.size(), "restore sequential helper");
                require(llama_state_seq_set_data_ext(chained.dft, chain_state.data(), chain_state.size(), 0,
                            LLAMA_STATE_SEQ_FLAGS_KEEP_LAYOUT) == chain_state.size(), "restore chained helper");
            }
            if (catchup) {
                common_batch front(reference.dft);
                for (int j = 0; j < catchup; ++j) {
                    const int row = front.add(token_at(7 + j), 7 + j, 0, false);
                    require(front.set_embd_state(row, { seed.data() + j * width, 1, width }), "attach catch-up residual");
                }
                require(llama_process(reference.dft, LLAMA_PROCESS_TYPE_DECODE,
                            checked_embedding_batch(front, seed, width, &scalar_input)) == 0, "sequential KV-only catch-up");
            }
            std::vector<float> hidden(seed.end() - width, seed.end()), expected_logits(depth * n_vocab), expected_hidden(depth * width);
            std::vector<llama_token> picks(depth);
            llama_token token = token_at(7 + catchup);
            for (int j = 0; j < depth; ++j) {
                common_batch step(reference.dft);
                const int row = step.add(token, 7 + catchup + j, 0, true);
                require(step.set_embd_state(row, { hidden.data(), 1, width }), "attach sequential helper residual");
                require(llama_process(reference.dft, LLAMA_PROCESS_TYPE_DECODE,
                            checked_embedding_batch(step, hidden, width, j == 0 ? &scalar_input : nullptr)) == 0,
                        "sequential reference step");
                const float * logits = llama_get_logits(reference.dft);
                std::copy(logits, logits + n_vocab, expected_logits.begin() + j * n_vocab);
                std::vector<int> order(n_vocab);
                for (uint32_t k = 0; k < n_vocab; ++k) { order[k] = k; }
                std::sort(order.begin(), order.end(), [&](int a, int b) { return logits[a] > logits[b]; });
                std::vector<float> candidate_row(LLAMA_MTP_CHAIN_ROW(top_k));
                for (int k = 0; k < top_k; ++k) {
                    candidate_row[2 + k] = order[k];
                    candidate_row[2 + top_k + k] = logits[order[k]];
                }
                std::vector<llama_token_data> q;
                const int pick = llama_mtp_chain_rederive(candidate_row.data(), top_k, 1.0f, top_p, 0.0f,
                        uniforms[j], n_vocab, q);
                require(pick >= 0, "sample the sequential reference with the chain uniform");
                picks[j] = order[pick];
                token = picks[j];
                const float * next = llama_get_embeddings_nextn(reference.dft);
                std::copy(next, next + width, hidden.begin());
                std::copy(hidden.begin(), hidden.end(), expected_hidden.begin() + j * width);
            }
            common_batch batch(chained.dft);
            std::vector<float> chain_input(size_t(catchup + depth)*width);
            for (int j = 0; j < catchup + depth; ++j) {
                const int row = batch.add(j <= catchup ? token_at(7 + j) : 0, 7 + j, 0, j >= catchup);
                const float * h = j <= catchup ? seed.data() + j * width : poison.data();
                std::copy(h, h + width, chain_input.begin() + size_t(j)*width);
                require(batch.set_embd_state(row, { chain_input.data() + size_t(j)*width, 1, width }), "attach chain seed or poisoned placeholder");
            }
            llama_set_mtp_chain_sampling(chained.dft, top_k, 1.0f, top_p, 0.0f, uniforms, depth);
            llama_set_mtp_chain(chained.dft, true);
            // Later host rows are deliberately poisoned: the chain replaces
            // them with feedback. Only catch-up plus the common seed is shared
            // with the scalar input; every rendered row is still checked above.
            auto * rendered = checked_embedding_batch(batch, chain_input, width, &merged_input, catchup + 1);
            require(scalar_input == merged_input, "scalar and merged chain receive identical serialized catch-up and seed inputs");
            printf("DRAFTRW_CHAIN_INPUT catchup=%d trial=%d rows=%d scalar=%016llx merged=%016llx\n",
                    catchup, trial, catchup + 1, (unsigned long long) embedding_input_digest(scalar_input),
                    (unsigned long long) embedding_input_digest(merged_input));
            require(llama_process(chained.dft, LLAMA_PROCESS_TYPE_DECODE, rendered) == 0, "sampled Qwen4exp chain");
            const float * rows = llama_get_logits(chained.dft);
            const float * residuals = llama_get_embeddings_nextn(chained.dft);
            for (int j = 0; j < depth; ++j) {
                const float * row = rows + j * LLAMA_MTP_CHAIN_ROW(top_k);
                const float * logits = expected_logits.data() + j * n_vocab;
                std::vector<int> order(n_vocab);
                for (uint32_t k = 0; k < n_vocab; ++k) { order[k] = k; }
                std::sort(order.begin(), order.end(), [&](int a, int b) { return logits[a] > logits[b]; });
                // Qwen payloads retain backend top-k order; the legacy graph-uniform
                // reference operates on a sorted copy of those same candidates.
                std::vector<int> candidate_order(top_k), actual_ids(top_k), expected_ids(order.begin(), order.begin() + top_k);
                for (int k = 0; k < top_k; ++k) {
                    const float id = row[2 + k];
                    require(std::isfinite(id) && id >= 0 && id < n_vocab && id == std::floor(id),
                            "chain candidate IDs are valid");
                    candidate_order[k] = k;
                    actual_ids[k] = (llama_token) id;
                    require(cuda || row[2 + top_k + k] == logits[actual_ids[k]], "CPU chain candidate logits are bit-identical");
                }
                std::sort(actual_ids.begin(), actual_ids.end());
                std::sort(expected_ids.begin(), expected_ids.end());
                require(actual_ids == expected_ids, "chain top-k candidate set matches the sequential helper");
                std::sort(candidate_order.begin(), candidate_order.end(), [&](int a, int b) {
                    return row[2 + top_k + a] > row[2 + top_k + b];
                });
                std::vector<float> sorted_row(row, row + LLAMA_MTP_CHAIN_ROW(top_k));
                for (int k = 0; k < top_k; ++k) {
                    sorted_row[2 + k] = row[2 + candidate_order[k]];
                    sorted_row[2 + top_k + k] = row[2 + top_k + candidate_order[k]];
                }
                std::vector<llama_token_data> q;
                const int pick = llama_mtp_chain_rederive(sorted_row.data(), top_k, 1.0f, top_p, 0.0f, uniforms[j], n_vocab, q);
                require(pick >= 0 && (llama_token) sorted_row[2 + pick] == (llama_token) row[0],
                        "host re-derives the sampled chain token");
                require((llama_token) row[0] == picks[j], "chain conditions on the sequential sampled token");
                std::vector<float> reference_row(LLAMA_MTP_CHAIN_ROW(top_k));
                for (int k = 0; k < top_k; ++k) {
                    reference_row[2 + k] = order[k];
                    reference_row[2 + top_k + k] = logits[order[k]];
                }
                std::vector<llama_token_data> reference_q;
                const int reference_pick = llama_mtp_chain_rederive(reference_row.data(), top_k, 1.0f, top_p, 0.0f,
                        uniforms[j], n_vocab, reference_q);
                require(reference_pick >= 0 && reference_row[2 + reference_pick] == sorted_row[2 + pick],
                        "reference and chain draw the same candidate");
                require(reference_q.size() == q.size(), "chain preserves top-p support");
                double kl = 0.0, error = 0.0, norm = 0.0;
                for (size_t k = 0; k < q.size(); ++k) {
                    require(reference_q[k].id == q[k].id, "chain preserves sampled proposal IDs");
                    kl += reference_q[k].p * std::log(double(reference_q[k].p) / q[k].p);
                }
                for (size_t k = 0; k < width; ++k) {
                    const double expected = expected_hidden[j * width + k], actual = residuals[j * width + k];
                    error += (expected - actual) * (expected - actual);
                    norm += expected * expected;
                }
                const double nmse = error / std::max(norm, 1e-30);
                printf("CHAIN_KLD %s catchup=%d trial=%d step=%d kl=%.9g hidden_nmse=%.9g\n", cuda ? "GPU" : "CPU", catchup, trial, j, kl, nmse);
                require(kl <= 1e-6 && nmse <= 1e-8, "chain preserves proposal math within the rounding budget");
                require(cuda || error == 0.0, "CPU chain preserves the raw helper residual exactly");
            }
            llama_set_mtp_chain(chained.dft, false);
            llama_set_mtp_chain_sampling(chained.dft, 0, 1.0f, 1.0f, 0.0f, nullptr, 0);
        }
        require(llama_perf_context(chained.dft).n_reused > 0, "chain graph is reused across rollback and restore");
    }
    // Separate model objects engage the production common-driver chain (ctx_other then shares no KV).
    // Save before drafting so the prompt restore also covers target carry and deferred catch-up rows.
    llama_model_ptr helper(make_model(false, geometry, LLM_ARCH_QWEN4EXP, device));
    common_set_env("LLAMA_MTP_QWEN4EXP_CHAIN", "1");
    common_set_env("LLAMA_SPEC_CHAIN_SAMPLED", "1");
    common_set_env("LLAMA_SPEC_PQ", "1");
    contexts original(model.get(), config, 16, COMMON_SPECULATIVE_TYPE_DRAFT_MTP_ADAPTIVE, 16, 1, 512, helper.get());
    prefill(original, 0, 7, 0);
    const snapshot cached = save(original, 0);
    llama_pos original_pos = 7;
    const schedule expected = generate(original, 0, original_pos, 0, 3, true);
    contexts resumed(model.get(), config, 16, COMMON_SPECULATIVE_TYPE_DRAFT_MTP_ADAPTIVE, 16, 1, 512, helper.get());
    restore(resumed, cached, 0);
    llama_pos resumed_pos = 7;
    require_schedule(generate(resumed, 0, resumed_pos, 0, 3, true), expected, "sampled common chain driver resumes prompt carry and deferred catch-up");
    printf("PASS Qwen4exp %s sampled chain%s: k-pool boundaries/ranking, front-only catch-up, poisoned placeholders, nonzero uniforms/top-p, proposal KLD, raw residuals, rollback, restore, graph reuse\n", cuda ? "GPU" : "CPU", compact ? " compact TQ5/TURBO4" : "");
}

// The source head must have a row decoder for init_draft_vocab to build its compact copy.
// F32 intentionally lacks to_float, so this generated fixture uses identical F16-rounded heads.
// These owners are declared after the model owners and before all contexts: contexts die first,
// then the original pointers are restored before the F16 buffers or models can be destroyed.
struct full_head_f16_output {
    llama_model & model;
    ggml_tensor * original;
    ggml_context_ptr ctx;
    ggml_backend_buffer_ptr buffer;
    ggml_tensor * head = nullptr;

    full_head_f16_output(llama_model & model, const std::vector<ggml_fp16_t> & weights) :
        model(model), original(model.output) {
        require(original && original->type == GGML_TYPE_F32 && original->buffer &&
                original != model.tok_embd && original->ne[2] == 1 && original->ne[3] == 1 &&
                ggml_is_contiguous(original) && weights.size() == size_t(ggml_nelements(original)),
                "generated fixture has a separate allocated full F32 output head");
        require(ggml_get_type_traits(GGML_TYPE_F16)->to_float != nullptr,
                "F16 fixture source head has a real compact-row decoder");
        for (const auto & layer : model.layers) {
            require(!layer.nextn.shared_head_head, "Qwen4exp fixture compact source is model.output");
        }
        ctx.reset(ggml_init({ ggml_tensor_overhead(), nullptr, true }));
        require(ctx != nullptr, "allocate fixture F16 head metadata");
        head = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F16, original->ne[0], original->ne[1]);
        ggml_set_name(head, ggml_get_name(original));
        buffer.reset(ggml_backend_alloc_ctx_tensors_from_buft(ctx.get(), ggml_backend_buffer_get_type(original->buffer)));
        require(buffer != nullptr, "allocate fixture F16 head in original backend");
        ggml_backend_buffer_set_usage(buffer.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        ggml_backend_tensor_set(head, weights.data(), 0, ggml_nbytes(head));
        for (auto & named : model.tensors_by_name) {
            if (named.second == original) { named.second = head; }
        }
        model.output = head;
    }

    ~full_head_f16_output() {
        model.output = original;
        for (auto & named : model.tensors_by_name) {
            if (named.second == head) { named.second = original; }
        }
    }
};

struct full_head_graph_stats {
    size_t batched = 0, provisional = 0, scalar = 0;
};

static bool full_head_fixture_eval(ggml_tensor * tensor, bool ask, void * user_data) {
    const bool batched = tensor->op == GGML_OP_MUL_MAT && tensor->ne[0] == n_vocab && tensor->ne[1] == 4 &&
            std::strncmp(tensor->name, "mtp_chain_full_logits", std::strlen("mtp_chain_full_logits")) == 0;
    const bool provisional = tensor->op == GGML_OP_MUL_MAT && tensor->ne[0] == n_vocab / 2 && tensor->ne[1] == 1 &&
            tensor->src[0] && tensor->src[0]->ne[0] == n_embd && tensor->src[0]->ne[1] == n_vocab / 2 &&
            std::strstr(tensor->src[0]->name, "draft_vocab_compact") != nullptr;
    // This fixture installs an F16 full head without output scaling or LoRA, so the
    // ordinary helper projection is this exact named MUL_MAT, not a provisional head.
    const bool scalar = tensor->op == GGML_OP_MUL_MAT && tensor->ne[0] == n_vocab && tensor->ne[1] == 1 &&
            tensor->src[0] && tensor->src[0]->type == GGML_TYPE_F16 &&
            tensor->src[0]->ne[0] == n_embd && tensor->src[0]->ne[1] == n_vocab &&
            std::strcmp(tensor->name, "result_output") == 0;
    if (ask) { return batched || provisional || scalar; }
    auto & stats = *static_cast<full_head_graph_stats *>(user_data);
    stats.batched += batched;
    stats.provisional += provisional;
    stats.scalar += scalar;
    return true;
}

static void require_full_head_graph(const full_head_graph_stats & before, const full_head_graph_stats & after,
        bool cuda, const char * phase, int fault, int round, bool enabled) {
    const size_t batched = after.batched - before.batched, provisional = after.provisional - before.provisional;
    const size_t expected_batched = enabled ? 1 : 0, expected_provisional = enabled ? 3 : 0;
    if (batched != expected_batched || provisional != expected_provisional) {
        fprintf(stderr, "FULL_HEAD_GRAPH_FAILURE %s phase=%s fault=%d round=%d batched=%zu expected_batched=%zu provisional=%zu expected_provisional=%zu\n",
                cuda ? "GPU" : "CPU", phase, fault, round, batched, expected_batched, provisional, expected_provisional);
    }
    require(batched == expected_batched && provisional == expected_provisional,
            "full-head fixture executes actual batched and compact provisional projections (or explicit sequential fallback)");
}

struct full_head_round {
    llama_tokens tokens;
    std::vector<std::vector<llama_token_data>> q;
    int n_eval = 0;
    int n_p_eval = 0;
};

static common_params_sampling full_head_sampling() {
    common_params_sampling sampling;
    sampling.seed = 9127;
    sampling.temp = 1.0f;
    sampling.top_k = 10;
    sampling.top_p = 0.95f;
    sampling.min_p = 0.0f;
    sampling.min_keep = 1;
    sampling.dynatemp_range = 0.0f;
    sampling.samplers = { COMMON_SAMPLER_TYPE_TOP_K, COMMON_SAMPLER_TYPE_TOP_P,
        COMMON_SAMPLER_TYPE_MIN_P, COMMON_SAMPLER_TYPE_TEMPERATURE };
    return sampling;
}

static void prime_full_head_eval_counter(contexts & ctx) {
    // Perf counts clamp zero to one. Seed the scalar counter without touching the driver's sampler or carry.
    const auto state = save(ctx.dft, 0);
    auto * memory = llama_get_memory(ctx.dft);
    const llama_pos original_max = llama_memory_seq_pos_max(memory, 0);
    const llama_pos pos = original_max + 1;
    std::vector<float> zero(llama_model_n_embd_nextn(llama_get_model(ctx.dft)), 0.0f);
    common_batch batch(ctx.dft);
    const int row = batch.add(token_at(pos), pos, 0, true);
    require(batch.set_embd_state(row, { zero.data(), 1, zero.size() }), "attach counter-prime residual");
    require(llama_process(ctx.dft, LLAMA_PROCESS_TYPE_DECODE,
                checked_embedding_batch(batch, zero, zero.size())) == 0, "prime scalar eval counter");
    llama_synchronize(ctx.dft);
    // Empty KEEP_LAYOUT sections skip cache metadata restoration. Explicitly
    // remove the priming row before loading that empty state.
    if (original_max < 0) {
        require(llama_memory_seq_rm(memory, 0, -1, -1), "remove counter prime from originally empty helper");
    }
    require(llama_state_seq_set_data_ext(ctx.dft, state.data(), state.size(), 0,
                LLAMA_STATE_SEQ_FLAGS_KEEP_LAYOUT) == state.size(), "restore helper after counter prime");
    require(llama_memory_seq_pos_max(memory, 0) == original_max, "counter prime restores the original helper extent");
    if (auto * hybrid = dynamic_cast<llama_memory_hybrid_idx *>(memory)) {
        if (hybrid->get_mem_idx()) {
            const auto & attention = hybrid->get_mem_attn()->get_cells(0);
            const auto & indexer = hybrid->get_mem_idx()->get_cells(0);
            size_t checked = 0;
            for (uint32_t cell = 0; cell < attention.size(); ++cell) {
                if (!attention.seq_has(cell, 0)) { continue; }
                require(indexer.seq_has(cell, 0) && indexer.pos_get(cell) == attention.pos_get(cell),
                        "restored indexer mirrors occupied attention cells");
                const auto a = attention.ext_get(cell), b = indexer.ext_get(cell);
                require(a.x == b.x && a.y == b.y && a.tok == b.tok,
                        "restored indexer preserves attention M-RoPE metadata");
                ++checked;
            }
            require(original_max < 0 || checked > 0, "filled restore checks real mirrored metadata");
        }
    }
}

static full_head_round draft_full_head_round(contexts & ctx, llama_pos pos, const common_params_sampling & sampling, int depth) {
    full_head_round result;
    llama_tokens prompt;
    auto & dp = common_speculative_get_draft_params(ctx.spec, 0);
    dp = {};
    dp.drafting = true;
    dp.n_max = depth;
    dp.pos0 = pos;
    dp.id_last = token_at(pos);
    dp.prompt = &prompt;
    dp.result = &result.tokens;
    dp.result_q = &result.q;
    dp.sampling = &sampling;
    llama_synchronize(ctx.dft);
    // Suffix repair detaches its temporary backend top-k sampler and requests a scheduler reserve.
    // Drain that pending work outside chain mode: the generic reserve probes width one, whereas
    // this fixture's immutable TEST_IDS list describes the four scored rows, not reserve probes.
    // The following real draft still has to execute the audited width-four batched graph.
    require(!ctx.dft->get_cparams().mtp_chain && ctx.dft->get_cparams().mtp_chain_top_k == 0,
            "full-head fixture prepares the scheduler outside sampled chain mode");
    ctx.dft->sched_reserve();
    const auto before = llama_perf_context(ctx.dft);
    common_speculative_draft(ctx.spec);
    llama_synchronize(ctx.dft);
    const auto after = llama_perf_context(ctx.dft);
    result.n_eval = after.n_eval - before.n_eval;
    result.n_p_eval = after.n_p_eval;
    require(result.tokens.size() == (size_t) depth && result.q.size() == result.tokens.size(),
            "full-head repair fills the entire requested draft cap");
    for (size_t j = 0; j < result.q.size(); ++j) {
        double total = 0.0;
        bool selected = false;
        require(!result.q[j].empty(), "full-head draft returns exact proposal q for every step");
        for (const auto & candidate : result.q[j]) {
            require(candidate.id >= 0 && candidate.id < (llama_token) n_vocab &&
                    std::isfinite(candidate.p) && candidate.p > 0.0f, "valid full-vocabulary proposal candidate");
            total += candidate.p;
            selected = selected || candidate.id == result.tokens[j];
        }
        require(selected && std::fabs(total - 1.0) <= 1e-6, "proposal q is normalized and contains the sampled token");
    }
    return result;
}

static void finish_full_head_round(contexts & ctx, llama_pos & pos, const full_head_round & round, int accepted) {
    llama_tokens verify { token_at(pos) };
    verify.insert(verify.end(), round.tokens.begin(), round.tokens.end());
    process(ctx, verify, pos, 0);
    common_speculative_accept(ctx.spec, 0, accepted);
    pos += accepted + 1;
    require(llama_memory_seq_rm(llama_get_memory(ctx.tgt), 0, pos, -1), "full-head target rollback");
    require(llama_memory_seq_rm(llama_get_memory(ctx.dft), 0, pos, -1), "full-head helper rollback");
}

static void require_full_head_round(const full_head_round & actual, const full_head_round & expected,
        bool cuda, int fault, int round) {
    require(actual.tokens == expected.tokens, "full-head repair preserves sampled tokens and RNG continuation");
    require(actual.q.size() == expected.q.size(), "full-head repair preserves proposal row count");
    for (size_t j = 0; j < expected.q.size(); ++j) {
        float p[n_vocab] = {}, q[n_vocab] = {};
        for (const auto & candidate : expected.q[j]) { p[candidate.id] = candidate.p; }
        for (const auto & candidate : actual.q[j]) { q[candidate.id] = candidate.p; }
        double kl = 0.0, max_error = 0.0;
        for (uint32_t id = 0; id < n_vocab; ++id) {
            require((p[id] > 0.0f) == (q[id] > 0.0f), "full-head repair preserves exact top-k/top-p support");
            if (p[id] > 0.0f) { kl += p[id] * std::log(double(p[id]) / q[id]); }
            max_error = std::max(max_error, std::fabs(double(p[id]) - q[id]));
        }
        printf("FULL_HEAD_KLD %s fault=%d round=%d step=%zu kl=%.9g max_p_error=%.9g\n",
                cuda ? "GPU" : "CPU", fault, round, j, kl, max_error);
        require(std::fabs(kl) <= 1e-6 && max_error <= 1e-5, "batched full-head proposal math stays within the rounding budget");
    }
}

static void run_qwen4exp_full_head(bool cuda) {
#ifndef _WIN32
    prefill_env_restore prefill_env;
    prefill_env.set(false, false, false);
    feedback_env_restore env;
    common_set_env("LLAMA_SPEC_DEFER_CATCHUP", "0");
    common_set_env("LLAMA_MTP_DEVICE_FEEDBACK", "0");
    common_set_env("LLAMA_MTP_QSA_COMPACT", "0");
    common_set_env("LLAMA_SPEC_CHAIN_SAMPLED", "1");
    common_set_env("LLAMA_SPEC_PQ", "1");
    common_set_env("LLAMA_SPEC_DRAFT_TEMP_MULT", "1");
    common_set_env("LLAMA_MTP_CHAIN_FULL_HEAD", "1");
    common_set_env("LLAMA_MTP_CHAIN_TEST_IDS", "");
    common_set_env("LLAMA_MTP_QWEN4EXP_CHAIN", "0");
    common_set_env("LLAMA_DRAFT_VOCAB_COMPACT", "1");
    common_set_env("LLAMA_DRAFT_VOCAB_COMPACT_TYPE", "f32");
    auto * device = cuda ? ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU) : nullptr;
    require(!cuda || device, "full-head repair GPU backend is available");
    model_geometry geometry;
    geometry.kpool = 4;
    geometry.indexer_top_k = 8;
    llama_model_ptr model(make_model(false, geometry, LLM_ARCH_QWEN4EXP, device));
    llama_model_ptr helper(make_model(false, geometry, LLM_ARCH_QWEN4EXP, device));
    require(model->output && helper->output && model->output->type == GGML_TYPE_F32 &&
            helper->output->type == GGML_TYPE_F32 && ggml_nbytes(model->output) == ggml_nbytes(helper->output),
            "full-head fixture models start with matching F32 head shapes");
    std::vector<float> full_head_weights(ggml_nelements(model->output)), helper_head_weights(full_head_weights.size());
    ggml_backend_tensor_get(model->output, full_head_weights.data(), 0, ggml_nbytes(model->output));
    ggml_backend_tensor_get(helper->output, helper_head_weights.data(), 0, ggml_nbytes(helper->output));
    require(full_head_weights == helper_head_weights, "target and helper generated full-head weights match exactly");
    std::vector<ggml_fp16_t> rounded_head(full_head_weights.size());
    ggml_fp32_to_fp16_row(full_head_weights.data(), rounded_head.data(), rounded_head.size());
    full_head_f16_output model_head(*model, rounded_head), helper_head(*helper, rounded_head);
    const cache_config config { "Qwen4exp full-head repair", GGML_TYPE_Q8_0, GGML_TYPE_Q8_0 };
    const auto sampling = full_head_sampling();
    constexpr int depth = 4, prompt_size = 7, rounds = 3;
    const auto report_counter_mismatch = [cuda](const char * phase, int fault, int round,
            const full_head_round & actual, int expected_repair, int expected_prompt,
            const common_params_sampling & params, bool backend_sampling) {
        if (actual.n_eval != expected_repair || actual.n_p_eval != expected_prompt) {
            fprintf(stderr, "FULL_HEAD_COUNTER_FAILURE %s phase=%s fault=%d round=%d n_eval=%d expected_repair=%d n_p_eval=%d expected_prompt=%d backend_sampling=%d top_k=%d min_keep=%d top_p=%.9g min_p=%.9g temp=%.9g dynatemp_range=%.9g chain_optin=1 full_head=1 pq=1 sampled=1 n_seq=1 tokens=%zu q_rows=%zu\n",
                    cuda ? "GPU" : "CPU", phase, fault, round, actual.n_eval, expected_repair,
                    actual.n_p_eval, expected_prompt, int(backend_sampling), params.top_k, params.min_keep,
                    double(params.top_p), double(params.min_p), double(params.temp), double(params.dynatemp_range),
                    actual.tokens.size(), actual.q.size());
        }
    };
    // Materialize a filled helper, then restore it without changing its saved
    // M-RoPE positions. The raw-key indexer has RoPE disabled internally.
    {
        contexts roundtrip(model.get(), config, 16, COMMON_SPECULATIVE_TYPE_DRAFT_MTP, 16, 1, 512, helper.get(), "none");
        prefill(roundtrip, 0, prompt_size, 0);
        (void) draft_full_head_round(roundtrip, prompt_size, sampling, depth);
        prime_full_head_eval_counter(roundtrip);
        printf("FULL_HEAD_RESTORE_MROPE %s filled=1 metadata=exact\n", cuda ? "GPU" : "CPU");
    }
    const int accepted[rounds] = { depth, 1, depth };
    std::vector<full_head_round> expected;
    // Prime every helper while empty, before prefill or prompt restore. Priming
    // a filled seven-row context completes an indexer pool and changes cache
    // history, while the chain context still has its prompt deferred.
    {
        contexts reference(model.get(), config, 16, COMMON_SPECULATIVE_TYPE_DRAFT_MTP, 16, 1, 512, helper.get(), "none");
        prime_full_head_eval_counter(reference);
        prefill(reference, 0, prompt_size, 0);
        llama_pos pos = prompt_size;
        for (int round = 0; round < rounds; ++round) {
            expected.push_back(draft_full_head_round(reference, pos, sampling, depth));
            finish_full_head_round(reference, pos, expected.back(), accepted[round]);
        }
    }

    // Exclude every reference draw and scramble map positions to expose mapped IDs and renormalized q.
    const auto close_file = [](FILE * file) { fclose(file); };
    std::unique_ptr<FILE, decltype(close_file)> map(tmpfile(), close_file);
    require(map != nullptr, "create provisional vocabulary fixture");
    std::vector<llama_token> map_ids;
    for (int id = n_vocab - 1; id >= 0 && map_ids.size() < n_vocab / 2; --id) {
        bool drawn = false;
        for (const auto & round : expected) {
            drawn = drawn || std::find(round.tokens.begin(), round.tokens.end(), id) != round.tokens.end();
        }
        if (!drawn) { map_ids.push_back(id); }
    }
    require(map_ids.size() == n_vocab / 2, "fixture has enough unused tokens for its provisional map");
    fprintf(map.get(), "llama-mtp-vocab-v1 %u %zu\n", n_vocab, map_ids.size());
    for (llama_token id : map_ids) { fprintf(map.get(), "%d\n", id); }
    require(fflush(map.get()) == 0, "flush provisional vocabulary fixture");
    const std::string map_path = "/proc/self/fd/" + std::to_string(fileno(map.get()));
    const auto in_map = [&](llama_token id) { return std::find(map_ids.begin(), map_ids.end(), id) != map_ids.end(); };
    require(!in_map(expected[0].tokens[0]), "fixture full-head sample lies outside the provisional map");

    // -2 uses the actual mapped provisional sampler; -1 forces a matching prefix; 0..3 force each first mismatch.
    for (int fault : { -2, -1, 0, 1, 2, 3 }) {
        std::string ids;
        if (fault != -2) {
            for (int j = 0; j < depth; ++j) {
                const llama_token id = j == fault ? (expected[0].tokens[j] + 1) % n_vocab : expected[0].tokens[j];
                if (j) { ids += ','; }
                ids += std::to_string(id);
            }
        }
        common_set_env("LLAMA_MTP_CHAIN_TEST_IDS", ids);
        common_set_env("LLAMA_MTP_QWEN4EXP_CHAIN", "1");
        const size_t maps_before = half_vocab_maps, compact_before = half_vocab_compact_heads;
        full_head_graph_stats graph_stats;
        contexts candidate(model.get(), config, 16, COMMON_SPECULATIVE_TYPE_DRAFT_MTP, 16, 1, 512,
                helper.get(), map_path.c_str(), true, full_head_fixture_eval, &graph_stats);
        require(half_vocab_maps == maps_before + 1, "candidate really loaded the provisional map");
        require(half_vocab_compact_heads == compact_before + 1, "candidate really created its resident compact head");
        prime_full_head_eval_counter(candidate);
        prefill(candidate, 0, prompt_size, 0);
        const snapshot cached = save(candidate, 0);
        llama_pos pos = prompt_size;
        for (int round = 0; round < rounds; ++round) {
            const auto graph_before = graph_stats;
            const auto actual = draft_full_head_round(candidate, pos, sampling, depth);
            require_full_head_round(actual, expected[round], cuda, fault, round);
            require(std::none_of(actual.tokens.begin(), actual.tokens.end(), in_map),
                    "sequential suffix repair samples outside the loaded provisional map");
            if (round == 0) {
                const int repair = fault == -1 ? 0 : depth - (fault == -2 ? 0 : fault) - 1;
                report_counter_mismatch("candidate", fault, round, actual, repair, prompt_size + depth, sampling, true);
                require_full_head_graph(graph_before, graph_stats, cuda, "candidate", fault, round, true);
                require(actual.n_eval == repair, "forced first mismatch performs exactly the required scalar suffix repairs");
                // All seven prompt rows are deferred, including pos0 with its zero pending_h carry.
                // Only the hidden copy is shifted; the final target hidden separately feeds query zero.
                // The absolute counter avoids the API's zero-to-one prompt clamp: seven plus four = eleven.
                require(actual.n_p_eval == prompt_size + depth, "full-head driver ran the multi-row chain with all deferred prompt rows");
                require(!in_map(actual.tokens[0]), "loaded map does not truncate full-head proposals or repaired draws");
                printf("FULL_HEAD_REPAIR %s fault=%d scalar_steps=%d chain_tokens=%d\n",
                        cuda ? "GPU" : "CPU", fault, actual.n_eval, actual.n_p_eval);
            } else {
                require_full_head_graph(graph_before, graph_stats, cuda, "candidate", fault, round, true);
            }
            finish_full_head_round(candidate, pos, actual, accepted[round]);
        }

        if (fault == 0) {
            const size_t compact_before = half_vocab_compact_heads;
            full_head_graph_stats resumed_stats;
            contexts resumed(model.get(), config, 16, COMMON_SPECULATIVE_TYPE_DRAFT_MTP, 16, 1, 512,
                    helper.get(), map_path.c_str(), true, full_head_fixture_eval, &resumed_stats);
            require(half_vocab_compact_heads == compact_before + 1, "restored candidate really created its resident compact head");
            prime_full_head_eval_counter(resumed);
            restore(resumed, cached, 0);
            llama_pos resumed_pos = prompt_size;
            for (int round = 0; round < rounds; ++round) {
                const auto graph_before = resumed_stats;
                const auto actual = draft_full_head_round(resumed, resumed_pos, sampling, depth);
                require_full_head_round(actual, expected[round], cuda, fault, round);
                if (round == 0) {
                    report_counter_mismatch("restored", fault, round, actual, depth - 1, prompt_size + depth, sampling, true);
                    require_full_head_graph(graph_before, resumed_stats, cuda, "restored", fault, round, true);
                    require(actual.n_eval == depth - 1 && actual.n_p_eval == prompt_size + depth,
                            "fresh prompt restore retains the real chain, catch-up, and suffix-repair paths");
                } else {
                    require_full_head_graph(graph_before, resumed_stats, cuda, "restored", fault, round, true);
                }
                finish_full_head_round(resumed, resumed_pos, actual, accepted[round]);
            }
        }
    }

    // Unsupported sampler shapes or caps above LLAMA_MTP_QWEN4EXP_CHAIN_MAX must keep full-head sequential fallback despite the loaded map.
    for (int unsupported : { 0, 1, 2, 3 }) {
        auto fallback_sampling = sampling;
        if (unsupported == 0) { fallback_sampling.min_keep = 2; }
        if (unsupported == 1) { fallback_sampling.top_k = 5; }
        const bool backend_sampling = unsupported != 2;
        const int case_depth = unsupported == 3 ? LLAMA_MTP_QWEN4EXP_CHAIN_MAX + 1 : depth;
        std::vector<full_head_round> fallback_expected;
        common_set_env("LLAMA_MTP_CHAIN_TEST_IDS", "");
        common_set_env("LLAMA_MTP_QWEN4EXP_CHAIN", "0");
        {
            contexts reference(model.get(), config, 16, COMMON_SPECULATIVE_TYPE_DRAFT_MTP, 16, 1, 512,
                    helper.get(), "none", backend_sampling, nullptr, nullptr, case_depth);
            prime_full_head_eval_counter(reference);
            prefill(reference, 0, prompt_size, 0);
            llama_pos pos = prompt_size;
            for (int round = 0; round < rounds; ++round) {
                const int case_accepted = unsupported == 3 ? std::max(accepted[round], case_depth - 3) : accepted[round];
                fallback_expected.push_back(draft_full_head_round(reference, pos, fallback_sampling, case_depth));
                finish_full_head_round(reference, pos, fallback_expected.back(), case_accepted);
            }
        }
        common_set_env("LLAMA_MTP_QWEN4EXP_CHAIN", "1");
        {
            const size_t maps_before = half_vocab_maps, compact_before = half_vocab_compact_heads;
            full_head_graph_stats fallback_stats;
            contexts fallback(model.get(), config, 16, COMMON_SPECULATIVE_TYPE_DRAFT_MTP, 16, 1, 512,
                    helper.get(), map_path.c_str(), backend_sampling, full_head_fixture_eval, &fallback_stats, case_depth);
            require(half_vocab_maps == maps_before + 1, "fallback really loaded the provisional map");
            require(half_vocab_compact_heads == compact_before + 1, "fallback really created its resident compact head");
            prime_full_head_eval_counter(fallback);
            prefill(fallback, 0, prompt_size, 0);
            llama_pos pos = prompt_size;
            int scalar_eval_work = 0, reference_scalar_eval_work = 0;
            for (int round = 0; round < rounds; ++round) {
                const auto graph_before = fallback_stats;
                const auto actual = draft_full_head_round(fallback, pos, fallback_sampling, case_depth);
                require_full_head_round(actual, fallback_expected[round], cuda, -3 - unsupported, round);
                // Widths up to LLAMA_MTP_QWEN4EXP_CHAIN_MAX enter chain mode and defer the seven prompt rows.
                // Rejecting the sampler flushes those rows, then queues query zero before
                // llama_synchronize(): the perf API classifies the combined eight rows as
                // prompt work. The other three scalar queries count as n_eval. This one-row
                // reclassification persists in the absolute prompt count on later rounds.
                // Caps above LLAMA_MTP_QWEN4EXP_CHAIN_MAX are rejected by the constructor, so they never defer the prompt.
                const bool deferred_prompt = unsupported != 3;
                const int expected_scalar = case_depth - int(deferred_prompt && round == 0);
                const int expected_prompt = fallback_expected[round].n_p_eval + int(deferred_prompt);
                report_counter_mismatch("fallback", -3 - unsupported, round, actual, expected_scalar,
                        expected_prompt, fallback_sampling, backend_sampling);
                require_full_head_graph(graph_before, fallback_stats, cuda, "fallback", -3 - unsupported, round, false);
                const size_t scalar_steps = fallback_stats.scalar - graph_before.scalar;
                if (scalar_steps != size_t(case_depth)) {
                    fprintf(stderr, "FULL_HEAD_SCALAR_GRAPH_FAILURE %s fault=%d round=%d scalar=%zu expected=%d\n",
                            cuda ? "GPU" : "CPU", -3 - unsupported, round, scalar_steps, case_depth);
                }
                require(scalar_steps == size_t(case_depth),
                        "unsupported sampled request or cap executes every actual full-head scalar projection");
                require(actual.n_eval == expected_scalar && actual.n_p_eval == expected_prompt,
                        "sequential fallback accounts for exactly the deferred prompt and scalar queries");
                require(fallback_expected[round].n_eval == case_depth,
                        "unmapped sequential reference accounts for every scalar query");
                scalar_eval_work += actual.n_eval;
                reference_scalar_eval_work += fallback_expected[round].n_eval;
                require(scalar_eval_work + actual.n_p_eval ==
                        reference_scalar_eval_work + fallback_expected[round].n_p_eval,
                        "fallback and reference perform identical cumulative prompt plus scalar work");
                printf("FULL_HEAD_FALLBACK %s unsupported=%d round=%d scalar_projections=%zu n_eval=%d n_p_eval=%d cumulative_work=%d\n",
                        cuda ? "GPU" : "CPU", unsupported, round, scalar_steps, actual.n_eval, actual.n_p_eval,
                        scalar_eval_work + actual.n_p_eval);
                const int case_accepted = unsupported == 3 ? std::max(accepted[round], case_depth - 3) : accepted[round];
                finish_full_head_round(fallback, pos, actual, case_accepted);
            }
        }
    }
    printf("PASS Qwen4exp %s batched full head: full-vocabulary q/KLD, actual mapped guesses, every repair depth, token identity, RNG continuation, deferred catch-up, partial rejection, fresh prompt restore\n", cuda ? "GPU" : "CPU");
#else
    (void) cuda;
    require(false, "full-head fixture requires /proc/self/fd for its temporary vocabulary map");
#endif
}

static void run_prefill_identity(llama_model * model, const cache_config & config, uint32_t parallel = 2, bool borrow = true) {
    const size_t releases_before = scratch_releases;
    const uint32_t context_per_seq = borrow ? 4096 : 512;
    prefill_env_restore env;

    env.set(false, false, false);
    contexts reference(model, config, 128, COMMON_SPECULATIVE_TYPE_DRAFT_MTP_ADAPTIVE, 32, parallel, context_per_seq);
    env.set(true, false, false);
    contexts coalesced(model, config, 128, COMMON_SPECULATIVE_TYPE_DRAFT_MTP_ADAPTIVE, 32, parallel, context_per_seq);
    env.set(false, true, false);
    contexts asynchronous(model, config, 128, COMMON_SPECULATIVE_TYPE_DRAFT_MTP_ADAPTIVE, 32, parallel, context_per_seq);
    env.set(false, false, true);
    contexts device(model, config, 128, COMMON_SPECULATIVE_TYPE_DRAFT_MTP_ADAPTIVE, 32, parallel, context_per_seq);
    env.set(false, true, true);
    contexts combined(model, config, 128, COMMON_SPECULATIVE_TYPE_DRAFT_MTP_ADAPTIVE, 32, parallel, context_per_seq);
    env.set(false, false, false, true, false);
    contexts tight(model, config, 128, COMMON_SPECULATIVE_TYPE_DRAFT_MTP_ADAPTIVE, 32, parallel, context_per_seq);
    env.set(false, false, false, false, true);
    contexts scratch(model, config, 128, COMMON_SPECULATIVE_TYPE_DRAFT_MTP_ADAPTIVE, 32, parallel, context_per_seq);
    env.set(false, false, false, true, true);
    contexts tight_scratch(model, config, 128, COMMON_SPECULATIVE_TYPE_DRAFT_MTP_ADAPTIVE, 32, parallel, context_per_seq);

    struct arm {
        const char * name;
        contexts * ctx;
        bool overlap, async, device;
        bool tight = false, scratch = false;
        size_t borrowed = 0;
        size_t fallbacks = 0;
    };
    std::vector<arm> arms {
        { "legacy", &reference, false, false, false },
        { "overlap", &coalesced, true, false, false },
        { "async", &asynchronous, false, true, false },
        { "device", &device, false, false, true },
        { "async+device", &combined, false, true, true },
        { "tight", &tight, false, false, false, true, false },
        { "scratch", &scratch, false, false, false, false, true },
        { "tight+scratch", &tight_scratch, false, false, false, true, true },
    };
    auto check = [](bool condition, const arm & variant, const char * message) {
        if (!condition) {
            throw std::runtime_error(std::string(variant.name) + ": " + message);
        }
    };
    auto check_state = [&](llama_seq_id seq) {
        const snapshot a = save(reference, seq);
        for (size_t i = 1; i < arms.size(); ++i) {
            const auto & variant = arms[i];
            const snapshot b = save(*variant.ctx, seq);
            check(a.tgt == b.tgt, variant, "target state is bit-identical");
            check(a.dft == b.dft, variant, "drafter KV is bit-identical");
            check(a.spec == b.spec, variant, "carry and deferred state is bit-identical");
        }
    };
    auto process_all = [&](common_batch & batch) {
        for (auto & variant : arms) {
            env.set(variant.overlap, variant.async, variant.device, variant.tight, variant.scratch);
            common_batch input(variant.ctx->tgt);
            input.tokens = batch.tokens;
            require(llama_process(variant.ctx->tgt, LLAMA_PROCESS_TYPE_DECODE, input.get()) == 0, "identity target decode");
            const size_t borrowed_before = scratch_borrows;
            const size_t fallbacks_before = scratch_fallbacks;
            require(common_speculative_process(variant.ctx->spec, input), "identity MTP process");
            variant.borrowed += scratch_borrows - borrowed_before;
            variant.fallbacks += scratch_fallbacks - fallbacks_before;
        }
        if (std::any_of(batch.tokens.begin(), batch.tokens.end(), [](const common_batch::token & t) { return t.output; })) {
            for (size_t i = 1; i < arms.size(); ++i) {
                check(std::memcmp(llama_get_logits_ith(reference.tgt, -1), llama_get_logits_ith(arms[i].ctx->tgt, -1),
                            n_vocab * sizeof(float)) == 0, arms[i], "target logits are bit-identical");
            }
        }
    };

    std::vector<llama_pos> pos(parallel, 0);
    // Cross target/draft ubatches and the deferred-row limit, including one-token prompt tails.
    for (int width : { 128, 67, 3, 1, 127 }) {
        for (llama_seq_id seq = 0; seq < (llama_seq_id) parallel; ++seq) {
            common_batch batch(reference.tgt);
            for (int i = 0; i < width; ++i) {
                batch.add(token_at(pos[seq]), pos[seq], seq, width != 128 && i == width - 1);
                ++pos[seq];
            }
            process_all(batch);
            if (width == 128 && seq == 0) {
                snapshot copied_reference;
                for (const auto & variant : arms) {
                    env.set(variant.overlap, variant.async, variant.device, variant.tight, variant.scratch);
                    auto & ctx = *variant.ctx;
                    const snapshot source = save(ctx, 0), empty = save(ctx, 1);
                    const size_t releases = scratch_releases;
                    llama_memory_seq_cp(llama_get_memory(ctx.tgt), 0, 1, -1, -1);
                    llama_memory_seq_cp(llama_get_memory(ctx.dft), 0, 1, -1, -1);
                    check(!borrow || !variant.scratch || scratch_releases > releases, variant, "sequence copy released borrowed KV scratch");
                    ctx.tgt->memory_update(false);
                    ctx.dft->memory_update(false);
                    require(common_speculative_restore_state(ctx.spec, 1, source.spec), "copy MTP host state");
                    const snapshot copied = save(ctx, 1), unchanged = save(ctx, 0);
                    if (variant.ctx == &reference) {
                        copied_reference = copied;
                    }
                    check(copied.tgt == copied_reference.tgt && copied.dft == copied_reference.dft && copied.spec == source.spec,
                            variant, "copied target, draft KV and host state match the legacy sequence copy");
                    check(llama_memory_seq_pos_max(llama_get_memory(ctx.tgt), 0) == llama_memory_seq_pos_max(llama_get_memory(ctx.tgt), 1) &&
                            llama_memory_seq_pos_max(llama_get_memory(ctx.dft), 0) == llama_memory_seq_pos_max(llama_get_memory(ctx.dft), 1),
                            variant, "sequence copy preserves target and draft positions");
                    check(unchanged.tgt == source.tgt && unchanged.dft == source.dft && unchanged.spec == source.spec,
                            variant, "sequence copy preserves the source slot");
                    require(llama_memory_seq_rm(llama_get_memory(ctx.tgt), 1, -1, -1), "clear copied target sequence");
                    require(llama_memory_seq_rm(llama_get_memory(ctx.dft), 1, -1, -1), "clear copied draft sequence");
                    require(common_speculative_restore_state(ctx.spec, 1, empty.spec), "restore empty copied MTP slot");
                }
                check_state(0);
                check_state(1);
            }
            for (llama_seq_id check_seq = 0; check_seq < (llama_seq_id) parallel; ++check_seq) {
                check_state(check_seq);
            }
        }
    }

    // Unequal sequence spans exercise dense-row reordering with sparse logits.
    common_batch batch(reference.tgt);
    for (llama_seq_id seq : { 1, 0 }) {
        const int width = seq == 1 ? 17 : 80;
        for (int i = 0; i < width; ++i) {
            batch.add(token_at(pos[seq]), pos[seq], seq, i == width - 1);
            ++pos[seq];
        }
    }
    process_all(batch);
    check_state(0);
    check_state(1);
    for (const auto & variant : arms) {
        if (variant.scratch) {
            // Applied-batch plans can fit short tails even in the small cache.
            // That case must either decline all loans or exercise the real
            // retry when a subsequent graph outgrows its borrowed chunks.
            check(borrow ? variant.borrowed > 0 : (variant.borrowed == 0 || variant.fallbacks > 0),
                    variant, "prefill exercised the expected KV scratch loan or fallback");
        }
    }

    std::vector<snapshot> cached;
    for (const auto & variant : arms) {
        cached.push_back(save(*variant.ctx, 0));
    }
    std::vector<schedule> expected(parallel);
    for (llama_seq_id seq = 0; seq < (llama_seq_id) parallel; ++seq) {
        for (size_t i = 0; i < arms.size(); ++i) {
            const auto & variant = arms[i];
            env.set(variant.overlap, variant.async, variant.device, variant.tight, variant.scratch);
            common_speculative_begin(variant.ctx->spec, seq, llama_tokens(pos[seq], 0));
            llama_pos pos_got = pos[seq];
            const schedule got = generate(*variant.ctx, seq, pos_got, 0, 8);
            if (i == 0) {
                expected[seq] = got;
            } else {
                require_schedule(got, expected[seq], variant.name);
            }
        }
        check_state(seq);
    }
    require(!borrow || scratch_releases > releases_before, "generation released borrowed KV scratch");
    for (size_t i = 1; i < arms.size(); ++i) {
        const auto & variant = arms[i];
        env.set(false, false, false);
        contexts resumed(model, config, 128, COMMON_SPECULATIVE_TYPE_DRAFT_MTP_ADAPTIVE, 32, parallel, context_per_seq);
        restore(resumed, cached[i], 1);
        common_speculative_begin(resumed.spec, 1, llama_tokens(pos[0], 0));
        llama_pos pos_restored = pos[0];
        require_schedule(generate(resumed, 1, pos_restored, 0, 8), expected[0], "optimized prompt snapshot restores with switches off into another sequence");
        env.set(variant.overlap, variant.async, variant.device, variant.tight, variant.scratch);
        contexts resumed_on(model, config, 128, COMMON_SPECULATIVE_TYPE_DRAFT_MTP_ADAPTIVE, 32, parallel, context_per_seq);
        restore(resumed_on, cached[0], 1);
        common_speculative_begin(resumed_on.spec, 1, llama_tokens(pos[0], 0));
        pos_restored = pos[0];
        require_schedule(generate(resumed_on, 1, pos_restored, 0, 8), expected[0], "legacy prompt snapshot restores with switch on into another sequence");
    }

    // Reuse one slot at position zero while another slot retains its generated target state.
    std::vector<snapshot> other;
    for (const auto & variant : arms) {
        other.push_back(save(*variant.ctx, 1));
        require(llama_memory_seq_rm(llama_get_memory(variant.ctx->tgt), 0, -1, -1), "clear restarted target sequence");
        require(llama_memory_seq_rm(llama_get_memory(variant.ctx->dft), 0, -1, -1), "clear restarted draft sequence");
    }
    llama_pos restarted = 0;
    for (int width : { 128, 3 }) {
        common_batch input(reference.tgt);
        for (int i = 0; i < width; ++i) {
            input.add(token_at(restarted), restarted, 0, i == width - 1);
            ++restarted;
        }
        process_all(input);
        check_state(0);
        check_state(1);
    }
    for (size_t i = 0; i < other.size(); ++i) {
        check(save(arms[i].ctx->tgt, 1) == other[i].tgt, arms[i], "restarted slot preserves the other target sequence");
    }
    printf("PASS %s (%u slots, scratch %s): overlap, async, device, async+device, tight, scratch and tight+scratch match legacy target, draft KV, carry, deferred rows, logits and %u draft rounds; seq_cp, cross-switch cache restore and slot restart\n", config.name, parallel, borrow ? "loan" : "small-cache fallback", parallel * 8);
}



// Diagnose the real architecture's KV-only + output call versus a merged
// catch-up/output call, with identical teacher inputs and hidden rows. This
// measures arithmetic drift separately from stochastic trajectory divergence.
static void run_qwen4exp_defer_math(bool cuda = false, const char * model_path = nullptr) {
    model_geometry geometry;
    geometry.kpool = 4;
    geometry.indexer_top_k = 8;
    auto * device = cuda ? ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU) : nullptr;
    require(!cuda || device, "defer arithmetic GPU backend is available");
    auto mp = llama_model_default_params();
    ggml_backend_dev_t devices[] = { device, nullptr };
    mp.devices = devices;
    mp.n_gpu_layers = cuda ? 999 : 0;
    mp.load_mtp = true;
    llama_model_ptr model(model_path ? llama_model_load_from_file(model_path, mp) :
            make_model(false, geometry, LLM_ARCH_QWEN4EXP, device));
    require(model && model->arch == LLM_ARCH_QWEN4EXP && model->hparams.n_layer_nextn == 1,
            "defer arithmetic model is single-head Qwen4exp");
    const int vocab_size = llama_vocab_n_tokens(llama_model_get_vocab(model.get()));
    printf("BOOKKEEP_DEFER_MATH_MODEL projection=%s head=%s embedding_width=%d model=%s\n",
            ggml_type_name(model->layers[model->hparams.n_layer()].nextn.eh_proj->type),
            ggml_type_name(model->output->type), llama_model_n_embd_nextn(model.get()),
            model_path ? model_path : "generated_f32");
    const char * f16_kv_env = std::getenv("LLAMA_BOOKKEEP_DEFER_F16_KV");
    const bool f16_kv = !model_path || (f16_kv_env && std::strcmp(f16_kv_env, "1") == 0);
    auto make_context = [&]() {
        auto cp = llama_context_default_params();
        cp.ctx_type = LLAMA_CONTEXT_TYPE_MTP;
        cp.n_ctx = 128;
        cp.n_batch = cp.n_ubatch = 8;
        cp.n_seq_max = 1;
        cp.n_threads = cp.n_threads_batch = 2;
        cp.offload_kqv = cuda;
        cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        cp.type_k = f16_kv ? GGML_TYPE_F16 : GGML_TYPE_TQ5_0;
        cp.type_v = f16_kv ? GGML_TYPE_F16 : GGML_TYPE_TURBO4_0;
        llama_context_ptr ctx(llama_init_from_model(model.get(), cp));
        require(ctx != nullptr, "create defer arithmetic helper");
        llama_set_embeddings_nextn(ctx.get(), true, true);
        return ctx;
    };
    auto reference = make_context();
    auto merged = make_context();
    uint64_t teacher_digest[2] = { UINT64_C(14695981039346656037), UINT64_C(14695981039346656037) };
    const size_t width = llama_model_n_embd_nextn(model.get());
    auto decode = [&](llama_context * ctx, llama_pos from, int count, bool output) {
        common_batch batch(ctx);
        // common_batch borrows each embedding until get()/decode. Retain a
        // distinct stable row per logical position, identical across batchings.
        std::vector<float> hidden(width * count);
        for (int i = 0; i < count; ++i) {
            const auto pos = from + i;
            float * row_hidden = hidden.data() + width * i;
            for (size_t j = 0; j < width; ++j) {
                row_hidden[j] = float((int) ((j + pos) % 19) - 9) / 19.0f;
            }
            const int row = batch.add(token_at(pos), pos, 0, output && i == count - 1);
            require(batch.set_embd_state(row, { row_hidden, 1, width }), "attach defer arithmetic teacher row");
        }
        auto * rendered = batch.get();
        const int index = ctx == reference.get() ? 0 : 1;
        require(ctx == reference.get() || ctx == merged.get(), "known teacher context");
        teacher_digest[index] = check_teacher_batch(*rendered, width, teacher_digest[index]);
        require(llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, rendered) == 0, "defer arithmetic decode");
        require(count > 0 && count <= 8, "bounded teacher batch width");
        if (!output) {
            llama_synchronize(ctx);
            return std::vector<float>();
        }
        const auto * logits = llama_get_logits_ith(ctx, -1);
        require(logits != nullptr, "defer arithmetic output row");
        return std::vector<float>(logits, logits + vocab_size);
    };
    llama_pos pos = 0;
    while (pos < 37) {
        const int count = std::min(8, 37 - pos);
        decode(reference.get(), pos, count, false);
        decode(merged.get(), pos, count, false);
        pos += count;
    }
    size_t rows = 0, exact_rows = 0, exact_states = 0, same_top1 = 0;
    double sum_kld = 0, max_kld = 0, max_logit_error = 0;
    auto compare = [&](const std::vector<float> & a, const std::vector<float> & b) {
        require(a.size() == (size_t) vocab_size && b.size() == (size_t) vocab_size, "complete defer arithmetic distributions");
        const double amax = *std::max_element(a.begin(), a.end());
        const double bmax = *std::max_element(b.begin(), b.end());
        double az = 0, bz = 0;
        for (size_t i = 0; i < a.size(); ++i) {
            require(std::isfinite(a[i]) && std::isfinite(b[i]), "finite defer arithmetic logits");
            az += std::exp(double(a[i]) - amax);
            bz += std::exp(double(b[i]) - bmax);
            max_logit_error = std::max(max_logit_error, std::abs(double(a[i]) - b[i]));
        }
        double kld = 0;
        for (size_t i = 0; i < a.size(); ++i) {
            const double logp = double(a[i]) - amax - std::log(az);
            const double logq = double(b[i]) - bmax - std::log(bz);
            kld += std::exp(logp)*(logp - logq);
        }
        require(std::isfinite(kld) && kld >= -1e-12, "finite nonnegative defer arithmetic KLD");
        kld = std::max(0.0, kld);
        sum_kld += kld;
        max_kld = std::max(max_kld, kld);
        exact_rows += std::memcmp(a.data(), b.data(), a.size()*sizeof(float)) == 0;
        same_top1 += std::max_element(a.begin(), a.end()) - a.begin() ==
                     std::max_element(b.begin(), b.end()) - b.begin();
        printf("BOOKKEEP_DEFER_MATH_ROW row=%zu kld=%.17g\n", rows, kld);
        ++rows;
    };
    for (int accepted : { 0, 1, 3, 4, 2, 0, 4, 1, 3, 2, 0, 4 }) {
        if (accepted > 0) { decode(reference.get(), pos, accepted, false); }
        compare(decode(reference.get(), pos + accepted, 1, true), decode(merged.get(), pos, accepted + 1, true));
        pos += accepted + 1;
        require(llama_memory_seq_pos_max(llama_get_memory(reference.get()), 0) == pos - 1 &&
                llama_memory_seq_pos_max(llama_get_memory(merged.get()), 0) == pos - 1,
                "defer arithmetic committed positions match");
        exact_states += save(reference.get(), 0) == save(merged.get(), 0);
        // Continue at identical teacher inputs to expose accumulated cache drift.
        compare(decode(reference.get(), pos, 1, true), decode(merged.get(), pos, 1, true));
        ++pos;
    }
    require(rows == 24, "nonempty complete defer arithmetic cell");
    require(teacher_digest[0] == teacher_digest[1], "separate and merged serialized teacher transcripts are identical");
    printf("BOOKKEEP_DEFER_INPUTS separate=%016llx merged=%016llx identical=1\n",
            (unsigned long long) teacher_digest[0], (unsigned long long) teacher_digest[1]);
    printf("BOOKKEEP_DEFER_MATH architecture=qwen4exp backend=%s dtype=%s kv=%s rows=%zu exact_rows=%zu exact_states=%zu/12 vocab=%d top1_equal=%zu/24 mean_kld=%.17g max_kld=%.17g max_logit_error=%.17g teacher=deterministic_synthetic quality_review_required=1\n",
            cuda ? "CUDA" : "CPU", model_path ? "GGUF" : "F32", f16_kv ? "F16" : "TQ5_0/TURBO4_0",
            rows, exact_rows, exact_states, vocab_size, same_top1, sum_kld/rows, max_kld, max_logit_error);
}

static void run_case(llama_model * model, const cache_config & config, bool deferred) {
    contexts reference(model, config);
    const llama_pos boundary = 512 + (deferred ? 3 : 0);
    const llama_pos prompt_end = boundary + (deferred ? 5 : 128);
    prefill(reference, 0, boundary, 0);
    const snapshot prefix = save(reference, 0);
    prefill(reference, boundary, prompt_end, 0);
    const snapshot prompt = save(reference, 0);
    common_speculative_begin(reference.spec, 0, llama_tokens(prompt_end, 0));
    llama_pos pos_ref = prompt_end;
    const schedule expected = generate(reference, 0, pos_ref, 0, 8);
    const snapshot middle = save(reference, 0);
    const llama_pos middle_pos = pos_ref;
    const schedule expected_tail = generate(reference, 0, pos_ref, 8, 8);
    require(std::find(expected.widths.begin(), expected.widths.end(), 3) != expected.widths.end() &&
            std::find(expected.widths.begin(), expected.widths.end(), 4) != expected.widths.end(), "schedule exercises adaptive climb");

    contexts resumed(model, config);
    std::vector<uint8_t> cold;
    require(common_speculative_get_state(resumed.spec, 0, cold), "save empty sequence state");
    prefill(resumed, 0, 259, 0);
    std::vector<uint8_t> other_before, other_after;
    require(common_speculative_get_state(resumed.spec, 0, other_before), "save other sequence carry");
    restore(resumed, prefix, 1);
    require(common_speculative_get_state(resumed.spec, 0, other_after) && other_before == other_after, "restore preserves another sequence carry and deferred rows");
    // Clear the other sequence after checking isolation, so its deferred rows cannot change the draft batch shape.
    require(llama_memory_seq_rm(llama_get_memory(resumed.tgt), 0, -1, -1), "clear other target sequence");
    require(llama_memory_seq_rm(llama_get_memory(resumed.dft), 0, -1, -1), "clear other draft sequence");
    require(common_speculative_restore_state(resumed.spec, 0, cold), "restore empty sequence state");
    prefill(resumed, boundary, prompt_end, 1);
    common_speculative_begin(resumed.spec, 1, llama_tokens(prompt_end, 0));
    llama_pos pos_got = prompt_end;
    require_schedule(generate(resumed, 1, pos_got, 0, 8), expected, "prefill restore draft tokens and round widths");

    contexts cached_prompt(model, config);
    restore(cached_prompt, prompt, 1);
    common_speculative_begin(cached_prompt.spec, 1, llama_tokens(prompt_end, 0));
    pos_got = prompt_end;
    require_schedule(generate(cached_prompt, 1, pos_got, 0, 8), expected, "complete prompt restore draft tokens and round widths");

    contexts continued(model, config);
    restore(continued, middle, 1);
    pos_got = middle_pos;
    require_schedule(generate(continued, 1, pos_got, 8, 8), expected_tail, "generation restore draft tokens and adaptive round widths");
    printf("PASS %s: %s, fresh driver and sequence 0 -> 1, 24 matching draft rounds\n", config.name, deferred ? "deferred carry" : "batch carry");
}

// An image chunk is decoded by the target only: the MTP driver skips embedding batches. positions as mtmd builds them for M-RoPE
static void decode_image(contexts & ctx, llama_pos p0, int nx, int ny, llama_seq_id seq) {
    const int n = nx*ny;
    std::vector<float> embd((size_t) n*n_embd);
    std::mt19937 rng(1);
    std::normal_distribution<float> dist(0.0f, 0.1f);
    for (auto & value : embd) {
        value = dist(rng);
    }
    common_batch batch(ctx.tgt);
    for (int i = 0; i < n; ++i) {
        const llama_pos pos[GGML_MROPE_SECTIONS] = { p0, p0 + i/nx, p0 + i%nx, 0 };
        batch.add_embd({ embd.data() + (size_t) i*n_embd, 1, (size_t) n_embd }, pos, seq, false);
    }
    require(llama_process(ctx.tgt, LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0, "target image decode");
    require(common_speculative_process(ctx.spec, batch), "MTP process skips the image");
}

// The draft cache has no rows for the image, so its first text row after the image sits far ahead of its last cell (position
// 3, then 12 here). An SJ-KVaRN draft cache (--spec-draft-sjkvarn) has to take that row, draft, save and restore. The target keeps
// refusing a row that does not continue its sequence.
// Chained drafting builds the attention of the MTP block itself. With an SJ-KVaRN draft cache it must read the cache as
// build_attn does (rotated Q/K/V, the sealed records), or the draft attention is NaN and every draft is token 0. The first
// chained round, drafted from the prompt, must equal the first round of a sequential draft (one token per decode through
// build_attn), and the chained drafts must not all be token 0. Later rounds are not compared: chained and sequential
// drafting can part after the first round with any draft cache.
// The two rounds may part only at a near-tie of the generated model (its logits are about 0.01): the sequential step's top
// two logits within 1% of each other, and the chained draft took the runner-up. Which one wins depends on rounding (MSVC
// and GCC differ).
struct draft_steps_top2 {
    bool on = false;
    std::vector<std::pair<llama_token, float>> best, second; // per sequential draft step
};

// records the top two logits of each one-row result_output (a sequential draft step); the first verify batch ends the round
static bool draft_steps_top2_cb(struct ggml_tensor * t, bool ask, void * user_data) {
    auto * s = (draft_steps_top2 *) user_data;
    if (ask) {
        return s->on && t->type == GGML_TYPE_F32 && std::strcmp(t->name, "result_output") == 0;
    }
    if (!s->on) {
        return true;
    }
    if (ggml_nrows(t) != 1) {
        s->on = s->best.empty();
        return true;
    }
    std::vector<float> x(t->ne[0]);
    ggml_backend_tensor_get(t, x.data(), 0, ggml_nbytes(t));
    llama_token b1 = 0, b2 = -1;
    for (llama_token i = 1; i < (llama_token) x.size(); ++i) {
        b1 = x[i] > x[b1] ? i : b1;
    }
    for (llama_token i = 0; i < (llama_token) x.size(); ++i) {
        b2 = i != b1 && (b2 < 0 || x[i] > x[b2]) ? i : b2;
    }
    s->best.push_back({ b1, x[b1] });
    s->second.push_back({ b2, x[b2] });
    return true;
}

static void run_sj_draft_chain(llama_model * model, const cache_config & sj_config, llama_pos prompt_end) {
    cache_config config = sj_config;
    config.sj_draft = true;
    cache_config config_seq = config;
    config_seq.sequential = true;

    draft_steps_top2 steps;
    contexts chained(model, config);
    contexts sequential(model, config_seq, 128, COMMON_SPECULATIVE_TYPE_DRAFT_MTP_ADAPTIVE, 0, 2, 4096, nullptr, nullptr, true,
            draft_steps_top2_cb, &steps);
    schedule got[2];
    contexts * ctxs[2] = { &chained, &sequential };
    for (int i = 0; i < 2; ++i) {
        prefill(*ctxs[i], 0, prompt_end, 0);
        common_speculative_begin(ctxs[i]->spec, 0, llama_tokens(prompt_end, 0));
        llama_pos pos = prompt_end;
        steps.on = i == 1;
        got[i] = generate(*ctxs[i], 0, pos, 0, 8);
        steps.on = false;
    }
    // past sink + tail (128 + 128 here) the draft cache seals records, and the chain must read them
    const int32_t sealed_end = llama_sj_kvarn_seq_sealed_end(chained.dft, 0);
    if (prompt_end >= 400) {
        require(sealed_end > 128, "the chained draft cache holds sealed records past the sink");
    }
    for (int i = 0; i < 2; ++i) {
        bool any_nonzero = false;
        for (const auto & round : got[i].tokens) {
            for (llama_token token : round) {
                any_nonzero = any_nonzero || token != 0;
            }
        }
        require(any_nonzero, i == 0 ? "chained SJ-KVaRN drafts are not all token 0" : "sequential SJ-KVaRN drafts are not all token 0");
    }
    require(!got[0].tokens.empty() && !got[1].tokens.empty(), "both drafts ran");
    const llama_tokens & a = got[0].tokens[0];
    const llama_tokens & b = got[1].tokens[0];
    size_t k = 0;
    while (k < a.size() && k < b.size() && a[k] == b[k]) {
        ++k;
    }
    if (k < a.size() || k < b.size()) {
        fprintf(stderr, "first round: chained");
        for (llama_token token : a) { fprintf(stderr, " %d", token); }
        fprintf(stderr, "; sequential");
        for (llama_token token : b) { fprintf(stderr, " %d", token); }
        fprintf(stderr, "\n");
        require(k < a.size() && k < b.size() && k < steps.best.size(), "the first chained SJ-KVaRN round equals the sequential round");
        const auto & best = steps.best[k];
        const auto & second = steps.second[k];
        fprintf(stderr, "step %zu: sequential best %d %.6f, runner-up %d %.6f\n", k, best.first, best.second, second.first, second.second);
        require(b[k] == best.first && a[k] == second.first && best.second - second.second <= 0.01f * std::fabs(best.second),
                "the first chained SJ-KVaRN round equals the sequential round up to a near-tie");
        printf("PASS %s: chained drafting with an SJ-KVaRN draft cache to %d (draft sealed end %d), first round equal to sequential drafting up to a near-tie at step %zu\n",
                config.name, (int) prompt_end, (int) sealed_end, k);
        return;
    }
    printf("PASS %s: chained drafting with an SJ-KVaRN draft cache to %d (draft sealed end %d), first round equal to sequential drafting\n", config.name, (int) prompt_end, (int) sealed_end);
}

static void run_image_gap(llama_model * model, const cache_config & sj_config, llama_pos p_img) {
    cache_config config = sj_config;
    config.sj_draft = true;
    const int nx = 8, ny = 6;
    const llama_pos p_txt = p_img + std::max(nx, ny); // the next position after an image is its larger side
    const llama_pos prompt_end = p_txt + 200;

    contexts reference(model, config);
    prefill(reference, 0, p_img, 0);
    decode_image(reference, p_img, nx, ny, 0);
    prefill(reference, p_txt, prompt_end, 0);
    const snapshot prompt = save(reference, 0);
    common_speculative_begin(reference.spec, 0, llama_tokens(prompt_end, 0));
    llama_pos pos_ref = prompt_end;
    const schedule expected = generate(reference, 0, pos_ref, 0, 8);
    require(llama_memory_seq_pos_max(llama_get_memory(reference.dft), 0) >= p_txt, "draft cache holds the text after the image");

    contexts restored(model, config);
    restore(restored, prompt, 1);
    common_speculative_begin(restored.spec, 1, llama_tokens(prompt_end, 0));
    llama_pos pos_got = prompt_end;
    require_schedule(generate(restored, 1, pos_got, 0, 8), expected, "image gap: restored draft cache drafts the same tokens");

    // an ordinary prompt (no image) still drafts with an SJ-KVaRN draft cache
    contexts plain(model, config);
    prefill(plain, 0, prompt_end, 0);
    common_speculative_begin(plain.spec, 0, llama_tokens(prompt_end, 0));
    llama_pos pos_plain = prompt_end;
    generate(plain, 0, pos_plain, 0, 4);

    // the target keeps its guard
    common_batch skip(reference.tgt);
    skip.add(token_at(pos_ref + 5), pos_ref + 5, 0, true);
    require(llama_process(reference.tgt, LLAMA_PROCESS_TYPE_DECODE, skip.get()) != 0, "the target refuses a row that does not continue its sequence");
    printf("PASS %s: image at %d in an SJ-KVaRN draft cache, restore, 8 matching draft rounds, target guard kept\n", config.name, (int) p_img);
}

static void run_deferred_overflow(llama_model * model, const cache_config & config) {
    contexts reference(model, config, 64);
    prefill(reference, 0, 124, 0);
    require(llama_memory_seq_pos_max(llama_get_memory(reference.dft), 0) == 63, "sixty real rows remain deferred");
    const snapshot prefix = save(reference, 0);
    prefill(reference, 124, 188, 0);
    common_speculative_begin(reference.spec, 0, llama_tokens(188, 0));
    llama_pos pos = 188;
    const schedule expected = generate(reference, 0, pos, 0, 8);

    contexts resumed(model, config, 64);
    std::vector<uint8_t> cold;
    require(common_speculative_get_state(resumed.spec, 0, cold), "save empty overflow sequence state");
    restore(resumed, prefix, 0);
    restore(resumed, prefix, 1);
    // Each snapshot fits the decode capacity; together their 120 deferred rows need more than one flush batch.
    prefill(resumed, 124, 188, 0);
    require(llama_memory_seq_pos_max(llama_get_memory(resumed.dft), 0) == 187, "overflow flush retains first sequence rows");
    require(llama_memory_seq_pos_max(llama_get_memory(resumed.dft), 1) == 123, "overflow flush retains all other sequence rows");
    prefill(resumed, 124, 188, 1);
    common_speculative_begin(resumed.spec, 0, llama_tokens(188, 0));
    pos = 188;
    require_schedule(generate(resumed, 0, pos, 0, 8), expected, "overflow restore first sequence draft tokens and round widths");

    require(llama_memory_seq_rm(llama_get_memory(resumed.tgt), 0, -1, -1), "clear first overflow target sequence");
    require(llama_memory_seq_rm(llama_get_memory(resumed.dft), 0, -1, -1), "clear first overflow draft sequence");
    require(common_speculative_restore_state(resumed.spec, 0, cold), "restore empty overflow sequence state");
    common_speculative_begin(resumed.spec, 1, llama_tokens(188, 0));
    pos = 188;
    require_schedule(generate(resumed, 1, pos, 0, 8), expected, "overflow restore other sequence draft tokens and round widths");

    common_params_sampling sampling;
    sampling.temp = 0.0f;
    llama_tokens draft_prompt, expected_drafts[2], drafts[2];
    auto prepare = [&](contexts & ctx, llama_seq_id seq, llama_tokens & result) {
        auto & dp = common_speculative_get_draft_params(ctx.spec, seq);
        dp = {};
        dp.drafting = true;
        dp.pos0 = 124;
        dp.id_last = token_at(124);
        dp.prompt = &draft_prompt;
        dp.result = &result;
        dp.sampling = &sampling;
    };
    contexts fresh(model, config, 64);
    for (llama_seq_id seq = 0; seq < 2; ++seq) {
        prefill(fresh, 0, 124, seq);
        common_speculative_begin(fresh.spec, seq, llama_tokens(124, 0));
        prepare(fresh, seq, expected_drafts[seq]);
    }
    common_speculative_draft(fresh.spec);
    for (llama_seq_id seq = 0; seq < 2; ++seq) {
        require(expected_drafts[seq].size() == 3, "fresh simultaneous sequences draft at adaptive floor");
    }

    contexts simultaneous(model, config, 64);
    for (llama_seq_id seq = 0; seq < 2; ++seq) {
        restore(simultaneous, prefix, seq);
        common_speculative_begin(simultaneous.spec, seq, llama_tokens(124, 0));
        prepare(simultaneous, seq, drafts[seq]);
    }
    common_speculative_draft(simultaneous.spec);
    for (llama_seq_id seq = 0; seq < 2; ++seq) {
        require_schedule({ { drafts[seq].size() }, { drafts[seq] } },
                         { { expected_drafts[seq].size() }, { expected_drafts[seq] } },
                         "simultaneous restored deferred drafts match fresh tokens and width");
    }
    printf("PASS %s: two restored 60-row deferred states with a 64-row decode capacity, 16 matching draft rounds plus two simultaneous drafts\n", config.name);
}

static void run_draft_vocab_reserve(llama_model * model) {
    const ggml_init_params ip { 3 * ggml_tensor_overhead(), nullptr, true };
    ggml_context_ptr meta(ggml_init(ip));
    require(meta != nullptr, "create draft shortlist tensor metadata");
    auto * head = ggml_new_tensor_2d(meta.get(), GGML_TYPE_F32, 5120, 248320);
    auto * compact = ggml_new_tensor_2d(meta.get(), GGML_TYPE_F32, 5120, 65536);
    auto * ids = ggml_new_tensor_1d(meta.get(), GGML_TYPE_I32, 65536);
    for (uint32_t rows : { 1u, 4u }) {
        for (bool reserve : { false, true }) {
            llm_graph_result result(32);
            llm_graph_params params {};
            params.model = model; // upstream: llm_graph_params carries the model, not the arch
            params.hparams = model->hparams;
            params.gtype = LLM_GRAPH_TYPE_DECODER_MTP;
            params.res = &result;
            params.n_outputs = rows;
            params.is_reserve = reserve;
            params.draft_vocab_ids = ids;
            params.draft_vocab_compact = compact;
            params.draft_vocab_compact_src = head;
            std::vector<int8_t> output(rows, 1);
            std::vector<int32_t> n_seq_id(rows, 1);
            std::vector<llama_seq_id> seq_id(rows);
            std::vector<llama_seq_id *> seq_ids(rows);
            for (uint32_t i = 0; i < rows; ++i) {
                seq_id[i] = i;
                seq_ids[i] = &seq_id[i];
            }
            params.ubatch.n_tokens = rows;
            params.ubatch.output = output.data();
            params.ubatch.n_seq_id = n_seq_id.data();
            params.ubatch.seq_id = seq_ids.data();
            auto * cur = ggml_new_tensor_2d(result.get_ctx(), GGML_TYPE_F32, 5120, rows);
            llm_graph_context graph(params);
            auto * logits = graph.build_draft_vocab_logits(head, nullptr, cur);
            if (reserve) {
                require(logits && logits->ne[0] == 65536 && logits->ne[1] == rows &&
                        ggml_nbytes(logits) == rows * 256 * 1024 && result.t_logits_ids == ids,
                        "reserve without samplers uses the compact 64K draft head");
            } else {
                require(!logits && !result.t_logits_ids, "decode without a backend sampler keeps the full-head fallback");
            }
            params.n_outputs = 0;
            llm_graph_context kv_only(params);
            require(!kv_only.build_draft_vocab_logits(head, nullptr, cur), "KV-only reserve does not build draft logits");
        }
    }
    printf("PASS draft shortlist: reserve without samplers uses 64K x 1/4 logits (256 KiB per row); decode fallback and KV-only behavior stay intact\n");
}

static void run_scratch_target_lifetime(llama_model * model) {
    prefill_env_restore env;
    env.set(false, false, false, false, true);
    common_set_env("LLAMA_SHARED_COMPUTE", "0");
    common_set_env("LLAMA_MTP_UPDATE_KV_ONLY", "1");
    contexts ctx(model, { "scratch target lifetime", GGML_TYPE_Q8_0, GGML_TYPE_Q8_0 },
            128, COMMON_SPECULATIVE_TYPE_DRAFT_MTP_ADAPTIVE, 32);
    const size_t borrowed = scratch_borrows;
    prefill(ctx, 0, 128, 0);
    require(scratch_borrows > borrowed, "target lifetime fixture acquired a KV scratch loan");
    common_speculative_free(ctx.spec);
    ctx.spec = nullptr;
    const size_t released = scratch_releases;
    llama_free(ctx.tgt);
    ctx.tgt = nullptr;
    require(scratch_releases > released, "destroying target released its draft scratch loan");
    const size_t after_destroy = scratch_borrows;
    std::vector<float> hidden(32*n_embd, 0.0f);
    common_batch input(ctx.dft);
    for (llama_pos pos = 128; pos < 160; ++pos) {
        const int idx = input.add(token_at(pos), pos, 0, false);
        require(input.set_embd(idx, { hidden.data() + size_t(pos - 128)*n_embd, 1, n_embd }), "attach draft hidden row");
    }
    require(llama_process(ctx.dft, LLAMA_PROCESS_TYPE_DECODE,
                checked_embedding_batch(input, hidden, n_embd)) == 0, "draft catch-up succeeds after target destruction");
    require(llama_memory_seq_pos_max(llama_get_memory(ctx.dft), 0) == 159 && scratch_borrows == after_destroy,
            "draft uses private compute after its scratch target is destroyed");
    printf("PASS scratch lifetime: target destruction releases the active loan; the independent draft still decodes without shared compute\n");
}

// Snapshot must be the first output access: copy borrowed arrays before the legacy
// getters can synchronize or lazily reorder them and hide an incorrect snapshot.
static llama_sampler_output check_sampler_output(llama_context * ctx, int32_t idx) {
    const auto out = llama_get_sampler_output_ith(ctx, idx);
    require(out.probs || out.probs_count == 0, "snapshot absent probs count");
    require(out.logits || out.logits_count == 0, "snapshot absent sampled logits count");
    require(out.raw_logits || out.raw_logits_count == 0, "snapshot absent raw logits count");
    require(out.candidates || out.candidates_count == 0, "snapshot absent candidates count");
    require(out.probs_count <= n_vocab && out.logits_count <= n_vocab &&
            out.raw_logits_count <= n_vocab && out.candidates_count <= n_vocab, "snapshot bounded counts");
    std::vector<float> probs, logits, raw;
    std::vector<llama_token> candidates;
    if (out.probs_count) { probs.assign(out.probs, out.probs + out.probs_count); }
    if (out.logits_count) { logits.assign(out.logits, out.logits + out.logits_count); }
    if (out.raw_logits_count) { raw.assign(out.raw_logits, out.raw_logits + out.raw_logits_count); }
    // The public candidate getter promises the complete vocabulary when count is zero.
    if (out.candidates) {
        const auto count = out.candidates_count ? out.candidates_count : n_vocab;
        candidates.assign(out.candidates, out.candidates + count);
    }
    require(out.token == llama_get_sampled_token_ith(ctx, idx), "snapshot sampled token identity");
    require(out.probs == llama_get_sampled_probs_ith(ctx, idx), "snapshot probs pointer identity");
    require(out.logits == llama_get_sampled_logits_ith(ctx, idx), "snapshot sampled logits pointer identity");
    require(out.candidates == llama_get_sampled_candidates_ith(ctx, idx), "snapshot candidates pointer identity");
    require(out.probs_count == (out.probs ? llama_get_sampled_probs_count_ith(ctx, idx) : 0),
            "snapshot guarded probs count");
    // Legacy sampled-logit count can be n_vocab even when no sampled-logit buffer exists.
    require(out.logits_count == (out.logits ? llama_get_sampled_logits_count_ith(ctx, idx) : 0),
            "snapshot guarded sampled logits count");
    require(out.candidates_count == ((out.probs || out.logits) ?
            llama_get_sampled_candidates_count_ith(ctx, idx) : 0), "snapshot guarded candidates count");
    if (!probs.empty()) {
        require(std::memcmp(probs.data(), out.probs, probs.size() * sizeof(float)) == 0, "snapshot probs bytes");
    }
    if (!logits.empty()) {
        require(std::memcmp(logits.data(), out.logits, logits.size() * sizeof(float)) == 0, "snapshot sampled logits bytes");
    }
    if (!candidates.empty()) {
        require(std::memcmp(candidates.data(), out.candidates, candidates.size() * sizeof(llama_token)) == 0,
                "snapshot candidates bytes");
    }
    const bool needs_raw = out.token == LLAMA_TOKEN_NULL && !out.probs && !out.logits;
    require((out.raw_logits != nullptr) == needs_raw, "snapshot raw logits only for CPU sampling");
    if (needs_raw) {
        require(out.raw_logits == llama_get_logits_ith(ctx, idx), "snapshot raw logits pointer identity");
        require(out.raw_logits_count == n_vocab, "snapshot raw logits vocabulary size");
        require(std::memcmp(raw.data(), out.raw_logits, raw.size() * sizeof(float)) == 0, "snapshot raw logits bytes");
    }
    // Do not call the raw getter for compact token-only sampling: no raw allocation is required.
    return out;
}

static void run_sampler_output(llama_model * model) {
    enum output_mode { RAW, TOP_K, DIST, TOP_K_DIST, GREEDY };
    const char * names[] = { "raw", "top-k", "dist", "top-k+dist", "compact greedy" };
    constexpr int32_t k = 5;
    for (output_mode mode : { RAW, TOP_K, DIST, TOP_K_DIST, GREEDY }) {
        std::vector<llama_sampler_ptr> chains;
        std::vector<llama_sampler_seq_config> configs;
        if (mode != RAW) {
            for (llama_seq_id seq = 0; seq < 2; ++seq) {
                chains.emplace_back(llama_sampler_chain_init(llama_sampler_chain_default_params()));
                if (mode == TOP_K || mode == TOP_K_DIST) {
                    llama_sampler_chain_add(chains.back().get(), llama_sampler_init_top_k(k));
                }
                if (mode == DIST || mode == TOP_K_DIST) {
                    llama_sampler_chain_add(chains.back().get(), llama_sampler_init_dist(1234 + seq));
                }
                if (mode == GREEDY) {
                    llama_sampler_chain_add(chains.back().get(), llama_sampler_init_greedy());
                }
                configs.push_back({ seq, chains.back().get() });
            }
        }
        const bool multi_output = mode == RAW || mode == GREEDY;
        const int n_positions = multi_output ? 3 : 2;
        llama_context_params cp = llama_context_default_params();
        cp.n_ctx = 256;
        cp.n_batch = cp.n_ubatch = 8;
        cp.n_outputs_max = 4;
        cp.n_outputs_max_per_seq = multi_output ? 2 : 1;
        cp.n_seq_max = 2;
        cp.n_rs_seq = 4;
        cp.n_threads = cp.n_threads_batch = 2;
        cp.kv_unified = false;
        cp.offload_kqv = false;
        cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        cp.type_k = cp.type_v = GGML_TYPE_Q8_0;
        cp.samplers = configs.data();
        cp.n_samplers = configs.size();
        // The context borrows the chains, so it must be destroyed before them.
        llama_context_ptr ctx(llama_init_from_model(model, cp));
        require(ctx != nullptr, "create CPU sampler output context");
        for (int round = 0; round < 2; ++round) {
            common_batch batch(ctx.get());
            std::vector<int32_t> rows;
            for (int pos = 0; pos < n_positions; ++pos) {
                for (int slot = 0; slot < 2; ++slot) {
                    const llama_seq_id seq = (slot + round) % 2;
                    const auto idx = batch.add((pos + seq + round + 1) % n_vocab,
                            round * n_positions + pos, seq, pos > 0);
                    if (pos > 0) { rows.push_back(idx); }
                }
            }
            require(llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0, "CPU sampler output decode");
            // Negative lookup is deliberately the first access after each decode.
            const auto last = check_sampler_output(ctx.get(), -1);
            for (size_t row = 0; row < rows.size(); ++row) {
                const auto out = check_sampler_output(ctx.get(), rows[row]);
                const auto neg = check_sampler_output(ctx.get(), int32_t(row) - int32_t(rows.size()));
                require(out.token == neg.token && out.probs == neg.probs && out.logits == neg.logits &&
                        out.candidates == neg.candidates && out.raw_logits == neg.raw_logits,
                        "snapshot positive and negative row mapping");
                require(out.probs_count == neg.probs_count && out.logits_count == neg.logits_count &&
                        out.candidates_count == neg.candidates_count && out.raw_logits_count == neg.raw_logits_count,
                        "snapshot positive and negative row counts");
                if (row + 1 == rows.size()) {
                    require(last.token == out.token && last.probs == out.probs && last.logits == out.logits &&
                            last.raw_logits == out.raw_logits, "snapshot first negative lookup maps last row");
                }
                require(out.candidates != nullptr, "snapshot candidates include full vocabulary fallback");
                if (mode == RAW) {
                    require(out.token == LLAMA_TOKEN_NULL && !out.probs && !out.logits && out.raw_logits,
                            "snapshot exercises raw branch");
                } else if (mode == TOP_K) {
                    require(out.token == LLAMA_TOKEN_NULL && !out.probs && out.logits &&
                            out.logits_count == k && out.candidates_count == k, "snapshot exercises partial top-k branch");
                } else {
                    require(out.token >= 0 && out.token < int32_t(n_vocab), "snapshot exercises backend sampled token");
                    if (mode == GREEDY) {
                        require(!out.probs && !out.logits && !out.raw_logits, "snapshot exercises token-only branch");
                    } else {
                        const auto count = mode == DIST ? n_vocab : uint32_t(k);
                        require(out.probs && out.logits && out.probs_count == count && out.logits_count == count,
                                "snapshot exercises backend distribution branch");
                        require(out.candidates_count == (mode == DIST ? 0 : uint32_t(k)),
                                "snapshot full and compact distribution candidates");
                    }
                }
                const auto count = out.candidates_count ? out.candidates_count : n_vocab;
                for (uint32_t i = 0; i < count; ++i) {
                    require(out.candidates[i] >= 0 && out.candidates[i] < int32_t(n_vocab), "snapshot candidate token range");
                    if (!out.candidates_count) {
                        require(out.candidates[i] == int32_t(i), "snapshot full vocabulary candidate fallback");
                    }
                }
            }
        }
        printf("PASS CPU sampler output snapshot %s, two sequences, positive/negative rows\n", names[mode]);
    }
}

// Preserve order and floating-point bits without hashing struct padding or addresses.
static std::vector<uint32_t> sampler_words(common_sampler * sampler, llama_token token) {
    const auto * cur = common_sampler_get_candidates(sampler, false);
    require(cur && cur->size >= 2 && cur->size <= 5 && cur->selected >= 0 &&
            size_t(cur->selected) < cur->size, "common sampler has selected compact candidates");
    std::vector<uint32_t> words = { uint32_t(token), uint32_t(cur->size), uint32_t(cur->selected), uint32_t(cur->sorted) };
    for (size_t i = 0; i < cur->size; ++i) {
        const auto & c = cur->data[i];
        require(c.id >= 5 && c.id < int32_t(n_vocab), "common sampler excludes repeated bans");
        require(c.p >= 0.0f && c.p <= 1.0f, "common sampler normalized candidate probability");
        uint32_t logit, prob;
        std::memcpy(&logit, &c.logit, sizeof(logit));
        std::memcpy(&prob, &c.p, sizeof(prob));
        words.insert(words.end(), { uint32_t(c.id), logit, prob });
    }
    return words;
}

static void sampler_digest(uint64_t & digest, const std::vector<uint32_t> & words) {
    for (const auto word : words) {
        for (int shift = 0; shift < 32; shift += 8) {
            digest = (digest ^ ((word >> shift) & 0xff)) * UINT64_C(1099511628211);
        }
    }
}

static void run_common_sampler(llama_model * model) {
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 128;
    cp.n_batch = cp.n_ubatch = 4;
    cp.n_seq_max = 1;
    cp.n_rs_seq = 4;
    cp.n_threads = cp.n_threads_batch = 2;
    cp.offload_kqv = false;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp.type_k = cp.type_v = GGML_TYPE_Q8_0;
    llama_context_ptr ctx(llama_init_from_model(model, cp));
    require(ctx != nullptr, "create CPU common sampler context");
    common_batch batch(ctx.get());
    for (int pos = 0; pos < 3; ++pos) { batch.add(token_at(pos), pos, 0, true); }
    require(llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0, "common sampler fixture decode");

    common_params_sampling params;
    params.seed = 12345;
    params.top_k = 5;
    params.top_p = 0.9f;
    params.min_keep = 2;
    params.temp = 0.85f;
    params.no_perf = true;
    params.samplers = { COMMON_SAMPLER_TYPE_TOP_K, COMMON_SAMPLER_TYPE_TOP_P, COMMON_SAMPLER_TYPE_TEMPERATURE };
    const float ban = -std::numeric_limits<float>::infinity();
    // Production has the same five -inf request/EOG bans repeated in its merged list.
    for (int repeat = 0; repeat < 2; ++repeat) {
        for (llama_token token = 0; token < 5; ++token) { params.logit_bias.push_back({ token, ban }); }
    }
    common_sampler_ptr sampler(common_sampler_init(model, params));
    require(sampler != nullptr && common_sampler_pq_supported(sampler.get()), "initialize CPU common sampler with p/q");
    uint64_t digest = UINT64_C(14695981039346656037);
    const auto draw = [&](common_sampler * smpl, int idx) {
        const auto token = common_sampler_sample(smpl, ctx.get(), idx);
        const auto words = sampler_words(smpl, token);
        const auto * cur = common_sampler_get_candidates(smpl, false);
        require(cur->data[cur->selected].id == token, "common sample selects returned token");
        common_sampler_accept(smpl, token, true);
        require(common_sampler_last(smpl) == token, "common accept updates history");
        return words;
    };
    common_sampler_accept(sampler.get(), 7, false);
    require(common_sampler_last(sampler.get()) == 7, "common prompt accept updates history");
    std::vector<std::vector<uint32_t>> initial;
    for (int i = 0; i < 8; ++i) {
        initial.push_back(draw(sampler.get(), i % 3));
        sampler_digest(digest, initial.back());
    }
    // Sample before inspecting clone candidates: the existing clone aliases its source's cur_p.data.
    common_sampler_ptr clone(common_sampler_clone(sampler.get()));
    common_sampler_ptr copied(common_sampler_init(model, params));
    common_sampler_copy(sampler.get(), copied.get());
    for (int i = 0; i < 4; ++i) {
        const auto words = draw(sampler.get(), (i + 1) % 3);
        require(words == draw(clone.get(), (i + 1) % 3), "common clone ordinary draw and candidate bytes");
        require(words == draw(copied.get(), (i + 1) % 3), "common copy ordinary draw and candidate bytes");
        sampler_digest(digest, words);
    }
    common_sampler_reset(sampler.get());
    common_sampler_accept(sampler.get(), 7, false);
    for (int i = 0; i < 8; ++i) {
        const auto words = draw(sampler.get(), i % 3);
        require(words == initial[i], "common reset reproduces dist draws and ordered candidate bytes");
        sampler_digest(digest, words);
    }
    // p/q copy/reset state is outside this test: neither API currently restores that RNG and its stats.
    for (int path = 0; path < 3; ++path) {
        common_sampler_ptr probe(common_sampler_clone(sampler.get()));
        const auto predicted = common_sampler_sample(probe.get(), ctx.get(), 0);
        const auto * p = common_sampler_get_candidates(probe.get(), false);
        std::vector<llama_token_data> q(p->data, p->data + p->size);
        sampler_digest(digest, sampler_words(probe.get(), predicted));
        llama_token draft = predicted;
        if (path == 0) {
            // q == p gives acceptance probability one, including when the target draw differs.
            for (const auto & c : q) {
                if (c.id != predicted && c.p > 0.0f && c.p < 1.0f) { draft = c.id; break; }
            }
            require(draft != predicted, "p/q fixture has a positive alternative candidate");
        } else if (path == 2) {
            draft = 0;
            q = { { draft, 0.0f, 1.0f } };
        }
        const auto before = common_sampler_get_pq_stats(sampler.get());
        const auto accepted = common_sampler_sample_and_accept_n_pq(sampler.get(), ctx.get(), { 0, 1 }, { draft }, { q });
        const auto after = common_sampler_get_pq_stats(sampler.get());
        require(after.n_pos == before.n_pos + 1, "p/q CPU candidate path executed");
        require(accepted.size() == (path == 2 ? 1 : 2), "p/q accept includes bonus, reject stops immediately");
        if (path == 0) {
            require(accepted.front() == draft && after.n_extra == before.n_extra + 1, "p/q residual acceptance executed");
        } else if (path == 1) {
            require(accepted.front() == draft && after.n_match == before.n_match + 1, "p/q id-match acceptance executed");
        } else {
            require(accepted.front() != draft && after.n_rej == before.n_rej + 1, "p/q residual rejection executed");
        }
        sampler_digest(digest, { uint32_t(path), uint32_t(accepted.size()) });
        for (const auto token : accepted) { sampler_digest(digest, { uint32_t(token) }); }
        sampler_digest(digest, sampler_words(sampler.get(), accepted.back()));
        require(common_sampler_last(sampler.get()) == accepted.back(), "p/q updates accepted history");
    }
    const auto & stats = common_sampler_get_pq_stats(sampler.get());
    require(stats.n_pos == 3 && stats.n_match == 1 && stats.n_extra == 1 && stats.n_rej == 1,
            "all three deterministic p/q outcomes exercised");
    printf("BOOKKEEP_SAMPLER digest=%016llx pq_pos=%zu match=%zu extra=%zu reject=%zu\n",
            (unsigned long long) digest, stats.n_pos, stats.n_match, stats.n_extra, stats.n_rej);
}

// fork (bookkeep): compare production range removal with a physical-cell scan.
static void run_kv_removal_metadata(llama_model * model) {
    llama_kv_cache cache(*model, /*no_alloc*/ false, model->hparams, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, false, false, true,
            16, 3, 0, LLAMA_SWA_TYPE_NONE, nullptr, [](uint32_t il) { return il == 1; }, nullptr, nullptr);
    const std::vector<uint32_t> slots = { 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 14, 15, 12 };
    const llama_pos pos_by_slot[] = { 30, 0, 8, 4, 5, 2, 9, 3, 1, 5, 7, 12, 6, -1, 15, 5 };
    std::vector<llama_token> tokens(slots.size());
    std::vector<llama_pos> positions(3*slots.size());
    std::vector<int32_t> n_seq_id(slots.size());
    std::vector<std::vector<llama_seq_id>> seq_data(slots.size());
    std::vector<llama_seq_id *> seq_id(slots.size());
    llama_seq_id unique[] = { 0, 1 };
    for (size_t j = 0; j < slots.size(); ++j) {
        const uint32_t i = slots[j];
        tokens[j] = i + 1;
        positions[j] = pos_by_slot[i];
        positions[j + slots.size()] = 200 + i;
        positions[j + 2*slots.size()] = 100 + i;
        seq_data[j] = i == 0 || i == 3 || i == 15 ? std::vector<llama_seq_id>{1} : std::vector<llama_seq_id>{0};
        if (i == 6 || i == 9) {
            seq_data[j].push_back(1);
        }
        n_seq_id[j] = seq_data[j].size();
        seq_id[j] = seq_data[j].data();
    }
    llama_ubatch seed = {};
    seed.n_tokens = seed.n_seq_tokens = slots.size();
    seed.n_seqs = 1;
    seed.n_seqs_unq = 2;
    seed.n_pos = 3;
    seed.token = tokens.data();
    seed.pos = positions.data();
    seed.n_seq_id = n_seq_id.data();
    seed.seq_id = seq_id.data();
    seed.seq_id_unq = unique;
    llama_kv_cache::slot_info placement;
    placement.s0 = placement.s1 = 0;
    placement.strm = {0};
    placement.idxs = {slots};

    llama_pos probe_pos = 40;
    int32_t probe_n_seq = 1;
    llama_seq_id probe_seq = 0;
    llama_seq_id * probe_seq_ptr = &probe_seq;
    llama_ubatch probe = {};
    probe.n_tokens = probe.n_seq_tokens = probe.n_seqs = probe.n_seqs_unq = probe.n_pos = 1;
    probe.pos = &probe_pos;
    probe.n_seq_id = &probe_n_seq;
    probe.seq_id = &probe_seq_ptr;
    probe.seq_id_unq = &probe_seq;

    auto compare = [&](const llama_kv_cells & expected, uint32_t head) {
        const auto & actual = cache.get_cells(0);
        require(actual.size() == expected.size() && actual.get_used() == expected.get_used() &&
                actual.used_min() == expected.used_min() && actual.used_max_p1() == expected.used_max_p1(), "KV used-cell metadata");
        for (uint32_t i = 0; i < expected.size(); ++i) {
            require(actual.pos_data()[i] == expected.pos_data()[i] &&
                    actual.seq_get_all(i) == expected.seq_get_all(i), "KV positions and sequence memberships");
            if (!expected.is_empty(i)) {
                const auto & a = actual.ext_get(i);
                const auto & b = expected.ext_get(i);
                require(a.x == b.x && a.y == b.y && a.tok == b.tok &&
                        actual.get_shift(i) == expected.get_shift(i), "KV token and spatial metadata");
            }
        }
        for (llama_seq_id s = 0; s < 3; ++s) {
            require(actual.seq_pos_get(s) == expected.seq_pos_get(s) &&
                    actual.seq_pos_min(s) == expected.seq_pos_min(s) &&
                    actual.seq_pos_max(s) == expected.seq_pos_max(s), "KV sequence position index");
        }
        // The expected head is empty; these cases keep it below the sparse-cache restart threshold.
        const auto next = cache.find_slot(probe, false);
        require(!next.empty() && next.head() == head, "KV physical head selects the same next allocation");
    };
    auto remove = [&](llama_kv_cells & expected, uint32_t & head, llama_seq_id s, llama_pos p0, llama_pos p1) {
        require(cache.seq_rm(s, p0, p1), "production KV removal succeeds");
        p0 = std::max<llama_pos>(p0, 0);
        p1 = p1 < 0 ? std::numeric_limits<llama_pos>::max() : p1;
        uint32_t freed = expected.size();
        for (uint32_t i = 0; i < expected.size(); ++i) {
            if (!expected.pos_in(i, p0, p1)) {
                continue;
            }
            bool empty = false;
            if (s < 0) {
                expected.rm(i);
                empty = true;
            } else if (expected.seq_has(i, s)) {
                empty = expected.seq_rm(i, s);
            }
            if (empty && freed == expected.size()) {
                freed = i;
            }
        }
        head = std::min(head, freed);
        compare(expected, head);
    };
    struct removal_case { const char * name; llama_seq_id seq; llama_pos p0, p1; };
    const removal_case cases[] = {
        { "absent suffix", 0, 31, -1 },
        { "empty range", 0, 5, 5 },
        { "reversed range", 0, 9, 7 },
        { "position order differs from slot order", 0, 7, 9 },
        { "duplicate positions and an alias", 0, 5, 6 },
        { "only aliased membership removed", 0, 9, 10 },
        { "upper endpoint excluded", 0, 6, 7 },
        { "freed slot beyond old head", 0, 15, 16 },
        { "negative lower endpoint", 0, -1, 1 },
        { "absent sequence", 2, 0, -1 },
        { "full specific sequence", 0, -1, -1 },
        { "second sequence and aliased cells", 1, 5, 6 },
        { "wildcard range", -1, 5, 6 },
        { "wildcard clear", -1, -1, -1 },
    };
    for (const auto & c : cases) {
        cache.clear(false);
        cache.apply_ubatch(placement, seed);
        llama_kv_cells expected = cache.get_cells(0);
        uint32_t head = 13;
        try {
            compare(expected, head);
            remove(expected, head, c.seq, c.p0, c.p1);
        } catch (const std::exception & error) {
            throw std::runtime_error(std::string(c.name) + ": " + error.what());
        }
    }
    cache.clear(false);
    cache.apply_ubatch(placement, seed);
    llama_kv_cells expected = cache.get_cells(0);
    uint32_t head = 13;
    remove(expected, head, 0, 7, 9);
    remove(expected, head, 0, 5, 6);
    remove(expected, head, 1, 5, 6);
    remove(expected, head, 0, 9, 10);
    remove(expected, head, 1, 9, 10);
    printf("PASS KV removal metadata: production seq_rm matches scan control for shuffled cells, duplicate positions, aliases, ranges and composed head updates\n");
}

static void run_scratch_empty_region(llama_model * model) {
    llama_kv_cache cache(*model, /*no_alloc*/ false, model->hparams, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, false, false, true,
            1, 1, 0, LLAMA_SWA_TYPE_NONE, nullptr, [](uint32_t il) { return il == 1; }, nullptr, nullptr);
    const auto layers = cache.get_layer_ids();
    require(layers.size() == 1, "empty scratch fixture has one attention layer");
    const auto * key = cache.get_k_storage(layers[0]);
    const size_t alignment = ggml_backend_buffer_get_alignment(key->buffer);
    require(ggml_nbytes(key) % alignment != 0, "empty scratch region ends between backend alignment boundaries");
    bool canceled = false;
    auto chunks = cache.scratch_borrow(ggml_backend_buffer_get_type(key->buffer), alignment, 1, 0, 0,
            [](void * user) { *static_cast<bool *>(user) = true; }, &canceled);
    const bool empty = chunks.empty();
    chunks.clear();
    cache.scratch_release();
    require(empty && !canceled, "zero-size KV suffix cannot lend occupied bytes after alignment");
    printf("PASS scratch bounds: an empty unaligned KV suffix cannot be borrowed\n");
}

static void run_scratch_clear(llama_model * model) {
    prefill_env_restore env;
    env.set(false, false, false);
    const cache_config config { "scratch clear", GGML_TYPE_Q8_0, GGML_TYPE_Q8_0 };
    contexts reference(model, config, 128, COMMON_SPECULATIVE_TYPE_DRAFT_MTP_ADAPTIVE, 32);
    prefill(reference, 0, 128, 0);
    env.set(false, false, false, false, true);
    contexts borrowed(model, config, 128, COMMON_SPECULATIVE_TYPE_DRAFT_MTP_ADAPTIVE, 32);
    auto * hybrid = dynamic_cast<llama_memory_hybrid *>(llama_get_memory(borrowed.tgt));
    require(hybrid != nullptr, "scratch clear fixture has hybrid target memory");
    auto * cache = hybrid->get_mem_attn();
    std::vector<ggml_tensor *> storage_tensors;
    for (auto il : cache->get_layer_ids()) {
        storage_tensors.push_back(cache->get_k_storage(il));
        storage_tensors.push_back(cache->get_v_storage(il));
    }
    for (auto * storage : storage_tensors) {
        std::vector<uint8_t> bytes(ggml_nbytes(storage));
        ggml_backend_tensor_get(storage, bytes.data(), 0, bytes.size());
        require(std::all_of(bytes.begin(), bytes.end(), [](uint8_t value) { return value == 0; }), "plain KV starts zero");
    }
    const size_t loans = scratch_borrows;
    prefill(borrowed, 0, 128, 0);
    require(scratch_borrows > loans, "scratch clear fixture acquired a KV loan");
    llama_synchronize(borrowed.dft);
    struct poisoned_range { ggml_tensor * tensor; size_t offset, size; };
    std::vector<poisoned_range> ranges;
    for (auto * storage : storage_tensors) {
        const size_t alignment = ggml_backend_buffer_get_alignment(storage->buffer);
        require(alignment && alignment <= 256, "scratch clear fixture uses bounded CPU alignment");
        std::vector<uint8_t> bytes(ggml_nbytes(storage));
        ggml_backend_tensor_get(storage, bytes.data(), 0, bytes.size());
        size_t count = 0;
        for (size_t offset = 0; offset + alignment <= bytes.size() && count < 4; offset += alignment) {
            if (offset % storage->nb[2] / storage->nb[1] >= 640 &&
                    std::any_of(bytes.begin() + offset, bytes.begin() + offset + alignment, [](uint8_t value) { return value != 0; })) {
                // Only the loan wrote these unused rows; a whole alignment block stays inside its borrowed view.
                ranges.push_back({ storage, offset, alignment });
                ++count;
            }
        }
    }
    require(!ranges.empty(), "MTP scratch wrote into unwritten target KV rows");
    std::vector<uint8_t> poison(256, 0xff);
    for (const auto & range : ranges) {
        ggml_backend_tensor_set(range.tensor, poison.data(), range.offset, range.size);
    }
    const size_t releases = scratch_releases;
    common_params_sampling sampling;
    sampling.temp = 0.0f;
    llama_tokens expected, actual, prompt;
    auto draft = [&](contexts & ctx, llama_tokens & tokens) {
        common_speculative_begin(ctx.spec, 0, llama_tokens(128, 0));
        auto & dp = common_speculative_get_draft_params(ctx.spec, 0);
        dp = {};
        dp.drafting = true;
        dp.pos0 = 128;
        dp.id_last = token_at(128);
        dp.prompt = &prompt;
        dp.result = &tokens;
        dp.sampling = &sampling;
        common_speculative_draft(ctx.spec);
    };
    draft(reference, expected);
    draft(borrowed, actual);
    require(!actual.empty() && actual == expected, "draft tokens survive poisoned scratch release");
    require(scratch_releases > releases, "generation released poisoned KV scratch");
    for (const auto & range : ranges) {
        std::vector<uint8_t> bytes(range.size);
        ggml_backend_tensor_get(range.tensor, bytes.data(), range.offset, range.size);
        require(std::all_of(bytes.begin(), bytes.end(), [](uint8_t value) { return value == 0; }),
                "released scratch bytes are zero before target attention can read padded KV");
    }
    require(save(reference.tgt, 0) == save(borrowed.tgt, 0), "scratch clear preserves written target KV");
    printf("PASS scratch clear: %zu NaN-poisoned borrowed KV ranges are zero after generation releases the loan; tokens and written KV match legacy\n", ranges.size());
}

static void run_prefill_async_noalloc(llama_model * model) {
    struct env_restore {
        std::string async = common_get_env("GGML_MTP_PREFILL_ASYNC");
        std::string kv_only = common_get_env("LLAMA_MTP_UPDATE_KV_ONLY");
        std::string tight = common_get_env("LLAMA_MTP_RESERVE_TIGHT");
        std::string scratch = common_get_env("LLAMA_MTP_PREFILL_SCRATCH");
        ~env_restore() {
            common_set_env("GGML_MTP_PREFILL_ASYNC", async);
            common_set_env("LLAMA_MTP_UPDATE_KV_ONLY", kv_only);
            common_set_env("LLAMA_MTP_RESERVE_TIGHT", tight);
            common_set_env("LLAMA_MTP_PREFILL_SCRATCH", scratch);
        }
    } env;
    common_set_env("GGML_MTP_PREFILL_ASYNC", "1");
    common_set_env("LLAMA_MTP_UPDATE_KV_ONLY", "1");
    common_set_env("LLAMA_MTP_RESERVE_TIGHT", "0");
    common_set_env("LLAMA_MTP_PREFILL_SCRATCH", "0");
    llama_model_ptr measured_model(make_model(true));
    const cache_config config { "async no_alloc", GGML_TYPE_Q8_0, GGML_TYPE_Q8_0 };
    contexts measured(measured_model.get(), config, 128, COMMON_SPECULATIVE_TYPE_DRAFT_MTP_ADAPTIVE, 32);
    contexts allocated(model, config, 128, COMMON_SPECULATIVE_TYPE_DRAFT_MTP_ADAPTIVE, 32);
    auto compute_bytes = [](const llama_context * ctx) {
        size_t result = 0;
        for (const auto & entry : llama_get_memory_breakdown(ctx)) {
            result += entry.second.compute;
        }
        return result;
    };
    const size_t expected = compute_bytes(measured.dft);
    const size_t actual = compute_bytes(allocated.dft);
    printf("ASYNC no_alloc draft compute: measured %zu bytes, allocated %zu bytes\n", expected, actual);
    require(actual > 0 && expected >= actual, "async no_alloc measurement covers catch-up and generation compute buffers");
    printf("PASS ASYNC: no_alloc compute measurement covers the allocated draft scheduler\n");
}

static void run_eagle_boundary_restore(llama_model * model) {
    // Only exercise EAGLE's boundary serializer with the hybrid fixture; no EAGLE graph is decoded.
    model->target_layer_ids = { 0, 1, 2 };
    contexts ctx(model, { "EAGLE boundary", GGML_TYPE_Q8_0, GGML_TYPE_Q8_0 }, 128, COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3);
    std::vector<uint8_t> got;
    require(common_speculative_get_state_size(nullptr, 0) == 0, "no speculative driver needs no snapshot bytes");
    require(common_speculative_get_state_size(ctx.spec, 1) == 0, "fresh EAGLE sequence needs no snapshot bytes");
    require(!common_speculative_get_state(ctx.spec, 1, got), "fresh EAGLE sequence has no boundary state");
    const llama_pos pos = 123;
    std::vector<float> carry(n_embd);
    for (uint32_t i = 0; i < n_embd; ++i) {
        carry[i] = (float) i / n_embd;
    }
    std::vector<uint8_t> state(sizeof(pos) + carry.size() * sizeof(float));
    std::memcpy(state.data(), &pos, sizeof(pos));
    std::memcpy(state.data() + sizeof(pos), carry.data(), carry.size() * sizeof(float));
    require(common_speculative_restore_state(ctx.spec, 1, state), "restore EAGLE boundary into a fresh driver");
    require(common_speculative_get_state_size(ctx.spec, 1) == sizeof(llama_pos) + n_embd * sizeof(float), "EAGLE size preflight matches restored boundary");
    require(common_speculative_get_state(ctx.spec, 1, got) && got == state, "EAGLE boundary restore round trip");
    require(!common_speculative_get_state(ctx.spec, 0, got), "EAGLE boundary restore leaves another sequence cold");
    auto truncated = state;
    truncated.pop_back();
    require(!common_speculative_restore_state(ctx.spec, 1, truncated), "truncated EAGLE boundary is rejected");
    require(!common_speculative_restore_state(ctx.spec, 1, {}), "missing EAGLE boundary cannot replace a saved boundary");
    require(common_speculative_get_state(ctx.spec, 1, got) && got == state, "invalid EAGLE boundary leaves state unchanged");
    printf("PASS EAGLE: boundary state restores into a fresh driver; invalid snapshots preserve it\n");
}

static void run_draft_simple_embd(llama_model * model) {
    // the classic draft model decodes an embedding batch (an image prompt): it must get the rows and every position section
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 256;
    cp.n_batch = cp.n_ubatch = 64;
    cp.n_seq_max = 1;
    cp.n_threads = cp.n_threads_batch = 2;
    llama_context_ptr tgt(llama_init_from_model(model, cp));
    llama_context_ptr dft(llama_init_from_model(model, cp));
    llama_context_ptr ref(llama_init_from_model(model, cp));
    require(tgt && dft && ref, "create the draft-model contexts");
    common_params_speculative params;
    params.types = { COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE };
    params.draft.ctx_tgt = tgt.get();
    params.draft.ctx_dft = dft.get();
    common_speculative * spec = common_speculative_init(params, 1);
    require(spec != nullptr, "create the draft-model driver");

    const int32_t n_rows = 8;
    std::vector<float> rows((size_t) n_rows * n_embd);
    for (size_t i = 0; i < rows.size(); ++i) {
        rows[i] = (float) ((i * 37) % 101) / 101.0f - 0.5f;
    }
    // a batch checks its positions against the memory of the context it was made for
    auto make_batch = [&](llama_context * ctx) {
        common_batch batch(ctx);
        for (int32_t i = 0; i < n_rows; ++i) {
            const llama_pos pos[GGML_MROPE_SECTIONS] = { i, i, i, 0 };
            batch.add_embd({ rows.data() + (size_t) i * n_embd, 1, n_embd }, pos, 0, i + 1 == n_rows);
        }
        return batch;
    };
    const bool processed = common_speculative_process(spec, make_batch(dft.get()));
    common_speculative_free(spec);
    require(processed, "the draft model decodes an embedding batch");
    require(llama_process(ref.get(), LLAMA_PROCESS_TYPE_DECODE, make_batch(ref.get()).get()) == 0, "decode the embedding batch directly");
    const float * got  = llama_get_logits_ith(dft.get(), -1);
    const float * want = llama_get_logits_ith(ref.get(), -1);
    std::vector<uint8_t> state_dft(llama_state_seq_get_size(dft.get(), 0)), state_ref(llama_state_seq_get_size(ref.get(), 0));
    llama_state_seq_get_data(dft.get(), state_dft.data(), state_dft.size(), 0);
    llama_state_seq_get_data(ref.get(), state_ref.data(), state_ref.size(), 0);
    require(got && want && std::memcmp(got, want, n_vocab * sizeof(float)) == 0 && state_dft == state_ref,
            "the draft model gives the logits and state of a direct decode of the embedding batch");
    printf("PASS draft model: an embedding batch reaches the draft context with its rows and positions\n");
}

static void run_nan_state(llama_model * model) {
    // a sequence whose recurrent state became NaN and was removed must not reach the next prompt in its place:
    // clearing the state by a product with 0 keeps NaN
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 256;
    cp.n_batch = cp.n_ubatch = 64;
    cp.n_seq_max = 1;
    cp.n_threads = cp.n_threads_batch = 2;
    llama_context_ptr ctx(llama_init_from_model(model, cp));
    llama_context_ptr ref(llama_init_from_model(model, cp));
    require(ctx && ref, "create the NaN state contexts");
    const int32_t n_rows = 8;
    const std::vector<float> rows((size_t) n_rows * n_embd, NAN);
    {
        common_batch batch(ctx.get());
        for (int32_t i = 0; i < n_rows; ++i) {
            const llama_pos pos[GGML_MROPE_SECTIONS] = { i, i, i, 0 };
            batch.add_embd({ rows.data() + (size_t) i * n_embd, 1, n_embd }, pos, 0, i + 1 == n_rows);
        }
        require(llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0, "decode the NaN rows");
    }
    const auto prompt = [&](llama_context * c, llama_pos p0) {
        common_batch batch(c);
        for (llama_pos i = 0; i < n_rows; ++i) {
            batch.add(token_at(i), p0 + i, 0, i + 1 == n_rows);
        }
        require(llama_process(c, LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0, "decode the prompt");
        const float * logits = llama_get_logits_ith(c, -1);
        require(logits != nullptr, "logits of the prompt");
        return std::vector<float>(logits, logits + n_vocab);
    };
    require(std::isnan(prompt(ctx.get(), n_rows)[0]), "the sequence holds a NaN state");
    require(llama_memory_seq_rm(llama_get_memory(ctx.get()), 0, -1, -1), "remove the sequence");
    const auto got = prompt(ctx.get(), 0), want = prompt(ref.get(), 0);
    require(std::isfinite(want[0]) && std::memcmp(got.data(), want.data(), want.size() * sizeof(float)) == 0,
            "after a removed NaN sequence a prompt gives the logits of a fresh context");
    printf("PASS NaN state: the next prompt starts from a clean recurrent state\n");
}

static void model_ampere_reserve(ggml_cgraph * graph, const char * phase) {
    // Replay CPU placement with the Ampere attention allocation size; this does not measure a CUDA scheduler.
    struct model_state { bool supported = true; } state;
    ggml_backend_buffer_type buft = *ggml_backend_cpu_buffer_type();
    buft.context = &state;
    buft.iface.get_name = [](ggml_backend_buffer_type_t) { return "MODELED_Ampere_single_buffer"; };
    buft.iface.get_alignment = [](ggml_backend_buffer_type_t) { return size_t(128); };
    buft.iface.get_alloc_size_n = nullptr;
    buft.iface.get_alloc_size = [](ggml_backend_buffer_type_t bt, const ggml_tensor * tensor) {
        size_t size = ggml_nbytes(tensor);
        if (tensor->op != GGML_OP_FLASH_ATTN_EXT) {
            return size;
        }
        const auto * q = tensor->src[0];
        const auto * k = tensor->src[1];
        if (q->ne[0] != 256 || q->ne[1] <= 8 || q->ne[3] != 1 || k->ne[2] <= 0 || q->ne[2] % k->ne[2] != 0) {
            static_cast<model_state *>(bt->context)->supported = false;
            return size;
        }
        const bool sj = tensor->src[6] != nullptr;
        const size_t n_kv = sj ? ggml_get_op_params_i32(tensor, 6) : k->ne[1];
        const size_t budget = size_t(256) << 20;
        const size_t floor = size_t(2) * n_kv * 256 * sizeof(ggml_fp16_t) +
            size_t(q->ne[1]) * (q->ne[2] / k->ne[2]) * 256 * sizeof(float);
        if (!sj || floor <= budget) {
            size = ((size + 127) / 128) * 128 + std::max(budget, floor);
        }
        return size;
    };
    printf("RESERVE_PROBE MODELED_Ampere begin %s: single buffer, alignment 128, FA budget 256 MiB, CPU graph placement retained\n", phase);
    fflush(stdout);
    ggml_gallocr_t alloc = ggml_gallocr_new(&buft);
    size_t size = 0;
    ggml_gallocr_reserve_n_size(alloc, graph, nullptr, nullptr, &size);
    ggml_gallocr_free(alloc);
    printf("RESERVE_PROBE MODELED_Ampere %s compute = %.6f MiB (%zu bytes), FA shapes %s\n",
            phase, size / 1048576.0, size, state.supported ? "modeled" : "include unsupported cases");
}

static void run_reserve_probe(uint32_t context_size, uint32_t parallel, const char * model_path) {
    require(context_size >= 1024 && (parallel == 1 || parallel == 4), "reserve probe needs context >= 1024 and parallel 1 or 4");
    const model_geometry production { 248320, 5120, 65, 17408, 24, 4, 256, 4, 6144, 48, 16, 64 };
    llama_model_params mp = llama_model_default_params();
    ggml_backend_dev_t devices[] = { nullptr };
    mp.devices = devices;
    mp.no_alloc = true;
    mp.load_mode = LLAMA_LOAD_MODE_NONE;
    mp.load_mtp = true;
    llama_model_ptr model(model_path ? llama_model_load_from_file(model_path, mp) : make_model(true, production));
    require(model != nullptr, "load reserve probe metadata");
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = context_size;
    cp.n_batch = 4096;
    cp.n_ubatch = 1024;
    cp.n_seq_max = parallel;
    cp.n_rs_seq = 4;
    cp.kv_unified = true;
    cp.n_threads = cp.n_threads_batch = 2;
    cp.offload_kqv = model->n_devices() > 0;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp.type_k = cp.type_v = GGML_TYPE_TQ6_0;
    cp.sj_kvarn_bits_k = cp.sj_kvarn_bits_v = 4;
    cp.sj_kvarn_body_type = GGML_TYPE_F32;
    cp.sj_kvarn_staging_type = GGML_TYPE_TQ6_0;
    cp.sj_kvarn_sink_type = GGML_TYPE_F16;
    cp.sj_kvarn_sink = 128;
    cp.sj_kvarn_tail = 4096;
    cp.sj_kvarn_tail_max = 8192;
    const auto outputs = common_speculative_get_output_limits(cp.n_batch, parallel, 4);
    cp.n_outputs_max = outputs.total;
    cp.n_outputs_max_per_seq = outputs.per_seq;
    printf("RESERVE_PROBE CPU no_alloc: context=%u parallel=%u batch=%u ubatch=%u target_outputs=%u tight=%s\n",
            context_size, parallel, cp.n_batch, cp.n_ubatch, cp.n_outputs_max, common_get_env("LLAMA_MTP_RESERVE_TIGHT").c_str());
    fflush(stdout);
    llama_context_ptr target(llama_init_from_model(model.get(), cp));
    require(target != nullptr, "create production geometry target");
    llama_set_embeddings_nextn(target.get(), true, false);
    target->sched_reserve();
    {
        auto mctx = target->get_memory()->init_full();
        auto * graph = target->graph_reserve(1024, parallel, outputs.total, mctx.get(), true);
        require(graph != nullptr, "reserve probe target graph exists");
        model_ampere_reserve(graph, "target-prefill");
    }

    cp.ctx_type = LLAMA_CONTEXT_TYPE_MTP;
    cp.ctx_other = target.get();
    cp.n_rs_seq = 0;
    cp.sj_kvarn_bits_k = cp.sj_kvarn_bits_v = 0;
    cp.type_k = GGML_TYPE_TQ5_0;
    cp.type_v = GGML_TYPE_TURBO4_0;
    cp.n_outputs_max = parallel;
    cp.n_outputs_max_per_seq = 1;
    cp.draft_vocab_map = model_path ? "auto" : "docs/mtp-vocab/atx_65536.txt";
    llama_context_ptr draft(llama_init_from_model(model.get(), cp));
    require(draft != nullptr, "create production geometry draft");
    llama_set_embeddings_nextn(draft.get(), true, true);
    draft->sched_reserve();

    auto print_memory = [](const char * name, const llama_context * ctx) {
        size_t compute = 0;
        for (const auto & entry : llama_get_memory_breakdown(ctx)) {
            compute += entry.second.compute;
        }
        printf("RESERVE_PROBE CPU no_alloc %s compute = %.6f MiB (%zu bytes)\n", name, compute / 1048576.0, compute);
    };
    print_memory("target", target.get());
    print_memory("draft", draft.get());

    auto print_graph = [&](uint32_t rows, uint32_t n_outputs, const char * phase) {
        auto mctx = draft->get_memory()->init_full();
        auto * graph = draft->graph_reserve(rows, parallel, n_outputs, mctx.get(), true);
        require(graph != nullptr, "reserve probe graph exists");
        printf("RESERVE_PROBE graph %s rows=%u outputs=%u nodes=%d leaves=%d\n", phase, rows, n_outputs,
                graph->n_nodes, graph->n_leafs);
        auto print_tensor = [&](const ggml_tensor * tensor, int index) {
            printf("TENSOR %s %d %s %s %s %lld %lld %lld %lld %zu view=%s\n", phase, index, tensor->name,
                    ggml_op_name(tensor->op), ggml_type_name(tensor->type), (long long) tensor->ne[0],
                    (long long) tensor->ne[1], (long long) tensor->ne[2], (long long) tensor->ne[3],
                    ggml_nbytes(tensor), tensor->view_src ? tensor->view_src->name : "none");
        };
        for (int i = 0; i < graph->n_nodes; ++i) {
            print_tensor(graph->nodes[i], i);
        }
        for (int i = 0; i < graph->n_leafs; ++i) {
            const auto * tensor = graph->leafs[i];
            if (!tensor->buffer || ggml_backend_buffer_get_usage(tensor->buffer) != GGML_BACKEND_BUFFER_USAGE_WEIGHTS) {
                print_tensor(tensor, -i - 1);
            }
        }
        model_ampere_reserve(graph, phase);
    };
    print_graph(1024, parallel, "legacy-prefill");
    if (common_get_env("LLAMA_MTP_RESERVE_TIGHT") == "1") {
        print_graph(1024, 0, "tight-prefill");
        print_graph(64 + parallel, parallel, "tight-generation");
    }
    printf("PASS RESERVE_PROBE: real CPU no_alloc model graph and allocator measurements; no CUDA execution\n");
}

static void run_failed_helper(llama_model * model) {
    prefill_env_restore env;
    common_set_env("LLAMA_SHARED_COMPUTE", "1");
    llama_model_ptr helper_model(make_model());
    auto cp = llama_context_default_params();
    cp.n_ctx = 512;
    cp.n_batch = cp.n_ubatch = 32;
    cp.n_threads = cp.n_threads_batch = 2;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    llama_context_ptr target(llama_init_from_model(model, cp));
    require(target != nullptr, "create failed-helper target");
    cp.ctx_type = LLAMA_CONTEXT_TYPE_MTP;
    cp.ctx_other = target.get();
    // The CPU-only fixture rejects a device cache after selecting its compute donor.
    cp.moe_cache_size = 1;
    const size_t before = compute_shares;
    require(llama_init_from_model(helper_model.get(), cp) == nullptr, "helper initialization fails after donor selection");
    require(compute_shares == before + 1, "failed helper reached donor selection");
    cp.moe_cache_size = 0;
    llama_context_ptr helper(llama_init_from_model(helper_model.get(), cp));
    require(helper != nullptr, "retry helper initialization");
    require(compute_shares == before + 2, "target accepts shared helper after initialization failure");
    target->sched_reserve();
    helper.reset();
    target->sched_reserve();
    printf("PASS failed helper initialization, shared retry, target reserve and teardown\n");
}

// The second GGUF must reuse identical storage and retain it after the donor model is freed.
static void run_cuda_readonly_pin() {
#ifndef _WIN32
    constexpr size_t bytes = 32 * 1024 * 1024;
    auto reg = ggml_backend_reg_by_name("CUDA");
    require(reg != nullptr, "CUDA registration backend exists");
    auto pin = (bool (*)(void *, size_t)) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_host_pin");
    auto unpin = (void (*)(void *)) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_host_unpin");
    require(pin && unpin, "read-only host registration entry points exist");
    FILE * file = tmpfile();
    require(file != nullptr, "create large read-only mapping fixture");
    require(ftruncate(fileno(file), bytes) == 0, "size large read-only mapping fixture");
    llama_file source(file);
    {
        llama_mmap mapped(&source, 0);
        mapped.remap_private_writable(&source, 0, bytes);
        auto * data = (unsigned char *) mapped.addr();
        data[0] = 123;
        const bool pinned = pin(data, bytes);
        if (pinned) { unpin(data); }
        require(pinned, "register 32 MiB private file mapping without a second tensor allocation");
        require(data[0] == 123, "registration preserves private tensor contents");
        rewind(file);
        require(fgetc(file) == 0, "private mapped writes do not change model file");
    }
    fclose(file);
    printf("PASS CUDA registration of 32 MiB private dense mapping; model file unchanged\n");
#endif
}

static void run_weight_borrow(llama_model * source, bool cuda = false, bool pin_host = false) {
    const auto close_file = [](FILE * f) { fclose(f); };
    std::unique_ptr<FILE, decltype(close_file)> file(tmpfile(), close_file);
    require(file != nullptr, "create borrowed-weight fixture file");
    llama_model_saver saver(source);
    saver.add_kv_from_model();
    saver.add_tensors_from_model();
    const bool recurrent[] = { true, false, false };
    gguf_set_arr_data(saver.gguf_ctx, saver.llm_kv(LLM_KV_ATTENTION_RECURRENT_LAYERS).c_str(), GGUF_TYPE_BOOL, recurrent, 3);
    require(gguf_write_to_file_ptr(saver.gguf_ctx, file.get(), false), "write borrowed-weight fixture"); // saver.save(FILE *) was removed
    fflush(file.get());
    llama_model_params mp = llama_model_default_params();
    ggml_backend_dev_t devices[] = { nullptr };
    mp.devices = cuda ? nullptr : devices;
    mp.n_gpu_layers = cuda ? 999 : 0;
    mp.load_mode = LLAMA_LOAD_MODE_MMAP;
    mp.load_mtp = true;
    rewind(file.get());
    llama_model_ptr donor(cuda ? llama_model_load_from_file_ptr(file.get(), mp) : make_model());
    require(donor != nullptr, "load donor fixture");
    mp.tensor_borrow_from = donor.get();
#ifndef _WIN32
    if (pin_host && !cuda) {
        llama_mlock overflow;
        overflow.init(donor->tok_embd->data);
        overflow.grow_to(SIZE_MAX);
        require(overflow.locked_size() == 0, "overflowing lock size is refused");
        struct rlimit original;
        require(getrlimit(RLIMIT_MEMLOCK, &original) == 0, "read lock limit");
        auto denied = original;
        denied.rlim_cur = 0;
        require(setrlimit(RLIMIT_MEMLOCK, &denied) == 0, "deny host locking");
        rewind(file.get());
        llama_model_ptr failed(llama_model_load_from_file_ptr(file.get(), mp));
        const int restored = setrlimit(RLIMIT_MEMLOCK, &original);
        require(restored == 0, "restore host lock limit");
        require(!failed && borrowed_host_pin_failures > 0, "failed pin refuses helper loading");
    }
#endif
    const size_t pins_before = borrowed_host_pins;
    rewind(file.get());
    llama_model_ptr borrower(llama_model_load_from_file_ptr(file.get(), mp));
    require(borrower != nullptr, "load borrower fixture");
    require(borrower->output == donor->output && borrower->tok_embd == donor->tok_embd, "identical weights share tensor and storage");
    if (pin_host) {
        require(borrowed_host_pins > pins_before, "host storage was pinned during helper load");
        const size_t pins_after = borrowed_host_pins;
        rewind(file.get());
        llama_model_ptr repeated(llama_model_load_from_file_ptr(file.get(), mp));
        require(repeated && borrowed_host_pins == pins_after, "repeated borrowing reuses donor lock");
    }
    {
        prefill_env_restore env;
        common_set_env("LLAMA_SHARED_COMPUTE", "1");
        const cache_config config { "separate-file q8", GGML_TYPE_Q8_0, GGML_TYPE_Q8_0 };
        const size_t before = compute_shares;
        contexts reference(donor.get(), config);
        contexts separate(donor.get(), config, 128, COMMON_SPECULATIVE_TYPE_DRAFT_MTP_ADAPTIVE, 0, 2, 4096, borrower.get());
        require(compute_shares >= before + 2, "same-device contexts activate serialized compute sharing");
        prefill(reference, 0, 128, 0);
        prefill(separate, 0, 128, 0);
        separate.tgt->set_embeddings_nextn(false, false);
        separate.tgt->set_embeddings_nextn(true, false);
        separate.tgt->sched_reserve();
        prefill(reference, 128, 256, 0);
        prefill(separate, 128, 256, 0);
        const auto a = save(reference, 0), b = save(separate, 0);
        require(a.tgt == b.tgt && a.dft == b.dft && a.spec == b.spec, "separate-file state survives donor allocator reset");
    }
    float expected = 0;
    ggml_backend_tensor_get(donor->output, &expected, 0, sizeof(expected));
    const float changed = expected + 1.0f;
    ggml_backend_tensor_set(donor->output, &changed, 0, sizeof(changed));
    rewind(file.get());
    llama_model_ptr different(llama_model_load_from_file_ptr(file.get(), mp));
    require(different != nullptr && different->output != donor->output, "different bytes refuse weight sharing");
    require(different->tok_embd == donor->tok_embd, "other identical weight can still share");
    float actual = 0;
    ggml_backend_tensor_get(different->output, &actual, 0, sizeof(actual));
    require(actual == expected, "fallback loads helper bytes");
    donor.reset();
    ggml_backend_tensor_get(borrower->output, &actual, 0, sizeof(actual));
    require(actual == changed, "borrowed weight survives donor model destruction");
    printf("PASS %s separate-file weight borrowing, unequal-byte fallback, allocator replacement, donor lifetime\n", cuda ? "CUDA" : "CPU");
}

struct tail_result {
    std::vector<std::vector<float>> logits;
    llama_tokens tokens;
    schedule drafts;
};

static void prefill_tail(contexts & ctx, llama_pos from, llama_pos to) {
    while (from < to) {
        const llama_pos end = std::min(from + (llama_pos) llama_n_batch(ctx.tgt), to);
        llama_tokens tokens;
        for (llama_pos pos = from; pos < end; ++pos) {
            tokens.push_back(token_at(pos));
        }
        // Explicit calls preserve the ragged tail even when the recurrent splitter rebalances a logical batch.
        process(ctx, tokens, from, 0, false);
        require(llama_memory_seq_pos_max(llama_get_memory(ctx.tgt), 0) == end - 1, "prefill stores the final target position");
        from = end;
    }
}

static tail_result continue_tail(contexts & ctx, llama_pos pos) {
    tail_result result;
    common_speculative_begin(ctx.spec, 0, llama_tokens(pos, 0));
    for (int i = 0; i <= 16; ++i) {
        const float * logits = llama_get_logits_ith(ctx.tgt, -1);
        require(logits != nullptr, "final-position logits exist");
        result.logits.emplace_back(logits, logits + n_vocab);
        for (float value : result.logits.back()) {
            require(std::isfinite(value), "finite final-position logits");
        }
        if (i == 16) {
            break;
        }
        const llama_token token = std::max_element(logits, logits + n_vocab) - logits;
        result.tokens.push_back(token);
        process(ctx, { token }, pos++, 0);
        require(llama_memory_seq_pos_max(llama_get_memory(ctx.tgt), 0) == pos - 1, "continuation stores the final target position");
    }
    result.drafts = generate(ctx, 0, pos, 6, 2);
    require(result.drafts.widths == std::vector<size_t>({ 8, 8 }), "exercise full-depth MTP verification after prefill");
    return result;
}

static float compare_tail(const tail_result & got, const tail_result & ref, float atol = 1e-3f, float rtol = 1e-3f) {
    require(got.tokens == ref.tokens, "sixteen greedy continuation tokens match");
    require_schedule(got.drafts, ref.drafts, "MTP drafts after greedy continuation match");
    float max_error = 0.0f;
    require(got.logits.size() == ref.logits.size(), "all continuation logits exist");
    for (size_t step = 0; step < ref.logits.size(); ++step) {
        for (size_t token = 0; token < n_vocab; ++token) {
            const float expected = ref.logits[step][token];
            const float actual = got.logits[step][token];
            require(std::isfinite(expected) && std::isfinite(actual), "finite comparison logits");
            const float error = std::abs(actual - expected);
            max_error = std::max(max_error, error);
            if (error > atol + rtol * std::abs(expected)) {
                fprintf(stderr, "logit mismatch: step=%zu token=%zu expected=%g actual=%g error=%g\n", step, token, expected, actual, error);
                require(false, "final-position and continuation logits match within tolerance");
            }
        }
    }
    return max_error;
}

static void run_tail_chunks(llama_model * model, const cache_config & config, uint32_t ub, llama_pos remainder) {
    const llama_pos boundary = 512;
    const llama_pos end = boundary + remainder;
    contexts whole(model, config, 1024, COMMON_SPECULATIVE_TYPE_DRAFT_MTP_ADAPTIVE, 0, 1, 2048, nullptr, nullptr, true, nullptr, nullptr, 8, true);
    prefill_tail(whole, 0, end);
    const tail_result expected = continue_tail(whole, end);

    contexts split(model, config, ub, COMMON_SPECULATIVE_TYPE_DRAFT_MTP_ADAPTIVE, 0, 1, 2048, nullptr, nullptr, true, nullptr, nullptr, 8, true);
    prefill_tail(split, 0, boundary);
    const snapshot prefix = save(split, 0);
    prefill_tail(split, boundary, end);
    const tail_result cold = continue_tail(split, end);
    tail_result first_tail;
    first_tail.logits.push_back(cold.logits.front());
    llama_tokens tail;
    for (llama_pos pos = boundary; pos < end; ++pos) {
        tail.push_back(token_at(pos));
    }
    // Repeated all-output and final-output-only batches at the same positions exercise graph reuse and transitions.
    for (int repeat = 0; repeat < 3; ++repeat) {
        restore(split, prefix, 0);
        process(split, tail, boundary, 0);
        const float * logits = llama_get_logits_ith(split.tgt, -1);
        require(logits != nullptr, "all-output tail logits exist");
        tail_result current;
        current.logits.emplace_back(logits, logits + n_vocab);
        compare_tail(current, first_tail);
    }
    for (int repeat = 0; repeat < 3; ++repeat) {
        restore(split, prefix, 0);
        prefill_tail(split, boundary, end);
        const float * logits = llama_get_logits_ith(split.tgt, -1);
        require(logits != nullptr, "tail logits exist on repeated evaluation");
        tail_result current;
        current.logits.emplace_back(logits, logits + n_vocab);
        compare_tail(current, first_tail, 1e-6f, 1e-6f);
    }

    contexts resumed(model, config, ub, COMMON_SPECULATIVE_TYPE_DRAFT_MTP_ADAPTIVE, 0, 1, 2048, nullptr, nullptr, true, nullptr, nullptr, 8, true);
    restore(resumed, prefix, 0);
    require(llama_memory_seq_pos_max(llama_get_memory(resumed.tgt), 0) == boundary - 1, "restore prefix position");
    prefill_tail(resumed, boundary, end);
    const tail_result cached = continue_tail(resumed, end);
    const float cold_error = compare_tail(cold, expected);
    compare_tail(cached, expected);
    const float cache_error = compare_tail(cached, cold, 1e-6f, 1e-6f);
    printf("PASS tail %s ub=%u k=%u r=%d: 17 logit rows, greedy16, two depth-8 MTP rounds; max_abs split_vs_whole=%g restored_vs_cold=%g\n",
            config.name, ub, boundary / ub, remainder, cold_error, cache_error);
}

// LLAMA_KV_EMPTY_RESTORE_CLEAR and LLAMA_DEFAULTS are read on every restore, so the test can switch them
static void empty_restore_env(const char * name, const char * value) {
#ifdef _WIN32
    _putenv_s(name, value ? value : "");
#else
    if (value) {
        setenv(name, value, 1);
    } else {
        unsetenv(name);
    }
#endif
}

// on = the default (variable unset), off = 0
static void empty_restore_flag(bool on) {
    empty_restore_env("LLAMA_DEFAULTS", nullptr);
    empty_restore_env("LLAMA_KV_EMPTY_RESTORE_CLEAR", on ? nullptr : "0");
}

// SJ-KVaRN 4/4 hybrid (Qwen35): an empty single-sequence state over a live sequence; device != nullptr runs it on that GPU.
static void run_empty_seq_restore_sj(ggml_backend_dev_t device) {
    llama_model_ptr sj_model(make_model(false, {}, LLM_ARCH_QWEN35, device));
    auto cp = llama_context_default_params();
    cp.n_ctx = 512 * 3;
    cp.n_batch = cp.n_ubatch = 8;
    cp.n_seq_max = 3;
    cp.n_threads = cp.n_threads_batch = 2;
    cp.offload_kqv = device != nullptr;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp.kv_unified = false;
    cp.type_k = cp.type_v = GGML_TYPE_F16;
    cp.sj_kvarn_bits_k = cp.sj_kvarn_bits_v = 4;
    cp.sj_kvarn_body_type = GGML_TYPE_F32;
    cp.sj_kvarn_staging_type = GGML_TYPE_TQ6_0;
    cp.sj_kvarn_sink_type = GGML_TYPE_F16;
    cp.sj_kvarn_sink = 128;
    cp.sj_kvarn_tail = 128;
    cp.sj_kvarn_tail_max = 256;
    llama_context_ptr ctx(llama_init_from_model(sj_model.get(), cp));
    require(ctx != nullptr, "create SJ-KVaRN empty restore context");
    auto * hyb = dynamic_cast<llama_memory_hybrid *>(llama_get_memory(ctx.get()));
    require(hyb != nullptr && hyb->get_mem_attn()->is_sj_kvarn(), "hybrid SJ-KVaRN memory");
    auto snapshot = [&](llama_seq_id seq) {
        std::vector<uint8_t> bytes(llama_state_seq_get_size(ctx.get(), seq));
        require(!bytes.empty() && llama_state_seq_get_data(ctx.get(), bytes.data(), bytes.size(), seq) == bytes.size(), "save SJ-KVaRN empty restore fixture");
        return bytes;
    };
    const auto empty = snapshot(0);
    for (llama_seq_id seq : { 0, 2 }) {
        common_batch batch(ctx.get());
        for (llama_pos pos = 0; pos < 3; ++pos) { batch.add(token_at(pos + seq), pos, seq, true); }
        require(llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0, "populate SJ-KVaRN restore sequence");
    }
    const auto populated = snapshot(0);
    const auto other = snapshot(2);
    empty_restore_flag(false);
    require(llama_state_seq_set_data(ctx.get(), empty.data(), empty.size(), 0) == empty.size(), "SJ-KVaRN load empty sequence, flag off");
    require(hyb->get_mem_attn()->seq_pos_max(0) == 2 && snapshot(2) == other, "SJ-KVaRN flag off: empty restore leaves attn KV as it was");
    require(llama_state_seq_set_data(ctx.get(), populated.data(), populated.size(), 0) == populated.size(), "SJ-KVaRN restore populated sequence");
    empty_restore_flag(true);
    require(llama_state_seq_set_data(ctx.get(), empty.data(), empty.size(), 0) == empty.size(), "SJ-KVaRN load empty sequence over live destination");
    require(hyb->get_mem_attn()->seq_pos_min(0) == -1 && hyb->get_mem_attn()->seq_pos_max(0) == -1 &&
            llama_memory_seq_pos_max(llama_get_memory(ctx.get()), 0) == -1, "SJ-KVaRN empty restore removes destination KV");
    require(snapshot(0) == empty && snapshot(2) == other, "SJ-KVaRN empty restore preserves other sequence bytes");
    common_batch fresh(ctx.get());
    fresh.add(token_at(0), 0, 0, true);
    require(llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, fresh.get()) == 0, "SJ-KVaRN decode from pos 0 after empty restore");
    require(llama_state_seq_set_data(ctx.get(), populated.data(), populated.size(), 0) == populated.size(), "SJ-KVaRN restore populated sequence, flag on");
    require(snapshot(0) == populated && snapshot(2) == other, "SJ-KVaRN populated restore preserves other sequence");
    empty_restore_flag(false);
}

static void run_empty_seq_restore() {
    llama_model_ptr model(make_model(false, {}, LLM_ARCH_LLAMA));
    size_t cases = 0;
    for (auto type : { GGML_TYPE_F16, GGML_TYPE_Q8_0 }) {
        for (bool unified : { false, true }) {
            auto cp = llama_context_default_params();
            cp.n_ctx = 768;
            cp.n_batch = cp.n_ubatch = 8;
            cp.n_seq_max = 3;
            cp.n_threads = cp.n_threads_batch = 2;
            cp.offload_kqv = false;
            cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
            cp.kv_unified = unified;
            cp.type_k = cp.type_v = type;
            llama_context_ptr ctx(llama_init_from_model(model.get(), cp));
            require(ctx != nullptr, "create empty restore context");
            auto snapshot = [&](llama_seq_id seq) {
                std::vector<uint8_t> bytes(llama_state_seq_get_size(ctx.get(), seq));
                require(!bytes.empty() && llama_state_seq_get_data(ctx.get(), bytes.data(), bytes.size(), seq) == bytes.size(), "save empty restore fixture");
                return bytes;
            };
            const auto empty = snapshot(0);
            common_batch batch(ctx.get());
            for (llama_seq_id seq : { 0, 2 }) {
                for (llama_pos pos = 0; pos < 3; ++pos) { batch.add(token_at(pos + seq), pos, seq, true); }
            }
            require(llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0, "populate both restore sequences");
            const auto populated = snapshot(0);
            const auto other = snapshot(2);
            for (auto flags : { llama_state_seq_flags(0), llama_state_seq_flags(LLAMA_STATE_SEQ_FLAGS_KEEP_LAYOUT) }) {
                require(llama_memory_seq_pos_max(llama_get_memory(ctx.get()), 0) == 2, "destination has live rows before empty restore");
                // flag off: the base behaviour, the destination keeps its cells
                empty_restore_flag(false);
                require(llama_state_seq_set_data_ext(ctx.get(), empty.data(), empty.size(), 0, flags) == empty.size(), "load empty sequence, flag off");
                require(snapshot(0) == populated && snapshot(2) == other, "flag off: empty restore leaves the cache as it was");
                empty_restore_env("LLAMA_KV_EMPTY_RESTORE_CLEAR", nullptr);
                empty_restore_env("LLAMA_DEFAULTS", "legacy");
                require(llama_state_seq_set_data_ext(ctx.get(), empty.data(), empty.size(), 0, flags) == empty.size(), "load empty sequence, legacy defaults");
                require(snapshot(0) == populated && snapshot(2) == other, "legacy defaults: empty restore leaves the cache as it was");
                empty_restore_flag(true);
                require(llama_state_seq_set_data_ext(ctx.get(), empty.data(), empty.size(), 0, flags) == empty.size(), "load empty sequence over live destination");
                require(llama_memory_seq_pos_min(llama_get_memory(ctx.get()), 0) == -1 &&
                        llama_memory_seq_pos_max(llama_get_memory(ctx.get()), 0) == -1, "empty restore removes destination KV");
                require(snapshot(0) == empty && snapshot(2) == other, "empty restore preserves other sequence bytes");
                require(llama_state_seq_set_data(ctx.get(), populated.data(), populated.size(), 0) == populated.size(), "restore populated sequence with empty file streams");
                require(snapshot(0) == populated && snapshot(2) == other, "empty file streams preserve populated restore and other sequence");
                empty_restore_flag(false);
                ++cases;
            }
        }
    }
    run_empty_seq_restore_sj(nullptr);
    ++cases;
    require(cases == 9, "all empty restore cases ran");
    printf("EMPTY_SEQ_RESTORE CPU cases=9/9 f16 q8_0 sjkvarn4 unified split flag_off_keep empty_clear populated_restore other_sequence_bytes PASS\n");
}

static void run_memoryless_state(llama_model * model, const char * path) {
    auto cp = llama_context_default_params();
    cp.n_ctx = 512;
    cp.n_batch = cp.n_ubatch = 32;
    cp.n_threads = cp.n_threads_batch = 2;
    llama_context_ptr with_memory(llama_init_from_model(model, cp));
    require(with_memory && llama_get_memory(with_memory.get()), "create memory-bearing context");
    llama_model_ptr empty_model(make_model());
    empty_model->hparams.vocab_only = true;
    llama_context_ptr empty(llama_init_from_model(empty_model.get(), cp));
    require(empty && !llama_get_memory(empty.get()), "create memoryless context");
    model_geometry g;
    g.layers = 2;
    g.head_dim = g.rope_dim = 128;
    llama_model_ptr target_model(make_model(false, g, LLM_ARCH_GEMMA4));
    llama_context_ptr target(llama_init_from_model(target_model.get(), cp));
    require(target != nullptr, "create Gemma target context");
    g.embd = 128;
    llama_model_ptr draft_model(make_model(false, g, LLM_ARCH_GEMMA4_ASSISTANT));
    cp.ctx_other = target.get();
    cp.ctx_type = LLAMA_CONTEXT_TYPE_MTP;
    llama_context_ptr draft(llama_init_from_model(draft_model.get(), cp));
    require(draft != nullptr, "create Gemma assistant context");
    auto * target_kv = dynamic_cast<llama_kv_cache_iswa *>(llama_get_memory(target.get()));
    auto * draft_kv = dynamic_cast<llama_kv_cache_iswa *>(llama_get_memory(draft.get()));
    require(target_kv && draft_kv, "Gemma target and assistant have non-null shared KV wrappers");
    auto * target_base = target_kv->get_base()->get_k_storage(1);
    auto * target_swa = target_kv->get_swa()->get_k_storage(0);
    auto * draft_base = draft_kv->get_base()->get_k_storage(1);
    auto * draft_swa = draft_kv->get_swa()->get_k_storage(0);
    require(target_base && target_swa && draft_base && draft_swa &&
            target_base->data && target_swa->data &&
            target_base->data == draft_base->data && target_swa->data == draft_swa->data,
            "Gemma assistant borrows both target cache tensors");
    const llama_token tokens[] = { 3, 7 };
    for (auto * ctx : { draft.get(), empty.get() }) {
        for (size_t count : { size_t(0), size_t(2) }) {
            const size_t saved = llama_state_seq_save_file(ctx, path, 0, tokens, count);
            require(saved == 12 + count*sizeof(llama_token), "empty payload file size");
            size_t count_out = SIZE_MAX;
            require(llama_state_seq_load_file(ctx, path, 0, nullptr, 0, &count_out) == 12 && count_out == count,
                    "probe empty payload token count");
            llama_token actual[] = { -1, -1 };
            require(llama_state_seq_load_file(ctx, path, 0, actual, 2, &count_out) == saved && count_out == count,
                    "restore empty payload");
            require(std::equal(tokens, tokens + count, actual), "restore token bytes");
            require(llama_state_seq_load_file(with_memory.get(), path, 0, actual, 2, &count_out) == 0,
                    "memory-bearing context rejects empty payload");
            if (count) {
                require(llama_state_seq_load_file(ctx, path, 0, actual, 1, &count_out) == 0,
                        "token capacity remains enforced");
            }
            {
                llama_file file(path, "ab");
                file.write_u32(1);
            }
            require(llama_state_seq_load_file(ctx, path, 0, actual, 2, &count_out) == 0,
                    "empty-state context rejects trailing payload");
        }
    }
    require(std::remove(path) == 0, "remove sequence fixture");
    printf("PASS shared Gemma KV and memoryless sequence files: zero/two tokens, count probe, exact restore, malformed payload and capacity refusal\n");
}

// [V08-M] port of 82e8d4386: LLAMA_MTP_CHAIN_MERGE=1 keeps the chain's draft tokens, rows (within rounding) and the
// stored K/V of a Qwen3.5 chain decode, engages only on exactly "1" with catch-up rows present, and survives graph reuse.
static bool chain_merge_eval(ggml_tensor * tensor, bool ask, void * user_data) {
    const bool merged = std::strncmp(tensor->name, "mtp_chain_merged_first", 22) == 0;
    if (ask) { return merged; }
    if (merged) { ++*static_cast<size_t *>(user_data); }
    return true;
}

static void run_chain_merge(bool cuda) {
    struct env_restore {
        std::string merge = common_get_env("LLAMA_MTP_CHAIN_MERGE");
        ~env_restore() { common_set_env("LLAMA_MTP_CHAIN_MERGE", merge); }
    } env;
    common_set_env("LLAMA_MTP_CHAIN_MERGE", "0");
    auto * device = cuda ? ggml_backend_dev_by_name("CUDA0") : nullptr;
    require(!cuda || (device && ggml_backend_dev_type(device) == GGML_BACKEND_DEVICE_TYPE_GPU), "merge CUDA0 is required");
    llama_model_ptr model(make_model(false, {}, LLM_ARCH_QWEN35, device));
    const cache_config configs[] = {
        { "f16/f16", GGML_TYPE_F16, GGML_TYPE_F16 },
        { "q8_0/q8_0", GGML_TYPE_Q8_0, GGML_TYPE_Q8_0 },
    };
    auto close_rows = [](const std::vector<float> & got, const std::vector<float> & expected) {
        require(got.size() == expected.size(), "merge row shape");
        for (size_t i = 0; i < got.size(); ++i) {
            require(std::isfinite(got[i]) && std::isfinite(expected[i]) &&
                    std::abs(got[i] - expected[i]) <= 1e-3f * (1.0f + std::abs(expected[i])), "merge preserves row math");
        }
    };
    for (const auto & config : configs) {
        size_t merged_nodes = 0, cases = 0;
        contexts reference(model.get(), config, 16, COMMON_SPECULATIVE_TYPE_DRAFT_MTP, 16, 1, 512);
        contexts candidate(model.get(), config, 16, COMMON_SPECULATIVE_TYPE_DRAFT_MTP, 16, 1, 512,
                nullptr, nullptr, false, chain_merge_eval, &merged_nodes);
        require(llama_set_sampler(reference.dft, 0, nullptr) && llama_set_sampler(candidate.dft, 0, nullptr), "detach direct merge samplers");
        // The common MTP driver can defer prefill; seed the draft KV directly.
        std::vector<float> prefix_hidden(7*n_embd);
        for (int row = 0; row < 7; ++row) {
            for (size_t col = 0; col < n_embd; ++col) { prefix_hidden[size_t(row)*n_embd + col] = float(row + 1) / float(col + 7); }
        }
        for (auto * ctx : { reference.dft, candidate.dft }) {
            llama_set_mtp_chain(ctx, false);
            common_batch batch(ctx);
            for (int row = 0; row < 7; ++row) {
                const int i = batch.add(token_at(row), row, 0, row == 6);
                require(batch.set_embd(i, { prefix_hidden.data() + size_t(row)*n_embd, 1, n_embd }), "attach merge prefix input");
            }
            require(llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, checked_embedding_batch(batch, prefix_hidden, n_embd)) == 0,
                    "seed merge draft prefix");
            require(llama_memory_seq_pos_max(llama_get_memory(ctx), 0) == 6, "merge prefix stores seven real draft rows");
        }
        const auto prefix_reference = save(reference.dft, 0), prefix_candidate = save(candidate.dft, 0);
        const llama_pos begin = llama_memory_seq_pos_max(llama_get_memory(reference.dft), 0) + 1;
        require(begin == 7 && llama_memory_seq_pos_max(llama_get_memory(candidate.dft), 0) + 1 == begin,
                "merge draft prefixes agree");
        auto restore_prefix = [begin](llama_context * ctx, const std::vector<uint8_t> & state) {
            require(llama_state_seq_set_data_ext(ctx, state.data(), state.size(), 0,
                    LLAMA_STATE_SEQ_FLAGS_KEEP_LAYOUT) == state.size(), "merge restores draft prefix");
            require(llama_memory_seq_pos_max(llama_get_memory(ctx), 0) == begin - 1, "merge restore removes later draft rows");
        };
        for (int catchup : { 0, 1, 3 }) {
            for (int depth : { 1, 3 }) {
                for (int top_k : { 0, 4 }) {
                    const float uniforms[] = { 0.173f, 0.619f, 0.937f };
                    const size_t payload = top_k ? LLAMA_MTP_CHAIN_ROW(top_k) : 2;
                    std::vector<float> hidden(size_t(catchup + depth) * n_embd, 1000.0f);
                    for (int row = 0; row <= catchup; ++row) {
                        for (size_t col = 0; col < n_embd; ++col) { hidden[size_t(row)*n_embd + col] = float(row + 1) / float(col + 7); }
                    }
                    auto decode = [&](llama_context * ctx) {
                        common_batch batch(ctx);
                        for (int row = 0; row < catchup + depth; ++row) {
                            const int i = batch.add(row <= catchup ? token_at(begin + row) : 0, begin + row, 0, row >= catchup);
                            require(batch.set_embd(i, { hidden.data() + size_t(row)*n_embd, 1, n_embd }), "attach merge input");
                        }
                        llama_set_mtp_chain_sampling(ctx, top_k, 1.0f, 0.95f, 0.0f, uniforms, depth);
                        llama_set_mtp_chain(ctx, true);
                        require(llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, checked_embedding_batch(batch, hidden, n_embd)) == 0, "merge chain decode");
                        const float * logits = llama_get_logits(ctx), * rows = llama_get_embeddings_nextn(ctx);
                        require(logits && rows, "merge outputs exist");
                        return std::make_pair(std::vector<float>(logits, logits + depth*payload),
                                std::vector<float>(rows, rows + depth*n_embd));
                    };
                    restore_prefix(reference.dft, prefix_reference);
                    common_set_env("LLAMA_MTP_CHAIN_MERGE", "0");
                    const auto expected = decode(reference.dft);
                    bool was_enabled = false;
                    for (const char * mode : { "0", "1", "1", "0", "yes", "1" }) {
                        restore_prefix(candidate.dft, prefix_candidate);
                        const size_t before = merged_nodes;
                        const auto reused = llama_perf_context(candidate.dft).n_reused;
                        common_set_env("LLAMA_MTP_CHAIN_MERGE", mode);
                        const auto got = decode(candidate.dft);
                        const bool enabled = std::strcmp(mode, "1") == 0;
                        require(candidate.dft->get_cparams().mtp_chain_merge == enabled, "merge requires exact opt-in");
                        if (merged_nodes - before != size_t(enabled && catchup > 0)) {
                            fprintf(stderr, "MTP_CHAIN_MERGE %s %s catchup=%d depth=%d top_k=%d mode=%s merged_blocks=%zu expected=%d reused=%lld\n",
                                    cuda ? "CUDA0" : "CPU", config.name, catchup, depth, top_k, mode,
                                    merged_nodes - before, int(enabled && catchup > 0),
                                    (long long) (llama_perf_context(candidate.dft).n_reused - reused));
                        }
                        require(merged_nodes - before == size_t(enabled && catchup > 0), "merged block actually executes or falls back");
                        require(!enabled || !was_enabled || llama_perf_context(candidate.dft).n_reused > reused, "merged graph is reused after restore");
                        was_enabled = enabled;
                        close_rows(got.first, expected.first);
                        close_rows(got.second, expected.second);
                        for (int row = 0; row < depth; ++row) { require(got.first[row*payload] == expected.first[row*payload], "merge chosen draft token"); }
                    }
                    // A scalar continuation reads the K/V written by the catch-up and chain rows.
                    std::vector<float> continuation(n_embd, 0.25f);
                    std::vector<float> expected_next;
                    for (auto * ctx : { reference.dft, candidate.dft }) {
                        llama_set_mtp_chain(ctx, false);
                        llama_set_mtp_chain_sampling(ctx, 0, 1.0f, 1.0f, 0.0f, nullptr, 0);
                        require(!ctx->get_cparams().mtp_chain_merge, "scalar decode clears merge");
                        common_batch batch(ctx);
                        const int row = batch.add(token_at(begin + catchup + depth), begin + catchup + depth, 0, true);
                        require(batch.set_embd(row, { continuation.data(), 1, n_embd }), "attach merge continuation");
                        require(llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, checked_embedding_batch(batch, continuation, n_embd)) == 0, "merge scalar continuation");
                        const float * logits = llama_get_logits(ctx);
                        require(logits, "merge continuation output");
                        const std::vector<float> next(logits, logits + n_vocab);
                        if (expected_next.empty()) { expected_next = next; } else { close_rows(next, expected_next); }
                    }
                    ++cases;
                }
            }
        }
        require(cases == 12 && merged_nodes == 24, "all merge cases and actual combined blocks ran");
        printf("MTP_CHAIN_MERGE %s %s cases=12/12 merged_blocks=24 greedy_sampled rounding_budget restore reuse optin_fallback continuation PASS\n", cuda ? "CUDA0" : "CPU", config.name);
    }
}

// Verify hybrid 4-gram prompt-lookup relay + built-in MTP state synchronization across:
//   1. Multi-user mixed round (seq 0 hits hybrid 4-gram while seq 1 runs MTP -> on_skip_draft prunes rejected deferred rows)
//   2. All-slot hybrid 4-gram round (ZERO MTP draft forward evaluations)
//   3. Partial hybrid 4-gram rollback followed by transition back to MTP -> bit-identical MTP draft vs fresh control!
static void run_hybrid_ngram_mtp_sync(llama_model * model) {
    struct env_guard {
        const char * key;
        std::string old_val;
        bool had = false;
        env_guard(const char * k, const char * v) : key(k) {
            if (const char * e = std::getenv(k)) {
                had = true;
                old_val = e;
            }
            if (v) {
                common_set_env(k, v);
            } else {
                unsetenv(k);
            }
        }
        ~env_guard() {
            if (had) {
                common_set_env(key, old_val);
            } else {
                unsetenv(key);
            }
        }
    };

    const cache_config config { "hybrid-ngram MTP sync", GGML_TYPE_F16, GGML_TYPE_F16 };
    env_guard g_defer("LLAMA_SPEC_DEFER_CATCHUP", "1");
    env_guard g_hm("LLAMA_SPEC_HYBRID_NGRAM", "1");
    env_guard g_cmin("LLAMA_SPEC_HYBRID_NGRAM_COLD_MIN", "4");
    env_guard g_start("LLAMA_SPEC_HYBRID_NGRAM_START", "6");

    // Distinct token alphabets per slot (within n_vocab = 32)
    // Seq 0 prompt uses tokens [0..15] with an explicit repeated 4-gram {1,2,3,4} -> {5,6,7,8,9,10}
    llama_tokens hist0 = { 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 0, 1, 2, 3 };
    llama_token  last0 = 4;
    // Seq 1 prompt uses tokens [16..31] with no repeat at end initially
    llama_tokens hist1 = { 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 16, 18, 20, 22 };
    llama_token  last1 = 24;

    contexts hybrid_ctx(model, config, /*batch_size=*/ 32, COMMON_SPECULATIVE_TYPE_DRAFT_MTP_ADAPTIVE, /*ubatch_size=*/ 32, /*parallel=*/ 2, /*context_per_seq=*/ 512);
    common_speculative_begin(hybrid_ctx.spec, 0, hist0);
    common_speculative_begin(hybrid_ctx.spec, 1, hist1);

    process(hybrid_ctx, hist0, 0, 0);
    process(hybrid_ctx, hist1, 0, 1);
    llama_pos pos0 = (llama_pos) hist0.size();
    llama_pos pos1 = (llama_pos) hist1.size();

    common_params_sampling greedy;
    greedy.temp = 0.0f;

    // Round 1 (mixed multi-user): seq 0 hits hybrid 4-gram; seq 1 misses and runs MTP
    {
        llama_tokens d0, d1;
        std::vector<std::vector<llama_token_data>> q0 = { { { 1, 0.0f, 1.0f } } }; // must be cleared on hybrid hit
        auto & dp0 = common_speculative_get_draft_params(hybrid_ctx.spec, 0);
        dp0 = {};
        dp0.drafting = true; dp0.pos0 = pos0; dp0.id_last = last0; dp0.prompt = &hist0; dp0.result = &d0;
        dp0.sampling = &greedy; dp0.result_q = &q0; dp0.n_hybrid_ngram_max = 16; dp0.n_hybrid_ngram_rs_cap = -1;

        auto & dp1 = common_speculative_get_draft_params(hybrid_ctx.spec, 1);
        dp1 = {};
        dp1.drafting = true; dp1.pos0 = pos1; dp1.id_last = last1; dp1.prompt = &hist1; dp1.result = &d1;
        dp1.sampling = &greedy; dp1.n_hybrid_ngram_max = 16; dp1.n_hybrid_ngram_rs_cap = -1;

        common_speculative_draft(hybrid_ctx.spec);
        require(d0 == (llama_tokens{ 5, 6, 7, 8, 9, 10 }), "seq 0 hybrid 4-gram span matches prompt continuation");
        require(q0.empty(), "seq 0 hybrid 4-gram hit clears result_q for exact point-mass verification");
        require(!d1.empty() && d1.size() <= 4, "seq 1 fell through to MTP drafter");

        // Verify both in one multi-user batch
        common_batch vb(hybrid_ctx.tgt);
        vb.add(last0, pos0, 0, true);
        for (size_t i = 0; i < d0.size(); ++i) { vb.add(d0[i], pos0 + 1 + (llama_pos) i, 0, true); }
        vb.add(last1, pos1, 1, true);
        for (size_t i = 0; i < d1.size(); ++i) { vb.add(d1[i], pos1 + 1 + (llama_pos) i, 1, true); }
        require(llama_process(hybrid_ctx.tgt, LLAMA_PROCESS_TYPE_DECODE, vb.get()) == 0, "mixed verify decode");
        require(common_speculative_process(hybrid_ctx.spec, vb), "mixed verify MTP process");

        // Full accept on seq 0 (6/6), partial accept on seq 1 (1 token)
        common_speculative_accept(hybrid_ctx.spec, 0, 6);
        require(common_speculative_last_round_copy(hybrid_ctx.spec, 0), "seq 0 marked as copy/hybrid round");
        common_speculative_accept(hybrid_ctx.spec, 1, 1);
        require(!common_speculative_last_round_copy(hybrid_ctx.spec, 1), "seq 1 marked as MTP round");

        hist0.push_back(last0);
        for (size_t i = 0; i < 6; ++i) { hist0.push_back(d0[i]); }
        last0 = 11; // continues prompt copy
        pos0 += 7;

        hist1.push_back(last1);
        hist1.push_back(d1[0]);
        last1 = 19; // prepares 4-gram {16,17,18,19} on next setup
        pos1 += 2;
        require(llama_memory_seq_rm(llama_get_memory(hybrid_ctx.tgt), 1, pos1, -1), "seq 1 target rollback");
        require(llama_memory_seq_rm(llama_get_memory(hybrid_ctx.dft), 1, pos1, -1), "seq 1 draft rollback");
    }

    // Round 2 (all-slot hybrid hit): verify ZERO MTP draft forward evals when all slots hit hybrid 4-gram
    // Give seq 1 a matching 4-gram suffix by appending {16,17,18} -> id_last=19
    {
        llama_tokens bridge = { last1, 16, 17, 18 };
        process(hybrid_ctx, bridge, pos1, 1);
        common_speculative_accept(hybrid_ctx.spec, 1, 3);
        hist1.insert(hist1.end(), bridge.begin(), bridge.end());
        pos1 += (llama_pos) bridge.size();
        last1 = 19;

        llama_tokens d0, d1;
        auto & dp0 = common_speculative_get_draft_params(hybrid_ctx.spec, 0);
        dp0 = {};
        dp0.drafting = true; dp0.pos0 = pos0; dp0.id_last = last0; dp0.prompt = &hist0; dp0.result = &d0;
        dp0.sampling = &greedy; dp0.n_hybrid_ngram_max = 16; dp0.n_hybrid_ngram_rs_cap = -1;

        auto & dp1 = common_speculative_get_draft_params(hybrid_ctx.spec, 1);
        dp1 = {};
        dp1.drafting = true; dp1.pos0 = pos1; dp1.id_last = last1; dp1.prompt = &hist1; dp1.result = &d1;
        dp1.sampling = &greedy; dp1.n_hybrid_ngram_max = 16; dp1.n_hybrid_ngram_rs_cap = -1;

        llama_synchronize(hybrid_ctx.dft);
        const auto perf_before = llama_perf_context(hybrid_ctx.dft);
        common_speculative_draft(hybrid_ctx.spec);
        llama_synchronize(hybrid_ctx.dft);
        const auto perf_after = llama_perf_context(hybrid_ctx.dft);

        require(d0.size() == 14, "seq 0 AIMD stepped up from 6 -> 14 on full accept");
        require(d1.size() == 6 && d1[0] == 20, "seq 1 hit hybrid 4-gram");
        require(perf_after.n_eval == perf_before.n_eval && perf_after.n_p_eval == perf_before.n_p_eval,
                "all-slot hybrid 4-gram round ran ZERO MTP draft evaluations");

        // Save pre-wide-verify checkpoint (mirrors server-context.cpp when draft.size() > llama_n_rs_seq(ctx_tgt)),
        // verify seq 0's wide 14-token hybrid span, simulate partial acceptance (2/14) via checkpoint restore + replay!
        const snapshot pre_wide = save(hybrid_ctx, 0);
        llama_tokens v0 = { last0 };
        v0.insert(v0.end(), d0.begin(), d0.end());
        process(hybrid_ctx, v0, pos0, 0);

        // Partial accept (2/14): restore pre-wide checkpoint, trim KV, replay accepted prefix [last0, d0[0], d0[1]]
        restore(hybrid_ctx, pre_wide, 0);
        require(llama_memory_seq_rm(llama_get_memory(hybrid_ctx.tgt), 0, pos0, -1), "seq 0 wide checkpoint target trim");
        require(llama_memory_seq_rm(llama_get_memory(hybrid_ctx.dft), 0, pos0, -1), "seq 0 wide checkpoint draft trim");
        llama_tokens replay0 = { last0, d0[0], d0[1] };
        process(hybrid_ctx, replay0, pos0, 0);
        common_speculative_accept(hybrid_ctx.spec, 0, 2, -1, (int32_t) d0.size());

        hist0.push_back(last0);
        hist0.push_back(d0[0]);
        hist0.push_back(d0[1]);
        pos0 += 3;
        last0 = 31; // non-matching token to force clean transition back to MTP
    }

    // Round 3: Seq 0 transitions back to MTP after hybrid 4-gram streak + partial rollback.
    // Must produce 100% BIT-IDENTICAL MTP draft as a fresh control context with hybrid 4-gram OFF!
    llama_tokens hybrid_after_draft;
    {
        auto & dp0 = common_speculative_get_draft_params(hybrid_ctx.spec, 0);
        dp0 = {};
        dp0.drafting = true; dp0.pos0 = pos0; dp0.id_last = last0; dp0.prompt = &hist0; dp0.result = &hybrid_after_draft;
        dp0.sampling = &greedy; dp0.n_hybrid_ngram_max = 16; dp0.n_hybrid_ngram_rs_cap = -1;
        common_speculative_draft(hybrid_ctx.spec);
        require(!hybrid_after_draft.empty(), "seq 0 transitioned back to MTP cleanly");
    }

    llama_tokens control_draft;
    {
        env_guard g_hm_off("LLAMA_SPEC_HYBRID_NGRAM", "0");
        contexts ctrl_ctx(model, config, /*batch_size=*/ 32, COMMON_SPECULATIVE_TYPE_DRAFT_MTP_ADAPTIVE, /*ubatch_size=*/ 32, /*parallel=*/ 1, /*context_per_seq=*/ 512);
        common_speculative_begin(ctrl_ctx.spec, 0, hist0);
        process(ctrl_ctx, hist0, 0, 0);
        auto & dp = common_speculative_get_draft_params(ctrl_ctx.spec, 0);
        dp = {};
        dp.drafting = true; dp.pos0 = (llama_pos) hist0.size(); dp.id_last = last0; dp.prompt = &hist0; dp.result = &control_draft;
        dp.sampling = &greedy;
        common_speculative_draft(ctrl_ctx.spec);
        require(!control_draft.empty(), "control MTP drafted cleanly");
    }

    require(hybrid_after_draft == control_draft, "MTP draft after hybrid 4-gram streak + partial rollback is bit-identical to control");
    printf("HYBRID_NGRAM_MTP_SYNC multi_user_mixed zero_dft_eval partial_rollback bit_identical_transition PASS\n");
}

int main(int argc, char ** argv) {
    const bool reserve_probe = (argc == 4 || argc == 5) && std::strcmp(argv[1], "--reserve-probe") == 0;
    common_log_set_verbosity_thold(LOG_LEVEL_ERROR);
    llama_log_set([](ggml_log_level level, const char * text, void * user_data) {
        if (std::strstr(text, "graph_reserve: reserving a graph for ubatch") != nullptr) { ++graph_reservations; }
        if (std::strstr(text, "draft vocabulary shortlist: 16 of 32 tokens ") != nullptr) { ++half_vocab_maps; }
        if (std::strstr(text, "compact draft head: type f32, n_sel 16,") != nullptr) { ++half_vocab_compact_heads; }
        if (std::strstr(text, "MTP pool store-only inputs validated (") != nullptr) { ++pool_store_fills; }
        if (std::strstr(text, "[GEMMA4-FB] ENGAGED") != nullptr) { ++gemma_fb_engaged; }
        if (std::strstr(text, "[GEMMA4-FB] READY") != nullptr) { ++gemma_fb_ready; }
        if (std::strstr(text, "pinned borrowed host ") != nullptr) { ++borrowed_host_pins; }
        if (std::strstr(text, "cannot pin borrowed host tensor ") != nullptr) { ++borrowed_host_pin_failures; }
        if (std::strstr(text, "MTP context will share the target context's compute buffers") != nullptr) {
            ++compute_shares;
        }
        if (std::strstr(text, "MTP prefill compute =") != nullptr) {
            ++scratch_borrows;
        }
        if (std::strstr(text, "released MTP KV scratch;") != nullptr) {
            ++scratch_releases;
        }
        if (std::strstr(text, "retrying with serialized compute") != nullptr) {
            ++scratch_fallbacks;
        }
        if (level >= (user_data ? GGML_LOG_LEVEL_INFO : GGML_LOG_LEVEL_ERROR)) {
            fputs(text, stderr);
        }
    }, reserve_probe ? &argc : nullptr);
    const bool pin_host = argc == 2 && (std::strcmp(argv[1], "--host-pin-only") == 0 || std::strcmp(argv[1], "--host-pin-cuda-only") == 0);
    const bool cuda_sharing = argc == 2 && (std::strcmp(argv[1], "--cuda-sharing-only") == 0 || std::strcmp(argv[1], "--host-pin-cuda-only") == 0);
    const bool feedback_cuda = argc == 2 && std::strcmp(argv[1], "--device-feedback-cuda-only") == 0;
    const bool gemma_feedback_cuda = argc == 2 && std::strcmp(argv[1], "--gemma4-feedback-cuda-only") == 0;
    const bool pipe_cuda = argc == 2 && std::strcmp(argv[1], "--pipe-cuda-only") == 0;
    if (pipe_cuda) { common_set_env("GGML_SCHED_UPLOAD_KERNEL", "1"); }
    const bool chain_cuda = argc == 2 && std::strcmp(argv[1], "--qwen4exp-chain-cuda-only") == 0;
    const bool compact_cuda = argc == 2 && std::strcmp(argv[1], "--qwen4exp-compact-cuda-only") == 0;
    const bool full_head_cuda = argc == 2 && std::strcmp(argv[1], "--qwen4exp-full-head-cuda-only") == 0;
    const bool pool_store_cuda = argc == 2 && std::strcmp(argv[1], "--qwen4exp-pool-store-cuda-only") == 0;
    if (pin_host) { common_set_env("LLAMA_MTP_PIN_BORROWED_HOST", "1"); }
    const bool indexer_layout_cuda = argc == 2 && std::strcmp(argv[1], "--qwen4exp-indexer-layout-cuda-only") == 0;
    const bool selfcommit_cuda = argc == 2 && std::strcmp(argv[1], "--qwen4exp-selfcommit-cuda-only") == 0;
    const bool pool_cuda = argc == 2 && std::strcmp(argv[1], "--qwen4exp-pool-cuda-only") == 0;
    const bool compact_pool_cuda = argc == 2 && std::strcmp(argv[1], "--qwen4exp-compact-pool-cuda-only") == 0;
    const bool idx_ring_cuda = argc == 2 && std::strcmp(argv[1], "--qwen4exp-idx-ring-cuda-only") == 0;
    const bool defer_math_cuda = argc == 3 && std::strcmp(argv[1], "--bookkeep-defer-math-cuda") == 0;
    const bool chain_merge = argc == 2 && (std::strcmp(argv[1], "--chain-merge-only") == 0 || std::strcmp(argv[1], "--chain-merge-cuda-only") == 0);
    const bool chain_merge_cuda = chain_merge && std::strcmp(argv[1], "--chain-merge-cuda-only") == 0;
    if (cuda_sharing || feedback_cuda || gemma_feedback_cuda || pipe_cuda || chain_cuda || compact_cuda || full_head_cuda || pool_store_cuda || pool_cuda ||
            defer_math_cuda || indexer_layout_cuda || selfcommit_cuda || compact_pool_cuda || idx_ring_cuda || chain_merge_cuda) { ggml_backend_load_all(); }
    llama_backend_init();
    int failed = 0;
    llama_model * model = nullptr;
    try {
        if (chain_merge) {
            run_chain_merge(chain_merge_cuda);
            llama_backend_free();
            return 0;
        }
        if (argc == 2 && std::strcmp(argv[1], "--empty-seq-restore-only") == 0) {
            run_empty_seq_restore();
            llama_backend_free();
            return 0;
        }
        if (argc == 4 && std::strcmp(argv[1], "--empty-seq-restore-only") == 0 && std::strcmp(argv[2], "--device") == 0) {
            ggml_backend_load_all();
            ggml_backend_dev_t device = ggml_backend_dev_by_name(argv[3]);
            require(device != nullptr && ggml_backend_dev_type(device) == GGML_BACKEND_DEVICE_TYPE_GPU, "requested GPU device exists");
            run_empty_seq_restore_sj(device);
            printf("EMPTY_SEQ_RESTORE %s sjkvarn4 flag_off_keep empty_clear decode_pos0 other_sequence_bytes PASS\n", argv[3]);
            llama_backend_free();
            return 0;
        }
        if (argc >= 2 && std::strcmp(argv[1], "--tail-chunks") == 0) {
            ggml_backend_dev_t device = nullptr;
            if (argc == 4 && std::strcmp(argv[2], "--device") == 0) {
                ggml_backend_load_all();
                device = ggml_backend_dev_by_name(argv[3]);
                require(device != nullptr && ggml_backend_dev_type(device) == GGML_BACKEND_DEVICE_TYPE_GPU, "requested GPU device exists");
            } else {
                require(argc == 2, "usage: --tail-chunks [--device CUDA0]");
            }
            model = make_model(false, {}, LLM_ARCH_QWEN35, device);
            const cache_config configs[] = {
                { "f16/f16", GGML_TYPE_F16, GGML_TYPE_F16 },
                { "SJ-KVaRN 4/4", GGML_TYPE_F16, GGML_TYPE_F16, 4, 4 },
            };
            for (const auto & config : configs) {
                for (uint32_t ub : { 64, 32 }) {
                    for (llama_pos remainder = 1; remainder <= 9; ++remainder) {
                        try {
                            run_tail_chunks(model, config, ub, remainder);
                        } catch (const std::exception & error) {
                            fprintf(stderr, "FAIL tail %s ub=%u r=%d: %s\n", config.name, ub, remainder, error.what());
                            ++failed;
                        }
                    }
                }
            }
            llama_model_free(model);
            llama_backend_free();
            return failed ? 1 : 0;
        }
        if (argc >= 2 && std::strcmp(argv[1], "--sj-draft") == 0) {
            // the SJ-KVaRN draft cache cases (chained drafting, image gap with save/restore) on one device
            ggml_backend_dev_t device = nullptr;
            if (argc == 4 && std::strcmp(argv[2], "--device") == 0) {
                ggml_backend_load_all();
                device = ggml_backend_dev_by_name(argv[3]);
                require(device != nullptr && ggml_backend_dev_type(device) == GGML_BACKEND_DEVICE_TYPE_GPU, "requested GPU device exists");
            } else {
                require(argc == 2, "usage: --sj-draft [--device CUDA0]");
            }
            model = make_model(false, {}, LLM_ARCH_QWEN35, device);
            const cache_config configs[] = {
                { "SJ-KVaRN 4/4", GGML_TYPE_F16, GGML_TYPE_F16, 4, 4 },
                { "SJ-KVaRN 3/3t", GGML_TYPE_F16, GGML_TYPE_F16, 3, 3, GGML_TYPE_I16 },
                { "SJ-KVaRN 3/2t", GGML_TYPE_F16, GGML_TYPE_F16, 3, 2, GGML_TYPE_I16 },
            };
            for (const auto & config : configs) {
                for (llama_pos prompt_end : { 520, 212, 100 }) {
                    try {
                        run_sj_draft_chain(model, config, prompt_end);
                    } catch (const std::exception & error) {
                        fprintf(stderr, "FAIL %s (SJ-KVaRN draft chain to %d): %s\n", config.name, (int) prompt_end, error.what());
                        ++failed;
                    }
                }
                for (llama_pos p_img : { 4, 0 }) {
                    try {
                        run_image_gap(model, config, p_img);
                    } catch (const std::exception & error) {
                        fprintf(stderr, "FAIL %s (image gap at %d): %s\n", config.name, (int) p_img, error.what());
                        ++failed;
                    }
                }
            }
            llama_model_free(model);
            llama_backend_free();
            return failed ? 1 : 0;
        }
        if (reserve_probe) {
            run_reserve_probe(std::stoul(argv[2]), std::stoul(argv[3]), argc == 5 ? argv[4] : nullptr);
            llama_backend_free();
            return 0;
        }
        if (pipe_cuda) {
            run_mtp_pipe();
            llama_backend_free();
            return 0;
        }
        if (argc == 2 && std::strcmp(argv[1], "--gemma4-driver-only") == 0) {
            run_gemma4_driver_feedback();
            llama_backend_free();
            return 0;
        }
        if (gemma_feedback_cuda || (argc == 2 && std::strcmp(argv[1], "--gemma4-feedback-only") == 0)) {
            run_gemma4_device_feedback(gemma_feedback_cuda);
            if (!gemma_feedback_cuda) { run_gemma4_driver_feedback(); }
            llama_backend_free();
            return 0;
        }
        if (argc == 2 && std::strncmp(argv[1], "--moe-rounds", 12) == 0) { // --moe-rounds[-cuda]-only
            const bool cuda = std::strcmp(argv[1], "--moe-rounds-cuda-only") == 0;
            common_set_env("LLAMA_MTP_ROUNDS_MOE", ""); // the default is what is tested
            run_moe_rounds(cuda);
            run_device_feedback(cuda, LLM_ARCH_QWEN35MOE);
            llama_backend_free();
            return 0;
        }
        if (argc == 2 && std::strncmp(argv[1], "--kept-graphs-users", 19) == 0) { // --kept-graphs-users[-cuda]-only
            common_set_env("LLAMA_SPEC_VGRAPH_USERS", "1");
            run_kept_graphs_users(std::strcmp(argv[1], "--kept-graphs-users-cuda-only") == 0);
            llama_backend_free();
            std::printf("PASS: kept check-pass graphs of several users\n");
            return 0;
        }
        if (argc == 2 && std::strncmp(argv[1], "--slot-gap-draft", 16) == 0) { // --slot-gap-draft[-old][-cuda]-only
            common_set_env("LLAMA_SLOT_GAP", std::strstr(argv[1], "-old") ? "2" : "3");
            run_slot_gap_draft(std::strstr(argv[1], "-cuda") != nullptr);
            llama_backend_free();
            std::printf("PASS: draft steps split by an idle user\n");
            return 0;
        }
        if (feedback_cuda || (argc == 2 && std::strcmp(argv[1], "--device-feedback-only") == 0)) {
            run_device_feedback(feedback_cuda);
            llama_backend_free();
            return 0;
        }
        if (indexer_layout_cuda || (argc == 2 && std::strcmp(argv[1], "--qwen4exp-indexer-layout-only") == 0)) {
            run_qwen4exp_indexer_layout(indexer_layout_cuda);
            llama_backend_free();
            return 0;
        }
        if (selfcommit_cuda || (argc == 2 && std::strcmp(argv[1], "--qwen4exp-selfcommit-only") == 0)) {
            run_qwen4exp_selfcommit(selfcommit_cuda);
            llama_backend_free();
            return 0;
        }
        if (argc == 2 && (std::strcmp(argv[1], "--qwen4exp-compact-pool-only") == 0 ||
                std::strcmp(argv[1], "--qwen4exp-compact-pool-cuda-only") == 0)) {
            run_qwen4exp_compact_pool(std::strcmp(argv[1], "--qwen4exp-compact-pool-cuda-only") == 0);
            llama_backend_free();
            return 0;
        }
        if (idx_ring_cuda || (argc == 2 && std::strcmp(argv[1], "--qwen4exp-idx-ring-only") == 0)) {
            run_qwen4exp_idx_ring(idx_ring_cuda);
            llama_backend_free();
            return 0;
        }
        const bool pool_store = argc == 2 && std::strcmp(argv[1], "--qwen4exp-pool-store-only") == 0;
        if (pool_store || pool_store_cuda || pool_cuda || (argc == 2 && std::strcmp(argv[1], "--qwen4exp-pool-only") == 0)) {
            run_qwen4exp_pool(pool_store_cuda || pool_cuda, pool_store || pool_store_cuda);
            llama_backend_free();
            return 0;
        }
        if (defer_math_cuda || (argc == 2 && std::strcmp(argv[1], "--bookkeep-defer-math-only") == 0)) {
            run_qwen4exp_defer_math(defer_math_cuda, defer_math_cuda ? argv[2] : nullptr);
            llama_backend_free();
            return 0;
        }
        if (chain_cuda || (argc == 2 && std::strcmp(argv[1], "--qwen4exp-chain-only") == 0)) {
            run_qwen4exp_chain(chain_cuda);
            llama_backend_free();
            return 0;
        }
        if (compact_cuda || (argc == 2 && std::strcmp(argv[1], "--qwen4exp-compact-only") == 0)) {
            run_qwen4exp_chain(compact_cuda, true);
            llama_backend_free();
            return 0;
        }
        if (full_head_cuda || (argc == 2 && std::strcmp(argv[1], "--qwen4exp-full-head-only") == 0)) {
            run_qwen4exp_full_head(full_head_cuda);
            llama_backend_free();
            return 0;
        }
        model = make_model();
        if (argc == 3 && std::strcmp(argv[1], "--memoryless-state-only") == 0) {
            run_memoryless_state(model, argv[2]);
            llama_model_free(model);
            llama_backend_free();
            return 0;
        }
        if (argc == 2 && std::strcmp(argv[1], "--draft-ring-restore-only") == 0) {
            run_draft_ring_restore(model);
            llama_model_free(model);
            llama_backend_free();
            return 0;
        }
        if (argc == 3 && std::strcmp(argv[1], "--save-model") == 0) {
            // weights that give finite and changing text at any length: with random gates the recurrent state overflows
            // after some 1,000 tokens
            std::mt19937 rng(7);
            for (const auto & [name, tensor] : model->tensors_by_name) {
                if (tensor->type != GGML_TYPE_F32) {
                    continue;
                }
                const auto has = [&](const char * part) { return name.find(part) != std::string::npos; };
                std::normal_distribution<float> dist(0.0f, name == "token_embd.weight" ? 1.0f : name == "output.weight" ? 0.5f : 0.06f);
                std::vector<float> data(ggml_nelements(tensor));
                for (float & x : data) {
                    x = has("scale") || has("norm") ? 1.0f : has(".bias") || has("ssm_a.") || string_ends_with(name, "ssm_a") ? 0.0f : dist(rng);
                }
                ggml_backend_tensor_set(tensor, data.data(), 0, ggml_nbytes(tensor));
            }
            llama_model_saver saver(model);
            saver.add_kv_from_model();
            saver.add_tensors_from_model();
            gguf_set_val_u32(saver.gguf_ctx, "tokenizer.ggml.eos_token_id", 2);
            gguf_set_val_u32(saver.gguf_ctx, saver.llm_kv(LLM_KV_POOLING_TYPE).c_str(), LLAMA_POOLING_TYPE_NONE);
            // Include the MTP block in the fixture's recurrent-layer metadata.
            const bool recurrent[] = { true, false, false };
            gguf_set_arr_data(saver.gguf_ctx, saver.llm_kv(LLM_KV_ATTENTION_RECURRENT_LAYERS).c_str(), GGUF_TYPE_BOOL, recurrent, 3);
            saver.save(argv[2]);
            llama_model_free(model);
            llama_backend_free();
            return 0;
        }
        if (argc == 2 && std::strcmp(argv[1], "--nan-state-only") == 0) {
            run_nan_state(model);
            llama_model_free(model);
            llama_backend_free();
            return 0;
        }
        if (argc == 2 && std::strcmp(argv[1], "--draft-failure-only") == 0) {
            run_draft_failure(model);
            llama_model_free(model);
            llama_backend_free();
            return 0;
        }
        if (argc == 2 && std::strcmp(argv[1], "--bookkeep-sampler-only") == 0) {
            run_common_sampler(model);
            llama_model_free(model);
            llama_backend_free();
            return 0;
        }
        if (argc == 2 && std::strcmp(argv[1], "--bookkeep-output-only") == 0) {
            run_sampler_output(model);
            llama_model_free(model);
            llama_backend_free();
            return 0;
        }
        if (argc == 2 && std::strcmp(argv[1], "--bookkeep-metadata-only") == 0) {
            run_kv_removal_metadata(model);
            llama_model_free(model);
            llama_backend_free();
            return 0;
        }
        if (argc == 2 && std::strcmp(argv[1], "--bookkeep-defer-only") == 0) {
            require(std::getenv("LLAMA_SPEC_DEFER_CATCHUP") && std::atoi(std::getenv("LLAMA_SPEC_DEFER_CATCHUP")) != 0,
                    "sequential deferred test requires LLAMA_SPEC_DEFER_CATCHUP=1");
            bookkeep_sequential = true;
            const cache_config config = { "SJ-KVaRN 4/4 sequential", GGML_TYPE_F16, GGML_TYPE_F16, 4, 4 };
            run_case(model, config, true);
            run_deferred_overflow(model, config);
            llama_model_free(model);
            llama_backend_free();
            return 0;
        }
        if (argc == 2 && std::strcmp(argv[1], "--failed-helper-only") == 0) {
            run_failed_helper(model);
            llama_model_free(model);
            llama_backend_free();
            return 0;
        }
        if (cuda_sharing) { require(ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU) != nullptr, "CUDA backend is available"); }
        if (cuda_sharing && pin_host) { run_cuda_readonly_pin(); }
        run_weight_borrow(model, cuda_sharing, pin_host);
        if (pin_host || cuda_sharing || (argc == 2 && std::strcmp(argv[1], "--weight-borrow-only") == 0)) {
            llama_model_free(model);
            llama_backend_free();
            return 0;
        }
        run_empty_seq_restore();
        run_failed_helper(model);
        const cache_config configs[] = {
            { "q8_0/q8_0", GGML_TYPE_Q8_0, GGML_TYPE_Q8_0 },
            { "tq5_0/turbo4", GGML_TYPE_TQ5_0, GGML_TYPE_TURBO4_0 },
            { "SJ-KVaRN 4/4", GGML_TYPE_F16, GGML_TYPE_F16, 4, 4 },
            { "SJ-KVaRN 3/3t", GGML_TYPE_F16, GGML_TYPE_F16, 3, 3, GGML_TYPE_I16 },
            { "SJ-KVaRN 3/2t", GGML_TYPE_F16, GGML_TYPE_F16, 3, 2, GGML_TYPE_I16 },
        };
        for (const auto & config : configs) {
            try {
                run_prefill_identity(model, config);
            } catch (const std::exception & error) {
                fprintf(stderr, "FAIL %s (prefill identity): %s\n", config.name, error.what());
                ++failed;
            }
            for (bool deferred : { false, true }) {
                try {
                    run_case(model, config, deferred);
                } catch (const std::exception & error) {
                    fprintf(stderr, "FAIL %s (%s): %s\n", config.name, deferred ? "deferred" : "batch", error.what());
                    ++failed;
                }
            }
            if (config.sj_k) {
                try {
                    run_sj_draft_chain(model, config, 520); // past sink + tail: sealed records
                    run_sj_draft_chain(model, config, 212); // past the sink, inside sink + tail: no sealed records yet
                    run_sj_draft_chain(model, config, 100); // inside the sink
                } catch (const std::exception & error) {
                    fprintf(stderr, "FAIL %s (SJ-KVaRN draft chain): %s\n", config.name, error.what());
                    ++failed;
                }
                try {
                    run_image_gap(model, config, 4); // text before the image
                    run_image_gap(model, config, 0); // the image first: the first draft cell is not at position 0
                } catch (const std::exception & error) {
                    fprintf(stderr, "FAIL %s (image gap): %s\n", config.name, error.what());
                    ++failed;
                }
            }
            try {
                run_deferred_overflow(model, config);
            } catch (const std::exception & error) {
                fprintf(stderr, "FAIL %s (deferred overflow): %s\n", config.name, error.what());
                ++failed;
            }
        }
        for (size_t index : { size_t(0), size_t(2) }) {
            try {
                run_prefill_identity(model, configs[index], 4);
                run_prefill_identity(model, configs[index], 2, false);
            } catch (const std::exception & error) {
                fprintf(stderr, "FAIL %s (four-slot prefill identity): %s\n", configs[index].name, error.what());
                ++failed;
            }
        }
        try {
            run_draft_vocab_reserve(model);
        } catch (const std::exception & error) {
            fprintf(stderr, "FAIL draft shortlist reserve: %s\n", error.what());
            ++failed;
        }
        try {
            run_scratch_target_lifetime(model);
        } catch (const std::exception & error) {
            fprintf(stderr, "FAIL scratch target lifetime: %s\n", error.what());
            ++failed;
        }
        try {
            run_kv_removal_metadata(model);
        } catch (const std::exception & error) {
            fprintf(stderr, "FAIL KV removal metadata: %s\n", error.what());
            ++failed;
        }
        try {
            run_scratch_empty_region(model);
        } catch (const std::exception & error) {
            fprintf(stderr, "FAIL scratch empty region: %s\n", error.what());
            ++failed;
        }
        try {
            run_scratch_clear(model);
        } catch (const std::exception & error) {
            fprintf(stderr, "FAIL scratch clear: %s\n", error.what());
            ++failed;
        }
        try {
            run_prefill_async_noalloc(model);
        } catch (const std::exception & error) {
            fprintf(stderr, "FAIL ASYNC no_alloc: %s\n", error.what());
            ++failed;
        }
        try {
            run_eagle_boundary_restore(model);
        } catch (const std::exception & error) {
            fprintf(stderr, "FAIL EAGLE boundary restore: %s\n", error.what());
            ++failed;
        }
        try {
            run_hybrid_ngram_mtp_sync(model);
        } catch (const std::exception & error) {
            fprintf(stderr, "FAIL hybrid 4-gram MTP state sync: %s\n", error.what());
            ++failed;
        }
        try {
            run_draft_simple_embd(model);
        } catch (const std::exception & error) {
            fprintf(stderr, "FAIL draft model embedding batch: %s\n", error.what());
            ++failed;
        }
    } catch (const std::exception & error) {
        fprintf(stderr, "FAIL fixture: %s\n", error.what());
        ++failed;
    }
    llama_model_free(model);
    llama_backend_free();
    return failed ? 1 : 0;
}
