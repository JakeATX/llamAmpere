#include "speculative.h"
#include "arch-defaults.h"
#include "visspec.h"
#include "spec-lattice.h"

#include "common.h"
#include "host-prof.h"
#include "ggml.h"
#include "ggml-cpp.h"
#include "ggml-mtp-draft-ahead.h"
#include "llama.h"
#include "log.h"
#include "ngram-cache.h"
#include "ngram-map.h"
#include "ngram-mod.h"
#include "sampling.h"
#include "spec-tree.h"
#include "spec-tree1seq.h"
#include "spec-xtree.h"
#include "spec-tree-light.h"
#include "spec-pipestop.h"
#include "spec-row-cost.h"
#include "spec-users-depth.h"
#include "speculative-adaptive.h"
#include "speculative-gumbel.h"
#include "speculative-xbyte.h"
#include "speculative-cdepth.h"
#include "speculative-inkdepth.h"
#include "speculative-inkdepth-mu.h"

#include <array>
#include <filesystem>
#include "speculative-copy.h"
#include "speculative-copy-ctl.h"
#include "speculative-copy-json.h"
#include "speculative-hybrid-ngram.h"
#include "speculative-chain.h"
#include "speculative-occdraft.h"
#include "speculative-lookconf.h"
#include "speculative-dgate.h"
#include "speculative-deep16.h"

#include "ggml-defaults.h"
#include "../src/llama-ext.h" // staging API: llama_set_embeddings_nextn / llama_get_embeddings_nextn_ith (used by MTP)
#include "../src/llama-nano-draft-shortlist.h"
#include "../src/llama-mtp-chain-sample.h" // [#69] sampled chain: host re-derivation

// Shared position-keyed Philox Gumbel-max proposal helper: when LLAMA_SPEC_SHARED_GUMBEL=1
// (or dp.shared_gumbel) is active and dp.temp > 0, picks the draft proposal at output position
// (dp.gumbel_pos + slot_offset) using the exact same Gumbel noise field as target verification.
static llama_token common_spec_pick_shared_gumbel(
        const llama_token_data_array * cur_p,
        const common_speculative_draft_params & dp,
        uint64_t slot_offset,
        llama_token fallback_id) {
    if ((!dp.shared_gumbel && !common_sampler_shared_gumbel_enabled()) ||
        !(dp.temp > 0.0f) || cur_p == nullptr || cur_p->size == 0) {
        return fallback_id;
    }
    std::vector<llama_token_data> tmp(cur_p->data, cur_p->data + cur_p->size);
    if (dp.temp != 1.0f) {
        const float inv_t = 1.0f / dp.temp;
        for (auto & d : tmp) {
            d.logit *= inv_t;
        }
    }
    llama_token_data_array arr = { tmp.data(), tmp.size(), -1, false };
    const int64_t idx = common_spec_gumbel_select(&arr, (uint64_t) dp.seed, dp.gumbel_pos + slot_offset, 0);
    return idx >= 0 ? tmp[(size_t) idx].id : fallback_id;
}

#include <algorithm>
#include <atomic>
#include <cassert>
#include <cerrno>
#include <cmath>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <map>
#include <random>
#include <mutex>
#include <thread>
#include <cinttypes>

// CONF_STOP (opt-in: LLAMA_SPEC_CONF_STOP=<thr>, default 0 = off). Before keeping draft slot j >= 2, stop the round
// when prod_{i<j} q(d_i) * max_x q_j(x) < thr: the product of the drafter's probabilities of the tokens it kept,
// times the top probability of slot j's distribution. The rule never looks at the token it would drop (d_j), so the
// draft length is a stopping time of the drafter's own draws and exact p/q verification keeps the output
// distribution; it is not same-seed identical (fewer verify positions, different RNG use). Rationale and est. gain
// (with LLAMA_SPEC_VGRAPH on only, =1 or the one-slot qwen35 -sm tensor default; without it every depth change costs a graph rebuild): MTPPUNCT.
static float spec_conf_stop_th() {
    static const float th = [] {
        const char * v = getenv("LLAMA_SPEC_CONF_STOP");
        if (!v || !*v) {
            return 0.0f;
        }
        char * end = nullptr;
        const float t = std::strtof(v, &end);
        while (end && (*end == ' ' || *end == '\t')) {
            ++end;
        }
        if (end == v || (end && *end != '\0') || !std::isfinite(t) || t < 0.0f || t >= 1.0f) {
            LOG_WRN("spec: LLAMA_SPEC_CONF_STOP='%s' ignored (expected threshold in (0, 1), 0 = off)\n", v);
            return 0.0f;
        }
        if (t > 0.0f) {
            LOG_INF("spec: LLAMA_SPEC_CONF_STOP = %.4f (CONF_STOP enabled)\n", (double) t);
        }
        return t;
    }();
    return th;
}

// Effective confidence stop gate: LLAMA_SPEC_DGATE (per-depth, mode=kept|top1) when enabled,
// otherwise uniform LLAMA_SPEC_CONF_STOP (mode=kept). When LLAMA_SPEC_DGATE is invalid, gates are disabled.
// CONF-CAL (opt-in: LLAMA_SPEC_CONF_CAL, see speculative-confcal.h): the threshold is measured, not typed.
// Returns the process-wide calibrator, or nullptr when off (unset, invalid, or LLAMA_SPEC_DGATE malformed).
// With LLAMA_SPEC_DGATE on, the two compose (see spec_gate_thr): drop gate for slot K >= 2 = max(DGATE sK / droplast, x*),
// stop gates (stopK) are DGATE only, and x* is calibrated on the DGATE running-product mode (kept or top1).
static common_spec_confcal * spec_confcal() {
    static common_spec_confcal * cc = [] () -> common_spec_confcal * {
        common_spec_confcal_opts o;
        std::string err;
        const char * raw = getenv("LLAMA_SPEC_CONF_CAL");
        if (!common_spec_confcal_parse(raw, o, err)) {
            LOG_WRN("spec: LLAMA_SPEC_CONF_CAL='%s' invalid (%s); calibrated stop off\n", raw, err.c_str());
            return nullptr;
        }
        if (!o.enabled) {
            return nullptr;
        }
        const auto & dg = common_spec_dgate_cfg();
        if (dg.invalid) {
            LOG_WRN("spec: LLAMA_SPEC_CONF_CAL off: LLAMA_SPEC_DGATE is malformed (all confidence gates disabled)\n");
            return nullptr;
        }
        if (dg.enabled) {
            LOG_INF("spec: LLAMA_SPEC_CONF_CAL composes with LLAMA_SPEC_DGATE: drop gate = max(DGATE, x*), stop gates DGATE only, "
                    "x* calibrated on mode=%s\n", dg.mode_name());
        }
        const char * cs = getenv("LLAMA_SPEC_CONF_STOP");
        if (cs && *cs && strcmp(cs, "0") != 0) {
            LOG_WRN("spec: LLAMA_SPEC_CONF_CAL overrides LLAMA_SPEC_CONF_STOP='%s'\n", cs);
        }
        LOG_INF("spec: LLAMA_SPEC_CONF_CAL on (c %.3f, n0 %.1f, explore %d, refresh %d, timed %d)\n",
                (double) o.c_fallback, (double) o.n0, o.explore, o.refresh, o.timed ? 1 : 0);
        return new common_spec_confcal(o);
    }();
    return cc;
}

// rounds log their per-slot (qmax, qkept) when LLAMA_SPEC_DGATE_LOG or LLAMA_SPEC_CONF_CAL needs them
static bool spec_slot_log_on() {
    return common_spec_dgate_log_enabled() || spec_confcal() != nullptr;
}

static bool spec_gate_enabled() {
    const auto & dg = common_spec_dgate_cfg();
    if (dg.enabled) {
        return true;
    }
    if (dg.invalid) {
        return false;
    }
    if (spec_confcal()) {
        return true;
    }
    return spec_conf_stop_th() > 0.0f;
}

// drop gate before keeping 1-based slot K; is_last = K is the round's draft cap (LLAMA_SPEC_DGATE droplast).
// use_cal = false: a walk that cannot feed the CONF_CAL calibrator (no per-slot q rows) uses DGATE / CONF_STOP only.
// Precedence with both LLAMA_SPEC_DGATE and LLAMA_SPEC_CONF_CAL on: the stricter (larger) drop threshold wins.
static float spec_gate_thr(int slot_1based, bool is_last = false, bool use_cal = true) {
    const auto & dg = common_spec_dgate_cfg();
    if (dg.enabled) {
        const float t = dg.threshold(slot_1based, is_last);
        const auto * cc = use_cal && slot_1based >= 2 ? spec_confcal() : nullptr;
        return cc ? std::max(t, cc->threshold()) : t;
    }
    if (dg.invalid) {
        return 0.0f;
    }
    if (const auto * cc = use_cal ? spec_confcal() : nullptr) {
        return slot_1based >= 2 ? cc->threshold() : 0.0f;
    }
    return slot_1based >= 2 ? spec_conf_stop_th() : 0.0f;
}

// stop gate after keeping 1-based slot K (LLAMA_SPEC_DGATE stopK; CONF_STOP has none): end the round when the
// running product through K is below it, so slot K + 1 is never drafted
static float spec_gate_stop_thr(int slot_1based) {
    return common_spec_dgate_cfg().stop_threshold(slot_1based);
}

static bool spec_gate_is_top1() {
    const auto & dg = common_spec_dgate_cfg();
    return dg.enabled && dg.mode == COMMON_SPEC_DGATE_MODE_TOP1;
}

// VERIFY-PRESTAGE (opt-in: LLAMA_SPEC_VERIFY_PRESTAGE=1; unset or 0 = off). See src/llama-verify-prestage.cpp.
bool common_speculative_verify_prestage_enabled() {
    static const bool on = [] {
        const char * v = getenv("LLAMA_SPEC_VERIFY_PRESTAGE");
        return v != nullptr && atoi(v) != 0;
    }();
    return on;
}

// [RTPORT] LLAMA_PLE_HINT (default ON when PLE falls back to on-demand disk reads; =0 disables):
// hand the target each token the next check will hold (with its predecessors), so the pages of its
// per-layer n-gram rows are read while the helper keeps drawing (zero-overhead early return when RAM-resident).
static void spec_ple_hint(llama_context * ctx_tgt, const common_speculative_draft_params & dp, const llama_tokens * drafted) {
    if (!ctx_tgt || !llama_ple_hint_needed(ctx_tgt)) {
        return;
    }
    constexpr int n_win = 4; // the token and three predecessors (qwen4exp uses ngram_size - 1 = 2)
    llama_token w[n_win];
    int n = 0;
    // newest first, then reversed
    if (drafted) {
        for (size_t k = drafted->size(); k-- > 0 && n < n_win;) {
            w[n++] = (*drafted)[k];
        }
    }
    if (n < n_win) {
        w[n++] = dp.id_last;
    }
    if (dp.prompt) {
        for (size_t k = dp.prompt->size(); k-- > 0 && n < n_win;) {
            w[n++] = (*dp.prompt)[k];
        }
    }
    std::reverse(w, w + n);
    llama_ple_hint(ctx_tgt, w, n);
}

#define SPC_DBG(fmt, ...) LOG_DBG("spec %12.*s: " fmt, 12, __func__, __VA_ARGS__)
#define SPC_TRC(fmt, ...) LOG_TRC("spec %12.*s: " fmt, 12, __func__, __VA_ARGS__)
#define SPC_INF(fmt, ...) LOG_INF("spec %12.*s: " fmt, 12, __func__, __VA_ARGS__)
#define SPC_WRN(fmt, ...) LOG_WRN("spec %12.*s: " fmt, 12, __func__, __VA_ARGS__)
#define SPC_ERR(fmt, ...) LOG_ERR("spec %12.*s: " fmt, 12, __func__, __VA_ARGS__)
#define SPC_CNT(fmt, ...) LOG_CNT(""              fmt,               __VA_ARGS__)

#define SPEC_VOCAB_MAX_SIZE_DIFFERENCE  128
#define SPEC_VOCAB_CHECK_START_TOKEN_ID 5

const std::map<std::string, common_speculative_type> common_speculative_type_from_name_map = {
    {"none",          COMMON_SPECULATIVE_TYPE_NONE},
    {"draft-simple",  COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE},
    {"draft-eagle3",  COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3},
    {"draft-mtp",     COMMON_SPECULATIVE_TYPE_DRAFT_MTP},
    {"draft-mtp-adaptive", COMMON_SPECULATIVE_TYPE_DRAFT_MTP_ADAPTIVE},
    {"draft-dflash",  COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH},
    {"draft-dspark",  COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK},
    // [UPSYNC] upstream names: one draft-dflash drafter here reads the head (DFlash2 selector, LiliCorr scorer) from the file
    {"draft-dflash2", COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH},
    {"draft-lilicorr", COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH},
    {"ngram-simple",  COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE},
    {"ngram-map-k",   COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K},
    {"ngram-map-k4v", COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V},
    {"ngram-mod",     COMMON_SPECULATIVE_TYPE_NGRAM_MOD},
    {"ngram-cache",   COMMON_SPECULATIVE_TYPE_NGRAM_CACHE},
    {"draft-self", COMMON_SPECULATIVE_TYPE_DRAFT_SELFDRAFT},
    {"selfdraft",       COMMON_SPECULATIVE_TYPE_DRAFT_SELFDRAFT}
};

static std::string common_speculative_get_devices_str(const std::vector<ggml_backend_dev_t> & devices) {
    std::string result;
    for (size_t i = 0; i < devices.size(); i++) {
        if (devices[i] == nullptr) {
            continue;
        }
        if (!result.empty()) result += ", ";
        result += ggml_backend_dev_name(devices[i]);
    }
    return result.empty() ? "default" : result;
}

// llama_get_kv_cache_type_k/v return GGML_TYPE_COUNT for memory without a single K/V type
static const char * common_speculative_kv_type_name(ggml_type type) {
    return type < GGML_TYPE_COUNT ? ggml_type_name(type) : "n/a";
}

static bool common_speculative_q4p_round_enabled() {
    const char * env = std::getenv("GGML_CUDA_Q4P_ROUND");
    return env != nullptr && std::atoi(env) != 0;
}

static bool common_speculative_mtp_chain_enabled(const common_params_speculative_draft & params) {
    const char * env = getenv("LLAMA_SPEC_CHAIN");
    return params.chain || (env != nullptr && std::strcmp(env, "0") != 0);
}

static bool common_speculative_mtp_batch_draft_enabled() {
    static const bool v = [] {
        const char * env = std::getenv("LLAMA_MTP_BATCH_DRAFT");
        return env != nullptr && std::atoi(env) != 0;
    }();
    return v;
}

struct common_speculative_config {
    common_speculative_type type;
    common_params_speculative params;

    common_speculative_config(common_speculative_type t,
            const common_params_speculative & p = common_params_speculative{}) : type(t), params(p) {}
};

bool common_speculative_are_compatible(
    const llama_model * model_tgt,
    const llama_model * model_dft) {
    const llama_vocab * vocab_tgt = llama_model_get_vocab(model_tgt);
    const llama_vocab * vocab_dft = llama_model_get_vocab(model_dft);

    const auto vocab_type_tgt = llama_vocab_type(vocab_tgt);
    SPC_DBG("vocab_type tgt: %d\n", vocab_type_tgt);

    const auto vocab_type_dft = llama_vocab_type(vocab_dft);
    SPC_DBG("vocab_type dft: %d\n", vocab_type_dft);

    if (vocab_type_tgt != vocab_type_dft) {
        SPC_WRN("draft model vocab type must match target model to use speculation but "
                "vocab_type_dft = %d while vocab_type_tgt = %d\n", vocab_type_dft, vocab_type_tgt);
        return false;
    }

    if (llama_vocab_get_add_bos(vocab_tgt) != llama_vocab_get_add_bos(vocab_dft) ||
        (llama_vocab_get_add_bos(vocab_tgt) && llama_vocab_bos(vocab_tgt) != llama_vocab_bos(vocab_dft))) {
        SPC_WRN("draft model bos tokens must match target model to use speculation. add: %d - %d, id: %d - %d)\n",
                llama_vocab_get_add_bos(vocab_tgt), llama_vocab_get_add_bos(vocab_dft),
                llama_vocab_bos(vocab_tgt), llama_vocab_bos(vocab_dft));
        return false;
    }

    if (llama_vocab_get_add_eos(vocab_tgt) != llama_vocab_get_add_eos(vocab_dft) ||
        (llama_vocab_get_add_eos(vocab_tgt) && llama_vocab_eos(vocab_tgt) != llama_vocab_eos(vocab_dft))) {
        SPC_WRN("draft model eos tokens must match target model to use speculation. add: %d - %d, id: %d - %d)\n",
                llama_vocab_get_add_eos(vocab_tgt), llama_vocab_get_add_eos(vocab_dft),
                llama_vocab_eos(vocab_tgt), llama_vocab_eos(vocab_dft));
        return false;
    }

    {
        const int n_vocab_tgt = llama_vocab_n_tokens(vocab_tgt);
        const int n_vocab_dft = llama_vocab_n_tokens(vocab_dft);
        const int vocab_diff  = n_vocab_tgt > n_vocab_dft
            ? n_vocab_tgt - n_vocab_dft
            : n_vocab_dft - n_vocab_tgt;

        if (vocab_diff > SPEC_VOCAB_MAX_SIZE_DIFFERENCE) {
            SPC_DBG("draft model vocab must closely match target model to use speculation but "
                    "target vocab size %d does not match draft vocab size %d - difference %d, max allowed %d\n",
                    n_vocab_tgt, llama_vocab_n_tokens(vocab_dft), vocab_diff, SPEC_VOCAB_MAX_SIZE_DIFFERENCE);
            return false;
        }

        for (int i = SPEC_VOCAB_CHECK_START_TOKEN_ID; i < std::min(n_vocab_tgt, n_vocab_dft); ++i) {
            const char * token_text_tgt = llama_vocab_get_text(vocab_tgt, i);
            const char * token_text_dft = llama_vocab_get_text(vocab_dft, i);

            if (std::strcmp(token_text_tgt, token_text_dft) != 0) {
                SPC_DBG("draft model vocab must match target model to use speculation but "
                        "token %d content differs - target '%s', draft '%s'\n", i,
                        common_token_to_piece(vocab_tgt, i).c_str(),
                        common_token_to_piece(vocab_dft, i).c_str());
                return false;
            }
        }
    }

    return true;
}

using common_speculative_draft_params_vec = std::vector<common_speculative_draft_params>;

// state of an implementation of speculative decoding
//
// each implementation has a unique type and a state that is implementation-specific
// in a subclass of common_speculative_impl
struct common_speculative_impl {
    const common_speculative_type type;

    uint32_t n_seq;
    int32_t n_max; // maximum draft length after implementation-specific limits

    size_t n_call_begin  = 0; // number of times this implementation was called for refresh.
    size_t n_call_draft  = 0; // number of times this implementation was called for generation.
    size_t n_call_accept = 0; // number of times this implementation was called for accumulation.

    size_t n_gen_drafts = 0; // number of times a draft or part was generated by this implementation.
    size_t n_acc_drafts = 0; // number of times a draft or part was accepted by the target model.
    size_t n_gen_tokens = 0; // number of tokens generated by this implementation.
    size_t n_acc_tokens = 0; // number of tokens accepted by the target model.
    size_t n_conf_stops = 0; // rounds stopped early by LLAMA_SPEC_CONF_STOP or LLAMA_SPEC_DGATE.
    std::array<size_t, common_spec_dgate_config::MAX_SLOT + 1> n_dgate_stops = {}; // per-depth drops (1-based slot K = 2..15).
    std::array<size_t, common_spec_dgate_config::MAX_SLOT + 1> n_dgate_post  = {}; // per-depth stopK trips (kept K).
    // Optional per-seq (qmax, qkept) for LLAMA_SPEC_DGATE_LOG when dp.result_q rows are empty (e.g., argmax drafts).
    std::vector<std::vector<std::pair<float, float>>> dgate_log_slots;
    std::vector<int> dgate_log_cap; // per-seq round draft cap for LLAMA_SPEC_DGATE_LOG (-1 = not reported)

    void dgate_set_log_cap(llama_seq_id seq_id, int cap) {
        if (seq_id < 0) {
            return;
        }
        if ((size_t) seq_id >= dgate_log_cap.size()) {
            dgate_log_cap.resize((size_t) seq_id + 1, -1);
        }
        dgate_log_cap[(size_t) seq_id] = cap;
    }

    // LLAMA_SPEC_DGATE stopK: true = end the round after kept slot K (prod = running product through K)
    bool gate_stop_after(int slot_1based, double prod) {
        const float thr = spec_gate_stop_thr(slot_1based);
        if (thr > 0.0f && prod < (double) thr) {
            n_conf_stops++;
            n_dgate_post[(size_t) slot_1based]++;
            return true;
        }
        return false;
    }

    void record_gate_stop(int slot_1based) {
        n_conf_stops++;
        if (common_spec_dgate_cfg().enabled &&
                slot_1based >= common_spec_dgate_config::MIN_SLOT &&
                slot_1based <= common_spec_dgate_config::MAX_SLOT) {
            n_dgate_stops[(size_t) slot_1based]++;
        }
    }

    std::vector<size_t> n_acc_tokens_per_pos; // number of tokens accepted per draft position.

    // TODO: track performance of most recent calls
    const bool gen_perf = true; // whether to generate performance stats.

    int64_t t_begin_us  = 0; // total time spent in refresh of this implementation in microseconds.
    int64_t t_draft_us  = 0; // total time spent in generating drafts in this implementation in microseconds.
    int64_t t_accept_us = 0; // total time spent in accumulation of this implementation in microseconds.
    int32_t n_accepted_ctrl = -1; // [MBFIX] cap on the accepted count the adaptive controller sees (-1 = none), set per accept call
    int32_t n_drafted_ctrl = -1;
    int32_t n_accepted_real = -1; // DSPINE-FU S4 forced probe: the real-rule count the controller sees instead of n_accepted (-1 = none)

    common_speculative_impl(common_speculative_type type, uint32_t n_seq, int32_t n_max) : type(type), n_seq(n_seq), n_max(n_max) {}

    virtual ~common_speculative_impl() = default;

    virtual void begin(llama_seq_id seq_id, const llama_tokens & prompt) = 0;
    // [MTPPROMPT] the server tells the drafter how long the coming prompt is (before its prefill); -1 = unknown
    virtual void set_prompt_len(llama_seq_id /*seq_id*/, int32_t /*n_prompt*/) {}

    virtual bool process(const llama_batch & batch) = 0;
    virtual bool process_range(const llama_batch & batch, int32_t output_offset) { return output_offset == 0 && process(batch); }
    // fork (Q4ARCH-G4): in-graph MTP prompt pass hooks
    virtual bool prompt_skip_enabled() const { return false; }
    virtual bool ingraph_begin(llama_seq_id /*seq_id*/, llama_pos /*pos0*/, const llama_pos * /*ckpt_spots*/, int32_t /*n_ckpt_spots*/) { return false; }
    virtual void ingraph_end(bool /*ok*/) {}
    virtual bool ingraph_ckpt_state(llama_seq_id /*seq_id*/, int32_t /*idx*/, std::vector<uint8_t> & /*data*/) const { return false; }
    // GPU Tail Speculative Draft-Ahead hooks (LLAMA_MTP_DRAFT_AHEAD=1, default OFF)
    virtual bool draft_ahead_enabled() const { return false; }
    virtual bool draft_ahead_arm_verify(llama_seq_id /*seq_id*/, llama_pos /*base_pos*/, llama_token /*tok_0*/,
            const llama_token * /*draft_ids*/, int32_t /*n_draft*/) { return false; }
    virtual bool draft_ahead_arm_verify_pq(llama_seq_id seq_id, llama_pos base_pos, llama_token tok_0,
            const llama_token * draft_ids, int32_t n_draft, const struct ggml_mtp_ahead_pq_input * /*pq_in*/) {
        return draft_ahead_arm_verify(seq_id, base_pos, tok_0, draft_ids, n_draft);
    }
    virtual bool draft_ahead_launch() { return false; }
    virtual void draft_ahead_invalidate(int32_t /*miss_reason*/) {}
    virtual bool can_pipe_process(int32_t /*n_tokens*/) const { return false; }
    virtual bool is_pipe_dflash() const { return false; }
    virtual bool is_causal_drafter() const { return false; }
    // VERIFY-PRESTAGE: draft rows of seq_id that the last verify decode replaced in place (read once; 0 = none)
    virtual int32_t prestage_take(llama_seq_id /*seq_id*/) { return 0; }

    // whether process() reads the rows of an embedding batch (the draft model decodes them); false skips their copy
    virtual bool needs_embd_rows() const { return true; }

    virtual void draft(common_speculative_draft_params_vec & dparams) = 0;

    // whether draft() reads the target's noise when dp.coupled is set; the others get no result_q then, so they draft their argmax
    virtual bool drafts_coupled() const { return false; }

    // Optional online verify/draft latency observation for adaptive cost models (no-op unless enabled).
    virtual void observe_round_ms(llama_seq_id /*seq_id*/, int32_t /*verify_rows*/, float /*verify_ms*/, float /*draft_ms*/) {}
    // (optional) XTREE: tokens committed by the round that just ended and its wall time (draft + verify + sampling)
    virtual void observe_round_tokens(llama_seq_id /*seq_id*/, int32_t /*n_chain*/, int32_t /*n_branch*/, float /*round_ms*/) {}
    virtual void observe_round_tokens_mu(int32_t /*n_seq*/, int32_t /*n_tokens_sum*/, float /*round_ms*/) {}

    // [MUPLAN] verify latency of a uniform multi-sequence pass (no-op unless the impl plans multi-sequence widths)
    virtual void observe_round_mu(int32_t /*n_seq*/, int32_t /*rows_per_seq*/, float /*verify_ms*/, float /*draft_ms*/) {}

    // Called when a higher-priority relay (e.g. hybrid 4-gram or copy-first) supplies the draft for seq_id
    // instead of this drafter, allowing deferred rejected rows at >= pos0 to be pruned before peer flushes.
    virtual void on_skip_draft(llama_seq_id /*seq_id*/, llama_pos /*pos0*/) {}

    virtual void accept(llama_seq_id seq_id, uint16_t n_accepted, bool is_other) = 0;

    // (optional) target top-1 probabilities of the tokens one verify round committed (CDEPTH history)
    virtual void note_target_conf(llama_seq_id /*seq_id*/, const float * /*p*/, size_t /*n*/) {}
    // [XBYTE] depth for the coming round in [0, cap] (0 = plain step), -1 = this drafter has no cost-aware depth
    virtual int32_t xbyte_plan(llama_seq_id /*seq_id*/, int32_t /*cap*/) { return -1; }

    // (optional) serialize/restore per-seq internal state (e.g. eagle3's deferred boundary).
    virtual size_t get_state_size(llama_seq_id /*seq_id*/) const { return 0; }
    virtual bool get_state(llama_seq_id /*seq_id*/, std::vector<uint8_t> & /*data*/) const { return false; }
    virtual void set_state(llama_seq_id /*seq_id*/, const std::vector<uint8_t> & /*data*/) {}

    // a step of the draft model failed: keep nothing of seq_id (rows of the target to read, rows still to decode) and
    // set back what the step may have left switched on in the draft context
    virtual void forget(llama_seq_id /*seq_id*/) {}

    // the draft model keeps no cache of its own text
    virtual bool reads_target_cache() const { return false; }

    // adds the sequences whose text rows went down with a failed decode (read once)
    virtual void rows_lost(std::vector<llama_seq_id> & /*seqs*/) {}

    // process() finds the target's rows by their index in the batch and skips those of other sequences (id -1)
    virtual bool skips_rows() const { return true; }

    // Slot resume is separate from partial checkpoints: adding carryover must not
    // change whether the server can capture an in-call prompt checkpoint.
    virtual bool get_resume_state(llama_seq_id seq_id, std::vector<uint8_t> & data) const { return get_state(seq_id, data); }
    virtual bool set_resume_state(llama_seq_id seq_id, const std::vector<uint8_t> & data) { set_state(seq_id, data); return !data.empty(); }

    // (optional) UZU-1T: per-depth candidate marginals of the last draft of seq_id (LLAMA_SPEC_TREE), nullptr = none
    virtual const common_spec_tree_marg * tree_marg(llama_seq_id /*seq_id*/) const { return nullptr; }

    // (optional) XTREE: the exact tree of the last draft of seq_id and its calibration state, nullptr = none
    virtual const common_spec_xtree * xtree(llama_seq_id /*seq_id*/) const { return nullptr; }
    virtual common_spec_xtree_calib * xtree_calib(llama_seq_id /*seq_id*/) { return nullptr; }

    // (optional) per-request extra diagnostics printed from common_speculative_print_stats
    virtual void print_extra_stats() const {}
    // (optional) Q4S-TREE: commit a winning leaf token at pos_leaf and hand off target hidden column leaf_col
    virtual bool commit_tree_leaf(llama_seq_id /*seq_id*/, llama_pos /*pos_leaf*/, llama_token /*leaf_tok*/,
            int32_t /*parent_col*/, int32_t /*leaf_col*/) {
        return false;
    }
};

struct common_speculative_impl_draft_simple : public common_speculative_impl {
    common_params_speculative_draft params;

    llama_batch batch;

    std::vector<common_sampler_ptr> smpls;

    common_speculative_impl_draft_simple(const common_params_speculative & params, uint32_t n_seq)
        : common_speculative_impl(COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE, n_seq, params.draft.n_max)
        , params(params.draft)
    {
        auto * ctx_dft = this->params.ctx_dft;
        auto * ctx_tgt = this->params.ctx_tgt;

        if (!ctx_dft) {
            throw std::runtime_error("draft-simple requires a draft context");
        }

        SPC_TRC("%s", "adding speculative implementation 'draft-simple'\n");
        SPC_TRC("- n_max=%d, n_min=%d, p_min=%f\n", this->params.n_max, this->params.n_min, this->params.p_min);
        SPC_TRC("- gpu_layers=%d, cache_k=%s, cache_v=%s, ctx_tgt=%s, ctx_dft=%s, devices=[%s]\n",
                this->params.n_gpu_layers,
                common_speculative_kv_type_name(llama_get_kv_cache_type_k(ctx_dft)),
                common_speculative_kv_type_name(llama_get_kv_cache_type_v(ctx_dft)),
                ctx_tgt ? "yes" : "no",
                ctx_dft ? "yes" : "no",
                common_speculative_get_devices_str(this->params.devices).c_str());

        batch = llama_batch_init(llama_n_batch(ctx_dft), 0, 1);

        // TODO: optimize or pass from outside?
        // {
        //     common_params_sampling params;
        //     params.no_perf = false;
        //
        //     params.top_k = 40;
        //     params.top_p = 0.9;
        //
        //     params.samplers = {
        //         COMMON_SAMPLER_TYPE_TOP_K,
        //         COMMON_SAMPLER_TYPE_TOP_P,
        //         COMMON_SAMPLER_TYPE_INFILL,
        //     };
        //
        //     result->smpl = common_sampler_init(llama_get_model(ctx_dft), params);
        // }

        smpls.resize(n_seq);
        for (auto & smpl : smpls) {
            common_params_sampling params;
            params.no_perf = false;
            params.top_k = 10;
            params.samplers.assign(1, COMMON_SAMPLER_TYPE_TOP_K);

            smpl.reset(common_sampler_init(llama_get_model(ctx_dft), params));
        }

        const bool vocab_cmpt = common_speculative_are_compatible(llama_get_model(ctx_tgt), llama_get_model(ctx_dft));
        SPC_DBG("vocab_cmpt = %d\n", vocab_cmpt);

        if (!vocab_cmpt) {
            SPC_ERR("%s", "the target and draft vocabs are not compatible\n");

            throw std::runtime_error("draft model vocab type must match target model to use speculation");
        }

        if (n_seq != llama_n_seq_max(ctx_dft)) {
            SPC_ERR("n_seq mismatch: %d != %d\n", n_seq, llama_n_seq_max(ctx_dft));

            throw std::runtime_error("the draft model number of sequences is incompatible with the speculative n_seq");
        }
    }

    ~common_speculative_impl_draft_simple() override {
        llama_batch_free(batch);
    }

    void begin(llama_seq_id /*seq_id*/, const llama_tokens & /*prompt*/) override {
        // noop
    }

    bool skips_rows() const override { return false; } // it decodes the batch as it is

    bool process(const llama_batch & batch) override {
        auto * ctx_dft = params.ctx_dft;

        llama_batch batch_dft = batch;
        batch_dft.logits = nullptr;

        const int ret = llama_decode(ctx_dft, batch_dft);

        if (ret != 0) {
            SPC_ERR("failed to decode draft batch, ret = %d\n", ret);

            return false;
        }

        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        auto & ctx_dft = params.ctx_dft;

        common_batch_clear(batch);

        // keep track of which sequences are still drafting
        int n_drafting = 0;
        std::vector<bool> drafting(n_seq);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];

            if (!dp.drafting) {
                continue;
            }

            n_drafting++;
            drafting[seq_id] = true;
            common_sampler_reset(smpls[seq_id].get());

            common_batch_add(batch, dp.id_last, dp.pos0, { seq_id }, true);
        }

        int ret = llama_decode(ctx_dft, batch);
        if (ret != 0) {
            SPC_ERR("llama_decode returned %d\n", ret);
            return;
        }

        int i = 0;

        while (n_drafting > 0) {
            int i_batch = 0;

            common_batch_clear(batch);

            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                if (!drafting[seq_id]) {
                    continue;
                }

                auto * smpl = smpls[seq_id].get();

                common_sampler_sample(smpl, ctx_dft, i_batch, true);
                ++i_batch;

                const auto * cur_p = common_sampler_get_candidates(smpl, true);

                for (int k = 0; k < std::min(3, (int) cur_p->size); ++k) {
                    SPC_DBG(" - seq_id %d, draft candidate %3d, pos %3d: %6d (%8.3f) '%s'\n",
                            seq_id, k, i, cur_p->data[k].id, cur_p->data[k].p,
                            common_token_to_piece(ctx_dft, cur_p->data[k].id).c_str());
                }

                // add drafted token for each sequence
                auto & dp = dparams.at(seq_id);
                auto & result = *dp.result;
                const llama_token id = common_spec_pick_shared_gumbel(
                        cur_p, dp, (uint64_t) result.size(), cur_p->data[0].id);

                // only collect very high-confidence draft tokens
                if (cur_p->data[0].p < params.p_min) {
                    drafting[seq_id] = false;
                    n_drafting--;

                    continue;
                }

                common_sampler_accept(smpl, id, true);

                result.push_back(id);

                if ((params.n_max <= (int) result.size()) ||
                    (dp.n_max > 0 && dp.n_max <= (int) result.size())) {
                    drafting[seq_id] = false;
                    n_drafting--;
                    continue;
                }

                common_batch_add(batch, id, dp.pos0 + i + 1, { seq_id }, true);
            }

            if (batch.n_tokens == 0) {
                break;
            }

            // evaluate the drafted tokens on the draft model
            ret = llama_decode(ctx_dft, batch);
            if (ret != 0) {
                SPC_ERR("llama_decode[%d] returned %d\n", i, ret);
                break;
            }

            ++i;
        }

        for (auto & dp : dparams) {
            if (!dp.drafting) {
                continue;
            }

            if (dp.result->size() < (size_t) params.n_min) {
                dp.result->clear();
            }
        }
    }

    void accept(llama_seq_id /*seq_id*/, uint16_t /*n_accepted*/, bool /*is_other*/) override {
        // noop
    }
};


// EAGLE3 speculative decoding state
//
// Input of draft decoder: (This is different compared to MTP)
//   At "pos P", the decoder takes input pair (t_{P+1}, g_P), with RoPE at P.
//     - t_{P+1} = token at sequence pos P+1 (the *next* token after P)
//     - g_P     = encoder output = projection of target's extracted hidden states at P
//
// Deferred boundary (MTP doesn't have this issue):
//   Within a single process() call with n_tokens, we can only write decoder KV for
//   training pos 0..n_tokens-2. The last training pos (n_tokens-1) needs t_{n_tokens}
//   which lies *outside* this batch — it is the token target will sample next or the first token from next ubatch.
//   So the last training pos of each process() call is *deferred* to whichever next call has
//   the missing token in hand:
//     - multi-ubatch prefill: the next process()'s first token completes the pair
//                              (handled by the per-seq "cross-ubatch bridge")
//     - single-ubatch prefill / after verify: draft()'s seed step uses "dp.id_last"
//                              (target's freshest sample) to complete the pair
//
// Per-seq carry-over state:
//   pending_g_last    [n_embd_dec]  ┐  the deferred boundary's (g, pos). Set by
//   pending_pos_last  llama_pos     ┘  process() at end of ubatch (= last row);
//                                       rebased by accept() to first-non-accepted pos.
//   verify_g          [N × n_embd_dec] snapshot of process()'s encoder output;
//   verify_pos_first  llama_pos         consumed by accept() to recover the right
//   verify_g_rows     int32_t           pending_g_last row for any n_accepted value.
//
// Performance is overall good but there is waste in verify cycle:
//   process() runs encoder + decoder on the *full* verify batch including rows for
//   rejected drafts. The KV at those positions is then dropped.
//
// TODO: Not sure if we need optimization for this waste?
// If so we may need hybrid stash:
//      in verify mode, have process() only stash features and let draft() seed run
//      encoder+decoder on n_accepted+1 rows).
struct common_speculative_impl_draft_eagle3 : public common_speculative_impl {
    common_params_speculative_draft params;
    llama_batch batch;

    std::vector<common_sampler_ptr> smpls;

    // backend sampler chain per seq, attached to ctx_dft
    std::vector<llama_sampler *> backend_chains;

    int32_t n_embd_dec = 0;       // draft hidden size
    int32_t n_embd_enc = 0;       // target_layer_ids_n * target_hidden_size
    int32_t n_embd_tgt = 0;       // target model hidden size
    int32_t n_layer_tgt = 0;      // target model layer count

    const int32_t * target_layer_ids   = nullptr; // model_dft's extract layer indices
    uint32_t        target_layer_ids_n = 0;

    // [per-seq] deferred boundary state
    std::vector<std::vector<float>> pending_g_last;
    std::vector<llama_pos>          pending_pos_last;
    std::vector<llama_token>        pending_tok;      // the token that draft() completed that boundary with, NULL = not known

    // [per-seq] snapshot of the most recent process()'s encoder output
    std::vector<std::vector<float>> verify_g;         // [n_seq][n_rows * n_embd_dec]
    std::vector<llama_pos>          verify_pos_first; // [n_seq] — pos of verify_g[seq][0]
    std::vector<int32_t>            verify_g_rows;    // [n_seq] — number of rows

    // scratch buffer for concatenated target features [n_tokens, n_embd_enc]
    std::vector<float> features_buf;
    std::vector<float> g_embd_buf;

    common_speculative_impl_draft_eagle3(const common_params_speculative & params, uint32_t n_seq)
        : common_speculative_impl(COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3, n_seq, params.draft.n_max)
        , params(params.draft)
    {
        SPC_TRC("%s", "adding speculative implementation 'draft-eagle3'\n");
        SPC_TRC("- n_max=%d, n_min=%d, p_min=%f, backend_sampling=%d\n", params.draft.n_max, params.draft.n_min, params.draft.p_min, (int) params.draft.backend_sampling);

        auto * ctx_tgt = this->params.ctx_tgt;
        auto * ctx_dft = this->params.ctx_dft;
        GGML_ASSERT(ctx_tgt && ctx_dft && "EAGLE3 requires ctx_tgt and ctx_dft to be set");

        const llama_model * model_dft = llama_get_model(ctx_dft);
        const llama_model * model_tgt = llama_get_model(ctx_tgt);

        target_layer_ids   = llama_model_target_layer_ids  (model_dft);
        target_layer_ids_n = llama_model_target_layer_ids_n(model_dft);
        if (target_layer_ids_n != 3) {
            throw std::runtime_error("draft model is not eagle3 (expected 3 extract layers, got " +
                                     std::to_string(target_layer_ids_n) + ")");
        }

        n_embd_tgt = llama_model_n_embd(model_tgt);
        n_embd_dec = llama_model_n_embd(model_dft);
        n_embd_enc = (int32_t) target_layer_ids_n * n_embd_tgt;
        n_layer_tgt = llama_model_n_layer(model_tgt);

        const int32_t n_b = (int32_t) llama_n_batch(ctx_dft);
        batch = llama_batch_init(/*n_tokens=*/ n_b, /*embd=*/ n_embd_dec, /*n_seq_max=*/ 1);
        // llama_batch_init allocates only one of token/embd; eagle3 decoder needs both.
        // TODO: fix, how to call without malloc
        batch.token = (llama_token *) malloc(sizeof(llama_token) * n_b);

        smpls.resize(n_seq);
        for (auto & s : smpls) {
            common_params_sampling sparams;
            sparams.no_perf  = false;
            sparams.top_k    = 10;
            sparams.samplers = { COMMON_SAMPLER_TYPE_TOP_K };
            s.reset(common_sampler_init(llama_get_model(ctx_dft), sparams));
        }

        // offload draft sampling to the backend
        backend_chains.assign(n_seq, nullptr);
        if (this->params.backend_sampling) {
            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                llama_sampler * chain = llama_sampler_chain_init(llama_sampler_chain_default_params());
                llama_sampler_chain_add(chain, llama_sampler_init_top_k(10));

                if (!llama_set_sampler(ctx_dft, seq_id, chain)) {
                    SPC_WRN("backend offload failed for seq_id=%d; using CPU sampler\n", (int) seq_id);
                    llama_sampler_free(chain);
                    chain = nullptr;
                }
                backend_chains[seq_id] = chain;
            }
        }

        // turn on extraction of the target layers' hidden states
        for (uint32_t k = 0; k < target_layer_ids_n; ++k) {
            if (target_layer_ids[k] < n_layer_tgt) {
                llama_set_embeddings_layer_inp(ctx_tgt, (uint32_t) target_layer_ids[k], true);
            } else if (target_layer_ids[k] == n_layer_tgt) {
                llama_set_embeddings_nextn(ctx_tgt, true, /*masked*/ false);
            } else {
                GGML_ABORT("EAGLE3: target layer id %d exceeds target n_layer %d", target_layer_ids[k], n_layer_tgt);
            }
        }

        // turn on extraction of the draft model's pre-norm hidden state
        // (used both for the encoder output g_embd and the decoder pre-norm output).
        llama_set_embeddings_nextn(ctx_dft, true, /*masked*/ true);

        pending_g_last.assign(n_seq, std::vector<float>(n_embd_dec, 0.0f));
        pending_pos_last.assign(n_seq, -1);
        pending_tok.assign(n_seq, LLAMA_TOKEN_NULL);

        verify_g.assign(n_seq, std::vector<float>());
        verify_pos_first.assign(n_seq, -1);
        verify_g_rows.assign(n_seq, 0);
    }

    ~common_speculative_impl_draft_eagle3() override {
        auto * ctx_dft = this->params.ctx_dft;
        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) backend_chains.size(); ++seq_id) {
            if (backend_chains[seq_id] == nullptr) {
                continue;
            }
            if (ctx_dft) {
                llama_set_sampler(ctx_dft, seq_id, nullptr);
            }
            llama_sampler_free(backend_chains[seq_id]);
        }
        backend_chains.clear();

        if (batch.token != nullptr) {
            free(batch.token);
            batch.token = nullptr;
        }
        llama_batch_free(batch);
    }

    void begin(llama_seq_id seq_id, const llama_tokens & prompt) override {
        const int32_t N = (int32_t) prompt.size();
        if (N <= 0) {
            return;
        }
        // expected state after prefill: ctx_dft has pos 0..N-2 (last position is deferred to
        // draft()'s seed step). Warn only if more than one position is missing.
        auto * ctx_dft = this->params.ctx_dft;
        const llama_pos pos_max = llama_memory_seq_pos_max(llama_get_memory(ctx_dft), seq_id);
        if (pos_max < N - 2) {
            SPC_WRN("ctx_dft pos_max=%d < N-2=%d — process() did not run on every prefill ubatch. "
                    "Drafts may degrade.\n",
                    (int) pos_max, N - 2);
        }
    }

    // process() skips an embedding batch
    bool needs_embd_rows() const override { return false; }

    bool process(const llama_batch & batch_in) override {
        if (batch_in.n_tokens <= 0) {
            return true;
        }

        if (batch_in.token == nullptr || batch_in.embd != nullptr) {
            return true;
        }

        const int32_t n_tokens = batch_in.n_tokens;

        // i_batch_beg[seq] / i_batch_end[seq]: inclusive batch indices of this seq's
        // first/last token in batch_in. Assumes per-seq tokens are contiguous within
        // the ubatch (server's default ordering).
        std::vector<int32_t> i_batch_beg(n_seq, -1);
        std::vector<int32_t> i_batch_end(n_seq, -1);
        for (int k = 0; k < n_tokens; ++k) {
            GGML_ASSERT(batch_in.n_seq_id[k] == 1);
            const llama_seq_id seq_id = batch_in.seq_id[k][0];
            if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
                continue;
            }
            i_batch_end[seq_id] = k;
            if (i_batch_beg[seq_id] < 0) {
                i_batch_beg[seq_id] = k;
            }
        }

        auto * ctx_tgt = this->params.ctx_tgt;
        auto * ctx_dft = this->params.ctx_dft;

        // Interleave each extract_layer's hidden state into a contiguous buffer of
        // shape [n_tokens, target_layer_ids_n * n_embd_tgt]. Then run EAGLE3 encoder
        // to get one g_embd row per token.
        features_buf.resize((size_t) n_tokens * n_embd_enc, 0.0f);

        for (uint32_t k = 0; k < target_layer_ids_n; ++k) {
            const float * layer = target_layer_ids[k] < n_layer_tgt
                ? llama_get_embeddings_layer_inp(ctx_tgt, (uint32_t) target_layer_ids[k])
                : llama_get_embeddings_nextn(ctx_tgt);
            if (!layer) {
                GGML_ABORT("EAGLE3: target layer %d input not extracted.", target_layer_ids[k]);
            }
            for (int32_t i = 0; i < n_tokens; ++i) {
                float * dst = features_buf.data() + (size_t) i * n_embd_enc + k * (size_t) n_embd_tgt;
                const float * src = layer + (size_t) i * n_embd_tgt;
                std::memcpy(dst, src, (size_t) n_embd_tgt * sizeof(float));
            }
        }

        g_embd_buf.resize((size_t) n_tokens * n_embd_dec);

        // llama_encode() requires the full encoder batch to fit in n_ubatch.
        // Allow batch > ubatch: eagle3's per-token encoder can be chunked safely.
        const int32_t n_ubatch_dft = (int32_t) llama_n_ubatch(ctx_dft);
        for (int32_t i = 0; i < n_tokens; i += n_ubatch_dft) {
            const int32_t n_chunk = std::min(n_ubatch_dft, n_tokens - i);

            llama_batch enc_batch = {
                /*.n_tokens =*/ n_chunk,
                /*.token    =*/ nullptr,
                /*.embd     =*/ features_buf.data() + (size_t) i * n_embd_enc,
                /*.pos      =*/ nullptr,
                /*.n_seq_id =*/ nullptr,
                /*.seq_id   =*/ nullptr,
                /*.logits   =*/ nullptr,
            };
            const int32_t rc = llama_encode(ctx_dft, enc_batch);
            if (rc != 0) {
                SPC_ERR("llama_encode(ctx_dft) failed rc=%d (n_tokens=%d, offset=%d)\n",
                        rc, (int) n_chunk, (int) i);
                return false;
            }

            // g_embd has shape [n_chunk, n_embd_dec] in ctx_dft's pre-norm embeddings buffer.
            const float * g_embd_chunk = llama_get_embeddings_nextn(ctx_dft);
            GGML_ASSERT(g_embd_chunk && "EAGLE3 encoder produced no output.");
            std::memcpy(g_embd_buf.data() + (size_t) i * n_embd_dec,
                        g_embd_chunk,
                        (size_t) n_chunk * n_embd_dec * sizeof(float));
        }

        const float * g_embd = g_embd_buf.data();

        const size_t row_bytes = (size_t) n_embd_dec * sizeof(float);

        // EAGLE3 decoder input convention: at memory pos P the input pair is
        // (token[P+1], g_embd[P]). This shifts the token index "left by one" relative to g_embd.
        //
        // Per seq, in order:
        //   (a) cross-ubatch bridge — when applicable, write the previously-deferred
        //       pos using this ubatch's first token + pending_g_last.
        //   (b) main write loop — for k in [beg, end-1], write (token[k+1], g_embd[k])
        //       at pos[k]. The last training pos (k=end) is left unwritten = new
        //       deferred boundary, completed by the next process() or draft() call.
        //   (c) refresh deferred state — stash this ubatch's full g_embd into verify_g,
        //       update pending_g_last / pending_pos_last to the last row.
        common_batch_clear(batch);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            const int32_t beg = i_batch_beg[seq_id];
            const int32_t end = i_batch_end[seq_id];
            if (beg < 0 || end < 0) {
                continue;
            }

            // cross-ubatch bridge — complete the prior ubatch's deferred boundary.
            // Fires iff all three preconditions hold:
            //   1) pending_pos_last >= 0
            //   2) pending_pos_last + 1 == pos[beg]
            //   3) the drafter's last row lies before pending_pos_last, or is the row there but may hold another token:
            //      a restored checkpoint, or rejected drafts, may go on with a token it was not written with
            const llama_pos pending_pos = pending_pos_last[seq_id];
            if (pending_pos >= 0 && pending_pos + 1 == batch_in.pos[beg]) {
                const llama_pos dft_pos_max = llama_memory_seq_pos_max(llama_get_memory(ctx_dft), seq_id);
                const bool stale = pending_pos == dft_pos_max && pending_tok[seq_id] != batch_in.token[beg];
                if (stale) {
                    llama_memory_seq_rm(llama_get_memory(ctx_dft), seq_id, pending_pos, -1);
                }
                if (pending_pos > dft_pos_max || stale) {
                    common_batch_add(batch, batch_in.token[beg], pending_pos, { seq_id }, /*logits=*/ false);
                    std::memcpy(batch.embd + (size_t) (batch.n_tokens - 1) * n_embd_dec,
                                pending_g_last[seq_id].data(), row_bytes);
                }
            }

            for (int32_t k = beg; k < end; ++k) {
                common_batch_add(batch, batch_in.token[k + 1], batch_in.pos[k], { seq_id }, /*logits=*/ false);
                std::memcpy(batch.embd + (size_t) (batch.n_tokens - 1) * n_embd_dec,
                            g_embd + (size_t) k * n_embd_dec, row_bytes);
            }

            // refresh deferred state
            const int32_t n_rows = end - beg + 1;
            verify_pos_first[seq_id] = batch_in.pos[beg];
            pending_pos_last[seq_id] = batch_in.pos[end];
            pending_tok[seq_id]      = LLAMA_TOKEN_NULL;
            verify_g_rows[seq_id]    = n_rows;
            verify_g[seq_id].resize((size_t) n_rows * n_embd_dec, 0.0f);
            std::memcpy(verify_g[seq_id].data(),       g_embd + (size_t) beg * n_embd_dec, row_bytes * n_rows);
            std::memcpy(pending_g_last[seq_id].data(), g_embd + (size_t) end * n_embd_dec, row_bytes);
        }

        if (batch.n_tokens > 0) {
            const int32_t rc = llama_decode(ctx_dft, batch);
            if (rc != 0) {
                SPC_ERR("llama_decode(ctx_dft) failed rc=%d (n_tokens=%d, ubatch_pos[0]=%d)\n",
                        rc, (int) batch.n_tokens, (int) batch_in.pos[0]);
                return false;
            }
        }

        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        auto & ctx_dft = params.ctx_dft;

        common_batch_clear(batch);

        // keep track of which sequences are still drafting
        int n_drafting = 0;
        std::vector<bool> drafting(n_seq);

        const size_t row_bytes = (size_t) n_embd_dec * sizeof(float);

        // Complete the deferred boundary pair (dp.id_last, pending_g_last) at memory
        // pos pending_pos_last. dp.id_last is target's freshest sample (= corrected
        // token after verify, or first generated token after prefill), matching the
        // EAGLE3 input convention (token[P+1], g_embd[P]) at pos P.
        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];

            if (!dp.drafting) {
                continue;
            }
            if (pending_pos_last[seq_id] < 0) {
                continue;
            }

            n_drafting++;
            drafting[seq_id] = true;
            common_sampler_reset(smpls[seq_id].get());

            llama_memory_seq_rm(llama_get_memory(ctx_dft), seq_id, pending_pos_last[seq_id], -1);

            pending_tok[seq_id] = dp.id_last;
            common_batch_add(batch, dp.id_last, pending_pos_last[seq_id], { seq_id }, true);
            std::memcpy(batch.embd + (size_t) (batch.n_tokens - 1) * n_embd_dec,
                        pending_g_last[seq_id].data(),
                        row_bytes);
        }

        if (batch.n_tokens == 0) {
            return;
        }

        int ret = llama_decode(ctx_dft, batch);
        if (ret != 0) {
            SPC_ERR("llama_decode returned %d\n", ret);
            return;
        }

        int i = 0;

        while (n_drafting > 0) {
            int i_batch = 0;

            common_batch_clear(batch);

            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                if (!drafting[seq_id]) {
                    continue;
                }

                auto * smpl = smpls[seq_id].get();

                common_sampler_sample(smpl, ctx_dft, i_batch, true);
                // pre-norm hidden state of this position becomes g_embd for the next step
                const float * prenorm = llama_get_embeddings_nextn_ith(ctx_dft, i_batch);
                ++i_batch;

                const auto * cur_p = common_sampler_get_candidates(smpl, true);

                for (int k = 0; k < std::min(3, (int) cur_p->size); ++k) {
                    SPC_DBG(" - seq_id %d, draft candidate %3d, pos %3d: %6d (%8.3f) '%s'\n",
                            seq_id, k, i, cur_p->data[k].id, cur_p->data[k].p,
                            common_token_to_piece(ctx_dft, cur_p->data[k].id).c_str());
                }

                auto & dp = dparams.at(seq_id);
                auto & result = *dp.result;
                const llama_token id = common_spec_pick_shared_gumbel(
                        cur_p, dp, (uint64_t) result.size(), cur_p->data[0].id);

                // only collect very high-confidence draft tokens
                // (configurable via --spec-draft-p-min, set to 0.0 to disable early-stop)
                if (cur_p->data[0].p < params.p_min) {
                    drafting[seq_id] = false;
                    n_drafting--;

                    continue;
                }

                common_sampler_accept(smpl, id, true);

                result.push_back(id);

                if (params.n_max <= (int) result.size()) {
                    drafting[seq_id] = false;
                    n_drafting--;
                    continue;
                }

                common_batch_add(batch, id, pending_pos_last[seq_id] + (i + 1), { seq_id }, true);
                std::memcpy(batch.embd + (size_t) (batch.n_tokens - 1) * n_embd_dec, prenorm, row_bytes);
            }

            if (batch.n_tokens == 0) {
                break;
            }

            ret = llama_decode(ctx_dft, batch);
            if (ret != 0) {
                SPC_ERR("llama_decode[%d] returned %d\n", i, ret);
                break;
            }

            ++i;
        }

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            if (dp.result->size() < (size_t) params.n_min) {
                dp.result->clear();
            }
        }
    }

    void accept(llama_seq_id seq_id, uint16_t n_accepted, bool /*is_other*/) override {
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
            return;
        }

        const int32_t n_rows = verify_g_rows[seq_id];
        if (n_rows <= 0) {
            return;
        }

        const int32_t i_g = std::min<int32_t>(n_accepted, n_rows - 1);
        pending_pos_last[seq_id] = verify_pos_first[seq_id] + i_g;
        pending_tok[seq_id]      = LLAMA_TOKEN_NULL; // its row holds the rejected draft
        std::memcpy(pending_g_last[seq_id].data(),
                    verify_g[seq_id].data() + (size_t) i_g * n_embd_dec,
                    (size_t) n_embd_dec * sizeof(float));
    }

    void forget(llama_seq_id seq_id) override {
        if (seq_id >= 0 && seq_id < (llama_seq_id) n_seq) {
            verify_g_rows[seq_id]    = 0;
            pending_pos_last[seq_id] = -1;
        }
    }

    // we only need to stash the deferred boundary's g_embd row for recurrent/hybrid targets:
    // their single-position checkpoints drop it on restore
    bool need_boundary_stash() const {
        const llama_model * model_tgt = llama_get_model(params.ctx_tgt);
        return llama_model_is_recurrent(model_tgt) || llama_model_is_hybrid(model_tgt);
    }

    size_t get_state_size(llama_seq_id seq_id) const override {
        if (!need_boundary_stash() || seq_id < 0 || seq_id >= (llama_seq_id) n_seq || pending_pos_last[seq_id] < 0) {
            return 0;
        }
        const size_t width = pending_g_last[seq_id].size();
        return width > (SIZE_MAX - sizeof(llama_pos)) / sizeof(float) ? SIZE_MAX : sizeof(llama_pos) + width * sizeof(float);
    }

    bool get_state(llama_seq_id seq_id, std::vector<uint8_t> & data) const override {
        const size_t bytes = get_state_size(seq_id);
        if (bytes == 0 || bytes == SIZE_MAX) {
            return false;
        }
        const llama_pos          pos = pending_pos_last[seq_id];
        const std::vector<float> & g = pending_g_last[seq_id];

        data.resize(bytes);
        std::memcpy(data.data(),                     &pos,     sizeof(llama_pos));
        std::memcpy(data.data() + sizeof(llama_pos), g.data(), g.size() * sizeof(float));
        return true;
    }

    void set_state(llama_seq_id seq_id, const std::vector<uint8_t> & data) override {
        if (!need_boundary_stash()) {
            return;
        }
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
            return;
        }
        if (data.size() != sizeof(llama_pos) + (size_t) n_embd_dec * sizeof(float)) {
            return;
        }

        llama_pos pos = -1;
        std::memcpy(&pos, data.data(), sizeof(llama_pos));

        pending_pos_last[seq_id] = pos;
        pending_tok[seq_id]      = LLAMA_TOKEN_NULL;
        pending_g_last[seq_id].resize(n_embd_dec);
        std::memcpy(pending_g_last[seq_id].data(), data.data() + sizeof(llama_pos), (size_t) n_embd_dec * sizeof(float));
    }
};

// DFlash: block-diffusion drafting with a draft-side KV cache injection
// INKSPEC_LOG=<path>: drafter slot logits of the last DSpark draft (host-argmax path, LLAMA_DSPARK_IDS=0), read by
// the server's verify-side log. Pure logging: no RNG, no state change.
std::vector<std::vector<float>> & common_inkspec_dft_logits() {
    static std::vector<std::vector<float>> v;
    return v;
}
bool common_inkspec_log_on() {
    static const bool on = getenv("INKSPEC_LOG") != nullptr;
    return on;
}

struct common_speculative_impl_draft_dflash : public common_speculative_impl {
    common_params_speculative_draft params;

    llama_batch batch;        // noise tokens
    llama_batch batch_inject; // target features for KV cache injection

    std::vector<common_sampler_ptr> smpls;

    // backend sampler chain per seq, attached to ctx_dft
    std::vector<llama_sampler *> backend_chains;

    int32_t n_embd_dec = 0;  // draft hidden size
    int32_t n_embd_enc = 0;  // target_layer_ids_n * target_hidden_size
    int32_t n_embd_tgt = 0;  // target model hidden size

    int32_t     block_size    = 0;
    llama_token mask_token_id = 0;

    bool    is_lilicorr    = false;
    int32_t lilicorr_top_k = 0;
    size_t lilicorr_rows = 0;
    mutable std::vector<float> lilicorr_embd;
    mutable std::vector<llama_pos> lilicorr_pos;

    // [T5-IDLE] H1: device-side target feature injection via layer_inp_dev + add_embd_row (LLAMA_DSPARK_DEV_INJECT=0 = host copy)
    bool         use_dev_inject = false;
    common_batch batch_inject_dev;

    // [T5-IDLE] H2: async DSpark process() overlap with post_decode() (LLAMA_DSPARK_ASYNC_PROCESS=0 = sync inside process())
    bool                           async_rnn_process = false;
    mutable bool                   pending_rnn_valid = false;
    mutable llama_seq_id           pending_rnn_seq   = 0;
    mutable std::vector<llama_pos> pending_rnn_pos;
    // [INJECT-MU] one sequence id per pending row when the pending decode held several sequences (rows grouped by
    // sequence); empty = every row belongs to pending_rnn_seq
    mutable std::vector<llama_seq_id> pending_rnn_seqs;

    // VERIFY-PRESTAGE (LLAMA_SPEC_VERIFY_PRESTAGE=1, default off): draft() returns placeholder tokens right after the
    // draft graph is launched and arms the target's verify hook; the hook (prestage_resolve, inside the target's
    // verify decode, after its inputs are set) waits for the drafter and writes the real ids and their q into the
    // caller's result vectors and into the verify ubatch. A placeholder is the committed token with a point-mass q,
    // so a round whose hook does not fire or does not match still verifies exactly (it only drafts badly).
    struct prestage_state {
        bool         active  = false; // a draft decode is in flight and the target's hook is armed
        llama_seq_id seq     = -1;
        int32_t      beg     = 0;     // first block row of the seq in the draft batch
        int32_t      k0      = 0;     // placeholders handed out
        llama_pos    pos0    = 0;     // position of the committed token (row 0 of the verify batch)
        llama_token  id_last = LLAMA_TOKEN_NULL;
        int32_t      sk      = 0;     // K of the sampled walk of this draft (0 = argmax ids)
        float        st      = 1.0f;  // its draw temperature
        llama_tokens * result = nullptr;
        std::vector<std::vector<llama_token_data>> * result_q = nullptr;
        llama_seq_id patched_seq = -1; // the hook replaced the placeholders of this seq (read once by the caller)
        int32_t      patched_n   = 0;
    };
    mutable prestage_state prestage;
    // rounds: armed = placeholders handed out; patched = the hook wrote every row; partial = it stopped at a row (rest
    // stay placeholders); mismatch = it fired on a batch that is not the armed draft; dropped = it never fired
    mutable uint64_t n_prestage_armed = 0, n_prestage_patched = 0, n_prestage_partial = 0, n_prestage_mismatch = 0, n_prestage_dropped = 0;

    void observe_round_tokens(llama_seq_id seq_id, int32_t n_chain, int32_t n_branch, float round_ms) override {
        if (xtree_on && seq_id >= 0 && seq_id < (llama_seq_id) xtree_sel.size()) {
            if (common_spec_wide64_on() && xtree_sel[seq_id].last >= 0 && n_chain + n_branch > 0 && round_ms > 0.0f) {
                xtree_wide_rate.add_at(1, (double) (n_chain + n_branch), (double) round_ms);
            }
            xtree_sel[seq_id].observe(n_chain, n_branch, round_ms);
        }
    }

    void observe_round_tokens_mu(int32_t n_seq_obs, int32_t n_tokens_sum, float round_ms) override {
        if (xtree_on && n_seq_obs >= 2 && n_seq_obs < (int32_t) xtree_sel_mu.size()) {
            xtree_sel_mu[(size_t) n_seq_obs].observe(n_tokens_sum, 0, round_ms); // the sum holds the branches already
        }
    }

    void observe_round_ms(llama_seq_id seq_id, int32_t verify_rows, float verify_ms, float draft_ms) override {
        if (xtree_on) {
            xtree_cost.observe(verify_rows, verify_ms, draft_ms);
            if (common_spec_wide64_on() && seq_id >= 0 && (size_t) seq_id < xtree_wide_depth_k.size()) {
                // the planner adds the attention of the rows itself: teach the bucket price without it
                const double attn = xtree_wide_cost.seed.attn_user_ms(verify_rows, xtree_wide_depth_k[seq_id]);
                xtree_wide_cost.teach(verify_rows, (double) verify_ms - attn);
            }
            // a tree round reports tree rows: the chain planner's curve keeps plain chain rounds only
            if (seq_id < 0 || seq_id >= (llama_seq_id) xtree_sel.size() || xtree_sel[seq_id].last != 0) {
                return;
            }
        }
        if (lattice_plan && lattice_cost_ema) {
            lattice_cost.observe(verify_rows, verify_ms, draft_ms);
        }
    }

    void observe_round_mu(int32_t n_seq_obs, int32_t rows, float verify_ms, float draft_ms) override {
        if (!mu_plan || n_seq_obs < 2 || n_seq_obs >= (int32_t) mu_cost.size() || rows < 1 ||
                rows >= (int32_t) mu_cost[n_seq_obs].ms.size() || !std::isfinite(verify_ms) || verify_ms <= 0.05f || verify_ms > 5000.0f) {
            return;
        }
        auto & t = mu_cost[n_seq_obs];
        const float a = 0.25f;
        t.ms[rows]   = t.n[rows] == 0 ? verify_ms : (1.0f - a) * t.ms[rows] + a * verify_ms;
        t.n[rows]   += 1;
        t.last[rows] = mu_rounds;
        mu_obs++;
        if (std::isfinite(draft_ms) && draft_ms > 0.0f && draft_ms < 1000.0f) {
            mu_draft_ms = mu_draft_n == 0 ? draft_ms : 0.75f * mu_draft_ms + 0.25f * draft_ms;
            mu_draft_n++;
        }
    }

    float mu_verify_ms(int32_t n_s, int32_t rows) const {
        const auto & t = mu_cost[n_s];
        if (t.n[rows] > 0) {
            return t.ms[rows];
        }
        float lo = -1.0f; // dearest observed shorter width: a lower bound when cost grows with rows
        for (int32_t r = 1; r < rows; ++r) {
            if (t.n[r] > 0) {
                lo = std::max(lo, t.ms[r]);
            }
        }
        return lo > 0.0f ? lo : lattice_cost.verify_ms(std::min(n_s * rows, (int32_t) common_lattice_cost::EMA_MAX_ROWS));
    }

    // L for this round, or -1 (fewer than two planned sequences). n_pos_s: each sequence's walk cap; fc: forecasts.
    int32_t mu_plan_pick(int32_t n_s, const std::vector<int32_t> & n_pos_s, const std::vector<std::vector<float>> & fc, int32_t l_min) {
        // the shared length stays within every planned sequence's own cap, so each planned pass is uniform and gets observed
        // (a longer L would leave the capped sequence short, the pass ragged, and an optimistic unseen width never measured)
        int32_t n_pos_max = n_pos_s.empty() ? 0 : INT32_MAX;
        for (int32_t v : n_pos_s) {
            n_pos_max = std::min(n_pos_max, v);
        }
        if (n_s < 2 || n_s >= (int32_t) mu_cost.size() || n_pos_max < 1) {
            return -1;
        }
        n_pos_max = std::min<int32_t>(n_pos_max, (int32_t) mu_cost[n_s].ms.size() - 2);
        l_min     = std::max(0, std::min(l_min, n_pos_max));
        mu_rounds++;
        const auto & t = mu_cost[n_s];
        if (mu_probe_every > 0 && mu_rounds % (uint64_t) mu_probe_every == 0) {
            int32_t  pick = -1;
            uint64_t oldest = UINT64_MAX;
            for (int32_t L = std::max(1, l_min); L <= n_pos_max; ++L) {
                const uint64_t when = t.n[L + 1] == 0 ? 0 : t.last[L + 1] + 1;
                if (when < oldest) {
                    oldest = when;
                    pick   = L;
                }
            }
            if (pick > 0) {
                mu_probes++;
                return pick;
            }
        }
        const float  d_ms   = mu_draft_n > 0 ? mu_draft_ms : lattice_cost.draft_ms;
        int32_t      best   = l_min;
        double       best_r = -1.0;
        for (int32_t L = l_min; L <= n_pos_max; ++L) {
            double e = 0.0;
            for (size_t s = 0; s < fc.size(); ++s) {
                double es = 1.0, prod = 1.0;
                const int32_t ls = std::min(L, n_pos_s[s]);
                for (int32_t j = 0; j < ls && j < (int32_t) fc[s].size(); ++j) {
                    prod *= fc[s][j];
                    es   += prod;
                }
                e += es;
            }
            const double r = e / ((double) d_ms + (double) mu_verify_ms(n_s, L + 1));
            if (r > best_r * (1.0 + 1e-9)) { // ties keep the shorter draft
                best_r = r;
                best   = L;
            }
        }
        return best;
    }

    void prestage_log_counts() const {
        LOG_INF("verify prestage COUNTS: armed %llu patched %llu partial %llu mismatch %llu dropped %llu\n",
                (unsigned long long) n_prestage_armed, (unsigned long long) n_prestage_patched, (unsigned long long) n_prestage_partial,
                (unsigned long long) n_prestage_mismatch, (unsigned long long) n_prestage_dropped);
    }

    bool    is_dflash2     = false;
    // GLIM15-F: LLAMA_G15_DRAFT_SELECT=1 best-path greedy walk; plain DFlash-2 selector drafters only (not DSpine)
    bool    g15_select     = false;
    uint64_t g15_select_n  = 0;
    bool    is_mrope       = false;
    bool    skip_media_rows = false; // VISSPEC-DRAFT: flag on and an M-RoPE target (common/visspec.h)
    int32_t selector_top_k = 0;

    // DFlash2 probabilistic drafting: one generator per sequence and the seed it was last seeded with (-1: reseed)
    std::vector<std::mt19937> dflash2_rng;
    std::vector<int64_t>      dflash2_seed;

    // XTREE (--spec-tree / LLAMA_SPEC_XTREE=1, default off): the exact tree of the last sampled draft per sequence
    // (the server verifies it), the per-sequence q calibration and prompt-match index, and a verify cost model over
    // 1..32 rows (fed with the tree's own row count)
    bool                                  xtree_on = false;
    std::vector<common_spec_xtree>        xtrees;
    std::vector<uint8_t>                  xtree_valid;
    std::vector<common_spec_xtree_calib>  xtree_cal;
    std::vector<common_spec_xtree_suffix> xtree_sfx;
    common_lattice_cost                   xtree_cost;
    // LLAMA_SPEC_WIDE64 only: learned verify bucket prices, round rate and the context depth (K tokens) of each
    // sequence's last tree, for the wide tree planner
    common_spec_learned_cost              xtree_wide_cost;
    common_spec_rate_ema                  xtree_wide_rate;
    std::vector<double>                   xtree_wide_depth_k;
    uint64_t xtree_n_built = 0, xtree_rows_sum = 0;
    // tree-or-chain selector (LLAMA_SPEC_XTREE_SELECT, default on): tokens per ms of tree rounds vs plain chain rounds,
    // as decayed sums of tokens over decayed sums of ms (one round's token count is too noisy for a per-round average),
    // from earlier rounds only, so the choice never sees this round's draws. Alternate until both have 32 rounds; then
    // trees only while they beat the chain by 3%, with the other mode every 32nd round to keep its estimate fresh.
    std::vector<common_spec_xtree_rate> xtree_sel;
    std::vector<common_spec_xtree_rate> xtree_sel_mu;
    bool xtree_select = true;

    // [DSPINE-V07] verify-length planner over the lattice (LLAMA_SPEC_LATTICE_PLAN=1, default off): cost model
    // (LLAMA_SPEC_VERIFY_COST="rows:ms,...", LLAMA_SPEC_DRAFT_MS), per-seq acceptance calibration, the drafted
    // tokens' probabilities of the last draft, and a histogram of planned draft lengths
    bool                              lattice_plan     = false;
    bool                              lattice_cost_ema = false;
    bool                              dspine_nucleus   = false;
    common_lattice_cost               lattice_cost;
    std::vector<common_lattice_calib> lattice_calib;
    std::vector<std::vector<float>>   lattice_conf;
    std::vector<uint64_t>             lattice_n_plan;

    // [MUPLAN] multi-sequence verify-length planner (LLAMA_SPEC_MU_PLAN; default on for Muse Glimmer via the arch-defaults apply_env row, =0 off; needs the lattice planner).
    // The per-sequence planner prices a draft with a one-sequence verify curve learned from solo rounds. With two or
    // more sequences in one verify batch that curve is wrong twice: the rows of all sequences share one weight pass,
    // and a target that splits the batch by sequence (one KV stream per sequence) runs one more pass for every distinct
    // width. Rare solo observations (a prefill tail, one slot left) also lock the curve, so a run can stay at a short
    // width for its whole life. MUPLAN picks ONE length L for every sequence of a multi-sequence round, before any
    // token is drawn, maximising
    //     sum_s E_s(L) / (draft_ms + verify_mu(n, L + 1))       E_s(L) = 1 + sum_{j < L} prod_{m <= j} a_s[m]
    // where a_s is the argmax-chain forecast the per-sequence planner makes at the anchor (lattice + calibration only)
    // and verify_mu(n, r) is learned from uniform n-sequence passes only (every sequence r rows, one call, no prompt
    // rows). An unseen (n, r) is priced at the dearest observed r' < r for that n (cost grows with rows), else at the
    // one-sequence curve for n * r rows: optimistic, so each width gets tried once and an early outlier cannot hide a
    // width for ever; every LLAMA_SPEC_MU_PLAN_PROBE (64) rounds the width observed longest ago is re-measured.
    // Exact: L depends on the lattice, the calibration and past timings only, never on this round's draws; the walk
    // then drafts exactly L positions (the planner's stop is held off, its acceptance record and calibration go on).
    struct mu_cost_tab {
        std::vector<float>    ms;     // [rows] EMA verify ms
        std::vector<uint32_t> n;      // [rows] observations
        std::vector<uint64_t> last;   // [rows] mu round of the last observation
    };
    bool                     mu_plan        = false;
    int32_t                  mu_probe_every = 64;
    std::vector<mu_cost_tab> mu_cost;          // [n_seq]
    float                    mu_draft_ms    = -1.0f;
    uint32_t                 mu_draft_n     = 0;
    uint64_t                 mu_rounds      = 0;
    uint64_t                 mu_probes      = 0;
    uint64_t                 mu_obs         = 0;
    std::vector<uint64_t>    mu_n_len;         // [L] rounds planned at L

    // [DSPINE4] acceptance-adaptive draft width (LLAMA_DSPINE_ADAPT="lo:up:down[:alpha]", default off): each seq drafts lo
    // tokens or the full --spec-draft-n-max, from an EMA of its past kept tokens per round (kept drafts + 1): widen when
    // the EMA reaches up, narrow when it falls below down. Only past rounds decide the width, so the accept law is unchanged.
    bool                 aw_on    = false;
    int32_t              aw_lo    = 7;
    float                aw_up    = 7.0f;
    float                aw_down  = 6.0f;
    float                aw_alpha = 0.125f;
    std::vector<int32_t> aw_width;   // per seq: the width the next draft uses
    std::vector<int32_t> aw_drafted; // per seq: the width of the last draft (0 = none pending)
    std::vector<float>   aw_ema;
    uint64_t             aw_rounds[2] = { 0, 0 }; // rounds drafted at lo / hi
    uint64_t             aw_switch    = 0;

    // [DSPINE-ADAPT-B] two-tier EMA width controller (LLAMA_DSPINE_ADAPT_B=1, default off, never with aw_on): picks lo or hi draft width before drafting
    // using only past verified acceptance, keeping two CUDA graph shapes and exact output distribution.
    bool                              dspine_adapt = false;
    common_dspine_adapt_params        dspine_adapt_cfg;
    std::vector<common_dspine_adapt>  dspine_adapt_ctrl;
    std::vector<int32_t>              dspine_adapt_last;
    std::vector<uint64_t>             dspine_adapt_rounds;

    // draft-dspark: the draft carries a Markov head and uses an anchor-first block layout
    const bool is_dspark;

    // dspark speculators
    bool sample_from_anchor = true;

    // block-internal attention
    bool causal_attn = false;

    // Inkling2 DSpark (dflash.dspark.markov_rank): a recurrent markov head conditioned on the context feature of the
    // committed anchor, which comes back from the injection (h_nextn) and is kept per sequence by position in the
    // lilicorr_* rows; the draft block carries it as the state embedding of its entries (batch_rnn)
    bool         has_rnn_context = false;
    bool         use_dev_frnn    = false; // LLAMA_DSPARK_FRNN_DEV=1: keep f_rnn on GPU between process() and draft()
    int32_t      dspark_rank     = 0;     // markov rank; with ids_out the walked slots carry their id at h_nextn[rank]
    bool         dspark_ids      = false; // ids_out was set for the last draft decode
    int32_t      dspark_sk       = 0;     // INKSPEC: K of the sampled walk of the last draft decode (0 = argmax)
    float        dspark_st       = 1.0f;  // INKSPEC: its draw temperature
    std::vector<float> dspark_noise;      // INKSPEC: Gumbel noise [K, n_blocks, walk]
    bool         tree_greedy     = false; // UZU-1T: the sampled layout of the last draft decode is a greedy argmax walk
    // INKSPEC2: adaptive draft depth (the MTP streak controller) per seq, in [n_min_adaptive, n_max]; the markov walk
    // runs only to the deepest cap of the round. Drafter-side history only (verified counts), so p/q stays exact.
    bool         ds_adaptive = false;
    bool         mu2_rowplan = false;
    std::vector<common_speculative_adaptive> ds_ctrl; // [n_seq]
    std::vector<int32_t> ds_cap;   // [n_seq] cap of the last draft call
    std::vector<int32_t> ds_last;  // [n_seq] tokens drafted by the last draft call
    common_batch batch_rnn;
    // UZU-1T (LLAMA_SPEC_TREE): candidates of every walked slot of the last draft, per seq; greedy requests then take
    // the sampled layout with zero noise (the same argmax walk) so the K candidates reach the host
    std::vector<common_spec_tree_marg> tree_margs;
    // TREESRC (LLAMA_SPEC_TREE_DSPINE=1, with LLAMA_SPEC_TREE): the DSpine (DFlash2) lattice walk fills tree_margs too,
    // each drafted position's k lattice candidates given the drafted predecessor; off = no candidates, chains only
    bool tree_dspine = false;
    // INKDEPTH: per-round kept depth from the sampled walk (speculative-inkdepth.h); idp_legacy = the fixed depth it
    // replaces, used when several sequences draft in one round or the walk is not sampled
    std::unique_ptr<common_inkdepth> idp;
    int32_t      idp_legacy = 0;
    llama_seq_id idp_seq    = -1; // the single drafting seq of the round in flight (-1: none)
    // LLAMA_INKDEPTH_MU=1 (default off): one INKDEPTH controller per sequence, so every drafting user walks and keeps his
    // own depth in rounds several users draft together (off: those rounds draft at idp_legacy). Each controller times
    // the shared round scaled by its share of the verify rows. LLAMA_INKDEPTH_MU_EQ=1: cut every kept draft of the round
    // to the shortest one (equal rows per user = one verify pass). LLAMA_INKDEPTH_MU_ROWS=32: total verify rows cap.
    std::vector<std::unique_ptr<common_inkdepth>> idp_mu; // [n_seq]; empty = off
    std::vector<int32_t> idp_mu_walk; // [n_seq] walk of the round in flight (0 = the seq is not on its controller)
    std::vector<int32_t> idp_mu_rows; // [n_seq] verify rows (kept + 1) of the last round, for the shares
    bool      idp_mu_eq     = false;
    int32_t   idp_mu_rowcap = 32;
    long long idp_mu_rounds = 0, idp_mu_trims = 0, idp_mu_capped = 0, idp_mu_unequal = 0;
    // INKDEPTH_MU_B (MU4X lever b, LLAMA_INKDEPTH_MU_B=1, off by default; second implementation next to idp_mu above, never both):
    // per-seq kept depth when several seqs draft (speculative-inkdepth-mu.h)
    std::unique_ptr<common_inkdepth_mu> idmu;
    bool idmu_round = false; // this draft call walks mu->walk for every seq and allocates the kept slots after the walk
    std::vector<std::array<float, common_inkdepth::MAXD>> idmu_q; // [n_seq] pre-draw qmax per slot of the round

    const int32_t * target_layer_ids   = nullptr; // model_dft's extract layer indices
    uint32_t        target_layer_ids_n = 0;
    int32_t         n_layer_tgt        = 0;       // extract id == n_layer_tgt -> pre-final-norm state (nextn or layer_inp[n_layer])
    bool            use_layer_inp_final = false;  // extract id == n_layer_tgt via layer_inp[n_layer] instead of nextn
    bool            is_nemochonk_tgt    = false;  // target model is general.architecture == "nemochonk"
    bool            is_qwen4exp_tgt     = false;  // target model is general.architecture == "qwen4exp"

    // (upstream 2cbca389f injects the target features from the target's device buffer through common_batch
    //  add_embd_row; this tree's DFlash drafter feeds llama_batch host copies, so that path is not ported)

    common_speculative_impl_draft_dflash(const common_params_speculative & params, uint32_t n_seq,
            common_speculative_type type = COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH)
        : common_speculative_impl(type, n_seq, params.draft.n_max)
        , params(params.draft)
        , is_dspark(type == COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK)
    {
        auto * ctx_tgt = this->params.ctx_tgt;
        auto * ctx_dft = this->params.ctx_dft;
        GGML_ASSERT(ctx_tgt && ctx_dft && "DFlash requires ctx_tgt and ctx_dft to be set");

        const llama_model * model_dft = llama_get_model(ctx_dft);
        const llama_model * model_tgt = llama_get_model(ctx_tgt);

        target_layer_ids   = llama_model_target_layer_ids  (model_dft);
        target_layer_ids_n = llama_model_target_layer_ids_n(model_dft);
        GGML_ASSERT(target_layer_ids_n > 0 && "DFlash model has no target_layer_ids");

        n_embd_tgt    = llama_model_n_embd(model_tgt);
        n_embd_dec    = llama_model_n_embd(model_dft);
        n_embd_enc    = (int32_t) target_layer_ids_n * n_embd_tgt;

        // read the trained block size from the dflash.block_size metadata key
        block_size = 16;
        {
            char buf[32] = {};
            if (llama_model_meta_val_str(model_dft, "dflash.block_size", buf, sizeof(buf)) >= 0) {
                block_size = std::atoi(buf);
            }
            if (llama_model_meta_val_str(model_dft, "dflash.sample_from_anchor", buf, sizeof(buf)) >= 0) {
                sample_from_anchor = std::strcmp(buf, "true") == 0;
            }
            if (llama_model_meta_val_str(model_dft, "dflash.attention.causal", buf, sizeof(buf)) >= 0) {
                causal_attn = std::strcmp(buf, "true") == 0;
            }
        }

        selector_top_k = llama_model_dflash_selector_top_k(model_dft);
        is_dflash2     = selector_top_k > 0;
        if (const char * e = getenv("LLAMA_G15_DRAFT_SELECT"); is_dflash2 && e && atoi(e) != 0) {
            g15_select = llama_model_dflash_has_selector(model_dft);
            LOG_INF("%s: GLIM15-F LLAMA_G15_DRAFT_SELECT=%d (best-path greedy walk; temp<=0 requests, DFlash-2 selector only; "
                    "off when LLAMA_SPEC_LATTICE_PLAN is on)\n", __func__, (int) g15_select);
        }
        if (is_dspark && is_dflash2) {
            char arch_buf[32] = {};
            const bool arch_dflash =
                llama_model_meta_val_str(model_dft, "general.architecture", arch_buf, sizeof(arch_buf)) >= 0 &&
                std::strcmp(arch_buf, "dflash") == 0;
            if (arch_dflash) {
                LOG_WRN("%s: --spec-type draft-dspark was passed with a DFlash 2 drafter model "
                        "(general.architecture = \"%s\", selector_top_k = %d); "
                        "use --spec-type draft-dflash (or omit --spec-type to auto-enable DFlash 2) instead\n",
                        __func__, arch_buf, selector_top_k);
            }
        }
        char tgt_arch_buf[64] = {};
        const bool has_tgt_arch =
                llama_model_meta_val_str(model_tgt, "general.architecture", tgt_arch_buf, sizeof(tgt_arch_buf)) >= 0;
        is_nemochonk_tgt = has_tgt_arch && llama_arch_graph_family(tgt_arch_buf) == "nemochonk";
        is_qwen4exp_tgt  = has_tgt_arch && llama_arch_graph_family(tgt_arch_buf) == "qwen4exp";
        dflash2_rng.resize(n_seq);
        dflash2_seed.assign(n_seq, -1);
        if (const char * env = getenv("LLAMA_DSPINE_NUCLEUS");
                is_dflash2 && (env ? atoi(env) != 0 : (this->params.dflash2_tune || is_nemochonk_tgt))) {
            dspine_nucleus = true;
        }
        if (const char * env = getenv("LLAMA_SPEC_TREE_DSPINE"); is_dflash2 && env && atoi(env) != 0 && common_spec_tree_paths() > 0) {
            tree_dspine = true;
            tree_margs.resize(n_seq);
            LOG_INF("%s: TREESRC: DSpine lattice candidates (top-k %d) feed the tree verify\n", __func__, selector_top_k);
        }
        if (const char * env = getenv("LLAMA_SPEC_LATTICE_PLAN"); is_dflash2 && (env ? atoi(env) != 0 : this->params.dflash2_tune)) {
            lattice_plan = true;
            lattice_cost = common_lattice_cost::defaults();
            const char * c = getenv("LLAMA_SPEC_VERIFY_COST");
            const char * cost_prior = !this->params.dflash2_cost_prior.empty()
                ? this->params.dflash2_cost_prior.c_str()
                : ((this->params.dflash2_tune && !this->params.dflash2_glimmer_tune)
                        ? "1:6.95,2:7.62,3:8.39,4:9.33,5:11.54,6:11.04,7:13.72,8:13.53"
                        : nullptr);
            const char * cost_str = c ? c : cost_prior;
            if (cost_str && !common_lattice_cost::parse(cost_str, lattice_cost)) {
                throw std::runtime_error("LLAMA_SPEC_VERIFY_COST must be \"rows:ms,rows:ms,...\" with rows increasing");
            }
            if (const char * d = getenv("LLAMA_SPEC_DRAFT_MS")) {
                char * end = nullptr;
                const float v = std::strtof(d, &end);
                if (end == d || *end != '\0' || !(v >= 0.0f) || !std::isfinite(v)) {
                    throw std::runtime_error("LLAMA_SPEC_DRAFT_MS must be a number >= 0");
                }
                lattice_cost.draft_ms = v;
            } else if (this->params.dflash2_draft_ms_prior >= 0.0f) {
                lattice_cost.draft_ms = this->params.dflash2_draft_ms_prior;
            } else if (this->params.dflash2_tune && !this->params.dflash2_glimmer_tune) {
                lattice_cost.draft_ms = 1.08f;
            }
            const char * ema_env = getenv("LLAMA_SPEC_COST_EMA");
            lattice_cost_ema = ema_env ? (atoi(ema_env) != 0) : this->params.cost_ema;
            lattice_cost.ema_enabled = lattice_cost_ema;
            lattice_calib.assign(n_seq, common_lattice_calib{});
            lattice_conf.assign(n_seq, {});
            lattice_n_plan.assign(33, 0);
            std::string pts;
            for (const auto & p : lattice_cost.pts) {
                pts += string_format("%s%d:%.2f", pts.empty() ? "" : ",", p.first, p.second);
            }
            LOG_INF("%s: lattice verify-length planner on (LLAMA_SPEC_LATTICE_PLAN): verify ms by rows %s, draft %.2f ms (ema=%s)\n",
                    __func__, pts.c_str(), lattice_cost.draft_ms, lattice_cost_ema ? "on" : "off");
            if (const char * e = getenv("LLAMA_SPEC_MU_PLAN"); e && atoi(e) != 0 && n_seq >= 2) {
                mu_plan = true;
                if (const char * pe = getenv("LLAMA_SPEC_MU_PLAN_PROBE"); pe && *pe) {
                    mu_probe_every = std::max(0, atoi(pe));
                }
                const size_t n_rows = (size_t) std::max(1, this->params.n_max) + 2; // rows 1..n_max+1
                mu_cost.assign(std::min<size_t>((size_t) n_seq, 16) + 1, mu_cost_tab{ std::vector<float>(n_rows, 0.0f),
                        std::vector<uint32_t>(n_rows, 0), std::vector<uint64_t>(n_rows, 0) });
                mu_n_len.assign((size_t) std::max(1, this->params.n_max) + 1, 0);
                LOG_INF("%s: [MUPLAN] multi-sequence verify-length planner ON (LLAMA_SPEC_MU_PLAN=1): one shared length per "
                        "multi-sequence round, cost learned from uniform passes, probe every %d rounds\n", __func__, mu_probe_every);
            }
        }
        if (is_dflash2 && common_sampler_coupled_gumbel_enabled()) {
            xtree_sfx.assign(n_seq, common_spec_xtree_suffix{});
            LOG_INF("%s: noise-coupled drafting on (LLAMA_SPEC_COUPLED_GUMBEL=1), %s\n", __func__,
                    common_spec_xtree_on() ? "exact tree" : "chain");
        }
        if (is_dflash2 && common_spec_xtree_on()) {
            xtree_on = true;
            xtrees.assign(n_seq, common_spec_xtree{});
            xtree_valid.assign(n_seq, 0);
            xtree_cal.assign(n_seq, common_spec_xtree_calib{});
            xtree_sfx.assign(n_seq, common_spec_xtree_suffix{});
            xtree_sel.assign(n_seq, common_spec_xtree_rate{});
            xtree_sel_mu.assign(n_seq + 1, common_spec_xtree_rate{});
            {
                const char * e = getenv("LLAMA_SPEC_XTREE_SELECT");
                xtree_select = !(e != nullptr && atoi(e) == 0);
            }
            // cost prior: the lattice planner's curve when it is on (else a flat-ish default), extended to 32 rows with
            // the slope of its last segment (never flat: a flat tail would make every extra row look free), then
            // learned online at the tree's own row counts
            xtree_cost = lattice_plan ? lattice_cost : common_lattice_cost::defaults();
            if (const char * c = getenv("LLAMA_SPEC_XTREE_COST")) {
                if (!common_lattice_cost::parse(c, xtree_cost)) {
                    throw std::runtime_error("LLAMA_SPEC_XTREE_COST must be \"rows:ms,rows:ms,...\" with rows increasing");
                }
            }
            auto & pts = xtree_cost.pts;
            if (!pts.empty() && pts.back().first < 32) {
                float slope = 0.0f;
                if (pts.size() >= 2) {
                    const auto & a = pts[pts.size() - 2];
                    const auto & b = pts.back();
                    slope = (b.second - a.second) / (float) std::max(1, b.first - a.first);
                }
                slope = std::max(slope, 0.02f * pts.back().second / (float) std::max(1, pts.back().first));
                const auto last = pts.back();
                for (int32_t r : { 24, 32 }) {
                    if (r > last.first) {
                        pts.emplace_back(r, last.second + slope * (float) (r - last.first));
                    }
                }
            }
            xtree_cost.ema_enabled = true;
            xtree_cost.ema_seeded  = false;
            xtree_cost.ema_count.clear();
            std::string xs;
            for (const auto & p : xtree_cost.pts) {
                xs += string_format("%s%d:%.2f", xs.empty() ? "" : ",", p.first, p.second);
            }
            LOG_INF("%s: XTREE exact tree speculation on: rows %d..%d, verify ms prior %s, draft %.2f ms\n", __func__,
                    common_spec_xtree_get_cfg().min_rows, common_spec_xtree_get_cfg().max_rows, xs.c_str(), xtree_cost.draft_ms);
        }
        char lilicorr_meta[32] = {};
        lilicorr_top_k = llama_model_meta_val_str(model_dft, "lilicorr.candidate_topk", lilicorr_meta, sizeof(lilicorr_meta)) >= 0
                ? std::atoi(lilicorr_meta) : 0;
        is_lilicorr = lilicorr_top_k > 0;
        if (is_lilicorr) {
            // upstream 843e7dcc1 feeds the LiliCorr state rows through common_batch set_embd_state on the draft
            // batch; this tree's DFlash drafter uses a token-only llama_batch, so that half is not ported
            // (the caller logs this and goes on without a drafter)
            throw std::runtime_error(string_format("this drafter file is of the LiLiCorr kind (lilicorr.candidate_topk = %d), which is not supported yet; "
                    "the model runs without a drafter", (int) lilicorr_top_k));
        }
        if (is_lilicorr) {
            lilicorr_rows = (size_t) block_size + 1;
            const size_t lilicorr_slots = (size_t) n_seq * lilicorr_rows;
            lilicorr_embd.resize(lilicorr_slots * (size_t) n_embd_dec);
            lilicorr_pos.assign(lilicorr_slots, -1);
        }
        mask_token_id = llama_vocab_mask(llama_model_get_vocab(model_dft));
        if (is_dflash2) {
            const int32_t n_vocab_tgt = llama_vocab_n_tokens(llama_model_get_vocab(model_tgt));
            if (mask_token_id < 0 || mask_token_id >= n_vocab_tgt) {
                throw std::runtime_error(string_format(
                        "DFlash2 draft model has invalid mask_token_id=%d (target vocab size %d)",
                        (int) mask_token_id, (int) n_vocab_tgt));
            }
        }

        {
            char buf[32] = {};
            has_rnn_context = is_dspark && llama_model_meta_val_str(model_dft, "dflash.dspark.markov_rank", buf, sizeof(buf)) >= 0;
            dspark_rank = has_rnn_context ? atoi(buf) : 0;
        }
        if (has_rnn_context) {
            if (n_embd_tgt != n_embd_dec || target_layer_ids[target_layer_ids_n - 1] != llama_model_n_layer(model_tgt)) {
                throw std::runtime_error("DSpark target feature dimensions do not match");
            }
            if (sample_from_anchor || causal_attn) {
                throw std::runtime_error("Inkling2 DSpark requires a noncausal block with an anchor");
            }
            if ((int32_t) llama_n_ubatch(ctx_dft) < block_size) {
                throw std::runtime_error("Inkling2 DSpark needs a draft ubatch of at least the block size");
            }
            // keep enough anchor context rows for the longest copy-first or hybrid 4-gram verification span
            const int32_t copy_first_cap = std::max(0, std::min(params.copy_first, common_speculative_copy_params::FIRST_MAX));
            const int32_t hybrid_cap     = common_speculative_hybrid_ngram_max(&params);
            lilicorr_rows = (size_t) std::max({ block_size, copy_first_cap, hybrid_cap }) + 1;
            const size_t slots = (size_t) n_seq * lilicorr_rows;
            lilicorr_embd.resize(slots * (size_t) n_embd_dec);
            lilicorr_pos.assign(slots, -1);
            batch_rnn = common_batch(ctx_dft);
            ds_adaptive = this->params.dspark_adaptive;
            if (common_spec_tree_any()) {
                tree_margs.resize(n_seq);
            }
        }
        // INKSPEC2: the mb default raised n_max for the Inkling DSpark drafter; another DSpark drafter (no recurrent
        // context) keeps the depth it had before
        if (is_dspark && !has_rnn_context && this->params.dspark_n_max_prev > 0) {
            this->params.n_max = this->params.dspark_n_max_prev;
        }

        if (is_dspark && this->params.p_min > 0.0f) {
            char buf[16] = {};
            const bool has_conf =
                llama_model_meta_val_str(model_dft, "dflash.has_confidence_head", buf, sizeof(buf)) < 0 ||
                std::strcmp(buf, "true") == 0;
            if (!has_conf) {
                throw std::runtime_error("DSpark draft has no confidence head: please set --spec-draft-p-min 0");
            }
        }

        LOG_INF("%s: adding speculative implementation '%s'\n", __func__, common_speculative_type_to_str(type).c_str());
        LOG_INF("%s: - n_max=%d, n_min=%d, p_min=%.2f\n", __func__, this->params.n_max, this->params.n_min, this->params.p_min);
        LOG_INF("%s: - block_size=%d, mask_token_id=%d, n_extract=%u, sample_from_anchor=%s\n", __func__,
                block_size, mask_token_id, target_layer_ids_n, sample_from_anchor ? "true" : "false");

        // DFlash input is [id_last, <mask> * (block_size-1)]: in-place denoising yields at most
        // block_size-1 draft tokens, anchor-first DSpark yields a full block_size draft tokens
        const int32_t n_draft_max = is_dspark && sample_from_anchor ? block_size : block_size - 1;
        if (this->params.n_max > n_draft_max || this->params.n_min > n_draft_max) {
            LOG_WRN("%s: requested draft size (n_max=%d, n_min=%d) exceeds the trained block size %d -- clamping to %d\n",
                    __func__, this->params.n_max, this->params.n_min, block_size, n_draft_max);
            this->params.n_max = std::min(this->params.n_max, n_draft_max);
            this->params.n_min = std::min(this->params.n_min, n_draft_max);
        }
        this->n_max = this->params.n_max;
        if (is_dflash2 && (this->params.n_max < 1 || this->params.n_max + 1 > block_size)) {
            // [DSPINE-V07] the lattice graph needs a block of 2..block_size rows; refuse here rather than abort mid-request
            throw std::runtime_error(string_format("lattice drafter: draft n_max %d must be in 1..%d (block size %d)",
                    this->params.n_max, block_size - 1, block_size));
        }
        if (const char * env = getenv("LLAMA_DSPINE_ADAPT"); is_dflash2 && env && *env && strcmp(env, "0") != 0) {
            float a = 0.125f;
            int lo = 0;
            float up = 0.0f, down = 0.0f;
            int used3 = -1, used4 = -1;
            const int n = sscanf(env, "%d:%f:%f%n:%f%n", &lo, &up, &down, &used3, &a, &used4);
            const size_t len = strlen(env);
            const bool whole = (n == 3 && used3 == (int) len) || (n == 4 && used4 == (int) len);
            if (!whole || lo < std::max(1, this->params.n_min) || lo >= this->params.n_max || !(down < up) ||
                    !(a > 0.0f && a <= 1.0f)) {
                throw std::runtime_error("LLAMA_DSPINE_ADAPT must be \"lo:up:down[:alpha]\" with max(1, --spec-draft-n-min) <= lo < "
                        "--spec-draft-n-max (after the block-size clamp), down < up, 0 < alpha <= 1");
            }
            aw_on = true; aw_lo = lo; aw_up = up; aw_down = down; aw_alpha = a;
            aw_width.assign(n_seq, lo);
            aw_drafted.assign(n_seq, 0);
            aw_ema.assign(n_seq, 0.0f);
            LOG_INF("%s: DSpine adaptive width on (LLAMA_DSPINE_ADAPT): %d or %d tokens, widen at EMA >= %.2f tok/round, "
                    "narrow below %.2f, alpha %.3f\n", __func__, lo, this->params.n_max, up, down, a);
            if (llama_gdn_replay_enabled(ctx_tgt)) {
                const char * rshort = getenv("LLAMA_GDN_REPLAY_SHORT");
                if (rshort == nullptr || std::strcmp(rshort, "1") != 0) {
                    LOG_WRN("%s: LLAMA_DSPINE_ADAPT with lo=%d < n_max=%d and --gdn-replay: set LLAMA_GDN_REPLAY_SHORT=1 to keep static GDN verify graphs on short-tier rounds\n",
                            __func__, lo, this->params.n_max);
                }
            }
        }

        // [DSPINE-ADAPT-B] second implementation of the DSpine adaptive width (neonspine-e14 9e2bb5727), next to [DSPINE4] aw_*;
        // LLAMA_DSPINE_ADAPT_B=1 (default off), ignored while LLAMA_DSPINE_ADAPT (aw_on) is set
        if (const char * env = getenv("LLAMA_DSPINE_ADAPT_B"); is_dflash2 && !has_rnn_context && !aw_on && env && atoi(env) != 0) {
            dspine_adapt = true;
            dspine_adapt_cfg.hi = this->params.n_max;
            if (const char * e = getenv("LLAMA_DSPINE_ADAPT_B_HI"); e && *e) {
                dspine_adapt_cfg.hi = std::max<int32_t>(1, std::min<int32_t>(atoi(e), this->params.n_max));
            }
            const int32_t lo_floor = std::max<int32_t>(1, std::min(this->params.n_min, dspine_adapt_cfg.hi));
            dspine_adapt_cfg.lo = std::min<int32_t>(7, dspine_adapt_cfg.hi);
            if (const char * e = getenv("LLAMA_DSPINE_ADAPT_B_LO"); e && *e) {
                dspine_adapt_cfg.lo = atoi(e);
            }
            dspine_adapt_cfg.lo = std::max(lo_floor, std::min(dspine_adapt_cfg.lo, dspine_adapt_cfg.hi));
            if (const char * e = getenv("LLAMA_DSPINE_ADAPT_B_UP"); e && *e) {
                const float v = (float) atof(e);
                if (std::isfinite(v) && v >= 0.0f) {
                    dspine_adapt_cfg.up = v;
                }
            }
            if (const char * e = getenv("LLAMA_DSPINE_ADAPT_B_DN"); e && *e) {
                const float v = (float) atof(e);
                if (std::isfinite(v) && v >= 0.0f) {
                    dspine_adapt_cfg.dn = v;
                }
            }
            dspine_adapt_cfg.dn = std::min(dspine_adapt_cfg.dn, dspine_adapt_cfg.up);
            if (const char * e = getenv("LLAMA_DSPINE_ADAPT_B_ALPHA"); e && *e) {
                const float v = (float) atof(e);
                if (std::isfinite(v) && v > 0.0f && v <= 1.0f) {
                    dspine_adapt_cfg.alpha = v;
                }
            }
            if (const char * e = getenv("LLAMA_DSPINE_ADAPT_B_START_HI"); e && atoi(e) != 0) {
                dspine_adapt_cfg.start_hi = true;
            }
            dspine_adapt_ctrl.assign(n_seq, common_dspine_adapt{});
            for (auto & c : dspine_adapt_ctrl) {
                c.reset(dspine_adapt_cfg);
            }
            dspine_adapt_last.assign(n_seq, 0);
            dspine_adapt_rounds.assign((size_t) this->params.n_max + 1, 0);
            LOG_INF("%s: DSpine adaptive width B on (LLAMA_DSPINE_ADAPT_B): lo=%d hi=%d up=%.2f dn=%.2f alpha=%.3f start=%s\n",
                    __func__, dspine_adapt_cfg.lo, dspine_adapt_cfg.hi, dspine_adapt_cfg.up, dspine_adapt_cfg.dn,
                    dspine_adapt_cfg.alpha, dspine_adapt_cfg.start_hi ? "hi" : "lo");
            if (dspine_adapt_cfg.lo >= dspine_adapt_cfg.hi) {
                LOG_WRN("%s: LLAMA_DSPINE_ADAPT_B is a no-op with lo=%d >= hi=%d (n_max=%d); pass --spec-draft-n-max 15 or set LLAMA_DSPINE_ADAPT_B_LO < hi\n",
                        __func__, dspine_adapt_cfg.lo, dspine_adapt_cfg.hi, this->params.n_max);
            }
        }

        if (has_rnn_context) {
            if (ds_adaptive) {
                // LLAMA_DSPARK_ADAPT=1 can force the adaptive depth without the parse-time defaults: keep the floor in range
                this->params.n_min_adaptive = std::max(1, std::min(this->params.n_min_adaptive, this->params.n_max));
            }
            ds_ctrl.assign(n_seq, common_speculative_adaptive());
            for (auto & c : ds_ctrl) {
                c.reset(this->params.n_max, this->params.n_min_adaptive);
            }
            ds_cap.assign(n_seq, 0);
            ds_last.assign(n_seq, 0);
            if (this->params.dspark_inkdepth_legacy > 0 && common_inkdepth::cfg().on && !ds_adaptive) {
                idp_legacy = std::min(this->params.dspark_inkdepth_legacy, this->params.n_max);
                idp = std::make_unique<common_inkdepth>();
                idp->legacy = idp_legacy;
                LOG_INF("%s: INKDEPTH per-round DSpark depth on: walk <= %d, fixed %d when several seqs draft (LLAMA_INKDEPTH=0 = off)\n",
                        __func__, this->params.n_max, idp_legacy);
                if (common_inkdepth::env_i("LLAMA_INKDEPTH_MU", 0) != 0) {
                    idp_mu.resize(n_seq);
                    for (uint32_t s = 0; s < n_seq; ++s) {
                        idp_mu[s] = std::make_unique<common_inkdepth>();
                        idp_mu[s]->legacy = idp_legacy;
                        if (s > 0 && idp_mu[s]->ftrace) {
                            fclose(idp_mu[s]->ftrace); // LLAMA_INKDEPTH_TRACE: seq 0's rounds only (one writer per file)
                            idp_mu[s]->ftrace = nullptr;
                        }
                    }
                    idp_mu_walk.assign(n_seq, 0);
                    idp_mu_rows.assign(n_seq, 0);
                    idp_mu_eq     = common_inkdepth::env_i("LLAMA_INKDEPTH_MU_EQ", 0) != 0;
                    idp_mu_rowcap = std::max(1, common_inkdepth::env_i("LLAMA_INKDEPTH_MU_ROWS", 32));
                    LOG_INF("%s: [INKDEPTH-MU] on: one depth controller per sequence (%u), walk <= %d, total verify rows <= %d, %s\n",
                            __func__, n_seq, this->params.n_max, idp_mu_rowcap, idp_mu_eq ? "equal kept depth per round (EQ)" : "own kept depth per user");
                }
            }
            // INKDEPTH_MU_B (LLAMA_INKDEPTH_MU_B=1): second implementation of MU4X lever b; never together with idp_mu
            if (this->params.dspark_inkdepth_legacy > 0 && common_inkdepth_mu::cfg().on && !ds_adaptive && idp_mu.empty()) {
                idp_legacy = std::min(this->params.dspark_inkdepth_legacy, this->params.n_max);
                const int w = std::min(common_inkdepth_mu::walk_for(idp_legacy), this->params.n_max);
                idmu = std::make_unique<common_inkdepth_mu>((int) n_seq, idp_legacy, w);
                idmu_q.assign(n_seq, {});
                LOG_INF("%s: INKDEPTH_MU_B per-seq DSpark depth on: walk %d when >= 2 seqs draft, kept rows %d per drafting seq, vmin %.3f, "
                        "fixed %d for one seq without INKDEPTH (LLAMA_INKDEPTH_MU_B=0 = off)\n", __func__, w,
                        common_inkdepth_mu::cfg().rows > 0 ? common_inkdepth_mu::cfg().rows : idp_legacy,
                        common_inkdepth_mu::cfg().vmin, idp_legacy);
            }
            LOG_INF("%s: DSpark draft depth %s %d..%d (LLAMA_DSPARK_MB_DEPTH=N, LLAMA_DSPARK_ADAPT=1)\n", __func__, ds_adaptive ? "adaptive" : "fixed",
                    ds_adaptive ? this->params.n_min_adaptive : this->params.n_max, this->params.n_max);
            // MU-ROWPLAN: when exactly 2 Inkling DSpark streams draft simultaneously at default fixed depth 4,
            // cap draft depth to 3 so verify runs T = 2 * (3 + 1) = 8 rows in one NVFP4MT launch instead of a
            // 2-launch MTSPLIT at T = 10 (+11.2% 6-seed gated at 2u x 100K, 1u +0.41% not-slower).
            // Counts active drafting streams per round (not static -np); LLAMA_MU_ROWPLAN=0 disables.
            const char * rp_env = getenv("LLAMA_MU_ROWPLAN");
            const bool rp_on = rp_env == nullptr ||
                (strcmp(rp_env, "0") != 0 && strcmp(rp_env, "off") != 0 && strcmp(rp_env, "false") != 0);
            const bool explicit_mb_depth = getenv("LLAMA_DSPARK_MB_DEPTH") != nullptr;
            if (rp_on && !ds_adaptive && !idp && idp_mu.empty() && !idmu &&
                    this->params.dspark_n_max_prev > 0 && !explicit_mb_depth &&
                    this->params.n_max == 4 && n_seq >= 2) {
                mu2_rowplan = true;
                LOG_INF("%s: MU-ROWPLAN 2-user verify cap on: depth 4 -> 3 when 2 Inkling DSpark streams draft together "
                        "(T = 8 verify rows; LLAMA_MU_ROWPLAN=0 disables)\n", __func__);
            }
        }

        batch        = llama_batch_init(llama_n_batch(ctx_dft), 0,          n_seq);
        batch_inject = llama_batch_init(llama_n_ubatch(ctx_dft), n_embd_enc, n_seq);

        // embd batches on an M-RoPE draft need 4 position rows per token
        is_mrope = llama_model_rope_type(model_dft) == LLAMA_ROPE_TYPE_MROPE;
        {
            const auto rt_tgt = llama_model_rope_type(llama_get_model(this->params.ctx_tgt));
            skip_media_rows = common_visspec_draft_enabled() && (rt_tgt == LLAMA_ROPE_TYPE_MROPE || rt_tgt == LLAMA_ROPE_TYPE_IMROPE);
        }
        if (is_mrope) {
            free(batch.pos);
            batch.pos = (llama_pos *) malloc(sizeof(llama_pos) * 4 * llama_n_batch(ctx_dft));
            free(batch_inject.pos);
            batch_inject.pos = (llama_pos *) malloc(sizeof(llama_pos) * 4 * llama_n_batch(ctx_dft));
        }

        smpls.resize(n_seq);
        for (auto & s : smpls) {
            common_params_sampling sparams;
            sparams.no_perf  = false;
            sparams.top_k    = 10;
            sparams.samplers = { COMMON_SAMPLER_TYPE_TOP_K };
            s.reset(common_sampler_init(model_dft, sparams));
        }

        // Enable extraction of target model layer outputs for DFlash encoder; an id
        // equal to the target's layer count means the pre-final-norm hidden state,
        // which is captured through the unmasked nextn path instead
        n_layer_tgt = llama_model_n_layer(model_tgt);
        // (upstream's backend-sampling offload for the DFlash drafter is not in this tree; CPU sampler path)

        // offload draft sampling to the backend
        backend_chains.assign(n_seq, nullptr);
        if (this->params.backend_sampling && !is_dflash2 && !is_lilicorr && !has_rnn_context) {
            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                llama_sampler * chain = llama_sampler_chain_init(llama_sampler_chain_default_params());
                llama_sampler_chain_add(chain, llama_sampler_init_top_k(10));

                if (!llama_set_sampler(ctx_dft, seq_id, chain)) {
                    SPC_WRN("backend offload failed for seq_id=%d; using CPU sampler\n", (int) seq_id);
                    llama_sampler_free(chain);
                    chain = nullptr;
                }
                backend_chains[seq_id] = chain;
            }
        }

        // turn on extraction of the target layers' input embeddings
        // (Inkling2 DSpark: id n_layer_tgt is the final normed state, layer input index n_layer of the target graph;
        //  NemoChonk DFlash2: layer_inp[il] is the pre-attention normed stream read and layer_inp[n_layer] is
        //  the final normed readout, keeping all taps on layer_inp so device-side injection stays active)
        char tap_mode_buf[64] = {};
        const bool has_tap_mode =
                llama_model_meta_val_str(model_dft, "dflash.tap_mode", tap_mode_buf, sizeof(tap_mode_buf)) >= 0;
        const bool tap_block_readout = has_tap_mode && std::strcmp(tap_mode_buf, "block_readout") == 0;
        bool tap_hc_mean = has_tap_mode && std::strcmp(tap_mode_buf, "hc_mean") == 0;
        if (const char * env_tap = std::getenv("LLAMA_DFLASH_TAP_MODE"); env_tap != nullptr && env_tap[0] != '\0') {
            if (std::strcmp(env_tap, "hc_mean") == 0 || std::strcmp(env_tap, "1") == 0) {
                tap_hc_mean = true;
            } else if (std::strcmp(env_tap, "default") == 0 || std::strcmp(env_tap, "0") == 0) {
                tap_hc_mean = false;
            }
        }
        const bool apply_hc_mean = is_qwen4exp_tgt && tap_hc_mean;
        llama_set_embeddings_layer_inp_hc_mean(ctx_tgt, apply_hc_mean);
        if (apply_hc_mean) {
            LOG_INF("%s: DFlash target tap mode = hc_mean\n", __func__);
        } else if (tap_hc_mean) {
            LOG_WRN("%s: DFlash tap_mode = hc_mean ignored on non-qwen4exp target architecture '%s'\n",
                    __func__, has_tgt_arch ? tgt_arch_buf : "unknown");
        }
        use_layer_inp_final = has_rnn_context ||
                apply_hc_mean ||
                (is_nemochonk_tgt && (is_dflash2 || tap_block_readout));

        bool all_layer_inp_ascending = target_layer_ids_n > 0;
        for (uint32_t k = 0; k < target_layer_ids_n; ++k) {
            if (k > 0 && target_layer_ids[k] <= target_layer_ids[k - 1]) {
                all_layer_inp_ascending = false;
            }
            if (target_layer_ids[k] == n_layer_tgt && !use_layer_inp_final) {
                llama_set_embeddings_nextn(ctx_tgt, true, /*masked*/ false);
                all_layer_inp_ascending = false;
            } else {
                llama_set_embeddings_layer_inp(ctx_tgt, (uint32_t) target_layer_ids[k], true);
            }
        }

        // [T5-IDLE] H1: keep target layer features on device (eliminates 4x46KB D2H + 4 syncs + CPU memcpy + 4x184KB H2D per round)
        // Kill switch: LLAMA_DSPARK_DEV_INJECT=0
        static const bool dev_inject_env = [] {
            const char * e = std::getenv("LLAMA_DSPARK_DEV_INJECT");
            return e == nullptr || std::atoi(e) != 0;
        }();
        if (dev_inject_env && all_layer_inp_ascending) {
            llama_set_embeddings_layer_inp_dev(ctx_tgt, true);
            use_dev_inject = llama_supports_embd_row(ctx_dft);
            if (use_dev_inject) {
                batch_inject_dev = common_batch(ctx_dft);
                LOG_INF("%s: device-side target feature injection enabled (LLAMA_DSPARK_DEV_INJECT=0 to disable)\n", __func__);
            } else {
                llama_set_embeddings_layer_inp_dev(ctx_tgt, false);
            }
        }
        if (const int32_t pipe_mode = llama_context_dspine_pipe_mode(ctx_dft); is_dflash2 && !has_rnn_context && pipe_mode > 0) {
            LOG_INF("%s: DSpine pipeline enabled (LLAMA_DSPINE_PIPE=%d): dev_inject=%d (%d rows)\n",
                    __func__, pipe_mode, (int) use_dev_inject, llama_layer_inp_dev_rows(ctx_tgt));
        }

        // [T5-IDLE] H2: defer p35 context-feature readback/sync until draft()/get_state() so p35 overlaps CPU post_decode()
        // Kill switch: LLAMA_DSPARK_ASYNC_PROCESS=0
        static const bool async_process_env = [] {
            const char * e = std::getenv("LLAMA_DSPARK_ASYNC_PROCESS");
            return e == nullptr || std::atoi(e) != 0;
        }();
        async_rnn_process = async_process_env && (is_lilicorr || has_rnn_context);
        if (async_rnn_process) {
            LOG_INF("%s: async DSpark process() overlap enabled (LLAMA_DSPARK_ASYNC_PROCESS=0 to disable)\n", __func__);
        }

        // DFlash2 reads its selector lattice from h_nextn and never consumes raw logits.
        // Inkling2 DSpark reads every injected row's context feature back from h_nextn.
        llama_set_embeddings_nextn(ctx_dft, true, /*masked*/ !is_dflash2 && !is_lilicorr && !has_rnn_context);

        static const bool dev_frnn_env = [] {
            const char * e = std::getenv("LLAMA_DSPARK_FRNN_DEV");
            return e != nullptr && std::atoi(e) != 0;
        }();
        if (dev_frnn_env && has_rnn_context) {
            if (llama_set_embeddings_nextn_dev(ctx_dft, true) && llama_set_ctx_state_src(ctx_dft, ctx_dft)) {
                use_dev_frnn = true;
                LOG_INF("%s: device-resident DSpark f_rnn handoff enabled (LLAMA_DSPARK_FRNN_DEV=1)\n", __func__);
            } else {
                llama_set_embeddings_nextn_dev(ctx_dft, false);
            }
        }

        // generic DFlash drafts with non-causal block attention; Laguna drafters are
        // trained with a causal noise block and older GGUFs carry no dflash.attention.causal
        {
            bool causal = causal_attn;
            char buf[32] = {};
            // the decoder_arch fallback applies only to the plain DFlash decoder; lattice drafters take
            // dflash.attention.causal as written (DFlash2: absent = non-causal, DSpine: true)
            if (!causal && !is_dflash2 && llama_model_meta_val_str(model_dft, "dflash.decoder_arch", buf, sizeof(buf)) >= 0) {
                causal = strcmp(buf, "laguna") == 0;
            }
            causal_attn = causal;
            llama_set_causal_attn(ctx_dft, causal);
            LOG_INF("%s: - block attention causal=%d%s\n", __func__, causal ? 1 : 0,
                    is_dflash2 && causal ? " (causal lattice drafter, e.g. DSpine)" : "");
        }
    }

    ~common_speculative_impl_draft_dflash() override {
        flush_pending_rnn();
        if (n_prestage_armed > 0) {
            prestage_log_counts();
        }
        if (aw_on) {
            LOG_INF("DSpine adaptive width: rounds at %d / %d tokens: %llu / %llu, %llu switches\n", aw_lo, params.n_max,
                    (unsigned long long) aw_rounds[0], (unsigned long long) aw_rounds[1], (unsigned long long) aw_switch);
        }
        if (lattice_plan) {
            std::string hist;
            for (size_t n = 0; n < lattice_n_plan.size(); ++n) {
                if (lattice_n_plan[n] > 0) {
                    hist += string_format(" %zu:%llu", n, (unsigned long long) lattice_n_plan[n]);
                }
            }
            LOG_INF("lattice planner: drafts by planned length (len:count):%s\n", hist.c_str());
            if (lattice_cost_ema && lattice_cost.ema_seeded) {
                std::string curve;
                for (size_t i = 0; i < lattice_cost.pts.size(); ++i) {
                    if (i < lattice_cost.ema_count.size() && lattice_cost.ema_count[i] > 0) {
                        curve += string_format(" %d:%.2f(%u)", lattice_cost.pts[i].first, lattice_cost.pts[i].second, lattice_cost.ema_count[i]);
                    }
                }
                LOG_INF("lattice cost EMA: draft %.2f ms (%u obs), observed verify ms (rows:ms(n)):%s\n",
                        lattice_cost.draft_ms, lattice_cost.draft_ema_count, curve.c_str());
            }
            if (mu_plan) {
                std::string hist, tabs;
                for (size_t n = 0; n < mu_n_len.size(); ++n) {
                    if (mu_n_len[n] > 0) {
                        hist += string_format(" %zu:%llu", n, (unsigned long long) mu_n_len[n]);
                    }
                }
                for (size_t ns = 2; ns < mu_cost.size(); ++ns) {
                    std::string row;
                    for (size_t r = 1; r < mu_cost[ns].ms.size(); ++r) {
                        if (mu_cost[ns].n[r] > 0) {
                            row += string_format(" %zu:%.2f(%u)", r, mu_cost[ns].ms[r], mu_cost[ns].n[r]);
                        }
                    }
                    if (!row.empty()) {
                        tabs += string_format(" [n=%zu%s]", ns, row.c_str());
                    }
                }
                LOG_INF("[MUPLAN] multi-sequence rounds %llu (probes %llu, uniform-pass observations %llu), shared length (L:count):%s; "
                        "draft %.2f ms; verify ms by rows per seq:%s\n", (unsigned long long) mu_rounds, (unsigned long long) mu_probes,
                        (unsigned long long) mu_obs, hist.c_str(), mu_draft_ms, tabs.c_str());
            }
        }
        if (dspine_adapt) {
            std::string hist;
            for (size_t n = 0; n < dspine_adapt_rounds.size(); ++n) {
                if (dspine_adapt_rounds[n] > 0) {
                    hist += string_format(" %zu:%llu", n, (unsigned long long) dspine_adapt_rounds[n]);
                }
            }
            int64_t total_sw = 0;
            for (const auto & c : dspine_adapt_ctrl) {
                total_sw += c.n_switches;
            }
            LOG_INF("DSpine adaptive width B: drafts by width (w:count):%s, switches=%lld\n", hist.c_str(), (long long) total_sw);
        }
        auto * ctx_dft = this->params.ctx_dft;
        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) backend_chains.size(); ++seq_id) {
            if (backend_chains[seq_id] == nullptr) {
                continue;
            }
            if (ctx_dft) {
                llama_set_sampler(ctx_dft, seq_id, nullptr);
            }
            llama_sampler_free(backend_chains[seq_id]);
        }
        backend_chains.clear();

        llama_batch_free(batch);
        llama_batch_free(batch_inject);
    }

    // VERIFY-PRESTAGE: the hook did not fire for the pending draft (no verify batch followed): disarm it and let the
    // draft graph finish, as the readback in draft() would have
    void prestage_drop() const {
        if (!prestage.active) {
            return;
        }
        prestage.active = false;
        n_prestage_dropped++;
        if (this->params.ctx_tgt) {
            llama_set_verify_prestage(this->params.ctx_tgt, nullptr, nullptr);
        }
        if (this->params.ctx_dft) {
            llama_synchronize(this->params.ctx_dft);
        }
    }

    static bool prestage_cb(void * user, llama_seq_id seq_id, llama_pos pos0, int32_t n_tokens, llama_token * tokens) {
        return static_cast<common_speculative_impl_draft_dflash *>(user)->prestage_resolve(seq_id, pos0, n_tokens, tokens);
    }

    // runs inside the target's verify decode: tokens = the verify ubatch's ids (row 0 = the committed token)
    bool prestage_resolve(llama_seq_id seq_id, llama_pos pos0, int32_t n_tokens, llama_token * tokens) {
        auto & ps = prestage;
        if (!ps.active) {
            return false;
        }
        ps.active = false;
        // waits for the draft graph (the drafter is idle again whatever is decided below)
        const float * h = llama_get_embeddings_nextn(this->params.ctx_dft);
        const int32_t k = ps.result ? (int32_t) ps.result->size() : 0;
        bool match = h != nullptr && seq_id == ps.seq && pos0 == ps.pos0 && k >= 1 && k <= ps.k0 && n_tokens == k + 1 &&
                tokens[0] == ps.id_last && (ps.sk == 0 || (ps.result_q && (int32_t) ps.result_q->size() == k));
        for (int32_t i = 1; match && i <= k; ++i) {
            match = tokens[i] == ps.id_last && (*ps.result)[i - 1] == ps.id_last;
        }
        if (!match) {
            n_prestage_mismatch++;
            return false; // the caller changed the draft: its rows stay placeholders
        }
        const int32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(llama_get_model(this->params.ctx_tgt)));
        int32_t n_set = 0;
        for (int32_t i = 1; i <= k; ++i) {
            // row = [state(rank), id, K candidate ids, K candidate logits] (sampled) or [state(rank), id] (argmax)
            const float * row = h + (size_t) (ps.beg + i) * n_embd_dec + dspark_rank;
            if (!(row[0] >= 0.0f && row[0] < (float) n_vocab)) {
                break;
            }
            const llama_token id = (llama_token) row[0];
            if (ps.sk > 0) {
                // the same q as the readback in draft()
                float lmax = row[1 + ps.sk];
                for (int j = 1; j < ps.sk; ++j) {
                    lmax = std::max(lmax, row[1 + ps.sk + j]);
                }
                std::vector<llama_token_data> q;
                q.reserve(ps.sk);
                double z = 0.0;
                bool found = false;
                for (int j = 0; j < ps.sk; ++j) {
                    const float l = row[1 + ps.sk + j];
                    const float e = std::exp((l - lmax)/ps.st);
                    q.push_back({ (llama_token) row[1 + j], l, e });
                    z += e;
                    found = found || (llama_token) row[1 + j] == id;
                }
                if (!found) {
                    LOG_WRN("%s: sampled DSpark slot %d: drawn id not among the candidates, keeping the placeholders from here\n", __func__, i);
                    break;
                }
                for (auto & c : q) {
                    c.p = (float) (c.p/z);
                }
                (*ps.result_q)[i - 1] = std::move(q);
            }
            (*ps.result)[i - 1] = id;
            tokens[i] = id;
            n_set = i;
        }
        if (n_set < k) {
            n_prestage_partial++;
        }
        if (n_set == 0) {
            return false;
        }
        ps.patched_seq = ps.seq;
        ps.patched_n   = k;
        if (n_set == k) {
            n_prestage_patched++;
        }
        return true;
    }

    int32_t prestage_take(llama_seq_id seq_id) override {
        if (prestage.patched_n <= 0 || prestage.patched_seq != seq_id) {
            return 0;
        }
        const int32_t n = prestage.patched_n;
        prestage.patched_n   = 0;
        prestage.patched_seq = -1;
        return n;
    }

    void flush_pending_rnn() const {
        prestage_drop();
        if (!pending_rnn_valid) {
            return;
        }
        pending_rnn_valid = false;
        auto * ctx_dft = this->params.ctx_dft;
        if (ctx_dft && !pending_rnn_pos.empty()) {
            const int32_t n_chunk = (int32_t) pending_rnn_pos.size();
            // [INJECT-MU] a decode that held several sequences: rows are grouped per sequence (pending_rnn_seqs), each group
            // keeps its own window below its last position; one sequence: every row is pending_rnn_seq's
            const bool multi = pending_rnn_seqs.size() == pending_rnn_pos.size();
            const auto row_seq = [&](int32_t i) { return multi ? pending_rnn_seqs[i] : pending_rnn_seq; };
            std::vector<llama_pos> row_min((size_t) n_chunk, 0);
            for (int32_t g0 = 0, g1 = n_chunk; g0 < n_chunk; g0 = g1, g1 = n_chunk) {
                if (multi) {
                    for (g1 = g0 + 1; g1 < n_chunk && pending_rnn_seqs[g1] == pending_rnn_seqs[g0]; ++g1) {}
                }
                const llama_pos m = std::max<llama_pos>(0, pending_rnn_pos[g1 - 1] - (llama_pos) (lilicorr_rows - 1));
                for (int32_t i = g0; i < g1; ++i) {
                    row_min[i] = m;
                }
            }
            if (use_dev_frnn) {
                int32_t row0 = n_chunk;
                for (int32_t i = 0; i < n_chunk; ++i) {
                    if (pending_rnn_pos[i] >= row_min[i]) {
                        row0 = i;
                        break;
                    }
                }
                const int32_t n_keep = n_chunk - row0;
                if (n_keep > 0) {
                    std::vector<float> tmp((size_t) n_keep * n_embd_dec);
                    if (llama_get_embeddings_nextn_rows(ctx_dft, row0, n_keep, tmp.data())) {
                        for (int32_t j = 0; j < n_keep; ++j) {
                            const llama_pos pos = pending_rnn_pos[row0 + j];
                            if (pos < row_min[row0 + j]) {
                                continue;
                            }
                            const size_t slot = (size_t) row_seq(row0 + j) * lilicorr_rows + (size_t) pos % lilicorr_rows;
                            std::memcpy(lilicorr_embd.data() + slot * (size_t) n_embd_dec,
                                    tmp.data() + (size_t) j * n_embd_dec, (size_t) n_embd_dec * sizeof(float));
                            lilicorr_pos[slot] = pos;
                        }
                    }
                }
            } else {
                const float * projected = llama_get_embeddings_nextn(ctx_dft);
                if (projected) {
                    for (int32_t i = 0; i < n_chunk; ++i) {
                        const llama_pos pos = pending_rnn_pos[i];
                        if (pos < row_min[i]) {
                            continue;
                        }
                        const size_t slot = (size_t) row_seq(i) * lilicorr_rows + (size_t) pos % lilicorr_rows;
                        std::memcpy(lilicorr_embd.data() + slot * (size_t) n_embd_dec,
                                projected + (size_t) i * n_embd_dec, (size_t) n_embd_dec * sizeof(float));
                        lilicorr_pos[slot] = pos;
                    }
                }
            }
        }
        pending_rnn_pos.clear();
        pending_rnn_seqs.clear();
    }

    void begin(llama_seq_id seq_id, const llama_tokens & prompt) override {
        flush_pending_rnn();
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
            return;
        }

        // reseed per request rather than per round, or two identical requests differ
        dflash2_seed[seq_id] = -1;
        if (idp) {
            idp->cancel(); // the gap before a new request is not a round
            idp_seq = -1;
        }
        if (!idp_mu.empty()) {
            idp_mu[seq_id]->cancel();
            idp_mu_walk[seq_id] = 0;
            idp_mu_rows[seq_id] = 0;
        }
        if (idmu) {
            idmu->reset_seq(seq_id); // a new request: this slot's own accept history starts over (the pooled rate stays)
        }
        // INKSPEC2: a new request restarts the adaptive depth at its floor (as the MTP controller, #196)
        if (ds_adaptive && seq_id < (llama_seq_id) ds_ctrl.size()) {
            ds_ctrl[seq_id].reset(params.n_max, params.n_min_adaptive);
            ds_last[seq_id] = 0;
        }
        if (aw_on) {
            // per request, like the seed: a request starts narrow
            aw_width[seq_id]   = aw_lo;
            aw_drafted[seq_id] = 0;
            aw_ema[seq_id]     = 0.0f;
        }
        if (lattice_plan) {
            // per request, like the seed, so two identical requests plan identically
            lattice_calib[seq_id].reset();
            lattice_conf[seq_id].clear();
        }
        if (dspine_adapt) {
            dspine_adapt_ctrl[seq_id].reset(dspine_adapt_cfg);
            dspine_adapt_last[seq_id] = 0;
        }

        const int32_t N = (int32_t) prompt.size();
        if (N <= 0) {
            return;
        }

        const llama_pos pos_max = llama_memory_seq_pos_max(llama_get_memory(params.ctx_dft), seq_id);
        // VISSPEC-DRAFT: with images kept out of the draft cache the token count is not the position count (an image
        // has more rows than positions), so the complete draft cache ends at the target's last position, below N - 1
        llama_pos pos_need = N - 1;
        if (skip_media_rows) {
            const llama_pos pos_max_tgt = llama_memory_seq_pos_max(llama_get_memory(params.ctx_tgt), seq_id);
            if (pos_max_tgt >= 0) {
                pos_need = std::min(pos_need, pos_max_tgt);
            }
        }
        if (pos_max < pos_need) {
            LOG_WRN("%s: ctx_dft pos_max=%d < N-1=%d - process() did not run on every prefill ubatch. "
                    "Drafts may degrade.\n",
                    __func__, (int) pos_max, (int) pos_need);
        }
    }

    // process() skips an embedding batch
    bool needs_embd_rows() const override { return false; }

    bool process(const llama_batch & batch_in) override {
        if (!use_dev_frnn) {
            flush_pending_rnn(); // default path: flush before the empty-batch return, as before LLAMA_DSPARK_FRNN_DEV
        }
        if (batch_in.n_tokens <= 0) {
            return true;
        }
        if (use_dev_frnn) {
            // If overwriting the same single sequence, old dev rows are superseded; otherwise preserve them to host first
            bool same_single_seq = pending_rnn_valid && pending_rnn_seqs.empty() && batch_in.n_seq_id && batch_in.seq_id;
            for (int32_t k = 0; same_single_seq && k < batch_in.n_tokens; ++k) {
                if (batch_in.n_seq_id[k] != 1 || batch_in.seq_id[k][0] != pending_rnn_seq) {
                    same_single_seq = false;
                }
            }
            if (same_single_seq) {
                pending_rnn_valid = false;
                pending_rnn_pos.clear();
            } else {
                flush_pending_rnn();
            }
        }

        // Target prefill may contain token IDs or multimodal embeddings (image chunks).
        // Image chunks are not mirrored into the draft: their target-layer features are
        // vision states the draft was never trained on, and their M-RoPE positions collapse
        // onto one temporal position, so injecting them poisons every draft after the
        // image (acceptance fell from ~0.5 to ~0.03 for the rest of the conversation).
        // Skipping them leaves a gap in the draft's cache between the text before and after
        // the image; the draft keeps the target's positions, and the text tokens after the
        // image carry the image's influence in their injected features. The gap is fine for
        // the default sliding-window draft cache: every batch it does see has consecutive
        // positions, which is all find_slot requires (the crash was the image batch itself,
        // whose tokens all carry one temporal position). No server-side change is involved.
        // TODO: revisit after https://github.com/ggml-org/llama.cpp/pull/24669 is merged
        // fork (INKVIS): a target without M-RoPE (Inkling 2) gives the image rows ordinary consecutive positions, and
        // its draft cache (full-attention layer, SJ-KVaRN) only accepts Y = X + 1: skipping them made the first text
        // batch after an image fail find_slot and every image request return 500. Mirror the image rows there, with
        // their target features, so the draft cache stays contiguous.
        const bool has_tokens     = batch_in.token != nullptr;
        const bool has_embeddings = batch_in.embd  != nullptr;
        if ((!has_tokens && !has_embeddings) || (has_embeddings && is_mrope)) {
            return true;
        }
        // VISSPEC-DRAFT (LLAMA_VISSPEC_DRAFT, default on): on an M-RoPE target no image row is mirrored, also not
        // a one-row image batch (the pinned-position test below needs two rows to see an image)
        if (has_embeddings && skip_media_rows) {
            return true;
        }

        const int32_t n_tokens = batch_in.n_tokens;

        // per-seq inclusive batch range (assumes each seq's tokens are contiguous in the batch)
        std::vector<int32_t> i_batch_beg(n_seq, -1);
        std::vector<int32_t> i_batch_end(n_seq, -1);
        for (int32_t k = 0; k < n_tokens; ++k) {
            GGML_ASSERT(batch_in.n_seq_id[k] == 1);
            const llama_seq_id seq_id = batch_in.seq_id[k][0];
            if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
                continue;
            }
            i_batch_end[seq_id] = k;
            if (i_batch_beg[seq_id] < 0) {
                i_batch_beg[seq_id] = k;
            }
        }

        auto * ctx_tgt = this->params.ctx_tgt;
        auto * ctx_dft = this->params.ctx_dft;

        const int32_t n_ubatch = (int32_t) llama_n_ubatch(ctx_dft);
        const bool dev_inject_ok = use_dev_inject && n_tokens <= llama_layer_inp_dev_rows(ctx_tgt);

        // [INJECT-MU] LLAMA_DSPARK_INJECT_MU=1 (default off): when several sequences each bring the same small number of
        // rows (a decode or verify step of several slots), write all their features with ONE drafter decode and defer the
        // one readback, instead of one decode per sequence with a forced readback after all but the last. The batch is
        // sequence-major, the order the drafter stores its rows in (and so the order of its nextn rows) for every
        // split it uses on such a batch; LLAMA_INKKV_DECODE_SOLO != 0 can reorder sequences, so the path is off there.
        static const bool inject_mu = [] {
            const char * e = std::getenv("LLAMA_DSPARK_INJECT_MU");
            const char * s = std::getenv("LLAMA_INKKV_DECODE_SOLO");
            return e && std::atoi(e) == 1 && !(s && *s && std::atoi(s) != 0);
        }();
        if (inject_mu && dev_inject_ok) {
            int32_t n_act = 0;
            int32_t n_rows_mu = 0;
            bool mu_ok = true;
            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq && mu_ok; ++seq_id) {
                if (i_batch_beg[seq_id] < 0) {
                    continue;
                }
                const int32_t n_rows = i_batch_end[seq_id] - i_batch_beg[seq_id] + 1;
                // rows must be this sequence's only (contiguous) and no skipped image chunk: those cases stay serial
                for (int32_t k = i_batch_beg[seq_id]; k <= i_batch_end[seq_id] && mu_ok; ++k) {
                    mu_ok = batch_in.seq_id[k][0] == seq_id;
                }
                mu_ok = mu_ok && !has_embeddings && (n_act == 0 || n_rows == n_rows_mu);
                n_rows_mu = n_rows;
                ++n_act;
            }
            if (mu_ok && n_act >= 2 && n_rows_mu <= 8 && n_act * n_rows_mu <= n_ubatch) {
                const bool readback = is_lilicorr || has_rnn_context;
                batch_inject_dev.clear();
                pending_rnn_pos.clear();
                pending_rnn_seqs.clear();
                for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                    if (i_batch_beg[seq_id] < 0) {
                        continue;
                    }
                    for (int32_t i = 0; i < n_rows_mu; ++i) {
                        const int32_t row = i_batch_beg[seq_id] + i;
                        const llama_pos p = batch_in.pos[row];
                        const llama_pos pos_arr[4] = { p, p, p, 0 };
                        batch_inject_dev.add_embd_row(row, pos_arr, seq_id, false);
                        if (readback) {
                            pending_rnn_pos.push_back(p);
                            pending_rnn_seqs.push_back(seq_id);
                        }
                    }
                }
                const int32_t rc = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch_inject_dev.get());
                if (rc != 0) {
                    pending_rnn_pos.clear();
                    pending_rnn_seqs.clear();
                    LOG_ERR("%s: llama_decode(ctx_dft) failed rc=%d (n_tokens=%d, %d sequences in one decode)\n",
                            __func__, rc, (int) (n_act * n_rows_mu), (int) n_act);
                    return false;
                }
                if (readback) {
                    pending_rnn_valid = true;
                    if (!async_rnn_process) {
                        flush_pending_rnn();
                    }
                }
                return true;
            }
        }

        llama_seq_id last_active_seq = -1;
        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            if (i_batch_beg[seq_id] < 0) {
                continue;
            }
            const int32_t n_rows = i_batch_end[seq_id] - i_batch_beg[seq_id] + 1;
            const bool pos_pinned = batch_in.pos[i_batch_beg[seq_id]] == batch_in.pos[i_batch_end[seq_id]];
            if (has_embeddings && n_rows > 1 && pos_pinned) {
                continue;
            }
            last_active_seq = seq_id;
        }

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            if (i_batch_beg[seq_id] < 0) {
                continue;
            }
            const int32_t n_rows = i_batch_end[seq_id] - i_batch_beg[seq_id] + 1;

            // an M-RoPE image pins all its rows to one position, so a windowed draft
            // cache cannot free cells for it - skip it, the draft can jump over the gap
            const bool pos_pinned = batch_in.pos[i_batch_beg[seq_id]] == batch_in.pos[i_batch_end[seq_id]];
            if (has_embeddings && n_rows > 1 && pos_pinned) {
                continue;
            }

            // fork: with consecutive positions, a later chunk of at least lilicorr_rows stored rows rewrites every ring
            // slot, so the rows of the chunks before it need no read back (each read waits for the chunk, ~0.3 ms of
            // GPU idle per 64 rows of prompt). Opt-in (port, default off): LLAMA_DSPARK_SKIP_DEAD_ROWS=1; unset or 0 reads every chunk.
            static const bool skip_dead_rows = [] { const char * e = getenv("LLAMA_DSPARK_SKIP_DEAD_ROWS"); return e && atoi(e) != 0; }();
            bool pos_consecutive = skip_dead_rows;
            for (int32_t k = i_batch_beg[seq_id] + 1; pos_consecutive && k <= i_batch_end[seq_id]; ++k) {
                pos_consecutive = batch_in.pos[k] == batch_in.pos[k - 1] + 1;
            }

            for (int32_t offset = 0; offset < n_rows; offset += n_ubatch) {
                const int32_t n_chunk = std::min(n_ubatch, n_rows - offset);

                int32_t rc = 0;
                if (dev_inject_ok) {
                    // [T5-IDLE] H1: inject directly from ctx_tgt's layer_inp_dev buffer on device (zero D2H/H2D copy)
                    batch_inject_dev.clear();
                    for (int32_t i = 0; i < n_chunk; ++i) {
                        const int32_t row = i_batch_beg[seq_id] + offset + i;
                        const llama_pos p = batch_in.pos[row];
                        const llama_pos pos_arr[4] = { p, p, p, 0 };
                        batch_inject_dev.add_embd_row(row, pos_arr, seq_id, false);
                    }
                    rc = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch_inject_dev.get());
                } else {
                    // gather target features per extract layer; the fused decode encodes and
                    // injects them into the K/V cache at the target positions
                    batch_inject.n_tokens = n_chunk;
                    for (uint32_t k = 0; k < target_layer_ids_n; ++k) {
                        const float * layer = target_layer_ids[k] == n_layer_tgt && !use_layer_inp_final
                            ? llama_get_embeddings_nextn(ctx_tgt)
                            : llama_get_embeddings_layer_inp(ctx_tgt, (uint32_t) target_layer_ids[k]);
                        if (!layer) {
                            GGML_ABORT("DFlash: target layer %d input not extracted.", target_layer_ids[k]);
                        }
                        for (int32_t i = 0; i < n_chunk; ++i) {
                            float       * dst = batch_inject.embd + (size_t) i * n_embd_enc + k * (size_t) n_embd_tgt;
                            const float * src = layer + (size_t) (i_batch_beg[seq_id] + offset + i) * n_embd_tgt;
                            std::memcpy(dst, src, (size_t) n_embd_tgt * sizeof(float));
                        }
                    }

                    for (int32_t i = 0; i < n_chunk; ++i) {
                        const llama_pos p = batch_in.pos[i_batch_beg[seq_id] + offset + i];
                        batch_inject.pos[i] = p;
                        if (is_mrope) {
                            batch_inject.pos[1 * n_chunk + i] = p;
                            batch_inject.pos[2 * n_chunk + i] = p;
                            batch_inject.pos[3 * n_chunk + i] = 0;
                        }
                        batch_inject.n_seq_id[i]  = 1;
                        batch_inject.seq_id[i][0] = seq_id;
                        batch_inject.logits[i]    = false;
                    }
                    rc = llama_decode(ctx_dft, batch_inject);
                }
                if (rc != 0) {
                    LOG_ERR("%s: llama_decode(ctx_dft) failed rc=%d (n_tokens=%d, offset=%d)\n",
                            __func__, rc, (int) n_chunk, (int) offset);
                    return false;
                }
                if (is_lilicorr || has_rnn_context) {
                    // Ordinary DFlash can write to the KV cache, but LiliCorr needs to store embeddings across sequences.
                    // Inkling2 DSpark keeps the committed boundary when the target rejects part of a verification batch.
                    const bool is_last_chunk = (seq_id == last_active_seq) && (offset + n_chunk >= n_rows);
                    if (use_dev_frnn) {
                        if (is_last_chunk) {
                            pending_rnn_pos.resize(n_chunk);
                            for (int32_t i = 0; i < n_chunk; ++i) {
                                pending_rnn_pos[i] = batch_in.pos[i_batch_beg[seq_id] + offset + i];
                            }
                            pending_rnn_seq   = seq_id;
                            pending_rnn_valid = true;
                        } else if (offset + n_chunk >= n_rows) {
                            // end of an earlier sequence in a multi-seq batch: flush its tail rows to host before next seq overwrites h_nextn_dev
                            pending_rnn_pos.resize(n_chunk);
                            for (int32_t i = 0; i < n_chunk; ++i) {
                                pending_rnn_pos[i] = batch_in.pos[i_batch_beg[seq_id] + offset + i];
                            }
                            pending_rnn_seq   = seq_id;
                            pending_rnn_valid = true;
                            flush_pending_rnn();
                        }
                    } else if (async_rnn_process && is_last_chunk) {
                        // [T5-IDLE] H2: let p35 run asynchronously while post_decode() runs on CPU;
                        // flush_pending_rnn() completes the readback before draft()/get_state()/next process().
                        pending_rnn_pos.resize(n_chunk);
                        for (int32_t i = 0; i < n_chunk; ++i) {
                            pending_rnn_pos[i] = batch_in.pos[i_batch_beg[seq_id] + offset + i];
                        }
                        pending_rnn_seqs.clear();
                        pending_rnn_seq   = seq_id;
                        pending_rnn_valid = true;
                    } else {
                        // the next chunk stores min(its rows, block_size + 1) consecutive positions
                        const int32_t n_next = std::min({ n_ubatch, n_rows - offset - n_chunk, block_size + 1 });
                        const bool rewritten = pos_consecutive && n_next >= (int32_t) lilicorr_rows;
                        const float * projected = rewritten ? nullptr : llama_get_embeddings_nextn(ctx_dft);
                        if (projected) {
                            const size_t seq_offset = (size_t) seq_id * lilicorr_rows;
                            const llama_pos pos_min = std::max<llama_pos>(0, batch_in.pos[i_batch_beg[seq_id] + offset + n_chunk - 1] - (llama_pos) (lilicorr_rows - 1));
                            for (int32_t i = 0; i < n_chunk; ++i) {
                                const llama_pos pos = batch_in.pos[i_batch_beg[seq_id] + offset + i];
                                if (pos < pos_min) {
                                    continue;
                                }
                                const size_t slot = seq_offset + (size_t) pos % lilicorr_rows;
                                std::memcpy(lilicorr_embd.data() + slot * (size_t) n_embd_dec,
                                        projected + (size_t) i * n_embd_dec, (size_t) n_embd_dec * sizeof(float));
                                lilicorr_pos[slot] = pos;
                            }
                        }
                    }
                }
            }
        }

        return true;
    }

    bool drafts_coupled() const override { return is_dflash2; }

    // noise-coupled draft without a tree: the best-scored child per depth, cut by the lattice planner when it is on
    void coupled_chain(llama_seq_id seq_id, const common_spec_xtree_lattice & lat, const common_speculative_draft_params & dp,
            const common_spec_xtree_params & xp, int32_t l_min, llama_tokens & result) {
        llama_tokens       toks;
        std::vector<float> take;
        common_spec_coupled_chain(lat, dp.id_last, xp, toks, take);
        int32_t n = (int32_t) (std::find_if(take.begin(), take.end(), [&](float p) { return p < params.p_min; }) - take.begin());
        if (lattice_plan) {
            std::vector<float> a((size_t) n);
            for (int32_t i = 0; i < n; ++i) {
                a[i] = std::min(1.0f, lattice_calib[seq_id].beta(i) * take[i]);
            }
            n = common_lattice_best_len(a.data(), n, l_min, lattice_cost);
        }
        if (n < params.n_min) {
            n = 0;
        }
        if (lattice_plan) {
            lattice_conf[seq_id].assign(take.begin(), take.begin() + n);
            lattice_n_plan[std::min((size_t) n, lattice_n_plan.size() - 1)]++;
        }
        if (dspine_adapt) {
            dspine_adapt_last[seq_id] = n;
        }
        result.insert(result.end(), toks.begin(), toks.begin() + n);
        if (dp.result_q) {
            dp.result_q->clear();
        }
    }

    bool can_pipe_process(int32_t n_tokens) const override {
        return is_dflash2 && !is_lilicorr && !has_rnn_context && use_dev_inject &&
               n_tokens > 0 && n_tokens <= 64 &&
               n_tokens <= llama_layer_inp_dev_rows(this->params.ctx_tgt) &&
               n_tokens <= (int32_t) llama_n_ubatch(this->params.ctx_dft);
    }

    bool is_pipe_dflash() const override {
        return is_dflash2 && !is_lilicorr && !has_rnn_context && use_dev_inject;
    }

    bool is_causal_drafter() const override {
        return causal_attn;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        // Check if every drafting seq can read its committed anchor f_rnn directly from ctx_dft's h_nextn_dev (0 sync!)
        bool all_dev_frnn = use_dev_frnn && has_rnn_context && common_frnn_dev_direct_ok(pending_rnn_valid, pending_rnn_pos.size(), pending_rnn_seqs.size());
        std::vector<int32_t> dev_row_for_seq(n_seq, -1);
        if (all_dev_frnn) {
            bool any_drafting = false;
            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                auto & dp = dparams[seq_id];
                if (!dp.drafting) {
                    continue;
                }
                any_drafting = true;
                if (seq_id != pending_rnn_seq) {
                    all_dev_frnn = false;
                    break;
                }
                const llama_pos pos_max_tgt = llama_memory_seq_pos_max(llama_get_memory(params.ctx_tgt), seq_id);
                const int32_t n = pos_max_tgt >= 0 ? (int32_t) pos_max_tgt + 1 : (int32_t) dp.pos0;
                const llama_pos pos = n - 1;
                int32_t found = -1;
                for (int32_t i = (int32_t) pending_rnn_pos.size() - 1; i >= 0; --i) {
                    if (pending_rnn_pos[i] == pos) {
                        found = i;
                        break;
                    }
                }
                if (found < 0) {
                    all_dev_frnn = false;
                    break;
                }
                dev_row_for_seq[seq_id] = found;
            }
            if (!any_drafting) {
                all_dev_frnn = false;
            }
        }
        if (!all_dev_frnn) {
            LLAMA_HOSTPROF_SCOPE("spec.flush_rnn");
            flush_pending_rnn();
        }
        auto & ctx_dft = params.ctx_dft;

        common_batch_clear(batch);
        if (has_rnn_context) {
            batch_rnn.clear();
        }

        // build one batch holding every drafting sequence's noise block into a single decode
        // record where each block starts, its size, and each sequence's emitted draft cap
        std::vector<int32_t> i_block_beg(n_seq, -1);
        std::vector<int32_t> n_block    (n_seq,  0);
        std::vector<int32_t> n_draft_seq(n_seq,  0);
        std::vector<int32_t> n_ctx_seq  (n_seq,  0);

        // Non-causal DFlash2 models are trained with bidirectional attention across a full block_size noise block:
        // truncating the noise block when n_max < block_size - 1 degrades early-position acceptance. Decode the
        // full trained block_size while slicing the LM head & selector to only the first walk_max emitted slots.
        // Default ON for NemoChonk targets (kill switch: LLAMA_DFLASH2_FULL_BLOCK=0); opt-in (=1) for other
        // non-causal DFlash2 targets so existing Qwen4/DSpine paths remain untouched.
        static const int full_block_env = [] {
            const char * e = std::getenv("LLAMA_DFLASH2_FULL_BLOCK");
            if (e == nullptr || *e == '\0') {
                return -1;
            }
            return std::atoi(e) != 0 ? 1 : 0;
        }();
        const bool full_block_on = full_block_env >= 0 ? (full_block_env != 0) : is_nemochonk_tgt;
        bool use_full_block = false;
        if (full_block_on && is_dflash2 && !causal_attn && !has_rnn_context && block_size > 2) {
            int32_t n_drafting = 0;
            bool fits_ctx    = true;
            bool any_shorter = false;
            const int32_t n_ctx_dft = (int32_t) llama_n_ctx_seq(ctx_dft);
            for (llama_seq_id s = 0; s < (llama_seq_id) n_seq; ++s) {
                const auto & dp = dparams[s];
                if (!dp.drafting) {
                    continue;
                }
                n_drafting++;
                const llama_pos pos_max_tgt = llama_memory_seq_pos_max(llama_get_memory(params.ctx_tgt), s);
                int32_t n_s = pos_max_tgt >= 0 ? (int32_t) pos_max_tgt + 1 : (int32_t) dp.pos0;
                if (common_spec_tree_any() && (int32_t) dp.pos0 > n_s &&
                        tree_dspine && llama_memory_seq_pos_max(llama_get_memory(params.ctx_dft), s) >= n_s) {
                    n_s = (int32_t) dp.pos0;
                }
                if (n_s + block_size > n_ctx_dft) {
                    fits_ctx = false;
                    break;
                }
                int32_t nd = params.n_max;
                if (dspine_adapt) {
                    nd = std::max(std::min(dspine_adapt_ctrl[s].cur, params.n_max), std::min(params.n_min, params.n_max));
                }
                if (nd < block_size - 1) {
                    any_shorter = true;
                }
            }
            const int64_t total_tok = (int64_t) n_drafting * (int64_t) block_size;
            if (n_drafting > 0 && fits_ctx && any_shorter &&
                    total_tok <= (int64_t) llama_n_batch(ctx_dft) &&
                    total_tok <= (int64_t) llama_n_ubatch(ctx_dft)) {
                use_full_block = true;
            }
        }

        // INKDEPTH: one drafting seq on the sampled walk -> walk W (picked between rounds), keep n chosen after the walk
        int32_t idp_walk = 0;
        idp_seq = -1;
        // INKDEPTH_MU_B (LLAMA_INKDEPTH_MU_B=1, MU4X lever b, second implementation; idmu is null when off)
        if (idmu) {
            idmu_round = false;
            int nd = 0;
            for (llama_seq_id s = 0; s < (llama_seq_id) n_seq; ++s) {
                nd += dparams[s].drafting ? 1 : 0;
                idmu->cancel(s); // a round that never reached the verifier is not scored
            }
            // INKDEPTH_MU_B: several seqs on the sampled walk (checked again once the sampled layout is known)
            bool sampled = nd >= 2;
            for (llama_seq_id s = 0; s < (llama_seq_id) n_seq && sampled; ++s) {
                const auto & dp = dparams[s];
                sampled = !dp.drafting || (dp.result_q && dp.sampling && dp.sampling->temp > 0.0f && dp.sampling->mirostat == 0);
            }
            idmu_round = sampled && common_spec_tree_paths() == 0;
        }
        if (!idp_mu.empty()) {
            draft_inkdepth_mu_begin(dparams);
        } else if (idp) {
            int nd = 0;
            llama_seq_id one = -1;
            for (llama_seq_id s = 0; s < (llama_seq_id) n_seq; ++s) {
                if (dparams[s].drafting) {
                    nd++;
                    one = s;
                }
            }
            const auto & dp1 = one >= 0 ? dparams[one] : dparams[0];
            const bool sampled = nd == 1 && dp1.result_q && dp1.sampling && dp1.sampling->temp > 0.0f && dp1.sampling->mirostat == 0;
            if (sampled) {
                idp->begin_round(ggml_time_us());
                idp_walk = std::min(idp->pick_walk(), params.n_max);
                idp_seq  = one;
            } else {
                idp->cancel();
            }
        }

        int n_active_drafting = 0;
        if (mu2_rowplan) {
            for (llama_seq_id s = 0; s < (llama_seq_id) n_seq; ++s) {
                n_active_drafting += dparams[s].drafting ? 1 : 0;
            }
        }

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            common_sampler_reset(smpls[seq_id].get());

            // dp.pos0 is the slot's token count. For an M-RoPE target that is no longer the
            // next position once an image has been in the prompt (image tokens advance the
            // position by the grid size, not by their count), and a noise block placed at the
            // token count sits hundreds of positions past the draft's own cache. Take the next
            // position from the target's memory instead; without images the two are equal.
            const llama_pos pos_max_tgt = llama_memory_seq_pos_max(llama_get_memory(params.ctx_tgt), seq_id);
            int32_t n = pos_max_tgt >= 0 ? (int32_t) pos_max_tgt + 1 : (int32_t) dp.pos0;
            // UZU-1T: after a tree path won, its tokens are committed but re-decoded by the target only in the next
            // verify batch (ahead of the anchor); the drafter already holds their features, the anchor sits at pos0
            // (DSpine: only when the drafter holds rows past the target, i.e. a tree win was committed; an M-RoPE image prompt
            // with a refused tree keeps n)
            if (common_spec_tree_any() && (int32_t) dp.pos0 > n && (has_rnn_context ||
                    (tree_dspine && llama_memory_seq_pos_max(llama_get_memory(params.ctx_dft), seq_id) >= n))) {
                n = (int32_t) dp.pos0;
            }
            if (common_spec_tree_any() && seq_id < (llama_seq_id) tree_margs.size()) {
                tree_margs[seq_id].cand.clear();
                tree_margs[seq_id].chain.clear();
            }

            int32_t n_draft = params.n_max;
            if (dspine_adapt && !has_rnn_context) {
                n_draft = std::min(dspine_adapt_ctrl[seq_id].cur, params.n_max);
                n_draft = std::max(n_draft, std::min(params.n_min, params.n_max));
                dspine_adapt_last[seq_id] = 0;
                if (n_draft >= 0 && (size_t) n_draft < dspine_adapt_rounds.size()) {
                    dspine_adapt_rounds[n_draft]++;
                }
            }

            if (has_rnn_context) {
                // the recurrent head reads a full block; every entry carries the context feature of the committed anchor
                const llama_pos pos  = n - 1;
                const size_t    slot = (size_t) seq_id * lilicorr_rows + (size_t) std::max(0, pos) % lilicorr_rows;
                if (!all_dev_frnn && (pos < 0 || lilicorr_pos[slot] != pos)) {
                    LOG_WRN("%s: DSpark committed context feature of pos %d is missing, not drafting\n", __func__, (int) pos);
                    continue;
                }
                i_block_beg[seq_id] = batch_rnn.size();
                n_block    [seq_id] = block_size;
                // INKSPEC2: this seq's draft cap: the adaptive depth (or n_max)
                // (the server's per-call bound dp.n_max is applied by the caller's truncation, as before, so the walk
                // length, the noise stream and graph reuse do not follow it)
                int32_t cap = ds_adaptive ? std::min(ds_ctrl[seq_id].n_cur, params.n_max) : params.n_max;
                if (mu2_rowplan && n_active_drafting == 2) {
                    cap = std::min<int32_t>(cap, 3);
                }
                if (!idp_mu.empty()) {
                    cap = idp_mu_walk[seq_id] > 0 ? idp_mu_walk[seq_id] : idp_legacy;
                } else if (idp) {
                    cap = seq_id == idp_seq ? idp_walk : idp_legacy;
                }
                if (idmu) {
                    cap = idmu_round ? idmu->walk : idp ? cap : idp_legacy;
                }
                n_ctx_seq[seq_id] = n;
                cap = std::max(cap, std::min(params.n_min, params.n_max)); // a draft below n_min would be cleared every round
                ds_cap [seq_id] = std::max(0, cap); // n_max 0 drafts nothing, as before
                ds_last[seq_id] = 0;
                for (int32_t i = 0; i < block_size; ++i) {
                    const int32_t idx = batch_rnn.add(i == 0 ? dp.id_last : mask_token_id, n + i, seq_id, true);
                    if (all_dev_frnn) {
                        batch_rnn.set_embd_state_row(idx, dev_row_for_seq[seq_id]);
                    } else {
                        batch_rnn.set_embd_state(idx, { lilicorr_embd.data() + slot * (size_t) n_embd_dec, 1, (size_t) n_embd_dec });
                    }
                }
                continue;
            }

            n_draft_seq[seq_id] = n_draft;
            const int32_t n_block_tokens = use_full_block
                    ? block_size
                    : (n_draft + (is_dspark && sample_from_anchor ? 0 : 1));
            i_block_beg[seq_id] = batch.n_tokens;
            n_block    [seq_id] = n_block_tokens;
            for (int32_t i = 0; i < n_block_tokens; ++i) {
                common_batch_add(batch, i == 0 ? dp.id_last : mask_token_id, n + i, { seq_id }, !is_dflash2);
            }
        }

        if ((has_rnn_context ? batch_rnn.size() : batch.n_tokens) == 0) {
            return;
        }
        if (!has_rnn_context && is_dflash2) {
            int32_t walk_max = 0;
            if (use_full_block) {
                for (llama_seq_id s = 0; s < (llama_seq_id) n_seq; ++s) {
                    if (i_block_beg[s] >= 0) {
                        walk_max = std::max(walk_max, n_draft_seq[s]);
                    }
                }
                walk_max = std::max<int32_t>(1, std::min<int32_t>(walk_max, block_size - 1));
                static std::atomic<bool> logged_fb{false};
                if (!logged_fb.exchange(true, std::memory_order_relaxed)) {
                    LOG_INF("%s: [DFLASH2-FULL-BLOCK] ENGAGED: decoding full %d-token bidirectional block "
                            "while scoring/emitting %d draft position(s) (LLAMA_DFLASH2_FULL_BLOCK=0 disables)\n",
                            __func__, (int) block_size, (int) walk_max);
                }
            }
            llama_set_dspark_walk(ctx_dft, walk_max);
        }
        if (is_mrope && !has_rnn_context && batch.n_tokens > 0) {
            const int32_t nt = batch.n_tokens;
            for (int32_t k = 0; k < nt; ++k) {
                const llama_pos p = batch.pos[k];
                batch.pos[1 * nt + k] = p;
                batch.pos[2 * nt + k] = p;
                batch.pos[3 * nt + k] = 0;
            }
        }

        // Inkling2 DSpark: walk the markov head only over the slots read below (1..n_max); LLAMA_DSPARK_WALK_STOP=0 = whole block
        if (has_rnn_context) {
            static const bool walk_stop = [] { const char * e = getenv("LLAMA_DSPARK_WALK_STOP"); return !e || atoi(e) != 0; }();
            // INKSPEC2: walk to the deepest cap of this round (= n_max without adaptive depth or a per-call bound)
            int32_t walk_n = 0;
            for (llama_seq_id s = 0; s < (llama_seq_id) n_seq; ++s) {
                if (i_block_beg[s] >= 0) {
                    walk_n = std::max(walk_n, ds_cap[s]);
                }
            }
            walk_n = walk_n > 0 ? std::min(walk_n, params.n_max) : params.n_max;
            llama_set_dspark_walk(ctx_dft, walk_stop ? walk_n : 0);
            // LLAMA_DSPARK_IDS=0: copy the logits and take the argmax on the host (old path)
            static const bool ids_env = [] { const char * e = getenv("LLAMA_DSPARK_IDS"); return !e || atoi(e) != 0; }();
            dspark_ids = ids_env && walk_stop && dspark_rank > 0 && dspark_rank < n_embd_dec;
            llama_set_dspark_ids_out(ctx_dft, dspark_ids);
            // INKSPEC sampled DSpark (default on; LLAMA_DSPARK_SAMPLE=0 = argmax walk): every walked slot draws its token from softmax(logit/T) over
            // its top K (K = LLAMA_DSPARK_SAMPLE_K, default 20; T = request temp x LLAMA_DSPARK_SAMPLE_TSCALE, default 1)
            // with Gumbel noise from a per-seq generator, and q goes to the verifier, which accepts with min(1, p/q)
            // (exact p/q: the output keeps the target's distribution for any q). Needs ids_out, the same temp > 0 on
            // every drafting seq, and no mirostat; otherwise the walk stays argmax.
            dspark_sk = 0;
            tree_greedy = false;
            static const int  s_on = [] { const char * e = getenv("LLAMA_DSPARK_SAMPLE"); return e ? atoi(e) : 1; }();
            static const int  s_k  = [] { const char * e = getenv("LLAMA_DSPARK_SAMPLE_K"); return e ? std::max(1, std::min(64, atoi(e))) : 20; }();
            static const float s_ts = [] { const char * e = getenv("LLAMA_DSPARK_SAMPLE_TSCALE"); const float v = e ? (float) atof(e) : 1.0f; return v > 0.0f ? v : 1.0f; }();
            const int32_t walk = walk_stop ? walk_n : block_size - 1;
            // one ubatch only: a split block batch would read the noise of block 0 in every ubatch
            if (s_on && dspark_ids && dspark_rank + 1 + 2*s_k <= n_embd_dec && walk > 0 && walk <= 16 &&
                    (int64_t) batch_rnn.size() <= (int64_t) llama_n_ubatch(ctx_dft)) {
                float temp = -1.0f;
                int nb = 0;
                bool ok = true;
                for (llama_seq_id s = 0; s < (llama_seq_id) n_seq && ok; ++s) {
                    if (i_block_beg[s] < 0) {
                        continue;
                    }
                    const auto & dp = dparams[s];
                    // UZU-1T: a greedy request takes the sampled layout with zero noise (argmax walk) for its candidates
                    const bool  t_tree = common_spec_tree_paths() > 0 && dp.sampling && dp.sampling->temp <= 0.0f;
                    const float t_req  = t_tree ? 0.0f : dp.sampling ? dp.sampling->temp : -1.0f;
                    ok = dp.result_q && dp.sampling && (dp.sampling->temp > 0.0f || t_tree) && dp.sampling->mirostat == 0 &&
                         (temp < 0.0f || t_req == temp);
                    temp = ok ? t_req : temp;
                    nb++;
                }
                if (ok && nb > 0 && (size_t) s_k*nb*walk <= 64*16*64) {
                    tree_greedy = temp == 0.0f;
                    dspark_sk = s_k;
                    dspark_st = tree_greedy ? 1.0f : temp*s_ts;
                    dspark_noise.assign((size_t) s_k*nb*walk, 0.0f);
                    std::uniform_real_distribution<double> uni(0.0, 1.0);
                    int b = 0;
                    for (llama_seq_id s = 0; s < (llama_seq_id) n_seq; ++s) {
                        if (i_block_beg[s] < 0) {
                            continue;
                        }
                        const auto & dp = dparams[s];
                        if (dflash2_seed[s] != (int64_t) dp.seed) {
                            dflash2_seed[s] = dp.seed;
                            dflash2_rng[s].seed(dp.seed == LLAMA_DEFAULT_SEED ? std::random_device{}() : dp.seed ^ 0x85ebca6bu);
                        }
                        // INKSPEC2: draw only the slots this seq reads (its own cap), so its stream does not depend on
                        // the other seqs' caps; the walked slots past the cap keep zero noise and are never read
                        for (int w = 0; w < (tree_greedy ? 0 : std::min<int32_t>(walk, ds_cap[s])); ++w) {
                            for (int k = 0; k < s_k; ++k) {
                                double u = uni(dflash2_rng[s]);
                                u = std::min(std::max(u, 1e-12), 1.0 - 1e-12);
                                dspark_noise[(size_t) k + (size_t) s_k*(b + (size_t) nb*w)] = (float) -std::log(-std::log(u));
                            }
                        }
                        b++;
                    }
                }
            }
            bool idp_mu_any = false;
            if (!idp_mu.empty() && dspark_sk == 0) {
                // INKDEPTH_MU: an argmax round drafts at the old fixed depth (as the single-seq path below)
                for (llama_seq_id s = 0; s < (llama_seq_id) n_seq; ++s) {
                    if (idp_mu_walk[s] > 0) {
                        idp_mu_any = true;
                        idp_mu[s]->cancel();
                        idp_mu_walk[s] = 0;
                        if (i_block_beg[s] >= 0) {
                            ds_cap[s] = std::max(idp_legacy, std::min(params.n_min, params.n_max));
                        }
                    }
                }
            }
            if (idp && (idp_seq >= 0 || idp_mu_any) && dspark_sk == 0) {
                // INKDEPTH needs the sampled walk; an argmax round drafts at the old fixed depth
                // (MU rounds: idp_seq stays -1 and the MU loop above already capped each user's ds_cap)
                if (idp_seq >= 0) {
                    ds_cap[idp_seq] = std::max(idp_legacy, std::min(params.n_min, params.n_max));
                }
                idp->cancel();
                idp_seq = -1;
                int32_t wn = 0;
                for (llama_seq_id s = 0; s < (llama_seq_id) n_seq; ++s) {
                    if (i_block_beg[s] >= 0) {
                        wn = std::max(wn, ds_cap[s]);
                    }
                }
                wn = wn > 0 ? std::min(wn, params.n_max) : params.n_max;
                llama_set_dspark_walk(ctx_dft, walk_stop ? wn : 0);
            }
            if (idmu_round && (dspark_sk == 0 || tree_greedy)) {
                // INKDEPTH_MU needs the sampled walk: an argmax round drafts at the fixed depth
                idmu_round = false;
                int32_t wn = 0;
                for (llama_seq_id s = 0; s < (llama_seq_id) n_seq; ++s) {
                    if (i_block_beg[s] >= 0) {
                        ds_cap[s] = std::max(std::min(ds_cap[s], idp_legacy), std::min(params.n_min, params.n_max));
                        wn = std::max(wn, ds_cap[s]);
                    }
                }
                wn = wn > 0 ? std::min(wn, params.n_max) : params.n_max;
                llama_set_dspark_walk(ctx_dft, walk_stop ? wn : 0);
            }
            llama_set_dspark_sample(ctx_dft, dspark_sk, dspark_st, dspark_sk ? dspark_noise.data() : nullptr, dspark_noise.size());
        }

        // decode all sequence's noise block in a single batch
        int ret = has_rnn_context ? llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch_rnn.get())
                                  : llama_decode(ctx_dft, batch);
        if (!has_rnn_context && is_dflash2) {
            llama_set_dspark_walk(ctx_dft, 0);
        }
        if (ret != 0) {
            LOG_WRN("%s: llama_decode returned %d\n", __func__, ret);
            return;
        }
        if (all_dev_frnn) {
            // T20-FIXES: proof of use, not of configuration: this decode took its anchor f_rnn rows from the device
            static std::atomic<bool> frnn_dev_used_logged{false};
            if (!frnn_dev_used_logged.exchange(true)) {
                LOG_INF("%s: [FRNN-DEV] ENGAGED: first draft decode read the anchor f_rnn from device rows (no host copy)\n", __func__);
            }
        }

        // VERIFY-PRESTAGE: one drafting sequence that asked for it, fixed-length readback (ids from the graph, no stop
        // rule, no INKDEPTH, no tree, no drafter-logit log): hand out placeholders now, the target's hook reads the ids
        if (common_speculative_verify_prestage_enabled() && has_rnn_context && dspark_ids && !idp &&
                common_spec_tree_paths() == 0 && !common_inkspec_log_on() && !spec_gate_enabled() &&
                !common_spec_dgate_log_enabled()) {
            static const bool no_stop = [] { const char * e = getenv("LLAMA_DSPARK_STOP"); return !(e && atof(e) > 0.0); }();
            llama_seq_id one = -1;
            int nd = 0;
            for (llama_seq_id s = 0; s < (llama_seq_id) n_seq; ++s) {
                if (i_block_beg[s] >= 0) {
                    nd++;
                    one = s;
                }
            }
            if (no_stop && nd == 1 && dparams[one].prestage && dparams[one].result != nullptr) {
                auto & dp = dparams[one];
                const int32_t k0 = std::min(n_block[one] - 1, ds_cap[one]);
                if (k0 >= 1 && k0 >= params.n_min && (dspark_sk == 0 || dp.result_q != nullptr) && !tree_greedy &&
                        llama_set_verify_prestage(this->params.ctx_tgt, prestage_cb, this)) {
                    dp.result->assign((size_t) k0, dp.id_last);
                    if (dspark_sk > 0) {
                        dp.result_q->assign((size_t) k0, std::vector<llama_token_data>{ { dp.id_last, 0.0f, 1.0f } });
                    }
                    ds_last[one] = k0;
                    prestage.active   = true;
                    prestage.seq      = one;
                    prestage.beg      = i_block_beg[one];
                    prestage.k0       = k0;
                    prestage.pos0     = (llama_pos) n_ctx_seq[one];
                    prestage.id_last  = dp.id_last;
                    prestage.sk       = dspark_sk;
                    prestage.st       = dspark_st;
                    prestage.result   = dp.result;
                    prestage.result_q = dp.result_q;
                    prestage.patched_seq = -1;
                    prestage.patched_n   = 0;
                    if (n_prestage_armed > 0 && n_prestage_armed % 256 == 0) {
                        prestage_log_counts();
                    }
                    if (n_prestage_armed++ == 0) {
                        LOG_INF("%s: verify prestage ENGAGED (LLAMA_SPEC_VERIFY_PRESTAGE=1): the target prepares the verify batch while the draft runs\n", __func__);
                    }
                    return;
                }
            }
        }

        // [XTREE-MU] Multi-user lockstep tree-vs-chain decision for 2..n_seq concurrent sampled sequences.
        // All eligible sequences share one mode (all uniform mu_tree_rows trees OR all MUPLAN uniform chains) so
        // multi-stream target verify runs in a single uniform batch with zero desynchronized splits.
        int32_t n_xtree_elig = 0;
        if (xtree_on && is_dflash2) {
            for (llama_seq_id s = 0; s < (llama_seq_id) n_seq; ++s) {
                if (i_block_beg[s] < 0) {
                    continue;
                }
                const auto & dps = dparams[s];
                const bool smp = params.probabilistic && dps.result_q && dps.temp > 0.0f;
                if (smp && dps.result && dps.result->empty() && s < (llama_seq_id) xtrees.size()) {
                    n_xtree_elig++;
                }
            }
        }
        int32_t mu_xtree_mode = -1; // -1 = solo/inactive, 0 = multi-user chain round, 1 = multi-user tree round
        const int32_t mu_xtree_rows = common_spec_xtree_mu_rows(n_xtree_elig);
        if (n_xtree_elig >= 2) {
            if (!common_spec_xtree_mu_on() || n_xtree_elig > common_spec_xtree_mu_max_users()) {
                mu_xtree_mode = 0;
            } else {
                auto & smu = xtree_sel_mu[(size_t) n_xtree_elig];
                int mode = 1;
                if (xtree_select) {
                    smu.rounds += 1;
                    if (smu.n[0] < 16 || smu.n[1] < 16) {
                        mode = (int) (smu.rounds & 1);
                    } else {
                        mode = smu.tpm[1] > 1.01 * smu.tpm[0] ? 1 : 0;
                        if (smu.rounds % 64 == 0) {
                            mode ^= 1;
                        }
                    }
                }
                smu.last = (int8_t) mode;
                smu.n_mode[mode] += 1;
                mu_xtree_mode = mode;
            }
        }

        // [MUPLAN] one shared draft length for a multi-sequence round, picked before any walk (see mu_plan_pick)
        // Skip clamping when this multi-user round runs uniform XTREE trees (each tree uses full lattice depth within mu_xtree_rows).
        int32_t mu_len = -1;
        if (mu_plan && is_dflash2 && lattice_plan && !has_rnn_context && !aw_on && !common_spec_tree_any() && mu_xtree_mode != 1) {
            const float * lat = llama_get_embeddings_nextn(ctx_dft);
            std::vector<int32_t>            nps;
            std::vector<std::vector<float>> fcs;
            bool ok = lat != nullptr;
            for (llama_seq_id s = 0; ok && s < (llama_seq_id) n_seq; ++s) {
                if (i_block_beg[s] < 0) {
                    continue;
                }
                const auto & dps = dparams[s];
                // sampled rounds only (a greedy request keeps the per-sequence planner)
                if (!((params.probabilistic || dps.coupled) && dps.result_q && dps.temp > 0.0f)) {
                    ok = false;
                    break;
                }
                int32_t np = std::min(n_draft_seq[s], n_block[s] - 1);
                if (dps.n_max > 0) {
                    np = std::min(np, dps.n_max);
                }
                np = std::max(0, np);
                // the walk temperature, as the walk below computes it (request temp x proposal scale)
                float ts = params.draft_temp_scale;
                if (!params.draft_temp_scale_set) {
                    if (const char * e = getenv("LLAMA_DFLASH2_TSCALE"); e && *e) {
                        char * end = nullptr;
                        const float v = std::strtof(e, &end);
                        if (end != e && *end == '\0' && std::isfinite(v) && v > 0.0f) {
                            ts = v;
                        }
                    }
                }
                const float rt   = dps.temp * ts;
                const float temp = (std::isfinite(rt) && rt > 0.0f) ? rt : dps.temp;
                // the anchor-time argmax-chain forecast of the per-sequence planner
                const float * base = lat + (size_t) i_block_beg[s] * (size_t) n_embd_dec;
                std::vector<float> a((size_t) np, 0.0f);
                int32_t pf = 0;
                for (int32_t j = 1; j <= np; ++j) {
                    const float * rj = base + (size_t) j * (size_t) n_embd_dec;
                    int32_t am = 0;
                    const float c = common_lattice_top_prob(rj + selector_top_k + (size_t) pf * selector_top_k, selector_top_k, temp, &am);
                    a[(size_t) j - 1] = std::min(1.0f, lattice_calib[s].beta(j - 1) * c);
                    pf = am;
                }
                nps.push_back(np);
                fcs.push_back(std::move(a));
            }
            if (ok && nps.size() >= 2) {
                mu_len = mu_plan_pick((int32_t) nps.size(), nps, fcs, std::max(0, params.n_min));
                if (mu_len >= 0 && (size_t) mu_len < mu_n_len.size()) {
                    mu_n_len[(size_t) mu_len]++;
                }
            }
        }
        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            if (i_block_beg[seq_id] < 0) {
                continue;
            }
            auto & dp = dparams[seq_id];

            const int32_t beg            = i_block_beg[seq_id];
            const int32_t n_block_tokens = n_block[seq_id];

            auto * smpl = smpls[seq_id].get();

            auto & result = *dp.result;

            if (is_dflash2 || is_lilicorr) {
                // Both DFlash and LiliCorr greedily walk the candidate lattice.
                const float * lattice = llama_get_embeddings_nextn(ctx_dft);
                GGML_ASSERT(lattice && "DFlash2 selector produced no lattice");

                // DFlash2 can instead sample each step and hand q to the verifier for rejection sampling
                // (a request at temperature <= 0 is verified by id-match, so its walk stays greedy)
                // noise-coupled: nothing is sampled here, the draft is scored with the target's own noise and verified by id
                const bool coupled = is_dflash2 && dp.coupled && dp.temp > 0.0f;
                const bool sample = is_dflash2 && params.probabilistic && dp.result_q && dp.temp > 0.0f && !coupled;

                // greedy keeps temperature 1, sampling uses the target's (optionally scaled by --draft-temp-scale /
                // LLAMA_DFLASH2_TSCALE; exact p/q rejection sampling accepts any positive finite proposal scale with zero output shift)
                static const std::pair<bool, float> env_tscale = [] {
                    const char * e = getenv("LLAMA_DFLASH2_TSCALE");
                    if (e == nullptr || *e == '\0') {
                        return std::make_pair(false, 1.0f);
                    }
                    char * end = nullptr;
                    const float v = std::strtof(e, &end);
                    if (end == e || *end != '\0' || !std::isfinite(v) || v <= 0.0f) {
                        return std::make_pair(false, 1.0f);
                    }
                    return std::make_pair(true, v);
                }();
                const float dflash2_tscale = params.draft_temp_scale_set
                    ? params.draft_temp_scale
                    : (env_tscale.first ? env_tscale.second : params.draft_temp_scale);
                const float raw_temp = dp.temp * dflash2_tscale;
                const float temp = sample
                    ? ((std::isfinite(raw_temp) && raw_temp > 0.0f) ? raw_temp : dp.temp)
                    : 1.0f;
                if (sample && dflash2_tscale != 1.0f) {
                    static std::atomic<bool> logged_tscale{false};
                    if (!logged_tscale.exchange(true, std::memory_order_relaxed)) {
                        LOG_INF("%s: DFlash2 proposal temperature scale ENGAGED (scale=%.3f): effective q temp %.3f\n",
                                __func__, (double) dflash2_tscale, (double) temp);
                    }
                }

                if (sample && dflash2_seed[seq_id] != dp.seed) {
                    dflash2_seed[seq_id] = dp.seed;
                    // the default seed means random; mixed so it differs from the target's, as in spec_retune
                    dflash2_rng[seq_id].seed(dp.seed == LLAMA_DEFAULT_SEED ? std::random_device{}() : dp.seed ^ 0x85ebca6bu);
                }

                common_lattice_walk_params wp;
                wp.top_k  = is_dflash2 ? selector_top_k : lilicorr_top_k;
                wp.temp   = temp;
                wp.p_min  = params.p_min;
                wp.sample = sample;
                // GLIM15-F: best-path greedy walk (default off), temperature <= 0 requests only
                // (eligibility is completed below, once the tree collector is known)
                const bool g15_want = g15_select && !sample && !(is_dflash2 && lattice_plan) && dp.temp <= 0.0f && wp.p_min <= 0.0f;
                // [AUDIT3 F1] LLAMA_DSPINE_NUCLEUS=1 (default off unless DFlash 2 auto-default): cut q with the request's top_k / top_p / min_p
                if (sample && dspine_nucleus && dp.sampling) {
                    wp.f_top_k = dp.sampling->top_k;
                    wp.f_top_p = dp.sampling->top_p;
                    wp.f_min_p = dp.sampling->min_p;
                    static bool logged = false;
                    if (!logged) {
                        logged = true;
                        LOG_INF("%s: DSpine nucleus q ENGAGED (LLAMA_DSPINE_NUCLEUS=1): top_k %d top_p %.2f min_p %.2f\n",
                                __func__, wp.f_top_k, (double) wp.f_top_p, (double) wp.f_min_p);
                    }
                }

                int32_t n_pos = is_dflash2 ? std::min(n_draft_seq[seq_id], n_block_tokens - 1) : params.n_max;
                if (aw_on) {
                    // the width comes from past rounds only; the walk stops there, so no slot past it is drawn
                    n_pos = std::min(n_pos, aw_width[seq_id]);
                    aw_drafted[seq_id] = aw_width[seq_id];
                }

                // [DSPINE-V07] opt-in verify-length planner (LLAMA_SPEC_LATTICE_PLAN=1); off = the plain walk above
                const bool plan = is_dflash2 && lattice_plan;
                if (plan) {
                    wp.cost  = &lattice_cost;
                    wp.calib = &lattice_calib[seq_id];
                    wp.l_min = std::max(0, params.n_min);
                    if (dp.n_max > 0) {
                        // plan within the cap the caller will apply, so the draft is never cut after planning
                        n_pos = std::min(n_pos, dp.n_max);
                    }
                    lattice_conf[seq_id].clear();
                }
                if (plan && mu_len >= 0) {
                    // [MUPLAN] the round's shared length: draft exactly that many (l_min = n_pos holds off the
                    // per-sequence stop; the acceptance record that feeds the calibration is kept)
                    n_pos     = std::min(n_pos, mu_len);
                    wp.l_min  = n_pos;
                }

                common_spec_tree_marg * tm = is_dflash2 && tree_dspine && seq_id < (llama_seq_id) tree_margs.size() ?
                        &tree_margs[seq_id] : nullptr;
                wp.viterbi = g15_want && !tm;
                if (wp.viterbi && dp.n_max > 0 && dp.n_max >= params.n_min) {
                    // optimize the path that will be verified: the caller's cap applies before the best-path search
                    // (not below n_min: the old truncate-after-walk keeps such a draft, a shorter walk would be cleared)
                    n_pos = std::min(n_pos, dp.n_max);
                }
                if (tm) {
                    tm->cand.clear();
                    tm->chain.clear();
                }
                const size_t n_res0 = result.size();
                if (xtree_on && seq_id < (llama_seq_id) xtrees.size()) {
                    xtree_valid[seq_id] = 0;
                }
                bool xtree_round = xtree_on && (sample || coupled) && n_res0 == 0 && !wp.viterbi && seq_id < (llama_seq_id) xtrees.size();
                if (xtree_round) {
                    if (mu_xtree_mode >= 0 && !coupled) {
                        xtree_round = mu_xtree_mode == 1;
                    } else {
                        auto & s = xtree_sel[seq_id];
                        int mode = 1;
                        if (xtree_select && !coupled) {
                            s.rounds += 1;
                            if (s.n[0] < 32 || s.n[1] < 32) {
                                mode = (int) (s.rounds & 1);
                            } else {
                                mode = s.tpm[1] > 1.03 * s.tpm[0] ? 1 : 0;
                                if (s.rounds % 32 == 0) {
                                    mode ^= 1;
                                }
                            }
                        }
                        s.last = (int8_t) mode;
                        s.n_mode[mode] += 1;
                        xtree_round = mode == 1;
                    }
                }
                if (xtree_round || coupled) {
                    // XTREE: the drawn chain of the exact tree is this round's draft (its q rows are the chain's
                    // proposals); the server verifies the whole tree when it can and the chain otherwise.
                    // Noise-coupled: the best-scored path takes the place of the drawn chain, without q rows.
                    const auto & xc = common_spec_xtree_get_cfg();
                    common_spec_xtree_lattice lat;
                    lat.data   = lattice + (size_t) beg * n_embd_dec;
                    lat.stride = (size_t) n_embd_dec;
                    lat.k      = selector_top_k;
                    lat.n_pos  = n_pos;
                    common_spec_xtree_params xp;
                    xp.temp    = dp.temp > 0.0f ? dp.temp : 1.0f;
                    if (dp.sampling) {
                        xp.f_top_k = dp.sampling->top_k;
                        xp.f_top_p = dp.sampling->top_p;
                        xp.f_min_p = dp.sampling->min_p;
                    }
                    int32_t depth = n_pos;
                    if (dp.n_max > 0) {
                        depth = std::min(depth, dp.n_max);
                    }
                    if (xc.depth_cap > 0) {
                        depth = std::min(depth, xc.depth_cap);
                    }
                    const int32_t tree_max_d = has_rnn_context ? 8 : 15; // GGML_TREE1SEQ_MAX_DEPTH : GGML_TREE1SEQ_MAX_DEPTH_KV
                    xp.max_depth = xtree_round ? std::min<int32_t>(depth, tree_max_d) : depth;
                    xp.n_past    = dp.pos0;
                    if (xtree_round) {
                        xp.cost      = &xtree_cost;
                        xp.calib     = xc.cal ? &xtree_cal[seq_id] : nullptr;
                        xp.ent_ema   = (float) xtree_cal[seq_id].ent_ema;
                        xp.round     = mu_xtree_mode == 1 ? xtree_sel_mu[(size_t) n_xtree_elig].n_mode[1] : xtree_sel[seq_id].n_mode[1];
                        if (mu_xtree_mode == 1) {
                            xp.min_rows_override = mu_xtree_rows;
                            xp.max_rows_override = mu_xtree_rows;
                        }
                    }
                    if (coupled) {
                        xp.noise_seed = dp.noise_seed;
                        xp.noise_pos  = dp.noise_pos + n_res0;
                        const llama_vocab * vocab = llama_model_get_vocab(llama_get_model(params.ctx_tgt));
                        xp.is_eog = [vocab](llama_token t) { return llama_vocab_is_eog(vocab, t); };
                        if (dp.sampling) {
                            // top_p / min_p act on the tempered law only when the temperature runs before them
                            for (const auto type : dp.sampling->samplers) {
                                if (type == COMMON_SAMPLER_TYPE_TEMPERATURE) {
                                    xp.nuc_temp = dp.temp;
                                    break;
                                }
                                if (type == COMMON_SAMPLER_TYPE_TOP_P || type == COMMON_SAMPLER_TYPE_MIN_P) {
                                    break;
                                }
                            }
                        }
                    }
                    if (common_spec_wide64_on() && xtree_round) {
                        if ((size_t) seq_id >= xtree_wide_depth_k.size()) {
                            xtree_wide_depth_k.resize((size_t) seq_id + 1, 0.0);
                        }
                        xtree_wide_depth_k[seq_id] = (double) dp.pos0 / 1000.0;
                        xp.wide_cost = &xtree_wide_cost;
                        xp.wide_rate = &xtree_wide_rate;
                    }
                    if (!xc.cal) {
                        xp.ts_fixed   = dflash2_tscale;
                        xp.trim_fixed = xc.trim0;
                    }
                    if (xc.suffix && dp.prompt) {
                        auto & sfx = xtree_sfx[seq_id];
                        sfx.sync(dp.prompt->data(), dp.prompt->size());
                        xp.sfx = &sfx;
                    }
                    if (!xtree_round) {
                        coupled_chain(seq_id, lat, dp, xp, wp.l_min, result);
                        continue;
                    }
                    auto & xt = xtrees[seq_id];
                    xt = coupled ? common_spec_coupled_build(lat, dp.id_last, xp)
                                 : common_spec_xtree_build(lat, dp.id_last, xp, dflash2_rng[seq_id]);
                    if (xt.size() >= 2 && !xt.chain.empty()) {
                        result.insert(result.end(), xt.chain.begin(), xt.chain.end());
                        if (dp.result_q) {
                            *dp.result_q = xt.chain_q;
                        }
                        xtree_valid[seq_id] = 1;
                        xtree_n_built  += 1;
                        xtree_rows_sum += xt.size();
                        if (xtree_n_built == 1) {
                            LOG_INF("%s: XTREE first tree: %zu rows (chain %zu, opened %d, pad %d), est %.2f tokens/round\n", __func__,
                                    xt.size(), xt.chain.size(), xt.n_rows_opened, xt.n_pad, (double) xt.exp_tokens);
                        }
                        continue;
                    }
                    // no tree (no lattice rows): the plain walk below
                    if (mu_xtree_mode < 0) {
                        xtree_sel[seq_id].last = 0;
                    }
                    if (coupled) {
                        continue;
                    }
                }
                if (wp.viterbi && ++g15_select_n == 1) {
                    LOG_INF("%s: GLIM15-F best-path walk ENGAGED (first greedy round, n_pos %d)\n", __func__, n_pos);
                }
                common_lattice_walk(lattice + (size_t) beg * n_embd_dec, (size_t) n_embd_dec, n_pos, wp,
                        sample ? &dflash2_rng[seq_id] : nullptr, result,
                        sample ? dp.result_q : nullptr, plan ? &lattice_conf[seq_id] : nullptr, tm ? &tm->cand : nullptr);

                // a sampled draft must not be dropped because of its own tokens: the p_min stop at position i depends on
                // the token drawn at i - 1, so discarding a short draft would bias the output (exact only when greedy)
                if (!sample && result.size() < (size_t) params.n_min) {
                    result.clear();
                }
                if (tm) {
                    // the candidates hold the drafted tokens only when the walk appended to an empty draft
                    tm->chain = n_res0 == 0 && tm->cand.size() == result.size() ? result : llama_tokens();
                }
                if (dspine_adapt && !has_rnn_context) {
                    dspine_adapt_last[seq_id] = (int32_t) result.size();
                }
                if (plan) {
                    lattice_conf[seq_id].resize(result.size());
                    lattice_n_plan[std::min(result.size(), lattice_n_plan.size() - 1)]++;
                }
                continue;
            }

            if (has_rnn_context) {
                // the graph chained the markov head over the block with the first maximum of each slot; take the same
                // token here (host argmax, first maximum), at most n_max of them
                const int32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(llama_get_model(ctx_dft)));
                if (common_inkspec_log_on()) {
                    common_inkspec_dft_logits().clear();
                }
                if (dspark_ids && dspark_sk > 0) {
                    // INKSPEC sampled walk: row = [state(rank), drawn id, K candidate ids, K candidate logits]
                    // LLAMA_DSPARK_STOP=th: keep slot i >= 2 only while the product of the drafter's top-1 q over the
                    // kept slots stays >= th (draft length depends on the drafter alone, so p/q stays exact).
                    // INKSPEC accsim (Taichi 3090, 1,292 depth-7 rounds): max depth 5 + th 0.4 = est +5% over fixed depth 4.
                    static const float stop_th = [] { const char * e = getenv("LLAMA_DSPARK_STOP"); return e ? (float) atof(e) : 0.0f; }();
                    double conf = 1.0;
                    double conf_prod = 1.0; // CONF_STOP / DGATE: running product over kept slots (q_i(d_i) or max q_i)
                    // CONF_CAL needs the per-slot q rows to calibrate; the tree_greedy walk keeps none, so x* is not applied there (DGATE still is)
                    const bool gate_on   = spec_gate_enabled() && !(tree_greedy && !common_spec_dgate_cfg().enabled && spec_confcal() != nullptr);
                    const bool gate_top1 = spec_gate_is_top1();
                    float q_feat[common_inkdepth::MAXD] = {}; // INKDEPTH: slot qmax (pre-draw, depends on slots < i only)
                    const float * h = llama_get_embeddings_nextn(ctx_dft);
                    const int32_t ds_i_end = std::min(n_block_tokens, ds_cap[seq_id] + 1); // last slot = ds_i_end - 1
                    for (int32_t i = 1; h && i < ds_i_end; ++i) {
                        const float * row = h + (size_t) (beg + i) * n_embd_dec + dspark_rank;
                        const llama_token id = (llama_token) row[0];
                        float lmax = row[1 + dspark_sk];
                        for (int k = 1; k < dspark_sk; ++k) {
                            lmax = std::max(lmax, row[1 + dspark_sk + k]);
                        }
                        std::vector<llama_token_data> q_local;
                        auto & q = tree_greedy ? q_local : dp.result_q->emplace_back();
                        q.reserve(dspark_sk);
                        double z = 0.0;
                        bool found = false;
                        for (int k = 0; k < dspark_sk; ++k) {
                            const float l = row[1 + dspark_sk + k];
                            const float e = std::exp((l - lmax)/dspark_st);
                            q.push_back({ (llama_token) row[1 + k], l, e });
                            z += e;
                            found = found || (llama_token) row[1 + k] == id;
                        }
                        float qmax = 0.0f;
                        for (auto & c : q) {
                            c.p = (float) (c.p/z);
                            qmax = std::max(qmax, c.p);
                        }
                        if (i < common_inkdepth::MAXD) {
                            q_feat[i] = qmax;
                        }
                        conf *= qmax;
                        if (i >= 2 && stop_th > 0.0f && conf < stop_th) {
                            if (!tree_greedy) {
                                dp.result_q->pop_back();
                            }
                            break;
                        }
                        if (gate_on) {
                            const float thr = spec_gate_thr((int) i, i == ds_i_end - 1, !tree_greedy);
                            if (thr > 0.0f && conf_prod * qmax < thr) {
                                if (!tree_greedy) {
                                    dp.result_q->pop_back();
                                }
                                record_gate_stop((int) i);
                                break;
                            }
                        }
                        if (!found) {
                            // the graph did not take the sampled layout: no draft this round (never a wrong q)
                            LOG_WRN("%s: sampled DSpark slot %d: drawn id not among the candidates, dropping the draft\n", __func__, i);
                            result.clear();
                            dp.result_q->clear();
                            if (seq_id < (llama_seq_id) tree_margs.size()) {
                                tree_margs[seq_id].cand.clear();
                            }
                            break;
                        }
                        if (gate_on) {
                            if (gate_top1) {
                                conf_prod *= qmax;
                            } else {
                                for (const auto & c : q) {
                                    if (c.id == id) {
                                        conf_prod *= c.p;
                                        break;
                                    }
                                }
                            }
                        }
                        result.push_back(id);
                        if (seq_id < (llama_seq_id) tree_margs.size()) {
                            tree_margs[seq_id].cand.push_back(q);
                        }
                        if (gate_on && i < ds_i_end - 1 && gate_stop_after((int) i, conf_prod)) {
                            break; // LLAMA_SPEC_DGATE stopK: keep slot i, draft no more
                        }
                    }
                    if (seq_id < (llama_seq_id) tree_margs.size()) {
                        auto & tm = tree_margs[seq_id];
                        tm.chain = tm.cand.size() == result.size() ? result : llama_tokens();
                    }
                    if (idmu_round) {
                        auto & fq = idmu_q[seq_id];
                        std::copy(q_feat, q_feat + common_inkdepth::MAXD, fq.begin());
                    }
                    common_inkdepth * idc = !idp_mu.empty() ? (idp_mu_walk[seq_id] > 0 ? idp_mu[seq_id].get() : nullptr)
                                                            : (idp && seq_id == idp_seq ? idp.get() : nullptr);
                    if (idc) {
                        if (result.empty()) {
                            idc->cancel();
                            if (!idp_mu.empty()) {
                                idp_mu_walk[seq_id] = 0;
                            } else {
                                idp_seq = -1;
                            }
                        } else {
                            const int keep = idc->choose(n_ctx_seq[seq_id], (int) result.size(), q_feat,
                                    std::max(1, params.n_min), ggml_time_us());
                            result.resize(keep);
                            dp.result_q->resize(keep);
                        }
                    }
                } else if (dspark_ids) {
                    // the graph's own argmax ids (same first maximum), read from the chain-state rows
                    const float * h = llama_get_embeddings_nextn(ctx_dft);
                    for (int32_t i = 1; h && i < std::min(n_block_tokens, ds_cap[seq_id] + 1); ++i) {
                        result.push_back((llama_token) h[(size_t) (beg + i) * n_embd_dec + dspark_rank]);
                    }
                } else
                for (int32_t i = 1; i < std::min(n_block_tokens, ds_cap[seq_id] + 1); ++i) {
                    const float * logits = llama_get_logits_ith(ctx_dft, beg + i);
                    if (!logits) {
                        result.clear();
                        break;
                    }
                    result.push_back((llama_token) (std::max_element(logits, logits + n_vocab) - logits));
                    // INKSPEC_LOG: keep the slot's drafter logits for the verify-side log (pure logging)
                    if (common_inkspec_log_on()) {
                        common_inkspec_dft_logits().emplace_back(logits, logits + n_vocab);
                    }
                }
                ds_last[seq_id] = (int32_t) result.size();
            } else if (is_dspark) {
                // DSpark: read from the first draft slot, truncate below the confidence threshold
                const float * conf = params.p_min > 0.0f ? llama_get_embeddings_nextn(ctx_dft) : nullptr;
                // bonus-anchor drafts read the mask positions only, like DFlash
                const int32_t i_draft_beg = sample_from_anchor ? 0 : 1;
                for (int32_t i = i_draft_beg; i < n_block_tokens; ++i) {
                    const int32_t idx = beg + i;

                    if (conf && conf[(size_t) idx * n_embd_dec] < params.p_min) {
                        break;
                    }

                    common_sampler_sample(smpl, ctx_dft, idx, true);

                    const auto * cur_p = common_sampler_get_candidates(smpl, true);

                    for (int k = 0; k < std::min(3, (int) cur_p->size); ++k) {
                        LOG_DBG(" - seq_id %d, draft candidate %3d, pos %3d: %6d (%8.3f) '%s'\n",
                                seq_id, k, i, cur_p->data[k].id, cur_p->data[k].p,
                                common_token_to_piece(ctx_dft, cur_p->data[k].id).c_str());
                    }

                    const llama_token id = common_spec_pick_shared_gumbel(
                            cur_p, dp, (uint64_t) result.size(), cur_p->data[0].id);

                    common_sampler_accept(smpl, id, true);

                    result.push_back(id);
                }
            } else {
                // greedily read the predicted block at this sequence's noise positions 1..n_block_tokens-1
                for (int32_t i = 1; i < n_block_tokens; ++i) {
                    common_sampler_sample(smpl, ctx_dft, beg + i, true);

                    const auto * cur_p = common_sampler_get_candidates(smpl, true);

                    for (int k = 0; k < std::min(3, (int) cur_p->size); ++k) {
                        LOG_DBG(" - seq_id %d, draft candidate %3d, pos %3d: %6d (%8.3f) '%s'\n",
                                seq_id, k, i - 1, cur_p->data[k].id, cur_p->data[k].p,
                                common_token_to_piece(ctx_dft, cur_p->data[k].id).c_str());
                    }

                    const llama_token id = common_spec_pick_shared_gumbel(
                            cur_p, dp, (uint64_t) result.size(), cur_p->data[0].id);

                    if (cur_p->data[0].p < params.p_min) {
                        break;
                    }

                    common_sampler_accept(smpl, id, true);

                    result.push_back(id);
                }
            }

            const bool conf_sampled = dp.result_q && !dp.result_q->empty() && spec_gate_enabled();
            if (!conf_sampled && result.size() < (size_t) params.n_min) {
                result.clear();
                if (dp.result_q) {
                    dp.result_q->clear();
                }
                if (seq_id < (llama_seq_id) ds_last.size()) {
                    ds_last[seq_id] = 0;
                }
            }
        }

        if (!idp_mu.empty()) {
            draft_inkdepth_mu_end(dparams, i_block_beg);
        }
        if (idmu_round) {
            idmu_allocate(dparams);
        }
    }

    // INKDEPTH_MU round start: shares of the last round, then one walk per sampled drafting seq (pre-draw only, so the
    // kept count stays a stopping time of each seq's own walk); the walks are cut to the total verify rows cap
    void draft_inkdepth_mu_begin(common_speculative_draft_params_vec & dparams) {
        const int64_t now = ggml_time_us();
        int32_t rows = 0;
        for (llama_seq_id s = 0; s < (llama_seq_id) n_seq; ++s) {
            rows += idp_mu_rows[s];
        }
        for (llama_seq_id s = 0; s < (llama_seq_id) n_seq; ++s) {
            if (idp_mu_rows[s] > 0) {
                idp_mu[s]->share = (float) idp_mu_rows[s] / (float) rows;
            }
            idp_mu_rows[s] = 0;
            idp_mu_walk[s] = 0;
            const auto & dp = dparams[s];
            if (dp.drafting && dp.result_q && dp.sampling && dp.sampling->temp > 0.0f && dp.sampling->mirostat == 0) {
                idp_mu[s]->begin_round(now);
                idp_mu_walk[s] = std::max(1, std::min(idp_mu[s]->pick_walk(), params.n_max));
            } else {
                idp_mu[s]->cancel();
            }
        }
        int32_t sum = 0;
        for (llama_seq_id s = 0; s < (llama_seq_id) n_seq; ++s) {
            sum += idp_mu_walk[s] > 0 ? idp_mu_walk[s] + 1 : 0;
        }
        bool capped = false;
        while (sum > idp_mu_rowcap) {
            llama_seq_id w = -1;
            for (llama_seq_id s = 0; s < (llama_seq_id) n_seq; ++s) {
                if (idp_mu_walk[s] > 1 && (w < 0 || idp_mu_walk[s] > idp_mu_walk[w])) {
                    w = s;
                }
            }
            if (w < 0) {
                break;
            }
            idp_mu_walk[w]--;
            sum--;
            capped = true;
        }
        idp_mu_capped += capped ? 1 : 0;
    }

    // INKDEPTH_MU round end: EQ cut (the shortest kept draft of the round depends only on the other seqs' own draws,
    // never on this seq's tokens, so the cut keeps p/q exact), then the verify rows of every drafting seq for the shares
    void draft_inkdepth_mu_end(common_speculative_draft_params_vec & dparams, const std::vector<int32_t> & i_block_beg) {
        int32_t n_eq = INT32_MAX, n_lo = INT32_MAX, n_hi = 0, n_on = 0;
        for (llama_seq_id s = 0; s < (llama_seq_id) n_seq; ++s) {
            if (i_block_beg[s] < 0 || dparams[s].result->empty()) {
                continue;
            }
            const int32_t n = (int32_t) dparams[s].result->size();
            n_lo = std::min(n_lo, n);
            n_hi = std::max(n_hi, n);
            if (idp_mu_walk[s] > 0) {
                n_eq = std::min(n_eq, n);
                n_on++;
            }
        }
        if (idp_mu_eq && n_on >= 2) {
            for (llama_seq_id s = 0; s < (llama_seq_id) n_seq; ++s) {
                auto & dp = dparams[s];
                if (i_block_beg[s] < 0 || idp_mu_walk[s] <= 0 || (int32_t) dp.result->size() <= n_eq) {
                    continue;
                }
                dp.result->resize(n_eq);
                if (dp.result_q && (int32_t) dp.result_q->size() > n_eq) {
                    dp.result_q->resize(n_eq);
                }
                if (s < (llama_seq_id) tree_margs.size()) {
                    auto & tm = tree_margs[s];
                    if ((int32_t) tm.cand.size() > n_eq) {
                        tm.cand.resize(n_eq);
                    }
                    tm.chain = tm.cand.size() == dp.result->size() ? *dp.result : llama_tokens();
                }
                ds_last[s] = n_eq;
                idp_mu_trims++;
            }
        }
        int32_t nd = 0;
        for (llama_seq_id s = 0; s < (llama_seq_id) n_seq; ++s) {
            if (i_block_beg[s] >= 0) {
                idp_mu_rows[s] = (int32_t) dparams[s].result->size() + 1;
                nd++;
            }
        }
        if (n_on > 0) {
            idp_mu_rounds++;
            if (!idp_mu_eq && n_hi > n_lo) {
                idp_mu_unequal++;
            }
            if (idp_mu_rounds == 1 || idp_mu_rounds == 64 || idp_mu_rounds % 4096 == 0) {
                std::string w;
                for (llama_seq_id s = 0; s < (llama_seq_id) n_seq; ++s) {
                    if (i_block_beg[s] >= 0) {
                        w += " " + std::to_string(idp_mu_walk[s]) + "/" + std::to_string(dparams[s].result->size());
                    }
                }
                LOG_INF("[INKDEPTH-MU] ENGAGED: round %lld, %d drafting seqs (%d on a controller), walk/kept:%s | EQ cuts %lld, "
                        "unequal rounds %lld, row-cap rounds %lld\n", idp_mu_rounds, nd, n_on, w.c_str(), idp_mu_trims, idp_mu_unequal, idp_mu_capped);
            }
        }
    }

    // INKDEPTH_MU_B: every drafting seq walked idmu->walk slots; keep the row budget's best slots across seqs (a prefix of
    // each seq's draft, see speculative-inkdepth-mu.h) and cut the drafts to it
    void idmu_allocate(common_speculative_draft_params_vec & dparams) {
        std::vector<int> ids, w, keep;
        std::vector<const float *> q;
        for (llama_seq_id s = 0; s < (llama_seq_id) n_seq; ++s) {
            const auto & dp = dparams[s];
            if (!dp.drafting || !dp.result || dp.result->empty() || !dp.result_q || dp.result_q->size() != dp.result->size()) {
                continue;
            }
            ids.push_back(s);
            w.push_back(std::min<int>((int) dp.result->size(), common_inkdepth::MAXD - 1));
            q.push_back(idmu_q[s].data());
        }
        if (ids.empty()) {
            return; // (one seq left with a draft still gets the budget of one seq, never the whole walk)
        }
        idmu->allocate(ids, w, q, std::max(1, params.n_min), keep);
        for (size_t i = 0; i < ids.size(); ++i) {
            const llama_seq_id s = ids[i];
            auto & dp = dparams[s];
            const size_t k = (size_t) keep[i];
            dp.result->resize(k);
            dp.result_q->resize(k);
            if (s < (llama_seq_id) tree_margs.size()) {
                auto & tm = tree_margs[s];
                if (tm.cand.size() > k) {
                    tm.cand.resize(k);
                }
                tm.chain = tm.cand.size() == k ? *dp.result : llama_tokens();
            }
            if (s < (llama_seq_id) ds_last.size()) {
                ds_last[s] = (int32_t) k;
            }
        }
    }

    void accept(llama_seq_id seq_id, uint16_t n_accepted, bool is_other) override {
        if (aw_on && !is_other && seq_id >= 0 && seq_id < (llama_seq_id) n_seq && aw_drafted[seq_id] > 0) {
            // kept tokens this round (kept drafts + the target's own); a draft the server cut short still counts
            // the controller's count: the forced probe's real-rule count, the mb exact-rule / copy-tail cap, never past the draft
            int32_t acc = n_accepted_real >= 0 ? n_accepted_real : n_accepted;
            if (n_accepted_ctrl >= 0) {
                acc = std::min(acc, n_accepted_ctrl);
            }
            acc = std::min(acc, aw_drafted[seq_id]);
            const float kept = (float) acc + 1.0f;
            float & ema = aw_ema[seq_id];
            ema = ema == 0.0f ? kept : ema + aw_alpha * (kept - ema);
            aw_rounds[aw_drafted[seq_id] > aw_lo ? 1 : 0]++; // verified rounds only
            const int32_t before = aw_width[seq_id];
            if (before == aw_lo && ema >= aw_up) {
                aw_width[seq_id] = params.n_max;
            } else if (before != aw_lo && ema < aw_down) {
                aw_width[seq_id] = aw_lo;
            }
            if (aw_width[seq_id] != before) {
                aw_switch++;
                SPC_DBG("DSpine adaptive width seq %d: %d -> %d (EMA %.2f tok/round)\n", (int) seq_id, before, aw_width[seq_id], ema);
            }
            aw_drafted[seq_id] = 0;
        }
        const int32_t n_acc_base = n_accepted_real >= 0 ? n_accepted_real : (int32_t) n_accepted;
        if (lattice_plan && !is_other && seq_id >= 0 && seq_id < (llama_seq_id) n_seq) {
            auto & conf = lattice_conf[seq_id];
            // n_drafted_ctrl: the width the server verified (it can be shorter than the draft); -1 = the whole draft
            const int32_t n_drafted = n_drafted_ctrl >= 0 ? std::min<int32_t>(n_drafted_ctrl, (int32_t) conf.size()) : (int32_t) conf.size();
            // [DSPINE2] with mb (mode biasing), n_accepted_ctrl caps the count when LLAMA_SPEC_MB_CTRL=exact is set
            // (default -1 passes beat's kept count)
            const int32_t n_acc = n_accepted_ctrl >= 0 ? std::min<int32_t>(n_accepted_ctrl, n_acc_base) : n_acc_base;
            lattice_calib[seq_id].update(conf.data(), n_drafted, n_acc);
            conf.clear();
        }
        common_inkdepth * ida = nullptr;
        if (!idp_mu.empty()) {
            ida = !is_other && seq_id >= 0 && seq_id < (llama_seq_id) n_seq && idp_mu_walk[seq_id] > 0 ? idp_mu[seq_id].get() : nullptr;
        } else if (idp && !is_other && seq_id >= 0 && seq_id == idp_seq) {
            ida = idp.get();
        }
        if (ida) {
            // the kept count the verifier saw (the caller may cut the draft further near the context end)
            int drafted = seq_id < (llama_seq_id) ds_last.size() ? ds_last[seq_id] : 0;
            if (n_drafted_ctrl >= 0) {
                drafted = std::min(drafted, (int) n_drafted_ctrl);
            }
            ida->accept(drafted, (int) n_accepted);
        }
        if (idmu && !is_other && seq_id >= 0 && seq_id < (llama_seq_id) n_seq) {
            int drafted = seq_id < (llama_seq_id) ds_last.size() ? ds_last[seq_id] : 0;
            if (n_drafted_ctrl >= 0) {
                drafted = std::min(drafted, (int) n_drafted_ctrl);
            }
            idmu->accept((int) seq_id, drafted, (int) n_accepted);
        }
        if (dspine_adapt && !is_other && seq_id >= 0 && seq_id < (llama_seq_id) dspine_adapt_ctrl.size()) {
            const int32_t last_w    = dspine_adapt_last[seq_id];
            const int32_t n_drafted = n_drafted_ctrl >= 0 ? std::min<int32_t>(n_drafted_ctrl, last_w) : last_w;
            const int32_t n_acc     = n_accepted_ctrl >= 0 ? std::min<int32_t>(n_accepted_ctrl, n_acc_base) : n_acc_base;
            const int32_t before    = dspine_adapt_ctrl[seq_id].cur;
            if (n_drafted > 0) {
                dspine_adapt_ctrl[seq_id].update(dspine_adapt_cfg, n_drafted, n_acc);
                if (dspine_adapt_ctrl[seq_id].cur != before) {
                    SPC_DBG("DSpine adaptive width seq %d: %d -> %d (n_draft=%d, n_accepted=%d, ema=%.2f)\n",
                            (int) seq_id, before, dspine_adapt_ctrl[seq_id].cur, n_drafted, n_acc, dspine_adapt_ctrl[seq_id].ema);
                }
            }
            dspine_adapt_last[seq_id] = 0;
        }
        // INKSPEC2: feed the adaptive depth controller with this seq's own draft; when LLAMA_SPEC_MB_CTRL=exact is set,
        // n_accepted_ctrl caps the count at the exact-rule count (the first rescue, [MBFIX])
        if (!ds_adaptive || is_other || seq_id < 0 || seq_id >= (llama_seq_id) ds_ctrl.size()) {
            return;
        }
        // a draft longer than the controller depth (raised to --spec-draft-n-min) is scored at that depth
        int own = std::min(ds_last[seq_id], ds_ctrl[seq_id].n_cur);
        if (n_drafted_ctrl >= 0) {
            own = std::min(own, (int) n_drafted_ctrl);
        }
        if (own <= 0) {
            return;
        }
        int n_acc = std::min((int) n_acc_base, own);
        if (n_accepted_ctrl >= 0) {
            n_acc = std::min(n_acc, (int) n_accepted_ctrl);
        }
        const int before = ds_ctrl[seq_id].n_cur;
        if (own < before && n_acc == own) {
            ds_last[seq_id] = 0; // a draft cut short (server bound, confidence stop) and fully accepted earns no climb
            return;
        }
        ds_ctrl[seq_id].update(own, n_acc, params.n_max, params.n_min_adaptive);
        if (ds_ctrl[seq_id].n_cur != before) {
            SPC_DBG("DSpark adaptive draft depth seq %d: %d -> %d (n_draft=%d, n_accepted=%d)\n",
                    (int) seq_id, before, ds_ctrl[seq_id].n_cur, own, n_acc);
        }
        ds_last[seq_id] = 0;
    }

    const common_spec_tree_marg * tree_marg(llama_seq_id seq_id) const override {
        if (seq_id < 0 || seq_id >= (llama_seq_id) tree_margs.size() || tree_margs[seq_id].chain.empty()) {
            return nullptr;
        }
        return &tree_margs[seq_id];
    }

    void print_extra_stats() const override {
        for (size_t s = 0; xtree_on && xtree_select && s < xtree_sel.size(); ++s) {
            const auto & x = xtree_sel[s];
            if (x.n_mode[0] + x.n_mode[1] > 0) {
                LOG_INF("[XTREE] select seq %zu: %llu tree / %llu chain rounds, tokens/ms tree %.4f chain %.4f\n", s,
                        (unsigned long long) x.n_mode[1], (unsigned long long) x.n_mode[0], x.tpm[1], x.tpm[0]);
            }
        }
        for (size_t ns = 2; xtree_on && ns < xtree_sel_mu.size(); ++ns) {
            const auto & x = xtree_sel_mu[ns];
            if (x.n_mode[0] + x.n_mode[1] > 0) {
                LOG_INF("[XTREE] select mu %zuu: %llu tree / %llu chain rounds, aggregate tokens/ms tree %.4f chain %.4f\n", ns,
                        (unsigned long long) x.n_mode[1], (unsigned long long) x.n_mode[0], x.tpm[1], x.tpm[0]);
            }
        }
    }

    const common_spec_xtree * xtree(llama_seq_id seq_id) const override {
        if (!xtree_on || seq_id < 0 || seq_id >= (llama_seq_id) xtrees.size() || !xtree_valid[seq_id]) {
            return nullptr;
        }
        return &xtrees[seq_id];
    }

    common_spec_xtree_calib * xtree_calib(llama_seq_id seq_id) override {
        if (!xtree_on || seq_id < 0 || seq_id >= (llama_seq_id) xtree_cal.size() || !common_spec_xtree_get_cfg().cal) {
            return nullptr;
        }
        return &xtree_cal[seq_id];
    }

    void forget(llama_seq_id seq_id) override {
        prestage_drop();
        if (pending_rnn_valid && (pending_rnn_seqs.empty() || pending_rnn_seqs.size() != pending_rnn_pos.size())) {
            if (pending_rnn_seq == seq_id) { // the rows of the failed chunk are not there to read
                pending_rnn_valid = false;
                pending_rnn_pos.clear();
            }
        } else if (pending_rnn_valid && std::find(pending_rnn_seqs.begin(), pending_rnn_seqs.end(), seq_id) != pending_rnn_seqs.end()) {
            pending_rnn_valid = false; // one decode for several sequences: all of them are in the failed batch
            pending_rnn_pos.clear();
            pending_rnn_seqs.clear();
        }
        set_state(seq_id, {});
        llama_set_dspark_walk(params.ctx_dft, 0);
    }

    // Inkling2 DSpark: the per-sequence context rows travel with the slot state (prompt cache save/restore)
    size_t get_state_size(llama_seq_id seq_id) const override {
        if (!has_rnn_context || seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
            return 0;
        }
        return lilicorr_rows * (sizeof(llama_pos) + (size_t) n_embd_dec * sizeof(float));
    }

    bool get_state(llama_seq_id seq_id, std::vector<uint8_t> & data) const override {
        flush_pending_rnn();
        const size_t bytes = get_state_size(seq_id);
        if (bytes == 0) {
            return false;
        }
        const size_t offset = (size_t) seq_id * lilicorr_rows;
        const size_t n_pos  = lilicorr_rows * sizeof(llama_pos);
        data.resize(bytes);
        std::memcpy(data.data(), lilicorr_pos.data() + offset, n_pos);
        std::memcpy(data.data() + n_pos, lilicorr_embd.data() + offset * n_embd_dec, bytes - n_pos);
        return true;
    }

    void set_state(llama_seq_id seq_id, const std::vector<uint8_t> & data) override {
        flush_pending_rnn();
        const size_t bytes = get_state_size(seq_id);
        if (bytes == 0) {
            return;
        }
        const size_t offset = (size_t) seq_id * lilicorr_rows;
        const size_t n_pos  = lilicorr_rows * sizeof(llama_pos);
        if (data.size() != bytes) {
            // no saved rows: the next draft waits until the injection stores the anchor's row again
            std::fill_n(lilicorr_pos.data() + offset, lilicorr_rows, -1);
            return;
        }
        std::memcpy(lilicorr_pos.data() + offset, data.data(), n_pos);
        std::memcpy(lilicorr_embd.data() + offset * n_embd_dec, data.data() + n_pos, bytes - n_pos);
    }
};

bool common_speculative_mtp_head_confidence(common_params_speculative_draft & draft, const char * arch) {
    if (!arch || std::strcmp(arch, "nemochonk") != 0) {
        return false;
    }
    const char * value = std::getenv("LLAMA_SPEC_DRAFT_P_MIN");
    if (!draft.p_min_cli && value && *value) {
        char * end = nullptr;
        errno = 0;
        const float p = std::strtof(value, &end);
        if (errno != ERANGE && end != value && !*end && p >= 0.0f && p <= 1.0f) {
            draft.p_min = p;
        } else {
            LOG_WRN("%s: ignoring invalid LLAMA_SPEC_DRAFT_P_MIN (expected a probability in [0, 1])\n", __func__);
        }
    }
    return draft.p_min > 0.0f;
}

struct common_speculative_impl_draft_mtp : public common_speculative_impl {
    common_params_speculative_draft params; // reuses the draft-model params slot (ctx_tgt/ctx_dft)

    llama_batch batch;

    std::vector<common_sampler_ptr> smpls;

    // exact p/q drafting (LLAMA_SPEC_PQ=1, sequential path): per-seq sampler over the draft logits built
    // from the target's request params (temp / top-k / top-p / min-p, an independent seed); each draft
    // token is sampled from it and the candidate distribution is recorded for the verifier
    bool pq_enabled = false;
    bool pq_backend_warned = false;
    bool head_confidence = false;
    std::vector<common_sampler_ptr>          q_smpls;
    std::vector<common_params_sampling>      q_params; // the target params each q_smpls entry was built from

    // backend sampler chain per seq, attached to ctx_dft
    std::vector<llama_sampler *> backend_chains;
    std::vector<int32_t>         backend_top_k;
    std::vector<uint8_t>         backend_failed;

    // [Q4S-DQK] LLAMA_Q4S_DQK=<k> (default off): size the MTP drafter's backend top-k candidate list
    // from the request so q is over the same candidate set the target samples from.
    //   unset / 0 : off (base top_k(10), byte-for-byte unchanged)
    //   1         : use the request's top_k, capped at 32 (32 if request top_k is disabled)
    //   >= 2      : fixed backend top_k = min(k, LLAMA_MTP_CHAIN_TOP_K_MAX)
    static constexpr int32_t dqk_auto_cap = 32;

    struct dqk_config {
        bool    enabled  = false;
        bool    auto_req = false;
        int32_t fixed_k  = 10;
    };

    static const dqk_config & dqk_cfg() {
        static const dqk_config cfg = [] {
            dqk_config c;
            const char * e = std::getenv("LLAMA_Q4S_DQK");
            if (!e || !e[0]) {
                return c;
            }
            char * end = nullptr;
            errno = 0;
            const long v = std::strtol(e, &end, 10);
            while (end && (*end == ' ' || *end == '\t')) {
                ++end;
            }
            if (errno != 0 || end == e || (end && *end != '\0') || v < 0) {
                LOG_WRN("spec: LLAMA_Q4S_DQK='%s' ignored (expected 0 = off, 1 = request top_k capped at %d, or k >= 2)\n",
                        e, dqk_auto_cap);
                return c;
            }
            if (v == 0) {
                return c;
            }
            c.enabled = true;
            if (v == 1) {
                c.auto_req = true;
                c.fixed_k  = 10;
            } else {
                c.auto_req = false;
                c.fixed_k  = (int32_t) std::min<long>(v, LLAMA_MTP_CHAIN_TOP_K_MAX);
            }
            return c;
        }();
        return cfg;
    }

    static void dqk_log_engaged_once(int32_t k) {
        static std::atomic<bool> logged{false};
        if (!logged.load(std::memory_order_relaxed) && !logged.exchange(true, std::memory_order_relaxed)) {
            LOG_INF("[Q4S-DQK] engaged k=%d\n", k);
        }
    }

    int32_t dqk_clamp_vocab(int32_t k) const {
        const int32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(llama_get_model(params.ctx_dft)));
        return std::max<int32_t>(1, std::min<int32_t>(k, n_vocab));
    }

    int32_t dqk_backend_k(const common_params_sampling * tgt) const {
        const auto & cfg = dqk_cfg();
        if (!cfg.enabled) {
            return 10;
        }
        if (!cfg.auto_req) {
            return dqk_clamp_vocab(cfg.fixed_k);
        }
        if (tgt == nullptr) {
            return dqk_clamp_vocab(10);
        }
        bool has_top_k = false;
        for (const auto t : tgt->samplers) {
            if (t == COMMON_SAMPLER_TYPE_TOP_K) {
                has_top_k = true;
                break;
            }
        }
        const int32_t req_k = (has_top_k && tgt->top_k > 0) ? std::min<int32_t>(tgt->top_k, dqk_auto_cap) : dqk_auto_cap;
        return dqk_clamp_vocab(req_k);
    }

    bool ensure_backend_top_k(llama_seq_id seq_id, int32_t want_k) {
        if (!params.backend_sampling || chain_graph || seq_id < 0 || seq_id >= (llama_seq_id) backend_chains.size()) {
            return false;
        }
        if (backend_failed[seq_id]) {
            return false;
        }
        if (backend_chains[seq_id] != nullptr && backend_top_k[seq_id] == want_k) {
            return true;
        }
        auto * ctx_dft = params.ctx_dft;
        llama_sampler * old_chain = backend_chains[seq_id];
        if (old_chain != nullptr) {
            llama_synchronize(ctx_dft);
        }
        llama_sampler * new_chain = llama_sampler_chain_init(llama_sampler_chain_default_params());
        llama_sampler_chain_add(new_chain, llama_sampler_init_top_k(want_k));
        if (!llama_set_sampler(ctx_dft, seq_id, new_chain)) {
            SPC_WRN("backend offload failed for seq_id=%d; using CPU sampler\n", (int) seq_id);
            llama_sampler_free(new_chain);
            if (old_chain != nullptr) {
                llama_sampler_free(old_chain);
            }
            backend_chains[seq_id] = nullptr;
            backend_top_k[seq_id]  = 0;
            backend_failed[seq_id] = 1;
            return false;
        }
        // Free old_chain after llama_set_sampler succeeds so new_chain cannot reuse its heap address,
        // keeping pointer-based graph reuse checks (samplers_equal / llm_graph_input_sampling::can_reuse) exact.
        if (old_chain != nullptr) {
            llama_sampler_free(old_chain);
        }
        backend_chains[seq_id] = new_chain;
        backend_top_k[seq_id]  = want_k;
        return true;
    }

    int32_t n_embd = 0;
    int32_t batch_capacity = 0;
    int32_t ubatch_capacity = 0;
    bool prefill_overlap = false;
    bool prefill_device = false;
    bool handoff = false; // [PREFILLFAST] LLAMA_MTP_B1_HANDOFF=1: per-ubatch device rows from the target decode
    bool device_feedback = false;
    bool mtp_pipe = false; // [RTPORT] LLAMA_MTP_PIPELINE=1: next guess step queued on the card before its token is drawn

    // GPU Tail Speculative Draft-Ahead (LLAMA_MTP_DRAFT_AHEAD=1, default OFF)
    bool    draft_ahead_on          = false;
    bool    ahead_last_accept_valid = false;
    int32_t ahead_last_accepted     = 0;
    bool    ahead_stopped_or_eos    = false;
    bool    ahead_prefill_int       = false;
    bool    ahead_grammar_changed   = false;
    bool    ahead_vocab_changed     = false;
    struct {
        std::vector<llama_token>  tok;
        std::vector<llama_pos>    pos;
        std::vector<llama_seq_id> seq;
        std::vector<float>        embd;
        bool empty() const { return tok.empty(); }
        void clear() { tok.clear(); pos.clear(); seq.clear(); embd.clear(); }
    } ahead_fallback;

    // One MTP draft driver, three modes (set once in the ctor):
    //   is_mem_shared (gemma4): shares the target KV, runs all heads in one graph.
    //   chain_heads (step35): n_mtp_layers trained heads, one per draft step.
    //   neither (qwen35 / qwen35moe): a single trained MTP head.
    int32_t n_mtp_layers  = 1;
    bool    is_nemochonk  = false;
    bool    nano_fuse_draft0 = false;
    bool    is_mem_shared = false;   // gemma4
    bool    same_position_draft = false; // gemma4-assistant only: every draft row in a round shares n_past
    bool    chain_heads   = false;   // derived in the ctor: n_mtp_layers > 1 && !is_mem_shared

    // Per-sequence cross-batch carryover: pair (h_p, x_{p+1}) at MTP pos p+1.
    // The last h-row of one process() call needs the first token of the NEXT
    // call to pair with, so it's stashed here until that next call fires.
    mutable std::vector<std::vector<float>> pending_h;   // [n_seq][n_embd]

    // Zero-copy device carryover & deferred catch-up ring on ctx_tgt->h_nextn_dev (for Qwen4exp MTP).
    bool use_dev_h_nextn = false;
    bool win_h_dev       = false;
    bool win_defer       = false;
    int32_t dev_carry_base = 0;
    int32_t dev_ring_base = 0;
    int32_t dev_ring_cap  = 0;
    std::vector<uint8_t> dev_carry_valid;
    mutable std::vector<uint8_t> pending_h_host_valid;
    std::vector<uint8_t> verify_h_on_dev;
    std::vector<int32_t> defer_state_row;
    bool defer_on_dev = false;
    mutable bool defer_host_valid = true;
    uint64_t dev_ring_mask = 0;
    common_batch batch_chain;

    // catch-up rows deferred from process() and prepended to the first draft
    // decode, which merges the two evals. Only for the single-head own-memory
    // path; flushed standalone when drafting does not follow.
    static constexpr int32_t defer_max = 64;
    bool defer_enabled = false;
    bool chain_graph   = false;
    bool chain_qwen4exp = false;
    bool batch_draft   = false;
    bool batch_draft_logged = false;

    // [#69] sampled chain (LLAMA_SPEC_CHAIN_SAMPLED=1 with the chain graph and exact p/q): the chain draws each
    // step in-graph against uniforms drawn here, the host re-derives every step and cuts at the first
    // disagreement.
    bool chain_sampled = false;
    std::vector<std::mt19937_64> chain_rng;
    std::vector<std::mt19937>    chain_rng_qwen;
    std::vector<double>          chain_u_host;
    std::vector<uint8_t>         chain_rng_seeded;
    std::vector<float>           chain_u;
    struct {
        uint64_t rounds    = 0; // sampled chain decodes
        uint64_t steps     = 0; // draft tokens taken from them
        uint64_t cut       = 0; // rounds cut where the GPU draw disagreed with the host
        uint64_t bad       = 0; // rounds stopped on a malformed row
        uint64_t repaired  = 0;
        uint64_t repair_steps = 0;
        uint64_t repair_failed = 0;
    } chain_st;
    mutable struct {
        std::vector<llama_token>  tok;
        std::vector<llama_pos>    pos;
        std::vector<llama_seq_id> seq;
        std::vector<float>        embd;
    } defer;

    std::vector<int32_t> i_batch_beg;
    std::vector<int32_t> i_batch_end;

    // Hidden rows from the most recent target verification batch, grouped by seq.
    // Row 0 corresponds to the sampled token, row N to the Nth accepted draft token.
    std::vector<int32_t> verify_h_beg;
    std::vector<int32_t> verify_h_rows;
    std::vector<int32_t> verify_h_col_override; // [Q4S-TREE] >= 0: hand off target hidden row verify_h_beg + col in accept()

    std::vector<int>                i_last;
    std::vector<std::vector<float>> chain_h;

    // Adaptive draft depth (draft-mtp-adaptive), see common_speculative_adaptive
    bool adaptive = false;
    // [XBYTE] cost-aware depth (LLAMA_SPEC_XBYTE=1, one sequence), see speculative-xbyte.h
    bool xbyte = false;
    std::vector<common_spec_xbyte> xb; // [n_seq]

    int32_t xbyte_plan(llama_seq_id seq_id, int32_t cap) override {
        if (!xbyte || seq_id < 0 || seq_id >= (llama_seq_id) xb.size()) {
            return -1;
        }
        uint64_t miss[common_spec_xbyte::R], bytes[common_spec_xbyte::R], look[common_spec_xbyte::R];
        const bool have = llama_moe_cache_xbyte_row_stats(params.ctx_tgt, miss, bytes, look, common_spec_xbyte::R);
        auto & x = xb[seq_id];
        if (cap < 0) {
            x.begin(); // a round that does not start with a pick (reused draft): its time is not a depth's
            return -1;
        }
        const int32_t d = x.plan(std::min(cap, params.n_max), ggml_time_us(), have ? miss : nullptr, have ? bytes : nullptr, have ? look : nullptr);
        if (x.cfg.trace && !x.last_row.empty()) {
            LOG_INF("%s\n", x.last_row.c_str());
            x.last_row.clear();
        }
        if (x.cfg.log_every > 0 && x.rounds % (uint64_t) x.cfg.log_every == 0) {
            LOG_INF("%s\n", x.summary().c_str());
        }
        return d;
    }
    std::vector<int> n_cap;   // [n_seq] effective draft cap for the current draft() call
    std::vector<int> n_last;  // [n_seq] drafts attempted in the most recent draft() call
    // [PARW] the seq's own draft cap in the most recent draft() call, before the multi-seq equal-depth lift
    // (n_cap can be raised to the round's deepest cap); the adaptive controller is fed at this depth
    std::vector<int> n_own;
    // fork (DEEP16): LLAMA_SPEC_DEEP16=1 (default off), see speculative-deep16.h
    common_spec_deep16_cfg              d16;
    std::vector<int>                    d16_cap;  // [n_seq] deep cap this round (0 = no deep pass possible)
    std::vector<uint8_t>                d16_deep; // [n_seq] this round went past the base depth
    std::vector<common_spec_deep16_est> d16_est;  // [n_seq] running top-1 products this round
    uint64_t n_d16_checks = 0, n_d16_deep = 0, n_d16_scored = 0, n_d16_deep_drafted = 0, n_d16_deep_acc = 0;
    bool     d16_logged   = false;

    // the adaptive controller's ceiling: DEEP16 bounds it at the base depth, so it climbs as with n_max = base
    int ctrl_n_max() const {
        return d16.on ? std::max(std::min(solo_n_max(), d16.base), params.n_min_adaptive) : solo_n_max();
    }
    std::vector<common_speculative_adaptive> adaptive_ctrl; // [n_seq] per-seq adaptive depth controller
    std::vector<common_speculative_posgate>  pos_gate;      // [n_seq] fork AIPFIX POSGATE (LLAMA_SPEC_POS_GATE, default off)
    std::vector<common_speculative_tpm>      tpm;           // [n_seq] fork AIPFIX TPM (LLAMA_SPEC_TPM=1, default off)

    // streak depth, capped by POSGATE when it is on
    int adaptive_depth(llama_seq_id s) {
        if (xbyte && xb[s].pend) {
            return std::max(1, params.n_max); // [XBYTE] the server hands the round's depth in dp.n_max
        }
        if (rc.on && rc.g.want > 0) {
            return rc.g.want; // [ROW_COST] several users draft together
        }
        const int n = adaptive_ctrl[s].n_cur;
        if (common_speculative_tpm::enabled() && s < (llama_seq_id) tpm.size()) {
            const int floor = std::min(std::max(1, params.n_min_adaptive), std::max(1, params.n_max));
            return tpm[s].pick(n, floor, std::max(1, params.n_max), ggml_time_us());
        }
        if (!common_speculative_posgate::enabled() || s >= (llama_seq_id) pos_gate.size()) {
            return n;
        }
        const int floor = std::min(std::max(1, params.n_min_adaptive), std::max(1, params.n_max));
        return pos_gate[s].cap(n, floor);
    }

    // CDEPTH (--spec-depth-policy cdepth): per-token confidence stop rule between n_min_adaptive and n_max
    bool cdepth = false;
    // [MTPPROMPT] Jake 12-04: the MTP head need not run over a whole prompt. With LLAMA_MTP_PROMPT_KEEP=W (>= 0) a prompt chunk is
    // skipped while the draft memory of its sequence is still empty and the chunk ends before (prompt length - W): the draft
    // KV then starts contiguously at the first chunk that reaches the last W prompt positions (no holes, so a checkpoint holds
    // only positions really processed), and only the target-row carry moves on. -1 (default) = process every prompt row.
    int32_t prompt_keep = -1;
    bool prompt_ingraph = false; // fork (Q4ARCH-G4): LLAMA_MTP_PROMPT_INGRAPH=1 (requires prompt_keep >= 0)
    llama_seq_id ingraph_active_seq = -1;
    std::vector<int32_t> prompt_len_hint;
    std::vector<uint8_t> prompt_skip_logged;
    std::vector<size_t>  prompt_skipped_seq;
    std::vector<uint8_t> prompt_ingraph_logged;
    size_t n_prompt_skipped = 0;
    bool prompt_skip_enabled() const override {
        return prompt_keep >= 0 && !is_mem_shared;
    }
    void set_prompt_len(llama_seq_id seq_id, int32_t n_prompt) override {
        if (seq_id >= 0 && seq_id < (llama_seq_id) prompt_len_hint.size()) {
            prompt_len_hint[seq_id] = n_prompt;
            prompt_skip_logged[seq_id] = 0;
            prompt_skipped_seq[seq_id] = 0;
            prompt_ingraph_logged[seq_id] = 0;
        }
    }
    common_speculative_cdepth_model cd_model;
    std::vector<common_speculative_cdepth_state> cd_state; // [n_seq]
    bool cd_chain_warned = false;

    // [WEAKCUT] weak-block cut (default OFF after the 11-21 gate failed: 8K -2.2%, f100 +0.2%; LLAMA_SPEC_WEAK_CUT=1 turns it on; LLAMA_SPEC_WEAK_CUT_TAU, default 0.5):
    // in a one-sequence adaptive round with a cap of 5 or more, when the product of the drafter's top-1 probabilities
    // at draft positions 0-2 is below tau, stop drafting 2 tokens early. Only the draft length changes; every drafted
    // token is verified as before (lossless). TREEVERIFY replay: +0.7% @8K, +1.1% @98,766 (model).
    std::vector<float>    wc_prod; // [n_seq] running product of top-1 draft probabilities this round
    std::vector<uint8_t>  wc_cut;  // [n_seq] this round was cut
    uint64_t wc_n_cut = 0, wc_n_rounds = 0;
    static bool weak_cut_enabled() {
        static const bool on = [] { const char * e = getenv("LLAMA_SPEC_WEAK_CUT"); return e && atoi(e) != 0; }();
        return on;
    }
    static float weak_cut_tau() {
        static const float t = [] { const char * e = getenv("LLAMA_SPEC_WEAK_CUT_TAU"); return e ? (float) atof(e) : 0.5f; }();
        return t;
    }

    // [Q4S-PIPESTOP] LLAMA_Q4S_PIPESTOP (default off): pipelined keep-then-decide confidence stop
    bool                                    pipestop_on = false;
    std::vector<common_q4s_pipestop::stats> ps_req;
    common_q4s_pipestop::stats              ps_total;

    // [ROW_COST] LLAMA_SPEC_ROW_COST=1 (default off): the depth of users who draft together, from the measured time of a
    // round at each depth (common/spec-row-cost.h). One user drafts as without the switch
    struct row_cost_state {
        bool on = false;
        int  solo_n_max = 0; // n_max without the switch, 0 = the switch did not raise it
        common_spec_row_cost::group g;
        std::vector<uint8_t> drafting; // [n_seq] scratch
    } rc;

    // [USERS_DEPTH] the depth cap of users who draft together (common/spec-users-depth.h)
    int                            users_cap = 0; // 0 = none
    common_spec_users_depth::round users_round;
    std::vector<uint8_t>           users_held;    // [n_seq] this round leaves the adaptive depth as it is
    uint64_t                       n_users_capped = 0;

    // n_max of a round whose depth the switch does not choose
    int solo_n_max() const {
        return rc.on && rc.solo_n_max > 0 ? std::min(params.n_max, rc.solo_n_max) : params.n_max;
    }

    // a new round: the time of the one before, then the depth of this one
    void row_cost_plan(const common_speculative_draft_params_vec & dparams) {
        llama_pos longest = 0;
        int       min_cap = 0;
        rc.drafting.assign(n_seq, 0);
        for (llama_seq_id s = 0; s < (llama_seq_id) n_seq; ++s) {
            if (dparams[s].drafting) {
                rc.drafting[s] = 1;
                longest = std::max(longest, dparams[s].pos0);
                if (dparams[s].n_max > 0 && (min_cap == 0 || dparams[s].n_max < min_cap)) {
                    min_cap = dparams[s].n_max;
                }
            }
        }
        rc.g.plan(ggml_time_us(), rc.drafting, longest, params.n_min_adaptive > 0 ? params.n_min_adaptive : 3,
                params.n_max, min_cap);
    }

    // after the drafts of a round: how deep they are
    void row_cost_drafted(const common_speculative_draft_params_vec & dparams) {
        int lo = INT32_MAX, hi = 0;
        for (llama_seq_id s = 0; s < (llama_seq_id) n_seq; ++s) {
            if (dparams[s].drafting) {
                const int n = dparams[s].result ? (int) dparams[s].result->size() : 0;
                lo = std::min(lo, n);
                hi = std::max(hi, n);
            }
        }
        rc.g.drafted(lo, hi);
    }

    void print_extra_stats() const override {
        if (n_users_capped > 0) {
            LOG_INF("[USERS_DEPTH] %llu rounds of 2 or more users capped at %d drafts\n",
                    (unsigned long long) n_users_capped, users_cap);
        }
        if (rc.on) {
            LOG_INF("[ROW_COST] %s\n", rc.g.t.summary().c_str());
        }
        if (!pipestop_on) {
            return;
        }
        for (size_t s = 0; s < ps_req.size(); ++s) {
            const auto & st = ps_req[s];
            if (st.rounds == 0) {
                continue;
            }
            LOG_INF("[Q4S-PIPESTOP] stats: seq=%zu rounds=%" PRIu64 " mean_kept=%.2f stops(cap=%" PRIu64 " step=%" PRIu64 " surv=%" PRIu64 " both=%" PRIu64 " other=%" PRIu64 ") wasted_preq=%" PRIu64 "\n",
                    s, st.rounds, (double) st.steps_kept / (double) st.rounds,
                    st.stop_cap, st.stop_step, st.stop_surv, st.stop_both, st.stop_other, st.wasted_preq);
        }
    }

    void note_target_conf(llama_seq_id seq_id, const float * p, size_t n) override {
        if (cdepth && seq_id >= 0 && seq_id < (llama_seq_id) cd_state.size()) {
            cd_state[seq_id].note_target(p, n, cd_model.window);
        }
    }

    static bool equal_depth_enabled() {
        static const bool on = [] {
            const char * e = getenv("LLAMA_SPEC_EQUAL_DEPTH");
            return e == nullptr || e[0] != '0';
        }();
        return on;
    }

    int peer_equal_depth_target(const common_speculative_draft_params_vec & dparams, int base_max) const {
        int target = base_max;
        for (const auto & dp : dparams) {
            if (!dp.drafting && dp.round_draft_len > 0) {
                target = std::max(target, std::min(dp.round_draft_len, params.n_max));
            }
        }
        return target;
    }

    int32_t defer_capacity() const {
        const int32_t draft_rows = std::max(this->params.n_max, (int32_t) n_seq);
        const int32_t decode_capacity = std::min(batch_capacity, ubatch_capacity);
        const int32_t cap_max = use_dev_h_nextn ? dev_ring_cap : defer_max;
        return std::min(cap_max, std::max(0, decode_capacity - draft_rows));
    }

    int32_t dev_carry_row(llama_seq_id seq_id) const {
        return dev_carry_base + seq_id;
    }

    bool reads_target_cache() const override { return is_mem_shared; }

    // rows that wait for the next draft ride along with its first decode, those of sequences that do not draft in this
    // round too. If that fails they are gone, and the draft context has a gap that nothing else would report. Set
    // before the rows leave their list, empty again once a decode has stored them
    std::vector<llama_seq_id> rows_riding;
    void rows_lost(std::vector<llama_seq_id> & seqs) override {
        seqs.insert(seqs.end(), rows_riding.begin(), rows_riding.end());
        rows_riding.clear();
    }

    void clear_defer() {
        defer.tok.clear();
        defer.pos.clear();
        defer.seq.clear();
        defer.embd.clear();
        defer_state_row.clear();
        dev_ring_mask = 0;
        defer_on_dev = false;
        defer_host_valid = true;
    }

    void ensure_dev_carry(llama_seq_id seq_id) {
        if (!use_dev_h_nextn || dev_carry_valid[seq_id]) {
            return;
        }
        GGML_ASSERT(llama_set_embeddings_nextn_rows(params.ctx_tgt, dev_carry_row(seq_id), 1, pending_h[seq_id].data()));
        dev_carry_valid[seq_id] = 1;
    }

    void ensure_host_carry(llama_seq_id seq_id) const {
        if (!use_dev_h_nextn || pending_h_host_valid[seq_id]) {
            return;
        }
        GGML_ASSERT(llama_get_embeddings_nextn_rows(params.ctx_tgt, dev_carry_row(seq_id), 1, pending_h[seq_id].data()));
        pending_h_host_valid[seq_id] = 1;
    }

    void ensure_host_defer() const {
        if (!use_dev_h_nextn || !defer_on_dev || defer_host_valid) {
            return;
        }
        const size_t n = defer.tok.size();
        defer.embd.resize(n * (size_t) n_embd);
        for (size_t i = 0; i < n;) {
            const int32_t row0 = defer_state_row[i];
            size_t j = i + 1;
            while (j < n && defer_state_row[j] == row0 + (int32_t) (j - i)) {
                ++j;
            }
            GGML_ASSERT(llama_get_embeddings_nextn_rows(params.ctx_tgt, row0, (int64_t) (j - i),
                    defer.embd.data() + i * (size_t) n_embd));
            i = j;
        }
        defer_host_valid = true;
    }

    bool alloc_dev_ring_rows(int32_t n_rows, std::vector<int32_t> & out_rows, bool & contiguous) {
        out_rows.resize((size_t) n_rows);
        if (n_rows <= 0) {
            contiguous = true;
            return true;
        }
        if (dev_ring_mask == 0 && n_rows <= dev_ring_cap) {
            dev_ring_mask = n_rows == 64 ? ~UINT64_C(0) : ((UINT64_C(1) << n_rows) - 1);
            for (int32_t i = 0; i < n_rows; ++i) {
                out_rows[(size_t) i] = dev_ring_base + i;
            }
            contiguous = true;
            return true;
        }
        contiguous = false;
        int32_t found = 0;
        for (int32_t i = 0; i < dev_ring_cap && found < n_rows; ++i) {
            const uint64_t bit = UINT64_C(1) << i;
            if ((dev_ring_mask & bit) == 0) {
                dev_ring_mask |= bit;
                out_rows[(size_t) found++] = dev_ring_base + i;
            }
        }
        return found == n_rows;
    }

    common_speculative_impl_draft_mtp(const common_params_speculative & params, uint32_t n_seq, bool adaptive = false)
        : common_speculative_impl(adaptive ? COMMON_SPECULATIVE_TYPE_DRAFT_MTP_ADAPTIVE : COMMON_SPECULATIVE_TYPE_DRAFT_MTP, n_seq, params.draft.n_max)
        , params(params.draft)
    {
        auto * ctx_tgt = this->params.ctx_tgt;
        auto * ctx_dft = this->params.ctx_dft;
        GGML_ASSERT(ctx_tgt && ctx_dft && "MTP requires ctx_tgt and ctx_dft to be set");

        n_embd = llama_model_n_embd_nextn(llama_get_model(ctx_dft));
        {
            prompt_len_hint.assign(n_seq, -1);
            prompt_skip_logged.assign(n_seq, 0);
            prompt_skipped_seq.assign(n_seq, 0);
            prompt_ingraph_logged.assign(n_seq, 0);
            // fork (Q4ARCH-G4): strict integer parse for LLAMA_MTP_PROMPT_KEEP (reject non-numeric loudly)
            const char * e = getenv("LLAMA_MTP_PROMPT_KEEP");
            prompt_keep = -1;
            if (e && *e) {
                char * end = nullptr;
                errno = 0;
                const long long v = std::strtoll(e, &end, 10);
                if (errno == ERANGE || end == e || *end != '\0' || v < -1 || v > INT32_MAX) {
                    LOG_ERR("%s: [MTPPROMPT] invalid LLAMA_MTP_PROMPT_KEEP='%s' (expected integer >= -1); disabling\n", __func__, e);
                } else {
                    prompt_keep = (int32_t) v;
                }
            }
            const char * ig = getenv("LLAMA_MTP_PROMPT_INGRAPH");
            bool ig_req = false;
            if (ig && *ig) {
                if (std::strcmp(ig, "1") == 0) {
                    ig_req = true;
                } else if (std::strcmp(ig, "0") != 0) {
                    LOG_ERR("%s: [MTPPROMPT] invalid LLAMA_MTP_PROMPT_INGRAPH='%s' (expected 0 or 1); disabling\n", __func__, ig);
                }
            }
            if (prompt_keep >= 0) {
                LOG_INF("%s: [MTPPROMPT] MTP prompt catch-up limited to the last %d prompt positions\n", __func__, prompt_keep);
            }
            if (ig_req) {
                if (prompt_keep < 0) {
                    LOG_WRN("%s: [MTPPROMPT] LLAMA_MTP_PROMPT_INGRAPH=1 requires LLAMA_MTP_PROMPT_KEEP >= 0; staying off\n", __func__);
                } else {
                    prompt_ingraph = true;
                }
            }
        }
        GGML_ASSERT(n_embd == llama_model_n_embd_nextn(llama_get_model(ctx_tgt)) &&
                "MTP input row width must match the target h_nextn width");
        n_mtp_layers = std::max(1, (int) llama_model_n_layer_nextn(llama_get_model(ctx_dft)));

        this->adaptive = adaptive;
        // n_cap/n_last are written by the shared draft loop in both modes
        n_cap.assign(n_seq, 0);
        n_own.assign(n_seq, 0);
        wc_prod.assign(n_seq, 1.0f);
        wc_cut.assign(n_seq, 0);
        n_last.assign(n_seq, 0);

        char arch_name[32] = {};
        const bool has_arch_name =
                llama_model_meta_val_str(llama_get_model(ctx_dft), "general.architecture", arch_name, sizeof(arch_name)) >= 0;
        head_confidence = common_speculative_mtp_head_confidence(this->params, has_arch_name ? arch_name : nullptr);

        SPC_TRC("%s", "adding speculative implementation 'draft-mtp'\n");
        SPC_TRC("- n_max=%d, n_min=%d, p_min=%.2f, n_embd=%d, backend_sampling=%d\n", this->params.n_max, this->params.n_min, this->params.p_min, n_embd, (int) this->params.backend_sampling);
        SPC_TRC("- gpu_layers=%d, cache_k=%s, cache_v=%s, ctx_tgt=%s, ctx_dft=%s, devices=[%s]\n",
                this->params.n_gpu_layers,
                common_speculative_kv_type_name(llama_get_kv_cache_type_k(ctx_dft)),
                common_speculative_kv_type_name(llama_get_kv_cache_type_v(ctx_dft)),
                ctx_tgt ? "yes" : "no",
                ctx_dft ? "yes" : "no",
                common_speculative_get_devices_str(this->params.devices).c_str());

        ubatch_capacity = (int32_t) llama_n_ubatch(ctx_dft);
        batch_capacity = std::min<int32_t>(llama_n_batch(ctx_dft), std::max<int32_t>(ubatch_capacity, n_seq * (this->params.n_max + 1)));
        const char * overlap = std::getenv("GGML_MTP_PREFILL_OVERLAP");
        prefill_overlap = overlap && std::strcmp(overlap, "1") == 0;
        const char * scratch = getenv("LLAMA_MTP_PREFILL_SCRATCH");
        prefill_overlap = prefill_overlap || (scratch && std::strcmp(scratch, "1") == 0);
        if (prefill_overlap) {
            SPC_INF("%s", "GGML_MTP_PREFILL_OVERLAP=1: coalescing target hidden-state reads\n");
        }
        batch = llama_batch_init(/*n_tokens=*/ batch_capacity, /*embd=*/ n_embd, /*n_seq_max=*/ 1);
        // llama_batch_init allocates only one of token/embd; MTP needs both.
        // TODO: fix, how to call without malloc
        batch.token = (llama_token *) malloc(sizeof(llama_token) * batch_capacity);

        smpls.resize(n_seq);
        for (auto & s : smpls) {
            common_params_sampling sparams;
            sparams.no_perf  = false;
            sparams.top_k    = 10;
            sparams.samplers = { COMMON_SAMPLER_TYPE_TOP_K };
            s.reset(common_sampler_init(llama_get_model(ctx_dft), sparams));
        }

        {
            // default on since PQ1 shipped (2026-09-10): LLAMA_SPEC_PQ=0 restores the id-match rule
            const char * env = getenv("LLAMA_SPEC_PQ");
            pq_enabled = env == nullptr || std::strcmp(env, "0") != 0;
            q_smpls.resize(n_seq);
            q_params.resize(n_seq);
            if (pq_enabled) {
                SPC_INF("%s", "exact p/q drafting enabled (default; LLAMA_SPEC_PQ=0 disables): draft tokens are sampled at the request's temperature and verified by rejection sampling\n");
                (void) common_sampler_q4s_dq_enabled();
            } else {
                SPC_INF("%s", "exact p/q drafting disabled (LLAMA_SPEC_PQ=0): drafts are verified by identity match\n");
            }
        }

        const char * qwen_chain = std::getenv("LLAMA_MTP_QWEN4EXP_CHAIN");
        const bool q4p_round = common_speculative_q4p_round_enabled();
        const bool qwen_chain_on = (qwen_chain && std::strcmp(qwen_chain, "1") == 0) ||
                (q4p_round && !(qwen_chain && std::strcmp(qwen_chain, "0") == 0));
        const bool is_qwen4exp = has_arch_name && llama_arch_graph_family(arch_name) == "qwen4exp";
        // the dense model and the one with experts (see llama_model::mtp_rounds): the same block around another feed-forward part
        const bool is_qwen35   = has_arch_name && (llama_arch_graph_family(arch_name) == "qwen35" ||
                (llama_arch_graph_family(arch_name) == "qwen35moe" && llama_model_mtp_rounds(llama_get_model(ctx_dft))));
        is_nemochonk           = has_arch_name && llama_arch_graph_family(arch_name) == "nemochonk";
        llama_mtp_set_confidence(ctx_dft, head_confidence);
        chain_qwen4exp = qwen_chain_on && is_qwen4exp;
        const bool chain_enabled = common_speculative_mtp_chain_enabled(this->params) || chain_qwen4exp;

        llama_set_embeddings_nextn(ctx_tgt, true, /*masked*/ false);
        llama_set_embeddings_nextn(ctx_dft, true, /*masked*/ true);

        is_mem_shared = llama_get_ctx_other(ctx_dft) == ctx_tgt;
        if (!is_mem_shared) {
            // process_range() leaves an image batch out of the draft cache: the text after it continues at the
            // target's positions, past the gap (an M-RoPE draft context accepts the jump already)
            llama_set_pos_jump_ok(ctx_dft, true);
        }
        same_position_draft = is_mem_shared && llama_model_uses_shared_position_draft(llama_get_model(ctx_dft));
        chain_heads   = n_mtp_layers > 1 && !is_mem_shared;
        chain_graph   = !head_confidence && !is_mem_shared && !chain_heads && chain_enabled &&
                (!chain_qwen4exp || (n_seq == 1 && this->params.n_max > 0 && this->params.n_max <= LLAMA_MTP_QWEN4EXP_CHAIN_MAX)) &&
                llama_model_supports_mtp_chain(llama_get_model(ctx_dft));

        // fork: Stage prompt hidden rows once, then feed the logical catch-up batch by backend copies.
        prefill_device = !is_mem_shared && !chain_heads && llama_mtp_prefill_init(ctx_tgt);
        handoff = !is_mem_shared && !chain_heads && !prefill_device && llama_mtp_handoff_init(ctx_tgt);
        if (prompt_ingraph) {
            // fork (Q4ARCH-G4): verify model/context eligibility for in-graph MTP prompt pass
            prompt_ingraph = !is_mem_shared && !chain_heads && llama_mtp_ingraph_can_use(ctx_tgt, ctx_dft);
            if (prompt_ingraph) {
                LOG_INF("%s: [MTP-INGRAPH] in-graph MTP prompt pass enabled (LLAMA_MTP_PROMPT_INGRAPH=1, keep=%d)\n",
                        __func__, prompt_keep);
            } else {
                LOG_WRN("%s: [MTP-INGRAPH] LLAMA_MTP_PROMPT_INGRAPH=1 ineligible for this model/context; falling back\n", __func__);
            }
        }
        prefill_overlap = prefill_overlap || prefill_device;
        if (prefill_device) {
            std::memset(batch.embd, 0, (size_t) batch_capacity * n_embd * sizeof(float));
        }

        batch_chain = common_batch(ctx_dft);
        {
            static const bool chain_h_dev_env = [] {
                const char * e = std::getenv("LLAMA_MTP_CHAIN_H_DEV");
                return e == nullptr || std::strcmp(e, "0") != 0;
            }();
            const bool win_h_dev_on = [] {
                const char * e = std::getenv("LLAMA_Q4S_WIN");
                return e != nullptr && (std::strcmp(e, "1") == 0 || std::strcmp(e, "check") == 0 || std::strcmp(e, "2") == 0);
            }();
            const int64_t tgt_n_seq_max = llama_n_seq_max(ctx_tgt);
            const bool want_dev_h = chain_h_dev_env && !is_mem_shared && !chain_heads && !prefill_device &&
                    ((is_qwen4exp && ((chain_qwen4exp && chain_graph && !handoff) || win_h_dev_on)) ||
                     (is_qwen35 && win_h_dev_on));
            const bool use_capped_h = want_dev_h && (handoff || !chain_graph);
            if (want_dev_h &&
                    (use_capped_h ? llama_set_embeddings_nextn_dev_cap(ctx_tgt, 64)
                                  : llama_set_embeddings_nextn_dev(ctx_tgt, true))) {
                if (llama_set_ctx_state_src(ctx_dft, ctx_tgt)) {
                    const int64_t batch_cap  = llama_h_nextn_dev_batch_cap(ctx_tgt);
                    const int64_t total_rows = llama_h_nextn_dev_rows(ctx_tgt);
                    const int64_t ring_base  = batch_cap + tgt_n_seq_max;
                    const int64_t ring_avail = total_rows - ring_base;
                    if (ring_avail >= defer_max) {
                        use_dev_h_nextn = true;
                        win_h_dev       = win_h_dev_on;
                        dev_carry_base  = (int32_t) batch_cap;
                        dev_ring_base   = (int32_t) ring_base;
                        dev_ring_cap    = (int32_t) std::min<int64_t>(ring_avail, 64);
                        dev_carry_valid.assign(n_seq, 0);
                        pending_h_host_valid.assign(n_seq, 1);
                        SPC_INF("[Q4S-WIN] %s MTP keeps target hidden states on device (zero-copy h_nextn_dev, batch_cap=%d, ring=%d rows, handoff=%d)\n",
                                is_qwen35 ? "Qwen3.5" : "Qwen4exp", dev_carry_base, dev_ring_cap, handoff ? 1 : 0);
                    } else {
                        llama_set_ctx_state_src(ctx_dft, nullptr);
                        llama_set_embeddings_nextn_dev(ctx_tgt, false);
                    }
                } else {
                    llama_set_embeddings_nextn_dev(ctx_tgt, false);
                }
            }
        }

        if (chain_enabled && !is_mem_shared && !chain_heads && !chain_graph) {
            SPC_WRN("%s", "chained MTP is not supported for this model; using sequential MTP\n");
        }

        // offload draft sampling to the backend (chained drafting outputs several
        // rows per sequence, which backend sampling does not support)
        backend_chains.assign(n_seq, nullptr);
        backend_top_k.assign(n_seq, 0);
        backend_failed.assign(n_seq, 0);
        const auto & dqk = dqk_cfg();
        if (this->params.backend_sampling && !chain_graph) {
            const int32_t init_k = (dqk.enabled && !dqk.auto_req) ? dqk_clamp_vocab(dqk.fixed_k) : 10;
            bool any_attached = false;
            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                if (ensure_backend_top_k(seq_id, init_k)) {
                    any_attached = true;
                }
            }
            if (dqk.enabled && !dqk.auto_req && any_attached) {
                dqk_log_engaged_once(init_k);
            }
        }

        // draft all n_max tokens with one chained decode (in-graph argmax
        // feeds each next step); replaces n_max sequential draft decodes
        if (chain_graph) {
            // the chain decode absorbs the deferred catch-up rows, one eval per round
            defer_enabled = true;
            if (chain_qwen4exp) {
                SPC_INF("%s", "Qwen4exp bounded MTP chain graph enabled (LLAMA_MTP_QWEN4EXP_CHAIN)\n");
            }

            const char * env_s = getenv("LLAMA_SPEC_CHAIN_SAMPLED");
            const bool sampled_on = (env_s != nullptr && std::strcmp(env_s, "0") != 0) ||
                    (q4p_round && chain_qwen4exp && !(env_s != nullptr && std::strcmp(env_s, "0") == 0));
            if (sampled_on) {
                if (pq_enabled) {
                    chain_sampled = true;
                    chain_rng.resize(n_seq);
                    if (chain_qwen4exp) {
                        chain_rng_qwen.resize(n_seq);
                    }
                    chain_rng_seeded.assign(n_seq, 0);
                    SPC_INF("sampled draft chain enabled (LLAMA_SPEC_CHAIN_SAMPLED): steps draw in-graph over top_k <= %d, "
                            "the host re-derives each step\n", LLAMA_MTP_CHAIN_TOP_K_MAX);
                    if (dqk.enabled && !dqk.auto_req && chain_qwen4exp && this->params.backend_sampling) {
                        dqk_log_engaged_once(dqk_clamp_vocab(dqk.fixed_k));
                    }
                } else {
                    SPC_WRN("%s", "LLAMA_SPEC_CHAIN_SAMPLED needs exact p/q drafting (LLAMA_SPEC_PQ=0 is set); the chain stays argmax\n");
                }
            }
            if (q4p_round && chain_qwen4exp) {
                SPC_INF("[Q4P_ROUND] engaged: qwen4exp single-graph MTP chain (sampled=%d, h_dev=%d, n_max=%d)\n",
                        chain_sampled ? 1 : 0, use_dev_h_nextn ? 1 : 0, this->params.n_max);
            }
        }

        batch_draft = !head_confidence && common_speculative_mtp_batch_draft_enabled() &&
                n_seq > 1 && !is_mem_shared && !chain_heads && !chain_qwen4exp &&
                llama_supports_mtp_batch_draft(ctx_dft);
        if (batch_draft) {
            if (chain_rng.size() < n_seq) {
                chain_rng.resize(n_seq);
            }
            if (chain_rng_seeded.size() < n_seq) {
                chain_rng_seeded.assign(n_seq, 0);
            }
            LOG_INF("%s: [MTP-BATCH] batched multi-slot MTP drafting enabled (LLAMA_MTP_BATCH_DRAFT=1, n_seq=%u)\n",
                    __func__, n_seq);
        }

        // [DRAFTFAST] LLAMA_SPEC_DEFER_CATCHUP=1: the sequential drafter also absorbs the verified catch-up rows
        // into its first draft decode, the way the chain decode does: one helper decode (and one helper graph
        // build) fewer per round. The first draft batch changes shape, so the draft's own numbers can move by
        // rounding; the verifier still checks every draft token against the target, so the output distribution
        // is unchanged. Off by default except on Nano (LLAMA_NANO_FUSE_DRAFT0=0 or LLAMA_DEFAULTS=legacy off).
        if (!chain_graph && !is_mem_shared && !chain_heads) {
            const char * env_d = getenv("LLAMA_SPEC_DEFER_CATCHUP");
            if (env_d != nullptr && atoi(env_d) != 0) {
                defer_enabled = true;
                SPC_INF("%s", "sequential MTP: catch-up rows ride along with the first draft decode (LLAMA_SPEC_DEFER_CATCHUP)\n");
            } else if (win_h_dev && use_dev_h_nextn && n_seq == 1) {
                const char * env_wd = getenv("LLAMA_Q4S_WIN_DEFER");
                if (env_wd != nullptr && std::strcmp(env_wd, "1") == 0) {
                    win_defer     = true;
                    defer_enabled = true;
                    SPC_INF("%s", "[Q4S-WIN] fused catch-up + step-0 GPU draft active (LLAMA_Q4S_WIN_DEFER=1)\n");
                }
            }
        }

        // LLAMA_GEMMA4_DEVICE_FEEDBACK=1 (default off): the Gemma 4 assistant (same-position drafting) keeps its own
        // hidden row on the card between draft steps. One user only; the context checks the card/KV/graph side.
        const char * gemma_fb_env = getenv("LLAMA_GEMMA4_DEVICE_FEEDBACK");
        const bool gemma_fb = same_position_draft && gemma_fb_env != nullptr && std::strcmp(gemma_fb_env, "1") == 0;
        if (is_nemochonk && !chain_graph && !is_mem_shared && !chain_heads) {
            // Check GPU draft-ahead first so <=160K 1-slot 24GB keeps draft-ahead when enabled.
            draft_ahead_on = !head_confidence && !mtp_pipe && n_seq == 1 &&
                    llama_mtp_ahead_init(ctx_dft, ctx_tgt);
            const char * fuse_env = getenv("LLAMA_NANO_FUSE_DRAFT0");
            const char * defer_env = getenv("LLAMA_SPEC_DEFER_CATCHUP");
            const char * def_env   = getenv("LLAMA_DEFAULTS");
            const bool legacy_off  = def_env != nullptr && std::strcmp(def_env, "legacy") == 0 &&
                    !(fuse_env != nullptr && std::strcmp(fuse_env, "1") == 0);
            const bool explicitly_off = (fuse_env != nullptr && (std::strcmp(fuse_env, "0") == 0 || std::strcmp(fuse_env, "off") == 0)) ||
                    (defer_env != nullptr && std::strcmp(defer_env, "0") == 0) || legacy_off;
            if (!draft_ahead_on && !explicitly_off) {
                nano_fuse_draft0 = true;
                defer_enabled    = true;
                device_feedback  = (n_seq == 1) && llama_mtp_device_feedback_init(ctx_dft);
                SPC_INF("[NANO-FUSE-DRAFT0] engaged: fused catch-up + draft-0 single-launch MTP active "
                        "(n_seq=%u, device_feedback=%d, LLAMA_NANO_FUSE_DRAFT0=0 disables)\n",
                        n_seq, device_feedback ? 1 : 0);
            }
        } else {
            device_feedback = n_seq == 1 && !chain_heads && !chain_graph && (!defer_enabled || win_defer) &&
                (!same_position_draft || gemma_fb) && llama_mtp_device_feedback_init(ctx_dft);
            if (win_defer && !device_feedback) {
                win_defer     = false;
                defer_enabled = false;
            }
            if (device_feedback && !same_position_draft) {
                SPC_INF("%s", "sequential MTP: helper hidden feedback stays on device (LLAMA_MTP_DEVICE_FEEDBACK)\n");
            } else if (gemma_fb && !device_feedback) {
                SPC_INF("%s", "[GEMMA4-FB] not engaged: the assistant context is not eligible (needs one user, one GPU, masked nextn rows); host path\n");
            }
            mtp_pipe = device_feedback && !same_position_draft && llama_mtp_pipe_init(ctx_dft);
            if (mtp_pipe) {
                SPC_INF("%s", "sequential MTP: next guess step queued before its token is drawn (LLAMA_MTP_PIPELINE)\n");
            }
            draft_ahead_on = !is_mem_shared && !chain_heads && !chain_graph && !head_confidence &&
                    !mtp_pipe && !device_feedback && n_seq == 1 &&
                    llama_mtp_ahead_init(ctx_dft, ctx_tgt);
        }

        if (chain_heads) {
            this->params.n_max = std::min(this->params.n_max, n_mtp_layers);

            chain_h.assign(n_seq, {});
            for (auto & c : chain_h) {
                c.reserve((size_t) (this->params.n_max + 1) * n_embd);
            }
        }
        this->n_max = this->params.n_max;

        if (common_spec_xbyte_cfg::get().on) {
            xbyte = n_seq == 1 && this->params.n_max > 0;
            if (xbyte) {
                xb.assign(n_seq, common_spec_xbyte());
                LOG_INF("%s: [XBYTE] cost-aware draft depth on: depth 0..%d per round from measured expert bytes per verify row, "
                        "round wall and acceptance (LLAMA_SPEC_XBYTE=1; cache row counters %s)\n", __func__, this->params.n_max,
                        llama_moe_cache_xbyte_row_stats(this->params.ctx_tgt, nullptr, nullptr, nullptr, 1) ? "on" : "unavailable: time-only fit");
            } else {
                LOG_WRN("%s: [XBYTE] off: needs one sequence (-np 1) and a draft depth > 0\n", __func__);
            }
        }

        d16 = common_spec_deep16_cfg::from_env();
        if (d16.bad) {
            SPC_WRN("%s", "[DEEP16] LLAMA_SPEC_DEEP16_BASE / _MIN malformed (base 1..14, min 0..15): DEEP16 off\n");
        } else if (d16.on) {
            d16_cap.assign(n_seq, 0);
            d16_deep.assign(n_seq, 0);
            d16_est.assign(n_seq, common_spec_deep16_est());
            SPC_WRN("[DEEP16] on: base depth %d, deep cap %d (--spec-draft-n-max), min est %.2f\n",
                    d16.base, std::min(this->params.n_max, (int) common_spec_deep16_cfg::MAX_DRAFTS), (double) d16.min);
            if (this->params.n_max <= d16.base) {
                SPC_WRN("[DEEP16] no deep pass possible: --spec-draft-n-max %d <= base %d (set it to 8..15)\n",
                        this->params.n_max, d16.base);
            }
        }

        if (adaptive) {
            if (this->params.n_min_adaptive < 1 || this->params.n_min_adaptive > this->params.n_max) {
                GGML_ABORT("%s: invalid adaptive draft range: n_min_adaptive=%d, n_max=%d (n_min_adaptive must be in [1, n_max])",
                        __func__, this->params.n_min_adaptive, this->params.n_max);
            }

            adaptive_ctrl.assign(n_seq, common_speculative_adaptive());
            pos_gate.assign(n_seq, common_speculative_posgate());
            tpm.assign(n_seq, common_speculative_tpm());
            for (uint32_t s = 0; s < n_seq; ++s) {
                // start at the floor max(1, n_min_adaptive), bounded by n_max;
                // the controller climbs from there once acceptance feedback arrives
                adaptive_ctrl[s].reset(ctrl_n_max(), this->params.n_min_adaptive);
            }
            SPC_TRC("%s", "adaptive draft depth enabled (draft-mtp-adaptive)\n");
            if (n_seq == 1 && weak_cut_enabled()) {
                LOG_INF("%s: weak-block cut on: one-sequence rounds with cap >= 5 draft 2 fewer when the top-1 product at "
                        "positions 0-2 < %.2f (LLAMA_SPEC_WEAK_CUT=1, opt-in)\n", __func__, (double) weak_cut_tau());
            }

            if (this->params.depth_policy == "cdepth") {
                std::string err;
                bool ok;
                if (this->params.depth_model.empty()) {
                    std::istringstream builtin(common_speculative_cdepth_builtin_text());
                    ok = cd_model.parse(builtin, err);
                } else {
                    ok = cd_model.load(this->params.depth_model, err);
                }
                if (!ok) {
                    GGML_ABORT("%s: --spec-depth-policy cdepth: bad model (%s): %s", __func__,
                            this->params.depth_model.empty() ? "built-in" : this->params.depth_model.c_str(), err.c_str());
                }
                cdepth = true;
                cd_state.assign(n_seq, common_speculative_cdepth_state());
                LOG_INF("%s: CDEPTH depth policy on: draft %d..%d tokens per round, window %d, stages %zu, theta x%.2f, model %s\n",
                        __func__, this->params.n_min_adaptive, this->params.n_max, cd_model.window, cd_model.coef.size(),
                        (double) this->params.depth_theta,
                        this->params.depth_model.empty() ? "built-in" : this->params.depth_model.c_str());
            }
        }

        pending_h.assign(n_seq, std::vector<float>(n_embd, 0.0f));

        {
            ps_req.assign(n_seq, common_q4s_pipestop::stats{});
            const auto & pc = common_q4s_pipestop::cfg();
            if (pc.invalid) {
                SPC_WRN("%s", "LLAMA_Q4S_PIPESTOP value ignored (expected 0 = off, 1 = default 0.35, or threshold in (0, 1))\n");
            }
            rc.on = common_spec_row_cost::enabled() && adaptive && !cdepth && !chain_heads && !same_position_draft && !is_mem_shared &&
                    equal_depth_enabled();
            if (rc.on) {
                rc.g.init(n_seq);
                rc.solo_n_max = this->params.n_max_solo;
                LOG_INF("[ROW_COST] engaged: with 2 or more users drafting, depth 1..%d from the measured time of a round at "
                        "each depth, start %d\n", this->params.n_max, this->params.n_min_adaptive > 0 ? this->params.n_min_adaptive : 3);
            } else if (common_spec_row_cost::enabled()) {
                LOG_WRN("[ROW_COST] LLAMA_SPEC_ROW_COST has no effect on this drafter, its depth stays as it is\n");
            }
            users_cap = common_spec_users_depth::configure(
                    !params.has_dft() && llama_model_n_layer_nextn(llama_get_model(ctx_tgt)) > 0,
                    (params.user_set & COMMON_PARAMS_SPECULATIVE_USER_DRAFT_N_MAX) != 0, ggml_defaults_legacy(),
                    std::getenv("LLAMA_SPEC_USERS_DEPTH"), adaptive ? this->params.n_min_adaptive : 0);
            users_held.assign(n_seq, 0);
            if (users_cap > 0 && n_seq > 1 && !rc.on) {
                LOG_INF("[USERS_DEPTH] engaged: 2 or more users drafting in a round draft at most %d tokens each "
                        "(LLAMA_SPEC_USERS_DEPTH=0 turns it off)\n", users_cap);
            }
            pipestop_on = pc.on && !chain_heads && !same_position_draft && !is_mem_shared;
            if (pipestop_on) {
                const int eff_nmin = std::min(pc.n_min, std::max(1, this->params.n_max));
                const int vg_on = llama_context_vgraph_enabled(ctx_tgt) ? 1 : 0;
                LOG_INF("[Q4S-PIPESTOP] engaged: thr=%.3f surv=%.3f mu_thr=%.3f mu_surv=%.3f n_min=%d n_max=%d pipe=%d feedback=%d chain=%d vgraph=%d\n",
                        (double) pc.thr_step, (double) pc.thr_surv, (double) pc.mu_thr_step, (double) pc.mu_thr_surv,
                        eff_nmin, this->params.n_max, (int) mtp_pipe, (int) device_feedback, (int) chain_graph, vg_on);
            }
        }

        i_last.assign(n_seq, -1);
        i_batch_beg.assign(n_seq, -1);
        i_batch_end.assign(n_seq, -1);

        verify_h_beg.assign(n_seq, 0);
        verify_h_rows.assign(n_seq, 0);
        verify_h_on_dev.assign(n_seq, 0);
        verify_h_col_override.assign(n_seq, -1);

        if (d16.on && (chain_graph || chain_heads || same_position_draft || cdepth || pipestop_on)) {
            // [DEEP16] only the sequential one-head drafter takes the deep pass: turn it off (and restore the controller ceiling)
            SPC_WRN("[DEEP16] never engages in this mode (chain=%d heads=%d same_pos=%d cdepth=%d pipestop=%d): DEEP16 off\n",
                    (int) chain_graph, (int) chain_heads, (int) same_position_draft, (int) cdepth, (int) pipestop_on);
            d16.on = false;
            for (auto & c : adaptive_ctrl) {
                c.reset(this->params.n_max, this->params.n_min_adaptive);
            }
        } else if (d16.on) {
            if (d16.min > (float) d16.base) {
                SPC_WRN("[DEEP16] min est %.2f > base %d: the estimate cannot reach it, no round goes deep\n", (double) d16.min, d16.base);
            }
            if (!adaptive && d16.base < this->params.n_min) {
                SPC_WRN("[DEEP16] base %d < --spec-draft-n-min %d with fixed depth: rounds stopped at the base are dropped\n",
                        d16.base, this->params.n_min);
            }
        }
    }

    ~common_speculative_impl_draft_mtp() override {
        if (chain_sampled || chain_st.rounds > 0) {
            chain_log_stats();
        }
        if (pipestop_on && ps_total.rounds > 0) {
            LOG_INF("[Q4S-PIPESTOP] summary: rounds=%" PRIu64 " mean_kept=%.2f stops(cap=%" PRIu64 " step=%" PRIu64 " surv=%" PRIu64 " both=%" PRIu64 " other=%" PRIu64 ") wasted_preq=%" PRIu64 "\n",
                    ps_total.rounds, (double) ps_total.steps_kept / (double) ps_total.rounds,
                    ps_total.stop_cap, ps_total.stop_step, ps_total.stop_surv, ps_total.stop_both, ps_total.stop_other, ps_total.wasted_preq);
        }
        if (d16.on && n_d16_checks > 0) {
            LOG_WRN("[DEEP16] summary: rounds at base depth %d = %" PRIu64 ", deep = %" PRIu64 " (%.1f%%), deep drafted %.2f / accepted %.2f per round\n",
                    d16.base, n_d16_checks, n_d16_deep, 100.0 * (double) n_d16_deep / (double) n_d16_checks,
                    n_d16_scored ? (double) n_d16_deep_drafted / (double) n_d16_scored : 0.0,
                    n_d16_scored ? (double) n_d16_deep_acc / (double) n_d16_scored : 0.0);
        }

        auto * ctx_dft = this->params.ctx_dft;
        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) backend_chains.size(); ++seq_id) {
            if (backend_chains[seq_id] == nullptr) {
                continue;
            }
            if (ctx_dft) {
                llama_set_sampler(ctx_dft, seq_id, nullptr);
            }
            llama_sampler_free(backend_chains[seq_id]);
        }
        backend_chains.clear();

        if (batch.token != nullptr) {
            free(batch.token);
            batch.token = nullptr;
        }
        llama_batch_free(batch);
    }

    // decode deferred catch-up rows standalone (no logits); used when no draft decode
    // follows to absorb them
    bool flush_deferred() {
        if (defer.tok.empty()) {
            return true;
        }

        // defer only ever grows on the !is_mem_shared path (deferral requires
        // chain_graph, which requires !is_mem_shared). Keep that invariant local:
        // the trim below on shared memory would delete target KV.
        GGML_ASSERT(!is_mem_shared);

        rows_riding = defer.seq;

        auto * ctx_dft = this->params.ctx_dft;
        const size_t row_bytes = (size_t) n_embd * sizeof(float);

        // The draft KV can retain cells from a position rewind (context shift,
        // rollback, or a new prompt) for a sequence that had no rows in the last
        // process() batch, so its stale cells were not trimmed there. Drop them
        // here, keyed on the flush batch's own per-seq positions, before decode,
        // or the position consistency check (X < Y) fails.
        auto * mem_dft = llama_get_memory(ctx_dft);
        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            llama_pos pos_min = -1;
            for (size_t k = 0; k < defer.pos.size(); ++k) {
                if (defer.seq[k] == seq_id) {
                    pos_min = pos_min < 0 ? defer.pos[k] : std::min(pos_min, defer.pos[k]);
                }
            }
            if (pos_min < 0) {
                continue;
            }
            // In the normal flow the flush rows start right past the draft KV max,
            // so an overlap means a stale-state producer this trim is papering over.
            // Log it: a silently firing trim leaves no forensic signal.
            const llama_pos pos_max_pre = llama_memory_seq_pos_max(mem_dft, seq_id);
            if (pos_max_pre >= pos_min) {
                SPC_WRN("stale draft KV for seq %d at deferred flush: pos_max %d >= flush start %d, trimming\n",
                        (int) seq_id, (int) pos_max_pre, (int) pos_min);
            }
            if (!llama_memory_seq_rm(mem_dft, seq_id, pos_min, -1)) {
                SPC_ERR("failed to trim draft memory for sequence %d at deferred flush\n", (int) seq_id);
                return false;
            }
        }

        // fork: Restoring several sequences can exceed one decode batch's deferred-row capacity.
        const size_t capacity = std::min(batch_capacity, ubatch_capacity);
        for (size_t k0 = 0; k0 < defer.tok.size(); k0 += capacity) {
            const size_t end = std::min(k0 + capacity, defer.tok.size());
            if (use_dev_h_nextn && defer_on_dev) {
                batch_chain.clear();
                for (size_t k = k0; k < end; ++k) {
                    const int32_t idx = batch_chain.add(defer.tok[k], defer.pos[k], defer.seq[k], false);
                    batch_chain.set_embd_state_row(idx, defer_state_row[k]);
                }
                const int32_t rc = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch_chain.get());
                if (rc != 0) {
                    SPC_ERR("llama_process(ctx_dft) device deferred flush failed rc=%d\n", (int) rc);
                    return false;
                }
            } else {
                ensure_host_defer();
                common_batch_clear(batch);
                for (size_t k = k0; k < end; ++k) {
                    common_batch_add(batch, defer.tok[k], defer.pos[k], { defer.seq[k] }, false);
                    std::memcpy(batch.embd + (size_t) (batch.n_tokens - 1) * n_embd, defer.embd.data() + k * (size_t) n_embd, row_bytes);
                }
                const int32_t rc = llama_decode(ctx_dft, batch);
                if (rc != 0) {
                    SPC_ERR("llama_decode(ctx_dft) deferred flush failed rc=%d\n", (int) rc);
                    return false;
                }
            }
        }
        clear_defer();
        rows_riding.clear();
        return true;
    }

    // drop deferred rows of seq_id with pos >= pos_from; returns true if any dropped
    bool drop_deferred_from(llama_seq_id seq_id, llama_pos pos_from) {
        const size_t row_bytes = (size_t) n_embd * sizeof(float);

        size_t w = 0;
        for (size_t k = 0; k < defer.tok.size(); ++k) {
            if (defer.seq[k] == seq_id && defer.pos[k] >= pos_from) {
                if (k < defer_state_row.size() && defer_state_row[k] >= dev_ring_base) {
                    const int32_t slot = defer_state_row[k] - dev_ring_base;
                    if (slot >= 0 && slot < dev_ring_cap) {
                        dev_ring_mask &= ~(UINT64_C(1) << slot);
                    }
                }
                continue;
            }
            if (w != k) {
                defer.tok[w] = defer.tok[k];
                defer.pos[w] = defer.pos[k];
                defer.seq[w] = defer.seq[k];
                if (defer_host_valid && k * (size_t) n_embd + n_embd <= defer.embd.size()) {
                    std::memmove(defer.embd.data() + w * (size_t) n_embd,
                                 defer.embd.data() + k * (size_t) n_embd, row_bytes);
                }
                if (w < defer_state_row.size() && k < defer_state_row.size()) {
                    defer_state_row[w] = defer_state_row[k];
                }
            }
            w++;
        }

        const bool dropped = w < defer.tok.size();
        defer.tok.resize(w);
        defer.pos.resize(w);
        defer.seq.resize(w);
        if (defer_host_valid) {
            defer.embd.resize(w * (size_t) n_embd);
        }
        if (!defer_state_row.empty()) {
            defer_state_row.resize(w);
        }
        if (w == 0) {
            clear_defer();
        }

        return dropped;
    }

    size_t get_state_size(llama_seq_id seq_id) const override {
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
            return 0;
        }
        const size_t header = 8 * sizeof(uint32_t);
        if (n_embd <= 0 || (size_t) n_embd > (SIZE_MAX - header) / sizeof(float)) {
            return SIZE_MAX;
        }
        const size_t row = (size_t) n_embd * sizeof(float);
        if (row > SIZE_MAX - sizeof(llama_token) - sizeof(llama_pos)) {
            return SIZE_MAX;
        }
        const size_t stride = sizeof(llama_token) + sizeof(llama_pos) + row;
        const size_t count = std::count(defer.seq.begin(), defer.seq.end(), seq_id);
        if (count > UINT32_MAX || count > (SIZE_MAX - header - row) / stride) {
            return SIZE_MAX;
        }
        return header + row + count * stride;
    }

    bool get_state(llama_seq_id seq_id, std::vector<uint8_t> & data) const override {
        const size_t bytes = get_state_size(seq_id);
        if (bytes == 0 || bytes == SIZE_MAX) {
            return false;
        }
        ensure_host_carry(seq_id);
        ensure_host_defer();

        uint32_t n_defer = 0;
        for (const auto s : defer.seq) {
            n_defer += s == seq_id;
        }
        const common_speculative_adaptive ctrl = adaptive ? adaptive_ctrl[seq_id] : common_speculative_adaptive();
        const uint32_t header[] = {
            0x3150544d, (uint32_t) n_embd, n_defer,
            (uint32_t) ctrl.n_cur, (uint32_t) ctrl.n_climb, (uint32_t) ctrl.n_drop,
            (uint32_t) n_last[seq_id], (adaptive ? 1u : 0u) | (defer_enabled ? 2u : 0u),
        };
        const size_t row_bytes = (size_t) n_embd * sizeof(float);
        data.resize(bytes);
        size_t off = 0;
        auto put = [&](const void * src, size_t n) {
            std::memcpy(data.data() + off, src, n);
            off += n;
        };
        put(header, sizeof(header));
        put(pending_h[seq_id].data(), row_bytes);
        // Keep deferred rows separate from KV so restoring preserves the next decode's batch shape.
        for (size_t k = 0; k < defer.seq.size(); ++k) {
            if (defer.seq[k] == seq_id) {
                put(&defer.tok[k], sizeof(llama_token));
                put(&defer.pos[k], sizeof(llama_pos));
                put(defer.embd.data() + k * (size_t) n_embd, row_bytes);
            }
        }
        return true;
    }

    void set_state(llama_seq_id seq_id, const std::vector<uint8_t> & data) override {
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
            return;
        }
        uint32_t header[8];
        if (data.size() < sizeof(header)) {
            return;
        }
        std::memcpy(header, data.data(), sizeof(header));
        const uint32_t flags = (adaptive ? 1u : 0u) | (defer_enabled ? 2u : 0u);
        const size_t row_bytes = (size_t) n_embd * sizeof(float);
        const size_t retained = std::count_if(defer.seq.begin(), defer.seq.end(), [seq_id](llama_seq_id id) { return id != seq_id; });
        // Each restored sequence may carry a full deferred tail; flush_deferred splits the combined rows.
        if (retained + header[2] > (size_t) n_seq * defer_max) {
            return;
        }
        if (header[0] != 0x3150544d || header[1] != (uint32_t) n_embd || header[2] > (uint32_t) defer_max || header[7] != flags ||
                header[6] > (uint32_t) params.n_max ||
                data.size() != sizeof(header) + row_bytes + header[2] * (sizeof(llama_token) + sizeof(llama_pos) + row_bytes)) {
            return;
        }
        const uint32_t cap = std::max(1, params.n_max);
        const uint32_t floor = std::min<uint32_t>(std::max(1, params.n_min_adaptive), cap);
        if (adaptive && (header[3] < floor || header[3] > cap ||
                header[4] >= (uint32_t) common_speculative_adaptive::climb_threshold(header[3]) ||
                header[5] >= (uint32_t) common_speculative_adaptive::drop_pressure(header[3]))) {
            return;
        }
        if ((!adaptive && (header[3] || header[4] || header[5])) || (!defer_enabled && header[2])) {
            return;
        }

        // Validate the complete snapshot before changing this sequence or its deferred rows.
        size_t off = sizeof(header) + row_bytes;
        auto finite_row = [&](size_t start) {
            for (int32_t i = 0; i < n_embd; ++i) {
                float value;
                std::memcpy(&value, data.data() + start + (size_t) i*sizeof(value), sizeof(value));
                if (!std::isfinite(value)) { return false; }
            }
            return true;
        };
        if (!finite_row(sizeof(header))) { return; }
        llama_pos prev_pos = -1;
        const int32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(llama_get_model(params.ctx_dft)));
        for (uint32_t i = 0; i < header[2]; ++i) {
            llama_token tok;
            llama_pos pos;
            std::memcpy(&tok, data.data() + off, sizeof(tok));
            std::memcpy(&pos, data.data() + off + sizeof(tok), sizeof(pos));
            if (tok < 0 || tok >= n_vocab || pos < 0 || (uint32_t) pos >= llama_n_ctx(params.ctx_dft) ||
                    (i > 0 && pos != prev_pos + 1) || !finite_row(off + sizeof(tok) + sizeof(pos))) {
                return;
            }
            prev_pos = pos;
            off += sizeof(tok) + sizeof(pos) + row_bytes;
        }

        ensure_host_defer();
        defer_on_dev = false;
        defer_state_row.clear();
        dev_ring_mask = 0;

        drop_deferred_from(seq_id, 0);
        if (draft_ahead_on) {
            draft_ahead_invalidate(GGML_MTP_AHEAD_MISS_KV_DRIFT);
            ahead_fallback.clear();
        }
        llama_mtp_prefill_reset(params.ctx_tgt, seq_id);
        std::memcpy(pending_h[seq_id].data(), data.data() + sizeof(header), row_bytes);
        if (use_dev_h_nextn) {
            dev_carry_valid[seq_id] = 0;
            pending_h_host_valid[seq_id] = 1;
        }
        if (adaptive) {
            adaptive_ctrl[seq_id].n_cur   = header[3];
            adaptive_ctrl[seq_id].n_climb = header[4];
            adaptive_ctrl[seq_id].n_drop  = header[5];
        }
        n_last[seq_id] = header[6];
        verify_h_beg[seq_id] = 0;
        verify_h_rows[seq_id] = 0;
        verify_h_col_override[seq_id] = -1;

        off = sizeof(header) + row_bytes;
        for (uint32_t i = 0; i < header[2]; ++i) {
            llama_token tok;
            llama_pos pos;
            std::memcpy(&tok, data.data() + off, sizeof(tok));
            off += sizeof(tok);
            std::memcpy(&pos, data.data() + off, sizeof(pos));
            off += sizeof(pos);
            defer.tok.push_back(tok);
            defer.pos.push_back(pos);
            defer.seq.push_back(seq_id);
            const size_t k = defer.embd.size();
            defer.embd.resize(k + n_embd);
            std::memcpy(defer.embd.data() + k, data.data() + off, row_bytes);
            off += row_bytes;
        }
    }

    bool get_resume_state(llama_seq_id seq_id, std::vector<uint8_t> & data) const override {
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq || n_embd <= 0 || n_embd > 65536) { return false; }
        ensure_host_carry(seq_id);
        ensure_host_defer();
        uint32_t n_rows = 0;
        for (auto seq : defer.seq) { n_rows += seq == seq_id; }
        if (n_rows > defer_max) { return false; }
        const uint32_t hdr[] = { 0x4d545052, 1, (uint32_t) n_embd, (uint32_t) n_mtp_layers, n_rows };
        const size_t row_bytes = (size_t) n_embd * sizeof(float);
        data.resize(sizeof(hdr) + row_bytes + n_rows * (sizeof(llama_token) + sizeof(llama_pos) + row_bytes));
        uint8_t * out = data.data();
        auto put = [&](const void * src, size_t n) { std::memcpy(out, src, n); out += n; };
        put(hdr, sizeof(hdr));
        put(pending_h[seq_id].data(), row_bytes);
        for (size_t i = 0; i < defer.seq.size(); ++i) {
            if (defer.seq[i] != seq_id) { continue; }
            put(&defer.tok[i], sizeof(llama_token));
            put(&defer.pos[i], sizeof(llama_pos));
            put(defer.embd.data() + i * n_embd, row_bytes);
        }
        return true;
    }

    bool set_resume_state(llama_seq_id seq_id, const std::vector<uint8_t> & data) override {
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) { return false; }
        ensure_host_defer();
        defer_on_dev = false;
        defer_state_row.clear();
        dev_ring_mask = 0;
        if (data.empty()) {
            if (draft_ahead_on) {
                draft_ahead_invalidate(GGML_MTP_AHEAD_MISS_KV_DRIFT);
                ahead_fallback.clear();
            }
            std::fill(pending_h[seq_id].begin(), pending_h[seq_id].end(), 0.0f);
            if (use_dev_h_nextn) {
                dev_carry_valid[seq_id] = 0;
                pending_h_host_valid[seq_id] = 1;
            }
            drop_deferred_from(seq_id, 0);
            verify_h_rows[seq_id] = 0;
            verify_h_beg[seq_id] = -1;
            verify_h_col_override[seq_id] = -1;
            return true;
        }
        if (data.size() < 5 * sizeof(uint32_t)) { return false; }
        uint32_t hdr[5];
        std::memcpy(hdr, data.data(), sizeof(hdr));
        if (hdr[0] != 0x4d545052 || hdr[1] != 1 || hdr[2] != (uint32_t) n_embd ||
                hdr[3] != (uint32_t) n_mtp_layers || hdr[4] > defer_max || n_embd <= 0 || n_embd > 65536) { return false; }
        const size_t row_bytes = (size_t) n_embd * sizeof(float);
        const size_t row_size = sizeof(llama_token) + sizeof(llama_pos) + row_bytes;
        if (data.size() != sizeof(hdr) + row_bytes + hdr[4] * row_size) { return false; }
        size_t other_rows = 0;
        for (auto seq : defer.seq) { other_rows += seq != seq_id; }
        if (other_rows > defer_max || hdr[4] > defer_max - other_rows ||
                other_rows + hdr[4] > (size_t) std::min(batch_capacity, ubatch_capacity)) { return false; }
        // Validate every row before mutating the live carryover.
        for (uint32_t i = 0; i < hdr[4]; ++i) {
            const uint8_t * row = data.data() + sizeof(hdr) + row_bytes + i * row_size;
            llama_token tok; llama_pos pos;
            std::memcpy(&tok, row, sizeof(tok));
            std::memcpy(&pos, row + sizeof(tok), sizeof(pos));
            if (tok < 0 || tok >= llama_vocab_n_tokens(llama_model_get_vocab(llama_get_model(params.ctx_dft))) || pos < 0) { return false; }
        }
        drop_deferred_from(seq_id, 0);
        if (draft_ahead_on) {
            draft_ahead_invalidate(GGML_MTP_AHEAD_MISS_KV_DRIFT);
            ahead_fallback.clear();
        }
        const size_t k0 = defer.tok.size();
        defer.tok.resize(k0 + hdr[4]); defer.pos.resize(k0 + hdr[4]); defer.seq.resize(k0 + hdr[4]);
        defer.embd.resize((k0 + hdr[4]) * (size_t) n_embd);
        std::memcpy(pending_h[seq_id].data(), data.data() + sizeof(hdr), row_bytes);
        if (use_dev_h_nextn) {
            dev_carry_valid[seq_id] = 0;
            pending_h_host_valid[seq_id] = 1;
        }
        for (uint32_t i = 0; i < hdr[4]; ++i) {
            const uint8_t * row = data.data() + sizeof(hdr) + row_bytes + i * row_size;
            std::memcpy(&defer.tok[k0 + i], row, sizeof(llama_token));
            std::memcpy(&defer.pos[k0 + i], row + sizeof(llama_token), sizeof(llama_pos));
            defer.seq[k0 + i] = seq_id;
            std::memcpy(defer.embd.data() + (k0 + i) * n_embd, row + sizeof(llama_token) + sizeof(llama_pos), row_bytes);
        }
        // These indices reference target output buffers, which are not restored.
        verify_h_rows[seq_id] = 0;
        verify_h_beg[seq_id] = -1;
        verify_h_col_override[seq_id] = -1;
        return true;
    }

    void begin(llama_seq_id seq_id, const llama_tokens & prompt) override {
        // note: the server calls begin() after the prefill decode, so stale defer
        // rows are already handled by the position-rewind trim in process(). Rows
        // that remain here belong to this prompt and feed the next draft decode.
        if (draft_ahead_on) {
            draft_ahead_invalidate(GGML_MTP_AHEAD_MISS_PREFILL_INT);
            ahead_fallback.clear();
        }

        if (seq_id >= 0 && seq_id < (llama_seq_id) wc_cut.size()) {
            wc_cut[seq_id] = 0;
        }
        if (pipestop_on && seq_id >= 0 && seq_id < (llama_seq_id) ps_req.size()) {
            ps_req[seq_id].reset();
        }
        if (rc.on && seq_id >= 0 && seq_id < (llama_seq_id) rc.g.r.size()) {
            rc.g.begin(seq_id);
        }
        if (seq_id >= 0 && seq_id < (llama_seq_id) prompt_len_hint.size()) {
            prompt_len_hint[seq_id] = -1; // [MTPPROMPT] the prompt is done: later batches (generation, context shift) are never skipped
        }
        // new request: reseed the p/q draft RNG once, then it advances across draft rounds
        if (q_smpls[seq_id]) {
            common_sampler_reset(q_smpls[seq_id].get());
        }
        if (seq_id < (llama_seq_id) chain_rng_seeded.size()) {
            chain_rng_seeded[seq_id] = 0; // [#69] same for the sampled chain's uniform stream
        }

        // [#196] new request: restart the adaptive depth controller of this seq at its floor, so the
        // verify widths (and with them the temp-0 output) depend only on this request, not on whatever
        // the previous request on the slot left behind. LLAMA_SPEC_ADAPTIVE_CARRY=1 keeps the old
        // carry-over across requests (A/B arm for the speed gate).
        if (seq_id >= 0 && seq_id < (llama_seq_id) users_held.size()) {
            users_held[seq_id] = 0;
        }
        if (adaptive && seq_id >= 0 && seq_id < (llama_seq_id) adaptive_ctrl.size()) {
            static const bool carry = [] { const char * e = getenv("LLAMA_SPEC_ADAPTIVE_CARRY"); return e && atoi(e) != 0; }();
            if (!carry) {
                adaptive_ctrl[seq_id].reset(ctrl_n_max(), params.n_min_adaptive);
                if (seq_id < (llama_seq_id) pos_gate.size()) {
                    pos_gate[seq_id].reset();
                }
                if (seq_id < (llama_seq_id) tpm.size()) {
                    tpm[seq_id].reset();
                }
            }
        }
        if (cdepth && seq_id >= 0 && seq_id < (llama_seq_id) cd_state.size()) {
            cd_state[seq_id].reset_history(); // the target-confidence history belongs to one request
        }
        if (xbyte && seq_id >= 0 && seq_id < (llama_seq_id) xb.size()) {
            if (xb[seq_id].rounds > 0) {
                LOG_INF("%s\n", xb[seq_id].summary().c_str());
            }
            xb[seq_id].begin();
        }

        const int32_t N = (int32_t) prompt.size();
        if (N <= 0) {
            return;
        }

        auto * ctx_dft = this->params.ctx_dft;
        const llama_pos pos_max_mem = llama_memory_seq_pos_max(llama_get_memory(ctx_dft), seq_id);
        llama_pos pos_max_defer = -1;
        if (defer_enabled) {
            for (size_t k = 0; k < defer.pos.size(); ++k) {
                if (defer.seq[k] == seq_id) {
                    pos_max_defer = std::max(pos_max_defer, defer.pos[k]);
                }
            }
        }
        const llama_pos pos_max = std::max(pos_max_mem, pos_max_defer);

        const bool intentionally_empty = prompt_keep == 0 &&
                seq_id >= 0 && seq_id < (llama_seq_id) prompt_skipped_seq.size() && prompt_skipped_seq[seq_id] > 0;
        if (seq_id >= 0 && seq_id < (llama_seq_id) prompt_skipped_seq.size()) {
            prompt_skipped_seq[seq_id] = 0;
        }
        if (pos_max < N - 1 && !is_mem_shared && !intentionally_empty) {
            SPC_WRN("ctx_dft pos_max=%d < N-1=%d - "
                    "process() hook may not have run on every prefill ubatch "
                    "(need_embd / logits=1 on every prompt position?). "
                    "Drafts may degrade.\n",
                    (int) pos_max, N - 1);
        }
    }

    // process() skips an embedding batch
    bool needs_embd_rows() const override { return false; }

    bool draft_ahead_enabled() const override {
        return draft_ahead_on && llama_mtp_ahead_is_enabled(params.ctx_dft);
    }

    bool draft_ahead_arm_verify(llama_seq_id seq_id, llama_pos base_pos, llama_token tok_0,
            const llama_token * draft_ids, int32_t n_draft) override {
        return draft_ahead_arm_verify_pq(seq_id, base_pos, tok_0, draft_ids, n_draft, nullptr);
    }

    bool draft_ahead_arm_verify_pq(llama_seq_id seq_id, llama_pos base_pos, llama_token tok_0,
            const llama_token * draft_ids, int32_t n_draft,
            const struct ggml_mtp_ahead_pq_input * pq_in) override {
        if (!draft_ahead_enabled() || !ahead_fallback.empty() || !defer.tok.empty() ||
                llama_mtp_ahead_in_flight(params.ctx_dft)) {
            return false;
        }
        return llama_mtp_ahead_arm_verify_pq(params.ctx_tgt, seq_id, base_pos, tok_0, draft_ids, n_draft, pq_in);
    }

    bool draft_ahead_launch() override {
        if (!draft_ahead_enabled() || !ahead_fallback.empty() || !defer.tok.empty()) {
            return false;
        }
        ensure_host_carry(0);
        const bool ok = llama_mtp_ahead_launch(params.ctx_dft, params.ctx_tgt, pending_h[0].data());
        if (ok) {
            ahead_last_accept_valid = false;
            ahead_last_accepted     = 0;
            ahead_stopped_or_eos    = false;
            ahead_prefill_int       = false;
            ahead_grammar_changed   = false;
            ahead_vocab_changed     = false;
        }
        return ok;
    }

    void draft_ahead_invalidate(int32_t miss_reason) override {
        if (!draft_ahead_on) {
            return;
        }
        if (miss_reason == GGML_MTP_AHEAD_MISS_STOP_OR_EOS) {
            ahead_stopped_or_eos = true;
            ahead_fallback.clear();
        } else if (miss_reason == GGML_MTP_AHEAD_MISS_PREFILL_INT) {
            ahead_prefill_int = true;
            ahead_fallback.clear();
        } else if (miss_reason == GGML_MTP_AHEAD_MISS_GRAMMAR_MASK) {
            ahead_grammar_changed = true;
        } else if (miss_reason == GGML_MTP_AHEAD_MISS_VOCAB_CHANGE) {
            ahead_vocab_changed = true;
        }
        llama_mtp_ahead_discard(params.ctx_dft, miss_reason);
        llama_mtp_ahead_invalidate_carry(params.ctx_dft);
    }

    bool flush_ahead_fallback(llama_pos pos_limit) {
        if (ahead_fallback.empty()) {
            return true;
        }
        auto * ctx_dft = this->params.ctx_dft;
        auto * mem_dft = llama_get_memory(ctx_dft);
        const size_t row_bytes = (size_t) n_embd * sizeof(float);

        // Keep only accepted catch-up rows strictly below pos_limit (when pos_limit >= 0).
        size_t n_keep = 0;
        for (size_t k = 0; k < ahead_fallback.tok.size(); ++k) {
            if (pos_limit >= 0 && ahead_fallback.pos[k] >= pos_limit) {
                continue;
            }
            if (n_keep != k) {
                ahead_fallback.tok[n_keep] = ahead_fallback.tok[k];
                ahead_fallback.pos[n_keep] = ahead_fallback.pos[k];
                ahead_fallback.seq[n_keep] = ahead_fallback.seq[k];
                std::memmove(ahead_fallback.embd.data() + n_keep * (size_t) n_embd,
                             ahead_fallback.embd.data() + k * (size_t) n_embd, row_bytes);
            }
            ++n_keep;
        }
        if (n_keep == 0) {
            ahead_fallback.clear();
            return true;
        }
        rows_riding.assign(ahead_fallback.seq.begin(), ahead_fallback.seq.begin() + n_keep);
        llama_pos pos_min = ahead_fallback.pos[0];
        for (size_t k = 1; k < n_keep; ++k) {
            pos_min = std::min(pos_min, ahead_fallback.pos[k]);
        }
        if (llama_memory_seq_pos_max(mem_dft, ahead_fallback.seq[0]) >= pos_min) {
            if (!llama_memory_seq_rm(mem_dft, ahead_fallback.seq[0], pos_min, -1)) {
                ahead_fallback.clear();
                return false;
            }
        }
        const size_t cap = (size_t) std::min(batch_capacity, ubatch_capacity);
        for (size_t k0 = 0; k0 < n_keep; k0 += cap) {
            const size_t end = std::min(k0 + cap, n_keep);
            common_batch_clear(batch);
            for (size_t k = k0; k < end; ++k) {
                common_batch_add(batch, ahead_fallback.tok[k], ahead_fallback.pos[k], { ahead_fallback.seq[k] }, false);
                std::memcpy(batch.embd + (size_t) (batch.n_tokens - 1) * n_embd,
                            ahead_fallback.embd.data() + k * (size_t) n_embd, row_bytes);
            }
            if (llama_decode(ctx_dft, batch) != 0) {
                ahead_fallback.clear();
                return false;
            }
        }
        ahead_fallback.clear();
        rows_riding.clear();
        return true;
    }

    // fork (Q4ARCH-G4): arm/commit/checkpoint hooks for in-graph MTP prompt pass
    bool ingraph_begin(llama_seq_id seq_id, llama_pos pos0, const llama_pos * ckpt_spots, int32_t n_ckpt_spots) override {
        if (!prompt_ingraph || prompt_keep < 0 || is_mem_shared || chain_heads ||
                seq_id < 0 || seq_id >= (llama_seq_id) n_seq || pos0 < 0 || prompt_len_hint[seq_id] <= 0) {
            return false;
        }
        auto * ctx_tgt = this->params.ctx_tgt;
        auto * ctx_dft = this->params.ctx_dft;
        if (!llama_mtp_ingraph_can_use(ctx_tgt, ctx_dft)) {
            return false;
        }
        if (pos0 == 0) {
            std::fill(pending_h[seq_id].begin(), pending_h[seq_id].end(), 0.0f);
            if (use_dev_h_nextn) {
                dev_carry_valid[seq_id] = 0;
                pending_h_host_valid[seq_id] = 1;
            }
        }
        auto * mem_dft = llama_get_memory(ctx_dft);
        const llama_pos pos_max_pre = llama_memory_seq_pos_max(mem_dft, seq_id);
        if (pos_max_pre >= pos0) {
            SPC_WRN("stale draft KV for seq %d at ingraph_begin: pos_max %d >= batch start %d, trimming\n",
                    (int) seq_id, (int) pos_max_pre, (int) pos0);
        }
        if (!llama_memory_seq_rm(mem_dft, seq_id, pos0, -1)) {
            SPC_ERR("failed to trim draft memory for sequence %d from position %d\n", (int) seq_id, (int) pos0);
            return false;
        }
        if (defer_enabled && !defer.tok.empty()) {
            drop_deferred_from(seq_id, pos0);
            if (!defer.tok.empty() && !flush_deferred()) {
                return false;
            }
            if (!defer.tok.empty()) {
                return false;
            }
        }
        if (pos0 > 0) {
            ensure_host_carry(seq_id);
        }
        const int64_t keep_from = std::max<int64_t>(0, (int64_t) prompt_len_hint[seq_id] - (int64_t) prompt_keep);
        if (!llama_mtp_ingraph_begin(ctx_tgt, ctx_dft, seq_id, pos0, keep_from,
                pending_h[seq_id].data(), ckpt_spots, n_ckpt_spots)) {
            return false;
        }
        ingraph_active_seq = seq_id;
        return true;
    }

    void ingraph_end(bool ok) override {
        if (ingraph_active_seq < 0) {
            return;
        }
        const llama_seq_id seq_id = ingraph_active_seq;
        ingraph_active_seq = -1;
        auto * ctx_tgt = this->params.ctx_tgt;
        int32_t n_skip = 0;
        int32_t n_keep = 0;
        llama_mtp_ingraph_end(ctx_tgt, ok, ok ? pending_h[seq_id].data() : nullptr, &n_skip, &n_keep);
        if (ok) {
            if (draft_ahead_on) {
                llama_mtp_ahead_invalidate_carry(params.ctx_dft);
            }
            verify_h_rows[seq_id] = 0;
            verify_h_beg[seq_id] = -1;
            if (use_dev_h_nextn) {
                dev_carry_valid[seq_id] = 0;
                pending_h_host_valid[seq_id] = 1;
            }
            n_prompt_skipped += (size_t) n_skip;
            prompt_skipped_seq[seq_id] += (size_t) n_skip;
            if (!prompt_ingraph_logged[seq_id] && (n_skip > 0 || n_keep > 0)) {
                prompt_ingraph_logged[seq_id] = 1;
                LOG_INF("[MTP-INGRAPH] engaged seq=%d: prompt=%d, keep=%d (skipped=%d, kept_ingraph=%d)\n",
                        (int) seq_id, prompt_len_hint[seq_id], prompt_keep, n_skip, n_keep);
            }
        }
    }

    bool ingraph_ckpt_state(llama_seq_id seq_id, int32_t idx, std::vector<uint8_t> & data) const override {
        if (!prompt_ingraph || seq_id < 0 || seq_id >= (llama_seq_id) n_seq || n_embd <= 0) {
            return false;
        }
        std::vector<float> carry((size_t) n_embd);
        if (!llama_mtp_ingraph_ckpt_carry(params.ctx_tgt, idx, carry.data())) {
            return false;
        }
        const common_speculative_adaptive ctrl = adaptive ? adaptive_ctrl[seq_id] : common_speculative_adaptive();
        const uint32_t header[] = {
            0x3150544d, (uint32_t) n_embd, 0u,
            (uint32_t) ctrl.n_cur, (uint32_t) ctrl.n_climb, (uint32_t) ctrl.n_drop,
            (uint32_t) n_last[seq_id], (adaptive ? 1u : 0u) | (defer_enabled ? 2u : 0u),
        };
        const size_t row_bytes = (size_t) n_embd * sizeof(float);
        data.resize(sizeof(header) + row_bytes);
        std::memcpy(data.data(), header, sizeof(header));
        std::memcpy(data.data() + sizeof(header), carry.data(), row_bytes);
        return true;
    }

    bool process(const llama_batch & batch_in) override {
        return process_range(batch_in, 0);
    }

    bool process_range(const llama_batch & batch_in, int32_t output_offset) override {
        if (batch_in.n_tokens <= 0) {
            return true;
        }

        // TODO: how to make it work with vision tokens?
        if (batch_in.token == nullptr || batch_in.embd != nullptr) {
            return true;
        }

        const int32_t n_tokens = batch_in.n_tokens;
        rc.g.rows(n_tokens);

        // remember the first and last batch index for each sequence
        std::fill(i_batch_beg.begin(), i_batch_beg.end(), -1);
        std::fill(i_batch_end.begin(), i_batch_end.end(), -1);

        for (int k = 0; k < n_tokens; ++k) {
            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                GGML_ASSERT(batch_in.n_seq_id[k] == 1);

                if (batch_in.seq_id[k][0] == seq_id) {
                    i_batch_end[seq_id] = k;
                    if (i_batch_beg[seq_id] < 0) {
                        i_batch_beg[seq_id] = k;
                    }
                }
            }
        }

        // the target's rows of the last batch are gone: until this call has gone through, accept() has none to read
        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            if (i_batch_beg[seq_id] >= 0) {
                verify_h_rows[seq_id] = 0;
            }
        }

        auto * ctx_tgt = this->params.ctx_tgt;
        auto * ctx_dft = this->params.ctx_dft;

        const size_t row_bytes = (size_t) n_embd * sizeof(float);

        // A sequence that starts again at position 0 has no previous target row. Clear the
        // carry the last request on this slot left behind, so a reused server drafts the
        // same way as a fresh one (a fresh server starts with zeros).
        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            if (i_batch_beg[seq_id] >= 0 && batch_in.pos[i_batch_beg[seq_id]] == 0) {
                std::fill(pending_h[seq_id].begin(), pending_h[seq_id].end(), 0.0f);
                if (use_dev_h_nextn) {
                    dev_carry_valid[seq_id] = 0;
                    pending_h_host_valid[seq_id] = 1;
                }
            }
        }

        // The draft memory can retain speculative rows after a rewind (context
        // shift, rollback, or a new prompt). Trim them before the next decode.
        if (!is_mem_shared) {
            auto * mem_dft = llama_get_memory(ctx_dft);
            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                if (i_batch_beg[seq_id] < 0) {
                    continue;
                }
                const llama_pos pos_min_in = batch_in.pos[i_batch_beg[seq_id]];
                // The server trims draft KV to the target's pre-draft max after every
                // draft, so overlap here means an unidentified stale-state producer.
                // Log it: a silently firing trim leaves no forensic signal.
                const llama_pos pos_max_pre = llama_memory_seq_pos_max(mem_dft, seq_id);
                if (pos_max_pre >= pos_min_in) {
                    SPC_WRN("stale draft KV for seq %d at process: pos_max %d >= batch start %d, trimming\n",
                            (int) seq_id, (int) pos_max_pre, (int) pos_min_in);
                }
                if (!llama_memory_seq_rm(mem_dft, seq_id, pos_min_in, -1)) {
                    SPC_ERR("failed to trim draft memory for sequence %d from position %d\n",
                            seq_id, (int) pos_min_in);
                    return false;
                }
            }
        }

        // Deferred rows at or past the incoming batch positions are stale: either a
        // new prompt rewound the sequence, or they hold candidates a later verify
        // rejected. Drop them before any decode.
        if (defer_enabled && !defer.tok.empty()) {
            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                if (i_batch_beg[seq_id] < 0) {
                    continue;
                }
                drop_deferred_from(seq_id, batch_in.pos[i_batch_beg[seq_id]]);
            }
        }

        // [PREFILLFAST] the target staged this range's hidden rows on its device during its decode; the host has
        // only the range's last row (non-final ubatch), so every chunk must read the staged rows
        bool one_seq = true;
        for (int k = 1; k < n_tokens && one_seq; ++k) {
            one_seq = batch_in.seq_id[k][0] == batch_in.seq_id[0][0];
        }
        const bool use_handoff = handoff && one_seq && llama_mtp_handoff_ready(ctx_tgt, output_offset, n_tokens);
        const bool dev_h_ready = use_dev_h_nextn && !use_handoff && llama_h_nextn_dev_last_valid(ctx_tgt);

        // [MTPPROMPT] skip a single-sequence prompt chunk that ends before the kept tail while the draft memory is still empty
        bool skip_call = false;
        if (prompt_keep >= 0 && one_seq && !is_mem_shared) {
            const llama_seq_id s0 = batch_in.seq_id[0][0];
            const int32_t n_prompt = s0 >= 0 && s0 < (llama_seq_id) prompt_len_hint.size() ? prompt_len_hint[s0] : -1;
            const llama_pos p1 = batch_in.pos[n_tokens - 1];
            skip_call = n_prompt > 0 && (int64_t) p1 < (int64_t) n_prompt - prompt_keep &&
                        llama_memory_seq_pos_max(llama_get_memory(ctx_dft), s0) < 0 &&
                        !(defer_enabled && !defer.tok.empty());
            if (skip_call) {
                if (!prompt_skip_logged[s0]) {
                    prompt_skip_logged[s0] = 1;
                    LOG_INF("[MTPPROMPT] engaged seq=%d: prompt %d, MTP catch-up starts at the first chunk reaching position %lld\n",
                            (int) s0, n_prompt, (long long) n_prompt - prompt_keep);
                }
                n_prompt_skipped += (size_t) n_tokens;
                prompt_skipped_seq[s0] += (size_t) n_tokens;
            }
        }
        // if kv is shared with target (e.g Gemma4), then we can skip this catch-up decode
        const int32_t defer_cap = defer_capacity();
        if (draft_ahead_on && llama_mtp_ahead_in_flight(ctx_dft)) {
            if (!is_mem_shared && one_seq && batch_in.seq_id[0][0] == 0 && !use_handoff && !skip_call &&
                    n_tokens >= 2 && n_tokens <= GGML_MTP_AHEAD_MAX_DRAFT + 1) {
                // Draft-ahead already evaluates these catch-up rows + draft step 0 on stream_dft in parallel
                // with host post_decode(); stash a host fallback copy without touching ctx_dft or syncing GPU.
                ahead_fallback.clear();
                ahead_fallback.tok.resize(n_tokens);
                ahead_fallback.pos.resize(n_tokens);
                ahead_fallback.seq.resize(n_tokens);
                ahead_fallback.embd.resize((size_t) n_tokens * (size_t) n_embd);
                for (int k = 0; k < n_tokens; ++k) {
                    ahead_fallback.tok[k] = batch_in.token[k];
                    ahead_fallback.pos[k] = batch_in.pos[k];
                    ahead_fallback.seq[k] = batch_in.seq_id[k][0];
                }
                ensure_host_carry(0);
                std::memcpy(ahead_fallback.embd.data(), pending_h[0].data(), row_bytes);
                if (n_tokens > 1 &&
                        !llama_copy_embeddings_nextn(ctx_tgt, ahead_fallback.embd.data() + (size_t) n_embd,
                                output_offset, n_tokens - 1)) {
                    ahead_fallback.clear();
                    return false;
                }
                verify_h_rows[0]         = n_tokens;
                verify_h_beg[0]          = output_offset;
                verify_h_on_dev[0]       = 0;
                verify_h_col_override[0] = -1;
                if (!llama_copy_embeddings_nextn(ctx_tgt, pending_h[0].data(), output_offset + n_tokens - 1, 1)) {
                    return false;
                }
                return llama_release_embeddings_nextn(ctx_tgt, output_offset, n_tokens);
            }
            // Unexpected batch (e.g. prefill / multi-seq) while draft-ahead is in flight: discard and proceed normally.
            draft_ahead_invalidate(GGML_MTP_AHEAD_MISS_PREFILL_INT);
        }
        if (draft_ahead_on && !ahead_fallback.empty()) {
            const llama_pos pos_lim = i_batch_beg[0] >= 0 ? batch_in.pos[i_batch_beg[0]] : -1;
            if (!flush_ahead_fallback(pos_lim)) {
                return false;
            }
        }
        if (draft_ahead_on) {
            // Non-in-flight process_range() updates pending_h on host (prompt, checkpoint restore, forced token, etc.).
            llama_mtp_ahead_invalidate_carry(ctx_dft);
        }
        if (skip_call) {
            // carry only (below)
        } else if (!is_mem_shared && defer_enabled && n_tokens <= defer_cap && !use_handoff) {
            // defer the catch-up rows; the first draft decode absorbs them, which saves
            // one eval per round. Flush first if rows from an undrafted round remain.
            if (!defer.tok.empty() && (int32_t) defer.tok.size() + n_tokens > defer_cap) {
                if (!flush_deferred()) {
                    return false;
                }
            }

            const size_t k0 = defer.tok.size();
            defer.tok.resize(k0 + n_tokens);
            defer.pos.resize(k0 + n_tokens);
            defer.seq.resize(k0 + n_tokens);
            for (int k = 0; k < n_tokens; ++k) {
                defer.tok[k0 + k] = batch_in.token[k];
                defer.pos[k0 + k] = batch_in.pos[k];
                defer.seq[k0 + k] = batch_in.seq_id[k][0];
            }
            if (dev_h_ready && (k0 == 0 || defer_on_dev)) {
                std::vector<int32_t> ring_rows;
                bool contiguous = false;
                if (!alloc_dev_ring_rows(n_tokens, ring_rows, contiguous)) {
                    return false;
                }
                defer_state_row.resize(k0 + n_tokens);
                for (int k = 0; k < n_tokens; ++k) {
                    defer_state_row[k0 + k] = ring_rows[(size_t) k];
                }
                defer_on_dev = true;
                defer_host_valid = false;
                defer.embd.clear();

                if (n_tokens > 1) {
                    if (contiguous) {
                        if (!llama_copy_embeddings_nextn_dev(ctx_tgt, ring_rows[1], output_offset, n_tokens - 1)) {
                            return false;
                        }
                    } else {
                        for (int k = 1; k < n_tokens; ++k) {
                            if (!llama_copy_embeddings_nextn_dev(ctx_tgt, ring_rows[(size_t) k], output_offset + k - 1, 1)) {
                                return false;
                            }
                        }
                    }
                }
                for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                    if (i_batch_beg[seq_id] < 0) {
                        continue;
                    }
                    ensure_dev_carry(seq_id);
                    if (!llama_copy_embeddings_nextn_dev(ctx_tgt, ring_rows[(size_t) i_batch_beg[seq_id]], dev_carry_row(seq_id), 1)) {
                        return false;
                    }
                }
            } else {
                if (defer_on_dev) {
                    ensure_host_defer();
                    defer_on_dev = false;
                    defer_state_row.clear();
                    dev_ring_mask = 0;
                }
                defer.embd.resize((k0 + n_tokens) * (size_t) n_embd);
                // Shift the target rows right by one. The deferred buffer owns this
                // bounded copy; subsequent helper decodes no longer need its source pages.
                if (n_tokens > 1 &&
                        (!llama_copy_embeddings_nextn(ctx_tgt, defer.embd.data() + (k0 + 1) * (size_t) n_embd,
                                output_offset, n_tokens - 1) ||
                         !llama_release_embeddings_nextn(ctx_tgt, output_offset, n_tokens - 1))) {
                    return false;
                }
                for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                    if (i_batch_beg[seq_id] < 0) {
                        continue;
                    }
                    ensure_host_carry(seq_id);
                    std::memcpy(defer.embd.data() + (k0 + i_batch_beg[seq_id]) * (size_t) n_embd, pending_h[seq_id].data(), row_bytes);
                }
            }
        } else if (!is_mem_shared) {
            if (!flush_deferred()) {
                return false;
            }

            auto * mem_dft = llama_get_memory(ctx_dft);

            bool ok = true;
            for (int head = 0; head < n_mtp_layers && ok; ++head) {
                if (chain_heads) {
                    for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                        if (i_batch_beg[seq_id] >= 0) {
                            llama_memory_seq_rm(mem_dft, seq_id, batch_in.pos[i_batch_beg[seq_id]], -1);
                        }
                    }
                    llama_set_nextn_layer_offset(ctx_dft, head);
                }

                for (int32_t first = 0; first < n_tokens; first += batch_capacity) {
                    const int32_t count = std::min(batch_capacity, n_tokens - first);
                    common_batch_clear(batch);
                    for (int32_t i = 0; i < count; ++i) {
                        const int32_t k = first + i;
                        common_batch_add(batch, batch_in.token[k], batch_in.pos[k], { batch_in.seq_id[k][0] }, 0);
                    }
                    const int32_t skip = first == 0 ? 1 : 0;
                    if (use_handoff) {
                        const llama_seq_id s0 = batch_in.seq_id[0][0];
                        const int32_t rc = llama_mtp_handoff_decode(ctx_dft, ctx_tgt, batch, output_offset + first,
                                first == 0 ? pending_h[s0].data() : nullptr);
                        if (rc != 0) {
                            SPC_ERR("handoff llama_decode(ctx_dft) failed rc=%d (pos=%d)\n", (int) rc, (int) batch.pos[0]);
                            ok = false;
                            break;
                        }
                        continue;
                    }
                    if (dev_h_ready && win_h_dev && !chain_heads && !prefill_device) {
                        batch_chain.clear();
                        for (int32_t i = 0; i < count; ++i) {
                            const int32_t k = first + i;
                            const llama_seq_id s = batch_in.seq_id[k][0];
                            const int32_t idx = batch_chain.add(batch_in.token[k], batch_in.pos[k], s, false);
                            int32_t state_row = output_offset + k - 1;
                            if (k == i_batch_beg[s]) {
                                ensure_dev_carry(s);
                                state_row = dev_carry_row(s);
                            }
                            batch_chain.set_embd_state_row(idx, state_row);
                        }
                        const int32_t rc = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch_chain.get());
                        if (rc != 0) {
                            SPC_ERR("llama_process(ctx_dft) device catch-up failed rc=%d (pos=%d)\n", (int) rc, (int) batch.pos[0]);
                            ok = false;
                            break;
                        }
                        continue;
                    }
                    // Each helper batch owns a copy of the preceding target rows.
                    // Release those file-backed pages before decoding this batch,
                    // rather than retaining every refault across the whole prompt.
                    // Later heads and accept() can refault the original bytes.
                    if (count > skip &&
                            (!llama_copy_embeddings_nextn(ctx_tgt, batch.embd + (size_t) skip * n_embd,
                                    output_offset + first + skip - 1, count - skip) ||
                             !llama_release_embeddings_nextn(ctx_tgt, output_offset + first + skip - 1, count - skip))) {
                        ok = false;
                        break;
                    }
                    for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                        const int32_t i = i_batch_beg[seq_id] - first;
                        if (i >= 0 && i < count) {
                            ensure_host_carry(seq_id);
                            std::memcpy(batch.embd + (size_t) i * n_embd, pending_h[seq_id].data(), row_bytes);
                        }
                    }
                    int32_t rc = -4;
                    if (prefill_device && !chain_heads && first == 0 && count == n_tokens && output_offset == 0) {
                        std::vector<const float *> carry(n_seq);
                        for (uint32_t seq = 0; seq < n_seq; ++seq) { carry[seq] = pending_h[seq].data(); }
                        rc = llama_mtp_prefill_decode(ctx_dft, ctx_tgt, batch, carry.data(), n_seq);
                    }
                    if (rc == -4) { rc = llama_decode(ctx_dft, batch); }
                    if (rc != 0) {
                        SPC_ERR("llama_decode(ctx_dft) head=%d failed rc=%d (pos=%d)\n", head, (int) rc, (int) batch.pos[0]);
                        ok = false;
                        break;
                    }
                }
            }

            if (chain_heads) {
                llama_set_nextn_layer_offset(ctx_dft, 0); // restore default for non-draft decodes
            }
            if (!ok) {
                return false;
            }
        }

        // The target's NextN rows are unmasked and reordered by the bulk getter. Avoid one backend sync per token while the draft runs.
        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            if (i_batch_end[seq_id] < 0) {
                continue;
            }

            const int32_t n_rows = i_batch_end[seq_id] - i_batch_beg[seq_id] + 1;
            // Target outputs remain valid until the next target decode. Accept reads one row.
            verify_h_rows[seq_id] = n_rows;
            verify_h_beg[seq_id] = output_offset + i_batch_beg[seq_id];
            verify_h_on_dev[seq_id] = dev_h_ready ? 1 : 0;
            verify_h_col_override[seq_id] = -1;

            if (use_handoff) {
                // the target copied this row to the host and released its pages after the ubatch
                if (!llama_mtp_handoff_row(ctx_tgt, pending_h[seq_id].data(), output_offset + i_batch_end[seq_id])) { return false; }
                if (use_dev_h_nextn) {
                    dev_carry_valid[seq_id] = 0;
                    pending_h_host_valid[seq_id] = 1;
                }
                continue;
            }
            if (dev_h_ready) {
                if (!llama_copy_embeddings_nextn_dev(ctx_tgt, dev_carry_row(seq_id), output_offset + i_batch_end[seq_id], 1)) {
                    return false;
                }
                dev_carry_valid[seq_id] = 1;
                pending_h_host_valid[seq_id] = 0;
                continue;
            }
            if (!llama_copy_embeddings_nextn(ctx_tgt, pending_h[seq_id].data(), output_offset + i_batch_end[seq_id], 1) ||
                    !llama_release_embeddings_nextn(ctx_tgt, output_offset + i_batch_end[seq_id], 1)) { return false; }
            if (use_dev_h_nextn) {
                dev_carry_valid[seq_id] = 0;
                pending_h_host_valid[seq_id] = 1;
            }
        }

        if (use_handoff) {
            return true;
        }
        // Also release untouched boundary rows and the shared-KV path's rows.
        return llama_release_embeddings_nextn(ctx_tgt, output_offset, n_tokens);
    }

    // [#72] LLAMA_SPEC_DRAFT_TEMP_MULT=<x>: the p/q drafter samples at x times the request's temperature (default 1).
    // Exactness does not depend on it: the verifier's rejection test uses the q the draft token was actually drawn
    // from (the sampler's final candidates, temperature included), so any q > 0 keeps the output distribution. Only
    // the acceptance rate moves: a draft head flatter than the target gains from x < 1, a sharper one from x > 1.
    // With p_min > 0 the confidence cutoff sees the rescaled top probability too (production runs p_min 0).
    static float pq_temp_mult() {
        static const float v = [] {
            const char * e = getenv("LLAMA_SPEC_DRAFT_TEMP_MULT");
            float x = e ? (float) atof(e) : 1.0f;
            if (!(x > 0.0f)) {
                x = 1.0f;
            }
            x = std::min(std::max(x, 0.05f), 4.0f);
            if (e) {
                LOG_INF("spec: LLAMA_SPEC_DRAFT_TEMP_MULT = %.3f (p/q draft temperature = %.3f x request temperature)\n", x, x);
            }
            return x;
        }();
        return v;
    }

    static bool pq_params_ok(const common_params_sampling & tgt) {
        return tgt.temp > 0.0f && tgt.mirostat == 0;
    }

    // the drafter-side sampler that mirrors the target's request: rebuilt only when those params change
    common_sampler * pq_sampler(llama_seq_id seq_id, const common_params_sampling & tgt) {
        auto & cur  = q_params[seq_id];
        auto & smpl = q_smpls[seq_id];

        const bool same = smpl &&
            cur.temp == tgt.temp && cur.dynatemp_range == tgt.dynatemp_range && cur.dynatemp_exponent == tgt.dynatemp_exponent &&
            cur.top_k == tgt.top_k && cur.top_p == tgt.top_p && cur.min_p == tgt.min_p && cur.min_keep == tgt.min_keep &&
            cur.seed == tgt.seed && cur.samplers == tgt.samplers;
        if (same) {
            return smpl.get();
        }

        common_params_sampling sp;
        sp.no_perf           = false;
        sp.temp              = tgt.temp * pq_temp_mult(); // [#72]
        sp.dynatemp_range    = tgt.dynatemp_range;
        sp.dynatemp_exponent = tgt.dynatemp_exponent;
        sp.top_k             = tgt.top_k;
        sp.top_p             = tgt.top_p;
        sp.min_p             = tgt.min_p;
        sp.min_keep          = tgt.min_keep;
        // the draft draw must be independent of the target chain's draw: a different stream
        sp.seed              = tgt.seed == LLAMA_DEFAULT_SEED ? LLAMA_DEFAULT_SEED : (tgt.seed ^ 0x27d4eb2fu);
        sp.backend_sampling  = false;
        sp.samplers.clear();
        bool has_temp = false;
        for (const auto t : tgt.samplers) {
            switch (t) {
                case COMMON_SAMPLER_TYPE_TOP_K:
                case COMMON_SAMPLER_TYPE_TOP_P:
                case COMMON_SAMPLER_TYPE_MIN_P:
                    sp.samplers.push_back(t);
                    break;
                case COMMON_SAMPLER_TYPE_TEMPERATURE:
                    sp.samplers.push_back(t);
                    has_temp = true;
                    break;
                default:
                    break; // typical / top-n-sigma / xtc / dry / penalties: q simply differs a little from p
            }
        }
        if (!has_temp) {
            sp.samplers.push_back(COMMON_SAMPLER_TYPE_TEMPERATURE);
        }

        smpl.reset(common_sampler_init(llama_get_model(params.ctx_dft), sp));
        cur = tgt;
        if (chain_qwen4exp && !chain_rng_qwen.empty()) {
            // Use the core sampler's resolved seed, including LLAMA_DEFAULT_SEED, whenever it rebuilds.
            chain_rng_qwen[seq_id].seed(common_sampler_get_seed(smpl.get()));
            chain_rng_seeded[seq_id] = 1;
        }

        SPC_INF("seq %d: p/q draft sampler rebuilt: temp=%.2f top_k=%d top_p=%.2f min_p=%.2f\n",
                (int) seq_id, sp.temp, sp.top_k, sp.top_p, sp.min_p);

        return smpl.get();
    }

    // [#69] the chain graph mirrors the draft sampler chain top_k -> top_p -> min_p -> temperature (the pq_sampler
    // subset of the request's samplers, in the request's order). backend_k is the support limit applied before
    // that request sampler. Qwen4exp falls back to sequential drafting when this exact shape is unsupported.
    static bool chain_sampled_params(const common_params_sampling & tgt, int32_t & k, float & temp, float & top_p, float & min_p,
                                     int32_t backend_k = 0, bool strict = false) {
        if (tgt.dynatemp_range > 0.0f || tgt.min_keep > 1 || tgt.min_p >= 1.0f) {
            return false;
        }
        static const common_sampler_type order[] = {
            COMMON_SAMPLER_TYPE_TOP_K, COMMON_SAMPLER_TYPE_TOP_P, COMMON_SAMPLER_TYPE_MIN_P, COMMON_SAMPLER_TYPE_TEMPERATURE,
        };
        int  at    = 0;
        bool has_k = false;
        bool has_p = false;
        bool has_m = false;
        bool seen[4] = {};
        for (const auto t : tgt.samplers) {
            int idx = -1;
            for (int i = 0; i < 4; ++i) {
                if (order[i] == t) {
                    idx = i;
                }
            }
            if (idx < 0) {
                continue; // not mirrored by the p/q draft sampler either
            }
            if (idx < at || (strict && seen[idx])) {
                return false;
            }
            seen[idx] = true;
            at = idx;
            has_k = has_k || idx == 0;
            has_p = has_p || idx == 1;
            has_m = has_m || idx == 2;
        }
        if (!has_k && backend_k <= 0) {
            return false;
        }
        // Preserve the CPU candidate order used for its inverse CDF. Backend top-k is not
        // required to return sorted candidates; an active CPU top-k or top-p sorts them.
        if (strict && backend_k > 0 && !(has_k && tgt.top_k > 0) && !(has_p && tgt.top_p < 1.0f)) {
            return false;
        }
        k = backend_k > 0 ? (has_k && tgt.top_k > 0 ? std::min(backend_k, tgt.top_k) : backend_k) : tgt.top_k;
        if (k <= 0 || k > LLAMA_MTP_CHAIN_TOP_K_MAX) {
            return false;
        }
        temp  = tgt.temp * pq_temp_mult();
        top_p = has_p ? tgt.top_p : 1.0f;
        min_p = has_m ? tgt.min_p : 0.0f;
        return temp > 0.0f && (!strict || (std::isfinite(temp) && std::isfinite(top_p) && top_p > 0.0f &&
                                         std::isfinite(min_p)));
    }

    void repair_qwen_chain(llama_seq_id seq, common_speculative_draft_params & dp,
            common_sampler * sampler, std::vector<float> hidden, float conf_prod = 1.0f, int32_t repair_k = 10,
            common_q4s_pipestop::round_state * ps_state = nullptr, int ps_n_min = 1,
            bool * ps_stopped = nullptr, common_q4s_pipestop::stop_reason * ps_reason = nullptr) {
        auto * ctx = params.ctx_dft;
        struct sampler_scope {
            llama_context * ctx;
            llama_seq_id seq;
            llama_sampler * chain = nullptr;
            ~sampler_scope() {
                if (chain) {
                    llama_synchronize(ctx);
                    llama_set_sampler(ctx, seq, nullptr);
                    llama_sampler_free(chain);
                }
            }
        } backend { ctx, seq };
        auto fail = [&](const char * reason) {
            ++chain_st.repair_failed;
            SPC_ERR("Qwen4exp chain suffix repair failed for seq %d: %s\n", (int) seq, reason);
        };
        if (params.backend_sampling) {
            backend.chain = llama_sampler_chain_init(llama_sampler_chain_default_params());
            llama_sampler_chain_add(backend.chain, llama_sampler_init_top_k(repair_k));
            if (!llama_set_sampler(ctx, seq, backend.chain)) {
                fail("cannot attach the sequential top-k sampler");
                return;
            }
        }
        const llama_pos first = dp.pos0 + (llama_pos) dp.result->size();
        if (!llama_memory_seq_rm(llama_get_memory(ctx), seq, first, -1)) {
            fail("cannot discard provisional KV suffix");
            return;
        }
        ++chain_st.repaired;
        while ((int) dp.result->size() < n_cap[seq]) {
            common_batch_clear(batch);
            common_batch_add(batch, dp.result->back(), dp.pos0 + (llama_pos) dp.result->size(), { seq }, true);
            std::memcpy(batch.embd, hidden.data(), (size_t) n_embd*sizeof(float));
            const int ret = llama_decode(ctx, batch);
            if (ret != 0) {
                fail("sequential helper decode failed");
                return;
            }
            ++chain_st.repair_steps;
            const llama_token id = common_sampler_sample(sampler, ctx, 0, true);
            llama_mtp_chain_qwen_commit(chain_rng_qwen[seq], 1);
            const auto * candidates = common_sampler_get_candidates(sampler, true);
            if (candidates->size == 0) {
                fail("sequential sampler returned no candidates");
                return;
            }
            if (candidates->data[0].p < params.p_min) {
                return;
            }
            const bool gate_on   = spec_gate_enabled();
            const bool gate_top1 = spec_gate_is_top1();
            if (gate_on) {
                const int slot = (int) dp.result->size() + 1;
                const float thr = spec_gate_thr(slot, slot == n_cap[seq]);
                if (thr > 0.0f && conf_prod * candidates->data[0].p < thr) {
                    record_gate_stop(slot);
                    return;
                }
                if (gate_top1) {
                    conf_prod *= candidates->data[0].p;
                } else {
                    float q_id = candidates->data[0].p;
                    for (size_t k = 0; k < candidates->size; ++k) {
                        if (candidates->data[k].id == id) {
                            q_id = candidates->data[k].p;
                            break;
                        }
                    }
                    conf_prod *= q_id;
                }
            }
            common_sampler_accept(sampler, id, true);
            dp.result->push_back(id);
            dp.result_q->emplace_back(candidates->data, candidates->data + candidates->size);
            ++chain_st.steps;
            if (ps_state != nullptr) {
                float q_used = candidates->data[0].p;
                for (size_t k = 0; k < candidates->size; ++k) {
                    if (candidates->data[k].id == id) {
                        q_used = candidates->data[k].p;
                        break;
                    }
                }
                if (!ps_state->observe_and_continue(q_used, (int) dp.result->size(), ps_n_min, n_cap[seq], common_q4s_pipestop::cfg())) {
                    if ((int) dp.result->size() < n_cap[seq]) {
                        if (ps_stopped) { *ps_stopped = true; }
                        if (ps_reason)  { *ps_reason  = ps_state->reason(); }
                    }
                    return;
                }
            }
            if (gate_on && (int) dp.result->size() < n_cap[seq] && gate_stop_after((int) dp.result->size(), conf_prod)) {
                return; // LLAMA_SPEC_DGATE stopK
            }
            if ((int) dp.result->size() < n_cap[seq]) {
                const float * row = llama_get_embeddings_nextn_ith(ctx, 0);
                if (row == nullptr) {
                    fail("sequential helper returned no raw residual");
                    return;
                }
                hidden.assign(row, row + n_embd);
            }
        }
    }

    void chain_log_stats() const {
        SPC_INF("sampled chain: %llu rounds, %llu draft tokens, %llu GPU/host disagreements, %llu malformed; %llu repaired rounds, %llu repair steps, %llu repair failures\n",
                (unsigned long long) chain_st.rounds, (unsigned long long) chain_st.steps,
                (unsigned long long) chain_st.cut, (unsigned long long) chain_st.bad,
                (unsigned long long) chain_st.repaired, (unsigned long long) chain_st.repair_steps,
                (unsigned long long) chain_st.repair_failed);
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        rows_riding.clear();
        if (!xbyte || !xb[0].pend || !dparams[0].drafting) {
            // [USERS_DEPTH] the one place that knows how many users draft in this round
            users_round.begin(dparams, users_cap, rc.on, adaptive ? 0 : params.n_min);
            for (llama_seq_id s = 0; s < (llama_seq_id) n_seq; ++s) {
                if (dparams[s].drafting) {
                    // where the controller may go below the cap it keeps learning, or a user with poor drafts would stay at the cap
                    users_held[s] = adaptive && this->params.n_min_adaptive >= users_cap && users_round.holds(adaptive_ctrl[s].n_cur);
                }
            }
            n_users_capped += users_round.cap > 0;
            draft_mtp(dparams);
            users_round.end(dparams);
            if (rc.on) {
                row_cost_drafted(dparams);
            }
            return;
        }

        auto & dp = dparams[0];
        const int32_t n_min = dp.n_min;
        // fork: XBYTE can stop based on a sampled token. Discarding that prefix on n_min would bias p/q verification.
        dp.n_min = 0;
        draft_mtp(dparams);
        dp.n_min = n_min;
        // An empty draft gets no accept(), and restoring a draft checkpoint can overwrite n_last before verification.
        xb[0].on_draft((int) dp.result->size());
    }

    void draft_mtp(common_speculative_draft_params_vec & dparams) {
        auto & ctx_dft = params.ctx_dft;

        common_batch_clear(batch);

        // keep track of which sequences are still drafting
        int n_drafting = 0;
        std::vector<bool> drafting(n_seq);

        const size_t row_bytes = (size_t) n_embd * sizeof(float);

        bool any_drafting = false;
        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            if (dparams[seq_id].drafting) {
                any_drafting = true;
                break;
            }
        }
        if (rc.on && any_drafting) {
            row_cost_plan(dparams);
        }
        // [ROW_COST] a round at a shared depth has no confidence stop
        const bool pipestop_round = pipestop_on && !cdepth && !(rc.on && rc.g.want > 0);
        const auto & ps_cfg = common_q4s_pipestop::cfg();

        if (chain_graph && chain_qwen4exp && any_drafting) {
            const bool q4p_round = common_speculative_q4p_round_enabled();
            const char * full_head_env = std::getenv("LLAMA_MTP_CHAIN_FULL_HEAD");
            const bool full_head_mode = full_head_env && std::strcmp(full_head_env, "1") == 0;
            bool supported = chain_sampled || q4p_round;
            for (llama_seq_id seq_id = 0; supported && seq_id < (llama_seq_id) n_seq; ++seq_id) {
                const auto & dp = dparams[seq_id];
                if (!dp.drafting) {
                    continue;
                }
                if (q4p_round && !full_head_mode && dp.sampling && dp.sampling->temp <= 0.0f && dp.sampling->mirostat == 0) {
                    // Greedy requests use the in-graph argmax chain (chain_k = 0) instead of falling back to sequential MTP.
                    continue;
                }
                int32_t k;
                float temp, top_p, min_p;
                const int32_t bk = dqk_backend_k(dp.sampling);
                // Preserve the ordinary backend top-k support and order before the CPU filters, including ties.
                supported = chain_sampled && params.backend_sampling && dp.sampling && dp.result_q && pq_params_ok(*dp.sampling) &&
                    chain_sampled_params(*dp.sampling, k, temp, top_p, min_p, bk, true) && k == bk;
                if (supported) {
                    auto * cpu_chain = common_sampler_get(pq_sampler(seq_id, *dp.sampling));
                    const int32_t n = llama_sampler_chain_n(cpu_chain);
                    supported = n > 0 && std::strcmp(llama_sampler_name(llama_sampler_chain_get(cpu_chain, n - 1)), "dist") == 0;
                }
            }
            if (!supported) {
                SPC_WRN("%s", "Qwen4exp chain cannot mirror this request's draft sampler; using sequential MTP for this context\n");
                chain_graph = false;
                if (use_dev_h_nextn) {
                    ensure_host_defer();
                    for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                        ensure_host_carry(seq_id);
                    }
                    defer_on_dev = false;
                    defer_state_row.clear();
                    dev_ring_mask = 0;
                }
                // Retire any carried accepted prefix before returning to the ordinary sequential path.
                for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                    if (dparams[seq_id].drafting) {
                        drop_deferred_from(seq_id, dparams[seq_id].pos0);
                    }
                }
                if (!flush_deferred()) {
                    return;
                }
                if (use_dev_h_nextn) {
                    use_dev_h_nextn = false;
                    llama_set_ctx_state_src(ctx_dft, nullptr);
                    llama_set_embeddings_nextn_dev(params.ctx_tgt, false);
                }
                // The flushed input rows remain in the shared batch.
                common_batch_clear(batch);
                const char * env_d = getenv("LLAMA_SPEC_DEFER_CATCHUP");
                defer_enabled = env_d != nullptr && atoi(env_d) != 0;
                if (params.backend_sampling) {
                    const auto & dqk = dqk_cfg();
                    for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                        const auto & dpf = dparams[seq_id];
                        const bool want_pq = dqk.enabled && dpf.drafting && pq_enabled && dpf.sampling && dpf.result_q && pq_params_ok(*dpf.sampling);
                        const int32_t want_k = want_pq
                            ? dqk_backend_k(dpf.sampling)
                            : ((dqk.enabled && !dqk.auto_req) ? dqk_clamp_vocab(dqk.fixed_k) : 10);
                        if (ensure_backend_top_k(seq_id, want_k) && dqk.enabled && (want_pq || !dqk.auto_req)) {
                            dqk_log_engaged_once(want_k);
                        }
                    }
                }
            }
        }

        // chained drafting: one decode drafts n_max tokens for a single sequence.
        // this block must run before the generic defer merge below - it consumes
        // the deferred rows itself and prepends them to the chain batch
        if (chain_graph && any_drafting) {
            llama_seq_id seq_one = -1;
            int n_seq_drafting = 0;
            for (llama_seq_id s = 0; s < (llama_seq_id) n_seq; ++s) {
                if (dparams[s].drafting) {
                    n_seq_drafting++;
                    seq_one = s;
                }
            }

            if (n_seq_drafting == 1) {
                auto & dp = dparams[seq_one];
                auto * smpl = smpls[seq_one].get();
                common_sampler_reset(smpl);

                // effective draft cap: adaptive depth (or n_max), then clamped by the
                // per-call context bound from the server (same as the sequential path)
                n_cap[seq_one] = (adaptive && !pipestop_round) ? adaptive_depth(seq_one) : solo_n_max();
                if (cdepth && !cd_chain_warned) {
                    cd_chain_warned = true;
                    LOG_WRN("%s: --spec-depth-policy cdepth applies to the per-token draft loop; the chained-graph draft path keeps the streak controller\n", __func__);
                }
                if (dp.n_max > 0 && dp.n_max < n_cap[seq_one]) {
                    n_cap[seq_one] = dp.n_max;
                }
                n_own[seq_one] = n_cap[seq_one];
                if (equal_depth_enabled()) {
                    const int c_target = peer_equal_depth_target(dparams, n_cap[seq_one]);
                    int bound = dp.n_max > 0 ? dp.n_max : c_target;
                    const int chain_cap = std::min(batch_capacity, ubatch_capacity);
                    if (chain_cap > 0) {
                        bound = std::min(bound, chain_cap);
                    }
                    n_cap[seq_one] = std::max(n_cap[seq_one], std::min(c_target, bound));
                }
                const int n_chain = n_cap[seq_one];
                if (chain_qwen4exp && n_chain <= 0) {
                    dp.result->clear();
                    if (dp.result_q) {
                        dp.result_q->clear();
                    }
                    n_last[seq_one] = 0;
                    return;
                }

                // deferred rows at or past n_past hold candidates the verify
                // rejected; the committed prefix ends at n_past - 1. Drop them.
                drop_deferred_from(seq_one, dp.pos0);

                // rows of other sequences cannot join a single-sequence chain
                // batch; decode all remaining rows standalone in that case
                bool defer_other = false;
                for (size_t k = 0; k < defer.tok.size(); ++k) {
                    defer_other = defer_other || defer.seq[k] != seq_one;
                }
                if ((defer_other || defer.tok.size() + n_chain > (size_t) std::min(batch_capacity, ubatch_capacity)) && !flush_deferred()) {
                    return;
                }

                common_batch_clear(batch);

                const bool chain_on_dev = use_dev_h_nextn && (defer.tok.empty() || defer_on_dev);
                const int n_catchup = (int) defer.tok.size();
                if (chain_on_dev) {
                    batch_chain.clear();
                    for (int k = 0; k < n_catchup; ++k) {
                        const int32_t idx = batch_chain.add(defer.tok[k], defer.pos[k], defer.seq[k], false);
                        batch_chain.set_embd_state_row(idx, defer_state_row[k]);
                    }
                    rows_riding = defer.seq;
                    clear_defer();
                    ensure_dev_carry(seq_one);
                    const int32_t carry_row = dev_carry_row(seq_one);
                    for (int j = 0; j < n_chain; ++j) {
                        const int32_t idx = batch_chain.add(j == 0 ? dp.id_last : 0, dp.pos0 + j, seq_one, true);
                        batch_chain.set_embd_state_row(idx, carry_row);
                    }
                } else {
                    if (defer_on_dev) {
                        ensure_host_defer();
                        defer_on_dev = false;
                        defer_state_row.clear();
                        dev_ring_mask = 0;
                    }
                    ensure_host_carry(seq_one);
                    // deferred catch-up rows ride along, before the chain rows
                    for (int k = 0; k < n_catchup; ++k) {
                        common_batch_add(batch, defer.tok[k], defer.pos[k], { defer.seq[k] }, false);
                        std::memcpy(batch.embd + (size_t) k * n_embd, defer.embd.data() + (size_t) k * n_embd, row_bytes);
                    }
                    rows_riding = defer.seq;
                    clear_defer();

                    for (int j = 0; j < n_chain; ++j) {
                        common_batch_add(batch, j == 0 ? dp.id_last : 0, dp.pos0 + j, { seq_one }, true);
                        if (j == 0) {
                            std::memcpy(batch.embd + (size_t) n_catchup * n_embd, pending_h[seq_one].data(), row_bytes);
                        } else {
                            std::memset(batch.embd + (size_t) (n_catchup + j) * n_embd, 0, row_bytes);
                        }
                    }
                }

                // The chain batch starts at the deferred catch-up rows, which can sit
                // below the draft KV max from an earlier/rejected draft (position
                // rewind or a repeated decode). Drop the draft cells at/above the
                // batch's own minimum position before decoding so the position
                // consistency check (X < Y) holds; the chain re-writes that region.
                const int32_t chain_n_tokens = chain_on_dev ? batch_chain.size() : batch.n_tokens;
                if (chain_n_tokens > 0) {
                    llama_pos pos_min = chain_on_dev ? batch_chain.tokens[0].pos[0] : batch.pos[0];
                    for (int k = 1; k < chain_n_tokens; ++k) {
                        const llama_pos pk = chain_on_dev ? batch_chain.tokens[k].pos[0] : batch.pos[k];
                        pos_min = std::min(pos_min, pk);
                    }
                    auto * mem_dft = llama_get_memory(ctx_dft);
                    // Normal flow: the chain batch starts right past the draft KV max,
                    // so an overlap means a stale-state producer this trim is papering
                    // over. Log it: a silently firing trim leaves no forensic signal.
                    const llama_pos pos_max_pre = llama_memory_seq_pos_max(mem_dft, seq_one);
                    if (pos_max_pre >= pos_min) {
                        SPC_WRN("stale draft KV for seq %d before chain decode: pos_max %d >= batch start %d, trimming\n",
                                (int) seq_one, (int) pos_max_pre, (int) pos_min);
                    }
                    if (!llama_memory_seq_rm(mem_dft, seq_one, pos_min, -1)) {
                        SPC_ERR("failed to trim draft memory for sequence %d before chain decode\n", (int) seq_one);
                        return;
                    }
                }

                if (dp.result_q) {
                    dp.result_q->clear(); // the argmax chain leaves it empty: id-match verification
                }

                // [#69] sampled chain: the round's uniforms, one per chain step, drawn before the decode
                int32_t s_k     = 0;
                float   s_temp  = 0.0f;
                float   s_top_p = 1.0f;
                float   s_min_p = 0.0f;
                const int32_t chain_bk = (chain_qwen4exp && params.backend_sampling) ? dqk_backend_k(dp.sampling) : 0;
                const bool sampled = chain_sampled && dp.sampling && dp.result_q && pq_params_ok(*dp.sampling) &&
                        chain_sampled_params(*dp.sampling, s_k, s_temp, s_top_p, s_min_p,
                                chain_bk, chain_qwen4exp);
                common_sampler * qwen_cpu_sampler = nullptr;
                if (sampled) {
                    if (dqk_cfg().enabled && chain_qwen4exp && params.backend_sampling) {
                        dqk_log_engaged_once(s_k);
                    }
                    if (chain_qwen4exp) {
                        qwen_cpu_sampler = pq_sampler(seq_one, *dp.sampling);
                        if (!chain_rng_seeded[seq_one]) {
                            chain_rng_qwen[seq_one].seed(common_sampler_get_seed(qwen_cpu_sampler));
                            chain_rng_seeded[seq_one] = 1;
                        }
                        llama_mtp_chain_qwen_uniforms(chain_rng_qwen[seq_one], n_chain, chain_u_host, chain_u);
                    } else {
                        auto & rng = chain_rng[seq_one];
                        if (!chain_rng_seeded[seq_one]) {
                            // independent of the target's and the p/q verifier's streams
                            const uint32_t seed = dp.sampling->seed == LLAMA_DEFAULT_SEED ? std::random_device{}() : (dp.sampling->seed ^ 0x6a09e667u);
                            rng.seed(seed);
                            chain_rng_seeded[seq_one] = 1;
                        }
                        chain_u.resize(n_chain);
                        for (auto & x : chain_u) {
                            x = (float) ((double) (rng() >> 40) * 0x1.0p-24); // Qwen35's existing stream
                        }
                    }
                    llama_set_mtp_chain_sampling(ctx_dft, s_k, s_temp, s_top_p, s_min_p, chain_u.data(), n_chain);
                }

                // TODO(mtp-chain): llama_set_mtp_chain() is provided by the llama API
                // backport (llama-ext.h / llama-context.cpp); the chain decode depends
                // on its in-graph chained sampling writing [token, prob] pairs to logits
                llama_set_mtp_chain(ctx_dft, true);
                const int ret = chain_on_dev
                    ? llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch_chain.get())
                    : llama_decode(ctx_dft, batch);
                llama_set_mtp_chain(ctx_dft, false);
                if (sampled) {
                    llama_set_mtp_chain_sampling(ctx_dft, 0, 0.0f, 0.0f, 0.0f, nullptr, 0);
                }

                if (ret != 0) {
                    SPC_ERR("llama_decode(chain) returned %d\n", ret);
                    return;
                }
                rows_riding.clear();

                // the chain samples greedily in-graph and emits [token id, top prob]
                // pairs as 2-float rows, packed from the start of the logits buffer;
                // no host-side sampling pass runs over the draft logits
                const float * lp = llama_get_logits(ctx_dft);

                auto & result = *dp.result;
                if (sampled) {
                    // [#69] rows of LLAMA_MTP_CHAIN_ROW(s_k) floats: re-derive every step on the host; the tokens and
                    // the q rows handed to the verifier are the host's, so p/q stays exact whatever the GPU drew.
                    // Later rows depend on the GPU token. Qwen repairs a disagreement with ordinary
                    // sampler steps; the existing Qwen35 path stops at that valid prefix.
                    const int32_t W = LLAMA_MTP_CHAIN_ROW(s_k);
                    const int32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(llama_get_model(ctx_dft)));
                    chain_st.rounds++;
                    int32_t n_consumed = 0;
                    std::vector<float> repair_hidden;
                    const bool gate_on   = spec_gate_enabled();
                    const bool gate_top1 = spec_gate_is_top1();
                    float conf_prod = 1.0f; // CONF_STOP / DGATE: running product over kept steps
                    common_q4s_pipestop::round_state ps_chain_st;
                    const int ps_chain_nmin = std::min(ps_cfg.n_min, std::max(1, n_chain));
                    bool ps_chain_stopped = false;
                    common_q4s_pipestop::stop_reason ps_chain_reason = common_q4s_pipestop::STOP_NONE;
                    if (common_spec_dgate_log_enabled()) {
                        dgate_set_log_cap(seq_one, n_chain); // repair may extend to n_cap[seq_one] == n_chain
                    }
                    for (int j = 0; j < n_chain; ++j) {
                        const float * row = lp + (size_t) W*j;
                        std::vector<llama_token_data> q;
                        const int32_t pick = chain_qwen4exp
                            ? llama_mtp_chain_rederive_qwen(row, s_k, common_sampler_get(qwen_cpu_sampler), n_vocab, q)
                            : llama_mtp_chain_rederive(row, s_k, s_temp, s_top_p, s_min_p, (double) chain_u[j], n_vocab, q);
                        if (pick < 0) {
                            chain_st.bad++;
                            break;
                        }
                        ++n_consumed; // the core dist draws before the confidence check, including size-one support
                        if (q[0].p < params.p_min) {
                            break;
                        }
                        if (gate_on) {
                            const int slot = j + 1;
                            const float thr = spec_gate_thr(slot, slot == n_chain);
                            if (thr > 0.0f && conf_prod * q[0].p < thr) {
                                record_gate_stop(slot);
                                break;
                            }
                        }
                        const llama_token id = (llama_token) row[2 + pick];
                        float selected_p = 0.0f;
                        for (const auto & candidate : q) {
                            if (candidate.id == id) {
                                selected_p = candidate.p;
                                break;
                            }
                        }

                        SPC_DBG(" - seq_id %d, sampled chain step %3d: %6d (q %8.3f, u %.6f)%s '%s'\n",
                                seq_one, j, id, selected_p, chain_u[j],
                                (chain_qwen4exp ? row[0] == (float) id : (int32_t) row[1] == pick) ? "" : " [disagreement]",
                                common_token_to_piece(ctx_dft, id).c_str());

                        if (gate_on) {
                            conf_prod *= gate_top1 ? q[0].p : selected_p;
                        }
                        result.push_back(id);
                        if (qwen_cpu_sampler) {
                            common_sampler_accept(qwen_cpu_sampler, id, true);
                        }
                        dp.result_q->push_back(std::move(q));
                        chain_st.steps++;

                        if (pipestop_round &&
                                !ps_chain_st.observe_and_continue(selected_p, (int) result.size(), ps_chain_nmin, n_chain, ps_cfg)) {
                            if ((int) result.size() < n_chain) {
                                ps_chain_stopped = true;
                                ps_chain_reason  = ps_chain_st.reason();
                            }
                            break;
                        }
                        if (gate_on && (int) result.size() < n_chain && gate_stop_after((int) result.size(), conf_prod)) {
                            break; // LLAMA_SPEC_DGATE stopK: keep this step, use no later chain step
                        }

                        const bool mismatch = chain_qwen4exp ? row[0] != (float) id : (int32_t) row[1] != pick;
                        if (mismatch) {
                            chain_st.cut++;
                            if (chain_qwen4exp && j + 1 < n_chain) {
                                const float * h = llama_get_embeddings_nextn_ith(ctx_dft, n_catchup + j);
                                if (h) {
                                    repair_hidden.assign(h, h + n_embd);
                                } else {
                                    ++chain_st.repair_failed;
                                    SPC_ERR("Qwen4exp chain suffix repair has no raw residual for seq %d step %d\n", (int) seq_one, j);
                                }
                            }
                            break;
                        }
                    }

                    if (chain_qwen4exp) {
                        llama_mtp_chain_qwen_commit(chain_rng_qwen[seq_one], n_consumed);
                    }
                    if (!repair_hidden.empty()) {
                        repair_qwen_chain(seq_one, dp, qwen_cpu_sampler, std::move(repair_hidden), conf_prod, s_k,
                                pipestop_round ? &ps_chain_st : nullptr, ps_chain_nmin,
                                pipestop_round ? &ps_chain_stopped : nullptr,
                                pipestop_round ? &ps_chain_reason : nullptr);
                    }
                    if ((int) result.size() < n_chain) {
                        llama_memory_seq_rm(llama_get_memory(ctx_dft), seq_one, dp.pos0 + (llama_pos) result.size(), -1);
                    }
                    if ((chain_st.rounds & 1023) == 0) {
                        chain_log_stats();
                    }

                    n_last[seq_one] = (int) result.size();
                    if (pipestop_round) {
                        const uint64_t kept = (uint64_t) result.size();
                        const bool reached_cap = (int) kept >= n_chain;
                        ps_req[seq_one].record_round(kept, ps_chain_stopped, ps_chain_reason, reached_cap);
                        ps_total.record_round(kept, ps_chain_stopped, ps_chain_reason, reached_cap);
                        if (ps_chain_stopped && (int) kept < n_chain) {
                            const uint64_t wasted = (uint64_t) (n_chain - (int) kept);
                            ps_req[seq_one].wasted_preq += wasted;
                            ps_total.wasted_preq        += wasted;
                        }
                    }
                    if (!adaptive && !pipestop_round && !(gate_on && !dp.result_q->empty()) &&
                            !(batch_draft && !dp.result_q->empty()) &&
                            dp.result->size() < (size_t) (dp.n_min >= 0 ? dp.n_min : params.n_min)) {
                        dp.result->clear();
                        dp.result_q->clear();
                    }
                    return;
                }

                const bool dgate_log_on = spec_slot_log_on();
                if (dgate_log_on) {
                    if (dgate_log_slots.size() < n_seq) {
                        dgate_log_slots.resize(n_seq);
                    }
                    dgate_log_slots[seq_one].clear();
                    dgate_set_log_cap(seq_one, n_chain);
                }

                const int stride = 2;
                common_q4s_pipestop::round_state ps_chain_st;
                const int ps_chain_nmin = std::min(ps_cfg.n_min, std::max(1, n_chain));
                bool ps_chain_stopped = false;
                common_q4s_pipestop::stop_reason ps_chain_reason = common_q4s_pipestop::STOP_NONE;
                for (int j = 0; j < n_chain; ++j) {
                    const llama_token id = (llama_token) lp[stride*j + 0];
                    const float       p  =               lp[stride*j + 1];

                    SPC_DBG(" - seq_id %d, chain candidate %3d: %6d (%8.3f) '%s'\n",
                            seq_one, j, id, p,
                            common_token_to_piece(ctx_dft, id).c_str());

                    if (p < params.p_min) {
                        break;
                    }

                    result.push_back(id);
                    if (dgate_log_on) {
                        dgate_log_slots[seq_one].emplace_back(p, p);
                    }

                    if (pipestop_round &&
                            !ps_chain_st.observe_and_continue(p, (int) result.size(), ps_chain_nmin, n_chain, ps_cfg)) {
                        if ((int) result.size() < n_chain) {
                            ps_chain_stopped = true;
                            ps_chain_reason  = ps_chain_st.reason();
                        }
                        break;
                    }

                    if ((int) result.size() >= n_chain) {
                        break;
                    }
                }

                if (pipestop_round && (int) result.size() < n_chain) {
                    llama_memory_seq_rm(llama_get_memory(ctx_dft), seq_one, dp.pos0 + (llama_pos) result.size(), -1);
                }

                n_last[seq_one] = (int) result.size();
                if (pipestop_round) {
                    const uint64_t kept = (uint64_t) result.size();
                    const bool reached_cap = (int) kept >= n_chain;
                    ps_req[seq_one].record_round(kept, ps_chain_stopped, ps_chain_reason, reached_cap);
                    ps_total.record_round(kept, ps_chain_stopped, ps_chain_reason, reached_cap);
                    if (ps_chain_stopped && (int) kept < n_chain) {
                        const uint64_t wasted = (uint64_t) (n_chain - (int) kept);
                        ps_req[seq_one].wasted_preq += wasted;
                        ps_total.wasted_preq        += wasted;
                    }
                }

                // the adaptive controller decides its own depth, so the generic n_min
                // draft cutoff does not apply to it
                if (!adaptive && !pipestop_round && dp.result->size() < (size_t) (dp.n_min >= 0 ? dp.n_min : params.n_min)) {
                    dp.result->clear();
                }
                return;
            }
        }

        // [MTP-BATCH] LLAMA_MTP_BATCH_DRAFT=1: batch >= 2 active slots into one chained MTP decode
        // (step-major layout: all S active slots share every MTP layer + LM head matmul per step, with
        // zero inter-step host round-trips). Falls through to the sequential loop for 1 slot, lockstep
        // multi-user pipestop, or unsupported params.
        bool batch_caps_precomputed = false;
        if (batch_draft && any_drafting && !cdepth && !(pipestop_round && equal_depth_enabled())) {
            std::vector<llama_seq_id> active_seqs;
            active_seqs.reserve(n_seq);
            for (llama_seq_id s = 0; s < (llama_seq_id) n_seq; ++s) {
                if (dparams[s].drafting) {
                    active_seqs.push_back(s);
                }
            }
            const size_t S = active_seqs.size();
            if (S >= 2) {
                const char * env_cs = std::getenv("LLAMA_SPEC_CHAIN_SAMPLED");
                const bool sampled_chain_disabled = env_cs != nullptr && std::strcmp(env_cs, "0") == 0;
                const int32_t eff_vocab = llama_mtp_chain_vocab_limit(ctx_dft);

                bool    can_batch     = true;
                bool    batch_sampled = false;
                int32_t s_k     = 0;
                float   s_temp  = 0.0f;
                float   s_top_p = 1.0f;
                float   s_min_p = 0.0f;
                for (size_t si = 0; can_batch && si < S; ++si) {
                    const auto & dp = dparams[active_seqs[si]];
                    const bool want_pq = pq_enabled && dp.sampling && dp.result_q && pq_params_ok(*dp.sampling);
                    int32_t ki = 0;
                    float ti = 0.0f, pi = 1.0f, mi = 0.0f;
                    if (want_pq) {
                        if (sampled_chain_disabled ||
                                !chain_sampled_params(*dp.sampling, ki, ti, pi, mi, 0, false) ||
                                ki > eff_vocab) {
                            can_batch = false;
                            break;
                        }
                    }
                    if (si == 0) {
                        batch_sampled = want_pq;
                        s_k     = ki;
                        s_temp  = ti;
                        s_top_p = pi;
                        s_min_p = mi;
                    } else if (want_pq != batch_sampled ||
                            (batch_sampled && (ki != s_k || ti != s_temp || pi != s_top_p || mi != s_min_p))) {
                        can_batch = false;
                    }
                }

                int n_chain = 0;
                if (can_batch) {
                    int c_max = 0;
                    for (llama_seq_id seq_id : active_seqs) {
                        const auto & dp = dparams[seq_id];
                        int cap = (adaptive && !pipestop_round) ? adaptive_depth(seq_id) : solo_n_max();
                        if (dp.n_max > 0 && dp.n_max < cap) {
                            cap = dp.n_max;
                        }
                        if (d16.on) {
                            cap = std::min(cap, d16.base); // [DEEP16] several users draft together: the base depth, no deep pass
                        }
                        n_cap[seq_id] = cap;
                        n_own[seq_id] = cap;
                        c_max = std::max(c_max, cap);
                    }
                    batch_caps_precomputed = true;
                    if (equal_depth_enabled()) {
                        c_max = peer_equal_depth_target(dparams, c_max);
                        for (llama_seq_id seq_id : active_seqs) {
                            const int bound = dparams[seq_id].n_max > 0 ? dparams[seq_id].n_max : c_max;
                            n_cap[seq_id] = std::max(n_cap[seq_id], std::min(c_max, bound));
                        }
                    }
                    n_chain = n_cap[active_seqs[0]];
                    constexpr size_t k_batch_chain_max_rows = 30; // matches plan slots 35..63 & metadata budget
                    can_batch = n_chain >= 1 &&
                            (size_t) n_chain * S <= k_batch_chain_max_rows &&
                            (size_t) n_chain * S <= (size_t) std::min(batch_capacity, ubatch_capacity);
                    for (size_t si = 1; can_batch && si < S; ++si) {
                        if (n_cap[active_seqs[si]] != n_chain) {
                            can_batch = false;
                        }
                    }
                }

                if (can_batch) {
                    for (llama_seq_id seq_id : active_seqs) {
                        drop_deferred_from(seq_id, dparams[seq_id].pos0);
                    }
                    if (!defer.tok.empty()) {
                        if (!flush_deferred()) {
                            return;
                        }
                    }

                    common_batch_clear(batch);
                    auto * mem_dft = llama_get_memory(ctx_dft);
                    for (llama_seq_id seq_id : active_seqs) {
                        auto & dp = dparams[seq_id];
                        ensure_host_carry(seq_id);
                        const llama_pos pos_max_pre = llama_memory_seq_pos_max(mem_dft, seq_id);
                        if (pos_max_pre >= dp.pos0) {
                            SPC_WRN("stale draft KV for seq %d before batched chain decode: pos_max %d >= pos0 %d, trimming\n",
                                    (int) seq_id, (int) pos_max_pre, (int) dp.pos0);
                            if (!llama_memory_seq_rm(mem_dft, seq_id, dp.pos0, -1)) {
                                SPC_ERR("failed to trim draft memory for sequence %d before batched chain decode\n", (int) seq_id);
                                return;
                            }
                        }
                    }

                    // Step-major batch: [step 0: s_0..s_{S-1}, step 1: s_0..s_{S-1}, ...]
                    for (int j = 0; j < n_chain; ++j) {
                        for (size_t si = 0; si < S; ++si) {
                            const llama_seq_id seq_id = active_seqs[si];
                            const auto & dp = dparams[seq_id];
                            common_batch_add(batch, j == 0 ? dp.id_last : 0, dp.pos0 + j, { seq_id }, true);
                            const size_t row_idx = (size_t) j * S + si;
                            if (j == 0) {
                                std::memcpy(batch.embd + row_idx * (size_t) n_embd, pending_h[seq_id].data(), row_bytes);
                            } else {
                                std::memset(batch.embd + row_idx * (size_t) n_embd, 0, row_bytes);
                            }
                        }
                    }

                    if (batch_sampled) {
                        chain_u.resize((size_t) n_chain * S);
                        for (size_t si = 0; si < S; ++si) {
                            const llama_seq_id seq_id = active_seqs[si];
                            const auto & dp = dparams[seq_id];
                            auto & rng = chain_rng[seq_id];
                            if (!chain_rng_seeded[seq_id]) {
                                const uint32_t seed = dp.sampling->seed == LLAMA_DEFAULT_SEED
                                        ? std::random_device{}()
                                        : (dp.sampling->seed ^ 0x6a09e667u);
                                rng.seed(seed);
                                chain_rng_seeded[seq_id] = 1;
                            }
                            for (int j = 0; j < n_chain; ++j) {
                                chain_u[(size_t) j * S + si] = (float) ((double) (rng() >> 40) * 0x1.0p-24);
                            }
                        }
                        llama_set_mtp_chain_sampling(ctx_dft, s_k, s_temp, s_top_p, s_min_p,
                                chain_u.data(), (int32_t) ((size_t) n_chain * S));
                    }

                    llama_set_mtp_chain(ctx_dft, true);
                    const int ret = llama_decode(ctx_dft, batch);
                    llama_set_mtp_chain(ctx_dft, false);
                    if (batch_sampled) {
                        llama_set_mtp_chain_sampling(ctx_dft, 0, 0.0f, 0.0f, 0.0f, nullptr, 0);
                    }

                    if (ret == -4) {
                        // Effective ubatch could not hold the indivisible chain: fall through cleanly to sequential.
                        common_batch_clear(batch);
                    } else if (ret != 0) {
                        SPC_ERR("llama_decode(batch-mtp-chain) returned %d\n", ret);
                        return;
                    } else {
                        for (llama_seq_id seq_id : active_seqs) {
                            auto & dp = dparams[seq_id];
                            common_sampler_reset(smpls[seq_id].get());
                            if (dp.result_q) {
                                dp.result_q->clear();
                            }
                            spec_ple_hint(params.ctx_tgt, dp, nullptr);
                        }

                        if (!batch_draft_logged) {
                            batch_draft_logged = true;
                            LOG_INF("%s: [MTP-BATCH] engaged: %zu active slots x %d steps in 1 MTP chain decode (sampled=%d, top_k=%d)\n",
                                    __func__, S, n_chain, batch_sampled ? 1 : 0, batch_sampled ? s_k : 0);
                        }

                        const float * lp = llama_get_logits(ctx_dft);
                        const bool gate_on      = spec_gate_enabled();
                        const bool gate_top1    = spec_gate_is_top1();
                        const bool dgate_log_on = spec_slot_log_on();
                        if (dgate_log_on && dgate_log_slots.size() < n_seq) {
                            dgate_log_slots.resize(n_seq);
                        }
                        const int32_t W = batch_sampled ? LLAMA_MTP_CHAIN_ROW(s_k) : 2;
                        const int32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(llama_get_model(ctx_dft)));
                        if (batch_sampled) {
                            chain_st.rounds += S;
                        }

                        for (size_t si = 0; si < S; ++si) {
                            const llama_seq_id seq_id = active_seqs[si];
                            auto & dp = dparams[seq_id];
                            auto & result = *dp.result;
                            if (dgate_log_on) {
                                dgate_log_slots[seq_id].clear();
                                dgate_set_log_cap(seq_id, n_chain);
                            }

                            float conf_prod = 1.0f;
                            common_q4s_pipestop::round_state ps_chain_st;
                            const int ps_chain_nmin = std::min(ps_cfg.n_min, std::max(1, n_chain));
                            bool ps_chain_stopped = false;
                            common_q4s_pipestop::stop_reason ps_chain_reason = common_q4s_pipestop::STOP_NONE;

                            for (int j = 0; j < n_chain; ++j) {
                                const float * row = lp + (size_t) ((size_t) j * S + si) * (size_t) W;
                                if (batch_sampled) {
                                    std::vector<llama_token_data> q;
                                    const int32_t pick = llama_mtp_chain_rederive(
                                            row, s_k, s_temp, s_top_p, s_min_p,
                                            (double) chain_u[(size_t) j * S + si], n_vocab, q);
                                    if (pick < 0) {
                                        chain_st.bad++;
                                        break;
                                    }
                                    if (q[0].p < params.p_min) {
                                        break;
                                    }
                                    if (gate_on) {
                                        const int slot = j + 1;
                                        const float thr = spec_gate_thr(slot, slot == n_chain);
                                        if (thr > 0.0f && conf_prod * q[0].p < thr) {
                                            record_gate_stop(slot);
                                            break;
                                        }
                                    }
                                    const llama_token id = (llama_token) row[2 + pick];
                                    float selected_p = 0.0f;
                                    for (const auto & candidate : q) {
                                        if (candidate.id == id) {
                                            selected_p = candidate.p;
                                            break;
                                        }
                                    }
                                    if (gate_on) {
                                        conf_prod *= gate_top1 ? q[0].p : selected_p;
                                    }
                                    result.push_back(id);
                                    dp.result_q->push_back(std::move(q));
                                    chain_st.steps++;

                                    if (pipestop_round &&
                                            !ps_chain_st.observe_and_continue(selected_p, (int) result.size(), ps_chain_nmin, n_chain, ps_cfg)) {
                                        if ((int) result.size() < n_chain) {
                                            ps_chain_stopped = true;
                                            ps_chain_reason  = ps_chain_st.reason();
                                        }
                                        break;
                                    }
                                    if (gate_on && (int) result.size() < n_chain && gate_stop_after((int) result.size(), conf_prod)) {
                                        break; // LLAMA_SPEC_DGATE stopK
                                    }
                                    if ((int32_t) row[1] != pick) {
                                        chain_st.cut++;
                                        break;
                                    }
                                } else {
                                    const llama_token id = (llama_token) row[0];
                                    const float       p  =               row[1];
                                    if (p < params.p_min) {
                                        break;
                                    }
                                    if (gate_on) {
                                        const int slot = j + 1;
                                        const float thr = spec_gate_thr(slot, slot == n_chain);
                                        if (thr > 0.0f && conf_prod * p < thr) {
                                            record_gate_stop(slot);
                                            break;
                                        }
                                        conf_prod *= p;
                                    }
                                    result.push_back(id);
                                    if (dp.result_q) {
                                        dp.result_q->emplace_back(); // id-match row, keeps result_q aligned with result
                                    }
                                    if (dgate_log_on) {
                                        dgate_log_slots[seq_id].emplace_back(p, p);
                                    }
                                    if (pipestop_round &&
                                            !ps_chain_st.observe_and_continue(p, (int) result.size(), ps_chain_nmin, n_chain, ps_cfg)) {
                                        if ((int) result.size() < n_chain) {
                                            ps_chain_stopped = true;
                                            ps_chain_reason  = ps_chain_st.reason();
                                        }
                                        break;
                                    }
                                    if (gate_on && (int) result.size() < n_chain && gate_stop_after((int) result.size(), conf_prod)) {
                                        break; // LLAMA_SPEC_DGATE stopK
                                    }
                                }
                            }

                            // Determine final retained length (including n_min cutoff) before trimming KV and recording n_last.
                            // For exact p/q sampled drafts, never retrospectively discard a valid sampled prefix on n_min
                            // (dropping earlier steps conditioned on later logits would bias the retained proposal distribution).
                            if (!adaptive && !pipestop_round && !batch_sampled &&
                                    dp.result->size() < (size_t) (dp.n_min >= 0 ? dp.n_min : params.n_min)) {
                                dp.result->clear();
                                if (dp.result_q) {
                                    dp.result_q->clear();
                                }
                            }

                            if ((int) result.size() < n_chain) {
                                llama_memory_seq_rm(mem_dft, seq_id, dp.pos0 + (llama_pos) result.size(), -1);
                            }
                            n_last[seq_id] = (int) result.size();
                            if (pipestop_round) {
                                const uint64_t kept = (uint64_t) result.size();
                                const bool reached_cap = (int) kept >= n_chain;
                                ps_req[seq_id].record_round(kept, ps_chain_stopped, ps_chain_reason, reached_cap);
                                ps_total.record_round(kept, ps_chain_stopped, ps_chain_reason, reached_cap);
                                if (ps_chain_stopped && (int) kept < n_chain) {
                                    const uint64_t wasted = (uint64_t) (n_chain - (int) kept);
                                    ps_req[seq_id].wasted_preq += wasted;
                                    ps_total.wasted_preq        += wasted;
                                }
                            }
                        }

                        if (batch_sampled && (chain_st.rounds & 1023) < S) {
                            chain_log_stats();
                        }
                        return;
                    }
                }
            }
        }

        // deferred catch-up rows ride along with the first draft decode. They carry
        // earlier positions, so they must precede the draft rows: recurrent state
        // advances in batch order. If nothing drafts this round they stay deferred
        // and process() flushes them later.
        //
        // For every seq drafting this round, deferred rows at or past its n_past are
        // candidates the verify just rejected (the committed prefix ends at
        // n_past - 1, same as the chain path). Merging them would decode a rejected
        // token and this round's first draft row at the same position in the same
        // batch: duplicate-position draft KV cells, no X < Y error, silent quality
        // loss. Only reachable at n_parallel > 1 (a single drafting seq takes the
        // chain path, which already drops these).
        if (any_drafting && !defer.tok.empty()) {
            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                if (dparams[seq_id].drafting) {
                    drop_deferred_from(seq_id, dparams[seq_id].pos0);
                }
            }
        }
        const bool use_win_defer_step0 = any_drafting && win_defer && device_feedback && use_dev_h_nextn &&
                !chain_graph && !chain_heads && n_seq == 1;
        if (use_win_defer_step0) {
            const size_t fused_max = (size_t) std::min<int32_t>(16, std::min(batch_capacity, ubatch_capacity));
            if (!defer.tok.empty() && (!defer_on_dev || defer.tok.size() + 1 > fused_max)) {
                if (!flush_deferred()) {
                    return;
                }
                common_batch_clear(batch);
            }
        } else {
            if (any_drafting && defer.tok.size() > (size_t) defer_capacity()) {
                if (!flush_deferred()) {
                    return;
                }
                common_batch_clear(batch);
            }
            if (any_drafting && !defer.tok.empty()) {
                ensure_host_defer();
                // Trim any stale draft KV at/above the deferred batch's minimum position per sequence
                // before merging catch-up + draft-0 into a single decode batch.
                auto * mem_dft = llama_get_memory(ctx_dft);
                for (llama_seq_id s = 0; s < (llama_seq_id) n_seq; ++s) {
                    llama_pos pos_min = -1;
                    for (size_t k = 0; k < defer.pos.size(); ++k) {
                        if (defer.seq[k] == s) {
                            pos_min = pos_min < 0 ? defer.pos[k] : std::min(pos_min, defer.pos[k]);
                        }
                    }
                    if (pos_min >= 0) {
                        const llama_pos pos_max_pre = llama_memory_seq_pos_max(mem_dft, s);
                        if (pos_max_pre >= pos_min) {
                            if (!llama_memory_seq_rm(mem_dft, s, pos_min, -1)) {
                                SPC_ERR("failed to trim draft memory before fused catch-up+draft0 for seq %d at pos %d\n",
                                        (int) s, (int) pos_min);
                                return;
                            }
                        }
                    }
                }
                for (size_t k = 0; k < defer.tok.size(); ++k) {
                    common_batch_add(batch, defer.tok[k], defer.pos[k], { defer.seq[k] }, false);
                    std::memcpy(batch.embd + (size_t) (batch.n_tokens - 1) * n_embd, defer.embd.data() + k * (size_t) n_embd, row_bytes);
                }
                rows_riding = defer.seq;
                clear_defer();
            }
        }

        const bool step0_dev_h = !use_win_defer_step0 && use_dev_h_nextn && win_h_dev && device_feedback && !chain_graph && !chain_heads && !defer_enabled && n_seq == 1;
        bool step0_fused_ext = false;
        int32_t step0_src_row = -1;
        llama_seq_id step0_seq_id = 0;
        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];

            if (!dp.drafting) {
                continue;
            }

            if (dqk_cfg().enabled && params.backend_sampling) {
                const bool want_pq = pq_enabled && dp.sampling && dp.result_q && pq_params_ok(*dp.sampling);
                const int32_t want_k = want_pq
                    ? dqk_backend_k(dp.sampling)
                    : (dqk_cfg().auto_req ? 10 : dqk_clamp_vocab(dqk_cfg().fixed_k));
                if (ensure_backend_top_k(seq_id, want_k) && (want_pq || !dqk_cfg().auto_req)) {
                    dqk_log_engaged_once(want_k);
                }
            } else if (is_nemochonk && params.backend_sampling && !llama_nano_draft_shortlist_force_off()) {
                // [NANO-SHORTLIST] Match backend top-k to the request's top_k (<= 64) under standard chat
                // sampling (e.g. temp=1.0, top_k=20, top_p=0.95) so the 64K prefix shortlist never drops
                // candidates 11..20 or falls back to CPU full-vocab logits.
                const bool want_pq = pq_enabled && dp.sampling && dp.result_q && pq_params_ok(*dp.sampling);
                int32_t want_k = 10;
                if (want_pq && dp.sampling != nullptr) {
                    bool has_top_k = false;
                    for (const auto st : dp.sampling->samplers) {
                        if (st == COMMON_SAMPLER_TYPE_TOP_K) {
                            has_top_k = true;
                            break;
                        }
                    }
                    want_k = (has_top_k && dp.sampling->top_k > 0)
                            ? std::min<int32_t>(dp.sampling->top_k, 64)
                            : 64;
                }
                want_k = dqk_clamp_vocab(want_k);
                (void) ensure_backend_top_k(seq_id, want_k);
            }

            n_drafting++;
            drafting[seq_id] = true;
            common_sampler_reset(smpls[seq_id].get());
            // do not reset q_smpls here: reset reseeds the RNG, so each round would reuse the same draws (reset is in begin())
            if (dp.result_q) {
                dp.result_q->clear();
            }

            // effective draft cap for this step: adaptive depth (or the user n_max),
            // then clamped by the per-call context bound from the server
            if (!batch_caps_precomputed) {
                n_cap[seq_id] = (adaptive && !cdepth && !pipestop_round) ? adaptive_depth(seq_id) : solo_n_max();
                if (cdepth) {
                    cd_state[seq_id].begin_round();
                }
                if (dp.n_max > 0 && dp.n_max < n_cap[seq_id]) {
                    n_cap[seq_id] = dp.n_max;
                }
                if (d16.on) {
                    // [DEEP16] normal width at most the base depth; the deep pass is decided when the draft reaches it
                    n_cap[seq_id] = std::min(n_cap[seq_id], d16.base);
                    const bool d16_ok = !cdepth && !pipestop_round && !chain_heads && !same_position_draft && n_cap[seq_id] == d16.base;
                    d16_cap[seq_id]  = d16_ok ? d16.deep_cap(params.n_max, dp.n_max) : 0;
                    d16_deep[seq_id] = 0;
                    d16_est[seq_id].reset();
                }

                n_own[seq_id] = n_cap[seq_id];
            }
            wc_prod[seq_id] = 1.0f;
            wc_cut[seq_id]  = 0;

            if (use_win_defer_step0) {
                batch_chain.clear();
                for (size_t k = 0; k < defer.tok.size(); ++k) {
                    const int32_t idx = batch_chain.add(defer.tok[k], defer.pos[k], defer.seq[k], false);
                    batch_chain.set_embd_state_row(idx, defer_state_row[k]);
                }
                rows_riding = defer.seq;
                clear_defer();
                ensure_dev_carry(seq_id);
                const int32_t idx = batch_chain.add(dp.id_last, dp.pos0, seq_id, true);
                batch_chain.set_embd_state_row(idx, dev_carry_row(seq_id));
                llama_pos pos_min = batch_chain.tokens[0].pos[0];
                for (size_t k = 1; k < batch_chain.tokens.size(); ++k) {
                    pos_min = std::min(pos_min, batch_chain.tokens[k].pos[0]);
                }
                auto * mem_dft = llama_get_memory(ctx_dft);
                const llama_pos pos_max_pre = llama_memory_seq_pos_max(mem_dft, seq_id);
                if (pos_max_pre >= pos_min) {
                    if (!llama_memory_seq_rm(mem_dft, seq_id, pos_min, -1)) {
                        SPC_ERR("failed to trim draft memory before fused step 0 for seq %d at pos %d\n", (int) seq_id, (int) pos_min);
                        return;
                    }
                }
                step0_fused_ext = true;
                step0_seq_id    = seq_id;
                spec_ple_hint(params.ctx_tgt, dp, nullptr);
                i_last[seq_id] = batch_chain.size() - 1;
            } else if (step0_dev_h) {
                ensure_dev_carry(seq_id);
                step0_src_row = dev_carry_row(seq_id);
                step0_seq_id  = seq_id;
                common_batch_add(batch, dp.id_last, dp.pos0, { seq_id }, true);
                spec_ple_hint(params.ctx_tgt, dp, nullptr);
                i_last[seq_id] = batch.n_tokens - 1;
            } else {
                ensure_host_carry(seq_id);
                common_batch_add(batch, dp.id_last, dp.pos0, { seq_id }, true);
                std::memcpy(batch.embd + (size_t) (batch.n_tokens - 1) * n_embd, pending_h[seq_id].data(), row_bytes);
                spec_ple_hint(params.ctx_tgt, dp, nullptr);
                i_last[seq_id] = batch.n_tokens - 1;
            }

            if (chain_heads) {
                chain_h[seq_id].assign(pending_h[seq_id].begin(), pending_h[seq_id].end());
            }
        }

        // [PARW] equal-depth multi-seq drafting: the target verifies every slot in one batch, and a hybrid/recurrent
        // target splits that batch into one ubatch (a full pass over the weights) per distinct draft length
        // (llama_batch_allocr::split_equal). With per-slot adaptive depths (3 vs 4) --parallel 4 ran 2-4 weight passes
        // per round. Draft every seq to the round's deepest cap (each still bounded by its own context limit dp.n_max);
        // the extra tokens are verified like any draft (lossless), and the adaptive controller still sees only the
        // seq's own depth (accept()). LLAMA_SPEC_EQUAL_DEPTH=0 turns it off.
        if (equal_depth_enabled()) {
            int c_max = 0;
            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                if (drafting[seq_id]) {
                    c_max = std::max(c_max, n_cap[seq_id]);
                }
            }
            c_max = peer_equal_depth_target(dparams, c_max);
            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                if (drafting[seq_id]) {
                    const int bound = dparams[seq_id].n_max > 0 ? dparams[seq_id].n_max : c_max;
                    n_cap[seq_id] = std::max(n_cap[seq_id], std::min(c_max, bound));
                }
            }
        }
        if (d16.on && n_drafting > 1) {
            std::fill(d16_cap.begin(), d16_cap.end(), 0); // [DEEP16] one drafting sequence only (keeps equal depth)
        }

        int i = 0;

        // GPU Tail Speculative Draft-Ahead (LLAMA_MTP_DRAFT_AHEAD=1):
        // Verify host-side preconditions and, on hit, skip step 0 prep + forward pass completely.
        bool    ahead_hit        = false;
        int32_t ahead_sample_idx = -1;
        if (draft_ahead_on && llama_mtp_ahead_in_flight(ctx_dft)) {
            const bool single_slot = (n_drafting == 1 && n_seq >= 1 && drafting[0]);
            const llama_seq_id s0 = 0;
            const auto & dp0 = dparams[s0];
            const bool grammar_changed = ahead_grammar_changed ||
                    (dp0.sampling != nullptr && !dp0.sampling->grammar.empty());
            const int32_t cap0 = single_slot ? n_cap[s0] : 0;
            const int32_t acc0 = ahead_last_accept_valid ? ahead_last_accepted : -1;
            ahead_hit = llama_mtp_ahead_try_consume(ctx_dft, s0, acc0, dp0.id_last, dp0.pos0,
                    cap0, single_slot, ahead_stopped_or_eos, ahead_prefill_int,
                    grammar_changed, ahead_vocab_changed, &ahead_sample_idx);
            ahead_last_accept_valid = false;
            if (ahead_hit) {
                ahead_fallback.clear();
                i_last[s0] = ahead_sample_idx;
            } else {
                // Miss: private scratch discarded, committed KV untouched.
                // When single-slot catch-up rows + step 0 fit in one ubatch, fuse them into a single
                // batched decode (skipping MoE FFN on catch-up rows via nemochonk.cpp pre-FFN slice).
                const size_t cap = (size_t) std::min(batch_capacity, ubatch_capacity);
                size_t n_keep_fb = ahead_fallback.tok.size();
                if (single_slot && dp0.pos0 >= 0) {
                    n_keep_fb = 0;
                    while (n_keep_fb < ahead_fallback.tok.size() && ahead_fallback.pos[n_keep_fb] < dp0.pos0) {
                        ++n_keep_fb;
                    }
                }
                if (is_nemochonk && single_slot && n_keep_fb > 0 && n_keep_fb + 1 <= cap) {
                    auto * mem_dft = llama_get_memory(ctx_dft);
                    const llama_pos pos_min = ahead_fallback.pos[0];
                    rows_riding.assign(ahead_fallback.seq.begin(), ahead_fallback.seq.begin() + n_keep_fb);
                    if (llama_memory_seq_pos_max(mem_dft, s0) >= pos_min) {
                        if (!llama_memory_seq_rm(mem_dft, s0, pos_min, -1)) {
                            ahead_fallback.clear();
                            return;
                        }
                    }
                    common_batch_clear(batch);
                    for (size_t k = 0; k < n_keep_fb; ++k) {
                        common_batch_add(batch, ahead_fallback.tok[k], ahead_fallback.pos[k], { ahead_fallback.seq[k] }, false);
                        std::memcpy(batch.embd + (size_t) (batch.n_tokens - 1) * n_embd,
                                    ahead_fallback.embd.data() + k * (size_t) n_embd, row_bytes);
                    }
                    ahead_fallback.clear();
                    ensure_host_carry(s0);
                    common_batch_add(batch, dp0.id_last, dp0.pos0, { s0 }, true);
                    std::memcpy(batch.embd + (size_t) (batch.n_tokens - 1) * n_embd, pending_h[s0].data(), row_bytes);
                    i_last[s0] = batch.n_tokens - 1;
                } else {
                    if (!flush_ahead_fallback(single_slot ? dp0.pos0 : -1)) {
                        return;
                    }
                    if (single_slot) {
                        common_batch_clear(batch);
                        ensure_host_carry(s0);
                        common_batch_add(batch, dp0.id_last, dp0.pos0, { s0 }, true);
                        std::memcpy(batch.embd, pending_h[s0].data(), row_bytes);
                        i_last[s0] = 0;
                    }
                }
            }
        } else if (draft_ahead_on && !ahead_fallback.empty()) {
            const llama_pos pos_lim = (n_seq >= 1 && drafting[0]) ? dparams[0].pos0 : -1;
            if (!flush_ahead_fallback(pos_lim)) {
                return;
            }
            if (n_drafting == 1 && n_seq >= 1 && drafting[0]) {
                common_batch_clear(batch);
                ensure_host_carry(0);
                common_batch_add(batch, dparams[0].id_last, dparams[0].pos0, { 0 }, true);
                std::memcpy(batch.embd, pending_h[0].data(), row_bytes);
                i_last[0] = 0;
            }
        }

        // [RTPORT] pipelined guess steps: while the card runs step i, the host already queues step i + 1 (batch,
        // memory slot, graph reuse, inputs, launch); that step's first kernel waits on the card for the token row the
        // host publishes right after drawing token i. Only when step i + 1 is certain to run (fixed cap this round, no
        // confidence stop), so no card time is spent on a step that gets thrown away.
        llama_seq_id pipe_seq = 0;
        if (mtp_pipe) {
            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                if (drafting[seq_id]) {
                    pipe_seq = seq_id;
                }
            }
        }
        const bool gate_on      = spec_gate_enabled();
        const bool gate_top1    = spec_gate_is_top1();
        const bool dgate_log_on = spec_slot_log_on();
        if (dgate_log_on) {
            if (dgate_log_slots.size() < n_seq) {
                dgate_log_slots.resize(n_seq);
            }
            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                if (drafting[seq_id]) {
                    dgate_log_slots[seq_id].clear();
                }
            }
        }
        // CONF_STOP / DGATE decides after each step, so the next step is not queued ahead (as with p_min and CDEPTH)
        const bool pipe_round = mtp_pipe && n_drafting == 1 && !cdepth && !(params.p_min > 0.0f) && !gate_on &&
                !(xbyte && xb[0].pend && xb[0].cfg.conf); // [XBYTE] the confidence stop decides after each step
        std::vector<float> conf_prod(n_seq, 1.0f); // CONF_STOP / DGATE: running product over each seq's kept tokens
        bool pipe_queued = false; // step i is already on the card (queued in the previous iteration)
        std::vector<common_q4s_pipestop::round_state> ps_st(n_seq);
        std::vector<uint8_t> ps_stopped(n_seq, 0);
        std::vector<common_q4s_pipestop::stop_reason> ps_reason(n_seq, common_q4s_pipestop::STOP_NONE);
        std::vector<llama_seq_id> mu_ps_active;
        if (pipestop_round && n_drafting > 1 && equal_depth_enabled()) {
            mu_ps_active.reserve(n_drafting);
        }

        while (n_drafting > 0) {
            const int  n_active_step = n_drafting;
            const bool lockstep_step = pipestop_round && n_active_step > 1 && equal_depth_enabled();
            // each step decodes under a different head, i.e. a different decoder layer, and
            // KV is per layer. process() filled this layer's KV only for positions < pos0
            // (prompt + accepted prefix) — nothing in the draft region yet. so reset the
            // draft region (the seq_rm lower bound is pos0, leaving the prompt KV intact)
            // and select head i so it rebuilds its own layer's KV there; decoding just the
            // latest token would leave its attention reading cells only another head wrote.
            if (chain_heads) {
                auto * mem_dft = llama_get_memory(ctx_dft);
                for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                    if (drafting[seq_id]) {
                        llama_memory_seq_rm(mem_dft, seq_id, dparams[seq_id].pos0, -1);
                    }
                }
                llama_set_nextn_layer_offset(ctx_dft, i);
            }

            int ret = 0;
            if (i == 0 && ahead_hit) {
                // Step 0 already executed on GPU behind verify; consume ready logits/token and h_out directly.
                ret = 0;
            } else if (pipe_round) {
                if (!pipe_queued) {
                    if (i == 0 && step0_fused_ext) {
                        ret = llama_mtp_device_feedback_decode_ext(ctx_dft, batch_chain.get());
                        if (ret == -4) {
                            // Preserve catch-up KV rows via plain decode fallback (device feedback stays invalid for this round).
                            ret = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch_chain.get());
                        }
                        step0_fused_ext = false;
                    } else {
                        if (i == 0 && step0_src_row >= 0) {
                            llama_mtp_device_feedback_set_src_row(ctx_dft, step0_src_row);
                        }
                        ret = llama_mtp_pipe_decode(ctx_dft, batch, i > 0, false);
                        if (ret == -4) {
                            if (i == 0 && step0_src_row >= 0) {
                                llama_mtp_device_feedback_set_src_row(ctx_dft, step0_src_row);
                            }
                            ret = llama_mtp_device_feedback_decode(ctx_dft, batch, i > 0);
                        }
                        if (ret == -4 && i == 0 && step0_src_row >= 0) {
                            ensure_host_carry(step0_seq_id);
                            std::memcpy(batch.embd, pending_h[step0_seq_id].data(), row_bytes);
                            llama_mtp_device_feedback_set_src_row(ctx_dft, -1);
                            ret = llama_mtp_device_feedback_decode(ctx_dft, batch, false);
                        }
                        if (i == 0) {
                            llama_mtp_device_feedback_set_src_row(ctx_dft, -1);
                            step0_src_row = -1;
                        }
                    }
                }
                pipe_queued = false;
                const int ps_n_min_pipe = pipestop_round ? std::min(ps_cfg.n_min, std::max(1, n_cap[pipe_seq])) : 1;
                const bool ps_allow_prequeue = !pipestop_round || ps_st[pipe_seq].should_prequeue_next(i + 1, ps_n_min_pipe, n_cap[pipe_seq]);
                if (ret == 0 && i + 1 < n_cap[pipe_seq] && ps_allow_prequeue) {
                    // the token is a placeholder: the step reads its row from the host once drawn below
                    common_batch_clear(batch);
                    common_batch_add(batch, 0, dparams[pipe_seq].pos0 + i + 1, { pipe_seq }, true);
                    pipe_queued = llama_mtp_pipe_decode(ctx_dft, batch, true, true) == 0;
                }
                if (ret == 0 && !llama_mtp_pipe_step_ok(ctx_dft)) {
                    // never seen: step i waited too long for its token. Drop it and everything after it.
                    if (pipe_queued && pipestop_round) {
                        ps_req[pipe_seq].wasted_preq++;
                        ps_total.wasted_preq++;
                    }
                    llama_mtp_pipe_cancel(ctx_dft);
                    if (pipestop_round) {
                        pipe_queued = false;
                    }
                    llama_memory_seq_rm(llama_get_memory(ctx_dft), pipe_seq, dparams[pipe_seq].pos0 + i, -1);
                    break;
                }
            } else {
                if (i == 0 && step0_fused_ext) {
                    ret = llama_mtp_device_feedback_decode_ext(ctx_dft, batch_chain.get());
                    if (ret == -4) {
                        ret = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch_chain.get());
                    }
                    step0_fused_ext = false;
                } else {
                    if (i == 0 && step0_src_row >= 0) {
                        llama_mtp_device_feedback_set_src_row(ctx_dft, step0_src_row);
                    }
                    ret = device_feedback ? llama_mtp_device_feedback_decode(ctx_dft, batch, i > 0) : llama_decode(ctx_dft, batch);
                    if (ret == -4 && (same_position_draft || is_nemochonk) && device_feedback) {
                        // The context refused the on-device step. Step 0 still carries the host row, so the plain
                        // decode gives the old path's result; for step i > 0, if the previous step extracted host
                        // h_nextn (e.g. Nano fallback), copy it and continue via plain decode, else stop cleanly.
                        if (same_position_draft) {
                            SPC_WRN("[GEMMA4-FB] device feedback refused step %d; falling back to the host path\n", i);
                            device_feedback = false;
                        }
                        if (i == 0) {
                            ret = llama_decode(ctx_dft, batch);
                        } else if (is_nemochonk && batch.n_tokens == 1 && batch.embd != nullptr) {
                            const float * h_prev = llama_get_embeddings_nextn_ith(ctx_dft, -1);
                            if (h_prev != nullptr) {
                                std::memcpy(batch.embd, h_prev, row_bytes);
                                ret = llama_decode(ctx_dft, batch);
                            } else {
                                ret = 0;
                                break;
                            }
                        } else {
                            ret = 0;
                            break;
                        }
                    }
                    if (ret == -4 && i == 0 && step0_src_row >= 0) {
                        ensure_host_carry(step0_seq_id);
                        std::memcpy(batch.embd, pending_h[step0_seq_id].data(), row_bytes);
                        llama_mtp_device_feedback_set_src_row(ctx_dft, -1);
                        ret = llama_mtp_device_feedback_decode(ctx_dft, batch, false);
                    }
                    if (i == 0) {
                        llama_mtp_device_feedback_set_src_row(ctx_dft, -1);
                        step0_src_row = -1;
                    }
                }
            }
            if (ret != 0) {
                SPC_ERR("llama_decode[%d] returned %d\n", i, ret);
                if (pipe_queued) {
                    if (pipestop_round) {
                        ps_req[pipe_seq].wasted_preq++;
                        ps_total.wasted_preq++;
                    }
                    llama_mtp_pipe_cancel(ctx_dft);
                    pipe_queued = false;
                }
                break;
            }
            rows_riding.clear();

            // rebuild the batch for the next step: the growing-KV paths re-add only the
            // new token (the KV already holds the prefix), while chained heads re-add the
            // whole prefix at the next head. dropped sequences are simply not re-added.
            common_batch_clear(batch);

            int   mu_ps_count     = 0;
            float mu_ps_sum_q     = 0.0f;
            float mu_ps_sum_surv  = 0.0f;
            int   mu_ps_nmin_max  = 1;
            int   mu_ps_need_more = 0;
            if (lockstep_step) {
                mu_ps_active.clear();
            }

            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                if (!drafting[seq_id]) {
                    continue;
                }

                auto & dp = dparams.at(seq_id);
                auto & result = *dp.result;

                // exact p/q: sample the draft token from the request-matched distribution and keep that
                // distribution for the verifier; otherwise the drafter's argmax (or coupled Gumbel draw)
                const bool use_shared_gumbel = (dp.shared_gumbel || common_sampler_shared_gumbel_enabled()) && dp.temp > 0.0f;
                bool pq = !use_shared_gumbel && pq_enabled && dp.sampling && dp.result_q && pq_params_ok(*dp.sampling);

                auto * smpl = pq ? pq_sampler(seq_id, *dp.sampling) : smpls[seq_id].get();

                // When step i + 1 was pre-queued on the pipeline, ctx_dft->output_ids was refreshed for that
                // 1-token batch (output_ids[0] == 0), while output slot 0 still holds step i's single output row.
                const int32_t sample_idx = pipe_queued ? 0 : i_last[seq_id];
                if (head_confidence && llama_mtp_get_confidence(ctx_dft, sample_idx) < params.p_min) {
                    drafting[seq_id] = false;
                    n_drafting--;
                    continue;
                }
                llama_token id = common_sampler_sample(smpl, ctx_dft, sample_idx, true);
                const float * h_row = device_feedback ? nullptr : llama_get_embeddings_nextn_ith(ctx_dft, sample_idx);

                if (pq && llama_get_sampled_token_ith(ctx_dft, sample_idx) != LLAMA_TOKEN_NULL) {
                    // the backend chain selected the token itself, so the recorded distribution would not be
                    // the one it was drawn from: this position (and the rest of the draft) is verified by id-match
                    if (!pq_backend_warned) {
                        SPC_WRN("%s", "draft backend sampler returns tokens; p/q drafting falls back to argmax\n");
                        pq_backend_warned = true;
                    }
                    pq = false;
                }

                const auto * cur_p = common_sampler_get_candidates(smpl, true);

                for (int k = 0; k < std::min(3, (int) cur_p->size); ++k) {
                    SPC_DBG(" - seq_id %d, draft candidate %3d, pos %3d: %6d (%8.3f) '%s'\n",
                            seq_id, k, i, cur_p->data[k].id, cur_p->data[k].p,
                            common_token_to_piece(ctx_dft, cur_p->data[k].id).c_str());
                }

                if (!pq) {
                    // add drafted token for each sequence (coupled Philox Gumbel when enabled, else argmax)
                    id = common_spec_pick_shared_gumbel(
                            cur_p, dp, (uint64_t) result.size(), cur_p->data[0].id);
                }

                if (!head_confidence && cur_p->data[0].p < params.p_min) {
                    drafting[seq_id] = false;
                    n_drafting--;

                    continue;
                }

                const float qmax = cur_p->data[0].p;
                if (gate_on) {
                    // Pre-draw gate on 1-based slot K: depends only on kept slots < K and max_x q_K(x), never on q_K(d_K).
                    const int slot = (int) result.size() + 1;
                    const float thr = spec_gate_thr(slot, slot == n_cap[seq_id]);
                    if (thr > 0.0f && conf_prod[seq_id] * qmax < thr) {
                        drafting[seq_id] = false;
                        n_drafting--;
                        record_gate_stop(slot);

                        continue;
                    }
                    if (gate_top1) {
                        conf_prod[seq_id] *= qmax;
                    } else {
                        float q_id = qmax;
                        if (pq) {
                            for (size_t k = 0; k < cur_p->size; ++k) {
                                if (cur_p->data[k].id == id) {
                                    q_id = cur_p->data[k].p;
                                    break;
                                }
                            }
                        }
                        conf_prod[seq_id] *= q_id;
                    }
                }

                common_sampler_accept(smpl, id, true);

                if (dp.result_q) {
                    if (pq) {
                        dp.result_q->emplace_back(cur_p->data, cur_p->data + cur_p->size);
                    } else {
                        dp.result_q->emplace_back(); // id-match row, keeps result_q aligned with result
                    }
                }
                if (dgate_log_on) {
                    dgate_log_slots[seq_id].emplace_back(pq ? -1.0f : qmax, pq ? -1.0f : qmax);
                }

                result.push_back(id);
                // Confidence-gated hybrid tree (LLAMA_NANO_HYBRID_TREE=1): when q0(A) < LO and a sibling B exists,
                // stop drafting after depth 1 so the round skips the depth-2 MTP forward pass (-0.85 ms) and
                // verifies the 3-row 2-child tree [root, A, B] instead of [root, A, A2].
                if (common_nano_hybrid_tree_on() && pq && i == 0 && n_seq == 1 && n_cap[seq_id] >= 2 &&
                        !pipe_queued && dp.result_q && !dp.result_q->empty() && !dp.result_q->back().empty()) {
                    double q0_tot = 0.0, q0_a = 0.0, q0_rem = 0.0;
                    for (const auto & c : dp.result_q->back()) {
                        if (c.p > 0.0f) {
                            q0_tot += (double) c.p;
                            if (c.id == id) {
                                q0_a += (double) c.p;
                            } else {
                                q0_rem += (double) c.p;
                            }
                        }
                    }
                    if (q0_tot > 0.0 && q0_rem > 1e-6 && (q0_a / q0_tot) < (double) common_nano_hybrid_tree_lo()) {
                        drafting[seq_id] = false;
                        n_drafting--;
                        continue;
                    }
                }
                spec_ple_hint(params.ctx_tgt, dp, &result);
                if (d16.on && d16_cap[seq_id] > 0) {
                    d16_est[seq_id].add(cur_p->data[0].p);
                }
                if (gate_on && (int) result.size() < n_cap[seq_id] &&
                        gate_stop_after((int) result.size(), conf_prod[seq_id])) {
                    // LLAMA_SPEC_DGATE stopK: keep this slot, skip the next draft step
                    drafting[seq_id] = false;
                    n_drafting--;
                    continue;
                }
                if (pipestop_round) {
                    float q_used = cur_p->data[0].p;
                    if (pq) {
                        for (size_t k = 0; k < cur_p->size; ++k) {
                            if (cur_p->data[k].id == id) {
                                q_used = cur_p->data[k].p;
                                break;
                            }
                        }
                    }
                    const int ps_n_min_seq = std::min(ps_cfg.n_min, std::max(1, n_cap[seq_id]));
                    const bool go = ps_st[seq_id].observe_and_continue(q_used, (int) result.size(), ps_n_min_seq, n_cap[seq_id], ps_cfg);
                    if (lockstep_step) {
                        mu_ps_count++;
                        mu_ps_sum_q    += std::isfinite(q_used) ? std::clamp(q_used, 0.0f, 1.0f) : 0.0f;
                        mu_ps_sum_surv += ps_st[seq_id].surv;
                        mu_ps_nmin_max  = std::max(mu_ps_nmin_max, ps_n_min_seq);
                        if (go) {
                            mu_ps_need_more++;
                        }
                        mu_ps_active.push_back(seq_id);
                    } else if (!go) {
                        if ((int) result.size() < n_cap[seq_id] && ps_st[seq_id].tripped()) {
                            ps_stopped[seq_id] = 1;
                            ps_reason[seq_id]  = ps_st[seq_id].reason();
                        }
                        drafting[seq_id] = false;
                        n_drafting--;
                        continue;
                    }
                }
                if (adaptive && !cdepth && !pipestop_round && !pipe_round && n_seq == 1 && result.size() <= 3 && weak_cut_enabled()) {
                    wc_prod[seq_id] *= cur_p->data[0].p;
                    if (result.size() == 3) {
                        ++wc_n_rounds;
                        if (n_cap[seq_id] >= 5 && wc_prod[seq_id] < weak_cut_tau()) {
                            n_cap[seq_id] -= 2;
                            wc_cut[seq_id] = 1;
                            if ((++wc_n_cut & 1023) == 0) {
                                SPC_INF("weak-block cut: %llu of %llu rounds (LLAMA_SPEC_WEAK_CUT=0 turns it off)\n",
                                        (unsigned long long) wc_n_cut, (unsigned long long) wc_n_rounds);
                            }
                        }
                    }
                }
                if (cdepth) {
                    // CDEPTH: stop before the next draft step when one more token is not expected to pay for itself.
                    // Uses only the helper's own distributions and already verified history (lossless).
                    const float p1 = cur_p->data[0].p;
                    const float p2 = cur_p->size > 1 ? cur_p->data[1].p : 0.0f;
                    const bool go = cd_state[seq_id].keep_going(cd_model, (int) result.size(), params.n_min_adaptive, p1, p2, params.depth_theta);
                    if (!go && n_cap[seq_id] > (int) result.size()) {
                        n_cap[seq_id] = (int) result.size();
                    }
                }

                if (xbyte && seq_id < (llama_seq_id) xb.size()) {
                    // [XBYTE] the drawn token's confidence replaces its position's mean acceptance in the depth choice
                    float q_x = cur_p->data[0].p;
                    if (pq) {
                        for (size_t k = 0; k < cur_p->size; ++k) {
                            if (cur_p->data[k].id == id) {
                                q_x = cur_p->data[k].p;
                                break;
                            }
                        }
                    }
                    n_cap[seq_id] = xb[seq_id].conf_cap((int) result.size(), q_x, n_cap[seq_id]);
                }

                if (d16.on && d16_cap[seq_id] > 0 && n_cap[seq_id] == d16.base && (int) result.size() == d16.base) {
                    // [DEEP16] host decision before the next draw: drafter's estimated accepted count over the base slots
                    n_d16_checks++;
                    if (d16_est[seq_id].est >= d16.min) {
                        n_cap[seq_id]    = d16_cap[seq_id];
                        d16_deep[seq_id] = 1;
                        n_d16_deep++;
                        if (!d16_logged) {
                            d16_logged = true;
                            SPC_WRN("[DEEP16] ENGAGED: deep round to %d drafts (est %.2f >= %.2f at base %d)\n",
                                    n_cap[seq_id], (double) d16_est[seq_id].est, (double) d16.min, d16.base);
                        }
                    }
                    d16_cap[seq_id] = 0;
                }
                if (n_cap[seq_id] <= (int) result.size()) {
                    drafting[seq_id] = false;
                    n_drafting--;
                    continue;
                }

                if (chain_heads) {
                    // ref: https://github.com/ggml-org/llama.cpp/pull/24340#discussion_r3448031546
                    chain_h[seq_id].insert(chain_h[seq_id].end(), h_row, h_row + n_embd);

                    const int n_rows = (int) result.size() + 1; // id_last + tokens drafted so far
                    for (int t = 0; t < n_rows; ++t) {
                        const llama_token tok = (t == 0) ? dp.id_last : result[t - 1];
                        common_batch_add(batch, tok, dp.pos0 + t, { seq_id }, t == n_rows - 1);
                        std::memcpy(batch.embd + (size_t) (batch.n_tokens - 1) * n_embd,
                                    chain_h[seq_id].data() + (size_t) t * n_embd, row_bytes);
                    }
                } else if (same_position_draft) {
                    // note: with shared memory (e.g. Gemma4 assistants) we use the same position for all draft tokens
                    // ref: https://github.com/huggingface/transformers/blob/effde20942e3f82a1b97449f60b3a48c5ff96145/docs/source/en/model_doc/gemma4_assistant.md?plain=1#L36-L37
                    common_batch_add(batch, id, dp.pos0, { seq_id }, true);
                    if (!device_feedback) {
                        std::memcpy(batch.embd + (size_t) (batch.n_tokens - 1) * n_embd, h_row, row_bytes);
                    }
                } else {
                    // is_mem_shared models with a real trained NextN head (qwen35, qwen4exp, ...)
                    // still draft at incrementing positions, same as the non-shared-memory path
                    common_batch_add(batch, id, dp.pos0 + i + 1, { seq_id }, true);
                    if (!device_feedback) {
                        std::memcpy(batch.embd + (size_t) (batch.n_tokens - 1) * n_embd, h_row, row_bytes);
                    }
                }

                i_last[seq_id] = batch.n_tokens - 1;
            }

            if (lockstep_step && mu_ps_count > 0 && n_drafting > 0 && (i + 1) >= mu_ps_nmin_max) {
                const float mean_q    = mu_ps_sum_q / (float) mu_ps_count;
                const float mean_surv = mu_ps_sum_surv / (float) mu_ps_count;
                const bool trip_step  = ps_cfg.mu_thr_step > 0.0f && mean_q < ps_cfg.mu_thr_step;
                const bool trip_surv  = ps_cfg.mu_thr_surv > 0.0f && mean_surv < ps_cfg.mu_thr_surv;
                if (trip_step || trip_surv || mu_ps_need_more == 0) {
                    common_q4s_pipestop::stop_reason r = common_q4s_pipestop::STOP_NONE;
                    if (trip_step && trip_surv) {
                        r = common_q4s_pipestop::STOP_BOTH;
                    } else if (trip_step) {
                        r = common_q4s_pipestop::STOP_STEP;
                    } else if (trip_surv) {
                        r = common_q4s_pipestop::STOP_SURV;
                    } else {
                        for (llama_seq_id sid : mu_ps_active) {
                            if (ps_st[sid].tripped()) {
                                r = ps_st[sid].reason();
                                break;
                            }
                        }
                    }
                    for (llama_seq_id sid : mu_ps_active) {
                        if (drafting[sid]) {
                            drafting[sid] = false;
                            n_drafting--;
                        }
                        if (r != common_q4s_pipestop::STOP_NONE && (int) dparams[sid].result->size() < n_cap[sid]) {
                            ps_stopped[sid] = 1;
                            ps_reason[sid]  = r;
                        }
                    }
                    common_batch_clear(batch);
                }
            }

            if (pipe_queued) {
                if (drafting[pipe_seq] && batch.n_tokens == 1) {
                    llama_mtp_pipe_supply(ctx_dft, batch.token[0]);
                } else {
                    // stopped after all: release the queued step and drop the K/V row it writes
                    llama_mtp_pipe_cancel(ctx_dft);
                    llama_memory_seq_rm(llama_get_memory(ctx_dft), pipe_seq, dparams[pipe_seq].pos0 + i + 1, -1);
                    pipe_queued = false;
                    if (pipestop_round) {
                        ps_req[pipe_seq].wasted_preq++;
                        ps_total.wasted_preq++;
                    }
                }
            }

            if (batch.n_tokens == 0) {
                break;
            }

            ++i;
        }

        if (chain_heads) {
            llama_set_nextn_layer_offset(ctx_dft, 0); // restore default for non-draft decodes
        }

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            n_last[seq_id] = (int) dp.result->size();
            if (dgate_log_on) {
                dgate_set_log_cap(seq_id, n_cap[seq_id]);
            }
            if (pipestop_round) {
                const uint64_t kept = (uint64_t) dp.result->size();
                const bool reached_cap = (int) kept >= n_cap[seq_id];
                const bool early = ps_stopped[seq_id] != 0 && !reached_cap && ps_reason[seq_id] != common_q4s_pipestop::STOP_NONE;
                ps_req[seq_id].record_round(kept, early, ps_reason[seq_id], reached_cap);
                ps_total.record_round(kept, early, ps_reason[seq_id], reached_cap);
            }

            const bool conf_sampled = gate_on && dp.result_q && !dp.result_q->empty();
            if (!adaptive && !pipestop_round && !conf_sampled) {
                dp.apply_mtp_min(params.n_min, batch_draft, head_confidence);
                n_last[seq_id] = (int) dp.result->size();
            }
        }
    }

    bool commit_tree_leaf(llama_seq_id seq_id, llama_pos pos_leaf, llama_token leaf_tok,
            int32_t parent_col, int32_t leaf_col) override {
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq || parent_col < 0 || leaf_col < 0 ||
                verify_h_beg[seq_id] < 0 || verify_h_rows[seq_id] <= 0) {
            return false;
        }
        verify_h_col_override[seq_id] = leaf_col;

        if (is_mem_shared) {
            return true;
        }

        // Fast path (Qwen4 chained MTP / deferred catch-up): pos_leaf is still in defer with parent_col's h_nextn.
        // Patch its token in place to leaf_tok and drop rejected chain rows after pos_leaf.
        for (size_t k = 0; k < defer.tok.size(); ++k) {
            if (defer.seq[k] == seq_id && defer.pos[k] == pos_leaf) {
                defer.tok[k] = leaf_tok;
                drop_deferred_from(seq_id, pos_leaf + 1);
                return true;
            }
        }

        // Non-deferred sequential MTP: process_range() already decoded the rejected chain into ctx_dft.
        // Rewind ctx_dft to pos_leaf and decode 1 row (leaf_tok, pos_leaf) paired with parent_col's hidden row.
        auto * ctx_tgt = params.ctx_tgt;
        auto * ctx_dft = params.ctx_dft;
        auto * mem_dft = llama_get_memory(ctx_dft);
        drop_deferred_from(seq_id, pos_leaf);

        std::vector<float> h_parent((size_t) n_embd);
        if (!llama_copy_embeddings_nextn(ctx_tgt, h_parent.data(), verify_h_beg[seq_id] + parent_col, 1)) {
            SPC_ERR("Q4S-TREE: failed to copy parent hidden row %d for seq %d\n",
                    verify_h_beg[seq_id] + parent_col, (int) seq_id);
            return false;
        }

        const int n_heads = chain_heads ? n_mtp_layers : 1;
        bool ok = true;
        for (int head = 0; head < n_heads && ok; ++head) {
            if (chain_heads) {
                llama_set_nextn_layer_offset(ctx_dft, head);
            }
            if (!llama_memory_seq_rm(mem_dft, seq_id, pos_leaf, -1)) {
                ok = false;
                break;
            }
            common_batch_clear(batch);
            common_batch_add(batch, leaf_tok, pos_leaf, { seq_id }, 0);
            std::memcpy(batch.embd, h_parent.data(), (size_t) n_embd * sizeof(float));
            if (llama_decode(ctx_dft, batch) != 0) {
                ok = false;
                break;
            }
        }
        if (chain_heads) {
            llama_set_nextn_layer_offset(ctx_dft, 0);
        }
        return ok;
    }

    void accept(llama_seq_id seq_id, uint16_t n_accepted, bool is_other) override {
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
            return;
        }
        if (d16.on && d16_deep[seq_id]) {
            d16_deep[seq_id] = 0;
            if (!is_other) {
                n_d16_scored++;
                n_d16_deep_drafted += (uint64_t) n_last[seq_id];
                n_d16_deep_acc     += (uint64_t) std::min<int>(n_accepted, n_last[seq_id]);
            }
        }

        if (xbyte && seq_id < (llama_seq_id) xb.size()) {
            auto & x = xb[seq_id];
            const bool changed = n_drafted_ctrl >= 0 && n_drafted_ctrl != x.drafted;
            x.on_accept(n_accepted_real >= 0 ? n_accepted_real : n_accepted, is_other || changed);
        }

        if (is_other) {
            rc.g.cancel(); // the round had drafts of someone else, its time says nothing about ours
        }

        // update the adaptive controller only when this implementation produced the
        // accepted draft; on is_other the stats belong to a different speculator
        if (adaptive && !is_other && !users_held[seq_id]) {
            const int depth_before = adaptive_ctrl[seq_id].n_cur;
            // [PARW] judge the controller at the seq's own depth: tokens drafted past it (equal-depth lift) are a
            // bonus the controller did not ask for, and verification is sequential, so the accepted prefix within
            // the own depth is what a draft of that depth would have returned
            const int attempted = n_drafted_ctrl >= 0 ? n_drafted_ctrl : n_last[seq_id];
            int own = n_own[seq_id] > 0 ? std::min(attempted, n_own[seq_id]) : attempted;
            int n_acc = std::min<int>(n_accepted_real >= 0 ? n_accepted_real : n_accepted, own);
            if (n_accepted_ctrl >= 0) {
                n_acc = std::min<int>(n_acc, n_accepted_ctrl); // [MBFIX] optional exact-rule cap (LLAMA_SPEC_MB_CTRL=exact)
            }
            if (rc.on && attempted > 0) {
                const int kept = n_accepted_real >= 0 ? n_accepted_real : n_accepted;
                rc.g.accept(seq_id, attempted, kept);
            }
            // [WEAKCUT] a cut round is judged as the uncut round would have been: a miss inside the cut draft is the
            // same miss at the controller's own depth; a fully accepted cut draft says nothing about the 2 tokens
            // not drafted, so it does not move the controller
            bool wc_skip = false;
            if (seq_id < (llama_seq_id) wc_cut.size() && wc_cut[seq_id]) {
                wc_cut[seq_id] = 0;
                if (n_acc >= own) {
                    wc_skip = true;
                } else if (n_own[seq_id] > 0 && attempted >= n_own[seq_id] - 2) {
                    own = n_own[seq_id]; // only when the cut draft reached its cut cap (no p_min / error stop)
                }
            }
            if (!wc_skip) {
                // a draft cut short by CONF_STOP / DGATE or Q4S-PIPESTOP and fully accepted earns no climb (mirrors draft_dflash::accept)
                if (!((spec_gate_enabled() || pipestop_on) && own < depth_before && n_acc == own)) {
                    adaptive_ctrl[seq_id].update(own, n_acc, ctrl_n_max(), params.n_min_adaptive);
                }
                if (seq_id < (llama_seq_id) pos_gate.size()) {
                    pos_gate[seq_id].update(own, n_acc);
                }
                if (seq_id < (llama_seq_id) tpm.size()) {
                    tpm[seq_id].update(own, n_acc);
                }
            }
            if (adaptive_ctrl[seq_id].n_cur != depth_before) {
                SPC_DBG("adaptive draft depth seq %d: %d -> %d (n_draft=%d, n_accepted=%d)\n",
                        (int) seq_id, depth_before, adaptive_ctrl[seq_id].n_cur, n_last[seq_id], n_accepted);
            }
        }

        const int32_t n_rows  = verify_h_rows[seq_id];
        const int32_t col_ovr = verify_h_col_override[seq_id];
        verify_h_col_override[seq_id] = -1;
        if (n_rows <= 0) {
            return;
        }

        const int32_t i_h = col_ovr >= 0 ? col_ovr : std::min<int32_t>(n_accepted, n_rows - 1);
        if (use_dev_h_nextn && verify_h_on_dev[seq_id]) {
            if (col_ovr >= 0 || i_h != n_rows - 1 || !dev_carry_valid[seq_id]) {
                GGML_ASSERT(llama_copy_embeddings_nextn_dev(params.ctx_tgt, dev_carry_row(seq_id), verify_h_beg[seq_id] + i_h, 1));
            }
            dev_carry_valid[seq_id] = 1;
            pending_h_host_valid[seq_id] = 0;
        } else {
            GGML_ASSERT(llama_copy_embeddings_nextn(params.ctx_tgt, pending_h[seq_id].data(), verify_h_beg[seq_id] + i_h, 1));
            if (use_dev_h_nextn) {
                dev_carry_valid[seq_id] = 0;
                pending_h_host_valid[seq_id] = 1;
            }
        }
        if (draft_ahead_on && seq_id == 0) {
            if (is_other || col_ovr >= 0) {
                llama_mtp_ahead_invalidate_carry(params.ctx_dft);
                ahead_last_accept_valid = false;
            } else {
                ahead_last_accepted     = (int32_t) n_accepted;
                ahead_last_accept_valid = true;
            }
        }
    }

    void forget(llama_seq_id seq_id) override {
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
            return;
        }
        if (chain_heads) {
            llama_set_nextn_layer_offset(params.ctx_dft, 0);
        }
        llama_set_mtp_chain(params.ctx_dft, false);
        llama_set_mtp_chain_sampling(params.ctx_dft, 0, 0.0f, 0.0f, 0.0f, nullptr, 0);
        set_resume_state(seq_id, {});
    }

    void on_skip_draft(llama_seq_id seq_id, llama_pos pos0) override {
        if (draft_ahead_on && seq_id == 0) {
            draft_ahead_invalidate(GGML_MTP_AHEAD_MISS_ZERO_CAP);
            flush_ahead_fallback(pos0);
        }
        if (seq_id >= 0 && seq_id < (llama_seq_id) n_seq && defer_enabled && !defer.tok.empty()) {
            drop_deferred_from(seq_id, pos0);
        }
    }

};

// state of self-speculation (simple implementation, not ngram-map)
struct common_speculative_impl_ngram_simple : public common_speculative_impl {
    common_params_speculative_ngram_map params;

    // shared across all sequences
    common_ngram_simple_config config;

    common_speculative_impl_ngram_simple(
            const common_params_speculative & params, uint32_t n_seq,
            common_ngram_simple_config config)
        : common_speculative_impl(COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE, n_seq, params.ngram_simple.size_m)
        , params(params.ngram_simple)
        , config(config)
    {
        SPC_TRC("%s", "adding speculative implementation 'ngram-simple'\n");
        SPC_TRC("- size_n=%d, size_m=%d, min_hits=%d\n",
                this->params.size_n, this->params.size_m, this->params.min_hits);
    }

    void begin(llama_seq_id /*seq_id*/, const llama_tokens & /*prompt*/) override {
        // noop
    }

    bool needs_embd_rows() const override { return false; }

    bool process(const llama_batch & /*batch*/) override {
        // TODO: implement
        return true;
    }

    bool can_pipe_process(int32_t /*n_tokens*/) const override {
        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        assert(dparams.size() == n_seq);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            *dp.result = common_ngram_simple_draft(config, *dp.prompt, dp.id_last);
        }
    }

    void accept(llama_seq_id /*seq_id*/, uint16_t /*n_accepted*/, bool /*is_other*/) override {
        // noop
    }
};

struct common_speculative_impl_ngram_map_k : public common_speculative_impl {
    // n_seq configs
    std::vector<common_ngram_map> config;

    common_speculative_impl_ngram_map_k(
            const common_ngram_map & config,
            uint32_t n_seq)
        : common_speculative_impl(config.key_only ? COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K
            : COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V, n_seq, config.size_value)
    {
        for (uint32_t i = 0; i < n_seq; i++) {
            this->config.push_back(config);
        }

        SPC_TRC("adding speculative implementation '%s'\n", common_speculative_type_to_str(this->type).c_str());
        SPC_TRC("- size_key=%d, size_value=%d, key_only=%d, min_hits=%d\n",
                config.size_key, config.size_value, config.key_only, config.min_hits);
    }

    void begin(llama_seq_id seq_id, const llama_tokens & prompt) override {
        GGML_ASSERT(seq_id < (llama_seq_id) n_seq);

        common_ngram_map_begin(config[seq_id], prompt);
    }

    bool needs_embd_rows() const override { return false; }

    bool process(const llama_batch & /*batch*/) override {
        // TODO: implement
        return true;
    }

    bool can_pipe_process(int32_t /*n_tokens*/) const override {
        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        assert(dparams.size() == n_seq);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            common_ngram_map_draft(config[seq_id], *dp.prompt, dp.id_last, *dp.result);
        }
    }

    void accept(llama_seq_id seq_id, uint16_t n_accepted, bool is_other) override {
        GGML_ASSERT((seq_id < (llama_seq_id) config.size()));

        if (is_other) {
            return;
        }

        common_ngram_map_accept(config[seq_id], n_accepted);
    }
};

// the target model drafts for itself (llama_selfdraft_* in llama-ext.h). The drafts are plain ids, so the caller verifies
// them by sample-and-match and the output keeps the distribution of the target
struct common_speculative_impl_draft_selfdraft : public common_speculative_impl {
    llama_context * ctx_tgt;

    std::vector<llama_token> ids;

    common_speculative_impl_draft_selfdraft(const common_params_speculative & params, uint32_t n_seq)
        : common_speculative_impl(COMMON_SPECULATIVE_TYPE_DRAFT_SELFDRAFT, n_seq, params.draft.n_max)
        , ctx_tgt(params.draft.ctx_tgt)
        , ids(params.draft.n_max) {
        if (ctx_tgt == nullptr || params.selfdraft.lora == nullptr) {
            throw std::runtime_error("self-draft is off: the suffix adapter is not loaded");
        }
        const std::string why = llama_selfdraft_init(ctx_tgt, params.selfdraft.lora, params.draft.n_max, params.selfdraft.two_pass());
        if (!why.empty()) {
            throw std::runtime_error("self-draft is off: " + why);
        }
        SPC_INF("adding speculative implementation 'draft-self': %s, n_max = %d, %d rows per round\n",
                params.selfdraft.mode.c_str(), params.draft.n_max, llama_selfdraft_n_rows(params.draft.n_max, params.selfdraft.two_pass()));
    }

    void begin(llama_seq_id /*seq_id*/, const llama_tokens & /*prompt*/) override {}

    bool process(const llama_batch & /*batch*/) override { return true; }

    bool needs_embd_rows() const override { return false; }

    void draft(common_speculative_draft_params_vec & dparams) override {
        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) dparams.size(); ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }
            const int32_t n_cur = dp.n_max >= 0 ? std::min(dp.n_max, n_max) : n_max;
            const int32_t n     = llama_selfdraft_draft(ctx_tgt, seq_id, dp.id_last, dp.pos0, ids.data(), n_cur);
            if (n > 0) {
                dp.result->assign(ids.begin(), ids.begin() + n);
            }
        }
    }

    void accept(llama_seq_id /*seq_id*/, uint16_t /*n_accepted*/, bool /*is_other*/) override {}
};

struct common_speculative_impl_ngram_mod : public common_speculative_impl {
    common_params_speculative_ngram_mod params;

    // shared across all sequences
    common_ngram_mod mod;

    // enable trace logging if LLAMA_TRACE is set
    const bool verbose;

    struct seq_info {
        // the last position in the prompt that was added to the ngram container
        size_t i_last = 0;

        // length of the last drafted n-gram (number of tokens returned by draft)
        size_t n_draft_last = 0;

        // consecutive accept rounds with low acceptance fraction (< 0.5)
        int n_low = 0;

        // exponential cooldown rounds after repeated low acceptance (avoids 100K prompt re-hash storms)
        int n_cool = 0;
        int cool_step = 0;
    };

    std::vector<seq_info> sinfos;

    common_speculative_impl_ngram_mod(
            const common_params_speculative & params,
            uint32_t n_seq)
        : common_speculative_impl(COMMON_SPECULATIVE_TYPE_NGRAM_MOD, n_seq, params.ngram_mod.n_max)
        , params(params.ngram_mod)
        , mod(params.ngram_mod.n_match, 4*1024*1024)
        , verbose(std::getenv("LLAMA_TRACE") != nullptr) {
        static_assert(sizeof(llama_token) == sizeof(common_ngram_mod::entry_t));

        SPC_TRC("%s", "adding speculative implementation 'ngram-mod'\n");
        SPC_TRC("- n_match=%d, n_max=%d, n_min=%d\n",
                this->params.n_match, this->params.n_max, this->params.n_min);
        SPC_TRC("- mod size=%zu (%.3f MB)\n",
                mod.size(), (float)(mod.size_bytes())/1024/1024);

        if (this->params.n_match < 16) {
            SPC_WRN("ngram_mod n_match=%d is too small - poor quality is possible, "
                    "see: https://github.com/ggml-org/llama.cpp/pull/19164\n", this->params.n_match);
        }

        sinfos.resize(n_seq);
    }

    void begin(llama_seq_id seq_id, const llama_tokens & prompt) override {
        auto & sinfo = sinfos[seq_id];

        sinfo.i_last = 0;
        sinfo.n_draft_last = 0;
        sinfo.n_low = 0;
        sinfo.n_cool = 0;
        sinfo.cool_step = 0;

        const size_t n = mod.get_n();
        if (prompt.size() <= n) {
            return;
        }

        mod.add_range(prompt.data(), prompt.size() - n);

        sinfo.i_last = prompt.size() - n;

        const double f = (double)mod.get_used() / (double)mod.size();
        SPC_TRC("ngram_mod occupancy = %zu/%zu (%.2f)\n", mod.get_used(), mod.size(), f);

        constexpr double f_thold = 0.25;
        if (f > f_thold) {
            SPC_WRN("ngram_mod occupancy %.2f exceeds threshold (%.2f) - resetting\n", f, f_thold);

            mod.reset();
        }
    }

    void draft_one(
            llama_seq_id seq_id,
            common_speculative_draft_params & dparams) {
        auto & sinfo = sinfos[seq_id];
        auto & result = *dparams.result;

        const auto & prompt = *dparams.prompt;

        sinfo.n_draft_last = 0;

        const size_t cur_len = prompt.size();
        const size_t n = mod.get_n();
        if (cur_len < n) {
            return;
        }

        // add new ngrams in chunks (O(1) per token via rolling polynomial hash)
        if (sinfo.i_last + 32 < cur_len && cur_len > n) {
            const size_t end = cur_len - n;
            if (sinfo.i_last < end) {
                mod.add_range(prompt.data() + sinfo.i_last, end - sinfo.i_last);
                sinfo.i_last = end;
            }
        }

        if (sinfo.n_cool > 0) {
            sinfo.n_cool--;
            return;
        }

        const int eff_n_max = dparams.n_max > 0 ? std::min<int>(params.n_max, dparams.n_max) : params.n_max;
        if (eff_n_max <= 0) {
            return;
        }
        const int eff_n_min = std::min<int>(params.n_min, eff_n_max);

        result.resize(n + eff_n_max);
        for (size_t i = 0; i < n - 1; ++i) {
            result[i] = prompt.at(cur_len - n + 1 + i);
        }
        result[n - 1] = dparams.id_last;

        for (int i = 0; i < eff_n_max; ++i) {
            const llama_token token = mod.get(result.data() + i);
            if (token == common_ngram_mod::EMPTY) {
                if (i < eff_n_min) {
                    result.clear();
                    return;
                }

                result.resize(n + i);
                break;
            }
            result[n + i] = token;
        }

        // only return the m tokens that were drafted
        for (size_t i = 0; n + i < result.size(); ++i) {
            result[i] = result[n + i];
        }
        result.resize(result.size() - n);

        // store length of drafted n-gram for later acceptance analysis
        sinfo.n_draft_last = result.size();
    }

    bool needs_embd_rows() const override { return false; }

    bool process(const llama_batch & /*batch*/) override {
        // TODO: implement
        return true;
    }

    bool can_pipe_process(int32_t /*n_tokens*/) const override {
        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        assert(dparams.size() == n_seq);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            draft_one(seq_id, dp);
        }
    }

    void accept(llama_seq_id seq_id, uint16_t n_accepted, bool is_other) override {
        if (is_other) {
            return;
        }

        auto & sinfo = sinfos[seq_id];

        // compute acceptance fraction if we have a recorded draft length
        if (sinfo.n_draft_last > 0) {
            const double f_acc = (double)n_accepted / (double)sinfo.n_draft_last;
            if (f_acc < 0.25) {
                sinfo.n_low++;
                if (sinfo.n_low >= 5) {
                    sinfo.cool_step = std::min(sinfo.cool_step + 1, 4);
                    sinfo.n_cool    = 4 << sinfo.cool_step; // 8, 16, 32, 64 rounds
                    sinfo.n_low     = 0;
                    if (verbose) {
                        SPC_TRC("low acceptance streak - cooling down ngram_mod for %d rounds\n", sinfo.n_cool);
                    }
                }
            } else {
                sinfo.n_low = 0;
                sinfo.cool_step = 0;
            }
        }
    }
};

// Forced text of a grammar without a draft model (--spec-grammar-forced). It drafts nothing itself: the server fills the
// empty draft (common_sampler_grammar_draft) and reports it with common_speculative_note_forced(). Last in the order.
struct common_speculative_impl_grammar : public common_speculative_impl {
    common_speculative_impl_grammar(const common_params_speculative & params, uint32_t n_seq)
        : common_speculative_impl(COMMON_SPECULATIVE_TYPE_GRAMMAR, n_seq, common_speculative_n_max(&params)) {}

    void begin(llama_seq_id /*seq_id*/, const llama_tokens & /*prompt*/) override {}
    bool process(const llama_batch & /*batch*/) override { return true; }
    bool needs_embd_rows() const override { return false; }
    void draft(common_speculative_draft_params_vec & /*dparams*/) override {}
    void accept(llama_seq_id /*seq_id*/, uint16_t /*n_accepted*/, bool /*is_other*/) override {}
};

// Self-speculative decoding with the 3-level n-gram cache of common/ngram-cache.h:
//   context: n-grams of the tokens of the current sequence, rebuilt when the sequence shrinks
//   dynamic: n-grams accumulated over previous requests; with save_dynamic also over previous runs of the
//            server, through the file given by --lookup-cache-dynamic
//   static:  n-grams of a corpus prepared with llama-lookup-create, read-only
struct common_speculative_impl_ngram_cache : public common_speculative_impl {
    common_params_speculative_ngram_cache params;

    // draft length used when --spec-ngram-cache-n-max is not given
    static constexpr uint16_t N_DRAFT_DEFAULT = 8;

    // the draft length the implementation will use for these params; the single place that resolves the
    // default, so the server sizes its per-sequence buffers (common_speculative_n_max) for the same length
    static uint16_t n_draft_for(const common_params_speculative_ngram_cache & params) {
        return params.n_max > 0 ? (uint16_t) params.n_max : N_DRAFT_DEFAULT;
    }

    uint16_t n_draft;

    // shared across all sequences
    common_ngram_cache ngram_cache_dynamic;
    common_ngram_cache ngram_cache_static;
    common_ngram_cache_limits limits_dynamic;
    common_ngram_cache_cold cold_dynamic;
    common_ngram_cache_cold cold_static;

    // adaptive draft depth (--spec-ngram-cache-adaptive), per sequence
    bool adaptive = false;
    std::vector<common_speculative_ngram_depth> depth;
    std::vector<int>      n_cap_last;    // cap of the last draft of the sequence
    std::vector<int>      n_draft_last;  // tokens of the last draft of the sequence (0 = none pending)
    std::vector<uint64_t> n_rounds_cap;  // verified rounds per cap [0, n_draft]
    uint64_t              n_rounds_fed     = 0;
    uint64_t              n_rounds_neutral = 0;

    // writeback of the dynamic cache, see sync() and checkpoint_poll()
    bool               save_dynamic = false; // params.save_dynamic and a path to write to
    common_ngram_cache ngram_cache_delta;    // what was added to ngram_cache_dynamic and is not in the file yet
    bool               file_present = false; // the file has been loaded or written by this process
    int64_t            t_last_sync_ms = 0;
    size_t             n_max_dynamic = 0;    // 0 = unlimited

    common_ngram_cache_vocab_id vocab_id;

    // Periodic checkpoints are written by a worker thread so that the thread driving inference never waits
    // for the file lock, the disk or the prune. The inference thread hands the delta over (an O(1) swap),
    // the worker merges it into the file, and the inference thread takes the merged result back as the
    // new in-memory cache at a later request boundary.
    //
    // Locking: everything named ckpt_* is shared with the worker and only touched with mutex_ckpt held,
    // by either side. The worker also reads params, n_max_dynamic and vocab_id, which are constant once
    // the constructor has started it. It never touches anything else of this struct: ngram_cache_dynamic,
    // ngram_cache_delta, sinfos etc. belong to the inference thread alone. The mutex is only ever held
    // for the O(1) handovers, never during the write, so the inference thread never blocks on it for
    // longer than that; it uses try_lock anyway and simply retries at the next request.
    //
    // Ownership of the delta: in CKPT_QUEUED and CKPT_WRITING the worker owns ckpt_delta. On success the
    // worker returns ckpt_cache = the file's content after the write and an empty ckpt_delta; the delta
    // is then in the file and nowhere else. On failure the worker returns ckpt_delta untouched and the
    // inference thread merges it back into ngram_cache_delta, so the next checkpoint (or the shutdown
    // sync) retries it. Nothing is written twice and nothing is dropped.
    //
    // Only one checkpoint is ever in flight: a tick that finds the worker busy does nothing, the delta
    // keeps accumulating in ngram_cache_delta and goes out with the next checkpoint.
    enum ckpt_status_t {
        CKPT_IDLE,    // nothing in flight, ckpt_delta and ckpt_cache are empty
        CKPT_QUEUED,  // ckpt_delta is handed over, the worker has not picked it up yet
        CKPT_WRITING, // the worker holds the delta and is writing the file (outside the mutex)
        CKPT_DONE,    // the write finished: ckpt_ok, ckpt_err, ckpt_cache, ckpt_delta hold the result
        CKPT_RETIRE,  // ckpt_cache holds the previous in-memory cache, for the worker to free
    };

    std::thread             thread_ckpt;
    std::mutex              mutex_ckpt;
    std::condition_variable cv_ckpt;
    ckpt_status_t           ckpt_status = CKPT_IDLE;
    bool                    ckpt_stop   = false;
    common_ngram_cache      ckpt_delta;
    common_ngram_cache      ckpt_cache;
    bool                    ckpt_ok        = false;
    bool                    ckpt_from_disk = false;
    std::string             ckpt_err;
    int64_t                 ckpt_t_us = 0;

    struct seq_info {
        size_t cache_size = 0; // number of tokens of the sequence in ngram_cache_context

        common_ngram_cache ngram_cache_context;
        common_ngram_cache_limits limits_context;
    };

    std::vector<seq_info> sinfos;

    common_speculative_impl_ngram_cache(
            const common_params_speculative & params,
            uint32_t n_seq,
            uint16_t n_draft)
        : common_speculative_impl(COMMON_SPECULATIVE_TYPE_NGRAM_CACHE, n_seq, n_draft)
        , params(params.ngram_cache)
        , n_draft(n_draft)
    {
        const std::string & path_static  = this->params.lookup_cache_static;
        const std::string & path_dynamic = this->params.lookup_cache_dynamic;

        SPC_TRC("%s", "adding speculative implementation 'ngram-cache'\n");
        SPC_TRC("- n_draft=%d, n_min=%d, cache_static=%s, cache_dynamic=%s, save_dynamic=%d\n",
                n_draft, this->params.n_min,
                path_static.empty() ? "none" : path_static.c_str(),
                path_dynamic.empty() ? "none" : path_dynamic.c_str(),
                this->params.save_dynamic ? 1 : 0);

        // a minimum above the draft length would discard every draft
        if (this->params.n_min > (int32_t) n_draft) {
            SPC_WRN("ngram-cache n_min=%d exceeds the draft length %d -- clamping to %d\n",
                    this->params.n_min, n_draft, n_draft);
            this->params.n_min = std::min(this->params.n_min, (int32_t) n_draft);
        }

        sinfos.resize(n_seq);
        for (auto & sinfo : sinfos) {
            sinfo.limits_context = common_ngram_cache_limits(sinfo.ngram_cache_context,
                    this->params.max_entries_context, this->params.max_continuations_context);
        }

        adaptive = this->params.adaptive;
        if (adaptive) {
            // a floor below n_min would make the drafter discard every draft made at the floor
            int n_floor = this->params.n_min_adaptive;
            if (this->params.n_min > n_floor) {
                SPC_WRN("ngram-cache n_min=%d exceeds the adaptive floor %d -- raising the floor to %d\n",
                        this->params.n_min, n_floor, this->params.n_min);
                n_floor = this->params.n_min;
            }
            if (n_floor > (int) n_draft) {
                SPC_WRN("ngram-cache adaptive floor %d exceeds the draft length %d -- clamping to %d\n",
                        n_floor, n_draft, n_draft);
                n_floor = n_draft;
            }
            this->params.n_min_adaptive = n_floor;

            depth.resize(n_seq);
            for (auto & d : depth) {
                d.reset(n_draft, n_floor);
            }
            n_cap_last.assign(n_seq, 0);
            n_draft_last.assign(n_seq, 0);
            n_rounds_cap.assign((size_t) n_draft + 1, 0);
            SPC_INF("ngram-cache adaptive draft depth: %d..%d, starting at %d\n", n_floor, n_draft, n_floor);
        }

        vocab_id.n_tokens = this->params.vocab_n_tokens;
        vocab_id.hash     = this->params.vocab_hash;

        const bool hot_list = this->params.hot_frac > 0.0f;
        if (hot_list && this->params.save_dynamic) {
            SPC_INF("%s", "ngram-cache hot list: writable dynamic cache stays fully resident\n");
        }
        auto load_readonly = [&](const std::string & path, common_ngram_cache & cache, common_ngram_cache_cold & cold,
                                 uint64_t max_entries, uint64_t max_continuations, bool use_hot, std::string & err) {
            if (use_hot) {
                return common_ngram_cache_load_file_hot(path, cache, cold, this->params.hot_frac, 0,
                        vocab_id, err, max_entries, max_continuations);
            }
            return common_ngram_cache_load_file(path, cache, vocab_id, err, max_entries, max_continuations);
        };

        // a cache file that cannot be used is skipped, never fatal: the drafter then starts cold, as without the file
        if (!path_static.empty()) {
            std::string err;
            if (load_readonly(path_static, ngram_cache_static, cold_static,
                    this->params.load_max_entries_static, this->params.load_max_continuations_static, hot_list, err) == COMMON_NGRAM_CACHE_LOAD_OK) {
                SPC_INF("static lookup cache loaded: %s (%zu resident, %zu cold n-grams)\n", path_static.c_str(), ngram_cache_static.size(), cold_static.size());
            } else {
                SPC_WRN("static lookup cache ignored: %s\n", err.c_str());
            }
        }

        auto status_dynamic = COMMON_NGRAM_CACHE_LOAD_MISSING;
        if (!path_dynamic.empty()) {
            std::string err;
            status_dynamic = load_readonly(path_dynamic, ngram_cache_dynamic, cold_dynamic,
                    this->params.load_max_entries_dynamic, this->params.load_max_continuations_dynamic, hot_list && !this->params.save_dynamic, err);
            if (status_dynamic == COMMON_NGRAM_CACHE_LOAD_OK) {
                SPC_INF("dynamic lookup cache loaded: %s (%zu resident, %zu cold n-grams)\n", path_dynamic.c_str(), ngram_cache_dynamic.size(), cold_dynamic.size());
                file_present = true;
            } else {
                SPC_WRN("dynamic lookup cache ignored, starting cold: %s\n", err.c_str());
            }
        }

        if (this->params.save_dynamic) {
            if (path_dynamic.empty()) {
                SPC_WRN("%s", "--lookup-cache-dynamic-save needs --lookup-cache-dynamic, the dynamic lookup cache will not be saved\n");
            } else if (status_dynamic == COMMON_NGRAM_CACHE_LOAD_FOREIGN) {
                // the file is a valid cache of another model: saving would overwrite it with this model's n-grams
                SPC_WRN("dynamic lookup cache will not be saved: %s belongs to another model\n", path_dynamic.c_str());
            } else {
                save_dynamic  = true;
                n_max_dynamic = this->params.max_ngrams_dynamic > 0 ? (size_t) this->params.max_ngrams_dynamic : 0;

                const size_t n_loaded = ngram_cache_dynamic.size();
                common_ngram_cache_prune(ngram_cache_dynamic, n_max_dynamic);
                if (ngram_cache_dynamic.size() < n_loaded) {
                    SPC_INF("dynamic lookup cache pruned to %zu n-grams (max %zu)\n", ngram_cache_dynamic.size(), n_max_dynamic);
                }
                if (this->params.save_dynamic_interval > 0) {
                    try {
                        thread_ckpt = std::thread([this]() { checkpoint_worker(); });
                        SPC_INF("dynamic lookup cache will be saved to %s (every %d s and at shutdown)\n",
                                path_dynamic.c_str(), this->params.save_dynamic_interval);
                    } catch (const std::exception & e) {
                        SPC_WRN("dynamic lookup cache will be saved to %s at shutdown only, no checkpoint thread: %s\n",
                                path_dynamic.c_str(), e.what());
                    }
                } else {
                    SPC_INF("dynamic lookup cache will be saved to %s (at shutdown only)\n", path_dynamic.c_str());
                }
            }
        }

        limits_dynamic = common_ngram_cache_limits(ngram_cache_dynamic,
                this->params.load_max_entries_dynamic, this->params.load_max_continuations_dynamic);
        t_last_sync_ms = ggml_time_ms();
    }

    // the destructor saves, a copy would save twice
    common_speculative_impl_ngram_cache(const common_speculative_impl_ngram_cache &) = delete;
    common_speculative_impl_ngram_cache & operator=(const common_speculative_impl_ngram_cache &) = delete;

    ~common_speculative_impl_ngram_cache() override {
        log_stats();
        // The server destroys the speculative context on clean shutdown and when entering the sleeping state.
        // A process killed with SIGKILL, or with a second Ctrl+C, never gets here - hence the periodic
        // checkpoints from begin().
        //
        // Both steps block, which is fine here: a checkpoint in flight is completed by the worker (never
        // abandoned half-written: the file is replaced atomically or not at all), its result is collected,
        // and what is still unwritten goes out synchronously.
        checkpoint_stop();
        sync("shutdown");
    }

    // Write the dynamic cache back to its file, merged with whatever another process wrote there meanwhile.
    // Synchronous: only used at shutdown. Never throws: this runs from the destructor.
    void sync(const char * reason) noexcept {
        if (!save_dynamic) {
            return;
        }
        if (ngram_cache_delta.empty()) {
            t_last_sync_ms = ggml_time_ms();
            return;
        }

        try {
            const int64_t t_start_us = ggml_time_us();

            std::string err;
            if (common_ngram_cache_sync_file(params.lookup_cache_dynamic, ngram_cache_dynamic, ngram_cache_delta,
                        n_max_dynamic, vocab_id, err, nullptr, params.load_max_entries_dynamic, params.load_max_continuations_dynamic)) {
                SPC_INF("dynamic lookup cache saved (%s): %s, %zu n-grams, %.1f ms\n",
                        reason, params.lookup_cache_dynamic.c_str(), ngram_cache_dynamic.size(),
                        (ggml_time_us() - t_start_us) / 1000.0);
                file_present = true;
            } else {
                SPC_WRN("dynamic lookup cache not saved (%s), will retry later: %s\n", reason, err.c_str());
            }
        } catch (const std::exception & e) {
            SPC_WRN("dynamic lookup cache not saved (%s): %s\n", reason, e.what());
        } catch (...) {
            SPC_WRN("dynamic lookup cache not saved (%s)\n", reason);
        }

        t_last_sync_ms = ggml_time_ms();
    }

    // Body of thread_ckpt. Waits for a delta, writes it, hands the result back, frees retired caches.
    // Exits when ckpt_stop is set and nothing is queued, so a checkpoint in flight at shutdown completes.
    // Never lets an exception escape (that would terminate the process).
    void checkpoint_worker() noexcept {
        std::unique_lock<std::mutex> lock(mutex_ckpt);
        while (true) {
            cv_ckpt.wait(lock, [this]() {
                return ckpt_stop || ckpt_status == CKPT_QUEUED || ckpt_status == CKPT_RETIRE;
            });

            if (ckpt_status == CKPT_RETIRE) {
                // free the previous in-memory cache here, not on the inference thread: with up to
                // n_max_dynamic n-grams, each with its own map of continuations, that is millions of frees
                common_ngram_cache retired;
                std::swap(retired, ckpt_cache);
                ckpt_status = CKPT_IDLE;

                lock.unlock();
                retired.clear();
                lock.lock();
                continue;
            }

            if (ckpt_status == CKPT_QUEUED) {
                common_ngram_cache delta;
                std::swap(delta, ckpt_delta);
                ckpt_status = CKPT_WRITING;
                lock.unlock();

                // The inference thread keeps drafting from ngram_cache_dynamic meanwhile, so the worker cannot
                // read it. The delta itself serves as the fallback content for a missing or unusable file
                // (see common_ngram_cache_sync_file): the file is then recreated from what was learned since
                // the last save, and the in-memory cache follows the file when the result is collected.
                const int64_t t_start_us = ggml_time_us();

                common_ngram_cache cache;
                bool        ok        = false;
                bool        from_disk = false;
                std::string err;
                try {
                    ok = common_ngram_cache_sync_file(params.lookup_cache_dynamic, cache, delta,
                            n_max_dynamic, vocab_id, err, &from_disk, params.load_max_entries_dynamic, params.load_max_continuations_dynamic, true);
                } catch (const std::exception & e) {
                    ok  = false;
                    err = e.what();
                } catch (...) {
                    ok  = false;
                    err = "unknown error";
                }
                if (!ok) {
                    // the delta is untouched on failure and goes back to the inference thread
                    cache.clear();
                }

                lock.lock();
                std::swap(ckpt_cache, cache);
                std::swap(ckpt_delta, delta);
                ckpt_ok        = ok;
                ckpt_from_disk = from_disk;
                ckpt_err       = std::move(err);
                ckpt_t_us      = ggml_time_us() - t_start_us;
                ckpt_status    = CKPT_DONE;
                continue;
            }

            // ckpt_stop, nothing left to do
            return;
        }
    }

    // Take the result of a finished checkpoint. Called with mutex_ckpt held (or after the worker was joined).
    // Success: the in-memory cache becomes the file's content plus what was learned since the handover,
    // so it stays bounded by n_max_dynamic and picks up what other processes wrote to the file. The old
    // cache is left for the worker to free.
    // Failure: the delta is merged back into ngram_cache_delta and retried by the next sync.
    void checkpoint_collect() noexcept {
        if (ckpt_status != CKPT_DONE) {
            return;
        }

        if (ckpt_ok) {
            if (file_present && !ckpt_from_disk) {
                SPC_WRN("dynamic lookup cache %s was missing or unusable and has been recreated with the n-grams "
                        "learned since the last save, the earlier ones are gone\n", params.lookup_cache_dynamic.c_str());
            }
            file_present = true;

            try {
                // Keep new counts only for pairs retained by the bounded saved cache.
                common_ngram_cache_refresh(ngram_cache_dynamic, ckpt_cache, ngram_cache_delta, n_max_dynamic,
                        params.load_max_entries_dynamic, params.load_max_continuations_dynamic);
            } catch (const std::exception & e) {
                // out of memory during the merge: keep the current in-memory cache (it contains the delta
                // that was just written, and the live one), and let the worker free the half-merged copy
                SPC_WRN("dynamic lookup cache saved, but the in-memory cache was not refreshed from it: %s\n", e.what());
            }

            limits_dynamic = common_ngram_cache_limits(ngram_cache_dynamic,
                    params.load_max_entries_dynamic, params.load_max_continuations_dynamic);
            SPC_INF("dynamic lookup cache saved (checkpoint): %s, %zu n-grams, %.1f ms\n",
                    params.lookup_cache_dynamic.c_str(), ngram_cache_dynamic.size(), ckpt_t_us / 1000.0);

            ckpt_status = CKPT_RETIRE;
            cv_ckpt.notify_one();
            return;
        }

        SPC_WRN("dynamic lookup cache not saved (checkpoint), will retry later: %s\n", ckpt_err.c_str());

        // ckpt_delta is the whole last interval, ngram_cache_delta only what came after the handover:
        // add the small one to the big one and take that back
        try {
            common_ngram_cache_merge(ckpt_delta, ngram_cache_delta, n_max_dynamic);
        } catch (const std::exception & e) {
            // out of memory part way through: a retry would count the merged part twice, so the rest of
            // the live delta (a few seconds of n-grams) is dropped instead
            SPC_WRN("dynamic lookup cache: n-grams learned since the last checkpoint dropped: %s\n", e.what());
        }
        std::swap(ngram_cache_delta, ckpt_delta);
        ckpt_delta.clear();
        ckpt_status = CKPT_IDLE;
    }

    // Called from begin(), on the inference thread. Collects a finished checkpoint and starts the next one
    // when it is due. Never blocks: if the worker happens to hold the mutex, this request is skipped.
    void checkpoint_poll() {
        if (!thread_ckpt.joinable()) {
            return;
        }

        std::unique_lock<std::mutex> lock(mutex_ckpt, std::try_to_lock);
        if (!lock.owns_lock()) {
            return;
        }

        if (ckpt_status == CKPT_DONE) {
            checkpoint_collect();
        }

        if (ckpt_status == CKPT_IDLE && !ngram_cache_delta.empty() &&
                ggml_time_ms() - t_last_sync_ms >= (int64_t) params.save_dynamic_interval * 1000) {
            // ckpt_delta is empty in CKPT_IDLE, so this empties ngram_cache_delta
            std::swap(ckpt_delta, ngram_cache_delta);
            ckpt_status    = CKPT_QUEUED;
            t_last_sync_ms = ggml_time_ms();
            cv_ckpt.notify_one();
        }
    }

    // Stop the worker: a checkpoint in flight is completed and collected first. Blocks, only used at shutdown.
    void checkpoint_stop() noexcept {
        if (!thread_ckpt.joinable()) {
            return;
        }

        {
            std::lock_guard<std::mutex> lock(mutex_ckpt);
            ckpt_stop = true;
        }
        cv_ckpt.notify_one();

        try {
            thread_ckpt.join();
        } catch (const std::exception & e) {
            SPC_WRN("dynamic lookup cache checkpoint thread not joined: %s\n", e.what());
            return;
        }

        // the worker is gone, the mutex is free; a retired cache is freed with this object
        std::lock_guard<std::mutex> lock(mutex_ckpt);
        checkpoint_collect();
    }

    void log_stats() const {
        if (adaptive) {
            std::string hist;
            for (size_t c = 1; c < n_rounds_cap.size(); ++c) {
                hist += (hist.empty() ? "" : " ") + std::to_string(c) + ":" + std::to_string(n_rounds_cap[c]);
            }
            std::string cur;
            for (const auto & d : depth) {
                cur += (cur.empty() ? "" : ",") + std::to_string(d.cap());
            }
            SPC_INF("ngram-cache adaptive depth: rounds per cap [%s], fed %" PRIu64 ", neutral %" PRIu64 ", final cap %s\n",
                    hist.c_str(), n_rounds_fed, n_rounds_neutral, cur.c_str());
        }
    }

    void begin(llama_seq_id seq_id, const llama_tokens & prompt) override {
        GGML_ASSERT(seq_id < (llama_seq_id) n_seq);

        auto & sinfo = sinfos[seq_id];
        if (prompt.size() < sinfo.cache_size) {
            // The sequence got shorter (a reasoning block was dropped, or the slot serves another conversation).
            // The context cache can only be appended to (see common_ngram_cache_update), so it is rebuilt from
            // scratch at the next draft.
            sinfo.ngram_cache_context.clear();
            sinfo.limits_context = common_ngram_cache_limits(sinfo.ngram_cache_context,
                    params.max_entries_context, params.max_continuations_context);
            sinfo.cache_size = 0;
        }

        // checkpoint at request boundaries, so the in-memory cache is never swapped in the middle of a draft
        if (save_dynamic) {
            checkpoint_poll();
        }
    }

    void draft_one(
            llama_seq_id seq_id,
            common_speculative_draft_params & dparams) {
        auto & sinfo = sinfos[seq_id];
        auto & result = *dparams.result;

        const auto & prompt = *dparams.prompt;

        llama_tokens inp;
        inp.reserve(prompt.size() + 1);
        inp.insert(inp.end(), prompt.begin(), prompt.end());
        inp.push_back(dparams.id_last);

        if (sinfo.cache_size < inp.size()) {
            // Pass the whole sequence together with the number of new tokens, so that the n-grams spanning
            // the boundary between the already cached tokens and the new ones are counted as well.
            const int nnew = (int) (inp.size() - sinfo.cache_size);

            common_ngram_cache_update(sinfo.ngram_cache_context, LLAMA_NGRAM_MIN, LLAMA_NGRAM_MAX, inp, nnew, false,
                    0, nullptr, &sinfo.limits_context);

            if (save_dynamic) {
                // the dynamic cache learns from every sequence; the delta is what sync() writes back
                common_ngram_cache_update(ngram_cache_dynamic, LLAMA_NGRAM_MIN, LLAMA_NGRAM_MAX, inp, nnew, false, n_max_dynamic, nullptr, &limits_dynamic);
                common_ngram_cache_update(ngram_cache_delta,   LLAMA_NGRAM_MIN, LLAMA_NGRAM_MAX, inp, nnew, false, n_max_dynamic, &ngram_cache_dynamic);
            }

            sinfo.cache_size = inp.size();
        }

        result.push_back(dparams.id_last);

        // adaptive depth: the cap of this round, clamped by the server's per-call bound like the MTP drafter's;
        // otherwise the fixed draft length. A clamped round drafts below the controller's cap and stays neutral.
        const int n_cap_ctrl = adaptive ? depth[seq_id].cap() : (int) n_draft;
        const int n_cap      = adaptive && dparams.n_max > 0 ? std::min(n_cap_ctrl, (int) dparams.n_max) : n_cap_ctrl;

        common_ngram_cache_draft(
                inp, result, n_cap, LLAMA_NGRAM_MIN, LLAMA_NGRAM_MAX,
                sinfo.ngram_cache_context,
                ngram_cache_dynamic,
                ngram_cache_static, &cold_dynamic, &cold_static);

        if (result.size() > 0) {
            // delete first token in result (which is the id_last token)
            result.erase(result.begin());
        }

        // an empty result leaves the sequence drafting, so the next implementation gets its turn
        if (result.size() < (size_t) params.n_min) {
            result.clear();
        }

        if (adaptive) {
            n_cap_last[seq_id]   = n_cap_ctrl;
            n_draft_last[seq_id] = (int) result.size();
        }
    }

    bool needs_embd_rows() const override { return false; }

    bool process(const llama_batch & /*batch*/) override {
        // TODO: implement
        return true;
    }

    bool can_pipe_process(int32_t /*n_tokens*/) const override {
        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        assert(dparams.size() == n_seq);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            draft_one(seq_id, dp);
        }
    }

    void accept(llama_seq_id seq_id, uint16_t n_accepted, bool is_other) override {
        if (!adaptive || seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
            return;
        }

        const int n_d = n_draft_last[seq_id];
        n_draft_last[seq_id] = 0;

        // only rounds verified on this implementation's draft move the depth
        if (is_other || n_d <= 0) {
            return;
        }

        const int n_cap = n_cap_last[seq_id];
        if (n_cap >= 0 && (size_t) n_cap < n_rounds_cap.size()) {
            n_rounds_cap[n_cap]++;
        }

        const int depth_before = depth[seq_id].cap();
        if (depth[seq_id].update(n_cap, n_d, n_accepted)) {
            n_rounds_fed++;
        } else {
            n_rounds_neutral++;
        }
        if (depth[seq_id].cap() != depth_before) {
            SPC_DBG("ngram-cache adaptive depth seq %d: %d -> %d (n_draft=%d, n_accepted=%d)\n",
                    (int) seq_id, depth_before, depth[seq_id].cap(), n_d, (int) n_accepted);
        }
    }
};

struct common_speculative {
    common_speculative_draft_params_vec dparams;

    // list of implementations to use and their states
    std::vector<std::unique_ptr<common_speculative_impl>> impls;

    // which implementaion was used for a given seq_id
    std::vector<common_speculative_impl *> impl_last;

    std::vector<double> synth_probs;

    // copy mode (--spec-copy-tail, default off), see speculative-copy.h
    common_speculative_copy_params             copy;
    std::vector<common_speculative_copy_state> copy_state; // [n_seq]

    // copy-first (--spec-copy-first): the drafter a span stands in for (its accept() is a no-op), nullptr = off
    common_speculative_impl * first_impl = nullptr;

    // copy-json (--spec-copy-json, LLAMA_SPEC_COPY_JSON=1): JSON-escape-aware 8-gram copy-first fallback
    const llama_vocab *                             copy_json_vocab = nullptr;
    common_speculative_copy_json_params             copy_json {};
    std::vector<common_speculative_copy_json_state> copy_json_state {};

    // seqs whose target rows process() must not mirror into the draft (server: a prompt with media on a drafter
    // that cannot hold it); their rows stay in the batch, so row indices into the target outputs do not shift
    std::vector<char> muted {};

    // copy-first controller pieces (LLAMA_RTB_COPYCTL / _COPYCURSOR / _EDITCOPY, all default off; empty = off),
    // see speculative-copy-ctl.h
    rtb::copy_flags            rtb_fl {};
    std::vector<rtb::copy_seq> rtb_seq {}; // [n_seq]

    // [n_seq] the last accepted round verified a copy-first span (filled only while copy-first is on)
    std::vector<char> last_copy {};

    // occupancy-scaled draft counts (LLAMA_SPEC_OCCDRAFT, default off), see speculative-occdraft.h
    common_spec_occdraft_params occ {};
    bool     occ_logged  = false;
    uint64_t occ_rounds  = 0; // rounds the rule ran on (>= min_busy drafting sequences)
    uint64_t occ_drafted = 0; // tokens drafted in those rounds
    uint64_t occ_cut     = 0; // tokens the rule removed

    // lookup confidence (LLAMA_SPEC_LOOKCONF, default off; empty = off), see speculative-lookconf.h
    common_spec_lookconf_params           lookconf {};
    std::vector<common_spec_lookconf_seq> lookconf_seq {}; // [n_seq]

    // hybrid 4-gram prompt-lookup relay (--spec-hybrid-ngram, LLAMA_SPEC_HYBRID_NGRAM), see speculative-hybrid-ngram.h
    common_spec_hybrid_ngram_params             hybrid_ngram {};
    common_spec_cinf_params                     cinf {}; // LLAMA_SPEC_CINF / LLAMA_SPEC_SUFFIX (speculative-cinf.h), default off
    std::vector<common_spec_hybrid_ngram_state> hybrid_ngram_state {}; // [n_seq]
    common_speculative_impl *                   hybrid_ngram_impl = nullptr;

    // T=8 MTP-to-suffix-lookup tail chaining + online cost-aware depth policy (LLAMA_SPEC_MTP_LOOKUP_CHAIN)
    common_spec_chain_config                    chain_cfg {};
    std::vector<common_spec_chain_controller>   chain_state {}; // [n_seq]
    common_speculative_impl *                   chain_impl  = nullptr;
    int32_t                                     chain_n_min = 1;

    // per-round tuning log (LLAMA_SPEC_DGATE_LOG=<path>, default off), see speculative-dgate.h
    common_spec_dgate_logger dgate_log {};
};

void common_speculative_set_seq_muted(common_speculative * spec, llama_seq_id seq_id, bool muted) {
    if (spec == nullptr || seq_id < 0) {
        return;
    }
    if ((size_t) seq_id >= spec->muted.size()) {
        spec->muted.resize(seq_id + 1, 0);
    }
    spec->muted[seq_id] = muted;
}

void common_speculative_forget(common_speculative * spec, llama_seq_id seq_id) {
    if (spec == nullptr) {
        return;
    }
    for (auto & impl : spec->impls) {
        impl->forget(seq_id);
    }
    if (seq_id >= 0) {
        spec->dgate_log.clear_pending(seq_id);
    }
}

std::vector<llama_seq_id> common_speculative_rows_lost(common_speculative * spec) {
    std::vector<llama_seq_id> res;
    for (size_t i = 0; spec != nullptr && i < spec->impls.size(); ++i) {
        spec->impls[i]->rows_lost(res);
    }
    std::sort(res.begin(), res.end());
    res.erase(std::unique(res.begin(), res.end()), res.end());
    return res;
}

bool common_speculative_reads_target_cache(const common_speculative * spec) {
    return spec != nullptr && std::any_of(spec->impls.begin(), spec->impls.end(),
            [](const auto & impl) { return impl->reads_target_cache(); });
}

bool common_speculative_start_late_ok(const common_speculative * spec) {
    return spec != nullptr && !spec->impls.empty() && common_speculative_media_jump_ok(spec);
}

bool common_speculative_media_jump_ok(const common_speculative * spec) {
    if (spec == nullptr) {
        return false;
    }
    bool block = false;
    for (const auto & impl : spec->impls) {
        switch (impl->type) {
            case COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH:
            case COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK:
            case COMMON_SPECULATIVE_TYPE_DRAFT_MTP: // process_range() skips an image batch
            case COMMON_SPECULATIVE_TYPE_DRAFT_MTP_ADAPTIVE:
                block = true;
                break;
            case COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE:
            case COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3:
                return false;
            default:
                break;
        }
    }
    return block;
}

bool common_speculative_last_round_copy(const common_speculative * spec, llama_seq_id seq_id) {
    return spec != nullptr && seq_id >= 0 && seq_id < (llama_seq_id) spec->last_copy.size() && spec->last_copy[seq_id] != 0;
}

void common_speculative_observe_round_ms(common_speculative * spec, llama_seq_id seq_id,
        int32_t verify_rows, float verify_ms, float draft_ms) {
    if (spec == nullptr || seq_id < 0 || seq_id >= (llama_seq_id) spec->impl_last.size()) {
        return;
    }
    if (spec->chain_cfg.enabled && seq_id < (llama_seq_id) spec->chain_state.size()) {
        spec->chain_state[seq_id].observe_timing(verify_rows, (double) verify_ms, (double) draft_ms);
    }
    if (common_speculative_last_round_copy(spec, seq_id)) {
        return;
    }
    common_speculative_impl * impl = spec->impl_last[seq_id];
    if (impl != nullptr) {
        impl->observe_round_ms(seq_id, verify_rows, verify_ms, draft_ms);
    }
}

void common_speculative_observe_round_mu(common_speculative * spec, int32_t n_seq, int32_t rows_per_seq,
        float verify_ms, float draft_ms) {
    if (spec == nullptr || n_seq < 2 || rows_per_seq < 1) {
        return;
    }
    // every distinct impl that drafted last round, once (relays ignore it; the neural drafter keeps the table)
    std::vector<common_speculative_impl *> seen;
    for (common_speculative_impl * impl : spec->impl_last) {
        if (impl != nullptr && std::find(seen.begin(), seen.end(), impl) == seen.end()) {
            seen.push_back(impl);
            impl->observe_round_mu(n_seq, rows_per_seq, verify_ms, draft_ms);
        }
    }
}

void common_speculative_observe_round_tokens(common_speculative * spec, llama_seq_id seq_id, int32_t n_chain, int32_t n_branch, float round_ms) {
    if (spec == nullptr || seq_id < 0 || seq_id >= (llama_seq_id) spec->impl_last.size() || spec->impl_last[seq_id] == nullptr) {
        return;
    }
    spec->impl_last[seq_id]->observe_round_tokens(seq_id, n_chain, n_branch, round_ms);
}

void common_speculative_observe_round_tokens_mu(common_speculative * spec, int32_t n_seq, int32_t n_tokens_sum, float round_ms) {
    if (spec == nullptr || n_seq < 2 || n_tokens_sum <= 0 || !(round_ms > 0.0f)) {
        return;
    }
    std::vector<common_speculative_impl *> seen;
    for (common_speculative_impl * impl : spec->impl_last) {
        if (impl != nullptr && std::find(seen.begin(), seen.end(), impl) == seen.end()) {
            seen.push_back(impl);
            impl->observe_round_tokens_mu(n_seq, n_tokens_sum, round_ms);
        }
    }
}
// copy-first controller: the round that just ended was verified with n_accepted accepted of n_drafted
static void common_speculative_rtb_accept(common_speculative * spec, llama_seq_id seq_id, int32_t n_accepted, int32_t n_drafted) {
    if (seq_id < 0 || seq_id >= (llama_seq_id) spec->rtb_seq.size()) {
        return;
    }
    auto & rs = spec->rtb_seq[seq_id];
    const int64_t now = ggml_time_us();
    if (rs.t_last_us > 0) {
        // the interval since the last verify covers this round's draft, verify and sampling
        const double ms = (double) (now - rs.t_last_us) / 1000.0;
        if (rs.kind == rtb::copy_seq::ROUND_COPY || rs.kind == rtb::copy_seq::ROUND_EDIT) {
            rs.ctl.time_copy(rs.rows, ms);
        } else if (rs.kind == rtb::copy_seq::ROUND_DRAFTER) {
            rs.ctl.time_alt(ms, n_accepted + 1, (n_drafted >= 0 ? n_drafted : n_accepted) + 1);
        }
    }
    rs.on_verified(n_accepted);
    rs.kind      = rtb::copy_seq::ROUND_NONE;
    rs.t_last_us = now;
    rs.acc_seen  = true;
}

// drafters a copy-first span may replace for a round: their state follows the target batches (process()) and their
// accept() keeps nothing per draft, so a round they did not draft leaves them consistent
static bool common_speculative_copy_first_ok(common_speculative_type type, bool snap) {
    if (type == COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH || type == COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK) {
        return true;
    }
    // snapshot form (params.copy_snap, LLAMA_RTB_GDNSNAP, default off): the MTP head too. Its catch-up decode follows
    // every target batch (process_range) and accept(is_other) takes the hidden row of the accepted span position, so
    // a round it did not draft leaves it consistent; its adaptive depth controller is not fed span rounds (is_other)
    return snap && (type == COMMON_SPECULATIVE_TYPE_DRAFT_MTP || type == COMMON_SPECULATIVE_TYPE_DRAFT_MTP_ADAPTIVE);
}

// drafters whose block the copy tail may follow; the n-gram drafters keep their own (narrow) width
static bool common_speculative_copy_fuses(common_speculative_type type) {
    switch (type) {
        case COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE:
        case COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3:
        case COMMON_SPECULATIVE_TYPE_DRAFT_MTP:
        case COMMON_SPECULATIVE_TYPE_DRAFT_MTP_ADAPTIVE:
        case COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH:
        case COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK:
            return true;
        default:
            return false;
    }
}

static bool common_speculative_hybrid_ngram_ok(common_speculative_type type) {
    return type == COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH ||
           type == COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK ||
           type == COMMON_SPECULATIVE_TYPE_DRAFT_MTP ||
           type == COMMON_SPECULATIVE_TYPE_DRAFT_MTP_ADAPTIVE;
}

bool common_speculative_hybrid_ngram_default_on(common_speculative_type type) {
    // DSpark verifies at fixed w4 on Ampere; wider 15..31-token hybrid spans trigger
    // graph reallocs and verify stalls on Inkling 2 Mini, so keep DSpark opt-in.
    return type == COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH ||
           type == COMMON_SPECULATIVE_TYPE_DRAFT_MTP ||
           type == COMMON_SPECULATIVE_TYPE_DRAFT_MTP_ADAPTIVE;
}

bool common_speculative_hybrid_ngram_deep_cold_16(common_speculative_type type) {
    return type == COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH ||
           type == COMMON_SPECULATIVE_TYPE_DRAFT_MTP ||
           type == COMMON_SPECULATIVE_TYPE_DRAFT_MTP_ADAPTIVE;
}

int32_t common_speculative_hybrid_ngram_max(const common_params_speculative * spec) {
    if (spec == nullptr || spec->has_synth()) {
        return 0;
    }
    bool ok         = spec->draft.dflash;
    bool default_on = spec->draft.dflash;
    for (auto t : spec->types) {
        if (common_speculative_hybrid_ngram_ok(t)) {
            ok = true;
            if (common_speculative_hybrid_ngram_default_on(t)) {
                default_on = true;
            }
        }
    }
    if (!ok || !common_spec_hybrid_ngram_params::resolve_enabled(spec->hybrid_ngram, default_on)) {
        return 0;
    }
    return common_spec_hybrid_ngram_params::resolve_k_max();
}

int32_t common_speculative_copy_tail(const common_params_speculative * spec) {
    if (spec == nullptr || spec->copy_tail <= 0) {
        return 0;
    }
    return common_speculative_copy_params::from_env(spec->copy_tail).tail;
}

static common_ngram_map get_common_ngram_map(
        common_speculative_type type,
        const common_params_speculative_ngram_map & config) {
    uint16_t size_key   = config.size_n;
    uint16_t size_value = config.size_m;
    bool     key_only   = type == COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K;
    uint16_t min_hits   = config.min_hits;

    return common_ngram_map(size_key, size_value, key_only, min_hits);
}

std::string common_speculative_type_name_str(const std::vector<common_speculative_type> & types) {
    std::string result;

    for (size_t i = 0; i < types.size(); i++) {
        if (i > 0) {
            result += ",";
        }
        result += common_speculative_type_to_str(types[i]);
    }
    return result;
}

const char * common_speculative_all_types_str() {
    static std::string all_types_str = []() {
        std::vector<common_speculative_type> types;
        types.reserve(COMMON_SPECULATIVE_TYPE_COUNT);
        for (int i = 0; i < COMMON_SPECULATIVE_TYPE_COUNT; i++) {
            if (i == COMMON_SPECULATIVE_TYPE_GRAMMAR) {
                continue; // set by --spec-grammar-forced
            }
            types.push_back((common_speculative_type) i);
        }
        return common_speculative_type_name_str(types);
    }();
    return all_types_str.c_str();
}

std::string common_speculative_type_to_str(common_speculative_type type) {
    switch (type) {
        case COMMON_SPECULATIVE_TYPE_NONE:          return "none";
        case COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE:  return "draft-simple";
        case COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3:  return "draft-eagle3";
        case COMMON_SPECULATIVE_TYPE_DRAFT_MTP:     return "draft-mtp";
        case COMMON_SPECULATIVE_TYPE_DRAFT_MTP_ADAPTIVE: return "draft-mtp-adaptive";
        case COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH:  return "draft-dflash";
        case COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK:  return "draft-dspark";
        case COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE:  return "ngram-simple";
        case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K:   return "ngram-map-k";
        case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V: return "ngram-map-k4v";
        case COMMON_SPECULATIVE_TYPE_NGRAM_MOD:     return "ngram-mod";
        case COMMON_SPECULATIVE_TYPE_NGRAM_CACHE:   return "ngram-cache";
        case COMMON_SPECULATIVE_TYPE_GRAMMAR:       return "grammar-forced";
        case COMMON_SPECULATIVE_TYPE_DRAFT_SELFDRAFT: return "draft-self";
        default:                                    return "unknown";
    }
}

std::vector<common_speculative_type> common_speculative_types_from_names(const std::vector<std::string> & names) {
    std::vector<common_speculative_type> types;
    types.reserve(names.size());

    for (const auto & name : names) {
        auto type = common_speculative_type_from_name_map.find(name);
        if (type != common_speculative_type_from_name_map.end()) {
            if (type->second == COMMON_SPECULATIVE_TYPE_NONE) {
                return std::vector<common_speculative_type> { COMMON_SPECULATIVE_TYPE_NONE };
            }
            types.push_back(type->second);
            continue;
        }
        throw std::invalid_argument("unknown speculative type: " + name);
    }

    return types;
}

common_speculative_type common_speculative_type_from_name(const std::string & name) {
    const auto it = common_speculative_type_from_name_map.find(name);
    if (it == common_speculative_type_from_name_map.end()) {
        return COMMON_SPECULATIVE_TYPE_COUNT;
    }
    return it->second;
}

std::vector<common_speculative_type> common_speculative_types_from_gguf(const std::string & path) {
    gguf_context_ptr gguf_ctx(llama_model_load_metadata(path.c_str()));
    if (!gguf_ctx) {
        return {};
    }

    const int64_t arch_id = gguf_find_key(gguf_ctx.get(), "general.architecture");
    if (arch_id < 0 || gguf_get_kv_type(gguf_ctx.get(), arch_id) != GGUF_TYPE_STRING) {
        return {};
    }

    const std::string arch = gguf_get_val_str(gguf_ctx.get(), arch_id);
    if (arch == "gemma4-assistant") {
        SPC_INF("auto-detected speculative type '%s' from the draft model metadata (%s)\n",
                common_speculative_type_to_str(COMMON_SPECULATIVE_TYPE_DRAFT_MTP).c_str(), arch.c_str());
        return { COMMON_SPECULATIVE_TYPE_DRAFT_MTP };
    }
    if (arch != "dflash") {
        const int64_t bc_id = gguf_find_key(gguf_ctx.get(), (arch + ".block_count").c_str());
        if (bc_id < 0) {
            return {};
        }
        const uint32_t block_count = gguf_get_val_u32(gguf_ctx.get(), bc_id);

        if (block_count > 0 && gguf_find_tensor(gguf_ctx.get(), ("blk." + std::to_string(block_count - 1) + ".nextn.eh_proj.weight").c_str()) >= 0) {
            return { COMMON_SPECULATIVE_TYPE_DRAFT_MTP };
        }

        return {};
    }

    // the Markov head distinguishes draft-dspark from draft-dflash
    const auto type = gguf_find_tensor(gguf_ctx.get(), "markov_w1.weight") >= 0
                    ? COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK
                    : COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH;

    SPC_INF("auto-detected speculative type '%s' from the draft model metadata\n", common_speculative_type_to_str(type).c_str());

    return { type };
}

static uint32_t common_get_enabled_speculative_configs(const std::vector<common_speculative_type> & configs) {
    uint32_t result = 0;
    for (size_t i = 0; i < configs.size(); i++) {
        result |= (1u << configs[i]);
    }
    return result;
}

int32_t common_speculative_n_max(const common_params_speculative * spec) {
    int32_t n_max = 0;

    for (const auto type : spec->types) {
        switch (type) {
            case COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE:
            case COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3:
            case COMMON_SPECULATIVE_TYPE_DRAFT_MTP:
            case COMMON_SPECULATIVE_TYPE_DRAFT_MTP_ADAPTIVE:
            case COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH:
            case COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK:
            case COMMON_SPECULATIVE_TYPE_DRAFT_SELFDRAFT:
                n_max = std::max(n_max, std::max(0, spec->draft.n_max));
                break;
            case COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE:
                n_max = std::max(n_max, (int32_t) spec->ngram_simple.size_m);
                break;
            case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K:
                n_max = std::max(n_max, (int32_t) spec->ngram_map_k.size_m);
                break;
            case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V:
                n_max = std::max(n_max, (int32_t) spec->ngram_map_k4v.size_m);
                break;
            case COMMON_SPECULATIVE_TYPE_NGRAM_MOD:
                n_max = std::max(n_max, std::max(0, spec->ngram_mod.n_max));
                break;
            case COMMON_SPECULATIVE_TYPE_NGRAM_CACHE:
                n_max = std::max(n_max, (int32_t) common_speculative_impl_ngram_cache::n_draft_for(spec->ngram_cache));
                break;
            case COMMON_SPECULATIVE_TYPE_NONE:
            case COMMON_SPECULATIVE_TYPE_GRAMMAR:
            case COMMON_SPECULATIVE_TYPE_COUNT:
                break;
        }
    }

    if (n_max == 0 && spec->grammar_forced) {
        n_max = common_params_speculative::GRAMMAR_FORCED_N_MAX;
    }

    return n_max;
}

int32_t common_speculative_n_max(const common_speculative * spec) {
    int32_t n_max = 0;

    if (spec == nullptr) {
        return n_max;
    }

    for (const auto & impl : spec->impls) {
        n_max = std::max(n_max, std::max(0, impl->n_max));
    }

    return n_max;
}

bool common_speculative_is_causal(const common_speculative * spec) {
    if (spec == nullptr) {
        return false;
    }
    for (const auto & impl : spec->impls) {
        if (impl && impl->is_causal_drafter()) {
            return true;
        }
    }
    return false;
}

std::vector<double> common_speculative_synth_rates_resolve(const common_params_speculative * spec, int32_t n_max) {
    const bool has_length = spec->synth_len != -1.0;
    const bool has_rates  = !spec->synth_rates.empty();

    if (!has_length && !has_rates) {
        return {};
    }
    if (has_length && has_rates) {
        throw std::invalid_argument("synthetic acceptance length and rates are mutually exclusive");
    }

    if (n_max <= 0) {
        throw std::invalid_argument("synthetic acceptance requires at least one speculative token");
    }

    if (has_rates) {
        const auto & rates = spec->synth_rates;
        if (rates.size() != (size_t) n_max) {
            throw std::invalid_argument(string_format(
                    "synthetic acceptance rates must contain %d values, got %zu", n_max, rates.size()));
        }

        for (size_t i = 0; i < rates.size(); ++i) {
            if (!std::isfinite(rates[i]) || rates[i] < 0.0 || rates[i] > 1.0) {
                throw std::invalid_argument("synthetic acceptance rates must be finite and within [0, 1]");
            }
            if (i > 0 && rates[i] > rates[i - 1]) {
                throw std::invalid_argument("synthetic acceptance rates must be monotonically non-increasing");
            }
        }

        return rates;
    }

    const double length = spec->synth_len;
    const double length_max = (double) n_max + 1.0;
    if (!std::isfinite(length) || length < 1.0 || length > length_max) {
        throw std::invalid_argument(string_format(
                "synthetic acceptance length must be finite and within [1, %.0f]", length_max));
    }

    double p = 0.0;
    if (length == length_max) {
        p = 1.0;
    } else if (length > 1.0) {
        double p_min = 0.0;
        double p_max = 1.0;
        for (int i = 0; i < 32; ++i) {
            const double p_mid = 0.5 * (p_min + p_max);
            double sum = 0.0;
            double term = p_mid;
            for (int32_t j = 0; j < n_max; ++j) {
                sum += term;
                term *= p_mid;
            }

            if (sum < length - 1.0) {
                p_min = p_mid;
            } else {
                p_max = p_mid;
            }
        }
        p = 0.5 * (p_min + p_max);
    }

    std::vector<double> rates;
    rates.reserve(n_max);
    double rate = p;
    for (int32_t i = 0; i < n_max; ++i) {
        rates.push_back(rate);
        rate *= p;
    }

    return rates;
}

const common_spec_tree_marg * common_speculative_get_tree_marg(const common_speculative * spec, llama_seq_id seq_id) {
    if (!spec || seq_id < 0 || seq_id >= (llama_seq_id) spec->impl_last.size() || !spec->impl_last[seq_id]) {
        return nullptr;
    }
    return spec->impl_last[seq_id]->tree_marg(seq_id);
}

const common_spec_xtree * common_speculative_get_xtree(const common_speculative * spec, llama_seq_id seq_id) {
    if (!spec || seq_id < 0 || seq_id >= (llama_seq_id) spec->impl_last.size() || !spec->impl_last[seq_id]) {
        return nullptr;
    }
    return spec->impl_last[seq_id]->xtree(seq_id);
}

common_spec_xtree_calib * common_speculative_get_xtree_calib(common_speculative * spec, llama_seq_id seq_id) {
    if (!spec || seq_id < 0 || seq_id >= (llama_seq_id) spec->impl_last.size() || !spec->impl_last[seq_id]) {
        return nullptr;
    }
    return spec->impl_last[seq_id]->xtree_calib(seq_id);
}

const std::vector<double> & common_speculative_get_synth_probs(const common_speculative * spec) {
    GGML_ASSERT(spec);
    return spec->synth_probs;
}

const char * common_speculative_draft_sj_kvarn_error(const common_params & params) {
    const auto & draft = params.speculative.draft;
    const bool mtp = std::any_of(params.speculative.types.begin(), params.speculative.types.end(),
            [](common_speculative_type t) {
                return t == COMMON_SPECULATIVE_TYPE_DRAFT_MTP || t == COMMON_SPECULATIVE_TYPE_DRAFT_MTP_ADAPTIVE;
            });
    if (!mtp || params.speculative.has_dft() || params.n_parallel != 1 || params.sj_kvarn_bits_k == 0 || params.sj_kvarn_bits_v == 0) {
        return "--spec-draft-sjkvarn requires single-sequence MTP and a SJ-KVaRN trunk";
    }
    if (draft.cache_type_k != GGML_TYPE_COUNT || draft.cache_type_v != GGML_TYPE_COUNT) {
        return "--spec-draft-sjkvarn cannot be combined with -ctkd/-ctvd";
    }
    if (draft.attn_window > 0) {
        return "--spec-draft-sjkvarn cannot be combined with a positive --spec-draft-window";
    }
    if (draft.n_max < 0 || params.sj_kvarn_tail < (uint32_t) draft.n_max + 1) {
        return "--spec-draft-sjkvarn requires a tail larger than the maximum draft width";
    }
    return nullptr;
}

common_params common_base_params_to_speculative(const common_params & params) {
    const bool has_draft = params.speculative.has_dft();
    const bool spec_mtp = std::any_of(params.speculative.types.begin(), params.speculative.types.end(),
            [](common_speculative_type t) {
                return t == COMMON_SPECULATIVE_TYPE_DRAFT_MTP || t == COMMON_SPECULATIVE_TYPE_DRAFT_MTP_ADAPTIVE;
            });

    const auto & params_spec = params.speculative.draft;
    common_params result = params;

    result.n_seq_tree   = 0; // the drafter keeps one sequence per slot

    // --expert-stats: the router callback watches the target only; a draft would add its own layers to the stats and a sync
    // at every router of each draft step
    if (params.endpoint_experts) {
        result.cb_eval           = nullptr;
        result.cb_eval_user_data = nullptr;
    }

    result.embedding    = false;
    result.pooling_type = LLAMA_POOLING_TYPE_UNSPECIFIED;

    // an MTP draft's prompt pass is split by llama_decode into ubatches of the draft's own size, so a smaller draft ubatch
    // only shrinks its compute buffer (about 0.8 MiB per row for Flash-Next); a separate MTP draft file defaults to 2048 rows
    const int32_t ub_cap = params_spec.n_ubatch >= 0 ? params_spec.n_ubatch : (spec_mtp && has_draft ? 2048 : 0);
    if (spec_mtp && ub_cap > 0) {
        result.n_ubatch = std::min(params.n_ubatch == 0 ? params.n_batch : params.n_ubatch, ub_cap);
    }

    const char * lean = std::getenv("LLAMA_MTP_DRAFT_COMPUTE_LEAN");
    if (lean && std::strcmp(lean, "1") == 0 && spec_mtp && !has_draft && params.n_parallel == 1) {
        // Catch-up still needs the full logical batch; decode splits it into smaller microbatches.
        // An explicit smaller --spec-draft-n-ubatch (already in result.n_ubatch) is kept.
        result.n_ubatch = std::min(result.n_ubatch == 0 ? params.n_batch : result.n_ubatch, 64);
    }

    // LLAMA_MTP_DRAFT_UB_MULTI=1 (opt-in, MULTI4LSA W1): with several slots and no -ubd, cap the built-in MTP draft
    // ubatch at 8 rows per slot. Each stream's attention then has <= 8 query rows and stays on the fused quantized-KV
    // kernel; a wider draft ubatch falls to the generic path, which copies every stream's K and V to F16 at once
    // (1,168 MiB at 4 slots x 64K, linear in context). Same as -ubd 8*n_parallel; an explicit -ubd wins.
    const char * ub_multi = std::getenv("LLAMA_MTP_DRAFT_UB_MULTI");
    if (ub_multi && std::strcmp(ub_multi, "1") == 0 && spec_mtp && !has_draft && params.n_parallel > 1 &&
            params_spec.n_ubatch < 0) {
        result.n_ubatch = std::min(params.n_ubatch == 0 ? params.n_batch : params.n_ubatch, 8*params.n_parallel);
    }

    // fork UBDEFAULT: the main ub was raised to the 24 GB auto ceiling; an auto draft ub keeps the old one
    if (params_spec.n_ubatch < 0 && params_spec.n_ubatch_auto_cap > 0) {
        result.n_ubatch = std::min(result.n_ubatch == 0 ? params.n_batch : result.n_ubatch, params_spec.n_ubatch_auto_cap);
    }

    if (has_draft) {
        bool one_card_env = false; // GGML_TS_DRAFT_ONE_CARD pinned the drafter to one card (DRAFTPLACE below)
        // default to global devices value
        if (!params_spec.devices.empty()) {
            result.devices           = params_spec.devices;
        } else if (params.split_mode == LLAMA_SPLIT_MODE_TENSOR) {
            // GGML_TS_DRAFT_ONE_CARD=<dev index|off> (default auto for shared DFlash/DSpark): pin a separate draft
            // model to one GPU under -sm tensor so the drafter avoids cross-card all-reduces while the target stays split.
            std::vector<ggml_backend_dev_t> cand;
            if (!params.devices.empty()) {
                for (ggml_backend_dev_t d : params.devices) {
                    if (d == nullptr) {
                        break;
                    }
                    cand.push_back(d);
                }
            } else {
                std::vector<ggml_backend_dev_t> rpc_devs;
                std::vector<ggml_backend_dev_t> gpu_devs;
                ggml_backend_dev_t igpu_dev = nullptr;
                for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
                    ggml_backend_dev_t d = ggml_backend_dev_get(i);
                    const enum ggml_backend_dev_type dtype = ggml_backend_dev_type(d);
                    if (dtype == GGML_BACKEND_DEVICE_TYPE_IGPU) {
                        if (igpu_dev == nullptr) {
                            igpu_dev = d;
                        }
                        continue;
                    }
                    if (dtype != GGML_BACKEND_DEVICE_TYPE_GPU) {
                        continue;
                    }
                    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(d);
                    if (reg != nullptr && std::string(ggml_backend_reg_name(reg)) == "RPC") {
                        rpc_devs.push_back(d);
                        continue;
                    }
                    ggml_backend_dev_props props{};
                    ggml_backend_dev_get_props(d, &props);
                    const bool duplicate = std::any_of(gpu_devs.begin(), gpu_devs.end(), [&](ggml_backend_dev_t existing) {
                        ggml_backend_dev_props existing_props{};
                        ggml_backend_dev_get_props(existing, &existing_props);
                        return props.device_id != nullptr && existing_props.device_id != nullptr &&
                               std::string(props.device_id) == existing_props.device_id;
                    });
                    if (!duplicate) {
                        gpu_devs.push_back(d);
                    }
                }
                cand.insert(cand.end(), rpc_devs.begin(), rpc_devs.end());
                cand.insert(cand.end(), gpu_devs.begin(), gpu_devs.end());
                if (gpu_devs.empty() && igpu_dev != nullptr) {
                    cand.push_back(igpu_dev);
                }
            }

            const char * env_dev = std::getenv("GGML_TS_DRAFT_ONE_CARD");
            if (env_dev != nullptr && env_dev[0] != '\0') {
                if (std::strcmp(env_dev, "off") == 0 || std::strcmp(env_dev, "-1") == 0) {
                    LOG_INF("%s: GGML_TS_DRAFT_ONE_CARD=%s; keeping -sm tensor on separate draft model\n", __func__, env_dev);
                } else {
                    char * end = nullptr;
                    const long idx = std::strtol(env_dev, &end, 10);
                    if (end != env_dev && *end == '\0' && idx >= 0 && (size_t) idx < cand.size()) {
                        result.devices    = { cand[(size_t) idx], nullptr };
                        result.split_mode = LLAMA_SPLIT_MODE_LAYER;
                        one_card_env      = true;
                    } else {
                        static bool warned = false;
                        if (!warned) {
                            warned = true;
                            LOG_WRN("%s: GGML_TS_DRAFT_ONE_CARD=%s is out of range for %zu tensor-split devices; ignoring\n",
                                    __func__, env_dev, cand.size());
                        }
                    }
                }
            } else {
                const bool is_shared_draft =
                    std::find(params.speculative.types.begin(), params.speculative.types.end(), COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH) != params.speculative.types.end() ||
                    std::find(params.speculative.types.begin(), params.speculative.types.end(), COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK) != params.speculative.types.end();
                if (cand.size() > 1 && (params.speculative.auto_qwen4_dflash2 || is_shared_draft)) {
                    ggml_backend_dev_t target_primary = (params.main_gpu >= 0 && (size_t) params.main_gpu < cand.size())
                        ? cand[(size_t) params.main_gpu] : nullptr;
                    ggml_backend_dev_t draft_primary = nullptr;
                    size_t draft_free = 0;
                    const size_t tie_margin = 256ull * 1024 * 1024;
                    for (ggml_backend_dev_t d : cand) {
                        size_t free = 0, total = 0;
                        ggml_backend_dev_memory(d, &free, &total);
                        if (draft_primary == nullptr) {
                            draft_primary = d;
                            draft_free = free;
                            continue;
                        }
                        if (free > draft_free + tie_margin) {
                            draft_primary = d;
                            draft_free = free;
                        } else if (draft_primary == target_primary && d != target_primary && free + tie_margin >= draft_free) {
                            draft_primary = d;
                            draft_free = free;
                        }
                    }
                    if (draft_primary != nullptr) {
                        result.devices    = { draft_primary, nullptr };
                        result.split_mode = LLAMA_SPLIT_MODE_LAYER;
                        LOG_INF("%s: auto-selected %s as single-GPU draft device under -sm tensor\n",
                                __func__, ggml_backend_dev_name(draft_primary));
                    }
                }
            }
        }
        result.model                 = params_spec.mparams;
        result.n_gpu_layers          = params_spec.n_gpu_layers;
        result.tensor_buft_overrides = params_spec.tensor_buft_overrides;

        // a draft pinned to a single device doesn't need the meta wrapper an inherited -sm tensor would give it
        // (the device list is null-terminated, so a single device means size 2)
        const size_t n_devs = std::count_if(result.devices.begin(), result.devices.end(),
                [](ggml_backend_dev_t d) { return d != nullptr; });
        if (n_devs == 1) {
            result.split_mode = LLAMA_SPLIT_MODE_LAYER;
        } else if (n_devs > 1 && params.split_mode == LLAMA_SPLIT_MODE_TENSOR) {
            const bool is_dspark = std::find(params.speculative.types.begin(), params.speculative.types.end(),
                    COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK) != params.speculative.types.end();
            const char * split_env = std::getenv("LLAMA_DSPARK_LAYER_SPLIT");
            const bool allow_layer_split = split_env == nullptr || std::strcmp(split_env, "0") != 0;
            const char * env_dev = std::getenv("GGML_TS_DRAFT_ONE_CARD");
            const bool one_card_off = env_dev != nullptr && (std::strcmp(env_dev, "off") == 0 || std::strcmp(env_dev, "-1") == 0);
            uint64_t draft_bytes = 0;
            if (is_dspark && allow_layer_split && !one_card_off && !params_spec.mparams.path.empty()) {
                std::error_code ec;
                draft_bytes = std::filesystem::file_size(std::filesystem::u8path(params_spec.mparams.path), ec);
                if (ec) {
                    draft_bytes = 0;
                }
            }
            if (draft_bytes >= (2ull << 30)) {
                result.split_mode = LLAMA_SPLIT_MODE_LAYER;
                result.main_gpu   = 0;
                bool has_user_split = false;
                for (size_t i = 0; i < n_devs; ++i) {
                    has_user_split = has_user_split || params.tensor_split[i] != 0.0f;
                }
                if (!has_user_split) {
                    std::fill(std::begin(result.tensor_split), std::end(result.tensor_split), 0.0f);
                    std::vector<size_t> free_vec(n_devs, 0);
                    size_t wi = 0;
                    for (ggml_backend_dev_t d : result.devices) {
                        if (d == nullptr || wi >= n_devs) {
                            break;
                        }
                        size_t f = 0, t = 0;
                        ggml_backend_dev_memory(d, &f, &t);
                        free_vec[wi] = f;
                        result.tensor_split[wi] = std::max(1.0f, (float) (f / (1024 * 1024)));
                        wi++;
                    }
                    if (n_devs == 2) {
                        const size_t asym = 512ull << 20;
                        if (free_vec[0] + asym < free_vec[1]) {
                            result.tensor_split[0] = 0.24f;
                            result.tensor_split[1] = 0.76f;
                        } else if (free_vec[1] + asym < free_vec[0]) {
                            result.tensor_split[0] = 0.76f;
                            result.tensor_split[1] = 0.24f;
                        }
                    }
                }
            }
        }

        // fork (DRAFTPLACE): the Gemma 4 assistant reads the main model's KV cache in place. Under -sm tensor that cache
        // lives on the tensor-split (Meta) device, and drafter layers placed anywhere else cannot read it: the load
        // aborted with GGML_ASSERT(ggml_backend_buffer_is_meta) for -ngld below all drafter layers and for -devd with
        // other devices, and failed for -devd none (12-10, 2x RTX 3090, q8_0 and SJ-KVaRN KV). Only
        // GGML_TS_DRAFT_ONE_CARD over a plain KV cache has a working copy path (an SJ-KVaRN cache has none), so every
        // other such placement loads the drafter like the main model instead (its devices, -sm tensor, its -ngl).
        const common_gguf_info di = params.split_mode == LLAMA_SPLIT_MODE_TENSOR
                ? common_get_gguf_info(params_spec.mparams.path) : common_gguf_info{};
        if (params.split_mode == LLAMA_SPLIT_MODE_TENSOR && di.arch == "gemma4-assistant") {
            const bool sj_main = params.sj_kvarn_bits_k > 0 || params.sj_kvarn_bits_v > 0;
            // the main model's Meta devices as llama_prepare_model_devices resolves them: -dev, else every non-CPU device
            auto devs = [](const std::vector<ggml_backend_dev_t> & v) {
                return std::vector<ggml_backend_dev_t>(v.begin(), std::find(v.begin(), v.end(), nullptr));
            };
            std::vector<ggml_backend_dev_t> main_devs = devs(params.devices);
            if (params.devices.empty()) {
                for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
                    ggml_backend_dev_t d = ggml_backend_dev_get(i);
                    if (ggml_backend_dev_buffer_type(d) != ggml_backend_cpu_buffer_type()) {
                        main_devs.push_back(d);
                    }
                }
            }
            std::string why;
            if (!params_spec.devices.empty() && params_spec.devices.front() == nullptr) {
                why = "-devd none";
            } else if (!params_spec.devices.empty() && devs(params_spec.devices) != main_devs) {
                why = "-devd (devices other than the main model's)";
            } else if (params_spec.n_gpu_layers >= 0 && (di.n_layer == 0 || params_spec.n_gpu_layers < (int32_t) di.n_layer + 1)) {
                why = "-ngld " + std::to_string(params_spec.n_gpu_layers);
            } else if (one_card_env && sj_main) {
                why = "GGML_TS_DRAFT_ONE_CARD over an SJ-KVaRN cache";
            }
            if (!why.empty()) {
                result.devices      = params.devices;
                result.n_gpu_layers = params.n_gpu_layers;
                static std::atomic<bool> warned{false};
                if (!warned.exchange(true)) {
                    LOG_WRN("%s: %s ignored: the Gemma 4 drafter reads the main model's KV cache in place, so under -sm tensor "
                            "it loads on the main model's devices with -sm tensor and the main model's -ngl\n", __func__, why.c_str());
                }
            }
            // the main model is a Meta device even over one card (-sm tensor -dev CUDA0); only the GGML_TS_DRAFT_ONE_CARD
            // copy path (plain KV) may take the drafter off it
            if (!why.empty() || !one_card_env) {
                result.split_mode = params.split_mode;
            }
        }

        if (params_spec.cpuparams.n_threads > 0) {
            result.cpuparams.n_threads       = params_spec.cpuparams.n_threads;
            result.cpuparams_batch.n_threads = params_spec.cpuparams_batch.n_threads;
        }
        // engage proof for A/B screens (LLAMA_PRESET_DRAFT_TB1, common/preset.cpp): printed where the draft context's
        // threads are set, so it shows whether the 1 batch thread really reached the drafter
        if (const char * tb1 = std::getenv("LLAMA_PRESET_DRAFT_TB1"); tb1 && std::string(tb1) == "1") {
            static std::atomic<bool> tb1_logged{false};
            if (!tb1_logged.exchange(true)) {
                if (result.cpuparams_batch.n_threads == 1) {
                    LOG_WRN("LLAMA_PRESET_DRAFT_TB1_ENGAGED: draft context batch threads 1 (draft threads %d)\n",
                            result.cpuparams.n_threads);
                } else {
                    LOG_WRN("LLAMA_PRESET_DRAFT_TB1=1 not taken: draft context batch threads %d (draft threads %d)\n",
                            result.cpuparams_batch.n_threads, result.cpuparams.n_threads);
                }
            }
        }
    }

    // draft KV cache types: an unset flag (GGML_TYPE_COUNT) inherits the main context's -ctk / -ctv, so the drafter
    // sees the same quantization error as the verifier (exception: an MTP drafter over a SJ-KVaRN trunk, below); an explicit --spec-draft-type-k/-v wins, K and V independently.
    // result.speculative.draft keeps the unresolved values so the draft context creation can log which were inherited
    result.cache_type_k  = params_spec.cache_type_k != GGML_TYPE_COUNT ? params_spec.cache_type_k : params.cache_type_k;
    result.cache_type_v  = params_spec.cache_type_v != GGML_TYPE_COUNT ? params_spec.cache_type_v : params.cache_type_v;
    // A SJ-KVaRN trunk cannot be inherited (see below) and would leave the drafter on the plain F16 cache, so an unset
    // draft type defaults to COMMON_SJKVARN_MTP_DRAFT_KV there (tq5_0 K / turbo4 V: the fused attention path at every
    // MTP width 1-8; tq6_0/tq6_0 at width 5 takes the slow f16-convert route unless GGML_SLOWKV is set).
    // The fused route needs D = 256. A built-in MTP head has that size, and so does a separate MTP file
    // (-md plus draft-mtp / draft-mtp-adaptive: that context is LLAMA_CONTEXT_TYPE_MTP). Flash-Next loads the
    // head as -md, so has_draft is true and the old !has_draft test left the draft cache at the plain f16
    // -ctk sjkvarnN stores. A non-MTP separate draft (EAGLE3 / DFlash, or -md with no MTP type) keeps the plain
    // cache, because its head size may not be 256. A trunk that is SJ-KVaRN on one side only fails the pair
    // check before this runs.
    const bool sj_kvarn_mtp_default = spec_mtp || !has_draft;
    if (sj_kvarn_mtp_default && params.sj_kvarn_bits_k > 0 && params_spec.cache_type_k == GGML_TYPE_COUNT) {
        result.cache_type_k = COMMON_SJKVARN_MTP_DRAFT_KV[0];
        result.speculative.draft.cache_type_sj_kvarn_default = true;
    }
    if (sj_kvarn_mtp_default && params.sj_kvarn_bits_v > 0 && params_spec.cache_type_v == GGML_TYPE_COUNT) {
        result.cache_type_v = COMMON_SJKVARN_MTP_DRAFT_KV[1];
        result.speculative.draft.cache_type_sj_kvarn_default = true;
    }
    // A quantized trunk must not leave an unset draft cache at f16 (q8_0/q8_0 trunk -> q8_0 draft).
    // Inheritance above already copies that trunk type. This is the backstop if a later default wrote f16.
    // Explicit -ctkd/-ctvd f16 still wins (the flag is not GGML_TYPE_COUNT). SJ-KVaRN's plain trunk type is
    // f16, and ggml_is_quantized(F16) is false, so this does not replace the tq5_0/turbo4 default.
    if (params_spec.cache_type_k == GGML_TYPE_COUNT && result.cache_type_k == GGML_TYPE_F16 && ggml_is_quantized(params.cache_type_k)) {
        result.cache_type_k = params.cache_type_k;
    }
    if (params_spec.cache_type_v == GGML_TYPE_COUNT && result.cache_type_v == GGML_TYPE_F16 && ggml_is_quantized(params.cache_type_v)) {
        result.cache_type_v = params.cache_type_v;
    }
    // The first block-streaming implementation owns only the target cache.
    // MTP keeps its ordinary cache until both contexts can share one pool.
    result.kv_stream_arena_mib = 0;
    // INKKV: the Inkling DSpark drafter (-md DSpark file, draft-dspark) keeps the trunk's SJ-KVaRN 4/4 on its
    // full-attention layer (the SWA layers stay F16, as on the trunk; llama_kv_cache_iswa packs the 128-wide head
    // pairs). On with LLAMA_DSPARK_DRAFT_SJKVARN=1 or --spec-draft-sjkvarn; an explicit -ctkd/-ctvd keeps it off. A non-Inkling draft-dspark
    // model refuses the SJ-KVaRN cache at context creation (head size), so the switch is the way back there.
    const bool spec_dspark = has_draft && std::any_of(params.speculative.types.begin(), params.speculative.types.end(),
            [](common_speculative_type t) { return t == COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK; });
    const bool small_card_kv = common_is_small_card_preset_or_gpu(params);
    // Opt-in on 24 GB+ (2026-11-22 speed gate, ABBA 6v6 vs F16 drafter: saves 4,096 B/token F16 KV);
    // default-ON on small cards (<16 GB / 8/10/12* presets) over a 4/4 SJ-KVaRN trunk so DSpark never
    // silently allocates F16 draft KV on small cards (LLAMA_DSPARK_DRAFT_SJKVARN=0 or explicit -ctkd f16 wins).
    const bool dspark_sj = spec_dspark && !spec_mtp && (params_spec.sj_kvarn_explicit ? params_spec.sj_kvarn : [&] {
            const char * e = std::getenv("LLAMA_DSPARK_DRAFT_SJKVARN");
            if (e && *e) { return std::atoi(e) != 0; }
            return small_card_kv;
        }()) && params.sj_kvarn_bits_k == 4 && params.sj_kvarn_bits_v == 4 &&
        params_spec.cache_type_k == GGML_TYPE_COUNT && params_spec.cache_type_v == GGML_TYPE_COUNT &&
        params.sj_kvarn_edge_layers == 0 && params.sj_kvarn_transform.empty();
    // On small cards over a SJ-KVaRN trunk, non-MTP non-DSpark separate drafters (e.g. DFlash2/EAGLE3) also
    // default to quantized q8_0/q8_0 KV instead of silently inheriting F16 (explicit -ctkd/-ctvd f16 still wins).
    if (small_card_kv && !sj_kvarn_mtp_default && !dspark_sj &&
            params.sj_kvarn_bits_k > 0 && params.sj_kvarn_bits_v > 0) {
        if (params_spec.cache_type_k == GGML_TYPE_COUNT && result.cache_type_k == GGML_TYPE_F16) {
            result.cache_type_k = GGML_TYPE_Q8_0;
            result.speculative.draft.cache_type_sj_kvarn_default = true;
        }
        if (params_spec.cache_type_v == GGML_TYPE_COUNT && result.cache_type_v == GGML_TYPE_F16) {
            result.cache_type_v = GGML_TYPE_Q8_0;
            result.speculative.draft.cache_type_sj_kvarn_default = true;
        }
    }
    // fork: the automatic default has the same parameter bounds as explicit DSJ.
    const char * sj_kvarn_error = common_speculative_draft_sj_kvarn_error(params);
    result.speculative.draft.sj_kvarn = !dspark_sj && (params_spec.sj_kvarn ||
        (!params_spec.sj_kvarn_explicit && sj_kvarn_error == nullptr));
    if (dspark_sj) {
        // the trunk's -ctk/-ctv sjkvarn4 plain type (F16) and its SJ-KVaRN settings are kept as they are in params;
        // the server's SJ-KVaRN cut / checkpoint rules then cover the draft cache too (draft.sj_kvarn)
        result.cache_type_k = params.cache_type_k;
        result.cache_type_v = params.cache_type_v;
        result.speculative.draft.cache_type_sj_kvarn_default = false;
        result.speculative.draft.sj_kvarn = true;
    } else if (result.speculative.draft.sj_kvarn) {
        if (sj_kvarn_error != nullptr) {
            throw std::invalid_argument(sj_kvarn_error);
        }
        // fork: resolve the ordered shortlist against the loaded tokenizer, keeping explicit map and hot values.
        if (!(params.speculative.user_set & (COMMON_PARAMS_SPECULATIVE_USER_DRAFT_VOCAB_MAP | COMMON_PARAMS_SPECULATIVE_USER_DRAFT_VOCAB_HOT)) &&
                params_spec.vocab_map == "auto" && params_spec.vocab_hot == 0) {
            const char * q4_v32k = std::getenv("LLAMA_Q4_V32K_HOT");
            if (spec_mtp && q4_v32k != nullptr && std::atoi(q4_v32k) != 0) {
                result.speculative.draft.vocab_map = "auto:32768";
                result.speculative.draft.vocab_hot = 2048;
            } else {
                result.speculative.draft.vocab_map = "auto:rm24h";
            }
        }
        // the drafter keeps the trunk's SJ-KVaRN regions instead of the tq5_0/turbo4 default above
        result.cache_type_k = params.sj_kvarn_staging_type;
        result.cache_type_v = params.sj_kvarn_staging_type;
        result.speculative.draft.cache_type_sj_kvarn_default = false;
    } else {
        // the draft/MTP context shares cells with the target (or is a separate small cache): never SJ-KVaRN.
        // A SJ-KVaRN trunk (-ctk/-ctv sj_kvarnN) leaves cache_type_k/v at the plain type -ctk/-ctv sj_kvarnN set (F16),
        // so an unset draft type is resolved above to tq5_0/turbo4 instead of that plain cache.
        if (spec_mtp && (params.n_parallel > 1 || params.n_parallel_defaulted) &&
                !(params.speculative.user_set & (COMMON_PARAMS_SPECULATIVE_USER_DRAFT_VOCAB_MAP | COMMON_PARAMS_SPECULATIVE_USER_DRAFT_VOCAB_HOT)) &&
                params_spec.vocab_map == "auto" && params_spec.vocab_hot == 0) {
            const char * multi_rm24h = std::getenv("LLAMA_MTP_MULTI_RM24H");
            if (multi_rm24h == nullptr || multi_rm24h[0] == '\0' || std::atoi(multi_rm24h) != 0) {
                result.speculative.draft.vocab_map = "auto:rm24h";
            }
        }
        result.sj_kvarn_bits_k  = 0;
        result.sj_kvarn_bits_v  = 0;
        result.sj_kvarn_tail_max = 0;
        result.sj_kvarn_flush_chunk = 0;
        result.kv_gpu_tokens = 0;
        result.kv_gpu_tokens_set = false;
        result.kv_gpu_tokens_explicit = false;
    }
    // The nextn layer has no trunk edge tier, and no WUSH transform (the file covers trunk layers only).
    result.sj_kvarn_edge_layers = 0;
    result.sj_kvarn_transform.clear();
    result.n_outputs_max = params.n_parallel;
    result.n_outputs_max_per_seq = 1;

    // upstream --spec-draft-n-ubatch for the other draft types; MTP is sized above (-1 = auto, 0 = main -ub)
    if (!spec_mtp && params_spec.n_ubatch > 0) {
        result.n_ubatch = params_spec.n_ubatch;
    }

    // fork (DFUB): a DFlash context takes n_outputs_max = n_batch (encoder arch), so its boot reserve sizes logits for
    // every ub row over the full vocab: 512 x 202048 x 4 B = 395 of 410 MiB on Muse Glimmer 1.5 (RTX 3080 10 GB). Its
    // prompt pass (target feature injection, no outputs) is split into ub pieces, so an auto draft ub keeps 64 rows
    // (32 per slot from 3 slots up, a full 32-row block each) on small cards. -ubd N sets it, -ubd 0 = the main -ub;
    // LLAMA_DFLASH_DRAFT_UB=N caps any card at N, =0 turns the cap off.
    const bool spec_dflash = has_draft && !spec_mtp && (params_spec.dflash || std::any_of(params.speculative.types.begin(),
            params.speculative.types.end(), [](common_speculative_type t) { return t == COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH; }));
    if (spec_dflash && params_spec.n_ubatch < 0) {
        const int32_t ub_auto = std::max(64, 32*std::max(1, params.n_parallel));
        const char *  ub_env  = std::getenv("LLAMA_DFLASH_DRAFT_UB");
        const int32_t ub_cap  = ub_env && *ub_env ? std::max(0, std::atoi(ub_env)) :
                                common_is_small_card_preset_or_gpu(params) ? ub_auto : 0;
        if (ub_cap > 0) {
            result.n_ubatch = std::min(result.n_ubatch == 0 ? params.n_batch : result.n_ubatch, ub_cap);
        }
    }

    // the MoE cache is only used by the target context (SIZE_MAX = off, no auto-size; fork INKSMALL2)
    result.moe_cache_size = SIZE_MAX;
    result.moe_cache.user_off = params.moe_cache.user_off_draft; // the draft cache is judged on its own layers (--moe-cache-draft-mib)
    // fork (INKCACHEUX) GS1: LLAMA_MOE_CACHE_DRAFT_MIB=N (--moe-cache-draft-mib) gives a separate draft model its own N MiB
    // cache (off by default; an MTP head that shares the target's weights uses the target's cache and controls)
    if (const char * v = getenv("LLAMA_MOE_CACHE_DRAFT_MIB"); has_draft && v && atoll(v) > 0) {
        result.moe_cache_size = (size_t) atoll(v)*1024*1024;
    }

    // dflash/dspark decode the whole noise block in a single pass and sample every block position on the backend
    // TODO: refactor such properties to be announced by the speculative types
    //       something like `struct common_speculative_type_props common_speculative_type_get_props(...);`
    const bool has_block_draft = std::any_of(
        params.speculative.types.begin(), params.speculative.types.end(),
        [](common_speculative_type t) {
            return t == COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH || t == COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK;
        });
    if (has_block_draft) {
        // per-seq output positions: DFlash decodes anchor + n_max masks (n_max + 1); DSpark n_max -> +1 covers both
        const int32_t per_seq = std::max(1, params_spec.n_max + 1);
        result.n_outputs_max = params.n_parallel * per_seq;
        if (params_spec.backend_sampling) {
            result.n_outputs_max_per_seq = per_seq;
        }
    }

    // chained MTP drafting outputs logits for every chain step in one decode
    const char * qwen_chain = std::getenv("LLAMA_MTP_QWEN4EXP_CHAIN");
    const bool qwen_chain_on = (qwen_chain && std::strcmp(qwen_chain, "1") == 0) ||
            (common_speculative_q4p_round_enabled() && !(qwen_chain && std::strcmp(qwen_chain, "0") == 0));
    if (common_speculative_mtp_chain_enabled(params_spec) || qwen_chain_on || common_speculative_mtp_batch_draft_enabled()) {
        const int32_t per_seq = std::max(1, params_spec.n_max);
        result.n_outputs_max = std::max(result.n_outputs_max, params.n_parallel * per_seq);
    }

    return result;
}

struct common_speculative_init_result::impl {
    impl() = default;
    ~impl() = default;

    // note: the order in which model, context, etc. are declared matters because their destructors will be called bottom-to-top
    // [LAYERDRAFT] keep the pinned drafter's device list / split alive until after model and context are destroyed
    std::vector<ggml_backend_dev_t> pin_devs;
    std::vector<float>              pin_split;

    llama_model_ptr   model;
    llama_context_ptr context;
};

bool common_speculative_mtp_pin_wanted(const common_params & params) {
    const auto & types = params.speculative.types;
    const bool spec_mtp = std::find(types.begin(), types.end(), COMMON_SPECULATIVE_TYPE_DRAFT_MTP) != types.end() ||
                          std::find(types.begin(), types.end(), COMMON_SPECULATIVE_TYPE_DRAFT_MTP_ADAPTIVE) != types.end();
    const char * pin = getenv("LLAMA_MTP_DRAFT_PIN");
    return spec_mtp && params.speculative.has_dft() && params.speculative.draft.devices.empty() &&
           params.split_mode == LLAMA_SPLIT_MODE_LAYER && (!pin || strcmp(pin, "0") != 0);
}

void common_speculative_mtp_pin_fit(const common_params & params, llama_model_params & mparams,
                                    std::vector<ggml_backend_dev_t> & devs, std::vector<float> & split) {
    if (!common_speculative_mtp_pin_wanted(params)) {
        return;
    }
    // mirror llama_prepare_model_devices(): --device, else RPC first, deduplicated GPUs, iGPUs only without GPUs
    std::vector<ggml_backend_dev_t> tgt;
    if (!params.devices.empty()) {
        for (ggml_backend_dev_t d : params.devices) {
            if (d == nullptr) {
                break;
            }
            tgt.push_back(d);
        }
    } else {
        std::vector<ggml_backend_dev_t> rpc;
        std::vector<ggml_backend_dev_t> gpus;
        std::vector<ggml_backend_dev_t> igpus;
        for (size_t i = 0; i < ggml_backend_dev_count(); i++) {
            ggml_backend_dev_t d = ggml_backend_dev_get(i);
            const enum ggml_backend_dev_type t = ggml_backend_dev_type(d);
            if (t == GGML_BACKEND_DEVICE_TYPE_GPU) {
                ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(d);
                if (reg && strcmp(ggml_backend_reg_name(reg), "RPC") == 0) {
                    rpc.push_back(d);
                } else {
                    ggml_backend_dev_props props = {};
                    ggml_backend_dev_get_props(d, &props);
                    const bool dup = std::any_of(gpus.begin(), gpus.end(), [&props](ggml_backend_dev_t ex) {
                        ggml_backend_dev_props ep = {};
                        ggml_backend_dev_get_props(ex, &ep);
                        return props.device_id && ep.device_id && strcmp(props.device_id, ep.device_id) == 0;
                    });
                    if (!dup) {
                        gpus.push_back(d);
                    }
                }
            } else if (t == GGML_BACKEND_DEVICE_TYPE_IGPU) {
                if (igpus.empty() || ggml_backend_dev_backend_reg(d) == ggml_backend_dev_backend_reg(igpus.back())) {
                    igpus.push_back(d);
                }
            }
        }
        tgt.insert(tgt.end(), rpc.begin(), rpc.end());
        tgt.insert(tgt.end(), gpus.begin(), gpus.end());
        if (gpus.empty()) {
            tgt.insert(tgt.end(), igpus.begin(), igpus.end());
        }
    }
    // under -sm layer the target's last layers go to the last device with a nonzero share
    const size_t n_split = std::min(tgt.size(), llama_max_devices());
    int last = (int) tgt.size() - 1;
    bool has_split = false;
    for (size_t i = 0; i < n_split; i++) {
        has_split = has_split || params.tensor_split[i] != 0.0f;
    }
    if (has_split) {
        last = (int) n_split - 1;
        while (last > 0 && params.tensor_split[last] == 0.0f) {
            last--;
        }
    }
    if (tgt.size() < 2 || last < 0) {
        return;
    }
    const enum ggml_backend_dev_type last_type = ggml_backend_dev_type(tgt[last]);
    if (last_type != GGML_BACKEND_DEVICE_TYPE_GPU && last_type != GGML_BACKEND_DEVICE_TYPE_IGPU) {
        return;
    }
    devs  = { tgt[last], nullptr };
    split.assign(llama_max_devices(), 0.0f);
    mparams.devices      = devs.data();
    mparams.tensor_split = split.data();
    mparams.split_mode   = LLAMA_SPLIT_MODE_LAYER;
    mparams.main_gpu     = 0;
}

common_speculative_init_result::common_speculative_init_result(
    common_params & params,
      llama_model * model_tgt,
    llama_context * ctx_tgt) :
    pimpl(new impl{}) {
    const bool has_draft = params.speculative.has_dft();
    const bool spec_mtp = std::find(params.speculative.types.begin(),
                                    params.speculative.types.end(),
                                    COMMON_SPECULATIVE_TYPE_DRAFT_MTP) != params.speculative.types.end() ||
                          std::find(params.speculative.types.begin(),
                                    params.speculative.types.end(),
                                    COMMON_SPECULATIVE_TYPE_DRAFT_MTP_ADAPTIVE) != params.speculative.types.end();
    GGML_ASSERT(has_draft || spec_mtp);

    const char * shared_experts = getenv("GGML_MOE_CACHE_MTP_SHARED");
    if (has_draft && spec_mtp && shared_experts && strcmp(shared_experts, "1") == 0) {
        if (!params.tensor_buft_overrides.empty() && params.tensor_buft_overrides.back().pattern == nullptr) {
            params.tensor_buft_overrides.pop_back();
        }
        params.tensor_buft_overrides.insert(params.tensor_buft_overrides.begin(), llm_ffn_exps_cpu_override());
        params.tensor_buft_overrides.push_back({nullptr, nullptr});
        LOG_INF("%s: MTP expert weights use host storage and the target expert cache\n", __func__);
    }

    auto mparams = common_model_params_to_llama(params);
    if (params.speculative.draft.compact_moe && has_draft) {
        mparams.compact_draft_moe_mode = params.speculative.draft.compact_moe_load_mode;
    }
    // fork (SJKVG4): the Gemma 4 assistant reads the main model's SJ-KVaRN cache in place (SJMTP), so under -sm tensor its
    // attention must be laid out like the main model's: replicated when the main attention is replicated, split by the
    // same KV heads when it is head-split. Before this its Q was split by heads over a replicated cache, so each card
    // paired its Q heads with the wrong KV heads (draft acceptance 0.000 on 2x RTX 3090, Gemma 4 31B, 12-10).
    if (has_draft && model_tgt != nullptr && llama_model_sj_kvarn_planned(model_tgt) &&
            common_arch_of_model(params.model.path) == "gemma4-assistant") {
        mparams.sj_kvarn        = true;
        mparams.sjkv_heads_veto = !llama_model_sjkv_heads_split(model_tgt);
        LOG_INF("%s: Gemma 4 drafter attention follows the main model's SJ-KVaRN layout (%s)\n", __func__,
                llama_model_sjkv_heads_split(model_tgt) ? "head-split" : "replicated");
    } else if (has_draft) {
        // External -md drafters (non-Gemma4-assistant) do not share the target's head-split SJ-KVaRN cache
        // (their own draft cache runs replicated), so keep their attention weights replicated under default-ON and =1.
        mparams.sjkv_heads_veto = true;
    }
    auto cparams = common_context_params_to_llama(params);
    if (params.speculative.draft.compact_moe) {
        cparams.compact_draft_moe_cache_bytes = (size_t) params.speculative.draft.compact_moe_cache_mib << 20;
        cparams.compact_draft_moe_mtp_only    = !has_draft;
    }
    if (params.speculative.draft.dflash2_tune && std::getenv("LLAMA_DSPINE_PIPE") == nullptr) {
        cparams.dspine_pipe_mode = 1;
    }

    const bool spec_dspark = has_draft && std::find(params.speculative.types.begin(),
                                                    params.speculative.types.end(),
                                                    COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK) != params.speculative.types.end();
    if (spec_mtp) {
        cparams.ctx_type = LLAMA_CONTEXT_TYPE_MTP;
        if (!has_draft) {
            common_speculative_mtp_cparams(params, cparams);
            if (cparams.draft_attn_window > 0) {
                char arch_buf[32] = {};
                const bool is_nemochonk = model_tgt != nullptr &&
                        llama_model_meta_val_str(model_tgt, "general.architecture", arch_buf, sizeof(arch_buf)) >= 0 &&
                        llama_arch_graph_family(arch_buf) == "nemochonk";
                if (is_nemochonk) {
                    const bool had_sj = cparams.sj_kvarn_bits_k > 0 || cparams.sj_kvarn_bits_v > 0;
                    if (had_sj) {
                        // llama_model::create_memory() requires a plain (non-SJ-KVaRN) KV ring for draft_attn_window > 0.
                        cparams.sj_kvarn_bits_k      = 0;
                        cparams.sj_kvarn_bits_v      = 0;
                        cparams.sj_kvarn_tail_max    = 0;
                        cparams.sj_kvarn_flush_chunk = 0;
                    }
                    if (params.speculative.draft.cache_type_k == GGML_TYPE_COUNT &&
                            (had_sj || params.speculative.draft.cache_type_sj_kvarn_default ||
                             cparams.type_k == GGML_TYPE_F16 || cparams.type_k == GGML_TYPE_BF16)) {
                        cparams.type_k = GGML_TYPE_Q8_0;
                    }
                    if (params.speculative.draft.cache_type_v == GGML_TYPE_COUNT &&
                            (had_sj || params.speculative.draft.cache_type_sj_kvarn_default ||
                             cparams.type_v == GGML_TYPE_F16 || cparams.type_v == GGML_TYPE_BF16)) {
                        cparams.type_v = GGML_TYPE_Q8_0;
                    }
                }
                LOG_INF("%s: MTP draft attention window = %d, sink = %d\n",
                        __func__, cparams.draft_attn_window, cparams.draft_attn_sink);
            }
        } else if (params.speculative.draft.file_mtp_window > 0) {
            // fork (DRAFTCAP): an MTP head shipped as a draft file gets the default 262144 cap when the slot ctx is above it
            common_speculative_mtp_file_cparams(params, cparams);
            LOG_INF("%s: MTP draft file attention window = %d (default cap), sink = %d\n",
                    __func__, cparams.draft_attn_window, cparams.draft_attn_sink);
        }
    }
    if (spec_mtp) {
        if (!params.speculative.draft.vocab_map.empty() && params.speculative.draft.vocab_map != "none") {
            cparams.draft_vocab_map = params.speculative.draft.vocab_map.c_str();
            cparams.draft_vocab_hot = params.speculative.draft.vocab_hot;
            LOG_INF("%s: MTP draft context uses the draft-only vocabulary shortlist '%s'\n", __func__, cparams.draft_vocab_map);
            if (cparams.draft_vocab_hot > 0) {
                LOG_INF("%s: the last %d entries of the shortlist are adaptive hot slots\n", __func__, cparams.draft_vocab_hot);
            }
        }
    } else if (spec_dspark) {
        // an explicit shortlist file is forwarded as it is. [VOCABDEF] With LLAMA_DSPARK_VOCAB_AUTO on, the default
        // "auto" (no map / hot override) resolves to the ordered Inkling 2 list compiled into the binary (32,768 ids,
        // the last 4,096 hot), matched on the target's tokenizer; a target with no such list drafts over the full head.
        // Other 'auto:N' values are not forwarded, so init_draft_vocab never logs a shortlist that does not exist.
        const std::string & vmap = params.speculative.draft.vocab_map;
        const bool is_auto = vmap == "auto" || vmap.rfind("auto:", 0) == 0;
        const bool explicit_ink32k = vmap == "auto:ink32k";
        // an operator's LLAMA_DSPARK_VOCAB_MAP file (read by the context when no map is passed) keeps its precedence
        const char * env_map = getenv("LLAMA_DSPARK_VOCAB_MAP");
        const bool has_env_map = env_map != nullptr && env_map[0] != '\0';
        const bool ink_auto = common_speculative_dspark_vocab_auto() && !has_env_map &&
                !(params.speculative.user_set & (COMMON_PARAMS_SPECULATIVE_USER_DRAFT_VOCAB_MAP | COMMON_PARAMS_SPECULATIVE_USER_DRAFT_VOCAB_HOT)) &&
                vmap == "auto" && params.speculative.draft.vocab_hot == 0;
        if (ink_auto) {
            cparams.draft_vocab_map = "auto:ink32k";
            cparams.draft_vocab_hot = 0; // the built-in list brings its own hot tail
            LOG_INF("%s: DSpark draft context: draft vocabulary shortlist 'auto:ink32k' (LLAMA_DSPARK_VOCAB_AUTO=0 turns it off)\n", __func__);
        } else if (vmap == "none") {
            // pass "none" through so llama_context does not fall back to LLAMA_DSPARK_VOCAB_MAP
            cparams.draft_vocab_map = "none";
        } else if (!vmap.empty() && (!is_auto || explicit_ink32k)) {
            cparams.draft_vocab_map = vmap.c_str();
            cparams.draft_vocab_hot = params.speculative.draft.vocab_hot;
            LOG_INF("%s: DSpark draft context uses the draft-only vocabulary shortlist '%s'\n", __func__, cparams.draft_vocab_map);
            if (cparams.draft_vocab_hot > 0) {
                LOG_INF("%s: the last %d entries of the shortlist are adaptive hot slots\n", __func__, cparams.draft_vocab_hot);
            }
        } else if (has_env_map) {
            cparams.draft_vocab_hot = params.speculative.draft.vocab_hot;
        }
    } else if (has_draft && (params.speculative.draft.dflash || std::find(params.speculative.types.begin(), params.speculative.types.end(),
                    COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH) != params.speculative.types.end()) &&
            !params.speculative.draft.vocab_map.empty() &&
            params.speculative.draft.vocab_map != "none") {
        // [DSPINE2] the DSpine lattice drafter scores the same shortlist mechanism as MTP (the context ignores it
        // for other DFlash drafters); "auto" resolves like an MTP draft SJ-KVaRN context: the ordered 24K list
        // with its 2K hot tail
        const std::string & vm = params.speculative.draft.vocab_map;
        cparams.draft_vocab_map = vm == "auto" && params.speculative.draft.vocab_hot == 0 ? "auto:rm24h" : vm.c_str();
        cparams.draft_vocab_hot = params.speculative.draft.vocab_hot;
        LOG_INF("%s: DFlash draft context: draft vocabulary shortlist '%s' (DSpine / DFlash2)\n", __func__, cparams.draft_vocab_map);
    }

    if (spec_dspark && !spec_mtp) {
        // fork (DSPARKWIN): --spec-dspark-window turns the drafter's full-attention KV into a ring (llama-model.cpp)
        common_speculative_dspark_cparams(params, cparams);
        if (cparams.draft_attn_window > 0) {
            LOG_INF("%s: DSpark draft attention window = %d, sink = %d\n",
                    __func__, cparams.draft_attn_window, cparams.draft_attn_sink);
        }
    }

    // the draft context holds as many tokens per sequence as the target context
    cparams.n_ctx = llama_n_ctx(ctx_tgt);

    // SJ-KVaRN trunk with --kv-unified and several slots: every target sequence may address the whole context
    // (one shared record pool of n_ctx - sink - tail tokens, plus a per-sequence sink and ring), so the slots
    // together can hold up to n_ctx + n_seq*(sink + ring) tokens. A plain unified draft cache of n_ctx cells would
    // run out first (decode: failed to find a memory slot); it gets that many cells instead, still unified
    // (one n_ctx stream per sequence would cost n_seq*n_ctx cells and a matching compute buffer).
    if (cparams.kv_unified && cparams.n_seq_max > 1 && cparams.sj_kvarn_bits_k == 0 &&
        llama_sj_kvarn_sealed_end(ctx_tgt) >= 0 && llama_n_ctx_seq(ctx_tgt) == llama_n_ctx(ctx_tgt)) {
        const uint32_t unsealed = (uint32_t) std::max(0, llama_sj_kvarn_seq_unsealed_max(ctx_tgt));
        const uint32_t n_ctx_draft = GGML_PAD(llama_n_ctx(ctx_tgt) + cparams.n_seq_max*unsealed, 256);
        LOG_INF("%s: SJ-KVaRN shared pool: unified draft KV cache of %u cells (n_ctx %u + %u slots x %u sink + ring rows)\n",
                __func__, n_ctx_draft, llama_n_ctx(ctx_tgt), cparams.n_seq_max, unsealed);
        cparams.n_ctx = n_ctx_draft;
    }

    // params comes from common_base_params_to_speculative: cache_type_k/v hold the resolved types,
    // speculative.draft.cache_type_k/v are GGML_TYPE_COUNT when the flag was not given
    const bool k_by_default = params.speculative.draft.cache_type_k == GGML_TYPE_COUNT ? params.speculative.draft.cache_type_sj_kvarn_default : params.speculative.draft.cache_type_k_row;
    // a TurboQuant type that nobody asked for does not hold the keys of a drafter whose layers add a bias to them
    const auto k_bias_type = [&](const llama_model * m) {
        if (k_by_default && (cparams.type_k == GGML_TYPE_TQ5_0 || cparams.type_k == GGML_TYPE_TQ6_0) && llama_model_attn_k_bias(m) && !ggml_defaults_legacy()) {
            LOG_INF("%s: draft KV cache: K = q8_0 instead of %s, the drafter has a bias on K\n", __func__, ggml_type_name(cparams.type_k));
            cparams.type_k = GGML_TYPE_Q8_0;
        }
    };
    const char * unset_src = params.speculative.draft.cache_type_sj_kvarn_default ? "SJ-KVaRN trunk default" : nullptr;
    LOG_INF("%s: draft KV cache: K = %s (%s), V = %s (%s)\n", __func__,
            ggml_type_name(cparams.type_k), params.speculative.draft.cache_type_k == GGML_TYPE_COUNT ? (unset_src ? unset_src : "inherited from -ctk") : "explicit -ctkd",
            ggml_type_name(cparams.type_v), params.speculative.draft.cache_type_v == GGML_TYPE_COUNT ? (unset_src ? unset_src : "inherited from -ctv") : "explicit -ctvd");

    // note: for small models maybe we can set this to the maximum possible draft from all speculative types
    //       the extra memory for small models is likely negligible?
    cparams.n_rs_seq  = 0;
    cparams.ctx_other = ctx_tgt;
    // DRAFTLSA: LSA (LLAMA_LSA_*) is set up for the target's cache; a separate drafter (DFlash, DSpark, EAGLE3, -md) never
    // runs it, and its plain cache is not refused for target-only options such as LLAMA_LSA_RESIDENT
    cparams.no_lsa    = !spec_mtp;
    if (!spec_mtp) {
        cparams.kv_tier_mode = 2; // off: separate drafters keep their own small KV cache untouched
    }

    std::string model_path;
    if (has_draft) {
        model_path = params.speculative.draft.mparams.path;
        LOG_INF("%s: loading draft model '%s'\n", __func__, model_path.c_str());

        // [LAYERDRAFT] an MTP drafter reads the target's KV of its last layers (ctx_other) and borrows its head. Under
        // -sm layer it inherited the target's devices and was split across the cards, so every draft step copied the
        // shared KV across PCIe (Gemma 4 31B, 2x3090, 32K: draft 49 ms/round vs 4.8 pinned). When the target spans more
        // than one device, put all of the drafter on the device of the target's last layer (common_fit_params books it
        // there too, see common_speculative_mtp_pin_fit). LLAMA_MTP_DRAFT_PIN=0 restores the old placement.
        if (common_speculative_mtp_pin_wanted(params) && model_tgt != nullptr && llama_model_n_devices(model_tgt) > 1) {
            const int32_t n_layer_tgt = llama_model_n_layer(model_tgt);
            ggml_backend_dev_t dev_last = llama_model_dev_layer(model_tgt, n_layer_tgt - 1);
            const bool gpu = dev_last != nullptr && (ggml_backend_dev_type(dev_last) == GGML_BACKEND_DEVICE_TYPE_GPU ||
                                                     ggml_backend_dev_type(dev_last) == GGML_BACKEND_DEVICE_TYPE_IGPU);
            bool spans = false;
            for (int32_t il = 0; il < n_layer_tgt && !spans; il++) {
                spans = llama_model_dev_layer(model_tgt, il) != dev_last;
            }
            if (gpu && spans) {
                pimpl->pin_devs = { dev_last, nullptr };
                pimpl->pin_split.assign(llama_max_devices(), 0.0f); // the target's -ts / fit split does not apply to one device
                mparams.devices      = pimpl->pin_devs.data();
                mparams.tensor_split = pimpl->pin_split.data();
                mparams.split_mode   = LLAMA_SPLIT_MODE_LAYER;
                mparams.main_gpu     = 0;
                LOG_INF("%s: MTP drafter placed on %s with the target's last layer (LLAMA_MTP_DRAFT_PIN=0 turns this off)\n",
                        __func__, ggml_backend_dev_name(dev_last));
                if (n_layer_tgt >= 2 && llama_model_dev_layer(model_tgt, n_layer_tgt - 2) != dev_last) {
                    LOG_WRN("%s: the target's last two layers are on different devices; the drafter still reads some shared KV "
                            "across devices\n", __func__);
                }
            }
        }
        if (spec_mtp) {
            const char * borrow = getenv("LLAMA_MTP_BORROW_WEIGHTS");
            if (!borrow || strcmp(borrow, "0") != 0) { mparams.tensor_borrow_from = model_tgt; }
        }
        llama_model * model_dft = common_model_load(params.speculative.draft.mparams.get_paths(), mparams);
        if (model_dft == NULL) {
            LOG_ERR("%s: failed to load draft model, '%s'\n", __func__, model_path.c_str());
            return;
        }

        pimpl->model.reset(model_dft);

        // Inkling2 DSpark and full-block DFlash2 decode a full block per sequence, whatever the draft depth
        char rank_meta[32] = {};
        const bool is_dspark_rnn  = llama_model_meta_val_str(model_dft, "dflash.dspark.markov_rank", rank_meta, sizeof(rank_meta)) >= 0;
        const bool is_dflash2_sel = llama_model_dflash_selector_top_k(model_dft) > 0;
        if (is_dspark_rnn || is_dflash2_sel) {
            char block_meta[32] = {};
            llama_model_meta_val_str(model_dft, "dflash.block_size", block_meta, sizeof(block_meta));
            const uint32_t block = (uint32_t) std::max(1, std::atoi(block_meta));
            const uint32_t n_par = std::max(1, params.n_parallel);
            cparams.n_outputs_max_per_seq = cparams.n_outputs_max_per_seq ? std::max(cparams.n_outputs_max_per_seq, block) : 0;
            cparams.n_outputs_max = cparams.n_outputs_max ? std::max(cparams.n_outputs_max, block * n_par) : 0;
            cparams.n_batch  = std::max(cparams.n_batch, block * n_par);
            cparams.n_ubatch = std::max(cparams.n_ubatch, block);
        }

        k_bias_type(model_dft);
        llama_context * ctx_dft = llama_init_from_model(model_dft, cparams);
        if (ctx_dft == nullptr) {
            LOG_ERR("%s: failed to create MTP context\n", __func__);
            return;
        }

        pimpl->context.reset(ctx_dft);
    } else if (spec_mtp) {
        model_path = params.model.path;

        LOG_INF("%s: creating MTP draft context against the target model '%s'\n", __func__, model_path.c_str());

        k_bias_type(model_tgt);
        llama_context * ctx_dft = llama_init_from_model(model_tgt, cparams);
        if (ctx_dft == nullptr) {
            LOG_ERR("%s: failed to create MTP context\n", __func__);
            return;
        }

        pimpl->context.reset(ctx_dft);
    }
}

common_speculative_init_result::~common_speculative_init_result() = default;

llama_model * common_speculative_init_result::model() {
    return pimpl->model.get();
}

llama_context * common_speculative_init_result::context() {
    return pimpl->context.get();
}

// [VOCABDEF] LLAMA_DSPARK_VOCAB_AUTO: 1 = a DSpark drafter resolves "auto" to the built-in Inkling 2 shortlist,
// 0 = no shortlist unless a map file is named. Unset = off until the speed and identity gates pass.
bool common_speculative_dspark_vocab_auto() {
    static const bool on = [] {
        const char * e = getenv("LLAMA_DSPARK_VOCAB_AUTO");
        return e != nullptr && e[0] != '\0' ? atoi(e) != 0 : false;
    }();
    return on;
}

void common_speculative_observe(common_speculative_init_result * spec, const llama_tokens & toks) {
    if (spec == nullptr || toks.empty()) {
        return;
    }
    llama_context * ctx = spec->context();
    if (ctx != nullptr) {
        llama_draft_vocab_observe(ctx, toks.data(), toks.size());
    }
}

int32_t common_speculative_refresh(common_speculative_init_result * spec) {
    if (spec == nullptr) {
        return 0;
    }
    llama_context * ctx = spec->context();
    return ctx == nullptr ? 0 : llama_draft_vocab_refresh(ctx);
}

int32_t common_speculative_vocab_reset(common_speculative_init_result * spec) {
    if (spec == nullptr) {
        return 0;
    }
    llama_context * ctx = spec->context();
    return ctx == nullptr ? 0 : llama_draft_vocab_reset(ctx);
}

common_speculative_init_result_ptr common_speculative_init_from_params(common_params & params, llama_model * model_tgt, llama_context * ctx_tgt) {
    return std::make_unique<common_speculative_init_result>(params, model_tgt, ctx_tgt);
}

common_speculative_output_limits common_speculative_get_output_limits(
        int32_t n_batch, int32_t n_parallel, int32_t n_draft) {
    const int64_t per_seq = 1 + (int64_t) std::max(0, n_draft);
    const int64_t total   = (int64_t) n_parallel * per_seq;

    return {
        /* .total   = */ (int32_t) std::min<int64_t>(n_batch, total),
        /* .per_seq = */ (int32_t) std::min<int64_t>(n_batch, per_seq),
    };
}

// initialization of the speculative decoding system
//
common_speculative * common_speculative_init(common_params_speculative & params, uint32_t n_seq) {
    // Compute the implementations to use based on the config and their order of preference
    std::vector<common_speculative_config> configs = {}; // list of speculative configs to try
    {
        uint32_t enabled_configs = common_get_enabled_speculative_configs(params.types);

        bool has_draft_simple = (enabled_configs & (1u << COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE));
        bool has_draft_eagle3 = (enabled_configs & (1u << COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3)) && params.draft.ctx_dft != nullptr;
        bool has_draft_mtp    = (enabled_configs & (1u << COMMON_SPECULATIVE_TYPE_DRAFT_MTP))    && params.draft.ctx_dft != nullptr;
        bool has_draft_mtp_adaptive = (enabled_configs & (1u << COMMON_SPECULATIVE_TYPE_DRAFT_MTP_ADAPTIVE)) && params.draft.ctx_dft != nullptr;
        bool has_draft_dflash = (enabled_configs & (1u << COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH)) && params.draft.ctx_dft != nullptr;
        bool has_draft_dspark = (enabled_configs & (1u << COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK)) && params.draft.ctx_dft != nullptr;

        // If --dflash or --eagle3 flags are set, enable the corresponding type
        if (!has_draft_dflash && params.draft.dflash && params.draft.ctx_dft != nullptr) {
            has_draft_dflash = true;
        }
        if (!has_draft_eagle3 && params.draft.eagle3 && params.draft.ctx_dft != nullptr) {
            has_draft_eagle3 = true;
        }


        bool has_ngram_cache   = (enabled_configs & (1u << COMMON_SPECULATIVE_TYPE_NGRAM_CACHE));
        bool has_ngram_simple  = (enabled_configs & (1u << COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE));
        bool has_ngram_map_k   = (enabled_configs & (1u << COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K));
        bool has_ngram_map_k4v = (enabled_configs & (1u << COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V));
        bool has_ngram_mod     = (enabled_configs & (1u << COMMON_SPECULATIVE_TYPE_NGRAM_MOD));

        // when adding a new type - update here the logic above
        static_assert(COMMON_SPECULATIVE_TYPE_COUNT == 14);

        // this list here defines the priority of the speculators
        // the one with highest priority are listed first
        if (has_ngram_simple) {
            // This implementation can guess a lot of tokens without any draft model.
            configs.push_back(common_speculative_config(COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE, params));
        }
        if (has_ngram_map_k) {
            configs.push_back(common_speculative_config(COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K, params));
        }
        if (has_ngram_map_k4v) {
            // This implementation can guess tokens with high acceptance rate but is more expensive.
            configs.push_back(common_speculative_config(COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V, params));
        }
        if (has_ngram_mod) {
            configs.push_back(common_speculative_config(COMMON_SPECULATIVE_TYPE_NGRAM_MOD, params));
        }
        if (has_ngram_cache) {
            configs.push_back(common_speculative_config(COMMON_SPECULATIVE_TYPE_NGRAM_CACHE, params));
        }
        if (has_draft_simple) {
            configs.push_back(common_speculative_config(COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE, params));
        }
        if (has_draft_eagle3) {
            configs.push_back(common_speculative_config(COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3, params));
        }
        if (has_draft_mtp) {
            configs.push_back(common_speculative_config(COMMON_SPECULATIVE_TYPE_DRAFT_MTP, params));
        }
        if (has_draft_mtp_adaptive) {
            configs.push_back(common_speculative_config(COMMON_SPECULATIVE_TYPE_DRAFT_MTP_ADAPTIVE, params));
        }
        if (has_draft_dflash) {
            configs.push_back(common_speculative_config(COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH, params));
        }
        if (has_draft_dspark) {
            configs.push_back(common_speculative_config(COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK, params));
        }
        if (enabled_configs & (1u << COMMON_SPECULATIVE_TYPE_DRAFT_SELFDRAFT)) {
            configs.push_back(common_speculative_config(COMMON_SPECULATIVE_TYPE_DRAFT_SELFDRAFT, params));
        }
        if (params.grammar_forced && !has_draft_simple && !has_draft_eagle3 && !has_draft_mtp && !has_draft_mtp_adaptive &&
                !has_draft_dflash && !has_draft_dspark && !(enabled_configs & (1u << COMMON_SPECULATIVE_TYPE_DRAFT_SELFDRAFT))) {
            configs.push_back(common_speculative_config(COMMON_SPECULATIVE_TYPE_GRAMMAR, params));
        }
    }

    std::vector<std::unique_ptr<common_speculative_impl>> impls = {};

    for (const common_speculative_config & config : configs) {
        switch (config.type) {
            case COMMON_SPECULATIVE_TYPE_NONE:
                break;
            case COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE: {
                impls.push_back(std::make_unique<common_speculative_impl_draft_simple>(config.params, n_seq));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3: {
                impls.push_back(std::make_unique<common_speculative_impl_draft_eagle3>(config.params, n_seq));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_DRAFT_MTP: {
                impls.push_back(std::make_unique<common_speculative_impl_draft_mtp>(config.params, n_seq, /*adaptive=*/ false));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_DRAFT_MTP_ADAPTIVE: {
                impls.push_back(std::make_unique<common_speculative_impl_draft_mtp>(config.params, n_seq, /*adaptive=*/ true));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH: {
                impls.push_back(std::make_unique<common_speculative_impl_draft_dflash>(config.params, n_seq));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK: {
                impls.push_back(std::make_unique<common_speculative_impl_draft_dflash>(
                        config.params, n_seq, COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_DRAFT_SELFDRAFT: {
                impls.push_back(std::make_unique<common_speculative_impl_draft_selfdraft>(config.params, n_seq));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE: {
                common_ngram_map ngram_map = get_common_ngram_map(config.type, config.params.ngram_simple);

                uint16_t ngram_size_key   = ngram_map.size_key;
                uint16_t mgram_size_value = ngram_map.size_value;

                auto config_simple = common_ngram_simple_config {
                    /* .size_ngram = */ ngram_size_key,
                    /* .size_mgram = */ mgram_size_value
                };
                auto state = std::make_unique<common_speculative_impl_ngram_simple>(
                    /* .params = */ config.params,
                    /* .n_seq  = */ n_seq,
                    /* .state  = */ config_simple
                );
                impls.push_back(std::move(state));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K: {
                impls.push_back(
                        std::make_unique<common_speculative_impl_ngram_map_k>(
                            get_common_ngram_map(config.type, config.params.ngram_map_k), n_seq));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V: {
                impls.push_back(
                        std::make_unique<common_speculative_impl_ngram_map_k>(
                            get_common_ngram_map(config.type, config.params.ngram_map_k4v), n_seq));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_NGRAM_MOD: {
                impls.push_back(
                        std::make_unique<common_speculative_impl_ngram_mod>(config.params, n_seq));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_NGRAM_CACHE: {
                const uint16_t n_draft = common_speculative_impl_ngram_cache::n_draft_for(config.params.ngram_cache);

                impls.push_back(std::make_unique<common_speculative_impl_ngram_cache>(config.params, n_seq, n_draft));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_GRAMMAR: {
                impls.push_back(std::make_unique<common_speculative_impl_grammar>(config.params, n_seq));
                break;
            }
            default:
                break;
        }
    }

    if (impls.empty()) {
        SPC_TRC("%s", "no implementations specified for speculative decoding\n");
        return nullptr;
    }

    common_speculative_ptr result(new common_speculative {
        /* .dparams     = */ common_speculative_draft_params_vec(n_seq),
        /* .impls       = */ std::move(impls),
        /* .impl_last   = */ std::vector<common_speculative_impl *>(n_seq, nullptr),
        /* .synth_probs = */ {},
        /* .copy        = */ {},
        /* .copy_state  = */ {},
        /* .first_impl  = */ nullptr,
    });

    result->occ = common_spec_occdraft_params::from_env();
    (void) common_spec_dgate_cfg();
    result->dgate_log.init(n_seq, spec_confcal(), spec_gate_is_top1());
    if (result->occ.on) {
        LOG_INF("%s: occupancy draft counts (LLAMA_SPEC_OCCDRAFT): on, theta = %.3f, floor = %.3f, min = %d, min busy = %d, %s lengths\n",
                __func__, result->occ.theta, result->occ.floor_p, result->occ.min_keep, result->occ.min_busy,
                result->occ.ragged ? "ragged" : "equal");
    }

    if (params.copy_tail > 0 || params.copy_first > 0 || params.copy_json_enabled()) {
        result->copy = common_speculative_copy_params::from_env(std::max(0, params.copy_tail));
        if (params.copy_first > 0 || params.copy_json_enabled()) {
            for (auto & impl : result->impls) {
                if (common_speculative_copy_first_ok(impl->type, params.copy_snap)) {
                    result->first_impl = impl.get();
                    break;
                }
            }
            const int32_t first_min_ov = (params.draft.dflash2_tune && !common_arch_defaults_env_is_user("LLAMA_SPEC_COPY_FIRST_MIN")) ? 16 : 0;
            const int32_t first_start_ov = (params.draft.dflash2_tune && !common_arch_defaults_env_is_user("LLAMA_SPEC_COPY_FIRST_START")) ? 4 : 0;
            const int32_t first_hot_min  = (params.draft.dflash2_tune && !common_arch_defaults_env_is_user("LLAMA_SPEC_COPY_FIRST_MIN")) ? 8 : 0;
            result->copy.set_first(result->first_impl != nullptr && params.copy_first > 0 ? params.copy_first : 0,
                    first_min_ov, first_start_ov, first_hot_min);
        }
        result->copy_state.assign(n_seq, common_speculative_copy_state());
        result->last_copy.assign(n_seq, 0);
        for (auto & cs : result->copy_state) {
            cs.reset();
            cs.cool_base       = result->copy.cool;
            cs.first_max       = result->copy.first;
            cs.first_start     = std::min(result->copy.first_start, std::max(1, result->copy.first));
            cs.first_cool_base = result->copy.first_cool;
        }
        const llama_context * json_ctx   = params.draft.ctx_tgt ? params.draft.ctx_tgt : params.draft.ctx_dft;
        const llama_vocab   * json_vocab = json_ctx ? llama_model_get_vocab(llama_get_model(json_ctx)) : nullptr;
        const auto            json_cfg   = common_speculative_copy_json_params::from_env(params.copy_json,
                params.draft.dflash2_tune ? 16 : common_speculative_copy_json_params::MIN_DEF);
        if (result->first_impl != nullptr && json_cfg.enabled && json_vocab != nullptr) {
            result->copy_json       = json_cfg;
            result->copy_json_vocab = json_vocab;
            result->copy_json_state.assign(n_seq, common_speculative_copy_json_state());
            for (auto & js : result->copy_json_state) {
                js.start     = json_cfg.start;
                js.cool_base = json_cfg.cool_base;
                js.reset();
            }
            LOG_INF("%s: copy-json: min_bytes = %d, start = %d, cool = %d, source = %s (drafter %s)\n", __func__,
                    json_cfg.min_bytes, json_cfg.start, json_cfg.cool_base,
                    json_cfg.src_all ? "all" : "prompt",
                    common_speculative_type_to_str(result->first_impl->type).c_str());
        }
        if (result->copy.tail > 0) {
            LOG_INF("%s: copy mode: tail = %d, long = %d, short = %d, agree = %d, cool = %d, n_rs_seq = %u\n", __func__,
                    result->copy.tail, result->copy.long_min, result->copy.short_min, result->copy.agree, result->copy.cool,
                    params.need_n_rs_seq());
        }
        if (result->first_impl != nullptr) {
            result->rtb_fl = rtb::copy_flags::from_env();
            result->lookconf = common_spec_lookconf_params::from_env();
            if (result->lookconf.on) {
                if (result->rtb_fl.any()) {
                    LOG_WRN("%s: lookup confidence decides copy-first rounds: LLAMA_RTB_COPYCTL / _COPYCURSOR / _EDITCOPY ignored\n", __func__);
                    result->rtb_fl = rtb::copy_flags();
                }
                result->lookconf_seq.assign(n_seq, common_spec_lookconf_seq());
                for (auto & ls : result->lookconf_seq) {
                    ls.reset_request();
                }
                const auto & lc = result->lookconf;
                LOG_INF("%s: lookup confidence (LLAMA_SPEC_LOOKCONF): ENGAGED, branch = %d, theta = %.3f, floor = %.2f, decay = %.3f, "
                        "prior = %.2f/%.2f/%.2f x %.1f, bonus = %.2f, margin = %.2f, row_k = %.2f, branch max = %d, source = %s\n",
                        __func__, lc.branch, lc.theta, lc.floor_p, lc.decay, lc.prior[0], lc.prior[1], lc.prior[2], lc.prior_n,
                        lc.bonus, lc.margin, lc.row_k, lc.branch_max, lc.src_all ? "all" : "prompt");
            }
            if (!result->rtb_fl.cursor) {
                result->rtb_fl.cursor_src_all = result->copy.first_src_all;
            }
            if (result->rtb_fl.any()) {
                result->rtb_seq.assign(n_seq, rtb::copy_seq());
                for (auto & rs : result->rtb_seq) {
                    rs.reset_request();
                    rs.ctl.margin = rtb::env_num("LLAMA_RTB_COPYCTL_MARGIN", rs.ctl.margin, 0.5, 4.0);
                    rs.ctl.row_k  = rtb::env_num("LLAMA_RTB_COPYCTL_ROWK", rs.ctl.row_k, 0.0, 1.0);
                    // cold-start fix (LLAMA_RTB_COPYCTL_PROBE, default off): warm timing + budgeted re-probe
                    rs.ctl.probe_on     = result->rtb_fl.ctl && rtb::env_on("LLAMA_RTB_COPYCTL_PROBE");
                    rs.ctl.probe_budget = rtb::env_num("LLAMA_RTB_COPYCTL_PROBE_BUDGET", rs.ctl.probe_budget, 0.0, 0.5);
                }
                if (result->rtb_seq[0].ctl.probe_on) {
                    LOG_INF("%s: copy-first controller: probe = on (budget %.3f of drafter time, warm timing over %d passes)\n",
                            __func__, result->rtb_seq[0].ctl.probe_budget, rtb::copy_ctl::WARM_N);
                }
                LOG_INF("%s: copy-first controller: ctl = %d, cursor = %d, edit = %d, source = %s, margin = %.2f, row_k = %.3f\n",
                        __func__, result->rtb_fl.ctl, result->rtb_fl.cursor, result->rtb_fl.edit,
                        result->rtb_fl.cursor_src_all ? "all" : "prompt", result->rtb_seq[0].ctl.margin, result->rtb_seq[0].ctl.row_k);
            }
        }
        LOG_INF("%s: copy-first: max span = %d, min match = %d, start = %d, cool = %d, source = %s (drafter %s)\n", __func__,
                result->copy.first, result->copy.first_min, result->copy.first_start, result->copy.first_cool,
                result->copy.first_src_all ? "all" : "prompt",
                result->first_impl ? common_speculative_type_to_str(result->first_impl->type).c_str() : "none: off");
        if (params.copy_snap) {
            LOG_INF("%s: copy-first snapshot form: %s (n_rs_seq = %u, one pre-span snapshot, no per-token snapshots)\n", __func__,
                    result->first_impl != nullptr ? "ENGAGED" : "not engaged (no drafter a span can stand in for)",
                    params.need_n_rs_seq());
            if (result->first_impl != nullptr && common_params_speculative::copy_first_decouple_cap() > 0 &&
                    params.copy_first > params.draft.n_max) {
                LOG_INF("%s: [COPY-FIRST-DECOUPLE] ENGAGED (LLAMA_SPEC_COPY_FIRST_DECOUPLE): copy_first = %d, mtp n_max = %d, n_rs_seq = %u\n",
                        __func__, params.copy_first, params.draft.n_max, params.need_n_rs_seq());
            }
        }
    }

    if (!params.has_synth()) {
        common_speculative_impl * candidate = nullptr;
        for (auto & impl : result->impls) {
            if (common_speculative_hybrid_ngram_ok(impl->type)) {
                candidate = impl.get();
                break;
            }
        }
        const bool default_on = candidate != nullptr && common_speculative_hybrid_ngram_default_on(candidate->type);
        if (common_spec_hybrid_ngram_params::resolve_enabled(params.hybrid_ngram, default_on)) {
            result->hybrid_ngram_impl = candidate;
            if (result->hybrid_ngram_impl != nullptr) {
                const bool deep_cold_16 = common_speculative_hybrid_ngram_deep_cold_16(result->hybrid_ngram_impl->type);
                const auto hcfg = common_spec_hybrid_ngram_params::from_env(params.hybrid_ngram, default_on, deep_cold_16);
                result->hybrid_ngram = hcfg;
                result->hybrid_ngram_state.assign(n_seq, common_spec_hybrid_ngram_state());
                for (auto & hs : result->hybrid_ngram_state) {
                    hs.reset();
                }
                if (result->last_copy.size() < n_seq) {
                    result->last_copy.assign(n_seq, 0);
                }
                LOG_INF("%s: hybrid 4-gram relay (--spec-hybrid-ngram): ENGAGED (drafter %s, cold_min=%d, deep_cold_min=%d@>=%d, hot_min=%d, "
                        "k_start=%d, k_step=%d, k_max=%d, rs_streak=%d, wide_min_toks=%d, wide_cool=%d, cool=%d, rs_wide=%s, slots=%u)\n",
                        __func__, common_speculative_type_to_str(result->hybrid_ngram_impl->type).c_str(),
                        hcfg.cold_min, hcfg.effective_cold_min(hcfg.deep_cold_ctx > 0 ? hcfg.deep_cold_ctx : 0), hcfg.deep_cold_ctx,
                        hcfg.hot_min, hcfg.k_start, hcfg.k_step, hcfg.k_max,
                        hcfg.rs_step_streak, hcfg.rs_wide_min_toks, hcfg.wide_cool_base, hcfg.cool_base,
                        hcfg.rs_wide ? "on" : "off", n_seq);
            } else {
                LOG_INF("%s: hybrid 4-gram relay (--spec-hybrid-ngram): not engaged (no compatible neural drafter)\n", __func__);
            }
        }
    }
    if (!params.has_synth() && result->hybrid_ngram_impl != nullptr && result->hybrid_ngram.enabled) {
        const bool is_mtp_impl =
            result->hybrid_ngram_impl->type == COMMON_SPECULATIVE_TYPE_DRAFT_MTP ||
            result->hybrid_ngram_impl->type == COMMON_SPECULATIVE_TYPE_DRAFT_MTP_ADAPTIVE;
        const auto ccfg = common_spec_chain_config::from_env(/*default_on=*/false);
        if (is_mtp_impl && ccfg.enabled) {
            result->chain_cfg   = ccfg;
            result->chain_impl  = result->hybrid_ngram_impl;
            result->chain_n_min = std::max<int32_t>(1, params.draft.n_min_adaptive);
            result->chain_state.assign(n_seq, common_spec_chain_controller());
            LOG_INF("%s: MTP-to-suffix-lookup chain (LLAMA_SPEC_MTP_LOOKUP_CHAIN): ENGAGED "
                    "(max_draft=%d [T=%d], pre_min=%d, full_min=%d, tail_min=%d, cost_ctrl=%s, slots=%u)\n",
                    __func__, ccfg.max_total_drafts, ccfg.max_total_drafts + 1,
                    ccfg.pre_min_match, ccfg.pre_full_match, ccfg.tail_min_match,
                    ccfg.cost_ctrl ? "on" : "off", n_seq);
        }
    }
    {
        const auto cx = common_spec_cinf_params::from_env();
        if (cx.on || cx.suffix) {
            if (result->hybrid_ngram_impl != nullptr && result->hybrid_ngram.enabled) {
                result->cinf = cx;
                LOG_INF("%s: copy relay: calibrated gate (LLAMA_SPEC_CINF) %s, suffix automaton (LLAMA_SPEC_SUFFIX) %s "
                        "(min=%d, rho=%.3f, rho_wide=%.3f@>%d rows, delta=%.3f, rs_pen=%.2f, margin=%.2f, max_tokens=%d)\n",
                        __func__, cx.on ? "on" : "off", cx.suffix ? "on" : "off", cx.min_len, cx.rho, cx.rho_wide,
                        cx.rows_fast, cx.delta, cx.rs_pen, cx.margin, cx.max_tokens);
            } else {
                LOG_WRN("%s: LLAMA_SPEC_CINF / LLAMA_SPEC_SUFFIX set but the hybrid copy relay is not engaged: ignored\n", __func__);
            }
        }
    }

    const int32_t n_max_configured = common_speculative_n_max(&params);
    const int32_t n_max_effective  = common_speculative_n_max(result.get());
    const auto rates = common_speculative_synth_rates_resolve(&params, n_max_effective);

    std::vector<std::string> rates_str;
    rates_str.reserve(rates.size());
    result->synth_probs.reserve(rates.size());
    double rate_prev = 1.0;
    double acceptance_length = 1.0;
    for (const double rate : rates) {
        result->synth_probs.push_back(rate_prev > 0.0 ? rate / rate_prev : 0.0);
        rates_str.push_back(string_format("%.6g", rate));
        rate_prev = rate;
        acceptance_length += rate;
    }
    if (!result->synth_probs.empty()) {
        SPC_WRN("%s", "synthetic speculative acceptance is enabled for benchmarking; generated output is not valid\n");
        if (n_max_effective != n_max_configured) {
            SPC_WRN("synthetic acceptance draft limit was reduced from %d to %d by the initialized speculative implementations\n",
                    n_max_configured, n_max_effective);
        }
        SPC_INF("synthetic acceptance: n_max = %zu, mean length = %.6f, rates = [%s]\n",
                rates.size(), acceptance_length, string_join(rates_str, ", ").c_str());
    }

    return result.release();
}

void common_speculative_free(common_speculative * spec) {
    if (spec == nullptr) {
        return;
    }

    spec->dgate_log.flush_all();
    delete spec;
}

void common_speculative_dgate_flush(common_speculative * spec, llama_seq_id seq_id) {
    if (spec == nullptr) {
        return;
    }

    spec->dgate_log.flush_seq(seq_id);
}

common_speculative_draft_params & common_speculative_get_draft_params(
        common_speculative * spec,
        llama_seq_id seq_id) {
    GGML_ASSERT(spec);
    GGML_ASSERT(seq_id < (llama_seq_id) spec->dparams.size());

    return spec->dparams[seq_id];
}

void common_speculative_set_prompt_len(common_speculative * spec, llama_seq_id seq_id, int32_t n_prompt) {
    if (spec == nullptr) {
        return;
    }
    for (auto & impl : spec->impls) {
        impl->set_prompt_len(seq_id, n_prompt);
    }
}

void common_speculative_begin(common_speculative * spec, llama_seq_id seq_id, const llama_tokens & prompt) {
    if (spec == nullptr) {
        return;
    }

    for (auto & impl : spec->impls) {
        common_time_meas tm(impl->t_begin_us, !impl->gen_perf);
        impl->begin(seq_id, prompt);
        impl->n_call_begin++;
    }

    if (seq_id >= 0 && seq_id < (llama_seq_id) spec->copy_state.size()) {
        spec->copy_state[seq_id].reset();
    }
    if (seq_id >= 0 && seq_id < (llama_seq_id) spec->copy_json_state.size()) {
        spec->copy_json_state[seq_id].reset();
    }
    if (seq_id >= 0 && seq_id < (llama_seq_id) spec->rtb_seq.size()) {
        spec->rtb_seq[seq_id].reset_request(); // the learned rates and costs stay
    }
    if (seq_id >= 0 && seq_id < (llama_seq_id) spec->lookconf_seq.size()) {
        spec->lookconf_seq[seq_id].reset_request(); // the learned rates stay
    }
    if (seq_id >= 0 && seq_id < (llama_seq_id) spec->hybrid_ngram_state.size()) {
        spec->hybrid_ngram_state[seq_id].reset();
    }
    if (seq_id >= 0 && seq_id < (llama_seq_id) spec->chain_state.size()) {
        spec->chain_state[seq_id].begin_request();
    }
    spec->dgate_log.flush_seq(seq_id);
}

// The drafter implementations read the incoming target batch through the flat llama_batch layout
// (token/pos/seq_id/logits arrays, one contiguous embd block). Upstream moved the server to
// common_batch (llama_batch_ext); this adapter renders a common_batch into that layout so the
// drafter code paths stay byte-for-byte the ones the v0.4/v0.5 gates measured.
namespace {
struct spec_batch_view {
    std::vector<llama_token>    token;
    std::vector<float>          embd;
    std::vector<llama_pos>      pos;
    std::vector<int32_t>        n_seq_id;
    std::vector<llama_seq_id>   seq_flat;
    std::vector<llama_seq_id *> seq_id;
    std::vector<int8_t>         logits;

    // copy_embd: copy the embedding rows; without it, embd of an embedding batch only marks it as one (it is not row data)
    llama_batch render(const common_batch & cb, bool copy_embd) {
        const int32_t n = cb.size();
        const bool has_tok  = cb.has_token();
        const bool has_embd = cb.has_embd();
        const bool copy     = has_embd && copy_embd;

        // an embedding batch of an M-RoPE model carries every position section, one after the other as llama_decode reads them; a token batch carries one position per token
        const int32_t n_pos = has_embd ? std::max<int32_t>(1, cb.n_pos) : 1;

        token.resize(has_tok ? n : 0);
        pos.resize((size_t) n * n_pos);
        n_seq_id.resize(n);
        logits.resize(n);
        seq_id.resize(n);

        size_t n_seq_total = 0;
        size_t n_embd = 0;
        for (int32_t i = 0; i < n; ++i) {
            n_seq_total += 1 + cb.tokens[i].seq_ids_extra.size();
            if (copy) {
                n_embd = std::max(n_embd, cb.tokens[i].embd.n_embd);
            }
        }
        seq_flat.resize(n_seq_total);
        embd.resize(copy ? (size_t) n * n_embd : (has_embd ? 1 : 0));

        size_t o = 0;
        for (int32_t i = 0; i < n; ++i) {
            const auto & t = cb.tokens[i];
            if (has_tok) {
                token[i] = t.id;
            }
            if (copy && t.embd.data != nullptr) {
                std::memcpy(embd.data() + (size_t) i * n_embd, t.embd.data, t.embd.n_embd * sizeof(float));
            }
            for (int32_t j = 0; j < n_pos; ++j) {
                pos[(size_t) j * n + i] = t.pos[j];
            }
            logits[i]   = t.output ? 1 : 0;
            n_seq_id[i] = 1 + (int32_t) t.seq_ids_extra.size();
            seq_id[i]   = seq_flat.data() + o;
            seq_flat[o++] = t.seq_id;
            for (const auto s : t.seq_ids_extra) {
                seq_flat[o++] = s;
            }
        }

        llama_batch b = {};
        b.n_tokens = n;
        b.token    = has_tok  ? token.data() : nullptr;
        b.embd     = has_embd ? embd.data()  : nullptr;
        b.pos      = pos.data();
        b.n_seq_id = n_seq_id.data();
        b.seq_id   = seq_id.data();
        b.logits   = logits.data();
        return b;
    }
};
}

bool common_speculative_process(common_speculative * spec, const common_batch & batch) {
    bool result = true;

    if (spec == nullptr || common_speculative_grammar_only(spec)) {
        return result;
    }

    static thread_local spec_batch_view view;
    bool copy_embd = false;
    for (const auto & impl : spec->impls) {
        copy_embd = copy_embd || impl->needs_embd_rows();
    }
    const llama_batch b = view.render(batch, copy_embd);

    // Rows of a muted sequence (a request with images on an M-RoPE target) never reach the drafter.
    // For MTP (supports_process_range), hidden tree columns (seq_id >= n_seq) are skipped the same way
    // so they never enter ctx_dft or defer while preserving exact output_offset for every active run.
    const bool skip_hidden_tree = common_speculative_supports_process_range(spec);
    const auto is_muted = [&](int32_t i) {
        const llama_seq_id s = b.seq_id[i][0];
        if (skip_hidden_tree && (s < 0 || s >= (llama_seq_id) spec->dparams.size())) {
            return true;
        }
        return s >= 0 && (size_t) s < spec->muted.size() && spec->muted[s] != 0;
    };
    int32_t n_muted = 0;
    for (int32_t i = 0; i < b.n_tokens && (!spec->muted.empty() || skip_hidden_tree); ++i) {
        n_muted += is_muted(i) ? 1 : 0;
    }

    if (n_muted == 0) {
        for (auto & impl : spec->impls) {
            result = result && impl->process(b);
        }
        return result;
    }
    if (n_muted == b.n_tokens) {
        return true;
    }
    if (!common_speculative_supports_process_range(spec)) {
        // the other sequences get their rows: a gap in their draft state would stay unseen
        static thread_local std::vector<llama_seq_id>   seq;
        static thread_local std::vector<llama_seq_id *> seq_ptr;
        seq.resize(b.n_tokens);
        seq_ptr.resize(b.n_tokens);
        for (int32_t i = 0; i < b.n_tokens; ++i) {
            seq[i]     = is_muted(i) ? -1 : b.seq_id[i][0];
            seq_ptr[i] = &seq[i];
        }
        llama_batch masked = b;
        masked.seq_id = seq_ptr.data();
        static thread_local spec_batch_view kept_view;
        for (auto & impl : spec->impls) {
            if (!result) {
                break;
            }
            if (impl->skips_rows()) {
                result = impl->process(masked);
                continue;
            }
            common_batch kept;
            kept.n_pos = batch.n_pos;
            for (int32_t i = 0; i < b.n_tokens; ++i) {
                if (!is_muted(i)) {
                    kept.tokens.push_back(batch.tokens[i]);
                }
            }
            result = impl->process(kept_view.render(kept, copy_embd));
        }
        return result;
    }
    if (b.token == nullptr) {
        return true;
    }

    // Mixed batch: hand the drafter each run of unmuted rows at its own output offset.
    for (int32_t i = 0; i < b.n_tokens && result;) {
        const bool m = is_muted(i);
        int32_t    j = i;
        while (j < b.n_tokens && is_muted(j) == m) {
            ++j;
        }
        if (!m) {
            llama_batch r = b;
            r.n_tokens = j - i;
            r.token += i;
            r.pos += i;
            r.n_seq_id += i;
            r.seq_id += i;
            r.logits += i;
            for (auto & impl : spec->impls) {
                result = result && impl->process_range(r, i);
            }
        }
        i = j;
    }

    return result;
}

int32_t common_speculative_prestage_patched(common_speculative * spec, llama_seq_id seq_id) {
    if (spec == nullptr) {
        return 0;
    }
    int32_t n = 0;
    for (auto & impl : spec->impls) {
        n = std::max(n, impl->prestage_take(seq_id));
    }
    return n;
}

bool common_speculative_can_pipe_process(const common_speculative * spec, const common_batch & batch) {
    if (spec == nullptr || spec->impls.empty() || batch.size() <= 0 || batch.has_embd()) {
        return false;
    }
    bool has_dflash = false;
    for (const auto & impl : spec->impls) {
        if (!impl->can_pipe_process(batch.size())) {
            return false;
        }
        has_dflash = has_dflash || impl->is_pipe_dflash();
    }
    return has_dflash;
}

bool common_speculative_grammar_only(const common_speculative * spec) {
    return spec && spec->impls.size() == 1 && spec->impls[0]->type == COMMON_SPECULATIVE_TYPE_GRAMMAR;
}

bool common_speculative_note_forced(common_speculative * spec, llama_seq_id seq_id, int32_t n_forced, int32_t n_rows) {
    n_rows = std::max(n_rows, n_forced);
    if (!spec || spec->impls.empty() || spec->impls.back()->type != COMMON_SPECULATIVE_TYPE_GRAMMAR) {
        return false;
    }
    if (n_rows > 0) {
        auto * impl = spec->impls.back().get();
        impl->n_gen_drafts += n_forced > 0;
        impl->n_gen_tokens += n_forced;
        spec->impl_last[seq_id]               = impl;
        spec->dparams[seq_id].round_draft_len = n_rows;
    }
    return true;
}

bool common_speculative_supports_process_range(const common_speculative * spec) {
    return spec && !spec->impls.empty() && std::all_of(spec->impls.begin(), spec->impls.end(), [](const auto & impl) {
        return impl->type == COMMON_SPECULATIVE_TYPE_DRAFT_MTP || impl->type == COMMON_SPECULATIVE_TYPE_DRAFT_MTP_ADAPTIVE;
    });
}

bool common_speculative_handoff_enabled(const common_speculative * spec) {
    if (!common_speculative_supports_process_range(spec)) {
        return false;
    }
    return std::all_of(spec->impls.begin(), spec->impls.end(), [](const auto & impl) {
        const auto * mtp = dynamic_cast<const common_speculative_impl_draft_mtp *>(impl.get());
        return mtp && mtp->handoff;
    });
}

// fork (Q4ARCH-G4): in-graph MTP prompt pass C wrappers (single draft-mtp impl only)
bool common_speculative_prompt_skip_enabled(const common_speculative * spec) {
    if (!spec) {
        return false;
    }
    return std::any_of(spec->impls.begin(), spec->impls.end(), [](const auto & impl) {
        return impl && impl->prompt_skip_enabled();
    });
}

bool common_speculative_ingraph_begin(common_speculative * spec, llama_seq_id seq_id, llama_pos pos0,
        const llama_pos * ckpt_spots, int32_t n_ckpt_spots) {
    if (!spec || spec->impls.size() != 1 || !common_speculative_supports_process_range(spec)) {
        return false;
    }
    return spec->impls[0]->ingraph_begin(seq_id, pos0, ckpt_spots, n_ckpt_spots);
}

void common_speculative_ingraph_end(common_speculative * spec, bool ok) {
    if (!spec || spec->impls.size() != 1) {
        return;
    }
    spec->impls[0]->ingraph_end(ok);
}

bool common_speculative_ingraph_ckpt_state(const common_speculative * spec, llama_seq_id seq_id, int32_t idx,
        std::vector<uint8_t> & data) {
    if (!spec || spec->impls.size() != 1) {
        return false;
    }
    return spec->impls[0]->ingraph_ckpt_state(seq_id, idx, data);
}

bool common_speculative_draft_ahead_enabled(const common_speculative * spec) {
    if (!spec || spec->impls.size() != 1) {
        return false;
    }
    return spec->impls[0]->draft_ahead_enabled();
}

bool common_speculative_draft_ahead_arm_verify(common_speculative * spec, llama_seq_id seq_id, llama_pos base_pos,
        llama_token tok_0, const llama_token * draft_ids, int32_t n_draft) {
    if (!spec || spec->impls.size() != 1) {
        return false;
    }
    return spec->impls[0]->draft_ahead_arm_verify(seq_id, base_pos, tok_0, draft_ids, n_draft);
}

bool common_speculative_draft_ahead_arm_verify_pq(common_speculative * spec, llama_seq_id seq_id, llama_pos base_pos,
        llama_token tok_0, const llama_token * draft_ids, int32_t n_draft,
        const struct ggml_mtp_ahead_pq_input * pq_in) {
    if (!spec || spec->impls.size() != 1) {
        return false;
    }
    return spec->impls[0]->draft_ahead_arm_verify_pq(seq_id, base_pos, tok_0, draft_ids, n_draft, pq_in);
}

bool common_speculative_draft_ahead_launch(common_speculative * spec) {
    if (!spec || spec->impls.size() != 1) {
        return false;
    }
    return spec->impls[0]->draft_ahead_launch();
}

void common_speculative_draft_ahead_invalidate(common_speculative * spec, int32_t miss_reason) {
    if (!spec || spec->impls.size() != 1) {
        return;
    }
    spec->impls[0]->draft_ahead_invalidate(miss_reason);
}

bool common_speculative_process_range(common_speculative * spec, const common_batch & batch, int32_t first, int32_t count) {
    if (!common_speculative_supports_process_range(spec) || first < 0 || count < 0 || first > batch.size() - count || !batch.has_token() || batch.has_embd()) {
        return false;
    }
    if (count == 0) {
        return true;
    }
    static thread_local spec_batch_view view;
    llama_batch b = view.render(batch, false); // a token batch: there are no embedding rows
    b.n_tokens = count;
    b.token += first;
    b.pos += first;
    b.n_seq_id += first;
    b.seq_id += first;
    b.logits += first;
    for (auto & impl : spec->impls) {
        if (!impl->process_range(b, first)) {
            return false;
        }
    }
    return true;
}

// LLAMA_SPEC_OCCDRAFT: cut each drafted sequence where the drafter's cumulative confidence falls below the occupancy
// threshold (see speculative-occdraft.h). drafted[s] = the model drafters drafted for s in this call.
static void common_speculative_occdraft_apply(common_speculative * spec, const std::vector<char> & drafted) {
    auto & dparams = spec->dparams;
    const int32_t n_slots = (int32_t) dparams.size();
    std::vector<int32_t> len(n_slots, 0), keep(n_slots, 0);
    int32_t busy = 0;
    for (int32_t s = 0; s < n_slots; ++s) {
        const auto & dp = dparams[s];
        if (s < (int32_t) drafted.size() && drafted[s] && dp.result != nullptr && !dp.result->empty()) {
            len[s] = (int32_t) dp.result->size();
            busy++;
        }
    }
    if (busy < spec->occ.min_busy) {
        return;
    }
    const double thr = spec->occ.threshold(busy, n_slots);
    for (int32_t s = 0; s < n_slots; ++s) {
        if (len[s] == 0) {
            continue;
        }
        const auto & dp = dparams[s];
        const auto & res = *dp.result;
        std::vector<double> q(res.size(), -1.0), qmax(res.size(), -1.0);
        // the drafter's probability of each drafted token and its row's largest probability; no candidate rows (argmax
        // drafts, id-match rows) = kept whole
        if (dp.result_q != nullptr && dp.result_q->size() == res.size()) {
            for (size_t j = 0; j < res.size(); ++j) {
                const auto & row = (*dp.result_q)[j];
                if (row.empty()) {
                    continue;
                }
                double m = 0.0;
                for (const auto & td : row) {
                    m = std::max(m, (double) td.p);
                    if (td.id == res[j]) {
                        q[j] = td.p;
                    }
                }
                qmax[j] = m;
            }
        }
        keep[s] = common_spec_occdraft_keep(q, qmax, thr, spec->occ.min_keep);
    }
    const auto out = common_spec_occdraft_lengths(spec->occ, len, keep);
    spec->occ_rounds++;
    for (int32_t s = 0; s < n_slots; ++s) {
        if (len[s] == 0) {
            continue;
        }
        spec->occ_drafted += len[s];
        if (out[s] < len[s]) {
            auto & dp = dparams[s];
            spec->occ_cut += len[s] - out[s];
            // the drafter's #gen tokens stat counts what is verified
            if (s < (int32_t) spec->impl_last.size() && spec->impl_last[s] != nullptr) {
                auto * im = spec->impl_last[s];
                im->n_gen_tokens -= std::min<size_t>(im->n_gen_tokens, (size_t) (len[s] - out[s]));
            }
            dp.result->resize(out[s]);
            if (dp.result_q != nullptr && (int32_t) dp.result_q->size() > out[s]) {
                dp.result_q->resize(out[s]);
            }
        }
    }
    if (!spec->occ_logged) {
        spec->occ_logged = true;
        LOG_INF("%s: occupancy draft counts (LLAMA_SPEC_OCCDRAFT): ENGAGED, busy %d of %d slots, threshold %.3f\n",
                __func__, busy, n_slots, thr);
    }
}

// lookup confidence, after the model drafter drafted for seq_id: note its block for calibration, then (LLAMA_SPEC_LOOKCONF_BRANCH)
// replace the block's tail by the copy chain when the chain is expected to pay more (see speculative-lookconf.h)
// returns true only when a lookup branch was spliced into the draft (the round then mixes two drafters)
static bool common_speculative_lookconf_branch_seq(common_speculative * spec, llama_seq_id seq_id) {
    auto & dp = spec->dparams[seq_id];
    auto & ls = spec->lookconf_seq[seq_id];
    auto & cs = spec->copy_state[seq_id];
    cs.on_draft(0, 0); // no stale split from an earlier branched round
    if (dp.prompt == nullptr || dp.result == nullptr) {
        return false;
    }
    const int32_t n_hist = (int32_t) dp.prompt->size();
    std::vector<llama_token> block = *dp.result;
    std::vector<double> q(block.size(), -1.0);
    if (dp.result_q != nullptr) {
        for (size_t j = 0; j < block.size() && j < dp.result_q->size(); ++j) {
            for (const auto & td : (*dp.result_q)[j]) {
                if (td.id == block[j]) {
                    q[j] = td.p;
                    break;
                }
            }
        }
    }
    const common_speculative_impl * impl = spec->impl_last[seq_id];
    if (block.empty() || impl == nullptr) {
        return false; // no block: nothing to calibrate on or to branch from
    }
    ls.note_draft(spec->lookconf, n_hist, block, q);
    // the copy tail (--spec-copy-tail) owns the block's tail when it is on; only the copy-first stand-in drafter branches
    if (!spec->lookconf.branch || spec->copy.tail > 0 || impl != spec->first_impl || ls.chain.empty() || dp.n_first_max <= 0) {
        return false;
    }
    const int32_t n_block   = (int32_t) block.size();
    const int32_t max_total = std::min(dp.n_first_max, std::max(n_block, spec->lookconf.branch_max));
    int32_t k = 0;
    const int32_t W = common_spec_lookconf_branch(spec->lookconf, block, q, ls.chain, ls.conf,
            ls.drafter.value(0.6, spec->lookconf.prior_n), ls.kd(), max_total, &k);
    if (W <= 0) {
        return false;
    }
    dp.result->assign(block.begin(), block.begin() + k);
    dp.result->insert(dp.result->end(), ls.chain.begin() + k, ls.chain.begin() + k + W);
    ls.n_branch++;
    ls.n_branch_tok += W;
    if (k == 0) {
        // the chain replaces the block: a copy-first span (the stand-in drafter keeps nothing per draft)
        if (dp.result_q) {
            dp.result_q->clear();
        }
        cs.on_first_draft(W);
        ls.n_branch_span++;
        return true;
    }
    // block prefix + lookup tail: the tail rows carry no candidates (id match), as the copy tail
    if (dp.result_q && !dp.result_q->empty()) {
        dp.result_q->resize(k);
        dp.result_q->resize(k + W);
    }
    cs.on_draft(k, W);
    return true;
}

void common_speculative_draft(common_speculative * spec) {
    if (spec == nullptr) {
        return;
    }

    auto & dparams = spec->dparams;

    // no sequence stays marked when a step throws: the next round would draft for it too, into the text of a request
    // that has ended
    struct drafting_end {
        common_speculative_draft_params_vec & dparams;
        ~drafting_end() {
            for (auto & dp : dparams) {
                dp.drafting = false;
            }
        }
    } drafting_end_ { dparams };

    {
        int n_drafting = 0;

        for (size_t i = 0; i < dparams.size(); ++i) {
            auto & dp = dparams[i];
            dp.round_draft_len = 0;
            GGML_ASSERT(!dp.drafting || dp.result->empty());

            if (dp.drafting) {
                if (spec->dgate_log.enabled) {
                    spec->dgate_log.clear_pending((llama_seq_id) i);
                }
                n_drafting++;
            }
        }

        if (n_drafting == 0) {
            return;
        }
    }

    // T=8 MTP-to-suffix-lookup chain + cost-aware policy (single-slot MTP):
    // Stage 1 runs pre-MTP suffix lookup (match >= 4, cost-benefit gated against EMA MTP throughput).
    // If Stage 1 does not fire, Stage 2 caps MTP depth via the online cost-aware controller, and
    // Stage 3 chains zero-cost lookup continuations on (history ++ id_last ++ mtp_block) up to T=8.
    bool    chain_solo_active = false;
    size_t  chain_solo_idx    = 0;
    int32_t chain_hard_max    = 0;
    if (spec->chain_impl != nullptr && spec->chain_cfg.enabled &&
            spec->hybrid_ngram_impl != nullptr && spec->hybrid_ngram.enabled) {
        size_t n_chain_active = 0;
        for (size_t i = 0; i < dparams.size() && i < spec->chain_state.size() && i < spec->hybrid_ngram_state.size(); ++i) {
            spec->chain_state[i].active_kind = COMMON_SPEC_CHAIN_ROUND_NONE;
            if (dparams[i].drafting) {
                n_chain_active++;
                chain_solo_idx = i;
            }
        }
        if (n_chain_active == 1) {
            auto & dp = dparams[chain_solo_idx];
            auto & hs = spec->hybrid_ngram_state[chain_solo_idx];
            auto & cs = spec->chain_state[chain_solo_idx];
            int32_t lim = spec->chain_cfg.max_total_drafts;
            if (dp.n_hybrid_ngram_max >= 0) {
                lim = std::min(lim, dp.n_hybrid_ngram_max);
            } else if (dp.n_max > 0) {
                lim = std::min(lim, dp.n_max);
            }
            if (dp.n_hybrid_ngram_rs_cap > 0 && !spec->hybrid_ngram.rs_wide) {
                lim = std::min(lim, dp.n_hybrid_ngram_rs_cap);
            }
            chain_hard_max = std::max<int32_t>(0, lim);
            if (chain_hard_max > 0) {
                chain_solo_active = true;
                hs.active_n    = 0;
                hs.cooled_last = false;
                if (dp.prompt != nullptr) {
                    llama_tokens span = cs.try_pre_lookup(spec->chain_cfg, hs.index,
                            dp.prompt->data(), (int32_t) dp.prompt->size(), dp.id_last, chain_hard_max);
                    if (!span.empty()) {
                        *dp.result = std::move(span);
                        if (dp.result_q) {
                            dp.result_q->clear(); // exact point-mass id-match verify
                        }
                        dp.drafting = false;
                        dp.round_draft_len = (int32_t) dp.result->size();
                        spec->impl_last[chain_solo_idx] = spec->chain_impl;
                        if (chain_solo_idx < spec->copy_state.size()) {
                            spec->copy_state[chain_solo_idx].first_n    = 0;
                            spec->copy_state[chain_solo_idx].first_json = false;
                            spec->copy_state[chain_solo_idx].on_draft(0, 0);
                        }
                        for (auto & impl : spec->impls) {
                            impl->on_skip_draft((llama_seq_id) chain_solo_idx, dp.pos0);
                        }
                        return;
                    }
                }
            }
        }
    }

    // hybrid 4-gram prompt-lookup relay: per-slot isolated 4-gram hash lookup ahead of DFlash2 / built-in MTP / DSpark.
    // On hit, proposes an AIMD-sized span directly from the slot's history with point-mass verify and skips the neural drafter.
    if (!chain_solo_active && spec->hybrid_ngram_impl != nullptr && spec->hybrid_ngram.enabled) {
        int n_active = 0;
        for (size_t i = 0; i < dparams.size() && i < spec->hybrid_ngram_state.size(); ++i) {
            if (dparams[i].drafting) {
                n_active++;
            }
        }
        // Under multi-user MTP with PIPESTOP, partial-slot hybrid hits would make the lockstep verify batch
        // ragged (busting CUDA graphs and pushing peer slots past the T<=8 MMVQ fast path without skipping the
        // MTP forward pass). Commit hybrid spans there only when every active drafting slot hits simultaneously.
        const bool is_mtp = spec->hybrid_ngram_impl->type == COMMON_SPECULATIVE_TYPE_DRAFT_MTP ||
                            spec->hybrid_ngram_impl->type == COMMON_SPECULATIVE_TYPE_DRAFT_MTP_ADAPTIVE;
        const bool require_all_hits = n_active > 1 && is_mtp && common_q4s_pipestop::cfg().on;

        std::vector<llama_tokens> pending_spans;
        if (require_all_hits) {
            pending_spans.resize(dparams.size());
        }

        int n_hits = 0;
        int n_drafting = 0;
        for (size_t i = 0; i < dparams.size() && i < spec->hybrid_ngram_state.size(); ++i) {
            auto & dp = dparams[i];
            if (!dp.drafting) {
                continue;
            }
            auto & hs = spec->hybrid_ngram_state[i];
            hs.active_n    = 0;
            hs.cooled_last = false;
            if (dp.prompt != nullptr && dp.n_hybrid_ngram_max > 0) {
                llama_tokens span = hs.propose(spec->hybrid_ngram, dp.prompt->data(), (int32_t) dp.prompt->size(),
                        dp.id_last, dp.n_hybrid_ngram_max, dp.n_hybrid_ngram_rs_cap, &spec->cinf);
                if (!span.empty()) {
                    if (require_all_hits) {
                        pending_spans[i] = std::move(span);
                        n_hits++;
                        continue;
                    }
                    *dp.result = std::move(span);
                    if (dp.result_q) {
                        dp.result_q->clear(); // point-mass verify: 100% exact target distribution at any temperature
                    }
                    dp.drafting = false;
                    dp.round_draft_len = (int32_t) dp.result->size();
                    spec->impl_last[i] = spec->hybrid_ngram_impl;
                    hs.on_draft((int32_t) dp.result->size());
                    if (i < spec->copy_state.size()) {
                        spec->copy_state[i].first_n    = 0;
                        spec->copy_state[i].first_json = false;
                        spec->copy_state[i].on_draft(0, 0);
                    }
                    for (auto & impl : spec->impls) {
                        impl->on_skip_draft((llama_seq_id) i, dp.pos0);
                    }
                    continue;
                }
            }
            n_drafting++;
        }
        if (require_all_hits && n_hits == n_active && n_active > 0) {
            for (size_t i = 0; i < dparams.size() && i < spec->hybrid_ngram_state.size(); ++i) {
                if (pending_spans[i].empty()) {
                    continue;
                }
                auto & dp = dparams[i];
                auto & hs = spec->hybrid_ngram_state[i];
                *dp.result = std::move(pending_spans[i]);
                if (dp.result_q) {
                    dp.result_q->clear();
                }
                dp.drafting = false;
                dp.round_draft_len = (int32_t) dp.result->size();
                spec->impl_last[i] = spec->hybrid_ngram_impl;
                hs.on_draft((int32_t) dp.result->size());
                if (i < spec->copy_state.size()) {
                    spec->copy_state[i].first_n    = 0;
                    spec->copy_state[i].first_json = false;
                    spec->copy_state[i].on_draft(0, 0);
                }
                for (auto & impl : spec->impls) {
                    impl->on_skip_draft((llama_seq_id) i, dp.pos0);
                }
            }
            return;
        }
        if (!require_all_hits && n_drafting == 0) {
            return;
        }
    }

    // copy-first: a sequence whose last tokens repeat earlier text verifies a lookup span this round, and the model
    // drafter does not run for it (see speculative-copy.h and speculative-copy-json.h)
    if (spec->first_impl != nullptr) {
        auto try_copy_json = [&](size_t i, common_speculative_draft_params & dp, common_speculative_copy_state & cs) -> bool {
            if (!spec->copy_json.enabled || spec->copy_json_vocab == nullptr ||
                    i >= spec->copy_json_state.size() || dp.prompt == nullptr || dp.n_first_max <= 0) {
                return false;
            }
            auto & js = spec->copy_json_state[i];
            const int32_t jwant = js.want(dp.n_first_max);
            if (jwant <= 0) {
                return false;
            }
            llama_tokens span = common_speculative_copy_json_propose(spec->copy_json, spec->copy_json_vocab,
                    dp.prompt->data(), (int32_t) dp.prompt->size(), dp.id_last, jwant, dp.n_first_src, &js.index);
            if (span.empty()) {
                return false;
            }
            *dp.result = std::move(span);
            if (dp.result_q) {
                dp.result_q->clear(); // id match (point mass) at every span position
            }
            dp.drafting = false;
            dp.round_draft_len = (int32_t) dp.result->size();
            spec->impl_last[i] = spec->first_impl;
            cs.on_first_draft((int32_t) dp.result->size());
            cs.first_json = true;
            js.on_draft((int32_t) dp.result->size());
            return true;
        };

        int n_drafting = 0;
        for (size_t i = 0; i < dparams.size() && i < spec->copy_state.size(); ++i) {
            auto & dp = dparams[i];
            if (!dp.drafting) {
                continue;
            }
            auto & cs = spec->copy_state[i];
            cs.first_n    = 0;
            cs.first_json = false;
            if (i < spec->lookconf_seq.size()) {
                // lookup confidence path (LLAMA_SPEC_LOOKCONF): score the last proposals, look up, copy when confident
                auto & ls = spec->lookconf_seq[i];
                ls.chain.clear();
                ls.hit  = {};
                ls.conf = 0.0;
                const int32_t cap = dp.n_first_max > 0 && dp.prompt != nullptr ? dp.n_first_max : 0;
                if (dp.prompt != nullptr) {
                    ls.begin_round(spec->lookconf, dp.prompt->data(), (int32_t) dp.prompt->size(), dp.id_last,
                            dp.n_first_src, cap);
                }
                const int32_t W = ls.hit.win >= 0 ? common_spec_lookconf_span(spec->lookconf, ls.conf, cap) : 0;
                if (W > 0 && (int32_t) ls.chain.size() >= W) {
                    dp.result->assign(ls.chain.begin(), ls.chain.begin() + W);
                    if (dp.result_q) {
                        dp.result_q->clear(); // id match (point mass) at every span position
                    }
                    dp.drafting = false;
                    dp.round_draft_len = (int32_t) dp.result->size();
                    spec->impl_last[i] = spec->first_impl;
                    cs.on_first_draft(W);
                    cs.on_draft(0, 0);
                    ls.n_first++;
                    ls.n_first_tok += W;
                    ls.chain.clear();
                    continue;
                }
                if (!try_copy_json(i, dp, cs)) {
                    n_drafting++;
                }
                continue;
            }
            if (i < spec->rtb_seq.size()) {
                // controller path (LLAMA_RTB_COPYCTL / _COPYCURSOR / _EDITCOPY)
                auto & rs = spec->rtb_seq[i];
                if (!rs.acc_seen) {
                    rs.t_last_us = 0; // the last round was not verified: no round interval to measure
                }
                rs.acc_seen = false;
                const int32_t cap = dp.n_first_max > 0 && dp.prompt != nullptr ? dp.n_first_max : 0;
                llama_tokens span;
                if (dp.prompt != nullptr) {
                    const int32_t legacy_want = !spec->rtb_fl.ctl && cap > 0 ? std::min(cs.first_want(), cap) : 0;
                    rtb::stream_view sv;
                    sv.h    = dp.prompt->data();
                    sv.n    = (int32_t) dp.prompt->size();
                    sv.last = dp.id_last;
                    span = rtb::copy_round(spec->rtb_fl, rs, sv, cap, dp.n_first_src, dp.temp <= 0.0f,
                            spec->copy.first_min, legacy_want);
                    if (span.empty() && legacy_want > 0) {
                        cs.first_span = 0; // no match: the next run starts small (old rule)
                    }
                }
                if (!span.empty()) {
                    *dp.result = std::move(span);
                    if (dp.result_q) {
                        dp.result_q->clear(); // id match (point mass) at every span position
                    }
                    dp.drafting = false;
                    dp.round_draft_len = (int32_t) dp.result->size();
                    spec->impl_last[i] = spec->first_impl;
                    cs.on_first_draft((int32_t) dp.result->size());
                    continue;
                }
                if (!try_copy_json(i, dp, cs)) {
                    n_drafting++;
                }
                continue;
            }
            // When hybrid 4-gram is active at an effective cold threshold >= copy-first's threshold (e.g. DFlash at >=32K
            // where both require 16-token cold matches), hybrid 4-gram owns plain prompt lookup at warm width w7; skip
            // plain copy-first to avoid redundant 100K bigram indexing, cooldown double-triggers, and cold w4 captures
            // (copy-json still runs below).
            const bool hybrid_owns_copy =
                    spec->hybrid_ngram_impl != nullptr && spec->hybrid_ngram.enabled &&
                    i < spec->hybrid_ngram_state.size() &&
                    dp.prompt != nullptr &&
                    (spec->hybrid_ngram_state[i].cooled_last || dp.n_hybrid_ngram_max > 0) &&
                    spec->hybrid_ngram.effective_cold_min((int32_t) dp.prompt->size()) >= spec->copy.first_min;
            const int32_t want = !hybrid_owns_copy && dp.n_first_max > 0 && dp.prompt != nullptr
                    ? std::min(cs.first_want(), dp.n_first_max) : 0;
            if (want > 0) {
                const int32_t min_ov = cs.first_hot ? spec->copy.first_hot_min : 0;
                llama_tokens span = common_speculative_copy_first_propose(spec->copy, dp.prompt->data(),
                        (int32_t) dp.prompt->size(), dp.id_last, want, dp.n_first_src, &cs.first_index, min_ov);
                if (!span.empty()) {
                    *dp.result = std::move(span);
                    if (dp.result_q) {
                        dp.result_q->clear(); // id match (point mass) at every span position
                    }
                    dp.drafting = false;
                    dp.round_draft_len = (int32_t) dp.result->size();
                    spec->impl_last[i] = spec->first_impl;
                    cs.on_first_draft((int32_t) dp.result->size());
                    continue;
                }
                cs.first_span = 0; // no match: the next run starts small
            }
            if (!try_copy_json(i, dp, cs)) {
                n_drafting++;
            }
        }
        if (n_drafting == 0) {
            return;
        }
    }

    std::vector<char> occ_seq; // sequences the model drafters draft for in this call (LLAMA_SPEC_OCCDRAFT only)
    if (spec->occ.on) {
        occ_seq.resize(dparams.size(), 0);
        for (size_t i = 0; i < dparams.size(); ++i) {
            occ_seq[i] = dparams[i].drafting;
        }
    }

    std::vector<char> lc_seq; // sequences the model drafter drafts for in this call (lookup confidence only)
    if (!spec->lookconf_seq.empty()) {
        lc_seq.resize(dparams.size(), 0);
        for (size_t i = 0; i < dparams.size() && i < spec->lookconf_seq.size(); ++i) {
            lc_seq[i] = dparams[i].drafting;
        }
    }

    std::vector<char> copy_seq; // sequences drafting in this call (copy mode only)
    if (spec->copy.tail > 0) {
        copy_seq.resize(dparams.size(), 0);
        for (size_t i = 0; i < dparams.size(); ++i) {
            copy_seq[i] = dparams[i].drafting;
        }
    }

    std::vector<char> dgate_log_seq; // sequences drafting in this call (LLAMA_SPEC_DGATE_LOG / LLAMA_SPEC_CONF_CAL)
    if (spec->dgate_log.enabled) {
        dgate_log_seq.resize(dparams.size(), 0);
        size_t n_active = 0;
        for (size_t i = 0; i < dparams.size(); ++i) {
            dgate_log_seq[i] = dparams[i].drafting;
            n_active += dparams[i].drafting ? 1 : 0;
        }
        // round cost is only fitted on solo rounds: with several users drafting together the wall time is shared
        const int64_t t_now = n_active == 1 ? ggml_time_us() : 0;
        for (size_t i = 0; i < dparams.size(); ++i) {
            if (dparams[i].drafting) { // a slot that is not drafting may still have a round in flight: leave its stamp
                spec->dgate_log.stamp((llama_seq_id) i, t_now);
            }
        }
        for (auto & impl : spec->impls) {
            std::fill(impl->dgate_log_cap.begin(), impl->dgate_log_cap.end(), -1); // drafters report this round's cap
        }
    }

    // Stage 2 of MTP-to-suffix-lookup chain: apply online cost-aware MTP depth cap before neural drafting.
    bool    chain_n_max_clamped = false;
    int32_t chain_saved_n_max   = -1;
    if (chain_solo_active && chain_solo_idx < dparams.size() && dparams[chain_solo_idx].drafting) {
        auto & dp = dparams[chain_solo_idx];
        auto & cs = spec->chain_state[chain_solo_idx];
        const int32_t n_hist   = dp.prompt != nullptr ? (int32_t) dp.prompt->size() : 0;
        const int32_t cost_cap = cs.plan_mtp_cap(spec->chain_cfg, chain_hard_max, spec->chain_n_min, n_hist);
        if (cost_cap > 0) {
            chain_saved_n_max   = dp.n_max;
            chain_n_max_clamped = true;
            dp.n_max            = dp.n_max > 0 ? std::min(dp.n_max, cost_cap) : cost_cap;
        }
    }

    for (auto & impl : spec->impls) {
        {
            common_time_meas tm(impl->t_draft_us, !impl->gen_perf);
            std::vector<std::pair<common_speculative_draft_params *, std::vector<std::vector<llama_token_data>> *>> q_hidden;
            for (auto & dp : dparams) {
                if (dp.drafting && dp.coupled && !impl->drafts_coupled()) {
                    q_hidden.emplace_back(&dp, std::exchange(dp.result_q, nullptr));
                }
            }
            impl->draft(dparams);
            for (auto & [dp, q] : q_hidden) {
                dp->result_q = q;
            }
            impl->n_call_draft++;
        }

        int n_drafting = 0;

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) dparams.size(); ++seq_id) {
            auto & dp = dparams[seq_id];

            if (!dp.drafting) {
                continue;
            }

            auto & result = *dp.result;

            // a new draft has been sampled
            if (dp.drafting && !result.empty()) {
                dp.drafting = false;

                if (dp.n_max > 0) {
                    if (!result.empty() && (int) result.size() > dp.n_max) {
                        SPC_DBG("truncating draft to %d tokens\n", dp.n_max);
                        result.resize(dp.n_max);

                        // trim the candidates only if the drafter produced them (n-gram drafters do not)
                        if (dp.result_q && !dp.result_q->empty()) {
                            dp.result_q->resize(dp.n_max);
                        }
                    }
                }
                dp.round_draft_len = (int32_t) result.size();


                if (!result.empty()) {
                    SPC_DBG("called impl %s, hist size = %zu, call_count = %zu, gen = %zu\n",
                            common_speculative_type_to_str(impl.get()->type).c_str(), dp.prompt->size(),
                            impl.get()->n_call_draft, result.size());

                    // remember which implementation was used
                    spec->impl_last[seq_id] = impl.get();

                    impl->n_gen_drafts++;
                    impl->n_gen_tokens += result.size();
                }
            }

            if (dp.drafting) {
                n_drafting++;
            }
        }

        if (n_drafting == 0) {
            break;
        }
    }

    // these sequences failed to generate a draft
    if (chain_n_max_clamped && chain_solo_idx < dparams.size()) {
        dparams[chain_solo_idx].n_max = chain_saved_n_max;
    }
    for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) dparams.size(); ++seq_id) {
        auto & dp = dparams[seq_id];

        if (dp.drafting) {
            dp.drafting = false;
        }
    }

    if (!occ_seq.empty()) {
        common_speculative_occdraft_apply(spec, occ_seq);
    }

    // lookup confidence: calibrate on the drafter's block, then score the copy chain as a branch beside it
    for (size_t i = 0; i < lc_seq.size(); ++i) {
        if (!lc_seq[i]) {
            continue;
        }
        lc_seq[i] = common_speculative_lookconf_branch_seq(spec, (llama_seq_id) i) ? 1 : 0; // from here: 1 = branched
    }

    // per-round tuning log (LLAMA_SPEC_DGATE_LOG, also the CONF_CAL feed): record each drafted slot's (qmax, qkept) before copy-tail appends
    if (!dgate_log_seq.empty()) {
        for (size_t i = 0; i < dgate_log_seq.size(); ++i) {
            if (!dgate_log_seq[i]) {
                continue;
            }
            const auto & dp = dparams[i];
            if (dp.result == nullptr || dp.result->empty() || (!lc_seq.empty() && lc_seq[i])) { // rounds with a spliced lookup branch mix two drafters
                spec->dgate_log.clear_pending((llama_seq_id) i);
                continue;
            }
            const common_speculative_impl * impl = spec->impl_last[i];
            const size_t n = dp.result->size();
            std::vector<std::pair<float, float>> slots;
            slots.reserve(n);
            const int cap = impl != nullptr && i < impl->dgate_log_cap.size() ? impl->dgate_log_cap[i] : -1;
            for (size_t k = 0; k < n; ++k) {
                float qmax  = -1.0f;
                float qkept = -1.0f;
                if (dp.result_q && k < dp.result_q->size() && !(*dp.result_q)[k].empty()) {
                    const auto & q = (*dp.result_q)[k];
                    const llama_token tok = (*dp.result)[k];
                    qmax  = 0.0f;
                    qkept = 0.0f;
                    for (const auto & c : q) {
                        qmax = std::max(qmax, c.p);
                        if (c.id == tok) {
                            qkept = c.p;
                        }
                    }
                } else if (impl != nullptr && i < impl->dgate_log_slots.size() && k < impl->dgate_log_slots[i].size()) {
                    qmax  = impl->dgate_log_slots[i][k].first;
                    qkept = impl->dgate_log_slots[i][k].second;
                }
                slots.emplace_back(qmax, qkept);
            }
            spec->dgate_log.set_pending((llama_seq_id) i, std::move(slots), cap);
        }
    }

    // copy mode: append the context-lookup tail after the model drafter's block
    for (size_t i = 0; i < copy_seq.size() && i < spec->copy_state.size(); ++i) {
        if (!copy_seq[i]) {
            continue;
        }
        auto & dp = dparams[i];
        auto & cs = spec->copy_state[i];
        const int32_t n_block = (int32_t) dp.result->size();
        const common_speculative_impl * impl = spec->impl_last[i];

        llama_tokens tail;
        if (cs.wide() && n_block > 0 && impl != nullptr && common_speculative_copy_fuses(impl->type) && dp.prompt != nullptr) {
            int32_t room = std::min(spec->copy.tail, dp.n_max_total - n_block);
            if (dp.n_tail_max >= 0) {
                room = std::min(room, dp.n_tail_max);
            }
            tail = common_speculative_copy_propose(spec->copy, dp.prompt->data(), (int32_t) dp.prompt->size(),
                    dp.id_last, *dp.result, room);
            common_speculative_copy_append(*dp.result, dp.result_q, tail);
        }
        cs.on_draft(n_block, (int32_t) tail.size());
    }

    // Stage 3 of MTP-to-suffix-lookup chain: extend MTP drafts with zero-cost suffix-lookup continuations
    // queried against the virtual stream (history ++ id_last ++ mtp_drafts) up to T=8 on the same verify pass.
    if (chain_solo_active && chain_solo_idx < dparams.size() &&
            chain_solo_idx < spec->chain_state.size() && chain_solo_idx < spec->hybrid_ngram_state.size()) {
        auto & dp = dparams[chain_solo_idx];
        auto & hs = spec->hybrid_ngram_state[chain_solo_idx];
        auto & cs = spec->chain_state[chain_solo_idx];
        const bool has_copy_tail = !copy_seq.empty() && chain_solo_idx < copy_seq.size() && copy_seq[chain_solo_idx] &&
                chain_solo_idx < spec->copy_state.size() && spec->copy_state[chain_solo_idx].n_tail > 0;
        const bool was_copy_first = chain_solo_idx < spec->copy_state.size() && spec->copy_state[chain_solo_idx].first_n > 0;
        if (!was_copy_first && spec->impl_last[chain_solo_idx] == spec->chain_impl && dp.result != nullptr && !dp.result->empty()) {
            const int32_t n_mtp  = (int32_t) dp.result->size();
            const int32_t n_hist = dp.prompt != nullptr ? (int32_t) dp.prompt->size() : 0;
            cs.note_mtp_draft(n_mtp, n_hist);
            if (!has_copy_tail && dp.prompt != nullptr && n_mtp < chain_hard_max) {
                const llama_tokens tail = cs.try_tail_chain(
                        spec->chain_cfg, hs.index,
                        dp.prompt->data(), n_hist, dp.id_last,
                        dp.result->data(), n_mtp, chain_hard_max);
                if (!tail.empty()) {
                    common_spec_chain_append_tail(*dp.result, dp.result_q, tail);
                    dp.round_draft_len = (int32_t) dp.result->size();
                }
            }
        }
    }
}

void common_speculative_note_target_conf(common_speculative * spec, llama_seq_id seq_id, const float * p, size_t n) {
    if (spec == nullptr || p == nullptr || n == 0) {
        return;
    }
    for (auto & impl : spec->impls) {
        impl->note_target_conf(seq_id, p, n);
    }
}

// DSPINE-FU S4 forced probe: the next common_speculative_accept on this seq feeds the adaptive controller n_real, not its n_accepted
void common_speculative_set_accepted_real(common_speculative * spec, llama_seq_id seq_id, int32_t n_real) {
    if (common_speculative_impl * impl = spec->impl_last[seq_id]) {
        impl->n_accepted_real = n_real;
    }
}

bool common_speculative_commit_tree_leaf(common_speculative * spec, llama_seq_id seq_id,
        llama_pos pos_leaf, llama_token leaf_tok, int32_t parent_col, int32_t leaf_col) {
    if (spec == nullptr || seq_id < 0 || (size_t) seq_id >= spec->impl_last.size()) {
        return false;
    }
    bool ok = false;
    for (auto & impl : spec->impls) {
        if (impl->commit_tree_leaf(seq_id, pos_leaf, leaf_tok, parent_col, leaf_col)) {
            ok = true;
        }
    }
    return ok;
}

int32_t common_speculative_xbyte_plan(common_speculative * spec, llama_seq_id seq_id, int32_t cap) {
    if (spec == nullptr) {
        return -1;
    }
    for (auto & impl : spec->impls) {
        const int32_t d = impl->xbyte_plan(seq_id, cap);
        if (d >= 0) {
            return d;
        }
    }
    return -1;
}

void common_speculative_accept(common_speculative * spec, llama_seq_id seq_id, uint16_t n_accepted, int32_t n_accepted_ctrl, int32_t n_drafted) {
    common_speculative_impl * impl = spec->impl_last[seq_id];

    if (impl == nullptr) {
        GGML_ASSERT(n_accepted == 0);
        return;
    }

    {
        common_time_meas tm(impl->t_accept_us, !impl->gen_perf);

        // MTP-to-suffix-lookup chain: pre-MTP lookup rounds skip neural MTP; update chain controller
        // and notify every drafter via accept(..., is_other = true) so MTP keeps KV & hidden carry synced.
        if (seq_id >= 0 && seq_id < (llama_seq_id) spec->chain_state.size() &&
                spec->chain_state[seq_id].active_kind == COMMON_SPEC_CHAIN_ROUND_PRE_LOOKUP) {
            if (seq_id < (llama_seq_id) spec->last_copy.size()) {
                spec->last_copy[seq_id] = 1;
            }
            spec->chain_state[seq_id].on_accept(n_accepted, n_drafted);
            for (auto & impl_other : spec->impls) {
                impl_other->accept(seq_id, n_accepted, true);
            }
            return;
        }

        // hybrid 4-gram relay: a hit round was not drafted by the neural drafter; update only the hybrid controller
        // and notify every drafter via accept(..., is_other = true) so MTP/DFlash2 keep KV & hidden carry synced
        // without polluting their adaptive depth controllers.
        if (seq_id >= 0 && seq_id < (llama_seq_id) spec->hybrid_ngram_state.size() &&
                spec->hybrid_ngram_state[seq_id].active_n > 0) {
            if (seq_id < (llama_seq_id) spec->last_copy.size()) {
                spec->last_copy[seq_id] = 1;
            }
            spec->hybrid_ngram_state[seq_id].on_accept(spec->hybrid_ngram, n_accepted, n_drafted);
            for (auto & impl_other : spec->impls) {
                impl_other->accept(seq_id, n_accepted, true);
            }
            return;
        }

        // copy-first: a span round is not the drafter's; it feeds the span controller only. The stand-in drafter gets
        // is_other = true like the rest: DSpark's adaptive depth controller must not score a span it did not draft
        common_speculative_rtb_accept(spec, seq_id, n_accepted, n_drafted);
        if (seq_id >= 0 && seq_id < (llama_seq_id) spec->last_copy.size()) {
            spec->last_copy[seq_id] = seq_id < (llama_seq_id) spec->copy_state.size() && spec->copy_state[seq_id].first_n > 0;
        }
        if (seq_id >= 0 && seq_id < (llama_seq_id) spec->copy_state.size() && spec->copy_state[seq_id].first_n > 0) {
            auto & cs = spec->copy_state[seq_id];
            if (cs.first_json && seq_id < (llama_seq_id) spec->copy_json_state.size()) {
                cs.on_first_accept_external(n_accepted);
                const int32_t cap = std::max(1, cs.first_max > 0 ? cs.first_max : common_speculative_copy_json_params::SPAN_MAX);
                spec->copy_json_state[seq_id].on_accept(n_accepted, cap);
            } else {
                cs.on_first_accept(n_accepted);
            }
            for (auto & impl_other : spec->impls) {
                impl_other->accept(seq_id, n_accepted, true);
            }
            return;
        }

        // (per-position counts keep the tail positions: they are the acceptance of the fused draft)
        if (impl->n_acc_tokens_per_pos.size() < n_accepted) {
            impl->n_acc_tokens_per_pos.resize(n_accepted, 0);
        }

        for (size_t i = 0; i < n_accepted; ++i) {
            impl->n_acc_tokens_per_pos[i]++;
        }

        // copy mode: the drafter and its depth controller are judged on their own block; tokens accepted past
        // it came from the lookup tail. accept() still gets the full count (it selects the verify row to resume from)
        uint16_t n_acc_stat = n_accepted;
        bool tail_round = false;
        if (seq_id >= 0 && seq_id < (llama_seq_id) spec->copy_state.size()) {
            auto & cs = spec->copy_state[seq_id];
            const bool had_tail = cs.n_tail > 0;
            tail_round = had_tail;
            const int32_t n_block = cs.n_block;
            const int32_t acc_block = cs.on_accept(n_accepted);
            if (had_tail) {
                n_acc_stat      = (uint16_t) acc_block;
                n_accepted_ctrl = n_accepted_ctrl >= 0 ? std::min(n_accepted_ctrl, acc_block) : acc_block;
                n_drafted       = n_drafted >= 0 ? std::min(n_drafted, n_block) : n_block;
            }
        }

        if (seq_id >= 0 && seq_id < (llama_seq_id) spec->chain_state.size() &&
                spec->chain_state[seq_id].active_kind != COMMON_SPEC_CHAIN_ROUND_NONE) {
            int32_t mtp_block = 0;
            int32_t mtp_acc   = 0;
            const auto ckind = spec->chain_state[seq_id].on_accept(n_accepted, n_drafted, &mtp_block, &mtp_acc);
            if (ckind == COMMON_SPEC_CHAIN_ROUND_MTP_TAIL) {
                tail_round      = true;
                n_acc_stat      = (uint16_t) mtp_acc;
                n_accepted_ctrl = n_accepted_ctrl >= 0 ? std::min(n_accepted_ctrl, mtp_acc) : mtp_acc;
                n_drafted       = n_drafted >= 0 ? std::min(n_drafted, mtp_block) : mtp_block;
            }
        }

        // calibrated copy gate: a drafter round (relay, copy-first and copy-json spans returned above) feeds the
        // drafter's measured rate the gate compares copies against; with a copy tail, only the drafter's own block
        if (spec->cinf.on && seq_id >= 0 && seq_id < (llama_seq_id) spec->hybrid_ngram_state.size() && n_drafted > 0) {
            spec->hybrid_ngram_state[seq_id].cinf.on_model_round(spec->cinf, n_acc_stat, n_drafted);
        }

        if (spec->dgate_log.enabled) {
            spec->dgate_log.on_accept(seq_id, n_acc_stat, n_drafted, tail_round ? 0 : ggml_time_us());
        }

        if (n_acc_stat > 0) {
            impl->n_acc_drafts++;
            impl->n_acc_tokens += n_acc_stat;
        }

        impl->n_accepted_ctrl = n_accepted_ctrl;
        impl->n_drafted_ctrl = n_drafted;
        impl->accept(seq_id, n_accepted, false);
        impl->n_accepted_ctrl = -1;
        impl->n_drafted_ctrl = -1;
        impl->n_accepted_real = -1;
        impl->n_call_accept++;
    }

    // accept with the rest of the implementations, using is_other == true
    for (auto & impl_other : spec->impls) {
        if (impl_other.get() != impl) {
            impl_other->accept(seq_id, n_accepted, true);
        }
    }
}

size_t common_speculative_get_state_size(common_speculative * spec, llama_seq_id seq_id) {
    if (spec != nullptr) {
        for (const auto & impl : spec->impls) {
            const size_t bytes = impl->get_state_size(seq_id);
            if (bytes != 0) {
                return bytes;
            }
        }
    }
    return 0;
}

// TODO: support the case of more than one speculative implementations having a state
bool common_speculative_get_state(common_speculative * spec, llama_seq_id seq_id, std::vector<uint8_t> & data) {
    if (spec == nullptr) {
        return false;
    }

    for (auto & impl : spec->impls) {
        if (impl->get_state(seq_id, data)) {
            return true;
        }
    }

    return false;
}

void common_speculative_set_state(common_speculative * spec, llama_seq_id seq_id, const std::vector<uint8_t> & data) {
    if (spec == nullptr) {
        return;
    }

    for (auto & impl : spec->impls) {
        impl->set_state(seq_id, data);
    }
}

bool common_speculative_get_resume_state(common_speculative * spec, llama_seq_id seq_id, std::vector<uint8_t> & data) {
    data.clear();
    if (spec) { for (auto & impl : spec->impls) { if (impl->get_resume_state(seq_id, data)) { return true; } } }
    return false;
}

bool common_speculative_set_resume_state(common_speculative * spec, llama_seq_id seq_id, const std::vector<uint8_t> & data) {
    bool restored = false;
    if (spec) { for (auto & impl : spec->impls) { restored = impl->set_resume_state(seq_id, data) || restored; } }
    return restored;
}

bool common_speculative_restore_state(common_speculative * spec, llama_seq_id seq_id, const std::vector<uint8_t> & data) {
    std::vector<uint8_t> restored;
    if (data.empty()) {
        return !common_speculative_get_state(spec, seq_id, restored);
    }
    common_speculative_set_state(spec, seq_id, data);
    return common_speculative_get_state(spec, seq_id, restored) && restored == data;
}

void common_speculative_discard_log(common_speculative * spec, llama_seq_id seq_id) {
    if (spec != nullptr) {
        spec->dgate_log.clear_pending(seq_id);
    }
}

void common_speculative_print_stats(const common_speculative * spec) {
    if (spec == nullptr) {
        return;
    }

    if (spec->occ.on && spec->occ_rounds > 0) {
        LOG_INF("statistics occupancy draft counts: #rounds = %" PRIu64 ", #drafted = %" PRIu64 ", #cut = %" PRIu64 " (%.1f%%)\n",
                spec->occ_rounds, spec->occ_drafted, spec->occ_cut,
                spec->occ_drafted > 0 ? 100.0 * (double) spec->occ_cut / (double) spec->occ_drafted : 0.0);
    }

    for (size_t i = 0; i < spec->chain_state.size(); ++i) {
        const auto & cs = spec->chain_state[i];
        if (cs.has_activity()) {
            LOG_INF("statistics mtp-lookup-chain: %s\n", cs.stats_summary(i).c_str());
        }
    }

    for (size_t i = 0; i < spec->hybrid_ngram_state.size(); ++i) {
        const auto & hs = spec->hybrid_ngram_state[i];
        if (hs.n_lookups > 0 || hs.n_rounds > 0) {
            LOG_INF("statistics hybrid-ngram: seq = %zu, #lookups = %" PRIu64 ", #hits = %" PRIu64 ", #rounds = %" PRIu64
                    ", #gen tokens = %" PRIu64 ", #acc tokens = %" PRIu64 " (%.1f%%), #full spans = %" PRIu64
                    ", #poor spans = %" PRIu64 ", #cooled = %" PRIu64 ", max K = %d\n",
                    i, hs.n_lookups, hs.n_hits, hs.n_rounds, hs.n_gen, hs.n_acc,
                    hs.n_gen > 0 ? 100.0 * (double) hs.n_acc / (double) hs.n_gen : 0.0,
                    hs.n_full, hs.n_poor, hs.n_cooled, hs.max_k);
        }
    }

    if (spec->cinf.on || spec->cinf.suffix) {
        for (size_t i = 0; i < spec->hybrid_ngram_state.size(); ++i) {
            const auto & cx = spec->hybrid_ngram_state[i].cinf;
            if (cx.n_match == 0 && cx.n_sam == 0 && cx.n_scored == 0) {
                continue;
            }
            LOG_INF("statistics copy gate: seq = %zu, #matches = %" PRIu64 ", #copied = %" PRIu64 ", #automaton = %" PRIu64
                    ", max match = %d, shadow tokens = %" PRIu64 "/%" PRIu64 " (%.1f%%), drafter acc/round = %.2f\n",
                    i, cx.n_match, cx.n_copy, cx.n_sam, cx.max_len, cx.n_tok_ok, cx.n_tok_ck,
                    cx.n_tok_ck > 0 ? 100.0 * (double) cx.n_tok_ok / (double) cx.n_tok_ck : 0.0,
                    cx.model_n > 0 ? cx.model_acc / cx.model_n : 0.0);
        }
    }

    for (size_t i = 0; i < spec->copy_state.size(); ++i) {
        const auto & cs = spec->copy_state[i];
        if (cs.n_rounds > 0) {
            LOG_INF("statistics copy tail: seq = %zu, #rounds = %" PRIu64 ", #gen tokens = %" PRIu64 ", #acc tokens = %" PRIu64
                    ", #block miss = %" PRIu64 ", #poor tails = %" PRIu64 ", #cooled rounds = %" PRIu64 "\n",
                    i, cs.n_rounds, cs.n_gen, cs.n_acc, cs.n_miss_blk, cs.n_poor, cs.n_cooled);
        }
        if (cs.n_first_rounds > 0) {
            LOG_INF("statistics copy-first: seq = %zu, #rounds = %" PRIu64 ", #gen tokens = %" PRIu64 ", #acc tokens = %" PRIu64
                    ", #full spans = %" PRIu64 ", #poor spans = %" PRIu64 "\n",
                    i, cs.n_first_rounds, cs.n_first_gen, cs.n_first_acc, cs.n_first_full, cs.n_first_poor);
        }
        if (i < spec->copy_json_state.size() && spec->copy_json_state[i].n_rounds > 0) {
            const auto & js = spec->copy_json_state[i];
            LOG_INF("statistics copy-json: seq = %zu, #rounds = %" PRIu64 ", #gen tokens = %" PRIu64 ", #acc tokens = %" PRIu64
                    ", #full spans = %" PRIu64 ", #poor spans = %" PRIu64 "\n",
                    i, js.n_rounds, js.n_gen, js.n_acc, js.n_full, js.n_poor);
        }
        if (i < spec->lookconf_seq.size()) {
            const auto & ls = spec->lookconf_seq[i];
            const auto & lc = spec->lookconf;
            LOG_INF("statistics lookup confidence: seq = %zu, #lookups = %" PRIu64 ", #hits = %" PRIu64 ", #scored = %" PRIu64
                    ", #first rounds = %" PRIu64 " (%" PRIu64 " tokens), #branch rounds = %" PRIu64 " (%" PRIu64 " as spans, %" PRIu64
                    " tokens), conf 8/4/2 = %.3f/%.3f/%.3f, drafter rate = %.3f, drafter calib = %.2f\n",
                    i, ls.n_look, ls.n_hit, ls.n_scored, ls.n_first, ls.n_first_tok, ls.n_branch, ls.n_branch_span, ls.n_branch_tok,
                    ls.rates[0].value(lc.prior[0], lc.prior_n), ls.rates[1].value(lc.prior[1], lc.prior_n),
                    ls.rates[2].value(lc.prior[2], lc.prior_n), ls.drafter.value(0.6, lc.prior_n), ls.kd());
        }
        if (i < spec->rtb_seq.size()) {
            const auto & rs = spec->rtb_seq[i];
            const auto & q  = rs.ctl.r[rs.greedy ? 0 : 1];
            LOG_INF("statistics copy-first controller: seq = %zu, #copy rounds = %" PRIu64 ", #copy tokens = %" PRIu64
                    ", #acc tokens = %" PRIu64 ", #edit rounds = %" PRIu64 " (%" PRIu64 " took the edit), #cursor hits = %" PRIu64
                    ", #shadow scores = %" PRIu64 ", q1 = %.2f/%.2f/%.2f/%.2f, qn = %.3f, qe = %.2f, drafter ms/tok = %.2f\n",
                    i, rs.n_copy, rs.n_copy_tok, rs.n_copy_acc, rs.n_edit, rs.n_edit_hit, rs.n_cursor, rs.n_shadow,
                    q.first[0], q.first[1], q.first[2], q.first[3], q.next, q.edit, rs.ctl.alt_tok_ms);
            // measured verify pass by row count (EWMA ms, rounds): the cost of a span width on this card and context
            std::string by_rows;
            for (int r = 1; r <= rtb::copy_ctl::ROWS_MAX; ++r) {
                if (rs.ctl.t_n[r] > 1) {
                    char buf[48];
                    snprintf(buf, sizeof(buf), " w%d=%.1f(%d)", r, rs.ctl.t_ms[r], rs.ctl.t_n[r] - 1);
                    by_rows += buf;
                }
            }
            LOG_INF("statistics copy-first controller: seq = %zu, pass ms by verify rows:%s; drafter round ms = %.2f over %.1f rows\n",
                    i, by_rows.empty() ? " none" : by_rows.c_str(), rs.ctl.alt_round_ms, rs.ctl.alt_rows);
            if (rs.ctl.probe_on) {
                LOG_INF("statistics copy-first controller: seq = %zu, probes = %" PRIu64 " (%" PRIu64 " found a width faster), credit %.1f ms, backoff %.0fx\n",
                        i, rs.ctl.n_probe, rs.ctl.n_probe_hit, rs.ctl.probe_credit, rs.ctl.probe_factor);
            }
        }
    }

    for (const auto & impl : spec->impls) {
        std::string str_perf;
        if (impl->gen_perf) {
            std::ostringstream oss;
            oss << std::fixed << std::setprecision(3) << impl->t_begin_us / 1000.0 << ", ";
            oss << std::fixed << std::setprecision(3) << impl->t_draft_us / 1000.0 << ", ";
            oss << std::fixed << std::setprecision(3) << impl->t_accept_us / 1000.0;
            str_perf = ", dur(b,g,a) = " + oss.str() + " ms";
        } else {
            str_perf = "";
        }

        std::string str_stats;
        if (impl->n_call_accept > 0) {
            const double mean =
                1.0 + (double) impl->n_acc_tokens / (double) impl->n_call_accept;
            std::ostringstream tmp;
            tmp << std::fixed << std::setprecision(3);
            for (size_t i = 0; i < impl->n_acc_tokens_per_pos.size(); ++i) {
                if (i > 0) {
                    tmp << ", ";
                }
                tmp << (double) impl->n_acc_tokens_per_pos[i] / (double) impl->n_call_accept;
            }
            std::ostringstream oss;
            oss << std::fixed << std::setprecision(2) << mean;
            str_stats = ", #mean acc len = " + oss.str() + ", #acc rate/pos = (" + tmp.str() + ")";
        }

        SPC_TRC("statistics %16s: #calls(b,g,a) = %4zu %6zu %6zu, #gen drafts = %6zu, #acc drafts = %5zu, #gen tokens = %6zu, #acc tokens = %5zu%s%s\n",
                common_speculative_type_to_str(impl->type).c_str(),
                impl->n_call_begin, impl->n_call_draft, impl->n_call_accept,
                impl->n_gen_drafts,
                impl->n_acc_drafts,
                impl->n_gen_tokens,
                impl->n_acc_tokens,
                str_stats.c_str(),
                str_perf.c_str());
        const auto & dg = common_spec_dgate_cfg();
        if (dg.enabled) {
            size_t total_dgate = 0;
            std::string per_depth;
            for (int k = common_spec_dgate_config::MIN_SLOT; k <= common_spec_dgate_config::MAX_SLOT; ++k) {
                const size_t cnt = impl->n_dgate_stops[(size_t) k];
                total_dgate += cnt;
                if (dg.thr[(size_t) k] > 0.0f || cnt > 0) {
                    if (!per_depth.empty()) {
                        per_depth += ", ";
                    }
                    char buf[32];
                    std::snprintf(buf, sizeof(buf), "s%d=%zu", k, cnt);
                    per_depth += buf;
                }
            }
            for (int k = 1; k < common_spec_dgate_config::MAX_SLOT; ++k) {
                const size_t cnt = impl->n_dgate_post[(size_t) k];
                total_dgate += cnt;
                if (dg.stop[(size_t) k] > 0.0f || cnt > 0) {
                    if (!per_depth.empty()) {
                        per_depth += ", ";
                    }
                    char buf[32];
                    std::snprintf(buf, sizeof(buf), "stop%d=%zu", k, cnt);
                    per_depth += buf;
                }
            }
            if (total_dgate > 0 || impl->n_gen_drafts > 0) {
                LOG_INF("statistics %16s: dgate_stops = %zu / %zu drafts (%s)\n",
                        common_speculative_type_to_str(impl->type).c_str(),
                        total_dgate,
                        impl->n_gen_drafts,
                        per_depth.c_str());
            }
        } else if (impl->n_conf_stops > 0) {
            LOG_INF("statistics %16s: conf_stops = %zu / %zu drafts\n",
                    common_speculative_type_to_str(impl->type).c_str(),
                    impl->n_conf_stops,
                    impl->n_gen_drafts);
        }
        if (const auto * cc = spec_confcal()) {
            if (impl->n_gen_drafts > 0) {
                LOG_INF("statistics %16s: conf_cal %s\n", common_speculative_type_to_str(impl->type).c_str(), cc->summary().c_str());
            }
        }
        impl->print_extra_stats();
    }
}

std::vector<int32_t> common_speculative_row_budget(const std::vector<int32_t> & requested,
        const std::vector<int32_t> & retained, int32_t capacity, size_t first,
        const std::vector<std::vector<double>> & acceptance) {
    GGML_ASSERT(requested.size() == retained.size());
    GGML_ASSERT(acceptance.empty() || acceptance.size() == requested.size());
    std::vector<int32_t> budget(requested.size(), -1);
    if (requested.empty()) {
        return budget;
    }
    if (requested.size() == 1 || capacity <= 0) {
        for (size_t i = 0; i < requested.size(); ++i) {
            budget[i] = retained[i] >= 0 ? retained[i] : std::max(0, requested[i]);
        }
        return budget;
    }
    first %= requested.size();
    // A replay made in the solo path can exceed the shared budget. Serve it alone without truncation.
    if (retained[first] >= capacity) {
        budget[first] = retained[first];
        return budget;
    }
    int32_t left = capacity;
    for (size_t k = 0; k < requested.size(); ++k) {
        const size_t i = (first + k) % requested.size();
        const int32_t rows = retained[i] >= 0 ? retained[i] : 0;
        if (rows < left) {
            budget[i] = rows;
            left -= rows + 1;
        }
    }
    while (left > 0) {
        size_t best = requested.size();
        double best_value = -1.0;
        for (size_t k = 0; k < requested.size(); ++k) {
            const size_t i = (first + k) % requested.size();
            if (budget[i] < 0 || retained[i] >= 0 || budget[i] >= requested[i]) {
                continue;
            }
            double value = 1.0;
            for (int32_t d = 0; d <= budget[i]; ++d) {
                const double p = !acceptance.empty() && (size_t) d < acceptance[i].size() ? acceptance[i][d] : 0.85;
                value *= std::isfinite(p) ? std::max(0.0, std::min(1.0, p)) : 0.85;
            }
            if (value > best_value || (value == best_value && best < requested.size() && budget[i] < budget[best])) {
                best = i;
                best_value = value;
            }
        }
        if (best == requested.size() || best_value <= 0.0) {
            break;
        }
        ++budget[best];
        --left;
    }
    return budget;
}
