#include "spec-defaults.h"
#include "spec-pipestop.h"
#include "spec-row-cost.h"
#include "speculative-copy.h"
#include "../src/llama-compact-draft-moe.h"
#include "speculative-copy-snap.h"
#include "speculative-chain.h"
#include "speculative-lookconf.h"
#include "speculative-inkdepth.h"
#include "speculative-inkdepth-mu.h"

#include "arch-defaults.h"
#include "preset.h"
#include "fit.h"

#include "common.h"
#include "ggml-cpp.h"
#include "ggml-defaults.h"
#include "llama.h"
#include "log.h"
#include "speculative.h"
#include "../src/llama-ext.h"

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <system_error>
#include <vector>

// one row per model family, keyed by general.architecture and whether the model has an MTP head
static const common_speculative_family_default common_speculative_family_defaults[] = {
    // Qwen3.8 (qwen35) with the built-in MTP head: the production settings
    // (--spec-type draft-mtp-adaptive --spec-draft-n-max 4 --spec-draft-n-min-adaptive 3 --spec-draft-p-min 0,
    //  vocab map auto). The draft KV types stay unset on purpose: the resolver in common_base_params_to_speculative
    //  picks DSJ (draft on the trunk's SJ-KVaRN regions + the RM24H shortlist) or tq5_0/turbo4 over a SJ-KVaRN trunk;
    //  DSJ needs -ctkd/-ctvd unset (an explicit draft type or vocab map turned it off in the 11-19 loss). The report
    //  (common/arch-defaults.cpp) prints the resolved draft KV.
    // Drafters that ship as a separate file beside the model (Inkling 2 DSpark) are rows of the arch table
    // (common/arch-defaults.cpp, "spec"), applied by common_speculative_apply_file_default below.
    { "qwen35",   true, "MTP drafter", COMMON_SPECULATIVE_TYPE_DRAFT_MTP_ADAPTIVE, 4, 3, 0.0f, "auto" },
    { "qwen4exp", true, "MTP drafter", COMMON_SPECULATIVE_TYPE_DRAFT_MTP_ADAPTIVE, 4, 3, 0.0f, "auto" },
    // Qwen 3.6 MoE: 3 fixed drafts (the depth cannot move) and no draft list; only the plain start (qwen36_plain below)
    { "qwen35moe", true, "MTP drafter", COMMON_SPECULATIVE_TYPE_DRAFT_MTP_ADAPTIVE, 3, 3, 0.0f, "none" },
    // NemoChonk (Mistral 5): MTP depth 3, no vocab map (no built-in shortlist for its 262,144-token vocabulary); ungated, see M5-PORT.md
    { "nemochonk", true, "MTP drafter", COMMON_SPECULATIVE_TYPE_DRAFT_MTP_ADAPTIVE, 3, 2, 0.0f, "" },
};

// any other architecture with an MTP head whose builder has the MTP graph and no defaults row of its own (chosen by structure;
// one slot, a 24 GB-class card and a passing memory estimate only; LLAMA_DEFAULTS=legacy: off)
static const common_speculative_family_default common_speculative_base_default =
    { "", true, "MTP drafter", COMMON_SPECULATIVE_TYPE_DRAFT_MTP_ADAPTIVE, 3, 2, 0.0f, "" };

const common_speculative_family_default * common_speculative_family_default_find(const std::string & arch, uint32_t n_nextn) {
    const bool byname = llama_arch_byname();
    for (const auto & row : common_speculative_family_defaults) {
        if (byname && arch == row.arch && (n_nextn > 0) == row.mtp_head) {
            return &row;
        }
    }
    // a row keeps its own drafting decision
    const auto rowed = byname ? common_arch_table_names() : std::vector<std::string>();
    if (n_nextn > 0 && !ggml_defaults_legacy() && std::find(rowed.begin(), rowed.end(), arch) == rowed.end() &&
            llama_arch_mtp_graph_takes(arch, n_nextn)) {
        return &common_speculative_base_default;
    }
    return nullptr;
}

std::string common_speculative_family_defaults_str() {
    std::string result;
    for (const auto & row : common_speculative_family_defaults) {
        if (!result.empty()) {
            result += ", ";
        }
        result += string_format("%s%s: %s", row.arch, row.mtp_head ? " with an MTP head" : "",
                common_speculative_type_to_str(row.type).c_str());
        if (std::string(row.arch) == "qwen35moe") {
            result += " (only a plain start on one GPU of 24 GB or more with the default KV cache, -c with 2 to 4 users, "
                "at most 262144 tokens, no vision)";
        }
    }
    return result;
}

// the drafting was chosen explicitly (or inferred from a draft model), the family default must not apply
static bool common_speculative_family_default_allowed(const common_params_speculative & spec) {
    if (spec.user_set & COMMON_PARAMS_SPECULATIVE_USER_TYPE) {
        return false;
    }
    if (spec.types != std::vector<enum common_speculative_type>{ COMMON_SPECULATIVE_TYPE_NONE }) {
        return false;
    }
    return !spec.has_dft() && !spec.draft.eagle3 && !spec.draft.dflash;
}

static constexpr size_t k_nemochonk_mtp_small_gpu_mib = 13312; // > 12 GiB (12288 MiB), safely below 16 GiB

bool common_speculative_family_default_skip_small_gpu(
        const common_params_speculative & spec,
        const std::string & arch,
        uint32_t n_nextn,
        size_t min_gpu_mib) {
    if (ggml_defaults_legacy() || !llama_arch_byname() || arch != "nemochonk" || n_nextn == 0) {
        return false;
    }
    if (!common_speculative_family_default_allowed(spec)) {
        return false;
    }
    if (spec.user_set & (COMMON_PARAMS_SPECULATIVE_USER_DRAFT_N_MAX |
                         COMMON_PARAMS_SPECULATIVE_USER_DRAFT_N_MIN_ADAPTIVE)) {
        return false;
    }
    if (min_gpu_mib == 0 || min_gpu_mib > k_nemochonk_mtp_small_gpu_mib) {
        return false;
    }
    // 8 to 12 GB cards skip MTP by default. LLAMA_COMPACT_MOE_DRAFTER=1 or auto (off when unset) keeps it on 10-12 GB
    // cards: the compact drafter needs ~0.35-0.40 GiB instead of ~1.98 GiB from the trunk expert cache. 8 GB cards
    // (< 9,000 MiB) skip MTP in every case.
    if (llama_compact_draft_moe_gpu_eligible(min_gpu_mib) &&
            llama_compact_draft_moe_env_mode() != llama_compact_draft_moe_mode::OFF) {
        return false;
    }
    return true;
}

const common_speculative_family_default * common_speculative_apply_family_default(
        common_params_speculative & spec, const std::string & arch, uint32_t n_nextn) {
    if (!common_speculative_family_default_allowed(spec)) {
        return nullptr;
    }

    const common_speculative_family_default * row = common_speculative_family_default_find(arch, n_nextn);
    if (row == nullptr) {
        return nullptr;
    }

    const bool user_n_max          = spec.user_set & COMMON_PARAMS_SPECULATIVE_USER_DRAFT_N_MAX;
    const bool user_n_min_adaptive = spec.user_set & COMMON_PARAMS_SPECULATIVE_USER_DRAFT_N_MIN_ADAPTIVE;

    const std::string name = llama_arch_byname() ? arch : std::string(); // the by-name depth rules below

    int32_t n_max = user_n_max ? spec.draft.n_max : row->n_max;
    // the confidence stop needs its deeper cap: by name, or because the structural base set the stop for this model's shape
    if (!user_n_max && common_q4s_pipestop::cfg().on && (name == "qwen4exp" || name == "qwen35" ||
            (common_arch_base_enabled(arch) && common_arch_env_by_table("LLAMA_Q4S_PIPESTOP")))) {
        n_max = common_q4s_pipestop::cfg().n_max_default;
    }
    int32_t n_max_solo = 0;
    if (!user_n_max && llama_arch_byname() && common_spec_row_cost::applies((int) n_nextn)) {
        n_max_solo = n_max;
        n_max = name == "qwen4exp" ? 6 : 7; // LLAMA_SPEC_ROW_COST finds the depth below that itself; the chained graph of qwen4exp holds 6
    }
    if (!user_n_max && name == "nemochonk" && common_spec_chain_config::default_enabled_for_arch(name)) {
        n_max = std::max(n_max, common_spec_chain_config::from_env(/*default_on=*/true).max_total_drafts);
    }
    if (!user_n_max && user_n_min_adaptive) {
        n_max = std::max(n_max, spec.draft.n_min_adaptive);
    }
    if (n_max < 1) {
        // an explicit --spec-draft-n-max 0 asks for no drafting
        return nullptr;
    }

    // same list as --spec-type <type> gives: the handler appends to the default { none }
    spec.types.push_back(row->type);

    spec.draft.n_max          = n_max;
    spec.draft.n_max_solo     = n_max_solo > 0 && user_n_min_adaptive ? std::max(n_max_solo, spec.draft.n_min_adaptive) : n_max_solo;
    spec.draft.n_min_adaptive = user_n_min_adaptive ? spec.draft.n_min_adaptive : std::min(row->n_min_adaptive, n_max);

    if (!(spec.user_set & COMMON_PARAMS_SPECULATIVE_USER_DRAFT_P_MIN)) {
        spec.draft.p_min = row->p_min;
    }
    if (!(spec.user_set & COMMON_PARAMS_SPECULATIVE_USER_DRAFT_VOCAB_MAP)) {
        // the structural base: the base drafter looks for a draft word list ("auto"); without a list the full head stays
        spec.draft.vocab_map = row == &common_speculative_base_default && common_arch_base_enabled(arch) ? "auto" : row->vocab_map;
    }

    return row;
}

static uint32_t spec_gguf_get_uint(const gguf_context * ctx, const std::string & key) {
    const int64_t id = gguf_find_key(ctx, key.c_str());
    if (id < 0) {
        return 0;
    }
    switch (gguf_get_kv_type(ctx, id)) {
        case GGUF_TYPE_UINT16: return gguf_get_val_u16(ctx, id);
        case GGUF_TYPE_UINT32: return gguf_get_val_u32(ctx, id);
        case GGUF_TYPE_INT32:  return (uint32_t) std::max(0, gguf_get_val_i32(ctx, id));
        default:               return 0;
    }
}

// general.architecture and the number of MTP (nextn) layers of a GGUF model, header only (no tensor data)
// n_nextn is 0 when the MTP block is declared but its tensors are not in the model files (e.g. a head shipped as a
// separate sidecar), so that the family default never asks the loader for tensors that are not there
struct spec_target_meta_info {
    uint32_t n_embd         = 0;
    uint32_t n_block        = 0;
    bool     has_expert_key = false;
    uint32_t n_expert       = 0;
};

static bool common_speculative_read_arch_nextn(
        const std::string & path,
        std::string & arch,
        uint32_t & n_nextn,
        spec_target_meta_info * out_info = nullptr) {
    gguf_context_ptr ctx(llama_model_load_metadata(path.c_str()));
    if (!ctx) {
        return false;
    }

    const int64_t arch_id = gguf_find_key(ctx.get(), "general.architecture");
    if (arch_id < 0 || gguf_get_kv_type(ctx.get(), arch_id) != GGUF_TYPE_STRING) {
        return false;
    }

    const std::string file_arch = gguf_get_val_str(ctx.get(), arch_id);
    n_nextn = spec_gguf_get_uint(ctx.get(), file_arch + ".nextn_predict_layers");
    // drafter values: the defaults family only at its measured shape; keys are read under the name in the file
    arch = common_arch_memory_family(file_arch, common_arch_family_of_header(ctx.get(), file_arch),
            spec_gguf_get_uint(ctx.get(), file_arch + ".block_count"), n_nextn,
            spec_gguf_get_uint(ctx.get(), file_arch + ".embedding_length"));
    if (out_info != nullptr) {
        *out_info = {};
        out_info->n_embd  = spec_gguf_get_uint(ctx.get(), file_arch + ".embedding_length");
        out_info->n_block = spec_gguf_get_uint(ctx.get(), file_arch + ".block_count");
        const int64_t exp_id = gguf_find_key(ctx.get(), (file_arch + ".expert_count").c_str());
        if (exp_id >= 0) {
            out_info->has_expert_key = true;
            out_info->n_expert       = spec_gguf_get_uint(ctx.get(), file_arch + ".expert_count");
        }
    }
    if (n_nextn == 0) {
        return true;
    }

    // Synthetic metadata-only contexts (e.g. native safetensors directories) do not populate GGUF tensor tables;
    // their importer already verifies MTP tensor presence before setting nextn_predict_layers.
    if (gguf_get_n_tensors(ctx.get()) == 0) {
        return true;
    }

    // the MTP blocks are the last ones: look for the eh_proj of the last block, in every split
    const uint32_t n_block = spec_gguf_get_uint(ctx.get(), file_arch + ".block_count");
    const std::string name = "blk." + std::to_string(n_block > 0 ? n_block - 1 : 0) + ".nextn.eh_proj.weight";

    bool found = gguf_find_tensor(ctx.get(), name.c_str()) >= 0;

    const uint32_t n_split = spec_gguf_get_uint(ctx.get(), "split.count");
    if (!found && n_split > 1) {
        gguf_init_params gguf_params = { /*.no_alloc =*/ true, /*.ctx =*/ nullptr };
        std::vector<char> prefix(path.size() + 64);
        if (llama_split_prefix(prefix.data(), prefix.size(), path.c_str(), 0, (int32_t) n_split) > 0) {
            std::vector<char> split_path(path.size() + 64);
            for (uint32_t i = 1; i < n_split && !found; ++i) {
                if (llama_split_path(split_path.data(), split_path.size(), prefix.data(), (int32_t) i, (int32_t) n_split) <= 0) {
                    break;
                }
                gguf_context_ptr ctx_split(gguf_init_from_file(split_path.data(), gguf_params));
                found = ctx_split && gguf_find_tensor(ctx_split.get(), name.c_str()) >= 0;
            }
        }
    }

    if (!found) {
        LOG_INF("speculative: %s declares %u MTP layer(s) but the model files hold no MTP tensors ('%s')\n",
                arch.c_str(), n_nextn, name.c_str());
        n_nextn = 0;
    }

    return true;
}

void common_speculative_apply_mtp_sampling_default(common_params & params) {
    const auto & types = params.speculative.types;
    const bool mtp = std::find(types.begin(), types.end(), COMMON_SPECULATIVE_TYPE_DRAFT_MTP) != types.end() ||
                     std::find(types.begin(), types.end(), COMMON_SPECULATIVE_TYPE_DRAFT_MTP_ADAPTIVE) != types.end();
    // INKSPEC2: the DSpark drafter samples its draft (q), so the same mode-biased accept applies to it (as with MTP)
    const bool dspark = std::find(types.begin(), types.end(), COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK) != types.end();
    if ((mtp || dspark) && !params.sampling.spec_lossy_explicit && !params.sampling.spec_lossy) {
        params.sampling.spec_lossy = true;
        LOG_INF("FYI: mode-biased MTP (--spec-mb-mtp) is on by default with %s drafting. "
                "To turn it off: --no-spec-mb-mtp\n", mtp ? "MTP" : "DSpark");
    }
}

void common_speculative_apply_dspark_default(common_params & params) {
    auto & spec = params.speculative;
    if (spec.draft.dspark_adaptive || spec.draft.dspark_n_max_prev > 0 ||
            std::find(spec.types.begin(), spec.types.end(), COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK) == spec.types.end()) {
        return;
    }
    // INKSPEC2 (3090 screen 11-22): with mb on, the Inkling DSpark drafter is fastest at fixed depth 4 (adaptive 3..5
    // and fixed 5/6 were slower). LLAMA_DSPARK_MB_DEPTH=N picks the depth (0 = keep n_max as before, the kill switch),
    // LLAMA_DSPARK_ADAPT=1 drafts at the adaptive depth 3..5 instead. A draft GGUF without the Markov head (not the
    // Inkling DSpark) keeps its depth.
    const char * ed = getenv("LLAMA_DSPARK_MB_DEPTH");
    const int    depth = ed ? atoi(ed) : 4;
    const char * ea = getenv("LLAMA_DSPARK_ADAPT");
    const bool   adapt = ea && atoi(ea) != 0;
    if (!spec.draft.mparams.path.empty()) {
        gguf_context_ptr ctx(llama_model_load_metadata(spec.draft.mparams.path.c_str()));
        if (ctx && gguf_find_key(ctx.get(), "dflash.dspark.markov_rank") < 0) {
            return;
        }
    }
    if (params.sampling.spec_lossy &&
            !(spec.user_set & (COMMON_PARAMS_SPECULATIVE_USER_DRAFT_N_MAX | COMMON_PARAMS_SPECULATIVE_USER_DRAFT_N_MIN_ADAPTIVE))) {
        if (adapt) {
            spec.draft.dspark_adaptive   = true;
            spec.draft.dspark_n_max_prev = spec.draft.n_max;
            spec.draft.n_max             = 5;
            spec.draft.n_min_adaptive    = 3;
        } else if (depth > 0) {
            spec.draft.dspark_n_max_prev = spec.draft.n_max;
            spec.draft.n_max             = depth;
            // INKDEPTH (LLAMA_INKDEPTH=0 = off): walk up to LLAMA_INKDEPTH_MAX slots and keep the best tokens/ms prefix
            // per round; `depth` stays the fixed depth for rounds where several sequences draft
            if (common_inkdepth::cfg().on && common_inkdepth::cfg().max_depth > depth) {
                spec.draft.dspark_inkdepth_legacy = depth;
                spec.draft.n_max                  = common_inkdepth::cfg().max_depth;
            }
            // INKDEPTH_MU_B (LLAMA_INKDEPTH_MU_B=1, MU4X lever b; ignored while cand's LLAMA_INKDEPTH_MU=1 is on): rounds
            // with several drafting seqs walk W slots and keep `depth` slots per seq on average, moved between seqs by
            // expected accept; `depth` stays the one-seq depth
            if (common_inkdepth_mu::cfg().on && common_inkdepth::env_i("LLAMA_INKDEPTH_MU", 0) == 0 &&
                common_inkdepth_mu::walk_for(depth) > depth) {
                spec.draft.dspark_inkdepth_legacy = depth;
                spec.draft.n_max                  = std::max(spec.draft.n_max, common_inkdepth_mu::walk_for(depth));
            }
        }
    } else if (spec.user_set & COMMON_PARAMS_SPECULATIVE_USER_DRAFT_N_MIN_ADAPTIVE) {
        spec.draft.dspark_adaptive = true; // an explicit adaptive floor asks for the adaptive depth
    }
    if (common_inkdepth::cfg().on && spec.draft.dspark_inkdepth_legacy == 0) {
        LOG_WRN("speculative: LLAMA_INKDEPTH=1 not engaged (needs mode-biased DSpark, no --spec-draft-n-max/adaptive, "
                "LLAMA_DSPARK_MB_DEPTH > 0 and LLAMA_INKDEPTH_MAX > it): fixed depth\n");
    }
}

// fork DEFPATH (SPECROW): an arch whose drafter ships as a file beside the model (the arch table's "spec" row, e.g.
// inkling2: DSpark, -ngld 99 -ubd 64, draft KV F16 explicit). Only when no drafting was chosen, the file is there, the
// whole model is on the GPU and the smallest used GPU is at least min_gpu_mib (on small cards the drafter's VRAM
// comes out of the expert cache and measured slower). LLAMA_ARCH_DEFAULTS=0 or --spec-type none: no drafter.
static ggml_type spec_kv_type_from_name(const std::string & name) {
    for (int t = 0; t < GGML_TYPE_COUNT; ++t) {
        const char * n = ggml_type_name((ggml_type) t);
        if (n && name == n) {
            return (ggml_type) t;
        }
    }
    return GGML_TYPE_COUNT;
}

static void common_speculative_apply_file_default(common_params & params, const std::string & arch) {
    auto & spec = params.speculative;
    common_arch_spec_default row;
    if (!common_arch_spec_default_get(arch, row) || !row.preset.empty()) {
        return; // a preset row is applied by arg.cpp under its card preset only
    }
    const auto type = common_speculative_type_from_name(row.type);
    if (type == COMMON_SPECULATIVE_TYPE_COUNT) {
        LOG_WRN("speculative: arch table drafter type '%s' for %s is unknown, no drafter\n", row.type.c_str(), arch.c_str());
        return;
    }
    // NANBEIGE auto drafter (Jake 12-10): a row with a kill switch is off with <kill_env>=0; a single-slot row only at -np 1
    if (row.plain_only && !params.card_preset.empty()) {
        return; // a card preset names its own drafter, or none
    }
    if (common_arch_spec_default_killed(row)) {
        if (row.opt_in && (row.kill_env.empty() || !getenv(row.kill_env.c_str()))) {
            return; // not asked for: nothing to say
        }
        LOG_INF("speculative: %s drafter %s not applied: %s=0 (drafting off)\n", arch.c_str(), row.model.c_str(), row.kill_env.c_str());
        return;
    }
    if (row.same_shape && !common_arch_model_matches_shape(arch, params.model.path)) {
        LOG_INF("speculative: %s drafter %s not applied: the model is not the size the table row was measured on "
                "(pass -md <file> for its own drafter)\n", arch.c_str(), row.model.c_str());
        return;
    }
    const std::string file = common_arch_spec_default_file(row, params.model.path);
    const size_t min_mib = common_arch_min_gpu_total_mib(params);
    const char * why_not = nullptr;
    if (!file.empty() && common_arch_spec_default_needs_one_slot(row, params)) {
        LOG_INF("speculative: %s drafter %s not applied: -np %d > 1%s (one-slot default; drafting off)\n", arch.c_str(),
                row.model.c_str(), params.n_parallel, row.single_slot ? "" : " with -sm tensor");
        return;
    }
    if (file.empty()) {
        std::string names = row.model;
        for (const auto & alt : row.model_alt) {
            names += ", " + alt;
        }
        const std::string dir = std::filesystem::path(params.model.path).parent_path().string();
        LOG_INF("speculative: no %s drafter file found next to the model (looked in %s for %s): drafting is off; put the "
                "drafter file there or pass -md <file>\n", arch.c_str(), dir.empty() ? "." : dir.c_str(), names.c_str());
        return;
    } else if (params.n_gpu_layers == 0 || params.n_cpu_moe_auto ||
            (!params.tensor_buft_overrides.empty() && params.tensor_buft_overrides[0].pattern != nullptr)) {
        // (arg.cpp pads tensor_buft_overrides with null entries for the fit: only a real pattern counts)
        why_not = "the model is not fully on the GPU (-ngl 0, --cpu-moe or -ot)";
    } else if (min_mib < row.min_gpu_mib) {
        why_not = "the card is below the drafter's card line";
    }
    if (why_not) {
        LOG_INF("speculative: %s drafter %s not applied: %s (%s)\n", arch.c_str(), row.model.c_str(), why_not, row.why.c_str());
        return;
    }
    spec.draft.mparams.path    = file;
    spec.draft.mparams.hf_file = file;
    spec.types.push_back(type);
    spec.auto_file_default = true;
    if (row.ngl != -1 && spec.draft.n_gpu_layers == -1) {
        spec.draft.n_gpu_layers = row.ngl;
    }
    if (row.ubatch > 0 && spec.draft.n_ubatch < 0) {
        spec.draft.n_ubatch = row.ubatch;
    }
    // explicit draft KV (not inherited from the trunk); LLAMA_DSPARK_DRAFT_SJKVARN=1 keeps its opt-in path
    const char * dsj = getenv("LLAMA_DSPARK_DRAFT_SJKVARN");
    if (!(dsj && *dsj && atoi(dsj) != 0) && !spec.draft.sj_kvarn_explicit) {
        if (!row.type_k.empty() && spec.draft.cache_type_k == GGML_TYPE_COUNT) {
            spec.draft.cache_type_k     = spec_kv_type_from_name(row.type_k);
            spec.draft.cache_type_k_row = true;
        }
        if (!row.type_v.empty() && spec.draft.cache_type_v == GGML_TYPE_COUNT) {
            spec.draft.cache_type_v = spec_kv_type_from_name(row.type_v);
        }
    }
    common_speculative_apply_mtp_sampling_default(params);
    common_speculative_apply_dspark_default(params);
    LOG_INF("speculative: %s on by default for %s (arch table): %s, -ngld %d -ubd %d, draft KV %s/%s, n-max %d; "
            "--spec-type none or LLAMA_ARCH_DEFAULTS=0 disables\n", file.c_str(), arch.c_str(), row.type.c_str(),
            spec.draft.n_gpu_layers, spec.draft.n_ubatch,
            spec.draft.cache_type_k == GGML_TYPE_COUNT ? "trunk" : ggml_type_name(spec.draft.cache_type_k),
            spec.draft.cache_type_v == GGML_TYPE_COUNT ? "trunk" : ggml_type_name(spec.draft.cache_type_v), spec.draft.n_max);
}

static bool spec_is_embedding_mode(const common_params & params);


// A card preset whose arch row names a file drafter (24dense: DSpine b16 beside the model, opt-in with
// LLAMA_DSPINE_DEFAULT=1) swaps the preset's own drafter (the built-in MTP head) for it at one slot. Called by arg.cpp after the preset values are in place; `given`
// tells which flags the user set (flag or env). Any explicit drafter choice, <kill_env>=0 (opt-in row: unless =1), LLAMA_ARCH_DEFAULTS=0, a
// missing file or a card below the row's line keeps the preset's drafter. Explicit --fit, -ctkd/-ctvd and
// --[no-]spec-mb-mtp are kept.
bool common_speculative_apply_preset_file_default(common_params & params, const std::function<bool(const std::string &)> & given) {
    auto & spec = params.speculative;
    if (params.card_preset.empty() || params.n_parallel != 1 || params.model.path.empty()) {
        return false;
    }
    for (const char * key : { "--spec-type", "--spec-draft-model", "--spec-draft-hf", "--spec-draft-n-max", "--spec-draft-n-min",
                              "--spec-draft-n-min-adaptive", "--spec-draft-p-min", "--spec-draft-sampling", "--spec-chain" }) {
        if (given(key)) {
            return false; // the user tuned the drafting: keep it
        }
    }
    if (spec.has_dft() || spec.draft.eagle3 || spec.draft.dflash) {
        return false;
    }
    std::string arch;
    uint32_t n_nextn = 0;
    if (!common_speculative_read_arch_nextn(params.model.path, arch, n_nextn)) {
        return false;
    }
    common_arch_spec_default row;
    if (!common_arch_spec_default_get(arch, row) || row.preset != params.card_preset) {
        return false;
    }
    const auto type = common_speculative_type_from_name(row.type);
    if (type == COMMON_SPECULATIVE_TYPE_COUNT) {
        LOG_WRN("speculative: arch table drafter type '%s' for %s is unknown, preset drafter kept\n", row.type.c_str(), arch.c_str());
        return false;
    }
    const std::string file = common_arch_spec_default_file(row, params.model.path);
    std::string why_not;
    if (common_arch_spec_default_killed(row)) {
        why_not = row.opt_in ? "opt-in, " + row.kill_env + "=1 turns it on" : "turned off by env";
    } else if (file.empty()) {
        why_not = "the drafter file is not beside the model";
    } else if (common_arch_min_gpu_total_mib(params) < row.min_gpu_mib) {
        why_not = "the card is below the drafter's card line";
    }
    if (!why_not.empty()) {
        LOG_INF("card preset %s: drafter %s not applied: %s; the preset's own drafter is used\n",
                params.card_preset.c_str(), row.model.c_str(), why_not.c_str());
        return false;
    }
    spec.types                 = { type };
    spec.draft.mparams.path    = file;
    spec.draft.mparams.hf_file = file;
    if (row.ngl != -1 && !given("--spec-draft-ngl")) {
        spec.draft.n_gpu_layers = row.ngl;
    }
    if (row.n_max >= 0) {
        spec.draft.n_max = row.n_max;
    }
    if (row.n_min >= 0) {
        spec.draft.n_min = row.n_min;
    }
    if (row.p_min >= 0.0f) {
        spec.draft.p_min = row.p_min;
    }
    if (!row.sampling.empty()) {
        spec.draft.probabilistic = row.sampling == "probabilistic";
    }
    if (row.mb_mtp != -1 && !params.sampling.spec_lossy_explicit) {
        params.sampling.spec_lossy = row.mb_mtp == 1;
    }
    if (!row.type_k.empty() && !given("--spec-draft-type-k")) {
        spec.draft.cache_type_k     = spec_kv_type_from_name(row.type_k);
        spec.draft.cache_type_k_row = true;
    }
    if (!row.type_v.empty() && !given("--spec-draft-type-v")) {
        spec.draft.cache_type_v = spec_kv_type_from_name(row.type_v);
    }
    if (!row.fit.empty() && !given("--fit")) {
        params.fit_params = row.fit != "off";
    }
    LOG_INF("card preset %s: %s on by default (arch table): %s, n-max %d, n-min %d, p-min %g, sampling %s, mb %s, "
            "draft KV %s/%s, fit %s; %s=%s\n", params.card_preset.c_str(), file.c_str(), row.type.c_str(),
            spec.draft.n_max, spec.draft.n_min, (double) spec.draft.p_min, spec.draft.probabilistic ? "probabilistic" : "greedy",
            params.sampling.spec_lossy ? "on" : "off",
            spec.draft.cache_type_k == GGML_TYPE_COUNT ? "trunk" : ggml_type_name(spec.draft.cache_type_k),
            spec.draft.cache_type_v == GGML_TYPE_COUNT ? "trunk" : ggml_type_name(spec.draft.cache_type_v),
            params.fit_params ? "on" : "off", row.kill_env.c_str(), row.opt_in ? "1 (opt-in; unset keeps the MTP head)" : "0 keeps the MTP head");
    return true;
}

static bool spec_env_is_off(const char * name) {
    const char * e = std::getenv(name);
    if (e == nullptr || e[0] == '\0') {
        return false;
    }
    std::string v(e);
    std::transform(v.begin(), v.end(), v.begin(), [](unsigned char c) { return (char) std::tolower(c); });
    return v == "0" || v == "off" || v == "false" || v == "no";
}

static bool spec_env_is_on(const char * name) {
    const char * e = std::getenv(name);
    return e != nullptr && e[0] != '\0' && !spec_env_is_off(name);
}

static bool spec_is_embedding_mode(const common_params & params) {
    return params.embedding ||
           (params.pooling_type != LLAMA_POOLING_TYPE_UNSPECIFIED && params.pooling_type != LLAMA_POOLING_TYPE_NONE);
}

void common_dflash_w78_default(const common_params & params) {
    if ((params.speculative.draft.dflash || std::find(params.speculative.types.begin(), params.speculative.types.end(),
                COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH) != params.speculative.types.end()) &&
            common_get_env("GGML_SJKVARN_COMPACT_W78").empty()) {
        common_set_env("GGML_SJKVARN_COMPACT_W78", "1");
        LOG_INF("draft-dflash: GGML_SJKVARN_COMPACT_W78=1 (verify widths 7/8 on the compact tile)\n");
    }
}

void common_qwen4_dflash2_runtime_defaults(common_params & params) {
    const bool want_tune = params.speculative.auto_qwen4_dflash2 || params.speculative.draft.dflash2_tune;
    params.speculative.draft.dflash2_tune = false;
    common_dflash_w78_default(params);
    if (!want_tune) {
        return;
    }
    if (params.speculative.draft.dflash2_glimmer_tune) {
        if (spec_env_is_off("LLAMA_GLIMMER_DFLASH2_TUNE")) {
            params.speculative.draft.dflash2_glimmer_tune = false;
            LOG_INF("speculative: Muse Glimmer DFlash 2 tuning defaults disabled (LLAMA_GLIMMER_DFLASH2_TUNE=0)\n");
            return;
        }
        params.speculative.draft.dflash2_tune = true;
        LOG_INF("speculative: Muse Glimmer DFlash 2 tuning defaults active (tscale=%.2f, cost_ema=%s, nucleus=%s, pipe=%s, lattice=%s)\n",
                (double) params.speculative.draft.draft_temp_scale,
                params.speculative.draft.cost_ema ? "on" : "off",
                std::getenv("LLAMA_DSPINE_NUCLEUS") ? std::getenv("LLAMA_DSPINE_NUCLEUS") : "1",
                std::getenv("LLAMA_DSPINE_PIPE") ? std::getenv("LLAMA_DSPINE_PIPE") : "1",
                std::getenv("LLAMA_SPEC_LATTICE_PLAN") ? std::getenv("LLAMA_SPEC_LATTICE_PLAN") : "1");
        return;
    }
    if (spec_env_is_off("LLAMA_QWEN4_DFLASH2_TUNE")) {
        LOG_INF("speculative: Qwen4 DFlash 2 tuning defaults disabled (LLAMA_QWEN4_DFLASH2_TUNE=0)\n");
        return;
    }
    params.speculative.draft.dflash2_tune = true;
    auto eff_str = [](const char * name, const char * def, bool respect_arch_table) -> std::string {
        const char * e = std::getenv(name);
        if (e != nullptr && e[0] != '\0' && (!respect_arch_table || common_arch_defaults_env_is_user(name))) {
            return e;
        }
        return def;
    };
    LOG_INF("speculative: Qwen4 DFlash 2 tuning defaults active (nucleus=%s, pipe=%s, lattice=%s, copy-first-min=%s, "
            "copy-first-start=%s, copy-json-min=%s; LLAMA_QWEN4_DFLASH2_TUNE=0 disables)\n",
            eff_str("LLAMA_DSPINE_NUCLEUS",        "1",  false).c_str(),
            eff_str("LLAMA_DSPINE_PIPE",           "1",  false).c_str(),
            eff_str("LLAMA_SPEC_LATTICE_PLAN",     "1",  false).c_str(),
            eff_str("LLAMA_SPEC_COPY_FIRST_MIN",   "16", true).c_str(),
            eff_str("LLAMA_SPEC_COPY_FIRST_START", "4",  true).c_str(),
            eff_str("LLAMA_SPEC_COPY_JSON_MIN",    "16", false).c_str());
}

bool common_speculative_qwen4_dflash2_killed() {
    return spec_env_is_off("LLAMA_QWEN4_DFLASH2");
}

static bool spec_is_valid_dflash2_gguf(
        const std::string & path,
        int32_t * out_block_size,
        const spec_target_meta_info * target_info = nullptr) {
    gguf_context_ptr ctx(llama_model_load_metadata(path.c_str()));
    if (!ctx) {
        return false;
    }
    const int64_t arch_id = gguf_find_key(ctx.get(), "general.architecture");
    if (arch_id < 0 || gguf_get_kv_type(ctx.get(), arch_id) != GGUF_TYPE_STRING) {
        return false;
    }
    if (std::string(gguf_get_val_str(ctx.get(), arch_id)) != "dflash") {
        return false;
    }
    if (spec_gguf_get_uint(ctx.get(), "dflash.selector_top_k") == 0) {
        return false;
    }
    if (gguf_find_tensor(ctx.get(), "markov_w1.weight") >= 0) {
        return false;
    }
    const int64_t tl_id = gguf_find_key(ctx.get(), "dflash.target_layers");
    if (tl_id < 0 || gguf_get_kv_type(ctx.get(), tl_id) != GGUF_TYPE_ARRAY) {
        return false;
    }
    const size_t n_tl = gguf_get_arr_n(ctx.get(), tl_id);
    const gguf_type et = gguf_get_arr_type(ctx.get(), tl_id);
    if (n_tl == 0 || (et != GGUF_TYPE_UINT32 && et != GGUF_TYPE_INT32)) {
        return false;
    }
    const uint32_t df_trunk_layers = target_info != nullptr ? target_info->n_block : 0;
    for (size_t k = 0; k < n_tl; ++k) {
        const int64_t lid = (et == GGUF_TYPE_UINT32)
            ? (int64_t) static_cast<const uint32_t *>(gguf_get_arr_data(ctx.get(), tl_id))[k]
            : (int64_t) static_cast<const int32_t *>(gguf_get_arr_data(ctx.get(), tl_id))[k];
        if (lid < 0 || (df_trunk_layers > 0 && (uint64_t) lid > df_trunk_layers)) {
            return false;
        }
    }
    if (target_info != nullptr) {
        const uint32_t df_embd = spec_gguf_get_uint(ctx.get(), "dflash.embedding_length");
        if (target_info->n_embd > 0 && (df_embd == 0 || df_embd != target_info->n_embd)) {
            return false;
        }
        if (target_info->n_expert == 0) {
            const std::string fname = std::filesystem::path(path).filename().string();
            const int64_t bm_id = gguf_find_key(ctx.get(), "general.base_model.0.name");
            const std::string bm = (bm_id >= 0 && gguf_get_kv_type(ctx.get(), bm_id) == GGUF_TYPE_STRING)
                ? gguf_get_val_str(ctx.get(), bm_id) : "";
            if (fname.find("35B-A3B") != std::string::npos || bm.find("A3B") != std::string::npos) {
                return false;
            }
        }
    }
    if (out_block_size != nullptr) {
        const uint32_t bs = spec_gguf_get_uint(ctx.get(), "dflash.block_size");
        *out_block_size = bs >= 2 ? (int32_t) bs : 8;
    }
    return true;
}

static std::string common_speculative_find_qwen4_dflash2_companion_impl(
        const std::string & model_path,
        int32_t * out_block_size,
        const spec_target_meta_info * target_info) {
    if (model_path.empty()) {
        return {};
    }
    std::filesystem::path dir = std::filesystem::path(model_path).parent_path();
    if (dir.empty()) {
        dir = ".";
    }
    std::error_code ec;
    static const char * const k_preferred[] = {
        "Qwen4-35B-A3B-Dflash2-Q5_K_M.gguf",
        "Qwen4-35B-A3B-Dflash2-Q8_0.gguf",
        "Qwen4-35B-A3B-Dflash2-Q4_K_M.gguf",
        "Qwen4-35B-A3B-Dflash2.gguf",
    };
    for (const char * name : k_preferred) {
        const std::string cand = (dir / name).string();
        if (std::filesystem::is_regular_file(cand, ec) && spec_is_valid_dflash2_gguf(cand, out_block_size, target_info)) {
            return cand;
        }
    }
    std::vector<std::string> matches;
    for (std::filesystem::directory_iterator it(dir, ec); !ec && it != std::filesystem::directory_iterator(); it.increment(ec)) {
        const auto & entry = *it;
        if (!std::filesystem::is_regular_file(entry.path(), ec)) {
            continue;
        }
        const std::string fname = entry.path().filename().string();
        const std::string prefix = "Qwen4-35B-A3B-Dflash2-";
        const std::string suffix = ".gguf";
        if (fname.size() > prefix.size() + suffix.size() &&
                fname.compare(0, prefix.size(), prefix) == 0 &&
                fname.compare(fname.size() - suffix.size(), suffix.size(), suffix) == 0) {
            matches.push_back(entry.path().string());
        }
    }
    std::sort(matches.begin(), matches.end());
    for (const std::string & cand : matches) {
        if (spec_is_valid_dflash2_gguf(cand, out_block_size, target_info)) {
            return cand;
        }
    }
    return {};
}

std::string common_speculative_find_qwen4_dflash2_companion(const std::string & model_path, int32_t * out_block_size) {
    spec_target_meta_info target_info;
    std::string arch;
    uint32_t n_nextn = 0;
    const spec_target_meta_info * info_ptr = common_speculative_read_arch_nextn(model_path, arch, n_nextn, &target_info)
        ? &target_info : nullptr;
    return common_speculative_find_qwen4_dflash2_companion_impl(model_path, out_block_size, info_ptr);
}

// LLAMA_QWEN4_MTP_CTX_MAX: unset = 163840, 0 = off, invalid = off with a warning (MTPSHORT and MTPUB share it)
static long long qwen4_mtp_ctx_max() {
    const char * e = std::getenv("LLAMA_QWEN4_MTP_CTX_MAX");
    long long lim = 163840;
    if (e && *e) {
        char * end = nullptr;
        lim = std::strtoll(e, &end, 10);
        if (!end || *end != '\0' || lim < 0) {
            LOG_WRN("speculative: invalid LLAMA_QWEN4_MTP_CTX_MAX='%s' (expected an integer >= 0); MTPSHORT and MTPUB off\n", e);
            lim = 0;
        }
    }
    return lim;
}

bool common_speculative_apply_qwen4_dflash2_default(common_params & params, uint32_t n_nextn, size_t min_gpu_mib, size_t n_target_gpus) {
    auto & spec = params.speculative;
    if (spec_is_embedding_mode(params)) {
        return false;
    }
    if (!common_speculative_family_default_allowed(spec) || spec.has_synth()) {
        return false;
    }
    if ((spec.user_set & COMMON_PARAMS_SPECULATIVE_USER_DRAFT_N_MAX) && spec.draft.n_max < 1) {
        return false;
    }
    if (common_speculative_qwen4_dflash2_killed()) {
        LOG_INF("speculative: Qwen4 DFlash 2 auto-default disabled (LLAMA_QWEN4_DFLASH2=0); using built-in MTP\n");
        return false;
    }
    if (!common_arch_defaults_enabled()) {
        return false;
    }
    if (params.n_parallel > 1) {
        LOG_INF("speculative: Qwen4 DFlash 2 auto-default skipped (-np %d > 1); using built-in MTP\n", params.n_parallel);
        return false;
    }
    if (params.n_gpu_layers == 0 || params.n_cpu_moe_auto || params.n_cpu_moe_set || params.no_kv_offload ||
            (!params.tensor_buft_overrides.empty() && params.tensor_buft_overrides[0].pattern != nullptr)) {
        LOG_INF("speculative: Qwen4 DFlash 2 auto-default skipped (model uses CPU offload or -ngl 0); using built-in MTP\n");
        return false;
    }
    const size_t gpu_count = n_target_gpus > 0 ? n_target_gpus : common_arch_target_gpu_count(params);
    // MCARD083 flag-off: a target split over >1 GPU keeps built-in MTP unless LLAMA_QWEN4_DFLASH2_MULTIGPU=1
    // (DFlash 2 on a secondary card under -sm tensor/layer is not gated yet)
    if (gpu_count > 1 && !spec_env_is_on("LLAMA_QWEN4_DFLASH2_MULTIGPU")) {
        LOG_INF("speculative: Qwen4 DFlash 2 auto-default skipped (multi-GPU split across %zu devices; "
                "LLAMA_QWEN4_DFLASH2_MULTIGPU=1 opts in); using built-in MTP\n", gpu_count);
        return false;
    }
    if (min_gpu_mib < 23552) {
        LOG_INF("speculative: Qwen4 DFlash 2 auto-default skipped (smallest GPU %zu MiB < 23552 MiB across %zu GPU(s)); using built-in MTP\n",
                min_gpu_mib, gpu_count);
        return false;
    }
    int32_t block_size = 8;
    const std::string companion = common_speculative_find_qwen4_dflash2_companion(params.model.path, &block_size);
    if (companion.empty()) {
        LOG_INF("speculative: no Qwen4 DFlash 2 companion beside model; using built-in MTP\n");
        // fork A3B083 MTPUB (default ON, COORD GO 12-11): the same ub 4096 ceiling as MTPSHORT for an auto-picked 1-slot
        // built-in MTP run (any qwen4exp file with an MTP head; runs that return earlier, e.g. LLAMA_QWEN4_DFLASH2=0, an
        // explicit --spec-type, no -c or a multi-GPU split, keep the small-card cap)
        // whose slot context is <= LLAMA_QWEN4_MTP_CTX_MAX on a 24 GB-class card, so prompt speed no longer depends on
        // whether the DFlash 2 file sits beside the model (G23, HOME 3090 Ti 350 W, MIX/q88 100K: model-only dir ub 2048
        // vs MTPSHORT ub 4096, prefill ~+9%). LLAMA_QWEN4_MTP_CTX_MAX=0 turns it off with MTPSHORT.
        const long long lim = qwen4_mtp_ctx_max();
        if (n_nextn > 0 && lim > 0 && params.n_ctx > 0 && (long long) params.n_ctx <= lim && min_gpu_mib < 30720 &&
                params.replicas != 1) {
            if (std::getenv("LLAMA_UB_SMALL_CARD_CAP") == nullptr) {
#ifdef _WIN32
                _putenv_s("LLAMA_UB_SMALL_CARD_CAP", "0");
#else
                setenv("LLAMA_UB_SMALL_CARD_CAP", "0", 0);
#endif
            }
            LOG_INF("speculative: MTPUB sets LLAMA_UB_SMALL_CARD_CAP=0 unless set (named table exception, qwen4exp row "
                    "env_exceptions): built-in MTP, slot context %d <= LLAMA_QWEN4_MTP_CTX_MAX %lld -> ub 4096 ceiling\n",
                    params.n_ctx, lim);
        }
        return false;
    }
    // fork A3B083 MTPSHORT (default ON, 24 GB class, limit 163,840): one slot whose slot context (-c) is <= the limit keeps the
    // built-in MTP head + ub 4096 instead of loading the DFlash 2 companion. Sampling follows the MTP family default (strict
    // mode-biased, Jake 12-10: the standard; --no-spec-mb-mtp = exact), the same as when no companion is present, so the mode
    // no longer depends on whether the DFlash 2 file sits beside the model. Gates (exact MTP) vs v0.8.2.2, Qwen4-35B-A3B 24gb_hq, HOME 3090 Ti 350 W, 24 paths/arm, judged on
    // arm means (type-stratified bootstrap 95% CI): q88 32K decode +6.24% [+1.4, +11.6] / prefill +5.91%; MIX 64K decode
    // +1.88% (not significant) / prefill +5.74%; q88 100K at -c 131072 decode not slower (+5.07% [-0.3, +10.5]) / prefill
    // +7.94% [+7.4, +8.4]; MIX 150K at -c 163840 (two runs, G15d / G15h) decode +3.36% [-1.2, +8.1] / +4.46% [+1.5, +7.7],
    // prefill +5.74% [+4.6, +7.1] / +4.29% [+3.7, +4.9]. Above the limit DFlash 2 stays (MIX 200K at -c 212992: decode +7.59%
    // [+4.2, +11.1] but prefill -4.58% [-5.1, -4.0], a trade, not gated). The drafter is picked at
    // load, so the limit is on the slot context, not on each prompt; it also lifts the small-card ub 4096 -> 2048 cut
    // (LLAMA_UB_SMALL_CARD_CAP=0 unless set). LLAMA_QWEN4_MTP_CTX_MAX: unset = 163840, 0 = off (kill switch, DFlash 2 as
    // in v0.8.2.2), invalid = off with a warning; n_ctx 0 (model maximum) keeps DFlash 2. Scope: smallest GPU 23,552..30,719
    // MiB (24 GB class, the only one gated); not in llama-server replica mode (each replica has replicas == 1 and its own
    // share of -c and ub, never gated), nor with an explicit --replicas 1.
    {
        const long long lim = qwen4_mtp_ctx_max();
        // gated on a 24 GB card only: larger cards keep DFlash 2 until they are measured
        if (lim > 0 && params.n_ctx > 0 && (long long) params.n_ctx <= lim && min_gpu_mib < 30720 &&
                params.replicas != 1) {
            // sampling mode is left to the MTP family default (strict mode-biased unless --no-spec-mb-mtp), as in the
            // no-companion path above
            if (std::getenv("LLAMA_UB_SMALL_CARD_CAP") == nullptr) {
#ifdef _WIN32
                _putenv_s("LLAMA_UB_SMALL_CARD_CAP", "0");
#else
                setenv("LLAMA_UB_SMALL_CARD_CAP", "0", 0);
#endif
            }
            LOG_INF("speculative: MTPSHORT sets LLAMA_UB_SMALL_CARD_CAP=0 unless set (named table exception, qwen4exp row "
                    "env_exceptions): keeps the gated ub 4096 ceiling\n");
            LOG_INF("speculative: MTPSHORT: slot context %d <= LLAMA_QWEN4_MTP_CTX_MAX %lld -> built-in MTP + ub 4096, %s sampling "
                    "(DFlash 2 companion not loaded; LLAMA_QWEN4_MTP_CTX_MAX=0 keeps DFlash 2)\n", params.n_ctx, lim,
                    !params.sampling.spec_lossy_explicit ? "MTP family default (mode-biased unless --no-spec-mb-mtp)" :
                    params.sampling.spec_lossy ? "mode-biased (user)" : "exact (user)");
            return false;
        }
    }
    // fork A3B083 DF2UBCTX (flag-off): where DFlash 2 loads and the slot context is <= LLAMA_QWEN4_DF2_UB_CTX_MAX tokens, lift
    // the small-card ub 4096 -> 2048 cut (LLAMA_UB_SMALL_CARD_CAP=0 unless set) and keep the drafter ubatch at 2048 (-ubd, unless
    // given). 24 paths/arm vs v0.8.2.2 on a 3090 Ti, 24gb_hq: q88 100K decode +3.07% / prefill +3.18%; MIX 150K -1.20% / -1.15%,
    // MIX 200K prefill -3.22%. With MTPSHORT on by default (MTP up to 163,840) this band is covered by MTP; DF2UBCTX only
    // matters with LLAMA_QWEN4_MTP_CTX_MAX=0 or above the MTPSHORT limit, where its own data loses. Unset/0/invalid = off.
    {
        const char * e = std::getenv("LLAMA_QWEN4_DF2_UB_CTX_MAX");
        long long lim = 0;
        if (e && *e) {
            char * end = nullptr;
            lim = std::strtoll(e, &end, 10);
            if (!end || *end != '\0' || lim < 0) {
                LOG_WRN("speculative: invalid LLAMA_QWEN4_DF2_UB_CTX_MAX='%s' (expected an integer >= 0); DF2UBCTX off\n", e);
                lim = 0;
            }
        }
        if (lim > 0 && params.n_ctx > 0 && (long long) params.n_ctx <= lim) {
            if (std::getenv("LLAMA_UB_SMALL_CARD_CAP") == nullptr) {
#ifdef _WIN32
                _putenv_s("LLAMA_UB_SMALL_CARD_CAP", "0");
#else
                setenv("LLAMA_UB_SMALL_CARD_CAP", "0", 0);
#endif
            }
            if (spec.draft.n_ubatch == -1) {
                spec.draft.n_ubatch = 2048;
            }
            LOG_INF("speculative: DF2UBCTX sets LLAMA_UB_SMALL_CARD_CAP=0 unless set (named table exception, qwen4exp row "
                    "env_exceptions)\n");
            LOG_INF("speculative: DF2UBCTX: slot context %d <= LLAMA_QWEN4_DF2_UB_CTX_MAX %lld -> ub 4096 kept, drafter ubatch %d\n",
                    params.n_ctx, lim, spec.draft.n_ubatch);
        }
    }

    spec.auto_qwen4_dflash2          = true;
    spec.auto_qwen4_n_nextn          = n_nextn;
    spec.auto_qwen4_saved_prob       = spec.draft.probabilistic;
    spec.auto_qwen4_saved_n_max      = spec.draft.n_max;
    spec.auto_qwen4_saved_copy_first = spec.copy_first;
    spec.auto_qwen4_saved_copy_tail  = spec.copy_tail;
    spec.auto_qwen4_saved_copy_json  = spec.copy_json;
    spec.auto_qwen4_saved_vocab_map  = spec.draft.vocab_map;
    spec.auto_qwen4_saved_devices    = spec.draft.devices;

    spec.types.push_back(COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH);
    spec.draft.mparams.path    = companion;
    spec.draft.mparams.hf_file = companion;

    if (!(spec.user_set & COMMON_PARAMS_SPECULATIVE_USER_DRAFT_N_MAX)) {
        spec.draft.n_max = std::max<int32_t>(1, std::min<int32_t>(7, block_size - 1));
    }
    if (!(spec.user_set & COMMON_PARAMS_SPECULATIVE_USER_DRAFT_SAMPLING)) {
        spec.draft.probabilistic = true;
    }
    if (!(spec.user_set & (COMMON_PARAMS_SPECULATIVE_USER_DRAFT_VOCAB_MAP | COMMON_PARAMS_SPECULATIVE_USER_DRAFT_VOCAB_HOT)) &&
            spec.draft.vocab_map == "auto" && spec.draft.vocab_hot == 0) {
        spec.draft.vocab_map = "auto:q4df49k";
    }
    if (!(spec.user_set & COMMON_PARAMS_SPECULATIVE_USER_COPY_JSON) && std::getenv("LLAMA_SPEC_COPY_JSON") == nullptr) {
        spec.copy_json = true;
    }
    if (!(spec.user_set & COMMON_PARAMS_SPECULATIVE_USER_COPY_FIRST) && spec.copy_first < 0 &&
            std::getenv("LLAMA_SPEC_COPY_FIRST") == nullptr && params.n_parallel <= 1) {
        spec.copy_first = 7;
    }

    LOG_INF("speculative: Qwen4 DFlash 2 companion auto-enabled beside model (%s): draft-dflash, n-max %d, "
            "sampling %s, vocab map %s, copy-json %s, copy-first %d; LLAMA_QWEN4_DFLASH2=0 or --spec-type none/draft-mtp-adaptive disables\n",
            companion.c_str(), spec.draft.n_max, spec.draft.probabilistic ? "probabilistic" : "greedy",
            spec.draft.vocab_map.c_str(), spec.copy_json_enabled() ? "on" : "off", spec.copy_first);
    return true;
}

static bool spec_rtb_copyctl(const common_params & params) {
    if (std::getenv("LLAMA_RTB_COPYCTL") == nullptr && !params.card_preset.empty()) {
        for (const auto & kv : common_card_preset_get(params.card_preset, params.card_preset_headless).env) {
            if (kv.first == "LLAMA_RTB_COPYCTL") {
                common_set_env(kv.first, kv.second);
            }
        }
    }
    return rtb::env_on("LLAMA_RTB_COPYCTL");
}

void common_speculative_resolve_copy(common_params & params, bool log) {
    const auto & types = params.speculative.types;
    const bool mtp = std::find(types.begin(), types.end(), COMMON_SPECULATIVE_TYPE_DRAFT_MTP) != types.end() ||
                     std::find(types.begin(), types.end(), COMMON_SPECULATIVE_TYPE_DRAFT_MTP_ADAPTIVE) != types.end();
    params.speculative.copy_tail = common_speculative_copy_params::resolve_tail(
            params.speculative.copy_tail, mtp && !params.speculative.has_dft() && params.n_parallel == 1,
            std::getenv("LLAMA_SPEC_COPY"));
    if (log) {
        LOG_INF("copy mode: %s (tail = %d)\n", params.speculative.copy_tail > 0 ? "on" : "off", params.speculative.copy_tail);
    }

    const bool dspark = params.speculative.has_dft() &&
            std::find(types.begin(), types.end(), COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK) != types.end();
    const int32_t first_def = common_spec_lookconf_params::enabled()
            ? common_spec_lookconf_params::from_env().cap
            : spec_rtb_copyctl(params) ? rtb::copyctl_cap(common_speculative_copy_params::FIRST_MAX) : 0;
    const bool dflash = params.speculative.has_dft() &&
            std::find(types.begin(), types.end(), COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH) != types.end();
    const bool snap_dft = rtb::copy_snap::eligible_dft(rtb::copy_snap::requested_dft(), dflash,
            params.speculative.has_dft(), params.n_parallel);
    const bool snap = snap_dft || rtb::copy_snap::eligible(rtb::copy_snap::requested(), mtp,
            params.speculative.has_dft(), params.n_parallel);
    params.speculative.copy_snap = false;
    const bool dflash_ctl = first_def > 0 && rtb::env_on("LLAMA_RTB_COPYCTL_DFLASH") && dflash;
    const bool copy_json  = params.speculative.copy_json_enabled();
    const int32_t json_def = copy_json && dflash ? std::max<int32_t>(first_def, 16) : first_def;
    params.speculative.copy_first = common_speculative_copy_params::resolve_first(
            params.speculative.copy_first, (dspark || snap || dflash_ctl || (copy_json && dflash)) && params.n_parallel == 1, json_def);
    if (!dspark && !dflash && !snap) {
        params.speculative.copy_first = 0;
    }
    if (params.speculative.has_synth()) {
        params.speculative.copy_first = 0;
    }
    if (snap && params.speculative.copy_first > 0) {
        params.speculative.copy_snap  = true;
        params.speculative.copy_first = rtb::copy_snap::clamp_first(params.speculative.copy_first,
                params.speculative.need_n_rs_seq(), rtb::copy_snap::span_env());
        params.speculative.copy_snap  = params.speculative.copy_first > 0;
        if (log) {
            LOG_INF("copy-first snapshot form (%s): %s, span cap = %d, n_rs_seq = %u\n",
                    snap_dft ? "LLAMA_RTB_GDNSNAP_DFT, file drafter" : "LLAMA_RTB_GDNSNAP",
                    params.speculative.copy_snap ? "ENGAGED" : "not engaged", params.speculative.copy_first,
                    params.speculative.need_n_rs_seq());
        }
    } else if (log && rtb::copy_snap::requested_dft() && !rtb::copy_snap::requested()) {
        LOG_INF("%s", "copy-first snapshot form (LLAMA_RTB_GDNSNAP_DFT): not engaged (needs a DFlash drafter file, "
                "one slot, and copy-first on: --spec-copy-first N, LLAMA_SPEC_COPY_FIRST=N or LLAMA_RTB_COPYCTL=1)\n");
    } else if (log && rtb::copy_snap::requested()) {
        LOG_INF("%s", "copy-first snapshot form (LLAMA_RTB_GDNSNAP): not engaged (needs the built-in MTP head alone, "
                "one slot, and copy-first on: --spec-copy-first N, LLAMA_SPEC_COPY_FIRST=N or LLAMA_RTB_COPYCTL=1)\n");
    }
    if (log) {
        LOG_INF("copy-first: %s (max span = %d)%s\n", params.speculative.copy_first > 0 ? "on" : "off",
                params.speculative.copy_first,
                copy_json && params.speculative.copy_first > 0 ? ", copy-json: on" : "");
    }
}

bool common_speculative_fallback_qwen4_mtp(common_params & params) {
    auto & spec = params.speculative;
    if (!spec.auto_qwen4_dflash2) {
        return false;
    }
    const uint32_t n_nextn = spec.auto_qwen4_n_nextn;
    spec.types               = { COMMON_SPECULATIVE_TYPE_NONE };
    spec.draft.mparams       = {};
    spec.draft.devices       = spec.auto_qwen4_saved_devices;
    spec.draft.dflash2_tune  = false;
    spec.draft.probabilistic = spec.auto_qwen4_saved_prob;
    spec.draft.n_max         = spec.auto_qwen4_saved_n_max;
    spec.draft.vocab_map     = spec.auto_qwen4_saved_vocab_map;
    spec.copy_first          = spec.auto_qwen4_saved_copy_first;
    spec.copy_tail           = spec.auto_qwen4_saved_copy_tail;
    spec.copy_json           = spec.auto_qwen4_saved_copy_json;
    spec.copy_snap           = false;
    spec.auto_qwen4_dflash2  = false;

    if (spec_is_embedding_mode(params)) {
        spec.copy_tail  = std::max(0, spec.copy_tail);
        spec.copy_first = std::max(0, spec.copy_first);
        if (params.n_outputs_max > 0) {
            params.n_outputs_max         = std::max(params.n_outputs_max, common_context_n_batch(params));
            params.n_outputs_max_per_seq = std::max<int32_t>(1, params.n_outputs_max_per_seq);
        }
        LOG_INF("%s", "speculative: fell back cleanly with embedding/pooling enabled (drafting off)\n");
        return true;
    }

    if (n_nextn > 0) {
        const auto * row = common_speculative_apply_family_default(spec, "qwen4exp", n_nextn);
        if (row != nullptr) {
            common_arch_defaults_sync_spec(params);
            const bool adaptive = std::find(spec.types.begin(), spec.types.end(),
                    COMMON_SPECULATIVE_TYPE_DRAFT_MTP_ADAPTIVE) != spec.types.end();
            if (adaptive) {
                if (spec.draft.n_max < 1) {
                    spec.draft.n_max = 1;
                }
                if (spec.draft.n_min_adaptive < 1 || spec.draft.n_min_adaptive > spec.draft.n_max) {
                    const int32_t clamped = std::max<int32_t>(1, std::min(spec.draft.n_min_adaptive, spec.draft.n_max));
                    LOG_WRN("speculative: clamping --spec-draft-n-min-adaptive (%d) to %d during MTP fallback (n-max=%d)\n",
                            spec.draft.n_min_adaptive, clamped, spec.draft.n_max);
                    spec.draft.n_min_adaptive = clamped;
                }
            }
            common_speculative_apply_mtp_sampling_default(params);
            LOG_INF("speculative: fell back to Qwen4 built-in %s: %s, n-max %d, vocab map %s\n",
                    row->drafter, common_speculative_type_to_str(row->type).c_str(),
                    spec.draft.n_max, spec.draft.vocab_map.c_str());
        }
    } else {
        LOG_INF("%s", "speculative: fell back cleanly with no built-in MTP head (drafting off)\n");
    }

    if (params.n_outputs_max > 0) {
        common_speculative_resolve_copy(params, /*log=*/true);
        int32_t n_max = common_speculative_n_max(&spec);
        n_max += std::max<int32_t>(0, spec.copy_tail);
        n_max = std::max<int32_t>(n_max, std::max<int32_t>(0, spec.copy_first));
        const int32_t hm_max = common_speculative_hybrid_ngram_max(&spec);
        if (hm_max > 0 && params.n_parallel <= 1) {
            n_max = std::max<int32_t>(n_max, hm_max);
        }
        const auto limits = common_speculative_get_output_limits(common_context_n_batch(params), params.n_parallel, n_max);
        params.n_outputs_max         = std::max<int32_t>(1, limits.total);
        params.n_outputs_max_per_seq = std::max<int32_t>(1, limits.per_seq);
    }
    return true;
}

bool common_speculative_family_default_skip_mu_offload(const common_params & params, const std::string & arch) {
    if (!llama_arch_byname() || arch != "nemochonk" || params.n_parallel <= 1) {
        return false;
    }
    if (params.n_gpu_layers == 0 || params.n_cpu_moe_auto ||
            params.moe_cache.mode == COMMON_MOE_CACHE_MODE_ON ||
            params.moe_cache.mode == COMMON_MOE_CACHE_MODE_SOFT) {
        return true;
    }
    for (const auto & tbo : params.tensor_buft_overrides) {
        if (tbo.pattern == nullptr) {
            break;
        }
        if (tbo.buft != nullptr && ggml_backend_buft_is_host(tbo.buft) &&
                (std::strstr(tbo.pattern, "exps") != nullptr || std::strstr(tbo.pattern, "ffn_") != nullptr)) {
            return true;
        }
    }
    return false;
}

int32_t common_speculative_min_expert_coverage_pct() {
    const char * e = std::getenv("LLAMA_SPEC_MIN_EXPERT_COV_PCT");
    if (e == nullptr || e[0] == '\0') {
        return 28; // Nano, RTX 3090 Ti, drafter off vs on: 20% 67 vs 44 tok/s, 29% 77 vs 79, 37% 84 vs 105, 45% 90 vs 118
    }
    return std::max<int32_t>(0, std::min<int32_t>(100, std::atoi(e)));
}

bool common_speculative_should_skip_low_coverage(
        const common_params_speculative & spec,
        size_t host_expert_bytes,
        size_t total_expert_bytes,
        size_t cached_expert_bytes,
        bool cache_status_known,
        double * out_gpu_pct) {
    if (out_gpu_pct != nullptr) {
        *out_gpu_pct = 100.0;
    }
    if (ggml_defaults_legacy()) {
        return false;
    }
    const int32_t min_pct = common_speculative_min_expert_coverage_pct();
    if (min_pct <= 0) {
        return false;
    }
    // Only auto-enabled defaults may be turned off; explicit user flags always win.
    if (!(spec.auto_family_default || spec.auto_qwen4_dflash2)) {
        return false;
    }
    // Only families whose expert cache keeps its boot size. Qwen4 grows it after the first prompt, so the
    // boot share says nothing about decode. LLAMA_SPEC_MIN_EXPERT_COV_PCT applies the rule to every family.
    const char * env_pct = std::getenv("LLAMA_SPEC_MIN_EXPERT_COV_PCT");
    if (!spec.auto_coverage_rule && (env_pct == nullptr || env_pct[0] == '\0')) {
        return false;
    }
    // The compact drafter (LLAMA_COMPACT_MOE_DRAFTER, off when unset) needs ~0.35-0.40 GiB on 10-12 GB cards and does
    // not starve the trunk expert cache; let it run unless the caller set an explicit LLAMA_SPEC_MIN_EXPERT_COV_PCT.
    if (spec.draft.compact_moe && (env_pct == nullptr || env_pct[0] == '\0')) {
        return false;
    }
    if (spec.user_set & (COMMON_PARAMS_SPECULATIVE_USER_TYPE |
                         COMMON_PARAMS_SPECULATIVE_USER_DRAFT_N_MAX |
                         COMMON_PARAMS_SPECULATIVE_USER_DRAFT_N_MIN_ADAPTIVE)) {
        return false;
    }
    if (spec.draft.eagle3 || (spec.draft.dflash && !spec.auto_qwen4_dflash2)) {
        return false;
    }
    if (host_expert_bytes == 0 || total_expert_bytes == 0 || !cache_status_known) {
        return false;
    }
    const size_t host_eff   = std::min(host_expert_bytes, total_expert_bytes);
    const size_t gpu_perm   = total_expert_bytes - host_eff;
    const size_t cached_eff = std::min(cached_expert_bytes, host_eff);
    const double gpu_pct    = 100.0 * (double) (gpu_perm + cached_eff) / (double) total_expert_bytes;
    if (out_gpu_pct != nullptr) {
        *out_gpu_pct = gpu_pct;
    }
    return gpu_pct < (double) min_pct;
}

// Q4_K tensors in a single-file GGUF; -1 when unknown (unreadable, split, or no tensor table).
static int64_t spec_gguf_q4k_tensor_count(const std::string & path) {
    gguf_context_ptr ctx(llama_model_load_metadata(path.c_str()));
    if (!ctx) {
        return -1;
    }
    const int64_t kid = gguf_find_key(ctx.get(), "split.count");
    if (kid >= 0 && (gguf_get_kv_type(ctx.get(), kid) != GGUF_TYPE_UINT16 || gguf_get_val_u16(ctx.get(), kid) > 1)) {
        return -1; // split files: the other shards are not read here
    }
    const int64_t n = gguf_get_n_tensors(ctx.get());
    if (n <= 0) {
        return -1;
    }
    int64_t q4k = 0;
    for (int64_t i = 0; i < n; ++i) {
        q4k += gguf_get_tensor_type(ctx.get(), i) == GGML_TYPE_Q4_K ? 1 : 0;
    }
    return q4k;
}

static void spec_setenv_if_unset(const char * name, const char * value) {
    if (std::getenv(name) != nullptr) {
        return;
    }
#ifdef _WIN32
    _putenv_s(name, value);
#else
    setenv(name, value, 0);
#endif
}

// The family tunes of a DFlash 2 drafter whose file is chosen: named by the user (-md), or found beside the model by an
// arch table row. Both must end with the same settings.
static void common_speculative_tune_chosen_dflash(common_params & params) {
    auto & spec = params.speculative;
    const bool has_dflash = spec.has_dft() && (spec.draft.dflash ||
            std::find(spec.types.begin(), spec.types.end(), COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH) != spec.types.end());
    if (has_dflash && !spec.draft.mparams.path.empty()) {
        std::string arch_ex;
        uint32_t n_nextn_ex = 0;
        int32_t block_size = 8;
        const bool meta_ok = common_speculative_read_arch_nextn(params.model.path, arch_ex, n_nextn_ex) &&
                spec_is_valid_dflash2_gguf(spec.draft.mparams.path, &block_size);
        if (meta_ok && arch_ex == "qwen4exp" && !spec_env_is_off("LLAMA_QWEN4_DFLASH2_TUNE")) {
            spec.draft.dflash2_tune = true;
            if (!(spec.user_set & COMMON_PARAMS_SPECULATIVE_USER_DRAFT_N_MAX)) {
                spec.draft.n_max = std::max<int32_t>(1, std::min<int32_t>(7, block_size - 1));
            }
            if (!(spec.user_set & COMMON_PARAMS_SPECULATIVE_USER_DRAFT_SAMPLING)) {
                spec.draft.probabilistic = true;
            }
            if (!(spec.user_set & (COMMON_PARAMS_SPECULATIVE_USER_DRAFT_VOCAB_MAP | COMMON_PARAMS_SPECULATIVE_USER_DRAFT_VOCAB_HOT)) &&
                    spec.draft.vocab_map == "auto" && spec.draft.vocab_hot == 0) {
                spec.draft.vocab_map = "auto:q4df49k";
            }
            if (!(spec.user_set & COMMON_PARAMS_SPECULATIVE_USER_COPY_JSON) && std::getenv("LLAMA_SPEC_COPY_JSON") == nullptr) {
                spec.copy_json = true;
            }
            if (!(spec.user_set & COMMON_PARAMS_SPECULATIVE_USER_COPY_FIRST) && spec.copy_first < 0 &&
                    std::getenv("LLAMA_SPEC_COPY_FIRST") == nullptr && params.n_parallel <= 1) {
                spec.copy_first = 7;
            }
            LOG_INF("speculative: Qwen4 DFlash 2 tuning enabled for explicit draft-dflash (%s): n-max %d, "
                    "sampling %s, vocab map %s, copy-json %s, copy-first %d (LLAMA_QWEN4_DFLASH2_TUNE=0 disables)\n",
                    spec.draft.mparams.path.c_str(), spec.draft.n_max, spec.draft.probabilistic ? "probabilistic" : "greedy",
                    spec.draft.vocab_map.c_str(), spec.copy_json_enabled() ? "on" : "off", spec.copy_first);
        } else if (meta_ok && arch_ex == "nemochonk") {
            if (!(spec.user_set & COMMON_PARAMS_SPECULATIVE_USER_DRAFT_SAMPLING)) {
                spec.draft.probabilistic = true;
            }
            LOG_INF("speculative: NemoChonk DFlash 2 defaults enabled for explicit draft-dflash (%s): "
                    "sampling %s (use --spec-draft-sampling greedy to override)\n",
                    spec.draft.mparams.path.c_str(), spec.draft.probabilistic ? "probabilistic" : "greedy");
        } else if (meta_ok && arch_ex == "muse-glimmer" && !spec_env_is_off("LLAMA_GLIMMER_DFLASH2_TUNE") &&
                (common_arch_defaults_enabled() ||
                 (std::getenv("LLAMA_GLIMMER_DFLASH2_TUNE") != nullptr && std::atoi(std::getenv("LLAMA_GLIMMER_DFLASH2_TUNE")) != 0))) {
            // Default on for Muse Glimmer 1.5 (draft side only, the p/q acceptance keeps the target distribution;
            // 6-seed ABBA in the v0.9.3 Glimmer climb). LLAMA_GLIMMER_DFLASH2_TUNE=0 or LLAMA_ARCH_DEFAULTS=0 turns it
            // off; LLAMA_GLIMMER_DFLASH2_TUNE=1 turns it on under LLAMA_ARCH_DEFAULTS=0. Explicit -n-max / sampling /
            // tscale flags still win.
            // Seeds the RTX 3090 95K round-latency prior (refined online via EMA), sharpens sampled q to 0.85x,
            // and picks the compiled-in Glimmer 64K draft list (auto:glim64h) unless a map was given.
            spec.draft.dflash2_tune         = true;
            spec.draft.dflash2_glimmer_tune = true;
            spec.draft.dflash2_cost_prior   = "1:22.0,2:24.0,8:24.8,12:27.4,16:29.0,24:38.5,32:48.5";
            spec.draft.dflash2_draft_ms_prior = 2.8f;
            if (!spec_env_is_off("LLAMA_SPEC_COST_EMA")) {
                spec.draft.cost_ema = true;
            }
            if (!(spec.user_set & COMMON_PARAMS_SPECULATIVE_USER_DRAFT_N_MAX)) {
                spec.draft.n_max = std::max<int32_t>(1, std::min<int32_t>(7, block_size - 1));
            }
            if (!(spec.user_set & COMMON_PARAMS_SPECULATIVE_USER_DRAFT_SAMPLING)) {
                spec.draft.probabilistic = true;
            }
            if (!spec.draft.draft_temp_scale_set && std::getenv("LLAMA_DFLASH2_TSCALE") == nullptr) {
                spec.draft.draft_temp_scale = 0.85f;
            }
            // Built-in 64K draft shortlist with 8,192 live hot slots (auto:glim64h, compiled in; draft side only, the
            // target still scores its full head). 6-seed ABBA at 95.6K (3090 Ti 350 W): draft 5.05 -> 3.9 ms/round, +2.5%
            // decode exact, +7.9% on top of it with mode-biased accept. LLAMA_GLIMMER_DRAFT_VOCAB=0 or
            // --spec-draft-vocab-map none keeps the full head.
            if (!(spec.user_set & (COMMON_PARAMS_SPECULATIVE_USER_DRAFT_VOCAB_MAP | COMMON_PARAMS_SPECULATIVE_USER_DRAFT_VOCAB_HOT)) &&
                    spec.draft.vocab_map == "auto" && spec.draft.vocab_hot == 0 && !spec_env_is_off("LLAMA_GLIMMER_DRAFT_VOCAB")) {
                spec.draft.vocab_map = "auto:glim64h";
            }
            // Drafter-only Q4U: the Q4_K DFlash 2 drafter runs on the Q4U m16n8k64.s4 path (+ shared activations) when the
            // target has no Q4_K tensor at all (5bpw S4G64 files), so only draft weights take it and p/q verification keeps
            // the target distribution exact (draft 5.20 -> 4.19 ms/round, HOME 3090 Ti 95.6K). A Q4_K target (Meta INT4,
            // INT4-fast) keeps it off: there it is a target change with its own KLD gate. -sm tensor cuts the drafter's
            // weights too, which this layout was not made for: off there. LLAMA_GLIMMER_DRAFT_Q4U=0 or an
            // explicit LLAMA_G15_Q4U_S4 wins.
            const char * draft_q4u = "off";
            if (std::getenv("LLAMA_G15_Q4U_S4") == nullptr && !spec_env_is_off("LLAMA_GLIMMER_DRAFT_Q4U") &&
                    params.split_mode != LLAMA_SPLIT_MODE_TENSOR &&
                    spec_gguf_q4k_tensor_count(params.model.path) == 0 && spec_gguf_q4k_tensor_count(spec.draft.mparams.path) > 0) {
                spec_setenv_if_unset("LLAMA_G15_Q4U_S4", "1");
                spec_setenv_if_unset("LLAMA_G15_Q4U_S4_ACT_SHARE", "1");
                draft_q4u = "on (drafter only: the target has no Q4_K)";
            }
            LOG_INF("speculative: Muse Glimmer DFlash 2 drafter Q4U: %s (LLAMA_GLIMMER_DRAFT_Q4U=0 disables)\n", draft_q4u);
            // Strict mode-biased accept (kappa 3.0 bound, p/3 <= p_mb <= 3p) is the Glimmer DFlash 2 default, as with MTP and
            // DSpark: 6-seed ABBA at 95.6K with the 64K list, 84.17 -> 90.78 tok/s (6/6 seeds up), mean KL(p||p_mb) 0.010 per
            // drafted position. --no-spec-mb-mtp keeps exact acceptance.
            if (!params.sampling.spec_lossy_explicit && !params.sampling.spec_lossy) {
                params.sampling.spec_lossy = true;
                LOG_INF("FYI: mode-biased accept (--spec-mb-mtp, kappa %.1f) is on by default with the Muse Glimmer DFlash 2 "
                        "drafter. To turn it off: --no-spec-mb-mtp\n", (double) params.sampling.spec_mb_kappa);
            }
            LOG_INF("speculative: Muse Glimmer DFlash 2 tuning enabled (default on, LLAMA_GLIMMER_DFLASH2_TUNE=0 disables, %s): "
                    "n-max %d, sampling %s, tscale %.2f, cost_ema %s, vocab map %s\n",
                    spec.draft.mparams.path.c_str(), spec.draft.n_max,
                    spec.draft.probabilistic ? "probabilistic" : "greedy",
                    (double) spec.draft.draft_temp_scale,
                    spec.draft.cost_ema ? "on" : "off",
                    spec.draft.vocab_map.c_str());
        }
    }
}

// measured with 4 users on one 24 GB card: MiB the model needs beside its file and its cells, with the drafter, and per 1024 cells
static constexpr size_t k_qwen36_min_card_mib = 23552;
static constexpr size_t k_qwen36_fixed_mib    = 1300;
static constexpr size_t k_qwen36_kcell_mib    = 8;
static constexpr size_t k_qwen36_margin_mib   = 1024;
static constexpr int32_t k_qwen36_full_ctx    = 262144;

bool common_speculative_qwen36_plain(const common_params & params, const common_spec_card & card, size_t file_mib, const char ** why) {
    const auto no = [&](const char * reason) {
        if (why) {
            *why = reason;
        }
        return false;
    };
    if (ggml_defaults_legacy()) {
        return no("LLAMA_DEFAULTS=legacy");
    }
    if (card.n_gpus != 1 || card.total_mib < k_qwen36_min_card_mib) {
        return no("not one GPU of 24 GB or more");
    }
    bool overrides = params.n_cpu_moe_auto;
    for (const auto & tbo : params.tensor_buft_overrides) {
        overrides = overrides || tbo.pattern != nullptr;
    }
    if (params.n_gpu_layers != -1 || !params.fit_params || overrides || !common_get_env("LLAMA_MOE_ARENA").empty()) {
        return no("placement was set (-ngl, --fit off, --cpu-moe, -ot or LLAMA_MOE_ARENA)");
    }
    if (params.split_mode != LLAMA_SPLIT_MODE_LAYER) {
        return no("the split mode is not layer (-sm, or one of several replicas)");
    }
    if (!params.mmproj.path.empty() || !params.mmproj.url.empty()) {
        return no("a vision projector is loaded");
    }
    if (params.kv_cache_type_explicit) {
        return no("the KV cache type was set");
    }
    // the cells were measured on the 4-bit cache; -fa off or LLAMA_INK_KV44=0 leave F16
    if (params.sj_kvarn_bits_k != 4 || params.sj_kvarn_bits_v != 4) {
        return no("the KV cache is not SJ-KVaRN 4/4");
    }
    if (params.n_parallel > 4 || params.n_ctx > k_qwen36_full_ctx) {
        return no("more users or context than measured");
    }
    // without -c every user gets the model's context (262144 cells each), more than the rule counts
    if (params.n_parallel > 1 && params.n_ctx <= 0) {
        return no("several users without -c");
    }
    if (file_mib == 0) {
        return no("the model is not one readable file");
    }
    size_t cells = (size_t) k_qwen36_full_ctx;
    if (params.n_ctx > 0) {
        // as the context will be created: a cache that is not unified is split over the users, each part rounded up to 256
        const size_t n_streams = params.kv_unified ? 1 : (size_t) std::max(1, params.n_parallel);
        cells = ((size_t) params.n_ctx / n_streams + 255) / 256 * 256 * n_streams;
    }
    const size_t need  = file_mib + k_qwen36_fixed_mib + k_qwen36_kcell_mib * ((cells + 1023) / 1024) + k_qwen36_margin_mib;
    if (card.free_mib < need) {
        return no("the free memory does not hold it beside the model and the context");
    }
    return true;
}

static common_spec_card spec_query_card(const common_params & params) {
    common_spec_card card;
    const auto add = [&](ggml_backend_dev_t dev) {
        if (dev != nullptr && ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_GPU && card.n_gpus++ == 0) {
            size_t free = 0, total = 0;
            ggml_backend_dev_memory(dev, &free, &total);
            card.free_mib  = free  / (1024 * 1024);
            card.total_mib = total / (1024 * 1024);
        }
    };
    if (!params.devices.empty()) {
        for (auto * dev : params.devices) {
            add(dev);
        }
    } else {
        for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
            add(ggml_backend_dev_get(i));
        }
    }
    return card;
}

// the file's size stands for the tensor bytes (the MTP block included); 0 = a split or unreadable file
static size_t spec_file_mib(const std::string & path) {
    std::error_code ec;
    const auto bytes = std::filesystem::file_size(std::filesystem::u8path(path), ec);
    return ec || path.find("-of-") != std::string::npos ? 0 : (size_t) (bytes / (1024 * 1024)) + 1;
}

// Why the base drafter (an unlisted architecture) stays off for these settings, nullptr = nothing against it. Nobody measured
// it there, so it needs the plain start: the fit on, one layer-split placement the fit chooses, no vision projector.
static const char * spec_base_drafter_why_not(const common_params & params, size_t min_gpu_mib) {
    const char * ladder = getenv("LLAMA_FIT_DRAFTER_LADDER");
    if (!common_arch_defaults_enabled()) {
        return "LLAMA_ARCH_DEFAULTS=0";
    }
    if (params.n_parallel > 1 || min_gpu_mib < 23552) {
        return "more than one slot, or a card under 24 GB";
    }
    if (!params.card_preset.empty() || !common_params_should_fit_device_memory(params) || (ladder && ladder[0] == '0')) {
        return "a card preset, or the memory fit or its drafter check is off";
    }
    if (params.split_mode == LLAMA_SPLIT_MODE_TENSOR) {
        return "-sm tensor";
    }
    bool overrides = params.n_cpu_moe_auto;
    for (const auto & tbo : params.tensor_buft_overrides) {
        overrides = overrides || tbo.pattern != nullptr;
    }
    if (overrides || !common_get_env("LLAMA_MOE_ARENA").empty()) {
        return "placement was set (-ot, --cpu-moe or LLAMA_MOE_ARENA)";
    }
    if (params.n_gpu_layers >= 0 && (uint32_t) params.n_gpu_layers <= common_get_gguf_info(params.model.path).n_layer) {
        return "-ngl leaves layers off the GPU";
    }
    if (!params.mmproj.path.empty() || !params.mmproj.url.empty()) {
        return "a vision projector is loaded";
    }
    return nullptr;
}

bool common_speculative_cards_hold(const std::vector<common_spec_card_need> & cards) {
    bool any = false;
    for (const auto & c : cards) {
        if (c.need == 0) {
            continue; // holds nothing of this model
        }
        if (c.need + c.extra > c.free) {
            return false;
        }
        any = true;
    }
    return any;
}

// The fit's own estimate (no-allocation load) of model + context + compute, card by card against its FREE memory, with the
// context asked for (none: the fit's floor) plus the fit's margin and 1,024 MiB for the drafter's context, on every card that
// holds something. False when the estimate cannot be made.
static bool spec_base_drafter_fits(const common_params & params) {
    try {
        common_params p = params;
        const common_gguf_info info = common_get_gguf_info(p.model.path);
        if (p.n_ctx <= 0) {
            p.n_ctx = (int32_t) common_fit_ctx_floor(info, p.sj_kvarn_bits_k == 4 && p.sj_kvarn_bits_v == 4, common_arch_min_gpu_total_mib(p), 1);
        }
        const llama_model_params mparams = common_model_params_to_llama(p);
        const llama_context_params cparams = common_context_params_to_llama(p);
        std::vector<ggml_backend_dev_t> devs;
        uint32_t ngl = 0, ngl_skip = 0, n_ctx_train = 0, n_expert = 0;
        const auto mem = common_get_device_memory_data(p.model.get_paths(), &mparams, &cparams, devs, ngl, ngl_skip, n_ctx_train,
                n_expert, GGML_LOG_LEVEL_ERROR);
        std::vector<common_spec_card_need> cards;
        for (size_t i = 0; i < devs.size() && i < mem.size(); ++i) {
            if (ggml_backend_dev_type(devs[i]) != GGML_BACKEND_DEVICE_TYPE_CPU) {
                const size_t margin = i < p.fit_params_target.size() ? p.fit_params_target[i] : 0;
                cards.push_back({ mem[i].model + mem[i].context + mem[i].compute, margin + (size_t(1024) << 20),
                        (size_t) std::max<int64_t>(mem[i].free, 0) });
            }
        }
        return common_speculative_cards_hold(cards);
    } catch (const std::exception & e) {
        LOG_WRN("%s: no memory estimate, no default drafter: %s\n", __func__, e.what());
        return false;
    }
}

void common_speculative_drop_default(common_params_speculative & spec) {
    spec.types               = { COMMON_SPECULATIVE_TYPE_NONE };
    spec.draft.mparams       = {};
    spec.draft.dflash        = false;
    spec.draft.ctx_tgt       = nullptr;
    spec.draft.ctx_dft       = nullptr;
    spec.auto_family_default = false;
    spec.auto_base_default   = false;
    spec.auto_file_default   = false;
    spec.default_dropped     = true;
    common_arch_base_drafter_revert();
}

bool common_speculative_shallow_default(common_params_speculative & spec) {
    const int32_t n_max = common_speculative_base_default.n_max;
    if (!spec.auto_base_default || (spec.user_set & COMMON_PARAMS_SPECULATIVE_USER_DRAFT_N_MAX) || spec.draft.n_max <= n_max ||
            !common_arch_env_by_table("LLAMA_Q4S_PIPESTOP")) {
        return false;
    }
    common_arch_base_drafter_stop_off();
    spec.draft.n_max          = n_max;
    spec.draft.n_max_solo     = 0;
    spec.draft.n_min_adaptive = std::min(spec.draft.n_min_adaptive, n_max);
    LOG_WRN("speculative: draft depth %d does not fit; default drafter at n-max %d without the confidence stop\n",
            common_q4s_pipestop::cfg().n_max_default, n_max);
    return true;
}

static size_t g_test_base_mib = 0;
static bool (*g_test_base_fits)(const common_params &) = nullptr;

void common_speculative_test_set_base_card(size_t mib, bool (*fits)(const common_params &)) {
    g_test_base_mib  = mib;
    g_test_base_fits = fits;
}

bool common_speculative_apply_model_default(common_params & params, const common_spec_card * card, bool base_env) {
    auto & spec = params.speculative;

    // no I/O when embedding mode is active
    if (params.model.path.empty() || spec_is_embedding_mode(params)) {
        return true;
    }

    // Even when the user explicitly passed --spec-type draft-dflash[,ngram-mod] -md <DFlash2 GGUF>,
    // keep architecture-specific DFlash 2 defaults active unless overridden:
    //   - qwen4exp: full DFlash 2 tuning (q4df49k shortlist, probabilistic, pipe, nucleus, lattice, copy-first/json)
    //   - nemochonk: probabilistic draft sampling (matching target sampling distribution; nucleus q enabled in draft ctor)
    if (!common_speculative_family_default_allowed(spec)) {
        common_speculative_tune_chosen_dflash(params);
        return true;
    }

    std::string arch;
    uint32_t n_nextn = 0;
    if (!common_speculative_read_arch_nextn(params.model.path, arch, n_nextn)) {
        return true; // the model load reports an unreadable file
    }

    const size_t min_gpu_mib = g_test_base_mib != 0 ? g_test_base_mib : common_arch_min_gpu_total_mib(params);
    if (llama_arch_byname() && arch == "qwen4exp" && common_speculative_apply_qwen4_dflash2_default(params, n_nextn, min_gpu_mib)) {
        return true;
    }

    if (common_speculative_family_default_skip_small_gpu(spec, arch, n_nextn, min_gpu_mib)) {
        LOG_INF("speculative: built-in MTP drafter auto-disabled for %s on %zu MiB GPU (<= 12 GB) to preserve MoE expert cache VRAM; "
                "pass --spec-type draft-mtp-adaptive --spec-draft-n-min-adaptive 2 (or LLAMA_ARG_SPEC_TYPE=draft-mtp-adaptive) to opt back in\n",
                arch.c_str(), min_gpu_mib);
        return true;
    }

    if (common_speculative_family_default_skip_mu_offload(params, arch)) {
        LOG_INF("speculative: built-in MTP auto-default skipped for %s (-np %d > 1 with offloaded MoE experts; "
                "pass --spec-type draft-mtp-adaptive to opt in)\n", arch.c_str(), params.n_parallel);
        return true;
    }

    const char * why = nullptr;
    const bool not_plain = llama_arch_byname() && arch == "qwen35moe" && n_nextn > 0 &&
        !common_speculative_qwen36_plain(params, card ? *card : spec_query_card(params), spec_file_mib(params.model.path), &why);
    if (not_plain) {
        LOG_INF("speculative: default MTP drafter off for %s: %s; --spec-type draft-mtp-adaptive turns it on\n", arch.c_str(), why);
    }
    // the base drafter only where memory permits: one slot, a 24 GB-class card, and the memory fit's own estimate fits
    const common_speculative_family_default * found = common_speculative_family_default_find(arch, n_nextn);
    const bool is_base = found == &common_speculative_base_default;
    // the structural base's drafter switches, before the estimate and the depth (not under a preset or in a replica)
    const bool early = base_env && found != nullptr && found->mtp_head && !not_plain && params.card_preset.empty() &&
            params.replicas != 1;
    bool base_unfit = false;
    if (is_base) {
        const char * why_not = spec_base_drafter_why_not(params, min_gpu_mib);
        if (why_not != nullptr) {
            LOG_INF("speculative: no default drafter for %s: %s; --spec-type draft-mtp-adaptive turns it on\n", arch.c_str(), why_not);
        }
        base_unfit = why_not != nullptr;
    }
    if (early && !base_unfit) {
        common_arch_base_drafter_apply(params, found->type);
    }
    if (is_base && !base_unfit) {
        const auto fits = [](const common_params & p) { return g_test_base_fits ? g_test_base_fits(p) : spec_base_drafter_fits(p); };
        // The confidence stop drafts deeper, with one rollback state per token: ask for the estimate with those states on top
        // of the 1,024 MiB reserve. Too big: the stop goes off and the estimate is the one without it.
        bool deep_fits = false;
        if (early && !(spec.user_set & COMMON_PARAMS_SPECULATIVE_USER_DRAFT_N_MAX) && common_q4s_pipestop::cfg().on &&
                common_arch_env_by_table("LLAMA_Q4S_PIPESTOP") && common_q4s_pipestop::cfg().n_max_default > found->n_max) {
            common_params deep = params;
            deep.speculative.types      = { found->type };
            deep.speculative.draft.n_max = common_q4s_pipestop::cfg().n_max_default;
            deep_fits = fits(deep);
            if (!deep_fits) {
                common_arch_base_drafter_stop_off();
                LOG_INF("speculative: no room for draft depth %d; no confidence stop\n", deep.speculative.draft.n_max);
            }
        }
        base_unfit = !deep_fits && !fits(params);
    }
    const common_speculative_family_default * row = not_plain || base_unfit ? nullptr : common_speculative_apply_family_default(spec, arch, n_nextn);
    if (row == nullptr) {
        if (early) {
            common_arch_base_drafter_revert();
        }
        common_speculative_apply_file_default(params, arch);
        if (spec.auto_file_default) {
            common_speculative_tune_chosen_dflash(params);
        }
        return true;
    }

    const bool adaptive = row->type == COMMON_SPECULATIVE_TYPE_DRAFT_MTP_ADAPTIVE;
    if (adaptive && (spec.draft.n_min_adaptive < 1 || spec.draft.n_min_adaptive > spec.draft.n_max)) {
        LOG_ERR("error: --spec-draft-n-min-adaptive must be in [1, --spec-draft-n-max]\n");
        return false;
    }

    spec.auto_family_default = true;
    spec.auto_base_default   = is_base;
    spec.auto_coverage_rule  = arch == "nemochonk";
    common_speculative_apply_mtp_sampling_default(params);

    const std::string n_min_adaptive = adaptive ? string_format(", n-min-adaptive %d", spec.draft.n_min_adaptive) : "";

    LOG_INF("speculative: %s on by default for %s (nextn=%u): %s, n-max %d%s, p-min %g, vocab map %s; --spec-type none disables\n",
            row->drafter, arch.c_str(), n_nextn,
            common_speculative_type_to_str(row->type).c_str(),
            spec.draft.n_max, n_min_adaptive.c_str(),
            (double) spec.draft.p_min,
            spec.draft.vocab_map.c_str());

    return true;
}

static bool spec_is_routed_expert_weight_name(const char * name) {
    if (name == nullptr) {
        return false;
    }
    const size_t len = std::strlen(name);
    if (len < 13 || std::strcmp(name + len - 7, ".weight") != 0) {
        return false;
    }
    return std::strstr(name, "ffn_up_exps") != nullptr ||
           std::strstr(name, "ffn_down_exps") != nullptr ||
           std::strstr(name, "ffn_gate_exps") != nullptr ||
           std::strstr(name, "ffn_gate_up_exps") != nullptr;
}

bool common_speculative_plan_compact_moe(common_params & params) {
    auto & d = params.speculative.draft;
    d.compact_moe             = false;
    d.compact_moe_load_mode   = LLAMA_COMPACT_DRAFT_MOE_LOAD_OFF;
    d.compact_moe_cache_mib   = 0;
    d.compact_moe_reserve_mib = 0;
    d.compact_moe_non_exp_mib = 0;
    d.compact_moe_exp_mib     = 0;

    if (params.n_gpu_layers == 0 || params.split_mode == LLAMA_SPLIT_MODE_TENSOR) {
        return false;
    }

    const bool has_draft = params.speculative.has_dft();
    const bool spec_mtp =
            std::find(params.speculative.types.begin(), params.speculative.types.end(),
                      COMMON_SPECULATIVE_TYPE_DRAFT_MTP) != params.speculative.types.end() ||
            std::find(params.speculative.types.begin(), params.speculative.types.end(),
                      COMMON_SPECULATIVE_TYPE_DRAFT_MTP_ADAPTIVE) != params.speculative.types.end();
    if (!has_draft && !spec_mtp) {
        return false;
    }

    const auto mode = llama_compact_draft_moe_env_mode();
    if (mode == llama_compact_draft_moe_mode::OFF) {
        return false;
    }

    const size_t min_gpu_mib = common_arch_min_gpu_total_mib(params);
    if (mode == llama_compact_draft_moe_mode::AUTO && !llama_compact_draft_moe_gpu_eligible(min_gpu_mib)) {
        return false;
    }

    const std::string & path = has_draft ? d.mparams.path : params.model.path;
    if (path.empty()) {
        return false;
    }

    gguf_context_ptr ctx(llama_model_load_metadata(path.c_str()));
    if (!ctx) {
        return false;
    }
    const int64_t arch_id = gguf_find_key(ctx.get(), "general.architecture");
    if (arch_id < 0 || gguf_get_kv_type(ctx.get(), arch_id) != GGUF_TYPE_STRING) {
        return false;
    }
    const std::string arch = gguf_get_val_str(ctx.get(), arch_id);
    const uint32_t n_block       = spec_gguf_get_uint(ctx.get(), arch + ".block_count");
    const uint32_t n_nextn       = spec_gguf_get_uint(ctx.get(), arch + ".nextn_predict_layers");
    const uint32_t n_expert      = spec_gguf_get_uint(ctx.get(), arch + ".expert_count");
    const uint32_t n_expert_used = spec_gguf_get_uint(ctx.get(), arch + ".expert_used_count");
    if (n_expert == 0 || n_block == 0) {
        return false;
    }
    if (!has_draft && (n_nextn == 0 || n_nextn > n_block)) {
        return false;
    }

    const int32_t draft_il_lo = has_draft ? 0 : (int32_t) (n_block - n_nextn);
    const int32_t draft_il_hi = (int32_t) n_block;

    size_t draft_expert_bytes     = 0;
    size_t draft_expert_q2_bytes  = 0;
    bool   all_q2_eligible        = true;
    size_t draft_non_expert_bytes = 0;
    int32_t first_exp_layer       = -1;
    size_t single_expert_bytes    = 0;
    size_t single_expert_q2_bytes = 0;

    auto scan_gguf = [&](const gguf_context * g) {
        const int64_t nt = gguf_get_n_tensors(g);
        for (int64_t i = 0; i < nt; ++i) {
            const char * tname = gguf_get_tensor_name(g, i);
            if (tname == nullptr) {
                continue;
            }
            const size_t tsz = gguf_get_tensor_size(g, i);
            int bid = -1;
            if (std::sscanf(tname, "blk.%d.", &bid) == 1) {
                if (bid < draft_il_lo || bid >= draft_il_hi) {
                    continue;
                }
                if (spec_is_routed_expert_weight_name(tname)) {
                    draft_expert_bytes += tsz;
                    const int64_t * ne   = gguf_get_tensor_ne(g, i);
                    const ggml_type ttype = gguf_get_tensor_type(g, i);
                    const int64_t ne0    = ne != nullptr && ne[0] > 0 ? ne[0] : 0;
                    const int64_t ne1    = ne != nullptr && ne[1] > 0 ? ne[1] : 1;
                    const int64_t ne_exp = ne != nullptr && ne[2] > 0 ? ne[2] : (int64_t) n_expert;

                    // Check Q2_K re-quantization eligibility (plain non-rotated types, K % 256 == 0, smaller than native).
                    const auto * tt = ggml_get_type_traits(ttype);
                    const bool q2_ok = ne0 > 0 && (ne0 % ggml_blck_size(GGML_TYPE_Q2_K) == 0) &&
                            !ggml_ai4_is_unit(ttype) && ggml_exl3_bits(ttype) == 0 &&
                            tt != nullptr && tt->to_float != nullptr &&
                            ggml_row_size(GGML_TYPE_Q2_K, ne0) < ggml_row_size(ttype, ne0);
                    const size_t tsz_q2 = q2_ok
                            ? (ggml_row_size(GGML_TYPE_Q2_K, ne0) * (size_t) ne1 * (size_t) ne_exp)
                            : tsz;
                    if (!q2_ok) {
                        all_q2_eligible = false;
                    }
                    draft_expert_q2_bytes += tsz_q2;

                    if (first_exp_layer < 0) {
                        first_exp_layer = bid;
                    }
                    if (bid == first_exp_layer && ne_exp > 0) {
                        single_expert_bytes    += tsz / (size_t) ne_exp;
                        single_expert_q2_bytes += tsz_q2 / (size_t) ne_exp;
                    }
                } else {
                    draft_non_expert_bytes += tsz;
                }
            } else if (has_draft) {
                // External -md MoE drafter: include non-block weights if not borrowed from target.
                if (std::strcmp(tname, "token_embd.weight") != 0 && std::strcmp(tname, "output.weight") != 0) {
                    draft_non_expert_bytes += tsz;
                }
            }
        }
    };

    scan_gguf(ctx.get());
    const uint32_t n_split = spec_gguf_get_uint(ctx.get(), "split.count");
    if (n_split > 1) {
        gguf_init_params gp = { /*.no_alloc =*/ true, /*.ctx =*/ nullptr };
        std::vector<char> prefix(path.size() + 64);
        if (llama_split_prefix(prefix.data(), prefix.size(), path.c_str(), 0, (int32_t) n_split) > 0) {
            std::vector<char> split_path(path.size() + 64);
            for (uint32_t s = 1; s < n_split; ++s) {
                if (llama_split_path(split_path.data(), split_path.size(), prefix.data(), (int32_t) s, (int32_t) n_split) <= 0) {
                    break;
                }
                gguf_context_ptr sctx(gguf_init_from_file(split_path.data(), gp));
                if (sctx) {
                    scan_gguf(sctx.get());
                }
            }
        }
    }

    if (draft_expert_bytes == 0) {
        return false;
    }

    // Estimate draft KV + indexer cache footprint (MiB) at the effective draft attention window.
    const bool small_card = min_gpu_mib > 0 && min_gpu_mib < 16384;
    const uint32_t eff_window = d.attn_window > 0
            ? (uint32_t) d.attn_window
            : (uint32_t) common_default_draft_window_cap(params.n_parallel, small_card);
    const uint32_t n_draft_layers = (uint32_t) std::max<int32_t>(1, draft_il_hi - draft_il_lo);
    const uint32_t head_k = spec_gguf_get_uint(ctx.get(), arch + ".attention.key_length");
    const uint32_t head_v = spec_gguf_get_uint(ctx.get(), arch + ".attention.value_length");
    const uint32_t idx_h  = spec_gguf_get_uint(ctx.get(), arch + ".attention.indexer.head_count");
    const uint32_t idx_d  = spec_gguf_get_uint(ctx.get(), arch + ".attention.indexer.key_length");
    // Approximate Q8_0/compressed draft KV (~1.1 B/elem) across draft layers; floor at 32 MiB.
    const uint64_t kv_elems = (uint64_t) eff_window * (uint64_t) std::max(1, params.n_parallel) *
            (uint64_t) n_draft_layers *
            ((uint64_t) std::max<uint32_t>(128u, head_k) + (uint64_t) std::max<uint32_t>(128u, head_v > 0 ? head_v : head_k) +
             (uint64_t) idx_h * (uint64_t) idx_d);
    const size_t draft_kv_est_mib = std::max<size_t>(32u, (size_t) ((kv_elems * 11ULL / 10ULL + (1ULL << 20) - 1ULL) >> 20));

    const bool sj_kvarn_4bit = params.sj_kvarn_bits_k > 0 && params.sj_kvarn_bits_k <= 4 &&
                               params.sj_kvarn_bits_v > 0 && params.sj_kvarn_bits_v <= 4;

    llama_compact_draft_moe_plan_in in;
    in.mode                   = mode;
    in.q2_mode                = llama_compact_draft_moe_env_q2_mode();
    in.gpu_total_mib          = min_gpu_mib;
    in.draft_expert_bytes     = draft_expert_bytes;
    in.draft_expert_q2_bytes  = all_q2_eligible ? draft_expert_q2_bytes : 0;
    in.draft_non_expert_bytes = draft_non_expert_bytes;
    in.single_expert_bytes    = single_expert_bytes;
    in.single_expert_q2_bytes = all_q2_eligible ? single_expert_q2_bytes : 0;
    in.n_expert_used          = n_expert_used > 0 ? n_expert_used : 8u;
    in.draft_kv_est_mib       = draft_kv_est_mib;
    in.is_external_draft      = has_draft;
    in.sj_kvarn_4bit          = sj_kvarn_4bit;
    in.n_ctx                  = (uint32_t) std::max(0, params.n_ctx);
    in.override_cache_mib     = llama_compact_draft_moe_env_mib();

    const llama_compact_draft_moe_plan plan = llama_compact_draft_moe_plan_compute(in);
    if (!plan.enabled) {
        return false;
    }

    d.compact_moe             = true;
    d.compact_moe_load_mode   = plan.load_mode;
    d.compact_moe_cache_mib   = (uint32_t) plan.cache_budget_mib;
    d.compact_moe_reserve_mib = (uint32_t) plan.auto_reserve_mib;
    d.compact_moe_non_exp_mib = (uint32_t) plan.non_expert_mib;
    d.compact_moe_exp_mib     = (uint32_t) plan.expert_mib;

    if (plan.in_vram_q2) {
        LOG_WRN("speculative: [COMPACT-MOE-DRAFTER] enabled IN-VRAM Q2_K (%s, GPU %zu MiB, 4-bit KV=%s): "
                "non-expert weights %.1f MiB + ALL drafter experts compressed in VRAM %.1f -> %.1f MiB (ZERO PCIe stalls) "
                "+ KV est ~%zu MiB (~%.2f GiB total VRAM; LLAMA_COMPACT_MOE_DRAFTER=0 disables)\n",
                has_draft ? "external -md" : "built-in MTP",
                min_gpu_mib, sj_kvarn_4bit ? "on" : "off",
                draft_non_expert_bytes / 1048576.0,
                draft_expert_bytes / 1048576.0,
                draft_expert_q2_bytes / 1048576.0,
                draft_kv_est_mib,
                plan.est_total_mib / 1024.0);
    } else {
        LOG_WRN("speculative: [COMPACT-MOE-DRAFTER] enabled TIERED%s (%s, GPU %zu MiB, 4-bit KV=%s): "
                "non-expert weights %.1f MiB + hot-expert GPU cache %zu MiB + KV est ~%zu MiB (~%.2f GiB total VRAM); "
                "cold drafter experts %.1f MiB in host RAM, trunk auto-reserve %zu MiB "
                "(LLAMA_COMPACT_MOE_DRAFTER=0 disables, LLAMA_COMPACT_MOE_DRAFTER_MIB=N overrides)\n",
                plan.tiered_q2 ? " Q2_K" : "",
                has_draft ? "external -md" : "built-in MTP",
                min_gpu_mib, sj_kvarn_4bit ? "on" : "off",
                draft_non_expert_bytes / 1048576.0,
                plan.cache_budget_mib,
                draft_kv_est_mib,
                plan.est_total_mib / 1024.0,
                (plan.tiered_q2 ? draft_expert_q2_bytes : draft_expert_bytes) / 1048576.0,
                plan.auto_reserve_mib);
    }
    return true;
}
