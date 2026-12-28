#include "server-idle-save.h"
#include "server-replica.h"

#include "arch-defaults.h"
#include "spec-defaults.h"
#include "gguf.h"
#include "../../src/llama-ext.h" // llama_arch_from_string, llama_arch_supports_sm_tensor

#include <algorithm>
#include <map>
#include <cctype>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <utility>
#include <fstream>
#include <regex>

#if defined(_WIN32)
#   ifndef WIN32_LEAN_AND_MEAN
#       define WIN32_LEAN_AND_MEAN
#   endif
#   ifndef NOMINMAX
#       define NOMINMAX
#   endif
#   include <windows.h>
#endif

#if !defined(_WIN32)
extern char ** environ; // TSP35 ONEGPU env snapshot (global scope: not inside the anonymous namespace)
#endif

namespace {

constexpr size_t k_prefix_hit_min_tokens        = 32;
constexpr float  k_prefix_hit_min_sim           = 0.10f;
constexpr float  k_prefix_hit_min_keep          = 0.50f;
constexpr size_t k_prefix_hit_max_evict_tokens  = 64;
constexpr size_t k_strong_hit_over_idle_tokens  = 256;
constexpr size_t k_max_ram_prompt_history       = 32;

// MCARD083 TSPAUTO1: 1-slot server on exactly 2 matched GPUs with a DENSE model that fits one card -> -sm tensor.
// Eligibility is by file metadata and shape, never by file name: dense (no or zero <arch>.expert_count), an architecture
// with -sm tensor support (llama_arch_supports_sm_tensor; covers qwen35 and dense qwen4exp files), no Hadamard folding,
// flash attention not disabled, no explicit split/device/offload flags, and a single-GPU fit probe that passes.
// Gate: 27B 1 user 100K chat ABBA, 2 cards vs 1 (lane MCARD083 rows BANDAB-AUTO1 / AUTO1-CONFIRM).
// Scope = what was measured: exactly 2 matched GPUs, Qwen dense archs (qwen35; qwen4exp dense files such as the coming
// Qwen4 27B dense), hidden size >= 5120 (27B class: the host-staged AllReduce per layer costs ~6-7% of a 27B round and
// would cost relatively more on smaller models). MoE is excluded until its own screen (Qwen4-35B-A3B tensor measured
// 0.5x of 1 card earlier). The plan pins the devices to the 2 matched local GPUs; RPC devices are never eligible.
// Default ON (Jake 12-09); LLAMA_TSPLIT_AUTO1=0 / off / false / no (any case) is the kill switch.
static bool tsplit_auto1_env_enabled() {
    std::string v = common_get_env("LLAMA_TSPLIT_AUTO1");
    std::transform(v.begin(), v.end(), v.begin(), [](unsigned char c) { return (char) std::tolower(c); });
    return !(v == "0" || v == "off" || v == "false" || v == "no");
}

static constexpr uint32_t k_auto1_min_embd = 5120;
static bool auto1_arch_allowed(const std::string & arch) {
    return arch == "qwen35" || arch == "qwen4exp";
}

bool auto1_model_ok(const std::string & path, std::string & arch_out, bool * looped_out = nullptr) {
    if (looped_out) {
        *looped_out = false;
    }
    gguf_context * g = llama_model_load_metadata(path.c_str());
    if (g == nullptr) {
        return false;
    }
    bool dense = false;
    const int64_t ka = gguf_find_key(g, "general.architecture");
    if (ka >= 0 && gguf_get_kv_type(g, ka) == GGUF_TYPE_STRING) {
        arch_out = gguf_get_val_str(g, ka);
        const int64_t ke = gguf_find_key(g, (arch_out + ".expert_count").c_str());
        dense = ke < 0;
        if (!dense) {
            const gguf_type t = gguf_get_kv_type(g, ke);
            dense = (t == GGUF_TYPE_UINT32 && gguf_get_val_u32(g, ke) == 0) ||
                    (t == GGUF_TYPE_INT32  && gguf_get_val_i32(g, ke) == 0);
        }
        // -sm tensor must be able to load this file: no Hadamard-folded weights, supported arch
        // (checked only for dense files: the arch probe can set tensor-split env defaults for some archs)
        if (dense && gguf_find_key(g, "prism.hadamard.version") >= 0) {
            dense = false;
        }
        if (dense && !auto1_arch_allowed(arch_out)) {
            dense = false;
        }
        // looped-core files run more than one pass unless LLAMA_LOOP_PASSES=1: -sm tensor refuses them (llama-model.cpp)
        if (dense && gguf_find_key(g, (arch_out + ".loop.start").c_str()) >= 0) {
            const char * lp = getenv("LLAMA_LOOP_PASSES");
            const int64_t kc = gguf_find_key(g, (arch_out + ".loop.count").c_str());
            uint32_t passes = (kc >= 0 && gguf_get_kv_type(g, kc) == GGUF_TYPE_UINT32) ? gguf_get_val_u32(g, kc) : 2;
            if (lp != nullptr && lp[0] != '\0') {
                passes = (uint32_t) std::max(0, atoi(lp));
            }
            if (passes > 1) {
                dense = false;
                if (looped_out) {
                    *looped_out = true;
                }
            }
        }
        if (dense) {
            const int64_t kn = gguf_find_key(g, (arch_out + ".embedding_length").c_str());
            uint32_t n_embd = 0;
            if (kn >= 0 && gguf_get_kv_type(g, kn) == GGUF_TYPE_UINT32) {
                n_embd = gguf_get_val_u32(g, kn);
            } else if (kn >= 0 && gguf_get_kv_type(g, kn) == GGUF_TYPE_INT32) {
                n_embd = (uint32_t) std::max<int32_t>(0, gguf_get_val_i32(g, kn));
            }
            dense = n_embd >= k_auto1_min_embd;
        }
        const llm_arch arch = dense ? llama_arch_from_string(arch_out) : LLM_ARCH_UNKNOWN;
        if (dense && (arch == LLM_ARCH_UNKNOWN || !llama_arch_supports_sm_tensor(arch))) {
            dense = false;
        }
    }
    gguf_free(g);
    return dense;
}

// the gates measured two identical cards; mixed cards (different model or VRAM) and 3+ cards keep the current behaviour
bool auto1_gpus_matched(const std::vector<server_tsplit_auto1_gpu> & gpus) {
    if (gpus.size() != 2) {
        return false;
    }
    for (const auto & g : gpus) {
        if (!g.local) {
            return false;  // RPC devices (e.g. a GPU-less client with --rpc): host-staged AllReduce over the network, never measured
        }
    }
    for (size_t i = 1; i < gpus.size(); ++i) {
        if (gpus[i].desc != gpus[0].desc || gpus[i].total != gpus[0].total) {
            return false;
        }
    }
    return true;
}

static std::vector<server_tsplit_auto1_gpu> tsplit_auto1_gpu_info(const std::vector<ggml_backend_dev_t> & gpus) {
    std::vector<server_tsplit_auto1_gpu> out;
    for (ggml_backend_dev_t d : gpus) {
        size_t f = 0, t = 0;
        ggml_backend_dev_memory(d, &f, &t);
        ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(d);
        const bool rpc = reg != nullptr && std::strcmp(ggml_backend_reg_name(reg), "RPC") == 0;
        out.push_back({ ggml_backend_dev_description(d), t, !rpc });
    }
    return out;
}

bool has_explicit_tensor_split(const common_params & params);
bool has_explicit_tbo(const common_params & params);

// parameter conditions (no GPU or file access): one slot, nothing the user pinned, and what -sm tensor needs to load
bool auto1_params_ok(const common_params & p) {
    return p.n_parallel < 2 && !p.split_mode_explicit &&
           !has_explicit_tensor_split(p) && p.main_gpu == 0 &&
           !p.n_cpu_moe_set && !p.n_cpu_moe_auto && !has_explicit_tbo(p) &&
           !p.no_kv_offload && p.n_gpu_layers != 0 &&
           p.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_DISABLED && // -sm tensor requires flash attention
           p.mmproj.path.empty() && p.speculative.draft.mparams.path.empty() &&
           p.devices.empty(); // explicit --device: the user picked the devices, keep the current behaviour
}

// any RPC device registered (--rpc): the user asked for remote devices, keep the current behaviour
static bool auto1_rpc_registered() {
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(ggml_backend_dev_get(i));
        if (reg != nullptr && std::strcmp(ggml_backend_reg_name(reg), "RPC") == 0) {
            return true;
        }
    }
    return false;
}

// TSP35 ONEGPU: default ON; LLAMA_ONEGPU_AUTO=0 / off / false / no (any case) keeps the layer split for 1-slot MoE files
static bool onegpu_auto_env_enabled() {
    std::string v = common_get_env("LLAMA_ONEGPU_AUTO");
    std::transform(v.begin(), v.end(), v.begin(), [](unsigned char c) { return (char) std::tolower(c); });
    return !(v == "0" || v == "off" || v == "false" || v == "no");
}

// nothing the user pinned (same rules as the looped/AUTO1 paths, minus the -sm tensor-only needs: flash attention,
// no projector, no external draft model; those all run on one GPU)
static bool onegpu_params_ok(const common_params & p) {
    return p.n_parallel < 2 && !p.split_mode_explicit && !has_explicit_tensor_split(p) && p.main_gpu == 0 &&
           !p.n_cpu_moe_set && !p.n_cpu_moe_auto && !has_explicit_tbo(p) && !p.no_kv_offload && p.n_gpu_layers != 0 &&
           p.devices.empty() && p.mmproj_device == nullptr &&
           p.speculative.draft.devices.empty() && p.speculative.draft.n_gpu_layers == -1 && // -devd / -ngld pin the drafter
           p.speculative.draft.mparams.path.empty(); // an explicit -md drafter is placed across the GPUs by the server: keep the old path
}

// qwen4exp file with experts (expert_count > 0), by metadata only; arch_out gets the architecture name, n_layer_out the
// block count (0 when absent) so a partial -ngl N can be told from "all layers"
static bool onegpu_moe_model_ok(const std::string & path, std::string & arch_out, uint32_t * n_layer_out = nullptr) {
    gguf_context * g = llama_model_load_metadata(path.c_str());
    if (g == nullptr) {
        return false;
    }
    bool moe = false;
    const int64_t ka = gguf_find_key(g, "general.architecture");
    if (ka >= 0 && gguf_get_kv_type(g, ka) == GGUF_TYPE_STRING) {
        arch_out = gguf_get_val_str(g, ka);
        const int64_t ke = gguf_find_key(g, (arch_out + ".expert_count").c_str());
        if (arch_out == "qwen4exp" && ke >= 0) {
            const gguf_type t = gguf_get_kv_type(g, ke);
            moe = (t == GGUF_TYPE_UINT32 && gguf_get_val_u32(g, ke) > 0) ||
                  (t == GGUF_TYPE_INT32  && gguf_get_val_i32(g, ke) > 0);
        }
        const int64_t kb = gguf_find_key(g, (arch_out + ".block_count").c_str());
        if (n_layer_out && kb >= 0) {
            const gguf_type t = gguf_get_kv_type(g, kb);
            *n_layer_out = t == GGUF_TYPE_UINT32 ? gguf_get_val_u32(g, kb) :
                           t == GGUF_TYPE_INT32  ? (uint32_t) std::max<int32_t>(0, gguf_get_val_i32(g, kb)) : 0;
        }
    }
    gguf_free(g);
    return moe;
}

// TSP35 ONEGPU: whole-process environment snapshot, so a probe that applies the drafter defaults (which may set env
// such as LLAMA_UB_SMALL_CARD_CAP) leaves no trace when the model does not fit one GPU and the layer split is kept
static std::map<std::string, std::string> onegpu_env_snapshot() {
    std::map<std::string, std::string> out;
#if defined(_WIN32)
    char ** env = _environ;
#else
    char ** env = environ;
#endif
    for (char ** e = env; e != nullptr && *e != nullptr; ++e) {
        const char * eq = std::strchr(*e, '=');
        if (eq != nullptr && eq != *e) {
            out.emplace(std::string(*e, eq - *e), std::string(eq + 1));
        }
    }
    return out;
}

// exact value, including a variable set to the empty string (common_set_env("") would unset it); Windows keeps no
// empty variables, so there an empty value stays unset as before
static void onegpu_env_put(const std::string & name, const std::string & value) {
#if defined(_WIN32)
    _putenv_s(name.c_str(), value.c_str());
#else
    setenv(name.c_str(), value.c_str(), 1);
#endif
}

// runs at server start before any worker thread exists (the plan is built before the model loads), so no lock is taken
static void onegpu_env_restore(const std::map<std::string, std::string> & before) {
    const auto now = onegpu_env_snapshot();
    for (const auto & kv : now) {
        if (before.find(kv.first) == before.end()) {
            common_set_env(kv.first, std::string()); // set by the probe: unset it again
        }
    }
    for (const auto & kv : before) {
        auto it = now.find(kv.first);
        if (it == now.end() || it->second != kv.second) {
            onegpu_env_put(kv.first, kv.second);
        }
    }
}

// re-apply what changed between two snapshots (from -> to) onto the current environment: the fit probe's own model
// load sets env through once-only setters (llama_qwen4exp_apply_runtime_defaults: GGML_CUDA_TOPK_AMPERE, ...) that
// never run again, so the load needs what the probe left (OG35F: dropping them turned the fused hist Top-K off)
static void onegpu_env_reapply_delta(const std::map<std::string, std::string> & from,
                                     const std::map<std::string, std::string> & to) {
    for (const auto & kv : to) {
        auto it = from.find(kv.first);
        if (it == from.end() || it->second != kv.second) {
            onegpu_env_put(kv.first, kv.second);
        }
    }
    for (const auto & kv : from) {
        if (to.find(kv.first) == to.end()) {
            common_set_env(kv.first, std::string());
        }
    }
}

// all layers on the GPU: -ngl unset/auto (< 0) or above the block count (n_layer 0 = unknown -> only < 0 passes)
static bool onegpu_ngl_ok(int32_t n_gpu_layers, uint32_t n_layer) {
    return n_gpu_layers < 0 || (n_layer > 0 && n_gpu_layers > (int32_t) n_layer);
}

bool replica_auto_env_enabled() {
    const std::string v = common_get_env("LLAMA_REPLICA_AUTO");
    if (v.empty()) {
        return true;
    }
    std::string lower = v;
    std::transform(lower.begin(), lower.end(), lower.begin(), [](unsigned char c) {
        return (char) std::tolower(c);
    });
    return !(lower == "0" || lower == "off" || lower == "false" || lower == "no");
}

bool has_explicit_tensor_split(const common_params & params) {
    for (size_t i = 0; i < llama_max_devices(); ++i) {
        if (params.tensor_split[i] != 0.0f) {
            return true;
        }
    }
    return false;
}

bool has_explicit_tbo(const common_params & params) {
    return !params.tensor_buft_overrides.empty() && params.tensor_buft_overrides[0].pattern != nullptr;
}

size_t common_prefix_len(const llama_tokens & a, const llama_tokens & b) {
    const size_t n = std::min(a.size(), b.size());
    size_t i = 0;
    while (i < n && a[i] == b[i]) {
        ++i;
    }
    return i;
}

std::vector<int32_t> slice_slot_ctx(const std::vector<int32_t> & all, int slot_offset, int n_parallel_r) {
    if (all.empty() || slot_offset < 0 || n_parallel_r <= 0 ||
            (size_t) slot_offset + (size_t) n_parallel_r > all.size()) {
        return {};
    }
    return std::vector<int32_t>(
        all.begin() + slot_offset,
        all.begin() + slot_offset + n_parallel_r);
}

common_params make_replica_params(
        const common_params & base,
        ggml_backend_dev_t dev,
        int replica_idx,
        int slot_offset,
        int n_replicas,
        int n_parallel_r,
        int total_parallel) {
    common_params rp = base;
    rp.devices     = { dev, nullptr };
    rp.split_mode  = LLAMA_SPLIT_MODE_NONE;
    rp.main_gpu    = 0;
    rp.replicas    = 1;
    rp.n_parallel  = n_parallel_r;
    std::fill(std::begin(rp.tensor_split), std::end(rp.tensor_split), 0.0f);

    if (rp.sleep_idle_seconds >= 0) {
        rp.sleep_idle_seconds = -1;
    }

    if (!base.slot_ctx.empty()) {
        rp.slot_ctx = slice_slot_ctx(base.slot_ctx, slot_offset, n_parallel_r);
    }

    if (!rp.slot_ctx.empty()) {
        int64_t sum_r = 0;
        int32_t n_shared_r = 0;
        for (const int32_t c : rp.slot_ctx) {
            sum_r += c;
            n_shared_r += (c == 0);
        }
        if (n_shared_r == 0) {
            rp.n_ctx = (int32_t) std::min<int64_t>(sum_r, std::numeric_limits<int32_t>::max());
        } else if (base.n_ctx > 0) {
            int64_t total_reserved = 0;
            int32_t total_shared   = 0;
            for (const int32_t c : base.slot_ctx) {
                total_reserved += c;
                total_shared   += (c == 0);
            }
            const int64_t shared_pool = std::max<int64_t>(0, (int64_t) base.n_ctx - total_reserved);
            const int64_t share_r = total_shared > 0
                ? (shared_pool * n_shared_r + total_shared - 1) / total_shared
                : 0;
            rp.n_ctx = (int32_t) std::min<int64_t>(sum_r + share_r, std::numeric_limits<int32_t>::max());
        }
    } else if (base.n_ctx > 0) {
        const int64_t scaled = ((int64_t) base.n_ctx * n_parallel_r + total_parallel - 1) / total_parallel;
        rp.n_ctx = (int32_t) std::min<int64_t>(scaled, std::numeric_limits<int32_t>::max());
    }
    if (rp.n_ctx > 0 && (uint32_t) rp.fit_params_min_ctx != UINT32_MAX && rp.fit_params_min_ctx > rp.n_ctx) {
        rp.fit_params_min_ctx = rp.n_ctx;
    }

    if (base.fit_params_target_explicit && (size_t) replica_idx < base.fit_params_target.size()) {
        rp.fit_params_target[0] = base.fit_params_target[replica_idx];
    }
    if ((size_t) replica_idx < base.fit_params_mmproj.size()) {
        rp.fit_params_mmproj[0] = base.fit_params_mmproj[replica_idx];
    }

    const bool mmproj_dynamic_eff = common_mmproj_dynamic_effective(rp);
    if (!rp.mmproj.path.empty() && (rp.mmproj_use_gpu || rp.mmproj_vram_swap) &&
            (mmproj_dynamic_eff || !base.mmproj_device_explicit || rp.mmproj_device == nullptr)) {
        rp.mmproj_device = dev;
    }

    if (rp.cache_ram_mib > 0) {
        rp.cache_ram_mib = std::max(1, rp.cache_ram_mib / std::max(1, n_replicas));
    }
    {
        // [PARK] each replica gets its share of the pinned park pool, as of --cache-ram
        const char * e = getenv("LLAMA_SERVER_PARK_MIB");
        int32_t park = rp.park_mib >= 0 ? rp.park_mib : (e && *e ? std::max(0, atoi(e)) : 0);
        server_idle_save save;
        save.read_env();
        if (rp.park_mib < 0 && e == nullptr && save.mode > 0) { // one automatic pool, shared out
            uint64_t total = 0, avail = 0;
            common_host_memory(total, avail);
            park = server_idle_save::pool_auto_mib(total, avail);
        }
        rp.park_mib = park > 0 ? std::max(256, park / std::max(1, n_replicas)) : 0;
    }

    // Single-slot replicas unlock single-user optimizations (such as Qwen4 DFlash 2 and 24dense 1-slot tuning)
    // unless the user explicitly forced the multi-slot knobs on the CLI.
    if (n_parallel_r == 1) {
        if (rp.card_preset == "24dense") {
            if (!rp.gdn_replay_explicit) {
                rp.gdn_replay = false;
            }
            if (!rp.spec_draft_window_explicit) {
                rp.speculative.draft.attn_window = 0;
                rp.draft_window_ladder.clear();
            }
            const bool adaptive_mtp = std::find(rp.speculative.types.begin(), rp.speculative.types.end(),
                    COMMON_SPECULATIVE_TYPE_DRAFT_MTP_ADAPTIVE) != rp.speculative.types.end();
            if (adaptive_mtp && !rp.speculative.has_dft() && !rp.spec_draft_depth_explicit) {
                rp.speculative.draft.n_min_adaptive = 3;
                rp.speculative.draft.n_max          = 7;
            }
            if (!rp.ubatch_size_explicit && !rp.batch_size_explicit) {
                rp.n_ubatch = std::min(2048, rp.n_batch);
            }
        } else if (!rp.spec_draft_window_explicit && !rp.speculative.has_dft() &&
                rp.sj_kvarn_bits_k > 0 && rp.sj_kvarn_bits_v > 0 &&
                (rp.card_preset.empty() || string_starts_with(rp.card_preset, "24")) &&
                rp.n_ctx > 0 && rp.n_ctx <= 262144) {
            rp.speculative.draft.attn_window = 0;
            rp.draft_window_ladder.clear();
        }
    }

    // Re-apply speculative model defaults in the context of THIS single-GPU replica.
    if (rp.speculative.has_dft() || !rp.speculative.draft.devices.empty()) {
        rp.speculative.draft.devices = { dev, nullptr };
    }

    if (!common_speculative_apply_model_default(rp)) {
        // Caller checks model compatibility; keep original spec settings if metadata failed.
        SRV_WRN("replica %d: speculative default check returned false\n", replica_idx);
    }

    if (rp.speculative.has_dft()) {
        rp.speculative.draft.devices = { dev, nullptr };
    }

    return rp;
}

} // namespace

bool server_tsplit_auto1_env_enabled() { return tsplit_auto1_env_enabled(); }
bool server_tsplit_auto1_params_ok(const common_params & p) { return auto1_params_ok(p); }
bool server_tsplit_auto1_gpus_matched(const std::vector<server_tsplit_auto1_gpu> & gpus) { return auto1_gpus_matched(gpus); }
bool server_tsplit_auto1_model_ok(const std::string & path, std::string & arch_out, bool * looped_out) { return auto1_model_ok(path, arch_out, looped_out); }
bool server_onegpu_auto_env_enabled() { return onegpu_auto_env_enabled(); }
bool server_onegpu_ngl_ok(int32_t n_gpu_layers, uint32_t n_layer) { return onegpu_ngl_ok(n_gpu_layers, n_layer); }
std::map<std::string, std::string> server_onegpu_env_snapshot() { return onegpu_env_snapshot(); }
void server_onegpu_env_reapply_delta(const std::map<std::string, std::string> & from,
                                     const std::map<std::string, std::string> & to) { onegpu_env_reapply_delta(from, to); }
void server_onegpu_env_restore(const std::map<std::string, std::string> & before) { onegpu_env_restore(before); }
bool server_onegpu_params_ok(const common_params & p) { return onegpu_params_ok(p); }
bool server_onegpu_moe_model_ok(const std::string & path, std::string & arch_out, uint32_t * n_layer_out) { return onegpu_moe_model_ok(path, arch_out, n_layer_out); }

std::vector<ggml_backend_dev_t> server_replica_detect_gpu_devices(const common_params & params) {
    ggml_backend_load_all();

    std::vector<ggml_backend_dev_t> gpu_devs;
    std::vector<ggml_backend_dev_t> rpc_devs;

    auto push_unique = [](std::vector<ggml_backend_dev_t> & list, ggml_backend_dev_t dev) {
        if (dev == nullptr) {
            return;
        }
        ggml_backend_dev_props props = {};
        ggml_backend_dev_get_props(dev, &props);
        const bool dup = std::any_of(list.begin(), list.end(), [&](ggml_backend_dev_t existing) {
            if (existing == dev) {
                return true;
            }
            ggml_backend_dev_props ex_props = {};
            ggml_backend_dev_get_props(existing, &ex_props);
            return props.device_id != nullptr && ex_props.device_id != nullptr &&
                   std::strcmp(props.device_id, ex_props.device_id) == 0;
        });
        if (!dup) {
            list.push_back(dev);
        }
    };

    if (!params.devices.empty()) {
        for (ggml_backend_dev_t dev : params.devices) {
            if (dev == nullptr) {
                break;
            }
            if (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_GPU) {
                push_unique(gpu_devs, dev);
            }
        }
        return gpu_devs;
    }

    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        if (dev == nullptr || ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_GPU) {
            continue;
        }
        ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
        if (reg != nullptr && std::strcmp(ggml_backend_reg_name(reg), "RPC") == 0) {
            push_unique(rpc_devs, dev);
        } else {
            push_unique(gpu_devs, dev);
        }
    }

    return !gpu_devs.empty() ? gpu_devs : rpc_devs;
}

bool server_replica_auto_params_ok(const common_params & base_params) {
    return !has_explicit_tensor_split(base_params) &&
           base_params.main_gpu == 0 &&
           !base_params.n_cpu_moe_set &&
           !base_params.n_cpu_moe_auto &&
           !has_explicit_tbo(base_params) &&
           !base_params.no_kv_offload &&
           base_params.n_gpu_layers != 0;
}

bool server_replica_auto_mmproj_allowed(const common_params & base_params, ggml_backend_dev_t first_gpu) {
    if (base_params.mmproj.path.empty() || base_params.mmproj_device == nullptr) {
        return true;
    }
    if (base_params.mmproj_device_explicit && !common_mmproj_dynamic_effective(base_params)) {
        return false;
    }
    return base_params.mmproj_device == first_gpu;
}

std::vector<int> server_replica_partition_slots(
        const std::vector<int32_t> & slot_ctx,
        int32_t total_n_ctx,
        int total_slots,
        int n_replicas) {
    std::vector<int> counts;
    if (n_replicas <= 0 || total_slots <= 0) {
        return counts;
    }
    const int base_slots = total_slots / n_replicas;
    const int rem_slots  = total_slots % n_replicas;
    counts.resize((size_t) n_replicas);
    for (int r = 0; r < n_replicas; ++r) {
        counts[(size_t) r] = base_slots + (r < rem_slots ? 1 : 0);
    }

    if (n_replicas == 1 || total_slots <= n_replicas || (int) slot_ctx.size() != total_slots) {
        return counts;
    }

    int64_t total_reserved = 0;
    int32_t total_shared   = 0;
    for (const int32_t c : slot_ctx) {
        if (c > 0) {
            total_reserved += c;
        } else {
            total_shared += 1;
        }
    }
    int64_t shared_w = 1;
    if (total_shared > 0) {
        if (total_n_ctx > 0) {
            const int64_t shared_pool = std::max<int64_t>(0, (int64_t) total_n_ctx - total_reserved);
            shared_w = std::max<int64_t>(1, (shared_pool + total_shared - 1) / total_shared);
        } else if (total_reserved > 0 && total_slots > total_shared) {
            shared_w = std::max<int64_t>(1, total_reserved / (total_slots - total_shared));
        }
    }

    const int N = total_slots;
    const int R = n_replicas;
    std::vector<int64_t> prefix((size_t) N + 1, 0);
    for (int i = 0; i < N; ++i) {
        const int64_t w = slot_ctx[(size_t) i] > 0 ? (int64_t) slot_ctx[(size_t) i] : shared_w;
        prefix[(size_t) i + 1] = prefix[(size_t) i] + w;
    }

    // Pass 1: exact contiguous DP minimizing max_r(sum_ctx(replica_r)).
    constexpr int64_t k_inf = std::numeric_limits<int64_t>::max() / 4;
    std::vector<std::vector<int64_t>> dp_max((size_t) R + 1, std::vector<int64_t>((size_t) N + 1, k_inf));
    dp_max[0][0] = 0;
    for (int r = 1; r <= R; ++r) {
        for (int j = r; j <= N - (R - r); ++j) {
            int64_t best = k_inf;
            for (int i = r - 1; i < j; ++i) {
                const int64_t seg  = prefix[(size_t) j] - prefix[(size_t) i];
                const int64_t cand = std::max(dp_max[(size_t) r - 1][(size_t) i], seg);
                if (cand < best) {
                    best = cand;
                }
            }
            dp_max[(size_t) r][(size_t) j] = best;
        }
    }
    const int64_t opt_max_ctx = dp_max[(size_t) R][(size_t) N];

    // Pass 2: among all contiguous partitions with every replica's sum_ctx <= opt_max_ctx,
    // minimize sum_r(cnt_r^2) to balance slot counts (front-loaded on exact ties).
    std::vector<std::vector<int64_t>> dp_sq((size_t) R + 1, std::vector<int64_t>((size_t) N + 1, k_inf));
    std::vector<std::vector<int>>     parent((size_t) R + 1, std::vector<int>((size_t) N + 1, -1));
    dp_sq[0][0] = 0;
    for (int r = 1; r <= R; ++r) {
        for (int j = r; j <= N - (R - r); ++j) {
            int64_t best_sq = k_inf;
            int     best_i  = -1;
            for (int i = j - 1; i >= r - 1; --i) {
                const int64_t seg = prefix[(size_t) j] - prefix[(size_t) i];
                if (seg > opt_max_ctx || dp_sq[(size_t) r - 1][(size_t) i] >= k_inf) {
                    continue;
                }
                const int64_t cnt = (int64_t) (j - i);
                const int64_t sq  = dp_sq[(size_t) r - 1][(size_t) i] + cnt * cnt;
                if (sq < best_sq) {
                    best_sq = sq;
                    best_i  = i;
                }
            }
            dp_sq[(size_t) r][(size_t) j]  = best_sq;
            parent[(size_t) r][(size_t) j] = best_i;
        }
    }

    if (parent[(size_t) R][(size_t) N] < 0) {
        return counts;
    }

    int cur = N;
    for (int r = R; r >= 1; --r) {
        const int prev = parent[(size_t) r][(size_t) cur];
        counts[(size_t) r - 1] = cur - prev;
        cur = prev;
    }
    return counts;
}

common_params server_replica_make_params_for_test(
        const common_params & base,
        ggml_backend_dev_t dev,
        int replica_idx,
        int slot_offset,
        int n_replicas,
        int replica_slots,
        int total_slots) {
    return make_replica_params(base, dev, replica_idx, slot_offset, n_replicas, replica_slots, total_slots);
}

// ---------------------------------------------------------------------------------------------------------------------
// TSP-DPENGINE RAM guard (explicit replica mode only). Default ON: it only refuses a start whose per-replica host-RAM weight
// copies cannot fit (that start would swap or be OOM-killed); LLAMA_REPLICA_RAM_CHECK=0 is the kill switch.

static std::string replica_lower(std::string v) {
    for (auto & c : v) {
        c = (char) std::tolower((unsigned char) c);
    }
    return v;
}

static uint64_t replica_sat_add(uint64_t a, uint64_t b) { return a > UINT64_MAX - b ? UINT64_MAX : a + b; }
static uint64_t replica_sat_mul(uint64_t a, uint64_t b) { return b != 0 && a > UINT64_MAX / b ? UINT64_MAX : a * b; }

// true when a host override names MTP block `bid` explicitly: "nextn", or "blk.<bid>" / "blk\.<bid>" / "blk[.]<bid>" not followed
// by another digit or a wildcard, and no wildcard block index (blk.\d / blk.[...]). Same rule as llama_ot_skipped_for_kept_mtp.
static bool replica_pattern_names_block(const std::string & pat, int bid) {
    if (pat.find("nextn") != std::string::npos) {
        return true;
    }
    for (const char * w : { "blk.\\d", "blk\\.\\d", "blk[.]\\d", "blk.[", "blk\\.[", "blk[.][" }) {
        if (pat.find(w) != std::string::npos) {
            return false;
        }
    }
    const std::string id = std::to_string(bid);
    for (const std::string & pfx : { "blk." + id, "blk\\." + id, "blk[.]" + id }) {
        for (size_t at = pat.find(pfx); at != std::string::npos; at = pat.find(pfx, at + 1)) {
            const char next = at + pfx.size() < pat.size() ? pat[at + pfx.size()] : '\0';
            if ((next < '0' || next > '9') && next != '?' && next != '*' && next != '{') {
                return true;
            }
        }
    }
    return false;
}

uint64_t server_replica_host_bytes(const std::vector<server_replica_ram_tensor> & tensors,
                                   const std::vector<server_replica_ram_override> & overrides,
                                   const std::string & arch, uint32_t n_layer, uint32_t n_mtp, int32_t n_gpu_layers,
                                   int * n_host_tensors) {
    std::vector<std::regex> rx;
    rx.reserve(overrides.size());
    for (const auto & o : overrides) {
        try {
            rx.emplace_back(o.pattern);
        } catch (const std::regex_error &) {
            rx.emplace_back("(?!)"); // matches nothing; the loader reports the bad pattern at load time
        }
    }
    const uint32_t mtp_first = n_mtp > 0 && n_mtp <= n_layer ? n_layer - n_mtp : n_layer;
    // src/llama-model.cpp: i_gpu_start = max(n_layer + 1 - ngl, 0); -ngl counts the output layer (il = n_layer) too.
    // ngl < 0 = auto / all: no layer is counted (auto-fit placement is not predicted here).
    const int64_t gpu_start = n_gpu_layers >= 0 ? std::max<int64_t>((int64_t) n_layer + 1 - n_gpu_layers, 0) : 0;
    uint64_t total = 0;
    int      count = 0;
    for (const auto & t : tensors) {
        int64_t il = -1; // repeating block id; n_layer for the output layer; -1 for the input layer / globals
        if (t.name.rfind("blk.", 0) == 0) {
            il = std::atoll(t.name.c_str() + 4);
        } else if (t.name.rfind("output", 0) == 0) {
            il = n_layer;
        }
        std::string match = t.name;
        const size_t hot = arch == "nemochonk" ? match.find("_exps_hot.") : std::string::npos;
        if (hot != std::string::npos) {
            match = match.substr(0, hot) + "_exps_cold." + match.substr(hot + 10); // nc_override_match_name
        }
        int ov = -1; // the loader checks overrides before the layer placement; first match wins
        for (size_t i = 0; i < overrides.size(); ++i) {
            if (!std::regex_search(match, rx[i])) {
                continue;
            }
            if (overrides[i].host && il >= (int64_t) mtp_first && il >= gpu_start && il < (int64_t) n_layer &&
                    !replica_pattern_names_block(overrides[i].pattern, (int) il)) {
                continue; // a blanket host override leaves an MTP block on a GPU layer alone
            }
            ov = (int) i;
            break;
        }
        const bool on_host = ov >= 0 ? overrides[(size_t) ov].host : (il >= 0 && il < gpu_start);
        if (on_host) {
            total = replica_sat_add(total, t.bytes);
            count++;
        }
    }
    if (n_host_tensors) {
        *n_host_tensors = count;
    }
    return total;
}

std::string server_replica_ram_verdict(uint64_t per_replica, int n_replicas, uint64_t overhead, uint64_t avail,
                                       uint64_t margin) {
    if (per_replica == 0 || avail == 0 || n_replicas < 2) {
        return ""; // no host weights to copy, or the free RAM is unknown: nothing to guard
    }
    const double gib  = 1024.0 * 1024.0 * 1024.0;
    const uint64_t need = replica_sat_mul((uint64_t) n_replicas, replica_sat_add(per_replica, overhead));
    const uint64_t budget = avail > margin ? avail - margin : 0;
    if (need <= budget) {
        return "";
    }
    char buf[640];
    std::snprintf(buf, sizeof(buf),
            "multi-replica: %d replicas x (%.2f GiB host-RAM weights + %.1f GiB overhead) = %.1f GiB, but only %.1f GiB "
            "RAM is available (%.1f GiB free - %.1f GiB margin). Every replica keeps its own copy of the weights that stay "
            "in host RAM (--cpu-moe / --n-cpu-moe / -ot ...=CPU / -ngl), so this would swap. Use one engine over the GPUs "
            "(-sm tensor or -sm layer, no --replicas), fewer replicas, or LLAMA_REPLICA_RAM_CHECK=0 to start anyway",
            n_replicas, per_replica / gib, overhead / gib, need / gib, budget / gib, avail / gib, margin / gib);
    return buf;
}

uint64_t server_replica_available_ram() {
#if defined(_WIN32)
    MEMORYSTATUSEX st = {};
    st.dwLength = sizeof(st);
    return GlobalMemoryStatusEx(&st) ? (uint64_t) st.ullAvailPhys : 0;
#elif defined(__linux__)
    std::ifstream f("/proc/meminfo");
    std::string line;
    while (std::getline(f, line)) {
        if (line.rfind("MemAvailable:", 0) == 0) {
            const uint64_t avail = (uint64_t) std::strtoull(line.c_str() + 13, nullptr, 10) * 1024;
            uint64_t limit = 0, room = 0; // the memory limit of a container or systemd unit, which /proc/meminfo does not show
            return llama_host_ram_cgroup(&limit, &room) ? std::max<uint64_t>(1, std::min(avail, room)) : avail;
        }
    }
    return 0;
#else
    return 0;
#endif
}

uint64_t server_replica_ram_env_bytes(const char * name, uint64_t def_mib) {
    constexpr uint64_t MiB = 1024 * 1024;
    constexpr uint64_t max_mib = 1ull << 30; // 1 PiB: anything larger is a typo, not a RAM size
    const std::string v = common_get_env(name);
    if (!v.empty() && v.find_first_not_of("0123456789") == std::string::npos && v.size() <= 10) {
        const uint64_t x = std::strtoull(v.c_str(), nullptr, 10);
        if (x <= max_mib) {
            return x * MiB;
        }
    }
    return def_mib * MiB; // unset or invalid (negative, non-numeric, too large): the default, in bytes
}

bool server_replica_ram_check_enabled() {
    const std::string v = replica_lower(common_get_env("LLAMA_REPLICA_RAM_CHECK"));
    return !(v == "0" || v == "off" || v == "false" || v == "no");
}

bool server_replica_model_tensors(const std::string & path, std::string & arch, uint32_t & n_layer, uint32_t & n_mtp,
                                  std::vector<server_replica_ram_tensor> & tensors) {
    tensors.clear();
    arch.clear();
    n_layer = n_mtp = 0;
    gguf_context * g = llama_model_load_metadata(path.c_str());
    if (g == nullptr) {
        return false;
    }
    auto get_u32 = [](gguf_context * c, const std::string & key) -> uint32_t {
        const int64_t k = gguf_find_key(c, key.c_str());
        if (k < 0) {
            return 0;
        }
        switch (gguf_get_kv_type(c, k)) {
            case GGUF_TYPE_UINT32: return gguf_get_val_u32(c, k);
            case GGUF_TYPE_INT32:  return (uint32_t) std::max(0, gguf_get_val_i32(c, k));
            case GGUF_TYPE_UINT16: return gguf_get_val_u16(c, k);
            default:               return 0;
        }
    };
    auto add = [&](gguf_context * c) {
        const int64_t nt = gguf_get_n_tensors(c);
        for (int64_t i = 0; i < nt; ++i) {
            tensors.push_back({ gguf_get_tensor_name(c, i), (uint64_t) gguf_get_tensor_size(c, i) });
        }
    };
    const int64_t ka = gguf_find_key(g, "general.architecture");
    if (ka >= 0 && gguf_get_kv_type(g, ka) == GGUF_TYPE_STRING) {
        arch = gguf_get_val_str(g, ka);
    }
    n_layer = get_u32(g, arch + ".block_count");
    n_mtp   = get_u32(g, arch + ".nextn_predict_layers");
    const uint32_t n_split = get_u32(g, "split.count");
    add(g);
    gguf_free(g);
    if (n_split <= 1) {
        return true;
    }
    // split GGUF: every shard carries its own tensor infos (the loader opens all of them)
    char prefix[4096];
    if (llama_split_prefix(prefix, sizeof(prefix), path.c_str(), 0, (int) n_split) == 0) {
        return false; // -m names a shard other than the first: the loader refuses that too
    }
    for (uint32_t i = 1; i < n_split; ++i) {
        char shard[4096];
        llama_split_path(shard, sizeof(shard), prefix, (int) i, (int) n_split);
        gguf_init_params ip = { /*.no_alloc =*/ true, /*.ctx =*/ nullptr };
        gguf_context * s = gguf_init_from_file(shard, ip);
        if (s == nullptr) {
            return false; // missing shard: the load reports it
        }
        add(s);
        gguf_free(s);
    }
    return true;
}

std::string server_replica_ram_check(const common_params & p, int n_replicas) {
    if (!server_replica_ram_check_enabled()) {
        return "";
    }
    std::vector<server_replica_ram_override> ov;
    for (const auto & o : p.tensor_buft_overrides) {
        if (o.pattern == nullptr) {
            break;
        }
        // CPU_REPACK and the other CPU extra buffer types report is_host = false but allocate host RAM (as llama-model.cpp)
        const bool host = o.buft != nullptr &&
                (ggml_backend_buft_is_host(o.buft) || std::strncmp(ggml_backend_buft_name(o.buft), "CPU", 3) == 0);
        ov.push_back({ o.pattern, host });
    }
    const bool partial = p.n_gpu_layers >= 0;
    if (ov.empty() && !partial) {
        return ""; // nothing pinned to the host: the weights live in VRAM (the replica fit is the user's explicit call)
    }
    std::string arch;
    uint32_t n_layer = 0, n_mtp = 0;
    std::vector<server_replica_ram_tensor> tensors;
    if (!server_replica_model_tensors(p.model.path, arch, n_layer, n_mtp, tensors)) {
        return ""; // unreadable file or shard: the load reports it
    }
    int n_host = 0;
    const uint64_t per = server_replica_host_bytes(tensors, ov, arch, n_layer, n_mtp, p.n_gpu_layers, &n_host);
    const uint64_t avail = server_replica_available_ram();
    const uint64_t overhead = server_replica_ram_env_bytes("LLAMA_REPLICA_RAM_OVERHEAD_MIB", 4096);
    const uint64_t margin   = server_replica_ram_env_bytes("LLAMA_REPLICA_RAM_MARGIN_MIB", 8192);
    const std::string err = server_replica_ram_verdict(per, n_replicas, overhead, avail, margin);
    if (per > 0) {
        SRV_INF("multi-replica RAM check: %d host tensors, %.2f GiB per replica + %.1f GiB overhead, %d replicas, %.1f GiB "
                "available - %.1f GiB margin: %s\n", n_host, per / 1073741824.0, overhead / 1073741824.0, n_replicas,
                avail / 1073741824.0, margin / 1073741824.0, err.empty() ? "fits" : "REFUSED");
    }
    return err;
}

server_replica_plan server_replica_plan::build(const common_params & base_params) {
    server_replica_plan plan;
    plan.global_params    = base_params;
    plan.explicit_replica = base_params.split_mode == LLAMA_SPLIT_MODE_REPLICA || base_params.replicas >= 2;

    if (base_params.split_mode == LLAMA_SPLIT_MODE_REPLICA &&
            (base_params.replicas == 0 || base_params.replicas == 1)) {
        plan.ok        = false;
        plan.error_msg = string_format("--split-mode replica cannot be combined with --replicas %d", base_params.replicas);
        return plan;
    }

    const bool explicit_off =
        base_params.replicas == 0 ||
        base_params.replicas == 1 ||
        (base_params.split_mode_explicit && base_params.split_mode != LLAMA_SPLIT_MODE_REPLICA);

    if (explicit_off) {
        plan.reason = "disabled explicitly (--replicas off/1 or explicit --split-mode)";
        return plan;
    }

    if (base_params.eval_cache_build) {
        if (plan.explicit_replica) {
            plan.ok        = false;
            plan.error_msg = "--split-mode replica cannot be combined with --eval-cache-build";
            return plan;
        }
        plan.reason = "not applicable with --eval-cache-build";
        return plan;
    }

    const std::vector<ggml_backend_dev_t> gpus = server_replica_detect_gpu_devices(base_params);
    if (gpus.size() < 2) {
        if (base_params.replicas >= 2) {
            plan.ok        = false;
            plan.error_msg = string_format("--replicas %d requested, but only %zu GPU device(s) detected",
                                           base_params.replicas, gpus.size());
        } else if (base_params.split_mode == LLAMA_SPLIT_MODE_REPLICA) {
            SRV_WRN("--split-mode replica requested, but only %zu GPU device(s) available; using single-GPU mode\n",
                    gpus.size());
            plan.global_params.split_mode = LLAMA_SPLIT_MODE_LAYER;
            plan.reason = "fewer than 2 GPUs available";
        } else {
            plan.reason = "single GPU";
        }
        return plan;
    }

    int target_replicas = base_params.replicas >= 2
        ? base_params.replicas
        : (int) gpus.size();

    if (target_replicas > (int) gpus.size()) {
        plan.ok        = false;
        plan.error_msg = string_format("--replicas %d exceeds detected GPU count (%zu)",
                                       target_replicas, gpus.size());
        return plan;
    }

    if (plan.explicit_replica) {
        if (plan.global_params.n_parallel < target_replicas) {
            if (!plan.global_params.n_parallel_explicit) {
                SRV_INF("multi-replica: expanding -np %d -> %d (1 slot per GPU across %d replicas)\n",
                        plan.global_params.n_parallel, target_replicas, target_replicas);
                const int prev_np = std::max(1, plan.global_params.n_parallel);
                if (plan.global_params.kv_unified_per_slot > 0 && !base_params.n_ctx) {
                    plan.global_params.n_ctx = target_replicas * plan.global_params.kv_unified_per_slot;
                } else if (plan.global_params.n_ctx > 0 && prev_np == 1 && !base_params.card_preset_ctx_default) {
                    // Explicit -sm replica without -np keeps user's per-slot ctx per replica
                    plan.global_params.n_ctx = (int32_t) std::min<int64_t>(
                        (int64_t) plan.global_params.n_ctx * target_replicas,
                        std::numeric_limits<int32_t>::max());
                }
                plan.global_params.n_parallel = target_replicas;
            } else {
                plan.ok        = false;
                plan.error_msg = string_format("--split-mode replica with %d replicas requires --parallel >= %d (got %d)",
                                               target_replicas, target_replicas, plan.global_params.n_parallel);
                return plan;
            }
        }
    } else {
        // Automatic multi-replica eligibility guards.
        if (!replica_auto_env_enabled()) {
            plan.reason = "auto disabled by LLAMA_REPLICA_AUTO=0";
            return plan;
        }
        if (base_params.no_alloc || base_params.fit_params_print || base_params.embedding) {
            plan.reason = "not applicable to no-alloc / fit-print / embedding mode";
            return plan;
        }
        if (base_params.n_parallel < 2) {
            plan.reason = "single slot (-np 1)";
            std::string arch;
            bool looped = false;
            const bool auto1_base = tsplit_auto1_env_enabled() && auto1_params_ok(base_params) && !auto1_rpc_registered() &&
                    auto1_gpus_matched(tsplit_auto1_gpu_info(gpus));
            if (auto1_base && !auto1_model_ok(base_params.model.path, arch, &looped) && looped) {
                // looped-core file (more than one pass): -sm tensor refuses it; one slot on one GPU is the measured looped path
                // (no cross-card hop per pass), so use it when it fits; otherwise keep the layer split (pass slots follow their
                // core layer's device, LOOPSPLIT)
                common_params p1 = base_params;
                p1.devices = { gpus.front(), nullptr };
                p1.split_mode = LLAMA_SPLIT_MODE_NONE;
                if (common_fit_probe_single_gpu_replica(p1)) {
                    plan.global_params.split_mode = LLAMA_SPLIT_MODE_NONE;
                    plan.global_params.devices = { gpus.front(), nullptr };
                    plan.reason = string_format("single slot, looped-core file (%s) fits one GPU: running on %s only "
                                                "(-sm tensor does not support looped files yet; -sm layer spreads it over the GPUs)",
                                                arch.c_str(), ggml_backend_dev_name(gpus.front()));
                    SRV_INF("%s\n", plan.reason.c_str());
                } else {
                    plan.reason = string_format("single slot, looped-core file (%s) does not fit one GPU at this context: layer split",
                                                arch.c_str());
                    SRV_INF("%s\n", plan.reason.c_str());
                }
                return plan;
            }
            if (auto1_base && auto1_model_ok(base_params.model.path, arch)) {
                common_params p1 = base_params;
                p1.devices = { gpus.front(), nullptr };
                p1.split_mode = LLAMA_SPLIT_MODE_NONE;
                if (common_fit_probe_single_gpu_replica(p1)) {
                    plan.global_params.split_mode = LLAMA_SPLIT_MODE_TENSOR;
                    // split across exactly the matched GPUs checked above (an empty list would add RPC/other devices)
                    plan.global_params.devices = gpus;
                    plan.global_params.devices.push_back(nullptr);
                    plan.reason = string_format("single slot, dense model (%s) fits one GPU: -sm tensor across %zu GPUs "
                                                "(LLAMA_TSPLIT_AUTO1=0 disables; for several users pass -np N, which gives "
                                                "one replica per card)", arch.c_str(), gpus.size());
                    SRV_INF("%s\n", plan.reason.c_str());
                }
            }
            uint32_t n_layer = 0;
            if (plan.global_params.split_mode == LLAMA_SPLIT_MODE_LAYER && onegpu_auto_env_enabled() &&
                    onegpu_params_ok(base_params) && !auto1_rpc_registered() &&
                    auto1_gpus_matched(tsplit_auto1_gpu_info(gpus)) &&
                    onegpu_moe_model_ok(base_params.model.path, arch, &n_layer) &&
                    onegpu_ngl_ok(base_params.n_gpu_layers, n_layer)) {
                // TSP35 ONEGPU: a 1-slot qwen4exp MoE file that fits one GPU runs on that GPU alone instead of the default
                // layer split (AUTO1 -sm tensor excludes MoE files): Qwen4-35B-A3B 1u 100K, Taichi row OG35, about 1.5-1.8x
                // the layer split. Scope: exactly 2 matched local GPUs (as AUTO1), nothing pinned, all layers on GPU. The
                // probe sees the drafter the load will use: the family default first (DFlash 2 companion or the MTP head),
                // then the MTP fallback the load-time fit takes when DFlash 2 does not fit (same order as the replica path);
                // the environment the probe touches is restored on both outcomes.
                common_params p1 = base_params;
                p1.devices = { gpus.front(), nullptr };
                p1.split_mode = LLAMA_SPLIT_MODE_NONE;
                // the arch env defaults (GGML_CUDA_Q4P_*, fused HC, ...) must be in place before the probe builds any graph:
                // several kernels latch their flag in a static on first read, and a probe that ran first left them off for
                // the whole process (OG35C: decode graph 4881 vs 4308 nodes, fused kernels off, ~0.75x of one card). The
                // apply gets the one-GPU params with the drafter resolved (on a copy, env put back) so its spec rows see the
                // same drafter as the load. After the probe the environment goes back to exactly what it was before the
                // early apply, and the apply is re-armed, on both outcomes: the load applies the table at its usual point,
                // after the spec defaults have read the environment (OG35D: an early LLAMA_SPEC_COPY_FIRST=4 cut the DFlash 2
                // copy-first span from 7 to 4, a different reply than one card). What the probe's own model load set stays
                // (env_spec -> env_probe delta): some of its setters run once per process (OG35F). The statics the probe
                // latched hold the same table values the load sets again (the values do not depend on the GPU count on
                // 24 GB cards).
                const auto env_pre = onegpu_env_snapshot();
                {
                    common_params pa = p1;
                    common_speculative_apply_model_default(pa);
                    onegpu_env_restore(env_pre);
                    common_arch_defaults_apply(pa);
                }
                const bool spec_ok = common_speculative_apply_model_default(p1);
                const auto env_spec = onegpu_env_snapshot();
                bool fits = spec_ok && common_fit_probe_single_gpu_replica(p1);
                if (spec_ok && !fits && p1.speculative.auto_qwen4_dflash2) {
                    common_params p1m = p1;
                    common_speculative_fallback_qwen4_mtp(p1m);
                    fits = common_fit_probe_single_gpu_replica(p1m);
                }
                const auto env_probe = onegpu_env_snapshot();
                onegpu_env_restore(env_pre);
                onegpu_env_reapply_delta(env_spec, env_probe);
                common_arch_defaults_rearm();
                if (fits) {
                    // the same parameters as -sm none -mg 0 (device list left empty), the path OG35C measured identical to a
                    // one-card run
                    plan.global_params.split_mode = LLAMA_SPLIT_MODE_NONE;
                    plan.global_params.main_gpu = 0;
                    plan.reason = string_format("single slot, MoE model (%s) fits one GPU: running on %s only "
                                                "(faster than the layer split at 1 user; LLAMA_ONEGPU_AUTO=0 keeps the layer split)%s",
                                                arch.c_str(), ggml_backend_dev_name(gpus.front()),
                                                base_params.n_ctx == 0 ? "; no -c given: context is sized for one GPU" : "");
                } else {
                    plan.reason = spec_ok
                            ? string_format("single slot, MoE model (%s) with its drafter does not fit one GPU at this "
                                            "context: layer split", arch.c_str())
                            : string_format("single slot, MoE model (%s): drafter defaults could not be resolved for one "
                                            "GPU: layer split", arch.c_str());
                }
                SRV_INF("[TSP35-ONEGPU] %s\n", plan.reason.c_str());
            }
            return plan;
        }
        if (!server_replica_auto_params_ok(base_params)) {
            plan.reason = "custom device/offload flags explicitly set";
            return plan;
        }
        if (!server_replica_auto_mmproj_allowed(base_params, gpus.front())) {
            plan.reason = "explicit -mmdev pins projector to a single device";
            return plan;
        }
        target_replicas = std::min(target_replicas, base_params.n_parallel);
        if (target_replicas < 2) {
            plan.reason = "fewer than 2 replicas needed";
            return plan;
        }
    }

    const int total_slots = std::max(target_replicas, plan.global_params.n_parallel);
    if (!plan.global_params.slot_ctx.empty() && (int) plan.global_params.slot_ctx.size() != total_slots) {
        plan.ok        = false;
        plan.error_msg = string_format("--slot-ctx requires %d values (one per total slot), got %zu",
                                       total_slots, plan.global_params.slot_ctx.size());
        return plan;
    }
    const std::vector<int> slot_counts = server_replica_partition_slots(
            plan.global_params.slot_ctx, plan.global_params.n_ctx, total_slots, target_replicas);

    std::vector<ggml_backend_dev_t> chosen_devs(gpus.begin(), gpus.begin() + target_replicas);
    std::vector<common_params> rep_params;
    std::vector<int> offsets;
    rep_params.reserve((size_t) target_replicas);
    offsets.reserve((size_t) target_replicas);

    common_fit_env_snapshot plan_env_snap;
    plan_env_snap.save();
    struct plan_env_restore_guard {
        const common_fit_env_snapshot & snap;
        ~plan_env_restore_guard() { snap.restore(); }
    } plan_env_guard { plan_env_snap };

    int offset = 0;
    for (int r = 0; r < target_replicas; ++r) {
        const int np_r = slot_counts[(size_t) r];
        offsets.push_back(offset);

        common_params rp = make_replica_params(
                plan.global_params, chosen_devs[(size_t) r], r, offset, target_replicas, np_r, total_slots);
        offset += np_r;
        if (!plan.explicit_replica) {
            bool fits = common_fit_probe_single_gpu_replica(rp);
            if (!fits && rp.speculative.auto_qwen4_dflash2) {
                common_params rp_mtp = rp;
                common_speculative_fallback_qwen4_mtp(rp_mtp);
                if (common_fit_probe_single_gpu_replica(rp_mtp)) {
                    rp   = std::move(rp_mtp);
                    fits = true;
                }
            }
            if (!fits) {
                plan.reason = string_format("replica %d (%s) cannot keep full model+KV in single-GPU VRAM at ctx %d",
                                            r, ggml_backend_dev_name(chosen_devs[(size_t) r]), rp.n_ctx);
                if (plan.global_params.split_mode == LLAMA_SPLIT_MODE_REPLICA) {
                    plan.global_params.split_mode = LLAMA_SPLIT_MODE_LAYER;
                }
                SRV_INF("multi-replica auto skipped: %s; using standard multi-GPU split\n", plan.reason.c_str());
                return plan;
            }
        }
        rep_params.push_back(std::move(rp));
    }

    if (plan.explicit_replica) {
        // the auto path never gets here with host-pinned weights (server_replica_auto_params_ok), so it is unchanged
        const std::string err = server_replica_ram_check(plan.global_params, target_replicas);
        if (!err.empty()) {
            plan.ok        = false;
            plan.error_msg = err;
            return plan;
        }
    }

    plan.use_replica              = true;
    plan.global_params.split_mode = LLAMA_SPLIT_MODE_REPLICA;
    plan.global_params.n_parallel = total_slots;
    if (plan.global_params.sleep_idle_seconds >= 0) {
        SRV_WRN("%s", "multi-replica: disabling --sleep-idle-seconds in multi-replica mode\n");
        plan.global_params.sleep_idle_seconds = -1;
    }
    plan.devices        = std::move(chosen_devs);
    plan.replica_params = std::move(rep_params);
    plan.slot_offsets   = std::move(offsets);
    plan.total_slots    = total_slots;
    plan.reason         = plan.explicit_replica ? "explicit" : "auto single-GPU fit verified";

    return plan;
}

int server_replica_select_best(
        const std::vector<server_replica_route_view> & views,
        const llama_tokens & prompt_tokens,
        size_t rr_cursor,
        int required_slots) {
    if (views.empty()) {
        return 0;
    }

    const size_t n = views.size();
    struct rep_score {
        size_t  idx              = 0;
        bool    fits_cap         = true;
        bool    fits_ctx         = true;
        bool    has_free         = false;
        bool    has_idle_fit     = true;
        bool    is_idle_gpu      = false;
        bool    live_idle        = false;
        bool    has_empty        = false;
        int32_t min_free_fit_ctx = 0;
        int64_t oldest_idle      = std::numeric_limits<int64_t>::max();
        double  load_ratio       = 0.0;
        size_t  best_warm_lcp    = 0; // non-evicting continuation / RAM cache hit
        size_t  best_any_lcp     = 0; // fallback tie-breaker when no empty slots remain
    };

    std::vector<rep_score> scores(n);
    bool any_fits_cap = false;
    bool any_fits_ctx = false;

    for (size_t i = 0; i < n; ++i) {
        const auto & v = views[i];
        rep_score & s  = scores[i];
        s.idx         = i;
        s.fits_cap    = v.cap >= std::max(1, required_slots);
        s.has_free    = (v.http_in_flight + std::max(1, required_slots)) <= v.cap;
        s.is_idle_gpu = v.http_in_flight == 0;
        s.load_ratio  = (double) v.http_in_flight / (double) std::max(1, v.cap);

        int32_t max_slot_ctx = v.max_slot_n_ctx;
        for (const auto & slot : v.slots) {
            if (slot.n_ctx > 0) {
                max_slot_ctx = std::max(max_slot_ctx, slot.n_ctx);
            }
        }
        s.fits_ctx = prompt_tokens.empty() || max_slot_ctx <= 0 || prompt_tokens.size() < (size_t) max_slot_ctx;

        any_fits_cap |= s.fits_cap;
        any_fits_ctx |= (s.fits_cap && s.fits_ctx);

        bool has_idle_fit        = v.slots.empty();
        int32_t min_idle_fit_ctx = std::numeric_limits<int32_t>::max();
        int32_t min_any_fit_ctx  = std::numeric_limits<int32_t>::max();
        for (const auto & slot : v.slots) {
            const bool slot_fits = prompt_tokens.empty() ||
                    (slot.n_ctx > 0 ? prompt_tokens.size() < (size_t) slot.n_ctx : max_slot_ctx <= 0);
            if (slot_fits && slot.n_ctx > 0) {
                min_any_fit_ctx = std::min(min_any_fit_ctx, slot.n_ctx);
            }
            if (!slot.busy && slot_fits) {
                has_idle_fit = true;
                if (slot.n_ctx > 0) {
                    min_idle_fit_ctx = std::min(min_idle_fit_ctx, slot.n_ctx);
                }
                if (slot.tokens.empty()) {
                    s.has_empty   = true;
                    s.oldest_idle = std::numeric_limits<int64_t>::min();
                } else {
                    s.oldest_idle = std::min(s.oldest_idle, slot.t_last_used);
                    if (!prompt_tokens.empty()) {
                        const size_t lcp     = common_prefix_len(prompt_tokens, slot.tokens);
                        const size_t evicted = slot.tokens.size() > lcp ? slot.tokens.size() - lcp : 0;
                        const float  f_sim   = (float) lcp / (float) prompt_tokens.size();
                        const float  f_keep  = (float) lcp / (float) slot.tokens.size();
                        s.best_any_lcp = std::max(s.best_any_lcp, lcp);

                        const bool is_warm_reuse =
                            lcp >= k_prefix_hit_min_tokens &&
                            f_sim >= k_prefix_hit_min_sim &&
                            (evicted <= k_prefix_hit_max_evict_tokens || f_keep >= k_prefix_hit_min_keep);
                        if (is_warm_reuse) {
                            if (lcp > s.best_warm_lcp) {
                                s.best_warm_lcp = lcp;
                                s.live_idle     = true;
                            } else if (lcp == s.best_warm_lcp) {
                                s.live_idle = true;
                            }
                        }
                    }
                }
            }
        }
        s.has_idle_fit = has_idle_fit;
        if (min_idle_fit_ctx < std::numeric_limits<int32_t>::max()) {
            s.min_free_fit_ctx = min_idle_fit_ctx;
        } else if (!v.slots.empty() && s.has_free && !has_idle_fit) {
            s.min_free_fit_ctx = 0;
        } else if (min_any_fit_ctx < std::numeric_limits<int32_t>::max()) {
            s.min_free_fit_ctx = min_any_fit_ctx;
        } else if (v.max_slot_n_ctx > 0) {
            s.min_free_fit_ctx = v.max_slot_n_ctx;
        }
        if (!prompt_tokens.empty() && s.fits_ctx) {
            for (const auto & ram_toks : v.ram_prompts) {
                const size_t lcp   = common_prefix_len(prompt_tokens, ram_toks);
                const float  f_sim = (float) lcp / (float) prompt_tokens.size();
                s.best_any_lcp = std::max(s.best_any_lcp, lcp);
                if (lcp >= k_prefix_hit_min_tokens && f_sim >= k_prefix_hit_min_sim && lcp > s.best_warm_lcp) {
                    s.best_warm_lcp = lcp;
                    s.live_idle     = false;
                }
            }
        }
    }

    auto rr_order = [rr_cursor, n](size_t idx) -> size_t {
        return (idx + n - (rr_cursor % n)) % n;
    };

    std::vector<size_t> capable;
    capable.reserve(n);
    for (size_t i = 0; i < n; ++i) {
        const auto & s = scores[i];
        if (any_fits_cap && !s.fits_cap) {
            continue;
        }
        if (any_fits_ctx && !s.fits_ctx) {
            continue;
        }
        capable.push_back(i);
    }

    bool any_free = false;
    for (size_t i : capable) {
        any_free |= scores[i].has_free;
    }

    // Tightest-fit protection for asymmetric --slot-ctx replicas:
    // When multiple free replicas can serve a prompt and their tightest fitting slot sizes differ,
    // keep the tightest-fit replica(s) (and any oversized replica with a warm-prefix continuation hit)
    // so short cold requests fill tighter slots first instead of stealing an idle oversized slot.
    std::vector<size_t> candidates;
    candidates.reserve(capable.size());
    for (size_t i : capable) {
        if (any_free && !scores[i].has_free) {
            continue;
        }
        candidates.push_back(i);
    }

    if (any_free && !prompt_tokens.empty() && candidates.size() > 1) {
        bool any_idle_fit = false;
        for (size_t i : candidates) {
            any_idle_fit |= scores[i].has_idle_fit;
        }
        if (any_idle_fit) {
            std::vector<size_t> idle_fit;
            idle_fit.reserve(candidates.size());
            for (size_t i : candidates) {
                if (scores[i].has_idle_fit) {
                    idle_fit.push_back(i);
                }
            }
            candidates = std::move(idle_fit);
        }
    }

    if (any_free && !prompt_tokens.empty() && candidates.size() > 1) {
        bool all_have_fit_ctx = true;
        int32_t min_fit_ctx   = std::numeric_limits<int32_t>::max();
        int32_t max_fit_ctx   = 0;
        for (size_t i : candidates) {
            const int32_t c = scores[i].min_free_fit_ctx;
            if (c <= 0) {
                all_have_fit_ctx = false;
                break;
            }
            min_fit_ctx = std::min(min_fit_ctx, c);
            max_fit_ctx = std::max(max_fit_ctx, c);
        }
        if (all_have_fit_ctx && min_fit_ctx < max_fit_ctx) {
            std::vector<size_t> tight;
            tight.reserve(candidates.size());
            for (size_t i : candidates) {
                if (scores[i].min_free_fit_ctx == min_fit_ctx ||
                        scores[i].best_warm_lcp >= k_prefix_hit_min_tokens) {
                    tight.push_back(i);
                }
            }
            if (!tight.empty()) {
                candidates = std::move(tight);
            }
        }
    }

    bool any_idle_gpu = false;
    size_t best_idle_gpu_warm_lcp = 0;
    for (size_t i : candidates) {
        any_idle_gpu |= scores[i].is_idle_gpu;
        if (scores[i].is_idle_gpu) {
            best_idle_gpu_warm_lcp = std::max(best_idle_gpu_warm_lcp, scores[i].best_warm_lcp);
        }
    }

    // Filter eligible pool:
    //  - If a candidate GPU is completely idle, prefer idle GPUs unless a busy multi-slot GPU has a huge
    //    warm-slot cache hit (> 256 tokens better than every idle GPU) to preserve cold spread.
    std::vector<size_t> pool;
    pool.reserve(candidates.size());
    for (size_t i : candidates) {
        const auto & s = scores[i];
        if (any_free && any_idle_gpu && !s.is_idle_gpu) {
            const bool strong_hit = s.best_warm_lcp >= k_strong_hit_over_idle_tokens &&
                                    s.best_warm_lcp > best_idle_gpu_warm_lcp + k_strong_hit_over_idle_tokens;
            if (!strong_hit) {
                continue;
            }
        }
        pool.push_back(i);
    }

    size_t max_warm_lcp = 0;
    for (size_t i : pool) {
        max_warm_lcp = std::max(max_warm_lcp, scores[i].best_warm_lcp);
    }

    if (any_free && max_warm_lcp >= k_prefix_hit_min_tokens) {
        // Non-evicting warm KV prefix hit path among replicas with free slot capacity:
        // pick highest warm hit (prefer live idle slot > tightest fit > lower load > LRU > RR).
        return (int) *std::min_element(pool.begin(), pool.end(), [&](size_t a, size_t b) {
            const auto & sa = scores[a];
            const auto & sb = scores[b];
            if (sa.best_warm_lcp != sb.best_warm_lcp) {
                return sa.best_warm_lcp > sb.best_warm_lcp;
            }
            if (sa.live_idle != sb.live_idle) {
                return sa.live_idle > sb.live_idle;
            }
            if (sa.min_free_fit_ctx > 0 && sb.min_free_fit_ctx > 0 && sa.min_free_fit_ctx != sb.min_free_fit_ctx) {
                return sa.min_free_fit_ctx < sb.min_free_fit_ctx;
            }
            if (sa.load_ratio != sb.load_ratio) {
                return sa.load_ratio < sb.load_ratio;
            }
            if (sa.oldest_idle != sb.oldest_idle) {
                return sa.oldest_idle < sb.oldest_idle;
            }
            return rr_order(a) < rr_order(b);
        });
    }

    // Load-balance / saturation / cold path: keep queue depths balanced first,
    // preserve empty slots before evicting live slots, then break ties with longest prefix / LRU / RR.
    return (int) *std::min_element(pool.begin(), pool.end(), [&](size_t a, size_t b) {
        const auto & sa = scores[a];
        const auto & sb = scores[b];
        if (any_free && !prompt_tokens.empty() &&
                sa.min_free_fit_ctx > 0 && sb.min_free_fit_ctx > 0 &&
                sa.min_free_fit_ctx != sb.min_free_fit_ctx) {
            return sa.min_free_fit_ctx < sb.min_free_fit_ctx;
        }
        if (sa.load_ratio != sb.load_ratio) {
            return sa.load_ratio < sb.load_ratio;
        }
        if (sa.has_empty != sb.has_empty) {
            return sa.has_empty > sb.has_empty;
        }
        const size_t hit_a = sa.best_any_lcp >= k_prefix_hit_min_tokens ? sa.best_any_lcp : 0;
        const size_t hit_b = sb.best_any_lcp >= k_prefix_hit_min_tokens ? sb.best_any_lcp : 0;
        if (hit_a != hit_b) {
            return hit_a > hit_b;
        }
        if (sa.oldest_idle != sb.oldest_idle) {
            return sa.oldest_idle < sb.oldest_idle;
        }
        return rr_order(a) < rr_order(b);
    });
}

struct server_replica_pool::lease_impl : server_replica_lease {
    server_replica_pool * pool       = nullptr;
    int                   slots_held = 1;
    std::atomic<bool>     released{false};

    lease_impl(server_replica_pool * p, int rep_id, int slots)
            : pool(p), slots_held(std::max(1, slots)) {
        replica_id = rep_id;
    }

    ~lease_impl() override {
        release();
    }

    void release() override {
        if (!released.exchange(true, std::memory_order_acq_rel) && pool != nullptr) {
            pool->release_flight(replica_id, slots_held);
        }
    }
};

server_replica_pool::server_replica_pool(server_replica_plan plan)
        : plan_(std::move(plan)) {
    GGML_ASSERT(plan_.use_replica && !plan_.replica_params.empty());
    const size_t n = plan_.replica_params.size();
    replicas_.reserve(n);
    views_.resize(n);

    for (size_t r = 0; r < n; ++r) {
        auto ctx = std::make_unique<server_context>();
        ctx->set_replica_info((int) r, plan_.slot_offsets[r]);
        ctx->set_slot_state_callback([this](int rep_id, int local_slot, bool busy, const llama_tokens * toks, int64_t t_last) {
            on_slot_state(rep_id, local_slot, busy, toks, t_last);
        });
        ctx->set_slot_contexts_callback([this](int rep_id, const std::vector<int32_t> & slot_ctxs) {
            on_slot_contexts(rep_id, slot_ctxs);
        });
        ctx->set_ram_cache_callback([this](int rep_id, const llama_tokens & toks) {
            on_ram_cache_saved(rep_id, toks);
        });
        views_[r].cap = std::max(1, plan_.replica_params[r].n_parallel);
        views_[r].slots.resize((size_t) views_[r].cap);
        replicas_.push_back(std::move(ctx));
    }
}

server_replica_pool::~server_replica_pool() {
    terminate();
}

bool server_replica_pool::load_all() {
    // Call common_arch_defaults_apply once first using the replica with the LARGEST n_parallel
    // so process-global single-slot flags never engage when any replica holds > 1 slot.
    size_t max_np_idx = 0;
    for (size_t r = 1; r < plan_.replica_params.size(); ++r) {
        if (plan_.replica_params[r].n_parallel > plan_.replica_params[max_np_idx].n_parallel) {
            max_np_idx = r;
        }
    }
    // Multi-replica runs spawn one model instance per GPU; prevent default-ON single-slot
    // ONEGRAPH CPU-split from creating colliding host thread pools pinned to identical cores.
    if (plan_.replica_params.size() > 1 && common_get_env("GGML_MOE_CPU_SPLIT").empty()) {
        common_set_env("GGML_MOE_CPU_SPLIT", "0");
    }
    common_arch_defaults_apply(plan_.replica_params[max_np_idx]);

    common_fit_env_snapshot base_env;
    base_env.save();
    bool disable_ai23_verify_compact = common_get_env("GGML_CUDA_AI23_VERIFY_COMPACT") == "0";

    for (size_t r = 0; r < replicas_.size(); ++r) {
        base_env.restore();
        const char * dev_name = ggml_backend_dev_name(plan_.devices[r]);
        const char * dev_desc = ggml_backend_dev_description(plan_.devices[r]);
        SRV_INF("replica %zu/%zu: loading model on %s (%s), slots %d (global %d..%d), ctx %d, dft=%s\n",
                r + 1, replicas_.size(),
                dev_name ? dev_name : "?", dev_desc ? dev_desc : "?",
                plan_.replica_params[r].n_parallel,
                plan_.slot_offsets[r],
                plan_.slot_offsets[r] + plan_.replica_params[r].n_parallel - 1,
                plan_.replica_params[r].n_ctx,
                plan_.replica_params[r].speculative.has_dft()
                    ? plan_.replica_params[r].speculative.draft.mparams.path.c_str()
                    : "none/built-in");
        if (!replicas_[r]->load_model(plan_.replica_params[r])) {
            base_env.restore();
            SRV_ERR("replica %zu/%zu failed to load on %s\n",
                    r + 1, replicas_.size(), dev_name ? dev_name : "?");
            return false;
        }
        if (common_get_env("GGML_CUDA_AI23_VERIFY_COMPACT") == "0") {
            disable_ai23_verify_compact = true;
        }
        const std::vector<int32_t> slot_ctxs = replicas_[r]->get_slot_contexts();
        {
            std::lock_guard<std::mutex> lock(router_mtx_);
            auto & v = views_[r];
            v.max_slot_n_ctx = 0;
            for (size_t i = 0; i < std::min(slot_ctxs.size(), v.slots.size()); ++i) {
                v.slots[i].n_ctx = slot_ctxs[i];
                v.max_slot_n_ctx = std::max(v.max_slot_n_ctx, slot_ctxs[i]);
            }
        }
    }
    base_env.restore();
    if (disable_ai23_verify_compact) {
        common_set_env("GGML_CUDA_AI23_VERIFY_COMPACT", "0");
    }
    {
        const auto & adapters = replicas_[0]->get_params().lora_adapters;
        std::lock_guard<std::mutex> lora_lock(lora_mtx_);
        active_lora_.clear();
        for (size_t i = 0; i < adapters.size(); ++i) {
            active_lora_[(int) i] = adapters[i].scale;
        }
    }
    return true;
}

std::vector<int32_t> server_replica_pool::all_slot_contexts() const {
    std::lock_guard<std::mutex> lock(router_mtx_);
    std::vector<int32_t> out;
    out.reserve((size_t) plan_.total_slots);
    for (const auto & v : views_) {
        for (const auto & s : v.slots) {
            out.push_back(s.n_ctx);
        }
    }
    return out;
}

void server_replica_pool::start_loops() {
    if (terminated_.load(std::memory_order_acquire)) {
        return;
    }
    std::vector<std::thread> workers;
    workers.reserve(replicas_.size() > 1 ? replicas_.size() - 1 : 0);
    for (size_t r = 1; r < replicas_.size(); ++r) {
        workers.emplace_back([this, r]() {
            if (!terminated_.load(std::memory_order_acquire)) {
                replicas_[r]->start_loop();
            }
        });
    }
    if (!terminated_.load(std::memory_order_acquire)) {
        replicas_[0]->start_loop();
    }
    for (auto & th : workers) {
        if (th.joinable()) {
            th.join();
        }
    }
}

void server_replica_pool::terminate() {
    if (terminated_.exchange(true, std::memory_order_acq_rel)) {
        return;
    }
    for (auto & rep : replicas_) {
        if (rep) {
            rep->terminate();
        }
    }
}

void server_replica_pool::on_slot_state(
        int replica_id,
        int local_id_slot,
        bool is_processing,
        const llama_tokens * prompt_tokens,
        int64_t t_last_used) {
    if (replica_id < 0 || (size_t) replica_id >= views_.size()) {
        return;
    }
    std::lock_guard<std::mutex> lock(router_mtx_);
    auto & slots = views_[(size_t) replica_id].slots;
    if (local_id_slot < 0 || (size_t) local_id_slot >= slots.size()) {
        return;
    }
    auto & s      = slots[(size_t) local_id_slot];
    s.busy        = is_processing;
    s.t_last_used = t_last_used;
    if (prompt_tokens != nullptr) {
        s.tokens = *prompt_tokens;
    } else if (!is_processing) {
        s.tokens.clear();
    }
}

void server_replica_pool::on_slot_contexts(int replica_id, const std::vector<int32_t> & slot_ctxs) {
    if (replica_id < 0 || (size_t) replica_id >= views_.size()) {
        return;
    }
    std::lock_guard<std::mutex> lock(router_mtx_);
    auto & v = views_[(size_t) replica_id];
    v.max_slot_n_ctx = 0;
    for (size_t i = 0; i < std::min(slot_ctxs.size(), v.slots.size()); ++i) {
        v.slots[i].n_ctx = slot_ctxs[i];
        v.max_slot_n_ctx = std::max(v.max_slot_n_ctx, slot_ctxs[i]);
    }
}

void server_replica_pool::on_ram_cache_saved(int replica_id, const llama_tokens & tokens) {
    if (replica_id < 0 || (size_t) replica_id >= views_.size() || tokens.empty()) {
        return;
    }
    std::lock_guard<std::mutex> lock(router_mtx_);
    auto & q = views_[(size_t) replica_id].ram_prompts;
    q.push_back(tokens);
    while (q.size() > k_max_ram_prompt_history) {
        q.pop_front();
    }
}

void server_replica_pool::release_flight(int replica_id, int slots_held) {
    if (replica_id < 0 || (size_t) replica_id >= views_.size()) {
        return;
    }
    std::lock_guard<std::mutex> lock(router_mtx_);
    auto & n = views_[(size_t) replica_id].http_in_flight;
    n = n >= slots_held ? n - slots_held : 0;
}

bool server_replica_pool::resolve_global_slot(int global_id_slot, int & out_replica_id, int & out_local_id_slot) const {
    if (global_id_slot < 0 || plan_.total_slots <= 0) {
        return false;
    }
    const int wrapped = global_id_slot % plan_.total_slots;
    for (size_t r = 0; r < replicas_.size(); ++r) {
        const int off = plan_.slot_offsets[r];
        const int cap = plan_.replica_params[r].n_parallel;
        if (wrapped >= off && wrapped < off + cap) {
            out_replica_id    = (int) r;
            out_local_id_slot = wrapped - off;
            return true;
        }
    }
    return false;
}

std::unique_ptr<server_replica_lease> server_replica_pool::acquire_for_prompt(
        const llama_tokens & prompt_tokens,
        int global_id_slot,
        int required_slots,
        const std::string & cmpl_id,
        int & out_replica_id,
        int & out_local_id_slot) {
    const int req_slots = std::max(1, required_slots);
    std::lock_guard<std::mutex> lock(router_mtx_);
    if (global_id_slot >= 0) {
        if (!resolve_global_slot(global_id_slot, out_replica_id, out_local_id_slot)) {
            throw std::invalid_argument("invalid id_slot");
        }
        if (req_slots > views_[(size_t) out_replica_id].cap) {
            throw std::invalid_argument(string_format(
                "n_cmpl (%d) exceeds replica %d slot capacity (%d)",
                req_slots, out_replica_id, views_[(size_t) out_replica_id].cap));
        }
    } else {
        int max_cap = 0;
        for (const auto & v : views_) {
            max_cap = std::max(max_cap, v.cap);
        }
        if (req_slots > max_cap) {
            throw std::invalid_argument(string_format(
                "n_cmpl (%d) exceeds per-replica slot capacity (%d) in multi-replica mode",
                req_slots, max_cap));
        }
        out_local_id_slot = -1;
        out_replica_id    = server_replica_select_best(views_, prompt_tokens, rr_cursor_, req_slots);
        rr_cursor_        = (size_t) (out_replica_id + 1) % std::max<size_t>(1, views_.size());
    }
    views_[(size_t) out_replica_id].http_in_flight += req_slots;
    if (!cmpl_id.empty()) {
        cmpl_to_replica_[cmpl_id] = out_replica_id;
    }
    return std::make_unique<lease_impl>(this, out_replica_id, req_slots);
}

std::unique_ptr<server_replica_lease> server_replica_pool::acquire_least_loaded(int & out_replica_id) {
    std::lock_guard<std::mutex> lock(router_mtx_);
    out_replica_id = server_replica_select_best(views_, {}, rr_cursor_);
    rr_cursor_     = (size_t) (out_replica_id + 1) % std::max<size_t>(1, views_.size());
    views_[(size_t) out_replica_id].http_in_flight += 1;
    return std::make_unique<lease_impl>(this, out_replica_id, 1);
}

int server_replica_pool::lookup_cmpl_replica(const std::string & cmpl_id) const {
    if (cmpl_id.empty()) {
        return -1;
    }
    std::lock_guard<std::mutex> lock(router_mtx_);
    const auto it = cmpl_to_replica_.find(cmpl_id);
    return it == cmpl_to_replica_.end() ? -1 : it->second;
}

void server_replica_pool::forget_cmpl(const std::string & cmpl_id) {
    if (cmpl_id.empty()) {
        return;
    }
    std::lock_guard<std::mutex> lock(router_mtx_);
    cmpl_to_replica_.erase(cmpl_id);
}

server_context & server_replica_pool::replica(int replica_id) {
    GGML_ASSERT(replica_id >= 0 && (size_t) replica_id < replicas_.size());
    return *replicas_[(size_t) replica_id];
}

json server_replica_pool::collect_slots(const std::function<bool()> & should_stop, int & out_n_idle) {
    json merged = json::array();
    out_n_idle  = 0;

    for (size_t r = 0; r < replicas_.size(); ++r) {
        auto rd = replicas_[r]->get_response_reader();
        server_task task(SERVER_TASK_TYPE_SLOT_GET);
        task.id = rd.get_new_id();
        rd.post_task(std::move(task), true);

        auto result = rd.next(should_stop);
        if (!result) {
            return json();
        }
        if (result->is_error()) {
            return json {{ "error", result->to_json() }};
        }
        auto * res_slots = dynamic_cast<server_task_result_slots *>(result.get());
        GGML_ASSERT(res_slots != nullptr);
        out_n_idle += res_slots->n_idle_slots;
        for (auto & item : res_slots->slots_data) {
            merged.push_back(std::move(item));
        }
    }

    return merged;
}

server_task_result_metrics server_replica_pool::collect_metrics(const std::function<bool()> & should_stop, bool & out_ok) {
    server_task_result_metrics agg;
    out_ok = false;

    uint64_t prompt_bucket_max_time  = 0;
    uint64_t predict_bucket_max_time = 0;
    int      prompt_bucket_active    = 0;
    int      predict_bucket_active   = 0;
    server_metrics::bucket prompt_bucket_single;
    server_metrics::bucket predict_bucket_single;

    bool first = true;
    for (size_t r = 0; r < replicas_.size(); ++r) {
        auto rd = replicas_[r]->get_response_reader();
        server_task task(SERVER_TASK_TYPE_METRICS);
        task.id = rd.get_new_id();
        task.metrics_reset_bucket = true;
        rd.post_task(std::move(task), true);

        auto result = rd.next(should_stop);
        if (!result || result->is_error()) {
            return agg;
        }
        auto * rm = dynamic_cast<server_task_result_metrics *>(result.get());
        GGML_ASSERT(rm != nullptr);

        agg.n_processing_slots += rm->n_processing_slots;
        agg.n_tasks_deferred   += rm->n_tasks_deferred;

        const auto & m = rm->metrics;
        if (first) {
            agg.metrics.t_start = m.t_start;
            first = false;
        } else if (m.t_start > 0 && (agg.metrics.t_start == 0 || m.t_start < agg.metrics.t_start)) {
            agg.metrics.t_start = m.t_start;
        }

        agg.metrics.prompt.add(m.prompt.count, m.prompt.steps, m.prompt.time);
        agg.metrics.predict.add(m.predict.count, m.predict.steps, m.predict.time);
        agg.metrics.n_prompt_cached     += m.n_prompt_cached;
        agg.metrics.n_tokens_max         = std::max(agg.metrics.n_tokens_max, m.n_tokens_max);
        agg.metrics.n_decode            += m.n_decode;
        agg.metrics.n_busy_slots        += m.n_busy_slots;
        agg.metrics.n_draft_tokens      += m.n_draft_tokens;
        agg.metrics.n_draft_accepted    += m.n_draft_accepted;
        agg.metrics.n_draft_verif_steps += m.n_draft_verif_steps;

        if (m.n_accepted_per_pos.size() > agg.metrics.n_accepted_per_pos.size()) {
            agg.metrics.n_accepted_per_pos.resize(m.n_accepted_per_pos.size(), 0);
        }
        for (size_t p = 0; p < m.n_accepted_per_pos.size(); ++p) {
            agg.metrics.n_accepted_per_pos[p] += m.n_accepted_per_pos[p];
        }

        if (m.prompt_bucket.steps > 0 && m.prompt_bucket.time > 0) {
            prompt_bucket_active++;
            prompt_bucket_single = m.prompt_bucket;
            agg.metrics.prompt_bucket.count += m.prompt_bucket.count;
            agg.metrics.prompt_bucket.steps += m.prompt_bucket.steps;
            prompt_bucket_max_time = std::max(prompt_bucket_max_time, m.prompt_bucket.time);
        }
        if (m.predict_bucket.steps > 0 && m.predict_bucket.time > 0) {
            predict_bucket_active++;
            predict_bucket_single = m.predict_bucket;
            agg.metrics.predict_bucket.count += m.predict_bucket.count;
            agg.metrics.predict_bucket.steps += m.predict_bucket.steps;
            predict_bucket_max_time = std::max(predict_bucket_max_time, m.predict_bucket.time);
        }

        if (rm->disk_enabled) {
            if (!agg.disk_enabled) {
                agg.disk_enabled     = true;
                agg.disk_free_bytes  = rm->disk_free_bytes;
                agg.disk_floor_bytes = rm->disk_floor_bytes;
            }
            agg.disk_guard_active     |= rm->disk_guard_active;
            agg.disk_guard_skips      += rm->disk_guard_skips;
            agg.disk_guard_skip_bytes += rm->disk_guard_skip_bytes;
        }
    }

    if (prompt_bucket_active == 1) {
        agg.metrics.prompt_bucket = prompt_bucket_single;
    } else if (prompt_bucket_active > 1) {
        agg.metrics.prompt_bucket.time = prompt_bucket_max_time;
    }
    if (predict_bucket_active == 1) {
        agg.metrics.predict_bucket = predict_bucket_single;
    } else if (predict_bucket_active > 1) {
        agg.metrics.predict_bucket.time = predict_bucket_max_time;
    }

    out_ok = true;
    return agg;
}

json server_replica_pool::set_lora_all(
        const std::map<int, float> & lora,
        const std::function<bool()> & should_stop,
        json & out_error) {
    out_error = nullptr;
    std::lock_guard<std::mutex> lock(lora_mtx_);
    if (should_stop && should_stop()) {
        return json();
    }

    const std::map<int, float> prev_lora = active_lora_;
    auto apply_map = [&](const std::map<int, float> & target, json & err_out, json & ok_out) -> bool {
        std::vector<server_response_reader> readers;
        readers.reserve(replicas_.size());
        for (size_t r = 0; r < replicas_.size(); ++r) {
            auto rd = replicas_[r]->get_response_reader();
            server_task task(SERVER_TASK_TYPE_SET_LORA);
            task.id       = rd.get_new_id();
            task.set_lora = target;
            rd.post_task(std::move(task));
            readers.push_back(std::move(rd));
        }
        bool all_ok = true;
        const auto no_cancel = []() { return false; };
        for (auto & rd : readers) {
            auto result = rd.next(no_cancel);
            if (!result) {
                all_ok = false;
                if (err_out.is_null()) {
                    err_out = format_error_response("replica terminated during LoRA update", ERROR_TYPE_SERVER);
                }
                continue;
            }
            if (result->is_error()) {
                all_ok = false;
                if (err_out.is_null()) {
                    err_out = result->to_json();
                }
                continue;
            }
            ok_out = result->to_json();
        }
        return all_ok;
    };

    json last_ok;
    if (!apply_map(lora, out_error, last_ok)) {
        json rollback_err, rollback_ok;
        apply_map(prev_lora, rollback_err, rollback_ok);
        return json();
    }
    active_lora_ = lora;
    return last_ok;
}

void server_replica_pool::post_warm_task(int global_id_slot, server_task && task) {
    int rep_id = 0;
    int local_slot = 0;
    if (!resolve_global_slot(global_id_slot, rep_id, local_slot)) {
        return;
    }
    task.id_slot = local_slot;
    replicas_[(size_t) rep_id]->get_queue_tasks().post(std::move(task));
}
