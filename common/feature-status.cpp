// fork (FEATLOG): startup feature status block + FEATURE-WHY-NOT lines (see feature-status.h); on by default,
// LLAMA_LOG_FEATURES=0 silences it

#include "feature-status.h"

#include "log.h"
#include "speculative.h"
#include "../src/llama-ext.h"

#include "gguf.h"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iterator>
#include <map>

namespace {

// matmul weights: "*.weight", not norms, not F32, not the embedding row lookups
bool is_matmul_weight(const common_feature_tensor & t) {
    const std::string & n = t.name;
    return n.size() >= 7 && n.compare(n.size() - 7, 7, ".weight") == 0 && t.type != GGML_TYPE_F32 &&
           n.find("norm") == std::string::npos && n.rfind("token_embd", 0) != 0 && n.rfind("per_layer_token_embd", 0) != 0;
}

bool is_expert(const common_feature_tensor & t) {
    return t.name.find("_exps") != std::string::npos;
}

// ggml-cuda dense-tc.cu ggml_cuda_dense_tc_wants (types) + ggml-cuda.cu ggml_cuda_dense_tc_fits (2D, bf16 copy <= 512 MiB)
bool dense_tc_type(const common_feature_tensor & t) {
    return t.type == GGML_TYPE_Q4_K || t.type == GGML_TYPE_Q5_K || t.type == GGML_TYPE_Q6_K || t.type == GGML_TYPE_IQ4_XS;
}

bool dense_tc_eligible(const common_feature_tensor & t) {
    return dense_tc_type(t) && t.ne[2] == 1 && t.ne[3] == 1 && t.ne[0] * t.ne[1] * 2 <= ((int64_t) 512 << 20);
}

// ggml-cuda ait.cu ggml_cuda_ait_supported / ggml_cuda_mul_mat_ait: AIT2/3/4/2P, K % 1024, M % 32, M >= 1024, 2D
bool f16slab_eligible(const common_feature_tensor & t) {
    return ggml_ait_rate(t.type) > 0 && t.ne[0] % 1024 == 0 && t.ne[1] % 32 == 0 && t.ne[1] >= 1024 &&
           t.ne[2] == 1 && t.ne[3] == 1;
}

int count_if(const common_feature_census & c, bool expert, bool (*pred)(const common_feature_tensor &)) {
    int n = 0;
    for (const auto & t : c.tensors) {
        n += is_matmul_weight(t) && is_expert(t) == expert && pred(t) ? 1 : 0;
    }
    return n;
}

bool any_tensor(const common_feature_tensor &) { return true; }

// "Q8_0 x98, AIT4 x130" (largest first, at most 3)
std::string top_types(const common_feature_census & c, bool expert) {
    std::map<ggml_type, int> m;
    for (const auto & t : c.tensors) {
        if (is_matmul_weight(t) && is_expert(t) == expert) {
            m[t.type]++;
        }
    }
    std::vector<std::pair<int, ggml_type>> v;
    for (const auto & [t, n] : m) {
        v.emplace_back(n, t);
    }
    std::sort(v.begin(), v.end(), [](const auto & a, const auto & b) { return a.first > b.first; });
    std::string s;
    for (size_t i = 0; i < v.size() && i < 3; ++i) {
        s += string_format("%s%s x%d", s.empty() ? "" : ", ", ggml_type_name(v[i].second), v[i].first);
    }
    return s.empty() ? "none" : s;
}

// a UTF-8 path from the environment: on Windows the narrow string would go through the ANSI code page
std::filesystem::path map_path(const char * p) {
#if defined(_WIN32)
    return std::filesystem::u8path(p);
#else
    return std::filesystem::path(p);
#endif
}

bool read_one(const std::string & path, common_feature_census & c, int & n_split) {
    {
        std::error_code ec;
        if (std::filesystem::is_directory(map_path(path.c_str()), ec)) {
            return false;
        }
    }
    ggml_context * meta = nullptr;
    gguf_init_params gp = { /*no_alloc =*/ true, /*ctx =*/ &meta };
    gguf_context * g = gguf_init_from_file(path.c_str(), gp);
    if (!g) {
        return false;
    }
    const int64_t kid = gguf_find_key(g, "split.count");
    n_split = kid >= 0 ? (int) gguf_get_val_u16(g, kid) : 1;
    for (ggml_tensor * t = meta ? ggml_get_first_tensor(meta) : nullptr; t; t = ggml_get_next_tensor(meta, t)) {
        c.tensors.push_back({ ggml_get_name(t), t->type, { t->ne[0], t->ne[1], t->ne[2], t->ne[3] } });
    }
    if (meta) {
        ggml_free(meta);
    }
    gguf_free(g);
    return true;
}

const char * env_str(const char * name) {
    const char * v = getenv(name);
    return v && *v ? v : nullptr;
}

long long env_ll(const char * name, long long def) {
    const char * v = env_str(name);
    return v ? atoll(v) : def;
}

} // namespace

bool common_feature_status_enabled() {
    const char * v = getenv("LLAMA_LOG_FEATURES");
    if (!v) {
        return true;
    }
    std::string l = v;
    std::transform(l.begin(), l.end(), l.begin(), [](unsigned char c) { return (char) std::tolower(c); });
    return !(l == "0" || l == "off" || l == "false" || l == "no");
}

common_feature_census common_feature_read_census(const std::string & path) {
    common_feature_census c;
    int n_split = 1;
    if (path.empty() || !read_one(path, c, n_split)) {
        return c;
    }
    if (n_split > 1) {
        char prefix[4096] = {0};
        if (!llama_split_prefix(prefix, sizeof(prefix), path.c_str(), 0, n_split)) {
            return c; // not the first split's name: cannot find the others (split_no is 0-based)
        }
        for (int i = 1; i < n_split; ++i) {
            char split[4096] = {0};
            int  dummy = 0;
            llama_split_path(split, sizeof(split), prefix, i, n_split);
            if (!read_one(split, c, dummy)) {
                return c;
            }
        }
    }
    c.ok = !c.tensors.empty();
    return c;
}

common_feature_eval common_feature_status_eval(const common_params & params, uint32_t ub, bool moe,
                                               const common_feature_census & wc, const common_feature_extra & ex) {
    common_feature_eval out;
    auto row = [&](const char * state, const char * name, const std::string & why) {
        out.rows.push_back(string_format("  [%-5s] %-12s %s", state, name, why.c_str()));
    };
    auto no_op = [&](const char * name, const std::string & why) {
        row("NO-OP", name, why);
        out.why_not.push_back(string_format("[FEATURE-WHY-NOT] %s: %s", name, why.c_str()));
    };

    // DENSE_TC: bf16 tensor-core dense prompt matmuls (dense-tc.cu): opt-in, Q4_K/Q5_K/Q6_K/IQ4_XS, dense, >= MIN tokens
    {
        const char * e      = env_str("GGML_CUDA_DENSE_TC");
        const int    mode   = e ? atoi(e) : 0;
        long long    min_tc = env_ll("GGML_CUDA_DENSE_TC_MIN", 4096);
        min_tc = min_tc > 0 ? min_tc : 4096;
        const int n_dense = count_if(wc, false, dense_tc_eligible), n_exp = count_if(wc, true, dense_tc_type);
        if (mode == 0) {
            if (env_str("GGML_CUDA_DENSE_TC_MIN")) {
                no_op("DENSE_TC", "GGML_CUDA_DENSE_TC_MIN is set but GGML_CUDA_DENSE_TC is unset/0 (mode off): the MIN does "
                      "nothing; set GGML_CUDA_DENSE_TC=1 (forced) or -1 (auto probe)");
            } else {
                row("OFF", "DENSE_TC", "opt-in (GGML_CUDA_DENSE_TC=1 forced, -1 auto probe)");
            }
        } else if ((long long) ub < min_tc) {
            no_op("DENSE_TC", string_format("-ub %u < GGML_CUDA_DENSE_TC_MIN %lld: no prompt batch reaches the floor; use "
                  "-ub %lld or set GGML_CUDA_DENSE_TC_MIN=%u", ub, min_tc, min_tc, ub));
        } else if (wc.ok && n_dense == 0) {
            no_op("DENSE_TC", string_format("no dense Q4_K/Q5_K/Q6_K/IQ4_XS matmul weight with a bf16 copy <= 512 MiB "
                  "(dense: %s)%s; nothing to route", top_types(wc, false).c_str(), n_exp > 0 ? string_format("; %d expert "
                  "tensors of those types are MoE expert matmuls, which DENSE_TC excludes", n_exp).c_str() : ""));
        } else {
            row(!wc.ok ? "SET" : mode > 0 ? "ON" : "AUTO", "DENSE_TC", string_format("%s, %s eligible dense weights, >= %lld tokens (-ub %u)%s",
                mode > 0 ? "forced; the backend start line for this switch confirms the card took it" : "probe decides, see the backend start line for this switch",
                wc.ok ? std::to_string(n_dense).c_str() : "weights not checked:", min_tc, ub, moe ? "; MoE expert matmuls excluded" : ""));
        }
    }
    // AIT_F16SLAB: fp16 tensor-core slabs for dense AIT prompt matmuls (ait.cu): opt-in 1|2, >= MIN_N tokens
    {
        const char * e     = env_str("GGML_CUDA_AIT_F16SLAB");
        const int    mode  = e ? atoi(e) : 0;
        long long    min_n = env_ll("GGML_CUDA_AIT_F16SLAB_MIN_N", 1024);
        min_n = min_n > 1 ? min_n : 1;
        const int n_dense = count_if(wc, false, f16slab_eligible);
        if (mode == 0) {
            if (env_str("GGML_CUDA_AIT_F16SLAB_MIN_N")) {
                no_op("AIT_F16SLAB", "GGML_CUDA_AIT_F16SLAB_MIN_N is set but GGML_CUDA_AIT_F16SLAB is unset/0: set it to 1 "
                      "(FP32 accumulate) or 2 (FP16 accumulate)");
            } else {
                row("OFF", "AIT_F16SLAB", "opt-in (GGML_CUDA_AIT_F16SLAB=1 = FP32 accumulate, 2 = FP16 accumulate)");
            }
        } else if (mode != 1 && mode != 2) {
            no_op("AIT_F16SLAB", string_format("GGML_CUDA_AIT_F16SLAB=%s is not 1 or 2: off", e));
        } else if (env_ll("GGML_CUDA_AIT_REF", 0) != 0) {
            no_op("AIT_F16SLAB", "GGML_CUDA_AIT_REF=1 takes the reference path first; unset it");
        } else if ((long long) ub < min_n) {
            no_op("AIT_F16SLAB", string_format("-ub %u < GGML_CUDA_AIT_F16SLAB_MIN_N %lld: no prompt batch reaches the floor; "
                  "use -ub %lld or lower the MIN_N", ub, min_n, min_n));
        } else if (wc.ok && n_dense == 0) {
            no_op("AIT_F16SLAB", string_format("no dense AIT2/AIT3/AIT4/AIT2P matmul weights (dense: %s); nothing to route",
                  top_types(wc, false).c_str()));
        } else {
            row(wc.ok ? "ON" : "SET", "AIT_F16SLAB", string_format("mode %d, %s eligible dense weights, >= %lld tokens (-ub %u); the first "
                "real slab launch logs its own line", mode, wc.ok ? std::to_string(n_dense).c_str() : "weights not checked:", min_n, ub));
        }
    }
    // dynamic ub ladder (UBDEFAULT; same rule as the DEFPATH report)
    {
        const char * u = getenv("LLAMA_UBDEFAULT");
        const char * l = getenv("LLAMA_DEEPCTX_LADDER");
        const bool ubdef = !(u && u[0] == '0');
        const bool on = ubdef ? (!l || !l[0] || strcmp(l, "0") != 0) : (l && strcmp(l, "1") == 0);
        if (params.embedding) { // the context runs the ladder only for generation contexts
            row("N/A", "ub ladder", string_format("-ub %u fixed: embedding / non-generation run", ub));
        } else {
            row(on ? "ON" : "OFF", "ub ladder", string_format("-ub %u now%s", ub, on ? "; steps down when the next ub does not fit"
                : (ubdef ? "; LLAMA_DEEPCTX_LADDER=0" : "; LLAMA_UBDEFAULT=0")));
        }
    }
    // SJ-KVaRN KV cache
    if (params.sj_kvarn_bits_k > 0 || params.sj_kvarn_bits_v > 0) {
        row("ON", "SJ-KVaRN", string_format("K %u-bit / V %u-bit", params.sj_kvarn_bits_k, params.sj_kvarn_bits_v));
    } else {
        row("OFF", "SJ-KVaRN", string_format("KV %s/%s (-ctk/-ctv sjkvarn4 turns it on)",
            params.cache_type_k == GGML_TYPE_COUNT ? "auto" : ggml_type_name(params.cache_type_k),
            params.cache_type_v == GGML_TYPE_COUNT ? "auto" : ggml_type_name(params.cache_type_v)));
    }
    // defaults the user's own arguments turned off: one line for all of them, only when something was lost
    if (!params.sj_kvarn_lost_by.empty() || params.ub_ceiling_lost > 0) {
        std::string w;
        if (!params.sj_kvarn_lost_by.empty()) {
            w = params.sj_kvarn_lost_by + " turned off the default SJ-KVaRN 4/4 KV cache of this model (remove it to get the cache back)";
        }
        if (params.ub_ceiling_lost > 0) {
            w += string_format("%s%s turned off the automatic ubatch ceiling of %d rows (remove -ub/-b to get it back)",
                               w.empty() ? "" : "; ", params.ub_lost_by.c_str(), params.ub_ceiling_lost);
        }
        out.why_not.push_back("[FEATURE-WHY-NOT] your arguments: " + w);
    }
    // MoE expert cache
    if (!moe) {
        row("N/A", "MoE cache", "dense model");
    } else if (params.moe_cache.mode == COMMON_MOE_CACHE_MODE_OFF || params.moe_cache_size == SIZE_MAX) {
        row("OFF", "MoE cache", "--moe-cache off");
    } else if (params.moe_cache_size > 0) {
        row("AUTO", "MoE cache", string_format("%zu MiB requested, used when experts stay in host RAM; see the cache summary lines", params.moe_cache_size >> 20));
    } else {
        const char * a = getenv("LLAMA_MOE_CACHE_AUTO");
        const bool off = a && strcmp(a, "0") == 0;
        row(off ? "OFF" : "AUTO", "MoE cache", off ? "LLAMA_MOE_CACHE_AUTO=0" :
            "fires only when experts stay in host RAM; see the cache summary lines");
    }
    // card preset: which defaults it set (the --flag list the preset added; flags the user gave themselves are not in it)
    {
        if (params.card_preset.empty()) {
            row("OFF", "preset", "no --preset: engine / arch-table defaults");
        } else {
            std::string f = params.card_preset_flags;
            const size_t b = f.find_first_not_of(' ');
            f = b == std::string::npos ? "" : f.substr(b);
            row("ON", "preset", string_format("%s%s%s%s; defaults it set: %s", params.card_preset.c_str(),
                params.card_preset_headless ? ", headless" : "", params.card_preset_kv_default ? "" : ", KV type from user",
                params.card_preset_ctx_default ? ", ctx from preset" : ", ctx from user", f.empty() ? "none (all given explicitly)" : (f.size() > 160 ? f.substr(0, 157) + "..." : f).c_str()));
        }
    }
    // prompt cache: only llama-server builds one; it sizes the RAM tier later (load_model lines), the disk tier sits on top of the RAM tier
    {
        if (!ex.server) {
            row("N/A", "prompt cache", "llama-server only");
        } else if (params.cache_ram_mib == 0) {
            row("OFF", "prompt cache", "--cache-ram 0: no RAM tier, so no disk tier either (the disk tier needs the RAM tier)");
        } else if (params.kv_stream_arena_mib > 0) {
            row("OFF", "prompt cache", "block KV streaming (--kv-stream-arena-mib): its state cannot be saved, the server turns the cache off");
        } else if (ex.decision_model && !params.cache_ram_explicit) {
            row("OFF", "prompt cache", "decision model: off unless --cache-ram N is given");
        } else {
            const bool disk = params.cache_disk && params.cache_disk_mib != 0;
            std::string ram = params.cache_ram_mib == COMMON_CACHE_RAM_AUTO ? "auto-sized from host RAM" :
                              params.cache_ram_mib < 0 ? "half of the free host RAM" : string_format("%d MiB", params.cache_ram_mib);
            row("ON", "prompt cache", "requested: RAM tier " + ram + "; " +
                (!disk ? std::string("disk tier off") : params.cache_disk_mib < 0 ? std::string("disk tier unlimited") :
                 string_format("disk tier %d MiB", params.cache_disk_mib)) + "; the server's load_model lines give the final sizes");
        }
    }
    // MTP / draft model
    {
        std::string types;
        for (auto t : params.speculative.types) {
            if (t != COMMON_SPECULATIVE_TYPE_NONE) {
                types += (types.empty() ? "" : ",") + common_speculative_type_to_str(t);
            }
        }
        const char * fb = params.speculative.auto_qwen4_dflash2 ? " (the server may fall back to built-in MTP: see its speculative lines)" : "";
        row(types.empty() ? "OFF" : "ON", "MTP/draft", types.empty() ? std::string("no drafter (--spec-type)") : types + fb);
        if (!types.empty()) {
            const auto & sp = params.sampling;
            row(sp.spec_lossy ? "ON" : "OFF", "mode bias", sp.spec_lossy ?
                string_format("mode-biased accept, kappa %.2f%s", sp.spec_mb_kappa, sp.spec_lossy_explicit ? " (--spec-mb-mtp)" : " (MTP/DSpark default; --no-spec-mb-mtp = exact)") :
                std::string(sp.spec_lossy_explicit ? "exact accept (--no-spec-mb-mtp)" : "exact accept"));
        }
    }
    // LSA (latent sparse attention): same mode parse as src/llama-lsa.cpp llama_lsa_cfg(); oracle/mass run mapless
    {
        static const char * const k_on[]   = { "key", "lsa", "1", "pos", "lsa-pos", "quest", "lsa-quest" };
        static const char * const k_nomap[] = { "oracle", "lsa-oracle", "mass", "lsa-mass" };
        const char * m   = getenv("LLAMA_LSA_MODE");
        const char * map = env_str("LLAMA_LSA_MAP");
        const std::string mode = m ? m : "";
        auto in = [&](const auto & list) { return std::any_of(std::begin(list), std::end(list), [&](const char * s) { return mode == s; }); };
        std::error_code ec;
        if (llama_lsa_dropped_map() != nullptr) {
            row("OFF", "LSA", "the card preset's map was made for the GGUF key order, not for a FITQ folder");
        } else if (mode.empty() || mode == "0" || mode == "off" || mode == "none") {
            row("OFF", "LSA", "--attn-sparse none");
        } else if (!in(k_on) && !in(k_nomap)) {
            no_op("LSA", string_format("unknown LLAMA_LSA_MODE=%s: LSA stays off (lsa, lsa-pos, lsa-oracle, ...)", m));
        } else if (map && !std::filesystem::is_regular_file(map_path(map), ec)) {
            no_op("LSA", string_format("LLAMA_LSA_MAP=%s is not a readable file: LSA turns off; fix --attn-sparse-map", map));
        } else if (!map && !in(k_nomap)) {
            no_op("LSA", string_format("LLAMA_LSA_MODE=%s needs a map: give --attn-sparse-map", m));
        } else {
            row("ON", "LSA", string_format("mode %s%s", m, map ? "" : " (mapless probe)"));
        }
    }
    // tensor-core rate probe (the unlock state is printed by the probe itself; dense-tc.cu runs it for values > 0)
    {
        const bool on = env_ll("GGML_CUDA_TC_RATE_PROBE", 0) > 0;
        row(on ? "ON" : "OFF", "TC unlock", on ? "probe runs: its result line says unlocked yes/no per card"
            : "probe not run (opt-in env switch in ggml-cuda/dense-tc.cu prints the FP16/BF16 tensor-core rate per card)");
    }
    return out;
}

void common_feature_status_report(const common_params & params, const llama_model * model, const llama_context * ctx) {
    static std::atomic<bool> done{false};
    if (!common_feature_status_enabled() || !model || !ctx || done.exchange(true)) {
        return;
    }

    // The tensor-table census is only worth a second GGUF header read when a weight-dependent switch is set.
    const bool need_census = env_str("GGML_CUDA_DENSE_TC") || env_str("GGML_CUDA_DENSE_TC_MIN") ||
                             env_str("GGML_CUDA_AIT_F16SLAB") || env_str("GGML_CUDA_AIT_F16SLAB_MIN_N");
    const common_feature_census wc = need_census ? common_feature_read_census(params.model.path) : common_feature_census{};
    char buf[64] = {0};
    const std::string arch = llama_model_meta_val_str(model, "general.architecture", buf, sizeof(buf)) > 0 ? buf : "";
    const bool moe = count_if(wc, true, any_tensor) > 0 ||
                     (llama_model_meta_val_str(model, (arch + ".expert_count").c_str(), buf, sizeof(buf)) > 0 && atoi(buf) > 0);
    common_feature_extra ex;
    ex.server         = params.feature_status_server;
    ex.decision_model = common_get_decision_type(model) != COMMON_DECISION_TYPE_NONE;
    const common_feature_eval ev = common_feature_status_eval(params, llama_n_ubatch(ctx), moe, wc, ex);

    std::string weights = "not read, no weight switch is set";
    if (need_census) {
        weights = "GGUF tensor tables unreadable: no weight-based verdicts";
    }
    if (wc.ok) {
        weights = "dense " + top_types(wc, false);
        if (moe) {
            weights += ", experts " + top_types(wc, true);
        }
    }
    // llama-cli keeps the log at error level by default; show this block (only) at warn level
    const int saved = common_log_get_verbosity_thold();
    const bool lift = params.feature_status_force_visible && saved < LOG_LEVEL_WARN;
    if (lift) {
        common_log_set_verbosity_thold(LOG_LEVEL_WARN);
    }
    LOG_WRN("features (LLAMA_LOG_FEATURES=0 hides this; per-arch switches: see the DEFPATH block; weights: %s):\n", weights.c_str());
    for (const auto & r : ev.rows) {
        LOG_WRN("%s\n", r.c_str());
    }
    for (const auto & w : ev.why_not) {
        LOG_WRN("%s\n", w.c_str());
    }
    if (lift) {
        // no flush: the threshold is read when a line is added (the worker only filters DEBUG), and a flush would
        // resume a log that --log-disable paused
        common_log_set_verbosity_thold(saved);
    }
}
