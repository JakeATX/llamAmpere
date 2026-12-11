// fork (FEATLOG): startup feature status block + FEATURE-WHY-NOT lines (see feature-status.h)

#include "feature-status.h"

#include "log.h"
#include "speculative.h"

#include "gguf.h"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>

namespace {

// weight-type census of the GGUF tensor table (header only, first split): dense matrices vs MoE expert tensors
struct weight_census {
    bool ok = false;
    std::map<ggml_type, int> dense;
    std::map<ggml_type, int> expert;

    int count(bool exp, bool (*pred)(ggml_type)) const {
        int n = 0;
        for (const auto & [t, c] : exp ? expert : dense) {
            n += pred(t) ? c : 0;
        }
        return n;
    }

    // "Q8_0 x98, AIT4 x130" (largest first, at most 3)
    std::string top(bool exp) const {
        std::vector<std::pair<int, ggml_type>> v;
        for (const auto & [t, c] : exp ? expert : dense) {
            v.emplace_back(c, t);
        }
        std::sort(v.begin(), v.end(), [](const auto & a, const auto & b) { return a.first > b.first; });
        std::string s;
        for (size_t i = 0; i < v.size() && i < 3; ++i) {
            s += string_format("%s%s x%d", s.empty() ? "" : ", ", ggml_type_name(v[i].second), v[i].first);
        }
        return s.empty() ? "none" : s;
    }
};

weight_census read_census(const std::string & path) {
    weight_census wc;
    gguf_init_params gp = { /*no_alloc =*/ true, /*ctx =*/ nullptr };
    gguf_context * g = path.empty() ? nullptr : gguf_init_from_file(path.c_str(), gp);
    if (!g) {
        return wc;
    }
    for (int64_t i = 0; i < gguf_get_n_tensors(g); ++i) {
        const std::string name = gguf_get_tensor_name(g, i);
        const ggml_type   t    = gguf_get_tensor_type(g, i);
        if (name.size() < 7 || name.compare(name.size() - 7, 7, ".weight") != 0 || t == GGML_TYPE_F32 ||
                name.find("norm") != std::string::npos) {
            continue; // norms, biases, scales: never matmul weights of interest here
        }
        (name.find("_exps") != std::string::npos ? wc.expert : wc.dense)[t]++;
    }
    gguf_free(g);
    wc.ok = true;
    return wc;
}

bool is_dense_tc_type(ggml_type t) { // ggml-cuda/dense-tc.cu ggml_cuda_dense_tc_wants
    return t == GGML_TYPE_Q4_K || t == GGML_TYPE_Q5_K || t == GGML_TYPE_Q6_K || t == GGML_TYPE_IQ4_XS;
}

bool is_f16slab_type(ggml_type t) { // ggml-cuda/ait.cu ggml_cuda_mul_mat_ait: AIT2/3/4/2P
    return ggml_ait_rate(t) > 0;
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

void common_feature_status_report(const common_params & params, const llama_model * model, const llama_context * ctx) {
    static bool done = false;
    const char * flag = getenv("LLAMA_LOG_FEATURES");
    if (done || !flag || strcmp(flag, "1") != 0 || !model || !ctx) {
        return;
    }
    done = true;

    const uint32_t ub = llama_n_ubatch(ctx);
    const weight_census wc = read_census(params.model.path);
    char buf[64] = {0};
    std::string arch = llama_model_meta_val_str(model, "general.architecture", buf, sizeof(buf)) > 0 ? buf : "";
    const bool moe = !wc.expert.empty() ||
                     (llama_model_meta_val_str(model, (arch + ".expert_count").c_str(), buf, sizeof(buf)) > 0 && atoi(buf) > 0);

    std::vector<std::string> rows;
    std::vector<std::string> why_not;
    auto row = [&](const char * state, const char * name, const std::string & why) {
        rows.push_back(string_format("  [%-5s] %-14s %s", state, name, why.c_str()));
    };
    auto no_op = [&](const char * name, const std::string & why) {
        row("NO-OP", name, why);
        why_not.push_back(string_format("[FEATURE-WHY-NOT] %s: %s", name, why.c_str()));
    };

    // DENSE_TC: bf16 tensor-core dense prompt matmuls (dense-tc.cu): opt-in, Q4_K/Q5_K/Q6_K/IQ4_XS, dense, >= MIN tokens
    {
        const char *    e      = env_str("GGML_CUDA_DENSE_TC");
        const int       mode   = e ? atoi(e) : 0;
        long long       min_tc = env_ll("GGML_CUDA_DENSE_TC_MIN", 4096);
        min_tc = min_tc > 0 ? min_tc : 4096;
        const int n_dense = wc.count(false, is_dense_tc_type), n_exp = wc.count(true, is_dense_tc_type);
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
            no_op("DENSE_TC", string_format("no dense Q4_K/Q5_K/Q6_K/IQ4_XS weights (dense: %s)%s; nothing to route",
                  wc.top(false).c_str(), n_exp > 0 ? string_format("; %d expert tensors of those types are MoE expert "
                  "matmuls, which DENSE_TC excludes", n_exp).c_str() : ""));
        } else {
            row(mode > 0 ? "ON" : "AUTO", "DENSE_TC", string_format("%s, %d eligible dense tensors, >= %lld tokens (-ub %u)%s",
                mode > 0 ? "forced (bf16 tensor-core cards)" : "probe decides, see the [DENSE_TC] line", n_dense, min_tc, ub,
                moe ? "; MoE expert matmuls excluded" : ""));
        }
    }
    // AIT_F16SLAB: fp16 tensor-core slabs for dense AIT prompt matmuls (ait.cu): opt-in 1|2, >= MIN_N tokens
    {
        const char * e     = env_str("GGML_CUDA_AIT_F16SLAB");
        const int    mode  = e ? atoi(e) : 0;
        long long    min_n = env_ll("GGML_CUDA_AIT_F16SLAB_MIN_N", 1024);
        min_n = min_n > 1 ? min_n : 1;
        const int n_dense = wc.count(false, is_f16slab_type);
        if (mode == 0) {
            if (env_str("GGML_CUDA_AIT_F16SLAB_MIN_N")) {
                no_op("AIT_F16SLAB", "GGML_CUDA_AIT_F16SLAB_MIN_N is set but GGML_CUDA_AIT_F16SLAB is unset/0: set it to 1 "
                      "(FP32 accumulate) or 2 (FP16 accumulate)");
            } else {
                row("OFF", "AIT_F16SLAB", "opt-in (GGML_CUDA_AIT_F16SLAB=1 FP32-acc, 2 FP16-acc)");
            }
        } else if (mode != 1 && mode != 2) {
            no_op("AIT_F16SLAB", string_format("GGML_CUDA_AIT_F16SLAB=%s is not 1 or 2: off", e));
        } else if (env_ll("GGML_CUDA_AIT_REF", 0) != 0) {
            no_op("AIT_F16SLAB", "GGML_CUDA_AIT_REF=1 takes the reference path first; unset it");
        } else if ((long long) ub < min_n) {
            no_op("AIT_F16SLAB", string_format("-ub %u < GGML_CUDA_AIT_F16SLAB_MIN_N %lld: no prompt batch reaches the floor; "
                  "use -ub %lld or lower the MIN_N", ub, min_n, min_n));
        } else if (wc.ok && n_dense == 0) {
            no_op("AIT_F16SLAB", string_format("no dense AIT2/AIT3/AIT4/AIT2P weights (dense: %s); nothing to route",
                  wc.top(false).c_str()));
        } else {
            row("ON", "AIT_F16SLAB", string_format("mode %d, %d eligible dense tensors, >= %lld tokens (-ub %u); first launch "
                "prints AITF16SLAB ENGAGED", mode, n_dense, min_n, ub));
        }
    }
    // dynamic ub ladder (UBDEFAULT; same rule as the DEFPATH report)
    {
        const char * u = getenv("LLAMA_UBDEFAULT");
        const char * l = getenv("LLAMA_DEEPCTX_LADDER");
        const bool ubdef = !(u && u[0] == '0');
        const bool on = ubdef ? (!l || !l[0] || strcmp(l, "0") != 0) : (l && strcmp(l, "1") == 0);
        row(on ? "ON" : "OFF", "ub ladder", string_format("-ub %u now%s", ub, on ? "; steps down when the next ub does not fit"
            : (ubdef ? "; LLAMA_DEEPCTX_LADDER=0" : "; LLAMA_UBDEFAULT=0")));
    }
    // SJ-KVaRN KV cache
    if (params.sj_kvarn_bits_k > 0 || params.sj_kvarn_bits_v > 0) {
        row("ON", "SJ-KVaRN", string_format("K %u-bit / V %u-bit", params.sj_kvarn_bits_k, params.sj_kvarn_bits_v));
    } else {
        row("OFF", "SJ-KVaRN", string_format("KV %s/%s (-ctk/-ctv sjkvarn4 turns it on)",
            params.cache_type_k == GGML_TYPE_COUNT ? "auto" : ggml_type_name(params.cache_type_k),
            params.cache_type_v == GGML_TYPE_COUNT ? "auto" : ggml_type_name(params.cache_type_v)));
    }
    // MoE expert cache
    if (!moe) {
        row("N/A", "MoE cache", "dense model");
    } else if (params.moe_cache.mode == COMMON_MOE_CACHE_MODE_OFF || params.moe_cache_size == SIZE_MAX) {
        row("OFF", "MoE cache", "--moe-cache off");
    } else if (params.moe_cache_size > 0) {
        row("ON", "MoE cache", string_format("%zu MiB requested; see the [moe-cache] lines", params.moe_cache_size >> 20));
    } else {
        const char * a = getenv("LLAMA_MOE_CACHE_AUTO");
        row(a && strcmp(a, "0") == 0 ? "OFF" : "AUTO", "MoE cache", a && strcmp(a, "0") == 0 ? "LLAMA_MOE_CACHE_AUTO=0"
            : "engages only when experts stay in host RAM; see the [moe-cache] lines");
    }
    // MTP / draft model
    {
        std::string types;
        for (auto t : params.speculative.types) {
            if (t != COMMON_SPECULATIVE_TYPE_NONE) {
                types += (types.empty() ? "" : ",") + common_speculative_type_to_str(t);
            }
        }
        row(types.empty() ? "OFF" : "ON", "MTP/draft", types.empty() ? "no drafter (--spec-type)" : types);
    }
    // LSA (latent sparse attention, lossy probe)
    {
        const char * m = env_str("LLAMA_LSA_MODE");
        if (!m || strcmp(m, "none") == 0) {
            row("OFF", "LSA", "--attn-sparse none");
        } else if (!env_str("LLAMA_LSA_MAP")) {
            no_op("LSA", string_format("LLAMA_LSA_MODE=%s without LLAMA_LSA_MAP: give --attn-sparse-map", m));
        } else {
            row("ON", "LSA", string_format("mode %s", m));
        }
    }
    // tensor-core rate probe (the unlock state is printed by the probe itself)
    {
        const char * p = env_str("GGML_CUDA_TC_RATE_PROBE");
        const bool on = p && strcmp(p, "0") != 0;
        row(on ? "ON" : "OFF", "TC unlock", on ? "probe ran: see the [TC_RATE] line (unlocked yes/no per card)"
            : "probe not run (GGML_CUDA_TC_RATE_PROBE=1 prints the FP16/BF16 tensor-core rate per card)");
    }

    LOG_WRN("features (LLAMA_LOG_FEATURES=1; per-arch switches: see the engaged path block; weights: %s):\n",
            wc.ok ? string_format("dense %s%s", wc.top(false).c_str(),
                    wc.expert.empty() ? "" : string_format(", experts %s", wc.top(true).c_str()).c_str()).c_str()
                  : "GGUF table unreadable");
    for (const auto & r : rows) {
        LOG_WRN("%s\n", r.c_str());
    }
    for (const auto & w : why_not) {
        LOG_WRN("%s\n", w.c_str());
    }
}
