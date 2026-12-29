// Loads made-up models from files whose experts are split into tiers (ffn_*_exps_b0 to _b7) and compares the logits with
// those of the same model with unsplit experts. A tier tensor without an entry in the tensor table fails here at load.
// CPU only, no model file needed.

#include "llama-arch.h"
#include "llama-model.h"
#include "llama-moe-bucket.h"
#include "test-moe-og-nemochonk-fixture.h"

#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <map>
#include <memory>
#include <random>
#include <stdexcept>

#define CHECK(c) do { if (!(c)) { fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); return 1; } } while (0)

struct saved_tensor {
    ggml_type            type;
    int64_t              ne[4];
    std::vector<uint8_t> data;
};

struct fixture {
    nemochonk_fixture_cfg               cfg;
    std::map<std::string, saved_tensor> tensors;
};

static void fill_and_save(ggml_tensor * t, void * userdata) {
    fixture & fx = *(fixture *) userdata;
    nemochonk_fixture_set_tensor_data(t, &fx.cfg);
    saved_tensor s;
    s.type = t->type;
    std::copy(t->ne, t->ne + 4, s.ne);
    s.data.resize(ggml_nbytes(t));
    ggml_backend_tensor_get(t, s.data.data(), 0, s.data.size());
    fx.tensors[t->name] = std::move(s);
}

static std::string g_log;

static void log_cb(ggml_log_level level, const char * text, void *) {
    if (level == GGML_LOG_LEVEL_ERROR || level == GGML_LOG_LEVEL_WARN) {
        g_log += text;
    }
}

static bool write_model(const std::string & path, const gguf_context * kv, const std::map<std::string, saved_tensor> & tensors) {
    gguf_context * out = gguf_init_empty();
    gguf_set_kv(out, kv);
    ggml_init_params ip = { (tensors.size() + 1)*ggml_tensor_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    for (const auto & [name, s] : tensors) {
        ggml_tensor * t = ggml_new_tensor(ctx, s.type, 4, s.ne);
        ggml_set_name(t, name.c_str());
        gguf_add_tensor(out, t);
        gguf_set_tensor_data(out, name.c_str(), s.data.data());
    }
    const bool ok = gguf_write_to_file(out, path.c_str(), /*only_meta=*/false);
    ggml_free(ctx);
    gguf_free(out);
    return ok;
}

// expert -> tier and slot; tier 0 has one expert only when there are three tiers
static std::vector<uint16_t> make_perm(int n_expert, int n_tiers, uint32_t seed) {
    std::vector<int> tier((size_t) n_expert);
    for (int e = 0; e < n_expert; ++e) {
        tier[(size_t) e] = e < n_tiers ? e : (n_tiers == 3 ? 1 + e % 2 : (e*3 + e/7) % n_tiers);
    }
    std::mt19937 rng(seed);
    std::shuffle(tier.begin(), tier.end(), rng);
    uint16_t next[LLAMA_MOE_MAX_BUCKETS] = {};
    std::vector<uint16_t> perm((size_t) n_expert);
    // from the last expert to the first, so that the slots are not in the order of the experts
    for (int e = n_expert - 1; e >= 0; --e) {
        const int b = tier[(size_t) e];
        perm[(size_t) e] = llama_moe_bucket_encode_perm_n(b, next[b]++);
    }
    return perm;
}

static void split_experts(std::map<std::string, saved_tensor> & tensors, const char * role, const std::vector<uint16_t> & perm, int n_tiers) {
    const std::string  base = std::string("blk.1.ffn_") + role + "_exps";
    const saved_tensor full = tensors.at(base + ".weight");
    tensors.erase(base + ".weight");
    const size_t size = full.data.size()/perm.size();
    for (int b = 0; b < n_tiers; ++b) {
        saved_tensor s = full;
        s.ne[2] = std::count_if(perm.begin(), perm.end(), [&](uint16_t p) { return llama_moe_bucket_id_of(p, false) == b; });
        s.data.resize(size*(size_t) s.ne[2]);
        for (size_t e = 0; e < perm.size(); ++e) {
            if (llama_moe_bucket_id_of(perm[e], false) == b) {
                std::copy_n(full.data.data() + e*size, size, s.data.data() + llama_moe_bucket_slot_of(perm[e], false)*size);
            }
        }
        tensors[base + "_b" + std::to_string(b) + ".weight"] = std::move(s);
    }
}

static saved_tensor perm_tensor(const std::vector<uint16_t> & perm) {
    saved_tensor s = { GGML_TYPE_I16, { (int64_t) perm.size(), 1, 1, 1 }, {} };
    s.data.resize(perm.size()*sizeof(uint16_t));
    std::memcpy(s.data.data(), perm.data(), s.data.size());
    return s;
}

// false: not loaded or not decoded
static bool run(const std::string & path, const nemochonk_fixture_cfg & cfg, bool repack, int n_tiers, std::vector<float> & logits, std::string & where) {
    ggml_backend_dev_t devs[2] = { ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU), nullptr };
    llama_model_params mp = llama_model_default_params();
    mp.devices         = devs;
    mp.n_gpu_layers    = 0;
    mp.use_extra_bufts = repack;
    std::unique_ptr<llama_model, decltype(&llama_model_free)> model(llama_model_load_from_file(path.c_str(), mp), llama_model_free);
    if (!model) {
        return false;
    }
    const auto & l = model->layers[1];
    if (l.bucket_count() != n_tiers) {
        fprintf(stderr, "%d tiers in the loaded model, expected %d\n", l.bucket_count(), n_tiers);
        return false;
    }
    // all of them are in one kind of buffer, but a tier of one expert, which the repack buffer does not take
    where.clear();
    for (int b = 0; b < std::max(1, n_tiers); ++b) {
        for (const ggml_tensor * t : { n_tiers ? l.bucket_up(b) : l.ffn_up_exps, n_tiers ? l.bucket_down(b) : l.ffn_down_exps }) {
            const std::string name = ggml_backend_buffer_name(t->buffer);
            if (t->ne[2] > 1 && where.find(name) == std::string::npos) {
                where += (where.empty() ? "" : "+") + name;
            }
        }
    }
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = cfg.n_ctx;
    cp.n_batch = cp.n_ubatch = 32;
    cp.n_threads = cp.n_threads_batch = 2;
    std::unique_ptr<llama_context, decltype(&llama_free)> ctx(llama_init_from_model(model.get(), cp), llama_free);
    if (!ctx) {
        return false;
    }
    std::vector<llama_token> toks;
    for (int i = 0; i < 24; ++i) {
        toks.push_back((llama_token) ((i*37 + 5) % cfg.n_vocab));
    }
    std::vector<float> one;
    if (!nemochonk_fixture_decode_batch(ctx.get(), toks, 0, 0, cfg.n_vocab, logits) ||
        !nemochonk_fixture_decode_batch(ctx.get(), { 9 }, (llama_pos) toks.size(), 0, cfg.n_vocab, one)) {
        return false;
    }
    logits.insert(logits.end(), one.begin(), one.end());
    return true;
}

static int test_table() {
    // every name a tier tensor can have, those of the gated experts included
    std::vector<llm_tensor> all = { LLM_TENSOR_FFN_EXPS_PERM, LLM_TENSOR_FFN_EXPS_PERM_UP, LLM_TENSOR_FFN_EXPS_PERM_DOWN };
    for (llm_tensor first : { LLM_TENSOR_FFN_GATE_EXPS_B0, LLM_TENSOR_FFN_UP_EXPS_B0, LLM_TENSOR_FFN_GATE_UP_EXPS_B0, LLM_TENSOR_FFN_DOWN_EXPS_B0 }) {
        for (int b = 0; b < LLAMA_MOE_MAX_BUCKETS; ++b) {
            all.push_back((llm_tensor) (first + b));
        }
    }
    int missing = 0;
    for (size_t i = 0; i < all.size(); ++i) {
        const std::string name = LLM_TN(LLM_ARCH_NEMOCHONK)(all[i], "weight", 1).str();
        try {
            const llm_tensor_info & info = llm_tensor_info_for(all[i]);
            if (info.op != (i < 3 ? GGML_OP_GET_ROWS : GGML_OP_MUL_MAT_ID) || info.layer != LLM_TENSOR_LAYER_REPEATING) {
                fprintf(stderr, "wrong table entry for %s\n", name.c_str());
                ++missing;
            }
        } catch (const std::out_of_range &) {
            fprintf(stderr, "no table entry for %s\n", name.c_str());
            ++missing;
        }
    }
    CHECK(missing == 0);
    printf("table entries of the tier tensors: OK\n");
    return 0;
}

static int test_load(const std::string & path) {
    fixture fx;
    fx.cfg.bias_step = 0.0f; // the tokens alone pick the experts, so that every tier is used
    gguf_context * kv = nemochonk_fixture_make_gguf(fx.cfg);
    CHECK(kv != nullptr);
    {
        ggml_backend_dev_t devs[2] = { ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU), nullptr };
        llama_model_params mp = llama_model_default_params();
        mp.devices         = devs;
        mp.use_extra_bufts = false;
        llama_model * m = llama_model_init_from_user(kv, fill_and_save, &fx, mp);
        CHECK(m != nullptr);
        llama_model_free(m);
    }
    CHECK(fx.tensors.count("blk.1.ffn_up_exps.weight") == 1 && fx.tensors.count("blk.1.ffn_down_exps.weight") == 1);
    // a model made from a callback gets every optional tensor: the scales of the unsplit experts have no place in a model with tiers
    for (const char * name : { "blk.1.ffn_up_exps", "blk.1.ffn_down_exps" }) {
        fx.tensors.erase(std::string(name) + ".scale");
        fx.tensors.erase(std::string(name) + ".input_scale");
    }
    const int n_expert = (int) fx.cfg.n_expert;

    for (bool repack : { false, true }) {
        std::vector<float> ref;
        std::string where;
        CHECK(write_model(path, kv, fx.tensors));
        CHECK(run(path, fx.cfg, repack, 0, ref, where));
        const std::string where_ref = where;
        printf("unsplit model, repack %s: experts in %s\n", repack ? "on" : "off", where.c_str());
#if defined(__AVX2__)
        CHECK(where == (repack ? "CPU_REPACK" : where) && (repack || where != "CPU_REPACK"));
#endif
        CHECK(std::all_of(ref.begin(), ref.end(), [](float v) { return std::isfinite(v); }));
        CHECK(std::any_of(ref.begin(), ref.end(), [](float v) { return v != 0.0f; }));

        for (int n_tiers : { 2, 3, 5, 8 }) {
            for (bool two_tables : { false, true }) {
                const auto perm = make_perm(n_expert, n_tiers, 7);
                auto tensors = fx.tensors;
                split_experts(tensors, "up",   perm, n_tiers);
                split_experts(tensors, "down", perm, n_tiers);
                if (two_tables) {
                    tensors["blk.1.ffn_exps_perm_up.weight"]   = perm_tensor(perm);
                    tensors["blk.1.ffn_exps_perm_down.weight"] = perm_tensor(perm);
                } else {
                    tensors["blk.1.ffn_exps_perm.weight"] = perm_tensor(perm);
                }
                CHECK(write_model(path, kv, tensors));
                std::vector<float> got;
                g_log.clear();
                if (!run(path, fx.cfg, repack, n_tiers, got, where)) {
                    fprintf(stderr, "%s", g_log.c_str());
                    CHECK(!"model with tiers did not run");
                }
                CHECK(where == where_ref);
                CHECK(got.size() == ref.size());
                float diff = 0.0f;
                for (size_t i = 0; i < ref.size(); ++i) {
                    diff = std::isfinite(got[i]) ? std::max(diff, std::fabs(got[i] - ref[i])) : INFINITY;
                    if (!std::isfinite(diff)) {
                        break;
                    }
                }
                printf("%d tiers, %s, experts in %s: largest difference to the unsplit model %g %s\n",
                        n_tiers, two_tables ? "two tables" : "one table", where.c_str(), diff, diff <= 1e-5f ? "OK" : "FAIL");
                CHECK(diff <= 1e-5f);
            }
        }
    }

    // up and down sorted differently: a clear refusal, not wrong experts
    for (uint32_t seed_up : { 8u, 0u }) {
        const auto perm_down = make_perm(n_expert, 5, 7);
        const auto perm_up   = seed_up ? make_perm(n_expert, 5, seed_up) : [&] {
            // other tier sizes too: tier 0 takes all but the four experts the other tiers need
            std::vector<uint16_t> p((size_t) n_expert);
            for (int e = 0; e < n_expert; ++e) {
                p[(size_t) e] = e < 4 ? llama_moe_bucket_encode_perm_n(e + 1, 0) : llama_moe_bucket_encode_perm_n(0, (uint16_t) (e - 4));
            }
            return p;
        }();
        auto tensors = fx.tensors;
        split_experts(tensors, "up",   perm_up,   5);
        split_experts(tensors, "down", perm_down, 5);
        tensors["blk.1.ffn_exps_perm_up.weight"]   = perm_tensor(perm_up);
        tensors["blk.1.ffn_exps_perm_down.weight"] = perm_tensor(perm_down);
        CHECK(write_model(path, kv, tensors));
        std::vector<float> got;
        std::string where;
        g_log.clear();
        CHECK(!run(path, fx.cfg, false, 5, got, where));
        CHECK(g_log.find("sorted into tiers differently") != std::string::npos);
        printf("up and down in different tiers%s: refused OK\n", seed_up ? "" : " of other sizes");
    }
    gguf_free(kv);
    return 0;
}

int main() {
    ggml_backend_load_all();
    llama_log_set(log_cb, nullptr);
    if (test_table() != 0) {
        return 1;
    }
    const std::string path = (std::filesystem::temp_directory_path() /
            ("test-moe-tiers-load-" + std::to_string(std::random_device{}()) + ".gguf")).string();
    const int rc = test_load(path);
    std::error_code ec;
    std::filesystem::remove(path, ec);
    return rc;
}
