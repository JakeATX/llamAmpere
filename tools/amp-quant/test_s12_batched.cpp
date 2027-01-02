#include "amp_kl_polish.h"
#include "amp_polish_elem_cuda.h"
#include "amp_yaqa.h"

#include "common.h"
#include "ggml.h"
#include "gguf.h"
#include "llama.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <random>
#include <string>
#include <unordered_set>
#include <vector>

#ifdef _WIN32
static inline int s12_setenv(const char * k, const char * v) { return _putenv_s(k, v); }
static inline int s12_unsetenv(const char * k) { return _putenv_s(k, ""); }
#else
static inline int s12_setenv(const char * k, const char * v) { return setenv(k, v, 1); }
static inline int s12_unsetenv(const char * k) { return unsetenv(k); }
#endif

namespace fs = std::filesystem;

static bool check_ok(bool cond, const char * msg) {
    if (!cond) {
        fprintf(stderr, "[FAIL] %s\n", msg);
        return false;
    }
    return true;
}

static double cosine_sim(const std::vector<float> & a, const std::vector<float> & b) {
    if (a.size() != b.size() || a.empty()) return 0.0;
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double x = a[i], y = b[i];
        dot += x * y;
        na += x * x;
        nb += y * y;
    }
    if (na == 0.0 && nb == 0.0) return 1.0;
    if (na == 0.0 || nb == 0.0) return 0.0;
    return dot / (std::sqrt(na) * std::sqrt(nb));
}

// Synthesize a tiny gpt-oss (openai-moe) GGUF with full expert bias tensors
// (ffn_gate_exps.bias, ffn_up_exps.bias, ffn_down_exps.bias, ffn_gate_inp.bias, attn_out.bias, attn_sinks).
static bool write_tiny_gpt_oss_moe(const fs::path & path) {
    // Use head_dim=64 (>= CUDA FlashAttention minimum of 40) so attn_sinks + SWA run natively on GPU.
    const int64_t D = 256, FF = 256, E = 4, H = 4, H_kv = 2, HD = 64, NV = 128;
    const size_t ctx_sz = 64u * 1024u * 1024u;
    ggml_init_params mp = { ctx_sz, nullptr, false };
    ggml_context * ctx = ggml_init(mp);
    if (!ctx) return false;
    std::mt19937 rng(20261231u);
    std::normal_distribution<float> nd(0.0f, 0.08f);

    auto mk = [&](const char * nm, int64_t n0, int64_t n1 = 1, int64_t n2 = 1, bool is_norm = false) -> ggml_tensor * {
        ggml_tensor * t = (n2 > 1) ? ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n0, n1, n2)
                        : (n1 > 1) ? ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n0, n1)
                                   : ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n0);
        ggml_set_name(t, nm);
        float * p = reinterpret_cast<float *>(t->data);
        const int64_t nel = ggml_nelements(t);
        for (int64_t i = 0; i < nel; ++i) {
            p[i] = is_norm ? 1.0f : nd(rng);
        }
        return t;
    };

    gguf_context * gf = gguf_init_empty();
    gguf_set_val_str(gf, "general.architecture", "gpt-oss");
    gguf_set_val_u32(gf, "general.file_type", LLAMA_FTYPE_ALL_F32);
    gguf_set_val_str(gf, "tokenizer.ggml.model", "llama");
    gguf_set_val_u32(gf, "gpt-oss.context_length", 256u);
    gguf_set_val_u32(gf, "gpt-oss.embedding_length", (uint32_t) D);
    gguf_set_val_u32(gf, "gpt-oss.feed_forward_length", (uint32_t) FF);
    gguf_set_val_u32(gf, "gpt-oss.expert_feed_forward_length", (uint32_t) FF);
    gguf_set_val_u32(gf, "gpt-oss.block_count", 2u);
    gguf_set_val_u32(gf, "gpt-oss.attention.head_count", (uint32_t) H);
    gguf_set_val_u32(gf, "gpt-oss.attention.head_count_kv", (uint32_t) H_kv);
    gguf_set_val_u32(gf, "gpt-oss.attention.key_length", (uint32_t) HD);
    gguf_set_val_u32(gf, "gpt-oss.attention.value_length", (uint32_t) HD);
    gguf_set_val_u32(gf, "gpt-oss.attention.sliding_window", 64u);
    gguf_set_val_f32(gf, "gpt-oss.attention.layer_norm_rms_epsilon", 1e-5f);
    gguf_set_val_u32(gf, "gpt-oss.expert_count", (uint32_t) E);
    gguf_set_val_u32(gf, "gpt-oss.expert_used_count", 2u);
    gguf_set_val_f32(gf, "gpt-oss.rope.freq_base", 10000.0f);

    std::vector<std::string> toks;
    toks.reserve((size_t) NV);
    for (int i = 0; i < NV; ++i) toks.push_back("t" + std::to_string(i));
    std::vector<const char *> tok_ptrs((size_t) NV);
    for (int i = 0; i < NV; ++i) tok_ptrs[(size_t) i] = toks[(size_t) i].c_str();
    std::vector<int32_t> ttypes((size_t) NV, 1);
    std::vector<float> tscores((size_t) NV, 0.0f);
    gguf_set_arr_str(gf, "tokenizer.ggml.tokens", tok_ptrs.data(), (size_t) NV);
    gguf_set_arr_data(gf, "tokenizer.ggml.token_type", GGUF_TYPE_INT32, ttypes.data(), (size_t) NV);
    gguf_set_arr_data(gf, "tokenizer.ggml.scores", GGUF_TYPE_FLOAT32, tscores.data(), (size_t) NV);
    gguf_set_val_u32(gf, "tokenizer.ggml.bos_token_id", 0u);
    gguf_set_val_u32(gf, "tokenizer.ggml.eos_token_id", 1u);

    gguf_add_tensor(gf, mk("token_embd.weight", D, NV));
    gguf_add_tensor(gf, mk("output_norm.weight", D, 1, 1, true));
    gguf_add_tensor(gf, mk("output.weight", D, NV));
    for (int l = 0; l < 2; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        gguf_add_tensor(gf, mk((p + "attn_norm.weight").c_str(), D, 1, 1, true));
        gguf_add_tensor(gf, mk((p + "post_attention_norm.weight").c_str(), D, 1, 1, true));
        gguf_add_tensor(gf, mk((p + "attn_q.weight").c_str(), D, H * HD));
        gguf_add_tensor(gf, mk((p + "attn_k.weight").c_str(), D, H_kv * HD));
        gguf_add_tensor(gf, mk((p + "attn_v.weight").c_str(), D, H_kv * HD));
        gguf_add_tensor(gf, mk((p + "attn_output.weight").c_str(), H * HD, D));
        gguf_add_tensor(gf, mk((p + "attn_q.bias").c_str(), H * HD));
        gguf_add_tensor(gf, mk((p + "attn_k.bias").c_str(), H_kv * HD));
        gguf_add_tensor(gf, mk((p + "attn_v.bias").c_str(), H_kv * HD));
        gguf_add_tensor(gf, mk((p + "attn_output.bias").c_str(), D));
        gguf_add_tensor(gf, mk((p + "attn_sinks.weight").c_str(), H));
        gguf_add_tensor(gf, mk((p + "ffn_gate_inp.weight").c_str(), D, E));
        gguf_add_tensor(gf, mk((p + "ffn_gate_inp.bias").c_str(), E));
        gguf_add_tensor(gf, mk((p + "ffn_gate_exps.weight").c_str(), D, FF, E));
        gguf_add_tensor(gf, mk((p + "ffn_up_exps.weight").c_str(), D, FF, E));
        gguf_add_tensor(gf, mk((p + "ffn_down_exps.weight").c_str(), FF, D, E));
        gguf_add_tensor(gf, mk((p + "ffn_gate_exps.bias").c_str(), FF, E));
        gguf_add_tensor(gf, mk((p + "ffn_up_exps.bias").c_str(), FF, E));
        gguf_add_tensor(gf, mk((p + "ffn_down_exps.bias").c_str(), D, E));
    }

    const bool ok = gguf_write_to_file(gf, path.string().c_str(), false);
    gguf_free(gf);
    ggml_free(ctx);
    return ok;
}

static bool write_tiny_corpus(const fs::path & path, int n_tokens = 2048) {
    FILE * f = std::fopen(path.string().c_str(), "wb");
    if (!f) return false;
    std::mt19937 rng(42u);
    const int doc1 = (n_tokens * 3) / 4;
    for (int i = 0; i < n_tokens; ++i) {
        if (i == doc1) {
            fprintf(f, "\n\n---\n\n");
        }
        fprintf(f, " t%u", (unsigned) (rng() % 100u + 4u));
        if ((i + 1) % 32 == 0) fputc('\n', f);
    }
    std::fclose(f);
    return true;
}

struct GradSnapshot {
    std::map<std::string, std::vector<float>> grads;
    double loss = 0.0;
};

static bool run_capture_grads(
        const fs::path & model_path,
        const std::vector<std::vector<llama_token>> & seqs,
        int32_t seq_batch,
        bool use_cuda,
        const char * liveness_env,
        const char * copy_free_env,
        const char * gpu_tape_env,
        bool use_row_scale_y,
        GradSnapshot & out,
        double * wall_ms_out = nullptr,
        bool * used_cf_last_out = nullptr) {
    if (liveness_env) s12_setenv("AMP_TAPE_LIVENESS", liveness_env); else s12_unsetenv("AMP_TAPE_LIVENESS");
    if (copy_free_env) s12_setenv("AMP_POLISH_COPY_FREE_TAPE", copy_free_env); else s12_unsetenv("AMP_POLISH_COPY_FREE_TAPE");
    if (gpu_tape_env) s12_setenv("AMP_POLISH_GPU_TAPE", gpu_tape_env); else s12_unsetenv("AMP_POLISH_GPU_TAPE");
    s12_setenv("AMP_POLISH_ELEM_CUDA", use_cuda ? "1" : "0");

    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = use_cuda ? 99 : 0;
    llama_model * model = llama_model_load_from_file(model_path.string().c_str(), mp);
    if (!model) {
        fprintf(stderr, "failed loading %s\n", model_path.string().c_str());
        return false;
    }

    std::unordered_set<std::string> allowed;
    {
        ggml_context * c = nullptr;
        gguf_init_params gp = { true, &c };
        gguf_context * g = gguf_init_from_file(model_path.string().c_str(), gp);
        if (g) {
            for (int64_t i = 0; i < gguf_get_n_tensors(g); ++i) {
                allowed.insert(gguf_get_tensor_name(g, i));
            }
            gguf_free(g);
        }
        if (c) ggml_free(c);
    }

    const int32_t T = (int32_t) seqs[0].size();
    const int32_t nv = llama_vocab_n_tokens(llama_model_get_vocab(model));

    amp::AmpReverseTape tape;
    tape.set_allowed_weights(allowed);
    tape.set_polish_mode(true);
    tape.set_use_cuda(use_cuda);
    tape.set_n_threads(4);
    tape.set_n_vocab(nv);
    tape.set_strict_unhandled(true);
    tape.set_profile_first_seq(true);
    if (use_row_scale_y) {
        tape.set_need_linear_y_fn([](const std::string &, const ggml_tensor * w) -> bool {
            return w && w->ne[1] % 16 == 0;
        });
    }

    llama_context_params cp = llama_context_default_params();
    cp.n_seq_max       = (uint32_t) seq_batch;
    cp.kv_unified      = (seq_batch > 1);
    cp.n_ctx           = (uint32_t) (seq_batch * T + 64);
    cp.n_batch         = (uint32_t) (seq_batch * T);
    cp.n_ubatch        = (uint32_t) (seq_batch * T);
    cp.type_k          = GGML_TYPE_F32;
    cp.type_v          = GGML_TYPE_F32;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp.cb_eval         = amp::AmpReverseTape::eval_callback;
    cp.cb_eval_user_data = &tape;

    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) {
        llama_model_free(model);
        return false;
    }

    out.grads.clear();
    out.loss = 0.0;
    amp::AmpBackwardHooks hooks;
    hooks.on_norm_weight = [&](const std::string & wn, const ggml_tensor *, const float * gw, int64_t K) {
        auto & g = out.grads["norm:" + wn];
        if ((int64_t) g.size() != K) g.assign((size_t) K, 0.0f);
        for (int64_t i = 0; i < K; ++i) g[(size_t) i] += gw[i];
    };
    hooks.on_linear = [&](const std::string & wn, const ggml_tensor *,
                          const float *, const float * Y, const float * G, int64_t t_n, int64_t M, int64_t) {
        if (!Y || !G) return;
        auto & g = out.grads["lin:" + wn];
        if ((int64_t) g.size() != M) g.assign((size_t) M, 0.0f);
        for (int64_t t = 0; t < t_n; ++t) {
            for (int64_t r = 0; r < M; ++r) g[(size_t) r] += Y[t * M + r] * G[t * M + r];
        }
    };
    hooks.on_moe_linear = [&](const std::string & wn, const ggml_tensor * wt,
                              int32_t ex, const float *, const float * Y, const float * G, int64_t ns, int64_t M, int64_t) {
        if (!Y || !G || !wt || ex < 0) return;
        const int64_t E = std::max<int64_t>(1, wt->ne[2]);
        auto & g = out.grads["moe:" + wn];
        if ((int64_t) g.size() != E * M) g.assign((size_t) (E * M), 0.0f);
        for (int64_t t = 0; t < ns; ++t) {
            for (int64_t r = 0; r < M; ++r) g[(size_t) (ex * M + r)] += Y[t * M + r] * G[t * M + r];
        }
    };
    hooks.on_bias = [&](const std::string & wn, const ggml_tensor *, const float * gb, int64_t K) {
        auto & g = out.grads["bias:" + wn];
        if ((int64_t) g.size() != K) g.assign((size_t) K, 0.0f);
        for (int64_t i = 0; i < K; ++i) g[(size_t) i] += gb[i];
    };
    hooks.on_row_scale_grad = [&](const std::string & wn, const ggml_tensor *, const float * gs, int64_t M, int64_t) {
        auto & g = out.grads["lin:" + wn];
        if ((int64_t) g.size() != M) g.assign((size_t) M, 0.0f);
        for (int64_t r = 0; r < M; ++r) g[(size_t) r] += gs[r];
    };
    hooks.on_moe_row_scale_grad = [&](const std::string & wn, const ggml_tensor * wt, int32_t ex, const float * gs, int64_t M, int64_t) {
        if (!wt || ex < 0) return;
        const int64_t E = std::max<int64_t>(1, wt->ne[2]);
        auto & g = out.grads["moe:" + wn];
        if ((int64_t) g.size() != E * M) g.assign((size_t) (E * M), 0.0f);
        for (int64_t r = 0; r < M; ++r) g[(size_t) (ex * M + r)] += gs[r];
    };
    hooks.prefer_row_scale_grad = true;

    // Simple deterministic cross-entropy-like surrogate loss on logits for exact gradient checking.
    amp::AmpLogitGradFn loss_fn = [&](int32_t t_flat, const float * lg, int32_t n_v, float * gz) -> double {
        const int32_t bi = t_flat / T;
        const int32_t ti = t_flat % T;
        const int32_t target = (seqs[(size_t) bi][(size_t) ti] + 3) % n_v;
        float mx = lg[0];
        for (int32_t v = 1; v < n_v; ++v) mx = std::max(mx, lg[v]);
        double sum = 0.0;
        for (int32_t v = 0; v < n_v; ++v) sum += std::exp((double) (lg[v] - mx));
        const double inv = 1.0 / sum;
        for (int32_t v = 0; v < n_v; ++v) {
            gz[v] = (float) (std::exp((double) (lg[v] - mx)) * inv - (v == target ? 1.0 : 0.0));
        }
        return -(double) (lg[target] - mx) + std::log(sum);
    };

    const auto t0 = std::chrono::steady_clock::now();
    std::string err;
    double lsum = 0.0;
    if (seq_batch == 1) {
        for (size_t si = 0; si < seqs.size(); ++si) {
            auto single_fn = [&](int32_t ti, const float * lg, int32_t n_v, float * gz) -> double {
                return loss_fn((int32_t) si * T + ti, lg, n_v, gz);
            };
            const double lv = tape.run_sequence_backward(ctx, seqs[si].data(), T, single_fn, hooks, &err);
            if (lv < 0.0) {
                fprintf(stderr, "run_sequence_backward failed on seq %zu: %s\n", si, err.c_str());
                tape.detach_copy_free(ctx);
                llama_free(ctx);
                llama_model_free(model);
                return false;
            }
            lsum += lv;
        }
        out.loss = lsum / (double) seqs.size();
    } else {
        std::vector<const llama_token *> ptrs;
        for (const auto & s : seqs) ptrs.push_back(s.data());
        const double lv = tape.run_batch_backward(ctx, ptrs.data(), T, (int32_t) seqs.size(), loss_fn, hooks, &err);
        if (lv < 0.0) {
            fprintf(stderr, "run_batch_backward failed: %s\n", err.c_str());
            tape.detach_copy_free(ctx);
            llama_free(ctx);
            llama_model_free(model);
            return false;
        }
        out.loss = lv;
    }
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    if (wall_ms_out) *wall_ms_out = ms;
    if (used_cf_last_out) *used_cf_last_out = tape.last_seq_used_copy_free();

    tape.detach_copy_free(ctx);
    llama_free(ctx);
    llama_model_free(model);
    return true;
}

static bool compare_snapshots(const char * label, const GradSnapshot & ref, const GradSnapshot & got, double min_cos, double max_loss_diff) {
    bool ok = true;
    const double ldiff = std::fabs(ref.loss - got.loss);
    if (ldiff > max_loss_diff) {
        fprintf(stderr, "[FAIL] %s loss diff=%.3e (ref=%.8f got=%.8f)\n", label, ldiff, ref.loss, got.loss);
        ok = false;
    }
    double worst_cos = 1.0;
    std::string worst_name;
    size_t compared = 0;
    for (const auto & kv : ref.grads) {
        auto it = got.grads.find(kv.first);
        if (it == got.grads.end()) {
            fprintf(stderr, "[FAIL] %s missing tensor '%s'\n", label, kv.first.c_str());
            ok = false;
            continue;
        }
        const double c = cosine_sim(kv.second, it->second);
        ++compared;
        if (c < worst_cos) {
            worst_cos = c;
            worst_name = kv.first;
        }
        if (c < min_cos) {
            fprintf(stderr, "[FAIL] %s tensor '%s' cosine=%.8f < %.6f\n", label, kv.first.c_str(), c, min_cos);
            ok = false;
        }
    }
    printf("[%s] %s: tensors=%zu loss_diff=%.3e worst_cos=%.8f (%s)\n",
           ok ? "PASS" : "FAIL", label, compared, ldiff, worst_cos, worst_name.c_str());
    return ok;
}

int main(int argc, char ** argv) {
    bool cpu_only = false;
    std::string moe_gguf_arg;
    std::string dense_gguf_arg;
    for (int i = 1; i < argc; ++i) {
        const std::string a(argv[i]);
        if (a == "--cpu-only") cpu_only = true;
        else if (a == "--moe-gguf" && i + 1 < argc) moe_gguf_arg = argv[++i];
        else if (a == "--dense-gguf" && i + 1 < argc) dense_gguf_arg = argv[++i];
    }

    ggml_backend_load_all();
    llama_backend_init();

    const fs::path work = fs::temp_directory_path() / "test_s12_batched";
    fs::create_directories(work);
    const fs::path gpt_oss_path = work / "tiny_gpt_oss_biases.gguf";
    const fs::path corpus_path  = work / "tiny_corpus.txt";

    bool all_ok = true;
    all_ok &= check_ok(write_tiny_gpt_oss_moe(gpt_oss_path), "write tiny gpt-oss MoE with expert biases");
    all_ok &= check_ok(write_tiny_corpus(corpus_path, 8192), "write tiny corpus");

    // Helper: 2 distinct token sequences (length 32)
    std::vector<std::vector<llama_token>> seqs2(2);
    seqs2[0].resize(32);
    seqs2[1].resize(32);
    for (int i = 0; i < 32; ++i) {
        seqs2[0][(size_t) i] = 4 + (i * 7) % 100;
        seqs2[1][(size_t) i] = 4 + (i * 11 + 13) % 100;
    }

    // -----------------------------------------------------------------
    // Test 1: 2-sequence MoE regression test with expert biases (default liveness vs AMP_TAPE_LIVENESS=0)
    // -----------------------------------------------------------------
    {
        printf("\n=== Test 1: 2-seq MoE regression (gpt-oss expert biases) liveness=1 vs liveness=0 (CPU) ===\n");
        GradSnapshot g_full, g_live;
        bool ok = run_capture_grads(gpt_oss_path, seqs2, 1, /*use_cuda=*/false, "0", "0", "0", true, g_full);
        ok &= run_capture_grads(gpt_oss_path, seqs2, 1, /*use_cuda=*/false, "1", "0", "0", true, g_live);
        if (ok) ok &= compare_snapshots("moe-biases-liveness-cpu", g_full, g_live, 0.999999, 1e-6);
        all_ok &= ok;
    }

    // Optional real tiny_moe_a.gguf (if passed via --moe-gguf)
    if (!moe_gguf_arg.empty()) {
        printf("\n=== Test 1b: 2-seq MoE regression (%s) liveness=1 vs liveness=0 (use_cuda=%d) ===\n",
               moe_gguf_arg.c_str(), cpu_only ? 0 : 1);
        GradSnapshot g_full, g_live, g_cf, g_b2;
        double ms_gpu = 0.0, ms_cf = 0.0, ms_b2 = 0.0;
        bool ok = run_capture_grads(moe_gguf_arg, seqs2, 1, !cpu_only, "0", "0", cpu_only ? "0" : "1", true, g_full);
        ok &= run_capture_grads(moe_gguf_arg, seqs2, 1, !cpu_only, "1", "0", cpu_only ? "0" : "1", true, g_live, &ms_gpu);
        if (ok) ok &= compare_snapshots("moe-real-liveness", g_full, g_live, 0.99999, 1e-5);
        if (!cpu_only && ok) {
            printf("\n=== Test 2: S12 Copy-Free Tape Parity (%s) ===\n", moe_gguf_arg.c_str());
            // Repeat 4 sequences so seq 1 builds live_plan and seqs 2-4 run copy-free!
            std::vector<std::vector<llama_token>> seqs4 = { seqs2[0], seqs2[1], seqs2[0], seqs2[1] };
            GradSnapshot g_cf0, g_cf1;
            bool cf_used_b1 = false;
            ok &= run_capture_grads(moe_gguf_arg, seqs4, 1, true, "1", "0", "1", true, g_cf0, &ms_gpu);
            ok &= run_capture_grads(moe_gguf_arg, seqs4, 1, true, "1", "1", "1", true, g_cf1, &ms_cf, &cf_used_b1);
            if (ok) {
                ok &= check_ok(cf_used_b1, "copy_free actually engaged at B=1 on seq >= 2");
                ok &= compare_snapshots("s12-copy-free-parity", g_cf0, g_cf1, 0.99999, 1e-5);
                printf("[INFO] 4-seq wall: copy_free=0 %.2f ms | copy_free=1 %.2f ms (%.2fx) cf_used=%d\n",
                       ms_gpu, ms_cf, (ms_cf > 0.0) ? ms_gpu / ms_cf : 0.0, cf_used_b1 ? 1 : 0);
            }

            printf("\n=== Test 3: S12 Batched Student (B=2 vs B=1x2, repeated B=2 copy-free) Parity (%s) ===\n", moe_gguf_arg.c_str());
            // Run two back-to-back B=2 calls on the same tape/ctx so call 2 MUST engage copy-free at B=2!
            {
                s12_setenv("AMP_TAPE_LIVENESS", "1");
                s12_setenv("AMP_POLISH_COPY_FREE_TAPE", "1");
                s12_setenv("AMP_POLISH_GPU_TAPE", "1");
                s12_setenv("AMP_POLISH_ELEM_CUDA", "1");
                llama_model_params mp = llama_model_default_params();
                mp.n_gpu_layers = 99;
                llama_model * model = llama_model_load_from_file(moe_gguf_arg.c_str(), mp);
                ok &= check_ok(model != nullptr, "load moe model for repeated B=2 copy-free");
                if (model) {
                    std::unordered_set<std::string> allowed;
                    {
                        ggml_context * c = nullptr;
                        gguf_init_params gp = { true, &c };
                        gguf_context * g = gguf_init_from_file(moe_gguf_arg.c_str(), gp);
                        if (g) {
                            for (int64_t i = 0; i < gguf_get_n_tensors(g); ++i) allowed.insert(gguf_get_tensor_name(g, i));
                            gguf_free(g);
                        }
                        if (c) ggml_free(c);
                    }
                    const int32_t T = (int32_t) seqs2[0].size();
                    const int32_t nv = llama_vocab_n_tokens(llama_model_get_vocab(model));
                    amp::AmpReverseTape tape;
                    tape.set_allowed_weights(allowed);
                    tape.set_polish_mode(true);
                    tape.set_use_cuda(true);
                    tape.set_n_threads(4);
                    tape.set_n_vocab(nv);
                    tape.set_strict_unhandled(true);
                    tape.set_need_linear_y_fn([](const std::string &, const ggml_tensor * w) -> bool {
                        return w && w->ne[1] % 16 == 0;
                    });
                    llama_context_params cp = llama_context_default_params();
                    cp.n_seq_max = 2;
                    cp.kv_unified = true;
                    cp.n_ctx = (uint32_t) (2 * T + 64);
                    cp.n_batch = (uint32_t) (2 * T);
                    cp.n_ubatch = (uint32_t) (2 * T);
                    cp.type_k = GGML_TYPE_F32;
                    cp.type_v = GGML_TYPE_F32;
                    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
                    cp.cb_eval = amp::AmpReverseTape::eval_callback;
                    cp.cb_eval_user_data = &tape;
                    llama_context * ctx = llama_init_from_model(model, cp);
                    ok &= check_ok(ctx != nullptr, "init ctx for repeated B=2 copy-free");
                    if (ctx) {
                        bool cf_b2_call1 = false, cf_b2_call2 = false;
                        auto make_b2_loss = [&]() -> amp::AmpLogitGradFn {
                            return [&](int32_t t_flat, const float * lg, int32_t n_v, float * gz) -> double {
                                const int32_t bi = t_flat / T;
                                const int32_t ti = t_flat % T;
                                const int32_t target = (seqs2[(size_t) bi][(size_t) ti] + 3) % n_v;
                                float mx = lg[0];
                                for (int32_t v = 1; v < n_v; ++v) mx = std::max(mx, lg[v]);
                                double sum = 0.0;
                                for (int32_t v = 0; v < n_v; ++v) sum += std::exp((double) (lg[v] - mx));
                                const double inv = 1.0 / sum;
                                for (int32_t v = 0; v < n_v; ++v) gz[v] = (float) (std::exp((double) (lg[v] - mx)) * inv - (v == target ? 1.0 : 0.0));
                                return -(double) (lg[target] - mx) + std::log(sum);
                            };
                        };
                        std::vector<const llama_token *> ptrs = { seqs2[0].data(), seqs2[1].data() };
                        const auto tb0 = std::chrono::steady_clock::now();
                        for (int rep = 0; rep < 2; ++rep) {
                            g_b2.grads.clear();
                            g_b2.loss = 0.0;
                            amp::AmpBackwardHooks hooks;
                            hooks.on_norm_weight = [&](const std::string & wn, const ggml_tensor *, const float * gw, int64_t K) {
                                auto & g = g_b2.grads["norm:" + wn];
                                if ((int64_t) g.size() != K) g.assign((size_t) K, 0.0f);
                                for (int64_t i = 0; i < K; ++i) g[(size_t) i] += gw[i];
                            };
                            hooks.on_linear = [&](const std::string & wn, const ggml_tensor *,
                                                  const float *, const float * Y, const float * G, int64_t t_n, int64_t M, int64_t) {
                                if (!Y || !G) return;
                                auto & g = g_b2.grads["lin:" + wn];
                                if ((int64_t) g.size() != M) g.assign((size_t) M, 0.0f);
                                for (int64_t t = 0; t < t_n; ++t) {
                                    for (int64_t r = 0; r < M; ++r) g[(size_t) r] += Y[t * M + r] * G[t * M + r];
                                }
                            };
                            hooks.on_moe_linear = [&](const std::string & wn, const ggml_tensor * wt,
                                                      int32_t ex, const float *, const float * Y, const float * G, int64_t ns, int64_t M, int64_t) {
                                if (!Y || !G || !wt || ex < 0) return;
                                const int64_t E = std::max<int64_t>(1, wt->ne[2]);
                                auto & g = g_b2.grads["moe:" + wn];
                                if ((int64_t) g.size() != E * M) g.assign((size_t) (E * M), 0.0f);
                                for (int64_t t = 0; t < ns; ++t) {
                                    for (int64_t r = 0; r < M; ++r) g[(size_t) (ex * M + r)] += Y[t * M + r] * G[t * M + r];
                                }
                            };
                            hooks.on_row_scale_grad = [&](const std::string & wn, const ggml_tensor *, const float * gs, int64_t M, int64_t) {
                                auto & g = g_b2.grads["lin:" + wn];
                                if ((int64_t) g.size() != M) g.assign((size_t) M, 0.0f);
                                for (int64_t r = 0; r < M; ++r) g[(size_t) r] += gs[r];
                            };
                            hooks.on_moe_row_scale_grad = [&](const std::string & wn, const ggml_tensor * wt, int32_t ex, const float * gs, int64_t M, int64_t) {
                                if (!wt || ex < 0) return;
                                const int64_t E = std::max<int64_t>(1, wt->ne[2]);
                                auto & g = g_b2.grads["moe:" + wn];
                                if ((int64_t) g.size() != E * M) g.assign((size_t) (E * M), 0.0f);
                                for (int64_t r = 0; r < M; ++r) g[(size_t) (ex * M + r)] += gs[r];
                            };
                            hooks.prefer_row_scale_grad = true;
                            std::string err;
                            const double lv = tape.run_batch_backward(ctx, ptrs.data(), T, 2, make_b2_loss(), hooks, &err);
                            ok &= check_ok(lv >= 0.0, ("repeated B=2 call failed: " + err).c_str());
                            g_b2.loss = lv;
                            if (rep == 0) cf_b2_call1 = tape.last_seq_used_copy_free();
                            else          cf_b2_call2 = tape.last_seq_used_copy_free();
                        }
                        ms_b2 = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tb0).count() * 0.5;
                        ok &= check_ok(cf_b2_call2, "copy_free actually engaged at B=2 on call 2");
                        printf("[INFO] repeated B=2 copy-free engaged: call1=%d call2=%d\n", cf_b2_call1 ? 1 : 0, cf_b2_call2 ? 1 : 0);
                        tape.detach_copy_free(ctx);
                        llama_free(ctx);
                    }
                    llama_model_free(model);
                }
            }
            if (ok) {
                ok &= compare_snapshots("s12-batched-b2-vs-b1", g_live, g_b2, 0.99999, 1e-5);
                printf("[INFO] 2-seq wall: B=1x2 %.2f ms | B=2 %.2f ms (%.2fx)\n",
                       ms_gpu * 0.5, ms_b2, (ms_b2 > 0.0) ? (ms_gpu * 0.5) / ms_b2 : 0.0);
            }
        }
        all_ok &= ok;
    }

    // -----------------------------------------------------------------
    // Test 2b (CUDA): Copy-Free + Batched B=2 on synthetic gpt-oss MoE with expert biases
    // -----------------------------------------------------------------
    if (!cpu_only) {
        printf("\n=== Test 2b/3b: S12 Copy-Free & B=2 on gpt-oss expert-bias MoE (CUDA) ===\n");
        std::vector<std::vector<llama_token>> seqs4 = { seqs2[0], seqs2[1], seqs2[0], seqs2[1] };
        GradSnapshot g_base, g_cf, g_b2;
        double ms0 = 0.0, ms_cf = 0.0, ms_b2 = 0.0;
        bool ok_cf = run_capture_grads(gpt_oss_path, seqs4, 1, true, "1", "0", "1", false, g_base, &ms0);
        ok_cf &= run_capture_grads(gpt_oss_path, seqs4, 1, true, "1", "1", "1", false, g_cf, &ms_cf);
        if (ok_cf) {
            ok_cf &= compare_snapshots("gpt-oss-copy-free-cuda", g_base, g_cf, 0.99999, 1e-5);
            printf("[INFO] gpt-oss 4-seq wall: copy_free=0 %.2f ms | copy_free=1 %.2f ms (%.2fx)\n",
                   ms0, ms_cf, (ms_cf > 0.0) ? ms0 / ms_cf : 0.0);
        }
        GradSnapshot g_2s_b1;
        bool ok_b2 = run_capture_grads(gpt_oss_path, seqs2, 1, true, "1", "0", "1", false, g_2s_b1, &ms0);
        ok_b2 &= run_capture_grads(gpt_oss_path, seqs2, 2, true, "1", "1", "1", false, g_b2, &ms_b2);
        if (ok_b2) {
            ok_b2 &= compare_snapshots("gpt-oss-b2-vs-b1-cuda", g_2s_b1, g_b2, 0.99999, 1e-5);
            printf("[INFO] gpt-oss 2-seq wall: B=1x2 %.2f ms | B=2 %.2f ms (%.2fx)\n",
                   ms0, ms_b2, (ms_b2 > 0.0) ? ms0 / ms_b2 : 0.0);
        }
        all_ok &= (ok_cf && ok_b2);
    }

    // -----------------------------------------------------------------
    // Test 4: 8-step KL Polish KLD Parity (COPY_FREE=0,B=1 vs COPY_FREE=1,B=1 vs COPY_FREE=1,B=2)
    // -----------------------------------------------------------------
    {
        const fs::path p_model = moe_gguf_arg.empty() ? gpt_oss_path : fs::path(moe_gguf_arg);
        printf("\n=== Test 4: 8-step KL Polish KLD Parity (%s, cpu_only=%d) ===\n",
               p_model.string().c_str(), cpu_only ? 1 : 0);
        auto run_polish = [&](const char * cf, const char * sb, const char * gt, double & wall_s) -> amp::AmpKlPolishSummary {
            s12_setenv("AMP_POLISH_COPY_FREE_TAPE", cf);
            s12_setenv("AMP_POLISH_STUDENT_BATCH", sb);
            s12_setenv("AMP_POLISH_GPU_TAPE", gt);
            s12_setenv("AMP_POLISH_ELEM_CUDA", cpu_only ? "0" : "1");
            s12_setenv("AMP_TAPE_LIVENESS", "1");
            const fs::path stud_copy = work / (std::string("stud_cf") + cf + "_sb" + sb + ".gguf");
            std::error_code cec;
            fs::remove(stud_copy, cec);
            fs::copy_file(p_model, stud_copy, cec);
            // Perturb student norm weights in-place via byte offsets so initial KL > 0 and polish runs real 8-step descent.
            {
                gguf_init_params gp = { true, nullptr };
                gguf_context * gf = gguf_init_from_file(stud_copy.string().c_str(), gp);
                if (gf) {
                    const size_t data_off = gguf_get_data_offset(gf);
                    const int64_t nt = gguf_get_n_tensors(gf);
                    std::fstream fs_m(stud_copy.string(), std::ios::in | std::ios::out | std::ios::binary);
                    for (int64_t ti = 0; ti < nt && fs_m; ++ti) {
                        const char * nm = gguf_get_tensor_name(gf, ti);
                        if (!nm || std::string(nm).find("norm") == std::string::npos) continue;
                        if (gguf_get_tensor_type(gf, ti) != GGML_TYPE_F32) continue;
                        const size_t off = data_off + gguf_get_tensor_offset(gf, ti);
                        const size_t nb  = gguf_get_tensor_size(gf, ti);
                        std::vector<float> buf(nb / sizeof(float));
                        fs_m.seekg((std::streamoff) off);
                        fs_m.read(reinterpret_cast<char *>(buf.data()), (std::streamsize) nb);
                        if (fs_m) {
                            for (size_t j = 0; j < buf.size(); ++j) buf[j] *= (j & 1) ? 1.08f : 0.92f;
                            fs_m.seekp((std::streamoff) off);
                            fs_m.write(reinterpret_cast<const char *>(buf.data()), (std::streamsize) nb);
                        }
                    }
                    gguf_free(gf);
                }
            }
            amp::AmpKlPolishOptions opts;
            opts.teacher_model_path = p_model.string();
            opts.student_gguf_path  = stud_copy.string();
            opts.calib_text_path    = corpus_path.string();
            opts.n_steps            = 8;
            opts.seqs_per_step      = 8;
            opts.seq_len            = 128;
            opts.train_tokens       = 8192;
            opts.val_tokens         = 512;
            opts.val_every          = 8;
            opts.deep_frac          = 0.0;
            opts.guard_tokens       = 0;
            opts.cpu_only           = cpu_only;
            opts.polish_norms       = true;
            opts.polish_row_scales  = false;
            opts.lr_norms           = 1e-3;
            const auto t0 = std::chrono::steady_clock::now();
            auto res = amp::amp_run_kl_polish(opts);
            wall_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            return res;
        };

        double w_cpu = 0.0, w_cpu_b2 = 0.0, w_base = 0.0, w_cf = 0.0, w_b2 = 0.0;
        const auto r_cpu  = run_polish("0", "1", "0", w_cpu);
        const auto r_base = cpu_only ? r_cpu : run_polish("0", "1", "1", w_base);
        const auto r_cf   = run_polish("1", "1", cpu_only ? "0" : "1", w_cf);
        const auto r_b2   = run_polish("1", "2", cpu_only ? "0" : "1", w_b2);
        const auto r_cpu_b2 = run_polish("0", "2", "0", w_cpu_b2);
        bool ok = check_ok(r_cpu.ok, "polish cpu baseline ok") &&
                  check_ok(r_base.ok, "polish gpu baseline ok") &&
                  check_ok(r_cf.ok, "polish copy_free=1 batch=1 ok") &&
                  check_ok(r_b2.ok, "polish copy_free=1 batch=2 ok") &&
                  check_ok(r_cpu_b2.ok, "polish cpu batch=2 ok");
        if (!r_cpu.ok)    fprintf(stderr, "  cpu err:    %s\n", r_cpu.error_msg.c_str());
        if (!r_base.ok)   fprintf(stderr, "  base err:   %s\n", r_base.error_msg.c_str());
        if (!r_cf.ok)     fprintf(stderr, "  cf err:     %s\n", r_cf.error_msg.c_str());
        if (!r_b2.ok)     fprintf(stderr, "  b2 err:     %s\n", r_b2.error_msg.c_str());
        if (!r_cpu_b2.ok) fprintf(stderr, "  cpu_b2 err: %s\n", r_cpu_b2.error_msg.c_str());
        if (ok) {
            const double d_cf = std::fabs(r_cf.val_kl_after - r_base.val_kl_after);
            const double d_b2 = std::fabs(r_b2.val_kl_after - r_base.val_kl_after);
            const double d_cpu_b2 = std::fabs(r_cpu_b2.val_kl_after - r_cpu.val_kl_after);
            const double d_gt_vs_cpu = std::fabs(r_base.val_kl_after - r_cpu.val_kl_after);
            printf("[INFO] 8-step KL polish:\n"
                   "  cpu (gt=0,cf=0,B=1): val_kl=%.6f -> %.6f  clipped=%llu  wall=%.3fs\n"
                   "  cpu (gt=0,cf=0,B=2): val_kl=%.6f -> %.6f  diff=%.2e  clipped=%llu  wall=%.3fs\n"
                   "  gpu (gt=1,cf=0,B=1): val_kl=%.6f -> %.6f  diff_vs_cpu=%.2e  clipped=%llu  wall=%.3fs\n"
                   "  gpu (gt=1,cf=1,B=1): val_kl=%.6f -> %.6f  diff_vs_gpu=%.2e  clipped=%llu  wall=%.3fs (%.2fx vs cpu)\n"
                   "  gpu (gt=1,cf=1,B=2): val_kl=%.6f -> %.6f  diff_vs_gpu=%.2e  clipped=%llu  wall=%.3fs (%.2fx vs cpu)\n",
                   r_cpu.val_kl_before, r_cpu.val_kl_after, (unsigned long long) r_cpu.token_rows_clipped, w_cpu,
                   r_cpu_b2.val_kl_before, r_cpu_b2.val_kl_after, d_cpu_b2, (unsigned long long) r_cpu_b2.token_rows_clipped, w_cpu_b2,
                   r_base.val_kl_before, r_base.val_kl_after, d_gt_vs_cpu, (unsigned long long) r_base.token_rows_clipped, w_base,
                   r_cf.val_kl_before, r_cf.val_kl_after, d_cf, (unsigned long long) r_cf.token_rows_clipped, w_cf, w_cf > 0 ? w_cpu / w_cf : 0.0,
                   r_b2.val_kl_before, r_b2.val_kl_after, d_b2, (unsigned long long) r_b2.token_rows_clipped, w_b2, w_b2 > 0 ? w_cpu / w_b2 : 0.0);
            ok &= check_ok(d_cpu_b2 <= 1e-4, "8-step KLD parity cpu B=2 vs cpu B=1 <= 0.0001");
            ok &= check_ok(d_cf <= 1e-4, "8-step KLD parity cf=1,B=1 vs base <= 0.0001");
            ok &= check_ok(d_b2 <= 1e-4, "8-step KLD parity cf=1,B=2 vs base <= 0.0001");
        }
        all_ok &= ok;
    }

    // -----------------------------------------------------------------
    // Test 4a (P1-A): 8-step KL polish with polish_row_scales=true (clipped by default, GPU_ROWDOT=0)
    // -----------------------------------------------------------------
    if (!moe_gguf_arg.empty()) {
        printf("\n=== Test 4a: P1-A row-scale clipping parity (polish_row_scales=true, GPU_ROWDOT=0) ===\n");
        auto run_rs = [&](const char * cf, const char * sb, const char * gt, const char * grd) -> amp::AmpKlPolishSummary {
            s12_setenv("AMP_POLISH_COPY_FREE_TAPE", cf);
            s12_setenv("AMP_POLISH_STUDENT_BATCH", sb);
            s12_setenv("AMP_POLISH_GPU_TAPE", gt);
            s12_setenv("AMP_POLISH_GPU_ROWDOT", grd);
            s12_setenv("AMP_POLISH_ELEM_CUDA", cpu_only ? "0" : "1");
            s12_setenv("AMP_TAPE_LIVENESS", "1");
            const fs::path stud_copy = work / (std::string("stud_rs_cf") + cf + "_sb" + sb + "_gt" + gt + ".gguf");
            std::error_code cec;
            fs::remove(stud_copy, cec);
            fs::copy_file(fs::path(moe_gguf_arg), stud_copy, cec);
            {
                gguf_init_params gp = { true, nullptr };
                gguf_context * gf = gguf_init_from_file(stud_copy.string().c_str(), gp);
                if (gf) {
                    const size_t data_off = gguf_get_data_offset(gf);
                    const int64_t nt = gguf_get_n_tensors(gf);
                    std::fstream fs_m(stud_copy.string(), std::ios::in | std::ios::out | std::ios::binary);
                    for (int64_t ti = 0; ti < nt && fs_m; ++ti) {
                        const char * nm = gguf_get_tensor_name(gf, ti);
                        if (!nm || std::string(nm).find("norm") == std::string::npos) continue;
                        if (gguf_get_tensor_type(gf, ti) != GGML_TYPE_F32) continue;
                        const size_t off = data_off + gguf_get_tensor_offset(gf, ti);
                        const size_t nb  = gguf_get_tensor_size(gf, ti);
                        std::vector<float> buf(nb / sizeof(float));
                        fs_m.seekg((std::streamoff) off);
                        fs_m.read(reinterpret_cast<char *>(buf.data()), (std::streamsize) nb);
                        if (fs_m) {
                            for (size_t j = 0; j < buf.size(); ++j) buf[j] *= (j & 1) ? 1.08f : 0.92f;
                            fs_m.seekp((std::streamoff) off);
                            fs_m.write(reinterpret_cast<const char *>(buf.data()), (std::streamsize) nb);
                        }
                    }
                    gguf_free(gf);
                }
            }
            amp::AmpKlPolishOptions opts;
            opts.teacher_model_path = moe_gguf_arg;
            opts.student_gguf_path  = stud_copy.string();
            opts.calib_text_path    = corpus_path.string();
            opts.n_steps            = 4;
            opts.seqs_per_step      = 4;
            opts.seq_len            = 64;
            opts.train_tokens       = 2048;
            opts.val_tokens         = 256;
            opts.val_every          = 4;
            opts.deep_frac          = 0.0;
            opts.guard_tokens       = 0;
            opts.cpu_only           = cpu_only;
            opts.polish_norms       = true;
            opts.polish_row_scales  = true;
            opts.lr_norms           = 1e-3;
            opts.lr_scales          = 1e-3;
            return amp::amp_run_kl_polish(opts);
        };
        const auto r_cpu = run_rs("0", "1", "0", "0");
        const auto r_g1  = cpu_only ? r_cpu : run_rs("1", "1", "1", "0");
        const auto r_g2  = cpu_only ? r_cpu : run_rs("1", "2", "1", "0");
        bool ok = check_ok(r_cpu.ok && r_g1.ok && r_g2.ok, "row-scale polish runs ok");
        if (ok) {
            const double d1 = std::fabs(r_g1.val_kl_after - r_cpu.val_kl_after);
            const double d2 = std::fabs(r_g2.val_kl_after - r_cpu.val_kl_after);
            printf("[INFO] P1-A row-scale clip check:\n"
                   "  cpu  (gt=0,cf=0,B=1): kl=%.6f -> %.6f  clipped=%llu\n"
                   "  gpu  (gt=1,cf=1,B=1): kl=%.6f -> %.6f  diff=%.2e  clipped=%llu\n"
                   "  gpu  (gt=1,cf=1,B=2): kl=%.6f -> %.6f  diff=%.2e  clipped=%llu\n",
                   r_cpu.val_kl_before, r_cpu.val_kl_after, (unsigned long long) r_cpu.token_rows_clipped,
                   r_g1.val_kl_before,  r_g1.val_kl_after,  d1, (unsigned long long) r_g1.token_rows_clipped,
                   r_g2.val_kl_before,  r_g2.val_kl_after,  d2, (unsigned long long) r_g2.token_rows_clipped);
            ok &= check_ok(d1 <= 1e-4 && d2 <= 1e-4, "P1-A row-scale clip parity <= 0.0001");
            // When GPU_ROWDOT=0, CPU and GPU clip counts must match closely (exact for identical trajectories).
            if (r_cpu.token_rows_clipped > 0) {
                ok &= check_ok(r_g1.token_rows_clipped > 0 && r_g2.token_rows_clipped > 0,
                               "P1-A clipping remained active on GPU path with GPU_ROWDOT=0");
            }
        }
        all_ok &= ok;
    }

    // -----------------------------------------------------------------
    // Test 4b: Explicit outlier-clipping parity test (P1-1 / P1-2: B=2 vs B=1x2, multi-head norms)
    // -----------------------------------------------------------------
    {
        printf("\n=== Test 4b: Outlier-clipping per-sequence parity (B=2 vs B=1x2, cap=8x median) ===\n");
        const int64_t B = 2, T = 16, H = 4, K = 32;
        const size_t total = (size_t) (B * T * H * K);
        std::vector<float> x(total), dy(total);
        std::mt19937 rng(777u);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        for (size_t i = 0; i < total; ++i) { x[i] = nd(rng); dy[i] = nd(rng); }
        // Make seq 0 MUCH larger overall AND put an outlier spike in seq 1 so pooled-median clipping diverges sharply!
        for (int64_t i = 0; i < T * H * K; ++i) dy[(size_t) i] *= 20.0f;
        for (int64_t h = 0; h < H; ++h) {
            for (int64_t c = 0; c < K; ++c) {
                dy[(size_t) (((T + 3) * H + h) * K + c)] *= 30.0f;
            }
        }
        std::vector<float> g_ref((size_t) K, 0.0f), g_sliced((size_t) K, 0.0f);
        uint64_t clip_ref = 0, clip_sliced = 0;
        const size_t seq_stride = (size_t) (T * H * K);
        for (int64_t b = 0; b < B; ++b) {
            auto st = amp::amp_polish_accumulate_rows(x.data() + (size_t) b * seq_stride,
                                                      dy.data() + (size_t) b * seq_stride,
                                                      T, H, K, g_ref.data(), 8.0, 1);
            clip_ref += st.clipped;
        }
        // Emulate fixed sequence-major slicing in on_norm_rows
        const int64_t rows = B * T * H;
        const int64_t b_tokens = B * T;
        const int64_t heads = rows / b_tokens;
        for (int64_t b = 0; b < B; ++b) {
            const size_t off = (size_t) b * (size_t) T * (size_t) heads * (size_t) K;
            auto st = amp::amp_polish_accumulate_rows(x.data() + off, dy.data() + off,
                                                      T, heads, K, g_sliced.data(), 8.0, 1);
            clip_sliced += st.clipped;
        }
        // Also verify broken pooled-median diverges (confirms the test actually detects P1-1/P1-2!).
        std::vector<float> g_pooled((size_t) K, 0.0f);
        auto st_pooled = amp::amp_polish_accumulate_rows(x.data(), dy.data(), B * T, H, K, g_pooled.data(), 8.0, 1);
        const double cos_ok = cosine_sim(g_ref, g_sliced);
        const double cos_pooled = cosine_sim(g_ref, g_pooled);
        bool ok = check_ok(clip_ref > 0 && clip_ref == clip_sliced, "outlier clipping fired identically on B=1x2 vs sliced B=2");
        ok &= check_ok(cos_ok >= 0.9999999, "sliced B=2 matches B=1x2 exactly under outlier clipping");
        ok &= check_ok(cos_pooled < 0.99999 || st_pooled.clipped != clip_ref, "test distinguishes broken pooled clipping");
        printf("[%s] outlier-clip-parity: clip_ref=%llu clip_sliced=%llu clip_pooled=%zu cos_sliced=%.8f cos_pooled=%.8f\n",
               ok ? "PASS" : "FAIL", (unsigned long long) clip_ref, (unsigned long long) clip_sliced,
               st_pooled.clipped, cos_ok, cos_pooled);
        all_ok &= ok;
    }

    // -----------------------------------------------------------------
    // Test 5: Inference path untouched when cb_pre_alloc == nullptr
    // -----------------------------------------------------------------
    {
        printf("\n=== Test 5: Inference path untouched when pre_alloc hook is nullptr ===\n");
        llama_model_params mp = llama_model_default_params();
        mp.n_gpu_layers = cpu_only ? 0 : 99;
        llama_model * model = llama_model_load_from_file(gpt_oss_path.string().c_str(), mp);
        bool ok = check_ok(model != nullptr, "load model for inference check");
        if (ok) {
            const int32_t nv = llama_vocab_n_tokens(llama_model_get_vocab(model));
            auto run_inf = [&]() -> std::vector<float> {
                llama_context_params cp = llama_context_default_params();
                cp.n_ctx = 128;
                cp.n_batch = 64;
                llama_context * ctx = llama_init_from_model(model, cp);
                std::vector<float> logits;
                if (!ctx) return logits;
                common_batch b(ctx);
                for (int i = 0; i < 16; ++i) b.add(4 + i, i, 0, i == 15);
                if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, b.get()) == 0) {
                    const float * lp = llama_get_logits_ith(ctx, 15);
                    if (lp) logits.assign(lp, lp + nv);
                }
                llama_free(ctx);
                return logits;
            };
            const auto l1 = run_inf();
            GradSnapshot gs;
            if (!cpu_only) {
                (void) run_capture_grads(gpt_oss_path, seqs2, 2, true, "1", "1", "1", false, gs);
            }
            const auto l2 = run_inf();
            ok &= check_ok(!l1.empty() && l1.size() == l2.size() &&
                           std::memcmp(l1.data(), l2.data(), l1.size() * sizeof(float)) == 0,
                           "inference logits bit-identical with cb_pre_alloc == nullptr");
            printf("[%s] inference-untouched: %zu logits memcmp equal\n", ok ? "PASS" : "FAIL", l1.size());
            llama_model_free(model);
        }
        all_ok &= ok;
    }

    (void) dense_gguf_arg;
    std::error_code ec;
    fs::remove_all(work, ec);
    printf("\n=== test_s12_batched: %s ===\n", all_ok ? "ALL PASSED" : "FAILED");
    return all_ok ? 0 : 1;
}
