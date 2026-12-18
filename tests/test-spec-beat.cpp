#include "sampling.h"
#include "arg.h"
#include "spec-defaults.h"
#include "speculative-copy.h"
#include "speculative-copy-json.h"
#include "arch-defaults.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "gguf.h"

#ifdef NDEBUG
#undef NDEBUG
#endif
#include <algorithm>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>
#ifndef _WIN32
#include <sys/stat.h>
#include <unistd.h>
#endif

static void test_model_mtp_default() {
#ifndef _WIN32
    char path[] = "/tmp/test-spec-default-XXXXXX";
    const int fd = mkstemp(path);
    assert(fd >= 0);
    FILE * file = fdopen(fd, "wb");
    assert(file);
    auto * metadata = gguf_init_empty();
    gguf_set_val_str(metadata, "general.architecture", "qwen35");
    gguf_set_val_u32(metadata, "qwen35.block_count", 2);
    gguf_set_val_u32(metadata, "qwen35.nextn_predict_layers", 1);
    ggml_init_params gp = {ggml_tensor_overhead(), nullptr, true};
    auto * ctx = ggml_init(gp);
    assert(ctx);
    auto * tensor = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);
    ggml_set_name(tensor, "blk.1.nextn.eh_proj.weight");
    gguf_add_tensor(metadata, tensor);
    assert(gguf_write_to_file_ptr(metadata, file, true));
    assert(fclose(file) == 0);
    gguf_free(metadata);
    ggml_free(ctx);

    const struct {
        std::vector<std::string> options;
        bool automatic;
        bool mode_biased;
    } cases[] = {
        {{}, true, true},
        {{"--no-spec-mb-mtp"}, true, false},
        {{"--spec-mb-mtp"}, true, true},
        {{"--spec-type", "draft-mtp"}, false, true},
        {{"--spec-type", "draft-mtp-adaptive"}, false, true},
        {{"--spec-type", "draft-mtp", "--no-spec-mb-mtp"}, false, false},
        {{"--spec-type", "draft-mtp-adaptive", "--no-spec-mb-mtp"}, false, false},
        {{"--spec-type", "none"}, false, false},
        {{"--spec-draft-n-max", "0"}, false, false},
    };
    for (const auto & test : cases) {
        std::vector<std::string> args = {"test-spec-beat", "-m", path};
        args.insert(args.end(), test.options.begin(), test.options.end());
        std::vector<char *> argv;
        for (auto & arg : args) { argv.push_back(&arg[0]); }
        common_params params;
        assert(common_params_parse(argv.size(), argv.data(), params, LLAMA_EXAMPLE_SERVER));
        if (test.automatic) {
            assert(params.speculative.types == std::vector<common_speculative_type>{COMMON_SPECULATIVE_TYPE_NONE});
        }
        assert(common_speculative_apply_model_default(params));
        assert(params.sampling.spec_lossy == test.mode_biased);
        if (test.automatic) {
            assert(params.speculative.types.back() == COMMON_SPECULATIVE_TYPE_DRAFT_MTP_ADAPTIVE);
        }
        assert(common_speculative_apply_model_default(params));
        assert(params.sampling.spec_lossy == test.mode_biased);
    }
    assert(unlink(path) == 0);
    puts("model-header automatic MTP, explicit choices and repeated resolution: PASS");
#endif
}

// the arch table's file drafter (Inkling 2): the published name first, the older local name as the fallback, and
// --card-drafter off on 24ink stays off through common_speculative_apply_model_default
static void test_arch_file_drafter() {
#ifndef _WIN32
    char dir_t[] = "/tmp/test-arch-drafter-XXXXXX";
    assert(mkdtemp(dir_t));
    const std::string dir = dir_t;
    const std::string model = dir + "/model.gguf";
    const std::string pub   = dir + "/Inkling-2-Mini-ATX-Drafter-Q8_0.gguf";
    const std::string fold  = dir + "/Inkling-2-Mini-DSpark-Q8_0-fold.gguf";
    {
        auto * metadata = gguf_init_empty();
        gguf_set_val_str(metadata, "general.architecture", "inkling2");
        assert(gguf_write_to_file(metadata, model.c_str(), true));
        gguf_free(metadata);
    }
    auto touch = [](const std::string & f) { FILE * fp = fopen(f.c_str(), "wb"); assert(fp); fclose(fp); };

    common_arch_spec_default row;
    assert(common_arch_spec_default_get("inkling2", row));
    assert(row.model == "Inkling-2-Mini-ATX-Drafter-Q8_0.gguf");
    assert(common_arch_spec_default_file(row, model).empty());
    touch(fold);
    assert(common_arch_spec_default_file(row, model) == fold);
    touch(pub);
    assert(common_arch_spec_default_file(row, model) == pub);
    printf("arch table drafter beside %s: %s\n", model.c_str(), common_arch_spec_default_file(row, model).c_str());

    auto parse = [&](std::vector<std::string> options, common_params & params) {
        std::vector<std::string> args = {"test-spec-beat", "-m", model};
        args.insert(args.end(), options.begin(), options.end());
        std::vector<char *> argv;
        for (auto & arg : args) { argv.push_back(&arg[0]); }
        assert(common_params_parse(argv.size(), argv.data(), params, LLAMA_EXAMPLE_SERVER));
    };
    {
        common_params params;
        parse({"--preset", "24ink"}, params);
        assert(params.speculative.draft.mparams.path == pub);
        printf("--preset 24ink: drafter %s\n", params.speculative.draft.mparams.path.c_str());
    }
    {
        common_params params;
        parse({"--preset", "24ink", "--card-drafter", "off"}, params);
        assert(!params.speculative.has_dft());
        assert(params.speculative.user_set & COMMON_PARAMS_SPECULATIVE_USER_TYPE);
        assert(common_speculative_apply_model_default(params));
        assert(!params.speculative.has_dft());
        assert(params.speculative.types == std::vector<common_speculative_type>{COMMON_SPECULATIVE_TYPE_NONE});
        puts("--preset 24ink --card-drafter off: no drafter after the arch table default");
    }
    assert(unlink(pub.c_str()) == 0 && unlink(fold.c_str()) == 0 && unlink(model.c_str()) == 0 && rmdir(dir_t) == 0);
    puts("arch table file drafter: published name, fallback name, --card-drafter off: PASS");
#endif
}

// T20-FIXES: the LLAMA_DSPARK_FRNN_DEV default follows what the drafter file is (DSpark GGUF with a Markov rank above 0),
// not the folder it sits in or its file name. Goes through the production common_arch_defaults_apply() with an injected
// GPU size (the real selection needs a 24 GB card).
static void test_frnn_drafter_identity() {
#ifndef _WIN32
    char dir_a[] = "/tmp/test-frnn-a-XXXXXX";
    char dir_b[] = "/tmp/test-frnn-b-XXXXXX";
    assert(mkdtemp(dir_a) && mkdtemp(dir_b));
    const std::string model = std::string(dir_a) + "/model.gguf";
    const std::string far   = std::string(dir_b) + "/my-renamed-drafter.gguf";
    const std::string zero  = std::string(dir_b) + "/zero-rank.gguf";
    const std::string str   = std::string(dir_b) + "/string-rank.gguf";
    const std::string plain = std::string(dir_b) + "/plain-dspark.gguf";
    const std::string wrong = std::string(dir_b) + "/other-arch.gguf";
    auto write = [](const std::string & f, const char * arch, int rank_kind /*0 none, 1 u32 256, 2 u32 0, 3 string*/) {
        auto * g = gguf_init_empty();
        gguf_set_val_str(g, "general.architecture", arch);
        if (rank_kind == 1) { gguf_set_val_u32(g, "dflash.dspark.markov_rank", 256); }
        if (rank_kind == 2) { gguf_set_val_u32(g, "dflash.dspark.markov_rank", 0); }
        if (rank_kind == 3) { gguf_set_val_str(g, "dflash.dspark.markov_rank", "256"); }
        assert(gguf_write_to_file(g, f.c_str(), true));
        gguf_free(g);
    };
    write(model, "inkling2", 0);
    write(far,   "dflash", 1);
    write(zero,  "dflash", 2);
    write(str,   "dflash", 3);
    write(plain, "dflash", 0);
    write(wrong, "llama",  1);
    auto run = [&](const std::string & draft, int n_parallel = 1, size_t gpu_mib = 24576) {
        common_params params;
        params.model.path = model;
        params.n_parallel = n_parallel;
        params.speculative.types = { COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK };
        params.speculative.draft.mparams.path = draft;
        common_arch_test_set_gpu_mib(gpu_mib);
        common_arch_defaults_rearm();
        common_arch_defaults_apply(params);   // the production selection and application
        const char * e = getenv("LLAMA_DSPARK_FRNN_DEV");
        const bool applied = e && std::string(e) == "1";
        unsetenv("LLAMA_DSPARK_FRNN_DEV");
        common_arch_defaults_rearm();
        return applied;
    };
    unsetenv("LLAMA_DSPARK_FRNN_DEV");
    unsetenv("LLAMA_ARCH_DRAFTER_BY_PATH");
    assert(run(far));                         // other folder, other name, Markov rank > 0: the default is applied
    assert(!run(far, 2));                     // two slots: measured at one slot only
    assert(!run(far, 1, 12288));              // 12 GB card: below min_gpu_mib
    assert(!run(zero));                       // rank 0: no Markov head
    assert(!run(str));                        // rank stored as a string
    assert(!run(plain));                      // no rank key
    assert(!run(wrong));                      // wrong architecture
    assert(!run(std::string(dir_b) + "/missing.gguf"));
    setenv("LLAMA_DSPARK_FRNN_DEV", "0", 1);  // an explicit user value (0 included) wins
    {
        common_params params; params.model.path = model; params.speculative.types = { COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK };
        params.speculative.draft.mparams.path = far;
        common_arch_test_set_gpu_mib(24576); common_arch_defaults_rearm(); common_arch_defaults_apply(params);
        assert(std::string(getenv("LLAMA_DSPARK_FRNN_DEV")) == "0");
        common_arch_defaults_rearm();
    }
    unsetenv("LLAMA_DSPARK_FRNN_DEV");
    setenv("LLAMA_ARCH_DRAFTER_BY_PATH", "1", 1);
    assert(!run(far));                        // kill switch: the old beside-the-model rule
    unsetenv("LLAMA_ARCH_DRAFTER_BY_PATH");
    common_arch_test_set_gpu_mib((size_t) -1);
    for (const auto & f : { model, far, zero, str, plain, wrong }) { assert(unlink(f.c_str()) == 0); }
    assert(rmdir(dir_a) == 0 && rmdir(dir_b) == 0);
    puts("frnn default via common_arch_defaults_apply: renamed/other folder, 2 slots, 12 GB, zero rank, string rank, plain, wrong arch, missing, user 0, kill switch: PASS");
#endif
}

static std::vector<llama_token_data> probs(std::initializer_list<float> p) {
    std::vector<llama_token_data> result;
    for (float value : p) {
        result.push_back({(llama_token) result.size(), std::log(value), value});
    }
    return result;
}

static common_sampler_pq_result verify_pq_reference(const llama_token_data_array & p, const std::vector<llama_token_data> & q,
        llama_token d, llama_token x, std::mt19937 & rng, bool beat, common_sampler_pq_stats & stats,
        const llama_vocab * vocab, const std::function<bool(llama_token)> & is_stop) {
    auto q_of = [&](llama_token id) -> double {
        for (const auto & c : q) {
            if (c.id == id) {
                return c.p;
            }
        }
        return 0.0;
    };
    double p_d = 0.0, sum_min = 0.0;
    for (size_t k = 0; k < p.size; ++k) {
        const auto & c = p.data[k];
        if (c.id == d) {
            p_d = c.p;
        }
        sum_min += std::min((double) c.p, q_of(c.id));
    }
    const double q_d = q_of(d);
    stats.n_pos++;
    stats.sum_p_d += p_d;
    stats.sum_min += sum_min;

    std::uniform_real_distribution<double> uniform(0.0, 1.0);
    common_sampler_pq_result res{d};
    res.accepted = x == d;
    if (res.accepted) {
        stats.n_match++;
    } else if (p_d > 0.0 && q_d > 0.0 && p_d < 1.0) {
        const double a = std::min(1.0, p_d / q_d);
        const double r = (a - p_d) / (1.0 - p_d);
        if (r > 0.0 && uniform(rng) < r) {
            res.accepted = true;
            stats.n_extra++;
        }
    }
    if (res.accepted) {
        return res;
    }

    double total = 0.0;
    for (size_t k = 0; k < p.size; ++k) {
        total += std::max(0.0, (double) p.data[k].p - q_of(p.data[k].id));
    }
    res.id = x;
    if (total > 0.0) {
        const double target = uniform(rng) * total;
        double run = 0.0;
        for (size_t k = 0; k < p.size; ++k) {
            const auto & c = p.data[k];
            const double mass = std::max(0.0, (double) c.p - q_of(c.id));
            if (beat && mass <= 0.0) {
                continue;
            }
            // Keep the last positive entry as a rounding fallback. Zero residual mass is never selected.
            if (beat) {
                res.id = c.id;
                res.p_replacement = c.p;
            }
            run += mass;
            if (beat ? run > target : run >= target) {
                res.id = c.id;
                res.p_replacement = c.p;
                break;
            }
        }
    } else {
        res.p_replacement = 0.0;
        for (size_t k = 0; k < p.size; ++k) {
            if (p.data[k].id == x) { res.p_replacement = p.data[k].p; break; }
        }
    }
    res.replacement = res.id;
    const auto ends = [&](llama_token id) {
        return (vocab && llama_vocab_is_eog(vocab, id)) || (is_stop && is_stop(id));
    };
    if (beat && !ends(d) && !ends(res.replacement) && p_d >= res.p_replacement) {
        res.id = d;
        res.accepted = true;
        res.rescued = true;
        stats.n_lossy++;
    } else {
        stats.n_rej++;
    }
    return res;
}

static void test_verifier_identity() {
    std::mt19937 inputs(90817);
    size_t checked = 0;
    for (int support : {1, 3, 4, 5, 20, 40, 64, 65, 129}) {
        for (int shape = 0; shape < 3; ++shape) {
            std::vector<llama_token_data> p, q;
            double ps = 0.0, qs = 0.0;
            for (int k = 0; k < support; ++k) {
                const float mass = k % 7 == 1 ? 0.0f : 1.0f + inputs() % 97;
                p.push_back({3*k + 7, 0.0f, mass}); ps += mass;
                if (shape != 2 || k % 3 != 1) {
                    const float qm = k % 5 == 2 ? 0.0f : 1.0f + inputs() % 89;
                    q.push_back({shape == 1 && k % 4 == 0 ? 10000 + k : 3*k + 7, 0.0f, qm}); qs += qm;
                }
            }
            for (auto & c : p) { c.p /= ps; }
            for (auto & c : q) { c.p /= qs; }
            if (shape != 0) { std::shuffle(p.begin(), p.end(), inputs); std::shuffle(q.begin(), q.end(), inputs); }
            llama_token_data_array arr{p.data(), p.size(), 0, false};
            for (bool beat : {false, true}) {
                std::mt19937 actual(717), reference(actual);
                common_sampler_pq_stats as, rs;
                const auto stop = [](llama_token id) { return id % 11 == 7; };
                for (int i = 0; i < 512; ++i) {
                    const llama_token d = i % 17 == 0 ? 77777 : q[inputs() % q.size()].id;
                    const llama_token x = p[inputs() % p.size()].id;
                    const auto a = common_sampler_verify_pq(arr, q, d, x, actual, beat, as, nullptr, stop);
                    const auto r = verify_pq_reference(arr, q, d, x, reference, beat, rs, nullptr, stop);
                    assert(a.id == r.id && a.replacement == r.replacement && a.p_replacement == r.p_replacement);
                    assert(a.accepted == r.accepted && a.rescued == r.rescued && actual == reference);
                    assert(as.n_pos == rs.n_pos && as.n_match == rs.n_match && as.n_extra == rs.n_extra);
                    assert(as.n_rej == rs.n_rej && as.n_lossy == rs.n_lossy);
                    assert(as.n_mb_weighted == 0 && as.n_mb_no_consec == 0);
                    assert(as.sum_p_d == rs.sum_p_d && as.sum_min == rs.sum_min);
                    ++checked;
                }
            }
        }
    }
    printf("cached verifier identity: %zu token/counter/RNG cases PASS\n", checked);
}

static void test_identity_and_ties() {
    auto p = probs({0.05f, 0.95f}), q = probs({0.8f, 0.2f});
    llama_token_data_array arr{p.data(), p.size(), 1, false};
    std::mt19937 e(7300), b(e);
    common_sampler_pq_stats es, bs;
    for (int i = 0; i < 10000; ++i) {
        auto exact = common_sampler_verify_pq(arr, q, 0, 1, e, false, es);
        auto beat = common_sampler_verify_pq(arr, q, 0, 1, b, true, bs);
        assert(exact.id == beat.id && exact.accepted == beat.accepted);
        assert(exact.replacement == beat.replacement && exact.p_replacement == beat.p_replacement);
        assert(!beat.rescued && e == b);
    }
    assert(es.n_rej > 9000 && bs.n_lossy == 0);
    p = probs({0.5f, 0.5f}); q = probs({0.75f, 0.25f});
    arr.data = p.data();
    bool tied = false;
    for (int i = 0; i < 100; ++i) {
        e.seed(i); b = e;
        auto exact = common_sampler_verify_pq(arr, q, 0, 1, e, false, es);
        auto beat = common_sampler_verify_pq(arr, q, 0, 1, b, true, bs);
        assert(e == b);
        if (!exact.accepted) {
            assert(exact.id == 1 && beat.id == 0 && beat.rescued && beat.accepted);
            assert(beat.replacement == 1 && beat.p_replacement == 0.5);
            tied = true;
        }
    }
    assert(tied);
    puts("no-rescue identity/RNG, equality rescue and actual Y: PASS");
}

static void test_laws() {
    auto p = probs({0.50f, 0.30f, 0.20f}), q = probs({0.75f, 0.10f, 0.15f});
    llama_token_data_array arr{p.data(), p.size(), 0, false};
    std::discrete_distribution<int> pd({.5, .3, .2}), qd({.75, .1, .15});
    const double expected[2][3] = {{.5, .3, .2}, {.75, .1, .15}};
    for (int arm = 0; arm < 2; ++arm) {
        std::mt19937 draws(123), rng(456);
        common_sampler_pq_stats stats;
        int counts[3] = {};
        constexpr int n = 400000;
        for (int i = 0; i < n; ++i) {
            const int d = qd(draws), x = pd(draws);
            auto res = common_sampler_verify_pq(arr, q, d, x, rng, arm != 0, stats);
            counts[res.id]++;
        }
        for (int k = 0; k < 3; ++k) {
            assert(std::abs((double) counts[k] / n - expected[arm][k]) < .004);
        }
        assert(stats.n_pos == n);
        assert(stats.n_match + stats.n_extra + stats.n_rej + stats.n_lossy == n);
    }
    // p=0 draft cannot beat any positive residual; absent q support keeps target tail intact.
    p = probs({0.0f, 0.4f, 0.6f}); q = probs({1.0f}); arr.data = p.data();
    std::mt19937 rng(42);
    common_sampler_pq_stats stats;
    for (int i = 0; i < 1000; ++i) {
        auto r = common_sampler_verify_pq(arr, q, 0, 2, rng, true, stats);
        assert(!r.rescued && !r.accepted && r.id > 0 && r.p_replacement > 0.0);
    }
    puts("400K-draw exact and beat laws, counters, zero/absent support: PASS");
}

static void test_mode_distribution() {
    auto p = probs({.50f, .30f, .20f}), q = probs({.75f, .10f, .15f});
    llama_token_data_array arr{p.data(), p.size(), 0, false};
    auto law = common_sampler_pq_mode_distribution(arr, q);
    for (size_t k = 0; k < law.size(); ++k) { assert(std::abs(law[k] - q[k].p) < 1e-6); }
    // Both sides of the ending veto must preserve the exact law for this single excess token.
    for (int ending : {0, 1, 2}) {
        const auto stop = [ending](llama_token id) { return id == ending; };
        law = common_sampler_pq_mode_distribution(arr, q, stop);
        std::mt19937 draws(391), rng(729);
        std::discrete_distribution<int> pd({.5, .3, .2}), qd({.75, .1, .15});
        int counts[3] = {}; common_sampler_pq_stats stats;
        for (int i = 0; i < 100000; ++i) {
            const int d = qd(draws), x = pd(draws);
            counts[common_sampler_verify_pq(arr, q, d, x, rng, true, stats, nullptr, stop).id]++;
        }
        double sum = 0.0;
        for (int k = 0; k < 3; ++k) {
            assert(law[k] >= 0.0 && std::abs(counts[k]/100000.0 - law[k]) < .006);
            sum += law[k];
        }
        assert(std::abs(sum - 1.0) < 1e-6);
    }
    // Equal probabilities rescue; missing q support and zero p support are valid.
    p = probs({.5f, .5f, 0.f}); q = probs({.75f, 0.f, .25f}); arr.data = p.data();
    law = common_sampler_pq_mode_distribution(arr, q);
    assert(std::abs(law[0] - .75) < 1e-6 && std::abs(law[1] - .25) < 1e-6 && law[2] == 0.0);
    q = p; law = common_sampler_pq_mode_distribution(arr, q);
    for (size_t k = 0; k < law.size(); ++k) { assert(law[k] == p[k].p); }
    puts("mode-biased local law, ending veto, ties, missing/zero support: PASS");
}

static void test_model_state(const char * path, bool mode_biased) {
    ggml_backend_load_all();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    mp.load_mtp = true;
    ggml_backend_dev_t devices[] = {ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU), nullptr};
    mp.devices = devices;
    auto * model = llama_model_load_from_file(path, mp);
    assert(model);
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 128; cp.n_batch = 8; cp.n_ubatch = 8; cp.n_threads = 2; cp.n_threads_batch = 2;
    cp.n_rs_seq = 8;
    auto * ctx = llama_init_from_model(model, cp);
    assert(ctx);
    llama_token input[5] = {1, 2, 3, 4, 5};
    auto batch = llama_batch_init(5, 0, 1);
    batch.n_tokens = 5;
    for (int i = 0; i < 5; ++i) {
        batch.token[i] = input[i]; batch.pos[i] = i; batch.n_seq_id[i] = 1;
        batch.seq_id[i][0] = 0; batch.logits[i] = true;
    }
    assert(llama_decode(ctx, batch) == 0);
    const auto * vocab = llama_model_get_vocab(model);
    const int n = llama_vocab_n_tokens(vocab);
    const llama_token eog = llama_vocab_eos(vocab);
    assert(eog >= 0 && eog != 20 && eog != 21);
    auto set_p = [&](bool stop) {
        for (int row = 0; row < 5; ++row) {
            float * logits = llama_get_logits_ith(ctx, row);
            for (int k = 0; k < n; ++k) { logits[k] = -INFINITY; }
            logits[20] = std::log(.5f); logits[21] = std::log(.3f); logits[22] = std::log(.2f);
            if (stop) {
                logits[20] = logits[21] = logits[22] = -INFINITY; logits[eog] = 0;
            }
        }
    };
    common_params_sampling params;
    params.seed = 7300; params.temp = 1; params.top_k = 3; params.top_p = 1; params.min_p = 0;
    params.spec_lossy = mode_biased;
    auto * s = common_sampler_init(model, params);
    std::vector<std::vector<llama_token_data>> qs(4, {{20, 0, .75f}, {21, 0, .1f}, {22, 0, .15f}});
    auto step = [&](common_sampler * sampler) {
        set_p(false);
        return common_sampler_sample_and_accept_n_pq(sampler, ctx, {0,1,2,3,4}, {20,20,20,20}, qs);
    };
    // Both verification modes use the p/q RNG, including exact rejection/residual draws.
    for (bool lossy : {false, true}) {
        auto request = params;
        request.spec_lossy = lossy;
        auto * source = common_sampler_init(model, request);
        for (int i = 0; i < 7; ++i) { step(source); }
        const auto consumed = common_sampler_get_pq_stats(source);
        assert(consumed.n_extra + consumed.n_rej + consumed.n_lossy > 0);
        auto * snapshot = common_sampler_clone(source);
        auto * restored = common_sampler_init(model, request);
        common_sampler_copy(source, restored);
        assert(common_sampler_get_pq_stats(restored).n_pos == consumed.n_pos);
        for (int i = 0; i < 64; ++i) {
            const auto expected = step(source);
            assert(step(snapshot) == expected && step(restored) == expected);
            assert(common_sampler_get_pq_stats(restored).n_pos == common_sampler_get_pq_stats(source).n_pos);
        }
        common_sampler_reset(restored);
        assert(common_sampler_get_pq_stats(restored).n_pos == 0);
        auto * fresh_request = common_sampler_init(model, request);
        for (int i = 0; i < 64; ++i) { assert(step(restored) == step(fresh_request)); }
        common_sampler_free(source); common_sampler_free(snapshot);
        common_sampler_free(restored); common_sampler_free(fresh_request);
    }
    puts("exact and mode-biased p/q clone/copy/reset request streams: PASS");
    step(s);
    auto * clone = common_sampler_clone(s);
    auto * copied = common_sampler_init(model, params);
    common_sampler_copy(s, copied);
    for (int i = 0; i < 64; ++i) {
        const auto expected = step(s);
        assert(step(clone) == expected && step(copied) == expected);
        assert(common_sampler_get_pq_stats(s).n_pos == common_sampler_get_pq_stats(copied).n_pos);
    }
    assert((common_sampler_get_pq_stats(s).n_lossy > 0) == mode_biased);
    common_sampler_reset(copied);
    auto * fresh = common_sampler_init(model, params);
    for (int i = 0; i < 32; ++i) { assert(step(copied) == step(fresh)); }
    common_sampler * slots[3], * controls[3];
    for (int i = 0; i < 3; ++i) {
        params.seed = 8100 + i;
        slots[i] = common_sampler_init(model, params);
        controls[i] = common_sampler_init(model, params);
    }
    for (int round = 0; round < 64; ++round) {
        for (int i = 0; i < 3; ++i) {
            // A slot may finish, reset, or replay while the other slots keep their state.
            if (round == 32 && i == 1) {
                common_sampler_reset(slots[i]);
                common_sampler_reset(controls[i]);
            }
            auto * saved = common_sampler_clone(slots[i]);
            const auto expected = step(controls[i]);
            assert(step(slots[i]) == expected);
            const auto rescue = common_sampler_get_first_rescue(slots[i]);
            const auto trace = common_sampler_get_top1_trace(slots[i]);
            auto * verified = common_sampler_clone(slots[i]);
            assert(common_sampler_get_first_rescue(verified) == rescue);
            assert(common_sampler_get_top1_trace(verified) == trace);
            common_sampler_copy(saved, slots[i]);
            common_sampler_free(saved);
            assert(step(slots[i]) == expected);
            assert(common_sampler_get_first_rescue(slots[i]) == rescue);
            assert(common_sampler_get_pq_stats(slots[i]).n_pos == common_sampler_get_pq_stats(controls[i]).n_pos);
            // Restore the post-verify snapshot after rollback; do not draw from the replay logits.
            common_sampler_reset(slots[i]);
            common_sampler_copy(verified, slots[i]);
            common_sampler_free(verified);
            assert(common_sampler_get_first_rescue(slots[i]) == rescue);
            assert(common_sampler_get_top1_trace(slots[i]) == trace);
            assert(step(slots[i]) == step(controls[i]));
        }
    }
    for (int i = 0; i < 3; ++i) {
        common_sampler_free(slots[i]);
        common_sampler_free(controls[i]);
    }
    puts("three independent sampler states, per-slot reset and checkpoint replay: PASS");
    // A committed stop must terminate verification, with no bonus or suffix sampler draws.
    set_p(true);
    auto before = common_sampler_get_pq_stats(s).n_pos;
    auto out = common_sampler_sample_and_accept_n_pq(s, ctx, {0,1,2}, {eog,20}, {qs[0],qs[0]});
    assert(out == llama_tokens{eog});
    assert(common_sampler_get_pq_stats(s).n_pos == before + 1);
    out = common_sampler_sample_and_accept_n(s, ctx, std::vector<int>{0,1}, llama_tokens{eog});
    assert(out == llama_tokens{eog});
    // Rejected EOS and request stop tokens must retain the exact decision and RNG state.
    auto end_p = std::vector<llama_token_data>{{20, 0, .6f}, {eog, 0, .4f}};
    auto end_q = std::vector<llama_token_data>{{20, 0, 1.0f}};
    llama_token_data_array end_arr{end_p.data(), end_p.size(), 1, false};
    int endings = 0;
    for (int i = 0; i < 100; ++i) {
        std::mt19937 exact_rng(i), beat_rng(i);
        common_sampler_pq_stats es, bs;
        auto exact = common_sampler_verify_pq(end_arr, end_q, 20, eog, exact_rng, false, es, vocab);
        auto beat = common_sampler_verify_pq(end_arr, end_q, 20, eog, beat_rng, true, bs, vocab);
        assert(exact.id == beat.id && exact_rng == beat_rng && !beat.rescued);
        endings += beat.id == eog;
    }
    assert(endings > 0);
    // The server stop predicate includes the preceding output, including the accepted draft prefix.
    end_p[1].id = 21;
    for (int i = 0; i < 100; ++i) {
        std::mt19937 rng(i);
        common_sampler_pq_stats stats;
        auto res = common_sampler_verify_pq(end_arr, end_q, 20, 21, rng, true, stats, vocab,
                [](llama_token id) { return id == 21; });
        assert(!res.rescued);
    }
    // A draft EOS cannot rescue a rejected normal replacement either.
    end_p[0].id = eog; end_p[1].id = 20; end_q[0].id = eog;
    for (int i = 0; i < 100; ++i) {
        std::mt19937 rng(i);
        common_sampler_pq_stats stats;
        auto res = common_sampler_verify_pq(end_arr, end_q, eog, 20, rng, true, stats, vocab);
        assert(!res.rescued);
    }
    for (int row = 0; row < 3; ++row) {
        float * logits = llama_get_logits_ith(ctx, row);
        for (int k = 0; k < n; ++k) { logits[k] = -INFINITY; }
        logits[20] = 0;
    }
    out = common_sampler_sample_and_accept_n_pq(s, ctx, {0,1,2}, {20,20}, {{{20,0,1}},{{20,0,1}}},
            false, false, 0, 0, [](llama_token id, const llama_tokens & prefix) { return id == 20 && prefix.empty(); });
    assert(out == llama_tokens{20});
    out = common_sampler_sample_and_accept_n_pq(s, ctx, {0,1,2}, {20,20}, {{{20,0,1}},{{20,0,1}}},
            false, false, 0, 0, [](llama_token id, const llama_tokens & prefix) { return id == 20 && prefix.size() == 1; });
    assert(out == (llama_tokens{20,20}));
    // Unsupported p/q chains and empty-q verification must obey the same stop prefix.
    for (const bool fallback : {false, true}) {
        auto stop_params = params;
        stop_params.mirostat = fallback ? 2 : 0;
        for (const bool pq : {false, true}) {
            for (size_t prefix_size = 0; prefix_size < 2; ++prefix_size) {
                auto * stopped = common_sampler_init(model, stop_params);
                auto * control = common_sampler_init(model, stop_params);
                assert(common_sampler_pq_supported(stopped) != fallback);
                auto stop = [prefix_size](llama_token id, const llama_tokens & prefix) {
                    return id == 20 && prefix.size() == prefix_size;
                };
                out = pq
                    ? common_sampler_sample_and_accept_n_pq(stopped, ctx, {0,1,2}, {20,20}, {{{20,0,1}},{{20,0,1}}}, false, false, 0, 0, stop)
                    : common_sampler_sample_and_accept_n(stopped, ctx, llama_tokens{20,20}, false, stop);
                assert(out == llama_tokens(prefix_size + 1, 20));
                for (size_t j = 0; j <= prefix_size; ++j) {
                    const auto id = common_sampler_sample(control, ctx, j);
                    assert(id == 20);
                    common_sampler_accept(control, id, true);
                }
                if (fallback || !pq) {
                    // Compare later random draws, not just the forced stop tokens.
                    set_p(false);
                    for (int j = 0; j < 8; ++j) {
                        const auto id = common_sampler_sample(control, ctx, 0);
                        assert(common_sampler_sample(stopped, ctx, 0) == id);
                        common_sampler_accept(control, id, true);
                        common_sampler_accept(stopped, id, true);
                    }
                }
                common_sampler_free(stopped);
                common_sampler_free(control);
                for (int row = 0; row < 3; ++row) {
                    float * logits = llama_get_logits_ith(ctx, row);
                    for (int k = 0; k < n; ++k) { logits[k] = -INFINITY; }
                    logits[20] = 0;
                }
            }
        }
    }
    puts("ordinary and Mirostat fallback stop prefixes without extra sampler draws: PASS");
    // XTC can leave cur_p pointing inside cur. Snapshots must own that same shifted view.
    params.xtc_probability = 1.0f; params.xtc_threshold = .1f;
    auto * shifted = common_sampler_init(model, params);
    set_p(false);
    common_sampler_sample(shifted, ctx, 0);
    auto * view = common_sampler_get_candidates(shifted, false);
    assert(view->size == 1 && view->data[0].id == 22);
    auto * shifted_clone = common_sampler_clone(shifted);
    auto * shifted_copy = common_sampler_init(model, params);
    common_sampler_copy(shifted, shifted_copy);
    assert(common_sampler_get_candidates(shifted_clone, false)->data[0].id == 22);
    assert(common_sampler_get_candidates(shifted_copy, false)->data[0].id == 22);
    view->data[0].id = 999;
    common_sampler_free(shifted);
    assert(common_sampler_get_candidates(shifted_clone, false)->data[0].id == 22);
    assert(common_sampler_get_candidates(shifted_copy, false)->data[0].id == 22);
    common_sampler_free(shifted_clone); common_sampler_free(shifted_copy);
    puts("real sampler clone/copy/reset, repeated rescues, EOG without bonus: PASS");
    common_sampler_free(s); common_sampler_free(clone); common_sampler_free(copied); common_sampler_free(fresh);
    llama_batch_free(batch); llama_free(ctx); llama_model_free(model);
}

static void test_mb_weighted() {
    // 1. p_d == 0 with total == 0 (e.g. unpopulated .p from a greedy chain) never rescues
    {
        std::vector<llama_token_data> p = {{0, 0.0f, 0.0f}, {1, 0.0f, 0.0f}};
        std::vector<llama_token_data> q = {{0, 0.0f, 1.0f}};
        llama_token_data_array arr{p.data(), p.size(), 1, false};
        std::mt19937 rng(42);
        common_sampler_pq_stats stats;
        auto res = common_sampler_verify_pq(arr, q, 0, 1, rng, true, stats);
        assert(!res.rescued && !res.accepted && res.id == 1);
    }

    // 2. weighted rule: closed-form law vs 400K verifier draws (q(y) == 0 support and a stop token)
    {
        auto p = probs({0.50f, 0.25f, 0.15f, 0.10f});
        // tokens 2 and 3 have q == 0 (truncated draft): the classic rule wipes them to 0
        std::vector<llama_token_data> q = {{0, 0.0f, 0.85f}, {1, 0.0f, 0.15f}};
        llama_token_data_array arr{p.data(), p.size(), 0, false};

        auto hard_law = common_sampler_pq_mode_distribution(arr, q);
        assert(hard_law[2] < 1e-9 && hard_law[3] < 1e-9);

        for (double kappa : {0.0, 2.0, 4.0}) {
            for (double alpha : {1.0, 0.5}) {
                if (kappa <= 1.0 && alpha == 1.0) { continue; } // classic rule, covered above
                common_sampler_mb_params mb;
                mb.kappa = kappa;
                mb.alpha = alpha;
                const auto stop = [](llama_token id) { return id == 3; };
                auto law = common_sampler_pq_mode_distribution(arr, q, stop, mb);

                double sum = 0.0;
                for (size_t k = 0; k < p.size(); ++k) {
                    sum += law[k];
                    // pointwise likelihood-ratio bound: p(x) / kappa <= law(x) <= kappa * p(x)
                    if (kappa > 1.0) {
                        assert(law[k] >= p[k].p / kappa - 1e-9);
                        assert(law[k] <= p[k].p * kappa + 1e-9);
                    }
                }
                assert(std::abs(sum - 1.0) < 1e-6);
                // token 3 is a stop token, so its probability is untouched
                assert(std::abs(law[3] - p[3].p) < 1e-9);
                // token 2 has q(2) == 0, yet the capped rule keeps at least p(2) / kappa
                if (kappa > 1.0) {
                    assert(law[2] >= p[2].p / kappa - 1e-9 && law[2] > 0.0);
                }

                std::mt19937 draws(9001), rng(1337);
                std::discrete_distribution<int> pd({0.50, 0.25, 0.15, 0.10});
                std::discrete_distribution<int> qd({0.85, 0.15});
                int counts[4] = {};
                common_sampler_pq_stats stats;
                constexpr int N = 400000;
                for (int i = 0; i < N; ++i) {
                    const int d = qd(draws), x = pd(draws);
                    auto res = common_sampler_verify_pq(arr, q, d, x, rng, true, stats, nullptr, stop, mb);
                    counts[res.id]++;
                }
                for (size_t k = 0; k < p.size(); ++k) {
                    assert(std::abs((double) counts[k] / N - law[k]) < 0.004);
                }
                assert(stats.n_mb_weighted == (size_t) N);
            }
        }
    }

    // 2b. same law vs draws check on the cached-q verifier (p.size > 4), with the stack (V = 24) and heap (V = 80) q buffers
    for (int V : {24, 80}) {
        std::mt19937 gen(777 + V);
        std::uniform_real_distribution<float> U(0.0f, 1.0f);
        std::vector<llama_token_data> p(V), q;
        std::vector<double> pw(V), qw;
        double ps = 0.0, qs = 0.0;
        for (int k = 0; k < V; ++k) {
            const float m = std::exp(-1.1f * std::log((float) (k + 1)) + U(gen));
            p[k] = {k, 0.0f, m};
            ps += m;
            if (k < 6 || U(gen) < 0.35f) {   // 8-32 q entries, the rest are q == 0
                const float mq = std::exp(-1.1f * std::log((float) (k + 1)) + 1.5f * U(gen));
                q.push_back({k, 0.0f, mq});
                qs += mq;
            }
        }
        for (int k = 0; k < V; ++k) { p[k].p = (float) (p[k].p / ps); pw[k] = p[k].p; }
        for (auto & c : q) { c.p = (float) (c.p / qs); qw.push_back(c.p); }
        llama_token_data_array arr{p.data(), p.size(), 0, false};
        common_sampler_mb_params mb;
        mb.kappa = 3.0;
        mb.alpha = 0.7;
        const auto stop = [](llama_token id) { return id == 5; };
        const auto law = common_sampler_pq_mode_distribution(arr, q, stop, mb);
        std::mt19937 draws(4242), rng(31337);
        std::discrete_distribution<int> pd(pw.begin(), pw.end()), qd(qw.begin(), qw.end());
        std::vector<int> counts(V, 0);
        common_sampler_pq_stats stats;
        constexpr int N = 400000;
        for (int i = 0; i < N; ++i) {
            const int d = q[qd(draws)].id, x = pd(draws);
            auto res = common_sampler_verify_pq(arr, q, d, x, rng, true, stats, nullptr, stop, mb);
            counts[res.id]++;
        }
        for (int k = 0; k < V; ++k) {
            assert(std::abs((double) counts[k] / N - law[k]) < 0.004);
            assert(law[k] >= p[k].p / mb.kappa - 1e-7 && law[k] <= p[k].p * mb.kappa + 1e-7);
        }
        assert(stats.n_mb_weighted == (size_t) N);
    }

    // 3. ratio bound, no support wipeout and KL <= classic over 500 random (p, q) pairs
    {
        std::mt19937 rng(20261122);
        std::uniform_real_distribution<float> U(0.0f, 1.0f);
        for (int t = 0; t < 500; ++t) {
            const int V = 20;
            std::vector<llama_token_data> p(V), q;
            double ps = 0.0, qs = 0.0;
            for (int k = 0; k < V; ++k) {
                const float mp = std::exp(-1.2f * std::log((float)(k + 1)) + U(rng));
                p[k] = {k, 0.0f, mp};
                ps += mp;
                if (k < 8 || U(rng) < 0.3f) {
                    const float mq = std::exp(-1.2f * std::log((float)(k + 1)) + 1.5f * U(rng));
                    q.push_back({k, 0.0f, mq});
                    qs += mq;
                }
            }
            for (auto & c : p) c.p = (float)(c.p / ps);
            for (auto & c : q) c.p = (float)(c.p / qs);
            llama_token_data_array arr{p.data(), p.size(), 0, false};

            common_sampler_mb_params mb;
            mb.kappa = 3.0;
            mb.alpha = 1.0;
            auto law_kkt  = common_sampler_pq_mode_distribution(arr, q, {}, mb);
            auto law_hard = common_sampler_pq_mode_distribution(arr, q);
            double kl_kkt = 0.0, kl_hard = 0.0;
            for (int k = 0; k < V; ++k) {
                const double pk = p[k].p;
                assert(law_kkt[k] >= pk / mb.kappa - 1e-6);
                assert(law_kkt[k] <= pk * mb.kappa + 1e-6);
                assert(law_kkt[k] > 0.0); // no support wipeout
                kl_kkt += law_kkt[k] * std::log(law_kkt[k] / pk);
                if (law_hard[k] > 0.0) {
                    kl_hard += law_hard[k] * std::log(law_hard[k] / pk);
                }
            }
            assert(kl_kkt <= kl_hard + 1e-9);
        }
    }

    // 4. classic law (no mb params) on a large support with ties and stops matches the naive O(V^2) reference
    {
        std::mt19937 rng(5555);
        const int V = 128;
        std::vector<llama_token_data> p(V), q;
        double ps = 0.0, qs = 0.0;
        for (int k = 0; k < V; ++k) {
            // ties every 4 entries
            const float mp = (float)(1 + (k / 4) % 10);
            p[k] = {k * 3 + 1, 0.0f, mp};
            ps += mp;
            if (k % 2 == 0) {
                const float mq = (float)(1 + rng() % 20);
                q.push_back({k * 3 + 1, 0.0f, mq});
                qs += mq;
            }
        }
        for (auto & c : p) c.p = (float)(c.p / ps);
        for (auto & c : q) c.p = (float)(c.p / qs);
        std::shuffle(p.begin(), p.end(), rng);
        std::shuffle(q.begin(), q.end(), rng);
        llama_token_data_array arr{p.data(), p.size(), 0, false};
        const auto stop = [](llama_token id) { return id % 13 == 0; };

        auto fast_law = common_sampler_pq_mode_distribution(arr, q, stop);
        // naive O(V^2) reference
        std::vector<double> ref_law(V), res(V), ex(V);
        double tot = 0.0;
        for (int k = 0; k < V; ++k) {
            double qk = 0.0;
            for (const auto & c : q) if (c.id == p[k].id) { qk = c.p; break; }
            ref_law[k] = p[k].p;
            res[k] = std::max(0.0, ref_law[k] - qk);
            ex[k]  = std::max(0.0, qk - ref_law[k]);
            tot += res[k];
        }
        for (int d = 0; d < V; ++d) {
            if (ex[d] <= 0.0 || p[d].p <= 0.0 || stop(p[d].id)) continue;
            for (int y = 0; y < V; ++y) {
                if (res[y] <= 0.0 || p[d].p < p[y].p || stop(p[y].id)) continue;
                const double mv = ex[d] * res[y] / tot;
                ref_law[d] += mv;
                ref_law[y] -= mv;
            }
        }
        for (int k = 0; k < V; ++k) {
            assert(std::abs(fast_law[k] - ref_law[k]) < 1e-12);
        }
    }

    // 5. position-weighted kappa: strictly decreasing in pos, geometric mean == kappa
    {
        common_sampler_mb_params mb;
        mb.kappa = 4.0;
        mb.pos_weight = true;
        const size_t K = 6;
        double log_sum = 0.0, prev = 1e9;
        for (size_t pos = 0; pos < K; ++pos) {
            const double kj = common_sampler_mb_effective_kappa(mb, pos, K);
            assert(kj > 1.0 && kj < prev);
            prev = kj;
            log_sum += std::log(kj);
        }
        assert(std::abs(std::exp(log_sum / K) - mb.kappa) < 1e-12);
    }

    // 6. CLI parsing; strict bounded-KL kappa=3.0 is default, --spec-mb-kappa 0 selects classic unbounded,
    //    and --no-spec-mb-mtp disables mode-biased acceptance entirely
    {
        std::vector<std::string> args = {
            "test-spec-beat", "--spec-mb-kappa", "4.0", "--spec-mb-alpha", "0.75",
            "--spec-mb-pos-weight", "--spec-mb-no-consec"
        };
        std::vector<char *> argv;
        for (auto & a : args) argv.push_back(&a[0]);
        common_params params;
        assert(common_params_parse(argv.size(), argv.data(), params, LLAMA_EXAMPLE_SERVER));
        assert(std::abs(params.sampling.spec_mb_kappa - 4.0f) < 1e-6f);
        assert(std::abs(params.sampling.spec_mb_alpha - 0.75f) < 1e-6f);
        assert(params.sampling.spec_mb_pos_weight);
        assert(params.sampling.spec_mb_no_consec);

        common_params defaults;
        assert(std::abs(defaults.sampling.spec_mb_kappa - 3.0f) < 1e-6f && defaults.sampling.spec_mb_alpha == 1.0f);
        assert(!defaults.sampling.spec_mb_pos_weight && !defaults.sampling.spec_mb_no_consec);
        assert(!common_sampler_mb_params{}.weighted());

        // Explicit --spec-mb-kappa 0 and <= 1 boundary restore the classic unbounded rule
        for (const std::string & kval : { std::string("0"), std::string("1") }) {
            std::vector<std::string> args_classic = { "test-spec-beat", "--spec-mb-mtp", "--spec-mb-kappa", kval };
            std::vector<char *> argv_classic;
            for (auto & a : args_classic) argv_classic.push_back(&a[0]);
            common_params classic;
            assert(common_params_parse(argv_classic.size(), argv_classic.data(), classic, LLAMA_EXAMPLE_SERVER));
            assert(classic.sampling.spec_lossy && classic.sampling.spec_mb_kappa <= 1.0f && classic.sampling.spec_mb_alpha == 1.0f);
            common_sampler_mb_params mb_classic;
            mb_classic.kappa = classic.sampling.spec_mb_kappa;
            mb_classic.alpha = classic.sampling.spec_mb_alpha;
            assert(!mb_classic.weighted());
        }

        // LLAMA_ARG_SPEC_MB_KAPPA=0 env override restores classic unbounded rule cleanly
#ifdef _WIN32
        _putenv_s("LLAMA_ARG_SPEC_MB_KAPPA", "0");
#else
        setenv("LLAMA_ARG_SPEC_MB_KAPPA", "0", 1);
#endif
        {
            std::vector<std::string> args_env = { "test-spec-beat", "--spec-mb-mtp" };
            std::vector<char *> argv_env;
            for (auto & a : args_env) argv_env.push_back(&a[0]);
            common_params env_p;
            assert(common_params_parse(argv_env.size(), argv_env.data(), env_p, LLAMA_EXAMPLE_SERVER));
            assert(env_p.sampling.spec_lossy && env_p.sampling.spec_mb_kappa == 0.0f);
        }
#ifdef _WIN32
        _putenv_s("LLAMA_ARG_SPEC_MB_KAPPA", "");
#else
        unsetenv("LLAMA_ARG_SPEC_MB_KAPPA");
#endif

        // Explicit --no-spec-mb-mtp keeps 100% exact sampling
        std::vector<std::string> args_exact = { "test-spec-beat", "--spec-type", "draft-mtp-adaptive", "--no-spec-mb-mtp" };
        std::vector<char *> argv_exact;
        for (auto & a : args_exact) argv_exact.push_back(&a[0]);
        common_params exact;
        assert(common_params_parse(argv_exact.size(), argv_exact.data(), exact, LLAMA_EXAMPLE_SERVER));
        assert(!exact.sampling.spec_lossy && exact.sampling.spec_lossy_explicit);
    }

    puts("mb weighted rule: law vs draws, ratio bound, classic law identity, pos-weight, CLI: PASS");
}

static void bench() {
    for (int support : {3, 20, 40, 65}) {
        std::vector<llama_token_data> p;
        double norm = 0.0;
        for (int i = 0; i < support; ++i) { norm += 1.0 / (i + 1); }
        std::vector<llama_token_data> q;
        for (int i = 0; i < support; ++i) {
            const float mass = (float) (1.0 / (i + 1) / norm);
            p.push_back({i, 0.0f, mass});
            q.push_back({i, 0.0f, mass});
        }
        q[0].p += p[1].p / 2; q[1].p /= 2;
        llama_token_data_array arr{p.data(), p.size(), 1, false};
        for (bool beat : {false, true}) {
            for (int repeat = 0; repeat < 4; ++repeat) {
                double us[2] = {};
                for (int k = 0; k < 2; ++k) {
                    const int arm = k ^ (repeat & 1);
                    std::mt19937 rng(7300); common_sampler_pq_stats stats;
                    const auto start = std::chrono::steady_clock::now();
                    for (int i = 0; i < 100000; ++i) {
                        if (arm) { common_sampler_verify_pq(arr, q, 0, 1, rng, beat, stats); }
                        else { verify_pq_reference(arr, q, 0, 1, rng, beat, stats, nullptr, {}); }
                    }
                    const auto end = std::chrono::steady_clock::now();
                    us[arm] = std::chrono::duration<double, std::micro>(end - start).count() / 100000 * 4;
                    assert(stats.n_pos == 100000);
                }
                printf("BENCH support=%d beat=%d repeat=%d reference_us_per_4pos=%.6f cached_us_per_4pos=%.6f\n",
                       support, (int) beat, repeat, us[0], us[1]);
            }
        }
    }
}

static void test_qwen4_dflash2_default() {
#ifndef _WIN32
    char dir_t[] = "/tmp/test-qwen4-df2-XXXXXX";
    assert(mkdtemp(dir_t));
    const std::string dir   = dir_t;
    const std::string model = dir + "/Qwen4-35B-A3B-24gb_1m_fs.gguf";
    const std::string df2_q5 = dir + "/Qwen4-35B-A3B-Dflash2-Q5_K_M.gguf";
    const std::string df2_glob = dir + "/Qwen4-35B-A3B-Dflash2-IQ4_XS.gguf";

    auto write_qwen4 = [&](const std::string & path, uint32_t n_expert = 256) {
        auto * metadata = gguf_init_empty();
        gguf_set_val_str(metadata, "general.architecture", "qwen4exp");
        gguf_set_val_u32(metadata, "qwen4exp.embedding_length", 2048);
        gguf_set_val_u32(metadata, "qwen4exp.block_count", 41);
        gguf_set_val_u32(metadata, "qwen4exp.nextn_predict_layers", 1);
        if (n_expert > 0) {
            gguf_set_val_u32(metadata, "qwen4exp.expert_count", n_expert);
        }
        ggml_init_params gp = {ggml_tensor_overhead(), nullptr, true};
        auto * ctx = ggml_init(gp);
        assert(ctx);
        auto * tensor = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);
        ggml_set_name(tensor, "blk.40.nextn.eh_proj.weight");
        gguf_add_tensor(metadata, tensor);
        assert(gguf_write_to_file(metadata, path.c_str(), true));
        gguf_free(metadata);
        ggml_free(ctx);
    };
    auto write_df2 = [&](const std::string & path, uint32_t topk, bool with_layers = true, uint32_t last_layer = 36) {
        auto * metadata = gguf_init_empty();
        gguf_set_val_str(metadata, "general.architecture", "dflash");
        gguf_set_val_u32(metadata, "dflash.block_size", 8);
        gguf_set_val_u32(metadata, "dflash.embedding_length", 2048);
        if (with_layers) {
            const uint32_t layers[] = {20, 24, 28, 32, last_layer};
            gguf_set_arr_data(metadata, "dflash.target_layers", GGUF_TYPE_UINT32, layers, 5);
        }
        if (topk > 0) {
            gguf_set_val_u32(metadata, "dflash.selector_top_k", topk);
        }
        assert(gguf_write_to_file(metadata, path.c_str(), true));
        gguf_free(metadata);
    };
    auto parse = [&](std::vector<std::string> options, common_params & params) {
        std::vector<std::string> args = {"test-spec-beat", "-m", model};
        args.insert(args.end(), options.begin(), options.end());
        std::vector<char *> argv;
        for (auto & arg : args) { argv.push_back(&arg[0]); }
        assert(common_params_parse(argv.size(), argv.data(), params, LLAMA_EXAMPLE_SERVER));
    };

    write_qwen4(model);

    // 1. Companion absent -> clean MTP fallback
    assert(common_speculative_find_qwen4_dflash2_companion(model).empty());
    {
        common_params p;
        parse({"-sm", "none"}, p);
        assert(!common_speculative_apply_qwen4_dflash2_default(p, 1, 24576, 1));
        assert(!p.speculative.auto_qwen4_dflash2);
        assert(common_speculative_apply_model_default(p));
        assert(p.speculative.types.back() == COMMON_SPECULATIVE_TYPE_DRAFT_MTP_ADAPTIVE);
        assert(!p.speculative.has_dft());
    }
    {   // 1b. MTPUB: no companion, 1 slot, slot context <= LLAMA_QWEN4_MTP_CTX_MAX, 24 GB class -> ub cap off (ub 4096)
        unsetenv("LLAMA_UB_SMALL_CARD_CAP"); unsetenv("LLAMA_QWEN4_MTP_CTX_MAX");
        common_params a; parse({"-c", "65536"}, a);
        assert(!common_speculative_apply_qwen4_dflash2_default(a, 1, 24576, 1));
        assert(getenv("LLAMA_UB_SMALL_CARD_CAP") && strcmp(getenv("LLAMA_UB_SMALL_CARD_CAP"), "0") == 0);
        unsetenv("LLAMA_UB_SMALL_CARD_CAP");
        common_params b; parse({"-c", "200000"}, b);                       // above the limit
        assert(!common_speculative_apply_qwen4_dflash2_default(b, 1, 24576, 1) && !getenv("LLAMA_UB_SMALL_CARD_CAP"));
        common_params c; parse({"-c", "65536"}, c);                        // no MTP head
        assert(!common_speculative_apply_qwen4_dflash2_default(c, 0, 24576, 1) && !getenv("LLAMA_UB_SMALL_CARD_CAP"));
        common_params d; parse({"-c", "65536"}, d);                        // 48 GB card: not gated
        assert(!common_speculative_apply_qwen4_dflash2_default(d, 1, 49152, 1) && !getenv("LLAMA_UB_SMALL_CARD_CAP"));
        setenv("LLAMA_QWEN4_MTP_CTX_MAX", "0", 1);                       // kill switch
        common_params k; parse({"-c", "65536"}, k);
        assert(!common_speculative_apply_qwen4_dflash2_default(k, 1, 24576, 1) && !getenv("LLAMA_UB_SMALL_CARD_CAP"));
        unsetenv("LLAMA_QWEN4_MTP_CTX_MAX");
        setenv("LLAMA_UB_SMALL_CARD_CAP", "1", 1);                       // a user value wins
        common_params u; parse({"-c", "65536"}, u);
        assert(!common_speculative_apply_qwen4_dflash2_default(u, 1, 24576, 1));
        assert(strcmp(getenv("LLAMA_UB_SMALL_CARD_CAP"), "1") == 0);
        unsetenv("LLAMA_UB_SMALL_CARD_CAP");
    }

    // 2. Invalid companion (selector_top_k == 0 or missing/out-of-range target_layers) rejected; final-state (block_count) allowed
    write_df2(df2_q5, 0);
    assert(common_speculative_find_qwen4_dflash2_companion(model).empty());
    assert(unlink(df2_q5.c_str()) == 0);
    write_df2(df2_q5, 16, false);
    assert(common_speculative_find_qwen4_dflash2_companion(model).empty());
    assert(unlink(df2_q5.c_str()) == 0);
    write_df2(df2_q5, 16, true, 42);
    assert(common_speculative_find_qwen4_dflash2_companion(model).empty());
    assert(unlink(df2_q5.c_str()) == 0);
    write_df2(df2_q5, 16, true, 41);
    assert(common_speculative_find_qwen4_dflash2_companion(model) == df2_q5);
    assert(unlink(df2_q5.c_str()) == 0);

    // 3. Glob companion discovery (Dflash2-IQ4_XS.gguf when Q5_K_M absent), then Q5_K_M takes priority
    write_df2(df2_glob, 16);
    assert(common_speculative_find_qwen4_dflash2_companion(model) == df2_glob);
    write_df2(df2_q5, 16);
    assert(common_speculative_find_qwen4_dflash2_companion(model) == df2_q5);

    // 3b. Future dense Qwen4 target (no expert_count) rejects Qwen4-35B-A3B DFlash2 companion
    {
        const std::string dense_dir = dir + "/dense";
        assert(mkdir(dense_dir.c_str(), 0755) == 0);
        const std::string dense_m = dense_dir + "/Qwen4-Dense.gguf";
        const std::string dense_df = dense_dir + "/Qwen4-35B-A3B-Dflash2-Q5_K_M.gguf";
        write_qwen4(dense_m, 0);
        write_df2(dense_df, 16, true);
        assert(common_speculative_find_qwen4_dflash2_companion(dense_m).empty());
        assert(unlink(dense_df.c_str()) == 0);
        assert(unlink(dense_m.c_str()) == 0);
        assert(rmdir(dense_dir.c_str()) == 0);
    }

    // 4. 24 GB card (-np 1): auto-enables DFlash2 + q4df49k + copy-json + copy-first 7 + probabilistic
    {
        common_params p;
        parse({"-sm", "none"}, p);
        assert(common_speculative_apply_qwen4_dflash2_default(p, 1, 24576, 1));
        assert(p.speculative.auto_qwen4_dflash2);
        assert(p.speculative.draft.mparams.path == df2_q5);
        assert(p.speculative.types.back() == COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH);
        assert(p.speculative.draft.n_max == 7);
        assert(p.speculative.draft.probabilistic);
        assert(p.speculative.draft.vocab_map == "auto:q4df49k");
        assert(p.speculative.copy_json);
        assert(p.speculative.copy_first == 7);
        // Repeated call is a no-op
        assert(common_speculative_apply_model_default(p));
        assert(p.speculative.draft.mparams.path == df2_q5);

        // Simulated VRAM fit fallback -> restores built-in MTP predictor cleanly
        p.n_outputs_max = 8;
        assert(common_speculative_fallback_qwen4_mtp(p));
        assert(!p.speculative.auto_qwen4_dflash2);
        assert(!p.speculative.draft.dflash2_tune);
        assert(!p.speculative.has_dft());
        assert(p.speculative.types.back() == COMMON_SPECULATIVE_TYPE_DRAFT_MTP_ADAPTIVE);
        assert(!p.speculative.draft.probabilistic);
        assert(p.speculative.draft.vocab_map == "auto");
        assert(!p.speculative.copy_json);
        assert(p.speculative.copy_first == 0);
    }

    // 4b. Multi-GPU split keeps built-in MTP by default (MCARD083 flag-off); LLAMA_QWEN4_DFLASH2_MULTIGPU=1 auto-enables
    //     DFlash 2 onto a secondary card; smaller GPUs or -np > 1 skip cleanly either way
    {
        common_params p;
        parse({}, p);
        assert(!common_speculative_apply_qwen4_dflash2_default(p, 1, 24576, 2));
        assert(!p.speculative.auto_qwen4_dflash2);
    }
    setenv("LLAMA_QWEN4_DFLASH2_MULTIGPU", "1", 1);
    {
        common_params p;
        parse({}, p);
        assert(common_speculative_apply_qwen4_dflash2_default(p, 1, 24576, 2));
        assert(p.speculative.auto_qwen4_dflash2);
    }
    {
        common_params p;
        parse({"-np", "2"}, p);
        assert(!common_speculative_apply_qwen4_dflash2_default(p, 1, 24576, 2));
        assert(!p.speculative.auto_qwen4_dflash2);
    }
    unsetenv("LLAMA_QWEN4_DFLASH2_MULTIGPU");

    // 5. Small cards (8/10/12 GB) + CPU-only (0 MiB) + CPU offload (-ngl 0 / --cpu-moe) -> skip DFlash2
    for (size_t mib : {size_t(0), size_t(8192), size_t(10240), size_t(12288)}) {
        common_params p;
        parse({}, p);
        assert(!common_speculative_apply_qwen4_dflash2_default(p, 1, mib, 1));
        assert(!p.speculative.auto_qwen4_dflash2);
    }
    for (const auto & opts : {std::vector<std::string>{"-ngl", "0"}, std::vector<std::string>{"--cpu-moe"}}) {
        common_params p;
        parse(opts, p);
        assert(!common_speculative_apply_qwen4_dflash2_default(p, 1, 24576, 1));
        assert(!p.speculative.auto_qwen4_dflash2);
    }

    // 5b. MTPSHORT (LLAMA_QWEN4_MTP_CTX_MAX): short slot context keeps built-in MTP; default 163840, 0 = off; n_ctx 0 keeps DFlash 2
    {
        unsetenv("LLAMA_UB_SMALL_CARD_CAP");
        common_params p;
        parse({"-c", "65536"}, p);
        assert(!common_speculative_apply_qwen4_dflash2_default(p, 1, 24576, 1)); // unset = default 163840 -> MTP
        assert(!p.speculative.auto_qwen4_dflash2);
        assert(!p.sampling.spec_lossy_explicit);                         // sampling mode not pinned (Jake 12-10)
        p.speculative.types = { COMMON_SPECULATIVE_TYPE_DRAFT_MTP_ADAPTIVE }; // the server's built-in MTP pick
        common_speculative_apply_mtp_sampling_default(p);
        assert(p.sampling.spec_lossy);                                   // MTP family default: strict mode-biased
        assert(getenv("LLAMA_UB_SMALL_CARD_CAP") && strcmp(getenv("LLAMA_UB_SMALL_CARD_CAP"), "0") == 0);
        unsetenv("LLAMA_UB_SMALL_CARD_CAP");
        {   // boundary of the default and the 24 GB-class scope
            common_params b1; parse({"-c", "163840"}, b1);
            assert(!common_speculative_apply_qwen4_dflash2_default(b1, 1, 24576, 1));
            unsetenv("LLAMA_UB_SMALL_CARD_CAP");
            common_params b2; parse({"-c", "163841"}, b2);
            assert(common_speculative_apply_qwen4_dflash2_default(b2, 1, 24576, 1));
            common_params b3; parse({"-c", "65536"}, b3);
            assert(common_speculative_apply_qwen4_dflash2_default(b3, 1, 49152, 1)); // 48 GB card: not gated, DFlash 2
            common_params b5; parse({"-c", "65536"}, b5); b5.replicas = 1;
            assert(common_speculative_apply_qwen4_dflash2_default(b5, 1, 24576, 1)); // replica (replicas == 1): DFlash 2
            common_params b4; parse({"-c", "65536", "--spec-mb-mtp"}, b4);
            assert(!common_speculative_apply_qwen4_dflash2_default(b4, 1, 24576, 1) && b4.sampling.spec_lossy); // user mb kept
            common_params b6; parse({"-c", "65536", "--no-spec-mb-mtp"}, b6);
            assert(!common_speculative_apply_qwen4_dflash2_default(b6, 1, 24576, 1));
            b6.speculative.types = { COMMON_SPECULATIVE_TYPE_DRAFT_MTP_ADAPTIVE };
            common_speculative_apply_mtp_sampling_default(b6);
            assert(!b6.sampling.spec_lossy && b6.sampling.spec_lossy_explicit); // user exact kept
            unsetenv("LLAMA_UB_SMALL_CARD_CAP");
        }
        setenv("LLAMA_QWEN4_MTP_CTX_MAX", "98304", 1);
        common_params q;
        parse({"-c", "65536"}, q);
        assert(!common_speculative_apply_qwen4_dflash2_default(q, 1, 24576, 1));
        assert(!q.speculative.auto_qwen4_dflash2);
        assert(getenv("LLAMA_UB_SMALL_CARD_CAP") && strcmp(getenv("LLAMA_UB_SMALL_CARD_CAP"), "0") == 0);
        unsetenv("LLAMA_UB_SMALL_CARD_CAP");
        common_params r;
        parse({"-c", "131072"}, r);
        assert(common_speculative_apply_qwen4_dflash2_default(r, 1, 24576, 1)); // above the limit
        common_params z;
        parse({}, z);
        assert(common_speculative_apply_qwen4_dflash2_default(z, 1, 24576, 1)); // n_ctx 0 = model max
        setenv("LLAMA_QWEN4_MTP_CTX_MAX", "64k", 1);
        common_params v;
        parse({"-c", "65536"}, v);
        assert(common_speculative_apply_qwen4_dflash2_default(v, 1, 24576, 1)); // invalid = off
        setenv("LLAMA_QWEN4_MTP_CTX_MAX", "0", 1);
        common_params k;
        parse({"-c", "65536"}, k);
        assert(common_speculative_apply_qwen4_dflash2_default(k, 1, 24576, 1)); // 0 = off
        unsetenv("LLAMA_QWEN4_MTP_CTX_MAX");
        unsetenv("LLAMA_UB_SMALL_CARD_CAP");
    }

    // 5c. DF2UBCTX (LLAMA_QWEN4_DF2_UB_CTX_MAX): DFlash 2 stays, ub cap lifted, drafter ubatch 2048 unless given; off by default
    // (MTPSHORT off here: by default it keeps MTP at -c 131072 (limit 163840), so DFlash 2 would not load)
    {
        setenv("LLAMA_QWEN4_MTP_CTX_MAX", "0", 1);
        unsetenv("LLAMA_UB_SMALL_CARD_CAP");
        common_params p;
        parse({"-c", "131072"}, p);
        assert(common_speculative_apply_qwen4_dflash2_default(p, 1, 24576, 1));
        assert(p.speculative.draft.n_ubatch == -1 && getenv("LLAMA_UB_SMALL_CARD_CAP") == nullptr); // unset = off
        setenv("LLAMA_QWEN4_DF2_UB_CTX_MAX", "131072", 1);
        common_params q;
        parse({"-c", "131072"}, q);
        assert(common_speculative_apply_qwen4_dflash2_default(q, 1, 24576, 1));
        assert(q.speculative.auto_qwen4_dflash2 && q.speculative.draft.n_ubatch == 2048);
        assert(getenv("LLAMA_UB_SMALL_CARD_CAP") && strcmp(getenv("LLAMA_UB_SMALL_CARD_CAP"), "0") == 0);
        unsetenv("LLAMA_UB_SMALL_CARD_CAP");
        common_params u;
        parse({"-c", "131072", "-ubd", "1024"}, u);
        assert(common_speculative_apply_qwen4_dflash2_default(u, 1, 24576, 1) && u.speculative.draft.n_ubatch == 1024);
        unsetenv("LLAMA_UB_SMALL_CARD_CAP");
        common_params r;
        parse({"-c", "212992"}, r);
        assert(common_speculative_apply_qwen4_dflash2_default(r, 1, 24576, 1) && r.speculative.draft.n_ubatch == -1);
        assert(getenv("LLAMA_UB_SMALL_CARD_CAP") == nullptr);
        unsetenv("LLAMA_QWEN4_DF2_UB_CTX_MAX");
        unsetenv("LLAMA_QWEN4_MTP_CTX_MAX");
    }

    // 6. Kill switches & explicit overrides preserved
    {
        setenv("LLAMA_QWEN4_DFLASH2", "0", 1);
        common_params p;
        parse({}, p);
        assert(!common_speculative_apply_qwen4_dflash2_default(p, 1, 24576, 1));
        unsetenv("LLAMA_QWEN4_DFLASH2");
    }
    {
        common_params p;
        parse({"--spec-type", "none"}, p);
        assert(!common_speculative_apply_qwen4_dflash2_default(p, 1, 24576, 1));
    }
    {
        common_params p;
        parse({"--spec-type", "draft-mtp-adaptive"}, p);
        assert(!common_speculative_apply_qwen4_dflash2_default(p, 1, 24576, 1));
    }
    {
        common_params p;
        parse({"-md", df2_glob}, p);
        assert(!common_speculative_apply_qwen4_dflash2_default(p, 1, 24576, 1));
    }
    {
        common_params p;
        parse({"--spec-draft-n-max", "0"}, p);
        assert(!common_speculative_apply_qwen4_dflash2_default(p, 1, 24576, 1));
    }
    {
        common_params p;
        parse({"--spec-draft-n-max", "5", "--spec-draft-sampling", "greedy", "--spec-draft-vocab-map", "none", "--spec-copy-first", "0"}, p);
        assert(common_speculative_apply_qwen4_dflash2_default(p, 1, 24576, 1));
        assert(p.speculative.draft.n_max == 5);
        assert(!p.speculative.draft.probabilistic);
        assert(p.speculative.draft.vocab_map == "none");
        assert(p.speculative.copy_first == 0);
        // Fallback still keeps explicit --spec-draft-n-max 5
        assert(common_speculative_fallback_qwen4_mtp(p));
        assert(p.speculative.draft.n_max == 5);
    }
    // 6a. Fallback clamps --spec-draft-n-min-adaptive <= --spec-draft-n-max
    {
        common_params p;
        parse({"--spec-draft-n-max", "2", "--spec-draft-n-min-adaptive", "3"}, p);
        assert(common_speculative_apply_qwen4_dflash2_default(p, 1, 24576, 1));
        assert(p.speculative.draft.n_max == 2);
        assert(p.speculative.draft.n_min_adaptive == 3);
        assert(common_speculative_fallback_qwen4_mtp(p));
        assert(p.speculative.types.back() == COMMON_SPECULATIVE_TYPE_DRAFT_MTP_ADAPTIVE);
        assert(p.speculative.draft.n_max == 2);
        assert(p.speculative.draft.n_min_adaptive >= 1 && p.speculative.draft.n_min_adaptive <= p.speculative.draft.n_max);
    }
    // 6b. Qwen4 DFlash 2 runtime tuning defaults: zero process-wide env leakage across subsequent loads / TUNE=0
    {
        common_params p;
        parse({}, p);
        for (const char * k : {"LLAMA_DSPINE_NUCLEUS", "LLAMA_DSPINE_PIPE", "LLAMA_SPEC_LATTICE_PLAN",
                               "LLAMA_SPEC_VERIFY_COST", "LLAMA_SPEC_DRAFT_MS", "LLAMA_SPEC_COPY_JSON_MIN",
                               "LLAMA_SPEC_COPY_FIRST_MIN", "LLAMA_SPEC_COPY_FIRST_START", "GGML_SJKVARN_COMPACT_W78"}) {
            unsetenv(k);
        }
        // Without auto_qwen4_dflash2, runtime defaults helper must NOT set dflash2_tune or env vars
        common_qwen4_dflash2_runtime_defaults(p);
        assert(!p.speculative.draft.dflash2_tune);
        assert(std::getenv("LLAMA_DSPINE_NUCLEUS") == nullptr);
        assert(std::getenv("LLAMA_SPEC_LATTICE_PLAN") == nullptr);

        assert(common_speculative_apply_qwen4_dflash2_default(p, 1, 24576, 1));
        common_set_env("LLAMA_QWEN4_DFLASH2_TUNE", "0");
        common_qwen4_dflash2_runtime_defaults(p);
        assert(!p.speculative.draft.dflash2_tune);
        assert(std::getenv("LLAMA_DSPINE_NUCLEUS") == nullptr);
        unsetenv("LLAMA_QWEN4_DFLASH2_TUNE");

        common_set_env("LLAMA_SPEC_COPY_JSON_MIN", "24"); // explicit user override wins
        common_qwen4_dflash2_runtime_defaults(p);
        assert(p.speculative.draft.dflash2_tune);
        auto cp_tuned = common_context_params_to_llama(p);
        assert(cp_tuned.dspine_pipe_mode == 1);
        assert(common_speculative_copy_json_params::from_env(true, 16).min_bytes == 24);
        unsetenv("LLAMA_SPEC_COPY_JSON_MIN");
        assert(common_speculative_copy_json_params::from_env(true, 16).min_bytes == 16);
        common_speculative_copy_params cpy;
        cpy.set_first(7, 16, 4);
        assert(cpy.first_min == 16 && cpy.first_start == 4);
        // None of the 8 Qwen4 DFlash 2 tuning knobs may pollute process env for a subsequent load
        for (const char * k : {"LLAMA_DSPINE_NUCLEUS", "LLAMA_DSPINE_PIPE", "LLAMA_SPEC_LATTICE_PLAN",
                               "LLAMA_SPEC_VERIFY_COST", "LLAMA_SPEC_DRAFT_MS", "LLAMA_SPEC_COPY_JSON_MIN",
                               "LLAMA_SPEC_COPY_FIRST_MIN", "LLAMA_SPEC_COPY_FIRST_START"}) {
            assert(std::getenv(k) == nullptr);
        }
        assert(common_get_env("GGML_SJKVARN_COMPACT_W78") == "1");

        // Subsequent load in the same process with LLAMA_QWEN4_DFLASH2_TUNE=0 inherits zero tuning
        common_params p2;
        parse({}, p2);
        assert(common_speculative_apply_qwen4_dflash2_default(p2, 1, 24576, 1));
        common_set_env("LLAMA_QWEN4_DFLASH2_TUNE", "0");
        common_qwen4_dflash2_runtime_defaults(p2);
        assert(!p2.speculative.draft.dflash2_tune);
        assert(common_context_params_to_llama(p2).dspine_pipe_mode == -1);
        assert(common_speculative_copy_json_params::from_env(true, common_speculative_copy_json_params::MIN_DEF).min_bytes == common_speculative_copy_json_params::MIN_DEF);
        unsetenv("LLAMA_QWEN4_DFLASH2_TUNE");
        unsetenv("GGML_SJKVARN_COMPACT_W78");
    }
    // 6c. Embedding/pooling servers skip auto-DFlash 2 and preserve batch n_outputs_max on fallback
    for (const auto & opts : {std::vector<std::string>{"--embedding"}, std::vector<std::string>{"--rerank"}}) {
        common_params p;
        parse(opts, p);
        assert(!common_speculative_apply_qwen4_dflash2_default(p, 1, 24576, 1));
        assert(common_speculative_apply_model_default(p));
        assert(p.speculative.types == std::vector<enum common_speculative_type>{ COMMON_SPECULATIVE_TYPE_NONE });
        // Also guard direct fallback path if embedding was toggled after default resolution
        p.speculative.auto_qwen4_dflash2 = true;
        p.n_outputs_max = p.n_batch;
        p.n_outputs_max_per_seq = 1;
        assert(common_speculative_fallback_qwen4_mtp(p));
        assert(!p.speculative.has_dft());
        assert(p.speculative.types == std::vector<enum common_speculative_type>{ COMMON_SPECULATIVE_TYPE_NONE });
        assert(p.n_outputs_max >= p.n_batch);
    }
    // 7. Multi-user (-np 2, -np 4) safely skips auto-DFlash 2 and selects built-in MTP
    for (const char * np_val : {"2", "4"}) {
        common_params p;
        parse({"-np", np_val, "-sm", "none"}, p);
        assert(!common_speculative_apply_qwen4_dflash2_default(p, 1, 24576, 1));
        assert(!p.speculative.auto_qwen4_dflash2);
        assert(common_speculative_apply_model_default(p));
        assert(!p.speculative.has_dft());
        assert(p.speculative.types.back() == COMMON_SPECULATIVE_TYPE_DRAFT_MTP_ADAPTIVE);
    }

    assert(unlink(df2_q5.c_str()) == 0 && unlink(df2_glob.c_str()) == 0 && unlink(model.c_str()) == 0 && rmdir(dir_t) == 0);
    puts("qwen4 DFlash 2 auto-discovery, small-card/kill-switch gates, and MTP fallback: PASS");
#endif
}

static void test_qwen4_kvgpu_auto_size() {
    // Monotonic probe: 2100 MiB free at 32K, ~5.5 MiB / 1024 tokens above 32K
    auto sim_probe = [](uint32_t kv_tokens, size_t & out_free) -> bool {
        const size_t base_free = size_t(2100) << 20;
        const size_t used = (size_t(kv_tokens > 32768 ? kv_tokens - 32768 : 0) * (size_t(5638) << 10)) / 1024;
        if (used >= base_free) {
            out_free = 0;
            return false;
        }
        out_free = base_free - used;
        return out_free >= (size_t(300) << 20);
    };

    const size_t min_free = common_kvgpu_auto_size_margin_bytes(size_t(300) << 20);
    assert(min_free == (size_t(896) << 20));
    const uint32_t picked_1m = common_kvgpu_auto_size_search(32768, 1048576, min_free, common_kvgpu_auto_size_enabled(), sim_probe);
    assert(picked_1m >= 229376 && picked_1m <= 253952 && (picked_1m % 8192) == 0);

    // Monotonicity + cushion: smaller headroom yields smaller or equal window, still 8192-aligned
    const uint32_t picked_tight = common_kvgpu_auto_size_search(32768, 1048576, size_t(1500) << 20, true, sim_probe);
    assert(picked_tight >= 32768 && picked_tight < picked_1m && (picked_tight % 8192) == 0);

    // Impossible headroom margin safely falls back to 32768
    assert(common_kvgpu_auto_size_search(32768, 1048576, size_t(4096) << 20, true, sim_probe) == 32768);

    // Kill switch LLAMA_KVGPU_AUTO_SIZE=0 preserves legacy 32768 fallback
    common_set_env("LLAMA_KVGPU_AUTO_SIZE", "0");
    assert(!common_kvgpu_auto_size_enabled());
    assert(common_kvgpu_auto_size_search(32768, 1048576, min_free, common_kvgpu_auto_size_enabled(), sim_probe) == 32768);
    common_set_env("LLAMA_KVGPU_AUTO_SIZE", "");
    assert(common_kvgpu_auto_size_enabled());

    // Margin env override + explicit --kv-gpu-tokens + multi-stream (-np 2) behavior
    common_set_env("LLAMA_KVGPU_AUTO_MARGIN_MIB", "1280");
    assert(common_kvgpu_auto_size_margin_bytes(size_t(300) << 20) == (size_t(1280) << 20));
    common_set_env("LLAMA_KVGPU_AUTO_MARGIN_MIB", "");

    {
        common_params p;
        const char * argv_exp[] = {"test-spec-beat", "--kv-gpu-tokens", "65536"};
        assert(common_params_parse(3, const_cast<char **>(argv_exp), p, LLAMA_EXAMPLE_SERVER));
        assert(p.kv_gpu_tokens_set && p.kv_gpu_tokens == 65536);
        auto cp = common_context_params_to_llama(p);
        assert(cp.kv_gpu_tokens == 65536);
    }
    {
        common_params p;
        const char * argv_mu[] = {"test-spec-beat", "-np", "2"};
        assert(common_params_parse(3, const_cast<char **>(argv_mu), p, LLAMA_EXAMPLE_SERVER));
        assert(!p.kv_gpu_tokens_set);
        auto cp = common_context_params_to_llama(p);
        assert(cp.kv_gpu_tokens == 0); // paged CLOCK stays disabled for n_seq_max > 1
    }
    puts("qwen4 auto-sized GPU KV page cache search & safety guards: PASS");
}

static void test_qwen35_arch_defaults_scope() {
#ifndef _WIN32
    char path[] = "/tmp/test-arch-qwen35-XXXXXX";
    const int fd = mkstemp(path);
    assert(fd >= 0);
    close(fd);
    {
        auto * metadata = gguf_init_empty();
        gguf_set_val_str(metadata, "general.architecture", "qwen35");
        gguf_set_val_u32(metadata, "qwen35.block_count", 2);
        assert(gguf_write_to_file(metadata, path, true));
        gguf_free(metadata);
    }

    const char * keys[] = {
        "LLAMA_NK_KV_PAD", "LLAMA_NK_KV_PAD_MIN", "LLAMA_Q4S_WIN", "LLAMA_TOPK_PLAIN",
        "LLAMA_Q4S_DQ", "LLAMA_MTP_DEVICE_FEEDBACK", "LLAMA_MTP_PIPELINE",
        "LLAMA_Q4S_PIPESTOP", "LLAMA_Q4S_PIPESTOP_SURV",
        "LLAMA_Q4S_PIPESTOP_NMIN", "LLAMA_Q4S_PIPESTOP_NMAX",
        "LLAMA_LEAN_PROMPT", "GGML_CUDA_AIT_FUSE_ACT", "GGML_CUDA_AIT_V8"
    };
    auto clear_keys = [&]() {
        for (const char * k : keys) {
            common_set_env(k, "");
        }
        common_arch_defaults_rearm();
    };
    auto unset_or_empty = [](const char * k) {
        const char * v = std::getenv(k);
        return v == nullptr || v[0] == '\0';
    };

    // 1. Small card / 16dense -np 2 must NEVER receive 24 GB LLAMA_Q4S_WIN or LLAMA_NK_KV_PAD=256 (preserves Q4P_MU)
    {
        clear_keys();
        common_params p;
        p.model.path    = path;
        p.card_preset   = "16dense";
        p.n_parallel    = 2;
        common_arch_defaults_apply(p);
        assert(unset_or_empty("LLAMA_NK_KV_PAD"));
        assert(unset_or_empty("LLAMA_NK_KV_PAD_MIN"));
        assert(unset_or_empty("LLAMA_Q4S_WIN"));
        assert(unset_or_empty("LLAMA_MTP_DEVICE_FEEDBACK"));
        assert(unset_or_empty("LLAMA_Q4S_PIPESTOP"));
        assert(unset_or_empty("LLAMA_Q4S_PIPESTOP_NMAX"));
    }

    // 2. Single-card vs multi-GPU on 24 GB (when CUDA devices >= 23552 MiB are present)
    ggml_backend_load_all();
    std::vector<ggml_backend_dev_t> big_gpus;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        if (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_GPU) {
            size_t free_b = 0, total_b = 0;
            ggml_backend_dev_memory(dev, &free_b, &total_b);
            if ((total_b >> 20) >= 23552 &&
                    std::find(big_gpus.begin(), big_gpus.end(), dev) == big_gpus.end()) {
                big_gpus.push_back(dev);
            }
        }
    }
    if (!big_gpus.empty()) {
        clear_keys();
        common_params p1;
        p1.model.path = path;
        p1.n_parallel = 1;
        p1.devices    = { big_gpus[0] };
        common_arch_defaults_apply(p1);
        assert(common_get_env("LLAMA_Q4S_WIN") == "1");
        assert(common_get_env("LLAMA_Q4S_PIPESTOP") == "0.25");
        assert(common_get_env("LLAMA_NK_KV_PAD") == "4096");

        // Multi-slot 24 GB skips single-slot decode stack
        clear_keys();
        common_params pm;
        pm.model.path = path;
        pm.n_parallel = 2;
        pm.devices    = { big_gpus[0] };
        common_arch_defaults_apply(pm);
        assert(unset_or_empty("LLAMA_Q4S_WIN"));
        assert(unset_or_empty("LLAMA_MTP_DEVICE_FEEDBACK"));
        assert(unset_or_empty("LLAMA_Q4S_PIPESTOP"));
        assert(common_get_env("LLAMA_NK_KV_PAD") == "1024");
    }
    if (big_gpus.size() >= 2) {
        // Multi-GPU 24 GB single-slot skips 1-card decode stack (leaves VGRAPH2C / -sm layer clean)
        clear_keys();
        common_params p2;
        p2.model.path = path;
        p2.n_parallel = 1;
        p2.split_mode = LLAMA_SPLIT_MODE_LAYER;
        p2.devices    = { big_gpus[0], big_gpus[1] };
        common_arch_defaults_apply(p2);
        assert(unset_or_empty("LLAMA_Q4S_WIN"));
        assert(unset_or_empty("LLAMA_MTP_DEVICE_FEEDBACK"));
        assert(unset_or_empty("LLAMA_Q4S_PIPESTOP"));
        assert(common_get_env("LLAMA_NK_KV_PAD") == "4096");
    }

    clear_keys();
    assert(unlink(path) == 0);
    puts("qwen35 arch-defaults single-card / small-card scoping: PASS");
#endif
}

int main(int argc, char ** argv) {
    test_model_mtp_default();
    test_arch_file_drafter();
    test_frnn_drafter_identity();
    // T20-FIXES round 5: per-row owners (multi-sequence injection) forbid the direct device lookup and the discard shortcut
    assert(common_frnn_dev_direct_ok(true, 4, 0));
    assert(!common_frnn_dev_direct_ok(true, 4, 4));   // two sequences injected at the same positions: flush by sequence
    assert(!common_frnn_dev_direct_ok(false, 4, 0));
    assert(!common_frnn_dev_direct_ok(true, 0, 0));
    puts("frnn direct device shortcut refused for multi-sequence pending rows: PASS");
    test_qwen4_dflash2_default();
    test_qwen4_kvgpu_auto_size();
    test_qwen35_arch_defaults_scope();
    test_verifier_identity(); test_identity_and_ties(); test_laws(); test_mode_distribution();
    test_mb_weighted();
    if (argc == 2) { test_model_state(argv[1], false); test_model_state(argv[1], true); }
    bench();
    puts("test-spec-beat: PASS");
}
