// --mmproj-stream: projector weights in host memory, streamed through a small staging buffer on the device
//
// no args (ctest): flag and env parsing, effective modes, C API defaults, headroom and slot selection, chunk placement,
//                  and a small graph computed with streamed weights on every device, compared to a direct run on the CPU
// <mmproj.gguf> <image1> [image2 ...]: a real projector on the first GPU, resident vs streamed vs host weights:
//                  device memory, latency and difference of the embeddings

#include "arg.h"
#include "common.h"
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "gguf.h"
#include "llama.h"
#include "mtmd.h"
#include "mtmd-helper.h"
#include "mtmd-internal.h"
#include "mtmd-stream.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <vector>

static int g_failures = 0;

static void check(bool cond, const char * msg, int line) {
    if (!cond) {
        std::fprintf(stderr, "FAIL (line %d): %s\n", line, msg);
        g_failures++;
    }
}

#define CHECK(cond, msg) check((cond), (msg), __LINE__)

static void unset_env(const char * name) {
#ifdef _WIN32
    _putenv_s(name, "");
#else
    unsetenv(name);
#endif
}

struct env_restore {
    std::string name;
    bool        had;
    std::string val;

    explicit env_restore(const char * n) : name(n) {
        const char * v = std::getenv(n);
        had = v != nullptr;
        val = had ? v : "";
    }
    ~env_restore() {
        if (had) {
            common_set_env(name, val);
        } else {
            unset_env(name.c_str());
        }
    }
};

static bool parse_args(std::vector<const char *> args, llama_example ex, common_params & out) {
    std::vector<char *> argv;
    for (const char * s : args) {
        argv.push_back(const_cast<char *>(s));
    }
    return common_params_parse((int) argv.size(), argv.data(), out, ex);
}

static void test_arg_parsing() {
    env_restore guard("LLAMA_ARG_MMPROJ_STREAM");
    unset_env("LLAMA_ARG_MMPROJ_STREAM");

    for (llama_example ex : { LLAMA_EXAMPLE_SERVER, LLAMA_EXAMPLE_MTMD }) {
        const char * bin = ex == LLAMA_EXAMPLE_SERVER ? "llama-server" : "llama-mtmd-cli";
        common_params p;
        CHECK(parse_args({ bin, "-m", "model_file.gguf" }, ex, p), "parse without flags");
        CHECK(!p.mmproj_stream, "default must be off");

        common_params on;
        CHECK(parse_args({ bin, "-m", "model_file.gguf", "--mmproj-stream" }, ex, on), "parse --mmproj-stream");
        CHECK(on.mmproj_stream, "--mmproj-stream must enable");

        common_params off;
        CHECK(parse_args({ bin, "-m", "model_file.gguf", "--mmproj-stream", "--no-mmproj-stream" }, ex, off), "parse --no-mmproj-stream");
        CHECK(!off.mmproj_stream, "the last flag must win");
    }

    common_set_env("LLAMA_ARG_MMPROJ_STREAM", "1");
    {
        common_params p;
        CHECK(parse_args({ "llama-server" }, LLAMA_EXAMPLE_SERVER, p), "parse with env=1");
        CHECK(p.mmproj_stream, "LLAMA_ARG_MMPROJ_STREAM=1 must enable");
        common_params q;
        CHECK(parse_args({ "llama-server", "--no-mmproj-stream" }, LLAMA_EXAMPLE_SERVER, q), "parse env=1 + flag");
        CHECK(!q.mmproj_stream, "--no-mmproj-stream must win over the env");
    }
    common_set_env("LLAMA_ARG_MMPROJ_STREAM", "0");
    {
        common_params p;
        CHECK(parse_args({ "llama-server" }, LLAMA_EXAMPLE_SERVER, p), "parse with env=0");
        CHECK(!p.mmproj_stream, "LLAMA_ARG_MMPROJ_STREAM=0 must keep it off");
        common_params q;
        CHECK(parse_args({ "llama-server", "--mmproj-stream" }, LLAMA_EXAMPLE_SERVER, q), "parse env=0 + flag");
        CHECK(q.mmproj_stream, "--mmproj-stream must win over the env");
    }
}

static void test_effective_modes() {
    env_restore guard("LLAMA_VISION_DYNAMIC");
    unset_env("LLAMA_VISION_DYNAMIC");

    // only the capability keys that common_mmproj_dynamic_effective() reads
    const std::string path = (std::filesystem::temp_directory_path() / "test-mmproj-stream-v.gguf").string();
    gguf_context * g = gguf_init_empty();
    gguf_set_val_bool(g, "clip.has_vision_encoder", true);
    gguf_set_val_bool(g, "clip.has_audio_encoder", false);
    CHECK(gguf_write_to_file(g, path.c_str(), false), "failed to write the fake mmproj header");
    gguf_free(g);

    common_params base;
    base.mmproj.path  = path;
    base.n_gpu_layers = -1;
    CHECK(!common_mmproj_stream_effective(base), "off when not requested");
    CHECK(common_mmproj_dynamic_effective(base), "--mmproj-dynamic is the default of vision-only projectors");

    base.mmproj_stream = true;
    CHECK(common_mmproj_stream_effective(base), "effective with the projector on the GPU");
    CHECK(!common_mmproj_dynamic_effective(base), "streaming disables the default --mmproj-dynamic");
    {
        common_params p = base;
        p.mmproj_on_demand = true;
        CHECK(!common_mmproj_dynamic_effective(p), "streaming disables the lazy GPU load of --mmproj-on-demand");
        p.mmproj_host_weights = true;
        CHECK(common_mmproj_stream_effective(p), "effective together with --mmproj-host-weights");
        CHECK(!common_mmproj_dynamic_effective(p), "no lazy GPU load with host weights");
    }
    {
        common_params p = base;
        p.n_gpu_layers = 0;
        CHECK(common_mmproj_stream_effective(p), "does not depend on -ngl");
    }
    {
        common_params p = base;
        p.mmproj_use_gpu = false;
        CHECK(!common_mmproj_stream_effective(p), "--no-mmproj-offload disables streaming");
    }
    {
        common_params p = base;
        p.no_mmproj = true;
        CHECK(!common_mmproj_stream_effective(p), "--no-mmproj disables streaming");
    }
    {
        common_params p = base;
        p.mmproj.path.clear();
        CHECK(!common_mmproj_stream_effective(p), "no projector, no streaming");
    }

    std::error_code ec;
    std::filesystem::remove(path, ec);
}

static void test_sizes() {
    CHECK(!mtmd_context_params_default().stream, "mtmd_context_params_default().stream must be false");

    const size_t mib    = (size_t) 1 << 20;
    const size_t max_sz = std::numeric_limits<size_t>::max();

    CHECK(mtmd_stream_headroom_bytes(58 * mib, 200 * mib, 1587 * mib) == 258 * mib, "headroom = compute + staging");
    CHECK(mtmd_stream_headroom_bytes(58 * mib, 200 * mib, 10 * mib) == 210 * mib, "staging is limited to the weights");
    CHECK(mtmd_stream_headroom_bytes(0, 0, 0) == 0, "nothing to stream");
    CHECK(mtmd_stream_headroom_bytes(100, max_sz - 10, 100) == max_sz, "headroom saturates");

    CHECK( mtmd_stream_use_double_buffer(400 * mib, 200 * mib, 58 * mib, 128 * mib), "enough memory for two slots");
    CHECK( mtmd_stream_use_double_buffer(386 * mib, 200 * mib, 58 * mib, 128 * mib), "exactly enough memory");
    CHECK(!mtmd_stream_use_double_buffer(386 * mib - 1, 200 * mib, 58 * mib, 128 * mib), "one byte short");
    CHECK(!mtmd_stream_use_double_buffer(0, 0, 0, 0), "unknown free memory takes one slot");
    CHECK(!mtmd_stream_use_double_buffer(max_sz, max_sz - 10, 100, 0), "overflow takes one slot");
    CHECK(!mtmd_stream_use_double_buffer(max_sz, 100, 100, max_sz - 10), "overflow of the reserve takes one slot");

    env_restore guard("LLAMA_MMPROJ_STREAM_SINGLE");
    unset_env("LLAMA_MMPROJ_STREAM_SINGLE");
    CHECK(!mtmd_stream_force_single(), "two slots are allowed by default");
    common_set_env("LLAMA_MMPROJ_STREAM_SINGLE", "0");
    CHECK(!mtmd_stream_force_single(), "LLAMA_MMPROJ_STREAM_SINGLE=0");
    common_set_env("LLAMA_MMPROJ_STREAM_SINGLE", "1");
    CHECK(mtmd_stream_force_single(), "LLAMA_MMPROJ_STREAM_SINGLE=1");
}

// a few layers with the shapes that matter: a view of a weight, a weight shared by all layers, a weight that is not used,
// and a projection larger than a layer
struct test_model {
    static constexpr int n_embd  = 64;
    static constexpr int n_pos   = 32;
    static constexpr int n_out   = 512;
    static constexpr int n_layer = 6;

    ggml_context_ptr        ctx_w;
    ggml_backend_buffer_ptr buf_w;
    ggml_context_ptr        ctx_g;

    std::map<std::string, ggml_tensor *> weights;

    ggml_cgraph * gf  = nullptr;
    ggml_tensor * inp = nullptr;
    ggml_tensor * out = nullptr;

    uint32_t seed = 1;

    float next_value() {
        seed = seed * 1664525u + 1013904223u;
        return (float) (seed >> 8) / (float) (1 << 24) - 0.5f;
    }

    void add_weight(const std::string & name, ggml_type type, int64_t ne0, int64_t ne1 = 1) {
        ggml_tensor * t = ggml_new_tensor_2d(ctx_w.get(), type, ne0, ne1);
        ggml_set_name(t, name.c_str());
        weights[name] = t;
    }

    test_model() {
        ggml_init_params params = { ggml_tensor_overhead() * 64, nullptr, true };
        ctx_w.reset(ggml_init(params));
        add_weight("v.patch_embd.weight",    GGML_TYPE_F32, n_embd, n_embd);
        add_weight("v.position_embd.weight", GGML_TYPE_F32, n_embd, n_pos + 8);
        add_weight("v.scale",                GGML_TYPE_F32, n_embd);
        add_weight("v.unused",               GGML_TYPE_F32, n_embd);
        for (int il = 0; il < n_layer; il++) {
            const std::string prefix = "v.blk." + std::to_string(il) + ".";
            add_weight(prefix + "ln.weight",  GGML_TYPE_F32,  n_embd);
            add_weight(prefix + "ln.bias",    GGML_TYPE_F32,  n_embd);
            add_weight(prefix + "ffn.weight", GGML_TYPE_Q8_0, n_embd, n_embd);
        }
        add_weight("mm.0.weight", GGML_TYPE_F32, n_embd, n_out);

        buf_w.reset(ggml_backend_alloc_ctx_tensors_from_buft(ctx_w.get(), ggml_backend_cpu_buffer_type()));
        GGML_ASSERT(buf_w);
        ggml_backend_buffer_set_usage(buf_w.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        for (auto & [name, t] : weights) {
            std::vector<float> data(ggml_nelements(t));
            for (float & v : data) {
                v = next_value();
            }
            if (t->type == GGML_TYPE_F32) {
                std::memcpy(t->data, data.data(), ggml_nbytes(t));
            } else {
                ggml_quantize_chunk(t->type, data.data(), t->data, 0, t->ne[1], t->ne[0], nullptr);
            }
        }
    }

    void build() {
        ggml_init_params params = { ggml_tensor_overhead() * 256 + ggml_graph_overhead(), nullptr, true };
        ctx_g.reset(ggml_init(params));
        ggml_context * ctx = ctx_g.get();

        inp = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd, n_pos);
        ggml_set_input(inp);

        ggml_tensor * pos = weights["v.position_embd.weight"];
        ggml_tensor * cur = ggml_mul_mat(ctx, weights["v.patch_embd.weight"], inp);
        cur = ggml_add(ctx, cur, ggml_view_2d(ctx, pos, n_embd, n_pos, pos->nb[1], 4 * pos->nb[1]));
        for (int il = 0; il < n_layer; il++) {
            const std::string prefix = "v.blk." + std::to_string(il) + ".";
            ggml_tensor * res = cur;
            cur = ggml_norm(ctx, cur, 1e-5f);
            cur = ggml_mul(ctx, cur, weights[prefix + "ln.weight"]);
            cur = ggml_add(ctx, cur, weights[prefix + "ln.bias"]);
            cur = ggml_mul(ctx, cur, weights["v.scale"]);
            cur = ggml_mul_mat(ctx, weights[prefix + "ffn.weight"], cur);
            cur = ggml_gelu(ctx, cur);
            cur = ggml_add(ctx, cur, res);
        }
        out = ggml_mul_mat(ctx, weights["mm.0.weight"], cur);
        ggml_set_output(out);

        gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, out);
    }

    void set_input() const {
        std::vector<float> data(ggml_nelements(inp));
        for (size_t i = 0; i < data.size(); i++) {
            data[i] = std::sin(0.37f * (float) i);
        }
        ggml_backend_tensor_set(inp, data.data(), 0, ggml_nbytes(inp));
    }

    std::vector<float> get_output() const {
        std::vector<float> res(ggml_nelements(out));
        ggml_backend_tensor_get(out, res.data(), 0, ggml_nbytes(out));
        return res;
    }

    struct placement {
        ggml_backend_buffer_t buffer;
        void * data;
        void * extra;
        bool operator==(const placement & o) const { return buffer == o.buffer && data == o.data && extra == o.extra; }
    };

    std::map<std::string, placement> get_placement() const {
        std::map<std::string, placement> res;
        for (const auto & [name, t] : weights) {
            res[name] = { t->buffer, t->data, t->extra };
        }
        return res;
    }
};

struct diff_stats {
    double max_abs_diff  = 0.0;
    double mean_abs_diff = 0.0;
    double cosine_sim    = 0.0;
    size_t nonfinite     = 0;
};

static diff_stats get_diff(const std::vector<float> & a, const std::vector<float> & b) {
    diff_stats res;
    if (a.empty() || a.size() != b.size()) {
        res.nonfinite = std::numeric_limits<size_t>::max();
        return res;
    }
    double dot = 0.0, aa = 0.0, bb = 0.0;
    for (size_t i = 0; i < a.size(); i++) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) {
            res.nonfinite++;
            continue;
        }
        const double d = std::fabs((double) a[i] - b[i]);
        res.max_abs_diff   = std::max(res.max_abs_diff, d);
        res.mean_abs_diff += d / a.size();
        dot += (double) a[i] * b[i];
        aa  += (double) a[i] * a[i];
        bb  += (double) b[i] * b[i];
    }
    res.cosine_sim = aa > 0.0 && bb > 0.0 ? dot / (std::sqrt(aa) * std::sqrt(bb)) : 0.0;
    return res;
}

static void test_plan() {
    test_model model;
    model.build();
    ggml_backend_buffer_type_t buft = ggml_backend_cpu_buffer_type();

    for (size_t min_chunk : { (size_t) 0, (size_t) 12 * 1024, MTMD_STREAM_MIN_CHUNK_BYTES }) {
        mtmd_stream_plan plan(model.gf, model.ctx_w.get(), buft, min_chunk);
        CHECK(plan.can_double_buffer() == (min_chunk < MTMD_STREAM_MIN_CHUNK_BYTES), "two slots need two chunks");

        std::set<std::string> seen;
        for (const auto & item : plan.held.items) {
            CHECK(seen.insert(item.tensor->name).second, "a weight is staged once");
        }
        CHECK(seen == (min_chunk < MTMD_STREAM_MIN_CHUNK_BYTES ? std::set<std::string>{ "v.scale" } : std::set<std::string>{}),
              "only the weight shared by several chunks is held");
        for (const auto & chunk : plan.chunks) {
            size_t end = 0;
            for (const auto & item : chunk.items) {
                CHECK(seen.insert(item.tensor->name).second, "a weight is staged once");
                CHECK(item.host == item.tensor->data, "the source is the host copy");
                CHECK(item.offset >= end, "weights of a chunk do not overlap");
                end = item.offset + ggml_nbytes(item.tensor);
            }
            CHECK(end <= chunk.size, "weights are inside of their chunk");
        }
        CHECK(seen.size() == model.weights.size() - 1 && seen.count("v.unused") == 0, "all used weights are staged");

        for (bool double_buffer : { false, true }) {
            if (double_buffer && !plan.can_double_buffer()) {
                continue;
            }
            const size_t size = plan.place(double_buffer);
            int n_disjoint = 0;
            for (size_t i = 0; i < plan.chunks.size(); i++) {
                const auto & cur = plan.chunks[i];
                CHECK(cur.offset + cur.size <= size, "chunks are inside of the staging buffer");
                CHECK(cur.size == 0 || !cur.overlaps(plan.held), "held weights are never overwritten");
                if (i == 0) {
                    continue;
                }
                const auto & prev = plan.chunks[i - 1];
                n_disjoint += !cur.overlaps(prev);
                if (double_buffer && cur.size <= plan.max_slot_size && prev.size <= plan.max_slot_size) {
                    CHECK(!cur.overlaps(prev), "neighbours use different slots");
                }
            }
            CHECK(double_buffer == (n_disjoint > 0), "chunks can only be prefetched with two slots");
        }
    }

    const size_t single = mtmd_stream_staging_bytes(model.ctx_w.get(), buft, false);
    const size_t twice  = mtmd_stream_staging_bytes(model.ctx_w.get(), buft, true);
    CHECK(single == MTMD_STREAM_MIN_CHUNK_BYTES && twice == 2 * single, "the estimate for a small model is the minimum");
}

struct cb_state {
    int n_ask  = 0;
    int n_data = 0;
};

static bool eval_callback(ggml_tensor * t, bool ask, void * user_data) {
    auto * state = static_cast<cb_state *>(user_data);
    if (ask) {
        state->n_ask++;
        return t->op == GGML_OP_MUL_MAT;
    }
    state->n_data += t->op == GGML_OP_MUL_MAT;
    return true;
}

static void test_graph(ggml_backend_dev_t dev, const std::vector<float> & ref) {
    ggml_backend_ptr backend(ggml_backend_dev_init(dev, nullptr));
    ggml_backend_ptr backend_cpu(ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr));
    CHECK(backend && backend_cpu, "failed to initialize a backend");
    if (!backend || !backend_cpu) {
        return;
    }
    const bool is_cpu = ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU;

    std::vector<ggml_backend_t> backends = { backend.get() };
    if (!is_cpu) {
        backends.push_back(backend_cpu.get());
    }
    ggml_backend_sched_ptr sched(ggml_backend_sched_new(backends.data(), nullptr, (int) backends.size(), 256, false, true));

    test_model model;
    const auto placement = model.get_placement();

    for (bool allow_double : { false, true }) {
        for (bool with_cb : { false, true }) {
            cb_state cb;
            ggml_backend_sched_eval_callback cb_eval = with_cb ? eval_callback : nullptr;
            ggml_backend_sched_set_eval_callback(sched.get(), cb_eval, &cb);

            // the second pass uses the compute buffer of the first one
            for (int i = 0; i < 2; i++) {
                cb = {};
                ggml_backend_sched_reset(sched.get());
                model.build();

                mtmd_weight_stream stream(backend.get(), sched.get(), model.ctx_w.get(), cb_eval, &cb, 0);
                const auto status = stream.begin(model.gf, allow_double);
                if (status == mtmd_weight_stream::STATUS_UNSUPPORTED) {
                    std::printf("%s: %s cannot run the test graph, skipped\n", __func__, ggml_backend_dev_name(dev));
                    CHECK(!is_cpu, "the CPU must support the test graph");
                    CHECK(model.get_placement() == placement, "weights are restored when streaming is not possible");
                    return;
                }
                CHECK(status == mtmd_weight_stream::STATUS_OK, "begin failed");
                if (status != mtmd_weight_stream::STATUS_OK) {
                    return;
                }
                CHECK(model.weights["mm.0.weight"]->data != placement.at("mm.0.weight").data, "weights are staged");
                CHECK(model.weights["v.unused"]->data == placement.at("v.unused").data, "unused weights stay where they are");
                model.set_input();
                CHECK(stream.compute(model.gf) == GGML_STATUS_SUCCESS, "compute failed");
                CHECK(model.get_placement() == placement, "weights are restored after the graph");

                const auto & stats = stream.get_stats();
                CHECK(allow_double || !stats.double_buffer, "one slot was requested");
                CHECK(stats.double_buffer == (stats.n_prefetched > 0), "chunks are uploaded ahead with two slots");
                if (with_cb) {
                    CHECK(cb.n_ask == ggml_graph_n_nodes(model.gf), "the user callback is asked about every node");
                    CHECK(cb.n_data == test_model::n_layer + 2, "the user callback gets the nodes it needs");
                }

                const diff_stats diff = get_diff(ref, model.get_output());
                std::printf("%s: %s slots=%d cb=%d chunks=%d prefetched=%d staging=%zu max_abs_diff=%g cosine_sim=%.8f\n", __func__,
                            ggml_backend_dev_name(dev), stats.double_buffer ? 2 : 1, with_cb, stats.n_chunks, stats.n_prefetched,
                            stats.staging_bytes, diff.max_abs_diff, diff.cosine_sim);
                CHECK(diff.nonfinite == 0, "finite output");
                CHECK(is_cpu ? diff.max_abs_diff == 0.0 : diff.cosine_sim > 0.9999, "same result as without streaming");
            }
        }
    }

    // an encode that stops between begin() and compute()
    ggml_backend_sched_set_eval_callback(sched.get(), nullptr, nullptr);
    ggml_backend_sched_reset(sched.get());
    model.build();
    {
        mtmd_weight_stream stream(backend.get(), sched.get(), model.ctx_w.get(), nullptr, nullptr, 0);
        CHECK(stream.begin(model.gf, true) == mtmd_weight_stream::STATUS_OK, "begin failed");
    }
    CHECK(model.get_placement() == placement, "weights are restored by the destructor");
}

static void test_graphs() {
    std::vector<float> ref;
    {
        ggml_backend_ptr backend(ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr));
        ggml_backend_t backends[] = { backend.get() };
        ggml_backend_sched_ptr sched(ggml_backend_sched_new(backends, nullptr, 1, 256, false, true));
        test_model model;
        model.build();
        CHECK(ggml_backend_sched_alloc_graph(sched.get(), model.gf), "failed to allocate the reference graph");
        model.set_input();
        CHECK(ggml_backend_sched_graph_compute(sched.get(), model.gf) == GGML_STATUS_SUCCESS, "failed to compute the reference");
        ref = model.get_output();
    }
    for (size_t i = 0; i < ggml_backend_dev_count(); i++) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        if (ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_ACCEL) {
            test_graph(dev, ref);
        }
    }
}

static size_t get_free_memory(ggml_backend_dev_t dev) {
    size_t free  = 0;
    size_t total = 0;
    ggml_backend_dev_memory(dev, &free, &total);
    return free;
}

static double get_median(std::vector<double> values) {
    if (values.empty()) {
        return 0.0;
    }
    std::sort(values.begin(), values.end());
    const size_t n = values.size();
    return n % 2 ? values[n / 2] : 0.5 * (values[n / 2 - 1] + values[n / 2]);
}

static void run_model_test(const char * mmproj_path, const std::vector<const char *> & image_paths) {
    ggml_backend_dev_t gpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
    if (gpu == nullptr) {
        std::printf("no GPU device, skipping the model test\n");
        return;
    }
    // keeps the memory of the device context out of the measured deltas
    ggml_backend_ptr backend(ggml_backend_dev_init(gpu, nullptr));

    env_restore guard("LLAMA_MMPROJ_STREAM_SINGLE");

    struct mode {
        const char * name;
        bool stream;
        bool single;
        bool host_weights;
    };
    const mode modes[] = {
        { "resident_offload", false, false, false },
        { "stream_double",    true,  false, false },
        { "stream_single",    true,  true,  false },
        { "host_weights",     false, false, true  },
    };
    const int    n_repeat = 5;
    const double mib      = 1024.0 * 1024.0;

    std::vector<std::vector<float>> ref(image_paths.size()); // resident_offload is the first mode

    for (const mode & m : modes) {
        common_set_env("LLAMA_MMPROJ_STREAM_SINGLE", m.single ? "1" : "0");
        const size_t free_before = get_free_memory(gpu);
        const auto used_mib = [&]() { return ((double) free_before - (double) get_free_memory(gpu)) / mib; };

        mtmd_context_params p = mtmd_context_params_default();
        p.use_gpu       = true;
        p.device        = gpu;
        p.print_timings = false;
        p.stream        = m.stream;
        p.host_weights  = m.host_weights;
        mtmd::context_ptr ctx(mtmd_init_from_file(mmproj_path, nullptr, p));
        CHECK(ctx != nullptr, "failed to load the projector");
        if (!ctx) {
            return;
        }
        const size_t idle = mtmd_get_active_vram_bytes(ctx.get());
        std::printf("\n%s: idle: active_vram=%zu B, device memory delta=%.1f MiB\n", m.name, idle, used_mib());
        CHECK(!m.stream || idle == 0, "a streamed projector holds 0 B after load");

        std::vector<double> t_all;
        for (size_t i = 0; i < image_paths.size(); i++) {
            auto res = mtmd_helper_bitmap_init_from_file(ctx.get(), image_paths[i], false, mtmd_helper_init_opt_default());
            mtmd::bitmap bmp(res.bitmap);
            CHECK(bmp.ptr != nullptr, "failed to load an image");
            if (!bmp.ptr) {
                continue;
            }

            std::vector<float> embd;
            std::vector<double> t_image;
            int32_t n_embd = 0;
            for (int r = 0; r < n_repeat; r++) {
                const int64_t t_start = ggml_time_us();
                n_embd = mtmd_encode_bitmap(ctx.get(), bmp.ptr.get(), embd);
                t_image.push_back((ggml_time_us() - t_start) / 1000.0);
                CHECK(n_embd > 0, "failed to encode an image");
                if (n_embd <= 0) {
                    return;
                }
                CHECK(!m.stream || mtmd_get_active_vram_bytes(ctx.get()) == 0, "a streamed projector holds 0 B after an encode");
            }
            t_all.insert(t_all.end(), t_image.begin(), t_image.end());

            std::printf("%s: image %zu: %zu x %d, first %.1f ms, median %.1f ms, post-encode: active_vram=%zu B, device memory delta=%.1f MiB\n",
                        m.name, i, embd.size() / n_embd, n_embd, t_image[0], get_median(t_image), mtmd_get_active_vram_bytes(ctx.get()), used_mib());

            if (ref[i].empty()) {
                ref[i] = embd;
            }
            const diff_stats diff = get_diff(ref[i], embd);
            std::printf("%s: image %zu: vs resident_offload: max_abs_diff=%g mean_abs_diff=%g cosine_sim=%.9f nonfinite=%zu\n",
                        m.name, i, diff.max_abs_diff, diff.mean_abs_diff, diff.cosine_sim, diff.nonfinite);
            CHECK(diff.nonfinite == 0, "finite embeddings of the same size");
            CHECK(diff.cosine_sim > 0.9999, "embeddings match the resident projector");
        }

        std::printf("%s: median of all encodes %.1f ms\n", m.name, get_median(t_all));
        const mtmd_stream_stats stats = mtmd_get_stream_stats(ctx.get());
        if (m.stream) {
            std::printf("%s: streamed encodes=%lld slots=%d chunks=%d prefetched=%d staging=%.2f MiB uploaded=%.2f MiB per graph\n", m.name,
                        (long long) stats.n_encodes, stats.double_buffer ? 2 : 1, stats.n_chunks, stats.n_prefetched,
                        stats.staging_bytes / mib, stats.uploaded_bytes / mib);
            if (!m.single && !stats.double_buffer) {
                std::printf("%s: NOTE: two slots were not used, this row measures one slot\n", m.name);
            }
            CHECK(!m.single || !stats.double_buffer, "LLAMA_MMPROJ_STREAM_SINGLE=1 forces one slot");
        }
        CHECK(m.stream == (stats.n_encodes > 0), "the weights were streamed in the stream modes only");
    }
}

int main(int argc, char ** argv) {
    if (argc == 2) {
        std::fprintf(stderr, "usage: %s [<mmproj.gguf> <image1> [image2 ...]]\n", argv[0]);
        return 1;
    }
    ggml_backend_load_all();
    llama_backend_init();
    if (argc > 2) {
        run_model_test(argv[1], std::vector<const char *>(argv + 2, argv + argc));
    } else {
        test_arg_parsing();
        test_effective_modes();
        test_sizes();
        test_plan();
        test_graphs();
    }
    llama_backend_free();
    if (g_failures > 0) {
        std::fprintf(stderr, "test-mmproj-stream: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("test-mmproj-stream: OK\n");
    return 0;
}
