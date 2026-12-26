// --mmproj-on-demand: 0 B of projector device memory between media turns
//
// no args (ctest): flag and env parsing, the effective-mode helpers, the mtmd C API defaults, the encode headroom
//                  bound, and a load -> encode -> release harness with exceptions thrown mid-encode
// <model.gguf> <mmproj.gguf> <image>: real on-demand projector on the first GPU, 25 encodes, each must end at 0 B

#include "arg.h"
#include "common.h"
#include "ggml-backend.h"
#include "gguf.h"
#include "llama.h"
#include "mtmd.h"
#include "mtmd-helper.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <limits>
#include <memory>
#include <stdexcept>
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
    env_restore guard("LLAMA_ARG_MMPROJ_ON_DEMAND");
    unset_env("LLAMA_ARG_MMPROJ_ON_DEMAND");

    for (llama_example ex : { LLAMA_EXAMPLE_SERVER, LLAMA_EXAMPLE_MTMD }) {
        const char * bin = ex == LLAMA_EXAMPLE_SERVER ? "llama-server" : "llama-mtmd-cli";
        common_params p;
        CHECK(parse_args({ bin, "-m", "model_file.gguf" }, ex, p), "parse without flags");
        CHECK(!p.mmproj_on_demand, "default must be off");

        common_params on;
        CHECK(parse_args({ bin, "-m", "model_file.gguf", "--mmproj-on-demand" }, ex, on), "parse --mmproj-on-demand");
        CHECK(on.mmproj_on_demand, "--mmproj-on-demand must enable");

        common_params off;
        CHECK(parse_args({ bin, "-m", "model_file.gguf", "--mmproj-on-demand", "--no-mmproj-on-demand" }, ex, off),
              "parse --no-mmproj-on-demand");
        CHECK(!off.mmproj_on_demand, "the last flag must win");
    }

    common_set_env("LLAMA_ARG_MMPROJ_ON_DEMAND", "1");
    {
        common_params p;
        CHECK(parse_args({ "llama-server" }, LLAMA_EXAMPLE_SERVER, p), "parse with env=1");
        CHECK(p.mmproj_on_demand, "LLAMA_ARG_MMPROJ_ON_DEMAND=1 must enable");
        common_params q;
        CHECK(parse_args({ "llama-server", "--no-mmproj-on-demand" }, LLAMA_EXAMPLE_SERVER, q), "parse env=1 + flag");
        CHECK(!q.mmproj_on_demand, "--no-mmproj-on-demand must win over the env");
    }
    common_set_env("LLAMA_ARG_MMPROJ_ON_DEMAND", "0");
    {
        common_params p;
        CHECK(parse_args({ "llama-server" }, LLAMA_EXAMPLE_SERVER, p), "parse with env=0");
        CHECK(!p.mmproj_on_demand, "LLAMA_ARG_MMPROJ_ON_DEMAND=0 must keep it off");
        common_params q;
        CHECK(parse_args({ "llama-server", "--mmproj-on-demand" }, LLAMA_EXAMPLE_SERVER, q), "parse env=0 + flag");
        CHECK(q.mmproj_on_demand, "--mmproj-on-demand must win over the env");
    }
}

// a minimal mmproj header: only the capability keys common_mmproj_is_vision_only() reads
static std::string write_fake_mmproj(const char * name, bool vision, bool audio) {
    const std::string path = (std::filesystem::temp_directory_path() / name).string();
    gguf_context * g = gguf_init_empty();
    gguf_set_val_bool(g, "clip.has_vision_encoder", vision);
    gguf_set_val_bool(g, "clip.has_audio_encoder", audio);
    const bool ok = gguf_write_to_file(g, path.c_str(), false);
    gguf_free(g);
    CHECK(ok, "failed to write the fake mmproj header");
    return path;
}

static void test_effective_modes() {
    env_restore guard("LLAMA_VISION_DYNAMIC");
    unset_env("LLAMA_VISION_DYNAMIC");

    const std::string vision_path = write_fake_mmproj("test-mmproj-ondemand-v.gguf", true, false);
    const std::string audio_path  = write_fake_mmproj("test-mmproj-ondemand-va.gguf", true, true);

    common_params base;
    base.mmproj.path      = vision_path;
    base.mmproj_dynamic   = false;
    base.mmproj_on_demand = true;
    base.n_gpu_layers     = -1;

    CHECK(common_mmproj_on_demand_effective(base), "on-demand with GPU offload must be effective");
    CHECK(common_mmproj_dynamic_effective(base), "on-demand without host weights must use the lazy GPU path");

    {
        common_params p = base;
        p.mmproj_on_demand = false;
        CHECK(!common_mmproj_on_demand_effective(p), "off when not requested");
        CHECK(!common_mmproj_dynamic_effective(p), "--no-mmproj-dynamic without on-demand keeps the lazy path off");
    }
    {
        common_params p = base;
        p.mmproj_use_gpu = false;
        CHECK(!common_mmproj_on_demand_effective(p), "--no-mmproj-offload disables on-demand");
        CHECK(!common_mmproj_dynamic_effective(p), "--no-mmproj-offload disables the lazy path");
    }
    {
        common_params p = base;
        p.n_gpu_layers = 0;
        CHECK(!common_mmproj_on_demand_effective(p), "-ngl 0 disables on-demand");
        CHECK(!common_mmproj_dynamic_effective(p), "-ngl 0 disables the lazy path");
    }
    {
        common_params p = base;
        p.mmproj_host_weights = true;
        CHECK(common_mmproj_on_demand_effective(p), "on-demand with host weights stays effective");
        CHECK(!common_mmproj_dynamic_effective(p), "host weights take the host-resident path, not the lazy GPU path");
    }
    {
        common_params p = base;
        p.no_mmproj = true;
        CHECK(!common_mmproj_on_demand_effective(p), "--no-mmproj disables on-demand");
    }
    {
        common_params p = base;
        p.mmproj.path.clear();
        CHECK(!common_mmproj_on_demand_effective(p), "no projector, no on-demand");
        CHECK(!common_mmproj_dynamic_effective(p), "no projector, no lazy path");
    }
    {
        common_params p = base;
        p.mmproj.path = audio_path;
        CHECK(common_mmproj_on_demand_effective(p), "on-demand applies to audio projectors too");
        CHECK(!common_mmproj_dynamic_effective(p), "the lazy GPU path is vision-only");
    }
    {
        common_set_env("LLAMA_VISION_DYNAMIC", "0");
        CHECK(!common_mmproj_dynamic_effective(base), "LLAMA_VISION_DYNAMIC=0 kills the lazy path");
        CHECK(common_mmproj_on_demand_effective(base), "the kill switch leaves on-demand to the host-resident path");
        unset_env("LLAMA_VISION_DYNAMIC");
    }

    std::error_code ec;
    std::filesystem::remove(vision_path, ec);
    std::filesystem::remove(audio_path, ec);
}

static void test_mtmd_api() {
    const mtmd_context_params p = mtmd_context_params_default();
    CHECK(!p.on_demand, "mtmd_context_params_default().on_demand must be false");
    CHECK(!p.host_weights, "mtmd_context_params_default().host_weights must be false");
    CHECK(mtmd_get_active_vram_bytes(nullptr) == 0, "a NULL context holds 0 B");
    mtmd_release_ephemeral_buffers(nullptr);
}

static void test_headroom_bound() {
    const size_t mib = size_t(1) << 20;
    const size_t vals[] = { 0, 1, mib, 64 * mib, 300 * mib, 1700 * mib, 3400 * mib };
    for (size_t c : vals) {
        for (size_t t : vals) {
            for (size_t w : vals) {
                const size_t h = mtmd_on_demand_copy_headroom_bytes(c, t, w);
                CHECK(h >= c, "headroom covers the compute buffers");
                CHECK(h <= c + w, "headroom never exceeds a resident projector");
                CHECK(h == c + (t < w ? t : w), "headroom = compute + min(largest tensor, weights)");
                for (size_t d : vals) {
                    CHECK(mtmd_on_demand_copy_headroom_bytes(c + d, t, w) >= h, "monotonic in compute");
                    CHECK(mtmd_on_demand_copy_headroom_bytes(c, t + d, w) >= h, "monotonic in largest tensor");
                    CHECK(mtmd_on_demand_copy_headroom_bytes(c, t, w + d) >= h, "monotonic in weights");
                }
            }
        }
    }
    const size_t max_sz = std::numeric_limits<size_t>::max();
    CHECK(mtmd_on_demand_copy_headroom_bytes(max_sz - 10, 100, 100) == max_sz, "saturates on overflow");
}

// device memory accounting of the residency contract: every allocation is tracked, nothing may survive a cycle
struct fake_device {
    size_t used   = 0;
    int    allocs = 0;
    size_t peak   = 0;

    struct buffer {
        fake_device * dev  = nullptr;
        size_t        size = 0;

        buffer() = default;
        buffer(fake_device * d, size_t n) : dev(d), size(n) {
            dev->used += n;
            dev->allocs++;
            dev->peak = dev->used > dev->peak ? dev->used : dev->peak;
        }
        buffer(const buffer &) = delete;
        buffer & operator=(const buffer &) = delete;
        buffer(buffer && o) noexcept : dev(o.dev), size(o.size) { o.dev = nullptr; o.size = 0; }
        buffer & operator=(buffer && o) noexcept {
            reset();
            dev = o.dev; size = o.size; o.dev = nullptr; o.size = 0;
            return *this;
        }
        ~buffer() { reset(); }
        void reset() {
            if (dev) {
                dev->used -= size;
                dev->allocs--;
                dev = nullptr;
                size = 0;
            }
        }
    };
};

enum class residency { host_weights, lazy_gpu, resident };

// mirrors mtmd_context: weights (host or device) + scheduler compute buffers, released by a scope guard
struct fake_projector {
    fake_device & dev;
    residency     mode;
    size_t        weights;
    fake_device::buffer w_dev;
    fake_device::buffer compute;

    fake_projector(fake_device & d, residency m, size_t w) : dev(d), mode(m), weights(w) {
        if (mode != residency::host_weights) {
            w_dev = fake_device::buffer(&dev, weights);
        }
        compute = fake_device::buffer(&dev, 96 << 20); // warmup
        if (mode != residency::resident) {
            compute.reset();
        }
    }

    struct release_guard {
        fake_projector & p;
        ~release_guard() {
            if (p.mode != residency::resident) {
                p.compute.reset();
            }
        }
    };

    void encode(size_t workspace, bool fail) {
        release_guard g { *this };
        compute = fake_device::buffer(&dev, workspace);
        if (fail) {
            throw std::runtime_error("encode failed");
        }
    }
};

static void run_cycles(residency mode, int n_cycles, bool expect_idle_zero) {
    fake_device dev;
    const size_t weights = size_t(1700) << 20;
    std::unique_ptr<fake_projector> persistent;
    if (mode != residency::lazy_gpu) {
        persistent = std::make_unique<fake_projector>(dev, mode, weights);
    }
    if (expect_idle_zero) {
        CHECK(dev.used == 0 && dev.allocs == 0, "0 B device memory right after load");
    }
    int n_failed = 0;
    for (int i = 0; i < n_cycles; ++i) {
        const bool fail = i % 5 == 3;
        const size_t workspace = size_t(64 + 8 * (i % 7)) << 20;
        try {
            if (mode == residency::lazy_gpu) {
                // load for this encode, free right after, also when the encode throws
                fake_projector gpu(dev, mode, weights);
                gpu.encode(workspace, fail);
            } else {
                persistent->encode(workspace, fail);
            }
        } catch (const std::exception &) {
            n_failed++;
        }
        if (expect_idle_zero) {
            CHECK(dev.used == 0, "0 B device memory after every encode, failed or not");
            CHECK(dev.allocs == 0, "no device allocation survives an encode");
        }
    }
    CHECK(n_failed == n_cycles / 5 + (n_cycles % 5 > 3 ? 1 : 0), "every injected failure was raised");
    CHECK(dev.peak > 0, "the encodes did use device memory");
    if (!expect_idle_zero) {
        CHECK(dev.used > 0, "a resident projector keeps its device memory (the harness can tell the difference)");
    }
    persistent.reset();
    CHECK(dev.used == 0 && dev.allocs == 0, "everything is freed at teardown");
}

static void test_release_cycles() {
    run_cycles(residency::host_weights, 25, true);
    run_cycles(residency::lazy_gpu,     25, true);
    run_cycles(residency::resident,     25, false);
}

static ggml_backend_dev_t first_gpu() {
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        if (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_GPU) {
            return dev;
        }
    }
    return nullptr;
}

static int run_model_test(const char * model_path, const char * mmproj_path, const char * image_path) {
    ggml_backend_load_all();
    llama_backend_init();
    ggml_backend_dev_t gpu = first_gpu();
    if (gpu == nullptr) {
        std::printf("no GPU device, skipping the model test\n");
        llama_backend_free();
        return 0;
    }

    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    llama_model * model = llama_model_load_from_file(model_path, mp);
    CHECK(model != nullptr, "failed to load the text model");
    if (!model) {
        llama_backend_free();
        return 1;
    }

    mtmd_context_params p = mtmd_context_params_default();
    p.use_gpu       = true;
    p.device        = gpu;
    p.on_demand     = true;
    p.print_timings = false;
    mtmd_context * mctx = mtmd_init_from_file(mmproj_path, model, p);
    CHECK(mctx != nullptr, "failed to load the on-demand projector");
    if (mctx) {
        CHECK(mtmd_get_active_vram_bytes(mctx) == 0, "0 B device memory after load and warmup");
        for (int i = 0; i < 25; ++i) {
            auto res = mtmd_helper_bitmap_init_from_file(mctx, image_path, false, mtmd_helper_init_opt_default());
            mtmd::bitmap bmp(res.bitmap);
            CHECK(bmp.ptr != nullptr, "failed to load the image");
            if (!bmp.ptr) {
                break;
            }
            std::string prompt = std::string("Describe: ") + mtmd_default_marker();
            mtmd_input_text txt = { prompt.c_str(), prompt.size(), true, true };
            const mtmd_bitmap * bmps[1] = { bmp.ptr.get() };
            mtmd::input_chunks chunks(mtmd_input_chunks_init());
            CHECK(mtmd_tokenize(mctx, chunks.ptr.get(), &txt, bmps, 1) == 0, "mtmd_tokenize failed");
            for (size_t c = 0; c < chunks.size(); ++c) {
                if (mtmd_input_chunk_get_type(chunks[c]) == MTMD_INPUT_CHUNK_TYPE_IMAGE) {
                    CHECK(mtmd_encode_chunk(mctx, chunks[c]) == 0, "mtmd_encode_chunk failed");
                }
            }
            CHECK(mtmd_get_active_vram_bytes(mctx) == 0, "0 B device memory after every encode");
        }
        mtmd_free(mctx);
    }
    llama_model_free(model);
    llama_backend_free();
    return 0;
}

int main(int argc, char ** argv) {
    if (argc == 4) {
        run_model_test(argv[1], argv[2], argv[3]);
    } else {
        ggml_backend_load_all();
        test_arg_parsing();
        test_effective_modes();
        test_mtmd_api();
        test_headroom_bound();
        test_release_cycles();
    }
    if (g_failures > 0) {
        std::fprintf(stderr, "test-mmproj-ondemand: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("test-mmproj-ondemand: OK\n");
    return 0;
}
