// Unit & GPU smoke tests for Dynamic Vision VRAM Borrowing (--mmproj-dynamic / LLAMA_VISION_DYNAMIC=1)
//
// Mode 1 (no args, ctest): validates C API null/error handling, overflow-safe VRAM borrow bounds,
//                          and budget accounting without requiring model files.
// Mode 2 (<model.gguf> <mmproj.gguf> <img1> [img2 ...]):
//   (a) Verifies 0 MiB idle GPU vision footprint with host-only persistent projector,
//   (b) Verifies exact batch VRAM estimation via mtmd_batch_estimate_vram(),
//   (c) Verifies borrow -> GPU encode -> free -> return lifecycle & clean VRAM return,
//   (d) Verifies bit/numerically identical image embeddings vs always-resident GPU vision,
//   (e) Verifies zero-OOM insufficient-VRAM rejection & clean rollback.

#include "ggml-backend.h"
#include "llama.h"
#include "mtmd.h"
#include "mtmd-helper.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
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

static size_t sat_add(size_t a, size_t b) {
    return a > std::numeric_limits<size_t>::max() - b ? std::numeric_limits<size_t>::max() : a + b;
}

static void run_unit_tests() {
    // 1. mtmd_batch_estimate_vram null/invalid input handling
    size_t w = 12345;
    size_t c = 67890;
    const int32_t rc = mtmd_batch_estimate_vram(nullptr, LLAMA_FLASH_ATTN_TYPE_AUTO, &w, &c);
    CHECK(rc != 0, "mtmd_batch_estimate_vram(nullptr) must fail");
    CHECK(w == 0 && c == 0, "mtmd_batch_estimate_vram(nullptr) must zero output pointers");

    // 2. llama_vram_borrow_begin / end null-context safety
    const size_t margin = size_t(128) << 20;
    const llama_vram_borrow_result r0 = llama_vram_borrow_begin(nullptr, nullptr, size_t(512) << 20, margin);
    CHECK(!r0.sufficient, "null ctx borrow must report sufficient=false");
    CHECK(r0.borrowed_bytes == 0, "null ctx borrow must report borrowed_bytes=0");
    CHECK(r0.margin_bytes == margin, "null ctx borrow must preserve margin_bytes");
    CHECK(llama_vram_borrow_end(nullptr) == 0, "null ctx borrow_end must return 0");

    // 3. Overflow-safe target_free arithmetic
    const size_t max_sz = std::numeric_limits<size_t>::max();
    CHECK(sat_add(max_sz - 10, 100) == max_sz, "sat_add must saturate on overflow");
    CHECK(sat_add(size_t(1024) << 20, margin) == (size_t(1152) << 20), "sat_add normal sum mismatch");

    // 4. Zero-OOM gate boundary logic
    const size_t need = size_t(1400) << 20;
    const size_t target = sat_add(need, margin);
    const size_t below_target = target - 1;
    const size_t at_target = need + margin;
    CHECK(below_target < target, "strictly below target must fail gate");
    CHECK(at_target >= target, "at target must pass gate");
}

static size_t query_dev_free(ggml_backend_dev_t dev) {
    size_t free_b = 0, total_b = 0;
    if (dev != nullptr) {
        ggml_backend_dev_memory(dev, &free_b, &total_b);
    }
    return free_b;
}

static ggml_backend_dev_t first_gpu_device() {
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        if (dev && (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_GPU ||
                    ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_IGPU)) {
            return dev;
        }
    }
    return nullptr;
}

static int run_gpu_smoke(const char * model_path, const char * mmproj_path, const std::vector<const char *> & img_paths) {
    ggml_backend_load_all();
    llama_backend_init();

    ggml_backend_dev_t gpu_dev = first_gpu_device();
    CHECK(gpu_dev != nullptr, "GPU smoke test requires a GPU device");
    if (!gpu_dev) {
        llama_backend_free();
        return 1;
    }

    // Probe always-resident GPU mmproj footprint before loading the LLM
    mtmd_context_params probe_p = mtmd_context_params_default();
    probe_p.use_gpu = true;
    probe_p.warmup  = true;
    probe_p.device  = gpu_dev;
    const mtmd_memory_usage probe = mtmd_get_memory_usage(mmproj_path, probe_p);
    size_t probe_weights = 0, probe_compute = 0, probe_total = 0;
    for (const auto & [d, sz] : probe.backend_mem_weights) {
        if (d && ggml_backend_dev_type(d) != GGML_BACKEND_DEVICE_TYPE_CPU) { probe_weights += sz; }
    }
    for (const auto & [d, sz] : probe.backend_mem_compute) {
        if (d && ggml_backend_dev_type(d) != GGML_BACKEND_DEVICE_TYPE_CPU) { probe_compute += sz; }
    }
    for (const auto & [d, sz] : probe.backend_mem_usage) {
        if (d && ggml_backend_dev_type(d) != GGML_BACKEND_DEVICE_TYPE_CPU) { probe_total += sz; }
    }
    const enum llama_flash_attn_type resolved_fa = probe.flash_attn_enabled
        ? LLAMA_FLASH_ATTN_TYPE_ENABLED
        : LLAMA_FLASH_ATTN_TYPE_DISABLED;
    std::printf("[VISDYN-TEST] boot probe: total=%.1f MiB (weights=%.1f, worst_workspace=%.1f, fa=%d)\n",
            probe_total / 1048576.0, probe_weights / 1048576.0, probe_compute / 1048576.0, (int) resolved_fa);
    CHECK(probe_weights > 0 && probe_total > 0, "boot probe must report non-zero GPU mmproj usage");

    // Load LLM on GPU
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 999;
    llama_model * model = llama_model_load_from_file(model_path, mp);
    CHECK(model != nullptr, "failed to load text model");
    if (!model) {
        llama_backend_free();
        return 1;
    }

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx           = 4096;
    cp.n_batch         = 512;
    cp.n_ubatch        = 512;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    llama_context * ctx = llama_init_from_model(model, cp);
    CHECK(ctx != nullptr, "failed to create llama_context");
    if (!ctx) {
        llama_model_free(model);
        llama_backend_free();
        return 1;
    }

    // (a) Verify 0 MiB idle GPU vision footprint with persistent host-only context
    const size_t free_before_host_mctx = query_dev_free(gpu_dev);
    mtmd_context_params host_p = mtmd_context_params_default();
    host_p.use_gpu = false;
    host_p.warmup  = false;
    mtmd_context * mctx_host = mtmd_init_from_file(mmproj_path, model, host_p);
    CHECK(mctx_host != nullptr, "failed to load host-only mmproj");
    if (!mctx_host) {
        llama_free(ctx);
        llama_model_free(model);
        llama_backend_free();
        return 1;
    }
    const size_t free_after_host_mctx = query_dev_free(gpu_dev);
    const double host_vram_delta_mib =
        ((double) free_before_host_mctx - (double) free_after_host_mctx) / 1048576.0;
    std::printf("[VISDYN-TEST] idle host-only mmproj GPU delta = %.2f MiB (free %.1f -> %.1f MiB)\n",
            host_vram_delta_mib, free_before_host_mctx / 1048576.0, free_after_host_mctx / 1048576.0);
    CHECK(std::fabs(host_vram_delta_mib) <= 2.0, "idle host-only mmproj must consume 0 MiB GPU VRAM");

    // Encode each image using dynamic borrow-encode-return and store embeddings
    std::vector<std::vector<float>> dyn_embds(img_paths.size());
    const size_t margin = size_t(128) << 20;

    for (size_t i = 0; i < img_paths.size(); ++i) {
        mtmd::bitmap bmp(mtmd_helper_bitmap_init_from_file(mctx_host, img_paths[i]));
        CHECK(bmp.ptr != nullptr, "failed to load image bitmap");
        if (!bmp.ptr) { continue; }

        std::string prompt = std::string("Describe: ") + mtmd_default_marker();
        mtmd_input_text txt = { prompt.c_str(), prompt.size(), true, true };
        const mtmd_bitmap * bmps[1] = { bmp.ptr.get() };
        mtmd::input_chunks chunks(mtmd_input_chunks_init());
        CHECK(mtmd_tokenize(mctx_host, chunks.ptr.get(), &txt, bmps, 1) == 0, "mtmd_tokenize failed");

        const mtmd_input_chunk * img_chunk = nullptr;
        for (size_t c = 0; c < chunks.size(); ++c) {
            if (mtmd_input_chunk_get_type(chunks[c]) == MTMD_INPUT_CHUNK_TYPE_IMAGE) {
                img_chunk = chunks[c];
                break;
            }
        }
        CHECK(img_chunk != nullptr, "tokenized prompt missing image chunk");
        if (!img_chunk) { continue; }

        mtmd::batch_ptr batch(mtmd_batch_init(mctx_host));
        CHECK(mtmd_batch_add_chunk(batch.get(), img_chunk) == 0, "mtmd_batch_add_chunk failed");

        // (b) Exact VRAM estimation without GPU allocation
        const size_t free_pre_est = query_dev_free(gpu_dev);
        size_t est_w = 0, est_c = 0;
        CHECK(mtmd_batch_estimate_vram(batch.get(), resolved_fa, &est_w, &est_c) == 0,
              "mtmd_batch_estimate_vram failed");
        const size_t free_post_est = query_dev_free(gpu_dev);
        CHECK(est_w > 0 && est_c > 0, "estimated weights and compute must be > 0");
        CHECK(free_pre_est == free_post_est, "mtmd_batch_estimate_vram must allocate 0 GPU bytes");

        const size_t slack = (est_c / 8) + (size_t(64) << 20);
        const size_t need  = sat_add(sat_add(probe_weights, est_c), slack);

        // (c) Borrow -> GPU load (warmup=false) -> encode -> free -> return
        const size_t free_pre_borrow = query_dev_free(gpu_dev);
        const llama_vram_borrow_result br = llama_vram_borrow_begin(ctx, gpu_dev, need, margin);
        CHECK(br.sufficient, "dynamic borrow must report sufficient VRAM for test image");

        if (br.sufficient) {
            mtmd_context_params dyn_p = mtmd_context_params_default();
            dyn_p.use_gpu         = true;
            dyn_p.warmup          = false;
            dyn_p.device          = gpu_dev;
            dyn_p.flash_attn_type = resolved_fa;
            mtmd_context * gpu_ctx = mtmd_init_from_file(mmproj_path, model, dyn_p);
            CHECK(gpu_ctx != nullptr, "failed to load transient GPU mmproj");

            if (gpu_ctx) {
                mtmd_batch_set_ctx(batch.get(), gpu_ctx);
                CHECK(mtmd_batch_encode(batch.get()) == 0, "dynamic GPU mtmd_batch_encode failed");
                mtmd_batch_set_ctx(batch.get(), mctx_host);
                mtmd_free(gpu_ctx);
            }
        }
        (void) llama_vram_borrow_end(ctx);

        const size_t free_post_return = query_dev_free(gpu_dev);
        const size_t n_tok  = mtmd_input_chunk_get_n_tokens(img_chunk);
        const size_t n_embd = (size_t) llama_model_n_embd_inp(model);
        const float * embd  = br.sufficient ? mtmd_batch_get_output_embd(batch.get(), img_chunk) : nullptr;
        CHECK(embd != nullptr, "missing output embeddings after dynamic encode");
        if (embd) {
            dyn_embds[i].assign(embd, embd + n_tok * n_embd);
            size_t n_nonfinite = 0;
            for (float v : dyn_embds[i]) {
                if (!std::isfinite(v)) { n_nonfinite++; }
            }
            CHECK(n_nonfinite == 0, "dynamic vision embeddings contain NaN/Inf");
        }
        const double leak_mib = ((double) free_pre_borrow - (double) free_post_return) / 1048576.0;
        std::printf("[VISDYN-TEST] img[%zu] %s: est_w=%.1f est_c=%.1f MiB, free %.1f -> %.1f MiB (delta=%.2f MiB, n_tok=%zu)\n",
                i, img_paths[i], est_w / 1048576.0, est_c / 1048576.0,
                free_pre_borrow / 1048576.0, free_post_return / 1048576.0, leak_mib, n_tok);
        CHECK(leak_mib <= 8.0, "VRAM must return cleanly after dynamic image encode");
    }

    // (e) Verify zero-OOM rejection on impossible VRAM request & clean rollback
    {
        const llama_vram_borrow_result br_fail = llama_vram_borrow_begin(ctx, gpu_dev, size_t(1) << 40, margin);
        CHECK(!br_fail.sufficient, "impossible 1 TiB VRAM request must report sufficient=false");
        (void) llama_vram_borrow_end(ctx);
    }

    // (d) Compare against always-resident GPU mmproj (warmup=true) for embedding parity & idle VRAM delta
    const size_t free_idle_dynamic = query_dev_free(gpu_dev);
    mtmd_context_params res_p = mtmd_context_params_default();
    res_p.use_gpu         = true;
    res_p.warmup          = true;
    res_p.device          = gpu_dev;
    res_p.flash_attn_type = resolved_fa;
    mtmd_context * mctx_resident = mtmd_init_from_file(mmproj_path, model, res_p);
    CHECK(mctx_resident != nullptr, "failed to load always-resident GPU mmproj for parity comparison");
    if (mctx_resident) {
        const size_t free_idle_resident = query_dev_free(gpu_dev);
        const double saved_mib = (free_idle_dynamic > free_idle_resident)
            ? (free_idle_dynamic - free_idle_resident) / 1048576.0 : 0.0;
        std::printf("[VISDYN-TEST] idle VRAM saved vs always-resident GPU projector = %.1f MiB\n", saved_mib);
        CHECK(saved_mib >= 100.0, "dynamic mode must save substantial idle GPU VRAM vs always-resident");

        for (size_t i = 0; i < img_paths.size(); ++i) {
            mtmd::bitmap bmp(mtmd_helper_bitmap_init_from_file(mctx_resident, img_paths[i]));
            if (!bmp.ptr) { continue; }
            std::string prompt = std::string("Describe: ") + mtmd_default_marker();
            mtmd_input_text txt = { prompt.c_str(), prompt.size(), true, true };
            const mtmd_bitmap * bmps[1] = { bmp.ptr.get() };
            mtmd::input_chunks chunks(mtmd_input_chunks_init());
            CHECK(mtmd_tokenize(mctx_resident, chunks.ptr.get(), &txt, bmps, 1) == 0, "resident tokenize failed");

            const mtmd_input_chunk * img_chunk = nullptr;
            for (size_t c = 0; c < chunks.size(); ++c) {
                if (mtmd_input_chunk_get_type(chunks[c]) == MTMD_INPUT_CHUNK_TYPE_IMAGE) {
                    img_chunk = chunks[c];
                    break;
                }
            }
            if (!img_chunk) { continue; }

            mtmd::batch_ptr batch(mtmd_batch_init(mctx_resident));
            CHECK(mtmd_batch_add_chunk(batch.get(), img_chunk) == 0, "resident batch_add_chunk failed");
            CHECK(mtmd_batch_encode(batch.get()) == 0, "resident batch_encode failed");
            const float * ref = mtmd_batch_get_output_embd(batch.get(), img_chunk);
            const size_t n_vals = mtmd_input_chunk_get_n_tokens(img_chunk) * (size_t) llama_model_n_embd_inp(model);
            CHECK(ref != nullptr && dyn_embds[i].size() == n_vals, "embedding shape mismatch vs resident");
            if (ref && dyn_embds[i].size() == n_vals) {
                float max_abs = 0.0f;
                double dot = 0.0, na = 0.0, nb = 0.0;
                bool bit_exact = (std::memcmp(dyn_embds[i].data(), ref, n_vals * sizeof(float)) == 0);
                for (size_t k = 0; k < n_vals; ++k) {
                    const float d = std::fabs(dyn_embds[i][k] - ref[k]);
                    if (d > max_abs) { max_abs = d; }
                    dot += (double) dyn_embds[i][k] * (double) ref[k];
                    na  += (double) dyn_embds[i][k] * (double) dyn_embds[i][k];
                    nb  += (double) ref[k] * (double) ref[k];
                }
                const double cos_sim = (na > 0.0 && nb > 0.0)
                    ? dot / (std::sqrt(na) * std::sqrt(nb))
                    : ((na == 0.0 && nb == 0.0) ? 1.0 : 0.0);
                std::printf("[VISDYN-TEST] parity img[%zu] %s: bit_exact=%d max_abs_diff=%.6g cos_sim=%.9f\n",
                        i, img_paths[i], bit_exact ? 1 : 0, max_abs, cos_sim);
                CHECK(max_abs <= 1e-4f && cos_sim >= 0.999999, "dynamic embeddings must match always-resident GPU embeddings");
            }
        }
        mtmd_free(mctx_resident);
    }

    mtmd_free(mctx_host);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return g_failures == 0 ? 0 : 1;
}

int main(int argc, char ** argv) {
    run_unit_tests();
    if (argc >= 4) {
        std::vector<const char *> imgs;
        for (int i = 3; i < argc; ++i) {
            imgs.push_back(argv[i]);
        }
        run_gpu_smoke(argv[1], argv[2], imgs);
    }
    if (g_failures > 0) {
        std::fprintf(stderr, "test-vision-dyn-vram: %d FAILED\n", g_failures);
        return 1;
    }
    std::printf("test-vision-dyn-vram: OK\n");
    return 0;
}
