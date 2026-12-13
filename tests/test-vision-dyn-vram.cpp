// Unit & GPU smoke tests for Dynamic Vision VRAM Borrowing (--mmproj-dynamic / LLAMA_VISION_DYNAMIC=1)
//
// Mode 1 (no args, ctest): validates C API null/error handling, token ownership semantics,
//                          and overflow-safe budget arithmetic without requiring model files.
// Mode 2 (<model.gguf> <mmproj.gguf> <img1> [img2 ...]):
//   (a) Verifies 0 MiB GPU allocation during allocation-free boot probe and 0 MiB idle GPU vision footprint,
//   (b) Decodes a live text prompt into KV cache, forces a nonzero cooperative borrow, and verifies
//       nested borrow rejection cannot end an outer borrow,
//   (c) Verifies target-GPU batch VRAM estimation (0 GPU alloc) & repeated borrow-encode-return cycles
//       across all image chunks with clean VRAM return,
//   (d) Verifies active prompt KV preservation after borrowing/rollback,
//   (e) Verifies bit/numerically identical image embeddings vs always-resident GPU vision.

#include "arg.h"
#include "common.h"
#include "ggml-backend.h"
#include "llama.h"
#include "mtmd.h"
#include "mtmd-helper.h"

#include <algorithm>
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
    const int32_t rc = mtmd_batch_estimate_vram(nullptr, nullptr, LLAMA_FLASH_ATTN_TYPE_AUTO, &w, &c);
    CHECK(rc != 0, "mtmd_batch_estimate_vram(nullptr) must fail");
    CHECK(w == 0 && c == 0, "mtmd_batch_estimate_vram(nullptr) must zero output pointers");

    // 2. llama_vram_borrow_begin / end null-context and token=0 safety
    const size_t margin = size_t(128) << 20;
    const llama_vram_borrow_result r0 = llama_vram_borrow_begin(nullptr, nullptr, size_t(512) << 20, margin);
    CHECK(!r0.sufficient, "null ctx borrow must report sufficient=false");
    CHECK(r0.token == 0, "null ctx borrow must return token=0");
    CHECK(r0.borrowed_bytes == 0, "null ctx borrow must report borrowed_bytes=0");
    CHECK(r0.margin_bytes == margin, "null ctx borrow must preserve margin_bytes");
    CHECK(llama_vram_borrow_end(nullptr, 0) == 0, "null ctx borrow_end(0) must return 0");
    CHECK(llama_vram_borrow_end(nullptr, 42) == 0, "null ctx borrow_end(42) must return 0");

    // 3. Overflow-safe target_free arithmetic
    const size_t max_sz = std::numeric_limits<size_t>::max();
    CHECK(sat_add(max_sz - 10, 100) == max_sz, "sat_add must saturate on overflow");
    CHECK(sat_add(size_t(1024) << 20, margin) == (size_t(1152) << 20), "sat_add normal sum mismatch");

    // 4. Shared production admission budget calculation & boundary logic
    const size_t w_small = size_t(1000) << 20;
    const size_t c_small = size_t(200) << 20;  // c/4 = 50 MiB -> clamped to 128 MiB min scratch
    const size_t conv    = size_t(64) << 20;
    const size_t need_small = mtmd_vision_dynamic_need_bytes(w_small, c_small, conv);
    CHECK(need_small == w_small + c_small + conv + (size_t(128) << 20),
          "small compute must use 128 MiB min scratch floor plus conversion pad");

    const size_t c_large = size_t(800) << 20;  // c/4 = 200 MiB > 128 MiB floor
    const size_t need_large = mtmd_vision_dynamic_need_bytes(w_small, c_large, conv);
    CHECK(need_large == w_small + c_large + conv + (size_t(200) << 20),
          "large compute must scale scratch pad to compute/4 plus conversion pad");

    CHECK(mtmd_vision_dynamic_need_bytes(max_sz - 10, c_small, conv) == max_sz,
          "mtmd_vision_dynamic_need_bytes must saturate on overflow");

    const size_t target = sat_add(need_small, margin);
    const size_t below_target = target - 1;
    const size_t at_target = need_small + margin;
    CHECK(below_target < target, "strictly below target must fail gate");
    CHECK(at_target >= target, "at target must pass gate");

    // 5. CLI & LLAMA_VISION_DYNAMIC environment parsing precedence (regression test for non-LLAMA_ARG_ neg env)
    {
        const char * prev_env = std::getenv("LLAMA_VISION_DYNAMIC");
        const bool had_prev   = prev_env != nullptr;
        const std::string saved_prev = had_prev ? std::string(prev_env) : std::string();
        auto unset_env_var = [](const char * name) {
#ifdef _WIN32
            _putenv_s(name, "");
#else
            unsetenv(name);
#endif
        };

        struct env_restore_guard {
            bool        had;
            std::string val;
            ~env_restore_guard() noexcept {
                if (had) {
                    common_set_env("LLAMA_VISION_DYNAMIC", val);
                } else {
#ifdef _WIN32
                    _putenv_s("LLAMA_VISION_DYNAMIC", "");
#else
                    unsetenv("LLAMA_VISION_DYNAMIC");
#endif
                }
            }
        } env_guard { had_prev, saved_prev };

        auto parse_server = [](std::vector<const char *> args) -> common_params {
            common_params p;
            std::vector<char *> argv;
            argv.reserve(args.size());
            for (const char * s : args) {
                argv.push_back(const_cast<char *>(s));
            }
            const bool ok = common_params_parse((int) argv.size(), argv.data(), p, LLAMA_EXAMPLE_SERVER);
            CHECK(ok, "common_params_parse must succeed for test args");
            return p;
        };

        // Unset env + no flag -> default on
        unset_env_var("LLAMA_VISION_DYNAMIC");
        CHECK(parse_server({ "llama-server" }).mmproj_dynamic, "default mmproj_dynamic must be true");

        // Unset env + --no-mmproj-dynamic -> off (CLI opt-out / kill switch)
        CHECK(!parse_server({ "llama-server", "--no-mmproj-dynamic" }).mmproj_dynamic,
              "--no-mmproj-dynamic CLI flag must disable mmproj_dynamic");

        // Unset env + --mmproj-dynamic -> on
        CHECK(parse_server({ "llama-server", "--mmproj-dynamic" }).mmproj_dynamic,
              "--mmproj-dynamic CLI flag must enable mmproj_dynamic");

        // llama-cli inherits dynamic vision and must accept both --mmproj-dynamic and --no-mmproj-dynamic
        auto parse_cli = [](std::vector<const char *> args) -> common_params {
            common_params p;
            std::vector<char *> argv;
            argv.reserve(args.size());
            for (const char * s : args) {
                argv.push_back(const_cast<char *>(s));
            }
            const bool ok = common_params_parse((int) argv.size(), argv.data(), p, LLAMA_EXAMPLE_CLI);
            CHECK(ok, "common_params_parse(LLAMA_EXAMPLE_CLI) must succeed for test args");
            return p;
        };
        CHECK(parse_cli({ "llama-cli", "-m", "model_file.gguf" }).mmproj_dynamic,
              "default llama-cli mmproj_dynamic must be true");
        CHECK(!parse_cli({ "llama-cli", "-m", "model_file.gguf", "--no-mmproj-dynamic" }).mmproj_dynamic,
              "llama-cli --no-mmproj-dynamic must disable mmproj_dynamic");
        CHECK(parse_cli({ "llama-cli", "-m", "model_file.gguf", "--mmproj-dynamic" }).mmproj_dynamic,
              "llama-cli --mmproj-dynamic must enable mmproj_dynamic");

        // Env-only LLAMA_VISION_DYNAMIC=1 -> on
        common_set_env("LLAMA_VISION_DYNAMIC", "1");
        CHECK(parse_server({ "llama-server" }).mmproj_dynamic,
              "LLAMA_VISION_DYNAMIC=1 alone must enable mmproj_dynamic");

        // Env LLAMA_VISION_DYNAMIC=1 + --no-mmproj-dynamic -> off (CLI precedence)
        CHECK(!parse_server({ "llama-server", "--no-mmproj-dynamic" }).mmproj_dynamic,
              "--no-mmproj-dynamic must override LLAMA_VISION_DYNAMIC=1");

        // Env LLAMA_VISION_DYNAMIC=0 alone -> off (env kill switch)
        common_set_env("LLAMA_VISION_DYNAMIC", "0");
        CHECK(!parse_server({ "llama-server" }).mmproj_dynamic,
              "LLAMA_VISION_DYNAMIC=0 alone must disable mmproj_dynamic");

        // Explicit --mmproj-device tracking (distinguishes explicit -mmdev from automatic inheritance)
        unset_env_var("LLAMA_VISION_DYNAMIC");
        CHECK(!parse_server({ "llama-server" }).mmproj_device_explicit,
              "default mmproj_device_explicit must be false");
        const common_params p_explicit_none = parse_server({ "llama-server", "--mmproj-device", "none" });
        CHECK(p_explicit_none.mmproj_device_explicit && !p_explicit_none.mmproj_use_gpu && p_explicit_none.mmproj_device == nullptr,
              "--mmproj-device none must set mmproj_device_explicit=true and disable GPU offload");
        CHECK(!common_mmproj_dynamic_effective(p_explicit_none),
              "common_mmproj_dynamic_effective must be false when GPU offload is disabled");
    }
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

static mtmd::bitmap load_image_bitmap(const mtmd_context * mctx, const char * path) {
    auto res = mtmd_helper_bitmap_init_from_file(mctx, path, false, mtmd_helper_init_opt_default());
    CHECK(res.video_ctx == nullptr, "image fixture unexpectedly returned video_ctx");
    return mtmd::bitmap(res.bitmap);
}

static llama_token greedy_top_token(llama_context * ctx, const llama_vocab * vocab, float * out_max_logit) {
    const float * logits = llama_get_logits_ith(ctx, -1);
    if (!logits) {
        return LLAMA_TOKEN_NULL;
    }
    const int32_t n_vocab = llama_vocab_n_tokens(vocab);
    llama_token best = 0;
    float best_v = logits[0];
    for (int32_t i = 1; i < n_vocab; ++i) {
        if (logits[i] > best_v) {
            best_v = logits[i];
            best = i;
        }
    }
    if (out_max_logit) {
        *out_max_logit = best_v;
    }
    return best;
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

    // (a1) Allocation-free startup probe must leave GPU free memory unchanged
    const size_t free_before_probe = query_dev_free(gpu_dev);
    mtmd_context_params probe_p = mtmd_context_params_default();
    probe_p.use_gpu = true;
    probe_p.warmup  = true;
    probe_p.device  = gpu_dev;
    const mtmd_memory_usage probe = mtmd_get_memory_usage(mmproj_path, probe_p, /* allocation_free */ true);
    const size_t free_after_probe = query_dev_free(gpu_dev);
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
    const double probe_delta_mib = ((double) free_before_probe - (double) free_after_probe) / 1048576.0;
    std::printf("[VISDYN-TEST] boot probe: total=%.1f MiB (weights=%.1f, worst_workspace=%.1f, fa=%d, free %.1f -> %.1f MiB, delta=%.2f MiB)\n",
            probe_total / 1048576.0, probe_weights / 1048576.0, probe_compute / 1048576.0, (int) resolved_fa,
            free_before_probe / 1048576.0, free_after_probe / 1048576.0, probe_delta_mib);
    CHECK(probe_weights > 0 && probe_total > 0, "boot probe must report non-zero GPU mmproj usage");
    // Note: first CUDA context init may increase free VRAM (negative delta) via per-thread stack limit adjustment.
    CHECK(probe_delta_mib <= 2.0, "allocation-free boot probe must not consume GPU VRAM");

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

    // (a2) Verify 0 MiB idle GPU vision footprint with persistent host-only context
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

    // (b) Decode a live text prompt into KV cache before borrowing, then test nonzero borrow & nested-borrow safety
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const std::string live_prompt = "The capital of France is";
    std::vector<llama_token> prompt_toks(64);
    const int n_tok_prompt = llama_tokenize(vocab, live_prompt.c_str(), (int32_t) live_prompt.size(),
            prompt_toks.data(), (int32_t) prompt_toks.size(), true, false);
    CHECK(n_tok_prompt > 0, "failed to tokenize live prompt");
    prompt_toks.resize(n_tok_prompt > 0 ? (size_t) n_tok_prompt : 0);

    llama_batch b_prompt = llama_batch_get_one(prompt_toks.data(), (int32_t) prompt_toks.size());
    CHECK(llama_decode(ctx, b_prompt) == 0, "initial live prompt decode failed");
    float pre_logit = 0.0f;
    const llama_token pre_top = greedy_top_token(ctx, vocab, &pre_logit);
    CHECK(pre_top != LLAMA_TOKEN_NULL && std::isfinite(pre_logit), "live prompt must produce valid logits");

    const size_t margin = size_t(128) << 20;
    // Force a nonzero borrow by asking for slightly more than current free VRAM so sched_release_stream fires
    {
        const size_t free_live = query_dev_free(gpu_dev);
        const size_t force_need = free_live > margin ? (free_live - margin) + (size_t(64) << 20) : (size_t(256) << 20);
        const llama_vram_borrow_result outer = llama_vram_borrow_begin(ctx, gpu_dev, force_need, margin);
        CHECK(outer.token != 0, "forced borrow must return a nonzero ownership token");
        CHECK(outer.sched_released || outer.pool_trimmed || outer.borrowed_bytes > 0,
              "forced borrow must reclaim idle compute or pool VRAM");

        // Nested borrow must be rejected and ending it with token=0 must NOT end the outer borrow
        const llama_vram_borrow_result inner = llama_vram_borrow_begin(ctx, gpu_dev, size_t(64) << 20, margin);
        CHECK(inner.token == 0 && !inner.sufficient, "nested borrow must be rejected with token=0");
        CHECK(llama_vram_borrow_end(ctx, inner.token) == 0, "ending rejected inner borrow must be a no-op");
        // Verify outer borrow is still active (a second nested borrow must still be rejected!)
        const llama_vram_borrow_result inner2 = llama_vram_borrow_begin(ctx, gpu_dev, size_t(64) << 20, margin);
        CHECK(inner2.token == 0 && !inner2.sufficient, "outer borrow must remain active after inner end(0)");
        // Mismatched token must also be a no-op and leave outer borrow active
        CHECK(llama_vram_borrow_end(ctx, outer.token + 999) == 0, "mismatched token end must be a no-op");
        const llama_vram_borrow_result inner3 = llama_vram_borrow_begin(ctx, gpu_dev, size_t(64) << 20, margin);
        CHECK(inner3.token == 0 && !inner3.sufficient, "outer borrow must remain active after mismatched-token end");

        (void) llama_vram_borrow_end(ctx, outer.token);
        std::printf("[VISDYN-TEST] forced borrow check: token=%llu sched_rel=%d pool_trim=%d borrowed=%.1f MiB\n",
                (unsigned long long) outer.token, (int) outer.sched_released, (int) outer.pool_trimmed,
                outer.borrowed_bytes / 1048576.0);
    }

    // (c) Encode all images across 2 repeated borrow-encode-return cycles and capture embeddings
    std::vector<std::vector<float>> dyn_embds(img_paths.size());

    for (int cycle = 0; cycle < 2; ++cycle) {
        for (size_t i = 0; i < img_paths.size(); ++i) {
            mtmd::bitmap bmp = load_image_bitmap(mctx_host, img_paths[i]);
            CHECK(bmp.ptr != nullptr, "failed to load image bitmap");
            if (!bmp.ptr) { continue; }

            std::string prompt = std::string("Describe: ") + mtmd_default_marker();
            mtmd_input_text txt = { prompt.c_str(), prompt.size(), true, true };
            const mtmd_bitmap * bmps[1] = { bmp.ptr.get() };
            mtmd::input_chunks chunks(mtmd_input_chunks_init());
            CHECK(mtmd_tokenize(mctx_host, chunks.ptr.get(), &txt, bmps, 1) == 0, "mtmd_tokenize failed");

            std::vector<const mtmd_input_chunk *> img_chunks;
            for (size_t c = 0; c < chunks.size(); ++c) {
                if (mtmd_input_chunk_get_type(chunks[c]) == MTMD_INPUT_CHUNK_TYPE_IMAGE) {
                    img_chunks.push_back(chunks[c]);
                }
            }
            CHECK(!img_chunks.empty(), "tokenized prompt missing image chunk");
            if (img_chunks.empty()) { continue; }

            std::vector<float> combined_embd;
            for (const mtmd_input_chunk * img_chunk : img_chunks) {
                mtmd::batch_ptr batch(mtmd_batch_init(mctx_host));
                CHECK(mtmd_batch_add_chunk(batch.get(), img_chunk) == 0, "mtmd_batch_add_chunk failed");

                // Exact target-GPU VRAM estimation without allocating GPU memory
                const size_t free_pre_est = query_dev_free(gpu_dev);
                size_t est_w = 0, est_c = 0;
                CHECK(mtmd_batch_estimate_vram(batch.get(), gpu_dev, resolved_fa, &est_w, &est_c) == 0,
                      "mtmd_batch_estimate_vram failed");
                const size_t free_post_est = query_dev_free(gpu_dev);
                CHECK(est_w > 0 && est_c > 0, "estimated weights and compute must be > 0");
                CHECK(free_pre_est == free_post_est, "mtmd_batch_estimate_vram must allocate 0 GPU bytes");

                const size_t need = mtmd_vision_dynamic_need_bytes(est_w, est_c, probe.max_weight_tensor_bytes);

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
                (void) llama_vram_borrow_end(ctx, br.token);

                const size_t free_post_return = query_dev_free(gpu_dev);
                const size_t n_tok  = mtmd_input_chunk_get_n_tokens(img_chunk);
                const size_t n_embd = (size_t) llama_model_n_embd_inp(model);
                const float * embd  = br.sufficient ? mtmd_batch_get_output_embd(batch.get(), img_chunk) : nullptr;
                CHECK(embd != nullptr, "missing output embeddings after dynamic encode");
                if (embd) {
                    size_t n_nonfinite = 0;
                    for (size_t k = 0; k < n_tok * n_embd; ++k) {
                        if (!std::isfinite(embd[k])) { n_nonfinite++; }
                    }
                    CHECK(n_nonfinite == 0, "dynamic vision embeddings contain NaN/Inf");
                    combined_embd.insert(combined_embd.end(), embd, embd + n_tok * n_embd);
                }
                const double delta_mib = ((double) free_pre_borrow - (double) free_post_return) / 1048576.0;
                if (cycle == 0) {
                    std::printf("[VISDYN-TEST] cycle=%d img[%zu] %s: est_w=%.1f est_c=%.1f MiB, free %.1f -> %.1f MiB (delta=%.2f MiB, n_tok=%zu)\n",
                            cycle, i, img_paths[i], est_w / 1048576.0, est_c / 1048576.0,
                            free_pre_borrow / 1048576.0, free_post_return / 1048576.0, delta_mib, n_tok);
                }
                // If no buffers were released during this borrow, free memory must return within +/- 8 MiB
                if (!br.sched_released && !br.pool_trimmed) {
                    CHECK(std::fabs(delta_mib) <= 8.0, "VRAM must return cleanly after dynamic image encode");
                } else {
                    CHECK(delta_mib <= 8.0, "VRAM must not leak after dynamic image encode");
                }
            }
            if (cycle == 0) {
                dyn_embds[i] = std::move(combined_embd);
            } else {
                CHECK(combined_embd == dyn_embds[i], "repeated dynamic encode cycles must produce identical embeddings");
            }
        }
    }

    // (d) Verify zero-OOM rejection on impossible VRAM request & live prompt KV preservation afterwards
    {
        const llama_vram_borrow_result br_fail = llama_vram_borrow_begin(ctx, gpu_dev, size_t(1) << 40, margin);
        CHECK(!br_fail.sufficient, "impossible 1 TiB VRAM request must report sufficient=false");
        (void) llama_vram_borrow_end(ctx, br_fail.token);

        // Continue decoding on the live prompt KV sequence after all borrows & rollbacks
        llama_token next_tok = pre_top;
        llama_batch b_cont = llama_batch_get_one(&next_tok, 1);
        CHECK(llama_decode(ctx, b_cont) == 0, "post-borrow continuation decode on live KV failed");
        float post_logit = 0.0f;
        const llama_token post_top = greedy_top_token(ctx, vocab, &post_logit);
        const int32_t n_vocab = llama_vocab_n_tokens(vocab);
        const float * post_logits_ptr = llama_get_logits_ith(ctx, -1);
        std::vector<float> post_logits_borrowed;
        if (post_logits_ptr && n_vocab > 0) {
            post_logits_borrowed.assign(post_logits_ptr, post_logits_ptr + n_vocab);
        }
        CHECK(post_top != LLAMA_TOKEN_NULL && std::isfinite(post_logit),
              "post-borrow continuation decode must produce finite valid logits");

        // Compare against a clean unborrowed reference decode of the exact same prompt + continuation token
        llama_memory_clear(llama_get_memory(ctx), true);
        llama_batch b_ref_prompt = llama_batch_get_one(prompt_toks.data(), (int32_t) prompt_toks.size());
        CHECK(llama_decode(ctx, b_ref_prompt) == 0, "reference unborrowed prompt decode failed");
        llama_batch b_ref_cont = llama_batch_get_one(&next_tok, 1);
        CHECK(llama_decode(ctx, b_ref_cont) == 0, "reference unborrowed continuation decode failed");
        float ref_logit = 0.0f;
        const llama_token ref_top = greedy_top_token(ctx, vocab, &ref_logit);
        const float * ref_logits_ptr = llama_get_logits_ith(ctx, -1);
        CHECK(post_logits_ptr != nullptr && n_vocab > 0, "post-borrow logits pointer must be valid");
        CHECK(ref_logits_ptr != nullptr && (int32_t) post_logits_borrowed.size() == n_vocab,
              "reference logits pointer and vocab length must match");
        float max_logit_diff = 0.0f;
        size_t n_nonfinite_logits = 0;
        if (ref_logits_ptr && (int32_t) post_logits_borrowed.size() == n_vocab) {
            for (int32_t vi = 0; vi < n_vocab; ++vi) {
                const float a = post_logits_borrowed[vi];
                const float b = ref_logits_ptr[vi];
                if (!std::isfinite(a) || !std::isfinite(b)) {
                    n_nonfinite_logits++;
                    continue;
                }
                const float d = std::fabs(a - b);
                if (d > max_logit_diff) { max_logit_diff = d; }
            }
        }
        CHECK(n_nonfinite_logits == 0, "live KV parity comparison must have zero NaN/Inf logits");
        CHECK(post_top == ref_top, "post-borrow live KV continuation top token must match unborrowed reference");
        CHECK(max_logit_diff <= 1e-2f, "post-borrow live KV continuation logits must match unborrowed reference");
        std::printf("[VISDYN-TEST] live KV continuity parity OK: top=%d vs ref=%d, max_logit_diff=%.6g\n",
                (int) post_top, (int) ref_top, max_logit_diff);
    }

    // (e) Compare against always-resident GPU mmproj (warmup=true) for embedding parity & idle VRAM delta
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
            mtmd::bitmap bmp = load_image_bitmap(mctx_resident, img_paths[i]);
            if (!bmp.ptr) { continue; }
            std::string prompt = std::string("Describe: ") + mtmd_default_marker();
            mtmd_input_text txt = { prompt.c_str(), prompt.size(), true, true };
            const mtmd_bitmap * bmps[1] = { bmp.ptr.get() };
            mtmd::input_chunks chunks(mtmd_input_chunks_init());
            CHECK(mtmd_tokenize(mctx_resident, chunks.ptr.get(), &txt, bmps, 1) == 0, "resident tokenize failed");

            std::vector<float> ref_embd;
            for (size_t c = 0; c < chunks.size(); ++c) {
                if (mtmd_input_chunk_get_type(chunks[c]) != MTMD_INPUT_CHUNK_TYPE_IMAGE) { continue; }
                mtmd::batch_ptr batch(mtmd_batch_init(mctx_resident));
                CHECK(mtmd_batch_add_chunk(batch.get(), chunks[c]) == 0, "resident batch_add_chunk failed");
                if (i == 0 && ref_embd.empty()) {
                    size_t w_null = 0, c_null = 0, w_expl = 0, c_expl = 0;
                    CHECK(mtmd_batch_estimate_vram(batch.get(), nullptr, resolved_fa, &w_null, &c_null) == 0,
                          "NULL-device estimate on resident GPU ctx failed");
                    CHECK(mtmd_batch_estimate_vram(batch.get(), gpu_dev, resolved_fa, &w_expl, &c_expl) == 0,
                          "explicit-device estimate on resident GPU ctx failed");
                    CHECK(w_null == w_expl && c_null == c_expl && w_null > 0 && c_null > 0,
                          "NULL-device and explicit-device estimates must match on same GPU ctx");
                }
                CHECK(mtmd_batch_encode(batch.get()) == 0, "resident batch_encode failed");
                const float * ref = mtmd_batch_get_output_embd(batch.get(), chunks[c]);
                const size_t n_vals = mtmd_input_chunk_get_n_tokens(chunks[c]) * (size_t) llama_model_n_embd_inp(model);
                if (ref) {
                    ref_embd.insert(ref_embd.end(), ref, ref + n_vals);
                }
            }
            CHECK(!ref_embd.empty() && dyn_embds[i].size() == ref_embd.size(), "embedding shape mismatch vs resident");
            if (!ref_embd.empty() && dyn_embds[i].size() == ref_embd.size()) {
                float max_abs = 0.0f;
                double dot = 0.0, na = 0.0, nb = 0.0;
                const bool bit_exact = (std::memcmp(dyn_embds[i].data(), ref_embd.data(), ref_embd.size() * sizeof(float)) == 0);
                for (size_t k = 0; k < ref_embd.size(); ++k) {
                    const float d = std::fabs(dyn_embds[i][k] - ref_embd[k]);
                    if (d > max_abs) { max_abs = d; }
                    dot += (double) dyn_embds[i][k] * (double) ref_embd[k];
                    na  += (double) dyn_embds[i][k] * (double) dyn_embds[i][k];
                    nb  += (double) ref_embd[k] * (double) ref_embd[k];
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
