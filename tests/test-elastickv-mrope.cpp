// Regression test for GH #282:
// [ELASTICKV] CUDA illegal memory access in multi-image M-RoPE chats when physical KV cell count
// crosses a mapped 16,384-token VMM step boundary while 1D temporal pos[0] is still behind it.
//
// Exercises real llama_context + llama_kv_cache + CUDA VMM elastic pools on a synthetic 2-layer
// Qwen2-VL (M-RoPE) model across:
//   1. Single-slot 2D M-RoPE multi-image prompt crossing 16,384 physical cells while pos[0] < 16,384,
//      including SJ-KVaRN sealing past Step 1 (128 groups -> 16,512 cells), post-vision decode,
//      idle compression, and clean shrink after seq_rm reset.
//   2. Single-slot 3D/video M-RoPE multi-step crossing (step = 4,096) where physical cells run >4 steps
//      ahead of pos[0], verifying both multi-step expansion and that live sealed groups are never shrunk.
//   3. Multi-slot paged [ELASTICKV-MU] (n_seq_max = 2) with multi-image M-RoPE crossing 16,384 physical
//      cells while per-slot pos[0] < 16,384.

#include "ggml.h"
#include "ggml-backend.h"
#include "gguf.h"
#include "llama.h"

#include "../src/llama-arch.h"
#include "../src/llama-context.h"
#include "../src/llama-kv-cache.h"
#include "../src/llama-model.h"
#include "../src/llama-vmm-pool.h"
#include "test-kv-writer.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

static constexpr uint32_t k_n_vocab  = 64;
static constexpr uint32_t k_head_dim = 256;
static constexpr uint32_t k_n_embd   = 2 * k_head_dim; // 2 heads * 256 = 512
static constexpr uint32_t k_n_layer  = 2;

static void set_env_var(const char * name, const char * val) {
#ifdef _WIN32
    _putenv_s(name, val ? val : "");
#else
    if (val == nullptr) {
        unsetenv(name);
    } else {
        setenv(name, val, 1);
    }
#endif
}

static void require(bool cond, const std::string & msg) {
    if (!cond) {
        throw std::runtime_error(msg);
    }
}

static void fill_tensor_data(ggml_tensor * tensor, void * /*userdata*/) {
    std::mt19937 gen((uint32_t) std::hash<std::string>()(tensor->name));
    std::normal_distribution<float> dis(0.0f, 0.05f);
    GGML_ASSERT(tensor->type == GGML_TYPE_F32);
    std::vector<float> tmp(ggml_nelements(tensor));
    for (auto & v : tmp) {
        v = dis(gen);
    }
    ggml_backend_tensor_set(tensor, tmp.data(), 0, ggml_nbytes(tensor));
}

static llama_model * make_mrope_model(bool use_gpu) {
    gguf_context * meta = gguf_init_empty();
    {
        test_kv_writer ms(LLM_ARCH_QWEN2VL, meta);
        ms.add_kv(LLM_KV_GENERAL_ARCHITECTURE,        llm_arch_name(LLM_ARCH_QWEN2VL));
        ms.add_kv(LLM_KV_VOCAB_SIZE,                  k_n_vocab);
        ms.add_kv(LLM_KV_CONTEXT_LENGTH,              uint32_t(65536));
        ms.add_kv(LLM_KV_EMBEDDING_LENGTH,            k_n_embd);
        ms.add_kv(LLM_KV_BLOCK_COUNT,                 k_n_layer);
        ms.add_kv(LLM_KV_FEED_FORWARD_LENGTH,         uint32_t(256));
        ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT,        uint32_t(2));
        ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT_KV,     uint32_t(2));
        ms.add_kv(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, 1e-5f);
        const int32_t sections[4] = { 32, 48, 48, 0 }; // M-RoPE: time, y, x
        gguf_set_arr_data(meta, (std::string(llm_arch_name(LLM_ARCH_QWEN2VL)) + ".rope.dimension_sections").c_str(),
                GGUF_TYPE_INT32, sections, 4);
        std::vector<std::string> tokens(k_n_vocab);
        for (uint32_t i = 0; i < k_n_vocab; ++i) {
            tokens[i] = "tok_" + std::to_string(i);
        }
        ms.add_kv(LLM_KV_TOKENIZER_MODEL,  "test");
        ms.add_kv(LLM_KV_TOKENIZER_LIST,   tokens);
        ms.add_kv(LLM_KV_TOKENIZER_SCORES, std::vector<float>(k_n_vocab, 0.0f));
    }

    llama_model_params mp = llama_model_default_params();
    ggml_backend_dev_t no_devices[] = { nullptr };
    if (use_gpu) {
        mp.n_gpu_layers = 99;
    } else {
        mp.devices = no_devices;
    }
    llama_model * model = llama_model_init_from_user(meta, fill_tensor_data, nullptr, mp);
    gguf_free(meta);
    return model;
}

static llama_context * make_sj_ctx(llama_model * model, uint32_t n_ctx, uint32_t n_seq_max) {
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx                = n_ctx;
    cp.n_batch              = 512;
    cp.n_ubatch             = 512;
    cp.n_seq_max            = n_seq_max;
    cp.n_parallel           = n_seq_max;
    cp.kv_unified           = n_seq_max > 1;
    cp.n_threads            = 4;
    cp.n_threads_batch      = 4;
    cp.flash_attn_type      = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp.sj_kvarn_bits_k      = 4;
    cp.sj_kvarn_bits_v      = 4;
    cp.sj_kvarn_body_type   = GGML_TYPE_F32;
    cp.sj_kvarn_staging_type = GGML_TYPE_Q8_0;
    cp.sj_kvarn_sink_type   = GGML_TYPE_F16;
    cp.sj_kvarn_sink        = 128;
    cp.sj_kvarn_tail        = 256;
    cp.sj_kvarn_tail_max    = 512;
    cp.sj_kvarn_flush_chunk = 0;
    return llama_init_from_model(model, cp);
}

static llama_kv_cache * cache_of(llama_context * ctx) {
    auto * kv = dynamic_cast<llama_kv_cache *>(llama_get_memory(ctx));
    require(kv != nullptr, "expected llama_kv_cache");
    return kv;
}

static void decode_text(llama_context * ctx, llama_pos from, llama_pos to, int width, llama_seq_id seq = 0) {
    for (llama_pos p = from; p < to; ) {
        const int n = std::min<int>(width, (int) (to - p));
        llama_batch batch = llama_batch_init(n, 0, 1);
        batch.n_tokens = n;
        for (int j = 0; j < n; ++j) {
            batch.token[j]     = (llama_token) (((p + j) * 17 + seq * 7 + 3) % k_n_vocab);
            batch.pos[j]       = p + j;
            batch.n_seq_id[j]  = 1;
            batch.seq_id[j][0] = seq;
            batch.logits[j]    = (j + 1 == n) ? 1 : 0;
        }
        const int rc = llama_decode(ctx, batch);
        llama_batch_free(batch);
        require(rc == 0, "text llama_decode failed (rc=" + std::to_string(rc) + ", pos=" + std::to_string(p) + ")");
        const float * logits = llama_get_logits_ith(ctx, -1);
        require(logits != nullptr, "logits missing after text decode");
        for (uint32_t v = 0; v < k_n_vocab; ++v) {
            require(std::isfinite(logits[v]), "non-finite logit after text decode");
        }
        p += n;
    }
}

static void decode_mrope_image(
        llama_context * ctx,
        llama_pos       p0,
        int             nx,
        int             ny,
        int             width,
        int             salt,
        llama_seq_id    seq = 0) {
    const int n = nx * ny;
    std::vector<float> embd((size_t) n * k_n_embd);
    std::mt19937 gen((uint32_t) (salt * 131 + seq * 31 + 1));
    std::normal_distribution<float> dis(0.0f, 0.05f);
    for (auto & v : embd) {
        v = dis(gen);
    }
    for (int i0 = 0; i0 < n; i0 += width) {
        const int m = std::min(width, n - i0);
        std::vector<llama_pos>      pos((size_t) 4 * m);
        std::vector<int32_t>        n_seq_id(m, 1);
        llama_seq_id                s = seq;
        std::vector<llama_seq_id *> seq_id(m, &s);
        std::vector<int8_t>         logits(m, 0);
        for (int j = 0; j < m; ++j) {
            const int i = i0 + j;
            pos[j]         = p0;            // 1D temporal coordinate shared across image tokens
            pos[j + m]     = p0 + i / nx;   // y coordinate
            pos[j + 2 * m] = p0 + i % nx;   // x coordinate
            pos[j + 3 * m] = 0;
        }
        llama_batch batch = {
            m,
            nullptr,
            embd.data() + (size_t) i0 * k_n_embd,
            pos.data(),
            n_seq_id.data(),
            seq_id.data(),
            logits.data(),
        };
        const int rc = llama_decode(ctx, batch);
        require(rc == 0, "image llama_decode failed (rc=" + std::to_string(rc) + ", p0=" + std::to_string(p0) + ")");
    }
}

static bool has_cuda_vmm_device() {
    const size_t n_dev = ggml_backend_dev_count();
    for (size_t i = 0; i < n_dev; ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        if (dev && ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_GPU) {
            if (llama_vmm_elastic_buft(dev) != nullptr) {
                return true;
            }
        }
    }
    return false;
}

// Test 1: Single-slot 2D M-RoPE multi-image prompt crossing 16,384 physical KV cells while pos[0] < 16,384.
static void test_single_slot_2d_mrope_16k(llama_model * model) {
    set_env_var("LLAMA_ELASTIC_KV", "1");
    set_env_var("LLAMA_ELASTIC_KV_MGPU", "1");
    set_env_var("LLAMA_KV_MOE_LEND", "1");
    set_env_var("LLAMA_KV_MOE_LEND_STEP", "16384");
    set_env_var("LLAMA_ELASTIC_KV_STEP", "16384");
    set_env_var("LLAMA_ELASTIC_KV_MU", nullptr);
    set_env_var("LLAMA_ELASTIC_KV_KEEP_MIB", nullptr);

    llama_context * ctx = make_sj_ctx(model, /*n_ctx=*/40960, /*n_seq_max=*/1);
    require(ctx != nullptr, "test 1: failed to create single-slot context");
    try {
        llama_kv_cache * kv = cache_of(ctx);
        require(kv->is_sj_kvarn(), "test 1: expected SJ-KVaRN cache");
        require(kv->elastic_on(), "test 1: expected elastic KV VMM active");
        require(!kv->elastic_paged(), "test 1: expected single-stream non-paged elastic KV");

        // Trigger elastic_kv_prepare() with 1 initial token so groups past Step 1 (128 groups = 16,384 cells)
        // are physically unmapped in CUDA VMM (dense models map all groups at boot and shrink on first prepare).
        decode_text(ctx, 0, 1, 1, /*seq=*/0);
        require(kv->elastic_groups() == 128u,
                "test 1: expected 128 groups (16,384-token Step 1) mapped after initial prepare, got " +
                std::to_string(kv->elastic_groups()));

        // 30 images of 24x24 = 576 tokens each + 8 text tokens each => 1 + 17,520 = 17,521 physical cells
        // (> 16,512 Step 1 ceiling), while 1D temporal pos[0] only reaches 1 + 30 * (24 + 8) - 1 = 960 (<< 16,384).
        llama_pos pos_cur = 1;
        const int nx = 24, ny = 24;
        for (int img = 0; img < 30; ++img) {
            decode_mrope_image(ctx, pos_cur, nx, ny, 512, img + 1, /*seq=*/0);
            pos_cur += nx;
            decode_text(ctx, pos_cur, pos_cur + 8, 512, /*seq=*/0);
            pos_cur += 8;
        }

        const uint32_t  cells_used = kv->get_cells(0).used_max_p1();
        const llama_pos pos_max    = llama_memory_seq_pos_max(llama_get_memory(ctx), 0);
        const uint32_t  sealed_end = kv->get_sj_kvarn_sealed_end();
        const uint32_t  mapped_g   = kv->elastic_groups();

        require(cells_used == 1u + 30u * (576u + 8u), "test 1: unexpected physical cell count " + std::to_string(cells_used));
        require(cells_used > 16512u, "test 1: physical cells must cross 16,512 (Step 1 ceiling)");
        require(pos_max < 16384, "test 1: 1D temporal pos[0] must remain < 16,384 (got " + std::to_string(pos_max) + ")");
        require(sealed_end > 16512u, "test 1: SJ-KVaRN must seal past Step 1 ceiling (sealed_end=" + std::to_string(sealed_end) + ")");
        require(mapped_g >= 256u, "test 1: elastic KV failed to map Step 2 (>=256 groups), mapped=" + std::to_string(mapped_g));

        // Continue post-vision single-token generation + idle seal across the boundary.
        for (int step = 0; step < 16; ++step) {
            decode_text(ctx, pos_cur, pos_cur + 1, 1, /*seq=*/0);
            pos_cur += 1;
        }
        require(llama_sj_kvarn_compress_idle(ctx, 0, pos_cur) >= 0, "test 1: idle compress failed");
        require(kv->elastic_groups() >= 256u, "test 1: elastic KV must stay >= 256 groups while live");

        // Full reset via seq_rm must shrink mapped groups cleanly back to Step 1 (128 groups).
        require(llama_memory_seq_rm(llama_get_memory(ctx), 0, -1, -1), "test 1: seq_rm reset failed");
        decode_text(ctx, 0, 64, 64, /*seq=*/0);
        require(kv->elastic_groups() == 128u,
                "test 1: expected shrink back to 128 groups after full reset, got " + std::to_string(kv->elastic_groups()));

        printf("test_single_slot_2d_mrope_16k: PASS (cells=%u, pos_max=%d, sealed_end=%u, mapped_groups=%u -> 128 after reset)\n",
                cells_used, pos_max, sealed_end, mapped_g);
    } catch (...) {
        llama_free(ctx);
        throw;
    }
    llama_free(ctx);
}

// Test 2: Single-slot 3D/video M-RoPE crossing multiple VMM steps (step = 4,096) where physical cells
// run >4 steps ahead of pos[0], verifying both growth and no false shrink of live sealed groups.
static void test_single_slot_3d_mrope_multistep(llama_model * model) {
    set_env_var("LLAMA_ELASTIC_KV", "1");
    set_env_var("LLAMA_ELASTIC_KV_MGPU", "1");
    set_env_var("LLAMA_KV_MOE_LEND", "1");
    set_env_var("LLAMA_KV_MOE_LEND_STEP", "4096");
    set_env_var("LLAMA_ELASTIC_KV_STEP", "4096");
    set_env_var("LLAMA_ELASTIC_KV_MU", nullptr);
    set_env_var("LLAMA_ELASTIC_KV_KEEP_MIB", nullptr);

    llama_context * ctx = make_sj_ctx(model, /*n_ctx=*/40960, /*n_seq_max=*/1);
    require(ctx != nullptr, "test 2: failed to create single-slot context");
    try {
        llama_kv_cache * kv = cache_of(ctx);
        require(kv->elastic_on() && !kv->elastic_paged(), "test 2: expected single-stream elastic KV");
        decode_text(ctx, 0, 1, 1, /*seq=*/0);
        require(kv->elastic_groups() == 32u,
                "test 2: expected 32 groups (4,096-token Step 1) mapped after initial prepare, got " +
                std::to_string(kv->elastic_groups()));

        // 30 frames of 576 tokens where temporal pos[0] advances by only 1 per frame + 2 text tokens:
        // physical cells = 1 + 30 * 578 = 17,341 (> 4 steps = 16,512), while pos_max = 90 (< 1 step!).
        llama_pos pos_cur = 1;
        for (int frame = 0; frame < 30; ++frame) {
            decode_mrope_image(ctx, pos_cur, 24, 24, 512, 100 + frame, /*seq=*/0);
            pos_cur += 1;
            decode_text(ctx, pos_cur, pos_cur + 2, 512, /*seq=*/0);
            pos_cur += 2;
        }

        const uint32_t  cells_used = kv->get_cells(0).used_max_p1();
        const llama_pos pos_max    = llama_memory_seq_pos_max(llama_get_memory(ctx), 0);
        const uint32_t  sealed_end = kv->get_sj_kvarn_sealed_end();
        const uint32_t  mapped_g   = kv->elastic_groups();

        require(cells_used == 1u + 30u * 578u, "test 2: unexpected physical cells " + std::to_string(cells_used));
        require(pos_max < 4096, "test 2: pos_max must remain < 4096 (got " + std::to_string(pos_max) + ")");
        require(sealed_end > 16512u, "test 2: must seal past 4 steps (sealed_end=" + std::to_string(sealed_end) + ")");
        require(mapped_g >= 160u, "test 2: expected >= 160 groups mapped (5 steps), got " + std::to_string(mapped_g));

        // Run > cooldown (12) single-token decodes to ensure lender shrink never falsely unmaps live records.
        for (int step = 0; step < 12; ++step) {
            decode_text(ctx, pos_cur, pos_cur + 1, 1, /*seq=*/0);
            pos_cur += 1;
            require(kv->elastic_groups() >= 160u,
                    "test 2: elastic KV falsely shrunk live groups during decode step " + std::to_string(step));
        }

        printf("test_single_slot_3d_mrope_multistep: PASS (cells=%u, pos_max=%d, sealed_end=%u, mapped_groups=%u)\n",
                cells_used, pos_max, sealed_end, kv->elastic_groups());
    } catch (...) {
        llama_free(ctx);
        throw;
    }
    llama_free(ctx);
}

// Test 3: Multi-slot paged [ELASTICKV-MU] (n_seq_max = 2) with multi-image M-RoPE crossing 16,384 physical cells.
static void test_multi_slot_paged_mrope_16k(llama_model * model) {
    set_env_var("LLAMA_ELASTIC_KV", "1");
    set_env_var("LLAMA_ELASTIC_KV_MGPU", "1");
    set_env_var("LLAMA_KV_MOE_LEND", "1");
    set_env_var("LLAMA_KV_MOE_LEND_STEP", "4096");
    set_env_var("LLAMA_ELASTIC_KV_STEP", "4096");
    set_env_var("LLAMA_ELASTIC_KV_MU", "1");
    set_env_var("LLAMA_ELASTIC_KV_MU_PCT", "25");
    set_env_var("LLAMA_ELASTIC_KV_KEEP_MIB", "512");

    llama_context * ctx = make_sj_ctx(model, /*n_ctx=*/40960, /*n_seq_max=*/2);
    require(ctx != nullptr, "test 3: failed to create multi-slot context");
    try {
        llama_kv_cache * kv = cache_of(ctx);
        require(kv->is_sj_kvarn(), "test 3: expected SJ-KVaRN cache");
        require(kv->elastic_paged(), "test 3: expected paged multi-slot elastic KV active");
        const uint32_t boot_g = kv->elastic_groups();

        // Feed 16 images to seq 0 and 16 images to seq 1 -> > 18,600 total physical cells across 2 slots,
        // while each slot's 1D temporal pos[0] is only 511 (<< 16,384).
        llama_pos pos_seq[2] = { 0, 0 };
        for (int img = 0; img < 16; ++img) {
            for (llama_seq_id s = 0; s < 2; ++s) {
                decode_mrope_image(ctx, pos_seq[s], 24, 24, 512, 200 + img * 2 + s, s);
                pos_seq[s] += 24;
                decode_text(ctx, pos_seq[s], pos_seq[s] + 8, 512, s);
                pos_seq[s] += 8;
            }
        }

        const uint32_t  total_cells = kv->get_cells(0).used_max_p1() + kv->get_cells(1).used_max_p1();
        const llama_pos p0_max      = llama_memory_seq_pos_max(llama_get_memory(ctx), 0);
        const llama_pos p1_max      = llama_memory_seq_pos_max(llama_get_memory(ctx), 1);
        const uint32_t  after_g     = kv->elastic_groups();

        require(total_cells > 16384u, "test 3: combined physical cells must exceed 16,384");
        require(p0_max < 16384 && p1_max < 16384, "test 3: both slots must keep pos[0] < 16,384");
        require(after_g > boot_g, "test 3: paged elastic pool must grow past boot mapping (boot=" +
                std::to_string(boot_g) + ", after=" + std::to_string(after_g) + ")");

        // Post-vision decode on both slots.
        for (int step = 0; step < 8; ++step) {
            for (llama_seq_id s = 0; s < 2; ++s) {
                decode_text(ctx, pos_seq[s], pos_seq[s] + 1, 1, s);
                pos_seq[s] += 1;
            }
        }

        printf("test_multi_slot_paged_mrope_16k: PASS (total_cells=%u, pos_max={%d,%d}, mapped_groups=%u -> %u)\n",
                total_cells, p0_max, p1_max, boot_g, kv->elastic_groups());
    } catch (...) {
        llama_free(ctx);
        throw;
    }
    llama_free(ctx);
}

int main(int argc, char ** argv) {
    bool require_gpu = false;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--require-gpu") == 0) {
            require_gpu = true;
        }
    }

    llama_backend_init();

    if (!has_cuda_vmm_device()) {
        printf("test-elastickv-mrope: no CUDA VMM device available\n");
        llama_backend_free();
        return require_gpu ? 1 : 0;
    }

    int rc = 0;
    llama_model * model = make_mrope_model(/*use_gpu=*/true);
    if (!model) {
        fprintf(stderr, "test-elastickv-mrope: FAIL: could not initialize synthetic Qwen2-VL model\n");
        llama_backend_free();
        return 1;
    }

    try {
        test_single_slot_2d_mrope_16k(model);
        test_single_slot_3d_mrope_multistep(model);
        test_multi_slot_paged_mrope_16k(model);
    } catch (const std::exception & e) {
        fprintf(stderr, "test-elastickv-mrope: FAIL: %s\n", e.what());
        rc = 1;
    }

    llama_model_free(model);
    llama_backend_free();
    return rc;
}
