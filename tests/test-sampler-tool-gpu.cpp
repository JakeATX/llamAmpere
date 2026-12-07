// Unit & GPU-parity test for packed 32-bit grammar bitmask and multi-row exact speculative penalties
// (V08-C1 + SAMPLER-GRAMMAR-PEN + BSAMP-AGENT).

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "llama.h"
#include "llama-ext.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <unordered_map>
#include <vector>

static uint32_t f32_bits(float v) {
    uint32_t u = 0;
    std::memcpy(&u, &v, sizeof(u));
    return u;
}

static bool test_grammar_bitmask_backend(ggml_backend_t backend, const char * bname, int32_t n_vocab, int32_t n_rows) {
    const int32_t n_words = (n_vocab + 31) / 32;
    std::mt19937 rng(20261207u ^ (uint32_t) n_vocab ^ ((uint32_t) n_rows << 16));
    std::uniform_real_distribution<float> dist(-25.0f, 25.0f);

    std::vector<float> h_logits((size_t) n_vocab * n_rows);
    for (float & v : h_logits) {
        v = dist(rng);
    }
    // Inject special values (-INF, 0.0f, -0.0f)
    if (n_vocab >= 64) {
        h_logits[3]  = -INFINITY;
        h_logits[31] = 0.0f;
        h_logits[32] = -0.0f;
    }

    std::vector<uint32_t> h_mask((size_t) n_words * n_rows, 0u);
    for (int32_t r = 0; r < n_rows; ++r) {
        for (int32_t w = 0; w < n_words; ++w) {
            if (w % 7 == 0) {
                h_mask[(size_t) r * n_words + w] = 0u; // all-0 skip
            } else if (w % 7 == 1) {
                h_mask[(size_t) r * n_words + w] = 0xFFFFFFFFu; // all-1 fast copy
            } else {
                h_mask[(size_t) r * n_words + w] = rng();
            }
        }
        const int32_t rem = n_vocab & 31;
        if (rem != 0) {
            h_mask[(size_t) r * n_words + (n_words - 1)] &= (1u << (uint32_t) rem) - 1u;
        }
    }

    const size_t max_nodes = 16;
    struct ggml_init_params gparams = {
        max_nodes * ggml_tensor_overhead() + ggml_graph_overhead_custom(max_nodes, false),
        nullptr,
        true,
    };
    ggml_context_ptr ctx { ggml_init(gparams) };
    ggml_cgraph * gf = ggml_new_graph_custom(ctx.get(), max_nodes, false);

    ggml_tensor * t_logits = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, n_vocab, n_rows);
    ggml_tensor * t_mask   = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, n_words, n_rows);
    ggml_set_input(t_logits);
    ggml_set_input(t_mask);

    ggml_tensor * t_out = ggml_sampler_grammar_bitmask(ctx.get(), t_logits, t_mask);
    ggml_set_output(t_out);
    ggml_build_forward_expand(gf, t_out);

    ggml_gallocr_ptr allocr { ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend)) };
    if (!ggml_gallocr_alloc_graph(allocr.get(), gf)) {
        std::fprintf(stderr, "FAIL [%s]: gallocr failed for bitmask (%d x %d)\n", bname, n_vocab, n_rows);
        return false;
    }

    ggml_backend_tensor_set(t_logits, h_logits.data(), 0, h_logits.size() * sizeof(float));
    ggml_backend_tensor_set(t_mask,   h_mask.data(),   0, h_mask.size() * sizeof(uint32_t));

    if (ggml_backend_graph_compute(backend, gf) != GGML_STATUS_SUCCESS) {
        std::fprintf(stderr, "FAIL [%s]: compute failed for bitmask (%d x %d)\n", bname, n_vocab, n_rows);
        return false;
    }

    std::vector<float> h_out((size_t) n_vocab * n_rows, 0.0f);
    ggml_backend_tensor_get(t_out, h_out.data(), 0, h_out.size() * sizeof(float));

    for (int32_t r = 0; r < n_rows; ++r) {
        for (int32_t c = 0; c < n_vocab; ++c) {
            const uint32_t w = h_mask[(size_t) r * n_words + (c >> 5)];
            const bool allow = ((w >> (uint32_t) (c & 31)) & 1u) != 0u;
            const float exp  = allow ? h_logits[(size_t) r * n_vocab + c] : -INFINITY;
            const float got  = h_out[(size_t) r * n_vocab + c];
            if (f32_bits(exp) != f32_bits(got)) {
                std::fprintf(stderr, "FAIL [%s]: bitmask mismatch row=%d col=%d exp=%g (0x%08x) got=%g (0x%08x)\n",
                        bname, r, c, exp, f32_bits(exp), got, f32_bits(got));
                return false;
            }
        }
    }
    return true;
}

static bool test_penalties_rows_backend(
        ggml_backend_t backend, const char * bname,
        int32_t n_vocab, int32_t n_rows, int32_t last_n,
        float repeat, float freq, float present, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-20.0f, 20.0f);
    std::uniform_int_distribution<int32_t> tok_dist(0, std::min<int32_t>(n_vocab - 1, 200));

    std::vector<float> h_logits((size_t) n_vocab * n_rows);
    for (float & v : h_logits) {
        v = dist(rng);
    }
    // Edge values
    if (n_vocab >= 16) {
        h_logits[0] = 0.0f;
        h_logits[1] = -0.0f;
        h_logits[2] = -INFINITY;
        h_logits[3] = 1e-6f;
        h_logits[4] = -1e-6f;
    }

    // Build initial history + draft tokens
    const int32_t n_init = std::min<int32_t>(last_n + 5, 90);
    std::vector<llama_token> init_hist;
    init_hist.reserve((size_t) n_init);
    for (int32_t i = 0; i < n_init; ++i) {
        init_hist.push_back(i < 5 ? i : tok_dist(rng));
    }

    std::vector<llama_token> draft((size_t) std::max<int32_t>(0, n_rows - 1));
    for (size_t i = 0; i < draft.size(); ++i) {
        // Mix brand-new tokens, repeated draft tokens, and already-seen tokens
        if (i == 0 && n_vocab > 500) {
            draft[i] = 400; // unseen in base
        } else if (i == 2 && n_vocab > 500) {
            draft[i] = 400; // duplicate unseen draft token
        } else {
            draft[i] = tok_dist(rng);
        }
    }

    // Reference CPU sampler: apply row 0, accept draft[0], apply row 1, accept draft[1], ...
    llama_sampler * cpu_pen = llama_sampler_init_penalties(n_vocab, last_n, repeat, freq, present);
    for (llama_token t : init_hist) {
        llama_sampler_accept(cpu_pen, t);
    }
    std::vector<float> ref_out = h_logits;
    {
        std::vector<llama_token_data> cur((size_t) n_vocab);
        for (int32_t r = 0; r < n_rows; ++r) {
            for (int32_t c = 0; c < n_vocab; ++c) {
                cur[(size_t) c] = { c, h_logits[(size_t) r * n_vocab + c], 0.0f };
            }
            llama_token_data_array arr = { cur.data(), cur.size(), -1, false };
            llama_sampler_apply(cpu_pen, &arr);
            for (int32_t c = 0; c < n_vocab; ++c) {
                ref_out[(size_t) r * n_vocab + c] = cur[(size_t) c].logit;
            }
            if (r < (int32_t) draft.size()) {
                llama_sampler_accept(cpu_pen, draft[(size_t) r]);
            }
        }
    }
    llama_sampler_free(cpu_pen);

    // Backend sampler chain: [penalties] initialized via backend_init/apply/set_input
    auto cparams = llama_sampler_chain_default_params();
    llama_sampler * chain = llama_sampler_chain_init(cparams);
    llama_sampler_chain_add(chain, llama_sampler_init_penalties(n_vocab, last_n, repeat, freq, present));
    for (llama_token t : init_hist) {
        llama_sampler_accept(chain, t);
    }
    llama_sampler_chain_set_verify_draft(chain, draft.empty() ? nullptr : draft.data(), draft.size());

    ggml_backend_buffer_type_t buft = ggml_backend_get_default_buffer_type(backend);
    if (!chain->iface->backend_init(chain, buft, (uint32_t) n_rows)) {
        std::fprintf(stderr, "FAIL [%s]: penalties backend_init returned false (n_rows=%d)\n", bname, n_rows);
        llama_sampler_free(chain);
        return false;
    }

    const size_t max_nodes = 32;
    struct ggml_init_params gparams = {
        max_nodes * ggml_tensor_overhead() + ggml_graph_overhead_custom(max_nodes, false),
        nullptr,
        true,
    };
    ggml_context_ptr ctx { ggml_init(gparams) };
    ggml_cgraph * gf = ggml_new_graph_custom(ctx.get(), max_nodes, false);

    ggml_tensor * t_logits = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, n_vocab, n_rows);
    ggml_set_input(t_logits);
    llama_sampler_data sdata = { t_logits, nullptr, nullptr, nullptr };
    chain->iface->backend_apply(chain, ctx.get(), gf, &sdata);
    ggml_set_output(sdata.logits);
    ggml_build_forward_expand(gf, sdata.logits);

    ggml_gallocr_ptr allocr { ggml_gallocr_new(buft) };
    if (!ggml_gallocr_alloc_graph(allocr.get(), gf)) {
        std::fprintf(stderr, "FAIL [%s]: gallocr failed for penalties (%d x %d)\n", bname, n_vocab, n_rows);
        llama_sampler_free(chain);
        return false;
    }

    ggml_backend_tensor_set(t_logits, h_logits.data(), 0, h_logits.size() * sizeof(float));
    chain->iface->backend_set_input(chain);

    if (ggml_backend_graph_compute(backend, gf) != GGML_STATUS_SUCCESS) {
        std::fprintf(stderr, "FAIL [%s]: compute failed for penalties (%d x %d)\n", bname, n_vocab, n_rows);
        llama_sampler_free(chain);
        return false;
    }

    std::vector<float> got_out((size_t) n_vocab * n_rows, 0.0f);
    ggml_backend_tensor_get(sdata.logits, got_out.data(), 0, got_out.size() * sizeof(float));
    llama_sampler_free(chain);

    for (int32_t r = 0; r < n_rows; ++r) {
        for (int32_t c = 0; c < n_vocab; ++c) {
            const float exp = ref_out[(size_t) r * n_vocab + c];
            const float got = got_out[(size_t) r * n_vocab + c];
            if (f32_bits(exp) != f32_bits(got)) {
                std::fprintf(stderr,
                        "FAIL [%s]: penalties bit-exact mismatch (last_n=%d r=%d/%d col=%d) exp=%.9g (0x%08x) got=%.9g (0x%08x)\n",
                        bname, last_n, r, n_rows, c, exp, f32_bits(exp), got, f32_bits(got));
                return false;
            }
        }
    }
    return true;
}

int main() {
    ggml_backend_load_all();

    std::vector<ggml_backend_t> backends;
    std::vector<const char *>   names;

    ggml_backend_t cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    if (cpu) {
        backends.push_back(cpu);
        names.push_back("CPU");
    }
    ggml_backend_t gpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_GPU, nullptr);
    if (gpu) {
        backends.push_back(gpu);
        names.push_back(ggml_backend_name(gpu));
    }

    bool ok = true;
    for (size_t b = 0; b < backends.size(); ++b) {
        std::printf("Testing backend: %s\n", names[b]);
        ok &= test_grammar_bitmask_backend(backends[b], names[b], 37, 1);
        ok &= test_grammar_bitmask_backend(backends[b], names[b], 1024, 4);
        ok &= test_grammar_bitmask_backend(backends[b], names[b], 248320, 1);
        ok &= test_grammar_bitmask_backend(backends[b], names[b], 201088, 2);

        // Multi-row exact penalties: 0-ULP IEEE-754 parity across edge cases!
        ok &= test_penalties_rows_backend(backends[b], names[b], 1024,   1, 64, 1.15f, 0.25f, 1.50f, 101u);
        ok &= test_penalties_rows_backend(backends[b], names[b], 1024,   8, 64, 1.15f, 0.25f, 1.50f, 102u);
        ok &= test_penalties_rows_backend(backends[b], names[b], 1024,   8,  1, 1.20f, 0.50f, 0.75f, 103u); // self-eviction every step!
        ok &= test_penalties_rows_backend(backends[b], names[b], 1024,   8,  3, 1.10f, 0.10f, 1.50f, 104u); // self-eviction mid-draft!
        ok &= test_penalties_rows_backend(backends[b], names[b], 248320, 8, 64, 1.00f, 0.00f, 1.50f, 105u); // Qwen4 presence_penalty=1.5!
        ok &= test_penalties_rows_backend(backends[b], names[b], 248320, 4, 64, 1.10f, 0.20f, 0.80f, 106u);
    }

    for (ggml_backend_t b : backends) {
        ggml_backend_free(b);
    }

    if (!ok) {
        std::fprintf(stderr, "test-sampler-tool-gpu: FAILED\n");
        return 1;
    }
    std::printf("test-sampler-tool-gpu: ALL PASS (%zu backend(s), 0-ULP bit-exact)\n", backends.size());
    return 0;
}
