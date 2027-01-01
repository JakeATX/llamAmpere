// Unit tests for v0.9.7 server/cache/VRAM/LoRA fixes (pure CPU, no model or GPU required).

#include "common.h"
#include "llama-adapter.h"
#include "server-prefix-borrow.h"
#include "server-prompt-cache-disk.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond) do { \
    if (cond) { \
        ++g_pass; \
    } else { \
        ++g_fail; \
        std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
    } \
} while (0)

static void test_swa_donor_guard() {
    // No SWA window: always allowed regardless of pos_min / pos_next.
    CHECK(server_prefix_borrow_has_swa_cells(-1, 0, 0));
    CHECK(server_prefix_borrow_has_swa_cells(50000, 100, 0));

    // Empty KV or zero pos_next must be rejected when SWA is active.
    CHECK(!server_prefix_borrow_has_swa_cells(-1, 100, 1024));
    CHECK(!server_prefix_borrow_has_swa_cells(0, 0, 1024));
    CHECK(!server_prefix_borrow_has_swa_cells(10, -5, 1024));

    // Un-evicted prefix starting at 0 is always valid.
    CHECK(server_prefix_borrow_has_swa_cells(0, 1, 1024));
    CHECK(server_prefix_borrow_has_swa_cells(0, 4096, 1024));

    // Window boundary: next token at pos_next attends to > pos_next - n_swa, so pos_min <= pos_next - n_swa + 1.
    CHECK(server_prefix_borrow_has_swa_cells(100, 1123, 1024));   // 100 < 1123 - 1024 + 2 (101)
    CHECK(!server_prefix_borrow_has_swa_cells(101, 1123, 1024));  // 101 == 101 (dropped cell 100)
    CHECK(!server_prefix_borrow_has_swa_cells(200, 1123, 1024));
    CHECK(!server_prefix_borrow_has_swa_cells(1, 500, 1024));     // pos_min > 0 while pos_next < n_swa -> false
}

static void test_swa_donor_boundary_exact() {
    // Overflow safety with large int32_t positions.
    const llama_pos max_p = std::numeric_limits<int32_t>::max();
    CHECK(!server_prefix_borrow_has_swa_cells(max_p - 10, max_p, 16));  // max_p - 10 >= max_p - 14 -> false
    CHECK(server_prefix_borrow_has_swa_cells(max_p - 7, max_p, 8));     // max_p - 7 < max_p - 6 -> true
    CHECK(!server_prefix_borrow_has_swa_cells(max_p - 6, max_p, 8));    // max_p - 6 == max_p - 6 -> false
}

static void test_prompt_cache_retention_margin() {
    // 25% retention floor
    CHECK(!server_prompt_cache_is_better_match(1000, 0.24f, 0, -1.0f, -1.0f, 0));
    CHECK(server_prompt_cache_is_better_match(1000, 0.25f, 0, -1.0f, -1.0f, 0));

    // Marginal restore against live slot state (128-token margin)
    CHECK(!server_prompt_cache_is_better_match(262145, 1.0f, 262144, 1.0f, 1.0f, 262144));
    CHECK(!server_prompt_cache_is_better_match(262144 + 128, 1.0f, 262144, 1.0f, 1.0f, 262144));
    CHECK(server_prompt_cache_is_better_match(262144 + 129, 0.5f, 262144, 1.0f, 1.0f, 262144));

    // Short live slot (< 128 tokens) accepts a strictly higher retention candidate
    CHECK(server_prompt_cache_is_better_match(80, 0.90f, 64, 0.50f, 0.50f, 64));
    CHECK(!server_prompt_cache_is_better_match(80, 0.50f, 64, 0.50f, 0.50f, 64));

    // Candidate retention tradeoff
    CHECK(!server_prompt_cache_is_better_match(400 + 128, 0.44f, 400, 1.0f, 1.0f, 200));
    CHECK(server_prompt_cache_is_better_match(400 + 129, 0.44f, 400, 1.0f, 1.0f, 200));
    CHECK(server_prompt_cache_is_better_match(401, 0.50f, 400, 0.50f, 1.0f, 200));

    // Order independence when one candidate clears the 128-token margin
    struct cand { size_t lcp; float keep; };
    auto pick_best = [](const std::vector<cand> & cands, size_t init_lcp, float init_keep) -> size_t {
        size_t best_lcp = init_lcp;
        float  best_keep = init_keep;
        for (const auto & c : cands) {
            if (server_prompt_cache_is_better_match(c.lcp, c.keep, best_lcp, best_keep, init_keep, init_lcp)) {
                best_lcp  = c.lcp;
                best_keep = c.keep;
            }
        }
        return best_lcp;
    };
    const std::vector<cand> fwd = { { 400, 1.0f }, { 529, 529.0f / 1200.0f } };
    const std::vector<cand> rev = { { 529, 529.0f / 1200.0f }, { 400, 1.0f } };
    CHECK(pick_best(fwd, 200, 0.4f) == 529);
    CHECK(pick_best(rev, 200, 0.4f) == 529);
}

static void test_vram_headroom_guard() {
    // Platform default
#ifdef _WIN32
    CHECK(common_default_min_free_vram_mib() == 512);
#else
    CHECK(common_default_min_free_vram_mib() == 256);
#endif
    bool is_explicit = true;
    CHECK(common_resolve_min_free_vram_mib(-1, nullptr, &is_explicit) == common_default_min_free_vram_mib());
    CHECK(!is_explicit);
    CHECK(common_resolve_min_free_vram_mib(-1, "", &is_explicit) == common_default_min_free_vram_mib());
    CHECK(!is_explicit);
    CHECK(common_resolve_min_free_vram_mib(-1, "   ", &is_explicit) == common_default_min_free_vram_mib());
    CHECK(!is_explicit);

    // CLI overrides env even when env is invalid; 0 disables
    CHECK(common_resolve_min_free_vram_mib(0, "invalid", &is_explicit) == 0);
    CHECK(is_explicit);
    CHECK(common_resolve_min_free_vram_mib(768, "invalid", &is_explicit) == 768);
    CHECK(is_explicit);
    CHECK(common_resolve_min_free_vram_mib(-1, "0", &is_explicit) == 0);
    CHECK(is_explicit);
    CHECK(common_resolve_min_free_vram_mib(-1, " 640 ", &is_explicit) == 640);
    CHECK(is_explicit);

    // Invalid env throws
    for (const char * bad : { "-1", "abc", "128m", "999999999999999999999" }) {
        bool threw = false;
        try {
            (void) common_resolve_min_free_vram_mib(-1, bad);
        } catch (const std::invalid_argument &) {
            threw = true;
        }
        CHECK(threw);
    }

    const uint64_t MiB = 1024ull * 1024ull;
    const uint64_t total = 24576ull * MiB;

    // Above floor: OK
    auto r = common_eval_vram_headroom(512 * MiB, total, 512, false, true);
    CHECK(!r.below_floor && !r.refuse);

    // Below floor, strict mode: refuse
    r = common_eval_vram_headroom(511 * MiB, total, 512, false, true);
    CHECK(r.below_floor && r.refuse);

    // Below floor, LLAMA_DEFAULTS=legacy: warn only (no refuse)
    r = common_eval_vram_headroom(511 * MiB, total, 512, true, true);
    CHECK(r.below_floor && !r.refuse);

    // Below floor, non-strict mode (Linux default): warn only
    r = common_eval_vram_headroom(200 * MiB, total, 256, false, false);
    CHECK(r.below_floor && !r.refuse);

    // Disabled (floor == 0) or unknown total (0): never warn/refuse
    r = common_eval_vram_headroom(0, total, 0, false, true);
    CHECK(!r.below_floor && !r.refuse);
    r = common_eval_vram_headroom(0, 0, 512, false, true);
    CHECK(!r.below_floor && !r.refuse);
}

static void test_lora_alpha_fallback() {
    bool zero_fb = false;

    // Normal positive alpha
    CHECK(llama_adapter_resolve_lora_alpha(4.0f, true, &zero_fb) == 4.0f);
    CHECK(!zero_fb);

    // Explicit +0.0f and -0.0f fall back cleanly (alpha == rank)
    CHECK(llama_adapter_resolve_lora_alpha(0.0f, true, &zero_fb) == 0.0f);
    CHECK(zero_fb);
    CHECK(llama_adapter_resolve_lora_alpha(-0.0f, true, &zero_fb) == 0.0f);
    CHECK(zero_fb);

    // Missing metadata key falls back cleanly
    CHECK(llama_adapter_resolve_lora_alpha(0.0f, false, &zero_fb) == 0.0f);
    CHECK(zero_fb);

    // Verify get_scale() applies alpha == rank when resolved alpha is 0.0f
    ggml_tensor b = {};
    b.ne[0] = 16;
    llama_adapter_lora_weight lw(nullptr, &b);
    CHECK(std::fabs(lw.get_scale(4.0f, 2.0f) - 0.5f) < 1e-6f);
    CHECK(std::fabs(lw.get_scale(0.0f, 2.0f) - 2.0f) < 1e-6f);

    // Negative and non-finite alpha must throw
    for (float bad : { -1.0f, std::numeric_limits<float>::quiet_NaN(),
                       std::numeric_limits<float>::infinity(),
                       -std::numeric_limits<float>::infinity() }) {
        bool threw = false;
        try {
            (void) llama_adapter_resolve_lora_alpha(bad, true, &zero_fb);
        } catch (const std::runtime_error &) {
            threw = true;
        }
        CHECK(threw);
    }
}

int main() {
    test_swa_donor_guard();
    test_swa_donor_boundary_exact();
    test_prompt_cache_retention_margin();
    test_vram_headroom_guard();
    test_lora_alpha_fallback();
    if (g_fail != 0) {
        std::fprintf(stderr, "FAIL test-v097-server-wddm: %d passed, %d failed\n", g_pass, g_fail);
        return 1;
    }
    std::printf("PASS test-v097-server-wddm: %d checks\n", g_pass);
    return 0;
}
