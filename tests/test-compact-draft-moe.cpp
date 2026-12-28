#include "../src/llama-compact-draft-moe.h"
#include "spec-defaults.h"

#include <cstdio>
#include <cstdlib>

static int g_failures = 0;

#define CHECK(cond, msg) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, msg); \
        ++g_failures; \
    } \
} while (0)

static void set_env(const char * k, const char * v) {
#ifdef _WIN32
    _putenv_s(k, v ? v : "");
#else
    if (v) {
        setenv(k, v, 1);
    } else {
        unsetenv(k);
    }
#endif
}

int main() {
    constexpr size_t MiB = size_t(1) << 20;

    // 1. Mode and Q2 mode parsing (opt-in default OFF in v0.9.4.1; explicit auto/1 opt in)
    CHECK(llama_compact_draft_moe_parse_mode(nullptr, false) == llama_compact_draft_moe_mode::OFF,  "unset -> OFF (opt-in)");
    CHECK(llama_compact_draft_moe_parse_mode(nullptr, true)  == llama_compact_draft_moe_mode::OFF,  "legacy unset -> OFF");
    CHECK(llama_compact_draft_moe_parse_mode("0", false)     == llama_compact_draft_moe_mode::OFF,  "0 -> OFF");
    CHECK(llama_compact_draft_moe_parse_mode("off", false)   == llama_compact_draft_moe_mode::OFF,  "off -> OFF");
    CHECK(llama_compact_draft_moe_parse_mode("1", true)      == llama_compact_draft_moe_mode::FORCE, "1 -> FORCE even under legacy");
    CHECK(llama_compact_draft_moe_parse_mode("auto", true)   == llama_compact_draft_moe_mode::AUTO,  "auto -> AUTO");

    CHECK(llama_compact_draft_moe_parse_q2_mode(nullptr, false) == llama_compact_draft_moe_q2_mode::AUTO,  "q2 unset -> AUTO");
    CHECK(llama_compact_draft_moe_parse_q2_mode(nullptr, true)  == llama_compact_draft_moe_q2_mode::OFF,   "q2 legacy -> OFF");
    CHECK(llama_compact_draft_moe_parse_q2_mode("0", false)     == llama_compact_draft_moe_q2_mode::OFF,   "q2 0 -> OFF");
    CHECK(llama_compact_draft_moe_parse_q2_mode("1", false)     == llama_compact_draft_moe_q2_mode::FORCE, "q2 1 -> FORCE");

    // 1b. Compact drafter routing policy parsing (resident-only zero-PCIe-miss default vs unbiased vs soft bias)
    {
        const auto r_def = llama_compact_draft_moe_parse_routing(nullptr, nullptr, false);
        CHECK(r_def.mode == llama_compact_draft_moe_routing_mode::RESIDENT_ONLY, "default routing -> resident-only");
        CHECK(r_def.bonus == 256.0f && r_def.wait_until_warm && r_def.warmup_pct == 100, "default bonus=256, warm=100%");

        const auto r_leg = llama_compact_draft_moe_parse_routing(nullptr, nullptr, true);
        CHECK(r_leg.mode == llama_compact_draft_moe_routing_mode::UNBIASED && r_leg.bonus == 0.0f, "legacy -> unbiased");

        const auto r_unb = llama_compact_draft_moe_parse_routing("unbiased", "80", false);
        CHECK(r_unb.mode == llama_compact_draft_moe_routing_mode::UNBIASED && r_unb.bonus == 0.0f, "unbiased -> 0");

        const auto r_res = llama_compact_draft_moe_parse_routing("resident", "85", true);
        CHECK(r_res.mode == llama_compact_draft_moe_routing_mode::RESIDENT_ONLY && r_res.warmup_pct == 85, "explicit resident + warmup_pct=85");

        const auto r_soft = llama_compact_draft_moe_parse_routing("0.25", nullptr, false);
        CHECK(r_soft.mode == llama_compact_draft_moe_routing_mode::SOFT_BIAS && r_soft.bonus == 0.25f && !r_soft.wait_until_warm, "float -> soft bias");
    }

    // 2. GPU eligibility window: 8 GB excluded, 10-12 GB (real + headed simulated caps) included, >= 16 GB / 24 GB excluded
    CHECK(!llama_compact_draft_moe_gpu_eligible(0),     "0 MiB ineligible");
    CHECK(!llama_compact_draft_moe_gpu_eligible(7168),  "8 GB headed cap (7168 MiB) ineligible");
    CHECK(!llama_compact_draft_moe_gpu_eligible(8192),  "8 GB physical (8192 MiB) ineligible");
    CHECK( llama_compact_draft_moe_gpu_eligible(9216),  "10 GB headed cap (9216 MiB) eligible");
    CHECK( llama_compact_draft_moe_gpu_eligible(10240), "10 GB physical (10240 MiB) eligible");
    CHECK( llama_compact_draft_moe_gpu_eligible(11264), "12 GB headed cap (11264 MiB) eligible");
    CHECK( llama_compact_draft_moe_gpu_eligible(12288), "12 GB physical (12288 MiB) eligible");
    CHECK(!llama_compact_draft_moe_gpu_eligible(16384), "16 GB physical ineligible");
    CHECK(!llama_compact_draft_moe_gpu_eligible(24576), "24 GB physical ineligible (zero impact on 24 GB)");

    // 3. Large 512-expert built-in MTP drafter (Mistral 5 Nano geometry: 92 MiB non-exp, 1632 MiB MXFP4 experts, 1008 MiB Q2_K)
    llama_compact_draft_moe_plan_in nano_in;
    nano_in.mode                   = llama_compact_draft_moe_mode::AUTO;
    nano_in.q2_mode                = llama_compact_draft_moe_q2_mode::AUTO;
    nano_in.draft_expert_bytes     = 1632 * MiB;
    nano_in.draft_expert_q2_bytes  = 1008 * MiB;
    nano_in.draft_non_expert_bytes = 92 * MiB;
    nano_in.single_expert_bytes    = (31875 * MiB) / 10000; // 3.1875 MiB
    nano_in.single_expert_q2_bytes = (196875 * MiB) / 100000;
    nano_in.n_expert_used          = 10;
    nano_in.draft_kv_est_mib       = 32;
    nano_in.is_external_draft      = false;

    // 3a. 24 GB -> stays OFF (full VRAM drafter untouched)
    nano_in.gpu_total_mib = 24576;
    nano_in.sj_kvarn_4bit = true;
    nano_in.n_ctx         = 106496;
    {
        const auto p = llama_compact_draft_moe_plan_compute(nano_in);
        CHECK(!p.enabled, "24 GB AUTO stays OFF");
        CHECK(p.load_mode == LLAMA_COMPACT_DRAFT_MOE_LOAD_OFF, "24 GB load_mode OFF");
    }

    // 3b. 10 GB @ 256K (tight budget ~360 MiB total -> ~236 MiB hot-expert cache)
    nano_in.gpu_total_mib = 10240;
    nano_in.n_ctx         = 262144;
    {
        const auto p = llama_compact_draft_moe_plan_compute(nano_in);
        CHECK(p.enabled, "10 GB @ 256K enabled");
        CHECK(!p.in_vram_q2 && !p.tiered_q2, "10 GB AUTO uses native tiered");
        CHECK(p.load_mode == LLAMA_COMPACT_DRAFT_MOE_LOAD_MTP_TIERED, "MTP tiered mode");
        CHECK(p.est_total_mib <= 360, "10 GB @ 256K total drafter VRAM <= 360 MiB (~0.35 GiB)");
        CHECK(p.cache_budget_mib >= 220 && p.cache_budget_mib <= 240, "10 GB @ 256K hot cache ~236 MiB");
        CHECK(p.auto_reserve_mib == p.cache_budget_mib + 32 + 32, "built-in MTP reserve excludes already-loaded non-exp");
    }

    // 3c. 12 GB @ 100K with 4-bit KV (SJ-KVaRN 4/4) headroom bonus -> ~448 MiB total (~324 MiB hot-expert cache -> ~100 hot experts!)
    nano_in.gpu_total_mib = 12288;
    nano_in.sj_kvarn_4bit = true;
    nano_in.n_ctx         = 106496;
    {
        const auto p = llama_compact_draft_moe_plan_compute(nano_in);
        CHECK(p.enabled, "12 GB @ 100K SJ4 enabled");
        CHECK(p.target_total_mib == 448, "12 GB @ 100K SJ4 gets 448 MiB target");
        CHECK(p.cache_budget_mib == 448 - 92 - 32, "12 GB @ 100K SJ4 hot cache = 324 MiB");
        CHECK(p.est_total_mib == 448, "12 GB @ 100K SJ4 est_total = 448 MiB");
    }

    // 3d. 12 GB @ 256K (deep context tightens back to 400 MiB total)
    nano_in.n_ctx = 262144;
    {
        const auto p = llama_compact_draft_moe_plan_compute(nano_in);
        CHECK(p.enabled, "12 GB @ 256K enabled");
        CHECK(p.target_total_mib == 400, "12 GB @ 256K tightens to 400 MiB target");
        CHECK(p.cache_budget_mib == 400 - 92 - 32, "12 GB @ 256K hot cache = 276 MiB");
    }

    // 3e. Explicit Q2_K tiered opt-in (LLAMA_COMPACT_MOE_DRAFTER_Q2=1)
    {
        auto q2_in = nano_in;
        q2_in.q2_mode = llama_compact_draft_moe_q2_mode::FORCE;
        const auto p = llama_compact_draft_moe_plan_compute(q2_in);
        CHECK(p.enabled && p.tiered_q2 && !p.in_vram_q2, "FORCE Q2 on huge drafter enables tiered Q2_K");
        CHECK(p.load_mode == LLAMA_COMPACT_DRAFT_MOE_LOAD_MTP_TIERED_Q2, "MTP tiered Q2 load mode");
    }

    // 4. Medium MoE drafter that compresses 100% into VRAM at Q2_K (ZERO PCIe stalls!)
    //    e.g., 520 MiB at 4-bit -> 280 MiB at Q2_K, 64 MiB non-exp, 32 MiB KV => 376 MiB <= 448 MiB (12 GB SJ4)
    {
        llama_compact_draft_moe_plan_in med_in;
        med_in.mode                   = llama_compact_draft_moe_mode::AUTO;
        med_in.q2_mode                = llama_compact_draft_moe_q2_mode::AUTO;
        med_in.gpu_total_mib          = 12288;
        med_in.draft_expert_bytes     = 520 * MiB;
        med_in.draft_expert_q2_bytes  = 280 * MiB;
        med_in.draft_non_expert_bytes = 64 * MiB;
        med_in.single_expert_bytes    = 4 * MiB;
        med_in.single_expert_q2_bytes = 2 * MiB;
        med_in.n_expert_used          = 8;
        med_in.draft_kv_est_mib       = 32;
        med_in.sj_kvarn_4bit          = true;
        med_in.n_ctx                  = 106496;
        med_in.is_external_draft      = true;

        const auto p = llama_compact_draft_moe_plan_compute(med_in);
        CHECK(p.enabled, "medium external MoE drafter enabled");
        CHECK(p.in_vram_q2, "medium external MoE drafter selects IN-VRAM Q2_K (ZERO PCIe)");
        CHECK(p.load_mode == LLAMA_COMPACT_DRAFT_MOE_LOAD_EXT_INVRAM_Q2, "ext in-VRAM Q2 load mode");
        CHECK(p.cache_budget_mib == 0, "in-VRAM Q2 needs 0 cache budget (100% resident)");
        CHECK(p.est_total_mib == 64 + 280 + 32, "in-VRAM Q2 total = 376 MiB");
        CHECK(p.auto_reserve_mib == 64 + 280 + 32 + 64, "external -md reserve includes non-exp + Q2 experts + KV + pad");
    }

    // 5. Already-tiny MoE drafter (e.g. 160 MiB native 2-bit AmpInteger+ experts): stays 100% in VRAM without offloading
    {
        llama_compact_draft_moe_plan_in tiny_in = nano_in;
        tiny_in.gpu_total_mib      = 12288;
        tiny_in.draft_expert_bytes = 160 * MiB;
        tiny_in.draft_expert_q2_bytes = 0; // already 2-bit
        const auto p = llama_compact_draft_moe_plan_compute(tiny_in);
        CHECK(!p.enabled, "already-tiny drafter stays 100% in VRAM untouched");
    }

    // 6. Runtime VRAM headroom clamp (strict enforcement of 9,216 / 11,264 MiB headed caps -> zero OOMs!)
    {
        const size_t one_exp = (31875 * MiB) / 10000; // 3.1875 MiB
        // Plenty of free VRAM -> gets full requested 276 MiB
        const size_t ok = llama_compact_draft_moe_clamp_runtime_bytes(
                276 * MiB, 1632 * MiB, one_exp, 10, 1800 * MiB, 1152 * MiB);
        CHECK(ok == 276 * MiB, "plenty of headroom -> full requested cache");

        // Tight VRAM (only 140 MiB above keep-free margin) -> smoothly shrinks to 140 MiB
        const size_t shrunk = llama_compact_draft_moe_clamp_runtime_bytes(
                276 * MiB, 1632 * MiB, one_exp, 10, 1292 * MiB, 1152 * MiB);
        CHECK(shrunk == 140 * MiB, "tight headroom -> shrinks smoothly to available headroom");

        // Starved VRAM (only 20 MiB above keep-free margin, < 12 experts = 38.25 MiB) -> clean 0 fallback (never OOM)
        const size_t zero = llama_compact_draft_moe_clamp_runtime_bytes(
                276 * MiB, 1632 * MiB, one_exp, 10, 1172 * MiB, 1152 * MiB);
        CHECK(zero == 0, "starved headroom -> graceful 0 fallback (never OOM)");

        // Free <= keep_free -> 0
        const size_t under = llama_compact_draft_moe_clamp_runtime_bytes(
                276 * MiB, 1632 * MiB, one_exp, 10, 1000 * MiB, 1152 * MiB);
        CHECK(under == 0, "free <= keep_free -> graceful 0 fallback");
    }

    // 7. Integration with common_speculative_family_default_skip_small_gpu & coverage guard
    {
        common_params_speculative spec;
        set_env("LLAMA_DEFAULTS", nullptr);
        set_env("LLAMA_COMPACT_MOE_DRAFTER", nullptr);

        // Default (unset, opt-in OFF in v0.9.4.1): <= 12 GB skips MTP, >= 16/24 GB keeps MTP ON
        CHECK(common_speculative_family_default_skip_small_gpu(spec, "nemochonk", 1, 8192),
              "8 GB skips built-in nemochonk MTP");
        CHECK(common_speculative_family_default_skip_small_gpu(spec, "nemochonk", 1, 10240),
              "default opt-in OFF skips 10 GB nemochonk MTP");
        CHECK(common_speculative_family_default_skip_small_gpu(spec, "nemochonk", 1, 12288),
              "default opt-in OFF skips 12 GB nemochonk MTP");
        CHECK(!common_speculative_family_default_skip_small_gpu(spec, "nemochonk", 1, 24576),
              "24 GB keeps nemochonk MTP ON");

        // Explicit opt-in LLAMA_COMPACT_MOE_DRAFTER=auto keeps 10-12 GB MTP ON (8 GB still skips)
        set_env("LLAMA_COMPACT_MOE_DRAFTER", "auto");
        CHECK(common_speculative_family_default_skip_small_gpu(spec, "nemochonk", 1, 8192),
              "auto still skips 8 GB");
        CHECK(!common_speculative_family_default_skip_small_gpu(spec, "nemochonk", 1, 10240),
              "auto keeps 10 GB nemochonk MTP ON with compact drafter");
        CHECK(!common_speculative_family_default_skip_small_gpu(spec, "nemochonk", 1, 12288),
              "auto keeps 12 GB nemochonk MTP ON with compact drafter");
        // Kill switch LLAMA_COMPACT_MOE_DRAFTER=0 restores <= 12 GB skip
        set_env("LLAMA_COMPACT_MOE_DRAFTER", "0");
        CHECK(common_speculative_family_default_skip_small_gpu(spec, "nemochonk", 1, 10240),
              "kill switch restores 10 GB skip");
        CHECK(common_speculative_family_default_skip_small_gpu(spec, "nemochonk", 1, 12288),
              "kill switch restores 12 GB skip");
        set_env("LLAMA_COMPACT_MOE_DRAFTER", nullptr);

        // Low-coverage guard skips when compact_moe is OFF (13% < 28%), keeps ON when compact_moe is ON
        spec.auto_family_default = true;
        spec.auto_coverage_rule  = true;
        spec.draft.compact_moe   = false;
        set_env("LLAMA_SPEC_MIN_EXPERT_COV_PCT", nullptr);
        CHECK(common_speculative_should_skip_low_coverage(spec, 36000 * MiB, 36000 * MiB, 4800 * MiB, true),
              "low-coverage guard skips non-compact drafter at 13.3%");
        spec.draft.compact_moe = true;
        CHECK(!common_speculative_should_skip_low_coverage(spec, 36000 * MiB, 36000 * MiB, 4800 * MiB, true),
              "low-coverage guard keeps compact drafter ON at 13.3%");
    }

    if (g_failures > 0) {
        std::fprintf(stderr, "test-compact-draft-moe: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("test-compact-draft-moe: ALL PASS\n");
    return 0;
}
