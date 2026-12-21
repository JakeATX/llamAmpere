#include "llama-b1.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>

static int g_failures = 0;

#define CHECK(cond, msg) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, msg); \
        ++g_failures; \
    } \
} while (0)

static void set_env_var(const char * name, const char * val) {
#ifdef _WIN32
    _putenv_s(name, val ? val : "");
#else
    if (val) {
        setenv(name, val, 1);
    } else {
        unsetenv(name);
    }
#endif
}

int main() {
    // 1. Default-ON gating, =0 kill switch, LLAMA_DEFAULTS=legacy opt-out, and env parsers
    set_env_var("LLAMA_DEFAULTS", nullptr);
    set_env_var("LLAMA_NANO_B1_PREFILL", nullptr);
    CHECK(llama_b1::nano_prefill_enabled(), "LLAMA_NANO_B1_PREFILL must default ON");
    set_env_var("LLAMA_NANO_B1_PREFILL", "0");
    CHECK(!llama_b1::nano_prefill_enabled(), "LLAMA_NANO_B1_PREFILL=0 must be OFF");
    set_env_var("LLAMA_NANO_B1_PREFILL", "1");
    CHECK(llama_b1::nano_prefill_enabled(), "LLAMA_NANO_B1_PREFILL=1 must be ON");
    set_env_var("LLAMA_NANO_B1_PREFILL", nullptr);
    set_env_var("LLAMA_DEFAULTS", "legacy");
    CHECK(!llama_b1::nano_prefill_enabled(), "LLAMA_DEFAULTS=legacy must turn LLAMA_NANO_B1_PREFILL OFF");
    set_env_var("LLAMA_NANO_B1_PREFILL", "1");
    CHECK(llama_b1::nano_prefill_enabled(), "explicit LLAMA_NANO_B1_PREFILL=1 must override LLAMA_DEFAULTS=legacy");
    set_env_var("LLAMA_NANO_B1_PREFILL", nullptr);
    set_env_var("LLAMA_DEFAULTS", nullptr);

    // 1b. Unified Nano B1 eligibility predicate (Nano-only, 1-GPU, host experts, op_offload, single-slot, causal, non-embedding)
    auto elig = [](bool is_nano, bool single_gpu, bool host_exp, bool op_offload,
                   llama_context_type ctype, bool causal, bool embd, bool train, uint32_t n_seq_max) {
        return llama_b1::nano_prefill_eligible_raw(
            is_nano, single_gpu, host_exp, op_offload, ctype, causal, embd, train, n_seq_max);
    };
    CHECK(elig(true, true, true, true, LLAMA_CONTEXT_TYPE_DEFAULT, true, false, false, 1),
          "1-GPU single-slot host-offloaded Nano must be eligible by default");
    CHECK(!elig(false, true, true, true, LLAMA_CONTEXT_TYPE_DEFAULT, true, false, false, 1),
          "non-Nano (e.g. Flash) must NOT be eligible");
    CHECK(!elig(true, false, true, true, LLAMA_CONTEXT_TYPE_DEFAULT, true, false, false, 1),
          "CPU-only / multi-GPU / tensor-split must NOT be eligible");
    CHECK(!elig(true, true, false, true, LLAMA_CONTEXT_TYPE_DEFAULT, true, false, false, 1),
          "fully-resident (0 host expert bytes) must NOT be eligible");
    CHECK(!elig(true, true, true, false, LLAMA_CONTEXT_TYPE_DEFAULT, true, false, false, 1),
          "--no-op-offload must NOT be eligible");
    CHECK(!elig(true, true, true, true, LLAMA_CONTEXT_TYPE_MTP, true, false, false, 1),
          "MTP draft context must NOT be eligible");
    CHECK(!elig(true, true, true, true, LLAMA_CONTEXT_TYPE_DEFAULT, false, false, false, 1),
          "non-causal context must NOT be eligible");
    CHECK(!elig(true, true, true, true, LLAMA_CONTEXT_TYPE_DEFAULT, true, true, false, 1),
          "embeddings context must NOT be eligible");
    CHECK(!elig(true, true, true, true, LLAMA_CONTEXT_TYPE_DEFAULT, true, false, true, 1),
          "training context must NOT be eligible");
    CHECK(!elig(true, true, true, true, LLAMA_CONTEXT_TYPE_DEFAULT, true, false, false, 2),
          "multi-slot (-np > 1) must NOT be eligible");
    set_env_var("LLAMA_DEFAULTS", "legacy");
    CHECK(!elig(true, true, true, true, LLAMA_CONTEXT_TYPE_DEFAULT, true, false, false, 1),
          "LLAMA_DEFAULTS=legacy must make Nano B1 ineligible");
    set_env_var("LLAMA_DEFAULTS", nullptr);

    set_env_var("LLAMA_NANO_B1_MIN_TOKENS", nullptr);
    CHECK(llama_b1::nano_min_tokens() == 512, "default nano_min_tokens should be 512");
    set_env_var("LLAMA_NANO_B1_MIN_TOKENS", "64");
    CHECK(llama_b1::nano_min_tokens() == 256, "nano_min_tokens should clamp at 256");
    set_env_var("LLAMA_NANO_B1_MIN_TOKENS", "8192");
    CHECK(llama_b1::nano_min_tokens() == 8192, "nano_min_tokens should parse override");
    set_env_var("LLAMA_NANO_B1_MIN_TOKENS", nullptr);

    set_env_var("LLAMA_NANO_B1_GROUP", nullptr);
    CHECK(llama_b1::nano_group_tokens() == 0, "default nano_group_tokens should be 0 (auto)");
    set_env_var("LLAMA_NANO_B1_GROUP", "32768");
    CHECK(llama_b1::nano_group_tokens() == 32768, "nano_group_tokens should parse 32768");
    set_env_var("LLAMA_NANO_B1_GROUP", nullptr);

    set_env_var("LLAMA_NANO_B1_CARRY_MAX_MIB", nullptr);
    CHECK(llama_b1::nano_carry_max_bytes() == (size_t(4096) << 20), "default carry cap should be 4096 MiB");
    set_env_var("LLAMA_NANO_B1_CARRY_MAX_MIB", "2048");
    CHECK(llama_b1::nano_carry_max_bytes() == (size_t(2048) << 20), "carry cap override 2048 MiB");
    set_env_var("LLAMA_NANO_B1_CARRY_MAX_MIB", nullptr);

    set_env_var("LLAMA_B1_KEEP_FREE_MIB", nullptr);
    set_env_var("LLAMA_NANO_B1_KEEP_FREE_MIB", nullptr);
    CHECK(llama_b1::default_keep_free_mib(false) == 1536, "non-nano keep default should remain 1536 MiB");
    CHECK(llama_b1::default_keep_free_mib(true) == 1024, "nano keep default should be 1024 MiB");
    set_env_var("LLAMA_B1_KEEP_FREE_MIB", "768");
    CHECK(llama_b1::default_keep_free_mib(true) == 768, "explicit LLAMA_B1_KEEP_FREE_MIB must win");
    set_env_var("LLAMA_B1_KEEP_FREE_MIB", nullptr);

    // 2. Nano wide-residual memory math: 3 streams x 3072 embd x 4 bytes = 36 KiB/tok -> 36 MiB per 1024-tok ubatch
    const size_t carry_1k = size_t(1024) * 3072u * 3u * sizeof(float);
    CHECK(carry_1k == (size_t(36) << 20), "1024-tok wide residual must equal 36 MiB");
    const size_t cap_4g   = size_t(4096) << 20;
    const uint64_t ram_64g = uint64_t(64) << 30;
    const uint64_t ram_8g  = uint64_t(8) << 30;
    const uint64_t ram_4g  = uint64_t(4) << 30;

    // 32K (32 ubatches = 1152 MiB) -> 1 macro-pass
    CHECK(llama_b1::nano_fit_host_carry_group(ram_64g, carry_1k, cap_4g, 32) == 32, "32K must fit in 1 pass");
    // 98K (96 ubatches = 3456 MiB) -> 1 macro-pass
    CHECK(llama_b1::nano_fit_host_carry_group(ram_64g, carry_1k, cap_4g, 96) == 96, "98K must fit in 1 pass under 4 GiB cap");
    // 128K (128 ubatches = 4608 MiB) -> capped at floor(4096/36) = 113 ubatches -> 2 passes
    const size_t fit_128k = llama_b1::nano_fit_host_carry_group(ram_64g, carry_1k, cap_4g, 128);
    CHECK(fit_128k == 113, "128K must cap at 113 ubatches under 4 GiB cap");
    CHECK((128 + fit_128k - 1) / fit_128k == 2, "128K must need 2 passes under 4 GiB cap");
    // 256K (256 ubatches = 9216 MiB) -> 113 ubatches -> 3 passes
    const size_t fit_256k = llama_b1::nano_fit_host_carry_group(ram_64g, carry_1k, cap_4g, 256);
    CHECK(fit_256k == 113 && (256 + fit_256k - 1) / fit_256k == 3, "256K must need 3 passes under 4 GiB cap");
    // 512K (512 ubatches = 18432 MiB) -> 113 ubatches -> 5 passes
    const size_t fit_512k = llama_b1::nano_fit_host_carry_group(ram_64g, carry_1k, cap_4g, 512);
    CHECK(fit_512k == 113 && (512 + fit_512k - 1) / fit_512k == 5, "512K must need 5 passes under 4 GiB cap");

    // Tight host RAM: 8 GiB available -> (8 - 5)/2 = 1.5 GiB = 1536 MiB -> floor(1536/36) = 42 ubatches
    CHECK(llama_b1::nano_fit_host_carry_group(ram_8g, carry_1k, cap_4g, 96) == 42, "8 GiB RAM must respect 5 GiB safety floor");
    // Below 5 GiB RAM floor -> 0 (host carry refused cleanly)
    CHECK(llama_b1::nano_fit_host_carry_group(ram_4g, carry_1k, cap_4g, 96) == 0, "4 GiB RAM must return 0");
    // Zero-guard checks
    CHECK(llama_b1::nano_fit_host_carry_group(ram_64g, 0, cap_4g, 96) == 0, "zero carry_bytes must return 0");
    CHECK(llama_b1::nano_fit_host_carry_group(ram_64g, carry_1k, cap_4g, 0) == 0, "zero requested must return 0");
    CHECK(llama_b1::nano_vram_carry_min_tokens() == 16384, "VRAM carry crossover should be 16384 tokens");

    // 3. Long-context ubatch step-down ladder (4096 -> 2048 -> 1024 -> 512 -> 0)
    CHECK(llama_b1::smaller_nano_ubatch(8192) == 4096, "8192 should step down to 4096");
    CHECK(llama_b1::smaller_nano_ubatch(4096) == 2048, "4096 should step down to 2048");
    CHECK(llama_b1::smaller_nano_ubatch(2048) == 1024, "2048 should step down to 1024");
    CHECK(llama_b1::smaller_nano_ubatch(1024) == 512,  "1024 should step down to 512");
    CHECK(llama_b1::smaller_nano_ubatch(512)  == 0,    "512 should terminate step-down at 0");

    // 4. Whole-slot cudaHostRegister chunk planning & spare-buffer reuse coverage (512K 144 MiB Nano carry fix)
    {
        const size_t target_32m = size_t(32) << 20;
        const size_t slot_144m  = size_t(144) << 20; // 4096 tok x 3072 x 3 x 4B = 144 MiB
        std::vector<size_t> nano_slots(24, slot_144m);
        const auto chunks_144 = llama_b1::plan_carry_pin_chunks(nano_slots, target_32m);
        CHECK(chunks_144.size() == 24, "24 x 144 MiB slots with 32 MiB target must produce 24 whole-slot chunks");
        std::vector<size_t> offs_144(24), nb_144(24, slot_144m);
        for (size_t i = 0; i < 24; ++i) {
            offs_144[i] = i * slot_144m;
            CHECK(chunks_144[i].first == i * slot_144m && chunks_144[i].second == (i + 1) * slot_144m,
                  "each 144 MiB chunk must match exact slot bounds");
            CHECK((chunks_144[i].first % 65536u) == 0 && ((chunks_144[i].second - chunks_144[i].first) % 65536u) == 0,
                  "each chunk must be 64 KiB page-aligned");
        }
        CHECK(llama_b1::carry_pin_chunks_cover(chunks_144, offs_144, nb_144),
              "144 MiB slots must be covered without straddling");

        // Spare reuse with different slot stride (e.g. 108 MiB) straddles 144 MiB chunk boundary -> MUST reject!
        const size_t slot_108m = size_t(108) << 20;
        std::vector<size_t> offs_bad = { 0, slot_108m, 2 * slot_108m };
        std::vector<size_t> nb_bad   = { slot_108m, slot_108m, slot_108m };
        CHECK(!llama_b1::carry_pin_chunks_cover(chunks_144, offs_bad, nb_bad),
              "straddling spare-buffer reuse must be rejected");

        // Small 4 MiB slots pack 8 per 32 MiB chunk + 3-slot tail chunk
        const size_t slot_4m = size_t(4) << 20;
        std::vector<size_t> small_slots(19, slot_4m);
        const auto chunks_4 = llama_b1::plan_carry_pin_chunks(small_slots, target_32m);
        CHECK(chunks_4.size() == 3, "19 x 4 MiB slots must pack into 3 chunks (32+32+12 MiB)");
        CHECK(chunks_4[0].first == 0 && chunks_4[0].second == (size_t(32) << 20), "chunk 0 = 32 MiB");
        CHECK(chunks_4[1].first == (size_t(32) << 20) && chunks_4[1].second == (size_t(64) << 20), "chunk 1 = 32 MiB");
        CHECK(chunks_4[2].first == (size_t(64) << 20) && chunks_4[2].second == (size_t(76) << 20), "chunk 2 = 12 MiB");
        std::vector<size_t> offs_4(19), nb_4(19, slot_4m);
        for (size_t i = 0; i < 19; ++i) { offs_4[i] = i * slot_4m; }
        CHECK(llama_b1::carry_pin_chunks_cover(chunks_4, offs_4, nb_4),
              "packed 4 MiB slots must all be covered");
    }

    if (g_failures > 0) {
        fprintf(stderr, "test-nano-b1-prefill: %d failures\n", g_failures);
        return 1;
    }
    printf("test-nano-b1-prefill: ALL PASS\n");
    return 0;
}
