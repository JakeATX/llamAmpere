#include "llama-b1.h"
#include "llama-moe-reserve.h"

#include <cmath>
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
    CHECK(!llama_b1::nano_prefill_eligible_raw(
              true, true, true, true, LLAMA_CONTEXT_TYPE_DEFAULT, true, false, false, 1, false, true),
          "tiered host experts (MOE-RAM-TIER / NVMe tier) must NOT be eligible for Nano B1 raw-mmap streaming");
    CHECK(llama_b1::nano_prefill_eligible_raw(
              true, true, true, true, LLAMA_CONTEXT_TYPE_DEFAULT, true, false, false, 1, false, false),
          "non-tiered host experts must remain eligible for Nano B1");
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

    // 5. MoE cache auto-size reserve v2 (no double-count of large_graph_floor, B1-trimmed floor, small-card headless)
    {
        auto near = [](double a, double b) { return std::fabs(a - b) < 1e-6; };
        auto mk_nano = [](double total_mib, double n_ctx, double fit_mib, bool b1_cap, bool v2) {
            llama_moe_reserve::input in;
            in.large_graph_floor   = true;
            in.nano_b1_cap         = b1_cap;
            in.nano_reserve_v2     = v2;
            in.n_ctx               = n_ctx;
            in.ctx_mib_per_k       = b1_cap ? 0.25 : 2.0;
            in.ub_for_reserve      = 512.0;
            in.total_mib           = total_mib;
            in.fit_margin_free_mib = fit_mib;
            return in;
        };

        // Kill switch LLAMA_NANO_RESERVE_V2=0 / LLAMA_DEFAULTS=legacy / explicit =1
        set_env_var("LLAMA_DEFAULTS", nullptr);
        set_env_var("LLAMA_NANO_RESERVE_V2", nullptr);
        CHECK(llama_moe_reserve::nano_reserve_v2_enabled(), "LLAMA_NANO_RESERVE_V2 must default ON");
        set_env_var("LLAMA_NANO_RESERVE_V2", "0");
        CHECK(!llama_moe_reserve::nano_reserve_v2_enabled(), "LLAMA_NANO_RESERVE_V2=0 must disable");
        set_env_var("LLAMA_NANO_RESERVE_V2", nullptr);
        set_env_var("LLAMA_DEFAULTS", "legacy");
        CHECK(!llama_moe_reserve::nano_reserve_v2_enabled(), "LLAMA_DEFAULTS=legacy must disable");
        set_env_var("LLAMA_NANO_RESERVE_V2", "1");
        CHECK(llama_moe_reserve::nano_reserve_v2_enabled(), "explicit LLAMA_NANO_RESERVE_V2=1 must override legacy");
        set_env_var("LLAMA_NANO_RESERVE_V2", nullptr);
        set_env_var("LLAMA_DEFAULTS", nullptr);

        // 24 GB (24,576 MiB): peak = total - reserve + G, G in [280, 345] MiB -> must stay <= 23,300 MiB (line 23,552)
        for (double ctx : { 0.0, 106496.0, 131072.0, 262144.0, 524288.0, 1048576.0 }) {
            for (double fit : { 0.0, 300.0, 500.0, 800.0, 1024.0 }) {
                const auto r = llama_moe_reserve::compute(mk_nano(24576.0, ctx, fit, true, true));
                const double peak_hi = 24576.0 - r.reserve + 345.0;
                CHECK(!r.small_headless, "24 GB must never use small-card headless floor");
                CHECK(peak_hi <= 23300.0, "24 GB peak (G=345) must stay <= 23,300 MiB");
                CHECK(peak_hi <= 23552.0, "24 GB peak (G=345) must stay <= 23,552 MiB");
                CHECK(near(r.reserve, 1624.0 + ctx * 0.25 / 1024.0), "24 GB <=1024 fit must not double-count");
            }
        }
        // Explicit larger --fit-target 2048 must still be honored
        {
            const auto r = llama_moe_reserve::compute(mk_nano(24576.0, 131072.0, 2048.0, true, true));
            CHECK(near(r.reserve, (2048.0 + 128.0 + 384.0) + 32.0), "24 GB fit=2048 must honor requested keep + growth");
        }
        // 24 GB SMALLFIT=1 margin=1024 must not double-count
        {
            auto in = mk_nano(24576.0, 131072.0, 0.0, true, true);
            in.sf_on = true; in.sf_margin_mib = 1024.0; in.sf_guard_mib = 128.0;
            const auto r = llama_moe_reserve::compute(in);
            CHECK(near(r.reserve, 1624.0 + 32.0), "24 GB SMALLFIT=1 headed must not double-count");
        }
        // 24 GB legacy OFF reproduces exact pre-v0.9.2.2 reserve (1906 + 32 + 288 = 2226 at fit=800, 128K)
        {
            const auto r_old = llama_moe_reserve::compute(mk_nano(24576.0, 131072.0, 800.0, true, false));
            CHECK(near(r_old.reserve, 1906.0 + 32.0 + 288.0), "legacy reserve at 24 GB 128K fit=800 must match 2226 MiB");
        }

        // 12 GB headed (12,288 MiB, 104K = 106,496 ctx, ub=512 with nano_b1_cap=true): peak <= 11,150 (line 11,264)
        for (double fit : { 0.0, 800.0, 1024.0 }) {
            const auto r = llama_moe_reserve::compute(mk_nano(12288.0, 106496.0, fit, true, true));
            const double peak_hi = 12288.0 - r.reserve + 345.0;
            CHECK(!r.small_headless, "12 GB headed/unset must use headed floor");
            CHECK(peak_hi <= 11150.0, "12 GB headed peak (G=345) must stay <= 11,150 MiB");
            CHECK(peak_hi <= 11264.0, "12 GB headed peak (G=345) must stay <= 11,264 MiB");
            CHECK(near(r.reserve, 1650.0), "12 GB headed at 104K must reserve 1650 MiB");
        }
        // 12 GB old vs new savings check: old ub=512 (b1_cap=false, fit=800) = 2402 -> new 1650 (+752 MiB)
        {
            const auto r_old = llama_moe_reserve::compute(mk_nano(12288.0, 106496.0, 800.0, false, false));
            const auto r_new = llama_moe_reserve::compute(mk_nano(12288.0, 106496.0, 800.0, true, true));
            CHECK(near(r_old.reserve, 2402.0), "old 12 GB headed ub=512 fit=800 must match 2402 MiB");
            CHECK(near(r_old.reserve - r_new.reserve, 752.0), "12 GB headed fit=800 must reclaim 752 MiB");
        }
        // 12 GB headless (fit=300 or 500): peak <= 11,650 (line 11,788)
        for (double fit : { 300.0, 500.0 }) {
            const auto r = llama_moe_reserve::compute(mk_nano(12288.0, 106496.0, fit, true, true));
            const double peak_hi = 12288.0 - r.reserve + 345.0;
            CHECK(r.small_headless, "12 GB fit=300/500 must select headless floor");
            CHECK(peak_hi <= 11650.0, "12 GB headless peak (G=345) must stay <= 11,650 MiB");
            CHECK(peak_hi <= 11788.0, "12 GB headless peak (G=345) must stay <= 11,788 MiB");
            CHECK(near(r.reserve, 1050.0), "12 GB headless at 104K must reserve 1050 MiB");
        }
        // 12 GB SMALLFIT=1 headed (1024) must override headless fit=300
        {
            auto in = mk_nano(12288.0, 106496.0, 300.0, true, true);
            in.sf_on = true; in.sf_margin_mib = 1024.0; in.sf_guard_mib = 128.0;
            const auto r = llama_moe_reserve::compute(in);
            CHECK(!r.small_headless && near(r.reserve, 1650.0), "explicit headed SMALLFIT must override headless fit=300");
        }
        // 10 GB (10,240 MiB) and 8 GB (8,192 MiB) headed/headless caps
        {
            const auto r10h  = llama_moe_reserve::compute(mk_nano(10240.0, 106496.0, 1024.0, true, true));
            const auto r10hl = llama_moe_reserve::compute(mk_nano(10240.0, 106496.0, 500.0,  true, true));
            const auto r8h   = llama_moe_reserve::compute(mk_nano(8192.0,  106496.0, 1024.0, true, true));
            const auto r8hl  = llama_moe_reserve::compute(mk_nano(8192.0,  106496.0, 500.0,  true, true));
            CHECK(10240.0 - r10h.reserve  + 345.0 <= 9216.0, "10 GB headed must stay <= 9,216 MiB");
            CHECK(10240.0 - r10hl.reserve + 345.0 <= 9740.0, "10 GB headless must stay <= 9,740 MiB");
            CHECK(8192.0  - r8h.reserve   + 345.0 <= 7168.0, "8 GB headed must stay <= 7,168 MiB");
            CHECK(8192.0  - r8hl.reserve  + 345.0 <= 7692.0, "8 GB headless must stay <= 7,692 MiB");
        }
        // large_graph_floor with nano_b1_cap=false keeps 1906 MiB floor AND legacy fit_extra / sf_extra (a132f0c67: non-B1 > 1228 MiB)
        {
            const auto r_fit = llama_moe_reserve::compute(mk_nano(12288.0, 106496.0, 800.0, false, true));
            const auto r_fit_old = llama_moe_reserve::compute(mk_nano(12288.0, 106496.0, 800.0, false, false));
            CHECK(near(r_fit.reserve0, 2114.0) && near(r_fit.fit_extra, 288.0) && near(r_fit.reserve, 2402.0),
                  "large_graph_floor without B1 must keep legacy fit_extra intact");
            CHECK(near(r_fit.reserve, r_fit_old.reserve),
                  "non-B1 reserve v2 must match legacy fit_extra exactly");

            auto sf_in = mk_nano(12288.0, 106496.0, 0.0, false, true);
            sf_in.sf_on = true; sf_in.sf_margin_mib = 1024.0; sf_in.sf_guard_mib = 128.0; sf_in.sf_boot_slack_mib = 384.0;
            auto sf_old = sf_in; sf_old.nano_reserve_v2 = false;
            const auto r_sf = llama_moe_reserve::compute(sf_in);
            CHECK(near(r_sf.sf_extra, 512.0) && near(r_sf.reserve, llama_moe_reserve::compute(sf_old).reserve),
                  "non-B1 reserve v2 must match legacy sf_extra exactly");
        }
        // Normal-path chunk cap prevents 32..511-tok op_offload (~1.63 GiB copy scratch) while moe_cache is resident
        {
            set_env_var("GGML_OP_OFFLOAD_MIN_BATCH", nullptr);
            for (uint32_t ctx : { 106496u, 131072u, 262144u, 524288u, 1048576u }) {
                CHECK(llama_moe_reserve::nano_norm_cap(ctx, true, true) == 16u,
                      "nano_norm_cap with op_offload + reserve v2 must stay <= 16 rows");
            }
            CHECK(llama_moe_reserve::nano_norm_cap(106496u, false, true) == 256u,
                  "nano_norm_cap without op_offload keeps 256 <= 256K");
            CHECK(llama_moe_reserve::nano_norm_cap(524288u, false, true) == 128u,
                  "nano_norm_cap without op_offload keeps 128 at 512K");
            CHECK(llama_moe_reserve::nano_norm_cap(1048576u, false, true) == 64u,
                  "nano_norm_cap without op_offload keeps 64 at 1M");
            CHECK(llama_moe_reserve::nano_norm_cap(106496u, true, false) == 256u,
                  "legacy reserve v2=0 keeps pre-v0.9.2.2 norm_cap 256");
            CHECK(llama_moe_reserve::nano_norm_cap(524288u, true, false) == 128u,
                  "legacy reserve v2=0 keeps pre-v0.9.2.2 norm_cap 128 at 512K");
            set_env_var("GGML_OP_OFFLOAD_MIN_BATCH", "8");
            CHECK(llama_moe_reserve::nano_norm_cap(106496u, true, true) == 7u,
                  "nano_norm_cap must stay strictly below lowered GGML_OP_OFFLOAD_MIN_BATCH=8");
            set_env_var("GGML_OP_OFFLOAD_MIN_BATCH", "1");
            CHECK(llama_moe_reserve::nano_norm_cap(106496u, true, true) == 1u,
                  "nano_norm_cap must clamp to 1 when GGML_OP_OFFLOAD_MIN_BATCH=1");
            set_env_var("GGML_OP_OFFLOAD_MIN_BATCH", "64");
            CHECK(llama_moe_reserve::nano_norm_cap(106496u, true, true) == 16u,
                  "nano_norm_cap must stay capped at 16 rows even when GGML_OP_OFFLOAD_MIN_BATCH=64");
            set_env_var("GGML_OP_OFFLOAD_MIN_BATCH", nullptr);
        }
        // Non-Nano (large_graph_floor=false) and nano_floor_off must be bit-for-bit identical to legacy
        {
            llama_moe_reserve::input ink_new, ink_old;
            ink_new.large_graph_floor = false; ink_new.nano_reserve_v2 = true;
            ink_new.n_ctx = 131072.0; ink_new.ctx_mib_per_k = 2.0; ink_new.ub_for_reserve = 512.0;
            ink_new.total_mib = 12288.0; ink_new.fit_margin_free_mib = 1024.0;
            ink_old = ink_new; ink_old.nano_reserve_v2 = false;
            CHECK(near(llama_moe_reserve::compute(ink_new).reserve, llama_moe_reserve::compute(ink_old).reserve),
                  "non-Nano reserve must be unchanged");

            auto off_new = mk_nano(12288.0, 106496.0, 800.0, true, true);
            off_new.nano_floor_off = true;
            auto off_old = off_new; off_old.nano_reserve_v2 = false;
            CHECK(near(llama_moe_reserve::compute(off_new).reserve, llama_moe_reserve::compute(off_old).reserve),
                  "nano_floor_off reserve must be unchanged");
        }
    }

    // 6. Multi-user B1 opt-in gating (LLAMA_NANO_B1_MU default OFF, explicit ON, isolation policy)
    {
        set_env_var("LLAMA_DEFAULTS", nullptr);
        set_env_var("LLAMA_NANO_B1_PREFILL", nullptr);
        set_env_var("LLAMA_NANO_B1_MU", nullptr);
        set_env_var("LLAMA_NANO_B1_MU_MIN_TOKENS", nullptr);
        set_env_var("LLAMA_NANO_B1_MU_YIELD_WRITERS", nullptr);
        CHECK(llama_b1::nano_mu_enabled(), "LLAMA_NANO_B1_MU must default ON");
        set_env_var("LLAMA_DEFAULTS", "legacy");
        CHECK(!llama_b1::nano_mu_enabled(), "LLAMA_DEFAULTS=legacy must turn LLAMA_NANO_B1_MU off");
        set_env_var("LLAMA_DEFAULTS", nullptr);
        set_env_var("LLAMA_NANO_B1_MU_PASS_TOKENS", nullptr);
        set_env_var("LLAMA_NANO_B1_MU_WRITER_MIN_TOKENS", nullptr);
        CHECK(llama_b1::nano_mu_pass_tokens(16384) == 0, "a prompt within one pass is not capped");
        CHECK(llama_b1::nano_mu_pass_tokens(40000) == 13334, "40000 tokens read in 3 equal passes");
        CHECK(llama_b1::nano_mu_pass_tokens(16385) == 8193, "no short remainder");
        CHECK(llama_b1::nano_mu_writer_min_tokens() == 4096, "default writer minimum");
        set_env_var("LLAMA_NANO_B1_MU_PASS_TOKENS", "0");
        CHECK(llama_b1::nano_mu_pass_tokens(1000000) == 0, "=0 is unbounded");
        set_env_var("LLAMA_NANO_B1_MU_PASS_TOKENS", "100");
        CHECK(llama_b1::nano_mu_pass_max() == 4096, "pass floor");
        set_env_var("LLAMA_NANO_B1_MU_PASS_TOKENS", nullptr);
        CHECK(llama_b1::nano_mu_yield_writers(), "LLAMA_NANO_B1_MU_YIELD_WRITERS must default ON when MU enabled");
        CHECK(llama_b1::nano_mu_min_tokens() == 512, "default nano_mu_min_tokens must follow nano_min_tokens (512)");
        CHECK(!llama_b1::nano_prefill_eligible_raw(true, true, true, true, LLAMA_CONTEXT_TYPE_DEFAULT, true, false, false, 4, false),
              "allow_mu=false must reject n_seq_max=4");
        CHECK(llama_b1::nano_prefill_eligible_raw(true, true, true, true, LLAMA_CONTEXT_TYPE_DEFAULT, true, false, false, 4, true),
              "allow_mu=true must accept 1-GPU host-offloaded causal Nano at n_seq_max=4");
        CHECK(!llama_b1::nano_prefill_eligible_raw(true, false, true, true, LLAMA_CONTEXT_TYPE_DEFAULT, true, false, false, 4, true),
              "allow_mu=true must still reject multi-GPU / tensor-split");
        CHECK(!llama_b1::nano_prefill_eligible_raw(false, true, true, true, LLAMA_CONTEXT_TYPE_DEFAULT, true, false, false, 4, true),
              "allow_mu=true must still reject non-Nano models");
        CHECK(!llama_b1::nano_prefill_eligible_raw(true, true, true, true, LLAMA_CONTEXT_TYPE_MTP, true, false, false, 4, true),
              "allow_mu=true must still reject MTP draft contexts");

        set_env_var("LLAMA_NANO_B1_MU", "1");
        CHECK(llama_b1::nano_mu_enabled(), "LLAMA_NANO_B1_MU=1 must enable MU B1");
        set_env_var("LLAMA_NANO_B1_MU", "0");
        CHECK(!llama_b1::nano_mu_enabled(), "LLAMA_NANO_B1_MU=0 must disable MU B1");
        set_env_var("LLAMA_NANO_B1_MU_MIN_TOKENS", "100");
        CHECK(llama_b1::nano_mu_min_tokens() == 256, "nano_mu_min_tokens must clamp at 256");
        set_env_var("LLAMA_NANO_B1_MU_MIN_TOKENS", "4096");
        CHECK(llama_b1::nano_mu_min_tokens() == 4096, "nano_mu_min_tokens must parse override");
        set_env_var("LLAMA_NANO_B1_MU_YIELD_WRITERS", "0");
        CHECK(!llama_b1::nano_mu_yield_writers(), "LLAMA_NANO_B1_MU_YIELD_WRITERS=0 must disable writer pause");
        set_env_var("LLAMA_NANO_B1_MU", nullptr);
        set_env_var("LLAMA_NANO_B1_MU_MIN_TOKENS", nullptr);
        set_env_var("LLAMA_NANO_B1_MU_YIELD_WRITERS", nullptr);

        set_env_var("LLAMA_CKPT_TAIL", nullptr);
        CHECK(llama_b1::nano_tail_tokens() == 64, "Nano tail checkpoint defaults to 64 tokens before the end");
        set_env_var("LLAMA_CKPT_TAIL", "0");
        CHECK(llama_b1::nano_tail_tokens() == 0, "LLAMA_CKPT_TAIL=0 disables the Nano tail checkpoint");
        set_env_var("LLAMA_CKPT_TAIL", nullptr);
        set_env_var("LLAMA_DEFAULTS", "legacy");
        CHECK(llama_b1::nano_tail_tokens() == 0, "legacy has no Nano tail checkpoint");
        set_env_var("LLAMA_DEFAULTS", nullptr);

        // Isolation decision matrix
        CHECK(!llama_b1::nano_mu_should_isolate(false, true, false, true, 90500, 512), "MU off must never isolate");
        CHECK(!llama_b1::nano_mu_should_isolate(true, false, false, true, 90500, 512), "ineligible ctx must never isolate");
        CHECK(!llama_b1::nano_mu_should_isolate(true, true, false, true, 511, 512), "short prompt < min_tokens must not isolate");
        CHECK(llama_b1::nano_mu_should_isolate(true, true, false, false, 512, 512), "idle writers + >= min_tokens must isolate");
        CHECK(llama_b1::nano_mu_should_isolate(true, true, true, true, 90500, 512), "active writers + yield=1 must isolate");
        CHECK(!llama_b1::nano_mu_should_isolate(true, true, true, true, 90500, 512, true), "writer_turn after solo round must let writers run");
        CHECK(llama_b1::nano_mu_should_isolate(true, true, false, true, 90500, 512, true), "writer_turn with no writers must still isolate");
        CHECK(!llama_b1::nano_mu_should_isolate(true, true, true, false, 90500, 512), "active writers + yield=0 must not isolate");
    }

    // [B1-SHX] shared-expert side-stream overlap gate (opt-in default OFF)
    {
        set_env_var("LLAMA_DEFAULTS", nullptr);
        set_env_var("LLAMA_B1_SHARED_OVERLAP", nullptr);
        CHECK(!llama_b1::shared_overlap_enabled(), "LLAMA_B1_SHARED_OVERLAP must default OFF");
        set_env_var("LLAMA_B1_SHARED_OVERLAP", "1");
        CHECK(llama_b1::shared_overlap_enabled(), "LLAMA_B1_SHARED_OVERLAP=1 must be ON");
        set_env_var("LLAMA_B1_SHARED_OVERLAP", "0");
        CHECK(!llama_b1::shared_overlap_enabled(), "LLAMA_B1_SHARED_OVERLAP=0 must be OFF");
        set_env_var("LLAMA_B1_SHARED_OVERLAP", nullptr);
        set_env_var("LLAMA_DEFAULTS", "legacy");
        CHECK(!llama_b1::shared_overlap_enabled(), "LLAMA_DEFAULTS=legacy must keep shared overlap OFF");
        set_env_var("LLAMA_B1_SHARED_OVERLAP", "1");
        CHECK(llama_b1::shared_overlap_enabled(), "explicit LLAMA_B1_SHARED_OVERLAP=1 must override legacy");
        set_env_var("LLAMA_B1_SHARED_OVERLAP", nullptr);
        set_env_var("LLAMA_DEFAULTS", nullptr);
    }

    // [B1-TAIL] full-tail sweep gate and decision
    {
        set_env_var("LLAMA_DEFAULTS", nullptr);
        set_env_var("LLAMA_B1_FULL_TAIL", nullptr);
        CHECK(llama_b1::full_tail_enabled(), "LLAMA_B1_FULL_TAIL must default ON");
        set_env_var("LLAMA_B1_FULL_TAIL", "0");
        CHECK(!llama_b1::full_tail_enabled(), "LLAMA_B1_FULL_TAIL=0 must be OFF");
        set_env_var("LLAMA_B1_FULL_TAIL", nullptr);
        set_env_var("LLAMA_DEFAULTS", "legacy");
        CHECK(!llama_b1::full_tail_enabled(), "LLAMA_DEFAULTS=legacy must turn the full tail OFF");
        set_env_var("LLAMA_B1_FULL_TAIL", "1");
        CHECK(llama_b1::full_tail_enabled(), "explicit LLAMA_B1_FULL_TAIL=1 must override legacy");
        set_env_var("LLAMA_B1_FULL_TAIL", nullptr);
        set_env_var("LLAMA_DEFAULTS", nullptr);

        // (b1_eligible, full_tail, ckpt_reply, need_embd, warm, eval_cache_end, call_tokens, min_tokens)
        CHECK(llama_b1::should_sweep_full_tail(true, true, false, false, false, 0, 8192, 512),
              "normal long B1 prompt must sweep to the end");
        CHECK(llama_b1::should_sweep_full_tail(true, true, false, false, false, 0, 512, 512),
              "call of exactly min_tokens must sweep");
        CHECK(!llama_b1::should_sweep_full_tail(true, true, true, false, false, 0, 8192, 512),
              "reply checkpoints resume from the end checkpoint: no sweep");
        CHECK(!llama_b1::should_sweep_full_tail(true, true, false, true, false, 0, 8192, 512),
              "embeddings must keep the end split");
        CHECK(!llama_b1::should_sweep_full_tail(true, true, false, false, true, 0, 8192, 512),
              "warm prefill must keep the end split");
        CHECK(!llama_b1::should_sweep_full_tail(true, true, false, false, false, 4096, 8192, 512),
              "an eval-cache stop must keep the end split");
        CHECK(!llama_b1::should_sweep_full_tail(true, true, false, false, false, 0, 511, 512),
              "a call shorter than min_tokens does not run layer-major: no sweep");
        CHECK(!llama_b1::should_sweep_full_tail(true, false, false, false, false, 0, 8192, 512),
              "full_tail=false must never sweep");
        CHECK(!llama_b1::should_sweep_full_tail(false, true, false, false, false, 0, 8192, 512),
              "an ineligible context must never sweep");
        // the end checkpoint rung defaults stay unchanged
        set_env_var("LLAMA_CKPT_TAIL", nullptr);
        CHECK(llama_b1::nano_tail_tokens() == 64, "the full tail must not change the Nano tail rung");
    }

    if (g_failures > 0) {
        fprintf(stderr, "test-nano-b1-prefill: %d failures\n", g_failures);
        return 1;
    }
    printf("test-nano-b1-prefill: ALL PASS\n");
    return 0;
}
