// [ENCFIX-C] CPU unit tests for the encoder guards in amp_encfix_c.h (review items 20, 21, 30, 34, 35, 39).
#include "amp_encfix_c.h"

#include <cstdio>
#include <string>

static int g_failures = 0;
#define CHECK(cond, msg) do { if (!(cond)) { fprintf(stderr, "  [FAIL] %s:%d %s\n", __FILE__, __LINE__, msg); ++g_failures; } } while (0)

static void test_mtp_inventory() {
    std::vector<std::pair<std::string, int32_t>> t = {
        { "blk.3.ffn_up_exps.weight", 3 }, { "blk.39.ffn_down_exps.weight", 39 },
        { "blk.40.ffn_up_exps.weight", 40 }, { "blk.40.ffn_down_exps.weight", 40 }, { "blk.40.nextn.eh_proj.weight", 40 }, { "token_embd.weight", -1 } };
    auto v = amp::amp_mtp_routed_expert_tensors(t, 41, 1);
    CHECK(v.size() == 2, "two MTP expert tensors found at blk.40");
    CHECK(!amp::amp_mtp_mismatch_message(v, 41, 1).empty(), "mismatch message is non-empty");
    CHECK(amp::amp_mtp_mismatch_message(v, 41, 1).find("--no-nextn") != std::string::npos, "message names the fix");
    CHECK(amp::amp_mtp_routed_expert_tensors(t, 41, 0).empty(), "no NextN metadata -> nothing to report");
    CHECK(amp::amp_mtp_routed_expert_tensors(t, 40, 1).size() == 3, "n_layers=40: blocks 39 and 40 count as MTP");
    t.resize(2);
    CHECK(amp::amp_mtp_routed_expert_tensors(t, 41, 1).empty(), "trunk-only file passes");
    CHECK(amp::amp_mtp_mismatch_message({}, 41, 1).empty(), "no message when nothing mismatches");
    printf("  [PASS] test_mtp_inventory\n");
}

static void test_step_verdict() {
    CHECK(amp::amp_step_verdict(true, false, false) == amp::AMP_STEP_FAIL, "requested + failed + no waiver = FAIL");
    CHECK(amp::amp_step_verdict(true, false, true) == amp::AMP_STEP_WAIVED, "waiver flag -> WAIVED");
    CHECK(amp::amp_step_verdict(true, true, false) == amp::AMP_STEP_OK, "completed = OK");
    CHECK(amp::amp_step_verdict(false, false, false) == amp::AMP_STEP_OK, "not requested = OK");
    printf("  [PASS] test_step_verdict\n");
}

static void test_nvfp4_shift() {
    CHECK(amp::amp_nvfp4_shift_allowed(0, false), "zero shift is fine");
    CHECK(!amp::amp_nvfp4_shift_allowed(2, false), "nonzero shift refused");
    CHECK(!amp::amp_nvfp4_shift_allowed(-1, false), "negative shift refused");
    CHECK(amp::amp_nvfp4_shift_allowed(2, true), "named override allows it");
    printf("  [PASS] test_nvfp4_shift\n");
}

int main() {
    printf("=== test-encfix-c ===\n");
    test_mtp_inventory();
    test_step_verdict();
    test_nvfp4_shift();
    if (g_failures) { fprintf(stderr, "=== FAILED (%d) ===\n", g_failures); return 1; }
    printf("=== ALL TESTS PASSED ===\n");
    return 0;
}
