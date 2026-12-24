// CPU unit tests for the encoder guards in amp_encfix_c.h (review items 20, 21, 30, 34, 35, 39).
#include "amp_encfix_c.h"
#include "amp_m5_tiers.h"

#include <array>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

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
    // real repack: all scale codes at 2^13 sit above the NVFP4 window, so the repack needs a nonzero shift -> the guard must refuse
    const int64_t K = 64, M = 1;
    std::vector<uint8_t> src((size_t) (K / 32) * 17, 0x11);
    for (int b = 0; b < K / 32; ++b) src[(size_t) b * 17] = 140; // E8M0 code 140 = 2^13
    std::vector<uint8_t> dst((size_t) (K / 64) * 36);
    amp::AmpM5RepackReport rep; std::string err;
    CHECK(amp::amp_m5_mxfp4_to_nvfp4(src.data(), K, M, amp::AMP_M5_SHIFT_POW2, true, dst.data(), rep, &err), "repack runs");
    CHECK(rep.shift_pow2 != 0 && rep.needs_scale, "this input really needs a shift");
    CHECK(!amp::amp_nvfp4_shift_allowed(rep.shift_pow2, false), "guard refuses the shifted expert");
    for (auto & b : src) b = 0x11;
    for (int b = 0; b < K / 32; ++b) src[(size_t) b * 17] = 127; // 2^0
    CHECK(amp::amp_m5_mxfp4_to_nvfp4(src.data(), K, M, amp::AMP_M5_SHIFT_POW2, true, dst.data(), rep, &err) && rep.shift_pow2 == 0, "in-window expert needs no shift");
    CHECK(amp::amp_nvfp4_shift_allowed(rep.shift_pow2, false), "guard allows the unshifted expert");
    printf("  [PASS] test_nvfp4_shift\n");
}

static void write_file(const std::filesystem::path & p, const std::vector<char> & b) {
    std::ofstream o(p, std::ios::binary | std::ios::trunc);
    o.write(b.data(), (std::streamsize) b.size());
}

static void test_full_content_fingerprint() {
    namespace fs = std::filesystem;
    const fs::path dir = fs::temp_directory_path() / "encfix_c_fp";
    fs::remove_all(dir); fs::create_directories(dir);
    std::vector<char> a((size_t) 10 << 20, 'a');
    std::vector<char> b = a;
    b[(size_t) 6 << 20] = 'b'; // 6 MiB: outside the first 4 MiB and all four old 256 KiB samples
    write_file(dir / "a.gguf", a); write_file(dir / "b.gguf", b);
    std::array<uint8_t, 32> sa{}, sb{}, sa2{}; uint64_t za = 0, zb = 0, za2 = 0;
    CHECK(amp::fingerprint_gguf_header(dir / "a.gguf", sa, za) && amp::fingerprint_gguf_header(dir / "b.gguf", sb, zb), "fingerprints computed");
    CHECK(za == zb && za == a.size(), "same size");
    CHECK(sa != sb, "a one-byte change in an unsampled region changes the identity");
    CHECK(amp::fingerprint_gguf_header(dir / "a.gguf", sa2, za2) && sa == sa2, "stable and memoised for an unchanged file");

    // split GGUF: part 2 changes -> identity changes
    std::vector<char> p1(1 << 20, 'x'), p2(1 << 20, 'y'), p2b = p2; p2b[1000] = 'z';
    write_file(dir / "m-00001-of-00002.gguf", p1); write_file(dir / "m-00002-of-00002.gguf", p2);
    CHECK(amp::gguf_split_parts(dir / "m-00001-of-00002.gguf").size() == 2, "split parts discovered");
    CHECK(amp::gguf_split_parts(dir / "a.gguf").size() == 1, "plain file is one part");
    std::array<uint8_t, 32> s1{}, s2{}; uint64_t z1 = 0, z2 = 0;
    CHECK(amp::fingerprint_gguf_header(dir / "m-00001-of-00002.gguf", s1, z1) && z1 == (2u << 20), "split fingerprint covers both parts' bytes");
    {   // the memo is keyed on (path, size, mtime); a same-size rewrite can keep the old timestamp on coarse-clock filesystems, so move it forward explicitly
        const auto mt_before = fs::last_write_time(dir / "m-00002-of-00002.gguf");
        write_file(dir / "m-00002-of-00002.gguf", p2b);
        fs::last_write_time(dir / "m-00002-of-00002.gguf", mt_before + std::chrono::seconds(2));
    }
    CHECK(amp::fingerprint_gguf_header(dir / "m-00001-of-00002.gguf", s2, z2) && s1 != s2, "a change in a non-first split part changes the identity");
    fs::remove(dir / "m-00002-of-00002.gguf");
    CHECK(!amp::fingerprint_gguf_header(dir / "m-00001-of-00002.gguf", s2, z2), "a missing split part is an error");
    fs::remove_all(dir);
    printf("  [PASS] test_full_content_fingerprint\n");
}

static void test_shard_binding() {
    namespace fs = std::filesystem;
    const fs::path dir = fs::temp_directory_path() / "encfix_c_bind";
    fs::remove_all(dir); fs::create_directories(dir);
    std::vector<char> m(4096);
    for (size_t i = 0; i < m.size(); ++i) m[i] = (char) ((i * 7) ^ (i >> 8) ^ (i / 3));
    write_file(dir / "m.gguf", m);
    std::array<uint8_t, 32> t1{}, t2{}, t1b{};
    CHECK(amp::amp_source_tensor_sha256(dir / "m.gguf", 0, 1024, t1) && amp::amp_source_tensor_sha256(dir / "m.gguf", 1024, 1024, t2), "tensor digests");
    CHECK(t1 != t2, "different tensor bytes -> different digests");
    CHECK(amp::amp_source_tensor_sha256(dir / "m.gguf", 0, 1024, t1b) && t1 == t1b, "digest is stable");
    CHECK(!amp::amp_source_tensor_sha256(dir / "m.gguf", 4000, 1024, t1b), "a read past the end is an error");
    std::array<uint8_t, 32> cfg{}; cfg.fill(7);
    const auto h_a = amp::amp_bind_shard_identity(cfg, "blk.3.ffn_gate_exps.weight", t1);
    const auto h_b = amp::amp_bind_shard_identity(cfg, "blk.4.ffn_gate_exps.weight", t1);
    const auto h_c = amp::amp_bind_shard_identity(cfg, "blk.3.ffn_gate_exps.weight", t2);
    CHECK(h_a != h_b, "same config + weights but another tensor name -> different shard identity (swapped shard files are rejected)");
    CHECK(h_a != h_c, "same name, changed source weights -> different shard identity");
    CHECK(h_a == amp::amp_bind_shard_identity(cfg, "blk.3.ffn_gate_exps.weight", t1), "deterministic");
    CHECK(h_a != cfg, "differs from the unbound config hash (older shards are never accepted)");
    fs::remove_all(dir);
    printf("  [PASS] test_shard_binding\n");
}

static void test_path_alias() {
    namespace fs = std::filesystem;
    const fs::path dir = fs::temp_directory_path() / "encfix_c_alias";
    fs::remove_all(dir); fs::create_directories(dir / "sub");
    write_file(dir / "plan.txt", std::vector<char>(8, 'p'));
    fs::create_hard_link(dir / "plan.txt", dir / "plan_hl.txt");
    fs::create_symlink(dir / "plan.txt", dir / "plan_sl.txt");
    using R = amp::AmpPathRole;
    const std::string pl = (dir / "plan.txt").string();
    CHECK(!amp::amp_find_path_alias({ { "--dump-plan", pl } }, { { "--m5-plan", pl } }).empty(), "dump-plan == m5-plan is refused (the review's trigger)");
    CHECK(!amp::amp_find_path_alias({ { "--dump-plan", (dir / "plan_hl.txt").string() } }, { { "--m5-plan", pl } }).empty(), "hard link is an alias");
    CHECK(!amp::amp_find_path_alias({ { "--dump-plan", (dir / "plan_sl.txt").string() } }, { { "--m5-plan", pl } }).empty(), "symlink is an alias");
    CHECK(!amp::amp_find_path_alias({ { "--out", (dir / "sub" / ".." / "plan.txt").string() } }, { { "--m5-plan", pl } }).empty(), "dotdot path is an alias");
    CHECK(!amp::amp_find_path_alias({ { "--out", (dir / "o.gguf").string() }, { "--m5-report", (dir / "o.gguf").string() } }, {}).empty(), "two outputs on one path");
    CHECK(amp::amp_find_path_alias({ { "--out", (dir / "o.gguf").string() }, { "--dump-plan", "" } }, { { "--model", pl }, { "--ple", "" } }).empty(), "distinct paths and empty paths pass");
    (void) sizeof(R);
    fs::remove_all(dir);
    printf("  [PASS] test_path_alias\n");
}

static void test_nemochonk_polish_seq() {
    CHECK(amp::amp_nemochonk_max_polish_seq(4096, 10) == 409, "Nano: 16,777,216 / (4096 x 10) = 409 tokens");
    CHECK(4096LL * 10 * 512 > 16777216LL, "the old 512 default really overflows the capture limit");
    CHECK(amp::amp_nemochonk_default_polish_seq(4096, 10) == 256, "Nano default is 256");
    CHECK(amp::amp_nemochonk_max_polish_seq(7168, 10) == 234, "Flash-size experts allow fewer tokens");
    CHECK(amp::amp_nemochonk_default_polish_seq(7168, 10) == 234, "default is lowered when 256 does not fit");
    CHECK(amp::amp_nemochonk_max_polish_seq(0, 10) == 0, "unknown layout -> 0");
    printf("  [PASS] test_nemochonk_polish_seq\n");
}

static void test_report_precision() {
    CHECK(amp::amp_fmt_g9(3e-9) != "0.000000" && std::stod(amp::amp_fmt_g9(3e-9)) > 0.0, "a tiny nonzero lost energy stays nonzero in the report");
    CHECK(amp::amp_fmt_g9(0.0) == "0", "zero stays zero");
    printf("  [PASS] test_report_precision\n");
}

int main() {
    printf("=== test-encfix-c ===\n");
    test_mtp_inventory();
    test_step_verdict();
    test_nvfp4_shift();
    test_full_content_fingerprint();
    test_shard_binding();
    test_path_alias();
    test_nemochonk_polish_seq();
    test_report_precision();
    if (g_failures) { fprintf(stderr, "=== FAILED (%d) ===\n", g_failures); return 1; }
    printf("=== ALL TESTS PASSED ===\n");
    return 0;
}
