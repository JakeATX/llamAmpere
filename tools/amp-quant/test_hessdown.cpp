// HESSDOWN CPU tests: full per-expert Hessians for selected cold ffn_down_exps experts.
//   1. rank-k fp32 Gram update vs a naive fp64 reference (zero rows, ragged blocks, several threads)
//   2. selection file round trip, shard split, digest, per-layer map, corrupt-file refusal
//   3. .ampcal kind 5 (MOE_SUBSET_FULL) write / read round trip; non-ascending ids refused
//   4. reconstruct_subset_full: alpha 0 = raw Gram, alpha > 0 shrinks only the off-diagonal by n/(n + alpha K)
//   5. HdOverlay: found / absent / duplicate across files / other-model refusal
//   6. encoder: on a correlated synthetic Hessian, the full-H AIF25_V3 encode has lower true weighted error than the diag-H encode
//   7. llama-amp-quantize end to end (tiny model): --hess-down-full changes ONLY the selected down experts' bytes;
//      without the flag (or with an overlay that selects nothing in the model) the file is byte-identical to the baseline
// Usage: test-hessdown   (part 7 needs llama-amp-quantize next to the binary; skipped loudly when it is missing)
#include "amp_cal_format.h"
#include "amp_encode_provenance.h"
#include "amp_hessdown.h"
#include "amp_portability.h"
#include "ai4_v3_encode.h"
#include "ggml-ai4-decode.h"
#include "ggml.h"
#include "gguf.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <map>
#include <random>
#include <string>
#include <vector>
#ifndef _WIN32
#  include <sys/stat.h>
#  include <fcntl.h>
#endif

namespace f = std::filesystem;
// cmd.exe strips the first and last quote of a command line that starts with a quoted path: wrap the whole line once more.
static int run_cmd(const char * cmd) {
#if defined(_WIN32)
    return std::system((std::string("\"") + cmd + "\"").c_str());
#else
    return std::system(cmd);
#endif
}

static int g_failures = 0;
#define CHECK(cond, msg) do { if (!(cond)) { fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, msg); ++g_failures; } } while (0)

static f::path uniq_dir(const char * tag) {
    std::random_device rd;
    return f::temp_directory_path() / (std::string(tag) + "_" + std::to_string(rd()) + "_" + std::to_string(rd()));
}
static std::string read_all(const f::path & p) {
    std::ifstream ifs(p, std::ios::binary);
    return ifs ? std::string((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>()) : std::string();
}
static bool has(const std::string & hay, const char * needle) { return hay.find(needle) != std::string::npos; }

// ---------------------------------------------------------------------------------------------------------------------
static void test_rank_update() {
    std::mt19937 rng(7u);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (int64_t K : { 1, 5, 37, 130, 259 }) {
        for (int nth : { 1, 3 }) {
            const size_t n_tri = (size_t) K * (size_t) (K + 1) / 2u;
            std::vector<float> tri(n_tri, 0.0f);
            std::vector<double> ref((size_t) (K * K), 0.0);
            for (int blk = 0; blk < 3; ++blk) {
                const int64_t n = blk == 0 ? 13 : (blk == 1 ? 1 : 6);
                std::vector<float> rows((size_t) (n * K));
                for (auto & v : rows) { v = nd(rng); if (v < 0.0f) v = 0.0f; }   // relu-like sparsity: the zero-skip path is exercised
                CHECK(amp::hd_rank_update_f32(tri.data(), K, rows.data(), n, nth), "rank update runs");
                for (int64_t r = 0; r < n; ++r)
                    for (int64_t i = 0; i < K; ++i)
                        for (int64_t j = 0; j < K; ++j) ref[(size_t) (i * K + j)] += (double) rows[(size_t) (r * K + i)] * (double) rows[(size_t) (r * K + j)];
            }
            double max_rel = 0.0;
            size_t idx = 0;
            for (int64_t i = 0; i < K; ++i)
                for (int64_t j = i; j < K; ++j, ++idx) {
                    const double rv = ref[(size_t) (i * K + j)];
                    max_rel = std::max(max_rel, std::fabs((double) tri[idx] - rv) / (1.0 + std::fabs(rv)));
                }
            CHECK(max_rel < 1e-5, "fp32 rank update matches the fp64 Gram (packed upper triangle, row-major)");
        }
    }
    float single = 0.0f;
    CHECK(!amp::hd_rank_update_f32(&single, INT64_MAX, &single, 1, 1), "oversized triangle refused");
    CHECK(!amp::hd_rank_update_f32(&single, 4096, &single, INT64_MAX, 1), "oversized row buffer refused");
    CHECK(!amp::hd_rank_update_f32(nullptr, 4, nullptr, 1, 1), "null input refused");
}

// ---------------------------------------------------------------------------------------------------------------------
static void test_selection(const f::path & dir) {
    const std::vector<amp::HdRankRow> ranked(1024);
    CHECK(amp::hd_select_count(ranked, 4096, 30ull << 30, 0) == 959, "30 GiB holds 959 packed 4096-wide Grams");
    CHECK(amp::hd_select_count(ranked, 4096, 1, 0) == 0, "sub-expert budget selects nothing");
    amp::HdSelection s;
    s.model_hex = std::string(64, 'a'); s.cal_hex = std::string(64, 'b'); s.K = 4096;
    const int L[7] = { 3, 18, 3, 7, 18, 3, 9 }, E[7] = { 10, 4, 2, 500, 0, 511, 9 };
    for (int i = 0; i < 7; ++i) s.entries.push_back({ L[i], E[i], 100.0 - i });
    const f::path p = dir / "s.hdsel";
    std::string err;
    CHECK(amp::hd_write_selection(p.string(), s, &err), "selection writes");
    amp::HdSelection r;
    CHECK(amp::hd_read_selection(p.string(), r, &err), "selection reads");
    CHECK(r.entries.size() == 7 && r.K == 4096 && r.model_hex == s.model_hex && r.entries[3].layer == 7 && r.entries[3].expert == 500, "selection round trips");
    CHECK(amp::hd_selection_digest(r) == amp::hd_selection_digest(s), "digest is stable through the file");
    amp::HdSelection s2 = s; s2.entries[0].expert = 11;
    CHECK(amp::hd_selection_digest(s2) != amp::hd_selection_digest(s), "digest changes with the selection");
    const amp::HdSelection a = amp::hd_shard(s, 0, 2), b = amp::hd_shard(s, 1, 2);
    CHECK(a.entries.size() == 4 && b.entries.size() == 3 && a.entries[1].layer == 3 && a.entries[1].expert == 2, "shards split by rank parity and cover everything");
    std::map<int32_t, std::vector<int32_t>> by;
    CHECK(amp::hd_by_layer(s, by, &err) && by.size() == 4 && by[3] == std::vector<int32_t>({ 2, 10, 511 }) && by[18] == std::vector<int32_t>({ 0, 4 }), "per-layer ids are sorted");
    amp::HdSelection d = s; d.entries.push_back({ 3, 10, 1.0 });
    CHECK(!amp::hd_by_layer(d, by, &err), "a duplicate (layer, expert) is refused");
    { std::ofstream o(dir / "bad.hdsel"); o << read_all(p).substr(0, read_all(p).size() / 2); }
    CHECK(!amp::hd_read_selection((dir / "bad.hdsel").string(), r, &err), "a truncated selection is refused");
    CHECK(!amp::hd_read_selection((dir / "missing.hdsel").string(), r, &err), "a missing selection is refused");
}

// ---------------------------------------------------------------------------------------------------------------------
// kind-5 group: ids {1, 3} of E=5, K=4; slot s holds H = diag(d) + off-diagonal c_s
static amp::AmpHessGroupData mk_subset(uint32_t gid, const std::string & name, std::vector<int32_t> ids, int64_t K, int64_t E, float off) {
    amp::AmpHessGroupData g;
    g.group_id = gid; g.rep_name = name; g.K = K; g.n_experts = E; g.kind = amp::AMP_HESS_MOE_SUBSET_FULL; g.shared_ntok = 99.0;
    g.subset_ids = ids;
    const size_t n_tri = (size_t) (K * (K + 1) / 2);
    for (size_t s = 0; s < ids.size(); ++s)
        for (int64_t i = 0; i < K; ++i)
            for (int64_t j = i; j < K; ++j) g.expert_triu_f32.push_back(i == j ? (float) (2.0 + (double) i + (double) s) : off * (float) (s + 1));
    (void) n_tri;
    for (int64_t e = 0; e < E; ++e) { g.expert_counts.push_back((uint64_t) (4 * (e + 1))); g.raw_expert_counts.push_back((uint64_t) (8 * (e + 1))); }
    return g;
}

static bool write_cal(const f::path & p, const std::array<uint8_t, 32> & msha, const std::vector<amp::AmpHessGroupData> & groups, std::string & err, bool degraded = false) {
    amp::AmpCalMetadata meta;
    meta.arch = "qwen4exp"; meta.model_sha256 = msha; meta.model_file_size = 1; meta.n_tokens_cal = 10; meta.n_layers = 1; meta.degraded = degraded;
    amp::AmpCalWriter w;
    if (!w.open(p.string(), meta, &err)) return false;
    for (const auto & g : groups) if (!w.write_hess_group(g, &err)) return false;
    return w.finalize(meta, &err);
}

static void test_format_and_reconstruct(const f::path & dir) {
    const std::array<uint8_t, 32> msha{ 1, 2, 3 };
    std::string err;
    const f::path p = dir / "sub.ampcal";
    CHECK(write_cal(p, msha, { mk_subset(0, "blk.0.ffn_down_exps.weight", { 1, 3 }, 4, 5, 0.5f) }, err), "kind-5 group writes");
    amp::AmpCalReader r;
    CHECK(r.open(p.string(), &err), "kind-5 file opens");
    amp::AmpHessGroupData g;
    CHECK(r.load_hess_group(0, g, &err), "kind-5 group loads");
    {
        amp::AmpHessGroupData gc;
        CHECK(r.load_hess_group_counts(0, gc, &err) && gc.expert_counts == g.expert_counts && gc.raw_expert_counts == g.raw_expert_counts, "kind-5 counts-only load matches");
    }
    CHECK(g.kind == amp::AMP_HESS_MOE_SUBSET_FULL && g.subset_ids == std::vector<int32_t>({ 1, 3 }) && g.expert_triu_f32.size() == 20u && g.expert_counts.size() == 5u &&
          g.raw_expert_counts[4] == 40u && g.expert_triu_f32[10] == 3.0f, "kind-5 content round trips");
    CHECK(amp::AmpCalReader::subset_slot(g, 3) == 1 && amp::AmpCalReader::subset_slot(g, 2) == -1 && amp::AmpCalReader::subset_slot(g, 0) == -1, "subset_slot");

    std::vector<double> H, d;
    CHECK(amp::AmpCalReader::reconstruct_subset_full(g, 3, 0.0, H, d) && H.size() == 16u && d.size() == 4u, "alpha 0 reconstructs");
    CHECK(std::fabs(H[1] - 1.0) < 1e-12 && std::fabs(H[4] - 1.0) < 1e-12 && std::fabs(H[0] - 3.0) < 1e-12 && std::fabs(d[3] - 6.0) < 1e-12, "alpha 0 = raw Gram (slot 1: off 1.0, diag 3..6)");
    // expert 3 Kish count = 16, K = 4, alpha 1: w = 16 / 20
    CHECK(amp::AmpCalReader::reconstruct_subset_full(g, 3, 1.0, H, d), "alpha 1 reconstructs");
    CHECK(std::fabs(H[1] - 0.8) < 1e-12 && std::fabs(H[0] - 3.0) < 1e-12 && std::fabs(H[15] - 6.0) < 1e-12, "alpha 1: off-diagonal x n/(n+K), diagonal unchanged");
    CHECK(!amp::AmpCalReader::reconstruct_subset_full(g, 2, 1.0, H, d), "an expert outside the subset is refused");
    std::vector<double> dd;
    CHECK(amp::AmpCalReader::reconstruct_slice_diag(g, 1, dd) && dd.size() == 4u && std::fabs(dd[2] - 4.0) < 1e-12, "diag path reads the subset slot's diagonal");
    std::vector<double> H2, d2;
    CHECK(amp::AmpCalReader::reconstruct_slice_hess(g, 1, H2, d2) && H2.size() == 16u, "reconstruct_slice_hess serves kind 5");

    amp::AmpCalWriter legacy;
    legacy.set_output_version(amp::AMPCAL_VERSION_V3);
    CHECK(legacy.open((dir / "legacy.ampcal").string(), {}, &err) && !legacy.write_hess_group(g, &err), "v3 cannot represent a subset group");
    auto gated = g;
    gated.has_gate_mass = 1;
    gated.gate_sum.assign(5, 2.0);
    gated.gate_sq.assign(5, 1.0);
    const auto gp = dir / "gated.ampcal";
    amp::AmpCalReader gr;
    amp::AmpHessGroupData loaded;
    CHECK(write_cal(gp, msha, { gated }, err) && gr.open(gp.string(), &err) && gr.load_hess_group(0, loaded, &err) &&
          loaded.has_gate_mass && loaded.gate_sum == gated.gate_sum && loaded.gate_sq == gated.gate_sq, "v4 gate tail round trips");
    gated.raw_expert_counts.pop_back();
    CHECK(!write_cal(dir / "short_counts.ampcal", msha, { gated }, err), "subset requires every raw count");

    amp::AmpHessGroupData bad = mk_subset(0, "blk.0.ffn_down_exps.weight", { 3, 1 }, 4, 5, 0.5f);
    CHECK(!write_cal(dir / "bad1.ampcal", msha, { bad }, err), "non-ascending subset ids are refused by the writer");
    bad = mk_subset(0, "blk.0.ffn_down_exps.weight", { 1, 5 }, 4, 5, 0.5f);
    CHECK(!write_cal(dir / "bad2.ampcal", msha, { bad }, err), "an id >= n_experts is refused by the writer");
    bad = mk_subset(0, "blk.0.ffn_down_exps.weight", { 1, 3 }, 4, 5, 0.5f); bad.expert_triu_f32.pop_back();
    CHECK(!write_cal(dir / "bad3.ampcal", msha, { bad }, err), "a short Gram array is refused by the writer");
}

// ---------------------------------------------------------------------------------------------------------------------
static void test_overlay(const f::path & dir) {
    const std::array<uint8_t, 32> msha{ 9, 9, 9 }, other{ 4, 4 };
    std::string err;
    const f::path a = dir / "ov_a.ampcal", b = dir / "ov_b.ampcal", c = dir / "ov_c.ampcal", plain = dir / "ov_plain.ampcal";
    const std::string tn = "blk.0.ffn_down_exps.weight";
    CHECK(write_cal(a, msha, { mk_subset(0, tn, { 1 }, 4, 5, 0.25f) }, err), "overlay a");
    CHECK(write_cal(b, msha, { mk_subset(0, tn, { 3 }, 4, 5, 0.25f) }, err), "overlay b");
    CHECK(write_cal(c, msha, { mk_subset(0, tn, { 3, 4 }, 4, 5, 0.25f) }, err), "overlay c");
    amp::AmpHessGroupData dg; dg.group_id = 0; dg.rep_name = tn; dg.K = 4; dg.n_experts = 5; dg.kind = amp::AMP_HESS_DIAG_ONLY; dg.shared_ntok = 1.0;
    dg.diag_f64.assign(20u, 1.0); dg.expert_counts.assign(5u, 3u); dg.raw_expert_counts.assign(5u, 3u);
    CHECK(write_cal(plain, msha, { dg }, err), "plain diag cal");

    std::vector<std::string> paths;
    double alpha = 1.0;
    CHECK(!amp::hd_parse_paths("", paths) && !amp::hd_parse_paths("a,,b", paths) && amp::hd_parse_paths("a,b", paths) && paths.size() == 2, "overlay list requires paths");
    CHECK(!amp::hd_parse_shrink("bad", alpha) && !amp::hd_parse_shrink("1x", alpha) && amp::hd_parse_shrink("0", alpha) && alpha == 0, "raw Gram needs explicit zero");
    amp::HdOverlay ov;
    CHECK(ov.open({ a.string(), b.string() }, msha, &err), "two shard overlays open");
    std::vector<double> H, d;
    CHECK(ov.lookup(tn, 4, 5, 1, 1.0, H, d, &err) == 1 && H.size() == 16u, "expert in shard a found");
    CHECK(ov.lookup(tn, 4, 5, 3, 1.0, H, d, &err) == 1, "expert in shard b found");
    CHECK(ov.lookup(tn, 4, 5, 2, 1.0, H, d, &err) == 0 && H.empty() && d.empty(), "unselected expert absent (diag path stays)");
    CHECK(ov.lookup(tn, 4, 6, 1, 1.0, H, d, &err) == -1, "shape checked on cache hits");
    CHECK(ov.lookup("blk.1.ffn_down_exps.weight", 4, 5, 1, 1.0, H, d, &err) == 0, "other tensor absent");
    CHECK(ov.lookup(tn, 4, 6, 1, 1.0, H, d, &err) == -1, "shape mismatch is an error");
    CHECK(ov.n_hits() == 2u, "hit counter");
    amp::HdOverlay dup;
    CHECK(dup.open({ b.string(), c.string() }, msha, &err) && dup.lookup(tn, 4, 5, 3, 1.0, H, d, &err) == -1 && has(err, "two overlay files"), "an expert held twice is an error");
    amp::HdOverlay wrong;
    CHECK(!wrong.open({ a.string() }, other, &err) && has(err, "another model"), "an overlay from another model is refused");
    amp::HdOverlay nosub;
    CHECK(!nosub.open({ plain.string() }, msha, &err) && has(err, "no MOE_SUBSET_FULL"), "a non-subset cal is refused as an overlay");
    amp::HdOverlay ida, idb;
    CHECK(ida.open({ a.string() }, msha, &err) && idb.open({ b.string() }, msha, &err) && ida.identity() != idb.identity(), "overlay identity differs per file");
    const f::path deg = dir / "ov_deg.ampcal";
    CHECK(write_cal(deg, msha, { mk_subset(0, tn, { 1 }, 4, 5, 0.25f) }, err, /*degraded=*/true), "degraded overlay writes");
    amp::HdOverlay d_refuse, d_accept, d_wrong;
    CHECK(!d_refuse.open({ deg.string() }, msha, &err) && has(err, "DEGRADED"), "degraded overlay is refused by default");
    CHECK(d_accept.open({ deg.string() }, msha, &err, /*allow_degraded=*/true) && d_accept.lookup(tn, 4, 5, 1, 1.0, H, d, &err) == 1, "degraded overlay opens with explicit allow_degraded");
    CHECK(d_accept.any_degraded() && !ov.any_degraded(), "any_degraded reflects overlay degraded header flag");
    CHECK(!d_wrong.open({ deg.string() }, other, &err, /*allow_degraded=*/true) && has(err, "another model"), "allow_degraded never waives model fingerprint mismatch");
    amp::HdOverlay sz_ok, sz_bad, sz_bad_deg;
    CHECK(sz_ok.open({ a.string() }, msha, &err, false, /*expect_model_size=*/1u), "overlay opens when model_file_size matches");
    CHECK(!sz_bad.open({ a.string() }, msha, &err, false, /*expect_model_size=*/999u) && has(err, "another model"), "overlay refused when model_file_size differs");
    CHECK(!sz_bad_deg.open({ deg.string() }, msha, &err, /*allow_degraded=*/true, /*expect_model_size=*/999u) && has(err, "another model"), "allow_degraded never waives model_file_size mismatch");
    const std::vector<uint64_t> same_raw = { 8, 16, 24, 32, 40 };
    const std::vector<uint64_t> diff_raw = { 8, 999, 24, 32, 40 };
    uint64_t ov_eff = 0;
    CHECK(sz_ok.lookup(tn, 4, 5, 1, 1.0, H, d, &err, &same_raw, &ov_eff) == 1 && sz_ok.n_count_mismatches() == 0u && ov_eff == 8u, "matching main raw counts record 0 mismatches and expose overlay effective count");
    ov_eff = 0;
    CHECK(sz_ok.lookup(tn, 4, 5, 1, 1.0, H, d, &err, &diff_raw, &ov_eff) == 1 && sz_ok.n_count_mismatches() == 1u && ov_eff == 8u, "mismatched main raw counts warn and still expose overlay effective count");
    std::set<std::pair<std::string, int32_t>> exp_tgts;
    CHECK(ov.expected_targets(exp_tgts, &err) && exp_tgts.size() == 2u && exp_tgts.count({ tn, 1 }) && exp_tgts.count({ tn, 3 }), "expected_targets collects all overlay (tensor, expert) pairs");
    CHECK(!dup.expected_targets(exp_tgts, &err) && has(err, "two overlay files"), "expected_targets detects cross-file duplicates");
    amp::AmpCalMetadata clean_m, deg_m; clean_m.degraded = false; deg_m.degraded = true;
    CHECK(amp::amp_check_degraded_cal(clean_m, "clean.ampcal", "calibration", false, &err), "shared gate accepts clean cal");
    CHECK(!amp::amp_check_degraded_cal(deg_m, "deg.ampcal", "calibration", false, &err) && has(err, "DEGRADED"), "shared gate refuses degraded cal without override");
    CHECK(amp::amp_check_degraded_cal(deg_m, "deg.ampcal", "calibration", true, &err), "shared gate accepts degraded cal with override");
}

static void test_fp_cache(const f::path & dir) {
    const f::path cache = dir / "gguf_fp.cache";
    const f::path g1 = dir / "model_a.gguf";
    const f::path g2 = dir / "model_b.gguf";
    { std::ofstream o(g1, std::ios::binary); o << std::string(128, 'A'); }

    std::array<uint8_t, 32> ref_sha{}, sha{};
    uint64_t ref_sz = 0, sz = 0;
    bool hit = false;
    std::string warn;
    CHECK(amp::fingerprint_gguf_header(g1, ref_sha, ref_sz), "reference gguf fingerprint");
    CHECK(amp::fingerprint_gguf_header_cached(g1, cache, sha, sz, &hit, &warn) && !hit && sha == ref_sha && sz == ref_sz && warn.empty(), "first cached lookup misses and populates cache");
    CHECK(amp::fingerprint_gguf_header_cached(g1, cache, sha, sz, &hit, &warn) && hit && sha == ref_sha && sz == ref_sz, "second cached lookup hits cache");

    // 1. Invalidate on mtime_ns change (even with identical size)
#ifndef _WIN32
    struct stat st0{};
    CHECK(::stat(g1.c_str(), &st0) == 0, "stat g1");
    {
        struct timespec ts[2] = { st0.st_atim, st0.st_mtim };
        ts[1].tv_nsec = (ts[1].tv_nsec + 123456) % 1000000000L;
        if (ts[1].tv_nsec == st0.st_mtim.tv_nsec) ts[1].tv_sec += 1;
        CHECK(::utimensat(AT_FDCWD, g1.c_str(), ts, 0) == 0, "bump mtime_ns");
    }
#else
    f::last_write_time(g1, f::last_write_time(g1) + std::chrono::seconds(2));
#endif
    CHECK(amp::fingerprint_gguf_header_cached(g1, cache, sha, sz, &hit, &warn) && !hit && sha == ref_sha, "mtime_ns change invalidates fp cache");
    CHECK(amp::fingerprint_gguf_header_cached(g1, cache, sha, sz, &hit, &warn) && hit && sha == ref_sha, "updated mtime hits cache again");

    // 2. Invalidate on file_size change even when mtime is restored identically
#ifndef _WIN32
    struct stat st1{};
    CHECK(::stat(g1.c_str(), &st1) == 0, "stat g1 before resize");
#endif
    { std::ofstream o(g1, std::ios::binary | std::ios::app); o << "EXTRA_BYTES"; }
#ifndef _WIN32
    {
        struct timespec ts[2] = { st1.st_atim, st1.st_mtim };
        CHECK(::utimensat(AT_FDCWD, g1.c_str(), ts, 0) == 0, "restore exact mtime after resize");
    }
#endif
    std::array<uint8_t, 32> ref_sha2{}; uint64_t ref_sz2 = 0;
    CHECK(amp::fingerprint_gguf_header(g1, ref_sha2, ref_sz2) && ref_sha2 != ref_sha && ref_sz2 == ref_sz + 11u, "resized file reference fingerprint");
    CHECK(amp::fingerprint_gguf_header_cached(g1, cache, sha, sz, &hit, &warn) && !hit && sha == ref_sha2 && sz == ref_sz2, "file_size change invalidates fp cache even with restored mtime");

    // 3. Invalidate on basename change with identical content, size, and mtime
    f::copy_file(g1, g2, f::copy_options::overwrite_existing);
#ifndef _WIN32
    {
        struct timespec ts[2] = { st1.st_atim, st1.st_mtim };
        CHECK(::utimensat(AT_FDCWD, g2.c_str(), ts, 0) == 0, "copy exact mtime to g2");
    }
#endif
    std::array<uint8_t, 32> ref_g2{}; uint64_t sz_g2 = 0;
    CHECK(amp::fingerprint_gguf_header(g2, ref_g2, sz_g2) && ref_g2 != ref_sha2, "different basename gives different fingerprint");
    CHECK(amp::fingerprint_gguf_header_cached(g2, cache, sha, sz, &hit, &warn) && !hit && sha == ref_g2 && sz == sz_g2, "basename change invalidates fp cache");
    CHECK(amp::fingerprint_gguf_header_cached(g2, cache, sha, sz, &hit, &warn) && hit && sha == ref_g2, "new basename caches cleanly");

    // 4. Split GGUF: modifying part 2 invalidates cache
    const f::path sp1 = dir / "split-00001-of-00002.gguf";
    const f::path sp2 = dir / "split-00002-of-00002.gguf";
    { std::ofstream o1(sp1, std::ios::binary); o1 << std::string(64, '1'); }
    { std::ofstream o2(sp2, std::ios::binary); o2 << std::string(64, '2'); }
    std::array<uint8_t, 32> sp_ref{}; uint64_t sp_sz = 0;
    CHECK(amp::fingerprint_gguf_header(sp1, sp_ref, sp_sz), "split ref fingerprint");
    CHECK(amp::fingerprint_gguf_header_cached(sp1, cache, sha, sz, &hit, &warn) && !hit && sha == sp_ref, "split miss");
    CHECK(amp::fingerprint_gguf_header_cached(sp1, cache, sha, sz, &hit, &warn) && hit && sha == sp_ref, "split hit");
    { std::ofstream o2(sp2, std::ios::binary | std::ios::app); o2 << "Z"; }
    std::array<uint8_t, 32> sp_ref2{}; uint64_t sp_sz2 = 0;
    CHECK(amp::fingerprint_gguf_header(sp1, sp_ref2, sp_sz2) && sp_ref2 != sp_ref, "split part2 modified ref");
    CHECK(amp::fingerprint_gguf_header_cached(sp1, cache, sha, sz, &hit, &warn) && !hit && sha == sp_ref2 && sz == sp_sz2, "split part2 change invalidates fp cache");

    // 5. Corrupt cache file recovers cleanly
    { std::ofstream cf(cache, std::ios::binary | std::ios::trunc); cf << "corrupt\tnothex\npartial_line"; }
    CHECK(amp::fingerprint_gguf_header_cached(g2, cache, sha, sz, &hit, &warn) && !hit && sha == ref_g2, "corrupt cache misses and recomputes exact sha256");
    CHECK(amp::fingerprint_gguf_header_cached(g2, cache, sha, sz, &hit, &warn) && hit && sha == ref_g2, "repaired cache hits afterwards");
}

// ---------------------------------------------------------------------------------------------------------------------
// True Hessian with strong column correlation (what a diagonal cannot see). W ~ N(0, 0.05).
static double true_werr(const std::vector<float> & W, const std::vector<float> & Wh, const std::vector<double> & H, int64_t M, int64_t K) {
    double err = 0.0, sig = 0.0;
    std::vector<double> e((size_t) K), w((size_t) K);
    for (int64_t r = 0; r < M; ++r) {
        for (int64_t i = 0; i < K; ++i) { e[(size_t) i] = (double) W[(size_t) (r * K + i)] - (double) Wh[(size_t) (r * K + i)]; w[(size_t) i] = W[(size_t) (r * K + i)]; }
        for (int64_t i = 0; i < K; ++i) {
            double he = 0.0, hw = 0.0;
            for (int64_t j = 0; j < K; ++j) { he += H[(size_t) (i * K + j)] * e[(size_t) j]; hw += H[(size_t) (i * K + j)] * w[(size_t) j]; }
            err += e[(size_t) i] * he; sig += w[(size_t) i] * hw;
        }
    }
    return err / sig;
}

static void test_encoder_gain() {
    const int64_t M = 32, K = 512;
    const ggml_type t = GGML_TYPE_AIF25_V3;
    std::mt19937 rng(2026u);
    std::normal_distribution<double> nd(0.0, 1.0);
    // H = X^T X / n from n = 3K rows of x = A z (A low-rank-plus-noise mixing, then squared-relu-like positive bias on a few columns)
    const int64_t n = 3 * K, R = 24;
    std::vector<double> A((size_t) (K * R));
    for (auto & v : A) v = nd(rng);
    std::vector<double> H((size_t) (K * K), 0.0);
    std::vector<double> x((size_t) K), z((size_t) R);
    for (int64_t s = 0; s < n; ++s) {
        for (auto & v : z) v = nd(rng);
        for (int64_t i = 0; i < K; ++i) {
            double acc = 0.3 * nd(rng);
            for (int64_t q = 0; q < R; ++q) acc += A[(size_t) (i * R + q)] * z[(size_t) q];
            x[(size_t) i] = acc;
        }
        for (int64_t i = 0; i < K; ++i) {
            const double xi = x[(size_t) i];
            for (int64_t j = 0; j < K; ++j) H[(size_t) (i * K + j)] += xi * x[(size_t) j];
        }
    }
    for (auto & v : H) v /= (double) n;
    std::vector<double> hd((size_t) K);
    for (int64_t i = 0; i < K; ++i) hd[(size_t) i] = H[(size_t) (i * K + i)];

    std::vector<float> W((size_t) (M * K));
    std::normal_distribution<float> wd(0.0f, 0.05f);
    for (auto & v : W) v = wd(rng);

    const int rb = ai4_v3_rot_size(t, K);
    ai4_v3_hess_plan pf, pd;
    CHECK(ai4_v3_build_hess_plan_fp64(H.data(), K, rb, t, 0.05, nullptr, pf), "full-H plan");
    CHECK(ai4_v3_build_hess_plan_diag_fp64(hd.data(), K, rb, t, 0.05, nullptr, pd), "diag-H plan");
    ai4_v3_encode_opts o;
    o.ldlq_mode = AI4_V3_LDLQ_AUTO; o.mm_iters = 2; o.refine_passes = 2; o.hess_scale = true; o.n_threads = 2;
    const size_t nb = ai4_v3_tensor_nbytes(t, M, K);
    std::vector<uint8_t> ef(nb), ed(nb);
    CHECK(ai4_v3_cpu_encode_tensor_ex(t, W.data(), M, K, &pf, nullptr, o, ef.data(), nb), "full-H encode");
    CHECK(ai4_v3_cpu_encode_tensor_ex(t, W.data(), M, K, &pd, nullptr, o, ed.data(), nb), "diag-H encode");
    std::vector<float> wf((size_t) (M * K)), wdq((size_t) (M * K));
    const size_t slab_b = nb / (size_t) (M / 16);
    for (int64_t g = 0; g < M / 16; ++g) {
        CHECK(ggml_ai4_dequantize_slab(t, ef.data() + (size_t) g * slab_b, K, 0, wf.data() + (size_t) (g * 16 * K)), "dequant full");
        CHECK(ggml_ai4_dequantize_slab(t, ed.data() + (size_t) g * slab_b, K, 0, wdq.data() + (size_t) (g * 16 * K)), "dequant diag");
    }
    const double ef_w = true_werr(W, wf, H, M, K), ed_w = true_werr(W, wdq, H, M, K);
    printf("[test-hessdown] correlated H, AIF25_V3 %lldx%lld: true weighted rel error diag-H %.5f -> full-H %.5f (%.1f%% lower)\n",
           (long long) M, (long long) K, ed_w, ef_w, 100.0 * (1.0 - ef_w / ed_w));
    CHECK(ef_w < 0.9 * ed_w, "full-H encode beats diag-H by > 10% in true weighted error on a correlated Hessian");
}

// ---------------------------------------------------------------------------------------------------------------------
static f::path sibling(const std::string & self, const char * name) {
    f::path p = f::path(self).parent_path() / name;
#if defined(_WIN32)
    p += ".exe";
#endif
    return p;
}
static uint32_t g_rng = 99u;
static uint32_t rnd() { g_rng = g_rng * 1664525u + 1013904223u; return g_rng >> 8; }

struct TensorBytes { std::string name; std::vector<uint8_t> bytes; int64_t ne2 = 1; };
static bool read_tensors(const f::path & p, std::vector<TensorBytes> & out) {
    struct ggml_context * mc = nullptr;
    struct gguf_init_params gp = { true, &mc };
    struct gguf_context * g = gguf_init_from_file(p.string().c_str(), gp);
    if (!g) return false;
    std::ifstream fin(p, std::ios::binary);
    const size_t off = gguf_get_data_offset(g);
    for (int64_t i = 0; i < gguf_get_n_tensors(g); ++i) {
        TensorBytes tb;
        tb.name = gguf_get_tensor_name(g, i);
        const ggml_tensor * t = ggml_get_tensor(mc, tb.name.c_str());
        tb.ne2 = t ? t->ne[2] : 1;
        tb.bytes.resize(gguf_get_tensor_size(g, i));
        fin.seekg((std::streamoff) (off + gguf_get_tensor_offset(g, i)));
        fin.read((char *) tb.bytes.data(), (std::streamsize) tb.bytes.size());
        out.push_back(std::move(tb));
    }
    gguf_free(g);
    ggml_free(mc);
    return (bool) fin;
}

static void test_quantize_e2e(const std::string & self, const f::path & work) {
    const f::path quant = sibling(self, "llama-amp-quantize");
    if (!f::exists(quant)) { fprintf(stderr, "SKIP-LOUD: part 7 needs llama-amp-quantize next to test-hessdown\n"); CHECK(false, "llama-amp-quantize missing"); return; }
    const int64_t LAT = 256, FF = 512, NE = 8;
    const f::path src = work / "tiny.gguf", cal = work / "tiny.ampcal", ovl = work / "tiny_ovl.ampcal", ovl_none = work / "tiny_ovl_none.ampcal", plan = work / "tiny.plan";
    {
        struct ggml_init_params bp = { 64u * 1024u * 1024u, nullptr, false };
        struct ggml_context * bctx = ggml_init(bp);
        auto mk = [&](const char * name, int64_t K, int64_t M, int64_t E) {
            ggml_tensor * t = E > 1 ? ggml_new_tensor_3d(bctx, GGML_TYPE_F32, K, M, E) : (M == 1 ? ggml_new_tensor_1d(bctx, GGML_TYPE_F32, K) : ggml_new_tensor_2d(bctx, GGML_TYPE_F32, K, M));
            ggml_set_name(t, name);
            float * p = (float *) t->data;
            for (int64_t i = 0; i < ggml_nelements(t); ++i) p[i] = (M == 1 && E <= 1) ? 1.0f : ((float) (rnd() % 2001) - 1000.0f) * 1e-3f;
            return t;
        };
        struct gguf_context * g = gguf_init_empty();
        gguf_set_val_str(g, "general.architecture", "qwen4exp");
        gguf_set_val_u32(g, "qwen4exp.block_count", 1u);
        gguf_set_val_u32(g, "qwen4exp.expert_used_count", 1u);
        gguf_set_val_u32(g, "qwen4exp.attention.head_count_kv", 4u);
        gguf_set_val_u32(g, "qwen4exp.attention.key_length", 128u);
        gguf_add_tensor(g, mk("token_embd.weight", LAT, 64, 1));
        gguf_add_tensor(g, mk("output_norm.weight", LAT, 1, 1));
        gguf_add_tensor(g, mk("output.weight", LAT, 64, 1));
        gguf_add_tensor(g, mk("blk.0.attn_norm.weight", LAT, 1, 1));
        gguf_add_tensor(g, mk("blk.0.ffn_gate_up_exps.weight", LAT, 2 * FF, NE));
        gguf_add_tensor(g, mk("blk.0.ffn_down_exps.weight", FF, LAT, NE));
        gguf_write_to_file(g, src.string().c_str(), false);
        gguf_free(g);
        ggml_free(bctx);
    }
    std::array<uint8_t, 32> msha{}; uint64_t msz = 0;
    CHECK(amp::fingerprint_gguf_header(src, msha, msz), "fingerprint");
    std::string err;
    {
        amp::AmpCalMetadata meta; meta.arch = "qwen4exp"; meta.model_file_size = msz; meta.model_sha256 = msha; meta.n_tokens_cal = 1290; meta.n_chunks = 1; meta.n_layers = 1;
        amp::AmpTensorRecord t0, t1;
        t0.name = "blk.0.ffn_gate_up_exps.weight"; t0.ne[0] = LAT; t0.ne[1] = 2 * FF; t0.ne[2] = NE; t0.layer_idx = 0; t0.hess_group_id = 0; t0.role_flags = amp::AMP_ROLE_MOE_EXPERT | amp::AMP_ROLE_FFN; t0.is_moe_3d = 1;
        t1.name = "blk.0.ffn_down_exps.weight";    t1.ne[0] = FF;  t1.ne[1] = LAT;    t1.ne[2] = NE; t1.layer_idx = 0; t1.hess_group_id = 1; t1.role_flags = amp::AMP_ROLE_MOE_EXPERT | amp::AMP_ROLE_FFN; t1.is_moe_3d = 1;
        meta.topology.tensors = { t0, t1 };
        auto mkg = [&](uint32_t gid, const std::string & nm, int64_t K) {
            amp::AmpHessGroupData g; g.group_id = gid; g.rep_name = nm; g.K = K; g.n_experts = NE; g.kind = amp::AMP_HESS_DIAG_ONLY; g.shared_ntok = 512.0;
            g.diag_f64.resize((size_t) (NE * K));
            for (auto & v : g.diag_f64) v = 0.5 + (double) (rnd() % 1000) * 0.002;
            g.expert_counts = { 95, 85, 50, 50, 50, 50, 20, 25 };
            g.raw_expert_counts = { 100, 90, 50, 50, 50, 50, 500, 400 };
            return g;
        };
        amp::AmpCalWriter w;
        CHECK(w.open(cal.string(), meta, &err) && w.write_hess_group(mkg(0, t0.name, LAT), &err) && w.write_hess_group(mkg(1, t1.name, FF), &err) && w.finalize(meta, &err), "write main calibration");
        // overlay: experts 2 and 5 of the down tensor, correlated Grams; a second overlay naming only a tensor the model does not have
        auto mko = [&](const std::string & nm, std::vector<int32_t> ids) {
            amp::AmpHessGroupData g; g.group_id = 0; g.rep_name = nm; g.K = FF; g.n_experts = NE; g.kind = amp::AMP_HESS_MOE_SUBSET_FULL; g.shared_ntok = 512.0;
            g.subset_ids = ids;
            std::mt19937 rr(5u);
            std::normal_distribution<double> nd(0.0, 1.0);
            for (size_t s = 0; s < ids.size(); ++s) {
                const int64_t R = 8, n = 2 * FF;
                std::vector<double> A((size_t) (FF * R)), Hs((size_t) (FF * FF), 0.0), x((size_t) FF), z((size_t) R);
                for (auto & v : A) v = nd(rr);
                for (int64_t q = 0; q < n; ++q) {
                    for (auto & v : z) v = nd(rr);
                    for (int64_t i = 0; i < FF; ++i) { double acc = 0.3 * nd(rr); for (int64_t k = 0; k < R; ++k) acc += A[(size_t) (i * R + k)] * z[(size_t) k]; x[(size_t) i] = acc; }
                    for (int64_t i = 0; i < FF; ++i) for (int64_t j = i; j < FF; ++j) Hs[(size_t) (i * FF + j)] += x[(size_t) i] * x[(size_t) j];
                }
                for (int64_t i = 0; i < FF; ++i) for (int64_t j = i; j < FF; ++j) g.expert_triu_f32.push_back((float) (Hs[(size_t) (i * FF + j)] / (double) n));
            }
            g.expert_counts.assign((size_t) NE, 2000u); g.raw_expert_counts.assign((size_t) NE, 2000u);
            return g;
        };
        amp::AmpCalWriter wo;
        CHECK(wo.open(ovl.string(), meta, &err) && wo.write_hess_group(mko(t1.name, { 2, 5 }), &err) && wo.finalize(meta, &err), "write overlay");
        amp::AmpCalWriter wn;
        CHECK(wn.open(ovl_none.string(), meta, &err) && wn.write_hess_group(mko("blk.7.ffn_down_exps.weight", { 2 }), &err) && wn.finalize(meta, &err), "write non-matching overlay");
    }
    { std::ofstream o(plan); o << "blk.0.ffn_gate_up_exps.weight aif25_v3\nblk.0.ffn_down_exps.weight aif25_v3\n"; }
    auto q = [](const f::path & p) { return "\"" + p.string() + "\""; };
    const std::string base = "\"" + quant.string() + "\" -m " + q(src) + " --cal " + q(cal) + " --plan-file " + q(plan) + " --force-plan --allow-flat-sens --target-bytes 40000000 --quality fast --draft-encode --smoke-tokens 0 --no-fold --cpu-only -t 2 --keep-work --work-dir " + q(work / "resume");
    auto run = [&](const std::string & extra, const f::path & out, const char * tag) {
        const f::path lg = work / (std::string(tag) + ".log");
        const int rc = run_cmd((base + extra + " -o " + q(out) + " > " + q(lg) + " 2>&1").c_str());
        if (rc != 0) fprintf(stderr, "---- %s log ----\n%s\n", tag, read_all(lg).c_str());
        return rc;
    };
    const f::path cal_deg = work / "main_deg.ampcal";
    {
        amp::AmpCalMetadata meta;
        meta.model_sha256 = msha; meta.model_file_size = msz; meta.arch = "qwen4exp"; meta.n_tokens_cal = 1000; meta.n_chunks = 4; meta.n_layers = 1;
        auto rec = [&](const std::string & nm, int64_t K, int64_t M, uint32_t gid) {
            amp::AmpTensorRecord tr; tr.name = nm; tr.ne[0] = K; tr.ne[1] = M; tr.ne[2] = NE; tr.ne[3] = 1;
            tr.ggml_type = (int32_t) GGML_TYPE_F32; tr.layer_idx = 0; tr.hess_group_id = gid; tr.role_flags = amp::AMP_ROLE_MOE_EXPERT; tr.is_moe_3d = 1;
            return tr;
        };
        const auto t0 = rec("blk.0.ffn_gate_up_exps.weight", LAT, FF, 0);
        const auto t1 = rec("blk.0.ffn_down_exps.weight",    FF, LAT, 1);
        meta.topology.tensors = { t0, t1 };
        auto mkg = [&](uint32_t gid, const std::string & nm, int64_t K) {
            amp::AmpHessGroupData g; g.group_id = gid; g.rep_name = nm; g.K = K; g.n_experts = NE; g.kind = amp::AMP_HESS_DIAG_ONLY; g.shared_ntok = 1000.0;
            g.diag_f64.assign((size_t) (NE * K), 1.0); g.expert_counts.assign((size_t) NE, 2000u); g.raw_expert_counts.assign((size_t) NE, 2000u);
            return g;
        };
        meta.degraded = true;
        amp::AmpCalWriter wd;
        CHECK(wd.open(cal_deg.string(), meta, &err) && wd.write_hess_group(mkg(0, t0.name, LAT), &err) && wd.write_hess_group(mkg(1, t1.name, FF), &err) && wd.finalize(meta, &err), "write degraded main calibration");
    }
    const f::path o0 = work / "o_base.gguf", o1 = work / "o_ovl.gguf", o2 = work / "o_none.gguf", o3 = work / "o_base2.gguf";
    CHECK(run("", o0, "base") == 0, "baseline quantize");
    CHECK(run(" --hess-down-full " + q(ovl), o1, "ovl") == 0, "quantize with overlay");
    CHECK(has(read_all(f::path(o1.string() + ".hessdown_ledger.json")), "\"applied_count\": 2") &&
          has(read_all(f::path(o1.string() + ".hessdown_ledger.json")), "\"missing_count\": 0"), "overlay ledger records 2 applied, 0 missing");
    const f::path resumed = work / "resumed.gguf";
    CHECK(run(" --hess-down-full " + q(ovl), resumed, "resumed") == 0 && read_all(resumed) == read_all(o1), "overlay shards resume unchanged");
    CHECK(has(read_all(f::path(resumed.string() + ".hessdown_ledger.json")), "\"applied_count\": 2") &&
          has(read_all(f::path(resumed.string() + ".hessdown_ledger.json")), "\"missing_count\": 0"), "resumed overlay ledger replays applied ids");
    CHECK(run(" --hess-down-full " + q(ovl_none), o2, "none_fail") != 0 && has(read_all(work / "none_fail.log"), "HESSDOWN coverage incomplete") && !f::exists(o2),
          "overlay whose targets miss refuses by default");
    CHECK(run(" --hess-down-full " + q(ovl_none) + " --allow-partial-hessdown", o2, "none") == 0, "quantize with non-matching overlay passes with --allow-partial-hessdown");
    CHECK(has(read_all(f::path(o2.string() + ".hessdown_ledger.json")), "\"missing_count\": 1") &&
          has(read_all(f::path(o2.string() + ".hessdown_ledger.json")), "\"allow_partial_hessdown\": true"), "partial overlay ledger records missing target");
    CHECK(run("", o3, "base2") == 0, "baseline again");
    CHECK(has(read_all(work / "ovl.log"), "HESSDOWN: 2 ffn_down_exps slice(s)"), "the overlay run reports 2 full-Hessian down slices");
    // P0.4: degraded main calibration refused by default, accepted with --allow-degraded-cal and recorded in provenance
    {
        const f::path deg_out = work / "o_deg.gguf";
        const std::string base_deg = "\"" + quant.string() + "\" -m " + q(src) + " --cal " + q(cal_deg) + " --plan-file " + q(plan) + " --force-plan --allow-flat-sens --target-bytes 40000000 --quality fast --draft-encode --smoke-tokens 0 --no-fold --cpu-only -t 2 --work-dir " + q(work / "wdeg");
        const f::path lg_ref = work / "deg_refuse.log", lg_ok = work / "deg_ok.log";
        CHECK(run_cmd((base_deg + " -o " + q(deg_out) + " > " + q(lg_ref) + " 2>&1").c_str()) != 0 &&
              has(read_all(lg_ref), "DEGRADED") && !f::exists(deg_out), "llama-amp-quantize refuses degraded main cal by default");
        CHECK(run_cmd((base_deg + " --allow-degraded-cal -o " + q(deg_out) + " > " + q(lg_ok) + " 2>&1").c_str()) == 0 && f::exists(deg_out),
              "llama-amp-quantize accepts degraded main cal with --allow-degraded-cal");
        gguf_init_params gp = { true, nullptr };
        gguf_context * gd = gguf_init_from_file(deg_out.string().c_str(), gp);
        CHECK(gd != nullptr, "degraded output opens");
        if (gd) {
            const int64_t kd = gguf_find_key(gd, amp::AMP_PROV_DEGRADED_CAL);
            const int64_t kr = gguf_find_key(gd, amp::AMP_PROV_RELEASE);
            CHECK(kd >= 0 && gguf_get_val_u32(gd, kd) == 1u && kr >= 0 && gguf_get_val_u32(gd, kr) == 0u,
                  "degraded cal provenance recorded and marked non-release");
            gguf_free(gd);
        }
        // P0.6: --no-verify prints warning banner and records unverified provenance flag
        const f::path unv_out = work / "o_unv.gguf";
        const f::path lg_unv = work / "unv.log";
        CHECK(run(" --no-verify", unv_out, "unv") == 0 && has(read_all(work / "unv.log"), "--no-verify"), "no-verify logs loud provenance warning");
        gguf_context * gu = gguf_init_from_file(unv_out.string().c_str(), gp);
        CHECK(gu != nullptr, "unverified output opens");
        if (gu) {
            const int64_t ku = gguf_find_key(gu, amp::AMP_PROV_UNVERIFIED);
            const int64_t kr = gguf_find_key(gu, amp::AMP_PROV_RELEASE);
            CHECK(ku >= 0 && gguf_get_val_u32(gu, ku) == 1u && kr >= 0 && gguf_get_val_u32(gu, kr) == 0u,
                  "--no-verify records unverified provenance and marks non-release");
            gguf_free(gu);
        }
        (void) lg_unv;
    }
    const f::path map = work / "ids.txt", mapped = work / "mapped.gguf";
    { std::ofstream fids(map); fids << "0 2 5 0 1 3 4 6 7\n"; }
    CHECK(run(" --expert-id-map " + q(map) + " --hess-down-full " + q(ovl), mapped, "mapped") == 0, "permuted overlay encode");
    std::vector<TensorBytes> perm, original;
    const f::path ctrl = work / "mapped_ctrl.gguf";
    CHECK(run(" --expert-id-map " + q(map), ctrl, "mapped_ctrl") == 0 && read_tensors(ctrl, original) && read_tensors(mapped, perm), "permuted control");
    for (size_t i = 0; i < perm.size() && i < original.size(); ++i) {
        if (perm[i].name != "blk.0.ffn_down_exps.weight") continue;
        const size_t sl = perm[i].bytes.size() / NE;
        for (size_t e = 0; e < NE; ++e) {
            const bool same = std::equal(perm[i].bytes.begin() + e * sl, perm[i].bytes.begin() + (e + 1) * sl, original[i].bytes.begin() + e * sl);
            CHECK(same == (e >= 2), "only local slots mapped to original experts 2 and 5 change");
        }
    }
    CHECK(read_all(o0) == read_all(o3), "baseline is deterministic (precondition for the identity checks)");
    CHECK(read_all(o0) == read_all(o2), "an overlay that selects nothing leaves the file byte-identical");
    // B2 bucketed hot-tier HESSDOWN: default skips hot v3 experts with a loud warning; --hess-down-allow-hot applies them cleanly!
    {
        // Put experts {0,1,2,3} in HOT and {4,5,6,7} in COLD via --moe-pick so ovl targets expert 2 (hot) and expert 5 (cold).
        const f::path pick_p = work / "b2_pick.json";
        { std::ofstream pf(pick_p); pf << "{\"hot\": {\"0\": [0, 1, 2, 3]}}\n"; }
        const f::path b2_nohot = work / "b2_nohot.gguf", b2_hot = work / "b2_hot.gguf", b2_base = work / "b2_base.gguf";
        const std::string b2_flags = " --moe-bucket-split 0.5 --moe-pick " + q(pick_p) + " --moe-bucket-hot-type aif35_v3 --moe-bucket-cold-type aif25_v3";
        CHECK(run(b2_flags, b2_base, "b2_base") == 0, "B2 baseline quantize");
        CHECK(run(b2_flags + " --hess-down-full " + q(ovl), b2_nohot, "b2_nohot") == 0, "B2 overlay without --hess-down-allow-hot");
        const std::string l_nohot = read_all(f::path(b2_nohot.string() + ".hessdown_ledger.json"));
        CHECK(has(l_nohot, "\"applied_count\": 1") && has(l_nohot, "\"skipped_hot_or_native_count\": 1") &&
              has(l_nohot, "\"hess_down_allow_hot\": false") &&
              has(read_all(work / "b2_nohot.log"), "HESSDOWN skipped 1 hot v3-encoded expert"),
              "B2 default logs warning and skips hot v3 expert 2 while applying cold expert 5");
        CHECK(run(b2_flags + " --hess-down-full " + q(ovl) + " --hess-down-allow-hot", b2_hot, "b2_hot") == 0,
              "B2 overlay WITH --hess-down-allow-hot");
        const std::string l_hot = read_all(f::path(b2_hot.string() + ".hessdown_ledger.json"));
        CHECK(has(l_hot, "\"applied_count\": 2") && has(l_hot, "\"skipped_hot_or_native_count\": 0") &&
              has(l_hot, "\"missing_count\": 0") && has(l_hot, "\"hess_down_allow_hot\": true"),
              "B2 --hess-down-allow-hot applies BOTH hot expert 2 and cold expert 5 with 0 skipped/missing");
        CHECK(read_all(b2_hot) != read_all(b2_nohot), "B2 --hess-down-allow-hot actually changes hot expert bytes");
    }
    std::vector<TensorBytes> t0, t1;
    CHECK(read_tensors(o0, t0) && read_tensors(o1, t1) && t0.size() == t1.size(), "outputs readable");
    for (size_t i = 0; i < t0.size() && i < t1.size(); ++i) {
        if (t0[i].name != "blk.0.ffn_down_exps.weight") { CHECK(t0[i].bytes == t1[i].bytes, "every other tensor is byte-identical with the overlay"); continue; }
        const size_t sl = t0[i].bytes.size() / (size_t) NE;
        for (int64_t e = 0; e < NE; ++e) {
            const bool same = std::equal(t0[i].bytes.begin() + (std::ptrdiff_t) (e * sl), t0[i].bytes.begin() + (std::ptrdiff_t) ((e + 1) * sl), t1[i].bytes.begin() + (std::ptrdiff_t) (e * sl));
            if (e == 2 || e == 5) CHECK(!same, "a selected down expert is re-encoded with its full Hessian");
            else                  CHECK(same, "an unselected down expert is byte-identical");
        }
    }
    // Verify llama-m5-plan and llama-m5-scan refuse HESSDOWN overlays as --cal
    const f::path m5plan = sibling(self, "llama-m5-plan");
    const f::path m5scan = sibling(self, "llama-m5-scan");
    if (f::exists(m5plan)) {
        const f::path lg = work / "m5plan_ovl.log";
        const int rc = run_cmd(("\"" + m5plan.string() + "\" --cal " + q(ovl) + " --counts-out " + q(work / "c.txt") + " > " + q(lg) + " 2>&1").c_str());
        CHECK(rc != 0 && has(read_all(lg), "HESSDOWN overlay"), "llama-m5-plan refuses a HESSDOWN overlay as --cal");
        const f::path cal_deg_m5 = work / "m5_deg.ampcal";
        {
            amp::AmpCalMetadata meta;
            meta.arch = "nemochonk"; meta.model_sha256 = msha; meta.model_file_size = msz; meta.n_tokens_cal = 1000; meta.n_chunks = 4; meta.n_layers = 1; meta.degraded = true;
            auto rec = [&](const std::string & nm, int64_t K, int64_t M, uint32_t gid) {
                amp::AmpTensorRecord tr; tr.name = nm; tr.ne[0] = K; tr.ne[1] = M; tr.ne[2] = NE; tr.ne[3] = 1;
                tr.ggml_type = (int32_t) GGML_TYPE_F32; tr.layer_idx = 0; tr.hess_group_id = gid; tr.role_flags = amp::AMP_ROLE_MOE_EXPERT; tr.is_moe_3d = 1;
                return tr;
            };
            const auto t0 = rec("blk.0.ffn_up_exps.weight", LAT, FF, 0);
            const auto t1 = rec("blk.0.ffn_down_exps.weight", FF, LAT, 1);
            meta.topology.tensors = { t0, t1 };
            auto mkg = [&](uint32_t gid, const std::string & nm, int64_t K) {
                amp::AmpHessGroupData g; g.group_id = gid; g.rep_name = nm; g.K = K; g.n_experts = NE; g.kind = amp::AMP_HESS_DIAG_ONLY; g.shared_ntok = 1000.0;
                g.diag_f64.assign((size_t) (NE * K), 1.0); g.expert_counts.assign((size_t) NE, 2000u); g.raw_expert_counts.assign((size_t) NE, 2000u);
                return g;
            };
            amp::AmpCalWriter wm;
            CHECK(wm.open(cal_deg_m5.string(), meta, &err) && wm.write_hess_group(mkg(0, t0.name, LAT), &err) && wm.write_hess_group(mkg(1, t1.name, FF), &err) && wm.finalize(meta, &err), "write degraded m5 cal");
        }
        const f::path lg_deg = work / "m5plan_deg.log", lg_deg_ok = work / "m5plan_deg_ok.log";
        CHECK(run_cmd(("\"" + m5plan.string() + "\" --cal " + q(cal_deg_m5) + " --counts-out " + q(work / "cd1.txt") + " > " + q(lg_deg) + " 2>&1").c_str()) != 0 &&
              has(read_all(lg_deg), "DEGRADED"), "llama-m5-plan refuses a degraded cal by default");
        CHECK(run_cmd(("\"" + m5plan.string() + "\" --cal " + q(cal_deg_m5) + " --allow-degraded-cal --experts " + std::to_string(NE) + " --counts-out " + q(work / "cd2.txt") + " > " + q(lg_deg_ok) + " 2>&1").c_str()) == 0 &&
              has(read_all(lg_deg_ok), "DEGRADED"), "llama-m5-plan accepts a degraded cal with --allow-degraded-cal and prints warning");
    } else {
        CHECK(false, "llama-m5-plan missing next to test-hessdown");
    }
    if (f::exists(m5scan)) {
        const f::path lg = work / "m5scan_ovl.log";
        const int rc = run_cmd(("\"" + m5scan.string() + "\" -m " + q(src) + " --cal " + q(ovl) + " --mode proxy --tiers aif25 --out " + q(work / "s.tsv") + " > " + q(lg) + " 2>&1").c_str());
        CHECK(rc != 0 && has(read_all(lg), "HESSDOWN overlay"), "llama-m5-scan refuses a HESSDOWN overlay as --cal");
    } else {
        CHECK(false, "llama-m5-scan missing next to test-hessdown");
    }
}

int main(int, char ** argv) {
    const f::path dir = uniq_dir("test_hessdown");
    f::create_directories(dir);
    test_rank_update();
    test_selection(dir);
    test_format_and_reconstruct(dir);
    test_overlay(dir);
    test_fp_cache(dir);
    test_encoder_gain();
    test_quantize_e2e(argv[0], dir);
    std::error_code ec;
    if (g_failures == 0) f::remove_all(dir, ec);
    printf("[test-hessdown] %s (%d failure(s))%s\n", g_failures == 0 ? "PASS" : "FAIL", g_failures, g_failures ? (" work dir kept: " + dir.string()).c_str() : "");
    return g_failures == 0 ? 0 : 1;
}
