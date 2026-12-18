// ENCFIX-A unit tests (CPU only): encoder-review items 1, 5 (calibration coverage + router gate mass), 3 (ranking evidence),
// 2 (weighted-encoding Hessian availability), 6-10 and 43 guards. Separate from test_amp_quant.cpp to keep sibling lanes' hunks apart.
#include "amp_cal_engine.h"
#include "amp_cal_format.h"
#include "amp_m5_alloc.h"
#include "amp_m5_tiers.h"
#include "amp_portability.h"
#include "../m5/m5_gate.h"
#include "test_encfix_fixture.h"

#include "common.h"
#include "ggml-cpu.h"
#include "ggml.h"
#include "gguf.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <iterator>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <vector>

namespace fs = std::filesystem;
static int g_failures = 0;
// Unique per run: two jobs sharing a temp directory never touch each other's fixtures.
static fs::path uniq_dir(const char * tag) {
    std::random_device rd;
    return fs::temp_directory_path() / (std::string(tag) + "_" + std::to_string(rd()) + "_" + std::to_string(rd()));
}
#define CHECK(cond, msg) do { if (!(cond)) { fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, msg); ++g_failures; } } while (0)

// ---------------------------------------------------------------------------------------------------------------------
// Item 5: .ampcal v4 gate-mass block round trip, v3 compatibility, wrong-length refusal
// ---------------------------------------------------------------------------------------------------------------------
static amp::AmpHessGroupData mk_group(uint32_t gid, const std::string & name, amp::AmpHessKind kind, int64_t K, int64_t E, bool gate) {
    amp::AmpHessGroupData g;
    g.group_id = gid; g.rep_name = name; g.K = K; g.n_experts = E; g.kind = kind; g.shared_ntok = 7.0;
    const size_t tri = (size_t) (K * (K + 1) / 2);
    if (kind == amp::AMP_HESS_MOE_SHARED_PLUS_DIAG) { g.shared_triu_f32.assign(tri, 0.5f); g.diag_f64.assign((size_t) (E * K), 2.0); }
    if (kind == amp::AMP_HESS_MOE_PER_EXPERT_FULL)  { g.shared_triu_f32.assign(tri, 0.5f); g.expert_triu_f32.assign(tri * (size_t) E, 0.25f); }
    if (kind == amp::AMP_HESS_DIAG_ONLY)            { g.diag_f64.assign((size_t) (E * K), 3.0); }
    for (int64_t e = 0; e < E; ++e) { g.expert_counts.push_back((uint64_t) (10 + e)); g.raw_expert_counts.push_back((uint64_t) (100 + e)); }
    if (gate) {
        g.has_gate_mass = 1;
        for (int64_t e = 0; e < E; ++e) { g.gate_sum.push_back(0.125 * (double) (e + 1)); g.gate_sq.push_back(0.03125 * (double) (e + 1)); }
    }
    return g;
}

static void test_ampcal_v4_gate_mass() {
    const fs::path dir = uniq_dir("encfix_a_ampcal");
    fs::create_directories(dir);
    amp::AmpCalMetadata meta;
    meta.arch = "qwen3moe"; meta.model_file_size = 1; meta.n_tokens_cal = 10; meta.n_layers = 1;
    const amp::AmpHessKind kinds[3] = { amp::AMP_HESS_MOE_SHARED_PLUS_DIAG, amp::AMP_HESS_MOE_PER_EXPERT_FULL, amp::AMP_HESS_DIAG_ONLY };
    for (int ver = 3; ver <= 4; ++ver) {
        const fs::path p = dir / ("t_v" + std::to_string(ver) + ".ampcal");
        amp::AmpCalWriter w;
        if (ver == 3) w.set_output_version(amp::AMPCAL_VERSION_V3);
        std::string err;
        CHECK(w.open(p.string(), meta, &err), "writer open");
        bool wrote_all = true;
        for (int k = 0; k < 3; ++k) {
            const bool gate = (ver == 4 && k != 2);   // v4: kinds 0 and 1 carry gate mass, kind 2 does not
            wrote_all &= w.write_hess_group(mk_group((uint32_t) k, "blk.0.t" + std::to_string(k), kinds[k], 4, 3, gate), &err);
        }
        CHECK(wrote_all, "write groups");
        CHECK(w.finalize(meta, &err), "finalize");
        amp::AmpCalReader r;
        CHECK(r.open(p.string(), &err), "reader opens");
        CHECK(r.version() == (ver == 3 ? amp::AMPCAL_VERSION_V3 : amp::AMPCAL_VERSION), "version as written");
        for (int k = 0; k < 3; ++k) {
            amp::AmpHessGroupData g;
            CHECK(r.load_hess_group((uint32_t) k, g, &err), "load group");
            const bool want_gate = (ver == 4 && k != 2);
            CHECK((g.has_gate_mass != 0) == want_gate, ver == 3 ? "v3 groups are marked no-gate-mass" : "gate flag round trips");
            if (want_gate) {
                CHECK(g.gate_sum.size() == 3u && g.gate_sq.size() == 3u && std::fabs(g.gate_sum[2] - 0.375) < 1e-15 && std::fabs(g.gate_sq[1] - 0.0625) < 1e-15, "gate values round trip exactly");
            } else {
                CHECK(g.gate_sum.empty() && g.gate_sq.empty(), "no gate vectors when absent");
            }
            CHECK(g.raw_expert_counts.size() == 3u && g.raw_expert_counts[2] == 102u && g.expert_counts[1] == 11u, "counts unaffected by the gate block");
        }
    }
    {   // a v3 writer must refuse a group that carries gate mass (it cannot store it); wrong-length gate vectors are refused in v4
        amp::AmpCalWriter w3; w3.set_output_version(amp::AMPCAL_VERSION_V3);
        std::string err;
        CHECK(w3.open((dir / "t_v3b.ampcal").string(), meta, &err), "v3 open");
        CHECK(!w3.write_hess_group(mk_group(0, "blk.0.x", amp::AMP_HESS_DIAG_ONLY, 4, 3, true), &err), "v3 layout refuses a group with gate mass");
        amp::AmpCalWriter w4;
        CHECK(w4.open((dir / "t_v4b.ampcal").string(), meta, &err), "v4 open");
        auto bad = mk_group(0, "blk.0.x", amp::AMP_HESS_DIAG_ONLY, 4, 3, true);
        bad.gate_sq.pop_back();
        CHECK(!w4.write_hess_group(bad, &err) && err.find("gate-mass") != std::string::npos, "v4 refuses wrong-length gate vectors");
    }
    fs::remove_all(dir);
    printf("  [PASS] test_ampcal_v4_gate_mass\n");
}

// ---------------------------------------------------------------------------------------------------------------------
// Item 1: routed coverage check (pure) + GGUF enumeration
// ---------------------------------------------------------------------------------------------------------------------
static void test_routed_coverage_check() {
    std::vector<amp::AmpRoutedExpected> exp;
    auto add = [&](const char * n, int l, int64_t e, bool mtp = false) { amp::AmpRoutedExpected x; x.name = n; x.layer = l; x.n_experts = e; x.mtp = mtp; exp.push_back(x); };
    add("blk.0.ffn_up_exps.weight", 0, 8); add("blk.0.ffn_down_exps.weight", 0, 8);
    add("blk.1.ffn_up_exps.weight", 1, 8); add("blk.1.ffn_down_exps.weight", 1, 8);
    add("blk.2.ffn_up_exps.weight", 2, 8, true);   // MTP layer
    std::unordered_map<std::string, amp::AmpRoutedStat> st;
    auto good = [&](const char * n) { amp::AmpRoutedStat s; s.has_group = true; s.n_experts = 8; s.raw_total = 1000; s.has_gate = true; s.gate_events = 1000; s.gate_sum = 480.0; st[n] = s; };
    for (const auto & e : exp) if (!e.mtp) good(e.name.c_str());
    std::string err; size_t n_mtp = 0;
    CHECK(amp::amp_check_routed_coverage(exp, st, -1, -1, true, &err, &n_mtp) && n_mtp == 1u, "complete coverage passes, MTP layer not required");

    auto st2 = st; st2.erase("blk.1.ffn_up_exps.weight");
    CHECK(!amp::amp_check_routed_coverage(exp, st2, -1, -1, true, &err) && err.find("blk.1.ffn_up_exps.weight") != std::string::npos && err.find("no calibration group") != std::string::npos,
          "a routed tensor with no group is refused and named");
    st2 = st; st2["blk.0.ffn_down_exps.weight"].has_group = false;
    CHECK(!amp::amp_check_routed_coverage(exp, st2, -1, -1, true, &err), "has_group=false is refused");
    st2 = st; st2["blk.0.ffn_down_exps.weight"].raw_total = 0;
    CHECK(!amp::amp_check_routed_coverage(exp, st2, -1, -1, true, &err) && err.find("zero route mass") != std::string::npos, "zero route mass refused");
    st2 = st; st2["blk.0.ffn_down_exps.weight"].n_experts = 4;
    CHECK(!amp::amp_check_routed_coverage(exp, st2, -1, -1, true, &err) && err.find("4 experts") != std::string::npos, "expert-count mismatch refused");
    st2 = st; st2["blk.1.ffn_down_exps.weight"].has_gate = false;
    CHECK(!amp::amp_check_routed_coverage(exp, st2, -1, -1, true, &err) && err.find("no router gate mass") != std::string::npos, "missing gate mass refused when required");
    CHECK(amp::amp_check_routed_coverage(exp, st2, -1, -1, false, &err), "...and accepted when gate mass is not required (structural pass)");
    st2 = st; st2["blk.1.ffn_down_exps.weight"].gate_events = 999;
    CHECK(!amp::amp_check_routed_coverage(exp, st2, -1, -1, true, &err) && err.find("999") != std::string::npos, "gate events differing from Hessian-side route count refused");
    st2 = st; st2["blk.1.ffn_down_exps.weight"].gate_sum = 0.0;
    CHECK(!amp::amp_check_routed_coverage(exp, st2, -1, -1, true, &err), "zero gate mass refused");
    st2 = st; st2["blk.1.ffn_down_exps.weight"].gate_sum = std::nan("");
    CHECK(!amp::amp_check_routed_coverage(exp, st2, -1, -1, true, &err), "non-finite gate mass refused");
    // layer range: layer 1 missing is fine when only [0,0] was calibrated; layer 0 missing is not
    st2 = st; st2.erase("blk.1.ffn_up_exps.weight"); st2.erase("blk.1.ffn_down_exps.weight");
    CHECK(amp::amp_check_routed_coverage(exp, st2, 0, 0, true, &err), "--cal-layer-range 0:0 does not require layer 1");
    st2.erase("blk.0.ffn_up_exps.weight");
    CHECK(!amp::amp_check_routed_coverage(exp, st2, 0, 0, true, &err), "...but still requires layer 0");
    CHECK(amp::amp_check_routed_coverage({}, st, -1, -1, true, &err), "a dense GGUF (no routed tensors) has nothing to cover");
    CHECK(!amp::amp_check_routed_coverage(exp, st, 5, 9, true, &err), "a range that selects no routed tensor cannot pass");
    // many problems: the message is capped but the count is exact
    std::vector<amp::AmpRoutedExpected> many;
    for (int l = 0; l < 30; ++l) { amp::AmpRoutedExpected x; x.name = "blk." + std::to_string(l) + ".ffn_up_exps.weight"; x.layer = l; x.n_experts = 8; many.push_back(x); }
    CHECK(!amp::amp_check_routed_coverage(many, {}, -1, -1, true, &err) && err.find("30 of 30") != std::string::npos && err.find("...") != std::string::npos, "problem count exact, listing capped");
    printf("  [PASS] test_routed_coverage_check\n");
}

static void test_enumerate_routed_tensors() {
    const fs::path dir = uniq_dir("encfix_a_enum");
    fs::create_directories(dir);
    const fs::path path = dir / "tiny.gguf";
    {
        ggml_init_params mp = { 16u << 20, nullptr, false };
        ggml_context * ctx = ggml_init(mp);
        gguf_context * gf = gguf_init_empty();
        gguf_set_val_str(gf, "general.architecture", "testmoe");
        gguf_set_val_u32(gf, "testmoe.block_count", 4u);
        gguf_set_val_u32(gf, "testmoe.nextn_predict_layers", 1u);
        auto add3 = [&](const char * nm, int64_t a, int64_t b, int64_t c) { ggml_tensor * t = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, a, b, c); ggml_set_name(t, nm); gguf_add_tensor(gf, t); };
        auto add2 = [&](const char * nm, int64_t a, int64_t b) { ggml_tensor * t = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, a, b); ggml_set_name(t, nm); gguf_add_tensor(gf, t); };
        add3("blk.0.ffn_up_exps.weight", 4, 4, 8); add3("blk.0.ffn_down_exps.weight", 4, 4, 8);
        add3("blk.1.ffn_gate_up_exps.weight", 4, 8, 8);
        add3("blk.3.ffn_up_exps.weight", 4, 4, 8);        // layer 3 = block_count - nextn = MTP
        add2("blk.0.ffn_up_shexp.weight", 4, 4);          // shared expert: not routed
        add2("blk.0.exp_probs_b.bias", 8, 1);
        add2("blk.0.ffn_up_exps.bias", 4, 8);             // 2D bias with _exps in its name: not a routed 3D weight
        gguf_write_to_file(gf, path.string().c_str(), false);
        gguf_free(gf); ggml_free(ctx);
    }
    std::vector<amp::AmpRoutedExpected> out; std::string err;
    CHECK(amp::amp_enumerate_routed_tensors({ path.string() }, out, &err), "enumerate ok");
    CHECK(out.size() == 4u, "exactly the 4 routed 3D tensors (shared expert, router bias and 2D bias excluded)");
    auto find = [&](const char * n) -> const amp::AmpRoutedExpected * { for (const auto & e : out) if (e.name == n) return &e; return nullptr; };
    const auto * a = find("blk.0.ffn_up_exps.weight"); const auto * m = find("blk.3.ffn_up_exps.weight");
    CHECK(a && a->layer == 0 && a->n_experts == 8 && !a->mtp, "layer 0 routed, 8 experts, trunk");
    CHECK(m && m->layer == 3 && m->mtp, "layer 3 flagged MTP (block_count 4, nextn 1)");
    CHECK(find("blk.1.ffn_gate_up_exps.weight") != nullptr, "fused gate_up experts counted");
    CHECK(!amp::amp_enumerate_routed_tensors({ (dir / "missing.gguf").string() }, out, &err) && !err.empty(), "unreadable GGUF is an error");
    CHECK(!amp::amp_enumerate_routed_tensors({}, out, &err), "no path is an error");
    fs::remove_all(dir);
    printf("  [PASS] test_enumerate_routed_tensors\n");
}

// ---------------------------------------------------------------------------------------------------------------------
// Item 5 (trace side): the tally m5_trace uses
// ---------------------------------------------------------------------------------------------------------------------
static void test_m5_gate_tally() {
    M5GateTally t; t.init(4);
    const int32_t ids[6] = { 0, 3, 3, 1, 9, 2 };            // token 2 slot 0 = id 9: out of range
    const float   w[6]   = { 0.75f, 0.25f, 0.5f, 0.5f, 1.0f, NAN };   // last: non-finite
    t.add(ids, w, 2, 3);
    CHECK(t.events == 4u && t.out_of_range == 1u && t.nonfinite == 1u, "events, out-of-range and non-finite counted separately");
    CHECK(t.hits[3] == 2u && std::fabs(t.sum[3] - 0.75) < 1e-12 && std::fabs(t.sq[3] - (0.0625 + 0.25)) < 1e-12, "expert 3: 2 hits, sum 0.75, sum of squares 0.3125");
    CHECK(t.hits[2] == 0u, "a non-finite weight does not count as a hit");
    CHECK(std::fabs(t.total_sum() - 2.0) < 1e-12, "total gate mass");
    printf("  [PASS] test_m5_gate_tally\n");
}


// ---------------------------------------------------------------------------------------------------------------------
// Items 6 + 8: raw-count availability flag, slice provenance
// ---------------------------------------------------------------------------------------------------------------------
static void test_raw_flag_and_provenance() {
    const fs::path dir = uniq_dir("encfix_a_raw");
    fs::create_directories(dir);
    amp::AmpCalMetadata meta; meta.arch = "qwen3moe"; meta.model_file_size = 1; meta.n_tokens_cal = 10; meta.n_layers = 1;
    const fs::path p = dir / "r.ampcal", p2 = dir / "r2.ampcal";
    {
        amp::AmpCalWriter w; std::string err;
        CHECK(w.open(p.string(), meta, &err), "open");
        auto g0 = mk_group(0, "blk.0.measured", amp::AMP_HESS_DIAG_ONLY, 4, 3, false);          // raw given
        auto g1 = mk_group(1, "blk.0.nowraw", amp::AMP_HESS_DIAG_ONLY, 4, 3, false);            // producer gave no raw vector
        g1.raw_expert_counts.clear();
        CHECK(w.write_hess_group(g0, &err) && w.write_hess_group(g1, &err) && w.finalize(meta, &err), "write");
    }
    amp::AmpCalReader r; std::string err;
    CHECK(r.open(p.string(), &err), "read open");
    amp::AmpHessGroupData a, b;
    CHECK(r.load_hess_group(0, a, &err) && r.load_hess_group(1, b, &err), "load");
    CHECK(a.raw_counts_substituted == 0 && a.raw_expert_counts[2] == 102u, "measured raw counts are not flagged");
    CHECK(b.raw_counts_substituted == 1 && b.raw_expert_counts == b.expert_counts, "a group written without raw counts is flagged: its 'raw' vector is the n_eff copy");
    {   // the flag survives load -> write -> load (merge / reuse path)
        amp::AmpCalWriter w; std::string e2;
        CHECK(w.open(p2.string(), meta, &e2) && w.write_hess_group(a, &e2) && w.write_hess_group(b, &e2) && w.finalize(meta, &e2), "rewrite");
        amp::AmpCalReader r2; amp::AmpHessGroupData a2, b2;
        CHECK(r2.open(p2.string(), &e2) && r2.load_hess_group(0, a2, &e2) && r2.load_hess_group(1, b2, &e2), "reload");
        CHECK(a2.raw_counts_substituted == 0 && b2.raw_counts_substituted == 1, "flag preserved through a rewrite");
    }
    // provenance
    amp::AmpHessGroupData g; g.kind = amp::AMP_HESS_MOE_SHARED_PLUS_DIAG; g.K = 8; g.n_experts = 4; g.rep_name = "blk.0.ffn_up_exps.weight";
    g.expert_counts = { 5000u, 20u, 64u, 0u };
    CHECK(amp::AmpCalReader::slice_provenance(g, 0) == amp::AMP_PROV_MEASURED, "5000 samples: measured");
    CHECK(amp::AmpCalReader::slice_provenance(g, 1) == amp::AMP_PROV_SHRUNK, "20 samples: the prior carries 76% of the weight -> shrunk");
    CHECK(amp::AmpCalReader::slice_provenance(g, 2) == amp::AMP_PROV_SHRUNK, "64 samples: exactly half -> shrunk");
    CHECK(amp::AmpCalReader::slice_provenance(g, 3) == amp::AMP_PROV_POOLED, "0 samples on an aligned tensor: pooled stand-in");
    g.rep_name = "blk.0.ffn_down_exps.weight";
    CHECK(amp::AmpCalReader::slice_provenance(g, 3) == amp::AMP_PROV_ISOTROPIC, "0 samples on ffn_down: constant isotropic stand-in");
    CHECK(amp::AmpCalReader::slice_provenance(g, 9) == amp::AMP_PROV_ISOTROPIC, "out-of-range expert is imputed too");
    g.kind = amp::AMP_HESS_FULL_TRIU; g.n_experts = 1;
    CHECK(amp::AmpCalReader::slice_provenance(g, -1) == amp::AMP_PROV_MEASURED, "dense full Hessian is measured");
    // item 7 part: expected events
    std::vector<amp::AmpRoutedExpected> exp(1); exp[0].name = "blk.0.ffn_up_exps.weight"; exp[0].layer = 0; exp[0].n_experts = 8;
    std::unordered_map<std::string, amp::AmpRoutedStat> st;
    amp::AmpRoutedStat s1; s1.has_group = true; s1.n_experts = 8; s1.raw_total = 2000; s1.expected_events = 2000; s1.has_gate = true; s1.gate_events = 2000; s1.gate_sum = 900.0;
    st[exp[0].name] = s1;
    std::string e3;
    CHECK(amp::amp_check_routed_coverage(exp, st, -1, -1, true, &e3), "events equal to tokens x top-k pass");
    st[exp[0].name].raw_total = 130; st[exp[0].name].gate_events = 130;   // the last layer only saw the output rows
    CHECK(!amp::amp_check_routed_coverage(exp, st, -1, -1, true, &e3) && e3.find("cropped") != std::string::npos, "a layer that saw 6.5% of tokens x top-k is refused (item 7)");
    fs::remove_all(dir);
    printf("  [PASS] test_raw_flag_and_provenance\n");
}

// ---------------------------------------------------------------------------------------------------------------------
// Item 3: ranking evidence at the hot/cold cutoff
// ---------------------------------------------------------------------------------------------------------------------
static void test_ranking_evidence() {
    amp::AmpRankEvidence ev; std::string why;
    std::vector<double> distinct(16); for (int i = 0; i < 16; ++i) distinct[(size_t) i] = 100.0 - i;
    CHECK(amp::amp_expert_ranking_evidence(distinct, 4, ev, &why) && ev.tie_size == 0 && ev.n_zero == 0 && ev.events == 1480.0, "distinct scores: no tie, events summed");
    // the DeepSeek failure: experts 0..5 positive, everything else zero, 80% hot of 384
    std::vector<double> ds(384, 0.0); for (int i = 0; i < 6; ++i) ds[(size_t) i] = 10.0 + i;
    CHECK(!amp::amp_expert_ranking_evidence(ds, 307, ev, &why) && ev.tie_size == 378 && ev.tie_in_hot == 301 && ev.tie_in_cold == 77 && why.find("zero hits") != std::string::npos,
          "6 positive of 384 at an 80% cutoff: 378 zero-hit experts straddle it (301 hot / 77 cold by ID) -> insufficient");
    // zeros that all land cold are fine: 300 positive + 84 zero-hit, cutoff 307 puts 7 zero-hit hot?  no: 300 positive < 307 -> straddle
    std::vector<double> d2(384, 0.0); for (int i = 0; i < 300; ++i) d2[(size_t) i] = 1000.0 - i;
    CHECK(!amp::amp_expert_ranking_evidence(d2, 307, ev, &why) && ev.tie_in_hot == 7, "300 positive experts cannot fill 307 hot slots: the last 7 hot are picked by ID among zeros");
    CHECK(amp::amp_expert_ranking_evidence(d2, 300, ev, &why) && ev.tie_size == 0, "hot count equal to the positive population: cutoff falls between positive and zero, no tie crosses it");
    CHECK(amp::amp_expert_ranking_evidence(d2, 200, ev, &why), "cutoff inside the positive experts with distinct counts passes");
    // a small positive tie is reported but tolerated; a big one is not
    std::vector<double> d3(32); for (int i = 0; i < 32; ++i) d3[(size_t) i] = 100.0 - i; d3[10] = d3[11] = d3[12] = 50.0;
    CHECK(amp::amp_expert_ranking_evidence(d3, 30, ev, &why, 8) && ev.tie_size == 3 && ev.tie_in_hot == 1 && ev.tie_in_cold == 2, "3 tied experts across the cutoff are reported (1 hot / 2 cold) and tolerated under the limit");
    CHECK(!amp::amp_expert_ranking_evidence(d3, 30, ev, &why, 2) && why.find("limit 2") != std::string::npos, "...but not above the limit");
    CHECK(amp::amp_expert_ranking_evidence(d3, 0, ev, &why) && amp::amp_expert_ranking_evidence(d3, 32, ev, &why), "everything on one side: nothing to rank");
    std::vector<double> bad = distinct; bad[3] = -1.0;
    CHECK(!amp::amp_expert_ranking_evidence(bad, 4, ev, &why), "negative score refused");
    bad[3] = std::nan("");
    CHECK(!amp::amp_expert_ranking_evidence(bad, 4, ev, &why), "NaN refused");
    // events
    CHECK(amp::amp_routed_events_match(1000.0, 1000.0, 0.01), "exact events pass");
    CHECK(amp::amp_routed_events_match(1005.0, 1000.0, 0.01), "within tolerance");
    CHECK(!amp::amp_routed_events_match(1100.0, 1000.0, 0.01, &why) && why.find("1100") != std::string::npos, "10% off refused");
    CHECK(!amp::amp_routed_events_match(100.0, 1000.0, 0.01), "a layer that saw 10% of the expected events refused (cropped final layer)");
    CHECK(!amp::amp_routed_events_match(1000.0, 0.0, 0.01, &why) && why.find("not known") != std::string::npos, "unknown expectation is itself insufficient");
    printf("  [PASS] test_ranking_evidence\n");
}

// llama-m5-plan CLI: strict counts, header events, cutoff ties, override flag
static int run_shell(const std::string & cmd) { return std::system(cmd.c_str()); }
static std::string read_all(const fs::path & p) { std::ifstream f(p, std::ios::binary); return std::string((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>()); }

static void test_m5_plan_cli(const std::string & self_exe) {
    fs::path planner = fs::path(self_exe).parent_path() / "llama-m5-plan";
#if defined(_WIN32)
    planner += ".exe";
#endif
    CHECK(fs::exists(planner), "test-encfix-a needs llama-m5-plan next to it (a green run must mean it ran)");
    if (!fs::exists(planner)) return;
    const fs::path dir = uniq_dir("encfix_a_plancli");
    fs::create_directories(dir);
    const int E = 512, L = 2;
    auto write_counts = [&](const fs::path & p, std::vector<double> (*gen)(int, int), const char * header, int skip_expert, bool dup) {
        std::ofstream o(p);
        double tot = 0.0;
        std::vector<std::vector<double>> v;
        for (int l = 0; l < L; ++l) { v.push_back(gen(l, E)); for (double x : v.back()) tot += x; }
        if (header) {
            // topk 1: tokens == events per layer
            o << "# m5trace counts v2 phase all tokens " << (long long) (tot / L) << " topk 1 experts " << E << " layers " << L << "\n";
        }
        for (int l = 0; l < L; ++l) for (int e = 0; e < E; ++e) {
            if (l == 1 && e == skip_expert) continue;
            o << l << '\t' << e << '\t' << (long long) v[(size_t) l][(size_t) e] << '\n';
            if (dup && l == 0 && e == 5) o << l << '\t' << e << '\t' << 1 << '\n';
        }
    };
    auto distinct = [](int l, int n) { std::vector<double> v((size_t) n); for (int e = 0; e < n; ++e) v[(size_t) e] = 100000.0 - 7.0 * e + l; return v; };
    auto few_pos  = [](int, int n) { std::vector<double> v((size_t) n, 0.0); for (int e = 0; e < 5; ++e) v[(size_t) e] = 5000.0 + 13.0 * e; return v; };
    // [ENC-INT] ENCFIX-B made the planner take its identity from a model + calibration (and a complete error table): tiny native fixture with the same E x L as these counts
    const fs::path fx_model = dir / "fx_native.gguf", fx_cal = dir / "fx.ampcal";
    fx_make_native(fx_model, 0, 256, 256, E, L);
    CHECK(fx_make_cal(fx_cal, fx_model, CalOpts{}, 256, 256, E, L, 1000u), "write the fixture calibration");
    const std::string base = "\"" + planner.string() + "\" -m \"" + fx_model.string() + "\" --cal \"" + fx_cal.string() + "\" --err-synthetic-fallback --hot mx4 --cold aif25 --expert-bits 3.26 --out ";
    auto plan_cmd = [&](const fs::path & counts, const fs::path & out, const std::string & extra, const fs::path & log) {
        return base + "\"" + out.string() + "\" --counts \"" + counts.string() + "\" " + extra + " > \"" + log.string() + "\" 2>&1";
    };
    const fs::path c_ok = dir / "ok.tsv", c_nohdr = dir / "nohdr.tsv", c_dup = dir / "dup.tsv", c_miss = dir / "miss.tsv", c_few = dir / "few.tsv", c_bad = dir / "badev.tsv";
    write_counts(c_ok, +distinct, "h", -1, false);
    write_counts(c_nohdr, +distinct, nullptr, -1, false);
    write_counts(c_dup, +distinct, "h", -1, true);
    write_counts(c_miss, +distinct, "h", 100, false);
    write_counts(c_few, +few_pos, "h", -1, false);
    {   // header with wrong totals: tokens x top-k 10% too high
        std::string t = read_all(c_ok);
        const size_t p0 = t.find("tokens ") + 7, p1 = t.find(" topk");
        const long long tk = std::atoll(t.substr(p0, p1 - p0).c_str());
        t.replace(p0, p1 - p0, std::to_string(tk + tk / 10));
        std::ofstream(c_bad) << t;
    }
    const fs::path out = dir / "p.m5plan", log = dir / "l.log";
    fs::remove(out);
    CHECK(run_shell(plan_cmd(c_ok, out, "", log)) == 0 && fs::exists(out), "complete counts with a matching header produce a plan");
    CHECK(read_all(log).find("match tokens x top-k") != std::string::npos && read_all(log).find("cutoff layer") != std::string::npos, "...and the events + cutoff evidence lines are printed");
    fs::remove(out);
    CHECK(run_shell(plan_cmd(c_dup, out, "", log)) != 0 && read_all(log).find("more than one row") != std::string::npos && !fs::exists(out), "duplicate (layer, expert) rows are refused, not summed");
    CHECK(run_shell(plan_cmd(c_miss, out, "", log)) != 0 && read_all(log).find("no row for 1 of 512") != std::string::npos && !fs::exists(out), "a missing expert row is refused, not read as zero");
    CHECK(run_shell(plan_cmd(c_nohdr, out, "", log)) != 0 && read_all(log).find("not known") != std::string::npos && !fs::exists(out), "header-less counts without --topk/--tokens: event total unknown -> refused");
    CHECK(run_shell(plan_cmd(c_bad, out, "", log)) != 0 && read_all(log).find("tokens x top-k") != std::string::npos && !fs::exists(out), "header whose tokens x top-k disagrees with the counts is refused");
    CHECK(run_shell(plan_cmd(c_few, out, "", log)) != 0 && read_all(log).find("INSUFFICIENT") != std::string::npos && !fs::exists(out), "5 positive experts of 512: zero-hit experts straddle the cutoff -> no plan written");
    CHECK(run_shell(plan_cmd(c_few, out, "--allow-low-confidence-ranking", log)) == 0 && fs::exists(out) && read_all(log).find("LOW CONFIDENCE RANKING") != std::string::npos, "...--allow-low-confidence-ranking writes it with a loud line");
    fs::remove(out);
    {   // 9: impossible routing evidence
        auto write_hdr = [&](const fs::path & p, const std::string & hdr, double first_count) {
            std::ofstream o(p);
            o << hdr << "\n";
            for (int l = 0; l < L; ++l) for (int e = 0; e < E; ++e) o << l << '\t' << e << '\t' << (e == 0 ? first_count : (e == 1 ? 50.0 : 0.0)) << '\n';
        };
        const fs::path c_big = dir / "big.tsv", c_frac = dir / "frac.tsv";
        write_hdr(c_big, "# m5trace counts v2 phase all tokens 100 topk 2 experts 512 layers 2", 150.0);   // total 200 = 100 x 2, but one expert cannot be picked 150 times in 100 tokens
        CHECK(run_shell(plan_cmd(c_big, out, "", log)) != 0 && read_all(log).find("at most once per token") != std::string::npos && !fs::exists(out), "an expert with more hits than tokens is impossible and refused");
        { std::ofstream o(c_frac); o << "# m5trace counts v2 phase all tokens 100 topk 1 experts 512 layers 1\n"; for (int e = 0; e < E; ++e) o << 0 << '\t' << e << '\t' << (e == 0 ? "1.5" : "0") << '\n'; }
        CHECK(run_shell(plan_cmd(c_frac, out, "", log)) != 0 && !fs::exists(out), "fractional counts are refused");
        CHECK(run_shell(plan_cmd(c_ok, out, "--tokens 7", log)) != 0 && read_all(log).find("disagrees with the counts header") != std::string::npos, "--tokens contradicting the header is refused");
        CHECK(run_shell(plan_cmd(c_nohdr, out, "--topk 600 --tokens 1000000", log)) != 0 && read_all(log).find("exceeds") != std::string::npos, "top-k above the expert count is refused");
    }
    {   // R2-2 at the consumer: a trace-named counts file needs a matching manifest
        const fs::path td = dir / "tr"; fs::create_directories(td);
        const std::string pre = (td / "run").string();
        fs::copy_file(c_ok, pre + ".counts_all.tsv", fs::copy_options::overwrite_existing);
        for (const char * ext : { ".counts_decode.tsv", ".meta.txt", ".seq" }) std::ofstream(pre + ext) << "x";
        CHECK(run_shell(plan_cmd(pre + ".counts_all.tsv", out, "", log)) != 0 && read_all(log).find("manifest") != std::string::npos && !fs::exists(out), "llama-m5-plan refuses trace counts that have no manifest");
        std::string m = "m5trace-manifest 1\n";
        for (const char * ext : { ".counts_all.tsv", ".counts_decode.tsv", ".meta.txt", ".seq" }) m += m5_manifest_line(std::string(ext).substr(1), pre + ext);
        std::ofstream(pre + ".manifest") << m;
        CHECK(run_shell(plan_cmd(pre + ".counts_all.tsv", out, "", log)) == 0 && fs::exists(out), "...and accepts it once the manifest matches");
        fs::remove(out);
        std::ofstream(pre + ".seq") << "other run";
        CHECK(run_shell(plan_cmd(pre + ".counts_all.tsv", out, "", log)) != 0 && read_all(log).find("does not match") != std::string::npos, "...and refuses again when the sequence belongs to another run");
    }
    // header-less counts with explicit --topk 1 --tokens N pass
    {
        double tot = 0.0; for (double x : distinct(0, E)) tot += x;
        CHECK(run_shell(plan_cmd(c_nohdr, out, "--topk 1 --tokens " + std::to_string((long long) tot) , log)) == 0 && fs::exists(out), "header-less counts accepted when --topk and --tokens give the expectation (layer totals differ by 1 event: inside tolerance)");
    }
    if (g_failures == 0 || !std::getenv("ENCFIX_KEEP")) fs::remove_all(dir); else printf("  work dir kept: %s\n", dir.string().c_str());
    printf("  [PASS] test_m5_plan_cli\n");
}

// ---------------------------------------------------------------------------------------------------------------------
// Item 2 end to end through llama-amp-quantize: a real .ampcal WITHOUT routed-expert groups must not turn planned AIF25 cold experts into
// unweighted encodes (they are "unobserved" = absent from the topology, but the M5 plan asked for weighted encoding).
// ---------------------------------------------------------------------------------------------------------------------
static void test_m5_missing_expert_hessian_cli(const std::string & self_exe) {
    fs::path q_exe = fs::path(self_exe).parent_path() / "llama-amp-quantize";
#if defined(_WIN32)
    q_exe += ".exe";
#endif
    CHECK(fs::exists(q_exe), "item 2 test needs llama-amp-quantize next to the test binary");
    if (!fs::exists(q_exe)) return;
    const fs::path work = uniq_dir("encfix_a_item2");
    fs::remove_all(work); fs::create_directories(work);
    const int64_t LAT = 256, FF = 512, E = 32;
    uint32_t rng = 777u;
    auto rnd = [&]() { rng = rng * 1664525u + 1013904223u; return rng >> 8; };
    const fs::path src = work / "src.gguf";
    {
        ggml_init_params ip = { 96u * 1024u * 1024u, nullptr, false };
        ggml_context * c = ggml_init(ip);
        gguf_context * g = gguf_init_empty();
        gguf_set_val_str(g, "general.architecture", "nemochonk");
        gguf_set_val_u32(g, "nemochonk.block_count", 1u);
        gguf_set_val_u32(g, "nemochonk.attention.head_count_kv", 1u);
        gguf_set_val_u32(g, "nemochonk.attention.key_length", 256u);
        gguf_set_val_u32(g, "nemochonk.expert_count", (uint32_t) E);
        auto f32 = [&](const char * name, int64_t k, int64_t m) {
            ggml_tensor * t = (m == 1) ? ggml_new_tensor_1d(c, GGML_TYPE_F32, k) : ggml_new_tensor_2d(c, GGML_TYPE_F32, k, m);
            ggml_set_name(t, name);
            float * d = (float *) t->data;
            for (int64_t i = 0; i < ggml_nelements(t); ++i) d[i] = (m == 1) ? 1.0f : ((float) (rnd() % 2001) - 1000.0f) * 1e-4f;
            gguf_add_tensor(g, t);
        };
        f32("token_embd.weight", LAT, 64); f32("output_norm.weight", LAT, 1); f32("output.weight", LAT, 64); f32("blk.0.attn_norm.weight", LAT, 1);
        for (int kind = 1; kind <= 2; ++kind) {
            const int64_t K = kind == 1 ? LAT : FF, M = kind == 1 ? FF : LAT;
            ggml_tensor * t = ggml_new_tensor_3d(c, GGML_TYPE_MXFP4, K, M, E);
            ggml_set_name(t, kind == 1 ? "blk.0.ffn_up_exps.weight" : "blk.0.ffn_down_exps.weight");
            uint8_t * d = (uint8_t *) t->data;
            for (size_t b = 0; b < ggml_nbytes(t) / 17u; ++b) { d[b * 17] = (uint8_t) (121 + rnd() % 8u); for (int j = 1; j <= 16; ++j) d[b * 17 + j] = (uint8_t) (rnd() & 0xFF); }
            gguf_add_tensor(g, t);
        }
        gguf_write_to_file(g, src.string().c_str(), false);
        gguf_free(g); ggml_free(c);
    }
    const fs::path plan = work / "mx.m5plan";
    {
        amp::AmpM5Plan pl; pl.tier_hot = "mx4"; pl.tier_cold = "aif25";
        amp::AmpM5LayerPlan lp; lp.layer_idx = 0; lp.n_expert = E; lp.is_hot.assign((size_t) E, 0);
        for (int64_t e = 0; e < E; ++e) lp.is_hot[(size_t) e] = (e < 8);
        std::string err;
        CHECK(amp::amp_m5_build_perm(lp.is_hot, lp.perm, &lp.n_hot, &lp.n_cold, &err), "plan perm");
        pl.layers.push_back(std::move(lp));
        {   // [ENC-INT / ENCFIX-B] the plan records and the loader recomputes its payload bytes
            amp::AmpM5ExpertShape sh; sh.latent = LAT; sh.ff = FF; sh.n_expert = E;
            amp::AmpM5Tier th, tc;
            CHECK(amp::amp_m5_find_tier(pl.tier_hot, th, &err) && amp::amp_m5_find_tier(pl.tier_cold, tc, &err), "plan tiers");
            for (const auto & l : pl.layers) pl.bytes += (uint64_t) l.n_hot * amp::amp_m5_tier_expert_bytes(th, sh) + (uint64_t) l.n_cold * amp::amp_m5_tier_expert_bytes(tc, sh);
            pl.budget = pl.bytes;
        }
        CHECK(amp::amp_m5_write_plan(plan.string(), pl, LAT, FF, &err), "write plan");
    }
    const fs::path cal = work / "noexp.ampcal";
    {
        std::array<uint8_t, 32> msha{}; uint64_t msz = 0;
        CHECK(amp::fingerprint_gguf_header(src.string(), msha, msz), "fingerprint");
        amp::AmpCalMetadata meta; meta.arch = "nemochonk"; meta.model_file_size = msz; meta.model_sha256 = msha; meta.n_tokens_cal = 1024; meta.n_chunks = 1; meta.n_layers = 1;
        amp::AmpTensorRecord tr; tr.name = "output.weight"; tr.ne[0] = LAT; tr.ne[1] = 64; tr.layer_idx = -1; tr.hess_group_id = 0; tr.role_flags = amp::AMP_ROLE_OUTPUT;
        meta.topology.tensors = { tr };
        amp::AmpHessGroupData g; g.group_id = 0; g.rep_name = tr.name; g.K = LAT; g.n_experts = 1; g.kind = amp::AMP_HESS_FULL_TRIU; g.shared_ntok = 1024.0;
        g.shared_triu_f32.assign((size_t) (LAT * (LAT + 1) / 2), 0.0f);
        for (int64_t r = 0, pos = 0; r < LAT; ++r) { g.shared_triu_f32[(size_t) pos] = 1.0f; pos += LAT - r; }
        g.diag_f64.assign((size_t) LAT, 1.0);
        amp::AmpCalWriter w; std::string cerr;
        CHECK(w.open(cal.string(), meta, &cerr) && w.write_hess_group(g, &cerr) && w.finalize(meta, &cerr), "write .ampcal without expert groups");
    }
    const std::string cmd = "\"" + q_exe.string() + "\" --cal \"" + cal.string() + "\" --no-fold --quality fast --smoke-tokens 0 --bpw 4 --keep-structural-full --cpu-only -t 4 -m \"" +
                            src.string() + "\" --m5-plan \"" + plan.string() + "\" --allow-unbound-m5-plan";   // [ENC-INT] hand-made plan: not bound to this calibration (ENCFIX-B plan binding)
    const fs::path l1 = work / "l1.log", l2 = work / "l2.log";
    const int rc1 = run_shell(cmd + " -o \"" + (work / "o1.gguf").string() + "\" > \"" + l1.string() + "\" 2>&1");
    if (!(rc1 != 0 && read_all(l1).find("missing Hessian") != std::string::npos)) fprintf(stderr, "  item2 rc1=%d log: %s\n", rc1, read_all(l1).substr(0, 1500).c_str());
    CHECK(rc1 != 0 && read_all(l1).find("missing Hessian") != std::string::npos, "planned AIF25 cold experts without a calibration group are refused (no silent unweighted encode)");
    const fs::path o2 = work / "o2.gguf";
    const int rc2 = run_shell(cmd + " --allow-unweighted -o \"" + o2.string() + "\" > \"" + l2.string() + "\" 2>&1");
    if (rc2 != 0) fprintf(stderr, "  item2 rc2=%d log: %s\n", rc2, read_all(l2).substr(0, 1500).c_str());
    CHECK(rc2 == 0 && fs::exists(o2) && read_all(l2).find("WITHOUT a Hessian") != std::string::npos,
          "--allow-unweighted is the explicit override: a real encode runs and prints the unweighted-slice warning");
    {   // R2-3: an explicit ordinary --plan-file that names aif25_v3 for experts is also a request for weighted encoding
        const fs::path pf = work / "ordinary.plan", l3 = work / "l3.log";
        { std::ofstream o(pf); o << "blk.0.ffn_up_exps.weight aif25_v3\nblk.0.ffn_down_exps.weight aif25_v3\n"; }
        const std::string cmd2 = "\"" + q_exe.string() + "\" --cal \"" + cal.string() + "\" --no-fold --quality fast --smoke-tokens 0 --bpw 4 --keep-structural-full --cpu-only -t 4 -m \"" +
                                 src.string() + "\" --plan-file \"" + pf.string() + "\" --force-plan -o \"" + (work / "o3.gguf").string() + "\" > \"" + l3.string() + "\" 2>&1";
        CHECK(run_shell(cmd2) != 0 && read_all(l3).find("missing Hessian") != std::string::npos, "an explicit ordinary plan naming aif25_v3 for an expert without a calibration group is refused, not encoded unweighted");
    }
    fs::remove_all(work);
    printf("  [PASS] test_m5_missing_expert_hessian_cli\n");
}

// ---------------------------------------------------------------------------------------------------------------------
// Review blockers: expert-id map helpers (1, 3, 7), cache key (2), FNV known answer (12)
// ---------------------------------------------------------------------------------------------------------------------
static void test_review_blockers_pure() {
    std::string err;
    // 7: a singleton subset of a 64-expert group needs a map; identity needs none
    CHECK(amp::amp_expert_map_required(1, 64) && amp::amp_expert_map_required(77, 384) && !amp::amp_expert_map_required(64, 64) && !amp::amp_expert_map_required(1, 1),
          "map required whenever the tensor's expert count differs from the group's, singleton included");
    CHECK(amp::amp_validate_expert_map({ 7 }, 1, 64, &err), "singleton map to original expert 7 is valid");
    CHECK(!amp::amp_validate_expert_map({ 64 }, 1, 64, &err) && !amp::amp_validate_expert_map({ 1, 1 }, 2, 8, &err) && !amp::amp_validate_expert_map({ 1 }, 2, 8, &err),
          "out-of-range, repeated and wrong-length maps are refused");
    // 3: the reviewer's permuted example: raw counts [100,70,20,10], local order reversed, 50% hot
    const std::vector<uint64_t> counts = { 100, 70, 20, 10 };
    const std::vector<int64_t> rev = { 3, 2, 1, 0 };
    std::vector<double> sc;
    CHECK(amp::amp_gather_expert_scores(counts, &rev, 4, sc, &err) && sc == std::vector<double>({ 10, 20, 70, 100 }), "scores are read through the map (local expert 0 = original 3)");
    amp::AmpRankEvidence ev;
    CHECK(amp::amp_expert_ranking_evidence(sc, 2, ev, &err) && ev.tie_size == 0, "ranking the mapped scores is well defined");
    std::vector<int64_t> order = { 0, 1, 2, 3 };
    std::stable_sort(order.begin(), order.end(), [&](int64_t a, int64_t b) { return sc[(size_t) a] > sc[(size_t) b]; });
    CHECK(order[0] == 3 && order[1] == 2, "hot experts are local 3 and 2 (original 0 and 1), not local 0 and 1");
    const std::vector<int64_t> sub = { 3, 0 };
    CHECK(amp::amp_gather_expert_scores(counts, &sub, 2, sc, &err) && sc == std::vector<double>({ 10, 100 }), "a subset with fewer experts than the group is gathered by original id");
    CHECK(!amp::amp_gather_expert_scores(counts, nullptr, 2, sc, &err) && err.find("needs --expert-id-map") != std::string::npos, "a subset without a map is refused");
    // 1: maps are part of the shard hashes
    std::map<int, std::vector<int64_t>> a, b; a[0] = { 0, 1 }; b[0] = { 1, 0 };
    CHECK(amp::amp_expert_map_canon(a) != amp::amp_expert_map_canon(b) && amp::amp_expert_map_canon(a) == amp::amp_expert_map_canon(a) && amp::amp_expert_map_canon({}).empty(),
          "canonical map text differs for different maps, is stable, and is empty without a map");
    // 2: the automatic-calibration cache key covers every guard override
    std::array<uint8_t, 32> sha{}; sha[0] = 7;
    amp::AmpCalOptions o0; o0.n_tokens = 1000;
    const std::string k0 = amp::amp_compute_cal_cache_hex(sha, o0);
    auto key_with = [&](auto f) { amp::AmpCalOptions o = o0; f(o); return amp::amp_compute_cal_cache_hex(sha, o); };
    CHECK(!k0.empty() && k0 == amp::amp_compute_cal_cache_hex(sha, o0), "cache key is stable");
    CHECK(key_with([](amp::AmpCalOptions & o) { o.allow_degraded_cal = true; }) != k0, "--allow-degraded-cal changes the cache key (a degraded cal cannot satisfy a strict rerun)");
    CHECK(key_with([](amp::AmpCalOptions & o) { o.allow_incomplete_routed_cal = true; }) != k0, "--allow-incomplete-routed-cal changes the cache key");
    CHECK(key_with([](amp::AmpCalOptions & o) { o.cal_all_outputs = true; }) != k0, "--cal-all-outputs changes the cache key");
    // R2-1: the damping predicate (shard hash and slice code share it) covers mapped singletons
    CHECK(amp::amp_moe_damp_applies(8, false) && amp::amp_moe_damp_applies(1, true) && !amp::amp_moe_damp_applies(1, false), "rare damping (and so its shard-hash bit) applies to a mapped singleton");
    // R2-2: trace generation manifest
    {
        const fs::path d = uniq_dir("encfix_a_manifest"); fs::create_directories(d);
        const std::string pre = (d / "t").string();
        auto put = [&](const char * ext, const char * txt) { std::ofstream(pre + ext) << txt; };
        auto write_manifest = [&]() {
            std::string m = "m5trace-manifest 1\n";
            for (const char * ext : { ".counts_all.tsv", ".counts_decode.tsv", ".meta.txt", ".seq" }) m += m5_manifest_line(std::string(ext).substr(1), pre + ext);
            std::ofstream(pre + ".manifest") << m;
        };
        put(".counts_all.tsv", "a"); put(".counts_decode.tsv", "b"); put(".meta.txt", "c"); put(".seq", "d");
        CHECK(!m5_verify_manifest(pre, &err) && err.find("no ") != std::string::npos, "without a manifest a trace is refused");
        write_manifest();
        CHECK(m5_verify_manifest(pre, &err), "files matching the manifest verify");
        put(".counts_all.tsv", "NEW");   // a second run replaced one file and was interrupted
        CHECK(!m5_verify_manifest(pre, &err) && err.find("does not match") != std::string::npos, "new counts next to an old sequence/manifest are refused");
        fs::remove(pre + ".manifest");
        CHECK(!m5_verify_manifest(pre, &err), "the manifest is gone while a run is publishing: readers refuse");
        fs::remove_all(d);
    }
    // 12: FNV-1a known answers
    CHECK(m5_fnv64_update(M5_FNV64_BASIS, "", 0) == 14695981039346656037ull, "FNV-1a of the empty string is the offset basis");
    CHECK(m5_fnv64_update(M5_FNV64_BASIS, "a", 1) == 0xaf63dc4c8601ec8cull && m5_fnv64_update(M5_FNV64_BASIS, "foobar", 6) == 0x85944171f73967e8ull, "FNV-1a known answers (a, foobar)");
    printf("  [PASS] test_review_blockers_pure\n");
}

// ---------------------------------------------------------------------------------------------------------------------
// Items 1 + 5 end to end on a tiny qwen3moe (4 experts, 2 used): the calibrator records gate mass, it is consistent with the
// Hessian-side route counts, and the file refuses to be written when a layer range selects nothing.
// ---------------------------------------------------------------------------------------------------------------------
static void test_cal_e2e_gate_mass() {
    const fs::path work = uniq_dir("encfix_a_e2e");
    fs::create_directories(work);
    const int64_t D = 1024, M_q = 2048, M_kv = 128, FF = 1024, E = 4, V = 260;
    const fs::path f_moe = work / "tiny_moe.gguf", f_txt = work / "tiny_cal.txt";
    {
        ggml_init_params mp = { 160u * 1024u * 1024u, nullptr, false };
        ggml_context * ctx = ggml_init(mp);
        std::mt19937 rng(20261218u);
        std::normal_distribution<float> nd(0.0f, 0.04f);
        auto mk = [&](const char * nm, int64_t n0, int64_t n1, int64_t n2) {
            ggml_tensor * t = (n2 > 1) ? ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n0, n1, n2)
                                       : ((n1 > 1) ? ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n0, n1) : ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n0));
            ggml_set_name(t, nm);
            float * p = reinterpret_cast<float *>(t->data);
            for (int64_t i = 0; i < ggml_nelements(t); ++i) p[i] = (n1 == 1 && n2 == 1) ? 1.0f : nd(rng);
            return t;
        };
        gguf_context * gf = gguf_init_empty();
        gguf_set_val_str(gf, "general.architecture", "qwen3moe");
        gguf_set_val_u32(gf, "general.file_type", LLAMA_FTYPE_ALL_F32);
        gguf_set_val_str(gf, "tokenizer.ggml.model", "llama");
        gguf_set_val_u32(gf, "qwen3moe.context_length", 512u);
        gguf_set_val_u32(gf, "qwen3moe.embedding_length", (uint32_t) D);
        gguf_set_val_u32(gf, "qwen3moe.feed_forward_length", (uint32_t) FF);
        gguf_set_val_u32(gf, "qwen3moe.expert_feed_forward_length", (uint32_t) FF);
        gguf_set_val_u32(gf, "qwen3moe.block_count", 1u);
        gguf_set_val_u32(gf, "qwen3moe.attention.head_count", 32u);
        gguf_set_val_u32(gf, "qwen3moe.attention.head_count_kv", 2u);
        gguf_set_val_u32(gf, "qwen3moe.attention.key_length", 64u);
        gguf_set_val_u32(gf, "qwen3moe.attention.value_length", 64u);
        gguf_set_val_u32(gf, "qwen3moe.rope.dimension_count", 64u);
        gguf_set_val_f32(gf, "qwen3moe.attention.layer_norm_rms_epsilon", 1e-5f);
        gguf_set_val_u32(gf, "qwen3moe.expert_count", (uint32_t) E);
        gguf_set_val_u32(gf, "qwen3moe.expert_used_count", 2u);
        std::vector<std::string> toks = { "<unk>", "<s>", "</s>", "<|endoftext|>" };
        std::vector<int32_t> ttypes = { 2, 3, 3, 3 };
        for (int b = 0; b < 256; ++b) { char bn[16]; std::snprintf(bn, sizeof(bn), "<0x%02X>", b); toks.emplace_back(bn); ttypes.push_back(6); }
        std::vector<const char *> tc; for (const auto & x : toks) tc.push_back(x.c_str());
        std::vector<float> tscores(toks.size(), 0.0f);
        gguf_set_arr_str(gf, "tokenizer.ggml.tokens", tc.data(), tc.size());
        gguf_set_arr_data(gf, "tokenizer.ggml.token_type", GGUF_TYPE_INT32, ttypes.data(), ttypes.size());
        gguf_set_arr_data(gf, "tokenizer.ggml.scores", GGUF_TYPE_FLOAT32, tscores.data(), tscores.size());
        gguf_set_val_u32(gf, "tokenizer.ggml.unknown_token_id", 0u);
        gguf_set_val_u32(gf, "tokenizer.ggml.bos_token_id", 1u);
        gguf_set_val_u32(gf, "tokenizer.ggml.eos_token_id", 2u);
        gguf_set_val_bool(gf, "tokenizer.ggml.add_bos_token", true);
        gguf_add_tensor(gf, mk("token_embd.weight", D, V, 1));
        gguf_add_tensor(gf, mk("output_norm.weight", D, 1, 1));
        gguf_add_tensor(gf, mk("output.weight", D, V, 1));
        gguf_add_tensor(gf, mk("blk.0.attn_norm.weight", D, 1, 1));
        gguf_add_tensor(gf, mk("blk.0.attn_q.weight", D, M_q, 1));
        gguf_add_tensor(gf, mk("blk.0.attn_k.weight", D, M_kv, 1));
        gguf_add_tensor(gf, mk("blk.0.attn_v.weight", D, M_kv, 1));
        gguf_add_tensor(gf, mk("blk.0.attn_output.weight", M_q, D, 1));
        gguf_add_tensor(gf, mk("blk.0.attn_q_norm.weight", 64, 1, 1));
        gguf_add_tensor(gf, mk("blk.0.attn_k_norm.weight", 64, 1, 1));
        gguf_add_tensor(gf, mk("blk.0.ffn_norm.weight", D, 1, 1));
        gguf_add_tensor(gf, mk("blk.0.ffn_gate_inp.weight", D, E, 1));
        gguf_add_tensor(gf, mk("blk.0.ffn_gate_exps.weight", D, FF, E));
        gguf_add_tensor(gf, mk("blk.0.ffn_up_exps.weight", D, FF, E));
        gguf_add_tensor(gf, mk("blk.0.ffn_down_exps.weight", FF, D, E));
        gguf_write_to_file(gf, f_moe.string().c_str(), false);
        gguf_free(gf); ggml_free(ctx);
    }
    {
        std::ofstream tf(f_txt, std::ios::binary | std::ios::trunc);
        for (int r = 0; r < 16; ++r) tf << "document alpha sequence " << r << " verifying token parity<|endoftext|>second segment " << (r * 7) << "\n\n\n";
    }
    auto run = [&](const fs::path & out, int lmin, int lmax) {
        amp::AmpCalOptions co;
        co.model_path = f_moe.string(); co.out_path = out.string(); co.calib_text_path = f_txt.string();
        co.n_tokens = 128; co.chunk_size = 64; co.legacy_mix = true; co.run_probe = false; co.cpu_only = true;
        co.cal_layer_min = lmin; co.cal_layer_max = lmax;
        return amp::amp_run_calibration(co);
    };
    const fs::path cal = work / "g.ampcal";
    const auto sm = run(cal, -1, -1);
    if (!sm.ok) fprintf(stderr, "  calibration error: %s\n", sm.error_msg.c_str());
    CHECK(sm.ok, "calibration of a tiny 4-expert top-2 model succeeds with the coverage guard on");
    if (sm.ok) {
        amp::AmpCalReader r; std::string err;
        CHECK(r.open(cal.string(), &err) && r.version() == amp::AMPCAL_VERSION, "file is v4");
        int n_moe = 0;
        for (const auto & te : r.meta().hess_toc) {
            if (te.n_experts != E) continue;
            ++n_moe;
            amp::AmpHessGroupData g;
            CHECK(r.load_hess_group(te.group_id, g, &err), "load routed group");
            CHECK(g.has_gate_mass == 1 && g.gate_sum.size() == (size_t) E && g.gate_sq.size() == (size_t) E, "routed group has a gate-mass block");
            uint64_t raw = 0; for (uint64_t c : g.raw_expert_counts) raw += c;
            double gs = 0.0; for (double v : g.gate_sum) gs += v;
            const double tokens = (double) raw / 2.0;                       // 2 experts per token
            CHECK(raw > 0 && raw % 2u == 0u, "routed events are tokens x top-2");
            // softmax probabilities of the selected 2 of 4 sum to <= 1 per token (exactly 1 when the model normalises them)
            CHECK(gs > 0.0 && gs <= tokens * 1.0001, "total gate mass per token is in (0, 1]");
            for (size_t e = 0; e < (size_t) E; ++e) {
                CHECK(g.gate_sq[e] <= g.gate_sum[e] * 1.0001 + 1e-12, "sum of squares <= sum for weights in [0,1]");
                CHECK((g.raw_expert_counts[e] == 0) == (g.gate_sum[e] == 0.0), "an expert has gate mass exactly when it was routed to");
            }
        }
        CHECK(n_moe >= 2, "gate/up and down routed groups present");
    }
    {   // item 10: asking for far more tokens than the corpus holds would feed the same text again and again
        auto run_big = [&](const fs::path & out, bool allow) {
            amp::AmpCalOptions co;
            co.model_path = f_moe.string(); co.out_path = out.string(); co.calib_text_path = f_txt.string();
            co.n_tokens = 6000; co.chunk_size = 256; co.legacy_mix = true; co.run_probe = false; co.cpu_only = true;
            co.allow_degraded_cal = allow;
            return amp::amp_run_calibration(co);
        };
        const auto rep = run_big(work / "rep.ampcal", false);
        CHECK(!rep.ok && rep.error_msg.find("repeats") != std::string::npos && !fs::exists(work / "rep.ampcal"), "repeated corpus text is refused and nothing is published");
        const auto rep_ok = run_big(work / "rep_ok.ampcal", true);
        CHECK(rep_ok.ok && rep_ok.repeated_tokens >= 4000 && rep_ok.unique_source_tokens > 0, "--allow-degraded-cal accepts it and the summary records the repeats");
    }
    {   // R2-4: ONE long document feeds both the short and the deep pass; the deep pass re-reads what the short pass already used
        const fs::path f_long = work / "long.txt";
        { std::ofstream o(f_long, std::ios::binary); std::string t; for (int i = 0; t.size() < 33500; ++i) t += "alpha doc line " + std::to_string(i * 7919 % 10007) + " tokens vary\n"; o << t; }
        amp::AmpCalOptions co;
        co.model_path = f_moe.string(); co.out_path = (work / "long.ampcal").string(); co.calib_text_path = f_long.string();
        co.n_tokens = 32768; co.chunk_size = 512; co.deep_frac = 0.10; co.deep_ctx_len = 512; co.run_probe = false; co.cpu_only = true;
        co.cal_all_outputs = true;   // [ENC-INT] the tiny test model crops its last FFN to output rows; without this the routed-coverage guard (item 5) fires first and the repeat check is never reached
        const auto lr = amp::amp_run_calibration(co);
        if (lr.ok) fprintf(stderr, "  cross-pass: unexpectedly ok (repeated=%llu)\n", (unsigned long long) lr.repeated_tokens);
        if (!lr.ok && lr.error_msg.find("repeats") == std::string::npos) fprintf(stderr, "  cross-pass: refused for another reason: %s\n", lr.error_msg.c_str());
        CHECK(!lr.ok && lr.error_msg.find("repeats") != std::string::npos, "one document read by both the short and the deep pass is counted as repeated and refused in strict mode");
    }
    const auto bad = run(work / "bad.ampcal", 5, 9);
    CHECK(!bad.ok && bad.error_msg.find("routed") != std::string::npos, "a layer range that selects no routed layer refuses to write");
    CHECK(!fs::exists(work / "bad.ampcal"), "...and nothing was published");
    fs::remove_all(work);
    printf("  [PASS] test_cal_e2e_gate_mass\n");
}

int main(int, char ** argv) {
    printf("=== test-encfix-a ===\n");
    test_ampcal_v4_gate_mass();
    test_routed_coverage_check();
    test_enumerate_routed_tensors();
    test_m5_gate_tally();
    test_review_blockers_pure();
    test_raw_flag_and_provenance();
    test_ranking_evidence();
    test_m5_plan_cli(argv[0]);
    test_m5_missing_expert_hessian_cli(argv[0]);
    test_cal_e2e_gate_mass();
    if (g_failures == 0) { printf("=== ALL ENCFIX-A TESTS PASSED ===\n"); return 0; }
    fprintf(stderr, "=== FAILED (%d failures) ===\n", g_failures);
    return 1;
}
