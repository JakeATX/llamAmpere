// CPU unit tests for amp_dkl_alloc (Degrade-One Delta-KL bit-allocator).

#include "amp_dkl_alloc.h"
#include "amp_floor_meter.h"
#include "amp_m5_alloc.h"
#include "amp_m5_tiers.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <limits>
#include <set>
#include <sstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

static int g_failures = 0;

#define CHECK(cond, ...) do { \
    if (!(cond)) { \
        fprintf(stderr, "[FAIL] %s:%d: ", __FILE__, __LINE__); \
        fprintf(stderr, __VA_ARGS__); \
        fprintf(stderr, "\n"); \
        ++g_failures; \
    } \
} while (0)

static bool near(double a, double b, double tol = 1e-9) {
    return std::fabs(a - b) <= tol;
}

static amp::AmpDklEdge mk_edge(
        const std::string & id,
        const std::string & fc,
        const std::string & fn,
        uint64_t bc,
        uint64_t bn,
        double dkl,
        bool pinned = false,
        int32_t layer = -1,
        const std::string & role = "") {
    amp::AmpDklEdge e;
    e.unit_id = id;
    e.format_cur = fc;
    e.format_next = fn;
    e.bytes_cur = bc;
    e.bytes_next = bn;
    e.delta_kl_by_domain[""] = dkl;
    e.pinned = pinned;
    e.layer_idx = layer;
    e.role = role;
    return e;
}

// Test 1: Exact reproduction of a brute-force optimal allocation on a toy 4-unit 3-state problem.
static void test_toy_bruteforce_optimal() {
    // 4 units, equal step byte deltas (100 -> 60 -> 20 bytes each; dB=40 per step).
    // Convex step costs so greedy dKL/dB matches the exact global optimum for any target divisible by 40.
    std::vector<amp::AmpDklEdge> edges = {
        mk_edge("u0", "mxfp4", "aif35_v3", 100, 60, 0.010),
        mk_edge("u0", "aif35_v3", "aif25_v3", 60, 20, 0.050),
        mk_edge("u1", "mxfp4", "aif35_v3", 100, 60, 0.004),
        mk_edge("u1", "aif35_v3", "aif25_v3", 60, 20, 0.018),
        mk_edge("u2", "mxfp4", "aif35_v3", 100, 60, 0.020),
        mk_edge("u2", "aif35_v3", "aif25_v3", 60, 20, 0.030),
        mk_edge("u3", "mxfp4", "aif35_v3", 100, 60, 0.002),
        mk_edge("u3", "aif35_v3", "aif25_v3", 60, 20, 0.009),
    };
    const double cost[4][3] = {
        { 0.0, 0.010, 0.060 },
        { 0.0, 0.004, 0.022 },
        { 0.0, 0.020, 0.050 },
        { 0.0, 0.002, 0.011 },
    };
    const uint64_t sz[3] = { 100, 60, 20 };

    for (uint64_t target : { 400ULL, 360ULL, 320ULL, 280ULL, 240ULL, 200ULL, 160ULL, 120ULL, 80ULL }) {
        double best_kl = 1e99;
        for (int a = 0; a < 3; ++a)
            for (int b = 0; b < 3; ++b)
                for (int c = 0; c < 3; ++c)
                    for (int d = 0; d < 3; ++d) {
                        const uint64_t tb = sz[a] + sz[b] + sz[c] + sz[d];
                        if (tb <= target) {
                            const double kl = cost[0][a] + cost[1][b] + cost[2][c] + cost[3][d];
                            if (kl < best_kl) best_kl = kl;
                        }
                    }
        amp::AmpDklOptions opts;
        opts.target_bytes = target;
        opts.ladder_name = "nano_3way";
        const auto res = amp::amp_dkl_allocate(edges, opts);
        CHECK(res.ok, "bruteforce target=%llu failed: %s", (unsigned long long) target, res.error_msg.c_str());
        CHECK(res.total_bytes <= target, "target=%llu exceeded: got %llu", (unsigned long long) target, (unsigned long long) res.total_bytes);
        CHECK(near(res.total_delta_kl, best_kl, 1e-12),
              "target=%llu non-optimal: got %.12f vs brute %.12f", (unsigned long long) target, res.total_delta_kl, best_kl);
    }
    printf("[PASS] test_toy_bruteforce_optimal\n");
}

// Test 2: Non-uniform byte deltas (greedy ratio min dKL/dBytes beats naive min dKL!).
static void test_ratio_ordering_vs_raw_dkl() {
    // u_small: saves 10 B for dKL=0.005 (ratio = 0.00050)
    // u_big:   saves 100 B for dKL=0.010 (ratio = 0.00010 -> 5x cheaper per byte!)
    std::vector<amp::AmpDklEdge> edges = {
        mk_edge("u_small", "ai65nl", "ait4_u2_512", 110, 100, 0.005),
        mk_edge("u_big",   "mxfp4",  "aif25_v3",    200, 100, 0.010),
    };
    amp::AmpDklOptions opts;
    opts.target_bytes = 210; // all-max=310, need to save >=100
    const auto res = amp::amp_dkl_allocate(edges, opts);
    CHECK(res.ok, "ratio test failed: %s", res.error_msg.c_str());
    CHECK(res.total_bytes == 210, "expected 210 B, got %llu", (unsigned long long) res.total_bytes);
    CHECK(res.units[0].unit_id == "u_big" && res.units[0].format == "aif25_v3", "u_big should degrade first");
    CHECK(res.units[1].unit_id == "u_small" && res.units[1].format == "ai65nl", "u_small should stay high");
    CHECK(near(res.total_delta_kl, 0.010), "expected dKL=0.010, got %.12f", res.total_delta_kl);
    printf("[PASS] test_ratio_ordering_vs_raw_dkl\n");
}

// Test 3: Multi-step 3-way ladder (MXFP4 -> AIF35 -> AIF25) AND convex hull lookahead on non-convex slopes.
static void test_3way_and_convex_hull() {
    // Unit A has non-convex slopes:
    //   mxfp4 -> aif35_v3: dB=50, dKL=0.020 (slope 0.00040)
    //   aif35_v3 -> aif25_v3: dB=50, dKL=0.002 (slope 0.00004)  -> combined slope 0.022/100 = 0.00022
    // Unit B has slope 0.00030 across dB=100.
    // Without hull: picks B (0.00030 < 0.00040), total dKL=0.030.
    // With hull: skips A's intermediate, picks A->aif25_v3 (0.00022 < 0.00030), total dKL=0.022!
    std::vector<amp::AmpDklEdge> edges = {
        mk_edge("uA", "mxfp4",    "aif35_v3", 200, 150, 0.020),
        mk_edge("uA", "aif35_v3", "aif25_v3", 150, 100, 0.002),
        mk_edge("uB", "mxfp4",    "aif25_v3", 200, 100, 0.030),
    };
    amp::AmpDklOptions opts_raw;
    opts_raw.target_bytes = 300;
    const auto r_raw = amp::amp_dkl_allocate(edges, opts_raw);
    CHECK(r_raw.ok && r_raw.units[0].format == "mxfp4" && r_raw.units[1].format == "aif25_v3", "raw greedy picked wrong unit");
    CHECK(near(r_raw.total_delta_kl, 0.030), "raw greedy expected 0.030, got %.12f", r_raw.total_delta_kl);

    amp::AmpDklOptions opts_hull = opts_raw;
    opts_hull.convexify_hull = true;
    const auto r_hull = amp::amp_dkl_allocate(edges, opts_hull);
    CHECK(r_hull.ok && r_hull.hull_skipped_edges == 1, "hull should skip 1 non-convex edge");
    CHECK(r_hull.units[0].format == "aif25_v3" && r_hull.units[1].format == "mxfp4", "hull should jump uA to aif25_v3");
    CHECK(near(r_hull.total_delta_kl, 0.022), "hull expected 0.022, got %.12f", r_hull.total_delta_kl);
    printf("[PASS] test_3way_and_convex_hull\n");
}

// Test 4: Pinned units & infeasible budget guard.
static void test_pinned_and_infeasible() {
    std::vector<amp::AmpDklEdge> edges = {
        mk_edge("token_embd.weight", "q8_0", "ai65nl", 800, 600, 0.0, /*pinned=*/true),
        mk_edge("blk.0.ffn_gate_inp.weight", "f32", "f32", 160, 160, 0.0, /*pinned=*/true),
        mk_edge("blk.0.attn_k.weight", "ai65nl", "ait4_u2_512", 100, 60, 0.01),
    };
    amp::AmpDklOptions opts;
    opts.target_bytes = 1020; // 800 + 160 + 60 = 1020 exact
    const auto ok_res = amp::amp_dkl_allocate(edges, opts);
    CHECK(ok_res.ok && ok_res.total_bytes == 1020 && ok_res.n_pinned == 2, "pinned feasible failed");
    for (const auto & u : ok_res.units) {
        if (u.unit_id == "token_embd.weight") CHECK(u.format == "q8_0", "token_embd must stay pinned");
        if (u.unit_id == "blk.0.ffn_gate_inp.weight") CHECK(u.format == "f32", "router must stay pinned");
    }
    opts.target_bytes = 1019;
    const auto bad_res = amp::amp_dkl_allocate(edges, opts);
    CHECK(!bad_res.ok, "infeasible target_bytes should fail closed");
    printf("[PASS] test_pinned_and_infeasible\n");
}

// Test 5: Non-monotonic dKL safety guards (STRICT_FAIL, CLAMP_ZERO, ALLOW_SIGNED).
static void test_non_monotonic_guards() {
    std::vector<amp::AmpDklEdge> edges = {
        mk_edge("u0", "mxfp4", "aif25_v3", 100, 50, -0.005),
        mk_edge("u1", "mxfp4", "aif25_v3", 100, 50,  0.002),
    };
    amp::AmpDklOptions strict;
    strict.target_bytes = 150;
    strict.non_mono_policy = amp::AMP_DKL_NONMONO_STRICT_FAIL;
    CHECK(!amp::amp_dkl_allocate(edges, strict).ok, "STRICT_FAIL must reject negative dKL");

    amp::AmpDklOptions clamp;
    clamp.target_bytes = 150;
    clamp.non_mono_policy = amp::AMP_DKL_NONMONO_CLAMP_ZERO;
    const auto r_clamp = amp::amp_dkl_allocate(edges, clamp);
    CHECK(r_clamp.ok && r_clamp.non_monotonic_edges == 1 && r_clamp.negative_edges_clamped == 1, "CLAMP_ZERO counts wrong");
    CHECK(near(r_clamp.total_delta_kl, clamp.neg_noise_floor) && near(r_clamp.total_delta_kl_raw, -0.005), "CLAMP_ZERO noise floor sum wrong");

    amp::AmpDklOptions clamp0 = clamp;
    clamp0.neg_noise_floor = 0.0;
    const auto r_clamp0 = amp::amp_dkl_allocate(edges, clamp0);
    CHECK(r_clamp0.ok && near(r_clamp0.total_delta_kl, 0.0), "explicit noise_floor=0 sum wrong");

    amp::AmpDklOptions sgn;
    sgn.target_bytes = 150;
    sgn.non_mono_policy = amp::AMP_DKL_NONMONO_ALLOW_SIGNED;
    const auto r_sgn = amp::amp_dkl_allocate(edges, sgn);
    CHECK(r_sgn.ok && near(r_sgn.total_delta_kl, -0.005), "ALLOW_SIGNED sum wrong");
    printf("[PASS] test_non_monotonic_guards\n");
}

// Test 6: Domain-weighted KL combination + NaN/Inf rejection + layer weights.
static void test_domain_weights_and_nan_guard() {
    amp::AmpDklEdge e0;
    e0.unit_id = "u0"; e0.format_cur = "mxfp4"; e0.format_next = "aif25_v3";
    e0.bytes_cur = 100; e0.bytes_next = 50; e0.layer_idx = 1;
    e0.delta_kl_by_domain = { { "coding", 0.01 }, { "agentic", 0.01 }, { "rag", 0.50 } };

    amp::AmpDklEdge e1;
    e1.unit_id = "u1"; e1.format_cur = "mxfp4"; e1.format_next = "aif25_v3";
    e1.bytes_cur = 100; e1.bytes_next = 50; e1.layer_idx = 2;
    e1.delta_kl_by_domain = { { "coding", 0.05 }, { "agentic", 0.05 }, { "rag", 0.01 } };

    // Emphasize coding+agentic over rag -> u0 (low coding/agentic loss) degrades first!
    amp::AmpDklOptions opts;
    opts.target_bytes = 150;
    opts.domain_weights = { { "coding", 0.5 }, { "agentic", 0.5 }, { "rag", 0.0 } };
    const auto r_ca = amp::amp_dkl_allocate({ e0, e1 }, opts);
    CHECK(r_ca.ok && r_ca.units[0].format == "aif25_v3" && r_ca.units[1].format == "mxfp4", "coding/agentic weighting failed");
    CHECK(near(r_ca.total_delta_kl, 0.01), "expected weighted dKL=0.01, got %.12f", r_ca.total_delta_kl);

    // Emphasize rag -> u1 degrades first!
    opts.domain_weights = { { "coding", 0.0 }, { "agentic", 0.0 }, { "rag", 1.0 } };
    const auto r_rag = amp::amp_dkl_allocate({ e0, e1 }, opts);
    CHECK(r_rag.ok && r_rag.units[0].format == "mxfp4" && r_rag.units[1].format == "aif25_v3", "rag weighting failed");

    // NaN / Inf guard
    amp::AmpDklEdge e_nan = e0;
    e_nan.delta_kl_by_domain["coding"] = std::numeric_limits<double>::quiet_NaN();
    CHECK(!amp::amp_dkl_allocate({ e_nan }, opts).ok, "NaN delta_kl must fail closed");
    amp::AmpDklEdge e_inf = e0;
    e_inf.delta_kl_by_domain["coding"] = std::numeric_limits<double>::infinity();
    CHECK(!amp::amp_dkl_allocate({ e_inf }, opts).ok, "Inf delta_kl must fail closed");
    // P0-2: Incomplete domain set on an edge must fail closed by default (and succeed only with allow_partial_domains).
    amp::AmpDklEdge e_partial;
    e_partial.unit_id = "u_part"; e_partial.format_cur = "mxfp4"; e_partial.format_next = "aif25_v3";
    e_partial.bytes_cur = 100; e_partial.bytes_next = 50;
    e_partial.delta_kl_by_domain = { { "coding", 0.01 } };
    amp::AmpDklOptions pd_opts;
    pd_opts.target_bytes = 150;
    CHECK(!amp::amp_dkl_allocate({ e0, e_partial }, pd_opts).ok, "P0-2: partial domain edge must fail closed");
    pd_opts.allow_partial_domains = true;
    CHECK(amp::amp_dkl_allocate({ e0, e_partial }, pd_opts).ok, "P0-2: allow_partial_domains must allow override");
    printf("[PASS] test_domain_weights_and_nan_guard\n");
}

// Test 7: fp16_standard custom S4G64 ladder, format policy guard, slack fill, iterative refresh, and TSV/JSON/M5PLAN roundtrip.
static void test_ladders_policy_io_and_m5plan() {
    // Preset ladder checks
    const auto fp16 = amp::amp_dkl_preset_ladder(amp::AMP_DKL_LADDER_FP16_STANDARD, false, false, false);
    CHECK(fp16.size() == 5 && fp16[2].name == "s4g64" && fp16[2].custom, "fp16_standard ladder mismatch");
    const auto n2 = amp::amp_dkl_preset_ladder(amp::AMP_DKL_LADDER_NANO_2WAY, true, false, false);
    CHECK(n2.size() == 2 && n2[0].name == "mxfp4" && n2[1].name == "aif25_v3", "nano_2way expert ladder mismatch");
    const auto n3 = amp::amp_dkl_preset_ladder(amp::AMP_DKL_LADDER_NANO_3WAY, true, false, false);
    CHECK(n3.size() == 3 && n3[1].name == "aif35_v3", "nano_3way expert ladder mismatch");

    // Retired format guard on nemochonk
    amp::AmpDklOptions pol;
    pol.target_bytes = 50;
    pol.check_fmt_policy = true;
    pol.arch = "nemochonk";
    std::vector<amp::AmpDklEdge> ret = { mk_edge("blk.0.ffn_up.weight", "ai65nl", "ait4_u", 100, 50, 0.01) };
    CHECK(!amp::amp_dkl_allocate(ret, pol).ok, "retired ait4_u must be blocked on nemochonk without allow_exp_formats");

    // Custom S4G64 symbolic ladder
    amp::AmpDklOptions cust;
    cust.target_bytes = 120;
    cust.allow_custom_formats = true;
    std::vector<amp::AmpDklEdge> f16e = {
        mk_edge("blk.0.ffn_down.weight", "ai8h",     "ai65nl",   200, 160, 0.001),
        mk_edge("blk.0.ffn_down.weight", "ai65nl",   "s4g64",    160, 110, 0.003),
        mk_edge("blk.0.ffn_down.weight", "s4g64",    "aif35_v3", 110,  90, 0.006),
        mk_edge("blk.0.ffn_down.weight", "aif35_v3", "aif25_v3",  90,  65, 0.020),
    };
    const auto rf = amp::amp_dkl_allocate(f16e, cust);
    CHECK(rf.ok && rf.units[0].format == "s4g64" && rf.total_bytes == 110, "custom s4g64 allocation mismatch");

    // Slack fill check: degrade big first (saves 100 -> undershoots), then small fits or upgrade reverses!
    std::vector<amp::AmpDklEdge> sl = {
        mk_edge("a", "mxfp4", "aif25_v3", 100, 80, 0.001), // dB=20, ratio=5e-5
        mk_edge("b", "mxfp4", "aif25_v3", 100, 40, 0.006), // dB=60, ratio=1e-4
    };
    amp::AmpDklOptions o_sl;
    o_sl.target_bytes = 180; // start 200 -> drops a (180 exact), no slack
    const auto rs0 = amp::amp_dkl_allocate(sl, o_sl);
    CHECK(rs0.ok && rs0.total_bytes == 180, "slack base check failed");

    // Case where fill_slack actually recovers an earlier move:
    std::vector<amp::AmpDklEdge> sl2 = {
        mk_edge("a", "mxfp4", "aif25_v3", 100, 80, 0.001), // dB=20, r=5e-5 (taken 1st -> 280)
        mk_edge("b", "mxfp4", "aif25_v3", 100, 20, 0.008), // dB=80, r=1e-4 (taken 2nd -> 200 <= 220, slack=20!)
        mk_edge("c", "mxfp4", "aif25_v3", 100, 50, 0.020), // untouched
    };
    amp::AmpDklOptions o_sl2;
    o_sl2.target_bytes = 220;
    o_sl2.fill_slack = true;
    const auto rs2 = amp::amp_dkl_allocate(sl2, o_sl2);
    CHECK(rs2.ok && rs2.total_bytes == 220 && rs2.slack_upgrades_applied == 1, "fill_slack should revert unit a");
    CHECK(rs2.units[0].format == "mxfp4" && rs2.units[1].format == "aif25_v3", "fill_slack chose wrong units");

    // Iterative refresh: stop_at_bytes then resume from start_state
    amp::AmpDklOptions o_it;
    o_it.target_bytes = 160;
    o_it.stop_at_bytes = 220;
    const auto r_p1 = amp::amp_dkl_allocate(sl2, o_it);
    CHECK(r_p1.ok && r_p1.stopped_early && r_p1.total_bytes == 200, "stop_at_bytes check failed");

    // TSV read + JSON/TSV/M5PLAN 2 + plan-file round-trip on Nano exact expert byte sizes!
    const fs::path tmpd = fs::temp_directory_path() / "test_dkl_alloc_tmp";
    fs::create_directories(tmpd);
    const fs::path tsv_in = tmpd / "probes.tsv";
    {
        std::ofstream o(tsv_in);
        o << "# unit_id\tformat_cur\tformat_next\tbytes_cur\tbytes_next\tdelta_kl\tdomain\tlayer\texpert\tmatrix\trole\tpinned\n";
        const uint64_t mx = 3342336ULL, a25 = 2015232ULL;
        o << "exp:3:0\tMXFP4\tAIF25_V3\t" << mx << "\t" << a25 << "\t0.050\tcoding\t3\t0\tpair\texpert\t0\n";
        o << "exp:3:1\tMXFP4\tAIF25_V3\t" << mx << "\t" << a25 << "\t0.005\tcoding\t3\t1\tpair\texpert\t0\n";
        o << "exp:3:2\tMXFP4\tAIF25_V3\t" << mx << "\t" << a25 << "\t0.002\tcoding\t3\t2\tpair\texpert\t0\n";
        o << "exp:3:3\tMXFP4\tAIF25_V3\t" << mx << "\t" << a25 << "\t0.030\tcoding\t3\t3\tpair\texpert\t0\n";
        o << "blk.3.attn_k.weight\tAI65NL\tAIT4_U2_512\t23445504\t14266368\t0.001\tcoding\t3\t-\ttensor\tattn\t0\n";
    }
    std::vector<amp::AmpDklEdge> loaded;
    std::string err;
    CHECK(amp::amp_dkl_read_edges_tsv(tsv_in.string(), loaded, &err), "read TSV failed: %s", err.c_str());
    amp::AmpDklOptions o_nano;
    o_nano.target_bytes = 2 * 3342336ULL + 2 * 2015232ULL + 14266368ULL; // exactly 2 hot + 2 cold + attn_k at AIT4_U2_512
    o_nano.m5_latent = 768;
    o_nano.m5_ff = 4096;
    o_nano.m5_n_expert = 4;
    o_nano.ev_model = std::string(64, 'a');
    o_nano.ev_cal   = std::string(64, 'b');
    o_nano.baseline_fmt = {
        { "exp:3:0", "aif25_v3" },
        { "exp:3:1", "mxfp4" },
        { "exp:3:2", "aif25_v3" },
        { "exp:3:3", "mxfp4" },
        { "blk.3.attn_k.weight", "ai65nl" },
    };
    const auto rn = amp::amp_dkl_allocate(loaded, o_nano);
    CHECK(rn.ok && rn.total_bytes == o_nano.target_bytes, "nano TSV alloc failed: %s", rn.error_msg.c_str());
    CHECK(rn.baseline_diff.has_baseline && rn.baseline_diff.n_upgraded == 1 && rn.baseline_diff.n_downgraded == 2,
          "baseline diff mismatch: up=%llu down=%llu unch=%llu",
          (unsigned long long) rn.baseline_diff.n_upgraded,
          (unsigned long long) rn.baseline_diff.n_downgraded,
          (unsigned long long) rn.baseline_diff.n_unchanged);
    CHECK(amp::amp_dkl_write_json((tmpd / "plan.json").string(), rn, o_nano, &err), "write json failed: %s", err.c_str());
    CHECK(amp::amp_dkl_write_tsv((tmpd / "plan.tsv").string(), rn, &err), "write tsv failed: %s", err.c_str());
    uint64_t np = 0;
    const fs::path pf = tmpd / "nonexp.plan";
    CHECK(amp::amp_dkl_write_plan_file(pf.string(), rn, &np, &err, false, "nemochonk") && np == 1, "write plan-file failed: %s", err.c_str());
    // P0-3: verify emitted --plan-file lines satisfy llama-amp-quantize's accepted target types (no CR, valid token count & type).
    {
        std::ifstream pfs(pf, std::ios::binary);
        std::string line;
        size_t n_data = 0;
        while (std::getline(pfs, line)) {
            CHECK(line.find('\r') == std::string::npos, "plan-file must use LF line endings");
            if (line.empty() || line[0] == '#') continue;
            std::istringstream ls(line);
            std::string tn, ty, extra;
            CHECK((ls >> tn >> ty) && !(ls >> extra), "malformed plan-file line");
            CHECK(ty == "ait4_u2_512", "unexpected plan-file type '%s'", ty.c_str());
            ++n_data;
        }
        CHECK(n_data == 1, "expected 1 plan-file tensor line");
    }
    // P0-3: reject unsupported --plan-file target types (mxfp4, iq3_s, s4g64, retired ait4_u).
    for (const char * bad_t : { "mxfp4", "iq3_s", "s4g64", "ait4_u" }) {
        amp::AmpDklOptions bo;
        bo.target_bytes = 50;
        bo.allow_custom_formats = true;
        const auto br = amp::amp_dkl_allocate({ mk_edge("blk.0.ffn_up.weight", "ai65nl", bad_t, 100, 50, 0.01) }, bo);
        CHECK(br.ok, "alloc failed for bad-type plan-file test '%s'", bad_t);
        CHECK(!amp::amp_dkl_write_plan_file((tmpd / "bad.plan").string(), br, &np, &err, false, "nemochonk"),
              "write_plan_file must reject unsupported target type '%s'", bad_t);
    }
    const fs::path m5p = tmpd / "nano.m5plan";
    CHECK(amp::amp_dkl_write_m5plan(m5p.string(), rn, o_nano, &err), "write m5plan failed: %s", err.c_str());
    // P0-4: verify M5PLAN 2 file uses LF-only (zero '\r' bytes) so Windows-written plans pass binary reader checksum.
    {
        std::ifstream ms(m5p, std::ios::binary);
        const std::string raw((std::istreambuf_iterator<char>(ms)), std::istreambuf_iterator<char>());
        CHECK(raw.find('\r') == std::string::npos, "M5PLAN 2 must contain zero CR bytes");
    }
    amp::AmpM5Plan m5_back;
    int64_t lat = 0, ff = 0;
    CHECK(amp::amp_m5_read_plan(m5p.string(), m5_back, &lat, &ff, &err), "read back m5plan failed: %s", err.c_str());
    CHECK(m5_back.version == 2 && m5_back.body_checked && m5_back.n_hot_total == 2 && m5_back.n_cold_total == 2 &&
          lat == 768 && ff == 4096, "m5plan roundtrip mismatch");

    // 3-tier experts must be refused loudly by write_m5plan
    std::vector<amp::AmpDklEdge> e3 = {
        mk_edge("exp:3:0", "mxfp4", "aif35_v3", 3342336, 2801664, 0.100),
        mk_edge("exp:3:1", "mxfp4", "aif35_v3", 3342336, 2801664, 0.010),
        mk_edge("exp:3:1", "aif35_v3", "aif25_v3", 2801664, 2015232, 0.050),
        mk_edge("exp:3:2", "mxfp4", "aif35_v3", 3342336, 2801664, 0.001),
        mk_edge("exp:3:2", "aif35_v3", "aif25_v3", 2801664, 2015232, 0.002),
    };
    amp::AmpDklOptions o3;
    o3.target_bytes = 3342336 + 2801664 + 2015232; // forces 1 MXFP4 + 1 AIF35 + 1 AIF25
    o3.m5_n_expert = 3;
    const auto r3 = amp::amp_dkl_allocate(e3, o3);
    CHECK(r3.ok && r3.per_format_counts.size() == 3, "3-way allocation failed");
    CHECK(!amp::amp_dkl_write_m5plan((tmpd / "bad3.m5plan").string(), r3, o3, &err), "write_m5plan must refuse 3-tier plan");

    fs::remove_all(tmpd);
    printf("[PASS] test_ladders_policy_io_and_m5plan\n");
}

// Test 8: Mode-A per-layer calibration of Mode-B surrogate (Dense 2D + MoE, outliers, ties, fallbacks, low-rho warnings, JSON flag-off identity).
static void test_mode_a_surrogate_calibration() {
    auto find_layer = [](const amp::AmpDklSurrogateCal & c, int32_t l) -> const amp::AmpDklLayerCal * {
        for (const auto & lc : c.layers) {
            if (lc.layer_idx == l) return &lc;
        }
        return nullptr;
    };

    // 8a. Dense 2D ("blk.<L>.*") + MoE ("exp:<L>:<E>[:<mat>]") exact known alpha_L recovery with outlier rejection.
    std::vector<amp::AmpDklEdge> mode_b = {
        // Layer 0 (Dense 2D): true alpha = 0.25, 1 wild outlier in Mode-A (ratio = 50.0)
        mk_edge("blk.0.attn_q.weight",   "ai65nl", "aif35_v3", 1000, 700, 1.0),
        mk_edge("blk.0.attn_k.weight",   "ai65nl", "aif35_v3", 1000, 700, 2.0),
        mk_edge("blk.0.attn_v.weight",   "ai65nl", "aif35_v3", 1000, 700, 3.0),
        mk_edge("blk.0.ffn_down.weight", "ai65nl", "aif35_v3", 1000, 700, 4.0),
        mk_edge("blk.0.ffn_up.weight",   "ai65nl", "aif35_v3", 1000, 700, 5.0),
        // Layer 2 (MoE pair + per-matrix up/down slices): true alpha = 4.0, with an outlier
        mk_edge("exp:2:0",      "mxfp4", "aif25_v3", 3000, 2000, 0.01),
        mk_edge("exp:2:1:up",   "mxfp4", "aif25_v3", 1500, 1000, 0.02),
        mk_edge("exp:2:1:down", "mxfp4", "aif25_v3", 1500, 1000, 0.03),
        mk_edge("exp:2:2:pair", "mxfp4", "aif25_v3", 3000, 2000, 0.04),
        // Layer 5 (MoE): missing all Mode-A probes -> must fall back to global_median
        mk_edge("exp:5:0",      "mxfp4", "aif25_v3", 3000, 2000, 0.05),
        // Layer 7 (Dense 2D): only 2 valid probes (< default min 3) -> must fall back to global_median
        mk_edge("blk.7.attn_q.weight", "ai65nl", "aif35_v3", 1000, 700, 2.0),
        mk_edge("blk.7.attn_k.weight", "ai65nl", "aif35_v3", 1000, 700, 4.0),
        // Pinned edge must remain untouched
        mk_edge("token_embd.weight", "q8_0", "q8_0", 800, 800, 0.0, /*pinned=*/true),
    };
    std::vector<amp::AmpDklEdge> mode_a = {
        // Layer 0: ratios = [0.25, 0.25, 0.25, 0.25, 50.0] -> median = 0.25, rho = 1.0
        mk_edge("blk.0.attn_q.weight",   "ai65nl", "aif35_v3", 1000, 700, 0.25),
        mk_edge("blk.0.attn_k.weight",   "ai65nl", "aif35_v3", 1000, 700, 0.50),
        mk_edge("blk.0.attn_v.weight",   "ai65nl", "aif35_v3", 1000, 700, 0.75),
        mk_edge("blk.0.ffn_down.weight", "ai65nl", "aif35_v3", 1000, 700, 1.00),
        mk_edge("blk.0.ffn_up.weight",   "ai65nl", "aif35_v3", 1000, 700, 250.0),
        // Layer 2: ratios = [4.0, 4.0, 4.0, 1000.0] -> median = 4.0, rho = 1.0
        mk_edge("exp:2:0",      "mxfp4", "aif25_v3", 3000, 2000, 0.04),
        mk_edge("exp:2:1:up",   "mxfp4", "aif25_v3", 1500, 1000, 0.08),
        mk_edge("exp:2:1:down", "mxfp4", "aif25_v3", 1500, 1000, 0.12),
        mk_edge("exp:2:2:pair", "mxfp4", "aif25_v3", 3000, 2000, 40.0),
        // Layer 7: 2 probes, ratios = [1.0, 1.0]
        mk_edge("blk.7.attn_q.weight", "ai65nl", "aif35_v3", 1000, 700, 2.0),
        mk_edge("blk.7.attn_k.weight", "ai65nl", "aif35_v3", 1000, 700, 4.0),
        // Unmatched Mode-A probe (must be counted in n_mode_a_unmatched)
        mk_edge("blk.99.attn_q.weight", "ai65nl", "aif35_v3", 1000, 700, 0.5),
    };
    // Global valid ratios (11): [0.25, 0.25, 0.25, 0.25, 1.0, 1.0, 4.0, 4.0, 4.0, 50.0, 1000.0] -> median = 1.0
    std::vector<amp::AmpDklEdge> scaled;
    const auto cal = amp::amp_dkl_calibrate_surrogate_from_mode_a(mode_a, mode_b, scaled);
    CHECK(cal.ok, "surrogate cal failed: %s", cal.error_msg.c_str());
    CHECK(cal.has_global_alpha && near(cal.global_alpha, 1.0, 1e-12), "expected global_alpha=1.0, got %.12f", cal.global_alpha);
    CHECK(cal.n_matched_total == 11 && cal.n_valid_ratios_total == 11 && cal.n_skipped_degen_total == 0,
          "match counts mismatch: m=%llu v=%llu s=%llu",
          (unsigned long long) cal.n_matched_total,
          (unsigned long long) cal.n_valid_ratios_total,
          (unsigned long long) cal.n_skipped_degen_total);
    CHECK(cal.n_mode_a_unmatched == 1, "expected 1 unmatched Mode-A edge");
    CHECK(cal.n_fallback_layers == 2 && cal.n_low_rho_layers == 0,
          "expected 2 fallback and 0 low-rho layers, got fb=%llu lr=%llu",
          (unsigned long long) cal.n_fallback_layers, (unsigned long long) cal.n_low_rho_layers);

    const auto * l0 = find_layer(cal, 0);
    const auto * l2 = find_layer(cal, 2);
    const auto * l5 = find_layer(cal, 5);
    const auto * l7 = find_layer(cal, 7);
    CHECK(l0 && !l0->used_fallback && near(l0->alpha, 0.25) && l0->rho_valid && near(l0->spearman_rho, 1.0) && !l0->low_rho_warning,
          "layer 0 cal mismatch");
    CHECK(l2 && !l2->used_fallback && near(l2->alpha, 4.0) && l2->rho_valid && near(l2->spearman_rho, 1.0) && !l2->low_rho_warning,
          "layer 2 cal mismatch");
    CHECK(l5 && l5->used_fallback && l5->fallback_reason == "global_median" && near(l5->alpha, 1.0) && l5->n_matched == 0 && !l5->rho_valid,
          "layer 5 fallback mismatch");
    CHECK(l7 && l7->used_fallback && l7->fallback_reason == "global_median" && near(l7->alpha, 1.0) && l7->n_matched == 2 && l7->rho_valid && near(l7->spearman_rho, 1.0),
          "layer 7 fallback mismatch");
    CHECK(scaled.size() == mode_b.size(), "scaled edge count mismatch");
    CHECK(near(scaled[0].delta_kl_by_domain[""], 0.25), "scaled blk.0.attn_q mismatch");
    CHECK(near(scaled[5].delta_kl_by_domain[""], 0.04), "scaled exp:2:0 mismatch");
    CHECK(near(scaled[7].delta_kl_by_domain[""], 0.12), "scaled exp:2:1:down mismatch");
    CHECK(near(scaled[9].delta_kl_by_domain[""], 0.05), "scaled exp:5:0 (fallback 1.0) mismatch");
    CHECK(scaled[12].pinned && near(scaled[12].delta_kl_by_domain[""], 0.0), "pinned edge must remain untouched");

    // 8b. Exact tie-corrected Spearman rho_L and low-rho (< 0.85) warning firing.
    // x = [1, 2, 2, 4], y = [10, 20, 30, 40] -> exact rho = sqrt(0.9) = 0.9486832980505138 (NO warning).
    // x = [1, 2, 3, 4], y = [4, 2, 3, 1] -> rx=[1,2,3,4], ry=[4,2,3,1], rho = 1 - 6*18/60 = -0.8 (WARNING!).
    // x = [1, 2, 3, 4], y = [1, 3, 2, 4] -> rho = 0.80 < 0.85 (WARNING!).
    std::vector<amp::AmpDklEdge> tb = {
        mk_edge("blk.1.a.weight", "ai65nl", "aif35_v3", 100, 50, 1.0),
        mk_edge("blk.1.b.weight", "ai65nl", "aif35_v3", 100, 50, 2.0),
        mk_edge("blk.1.c.weight", "ai65nl", "aif35_v3", 100, 50, 2.0),
        mk_edge("blk.1.d.weight", "ai65nl", "aif35_v3", 100, 50, 4.0),
        mk_edge("blk.3.a.weight", "ai65nl", "aif35_v3", 100, 50, 1.0),
        mk_edge("blk.3.b.weight", "ai65nl", "aif35_v3", 100, 50, 2.0),
        mk_edge("blk.3.c.weight", "ai65nl", "aif35_v3", 100, 50, 3.0),
        mk_edge("blk.3.d.weight", "ai65nl", "aif35_v3", 100, 50, 4.0),
        mk_edge("blk.4.a.weight", "ai65nl", "aif35_v3", 100, 50, 1.0),
        mk_edge("blk.4.b.weight", "ai65nl", "aif35_v3", 100, 50, 2.0),
        mk_edge("blk.4.c.weight", "ai65nl", "aif35_v3", 100, 50, 3.0),
        mk_edge("blk.4.d.weight", "ai65nl", "aif35_v3", 100, 50, 4.0),
    };
    std::vector<amp::AmpDklEdge> ta = {
        mk_edge("blk.1.a.weight", "ai65nl", "aif35_v3", 100, 50, 10.0),
        mk_edge("blk.1.b.weight", "ai65nl", "aif35_v3", 100, 50, 20.0),
        mk_edge("blk.1.c.weight", "ai65nl", "aif35_v3", 100, 50, 30.0),
        mk_edge("blk.1.d.weight", "ai65nl", "aif35_v3", 100, 50, 40.0),
        mk_edge("blk.3.a.weight", "ai65nl", "aif35_v3", 100, 50, 4.0),
        mk_edge("blk.3.b.weight", "ai65nl", "aif35_v3", 100, 50, 2.0),
        mk_edge("blk.3.c.weight", "ai65nl", "aif35_v3", 100, 50, 3.0),
        mk_edge("blk.3.d.weight", "ai65nl", "aif35_v3", 100, 50, 1.0),
        mk_edge("blk.4.a.weight", "ai65nl", "aif35_v3", 100, 50, 1.0),
        mk_edge("blk.4.b.weight", "ai65nl", "aif35_v3", 100, 50, 3.0),
        mk_edge("blk.4.c.weight", "ai65nl", "aif35_v3", 100, 50, 2.0),
        mk_edge("blk.4.d.weight", "ai65nl", "aif35_v3", 100, 50, 4.0),
    };
    const auto ct = amp::amp_dkl_calibrate_surrogate_from_mode_a(ta, tb, scaled);
    CHECK(ct.ok && ct.n_low_rho_layers == 2, "expected 2 low-rho layers, got %llu", (unsigned long long) ct.n_low_rho_layers);
    const auto * l1 = find_layer(ct, 1);
    const auto * l3 = find_layer(ct, 3);
    const auto * l4 = find_layer(ct, 4);
    CHECK(l1 && l1->rho_valid && near(l1->spearman_rho, std::sqrt(0.9), 1e-12) && !l1->low_rho_warning,
          "tied Spearman rho mismatch: got %.12f", l1 ? l1->spearman_rho : -99.0);
    CHECK(l3 && l3->rho_valid && near(l3->spearman_rho, -0.8, 1e-12) && l3->low_rho_warning,
          "layer 3 negative rho warning mismatch");
    CHECK(l4 && l4->rho_valid && near(l4->spearman_rho, 0.8, 1e-12) && l4->low_rho_warning,
          "layer 4 boundary rho=0.80 < 0.85 warning mismatch");

    // 8c. Zero, negative, NaN/Inf, subnormal-overflow, and constant-rank degenerate layers -> zero NaN/Inf, clean unit_default=1.0 fallback.
    std::vector<amp::AmpDklEdge> db = {
        mk_edge("exp:0:0", "mxfp4", "aif25_v3", 100, 50, 0.0),
        mk_edge("exp:0:1", "mxfp4", "aif25_v3", 100, 50, -1.0),
        mk_edge("exp:0:2", "mxfp4", "aif25_v3", 100, 50, 1e-200),
        mk_edge("exp:0:3", "mxfp4", "aif25_v3", 100, 50, std::numeric_limits<double>::quiet_NaN()),
        // Layer 1: constant surrogate -> valid ratio median possible if valid, but rho undefined (degenerate_rank)
        mk_edge("exp:1:0", "mxfp4", "aif25_v3", 100, 50, 0.5),
        mk_edge("exp:1:1", "mxfp4", "aif25_v3", 100, 50, 0.5),
        mk_edge("exp:1:2", "mxfp4", "aif25_v3", 100, 50, 0.5),
    };
    std::vector<amp::AmpDklEdge> da = {
        mk_edge("exp:0:0", "mxfp4", "aif25_v3", 100, 50, 0.1),
        mk_edge("exp:0:1", "mxfp4", "aif25_v3", 100, 50, 0.2),
        mk_edge("exp:0:2", "mxfp4", "aif25_v3", 100, 50, 1e200),
        mk_edge("exp:0:3", "mxfp4", "aif25_v3", 100, 50, 0.3),
        mk_edge("exp:1:0", "mxfp4", "aif25_v3", 100, 50, 0.0),
        mk_edge("exp:1:1", "mxfp4", "aif25_v3", 100, 50, -0.1),
        mk_edge("exp:1:2", "mxfp4", "aif25_v3", 100, 50, 0.0),
    };
    const auto cd = amp::amp_dkl_calibrate_surrogate_from_mode_a(da, db, scaled);
    CHECK(cd.ok && !cd.has_global_alpha && near(cd.global_alpha, 1.0), "all-degenerate global fallback must be 1.0");
    CHECK(cd.n_fallback_layers == 2 && cd.n_valid_ratios_total == 0 && cd.n_skipped_degen_total == 7,
          "degenerate counts mismatch: fb=%llu v=%llu s=%llu",
          (unsigned long long) cd.n_fallback_layers,
          (unsigned long long) cd.n_valid_ratios_total,
          (unsigned long long) cd.n_skipped_degen_total);
    const auto * dl0 = find_layer(cd, 0);
    const auto * dl1 = find_layer(cd, 1);
    CHECK(dl0 && dl0->used_fallback && dl0->fallback_reason == "unit_default" && near(dl0->alpha, 1.0) &&
          dl0->rho_valid && near(dl0->spearman_rho, 0.5, 1e-12) && dl0->low_rho_warning, "degenerate layer 0 mismatch");
    CHECK(dl1 && dl1->used_fallback && dl1->fallback_reason == "unit_default" && near(dl1->alpha, 1.0) &&
          !dl1->rho_valid && dl1->degenerate_rank && !dl1->low_rho_warning, "constant-rank layer 1 mismatch");
    // NaN in Mode-B must stay NaN so amp_dkl_allocate still catches it loudly!
    CHECK(std::isnan(scaled[3].delta_kl_by_domain[""]), "NaN in Mode-B must remain untouched for allocator guard");

    // 8d. JSON flag-OFF bit-identity vs flag-ON diagnostics block (including null rho on degenerate layer).
    const fs::path tmpd = fs::temp_directory_path() / "test_dkl_alloc_cal_tmp";
    fs::create_directories(tmpd);
    amp::AmpDklOptions ao;
    ao.mode = amp::AMP_DKL_MODE_HESS_SURROGATE;
    ao.target_bytes = 900;
    const auto r_off = amp::amp_dkl_allocate(tb, ao);
    CHECK(r_off.ok, "alloc for JSON test failed: %s", r_off.error_msg.c_str());
    std::string err;
    const fs::path j_default = tmpd / "default.json";
    const fs::path j_null    = tmpd / "null.json";
    const fs::path j_cal     = tmpd / "cal.json";
    const fs::path j_degen   = tmpd / "degen.json";
    CHECK(amp::amp_dkl_write_json(j_default.string(), r_off, ao, &err), "write default json failed: %s", err.c_str());
    CHECK(amp::amp_dkl_write_json(j_null.string(), r_off, ao, &err, nullptr), "write null json failed: %s", err.c_str());
    CHECK(amp::amp_dkl_write_json(j_cal.string(), r_off, ao, &err, &ct), "write cal json failed: %s", err.c_str());
    CHECK(amp::amp_dkl_write_json(j_degen.string(), r_off, ao, &err, &cd), "write degen json failed: %s", err.c_str());
    auto read_all = [](const fs::path & p) {
        std::ifstream f(p, std::ios::binary);
        return std::string((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    };
    const std::string s_def   = read_all(j_default);
    const std::string s_null  = read_all(j_null);
    const std::string s_cal   = read_all(j_cal);
    const std::string s_degen = read_all(j_degen);
    CHECK(s_def == s_null, "flag-off JSON must be bit-identical");
    CHECK(s_def.find("surrogate_calibration") == std::string::npos, "flag-off JSON must not contain surrogate_calibration");
    CHECK(s_cal.find("\"surrogate_calibration\"") != std::string::npos &&
          s_cal.find("\"low_rho_warning\":true") != std::string::npos &&
          s_cal.find("\"fallback_reason\"") != std::string::npos &&
          s_cal.find("\"n_matched\"") != std::string::npos &&
          s_cal.find("\"alpha\"") != std::string::npos &&
          s_cal.find("\"rho\"") != std::string::npos,
          "cal JSON missing expected diagnostics keys");
    CHECK(s_degen.find("\"rho\":null,\"rho_valid\":false") != std::string::npos &&
          s_degen.find("\"degenerate_rank\":true") != std::string::npos &&
          s_degen.find("\"fallback_reason\":\"unit_default\"") != std::string::npos,
          "degen JSON missing null rho / unit_default fields");
    fs::remove_all(tmpd);

    // 8e. Cross-domain safety: "coding" must NOT match "rag", while "" may match a single-domain edge.
    amp::AmpDklEdge dm_b = mk_edge("blk.0.attn_q.weight", "ai65nl", "aif35_v3", 100, 50, 2.0);
    dm_b.delta_kl_by_domain = { { "coding", 2.0 } };
    amp::AmpDklEdge dm_a_wrong = mk_edge("blk.0.attn_q.weight", "ai65nl", "aif35_v3", 100, 50, 0.5);
    dm_a_wrong.delta_kl_by_domain = { { "rag", 0.5 } };
    const auto cm_no = amp::amp_dkl_calibrate_surrogate_from_mode_a({ dm_a_wrong }, { dm_b }, scaled);
    CHECK(cm_no.ok && cm_no.n_matched_total == 0 && cm_no.n_mode_a_unmatched == 1, "mismatched domains must not match");
    amp::AmpDklEdge dm_a_def = mk_edge("blk.0.attn_q.weight", "ai65nl", "aif35_v3", 100, 50, 0.5);
    amp::AmpDklCalOptions co1;
    co1.min_probes_per_layer = 1;
    const auto cm_yes = amp::amp_dkl_calibrate_surrogate_from_mode_a({ dm_a_def }, { dm_b }, scaled, co1);
    CHECK(cm_yes.ok && cm_yes.n_matched_total == 1 && near(scaled[0].delta_kl_by_domain["coding"], 0.5),
          "untagged default domain should match single-domain edge");

    // 8f. Fail-closed invalid inputs.
    CHECK(!amp::amp_dkl_calibrate_surrogate_from_mode_a({}, tb, scaled).ok, "empty Mode-A must fail closed");
    CHECK(!amp::amp_dkl_calibrate_surrogate_from_mode_a(ta, {}, scaled).ok, "empty Mode-B must fail closed");
    amp::AmpDklCalOptions bad_opt;
    bad_opt.min_probes_per_layer = 0;
    CHECK(!amp::amp_dkl_calibrate_surrogate_from_mode_a(ta, tb, scaled, bad_opt).ok, "min_probes_per_layer=0 must fail");
    bad_opt.min_probes_per_layer = 3;
    bad_opt.rho_warn_threshold = 1.5;
    CHECK(!amp::amp_dkl_calibrate_surrogate_from_mode_a(ta, tb, scaled, bad_opt).ok, "rho_warn_threshold>1 must fail");
    printf("[PASS] test_mode_a_surrogate_calibration\n");
}

static void test_vernier_tiers_and_floor_meter() {
    // 9a. In-tree M5 tier naming for all Vernier codecs + planned AIT1.5V fail-closed hook.
    const amp::AmpM5ExpertShape nano = { 768, 4096, 512 };
    amp::AmpM5Tier tier;
    std::string err;
    for (const char * nm : { "ait175v", "ait2v", "ait25v", "ait25v2", "ait3v", "ait3v2", "ait35v", "ait35v2" }) {
        CHECK(amp::amp_m5_find_tier(nm, tier, &err), "missing Vernier M5 tier '%s': %s", nm, err.c_str());
        CHECK(amp::amp_m5_validate_tier(tier, nano, &err), "Vernier tier '%s' should fit Nano 768/4096: %s", nm, err.c_str());
        CHECK(amp::amp_m5_tier_expert_bytes(tier, nano) > 0, "Vernier tier '%s' byte size must be > 0", nm);
    }
    const amp::AmpM5ExpertShape aligned512 = { 1024, 4096, 64 };
    for (const char * nm : { "ait4v", "ait5v" }) {
        CHECK(amp::amp_m5_find_tier(nm, tier, &err), "missing M5 tier '%s': %s", nm, err.c_str());
        CHECK(amp::amp_m5_validate_tier(tier, aligned512, &err), "tier '%s' should fit 1024/4096: %s", nm, err.c_str());
        CHECK(!amp::amp_m5_validate_tier(tier, nano, &err), "tier '%s' must reject K=768 (not mod 512)", nm);
    }
    CHECK(amp::amp_m5_tier_is_planned_only("ait15v") && amp::amp_m5_tier_is_planned_only("ait1.5v"),
          "ait15v / ait1.5v must be recognized as planned-only cold tier hook");
    CHECK(near(amp::amp_m5_planned_tier_nominal_bpw("ait15v"), 1.502), "ait15v nominal bpw mismatch");
    CHECK(!amp::amp_m5_find_tier("ait15v", tier, &err) && err.find("planned") != std::string::npos,
          "ait15v must fail closed with planned-only message");

    // 9b. DKL allocator normalization & lookup for Vernier types + symbolic ait15v hook.
    CHECK(amp::amp_dkl_norm_format("AIT1.75V") == "ait175v", "norm AIT1.75V");
    CHECK(amp::amp_dkl_norm_format("AIT1.5V") == "ait15v", "norm AIT1.5V");
    CHECK(amp::amp_dkl_norm_format("AIT2.5V2") == "ait25v2", "norm AIT2.5V2");
    CHECK(amp::amp_dkl_norm_format("AIT3.5V2") == "ait35v2", "norm AIT3.5V2");
    ggml_type gt = GGML_TYPE_COUNT;
    CHECK(amp::amp_dkl_lookup_ggml_type("ait175v", gt) && gt == GGML_TYPE_AIT175V, "lookup ait175v");
    CHECK(amp::amp_dkl_lookup_ggml_type("ait2v",   gt) && gt == GGML_TYPE_AIT2V,   "lookup ait2v");
    CHECK(amp::amp_dkl_lookup_ggml_type("ait25v",  gt) && gt == GGML_TYPE_AIT25V,  "lookup ait25v");
    CHECK(amp::amp_dkl_lookup_ggml_type("ait25v2", gt) && gt == GGML_TYPE_AIT25V2, "lookup ait25v2");
    CHECK(amp::amp_dkl_lookup_ggml_type("ait3v",   gt) && gt == GGML_TYPE_AIT3V,   "lookup ait3v");
    CHECK(amp::amp_dkl_lookup_ggml_type("ait3v2",  gt) && gt == GGML_TYPE_AIT3V2,  "lookup ait3v2");
    CHECK(amp::amp_dkl_lookup_ggml_type("ait35v",  gt) && gt == GGML_TYPE_AIT35V,  "lookup ait35v");
    CHECK(amp::amp_dkl_lookup_ggml_type("ait35v2", gt) && gt == GGML_TYPE_AIT35V2, "lookup ait35v2");
    CHECK(amp::amp_dkl_lookup_ggml_type("ait4v",   gt) && gt == GGML_TYPE_AIT4V_U2_512, "lookup ait4v");
    CHECK(amp::amp_dkl_lookup_ggml_type("ait5v",   gt) && gt == GGML_TYPE_AIT5V_U2_512, "lookup ait5v");
    amp::AmpDklOptions ao;
    ao.target_bytes = 150;
    ao.allow_custom_formats = true;
    const auto r15 = amp::amp_dkl_allocate({ mk_edge("exp:0", "ait175v", "ait15v", 200, 140, 0.25) }, ao);
    CHECK(r15.ok && r15.units[0].format == "ait15v", "custom ait15v symbolic ladder should allocate cleanly: %s", r15.error_msg.c_str());
    amp::AmpDklOptions ao_strict;
    ao_strict.target_bytes = 150;
    ao_strict.allow_custom_formats = false;
    ao_strict.check_fmt_policy = true;
    CHECK(!amp::amp_dkl_allocate({ mk_edge("exp:0", "ait175v", "ait15v", 200, 140, 0.25) }, ao_strict).ok,
          "symbolic ait15v must be rejected when allow_custom_formats=false");

    // 9c. Floor meter measured entries for all Vernier codecs + S4G64 + sketch twins.
    for (ggml_type t : { GGML_TYPE_AIT175V, GGML_TYPE_AIT2V, GGML_TYPE_AIT25V, GGML_TYPE_AIT25V2,
                         GGML_TYPE_AIT3V, GGML_TYPE_AIT3V2, GGML_TYPE_AIT35V, GGML_TYPE_AIT35V2,
                         GGML_TYPE_AIT4V_U2_512, GGML_TYPE_AIT5V_U2_512, GGML_TYPE_S4G64 }) {
        const amp::AmpFloorFmt f = amp::amp_floor_fmt(t);
        CHECK(f.measured, "floor meter missing measured entry for %s", ggml_type_name(t));
        CHECK(f.sqnr_db > 8.0 && f.sqnr_db < 35.0, "floor meter SQNR out of range for %s: %.2f", ggml_type_name(t), f.sqnr_db);
        const double pct = amp::amp_floor_pct(t);
        CHECK(pct > 25.0 && pct < 100.0, "floor meter %%floor out of range for %s: %.1f%%", ggml_type_name(t), pct);
    }
    const amp::AmpFloorFmt s4 = amp::amp_floor_fmt(GGML_TYPE_S4G64);
    CHECK(!s4.trellis && near(s4.bpw, 4.25, 1e-4) && near(s4.sqnr_db, 20.49, 1e-2),
          "S4G64 floor meter entry mismatch: bpw=%.4f db=%.2f", s4.bpw, s4.sqnr_db);
    CHECK(amp::amp_floor_fmt(GGML_TYPE_AIT2V).sqnr_db > amp::amp_floor_fmt(GGML_TYPE_AIT175V).sqnr_db, "AIT2V > AIT175V");
    CHECK(amp::amp_floor_fmt(GGML_TYPE_AIT25V2).sqnr_db > amp::amp_floor_fmt(GGML_TYPE_AIT2V).sqnr_db, "AIT25V2 > AIT2V");
    CHECK(amp::amp_floor_fmt(GGML_TYPE_AIT3V2).sqnr_db > amp::amp_floor_fmt(GGML_TYPE_AIT25V2).sqnr_db, "AIT3V2 > AIT25V2");
    CHECK(amp::amp_floor_fmt(GGML_TYPE_AIT35V2).sqnr_db > amp::amp_floor_fmt(GGML_TYPE_AIT3V2).sqnr_db, "AIT35V2 > AIT3V2");
    CHECK(amp::amp_floor_fmt(GGML_TYPE_AIT4V_U2_512).sqnr_db > amp::amp_floor_fmt(GGML_TYPE_AIT35V2).sqnr_db, "AIT4V > AIT35V2");
    CHECK(amp::amp_floor_fmt(GGML_TYPE_AIT5V_U2_512).sqnr_db > amp::amp_floor_fmt(GGML_TYPE_AIT4V_U2_512).sqnr_db, "AIT5V > AIT4V");
    CHECK(amp::amp_scalar_sketch_twin(GGML_TYPE_AIT175V, 4096) == GGML_TYPE_Q2_K, "AIT175V twin");
    CHECK(amp::amp_scalar_sketch_twin(GGML_TYPE_AIT2V,   4096) == GGML_TYPE_Q2_K, "AIT2V twin");
    CHECK(amp::amp_scalar_sketch_twin(GGML_TYPE_AIT25V2, 4096) == GGML_TYPE_Q3_K, "AIT25V2 twin");
    CHECK(amp::amp_scalar_sketch_twin(GGML_TYPE_AIT3V2,  4096) == GGML_TYPE_Q3_K, "AIT3V2 twin");
    CHECK(amp::amp_scalar_sketch_twin(GGML_TYPE_AIT35V2, 4096) == GGML_TYPE_Q4_K, "AIT35V2 twin");
    CHECK(amp::amp_scalar_sketch_twin(GGML_TYPE_S4G64,   4096) == GGML_TYPE_Q4_K, "S4G64 twin");
    printf("[PASS] test_vernier_tiers_and_floor_meter\n");
}

static void test_dkl_cost_invariance_and_guards() {
    // 1) x * 10, g * 0.1 scale invariance on BOTH weights and resulting amp_dkl_allocate plan.
    amp::AmpDklExpertRoleInput in_a;
    in_a.layer_idx    = 14;
    in_a.role         = "down";
    in_a.raw_trace    = 1.5e-8;
    in_a.hits         = { 100.0, 200.0, 300.0, 400.0 };
    in_a.tr_a         = { 0.5, 1.0, 1.5, 2.0 };
    in_a.tr_h         = { 5.0, 10.0, 15.0, 20.0 };
    in_a.frob_norm_sq = { 1200.0, 1200.0, 1200.0, 1200.0 };

    amp::AmpDklExpertRoleInput in_b = in_a;
    for (double & v : in_b.tr_h) v *= 100.0;  // x * 10 => Tr(H) * 100
    for (double & v : in_b.tr_a) v *= 0.01;   // g * 0.1 => Tr(A) * 0.01
    // raw_trace = mean(||g||^2 ||x||^2) is invariant: 0.01 * 100 == 1.0.

    const auto ca = amp::amp_dkl_compute_expert_role_costs(in_a);
    const auto cb = amp::amp_dkl_compute_expert_role_costs(in_b);
    CHECK(ca.ok && cb.ok, "P5 cost helper failed: %s / %s", ca.error_msg.c_str(), cb.error_msg.c_str());
    for (size_t e = 0; e < 4; ++e) {
        CHECK(near(ca.weights[e], cb.weights[e], 1e-18), "P5 scale invariance failed at e=%zu", e);
        CHECK(near(ca.s[e], cb.s[e], 1e-12), "P5 s[e] scale invariance failed at e=%zu", e);
    }

    auto build_edges = [](const amp::AmpDklExpertRoleCost & c14, const amp::AmpDklExpertRoleCost & c36) {
        std::vector<amp::AmpDklEdge> es;
        const double d_mid = 0.0184971, d_lo = 0.0702563;
        for (size_t e = 0; e < c14.weights.size(); ++e) {
            amp::AmpDklEdge e1 = mk_edge("exp:14:" + std::to_string(e) + ":down", "mxfp4", "ait3v", 1600, 1200, c14.weights[e] * d_mid);
            e1.layer_idx = 14;
            amp::AmpDklEdge e2 = mk_edge("exp:14:" + std::to_string(e) + ":down", "ait3v", "ait2v", 1200, 800, c14.weights[e] * (d_lo - d_mid));
            e2.layer_idx = 14;
            es.push_back(e1);
            es.push_back(e2);
        }
        for (size_t e = 0; e < c36.weights.size(); ++e) {
            amp::AmpDklEdge e1 = mk_edge("exp:36:" + std::to_string(e) + ":down", "mxfp4", "ait3v", 1600, 1200, c36.weights[e] * d_mid);
            e1.layer_idx = 36;
            amp::AmpDklEdge e2 = mk_edge("exp:36:" + std::to_string(e) + ":down", "ait3v", "ait2v", 1200, 800, c36.weights[e] * (d_lo - d_mid));
            e2.layer_idx = 36;
            es.push_back(e1);
            es.push_back(e2);
        }
        return es;
    };

    amp::AmpDklExpertRoleInput in36 = in_a;
    in36.layer_idx = 36;
    in36.raw_trace = 1.2e-8;
    const auto c36 = amp::amp_dkl_compute_expert_role_costs(in36);
    CHECK(c36.ok, "P5 c36 failed");

    amp::AmpDklOptions opts;
    opts.mode = amp::AMP_DKL_MODE_HESS_SURROGATE;
    opts.allow_custom_formats = true;
    opts.target_bytes = 9600;
    const auto ra = amp::amp_dkl_allocate(build_edges(ca, c36), opts);
    const auto rb = amp::amp_dkl_allocate(build_edges(cb, c36), opts);
    CHECK(ra.ok && rb.ok && ra.units.size() == rb.units.size(), "P5 alloc failed");
    for (size_t i = 0; i < ra.units.size(); ++i) {
        CHECK(ra.units[i].unit_id == rb.units[i].unit_id && ra.units[i].format == rb.units[i].format,
              "P5 plan changed under x*10, g*0.1 at %s", ra.units[i].unit_id.c_str());
    }

    // 2) ||W_e||_F^2 linearity: doubling ||W_e||_F^2 doubles cost strictly.
    amp::AmpDklExpertRoleInput in_w2 = in_a;
    in_w2.frob_norm_sq[2] *= 2.0;
    const auto cw2 = amp::amp_dkl_compute_expert_role_costs(in_w2);
    CHECK(cw2.ok && near(cw2.weights[2], 2.0 * ca.weights[2], 1e-18), "P5 ||W_e||_F^2 linearity failed");
    CHECK(near(cw2.weights[0], ca.weights[0], 1e-18), "P5 ||W_e||_F^2 must not affect other experts");

    // 3) Zero-hit 1% floor + missing Tr(H)/Tr(A) imputation.
    amp::AmpDklExpertRoleInput in_zh;
    in_zh.layer_idx = 12;
    in_zh.role      = "down";
    in_zh.raw_trace = 1.0e-8;
    in_zh.hits      = { 0.0, 100.0, 100.0, 200.0 }; // mean=100 => 1% floor = 1.0
    in_zh.tr_h      = { 0.0, 10.0, 10.0, 10.0 };
    in_zh.tr_a      = { 0.0, 1.0, 1.0, 1.0 };
    const auto czh = amp::amp_dkl_compute_expert_role_costs(in_zh);
    CHECK(czh.ok && czh.n_zero_hit_floored == 1 && czh.n_tr_h_imputed == 1 && czh.n_tr_a_imputed == 1,
          "P5 zero-hit floor / imputation counters mismatch");
    CHECK(czh.weights[0] > 0.0 && near(czh.weights[1] / czh.weights[0], 100.0, 1e-9),
          "P5 zero-hit floor ratio must be 100x (1%% of mean hits)");

    // 4) Missing `up` raw_trace falls back to 1.0 up/down ratio with warning.
    amp::AmpDklExpertRoleInput in_up_miss = in_a;
    in_up_miss.role        = "up";
    in_up_miss.raw_trace   = 0.0;
    in_up_miss.fallback_rt = 1.5e-8;
    const auto cup = amp::amp_dkl_compute_expert_role_costs(in_up_miss);
    CHECK(cup.ok && cup.used_up_rt_fallback && near(cup.effective_raw_trace, 1.5e-8, 1e-20) &&
          cup.warning.find("1.0 up/down ratio") != std::string::npos,
          "P5 missing up raw_trace fallback failed");

    // 4b) Missing BOTH raw_trace and fallback_rt must fail closed (never silently fall back to 1.0).
    amp::AmpDklExpertRoleInput in_both_miss = in_a;
    in_both_miss.role        = "up";
    in_both_miss.raw_trace   = 0.0;
    in_both_miss.fallback_rt = 0.0;
    CHECK(!amp::amp_dkl_compute_expert_role_costs(in_both_miss).ok,
          "P5 missing both raw_trace and fallback_rt must fail closed");

    // 5) Non-circular layer-band guard catches inverted L12-20 < L32-37 plan, passes non-inverted, respects override.
    const std::unordered_map<std::string, double> bpw_map = { { "mxfp4", 4.25 }, { "ait3v", 3.00 }, { "ait2v", 2.00 } };
    CHECK(amp::amp_dkl_check_layer_band_guard(ra, bpw_map).passed, "P5 non-inverted plan (L14>L36) must pass guard");
    amp::AmpDklResult inv_res = ra;
    for (auto & u : inv_res.units) {
        u.format = (u.layer_idx == 14) ? "ait2v" : "mxfp4";
    }
    const auto g_inv = amp::amp_dkl_check_layer_band_guard(inv_res, bpw_map);
    CHECK(g_inv.ok && g_inv.inverted && !g_inv.passed, "P5 inverted plan (L14=2.0 < L36=4.25) must fail guard");
    const auto g_ov = amp::amp_dkl_check_layer_band_guard(inv_res, bpw_map, 12, 20, 32, 37, "measured override");
    CHECK(g_ov.ok && g_ov.inverted && g_ov.passed, "P5 override_reason must bypass guard while flagging inverted=true");

    // 6) Teacher-relative distortion helper: MXFP4 vs native MXFP4 teacher is exact 0.0.
    CHECK(amp::amp_floor_rel_mse_vs_parent(GGML_TYPE_MXFP4, GGML_TYPE_MXFP4) == 0.0, "MXFP4 vs MXFP4 must be 0.0");
    CHECK(amp::amp_floor_rel_mse_vs_parent(GGML_TYPE_AIT3V, GGML_TYPE_MXFP4) > 0.01, "AIT3V vs MXFP4 must be > 0");
    printf("[PASS] test_dkl_cost_invariance_and_guards\n");
}

// Test 11: Qwen4 per-expert joint (up/gate, down) mixed-precision allocation, anti-starvation floor, and <=8 bucket packing.
static void test_qwen4_joint_per_expert_and_floors() {
    // 1) Ladder preset & VRAM-tier defaults
    amp::AmpDklLadderPreset lp = amp::AMP_DKL_LADDER_CUSTOM;
    CHECK(amp::amp_dkl_parse_ladder("qwen4_vernier", lp) && lp == amp::AMP_DKL_LADDER_QWEN4_VERNIER, "parse qwen4_vernier");
    const auto ql_exp = amp::amp_dkl_preset_ladder(lp, /*is_expert=*/true);
    CHECK(ql_exp.size() == 7 && ql_exp.front().name == "ai65nl" && ql_exp.back().name == "ait2v", "qwen4_vernier expert ladder");
    CHECK(amp::amp_dkl_default_min_expert_format_for_vram_gib(0).empty(), "vram=0 has no default floor");
    CHECK(amp::amp_dkl_default_min_expert_format_for_vram_gib(10) == "ait2v", "10GB default floor ait2v");
    CHECK(amp::amp_dkl_default_min_expert_format_for_vram_gib(12) == "ait25v2", "12GB default floor ait25v2");
    CHECK(amp::amp_dkl_default_min_expert_format_for_vram_gib(16) == "ait3v2", "16GB default floor ait3v2");
    CHECK(amp::amp_dkl_default_min_expert_format_for_vram_gib(24) == "ait35v2", "24GB default floor ait35v2");

    // 2) Build realistic 2-layer x 16-expert Qwen4-like per-expert sensitivity table with strong
    //    within-layer expert variance (100x span across experts) and higher down_proj sensitivity (2.5x).
    const std::vector<std::pair<std::string, uint64_t>> rung = {
        { "ait5v_u2_512", 503 },
        { "ait4v_u2_512", 403 },
        { "ait35v2",      350 },
        { "ait3v2",       300 },
        { "ait25v2",      250 },
        { "ait2v",        200 },
    };
    const std::vector<double> dist_step = { 0.004, 0.008, 0.014, 0.028, 0.060 };

    auto build_q4_edges = [&](bool split_gate_up) {
        std::vector<amp::AmpDklEdge> edges;
        for (int32_t l = 0; l < 2; ++l) {
            const double layer_mult = (l == 0) ? 0.85 : 1.15;
            for (int32_t e = 0; e < 16; ++e) {
                // Strong within-layer sensitivity spread: expert 0..2 are super-experts (~50x-100x), 12..15 are cold (~1x).
                const double exp_sens = (e < 2) ? 80.0 : (e < 5) ? 20.0 : (e < 10) ? 5.0 : 1.0;
                const double base = layer_mult * exp_sens * 1e-4;
                for (size_t k = 0; k + 1 < rung.size(); ++k) {
                    const double d_gu = base * dist_step[k];
                    const double d_dn = base * 2.8 * dist_step[k]; // down_proj injects into residual -> higher sensitivity
                    if (split_gate_up) {
                        edges.push_back(mk_edge("exp:" + std::to_string(l) + ":" + std::to_string(e) + ":gate",
                                rung[k].first, rung[k + 1].first, rung[k].second, rung[k + 1].second, d_gu * 0.55, false, l, "expert"));
                        edges.push_back(mk_edge("exp:" + std::to_string(l) + ":" + std::to_string(e) + ":up",
                                rung[k].first, rung[k + 1].first, rung[k].second, rung[k + 1].second, d_gu * 0.45, false, l, "expert"));
                    } else {
                        edges.push_back(mk_edge("exp:" + std::to_string(l) + ":" + std::to_string(e) + ":gate_up",
                                rung[k].first, rung[k + 1].first, 2 * rung[k].second, 2 * rung[k + 1].second, d_gu, false, l, "expert"));
                    }
                    edges.push_back(mk_edge("exp:" + std::to_string(l) + ":" + std::to_string(e) + ":down",
                            rung[k].first, rung[k + 1].first, rung[k].second, rung[k + 1].second, d_dn, false, l, "expert"));
                }
            }
        }
        return edges;
    };

    // 2a) Separate gate/up/down edges on 16GB tier (floor >= AIT3V2): verify gate==up, down>=gate, down>gate for some experts,
    //     within-layer variance > 0, strict >= AIT3V2 floor, and valid <=8 bucket packing!
    {
        const auto edges = build_q4_edges(/*split_gate_up=*/true);
        amp::AmpDklOptions opts;
        opts.joint_expert_up_down = true;
        opts.min_down_delta_bpw   = 0.0;
        opts.max_down_delta_bpw   = 1.0;
        opts.vram_tier_gib        = 16; // hard floor >= ait3v2 (3.0 bpw)
        opts.ladder_name          = "qwen4_vernier";
        // Mid-tier budget (~3.55 bpw average across 32 experts * 3 matrices * ~355 B = ~34000 B)
        opts.target_bytes         = 34500;
        const auto res = amp::amp_dkl_allocate(edges, opts);
        CHECK(res.ok, "16GB joint gate/up/down alloc failed: %s", res.error_msg.c_str());
        CHECK(res.total_bytes <= opts.target_bytes, "16GB exceeded budget");
        CHECK(res.units.size() == 2 * 16 * 3, "expected 96 unpacked units, got %zu", res.units.size());

        std::map<std::pair<int32_t, int32_t>, std::map<std::string, std::string>> by_exp;
        uint64_t sum_bytes = 0;
        for (const auto & u : res.units) {
            sum_bytes += u.bytes;
            by_exp[{ u.layer_idx, u.expert_idx }][u.matrix_kind] = u.format;
            double bpw = 0.0;
            CHECK(amp::amp_dkl_format_nominal_bpw(u.format, bpw) && bpw + 1e-6 >= 3.0,
                  "16GB floor violation: %s got %s (%.2f bpw < 3.0)", u.unit_id.c_str(), u.format.c_str(), bpw);
        }
        CHECK(sum_bytes == res.total_bytes, "unpacked bytes sum mismatch");

        int n_down_higher = 0;
        std::set<std::pair<std::string, std::string>> layer0_pairs;
        for (const auto & kv : by_exp) {
            const auto & fm = kv.second;
            CHECK(fm.at("gate") == fm.at("up"), "gate != up on exp:%d:%d (%s vs %s)",
                  kv.first.first, kv.first.second, fm.at("gate").c_str(), fm.at("up").c_str());
            double b_gu = 0.0, b_dn = 0.0;
            amp::amp_dkl_format_nominal_bpw(fm.at("gate"), b_gu);
            amp::amp_dkl_format_nominal_bpw(fm.at("down"), b_dn);
            CHECK(b_dn + 1e-6 >= b_gu, "down < gate on exp:%d:%d", kv.first.first, kv.first.second);
            CHECK(b_dn - b_gu <= 1.0 + 1e-6, "down - gate > 1.0 on exp:%d:%d", kv.first.first, kv.first.second);
            if (b_dn > b_gu + 0.25) ++n_down_higher;
            if (kv.first.first == 0) layer0_pairs.insert({ fm.at("gate"), fm.at("down") });
        }
        CHECK(n_down_higher > 0, "expected down_proj to allocate +0.5..+1.0 bpw higher on sensitive experts");
        CHECK(layer0_pairs.size() >= 2, "expected non-zero within-layer per-expert bit-rate variance in layer 0");

        // Pack into <= 8 buckets and also test merging down to <= 3 buckets cleanly!
        std::vector<amp::AmpDklLayerBucketPlan> bplans;
        std::string berr;
        CHECK(amp::amp_dkl_pack_moe_buckets(res, 8, bplans, &berr), "pack_moe_buckets(8) failed: %s", berr.c_str());
        CHECK(bplans.size() == 2, "expected 2 layer bucket plans");
        for (const auto & lp : bplans) {
            CHECK(lp.n_expert == 16 && lp.n_buckets >= 2 && lp.n_buckets <= 8, "bad bucket count %d", lp.n_buckets);
            CHECK(lp.perm.size() == 16, "perm size must be 16");
        }
        std::vector<amp::AmpDklLayerBucketPlan> bplans3;
        amp::AmpDklPackOptions popts3;
        popts3.enforce_budget   = true;
        popts3.target_bytes_cap = opts.target_bytes;
        CHECK(amp::amp_dkl_pack_moe_buckets(res, 3, bplans3, &berr, &popts3), "pack_moe_buckets(3) failed: %s", berr.c_str());
        uint64_t packed_total_bytes = 0;
        for (const auto & lp : bplans3) {
            CHECK(lp.n_buckets <= 3, "pack_moe_buckets(3) exceeded 3 buckets: %d", lp.n_buckets);
            CHECK(lp.bytes_after == (uint64_t) ((int64_t) lp.bytes_before + lp.delta_bytes), "pack byte accounting mismatch");
            packed_total_bytes += lp.bytes_after;
            for (const auto & bg : lp.buckets) {
                double b_gu = 0.0, b_dn = 0.0;
                amp::amp_dkl_format_nominal_bpw(bg.format_gate_up, b_gu);
                amp::amp_dkl_format_nominal_bpw(bg.format_down, b_dn);
                CHECK(b_gu >= 3.0 - 1e-6 && b_dn >= b_gu - 1e-6, "merged bucket violated floor or down>=gate");
            }
        }
        CHECK(packed_total_bytes <= opts.target_bytes,
              "pack_moe_buckets(3) exceeded target_bytes (%llu > %llu)",
              (unsigned long long) packed_total_bytes, (unsigned long long) opts.target_bytes);
    }

    // 2b) Tied gate_up + down edges on 24GB tier (floor >= AIT35V2) & 10GB tier (floor >= AIT2V / explicit AIT25V2 override)
    {
        const auto edges = build_q4_edges(/*split_gate_up=*/false);
        amp::AmpDklOptions o24;
        o24.joint_expert_up_down = true;
        o24.vram_tier_gib        = 24; // floor >= ait35v2 (3.5 bpw)
        o24.target_bytes         = 38000;
        const auto r24 = amp::amp_dkl_allocate(edges, o24);
        CHECK(r24.ok, "24GB joint alloc failed: %s", r24.error_msg.c_str());
        for (const auto & u : r24.units) {
            double bpw = 0.0;
            CHECK(amp::amp_dkl_format_nominal_bpw(u.format, bpw) && bpw + 1e-6 >= 3.5,
                  "24GB floor violation: %s got %s", u.unit_id.c_str(), u.format.c_str());
        }

        // Infeasible target below 24GB floor must fail closed (32 * 3 * 350 = 33600 B minimum)!
        amp::AmpDklOptions o24_bad = o24;
        o24_bad.target_bytes = 30000;
        CHECK(!amp::amp_dkl_allocate(edges, o24_bad).ok, "infeasible target below 24GB floor must fail closed");

        // 10GB tier with explicit --min-expert-format ait25v2 override (tighter than default ait2v):
        amp::AmpDklOptions o10;
        o10.joint_expert_up_down = true;
        o10.vram_tier_gib        = 10;
        o10.min_expert_format    = "ait25v2";
        o10.target_bytes         = 26500; // floor = 32 * 3 * 250 = 24000 B
        const auto r10 = amp::amp_dkl_allocate(edges, o10);
        CHECK(r10.ok, "10GB ait25v2 override alloc failed: %s", r10.error_msg.c_str());
        for (const auto & u : r10.units) {
            double bpw = 0.0;
            CHECK(amp::amp_dkl_format_nominal_bpw(u.format, bpw) && bpw + 1e-6 >= 2.5,
                  "10GB ait25v2 override floor violation: %s got %s", u.unit_id.c_str(), u.format.c_str());
        }
    }

    // 2c) Fail-closed checks: pinned self-edge below VRAM floor, pinned packing overflow,
    //     illegal joint start_state, missing down unit, unknown min_expert_format
    {
        // Pinned self-edge expert at ait2v MUST fail closed under 24GB floor (ait35v2)!
        std::vector<amp::AmpDklEdge> pin_low = {
            mk_edge("exp:0:0:gate_up", "ait2v", "ait2v", 400, 400, 0.0, /*pinned=*/true, 0, "expert"),
            mk_edge("exp:0:0:down",    "ait2v", "ait2v", 200, 200, 0.0, /*pinned=*/true, 0, "expert"),
        };
        amp::AmpDklOptions o_pin24;
        o_pin24.joint_expert_up_down = true;
        o_pin24.vram_tier_gib        = 24;
        o_pin24.target_bytes         = 1000;
        CHECK(!amp::amp_dkl_allocate(pin_low, o_pin24).ok, "pinned self-edge below VRAM floor must fail closed");

        // Packing > max_buckets distinct pinned groups must fail closed (never move pinned experts!)
        std::vector<amp::AmpDklEdge> pin3 = {
            mk_edge("exp:0:0:gate_up", "ait5v_u2_512", "ait5v_u2_512", 1006, 1006, 0.0, true, 0, "expert"),
            mk_edge("exp:0:0:down",    "ait5v_u2_512", "ait5v_u2_512",  503,  503, 0.0, true, 0, "expert"),
            mk_edge("exp:0:1:gate_up", "ait4v_u2_512", "ait4v_u2_512",  806,  806, 0.0, true, 0, "expert"),
            mk_edge("exp:0:1:down",    "ait4v_u2_512", "ait4v_u2_512",  403,  403, 0.0, true, 0, "expert"),
            mk_edge("exp:0:2:gate_up", "ait35v2",      "ait35v2",       700,  700, 0.0, true, 0, "expert"),
            mk_edge("exp:0:2:down",    "ait35v2",      "ait35v2",       350,  350, 0.0, true, 0, "expert"),
        };
        amp::AmpDklOptions o_pin3;
        o_pin3.joint_expert_up_down = true;
        o_pin3.target_bytes         = 5000;
        const auto r_pin3 = amp::amp_dkl_allocate(pin3, o_pin3);
        CHECK(r_pin3.ok, "3 pinned experts should allocate cleanly");
        std::vector<amp::AmpDklLayerBucketPlan> bp_fail;
        std::string perr;
        CHECK(!amp::amp_dkl_pack_moe_buckets(r_pin3, 2, bp_fail, &perr), "packing 3 pinned tiers into 2 buckets must fail closed");

        // 2d) Force >8 distinct (gate_up, down) pairs in a single layer -> pack to <=8, apply back to result,
        //     write JSON + TSV, and read back both files to verify <=8 pairs, moe_buckets/perm, and exact totals!
        {
            const std::vector<std::pair<std::string, std::string>> pairs10 = {
                { "ait5v_u2_512", "ait5v_u2_512" },
                { "ait4v_u2_512", "ait5v_u2_512" },
                { "ait4v_u2_512", "ait4v_u2_512" },
                { "ait35v2",      "ait4v_u2_512" },
                { "ait35v2",      "ait35v2"      },
                { "ait3v2",       "ait4v_u2_512" },
                { "ait3v2",       "ait35v2"      },
                { "ait3v2",       "ait3v2"       },
                { "ait25v2",      "ait3v2"       },
                { "ait2v",        "ait25v2"      },
            };
            const std::map<std::string, uint64_t> bmap = {
                { "ait5v_u2_512", 503 }, { "ait4v_u2_512", 403 }, { "ait35v2", 350 },
                { "ait3v2", 300 },       { "ait25v2", 250 },      { "ait2v", 200 },
            };
            amp::AmpDklResult raw10;
            raw10.ok = true;
            raw10.ladder_name = "qwen4_vernier";
            raw10.stop_reason = "target_met";
            uint64_t sum10 = 0;
            for (int e = 0; e < 10; ++e) {
                const auto & pr = pairs10[(size_t) e];
                amp::AmpDklUnitPlan ugu, udn;
                ugu.unit_id = "exp:0:" + std::to_string(e) + ":gate_up";
                ugu.format = ugu.start_format = pr.first;
                ugu.bytes = ugu.start_bytes = 2 * bmap.at(pr.first);
                ugu.layer_idx = 0; ugu.expert_idx = e; ugu.matrix_kind = "gate_up"; ugu.role = "expert";
                udn.unit_id = "exp:0:" + std::to_string(e) + ":down";
                udn.format = udn.start_format = pr.second;
                udn.bytes = udn.start_bytes = bmap.at(pr.second);
                udn.layer_idx = 0; udn.expert_idx = e; udn.matrix_kind = "down"; udn.role = "expert";
                sum10 += ugu.bytes + udn.bytes;
                raw10.units.push_back(ugu);
                raw10.units.push_back(udn);
            }
            raw10.total_bytes = sum10;
            raw10.target_bytes = sum10; // zero slack: packing MUST NOT exceed sum10!
            raw10.met_target = true;

            std::vector<amp::AmpDklLayerBucketPlan> bp8;
            amp::AmpDklPackOptions po8;
            po8.enforce_budget   = true;
            po8.target_bytes_cap = sum10;
            std::string serr;
            CHECK(amp::amp_dkl_pack_moe_buckets(raw10, 8, bp8, &serr, &po8), "pack 10->8 failed: %s", serr.c_str());
            CHECK(bp8.size() == 1 && bp8[0].n_buckets == 8 && bp8[0].n_merged_groups == 2 && bp8[0].bytes_after <= sum10,
                  "expected 10->8 merge within budget (got buckets=%d merged=%llu bytes_after=%llu cap=%llu)",
                  bp8[0].n_buckets, (unsigned long long) bp8[0].n_merged_groups, (unsigned long long) bp8[0].bytes_after, (unsigned long long) sum10);
            CHECK(amp::amp_dkl_apply_moe_buckets(raw10, bp8, &serr), "apply_moe_buckets failed: %s", serr.c_str());
            CHECK(raw10.total_bytes == bp8[0].bytes_after && raw10.total_bytes <= sum10, "applied total_bytes mismatch");

            const fs::path tmp_dir = fs::temp_directory_path();
            const std::string jpath = (tmp_dir / "test_dkl_packed10.json").string();
            const std::string tpath = (tmp_dir / "test_dkl_packed10.tsv").string();
            amp::AmpDklOptions wopts;
            wopts.target_bytes = sum10;
            CHECK(amp::amp_dkl_write_json(jpath, raw10, wopts, &serr, nullptr, &bp8), "write packed json failed: %s", serr.c_str());
            CHECK(amp::amp_dkl_write_tsv(tpath, raw10, &serr), "write packed tsv failed: %s", serr.c_str());

            std::ifstream jf(jpath), tf(tpath);
            std::stringstream jss, tss;
            jss << jf.rdbuf(); tss << tf.rdbuf();
            const std::string jtxt = jss.str();
            const std::string ttxt = tss.str();
            CHECK(jtxt.find("\"moe_buckets\":") != std::string::npos &&
                  jtxt.find("\"n_buckets\":8") != std::string::npos &&
                  jtxt.find("\"perm\":[") != std::string::npos &&
                  jtxt.find("\"total_bytes\": " + std::to_string(raw10.total_bytes)) != std::string::npos,
                  "packed JSON missing moe_buckets / n_buckets=8 / perm / updated total_bytes");
            CHECK(ttxt.find("total_bytes " + std::to_string(raw10.total_bytes)) != std::string::npos,
                  "packed TSV missing updated total_bytes");
            // Verify TSV units have <= 8 distinct (gate_up, down) pairs
            std::map<int, std::pair<std::string, std::string>> tsv_exp;
            std::istringstream tl(ttxt);
            std::string line;
            while (std::getline(tl, line)) {
                if (line.empty() || line[0] == '#') continue;
                std::istringstream ls(line);
                std::string uid, lyr, role, fmt;
                ls >> uid >> lyr >> role >> fmt;
                const size_t p1 = uid.find(':'), p2 = uid.find(':', p1 + 1), p3 = uid.find(':', p2 + 1);
                const int e = std::stoi(uid.substr(p2 + 1, p3 - p2 - 1));
                const std::string mk = uid.substr(p3 + 1);
                if (mk == "gate_up") tsv_exp[e].first = fmt;
                else if (mk == "down") tsv_exp[e].second = fmt;
            }
            std::set<std::pair<std::string, std::string>> tsv_pairs;
            for (const auto & kv : tsv_exp) tsv_pairs.insert(kv.second);
            CHECK(tsv_exp.size() == 10 && tsv_pairs.size() == 8,
                  "packed TSV must hold 10 experts across exactly 8 distinct pairs (got %zu experts, %zu pairs)",
                  tsv_exp.size(), tsv_pairs.size());
            std::error_code ec;
            fs::remove(jpath, ec);
            fs::remove(tpath, ec);
        }

        // Illegal joint start_state (down < gate_up) must fail closed rather than silently moving!
        std::vector<amp::AmpDklEdge> st_edges = {
            mk_edge("exp:0:0:gate_up", "ait4v_u2_512", "ait3v2", 806, 600, 0.01, false, 0, "expert"),
            mk_edge("exp:0:0:down",    "ait4v_u2_512", "ait3v2", 403, 300, 0.02, false, 0, "expert"),
        };
        amp::AmpDklOptions o_bad_st;
        o_bad_st.joint_expert_up_down = true;
        o_bad_st.target_bytes = 2000;
        o_bad_st.start_state["exp:0:0:gate_up"] = "ait4v_u2_512";
        o_bad_st.start_state["exp:0:0:down"]    = "ait3v2";
        CHECK(!amp::amp_dkl_allocate(st_edges, o_bad_st).ok, "illegal joint start_state (down < gate_up) must fail closed");

        std::vector<amp::AmpDklEdge> bad_no_dn = {
            mk_edge("exp:0:0:gate_up", "ait4v_u2_512", "ait3v2", 806, 600, 0.01, false, 0, "expert"),
        };
        amp::AmpDklOptions o;
        o.joint_expert_up_down = true;
        o.target_bytes = 1000;
        CHECK(!amp::amp_dkl_allocate(bad_no_dn, o).ok, "missing down unit must fail closed");

        amp::AmpDklOptions o_badfmt = o;
        o_badfmt.min_expert_format = "not_a_real_format";
        CHECK(!amp::amp_dkl_allocate(bad_no_dn, o_badfmt).ok, "unknown min_expert_format must fail closed");
    }

    printf("[PASS] test_qwen4_joint_per_expert_and_floors\n");
}

int main() {
    test_toy_bruteforce_optimal();
    test_ratio_ordering_vs_raw_dkl();
    test_3way_and_convex_hull();
    test_pinned_and_infeasible();
    test_non_monotonic_guards();
    test_domain_weights_and_nan_guard();
    test_ladders_policy_io_and_m5plan();
    test_mode_a_surrogate_calibration();
    test_vernier_tiers_and_floor_meter();
    test_dkl_cost_invariance_and_guards();
    test_qwen4_joint_per_expert_and_floors();
    if (g_failures > 0) {
        fprintf(stderr, "TOTAL FAILURES: %d\n", g_failures);
        return 1;
    }
    printf("ALL test-dkl-alloc TESTS PASSED\n");
    return 0;
}
