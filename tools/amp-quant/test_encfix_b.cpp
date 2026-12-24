// CPU tests for the encoder guards: missing or degraded evidence is a hard error.
// * plan file v2 binding (model / calibration / counts / error table fingerprints + body checksum), tier order, recomputed bytes
// * allocator budget breakdown (routed experts vs other fixed vs allocatable floors) on infeasible and feasible budgets
// * llama-m5-plan: complete counts, complete probes, complete error table, budget file, uniform arm from the model
// * llama-m5-scan: model fingerprint, weighting provenance, explicit unweighted override
// * llama-amp-quantize: --m5-budget-only, plan binding, plan-file pinning, B2 pair guards, resolved split manifest
// Usage: test-encfix-b   (needs llama-m5-plan, llama-m5-scan and llama-amp-quantize next to the binary)

#include "amp_cal_format.h"
#include "amp_m5_alloc.h"
#include "amp_m5_tiers.h"
#include "amp_mckp_alloc.h"
#include "amp_portability.h"
#include "test_encfix_fixture.h"

#include "ggml.h"
#include "gguf.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace f = std::filesystem;

static int g_failures = 0;
#define CHECK(cond, msg) do { if (!(cond)) { fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, msg); ++g_failures; } } while (0)

static std::string read_all(const f::path & p) {
    std::ifstream ifs(p, std::ios::binary);
    return ifs ? std::string((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>()) : std::string();
}
static int run_shell(const std::string & cmd) {
#if defined(_WIN32)
    const std::string wrapped = "\"" + cmd + "\"";
    return std::system(wrapped.c_str());
#else
    return std::system(cmd.c_str());
#endif
}
static bool has(const std::string & hay, const char * needle) { return hay.find(needle) != std::string::npos; }

static f::path sibling(const std::string & self, const char * name) {
    f::path p = f::path(self).parent_path() / name;
#if defined(_WIN32)
    p += ".exe";
#endif
    return p;
}

// ---------------------------------------------------------------------------------------------
// unit: plan file v2
// ---------------------------------------------------------------------------------------------
static amp::AmpM5Plan make_plan(int64_t E, int n_layers) {
    amp::AmpM5Plan plan;
    plan.tier_hot = "mx4"; plan.tier_cold = "aif25";
    for (int l = 0; l < n_layers; ++l) {
        amp::AmpM5LayerPlan lp;
        lp.layer_idx = l; lp.n_expert = E;
        lp.is_hot.assign((size_t) E, 0);
        for (int64_t e = 0; e < E; ++e) lp.is_hot[(size_t) e] = (e % 4 == 0);
        std::string err;
        amp::amp_m5_build_perm(lp.is_hot, lp.perm, &lp.n_hot, &lp.n_cold, &err);
        plan.n_hot_total += lp.n_hot; plan.n_cold_total += lp.n_cold;
        plan.layers.push_back(std::move(lp));
    }
    return plan;
}

static void test_plan_v2(const f::path & work) {
    amp::AmpM5ExpertShape shape; shape.latent = 256; shape.ff = 512; shape.n_expert = 64;
    amp::AmpM5Tier hot, cold;
    amp::amp_m5_find_tier("mx4", hot, nullptr); amp::amp_m5_find_tier("aif25", cold, nullptr);
    const uint64_t bh = amp::amp_m5_tier_expert_bytes(hot, shape), bc = amp::amp_m5_tier_expert_bytes(cold, shape);

    amp::AmpM5Plan p = make_plan(64, 2);
    p.bytes = 0; for (const auto & lp : p.layers) p.bytes += (uint64_t) lp.n_hot * bh + (uint64_t) lp.n_cold * bc;
    p.budget = p.bytes + 1000;
    p.ev_model = std::string(64, 'a'); p.ev_cal = std::string(64, 'b'); p.ev_counts = std::string(64, 'c'); p.ev_err = std::string(64, 'd'); p.ev_policy = "hot_step=32 sens=measured";
    const f::path pf = work / "v2.m5plan";
    std::string err;
    CHECK(amp::amp_m5_write_plan(pf.string(), p, 256, 512, &err), "write v2 plan");
    amp::AmpM5Plan q; int64_t lat = 0, ff = 0;
    CHECK(amp::amp_m5_read_plan(pf.string(), q, &lat, &ff, &err), "read v2 plan");
    CHECK(q.version == 2 && q.body_checked, "v2 plan is version 2 and its body checksum verified");
    CHECK(q.ev_model == p.ev_model && q.ev_cal == p.ev_cal && q.ev_counts == p.ev_counts && q.ev_err == p.ev_err && q.ev_policy == p.ev_policy, "evidence fields round-trip");
    CHECK(amp::amp_m5_plan_verify_bytes(q, bh, bc, &err), "recomputed bytes match the recorded payload");

    // hand edit: swap the tier names (a stale or edited plan) -> checksum refuses it
    std::string txt = read_all(pf);
    std::string edited = txt;
    const size_t tpos = edited.find("tiers mx4 aif25");
    CHECK(tpos != std::string::npos, "plan has a tiers line");
    if (tpos != std::string::npos) edited.replace(tpos, 15, "tiers aif25 mx4");
    { std::ofstream o(work / "edited.m5plan", std::ios::binary); o << edited; }
    CHECK(!amp::amp_m5_read_plan((work / "edited.m5plan").string(), q, nullptr, nullptr, &err) && has(err, "checksum"), "a hand-edited v2 plan is refused (body checksum)");
    // flipped H/C
    edited = txt;
    const size_t hpos = edited.find("\nH");
    if (hpos != std::string::npos) edited[hpos + 1] = 'C';
    { std::ofstream o(work / "edited2.m5plan", std::ios::binary); o << edited; }
    CHECK(!amp::amp_m5_read_plan((work / "edited2.m5plan").string(), q, nullptr, nullptr, &err), "a flipped H/C character is refused");
    // truncated (no check line)
    { std::ofstream o(work / "trunc.m5plan", std::ios::binary); o << txt.substr(0, txt.find("check ")); }
    CHECK(!amp::amp_m5_read_plan((work / "trunc.m5plan").string(), q, nullptr, nullptr, &err) && has(err, "check"), "a v2 plan without its check line is refused");
    // old v1 still reads, unbound
    { std::ofstream o(work / "v1.m5plan"); o << "M5PLAN 1\ntiers mx4 aif25\nshape 256 512 64\nlayer 0 64 1\nH" << std::string(63, 'C') << "\n"; }
    CHECK(amp::amp_m5_read_plan((work / "v1.m5plan").string(), q, nullptr, nullptr, &err) && q.version == 1 && q.ev_model.empty(), "a v1 plan reads as unbound (version 1, no evidence)");

    // bytes / tier order
    amp::AmpM5Plan sw = p; sw.tier_hot = "aif25"; sw.tier_cold = "mx4";
    CHECK(!amp::amp_m5_plan_verify_bytes(sw, bc, bh, &err) && has(err, "swapped"), "hot smaller than cold = swapped tiers are refused");
    amp::AmpM5Plan wb = p; wb.bytes += 17;
    CHECK(!amp::amp_m5_plan_verify_bytes(wb, bh, bc, &err) && has(err, "add up to"), "recorded payload that does not match the layers is refused");
    amp::AmpM5Plan ub = p; ub.budget = p.bytes - 1;
    CHECK(!amp::amp_m5_plan_verify_bytes(ub, bh, bc, &err) && has(err, "below its own payload"), "budget below payload is refused");
}

// ---------------------------------------------------------------------------------------------
// unit: allocator breakdown
// ---------------------------------------------------------------------------------------------
static void test_alloc_breakdown() {
    std::vector<amp::AmpAllocTensorInfo> ts;
    auto add = [&](const char * name, int64_t K, int64_t M, int64_t E, uint32_t role, uint64_t ext) {
        amp::AmpAllocTensorInfo t;
        t.name = name; t.ne[0] = K; t.ne[1] = M; t.ne[2] = E; t.ne[3] = 1;
        t.src_type = GGML_TYPE_F32; t.src_nbytes = (uint64_t) K * M * E * 4;
        t.layer_idx = 0; t.role_flags = role; t.is_linear = true; t.observed = true; t.external_fixed_bytes = ext;
        ts.push_back(t);
    };
    add("blk.0.attn_q.weight", 512, 512, 1, amp::AMP_ROLE_ATTN, 0);
    add("blk.0.ffn_up_exps.weight", 512, 256, 8, amp::AMP_ROLE_MOE_EXPERT, 600000);
    amp::AmpAllocOptions o;
    o.target_total_bytes = 400000; // far below the pinned experts
    amp::AmpAllocResult r = amp::amp_allocate_mixed_precision(ts, nullptr, nullptr, o);
    CHECK(!r.ok && has(r.error_msg, "routed experts"), "infeasible budget names the routed-expert share of the fixed bytes");
    o.target_total_bytes = 600000 + 16u * 1048576u + 4u * 1048576u;
    r = amp::amp_allocate_mixed_precision(ts, nullptr, nullptr, o);
    CHECK(r.ok && r.external_fixed_bytes == 600000 && r.min_alloc_bytes > 0 && r.max_alloc_bytes >= r.min_alloc_bytes, "feasible budget reports expert bytes, floor bytes and top-rung bytes");
    o.target_total_bytes = 600000 + 16u * 1048576u + 100u; // header fits, floors of the attention tensor do not
    r = amp::amp_allocate_mixed_precision(ts, nullptr, nullptr, o);
    CHECK(!r.ok && has(r.error_msg, "allocatable tensors at their protection floors") && has(r.error_msg, "shortfall"), "floors that do not fit fail with the breakdown and the shortfall");
}

// ---------------------------------------------------------------------------------------------
// fixtures for the CLI tests
// ---------------------------------------------------------------------------------------------
static const int64_t LAT = 256, FF = 512, NE = 64, NL = 2;

static uint32_t g_rng = 4242u;
static uint32_t rnd() { g_rng = g_rng * 1664525u + 1013904223u; return g_rng >> 8; }

static void make_native(const f::path & out, int salt) { fx_make_native(out, salt, LAT, FF, NE, NL); }
// n_tokens_cal 4716 = the routed events per layer of the raw counts below, with --topk 1
static bool make_cal(const f::path & out, const f::path & model, const CalOpts & co) { return fx_make_cal(out, model, co, LAT, FF, NE, NL, 4716u); }

static void write_counts(const f::path & p, bool skip_layer1, bool dup) {
    std::ofstream o(p);
    for (int l = 0; l < NL; ++l) {
        if (skip_layer1 && l == 1) continue;
        for (int e = 0; e < NE; ++e) o << l << '\t' << e << '\t' << (1000 / (e + 1)) << '\n';
    }
    if (dup) o << "0\t3\t5\n";
}

static void test_cli(const std::string & self, const f::path & work) {
    const f::path planner = sibling(self, "llama-m5-plan"), scan = sibling(self, "llama-m5-scan"), quant = sibling(self, "llama-amp-quantize");
    CHECK(f::exists(planner) && f::exists(scan) && f::exists(quant), "test-encfix-b needs llama-m5-plan, llama-m5-scan and llama-amp-quantize next to the binary");
    if (!(f::exists(planner) && f::exists(scan) && f::exists(quant))) return;
    const std::string P = "\"" + planner.string() + "\"", S = "\"" + scan.string() + "\"", Q = "\"" + quant.string() + "\"";
    auto q = [](const f::path & p) { return "\"" + p.string() + "\""; };
    auto log = [&](const char * n) { return work / n; };
    auto redirect = [&](const f::path & l) { return " > " + q(l) + " 2>&1"; };

    const f::path model = work / "native.gguf", model2 = work / "native_other.gguf";
    make_native(model, 0); make_native(model2, 7);
    const f::path cal = work / "good.ampcal", cal_noprobe = work / "noprobe.ampcal", cal_partial = work / "partial.ampcal", cal_other = work / "other.ampcal", cal_nogroup = work / "nogroup.ampcal";
    CHECK(make_cal(cal, model, {}), "write the good calibration");
    CHECK(make_cal(cal_partial, model, { true, true, false }), "write a calibration lacking one down probe");
    CHECK(make_cal(cal_nogroup, model, { true, false, true }), "write a calibration lacking layer 1 Hessian groups");
    CHECK(make_cal(cal_other, model2, {}), "write a calibration of another model");
    CalOpts none; none.probes_all = false;
    CHECK(make_cal(cal_noprobe, model, none), "write a calibration without probes");

    // ---- scan: weighting provenance + identity ----
    const f::path scan_ok = work / "scan_proxy.tsv", scan_nv = work / "scan_nv4.tsv";
    CHECK(run_shell(S + " -m " + q(model) + " --mode proxy --tiers aif25 --cal " + q(cal) + " --out " + q(scan_ok) + " -t 2" + redirect(log("s1.log"))) == 0, "scan proxy with a complete calibration succeeds");
    const std::string st = read_all(scan_ok);
    CHECK(has(st, "# model_fingerprint ") && has(st, "\tup\t") && has(st, "\t1\n"), "scan TSV carries the model fingerprint header and weighted=1 rows");
    CHECK(run_shell(S + " -m " + q(model) + " --mode nvfp4 --out " + q(scan_nv) + " -t 2" + redirect(log("s2.log"))) == 0, "scan nvfp4 succeeds");
    CHECK(run_shell(S + " -m " + q(model) + " --mode proxy --tiers aif25 --cal " + q(cal_other) + " --out " + q(work / "s3.tsv") + " -t 2" + redirect(log("s3.log"))) != 0 &&
          has(read_all(log("s3.log")), "different model"), "scan refuses a calibration taken from another model");
    CHECK(run_shell(S + " -m " + q(model) + " --mode proxy --tiers aif25 --cal " + q(cal_nogroup) + " --out " + q(work / "s4.tsv") + " -t 2" + redirect(log("s4.log"))) != 0 &&
          has(read_all(log("s4.log")), "refusing to write an unweighted row"), "scan refuses to drop the Hessian weighting silently");
    CHECK(run_shell(S + " -m " + q(model) + " --mode proxy --tiers aif25 --cal " + q(cal_nogroup) + " --allow-unweighted-proxy --out " + q(work / "s5.tsv") + " -t 2" + redirect(log("s5.log"))) == 0 &&
          has(read_all(log("s5.log")), "WARNING") && has(read_all(work / "s5.tsv"), "\t0\n"), "scan --allow-unweighted-proxy is loud and marks weighted=0");
    CHECK(run_shell(S + " -m " + q(model) + " --mode proxy --tiers aif25 --layers 40-41 --out " + q(work / "s6.tsv") + " -t 2" + redirect(log("s6.log"))) != 0 &&
          has(read_all(log("s6.log")), "no routed expert matrices"), "scan that matches no matrix fails instead of succeeding empty");
    std::string err_all = read_all(scan_ok);

    // ---- plan: evidence ----
    const f::path counts_ok = work / "counts_ok.tsv", counts_miss = work / "counts_miss.tsv", counts_dup = work / "counts_dup.tsv";
    write_counts(counts_ok, false, false); write_counts(counts_miss, true, false); write_counts(counts_dup, false, true);
    const std::string common = P + " --topk 1 --cal " + q(cal) + " -m " + q(model) + " --hot mx4 --cold aif25 --expert-bits 4.25 --topk 1 --err-table " + q(scan_ok); // the routed-event total must be vouched for (tokens x top-k)
    const f::path plan = work / "ok.m5plan";
    CHECK(run_shell(common + " --out " + q(plan) + redirect(log("p1.log"))) == 0, "plan from complete evidence succeeds");
    amp::AmpM5Plan pl; std::string err;
    CHECK(amp::amp_m5_read_plan(plan.string(), pl, nullptr, nullptr, &err) && pl.version == 2 && pl.body_checked && !pl.ev_model.empty() && !pl.ev_cal.empty() && !pl.ev_err.empty(),
          "the plan is bound to model, calibration and error table");
    CHECK(run_shell(common + " --counts " + q(counts_ok) + " --tokens 4716 --out " + q(work / "p2.m5plan") + redirect(log("p2.log"))) == 0, "plan with a complete counts file succeeds");
    CHECK(run_shell(common + " --counts " + q(counts_miss) + " --tokens 4716 --out " + q(work / "p3.m5plan") + redirect(log("p3.log"))) != 0 && has(read_all(log("p3.log")), "does not cover"),
          "counts missing a MoE layer is refused (no mixing with calibration counts)");
    CHECK(run_shell(common + " --counts " + q(counts_dup) + " --tokens 4716 --out " + q(work / "p4.m5plan") + redirect(log("p4.log"))) != 0 && has(read_all(log("p4.log")), "more than one row"), "duplicate counts rows are refused, not summed");
    CHECK(run_shell(P + " --topk 1 --cal " + q(cal_partial) + " -m " + q(model) + " --hot mx4 --cold aif25 --expert-bits 4.25 --err-table " + q(scan_ok) + " --out " + q(work / "p5.m5plan") + redirect(log("p5.log"))) != 0 &&
          has(read_all(log("p5.log")), "lack a measured probe"), "a layer with a missing down probe is refused");
    CHECK(run_shell(P + " --topk 1 --cal " + q(cal_noprobe) + " -m " + q(model) + " --hot mx4 --cold aif25 --expert-bits 4.25 --err-table " + q(scan_ok) + " --out " + q(work / "p6.m5plan") + redirect(log("p6.log"))) != 0,
          "a calibration without any probe is refused (no silent flat sensitivity)");
    CHECK(run_shell(P + " --topk 1 --cal " + q(cal_noprobe) + " -m " + q(model) + " --no-sens --hot mx4 --cold aif25 --expert-bits 4.25 --err-table " + q(scan_ok) + " --out " + q(work / "p7.m5plan") + redirect(log("p7.log"))) == 0 &&
          has(read_all(log("p7.log")), "WARNING: --no-sens"), "--no-sens is the explicit, loud way to plan on flat sensitivity");
    CHECK(run_shell(P + " --topk 1 --cal " + q(cal_other) + " -m " + q(model) + " --hot mx4 --cold aif25 --expert-bits 4.25 --err-table " + q(scan_ok) + " --out " + q(work / "p8.m5plan") + redirect(log("p8.log"))) != 0 &&
          has(read_all(log("p8.log")), "wrong model"), "a calibration of another model is refused against --model");
    // error table: none / wrong model / missing rows
    CHECK(run_shell(P + " --topk 1 --cal " + q(cal) + " -m " + q(model) + " --hot mx4 --cold aif25 --expert-bits 4.25 --out " + q(work / "e1.m5plan") + redirect(log("e1.log"))) != 0 && has(read_all(log("e1.log")), "no --err-table"),
          "a non-native tier without an error table is refused (no power-law default)");
    CHECK(run_shell(P + " --topk 1 --cal " + q(cal) + " -m " + q(model) + " --hot mx4 --cold aif25 --expert-bits 4.25 --err-synthetic-fallback --out " + q(work / "e2.m5plan") + redirect(log("e2.log"))) == 0, "--err-synthetic-fallback is the explicit override");
    {   // drop every row of layer 1 expert 5 (up and down)
        std::ifstream in(scan_ok); std::ofstream o(work / "err_gap.tsv"); std::string line;
        while (std::getline(in, line)) { if (line.rfind("1\t5\t", 0) == 0) continue; o << line << "\n"; }
    }
    CHECK(run_shell(P + " --topk 1 --cal " + q(cal) + " -m " + q(model) + " --hot mx4 --cold aif25 --expert-bits 4.25 --err-table " + q(work / "err_gap.tsv") + " --out " + q(work / "e3.m5plan") + redirect(log("e3.log"))) != 0 &&
          has(read_all(log("e3.log")), "incomplete"), "an error table with a missing expert is refused");
    {   // duplicate an up row
        std::ifstream in(scan_ok); std::ofstream o(work / "err_dup.tsv"); std::string line, first;
        while (std::getline(in, line)) { o << line << "\n"; if (first.empty() && line.rfind("0\t0\taif25\t", 0) == 0) { first = line; o << line << "\n"; } }
    }
    CHECK(run_shell(P + " --topk 1 --cal " + q(cal) + " -m " + q(model) + " --hot mx4 --cold aif25 --expert-bits 4.25 --err-table " + q(work / "err_dup.tsv") + " --out " + q(work / "e4.m5plan") + redirect(log("e4.log"))) != 0,
          "an error table with a duplicated up row is refused");
    {   // table from another model
        std::string t = read_all(scan_ok); const size_t p0 = t.find("# model_fingerprint ");
        if (p0 != std::string::npos) t.replace(p0 + 20, 8, "deadbeef");
        std::ofstream o(work / "err_other.tsv", std::ios::binary); o << t;
    }
    CHECK(run_shell(P + " --topk 1 --cal " + q(cal) + " -m " + q(model) + " --hot mx4 --cold aif25 --expert-bits 4.25 --err-table " + q(work / "err_other.tsv") + " --out " + q(work / "e5.m5plan") + redirect(log("e5.log"))) != 0 &&
          has(read_all(log("e5.log")), "not bound"), "an error table made from another model is refused");
    {   // native mx4 rows in the table are ignored (error stays 0)
        std::ofstream o(work / "err_mx.tsv", std::ios::binary); o << read_all(scan_ok);
        for (int l = 0; l < NL; ++l) for (int e = 0; e < NE; ++e) { o << l << "\t" << e << "\tmx4\t0.9\tup\t-\t-\t-\t-\t-\t-\n"; o << l << "\t" << e << "\tmx4\t0.9\tdown\t-\t-\t-\t-\t-\t-\n"; }
    }
    CHECK(run_shell(P + " --topk 1 --cal " + q(cal) + " -m " + q(model) + " --hot mx4 --cold aif25 --expert-bits 4.25 --err-table " + q(work / "err_mx.tsv") + " --out " + q(work / "e6.m5plan") + redirect(log("e6.log"))) == 0,
          "rows for the native tier do not break the plan (they are ignored)");

    // ---- uniform arm: inventory from the model ----
    const f::path uni = work / "uniform.plan";
    CHECK(run_shell(P + " -m " + q(model) + " --hot mx4 --cold aif25 --uniform-plan-out " + q(uni) + " --uniform-tier aif25" + redirect(log("u1.log"))) == 0, "uniform control plan from the model succeeds without counts");
    CHECK(has(read_all(uni), "blk.0.ffn_up_exps.weight aif25_v3") && has(read_all(uni), "blk.1.ffn_down_exps.weight aif25_v3"), "uniform plan names every expert tensor of every layer");
    CHECK(run_shell(P + " --counts " + q(counts_miss) + " --uniform-plan-out " + q(work / "u2.plan") + " --uniform-tier aif25" + redirect(log("u2.log"))) != 0, "uniform plan needs the model, a counts file is not an inventory");

    // ---- quantizer: budget-only, binding, pinning ----
    const std::string qc = Q + " -m " + q(model) + " --cal " + q(cal) + " --agentic-protect --keep-structural-full --no-fold --quality fast --smoke-tokens 0 --cpu-only -t 2";
    const f::path bud = work / "budget.txt";
    CHECK(run_shell(qc + " --m5-budget-only --target-bytes 40000000 --m5-budget-out " + q(bud) + redirect(log("b1.log"))) == 0 && has(read_all(log("b1.log")), "EXPERT BYTES LEFT"),
          "budget-only prints the expert bytes left after the protected non-expert tensors");
    CHECK(has(read_all(bud), "expert_bytes_max ") && has(read_all(bud), "hot_total_max "), "budget file written");
    CHECK(run_shell(qc + " --m5-budget-only --target-bytes 20000" + redirect(log("b2.log"))) != 0 && has(read_all(log("b2.log")), "INFEASIBLE"), "an infeasible target fails with the numbers");

    // ---- --mtp-experts-native: the MTP block's native expert bytes are FIXED, the budget and the layer count cover the trunk only ----
    {
        const f::path mtp_model = work / "native_mtp.gguf", mtp_cal = work / "native_mtp.ampcal", bud_mtp = work / "budget_mtp.txt";
        fx_make_native(mtp_model, 0, LAT, FF, NE, NL, 1);
        CHECK(make_cal(mtp_cal, mtp_model, {}), "write the calibration of the MTP fixture (trunk layers only)");
        const std::string qm = Q + " -m " + q(mtp_model) + " --cal " + q(mtp_cal) + " --agentic-protect --keep-structural-full --no-fold --quality fast --draft-encode --smoke-tokens 0 --cpu-only -t 2 --m5-budget-only --target-bytes 60000000";
        const f::path bud_plain60 = work / "budget_plain60.txt";   // the plain (trunk-only) model at the SAME target
        CHECK(run_shell(qc + " --m5-budget-only --target-bytes 60000000 --m5-budget-out " + q(bud_plain60) + redirect(log("mt00.log"))) == 0, "plain budget at the MTP test target");
        CHECK(run_shell(qm + redirect(log("mt0.log"))) != 0 && has(read_all(log("mt0.log")), "NextN/MTP"), "an MTP block with routed experts is refused without --mtp-experts-native");
        CHECK(run_shell(qm + " --mtp-experts-native --m5-budget-out " + q(bud_mtp) + redirect(log("mt1.log"))) == 0 && has(read_all(log("mt1.log")), "EXPERT BYTES LEFT"), "budget-only with --mtp-experts-native succeeds");
        auto field = [&](const f::path & fp, const std::string & key) -> long long {
            std::istringstream is(read_all(fp)); std::string k; long long v;
            while (is >> k) { if (k == key && (is >> v)) return v; }
            return -1;
        };
        // same target, same trunk: the MTP block (2 tensors of NE x LAT x FF MXFP4 = 17 bytes per 32 weights) must cost exactly its native bytes
        const long long mtp_bytes = 2LL * (long long) (NE * LAT * FF / 32 * 17);
        const long long left_plain = field(bud_plain60, "expert_bytes_max"), left_mtp = field(bud_mtp, "expert_bytes_max");
        CHECK(left_plain > 0 && left_mtp > 0 && left_plain - left_mtp == mtp_bytes, "budget left drops by exactly the MTP block's native expert bytes");
        CHECK(field(bud_mtp, "moe_layers") == NL && field(bud_plain60, "moe_layers") == NL, "the MTP block is not counted as a planned MoE layer");
        // a COMPLETE M5 encode of the MTP-bearing file: the trunk-only plan has no entry for blk.NL; those experts must be copied verbatim (no split, no abort)
        {
            const f::path out_mtp = work / "mtp_full.gguf", mt_plan = work / "mt_one_cold.m5plan";
            {
                amp::AmpM5Plan mp;
                mp.tier_hot = "mx4"; mp.tier_cold = "aif25";
                amp::AmpM5ExpertShape sh; sh.latent = LAT; sh.ff = FF; sh.n_expert = NE;
                amp::AmpM5Tier th, tc;
                CHECK(amp::amp_m5_find_tier(mp.tier_hot, th, &err) && amp::amp_m5_find_tier(mp.tier_cold, tc, &err), "find mt2 tiers");
                for (int l = 0; l < NL; ++l) {
                    amp::AmpM5LayerPlan lp;
                    lp.layer_idx = l; lp.n_expert = NE;
                    lp.is_hot.assign((size_t) NE, 1);
                    lp.is_hot[0] = 0; // 1 cold expert per trunk layer keeps full M5 CPU encode coverage fast on CI
                    CHECK(amp::amp_m5_build_perm(lp.is_hot, lp.perm, &lp.n_hot, &lp.n_cold, &err), "build mt2 perm");
                    mp.n_hot_total += lp.n_hot; mp.n_cold_total += lp.n_cold;
                    mp.bytes += (uint64_t) lp.n_hot * amp::amp_m5_tier_expert_bytes(th, sh) + (uint64_t) lp.n_cold * amp::amp_m5_tier_expert_bytes(tc, sh);
                    mp.layers.push_back(std::move(lp));
                }
                mp.budget = mp.bytes;
                CHECK(amp::amp_m5_write_plan(mt_plan.string(), mp, LAT, FF, &err), "write mt2 plan");
            }
            const std::string enc = Q + " -m " + q(mtp_model) + " --no-cal --allow-unweighted --no-fold --quality fast --draft-encode --smoke-tokens 0 --bpw 4 --keep-structural-full --cpu-only -t 4 --m5-plan " + q(mt_plan) +
                                    " --allow-unbound-m5-plan --mtp-experts-native -o " + q(out_mtp);
            CHECK(run_shell(enc + redirect(log("mt2.log"))) == 0 && f::exists(out_mtp), "a full M5 encode of the MTP-bearing file succeeds with --mtp-experts-native");
            if (f::exists(out_mtp)) {
                // output tensor bytes by name (data section of a GGUF read with the library)
                auto tensor_bytes = [&](const f::path & fp, const std::string & name, bool & found) -> std::string {
                    found = false;
                    struct gguf_init_params ip = { true, nullptr };
                    struct gguf_context * g = gguf_init_from_file(fp.string().c_str(), ip);
                    if (!g) return std::string();
                    std::string out;
                    const int64_t id = gguf_find_tensor(g, name.c_str());
                    if (id >= 0) {
                        const size_t off = gguf_get_data_offset(g) + gguf_get_tensor_offset(g, id);
                        const size_t n = gguf_get_tensor_size(g, id);
                        std::ifstream is(fp, std::ios::binary); is.seekg((std::streamoff) off);
                        out.resize(n); is.read(&out[0], (std::streamsize) n);
                        found = (bool) is;
                    }
                    gguf_free(g);
                    return out;
                };
                const std::string blk = "blk." + std::to_string(NL) + ".";
                for (const char * suffix : { "ffn_up_exps.weight", "ffn_down_exps.weight" }) {
                    bool f_in = false, f_out = false;
                    const std::string a_in = tensor_bytes(mtp_model, blk + suffix, f_in), a_out = tensor_bytes(out_mtp, blk + suffix, f_out);
                    CHECK(f_in && f_out && !a_in.empty() && a_in == a_out, "the MTP experts are byte-identical to the source (kept native, never re-encoded)");
                }
                bool f_hot = false, f_perm = false, f_t = false;
                tensor_bytes(out_mtp, blk + "ffn_up_exps_hot.weight", f_hot); tensor_bytes(out_mtp, blk + "ffn_exps_perm.weight", f_perm);
                tensor_bytes(out_mtp, "blk.0.ffn_up_exps_hot.weight", f_t);
                CHECK(!f_hot && !f_perm && f_t, "the MTP block is not split, the trunk layers are");
            }
        }
        // one trunk inventory: the planner, the uniform control arm and the plan-file pinning all see the trunk only
        {
            const f::path uni_mtp = work / "uni_mtp.plan", p_mtp = work / "p_mtp.m5plan";
            CHECK(run_shell(P + " -m " + q(mtp_model) + " --hot mx4 --cold aif25 --uniform-plan-out " + q(uni_mtp) + " --uniform-tier aif25" + redirect(log("mt3.log"))) == 0 &&
                  has(read_all(uni_mtp), "blk.0.ffn_up_exps.weight aif25_v3") && !has(read_all(uni_mtp), ("blk." + std::to_string(NL) + ".ffn_up_exps.weight").c_str()),
                  "the uniform control arm names the trunk layers only (the MTP block is not inventoried)");
            const std::string enc_dry = Q + " -m " + q(mtp_model) + " --cal " + q(mtp_cal) + " --agentic-protect --keep-structural-full --no-fold --quality fast --draft-encode --smoke-tokens 0 --cpu-only -t 2 --target-bytes 60000000 --dry-run --mtp-experts-native";
            CHECK(run_shell(enc_dry + " --plan-file " + q(uni_mtp) + redirect(log("mt4.log"))) == 0 && !has(read_all(log("mt4.log")), "routed-expert tensors: the unnamed"),
                  "a trunk-only uniform plan is complete for the encoder (the native MTP experts are not required)");
            const f::path uni_bad = work / "uni_mtp_bad.plan";
            { std::ofstream o(uni_bad); o << read_all(uni_mtp) << "blk." << NL << ".ffn_up_exps.weight aif25_v3\nblk." << NL << ".ffn_down_exps.weight aif25_v3\n"; }
            CHECK(run_shell(enc_dry + " --plan-file " + q(uni_bad) + redirect(log("mt5.log"))) != 0 && has(read_all(log("mt5.log")), "native MTP expert"),
                  "a plan naming the native MTP experts is refused (they cannot be overridden)");
            CHECK(run_shell(P + " --topk 1 --cal " + q(mtp_cal) + " -m " + q(mtp_model) + " --hot mx4 --cold aif25 --expert-bits 4.25 --err-synthetic-fallback --out " + q(p_mtp) + redirect(log("mt6.log"))) == 0,
                  "the planner accepts the trunk-only calibration for a model that has an MTP block");
        }
        // hot tier must cost more than cold
        {
            CHECK(run_shell(qm + " --mtp-experts-native --m5-budget-hot aif25 --m5-budget-cold aif25" + redirect(log("mt7.log"))) != 0 && has(read_all(log("mt7.log")), "must cost more than the cold tier"), "budget-only refuses equal hot and cold tiers");
            CHECK(run_shell(qm + " --mtp-experts-native --m5-budget-hot aif25 --m5-budget-cold mx4" + redirect(log("mt8.log"))) != 0 && has(read_all(log("mt8.log")), "must cost more than the cold tier"), "budget-only refuses reversed tiers");
        }
        // the allowance is payload-only: the permutation tensors / padding are charged and printed; the header reserve covers the real metadata
        {
            const std::string t = read_all(log("mt1.log"));
            const size_t pos = t.find("overhead charged against the payload allowance: ");
            long long ov = -1;
            if (pos != std::string::npos) ov = std::atoll(t.c_str() + pos + std::string("overhead charged against the payload allowance: ").size());
            CHECK(ov >= (long long) (NL * NE * 2), "the budget charges at least the permutation tensors (NL x NE x 2 B) against the payload allowance");
        }
    }

    // ---- output aliasing: nothing the encoder publishes may replace an input ----
    {
        std::error_code ec;
        const f::path mcopy = work / "alias_model.gguf", mhard = work / "alias_model_hl.gguf", calsplit = work / "run.split", dumpbase = work / "run";
        f::copy_file(model, mcopy, f::copy_options::overwrite_existing, ec);
        f::create_hard_link(mcopy, mhard, ec);
        f::copy_file(cal, calsplit, f::copy_options::overwrite_existing, ec);
        const std::string before_m = read_all(mcopy), before_c = read_all(calsplit);
        const std::string qa = Q + " -m " + q(mcopy) + " --cal " + q(cal) + " --agentic-protect --keep-structural-full --no-fold --quality fast --draft-encode --smoke-tokens 0 --cpu-only -t 2";
        // 1: --m5-budget-out equal to the model (and a hard link to it) is refused, the model survives
        CHECK(!before_m.empty() && run_shell(qa + " --m5-budget-only --target-bytes 40000000 --m5-budget-out " + q(mcopy) + redirect(log("al1.log"))) != 0 &&
              has(read_all(log("al1.log")), "aliases the input") && read_all(mcopy) == before_m, "--m5-budget-out equal to the model is refused and the model is untouched");
        CHECK(run_shell(qa + " --m5-budget-only --target-bytes 40000000 --m5-budget-out " + q(mhard) + redirect(log("al1b.log"))) != 0 &&
              has(read_all(log("al1b.log")), "aliases the input") && read_all(mcopy) == before_m, "--m5-budget-out hard-linked to the model is refused too");
        // 2: --dump-plan X writes the derived X.split; X.split must not be an input (here the calibration)
        CHECK(run_shell(Q + " -m " + q(model) + " --cal " + q(calsplit) + " --bpw 4 --keep-structural-full --no-fold --quality fast --draft-encode --smoke-tokens 0 --cpu-only -t 2 --dry-run --dump-plan " +
                        q(dumpbase) + redirect(log("al2.log"))) != 0 && has(read_all(log("al2.log")), "aliases the input") && read_all(calsplit) == before_c,
              "--dump-plan whose derived .split manifest is the calibration is refused and the calibration is untouched");
        // 3: --dry-run with --polish-only would still publish: refused
        CHECK(run_shell(Q + " --dry-run --polish-only " + q(model2) + " -m " + q(mcopy) + " -o " + q(mcopy) + " --cal " + q(cal) + redirect(log("al3.log"))) != 0 &&
              has(read_all(log("al3.log")), "cannot be combined with --polish-only") && read_all(mcopy) == before_m, "--dry-run with --polish-only is refused and the teacher is untouched");
    }
    CHECK(run_shell(P + " --topk 1 --cal " + q(cal) + " -m " + q(model) + " --hot mx4 --cold aif25 --budget-file " + q(bud) + " --err-table " + q(scan_ok) + " --out " + q(work / "pb1.m5plan") + redirect(log("pb1.log"))) == 0,
          "a plan with no explicit budget uses the budget file");
    CHECK(run_shell(P + " --topk 1 --cal " + q(cal) + " -m " + q(model) + " --hot mx4 --cold aif25 --expert-bytes 999999999 --budget-file " + q(bud) + " --err-table " + q(scan_ok) + " --out " + q(work / "pb2.m5plan") + redirect(log("pb2.log"))) != 0 &&
          has(read_all(log("pb2.log")), "INFEASIBLE") && has(read_all(log("pb2.log")), "shortfall"), "a request above the budget file fails with the shortfall");

    // plan binding at the encoder
    CHECK(run_shell(qc + " --m5-plan " + q(plan) + " --dry-run" + redirect(log("q1.log"))) == 0 && has(read_all(log("q1.log")), "plan bound to this model"), "an encoder run with the matching plan reports the binding");
    {
        std::string t = read_all(plan);
        const size_t tp = t.find("tiers mx4 aif25"); if (tp != std::string::npos) t.replace(tp, 15, "tiers aif25 mx4");
        std::ofstream o(work / "swapped.m5plan", std::ios::binary); o << t;
    }
    CHECK(run_shell(qc + " --m5-plan " + q(work / "swapped.m5plan") + " --dry-run" + redirect(log("q2.log"))) != 0 && has(read_all(log("q2.log")), "checksum"), "a plan with swapped tier names is refused at load");
    CHECK(run_shell(Q + " -m " + q(model2) + " --cal " + q(cal_other) + " --keep-structural-full --no-fold --quality fast --smoke-tokens 0 --cpu-only -t 2 --m5-plan " + q(plan) + " --dry-run" + redirect(log("q3.log"))) != 0 &&
          has(read_all(log("q3.log")), "not bound"), "a plan made from another model/calibration is refused");
    CHECK(run_shell(Q + " -m " + q(model2) + " --cal " + q(cal_other) + " --keep-structural-full --no-fold --quality fast --smoke-tokens 0 --cpu-only -t 2 --allow-unbound-m5-plan --m5-plan " + q(plan) + " --dry-run" + redirect(log("q4.log"))) == 0 &&
          has(read_all(log("q4.log")), "WARNING: --allow-unbound-m5-plan"), "--allow-unbound-m5-plan accepts it, loudly");
    CHECK(run_shell(qc + " --m5-plan " + q(work / "v1.m5plan") + " --dry-run" + redirect(log("q5.log"))) != 0 && has(read_all(log("q5.log")), "unbound"), "an old M5PLAN 1 file is refused by default");

    // plan-file pinning (control arm): experts are fixed before the allocation; a partial plan is refused
    CHECK(run_shell(qc + " --target-bytes 40000000 --plan-file " + q(uni) + " --dry-run" + redirect(log("q6.log"))) == 0 && has(read_all(log("q6.log")), "pins 4 routed-expert tensors"),
          "the all-one-tier plan-file pins its expert tensors before the allocation");
    { std::ofstream o(work / "partial.plan"); o << "blk.0.ffn_up_exps.weight aif25_v3\n"; }
    CHECK(run_shell(qc + " --target-bytes 40000000 --plan-file " + q(work / "partial.plan") + " --dry-run" + redirect(log("q7.log"))) != 0 && has(read_all(log("q7.log")), "names 1 of the 4"), "a plan-file naming only some experts is refused");
    { std::ofstream o(work / "none.plan"); o << "# nothing\n"; }
    CHECK(run_shell(qc + " --target-bytes 40000000 --plan-file " + q(work / "none.plan") + " --dry-run" + redirect(log("q8.log"))) != 0, "a plan-file that names no tensor is refused");
}

// ---------------------------------------------------------------------------------------------
// B2 (ordinary bucket split) guards on a tiny qwen4exp model
// ---------------------------------------------------------------------------------------------
static void test_b2(const std::string & self, const f::path & work) {
    const f::path quant = sibling(self, "llama-amp-quantize");
    if (!f::exists(quant)) { CHECK(false, "test-encfix-b needs llama-amp-quantize"); return; }
    const std::string Q = "\"" + quant.string() + "\"";
    auto q = [](const f::path & p) { return "\"" + p.string() + "\""; };
    auto redirect = [&](const f::path & l) { return " > " + q(l) + " 2>&1"; };
    const f::path src = work / "tiny_qwen4exp.gguf", src_noexp = work / "tiny_qwen4exp_dense.gguf", cal = work / "b2.ampcal";
    for (int variant = 0; variant < 2; ++variant) {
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
        gguf_add_tensor(g, mk("token_embd.weight", 512, 64, 1));
        gguf_add_tensor(g, mk("output_norm.weight", 512, 1, 1));
        gguf_add_tensor(g, mk("output.weight", 512, 64, 1));
        gguf_add_tensor(g, mk("blk.0.attn_norm.weight", 512, 1, 1));
        if (variant == 0) {
            gguf_add_tensor(g, mk("blk.0.ffn_gate_up_exps.weight", 512, 128, 8));
            gguf_add_tensor(g, mk("blk.0.ffn_down_exps.weight", 512, 64, 8));
        } else {
            gguf_add_tensor(g, mk("blk.0.ffn_up.weight", 512, 128, 1));
        }
        gguf_write_to_file(g, (variant == 0 ? src : src_noexp).string().c_str(), false);
        gguf_free(g);
        ggml_free(bctx);
    }
    {   // calibration with distinct raw counts for the two projections' groups: B2 must refuse a layer whose groups disagree
        std::array<uint8_t, 32> msha{}; uint64_t msz = 0;
        amp::fingerprint_gguf_header(src, msha, msz);
        amp::AmpCalMetadata meta; meta.arch = "qwen4exp"; meta.model_file_size = msz; meta.model_sha256 = msha; meta.n_tokens_cal = 1290; meta.n_chunks = 1; meta.n_layers = 1; // 1290 = routed events per layer of the raw counts below, with top-k 1 
        amp::AmpTensorRecord t0, t1;
        t0.name = "blk.0.ffn_gate_up_exps.weight"; t0.ne[0] = 512; t0.ne[1] = 128; t0.ne[2] = 8; t0.layer_idx = 0; t0.hess_group_id = 0; t0.role_flags = amp::AMP_ROLE_MOE_EXPERT | amp::AMP_ROLE_FFN; t0.is_moe_3d = 1;
        t1.name = "blk.0.ffn_down_exps.weight";    t1.ne[0] = 512; t1.ne[1] = 64;  t1.ne[2] = 8; t1.layer_idx = 0; t1.hess_group_id = 1; t1.role_flags = amp::AMP_ROLE_MOE_EXPERT | amp::AMP_ROLE_FFN; t1.is_moe_3d = 1;
        meta.topology.tensors = { t0, t1 };
        for (const auto & tr : meta.topology.tensors) {
            amp::AmpProbeRecord pr; pr.tensor_name = tr.name; pr.probe_rel_mse = 0.01; pr.delta_kld = 0.002; pr.layer_idx = tr.layer_idx; pr.is_measured = 1u;
            meta.probes.push_back(pr);
        }
        auto mkg = [&](uint32_t gid, const std::string & nm, bool disagree) {
            amp::AmpHessGroupData g; g.group_id = gid; g.rep_name = nm; g.K = 512; g.n_experts = 8; g.kind = amp::AMP_HESS_DIAG_ONLY; g.shared_ntok = 512.0;
            g.diag_f64.assign(8u * 512u, 2.0);
            g.expert_counts = { 95, 85, 50, 50, 50, 50, 20, 25 };
            g.raw_expert_counts = disagree ? std::vector<uint64_t>{ 5, 400, 50, 50, 50, 50, 100, 90 } : std::vector<uint64_t>{ 100, 90, 50, 50, 50, 50, 500, 400 };
            return g;
        };
        amp::AmpCalWriter w; std::string e;
        CHECK(w.open(cal.string(), meta, &e) && w.write_hess_group(mkg(0, t0.name, false), &e) && w.write_hess_group(mkg(1, t1.name, false), &e) && w.finalize(meta, &e), "write B2 calibration");
        amp::AmpCalWriter w2;
        CHECK(w2.open((work / "b2_disagree.ampcal").string(), meta, &e) && w2.write_hess_group(mkg(0, t0.name, false), &e) && w2.write_hess_group(mkg(1, t1.name, true), &e) && w2.finalize(meta, &e), "write disagreeing B2 calibration");
    }
    const std::string base = Q + " -m " + q(src) + " --cal " + q(cal) + " --bpw 3.5 --quality fast --smoke-tokens 0 --no-fold --cpu-only -t 2 --dry-run --moe-bucket-split 0.25";
    CHECK(run_shell(base + " --moe-bucket-hot-type aif35_v3 --moe-bucket-cold-type ait2_u2_512" + redirect(work / "r1.log")) == 0, "B2 with hot AIF35_V3 / cold AIT2_U2_512 passes the new guards");
    CHECK(run_shell(base + " --moe-bucket-hot-type ait2_u2_512 --moe-bucket-cold-type aif35_v3" + redirect(work / "r2.log")) != 0 && has(read_all(work / "r2.log"), "reversed precision"), "B2 refuses reversed hot/cold precision");
    CHECK(run_shell(base + " --moe-bucket-hot-type aif35_v3 --moe-bucket-cold-type aif35_v3" + redirect(work / "r3.log")) != 0 && has(read_all(work / "r3.log"), "same type"), "B2 refuses equal hot and cold tiers");
    CHECK(run_shell(base + " --no-ait3 --moe-bucket-hot-type aif35_v3 --moe-bucket-cold-type ait2_u2_512" + redirect(work / "r4.log")) != 0 && has(read_all(work / "r4.log"), "--no-ait3"), "B2 refuses formats that --no-ait3 excluded");
    const f::path dump = work / "dump.plan";
    CHECK(run_shell(base + " --moe-bucket-hot-type aif35_v3 --moe-bucket-cold-type ait2_u2_512 --dump-plan " + q(dump) + redirect(work / "r5.log")) == 0 && f::exists(f::path(dump.string() + ".split")) &&
          has(read_all(f::path(dump.string() + ".split")), "layer 0 n_expert 8 n_hot 2 n_cold 6") && has(read_all(f::path(dump.string() + ".split")), "hot blk.0.ffn_gate_up_exps_hot.weight aif35_v3"),
          "--dump-plan also writes the final resolved split manifest (membership and actual types)");
    CHECK(run_shell(Q + " -m " + q(src_noexp) + " --no-cal --allow-unweighted --bpw 4 --quality fast --smoke-tokens 0 --no-fold --cpu-only -t 2 --dry-run --moe-bucket-split 0.25" + redirect(work / "r6.log")) != 0 &&
          has(read_all(work / "r6.log"), "nothing would be split"), "B2 on a model with no routed experts to split fails instead of succeeding empty");
    CHECK(run_shell(Q + " -m " + q(src) + " --cal " + q(work / "b2_disagree.ampcal") + " --bpw 3.5 --quality fast --smoke-tokens 0 --no-fold --cpu-only -t 2 --dry-run --moe-bucket-split 0.25 --moe-bucket-hot-type aif35_v3 --moe-bucket-cold-type ait2_u2_512" + redirect(work / "r7.log")) != 0 &&
          has(read_all(work / "r7.log"), "differ from those of"), "B2 refuses a layer whose calibration groups disagree on the routing counts");
    // ---- DSEXP40: the bucket ordering source must be explicit (scores, a pick file, or --allow-positional-split) ----
    {
        const std::string nocal = Q + " -m " + q(src) + " --no-cal --allow-unweighted --bpw 4 --quality fast --draft-encode --smoke-tokens 0 --no-fold --cpu-only -t 2 --dry-run --moe-bucket-split 0.25 --moe-bucket-hot-type aif35_v3 --moe-bucket-cold-type ait2_u2_512";
        CHECK(run_shell(nocal + redirect(work / "po1.log")) != 0 && has(read_all(work / "po1.log"), "requires per-expert calibration scores"), "a 2-bucket split with no scores is refused");
        const f::path pickf = work / "pick.json", pickbad = work / "pick_bad.json";
        { std::ofstream o(pickf); o << "{\"hot\": {\"0\": [5, 1]}}"; }
        { std::ofstream o(pickbad); o << "{\"layers\": {\"0\": [5, 1]}}"; }
        CHECK(run_shell(nocal + " --moe-pick " + q(pickf) + redirect(work / "po2.log")) == 0 && has(read_all(work / "po2.log"), "ordered by pick file (2 hot / 6 cold)"),
              "--moe-pick supplies the ordering: the split runs without scores and logs its source");
        CHECK(run_shell(nocal + " --moe-pick " + q(pickbad) + redirect(work / "po3.log")) != 0 && has(read_all(work / "po3.log"), "--moe-pick"), "a malformed pick file is refused");
        CHECK(run_shell(nocal + " --allow-positional-split" + redirect(work / "po4.log")) == 0 && has(read_all(work / "po4.log"), "POSITIONAL") && has(read_all(work / "po4.log"), "UNRANKED EXPERTS"),
              "--allow-positional-split is identity order, labelled POSITIONAL, with a WARN");
        CHECK(run_shell(nocal + " --moe-pick " + q(pickf) + " --moe-bucket-auto" + redirect(work / "po5.log")) != 0, "--moe-pick cannot be combined with --moe-bucket-auto");
    }
}

int main(int argc, char ** argv) {
    (void) argc;
    std::random_device rd;
    const f::path work = f::temp_directory_path() / ("test_encfix_b_" + std::to_string((long long) std::chrono::steady_clock::now().time_since_epoch().count()) + "_" + std::to_string(rd()));
    std::error_code ec;
    f::create_directories(work, ec);
    test_plan_v2(work);
    printf("  [done] plan v2 binding\n");
    test_alloc_breakdown();
    printf("  [done] allocator breakdown\n");
    test_cli(argv[0], work);
    printf("  [done] m5 plan / scan / quantizer CLI guards\n");
    test_b2(argv[0], work);
    printf("  [done] B2 guards\n");
    if (g_failures == 0 && !std::getenv("ENCFIX_KEEP")) f::remove_all(work, ec); else printf("  work dir kept: %s\n", work.string().c_str());
    printf(g_failures == 0 ? "ALL PASS\n" : "FAILED: %d\n", g_failures);
    return g_failures == 0 ? 0 : 1;
}
