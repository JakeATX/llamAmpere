// llama-m5-plan: build the per-expert hot/cold plan for one NemoChonk file.
//
//   usage counts : --counts trace_counts.tsv (from llama-m5-trace, layer expert count)  or  --cal model.ampcal (raw routing counts)
//   sensitivity  : per-layer, from the .ampcal probe records (KLD per unit noise on that layer's routed experts); 1.0 without --cal
//   error        : --err-table scan.tsv (llama-m5-scan rows: layer expert tier rel_mse) or the power-law default
//                  rel_mse(bits) = 2^(-1.74 * bits); a native tier (mx4) has error 0 because its bytes are the source
//   budget       : --expert-bits B (average bits per expert weight, block overhead included) or --expert-bytes N
//
// Every layer keeps both groups; the hot count varies by layer in whole --hot-step units. See amp_m5_alloc.h.
// UNCOMPILED beyond `g++ -fsyntax-only` until the coordinator arranges a build.

#include "amp_cal_format.h"
#include "amp_m5_alloc.h"
#include "amp_m5_tiers.h"
#include "amp_portability.h"
#include "../../src/llama-hparams.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

struct Args {
    std::string cal, counts, err_table, out, uniform_out, uniform_tier, counts_out;
    std::string hot = "mx4", cold = "aif25";
    int64_t latent = 768, ff = 4096, n_expert = 512;
    double  expert_bits = 0.0;
    uint64_t expert_bytes = 0;
    int hot_step = 32, min_hot = 32, min_cold = 32;
    bool no_sens = false;
};

void usage() {
    printf("llama-m5-plan (--counts counts.tsv | --cal model.ampcal) --out plan.m5plan --hot mx4 --cold aif25\n"
           "   or, for the all-one-tier control arm only: --uniform-tier aif25 --uniform-plan-out file   (no --out, no budget, no split)\n"
           "              (--expert-bits 3.26 | --expert-bytes N) [--err-table scan.tsv] [--hot-step 32] [--min-hot 32] [--min-cold 32]\n"
           "              [--latent 768 --ff 4096 --experts 512] [--no-sens] [--uniform-plan-out f --uniform-tier aif25]\n"
           "   or, to dump the routing counts only: --cal model.ampcal --counts-out counts.tsv\n"
           "tiers: %s\n", amp::amp_m5_tier_names().c_str());
}

bool parse(int argc, char ** argv, Args & a) {
    for (int i = 1; i < argc; ++i) {
        const std::string k = argv[i];
        auto nx = [&]() -> const char * { return (i + 1 < argc) ? argv[++i] : nullptr; };
        const char * v = nullptr;
        if (k == "--no-sens") { a.no_sens = true; continue; }
        if (!(v = nx())) return false;
        if      (k == "--cal")                a.cal = v;
        else if (k == "--counts")             a.counts = v;
        else if (k == "--counts-out")         a.counts_out = v;
        else if (k == "--err-table")          a.err_table = v;
        else if (k == "--out")                a.out = v;
        else if (k == "--hot")                a.hot = v;
        else if (k == "--cold")               a.cold = v;
        else if (k == "--uniform-plan-out")   a.uniform_out = v;
        else if (k == "--uniform-tier")       a.uniform_tier = v;
        else if (k == "--latent")             a.latent = std::atoll(v);
        else if (k == "--ff")                 a.ff = std::atoll(v);
        else if (k == "--experts")            a.n_expert = std::atoll(v);
        else if (k == "--expert-bits")        a.expert_bits = std::atof(v);
        else if (k == "--expert-bytes")       a.expert_bytes = (uint64_t) std::strtoull(v, nullptr, 10);
        else if (k == "--hot-step")           a.hot_step = std::atoi(v);
        else if (k == "--min-hot")            a.min_hot = std::atoi(v);
        else if (k == "--min-cold")           a.min_cold = std::atoi(v);
        else return false;
    }
    // --out (split plan) needs a budget; --uniform-plan-out alone (the all-one-tier control) needs neither a budget nor a split
    const bool want_split = !a.out.empty();
    if (!a.counts_out.empty() && a.out.empty() && a.uniform_out.empty()) {
        return !a.cal.empty() || !a.counts.empty(); // dump the routing counts only
    }
    return (want_split || !a.uniform_out.empty()) && (!a.cal.empty() || !a.counts.empty()) &&
           (!want_split || a.expert_bits > 0.0 || a.expert_bytes > 0) && (a.uniform_out.empty() || !a.uniform_tier.empty());
}

// Names the --plan-file parser (ai4_v3_parse_type) accepts.
const char * plan_type_name(ggml_type t) {
    switch (t) {
        case GGML_TYPE_AIT2_U2_512: return "ait2_u2_512";
        case GGML_TYPE_AIT2_U:      return "ait2_u";
        case GGML_TYPE_AIF25_V3:    return "aif25_v3";
        case GGML_TYPE_AIT3_U2_512: return "ait3_u2_512";
        case GGML_TYPE_AIT3_U:      return "ait3_u";
        case GGML_TYPE_AIF35_V3:    return "aif35_v3";
        case GGML_TYPE_AIT4_U2_512: return "ait4_u2_512";
        case GGML_TYPE_AIT4_U:      return "ait4_u";
        default:                    return ggml_type_name(t);
    }
}

} // namespace

static bool paths_alias(const std::string & x, const std::string & y) {
    if (x.empty() || y.empty()) return false;
    std::error_code e1, e2, e3;
    const fs::path px = fs::weakly_canonical(fs::path(x), e1), py = fs::weakly_canonical(fs::path(y), e2);
    if (!e1 && !e2 && px == py) return true;
    if (fs::exists(x, e1) && fs::exists(y, e2) && fs::equivalent(x, y, e3)) return true;
    return fs::path(x).lexically_normal() == fs::path(y).lexically_normal();
}

int main(int argc, char ** argv) {
    Args a;
    if (!parse(argc, argv, a)) { usage(); return 2; }
    std::string err;
    for (const std::string * o : { &a.out, &a.uniform_out, &a.counts_out }) {
        for (const std::string * in : { &a.cal, &a.counts, &a.err_table, &a.out, &a.uniform_out, &a.counts_out }) {
            if (o == in) continue;
            if (paths_alias(*o, *in)) { fprintf(stderr, "ERROR: output '%s' aliases an input or another output ('%s')\n", o->c_str(), in->c_str()); return 2; }
        }
    }

    amp::AmpM5Tier t_hot, t_cold;
    amp::AmpM5ExpertShape shape; shape.latent = a.latent; shape.ff = a.ff; shape.n_expert = a.n_expert;
    if (!a.out.empty() &&
        (!amp::amp_m5_find_tier(a.hot, t_hot, &err) || !amp::amp_m5_find_tier(a.cold, t_cold, &err) ||
         !amp::amp_m5_validate_tier(t_hot, shape, &err) || !amp::amp_m5_validate_tier(t_cold, shape, &err))) {
        fprintf(stderr, "ERROR: %s\n", err.c_str());
        return 2;
    }
    amp::AmpM5Tier t_uni;
    if (!a.uniform_out.empty() && (!amp::amp_m5_find_tier(a.uniform_tier, t_uni, &err) || !amp::amp_m5_validate_tier(t_uni, shape, &err))) {
        fprintf(stderr, "ERROR: %s\n", err.c_str());
        return 2;
    }
    if (!a.uniform_out.empty() && t_uni.repack) {
        // an ordinary --plan-file cannot convert MXFP4 -> NVFP4 (no repack, no per-expert scale tensors); the NVFP4 arm only exists inside an M5 plan
        fprintf(stderr, "ERROR: --uniform-tier %s needs the MXFP4 -> NVFP4 repack with per-expert scales, which a plain plan-file cannot do; use a native or AI+ tier for the control arm\n", t_uni.name.c_str());
        return 2;
    }

    // ---- usage counts per layer ---------------------------------------------------------------------------
    const bool dump_counts = !a.counts_out.empty();
    if (dump_counts && (a.n_expert < 1 || a.n_expert > LLAMA_MAX_EXPERTS)) {
        fprintf(stderr, "ERROR: --counts-out needs 1..%d experts\n", LLAMA_MAX_EXPERTS);
        return 2;
    }
    std::map<int, std::vector<double>> usage;
    if (!a.counts.empty()) {
        std::ifstream f(a.counts);
        if (!f) { fprintf(stderr, "ERROR: cannot read --counts '%s'\n", a.counts.c_str()); return 2; }
        std::string line;
        while (std::getline(f, line)) {
            if (line.empty() || line[0] == '#') continue;
            std::istringstream ss(line);
            long long l, e; double c;
            if (dump_counts) {
                ss >> std::ws;
                if (ss.eof() || ss.peek() == '#') continue;
            }
            if (!(ss >> l) || (dump_counts && !std::isspace(ss.peek())) ||
                    !(ss >> e) || (dump_counts && !std::isspace(ss.peek())) || !(ss >> c) || e < 0 || e >= a.n_expert) {
                fprintf(stderr, "ERROR: bad counts line '%s'\n", line.c_str());
                return 2;
            }
            if (dump_counts) {
                ss >> std::ws;
                if (l < 0 || l >= LLAMA_MAX_LAYERS || !std::isfinite(c) || c < 0 || (!ss.eof() && ss.peek() != '#')) {
                    fprintf(stderr, "ERROR: invalid routing count '%s'\n", line.c_str());
                    return 2;
                }
            }
            auto & v = usage[(int) l];
            if (v.empty()) v.assign((size_t) a.n_expert, 0.0);
            v[(size_t) e] += c;
            if (dump_counts && !std::isfinite(v[(size_t) e])) {
                fprintf(stderr, "ERROR: routing count overflow\n");
                return 2;
            }
        }
        if (dump_counts && (f.bad() || !f.eof())) {
            fprintf(stderr, "ERROR: incomplete read of '%s'\n", a.counts.c_str());
            return 2;
        }
    }
    amp::AmpCalReader cal;
    std::map<int, double> sens;
    if (!a.cal.empty()) {
        if (!cal.open(a.cal, &err)) { fprintf(stderr, "ERROR: --cal: %s\n", err.c_str()); return 2; }
        for (const auto & tr : cal.meta().topology.tensors) {
            if (tr.name.find(".ffn_up_exps.weight") == std::string::npos || tr.layer_idx < 0) continue;
            if (usage.count(tr.layer_idx) == 0) {
                amp::AmpHessGroupData hg;
                const uint32_t gid = cal.find_group_for_tensor(tr.name);
                if (gid == UINT32_MAX || !cal.load_hess_group(gid, hg, &err) || hg.n_experts != a.n_expert) {
                    fprintf(stderr, "ERROR: no per-expert group for %s in the .ampcal (%s)\n", tr.name.c_str(), err.c_str());
                    return 2;
                }
                const auto & cnt = !hg.raw_expert_counts.empty() ? hg.raw_expert_counts : hg.expert_counts;
                if (dump_counts && (tr.layer_idx >= LLAMA_MAX_LAYERS || cnt.size() != (size_t) a.n_expert)) {
                    fprintf(stderr, "ERROR: invalid routing counts for %s\n", tr.name.c_str());
                    return 2;
                }
                std::vector<double> v((size_t) a.n_expert, 0.0);
                for (int64_t e = 0; e < a.n_expert && (size_t) e < cnt.size(); ++e) v[(size_t) e] = (double) cnt[(size_t) e];
                usage[tr.layer_idx] = std::move(v);
            }
        }
        if (!a.no_sens) {
            for (const auto & pr : cal.meta().probes) {
                if (pr.is_measured && pr.layer_idx >= 0 && pr.tensor_name.find("_exps") != std::string::npos && pr.delta_kld > 0.0) {
                    sens[pr.layer_idx] += pr.delta_kld;
                }
            }
        }
    }
    if (usage.empty()) { fprintf(stderr, "ERROR: no MoE layers found\n"); return 2; }
    if (!a.counts_out.empty()) {
        // "<layer> <expert> <count>" per line, the --counts format (and LLAMA_MOE_CACHE_PRIOR's)
        const fs::path tmp = amp::make_unique_tmp_path(fs::path(a.counts_out));
        std::ofstream fo(tmp, std::ios::trunc);
        if (!fo) { fprintf(stderr, "ERROR: cannot write --counts-out '%s'\n", tmp.string().c_str()); return 2; }
        fo << "# layer expert count\n";
        fo.precision(std::numeric_limits<double>::max_digits10);
        size_t n = 0;
        for (const auto & kv : usage) {
            for (size_t e = 0; e < kv.second.size(); ++e) {
                fo << kv.first << ' ' << e << ' ' << kv.second[e] << '\n';
                ++n;
            }
        }
        fo.close();
        if (!fo || !amp::atomic_replace_file(tmp, fs::path(a.counts_out))) {
            std::error_code ec;
            fs::remove(tmp, ec);
            fprintf(stderr, "ERROR: cannot finish '%s'\n", a.counts_out.c_str());
            return 2;
        }
        printf("[llama-m5-plan] wrote %zu routing counts of %zu layers to %s\n", n, usage.size(), a.counts_out.c_str());
        if (a.out.empty() && a.uniform_out.empty()) return 0;
    }
    {
        // usage must rank the experts in every layer; per-layer stats are printed either way (zero-hit experts, share of hits per quartile of experts by rank is in the plan lines)
        int n_bad = 0;
        for (const auto & kv : usage) {
            std::string why;
            const auto & v = kv.second;
            long long zero = 0; double tot = 0.0;
            for (double x : v) { if (x == 0.0) ++zero; tot += x; }
            const bool ok = amp::amp_expert_scores_rank(v, a.n_expert, &why);
            printf("[llama-m5-plan] usage layer %2d: %lld of %lld experts with zero hits, %.0f routed hits%s%s\n", kv.first, zero, (long long) a.n_expert, tot,
                   ok ? "" : "  UNUSABLE: ", ok ? "" : why.c_str());
            if (!ok) ++n_bad;
        }
        if (n_bad) {
            fprintf(stderr, "ERROR: %d layer(s) have absent or flat usage; a plan from it would rank experts by ID order. Recalibrate / re-trace (no override).\n", n_bad);
            return 2;
        }
    }
    double sens_mean = 0.0; int n_s = 0;
    for (auto & kv : sens) { sens_mean += kv.second; ++n_s; }
    sens_mean = n_s ? sens_mean / n_s : 1.0;

    // ---- error table ---------------------------------------------------------------------------------------
    std::map<std::pair<int, int>, std::pair<double, int>> hot_err, cold_err; // (layer, expert) -> (sum, n)
    if (!a.err_table.empty()) {
        std::ifstream f(a.err_table);
        if (!f) { fprintf(stderr, "ERROR: cannot read --err-table '%s'\n", a.err_table.c_str()); return 2; }
        std::string line;
        while (std::getline(f, line)) {
            if (line.empty() || line[0] == '#') continue;
            std::istringstream ss(line);
            long long l, e; std::string tier; double r;
            if (!(ss >> l >> e >> tier >> r)) { fprintf(stderr, "ERROR: bad err-table line '%s'\n", line.c_str()); return 2; }
            if (tier == t_hot.name)  { auto & p = hot_err[{ (int) l, (int) e }];  p.first += r; p.second += 1; }
            if (tier == t_cold.name) { auto & p = cold_err[{ (int) l, (int) e }]; p.first += r; p.second += 1; }
        }
    }
    const double d_hot  = t_hot.native  ? 0.0 : std::pow(2.0, -1.74 * t_hot.nominal_bits);
    const double d_cold = t_cold.native ? 0.0 : std::pow(2.0, -1.74 * t_cold.nominal_bits);

    std::vector<amp::AmpM5LayerInput> layers;
    uint64_t n_err_hot = 0, n_err_cold = 0;
    for (auto & kv : usage) {
        amp::AmpM5LayerInput L;
        L.layer_idx = kv.first;
        L.usage     = kv.second;
        L.sens      = (sens.count(kv.first) && sens_mean > 0.0) ? sens[kv.first] / sens_mean : 1.0;
        L.err_hot.assign((size_t) a.n_expert, d_hot);
        L.err_cold.assign((size_t) a.n_expert, d_cold);
        for (int64_t e = 0; e < a.n_expert; ++e) {
            auto h = hot_err.find({ kv.first, (int) e });
            if (h != hot_err.end())  { L.err_hot[(size_t) e]  = h->second.first / h->second.second; ++n_err_hot; }
            auto c = cold_err.find({ kv.first, (int) e });
            if (c != cold_err.end()) { L.err_cold[(size_t) e] = c->second.first / c->second.second; ++n_err_cold; }
        }
        layers.push_back(std::move(L));
    }

    if (!a.uniform_out.empty()) { // the "all one tier" control arm: a plain --plan-file for llama-amp-quantize, no split allocation
        const fs::path tmp = amp::make_unique_tmp_path(fs::path(a.uniform_out));
        {
            std::ofstream o(tmp, std::ios::trunc);
            for (const auto & L : layers) {
                o << "blk." << L.layer_idx << ".ffn_up_exps.weight "   << plan_type_name(t_uni.t_up)   << "\n";
                o << "blk." << L.layer_idx << ".ffn_down_exps.weight " << plan_type_name(t_uni.t_down) << "\n";
            }
            if (!o) { fprintf(stderr, "ERROR: cannot write %s\n", tmp.string().c_str()); return 2; }
        }
        if (!amp::atomic_replace_file(tmp, fs::path(a.uniform_out))) { fprintf(stderr, "ERROR: cannot replace %s\n", a.uniform_out.c_str()); return 2; }
        printf("[llama-m5-plan] wrote uniform %s plan-file %s: %zu layers, %.4f bits/weight\n", t_uni.name.c_str(), a.uniform_out.c_str(), layers.size(),
               8.0 * (double) amp::amp_m5_tier_expert_bytes(t_uni, shape) / (2.0 * (double) a.latent * (double) a.ff));
        if (a.out.empty()) return 0;
    }

    amp::AmpM5AllocOptions opt;
    opt.bytes_hot  = amp::amp_m5_tier_expert_bytes(t_hot, shape);
    opt.bytes_cold = amp::amp_m5_tier_expert_bytes(t_cold, shape);
    opt.hot_step = a.hot_step; opt.min_hot = a.min_hot; opt.min_cold = a.min_cold;
    const uint64_t n_experts_total = (uint64_t) layers.size() * (uint64_t) a.n_expert;
    opt.budget_bytes = a.expert_bytes > 0 ? a.expert_bytes
                                          : (uint64_t) std::floor(a.expert_bits * 2.0 * (double) a.latent * (double) a.ff * (double) n_experts_total / 8.0);

    amp::AmpM5Plan plan, whole;
    if (!amp::amp_m5_plan_experts(layers, opt, plan, &err)) { fprintf(stderr, "ERROR: %s\n", err.c_str()); return 2; }
    plan.tier_hot = t_hot.name; plan.tier_cold = t_cold.name;
    const bool have_whole = amp::amp_m5_plan_whole_layer(layers, opt, whole, nullptr);
    if (!amp::amp_m5_write_plan(a.out, plan, a.latent, a.ff, &err)) { fprintf(stderr, "ERROR: %s\n", err.c_str()); return 2; }

    // ---- report --------------------------------------------------------------------------------------------
    printf("[llama-m5-plan] %zu MoE layers x %lld experts | hot=%s (%llu B/expert) cold=%s (%llu B/expert)\n", layers.size(), (long long) a.n_expert,
           t_hot.name.c_str(), (unsigned long long) opt.bytes_hot, t_cold.name.c_str(), (unsigned long long) opt.bytes_cold);
    printf("[llama-m5-plan] budget %.3f GiB, plan %.3f GiB (slack %llu B < one step %llu B) | avg %.4f bits/weight\n",
           (double) opt.budget_bytes / 1073741824.0, (double) plan.bytes / 1073741824.0, (unsigned long long) (opt.budget_bytes - plan.bytes),
           (unsigned long long) ((uint64_t) opt.hot_step * (opt.bytes_hot - opt.bytes_cold)),
           8.0 * (double) plan.bytes / (2.0 * (double) a.latent * (double) a.ff * (double) n_experts_total));
    printf("[llama-m5-plan] inputs: counts from %s, sensitivity %s, err rows hot=%llu cold=%llu (rest use the power-law default)\n",
           a.counts.empty() ? "the .ampcal" : "the trace", sens.empty() ? "flat (1.0)" : "from probes",
           (unsigned long long) n_err_hot, (unsigned long long) n_err_cold);
    double mass_hot = 0.0, mass_all = 0.0;
    for (size_t i = 0; i < layers.size(); ++i) {
        double mh = 0.0, ma = 0.0;
        for (int64_t e = 0; e < a.n_expert; ++e) { ma += layers[i].usage[(size_t) e]; if (plan.layers[i].is_hot[(size_t) e]) mh += layers[i].usage[(size_t) e]; }
        mass_hot += mh; mass_all += ma;
        printf("  layer %2d  hot %3lld / %lld  (%.1f%% of routed tokens land in the hot group, %.1f%% in the cold set)  sens %.3f\n", layers[i].layer_idx,
               (long long) plan.layers[i].n_hot, (long long) a.n_expert, ma > 0 ? 100.0 * mh / ma : 0.0, ma > 0 ? 100.0 * (ma - mh) / ma : 0.0, layers[i].sens);
    }
    printf("[llama-m5-plan] hot group takes %.1f%% of all routed expert uses with %.1f%% of the experts\n",
           mass_all > 0 ? 100.0 * mass_hot / mass_all : 0.0, 100.0 * (double) plan.n_hot_total / (double) n_experts_total);
    if (have_whole) {
        printf("[llama-m5-plan] objective (usage x sensitivity x error): per-expert %.6g vs whole-layer %.6g at the same budget (%.1f%% lower)\n",
               plan.loss, whole.loss, whole.loss > 0 ? 100.0 * (1.0 - plan.loss / whole.loss) : 0.0);
    }
    printf("[llama-m5-plan] wrote %s\n", a.out.c_str());

    return 0;
}
