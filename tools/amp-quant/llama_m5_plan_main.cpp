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

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <vector>

namespace {

struct Args {
    std::string cal, counts, err_table, out, uniform_out, uniform_tier;
    std::string hot = "mx4", cold = "aif25";
    int64_t latent = 768, ff = 4096, n_expert = 512;
    double  expert_bits = 0.0;
    uint64_t expert_bytes = 0;
    int hot_step = 32, min_hot = 32, min_cold = 32;
    bool no_sens = false;
};

void usage() {
    printf("llama-m5-plan (--counts counts.tsv | --cal model.ampcal) --out plan.m5plan --hot mx4 --cold aif25\n"
           "              (--expert-bits 3.26 | --expert-bytes N) [--err-table scan.tsv] [--hot-step 32] [--min-hot 32] [--min-cold 32]\n"
           "              [--latent 768 --ff 4096 --experts 512] [--no-sens] [--uniform-plan-out f --uniform-tier aif25]\n"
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
    return !a.out.empty() && (!a.cal.empty() || !a.counts.empty()) && (a.expert_bits > 0.0 || a.expert_bytes > 0);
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

int main(int argc, char ** argv) {
    Args a;
    if (!parse(argc, argv, a)) { usage(); return 2; }
    std::string err;

    amp::AmpM5Tier t_hot, t_cold;
    amp::AmpM5ExpertShape shape; shape.latent = a.latent; shape.ff = a.ff; shape.n_expert = a.n_expert;
    if (!amp::amp_m5_find_tier(a.hot, t_hot, &err) || !amp::amp_m5_find_tier(a.cold, t_cold, &err) ||
        !amp::amp_m5_validate_tier(t_hot, shape, &err) || !amp::amp_m5_validate_tier(t_cold, shape, &err)) {
        fprintf(stderr, "ERROR: %s\n", err.c_str());
        return 2;
    }

    // ---- usage counts per layer ---------------------------------------------------------------------------
    std::map<int, std::vector<double>> usage;
    if (!a.counts.empty()) {
        std::ifstream f(a.counts);
        if (!f) { fprintf(stderr, "ERROR: cannot read --counts '%s'\n", a.counts.c_str()); return 2; }
        std::string line;
        while (std::getline(f, line)) {
            if (line.empty() || line[0] == '#') continue;
            std::istringstream ss(line);
            long long l, e; double c;
            if (!(ss >> l >> e >> c) || e < 0 || e >= a.n_expert) { fprintf(stderr, "ERROR: bad counts line '%s'\n", line.c_str()); return 2; }
            auto & v = usage[(int) l];
            if (v.empty()) v.assign((size_t) a.n_expert, 0.0);
            v[(size_t) e] += c;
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
        printf("  layer %2d  hot %3lld / %lld  (%.1f%% of routed tokens land in the hot group)  sens %.3f\n", layers[i].layer_idx,
               (long long) plan.layers[i].n_hot, (long long) a.n_expert, ma > 0 ? 100.0 * mh / ma : 0.0, layers[i].sens);
    }
    printf("[llama-m5-plan] hot group takes %.1f%% of all routed expert uses with %.1f%% of the experts\n",
           mass_all > 0 ? 100.0 * mass_hot / mass_all : 0.0, 100.0 * (double) plan.n_hot_total / (double) n_experts_total);
    if (have_whole) {
        printf("[llama-m5-plan] objective (usage x sensitivity x error): per-expert %.6g vs whole-layer %.6g at the same budget (%.1f%% lower)\n",
               plan.loss, whole.loss, whole.loss > 0 ? 100.0 * (1.0 - plan.loss / whole.loss) : 0.0);
    }
    printf("[llama-m5-plan] wrote %s\n", a.out.c_str());

    if (!a.uniform_out.empty()) { // the "all one tier" arm: a plain --plan-file for llama-amp-quantize
        amp::AmpM5Tier tu;
        if (!amp::amp_m5_find_tier(a.uniform_tier, tu, &err) || !amp::amp_m5_validate_tier(tu, shape, &err)) { fprintf(stderr, "ERROR: %s\n", err.c_str()); return 2; }
        std::ofstream o(a.uniform_out, std::ios::trunc);
        for (const auto & L : layers) {
            o << "blk." << L.layer_idx << ".ffn_up_exps.weight "   << plan_type_name(tu.t_up)   << "\n";
            o << "blk." << L.layer_idx << ".ffn_down_exps.weight " << plan_type_name(tu.t_down) << "\n";
        }
        printf("[llama-m5-plan] wrote uniform %s plan-file %s (%.4f bits/weight)\n", tu.name.c_str(), a.uniform_out.c_str(),
               8.0 * (double) amp::amp_m5_tier_expert_bytes(tu, shape) / (2.0 * (double) a.latent * (double) a.ff));
    }
    return 0;
}
