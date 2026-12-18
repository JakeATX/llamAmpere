// llama-m5-plan: build the per-expert hot/cold plan for one NemoChonk file.
//
//   usage counts : --counts trace_counts.tsv (from llama-m5-trace, layer expert count)  or  --cal model.ampcal (raw routing counts)
//   sensitivity  : per-layer, from the .ampcal probe records (KLD per unit noise on that layer's routed experts); 1.0 without --cal
//   error        : --err-table scan.tsv (llama-m5-scan rows: layer expert tier rel_mse) or the power-law default
//                  rel_mse(bits) = 2^(-1.74 * bits); a native tier (mx4) has error 0 because its bytes are the source
//   budget       : --expert-bits B (average bits per expert weight, block overhead included) or --expert-bytes N
//
// Every layer keeps both groups; the hot count varies by layer in whole --hot-step units. See amp_m5_alloc.h.
//
// [ENCFIX-B] Missing or degraded evidence is a hard error: --cal is required (identity + expected layer set), a --counts file must cover every
// MoE layer exactly once, every layer needs measured up AND down probes unless --no-sens is given, a supplied --err-table must hold exactly one up and one
// down row per expert for each non-native tier (and carry the model fingerprint header llama-m5-scan writes), and the plan records fingerprints of
// everything it was made from (M5PLAN 2). Overrides are explicit flags that print a loud line: --no-sens, --err-synthetic-fallback.
// UNCOMPILED beyond `g++ -fsyntax-only` until the coordinator arranges a build.

#include "amp_cal_format.h"
#include "amp_m5_alloc.h"
#include "amp_m5_tiers.h"
#include "amp_portability.h"
#include "ggml.h"
#include "gguf.h"
#include "../m5/m5_gate.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

struct Args {
    std::string cal, counts, err_table, out, uniform_out, uniform_tier, model, budget_file;
    bool err_synthetic = false;
    std::string hot = "mx4", cold = "aif25";
    int64_t latent = 768, ff = 4096, n_expert = 512;
    double  expert_bits = 0.0;
    uint64_t expert_bytes = 0;
    int hot_step = 32, min_hot = 32, min_cold = 32;
    bool no_sens = false;
    // ranking evidence (ENCFIX-A item 3)
    int64_t topk = 0;               // experts used per token; with --tokens (or a counts header, or the .ampcal token count) gives the expected routed events
    int64_t tokens = 0;             // tokens behind a header-less --counts file
    double  events_tol = 0.01;      // allowed relative gap between routed events and tokens x top-k
    int64_t max_cutoff_tie = 8;     // largest equal-score population allowed across the hot/cold cutoff
    bool    allow_low_conf = false; // --allow-low-confidence-ranking
};

void usage() {
    printf("llama-m5-plan (--counts counts.tsv | --cal model.ampcal) --out plan.m5plan --hot mx4 --cold aif25\n"
           "   or, for the all-one-tier control arm only: --uniform-tier aif25 --uniform-plan-out file   (no --out, no budget, no split)\n"
           "              (--expert-bits 3.26 | --expert-bytes N) [--err-table scan.tsv] [--hot-step 32] [--min-hot 32] [--min-cold 32]\n"
           "              [--latent 768 --ff 4096 --experts 512] [--no-sens] [--uniform-plan-out f --uniform-tier aif25]\n"
           "              [-m model.gguf]  (uniform arm: the layer inventory comes from the model; split plans: checked against the .ampcal's model fingerprint)\n"
           "              [--budget-file f]  (from llama-amp-quantize --m5-budget-only: the expert bytes the protected non-expert tensors leave; a larger request fails)\n"
           "              [--err-synthetic-fallback]  (EXPLICIT: experts missing from the error table, or no table, use the power-law default)\n"
           "evidence:     --topk K (experts used per token; required with --cal, with a header-less --counts, and to check a trace header)  --tokens N (header-less --counts)\n"
           "              [--events-tol 0.01] [--max-cutoff-tie 8] [--allow-low-confidence-ranking]   counts must have exactly one row per expert per layer\n"
           "tiers: %s\n", amp::amp_m5_tier_names().c_str());
}

bool parse(int argc, char ** argv, Args & a) {
    for (int i = 1; i < argc; ++i) {
        const std::string k = argv[i];
        auto nx = [&]() -> const char * { return (i + 1 < argc) ? argv[++i] : nullptr; };
        const char * v = nullptr;
        if (k == "--no-sens") { a.no_sens = true; continue; }
        if (k == "--err-synthetic-fallback") { a.err_synthetic = true; continue; }
        if (k == "--allow-low-confidence-ranking") { a.allow_low_conf = true; continue; }
        if (!(v = nx())) return false;
        if      (k == "--cal")                a.cal = v;
        else if (k == "--counts")             a.counts = v;
        else if (k == "-m" || k == "--model") a.model = v;
        else if (k == "--budget-file")        a.budget_file = v;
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
        else if (k == "--topk")               a.topk = std::atoll(v);
        else if (k == "--tokens")             a.tokens = std::atoll(v);
        else if (k == "--events-tol")         a.events_tol = std::atof(v);
        else if (k == "--max-cutoff-tie")     a.max_cutoff_tie = std::atoll(v);
        else return false;
    }
    // --out (split plan) needs --cal (identity + expected layer set) and a budget (--expert-bits, --expert-bytes or --budget-file);
    // --uniform-plan-out alone (the all-one-tier control) needs the model (layer inventory) and neither a budget nor a split
    const bool want_split = !a.out.empty();
    return (want_split || !a.uniform_out.empty()) && (!want_split || !a.cal.empty()) && (a.uniform_out.empty() || !a.model.empty()) &&
           (!want_split || a.expert_bits > 0.0 || a.expert_bytes > 0 || !a.budget_file.empty()) && (a.uniform_out.empty() || !a.uniform_tier.empty());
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


struct Inventory { std::map<int, int> up, down; int64_t K = 0, M = 0, E = 0; }; // layer -> number of up/down expert tensors; shape of the up matrix

// Layer inventory of the routed expert tensors straight from the GGUF header (no data read).
bool read_inventory(const std::string & path, Inventory & inv, std::string * err) {
    struct gguf_init_params gp = { /*no_alloc=*/true, nullptr };
    struct ggml_context * mc = nullptr;
    gp.ctx = &mc;
    struct gguf_context * gf = gguf_init_from_file(path.c_str(), gp);
    if (!gf) { if (err) *err = "cannot read GGUF '" + path + "'"; return false; }
    bool ok = true;
    for (int64_t i = 0; i < gguf_get_n_tensors(gf); ++i) {
        const char * n = gguf_get_tensor_name(gf, i);
        const std::string name = n;
        const bool up = name.find(".ffn_up_exps.weight") != std::string::npos, dn = name.find(".ffn_down_exps.weight") != std::string::npos;
        if (!up && !dn) continue;
        const int layer = amp::amp_parse_layer_idx(name);
        const ggml_tensor * t = ggml_get_tensor(mc, n);
        if (layer < 0 || !t || t->ne[2] < 2) { ok = false; if (err) *err = "routed expert tensor '" + name + "' is not a 3D tensor with a layer index"; break; }
        if (up) {
            if (inv.E == 0) { inv.K = t->ne[0]; inv.M = t->ne[1]; inv.E = t->ne[2]; }
            else if (t->ne[0] != inv.K || t->ne[1] != inv.M || t->ne[2] != inv.E) { ok = false; if (err) *err = "'" + name + "' has a different shape from the other layers' ffn_up_exps"; break; }
        }
        (up ? inv.up : inv.down)[layer] += 1;
    }
    gguf_free(gf);
    if (mc) ggml_free(mc);
    if (ok && inv.up.empty()) { ok = false; if (err) *err = "no ffn_up_exps tensors in the model"; }
    if (ok && inv.up != inv.down) {
        ok = false; if (err) *err = "ffn_up_exps and ffn_down_exps do not cover the same layers exactly once each";
    }
    if (ok) for (const auto & kv : inv.up) if (kv.second != 1) { ok = false; if (err) *err = "layer " + std::to_string(kv.first) + " has more than one ffn_up_exps tensor"; break; }
    return ok;
}

std::string file_sha_hex(const std::string & path) {
    std::array<uint8_t, 32> d{}; uint64_t sz = 0;
    if (!amp::fingerprint_file_sha256(path, d, sz)) return std::string();
    return amp::Sha256::to_hex(d);
}

// llama-amp-quantize --m5-budget-only writes: key value lines (expert_bytes_max, hot_total_max, ...)
bool read_budget_file(const std::string & path, uint64_t & expert_bytes_max, std::string * err) {
    std::ifstream f(path);
    if (!f) { if (err) *err = "cannot read --budget-file '" + path + "'"; return false; }
    std::string line;
    if (!std::getline(f, line) || line != "M5BUDGET 1") { if (err) *err = "'" + path + "' is not an M5BUDGET 1 file"; return false; }
    bool have = false;
    while (std::getline(f, line)) {
        std::istringstream ss(line); std::string k; unsigned long long v = 0;
        if ((ss >> k >> v) && k == "expert_bytes_max") { expert_bytes_max = (uint64_t) v; have = true; }
    }
    if (!have) { if (err) *err = "'" + path + "' has no expert_bytes_max"; return false; }
    return true;
}

} // namespace

bool paths_alias(const std::string & x, const std::string & y) {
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
    for (const std::string * o : { &a.out, &a.uniform_out }) {
        for (const std::string * in : { &a.cal, &a.counts, &a.err_table, &a.model, &a.budget_file, o == &a.out ? &a.uniform_out : &a.out }) {
            if (paths_alias(*o, *in)) { fprintf(stderr, "ERROR: output '%s' aliases an input or another output ('%s')\n", o->c_str(), in->c_str()); return 2; }
        }
    }

    // identity of the model + (for the control arm and for a cross-check) its layer inventory
    Inventory inv;
    std::string model_hex;
    if (!a.model.empty()) {
        std::array<uint8_t, 32> mfp{}; uint64_t msz = 0;
        if (!amp::fingerprint_gguf_header(a.model, mfp, msz)) { fprintf(stderr, "ERROR: cannot fingerprint --model '%s'\n", a.model.c_str()); return 2; }
        model_hex = amp::Sha256::to_hex(mfp);
        if (!read_inventory(a.model, inv, &err)) { fprintf(stderr, "ERROR: --model: %s\n", err.c_str()); return 2; }
        if ((a.latent != inv.K || a.ff != inv.M || a.n_expert != inv.E)) {
            printf("[llama-m5-plan] shape taken from the model: latent %lld ff %lld experts %lld (flags said %lld %lld %lld)\n", (long long) inv.K, (long long) inv.M,
                   (long long) inv.E, (long long) a.latent, (long long) a.ff, (long long) a.n_expert);
            a.latent = inv.K; a.ff = inv.M; a.n_expert = inv.E;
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

    if (!a.uniform_out.empty()) { // the "all one tier" control arm: a plain --plan-file for llama-amp-quantize, no split allocation
        // the inventory comes from the model's tensors: a uniform assignment needs no usage, so a missing usage row can never drop a layer
        const fs::path tmp = amp::make_unique_tmp_path(fs::path(a.uniform_out));
        {
            std::ofstream o(tmp, std::ios::trunc);
            o << "# uniform " << t_uni.name << " control arm; layer inventory from the model, fingerprint " << model_hex << "\n";
            for (const auto & kv : inv.up) {
                o << "blk." << kv.first << ".ffn_up_exps.weight "   << plan_type_name(t_uni.t_up)   << "\n";
                o << "blk." << kv.first << ".ffn_down_exps.weight " << plan_type_name(t_uni.t_down) << "\n";
            }
            if (!o) { fprintf(stderr, "ERROR: cannot write %s\n", tmp.string().c_str()); return 2; }
        }
        if (!amp::atomic_replace_file(tmp, fs::path(a.uniform_out))) { fprintf(stderr, "ERROR: cannot replace %s\n", a.uniform_out.c_str()); return 2; }
        printf("[llama-m5-plan] wrote uniform %s plan-file %s: %zu layers, %.4f bits/weight\n", t_uni.name.c_str(), a.uniform_out.c_str(), inv.up.size(),
               8.0 * (double) amp::amp_m5_tier_expert_bytes(t_uni, shape) / (2.0 * (double) a.latent * (double) a.ff));
        if (a.out.empty()) return 0;
    }

    // ---- evidence: the .ampcal gives identity and the expected layer set -------------------------------------
    amp::AmpCalReader cal;
    if (!cal.open(a.cal, &err)) { fprintf(stderr, "ERROR: --cal: %s\n", err.c_str()); return 2; }
    const std::string cal_model_hex = amp::Sha256::to_hex(cal.meta().model_sha256);
    if (!a.model.empty() && model_hex != cal_model_hex) {
        fprintf(stderr, "ERROR: --model fingerprint %s differs from the model the .ampcal was taken from (%s): wrong model or wrong calibration\n", model_hex.c_str(), cal_model_hex.c_str());
        return 2;
    }
    std::map<int, int> exp_up, exp_down; // expected layers from the calibration's topology
    for (const auto & tr : cal.meta().topology.tensors) {
        if (tr.layer_idx < 0) continue;
        if (tr.name.find(".ffn_up_exps.weight") != std::string::npos)   exp_up[tr.layer_idx] += 1;
        if (tr.name.find(".ffn_down_exps.weight") != std::string::npos) exp_down[tr.layer_idx] += 1;
    }
    if (exp_up.empty()) { fprintf(stderr, "ERROR: the .ampcal topology lists no ffn_up_exps tensors (not a MoE calibration)\n"); return 2; }
    if (exp_up != exp_down) { fprintf(stderr, "ERROR: the .ampcal topology does not list ffn_up_exps and ffn_down_exps exactly once for the same layers\n"); return 2; }
    if (!a.model.empty() && inv.up != exp_up) {
        fprintf(stderr, "ERROR: the model has %zu routed-expert layers but the .ampcal topology has %zu: the calibration does not cover this model's layers\n", inv.up.size(), exp_up.size());
        return 2;
    }

    // ---- usage counts per layer ---------------------------------------------------------------------------
    // One source for all layers: a --counts trace must cover EVERY MoE layer (no per-layer mixing with calibration counts, which count a different
    // observation population), exactly once per (layer, expert).
    std::map<int, std::vector<double>> usage;
    std::string counts_hex;
    double expected_events = 0.0;                   // tokens x top-k per layer, 0 = not known
    std::string events_src = "not known";
    if (!a.counts.empty()) {
        for (const char * suf : { ".counts_all.tsv", ".counts_decode.tsv" }) {   // llama-m5-trace output: it must come from ONE committed generation
            const std::string sfx = suf;
            if (a.counts.size() > sfx.size() && a.counts.compare(a.counts.size() - sfx.size(), sfx.size(), sfx) == 0) {
                std::string merr;
                if (!m5_verify_manifest(a.counts.substr(0, a.counts.size() - sfx.size()), &merr)) { fprintf(stderr, "ERROR: --counts trace check: %s\n", merr.c_str()); return 2; }
            }
        }
        std::ifstream f(a.counts);
        if (!f) { fprintf(stderr, "ERROR: cannot read --counts '%s'\n", a.counts.c_str()); return 2; }
        std::string line;
        std::map<int, std::vector<uint8_t>> seen;   // exactly one explicit row per (layer, expert)
        int64_t h_tokens = 0, h_topk = 0, h_experts = 0, h_layers = 0;
        while (std::getline(f, line)) {
            if (line.empty()) continue;
            if (line[0] == '#') {                   // "# m5trace counts v2 phase all tokens N topk K experts E layers L"
                std::istringstream hs(line.substr(1));
                std::string w;
                while (hs >> w) {
                    long long x = 0;
                    if (w == "tokens" && (hs >> x)) h_tokens = x;
                    else if (w == "topk" && (hs >> x)) h_topk = x;
                    else if (w == "experts" && (hs >> x)) h_experts = x;
                    else if (w == "layers" && (hs >> x)) h_layers = x;
                }
                continue;
            }
            std::istringstream ss(line);
            long long l, e; double c;
            if (!(ss >> l >> e >> c) || e < 0 || e >= a.n_expert || !std::isfinite(c) || c < 0.0 || c != std::floor(c)) { fprintf(stderr, "ERROR: bad counts line '%s'\n", line.c_str()); return 2; }
            auto & v = usage[(int) l];
            auto & sn = seen[(int) l];
            if (v.empty()) { v.assign((size_t) a.n_expert, 0.0); sn.assign((size_t) a.n_expert, 0); }
            if (sn[(size_t) e]) { fprintf(stderr, "ERROR: --counts has more than one row for layer %lld expert %lld; exactly one count per expert is required (duplicates are not summed)\n", l, e); return 2; }
            sn[(size_t) e] = 1;
            v[(size_t) e] = c;
        }
        for (const auto & kv : seen) {
            int64_t missing = 0, first = -1;
            for (int64_t e = 0; e < a.n_expert; ++e) if (!kv.second[(size_t) e]) { ++missing; if (first < 0) first = e; }
            if (missing) { fprintf(stderr, "ERROR: --counts layer %d has no row for %lld of %lld experts (first missing: expert %lld); a missing expert is not a zero count\n", kv.first, (long long) missing, (long long) a.n_expert, (long long) first); return 2; }
        }
        if (h_experts && h_experts != a.n_expert) { fprintf(stderr, "ERROR: --counts header says %lld experts, --experts is %lld\n", (long long) h_experts, (long long) a.n_expert); return 2; }
        if (h_layers && h_layers != (int64_t) usage.size()) { fprintf(stderr, "ERROR: --counts header says %lld layers, the file has rows for %zu\n", (long long) h_layers, usage.size()); return 2; }
        if (a.tokens > 0 && h_tokens > 0 && a.tokens != h_tokens) { fprintf(stderr, "ERROR: --tokens %lld disagrees with the counts header (%lld)\n", (long long) a.tokens, (long long) h_tokens); return 2; }
        const int64_t tk = a.topk > 0 ? a.topk : h_topk, tn = a.tokens > 0 ? a.tokens : h_tokens;
        if (tk > 0 && tk > a.n_expert) { fprintf(stderr, "ERROR: top-k %lld exceeds the %lld experts per layer\n", (long long) tk, (long long) a.n_expert); return 2; }
        if (tn > 0) {   // an expert is selected at most once per token
            for (const auto & kv : usage) for (size_t e = 0; e < kv.second.size(); ++e)
                if (kv.second[e] > (double) tn) { fprintf(stderr, "ERROR: layer %d expert %zu has %.0f hits but only %lld tokens were routed (an expert is picked at most once per token)\n", kv.first, e, kv.second[e], (long long) tn); return 2; }
        }
        if (a.topk > 0 && h_topk > 0 && a.topk != h_topk) { fprintf(stderr, "ERROR: --topk %lld disagrees with the counts header (%lld)\n", (long long) a.topk, (long long) h_topk); return 2; }
        if (tk > 0 && tn > 0) { expected_events = (double) tk * (double) tn; events_src = "counts header / flags: tokens " + std::to_string((long long) tn) + " x top-k " + std::to_string((long long) tk); }
        std::string miss, extra;
        for (const auto & kv : exp_up) if (!usage.count(kv.first)) miss += " " + std::to_string(kv.first);
        for (const auto & kv : usage)  if (!exp_up.count(kv.first)) extra += " " + std::to_string(kv.first);
        if (!miss.empty() || !extra.empty()) {
            fprintf(stderr, "ERROR: --counts does not cover the model's MoE layers: missing layers [%s ], layers not in the model [%s ]. Re-trace with every layer observed; counts are never mixed with the calibration's own counts\n",
                    miss.c_str(), extra.c_str());
            return 2;
        }
        counts_hex = file_sha_hex(a.counts);
        if (counts_hex.empty()) { fprintf(stderr, "ERROR: cannot hash --counts '%s'\n", a.counts.c_str()); return 2; }
    } else {
        if (a.topk > a.n_expert) { fprintf(stderr, "ERROR: --topk %lld exceeds the %lld experts per layer\n", (long long) a.topk, (long long) a.n_expert); return 2; }
        if (a.counts.empty() && a.topk > 0 && cal.meta().n_tokens_cal > 0) {   // [ENCFIX-A] expected events per layer from the calibration
            expected_events = (double) a.topk * (double) cal.meta().n_tokens_cal;
            events_src = ".ampcal tokens " + std::to_string((unsigned long long) cal.meta().n_tokens_cal) + " x top-k " + std::to_string((long long) a.topk);
        }
        for (const auto & kv : exp_up) {
            const std::string tn = [&]() { for (const auto & tr : cal.meta().topology.tensors) if (tr.layer_idx == kv.first && tr.name.find(".ffn_up_exps.weight") != std::string::npos) return tr.name; return std::string(); }();
            amp::AmpHessGroupData hg;
            const uint32_t gid = cal.find_group_for_tensor(tn);
            if (gid == UINT32_MAX || !cal.load_hess_group(gid, hg, &err) || hg.n_experts != a.n_expert) {
                fprintf(stderr, "ERROR: no per-expert group for %s in the .ampcal (%s)\n", tn.c_str(), err.c_str());
                return 2;
            }
            if (hg.raw_counts_substituted) {   // [ENCFIX-A] Kish n_eff copies are not routing popularity
                fprintf(stderr, "%s '%s': this .ampcal (v%u) has no measured raw routing counts, only Kish n_eff copies; usage ranking from it is not routing popularity%s\n",
                        a.allow_low_conf ? "WARNING *** LOW CONFIDENCE RANKING ***" : "ERROR:", tn.c_str(), (unsigned) cal.version(), a.allow_low_conf ? "" : " (recalibrate, or pass --allow-low-confidence-ranking)");
                if (!a.allow_low_conf) return 2;
            }
            const auto & cnt = !hg.raw_expert_counts.empty() ? hg.raw_expert_counts : hg.expert_counts;
            std::vector<double> v((size_t) a.n_expert, 0.0);
            for (int64_t e = 0; e < a.n_expert && (size_t) e < cnt.size(); ++e) v[(size_t) e] = (double) cnt[(size_t) e];
            usage[kv.first] = std::move(v);
        }
    }

    // ---- sensitivity: measured probes for BOTH expert projections of every layer, or an explicit flat objective ----
    std::map<int, double> sens;
    if (a.no_sens) {
        printf("[llama-m5-plan] WARNING: --no-sens: the objective uses FLAT layer sensitivity (1.0), not measured probes\n");
    } else {
        std::map<int, std::set<std::string>> got; // layer -> measured projections
        for (const auto & pr : cal.meta().probes) {
            if (!pr.is_measured || pr.layer_idx < 0 || !(pr.delta_kld > 0.0) || !std::isfinite(pr.delta_kld)) continue;
            const bool up = pr.tensor_name.find(".ffn_up_exps.weight") != std::string::npos, dn = pr.tensor_name.find(".ffn_down_exps.weight") != std::string::npos;
            if (!up && !dn) continue;
            if (got[pr.layer_idx].insert(up ? "up" : "down").second) sens[pr.layer_idx] += pr.delta_kld;
        }
        std::string bad;
        for (const auto & kv : exp_up) {
            const auto it = got.find(kv.first);
            const bool up = it != got.end() && it->second.count("up"), dn = it != got.end() && it->second.count("down");
            printf("[llama-m5-plan] sensitivity coverage layer %2d: up probe %s, down probe %s\n", kv.first, up ? "measured" : "MISSING", dn ? "measured" : "MISSING");
            if (!up || !dn) bad += " " + std::to_string(kv.first);
        }
        if (!bad.empty()) {
            fprintf(stderr, "ERROR: layers [%s ] lack a measured probe for ffn_up_exps and/or ffn_down_exps in the .ampcal. A missing layer would silently get sensitivity 1.0 and a half-measured layer "
                            "would count half as much as a fully measured one. Re-run llama-amp-cal with probes (--probe-file) covering every expert tensor, or pass --no-sens to plan on flat sensitivity (printed loudly).\n", bad.c_str());
            return 2;
        }
    }
    {
        // usage must rank the experts in every layer; per-layer stats are printed either way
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
    {   // total routed events per layer must be tokens x top-k; without a known expectation the counts cannot be vouched for
        int n_ev_bad = 0;
        for (const auto & kv : usage) {
            if (a.out.empty()) break; // uniform control plan only: no ranking happens, nothing to vouch for
            double tot = 0.0; for (double x : kv.second) tot += x;
            std::string why;
            if (!amp::amp_routed_events_match(tot, expected_events, a.events_tol, &why)) {
                ++n_ev_bad;
                fprintf(stderr, "%s layer %d: %s (%s)\n", a.allow_low_conf ? "WARNING *** LOW CONFIDENCE RANKING ***" : "ERROR:", kv.first, why.c_str(), events_src.c_str());
            }
        }
        if (n_ev_bad && !a.allow_low_conf) {
            fprintf(stderr, "ERROR: %d layer(s) have routed-event totals that do not match tokens x top-k (give --topk and the token count, or fix the trace; --allow-low-confidence-ranking overrides)\n", n_ev_bad);
            return 2;
        }
        if (!n_ev_bad && !a.out.empty()) printf("[llama-m5-plan] routed events per layer match tokens x top-k (%s, tolerance %.3g)\n", events_src.c_str(), a.events_tol);
    }
    double sens_mean = 0.0; int n_s = 0;
    for (auto & kv : sens) { sens_mean += kv.second; ++n_s; }
    sens_mean = n_s ? sens_mean / n_s : 1.0;

    // ---- error table ---------------------------------------------------------------------------------------
    // rows: layer expert tier rel_mse matrix ...; exactly one 'up' and one 'down' row per expert for every NON-native tier of the plan. A native tier (mx4)
    // is the source's own bytes: error 0, rows for it are ignored. A supplied table that does not cover every expert is an error unless
    // --err-synthetic-fallback is given (then the gaps use the power law, and the count is printed).
    struct ErrAcc { double up = 0.0, down = 0.0; int n_up = 0, n_down = 0; };
    std::map<std::pair<int, int>, ErrAcc> hot_err, cold_err; // (layer, expert)
    std::string err_hex;
    const bool need_hot = !t_hot.native, need_cold = !t_cold.native;
    if (!a.err_table.empty()) {
        std::ifstream f(a.err_table);
        if (!f) { fprintf(stderr, "ERROR: cannot read --err-table '%s'\n", a.err_table.c_str()); return 2; }
        std::string line, tbl_model;
        while (std::getline(f, line)) {
            if (line.empty()) continue;
            if (line[0] == '#') {
                std::istringstream hs(line.substr(1)); std::string k, v; hs >> k >> v;
                if (k == "model_fingerprint") tbl_model = v;
                continue;
            }
            std::istringstream ss(line);
            long long l, e; std::string tier, mat; double r;
            if (!(ss >> l >> e >> tier >> r >> mat) || (mat != "up" && mat != "down") || !std::isfinite(r) || r < 0.0) { fprintf(stderr, "ERROR: bad err-table line '%s' (need: layer expert tier rel_mse up|down ...)\n", line.c_str()); return 2; }
            if (!exp_up.count((int) l) || e < 0 || e >= a.n_expert) { fprintf(stderr, "ERROR: err-table row for layer %lld expert %lld is outside the model\n", l, e); return 2; }
            for (int which = 0; which < 2; ++which) {
                const amp::AmpM5Tier & tt = which == 0 ? t_hot : t_cold;
                if (tier != tt.name || tt.native) continue;
                ErrAcc & acc = (which == 0 ? hot_err : cold_err)[{ (int) l, (int) e }];
                if (mat == "up") { acc.up = r; acc.n_up += 1; } else { acc.down = r; acc.n_down += 1; }
            }
        }
        if (tbl_model.empty() || tbl_model != cal_model_hex) {
            fprintf(stderr, "ERROR: --err-table '%s' %s (the .ampcal's model is %s). Re-run llama-m5-scan on this model; a table that is not bound to the source weights is not evidence.\n", a.err_table.c_str(),
                    tbl_model.empty() ? "has no '# model_fingerprint' header" : ("was made from model " + tbl_model).c_str(), cal_model_hex.c_str());
            if (!a.err_synthetic) return 2;
            printf("[llama-m5-plan] WARNING: --err-synthetic-fallback: using the error table although it is not bound to this model\n");
        }
        err_hex = file_sha_hex(a.err_table);
    } else if ((need_hot || need_cold) && !a.err_synthetic) {
        fprintf(stderr, "ERROR: tier(s) %s%s%s are not native but no --err-table was given: the objective would use the nominal-bit power law for every expert. Run llama-m5-scan "
                        "(--mode proxy for the AI+ tiers, --mode nvfp4 for nv4) or pass --err-synthetic-fallback to accept the estimate.\n",
                need_hot ? t_hot.name.c_str() : "", (need_hot && need_cold) ? ", " : "", need_cold ? t_cold.name.c_str() : "");
        return 2;
    }
    {
        // completeness: every expert of every layer, one row per matrix, for each non-native tier
        uint64_t gaps = 0, dups = 0; std::string first;
        for (int which = 0; which < 2; ++which) {
            if (a.err_table.empty() || !(which == 0 ? need_hot : need_cold)) continue;
            const auto & m = which == 0 ? hot_err : cold_err;
            for (const auto & kv : exp_up) for (int64_t e = 0; e < a.n_expert; ++e) {
                const auto it = m.find({ kv.first, (int) e });
                const bool ok = it != m.end() && it->second.n_up == 1 && it->second.n_down == 1;
                if (ok) continue;
                if (it != m.end() && (it->second.n_up > 1 || it->second.n_down > 1)) ++dups; else ++gaps;
                if (first.empty()) first = std::string(which == 0 ? t_hot.name : t_cold.name) + " layer " + std::to_string(kv.first) + " expert " + std::to_string(e);
            }
        }
        if (gaps || dups) {
            fprintf(stderr, "%s: --err-table is incomplete for the plan's tiers: %llu experts without exactly one up and one down row, %llu with duplicate rows (first: %s)%s\n",
                    a.err_synthetic ? "WARNING" : "ERROR", (unsigned long long) gaps, (unsigned long long) dups, first.c_str(),
                    a.err_synthetic ? "; --err-synthetic-fallback: those experts use the power-law default" : ". Re-run llama-m5-scan to completion, or pass --err-synthetic-fallback");
            if (!a.err_synthetic) return 2;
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
            if (h != hot_err.end() && h->second.n_up == 1 && h->second.n_down == 1)  { L.err_hot[(size_t) e]  = 0.5 * (h->second.up + h->second.down); ++n_err_hot; }
            auto c = cold_err.find({ kv.first, (int) e });
            if (c != cold_err.end() && c->second.n_up == 1 && c->second.n_down == 1) { L.err_cold[(size_t) e] = 0.5 * (c->second.up + c->second.down); ++n_err_cold; }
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

    if (!a.budget_file.empty()) {
        // the expert bytes the protected non-expert tensors leave (llama-amp-quantize --m5-budget-only): a plan that does not fit would only fail later in the encode
        uint64_t room = 0;
        if (!read_budget_file(a.budget_file, room, &err)) { fprintf(stderr, "ERROR: %s\n", err.c_str()); return 2; }
        if (a.expert_bytes == 0 && a.expert_bits <= 0.0) opt.budget_bytes = room;
        printf("[llama-m5-plan] budget file %s: expert bytes left after the protected non-expert tensors = %llu B (%.3f GiB)\n", a.budget_file.c_str(),
               (unsigned long long) room, (double) room / 1073741824.0);
        if (opt.budget_bytes > room) {
            fprintf(stderr, "ERROR: INFEASIBLE: the requested expert budget %llu B (%.3f GiB, %.4f bits/weight) is larger than the %llu B (%.3f GiB) the protected non-expert tensors leave "
                            "(shortfall %.3f GiB). Lower --expert-bits/--expert-bytes or the non-expert protection; --force-plan style overrides do not exist here.\n",
                    (unsigned long long) opt.budget_bytes, (double) opt.budget_bytes / 1073741824.0,
                    8.0 * (double) opt.budget_bytes / (2.0 * (double) a.latent * (double) a.ff * (double) n_experts_total),
                    (unsigned long long) room, (double) room / 1073741824.0, ((double) opt.budget_bytes - (double) room) / 1073741824.0);
            return 2;
        }
    }

    amp::AmpM5Plan plan, whole;
    if (!amp::amp_m5_plan_experts(layers, opt, plan, &err)) { fprintf(stderr, "ERROR: %s\n", err.c_str()); return 2; }
    plan.tier_hot = t_hot.name; plan.tier_cold = t_cold.name;
    plan.ev_model = cal_model_hex; plan.ev_cal = amp::Sha256::to_hex(cal.meta_toc_sha256());
    plan.ev_counts = counts_hex; plan.ev_err = err_hex;
    {
        char pol[256];
        std::snprintf(pol, sizeof(pol), "hot_step=%d min_hot=%d min_cold=%d sens=%s err=%s budget_bytes=%llu", a.hot_step, a.min_hot, a.min_cold,
                      a.no_sens ? "flat" : "measured", a.err_table.empty() ? "synthetic" : (a.err_synthetic ? "table+synthetic-gaps" : "table"), (unsigned long long) opt.budget_bytes);
        plan.ev_policy = pol;
    }
    {   // evidence at the cutoff the planner actually chose: do equal-score experts straddle it? (ID order would then pick the cold ones)
        int n_tie_bad = 0;
        for (size_t i = 0; i < layers.size(); ++i) {
            std::vector<double> gain((size_t) a.n_expert);
            for (int64_t e = 0; e < a.n_expert; ++e)
                gain[(size_t) e] = layers[i].usage[(size_t) e] * layers[i].sens * (layers[i].err_cold[(size_t) e] - layers[i].err_hot[(size_t) e]);
            for (double & x : gain) if (x < 0.0) x = 0.0;
            amp::AmpRankEvidence ev; std::string why;
            const bool ok = amp::amp_expert_ranking_evidence(gain, plan.layers[i].n_hot, ev, &why, a.max_cutoff_tie);
            printf("[llama-m5-plan] cutoff layer %2d: hot %lld, zero-hit experts %lld, ties across the cutoff %lld (%lld hot / %lld cold by ID)%s%s\n", layers[i].layer_idx,
                   (long long) plan.layers[i].n_hot, (long long) ev.n_zero, (long long) ev.tie_size, (long long) ev.tie_in_hot, (long long) ev.tie_in_cold, ok ? "" : "  INSUFFICIENT: ", ok ? "" : why.c_str());
            if (!ok) ++n_tie_bad;
        }
        if (n_tie_bad) {
            if (!a.allow_low_conf) {
                fprintf(stderr, "ERROR: %d layer(s) have too little evidence at the hot/cold cutoff (the split would follow expert-ID order). Calibrate/trace more tokens. No plan written; --allow-low-confidence-ranking overrides.\n", n_tie_bad);
                return 2;
            }
            fprintf(stderr, "WARNING *** LOW CONFIDENCE RANKING *** %d layer(s): hot/cold membership among tied experts is decided by expert ID; --allow-low-confidence-ranking given\n", n_tie_bad);
        }
    }
    const bool have_whole = amp::amp_m5_plan_whole_layer(layers, opt, whole, nullptr);
    if (!amp::amp_m5_write_plan(a.out, plan, a.latent, a.ff, &err)) { fprintf(stderr, "ERROR: %s\n", err.c_str()); return 2; }

    // ---- report --------------------------------------------------------------------------------------------
    printf("[llama-m5-plan] %zu MoE layers x %lld experts | hot=%s (%llu B/expert) cold=%s (%llu B/expert)\n", layers.size(), (long long) a.n_expert,
           t_hot.name.c_str(), (unsigned long long) opt.bytes_hot, t_cold.name.c_str(), (unsigned long long) opt.bytes_cold);
    printf("[llama-m5-plan] budget %.3f GiB, plan %.3f GiB (slack %llu B < one step %llu B) | avg %.4f bits/weight\n",
           (double) opt.budget_bytes / 1073741824.0, (double) plan.bytes / 1073741824.0, (unsigned long long) (opt.budget_bytes - plan.bytes),
           (unsigned long long) ((uint64_t) opt.hot_step * (opt.bytes_hot - opt.bytes_cold)),
           8.0 * (double) plan.bytes / (2.0 * (double) a.latent * (double) a.ff * (double) n_experts_total));
    printf("[llama-m5-plan] inputs: counts from %s, sensitivity %s, err experts hot=%llu cold=%llu of %llu each (native tiers: exact 0; the rest, if any, use the power-law default)\n",
           a.counts.empty() ? "the .ampcal" : "the trace", sens.empty() ? "flat (1.0, --no-sens)" : "from probes",
           (unsigned long long) n_err_hot, (unsigned long long) n_err_cold, (unsigned long long) n_experts_total);
    printf("[llama-m5-plan] bound to: model %s cal %s counts %s err %s\n", plan.ev_model.c_str(), plan.ev_cal.c_str(), plan.ev_counts.empty() ? "none" : plan.ev_counts.c_str(),
           plan.ev_err.empty() ? "none" : plan.ev_err.c_str());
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
