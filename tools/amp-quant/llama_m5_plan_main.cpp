// llama-m5-plan: build the per-expert hot/cold plan for one NemoChonk file.
//
// usage counts : --counts trace_counts.tsv (from llama-m5-trace, layer expert count)  or  --cal model.ampcal (raw routing counts)
// sensitivity  : per-layer, from the .ampcal probe records (KLD per unit noise on that layer's routed experts); 1.0 without --cal
// error        : --err-table scan.tsv (llama-m5-scan rows: layer expert tier rel_mse) or the power-law default
// rel_mse(bits) = 2^(-1.74 * bits); a native tier (mx4) has error 0 because its bytes are the source
// budget       : --expert-bits B (average bits per expert weight, block overhead included) or --expert-bytes N
//
// Every layer keeps both groups; the hot count varies by layer in whole --hot-step units. See amp_m5_alloc.h.
//
// Missing or degraded evidence is a hard error: --cal is required (identity + expected layer set), a --counts file must cover every
// MoE layer exactly once, every layer needs measured up AND down probes unless --no-sens is given, a supplied --err-table must hold exactly one up and one
// down row per expert for each non-native tier (and carry the model fingerprint header llama-m5-scan writes), and the plan records fingerprints of
// everything it was made from (M5PLAN 2). Overrides are explicit flags that print a loud line: --no-sens, --err-synthetic-fallback.

#include "amp_cal_format.h"
#include "amp_m5_alloc.h"
#include "amp_m5_tiers.h"
#include "amp_mckp_alloc.h"
#include "amp_portability.h"
#include "ggml.h"
#include "gguf.h"
#include "../m5/m5_gate.h"
#include "../../src/llama-hparams.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

struct Args {
    std::string cal, counts, counts_out, err_table, out, uniform_out, uniform_tier, model, budget_file;
    bool err_synthetic = false;
    std::string hot = "mx4", cold = "aif25";
    int64_t latent = 768, ff = 4096, n_expert = 512;
    double  expert_bits = 0.0;
    uint64_t expert_bytes = 0;
    int hot_step = 32, min_hot = 32, min_cold = 32;
    bool no_sens = false;
    bool allow_flat_sens = false;
    // Legacy pure-byte / raw-gain defaults (PCIe cost model and layer-norm ranking are explicit opt-ins)
    bool   experimental_pcie = false; // required to enable --pcie-cost-weight > 0 or --max-pcie-growth > 0
    double pcie_cost_weight  = 0.0;   // 0 = legacy pure-byte mode (default)
    double cache_gib         = 0.0;   // required (>0) whenever PCIe cost modeling is enabled
    double max_pcie_growth   = 0.0;   // >0 = cap fractional PCIe miss-byte growth over baseline
    double min_gain_per_cost = 0.0;   // >0 = stop promoting below hurdle
    double gate_sq_weight    = 0.0;   // [0,1] blend of AMPCAL v4 gate^2 mass
    double up_err_weight     = 0.5;
    double down_err_weight   = 0.5;
    bool   rank_raw          = true;  // default true => legacy raw usage * sens * err ranking; --rank-layer-norm opts in
    bool   allow_exp_formats = false; // default false => block experimental/deprecated formats
    bool   allow_aif35_exp   = false; // default false => guard AIF35 off expert-cached routed experts
    // ranking evidence 
    int64_t topk = 0;               // experts used per token; with --tokens (or a counts header, or the .ampcal token count) gives the expected routed events
    int64_t tokens = 0;             // tokens behind a header-less --counts file
    double  events_tol = 0.01;      // allowed relative gap between routed events and tokens x top-k
    int64_t max_cutoff_tie = 8;     // largest equal-score population allowed across the hot/cold cutoff
    bool    allow_low_conf = false; // --allow-low-confidence-ranking
    bool    allow_degraded_cal = false; // --allow-degraded-cal
};

void usage() {
    printf("llama-m5-plan (--counts counts.tsv | --cal model.ampcal) --out plan.m5plan --hot mx4 --cold aif25\n"
           "   or, for the all-one-tier control arm only: --uniform-tier aif25 --uniform-plan-out file   (no --out, no budget, no split)\n"
           "   or, to dump routing counts only: --cal model.ampcal --counts-out counts.tsv  (or --counts in.tsv --counts-out out.tsv)\n"
           "              (--expert-bits 3.26 | --expert-bytes N) [--err-table scan.tsv] [--hot-step 32] [--min-hot 32] [--min-cold 32]\n"
           "              [--latent 768 --ff 4096 --experts 512] [--allow-flat-sens | --no-sens] [--uniform-plan-out f --uniform-tier aif25]\n"
           "              [-m model.gguf]  (uniform arm: the layer inventory comes from the model; split plans: checked against the .ampcal's model fingerprint)\n"
           "              [--budget-file f]  (from llama-amp-quantize --m5-budget-only: the expert bytes the protected non-expert tensors leave; a larger request fails)\n"
           "              [--err-synthetic-fallback]  (EXPLICIT: experts missing from the error table, or no table, use the power-law default)\n"
           "ranking/opts: [--rank-raw | --rank-layer-norm] (default: raw) [--gate-sq-weight B] [--up-err-weight 0.5 --down-err-weight 0.5] [--min-gain-per-cost H]\n"
           "experimental: [--experimental-pcie --cache-gib G --pcie-cost-weight W [--max-pcie-growth F]]  (opt-in; requires explicit --cache-gib and --topk)\n"
           "              [--allow-exp-formats] [--allow-aif35-experts]\n"
           "evidence:     --topk K (experts used per token; required with --cal, with a header-less --counts, and to check a trace header)  --tokens N (header-less --counts)\n"
           "              [--events-tol 0.01] [--max-cutoff-tie 8] [--allow-low-confidence-ranking] [--allow-degraded-cal]   counts must have exactly one row per expert per layer\n"
           "tiers: %s\n", amp::amp_m5_tier_names().c_str());
}

bool parse(int argc, char ** argv, Args & a) {
    for (int i = 1; i < argc; ++i) {
        const std::string k = argv[i];
        auto nx = [&]() -> const char * { return (i + 1 < argc) ? argv[++i] : nullptr; };
        const char * v = nullptr;
        if (k == "--no-sens") { a.no_sens = true; continue; }
        if (k == "--allow-flat-sens") { a.allow_flat_sens = true; continue; }
        if (k == "--rank-raw") { a.rank_raw = true; continue; }
        if (k == "--rank-layer-norm") { a.rank_raw = false; continue; }
        if (k == "--experimental-pcie") { a.experimental_pcie = true; continue; }
        if (k == "--allow-exp-formats") { a.allow_exp_formats = true; continue; }
        if (k == "--allow-aif35-experts") { a.allow_aif35_exp = true; continue; }
        if (k == "--err-synthetic-fallback") { a.err_synthetic = true; continue; }
        if (k == "--allow-low-confidence-ranking") { a.allow_low_conf = true; continue; }
        if (k == "--allow-degraded-cal") { a.allow_degraded_cal = true; continue; }
        if (!(v = nx())) return false;
        auto parse_double = [](const char * s, double & out) -> bool {
            if (!s || !s[0] || std::isspace((unsigned char) s[0])) return false;
            errno = 0;
            char * endp = nullptr;
            const double val = std::strtod(s, &endp);
            if (!endp || endp == s || *endp != '\0' || errno == ERANGE || !std::isfinite(val)) return false;
            out = val;
            return true;
        };
        auto parse_i64 = [](const char * s, int64_t & out) -> bool {
            if (!s || !s[0] || std::isspace((unsigned char) s[0])) return false;
            errno = 0;
            char * endp = nullptr;
            const long long val = std::strtoll(s, &endp, 10);
            if (!endp || endp == s || *endp != '\0' || errno == ERANGE) return false;
            out = (int64_t) val;
            return true;
        };
        auto parse_int = [&](const char * s, int & out) -> bool {
            int64_t v64 = 0;
            if (!parse_i64(s, v64) || v64 < std::numeric_limits<int>::min() || v64 > std::numeric_limits<int>::max()) return false;
            out = (int) v64;
            return true;
        };
        auto parse_u64 = [](const char * s, uint64_t & out) -> bool {
            if (!s || !s[0] || std::isspace((unsigned char) s[0]) || s[0] == '-' || s[0] == '+') return false;
            errno = 0;
            char * endp = nullptr;
            const unsigned long long val = std::strtoull(s, &endp, 10);
            if (!endp || endp == s || *endp != '\0' || errno == ERANGE) return false;
            out = (uint64_t) val;
            return true;
        };
        if      (k == "--cal")                a.cal = v;
        else if (k == "--counts")             a.counts = v;
        else if (k == "--counts-out")         a.counts_out = v;
        else if (k == "-m" || k == "--model") a.model = v;
        else if (k == "--budget-file")        a.budget_file = v;
        else if (k == "--err-table")          a.err_table = v;
        else if (k == "--out")                a.out = v;
        else if (k == "--hot")                a.hot = v;
        else if (k == "--cold")               a.cold = v;
        else if (k == "--uniform-plan-out")   a.uniform_out = v;
        else if (k == "--uniform-tier")       a.uniform_tier = v;
        else if (k == "--latent")             { if (!parse_i64(v, a.latent))              return false; }
        else if (k == "--ff")                 { if (!parse_i64(v, a.ff))                  return false; }
        else if (k == "--experts")            { if (!parse_i64(v, a.n_expert))            return false; }
        else if (k == "--expert-bits")        { if (!parse_double(v, a.expert_bits))      return false; }
        else if (k == "--expert-bytes")       { if (!parse_u64(v, a.expert_bytes))        return false; }
        else if (k == "--hot-step")           { if (!parse_int(v, a.hot_step))            return false; }
        else if (k == "--min-hot")            { if (!parse_int(v, a.min_hot))             return false; }
        else if (k == "--min-cold")           { if (!parse_int(v, a.min_cold))            return false; }
        else if (k == "--topk")               { if (!parse_i64(v, a.topk))                return false; }
        else if (k == "--tokens")             { if (!parse_i64(v, a.tokens))              return false; }
        else if (k == "--events-tol")         { if (!parse_double(v, a.events_tol))       return false; }
        else if (k == "--max-cutoff-tie")     { if (!parse_i64(v, a.max_cutoff_tie))      return false; }
        else if (k == "--pcie-cost-weight")   { if (!parse_double(v, a.pcie_cost_weight))  return false; }
        else if (k == "--cache-gib")          { if (!parse_double(v, a.cache_gib))         return false; }
        else if (k == "--max-pcie-growth")    { if (!parse_double(v, a.max_pcie_growth))   return false; }
        else if (k == "--min-gain-per-cost")  { if (!parse_double(v, a.min_gain_per_cost)) return false; }
        else if (k == "--gate-sq-weight")     { if (!parse_double(v, a.gate_sq_weight))    return false; }
        else if (k == "--up-err-weight")      { if (!parse_double(v, a.up_err_weight))     return false; }
        else if (k == "--down-err-weight")    { if (!parse_double(v, a.down_err_weight))   return false; }
        else return false;
    }
    const double err_w_sum = a.up_err_weight + a.down_err_weight;
    const double max_cache_gib = 8.0e9; // ~8e9 GiB (~8.5e18 B), safely inside int64_t / llround representable range
    auto bad_nonneg = [](double x) -> bool { return !std::isfinite(x) || x < 0.0 || std::signbit(x); };
    if (a.latent <= 0 || a.ff <= 0 || a.n_expert < 2 || a.n_expert > 32767 ||
        a.topk < 0 || a.tokens < 0 || a.max_cutoff_tie < 0 ||
        bad_nonneg(a.expert_bits) || bad_nonneg(a.events_tol) ||
        bad_nonneg(a.pcie_cost_weight) ||
        bad_nonneg(a.cache_gib) || a.cache_gib > max_cache_gib ||
        (a.cache_gib > 0.0 && a.cache_gib * 1073741824.0 < 1.0) ||
        bad_nonneg(a.max_pcie_growth) ||
        bad_nonneg(a.min_gain_per_cost) ||
        bad_nonneg(a.gate_sq_weight) || a.gate_sq_weight > 1.0 ||
        bad_nonneg(a.up_err_weight) || bad_nonneg(a.down_err_weight) ||
        !std::isfinite(err_w_sum) || !(err_w_sum > 0.0)) {
        return false;
    }
    // --out (split plan) needs --cal (identity + expected layer set) and a budget (--expert-bits, --expert-bytes or --budget-file);
    // --uniform-plan-out alone (the all-one-tier control) needs the model (layer inventory) and neither a budget nor a split;
    // --counts-out alone dumps the routing counts from --cal or --counts.
    const bool want_split = !a.out.empty();
    if (!a.counts_out.empty() && a.out.empty() && a.uniform_out.empty()) {
        return !a.cal.empty() || !a.counts.empty();
    }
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


struct Inventory { std::string arch; std::map<int, int> up, down; int64_t K = 0, M = 0, E = 0; }; // arch + layer -> number of up/down expert tensors; shape of the up matrix

// Layer inventory of the routed expert tensors straight from the GGUF header (no data read).
bool read_inventory(const std::string & path, Inventory & inv, std::string * err) {
    struct gguf_init_params gp = { /*no_alloc=*/true, nullptr };
    struct ggml_context * mc = nullptr;
    gp.ctx = &mc;
    struct gguf_context * gf = gguf_init_from_file(path.c_str(), gp);
    if (!gf) { if (err) *err = "cannot read GGUF '" + path + "'"; return false; }
    bool ok = true;
    // Trunk inventory: trailing NextN/MTP blocks are not planned (calibration and trace cover the trunk; the encoder keeps those
    // experts native with --mtp-experts-native). Same rule as amp_mtp_routed_expert_tensors in the encoder.
    uint32_t n_blocks = 0, n_nextn = 0;
    {
        const int64_t ka = gguf_find_key(gf, "general.architecture");
        if (ka >= 0 && gguf_get_kv_type(gf, ka) == GGUF_TYPE_STRING) {
            const std::string arch = gguf_get_val_str(gf, ka);
            inv.arch = arch;
            auto u32 = [&](const std::string & key) -> uint32_t {
                const int64_t k = gguf_find_key(gf, key.c_str());
                if (k < 0) return 0;
                switch (gguf_get_kv_type(gf, k)) {
                    case GGUF_TYPE_UINT32: return gguf_get_val_u32(gf, k);
                    case GGUF_TYPE_INT32:  return gguf_get_val_i32(gf, k) > 0 ? (uint32_t) gguf_get_val_i32(gf, k) : 0u;
                    default: return 0;
                }
            };
            n_blocks = u32(arch + ".block_count"); n_nextn = u32(arch + ".nextn_predict_layers");
        }
    }
    std::set<int> mtp_layers_skipped;
    for (int64_t i = 0; i < gguf_get_n_tensors(gf); ++i) {
        const char * n = gguf_get_tensor_name(gf, i);
        const std::string name = n;
        const bool up = name.find(".ffn_up_exps.weight") != std::string::npos, dn = name.find(".ffn_down_exps.weight") != std::string::npos;
        if (!up && !dn) continue;
        const int layer = amp::amp_parse_layer_idx(name);
        if (layer >= 0 && n_nextn > 0 && n_blocks > n_nextn && (uint32_t) layer >= n_blocks - n_nextn) { mtp_layers_skipped.insert(layer); continue; }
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
    if (!mtp_layers_skipped.empty()) printf("[llama-m5-plan] %zu trailing NextN/MTP routed layer(s) are not part of the trunk inventory (the encoder keeps them native with --mtp-experts-native)\n", mtp_layers_skipped.size());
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
    auto strict_u64 = [](const std::string & s, uint64_t & out) -> bool {
        if (s.empty() || std::isspace((unsigned char) s[0]) || s[0] == '-' || s[0] == '+') return false;
        errno = 0;
        char * endp = nullptr;
        const unsigned long long val = std::strtoull(s.c_str(), &endp, 10);
        if (!endp || endp == s.c_str() || *endp != '\0' || errno == ERANGE) return false;
        out = (uint64_t) val;
        return true;
    };
    bool have = false;
    while (std::getline(f, line)) {
        std::istringstream ss(line); std::string k, val_s, extra;
        if ((ss >> k) && k == "expert_bytes_max") {
            uint64_t v = 0;
            if (!(ss >> val_s) || (ss >> extra) || !strict_u64(val_s, v)) {
                if (err) *err = "'" + path + "' has invalid expert_bytes_max value '" + val_s + "'";
                return false;
            }
            expert_bytes_max = v;
            have = true;
        }
    }
    if (!have) { if (err) *err = "'" + path + "' has no expert_bytes_max"; return false; }
    return true;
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
        for (const std::string * in : { &a.cal, &a.counts, &a.err_table, &a.model, &a.budget_file, &a.out, &a.uniform_out, &a.counts_out }) {
            if (o == in) continue;
            if (paths_alias(*o, *in)) { fprintf(stderr, "ERROR: output '%s' aliases an input or another output ('%s')\n", o->c_str(), in->c_str()); return 2; }
        }
    }

    const bool want_m5_plan = !a.out.empty() || !a.uniform_out.empty();
    // identity of the model + (for the control arm and for a cross-check) its layer inventory
    Inventory inv;
    std::string model_hex;
    if (!a.model.empty()) {
        std::array<uint8_t, 32> mfp{}; uint64_t msz = 0;
        if (!amp::fingerprint_gguf_header(a.model, mfp, msz)) { fprintf(stderr, "ERROR: cannot fingerprint --model '%s'\n", a.model.c_str()); return 2; }
        model_hex = amp::Sha256::to_hex(mfp);
        if (!read_inventory(a.model, inv, &err)) { fprintf(stderr, "ERROR: --model: %s\n", err.c_str()); return 2; }
        if (want_m5_plan && inv.arch != "nemochonk") {
            fprintf(stderr, "ERROR: llama-m5-plan supports 'nemochonk' models only (got general.architecture='%s')\n",
                    inv.arch.empty() ? "<missing>" : inv.arch.c_str());
            return 2;
        }
        if ((a.latent != inv.K || a.ff != inv.M || a.n_expert != inv.E)) {
            printf("[llama-m5-plan] shape taken from the model: latent %lld ff %lld experts %lld (flags said %lld %lld %lld)\n", (long long) inv.K, (long long) inv.M,
                   (long long) inv.E, (long long) a.latent, (long long) a.ff, (long long) a.n_expert);
            a.latent = inv.K; a.ff = inv.M; a.n_expert = inv.E;
        }
    }
    amp::AmpM5Tier t_hot, t_cold;
    amp::AmpM5ExpertShape shape; shape.latent = a.latent; shape.ff = a.ff; shape.n_expert = a.n_expert;
    auto check_tier_policy = [&](const amp::AmpM5Tier & t, const char * flag_label) -> bool {
        std::string perr;
        const std::string tier_arch = !inv.arch.empty() ? inv.arch : "nemochonk";
        if (!amp::amp_m5_check_tier_policy(t, shape, tier_arch, a.allow_exp_formats, a.allow_aif35_exp, &perr)) {
            fprintf(stderr, "ERROR: %s %s\n", flag_label, perr.c_str());
            return false;
        }
        return true;
    };
    if (!a.out.empty() &&
        (!amp::amp_m5_find_tier(a.hot, t_hot, &err) || !amp::amp_m5_find_tier(a.cold, t_cold, &err) ||
         !amp::amp_m5_validate_tier(t_hot, shape, &err) || !amp::amp_m5_validate_tier(t_cold, shape, &err))) {
        fprintf(stderr, "ERROR: %s\n", err.c_str());
        return 2;
    }
    if (!a.out.empty() && (!check_tier_policy(t_hot, "--hot") || !check_tier_policy(t_cold, "--cold"))) {
        return 2;
    }
    amp::AmpM5Tier t_uni;
    if (!a.uniform_out.empty() && (!amp::amp_m5_find_tier(a.uniform_tier, t_uni, &err) || !amp::amp_m5_validate_tier(t_uni, shape, &err))) {
        fprintf(stderr, "ERROR: %s\n", err.c_str());
        return 2;
    }
    if (!a.uniform_out.empty() && !check_tier_policy(t_uni, "--uniform-tier")) {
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
        if (a.out.empty() && a.counts_out.empty()) return 0;
    }

    const bool dump_counts = !a.counts_out.empty();
    const bool counts_only = dump_counts && a.out.empty();
    if (dump_counts && (a.n_expert < 1 || a.n_expert > LLAMA_MAX_EXPERTS)) {
        fprintf(stderr, "ERROR: --counts-out needs 1..%d experts\n", LLAMA_MAX_EXPERTS);
        return 2;
    }

    // ---- evidence: the .ampcal gives identity and the expected layer set -------------------------------------
    amp::AmpCalReader cal;
    std::string cal_model_hex;
    std::map<int, int> exp_up, exp_down; // expected layers from the calibration's topology
    std::map<int, std::string> exp_up_name, exp_down_name;
    if (!a.cal.empty()) {
        if (!cal.open(a.cal, &err)) { fprintf(stderr, "ERROR: --cal: %s\n", err.c_str()); return 2; }
        if (cal.has_subset_groups()) {
            fprintf(stderr, "ERROR: --cal '%s' is a HESSDOWN overlay (MOE_SUBSET_FULL); pass the full main calibration instead\n", a.cal.c_str());
            return 2;
        }
        if (!amp::amp_check_degraded_cal(cal.meta(), a.cal, "calibration", a.allow_degraded_cal, &err)) {
            fprintf(stderr, "ERROR: --cal: %s\n", err.c_str());
            return 2;
        }
        if (want_m5_plan && cal.meta().arch != "nemochonk") {
            fprintf(stderr, "ERROR: llama-m5-plan supports 'nemochonk' calibrations only (got .ampcal arch='%s')\n",
                    cal.meta().arch.empty() ? "<missing>" : cal.meta().arch.c_str());
            return 2;
        }
        cal_model_hex = amp::Sha256::to_hex(cal.meta().model_sha256);
        if (!a.model.empty() && model_hex != cal_model_hex) {
            fprintf(stderr, "ERROR: --model fingerprint %s differs from the model the .ampcal was taken from (%s): wrong model or wrong calibration\n", model_hex.c_str(), cal_model_hex.c_str());
            return 2;
        }
        for (const auto & tr : cal.meta().topology.tensors) {
            if (tr.layer_idx < 0) continue;
            if (tr.name.find(".ffn_up_exps.weight") != std::string::npos) {
                exp_up[tr.layer_idx] += 1;
                exp_up_name[tr.layer_idx] = tr.name;
            }
            if (tr.name.find(".ffn_down_exps.weight") != std::string::npos) {
                exp_down[tr.layer_idx] += 1;
                exp_down_name[tr.layer_idx] = tr.name;
            }
        }
        if (exp_up.empty()) { fprintf(stderr, "ERROR: the .ampcal topology lists no ffn_up_exps tensors (not a MoE calibration)\n"); return 2; }
        if (exp_up != exp_down) { fprintf(stderr, "ERROR: the .ampcal topology does not list ffn_up_exps and ffn_down_exps exactly once for the same layers\n"); return 2; }
        if (!a.model.empty() && inv.up != exp_up) {
            fprintf(stderr, "ERROR: the model has %zu routed-expert layers but the .ampcal topology has %zu: the calibration does not cover this model's layers\n", inv.up.size(), exp_up.size());
            return 2;
        }
    }

    // ---- usage counts per layer ---------------------------------------------------------------------------
    // One source for all layers: a --counts trace must cover EVERY MoE layer (no per-layer mixing with calibration counts, which count a different
    // observation population), exactly once per (layer, expert).
    std::map<int, std::vector<double>> usage;
    std::string counts_hex;
    double expected_events = 0.0;                   // tokens x top-k per layer, 0 = not known
    std::string events_src = "not known";
    int64_t resolved_topk = a.topk;                 // persisted from --topk or counts header (M10)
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
            if (dump_counts) {
                ss >> std::ws;
                if (ss.eof() || ss.peek() == '#') continue;
            }
            if (!(ss >> l) || (dump_counts && !std::isspace((unsigned char) ss.peek())) ||
                !(ss >> e) || (dump_counts && !std::isspace((unsigned char) ss.peek())) ||
                !(ss >> c) || e < 0 || e >= a.n_expert || !std::isfinite(c) || c < 0.0 || c != std::floor(c)) {
                fprintf(stderr, "ERROR: bad counts line '%s'\n", line.c_str());
                return 2;
            }
            if (dump_counts) {
                ss >> std::ws;
                if (l < 0 || l >= LLAMA_MAX_LAYERS || (!ss.eof() && ss.peek() != '#')) {
                    fprintf(stderr, "ERROR: invalid routing count '%s'\n", line.c_str());
                    return 2;
                }
            }
            auto & v = usage[(int) l];
            auto & sn = seen[(int) l];
            if (v.empty()) { v.assign((size_t) a.n_expert, 0.0); sn.assign((size_t) a.n_expert, 0); }
            if (sn[(size_t) e]) { fprintf(stderr, "ERROR: --counts has more than one row for layer %lld expert %lld; exactly one count per expert is required (duplicates are not summed)\n", l, e); return 2; }
            sn[(size_t) e] = 1;
            v[(size_t) e] = c;
            if (dump_counts && !std::isfinite(v[(size_t) e])) {
                fprintf(stderr, "ERROR: routing count overflow\n");
                return 2;
            }
        }
        if (dump_counts && (f.bad() || !f.eof())) {
            fprintf(stderr, "ERROR: incomplete read of '%s'\n", a.counts.c_str());
            return 2;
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
        resolved_topk = tk;
        if (tk > 0 && tn > 0) { expected_events = (double) tk * (double) tn; events_src = "counts header / flags: tokens " + std::to_string((long long) tn) + " x top-k " + std::to_string((long long) tk); }
        if (!exp_up.empty()) {
            std::string miss, extra;
            for (const auto & kv : exp_up) if (!usage.count(kv.first)) miss += " " + std::to_string(kv.first);
            for (const auto & kv : usage)  if (!exp_up.count(kv.first)) extra += " " + std::to_string(kv.first);
            if (!miss.empty() || !extra.empty()) {
                fprintf(stderr, "ERROR: --counts does not cover the model's MoE layers: missing layers [%s ], layers not in the model [%s ]. Re-trace with every layer observed; counts are never mixed with the calibration's own counts\n",
                        miss.c_str(), extra.c_str());
                return 2;
            }
        }
        counts_hex = file_sha_hex(a.counts);
        if (counts_hex.empty()) { fprintf(stderr, "ERROR: cannot hash --counts '%s'\n", a.counts.c_str()); return 2; }
    } else {
        if (a.topk > a.n_expert) { fprintf(stderr, "ERROR: --topk %lld exceeds the %lld experts per layer\n", (long long) a.topk, (long long) a.n_expert); return 2; }
        if (a.counts.empty() && a.topk > 0 && cal.meta().n_tokens_cal > 0) {   // expected events per layer from the calibration
            expected_events = (double) a.topk * (double) cal.meta().n_tokens_cal;
            events_src = ".ampcal tokens " + std::to_string((unsigned long long) cal.meta().n_tokens_cal) + " x top-k " + std::to_string((long long) a.topk);
        }
        for (const auto & kv : exp_up) {
            const std::string tn = [&]() { for (const auto & tr : cal.meta().topology.tensors) if (tr.layer_idx == kv.first && tr.name.find(".ffn_up_exps.weight") != std::string::npos) return tr.name; return std::string(); }();
            amp::AmpHessGroupData hg;
            const uint32_t gid = cal.find_group_for_tensor(tn);
            if (gid == UINT32_MAX || !cal.load_hess_group_counts(gid, hg, &err) || hg.n_experts != a.n_expert) {
                fprintf(stderr, "ERROR: no per-expert group for %s in the .ampcal (%s)\n", tn.c_str(), err.c_str());
                return 2;
            }
            if (hg.raw_counts_substituted) {   // Kish n_eff copies are not routing popularity
                fprintf(stderr, "%s '%s': this .ampcal (v%u) has no measured raw routing counts, only Kish n_eff copies; usage ranking from it is not routing popularity%s\n",
                        a.allow_low_conf ? "WARNING *** LOW CONFIDENCE RANKING ***" : "ERROR:", tn.c_str(), (unsigned) cal.version(), a.allow_low_conf ? "" : " (recalibrate, or pass --allow-low-confidence-ranking)");
                if (!a.allow_low_conf) return 2;
            }
            const auto & cnt = !hg.raw_expert_counts.empty() ? hg.raw_expert_counts : hg.expert_counts;
            if (dump_counts && (kv.first < 0 || kv.first >= LLAMA_MAX_LAYERS || cnt.size() != (size_t) a.n_expert)) {
                fprintf(stderr, "ERROR: invalid routing counts for %s\n", tn.c_str());
                return 2;
            }
            std::vector<double> v((size_t) a.n_expert, 0.0);
            for (int64_t e = 0; e < a.n_expert && (size_t) e < cnt.size(); ++e) v[(size_t) e] = (double) cnt[(size_t) e];
            usage[kv.first] = std::move(v);
        }
    }
    if (usage.empty()) { fprintf(stderr, "ERROR: no MoE layers found\n"); return 2; }
    if (dump_counts) {
        // "<layer> <expert> <count>" per line, matching --counts and LLAMA_MOE_CACHE_PRIOR
        const fs::path tmp = amp::make_unique_tmp_path(fs::path(a.counts_out));
        std::ofstream fo(tmp, std::ios::trunc);
        if (!fo) { fprintf(stderr, "ERROR: cannot write --counts-out '%s'\n", tmp.string().c_str()); return 2; }
        fo << "# layer expert count\n";
        fo.precision(std::numeric_limits<double>::max_digits10);
        size_t n_written = 0;
        for (const auto & kv : usage) {
            for (size_t e = 0; e < kv.second.size(); ++e) {
                fo << kv.first << ' ' << e << ' ' << kv.second[e] << '\n';
                ++n_written;
            }
        }
        fo.close();
        if (!fo || !amp::atomic_replace_file(tmp, fs::path(a.counts_out))) {
            std::error_code ec;
            fs::remove(tmp, ec);
            fprintf(stderr, "ERROR: cannot finish '%s'\n", a.counts_out.c_str());
            return 2;
        }
        printf("[llama-m5-plan] wrote %zu routing counts of %zu layers to %s\n", n_written, usage.size(), a.counts_out.c_str());
        if (counts_only) return 0;
    }

    // ---- sensitivity: measured probes for BOTH expert projections of every layer, or an explicit flat objective ----
    const bool flat_sens_mode = a.no_sens || a.allow_flat_sens;
    std::map<int, double> sens;
    if (flat_sens_mode) {
        printf("[llama-m5-plan] WARNING: %s: the objective uses FLAT layer sensitivity (1.0), not measured probes\n",
               a.no_sens ? "--no-sens" : "--allow-flat-sens");
        if (!a.rank_raw) {
            printf("[llama-m5-plan] WARNING: %s combined with --rank-layer-norm gives every layer the same total normalized gain (equal-share per layer), discarding cross-layer error differences; prefer default --rank-raw with flat sensitivity\n",
                   a.no_sens ? "--no-sens" : "--allow-flat-sens");
        }
    } else {
        // Match exact topology names + layer_idx and reject conflicting duplicate measured probes.
        // Accepts measured (1) and below_floor (2, valued at noise floor); reports explicit skip/fail records.
        std::map<int, std::map<std::string, double>> got;  // layer -> ("up"/"down" -> delta_kld)
        std::map<int, std::map<std::string, uint8_t>> st;  // layer -> ("up"/"down" -> AmpProbeStatus)
        for (const auto & pr : cal.meta().probes) {
            if (pr.layer_idx < 0 || !pr.has_status_record()) continue;
            auto u_it = exp_up_name.find(pr.layer_idx);
            auto d_it = exp_down_name.find(pr.layer_idx);
            const bool is_up = (u_it != exp_up_name.end() && pr.tensor_name == u_it->second);
            const bool is_dn = (d_it != exp_down_name.end() && pr.tensor_name == d_it->second);
            if (!is_up && !is_dn) continue;
            const std::string key = is_up ? "up" : "down";
            if (!st[pr.layer_idx].count(key) || pr.is_measured_ok()) st[pr.layer_idx][key] = pr.is_measured;
            if (!pr.is_measured_ok() || !(pr.delta_kld > 0.0) || !std::isfinite(pr.delta_kld)) continue;
            auto & lmap = got[pr.layer_idx];
            auto existing = lmap.find(key);
            if (existing != lmap.end()) {
                if (std::fabs(existing->second - pr.delta_kld) > 1e-12 * std::max(1.0, std::fabs(existing->second))) {
                    fprintf(stderr, "ERROR: conflicting duplicate measured probe for '%s' in .ampcal (%.12g vs %.12g)\n",
                            pr.tensor_name.c_str(), existing->second, pr.delta_kld);
                    return 2;
                }
            } else {
                lmap[key] = pr.delta_kld;
                sens[pr.layer_idx] += pr.delta_kld;
            }
        }
        std::string bad;
        for (const auto & kv : exp_up) {
            const auto it = got.find(kv.first);
            const auto sit = st.find(kv.first);
            const bool up = it != got.end() && it->second.count("up"), dn = it != got.end() && it->second.count("down");
            const char * up_lbl = up ? amp::amp_probe_status_name(sit->second.at("up"))
                                     : (sit != st.end() && sit->second.count("up") ? amp::amp_probe_status_name(sit->second.at("up")) : "MISSING");
            const char * dn_lbl = dn ? amp::amp_probe_status_name(sit->second.at("down"))
                                     : (sit != st.end() && sit->second.count("down") ? amp::amp_probe_status_name(sit->second.at("down")) : "MISSING");
            printf("[llama-m5-plan] sensitivity coverage layer %2d: up probe %s, down probe %s\n", kv.first, up_lbl, dn_lbl);
            if (!up || !dn) bad += " " + std::to_string(kv.first);
        }
        if (!bad.empty()) {
            fprintf(stderr, "ERROR: layers [%s ] lack a measured probe for ffn_up_exps and/or ffn_down_exps in the .ampcal. A missing layer would silently get sensitivity 1.0 and a half-measured layer "
                            "would count half as much as a fully measured one. Re-run llama-amp-cal with probes (--probe-file) covering every expert tensor, or pass --allow-flat-sens (or --no-sens) to plan on flat sensitivity (printed loudly).\n", bad.c_str());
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

    // Optional gate^2 router mass from AMPCAL v4 when --gate-sq-weight > 0 (fail closed if missing!).
    std::map<int, std::vector<double>> gate_sq_by_layer;
    if (a.gate_sq_weight > 0.0) {
        for (const auto & kv : exp_up) {
            const std::string tn = [&]() {
                for (const auto & tr : cal.meta().topology.tensors) {
                    if (tr.layer_idx == kv.first && tr.name.find(".ffn_up_exps.weight") != std::string::npos) return tr.name;
                }
                return std::string();
            }();
            amp::AmpHessGroupData hg;
            const uint32_t gid = cal.find_group_for_tensor(tn);
            if (gid == UINT32_MAX || !cal.load_hess_group_counts(gid, hg, &err) ||
                !hg.has_gate_mass || (int64_t) hg.gate_sq.size() != a.n_expert) {
                fprintf(stderr, "ERROR: --gate-sq-weight %.3g requested, but '%s' in .ampcal (v%u) has no per-expert gate^2 mass (recalibrate with AMPCAL v4 or omit --gate-sq-weight)\n",
                        a.gate_sq_weight, tn.c_str(), (unsigned) cal.version());
                return 2;
            }
            gate_sq_by_layer[kv.first] = std::move(hg.gate_sq);
        }
    }

    std::vector<amp::AmpM5LayerInput> layers;
    const bool custom_err_weights = (a.up_err_weight != 0.5 || a.down_err_weight != 0.5);
    uint64_t n_err_hot = 0, n_err_cold = 0;
    for (auto & kv : usage) {
        amp::AmpM5LayerInput L;
        L.layer_idx = kv.first;
        L.usage     = kv.second;
        L.sens      = (sens.count(kv.first) && sens_mean > 0.0) ? sens[kv.first] / sens_mean : 1.0;
        if (gate_sq_by_layer.count(kv.first)) L.gate_sq = gate_sq_by_layer[kv.first];
        L.err_hot.assign((size_t) a.n_expert, d_hot);
        L.err_cold.assign((size_t) a.n_expert, d_cold);
        if (custom_err_weights) {
            L.err_hot_up.assign((size_t) a.n_expert, d_hot);
            L.err_hot_down.assign((size_t) a.n_expert, d_hot);
            L.err_cold_up.assign((size_t) a.n_expert, d_cold);
            L.err_cold_down.assign((size_t) a.n_expert, d_cold);
        }
        for (int64_t e = 0; e < a.n_expert; ++e) {
            auto h = hot_err.find({ kv.first, (int) e });
            if (h != hot_err.end() && h->second.n_up == 1 && h->second.n_down == 1) {
                if (custom_err_weights) {
                    L.err_hot_up[(size_t) e]   = h->second.up;
                    L.err_hot_down[(size_t) e] = h->second.down;
                }
                // Overflow-safe midpoint average (avoids 1e308 + 1e308 -> +Inf -> silent default!)
                const double avg_h = 0.5 * h->second.up + 0.5 * h->second.down;
                if (!std::isfinite(avg_h) || avg_h < 0.0) {
                    fprintf(stderr, "ERROR: non-finite or negative hot error in layer %d expert %lld\n", kv.first, (long long) e);
                    return 2;
                }
                L.err_hot[(size_t) e] = avg_h;
                ++n_err_hot;
            }
            auto c = cold_err.find({ kv.first, (int) e });
            if (c != cold_err.end() && c->second.n_up == 1 && c->second.n_down == 1) {
                if (custom_err_weights) {
                    L.err_cold_up[(size_t) e]   = c->second.up;
                    L.err_cold_down[(size_t) e] = c->second.down;
                }
                const double avg_c = 0.5 * c->second.up + 0.5 * c->second.down;
                if (!std::isfinite(avg_c) || avg_c < 0.0) {
                    fprintf(stderr, "ERROR: non-finite or negative cold error in layer %d expert %lld\n", kv.first, (long long) e);
                    return 2;
                }
                L.err_cold[(size_t) e] = avg_c;
                ++n_err_cold;
            }
        }
        layers.push_back(std::move(L));
    }

    amp::AmpM5AllocOptions opt;
    opt.bytes_hot  = amp::amp_m5_tier_expert_bytes(t_hot, shape);
    opt.bytes_cold = amp::amp_m5_tier_expert_bytes(t_cold, shape);
    opt.hot_step = a.hot_step; opt.min_hot = a.min_hot; opt.min_cold = a.min_cold;
    opt.pcie_cost_weight   = a.pcie_cost_weight;
    if (a.cache_gib > 0.0) {
        const double scaled_cache = a.cache_gib * 1073741824.0;
        if (!std::isfinite(scaled_cache) || scaled_cache < 1.0 || scaled_cache > 9.0e18) {
            fprintf(stderr, "ERROR: --cache-gib %.6g is outside representable byte range [1 B, 9e18 B]\n", a.cache_gib);
            return 2;
        }
        opt.cache_bytes = (uint64_t) std::llround(scaled_cache);
    } else {
        opt.cache_bytes = 0u;
    }
    const bool pcie_enabled = (a.pcie_cost_weight > 0.0 || a.max_pcie_growth > 0.0);
    if (pcie_enabled && !a.experimental_pcie) {
        fprintf(stderr, "ERROR: PCIe cost modeling (--pcie-cost-weight > 0 or --max-pcie-growth > 0) is experimental and disabled by default; pass --experimental-pcie with an explicit --cache-gib G and --topk K\n");
        return 2;
    }
    if (pcie_enabled && a.cache_gib <= 0.0) {
        fprintf(stderr, "ERROR: --cache-gib G (> 0) is required when PCIe cost modeling is enabled (--pcie-cost-weight > 0 or --max-pcie-growth > 0); auto 50%% cache sizing is disabled\n");
        return 2;
    }
    if (pcie_enabled && resolved_topk <= 0) {
        fprintf(stderr, "ERROR: --topk (or a --counts header with topk) is required when PCIe cost modeling is enabled (--pcie-cost-weight > 0 or --max-pcie-growth > 0); pass --topk K or --pcie-cost-weight 0\n");
        return 2;
    }
    opt.topk_per_token     = (resolved_topk > 0) ? (double) resolved_topk : 1.0;
    opt.max_pcie_growth    = a.max_pcie_growth;
    opt.min_gain_per_cost  = a.min_gain_per_cost;
    opt.gate_sq_blend      = a.gate_sq_weight;
    opt.up_err_weight      = a.up_err_weight;
    opt.down_err_weight    = a.down_err_weight;
    opt.layer_norm_ranking = !a.rank_raw;
    if (layers.size() > std::numeric_limits<uint64_t>::max() / (uint64_t) a.n_expert) {
        fprintf(stderr, "ERROR: total expert count overflow\n");
        return 2;
    }
    const uint64_t n_experts_total = (uint64_t) layers.size() * (uint64_t) a.n_expert;
    if (a.expert_bytes > 0) {
        opt.budget_bytes = a.expert_bytes;
    } else if (a.expert_bits > 0.0) {
        const double raw_b = a.expert_bits * 2.0 * (double) a.latent * (double) a.ff * (double) n_experts_total / 8.0;
        if (!std::isfinite(raw_b) || raw_b < 1.0 || raw_b > 9.0e18) {
            fprintf(stderr, "ERROR: --expert-bits %.6g produces an out-of-range byte budget\n", a.expert_bits);
            return 2;
        }
        opt.budget_bytes = (uint64_t) std::floor(raw_b);
    } else {
        opt.budget_bytes = 0u;
    }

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
        std::ostringstream pol;
        pol << std::setprecision(std::numeric_limits<double>::max_digits10);
        pol << "hot_step=" << a.hot_step
            << " min_hot=" << a.min_hot
            << " min_cold=" << a.min_cold
            << " sens=" << (flat_sens_mode ? "flat" : "measured")
            << " rank=" << (opt.layer_norm_ranking ? "layer_norm" : "raw")
            << " pcie_w=" << opt.pcie_cost_weight
            << " cache_bytes=" << opt.cache_bytes
            << " topk=" << opt.topk_per_token
            << " max_pcie_growth=" << opt.max_pcie_growth
            << " min_gain_per_cost=" << opt.min_gain_per_cost
            << " gate_sq=" << opt.gate_sq_blend
            << " err_w=" << opt.up_err_weight << "/" << opt.down_err_weight
            << " allow_exp=" << (a.allow_exp_formats ? 1 : 0)
            << " degraded_cal=" << (cal.meta().degraded ? 1 : 0)
            << " err=" << (a.err_table.empty() ? "synthetic" : (a.err_synthetic ? "table+synthetic-gaps" : "table"))
            << " budget_bytes=" << (unsigned long long) opt.budget_bytes;
        plan.ev_policy = pol.str();
    }
    {   // Evidence at the ACTUAL hot/cold membership and effective step selection scores chosen by the planner.
        int n_tie_bad = 0;
        for (size_t i = 0; i < layers.size(); ++i) {
            amp::AmpRankEvidence ev;
            std::string why;
            bool ok = true;
            if (plan.layers[i].has_cutoff_evidence) {
                ev = plan.layers[i].cutoff_evidence;
                ok = amp::amp_rank_evidence_check(ev, &why, a.max_cutoff_tie);
            } else {
                const double lnorm = opt.layer_norm_ranking ? amp::amp_m5_layer_norm_denom(layers[i], opt) : 0.0;
                std::vector<double> gain((size_t) a.n_expert);
                for (int64_t e = 0; e < a.n_expert; ++e)
                    gain[(size_t) e] = amp::amp_m5_expert_gain(layers[i], opt, e, lnorm);
                for (double & x : gain) if (x < 0.0) x = 0.0;
                ok = amp::amp_expert_ranking_evidence(gain, plan.layers[i].n_hot, ev, &why, a.max_cutoff_tie);
            }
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
    {
        const uint64_t slack = (opt.budget_bytes >= plan.bytes) ? (opt.budget_bytes - plan.bytes) : 0u;
        const uint64_t one_step = (uint64_t) opt.hot_step * (opt.bytes_hot - opt.bytes_cold);
        printf("[llama-m5-plan] budget %.3f GiB, plan %.3f GiB (slack %llu B, %s one step %llu B; stopped=%s) | avg %.4f bits/weight\n",
               (double) opt.budget_bytes / 1073741824.0, (double) plan.bytes / 1073741824.0,
               (unsigned long long) slack, (slack < one_step) ? "<" : ">=", (unsigned long long) one_step,
               plan.stop_reason.empty() ? "unknown" : plan.stop_reason.c_str(),
               8.0 * (double) plan.bytes / (2.0 * (double) a.latent * (double) a.ff * (double) n_experts_total));
    }
    printf("[llama-m5-plan] inputs: counts from %s, sensitivity %s, rank=%s, pcie_cost_weight=%.4g, topk=%.0f, err experts hot=%llu cold=%llu of %llu each (native tiers: exact 0; the rest, if any, use the power-law default)\n",
           a.counts.empty() ? "the .ampcal" : "the trace", sens.empty() ? "flat (1.0, --allow-flat-sens/--no-sens)" : "from probes",
           opt.layer_norm_ranking ? "layer-norm" : "raw", opt.pcie_cost_weight, opt.topk_per_token,
           (unsigned long long) n_err_hot, (unsigned long long) n_err_cold, (unsigned long long) n_experts_total);
    if (plan.est_pcie_miss_bytes_base > 0.0) {
        printf("[llama-m5-plan] est global-cache Che-LRU proxy miss traffic: baseline %.2f MB/tok -> plan %.2f MB/tok (%+.1f%%)\n",
               plan.est_pcie_miss_bytes_base / 1e6, plan.est_pcie_miss_bytes_plan / 1e6,
               100.0 * (plan.est_pcie_miss_bytes_plan - plan.est_pcie_miss_bytes_base) / plan.est_pcie_miss_bytes_base);
    } else if (plan.est_pcie_miss_bytes_plan > 0.0) {
        printf("[llama-m5-plan] est global-cache Che-LRU proxy miss traffic: baseline 0.00 MB/tok -> plan %.2f MB/tok (undefined %% from zero baseline)\n",
               plan.est_pcie_miss_bytes_plan / 1e6);
    } else {
        printf("[llama-m5-plan] est global-cache Che-LRU proxy miss traffic: baseline 0.00 MB/tok -> plan 0.00 MB/tok (fully resident)\n");
    }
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
