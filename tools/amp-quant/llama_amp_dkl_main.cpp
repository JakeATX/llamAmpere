// llama-amp-dkl: clean-room Degrade-One Delta-KL (dKL / dBytes) bit-allocator CLI.
//
// Reads a probe TSV table containing either:
//   Mode A (--mode dkl):       measured end-to-end Forward-KL deltas per downgrade step
//   Mode B (--mode surrogate): local Hessian / activation distortion deltas (loudly labeled surrogate)
//
// Allocates formats greedily from each unit's highest allowed format by smallest dKL / dBytes
// until total_bytes <= target_bytes, then emits canonical JSON/TSV manifests plus optional
// M5PLAN (2-tier expert splits) and llama-amp-quantize --plan-file (non-expert 2D overrides).

#include "amp_dkl_alloc.h"

#include "amp_cal_format.h"
#include "amp_portability.h"

#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

namespace {

bool parse_u64(const char * s, uint64_t & out) {
    if (!s || !s[0] || std::isspace((unsigned char) s[0]) || s[0] == '-' || s[0] == '+') return false;
    errno = 0; char * endp = nullptr;
    const unsigned long long v = std::strtoull(s, &endp, 10);
    if (!endp || endp == s || *endp != '\0' || errno == ERANGE) return false;
    out = (uint64_t) v;
    return true;
}

bool parse_i64(const char * s, int64_t & out) {
    if (!s || !s[0] || std::isspace((unsigned char) s[0])) return false;
    errno = 0; char * endp = nullptr;
    const long long v = std::strtoll(s, &endp, 10);
    if (!endp || endp == s || *endp != '\0' || errno == ERANGE) return false;
    out = (int64_t) v;
    return true;
}

bool parse_double(const char * s, double & out) {
    if (!s || !s[0] || std::isspace((unsigned char) s[0])) return false;
    errno = 0; char * endp = nullptr;
    const double v = std::strtod(s, &endp);
    if (!endp || endp == s || *endp != '\0' || errno == ERANGE || !std::isfinite(v)) return false;
    out = v;
    return true;
}

bool parse_bytes_suffix(const std::string & s, uint64_t & out) {
    if (s.empty()) return false;
    const char last = (char) std::tolower((unsigned char) s.back());
    double mul = 1.0;
    std::string num = s;
    if      (last == 'g') { mul = 1073741824.0; num.pop_back(); }
    else if (last == 'm') { mul = 1048576.0;    num.pop_back(); }
    else if (last == 'k') { mul = 1024.0;       num.pop_back(); }
    else if (last == 'b') { mul = 1.0;          num.pop_back(); }
    if (mul == 1.0 && !s.empty() && std::isdigit((unsigned char) last)) {
        return parse_u64(s.c_str(), out);
    }
    double val = 0.0;
    if (!parse_double(num.c_str(), val) || val <= 0.0) return false;
    const double prod = val * mul;
    if (!std::isfinite(prod) || prod < 1.0 || prod > 1.8e19) return false;
    out = (uint64_t) std::llround(prod);
    return true;
}

bool parse_kv_weights(const std::string & spec, std::map<std::string, double> & out) {
    std::stringstream ss(spec);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        if (tok.empty()) continue;
        const size_t eq = tok.find('=');
        if (eq == std::string::npos || eq == 0 || eq + 1 == tok.size()) return false;
        double w = 0.0;
        if (!parse_double(tok.substr(eq + 1).c_str(), w) || w < 0.0) return false;
        out[tok.substr(0, eq)] = w;
    }
    return true;
}

bool parse_layer_weights(const std::string & spec, std::map<int32_t, double> & out) {
    std::stringstream ss(spec);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        if (tok.empty()) continue;
        const size_t eq = tok.find('=');
        if (eq == std::string::npos || eq == 0 || eq + 1 == tok.size()) return false;
        int64_t l = -1; double w = 0.0;
        if (!parse_i64(tok.substr(0, eq).c_str(), l) || l < 0 || l > std::numeric_limits<int32_t>::max()) return false;
        if (!parse_double(tok.substr(eq + 1).c_str(), w) || w < 0.0) return false;
        out[(int32_t) l] = w;
    }
    return true;
}

bool read_pin_list(const std::string & path, std::unordered_map<std::string, bool> & out) {
    std::ifstream f(path);
    if (!f) return false;
    std::string line;
    while (std::getline(f, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty() || line[0] == '#') continue;
        std::istringstream ss(line);
        std::string uid;
        if (ss >> uid) out[uid] = true;
    }
    return true;
}

void usage() {
    printf(
        "llama-amp-dkl --probes <edges.tsv> --target-bytes <N|G|M> [options]\n"
        "\n"
        "Inputs / Modes:\n"
        "  --probes <path>             TSV of downgrade edges (unit_id format_cur format_next bytes_cur bytes_next delta_kl [domain layer expert matrix role pinned])\n"
        "  --mode dkl|surrogate        dkl = measured end-to-end Forward-KL (default); surrogate = local Hessian distortion (loudly tagged)\n"
        "  --cal-mode-a <probes.tsv>   Calibrate --mode surrogate per layer against matched Mode-A delta_kl probes TSV (alpha_L + Spearman rho_L)\n"
        "  --ladder <name>             custom | fp16_standard | nano_2way | nano_3way | qwen4_vernier (metadata + policy label)\n"
        "  --target-bytes <N|G|M>      Exact byte ceiling (e.g. 44340565248 or 41.295G or 36000M)\n"
        "  --stop-at-bytes <N|G|M>     Iterative refresh pause threshold (> target-bytes)\n"
        "  --max-steps <N>             Iterative refresh step limit (0 = unlimited)\n"
        "  --start-state <tsv>         Resume state (unit_id format) for iterative re-probing\n"
        "  --baseline <tsv>            Baseline state (unit_id format) for swap-diff summary\n"
        "  --domain-weights k=v,...    Per-domain KL weights (e.g. coding=1,agentic=1,rag=1)\n"
        "  --layer-weights l=v,...     Per-layer KL multipliers\n"
        "  --pin <unit_id>             Pin unit at starting format (repeatable)\n"
        "  --pin-file <path>           File with one pinned unit_id per line\n"
        "\n"
        "Policy / Guards:\n"
        "  --strict-monotonic          Fail closed on any negative delta_kl < -neg-tol (default: clamp to --noise-floor + warn)\n"
        "  --allow-signed-dkl          Allow negative delta_kl without clamping\n"
        "  --allow-partial-domains     Allow edges missing some global domains (default: fail closed)\n"
        "  --neg-tol <x>               Zero-crossing tolerance (default 1e-12)\n"
        "  --noise-floor <x>           Replacement floor for negative delta_kl in clamp mode (default 1e-9)\n"
        "  --convexify-hull            Take lower convex hull over multi-step unit curves\n"
        "  --fill-slack                Post-pass reverting highest dKL/dBytes moves that fit slack\n"
        "  --check-fmt-policy          Validate ggml_type formats against amp_fmt_is_allowed()\n"
        "  --arch <name>               Architecture for format policy (e.g. nemochonk)\n"
        "  --allow-exp-formats         Allow experimental/retired formats under --check-fmt-policy\n"
        "  --allow-custom-formats      Allow symbolic format labels (e.g. s4g64)\n"
        "  --joint-expert-up-down      Pair expert gate==up with independent down_proj (>= gate/up)\n"
        "  --min-down-delta-bpw <x>    Min bpw(down) - bpw(gate/up) in joint mode (default 0.0)\n"
        "  --max-down-delta-bpw <x>    Max bpw(down) - bpw(gate/up) in joint mode (default 1.0; <=0 unlimited)\n"
        "  --vram-tier <GiB>           VRAM tier hard min expert floor (10->ait2v, 12->ait25v2, 16->ait3v2, 24->ait35v2)\n"
        "  --min-expert-format <fmt>   Explicit hard min expert format (overrides --vram-tier default)\n"
        "  --min-expert-bpw <x>        Explicit hard min expert nominal bpw floor\n"
        "\n"
        "Outputs:\n"
        "  --out-json <path>           Canonical JSON allocation plan\n"
        "  --out-tsv <path>            Human-readable TSV allocation plan\n"
        "  --emit-plan-file <path>     Emit llama-amp-quantize --plan-file for 2D non-expert units\n"
        "  --emit-m5plan <path>        Emit M5PLAN when paired trunk experts use exactly 2 M5 tiers\n"
        "  --m5-latent <K>             NemoChonk latent dim for M5PLAN (default 768)\n"
        "  --m5-ff <M>                 NemoChonk expert ff dim for M5PLAN (default 4096)\n"
        "  --m5-experts <E>            Experts per MoE layer for M5PLAN (default 512)\n"
        "  --model <gguf>              Compute exact model fingerprint for M5PLAN 2 (quantizer-compatible)\n"
        "  --cal <ampcal>              Compute exact calibration fingerprint for M5PLAN 2 (quantizer-compatible)\n"
        "  --ev-model <hex>            Optional explicit model fingerprint for M5PLAN 2\n"
        "  --ev-cal <hex>              Optional .ampcal fingerprint for M5PLAN 2\n"
        "  --ev-counts <hex>           Optional counts fingerprint for M5PLAN 2\n"
        "  --ev-err <hex>              Optional error-table fingerprint for M5PLAN 2\n"
    );
}

} // namespace

int main(int argc, char ** argv) {
    std::string probes_path, cal_mode_a_path, start_state_path, baseline_path, pin_file_path;
    std::string model_fp_path, cal_fp_path;
    std::string out_json, out_tsv, emit_plan_file, emit_m5plan;
    amp::AmpDklOptions opts;

    for (int i = 1; i < argc; ++i) {
        const std::string k = argv[i];
        auto nx = [&]() -> const char * { return (i + 1 < argc) ? argv[++i] : nullptr; };
        if (k == "-h" || k == "--help")         { usage(); return 0; }
        if (k == "--strict-monotonic")          { opts.non_mono_policy = amp::AMP_DKL_NONMONO_STRICT_FAIL; continue; }
        if (k == "--allow-signed-dkl")          { opts.non_mono_policy = amp::AMP_DKL_NONMONO_ALLOW_SIGNED; continue; }
        if (k == "--allow-partial-domains")     { opts.allow_partial_domains = true; continue; }
        if (k == "--convexify-hull")            { opts.convexify_hull = true; continue; }
        if (k == "--fill-slack")                { opts.fill_slack = true; continue; }
        if (k == "--check-fmt-policy")          { opts.check_fmt_policy = true; continue; }
        if (k == "--allow-exp-formats")         { opts.allow_exp_formats = true; continue; }
        if (k == "--allow-custom-formats")      { opts.allow_custom_formats = true; continue; }
        if (k == "--joint-expert-up-down")      { opts.joint_expert_up_down = true; continue; }
        const char * v = nx();
        if (!v) { fprintf(stderr, "ERROR: missing value for %s\n", k.c_str()); return 2; }
        if      (k == "--probes")               probes_path = v;
        else if (k == "--mode") {
            const std::string m = v;
            if      (m == "dkl" || m == "end_to_end_dkl")       opts.mode = amp::AMP_DKL_MODE_END_TO_END_KL;
            else if (m == "surrogate" || m == "hess_surrogate") opts.mode = amp::AMP_DKL_MODE_HESS_SURROGATE;
            else { fprintf(stderr, "ERROR: unknown --mode '%s'\n", v); return 2; }
        }
        else if (k == "--ladder") {
            amp::AmpDklLadderPreset p = amp::AMP_DKL_LADDER_CUSTOM;
            if (!amp::amp_dkl_parse_ladder(v, p)) { fprintf(stderr, "ERROR: unknown --ladder '%s'\n", v); return 2; }
            opts.ladder_name = amp::amp_dkl_ladder_name(p);
        }
        else if (k == "--target-bytes")         { if (!parse_bytes_suffix(v, opts.target_bytes))  { fprintf(stderr, "ERROR: bad --target-bytes '%s'\n", v); return 2; } }
        else if (k == "--stop-at-bytes")        { if (!parse_bytes_suffix(v, opts.stop_at_bytes)) { fprintf(stderr, "ERROR: bad --stop-at-bytes '%s'\n", v); return 2; } }
        else if (k == "--max-steps")            { if (!parse_u64(v, opts.max_steps))              { fprintf(stderr, "ERROR: bad --max-steps '%s'\n", v); return 2; } }
        else if (k == "--neg-tol")              { if (!parse_double(v, opts.neg_tol))             { fprintf(stderr, "ERROR: bad --neg-tol '%s'\n", v); return 2; } }
        else if (k == "--noise-floor")          { if (!parse_double(v, opts.neg_noise_floor))     { fprintf(stderr, "ERROR: bad --noise-floor '%s'\n", v); return 2; } }
        else if (k == "--domain-weights")       { if (!parse_kv_weights(v, opts.domain_weights))  { fprintf(stderr, "ERROR: bad --domain-weights '%s'\n", v); return 2; } }
        else if (k == "--layer-weights")        { if (!parse_layer_weights(v, opts.layer_weights)){ fprintf(stderr, "ERROR: bad --layer-weights '%s'\n", v); return 2; } }
        else if (k == "--cal-mode-a")           cal_mode_a_path = v;
        else if (k == "--start-state")          start_state_path = v;
        else if (k == "--baseline")             baseline_path = v;
        else if (k == "--pin")                  opts.pinned_units[v] = true;
        else if (k == "--pin-file")             pin_file_path = v;
        else if (k == "--arch")                 opts.arch = v;
        else if (k == "--min-down-delta-bpw")   { if (!parse_double(v, opts.min_down_delta_bpw))    { fprintf(stderr, "ERROR: bad --min-down-delta-bpw '%s'\n", v); return 2; } }
        else if (k == "--max-down-delta-bpw")   { if (!parse_double(v, opts.max_down_delta_bpw))    { fprintf(stderr, "ERROR: bad --max-down-delta-bpw '%s'\n", v); return 2; } }
        else if (k == "--vram-tier")            { uint64_t vt = 0; if (!parse_u64(v, vt) || vt > 1024) { fprintf(stderr, "ERROR: bad --vram-tier '%s'\n", v); return 2; } opts.vram_tier_gib = (uint32_t) vt; }
        else if (k == "--min-expert-format")    opts.min_expert_format = v;
        else if (k == "--min-expert-bpw")       { if (!parse_double(v, opts.min_expert_bpw))        { fprintf(stderr, "ERROR: bad --min-expert-bpw '%s'\n", v); return 2; } }
        else if (k == "--out-json")             out_json = v;
        else if (k == "--out-tsv")              out_tsv = v;
        else if (k == "--emit-plan-file")       emit_plan_file = v;
        else if (k == "--emit-m5plan")          emit_m5plan = v;
        else if (k == "--m5-latent")            { if (!parse_i64(v, opts.m5_latent))              { fprintf(stderr, "ERROR: bad --m5-latent\n"); return 2; } }
        else if (k == "--m5-ff")                { if (!parse_i64(v, opts.m5_ff))                  { fprintf(stderr, "ERROR: bad --m5-ff\n"); return 2; } }
        else if (k == "--m5-experts")           { if (!parse_i64(v, opts.m5_n_expert))            { fprintf(stderr, "ERROR: bad --m5-experts\n"); return 2; } }
        else if (k == "--model")                model_fp_path = v;
        else if (k == "--cal")                  cal_fp_path = v;
        else if (k == "--ev-model")             opts.ev_model = v;
        else if (k == "--ev-cal")               opts.ev_cal = v;
        else if (k == "--ev-counts")            opts.ev_counts = v;
        else if (k == "--ev-err")               opts.ev_err = v;
        else { fprintf(stderr, "ERROR: unknown flag '%s'\n", k.c_str()); usage(); return 2; }
    }

    if (probes_path.empty()) {
        fprintf(stderr, "ERROR: --probes <edges.tsv> is required\n");
        usage();
        return 2;
    }

    std::string err;
    std::vector<amp::AmpDklEdge> edges;
    if (!amp::amp_dkl_read_edges_tsv(probes_path, edges, &err)) {
        fprintf(stderr, "ERROR: %s\n", err.c_str());
        return 2;
    }
    if (!start_state_path.empty() && !amp::amp_dkl_read_state_tsv(start_state_path, opts.start_state, &err)) {
        fprintf(stderr, "ERROR: %s\n", err.c_str());
        return 2;
    }
    if (!baseline_path.empty() && !amp::amp_dkl_read_state_tsv(baseline_path, opts.baseline_fmt, &err)) {
        fprintf(stderr, "ERROR: %s\n", err.c_str());
        return 2;
    }
    if (!pin_file_path.empty() && !read_pin_list(pin_file_path, opts.pinned_units)) {
        fprintf(stderr, "ERROR: cannot read --pin-file '%s'\n", pin_file_path.c_str());
        return 2;
    }
    if (!model_fp_path.empty()) {
        std::array<uint8_t, 32> sha{};
        uint64_t fsz = 0;
        if (!amp::fingerprint_gguf_header(model_fp_path, sha, fsz)) {
            fprintf(stderr, "ERROR: failed fingerprinting --model '%s'\n", model_fp_path.c_str());
            return 2;
        }
        opts.ev_model = amp::Sha256::to_hex(sha);
    }
    if (!cal_fp_path.empty()) {
        amp::AmpCalReader cr;
        if (!cr.open(cal_fp_path, &err)) {
            fprintf(stderr, "ERROR: failed reading --cal '%s': %s\n", cal_fp_path.c_str(), err.c_str());
            return 2;
        }
        opts.ev_cal = amp::Sha256::to_hex(cr.meta_toc_sha256());
    }

    if (opts.mode == amp::AMP_DKL_MODE_HESS_SURROGATE) {
        printf("[llama-amp-dkl] WARNING: mode=hess_surrogate uses local Hessian/activation distortion, NOT true end-to-end Forward-KL!\n");
    }

    const std::vector<amp::AmpDklEdge> * alloc_edges = &edges;
    std::vector<amp::AmpDklEdge> calibrated_edges;
    amp::AmpDklSurrogateCal surr_cal;
    const amp::AmpDklSurrogateCal * surr_cal_ptr = nullptr;
    if (!cal_mode_a_path.empty()) {
        if (opts.mode != amp::AMP_DKL_MODE_HESS_SURROGATE) {
            fprintf(stderr, "ERROR: --cal-mode-a requires --mode surrogate\n");
            return 2;
        }
        std::vector<amp::AmpDklEdge> mode_a_edges;
        if (!amp::amp_dkl_read_edges_tsv(cal_mode_a_path, mode_a_edges, &err)) {
            fprintf(stderr, "ERROR: %s\n", err.c_str());
            return 2;
        }
        amp::AmpDklCalOptions cal_opts;
        cal_opts.domain_weights = opts.domain_weights;
        surr_cal = amp::amp_dkl_calibrate_surrogate_from_mode_a(mode_a_edges, edges, calibrated_edges, cal_opts);
        if (!surr_cal.ok) {
            fprintf(stderr, "ERROR: %s\n", surr_cal.error_msg.c_str());
            return 2;
        }
        alloc_edges = &calibrated_edges;
        surr_cal_ptr = &surr_cal;
        printf("[llama-amp-dkl] surrogate_cal: layers=%zu matched=%llu valid_ratios=%llu skipped_degen=%llu global_alpha=%.6g fallback_layers=%llu low_rho_layers=%llu\n",
               surr_cal.layers.size(),
               (unsigned long long) surr_cal.n_matched_total,
               (unsigned long long) surr_cal.n_valid_ratios_total,
               (unsigned long long) surr_cal.n_skipped_degen_total,
               surr_cal.global_alpha,
               (unsigned long long) surr_cal.n_fallback_layers,
               (unsigned long long) surr_cal.n_low_rho_layers);
        for (const auto & w : surr_cal.warnings) {
            printf("[llama-amp-dkl] WARNING: %s\n", w.c_str());
        }
    }

    amp::AmpDklResult res = amp::amp_dkl_allocate(*alloc_edges, opts);
    if (!res.ok) {
        fprintf(stderr, "ERROR: %s\n", res.error_msg.c_str());
        return 2;
    }

    std::vector<amp::AmpDklLayerBucketPlan> bplans;
    const std::vector<amp::AmpDklLayerBucketPlan> * bplans_ptr = nullptr;
    if (opts.joint_expert_up_down) {
        amp::AmpDklPackOptions popts;
        popts.enforce_budget   = true;
        popts.target_bytes_cap = opts.target_bytes;
        popts.allow_custom     = opts.allow_custom_formats;
        if (!amp::amp_dkl_pack_moe_buckets(res, 8, bplans, &err, &popts)) {
            fprintf(stderr, "ERROR: %s\n", err.c_str()); return 2;
        }
        if (!amp::amp_dkl_apply_moe_buckets(res, bplans, &err)) {
            fprintf(stderr, "ERROR: %s\n", err.c_str()); return 2;
        }
        bplans_ptr = &bplans;
        int max_b = 0;
        int64_t sum_db = 0;
        uint64_t sum_merged = 0;
        for (const auto & lp : bplans) {
            if (lp.n_buckets > max_b) max_b = lp.n_buckets;
            sum_db += lp.delta_bytes;
            sum_merged += lp.n_merged_experts;
        }
        printf("[llama-amp-dkl] packed %zu MoE layers (max_buckets=%d, merged_experts=%llu, pack_delta_bytes=%+lld)\n",
               bplans.size(), max_b, (unsigned long long) sum_merged, (long long) sum_db);
    }

    printf("[llama-amp-dkl] mode=%s ladder=%s stop=%s units=%zu pinned=%llu steps=%llu slack_upgrades=%llu\n",
           amp::amp_dkl_mode_name(res.mode), res.ladder_name.c_str(), res.stop_reason.c_str(),
           res.units.size(), (unsigned long long) res.n_pinned,
           (unsigned long long) res.steps_applied, (unsigned long long) res.slack_upgrades_applied);
    printf("[llama-amp-dkl] bytes: max=%.4f GiB start=%.4f GiB final=%.4f GiB target=%.4f GiB slack=%llu B | est sum_dKL=%.6g (raw=%.6g)\n",
           (double) res.all_max_bytes / 1073741824.0, (double) res.start_bytes / 1073741824.0,
           (double) res.total_bytes / 1073741824.0, (double) res.target_bytes / 1073741824.0,
           (unsigned long long) res.slack_bytes, res.total_delta_kl, res.total_delta_kl_raw);
    if (res.non_monotonic_edges > 0 || res.hull_skipped_edges > 0) {
        printf("[llama-amp-dkl] guards: non_monotonic=%llu clamped_zero=%llu hull_skipped=%llu\n",
               (unsigned long long) res.non_monotonic_edges,
               (unsigned long long) res.negative_edges_clamped,
               (unsigned long long) res.hull_skipped_edges);
    }
    for (const auto & kv : res.per_format_counts) {
        printf("  fmt %-14s count=%6llu  bytes=%14llu (%.4f GiB)\n",
               kv.first.c_str(), (unsigned long long) kv.second,
               (unsigned long long) res.per_format_bytes.at(kv.first),
               (double) res.per_format_bytes.at(kv.first) / 1073741824.0);
    }
    if (res.baseline_diff.has_baseline) {
        printf("[llama-amp-dkl] diff vs baseline: matched=%llu upgraded=%llu downgraded=%llu unchanged=%llu missing=%llu delta_bytes=%+lld\n",
               (unsigned long long) res.baseline_diff.n_matched,
               (unsigned long long) res.baseline_diff.n_upgraded,
               (unsigned long long) res.baseline_diff.n_downgraded,
               (unsigned long long) res.baseline_diff.n_unchanged,
               (unsigned long long) res.baseline_diff.n_missing_in_base,
               (long long) res.baseline_diff.delta_bytes_vs_base);
    }

    if (!out_json.empty() && !amp::amp_dkl_write_json(out_json, res, opts, &err, surr_cal_ptr, bplans_ptr)) {
        fprintf(stderr, "ERROR: %s\n", err.c_str()); return 2;
    }
    if (!out_tsv.empty() && !amp::amp_dkl_write_tsv(out_tsv, res, &err)) {
        fprintf(stderr, "ERROR: %s\n", err.c_str()); return 2;
    }
    if (!emit_plan_file.empty()) {
        uint64_t nw = 0;
        if (!amp::amp_dkl_write_plan_file(emit_plan_file, res, &nw, &err, opts.allow_exp_formats, opts.arch)) {
            fprintf(stderr, "ERROR: %s\n", err.c_str()); return 2;
        }
        printf("[llama-amp-dkl] wrote --plan-file %s (%llu units)\n", emit_plan_file.c_str(), (unsigned long long) nw);
    }
    if (!emit_m5plan.empty()) {
        if (!amp::amp_dkl_write_m5plan(emit_m5plan, res, opts, &err)) {
            fprintf(stderr, "ERROR: %s\n", err.c_str()); return 2;
        }
        printf("[llama-amp-dkl] wrote M5PLAN %s\n", emit_m5plan.c_str());
        if (!emit_plan_file.empty()) {
            printf("[llama-amp-dkl] NOTE: llama-amp-quantize does not accept --m5-plan and --plan-file together: an --m5-plan run applies the expert tiers and lets the quantizer allocate the non-expert tensors under the remaining budget, so the non-expert choices in the --plan-file are not applied in that run.\n");
        }
    }
    return 0;
}
