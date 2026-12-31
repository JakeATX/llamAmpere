// llama-hessdown-rank: rank the COLD routed ffn_down_exps experts of an M5 (NemoChonk) plan by
//     routing hits x diagonal-weighted reconstruction error  (= raw_count x rel_err x energy, see amp_hessdown.h)
// and write a HESSDOWN selection (the experts whose full Hessian a targeted llama-amp-cal --hessdown-select pass should capture).
//
// Inputs (all existing artefacts, CPU only, no GPU):
//   --model   native GGUF (MXFP4 experts; the weights the energy term is measured on)
//   --cal     the main .ampcal (raw routing counts, Kish counts, the per-expert DIAGONAL Hessians the encoder uses today)
//   --plan    the M5 plan (which experts are cold)
//   --err-table  llama-m5-scan proxy table (rel_mse of the plan's cold tier per (layer, expert, down)); without it --no-err-table
//                makes rel_err = 1 for every expert (explicit, printed): score = hits x diagonal-weighted energy.
// Outputs: --out-tsv ranked table (every cold down expert), --out-sel selection of the top --frac (default 0.10) of the cold down experts,
// or --top N, or what fits --budget-gib of fp32 full Hessians (K*(K+1)/2*4 bytes each), whichever is given.

#include "amp_cal_format.h"
#include "amp_encfix_c.h"
#include "amp_hessdown.h"
#include "amp_m5_alloc.h"
#include "amp_portability.h"
#include "ggml.h"
#include "gguf.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <mutex>
#include <set>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace {

struct Args {
    std::string model, cal, plan, err_table, out_tsv, out_sel;
    bool        no_err_table = false;
    bool        allow_degraded_cal = false;
    bool        allow_ineligible_full_h = false;
    bool        strict_full_h = false;
    double      frac = 0.10;
    int64_t     top = 0;
    double      budget_gib = 0.0;
    int         threads = 8;
    std::string score_norm = "none";   // none | layer (score / that layer's total: removes the depth-wise activation scale)
};

void usage() {
    printf("llama-hessdown-rank --model native.gguf --cal main.ampcal --plan p.m5plan (--err-table scan.tsv | --no-err-table)\n"
           "                    --out-tsv ranked.tsv --out-sel sel.hdsel [--frac 0.10 | --top N | --budget-gib G] [--threads 8] [--score-norm none|layer] [--allow-degraded-cal] [--allow-ineligible-full-h]\n");
}

const char * expert_hess_action_name(amp::AmpExpertHessAction a) {
    switch (a) {
        case amp::AMP_EXPERT_HESS_PRIOR:          return "prior";
        case amp::AMP_EXPERT_HESS_RANK_DEFICIENT: return "rank_deficient";
        case amp::AMP_EXPERT_HESS_SHRUNK_OR_POOL: return "shrunk_or_pool";
        case amp::AMP_EXPERT_HESS_ELIGIBLE_FULL:  return "eligible_full";
        case amp::AMP_EXPERT_HESS_LOW_PR:         return "low_pr";
        case amp::AMP_EXPERT_HESS_LOW_DOC_DIV:    return "low_doc_div";
    }
    return "unknown";
}

bool parse(int argc, char ** argv, Args & a) {
    for (int i = 1; i < argc; ++i) {
        const std::string k = argv[i];
        auto nx = [&]() -> const char * { return (i + 1 < argc) ? argv[++i] : nullptr; };
        const char * v = nullptr;
        auto number = [](const char * value, auto & dst) {
            std::istringstream is(value);
            return (is >> dst) && is.eof() && dst > 0;
        };
        if (k == "--model" && (v = nx())) a.model = v;
        else if (k == "--cal" && (v = nx())) a.cal = v;
        else if (k == "--plan" && (v = nx())) a.plan = v;
        else if (k == "--err-table" && (v = nx())) a.err_table = v;
        else if (k == "--no-err-table") a.no_err_table = true;
        else if (k == "--allow-degraded-cal") a.allow_degraded_cal = true;
        else if (k == "--allow-ineligible-full-h") a.allow_ineligible_full_h = true;
        else if (k == "--strict-full-h") a.strict_full_h = true;
        else if (k == "--out-tsv" && (v = nx())) a.out_tsv = v;
        else if (k == "--out-sel" && (v = nx())) a.out_sel = v;
        else if (k == "--frac" && (v = nx())) { if (!number(v, a.frac)) return false; }
        else if (k == "--top" && (v = nx())) { if (!number(v, a.top)) return false; }
        else if (k == "--budget-gib" && (v = nx())) { if (!number(v, a.budget_gib)) return false; }
        else if (k == "--threads" && (v = nx())) { if (!number(v, a.threads)) return false; }
        else if (k == "--score-norm" && (v = nx())) a.score_norm = v;
        else { fprintf(stderr, "ERROR: unknown or incomplete argument '%s'\n", k.c_str()); return false; }
    }
    if (a.model.empty() || a.cal.empty() || a.plan.empty() || a.out_tsv.empty() || a.out_sel.empty()) return false;
    if (a.err_table.empty() == !a.no_err_table) { fprintf(stderr, "ERROR: give exactly one of --err-table / --no-err-table\n"); return false; }
    if (a.score_norm != "none" && a.score_norm != "layer") { fprintf(stderr, "ERROR: --score-norm none|layer\n"); return false; }
    if (a.budget_gib > 0.0 && (a.budget_gib * 1073741824.0 < 1.0 || a.budget_gib >= 17179869184.0)) return false;
    if (!(a.frac > 0.0 && a.frac <= 1.0)) { fprintf(stderr, "ERROR: --frac must be in (0, 1]\n"); return false; }
    return true;
}

} // namespace

int main(int argc, char ** argv) {
    Args a;
    if (!parse(argc, argv, a)) { usage(); return 2; }

    const auto clash = amp::amp_find_path_alias({ { "--out-tsv", a.out_tsv }, { "--out-sel", a.out_sel } },
                                                 { { "--model", a.model }, { "--cal", a.cal }, { "--plan", a.plan }, { "--err-table", a.err_table } });
    if (!clash.empty()) { fprintf(stderr, "ERROR: %s\n", clash.c_str()); return 2; }

    amp::AmpCalReader cal;
    std::string err;
    if (!cal.open(a.cal, &err)) { fprintf(stderr, "ERROR: --cal: %s\n", err.c_str()); return 2; }
    std::array<uint8_t, 32> mfp{}; uint64_t msz = 0;
    if (!amp::fingerprint_gguf_header(a.model, mfp, msz) || mfp != cal.meta().model_sha256) {
        fprintf(stderr, "ERROR: --cal was taken from another model than '%s' (fingerprint mismatch)\n", a.model.c_str());
        return 2;
    }
    const std::string cal_hex = amp::Sha256::to_hex(cal.meta_toc_sha256());
    const std::string model_hex = amp::Sha256::to_hex(cal.meta().model_sha256);

    amp::AmpM5Plan plan; int64_t latent = 0, ff = 0;
    if (!amp::amp_m5_read_plan(a.plan, plan, &latent, &ff, &err)) { fprintf(stderr, "ERROR: --plan: %s\n", err.c_str()); return 2; }
    if (!plan.ev_model.empty() && plan.ev_model != model_hex) {
        fprintf(stderr, "ERROR: model mismatch in the plan\n");
        return 2;
    }
    if (!amp::amp_check_degraded_cal(cal.meta(), a.cal, "calibration", a.allow_degraded_cal, &err)) {
        fprintf(stderr, "ERROR: %s\n", err.c_str());
        return 2;
    }
    if (!plan.ev_cal.empty() && plan.ev_cal != cal_hex) {
        fprintf(stderr, "ERROR: the plan was made from calibration %s but --cal is %s: the cold set would not match\n", plan.ev_cal.c_str(), cal_hex.c_str());
        return 2;
    }
    if (plan.ev_cal.empty()) printf("[hessdown-rank] WARNING: version-1 plan without evidence binding; cold set taken as written\n");

    // error table: (layer, expert) -> rel_mse of the plan's cold tier, down matrix
    std::map<std::pair<int, int>, double> errtab;
    if (!a.no_err_table) {
        std::array<uint8_t, 32> digest{};
        uint64_t bytes = 0;
        if (!plan.ev_err.empty() && (!amp::fingerprint_file_sha256(a.err_table, digest, bytes) || amp::Sha256::to_hex(digest) != plan.ev_err)) {
            fprintf(stderr, "ERROR: --err-table differs from the evidence bound to the plan\n");
            return 2;
        }
        std::ifstream f(a.err_table);
        if (!f) { fprintf(stderr, "ERROR: cannot open --err-table '%s'\n", a.err_table.c_str()); return 2; }
        std::string line;
        bool bound = false;
        while (std::getline(f, line)) {
            if (line.empty()) continue;
            if (line[0] == '#') {
                std::istringstream header(line.substr(1));
                std::string key, value;
                header >> key >> value;
                if (key == "model_fingerprint") {
                    if (value != model_hex) { fprintf(stderr, "ERROR: scan model fingerprint mismatch\n"); return 2; }
                    bound = true;
                }
                continue;
            }
            std::istringstream is(line);
            int L = -1, E = -1; std::string tier, matrix; double rel = 0.0;
            if (!(is >> L >> E >> tier >> rel >> matrix) || L < 0 || E < 0 || !std::isfinite(rel) || rel < 0.0) {
                fprintf(stderr, "ERROR: bad scan row '%s'\n", line.c_str());
                return 2;
            }
            if (tier != plan.tier_cold || matrix != "down") continue;
            std::string field, weighted;
            for (int i = 0; i < 5; ++i) is >> field;
            if (!(is >> weighted) || weighted != "1" || !errtab.emplace(std::make_pair(L, E), rel).second) {
                fprintf(stderr, "ERROR: expected one calibration-weighted down row per expert, got '%s'\n", line.c_str());
                return 2;
            }
        }
        if (!f.eof() || !bound) { fprintf(stderr, "ERROR: incomplete or unbound scan table\n"); return 2; }
        printf("[hessdown-rank] error table: %zu cold-tier (%s) down rows\n", errtab.size(), plan.tier_cold.c_str());
    } else {
        printf("[hessdown-rank] NOTE: --no-err-table: rel_err = 1 for every expert (score = hits x diagonal-weighted energy)\n");
    }

    struct gguf_init_params gp = { /*no_alloc=*/true, nullptr };
    struct ggml_context * meta_ctx = nullptr;
    gp.ctx = &meta_ctx;
    struct gguf_context * gf = gguf_init_from_file(a.model.c_str(), gp);
    if (!gf) { fprintf(stderr, "ERROR: cannot read GGUF '%s'\n", a.model.c_str()); return 2; }
    const size_t data_off = gguf_get_data_offset(gf);

    std::vector<amp::HdRankRow> rows;
    int64_t K_down = 0;
    std::set<int32_t> seen;
    for (const auto & lp : plan.layers) {
        if (!seen.insert(lp.layer_idx).second) { fprintf(stderr, "ERROR: duplicate layer in plan\n"); return 2; }
        const std::string name = "blk." + std::to_string(lp.layer_idx) + ".ffn_down_exps.weight";
        const int64_t tid = gguf_find_tensor(gf, name.c_str());
        const ggml_tensor * t = ggml_get_tensor(meta_ctx, name.c_str());
        if (tid < 0 || !t) { fprintf(stderr, "ERROR: '%s' not in the model\n", name.c_str()); return 2; }
        const int64_t K = t->ne[0], M = t->ne[1], E = t->ne[2];
        if (K != ff || M != latent || t->ne[3] != 1 || M > amp::AMPCAL_MAX_K || K > amp::AMPCAL_MAX_K || (uint64_t) M > SIZE_MAX / sizeof(float) / (uint64_t) K) {
            fprintf(stderr, "ERROR: unsupported or mismatched down shape for %s\n", name.c_str());
            return 2;
        }
        if (E != lp.n_expert || (int64_t) lp.is_hot.size() != E) { fprintf(stderr, "ERROR: %s: plan has %lld experts, model %lld\n", name.c_str(), (long long) lp.n_expert, (long long) E); return 2; }
        if (K_down == 0) K_down = K;
        if (K != K_down) { fprintf(stderr, "ERROR: ffn_down_exps K differs between layers (%lld vs %lld)\n", (long long) K, (long long) K_down); return 2; }
        const ggml_type_traits * tr = ggml_get_type_traits(t->type);
        if (!tr || !tr->to_float) { fprintf(stderr, "ERROR: %s: type %s has no to_float\n", name.c_str(), ggml_type_name(t->type)); return 2; }

        const uint32_t gid = cal.find_group_for_tensor(name);
        amp::AmpHessGroupData hg;
        if (gid == UINT32_MAX || !cal.load_hess_group(gid, hg, &err) || hg.K != K || hg.n_experts != E || hg.kind == amp::AMP_HESS_MOE_SUBSET_FULL ||
            hg.expert_counts.size() != (size_t) E || hg.raw_expert_counts.size() != (size_t) E) {
            fprintf(stderr, "ERROR: %s: no usable calibration group (%s)\n", name.c_str(), err.c_str());
            return 2;
        }
        if (hg.raw_counts_substituted) { fprintf(stderr, "ERROR: %s: the calibration's raw routing counts are a substitute (v2 file): usage ranking refused\n", name.c_str()); return 2; }

        std::vector<int64_t> cold;
        for (int64_t e = 0; e < E; ++e) if (!lp.is_hot[(size_t) e]) cold.push_back(e);
        const size_t slice = (size_t) M * ggml_row_size(t->type, K);
        const uint64_t base = (uint64_t) data_off + (uint64_t) gguf_get_tensor_offset(gf, tid);
        std::vector<amp::HdRankRow> lrows(cold.size());
        std::atomic<size_t> next{0};
        std::atomic<bool> bad{false};
        std::mutex emu;
        std::string werr;
        auto worker = [&]() {
            std::ifstream f(a.model, std::ios::binary);
            std::vector<uint8_t> buf(slice);
            std::vector<float> W((size_t) (M * K));
            std::vector<double> d;
            for (;;) {
                const size_t i = next.fetch_add(1);
                if (i >= cold.size() || bad) break;
                const int64_t e = cold[i];
                amp::HdRankRow r;
                r.layer = lp.layer_idx; r.expert = (int32_t) e;
                r.raw   = hg.raw_expert_counts[(size_t) e];
                r.n_eff = hg.expert_counts[(size_t) e];
                if (r.raw > 0) {
                    if (!r.n_eff || r.n_eff > r.raw || !amp::AmpCalReader::reconstruct_slice_diag(hg, e, d) || (int64_t) d.size() != K) {
                        std::lock_guard<std::mutex> lk(emu);
                        werr = name + " expert " + std::to_string(e) + ": invalid counts or diagonal";
                        bad = true;
                        break;
                    }
                    f.seekg((std::streamoff) (base + (uint64_t) e * slice), std::ios::beg);
                    f.read(reinterpret_cast<char *>(buf.data()), (std::streamsize) slice);
                    if (!f) { std::lock_guard<std::mutex> lk(emu); werr = "short read on " + name; bad = true; break; }
                    tr->to_float(buf.data(), W.data(), M * K);
                    r.energy = amp::hd_energy_diag(W.data(), M, K, d.data());
                }
                if (a.no_err_table) r.rel_err = 1.0;
                else {
                    auto it = errtab.find({ lp.layer_idx, (int) e });
                    if (it == errtab.end()) { std::lock_guard<std::mutex> lk(emu); werr = name + " expert " + std::to_string(e) + ": no " + plan.tier_cold + " down row in the error table"; bad = true; break; }
                    r.rel_err = it->second;
                }
                r.abs_err = r.rel_err * r.energy;
                r.score   = (double) r.raw * r.abs_err;
                if (!std::isfinite(r.score)) {
                    std::lock_guard<std::mutex> lk(emu);
                    werr = name + " expert " + std::to_string(e) + ": non-finite score";
                    bad = true;
                    break;
                }
                lrows[i] = r;
            }
        };
        std::vector<std::thread> pool;
        const int workers = std::min({ a.threads, (int) cold.size(), std::max(1, (int) std::thread::hardware_concurrency()) });
        for (int t2 = 0; t2 < workers; ++t2) pool.emplace_back(worker);
        for (auto & th : pool) th.join();
        if (bad) { fprintf(stderr, "ERROR: %s\n", werr.c_str()); return 2; }
        rows.insert(rows.end(), lrows.begin(), lrows.end());
        printf("[hessdown-rank] layer %d: %zu cold down experts\n", lp.layer_idx, cold.size());
        fflush(stdout);
    }
    if (rows.empty()) { fprintf(stderr, "ERROR: the plan has no cold experts\n"); return 2; }

    if (a.score_norm == "layer") {   // each expert's share of its own layer's total score (absolute scale differs ~300x across depth)
        std::map<int, double> lt;
        for (const auto & r : rows) lt[r.layer] += r.score;
        for (const auto & l : lt) if (!std::isfinite(l.second)) { fprintf(stderr, "ERROR: layer score overflow\n"); return 2; }
        for (auto & r : rows) r.score = lt[r.layer] > 0.0 ? r.score / lt[r.layer] : 0.0;
        printf("[hessdown-rank] --score-norm layer: score = share of the layer's total raw x rel_err x energy\n");
    }
    amp::hd_rank(rows);
    // Gate degenerate per-expert Hessians using amp_check_expert_full_h_eligibility().
    std::vector<amp::AmpExpertHessEligibility> eligs(rows.size());
    std::map<amp::AmpExpertHessAction, size_t> elig_all_hist;
    std::vector<amp::HdRankRow> eligible_rows;
    std::vector<size_t> eligible_idx;
    eligible_rows.reserve(rows.size());
    eligible_idx.reserve(rows.size());
    // Warn by default when cold experts fall below n_eff >= 4K (the reader already shrinks off-diagonals
    // by n/(n+aK)); pass --strict-full-h to hard-fail and exclude ineligible experts.
    const bool enforce_full_h = a.strict_full_h && !a.allow_ineligible_full_h;
    for (size_t i = 0; i < rows.size(); ++i) {
        eligs[i] = amp::amp_check_expert_full_h_eligibility(
                rows[i].n_eff, K_down, /*pr_ratio=*/-1.0, /*n_docs=*/0, /*max_doc_share=*/0.0, /*is_aligned=*/false);
        elig_all_hist[eligs[i].action]++;
        if (eligs[i].allow_individual_full || !enforce_full_h) {
            eligible_rows.push_back(rows[i]);
            eligible_idx.push_back(i);
        }
    }
    const size_t n_gated_out = rows.size() - eligible_rows.size();
    printf("[hessdown-rank] full-H eligibility (K=%lld, threshold n_eff>=4K=%lld, mode=%s): eligible_full=%zu shrunk_or_pool=%zu rank_deficient=%zu prior=%zu low_pr=%zu low_doc_div=%zu\n",
           (long long) K_down, (long long) (4 * K_down),
           enforce_full_h ? "strict" : "warn",
           elig_all_hist[amp::AMP_EXPERT_HESS_ELIGIBLE_FULL],
           elig_all_hist[amp::AMP_EXPERT_HESS_SHRUNK_OR_POOL],
           elig_all_hist[amp::AMP_EXPERT_HESS_RANK_DEFICIENT],
           elig_all_hist[amp::AMP_EXPERT_HESS_PRIOR],
           elig_all_hist[amp::AMP_EXPERT_HESS_LOW_PR],
           elig_all_hist[amp::AMP_EXPERT_HESS_LOW_DOC_DIV]);
    if (!enforce_full_h && elig_all_hist[amp::AMP_EXPERT_HESS_ELIGIBLE_FULL] < rows.size()) {
        printf("[hessdown-rank] WARNING: %zu/%zu cold expert(s) are below n_eff >= 4*K=%lld (off-diagonals shrunk via n/(n+aK); pass --strict-full-h to exclude them)\n",
               rows.size() - elig_all_hist[amp::AMP_EXPERT_HESS_ELIGIBLE_FULL], rows.size(), (long long) (4 * K_down));
    }
    if (eligible_rows.empty()) {
        fprintf(stderr, "ERROR: no cold down experts pass strict full-H eligibility (n_eff >= 4*K=%lld); gather more calibration tokens or omit --strict-full-h\n",
                (long long) (4 * K_down));
        return 2;
    }

    int64_t top = a.top;
    if (top <= 0 && a.budget_gib <= 0.0) top = std::max<int64_t>(1, std::llround(a.frac * (double) rows.size()));
    const uint64_t budget = a.budget_gib > 0.0 ? (uint64_t) (a.budget_gib * 1073741824.0) : 0u;
    size_t n_sel = amp::hd_select_count(eligible_rows, K_down, budget, top);
    while (n_sel > 0 && eligible_rows[n_sel - 1].score <= 0.0) --n_sel;
    if (n_sel == 0) { fprintf(stderr, "ERROR: the selection is empty (no positive scores or budget too small)\n"); return 2; }

    std::vector<uint8_t> selected(rows.size(), 0);
    std::map<amp::AmpExpertHessAction, size_t> elig_sel_hist;
    double tot = 0.0, sel_tot = 0.0;
    for (size_t i = 0; i < n_sel; ++i) {
        const size_t ri = eligible_idx[i];
        selected[ri] = 1;
        elig_sel_hist[eligs[ri].action]++;
    }
    for (size_t i = 0; i < rows.size(); ++i) { tot += rows[i].score; if (selected[i]) sel_tot += rows[i].score; }
    size_t n_def = 0;
    {
        std::ofstream o(a.out_tsv, std::ios::trunc);
        if (!o) { fprintf(stderr, "ERROR: cannot write '%s'\n", a.out_tsv.c_str()); return 2; }
        o << "# model " << model_hex << "\n# cal " << cal_hex << "\n# score = raw x rel_err x energy (diag-weighted), cold tier " << plan.tier_cold
          << ", score normalization " << a.score_norm << (a.no_err_table ? " (no error table: rel_err=1)" : "")
          << ", full_h_gate=" << (enforce_full_h ? "strict" : "warn_only") << "\n";
        o << "# rank\tlayer\texpert\traw\tn_eff\trel_err\tenergy\tabs_err\tscore\tcum_share\tselected\trank_deficient(raw<K)\tfull_h_action\tfull_h_eligible\toffdiag_shrink_w\n";
        double cum = 0.0;
        char line[640];
        for (size_t i = 0; i < rows.size(); ++i) {
            const auto & r = rows[i];
            const auto & el = eligs[i];
            cum += r.score;
            const bool sel = selected[i] != 0;
            const bool def = r.raw < (uint64_t) K_down;
            if (sel && def) ++n_def;
            std::snprintf(line, sizeof(line), "%zu\t%d\t%d\t%llu\t%llu\t%.6g\t%.6g\t%.6g\t%.6g\t%.6f\t%d\t%d\t%s\t%d\t%.4f\n", i, r.layer, r.expert,
                          (unsigned long long) r.raw, (unsigned long long) r.n_eff, r.rel_err, r.energy, r.abs_err, r.score,
                          tot > 0.0 ? cum / tot : 0.0, sel ? 1 : 0, def ? 1 : 0,
                          expert_hess_action_name(el.action), el.allow_individual_full ? 1 : 0, el.offdiag_shrink_w);
            o << line;
        }
        o.close();
        if (!o) { fprintf(stderr, "ERROR: write failed on '%s'\n", a.out_tsv.c_str()); return 2; }
    }
    amp::HdSelection sel;
    sel.model_hex = model_hex; sel.cal_hex = cal_hex; sel.K = K_down;
    for (size_t i = 0; i < n_sel; ++i) {
        const auto & r = eligible_rows[i];
        sel.entries.push_back({ r.layer, r.expert, r.score });
    }
    if (!amp::hd_write_selection(a.out_sel, sel, &err)) { fprintf(stderr, "ERROR: %s\n", err.c_str()); return 2; }
    std::map<int, int> per_layer;
    for (const auto & e : sel.entries) per_layer[e.layer]++;
    printf("[hessdown-rank] %zu cold down experts ranked (%zu gated out by eligibility); selected %zu (%.1f%%; eligible=%zu shrunk_or_pool=%zu rank_deficient=%zu) = %.2f GiB of fp32 full Hessians; they carry %.1f%% of the total score; "
           "%zu selected experts have fewer hits than K=%lld (rank-deficient raw Gram, the shrink + damping handle it); layers %zu, min/max per layer %d/%d; digest %s\n",
           rows.size(), n_gated_out, n_sel, 100.0 * (double) n_sel / (double) rows.size(),
           elig_sel_hist[amp::AMP_EXPERT_HESS_ELIGIBLE_FULL],
           elig_sel_hist[amp::AMP_EXPERT_HESS_SHRUNK_OR_POOL],
           elig_sel_hist[amp::AMP_EXPERT_HESS_RANK_DEFICIENT],
           (double) (n_sel * amp::hd_bytes_per_expert(K_down)) / 1073741824.0,
           tot > 0.0 ? 100.0 * sel_tot / tot : 0.0, n_def, (long long) K_down, per_layer.size(),
           per_layer.empty() ? 0 : std::min_element(per_layer.begin(), per_layer.end(), [](auto & x, auto & y) { return x.second < y.second; })->second,
           per_layer.empty() ? 0 : std::max_element(per_layer.begin(), per_layer.end(), [](auto & x, auto & y) { return x.second < y.second; })->second,
           amp::hd_selection_digest(sel).c_str());
    gguf_free(gf);
    ggml_free(meta_ctx);
    return 0;
}
