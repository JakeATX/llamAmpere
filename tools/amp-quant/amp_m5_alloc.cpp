#include "amp_m5_alloc.h"

#include "amp_portability.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <filesystem>
#include <iterator>
#include <sstream>

namespace fs = std::filesystem;

namespace amp {

namespace {

inline double clean(double v) { return (std::isfinite(v) && v > 0.0) ? v : 0.0; }

inline double err_of(const std::vector<double> & v, int64_t e, double dflt) {
    if (v.empty()) return dflt;
    const double x = v[(size_t) e];
    return std::isfinite(x) ? std::max(0.0, x) : dflt;
}

bool check_inputs(const std::vector<AmpM5LayerInput> & layers, const AmpM5AllocOptions & opt, std::string * err) {
    auto fail = [&](const std::string & m) { if (err) *err = m; return false; };
    if (layers.empty())                       return fail("m5 plan: no MoE layers");
    if (opt.bytes_cold == 0 || opt.bytes_hot <= opt.bytes_cold)
        return fail("m5 plan: need 0 < bytes_cold < bytes_hot per expert");
    if (opt.hot_step < 1 || opt.min_hot < 1 || opt.min_cold < 1)
        return fail("m5 plan: hot_step, min_hot and min_cold must be >= 1 (every layer keeps both groups)");
    for (const auto & L : layers) {
        const int64_t E = (int64_t) L.usage.size();
        if (E < 2 || E > 32767)               return fail("m5 plan: layer " + std::to_string(L.layer_idx) + " needs 2..32767 experts");
        if (!(L.sens > 0.0) || !std::isfinite(L.sens))
            return fail("m5 plan: layer " + std::to_string(L.layer_idx) + " sensitivity must be > 0");
        if (!L.err_hot.empty()  && (int64_t) L.err_hot.size()  != E)
            return fail("m5 plan: layer " + std::to_string(L.layer_idx) + " err_hot size mismatch");
        if (!L.err_cold.empty() && (int64_t) L.err_cold.size() != E)
            return fail("m5 plan: layer " + std::to_string(L.layer_idx) + " err_cold size mismatch");
    }
    return true;
}

double expert_gain(const AmpM5LayerInput & L, const AmpM5AllocOptions & opt, int64_t e) {
    const double g = clean(L.usage[(size_t) e]) * L.sens *
                     (err_of(L.err_cold, e, opt.err_cold_default) - err_of(L.err_hot, e, opt.err_hot_default));
    return std::isfinite(g) ? g : 0.0; // SIGNED: a lossy repack can be worse than staying cold, and the plan must see that
}

void finish_plan(const std::vector<AmpM5LayerInput> & layers, const AmpM5AllocOptions & opt, AmpM5Plan & out) {
    out.bytes = 0; out.loss = 0.0; out.n_hot_total = 0; out.n_cold_total = 0;
    for (auto & lp : out.layers) {
        out.bytes += (uint64_t) lp.n_hot * opt.bytes_hot + (uint64_t) lp.n_cold * opt.bytes_cold;
        out.n_hot_total  += lp.n_hot;
        out.n_cold_total += lp.n_cold;
    }
    out.loss = amp_m5_plan_loss(layers, opt, out);
    for (size_t i = 0; i < out.layers.size(); ++i) {
        const AmpM5LayerInput & L = layers[i];
        double s = 0.0;
        for (int64_t e = 0; e < out.layers[i].n_expert; ++e) {
            const double eh = err_of(L.err_hot,  e, opt.err_hot_default);
            const double ec = err_of(L.err_cold, e, opt.err_cold_default);
            s += clean(L.usage[(size_t) e]) * L.sens * (out.layers[i].is_hot[(size_t) e] ? eh : ec);
        }
        out.layers[i].loss = s;
    }
}

bool make_layer_plan(const AmpM5LayerInput & L, std::vector<uint8_t> is_hot, AmpM5LayerPlan & lp, std::string * err) {
    lp = {};
    lp.layer_idx = L.layer_idx;
    lp.n_expert  = (int64_t) L.usage.size();
    lp.is_hot    = std::move(is_hot);
    return amp_m5_build_perm(lp.is_hot, lp.perm, &lp.n_hot, &lp.n_cold, err);
}

} // namespace

bool amp_m5_build_perm(const std::vector<uint8_t> & is_hot, std::vector<uint16_t> & perm,
                       int64_t * n_hot, int64_t * n_cold, std::string * err) {
    const int64_t E = (int64_t) is_hot.size();
    if (E < 2 || E > 32767) {
        if (err) *err = "m5 perm: expert count must be 2..32767 for the u16 slot encoding";
        return false;
    }
    perm.assign((size_t) E, 0);
    int64_t h = 0, c = 0;
    for (int64_t e = 0; e < E; ++e) {
        if (is_hot[(size_t) e]) perm[(size_t) e] = (uint16_t) (h++ & 0x7FFF);
        else                    perm[(size_t) e] = (uint16_t) (0x8000u | (uint16_t) (c++ & 0x7FFF));
    }
    if (h == 0 || c == 0) {
        if (err) *err = "m5 perm: a layer must keep both a hot and a cold group";
        return false;
    }
    if (n_hot)  *n_hot  = h;
    if (n_cold) *n_cold = c;
    return true;
}

double amp_m5_plan_loss(const std::vector<AmpM5LayerInput> & layers, const AmpM5AllocOptions & opt, const AmpM5Plan & plan) {
    double s = 0.0;
    for (size_t i = 0; i < plan.layers.size() && i < layers.size(); ++i) {
        const AmpM5LayerInput & L = layers[i];
        for (int64_t e = 0; e < plan.layers[i].n_expert; ++e) {
            const double er = plan.layers[i].is_hot[(size_t) e] ? err_of(L.err_hot,  e, opt.err_hot_default)
                                                                 : err_of(L.err_cold, e, opt.err_cold_default);
            s += clean(L.usage[(size_t) e]) * L.sens * er;
        }
    }
    return s;
}

bool amp_m5_plan_experts(const std::vector<AmpM5LayerInput> & layers, const AmpM5AllocOptions & opt,
                         AmpM5Plan & out, std::string * err) {
    if (!check_inputs(layers, opt, err)) return false;
    auto fail = [&](const std::string & m) { if (err) *err = m; return false; };

    const int64_t step = opt.hot_step;
    const uint64_t delta = opt.bytes_hot - opt.bytes_cold;

    struct Work {
        std::vector<int64_t> order;      // experts, best gain first (ties: lower index first)
        std::vector<double>  step_gain;  // gain of each whole step in that order
        int64_t              min_steps = 0;
        int64_t              max_steps = 0;
        int64_t              taken     = 0; // steps beyond min_steps
    };
    std::vector<Work> W(layers.size());

    uint64_t base_bytes = 0, initial_extra = 0, max_extra = 0;
    for (size_t li = 0; li < layers.size(); ++li) {
        const AmpM5LayerInput & L = layers[li];
        const int64_t E = (int64_t) L.usage.size();
        Work & w = W[li];
        w.min_steps = (opt.min_hot + step - 1) / step;
        w.max_steps = (E - opt.min_cold) / step;
        if (w.min_steps > w.max_steps) {
            return fail("m5 plan: layer " + std::to_string(L.layer_idx) + " cannot keep min_hot=" + std::to_string(opt.min_hot) +
                        " and min_cold=" + std::to_string(opt.min_cold) + " with hot_step=" + std::to_string(opt.hot_step) +
                        " in " + std::to_string(E) + " experts");
        }
        std::vector<double> g((size_t) E);
        for (int64_t e = 0; e < E; ++e) g[(size_t) e] = expert_gain(L, opt, e);
        w.order.resize((size_t) E);
        for (int64_t e = 0; e < E; ++e) w.order[(size_t) e] = e;
        std::stable_sort(w.order.begin(), w.order.end(), [&](int64_t a, int64_t b) {
            if (g[(size_t) a] != g[(size_t) b]) return g[(size_t) a] > g[(size_t) b];
            return a < b;
        });
        w.step_gain.assign((size_t) w.max_steps, 0.0);
        for (int64_t s = 0; s < w.max_steps; ++s) {
            double acc = 0.0;
            for (int64_t k = 0; k < step; ++k) acc += g[(size_t) w.order[(size_t) (s * step + k)]];
            w.step_gain[(size_t) s] = acc;
        }
        base_bytes    += (uint64_t) E * opt.bytes_cold;
        initial_extra += (uint64_t) (w.min_steps * step) * delta;
        max_extra     += (uint64_t) (w.max_steps * step) * delta;
    }
    if (opt.budget_bytes < base_bytes + initial_extra) {
        return fail("m5 plan: budget " + std::to_string(opt.budget_bytes) + " B is below the floor " +
                    std::to_string(base_bytes + initial_extra) + " B (every expert cold plus min_hot hot experts per layer)");
    }

    struct Cand { double gain; size_t li; int64_t s; };
    std::vector<Cand> cand;
    for (size_t li = 0; li < layers.size(); ++li) {
        // Optional steps only while they lower the loss (gain > 0). Step gains are non-increasing inside a layer, so the
        // steps kept here are a prefix. The mandatory min_hot steps are taken regardless of sign.
        for (int64_t s = W[li].min_steps; s < W[li].max_steps; ++s) {
            if (W[li].step_gain[(size_t) s] > 0.0) cand.push_back({ W[li].step_gain[(size_t) s], li, s });
        }
    }
    std::stable_sort(cand.begin(), cand.end(), [](const Cand & a, const Cand & b) {
        if (a.gain != b.gain) return a.gain > b.gain;
        if (a.li != b.li)     return a.li < b.li;
        return a.s < b.s;
    });
    const uint64_t room = opt.budget_bytes - base_bytes - initial_extra;
    uint64_t n_take = room / ((uint64_t) step * delta);
    if (room >= max_extra - initial_extra) n_take = cand.size(); // everything that still helps fits
    n_take = std::min<uint64_t>(n_take, cand.size());
    for (uint64_t i = 0; i < n_take; ++i) W[cand[(size_t) i].li].taken += 1; // prefix per layer: gains are non-increasing in s

    out = {};
    out.budget = opt.budget_bytes;
    out.layers.resize(layers.size());
    for (size_t li = 0; li < layers.size(); ++li) {
        const int64_t E = (int64_t) layers[li].usage.size();
        const int64_t n_hot = (W[li].min_steps + W[li].taken) * step;
        std::vector<uint8_t> is_hot((size_t) E, 0);
        for (int64_t k = 0; k < n_hot; ++k) is_hot[(size_t) W[li].order[(size_t) k]] = 1;
        std::string perr;
        if (!make_layer_plan(layers[li], std::move(is_hot), out.layers[li], &perr)) return fail(perr);
    }
    finish_plan(layers, opt, out);
    return true;
}

bool amp_m5_plan_whole_layer(const std::vector<AmpM5LayerInput> & layers, const AmpM5AllocOptions & opt,
                             AmpM5Plan & out, std::string * err) {
    if (!check_inputs(layers, opt, err)) return false;
    uint64_t base_bytes = 0;
    std::vector<double> gain(layers.size(), 0.0);
    for (size_t li = 0; li < layers.size(); ++li) {
        const int64_t E = (int64_t) layers[li].usage.size();
        base_bytes += (uint64_t) E * opt.bytes_cold;
        for (int64_t e = 0; e < E; ++e) gain[li] += expert_gain(layers[li], opt, e);
    }
    if (opt.budget_bytes < base_bytes) {
        if (err) *err = "m5 plan (whole-layer): budget is below the all-cold floor";
        return false;
    }
    std::vector<size_t> order(layers.size());
    for (size_t i = 0; i < order.size(); ++i) order[i] = i;
    auto per_byte = [&](size_t li) {
        return gain[li] / (double) ((uint64_t) layers[li].usage.size() * (opt.bytes_hot - opt.bytes_cold));
    };
    std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) {
        const double pa = per_byte(a), pb = per_byte(b);
        if (pa != pb) return pa > pb;
        return a < b;
    });
    uint64_t room = opt.budget_bytes - base_bytes;
    std::vector<uint8_t> whole_hot(layers.size(), 0);
    for (size_t li : order) {
        const uint64_t cost = (uint64_t) layers[li].usage.size() * (opt.bytes_hot - opt.bytes_cold);
        if (gain[li] > 0.0 && cost <= room) { whole_hot[li] = 1; room -= cost; }
    }
    out = {};
    out.budget = opt.budget_bytes;
    out.layers.resize(layers.size());
    for (size_t li = 0; li < layers.size(); ++li) {
        AmpM5LayerPlan & lp = out.layers[li];
        lp.layer_idx = layers[li].layer_idx;
        lp.n_expert  = (int64_t) layers[li].usage.size();
        lp.is_hot.assign((size_t) lp.n_expert, whole_hot[li]);
        lp.n_hot  = whole_hot[li] ? lp.n_expert : 0;
        lp.n_cold = lp.n_expert - lp.n_hot;
        // no perm: a whole-layer plan is not a valid B2 split (that is the point of the comparison)
    }
    finish_plan(layers, opt, out);
    return true;
}

// -------------------------------------------------------------------------------------------------
// plan file
// -------------------------------------------------------------------------------------------------

bool amp_m5_plan_verify_bytes(const AmpM5Plan & plan, uint64_t bytes_hot, uint64_t bytes_cold, std::string * err) {
    auto fail = [&](const std::string & m) { if (err) *err = m; return false; };
    if (bytes_cold == 0 || bytes_hot <= bytes_cold)
        return fail("plan tiers '" + plan.tier_hot + "' / '" + plan.tier_cold + "': the hot tier (" + std::to_string(bytes_hot) +
                    " B per expert) must be larger than the cold tier (" + std::to_string(bytes_cold) + " B per expert); hot and cold look swapped");
    if (plan.version == 1) return true; // an old plan records no bytes; it is refused as unbound elsewhere unless explicitly allowed
    uint64_t sum = 0;
    for (const auto & lp : plan.layers) sum += (uint64_t) lp.n_hot * bytes_hot + (uint64_t) lp.n_cold * bytes_cold;
    if (plan.bytes != sum)
        return fail("plan records " + std::to_string(plan.bytes) + " expert bytes but its layers and tiers add up to " + std::to_string(sum));
    if (plan.budget < plan.bytes)
        return fail("plan budget " + std::to_string(plan.budget) + " B is below its own payload " + std::to_string(plan.bytes) + " B");
    return true;
}

bool amp_m5_write_plan(const std::string & path, const AmpM5Plan & plan, int64_t latent, int64_t ff, std::string * err) {
    const fs::path tmp = amp::make_unique_tmp_path(fs::path(path));
    std::ofstream f(tmp, std::ios::trunc);
    if (!f) { if (err) *err = "cannot open " + tmp.string() + " for writing"; return false; }
    std::ostringstream body;
    body << "M5PLAN 2\n";
    body << "tiers " << plan.tier_hot << " " << plan.tier_cold << "\n";
    body << "shape " << latent << " " << ff << " " << (plan.layers.empty() ? 0 : plan.layers[0].n_expert) << "\n";
    body << "budget " << plan.budget << " bytes " << plan.bytes << "\n";
    body << "model " << (plan.ev_model.empty() ? "none" : plan.ev_model) << "\n";
    body << "cal " << (plan.ev_cal.empty() ? "none" : plan.ev_cal) << "\n";
    body << "counts " << (plan.ev_counts.empty() ? "none" : plan.ev_counts) << "\n";
    body << "err " << (plan.ev_err.empty() ? "none" : plan.ev_err) << "\n";
    body << "policy " << (plan.ev_policy.empty() ? "none" : plan.ev_policy) << "\n";
    for (const auto & lp : plan.layers) {
        body << "layer " << lp.layer_idx << " " << lp.n_expert << " " << lp.n_hot << "\n";
        std::string s((size_t) lp.n_expert, 'C');
        for (int64_t e = 0; e < lp.n_expert; ++e) if (lp.is_hot[(size_t) e]) s[(size_t) e] = 'H';
        body << s << "\n";
    }
    {
        const std::string b = body.str();
        amp::Sha256 h;
        h.update(b.data(), b.size());
        f << b << "check " << amp::Sha256::to_hex(h.finish()) << "\n";
    }
    f.close();
    if (!f) { std::error_code ec; fs::remove(tmp, ec); if (err) *err = "write failed for " + tmp.string(); return false; }
    if (!amp::atomic_replace_file(tmp, fs::path(path))) { std::error_code ec; fs::remove(tmp, ec); if (err) *err = "replace failed for " + path; return false; }
    return true;
}

bool amp_m5_read_plan(const std::string & path, AmpM5Plan & plan, int64_t * latent, int64_t * ff, std::string * err) {
    auto fail = [&](const std::string & m) { if (err) *err = "m5 plan file " + path + ": " + m; return false; };
    std::ifstream raw(path, std::ios::binary);
    if (!raw) return fail("cannot open");
    const std::string all((std::istreambuf_iterator<char>(raw)), std::istreambuf_iterator<char>());
    std::istringstream f(all);
    std::string line;
    if (!std::getline(f, line) || (line != "M5PLAN 1" && line != "M5PLAN 2")) return fail("missing 'M5PLAN 1' or 'M5PLAN 2' header");
    const int version = (line == "M5PLAN 2") ? 2 : 1;
    plan = {};
    plan.version = version;
    if (version == 2) {
        // the last line is "check <sha256 of everything before it>": a hand edit (swapped tier names, flipped H/C) breaks it
        const size_t cpos = all.rfind("check ");
        if (cpos == std::string::npos || (cpos != 0 && all[cpos - 1] != '\n')) return fail("version 2 plan has no 'check' line (truncated or edited)");
        amp::Sha256 h;
        h.update(all.data(), cpos);
        std::string want = all.substr(cpos + 6);
        while (!want.empty() && (want.back() == '\n' || want.back() == '\r' || want.back() == ' ')) want.pop_back();
        if (want != amp::Sha256::to_hex(h.finish())) return fail("body checksum mismatch: the plan was edited after it was written");
        plan.body_checked = true;
    }
    int64_t lat = 0, ffd = 0, ne = 0;
    bool have_shape = false;
    while (std::getline(f, line)) {
        std::istringstream ss(line);
        std::string key;
        ss >> key;
        if (key == "tiers") {
            ss >> plan.tier_hot >> plan.tier_cold;
        } else if (key == "shape") {
            ss >> lat >> ffd >> ne;
            have_shape = true;
            if (lat <= 0 || ffd <= 0 || ne < 2 || ne > 32767) return fail("'shape' needs positive latent and ff and 2..32767 experts");
        } else if (key == "budget") {
            std::string kw; ss >> plan.budget >> kw >> plan.bytes;
        } else if (key == "model" || key == "cal" || key == "counts" || key == "err") {
            std::string v; ss >> v;
            if (v == "none") v.clear();
            (key == "model" ? plan.ev_model : key == "cal" ? plan.ev_cal : key == "counts" ? plan.ev_counts : plan.ev_err) = v;
        } else if (key == "policy") {
            std::getline(ss, plan.ev_policy);
            if (!plan.ev_policy.empty() && plan.ev_policy[0] == ' ') plan.ev_policy.erase(0, 1);
        } else if (key == "check") {
            // verified above
        } else if (key == "layer") {
            AmpM5LayerPlan lp;
            int64_t declared_hot = 0;
            ss >> lp.layer_idx >> lp.n_expert >> declared_hot;
            std::string hc;
            if (!have_shape) return fail("'layer' before 'shape'");
            if (lp.n_expert != ne) return fail("layer " + std::to_string(lp.layer_idx) + " has " + std::to_string(lp.n_expert) + " experts but the shape line says " + std::to_string(ne));
            if (!std::getline(f, hc) || (int64_t) hc.size() != lp.n_expert) return fail("bad H/C line for layer " + std::to_string(lp.layer_idx));
            lp.is_hot.assign((size_t) lp.n_expert, 0);
            for (int64_t e = 0; e < lp.n_expert; ++e) {
                if (hc[(size_t) e] == 'H') lp.is_hot[(size_t) e] = 1;
                else if (hc[(size_t) e] != 'C') return fail("layer " + std::to_string(lp.layer_idx) + ": only H and C allowed");
            }
            std::string perr;
            if (!amp_m5_build_perm(lp.is_hot, lp.perm, &lp.n_hot, &lp.n_cold, &perr)) return fail("layer " + std::to_string(lp.layer_idx) + ": " + perr);
            if (lp.n_hot != declared_hot) return fail("layer " + std::to_string(lp.layer_idx) + ": n_hot does not match the H count");
            plan.n_hot_total  += lp.n_hot;
            plan.n_cold_total += lp.n_cold;
            plan.layers.push_back(std::move(lp));
        } else if (!key.empty()) {
            return fail("unknown line '" + key + "'");
        }
    }
    if (plan.tier_hot.empty() || plan.tier_cold.empty()) return fail("missing 'tiers' line");
    if (!have_shape || plan.layers.empty()) return fail("missing 'shape' line or no layers");
    if (latent) *latent = lat;
    if (ff)     *ff     = ffd;
    return true;
}

} // namespace amp
