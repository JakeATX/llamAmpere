#include "amp_floor_meter.h"

#include "amp_mckp_alloc.h"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iterator>
#include <map>
#include <sstream>

namespace amp {

// SQNR on i.i.d. N(0,1) rows, 256 x 6656, unweighted (no Hessian), CPU encoder at c4b134f3a. The AI formats rotate
// with a Hadamard first: Student-t(5) rows measured the same within 0.05 dB, real Glimmer FFN rows within ~0.1 dB.
// Floor at R bpw = 6.0206 * R dB. Gaps: AIT2 0.6, AIT3 0.7, AIT4 0.86, AIT5_U 1.3, AI65NL 3.6, AI8H 4.0, k-quants 4.2-4.5.
AmpFloorFmt amp_floor_fmt(ggml_type type) {
    AmpFloorFmt f;
    f.bpw = amp_format_eff_bpw(type);
    auto set = [&](double db, bool trellis) { f.sqnr_db = db; f.measured = true; f.trellis = trellis; };
    switch (type) {
        case GGML_TYPE_AIT2_U2_512:  set(11.62, true); break;
        case GGML_TYPE_AIT2_U2:      set(11.62, true); break; // same trellis, 640-K header
        case GGML_TYPE_AIT2_U:       set(11.95, true); f.measured = false; break;
        case GGML_TYPE_AIF25_V3:
        case GGML_TYPE_AIF25_V3_128: set(14.58, true); break;
        case GGML_TYPE_AIT3_U2_512:  set(17.55, true); break;
        case GGML_TYPE_AIT3_U2:      set(17.55, true); break;
        case GGML_TYPE_AIT3_U:       set(17.90, true); f.measured = false; break;
        case GGML_TYPE_AIF35_V3:
        case GGML_TYPE_AIF35_V3_128: set(20.42, true); break;
        case GGML_TYPE_AIT4_U2_512:  set(23.41, true); break;
        case GGML_TYPE_AIT4_U2:      set(23.41, true); break;
        case GGML_TYPE_AIT4_U:       set(23.80, true); f.measured = false; break;
        case GGML_TYPE_AIT5V_U2_512: set(29.63, true); break;
        case GGML_TYPE_AIT4V_U2_512: set(23.66, true); break; // -10*log10(0.00430), Gaussian screen estimate
        case GGML_TYPE_AIT5_U:       set(29.53, true); break;
        case GGML_TYPE_AI65NL:       set(36.32, false); break;
        case GGML_TYPE_AI8H:         set(45.62, false); break;
        case GGML_TYPE_Q2_K:         set(10.57, false); break;
        case GGML_TYPE_Q3_K:         set(16.44, false); break;
        case GGML_TYPE_Q4_K:         set(22.93, false); break;
        case GGML_TYPE_Q5_K:         set(28.85, false); break;
        case GGML_TYPE_Q6_K:         set(35.02, false); break;
        case GGML_TYPE_Q8_0:         set(45.43, false); break;
        case GGML_TYPE_Q4_0:         set(21.31, false); break;
        case GGML_TYPE_Q5_0:         set(27.40, false); break;
        case GGML_TYPE_IQ4_NL:       set(22.37, false); break;
        case GGML_TYPE_IQ4_XS:       set(22.31, false); break;
        case GGML_TYPE_IQ2_S:        set(11.55, false); break;
        case GGML_TYPE_IQ3_XXS:      set(13.44, false); break;
        case GGML_TYPE_IQ3_S:        set(15.60, false); break;
        case GGML_TYPE_BF16:         f.sqnr_db = 52.0;  f.measured = false; break; // 8-bit mantissa, round-to-nearest
        case GGML_TYPE_F16:          f.sqnr_db = 70.0;  f.measured = false; break;
        case GGML_TYPE_F32:          f.sqnr_db = 150.0; f.measured = false; break;
        default:                     f.sqnr_db = 6.0206 * f.bpw - 4.5; f.measured = false; break;
    }
    return f;
}

double amp_floor_rel_mse(ggml_type type) {
    return std::pow(10.0, -amp_floor_fmt(type).sqnr_db / 10.0);
}

double amp_floor_pct(ggml_type type) {
    const AmpFloorFmt f = amp_floor_fmt(type);
    return 100.0 * std::pow(10.0, -(6.0206 * f.bpw - f.sqnr_db) / 10.0);
}

bool amp_floor_is_hilo(const AmpFloorTensor & t) {
    return t.type != GGML_TYPE_COUNT && t.type_lo != GGML_TYPE_COUNT && t.type_lo != t.type;
}

static double hilo_frac(const AmpFloorTensor & t) {
    return std::isfinite(t.hi_frac) ? std::clamp(t.hi_frac, 0.0, 1.0) : 0.0;
}

double amp_floor_tensor_rel_mse(const AmpFloorTensor & t) {
    if (!amp_floor_is_hilo(t)) return amp_floor_rel_mse(t.type);
    const double S = (t.hi_sens_share >= 0.0 && std::isfinite(t.hi_sens_share)) ? std::min(1.0, t.hi_sens_share) : hilo_frac(t);
    return S * amp_floor_rel_mse(t.type) + (1.0 - S) * amp_floor_rel_mse(t.type_lo);
}

double amp_floor_tensor_bpw(const AmpFloorTensor & t) {
    if (t.bytes > 0.0 && t.params > 0.0) return 8.0 * t.bytes / t.params;
    if (!amp_floor_is_hilo(t)) return amp_floor_fmt(t.type).bpw;
    const double f = hilo_frac(t);
    return f * amp_floor_fmt(t.type).bpw + (1.0 - f) * amp_floor_fmt(t.type_lo).bpw;
}

double amp_floor_tensor_pct(const AmpFloorTensor & t) {
    if (!amp_floor_is_hilo(t)) return amp_floor_pct(t.type);
    const double d = amp_floor_tensor_rel_mse(t);
    return d > 0.0 ? 100.0 * std::pow(4.0, -amp_floor_tensor_bpw(t)) / d : 0.0;
}

static std::string floor_type_name(ggml_type t) {
    if (t == GGML_TYPE_COUNT) return "none";
    const char * n = (t >= 0 && t < GGML_TYPE_COUNT) ? ggml_type_name(t) : nullptr;
    return n ? std::string(n) : "type" + std::to_string((int) t);
}

std::string amp_floor_type_str(const AmpFloorTensor & t) {
    if (!amp_floor_is_hilo(t)) return floor_type_name(t.type);
    char buf[160];
    snprintf(buf, sizeof buf, "hilo(%s:%s@%d%%)", floor_type_name(t.type).c_str(), floor_type_name(t.type_lo).c_str(), (int) std::lround(100.0 * hilo_frac(t)));
    return buf;
}

std::string amp_floor_group(const std::string & name) {
    if (name == "output.weight") return "output";
    if (name.rfind("token_embd", 0) == 0) return "token_embd";
    const size_t b = name.rfind(".weight");
    std::string stem = (b == std::string::npos) ? name : name.substr(0, b);
    // drop "blk.<n>." (and "blk.<n>.nextn." style prefixes keep their last component)
    const size_t dot = stem.rfind('.');
    std::string proj = (dot == std::string::npos) ? stem : stem.substr(dot + 1);
    if (proj.rfind("ssm_", 0) == 0) return "ssm";
    if (proj.empty()) return "other";
    static const char * known[] = {
        "ffn_up", "ffn_gate", "ffn_down", "attn_q", "attn_k", "attn_v", "attn_output", "attn_gate", "attn_qkv",
        "ffn_up_exps", "ffn_gate_exps", "ffn_down_exps", "ffn_up_shexp", "ffn_gate_shexp", "ffn_down_shexp",
        "attn_q_a", "attn_q_b", "attn_kv_a_mqa", "attn_kv_b", "ffn_gate_up_exps",
    };
    for (const char * k : known) if (proj == k) return proj;
    return "other";
}

// Per-weight sensitivity priors, relative to ffn_gate/ffn_up = 1. Fitted (with amp_floor_rel_mse) to the 52-layer
// error-attribution map of the 15.47 GiB Glimmer trellis file: AIT4 bucket (all gate/up + 25 down + 33 attn_gate)
// 96.1% of the KLD, AI65NL bucket (27 down + 39 attn_q) 2.3%, AI8H bucket (all attn_output/k/v + 13 attn_q +
// 19 attn_gate) 0.8%, Q6_K head 0.7%. These priors reproduce that map to within 1 point. They are coarse: the
// attribution has four buckets, not one number per projection, and layer position matters (full-attention layers
// and the first/last layers are more sensitive). Replace them with probes or a sensitivity file for real decisions.
double amp_floor_default_sens(const std::string & group) {
    if (group == "ffn_up" || group == "ffn_gate" || group == "ffn_up_exps" || group == "ffn_gate_exps" ||
        group == "ffn_gate_up_exps" || group == "ffn_up_shexp" || group == "ffn_gate_shexp") return 1.0;
    if (group == "ffn_down" || group == "ffn_down_exps" || group == "ffn_down_shexp") return 2.0;
    if (group == "attn_q" || group == "attn_gate" || group == "attn_q_a" || group == "attn_q_b") return 2.0;
    if (group == "attn_output" || group == "attn_k" || group == "attn_v" || group == "attn_qkv" ||
        group == "attn_kv_a_mqa" || group == "attn_kv_b") return 14.0;
    if (group == "output") return 1.4;
    if (group == "token_embd") return 0.2;
    return 2.0;
}

ggml_type amp_scalar_sketch_twin(ggml_type type, int64_t K) {
    ggml_type t = GGML_TYPE_COUNT;
    switch (type) {
        case GGML_TYPE_AIT2_U2: case GGML_TYPE_AIT2_U2_512: case GGML_TYPE_AIT2_U: t = GGML_TYPE_Q2_K; break;
        case GGML_TYPE_AIF25_V3: case GGML_TYPE_AIF25_V3_128:
        case GGML_TYPE_AIT3_U2: case GGML_TYPE_AIT3_U2_512: case GGML_TYPE_AIT3_U: t = GGML_TYPE_Q3_K; break;
        case GGML_TYPE_AIF35_V3: case GGML_TYPE_AIF35_V3_128:
        case GGML_TYPE_AIT4_U2: case GGML_TYPE_AIT4_U2_512: case GGML_TYPE_AIT4_U:
        case GGML_TYPE_AIT4V_U2_512: t = GGML_TYPE_Q4_K; break;
        case GGML_TYPE_AIT5_U:
        case GGML_TYPE_AIT5V_U2_512: t = GGML_TYPE_Q5_K; break;
        default: return GGML_TYPE_COUNT;
    }
    if (K > 0 && (K % 256) == 0) return t;
    // 32-wide fallbacks when K is not a multiple of 256
    if (K > 0 && (K % 32) == 0) {
        if (t == GGML_TYPE_Q2_K || t == GGML_TYPE_Q3_K || t == GGML_TYPE_Q4_K) return GGML_TYPE_Q4_0;
        return GGML_TYPE_Q5_0;
    }
    return GGML_TYPE_COUNT;
}

namespace {

constexpr double LN4 = 1.3862943611198906;

struct WfOut { double err = 0.0; std::vector<double> bpw; };

// Reverse water-filling: minimize sum_i a_i 4^-b_i subject to sum_i N_i b_i = B, b_i in [lo, hi]
// (a_i = s_i * N_i * 10^(gap/10)). Optimum: a_i 4^-b_i / N_i equal for every unclamped tensor.
WfOut waterfill(const std::vector<double> & N, const std::vector<double> & a, double B, double lo, double hi) {
    WfOut w;
    const size_t n = N.size();
    w.bpw.assign(n, lo);
    if (n == 0) return w;
    auto bits_at = [&](double log4theta, std::vector<double> * out) {
        double used = 0.0;
        for (size_t i = 0; i < n; ++i) {
            double b = lo;
            if (a[i] > 0.0 && N[i] > 0.0) b = std::log(a[i] / N[i]) / LN4 - log4theta;
            b = std::clamp(b, lo, hi);
            if (out) (*out)[i] = b;
            used += N[i] * b;
        }
        return used;
    };
    double l = -200.0, h = 200.0; // log4(theta) bracket; bits_at is non-increasing in log4theta
    for (int it = 0; it < 200; ++it) {
        const double m = 0.5 * (l + h);
        if (bits_at(m, nullptr) > B) l = m; else h = m;
    }
    bits_at(h, &w.bpw);
    for (size_t i = 0; i < n; ++i) w.err += a[i] * std::pow(4.0, -w.bpw[i]);
    return w;
}

std::string fmt_types(const std::map<std::string, int> & m) {
    std::string s;
    for (const auto & kv : m) {
        if (!s.empty()) s += ", ";
        s += kv.first + " x" + std::to_string(kv.second);
    }
    return s;
}

// Qualified (non-retired, Ampere) rungs the planner can pick for a dense 2D linear.
const double kRungs[] = { 2.03125, 2.5625, 3.03125, 3.5625, 4.03125, 5.03125, 6.5625, 6.625, 8.25 };

} // namespace

AmpFloorReport amp_floor_meter(const std::vector<AmpFloorTensor> & tensors_in, const AmpFloorOptions & opts) {
    AmpFloorReport rep;
    for (const auto & t0 : tensors_in) {
        AmpFloorTensor t = t0;
        if (t.group.empty()) t.group = amp_floor_group(t.name);
        if (opts.skip_token_embd && t.group == "token_embd") continue;
        if (t.params <= 0.0 || t.type == GGML_TYPE_COUNT) continue;
        if (t.sens < 0.0) {
            auto it = opts.sens_override.find(t.name);
            if (it == opts.sens_override.end()) it = opts.sens_override.find(t.group);
            t.sens = (it != opts.sens_override.end()) ? it->second : amp_floor_default_sens(t.group);
        }
        if (t.bytes <= 0.0) t.bytes = t.params * amp_floor_tensor_bpw(t) / 8.0;
        rep.tensors.push_back(t);
    }
    const size_t n = rep.tensors.size();
    rep.err.resize(n);
    std::vector<double> N(n), a_floor(n), a_prac(n);
    const double prac = std::pow(10.0, opts.practical_gap_db / 10.0);
    for (size_t i = 0; i < n; ++i) {
        const auto & t = rep.tensors[i];
        rep.err[i] = t.sens * t.params * amp_floor_tensor_rel_mse(t);
        rep.total_err += rep.err[i];
        rep.params += t.params;
        rep.bytes += t.bytes;
        N[i] = t.params;
        a_floor[i] = t.sens * t.params;
        a_prac[i]  = t.sens * t.params * prac;
    }
    rep.practical_gap_db = opts.practical_gap_db;
    if (n == 0 || rep.params <= 0.0) return rep;
    rep.bpw = 8.0 * rep.bytes / rep.params;
    const WfOut wf_floor = waterfill(N, a_floor, 8.0 * rep.bytes, 1.0, 16.0);
    const WfOut wf_prac  = waterfill(N, a_prac,  8.0 * rep.bytes, 1.0, 16.0);
    rep.wf_bpw           = wf_prac.bpw;
    rep.wf_err_floor     = wf_floor.err;
    rep.wf_err_practical = wf_prac.err;
    if (rep.total_err > 0.0) {
        rep.pct_to_floor     = 100.0 * rep.wf_err_floor / rep.total_err;
        rep.pct_to_practical = 100.0 * rep.wf_err_practical / rep.total_err;
    }
    if (opts.measured_total > 0.0 && rep.total_err > 0.0) rep.unit_scale = opts.measured_total / rep.total_err;

    // group rows
    std::map<std::string, AmpFloorGroupRow> g;
    std::map<std::string, std::map<std::string, int>> gtypes;
    std::map<std::string, double> g_pct_acc, g_wf_acc;
    for (size_t i = 0; i < n; ++i) {
        const auto & t = rep.tensors[i];
        auto & r = g[t.group];
        const double b = 8.0 * t.bytes / t.params;
        if (r.n == 0) { r.group = t.group; r.min_bpw = b; r.max_bpw = b; }
        r.n++;
        r.params += t.params;
        r.bytes  += t.bytes;
        r.err    += rep.err[i];
        r.min_bpw = std::min(r.min_bpw, b);
        r.max_bpw = std::max(r.max_bpw, b);
        g_pct_acc[t.group] += t.params * amp_floor_tensor_pct(t);
        g_wf_acc[t.group]  += t.params * rep.wf_bpw[i];
        gtypes[t.group][amp_floor_type_str(t)]++;
    }
    for (auto & kv : g) {
        auto & r = kv.second;
        r.bpw       = 8.0 * r.bytes / r.params;
        r.pct_floor = g_pct_acc[kv.first] / r.params;
        r.wf_bpw    = g_wf_acc[kv.first] / r.params;
        r.err_share = rep.total_err > 0.0 ? r.err / rep.total_err : 0.0;
        r.types     = fmt_types(gtypes[kv.first]);
        rep.groups.push_back(r);
    }
    std::sort(rep.groups.begin(), rep.groups.end(),
              [](const AmpFloorGroupRow & x, const AmpFloorGroupRow & y) { return x.err_share > y.err_share; });

    // Warning 1: per-weight error-rate imbalance between big groups. At the optimum every weight carries the same
    // error (d err / d bit = -ln4 * err), so a ratio R between two groups means ~log4(R) bits sit on the wrong side.
    std::vector<const AmpFloorGroupRow *> big;
    for (const auto & r : rep.groups) if (r.params >= opts.big_group_frac * rep.params && r.err > 0.0) big.push_back(&r);
    if (big.size() >= 2) {
        double rmax = 0.0, rmin = 1e300;
        for (auto * r : big) { const double rate = r->err / r->params; rmax = std::max(rmax, rate); rmin = std::min(rmin, rate); }
        const double ratio = rmax / rmin;
        if (ratio > opts.imbalance_ratio) {
            const double mid = std::sqrt(rmax * rmin);
            double hp = 0.0, he = 0.0, hb = 0.0, lo_b = 1e9, hi_b = 0.0;
            std::string hi_names, lo_names;
            for (auto * r : big) {
                if (r->err / r->params >= mid) {
                    hp += r->params; he += r->err; hb += r->bytes;
                    hi_names += (hi_names.empty() ? "" : "/") + r->group;
                } else {
                    lo_b = std::min(lo_b, r->min_bpw); hi_b = std::max(hi_b, r->max_bpw);
                    lo_names += (lo_names.empty() ? "" : "/") + r->group;
                }
            }
            char buf[768];
            snprintf(buf, sizeof buf,
                     "WARNING: %.0f%% of weights (%s) at %.2f bpw projected ~%.0f%% of total error while %s %s at %.2f-%.2f bpw! "
                     "Per-weight error differs %.1fx (~%.1f bits misplaced); the same bytes spread optimally project %.0f%% of this plan's error.",
                     100.0 * hp / rep.params, hi_names.c_str(), 8.0 * hb / hp, 100.0 * he / rep.total_err,
                     lo_names.c_str(), lo_names.find('/') == std::string::npos ? "sits" : "sit", lo_b, hi_b, ratio, std::log(ratio) / LN4,
                     rep.total_err > 0 ? 100.0 * rep.wf_err_practical / rep.total_err : 0.0);
            rep.warnings.emplace_back(buf);
        }
    }
    // Warning 2: water-filled rate lands in a hole of the qualified rung ladder. Any rate the plan already uses counts
    // as an available rung (a plan that carries a 5-bit type has no 5-bit hole).
    std::vector<double> rungs(std::begin(kRungs), std::end(kRungs));
    for (const auto & r : rep.groups) { rungs.push_back(r.min_bpw); rungs.push_back(r.max_bpw); }
    for (const auto & r : rep.groups) {
        if (r.params < opts.big_group_frac * rep.params) continue;
        double below = 0.0, above = 99.0;
        for (double q : rungs) { if (q <= r.wf_bpw) below = std::max(below, q); else above = std::min(above, q); }
        if (above < 90.0 && below > 0.0 && above - below > 1.5 && r.wf_bpw - below > 0.4 && above - r.wf_bpw > 0.4) {
            char buf[384];
            snprintf(buf, sizeof buf,
                     "WARNING: %s wants ~%.2f bpw at these bytes but the qualified ladder jumps %.2f -> %.2f bpw "
                     "(a %.1f-bit hole%s).", r.group.c_str(), r.wf_bpw, below, above, above - below,
                     below < 5.0 && above > 5.25 ? ": no 5-bit rung" : "");
            rep.warnings.emplace_back(buf);
        }
    }
    return rep;
}

double amp_floor_plan_ratio(const std::vector<AmpFloorTensor> & a, const std::vector<AmpFloorTensor> & b,
                            const AmpFloorOptions & opts) {
    const AmpFloorReport ra = amp_floor_meter(a, opts);
    const AmpFloorReport rb = amp_floor_meter(b, opts);
    return ra.total_err > 0.0 ? rb.total_err / ra.total_err : 0.0;
}

void amp_floor_print(const AmpFloorReport & rep, FILE * out, bool per_tensor, const char * tag) {
    if (!out) return;
    const double GiB = 1024.0 * 1024.0 * 1024.0;
    fprintf(out, "[%s] %zu tensors, %.3f B weights, %.3f GiB, %.3f bpw (token_embd excluded). Error units are relative "
                 "(s * N * D): shares and ratios only%s.\n",
            tag, rep.tensors.size(), rep.params / 1e9, rep.bytes / GiB, rep.bpw,
            rep.unit_scale > 0.0 ? "; absolute KLD scaled to the measured total" : "");
    fprintf(out, "[%s] %-14s %4s %9s %8s %13s %7s %8s %9s %8s  %s\n", tag,
            "group", "n", "weights", "GiB", "bpw(min-max)", "%floor", "err%", "err/wt", "wf-bpw", "formats");
    double ref_rate = 0.0;
    for (const auto & r : rep.groups) if (r.group == "ffn_up" || r.group == "ffn_gate") { ref_rate = r.err / r.params; break; }
    if (ref_rate <= 0.0 && !rep.groups.empty()) ref_rate = rep.groups.front().err / rep.groups.front().params;
    for (const auto & r : rep.groups) {
        char bb[32];
        snprintf(bb, sizeof bb, "%.2f-%.2f", r.min_bpw, r.max_bpw);
        fprintf(out, "[%s] %-14s %4d %8.3fB %8.3f %6.2f %-6s %6.1f%% %7.2f%% %8.3fx %8.2f  %s\n", tag,
                r.group.c_str(), r.n, r.params / 1e9, r.bytes / GiB, r.bpw, bb, r.pct_floor, 100.0 * r.err_share,
                ref_rate > 0.0 ? (r.err / r.params) / ref_rate : 0.0, r.wf_bpw, r.types.c_str());
        if (rep.unit_scale > 0.0) fprintf(out, "[%s] %-14s      projected KLD %.6f\n", tag, "", r.err * rep.unit_scale);
    }
    fprintf(out, "[%s] MODEL: %% to floor (same bytes, optimal spread, formats at the Gaussian floor) = %.1f%%; "
                 "%% to practical trellis floor (gap %.2f dB) = %.1f%%. Optimal spread projects %.2fx less error.\n",
            tag, rep.pct_to_floor, rep.practical_gap_db, rep.pct_to_practical,
            rep.wf_err_practical > 0.0 ? rep.total_err / rep.wf_err_practical : 0.0);
    if (rep.unit_scale > 0.0) {
        fprintf(out, "[%s] MODEL: measured %.6f; optimal spread at practical efficiency would project %.6f; at the floor %.6f.\n",
                tag, rep.total_err * rep.unit_scale, rep.wf_err_practical * rep.unit_scale, rep.wf_err_floor * rep.unit_scale);
    }
    if (per_tensor) {
        fprintf(out, "[%s] %-40s %-12s %7s %7s %8s %8s %7s\n", tag, "tensor", "type", "bpw", "%floor", "sens", "err%", "wf-bpw");
        for (size_t i = 0; i < rep.tensors.size(); ++i) {
            const auto & t = rep.tensors[i];
            fprintf(out, "[%s] %-40s %-12s %7.3f %6.1f%% %8.3f %7.3f%% %7.2f\n", tag, t.name.c_str(), amp_floor_type_str(t).c_str(),
                    8.0 * t.bytes / t.params, amp_floor_tensor_pct(t), t.sens,
                    rep.total_err > 0.0 ? 100.0 * rep.err[i] / rep.total_err : 0.0, rep.wf_bpw[i]);
        }
    }
    for (const auto & w : rep.warnings) fprintf(out, "[%s] %s\n", tag, w.c_str());
}

bool amp_floor_load_sens(const std::string & path, std::unordered_map<std::string, double> & out, std::string * err) {
    std::ifstream f(path);
    if (!f) { if (err) *err = "cannot open '" + path + "'"; return false; }
    std::string line;
    int ln = 0;
    while (std::getline(f, line)) {
        ++ln;
        const size_t h = line.find('#');
        if (h != std::string::npos) line.resize(h);
        std::istringstream ss(line);
        std::string name;
        double v = 0.0;
        if (!(ss >> name)) continue;
        if (!(ss >> v) || !std::isfinite(v) || v < 0.0) {
            if (err) *err = "line " + std::to_string(ln) + ": expected '<name> <sensitivity >= 0>'";
            return false;
        }
        out[name] = v;
    }
    return true;
}

} // namespace amp
