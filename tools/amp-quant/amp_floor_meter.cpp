#include "amp_floor_meter.h"

#include "amp_mckp_alloc.h"
#include "amp_portability.h"

#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <map>
#include <sstream>

namespace amp {

// SQNR on i.i.d. N(0,1) rows, 256 x 6656, unweighted (no Hessian), CPU encoder at c4b134f3a. The AI formats rotate
// with a Hadamard first: Student-t(5) rows measured the same within 0.05 dB, real Glimmer FFN rows within ~0.1 dB.
// NOTE: Unweighted Gaussian numbers are PLACEHOLDER distortions for allocation; replace with Hessian-weighted
// relative MSE on real target-model rows (e.g. Stage B Nano rows) before production multi-tier encodes.
// Floor at R bpw = 6.0206 * R dB. Gaps: AIT2 0.6, AIT3 0.7, AIT4 0.86, AIT5_U 1.3, AI65NL 3.6, AI8H 4.0, k-quants 4.2-4.5.
AmpFloorFmt amp_floor_fmt(ggml_type type) {
    AmpFloorFmt f;
    f.bpw = amp_format_eff_bpw(type);
    auto set = [&](double db, bool trellis) { f.sqnr_db = db; f.measured = true; f.trellis = trellis; };
    switch (type) {
        case GGML_TYPE_AIF175_U2:    set(10.05, true); break; // Gaussian 32x1024 cos~0.9493 -> ~10.05 dB (1.78125 bpw)
        // Vernier formats measured unweighted on 256x6656 i.i.d. N(0,1) rows (RTX 3090, exact row sizes at K=6656).
        case GGML_TYPE_AIT175V:      f.bpw = 1.75721; set(10.05, true); break; // 10.048 dB, rel MSE 0.0988912 (88.5% floor)
        case GGML_TYPE_AIT2V:        f.bpw = 2.00721; set(11.53, true); break; // 11.533 dB, rel MSE 0.0702563 (88.1% floor)
        case GGML_TYPE_AIT2_U2_512:  set(11.62, true); break;
        case GGML_TYPE_AIT2_U2:      set(11.62, true); break; // same trellis, 640-K header
        case GGML_TYPE_AIT2_U:       set(11.95, true); f.measured = false; break;
        case GGML_TYPE_AIT25V:       f.bpw = 2.50962; set(14.52, true); break; // 14.523 dB, rel MSE 0.0352951 (87.4% floor)
        case GGML_TYPE_AIT25V2:      f.bpw = 2.50481; set(14.68, true); break; // 14.683 dB, rel MSE 0.0340183 (91.3% floor)
        case GGML_TYPE_AIF25_V3:
        case GGML_TYPE_AIF25_V3_128: set(14.58, true); break;
        case GGML_TYPE_AIT3V:        f.bpw = 3.00240; set(17.33, true); break; // 17.329 dB, rel MSE 0.0184971 (84.2% floor)
        case GGML_TYPE_AIT3V2:       f.bpw = 3.00240; set(17.68, true); break; // 17.681 dB, rel MSE 0.0170580 (91.3% floor)
        case GGML_TYPE_AIT3_U2_512:  set(17.55, true); break;
        case GGML_TYPE_AIT3_U2:      set(17.55, true); break;
        case GGML_TYPE_AIT3_U:       set(17.90, true); f.measured = false; break;
        case GGML_TYPE_AIT35V:       f.bpw = 3.50481; set(20.38, true); break; // 20.384 dB, rel MSE 0.0091532 (84.8% floor)
        case GGML_TYPE_AIT35V2:      f.bpw = 3.50481; set(20.67, true); break; // 20.667 dB, rel MSE 0.0085770 (90.5% floor)
        case GGML_TYPE_AIF35_V3:
        case GGML_TYPE_AIF35_V3_128: set(20.42, true); break;
        case GGML_TYPE_AIT4_U2_512:  set(23.41, true); break;
        case GGML_TYPE_AIT4_U2:      set(23.41, true); break;
        case GGML_TYPE_AIT4_U:       set(23.80, true); f.measured = false; break;
        case GGML_TYPE_AIT5V_U2_512: set(29.59, true); break; // rel MSE 0.0011013 (CPU) / 0.0010976 (CUDA), starts=1 keep=1024
        case GGML_TYPE_AIT4V_U2_512: set(23.62, true); break; // rel MSE 0.0043442, starts=1 keep=1024
        case GGML_TYPE_S4G64:        f.bpw = 4.25000; set(20.49, false); break; // D*H64 G64 signed INT4, 256x6656 N(0,1), rel MSE 0.008939 (30.9% floor)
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

double amp_floor_rel_mse_vs_parent(ggml_type type, ggml_type parent_type) {
    if (type == parent_type) return 0.0;
    return amp_floor_rel_mse(type);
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
    snprintf(buf, sizeof buf, "%s(%s:%s@%d%%)", t.expert_split ? "b2" : "hilo", floor_type_name(t.type).c_str(), floor_type_name(t.type_lo).c_str(), (int) std::lround(100.0 * hilo_frac(t)));
    return buf;
}

std::string amp_floor_group(const std::string & name) {
    if (name == "output.weight") return "output";
    if (amp_is_host_table(name, false)) return "per_layer_token_embd";
    if (name.rfind("token_embd", 0) == 0) return "token_embd";
    const size_t b = name.rfind(".weight");
    std::string stem = (b == std::string::npos) ? name : name.substr(0, b);
    // drop "blk.<n>." (and "blk.<n>.nextn." style prefixes keep their last component)
    const size_t dot = stem.rfind('.');
    std::string proj = (dot == std::string::npos) ? stem : stem.substr(dot + 1);
    if (proj.rfind("ssm_", 0) == 0) return "ssm";
    if (proj.empty()) return "other";
    static const char * known[] = {
        "ffn_up", "ffn_gate", "ffn_down", "attn_q", "attn_k", "attn_v", "attn_output", "attn_gate", "attn_qkv", "attn_qkv_gate",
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
// NOTE: The 2.0 down prior below is a coarse legacy Glimmer fit — do NOT use it as a Nano
// up/down role multiplier; Nano P5 uses measured per-role raw_trace or explicit per-layer 1:1.
double amp_floor_default_sens(const std::string & group) {
    if (group == "ffn_up" || group == "ffn_gate" || group == "ffn_up_exps" || group == "ffn_gate_exps" ||
        group == "ffn_gate_up_exps" || group == "ffn_up_shexp" || group == "ffn_gate_shexp") return 1.0;
    if (group == "ffn_down" || group == "ffn_down_exps" || group == "ffn_down_shexp") return 2.0;
    if (group == "attn_q" || group == "attn_gate" || group == "attn_q_a" || group == "attn_q_b") return 2.0;
    if (group == "attn_output" || group == "attn_k" || group == "attn_v" || group == "attn_qkv" || group == "attn_qkv_gate" ||
        group == "attn_kv_a_mqa" || group == "attn_kv_b") return 14.0;
    if (group == "output") return 1.4;
    if (group == "token_embd") return 0.2;
    return 2.0;
}

double amp_floor_prior(const std::string & name, const std::string & group,
                       const std::unordered_map<std::string, double> & params) {
    const double prior = amp_floor_default_sens(group);
    if (group != "attn_k" && group != "attn_v") return prior;
    // A shared key or value feeds multiple query heads. Estimate fan-out from the paired projection sizes when probes are absent.
    const auto kv = params.find(name);
    const size_t pos = name.rfind(group);
    if (kv == params.end() || kv->second <= 0.0 || pos == std::string::npos) return prior;
    const auto q = params.find(std::string(name).replace(pos, group.size(), "attn_q"));
    return q == params.end() ? prior : prior * std::max(1.0, q->second / kv->second);
}

ggml_type amp_scalar_sketch_twin(ggml_type type, int64_t K) {
    ggml_type t = GGML_TYPE_COUNT;
    switch (type) {
        case GGML_TYPE_AIT175V: case GGML_TYPE_AIT2V:
        case GGML_TYPE_AIT2_U2: case GGML_TYPE_AIT2_U2_512: case GGML_TYPE_AIT2_U: t = GGML_TYPE_Q2_K; break;
        case GGML_TYPE_AIT25V: case GGML_TYPE_AIT25V2:
        case GGML_TYPE_AIF25_V3: case GGML_TYPE_AIF25_V3_128:
        case GGML_TYPE_AIT3V: case GGML_TYPE_AIT3V2:
        case GGML_TYPE_AIT3_U2: case GGML_TYPE_AIT3_U2_512: case GGML_TYPE_AIT3_U: t = GGML_TYPE_Q3_K; break;
        case GGML_TYPE_AIT35V: case GGML_TYPE_AIT35V2:
        case GGML_TYPE_AIF35_V3: case GGML_TYPE_AIF35_V3_128:
        case GGML_TYPE_AIT4_U2: case GGML_TYPE_AIT4_U2_512: case GGML_TYPE_AIT4_U:
        case GGML_TYPE_AIT4V_U2_512: case GGML_TYPE_S4G64: t = GGML_TYPE_Q4_K; break;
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

} // namespace

AmpFloorReport amp_floor_meter(const std::vector<AmpFloorTensor> & tensors_in, const AmpFloorOptions & opts) {
    AmpFloorReport rep;
    std::unordered_map<std::string, double> params;
    for (const auto & t : tensors_in) params[t.name] = t.params;
    for (const auto & t0 : tensors_in) {
        AmpFloorTensor t = t0;
        if (t.group.empty()) t.group = amp_floor_group(t.name);
        if (opts.skip_token_embd && (t.group == "token_embd" || amp_is_host_table(t.name, true))) continue;
        if (t.params <= 0.0 || t.type == GGML_TYPE_COUNT) continue;
        if (t.sens < 0.0) {
            auto it = opts.sens_override.find(t.name);
            if (it == opts.sens_override.end()) it = opts.sens_override.find(t.group);
            t.sens = (it != opts.sens_override.end()) ? it->second : amp_floor_prior(t.name, t.group, params);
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
    std::vector<double> rungs = { amp_format_eff_bpw(GGML_TYPE_Q6_K), amp_format_eff_bpw(GGML_TYPE_AI8H), amp_format_eff_bpw(GGML_TYPE_F16) };
    for (ggml_type t : kRungs) rungs.push_back(amp_format_eff_bpw(t));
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
    fprintf(out, "[%s] %zu tensors, %.3f B weights, %.3f GiB, %.3f bpw. Error units are relative "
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

AmpFloorProbe amp_floor_probe(const AmpProbeRecord & p) {
    // Older records without a strength used the uniform reference probe.
    return { p.tensor_name, p.layer_idx, p.delta_kld, p.probe_rel_mse == 0.0 ? 0.015 : p.probe_rel_mse,
             p.is_measured == AMP_PROBE_BELOW_FLOOR };
}

bool amp_floor_sens_from_probes(const std::vector<AmpFloorProbe> & probes,
                                const std::unordered_map<std::string, double> & params,
                                std::vector<AmpFloorProbeSens> & out, std::string * err, double * ref_out) {
    out.clear();
    if (ref_out) *ref_out = 0.0;
    for (const auto & p : probes) {
        const auto it = params.find(p.name);
        if (it == params.end() || !(it->second > 0.0)) continue;
        if (!(p.rel_mse > 0.0) || !std::isfinite(p.rel_mse) || !std::isfinite(p.delta_kld)) continue;
        AmpFloorProbeSens s;
        s.name      = p.name;
        s.group     = amp_floor_group(p.name);
        s.layer     = p.layer;
        s.params    = it->second;
        s.delta_kld = std::max(0.0, p.delta_kld);
        s.sens      = s.delta_kld / (p.rel_mse * s.params);
        if (!std::isfinite(s.sens)) continue;
        s.below_floor = p.below_floor || s.delta_kld <= 1e-9;
        out.push_back(s);
    }
    if (out.empty()) { if (err) *err = "no measured probe matches a tensor of this model"; return false; }
    auto reference = [&]() {
        double sw[3] = {}, n[3] = {};
        for (const auto & s : out) {
            if (s.below_floor) continue;
            const auto & g = s.group;
            const int i = (g == "ffn_gate" || g == "ffn_up") ? 0 :
                          (g == "ffn_gate_exps" || g == "ffn_up_exps" || g == "ffn_gate_up_exps") ? 1 : 2;
            sw[i] += s.sens * s.params;
            n[i] += s.params;
        }
        for (int i = 0; i < 3; ++i) if (sw[i] > 0.0) return sw[i] / n[i];
        return 0.0;
    };
    const double ref = reference();
    if (!(ref > 0.0) || !std::isfinite(ref)) {
        if (err) *err = "no probe above the measurement floor";
        return false;
    }
    if (ref_out) *ref_out = ref;
    std::unordered_map<std::string, std::vector<double>> by_group;
    for (auto & s : out) {
        s.sens /= ref;
        s.below_floor |= s.sens <= 1e-4;
        if (!s.below_floor) by_group[s.group].push_back(s.sens);
    }
    for (auto & kv : by_group) std::sort(kv.second.begin(), kv.second.end());
    for (auto & s : out) {
        if (!s.below_floor) continue;
        const auto & v = by_group[s.group];
        const double median = v.empty() ? amp_floor_prior(s.name, s.group, params)
                                        : 0.5 * (v[(v.size() - 1) / 2] + v[v.size() / 2]);
        s.sens = std::max(s.sens, 0.30 * median);
    }
    return true;
}

bool amp_floor_write_sens(const std::string & path, const std::vector<AmpFloorProbeSens> & sens,
                          const std::string & header, std::string * err) {
    const std::filesystem::path dst(path), tmp(path + ".tmp");
    {
        FILE * f = fopen(tmp.string().c_str(), "w");
        if (!f) { if (err) *err = "cannot write '" + tmp.string() + "'"; return false; }
        std::istringstream hs(header);
        std::string hl;
        while (std::getline(hs, hl)) fprintf(f, "# %s\n", hl.c_str());
        fprintf(f, "# <tensor> <per-weight sensitivity, ffn_gate/ffn_up mean = 1>  # layer group params probe_delta_kld\n");
        for (const auto & s : sens) {
            fprintf(f, "%s %.9g  # %d %s %.0f %.9g\n", s.name.c_str(), s.sens, s.layer, s.group.c_str(), s.params, s.delta_kld);
        }
        const bool ok = fflush(f) == 0 && !ferror(f);
        fclose(f);
        if (!ok) { if (err) *err = "short write '" + tmp.string() + "'"; return false; }
    }
    if (!atomic_replace_file(tmp, dst, err)) return false;
    return true;
}

void amp_floor_print_sens_map(const std::vector<AmpFloorProbeSens> & sens, int32_t n_layers, int32_t n_bands, FILE * out,
                              const char * tag) {
    if (sens.empty() || !out) return;
    if (n_layers <= 0) for (const auto & s : sens) n_layers = std::max(n_layers, s.layer + 1);
    n_bands = std::max(1, std::min(n_bands, std::max(1, n_layers)));
    double total = 0.0;
    for (const auto & s : sens) total += s.delta_kld;
    if (!(total > 0.0)) total = 1.0;
    struct G { double dk = 0.0, sw = 0.0, n = 0.0; int cnt = 0; };
    std::map<std::string, G> groups;
    for (const auto & s : sens) { auto & g = groups[s.group]; g.dk += s.delta_kld; g.sw += s.sens * s.params; g.n += s.params; ++g.cnt; }
    std::vector<std::pair<std::string, G>> gv(groups.begin(), groups.end());
    std::sort(gv.begin(), gv.end(), [](const auto & a, const auto & b) { return a.second.dk > b.second.dk; });
    fprintf(out, "[%s] %zu probed tensors, %d layers; shares of summed probe dKLD at equal relative noise\n", tag, sens.size(), n_layers);
    fprintf(out, "[%s] %-16s %4s %8s %10s\n", tag, "group", "n", "share%", "s/weight");
    for (const auto & [name, g] : gv) {
        fprintf(out, "[%s] %-16s %4d %7.2f%% %10.4f\n", tag, name.c_str(), g.cnt, 100.0 * g.dk / total, g.n > 0 ? g.sw / g.n : 0.0);
    }
    std::vector<double> band(n_bands, 0.0), band_n(n_bands, 0.0);
    double nonlayer = 0.0;
    for (const auto & s : sens) {
        if (s.layer < 0 || s.layer >= n_layers) { nonlayer += s.delta_kld; continue; }
        const int b = std::min(n_bands - 1, (int) ((int64_t) s.layer * n_bands / n_layers));
        band[b] += s.delta_kld;
    }
    for (int b = 0; b < n_bands; ++b) {
        const int l0 = (int) ((int64_t) b * n_layers / n_bands), l1 = (int) ((int64_t) (b + 1) * n_layers / n_bands) - 1;
        band_n[b] = std::max(1, l1 - l0 + 1);
        fprintf(out, "[%s] layers %3d..%-3d %7.2f%%  per layer %.3f%%\n", tag, l0, l1, 100.0 * band[b] / total, 100.0 * band[b] / total / band_n[b]);
    }
    if (nonlayer > 0.0) fprintf(out, "[%s] non-layer (output head etc.) %.2f%%\n", tag, 100.0 * nonlayer / total);
    fflush(out);
}

bool amp_floor_normalize_sens(std::vector<AmpFloorSensRow> & rows, std::string * err) {
    if (rows.empty()) {
        if (err) *err = "no sensitivity rows to normalize";
        return false;
    }
    for (auto & r : rows) {
        if (r.group.empty()) r.group = amp_floor_group(r.name);
        if (!(r.raw_per_weight_sens > 0.0) && r.total_sens > 0.0 && r.params > 0.0) {
            r.raw_per_weight_sens = r.total_sens / r.params;
        }
        if (!std::isfinite(r.raw_per_weight_sens) || r.raw_per_weight_sens < 0.0) r.raw_per_weight_sens = 0.0;
    }
    auto ref_mean = [&](bool (*pick)(const std::string &)) -> double {
        double sw = 0.0, n = 0.0;
        for (const auto & r : rows) {
            if (r.params > 0.0 && pick(r.group)) {
                sw += r.raw_per_weight_sens * r.params;
                n  += r.params;
            }
        }
        return (n > 0.0 && sw > 0.0) ? (sw / n) : 0.0;
    };
    double ref = ref_mean([](const std::string & g) { return g == "ffn_gate" || g == "ffn_up"; });
    if (ref <= 0.0) ref = ref_mean([](const std::string & g) { return g == "ffn_gate_exps" || g == "ffn_up_exps" || g == "ffn_gate_up_exps"; });
    if (ref <= 0.0) ref = ref_mean([](const std::string &) { return true; });
    if (!(ref > 0.0) || !std::isfinite(ref)) {
        if (err) *err = "all sensitivity rows have zero or non-finite sensitivity";
        return false;
    }
    for (auto & r : rows) {
        r.sens = std::max(r.raw_per_weight_sens / ref, 1e-4);
    }
    return true;
}

bool amp_floor_write_sens_rows(const std::string & path, const std::vector<AmpFloorSensRow> & rows,
                               const std::string & header, std::string * err) {
    const std::filesystem::path dst(path);
    const std::filesystem::path tmp = make_unique_tmp_path(dst);
    {
        FILE * f = std::fopen(tmp.string().c_str(), "w");
        if (!f) {
            if (err) *err = "cannot open temp sensitivity file '" + tmp.string() + "'";
            return false;
        }
        std::istringstream hs(header);
        std::string hl;
        while (std::getline(hs, hl)) std::fprintf(f, "# %s\n", hl.c_str());
        std::fprintf(f, "# <tensor> <per-weight sensitivity, ffn_gate/ffn_up mean = 1>  # layer group params total_sens\n");
        for (const auto & r : rows) {
            const std::string grp = r.group.empty() ? amp_floor_group(r.name) : r.group;
            std::fprintf(f, "%s %.9g  # %d %s %.0f %.9g\n",
                         r.name.c_str(), r.sens, r.layer, grp.c_str(), r.params, r.total_sens);
        }
        const bool ok = (std::fflush(f) == 0 && !std::ferror(f));
        std::fclose(f);
        if (!ok) {
            std::error_code ec; std::filesystem::remove(tmp, ec);
            if (err) *err = "short write on '" + tmp.string() + "'";
            return false;
        }
    }
    if (!atomic_replace_file(tmp, dst, err)) {
        std::error_code ec; std::filesystem::remove(tmp, ec);
        return false;
    }
    return true;
}

void amp_floor_print_sens_summary(const std::vector<AmpFloorSensRow> & rows, int32_t n_layers, int32_t n_bands,
                                  FILE * out, const char * tag) {
    if (rows.empty() || !out) return;
    if (n_layers <= 0) {
        for (const auto & r : rows) n_layers = std::max(n_layers, r.layer + 1);
    }
    n_bands = std::max(1, std::min(n_bands, std::max(1, n_layers)));
    double total = 0.0;
    for (const auto & r : rows) total += std::max(0.0, r.total_sens);
    if (!(total > 0.0)) total = 1.0;

    struct G { double ts = 0.0, sw = 0.0, n = 0.0; int cnt = 0; };
    std::map<std::string, G> groups;
    for (const auto & r : rows) {
        const std::string grp = r.group.empty() ? amp_floor_group(r.name) : r.group;
        auto & g = groups[grp];
        g.ts += std::max(0.0, r.total_sens);
        g.sw += r.sens * r.params;
        g.n  += r.params;
        ++g.cnt;
    }
    std::vector<std::pair<std::string, G>> gv(groups.begin(), groups.end());
    std::sort(gv.begin(), gv.end(), [](const auto & a, const auto & b) { return a.second.ts > b.second.ts; });
    std::fprintf(out, "[%s] %zu tensors, %d layers; shares of downstream sensitivity at equal relative MSE\n",
                 tag, rows.size(), n_layers);
    std::fprintf(out, "[%s] %-16s %4s %8s %10s\n", tag, "group", "n", "share%", "s/weight");
    for (const auto & kv : gv) {
        const auto & g = kv.second;
        std::fprintf(out, "[%s] %-16s %4d %7.2f%% %10.4f\n",
                     tag, kv.first.c_str(), g.cnt, 100.0 * g.ts / total, g.n > 0.0 ? g.sw / g.n : 0.0);
    }
    std::vector<double> band(n_bands, 0.0);
    std::vector<int> band_n(n_bands, 1);
    double nonlayer = 0.0;
    for (const auto & r : rows) {
        if (r.layer < 0 || r.layer >= n_layers) { nonlayer += std::max(0.0, r.total_sens); continue; }
        const int b = std::min(n_bands - 1, (int) ((int64_t) r.layer * n_bands / n_layers));
        band[b] += std::max(0.0, r.total_sens);
    }
    double b0_per_layer = 0.0;
    for (int b = 0; b < n_bands; ++b) {
        const int l0 = (int) ((int64_t) b * n_layers / n_bands);
        const int l1 = (int) ((int64_t) (b + 1) * n_layers / n_bands) - 1;
        band_n[b] = std::max(1, l1 - l0 + 1);
        const double per_layer = 100.0 * band[b] / total / (double) band_n[b];
        if (b == 0) b0_per_layer = per_layer;
        const double rel_amp = (b0_per_layer > 1e-12) ? (per_layer / b0_per_layer) : 1.0;
        std::fprintf(out, "[%s] layers %3d..%-3d %7.2f%%  per layer %.3f%%  (%.2fx vs band 0)\n",
                     tag, l0, l1, 100.0 * band[b] / total, per_layer, rel_amp);
    }
    if (nonlayer > 0.0) {
        std::fprintf(out, "[%s] non-layer (output head etc.) %.2f%%\n", tag, 100.0 * nonlayer / total);
    }
    std::fflush(out);
}

} // namespace amp
