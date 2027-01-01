#include "amp_dkl_alloc.h"

#include "ai4_v3_encode.h"
#include "amp_m5_alloc.h"
#include "amp_m5_tiers.h"
#include "amp_mckp_alloc.h"
#include "amp_portability.h"
#include "../../src/llama-moe-bucket.h"

#include <algorithm>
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
#include <queue>
#include <set>
#include <sstream>
#include <tuple>
#include <unordered_map>

namespace fs = std::filesystem;

namespace amp {

namespace {

// Note: "ait15v" is a planned cold-tier hook (no ggml_type/codec yet), so it stays strictly
// opt-in via opts.allow_custom_formats=true instead of being accepted unconditionally here.
bool is_known_custom_symbolic(const std::string & norm) {
    return norm == "s4g64";
}

bool parse_strict_u64(const std::string & s, uint64_t & out) {
    if (s.empty() || std::isspace((unsigned char) s[0]) || s[0] == '-' || s[0] == '+') return false;
    errno = 0;
    char * endp = nullptr;
    const unsigned long long v = std::strtoull(s.c_str(), &endp, 10);
    if (!endp || endp == s.c_str() || *endp != '\0' || errno == ERANGE) return false;
    out = (uint64_t) v;
    return true;
}

bool parse_strict_i32(const std::string & s, int32_t & out) {
    if (s.empty() || std::isspace((unsigned char) s[0])) return false;
    errno = 0;
    char * endp = nullptr;
    const long long v = std::strtoll(s.c_str(), &endp, 10);
    if (!endp || endp == s.c_str() || *endp != '\0' || errno == ERANGE ||
        v < std::numeric_limits<int32_t>::min() || v > std::numeric_limits<int32_t>::max()) {
        return false;
    }
    out = (int32_t) v;
    return true;
}

bool parse_strict_double(const std::string & s, double & out) {
    if (s.empty() || std::isspace((unsigned char) s[0])) return false;
    errno = 0;
    char * endp = nullptr;
    const double v = std::strtod(s.c_str(), &endp);
    if (!endp || endp == s.c_str() || *endp != '\0' || errno == ERANGE || !std::isfinite(v)) return false;
    out = v;
    return true;
}

bool parse_bool_flag(const std::string & s, bool & out) {
    std::string lo = s;
    for (char & c : lo) c = (char) std::tolower((unsigned char) c);
    if (lo == "1" || lo == "true" || lo == "yes" || lo == "pin" || lo == "pinned") { out = true; return true; }
    if (lo == "0" || lo == "false" || lo == "no" || lo == "-") { out = false; return true; }
    return false;
}

std::string json_escape(const std::string & s) {
    std::string o;
    o.reserve(s.size() + 2);
    for (unsigned char c : s) {
        switch (c) {
            case '"':  o += "\\\""; break;
            case '\\': o += "\\\\"; break;
            case '\b': o += "\\b";  break;
            case '\f': o += "\\f";  break;
            case '\n': o += "\\n";  break;
            case '\r': o += "\\r";  break;
            case '\t': o += "\\t";  break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", (unsigned) c);
                    o += buf;
                } else {
                    o.push_back((char) c);
                }
        }
    }
    return o;
}

std::vector<std::string> split_ws_or_tab(const std::string & line, bool has_tab) {
    std::vector<std::string> cols;
    if (has_tab) {
        size_t pos = 0;
        for (;;) {
            const size_t tab = line.find('\t', pos);
            std::string tok = (tab == std::string::npos) ? line.substr(pos) : line.substr(pos, tab - pos);
            while (!tok.empty() && (tok.back() == '\r' || tok.back() == ' ')) tok.pop_back();
            size_t st = 0;
            while (st < tok.size() && tok[st] == ' ') ++st;
            cols.push_back(tok.substr(st));
            if (tab == std::string::npos) break;
            pos = tab + 1;
        }
    } else {
        std::istringstream ss(line);
        std::string tok;
        while (ss >> tok) cols.push_back(tok);
    }
    return cols;
}

std::string fmt_to_m5_tier(const std::string & norm_fmt) {
    if (norm_fmt == "mxfp4" || norm_fmt == "mx4") return "mx4";
    if (norm_fmt == "nvfp4" || norm_fmt == "nv4") return "nv4";
    if (norm_fmt == "ait5v_u2_512" || norm_fmt == "ait5v") return "ait5v";
    if (norm_fmt == "ait4v_u2_512" || norm_fmt == "ait4v") return "ait4v";
    if (norm_fmt == "aif35_v3" || norm_fmt == "aif35") return "aif35";
    if (norm_fmt == "ait35v2") return "ait35v2";
    if (norm_fmt == "ait35v") return "ait35v";
    if (norm_fmt == "ait3v2") return "ait3v2";
    if (norm_fmt == "ait3v") return "ait3v";
    if (norm_fmt == "aif25_v3" || norm_fmt == "aif25") return "aif25";
    if (norm_fmt == "ait25v2") return "ait25v2";
    if (norm_fmt == "ait25v") return "ait25v";
    if (norm_fmt == "ait2v") return "ait2v";
    if (norm_fmt == "ait175v") return "ait175v";
    if (norm_fmt == "ait15v") return "ait15v";
    if (norm_fmt == "ait4_u2_512" || norm_fmt == "ait4m") return "ait4m";
    if (norm_fmt == "ait3_u2_512" || norm_fmt == "ait3m") return "ait3m";
    if (norm_fmt == "ait2_u2_512" || norm_fmt == "ait2m") return "ait2m";
    if (norm_fmt == "ait4_u" || norm_fmt == "ait4") return "ait4";
    if (norm_fmt == "ait3_u" || norm_fmt == "ait3") return "ait3";
    if (norm_fmt == "ait2_u" || norm_fmt == "ait2") return "ait2";
    return std::string();
}

std::string format_plan_file_type(const std::string & norm_fmt) {
    ggml_type t = GGML_TYPE_COUNT;
    if (!amp_dkl_lookup_ggml_type(norm_fmt, t)) return std::string();
    switch (t) {
        case GGML_TYPE_AI8H:         return "ai8h";
        case GGML_TYPE_AI65NL:       return "ai65nl";
        case GGML_TYPE_AIT5_U:       return "ait5_u";
        case GGML_TYPE_AIT5V_U2_512: return "ait5v_u2_512";
        case GGML_TYPE_AIT4V_U2_512: return "ait4v_u2_512";
        case GGML_TYPE_AIT4_U2_512:  return "ait4_u2_512";
        case GGML_TYPE_AIT4_U:       return "ait4_u";
        case GGML_TYPE_AIT3_U2_512:  return "ait3_u2_512";
        case GGML_TYPE_AIT3_U:       return "ait3_u";
        case GGML_TYPE_AIT2_U2_512:  return "ait2_u2_512";
        case GGML_TYPE_AIT2_U:       return "ait2_u";
        case GGML_TYPE_AIT35V2:      return "ait35v2";
        case GGML_TYPE_AIT35V:       return "ait35v";
        case GGML_TYPE_AIT3V2:       return "ait3v2";
        case GGML_TYPE_AIT3V:        return "ait3v";
        case GGML_TYPE_AIT25V2:      return "ait25v2";
        case GGML_TYPE_AIT25V:       return "ait25v";
        case GGML_TYPE_AIT2V:        return "ait2v";
        case GGML_TYPE_AIT175V:      return "ait175v";
        case GGML_TYPE_AIF35_V3:     return "aif35_v3";
        case GGML_TYPE_AIF35_V3_128: return "aif35_v3_128";
        case GGML_TYPE_AIF25_V3:     return "aif25_v3";
        case GGML_TYPE_AIF25_V3_128: return "aif25_v3_128";
        case GGML_TYPE_Q8_0:         return "q8_0";
        case GGML_TYPE_Q6_K:         return "q6_k";
        case GGML_TYPE_IQ3_S:        return "iq3_s";
        case GGML_TYPE_IQ3_XXS:      return "iq3_xxs";
        case GGML_TYPE_MXFP4:        return "mxfp4";
        case GGML_TYPE_NVFP4:        return "nvfp4";
        case GGML_TYPE_BF16:         return "bf16";
        case GGML_TYPE_F16:          return "f16";
        case GGML_TYPE_F32:          return "f32";
        default:                     return ggml_type_name(t);
    }
}

struct UnitChain {
    std::string              unit_id;
    int32_t                  layer_idx   = -1;
    int32_t                  expert_idx  = -1;
    std::string              matrix_kind;
    std::string              role;
    bool                     pinned      = false;
    std::vector<std::string> formats;       // [m+1] descending bytes
    std::vector<uint64_t>    bytes;         // [m+1] strictly decreasing
    std::vector<double>      step_dkl;      // [m] effective weighted dKL for k -> k+1
    std::vector<double>      step_dkl_raw;  // [m] raw weighted dKL for k -> k+1
    std::vector<int>         hull_next;     // [m+1] next reachable step index (normally k+1; >k+1 if convexified)
};

// Parse "exp:<layer>:<expert>" or "exp:<layer>:<expert>:<gate|up|gate_up|down|pair>" when explicit metadata is absent.
void infer_unit_ids(UnitChain & u) {
    if (u.layer_idx >= 0 && u.expert_idx >= 0 && !u.matrix_kind.empty() && !u.role.empty()) return;
    if (u.unit_id.rfind("exp:", 0) == 0) {
        std::vector<std::string> parts;
        std::stringstream ss(u.unit_id);
        std::string item;
        while (std::getline(ss, item, ':')) parts.push_back(item);
        if (parts.size() >= 3) {
            int32_t l = -1, e = -1;
            if (parse_strict_i32(parts[1], l) && parse_strict_i32(parts[2], e) && l >= 0 && e >= 0) {
                if (u.layer_idx < 0)  u.layer_idx  = l;
                if (u.expert_idx < 0) u.expert_idx = e;
                if (u.role.empty())   u.role       = "expert";
                if (u.matrix_kind.empty()) u.matrix_kind = (parts.size() >= 4) ? parts[3] : "pair";
            }
        }
    } else if (u.layer_idx < 0 && u.unit_id.rfind("blk.", 0) == 0) {
        const size_t dot = u.unit_id.find('.', 4);
        if (dot != std::string::npos) {
            int32_t l = -1;
            if (parse_strict_i32(u.unit_id.substr(4, dot - 4), l) && l >= 0) u.layer_idx = l;
        }
    }
}

// Parse "exp:<layer>:<expert>[:<up|down|pair>]" or "blk.<layer>.<...>" when explicit metadata is absent.
int32_t infer_edge_layer_idx(const AmpDklEdge & e) {
    if (e.layer_idx >= 0) return e.layer_idx;
    if (e.unit_id.rfind("exp:", 0) == 0) {
        std::vector<std::string> parts;
        std::stringstream ss(e.unit_id);
        std::string item;
        while (std::getline(ss, item, ':')) parts.push_back(item);
        if (parts.size() >= 3) {
            int32_t l = -1, ex = -1;
            if (parse_strict_i32(parts[1], l) && parse_strict_i32(parts[2], ex) && l >= 0 && ex >= 0) {
                return l;
            }
        }
    } else if (e.unit_id.rfind("blk.", 0) == 0) {
        const size_t dot = e.unit_id.find('.', 4);
        if (dot != std::string::npos) {
            int32_t l = -1;
            if (parse_strict_i32(e.unit_id.substr(4, dot - 4), l) && l >= 0) return l;
        }
    }
    return -1;
}

double compute_median(std::vector<double> vals) {
    const size_t n = vals.size();
    std::sort(vals.begin(), vals.end());
    if (n % 2 == 1) return vals[n / 2];
    return 0.5 * vals[n / 2 - 1] + 0.5 * vals[n / 2];
}

// Compute 1-based average ranks (exact tie handling).
std::vector<double> average_ranks(const std::vector<double> & vals) {
    const size_t n = vals.size();
    std::vector<size_t> ord(n);
    for (size_t i = 0; i < n; ++i) ord[i] = i;
    std::sort(ord.begin(), ord.end(), [&](size_t a, size_t b) {
        return vals[a] < vals[b];
    });
    std::vector<double> ranks(n, 0.0);
    size_t i = 0;
    while (i < n) {
        size_t j = i + 1;
        while (j < n && vals[ord[j]] == vals[ord[i]]) ++j;
        const double avg = 0.5 * (double) (i + j + 1);
        for (size_t k = i; k < j; ++k) ranks[ord[k]] = avg;
        i = j;
    }
    return ranks;
}

// Exact tie-corrected Spearman rank correlation (Pearson correlation of average ranks).
// Returns false without NaN/Inf when n < 2 or either input has zero variance.
bool compute_spearman_rho(const std::vector<double> & x, const std::vector<double> & y, double & out_rho) {
    const size_t n = x.size();
    if (n < 2 || y.size() != n) return false;
    const std::vector<double> rx = average_ranks(x);
    const std::vector<double> ry = average_ranks(y);
    double mx = 0.0, my = 0.0;
    for (size_t i = 0; i < n; ++i) {
        mx += rx[i];
        my += ry[i];
    }
    mx /= (double) n;
    my /= (double) n;
    double num = 0.0, dx2 = 0.0, dy2 = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double dx = rx[i] - mx;
        const double dy = ry[i] - my;
        num += dx * dy;
        dx2 += dx * dx;
        dy2 += dy * dy;
    }
    if (!(dx2 > 0.0) || !(dy2 > 0.0)) return false;
    const double denom = std::sqrt(dx2) * std::sqrt(dy2);
    if (!(denom > 0.0) || !std::isfinite(denom)) return false;
    double rho = num / denom;
    if (!std::isfinite(rho)) return false;
    if (rho >  1.0) rho =  1.0;
    if (rho < -1.0) rho = -1.0;
    out_rho = rho;
    return true;
}

// Combine domain entries of a matched (Mode-A, Mode-B) edge pair into scalar (dkl_a, surr_b).
// Matches shared domain keys using domain_weights (equal weights when unset). When no keys match,
// allows a single-domain fallback only if at least one side uses the untagged default domain "".
bool combine_matched_edge_pair(
        const AmpDklEdge & ea,
        const AmpDklEdge & eb,
        const std::map<std::string, double> & domain_weights,
        double & out_a,
        double & out_b) {
    std::vector<std::string> common;
    for (const auto & kv : ea.delta_kl_by_domain) {
        if (eb.delta_kl_by_domain.count(kv.first)) common.push_back(kv.first);
    }
    if (common.empty()) {
        if (ea.delta_kl_by_domain.size() == 1 && eb.delta_kl_by_domain.size() == 1 &&
            (ea.delta_kl_by_domain.begin()->first.empty() || eb.delta_kl_by_domain.begin()->first.empty())) {
            out_a = ea.delta_kl_by_domain.begin()->second;
            out_b = eb.delta_kl_by_domain.begin()->second;
            return true;
        }
        return false;
    }
    double active_sum = 0.0;
    if (domain_weights.empty()) {
        active_sum = (double) common.size();
    } else {
        for (const auto & d : common) {
            auto it = domain_weights.find(d);
            if (it != domain_weights.end()) active_sum += it->second;
        }
        if (!(active_sum > 0.0)) return false;
    }
    double sa = 0.0, sb = 0.0;
    for (const auto & d : common) {
        const double rw = domain_weights.empty()
                              ? 1.0
                              : (domain_weights.count(d) ? domain_weights.at(d) : 0.0);
        if (!(rw > 0.0)) continue;
        const double va = ea.delta_kl_by_domain.at(d);
        const double vb = eb.delta_kl_by_domain.at(d);
        if (!std::isfinite(va) || !std::isfinite(vb)) {
            out_a = std::numeric_limits<double>::quiet_NaN();
            out_b = std::numeric_limits<double>::quiet_NaN();
            return true;
        }
        const double w = rw / active_sum;
        sa += w * va;
        sb += w * vb;
    }
    out_a = sa;
    out_b = sb;
    return true;
}

struct HeapItem {
    double      ratio;       // effective dKL / dBytes (smaller = degrade first)
    uint64_t    dbytes;      // tie-break: larger savings first when ratios match exactly
    size_t      unit_pos;
    int         from_step;
    int         to_step;
    double      eff_dkl;
    double      raw_dkl;
    std::string unit_id;

    bool operator>(const HeapItem & o) const {
        if (ratio != o.ratio) return ratio > o.ratio;
        if (dbytes != o.dbytes) return dbytes < o.dbytes; // prefer bigger byte saving on exact tie
        if (unit_id != o.unit_id) return unit_id > o.unit_id;
        return from_step > o.from_step;
    }
};

} // namespace

const char * amp_dkl_mode_name(AmpDklSourceMode mode) {
    switch (mode) {
        case AMP_DKL_MODE_END_TO_END_KL:  return "end_to_end_dkl";
        case AMP_DKL_MODE_HESS_SURROGATE: return "hess_surrogate";
        default:                          return "unknown";
    }
}

const char * amp_dkl_ladder_name(AmpDklLadderPreset preset) {
    switch (preset) {
        case AMP_DKL_LADDER_FP16_STANDARD: return "fp16_standard";
        case AMP_DKL_LADDER_NANO_2WAY:     return "nano_2way";
        case AMP_DKL_LADDER_NANO_3WAY:     return "nano_3way";
        case AMP_DKL_LADDER_QWEN4_VERNIER: return "qwen4_vernier";
        case AMP_DKL_LADDER_CUSTOM:
        default:                           return "custom";
    }
}

bool amp_dkl_parse_ladder(const std::string & name, AmpDklLadderPreset & out) {
    std::string lo = name;
    for (char & c : lo) c = (char) std::tolower((unsigned char) c);
    if (lo == "custom" || lo.empty())                           { out = AMP_DKL_LADDER_CUSTOM; return true; }
    if (lo == "fp16_standard" || lo == "fp16" || lo == "aiplus") { out = AMP_DKL_LADDER_FP16_STANDARD; return true; }
    if (lo == "nano_2way" || lo == "nano2")                     { out = AMP_DKL_LADDER_NANO_2WAY; return true; }
    if (lo == "nano_3way" || lo == "nano3")                     { out = AMP_DKL_LADDER_NANO_3WAY; return true; }
    if (lo == "qwen4_vernier" || lo == "qwen4")                 { out = AMP_DKL_LADDER_QWEN4_VERNIER; return true; }
    return false;
}

std::string amp_dkl_norm_format(const std::string & raw) {
    std::string s;
    s.reserve(raw.size());
    for (char c : raw) {
        if (!std::isspace((unsigned char) c)) s.push_back((char) std::tolower((unsigned char) c));
    }
    if (s == "mx4")                  return "mxfp4";
    if (s == "nv4")                  return "nvfp4";
    if (s == "aif35" || s == "aif35v3" || s == "aif35_v3_ih4") return "aif35_v3";
    if (s == "aif35_128" || s == "aif35v3_128") return "aif35_v3_128";
    if (s == "aif25" || s == "aif25v3" || s == "aif25_v3_ih3") return "aif25_v3";
    if (s == "aif25_128" || s == "aif25v3_128") return "aif25_v3_128";
    if (s == "ai65" || s == "ai6.5nl") return "ai65nl";
    if (s == "ait4_512" || s == "ait4m" || s == "ait4u2_512") return "ait4_u2_512";
    if (s == "ait3_512" || s == "ait3m" || s == "ait3u2_512") return "ait3_u2_512";
    if (s == "ait2_512" || s == "ait2m" || s == "ait2u2_512") return "ait2_u2_512";
    if (s == "ait5u")                return "ait5_u";
    if (s == "ait4u")                return "ait4_u";
    if (s == "ait3u")                return "ait3_u";
    if (s == "ait2u")                return "ait2_u";
    if (s == "ait5v")                return "ait5v_u2_512";
    if (s == "ait4v")                return "ait4v_u2_512";
    if (s == "ait3.5v2")             return "ait35v2";
    if (s == "ait3.5v")              return "ait35v";
    if (s == "ait2.5v2")             return "ait25v2";
    if (s == "ait2.5v")              return "ait25v";
    if (s == "ait1.75v")             return "ait175v";
    if (s == "ait1.5v")              return "ait15v";
    return s;
}

bool amp_dkl_lookup_ggml_type(const std::string & fmt_name, ggml_type & out) {
    const std::string s = amp_dkl_norm_format(fmt_name);
    if (s == "bf16")    { out = GGML_TYPE_BF16;    return true; }
    if (s == "f16")     { out = GGML_TYPE_F16;     return true; }
    if (s == "f32")     { out = GGML_TYPE_F32;     return true; }
    if (s == "mxfp4")   { out = GGML_TYPE_MXFP4;   return true; }
    if (s == "nvfp4")   { out = GGML_TYPE_NVFP4;   return true; }
    if (s == "q8_0")    { out = GGML_TYPE_Q8_0;    return true; }
    if (s == "q6_k")    { out = GGML_TYPE_Q6_K;    return true; }
    if (s == "iq3_s")   { out = GGML_TYPE_IQ3_S;   return true; }
    if (s == "iq3_xxs") { out = GGML_TYPE_IQ3_XXS; return true; }
    if (s == "ai8h")    { out = GGML_TYPE_AI8H;    return true; }
    if (s == "ai65nl")  { out = GGML_TYPE_AI65NL;  return true; }
    if (s == "ait5_u")  { out = GGML_TYPE_AIT5_U;  return true; }
    if (s == "ait5v_u2_512") { out = GGML_TYPE_AIT5V_U2_512; return true; }
    if (s == "ait4v_u2_512") { out = GGML_TYPE_AIT4V_U2_512; return true; }
    if (s == "ait4_u2_512")  { out = GGML_TYPE_AIT4_U2_512;  return true; }
    if (s == "ait3_u2_512")  { out = GGML_TYPE_AIT3_U2_512;  return true; }
    if (s == "ait2_u2_512")  { out = GGML_TYPE_AIT2_U2_512;  return true; }
    if (s == "ait4_u")       { out = GGML_TYPE_AIT4_U;       return true; }
    if (s == "ait3_u")       { out = GGML_TYPE_AIT3_U;       return true; }
    if (s == "ait2_u")       { out = GGML_TYPE_AIT2_U;       return true; }
    if (s == "ait35v2")      { out = GGML_TYPE_AIT35V2;      return true; }
    if (s == "ait35v")       { out = GGML_TYPE_AIT35V;       return true; }
    if (s == "ait3v2")       { out = GGML_TYPE_AIT3V2;       return true; }
    if (s == "ait3v")        { out = GGML_TYPE_AIT3V;        return true; }
    if (s == "ait25v2")      { out = GGML_TYPE_AIT25V2;      return true; }
    if (s == "ait25v")       { out = GGML_TYPE_AIT25V;       return true; }
    if (s == "ait2v")        { out = GGML_TYPE_AIT2V;        return true; }
    if (s == "ait175v")      { out = GGML_TYPE_AIT175V;      return true; }
    if (s == "aif35_v3")     { out = GGML_TYPE_AIF35_V3;     return true; }
    if (s == "aif35_v3_128") { out = GGML_TYPE_AIF35_V3_128; return true; }
    if (s == "aif25_v3")     { out = GGML_TYPE_AIF25_V3;     return true; }
    if (s == "aif25_v3_128") { out = GGML_TYPE_AIF25_V3_128; return true; }
    return false;
}

bool amp_dkl_format_nominal_bpw(const std::string & fmt_name, double & out_bpw) {
    const std::string s = amp_dkl_norm_format(fmt_name);
    if (s == "ait15v")                                                                 { out_bpw = 1.5;  return true; }
    if (s == "ait175v" || s == "aif175_u2")                                            { out_bpw = 1.75; return true; }
    if (s == "ait2v" || s == "ait2_u2_512" || s == "ait2_u2" || s == "ait2_u")         { out_bpw = 2.0;  return true; }
    if (s == "ait25v2" || s == "ait25v" || s == "aif25_v3" || s == "aif25_v3_128")     { out_bpw = 2.5;  return true; }
    if (s == "ait3v2" || s == "ait3v" || s == "ait3_u2_512" || s == "ait3_u2" ||
        s == "ait3_u" || s == "iq3_s" || s == "iq3_xxs")                               { out_bpw = 3.0;  return true; }
    if (s == "ait35v2" || s == "ait35v" || s == "aif35_v3" || s == "aif35_v3_128")     { out_bpw = 3.5;  return true; }
    if (s == "ait4v_u2_512" || s == "ait4_u2_512" || s == "ait4_u2" || s == "ait4_u" ||
        s == "mxfp4" || s == "nvfp4" || s == "s4g64" || s == "q4_k" || s == "iq4_nl")  { out_bpw = 4.0;  return true; }
    if (s == "ait5v_u2_512" || s == "ait5_u" || s == "q5_k")                           { out_bpw = 5.0;  return true; }
    if (s == "ai65nl" || s == "q6_k")                                                  { out_bpw = 6.5;  return true; }
    if (s == "ai8h" || s == "q8_0")                                                    { out_bpw = 8.0;  return true; }
    if (s == "bf16" || s == "f16")                                                     { out_bpw = 16.0; return true; }
    if (s == "f32")                                                                    { out_bpw = 32.0; return true; }
    ggml_type gt = GGML_TYPE_COUNT;
    if (amp_dkl_lookup_ggml_type(s, gt)) {
        out_bpw = amp_format_eff_bpw(gt);
        return true;
    }
    return false;
}

std::string amp_dkl_default_min_expert_format_for_vram_gib(uint32_t vram_gib) {
    if (vram_gib == 0)  return std::string();
    if (vram_gib <= 10) return "ait2v";
    if (vram_gib <= 12) return "ait25v2";
    if (vram_gib <= 16) return "ait3v2";
    return "ait35v2";
}

std::vector<AmpDklFormatSpec> amp_dkl_preset_ladder(
        AmpDklLadderPreset preset,
        bool is_expert,
        bool include_ggml_fallbacks,
        bool allow_exp_formats) {
    auto mk = [](const char * name, ggml_type t, bool custom = false) {
        return AmpDklFormatSpec{ name, t, custom };
    };
    std::vector<AmpDklFormatSpec> v;
    switch (preset) {
        case AMP_DKL_LADDER_FP16_STANDARD:
            if (include_ggml_fallbacks) v.push_back(mk("q8_0", GGML_TYPE_Q8_0));
            v.push_back(mk("ai8h", GGML_TYPE_AI8H));
            v.push_back(mk("ai65nl", GGML_TYPE_AI65NL));
            if (include_ggml_fallbacks) v.push_back(mk("q6_k", GGML_TYPE_Q6_K));
            v.push_back(mk("s4g64", GGML_TYPE_COUNT, /*custom=*/true));
            v.push_back(mk("aif35_v3", GGML_TYPE_AIF35_V3));
            if (include_ggml_fallbacks) {
                v.push_back(mk("iq3_s", GGML_TYPE_IQ3_S));
                v.push_back(mk("iq3_xxs", GGML_TYPE_IQ3_XXS));
            }
            v.push_back(mk("aif25_v3", GGML_TYPE_AIF25_V3));
            break;
        case AMP_DKL_LADDER_NANO_2WAY:
            if (is_expert) {
                v.push_back(mk("mxfp4", GGML_TYPE_MXFP4));
                v.push_back(mk("aif25_v3", GGML_TYPE_AIF25_V3));
            } else {
                v.push_back(mk("bf16", GGML_TYPE_BF16));
                v.push_back(mk("q8_0", GGML_TYPE_Q8_0));
                v.push_back(mk("ai8h", GGML_TYPE_AI8H));
                v.push_back(mk("ai65nl", GGML_TYPE_AI65NL));
                if (allow_exp_formats) v.push_back(mk("ait5_u", GGML_TYPE_AIT5_U));
                v.push_back(mk("ait4_u2_512", GGML_TYPE_AIT4_U2_512));
            }
            break;
        case AMP_DKL_LADDER_NANO_3WAY:
            if (is_expert) {
                v.push_back(mk("mxfp4", GGML_TYPE_MXFP4));
                v.push_back(mk("aif35_v3", GGML_TYPE_AIF35_V3));
                v.push_back(mk("aif25_v3", GGML_TYPE_AIF25_V3));
            } else {
                v.push_back(mk("bf16", GGML_TYPE_BF16));
                v.push_back(mk("q8_0", GGML_TYPE_Q8_0));
                v.push_back(mk("ai8h", GGML_TYPE_AI8H));
                v.push_back(mk("ai65nl", GGML_TYPE_AI65NL));
                if (allow_exp_formats) v.push_back(mk("ait5_u", GGML_TYPE_AIT5_U));
                v.push_back(mk("ait4_u2_512", GGML_TYPE_AIT4_U2_512));
                v.push_back(mk("aif35_v3", GGML_TYPE_AIF35_V3));
            }
            break;
        case AMP_DKL_LADDER_QWEN4_VERNIER:
            if (is_expert) {
                v.push_back(mk("ai65nl", GGML_TYPE_AI65NL));
                v.push_back(mk("ait5v_u2_512", GGML_TYPE_AIT5V_U2_512));
                v.push_back(mk("ait4v_u2_512", GGML_TYPE_AIT4V_U2_512));
                v.push_back(mk("ait35v2", GGML_TYPE_AIT35V2));
                v.push_back(mk("ait3v2", GGML_TYPE_AIT3V2));
                v.push_back(mk("ait25v2", GGML_TYPE_AIT25V2));
                v.push_back(mk("ait2v", GGML_TYPE_AIT2V));
            } else {
                v.push_back(mk("bf16", GGML_TYPE_BF16));
                v.push_back(mk("ai8h", GGML_TYPE_AI8H));
                v.push_back(mk("ai65nl", GGML_TYPE_AI65NL));
                v.push_back(mk("ait5v_u2_512", GGML_TYPE_AIT5V_U2_512));
                v.push_back(mk("ait4v_u2_512", GGML_TYPE_AIT4V_U2_512));
            }
            break;
        case AMP_DKL_LADDER_CUSTOM:
        default:
            break;
    }
    return v;
}

std::vector<AmpDklFormatSpec> amp_dkl_filter_ladder_for_shape(
        const std::vector<AmpDklFormatSpec> & ladder,
        int64_t K,
        int64_t M,
        int64_t E,
        const std::string & arch,
        bool check_fmt_policy,
        bool allow_exp_formats) {
    std::vector<AmpDklFormatSpec> out;
    for (const auto & fs_item : ladder) {
        if (fs_item.custom || fs_item.type == GGML_TYPE_COUNT) {
            out.push_back(fs_item);
            continue;
        }
        if (check_fmt_policy && !amp_fmt_is_allowed(fs_item.type, arch, K, allow_exp_formats)) continue;
        if (K > 0 && M > 0 && E > 0) {
            if (!amp_is_type_compatible_for_shape(fs_item.type, K, M, E)) continue;
        }
        out.push_back(fs_item);
    }
    return out;
}

bool amp_dkl_read_edges_tsv(const std::string & path, std::vector<AmpDklEdge> & out, std::string * err) {
    out.clear();
    std::ifstream f(path);
    if (!f) { if (err) *err = "cannot open probe TSV '" + path + "'"; return false; }

    // Column index defaults (positional)
    int c_unit = 0, c_fc = 1, c_fn = 2, c_bc = 3, c_bn = 4, c_dkl = 5;
    int c_dom = 6, c_layer = 7, c_exp = 8, c_mat = 9, c_role = 10, c_pin = 11;
    bool saw_header_cols = false;

    std::map<std::tuple<std::string, std::string, std::string>, size_t> merge_idx;
    std::string line;
    size_t lineno = 0;
    while (std::getline(f, line)) {
        ++lineno;
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty()) continue;
        const bool has_tab = (line.find('\t') != std::string::npos);
        if (line[0] == '#') {
            // Optional header schema line: "# unit_id\tformat_cur\tformat_next\t..."
            auto cols = split_ws_or_tab(line.substr(1), has_tab);
            if (cols.size() >= 6 && cols[0] == "unit_id" && cols[1] == "format_cur") {
                saw_header_cols = true;
                c_dom = c_layer = c_exp = c_mat = c_role = c_pin = -1;
                for (size_t i = 0; i < cols.size(); ++i) {
                    const std::string & h = cols[i];
                    if      (h == "unit_id")     c_unit  = (int) i;
                    else if (h == "format_cur")  c_fc    = (int) i;
                    else if (h == "format_next") c_fn    = (int) i;
                    else if (h == "bytes_cur")   c_bc    = (int) i;
                    else if (h == "bytes_next")  c_bn    = (int) i;
                    else if (h == "delta_kl")    c_dkl   = (int) i;
                    else if (h == "domain")      c_dom   = (int) i;
                    else if (h == "layer")       c_layer = (int) i;
                    else if (h == "expert")      c_exp   = (int) i;
                    else if (h == "matrix")      c_mat   = (int) i;
                    else if (h == "role")        c_role  = (int) i;
                    else if (h == "pinned")      c_pin   = (int) i;
                }
            }
            continue;
        }
        auto cols = split_ws_or_tab(line, has_tab);
        if (!saw_header_cols && cols.size() >= 6 && cols[0] == "unit_id" && cols[1] == "format_cur") {
            saw_header_cols = true;
            c_dom = c_layer = c_exp = c_mat = c_role = c_pin = -1;
            for (size_t i = 0; i < cols.size(); ++i) {
                const std::string & h = cols[i];
                if      (h == "unit_id")     c_unit  = (int) i;
                else if (h == "format_cur")  c_fc    = (int) i;
                else if (h == "format_next") c_fn    = (int) i;
                else if (h == "bytes_cur")   c_bc    = (int) i;
                else if (h == "bytes_next")  c_bn    = (int) i;
                else if (h == "delta_kl")    c_dkl   = (int) i;
                else if (h == "domain")      c_dom   = (int) i;
                else if (h == "layer")       c_layer = (int) i;
                else if (h == "expert")      c_exp   = (int) i;
                else if (h == "matrix")      c_mat   = (int) i;
                else if (h == "role")        c_role  = (int) i;
                else if (h == "pinned")      c_pin   = (int) i;
            }
            continue;
        }
        const int need_max = std::max({ c_unit, c_fc, c_fn, c_bc, c_bn, c_dkl });
        if ((int) cols.size() <= need_max) {
            if (err) *err = path + ":" + std::to_string(lineno) + ": expected at least " + std::to_string(need_max + 1) + " columns";
            return false;
        }
        AmpDklEdge e;
        e.unit_id     = cols[(size_t) c_unit];
        e.format_cur  = amp_dkl_norm_format(cols[(size_t) c_fc]);
        e.format_next = amp_dkl_norm_format(cols[(size_t) c_fn]);
        if (e.unit_id.empty() || e.format_cur.empty() || e.format_next.empty()) {
            if (err) *err = path + ":" + std::to_string(lineno) + ": empty unit_id or format";
            return false;
        }
        if (!parse_strict_u64(cols[(size_t) c_bc], e.bytes_cur) || !parse_strict_u64(cols[(size_t) c_bn], e.bytes_next)) {
            if (err) *err = path + ":" + std::to_string(lineno) + ": invalid bytes_cur/bytes_next";
            return false;
        }
        double dkl = 0.0;
        if (!parse_strict_double(cols[(size_t) c_dkl], dkl)) {
            if (err) *err = path + ":" + std::to_string(lineno) + ": non-finite or invalid delta_kl";
            return false;
        }
        std::string dom;
        if (c_dom >= 0 && (size_t) c_dom < cols.size() && cols[(size_t) c_dom] != "-") dom = cols[(size_t) c_dom];
        if (c_layer >= 0 && (size_t) c_layer < cols.size() && cols[(size_t) c_layer] != "-" && !cols[(size_t) c_layer].empty()) {
            if (!parse_strict_i32(cols[(size_t) c_layer], e.layer_idx)) {
                if (err) *err = path + ":" + std::to_string(lineno) + ": invalid layer index";
                return false;
            }
        }
        if (c_exp >= 0 && (size_t) c_exp < cols.size() && cols[(size_t) c_exp] != "-" && !cols[(size_t) c_exp].empty()) {
            if (!parse_strict_i32(cols[(size_t) c_exp], e.expert_idx)) {
                if (err) *err = path + ":" + std::to_string(lineno) + ": invalid expert index";
                return false;
            }
        }
        if (c_mat >= 0 && (size_t) c_mat < cols.size() && cols[(size_t) c_mat] != "-") e.matrix_kind = cols[(size_t) c_mat];
        if (c_role >= 0 && (size_t) c_role < cols.size() && cols[(size_t) c_role] != "-") e.role = cols[(size_t) c_role];
        if (c_pin >= 0 && (size_t) c_pin < cols.size() && !cols[(size_t) c_pin].empty()) {
            if (!parse_bool_flag(cols[(size_t) c_pin], e.pinned)) {
                if (err) *err = path + ":" + std::to_string(lineno) + ": invalid pinned value";
                return false;
            }
        }
        const auto key = std::make_tuple(e.unit_id, e.format_cur, e.format_next);
        auto it = merge_idx.find(key);
        if (it == merge_idx.end()) {
            e.delta_kl_by_domain[dom] = dkl;
            merge_idx[key] = out.size();
            out.push_back(std::move(e));
        } else {
            AmpDklEdge & dst = out[it->second];
            if (dst.bytes_cur != e.bytes_cur || dst.bytes_next != e.bytes_next) {
                if (err) *err = path + ":" + std::to_string(lineno) + ": conflicting byte sizes for duplicate edge " + e.unit_id + " " + e.format_cur + "->" + e.format_next;
                return false;
            }
            if (dst.delta_kl_by_domain.count(dom)) {
                if (err) *err = path + ":" + std::to_string(lineno) + ": duplicate domain '" + dom + "' for edge " + e.unit_id + " " + e.format_cur + "->" + e.format_next;
                return false;
            }
            dst.delta_kl_by_domain[dom] = dkl;
            if (e.pinned) dst.pinned = true;
            if (dst.layer_idx < 0) dst.layer_idx = e.layer_idx;
            if (dst.expert_idx < 0) dst.expert_idx = e.expert_idx;
            if (dst.matrix_kind.empty()) dst.matrix_kind = e.matrix_kind;
            if (dst.role.empty()) dst.role = e.role;
        }
    }
    if (out.empty()) {
        if (err) *err = "probe TSV '" + path + "' contains zero edges";
        return false;
    }
    return true;
}

bool amp_dkl_read_state_tsv(const std::string & path, std::unordered_map<std::string, std::string> & out, std::string * err) {
    out.clear();
    std::ifstream f(path);
    if (!f) { if (err) *err = "cannot open state TSV '" + path + "'"; return false; }
    std::string line;
    size_t lineno = 0;
    size_t fmt_col = 1u;
    bool saw_header = false;
    while (std::getline(f, line)) {
        ++lineno;
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty() || line[0] == '#') continue;
        const bool has_tab = (line.find('\t') != std::string::npos);
        auto cols = split_ws_or_tab(line, has_tab);
        if (!saw_header && cols.size() >= 2 && cols[0] == "unit_id") {
            saw_header = true;
            for (size_t ci = 1; ci < cols.size(); ++ci) {
                if (cols[ci] == "format" || cols[ci] == "base_format") { fmt_col = ci; break; }
            }
            continue;
        }
        if (cols.size() <= fmt_col) {
            if (err) *err = path + ":" + std::to_string(lineno) + ": expected at least " + std::to_string(fmt_col + 1u) + " columns";
            return false;
        }
        const std::string fmt = amp_dkl_norm_format(cols[fmt_col]);
        if (fmt.empty()) {
            if (err) *err = path + ":" + std::to_string(lineno) + ": empty format";
            return false;
        }
        out[cols[0]] = fmt;
    }
    return true;
}

AmpDklSurrogateCal amp_dkl_calibrate_surrogate_from_mode_a(
        const std::vector<AmpDklEdge> & mode_a_edges,
        const std::vector<AmpDklEdge> & mode_b_edges,
        std::vector<AmpDklEdge>       & calibrated_out,
        const AmpDklCalOptions        & opts) {
    calibrated_out.clear();
    AmpDklSurrogateCal res;
    res.rho_warn_threshold   = opts.rho_warn_threshold;
    res.min_probes_per_layer = opts.min_probes_per_layer;
    res.n_mode_a_edges       = (uint64_t) mode_a_edges.size();
    res.n_mode_b_edges       = (uint64_t) mode_b_edges.size();

    auto fail = [&](const std::string & msg) -> AmpDklSurrogateCal {
        calibrated_out.clear();
        res.ok = false;
        res.error_msg = msg;
        return res;
    };

    if (mode_b_edges.empty()) return fail("no Mode-B edges supplied for surrogate calibration");
    if (mode_a_edges.empty()) return fail("no Mode-A probe edges supplied for surrogate calibration");
    if (opts.min_probes_per_layer == 0) return fail("min_probes_per_layer must be >= 1");
    if (!std::isfinite(opts.rho_warn_threshold) || opts.rho_warn_threshold < -1.0 || opts.rho_warn_threshold > 1.0) {
        return fail("rho_warn_threshold must be finite and within [-1, 1]");
    }
    double w_sum = 0.0;
    for (const auto & kv : opts.domain_weights) {
        if (!std::isfinite(kv.second) || kv.second < 0.0) {
            return fail("domain weight for '" + kv.first + "' must be finite and >= 0");
        }
        w_sum += kv.second;
    }
    if (!opts.domain_weights.empty() && !(w_sum > 0.0)) {
        return fail("domain_weights sum must be > 0");
    }

    using EdgeKey = std::tuple<std::string, std::string, std::string>;
    std::map<EdgeKey, size_t> a_map;
    for (size_t i = 0; i < mode_a_edges.size(); ++i) {
        const auto & ea = mode_a_edges[i];
        const std::string fc = amp_dkl_norm_format(ea.format_cur);
        const std::string fn = amp_dkl_norm_format(ea.format_next);
        if (ea.unit_id.empty() || fc.empty() || fn.empty()) {
            return fail("Mode-A edge has empty unit_id or format");
        }
        const EdgeKey key(ea.unit_id, fc, fn);
        if (a_map.count(key)) {
            return fail("duplicate Mode-A edge '" + ea.unit_id + "' (" + fc + " -> " + fn + ")");
        }
        a_map[key] = i;
    }

    struct LayerAccum {
        uint64_t            n_mode_b        = 0;
        uint64_t            n_matched       = 0;
        uint64_t            n_skipped_degen = 0;
        std::vector<double> ratios;
        std::vector<double> xs; // Mode-B surrogate values (finite)
        std::vector<double> ys; // Mode-A delta_kl values (finite)
    };

    std::vector<bool> a_matched(mode_a_edges.size(), false);
    std::vector<int32_t> edge_layer(mode_b_edges.size(), -1);
    std::set<EdgeKey> b_seen;
    std::map<int32_t, LayerAccum> accum;
    std::vector<double> all_valid_ratios;

    for (size_t i = 0; i < mode_b_edges.size(); ++i) {
        const auto & eb = mode_b_edges[i];
        if (eb.pinned) continue;
        const std::string fc = amp_dkl_norm_format(eb.format_cur);
        const std::string fn = amp_dkl_norm_format(eb.format_next);
        if (eb.unit_id.empty() || fc.empty() || fn.empty()) {
            return fail("Mode-B edge has empty unit_id or format");
        }
        const EdgeKey key(eb.unit_id, fc, fn);
        if (!b_seen.insert(key).second) {
            return fail("duplicate Mode-B edge '" + eb.unit_id + "' (" + fc + " -> " + fn + ")");
        }

        int32_t layer = infer_edge_layer_idx(eb);
        auto it = a_map.find(key);
        if (it != a_map.end() && layer < 0) {
            const int32_t la = infer_edge_layer_idx(mode_a_edges[it->second]);
            if (la >= 0) layer = la;
        }
        edge_layer[i] = layer;

        LayerAccum & acc = accum[layer];
        ++acc.n_mode_b;

        if (it == a_map.end()) continue;
        const auto & ea = mode_a_edges[it->second];
        if (ea.pinned) continue;

        double dkl_a = 0.0, surr_b = 0.0;
        if (!combine_matched_edge_pair(ea, eb, opts.domain_weights, dkl_a, surr_b)) continue;

        a_matched[it->second] = true;
        ++acc.n_matched;

        if (!std::isfinite(dkl_a) || !std::isfinite(surr_b)) {
            ++acc.n_skipped_degen;
            continue;
        }
        acc.xs.push_back(surr_b);
        acc.ys.push_back(dkl_a);

        if (dkl_a > 0.0 && surr_b > 0.0) {
            const double ratio = dkl_a / surr_b;
            if (std::isfinite(ratio) && ratio > 0.0) {
                acc.ratios.push_back(ratio);
                all_valid_ratios.push_back(ratio);
            } else {
                ++acc.n_skipped_degen;
            }
        } else {
            ++acc.n_skipped_degen;
        }
    }

    if (!all_valid_ratios.empty()) {
        res.has_global_alpha = true;
        res.global_alpha = compute_median(all_valid_ratios);
    } else {
        res.has_global_alpha = false;
        res.global_alpha = 1.0;
    }

    std::map<int32_t, double> layer_alpha;
    res.layers.reserve(accum.size());
    for (const auto & kv : accum) {
        const int32_t layer = kv.first;
        const LayerAccum & acc = kv.second;

        AmpDklLayerCal lc;
        lc.layer_idx       = layer;
        lc.n_mode_b_edges  = acc.n_mode_b;
        lc.n_matched       = acc.n_matched;
        lc.n_valid_ratios  = (uint64_t) acc.ratios.size();
        lc.n_skipped_degen = acc.n_skipped_degen;

        if (acc.ratios.size() >= opts.min_probes_per_layer) {
            lc.alpha           = compute_median(acc.ratios);
            lc.used_fallback   = false;
            lc.fallback_reason = "none";
        } else if (res.has_global_alpha) {
            lc.alpha           = res.global_alpha;
            lc.used_fallback   = true;
            lc.fallback_reason = "global_median";
            ++res.n_fallback_layers;
            std::ostringstream ws;
            ws << std::setprecision(6)
               << "fallback: layer " << layer << " has " << lc.n_valid_ratios
               << " valid positive Mode-A ratio probe(s) (< min " << opts.min_probes_per_layer
               << "); using global median alpha=" << lc.alpha;
            res.warnings.push_back(ws.str());
        } else {
            lc.alpha           = 1.0;
            lc.used_fallback   = true;
            lc.fallback_reason = "unit_default";
            ++res.n_fallback_layers;
            std::ostringstream ws;
            ws << "fallback: layer " << layer << " has " << lc.n_valid_ratios
               << " valid positive Mode-A ratio probe(s) and no global median available; using alpha=1.0";
            res.warnings.push_back(ws.str());
        }

        if (acc.xs.size() >= 2) {
            double rho = 0.0;
            if (compute_spearman_rho(acc.xs, acc.ys, rho)) {
                lc.rho_valid    = true;
                lc.spearman_rho = rho;
                if (rho < opts.rho_warn_threshold) {
                    lc.low_rho_warning = true;
                    ++res.n_low_rho_layers;
                    std::ostringstream ws;
                    ws << std::setprecision(4)
                       << "low_rho: layer " << layer << " Spearman rho=" << rho
                       << " < " << opts.rho_warn_threshold
                       << " (n=" << acc.xs.size() << "; surrogate ranking is unreliable on this layer)";
                    res.warnings.push_back(ws.str());
                }
            } else {
                lc.rho_valid       = false;
                lc.degenerate_rank = true;
                std::ostringstream ws;
                ws << "degenerate_rank: layer " << layer
                   << " has zero variance in surrogate or dKL values (n=" << acc.xs.size()
                   << "); Spearman rho undefined";
                res.warnings.push_back(ws.str());
            }
        }

        res.n_matched_total       += lc.n_matched;
        res.n_valid_ratios_total  += lc.n_valid_ratios;
        res.n_skipped_degen_total += lc.n_skipped_degen;
        layer_alpha[layer]         = lc.alpha;
        res.layers.push_back(std::move(lc));
    }

    for (bool m : a_matched) {
        if (!m) ++res.n_mode_a_unmatched;
    }

    calibrated_out.reserve(mode_b_edges.size());
    for (size_t i = 0; i < mode_b_edges.size(); ++i) {
        AmpDklEdge e = mode_b_edges[i];
        if (!e.pinned) {
            const double alpha = layer_alpha.at(edge_layer[i]);
            for (auto & dv : e.delta_kl_by_domain) {
                if (std::isfinite(dv.second)) {
                    const double scaled = dv.second * alpha;
                    if (!std::isfinite(scaled)) {
                        return fail("surrogate scaling overflow on unit '" + e.unit_id + "'");
                    }
                    dv.second = scaled;
                }
            }
        }
        calibrated_out.push_back(std::move(e));
    }

    res.ok = true;
    return res;
}

AmpDklResult amp_dkl_allocate(const std::vector<AmpDklEdge> & edges, const AmpDklOptions & opts) {
    AmpDklResult res;
    res.mode         = opts.mode;
    res.ladder_name  = opts.ladder_name;
    res.target_bytes = opts.target_bytes;
    auto fail = [&](const std::string & msg) -> AmpDklResult {
        res.ok = false;
        res.error_msg = msg;
        return res;
    };

    if (edges.empty()) return fail("no edges supplied");
    if (opts.target_bytes == 0 && opts.max_steps == 0 && opts.stop_at_bytes == 0) {
        return fail("target_bytes must be > 0");
    }
    if (!std::isfinite(opts.neg_tol) || opts.neg_tol < 0.0) {
        return fail("neg_tol must be finite and >= 0");
    }
    if (!std::isfinite(opts.neg_noise_floor) || opts.neg_noise_floor < 0.0) {
        return fail("neg_noise_floor must be finite and >= 0");
    }
    if (!std::isfinite(opts.min_expert_bpw) || opts.min_expert_bpw < 0.0) {
        return fail("min_expert_bpw must be finite and >= 0");
    }
    if (!std::isfinite(opts.min_down_delta_bpw) || opts.min_down_delta_bpw < 0.0) {
        return fail("min_down_delta_bpw must be finite and >= 0");
    }
    if (!std::isfinite(opts.max_down_delta_bpw)) {
        return fail("max_down_delta_bpw must be finite");
    }
    if (opts.max_down_delta_bpw > 0.0 && opts.max_down_delta_bpw + 1e-9 < opts.min_down_delta_bpw) {
        return fail("max_down_delta_bpw must be >= min_down_delta_bpw");
    }

    // Resolve hard minimum expert bit-rate floor (explicit format/bpw or VRAM-tier default).
    double eff_min_expert_bpw = opts.min_expert_bpw;
    {
        const std::string floor_fmt = !opts.min_expert_format.empty()
                ? amp_dkl_norm_format(opts.min_expert_format)
                : amp_dkl_default_min_expert_format_for_vram_gib(opts.vram_tier_gib);
        if (!floor_fmt.empty()) {
            double fmt_bpw = 0.0;
            if (!amp_dkl_format_nominal_bpw(floor_fmt, fmt_bpw)) {
                return fail("unknown min_expert_format '" + opts.min_expert_format + "'");
            }
            eff_min_expert_bpw = std::max(eff_min_expert_bpw, fmt_bpw);
        }
    }

    // Validate domain weights up front
    double w_sum = 0.0;
    for (const auto & kv : opts.domain_weights) {
        if (!std::isfinite(kv.second) || kv.second < 0.0) {
            return fail("domain weight for '" + kv.first + "' must be finite and >= 0");
        }
        w_sum += kv.second;
    }
    if (!opts.domain_weights.empty() && !(w_sum > 0.0)) {
        return fail("domain_weights sum must be > 0");
    }
    for (const auto & kv : opts.layer_weights) {
        if (!std::isfinite(kv.second) || kv.second < 0.0) {
            return fail("layer weight for layer " + std::to_string(kv.first) + " must be finite and >= 0");
        }
    }

    // Group edges by unit_id and validate format policy + numeric sanity
    std::map<std::string, std::vector<const AmpDklEdge *>> by_unit;
    std::set<std::string> all_domains;
    for (const auto & e : edges) {
        if (e.unit_id.empty()) return fail("edge has empty unit_id");
        const std::string fc = amp_dkl_norm_format(e.format_cur);
        const std::string fn = amp_dkl_norm_format(e.format_next);
        if (fc.empty() || fn.empty()) return fail("edge for '" + e.unit_id + "' has empty format");
        if (fc == fn && !e.pinned) return fail("edge for '" + e.unit_id + "' has identical format_cur and format_next ('" + fc + "')");
        if (!e.pinned && e.bytes_next >= e.bytes_cur) {
            return fail("edge for '" + e.unit_id + "' (" + fc + " -> " + fn + ") must strictly decrease bytes (" +
                        std::to_string((unsigned long long) e.bytes_cur) + " -> " +
                        std::to_string((unsigned long long) e.bytes_next) + ")");
        }
        if (e.pinned && e.bytes_next > e.bytes_cur) {
            return fail("pinned unit '" + e.unit_id + "' has bytes_next > bytes_cur");
        }
        auto check_fmt = [&](const std::string & nm) -> bool {
            ggml_type t = GGML_TYPE_COUNT;
            if (amp_dkl_lookup_ggml_type(nm, t)) {
                if (opts.check_fmt_policy) {
                    std::string why;
                    if (!amp_fmt_is_allowed(t, opts.arch, 0, opts.allow_exp_formats, &why)) {
                        res.error_msg = "unit '" + e.unit_id + "': " + why;
                        return false;
                    }
                }
                return true;
            }
            if (opts.allow_custom_formats || is_known_custom_symbolic(nm)) return true;
            res.error_msg = "unit '" + e.unit_id + "': unknown format '" + nm + "' (set allow_custom_formats to accept symbolic names)";
            return false;
        };
        if (!check_fmt(fc) || (!e.pinned && !check_fmt(fn))) {
            res.ok = false;
            return res;
        }
        if (e.delta_kl_by_domain.empty()) {
            return fail("edge for '" + e.unit_id + "' (" + fc + " -> " + fn + ") has no delta_kl entries");
        }
        for (const auto & dv : e.delta_kl_by_domain) {
            if (!std::isfinite(dv.second)) {
                return fail("non-finite delta_kl for unit '" + e.unit_id + "' domain '" + dv.first + "'");
            }
            all_domains.insert(dv.first);
        }
        by_unit[e.unit_id].push_back(&e);
    }

    // Build effective domain weights
    std::map<std::string, double> eff_dw;
    if (opts.domain_weights.empty()) {
        const double inv = 1.0 / (double) all_domains.size();
        for (const auto & d : all_domains) eff_dw[d] = opts.normalize_domain_weights ? inv : 1.0;
    } else {
        double active_sum = 0.0;
        for (const auto & d : all_domains) {
            auto it = opts.domain_weights.find(d);
            if (it != opts.domain_weights.end()) active_sum += it->second;
        }
        if (!(active_sum > 0.0)) {
            return fail("none of the domains in probe edges have a positive weight in domain_weights");
        }
        for (const auto & d : all_domains) {
            auto it = opts.domain_weights.find(d);
            const double raw_w = (it != opts.domain_weights.end()) ? it->second : 0.0;
            eff_dw[d] = opts.normalize_domain_weights ? (raw_w / active_sum) : raw_w;
        }
    }

    // Assemble contiguous descending format chains per unit
    std::vector<UnitChain> chains;
    chains.reserve(by_unit.size());
    for (const auto & kv : by_unit) {
        const auto & elist = kv.second;
        UnitChain u;
        u.unit_id = kv.first;
        // Sort edges descending by bytes_cur, then bytes_next
        std::vector<const AmpDklEdge *> sorted = elist;
        std::sort(sorted.begin(), sorted.end(), [](const AmpDklEdge * a, const AmpDklEdge * b) {
            if (a->bytes_cur != b->bytes_cur) return a->bytes_cur > b->bytes_cur;
            return a->bytes_next > b->bytes_next;
        });

        bool any_pinned = false;
        for (const auto * ep : sorted) {
            if (ep->pinned) any_pinned = true;
            if (u.layer_idx < 0) u.layer_idx = ep->layer_idx;
            if (u.expert_idx < 0) u.expert_idx = ep->expert_idx;
            if (u.matrix_kind.empty()) u.matrix_kind = ep->matrix_kind;
            if (u.role.empty()) u.role = ep->role;
        }
        auto pit = opts.pinned_units.find(u.unit_id);
        if (pit != opts.pinned_units.end()) any_pinned = pit->second;
        u.pinned = any_pinned;
        infer_unit_ids(u);

        const double lw = (opts.layer_weights.count(u.layer_idx)) ? opts.layer_weights.at(u.layer_idx) : 1.0;

        // First node from highest bytes_cur edge
        const AmpDklEdge * first = sorted[0];
        u.formats.push_back(amp_dkl_norm_format(first->format_cur));
        u.bytes.push_back(first->bytes_cur);

        const bool is_expert_unit = (u.role == "expert") || (u.unit_id.rfind("exp:", 0) == 0);
        if (sorted.size() == 1 && first->pinned &&
            amp_dkl_norm_format(first->format_cur) == amp_dkl_norm_format(first->format_next)) {
            // Single self-edge representing a pinned tensor with no downgrade step; still enforce hard expert floor!
            if (is_expert_unit && eff_min_expert_bpw > 0.0) {
                double f_bpw = 0.0;
                if (!amp_dkl_format_nominal_bpw(u.formats[0], f_bpw)) {
                    return fail("expert unit '" + u.unit_id + "' format '" + u.formats[0] + "' has unknown bpw under min_expert floor");
                }
                if (f_bpw + 1e-6 < eff_min_expert_bpw) {
                    return fail("pinned expert unit '" + u.unit_id + "' format '" + u.formats[0] +
                                "' violates hard min_expert_bpw floor (" + std::to_string(eff_min_expert_bpw) + ")");
                }
            }
            u.hull_next.push_back(-1);
            chains.push_back(std::move(u));
            continue;
        }

        // Verify strict chain contiguity: next edge's (format_cur, bytes_cur) matches previous (format_next, bytes_next)
        for (size_t i = 0; i < sorted.size(); ++i) {
            const AmpDklEdge * ep = sorted[i];
            const std::string fc = amp_dkl_norm_format(ep->format_cur);
            const std::string fn = amp_dkl_norm_format(ep->format_next);
            if (fc != u.formats.back() || ep->bytes_cur != u.bytes.back()) {
                return fail("unit '" + u.unit_id + "' has non-contiguous ladder between '" +
                            u.formats.back() + "' (" + std::to_string((unsigned long long) u.bytes.back()) +
                            " B) and '" + fc + "' (" + std::to_string((unsigned long long) ep->bytes_cur) + " B)");
            }
            if (ep->bytes_next >= ep->bytes_cur) {
                return fail("unit '" + u.unit_id + "' has non-decreasing byte transition '" + fc + "' -> '" + fn + "'");
            }
            const bool is_self_pin = ep->pinned && fc == fn;
            if (!is_self_pin && !opts.allow_partial_domains && ep->delta_kl_by_domain.size() != all_domains.size()) {
                for (const auto & dname : all_domains) {
                    if (!ep->delta_kl_by_domain.count(dname)) {
                        return fail("unit '" + u.unit_id + "' (" + fc + " -> " + fn + ") is missing domain '" +
                                    (dname.empty() ? "<default>" : dname) +
                                    "' (pass allow_partial_domains / --allow-partial-domains to override)");
                    }
                }
            }
            double raw_dkl = 0.0;
            for (const auto & dv : ep->delta_kl_by_domain) {
                raw_dkl += eff_dw[dv.first] * dv.second;
            }
            raw_dkl *= lw;
            if (!std::isfinite(raw_dkl)) {
                return fail("weighted delta_kl overflow for unit '" + u.unit_id + "'");
            }
            double eff_dkl = raw_dkl;
            if (raw_dkl < -opts.neg_tol) {
                ++res.non_monotonic_edges;
                if (opts.non_mono_policy == AMP_DKL_NONMONO_STRICT_FAIL) {
                    return fail("non-monotonic negative delta_kl=" + std::to_string(raw_dkl) +
                                " on unit '" + u.unit_id + "' (" + fc + " -> " + fn + ")");
                }
                if (opts.non_mono_policy == AMP_DKL_NONMONO_CLAMP_ZERO) {
                    eff_dkl = opts.neg_noise_floor;
                    ++res.negative_edges_clamped;
                }
            } else if (raw_dkl < 0.0 && opts.non_mono_policy == AMP_DKL_NONMONO_CLAMP_ZERO) {
                eff_dkl = opts.neg_noise_floor;
            }
            u.formats.push_back(fn);
            u.bytes.push_back(ep->bytes_next);
            u.step_dkl.push_back(eff_dkl);
            u.step_dkl_raw.push_back(raw_dkl);
        }

        // Enforce hard minimum expert bit-rate floor (anti-starvation guard for rare/OOD experts).
        if (is_expert_unit && eff_min_expert_bpw > 0.0) {
            size_t keep_len = 0;
            for (size_t k = 0; k < u.formats.size(); ++k) {
                double f_bpw = 0.0;
                if (!amp_dkl_format_nominal_bpw(u.formats[k], f_bpw)) {
                    return fail("expert unit '" + u.unit_id + "' format '" + u.formats[k] + "' has unknown bpw under min_expert floor");
                }
                if (f_bpw + 1e-6 >= eff_min_expert_bpw) {
                    keep_len = k + 1;
                } else {
                    break;
                }
            }
            if (keep_len == 0) {
                return fail("expert unit '" + u.unit_id + "' starting format '" + u.formats[0] +
                            "' violates hard min_expert_bpw floor (" + std::to_string(eff_min_expert_bpw) + ")");
            }
            if (keep_len < u.formats.size()) {
                u.formats.resize(keep_len);
                u.bytes.resize(keep_len);
                u.step_dkl.resize(keep_len - 1);
                u.step_dkl_raw.resize(keep_len - 1);
            }
        }

        // Compute hull_next pointers (default linear k -> k+1; optional lower convex hull skips non-convex intermediates)
        const int n_fmt = (int) u.formats.size();
        u.hull_next.assign((size_t) n_fmt, -1);
        if (!opts.convexify_hull || n_fmt <= 2) {
            for (int k = 0; k + 1 < n_fmt; ++k) u.hull_next[(size_t) k] = k + 1;
        } else {
            // Cumulative curve x[k] = bytes saved from 0, y[k] = cumulative eff_dkl from 0.
            std::vector<double> x((size_t) n_fmt, 0.0), y((size_t) n_fmt, 0.0);
            for (int k = 0; k + 1 < n_fmt; ++k) {
                x[(size_t) (k + 1)] = (double) (u.bytes[0] - u.bytes[(size_t) (k + 1)]);
                y[(size_t) (k + 1)] = y[(size_t) k] + u.step_dkl[(size_t) k];
            }
            std::vector<int> hull;
            hull.push_back(0);
            for (int k = 1; k < n_fmt; ++k) {
                while (hull.size() >= 2) {
                    const int a = hull[hull.size() - 2];
                    const int b = hull[hull.size() - 1];
                    const double s_ab = (y[(size_t) b] - y[(size_t) a]) / (x[(size_t) b] - x[(size_t) a]);
                    const double s_bk = (y[(size_t) k] - y[(size_t) b]) / (x[(size_t) k] - x[(size_t) b]);
                    if (s_bk + 1e-15 < s_ab) {
                        hull.pop_back();
                        ++res.hull_skipped_edges;
                    } else {
                        break;
                    }
                }
                hull.push_back(k);
            }
            for (size_t i = 0; i + 1 < hull.size(); ++i) {
                u.hull_next[(size_t) hull[i]] = hull[i + 1];
            }
        }
        chains.push_back(std::move(u));
    }

    // Optional joint (up/gate, down) per-expert pairing:
    // Locks gate_proj == up_proj per expert while allowing down_proj independently +min..+max bpw higher,
    // optimizing exact 2D legal states over their lower convex hull and unpacking exact per-projection plans at exit.
    struct JointComp {
        UnitChain orig;
        bool      is_down = false;
    };
    struct JointState {
        int      iu    = 0;
        int      id    = 0;
        uint64_t bytes = 0;
        double   dkl   = 0.0;
        double   raw   = 0.0;
        double   bu    = 0.0;
        double   bd    = 0.0;
    };
    struct JointExpertGroup {
        std::vector<JointComp>  comps;
        std::vector<JointState> states;
    };
    std::vector<JointExpertGroup> joint_groups;
    std::vector<int> chain_joint_idx; // -1 for ordinary units, else index into joint_groups

    if (opts.joint_expert_up_down) {
        std::vector<UnitChain> kept_chains;
        std::map<std::pair<int32_t, int32_t>, std::vector<size_t>> exp_groups;
        std::vector<uint8_t> consumed(chains.size(), 0u);
        for (size_t i = 0; i < chains.size(); ++i) {
            const auto & u = chains[i];
            const bool is_exp_proj = (u.role == "expert" || u.unit_id.rfind("exp:", 0) == 0) &&
                    (u.matrix_kind == "gate" || u.matrix_kind == "up" || u.matrix_kind == "gate_up" || u.matrix_kind == "down");
            if (is_exp_proj) {
                if (u.layer_idx < 0 || u.expert_idx < 0) {
                    return fail("joint_expert_up_down requires valid (layer, expert) on unit '" + u.unit_id + "'");
                }
                exp_groups[{ u.layer_idx, u.expert_idx }].push_back(i);
                consumed[i] = 1u;
            }
        }
        for (size_t i = 0; i < chains.size(); ++i) {
            if (!consumed[i]) {
                kept_chains.push_back(std::move(chains[i]));
                chain_joint_idx.push_back(-1);
            }
        }
        auto cum_vec = [](const std::vector<double> & steps) {
            std::vector<double> c(steps.size() + 1, 0.0);
            for (size_t k = 0; k < steps.size(); ++k) c[k + 1] = c[k] + steps[k];
            return c;
        };
        auto find_start_idx = [&](const UnitChain & u, int & idx_out) -> bool {
            idx_out = 0;
            auto it = opts.start_state.find(u.unit_id);
            if (it == opts.start_state.end()) return true;
            const std::string want = amp_dkl_norm_format(it->second);
            for (size_t k = 0; k < u.formats.size(); ++k) {
                if (u.formats[k] == want) { idx_out = (int) k; return true; }
            }
            return false;
        };

        for (const auto & gkv : exp_groups) {
            const int32_t l_idx = gkv.first.first;
            const int32_t e_idx = gkv.first.second;
            int idx_gate = -1, idx_up = -1, idx_gu = -1, idx_dn = -1;
            for (size_t ci : gkv.second) {
                const std::string & mk = chains[ci].matrix_kind;
                if      (mk == "gate")    { if (idx_gate >= 0) return fail("duplicate gate unit for exp:" + std::to_string(l_idx) + ":" + std::to_string(e_idx)); idx_gate = (int) ci; }
                else if (mk == "up")      { if (idx_up   >= 0) return fail("duplicate up unit for exp:"   + std::to_string(l_idx) + ":" + std::to_string(e_idx)); idx_up   = (int) ci; }
                else if (mk == "gate_up") { if (idx_gu   >= 0) return fail("duplicate gate_up unit for exp:" + std::to_string(l_idx) + ":" + std::to_string(e_idx)); idx_gu = (int) ci; }
                else if (mk == "down")    { if (idx_dn   >= 0) return fail("duplicate down unit for exp:" + std::to_string(l_idx) + ":" + std::to_string(e_idx)); idx_dn   = (int) ci; }
            }
            if (idx_dn < 0) {
                return fail("joint_expert_up_down: missing down unit for exp:" + std::to_string(l_idx) + ":" + std::to_string(e_idx));
            }
            if (idx_gu >= 0 && (idx_gate >= 0 || idx_up >= 0)) {
                return fail("joint_expert_up_down: cannot mix gate_up with separate gate/up on exp:" + std::to_string(l_idx) + ":" + std::to_string(e_idx));
            }
            if (idx_gu < 0 && idx_up < 0) {
                return fail("joint_expert_up_down: missing up/gate_up unit for exp:" + std::to_string(l_idx) + ":" + std::to_string(e_idx));
            }
            if (idx_gate >= 0 && idx_up < 0) {
                return fail("joint_expert_up_down: gate unit without matching up unit for exp:" + std::to_string(l_idx) + ":" + std::to_string(e_idx));
            }

            const UnitChain & dn = chains[(size_t) idx_dn];
            std::vector<std::string> gu_fmts;
            std::vector<uint64_t>    gu_bytes;
            std::vector<double>      gu_cum, gu_raw;
            bool                     gu_pinned = false;
            int                      gu_start  = 0;
            JointExpertGroup jg;

            if (idx_gate >= 0 && idx_up >= 0) {
                const UnitChain & gt = chains[(size_t) idx_gate];
                const UnitChain & up = chains[(size_t) idx_up];
                if (gt.formats != up.formats) {
                    return fail("joint_expert_up_down: gate and up ladders must match on exp:" + std::to_string(l_idx) + ":" + std::to_string(e_idx));
                }
                int gs = 0, us = 0;
                if (!find_start_idx(gt, gs) || !find_start_idx(up, us)) {
                    return fail("start_state format not in ladder for exp:" + std::to_string(l_idx) + ":" + std::to_string(e_idx));
                }
                if (opts.start_state.count(gt.unit_id) && opts.start_state.count(up.unit_id) && gs != us) {
                    return fail("joint_expert_up_down: start_state disagrees between gate and up on exp:" + std::to_string(l_idx) + ":" + std::to_string(e_idx));
                }
                gu_start = std::max(gs, us);
                gu_fmts  = gt.formats;
                gu_bytes.resize(gu_fmts.size());
                const auto gc = cum_vec(gt.step_dkl), uc = cum_vec(up.step_dkl);
                const auto gr = cum_vec(gt.step_dkl_raw), ur = cum_vec(up.step_dkl_raw);
                gu_cum.resize(gu_fmts.size());
                gu_raw.resize(gu_fmts.size());
                for (size_t k = 0; k < gu_fmts.size(); ++k) {
                    gu_bytes[k] = gt.bytes[k] + up.bytes[k];
                    gu_cum[k]   = gc[k] + uc[k];
                    gu_raw[k]   = gr[k] + ur[k];
                }
                gu_pinned = gt.pinned || up.pinned;
                jg.comps.push_back(JointComp{ gt, false });
                jg.comps.push_back(JointComp{ up, false });
            } else {
                const UnitChain & gu = chains[(size_t) (idx_gu >= 0 ? idx_gu : idx_up)];
                if (!find_start_idx(gu, gu_start)) {
                    return fail("start_state format not in ladder for unit '" + gu.unit_id + "'");
                }
                gu_fmts   = gu.formats;
                gu_bytes  = gu.bytes;
                gu_cum    = cum_vec(gu.step_dkl);
                gu_raw    = cum_vec(gu.step_dkl_raw);
                gu_pinned = gu.pinned;
                jg.comps.push_back(JointComp{ gu, false });
            }

            int dn_start = 0;
            if (!find_start_idx(dn, dn_start)) {
                return fail("start_state format not in ladder for unit '" + dn.unit_id + "'");
            }
            const bool has_explicit_start =
                    opts.start_state.count(dn.unit_id) > 0 ||
                    (idx_gate >= 0 && opts.start_state.count(chains[(size_t) idx_gate].unit_id) > 0) ||
                    (idx_up   >= 0 && opts.start_state.count(chains[(size_t) idx_up].unit_id) > 0) ||
                    (idx_gu   >= 0 && opts.start_state.count(chains[(size_t) idx_gu].unit_id) > 0);
            if (has_explicit_start) {
                double bu_s = 0.0, bd_s = 0.0;
                if (!amp_dkl_format_nominal_bpw(gu_fmts[(size_t) gu_start], bu_s) ||
                    !amp_dkl_format_nominal_bpw(dn.formats[(size_t) dn_start], bd_s)) {
                    return fail("joint_expert_up_down: unknown nominal bpw in start_state for exp:" +
                                std::to_string(l_idx) + ":" + std::to_string(e_idx));
                }
                const double ds = bd_s - bu_s;
                if (ds + 1e-6 < opts.min_down_delta_bpw ||
                    (opts.max_down_delta_bpw > 0.0 && ds - 1e-6 > opts.max_down_delta_bpw)) {
                    return fail("joint_expert_up_down: start_state pair (" + gu_fmts[(size_t) gu_start] + ", " +
                                dn.formats[(size_t) dn_start] + ") violates down-delta bounds on exp:" +
                                std::to_string(l_idx) + ":" + std::to_string(e_idx));
                }
            }
            const auto dn_cum = cum_vec(dn.step_dkl);
            const auto dn_raw = cum_vec(dn.step_dkl_raw);
            jg.comps.push_back(JointComp{ dn, true });

            std::vector<JointState> raw_states;
            const int iu_end = gu_pinned ? (gu_start + 1) : (int) gu_fmts.size();
            const int id_end = dn.pinned ? (dn_start + 1) : (int) dn.formats.size();
            for (int iu = gu_start; iu < iu_end; ++iu) {
                double bu = 0.0;
                if (!amp_dkl_format_nominal_bpw(gu_fmts[(size_t) iu], bu)) {
                    return fail("joint_expert_up_down: unknown nominal bpw for format '" + gu_fmts[(size_t) iu] + "'");
                }
                for (int id = dn_start; id < id_end; ++id) {
                    double bd = 0.0;
                    if (!amp_dkl_format_nominal_bpw(dn.formats[(size_t) id], bd)) {
                        return fail("joint_expert_up_down: unknown nominal bpw for format '" + dn.formats[(size_t) id] + "'");
                    }
                    const double delta = bd - bu;
                    if (delta + 1e-6 < opts.min_down_delta_bpw) continue;
                    if (opts.max_down_delta_bpw > 0.0 && delta - 1e-6 > opts.max_down_delta_bpw) continue;
                    raw_states.push_back(JointState{
                        iu, id,
                        gu_bytes[(size_t) iu] + dn.bytes[(size_t) id],
                        gu_cum[(size_t) iu]   + dn_cum[(size_t) id],
                        gu_raw[(size_t) iu]   + dn_raw[(size_t) id],
                        bu, bd
                    });
                }
            }
            if (raw_states.empty()) {
                return fail("joint_expert_up_down: no legal (gate/up, down) states satisfy down-delta bounds for exp:" +
                            std::to_string(l_idx) + ":" + std::to_string(e_idx));
            }
            // Sort descending by total bytes; for identical bytes keep lowest dKL (tie-break higher down bpw, then higher up bpw).
            std::sort(raw_states.begin(), raw_states.end(), [](const JointState & a, const JointState & b) {
                if (a.bytes != b.bytes) return a.bytes > b.bytes;
                if (a.dkl   != b.dkl)   return a.dkl   < b.dkl;
                if (a.bd    != b.bd)    return a.bd    > b.bd;
                return a.bu > b.bu;
            });
            for (const auto & st : raw_states) {
                if (jg.states.empty() || st.bytes < jg.states.back().bytes) {
                    jg.states.push_back(st);
                }
            }

            UnitChain jc;
            jc.unit_id     = "exp:" + std::to_string(l_idx) + ":" + std::to_string(e_idx) + ":joint";
            jc.layer_idx   = l_idx;
            jc.expert_idx  = e_idx;
            jc.matrix_kind = "joint";
            jc.role        = "expert";
            jc.pinned      = (gu_pinned && dn.pinned);
            const double base_dkl = jg.states[0].dkl;
            const double base_raw = jg.states[0].raw;
            for (size_t s = 0; s < jg.states.size(); ++s) {
                const auto & st = jg.states[s];
                jc.formats.push_back(gu_fmts[(size_t) st.iu] + "+" + dn.formats[(size_t) st.id]);
                jc.bytes.push_back(st.bytes);
                if (s > 0) {
                    jc.step_dkl.push_back((st.dkl - base_dkl) - (jg.states[s - 1].dkl - base_dkl));
                    jc.step_dkl_raw.push_back((st.raw - base_raw) - (jg.states[s - 1].raw - base_raw));
                }
            }
            // Lower convex hull over 2D (bytes_saved, dKL) guarantees exact Lagrangian optimality across interleaved (up/gate, down) moves.
            const int n_st = (int) jc.formats.size();
            jc.hull_next.assign((size_t) n_st, -1);
            if (n_st >= 2) {
                std::vector<double> x((size_t) n_st, 0.0), y((size_t) n_st, 0.0);
                for (int k = 1; k < n_st; ++k) {
                    x[(size_t) k] = (double) (jc.bytes[0] - jc.bytes[(size_t) k]);
                    y[(size_t) k] = jg.states[(size_t) k].dkl - base_dkl;
                }
                std::vector<int> hull;
                hull.push_back(0);
                for (int k = 1; k < n_st; ++k) {
                    while (hull.size() >= 2) {
                        const int a = hull[hull.size() - 2];
                        const int b = hull[hull.size() - 1];
                        const double s_ab = (y[(size_t) b] - y[(size_t) a]) / (x[(size_t) b] - x[(size_t) a]);
                        const double s_bk = (y[(size_t) k] - y[(size_t) b]) / (x[(size_t) k] - x[(size_t) b]);
                        if (s_bk + 1e-15 < s_ab) {
                            hull.pop_back();
                        } else {
                            break;
                        }
                    }
                    hull.push_back(k);
                }
                for (size_t hi = 0; hi + 1 < hull.size(); ++hi) {
                    jc.hull_next[(size_t) hull[hi]] = hull[hi + 1];
                }
            }
            chain_joint_idx.push_back((int) joint_groups.size());
            joint_groups.push_back(std::move(jg));
            kept_chains.push_back(std::move(jc));
        }
        chains = std::move(kept_chains);
    } else {
        chain_joint_idx.assign(chains.size(), -1);
    }

    // Initialize state (start at step 0, or resume from opts.start_state for iterative refresh)
    const size_t n_units = chains.size();
    std::vector<int> cur_step(n_units, 0);
    std::vector<int> start_step(n_units, 0);
    std::vector<double> unit_cum_dkl(n_units, 0.0);
    std::vector<double> unit_cum_raw(n_units, 0.0);
    std::vector<double> unit_last_ratio(n_units, 0.0);

    uint64_t total_bytes = 0;
    uint64_t all_max = 0;
    uint64_t all_min = 0;
    for (size_t i = 0; i < n_units; ++i) {
        const auto & u = chains[i];
        if (all_max > std::numeric_limits<uint64_t>::max() - u.bytes[0]) return fail("all_max_bytes overflow");
        all_max += u.bytes[0];
        const uint64_t u_min = u.pinned ? u.bytes[0] : u.bytes.back();
        if (chain_joint_idx[i] < 0 && opts.start_state.count(u.unit_id)) {
            const std::string want = amp_dkl_norm_format(opts.start_state.at(u.unit_id));
            int found = -1;
            for (size_t k = 0; k < u.formats.size(); ++k) {
                if (u.formats[k] == want) { found = (int) k; break; }
            }
            if (found < 0) {
                return fail("start_state format '" + want + "' not in ladder for unit '" + u.unit_id + "'");
            }
            if (u.pinned && found != 0) {
                // Keep pinned units at their explicit start_state format when resuming
                cur_step[i] = found;
                start_step[i] = found;
                all_min += u.bytes[(size_t) found];
            } else {
                cur_step[i] = found;
                start_step[i] = found;
                all_min += u.pinned ? u.bytes[(size_t) found] : u.bytes.back();
            }
        } else {
            all_min += u_min;
        }
        if (chain_joint_idx[i] >= 0) {
            for (const auto & comp : joint_groups[(size_t) chain_joint_idx[i]].comps) {
                if (comp.orig.pinned) ++res.n_pinned;
            }
        } else if (u.pinned) {
            ++res.n_pinned;
        }
        const uint64_t ub = u.bytes[(size_t) cur_step[i]];
        if (total_bytes > std::numeric_limits<uint64_t>::max() - ub) return fail("total_bytes overflow");
        total_bytes += ub;
    }

    res.all_max_bytes = all_max;
    res.all_min_bytes = all_min;
    res.start_bytes   = total_bytes;

    // Effective stopping threshold: stop_at_bytes (iterative refresh) overrides target_bytes only if higher
    const uint64_t stop_cap = (opts.stop_at_bytes > 0 && opts.stop_at_bytes > opts.target_bytes)
                                  ? opts.stop_at_bytes
                                  : opts.target_bytes;
    if (opts.target_bytes > 0 && all_min > opts.target_bytes && opts.max_steps == 0 && opts.stop_at_bytes == 0) {
        return fail("infeasible target_bytes=" + std::to_string((unsigned long long) opts.target_bytes) +
                    ": pinned+minimum floor requires " + std::to_string((unsigned long long) all_min) + " B (shortfall " +
                    std::to_string((unsigned long long) (all_min - opts.target_bytes)) + " B)");
    }

    // Helper: compute step sum (eff, raw) across [a -> b]
    auto edge_dkl = [](const UnitChain & u, int a, int b) -> std::pair<double, double> {
        double eff = 0.0, raw = 0.0;
        for (int k = a; k < b; ++k) {
            eff += u.step_dkl[(size_t) k];
            raw += u.step_dkl_raw[(size_t) k];
        }
        return { eff, raw };
    };

    // Build initial greedy min-heap on dKL / dBytes
    std::priority_queue<HeapItem, std::vector<HeapItem>, std::greater<HeapItem>> pq;
    auto push_next = [&](size_t i, int from) {
        const auto & u = chains[i];
        if (u.pinned) return;
        const int to = u.hull_next[(size_t) from];
        if (to < 0) return;
        const uint64_t db = u.bytes[(size_t) from] - u.bytes[(size_t) to];
        const auto dk = edge_dkl(u, from, to);
        pq.push(HeapItem{ dk.first / (double) db, db, i, from, to, dk.first, dk.second, u.unit_id });
    };
    for (size_t i = 0; i < n_units; ++i) {
        if (!chains[i].pinned) {
            // If resumed at a skipped hull point, advance linearly to the next valid step.
            const int cs = cur_step[i];
            if (chains[i].hull_next[(size_t) cs] >= 0) {
                push_next(i, cs);
            } else if (cs + 1 < (int) chains[i].formats.size()) {
                const uint64_t db = chains[i].bytes[(size_t) cs] - chains[i].bytes[(size_t) (cs + 1)];
                const auto dk = edge_dkl(chains[i], cs, cs + 1);
                pq.push(HeapItem{ dk.first / (double) db, db, i, cs, cs + 1, dk.first, dk.second, chains[i].unit_id });
            }
        }
    }

    // Track applied moves so optional --fill-slack can reverse highest-cost moves fitting the leftover slack.
    struct AppliedMove {
        size_t   unit_pos;
        int      from_step;
        int      to_step;
        uint64_t dbytes;
        double   eff_dkl;
        double   raw_dkl;
        double   ratio;
    };
    std::vector<AppliedMove> applied;

    while (total_bytes > stop_cap) {
        if (opts.max_steps > 0 && res.steps_applied >= opts.max_steps) {
            res.stopped_early = true;
            res.stop_reason   = "max_steps";
            break;
        }
        if (pq.empty()) {
            res.stopped_early = true;
            res.stop_reason   = "exhausted";
            break;
        }
        const HeapItem top = pq.top();
        pq.pop();
        if (cur_step[top.unit_pos] != top.from_step) continue;
        cur_step[top.unit_pos] = top.to_step;
        total_bytes -= top.dbytes;
        res.total_delta_kl     += top.eff_dkl;
        res.total_delta_kl_raw += top.raw_dkl;
        unit_cum_dkl[top.unit_pos] += top.eff_dkl;
        unit_cum_raw[top.unit_pos] += top.raw_dkl;
        unit_last_ratio[top.unit_pos] = top.ratio;
        ++res.steps_applied;
        applied.push_back(AppliedMove{ top.unit_pos, top.from_step, top.to_step, top.dbytes, top.eff_dkl, top.raw_dkl, top.ratio });
        push_next(top.unit_pos, top.to_step);
    }

    if (res.stop_reason.empty()) {
        if (opts.stop_at_bytes > 0 && total_bytes > opts.target_bytes) {
            res.stopped_early = true;
            res.stop_reason   = "stop_at_bytes";
        } else {
            res.stop_reason = "target_met";
        }
    }

    // Optional slack-fill pass: if total_bytes < target_bytes, greedily revert the highest-ratio frontier
    // downgrades whose byte cost fits inside the remaining slack (never exceeds target_bytes).
    if (opts.fill_slack && !res.stopped_early && opts.target_bytes > 0 && total_bytes < opts.target_bytes) {
        for (;;) {
            const uint64_t slack = opts.target_bytes - total_bytes;
            int best_idx = -1;
            double best_ratio = 0.0; // P1-9: never revert negative-efficiency (total_delta_kl-worsening) moves
            uint64_t best_db = 0;
            // Only consider each unit's MOST RECENT applied move so chains remain exact.
            std::vector<int> latest_idx(n_units, -1);
            for (size_t m = 0; m < applied.size(); ++m) {
                if (applied[m].to_step == cur_step[applied[m].unit_pos]) latest_idx[applied[m].unit_pos] = (int) m;
            }
            for (size_t i = 0; i < n_units; ++i) {
                const int mi = latest_idx[i];
                if (mi < 0) continue;
                const auto & mv = applied[(size_t) mi];
                if (mv.dbytes > slack || !(mv.eff_dkl > 0.0)) continue;
                if (mv.ratio > best_ratio || (mv.ratio == best_ratio && mv.dbytes > best_db)) {
                    best_ratio = mv.ratio;
                    best_db = mv.dbytes;
                    best_idx = mi;
                }
            }
            if (best_idx < 0) break;
            const auto & mv = applied[(size_t) best_idx];
            cur_step[mv.unit_pos] = mv.from_step;
            total_bytes += mv.dbytes;
            res.total_delta_kl     -= mv.eff_dkl;
            res.total_delta_kl_raw -= mv.raw_dkl;
            unit_cum_dkl[mv.unit_pos] -= mv.eff_dkl;
            unit_cum_raw[mv.unit_pos] -= mv.raw_dkl;
            ++res.slack_upgrades_applied;
        }
    }

    res.total_bytes = total_bytes;
    res.met_target  = (opts.target_bytes == 0) || (total_bytes <= opts.target_bytes);
    res.slack_bytes = (opts.target_bytes > total_bytes) ? (opts.target_bytes - total_bytes) : 0;

    // Populate unit records, per-format summaries, and baseline diff
    res.units.reserve(n_units);
    if (!opts.baseline_fmt.empty()) res.baseline_diff.has_baseline = true;
    auto record_unit = [&](AmpDklUnitPlan up, const UnitChain & u_ref) {
        res.per_format_counts[up.format] += 1;
        res.per_format_bytes[up.format]  += up.bytes;

        if (!opts.baseline_fmt.empty()) {
            auto bit = opts.baseline_fmt.find(u_ref.unit_id);
            if (bit == opts.baseline_fmt.end()) {
                ++res.baseline_diff.n_missing_in_base;
            } else {
                const std::string bf = amp_dkl_norm_format(bit->second);
                up.base_format = bf;
                ++res.baseline_diff.n_matched;
                for (size_t k = 0; k < u_ref.formats.size(); ++k) {
                    if (u_ref.formats[k] == bf) { up.base_bytes = u_ref.bytes[k]; break; }
                }
                if (up.base_bytes > 0) {
                    res.baseline_diff.delta_bytes_vs_base += (int64_t) up.bytes - (int64_t) up.base_bytes;
                }
                if (up.format == bf) ++res.baseline_diff.n_unchanged;
                else if (up.base_bytes > 0 && up.bytes > up.base_bytes) ++res.baseline_diff.n_upgraded;
                else if (up.base_bytes > 0 && up.bytes < up.base_bytes) ++res.baseline_diff.n_downgraded;
                else ++res.baseline_diff.n_upgraded;
            }
        }
        res.units.push_back(std::move(up));
    };

    for (size_t i = 0; i < n_units; ++i) {
        if (chain_joint_idx[i] >= 0) {
            const auto & jg = joint_groups[(size_t) chain_joint_idx[i]];
            const auto & st_start = jg.states[(size_t) start_step[i]];
            const auto & st_cur   = jg.states[(size_t) cur_step[i]];
            for (const auto & comp : jg.comps) {
                const auto & c = comp.orig;
                const int s0 = comp.is_down ? st_start.id : st_start.iu;
                const int s1 = comp.is_down ? st_cur.id   : st_cur.iu;
                double cdkl = 0.0, craw = 0.0;
                if (s1 >= s0) {
                    for (int k = s0; k < s1; ++k) {
                        cdkl += c.step_dkl[(size_t) k];
                        craw += c.step_dkl_raw[(size_t) k];
                    }
                } else {
                    for (int k = s1; k < s0; ++k) {
                        cdkl -= c.step_dkl[(size_t) k];
                        craw -= c.step_dkl_raw[(size_t) k];
                    }
                }
                AmpDklUnitPlan up;
                up.unit_id      = c.unit_id;
                up.format       = c.formats[(size_t) s1];
                up.start_format = c.formats[(size_t) s0];
                up.bytes        = c.bytes[(size_t) s1];
                up.start_bytes  = c.bytes[(size_t) s0];
                up.step_idx     = s1;
                up.n_formats    = (int32_t) c.formats.size();
                up.layer_idx    = c.layer_idx;
                up.expert_idx   = c.expert_idx;
                up.matrix_kind  = c.matrix_kind;
                up.role         = c.role;
                up.pinned       = c.pinned;
                up.cum_dkl      = cdkl;
                up.cum_dkl_raw  = craw;
                up.last_ratio   = unit_last_ratio[i];
                record_unit(std::move(up), c);
            }
            continue;
        }
        const auto & u = chains[i];
        AmpDklUnitPlan up;
        up.unit_id      = u.unit_id;
        up.format       = u.formats[(size_t) cur_step[i]];
        up.start_format = u.formats[(size_t) start_step[i]];
        up.bytes        = u.bytes[(size_t) cur_step[i]];
        up.start_bytes  = u.bytes[(size_t) start_step[i]];
        up.step_idx     = cur_step[i];
        up.n_formats    = (int32_t) u.formats.size();
        up.layer_idx    = u.layer_idx;
        up.expert_idx   = u.expert_idx;
        up.matrix_kind  = u.matrix_kind;
        up.role         = u.role;
        up.pinned       = u.pinned;
        up.cum_dkl      = unit_cum_dkl[i];
        up.cum_dkl_raw  = unit_cum_raw[i];
        up.last_ratio   = unit_last_ratio[i];
        record_unit(std::move(up), u);
    }
    if (opts.joint_expert_up_down) {
        std::sort(res.units.begin(), res.units.end(), [](const AmpDklUnitPlan & a, const AmpDklUnitPlan & b) {
            return a.unit_id < b.unit_id;
        });
    }

    if (!res.met_target && !res.stopped_early) {
        return fail("target_bytes=" + std::to_string((unsigned long long) opts.target_bytes) +
                    " not met (final=" + std::to_string((unsigned long long) total_bytes) + ")");
    }
    res.ok = true;
    return res;
}

bool amp_dkl_write_json(const std::string & path, const AmpDklResult & res, const AmpDklOptions & opts, std::string * err, const AmpDklSurrogateCal * surr_cal, const std::vector<AmpDklLayerBucketPlan> * moe_buckets) {
    const fs::path tmp = make_unique_tmp_path(fs::path(path));
    {
        std::ofstream o(tmp, std::ios::trunc);
        if (!o) { if (err) *err = "cannot write '" + tmp.string() + "'"; return false; }
        o << std::setprecision(10);
        o << "{\n";
        o << "  \"schema\": \"amp_dkl_plan_v1\",\n";
        o << "  \"mode\": \"" << json_escape(amp_dkl_mode_name(res.mode)) << "\",\n";
        o << "  \"ladder\": \"" << json_escape(res.ladder_name) << "\",\n";
        o << "  \"met_target\": " << (res.met_target ? "true" : "false") << ",\n";
        o << "  \"stopped_early\": " << (res.stopped_early ? "true" : "false") << ",\n";
        o << "  \"stop_reason\": \"" << json_escape(res.stop_reason) << "\",\n";
        o << "  \"convexify_hull\": " << (opts.convexify_hull ? "true" : "false") << ",\n";
        o << "  \"fill_slack\": " << (opts.fill_slack ? "true" : "false") << ",\n";
        o << "  \"target_bytes\": " << res.target_bytes << ",\n";
        o << "  \"all_max_bytes\": " << res.all_max_bytes << ",\n";
        o << "  \"all_min_bytes\": " << res.all_min_bytes << ",\n";
        o << "  \"start_bytes\": " << res.start_bytes << ",\n";
        o << "  \"total_bytes\": " << res.total_bytes << ",\n";
        o << "  \"slack_bytes\": " << res.slack_bytes << ",\n";
        o << "  \"steps_applied\": " << res.steps_applied << ",\n";
        o << "  \"slack_upgrades_applied\": " << res.slack_upgrades_applied << ",\n";
        o << "  \"n_pinned\": " << res.n_pinned << ",\n";
        o << "  \"non_monotonic_edges\": " << res.non_monotonic_edges << ",\n";
        o << "  \"negative_edges_clamped\": " << res.negative_edges_clamped << ",\n";
        o << "  \"hull_skipped_edges\": " << res.hull_skipped_edges << ",\n";
        o << "  \"total_delta_kl\": " << res.total_delta_kl << ",\n";
        o << "  \"total_delta_kl_raw\": " << res.total_delta_kl_raw << ",\n";
        o << "  \"per_format_counts\": {\n";
        size_t idx = 0;
        for (const auto & kv : res.per_format_counts) {
            o << "    \"" << json_escape(kv.first) << "\": " << kv.second << (++idx < res.per_format_counts.size() ? "," : "") << "\n";
        }
        o << "  },\n";
        o << "  \"per_format_bytes\": {\n";
        idx = 0;
        for (const auto & kv : res.per_format_bytes) {
            o << "    \"" << json_escape(kv.first) << "\": " << kv.second << (++idx < res.per_format_bytes.size() ? "," : "") << "\n";
        }
        o << "  },\n";
        o << "  \"baseline_diff\": {\n";
        o << "    \"has_baseline\": " << (res.baseline_diff.has_baseline ? "true" : "false") << ",\n";
        o << "    \"n_matched\": " << res.baseline_diff.n_matched << ",\n";
        o << "    \"n_upgraded\": " << res.baseline_diff.n_upgraded << ",\n";
        o << "    \"n_downgraded\": " << res.baseline_diff.n_downgraded << ",\n";
        o << "    \"n_unchanged\": " << res.baseline_diff.n_unchanged << ",\n";
        o << "    \"n_missing_in_base\": " << res.baseline_diff.n_missing_in_base << ",\n";
        o << "    \"delta_bytes_vs_base\": " << res.baseline_diff.delta_bytes_vs_base << "\n";
        o << "  },\n";
        if (surr_cal != nullptr) {
            o << "  \"surrogate_calibration\": {\n";
            o << "    \"has_global_alpha\": " << (surr_cal->has_global_alpha ? "true" : "false") << ",\n";
            o << "    \"global_alpha\": " << surr_cal->global_alpha << ",\n";
            o << "    \"min_probes_per_layer\": " << surr_cal->min_probes_per_layer << ",\n";
            o << "    \"rho_warn_threshold\": " << surr_cal->rho_warn_threshold << ",\n";
            o << "    \"n_matched_total\": " << surr_cal->n_matched_total << ",\n";
            o << "    \"n_valid_ratios_total\": " << surr_cal->n_valid_ratios_total << ",\n";
            o << "    \"n_skipped_degen_total\": " << surr_cal->n_skipped_degen_total << ",\n";
            o << "    \"n_mode_a_unmatched\": " << surr_cal->n_mode_a_unmatched << ",\n";
            o << "    \"n_fallback_layers\": " << surr_cal->n_fallback_layers << ",\n";
            o << "    \"n_low_rho_layers\": " << surr_cal->n_low_rho_layers << ",\n";
            o << "    \"warnings\": [";
            for (size_t wi = 0; wi < surr_cal->warnings.size(); ++wi) {
                if (wi > 0) o << ", ";
                o << "\"" << json_escape(surr_cal->warnings[wi]) << "\"";
            }
            o << "],\n";
            o << "    \"layers\": [\n";
            for (size_t li = 0; li < surr_cal->layers.size(); ++li) {
                const auto & lc = surr_cal->layers[li];
                o << "      {\"layer\":" << lc.layer_idx
                  << ",\"alpha\":" << lc.alpha
                  << ",\"rho\":";
                if (lc.rho_valid) o << lc.spearman_rho;
                else o << "null";
                o << ",\"rho_valid\":" << (lc.rho_valid ? "true" : "false")
                  << ",\"n_matched\":" << lc.n_matched
                  << ",\"n_valid_ratios\":" << lc.n_valid_ratios
                  << ",\"n_skipped_degen\":" << lc.n_skipped_degen
                  << ",\"n_mode_b_edges\":" << lc.n_mode_b_edges
                  << ",\"used_fallback\":" << (lc.used_fallback ? "true" : "false")
                  << ",\"fallback_reason\":\"" << json_escape(lc.fallback_reason) << "\""
                  << ",\"low_rho_warning\":" << (lc.low_rho_warning ? "true" : "false")
                  << ",\"degenerate_rank\":" << (lc.degenerate_rank ? "true" : "false")
                  << "}" << (li + 1 < surr_cal->layers.size() ? "," : "") << "\n";
            }
            o << "    ]\n";
            o << "  },\n";
        }
        if (moe_buckets != nullptr) {
            o << "  \"moe_buckets\": [\n";
            for (size_t li = 0; li < moe_buckets->size(); ++li) {
                const auto & lp = (*moe_buckets)[li];
                o << "    {\"layer\":" << lp.layer_idx
                  << ",\"n_expert\":" << lp.n_expert
                  << ",\"n_buckets\":" << lp.n_buckets
                  << ",\"bytes_before\":" << lp.bytes_before
                  << ",\"bytes_after\":" << lp.bytes_after
                  << ",\"delta_bytes\":" << lp.delta_bytes
                  << ",\"n_merged_groups\":" << lp.n_merged_groups
                  << ",\"n_merged_experts\":" << lp.n_merged_experts
                  << ",\"buckets\":[";
                for (size_t bi = 0; bi < lp.buckets.size(); ++bi) {
                    const auto & bg = lp.buckets[bi];
                    if (bi > 0) o << ",";
                    o << "{\"bucket\":" << bi
                      << ",\"format_gate_up\":\"" << json_escape(bg.format_gate_up) << "\""
                      << ",\"format_down\":\"" << json_escape(bg.format_down) << "\""
                      << ",\"count\":" << bg.expert_ids.size()
                      << ",\"expert_ids\":[";
                    for (size_t ei = 0; ei < bg.expert_ids.size(); ++ei) {
                        if (ei > 0) o << ",";
                        o << bg.expert_ids[ei];
                    }
                    o << "]}";
                }
                o << "],\"perm\":[";
                for (size_t pi = 0; pi < lp.perm.size(); ++pi) {
                    if (pi > 0) o << ",";
                    o << lp.perm[pi];
                }
                o << "]}" << (li + 1 < moe_buckets->size() ? "," : "") << "\n";
            }
            o << "  ],\n";
        }
        o << "  \"units\": [\n";
        for (size_t i = 0; i < res.units.size(); ++i) {
            const auto & u = res.units[i];
            o << "    {\"unit_id\":\"" << json_escape(u.unit_id) << "\""
              << ",\"format\":\"" << json_escape(u.format) << "\""
              << ",\"start_format\":\"" << json_escape(u.start_format) << "\""
              << ",\"base_format\":\"" << json_escape(u.base_format) << "\""
              << ",\"bytes\":" << u.bytes
              << ",\"step_idx\":" << u.step_idx
              << ",\"layer\":" << u.layer_idx
              << ",\"expert\":" << u.expert_idx
              << ",\"matrix\":\"" << json_escape(u.matrix_kind) << "\""
              << ",\"role\":\"" << json_escape(u.role) << "\""
              << ",\"pinned\":" << (u.pinned ? "true" : "false")
              << ",\"cum_dkl\":" << u.cum_dkl
              << ",\"last_ratio\":" << u.last_ratio
              << "}" << (i + 1 < res.units.size() ? "," : "") << "\n";
        }
        o << "  ]\n";
        o << "}\n";
        if (!o) { if (err) *err = "write failed for '" + tmp.string() + "'"; return false; }
    }
    return atomic_replace_file(tmp, fs::path(path), err);
}

bool amp_dkl_write_tsv(const std::string & path, const AmpDklResult & res, std::string * err) {
    const fs::path tmp = make_unique_tmp_path(fs::path(path));
    {
        std::ofstream o(tmp, std::ios::trunc);
        if (!o) { if (err) *err = "cannot write '" + tmp.string() + "'"; return false; }
        o << std::setprecision(10);
        o << "# mode " << amp_dkl_mode_name(res.mode) << " ladder " << res.ladder_name
          << " target_bytes " << res.target_bytes << " total_bytes " << res.total_bytes
          << " total_delta_kl " << res.total_delta_kl << "\n";
        o << "# unit_id\tlayer\trole\tformat\tbytes\tpinned\tstep_idx\tcum_dkl\tbase_format\tdelta_vs_base_bytes\n";
        for (const auto & u : res.units) {
            const int64_t dv = (!u.base_format.empty() && u.base_bytes > 0)
                                   ? ((int64_t) u.bytes - (int64_t) u.base_bytes)
                                   : 0;
            o << u.unit_id << '\t'
              << u.layer_idx << '\t'
              << (u.role.empty() ? "-" : u.role) << '\t'
              << u.format << '\t'
              << u.bytes << '\t'
              << (u.pinned ? 1 : 0) << '\t'
              << u.step_idx << '\t'
              << u.cum_dkl << '\t'
              << (u.base_format.empty() ? "-" : u.base_format) << '\t'
              << dv << '\n';
        }
        if (!o) { if (err) *err = "write failed for '" + tmp.string() + "'"; return false; }
    }
    return atomic_replace_file(tmp, fs::path(path), err);
}

bool amp_dkl_write_plan_file(const std::string & path, const AmpDklResult & res, uint64_t * n_written, std::string * err, bool allow_exp_formats, const std::string & arch) {
    uint64_t cnt = 0;
    const fs::path tmp = make_unique_tmp_path(fs::path(path));
    {
        std::ofstream o(tmp, std::ios::binary | std::ios::trunc);
        if (!o) { if (err) *err = "cannot write '" + tmp.string() + "'"; return false; }
        o << "# generated by amp_dkl_alloc mode=" << amp_dkl_mode_name(res.mode)
          << " ladder=" << res.ladder_name << " total_bytes=" << res.total_bytes << "\n";
        for (const auto & u : res.units) {
            if (u.unit_id.rfind("exp:", 0) == 0) continue; // per-expert slices belong in M5PLAN or dkl JSON
            const std::string tname = format_plan_file_type(u.format);
            ggml_type gt = GGML_TYPE_COUNT;
            if (tname.empty() || !amp_dkl_lookup_ggml_type(u.format, gt)) {
                if (err) *err = "unit '" + u.unit_id + "' uses symbolic/unrecognized format '" + u.format + "' incompatible with llama-amp-quantize --plan-file";
                std::error_code ec; fs::remove(tmp, ec);
                return false;
            }
            const bool source_passthrough = (u.format == u.start_format) &&
                                            (gt == GGML_TYPE_BF16 || gt == GGML_TYPE_F16 || gt == GGML_TYPE_F32);
            const bool supported_dt = source_passthrough || ai4_v3_is_v3_type(gt) ||
                                      gt == GGML_TYPE_Q8_0 || gt == GGML_TYPE_Q6_K;
            if (!supported_dt) {
                if (err) *err = "unit '" + u.unit_id + "' target format '" + tname + "' is not accepted by llama-amp-quantize --plan-file (supported: v3 AI+, q8_0, q6_k, or unchanged source bf16/f16/f32)";
                std::error_code ec; fs::remove(tmp, ec);
                return false;
            }
            if (!source_passthrough) {
                std::string pol_err;
                if (!amp_fmt_is_allowed(gt, arch, 0, allow_exp_formats, &pol_err)) {
                    if (err) *err = "unit '" + u.unit_id + "': " + pol_err;
                    std::error_code ec; fs::remove(tmp, ec);
                    return false;
                }
            }
            o << u.unit_id << ' ' << tname << '\n';
            ++cnt;
        }
        if (!o) { if (err) *err = "write failed for '" + tmp.string() + "'"; return false; }
    }
    if (n_written) *n_written = cnt;
    return atomic_replace_file(tmp, fs::path(path), err);
}

bool amp_dkl_write_m5plan(const std::string & path, const AmpDklResult & res, const AmpDklOptions & opts, std::string * err) {
    std::map<int32_t, std::map<int32_t, std::string>> by_layer;
    std::set<std::string> tiers_used;
    std::map<std::string, uint64_t> tier_bytes;
    int32_t max_exp = -1;

    for (const auto & u : res.units) {
        if (u.unit_id.rfind("exp:", 0) != 0) continue;
        if (u.matrix_kind == "up" || u.matrix_kind == "down") {
            if (err) *err = "M5PLAN 2 requires paired expert units ('exp:<layer>:<expert>'), not per-matrix slice '" + u.unit_id + "'; use --out-json/--out-tsv instead";
            return false;
        }
        if (u.layer_idx < 0 || u.expert_idx < 0) {
            if (err) *err = "invalid expert metadata on unit '" + u.unit_id + "'";
            return false;
        }
        const std::string tier = fmt_to_m5_tier(u.format);
        if (tier.empty()) {
            if (err) *err = "format '" + u.format + "' on unit '" + u.unit_id + "' has no M5 tier mapping";
            return false;
        }
        tiers_used.insert(tier);
        tier_bytes[tier] = u.bytes;
        by_layer[u.layer_idx][u.expert_idx] = tier;
        max_exp = std::max(max_exp, u.expert_idx);
    }

    if (by_layer.empty()) {
        if (err) *err = "allocation contains no paired expert units ('exp:<layer>:<expert>') to emit as M5PLAN";
        return false;
    }
    if (tiers_used.size() > 2) {
        std::string list;
        for (const auto & t : tiers_used) { if (!list.empty()) list += ", "; list += t; }
        if (err) *err = "M5PLAN 2 supports at most 2 expert tiers, but allocation uses " + std::to_string(tiers_used.size()) +
                        " (" + list + "); use --out-json/--out-tsv for 3-way allocations";
        return false;
    }
    if (tiers_used.size() < 2) {
        if (err) *err = "M5PLAN 2 requires 2 distinct expert tiers (hot and cold); all experts landed in '" + *tiers_used.begin() + "'";
        return false;
    }

    std::vector<std::string> tv(tiers_used.begin(), tiers_used.end());
    std::string hot_tier = tv[0], cold_tier = tv[1];
    if (tier_bytes[cold_tier] > tier_bytes[hot_tier]) std::swap(hot_tier, cold_tier);

    AmpM5Tier th, tc;
    if (!amp_m5_find_tier(hot_tier, th, err) || !amp_m5_find_tier(cold_tier, tc, err)) return false;
    const int64_t n_exp = (opts.m5_n_expert > 0) ? opts.m5_n_expert : (int64_t) (max_exp + 1);
    AmpM5ExpertShape shape{ opts.m5_latent, opts.m5_ff, n_exp };
    const uint64_t b_hot  = amp_m5_tier_expert_bytes(th, shape);
    const uint64_t b_cold = amp_m5_tier_expert_bytes(tc, shape);
    if (b_hot == 0 || b_cold == 0 || b_hot <= b_cold) {
        if (err) *err = "invalid M5 tier byte sizes for hot='" + hot_tier + "' cold='" + cold_tier + "'";
        return false;
    }

    AmpM5Plan plan;
    plan.tier_hot  = hot_tier;
    plan.tier_cold = cold_tier;
    plan.ev_model  = opts.ev_model;
    plan.ev_cal    = opts.ev_cal;
    plan.ev_counts = opts.ev_counts;
    plan.ev_err    = opts.ev_err;
    plan.ev_policy = opts.ev_policy.empty() ? ("dkl_alloc mode=" + std::string(amp_dkl_mode_name(res.mode))) : opts.ev_policy;
    plan.version   = (!opts.ev_model.empty() && !opts.ev_cal.empty()) ? 2 : 1;

    uint64_t expert_bytes = 0;
    for (const auto & lkv : by_layer) {
        if ((int64_t) lkv.second.size() != n_exp) {
            if (err) *err = "layer " + std::to_string(lkv.first) + " has " + std::to_string(lkv.second.size()) +
                            " experts in allocation, expected " + std::to_string((long long) n_exp);
            return false;
        }
        AmpM5LayerPlan lp;
        lp.layer_idx = lkv.first;
        lp.n_expert  = n_exp;
        lp.is_hot.assign((size_t) n_exp, 0);
        for (int64_t e = 0; e < n_exp; ++e) {
            auto it = lkv.second.find((int32_t) e);
            if (it == lkv.second.end()) {
                if (err) *err = "missing expert " + std::to_string((long long) e) + " in layer " + std::to_string(lkv.first);
                return false;
            }
            lp.is_hot[(size_t) e] = (it->second == hot_tier) ? 1 : 0;
        }
        if (!amp_m5_build_perm(lp.is_hot, lp.perm, &lp.n_hot, &lp.n_cold, err)) return false;
        plan.n_hot_total  += lp.n_hot;
        plan.n_cold_total += lp.n_cold;
        expert_bytes += (uint64_t) lp.n_hot * b_hot + (uint64_t) lp.n_cold * b_cold;
        plan.layers.push_back(std::move(lp));
    }
    plan.bytes  = expert_bytes;
    plan.budget = expert_bytes;
    plan.loss   = res.total_delta_kl;
    if (!amp_m5_plan_verify_bytes(plan, b_hot, b_cold, err)) return false;
    return amp_m5_write_plan(path, plan, opts.m5_latent, opts.m5_ff, err);
}

bool amp_dkl_pack_moe_buckets(
        const AmpDklResult & res,
        int max_buckets,
        std::vector<AmpDklLayerBucketPlan> & out_layers,
        std::string * err,
        const AmpDklPackOptions * pack_opts) {
    out_layers.clear();
    auto fail = [&](const std::string & msg) {
        if (err) *err = msg;
        return false;
    };
    if (max_buckets < 2 || max_buckets > LLAMA_MOE_MAX_BUCKETS) {
        return fail("max_buckets must be in [2, " + std::to_string(LLAMA_MOE_MAX_BUCKETS) + "]");
    }
    const bool     enforce_budget = pack_opts ? pack_opts->enforce_budget : true;
    const bool     allow_custom   = pack_opts ? pack_opts->allow_custom   : false;
    const uint64_t budget_cap     = (pack_opts && pack_opts->target_bytes_cap > 0)
                                        ? pack_opts->target_bytes_cap
                                        : res.target_bytes;
    uint64_t running_total_bytes  = res.total_bytes;

    struct ExpFmt {
        std::string fmt_gate;
        std::string fmt_up;
        std::string fmt_down;
        uint64_t    bytes    = 0;
        bool        has_gate = false;
        bool        has_up   = false;
        bool        has_down = false;
        bool        pinned   = false;
    };
    std::map<int32_t, std::map<int32_t, ExpFmt>> by_layer;
    for (const auto & u : res.units) {
        if (u.unit_id.rfind("exp:", 0) != 0 && u.role != "expert") continue;
        if (u.layer_idx < 0 || u.expert_idx < 0) {
            return fail("pack_moe_buckets: invalid (layer, expert) on unit '" + u.unit_id + "'");
        }
        auto & ef = by_layer[u.layer_idx][u.expert_idx];
        const std::string nf = amp_dkl_norm_format(u.format);
        ef.bytes += u.bytes;
        if (u.pinned) ef.pinned = true;
        if (u.matrix_kind == "gate") {
            ef.fmt_gate = nf; ef.has_gate = true;
        } else if (u.matrix_kind == "up") {
            ef.fmt_up = nf; ef.has_up = true;
        } else if (u.matrix_kind == "gate_up") {
            ef.fmt_gate = nf; ef.fmt_up = nf; ef.has_gate = true; ef.has_up = true;
        } else if (u.matrix_kind == "down") {
            ef.fmt_down = nf; ef.has_down = true;
        } else {
            ef.fmt_gate = nf; ef.fmt_up = nf; ef.fmt_down = nf;
            ef.has_gate = ef.has_up = ef.has_down = true;
        }
    }
    if (by_layer.empty()) {
        return fail("pack_moe_buckets: no expert units found in allocation result");
    }

    for (const auto & lkv : by_layer) {
        const int32_t l_idx = lkv.first;
        const auto & emap   = lkv.second;
        const int64_t n_exp = (int64_t) emap.size();
        if (n_exp <= 0 || n_exp > (int64_t) LLAMA_MOE_BUCKET_N_SLOT_MASK) {
            return fail("pack_moe_buckets: layer " + std::to_string(l_idx) + " expert count out of 13-bit slot range");
        }
        struct GroupAccum {
            std::vector<int32_t> ids;
            uint64_t             bytes_per_exp = 0;
            bool                 has_pinned    = false;
        };
        std::map<std::pair<std::string, std::string>, GroupAccum> groups_map;
        uint64_t layer_bytes_before = 0;
        for (int64_t e = 0; e < n_exp; ++e) {
            auto it = emap.find((int32_t) e);
            if (it == emap.end()) {
                return fail("pack_moe_buckets: layer " + std::to_string(l_idx) + " missing expert " + std::to_string((long long) e));
            }
            const auto & ef = it->second;
            if (!ef.has_down || (!ef.has_up && !ef.has_gate)) {
                return fail("pack_moe_buckets: layer " + std::to_string(l_idx) + " expert " + std::to_string((long long) e) + " missing up/gate or down format");
            }
            const std::string f_gu = ef.has_up ? ef.fmt_up : ef.fmt_gate;
            if (ef.has_gate && ef.has_up && ef.fmt_gate != ef.fmt_up) {
                return fail("pack_moe_buckets: layer " + std::to_string(l_idx) + " expert " + std::to_string((long long) e) +
                            " violates gate==up (" + ef.fmt_gate + " != " + ef.fmt_up + ")");
            }
            auto & ga = groups_map[{ f_gu, ef.fmt_down }];
            if (ga.ids.empty()) {
                ga.bytes_per_exp = ef.bytes;
            } else if (ga.bytes_per_exp != ef.bytes) {
                return fail("pack_moe_buckets: layer " + std::to_string(l_idx) + " inconsistent expert byte size within (" +
                            f_gu + ", " + ef.fmt_down + ")");
            }
            if (ef.pinned) ga.has_pinned = true;
            ga.ids.push_back((int32_t) e);
            layer_bytes_before += ef.bytes;
        }

        struct WorkingGroup {
            std::string          f_gu;
            std::string          f_dn;
            ggml_type            t_gu          = GGML_TYPE_COUNT;
            ggml_type            t_dn          = GGML_TYPE_COUNT;
            double               b_gu          = 0.0;
            double               b_dn          = 0.0;
            uint64_t             bytes_per_exp = 0;
            bool                 has_pinned    = false;
            std::vector<int32_t> ids;
        };
        std::vector<WorkingGroup> wg;
        wg.reserve(groups_map.size());
        for (auto & gkv : groups_map) {
            double bgu = 0.0, bdn = 0.0;
            if (!amp_dkl_format_nominal_bpw(gkv.first.first, bgu) ||
                !amp_dkl_format_nominal_bpw(gkv.first.second, bdn)) {
                return fail("pack_moe_buckets: unknown nominal bpw for (" + gkv.first.first + ", " + gkv.first.second + ")");
            }
            ggml_type tgu = GGML_TYPE_COUNT, tdn = GGML_TYPE_COUNT;
            if ((!amp_dkl_lookup_ggml_type(gkv.first.first, tgu) ||
                 !amp_dkl_lookup_ggml_type(gkv.first.second, tdn)) && !allow_custom) {
                return fail("pack_moe_buckets: unknown ggml_type for (" + gkv.first.first + ", " + gkv.first.second + ")");
            }
            wg.push_back(WorkingGroup{
                gkv.first.first, gkv.first.second, tgu, tdn, bgu, bdn,
                gkv.second.bytes_per_exp, gkv.second.has_pinned, std::move(gkv.second.ids)
            });
        }

        AmpDklLayerBucketPlan lp;
        lp.layer_idx    = l_idx;
        lp.n_expert     = n_exp;
        lp.bytes_before = layer_bytes_before;

        // If distinct (gate_up, down) pairs exceed max_buckets, greedily merge an unpinned group into an existing
        // neighbor that fits the budget cap (preferring non-downgrading upgrades when slack allows, else minimizing
        // affected experts * bpw distance; never moves pinned experts or violates existing layer floor/down>=gate).
        while ((int) wg.size() > max_buckets) {
            bool   found     = false;
            size_t best_src  = 0;
            size_t best_dst  = 0;
            bool   best_up   = false;
            double best_cost = std::numeric_limits<double>::infinity();
            int64_t best_db  = 0;

            for (size_t i = 0; i < wg.size(); ++i) {
                if (wg[i].has_pinned) continue;
                for (size_t j = 0; j < wg.size(); ++j) {
                    if (i == j) continue;
                    const int64_t db = ((int64_t) wg[j].bytes_per_exp - (int64_t) wg[i].bytes_per_exp) * (int64_t) wg[i].ids.size();
                    if (enforce_budget && budget_cap > 0 && db > 0 &&
                        (running_total_bytes > budget_cap || (uint64_t) db > budget_cap - running_total_bytes)) {
                        continue;
                    }
                    const bool non_down = (wg[j].b_gu + 1e-6 >= wg[i].b_gu) && (wg[j].b_dn + 1e-6 >= wg[i].b_dn);
                    const double dist   = std::fabs(wg[j].b_gu - wg[i].b_gu) + std::fabs(wg[j].b_dn - wg[i].b_dn);
                    const double cost   = (double) wg[i].ids.size() * (dist + 1e-6);
                    if (!found || (non_down && !best_up) || (non_down == best_up && cost < best_cost)) {
                        found     = true;
                        best_src  = i;
                        best_dst  = j;
                        best_up   = non_down;
                        best_cost = cost;
                        best_db   = db;
                    }
                }
            }
            if (!found) {
                return fail("pack_moe_buckets: layer " + std::to_string(l_idx) +
                            " cannot merge to <= " + std::to_string(max_buckets) +
                            " buckets without exceeding budget cap or moving pinned experts");
            }
            running_total_bytes = (uint64_t) ((int64_t) running_total_bytes + best_db);
            lp.delta_bytes      += best_db;
            lp.n_merged_groups  += 1;
            lp.n_merged_experts += (uint64_t) wg[best_src].ids.size();
            wg[best_dst].ids.insert(wg[best_dst].ids.end(), wg[best_src].ids.begin(), wg[best_src].ids.end());
            wg.erase(wg.begin() + (ptrdiff_t) best_src);
        }

        std::sort(wg.begin(), wg.end(), [](const WorkingGroup & a, const WorkingGroup & b) {
            const double sa = a.b_gu + a.b_dn, sb = b.b_gu + b.b_dn;
            if (std::fabs(sa - sb) > 1e-9) return sa > sb;
            if (std::fabs(a.b_dn - b.b_dn) > 1e-9) return a.b_dn > b.b_dn;
            if (a.f_gu != b.f_gu) return a.f_gu > b.f_gu;
            return a.f_dn > b.f_dn;
        });

        lp.n_buckets   = (int) wg.size();
        lp.bytes_after = (uint64_t) ((int64_t) lp.bytes_before + lp.delta_bytes);
        std::vector<int64_t> counts((size_t) lp.n_buckets, 0);
        if (lp.n_buckets >= 2) {
            lp.perm.assign((size_t) n_exp, 0u);
        }
        for (int b = 0; b < lp.n_buckets; ++b) {
            std::sort(wg[(size_t) b].ids.begin(), wg[(size_t) b].ids.end());
            AmpDklBucketGroup bg;
            bg.format_gate_up = wg[(size_t) b].f_gu;
            bg.format_down    = wg[(size_t) b].f_dn;
            bg.type_gate_up   = wg[(size_t) b].t_gu;
            bg.type_down      = wg[(size_t) b].t_dn;
            bg.expert_ids = std::move(wg[(size_t) b].ids);
            counts[(size_t) b] = (int64_t) bg.expert_ids.size();
            if (lp.n_buckets >= 2) {
                for (size_t slot = 0; slot < bg.expert_ids.size(); ++slot) {
                    lp.perm[(size_t) bg.expert_ids[slot]] = llama_moe_bucket_encode_perm_n(b, (uint16_t) slot);
                }
            }
            lp.buckets.push_back(std::move(bg));
        }
        if (lp.n_buckets >= 2) {
            std::string perr;
            if (!llama_moe_bucket_validate_perm_n(lp.perm.data(), n_exp, counts.data(), lp.n_buckets, /*legacy_b2=*/false, &perr)) {
                return fail("pack_moe_buckets: layer " + std::to_string(l_idx) + " perm validation failed: " + perr);
            }
        }
        out_layers.push_back(std::move(lp));
    }
    return true;
}

bool amp_dkl_apply_moe_buckets(
        AmpDklResult & res,
        const std::vector<AmpDklLayerBucketPlan> & layers,
        std::string * err) {
    auto fail = [&](const std::string & msg) {
        if (err) *err = msg;
        return false;
    };
    std::map<std::tuple<int32_t, std::string, std::string>, uint64_t> bytes_by_lfm;
    for (const auto & u : res.units) {
        if (u.unit_id.rfind("exp:", 0) != 0 && u.role != "expert") continue;
        if (u.layer_idx < 0) continue;
        bytes_by_lfm[{ u.layer_idx, amp_dkl_norm_format(u.format), u.matrix_kind }] = u.bytes;
    }

    std::map<std::pair<int32_t, int32_t>, std::pair<std::string, std::string>> target_fmts;
    for (const auto & lp : layers) {
        for (const auto & bg : lp.buckets) {
            for (int32_t e : bg.expert_ids) {
                target_fmts[{ lp.layer_idx, e }] = { bg.format_gate_up, bg.format_down };
            }
        }
    }

    for (auto & u : res.units) {
        if (u.unit_id.rfind("exp:", 0) != 0 && u.role != "expert") continue;
        auto it = target_fmts.find({ u.layer_idx, u.expert_idx });
        if (it == target_fmts.end()) continue;
        const std::string & new_fmt = (u.matrix_kind == "down") ? it->second.second : it->second.first;
        if (new_fmt == amp_dkl_norm_format(u.format)) continue;
        auto bit = bytes_by_lfm.find({ u.layer_idx, new_fmt, u.matrix_kind });
        if (bit == bytes_by_lfm.end()) {
            return fail("apply_moe_buckets: missing byte size for layer " + std::to_string(u.layer_idx) +
                        " format '" + new_fmt + "' matrix '" + u.matrix_kind + "'");
        }
        u.format = new_fmt;
        u.bytes  = bit->second;
    }

    // Recompute exact totals and per-format histograms from updated units.
    uint64_t new_total = 0;
    res.per_format_counts.clear();
    res.per_format_bytes.clear();
    if (res.baseline_diff.has_baseline) {
        res.baseline_diff.n_upgraded = 0;
        res.baseline_diff.n_downgraded = 0;
        res.baseline_diff.n_unchanged = 0;
        res.baseline_diff.delta_bytes_vs_base = 0;
    }
    for (const auto & u : res.units) {
        new_total += u.bytes;
        res.per_format_counts[u.format] += 1;
        res.per_format_bytes[u.format]  += u.bytes;
        if (res.baseline_diff.has_baseline && !u.base_format.empty()) {
            if (u.base_bytes > 0) {
                res.baseline_diff.delta_bytes_vs_base += (int64_t) u.bytes - (int64_t) u.base_bytes;
            }
            if (u.format == u.base_format) ++res.baseline_diff.n_unchanged;
            else if (u.base_bytes > 0 && u.bytes > u.base_bytes) ++res.baseline_diff.n_upgraded;
            else if (u.base_bytes > 0 && u.bytes < u.base_bytes) ++res.baseline_diff.n_downgraded;
            else ++res.baseline_diff.n_upgraded;
        }
    }
    res.total_bytes = new_total;
    res.met_target  = (res.target_bytes == 0) || (res.total_bytes <= res.target_bytes);
    res.slack_bytes = (res.target_bytes > res.total_bytes) ? (res.target_bytes - res.total_bytes) : 0;
    return true;
}

static double p5_positive_mean(const std::vector<double> & vals, double fallback) {
    double sum = 0.0;
    uint64_t n = 0;
    for (double v : vals) {
        if (std::isfinite(v) && v > 0.0) {
            sum += v;
            ++n;
        }
    }
    return (n > 0) ? (sum / (double) n) : fallback;
}

AmpDklExpertRoleCost amp_dkl_compute_expert_role_costs(const AmpDklExpertRoleInput & in) {
    AmpDklExpertRoleCost out;
    const size_t E = in.hits.size();
    if (E == 0) {
        out.error_msg = "hits must be non-empty";
        return out;
    }
    if (!in.tr_a.empty() && in.tr_a.size() != E) {
        out.error_msg = "tr_a size must match hits size (or be empty)";
        return out;
    }
    if (in.tr_h.size() != E) {
        out.error_msg = "tr_h size must match hits size";
        return out;
    }
    if (!in.frob_norm_sq.empty() && in.frob_norm_sq.size() != E) {
        out.error_msg = "frob_norm_sq size must match hits size (or be empty)";
        return out;
    }
    if (!in.tr_flip.empty() && in.tr_flip.size() != E) {
        out.error_msg = "tr_flip size must match hits size (or be empty)";
        return out;
    }
    if (!std::isfinite(in.lambda_90) || in.lambda_90 < 0.0) {
        out.error_msg = "lambda_90 must be finite and >= 0";
        return out;
    }

    double eff_rt = in.raw_trace;
    if (!std::isfinite(eff_rt) || !(eff_rt > 0.0)) {
        if (!std::isfinite(in.fallback_rt) || !(in.fallback_rt > 0.0)) {
            out.error_msg = "layer " + std::to_string(in.layer_idx) + " " + in.role +
                            " lacks positive raw_trace and fallback_rt (refusing silent 1.0 fallback)";
            return out;
        }
        eff_rt = in.fallback_rt;
        if (in.role == "up") {
            out.used_up_rt_fallback = true;
            out.warning = "WARNING: layer " + std::to_string(in.layer_idx) +
                          " up lacks positive raw_trace; defaulting to 1.0 up/down ratio";
        } else {
            out.warning = "WARNING: layer " + std::to_string(in.layer_idx) +
                          " " + in.role + " lacks positive raw_trace; defaulting to paired role raw_trace";
        }
    }
    out.effective_raw_trace = eff_rt;

    double h_sum = 0.0;
    for (size_t e = 0; e < E; ++e) {
        if (!std::isfinite(in.hits[e]) || in.hits[e] < 0.0) {
            out.error_msg = "invalid hit count at expert " + std::to_string(e);
            return out;
        }
        h_sum += in.hits[e];
    }
    const double mean_h = h_sum / (double) E;
    std::vector<double> h_eff(E, 1.0);
    if (mean_h > 0.0) {
        const double h_floor = 0.01 * mean_h; // 1% of layer mean hits (never 0)
        for (size_t e = 0; e < E; ++e) {
            if (in.hits[e] < h_floor) {
                h_eff[e] = h_floor;
                ++out.n_zero_hit_floored;
            } else {
                h_eff[e] = in.hits[e];
            }
        }
    } else {
        out.n_zero_hit_floored = (uint64_t) E;
    }

    const double mean_tr_h = p5_positive_mean(in.tr_h, 1.0);
    const double mean_tr_a = in.tr_a.empty() ? 1.0 : p5_positive_mean(in.tr_a, 1.0);

    std::vector<double> raw_s(E, 0.0);
    double raw_s_sum = 0.0;
    for (size_t e = 0; e < E; ++e) {
        double th = in.tr_h[e];
        if (!std::isfinite(th) || !(th > 0.0)) {
            th = mean_tr_h;
            ++out.n_tr_h_imputed;
        }
        double ta = 1.0;
        if (!in.tr_a.empty()) {
            ta = in.tr_a[e];
            if (!std::isfinite(ta) || !(ta > 0.0)) {
                ta = mean_tr_a;
                ++out.n_tr_a_imputed;
            }
        }
        raw_s[e] = h_eff[e] * ta * th;
        raw_s_sum += raw_s[e];
    }
    const double mean_s = raw_s_sum / (double) E;
    if (!std::isfinite(mean_s) || !(mean_s > 0.0)) {
        out.error_msg = "degenerate mean_s in expert role cost computation";
        return out;
    }

    // Optional linear flip-risk term: dKL + lambda_90 * dFlip_p90 with Mode-A/Mode-B Spearman < 0.6 safety zeroing.
    double eff_lam = 0.0;
    const bool want_flip = (in.lambda_90 > 0.0 && std::isfinite(in.raw_flip_trace) && in.raw_flip_trace > 0.0);
    if (want_flip) {
        if (in.has_mode_a_flip_spearman && (!std::isfinite(in.mode_a_flip_spearman) || in.mode_a_flip_spearman < 0.6)) {
            out.flip_zeroed_by_rho = true;
            eff_lam = 0.0;
            const std::string wmsg = "WARNING: layer " + std::to_string(in.layer_idx) +
                                     " Mode-A/Mode-B flip Spearman rho=" + std::to_string(in.mode_a_flip_spearman) +
                                     " < 0.6; zeroing lambda_90 on this layer";
            out.warning = out.warning.empty() ? wmsg : (out.warning + "; " + wmsg);
        } else {
            eff_lam = in.lambda_90;
        }
    }
    out.effective_lambda_90 = eff_lam;

    if (eff_lam > 0.0) {
        const double mean_tr_flip = in.tr_flip.empty() ? 1.0 : p5_positive_mean(in.tr_flip, 1.0);
        std::vector<double> raw_sf(E, 0.0);
        double raw_sf_sum = 0.0;
        for (size_t e = 0; e < E; ++e) {
            double tf = 1.0;
            if (!in.tr_flip.empty()) {
                tf = in.tr_flip[e];
                if (!std::isfinite(tf) || !(tf > 0.0)) {
                    tf = mean_tr_flip;
                    ++out.n_tr_flip_imputed;
                }
            }
            // tr_flip already includes per-token ||x_t||^2 (product taken per token), so do not double-count tr_h[e].
            raw_sf[e] = h_eff[e] * tf;
            raw_sf_sum += raw_sf[e];
        }
        const double mean_sf = raw_sf_sum / (double) E;
        if (std::isfinite(mean_sf) && mean_sf > 0.0) {
            out.s_flip.resize(E);
            for (size_t e = 0; e < E; ++e) out.s_flip[e] = raw_sf[e] / mean_sf;
        } else {
            eff_lam = 0.0;
            out.effective_lambda_90 = 0.0;
        }
    }

    out.s.resize(E);
    out.weights.resize(E);
    for (size_t e = 0; e < E; ++e) {
        double wn2 = 1.0;
        if (!in.frob_norm_sq.empty()) {
            wn2 = in.frob_norm_sq[e];
            if (!std::isfinite(wn2) || wn2 < 0.0) {
                out.error_msg = "invalid frob_norm_sq at expert " + std::to_string(e);
                return out;
            }
        }
        out.s[e] = raw_s[e] / mean_s;
        if (eff_lam > 0.0) {
            out.weights[e] = 0.5 * (eff_rt * out.s[e] + eff_lam * in.raw_flip_trace * out.s_flip[e]) * wn2;
        } else {
            out.weights[e] = 0.5 * eff_rt * out.s[e] * wn2;
        }
    }
    out.ok = true;
    return out;
}

AmpDklFlipGuardResult amp_dkl_gate_flip_lambda_by_mode_a(
        const std::vector<AmpDklEdge> & mode_a_qflip_edges,
        const std::vector<AmpDklEdge> & mode_b_flip_edges,
        double base_lambda_90,
        double rho_threshold,
        const std::map<std::string, double> & domain_weights,
        size_t min_pairs,
        int32_t band_size) {
    AmpDklFlipGuardResult res;
    res.rho_threshold = rho_threshold;
    if (!std::isfinite(base_lambda_90) || base_lambda_90 < 0.0) {
        res.error_msg = "base_lambda_90 must be finite and >= 0";
        return res;
    }
    if (!std::isfinite(rho_threshold) || rho_threshold < -1.0 || rho_threshold > 1.0) {
        res.error_msg = "rho_threshold must be finite and in [-1, 1]";
        return res;
    }
    const size_t eff_min_pairs = std::max<size_t>(2u, min_pairs);

    using EdgeKey = std::tuple<std::string, std::string, std::string>;
    std::map<EdgeKey, size_t> a_map;
    for (size_t i = 0; i < mode_a_qflip_edges.size(); ++i) {
        const auto & ea = mode_a_qflip_edges[i];
        const EdgeKey key(ea.unit_id, amp_dkl_norm_format(ea.format_cur), amp_dkl_norm_format(ea.format_next));
        a_map[key] = i;
    }

    struct LAcc {
        std::vector<double> xs;
        std::vector<double> ys;
    };
    std::map<int32_t, LAcc> by_layer;
    std::map<int32_t, LAcc> by_band;
    for (const auto & eb : mode_b_flip_edges) {
        if (eb.pinned) continue;
        const EdgeKey key(eb.unit_id, amp_dkl_norm_format(eb.format_cur), amp_dkl_norm_format(eb.format_next));
        int32_t layer = infer_edge_layer_idx(eb);
        auto it = a_map.find(key);
        if (it != a_map.end() && layer < 0) {
            layer = infer_edge_layer_idx(mode_a_qflip_edges[it->second]);
        }
        auto & acc = by_layer[layer];
        if (it == a_map.end()) continue;
        const auto & ea = mode_a_qflip_edges[it->second];
        if (ea.pinned) continue;
        double qf_a = 0.0, surr_b = 0.0;
        if (!combine_matched_edge_pair(ea, eb, domain_weights, qf_a, surr_b)) continue;
        if (std::isfinite(qf_a) && std::isfinite(surr_b)) {
            acc.xs.push_back(surr_b);
            acc.ys.push_back(qf_a);
            if (layer >= 0 && band_size > 1) {
                auto & bacc = by_band[layer / band_size];
                bacc.xs.push_back(surr_b);
                bacc.ys.push_back(qf_a);
            }
        }
    }

    for (const auto & kv : by_layer) {
        const int32_t layer = kv.first;
        const auto & acc = kv.second;
        bool used_band = false;
        const std::vector<double> * use_xs = &acc.xs;
        const std::vector<double> * use_ys = &acc.ys;
        std::vector<double> merged_xs, merged_ys;
        int32_t band_lo = layer, band_hi = layer;

        if (acc.xs.size() < eff_min_pairs && layer >= 0 && band_size > 1) {
            const int32_t b = layer / band_size;
            auto bit = by_band.find(b);
            if (bit != by_band.end() && bit->second.xs.size() >= eff_min_pairs) {
                use_xs = &bit->second.xs;
                use_ys = &bit->second.ys;
                used_band = true;
                band_lo = b * band_size;
                band_hi = b * band_size + band_size - 1;
            } else if (bit != by_band.end()) {
                // Handle trailing/leading partial band (e.g. n_layers % band_size == 1) by pooling with immediate neighbor band.
                const int32_t nb = (b > 0 && by_band.count(b - 1)) ? (b - 1) : ((by_band.count(b + 1)) ? (b + 1) : -1);
                if (nb >= 0) {
                    const auto & nacc = by_band.at(nb);
                    if (bit->second.xs.size() + nacc.xs.size() >= eff_min_pairs) {
                        merged_xs = bit->second.xs;
                        merged_ys = bit->second.ys;
                        merged_xs.insert(merged_xs.end(), nacc.xs.begin(), nacc.xs.end());
                        merged_ys.insert(merged_ys.end(), nacc.ys.begin(), nacc.ys.end());
                        use_xs = &merged_xs;
                        use_ys = &merged_ys;
                        used_band = true;
                        band_lo = std::min(b, nb) * band_size;
                        band_hi = std::max(b, nb) * band_size + band_size - 1;
                    }
                }
            }
        }

        double rho = std::numeric_limits<double>::quiet_NaN();
        const bool enough_pairs = (use_xs->size() >= eff_min_pairs);
        const bool valid = enough_pairs && compute_spearman_rho(*use_xs, *use_ys, rho) && std::isfinite(rho);
        res.layer_spearman[layer]    = valid ? rho : std::numeric_limits<double>::quiet_NaN();
        res.layer_band_pooled[layer] = used_band;
        if (valid && rho >= rho_threshold) {
            res.layer_lambda_eff[layer] = base_lambda_90;
        } else {
            res.layer_lambda_eff[layer] = 0.0;
            if (base_lambda_90 > 0.0) {
                ++res.n_layers_zeroed;
                std::ostringstream ws;
                ws << std::setprecision(4) << "flip_guard: layer " << layer << " ";
                if (used_band) ws << "(band L" << band_lo << "..L" << band_hi << ") ";
                if (!enough_pairs) {
                    ws << "insufficient Mode-A Q_flip pairs (n=" << use_xs->size() << " < min " << eff_min_pairs << ")";
                } else if (!valid) {
                    ws << "degenerate Mode-A Q_flip rank (n=" << use_xs->size() << ")";
                } else {
                    ws << "Spearman rho=" << rho << " < " << rho_threshold << " (n=" << use_xs->size() << ")";
                }
                ws << "; zeroing lambda_90";
                res.warnings.push_back(ws.str());
            }
        }
    }
    res.ok = true;
    return res;
}

AmpDklLayerBandGuard amp_dkl_check_layer_band_guard(
        const AmpDklResult & res,
        const std::unordered_map<std::string, double> & bpw_by_format,
        int32_t band_a_lo,
        int32_t band_a_hi,
        int32_t band_b_lo,
        int32_t band_b_hi,
        const std::string & override_reason) {
    AmpDklLayerBandGuard g;
    double sum_a = 0.0, sum_b = 0.0;
    uint64_t n_a = 0, n_b = 0;
    for (const auto & u : res.units) {
        auto it = bpw_by_format.find(u.format);
        if (it == bpw_by_format.end()) {
            g.message = "missing bpw_by_format entry for format '" + u.format + "'";
            return g;
        }
        if (u.layer_idx >= band_a_lo && u.layer_idx <= band_a_hi) {
            sum_a += it->second;
            ++n_a;
        }
        if (u.layer_idx >= band_b_lo && u.layer_idx <= band_b_hi) {
            sum_b += it->second;
            ++n_b;
        }
    }
    if (n_a == 0 || n_b == 0) {
        g.message = "layer band guard has empty band (n_a=" + std::to_string(n_a) +
                    ", n_b=" + std::to_string(n_b) + ")";
        return g;
    }
    g.ok              = true;
    g.band_a_mean_bpw = sum_a / (double) n_a;
    g.band_b_mean_bpw = sum_b / (double) n_b;
    g.diff_bpw        = g.band_a_mean_bpw - g.band_b_mean_bpw;
    g.inverted        = (g.band_a_mean_bpw < g.band_b_mean_bpw);
    g.passed          = (!g.inverted) || !override_reason.empty();
    if (!g.passed) {
        g.message = "layer inversion detected: band [" + std::to_string(band_a_lo) + "," +
                    std::to_string(band_a_hi) + "] mean bpw=" + std::to_string(g.band_a_mean_bpw) +
                    " < band [" + std::to_string(band_b_lo) + "," + std::to_string(band_b_hi) +
                    "] mean bpw=" + std::to_string(g.band_b_mean_bpw);
    } else if (g.inverted) {
        g.message = "OVERRIDDEN: " + override_reason;
    } else {
        g.message = "PASS";
    }
    return g;
}

} // namespace amp
