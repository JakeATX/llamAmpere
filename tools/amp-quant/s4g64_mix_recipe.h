#pragma once

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <map>
#include <regex>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#ifndef S4Q_MIX_NO_GGML
#include "ggml.h"
#endif

namespace s4q_mix {

enum class MixFmt {
    S4G64,
    AI65NL,
    AI8H,
    AIT2_U2_512,
    AIT3_U2_512,
    AIT4_U2_512,
    AIF25_V3,
    AIF25_V3_128,
    AIF35_V3,
    AIF35_V3_128,
    NVFP4,
    Q8_0,
    Q6_K,
    Q4_0,
    Q4U_G256,
    F16,
    BF16,
    F32,
    KEEP,
    INVALID,
};

inline std::string to_lower_copy(std::string s) {
    for (char & c : s) {
        c = (char) std::tolower((unsigned char) c);
    }
    return s;
}

inline std::string trim_copy(const std::string & s) {
    size_t a = 0;
    while (a < s.size() && std::isspace((unsigned char) s[a])) ++a;
    size_t b = s.size();
    while (b > a && std::isspace((unsigned char) s[b - 1])) --b;
    return s.substr(a, b - a);
}

inline MixFmt parse_fmt_name(const std::string & raw) {
    const std::string s = to_lower_copy(trim_copy(raw));
    if (s == "s4g64")                              return MixFmt::S4G64;
    if (s == "ai65nl" || s == "ai6.5nl")           return MixFmt::AI65NL;
    if (s == "ai8h")                               return MixFmt::AI8H;
    if (s == "ait2_u2_512" || s == "ait2u2_512")   return MixFmt::AIT2_U2_512;
    if (s == "ait3_u2_512" || s == "ait3u2_512")   return MixFmt::AIT3_U2_512;
    if (s == "ait4_u2_512" || s == "ait4u2_512")   return MixFmt::AIT4_U2_512;
    if (s == "aif25_v3" || s == "aif25v3")         return MixFmt::AIF25_V3;
    if (s == "aif25_v3_128" || s == "aif25v3_128") return MixFmt::AIF25_V3_128;
    if (s == "aif35_v3" || s == "aif35v3")         return MixFmt::AIF35_V3;
    if (s == "aif35_v3_128" || s == "aif35v3_128") return MixFmt::AIF35_V3_128;
    if (s == "nvfp4")                              return MixFmt::NVFP4;
    if (s == "q8_0")                               return MixFmt::Q8_0;
    if (s == "q6_k")                               return MixFmt::Q6_K;
    if (s == "q4_0")                               return MixFmt::Q4_0;
    if (s == "q4u_g256" || s == "q4_k_u256")       return MixFmt::Q4U_G256;
    if (s == "f16")                                return MixFmt::F16;
    if (s == "bf16")                               return MixFmt::BF16;
    if (s == "f32")                                return MixFmt::F32;
    if (s == "keep")                               return MixFmt::KEEP;
    return MixFmt::INVALID;
}

inline const char * fmt_name(MixFmt f) {
    switch (f) {
        case MixFmt::S4G64:        return "s4g64";
        case MixFmt::AI65NL:       return "ai65nl";
        case MixFmt::AI8H:         return "ai8h";
        case MixFmt::AIT2_U2_512:  return "ait2_u2_512";
        case MixFmt::AIT3_U2_512:  return "ait3_u2_512";
        case MixFmt::AIT4_U2_512:  return "ait4_u2_512";
        case MixFmt::AIF25_V3:     return "aif25_v3";
        case MixFmt::AIF25_V3_128: return "aif25_v3_128";
        case MixFmt::AIF35_V3:     return "aif35_v3";
        case MixFmt::AIF35_V3_128: return "aif35_v3_128";
        case MixFmt::NVFP4:        return "nvfp4";
        case MixFmt::Q8_0:         return "q8_0";
        case MixFmt::Q6_K:         return "q6_k";
        case MixFmt::Q4_0:         return "q4_0";
        case MixFmt::Q4U_G256:     return "q4u_g256";
        case MixFmt::F16:          return "f16";
        case MixFmt::BF16:         return "bf16";
        case MixFmt::F32:          return "f32";
        case MixFmt::KEEP:         return "keep";
        default:                   return "invalid";
    }
}

#ifndef S4Q_MIX_NO_GGML
inline ggml_type fmt_to_ggml_type(MixFmt f, ggml_type src_type) {
    switch (f) {
        case MixFmt::S4G64:        return GGML_TYPE_S4G64;
        case MixFmt::AI65NL:       return GGML_TYPE_AI65NL;
        case MixFmt::AI8H:         return GGML_TYPE_AI8H;
        case MixFmt::AIT2_U2_512:  return GGML_TYPE_AIT2_U2_512;
        case MixFmt::AIT3_U2_512:  return GGML_TYPE_AIT3_U2_512;
        case MixFmt::AIT4_U2_512:  return GGML_TYPE_AIT4_U2_512;
        case MixFmt::AIF25_V3:     return GGML_TYPE_AIF25_V3;
        case MixFmt::AIF25_V3_128: return GGML_TYPE_AIF25_V3_128;
        case MixFmt::AIF35_V3:     return GGML_TYPE_AIF35_V3;
        case MixFmt::AIF35_V3_128: return GGML_TYPE_AIF35_V3_128;
        case MixFmt::NVFP4:        return GGML_TYPE_NVFP4;
        case MixFmt::Q8_0:         return GGML_TYPE_Q8_0;
        case MixFmt::Q6_K:         return GGML_TYPE_Q6_K;
        case MixFmt::Q4_0:         return GGML_TYPE_Q4_0;
        case MixFmt::Q4U_G256:     return GGML_TYPE_Q4_K;
        case MixFmt::F16:          return GGML_TYPE_F16;
        case MixFmt::BF16:         return GGML_TYPE_BF16;
        case MixFmt::F32:          return GGML_TYPE_F32;
        case MixFmt::KEEP:         return src_type;
        default:                   return GGML_TYPE_COUNT;
    }
}

inline MixFmt ggml_type_to_fmt(ggml_type t) {
    switch (t) {
        case GGML_TYPE_S4G64:        return MixFmt::S4G64;
        case GGML_TYPE_AI65NL:       return MixFmt::AI65NL;
        case GGML_TYPE_AI8H:         return MixFmt::AI8H;
        case GGML_TYPE_AIT2_U2_512:  return MixFmt::AIT2_U2_512;
        case GGML_TYPE_AIT3_U2_512:  return MixFmt::AIT3_U2_512;
        case GGML_TYPE_AIT4_U2_512:  return MixFmt::AIT4_U2_512;
        case GGML_TYPE_AIF25_V3:     return MixFmt::AIF25_V3;
        case GGML_TYPE_AIF25_V3_128: return MixFmt::AIF25_V3_128;
        case GGML_TYPE_AIF35_V3:     return MixFmt::AIF35_V3;
        case GGML_TYPE_AIF35_V3_128: return MixFmt::AIF35_V3_128;
        case GGML_TYPE_NVFP4:        return MixFmt::NVFP4;
        case GGML_TYPE_Q8_0:         return MixFmt::Q8_0;
        case GGML_TYPE_Q6_K:         return MixFmt::Q6_K;
        case GGML_TYPE_Q4_0:         return MixFmt::Q4_0;
        case GGML_TYPE_Q4_K:         return MixFmt::Q4U_G256;
        case GGML_TYPE_F16:          return MixFmt::F16;
        case GGML_TYPE_BF16:         return MixFmt::BF16;
        case GGML_TYPE_F32:          return MixFmt::F32;
        default:                     return MixFmt::INVALID;
    }
}
#endif

// Exact tensor byte size matching ggml unit layouts (excluding outer GGUF 32-byte alignment padding).
inline size_t exact_tensor_nbytes(MixFmt fmt, int64_t K, int64_t M, int64_t E) {
    if (K <= 0 || M <= 0 || E <= 0) return 0;
    switch (fmt) {
        case MixFmt::S4G64:
            if ((K % 64) != 0 || (M % 16) != 0) return 0;
            return (size_t) E * (size_t) (M / 16) * (size_t) (K / 64) * 544u;
        case MixFmt::AI65NL:
            if ((K % 128) != 0 || (M % 16) != 0) return 0;
            return (size_t) E * (size_t) (M / 16) * (size_t) (K / 128) * 1696u;
        case MixFmt::AI8H:
            if ((K % 128) != 0 || (M % 16) != 0) return 0;
            return (size_t) E * (size_t) (M / 16) * (size_t) (K / 128) * 2112u;
        case MixFmt::AIT2_U2_512:
            if ((K % 512) != 0 || (M % 16) != 0) return 0;
            return (size_t) E * (size_t) (M / 16) * (size_t) (K / 512) * 2080u;
        case MixFmt::AIT3_U2_512:
            if ((K % 512) != 0 || (M % 16) != 0) return 0;
            return (size_t) E * (size_t) (M / 16) * (size_t) (K / 512) * 3104u;
        case MixFmt::AIT4_U2_512:
            if ((K % 512) != 0 || (M % 16) != 0) return 0;
            return (size_t) E * (size_t) (M / 16) * (size_t) (K / 512) * 4128u;
        case MixFmt::AIF25_V3:
            if ((K % 256) != 0 || (M % 16) != 0) return 0;
            return (size_t) E * (size_t) (M / 16) * (size_t) (K / 256) * 1312u;
        case MixFmt::AIF25_V3_128:
            if ((K % 128) != 0 || (M % 16) != 0) return 0;
            return (size_t) E * (size_t) (M / 16) * (size_t) (K / 128) * 672u;
        case MixFmt::AIF35_V3:
            if ((K % 256) != 0 || (M % 16) != 0) return 0;
            return (size_t) E * (size_t) (M / 16) * (size_t) (K / 256) * 1824u;
        case MixFmt::AIF35_V3_128:
            if ((K % 128) != 0 || (M % 16) != 0) return 0;
            return (size_t) E * (size_t) (M / 16) * (size_t) (K / 128) * 928u;
        case MixFmt::NVFP4:
            if ((K % 64) != 0 || (M % 16) != 0) return 0;
            return (size_t) E * (size_t) M * (size_t) (K / 64) * 36u;
        case MixFmt::Q8_0:
            if ((K % 32) != 0) return 0;
            return (size_t) E * (size_t) M * (size_t) (K / 32) * 34u;
        case MixFmt::Q6_K:
            if ((K % 256) != 0) return 0;
            return (size_t) E * (size_t) M * (size_t) (K / 256) * 210u;
        case MixFmt::Q4_0:
            if ((K % 32) != 0) return 0;
            return (size_t) E * (size_t) M * (size_t) (K / 32) * 18u;
        case MixFmt::Q4U_G256:
            if ((K % 256) != 0 || (M % 16) != 0) return 0;
            return (size_t) E * (size_t) M * (size_t) (K / 256) * 144u;
        case MixFmt::F16:
        case MixFmt::BF16:
            return (size_t) E * (size_t) M * (size_t) K * 2u;
        case MixFmt::F32:
            return (size_t) E * (size_t) M * (size_t) K * 4u;
        default:
            return 0;
    }
}

inline bool validate_shape(MixFmt fmt, int64_t K, int64_t M, int64_t E, std::string * err_out = nullptr) {
    if (K <= 0 || M <= 0 || E <= 0) {
        if (err_out) *err_out = "non-positive tensor dimension";
        return false;
    }
    if (fmt == MixFmt::KEEP) return true;
    if (exact_tensor_nbytes(fmt, K, M, E) != 0) return true;
    if (err_out) {
        std::ostringstream oss;
        oss << "format '" << fmt_name(fmt) << "' incompatible with shape [" << K << ", " << M << ", " << E << "]";
        switch (fmt) {
            case MixFmt::S4G64:
            case MixFmt::NVFP4:  oss << " (requires K % 64 == 0 and M % 16 == 0)"; break;
            case MixFmt::AI65NL:
            case MixFmt::AI8H:
            case MixFmt::AIF25_V3_128:
            case MixFmt::AIF35_V3_128: oss << " (requires K % 128 == 0 and M % 16 == 0)"; break;
            case MixFmt::AIF25_V3:
            case MixFmt::AIF35_V3:     oss << " (requires K % 256 == 0 and M % 16 == 0)"; break;
            case MixFmt::AIT2_U2_512:
            case MixFmt::AIT3_U2_512:
            case MixFmt::AIT4_U2_512:  oss << " (requires K % 512 == 0 and M % 16 == 0)"; break;
            case MixFmt::Q8_0:
            case MixFmt::Q4_0:         oss << " (requires K % 32 == 0)"; break;
            case MixFmt::Q6_K:         oss << " (requires K % 256 == 0)"; break;
            case MixFmt::Q4U_G256:     oss << " (requires K % 256 == 0 and M % 16 == 0)"; break;
            default: break;
        }
        *err_out = oss.str();
    }
    return false;
}

struct MixRule {
    std::string pattern;
    std::regex  re;
    MixFmt      fmt = MixFmt::INVALID;
    size_t      line_no = 0;
};

struct MixRecipe {
    std::vector<MixRule> rules;

    bool load_file(const std::string & path, std::string * err_out = nullptr) {
        std::ifstream fin(path);
        if (!fin) {
            if (err_out) *err_out = "cannot open mix recipe '" + path + "'";
            return false;
        }
        return load_stream(fin, path, err_out);
    }

    bool load_stream(std::istream & in, const std::string & label, std::string * err_out = nullptr) {
        rules.clear();
        std::string line;
        size_t line_no = 0;
        while (std::getline(in, line)) {
            ++line_no;
            const size_t hash = line.find('#');
            if (hash != std::string::npos) line.resize(hash);
            line = trim_copy(line);
            if (line.empty()) continue;

            std::istringstream iss(line);
            std::string pat, fstr, extra;
            if (!(iss >> pat >> fstr) || (iss >> extra)) {
                if (err_out) {
                    *err_out = label + ":" + std::to_string(line_no) +
                               ": expected '<regex> <format>'";
                }
                return false;
            }
            const MixFmt fmt = parse_fmt_name(fstr);
            if (fmt == MixFmt::INVALID) {
                if (err_out) {
                    *err_out = label + ":" + std::to_string(line_no) +
                               ": unknown format '" + fstr + "'";
                }
                return false;
            }
            try {
                MixRule r;
                r.pattern = pat;
                r.re = std::regex(pat, std::regex::ECMAScript);
                r.fmt = fmt;
                r.line_no = line_no;
                rules.push_back(std::move(r));
            } catch (const std::regex_error & e) {
                if (err_out) {
                    *err_out = label + ":" + std::to_string(line_no) +
                               ": invalid regex '" + pat + "': " + e.what();
                }
                return false;
            }
        }
        return true;
    }

    // First matching rule wins; returns false if no rule matches.
    bool match(const std::string & tensor_name, MixFmt & out_fmt, const MixRule ** matched_rule = nullptr) const {
        for (const auto & r : rules) {
            if (std::regex_search(tensor_name, r.re)) {
                out_fmt = r.fmt;
                if (matched_rule) *matched_rule = &r;
                return true;
            }
        }
        return false;
    }
};

struct TensorDesc {
    std::string name;
    int64_t     K = 0;
    int64_t     M = 1;
    int64_t     E = 1;
    MixFmt      src_fmt = MixFmt::BF16;
    MixFmt      dst_fmt = MixFmt::BF16;
    size_t      raw_bytes = 0;
    size_t      padded_bytes = 0;
    bool        is_trunk = false;
};

// Format: "<name> <K> <M> [E=1] [src_fmt=bf16]" (blank lines and '#' comments ignored).
inline bool load_tensor_list_file(const std::string & path, std::vector<TensorDesc> & out, std::string * err_out = nullptr) {
    std::ifstream fin(path);
    if (!fin) {
        if (err_out) *err_out = "cannot open tensor list '" + path + "'";
        return false;
    }
    out.clear();
    std::string line;
    size_t line_no = 0;
    while (std::getline(fin, line)) {
        ++line_no;
        const size_t hash = line.find('#');
        if (hash != std::string::npos) line.resize(hash);
        line = trim_copy(line);
        if (line.empty()) continue;

        std::istringstream iss(line);
        TensorDesc td;
        std::string src_s = "bf16";
        if (!(iss >> td.name >> td.K >> td.M)) {
            if (err_out) *err_out = path + ":" + std::to_string(line_no) + ": expected '<name> <K> <M> [E] [src_fmt]'";
            return false;
        }
        if (iss >> td.E) {
            if (!(iss >> src_s)) src_s = "bf16";
        } else {
            td.E = 1;
        }
        td.src_fmt = parse_fmt_name(src_s);
        if (td.src_fmt == MixFmt::INVALID || td.src_fmt == MixFmt::KEEP || td.K <= 0 || td.M <= 0 || td.E <= 0) {
            if (err_out) *err_out = path + ":" + std::to_string(line_no) + ": invalid dims or src_fmt '" + src_s + "'";
            return false;
        }
        out.push_back(std::move(td));
    }
    return !out.empty();
}

struct BudgetParams {
    int64_t  kv_ctx       = 1048576;
    int64_t  n_ubatch     = 4096;
    int64_t  full_layers  = 0;
    int64_t  swa_layers   = 0;
    int64_t  swa_window   = 0;
    int64_t  n_head_kv    = 0;
    int64_t  head_dim     = 0;
    int64_t  sj_sink      = 128;
    int64_t  sj_tail      = 4096;
    int64_t  sj_group     = 128;
    double   drafter_gib  = 1.755;   // HF dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf (1,883,987,232 B)
    double   vram_gib     = 23.0;    // 24 GB card usable cap (23,552 MiB)
    size_t   alignment    = 32;
};

struct BudgetSummary {
    uint64_t total_params      = 0;
    uint64_t trunk_params      = 0;
    uint64_t total_bytes_raw   = 0;
    uint64_t total_bytes_pad   = 0;
    uint64_t trunk_bytes_pad   = 0;
    uint64_t nvfp4_scale_bytes = 0;
    double   trunk_bpw         = 0.0;
    double   all_bpw           = 0.0;
    double   model_gib         = 0.0;
    double   trunk_gib         = 0.0;
    double   kv_full_body_gib  = 0.0;
    double   kv_full_ring_gib  = 0.0;
    double   kv_swa_ring_gib   = 0.0;
    double   kv_total_gib      = 0.0;
    double   projected_gib     = 0.0;
    double   headroom_gib      = 0.0;
    std::map<MixFmt, std::pair<uint32_t, uint64_t>> by_fmt; // count, padded bytes
};

inline size_t pad_up(size_t n, size_t align) {
    if (align <= 1) return n;
    return ((n + align - 1) / align) * align;
}

// Exact SJ-KVaRN 4/4 record byte count (matches ggml_sj_kvarn::make_layout).
inline size_t sj_kvarn44_rec_bytes(int64_t d_eff, int64_t group) {
    const size_t k_pay = (size_t) d_eff * 4u / 8u * (size_t) group;
    const size_t v_pay = k_pay;
    const size_t meta  = (size_t) d_eff * 6u + (size_t) group * 6u; // k_scale,k_zero,v_ch (fp16[D]); k_tok,v_scale,v_zero (fp16[G])
    return k_pay + v_pay + meta;
}

inline BudgetSummary compute_budget_summary(const std::vector<TensorDesc> & tensors, const BudgetParams & bp) {
    BudgetSummary s;
    for (const auto & td : tensors) {
        const uint64_t params = (uint64_t) td.K * (uint64_t) td.M * (uint64_t) td.E;
        const size_t nb = (td.raw_bytes > 0) ? td.raw_bytes : exact_tensor_nbytes(td.dst_fmt, td.K, td.M, td.E);
        const size_t pb = pad_up(nb, bp.alignment);
        s.total_params    += params;
        s.total_bytes_raw += nb;
        s.total_bytes_pad += pb;
        if (td.dst_fmt == MixFmt::NVFP4) {
            s.nvfp4_scale_bytes += pad_up((size_t) td.E * sizeof(float), bp.alignment);
        }
        if (td.is_trunk) {
            s.trunk_params    += params;
            s.trunk_bytes_pad += pb;
        }
        auto & e = s.by_fmt[td.dst_fmt];
        e.first  += 1u;
        e.second += pb;
    }
    s.total_bytes_pad += s.nvfp4_scale_bytes;
    constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;
    s.trunk_bpw  = (s.trunk_params > 0) ? (8.0 * (double) s.trunk_bytes_pad / (double) s.trunk_params) : 0.0;
    s.all_bpw    = (s.total_params > 0) ? (8.0 * (double) s.total_bytes_pad / (double) s.total_params) : 0.0;
    s.trunk_gib  = (double) s.trunk_bytes_pad / kGiB;
    s.model_gib  = (double) s.total_bytes_pad / kGiB;

    if (bp.n_head_kv > 0 && bp.head_dim > 0 && (bp.full_layers > 0 || bp.swa_layers > 0)) {
        // SJKV128 head-pair packing stores two 128-wide KV heads in one 256-wide head when hkv is even.
        const bool pair128 = (bp.head_dim == 128 && (bp.n_head_kv % 2) == 0);
        const int64_t d_eff   = pair128 ? 256 : bp.head_dim;
        const int64_t hkv_eff = pair128 ? (bp.n_head_kv / 2) : bp.n_head_kv;
        const size_t rec_b    = sj_kvarn44_rec_bytes(d_eff, bp.sj_group);
        const size_t q8_row_b = 2u * (size_t) hkv_eff * (size_t) (d_eff / 32) * 34u; // K + V

        // Sealed body groups per sequence (matching llama_kv_cache: newest tail + sink stay in the ring).
        const int64_t n_groups_full = bp.kv_ctx >= bp.sj_sink + bp.sj_tail + bp.sj_group
                ? (bp.kv_ctx - bp.sj_sink - bp.sj_tail) / bp.sj_group
                : 1;
        const int64_t ring_full_rows = bp.sj_sink + bp.sj_tail + bp.sj_group + 2 * bp.n_ubatch;
        const int64_t ring_swa_rows  = (int64_t) pad_up((size_t) std::min(bp.kv_ctx, bp.swa_window + bp.n_ubatch), 256u);

        s.kv_full_body_gib = (double) bp.full_layers * (double) hkv_eff * (double) n_groups_full * (double) rec_b / kGiB;
        s.kv_full_ring_gib = (double) bp.full_layers * (double) ring_full_rows * (double) q8_row_b / kGiB;
        s.kv_swa_ring_gib  = (double) bp.swa_layers  * (double) ring_swa_rows  * (double) q8_row_b / kGiB;
        s.kv_total_gib     = s.kv_full_body_gib + s.kv_full_ring_gib + s.kv_swa_ring_gib;
    }

    s.projected_gib = s.model_gib + bp.drafter_gib + s.kv_total_gib;
    s.headroom_gib  = bp.vram_gib - s.projected_gib;
    return s;
}

inline void print_budget_report(const BudgetSummary & s, const BudgetParams & bp, const std::string & label) {
    constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;
    printf("[s4g64-budget] %s\n", label.c_str());
    printf("  Per-format tensor bytes (aligned to %zu B):\n", bp.alignment);
    for (const auto & kv : s.by_fmt) {
        const double gib = (double) kv.second.second / kGiB;
        const double pct = s.total_bytes_pad > 0 ? 100.0 * (double) kv.second.second / (double) s.total_bytes_pad : 0.0;
        printf("    %-8s : %4u tensors | %7.3f GiB (%5.1f%%)\n",
               fmt_name(kv.first), kv.second.first, gib, pct);
    }
    if (s.nvfp4_scale_bytes > 0) {
        printf("    %-8s : (F32 scalars) | %7.3f GiB\n", "scales", (double) s.nvfp4_scale_bytes / kGiB);
    }
    printf("  Params     : total=%.3fB | trunk=%.3fB (excl. token_embd/output/1D norms)\n",
           (double) s.total_params / 1e9, (double) s.trunk_params / 1e9);
    printf("  Model size : total=%.3f GiB (%.4f bpw) | trunk=%.3f GiB (%.4f bpw)\n",
           s.model_gib, s.all_bpw, s.trunk_gib, s.trunk_bpw);
    if (bp.n_head_kv > 0 && bp.head_dim > 0) {
        printf("  KV @ %lld ctx (SJ-KVaRN 4/4, %lld full + %lld SWA-%lld, hkv=%lld, d=%lld, ub=%lld):\n",
               (long long) bp.kv_ctx, (long long) bp.full_layers, (long long) bp.swa_layers,
               (long long) bp.swa_window, (long long) bp.n_head_kv, (long long) bp.head_dim, (long long) bp.n_ubatch);
        printf("    full body=%.3f GiB | full ring=%.3f GiB | swa ring=%.3f GiB | total KV=%.3f GiB\n",
               s.kv_full_body_gib, s.kv_full_ring_gib, s.kv_swa_ring_gib, s.kv_total_gib);
    } else {
        printf("  KV         : metadata unavailable (pass --kv-full-layers/--kv-swa-layers/--kv-hkv/--kv-head-dim)\n");
    }
    printf("  VRAM fit   : model(%.3f) + drafter(%.3f) + KV(%.3f) = %.3f GiB | headroom inside %.3f GiB = %+.3f GiB (pre-compute/graph/LSA-idx)\n",
           s.model_gib, bp.drafter_gib, s.kv_total_gib, s.projected_gib, bp.vram_gib, s.headroom_gib);
}

// Split a --cal argument (single path or comma-separated list) into out.
// Rejects empty items (e.g. "", "a,,b", "a,", ",b").
inline bool append_cal_paths(const std::string & arg, std::vector<std::string> & out, std::string * err = nullptr) {
    if (arg.empty()) {
        if (err) *err = "empty --cal path";
        return false;
    }
    size_t start = 0;
    while (true) {
        const size_t comma = arg.find(',', start);
        const std::string tok = (comma == std::string::npos) ? arg.substr(start) : arg.substr(start, comma - start);
        if (tok.empty()) {
            if (err) *err = "empty path entry in --cal '" + arg + "'";
            return false;
        }
        out.push_back(tok);
        if (comma == std::string::npos) break;
        start = comma + 1;
    }
    return true;
}

} // namespace s4q_mix
