#include "amp_cal_preset.h"
#include "amp_portability.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <unordered_map>
#include <unordered_set>

namespace amp {

namespace {

std::filesystem::path utf8_to_path(const std::string & s) {
#if defined(_WIN32)
    return std::filesystem::u8path(s);
#else
    return std::filesystem::path(s);
#endif
}

std::string path_to_utf8(const std::filesystem::path & p) {
#if defined(_WIN32)
    return p.u8string();
#else
    return p.string();
#endif
}

std::string ascii_lower_trim(const std::string & s) {
    size_t a = 0;
    while (a < s.size() && std::isspace((unsigned char) s[a])) ++a;
    size_t b = s.size();
    while (b > a && std::isspace((unsigned char) s[b - 1])) --b;
    std::string out;
    out.reserve(b - a);
    for (size_t i = a; i < b; ++i) {
        char c = s[i];
        if (c == '_') c = '-';
        out.push_back((char) std::tolower((unsigned char) c));
    }
    return out;
}

std::string normalize_preset_alias(const std::string & raw) {
    const std::string k = ascii_lower_trim(raw);
    static const std::unordered_map<std::string, std::string> aliases = {
        { "zh-1m",          "zh-hans-1m" },
        { "zh-4m",          "zh-hans-4m" },
        { "zh-cn-1m",       "zh-hans-1m" },
        { "zh-cn-4m",       "zh-hans-4m" },
        { "mandarin-1m",    "zh-hans-1m" },
        { "mandarin-4m",    "zh-hans-4m" },
        { "cmn-1m",         "zh-hans-1m" },
        { "cmn-4m",         "zh-hans-4m" },
        { "zh-yue-1m",      "yue-1m" },
        { "zh-yue-4m",      "yue-4m" },
        { "zh-hk-1m",       "yue-1m" },
        { "zh-hk-4m",       "yue-4m" },
        { "cantonese-1m",   "yue-1m" },
        { "cantonese-4m",   "yue-4m" },
        { "spanish-1m",     "es-1m" },
        { "spanish-4m",     "es-4m" },
        { "russian-1m",     "ru-1m" },
        { "russian-4m",     "ru-4m" },
        { "japanese-1m",    "ja-1m" },
        { "japanese-4m",    "ja-4m" },
        { "jp-1m",          "ja-1m" },
        { "jp-4m",          "ja-4m" },
        { "korean-1m",      "ko-1m" },
        { "korean-4m",      "ko-4m" },
        { "kr-1m",          "ko-1m" },
        { "kr-4m",          "ko-4m" },
        { "french-1m",      "fr-1m" },
        { "french-4m",      "fr-4m" },
        { "german-1m",      "de-1m" },
        { "german-4m",      "de-4m" },
        { "italian-1m",     "it-1m" },
        { "italian-4m",     "it-4m" },
        { "arabic-1m",      "ar-1m" },
        { "arabic-4m",      "ar-4m" },
        { "arb-1m",         "ar-1m" },
        { "arb-4m",         "ar-4m" },
    };
    const auto it = aliases.find(k);
    return it != aliases.end() ? it->second : k;
}

bool is_existing_regular_file(const std::filesystem::path & p) {
    std::error_code ec;
    return std::filesystem::is_regular_file(p, ec) && !ec;
}

std::string normalize_manifest_relpath(std::string s) {
    while (!s.empty() && (s.back() == '\r' || s.back() == '\n' || s.back() == ' ' || s.back() == '\t')) {
        s.pop_back();
    }
    std::replace(s.begin(), s.end(), '\\', '/');
    while (s.size() >= 2 && s[0] == '.' && s[1] == '/') {
        s.erase(0, 2);
    }
    return s;
}

bool is_hex64(const std::string & s) {
    if (s.size() != 64u) return false;
    for (char c : s) {
        if (!std::isxdigit((unsigned char) c)) return false;
    }
    return true;
}

// Fail-closed SHA256SUMS.txt verification:
// - If <root>/SHA256SUMS.txt does not exist, emit a clear stderr warning and allow.
// - If <root>/SHA256SUMS.txt exists (or cannot be stat'd), FAIL CLOSED on:
//     * non-regular file / unreadable file / I/O error
//     * empty manifest or 0 valid 64-hex entries
//     * pack not listed (checking normalized rel_path and alt_rel_path, stripping UTF-8 BOM and leading "./")
//     * conflicting duplicate entries for the pack
//     * SHA-256 mismatch
bool verify_sha256sums_if_present(
        const std::filesystem::path & root,
        const AmpCalPresetInfo & preset,
        const std::filesystem::path & file_path,
        std::string * err) {
    const std::filesystem::path sums_path = root / "SHA256SUMS.txt";
    std::error_code ec;
    const std::filesystem::file_status lst = std::filesystem::symlink_status(sums_path, ec);
    if (ec && ec != std::errc::no_such_file_or_directory) {
        if (err) *err = "cannot inspect checksum manifest '" + path_to_utf8(sums_path) + "': " + ec.message();
        return false;
    }
    const bool has_entry = !ec && lst.type() != std::filesystem::file_type::not_found;
    if (!has_entry) {
        fprintf(stderr,
                "[amp-cal-preset] WARNING: SHA256SUMS.txt not found in '%s'; skipping checksum verification for '%s'.\n",
                path_to_utf8(root).c_str(), path_to_utf8(file_path).c_str());
        return true;
    }
    ec.clear();
    const bool target_exists = std::filesystem::exists(sums_path, ec);
    if (lst.type() == std::filesystem::file_type::symlink && (ec || !target_exists)) {
        if (err) *err = "checksum manifest '" + path_to_utf8(sums_path) + "' is a dangling symlink";
        return false;
    }
    if (ec || !std::filesystem::is_regular_file(sums_path, ec) || ec) {
        if (err) *err = "checksum manifest '" + path_to_utf8(sums_path) + "' is not a regular file";
        return false;
    }
    std::ifstream in(sums_path, std::ios::binary);
    if (!in) {
        if (err) *err = "cannot open checksum manifest '" + path_to_utf8(sums_path) + "'";
        return false;
    }

    const std::string rel_norm = normalize_manifest_relpath(preset.rel_path);
    const std::string alt_norm = normalize_manifest_relpath(preset.alt_rel_path);

    size_t n_valid_entries = 0;
    size_t line_no = 0;
    std::unordered_set<std::string> seen_paths;
    std::string expected_hex;
    std::string line;
    bool first_line = true;
    while (std::getline(in, line)) {
        ++line_no;
        if (first_line) {
            first_line = false;
            if (line.size() >= 3 &&
                (unsigned char) line[0] == 0xEF &&
                (unsigned char) line[1] == 0xBB &&
                (unsigned char) line[2] == 0xBF) {
                line.erase(0, 3);
            }
        }
        while (!line.empty() && (line.back() == '\r' || line.back() == '\n')) {
            line.pop_back();
        }
        // Allow blank lines and comment lines in manifest
        size_t start = 0;
        while (start < line.size() && (line[start] == ' ' || line[start] == '\t')) ++start;
        if (start == line.size() || line[start] == '#') continue;

        auto fail_malformed = [&](const char * reason) {
            if (err) {
                *err = "malformed line " + std::to_string(line_no) + " in checksum manifest '" +
                       path_to_utf8(sums_path) + "': " + reason;
            }
            return false;
        };
        if (line.size() - start < 66u) return fail_malformed("expected 64-hex SHA-256 followed by filename");
        const std::string h = line.substr(start, 64u);
        if (!is_hex64(h)) return fail_malformed("invalid 64-hex SHA-256 digest");
        size_t pos = start + 64u;
        if (pos >= line.size() || (line[pos] != ' ' && line[pos] != '\t')) return fail_malformed("missing whitespace after digest");
        while (pos < line.size() && (line[pos] == ' ' || line[pos] == '\t')) ++pos;
        if (pos < line.size() && line[pos] == '*') ++pos;
        const std::string fname = normalize_manifest_relpath(line.substr(pos));
        if (fname.empty()) return fail_malformed("missing filename");
        if (!seen_paths.insert(fname).second) {
            if (err) {
                *err = "duplicate SHA-256 entry for '" + fname +
                       "' on line " + std::to_string(line_no) + " of '" + path_to_utf8(sums_path) + "'";
            }
            return false;
        }

        ++n_valid_entries;
        const bool matches = (fname == rel_norm) || (!alt_norm.empty() && fname == alt_norm);
        if (matches) {
            const std::string h_low = ascii_lower_trim(h);
            if (!expected_hex.empty()) {
                if (err) {
                    *err = (expected_hex != h_low ? "conflicting" : "duplicate") +
                           std::string(" SHA-256 entries for '") + preset.rel_path +
                           "' in '" + path_to_utf8(sums_path) + "'";
                }
                return false;
            }
            expected_hex = h_low;
        }
    }
    if (!in.eof() && in.fail()) {
        if (err) *err = "I/O error reading checksum manifest '" + path_to_utf8(sums_path) + "'";
        return false;
    }
    if (n_valid_entries == 0u) {
        if (err) *err = "checksum manifest '" + path_to_utf8(sums_path) + "' contains no valid SHA-256 entries";
        return false;
    }
    if (expected_hex.empty()) {
        if (err) {
            *err = "calibration pack '" + preset.rel_path +
                   "' is not listed in checksum manifest '" + path_to_utf8(sums_path) + "'";
        }
        return false;
    }

    std::ifstream pf(file_path, std::ios::binary);
    if (!pf) {
        if (err) *err = "cannot hash calibration pack file '" + path_to_utf8(file_path) + "'";
        return false;
    }
    amp::Sha256 sha;
    std::vector<char> buf(65536u);
    while (pf) {
        pf.read(buf.data(), (std::streamsize) buf.size());
        const std::streamsize got = pf.gcount();
        if (got > 0) sha.update(buf.data(), (size_t) got);
    }
    if (!pf.eof() && pf.fail()) {
        if (err) *err = "I/O error hashing calibration pack file '" + path_to_utf8(file_path) + "'";
        return false;
    }
    const std::string actual_hex = amp::Sha256::to_hex(sha.finish());
    if (actual_hex != expected_hex) {
        if (err) {
            *err = "SHA-256 mismatch for calibration pack '" + path_to_utf8(file_path) +
                   "' (expected " + expected_hex + " from SHA256SUMS.txt, got " + actual_hex + ")";
        }
        return false;
    }
    return true;
}

bool validate_resolved_pack_file(
        const std::filesystem::path & root,
        const AmpCalPresetInfo & preset,
        const std::filesystem::path & p,
        std::string * err) {
    if (!verify_sha256sums_if_present(root, preset, p, err)) return false;
    std::error_code ec;
    const auto sz = std::filesystem::file_size(p, ec);
    if (ec || sz < 256u) {
        if (err) {
            *err = "calibration pack file '" + path_to_utf8(p) + "' is empty or truncated (< 256 bytes)";
        }
        return false;
    }
    return true;
}

} // namespace

const std::vector<AmpCalPresetInfo> & amp_all_cal_presets() {
    static const std::vector<AmpCalPresetInfo> kPresets = []() {
        const std::string ml_mix =
            "54% primary (16% tech/wiki, 11% STEM/math, 9% long-RAG, 9% agentic/JSON, 9% general) + 28% coding/tools + 18% English anchor";

        struct LangSpec {
            const char * code;
            const char * display;
        };
        static const LangSpec kLangs[] = {
            { "zh-hans", "Mandarin (Simplified Chinese)"             },
            { "yue",     "Cantonese (Traditional Chinese+Cantonese)" },
            { "es",      "Spanish"                                   },
            { "ru",      "Russian"                                   },
            { "ja",      "Japanese"                                  },
            { "ko",      "Korean"                                    },
            { "fr",      "French"                                    },
            { "de",      "German"                                    },
            { "it",      "Italian"                                   },
            { "ar",      "Arabic"                                    },
        };

        std::vector<AmpCalPresetInfo> v;
        v.reserve(20);
        for (const auto & l : kLangs) {
            const std::string code(l.code);
            v.push_back(AmpCalPresetInfo{
                code + "-1m",
                code,
                l.display,
                "1m",
                "standard",
                1048576,
                262144,
                code + "/calib_" + code + "_1m.txt",
                "calib_" + code + "_1m.txt",
                ml_mix,
            });
            v.push_back(AmpCalPresetInfo{
                code + "-4m",
                code,
                l.display,
                "4m",
                "moe4m",
                4194304,
                1048576,
                code + "/calib_" + code + "_4m.txt",
                "calib_" + code + "_4m.txt",
                ml_mix,
            });
        }
        return v;
    }();
    return kPresets;
}

bool amp_find_cal_preset(const std::string & name, AmpCalPresetInfo & out, std::string * err) {
    const std::string canon = normalize_preset_alias(name);
    for (const auto & p : amp_all_cal_presets()) {
        if (p.name == canon) {
            out = p;
            return true;
        }
    }
    if (err) {
        std::ostringstream oss;
        oss << "unknown --cal-preset '" << name << "'. Valid presets:";
        for (const auto & p : amp_all_cal_presets()) {
            oss << " " << p.name;
        }
        *err = oss.str();
    }
    return false;
}

bool amp_resolve_cal_preset_path(
        const std::string & preset_name,
        const std::string & pack_dir_override,
        AmpCalPresetInfo & preset_out,
        std::string & resolved_path_out,
        std::string * err) {
    if (!amp_find_cal_preset(preset_name, preset_out, err)) {
        return false;
    }

    std::vector<std::filesystem::path> roots;
    try {
        if (!pack_dir_override.empty()) {
            roots.push_back(utf8_to_path(pack_dir_override));
        } else {
            if (const char * env_dir = std::getenv("AMP_CAL_PACK_DIR")) {
                if (env_dir[0] != '\0') roots.push_back(utf8_to_path(env_dir));
            }
            if (const char * home = std::getenv("HOME")) {
                if (home[0] != '\0') roots.push_back(utf8_to_path(home) / "ampint_cal_packs");
            }
#ifdef _WIN32
            if (const char * up = std::getenv("USERPROFILE")) {
                if (up[0] != '\0') roots.push_back(utf8_to_path(up) / "ampint_cal_packs");
            }
#endif
            roots.emplace_back("ampint_cal_packs");
        }
    } catch (const std::exception & ex) {
        if (err) *err = std::string("invalid --cal-pack-dir path: ") + ex.what();
        return false;
    }

    std::vector<std::string> checked;
    for (const auto & root : roots) {
        const std::filesystem::path p1 = root / utf8_to_path(preset_out.rel_path);
        checked.push_back(path_to_utf8(p1));
        if (is_existing_regular_file(p1)) {
            if (!validate_resolved_pack_file(root, preset_out, p1, err)) return false;
            resolved_path_out = path_to_utf8(p1);
            return true;
        }
        if (!preset_out.alt_rel_path.empty()) {
            const std::filesystem::path p2 = root / utf8_to_path(preset_out.alt_rel_path);
            checked.push_back(path_to_utf8(p2));
            if (is_existing_regular_file(p2)) {
                if (!validate_resolved_pack_file(root, preset_out, p2, err)) return false;
                resolved_path_out = path_to_utf8(p2);
                return true;
            }
        }
    }

    if (err) {
        std::ostringstream oss;
        oss << "calibration preset '" << preset_out.name << "' (" << preset_out.lang_display
            << ") not found on disk. Checked:";
        for (const auto & c : checked) {
            oss << "\n  - " << c;
        }
        oss << "\nStage the pack directory locally and pass --cal-pack-dir <dir> (or set AMP_CAL_PACK_DIR), "
               "or pass a custom corpus directly with -f <file.txt>.";
        *err = oss.str();
    }
    return false;
}

void amp_print_cal_presets(FILE * out) {
    if (!out) out = stdout;
    fprintf(out, "AmpInteger+ Multilingual Calibration Presets (--cal-preset <name> [--cal-pack-dir <dir>]):\n");
    fprintf(out, "  %-12s %-42s %9s  %-8s  %s\n", "Preset", "Primary Language", "Tokens", "Tier", "Relative Path");
    fprintf(out, "  %-12s %-42s %9s  %-8s  %s\n", "------------", "------------------------------------------", "---------", "--------", "-------------------------");
    for (const auto & p : amp_all_cal_presets()) {
        fprintf(out, "  %-12s %-42s %9lld  %-8s  %s\n",
                p.name.c_str(), p.lang_display.c_str(), (long long) p.target_tokens,
                p.cal_tier.c_str(), p.rel_path.c_str());
    }
    fprintf(out, "\nMix (all 10 primary languages): 54%% primary language (16%% tech/wiki, 11%% STEM/math, 9%% long-doc RAG,\n"
                 "  9%% agentic/JSON tool-calling, 9%% general prose) + 28%% coding/tools + 18%% English anchor.\n"
                 "Aliases: zh-1m/zh-4m -> zh-hans-*, cantonese-1m/zh-yue-1m -> yue-*, mandarin-1m -> zh-hans-*.\n"
                 "Pack directory lookup: --cal-pack-dir <dir> -> AMP_CAL_PACK_DIR -> ~/ampint_cal_packs -> ./ampint_cal_packs.\n"
                 "For English-centric calibration, pass -f <calib.txt> directly.\n");
}

} // namespace amp
