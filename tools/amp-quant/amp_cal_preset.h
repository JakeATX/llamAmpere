#pragma once

#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace amp {

// Canonical primary-language multilingual calibration pack preset
// (1M = 1,048,576 tokens / 4M = 4,194,304 tokens).
// Every pack balances:
//   - 54% primary language across all non-code tasks (16% tech/wiki, 11% STEM/math,
//     9% long-doc RAG, 9% structured JSON/tool-calling, 9% general prose)
//   - 28% multi-language programming/coding & tool-use
//   - 18% English technical & reasoning anchor
struct AmpCalPresetInfo {
    std::string name;           // Canonical preset ID, e.g. "zh-hans-1m", "yue-4m"
    std::string lang_code;      // BCP-47 / ISO tag: "zh-hans", "yue", "es", "ru", "ja", "ko", "fr", "de", "it", "ar"
    std::string lang_display;   // Plain-English language label
    std::string size_tag;       // "1m" or "4m"
    std::string cal_tier;       // "standard" (1M) or "moe4m" (4M)
    int64_t     target_tokens;  // 1048576 (1 Mi) or 4194304 (4 Mi)
    int64_t     yaqa_tokens;    // 262144 (1M) or 1048576 (4M)
    std::string rel_path;       // Relative file path inside cal pack directory (e.g. "yue/calib_yue_1m.txt")
    std::string alt_rel_path;   // Optional alternate flat filename ("calib_yue_1m.txt")
    std::string mix_summary;    // Human-readable task mix summary
};

// Returns all 20 supported multilingual calibration presets (10 languages x {1m, 4m}).
const std::vector<AmpCalPresetInfo> & amp_all_cal_presets();

// Looks up a preset by canonical name or common alias (case-insensitive, e.g. "zh-1m" -> "zh-hans-1m",
// "cantonese-4m" -> "yue-4m", "mandarin-1m" -> "zh-hans-1m").
// Returns true and populates `out` on match; returns false and sets `err` on unknown preset.
bool amp_find_cal_preset(const std::string & name, AmpCalPresetInfo & out, std::string * err = nullptr);

// Resolves a preset's local calibration text file path.
// Search order:
//   1. `pack_dir_override` (from --cal-pack-dir) if non-empty
//   2. AMP_CAL_PACK_DIR environment variable if non-empty
//   3. "$HOME/ampint_cal_packs" (or "%USERPROFILE%/ampint_cal_packs" on Windows) and "./ampint_cal_packs"
// If `SHA256SUMS.txt` exists in the resolved pack root directory, verifies the pack's SHA-256 checksum
// and fails closed on unreadable/empty/malformed manifests, unlisted packs, or hash mismatches.
// If `SHA256SUMS.txt` is absent in that directory, logs a warning to stderr and proceeds.
bool amp_resolve_cal_preset_path(
        const std::string & preset_name,
        const std::string & pack_dir_override,
        AmpCalPresetInfo & preset_out,
        std::string & resolved_path_out,
        std::string * err = nullptr);

// Prints the formatted table of all 20 supported presets (for --list-cal-presets).
void amp_print_cal_presets(FILE * out = stdout);

} // namespace amp
