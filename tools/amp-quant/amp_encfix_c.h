#pragma once

// [ENCFIX-C] Small, model-free guards for the encoder (review ENCODER_REVIEW_20261218 items 20, 21, 30, 34, 35, 39).
// Header-only so the three ENCFIX lanes touch different files. Principle: missing or degraded evidence is a hard
// error; an override only exists as an explicitly named flag that prints a loud line.

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <string>
#include <utility>
#include <vector>

namespace amp {

// ---- item 20: MTP / NextN block inventory --------------------------------------------------------------
// Routed-expert tensors that live in the trailing NextN (MTP) blocks. Ordinary decoding, the trace and the
// calibration only see the trunk, so such tensors have no evidence and no plan entry.
// `tensors` = (name, layer index or -1); `n_layers` = total block count incl. the MTP blocks; `n_nextn` from <arch>.nextn_predict_layers.
inline std::vector<std::string> amp_mtp_routed_expert_tensors(const std::vector<std::pair<std::string, int32_t>> & tensors,
                                                              uint32_t n_layers, uint32_t n_nextn) {
    std::vector<std::string> out;
    if (n_nextn == 0 || n_layers <= n_nextn) return out;
    const int32_t first_mtp = (int32_t) (n_layers - n_nextn);
    for (const auto & t : tensors) {
        if (t.second >= first_mtp && t.first.find("_exps") != std::string::npos) out.push_back(t.first);
    }
    return out;
}

// Message for the hard error (empty when there is nothing to report).
inline std::string amp_mtp_mismatch_message(const std::vector<std::string> & mtp_experts, uint32_t n_layers, uint32_t n_nextn) {
    if (mtp_experts.empty()) return std::string();
    return "the model has " + std::to_string(n_nextn) + " NextN/MTP block(s) (blocks " + std::to_string(n_layers - n_nextn) + ".." +
           std::to_string(n_layers - 1) + ") with " + std::to_string(mtp_experts.size()) + " routed-expert tensor(s), e.g. '" + mtp_experts.front() +
           "'. The trace, the calibration and the M5 plan cover the trunk only, so these experts have no evidence. Re-convert with --no-nextn "
           "(trunk-only file) or pass --mtp-experts-native to keep the MTP experts as native MXFP4 verbatim (no ranking, no imputation; the plan covers the trunk only)";
}

// ---- items 30 / 39: requested post-steps must succeed ------------------------------------------------------
enum AmpStepVerdict { AMP_STEP_OK = 0, AMP_STEP_FAIL = 1, AMP_STEP_WAIVED = 2 };

// A step that was requested and did not complete: FAIL unless the named waiver flag was given (then WAIVED, print a loud line).
inline AmpStepVerdict amp_step_verdict(bool requested, bool completed, bool waived) {
    if (!requested || completed) return AMP_STEP_OK;
    return waived ? AMP_STEP_WAIVED : AMP_STEP_FAIL;
}

// ---- item 21: shifted NVFP4 ------------------------------------------------------------------------------
// A shifted NVFP4 expert stores scale * 2^shift and a compensating 2^-shift per-expert scale. The NemoChonk graph does not bind that
// scale tensor yet (review #21), so the stored weights are wrong by 2^shift at inference. Refuse until compensation is proven.
inline bool amp_nvfp4_shift_allowed(int shift, bool override_flag) { return shift == 0 || override_flag; }

} // namespace amp

// ---- items 34 / 35: resume identity ----------------------------------------------------------------------
// A shard's config hash must bind (a) the canonical tensor name and (b) the content digest of THAT source tensor, so a shard cannot be
// reused for another tensor (names swapped, files exchanged) or for changed weights, even with identical shapes and policies.
// The domain tag below is the shard identity version: bumping it invalidates every older shard (the old hash had no tensor binding).
#include "amp_portability.h"
#include <array>
#include <fstream>
#include <filesystem>

namespace amp {

inline bool amp_source_tensor_sha256(const std::filesystem::path & file, uint64_t offset, uint64_t nbytes, std::array<uint8_t, 32> & out) {
    std::ifstream f(file, std::ios::binary);
    if (!f) return false;
    f.seekg((std::streamoff) offset, std::ios::beg);
    if (!f) return false;
    Sha256 s;
    std::vector<char> buf((size_t) (4u << 20));
    uint64_t left = nbytes;
    while (left > 0) {
        const size_t want = (size_t) std::min<uint64_t>(left, (uint64_t) buf.size());
        f.read(buf.data(), (std::streamsize) want);
        if ((size_t) f.gcount() != want) return false;
        s.update(buf.data(), want);
        left -= want;
    }
    out = s.finish();
    return true;
}

inline std::array<uint8_t, 32> amp_bind_shard_identity(const std::array<uint8_t, 32> & cfg_sha, const std::string & tensor_name,
                                                      const std::array<uint8_t, 32> & src_tensor_sha) {
    Sha256 s;
    s.update_str("amp-shard-identity-v2");
    s.update(cfg_sha.data(), 32);
    s.update_str(tensor_name);
    s.update(src_tensor_sha.data(), 32);
    return s.finish();
}

} // namespace amp

// ---- item 25: output path aliases -----------------------------------------------------------------------
// One central check for every output the encoder creates or replaces against every input it reads and against each other.
// Equivalent filesystem paths (symlinks, ..) and hard links (same inode) count as aliases. Empty paths are ignored.
namespace amp {

struct AmpPathRole { std::string label; std::string path; };

inline bool amp_paths_alias(const std::string & a, const std::string & b) {
    namespace fs = std::filesystem;
    if (a.empty() || b.empty()) return false;
    std::error_code e1, e2, e3;
    const fs::path pa = fs::weakly_canonical(fs::path(a), e1);
    const fs::path pb = fs::weakly_canonical(fs::path(b), e2);
    if (!e1 && !e2 && pa == pb) return true;
    if (fs::exists(a, e1) && fs::exists(b, e2) && fs::equivalent(a, b, e3)) return true;
    return fs::path(a).lexically_normal() == fs::path(b).lexically_normal();
}

// Returns a message naming the first clash, or "" when there is none.
inline std::string amp_find_path_alias(const std::vector<AmpPathRole> & outputs, const std::vector<AmpPathRole> & inputs) {
    for (size_t i = 0; i < outputs.size(); ++i) {
        for (const auto & in : inputs) {
            if (amp_paths_alias(outputs[i].path, in.path)) return outputs[i].label + " '" + outputs[i].path + "' aliases the input " + in.label + " '" + in.path + "'";
        }
        for (size_t j = i + 1; j < outputs.size(); ++j) {
            if (amp_paths_alias(outputs[i].path, outputs[j].path)) return outputs[i].label + " '" + outputs[i].path + "' aliases the output " + outputs[j].label + " '" + outputs[j].path + "'";
        }
    }
    return std::string();
}

} // namespace amp

// ---- items 26 / 27: NemoChonk reverse-mode policy and polish sequence length ------------------------------------
// The square's backward needs the activation [ff, n_used, seq] captured on the reverse tape, and the tape's capture limit is
// 16,777,216 elements (review #27). Largest sequence length that fits for a given expert layout; 0 when it cannot fit at all.
namespace amp {
inline int32_t amp_nemochonk_max_polish_seq(int64_t ff, int64_t n_used, int64_t capture_limit = 16777216) {
    if (ff <= 0 || n_used <= 0) return 0;
    return (int32_t) std::min<int64_t>(capture_limit / (ff * n_used), 1 << 20);
}
// Default Nano polish length: the 256-token default the review asks for, lowered if even that does not fit.
inline int32_t amp_nemochonk_default_polish_seq(int64_t ff, int64_t n_used) {
    return std::min<int32_t>(256, amp_nemochonk_max_polish_seq(ff, n_used));
}
} // namespace amp

// ---- item 45: report numbers keep their significant digits (std::to_string renders 3e-9 as 0.000000) ---------------
namespace amp {
inline std::string amp_fmt_g9(double v) { char b[40]; std::snprintf(b, sizeof(b), "%.9g", v); return b; }
}
