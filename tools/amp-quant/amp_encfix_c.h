#pragma once

// [ENCFIX-C] Small, model-free guards for the encoder (review ENCODER_REVIEW_20261218 items 20, 21, 30, 34, 35, 39).
// Header-only so the three ENCFIX lanes touch different files. Principle: missing or degraded evidence is a hard
// error; an override only exists as an explicitly named flag that prints a loud line.

#include <cstdint>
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
