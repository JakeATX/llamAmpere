#pragma once

// Prompt-cache admission (08:#9, --cache-admission, default off). Port of the rule from the recovered snapshot.
//
// Pure, header-only and free of llama.h so that it can be unit tested on its own. The server fills an
// admission_input from a context checkpoint (or a prompt-cache entry) and asks check() whether every piece of
// state the entry stands for can be restored at the entry's resume position: the recurrent/conv snapshot of a
// hybrid or recurrent target (one recurrent position, resume = that position + 1), the draft side, and for an
// SJ-KVaRN target a cut position seq_rm can reach. check() runs before any context is mutated; every refusal
// has a reason and reason_str() is the name the server logs.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

namespace pc_admit {

enum class reason : uint8_t {
    ok = 0,
    multimodal,               // the entry covers multimodal chunks; positions are not token counts
    bad_positions,            // negative, inverted or out-of-range positions / token counts
    empty_target_state,       // no target state bytes (the context could not serialize it)
    recurrent_not_single,     // hybrid/recurrent checkpoint does not hold a single recurrent position
    recurrent_pos_mismatch,   // resume is not the recurrent position + 1, or does not equal n_tokens
    beyond_request,           // resume is past the position the request can reuse (LCP limit)
    beyond_live_end,          // resume is past the live end of the target memory
    spec_unsupported,         // the speculative mode keeps host state that is not serialized
    empty_draft_state,        // a draft context exists but the entry holds no draft state
    spec_state_missing,       // the speculative mode needs host state and the entry has none
    spec_state_invalid,       // the host state is present but fails validation for this resume
    sj_kvarn_unreachable,     // SJ-KVaRN: the resume lies inside the sealed body, seq_rm cannot cut the cache there
    count,
};

inline const char * reason_str(reason r) {
    switch (r) {
        case reason::ok:                      return "ok";
        case reason::multimodal:              return "multimodal";
        case reason::bad_positions:           return "bad_positions";
        case reason::empty_target_state:      return "empty_target_state";
        case reason::recurrent_not_single:    return "recurrent_not_single";
        case reason::recurrent_pos_mismatch:  return "recurrent_pos_mismatch";
        case reason::beyond_request:          return "beyond_request";
        case reason::beyond_live_end:         return "beyond_live_end";
        case reason::spec_unsupported:        return "spec_unsupported";
        case reason::empty_draft_state:       return "empty_draft_state";
        case reason::spec_state_missing:      return "spec_state_missing";
        case reason::spec_state_invalid:      return "spec_state_invalid";
        case reason::sj_kvarn_unreachable:    return "sj_kvarn_unreachable";
        case reason::count:                   break;
    }
    return "unknown";
}

// What the speculative decoder needs restored besides the target state.
enum class spec_kind : uint8_t {
    none,           // no speculative decoding, or token-statistics drafters (n-gram) with no positional state
    draft_kv_only,  // a draft context whose KV is the whole draft state (draft model, eagle3 on attention targets)
    impl_state,     // draft KV plus the implementation's get_state() blob (eagle3 on hybrid/recurrent targets)
    mtp_carryover,  // draft KV plus the MTP prompt carryover blob (pending_h + deferred rows)
    unsupported,    // host state exists but is not serialized (shared-memory/chain-head MTP, dflash, several stateful modes)
};

enum class entry_kind : uint8_t {
    checkpoint,    // PARTIAL_ONLY snapshot (recurrent state + draft) at a single resume position
    prompt_state,  // full sequence state of a prompt-cache entry, resumed at its end
};

constexpr int64_t pos_limit = std::numeric_limits<int32_t>::max(); // llama_pos is int32_t

struct admission_input {
    entry_kind kind = entry_kind::checkpoint;

    bool multimodal = false;

    // a checkpoint must hold exactly one recurrent position (hybrid / recurrent targets)
    bool single_recurrent = false;

    int64_t n_tokens = 0;   // tokens covered by the entry
    int64_t pos_min  = 0;   // checkpoint memory range (checkpoint entries only)
    int64_t pos_max  = 0;
    int64_t resume   = 0;   // first position processed after restoring the entry

    uint64_t bytes_tgt = 0;
    uint64_t bytes_dft = 0;
    bool     has_draft_ctx = false;

    int64_t limit    = -1;  // largest resume the request can use (-1 = no limit)
    int64_t live_end = -1;  // exclusive end of the live target memory (-1 = not checked)

    spec_kind spec = spec_kind::none;
    bool spec_state_present = false;
    bool spec_state_valid   = false; // decoded and validated by the caller against `resume`

    // SJ-KVaRN target: llama_sj_kvarn_rm_floor(resume) != resume on the target or the draft cache
    bool sj_kvarn_unreachable = false;
};

inline bool in_pos_range(int64_t v) {
    return v >= 0 && v <= pos_limit;
}

inline reason check(const admission_input & in) {
    if (in.multimodal) {
        return reason::multimodal;
    }

    if (!in_pos_range(in.n_tokens) || !in_pos_range(in.resume) ||
            (in.limit    != -1 && !in_pos_range(in.limit)) ||
            (in.live_end != -1 && !in_pos_range(in.live_end))) {
        return reason::bad_positions;
    }

    if (in.kind == entry_kind::checkpoint) {
        if (in.n_tokens <= 0 || !in_pos_range(in.pos_min) || !in_pos_range(in.pos_max) || in.pos_min > in.pos_max ||
                in.pos_max >= pos_limit) {
            return reason::bad_positions;
        }
    }

    if (in.bytes_tgt == 0) {
        return reason::empty_target_state;
    }

    if (in.kind == entry_kind::checkpoint) {
        if (in.single_recurrent && in.pos_min != in.pos_max) {
            return reason::recurrent_not_single;
        }
        // text-only: positions equal token indices, so the resume is n_tokens and follows the snapshot
        if (in.resume != in.n_tokens || (in.single_recurrent && in.pos_max + 1 != in.resume)) {
            return reason::recurrent_pos_mismatch;
        }
    }

    if (in.limit != -1 && in.resume > in.limit) {
        return reason::beyond_request;
    }
    if (in.live_end != -1 && in.resume > in.live_end) {
        return reason::beyond_live_end;
    }

    switch (in.spec) {
        case spec_kind::none:
            break;
        case spec_kind::unsupported:
            return reason::spec_unsupported;
        case spec_kind::draft_kv_only:
        case spec_kind::impl_state:
        case spec_kind::mtp_carryover:
            if (in.has_draft_ctx && in.bytes_dft == 0) {
                return reason::empty_draft_state;
            }
            if (in.spec != spec_kind::draft_kv_only) {
                if (!in.spec_state_present) {
                    return reason::spec_state_missing;
                }
                if (!in.spec_state_valid) {
                    return reason::spec_state_invalid;
                }
            }
            break;
    }

    if (in.sj_kvarn_unreachable) {
        return reason::sj_kvarn_unreachable;
    }

    return reason::ok;
}

} // namespace pc_admit
