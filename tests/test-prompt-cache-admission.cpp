// --cache-admission rule (pure function, no model)
#include "prompt-cache-admission.h"

#include <cstdio>
#include <cstdlib>
#include <limits>

using pc_admit::reason;

static void expect(const pc_admit::admission_input & in, reason want, int line) {
    const reason got = pc_admit::check(in);
    if (got != want) {
        std::fprintf(stderr, "FAIL line %d: want %s, got %s\n", line, pc_admit::reason_str(want), pc_admit::reason_str(got));
        std::exit(1);
    }
}
#define EXPECT(in, want) expect(in, want, __LINE__)

// a valid hybrid checkpoint at resume 10000, live end 14154, with a draft context
static pc_admit::admission_input base_ckpt() {
    pc_admit::admission_input in;
    in.kind             = pc_admit::entry_kind::checkpoint;
    in.single_recurrent = true;
    in.n_tokens         = 10000;
    in.pos_min          = 9999;
    in.pos_max          = 9999;
    in.resume           = 10000;
    in.bytes_tgt        = 1000;
    in.bytes_dft        = 2000;
    in.has_draft_ctx    = true;
    in.limit            = 14000;
    in.live_end         = 14154;
    in.spec             = pc_admit::spec_kind::draft_kv_only;
    return in;
}

int main() {
    const int64_t I32 = std::numeric_limits<int32_t>::max();
    auto in = base_ckpt();
    EXPECT(in, reason::ok);

    in = base_ckpt(); in.multimodal = true;                 EXPECT(in, reason::multimodal);
    in = base_ckpt(); in.n_tokens = -1;                     EXPECT(in, reason::bad_positions);
    in = base_ckpt(); in.resume = I32 + 1;                  EXPECT(in, reason::bad_positions);
    in = base_ckpt(); in.pos_min = 10; in.pos_max = 9;      EXPECT(in, reason::bad_positions);
    in = base_ckpt(); in.n_tokens = 0; in.resume = 0;       EXPECT(in, reason::bad_positions);
    in = base_ckpt(); in.bytes_tgt = 0;                     EXPECT(in, reason::empty_target_state);
    in = base_ckpt(); in.pos_min = 9000;                    EXPECT(in, reason::recurrent_not_single);
    in = base_ckpt(); in.pos_min = in.pos_max = 9000;       EXPECT(in, reason::recurrent_pos_mismatch);
    in = base_ckpt(); in.resume = 9999;                     EXPECT(in, reason::recurrent_pos_mismatch);
    in = base_ckpt(); in.limit = 9999;                      EXPECT(in, reason::beyond_request);
    in = base_ckpt(); in.live_end = 9999;                   EXPECT(in, reason::beyond_live_end);
    in = base_ckpt(); in.bytes_dft = 0;                     EXPECT(in, reason::empty_draft_state);
    in = base_ckpt(); in.spec = pc_admit::spec_kind::unsupported;   EXPECT(in, reason::spec_unsupported);
    in = base_ckpt(); in.spec = pc_admit::spec_kind::mtp_carryover; EXPECT(in, reason::spec_state_missing);
    in.spec_state_present = true;                           EXPECT(in, reason::spec_state_invalid);
    in.spec_state_valid = true;                             EXPECT(in, reason::ok);
    in = base_ckpt(); in.sj_kvarn_unreachable = true;       EXPECT(in, reason::sj_kvarn_unreachable);

    // an attention-only target keeps a position range; no limits = not checked; no draft context = no draft bytes
    in = base_ckpt(); in.single_recurrent = false; in.pos_min = 0; in.limit = -1; in.live_end = -1;
    in.has_draft_ctx = false; in.bytes_dft = 0;             EXPECT(in, reason::ok);
    // without speculative decoding the draft side is not looked at
    in = base_ckpt(); in.spec = pc_admit::spec_kind::none; in.bytes_dft = 0; EXPECT(in, reason::ok);

    // prompt-cache entries (full sequence state, resumed at its end): no checkpoint positions, the server's spec mapping
    // (live state size SIZE_MAX = unsupported; live state or a stored blob = impl_state; a draft context = draft_kv_only)
    pc_admit::admission_input e;
    e.kind = pc_admit::entry_kind::prompt_state; e.n_tokens = e.resume = 4096; e.bytes_tgt = 1000;
    EXPECT(e, reason::ok);
    e.pos_min = 5; e.pos_max = 2;                           EXPECT(e, reason::ok); // positions are not checked for entries
    e.multimodal = true;                                    EXPECT(e, reason::multimodal);
    e.multimodal = false; e.bytes_tgt = 0;                  EXPECT(e, reason::empty_target_state);
    e.bytes_tgt = 1000; e.spec = pc_admit::spec_kind::draft_kv_only; e.has_draft_ctx = true;
    EXPECT(e, reason::empty_draft_state);
    e.bytes_dft = 10;                                       EXPECT(e, reason::ok);
    e.spec = pc_admit::spec_kind::impl_state;               EXPECT(e, reason::spec_state_missing);
    e.spec_state_present = e.spec_state_valid = true;       EXPECT(e, reason::ok);
    e.spec = pc_admit::spec_kind::unsupported;              EXPECT(e, reason::spec_unsupported);
    e.spec = pc_admit::spec_kind::none; e.n_tokens = e.resume = 0; EXPECT(e, reason::ok); // empty entry: never picked by load
    e.resume = I32 + 1;                                     EXPECT(e, reason::bad_positions);

    // every reason has a name
    for (int r = 0; r < (int) reason::count; r++) {
        if (pc_admit::reason_str((reason) r)[0] == 'u') {
            std::fprintf(stderr, "FAIL: reason %d has no name\n", r);
            return 1;
        }
    }
    std::printf("cache admission: OK\n");
    return 0;
}
