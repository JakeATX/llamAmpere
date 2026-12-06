#pragma once

// HOSTKV08-INK: one host-to-device byte budget per decode round, shared by the copies that are queued ahead of need.
//
// Two speculative issuers put copies on the card's one copy engine: the LSA stage-ahead copy (record pages of the next
// LSA layer) and the MoE expert prefetch (experts the next layer is predicted to route to). Nothing arbitrated between
// them or against the copies a step cannot run without (expert misses). With GGML_H2D_BUDGET_MIB=<MiB per round> > 0
// (default 0 = off: every call below grants everything and counts nothing) each round has that many bytes:
//   - demand copies (misses) are never refused; the bytes of the previous round's demand come off this round's budget,
//   - the rest is split GGML_H2D_BUDGET_LSA_PCT (default 50) percent to the LSA class and the remainder to the expert
//     class; a class may also use what the other class left unused in the previous round,
//   - the two classes together never exceed the round's remainder.
// A refused copy is only a copy not made ahead: the reader takes its normal miss path. Outputs do not change.

#include "ggml.h"

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

enum ggml_h2d_class {
    GGML_H2D_CLASS_LSA_AHEAD       = 0,
    GGML_H2D_CLASS_EXPERT_PREFETCH = 1,
    GGML_H2D_CLASS_COUNT           = 2,
};

// true when a budget is set (GGML_H2D_BUDGET_MIB > 0, or ggml_h2d_budget_configure with total_bytes > 0)
GGML_API bool ggml_h2d_budget_on(void);

// start of a decode round (one llama_decode graph submit); no-op when off
GGML_API void ggml_h2d_budget_round(void);

// ask for `want` bytes in whole units of `unit` bytes (unit 0 counts as 1); returns the bytes granted (a multiple of
// unit, at most want). Off: returns want.
GGML_API size_t ggml_h2d_budget_take(enum ggml_h2d_class cls, size_t want, size_t unit);

// account `bytes` of demand copies (never refused)
GGML_API void ggml_h2d_budget_demand(size_t bytes);

// explicit setup, replaces the environment values (tests; total_bytes 0 = off). lsa_pct is clamped to 0..100.
GGML_API void ggml_h2d_budget_configure(size_t total_bytes, int lsa_pct);

struct ggml_h2d_budget_stats {
    uint64_t rounds;
    uint64_t demand_bytes;
    uint64_t granted_bytes[GGML_H2D_CLASS_COUNT];
    uint64_t refused_bytes[GGML_H2D_CLASS_COUNT];
};
GGML_API void ggml_h2d_budget_get_stats(struct ggml_h2d_budget_stats * out);

// one log line with the totals (nothing when off or no round ran)
GGML_API void ggml_h2d_budget_log(void);

#ifdef __cplusplus
}
#endif
