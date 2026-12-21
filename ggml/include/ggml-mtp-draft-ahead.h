#pragma once

// Opt-in GPU Tail Speculative Draft-Ahead for single-block MTP drafters
// (LLAMA_MTP_DRAFT_AHEAD=1, default OFF).
//
// Shared host/device POD descriptors, env parser, exact acceptance/mask logic,
// and host-side precondition validation shared between CUDA kernels, runtime,
// and standalone CPU unit tests.

#include <stdint.h>

#ifdef __cplusplus
#include <algorithm>
#include <cstdlib>
#include <cstring>
#endif

#if defined(__CUDACC__) || defined(__HIPCC__)
#    define GGML_MTP_AHEAD_HD __host__ __device__ __forceinline__
#else
#    define GGML_MTP_AHEAD_HD static inline
#endif

#define GGML_MTP_AHEAD_MAX_DRAFT 8
#define GGML_MTP_AHEAD_MAX_ROWS  (GGML_MTP_AHEAD_MAX_DRAFT + 2)
#define GGML_MTP_AHEAD_PQ_MAX_K  64
#define GGML_MTP_AHEAD_PQ_MAX_Q  64

// Exact IEEE-754 binary16 bit patterns for 0.0 and -INFINITY.
#define GGML_MTP_AHEAD_F16_KEEP 0x0000u
#define GGML_MTP_AHEAD_F16_DROP 0xFC00u

// Compact POD parameters passed by value to k_mtp_ahead_prep (no host ring,
// no mutex, CUDA-graph safe).
struct ggml_mtp_ahead_params {
    int32_t base_pos;                            // committed KV length before verify (verify row 0 pos)
    int32_t n_draft;                             // D in [1..GGML_MTP_AHEAD_MAX_DRAFT]; verify has D + 1 rows
    int32_t n_kv;                                // padded KV columns of the draft-ahead attention mask
    int32_t n_embd;                              // hidden / embedding width (3072 on Nano)
    int32_t n_vocab;                             // vocab size for bounds clamping
    int32_t tok_0;                               // verify row 0 token (anchor of the verify round)
    int32_t draft_ids[GGML_MTP_AHEAD_MAX_DRAFT]; // draft tokens d_0 .. d_{D-1}
    int32_t scratch_cell;                        // private scratch cell for draft step 0 (base_pos + D + 1)
    int32_t has_embd_gather;                     // 1 if kernel gathers tok_embd -> dst_embd; 0 if GPU get_rows
    int32_t tok_embd_type;                       // ggml_type of tok_embd when has_embd_gather == 1
    int64_t tok_embd_nb1;                        // byte stride per row of tok_embd when has_embd_gather == 1
};

// Compact POD exact p/q verification payload uploaded once per draft-ahead launch
// when LLAMA_MTP_AHEAD_EXACT_PQ=1 (default OFF). Carries the draft proposal distributions q[0..D-1]
// and D+1 sequential uniform [0, 1) draws peeked non-destructively from the host p/q RNG so
// k_mtp_ahead_prep computes the exact lossless p/q accepted_count and next_anchor_token on GPU.
struct ggml_mtp_ahead_pq_input {
    int32_t enabled;                                              // 1 if exact p/q active for this launch
    int32_t p_k;                                                  // target p candidate count per row (1..GGML_MTP_AHEAD_PQ_MAX_K)
    int32_t q_len[GGML_MTP_AHEAD_MAX_DRAFT];                      // draft q candidate count per draft pos (0..GGML_MTP_AHEAD_PQ_MAX_Q)
    double  u_draws[GGML_MTP_AHEAD_MAX_DRAFT + 1];                // D+1 sequential uniform [0, 1) draws peeked from host pq_rng
    int32_t q_ids[GGML_MTP_AHEAD_MAX_DRAFT][GGML_MTP_AHEAD_PQ_MAX_Q];
    float   q_probs[GGML_MTP_AHEAD_MAX_DRAFT][GGML_MTP_AHEAD_PQ_MAX_Q];
};

// Device-computed draft-ahead metadata written by k_mtp_ahead_prep and mirrored
// asynchronously into pinned host memory for zero-stall host precondition checks.
struct ggml_mtp_ahead_meta {
    int32_t valid;                                    // 1 if prep succeeded, 0 otherwise
    int32_t accepted_count;                           // k in [0..n_draft]
    int32_t next_anchor_token;                        // s_k = d_verify_ids[k]
    int32_t draft_pos;                                // base_pos + k + 1
    int32_t kv_len;                                   // base_pos + k + 1 (committed + accepted catch-up cells)
    int32_t base_pos;                                 // echo of params.base_pos
    int32_t n_draft;                                  // echo of params.n_draft
    int32_t scratch_cell;                             // echo of params.scratch_cell
    int32_t verify_ids[GGML_MTP_AHEAD_MAX_DRAFT + 1]; // echo of s_0 .. s_D
    int32_t reserved[7];                              // pad to 128 bytes
};

enum ggml_mtp_ahead_miss_reason {
    GGML_MTP_AHEAD_HIT                  = 0,
    GGML_MTP_AHEAD_MISS_NOT_ARMED       = 1,
    GGML_MTP_AHEAD_MISS_MULTI_SLOT      = 2,
    GGML_MTP_AHEAD_MISS_SLOT_MISMATCH   = 3,
    GGML_MTP_AHEAD_MISS_STOP_OR_EOS     = 4,
    GGML_MTP_AHEAD_MISS_PREFILL_INT     = 5,
    GGML_MTP_AHEAD_MISS_GRAMMAR_MASK    = 6,
    GGML_MTP_AHEAD_MISS_VOCAB_CHANGE    = 7,
    GGML_MTP_AHEAD_MISS_KV_DRIFT        = 8,
    GGML_MTP_AHEAD_MISS_ACCEPT_MISMATCH = 9,
    GGML_MTP_AHEAD_MISS_ANCHOR_MISMATCH = 10,
    GGML_MTP_AHEAD_MISS_POS_MISMATCH    = 11,
    GGML_MTP_AHEAD_MISS_ZERO_CAP        = 12,
    GGML_MTP_AHEAD_MISS_INVALID_META    = 13,
    GGML_MTP_AHEAD_MISS_COUNT           = 14,
};

struct ggml_mtp_ahead_precond {
    bool    armed;
    bool    single_slot;
    int32_t armed_seq_id;
    int32_t active_seq_id;
    bool    stopped_or_eos;
    bool    prefill_interrupted;
    bool    grammar_or_mask_changed;
    bool    vocab_or_sampler_changed;
    bool    kv_can_commit;
    int32_t n_cap;
    int32_t actual_accepted;
    int32_t actual_anchor;
    int32_t actual_draft_pos;
    int32_t expected_base_pos;
};

#ifdef __cplusplus

// Strict env parser: default OFF, enabled iff exact string "1".
static inline bool ggml_mtp_draft_ahead_parse_env(const char * env) {
    return env != nullptr && std::strcmp(env, "1") == 0;
}

static inline bool ggml_mtp_draft_ahead_enabled() {
    static const bool on = ggml_mtp_draft_ahead_parse_env(std::getenv("LLAMA_MTP_DRAFT_AHEAD"));
    return on;
}

// Strict env parser for exact p/q GPU draft-ahead acceptance (default OFF, enabled iff exact "1").
static inline bool ggml_mtp_ahead_exact_pq_parse_env(const char * env) {
    return env != nullptr && std::strcmp(env, "1") == 0;
}

static inline bool ggml_mtp_ahead_exact_pq_enabled() {
    static const bool on = ggml_mtp_ahead_exact_pq_parse_env(std::getenv("LLAMA_MTP_AHEAD_EXACT_PQ"));
    return on;
}

static inline const char * ggml_mtp_ahead_miss_reason_str(int32_t reason) {
    switch (reason) {
        case GGML_MTP_AHEAD_HIT:                  return "hit";
        case GGML_MTP_AHEAD_MISS_NOT_ARMED:       return "not_armed";
        case GGML_MTP_AHEAD_MISS_MULTI_SLOT:      return "multi_slot";
        case GGML_MTP_AHEAD_MISS_SLOT_MISMATCH:   return "slot_mismatch";
        case GGML_MTP_AHEAD_MISS_STOP_OR_EOS:     return "stop_or_eos";
        case GGML_MTP_AHEAD_MISS_PREFILL_INT:     return "prefill_interrupted";
        case GGML_MTP_AHEAD_MISS_GRAMMAR_MASK:    return "grammar_or_mask";
        case GGML_MTP_AHEAD_MISS_VOCAB_CHANGE:    return "vocab_or_sampler";
        case GGML_MTP_AHEAD_MISS_KV_DRIFT:        return "kv_drift";
        case GGML_MTP_AHEAD_MISS_ACCEPT_MISMATCH: return "accept_mismatch";
        case GGML_MTP_AHEAD_MISS_ANCHOR_MISMATCH: return "anchor_mismatch";
        case GGML_MTP_AHEAD_MISS_POS_MISMATCH:    return "pos_mismatch";
        case GGML_MTP_AHEAD_MISS_ZERO_CAP:        return "zero_cap";
        case GGML_MTP_AHEAD_MISS_INVALID_META:    return "invalid_meta";
        default:                                  return "other";
    }
}

// Compute exact prefix acceptance count k in [0..n_draft] and next anchor token s_k
// from GPU-verified token IDs verify_ids[0..n_draft] and draft_ids[0..n_draft-1].
// Clamps out-of-range tokens to 0 so downstream embedding gathers never OOB-read.
GGML_MTP_AHEAD_HD bool ggml_mtp_ahead_compute_accept(
        const int32_t * verify_ids,
        const int32_t * draft_ids,
        int32_t         n_draft,
        int32_t         n_vocab,
        int32_t &       out_acc,
        int32_t &       out_anchor) {
    if (n_draft < 1 || n_draft > GGML_MTP_AHEAD_MAX_DRAFT || n_vocab <= 0) {
        out_acc    = 0;
        out_anchor = 0;
        return false;
    }
    int32_t acc = 0;
    while (acc < n_draft && verify_ids[acc] == draft_ids[acc]) {
        ++acc;
    }
    int32_t anchor = verify_ids[acc];
    const bool ok = (anchor >= 0 && anchor < n_vocab);
    if (!ok) {
        anchor = 0;
    }
    out_acc    = acc;
    out_anchor = anchor;
    return ok;
}

GGML_MTP_AHEAD_HD double ggml_mtp_ahead_q_of(
        const int32_t * q_ids,
        const float *   q_probs,
        int32_t         q_len,
        int32_t         tok_id) {
    for (int32_t j = 0; j < q_len; ++j) {
        if (q_ids[j] == tok_id) {
            return (double) q_probs[j];
        }
    }
    return 0.0;
}

// Exact lossless p/q speculative verification on device (mirrors common_sampler_verify_pq_impl
// with beat=false, weighted=false in IEEE-754 double). Consumes sequential draws from u_draws[0..n_draft]
// in exact host order; host ggml_mtp_ahead_check_hit remains the authoritative final gate.
GGML_MTP_AHEAD_HD bool ggml_mtp_ahead_compute_accept_pq(
        const int32_t * verify_ids,
        const float *   p_probs,
        const int32_t * p_cands,
        int32_t         p_k,
        const int32_t * draft_ids,
        const int32_t * q_len,
        const int32_t * q_ids_flat,
        const float *   q_probs_flat,
        const double *  u_draws,
        int32_t         n_draft,
        int32_t         n_vocab,
        int32_t &       out_acc,
        int32_t &       out_anchor) {
    if (n_draft < 1 || n_draft > GGML_MTP_AHEAD_MAX_DRAFT || n_vocab <= 0 ||
            !verify_ids || !draft_ids || !p_probs || !p_cands || !q_len || !q_ids_flat || !q_probs_flat || !u_draws ||
            p_k <= 0 || p_k > GGML_MTP_AHEAD_PQ_MAX_K) {
        return ggml_mtp_ahead_compute_accept(verify_ids, draft_ids, n_draft, n_vocab, out_acc, out_anchor);
    }

    int32_t draw_idx = 0;
    int32_t acc      = 0;
    int32_t anchor   = 0;
    bool    stopped  = false;

    for (int32_t i = 0; i < n_draft; ++i) {
        const int32_t d = draft_ids[i];
        const int32_t x = verify_ids[i];
        const int32_t qn = q_len[i];

        if (qn <= 0 || qn > GGML_MTP_AHEAD_PQ_MAX_Q) {
            // Empty draft distribution falls back to id-match for this position (matching host !have_q).
            if (x == d) {
                ++acc;
                continue;
            }
            anchor  = x;
            stopped = true;
            break;
        }

        const float *   p_pr_row = p_probs      + (int64_t) i * p_k;
        const int32_t * p_id_row = p_cands      + (int64_t) i * p_k;
        const int32_t * q_id_row = q_ids_flat   + (int64_t) i * GGML_MTP_AHEAD_PQ_MAX_Q;
        const float *   q_pr_row = q_probs_flat + (int64_t) i * GGML_MTP_AHEAD_PQ_MAX_Q;

        bool   found_x = false;
        double p_d = 0.0;
        double q_d = 0.0;
        for (int32_t k = 0; k < p_k; ++k) {
            if (p_id_row[k] == x) {
                found_x = true;
            }
            if (p_id_row[k] == d) {
                p_d = (double) p_pr_row[k];
                q_d = ggml_mtp_ahead_q_of(q_id_row, q_pr_row, qn, d);
            }
        }
        if (!found_x) {
            // Mirrors host sampled_backend_has_probs requiring cur_p.selected >= 0; falls back to id-match.
            if (x == d) {
                ++acc;
                continue;
            }
            anchor  = x;
            stopped = true;
            break;
        }

        bool accepted = (x == d);
        if (!accepted && p_d > 0.0 && q_d > 0.0 && p_d < 1.0) {
            const double ratio = p_d / q_d;
            const double a     = ratio < 1.0 ? ratio : 1.0;
            const double r     = (a - p_d) / (1.0 - p_d);
            if (r > 0.0) {
                const double u = (draw_idx <= n_draft) ? u_draws[draw_idx++] : 1.0;
                if (u < r) {
                    accepted = true;
                }
            }
        }

        if (accepted) {
            ++acc;
            continue;
        }

        // Rejected: sample replacement token from normalized residual (p - q)_+.
        double total = 0.0;
        for (int32_t k = 0; k < p_k; ++k) {
            const double pk   = (double) p_pr_row[k];
            const double qk   = ggml_mtp_ahead_q_of(q_id_row, q_pr_row, qn, p_id_row[k]);
            const double mass = pk > qk ? (pk - qk) : 0.0;
            total += mass;
        }

        int32_t repl = x;
        if (total > 0.0) {
            const double u      = (draw_idx <= n_draft) ? u_draws[draw_idx++] : 0.0;
            const double target = u * total;
            double run = 0.0;
            for (int32_t k = 0; k < p_k; ++k) {
                const double pk   = (double) p_pr_row[k];
                const double qk   = ggml_mtp_ahead_q_of(q_id_row, q_pr_row, qn, p_id_row[k]);
                const double mass = pk > qk ? (pk - qk) : 0.0;
                run += mass;
                if (run >= target) {
                    repl = p_id_row[k];
                    break;
                }
            }
        }
        anchor  = repl;
        stopped = true;
        break;
    }

    if (!stopped) {
        anchor = verify_ids[n_draft];
    }

    const bool ok = (anchor >= 0 && anchor < n_vocab);
    if (!ok) {
        anchor = 0;
    }
    out_acc    = acc;
    out_anchor = anchor;
    return ok;
}

// Exact visibility predicate for row `row` in [0..n_draft+1] and KV column `col` in [0..n_kv):
//   - Catch-up rows r in [0..n_draft]: causal over [0 .. base_pos + r].
//   - Draft-ahead row r == n_draft + 1: committed + accepted prefix [0 .. base_pos + accepted_count]
//     PLUS its own private scratch cell `scratch_cell` (base_pos + n_draft + 1).
//     Rejected catch-up cells (base_pos + accepted_count + 1 .. base_pos + n_draft) are masked out.
GGML_MTP_AHEAD_HD bool ggml_mtp_ahead_mask_visible(
        int32_t row,
        int32_t col,
        int32_t base_pos,
        int32_t n_draft,
        int32_t accepted_count,
        int32_t scratch_cell) {
    if (col < 0 || row < 0 || row > n_draft + 1) {
        return false;
    }
    if (row <= n_draft) {
        return col <= base_pos + row;
    }
    return (col <= base_pos + accepted_count) || (col == scratch_cell);
}

#ifndef __CUDA_ARCH__
// Host bit-exact F16 mask fill matching k_mtp_ahead_fill_mask (for CPU reference & unit tests).
static inline void ggml_mtp_ahead_fill_mask_host_f16(
        uint16_t * dst,
        int32_t    n_kv,
        int32_t    base_pos,
        int32_t    n_draft,
        int32_t    accepted_count,
        int32_t    scratch_cell) {
    const int32_t n_rows = n_draft + 2;
    for (int32_t r = 0; r < n_rows; ++r) {
        uint16_t * row_dst = dst + (size_t) r * (size_t) n_kv;
        for (int32_t c = 0; c < n_kv; ++c) {
            row_dst[c] = ggml_mtp_ahead_mask_visible(r, c, base_pos, n_draft, accepted_count, scratch_cell)
                    ? (uint16_t) GGML_MTP_AHEAD_F16_KEEP
                    : (uint16_t) GGML_MTP_AHEAD_F16_DROP;
        }
    }
}

// Host-side precondition gate evaluated on the next cycle before consuming draft-ahead scratch.
static inline ggml_mtp_ahead_miss_reason ggml_mtp_ahead_check_hit(
        const ggml_mtp_ahead_precond & pc,
        const ggml_mtp_ahead_meta &    meta) {
    if (!pc.armed) {
        return GGML_MTP_AHEAD_MISS_NOT_ARMED;
    }
    if (!pc.single_slot) {
        return GGML_MTP_AHEAD_MISS_MULTI_SLOT;
    }
    if (pc.armed_seq_id != pc.active_seq_id) {
        return GGML_MTP_AHEAD_MISS_SLOT_MISMATCH;
    }
    if (pc.stopped_or_eos) {
        return GGML_MTP_AHEAD_MISS_STOP_OR_EOS;
    }
    if (pc.prefill_interrupted) {
        return GGML_MTP_AHEAD_MISS_PREFILL_INT;
    }
    if (pc.grammar_or_mask_changed) {
        return GGML_MTP_AHEAD_MISS_GRAMMAR_MASK;
    }
    if (pc.vocab_or_sampler_changed) {
        return GGML_MTP_AHEAD_MISS_VOCAB_CHANGE;
    }
    if (pc.n_cap < 1) {
        return GGML_MTP_AHEAD_MISS_ZERO_CAP;
    }
    if (meta.valid != 1 || meta.base_pos != pc.expected_base_pos ||
            meta.n_draft < 1 || meta.n_draft > GGML_MTP_AHEAD_MAX_DRAFT ||
            meta.accepted_count < 0 || meta.accepted_count > meta.n_draft ||
            meta.draft_pos != meta.base_pos + meta.accepted_count + 1 ||
            meta.kv_len != meta.draft_pos) {
        return GGML_MTP_AHEAD_MISS_INVALID_META;
    }
    if (!pc.kv_can_commit) {
        return GGML_MTP_AHEAD_MISS_KV_DRIFT;
    }
    if (meta.accepted_count != pc.actual_accepted) {
        return GGML_MTP_AHEAD_MISS_ACCEPT_MISMATCH;
    }
    if (meta.next_anchor_token != pc.actual_anchor) {
        return GGML_MTP_AHEAD_MISS_ANCHOR_MISMATCH;
    }
    if (meta.draft_pos != pc.actual_draft_pos) {
        return GGML_MTP_AHEAD_MISS_POS_MISMATCH;
    }
    return GGML_MTP_AHEAD_HIT;
}
#endif // !__CUDA_ARCH__

#endif // __cplusplus
