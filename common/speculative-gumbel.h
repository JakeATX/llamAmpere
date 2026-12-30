#pragma once

// Shared position-keyed deterministic Gumbel-max sampling for speculative decoding.
//
// Both the drafter (proposal slot i at output position pos + i) and the target verifier
// (verify row i at output position pos + i) draw Standard Gumbel(0, 1) noise from the
// exact same counter-based Philox-4x32-10 PRNG keyed by (seed, output_pos, domain) and
// indexed by token_id:
//
//   token = argmax_k ( shaped_logit[k] + G(seed, pos, domain, k) )
//
// Properties:
//   1. Unbiased marginal distribution: for every output position n, {G(..., k)}_k are
//      i.i.d. Standard Gumbel(0, 1) variates independent of prior tokens and draft history,
//      so argmax_k (logit_k + G_k) follows softmax(logits) exactly at any temperature T > 0.
//   2. Token-exact plain vs speculative identity: with batch-invariant target logits and
//      exact id-match verification (accept longest prefix where draft[i] == target_draw[i],
//      plus target bonus draw), speculative decoding emits the exact same token sequence as
//      plain decoding with the same seed, even at T = 1.0.
//   3. Coupled drafter acceptance: because the drafter uses the identical position-keyed
//      Gumbel field at each slot, identical draft and target distributions achieve 100%
//      acceptance at T > 0, and close distributions remain strongly coupled.
//   4. Exact CPU / CUDA PRNG parity: uses the exact Philox-4x32-10 round function and
//      float32 unit/log1pf mapping shared with GGML_OP_GUMBEL_SAMPLE (ggml-gumbel-rng.h).

#include "llama.h"

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <vector>

struct common_spec_gumbel_key {
    uint32_t k0 = 0;
    uint32_t k1 = 0;
};

struct common_spec_gumbel_u4 {
    uint32_t v[4];
};

inline uint64_t common_spec_gumbel_splitmix64(uint64_t z) {
    z += 0x9E3779B97F4A7C15ULL;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

// Deterministically derive a 64-bit Philox key (k0, k1) from (seed, output_pos, domain).
// Adjacent seeds, adjacent output positions, and distinct domains are fully decorrelated.
inline common_spec_gumbel_key common_spec_gumbel_make_key(
        uint64_t seed, uint64_t pos, uint32_t domain = 0) {
    const uint64_t h0 = common_spec_gumbel_splitmix64(seed ^ 0x632BE59BD9B4E019ULL);
    const uint64_t h1 = common_spec_gumbel_splitmix64(pos + 0x8CB92BA72F3D8DD7ULL);
    const uint64_t h2 = common_spec_gumbel_splitmix64(((uint64_t) domain << 32) ^ 0xD1342543DE82EF95ULL);
    const uint64_t key = common_spec_gumbel_splitmix64(h0 ^ (h1 * 0x9E3779B97F4A7C15ULL) ^ h2);
    return { (uint32_t) (key & 0xFFFFFFFFu), (uint32_t) (key >> 32) };
}

inline uint32_t common_spec_gumbel_mulhilo(uint32_t a, uint32_t b, uint32_t * hi) {
    const uint64_t p = (uint64_t) a * (uint64_t) b;
    *hi = (uint32_t) (p >> 32);
    return (uint32_t) p;
}

// 10-round Philox-4x32 counter-based PRNG (matches ggml_gumbel_philox bit-for-bit).
inline common_spec_gumbel_u4 common_spec_gumbel_philox(uint32_t c0, uint32_t key0, uint32_t key1) {
    uint32_t x0 = c0, x1 = 0, x2 = 0, x3 = 0;
    uint32_t k0 = key0, k1 = key1;
    for (int r = 0; r < 10; ++r) {
        uint32_t hi0 = 0, hi1 = 0;
        const uint32_t lo0 = common_spec_gumbel_mulhilo(0xD2511F53u, x0, &hi0);
        const uint32_t lo1 = common_spec_gumbel_mulhilo(0xCD9E8D57u, x2, &hi1);
        const uint32_t n0 = hi1 ^ x1 ^ k0;
        const uint32_t n1 = lo1;
        const uint32_t n2 = hi0 ^ x3 ^ k1;
        const uint32_t n3 = lo0;
        x0 = n0; x1 = n1; x2 = n2; x3 = n3;
        k0 += 0x9E3779B9u;
        k1 += 0xBB67AE85u;
    }
    return { { x0, x1, x2, x3 } };
}

// Open-interval uniform u in [2^-24, 1 - 2^-24], exact in IEEE-754 float32 (matches ggml_gumbel_unit).
inline float common_spec_gumbel_unit(uint32_t bits) {
    return ((float) (bits >> 9) + 0.5f) * (1.0f / 8388608.0f);
}

// Standard Gumbel(0, 1) noise -log(-log(u)) via log1pf for accuracy near u -> 1 (matches ggml_gumbel_noise).
inline float common_spec_gumbel_noise(uint32_t bits) {
    const float w = 1.0f - common_spec_gumbel_unit(bits);
    return -logf(-log1pf(-w));
}

// Position- and token-keyed Gumbel noise G(seed, pos, domain, token_id).
inline float common_spec_gumbel_noise_at(
        uint64_t seed, uint64_t pos, int32_t token_id, uint32_t domain = 0) {
    const common_spec_gumbel_key key = common_spec_gumbel_make_key(seed, pos, domain);
    const uint32_t tid = (uint32_t) token_id;
    const common_spec_gumbel_u4 u = common_spec_gumbel_philox(tid >> 2, key.k0, key.k1);
    return common_spec_gumbel_noise(u.v[tid & 3u]);
}

// Select winning candidate index from `cur_p` under position-keyed Philox Gumbel-max.
// Scores are accumulated in FP64 so large-scale logits do not swamp Gumbel noise.
// Ties break deterministically by lowest token_id, so candidate ordering never affects the draw.
// Also populates normalized softmax probabilities in `cur_p->data[i].p` and sets `cur_p->selected`.
inline int64_t common_spec_gumbel_select(
        llama_token_data_array * cur_p,
        uint64_t seed,
        uint64_t pos,
        uint32_t domain = 0) {
    if (cur_p == nullptr || cur_p->size == 0) {
        if (cur_p != nullptr) {
            cur_p->selected = -1;
        }
        return -1;
    }

    const common_spec_gumbel_key key = common_spec_gumbel_make_key(seed, pos, domain);

    int64_t best_idx   = -1;
    int32_t best_id    = 0x7fffffff;
    double  best_score = -INFINITY;
    float   max_logit  = -INFINITY;

    // Cache last Philox 4-lane block for fast sequential token-id scans.
    uint32_t cached_blk = 0xFFFFFFFFu;
    common_spec_gumbel_u4 cached_u = { { 0, 0, 0, 0 } };

    for (size_t i = 0; i < cur_p->size; ++i) {
        const float logit = cur_p->data[i].logit;
        if (!std::isfinite(logit)) {
            continue;
        }
        if (logit > max_logit) {
            max_logit = logit;
        }
        const int32_t  id  = cur_p->data[i].id;
        const uint32_t uid = (uint32_t) id;
        const uint32_t blk = uid >> 2;
        if (blk != cached_blk) {
            cached_u   = common_spec_gumbel_philox(blk, key.k0, key.k1);
            cached_blk = blk;
        }
        const double score = (double) logit + (double) common_spec_gumbel_noise(cached_u.v[uid & 3u]);
        if (score > best_score || (score == best_score && id < best_id)) {
            best_score = score;
            best_id    = id;
            best_idx   = (int64_t) i;
        }
    }

    if (best_idx < 0) {
        best_idx = 0;
    }
    cur_p->selected = best_idx;

    if (std::isfinite(max_logit)) {
        double sum = 0.0;
        for (size_t i = 0; i < cur_p->size; ++i) {
            const float logit = cur_p->data[i].logit;
            const float p = std::isfinite(logit) ? std::exp(logit - max_logit) : 0.0f;
            cur_p->data[i].p = p;
            sum += (double) p;
        }
        if (sum > 0.0) {
            for (size_t i = 0; i < cur_p->size; ++i) {
                cur_p->data[i].p = (float) ((double) cur_p->data[i].p / sum);
            }
        }
    }

    return best_idx;
}

// Coupled Gumbel-max chain verification oracle.
// Given n_draft + 1 shaped target candidate arrays (at output positions base_pos .. base_pos + n_draft)
// and n_draft draft proposals, emits the longest prefix where draft[i] == target_draw[i] plus the
// target's mismatch or bonus token. A stop/EOG token ends the emitted sequence immediately.
inline std::vector<llama_token> common_spec_gumbel_verify_chain(
        std::vector<llama_token_data_array> & tgt_rows,
        const std::vector<llama_token> & draft,
        uint64_t seed,
        uint64_t base_pos,
        uint32_t domain = 0,
        const std::function<bool(llama_token)> & is_stop = {}) {
    std::vector<llama_token> committed;
    const size_t n_draft = draft.size();
    if (tgt_rows.size() < n_draft + 1) {
        return committed;
    }
    committed.reserve(n_draft + 1);

    size_t i = 0;
    for (; i < n_draft; ++i) {
        const int64_t idx = common_spec_gumbel_select(&tgt_rows[i], seed, base_pos + i, domain);
        const llama_token tgt_tok = idx >= 0 ? tgt_rows[i].data[idx].id : 0;
        committed.push_back(tgt_tok);
        const bool stopped = is_stop && is_stop(tgt_tok);
        if (tgt_tok != draft[i] || stopped) {
            break;
        }
    }

    if (i == n_draft) {
        const int64_t idx = common_spec_gumbel_select(&tgt_rows[n_draft], seed, base_pos + n_draft, domain);
        const llama_token bonus = idx >= 0 ? tgt_rows[n_draft].data[idx].id : 0;
        committed.push_back(bonus);
    }

    return committed;
}

// Opt-in runtime switch: LLAMA_SPEC_SHARED_GUMBEL=1 (default off).
inline bool common_spec_gumbel_env_enabled() {
    static const bool on = [] {
        const char * e = std::getenv("LLAMA_SPEC_SHARED_GUMBEL");
        return e != nullptr && (std::strcmp(e, "1") == 0 || std::strcmp(e, "on") == 0 || std::strcmp(e, "true") == 0);
    }();
    return on;
}
