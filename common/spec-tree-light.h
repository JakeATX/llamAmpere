#pragma once

// TREELITE-b: light tree verification for block drafters, opt-in: LLAMA_SPEC_TREE_LIGHT=1.
//
// The tree verify of spec-tree.h (LLAMA_SPEC_TREE) puts every extra path on its own target sequence, which takes the
// verify decode out of the single-sequence small-batch kernels. The light tree stays inside them: the verify batch is
// the drafter's chain plus ONE leaf, the best alternative token at one draft depth, appended as the last row of the
// same sequence (llama_spec_leaf_set, src/llama-spec-leaf.h). When the target rejects the chain at that depth and
// commits the leaf's token, the next token is sampled from the leaf's row, one more token for the round.
//
// The leaf is picked from the drafter's candidates only, before the target is asked, and every committed token is
// drawn from the target's own sampler on a row whose context is the committed text, so the output distribution is
// the chain's. Sampled drafts only (temp > 0: the candidates come with the sampled draft layout).
//
// Unset or 0: off, no row is added and no code path changes. Ignored while LLAMA_SPEC_TREE is on.

#include "llama.h"
#include "spec-tree.h"

#include <cstddef>
#include <cstdint>

// LLAMA_SPEC_TREE_LIGHT=1 and LLAMA_SPEC_TREE off
bool common_spec_tree_light();

// either tree verify is on (the drafter keeps its per-depth candidates, committed tokens may wait for a re-decode)
bool common_spec_tree_any();

// most rows of a verify batch with a leaf, pending re-decode tokens included (LLAMA_SPEC_TREE_LIGHT_ROWS, default 8,
// 3..64): above it the round stays a plain chain. 8 = the widest batch of the small-batch target kernels
int32_t common_spec_tree_light_rows();

// expected extra tokens per round below which no leaf is added (LLAMA_SPEC_TREE_LIGHT_MIN, default 0.02)
float common_spec_tree_light_min();

// the chance that a drafted token is accepted, used to weigh the depths (LLAMA_SPEC_TREE_LIGHT_ACC, default 0.8)
float common_spec_tree_light_acc();

// LLAMA_SPEC_TREE_LIGHT_CHECK (test only, 0 = off):
//   1 = the server compares the logits of every winning leaf row with the logits the same token gets when the target
//       re-decodes it as a chain row in the next round, and logs the difference ([TREELITE-CHECK] lines);
//   2 = shadow: the leaf row is decoded and compared (against the next round's anchor row, the same token in the
//       same context) but never used, so the committed tokens are the chain's own, draw for draw;
//   3 = noise floor: no leaf row is armed; the last accepted chain token of a plain chain round is re-decoded in the
//       next round's different-size verify ubatch and compared, measuring kernel-route rounding across ubatch widths.
// The negative control of the comparison is LLAMA_SPEC_LEAF_NOFIX=1 (src/llama-spec-leaf.cpp): the leaf row then
// keeps a chain row's attention inputs, and the comparison must show it.
int32_t common_spec_tree_light_check();

struct common_spec_tree_light_cmp {
    double kld         = 0.0;   // KL(softmax(ref) || softmax(other)) in nats (INFINITY if n_nonfinite > 0 or n_finite == 0)
    float  dmax        = 0.0f;  // largest |ref[i] - other[i]| (INFINITY if n_nonfinite > 0 or n_finite == 0)
    bool   argmax_same = false; // true only when n_nonfinite == 0, n_finite > 0, and both finite argmax indices agree
    size_t n_finite    = 0;     // entries finite in both rows
    size_t n_nonfinite = 0;     // entries with NaN or +inf in either row, or finite in exactly one row (only both -inf is ignored)
};

// Compare ref (chain row) and other (leaf or re-decoded row) over n logits.
// Never hides NaN, +inf, or one-sided -inf: all are counted in n_nonfinite and yield INFINITY for kld and dmax.
common_spec_tree_light_cmp common_spec_tree_light_compare(const float * ref, const float * other, size_t n);

// KL(softmax(ref) || softmax(other)) over n logits, in nats (ref = chain row, other = leaf row).
// Returns INFINITY on any NaN, +inf, finite/non-finite mismatch, or when no entry is finite in both rows.
double common_spec_tree_light_kld(const float * ref, const float * other, size_t n);

// true iff logits is non-null, n > 0, and every entry is finite (no NaN or +/-inf).
bool common_spec_tree_light_logits_finite(const float * logits, size_t n);

struct common_spec_tree_leaf {
    int32_t     depth = -1;               // the leaf replaces chain[depth]; its parent is chain[depth - 1] (the anchor at 0)
    llama_token token = LLAMA_TOKEN_NULL;
    float       gain  = 0.0f;             // estimated chance that the leaf's row is used
};

// The leaf of a draft of n_depth tokens: over the depths, the candidate other than the chain's token with the largest
// acc^depth * (1 - acc) * p_alt / (1 - p_chain), i.e. the chain reaches the depth, is rejected there, and the target's
// token is the alternative (the drafter's own probabilities stand in for the target's). depth = -1: no leaf (no
// candidates, the marginals do not hold the chain, or the gain is under min_gain).
common_spec_tree_leaf common_spec_tree_light_pick(const common_spec_tree_marg & m, size_t n_depth, float acc, float min_gain);

struct common_sampler;

// the token after the leaf: sampled from the leaf's target row (batch index) and accepted into gsmpl
llama_token common_spec_tree_light_extend(struct common_sampler * gsmpl, struct llama_context * ctx, int32_t row);
