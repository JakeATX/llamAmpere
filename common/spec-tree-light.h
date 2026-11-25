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
//       same context) but never used, so the committed tokens are the chain's own, draw for draw.
// The negative control of the comparison is LLAMA_SPEC_LEAF_NOFIX=1 (src/llama-spec-leaf.cpp): the leaf row then
// keeps a chain row's attention inputs, and the comparison must show it.
int32_t common_spec_tree_light_check();

// KL(softmax(ref) || softmax(other)) over n logits, in nats (the check's measure: ref = the chain row, other = the
// leaf row). An entry that is not finite in either row is left out of both distributions.
double common_spec_tree_light_kld(const float * ref, const float * other, size_t n);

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
