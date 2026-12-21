#pragma once

// TREE1SEQ (LLAMA_TREE1SEQ=1, with LLAMA_SPEC_TREE=<P> giving the extra paths): tree verify in ONE target sequence.
//
// The verify batch holds the tree as columns of the slot's own sequence: column 0 = the anchor (the last committed
// token), then every other node in depth-first pre-order with the drafter's chain as the first child at each depth, so
// the chain occupies columns 0..L exactly as a plain chain verify does and the extra branches follow it. A node's
// position is the anchor's position + its depth. Attention sees, inside the tree, only a node's ancestors and itself
// (ancestor bitmask, applied to the KQ mask by the library, see llama_tree1seq_set). Acceptance is an exact
// sample-and-walk: the target samples at a node's row, the walk moves to the child holding that token and stops when no
// child does; the tree is built from the drafter alone, so every emitted token is a draw of the target. After the walk
// the accepted path is compacted in place (llama_tree1seq_commit): its KV rows move to the cells of depths 1..k and
// every other tree cell is dropped, so nothing is re-decoded next round.
//
// Unset or 0: off, no code path changes.

#include "llama.h"

#include <cstdint>
#include <functional>
#include <random>
#include <utility>
#include <vector>

// LLAMA_TREE1SEQ=1 (default 0)
bool common_tree1seq_on();

// max tree columns per verify, anchor included (LLAMA_TREE1SEQ_COLS, default 16, 2..64)
int32_t common_tree1seq_cols();

struct common_tree1seq {
    std::vector<llama_token> tok;    // [col] token of the node (col 0: the anchor)
    std::vector<int32_t>     parent; // [col] parent column, -1 for col 0
    std::vector<int32_t>     depth;  // [col] depth, 0 for col 0
    std::vector<uint64_t>    anc;    // [col] bit j set: column j is this column or one of its ancestors
    std::vector<int32_t>     path_k; // [col] first path that holds this node: -1 = the chain, k = extra path k

    size_t size() const { return tok.size(); }

    // column of the child of col that holds token t, -1 if none
    int32_t child(int32_t col, llama_token t) const;
};

// anchor + chain (chain[i] at depth i + 1) + extra paths (path[i] at depth i + 1, priority order). A path whose new
// nodes do not fit in max_cols is skipped (a later path may still fit), so the kept set is prefix-closed.
common_tree1seq common_tree1seq_build(llama_token anchor, const std::vector<llama_token> & chain,
        const std::vector<std::vector<llama_token>> & paths, int32_t max_cols);

// column of each depth of a path (index 0 = the anchor's column 0, index i = path[i - 1]); stops at the first
// token not in the tree (the result is then shorter than path.size() + 1)
std::vector<int32_t> common_tree1seq_path_cols(const common_tree1seq & t, const std::vector<llama_token> & path);

// structural check: parent < col, depth = depth(parent) + 1, distinct sibling tokens, depth-first pre-order (every
// subtree is one contiguous column range), the chain first, ancestor bits consistent
bool common_tree1seq_valid(const common_tree1seq & t, size_t n_chain);

struct common_tree1seq_walk_result {
    std::vector<int32_t>     cols;   // columns whose node token was emitted (depth order); never col 0
    std::vector<llama_token> tokens; // emitted tokens, tokens.size() == cols.size() + 1 (the last one is not a kept node)
    bool stopped = false;            // stop(y) ended the walk on an emitted token
};

// Exact sample-and-walk from column c0. y0 = the target's token already sampled at c0 (LLAMA_TOKEN_NULL: sample it
// here). Emits y; if a child of the current column holds y and stop(y) is false, moves to it and samples there.
// sample(col) = the target's draw at that column's row (it must also accept the token into the sampler).
common_tree1seq_walk_result common_tree1seq_walk(const common_tree1seq & t, int32_t c0, llama_token y0,
        const std::function<llama_token(int32_t)> & sample, const std::function<bool(llama_token)> & stop);

// In-place compaction of an accepted root path: path_cols[d] = column of depth d (path_cols[0] == 0). Returns the
// (src column, dst slot = depth) moves with src != dst, in increasing dst order; applied in that order on a buffer
// indexed by column (or on KV cells base + column) they never overwrite a source still to be read, since a node at
// depth d sits at column >= d and columns rise along a path.
std::vector<std::pair<int32_t, int32_t>> common_tree1seq_compact_moves(const common_tree1seq & t,
        const std::vector<int32_t> & path_cols);

// Q4S-TREE (LLAMA_Q4S_TREE=1, default off; LLAMA_Q4S_TREE_LEAVES, default 2, clamped to 0..3):
// MTP multi-leaf single-sequence tree drafting from the drafter's own per-depth proposals q.
bool    common_q4s_tree_on();
int32_t common_q4s_tree_leaves();

struct common_q4s_tree_leaf_cand {
    llama_token tok   = LLAMA_TOKEN_NULL; // alternative candidate drawn without replacement from q^(j)
    int32_t     col   = -1;               // column index in common_tree1seq (> n_chain)
    int32_t     depth = -1;               // chain depth (0 or 1); parent column in tree equals depth
};

struct common_q4s_tree_plan {
    common_tree1seq tree;
    // per chain depth d (0 <= d < n_chain): leaves in draw order j = 1, 2, ... (chain token is j = 0 at col d + 1)
    std::vector<std::vector<common_q4s_tree_leaf_cand>> depth_leaves;
    int32_t n_leaves = 0;
};

// Build a 1-seq tree of chain + up to max_leaves alternative leaves at depths 0 and/or 1, chosen strictly from
// draft_q and already-drawn tokens before the target runs. Each leaf at depth d is drawn without replacement
// from draft_q[d] restricted to untried tokens. Returns n_leaves == 0 when no leaf can be attached.
common_q4s_tree_plan common_q4s_tree_build(
        llama_token anchor,
        const std::vector<llama_token> & chain,
        const std::vector<std::vector<llama_token_data>> & draft_q,
        int32_t max_leaves,
        int32_t max_cols,
        std::mt19937 & rng);

// Confidence-gated 2-child hybrid tree (LLAMA_NANO_HYBRID_TREE=1, default off):
//   q0(A) >= LLAMA_NANO_HT_HI (default 0.70) : 0 leaves -> plain 3-row M2 [root, A, A2]
//   LO <= q0(A) < HI                         : 1 depth-0 leaf B -> 4-row [root, A, A2, B]
//   q0(A) < LLAMA_NANO_HT_LO (default 0.45)  : depth-2 draft skipped + 1 depth-0 leaf B -> 3-row [root, A, B]
bool  common_nano_hybrid_tree_on();
float common_nano_hybrid_tree_hi();
float common_nano_hybrid_tree_lo();

common_q4s_tree_plan common_nano_hybrid_tree_build(
        llama_token anchor,
        const std::vector<llama_token> & chain,
        const std::vector<std::vector<llama_token_data>> & draft_q,
        int32_t max_cols,
        std::mt19937 & rng);
