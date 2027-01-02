#pragma once
// XTREE: exact tree speculation for lattice drafters (DFlash2 / DSpine), opt-in: --spec-tree or LLAMA_SPEC_XTREE=1.
//
// The drafter's lattice gives, for every draft position, k candidate tokens and their scores given each candidate of
// the previous position. From it a tree of up to 32 verify rows (anchor included) is grown best-first by the
// estimated chance that each node is reached. A node has
//   - at most one DRAWN child: a token drawn from the node's proposal q (stored on the node), verified by the standard
//     rejection rule: accept with min(1, p/q), else emit a draw of the residual norm(max(0, p - q));
//   - any number of FIXED children (best residual-mass lattice candidates, and a prompt-match candidate: the token
//     that followed the longest earlier match of the current path in the history). A fixed child never changes what
//     is emitted at its parent; the walk only continues into it when the token already emitted equals it.
// Every decision that adds a row (and so every draw) is made before the draw and reads only the lattice, the draws
// already made and statistics of earlier rounds, never the token about to be drawn. So each emitted token is an exact
// draw of the target distribution p (temp, top_k, top_p, min_p included: p is the target sampler's own law).
//
// The tree goes to the target in one sequence (TREE1SEQ layout: column 0 = anchor, the drawn chain = columns 1..L,
// the rest in depth-first pre-order) with a real ancestor mask.
//
// q calibration (LLAMA_SPEC_XTREE_CAL, default on with the tree): q = softmax(scores / (temp * ts_d)) restricted to the
// request's nucleus of the drafter's own law and trimmed below trim_d * max(q), renormalized. (ts_d, trim_d) per depth
// bucket are picked online by the observed mean acceptance sum_x min(p(x), q(x)) on the nodes the target verified in
// earlier rounds (a grid, argmax with a prior). The same q is used for the draw and for the rejection test.
//
// Unset or 0: off, nothing changes.
//
// Noise-coupled mode (LLAMA_SPEC_COUPLED_GUMBEL=1, with or without the tree): the target's draw at output index n is
// argmax(logit / temp + G(seed, n, id)) with a keyed G (sampling-hash.h), so the drafter can read the noise before the
// target runs. Every lattice candidate is scored by its log-probability plus that noise, the tree is grown best-first on
// those scores with nothing drawn (no RNG, no q), and a node is accepted when the target emits its token.
//
// LLAMA_SPEC_WIDE64=1 (default off, see spec-xtree-planner.h): up to 64 rows in 4-row steps, sized by the wide step
// cost model (verify bucket + draft + per-row attention past the free rows) at the best prefix over all larger sizes.

#include "llama.h"
#include "spec-tree1seq.h"
#include "spec-xtree-planner.h"

#include <cstdint>
#include <functional>
#include <memory>
#include <random>
#include <unordered_map>
#include <vector>

struct common_lattice_cost;

// LLAMA_SPEC_XTREE=1 (or common_spec_xtree_force(true) from --spec-tree)
bool common_spec_xtree_on();
void common_spec_xtree_force(bool on);
// Multi-user XTREE (2..3 concurrent users default ON when XTREE is enabled; 4+ users opt-in via LLAMA_SPEC_XTREE_MU=1 or LLAMA_SPEC_XTREE_MU_MAX_USERS; kill switches: LLAMA_SPEC_XTREE_MU=0 or LLAMA_DEFAULTS=legacy)
bool common_spec_xtree_mu_on();
int32_t common_spec_xtree_mu_max_users();
// Uniform per-user verify row budget for multi-user XTREE rounds:
// 2..4 users fit the N <= 16 budget (2u -> 8, 3u -> 5, 4u -> 4);
// 5+ users use the M=40 cap when common_spec_mu_fair_on() (5u -> 8, 6u -> 6, 7u -> 5, 8u -> 5);
// override via LLAMA_SPEC_XTREE_MU_ROWS (4..32, e.g. 8 for 8 rows/user at any user count)
int32_t common_spec_xtree_mu_rows(int32_t n_users = 2);

struct common_spec_xtree_cfg {
    int32_t max_rows   = 32;    // LLAMA_SPEC_XTREE_ROWS: verify rows incl. the anchor (8..32, multiple of row_step;
                                // LLAMA_SPEC_WIDE64=1: 8..64, default 64)
    int32_t min_rows   = 8;     // LLAMA_SPEC_XTREE_MIN_ROWS: first size
    int32_t row_step   = 8;     // sizes min_rows, +8, ... (LLAMA_SPEC_WIDE64=1: default 4)
    int32_t max_fixed  = 3;     // LLAMA_SPEC_XTREE_FIXED: fixed lattice children considered per node
    bool    suffix     = true;  // LLAMA_SPEC_XTREE_SUFFIX: prompt-match candidate
    int32_t suffix_min = 2;     // shortest match that proposes
    int32_t suffix_scan = 256;  // LLAMA_SPEC_XTREE_SUFFIX_SCAN: most recent occurrences scanned per lookup
    bool    pad        = true;  // LLAMA_SPEC_XTREE_PAD: pad to the opened size with distinct root children
    // growth: "cost" (default) = open the next block of rows when (E + gain) / (cost(S+8) + draft) beats E / (cost(S) + draft);
    // LLAMA_SPEC_XTREE_GROW=g1,g2,g3 = fixed thresholds on the best pending reach instead (g1 ramps to g1_hi over ctx)
    bool    grow_fixed = false;
    float   grow[3]    = { 0.01f, 0.5f, 0.8f };
    float   grow1_hi   = 0.10f;
    int64_t ctx_lo     = 16384;
    int64_t ctx_hi     = 131072;
    float   grow_margin = 0.0f; // LLAMA_SPEC_XTREE_MARGIN: required relative gain of the cost rule
    // calibration
    bool    cal        = true;  // LLAMA_SPEC_XTREE_CAL
    float   ts0        = 0.85f; // LLAMA_SPEC_XTREE_TS: prior/fixed proposal temperature scale
    float   trim0      = 0.02f; // LLAMA_SPEC_XTREE_TRIM: prior/fixed tail trim (fraction of max q)
    int32_t depth_cap  = 0;     // LLAMA_SPEC_XTREE_DEPTH: max depth (0 = the drafter's n_max)
    int32_t log        = 0;     // LLAMA_SPEC_XTREE_LOG: 1 = summary, 2 = per-round lines
    // v5 (LLAMA_SPEC_XTREE_FIT, default on): fitted accept / take models and q table (common_spec_xtree_fit), fixed
    // children conditioned on the drawn token and opened one at a time from a ranked list of fix_n candidates
    bool    fit        = true;
    int32_t fix_n      = 8;     // LLAMA_SPEC_XTREE_FIX_N
    // context-ramped verify cost per extra row (ms) for widths the online cost model has not seen yet
    // (LLAMA_SPEC_XTREE_ROWCOST=lo,hi: lo at ctx_lo, hi at ctx_hi, linear between)
    float   rowcost_lo = 0.35f;
    float   rowcost_hi = 1.10f;
    int32_t explore    = 64;    // LLAMA_SPEC_XTREE_EXPLORE: every n-th tree round may open one block past the cost rule (0 = never)
    bool    explore_once = false; // LLAMA_SPEC_XTREE_EXPLORE_ONCE=1: only for a width without a measured cost (a wider round evicts the CUDA graph of the usual one)
    // exact sequential without-replacement multi-drawn children per node (LLAMA_SPEC_XTREE_MULTIDRAWN: 0=off/v5, 1=default(4), 2..8=cap)
    int32_t max_drawn  = 4;
    float   ts_extra   = 0.90f; // LLAMA_SPEC_XTREE_TS_EXTRA: proposal temperature scale for 2nd+ drawn children
    float   trim_extra = 0.01f; // LLAMA_SPEC_XTREE_TRIM_EXTRA: tail trim for 2nd+ drawn children
};

// Noise-coupled candidate score at depth bucket b (common_spec_xtree_calib::bucket):
//   logit[b] * log p + noise[b] * temp * G, and other[b] for "the target emits a token the drafter does not list";
// the softmax over these is the estimated chance that the target emits the candidate. The defaults are fitted on the
// walked columns of verify traces at temperature 1 (31K rows).
struct common_spec_coupled_cfg {
    float logit[4] = {  0.83f,  0.81f,  0.87f,  0.85f }; // LLAMA_SPEC_COUPLED_LOGIT=a[,b,c,d]
    float noise[4] = {  0.56f,  0.46f,  0.38f,  0.28f }; // LLAMA_SPEC_COUPLED_NOISE=a[,b,c,d]
    float other[4] = { -1.87f, -1.00f, -0.86f, -1.16f }; // LLAMA_SPEC_COUPLED_OTHER=a[,b,c,d]
    float nuc      = 0.5f;  // LLAMA_SPEC_COUPLED_NUC: share of a positive noise removed far outside the drafter's nucleus
    float nuc_w    = 1.0f;  // LLAMA_SPEC_COUPLED_NUC_W: width of the nucleus edge (logits)
    float sfx      = 1.0f;  // LLAMA_SPEC_COUPLED_SFX: scale of the trust in the prompt-match token (0 = off)
};

const common_spec_coupled_cfg & common_spec_coupled_get_cfg();

// v5 fitted calibration (built-in; LLAMA_SPEC_XTREE_MODEL=path reads the same numbers, whitespace separated, in this order)
struct common_spec_xtree_fit {
    static constexpr int NDB = 4;  // depth buckets (common_spec_xtree_calib::bucket)
    static constexpr int NTB = 5;  // drafter top-1 probability buckets: < 0.3, < 0.5, < 0.7, < 0.9, >= 0.9
    static constexpr int NA  = 9;  // accept model inputs
    static constexpr int NT  = 13; // take model inputs
    float qts  [NDB][NTB];         // q temperature scale
    float qtrim[NDB][NTB];         // q tail trim (fraction of max q)
    float wa[NA];                  // P(drawn d accepted)      = sigmoid(wa . xa)
    float wt[NT];                  // P(emitted = c | drawn d) = sigmoid(wt . xt), c != d
    // optional one-hidden-layer take model (replaces wt when th > 0): sigmoid(tw2 . tanh(xt . tw1) + tb2)
    static constexpr int MAXH = 32;
    int32_t th = 0;
    float tw1[NT][MAXH] = {};
    float tw2[MAXH] = {};
    float tb2 = 0.0f;

    static int top1_bucket(float top1) {
        return top1 < 0.3f ? 0 : top1 < 0.5f ? 1 : top1 < 0.7f ? 2 : top1 < 0.9f ? 3 : 4;
    }
    // inputs (the offline fitter computes the same): lg(x) = log(max(x, 1e-4)) / 3; ent = recent target entropy (nats,
    // 1.0 when unknown); H = drafter entropy over the nucleus (nats)
    static void xa(float q_d, float p_d, float top1, float H, int depth, float ent, bool in_lat, float a_raw, float * x);
    static void xt(float p_c, float q_c, float p_d, float q_d, float a_d, int depth, float ent, bool in_lat,
                   bool is_sfx, int sfx_len, int rank, bool c_in_lat, float * x);
    float accept(const float * x) const;
    float take(const float * x) const;
};

const common_spec_xtree_fit & common_spec_xtree_get_fit();

const common_spec_xtree_cfg & common_spec_xtree_get_cfg();

// online q calibration and accept model (per sequence, fed by the verify walk, read by the next build)
struct common_spec_xtree_calib {
    static constexpr int ND = 4;   // depth buckets: 1, 2, 3-4, >= 5
    static constexpr int NT = 9;   // ts grid
    static constexpr int NC = 4;   // trim grid
    static const float TS[NT];
    static const float TRIM[NC];

    double  acc[ND][NT][NC] = {};  // decayed sum of sum_x min(p, q) per grid cell
    double  w[ND]           = {};  // decayed observation weight
    double  a_obs[ND]       = {};  // decayed sum of the true alpha of the used q
    double  a_est[ND]       = {};  // decayed sum of the drafter-estimated alpha (sum min(p_hat, q))
    double  w_a[ND]         = {};  // decayed weight of the accept model (tree columns and chain rounds)
    // branch yield per child kind (0 = fixed lattice child, 1 = prompt-match child): decayed hits vs decayed estimated
    // take chances of the children whose parent the walk reached
    double  g_obs[2] = {}, g_est[2] = {}, g_w[2] = {};
    // recent target entropy (nats) of the walked columns, about the last 8 tokens; < 0 = none yet
    double  ent_ema         = -1.0;
    double  decay           = 0.998;
    int32_t min_obs         = 64;
    uint64_t n_obs          = 0;

    static int bucket(int depth) { return depth <= 1 ? 0 : depth == 2 ? 1 : depth <= 4 ? 2 : 3; }

    // (ts, trim) to use at depth
    void pick(int depth, float & ts, float & trim) const;
    // multiplier on the drafter-estimated acceptance (observed / estimated), 1 until there is data
    float beta(int depth) const;
    // multiplier on the estimated take chance of fixed (kind 0) / prompt-match (kind 1) children, 1 until there is data
    float gamma(int kind) const;
};

// one lattice view: rows 1..n_pos at lattice + i * stride, row = [ cand[k] as float ids, scores[k * k] predecessor-major ]
struct common_spec_xtree_lattice {
    const float * data   = nullptr;
    size_t        stride = 0;
    int32_t       k      = 0;
    int32_t       n_pos  = 0;
};

// history index for the prompt-match candidate (bigram -> end positions, appended incrementally)
struct common_spec_xtree_suffix {
    std::vector<llama_token> hist;
    std::unordered_map<uint64_t, std::vector<int32_t>> pos; // key (a, b) -> indices i with hist[i - 1] = a, hist[i] = b
    // sync with the caller's history (rebuilds when it is not an extension of the indexed one)
    void sync(const llama_token * toks, size_t n);
    // next token after the longest match (>= min_len) of hist ++ tail; returns LLAMA_TOKEN_NULL if none; len_out = match length
    llama_token propose(const std::vector<llama_token> & tail, int32_t min_len, int32_t scan, int32_t & len_out) const;
};

struct common_spec_xtree_params {
    float   temp     = 1.0f;   // request temperature
    int32_t f_top_k  = 0;      // request nucleus (cuts the drafter's own law and q)
    float   f_top_p  = 1.0f;
    float   f_min_p  = 0.0f;
    int32_t max_depth = 7;
    int64_t n_past   = 0;      // context depth (growth threshold ramp)
    float   ent_ema  = -1.0f;  // recent target entropy (calibration feature), < 0 = unknown
    uint64_t round   = 0;      // tree rounds built so far for this sequence (exploration schedule)
    const common_lattice_cost     * cost  = nullptr;
    const common_spec_xtree_calib * calib = nullptr;
    const common_spec_xtree_suffix * sfx  = nullptr;
    // LLAMA_SPEC_WIDE64=1 only: learned bucket prices (nullptr = the seed prior) and the round rate (nullptr or no data =
    // tokens per ms objective)
    const common_spec_learned_cost * wide_cost = nullptr;
    const common_spec_rate_ema     * wide_rate = nullptr;
    // fixed overrides (tests / multi-user uniform budget); < 0 = from cfg / calib, <= 0 = from cfg
    float   ts_fixed          = -1.0f;
    float   trim_fixed        = -1.0f;
    int32_t min_rows_override = 0;
    int32_t max_rows_override = 0;
    int32_t max_drawn_override = -1; // < 0 = from cfg, 0 = off (single drawn child), >= 2 = cap
    // noise-coupled mode: key of the target's draws; the token at depth d is drawn with counter noise_pos + d - 1
    uint64_t noise_seed = 0;
    uint64_t noise_pos  = 0;
    float    nuc_temp   = 1.0f; // temperature at which the request's top_p / min_p act (1 when they run before it)
    std::function<bool(llama_token)> is_eog; // tokens that end the walk get no children
};

enum common_spec_xtree_kind : uint8_t {
    XTREE_ANCHOR = 0,
    XTREE_DRAWN  = 1,
    XTREE_FIXED  = 2,
    XTREE_SUFFIX = 3,
    XTREE_PAD    = 4,
};

struct common_spec_xtree {
    common_tree1seq tree;                         // column layout (see spec-tree1seq.h)
    std::vector<int32_t> drawn;                   // [col] column of the primary drawn child, -1 = none
    std::vector<std::vector<llama_token_data>> q; // [col] proposal of its primary drawn child (p = q value), empty = none
    // exact sequential without-replacement drawn children per column (index 0 == drawn[col] / q[col] when non-empty)
    std::vector<std::vector<int32_t>>                          drawn_cols;
    std::vector<std::vector<std::vector<llama_token_data>>>    drawn_q;
    std::vector<uint8_t> kind;                    // [col] common_spec_xtree_kind
    std::vector<float>   reach;                   // [col] estimated reach chance
    std::vector<float>   ahat;                    // [col] drafter-estimated alpha of its drawn child before beta, 0 = none
                                                  //       (v5: the fitted accept chance of the drawn token)
    std::vector<float>   west;                    // [col] v5: fitted chance (before the online adapters) that the walk
                                                  //       takes this column given its parent is reached, 0 = none
    // per column: depth of its children's lattice row (-1 = none) and that row's candidate ids and scores given the
    // column's token (copied, so the walk does not need the drafter's buffers)
    std::vector<int32_t> crow;
    std::vector<std::vector<llama_token>> cids;
    std::vector<std::vector<float>>       cscore;
    // per column: lattice slot of its own token (-1 = not a lattice candidate: its children row is the predecessor
    // mixture), prompt-match proposal for its children (token, match length; LLAMA_TOKEN_NULL / 0 = none)
    std::vector<int16_t>     pslot;
    std::vector<llama_token> sfx_tok;
    std::vector<int16_t>     sfx_len;
    int64_t n_past  = 0;
    float   ent_ema = -1.0f;
    // the proposal settings of the build (calibration replays the grid with them)
    float   temp = 1.0f;
    int32_t f_top_k = 0;
    float   f_top_p = 1.0f;
    float   f_min_p = 0.0f;
    std::vector<llama_token> chain;               // the drawn path (columns 1..L)
    std::vector<std::vector<llama_token_data>> chain_q;
    int32_t n_rows_opened = 0;                    // size opened (incl. padding)
    int32_t n_pad         = 0;
    float   exp_tokens    = 0.0f;                 // estimated tokens per round
    bool    coupled       = false;                // noise-coupled: q is empty everywhere, drawn = the best-scored child

    size_t size() const { return tree.size(); }
};

// Build the tree. rng draws the drawn children (one uniform each). anchor = the last committed token (column 0).
// Returns an empty tree (size 0) when the lattice has no rows.
common_spec_xtree common_spec_xtree_build(const common_spec_xtree_lattice & lat, llama_token anchor,
        const common_spec_xtree_params & prm, std::mt19937 & rng);

// Noise-coupled candidates of the children row of a node at depth crow - 1, best first (ties: lowest id)
struct common_spec_coupled_cand {
    llama_token id;
    int32_t     slot;   // lattice slot, -1 = prompt-match token outside the lattice
    float       take;   // estimated chance that the target emits it, before the online adapters
    bool        sfx;    // the prompt-match token
};
void common_spec_coupled_row(const float * row, int32_t k, int32_t pred, int32_t crow, const common_spec_xtree_params & prm,
        llama_token sfx_tok, int32_t sfx_len, std::vector<common_spec_coupled_cand> & out);

// The noise-coupled tree: the best-scored path is columns 1..L. Deterministic in (lattice, params). Empty without rows.
common_spec_xtree common_spec_coupled_build(const common_spec_xtree_lattice & lat, llama_token anchor,
        const common_spec_xtree_params & prm);

// The noise-coupled chain (no tree verify): the best-scored child at each depth, appended to out; take = one estimated
// accept chance per token
void common_spec_coupled_chain(const common_spec_xtree_lattice & lat, llama_token anchor, const common_spec_xtree_params & prm,
        std::vector<llama_token> & out, std::vector<float> & take);

// The proposal at a lattice row given a predecessor slot, as the builder makes it (exposed for tests and calibration)
void common_spec_xtree_proposal(const float * row, int32_t k, int32_t pred, float temp, float ts, float trim,
        int32_t f_top_k, float f_top_p, float f_min_p, std::vector<llama_token_data> & q, std::vector<float> * p_hat);

// Same proposal excluding a set of already-drawn tokens (without-replacement sequential multi-drawn children)
void common_spec_xtree_proposal_excl(const float * row, int32_t k, int32_t pred, float temp, float ts, float trim,
        int32_t f_top_k, float f_top_p, float f_min_p, const std::vector<llama_token> & excl,
        std::vector<llama_token_data> & q, std::vector<float> * p_hat);

// Verify walk from column 0. emit(col, q, d) must return the token the target emits at column col: when q != nullptr,
// the rejection-sampling result for the drawn token d (accepted d, or a residual draw), else a plain draw of p; it
// must also accept the token into the target sampler. stop(y) ends the walk on y (EOG / stop strings).
struct common_spec_xtree_walk_result {
    std::vector<llama_token> tokens;   // emitted tokens (>= 1)
    std::vector<int32_t>     cols;     // cols[j] = column holding tokens[j]; size tokens.size() - 1 (the last token is held by
                                       // no column, or the walk stopped on it)
    bool    stopped = false;           // stop(y) ended the walk
    int32_t n_drawn_acc = 0, n_drawn_rej = 0, n_fixed_hit = 0, n_suffix_hit = 0, n_pad_hit = 0, n_drawn_extra_hit = 0;

    // How many of the chain's n_chain drafts the walk accepted. tokens[0..k] is the chain's part (those drafts + the next
    // token), tokens[k + 1..] was won on a branch. Stops at the chain length: in pre-order the last chain node's first
    // fixed/prompt-match child is column n_chain + 1, which is a branch column, not a draft.
    size_t n_chain_accepted(size_t n_chain) const;
};

// Measured rate of tree rounds (index 1) and plain chain rounds (index 0) for the tree-or-chain choice: tokens per ms as
// decayed sums of tokens over decayed sums of ms (one round's token count is too noisy for an average of rates)
struct common_spec_xtree_rate {
    double   tok[2]    = { 0.0, 0.0 };
    double   ms[2]     = { 0.0, 0.0 };
    double   tpm[2]    = { 0.0, 0.0 };
    uint32_t n[2]      = { 0, 0 };
    uint64_t rounds    = 0;
    int8_t   last      = -1; // mode of the round being verified, -1 = none
    uint64_t n_mode[2] = { 0, 0 };

    // One round of mode `last`: n_chain = tokens from the chain (accepted drafts + the next token), n_branch = tokens the
    // walk took on a branch after it. Both count: without the branch a tree looks like a chain that costs more.
    void observe(int32_t n_chain, int32_t n_branch, float round_ms);
};

common_spec_xtree_walk_result common_spec_xtree_walk(const common_spec_xtree & xt,
        const std::function<llama_token(int32_t col, const std::vector<llama_token_data> * q, llama_token d)> & emit,
        const std::function<bool(llama_token)> & stop);

// The request law at one row from raw logits (top_k, then top_p and min_p on the survivors at temperature 1, then the
// temperature), as the default sampler chain applies them; out = (id, logit, p), p normalized. ids = the token id of
// each logit (backend top-k rows), nullptr = logits[i] is token i (full vocab). Trace use only.
void common_spec_xtree_law_from_logits(const float * logits, const llama_token * ids, int32_t n, float temp, int32_t top_k,
        float top_p, float min_p, std::vector<llama_token_data> & out);

// LLAMA_SPEC_XTREE_TRACE=path: append one line per tree column that has a lattice row (lattice candidates and scores,
// prompt-match features, the target law there, the drawn and the emitted token when the walk reached it). law(col, out)
// fills the target law of a column. For fitting the calibration offline; off = no cost.
bool common_spec_xtree_trace_on();
void common_spec_xtree_trace_round(const common_spec_xtree & xt, const common_spec_xtree_walk_result & w,
        const std::function<void(int32_t col, std::vector<llama_token_data> & p)> & law);

// Feed the recent-entropy feature with the target law of one emitted column (normalized, any order)
void common_spec_xtree_observe_entropy(common_spec_xtree_calib & cal, const llama_token_data * p, size_t n_p);

// Feed one verified column to the calibration: p = the target law at that column (filtered, normalized; any order).
// No-op for columns without a lattice row or without a drawn child.
void common_spec_xtree_observe(common_spec_xtree_calib & cal, const common_spec_xtree & xt, int32_t col,
        const llama_token_data * p, size_t n_p);

// Feed a round that was verified as a plain chain (the tree was not used): n_accepted of the chain's drafts were
// accepted. Updates only the accept model (one accept/reject outcome per verified depth), so the reach estimates
// keep learning while the trees stay chain-sized.
void common_spec_xtree_observe_chain(common_spec_xtree_calib & cal, const common_spec_xtree & xt, int32_t n_accepted);

// Feed the branch-yield model from one walk over the tree: every fixed / prompt-match child of a column the walk reached
// was taken or not; the estimate is its reach over its parent's reach. Noise-coupled trees also feed the accept model here.
void common_spec_xtree_observe_walk(common_spec_xtree_calib & cal, const common_spec_xtree & xt,
        const common_spec_xtree_walk_result & w);

// Multi-user N>=5 fairness & cross-stream best-first speculative tree growth.
// Default ON; kill switch: LLAMA_SPEC_MU_FAIR=0 (or LLAMA_DEFAULTS=legacy).
static constexpr float COMMON_SPEC_MU_GROW_TAIL_LAMBDA = 0.04f;

bool    common_spec_mu_fair_on();
int32_t common_spec_mu_batch_max_m(int32_t n_spec);
float   common_spec_mu_grow_tail_lambda(int32_t n_spec);
int32_t common_spec_mu_suffix_cap(int32_t n_spec, int32_t max_verify_m);
int32_t common_spec_mu_canonical_pad_m(int32_t used, int32_t max_m = 128);
int32_t common_spec_mu_choose_k_draft(int32_t n_spec, int32_t df_max_m, int32_t max_verify_m);

// Incremental prefix growth cursor over a topologically ordered common_spec_xtree
// (chain columns 1..L first, then DFS pre-order branches; parent < col always holds).
//
// EXACTNESS REQUIREMENT (rejection sampling):
//   Every worth value passed to grow_together MUST be strictly pre-draw (must NOT
//   depend on the token drawn at that node or any later node). from_xtree() NEVER
//   reads xt.reach (which depends on the drawn token's acceptance probability) and
//   excludes XTREE_PAD rows so padding never steals budget.
//
//   For multi-user XTREE rounds, prefer common_spec_mu_allocate_budgets() to compute
//   exact integer max_rows_override budgets BEFORE calling common_spec_xtree_build().
struct common_spec_xtree_growth_cursor {
    common_spec_xtree  xt;
    std::vector<float> worths;
    int32_t            used      = 1;
    int32_t            max_nodes = 1;

    static common_spec_xtree_growth_cursor from_xtree(
            common_spec_xtree xt,
            std::vector<float> pre_draw_worths,
            int32_t max_nodes);

    static common_spec_xtree_growth_cursor from_suffix_linear(
            llama_token anchor,
            const std::vector<llama_token> & draft,
            int32_t max_nodes);

    int32_t used_count() const { return used; }
    int32_t cap() const { return max_nodes; }
    bool    peek_marginal(float & out_worth) const;
    bool    take_next();
    common_spec_xtree finish();
};

// Pre-draw budget allocator (recommended exact path):
// Given each stream's cap (apply common_spec_mu_suffix_cap for suffix streams) and
// pre-draw per-node marginal worth vectors (index 0 = anchor), allocates exact integer
// max_rows_override budgets BEFORE drawing any token.
// NOTE: common_spec_xtree_build currently clamps non-zero max_rows_override to >= 4.
// For n_spec >= 5 (when common_spec_mu_fair_on()):
//   Phase 1 fills every stream to min(fair_share, cap) so no cold stream is starved.
//   Phase 2 distributes surplus greedily by marginal worth, stopping at tail_lambda
//   once total_used >= n_spec * 4.
std::vector<int32_t> common_spec_mu_allocate_budgets(
        const std::vector<std::vector<float>> & pre_draw_worths,
        const std::vector<int32_t> & caps,
        int32_t spec_budget,
        float tail_lambda);

int32_t common_spec_mu_grow_together(
        std::vector<common_spec_xtree_growth_cursor> & cursors,
        int32_t spec_budget,
        float tail_lambda);

int32_t common_spec_mu_fill_bucket_free_slots(
        std::vector<common_spec_xtree_growth_cursor> & cursors,
        int32_t spec_budget,
        int32_t n_plain,
        int32_t total_used);
