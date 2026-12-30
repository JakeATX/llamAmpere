#pragma once

#include "llama.h"

#include "llama-arch.h"
#include "llama-cparams.h"
#include "llama-selfdraft.h"

#include <algorithm>
#include <array>
#include <vector>
#include <set>
#include <bitset>
#include <functional>
#include <memory>
#include <unordered_map>
#include <unordered_set>

// keep this struct lightweight
struct llama_ubatch {
    bool equal_seqs() const {
        return b_equal_seqs != 0;
    }

    // typical for M-RoPE cases:
    //   0 - sequential position of the tokens/embeddings in the sequence
    //   1 - y position in the image
    //   2 - x position in the image
    //   3 - other
    bool is_pos_2d() const {
        // TODO @ngxson : we may need to check for model arch when more models use >1 positions
        return n_pos >= 3;
    }

    // mixed: type picks token or embd per row, pos has n_pos sections for all rows
    bool is_mixed() const {
        return type != nullptr;
    }

    // LLAMA_VERIFY_RAGGED (llama-verify-ragged.h): n_seqs_unq sequences, stream-major, data->seq_rows[s] rows each
    // (b_equal_seqs set, n_seq_tokens = the largest). Empty seq_rows = an ordinary ubatch.
    bool is_ragged() const {
        return data && !data->seq_rows.empty();
    }

    // first token and token count of sequence set s (equal split: s*n_seq_tokens and n_seq_tokens)
    uint32_t set_first(uint32_t s) const {
        uint32_t i = 0;
        for (uint32_t k = 0; k < s; ++k) {
            i += set_rows(k);
        }
        return i;
    }

    uint32_t set_rows(uint32_t s) const {
        return is_ragged() ? data->seq_rows[s] : n_seq_tokens;
    }

    uint32_t b_equal_seqs; // note: this is a boolean, but we use an int32_t for alignment
                           //       otherwise address sanitizer complains
    // TODO: whole_seqs for embeddings?

    uint32_t n_tokens;     // total tokens (n_seq_tokens * n_seqs)
    uint32_t n_seq_tokens; // tokens per sequence set
    uint32_t n_seqs;       // sequence sets in the ubatch
    uint32_t n_seqs_unq;   // unique sequence ids in the ubatch
    uint32_t n_pos;        // number of position inputs for each token/embedding

    // seq_id_unq: unique sequence ids in the ubatch
    // seq_idx:    indices of the unique sequence ids in the ubatch in [0, n_seqs_unq)
    //             used for extracting sequence pooled embeddings

    //                          // size                     | idx | val
    llama_token  *  token;      // [n_tokens]               | i   | id, token
    float        *  embd;       // [n_embd, n_tokens]       | i   | embd
    float        *  embd_state; // [n_embd_state, n_tokens] | i   | hidden state carried over from a previous stage (e.g. MTP)
    int32_t      *  embd_row;   // [n_tokens]               | i   | embd is this row of ctx_other's layer input device buffer
    llama_pos    *  pos;        // [n_tokens*n_pos]         | i   | pos
    int32_t      *  n_seq_id;   // [n_tokens]         | i   | -
    llama_seq_id ** seq_id;     // [n_tokens]         | s   | s0, s1, seq_id
    llama_seq_id *  seq_id_unq; // [n_seqs_unq]       | s   | seq_id
    int32_t      *  seq_idx;    // [LLAMA_MAX_SEQ]    | -   | seq_idx
    int8_t       *  output;     // [n_tokens]         | i   | -
    int8_t       *  type;       // [n_tokens]         | i   | -     (mixed ubatch only, 0 - token, 1 - embd)
    int32_t      *  decision_order; // [n_tokens], NULL if no entry has one, see llama_batch_ext_set_decision_order()

    struct data_t {
        std::vector<llama_token>    token;
        std::vector<float>          embd;
        std::vector<float>          embd_state;
        std::vector<int32_t>        embd_row;
        std::vector<int32_t>        embd_state_row; // the state is this row of ctx_state_src's h_nextn device buffer, empty if none
        std::vector<llama_pos>      pos;
        std::vector<int32_t>        n_seq_id;
        std::vector<llama_seq_id *> seq_id;      // these point into the seq_id_data below
        std::vector<llama_seq_id>   seq_id_unq;
        std::vector<int32_t>        seq_idx;
        std::vector<int8_t>         output;
        std::vector<int8_t>         type;
        std::vector<int32_t>        batch_idxs;  // original batch index for each token
        std::vector<int32_t>        decision_order;

        std::vector<llama_seq_id> seq_id_data;

        std::vector<uint32_t>     seq_rows;    // [n_seqs_unq] rows of each sequence, ragged ubatch only (else empty)
    };

    // the llama_ubatch pointers above point to this data if set. otherwise - point to external non-owning data
    std::shared_ptr<data_t> data;

    // TREELITE-b (llama-spec-leaf.h): > 0 = the last row is a tree leaf that does not see the leaf_skip rows before
    // it. Only llama_context::process_ubatch sets it, on its own copy of the ubatch (llama_spec_leaf_set); 0 = a chain
    int32_t leaf_skip = 0;

    // self-draft (llama-selfdraft.h): set only by llama_context::process_ubatch on its own copy, inactive = an ordinary ubatch
    llama_solo_layout solo;

    // fork (NANO-EXACT-PF B5/S2/Blocker #6): explicit verify / checkpoint-replay metadata set ONLY by
    // llama_moe_verify_begin_v2() or llama_moe_verify_begin_ex(). 0 = ordinary batch; >= 1 = guaranteed newly accepted rows
    // [verify_skip_prefix .. verify_skip_prefix + verify_guaranteed), with [0..verify_skip_prefix)
    // already-accounted replay prefix (never credited) and rows after speculative until commit.
    int32_t verify_guaranteed  = 0;
    int32_t verify_skip_prefix = 0;
    bool    verify_is_replay   = false;
    bool    verify_collect_ids = false;
};

// crash if a mixed ubatch reaches code that expects only tokens or only embd
#define ASSERT_EMBD_OR_TOKEN(ubatch) GGML_ASSERT(!(ubatch).is_mixed() && "mixed token/embd ubatch is not supported here")

struct llama_hparams;

// DFlash batches carry the fused target features at the encoder input width (n_embd_inp_enc size).
// Other batches carry token embeddings (n_embd_inp size).
size_t llama_batch_ext_select_n_embd_inp(llama_context_type ctx_type, llm_arch arch, const llama_hparams & hparams);

// MTP contexts also take the target model's hidden state (n_embd_out size), 0 = no state input
size_t llama_batch_ext_select_n_embd_state(llama_context_type ctx_type, const llama_hparams & hparams);

struct llama_batch_ext {
    const size_t n_tokens_max;     // max number of tokens that can be stored in the batch
    const size_t n_embd_inp;       // decoder embd row width
    const size_t n_embd_inp_enc;   // encoder embd row width (e.g. eagle3/dflash extracted features)
    const size_t n_embd_state;     // state embd row width, 0 if the context takes no state
    const llama_seq_id n_seq_max;  // max number of sequences
    llama_memory_i * mem;          // memory for position inference
    const llama_token n_vocab;     // max token ID that we accept
    const size_t n_pos_per_embd;

    // actual embd row width of this batch, set by the first set_token_embd()
    // must be either n_embd_inp or n_embd_inp_enc; encode/decode verify it against the graph input
    size_t n_embd = 0;

    struct token {
        llama_token  id = LLAMA_TOKEN_NULL;
        bool         has_embd = false; // whether embd_off is set
        size_t       embd_off = 0; // index offset in the embd array
        bool         has_state = false; // whether state_off is set
        size_t       state_off = 0; // index offset in the state array
        int32_t      embd_row = -1; // row of ctx_other's layer input device buffer used as embd, -1 if none
        int32_t      state_row = -1; // row of ctx_state_src's h_nextn device buffer used as state, -1 if none
        bool         output = false; // TODO: have dedicated output flags
        int32_t      decision_order = 0; // see llama_batch_ext_set_decision_order()
        std::unordered_set<llama_seq_id> seq_ids;
        std::array<llama_pos, GGML_MROPE_SECTIONS> pos = {0, 0, 0, 0};
    };
    std::vector<token> tokens;
    std::vector<float> embd;
    std::vector<float> state;

    llama_batch_ext(llama_context * ctx);

    // build without a llama_context, used by tests
    llama_batch_ext(
            size_t n_tokens_max,
            size_t n_embd_inp,
            size_t n_embd_inp_enc,
            llama_seq_id n_seq_max,
            llama_memory_i * mem,
            llama_token n_vocab,
            size_t n_pos_per_embd);

    void clear();

    // add an entry with an undefined position
    // the caller must set it explicitly via set_token_pos()
    int32_t add_token(llama_seq_id seq_id);

    bool add_seq(int32_t idx, llama_seq_id seq_id);
    bool set_token_id(int32_t idx, llama_token id);
    bool set_token_embd(int32_t idx, llama_embd embd_in);
    bool set_token_state(int32_t idx, llama_embd state_in);
    bool set_token_embd_row(int32_t idx, int32_t row);
    bool set_token_state_row(int32_t idx, int32_t row);
    bool set_token_pos(int32_t idx, const llama_pos * pos_in);
    bool set_output(int32_t idx, bool output_last);
    bool set_decision_order(int32_t idx, int32_t order);
};

// a helper for sanitizing, fulfilling and splitting a batch
class llama_batch_allocr {
public:
    llama_batch_allocr(uint32_t n_pos_per_embd, bool allow_mixed = false);

    // convert a llama_batch_ext to internal llama_batch and sanitize it
    bool init(
            const llama_batch_ext & batch_inp,
            const llama_vocab & vocab,
            bool output_all);

    const llama_batch & get_batch() const;

    uint32_t get_n_tokens()  const;
    uint32_t get_n_outputs() const;
    uint32_t get_n_used()    const;

    // the array of output indices in the order they were encountered during the ubatch splitting
    std::vector<int32_t> & get_out_ids();

    // min/max positions of each sequence in the current ubatch
    llama_pos seq_pos_min(llama_seq_id seq_id) const;
    llama_pos seq_pos_max(llama_seq_id seq_id) const;

    // call once before splitting the batch to reset the internal state
    void split_reset();

    // [#197] position grid for the splits below (0 = off): a ubatch never continues past a token whose position is
    // a multiple of the grid, so every ubatch lies inside one grid cell whatever the batch boundaries were (set by a
    // memory whose per-ubatch state follows the cell of the ubatch start, e.g. the SJ-KVaRN sealed end)
    void set_split_pos_grid(uint32_t grid) { split_pos_grid = grid; }

    // armed in-call checkpoint positions (sorted ascending, empty = off): a ubatch never continues
    // past a token whose position matches a spot, so unaligned in-call checkpoint spots end a ubatch
    // cleanly for capture_ubatch()
    void set_split_pos_spots(std::vector<llama_pos> spots) {
        std::sort(spots.begin(), spots.end());
        spots.erase(std::unique(spots.begin(), spots.end()), spots.end());
        split_pos_spots = std::move(spots);
    }
    // llama_set_pos_jump_ok: a text batch may start past the stored max (a media span left out of this cache)
    void set_pos_jump_ok(bool ok) { pos_jump_ok = ok; }

    // LLAMA_VERIFY_RAGGED: split_equal may take every sequence set's remaining rows as one ragged ubatch when they all
    // fit (llama_verify_ragged_fits) and differ; 0 = off (default)
    void set_split_ragged(uint32_t rows_max, uint32_t total_max) { ragged_rows_max = rows_max; ragged_total_max = total_max; }

    // simple split, unknown number of sequence sets of unequal lengths
    llama_ubatch split_simple(uint32_t n_ubatch);

    // make ubatches of equal-length sequences sets
    // if sequential == true, the tokens in the ubatch will have increasing sequential sequence ids
    // n_keep_tail = minimum trailing tokens of a seq that must land in the same ubatch
    // compat      = optional filter: compat(a, b) == false keeps seq b out of a ubatch whose first seq is a
    // strict      = optional second filter for ubatches narrower than n_mixed_min tokens per seq: when the
    //               width comes out below it and any seq b has strict(a, b) == false, seqs 1.. go back to the
    //               pool and the first seq is emitted alone (compat may admit seqs that only share a ubatch
    //               of at least n_mixed_min tokens, see llama_memory_recurrent::replay_split). nullptr = no guard
    // set_ok      = optional check of the full seq list of the ubatch: when it returns false, the longest prefix of the
    //               list that passes is emitted (at least the first seq) and the other seqs go back to the pool
    using seq_compat_fn = std::function<bool(llama_seq_id a, llama_seq_id b)>;
    using seq_set_fn    = std::function<bool(const std::vector<llama_seq_id> & seqs)>;
    llama_ubatch split_equal(uint32_t n_ubatch, bool sequential, uint32_t n_keep_tail = 0, const seq_compat_fn & compat = nullptr,
            const seq_compat_fn & strict = nullptr, uint32_t n_mixed_min = 0, const seq_set_fn & set_ok = nullptr,
            bool allow_seq_gap = false);

    // why the last split_equal call left seqs out of its ubatch (SPLIT_CUT_* bits, 0 = nothing left out)
    enum : uint32_t {
        SPLIT_CUT_COMPAT = 1u << 0, // compat kept a seq out
        SPLIT_CUT_WIDTH  = 1u << 1, // the strict guard: width < n_mixed_min
        SPLIT_CUT_TAIL   = 1u << 2, // n_keep_tail deferred a seq
        SPLIT_CUT_SET    = 1u << 3, // set_ok kept a seq out
    };
    uint32_t get_split_cut() const { return split_cut; }

    // sequence-set-wise split - each ubatch contains a single sequence-set
    // TODO: extend to support multiple _full_ sequences in the ubatch
    llama_ubatch split_seq(uint32_t n_ubatch);

    // [NCGROUP] split_seq for non-causal graphs that take several whole sequences per ubatch: the first unused
    // sequence plus the following consecutive single sequences with the same row count, each taken whole, up to
    // n_ubatch rows. Each sequence stays in one ubatch, so non-causal attention sees the same rows as split_seq.
    // Falls back to split_seq when the first set is not a single whole sequence.
    llama_ubatch split_seq_group(uint32_t n_ubatch);

    // a helper method for creating a well-defined ubatch of tokens
    // TODO: support embeddings if needed in the future
    llama_ubatch ubatch_reserve(uint32_t n_seq_tokens, uint32_t n_seqs);

private:
    void clear();

    uint32_t split_pos_grid = 0;
    std::vector<llama_pos> split_pos_spots;
    bool     pos_jump_ok    = false;
    uint32_t split_cut      = 0;

    uint32_t ragged_rows_max  = 0;
    uint32_t ragged_total_max = 0;

    // true if the token at batch index idx starts a new grid cell or an armed in-call checkpoint spot
    // (a ubatch must not continue into it)
    bool split_on_grid(int32_t idx) const {
        const llama_pos p = batch.pos[idx];
        if (split_pos_grid > 0 && p > 0 && p % (llama_pos) split_pos_grid == 0) {
            return true;
        }
        return !split_pos_spots.empty() &&
                std::binary_search(split_pos_spots.begin(), split_pos_spots.end(), p);
    }

    // create the next ubatch based on the provided batch indices (idxs) and the number of sequence sets (n_seqs)
    // return llama_ubatch.n_tokens == 0 if the entire batch was consumed
    // seq_rows != nullptr: a ragged ubatch (rows per sequence set, stream-major)
    llama_ubatch ubatch_add(const std::vector<int32_t> & idxs, uint32_t n_seqs, bool equal_seqs, const std::vector<uint32_t> * seq_rows = nullptr);

    // for debugging, start with LLAMA_BATCH_DEBUG=2
    void ubatch_print(const llama_ubatch & ubatch, int debug);

    llama_batch batch;

    // only for debugging purposes
    const llama_vocab * vocab;

    // TODO: this is more of a temporary solution until we have a better way to handle multiple positions per token/embd
    //       ref: https://github.com/ggml-org/llama.cpp/issues/13694#issuecomment-2983871762
    const uint32_t n_pos_per_embd;

    const bool allow_mixed;

    uint32_t n_embd;
    uint32_t n_embd_state;
    uint32_t n_seq_max;
    uint32_t n_outputs;

    std::vector<llama_token>    token_vec;    // owned token IDs built from llama_batch_ext
    std::vector<float>          embd_vec;     // owned embeddings built from llama_batch_ext
    std::vector<int8_t>         is_embd_vec;  // mixed batch only (= 1 if embd, 0 if text token)
    std::vector<float>          state_vec;    // owned state embeddings built from llama_batch_ext, llama_batch has no slot for them
    std::vector<int32_t>        embd_row_vec; // owned embd rows built from llama_batch_ext, llama_batch has no slot for them
    std::vector<int32_t>        state_row_vec; // owned state rows built from llama_batch_ext, llama_batch has no slot for them
    std::vector<llama_seq_id>   seq_id_data;  // flat storage for seq_id pointers below

    std::vector<llama_pos>      pos;
    std::vector<int32_t>        n_seq_id;
    std::vector<llama_seq_id *> seq_id;
    std::vector<llama_seq_id>   seq_id_unq;
    std::vector<int32_t>        seq_idx;
    std::vector<int8_t>         output;
    std::vector<int32_t>        decision_order; // empty if no entry has one

    using pos_set_t = std::set<llama_pos>;
    using seq_cpl_t = std::vector<bool>;

    // helper flag to quickly determine if there are any coupled sequences in the batch
    bool has_cpl = false;

    std::vector<pos_set_t> seq_pos; // seq_pos[s]: the set of positions in sequence s
    std::vector<seq_cpl_t> seq_cpl; // seq_cpl[s0][s1]: if sequence s0 is coupled to sequence s1

    using idx_vec_t = std::vector<int32_t>;
    using seq_set_t = std::bitset<LLAMA_MAX_SEQ>;

    std::vector<seq_set_t> seq_set; // seq_set[i]: the sequence set of token i

    std::unordered_map<seq_set_t, idx_vec_t> seq_set_map; // the indices at which the sequence set appears

    // batch indices of the output
    std::vector<int32_t> out_ids;

    // the data of the ubatches built by ubatch_add(), reused once no ubatch holds it: at most UDATA_POOL_MAX blocks, each with at most UDATA_POOL_MAX_BYTES of rows
    static constexpr size_t UDATA_POOL_MAX       = 4;
    static constexpr size_t UDATA_POOL_MAX_BYTES = 32u << 20;
    std::vector<std::shared_ptr<llama_ubatch::data_t>> udata_pool;

    uint32_t n_used;

    // used[i] indicates if token i has already been used in a previous ubatch
    std::vector<bool> used;

    int debug;
};

// RAII translation layer: converts a llama_batch (old API) into a llama_batch_ext
struct llama_batch_compat {
    llama_batch_ext * batch_ext;

    // n_embd_row is the embd row width of batch_inp, 0 = use the decoder width
    llama_batch_compat(llama_context * ctx, const llama_batch & batch_inp, size_t n_embd_row = 0);
    ~llama_batch_compat();

    // fill an existing llama_batch_ext from a llama_batch (old API)
    // note: this is called directly by the tests, skipping llama_context creation
    static void init(llama_batch_ext & batch_ext, const llama_batch & batch_inp, size_t n_embd_row = 0);

    // Bounded opt-in MTP token+hidden catch-up only. Ordinary/mixed/new-API batches
    // retain their current paths. Explicit output flags must all be zero.
    static bool can_reuse_mtp(const llama_batch & batch, size_t n_tokens_max, size_t n_embd_row);

    // Reset an owned translation buffer, retaining vector capacity. No graph owns
    // this storage: batch_allocr::init deep-copies all fields before submission.
    static void reset(llama_batch_ext & batch_ext, const llama_batch & batch_inp, size_t n_embd_row = 0);
};
