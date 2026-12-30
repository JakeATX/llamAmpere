#pragma once

#include "llama-batch.h"
#include "llama-graph.h"
#include "llama-memory.h"

#include <map>
#include <set>
#include <vector>

//
// llama_memory_recurrent
//

// TODO: extract the cache state used for graph computation into llama_memory_recurrent_context_i
//       see the implementation of llama_kv_cache_context_i for an example how to do it
class llama_memory_recurrent : public llama_memory_i {
public:
    llama_memory_recurrent(
            const llama_model & model,
                         bool   no_alloc,
                    ggml_type   type_r,
                    ggml_type   type_s,
                         bool   offload,
                     uint32_t   mem_size,
                     uint32_t   n_seq_max,
                     uint32_t   n_rs_seq,
                         bool   gdn_replay_req,
        const layer_filter_cb & filter,
           ggml_backend_dev_t   dev_override = nullptr);

    ~llama_memory_recurrent();

    //
    // llama_memory_i
    //

    llama_memory_context_ptr init_batch(
            llama_batch_allocr & balloc,
            uint32_t n_ubatch,
            bool embd_all) override;

    llama_memory_context_ptr init_full() override;

    llama_memory_context_ptr init_update(llama_context * lctx, bool optimize) override;

    void clear(bool data) override;

    bool seq_rm  (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1) override;
    void seq_cp  (llama_seq_id seq_id_src, llama_seq_id seq_id_dst, llama_pos p0, llama_pos p1) override;
    void seq_keep(llama_seq_id seq_id)                                                          override;
    void seq_add (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1, llama_pos shift) override;
    void seq_div (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1, int d) override;

    llama_pos seq_pos_min(llama_seq_id seq_id) const override;
    llama_pos seq_pos_max(llama_seq_id seq_id) const override;

    std::map<ggml_backend_buffer_type_t, size_t> memory_breakdown() const override;

    bool prepare(const std::vector<llama_ubatch> & ubatches);

    // find a contiguous slot of memory cells and emplace the ubatch there
    bool find_slot(const llama_ubatch & ubatch, bool dry_run = false);

    // TREE1SEQ (N1/N2): parent-indexed GDN tree verify and accepted-path commit replay
    bool         q4s_tree_enabled() const { return q4s_tree_on; }
    bool         nano_hybrid_tree_enabled() const { return nano_hybrid_tree_on; }
    const char * tree1seq_unsupported() const;
    bool         tree1seq_arm(llama_seq_id seq, const int32_t * parent, int32_t n_cols);
    void         tree1seq_disarm(llama_seq_id seq) { tree1.erase(seq); }
    bool         tree1seq_armed(llama_seq_id seq) const;
    uint32_t     tree1seq_armed_cols() const;
    bool         tree1seq_live(const llama_ubatch * ubatch) const;
    uint32_t     tree1seq_live_cols(const llama_ubatch * ubatch) const;
    const int32_t * tree1seq_live_parent(const llama_ubatch * ubatch) const;
    bool         tree1seq_live_need_s_base(const llama_ubatch * ubatch) const;
    int32_t      tree1seq_live_s_base_row(const llama_ubatch * ubatch) const;
    int32_t      tree1seq_live_r_base_row(const llama_ubatch * ubatch) const;
    bool         tree1seq_commit(llama_context * lctx, llama_seq_id seq, const int32_t * path_cols, int32_t n);

    // GPU Tail Speculative Draft-Ahead (LLAMA_MTP_DRAFT_AHEAD=1): position-only commit for empty (0-layer) recurrent memory
    bool         ahead_can_stage  (llama_seq_id seq_id, llama_pos base_pos) const;
    bool         ahead_commit_rows(llama_seq_id seq_id, llama_pos base_pos, int32_t total);

    ggml_tensor * get_ingr_tree_l(int32_t il) const;
    ggml_tensor * get_s_tree_base_l(int32_t il) const;
    ggml_tensor * get_r_tree_l(int32_t il) const;
    ggml_tensor * get_p_tree_l(int32_t il) const;

    bool get_can_shift() const override;

    // state write/load

    void state_write(llama_io_write_i & io, llama_seq_id seq_id = -1, llama_state_seq_flags flags = 0) const override;
    // [CKPTBACK] how many tokens back state_write can go for seq_id (< 0: for any sequence, right after enough tokens)
    uint32_t state_back_max(llama_seq_id seq_id) const;
    void state_read (llama_io_read_i  & io, llama_seq_id seq_id = -1, llama_state_seq_flags flags = 0) override;

    uint32_t head = 0; // the location where the batch will be placed in the cache (see find_slot())
    uint32_t size = 0; // total number of cells, shared across all sequences
    uint32_t used = 0; // used cells (i.e. at least one seq_id)

    // number of recurrent-state snapshots per seq for rollback; tensors are widened to (1 + n_rs_seq) groups
    uint32_t n_rs_seq = 0;

    // per-seq rollback index
    std::vector<uint32_t> rs_idx;

    // RB1b: how many rollback snapshots behind the current head actually hold data written for
    // this sequence. rs_idx is only *clamped* to n_rs_seq, which says nothing about whether the
    // slot it selects was ever produced: a fresh sequence, a cleared slot, or a session restored
    // from a state file all have rs_idx == 0 but n_rs_seq slots of stale or foreign data behind
    // them. Without this bound a seq_rm rollback of r steps silently restores a state that never
    // existed -- the read-side twin of the writer bug fixed in 3772c377e.
    // Grows by the number of tokens a ubatch contributes for the seq (capped at n_rs_seq),
    // shrinks by the rollback distance when one is accepted, and is zeroed by every path that
    // invalidates the snapshots: clear(), rm_all, and state_read.
    std::vector<uint32_t> rs_valid;

    // [TAG_RECURRENT_KEEP_BASE] LLAMA_RS_KEEP_BASE=1 (ring layout only; the server sets it for copy mode): a ubatch
    // of K < n <= 2K tokens per seq writes its newest K - 1 groups only, so the plane that held the state BEFORE the
    // ubatch survives as group K - 1. A rollback of 1..K-2 tokens works as usual, and a rollback of exactly n tokens
    // (the whole ubatch) selects that plane: no state copy, no extra memory. rs_keep_n[seq] = n of such a ubatch
    // while that plane is still the pre-ubatch state (rs_valid == K - 2 and no pending rollback), else stale.
    bool rs_keep_base = false;
    std::vector<uint32_t> rs_keep_n;
    // rs_keep_next: the caller asked for this for the next decode only, a single ubatch of exactly that many tokens of
    // one sequence (llama_rs_keep_next), at any width. It also works on the shift layout: there the state before the
    // ubatch is copied to plane K - 1 on the card first (keep_base_copy), and the builders write K - 1 groups.
    uint32_t rs_keep_next = 0;
    bool keep_base_width(uint32_t n) const {
        return n > n_rs_seq + 1 && (n == rs_keep_next || (rs_keep_base && n <= 2 * (n_rs_seq + 1)));
    }
    static constexpr uint32_t KEEP_NEXT_MAX = 64;
    // widest ubatch keep_next() takes: 0 = this layout cannot keep the state before a ubatch
    uint32_t keep_next_max() const;
    bool     keep_next(uint32_t n_tokens); // false = refused; 0 ends the request
    bool     keep_base_copy(llama_seq_id seq_id);

    void set_rs_idx(llama_seq_id seq_id, uint32_t idx);

    // the seq gives up its cell: nothing pending and no snapshot may be left for the text that takes the seq id next
    void drop_rollback(llama_seq_id seq_id);

    // the pending rollback of a cell is applied by the ubatch that writes or moves it, for every seq that shares the cell
    void consume_rs_idx(uint32_t cell);

    // [TAG_RECURRENT_ROLLBACK_RING] ring-indexed snapshot groups. When true, rollback group g of
    // the data in cell c lives in plane (rs_base[c] + g) mod K (K = n_rs_seq + 1) of the widened
    // r_l/s_l tensors instead of plane g. A ubatch of n < K tokens then writes its newest n groups
    // at planes (b' + g), b' = (rs_base[src] + rollback - n) mod K, and the older groups stay where
    // they are -- no snapshot shift (get_snap_shift() == 0 in this mode). Only the archs whose
    // conv and state writers go through llm_build_delta_net_base opt in (see the constructor);
    // gdn_replay keeps the shift path.
    bool rs_ring = false;
    // LLAMA_RS_RING_ROWS=1: write ring snapshots with set_rows even when the ubatch fills the ring
    // (the first v0.4 form; A/B only, see get_n_written)
    bool rs_ring_rows_all = false;
    // [VSHIFT] LLAMA_RS_SHIFT_SKIP=1 (shift layout only, default off): a ubatch of n < K tokens does not move the
    // older snapshot groups back by n (snapshot_shift_gather/_write, one 3 MiB state copy per GDN layer and check).
    // Groups n..K-1 then hold stale history, so rs_valid is set to n - 1 (the groups this ubatch wrote) and a
    // deeper seq_rm is refused. A speculative check never rolls back its first row, so it never needs them.
    bool rs_shift_skip = false;

    // per data cell (index = cell whose planes hold the data, i.e. cells[i].src0): plane of
    // rollback group 0. Set when a ubatch writes the cell, 0 for rs_z, restored or cleared cells.
    std::vector<uint32_t> rs_base;

    // [CONVSPAN] LLAMA_INKLING2_CONV_SPAN=1 (Inkling 2, default off): single wide span plane per
    // cell of conv_span_cols = (d_conv - 1) + n_rs_seq columns per channel instead of (1 + n_rs_seq)
    // overlapping planes. Each ubatch writes one contiguous span of (d_conv - 1) + Kw - 1 columns
    // per channel, and rollback decrements rs_off[seq] instead of switching planes.
    bool                  conv_span      = false;
    uint32_t              conv_span_cols = 0;
    std::vector<uint32_t> rs_off;

    // [CONVSPAN] column offset in [0, n_rs_seq] pointing to the newest n_cols columns after a
    // ubatch of n_seq_tokens tokens per seq (Kw - 1 where Kw = min(n_seq_tokens, n_rs_seq + 1)).
    static uint32_t conv_span_offset_after_ubatch(uint32_t n_seq_tokens, uint32_t n_rs_seq);

    // DRC phase 2 (opt-in, env-gated by LLAMA_GDN_REPLAY): when true, `s_l` holds only the
    // authoritative state (no (1+n_rs_seq) widening) and `ingr_l` holds a per-seq ring of
    // n_rs_seq ggml_gated_delta_net emit_mode==1 ingredient slots instead. Rollback marks
    // `replay_len[seq]` (steps to replay from the ingredient ring) rather than calling
    // set_rs_idx. Only meaningful for GDN/KDA-style recurrent layers.
    bool gdn_replay = false;

    // [TAG_GDN_REPLAY_MOVE] LLAMA_GDN_REPLAY_MOVE=0: a ubatch never spans the cell of a seq outside it (more ubatches)
    bool gdn_replay_move = false;

    // [GDNONE] LLAMA_GDN_REPLAY_ONE (archs of gdn_replay_lanes; default on with gdn_replay on qwen35): one state per cell instead of two. s_l and
    // s_ckpt_l are the same rows and hold the checkpoint; the logical state is always checkpoint + ring[0, ckpt_span -
    // replay_len), so a decode folds the accepted slots in its own launch also when every draft was accepted, and the
    // state after the ubatch is not kept. Every width takes the static graph (replay_static_width), one token included.
    bool gdn_replay_one = false;

    // [TAG_GDN_REPLAY_LANES] LLAMA_GDN_REPLAY_LANES (default on, =0/off/false/no off): seqs with different pending
    // replays may share a ubatch of n >= n_rs_seq tokens per seq (the static verify graph). replay_w is then
    // [n_rs_seq, n_seqs] and s_copy_pair / s_copy_conv / the shift planes are set per lane (lane_seq), so 4 users
    // verify in one pass instead of one pass each. Only for archs whose replay goes through llm_build_delta_net_base
    // (qwen35, qwen35moe, qwen3next); others ignore the env and keep the strict rule.
    bool gdn_replay_lanes = false;

    // [TAG_GDN_REPLAY_LANES] counters for the log: ubatches, joint passes (lanes that differ in one ubatch) and why
    // seqs were left out of a ubatch (llama_batch_allocr::SPLIT_CUT_*)
    struct lanes_stats {
        uint64_t n_ubatch  = 0;
        uint64_t n_joint   = 0;
        uint64_t n_strict  = 0;
        uint64_t n_width   = 0;
        uint64_t n_tail    = 0;
        uint64_t n_bystand = 0;
    };
    mutable lanes_stats lstats;

    // per-seq pending replay length (0 = no replay pending); parallel to rs_idx, cleared on
    // full seq_rm/clear so a released slot can't leave a dangling replay for its next occupant.
    std::vector<uint32_t> replay_len;

    // gdn_replay: how many ingredient slots behind s_ckpt_l the ring holds for this seq, i.e.
    // the checkpoint's real span (0..n_rs_seq). The logical state of the sequence is
    //   s_ckpt + ring[0, ckpt_span - replay_len)
    // and s_l equals s_ckpt + ring[0, ckpt_span) unless s_stale says otherwise. A rollback may
    // reach at most ckpt_span - replay_len steps back (and no further than the conv snapshot
    // groups tracked by rs_valid). Maintained by the graph builder through
    // llama_memory_recurrent_context::consume_replay(), copied by seq_cp, zeroed by every path
    // that empties the ring.
    std::vector<uint32_t> ckpt_span;

    // gdn_replay: s_l does not hold the logical state and must be rebuilt from s_ckpt_l and the
    // ring on the next decode. Set by state_read (the blob carries the checkpoint and the ring,
    // not a materialized rolled-back state), cleared by consume_replay().
    std::vector<uint8_t> s_stale;

    // gdn_replay state blobs: top bit of a cell's serialized span = its s_l row is the logical
    // state (writer had no pending rollback and s_l was not stale)
    static constexpr uint32_t REPLAY_SPAN_S_EXACT = 0x80000000u;

    // gdn_replay: the span the ring holds behind the checkpoint after a ubatch of n_seq_tokens
    // tokens per seq -- the accepted prefix (ckpt_span - replay_len) plus the new tokens, capped
    // at the ring capacity. The graph input and replay_split::advance() both use it. A short ubatch
    // on the static graph (replay_static_width, n < n_rs_seq) re-bases the checkpoint to its start,
    // so the ring then holds just its n_seq_tokens tokens.
    static uint32_t replay_span_new(uint32_t ckpt_span, uint32_t replay_len, uint32_t n_seq_tokens, uint32_t n_rs_seq, bool one = false);

    // gdn_replay: whether a ubatch of n_seq_tokens tokens per seq takes the rollback-independent verify
    // graph (llm_graph_input_rs::replay_w): n >= n_rs_seq (LLAMA_GDN_REPLAY_STATIC=0 turns it off), and,
    // opt-in with LLAMA_GDN_REPLAY_SHORT=1, the short verify rounds 2 <= n < n_rs_seq of a drafter that
    // stopped early. Graph and bookkeeping must agree, so both ask here.
    static bool replay_static_width(uint32_t n_seq_tokens, uint32_t n_rs_seq, bool one = false);

    // [TAG_GDN_REPLAY_LANES] whether lanes with different pending replays may share a ubatch of n_seq_tokens per seq:
    // a static width of n >= n_rs_seq, or, with replay_short_join(), any short static width too.
    // replay_short_join(): LLAMA_GDN_REPLAY_SHORT=1 and LLAMA_GDN_REPLAY_SHORT_JOIN not 0 (default on with SHORT).
    // With SHORT off (or JOIN=0) replay_join_width(n) is exactly the old n >= n_rs_seq && replay_static_width(n).
    static bool replay_short_join(bool one = false);
    // [GDNONE] one state per sequence is wanted (LLAMA_GDN_REPLAY_ONE; default: replay, i.e. where two would be kept) and nothing that needs two is on
    static bool replay_one_wanted(llm_arch arch, bool replay);
    static bool replay_join_width(uint32_t n_seq_tokens, uint32_t n_rs_seq, bool one = false);

    // [FOLDAHEAD] LLAMA_GDN_FOLD_AHEAD=1 (default off): between a verify and the next one the accepted prefix of
    // every pending replay is folded into the checkpoint row on a separate backend stream while the drafter runs
    // (llama_context::gdn_fold_ahead). The checkpoint then IS the logical state and ckpt_span == replay_len (no
    // accepted slots left), so the static verify graph may drop its masked ring prefix (get_replay_no_prefix).
    // The conv history keeps its pending rollback (replay_len is untouched), only the delta-net state moves.
    static bool fold_ahead_enabled();
    // [FOLDAHEAD] adds to gf, per GDN layer, the fold of every listed seq whose accepted prefix is still pending
    // (need_base && ckpt_span > replay_len): checkpoint row <- checkpoint advanced by ring slots
    // [0, ckpt_span - replay_len), one K=1 replay call per seq and layer (the same call the graph's separate replay
    // makes). Returns the seqs it folded; *dev gets the device holding the rows. Seqs on a shared, moved or empty
    // cell are left alone (their next verify replays in-graph as before). Empty when the layout is not supported.
    std::vector<llama_seq_id> fold_ahead_build(ggml_context * ctx, ggml_cgraph * gf, const llama_seq_id * seqs, int n_seqs,
                                               ggml_backend_dev_t * dev) const;
    // host bookkeeping once the fold graph is launched: ckpt_span = replay_len (no accepted slot left to replay;
    // the conv history keeps its pending rollback, s_stale stays so the base is still read from the checkpoint)
    void fold_ahead_commit(const std::vector<llama_seq_id> & seqs);
    // [FOLDAHEAD] fit: worst-case bytes of one fold graph's intermediates (all n_seqs seqs with a full ring of
    // accepted slots, one layer's chains live at once, no reuse inside a chain) and the buffer type they live in;
    // {nullptr, 0} when fold-ahead cannot run on this memory (buffer type nullptr with bytes > 0 before allocation)
    std::pair<ggml_backend_buffer_type_t, size_t> fold_ahead_bytes(uint32_t n_seqs) const;
    // [FOLDAHEAD] process-wide count of verify ubatches whose graph took the prefix-free form (logged by the context)
    static void     fold_ahead_noprefix_bump();
    static uint64_t fold_ahead_noprefix_count();

    // [TAG_GDN_REPLAY_SPLIT] the replay subtree of a ubatch is built from one (replay_len,
    // ckpt_span, s_stale) -- see llama_memory_recurrent_context::get_replay_len() -- so seqs that
    // disagree on any of the three must not share a ubatch (a server with several slots
    // accepting different draft lengths). Each init_batch makes one of these per batch, hands
    // fn() to split_equal and calls advance() on every ubatch it keeps, which applies to a copy
    // what consume_replay() will do to the real values when that ubatch's graph runs, so later
    // ubatches of the same batch are grouped by the values they will actually see.
    // [TAG_GDN_REPLAY_LANES] with lanes on, compat also admits two seqs that both have >= n_rs_seq tokens in the
    // batch (relaxed), and split_equal's strict guard (strict_fn, n_mixed_min) keeps the real ubatch at that width.
    // Short static rounds (LLAMA_GDN_REPLAY_SHORT, n < n_rs_seq) join too with replay_short_join() (n_mixed_min 2;
    // set_input_shift moves K - max(n, r_s) conv groups per lane); with LLAMA_GDN_REPLAY_SHORT_JOIN=0 they stay strict.
    // No ubatch, mixed or not, may span the cell of a seq outside it (set_fn): find_slot moves such a cell, and only its
    // plane-0 conv row moves with it, so a rollback of tokens decoded before the move would read another seq's conv planes.
    // Not needed with gdn_replay_move: the graph then takes all its conv planes along (get_replay_move()).
    struct replay_split {
        bool     active   = false;
        bool     lanes    = false;
        bool     move     = false; // gdn_replay_move
        bool     one      = false; // gdn_replay_one
        uint32_t n_rs_seq = 0;

        std::vector<uint32_t> replay_len;
        std::vector<uint32_t> ckpt_span;
        std::vector<uint8_t>  s_stale;
        std::vector<uint32_t> n_tokens; // per seq, tokens in the batch (lanes only)

        // per seq: its cell as find_slot will see it, -1 = none or shared (cell unknown).
        // advance() applies the find_slot gather to it.
        std::vector<int32_t> tail;
        // per cell: the seq that owns it, -1 = empty, -2 = shared
        std::vector<int32_t> owner;
        // per seq: it has a state in some cell
        std::vector<uint8_t> has_cell;

        lanes_stats * stats = nullptr;

        void count_tokens(const llama_batch & batch);

        bool strict(llama_seq_id a, llama_seq_id b) const;
        bool compat(llama_seq_id a, llama_seq_id b) const;
        bool set_ok(const std::vector<llama_seq_id> & seqs) const;
        void advance(const llama_ubatch & ubatch, uint32_t split_cut = 0);

        // the split_equal filter, or nullptr when the constraint does not apply
        llama_batch_allocr::seq_compat_fn fn() const;
        // the split_equal width guard (strict, n_mixed_min), or nullptr / 0 without lanes
        llama_batch_allocr::seq_compat_fn strict_fn() const;
        uint32_t n_mixed_min() const { return !lanes ? 0 : one && replay_short_join(one) ? 1u : replay_short_join(one) && n_rs_seq > 2 ? 2u : n_rs_seq; }
        // the split_equal bystander guard, or nullptr when a moved cell keeps its rows
        llama_batch_allocr::seq_set_fn set_fn() const;
    };

    // logs once when the batch's seqs disagree
    replay_split make_replay_split(const llama_batch_allocr & balloc) const;

    // computed before each graph build
    uint32_t n = 0;

    // first zero-ed state
    int32_t rs_z = -1;

    // TODO: optimize for recurrent state needs
    struct mem_cell {
        llama_pos pos  = -1;
        int32_t   src  = -1; // used to know where states should be copied from
        int32_t   src0 = -1; // like src, but only used when setting the inputs (allowing to copy once)
        int32_t   tail = -1;

        // largest rollback whose snapshot the last ubatch guarantees: a ubatch of n <= n_rs_seq + 1 tokens
        // writes snapshots 0..n-1, a longer one only guarantees the final state (ggml_gated_delta_net)
        uint32_t rs_max = 0;

        std::set<llama_seq_id> seq_id;

        bool has_seq_id(const llama_seq_id & id) const {
            return seq_id.find(id) != seq_id.end();
        }

        bool is_empty() const {
            return seq_id.empty();
        }

        bool is_same_seq(const mem_cell & other) const {
            return seq_id == other.seq_id;
        }
    };

    std::vector<mem_cell> cells;

    // per layer
    std::vector<ggml_tensor *> r_l;
    ggml_tensor * r_all = nullptr; // [CONVGATHER] {n_embd_r, rows, n_layer}: r_l[i] is plane i (LLAMA_INKLING2_CONV_GATHER=1)
    std::vector<ggml_tensor *> s_l;
    // a second conv history that must stay replicated across devices, so it cannot share the r row
    std::vector<ggml_tensor *> p_l;

    // per layer, only allocated when gdn_replay is true: [n_embd_s_ingredient() * n_rs_seq, mem_size]
    // -- one row per cell holding that cell's n_rs_seq ingredient slots back to back, slot 0 the
    // oldest (chronological). A row per cell (rather than a slot-major plane) lets build_rs gather
    // and relocate a sequence's whole ring with the same s_copy machinery as its state, and lets
    // state_write serialise it as one contiguous row.
    std::vector<ggml_tensor *> ingr_l;

    // per layer, only allocated when gdn_replay is true: [n_embd_s(), mem_size] -- the state as of
    // ckpt_span[seq] tokens before the end of the last decode (the oldest edge of the retained
    // window). Replay must start from THIS, not from s_l: by the time a rollback is discovered, s_l
    // already holds the (now known-wrong) optimistic "everything got accepted" final state, and the
    // delta-net rank-1 update is not stably invertible (Sherman-Morrison exists, but its
    // denominator 1 - beta*|k|^2 sits near zero for normalized k and beta near 1). Replaying
    // ingredients only ever moves state forward, so the checkpoint to replay from must predate the
    // whole uncertain trailing window, not follow it.
    std::vector<ggml_tensor *> s_ckpt_l;

    // [Q4-GDN-FAST-COMMIT] Ping-pong zero-snapshot verify + 1-launch batched rollback/commit.
    // On eligible F32 S_v=128 CUDA GDN caches with n_rs_seq >= 2: s_l ping-pongs head state
    // between plane 0 and plane 1 (tracked by fast_s_plane[cell]), while plane 2 holds compact
    // (k, v, g, beta) ingredients for 1-launch all-layer replay on rollback.
    struct fast_verify_state {
        bool      active     = false;
        int32_t   cell       = -1;
        uint8_t   base_plane = 0;
        uint8_t   head_plane = 0;
        uint8_t   ingr_plane = 2;
        uint32_t  n_tokens   = 0;
        uint32_t  pending_rb = 0;
        uint32_t  flushed_rb = 0;
        llama_pos pos_end    = -1;
    };
    bool                           fast_ssm_verify = false;
    std::vector<uint8_t>           fast_s_plane;
    std::vector<fast_verify_state> fast_verify;
    ggml_backend_t                 fast_cuda_be = nullptr;

    void set_cuda_backend(ggml_backend_t be) { fast_cuda_be = be; }
    void bind_tapefold_backend(ggml_backend_t be);
    bool is_fast_verify_ubatch(const llama_ubatch & ubatch) const;
    bool flush_fast_verify(bool commit_conv, bool sync = false, llama_seq_id seq_only = -1, bool normalize_plane0 = false);

    // [GDP-TAPEFOLD] Deferred tape-folding + single-kernel SMEM-fused GDP (NemoChonk, LLAMA_M5_GDP_TAPEFOLD=1):
    // Keeps 1 committed plane in s_l and r_l (never polluted by unverified verify tokens), plus a fixed-capacity
    // 2-bank verify tape (<= GGML_GDP_TAPE_MAX_TOK = 8 tokens per bank, 0 prefill scaling) in gdp_tape_l.
    struct gdp_tapefold_state {
        bool     active       = false;
        int32_t  cell         = -1;
        uint32_t n_tokens     = 0;
        uint32_t pending_rb   = 0;
        uint8_t  tape_bank    = 0;
        uint8_t  pending_mask = 0;
    };
    bool                                        gdp_tapefold = false;
    std::vector<gdp_tapefold_state>             gdp_tf;
    std::vector<ggml_tensor *>                  gdp_tape_l;
    std::vector<ggml_tensor *>                  gdp_params_l;
    std::vector<const ggml_tensor *>            gdp_conv_w_l;
    std::map<ggml_backend_dev_t, ggml_backend_t> gdp_tf_backends;

    bool is_gdp_tapefold_ubatch(const llama_ubatch & ubatch) const;
    bool flush_gdp_tapefold(llama_seq_id seq_only = -1, bool sync = false);

    // Opt-in lazy per-slot VMM state (LLAMA_SLOT_STATE_LAZY=1): maps 2 MiB VMM pages only for active cells (0 MiB idle).
    bool   lazy_slot_state_on()  const { return !lazy_bufs.empty(); }
    size_t lazy_mapped_bytes()   const;
    size_t lazy_reserved_bytes() const;
    bool   lazy_sync_cells(bool include_ubatch, bool allow_unmap, uint32_t force_upto = 0);

private:
    //const llama_model & model;
    const llama_hparams & hparams;

    const uint32_t n_seq_max = 1;
    const bool hydra_active  = false;

    // ggml contexts for the RS cache along with the allocated backend buffers:
    llama_memory_bufs ctxs_bufs;

    // Immutable per-layer static constants [ssm_norm, dt_b, ssm_a] for GDP-TAPEFOLD.
    // Kept separate from ctxs_bufs so clear(data=true) never zeroes static model weights.
    llama_memory_bufs gdp_params_bufs;

    // LLAMA_SLOT_STATE_LAZY=1: per-device elastic VMM buffers and their owned non-view tensors
    struct lazy_vmm_tensor {
        ggml_tensor * t        = nullptr;
        uint32_t      n_planes = 1; // rows / size
        uint32_t      n_slices = 1; // ne[2] (for 3D r_all)
    };
    struct lazy_vmm_buf {
        ggml_backend_buffer_t        buf = nullptr;
        std::vector<lazy_vmm_tensor> tensors;
    };
    std::vector<lazy_vmm_buf> lazy_bufs;
    std::vector<uint8_t>      lazy_mapped; // per cell: 1 if currently mapped in VMM

    bool q4s_tree_on         = false;
    bool nano_hybrid_tree_on = false;
    bool tree1seq_arch_ok    = false;

    struct tree1seq_state {
        std::vector<int32_t> parent;
        std::vector<int32_t> depth;
        const llama_pos *    ub_pos       = nullptr;
        uint32_t             n_seq_tokens = 0;
        uint32_t             t_tree0      = 0;
        llama_pos            pos0         = 0;
        int32_t              cell_id      = -1;
        int32_t              s_base_row   = 0;
        int32_t              r_base_row   = 0;
        bool                 need_s_base  = false;
        bool                 armed        = false;
        bool                 recorded     = false;
        bool                 live         = false;
    };
    std::map<llama_seq_id, tree1seq_state> tree1;

    // TREE1SEQ staging buffers (reserved at ctor when LLAMA_TREE1SEQ=1, else lazily at arm time; 0 bytes when off)
    struct tree_staging_bufs {
        std::vector<ggml_context_ptr>        ctxs;
        std::vector<ggml_backend_buffer_ptr> bufs;
        void clear() {
            bufs.clear();
            ctxs.clear();
        }
    };
    tree_staging_bufs          tree_ingr_bufs;
    tree_staging_bufs          tree_s_base_bufs;
    tree_staging_bufs          tree_r_bufs;
    tree_staging_bufs          tree_p_bufs;
    std::vector<ggml_tensor *> ingr_tree_l;
    std::vector<ggml_tensor *> s_tree_base_l;
    std::vector<ggml_tensor *> r_tree_l;
    std::vector<ggml_tensor *> p_tree_l;
    uint32_t                   tree_cap_cols = 0;
    uint32_t                   tree_cap_nt   = 0;

    bool ensure_tree_staging(uint32_t n_cols, uint32_t n_seq_tokens, bool need_s_base);
    const tree1seq_state * tree1seq_find_live(const llama_ubatch * ubatch) const;
    bool try_tree1seq_fast_commit(
            llama_context              * lctx,
            const tree1seq_state       & t,
            const int32_t              * path_cols,
            int32_t                      n,
            int64_t                      n_snap,
            bool                         preserve_ring,
            uint32_t                     b_new,
            bool                         has_ple,
            const std::vector<int32_t> & conv_idxs,
            const std::vector<int32_t> & p_conv_idxs);

    // true if no layers - can happen if the layer filter removes all layers
    bool is_empty() const;

    size_t total_size() const;

    size_t size_r_bytes() const;
    size_t size_s_bytes() const;
    size_t size_p_bytes() const;

    void state_write_meta(llama_io_write_i & io, const std::vector<std::pair<uint32_t, uint32_t>> & cell_ranges, llama_seq_id seq_id = -1, uint32_t back = 0) const;
    // cell_ranges_r selects the r (conv) rows -- a rollback snapshot group when one is pending;
    // cell_ranges_s selects the s rows (no widening under gdn_replay, so its own list).
    void state_write_data(llama_io_write_i & io, const std::vector<std::pair<uint32_t, uint32_t>> & cell_ranges_r, const std::vector<std::pair<uint32_t, uint32_t>> & cell_ranges_s) const;

    // gdn_replay only: the checkpoint row, the ingredient ring row and the checkpoint's span per
    // cell. Written after the s rows; a blob without it cannot be restored into a replay context.
    void state_write_replay(llama_io_write_i & io, const std::vector<std::pair<uint32_t, uint32_t>> & cell_ranges_s, const std::vector<uint32_t> & cell_spans) const;

    // conv_span only: per-cell column offset (rs_off) and valid rollback depth (rs_valid).
    void state_write_conv_span(llama_io_write_i & io, const std::vector<uint32_t> & cell_offs, const std::vector<uint32_t> & cell_valid) const;

    bool state_read_meta(llama_io_read_i & io, uint32_t cell_count, llama_seq_id dest_seq_id = -1);
    bool state_read_data(llama_io_read_i & io, uint32_t cell_count);
    bool state_read_replay(llama_io_read_i & io, uint32_t cell_count);
    bool state_read_conv_span(llama_io_read_i & io, uint32_t cell_count);

    void state_clear(llama_seq_id seq_id, uint32_t cell_head, uint32_t cell_count);
};

class llama_memory_recurrent_context : public llama_memory_context_i {
public:
    // used for errors
    llama_memory_recurrent_context(llama_memory_status status);

    // used to create a full-cache or update context
    llama_memory_recurrent_context(
            llama_memory_recurrent * mem);

    // used to create a batch processing context from a batch
    llama_memory_recurrent_context(
            llama_memory_recurrent * mem,
            std::vector<llama_ubatch> ubatches);

    virtual ~llama_memory_recurrent_context();

    //
    // llama_memory_context_i
    //

    bool next()  override;
    bool apply() override;

    llama_memory_status  get_status() const override;
    const llama_ubatch & get_ubatch() const override;

    // [B1] layer-major prefill: find_slot()'s metadata (head, n, used, rs_z, cells) and the pending rollback groups
    // (rs_idx) per ubatch. Not with the rollback ring or gdn_replay, whose inputs have other side effects per ubatch.
    bool b1_supported() const override;
    void b1_save() override;
    bool b1_seek(size_t i) override;
    bool b1_has_views() const { return !b1_views.empty(); }
    // [INKB1] find_slot()'s metadata before the call's first apply, put back when none of its graphs has started
    void b1_undo_mark();
    void b1_undo();

    //
    // llama_memory_recurrent_context specific API
    //

    uint32_t get_n_rs() const;
    uint32_t get_head() const;
    int32_t  get_rs_z() const;
    bool     get_rs_in_place() const; // two or more sequences and each one's state lies in its own cell: read it there instead of gathering a copy
    bool     get_rs_own_cells() const; // two or more sequences with rollback groups, each one in the cell it was in before
    uint32_t get_size() const;

    ggml_tensor * get_r_l(int32_t il) const;
    ggml_tensor * get_r_all() const; // [CONVGATHER] nullptr unless every layer's conv state is a plane of one tensor
    ggml_tensor * get_s_l(int32_t il) const;
    ggml_tensor * get_ingr_l(int32_t il) const;    // nullptr unless mem->gdn_replay
    bool          get_gdn_replay() const;            // mem->gdn_replay and not a full-state context
    ggml_tensor * get_s_ckpt_l(int32_t il) const;  // nullptr unless mem->gdn_replay
    ggml_tensor * get_p_l(int32_t il) const;

    int32_t s_copy(int i) const;

    // DRC phase 2: pending replay length for the (single, in the n_seq_max==1 case) sequence
    // in the current ubatch, or 0 if none. Used by can_reuse() and the graph builder.
    uint32_t get_replay_len() const;

    // DRC phase 2: the checkpoint's span for the sequence in the current ubatch (see
    // llama_memory_recurrent::ckpt_span), and whether s_l is stale for it. With several lanes
    // the maximum span / any-stale is taken, same as get_replay_len(); init_batch keeps lanes
    // that disagree in separate ubatches ([TAG_GDN_REPLAY_SPLIT]), get_ckpt_span() logs once if
    // one gets through anyway -- the replay subtree has one shape per graph.
    uint32_t get_ckpt_span() const;
    bool     get_s_stale()   const; // always true with gdn_replay_one: s_l is the checkpoint
    bool     get_cells_moved() const; // replay mode: a seq of the ubatch writes another cell than the one it reads
    bool     get_replay_one() const;
    uint32_t get_n_rs_seq()  const;

    // [TAG_GDN_REPLAY_LANES] mem->gdn_replay_lanes and not a full-state context
    bool get_replay_lanes() const;
    // [FOLDAHEAD] every seq of the ubatch has an all-zero replay mask (no accepted slot to replay: the replay base
    // already is the logical state), so the static verify graph may skip the masked ring prefix. false when the
    // fold-ahead flag is off (the graph keeps the prefix, as before).
    bool get_replay_no_prefix() const;
    // seq of s_copy row i (the cell head + i, as s_copy() reads it), -1 for an empty cell
    llama_seq_id lane_seq(int i) const;
    // per-seq pending replay; seq < 0 gives 0 / 0 / false (all-zero w, state row)
    uint32_t replay_len_seq(llama_seq_id seq) const;
    uint32_t ckpt_span_seq(llama_seq_id seq)  const;
    bool     s_stale_seq(llama_seq_id seq)    const;

    // [TAG_RECURRENT_ROLLBACK_SHIFT] number of older snapshot groups (conv in both modes, the
    // recurrent state in the non-replay mode) the builder must move back by n_seq_tokens for the
    // current ubatch: K - max(n_seq_tokens, pending rollback) when n_seq_tokens < K = n_rs_seq + 1,
    // else 0, for the lane with the smallest pending rollback (lanes with a deeper one move fewer
    // groups; set_input_shift makes the rest no-ops). The op only rewrites the newest min(n, K) groups, so without the move group g
    // holds the state g tokens behind the PREVIOUS head after a short ubatch, and a rollback of
    // exactly one short batch (the multi-seq test's shape) restores a state that never existed.
    // Never nonzero on the speculative verify path (n = n_draft + 1 = K).
    uint32_t get_snap_shift() const;

    // [TAG_RECURRENT_ROLLBACK_SHIFT] true on the shift layout when the cells of this ubatch include extra cells (see find_slot).
    // build_rs moves only the logical plane of an extra cell, so the older groups of all these cells then go through the older-group copy below.
    // That copy reads them before build_rs writes, the snapshot shift would read them after.
    bool get_shift_extra() const;

    // [TAG_GDN_REPLAY_MOVE] the same for gdn_replay (gdn_replay_move): the conv rows of all planes of the extra cells, and the older
    // groups of the ubatch's own seqs, go through one gather and one scatter in build_rs_conv. The other rows of a cell (state,
    // checkpoint, ring) have no planes and move with build_rs's extra-state copy, and the pending rollback stays with the seq.
    bool     get_replay_move() const;
    uint32_t get_n_moved()     const; // rows of that copy, 0 = no extra cells
    void     fill_replay_move(const int32_t * copy, int32_t * src, int32_t * dst) const;

    // [TAG_RECURRENT_ROLLBACK_RING] ring mode accessors (all 0/false when rs_ring is off)
    bool     get_rs_ring()   const;
    // snapshot groups this ubatch writes through set_rows at ring rows: min(n_seq_tokens, K) for a
    // short ubatch (n < K), 0 for a ubatch that fills the ring (n >= K): that one re-bases every
    // written cell to plane 0, so its groups land at the static planes (group g at plane g) and the
    // builders write them with the plain strided copies of the non-ring path -- no row inputs, no
    // per-slot gather (LLAMA_RS_RING_ROWS=1 keeps the set_rows form for every ubatch, for A/B)
    uint32_t get_n_written() const;
    // [TAG_RECURRENT_KEEP_BASE] snapshot groups the static layout writes for a ubatch of n tokens per sequence:
    // min(n, K), or K - 1 when the plane of the last group holds the state before the ubatch
    uint32_t get_n_groups(uint32_t n_seq_tokens) const;
    bool     get_keep_base() const;
    uint32_t get_n_older()   const; // rows of the older-group copy for relocated cells ((K - n) per moved seq)
    // the rows of that copy for get_shift_extra(), from the read rows `copy` [n_rs] returned by s_copy()
    void fill_rs_shift(const int32_t * copy, int32_t * old_src, int32_t * old_dst) const;
    // one-shot input fill for ring mode, replacing the s_copy(i) loop: `copy` [n_rs] read rows
    // (plane (base + rollback) of the source cell), `wr` [n_written * n_seqs] write rows for group
    // g at [g * n_seqs + s], `wr_conv[j]` [n_seqs] the same rows of group n_written - 1 - j (oldest
    // group first, the order build_conv_state's source windows have), `old_src`/`old_dst` [n_older]
    // the rows to copy for the older groups of seqs whose data moves cells this ubatch. `wr` and
    // `wr_conv` are nullptr when get_n_written() == 0.
    // Side effects (once per ubatch, like s_copy): rs_idx reset, rs_base of the written cells set.
    void fill_rs_ring(int32_t * copy, int32_t * wr, int32_t * const * wr_conv, int32_t * old_src, int32_t * old_dst) const;

    // [CONVSPAN] single-plane wide conv-state span accessors
    bool     get_conv_span()      const;
    uint32_t get_conv_span_cols() const;
    // one-shot input fill for conv_span mode: fills copy[0..n_rs-1] with plane-0 source cells and
    // col_off[0..n_col_off-1] with each lane's current column offset (rs_off), then updates rs_off of
    // every sequence written by this ubatch to Kw - 1 (bystanders keep their offset unchanged).
    void fill_conv_span(int32_t * copy, int32_t * col_off, uint32_t n_col_off = 0) const;

    // DRC phase 2: mark the pending replay as consumed and record the span the graph just
    // built leaves behind the checkpoint. Called exactly once per decode, after the graph has
    // been built (every GDN layer reads get_replay_len()/get_ckpt_span() during build). Mirrors
    // s_copy_idx()'s consume-and-clear of rs_idx: without it the first partial rejection latches
    // a rollback that is re-applied on every later decode, so the recurrent state permanently
    // trails the token stream.
    void consume_replay(uint32_t new_span) const;

    // [Q4-GDN-FAST-COMMIT] accessors and input fill for ping-pong verify + separated conv/s planes
    bool get_fast_ssm_verify() const;
    bool get_fast_verify()     const;
    void fill_fast_ssm_verify(int32_t * s_copy_s, int32_t * s_copy_conv_p, int32_t * wr) const;
    void clear_fast_ssm_verify_b1() const;

    // [GDP-TAPEFOLD] accessors and per-step control-block fill
    bool          get_gdp_tapefold()              const;
    bool          is_gdp_tapefold_live()          const;
    ggml_tensor * get_gdp_tape_l(int32_t il)      const;
    ggml_tensor * get_gdp_params_l(int32_t il)    const;
    void          fill_gdp_tapefold_ctrl(int32_t * ctrl_out, const llama_ubatch & ubatch) const;

    // TREE1SEQ (N1/N2)
    bool            tree1seq_live(const llama_ubatch * ubatch) const override;
    uint32_t        get_tree_n_cols(const llama_ubatch * ubatch) const;
    const int32_t * get_tree_parent(const llama_ubatch * ubatch) const;
    bool            tree1seq_need_s_base(const llama_ubatch * ubatch) const;
    int32_t         tree1seq_s_base_row(const llama_ubatch * ubatch) const;
    int32_t         tree1seq_r_base_row(const llama_ubatch * ubatch) const;
    ggml_tensor *   get_ingr_tree_l(int32_t il) const;
    ggml_tensor *   get_s_tree_base_l(int32_t il) const;
    ggml_tensor *   get_r_tree_l(int32_t il) const;
    ggml_tensor *   get_p_tree_l(int32_t il) const;

private:
    const llama_memory_status status;

    llama_memory_recurrent * mem;

    size_t i_next = 0;

    std::vector<llama_ubatch> ubatches;

    //
    // data needed for building the compute graph for the current ubatch:
    // TODO: extract all the state like `head` and `n` here
    //

    const bool is_full = false;

    struct b1_view {
        uint32_t head = 0;
        uint32_t n    = 0;
        uint32_t used = 0;
        int32_t  rs_z = -1;
        std::vector<llama_memory_recurrent::mem_cell> cells;
        std::vector<uint32_t> rs_idx; // pending rollback group per sequence, as the normal order's ubatch sees it
        std::vector<uint32_t> rs_off; // conv_span column offset per sequence, as the normal order's ubatch sees it
        std::vector<uint32_t> replay_len; // gdn_replay bookkeeping per sequence, as the normal order's ubatch sees it
        std::vector<uint32_t> ckpt_span;
        std::vector<uint8_t>  s_stale;
        std::vector<uint8_t>  fast_s_plane;
        std::vector<llama_memory_recurrent::fast_verify_state> fast_verify;
    };
    std::vector<b1_view> b1_views;
    b1_view b1_pre;            // [INKB1] b1_undo_mark
    bool    b1_pre_on = false;
};
