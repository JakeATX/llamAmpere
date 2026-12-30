#pragma once

#include "llama-expmix.h"
#include "llama-moe-bucket.h"
#include "llama-arch.h"
#include "llama-batch.h"
#include "llama-hydra.h"
#include "llama-inklsa.h"
#include "llama-lsa.h"
#include "llama-hparams.h"
#include "llama-adapter.h"

#include <cstdint>
#include <cstdlib>
#include <vector>
#include <memory>
#include <set>
#include <functional>
#include <atomic>
#include <map>
#include <unordered_map>
#include <tuple>

struct ggml_cgraph;
struct ggml_context;
struct ggml_tensor;

// W-WSTABLE-GRAPH: GGML_CUDA_WSTABLE (width-stable verify mask, ggml-cuda/wstable.cuh) as the graph sees it; bit 128
// keeps the <= 8-token graph form (fused loop gate, SUM_ROWS expert sum) at 9..64 tokens. Default 0 = off.
#define LLAMA_WSTABLE_MAX_T     64
#define LLM_KQ_MASK_F16_ROWS    64 // cparams.kq_mask_packed_prompt: batches of more rows have a mask of one bit per cell
#define LLAMA_WSTABLE_HEAD_MISC 32u  // ggml-cuda bit 32: slices LOOP_GATE (and the head / router) at 9..64 tokens
#define LLAMA_WSTABLE_GRAPH     128u
uint32_t llama_wstable_mask();
// True when bit 128 is on and n_tokens is in 9..LLAMA_WSTABLE_MAX_T; logs `what` once.
bool llama_wstable_graph(int64_t n_tokens, const char * what);
// WST256: ggml-cuda bit 256 (INKGLUE grouped Q8_0 products sliced at 9..64 columns) also keeps the model's <= 8-token
// node order there (Inkling: the products sharing an input back to back). True when bit 256 is on and n_tokens is in
// 9..LLAMA_WSTABLE_MAX_T; logs `what` once.
#define LLAMA_WSTABLE_GROUP     256u
bool llama_wstable_group(int64_t n_tokens, const char * what);

// [MTPKVC] LLAMA_MTP_MIXED_KVONLY=1 (default unset = off): compute only K/V for catch-up rows riding in an MTP draft batch
bool llama_mtp_mixed_kvonly_enabled();

// Maps a folded model weight to the activation-side transform applied
// immediately before the matmul: optional sign flip, then the normalized
// blockwise Hadamard rotation.
struct llama_hadamard_transform {
    ggml_tensor * rot;
    ggml_tensor * signs; // nullptr for identity sign mode
    // when perm_rep > 1 the activation arrives with its feature axis in tiled
    // head order [hd, nk, rep] and must be permuted to the grouped order
    // [hd, rep, nk] the fold was computed in, before signs and rotation
    int64_t perm_hd  = 0;
    int64_t perm_nk  = 0;
    int64_t perm_rep = 0;
};
using llama_hadamard_rotations = std::unordered_map<const ggml_tensor *, llama_hadamard_transform>;

struct llama_cparams;
struct llama_model;
struct llama_layer;
struct llama_model;
struct llama_prec_policy;
struct llama_hadamard;
struct llama_lsa_idx_slot;

class llama_moe_cache;
class llama_ink_stream;
class llama_peer_experts;
class llama_ple_prefetch;
class llama_moe_dual_prefill;

struct llama_memory_context_i;

class llama_kv_cache_context;
class llama_kv_cache_dsa_context;
class llama_kv_cache_dsa_iswa_context;
class llama_kv_cache_msa_context;
class llama_kv_cache_dsv4_raw_context;
class llama_kv_cache_dsv4_context;

// [CPYNODE] per-context proof-of-engagement state for LLAMA_GDN_STATE_DST (owned by llama_context)
struct llm_gdn_state_dst_stats {
    std::atomic<bool>     logged{false};
    std::atomic<bool>     guard_logged{false};
    std::atomic<uint64_t> builds{0};
    std::atomic<uint64_t> builds_since_reset{0};
    std::atomic<uint64_t> nodes{0};
};

class llama_kv_cache_iswa_context;
class llama_memory_recurrent_context;
class llama_memory_hybrid_context;
class llama_memory_hybrid_iswa_context;

// certain models (typically multi-modal) can produce different types of graphs
enum llm_graph_type {
    LLM_GRAPH_TYPE_DEFAULT,
    LLM_GRAPH_TYPE_ENCODER,
    LLM_GRAPH_TYPE_DECODER,
    LLM_GRAPH_TYPE_DECODER_MTP,
};

enum llm_fused_op {
    LLM_FUSED_OP_FLASH_ATTN,
    LLM_FUSED_OP_FLASH_ATTN_KV_ROWS,
    LLM_FUSED_OP_GDN_AR,
    LLM_FUSED_OP_GDN_CH,
    LLM_FUSED_OP_LIGHTNING_INDEXER,
    LLM_FUSED_OP_DSV4_HC_PRE,
    LLM_FUSED_OP_DSV4_HC_COMB,
    LLM_FUSED_OP_DSV4_HC_POST,
    LLM_FUSED_OP_TOP_K_MASK,
    LLM_FUSED_OP_CONV_2D_DW,
};


enum llm_ffn_op_type : int {
    LLM_FFN_NONE = 0,           // sentinel: unset; archs must assign before use
    LLM_FFN_SILU,
    LLM_FFN_GELU,
    LLM_FFN_GELU_ERF,
    LLM_FFN_RELU,
    LLM_FFN_RELU_SQR,
    LLM_FFN_SWIGLU,
    LLM_FFN_GEGLU,
    LLM_FFN_GEGLU_ERF,
    LLM_FFN_REGLU,
    LLM_FFN_SWIGLU_OAI_MOE,
    LLM_FFN_SITU,           // kimi-k3
};

enum llm_ffn_gate_type {
    LLM_FFN_SEQ,
    LLM_FFN_PAR, // ffn_gate is parallel to ffn_up
};

enum llm_norm_type {
    LLM_NORM,
    LLM_NORM_RMS,
    LLM_NORM_GROUP,
};

// TODO: tmp - need something better to pass the data from the encoder to the decoder
struct llama_cross {
    // the output embeddings from the encoder as a ggml tensor
    // TODO: this needs more work to be correct, for now copy the embeddings data to host memory
    //       ref: https://github.com/ggml-org/llama.cpp/pull/11213#discussion_r1969892524
    //ggml_tensor * t_embd = nullptr;

    int64_t n_embd = 0;
    int64_t n_enc  = 0;

    // embeddings data copied to host memory (tmp)
    std::vector<float> v_embd;

    // needed to construct the cross-attention mask in the decoder
    std::vector<std::set<llama_seq_id>> seq_ids_enc;
};

struct llm_graph_params;

//
// llm_graph_input
//

class llm_graph_input_i {
public:
    llm_graph_input_i() {
        const char * LLAMA_GRAPH_INPUT_DEBUG = getenv("LLAMA_GRAPH_INPUT_DEBUG");
        debug = LLAMA_GRAPH_INPUT_DEBUG ? atoi(LLAMA_GRAPH_INPUT_DEBUG) : 0;
    }

    virtual ~llm_graph_input_i() = default;

    virtual void set_input(const llama_ubatch * ubatch) = 0;

    // return true if the resulting input tensors using the provided graph parameters would be
    //   the same as the previous input tensors that we have currently stored in the object
    virtual bool can_reuse(const llm_graph_params & params) {
        // returning false here by default will prevent from reusing the graph if the check
        //   for the input type has not been implemented yet
        GGML_UNUSED(params);
        return false;
    }

    // return true if set_input writes device buffers out-of-band (e.g. cudaStreamPerThread) relative to compute
    virtual bool sync_before_set_inputs() const {
        return false;
    }
protected:
    // env: LLAMA_GRAPH_INPUT_DEBUG
    int debug = 0;
};

using llm_graph_input_ptr = std::unique_ptr<llm_graph_input_i>;

class llm_graph_input_embd : public llm_graph_input_i {
public:
    llm_graph_input_embd(int64_t n_embd) : n_embd(n_embd) {}
    virtual ~llm_graph_input_embd() = default;

    void set_input(const llama_ubatch * ubatch) override;

    bool can_reuse(const llm_graph_params & params) override;

    ggml_tensor * tokens       = nullptr; // I32 [n_batch]
    ggml_tensor * embd         = nullptr; // F32 [n_embd, n_batch]
    ggml_tensor * mixed_tokens = nullptr; // I32 [n_tok_rows], mixed path: ids of the token rows
    ggml_tensor * mixed_slots  = nullptr; // I64 [n_tok_rows], mixed path: batch index of the token rows
    ggml_tensor * mixed_embd   = nullptr; // F32 [n_embd, n_batch], mixed path: embd rows, token rows are overwritten
    ggml_tensor * scale_rows   = nullptr; // F32 [1, n_batch], per-row scale: scale_tok for token rows, 1 for embd rows
    ggml_tensor * embd_rows    = nullptr; // I32 [n_batch], embd row path: rows of ctx_other's layer input device buffer

    float scale_tok = 1.0f;

    const int64_t n_embd = 0;
};

// similar to llm_graph_input_embd but with an additional hidden state input, fed from ubatch.embd_state
class llm_graph_input_embd_h : public llm_graph_input_i {
public:
    llm_graph_input_embd_h(int64_t n_embd, int64_t n_embd_state) : n_embd(n_embd), n_embd_state(n_embd_state) {}
    virtual ~llm_graph_input_embd_h() = default;

    void set_input(const llama_ubatch * ubatch) override;

    bool can_reuse(const llm_graph_params & params) override;

    ggml_tensor * tokens = nullptr; // I32 [n_batch]
    ggml_tensor * embd   = nullptr; // F32 [n_embd, n_batch]
    ggml_tensor * h      = nullptr; // F32 [n_embd_state, n_batch], the host input or the rows gathered with h_rows
    ggml_tensor * h_rows = nullptr; // I32 [n_batch], rows of the h_nextn device buffer of ctx_state_src, nullptr on the host path
    bool h_device = false; // fork: the context supplies hidden rows by backend copy
    // [RTPORT] LLAMA_MTP_PIPELINE: the token embedding row as a device input, written on the stream by the
    // context (llama_context::mtp_pipe_input) instead of a host get_rows; F32 [n_embd_inp, 1], or nullptr
    ggml_tensor * tok_row = nullptr;

    const int64_t n_embd       = 0;
    const int64_t n_embd_state = 0;
};

// original batch index of each ubatch token, used as set_rows destination rows
class llm_graph_input_batch_idxs : public llm_graph_input_i {
public:
    llm_graph_input_batch_idxs() = default;
    virtual ~llm_graph_input_batch_idxs() = default;

    void set_input(const llama_ubatch * ubatch) override;

    bool can_reuse(const llm_graph_params & params) override;

    ggml_tensor * idxs = nullptr; // I64 [n_batch]
};

class llm_graph_input_pos : public llm_graph_input_i {
public:
    llm_graph_input_pos(uint32_t n_pos_per_embd, llama_rope_section_order rope_section_order = LLAMA_ROPE_SECTION_ORDER_TYXZ)
        : n_pos_per_embd(n_pos_per_embd), rope_section_order(rope_section_order) {}
    virtual ~llm_graph_input_pos() = default;

    void set_input(const llama_ubatch * ubatch) override;

    bool can_reuse(const llm_graph_params & params) override;

    ggml_tensor * pos = nullptr; // I32 [n_batch]

    const uint32_t n_pos_per_embd = 1;
    const llama_rope_section_order rope_section_order = LLAMA_ROPE_SECTION_ORDER_TYXZ;
};

// [CACHE-PRIOR] scalar F32 [1] multiplied into the router prior: 1 (or smoothly scaled in code-dyn mode) for a
// GENERATION-tagged decode, else 0; prot_sel/prot_inv are allocated only when dynamic coding-mode stickiness is enabled.
class llm_graph_input_cache_prior : public llm_graph_input_i {
public:
    explicit llm_graph_input_cache_prior(const llama_moe_cache * moe_cache) : moe_cache(moe_cache) {}
    virtual ~llm_graph_input_cache_prior() = default;

    void set_input(const llama_ubatch * ubatch) override;

    // the pending prior uploads are synchronous tensor writes (cudaStreamPerThread): the previous compute must be done,
    // and no prior byte may change while a compute runs (the router's inputs stay equal to the accounting snapshot)
    bool sync_before_set_inputs() const override { return true; }

    // the value is rewritten on every compute, so the graph is always reusable
    bool can_reuse(const llm_graph_params & params) override { GGML_UNUSED(params); return true; }

    ggml_tensor * scale    = nullptr; // F32 [1]
    ggml_tensor * prot_sel = nullptr; // F32 [1] (optional: 1.0 = protect_high, 0.0 = protect_low)
    ggml_tensor * prot_inv = nullptr; // F32 [1] (optional: 1.0 - prot_sel)
    std::vector<int32_t> layers;      // model layers whose router got the prior in this graph
    const llama_moe_cache * moe_cache;
};

// a control vector that acts on some rows of the ubatch only: 1 for those, 0 for the others, and the reverse
class llm_graph_input_cvec_rows : public llm_graph_input_i {
public:
    explicit llm_graph_input_cvec_rows(const llama_adapter_cvec_rows * rows) : rows(rows) {}
    virtual ~llm_graph_input_cvec_rows() = default;

    void set_input(const llama_ubatch * ubatch) override;

    // the values are written for every compute; the numbers of rows are part of the graph parameters
    bool can_reuse(const llm_graph_params & params) override { GGML_UNUSED(params); return true; }

    struct pair {
        ggml_tensor * on  = nullptr; // F32 [1, n]
        ggml_tensor * off = nullptr; // F32 [1, n]
    };
    pair all; // every row of the ubatch
    pair out; // the output rows only, for a last layer that is cut down to them

    const llama_adapter_cvec_rows * rows;
};

// temperature tuning, used by llama4
class llm_graph_input_attn_temp : public llm_graph_input_i {
public:
    llm_graph_input_attn_temp(uint32_t n_attn_temp_floor_scale, float f_attn_temp_scale, float f_attn_temp_offset, bool attn_temp_pow = false)
        : n_attn_temp_floor_scale(n_attn_temp_floor_scale), f_attn_temp_scale(f_attn_temp_scale), f_attn_temp_offset(f_attn_temp_offset), attn_temp_pow(attn_temp_pow) {}
    virtual ~llm_graph_input_attn_temp() = default;

    void set_input(const llama_ubatch * ubatch) override;

    bool can_reuse(const llm_graph_params & params) override;

    ggml_tensor * attn_scale = nullptr; // F32 [n_batch]

    const uint32_t n_attn_temp_floor_scale;
    const float    f_attn_temp_scale;
    const float    f_attn_temp_offset;
    const bool     attn_temp_pow;
};

class llm_graph_input_pos_bucket : public llm_graph_input_i {
public:
    llm_graph_input_pos_bucket(const llama_hparams & hparams) : hparams(hparams) {}
    virtual ~llm_graph_input_pos_bucket() = default;

    void set_input(const llama_ubatch * ubatch) override;

    ggml_tensor * pos_bucket = nullptr; // I32 [n_batch, n_batch]

    const llama_hparams hparams;
};

class llm_graph_input_pos_bucket_kv : public llm_graph_input_i {
public:
    llm_graph_input_pos_bucket_kv(
            const llama_hparams & hparams,
            const llama_kv_cache_context * mctx) : hparams(hparams), mctx(mctx) {}
    virtual ~llm_graph_input_pos_bucket_kv() = default;

    void set_input(const llama_ubatch * ubatch) override;

    ggml_tensor * pos_bucket = nullptr; // I32 [n_kv, n_batch]

    const llama_hparams hparams;

    const llama_kv_cache_context * mctx;
};

class llm_graph_input_out_ids : public llm_graph_input_i {
public:
    llm_graph_input_out_ids(
            const llama_hparams & hparams,
            const llama_cparams & cparams,
            uint32_t n_outputs) : hparams(hparams), cparams(cparams), n_outputs(n_outputs) {}
    virtual ~llm_graph_input_out_ids() = default;

    void set_input(const llama_ubatch * ubatch) override;

    bool can_reuse(const llm_graph_params & params) override;

    ggml_tensor * out_ids; // I32 [n_outputs]

    const llama_hparams hparams;
    const llama_cparams cparams;

    const uint32_t n_outputs;
};

// LLAMA_VERIFY_RAGGED: the short-convolution maps of a ragged ubatch (llama_verify_ragged_conv_maps): pad gathers each
// stream's [past | rows] right-aligned into [n_past + T_max] columns, out picks the kept rows of the conv output
class llm_graph_input_ragged : public llm_graph_input_i {
public:
    llm_graph_input_ragged(std::vector<uint32_t> rows, uint32_t n_past) : rows(std::move(rows)), n_past(n_past) {}
    virtual ~llm_graph_input_ragged() = default;

    void set_input(const llama_ubatch * ubatch) override;

    bool can_reuse(const llm_graph_params & params) override;

    ggml_tensor * pad = nullptr; // I32 [S*(n_past + T_max)]
    ggml_tensor * out = nullptr; // I32 [n_tokens]

    const std::vector<uint32_t> rows;
    const uint32_t n_past;
};

class llm_graph_input_mean : public llm_graph_input_i {
public:
    llm_graph_input_mean(const llama_cparams & cparams) : cparams(cparams) {}
    virtual ~llm_graph_input_mean() = default;

    void set_input(const llama_ubatch * ubatch) override;

    ggml_tensor * mean; // F32 [n_batch, n_batch]

    const llama_cparams cparams;
};

class llm_graph_input_cls : public llm_graph_input_i {
public:
    llm_graph_input_cls(const llama_cparams & cparams, const llm_arch arch) : cparams(cparams), arch(arch) {}
    virtual ~llm_graph_input_cls() = default;

    void set_input(const llama_ubatch * ubatch) override;

    ggml_tensor * cls; // I32 [n_batch]

    const llama_cparams cparams;
    const llm_arch arch;
};

class llm_graph_input_rs : public llm_graph_input_i {
public:
    llm_graph_input_rs(const llama_memory_recurrent_context * mctx) : mctx(mctx) {}
    virtual ~llm_graph_input_rs() = default;

    void set_input(const llama_ubatch * ubatch) override;

    bool can_reuse(const llm_graph_params & params) override;

    ggml_tensor * s_copy;  // I32 [n_rs]

    // [HYDRA] a data-parallel pass of the hybrid block works on seqs [s0, s0 + hydra_ns) of a ubatch whose cells are
    // contiguous (n_rs == n_seqs): a copy of this input with s_copy / s_copy_main as views of those seqs and the cell head moved
    // by s0 (llm_graph_context::build_hydra_block). -1 = the whole ubatch
    int32_t  hydra_ns   = -1;
    uint32_t hydra_head = 0;
    int64_t  hydra_s0   = 0; // first sequence of the pass in the ubatch
    // set when the cells of the ubatch are not contiguous / at graph reserve: the whole-ubatch gather is shared between the passes
    struct hydra_full_gather {
        int64_t n_seqs = 0;
        // keyed by (base tensor, view_offs) so distinct slices of cache_s2_l (s vs s_ckpt) never collide,
        // while identical per-pass views (e.g. conv_rollback view of cache_r_l) share one gather
        std::map<std::pair<const ggml_tensor *, size_t>, ggml_tensor *> gathered;
        std::map<std::pair<const ggml_tensor *, size_t>, ggml_tensor *> gathered_conv;
    };
    std::shared_ptr<hydra_full_gather> hydra_full;
    uint32_t head_eff() const;
    uint32_t n_rs_eff() const;

    // views of s_copy, computed once per graph
    // and shared across layers which use build_rs
    ggml_tensor * s_copy_main; // I32 [n_seqs]
    ggml_tensor * s_copy_tail; // I32 [n_rs - 1]

    const llama_memory_recurrent_context * mctx;

    // used in view offsets, need to match for valid graph reuse
    uint32_t head;
    int32_t rs_z;
    bool rs_in_place = false; // build_rs_gdn hands out views of the cache, see llama_memory_recurrent_context::get_rs_in_place
    bool rs_own_cells = false; // get_rs_own_cells(), goes to the backend as GGML_GDN_FLAG_OWN_ROWS

    // DRC phase 2: pending-replay length, checkpoint span and s-staleness baked into this
    // graph's topology (the shape of the ggml_gated_delta_net(K=1) reconstruction subtree and
    // of the ring/checkpoint writes depends on all three) -- must match for valid reuse, same
    // as head/rs_z above. span_new is what the ubatch leaves behind the checkpoint once this
    // graph has run; set_input() hands it back to the memory.
    uint32_t replay_len = 0;
    uint32_t ckpt_span  = 0;
    bool     s_stale    = false;
    bool     cells_moved = false; // get_cells_moved(): a short round then writes the checkpoint rows too
    uint32_t span_new   = 0;
    uint32_t snap_shift = 0; // [TAG_RECURRENT_ROLLBACK_SHIFT] see llama_memory_recurrent_context::get_snap_shift

    // row indices for gathering all snap_shift older snapshot groups of the ubatch's cells in one
    // ggml_get_rows: [j * n_seqs + s] = j * mem_size + s_copy_main[s] for the groups lane s really
    // has (j < K - max(n, r_s)), and lane s's own destination row (n + j) * mem_size + head + s --
    // a copy onto itself -- for the rest; nullptr when snap_shift == 0
    ggml_tensor * s_copy_shift = nullptr; // I32 [snap_shift * n_seqs]

    // fill s_copy_shift from the already-filled s_copy (call after the s_copy fill; s_copy() has a
    // rs_idx-reset side effect, so the values are never re-read from the memory context)
    void set_input_shift(const llama_memory_recurrent_context * m);

    // [TAG_RECURRENT_ROLLBACK_RING] ring mode (mctx->get_rs_ring()); all nullptr/0 otherwise, and
    // n_written == 0 / rs_wr == nullptr for a ubatch that fills the ring (n >= K: the builders use
    // the static strided copies, see llama_memory_recurrent_context::get_n_written).
    // Shapes are graph topology -> checked in can_reuse.
    uint32_t n_written = 0;
    uint32_t n_older   = 0;
    bool     keep_base = false; // [TAG_RECURRENT_KEEP_BASE] the ubatch writes one group less (get_n_groups)
    ggml_tensor * rs_wr      = nullptr; // I32 [n_written * n_seqs]: cache row of group g of seq s at [g * n_seqs + s]
    // I32 [n_seqs] per written slot (oldest group first): one input tensor per slot -- a per-layer view
    // of a single input would be scheduled as a CPU node and cost a H2D copy + sync per layer
    std::vector<ggml_tensor *> rs_wr_conv;
    std::vector<int32_t *>     rs_wr_conv_host; // fill_s_copy scratch: host data of rs_wr_conv[j]
    ggml_tensor * rs_old_src = nullptr; // I32 [n_older]: older-group rows to carry for seqs whose data moves cells
    ggml_tensor * rs_old_dst = nullptr; // I32 [n_older]
    // [TAG_GDN_REPLAY_MOVE] conv rows only (build_rs_conv), nullptr when no extra cell moves; their number follows from n_rs, n_seqs and
    // the ubatch width, which can_reuse checks
    ggml_tensor * rs_mv_src  = nullptr; // I32 [n_moved]
    ggml_tensor * rs_mv_dst  = nullptr; // I32 [n_moved]

    // --gdn-replay, ubatches of n >= n_rs_seq tokens (every speculative verify): the pending rollback
    // is data, not topology, so one graph serves every round. s_copy_conv = s_copy + replay_len *
    // mem_size picks the conv history group; replay_w = K slot weights (1 for the accepted prefix
    // [0, ckpt_span - replay_len) when the logical state needs the replay, else all 0). s_copy_pair
    // gathers the replay base from the state/checkpoint pair tensor: the checkpoint row (plane 1)
    // when the logical state needs the replay, else the state row. nullptr otherwise.
    ggml_tensor * s_copy_conv      = nullptr; // I32 [n_rs]
    ggml_tensor * s_copy_conv_main = nullptr; // I32 [n_seqs] view
    ggml_tensor * s_copy_pair      = nullptr; // I32 [n_rs]
    ggml_tensor * s_copy_pair_main = nullptr; // I32 [n_seqs] view
    ggml_tensor * replay_w         = nullptr; // F32 [n_rs_seq], or [n_rs_seq, n_seqs] per lane ([TAG_GDN_REPLAY_LANES])
    // [FOLDAHEAD] static verify graph only: every lane's mask is all zero (LLAMA_GDN_FOLD_AHEAD=1 folded the accepted
    // prefix ahead), so the delta-net builder drops the masked ring prefix. Topology -> checked in can_reuse.
    bool replay_noprefix = false;

    // [Q4-GDN-FAST-COMMIT] zero-snapshot ping-pong verify: target row index for s_l[il]
    // (0 or 1 plane + cell) and whether current ubatch uses compact emit_mode=2 verify.
    ggml_tensor * fast_s_wr   = nullptr; // I32 [n_seqs]
    bool          fast_verify = false;

    // [CONVGATHER] one-graph conv history gather (LLAMA_INKLING2_CONV_GATHER=1): s_copy once per layer plane of the
    // memory's r_all, and the gathered rows {n_embd_r, n_rs, n_layer} built by the first layer that asks (build_rs_all).
    // Only when no state is zeroed, moved or copied as an extra (n_rs == n_seqs, rs_z < 0, n_older == 0): those keep
    // the per-layer build_rs. nullptr otherwise.
    ggml_tensor * s_copy_all = nullptr; // I32 [n_rs, n_layer]
    ggml_tensor * r_rows_all = nullptr;

    // TREE1SEQ (N1/N2): parent array for a live tree verify ubatch; nullptr / false / 0 on chain paths
    ggml_tensor * tree_parent     = nullptr; // I32 [tree1seq_n_cols]
    bool          tree1seq_live   = false;
    uint32_t      tree1seq_n_cols = 0;
    bool          tree1seq_need_s = false;

    // [CONVSPAN] single-plane wide conv-state span (LLAMA_INKLING2_CONV_SPAN=1, Inkling 2):
    // per-lane column offset [n_seqs] in [0, n_rs_seq]. Values are data, not graph topology, so
    // graphs stay reusable across every rollback count 0..Kw-1. rs_col_off_dev is duplicated once
    // on the compute backend so every layer's broadcast view stays on device.
    bool          conv_span       = false;
    ggml_tensor * rs_col_off      = nullptr; // I32 [n_seqs], host input
    ggml_tensor * rs_col_off_dev  = nullptr; // I32 [n_seqs], device copy (created once per graph)
    ggml_tensor * rs_col_off_view = nullptr; // I32 [1, n_channels, n_seqs], cached device view

    // fill every rs input (s_copy and the shift or ring tensors) from the memory context; exactly
    // once per ubatch -- both fills consume the pending rollback
    void fill_s_copy(const llama_memory_recurrent_context * m);
    void check_own_cells(const llama_memory_recurrent_context * m, const int32_t * rows) const; // rs_own_cells holds for these rows
    void fill_s_copy_all(const int32_t * data); // [CONVGATHER] s_copy once per layer plane

    // [TAG_GDN_REPLAY_LANES] 2-D replay_w: w, s_copy_conv and s_copy_pair per lane, from the filled s_copy data
    void fill_replay_lanes(const llama_memory_recurrent_context * m, const int32_t * data, int64_t n_rs);

    // can_reuse's replay check: the replay fields must match unless replay_w makes them data (then
    // they and span_new are refreshed from the new context)
    bool replay_reusable(const llama_memory_recurrent_context * m, const llama_ubatch & ubatch);
};

class llm_graph_input_cross_embd : public llm_graph_input_i {
public:
    llm_graph_input_cross_embd(
            const llama_cross * cross) : cross(cross) {}
    virtual ~llm_graph_input_cross_embd() = default;

    void set_input(const llama_ubatch * ubatch) override;

    ggml_tensor * cross_embd; // F32 [n_embd, n_outputs_enc]

    const llama_cross * cross;
};

// KQ mask and the optional per-sequence cell rows of a unified cache (see ggml_flash_attn_ext_rows)
// the mask has two shapes depending on whether `rows` is used:
//   rows != nullptr: [n_kv_rows, n_batch/n_slices, 1, n_slices]
//   rows == nullptr: [n_kv,      n_batch/n_stream, 1, n_stream]
struct llm_attn_mask {
    ggml_tensor * raw  = nullptr;
    ggml_tensor * rows = nullptr; // I32 [n_kv_rows, n_slices]
    uint32_t      n_kv = 0;

    // fill every token of a sequence with the mask row of its first token (dspark draft blocks)
    bool block_uniform = false;
};

class llm_graph_input_attn_no_cache : public llm_graph_input_i {
public:
    llm_graph_input_attn_no_cache(const llama_hparams & hparams, const llama_cparams & cparams) :
        hparams(hparams),
        cparams(cparams) {
    }
    ~llm_graph_input_attn_no_cache() = default;

    void set_input(const llama_ubatch * ubatch) override;

    // n_tokens == n_batch, n_kv == n_tokens padded to 256
    llm_attn_mask self_attn_mask;
    llm_attn_mask self_attn_mask_swa;

    const llama_hparams hparams;
    const llama_cparams cparams;
};

class llm_graph_input_attn_kv : public llm_graph_input_i {
public:
    llm_graph_input_attn_kv(
            const llama_hparams & hparams,
            const llama_cparams & cparams,
            const llama_kv_cache_context * mctx);
    ~llm_graph_input_attn_kv() = default;

    void set_input(const llama_ubatch * ubatch) override;

    bool can_reuse(const llm_graph_params & params) override;

    bool can_reuse_impl(const llm_graph_params & params);

    ggml_tensor * get_k_idxs() const { return self_k_idxs; }
    ggml_tensor * get_v_idxs() const { return self_v_idxs; }

    ggml_tensor * self_k_idxs = nullptr; // I64 [n_batch]
    ggml_tensor * self_v_idxs = nullptr; // I64 [n_batch] or [n_batch*n_embd_v_gqa]

    llm_attn_mask self_attn_mask;

    // note: assumes v_rot^2 == I
    std::vector<ggml_tensor *> self_k_rot;
    std::vector<ggml_tensor *> self_v_rot;

    // SJ-KVaRN: I32 region descriptor (sink/ring/body bounds for this ubatch), nullptr unless the cache is SJ-KVaRN
    ggml_tensor * self_sj_kvarn_desc = nullptr;
    ggml_tensor * self_sj_kvarn_desc_edge = nullptr; // tiered body: descriptor of the edge tier (nullptr unless edge layers exist)
    ggml_tensor * self_sj_kvarn_desc_full = nullptr; // mixed LLAMA_TSPLIT_SJKV_HEADS: full-hkv descriptor for replicated layers (nullptr unless mixed)
    // multi-stream SJ-KVaRN: attended (padded) position count per stream of the ubatch; one FA node per stream
    std::vector<uint32_t> sj_kvarn_n_kv_streams;
    // [MU24D-NONSEQ] physical stream IDs for the active ubatch (allows non-contiguous multi-slot SJ-KVaRN batches)
    std::vector<uint32_t> sj_kvarn_streams;
    // [HYDRA] minimum stream id across the full ubatch (UINT32_MAX = derive from sj_kvarn_streams) and first stream offset
    uint32_t sj_kvarn_strm_min = UINT32_MAX;
    int64_t  sj_kvarn_s0_strm  = 0;
    bool skip_unused = false; // fork: KV-only device-input graphs do not consume attention geometry
    bool skip_kq_mask = false; // LLAMA_MTP_DRAFT_AHEAD: device-filled F16 mask supplied directly by GPU prep kernel
    bool tree1seq_live = false; // TREE1SEQ (N5): live tree ubatch (keeps chain and tree graphs distinct)
    bool built_kv_tier_stage3   = false; // Dynamic Tiered KV Stage 3 snapshot for 1-shot graph invalidation on cutover/reset
    bool built_kv_tier_overflow = false; // Stage 3 n_kv > resident_cells snapshot for 0-overhead residency gating

    // LSA probe (llama-lsa.h): F32 [n_kv, 1] position of each KV cell (1e9 for empty cells) and F32 [1, n_tokens]
    // position of each query row; nullptr unless LLAMA_LSA_MODE is set
    ggml_tensor * lsa_cell_pos = nullptr;
    ggml_tensor * lsa_q_pos    = nullptr;
    // LLAMA_LSA_PACKED=1 with the packed (I32 bit) KQ mask on: F16 dense mask [n_kv, n_tokens/n_stream, 1, n_stream]
    // that only the LSA layers start from; every other layer keeps the packed mask. nullptr otherwise
    ggml_tensor * lsa_kq_mask  = nullptr;
    // SJ-KVaRN cache (index cache only): I64 [n_tokens] index-cache row of each query row (cell == position there,
    // while the K store goes to ring rows); nullptr on plain caches
    ggml_tensor * lsa_q_cell   = nullptr;
    // LLAMA_LSA_J3: built once per graph and shared by every stale-query prediction (each fresh reshape of a host
    // input is its own split input, so per-target views uploaded the mask and cell positions 26 times per token)
    ggml_tensor * lsa_j3_mk2   = nullptr; // [n_kv, T] view of the KQ mask
    ggml_tensor * lsa_j3_force = nullptr; // [n_kv/F, T or 1] units forced by sinks and the window
    // what the two were built from: reused only while every key matches (a layer with another mask, position
    // input, window, sinks or unit size builds its own)
    const ggml_tensor * lsa_j3_mk2_src  = nullptr; // kq_mask
    const ggml_tensor * lsa_j3_force_cp = nullptr; // lsa_cell_pos
    const ggml_tensor * lsa_j3_force_qp = nullptr; // lsa_q_pos
    int64_t lsa_j3_force_key[3] = {0, 0, 0};       // F, window, sinks
    // LLAMA_LSA_J3_XLAYER: per layer, the F32 [n_units, 1] scores of the units the layer picked (every other unit <= -1e30),
    // recorded by build_attn_lsa_mask for the layers the prefetch plan wants them from
    struct lsa_xl_rec { bool want = false; int cells = 0; ggml_tensor * units = nullptr; };
    mutable std::vector<lsa_xl_rec> lsa_xl;
    // LSA index cache (LLAMA_LSA_IDX_CACHE=1): layers this graph rebuilds from the K cache; committed as valid
    // in set_input (so reserve graphs, which never run set_input, cannot mark a cache valid)
    std::vector<std::pair<const ggml_tensor *, uint64_t>> lsa_idx_commit;
    std::vector<std::pair<const ggml_tensor *, uint64_t>> lsa_mean_commit; // LLAMA_LSA_COMP=2 block-mean caches rebuilt
    // LLAMA_LSA_PICK_EVERY: per layer pick/reuse decisions of this graph, committed in set_input
    // expire = a ubatch with more than one sequence touched this layer without the pick cache: the next graph re-picks
    struct lsa_pick_rec { const ggml_tensor * k; uint64_t gen; bool reuse; int64_t pos0, edge, nbs; int32_t seq; bool expire = false; };
    mutable std::vector<lsa_pick_rec> lsa_pick_commit; // filled while the graph is built (const inp)
    // LLAMA_LSA_BLOCK_SUM: I32 [n_tokens] summary block of each row's index row (filled after the row tensor), the
    // summary block count it is clamped to, and the current layer's updated summaries (set by build_attn_lsa_idx for
    // layer lsa_sum_il, read by build_attn_lsa_mask of the same layer)
    ggml_tensor * lsa_q_blk    = nullptr;
    int64_t       lsa_n_blk    = 0;
    // LLAMA_LSA_COMP=2 block-mean refresh (llama_lsa_set_mean_inputs): distinct blocks of this ubatch, their staging-ring
    // blocks and each row's staging-ring row (the last two on SJ-KVaRN only, ring of lsa_ring_n rows)
    ggml_tensor * lsa_u_blk    = nullptr;
    ggml_tensor * lsa_u_rblk   = nullptr;
    ggml_tensor * lsa_q_ring   = nullptr;
    int64_t       lsa_ring_n   = 0;
    uint64_t      lsa_graph_gen    = 0;     // llama_lsa_graph_gen() and first position at graph build (LLAMA_LSA_GRAPH_REUSE)
    int64_t       lsa_pos0         = 0;
    int32_t       lsa_ubatch_seq   = -1;    // single-stream sequence id at graph build (LLAMA_LSA_GRAPH_REUSE)
    bool          lsa_has_resident = false; // whether the KV cache had active resident buffers at graph build
    bool          lsa_adapt_valid   = false; // adaptive keep snapshot at graph build (LLAMA_LSA_ADAPT + GRAPH_REUSE)
    int64_t       lsa_adapt_keep_lr = -1;
    bool          lsa_adapt_dense   = false;
    bool          lsa_ring_rows = false; // carry ring (not LLAMA_LSA_RING_LEGACY): u_rblk/q_ring as in llama_lsa_set_mean_inputs
    ggml_tensor * lsa_smax_cur = nullptr;
    ggml_tensor * lsa_smin_cur = nullptr;
    ggml_tensor * lsa_psum_cur = nullptr; // LLAMA_LSA_PAGE_SUM: the layer's updated page summaries (writer node)
    ggml_tensor * lsa_psum_idx = nullptr; // and the index rows it was written from (the rerank reads them)
    int           lsa_sum_il   = -1;
    int           lsa_frag_il  = -1; // LLAMA_LSA_PAGE_SUM: layer whose stream is fragmented (llama_lsa_idx_slot::psum_frag), dense
    // per-KV-head summaries (LLAMA_LSA_PER_HEAD=1 on SJ-KVaRN): one updated F16 [d_idx, n_blk] plane per head
    std::vector<ggml_tensor *> lsa_smax_h;
    std::vector<ggml_tensor *> lsa_smin_h;
    // LLAMA_LSA_BLOCK_SUM: per-ubatch base mask F32 [n_kv, T] (kq_mask at sinks / window / rows before min_pos,
    // kq_mask - 1e30 elsewhere), built by the first LSA layer and shared by the rest; keyed by the kq_mask it came from
    mutable ggml_tensor *       lsa_blk_base     = nullptr;
    mutable const ggml_tensor * lsa_blk_base_src = nullptr;
    // LLAMA_LSA_COMP=2: causally visible cells per B-cell block F32 [nbs, T] (sum of exp(kq_mask), kq_mask is 0 / -inf),
    // built by the first compensated layer and shared by the rest; keyed by the kq_mask it came from
    mutable ggml_tensor *       lsa_comp_vis     = nullptr;
    mutable const ggml_tensor * lsa_comp_vis_src = nullptr;
    // block pick -> COMP=2: visible droppable cells per block (once per graph) and the layer's dropped counts, valid
    // only for the mask tensor they were built with (lsa_comp_nd_mask)
    mutable ggml_tensor *       lsa_blk_dcnt     = nullptr;
    mutable const ggml_tensor * lsa_blk_dcnt_src = nullptr;
    mutable ggml_tensor *       lsa_comp_nd      = nullptr;
    mutable const ggml_tensor * lsa_comp_nd_mask = nullptr;
    // LLAMA_LSA_VK: lsa_blk_dcnt + 1 (once per graph), keyed by the count it came from
    mutable ggml_tensor *       lsa_vk_dcnt1     = nullptr;
    mutable const ggml_tensor * lsa_vk_dcnt1_src = nullptr;
    // LLAMA_LSA_BLKLIST: the per-graph F16 mask with GGML_LSA_MASK_SEL at visible droppable cells (keyed by the base A)
    mutable ggml_tensor *       lsa_blk_m3       = nullptr;
    mutable const ggml_tensor * lsa_blk_m3_src   = nullptr;
    // LLAMA_LSA_REFINE + FUSED_SEL: visible droppable cells per F-cell unit (once per graph, keyed by the base mask)
    mutable ggml_tensor *       lsa_unit_dcnt     = nullptr;
    mutable const ggml_tensor * lsa_unit_dcnt_src = nullptr;
    mutable ggml_tensor *       lsa_cpos_u        = nullptr; // LLAMA_LSA_UNIT_OP: first-cell position of each F-cell unit
    mutable int64_t             lsa_cpos_u_f      = 0;
    mutable ggml_tensor *       lsa_cpos_b        = nullptr; // first-cell position of each B-cell block (compact select positions)
    mutable int64_t             lsa_cpos_b_b      = 0;

    // LLAMA_LSA_MULTI=1 (opt-in): the stream (= sequence; SJ-KVaRN keeps one stream per sequence) whose LSA side caches
    // this input set addresses; a ubatch with several streams gets one LSA input set per stream in lsa_streams (only
    // their lsa_* fields are used, sized for that stream's rows and attended length) and none of its own
    int32_t lsa_stream = 0;
    std::vector<std::shared_ptr<llm_graph_input_attn_kv>> lsa_streams; // shared: the input is copied by some model builders
    int64_t lsa_sub_s  = 0; // this set's stream chunk of the parent ubatch (rows [s*T/ns, (s+1)*T/ns))
    int64_t lsa_n_kv_s = 0; // attended (padded) positions of that stream
    std::vector<llama_pos> lsa_sub_pos; // build-time sub-ubatch of that chunk (llm_graph_context::lsa_ubatch)
    llama_ubatch           lsa_sub_ub = {};
    mutable ggml_tensor *       lsa_sub_mask     = nullptr; // the stream's [n_kv_s, T/ns] slice of the KQ mask (once per graph)
    mutable const ggml_tensor * lsa_sub_mask_src = nullptr;
    // the LSA part of set_input (also used by llm_graph_input_mem_hybrid): positions, rows, ring slots, commits
    void set_input_lsa(const llama_kv_cache_context * kv, const llama_ubatch * ubatch);

    // note: these have to be copies because in order to be able to reuse a graph, its inputs
    //       need to carry these parameters with them. otherwise, they can point to freed
    //       llm_graph_params from a previous batch, causing stack-use-after-return
    const llama_hparams hparams;
    const llama_cparams cparams;

    const llama_kv_cache_context * mctx;
};

// V-less input for the KV cache
// ref: https://github.com/ggml-org/llama.cpp/pull/19067
class llm_graph_input_attn_k : public llm_graph_input_i {
public:
    llm_graph_input_attn_k(
            const llama_hparams & hparams,
            const llama_cparams & cparams,
            const llama_kv_cache_context * mctx) :
        hparams(hparams),
        cparams(cparams),
        mctx(mctx) {
    }
    ~llm_graph_input_attn_k() = default;

    void set_input(const llama_ubatch * ubatch) override;

    bool can_reuse(const llm_graph_params & params) override;

    // like can_reuse, but does not re-bind mctx
    bool can_reuse_impl(const llm_graph_params & params);

    ggml_tensor * get_k_idxs() const { return self_k_idxs; }

    ggml_tensor * self_k_idxs = nullptr; // I64 [n_batch]

    llm_attn_mask self_attn_mask;
    bool tree1seq_live = false; // TREE1SEQ (N5): live tree ubatch (keeps chain and tree graphs distinct)

    const llama_hparams hparams;
    const llama_cparams cparams;

    const llama_kv_cache_context * mctx;
};

class llm_graph_input_attn_k_dsa : public llm_graph_input_i {
public:
    llm_graph_input_attn_k_dsa(
            const llama_hparams & hparams,
            const llama_cparams & cparams,
            const llama_kv_cache_dsa_context * mctx) :
        hparams(hparams),
        cparams(cparams),
        mctx(mctx) {
    }
    ~llm_graph_input_attn_k_dsa() = default;

    void set_input(const llama_ubatch * ubatch) override;

    bool can_reuse(const llm_graph_params & params) override;

    // like can_reuse, but does not re-bind mctx
    bool can_reuse_impl(const llm_graph_params & params);

    ggml_tensor * get_k_idxs_mla() const { return self_k_idxs_mla; }
    ggml_tensor * get_k_idxs_lid() const { return self_k_idxs_lid; }

    ggml_tensor * self_k_idxs_mla = nullptr; // I64 [n_batch]
    ggml_tensor * self_k_idxs_lid = nullptr; // I64 [n_batch]

    llm_attn_mask self_attn_mask_mla;
    llm_attn_mask self_attn_mask_lid;

    std::vector<ggml_tensor *> self_k_rot_lid;

    const llama_hparams hparams;
    const llama_cparams cparams;

    const llama_kv_cache_dsa_context * mctx;
};

// DSA input (full-attention layers + indexer) with K-only input for the SWA layers
class llm_graph_input_attn_k_dsa_iswa : public llm_graph_input_i {
public:
    llm_graph_input_attn_k_dsa_iswa(
            std::unique_ptr<llm_graph_input_attn_k_dsa> inp_dsa,
            std::unique_ptr<llm_graph_input_attn_k>     inp_swa,
            const llama_kv_cache_dsa_iswa_context *     mctx) :
        inp_dsa(std::move(inp_dsa)),
        inp_swa(std::move(inp_swa)),
        mctx(mctx) {
    }
    ~llm_graph_input_attn_k_dsa_iswa() = default;

    void set_input(const llama_ubatch * ubatch) override;

    bool can_reuse(const llm_graph_params & params) override;

    llm_graph_input_attn_k_dsa * get_dsa() const { return inp_dsa.get(); }
    llm_graph_input_attn_k     * get_swa() const { return inp_swa.get(); }

    std::unique_ptr<llm_graph_input_attn_k_dsa> inp_dsa;
    std::unique_ptr<llm_graph_input_attn_k>     inp_swa;

    const llama_kv_cache_dsa_iswa_context * mctx;
};

// standard K/V attention input against the base cache, plus destination indices for the indexer key cache
class llm_graph_input_attn_kv_msa : public llm_graph_input_attn_kv {
public:
    llm_graph_input_attn_kv_msa(
            const llama_hparams & hparams,
            const llama_cparams & cparams,
            const llama_kv_cache_msa_context * mctx);
    ~llm_graph_input_attn_kv_msa() = default;

    void set_input(const llama_ubatch * ubatch) override;

    bool can_reuse(const llm_graph_params & params) override;

    ggml_tensor * get_k_idxs_idx() const { return self_k_idxs_idx; }

    ggml_tensor * self_k_idxs_idx = nullptr; // I64 [n_batch]

    const llama_kv_cache_msa_context * mctx_msa;
};

class llm_graph_input_attn_kv_iswa : public llm_graph_input_i {
public:
    llm_graph_input_attn_kv_iswa(
            const llama_hparams & hparams,
            const llama_cparams & cparams,
            const llama_kv_cache_iswa_context * mctx) :
        hparams(hparams),
        cparams(cparams),
        mctx(mctx) {
    }
    ~llm_graph_input_attn_kv_iswa() = default;

    void set_input(const llama_ubatch * ubatch) override;

    bool can_reuse(const llm_graph_params & params) override;

    // SJ-KVaRN on both halves: per-half inputs (shared: model graphs copy this input, e.g. Gemma 4)
    std::shared_ptr<llm_graph_input_attn_kv> sj_base;
    std::shared_ptr<llm_graph_input_attn_kv> sj_swa;
    // Plain (non-SJ) KV cache with LSA on full-attention layers only (Muse Glimmer 1.5; SWA half stays dense)
    std::shared_ptr<llm_graph_input_attn_kv> plain_base_lsa;
    // SJMTP: a shared-cell drafter over an SJ-KVaRN main cache: the main cache's descriptor per half [base, swa] and tier
    ggml_tensor * sj_src_desc[2][2] = {};

    ggml_tensor * get_k_idxs()         const { return self_k_idxs; }
    ggml_tensor * get_v_idxs()         const { return self_v_idxs; }
    ggml_tensor * get_k_idxs_swa()     const { return self_k_idxs_swa; }
    ggml_tensor * get_v_idxs_swa()     const { return self_v_idxs_swa; }
    ggml_tensor * get_k_idxs_swa_mid() const { return self_k_idxs_swa_mid; }
    ggml_tensor * get_v_idxs_swa_mid() const { return self_v_idxs_swa_mid; }

    ggml_tensor * self_k_idxs         = nullptr; // I64 [n_batch]
    ggml_tensor * self_v_idxs         = nullptr; // I64 [n_batch] or [n_batch*n_embd_v_gqa]
    ggml_tensor * self_k_idxs_swa     = nullptr; // I64 [n_batch]
    ggml_tensor * self_v_idxs_swa     = nullptr; // I64 [n_batch] or [n_batch*n_embd_v_gqa]
    ggml_tensor * self_k_idxs_swa_mid = nullptr; // I64 [n_batch]
    ggml_tensor * self_v_idxs_swa_mid = nullptr; // I64 [n_batch] or [n_batch*n_embd_v_gqa]

    llm_attn_mask self_attn_mask;
    llm_attn_mask self_attn_mask_swa;
    llm_attn_mask self_attn_mask_swa_mid;

    std::vector<ggml_tensor *> self_k_rot;
    std::vector<ggml_tensor *> self_v_rot;

    std::vector<ggml_tensor *> self_k_rot_swa;
    std::vector<ggml_tensor *> self_v_rot_swa;

    std::vector<ggml_tensor *> self_k_rot_swa_mid;
    std::vector<ggml_tensor *> self_v_rot_swa_mid;

    // INKKV: SJ-KVaRN base (the Inkling DSpark drafter, build_attn_inp_kv_iswa): region descriptor and per-stream
    // attended lengths; nullptr / empty otherwise (the Inkling trunk keeps its own in llm_graph_input_mem_hybrid_iswa_rel)
    ggml_tensor * self_sj_kvarn_desc = nullptr;
    std::vector<uint32_t> sj_kvarn_n_kv_streams;

    const llama_hparams hparams;
    const llama_cparams cparams;

    const llama_kv_cache_iswa_context * mctx;

    bool tree1seq_live = false; // TREE1SEQ: live tree ubatch (keeps chain and tree graphs distinct)

    // SJMTP (sj_src_desc) with several sequences: the attended length and the number of each stream of the ubatch, per half (else empty)
    std::vector<uint32_t> sj_src_n_kv_streams[2];
    std::vector<uint32_t> sj_src_streams[2];
};

// Layers that read the cache of earlier layers write nothing into it: behind the last layer that writes, only the output rows of a batch are of use.
// This input takes them. Every stream of the masks gets the same number of rows, the most any stream has (one with fewer repeats a row of its own), and
// the masks are filled for these rows as for a batch of them alone, so their type and their hints fit them too.
class llm_graph_input_out_rows : public llm_graph_input_i {
public:
    llm_graph_input_out_rows(const llama_cparams & cparams, const llama_kv_cache_iswa_context * mctx, uint32_t n_tokens, uint32_t n_slices, uint32_t n_most, uint32_t n_outputs) :
        n_rows(n_slices*n_most), cparams(cparams), mctx(mctx), n_tokens(n_tokens), n_slices(n_slices), n_most(n_most), n_outputs(n_outputs) {
    }
    ~llm_graph_input_out_rows() = default;

    void set_input(const llama_ubatch * ubatch) override;

    bool can_reuse(const llm_graph_params & params) override;

    static uint32_t most_outputs(const llama_ubatch & ubatch, uint32_t n_slices);

    // a batch of n_most rows per stream, without its rows
    llama_ubatch shape_of(const llama_ubatch & ubatch) const;

    ggml_tensor * take = nullptr; // I32 [n_rows]    rows of the batch
    ggml_tensor * pos  = nullptr; // I32 [n_rows]    their positions
    ggml_tensor * keep = nullptr; // I32 [n_outputs] the outputs among them, nullptr: all of them, in order

    llm_attn_mask self_attn_mask;
    llm_attn_mask self_attn_mask_swa;

    const uint32_t n_rows;

    const llama_cparams cparams;

    const llama_kv_cache_iswa_context * mctx;

private:
    const uint32_t n_tokens;
    const uint32_t n_slices;
    const uint32_t n_most;
    const uint32_t n_outputs;
};

class llm_graph_input_attn_k_iswa : public llm_graph_input_i {
public:
    llm_graph_input_attn_k_iswa(
            const llama_hparams & hparams,
            const llama_cparams & cparams,
            const llama_kv_cache_iswa_context * mctx) :
        hparams(hparams),
        cparams(cparams),
        mctx(mctx) {
    }
    ~llm_graph_input_attn_k_iswa() = default;

    void set_input(const llama_ubatch * ubatch) override;

    bool can_reuse(const llm_graph_params & params) override;

    ggml_tensor * get_k_idxs()     const { return self_k_idxs; }
    ggml_tensor * get_k_idxs_swa() const { return self_k_idxs_swa; }

    ggml_tensor * self_k_idxs     = nullptr; // I64 [n_batch]
    ggml_tensor * self_k_idxs_swa = nullptr; // I64 [n_batch]

    llm_attn_mask self_attn_mask;
    llm_attn_mask self_attn_mask_swa;

    std::vector<ggml_tensor *> self_k_rot;
    std::vector<ggml_tensor *> self_k_rot_swa;

    const llama_hparams hparams;
    const llama_cparams cparams;

    const llama_kv_cache_iswa_context * mctx;
};

// DSV4 raw graph inputs are SWA-only, but their mask may be stream-shaped
// so raw K can be concatenated with DSV4 compressed K in one attention op.
class llm_graph_input_dsv4_raw {
public:
    llm_graph_input_dsv4_raw(
            const llama_cparams & cparams,
            const llama_kv_cache_dsv4_raw_context * mctx) :
        cparams(cparams),
        mctx(mctx) {
    }

    void set_input(const llama_ubatch * ubatch);

    ggml_tensor * get_k_idxs() const { return self_k_idxs; }

    ggml_tensor * self_k_idxs = nullptr; // I64 [n_batch]

    llm_attn_mask self_attn_mask;

    std::vector<ggml_tensor *> self_k_rot;

    const llama_cparams cparams;

    const llama_kv_cache_dsv4_raw_context * mctx;
};

class llm_graph_input_dsv4 : public llm_graph_input_i {
public:
    struct comp_input {
        ggml_tensor * state_pos        = nullptr; // I32 [n_state]
        ggml_tensor * state_persist_src_idxs = nullptr; // I32 [n_state_persist]
        ggml_tensor * state_persist_dst_idxs = nullptr; // I32 [n_state_persist]
        ggml_tensor * state_restore_src_idxs = nullptr; // I32 [n_state_restore]
        ggml_tensor * state_restore_dst_idxs = nullptr; // I32 [n_state_restore]
        ggml_tensor * state_snapshot_src_idxs = nullptr; // I32 [n_state_snapshot]
        ggml_tensor * state_snapshot_dst_idxs = nullptr; // I32 [n_state_snapshot]
        ggml_tensor * state_read_idxs  = nullptr; // I32 [ratio*n_state_write]
        ggml_tensor * state_write_idxs = nullptr; // I64 [n_state_write]
        ggml_tensor * state_write_pos  = nullptr; // I32 [n_state_write]

        ggml_tensor * kq_mask    = nullptr; // F32 [n_kv, n_batch/n_stream, 1, n_stream]

        std::vector<ggml_tensor *> k_rot;
    };

    llm_graph_input_dsv4(
            const llama_cparams & cparams,
            std::unique_ptr<llm_graph_input_dsv4_raw> inp_raw,
            const llama_kv_cache_dsv4_context * mctx) :
        inp_raw(std::move(inp_raw)),
        cparams(cparams),
        mctx(mctx) {
    }
    ~llm_graph_input_dsv4() = default;

    void set_input(const llama_ubatch * ubatch) override;

    bool can_reuse(const llm_graph_params & params) override;

    llm_graph_input_dsv4_raw * get_raw() const { return inp_raw.get(); }
    const comp_input & get_csa() const { return inp_csa; }
    const comp_input & get_hca() const { return inp_hca; }
    const comp_input & get_lid() const { return inp_lid; }

    std::unique_ptr<llm_graph_input_dsv4_raw> inp_raw;

    comp_input inp_csa;
    comp_input inp_hca;
    comp_input inp_lid;

    const llama_cparams cparams;

    const llama_kv_cache_dsv4_context * mctx;
};

class llm_graph_input_attn_cross : public llm_graph_input_i {
public:
    llm_graph_input_attn_cross(const llama_cross * cross) : cross(cross) {}
    ~llm_graph_input_attn_cross() = default;

    void set_input(const llama_ubatch * ubatch) override;


    llm_attn_mask cross_attn_mask;

    const llama_cross * cross = nullptr;
};

class llm_graph_input_mem_hybrid : public llm_graph_input_i {
public:
    llm_graph_input_mem_hybrid(
            const llama_cparams & cparams,
            std::unique_ptr<llm_graph_input_attn_kv> inp_attn,
            std::unique_ptr<llm_graph_input_rs>      inp_rs,
            const llama_memory_hybrid_context *      mctx) :
        inp_attn(std::move(inp_attn)),
        inp_rs(std::move(inp_rs)),
        cparams(cparams),
        mctx(mctx) { }
    virtual ~llm_graph_input_mem_hybrid() = default;

    void set_input(const llama_ubatch * ubatch) override;

    bool can_reuse(const llm_graph_params & params) override;

    std::unique_ptr<llm_graph_input_attn_kv> inp_attn;
    std::unique_ptr<llm_graph_input_rs>      inp_rs;

    llm_graph_input_attn_kv * get_attn() const { return inp_attn.get(); }
    llm_graph_input_rs      * get_recr() const { return inp_rs.get(); }

    const llama_cparams cparams;

    const llama_memory_hybrid_context * mctx;
};

class llm_graph_input_mem_hybrid_k : public llm_graph_input_i {
public:
    llm_graph_input_mem_hybrid_k(
            const llama_cparams & cparams,
            std::unique_ptr<llm_graph_input_attn_k> inp_attn,
            std::unique_ptr<llm_graph_input_rs>      inp_rs,
            const llama_memory_hybrid_context *      mctx) :
        inp_attn(std::move(inp_attn)),
        inp_rs(std::move(inp_rs)),
        cparams(cparams),
        mctx(mctx) { }
    virtual ~llm_graph_input_mem_hybrid_k() = default;

    void set_input(const llama_ubatch * ubatch) override;

    bool can_reuse(const llm_graph_params & params) override;

    std::unique_ptr<llm_graph_input_attn_k> inp_attn;
    std::unique_ptr<llm_graph_input_rs>      inp_rs;

    llm_graph_input_attn_k * get_attn() const { return inp_attn.get(); }
    llm_graph_input_rs      * get_recr() const { return inp_rs.get(); }

    const llama_cparams cparams;

    const llama_memory_hybrid_context * mctx;
};

class llm_graph_input_mem_hybrid_iswa : public llm_graph_input_i {
public:
    llm_graph_input_mem_hybrid_iswa(
            const llama_cparams & cparams,
            std::unique_ptr<llm_graph_input_attn_kv_iswa> inp_attn,
            std::unique_ptr<llm_graph_input_rs>          inp_rs,
            const llama_memory_hybrid_iswa_context *     mctx) :
        inp_attn(std::move(inp_attn)),
        inp_rs(std::move(inp_rs)),
        cparams(cparams),
        mctx(mctx) { }
    virtual ~llm_graph_input_mem_hybrid_iswa() = default;

    void set_input(const llama_ubatch * ubatch) override;

    bool can_reuse(const llm_graph_params & params) override;

    std::unique_ptr<llm_graph_input_attn_kv_iswa> inp_attn;
    std::unique_ptr<llm_graph_input_rs>          inp_rs;

    llm_graph_input_attn_kv_iswa * get_attn() const { return inp_attn.get(); }
    llm_graph_input_rs           * get_recr() const { return inp_rs.get(); }

    const llama_cparams cparams;

    const llama_memory_hybrid_iswa_context * mctx;
};

// hybrid iswa memory with a per-head attention bias that depends on the distance from the query to the cell (Inkling)
// the KQ masks are always dense (rows == nullptr) and are filled from the same cells as the distances, so that the bias
// gathered by distance lines up with the mask
class llm_graph_input_mem_hybrid_iswa_rel : public llm_graph_input_i {
public:
    llm_graph_input_mem_hybrid_iswa_rel(
            const llama_cparams & cparams,
            std::unique_ptr<llm_graph_input_attn_kv_iswa> inp_attn,
            std::unique_ptr<llm_graph_input_rs>          inp_rs,
            const llama_memory_hybrid_iswa_context *     mctx,
            uint32_t extent,
            uint32_t extent_swa,
            uint32_t extent_swa_mid = 0) :
        inp_attn(std::move(inp_attn)),
        inp_rs(std::move(inp_rs)),
        extent(extent),
        extent_swa(extent_swa),
        extent_swa_mid(extent_swa_mid > 0 ? extent_swa_mid : extent_swa),
        cparams(cparams),
        mctx(mctx) { }
    virtual ~llm_graph_input_mem_hybrid_iswa_rel() = default;

    void set_input(const llama_ubatch * ubatch) override;

    bool can_reuse(const llm_graph_params & params) override;

    std::unique_ptr<llm_graph_input_attn_kv_iswa> inp_attn;
    std::unique_ptr<llm_graph_input_rs>          inp_rs;

    llm_graph_input_attn_kv_iswa * get_attn() const { return inp_attn.get(); }
    llm_graph_input_rs           * get_recr() const { return inp_rs.get(); }

    // TREELITE-b (llama-spec-leaf.cpp): the dense near masks a leaf ubatch patches (their fill must stay on the host),
    // and the patch itself, run after set_input() was given the leaf's own position. false = an input layout the
    // patch does not cover (the caller stops: a leaf must never run unpatched)
    void leaf_masks(std::vector<const ggml_tensor *> & out) const;
    bool set_input_leaf_fix(const llama_ubatch * ubatch) const;

    // INKLSA (llama-inklsa.h, LLAMA_INKLSA=1 or per-layer LSA): sparse full-attention inputs, the visits' index caches
    // (with expected validity at build time) and the epochs a rebuild graph commits when it runs
    bool inklsa_on      = false;
    bool inklsa_rebuild = false;
    bool inklsa_ragged  = false;
    int64_t inklsa_sj_d = 0;
    int64_t inklsa_n_tokens = 0;
    std::vector<uint32_t> inklsa_rag_rows;
    llama_inklsa_inputs inklsa;
    std::vector<std::pair<const ggml_tensor *, bool>> inklsa_kcaches;
    std::vector<std::pair<const ggml_tensor *, std::vector<bool>>> inklsa_sj_kcaches;
    mutable std::vector<std::pair<const ggml_tensor *, uint64_t>> inklsa_commit;

    // INKREL (llama-inklsa.h, default on): split full-attention inputs for wide ubatches
    llama_inkrel_inputs inkrel;

    // INKKV: SJ-KVaRN on the full-attention (base) cache: region descriptor and per-stream attended lengths
    ggml_tensor * self_sj_kvarn_desc = nullptr; // I32, see llama_kv_cache::build_input_sj_kvarn_desc
    std::vector<uint32_t> sj_kvarn_n_kv_streams;
    // INKKV v2 far/near split: [n_kv, T] F16 mask of the cells at distance >= extent (null = the dense v1 path)
    ggml_tensor * self_sj_far_mask = nullptr;
    ggml_tensor * self_sj_far_desc = nullptr; // INKKV: the SJ desc of the far nodes, with the far visible end (GGML_SJKVARN_DESC_FAR_END)
    int32_t       sj_il_full       = -1; // a full-attention layer (the SWA cache window copy check)

    // distance from the token to the cell, extent for the empty, future and more distant cells
    ggml_tensor * self_rel_pos         = nullptr; // I32 [n_kv,         n_batch]
    ggml_tensor * self_rel_pos_swa     = nullptr; // I32 [n_kv_swa,     n_batch]
    ggml_tensor * self_rel_pos_swa_mid = nullptr; // I32 [n_kv_swa_mid, n_batch]

    // [INKB1] layer-major prompt: the large per-ubatch inputs a one-visit graph reads from a device copy made by an
    // earlier graph of the same ubatch (bit set = bound to that copy, set_input leaves it alone); the far mask's
    // visible end comes with it (set_input stores the one it computes in ink_b1_far_end)
    enum {
        INK_B1_MASK         = 1 << 0,
        INK_B1_REL_POS      = 1 << 1,
        INK_B1_MASK_SWA     = 1 << 2,
        INK_B1_REL_POS_SWA  = 1 << 3,
        INK_B1_FAR_MASK     = 1 << 4,
        INK_B1_N_ROLES      = 5,
    };
    uint32_t ink_b1_bound   = 0;
    int64_t  ink_b1_far_end = 0;
    ggml_tensor * ink_b1_role(int r) const {
        switch (r) {
            case 0:  return inp_attn->self_attn_mask.raw;
            case 1:  return self_rel_pos;
            case 2:  return inp_attn->self_attn_mask_swa.raw;
            case 3:  return self_rel_pos_swa;
            case 4:  return self_sj_far_mask;
            default: return nullptr;
        }
    }

    // opt-in LoopCD read-only Coda pass (null when off or T > 8)
    bool          loopcd_coda            = false;
    bool          loopcd_mswa_covers_all = false;
    bool          loopcd_straddle_skip   = false; // true only on the 1-round T>1 verify straddling pos==extent under SJ-KVaRN
    ggml_tensor * self_past_mask         = nullptr; // F16/F32 [n_kv,         T/ns, 1, ns] (plain non-SJ base only)
    ggml_tensor * self_past_mask_swa     = nullptr; // F16/F32 [n_kv_swa,     T/ns, 1, ns]
    ggml_tensor * self_past_mask_swa_mid = nullptr; // F16/F32 [n_kv_swa_mid, T/ns, 1, ns]
    ggml_tensor * self_causal_rel        = nullptr; // I32     [Ts, T] (only when Ts > 1)
    ggml_tensor * self_causal_mask       = nullptr; // F32     [Ts, Ts, 1, 1] (only when Ts > 1)

    const uint32_t extent;
    const uint32_t extent_swa;
    const uint32_t extent_swa_mid;

    const llama_cparams cparams;

    const llama_memory_hybrid_iswa_context * mctx;
};

class llm_graph_input_sampling : public llm_graph_input_i {
public:
    llm_graph_input_sampling(std::map<llama_seq_id, llama_sampler *> samplers) :
        samplers(std::move(samplers)) { }
    virtual ~llm_graph_input_sampling() = default;

    void set_input(const llama_ubatch * ubatch) override;
    bool can_reuse(const llm_graph_params & params) override;
    bool sync_before_set_inputs() const override;

    std::map<llama_seq_id, llama_sampler *> samplers;
    std::vector<llama_seq_id> output_seqs;

    // row-block sampling: per sequence, the I32 input tensor holding the logit rows of that sequence
    struct row_input {
        ggml_tensor * t_rows;
        std::vector<int32_t> rows;
    };
    std::map<llama_seq_id, row_input> row_inputs;

    // [TSPVOCAB] F32 [1, n_dev, 1]: first vocab id of each card's slice, added to the gathered slice-local top-K ids
    ggml_tensor * shard_offs = nullptr;
    std::vector<float> shard_offs_val;

    // Owning cgraph for per-graph backend sampler input lookup across VGRAPH plan slots
    const ggml_cgraph * gf = nullptr;
};

// [#69] sampled MTP chain: the packed sampling params and the per-step uniforms, owned by the context
class llm_graph_input_mtp_chain_samp : public llm_graph_input_i {
public:
    llm_graph_input_mtp_chain_samp(const std::vector<float> * src) : src(src) {}
    virtual ~llm_graph_input_mtp_chain_samp() = default;

    void set_input(const llama_ubatch * ubatch) override;
    bool can_reuse(const llm_graph_params & params) override;

    ggml_tensor * samp = nullptr; // F32 [LLAMA_MTP_CHAIN_SAMP_N]
    ggml_tensor * u    = nullptr; // F32 [n_chain]

    const std::vector<float> * src;
};

struct llm_graph_fused_node {
    llm_fused_op op;
    ggml_tensor * tensor;
    int il;
};


// callback that allows us to apply custom logic to each tensor (e.g. ggml-alloc, offloading, etc.)
using llm_graph_cb = std::function<void(const llama_ubatch & ubatch, ggml_tensor * cur, const char * name, int il)>;

class llm_graph_result;

// fork: prompt routing is packed across all ubatches before the expert GEMMs.
struct llm_b1_ffn_bucket {
    struct span { size_t offset; size_t count; };
    std::vector<int32_t> rows;
    std::vector<int32_t> experts;
    std::vector<float> weights;
    // Each span belongs to one expert and therefore has unique token rows.
    std::vector<span> spans;
};

struct llm_b1_ffn {
    ggml_tensor * input = nullptr;
    ggml_tensor * output = nullptr;
    ggml_tensor * inject = nullptr;
    ggml_tensor * ids = nullptr;
    ggml_tensor * weights = nullptr;
    std::vector<std::vector<int32_t>> expert_rows;
    std::vector<std::vector<float>> expert_weights;
    uint32_t max_rows = 8192;
    size_t piece_first = 0;
    size_t piece_count = 64; // Bound graph metadata independently of routing skew and the row dial.
    bool grouped_mmid = false;
    uint32_t routed_rows = 32768;
    size_t bucket_index = 0;
    std::vector<llm_b1_ffn_bucket> buckets;
};

// [POSTREV4] GGML_SJKVARN_MU_SPLIT=1 (default off): SJ-KVaRN FA nodes of a unified-KV multi-user ubatch carry the
// rows where a new sequence starts (ggml_flash_attn_ext_set_row_groups), so a 9..32-row verify can run one decode
// launch per user that reads only that user's records instead of the tile kernel over the whole unified cache
static inline bool llm_graph_mu_split_enabled() {
    static const bool on = [] {
        const char * e = getenv("GGML_SJKVARN_MU_SPLIT");
        return e != nullptr && *e != '\0' && atoi(e) != 0;
    }();
    return on;
}

// [UNION-SFA] GGML_CUDA_UNION_SFA=1 (default OFF): mark sparse FA nodes whose N in [2..4] query rows per
// stream belong strictly to the same sequence with contiguous positions (1D pos).
static inline bool llm_graph_union_sfa_enabled() {
    static const bool on = [] {
        const char * e = getenv("GGML_CUDA_UNION_SFA");
        return e != nullptr && e[0] == '1' && e[1] == '\0';
    }();
    return on;
}

static inline bool llm_graph_ubatch_union_sfa_contig_seqs(const llama_ubatch & ub) {
    if (!ub.equal_seqs() || ub.is_ragged() || ub.n_pos != 1 ||
            ub.n_seq_tokens < 2 || ub.n_seq_tokens > 4 || ub.n_seqs < 1 ||
            ub.n_tokens != ub.n_seqs * ub.n_seq_tokens ||
            ub.n_seq_id == nullptr || ub.seq_id == nullptr || ub.pos == nullptr) {
        return false;
    }
    for (uint32_t s = 0; s < ub.n_seqs; ++s) {
        const uint32_t base = s * ub.n_seq_tokens;
        if (ub.n_seq_id[base] != 1 || ub.seq_id[base] == nullptr) {
            return false;
        }
        const llama_seq_id seq0 = ub.seq_id[base][0];
        const int64_t      pos0 = (int64_t) ub.pos[base];
        for (uint32_t r = 1; r < ub.n_seq_tokens; ++r) {
            const uint32_t tok = base + r;
            if (ub.n_seq_id[tok] != 1 || ub.seq_id[tok] == nullptr ||
                    ub.seq_id[tok][0] != seq0 || (int64_t) ub.pos[tok] != pos0 + (int64_t) r) {
                return false;
            }
        }
    }
    return true;
}

// bit r = token r starts a new sequence (bit 0 always); 0 when the ubatch is not a 9..32-token multi-sequence one
static inline uint32_t llm_graph_ubatch_row_groups(const llama_ubatch & ub) {
    if (!llm_graph_mu_split_enabled() || ub.n_tokens <= 8 || ub.n_tokens > 32 || ub.n_seqs_unq < 2 ||
            ub.seq_id == nullptr || ub.n_seq_id == nullptr) {
        return 0;
    }
    uint32_t g = 1u;
    for (uint32_t r = 1; r < ub.n_tokens; ++r) {
        if (ub.n_seq_id[r] < 1 || ub.n_seq_id[r - 1] < 1 || ub.seq_id[r][0] != ub.seq_id[r - 1][0]) {
            g |= 1u << r;
        }
    }
    return g;
}

// fork (Q4ARCH-G4): in-graph MTP prompt pass (LLAMA_MTP_PROMPT_INGRAPH=1)
struct llm_mtp_ingraph_params {
    enum mode_t {
        MODE_OFF  = 0,
        MODE_SKIP = 1, // prompt ubatch wholly before keep_from: crop last layer to carry row only
        MODE_KEEP = 2, // prompt ubatch in kept tail: run MTP K/V-only block inside target graph
    };
    mode_t mode = MODE_OFF;
    ggml_tensor * carry = nullptr;                     // persistent F32 [n_embd_nextn, 1] device carry row
    const llama_memory_context_i * mctx_dft = nullptr; // draft memory context for this ubatch (MODE_KEEP only)
    const void * mem_dft = nullptr;                    // owning draft memory identity for graph reuse
    bool crop_to_carry_only = false;                   // MODE_SKIP: crop last layer to carry row (or single last output)
};

// [PF-WAVE1] Persistent 4-slot pinned host upload ring for stream-ordered async H2D of packed prefill inputs
// (tok_embd + ple_emb). Avoids per-chunk cudaMallocHost/cudaHostRegister and removes sync_before_set_inputs stalls.
struct llama_pinned_upload_ring {
    struct slot_t {
        ggml_backend_buffer_t buf     = nullptr;
        ggml_backend_event_t  ev      = nullptr;
        ggml_backend_dev_t    dev     = nullptr;
        size_t                cap     = 0;
        bool                  pending = false;
    };
    static constexpr int    N_SLOTS        = 4;
    static constexpr size_t MAX_SLOT_BYTES = 32ULL << 20;

    std::array<slot_t, N_SLOTS> slots{};
    int next_slot = 0;

    void free_all(ggml_backend_sched_t sched) {
        bool any_pending = false;
        for (const auto & s : slots) {
            any_pending = any_pending || s.pending;
        }
        if (any_pending && sched != nullptr) {
            ggml_backend_sched_synchronize(sched);
        }
        for (auto & s : slots) {
            if (s.buf) { ggml_backend_buffer_free(s.buf); s.buf = nullptr; }
            if (s.ev)  { ggml_backend_event_free(s.ev);   s.ev  = nullptr; }
            s.dev = nullptr;
            s.cap = 0;
            s.pending = false;
        }
        next_slot = 0;
    }

    int acquire(ggml_backend_t backend, size_t total_bytes, uint8_t * & out_ptr) {
        out_ptr = nullptr;
        if (!backend || total_bytes == 0 || total_bytes > MAX_SLOT_BYTES) {
            return -1;
        }
        ggml_backend_dev_t dev = ggml_backend_get_device(backend);
        ggml_backend_buffer_type_t host_buft = dev ? ggml_backend_dev_host_buffer_type(dev) : nullptr;
        if (!dev || !host_buft) {
            return -1;
        }
        const int idx = next_slot;
        auto & s = slots[idx];
        if (s.pending) {
            ggml_backend_event_synchronize(s.ev);
            s.pending = false;
        }
        if (!s.buf || s.dev != dev || s.cap < total_bytes) {
            if (s.buf) { ggml_backend_buffer_free(s.buf); s.buf = nullptr; s.cap = 0; }
            if (s.ev && s.dev != dev) { ggml_backend_event_free(s.ev); s.ev = nullptr; }
            const size_t alloc_sz = (total_bytes + 4095) & ~size_t(4095);
            s.buf = ggml_backend_buft_alloc_buffer(host_buft, alloc_sz);
            if (!s.buf) {
                return -1;
            }
            if (!s.ev) {
                s.ev = ggml_backend_event_new(dev);
                if (!s.ev) {
                    ggml_backend_buffer_free(s.buf);
                    s.buf = nullptr;
                    return -1;
                }
            }
            s.dev = dev;
            s.cap = alloc_sz;
        }
        next_slot = (next_slot + 1) % N_SLOTS;
        out_ptr = (uint8_t *) ggml_backend_buffer_get_base(s.buf);
        return idx;
    }

    // at1: where the n1 bytes go in t1; n2 = 0: nothing for t2
    void commit_async2(int idx, ggml_backend_t backend, ggml_tensor * t1, size_t n1, ggml_tensor * t2, size_t off2, size_t n2, size_t at1 = 0) {
        auto & s = slots[idx];
        const uint8_t * base = (const uint8_t *) ggml_backend_buffer_get_base(s.buf);
        ggml_backend_tensor_set_async(backend, t1, base, at1, n1);
        if (n2 > 0) {
            ggml_backend_tensor_set_async(backend, t2, base + off2, 0, n2);
        }
        ggml_backend_event_record(s.ev, backend);
        s.pending = true;
    }
};

// [Q4S-WIN] Check whether a host-resident 2D embedding table can be staged as raw quantized rows
// and dequantized on CUDA via ggml_get_rows (eliminating the CPU split on decode/verify windows).
bool llama_host_rows_ok(const ggml_tensor * table, int64_t packed_ne0);

ggml_backend_t llama_sched_backend_for_dev(ggml_backend_sched_t sched, ggml_backend_dev_t dev);

// low-rank draft head screen (LLAMA_DRAFT_HEAD_PCA=1), owned by the context, all null when off
struct llm_draft_head_pca {
    ggml_tensor       * basis  = nullptr; // [n_embd, rank] F16, orthonormal rows
    ggml_tensor       * screen = nullptr; // [rank, n_vocab] Q4_0 or Q8_0, the head in that basis
    const ggml_tensor * src    = nullptr; // the output head the screen was made from
    int32_t             pick   = 0;       // rows of src scored exactly per draft position

    bool operator==(const llm_draft_head_pca & other) const {
        return basis == other.basis && screen == other.screen && src == other.src && pick == other.pick;
    }
};

struct llm_graph_params {
    const llama_model * model = nullptr;

    llama_hparams hparams;
    llama_cparams cparams;

    llama_ubatch ubatch; // note: intentionally make a copy

    llm_graph_type gtype;

    ggml_backend_sched_t sched;
    ggml_backend_t backend_cpu;

    const llama_adapter_cvec     * cvec;
    const llama_adapter_loras    * loras;
    const llama_memory_context_i * mctx;
    const llama_cross            * cross;
    const llama_hadamard_rotations * hadamard_rotations;
    const llama_hadamard_rotations * hadamard_inverses;
    const llama_moe_cache        * moe_cache;

    const llama_prec_policy * prec_policy = nullptr;

    const llama_hadamard * hdmd = nullptr;

    ggml_tensor * layer_inp_dev = nullptr; // own layer input device buffer (write)
    ggml_tensor * layer_inp_src = nullptr; // ctx_other's layer input device buffer (read)
    ggml_tensor * h_nextn_dev   = nullptr; // own h_nextn device buffer (write)
    ggml_tensor * h_nextn_src   = nullptr; // ctx_state_src's h_nextn device buffer (read)

    std::map<llama_seq_id, llama_sampler *> samplers;

    // draft-only vocabulary shortlist: [n_sel] I32 token ids owned by the context, or nullptr
    ggml_tensor * draft_vocab_ids = nullptr;

    // [#81] compact resident draft head [n_embd, n_sel] owned by the context, and the head tensor it replaces
    // (the compact logits are used only for that head), or nullptr
    ggml_tensor       * draft_vocab_compact     = nullptr;
    const ggml_tensor * draft_vocab_compact_src = nullptr;

    // bit per full-head fallback reason already warned about, owned by the context (warn once per context)
    std::atomic<uint32_t> * draft_vocab_warned = nullptr;

    // [#69] sampled MTP chain inputs, owned by the context (llama_context::mtp_chain_samp)
    const std::vector<float> * mtp_chain_samp = nullptr;

    static bool samplers_equal(
          const std::map<llama_seq_id, llama_sampler *> & lhs,
          const std::map<llama_seq_id, llama_sampler *> & rhs) {
        if (lhs.size() != rhs.size()) {
            return false;
        }
        for (const auto & [seq_id, sampler] : lhs) {
            auto it = rhs.find(seq_id);
            if (it == rhs.end() || it->second != sampler) {
                return false;
            }
        }
        return true;
    }

    uint32_t n_outputs;

    llm_graph_cb cb;

    llm_graph_result * res;

    // fork: the owning model (EXL3 side tensors for build_lora_mm) is the upstream `model` member at the top

    // [B1] layer-major prefill (LLAMA_B1, qwen4exp): build only the layers [b1_il0, b1_il1) (b1_il1 < 0: to the end).
    // A range that starts above layer 0 reads the hidden state from b1_carry, a range that stops before the last layer
    // writes it back there and builds no output. Set after construction.
    int32_t       b1_il0   = 0;
    int32_t       b1_il1   = -1;
    ggml_tensor * b1_carry = nullptr;

    // [PLEPF] the context's PLE page prefetch (null when off); set after construction
    llama_ple_prefetch * ple_pf = nullptr;
    // [PF-WAVE1] persistent pinned async upload ring for packed prefill inputs (null when off)
    llama_pinned_upload_ring * pf_upload = nullptr;
    const llama_ink_stream * moe_stream = nullptr; // fork (INKSTREAM): armed prompt expert streamer, or nullptr
    const llama_peer_experts * moe_peer = nullptr; // [PEERX] second-card expert tier (GGML_PEER_EXPERTS), or nullptr
    llama_moe_dual_prefill * moe_dual_pf = nullptr; // hybrid dual-engine interactive prefill (128..16K), or nullptr
    // [TSPLITBS] tensor split: the backend sampler chains run on this single-card backend (logits rows gathered
    // to it), or nullptr (LLAMA_TSPLIT_BACKEND_SAMPLER)
    ggml_backend_t backend_sampler = nullptr;
    // [TSPVOCAB] tensor split + LLAMA_TSPLIT_TOPK_SHARD=1: first vocab id of each card's head slice, or nullptr
    const std::vector<float> * tsplit_shard_offs = nullptr;
    // [TSPLITVOCAB] tensor split: the draft shortlist head (draft_vocab_compact) and its id map live on this single-card
    // backend (the sampler card), or nullptr (LLAMA_TSPLIT_DRAFT_VOCAB)
    ggml_backend_t draft_vocab_backend = nullptr;

    // [RTPORT] 1-row MTP step whose token embedding row is a device input (LLAMA_MTP_PIPELINE); set after construction
    bool mtp_tok_row = false;
    // fork AIPFIX ONEPATH: ggml_moe_bank_onepath_live() when the params were taken; a graph built either way is only
    // reused while it holds (the one path drops the bank graph)
    bool moe_onepath_live = false;
    // [PP-DIRECT] signature of 100%-resident layers reading VRAM cache banks directly on large-batch prefill
    // (0 for decode <= max_batch or when no layer is complete). Ensures graph rebuilds when fill completes or decode evicts.
    uint64_t moe_pp_direct_sig = 0;
    // [PP-PIPE] Planned end-of-call n_kv so adaptive indexer sub-tiling keeps a static graph topology across chunks.
    uint32_t pp_plan_n_kv = 0;
    // fork (NANO-EXACT-PF B5/Blocker #5/#6): effective single-sequence verify / replay metadata
    // (0 = ordinary demand; >= 1 = EXACT_VERIFY with op_params[8]=prefix, op_params[9]=skip|(replay<<16)).
    int32_t moe_verify_prefix      = 0;
    int32_t moe_verify_skip_prefix = 0;
    bool    moe_verify_is_replay   = false;

    // true for a graph built only to reserve compute buffers (llama_context::graph_reserve): its output rows are
    // placeholders and may sit on sequences that have no backend sampler (none is attached yet at context creation)
    // set after construction, so it stays last
    bool is_reserve = false;
    const llm_b1_ffn * b1_ffn = nullptr;
    int b1_ffn_phase = 0; // 1: attention/router, 2: packed experts, 3: residual combine
    llm_gdn_state_dst_stats * gdn_state_dst = nullptr;
    // single-card MTP drafter under -sm tensor (GGML_TS_DRAFT_ONE_CARD): model weight -> single-GPU tensor
    const std::unordered_map<const ggml_tensor *, ggml_tensor *> * weight_remap = nullptr;
    llm_mtp_ingraph_params mtp_ingraph {};
    uint64_t cvec_version = 0;
    const llama_adapter_cvec_rows * cvec_rows = nullptr;
    llama_cvec_rows_mode cvec_rows_mode = LLAMA_CVEC_ROWS_ALL;
    bool has_cb_eval = false;

    // dynamic loop-adapter pass override (0 = model default, >= 1 = explicit pass count clamped to [min, max])
    int32_t n_loop_passes = 0;

    // [NANO-SHORTLIST] zero-copy prefix slice [0, draft_vocab_ids->ne[0]) of this head tensor via ggml_view_2d, or nullptr
    const ggml_tensor * draft_vocab_prefix_src = nullptr;

    llm_draft_head_pca draft_head_pca = {};

    // GPU Tail Speculative Draft-Ahead (LLAMA_MTP_DRAFT_AHEAD=1): persistent private GPU scratch
    // base tensors populated by k_mtp_ahead_prep + k_mtp_ahead_fill_mask on the draft stream.
    bool          mtp_ahead_active = false;
    ggml_tensor * mtp_ahead_tokens = nullptr; // I32 [max_rows] on GPU (used when tok_embd is on GPU)
    ggml_tensor * mtp_ahead_embd   = nullptr; // F32 [n_embd, max_rows] on GPU (used when tok_embd is host-pinned)
    ggml_tensor * mtp_ahead_h      = nullptr; // F32 [n_embd, max_rows] on GPU
    ggml_tensor * mtp_ahead_mask   = nullptr; // F16 [mask_n_kv_cap, max_rows] on GPU


    // return true if the "other" params would result in a graph with the same topology as with the current params
    //   having the same topology allows us to reuse the graph in some cases
    bool allow_reuse(const llm_graph_params & other) const {
        // first check the ubatch
        bool can_reuse_ubatch =
            ubatch.equal_seqs() == other.ubatch.equal_seqs() &&
            ubatch.n_tokens     == other.ubatch.n_tokens &&
            ubatch.n_seq_tokens == other.ubatch.n_seq_tokens &&
            ubatch.n_seqs       == other.ubatch.n_seqs &&
            ubatch.n_seqs_unq   == other.ubatch.n_seqs_unq &&
            ubatch.leaf_skip    == other.ubatch.leaf_skip && // TREELITE-b: the leaf's conv window is baked into the graph
            ubatch.solo.same_topology(other.ubatch.solo) &&
            ubatch.verify_guaranteed == other.ubatch.verify_guaranteed && // Blocker #5: verify prefix baked into EXACT_VERIFY op_params[8]
            ubatch.is_mixed()   == other.ubatch.is_mixed() &&
            (
                (!ubatch.token && !other.ubatch.token) ||
                (!ubatch.embd  && !other.ubatch.embd)  ||
                (ubatch.token && other.ubatch.token && ubatch.embd && other.ubatch.embd)
            ) &&
            (!ubatch.embd_state == !other.ubatch.embd_state) &&
            (!ubatch.embd_row   == !other.ubatch.embd_row);

        // when we split the batch using "equal_seqs" we have to verify that the participating sequences are the same
        //   the reason is because the set of attention streams would be different for different sequences
        if (can_reuse_ubatch && ubatch.equal_seqs()) {
            if (!ubatch.data) {
                // if the old ubatch does not own it's data, then we cannot guarantee that it is still alive, and
                //   therefore we cannot perform the sequence id check. normally should never happen
                can_reuse_ubatch = false;
            } else {
                for (uint32_t s = 0; s < ubatch.n_seqs_unq; ++s) {
                    can_reuse_ubatch &= ubatch.seq_id_unq[s] == other.ubatch.seq_id_unq[s];
                }
            }
        }

        // LLAMA_VERIFY_RAGGED: the rows per stream are baked into the graph (row groups, per-stream views, conv maps)
        if (can_reuse_ubatch && (ubatch.is_ragged() || other.ubatch.is_ragged())) {
            can_reuse_ubatch = ubatch.is_ragged() && other.ubatch.is_ragged() && ubatch.data->seq_rows == other.ubatch.data->seq_rows;
        }

        // [POSTREV4] the FA row-group hint is baked into the graph; a different sequence layout rebuilds it
        if (can_reuse_ubatch && llm_graph_mu_split_enabled() && !ubatch.equal_seqs()) {
            can_reuse_ubatch = ubatch.data && llm_graph_ubatch_row_groups(ubatch) == llm_graph_ubatch_row_groups(other.ubatch);
        }

        // [UNION-SFA] the contiguous same-sequence marker is baked into sparse FA nodes; rebuild if contiguity changes
        if (can_reuse_ubatch && llm_graph_union_sfa_enabled() &&
                ubatch.n_seq_tokens >= 2 && ubatch.n_seq_tokens <= 4) {
            can_reuse_ubatch = ubatch.data != nullptr &&
                llm_graph_ubatch_union_sfa_contig_seqs(ubatch) == llm_graph_ubatch_union_sfa_contig_seqs(other.ubatch);
        }

        // [HYDRA] the rows of each card are baked into the graph
        if (can_reuse_ubatch && model && llama_hydra_active(*model)) {
            can_reuse_ubatch = llama_hydra_dev0_rows(ubatch) == llama_hydra_dev0_rows(other.ubatch);
        }

        if (!can_reuse_ubatch) {
            return false;
        }

        if (n_outputs != other.n_outputs) {
            return false;
        }

        if (n_loop_passes != other.n_loop_passes) {
            return false;
        }

        if (!samplers_equal(samplers, other.samplers)) {
            return false;
        }

        if (samplers.size() > 0) {
            if (!ubatch.data || !other.ubatch.data) {
                return false;
            }

            // check that the outputs are the same for all samplers
            for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
                if (ubatch.output[i]    != other.ubatch.output[i] ||
                    ubatch.seq_id[i][0] != other.ubatch.seq_id[i][0]) {
                    return false;
                }
            }
        }

        // [MTPKVC] (flag on only, so flag-off reuse is unchanged) mixed MTP graphs bake which rows are outputs into the graph topology
        if (gtype == LLM_GRAPH_TYPE_DECODER_MTP && n_outputs > 0 && n_outputs < ubatch.n_tokens && llama_mtp_mixed_kvonly_enabled()) {
            if (!ubatch.data || !other.ubatch.data || !ubatch.output || !other.ubatch.output) {
                return false;
            }

            for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
                if ((ubatch.output[i] != 0) != (other.ubatch.output[i] != 0)) {
                    return false;
                }
            }
        }

        // TODO: https://github.com/ggml-org/llama.cpp/pull/24340#discussion_r3448035248
        if (cparams.nextn_layer_offset != other.cparams.nextn_layer_offset || cparams.dspark_walk != other.cparams.dspark_walk ||
            cparams.dspark_ids_out != other.cparams.dspark_ids_out || cparams.dspark_sample_k != other.cparams.dspark_sample_k ||
            cparams.dspark_sample_t != other.cparams.dspark_sample_t) {
            return false;
        }

        if (b1_il0 != other.b1_il0 || b1_il1 != other.b1_il1 || b1_carry != other.b1_carry || b1_ffn != other.b1_ffn || b1_ffn_phase != other.b1_ffn_phase) {
            return false;
        }

        if (mtp_tok_row != other.mtp_tok_row) {
            return false;
        }

        if (mtp_ahead_active != other.mtp_ahead_active ||
            mtp_ahead_tokens != other.mtp_ahead_tokens ||
            mtp_ahead_embd   != other.mtp_ahead_embd   ||
            mtp_ahead_h      != other.mtp_ahead_h      ||
            mtp_ahead_mask   != other.mtp_ahead_mask) {
            return false;
        }

        // [VOCABDEF #134] a bypassed shortlist builds the full-head draft graph
        if (draft_vocab_ids != other.draft_vocab_ids || draft_vocab_compact != other.draft_vocab_compact ||
            draft_vocab_prefix_src != other.draft_vocab_prefix_src) {
            return false;
        }

        if (!(draft_head_pca == other.draft_head_pca)) {
            return false;
        }

        if (moe_onepath_live != other.moe_onepath_live) {
            return false;
        }

        if (moe_pp_direct_sig != other.moe_pp_direct_sig || pp_plan_n_kv != other.pp_plan_n_kv) {
            return false;
        }

        if (ubatch.verify_collect_ids != other.ubatch.verify_collect_ids ||
                moe_verify_prefix != other.moe_verify_prefix ||
                moe_verify_skip_prefix != other.moe_verify_skip_prefix ||
                moe_verify_is_replay != other.moe_verify_is_replay) {
            return false;
        }

        if (moe_stream != other.moe_stream) {
            return false;
        }

        if (moe_dual_pf != other.moe_dual_pf) {
            return false;
        }

        if (moe_peer != other.moe_peer) {
            return false;
        }

        // fork (Q4ARCH-G4): in-graph MTP prompt pass topology check
        if (mtp_ingraph.mode != other.mtp_ingraph.mode ||
            mtp_ingraph.carry != other.mtp_ingraph.carry ||
            mtp_ingraph.mem_dft != other.mtp_ingraph.mem_dft ||
            mtp_ingraph.crop_to_carry_only != other.mtp_ingraph.crop_to_carry_only ||
            (mtp_ingraph.mctx_dft != nullptr) != (other.mtp_ingraph.mctx_dft != nullptr)) {
            return false;
        }

        // [MTP-BATCH] multi-slot chained MTP bakes the per-step slot count S into the graph topology
        if (cparams.mtp_chain && ubatch.n_seqs_unq > 1) {
            if (!ubatch.data || !other.ubatch.data || !ubatch.output || !other.ubatch.output || !ubatch.seq_id || !other.ubatch.seq_id) {
                return false;
            }
            auto chain_width = [](const llama_ubatch & ub) -> int64_t {
                int64_t nc = 0;
                while (nc < (int64_t) ub.n_tokens && ub.output[nc] == 0) {
                    ++nc;
                }
                if (nc >= (int64_t) ub.n_tokens || !ub.seq_id[nc]) {
                    return -1;
                }
                const llama_seq_id first_seq = ub.seq_id[nc][0];
                int64_t w = 1;
                while (nc + w < (int64_t) ub.n_tokens && ub.seq_id[nc + w] && ub.seq_id[nc + w][0] != first_seq) {
                    ++w;
                }
                return w;
            };
            if (chain_width(ubatch) != chain_width(other.ubatch)) {
                return false;
            }
        }

        return
            cparams.embeddings              == other.cparams.embeddings              &&
            cparams.embeddings_nextn        == other.cparams.embeddings_nextn        &&
            cparams.embeddings_nextn_masked == other.cparams.embeddings_nextn_masked &&
            cparams.mtp_confidence          == other.cparams.mtp_confidence          &&
            cparams.mtp_chain               == other.cparams.mtp_chain               &&
            cparams.mtp_chain_merge         == other.cparams.mtp_chain_merge         &&
            cparams.mtp_chain_top_k         == other.cparams.mtp_chain_top_k         &&
            cparams.causal_attn             == other.cparams.causal_attn             &&
            layer_inp_dev == other.layer_inp_dev &&
            layer_inp_src == other.layer_inp_src &&
            h_nextn_dev   == other.h_nextn_dev   &&
            h_nextn_src   == other.h_nextn_src   &&
            weight_remap  == other.weight_remap  &&
            model == other.model &&
            gtype == other.gtype &&
            cvec  == other.cvec  &&
            cvec_version == other.cvec_version &&
            cvec_rows_mode == other.cvec_rows_mode &&
            has_cb_eval  == other.has_cb_eval  &&
            loras == other.loras &&
            cross == other.cross;
    }
};

// the rows of a table in host memory that belong to a batch's tokens, sent to the card as they are stored; a GET_ROWS there with the ids 0..n-1 expands them
class llm_graph_input_host_rows : public llm_graph_input_i {
public:
    // pages_of: a model whose lazily mapped tables want their pages asked for before they are read
    llm_graph_input_host_rows(const ggml_tensor * table, int64_t n_tok,
                              llama_pinned_upload_ring * pf_upload = nullptr,
                              ggml_backend_t gpu_be = nullptr,
                              const llama_model * pages_of = nullptr)
        : table(table), n_tok(n_tok), pf_upload(pf_upload), gpu_be(gpu_be), pages_of(pages_of) {}

    void set_input(const llama_ubatch * ubatch) override;

    bool can_reuse(const llm_graph_params & params) override {
        return (int64_t) params.ubatch.n_tokens == n_tok &&
                params.ubatch.token != nullptr &&
                !params.ubatch.is_mixed() &&
                !params.mtp_tok_row &&
                !params.cparams.mtp_chain;
    }

    bool sync_before_set_inputs() const override {
        const bool raw_on_gpu = raw && raw->buffer && !ggml_backend_buffer_is_host(raw->buffer);
        const bool ids_on_gpu = raw_ids && raw_ids->buffer && !ggml_backend_buffer_is_host(raw_ids->buffer);
        if (pf_upload != nullptr && gpu_be != nullptr && raw_on_gpu && ids_on_gpu) {
            return false; // stream-ordered async H2D via pf_upload
        }
        return raw_on_gpu || ids_on_gpu;
    }

    const ggml_tensor * table   = nullptr;
    ggml_tensor       * raw     = nullptr; // [ne0, n_tok] in table->type
    ggml_tensor       * raw_ids = nullptr; // I32 [n_tok] = {0..n_tok-1}
    int64_t             n_tok   = 0;
    llama_pinned_upload_ring * pf_upload = nullptr;
    ggml_backend_t      gpu_be  = nullptr;
    const llama_model * pages_of = nullptr;
    std::vector<uint8_t> raw_buf;
    std::vector<int32_t> raw_iota;
};


class llm_graph_result {
public:
    llm_graph_result(int64_t max_nodes);

    virtual ~llm_graph_result();

    ggml_tensor * get_inp_tokens()  const { return t_inp_tokens; }
    ggml_tensor * get_logits()      const { return t_logits; }
    ggml_tensor * get_logits_ref()  const { return t_logits_ref; }
    ggml_tensor * get_embd()        const { return t_embd; }
    ggml_tensor * get_embd_pooled() const { return t_embd_pooled; }
    ggml_tensor * get_h_nextn()     const { return t_h_nextn; }

    ggml_tensor * get_layer_inp(int il) const { return t_layer_inp[il]; }

    ggml_cgraph  * get_gf()  const { return gf; }
    void           set_gf(ggml_cgraph * g) { gf = g; }
    ggml_context * get_ctx() const { return ctx_compute.get(); }

    int64_t get_max_nodes() const;
    const llm_b1_ffn * get_b1_ffn() const { return params.b1_ffn; }
    int get_b1_ffn_phase() const { return params.b1_ffn_phase; }
    bool get_moe_onepath_live() const { return params.moe_onepath_live; }
    int32_t get_moe_verify_prefix()      const { return params.moe_verify_prefix; }
    int32_t get_moe_verify_skip_prefix() const { return params.moe_verify_skip_prefix; }
    bool    get_moe_verify_is_replay()   const { return params.moe_verify_is_replay; }
    uint32_t get_pp_plan_n_kv()          const { return params.pp_plan_n_kv; }

    void reset();

    void set_inputs(const llama_ubatch * ubatch);
    // TREELITE-b (llama-spec-leaf.cpp): the inputs of a ubatch whose last row is a tree leaf (ubatch->leaf_skip > 0)
    void set_inputs_leaf(const llama_ubatch * ubatch);
    void set_outputs(const llm_graph_params & params);

    // try to update the existing graph result using the new graph parameters in order to reuse it
    // this can only be done if we determine that the resulting graph using the new graph parameters
    //   would be identical to the existing graph. in that case, we simply have to update the memory
    //   contexts of the input tensors of the graph and we can reuse it for another computation
    // return true if the graph was updated and can be reused
    bool can_reuse(const llm_graph_params & params);

    llm_graph_input_i * add_input(llm_graph_input_ptr input);

    // rows that reach the graph as stored (llm_graph_input_host_rows) and the tables they are from
    std::map<const ggml_tensor *, const ggml_tensor *> staged_tables() const;

    void add_fused_node(llm_graph_fused_node result);

    // R2-M2: Graph-owned KV-tier score bindings (unbound automatically on reset() and destruction).
    void add_kv_tier_score(ggml_backend_dev_t dev, const ggml_tensor * scores) {
        if (dev && scores) {
            kv_tier_score_bindings.emplace_back(dev, scores);
        }
    }

    // Hadamard-transformed activations, keyed by (input, rotation): folded weights that read the same activation share one transform
    ggml_tensor * get_hdmd_input(const ggml_tensor * cur, const ggml_tensor * rot) const;
    void          set_hdmd_input(const ggml_tensor * cur, const ggml_tensor * rot, ggml_tensor * res);

    const std::vector<llm_graph_fused_node> & get_fused_nodes() const { return fused_nodes; }

    void set_params(const llm_graph_params & params);



    // important graph nodes
    ggml_tensor * t_inp_tokens  = nullptr;
    ggml_tensor * t_inp_embd    = nullptr; // [n_embd_inp, n_tokens]
    ggml_tensor * t_logits      = nullptr;
    ggml_tensor * t_self_draft  = nullptr; // I32 [n_draft], the ids of the self-draft draft rows
    ggml_tensor * t_mtp_conf    = nullptr;
    ggml_tensor * t_logits_ref  = nullptr; // opt-in LoopCD-Logits reference pass logits
    ggml_tensor * t_embd        = nullptr;
    ggml_tensor * t_embd_pooled = nullptr;
    ggml_tensor * t_h_nextn     = nullptr; // [n_embd, n_outputs] hidden state before final output norm
    ggml_tensor * t_logits_ids  = nullptr; // [n_sel] when t_logits rows are a vocabulary shortlist: row -> token id

    std::vector<ggml_tensor *> t_layer_inp;

    std::map<llama_seq_id, ggml_tensor *> t_sampled_logits;
    std::map<llama_seq_id, ggml_tensor *> t_candidates;
    std::map<llama_seq_id, ggml_tensor *> t_sampled;
    ggml_tensor * t_greedy_rows = nullptr;
    ggml_tensor * t_greedy_pick = nullptr; // the logits of those picks [1, 1, n_rows], see llama_get_sampled_pick_ith
    std::vector<uint32_t> greedy_rows;

    // row-block sampling (speculative verification): per sequence, the sampled ids of all its output rows
    // ([n_rows] I32) and the logit row of each entry
    std::map<llama_seq_id, ggml_tensor *> t_sampled_rows;
    std::map<llama_seq_id, ggml_tensor *> t_sampled_rows_pick; // the same of an argmax chain
    std::map<llama_seq_id, std::vector<uint32_t>> sampled_rows;
    // row-block sampled distributions ([K, n_rows]): exported alongside t_sampled_rows for non-argmax
    // chains so exact p/q speculative verification can compute min(1, p/q) and the (p - q)_+ residual
    struct sampled_rows_dist {
        ggml_tensor * probs      = nullptr;
        ggml_tensor * logits     = nullptr;
        ggml_tensor * candidates = nullptr;
    };
    std::map<llama_seq_id, sampled_rows_dist> t_sampled_rows_dist;
    // top-k row export (a row-block chain that only truncates): per sequence the K kept ids and logits of each row
    // ([K, n_rows] I32 and F32), sent to the host instead of the full logit rows
    std::map<llama_seq_id, std::pair<ggml_tensor *, ggml_tensor *>> t_topk_rows;
    // [HEADTOPK] LLAMA_HEADTOPK=1 (default off): every output row of this graph goes to a top-k truncation chain (K ids +
    // K logits leave the card, the host finishes top-p / temp / dist), so the host never reads t_logits; it is then not
    // marked as a graph output and a backend may fuse the LM head with the top-k (ggml-cuda HEADTOPK matcher)
    bool logits_internal = false;
    std::vector<llm_graph_fused_node> fused_nodes;
    std::vector<std::pair<ggml_backend_dev_t, const ggml_tensor *>> kv_tier_score_bindings;
    std::map<llama_seq_id, ggml_tensor *> t_sampled_probs;

    std::vector<ggml_tensor *> t_sampling_all;

    std::vector<llm_graph_input_ptr> inputs;
    bool mtp_device_input = false; // fork: device-input and host-input allocations cannot share a graph
    bool mtp_ahead_input  = false; // LLAMA_MTP_DRAFT_AHEAD: draft-ahead scratch graph cannot share with normal draft
    bool mtp_mixed_kvonly = false; // [MTPKVC] this graph ran the mixed catch-up K/V-only + output-only MTP path
    std::vector<std::pair<int32_t, ggml_tensor *>> moe_verify_routes;
    bool    moe_verify_emitted         = false; // Blocker #6: true iff this graph emitted at least one EXACT_VERIFY node
    int32_t moe_verify_emitted_layers  = 0;     // Should-Fix #1: routed layers that emitted EXACT_VERIFY
    int32_t moe_verify_fallback_layers = 0;     // Should-Fix #1: routed layers that fell back despite verify prefix > 0
    int64_t mtp_mixed_catchup = 0;
    int64_t mtp_mixed_outputs = 0;

    std::map<std::pair<const ggml_tensor *, const ggml_tensor *>, ggml_tensor *> hdmd_inputs;

    ggml_context_ptr ctx_compute;

    // memory buffers used to evaluate the model
    std::unique_ptr<uint8_t[]> buf_compute_meta;
    size_t buf_compute_meta_size = 0;

    ggml_cgraph * gf;

    int64_t max_nodes;

private:
    // keep a copy of the previous graph parameters
    // we will use this to determine whether the graph can be reused by comparing them with the new parameters
    // note: these are updated after constructing the new graph
    llm_graph_params params;

    // env: LLAMA_GRAPH_RESULT_DEBUG
    int debug = 0;
};

using llm_graph_result_ptr = std::unique_ptr<llm_graph_result>;

//
// llm_graph_context
//

// used in build_rs to properly order writes and avoid unnecessary copies
using llm_graph_get_rows_fn = std::function<ggml_tensor * (ggml_context *, ggml_tensor * states, ggml_tensor * ids)>;

struct llm_graph_qkv {
    ggml_tensor * q; // [n_embd_head, n_head,    n_tokens]
    ggml_tensor * k; // [n_embd_head, n_head_kv, n_tokens]
    ggml_tensor * v; // [n_embd_head, n_head_kv, n_tokens]
};

struct llm_graph_amax_src1 {
    ggml_tensor * res;     // cur rescaled
    ggml_tensor * scale_s; // scale to undo on the matmul result, or nullptr
};

struct llm_graph_moe_cache_slots {
    ggml_tensor * slots;   // [n_expert_used, n_tokens] slots of the selected experts in the MoE cache, or nullptr
    ggml_tensor * cpu_ids; // [n_expert_used, n_tokens] misses computed from the host experts, -1 for the other experts, or nullptr
    bool          og_cs_emitted = false; // true iff ONEGRAPH lookup attached x_latent for CPU-split join after down
    ggml_tensor * og_node = nullptr;     // raw GGML_OP_MOE_OG_SLOTS tensor (for joint cross-bucket skip ordering)
};

struct llm_graph_context {
    const llama_lsa_ctx_scope lsa_ctx_scope;

    const llama_model & model;

    const llama_hparams & hparams;
    const llama_cparams & cparams;
    const llama_ubatch  & ubatch;
    // LLAMA_LSA_MULTI=1: the LSA builders read lsa_ubatch(), the stream's own rows while a per-stream LSA layer is built
    mutable const llama_ubatch * lsa_ub = nullptr;
    const llama_ubatch & lsa_ubatch() const { return lsa_ub ? *lsa_ub : ubatch; }
    // LLAMA_LSA_MULTI_BATCH=1: while stream lsa_mb_u of lsa_mb_ns is built, the un-rotated K and Q rows of every stream
    // (lsa_mb_k, lsa_mb_q; rows stream-major) and that stream's own views of them (lsa_mb_k_u, lsa_mb_q_u). The first
    // stream of a layer that needs a batched node builds it (keys, summed query, index query); the others take columns.
    mutable ggml_tensor *       lsa_mb_k   = nullptr;
    mutable ggml_tensor *       lsa_mb_q   = nullptr;
    mutable const ggml_tensor * lsa_mb_k_u = nullptr;
    mutable const ggml_tensor * lsa_mb_q_u = nullptr;
    mutable int64_t             lsa_mb_u   = 0;
    mutable int64_t             lsa_mb_ns  = 0;
    mutable ggml_tensor *       lsa_mb_pn  = nullptr; // [d_idx, T] index keys of every row
    mutable const ggml_tensor * lsa_mb_wk  = nullptr;
    mutable ggml_tensor *       lsa_mb_qs  = nullptr; // [d_kv, T] GQA-summed query of every row
    mutable ggml_tensor *       lsa_mb_qi  = nullptr; // [d_idx, T] index query of every row
    mutable const ggml_tensor * lsa_mb_wq  = nullptr;
    mutable bool                lsa_mb_counted = false; // this graph is in the batched-chain graph count

    const int64_t n_embd;
    const int64_t n_layer;
    const int64_t n_layer_nextn;
    const int64_t n_rot;
    const int64_t n_ctx;       // user-specified context size (can be different from n_ctx_train)
    const int64_t n_head;
    const int64_t n_head_kv;
    const int64_t n_embd_head_k;
    const int64_t n_embd_k_gqa;
    const int64_t n_embd_head_v;
    const int64_t n_embd_v_gqa;
    const int64_t n_expert;
    const int64_t n_expert_used;

    const float freq_base;
    const float freq_scale;
    const float ext_factor;
    const float attn_factor;
    const float beta_fast;
    const float beta_slow;
    const float norm_eps;
    const float norm_rms_eps;

    mutable int64_t n_tokens; // mutable: a HYDRA data-parallel pass builds its layers over its own rows
    const int64_t n_outputs;
    const int32_t n_ctx_orig; // yarn

    const enum llama_pooling_type pooling_type;
    const enum llama_rope_type    rope_type;

    ggml_backend_sched_t sched;

    ggml_backend_t backend_cpu; // TODO: needed by build_attn_mha, figure out a way to remove?

    const llama_adapter_cvec     * cvec;
    const llama_adapter_cvec_rows * cvec_rows;
    const llama_cvec_rows_mode     cvec_rows_mode;
    mutable llm_graph_input_cvec_rows * cvec_rows_inp = nullptr; // shared by all layers
    const llama_adapter_loras    * loras;
    const llama_memory_context_i * mctx;
    const llama_cross            * cross;
    const llama_hadamard_rotations * hadamard_rotations;
    const llama_hadamard_rotations * hadamard_inverses;
    const llama_moe_cache        * moe_cache;
    const llama_ink_stream       * moe_stream = nullptr;
    mutable int                    moe_stream_il = -1; // visit whose experts build_lora_mm_id reads from the streamer
    const llama_peer_experts     * moe_peer = nullptr; // [PEERX] second-card expert tier, or nullptr
    llama_moe_dual_prefill       * moe_dual_pf = nullptr; // hybrid dual-engine interactive prefill, or nullptr
    ggml_backend_t                 backend_sampler = nullptr; // [TSPLITBS] see llm_graph_params
    const std::vector<float>     * tsplit_shard_offs = nullptr; // [TSPVOCAB] see llm_graph_params
    ggml_backend_t                 draft_vocab_backend = nullptr; // [TSPLITVOCAB] see llm_graph_params
    mutable bool                   moe_peer_on = false; // build_lora_mm_id reads the peer copies of the experts

    const llama_prec_policy * prec_policy;

    const llama_hadamard * hdmd;

    ggml_tensor * layer_inp_dev;
    ggml_tensor * layer_inp_src;
    ggml_tensor * h_nextn_dev;
    ggml_tensor * h_nextn_src;

    std::map<llama_seq_id, llama_sampler *> samplers;

    ggml_tensor * draft_vocab_ids; // see llm_graph_params
    ggml_tensor       * draft_vocab_compact;     // see llm_graph_params
    const ggml_tensor * draft_vocab_compact_src; // see llm_graph_params
    const ggml_tensor * draft_vocab_prefix_src;  // see llm_graph_params
    const llm_draft_head_pca draft_head_pca;     // see llm_graph_params
    std::atomic<uint32_t> * draft_vocab_warned; // see llm_graph_params
    const bool is_reserve; // see llm_graph_params
    const std::vector<float> * mtp_chain_samp; // see llm_graph_params
    const int32_t       b1_il0;   // see llm_graph_params
    const int32_t       b1_il1;   // see llm_graph_params (-1 = n_layer)
    ggml_tensor * const b1_carry; // see llm_graph_params
    llama_ple_prefetch * const ple_pf; // see llm_graph_params
    llama_pinned_upload_ring * const pf_upload; // see llm_graph_params
    const bool mtp_tok_row; // see llm_graph_params
    llm_gdn_state_dst_stats * const gdn_state_dst; // see llm_graph_params
    const std::unordered_map<const ggml_tensor *, ggml_tensor *> * const weight_remap; // see llm_graph_params
    const llm_mtp_ingraph_params mtp_ingraph; // fork (Q4ARCH-G4): see llm_graph_params

    ggml_tensor * remap_weight(ggml_tensor * t) const {
        if (weight_remap == nullptr || t == nullptr) {
            return t;
        }
        auto it = weight_remap->find(t);
        return it != weight_remap->end() ? it->second : t;
    }

    // [#81] logits of the compact draft head for `cur` [n_embd, n], [n_sel, n]: plain mul_mat on the activation the
    // head consumes (EXL3: x_rot = H128(suh * cur), the fused kernel's input glue built from generic ops)
    ggml_tensor * build_draft_vocab_compact(ggml_tensor * head_w, ggml_tensor * head_s, ggml_tensor * cur) const;

    // full-head fallback of build_draft_vocab_logits: warns once per context
    ggml_tensor * draft_vocab_fallback(int reason, const char * detail) const;

    // Shared transforms are valid for one graph build only.
    mutable std::map<std::tuple<const ggml_tensor *, const ggml_tensor *, const ggml_tensor *, int64_t, int64_t, int64_t>, ggml_tensor *> hadamard_memo;
    mutable std::map<std::pair<const ggml_tensor *, const ggml_tensor *>, ggml_tensor *> solo_a_memo; // (activation, A) -> A*x

    const llm_graph_cb & cb_func;

    llm_graph_result * res;

    const llama_model * model_ref; // EXL3 side tensors (llama_model::exl3_side_of); null if none

    ggml_context * ctx0 = nullptr;
    ggml_cgraph  * gf   = nullptr;

    // SJ-KVaRN: handed from build_attn (which owns the cache) to build_attn_mha (which owns the FA node)
    mutable struct {
        ggml_tensor * body = nullptr; // seal output (view of the layer's record pool)
        ggml_tensor * desc = nullptr;
        ggml_tensor * selected = nullptr; // QSA candidate positions; invalid slots lie outside the mask
        int32_t bits_k = 0;
        int32_t bits_v = 0;
        bool fused_rot = false; // Q/output rotation inside the FA node (ggml_sj_kvarn_fused_rot_enabled)
        const std::vector<uint32_t> * n_kv_streams = nullptr; // multi-stream: per-stream n_kv (see llm_graph_input_attn_kv)
        const std::vector<uint32_t> * stream_ids   = nullptr; // [MU24D-NONSEQ] physical stream IDs for non-contiguous ubatches
        uint32_t strm_min = UINT32_MAX;                       // [HYDRA] min stream id across full ubatch (UINT32_MAX = derive from stream_ids)
        int64_t  s0_strm  = 0;                                // [HYDRA] first stream index of this pass in the full ubatch (for ragged)
        ggml_tensor * wush_ao = nullptr; // EXPERIMENTAL WUSH-KV: output transform replacing the inverse Hadamard
        bool inksj = false; // INKKV: Inkling pair-packed heads (ggml-inksj.h marker on the node)
        int half_side = -1; // SJKV128-HALF: decode-split half node, real q values in lanes [128*side, +128) (ggml-inksj.h)
        bool half_follow = false; // GLIMLSA-RES: a decode-split half node after the first of its split (ggml-inksj.h)
        bool kunrot = false; // INKKV candidate A: K un-rotated in the cache, the node keeps Q un-rotated (ggml-inksj.h)
        bool swa_plain = false; // SJSWAPLAIN: body == nullptr, a plain FA node in the rotated basis; un-rotate its output
        int rot_group = 0; // SJKV128: un-rotate the output with this ggml_turbo_wht group (0: from the body type / 256)
        int64_t n_kv = 0; // padded KV length for SJ-KVaRN nodes whose mask width < n_kv (e.g. packed kv_rows)
    } sj_kvarn_pending;
    // QSA prompt (LLAMA_QSA_DIRECT_LISTS): final selected-cell rows [n_sel, n_tokens] for the next flash attention node's
    // src[8], so the CUDA sparse path builds its per-tile cell lists from them instead of scanning the n_kv-wide mask
    mutable ggml_tensor * fa_sel_rows = nullptr;
    // QSA direct row lists (LLAMA_QSA_ROWS_PACKED): per-slice valid row counts [n_slices] attached to FA src[8] alongside kv_rows (src[9])
    mutable ggml_tensor * fa_kv_rows_counts = nullptr;
    // LSA compensation (LLAMA_LSA_COMP=2): when set, the next plain flash attention node also writes its row
    // log-sum-exp to lsa_lse (F32 [n_head, n_tokens, n_seq]); the caller takes it and clears both
    mutable bool          lsa_lse_req = false;
    // INKKV row-chunked rel-bias path: one view per (graph input, first row, rows), shared by every layer, so the
    // scheduler uploads each input chunk once per split instead of once per layer (ctx x ub x layers otherwise)
    mutable std::map<std::tuple<const ggml_tensor *, int64_t, int64_t>, ggml_tensor *> inkkv_row_views;
    // Logging only: an earlier full-attention layer's residual projected through this layer's exact Q weights.
    mutable ggml_tensor * lsa_spec_q = nullptr;
    mutable ggml_tensor * lsa_spec_q2 = nullptr; // same target, residual from two attention layers earlier
    mutable ggml_tensor * lsa_spec_q3 = nullptr; // same target, residual from three attention layers earlier
    mutable ggml_tensor * lsa_spec_sel = nullptr;
    // LLAMA_LSA_PICK_EVERY: K cache tensor of the layer whose LSA mask is being built (key of its pick cache); set by
    // build_attn_lsa_mask, taken and cleared by build_attn_lsa_mask_sb
    mutable const ggml_tensor * lsa_pick_kbase = nullptr;
    // LLAMA_LSA_SUM_OP: query index rows + summary plane views handed from build_attn_lsa_mask_blk to the fused select
    // (LLAMA_LSA_PAGE_SUM: lsa_sum_x is the page summary writer node and lsa_sum_n is null)
    mutable ggml_tensor * lsa_sum_q = nullptr;
    mutable ggml_tensor * lsa_sum_x = nullptr;
    mutable ggml_tensor * lsa_sum_n = nullptr;
    // LLAMA_LSA_BLKLIST: block pick [nbs] and block size for the layer's SJ-KVaRN flash attention node; set by
    // build_attn_lsa_mask_sb, taken and cleared by build_attn_mha (cleared by build_attn if no node took it)
    mutable ggml_tensor * lsa_fa_sel = nullptr;
    mutable std::vector<ggml_tensor *> lsa_fa_sel_streams;
    mutable int32_t       lsa_fa_blk = 0;
    mutable const ggml_tensor * lsa_fa_m3 = nullptr; // the mask the pick belongs to (attached only to an FA node on it)
    mutable ggml_tensor * lsa_lse     = nullptr;
    // LLAMA_LSA_VK: the layer's rotated block means ([D*H_kv, lsa_vk_nbs] views, set by build_attn before the mask
    // build when virtual keys can run); the block-list branch then hands the FA node the virtual-key plane instead of
    // the pick (lsa_fa_vk), and build_attn_mha attaches both (lsa_vk_done: the node took them, no merge follows)
    mutable ggml_tensor * lsa_vk_km  = nullptr;
    mutable ggml_tensor * lsa_vk_vm  = nullptr;
    mutable int64_t       lsa_vk_nbs = 0;
    mutable bool          lsa_fa_vk   = false;
    mutable int32_t       lsa_fa_vk_n = 0;     // > 0: the plane holds lsa_fa_vk_n mean-block counts, then the unit pick
    mutable bool          lsa_vk_done = false;
    // multi-stream SJ-KVaRN: per-stream mask views cut to the stream's own n_kv are not contiguous when the ubatch
    // has more than one token row, and FA needs a contiguous mask; the contiguous copies are made once per graph
    // (the mask is shared by every layer)
    // hot-expert bank of the next build_moe_ffn call (set by the model, consumed by the call):
    // the selected experts are split between an always-resident hot bank and the regular (cold) bank
    struct moe_hot_bank {
        ggml_tensor * up       = nullptr;
        ggml_tensor * gate     = nullptr;
        ggml_tensor * down     = nullptr;
        ggml_tensor * hot_map  = nullptr; // F32 [n_expert]: hot slot or -1
    };
    mutable moe_hot_bank  moe_hot;
    mutable ggml_tensor * moe_weights_override = nullptr;
    // fork (NANO-EXACT-PF, LLAMA_NANO_EXACT_PF=1): pre-computed exact router weights and pending exact-PF begin node
    mutable ggml_tensor * moe_early_weights         = nullptr;
    mutable ggml_tensor * moe_og_exact_pending      = nullptr;
    mutable ggml_tensor * moe_og_exact_ids_1d       = nullptr; // pinned into EXACT_WAIT[_UP] src[3] for ggml_gallocr lifetime safety
    mutable ggml_tensor * moe_og_exact_wait_down    = nullptr; // Section 7.3: up_slots_1d pending down-projection join
    mutable int32_t       moe_og_exact_wait_down_il = -1;
    // fork (LOOPSCALE): per-pass expert output row scales of the next build_moe_ffn call ([m, n_expert] planes, set by
    // the model, consumed by the call): gate_up rows before the activation, down rows before the router weights
    mutable ggml_tensor * moe_pass_scale_gate_up = nullptr;
    mutable ggml_tensor * moe_pass_scale_down    = nullptr;
    // fork (EXPMIX): the hot/cold expert banks of the next build_moe_ffn call (set by the model, consumed by the call;
    // llama-expmix.h); the call's own expert tensors are unused (null in a split file)
    mutable llama_expmix_bank moe_split;
    // [B2] static 2-bucket fixed-stride hot/cold expert split (llama-moe-bucket.h); consumed by build_moe_ffn
    mutable llama_moe_bucket_split moe_bucket;
    // fork: expand independent attention between demand lookups and their consumers.
    mutable std::function<void()> moe_overlap;
    mutable ggml_tensor * moe_bucket_slots = nullptr;
    mutable bool          moe_bucket_cs    = false;
    mutable bool          moe_defer_reduce     = false;
    mutable llm_graph_input_cache_prior * moe_prior_inp = nullptr; // [CACHE-PRIOR] graph input (scale + attached layers) shared by all layers
    mutable ggml_tensor * moe_ssd_skip_weights = nullptr; // [B2][SSD-SKIP] router weights forwarded only to build_moe_cache_slots
    // Optional joint cross-bucket OG_SKIP state (leader bucket 0 ranks all active buckets by w_i / bytes_i; followers apply mask).
    struct moe_og_skip_joint_state {
        int32_t       mode             = 0;  // GGML_MOE_OG_SKIP_MODE_*
        int32_t       partner_cache_il = -1;
        int32_t       follower_offset  = 0;
        ggml_tensor * partner_ids      = nullptr;
        ggml_tensor * leader_og        = nullptr;
    };
    mutable moe_og_skip_joint_state moe_og_skip_joint;
    mutable ggml_tensor * moe_last_og_node = nullptr;
    mutable bool          moe_last_ep2         = false; // true if the last deferred-reduce build_moe_ffn ran under EP2
    mutable bool          moe_b1_bypass        = false; // [B1] hot bank call inside the routing phase: compute it now
    mutable ggml_tensor * moe_route_skip       = nullptr; // per-route value >= 0: the cold MUL_MAT_IDs may skip the route
    // fork AIPFIX ONECHAIN: prompt batches of a banked layer run one expert chain; after each regular expert product
    // the bank product of the same projection fills the bank routes (moe_onechain_ids >= 0), see build_moe_ffn
    mutable const moe_hot_bank * moe_onechain_bank = nullptr;
    mutable ggml_tensor * moe_onechain_ids  = nullptr; // I32 [n_expert_used, n_tokens]: bank slot or -1
    mutable ggml_tensor * moe_onechain_cold = nullptr; // F32 [1, n_expert_used, n_tokens]: 1 = regular route, 0 = bank route
    mutable ggml_tensor * sj_kvarn_mask_src = nullptr;
    mutable std::vector<ggml_tensor *> sj_kvarn_mask_s;
    // the same for the rows of the descriptor: a view of its own in every node would be an upload of its own (layers x halves x users per step)
    mutable ggml_tensor * sj_kvarn_desc_src = nullptr;
    mutable std::vector<ggml_tensor *> sj_kvarn_desc_s;
    mutable bool gdn_state_dst_counted = false; // count at most one engaged build per graph context

    llm_graph_context(const llm_graph_params & params);
    virtual ~llm_graph_context() = default;

    void cb(ggml_tensor * cur, const char * name, int il) const;
    ggml_tensor * build_moe_onechain_fill(ggml_tensor * regular, ggml_tensor * bank_w, ggml_tensor * x) const;

    // true when the last layer must be narrowed to the output rows before the nextn hidden state is captured
    bool crop_before_nextn(const ggml_tensor * inp_out_ids) const {
        return inp_out_ids != nullptr && (!cparams.embeddings_nextn || cparams.embeddings_nextn_masked);
    }

    // true when the nextn hidden state must be narrowed to the output rows after it is captured
    bool crop_after_nextn(const ggml_tensor * inp_out_ids) const {
        return inp_out_ids != nullptr && cparams.embeddings_nextn && !cparams.embeddings_nextn_masked;
    }

    //
    // common
    //

    // row_dim: the dimension of cur that counts the tokens, -1 = the last one ([n_embd, rows] or [n_embd, streams, rows])
    ggml_tensor * build_cvec(
             ggml_tensor * cur,
                     int   il,
                     int   row_dim = -1) const;

    // apply the activation-side transform of a Hadamard-folded weight, if any
    ggml_tensor * build_hadamard_input(
              ggml_tensor * w,
              ggml_tensor * cur) const;

    // [UPSYNC] the scale an upstream-converted file carries for w ("<name>.scale" / ".input_scale", llama_model::w_scales,
    // registered by llama_model::create_tensor), for a matmul whose caller passes none. Default: F8_E4M3 weights only
    // (upstream FP8 files; this build's other scaled types keep their explicit *_s paths). LLAMA_AUTO_WEIGHT_SCALES=1
    // extends it to every type, =0 turns it off. nullptr when there is none or auto scales are off for w.
    ggml_tensor * auto_weight_scale(const ggml_tensor * w, bool input) const;
    // > 0 while build_ffn calls build_lora_mm for a weight whose scale it applies itself
    mutable int auto_scale_hold = 0;

    // do mat_mul, while optionally apply lora and per-tensor scale
    ggml_tensor * build_lora_mm(
              ggml_tensor * w,
              ggml_tensor * cur,
              ggml_tensor * w_s = nullptr,
                     bool   allow_nano_q8mv_head = false) const;

    // HOTWORD-ROWS: with LLAMA_HEAD_HOTWORD loaded, overwrite the hot tokens' logits [n_vocab, n_tokens] with the Q8_0
    // hot rows times embd (the head input before any folded transform); otherwise returns logits unchanged
    ggml_tensor * build_head_hotword(
              ggml_tensor * logits,
              ggml_tensor * embd) const;

    // do mat_mul_id, while optionally apply lora and per-expert scale
    // if slots is set, the experts are selected by slots instead of ids, from the MoE cache if cached (see build_moe_cache_slots)
    ggml_tensor * build_lora_mm_id(
              ggml_tensor * w,   // ggml_tensor * as
              ggml_tensor * cur, // ggml_tensor * b
              ggml_tensor * ids,
              ggml_tensor * w_s    = nullptr,
              ggml_tensor * slots  = nullptr,
                     bool   cached = true) const;

    // rescale `cur` (the src1 of a matmul) by a power of two, computed from its maximum absolute
    // keep both individual values and Q8 activation block sums within F16 range
    llm_graph_amax_src1 build_amax_src1_f16(
              ggml_tensor * cur) const;

    ggml_tensor * build_norm(
             ggml_tensor * cur,
             ggml_tensor * mw,
             ggml_tensor * mb,
           llm_norm_type   type,
                     int   il) const;


    // compute Q, K, V projections with optional bias and reshape
    // supports both fused wqkv and separate wq/wk/wv paths
    llm_graph_qkv build_qkv(
        const llama_layer & layer,
              ggml_tensor * cur,
                  int64_t   n_embd_head,
                  int64_t   n_head,
                  int64_t   n_head_kv,
                      int   il) const;

    // Set reshape to false to return contiguous projections before clamp/reshape.
    llm_graph_qkv build_qkv(
        const llama_layer & layer,
              ggml_tensor * cur,
                  int64_t   n_embd_head_q,
                  int64_t   n_head_q,
                  int64_t   n_embd_head_k,
                  int64_t   n_head_k,
                  int64_t   n_embd_head_v,
                  int64_t   n_head_v,
                      int   il,
                     bool   reshape = true) const;

    ggml_tensor * build_ffn(
             ggml_tensor * cur,
             ggml_tensor * up,
             ggml_tensor * up_b,
             ggml_tensor * up_s,
             ggml_tensor * gate,
             ggml_tensor * gate_b,
             ggml_tensor * gate_s,
             ggml_tensor * down,
             ggml_tensor * down_b,
             ggml_tensor * down_s,
             ggml_tensor * act_scales,
         llm_ffn_op_type   type_op,
       llm_ffn_gate_type   type_gate,
                     int   il) const;

    // the router weighting and the route sum of build_moe_ffn (weights null: already applied)
    ggml_tensor * build_moe_reduce(ggml_tensor * experts, ggml_tensor * weights, int64_t n_expert_used, int il) const;

    // build MoE FFN without bias tensors
    ggml_tensor * build_moe_ffn(
             ggml_tensor * cur,
             ggml_tensor * gate_inp,
             ggml_tensor * up_exps,
             ggml_tensor * gate_exps,
             ggml_tensor * down_exps,
             ggml_tensor * exp_probs_b,
                 int64_t   n_expert,
                 int64_t   n_expert_used,
         llm_ffn_op_type   type_op,
                    bool   norm_w,
                   float   w_scale,
            llama_expert_gating_func_type gating_op,
                     int   il,
             ggml_tensor * probs_in = nullptr,
             ggml_tensor * gate_up_exps = nullptr,
             ggml_tensor * up_exps_s = nullptr,
             ggml_tensor * gate_exps_s = nullptr,
             ggml_tensor * down_exps_s = nullptr,
             ggml_tensor * selected_experts_in = nullptr,
             ggml_tensor * post_exp_norm = nullptr,
                   float   post_exp_norm_eps = 1e-5f) const;

    ggml_tensor * build_moe_ffn(
             ggml_tensor * cur,
             ggml_tensor * gate_inp,
             ggml_tensor * gate_inp_b,
             ggml_tensor * up_exps,
             ggml_tensor * up_exps_b,
             ggml_tensor * gate_exps,
             ggml_tensor * gate_exps_b,
             ggml_tensor * down_exps,
             ggml_tensor * down_exps_b,
             ggml_tensor * exp_probs_b,
                 int64_t   n_expert,
                 int64_t   n_expert_used,
         llm_ffn_op_type   type_op,
                    bool   norm_w,
                   float   w_scale,
            llama_expert_gating_func_type gating_op,
                     int   il,
             ggml_tensor * probs_in = nullptr,
             ggml_tensor * gate_up_exps = nullptr,
             ggml_tensor * gate_up_exps_b = nullptr,
             ggml_tensor * up_exps_s = nullptr,
             ggml_tensor * gate_exps_s = nullptr,
             ggml_tensor * down_exps_s = nullptr,
             ggml_tensor * selected_experts_in = nullptr,
             ggml_tensor * post_exp_norm = nullptr,
                   float   post_exp_norm_eps = 1e-5f) const;

    // the slots of the selected experts in the MoE cache, nullptr if the experts of the layer are not read from the cache
    // with cpu_part, also the misses computed from the host experts, if the cache leaves any to the CPU
    // fork (INKSTREAM): slots of the streamed experts of visit il (an identity lookup that hooks the copy), or nullptr
    ggml_tensor * build_moe_stream_slots(ggml_tensor * selected_experts, int il) const;
    // [PEERX] pin the expert chain that ends in out onto the peer card (stops at the given inputs and at leaves)
    void build_moe_peer_pin(ggml_tensor * out, const std::vector<const ggml_tensor *> & stops, int il) const;

    llm_graph_moe_cache_slots build_moe_cache_slots(
             ggml_tensor * selected_experts,
             ggml_tensor * up_exps,
             ggml_tensor * gate_exps,
             ggml_tensor * down_exps,
             ggml_tensor * gate_up_exps,
                    bool   cpu_part,
                     int   il,
             ggml_tensor * weights = nullptr,
                    bool   allow_ssd_skip = false,
                    bool   early_only = false,
             ggml_tensor * x_latent = nullptr) const;

    //
    // inputs
    //

    // tok_scale: applied to token rows only
    ggml_tensor * build_inp_embd(ggml_tensor * tok_embd, float tok_scale = 1.0f) const;
    // the rows of a table in host memory for the tokens of a prompt batch, sent as stored and expanded on the card; nullptr: use ggml_get_rows
    ggml_tensor * build_host_rows(const ggml_tensor * table) const;
    ggml_tensor * build_hadamard_inverse(ggml_tensor * table, ggml_tensor * cur) const;

    // the state input of an MTP graph: rows of the h_nextn device buffer of ctx_state_src (see llama_set_ctx_state_src()),
    // or uploaded from ubatch.embd_state
    ggml_tensor * build_inp_embd_state(llm_graph_input_embd_h * inp, int64_t n_embd_state) const;

    ggml_tensor * build_inp_pos() const;

    // applies the RoPE of layer il, cur is returned as is if the layer has none
    ggml_tensor * build_rope(ggml_tensor * cur, ggml_tensor * pos, int il) const;

    // same, for the lightning indexer
    ggml_tensor * build_rope_indexer(ggml_tensor * cur, ggml_tensor * pos, int il) const;
    ggml_tensor * build_inp_attn_scale() const;
    ggml_tensor * build_inp_out_ids() const;
    // the output rows for the layers behind the last one that writes into the cache; nullptr: those layers take every row
    llm_graph_input_out_rows * build_inp_out_rows(const llm_graph_input_attn_kv_iswa * inp_attn) const;
    // LLAMA_VERIFY_RAGGED: conv maps of the current ragged ubatch (nullptr for any other ubatch)
    llm_graph_input_ragged * build_inp_ragged(uint32_t n_past) const;
    ggml_tensor * build_inp_mean() const;
    ggml_tensor * build_inp_cls() const;

    ggml_tensor * build_inp_cross_embd() const;
    ggml_tensor * build_inp_pos_bucket_enc() const;
    ggml_tensor * build_inp_pos_bucket_dec() const;
    ggml_tensor * build_pos_bias(ggml_tensor * pos_bucket, ggml_tensor * attn_rel_b) const;

    //
    // attention
    //

    ggml_tensor * build_attn_mha(
            ggml_tensor * q,       // [n_embd_head_q, n_head_q, n_tokens]
            ggml_tensor * k,       // [n_embd_head_k, n_head_k, n_tokens]
            ggml_tensor * v,       // [n_embd_head_v, n_head_v, n_tokens] (v_trans = false)
            ggml_tensor * kq_b,
            ggml_tensor * kq_mask,
            ggml_tensor * kv_rows, // [n_kv, n_stream], k and v are shared by the streams
            ggml_tensor * sinks,   // [n_head_q]
            ggml_tensor * v_mla,   // [n_embd_head_v_mla, n_embd_head_v, n_head_v]
                int64_t   n_kv_max,
                  float   kq_scale,
                    int   il) const;

    // LSA probe (llama-lsa.h): replacement KQ mask that keeps sinks + window + the best-scoring cells per query
    // row, or nullptr when the layer stays dense. *n_kv_max gets the kept count when LLAMA_LSA_FA_SPARSE=1.
    // LLAMA_LSA_FAST=1: *k and *v are replaced by the gathered kept cells and the returned mask covers only them.
    ggml_tensor * build_attn_lsa_mask(
            const llm_graph_input_attn_kv * inp,
            ggml_tensor * q,       // [n_embd_head, n_head, n_tokens] post-RoPE
            ggml_tensor ** k,      // KV cache view [n_embd_head, n_head_kv, n_kv, n_stream]
            ggml_tensor ** v,      // same layout as k (fast path only)
            ggml_tensor * kq_mask, // [n_kv, n_tokens, 1, n_stream]
                    int   il,
                int64_t * n_kv_max,
            ggml_tensor * idx = nullptr,        // F16 [d_idx, n_kv] cached index keys, or nullptr = recompute
                  float   kq_scale_lsa = 1.0f,  // mode=mass: softmax scale
            std::vector<ggml_tensor *> * masks_h = nullptr) const; // per-head picks (LLAMA_LSA_PER_HEAD=1) land here

    // LSA index cache (LLAMA_LSA_IDX_CACHE=1): stores the new tokens' index keys (or rebuilds the layer from the K
    // cache after an invalidation) and returns the F16 [d_idx, n_kv] view the scoring reads, or nullptr
    ggml_tensor * build_attn_lsa_idx(
            llm_graph_input_attn_kv * inp,
            ggml_tensor * k_cur,   // [n_embd_head, n_head_kv, n_tokens] as stored
            ggml_tensor * k,       // KV cache view after the store
                    int   il) const;

    // LLAMA_LSA_BLOCK_SUM: refresh the block summaries after the index store w (full = every whole block below n_kv,
    // else only the blocks of this ubatch's rows) and publish them for this layer's mask
    void build_attn_lsa_sum(
            llm_graph_input_attn_kv * inp,
            const llama_lsa_idx_slot & slot,
            ggml_tensor * w,       // index cache after this graph's store
                int64_t   n_kv,
                   bool   full,
                    int   il) const;

    // LLAMA_LSA_BLOCK_SUM mask: blocks ranked by the summary upper bound max.q+ + min.q-, top keep/block blocks
    // kept whole, plus sinks + window per cell; nullptr = fall back to the per-cell path
    ggml_tensor * build_attn_lsa_mask_blk(
            const llm_graph_input_attn_kv * inp,
            ggml_tensor * qi,      // F32 [d_idx, T] index queries
            ggml_tensor * kq_mask,
                int64_t   n_kv,
                int64_t   keep_lr,
                    int   il,
            ggml_tensor * smax = nullptr,  // summaries to rank (default: inp->lsa_smax_cur / lsa_smin_cur)
            ggml_tensor * smin = nullptr,
                   bool   keep_f32 = false) const; // return the F32 mask (caller casts)

    // block scores -> mask: top keep_lr/B blocks per row (blocks inside the window or the sinks excluded), whole blocks
    // kept, the causal/sink/window part from the shared per-graph base (decode/verify widths); hands COMP=2 its dropped
    // counts (inp->lsa_comp_nd). Used by the block-sum pick and by the record pick's LLAMA_LSA_REC_BLK=1.
    ggml_tensor * build_attn_lsa_mask_sb(
            const llm_graph_input_attn_kv * inp,
            ggml_tensor * Sb,      // F32 [nbs, T] block scores, nbs = ceil(n_kv/B) or fewer; nullptr: S_cells
            ggml_tensor * kq_mask,
                int64_t   n_kv,
                int64_t   keep_lr,
                    int   il,
                   bool   keep_f32 = false,
            ggml_tensor * S_cells  = nullptr, // F32 [n_kv, T] cell scores (LLAMA_LSA_FUSED_SEL: block logsumexp in the op)
                  float   tau      = 1.0f) const;

    // per-graph base mask of the block/unit picks (inp->lsa_blk_base at decode/verify widths)
    ggml_tensor * build_attn_lsa_blk_base(
            const llm_graph_input_attn_kv * inp, ggml_tensor * kq_mask, int64_t n_kv, int64_t T, int il) const;

    // LLAMA_LSA_REFINE + FUSED_SEL: mask (+ COMP=2 dropped counts) from a 0/1 selection of U-cell units
    // (shared_pick: every row of selu holds the same pick, so LLAMA_LSA_BLKLIST may hand it to the SJ-KVaRN node)
    ggml_tensor * build_attn_lsa_mask_units(
            const llm_graph_input_attn_kv * inp, ggml_tensor * selu, int64_t U, ggml_tensor * kq_mask, int64_t n_kv,
            int il, bool shared_pick = false) const;

    // LLAMA_LSA_BLKLIST helpers: node/shape conditions for a block list of B-cell blocks; per-graph sentinel mask M3
    bool lsa_blist_ok(int64_t T, int64_t B, const ggml_tensor * kq_mask) const;
    ggml_tensor * build_attn_lsa_blk_m3(
            const llm_graph_input_attn_kv * inp, ggml_tensor * A, ggml_tensor * kq_mask, int64_t n_kv, int64_t T, int il) const;

    // SJ-KVaRN variant of build_attn_lsa_idx (k_cur before the SJ-KVaRN rotation; rows = positions)
    ggml_tensor * build_attn_lsa_idx_sj(
            llm_graph_input_attn_kv * inp,
            ggml_tensor * k_cur,
            ggml_tensor * k,
                    int   il) const;

    // Generalized look-ahead predictive KV fetch-ahead schedule (shared across all architectures with global LSA layers).
    struct llm_lsa_j3_plan {
        struct item {
            int target_il = -1;
            int pct       = 150;
            int flags     = 0;
            int src       = 0;
            int xl_il     = -1; // LLAMA_LSA_J3_XLAYER: stage the strips this layer picked
        };
        llm_graph_input_attn_kv *      inp          = nullptr;
        bool                           auto_kv_tier = false;
        std::vector<std::vector<item>> by_source;
        bool active() const { return inp != nullptr; }
    };

    // Build a capability-driven look-ahead prefetch schedule for `inp` over `layer_order` (nullptr = 0..n_layer-1).
    // Auto-engages in Dynamic Tiered KV Stage 3 (unless LLAMA_LSA_J3=0 or LLAMA_DEFAULTS=legacy), or when explicit
    // LLAMA_LSA_J3=1 is set. Returns an inactive plan in Stage 1/2 (zero graph nodes, zero overhead).
    llm_lsa_j3_plan build_attn_lsa_j3_plan(
            llm_graph_input_attn_kv * inp,
            const std::vector<int> *  layer_order = nullptr) const;

    // Emit any scheduled prefetch ops triggered before source layer `il` runs.
    template <typename FnStaleQ>
    void build_attn_lsa_j3_step(
            const llm_lsa_j3_plan & plan,
            int                     il,
            ggml_tensor *           resid,
            FnStaleQ &&             make_stale_q) const {
        if (!plan.active() || il < 0 || (size_t) il >= plan.by_source.size()) {
            return;
        }
        if (!plan.by_source[il].empty()) {
            // The previous global layer may share the target's stage buffer: its attention must come first in the graph.
            ggml_build_forward_expand(gf, resid);
        }
        for (const auto & it : plan.by_source[il]) {
            ggml_tensor * sq = it.pct > 0 ? make_stale_q(resid, it.target_il) : nullptr;
            build_attn_lsa_j3(plan.inp, sq, it.target_il, it.pct, it.flags, it.src, nullptr, 0, it.xl_il);
        }
    }

    // LLAMA_LSA_J3: side-stream slot prefetch for LSA layer il, built at an earlier (source) layer so it runs there in
    // graph order. sq: [d_head, n_head, T] query of layer il computed from the source layer's residual (or nullptr: the
    // previous-pick source only); pct: pick budget in percent; flags: GGML_LSA_PREFETCH_PREV/_PROTECT_PREV; src: scratch.
    void build_attn_lsa_j3(
            llm_graph_input_attn_kv * inp,
            ggml_tensor * sq,
                    int   il,
                    int   pct,
                    int   flags,
                    int   src,
            llm_graph_input_attn_kv * shadow = nullptr, // LLAMA_LSA_J3_LEAD + LLAMA_LSA_MULTI: stream s input set of inp
                int64_t   s = 0,
                    int   xl_il = -1) const; // LLAMA_LSA_J3_XLAYER: predict from the pick of this layer, sq is nullptr
    // the [n_kv/F, T] 0/1 unit prediction (or continuous strip scores when out_target_ku != nullptr && *out_target_ku > 0)
    ggml_tensor * build_attn_lsa_j3_units(
            llm_graph_input_attn_kv * inp,
            ggml_tensor * sq,
                    int   il,
                    int   pct,
            int32_t     * out_target_ku = nullptr) const;

    // LSA fast path (LLAMA_LSA_FAST=1): S = [n_kv, T] index scores; gathers the kept cells into *k / *v and returns
    // their mask, or nullptr when the layer stays dense
    ggml_tensor * build_attn_lsa_fast(
            const llm_graph_input_attn_kv * inp,
            ggml_tensor * S,
            ggml_tensor ** k,
            ggml_tensor ** v,
            ggml_tensor * kq_mask,
                int64_t   keep_lr,
                    int   il) const;

    // LSA centroid compensation (LLAMA_LSA_COMP=1): o_kept = the masked FA output [Dv*H, T]; adds the dropped blocks'
    // stand-in keys/values to the softmax and returns the corrected output, or nullptr if the shapes are not supported
    // LLAMA_LSA_COMP=2: the same correction from the masked FA output's log-sum-exp and the cached block means (no dense
    // scores); nullptr if the shapes/cache are not supported
    // Refresh (every ubatch, any width): plain caches recompute this ubatch's blocks from the K/V cache (all whole
    // blocks when the cache is invalid); SJ-KVaRN (k_new/v_new = this ubatch's un-rotated K/V) writes them to the
    // staging ring and recomputes this ubatch's blocks from it, valid only once built from position 0. Returns false
    // when unsupported or not valid for use; *kmv/*vmv = [D*H_kv, *nbs] views ordered after the refresh.
    // rot: k_new/v_new are in the rotated SJ-KVaRN basis (LLAMA_LSA_VK), so are the means (separate cache tag).
    bool build_attn_lsa_mean_refresh(
            llm_graph_input_attn_kv * inp,
            ggml_tensor * k,
            ggml_tensor * v,
            ggml_tensor * k_new,
            ggml_tensor * v_new,
                int64_t   n_kv,
            ggml_tensor ** kmv,
            ggml_tensor ** vmv,
                int64_t * nbs,
                    int   il,
                   bool   rot = false) const;

    ggml_tensor * build_attn_lsa_comp_fast(
            const llm_graph_input_attn_kv * inp,
            ggml_tensor * o_kept,
            ggml_tensor * lse,
            ggml_tensor * q,
            ggml_tensor * kmv,
            ggml_tensor * vmv,
                int64_t   nbs,
                int64_t   H_kv,
            ggml_tensor * lsa_mask,
            ggml_tensor * kq_mask,
                  float   kq_scale,
                    int   il) const;

    ggml_tensor * build_attn_lsa_comp(
            ggml_tensor * o_kept,
            ggml_tensor * q,
            ggml_tensor * k,
            ggml_tensor * v,
            ggml_tensor * lsa_mask,
            ggml_tensor * kq_mask,
                  float   kq_scale,
                    int   il) const;

    // TurboQuant/TQ K caches hold WHT-rotated K (the set_rows quantizer rotates on store): pad Q per head
    // to the cached K head size and rotate it to match. No-op for other K types and for SJ-KVaRN caches
    // (their tq6_0 staging K is stored in the SJ-KVaRN Hadamard basis without the turbo WHT). Any graph that calls
    // build_attn_mha on llama_kv_cache views must apply this and build_attn_turbo_v_out as build_attn does.
    ggml_tensor * build_attn_turbo_q(
            ggml_tensor * q,       // [n_embd_head_q, n_head_q, n_tokens]
      const ggml_tensor * k,       // K cache view (its type selects the rotation)
      const llama_kv_cache_context * mctx_cur) const;

    // TurboQuant: build_attn_mha undoes the V rotation on its output; when the cached V head was padded
    // to 128, cut the output back to n_embd_head_v(il). No-op for other V types.
    ggml_tensor * build_attn_turbo_v_out(
            ggml_tensor * cur,     // [n_embd_head_v_cache * n_head_q, n_tokens] build_attn_mha output
      const ggml_tensor * v,       // V cache view
                    int   il) const;

    llm_graph_input_attn_no_cache * build_attn_inp_no_cache() const;

    ggml_tensor * build_attn(
            llm_graph_input_attn_no_cache * inp,
            ggml_tensor * wo,
            ggml_tensor * wo_b,
            ggml_tensor * wo_s,
            ggml_tensor * q_cur, // [n_embd_head_q, n_head_q, n_tokens]
            ggml_tensor * k_cur, // [n_embd_head_k, n_head_k, n_tokens]
            ggml_tensor * v_cur, // [n_embd_head_v, n_head_v, n_tokens]
            ggml_tensor * kq_b,
            ggml_tensor * sinks, // [n_head_q]
            ggml_tensor * v_mla, // [n_embd_head_v_mla, n_embd_head_v, n_head_v]
                  float   kq_scale,
                    int   il) const;

    llm_graph_input_attn_kv * build_attn_inp_kv() const;

    // HYDRA (llama-hydra.cpp): rows of the ubatch owned by card 0 (-1 = hydra off), and the data-parallel block builder:
    // x [n_embd, n_tokens] mirrored in, layers [il0, il1) run once per card over that card's rows (layer_fn builds one layer
    // from the weights and attention inputs it is handed), mirrored rows out
    int32_t hydra_n0 = -1;
    // sequences of the pass being built (-1 = the whole ubatch) and whether it runs on card 1's weight copies
    mutable int64_t hydra_n_seqs = -1;
    mutable int64_t hydra_off    = 0;  // first ubatch row of the pass being built (row-indexed inputs the layer needs, e.g. the PLE rows)
    mutable bool    hydra_twin   = false;
    int64_t n_seqs_eff() const { return hydra_n_seqs >= 0 ? hydra_n_seqs : (int64_t) ubatch.n_seqs; }
    int64_t n_seqs_unq_eff() const { return hydra_n_seqs >= 0 ? hydra_n_seqs : (int64_t) ubatch.n_seqs_unq; } // a pass holds whole, un-coupled sequences
    const llama_layer & layer_of(int il) const; // llama-hydra.cpp: layers[il], or card 1's copy while a data-parallel pass 1 is built
    // inp_rs: the recurrent input of a hybrid model (nullptr for attention-only models); the layer function gets the pass's
    // views of both inputs
    typedef std::function<ggml_tensor *(ggml_tensor *, int, llm_graph_input_attn_kv *, llm_graph_input_rs *, ggml_tensor *)> hydra_layer_fn;
    ggml_tensor * build_hydra_block(ggml_tensor * x, int il0, int il1, llm_graph_input_attn_kv * inp, llm_graph_input_rs * inp_rs,
            ggml_tensor * inp_pos, const hydra_layer_fn & layer_fn, int row_dim = 1) const; // row_dim: the axis of x that holds the rows (1 = [d, n], 2 = [d, hc, n])
    // fork (Q4ARCH-G4): store-only KV inputs targeting a draft KV cache context
    llm_graph_input_attn_kv * build_attn_inp_kv_store(const llama_kv_cache_context * mctx_dft) const;

    ggml_tensor * build_attn(
            llm_graph_input_attn_kv * inp,
            ggml_tensor * wo,
            ggml_tensor * wo_b,
            ggml_tensor * wo_s,
            ggml_tensor * q_cur, // [n_embd_head_q, n_head_q, n_tokens]
            ggml_tensor * k_cur, // [n_embd_head_k, n_head_k, n_tokens]
            ggml_tensor * v_cur, // [n_embd_head_v, n_head_v, n_tokens]
            ggml_tensor * kq_b,
            ggml_tensor * sinks, // [n_head_q]
            ggml_tensor * v_mla, // [n_embd_head_v_mla, n_embd_head_v, n_head_v] // TODO: remove
                  float   kq_scale,
                    int   il) const;

    // [#91] the K/V store half of the build_attn above, for graphs whose attention output nothing reads
    // optional k_idxs/v_idxs override the full-batch index tensors (e.g. for a row slice in chained MTP)
    void build_attn_store(
            llm_graph_input_attn_kv * inp,
            ggml_tensor * k_cur, // [n_embd_head_k, n_head_k, n_tokens]
            ggml_tensor * v_cur, // [n_embd_head_v, n_head_v, n_tokens]
                    int   il,
            ggml_tensor * k_idxs = nullptr,
            ggml_tensor * v_idxs = nullptr) const;

    // [MTPKVC] the query + attention read half of build_attn above, paired with an earlier build_attn_store:
    // attends q_cur (a subset of rows) against the already-updated single-stream KV cache using kq_mask
    ggml_tensor * build_attn_read(
            llm_graph_input_attn_kv * inp,
            ggml_tensor * q_cur,   // [n_embd_head_q, n_head_q, n_q]
            ggml_tensor * kq_mask, // [n_kv_or_words, n_q, 1, 1]
                  float   kq_scale,
                    int   il) const;

    // SJ-KVaRN steps of build_attn above, for model graphs that store K/V and call build_attn_mha themselves
    // (qwen4exp QSA): rotate q/k/v into the cache basis before the stores (returns true when the FA node rotates
    // q and un-rotates its output itself), then, after the stores, hand the layer's sealed records and descriptor
    // to the next build_attn_mha. No-ops unless the cache is SJ-KVaRN.
    bool build_attn_sj_kvarn_rot(
            llm_graph_input_attn_kv * inp,
            ggml_tensor *& q_cur,
            ggml_tensor *& k_cur,
            ggml_tensor *& v_cur,
                    int   il) const;

    void build_attn_sj_kvarn_pend(
            llm_graph_input_attn_kv * inp,
                   bool   fused_rot,
                    int   il) const;

    llm_graph_input_attn_k  * build_attn_inp_k() const;

    ggml_tensor * build_attn(
            llm_graph_input_attn_k * inp,
            ggml_tensor * wo,
            ggml_tensor * wo_b,
            ggml_tensor * wo_s,
            ggml_tensor * q_cur, // [n_embd_head_q, n_head_q, n_tokens]
            ggml_tensor * k_cur, // [n_embd_head_k, n_head_k, n_tokens]
            ggml_tensor * v_cur, // [n_embd_head_v, n_head_v, n_tokens]
            ggml_tensor * kq_b,
            ggml_tensor * sinks, // [n_head_q]
            ggml_tensor * v_mla, // [n_embd_head_v_mla, n_embd_head_v, n_head_v]
                  float   kq_scale,
                    int   il) const;

    llm_graph_input_attn_k_dsa * build_attn_inp_k_dsa() const;

    llm_graph_input_attn_k_dsa_iswa * build_attn_inp_k_dsa_iswa() const;

    llm_graph_input_attn_kv_msa * build_attn_inp_kv_msa(bool msa_enabled) const;

    ggml_tensor * build_attn(
            llm_graph_input_attn_k_dsa * inp,
            ggml_tensor * wo,
            ggml_tensor * wo_b,
            ggml_tensor * wo_s,
            ggml_tensor * q_cur, // [n_embd_head_q, n_head_q, n_tokens]
            ggml_tensor * k_cur, // [n_embd_head_k, n_head_k, n_tokens]
            ggml_tensor * v_cur, // [n_embd_head_v, n_head_v, n_tokens]
            ggml_tensor * kq_b,
            ggml_tensor * sinks, // [n_head_q]
            ggml_tensor * v_mla, // [n_embd_head_v_mla, n_embd_head_v, n_head_v]
            ggml_tensor * top_k, // [n_indexer_top_k, n_tokens]
                  float   kq_scale,
                    int   il) const;

    // ggml_top_k_mask with top_k viewed in the row layout of kq_mask, see ggml.h
    ggml_tensor * build_fused_top_k_mask(
            ggml_tensor * kq_mask, // [n_kv, n_tokens/n_stream, 1, n_stream]
            ggml_tensor * top_k,   // [n_top, n_tokens]
                    int   il) const;

    // kq_mask with only the cells named by top_k left visible, for sparse attention
    ggml_tensor * build_top_k_mask(
            ggml_tensor * kq_mask, // [n_kv, n_tokens/n_stream, 1, n_stream]
            ggml_tensor * top_k,   // [n_top, n_tokens]
                    int   il) const;

    llm_graph_input_attn_kv_iswa * build_attn_inp_kv_iswa() const;

    llm_graph_input_dsv4 * build_inp_dsv4() const;

    // note: if k_cur or v_cur are not provided, they will not be stored in the memory
    ggml_tensor * build_attn(
            llm_graph_input_attn_kv_iswa * inp,
            ggml_tensor * wo,
            ggml_tensor * wo_b,
            ggml_tensor * wo_s,
            ggml_tensor * q_cur, // [n_embd_head_q, n_head_q, n_tokens]
            ggml_tensor * k_cur, // [n_embd_head_k, n_head_k, n_tokens] optional
            ggml_tensor * v_cur, // [n_embd_head_v, n_head_v, n_tokens] optional
            ggml_tensor * kq_b,
            ggml_tensor * sinks, // [n_head_q]
            ggml_tensor * v_mla, // [n_embd_head_v_mla, n_embd_head_v, n_head_v]
                  float   kq_scale,
                    int   il) const;

    llm_graph_input_attn_k_iswa * build_attn_inp_k_iswa() const;

    // note: if k_cur is not provided, it will not be stored in the memory
    // note: the K cache is used as V (MLA-style attention)
    ggml_tensor * build_attn(
            llm_graph_input_attn_k_iswa * inp,
            ggml_tensor * wo,
            ggml_tensor * wo_b,
            ggml_tensor * wo_s,
            ggml_tensor * q_cur, // [n_embd_head_q, n_head_q, n_tokens]
            ggml_tensor * k_cur, // [n_embd_head_k, n_head_k, n_tokens] optional
            ggml_tensor * v_cur, // [n_embd_head_v, n_head_v, n_tokens] optional
            ggml_tensor * kq_b,
            ggml_tensor * sinks, // [n_head_q]
            ggml_tensor * v_mla, // [n_embd_head_v_mla, n_embd_head_v, n_head_v]
                  float   kq_scale,
                    int   il) const;

    llm_graph_input_attn_cross * build_attn_inp_cross() const;

    ggml_tensor * build_attn(
            llm_graph_input_attn_cross * inp,

            ggml_tensor * wo,
            ggml_tensor * wo_b,
            ggml_tensor * wo_s,
            ggml_tensor * q_cur, // [n_embd_head_q, n_head_q, n_tokens]
            ggml_tensor * k_cur, // [n_embd_head_k, n_head_k, n_tokens]
            ggml_tensor * v_cur, // [n_embd_head_v, n_head_v, n_tokens]
            ggml_tensor * kq_b,
            ggml_tensor * sinks, // [n_head_q]
            ggml_tensor * v_mla, // [n_embd_head_v_mla, n_embd_head_v, n_head_v]
                  float   kq_scale,
                    int   il) const;

    //
    // recurrent
    //

    // TODO: move this implementation to llama_memory_recurrent.
    //       this is analogous to llama_kv_cache::cpy_k / cpy_v
    //       when moving, avoid passing `ggml_cgraph` - only pass `ggml_context`. would likely need to split the
    //         implementation in 2 separate methods. the goal is to avoid calling `ggml_build_forward_expand` in
    //         `llama_memory_recurrent`
    ggml_tensor * build_rs(
            ggml_tensor * s,
            ggml_tensor * state_copy,
            ggml_tensor * state_copy_main,
                int32_t   state_size,
                int32_t   n_seqs,
               uint32_t   n_rs,
               uint32_t   rs_head,
               uint32_t   rs_size,
                int32_t   rs_zero,
            const llm_graph_get_rows_fn & get_state_rows = nullptr) const;

    llm_graph_input_rs * build_rs_inp() const;

    ggml_tensor * build_rs(
            llm_graph_input_rs * inp,
            ggml_tensor * s,
                int32_t   state_size,
                int32_t   n_seqs,
            const llm_graph_get_rows_fn & get_state_rows = nullptr) const;

    // [CONVGATHER] the conv history of the layer whose state is s (a plane of the memory's r_all), from one gather of
    // every layer's rows per graph; nullptr when the graph cannot take it (then build_rs)
    // the input state of a gated delta net: build_rs, or a view of the cache rows when inp->rs_in_place
    ggml_tensor * build_rs_gdn(
            llm_graph_input_rs * inp,
            ggml_tensor * s,
                int32_t   state_size,
                int32_t   n_seqs) const;

    ggml_tensor * build_rs_all(
            llm_graph_input_rs * inp,
            ggml_tensor * s,
                int32_t   state_size,
                int32_t   n_seqs) const;

    // the conv history gather: build_rs, except that under --gdn-replay's static verify graph the rows
    // come from the pending rollback's group (inp->s_copy_conv)
    ggml_tensor * build_rs_conv(
            llm_graph_input_rs * inp,
            ggml_tensor * s,
                int32_t   state_size,
                int32_t   n_seqs) const;
    // store the conv history of the ubatch cells, the last n_cols columns of conv_x {n_cols + n_seq_tokens, channels, n_seqs},
    // at byte offset offs of each row of s, and with n_rs_seq > 0 once per rollback slot of this ubatch
    void build_conv_state_store(
            llm_graph_input_rs * inp,
            ggml_tensor * s,
            ggml_tensor * conv_x,
                int64_t   n_cols,
                 size_t   offs,
                   bool   slot_cpy = false) const; // slot_cpy: one CPY per rollback slot instead of the SET_ROWS

    // [CONVSPAN] gather n_cols columns per channel at per-sequence column offset inp->rs_col_off
    // from single-plane wide span state s {n_channels * span_w, mem_size}; returns {n_cols, n_channels, n_seqs}
    ggml_tensor * build_rs_conv_span(
            llm_graph_input_rs * inp,
            ggml_tensor * s,
                int64_t   n_channels,
                int64_t   n_cols,
                int32_t   n_seqs) const;

    // [CONVSPAN] store one contiguous span of (n_cols + Kw - 1) columns per channel of conv_x
    // {n_cols + n_seq_tokens, channels, n_seqs} into the single-plane wide span state s at channel_offset
    void build_conv_state_span_store(
            llm_graph_input_rs * inp,
            ggml_tensor * s,
            ggml_tensor * conv_x,
                int64_t   n_cols,
                int64_t   channel_offset) const;

    ggml_tensor * build_rwkv_token_shift_load(
        llm_graph_input_rs * inp,
        const llama_ubatch & ubatch,
                       int   il) const;

    ggml_tensor * build_rwkv_token_shift_store(
             ggml_tensor * token_shift,
      const llama_ubatch & ubatch,
                     int   il) const;
    //
    // hybrid
    //

    llm_graph_input_mem_hybrid * build_inp_mem_hybrid() const;
    llm_graph_input_mem_hybrid_k * build_inp_mem_hybrid_k() const;

    llm_graph_input_mem_hybrid_iswa * build_inp_mem_hybrid_iswa() const;

    // extent, extent_swa: the distance that the bias tables of the full and the SWA layers stop at
    llm_graph_input_mem_hybrid_iswa_rel * build_inp_mem_hybrid_iswa_rel(
            uint32_t extent,
            uint32_t extent_swa,
            uint32_t extent_swa_mid = 0,
            bool     want_loopcd_coda = false) const;

    // Inkling 2 attention: kq_b is gathered here from the per-query bias table [n_head_q, extent + 1, n_tokens]
    // (row extent = the zero pad row minus the sink, used for every cell at distance >= extent); the full-attention
    // visits take the INKLSA sparse path when it is on (llama-inklsa.h)
    ggml_tensor * build_attn_rel(
            llm_graph_input_mem_hybrid_iswa_rel * inp,
            ggml_tensor * q_cur, // [n_embd_head_q, n_head_q, n_tokens]
            ggml_tensor * k_cur, // [n_embd_head_k, n_head_k, n_tokens]
            ggml_tensor * v_cur, // [n_embd_head_v, n_head_v, n_tokens]
            ggml_tensor * table, // [n_head_q, extent + 1, n_tokens]
            ggml_tensor * sinks, // [n_head_q]
                  float   kq_scale,
                    int   il,
            ggml_tensor * gate = nullptr, // [n_embd_head_v*n_head_q, n_tokens]: returns out * sigmoid(gate)
            ggml_tensor ** sj_idx_out = nullptr,
                   bool *  sj_is_cuda_out = nullptr) const;

    // Read-only Inkling 2 attention for LoopCD Coda (blk.18..23): attends to strictly-past KV cache cells
    // merged with exact self-attention on (q_cur, k_cur, v_cur) with ZERO writes to any KV/SJ-KVaRN/INKLSA cache
    ggml_tensor * build_attn_rel_readonly(
            llm_graph_input_mem_hybrid_iswa_rel * inp,
            ggml_tensor * q_cur,
            ggml_tensor * k_cur,
            ggml_tensor * v_cur,
            ggml_tensor * table,
            ggml_tensor * sinks,
                  float   kq_scale,
                    int   il,
            ggml_tensor * gate,
            ggml_tensor * sj_idx_readonly,
                   bool   sj_is_cuda) const;

    // the body of build_attn_rel; sets gated when the gate was applied inside the attention (INKATTN)
    // INKKV: the dense / near per-head bias path in row chunks of tc rows per stream
    ggml_tensor * build_attn_rel_chunked(
            llm_graph_input_mem_hybrid_iswa_rel * inp,
            ggml_tensor * q_cur,
            ggml_tensor * k_cur,
            ggml_tensor * v_cur,
            ggml_tensor * table,
            ggml_tensor * sinks,
                  float   kq_scale,
                    int   il,
                  int64_t tc) const;

    ggml_tensor * build_attn_rel_base(
            llm_graph_input_mem_hybrid_iswa_rel * inp,
            ggml_tensor * q_cur,
            ggml_tensor * k_cur,
            ggml_tensor * v_cur,
            ggml_tensor * table,
            ggml_tensor * sinks,
                  float   kq_scale,
                    int   il,
            ggml_tensor * gate,
                   bool & gated,
            ggml_tensor ** sj_idx_out = nullptr,
                   bool *  sj_is_cuda_out = nullptr) const;

    // INKKV: full-attention visit over an SJ-KVaRN base cache. The 128-wide K/V heads are stored in pairs as 256-wide
    // heads and Q is packed into the matching half; kq_mask is the dense per-head mask [n_kv, n_tokens, n_head_q] F16
    ggml_tensor * build_attn_rel_sj(
            llm_graph_input_mem_hybrid_iswa_rel * inp,
            ggml_tensor * q_cur,
            ggml_tensor * k_cur,
            ggml_tensor * v_cur,
            ggml_tensor * kq_mask,
            ggml_tensor * sinks,
                  float   kq_scale,
                    int   il,
            ggml_tensor ** lse_out = nullptr) const; // INKKV v2: also the row log-sum-exp [n_head, T]

    // INKKV: the pair-packed SJ-KVaRN visit on any iSWA input (desc = the SJ region descriptor of this node), and the
    // K/V store alone (the Inkling DSpark drafter writes its context K/V without attending)
    ggml_tensor * build_attn_sj_pair(
            llm_graph_input_attn_kv_iswa * inp_attn,
            ggml_tensor * desc,
            const std::vector<uint32_t> * n_kv_streams,
            ggml_tensor * q_cur,
            ggml_tensor * k_cur,
            ggml_tensor * v_cur,
            ggml_tensor * kq_mask,
            ggml_tensor * sinks,
                  float   kq_scale,
                    int   il,
            ggml_tensor ** lse_out = nullptr) const;
    void build_sj_pair_store(
            llm_graph_input_attn_kv_iswa * inp_attn,
            ggml_tensor * k_cur,
            ggml_tensor * v_cur,
                    int   il) const;

    // INKREL (llama-inklsa.h): full-attention visit as far + near flash attention merged by log-sum-exp; k and v are
    // the cache views with this ubatch already stored, the sink logit is zero (folded into table)
    ggml_tensor * build_attn_inkrel(
            llm_graph_input_mem_hybrid_iswa_rel * inp,
            ggml_tensor * q_cur,
            ggml_tensor * k,
            ggml_tensor * v,
            ggml_tensor * table,
                  float   kq_scale,
                    int   il) const;

    // kq_b is added to the KQ mask, after the KQ scale
    ggml_tensor * build_attn(
            llm_graph_input_mem_hybrid_iswa_rel * inp,
            ggml_tensor * wo,
            ggml_tensor * wo_b,
            ggml_tensor * wo_s,
            ggml_tensor * q_cur, // [n_embd_head_q, n_head_q, n_tokens]
            ggml_tensor * k_cur, // [n_embd_head_k, n_head_k, n_tokens]
            ggml_tensor * v_cur, // [n_embd_head_v, n_head_v, n_tokens]
            ggml_tensor * kq_b,  // [n_kv, n_tokens/n_stream, n_head_q, n_stream]
            ggml_tensor * sinks, // [n_head_q]
                  float   kq_scale,
                    int   il) const;

    //
    // pooling
    //

    void build_pooling(
            ggml_tensor * cls,
            ggml_tensor * cls_b,
            ggml_tensor * cls_out,
            ggml_tensor * cls_out_b,
            ggml_tensor * cls_norm) const;

    //
    // logits
    //

    void build_logits() const;

    // self-draft: one id per draft row, picked on the card
    void build_solo_draft() const;

    // self-draft: add the LoRA delta of w to the draft rows of out = w*cur, the verify rows are not touched
    ggml_tensor * build_solo_lora(ggml_tensor * w, ggml_tensor * cur, ggml_tensor * out) const;

    //
    // sampling (backend sampling)
    //

    void build_sampling() const;

    // draft-only vocabulary shortlist: logits over the shortlisted rows of head_w only, [n_sel, n_outputs].
    // Returns nullptr when the shortlist does not apply to this graph (caller uses the full head).
    ggml_tensor * build_draft_vocab_logits(
            ggml_tensor * head_w,
            ggml_tensor * head_s,
            ggml_tensor * cur) const;

    // [#69/BL7c] the shortlist for one MTP chain step, [n_sel, 1] over the rows of draft_vocab_ids. The chain
    // emits token ids itself, so no backend sampler has to consume the compact row. nullptr: use the full head.
    ggml_tensor * build_draft_vocab_logits_chain(
            ggml_tensor * head_w,
            ggml_tensor * head_s,
            ggml_tensor * cur) const;
    // write enabled layer inputs into layer_inp_dev at their batch rows
    void build_layer_inp_dev() const;

    // write the unmasked h_nextn rows into h_nextn_dev at their batch rows
    void build_h_nextn_dev() const;

    //
    // dense (out)
    //

    void build_dense_out(
            ggml_tensor * dense_2,
            ggml_tensor * dense_2_b,
            ggml_tensor * dense_3) const;
};

// TODO: better name
int32_t llama_relative_position_bucket(llama_pos x, llama_pos y, uint64_t n_buckets, bool bidirectional);
