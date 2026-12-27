#pragma once

#include "llama-graph.h"
#include "llama.h"

#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <vector>

struct llama_ubatch;

class llama_batch_allocr;

class llama_io_write_i;
class llama_io_read_i;

class llama_kv_cache;

// GGML_TS_DRAFT_ONE_CARD=<dev index|off|-1>: set to an index = force single-card drafter; unset = auto for
// qwen4exp built-in MTP & DFlash2/DSpark; "off" or "-1" = force split MTP.
static inline bool llama_ts_draft_one_card_env() {
    const char * e = std::getenv("GGML_TS_DRAFT_ONE_CARD");
    return e != nullptr && e[0] != '\0' && std::strcmp(e, "off") != 0 && std::strcmp(e, "-1") != 0;
}

// A sub-cache eligible for the shared CUDA phase-arena streaming runtime
// (block KV streaming - see llama-context.cpp's kv_stream_switch_phase and
// llama-kv-cache.cpp's kv_stream_runtime). Most memory types have none; a
// wrapper holding more than one llama_kv_cache (iSWA, DSA, MSA, DSV4)
// returns whichever of its sub-cache(s) actually got a streaming runtime
// attached - see llama_memory_i::get_kv_stream_targets().
struct llama_kv_stream_target {
    llama_kv_cache * cache = nullptr;
};

// The per-ubatch live state of one streaming target, used to drive the
// phase-switch/adapt feedback loop each step - see
// llama_memory_context_i::get_kv_stream_active_targets().
struct llama_kv_stream_active_target {
    llama_kv_cache * cache = nullptr;
    uint32_t         n_kv  = 0;
};

// SJ-KVaRN region-aware attention cache configuration (see llama_kv_cache)
struct llama_sj_kvarn_config {
    uint32_t bits_k   = 0;    // 0 = off
    uint32_t bits_v   = 0;
    ggml_type sink_type = GGML_TYPE_COUNT; // inherit staging, or a separate F16 sink
    uint32_t sink     = 128;  // staging positions [0, sink)
    uint32_t group    = 128;  // tokens per sealed record
    uint32_t tail     = 1024; // minimum positions kept unsealed behind the newest token
    uint32_t n_ubatch = 512;  // sizes the ring headroom for stores and rollback
    ggml_type body_type = GGML_TYPE_F32;
    uint32_t tail_max = 0;   // 0 = fixed tail; otherwise delay compression until this limit
    // tiered body: the first and last `edge_layers` attention layers of the cache use the edge bits/codec (tier 1), the rest tier 0
    uint32_t edge_layers = 0;
    uint32_t edge_bits_k = 4;
    uint32_t edge_bits_v = 4;
    ggml_type edge_body_type = GGML_TYPE_F32;
    uint32_t flush_chunk = 0; // tail_max > 0: groups sealed per decode-sized ubatch while draining; 0 = all at once
    uint32_t resident_cells = 0; // fork: QSA resident KV cells; 0 = keep the full body on device
    // multi-sequence (--kv-unified): one record pool shared by all sequences (each sequence still gets its own
    // sink/ring stream), so one sequence can use nearly the whole budget; false: a full-length pool per sequence
    bool shared_pool = false;
    std::string transform;    // EXPERIMENTAL WUSH-KV transform file (empty = Hadamard)
    // MTP draft cache: the driver skips the image tokens, so its rows can jump ahead of the last cell (find_slot, state)
    bool draft = false;
    // (draft stays right after transform: the context fills this struct positionally; ring_ubatch is set by name)
    uint32_t ring_ubatch = 0; // fork (UBLOAN): 0 = n_ubatch; else the ring/window rows at boot (llama-kv-ubloan.cpp)
    bool     elastic_mu_owner = false; // fork (ELASTICMEM): target LLAMA_CONTEXT_TYPE_DEFAULT with n_parallel > 1
    bool     resident_cells_explicit = false; // fork: --kv-gpu-tokens was set explicitly (0 = GPU-only contract)
    int32_t  kv_tier_mode = -1; // fork: --kv-tier (-1 = read LLAMA_KV_TIER env, 0 = auto, 1 = on, 2 = off)
    // fork: bytes that the memory which owns this cache still puts on each card (recurrent state, indexer pools, window cache).
    // --kv-tier auto counts them; LLAMA_KV_TIER_BESIDE=0 = only the cache itself, as before
    std::map<ggml_backend_dev_t, size_t> beside;

    bool enabled() const { return bits_k > 0 && bits_v > 0; }
};

// fork (UBLOAN, llama-kv-ubloan.cpp): the base cache and the iswa window shrink to ring_ubatch rows together
bool llama_ubloan_kv_ok(const llama_sj_kvarn_config & c, uint32_t n_stream);


struct llama_memory_params {
    // kv cache
    ggml_type type_k;
    ggml_type type_v;
    uint64_t  kv_stream_stage_bytes;
    void *    kv_stream_phase_arena;
    uint64_t  kv_stream_maximum_pool_bytes;

    // recurrent (gated delta-net) state cache; conv state and replay ingredients stay F32
    ggml_type type_s;

    // use full-size SWA cache
    bool swa_full;

    llama_context_type ctx_type;

    llama_memory_t mem_other;

    llama_sj_kvarn_config sj_kvarn;

    // only simulate the memory allocations
    bool no_alloc;

    // optional single-device override for KV cache allocation (GGML_TS_DRAFT_ONE_CARD)
    ggml_backend_dev_t dev_override = nullptr;
};

// the tensor contexts and backend buffers of a memory instance
// with no_alloc, dummy buffers are attached instead of allocating the tensor data, so the memory use can still be measured
struct llama_memory_bufs {
    explicit llama_memory_bufs(bool no_alloc) : no_alloc(no_alloc) {}

    // allocate the tensors of ctx on buft, or attach a dummy buffer if no_alloc is set
    // returns the buffer, for logging
    ggml_backend_buffer_t emplace(ggml_context_ptr ctx, ggml_backend_buffer_type_t buft, const char * name);

    // the memory used by the tensors: the buffer sizes, or the simulated sizes if no_alloc is set
    std::map<ggml_backend_buffer_type_t, size_t> memory_breakdown() const;

    // allocate a single ctx buffer - for the memory instances that keep their own buffer layout
    static ggml_backend_buffer_ptr alloc_buf(ggml_context * ctx, ggml_backend_buffer_type_t buft, bool no_alloc, const char * name);

    bool empty() const { return bufs.empty(); }

    auto begin()       { return bufs.begin(); }
    auto end()         { return bufs.end();   }
    auto begin() const { return bufs.begin(); }
    auto end()   const { return bufs.end();   }

    std::vector<std::pair<ggml_context_ptr, ggml_backend_buffer_ptr>> bufs;

    const bool no_alloc;
};

enum llama_memory_status {
    LLAMA_MEMORY_STATUS_SUCCESS = 0,
    LLAMA_MEMORY_STATUS_NO_UPDATE,
    LLAMA_MEMORY_STATUS_FAILED_PREPARE,
    LLAMA_MEMORY_STATUS_FAILED_COMPUTE,
};

// helper function for combining the status of two memory contexts
// useful for implementing hybrid memory types (e.g. iSWA)
llama_memory_status llama_memory_status_combine(llama_memory_status s0, llama_memory_status s1);

// helper function for checking if a memory status indicates a failure
bool llama_memory_status_is_fail(llama_memory_status status);

// the interface for managing the memory context during batch processing
// this interface is implemented per memory type. see:
//   - llama_kv_cache_context
//   - llama_kv_cache_iswa_context
//   ...
//
// the only method that should mutate the memory and the memory context is llama_memory_i::apply()
struct llama_memory_context_i {
    virtual ~llama_memory_context_i() = default;

    // consume the current ubatch from the context and proceed to the next one
    // return false if we are done
    virtual bool next() = 0;

    // apply the memory state for the current ubatch to the memory object
    // return false on failure
    virtual bool apply() = 0;

    // fork: false when apply() of an update context ran no graph and did not reset the scheduler (stream copies only);
    // read after apply(). Only used under LLAMA_MEMCP_NORESERVE=1.
    virtual bool update_needs_reserve() const { return true; }

    // get the current ubatch
    virtual const llama_ubatch & get_ubatch() const = 0;

    // get the status of the memory context - used for error handling and checking if any updates would be applied
    virtual llama_memory_status get_status() const = 0;

    // TurboQuant: get rotation tensors for pre-rotate-queries optimization
    // Returns null for non-turbo memory types. Override in KV cache contexts.
    virtual ggml_tensor * get_turbo_rot_forward() const { return nullptr; }

    virtual ggml_tensor * get_turbo_rot_inverse() const { return nullptr; }

    // TurboQuant InnerQ: get per-channel scale_inv tensor for Q/V equalization
    // Returns nullptr when InnerQ is not active. Override in KV cache contexts.
    virtual ggml_tensor * get_turbo_innerq_scale_inv() const { return nullptr; }

    // Block KV streaming: this ubatch's live state for whichever of this
    // memory's sub-cache(s) have a streaming runtime attached. Empty for
    // every memory type that doesn't stream (the default), or hasn't been
    // wired up to yet. Drives the per-ubatch phase-switch/adapt call in
    // llama_context::process_ubatch - see llama-context.cpp.
    virtual bool has_kv_stream_targets() const { return false; }

    virtual std::vector<llama_kv_stream_active_target> get_kv_stream_active_targets() const { return {}; }

    // [B1] layer-major prefill (LLAMA_B1): the driver applies every ubatch up front, saving the memory view right
    // after each apply(), then runs each layer over all ubatches, seeking back to a ubatch's saved view before each
    // of its graphs. b1_supported() says whether this context can do that; b1_save() records the view of the
    // current ubatch (call right after apply()); b1_seek(i) makes ubatch i current with its saved view.
    virtual bool b1_supported() const { return false; }
    virtual void b1_save() {}
    virtual bool b1_seek(size_t i) { GGML_UNUSED(i); return false; }
    // the token count of every ubatch of this context, readable before any apply(); empty when unknown
    virtual std::vector<uint32_t> b1_ubatch_sizes() const { return {}; }

    // TREE1SEQ (N5): true when ubatch carries a live single-sequence tree mask
    virtual bool tree1seq_live(const llama_ubatch * ubatch) const { GGML_UNUSED(ubatch); return false; }

    // Per-KV-cache isolation key for LSA side-cache stores across multiple concurrent contexts
    virtual const void * get_lsa_ctx_key() const { return nullptr; }
};

using llama_memory_context_ptr = std::unique_ptr<llama_memory_context_i>;

// general concept of LLM memory
// the KV cache is a type of LLM memory, but there can be other types
struct llama_memory_i {
    // this callback is used to filter out layers that should not be included in the cache
    using layer_filter_cb = std::function<bool(int32_t il)>;

    // this callback is used to specify which layers should reuse memory from other layers
    // return negative value to indicate that the layer il should not reuse memory
    using layer_reuse_cb = std::function<int32_t(int32_t il)>;

    using layer_share_cb = std::function<int32_t(int32_t il)>;

    virtual ~llama_memory_i() = default;

    // split the input batch into a set of ubatches and verify that they can fit into the cache
    // return a context object containing the ubatches and memory state required to process them
    // check the llama_memory_context_i::get_status() for the result
    // embd_all: keep all the tokens of a sequence in one ubatch (all tokens are output, or the attention is non-causal)
    virtual llama_memory_context_ptr init_batch(
            llama_batch_allocr & balloc,
            uint32_t n_ubatch,
            bool embd_all) = 0;

    // simulate full cache, used for allocating worst-case compute buffers
    virtual llama_memory_context_ptr init_full() = 0;

    // fork: reserve a single-sequence graph while retaining full attended length.
    // Memory types without per-sequence streams keep their ordinary full view.
    virtual llama_memory_context_ptr init_full_single_seq() { return init_full(); }

    // prepare for any pending memory updates, such as shifts, copies, etc.
    // status == LLAMA_MEMORY_STATUS_NO_UPDATE if there is nothing to update
    virtual llama_memory_context_ptr init_update(llama_context * lctx, bool optimize) = 0;

    // getters
    virtual bool get_can_shift() const = 0;

    //
    // ops
    //

    // if data == true, the data buffers will also be cleared together with the metadata
    virtual void clear(bool data) = 0;

    virtual bool seq_rm(llama_seq_id seq_id, llama_pos p0, llama_pos p1)                              = 0;
    virtual void seq_cp(llama_seq_id seq_id_src, llama_seq_id seq_id_dst, llama_pos p0, llama_pos p1) = 0;
    virtual void seq_keep(llama_seq_id seq_id)                                                        = 0;
    virtual void seq_add(llama_seq_id seq_id, llama_pos p0, llama_pos p1, llama_pos shift)            = 0;
    virtual void seq_div(llama_seq_id seq_id, llama_pos p0, llama_pos p1, int d)                      = 0;

    virtual llama_pos seq_pos_min(llama_seq_id seq_id) const = 0;
    virtual llama_pos seq_pos_max(llama_seq_id seq_id) const = 0;

    virtual std::map<ggml_backend_buffer_type_t, size_t> memory_breakdown() const = 0;

    // Unmapped Stage 1 Dynamic Tiered KV growth bytes per device buffer type (full Stage 1 KV minus boot-mapped pages).
    virtual std::map<ggml_backend_buffer_type_t, size_t> kv_tier_unmapped_growth() const { return {}; }

    // Dynamic Tiered KV headroom requirements on `dev` for dynamic prompt ubatch sizing (`ub_fit_rows`).
    virtual bool kv_tier_ub_headroom(
            ggml_backend_dev_t /*dev*/,
            uint32_t /*pending_tokens*/,
            const uint32_t * /*seq_pending*/,
            size_t /*n_seq_pending*/,
            size_t * full_stage1_out,
            size_t * min_headroom_out,
            bool   * stage1_active_out) const {
        if (full_stage1_out)   { *full_stage1_out   = 0; }
        if (min_headroom_out)  { *min_headroom_out  = 0; }
        if (stage1_active_out) { *stage1_active_out = false; }
        return false;
    }

    //
    // state write/read
    //

    virtual void state_write(llama_io_write_i &    io,
                             llama_seq_id          seq_id = -1,
                             llama_state_seq_flags flags  = 0) const                                          = 0;
    virtual void state_read(llama_io_read_i & io, llama_seq_id seq_id = -1, llama_state_seq_flags flags = 0) = 0;

    // Block KV streaming: the sub-cache(s) of this memory object, if any,
    // that a CUDA phase-arena streaming runtime should be attached to.
    // Empty for every memory type that doesn't support streaming (the
    // default). A plain llama_kv_cache returns itself once it has a
    // runtime; a multi-cache wrapper (iSWA, DSA, MSA, DSV4) returns
    // whichever of its sub-cache(s) are the large, context-length-scaled
    // ones worth streaming - narrow/bounded indexer or compression-state
    // structures stay always-resident and are never returned here. See
    // llama-context.cpp's kv_stream_switch_phase and the bootstrap pre-scan.
    virtual bool has_kv_stream_targets() const { return false; }

    virtual std::vector<llama_kv_stream_target> get_kv_stream_targets() const { return {}; }

    // single-card drafter over a Meta-split target (GGML_TS_DRAFT_ONE_CARD): sync mirrored shared KV rows
    virtual bool sync_shared_mirrors(llama_context * ctx_other) { GGML_UNUSED(ctx_other); return false; }
    virtual size_t shared_mirror_bytes() const { return 0; }
    // true only when every shared KV layer this memory reads from a Meta-split target was mirrored (or aliased)
    // onto its own device; false (the safe default for other memory types) keeps the target's Meta backend
    virtual bool shared_meta_all_mirrored() const { return false; }
};

using llama_memory_ptr = std::unique_ptr<llama_memory_i>;
