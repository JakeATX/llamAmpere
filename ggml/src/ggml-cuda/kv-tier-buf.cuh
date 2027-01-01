#pragma once

// Dynamic Tiered KV Cache (v0.9 Phase 2): unified CUDA VMM 3-stage tiered buffer.
//
// Lifecycle:
//   Stage 1 (STAGE1_FULL_VRAM): Direct CUDA VMM VRAM (2 MiB pages), 0 bytes pinned host RAM,
//       0 bytes residency metadata, raw body->data pointer (low 2 bits == 0), unmodified CUDA graphs.
//   Stage 2 (STAGE2_CUTOVER): Lazily allocates chunked (64 MiB) pinned host master + compact GPU
//       metadata + shared on-card staging buffer, incrementally evacuates sealed records D2H on a
//       low-priority copy stream (bounded quanta), and returns freed tail 2 MiB VMM pages via
//       cuMemUnmap(). Keeps m.card == vmm_base so at most ONE graph-generation bump occurs.
//   Stage 3 (STAGE3_HYBRID): Steady-state hot top-X VRAM slot pool (CLOCK + imp16 attention-
//       importance scoring with K=4 lookahead, hard cell floor, protect = n_active_streams,
//       optional 2-hit admission filter) + generalized shared on-card staging buffer (no PCIe cliff).
//   Reset (clear()): Frees pinned host chunks and metadata, returns cleanly to Stage 1 (0 pinned RAM).

#include "common.cuh"
#include "qsa-resident-clock.cuh"
#include "kv-tier-policy.h"

#include <cstddef>
#include <cstdint>

enum ggml_kv_tier_stage : uint32_t {
    GGML_KV_TIER_STAGE1_FULL_VRAM = 0,
    GGML_KV_TIER_STAGE2_CUTOVER   = 1,
    GGML_KV_TIER_STAGE3_HYBRID    = 2,
};

struct ggml_kv_tier_spec {
    uint32_t unit_cells      = 128;  // 4 (QSA), 16 (LSA 4/4 strips / plain), 128 (LSA 3/3t, 3/2t)
    uint32_t record_cells    = 128;  // 128 (SJ-KVaRN group) or block size
    uint32_t heads_local     = 1;    // KV heads on THIS physical device
    size_t   record_stride   = 0;    // bytes per record across heads_local
    size_t   unit_head_bytes = 0;    // bytes per (unit, head) in hot VRAM slot
    size_t   meta_head_bytes = 0;    // per-record resident metadata bytes per head (1536 for scalar 4/4, 0 for low-bit/plain)
    uint8_t  ptr_tag         = 2;    // 2 (LSA strip/page/generic) or 3 (QSA 4-cell)
    bool     allow_stage     = true; // true for all codecs in unified design
};

// Device-side descriptor. `base` MUST remain at offset 0 so all existing tag-2 and tag-3
// attention kernels can cast `(body & ~3)` to `const ggml_cuda_qsa_clock_map *` directly.
struct ggml_cuda_tiered_map {
    ggml_cuda_qsa_clock_map base;
    uint32_t                stage;           // ggml_kv_tier_stage
    uint32_t                unit_head_bytes; // bytes per (unit, head) in card/stage
    uint32_t                meta_head_bytes; // bytes per (record, head) in meta (1536 or 0)
    uint32_t                sink_units;      // units [0, sink_units) are never evicted (clamped < slots)
    uint32_t                admit_2hit;      // 1 = 2-hit admission filter routes 1-off misses to stage
    uint32_t                imp_lookahead;   // K = 4 lookahead window for lowest-imp16 victim
    uint32_t              * imp16;           // [slots] atomic EMA-decayed attention importance (0..65535)
    uint16_t              * unit_imp;        // [total_units] latest ingested unit importance
    uint32_t              * seen_unit;       // [total_units] 2-hit admission filter last-seen epoch
    uint32_t              * evac_valid;      // [records] 1 once record has valid pinned-host backing
    uint32_t              * evac_dirty;      // [records] 1 if Stage 2 repacked VMM record was resealed after D2H
    uint32_t              * rec_gen;         // [records] R4-H1: incremented on every seal/write to invalidate stale DMA ahead
    int32_t               * ahead_mirror_dev;  // [stage_n + 1] mapped pinned host mirror of staged units (written in assign_clock)
    int32_t               * ahead_applied_dev; // [stage_n + 1] mapped pinned host list of DMA-ahead units
    uint32_t              * ahead_snap_gen;    // [stage_n] device snapshot of rec_gen[] taken on ctx.stream() before ahead fork
    uint32_t              * stage_hit;         // [stage_n] R5-H4: 1 if ahead stage slot was selected and stayed in stage this resolve
    int32_t               * ahead_ctl_dev;     // [4] mapped pinned host control: [0]=armed, [1]=reset_done, [2]=assign_done, [3]=pad
    uint32_t              * pf_slot_epoch;     // [slots] target own-epoch tag for units prefetched by GGML_OP_LSA_PREFETCH
    uint32_t              * overflow_epoch;    // [total_units] last own-resolve epoch in which the unit was read from host in place (counted once)
    uint64_t              * pf_stats;          // [KV_TIER_PF_STAT_WORDS] device counters, see kv-tier-buf.cu
    uint64_t              * pf_stats_host;     // mapped pinned host mirror updated at end of prefetch/own assign (0-sync readback)
    uint32_t                admit_win;         // 2-hit admission window in resolves, 0 = max(2, protect + 1)
    ggml_kv_tier_probation  prob;              // recently staged or evicted units kept in VRAM, prob.n = 0 = off
};

static_assert(offsetof(ggml_cuda_tiered_map, base) == 0,
              "ggml_cuda_tiered_map::base must be at offset 0 for tag-2/tag-3 FA kernel compatibility");

struct ggml_kv_tier_cutover_params {
    uint32_t target_hot_units = 0;     // S_target hot units per layer (clamped to [1, total_units])
    uint32_t stage_units      = 0;     // shared staging buffer capacity in units (0 = no stage)
    uint32_t sink_units       = 0;     // sink units protected from eviction (clamped < target_hot_units)
    uint32_t protect          = 1;     // multi-user protect window (n_active_streams)
    uint32_t n_sealed_records = 0;     // currently sealed records per layer needing D2H evacuation
    bool           admit_2hit       = false; // enable 2-hit admission filter
    uint32_t       imp_lookahead    = 4;     // K lookahead window for imp16 victim selection
    ggml_backend_t owning_be        = nullptr; // R5-M6: stream-scoped sync owner for initial VMM range reconciliation
    uint32_t       meta_records     = 0;       // records the per-record metadata must cover at once (the batch's need)
    uint32_t       probation_slots  = 0;       // probation ring slots per layer (0 = off)
    uint32_t       admit_win        = 0;       // 2-hit admission window in resolves (0 = max(2, protect + 1))
    bool           release_first    = false;   // emergency cutover: copy to host and unmap before the card allocations
};

struct ggml_kv_tier_stats {
    uint32_t stage             = GGML_KV_TIER_STAGE1_FULL_VRAM;
    uint32_t active_slots      = 0;
    uint32_t stage_units       = 0;
    uint32_t n_layers          = 0;
    uint32_t mapped_groups     = 0;
    size_t   vmm_reserved      = 0;
    size_t   vmm_mapped        = 0;
    size_t   pinned_host_bytes = 0;
    size_t   meta_vram_bytes   = 0;
    size_t   evac_done_bytes   = 0;
    size_t   evac_total_bytes  = 0;
    uint64_t graph_generation  = 0;
    uint64_t pf_calls          = 0;
    uint64_t pf_assigned       = 0;
    uint64_t pf_hits           = 0;
    uint64_t own_resolves      = 0;
    bool     use_device_map    = false;
    bool     chunked_pin       = false;
    uint64_t demand_misses     = 0; // units the resolves read from the host master (hot copy, stage copy or in place)
    uint64_t promoted_hits     = 0; // prefetched units promoted from the stage to a hot slot
    uint64_t stage_overflow    = 0; // units read from the host master in place because the stage was full or absent
    uint32_t protect              = 0; // resolves a hot slot is safe from eviction after a hit
    uint32_t admit_win            = 0; // 2-hit admission window in effect
    uint32_t probation_slots      = 0; // probation ring slots per layer
    size_t   probation_bytes      = 0; // VRAM of the rings and their index over all layers
    uint64_t probation_hits       = 0; // missed units copied from probation instead of the host master
    uint64_t probation_promotions = 0; // the part of probation_hits that went to a hot slot
    uint64_t probation_inserts    = 0; // units saved
    uint64_t probation_evictions  = 0; // saved units overwritten by newer ones
    uint64_t xlayer_pf_issued = 0; // units staged ahead from an earlier layer's pick (LLAMA_LSA_J3_XLAYER)
    uint64_t xlayer_pf_hits   = 0; // of these, read by the target layer
    uint64_t xlayer_pf_waste  = 0; // and not read; issued - hits - waste units are still in flight
    uint64_t net_pcie_bytes   = 0; // host PCIe reads of the resolves and of every prefetch
    int64_t  net_pcie_delta   = 0; // the same minus the estimate without prefetch and probation (negative = saved)
    bool     parked           = false; // Stage 2: the cells are in host memory and the card allocations still have to be made
};

struct ggml_kv_tier_budget_est {
    size_t vmm_growth_delta_bytes  = 0; // exact per-layer 2 MiB rounded delta to grow Stage 1 to grow_to_groups
    size_t fixed_meta_bytes        = 0; // exact slot-independent aligned GPU metadata across all layers
    size_t per_slot_meta_bytes     = 0; // exact per-slot GPU metadata across all layers (tags/stamp/ref/imp16/miss)
    size_t vmm_hot_rounding_bytes  = 0; // worst-case per-layer VMM 2 MiB rounding overhead for hot slot pool
    size_t cutover_peak_extra_bytes = 0; // exact meta_pool + stage_buf allocated before tail VMM unmapping
    size_t pinned_host_total_bytes = 0; // exact packed pinned host bytes across all layers
    size_t total_units_all_layers  = 0; // units the probation index covers, over all layers
};

// Runtime probe: true when CUDA VMM (cuMemAddressReserve/cuMemCreate) works on `dev`.
bool ggml_backend_cuda_kv_tier_vmm_available(ggml_backend_dev_t dev);

// Arm one-shot initial VMM page ranges on the calling thread before allocating a tiered buffer (B1).
void ggml_backend_cuda_kv_tier_first_ranges(const size_t * off, const size_t * len, int n);

// Create/intern a unified dynamic tiered KV buffer type for a single simple CUDA device.
// Designed to compose cleanly with Phase 1's ggml_backend_meta_buffer_type_from_simple once merged.
ggml_backend_buffer_type_t ggml_backend_cuda_kv_tier_buffer_type(
        ggml_backend_dev_t dev, const ggml_kv_tier_spec * spec);

// Buffer-type and tensor predicates.
bool ggml_cuda_kv_tier_is_buft(ggml_backend_buffer_type_t buft);
bool ggml_cuda_kv_tier_buft_is_tiered(ggml_backend_buffer_type_t buft);
bool ggml_cuda_kv_tier_is_tensor(const ggml_tensor * tensor);
bool ggml_cuda_kv_tier_is_active_strip(const ggml_tensor * body);

// The device whose memory holds every record of body at body->data: a plain buffer, or, with GGML_CUDA_AMP_SJ_TIER=1 (the
// default), a tiered one in Stage 1, where all records lie in its mapping. -1: elsewhere. The end of Stage 1 starts a
// new graph generation, so a captured graph that relied on it is not replayed.
int ggml_cuda_kv_tier_direct_device(const ggml_tensor * body);

// Records in strips of 16 cells of which the card holds a part (Stage 3), for a kernel that finds each strip by itself instead of asking for all of them before it
// runs (amp-sj-kernel.cuh). GGML_CUDA_AMP_SJ_TIER: 1 the kernels of amp-sj*.cu while all records lie on the card, + 2 also afterwards, + 4 prompts afterwards
// as well (amp-sj-gather.cuh; needs the 2); 0 turns all off.
struct ggml_cuda_kv_tier_strips {
    const ggml_cuda_tiered_map * map;  // device memory; null: the records lie in one piece on the card
    uint8_t *                    want; // [units] device memory: 1 = read since the last ggml_cuda_kv_tier_graph_begin that gave out slots
    int32_t *                    flag; // host memory: 1 = a strip without a slot was read
};
// heads: of a record. out: the caller launches such a kernel in ctx, the only one that then may
bool ggml_cuda_kv_tier_strips_of(const ggml_backend_cuda_context & ctx, const ggml_tensor * body, int heads, ggml_cuda_kv_tier_strips * out);
bool ggml_cuda_kv_tier_prompt_strips(); // + 4

// Body / seal / table accessors (Stage 1 = raw VMM pointer; Stage 2/3 = tagged device_map).
const char *    ggml_cuda_kv_tier_body(const ggml_tensor * body);
uint8_t *       ggml_cuda_kv_tier_seal_output(const ggml_tensor * dst);
const int32_t * ggml_cuda_kv_tier_table(const ggml_tensor * body, uint32_t * records);

// Graph-capture generation tracking (single bump at Stage 1 -> Stage 2/3 transition for all codecs).
uint64_t ggml_cuda_kv_tier_generation();
bool     ggml_cuda_kv_tier_graph_matches(const void * graph_ptr, const void * instance_ptr, bool update);
bool     ggml_cuda_kv_tier_bypass_graph(int device, const ggml_cgraph * cgraph);

// Kernel hooks called from attention / seal / selector paths (immediate host no-ops in Stage 1).
void ggml_cuda_kv_tier_prepare_qsa(ggml_backend_cuda_context & ctx, const ggml_tensor * dst);
void ggml_cuda_kv_tier_prepare_page(ggml_backend_cuda_context & ctx, const ggml_tensor * dst);
void ggml_cuda_kv_tier_prepare_strip(ggml_backend_cuda_context & ctx, const ggml_tensor * body,
        const int32_t * desc, const int32_t * list);
void ggml_cuda_kv_tier_prepare_strip_multi(ggml_backend_cuda_context & ctx, const ggml_tensor * body,
        const int32_t * desc, const int32_t * lists, int n_lists, int list_stride);
void ggml_cuda_kv_tier_join(ggml_backend_cuda_context & ctx, const ggml_tensor * body);
void ggml_cuda_kv_tier_refresh(ggml_backend_cuda_context & ctx, const ggml_tensor * body);
void ggml_cuda_kv_tier_page_ahead(ggml_backend_cuda_context & ctx, const ggml_tensor * dst);
void ggml_cuda_kv_tier_graph_begin(ggml_backend_cuda_context & ctx);
void ggml_cuda_kv_tier_capture_commit(ggml_backend_cuda_context & ctx, const void * graph_ptr, size_t chunk_idx);
void ggml_cuda_kv_tier_on_graph_launch(ggml_backend_cuda_context & ctx, const void * graph_ptr, size_t chunk_idx);
void ggml_cuda_kv_tier_on_graph_trim(const void * graph_ptr, size_t n_tail);
void ggml_cuda_kv_tier_on_ctx_destroy(const ggml_backend_cuda_context * ctx);
bool ggml_cuda_kv_tier_ahead_cut_at(const ggml_cgraph * cgraph, int i);
void ggml_cuda_kv_tier_ahead_replay_cut(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph,
        const int * cuts, int n_cuts, int c);

// Look-ahead predictive KV fetch-ahead (GGML_OP_LSA_PREFETCH) for Dynamic Tiered KV Stage 3
// (supports both 16-cell scalar 4/4 strips and 128-cell record pages; no-op in Stage 1/2).
bool     ggml_cuda_kv_tier_lsa_prefetch_graphs_ok();
uint64_t ggml_cuda_kv_tier_lsa_prefetch_generation();
void     ggml_cuda_kv_tier_lsa_prefetch_reserve(const ggml_tensor * dst);
void     ggml_cuda_kv_tier_lsa_prefetch(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
void     ggml_cuda_kv_tier_lsa_prefetch_graph_end(ggml_backend_cuda_context & ctx);

// Importance score plug-in: bind/unbind LSA unit-LSE or QSA indexer_score tensor to a tiered body.
// Paged caches ingest scores inside prepare_* using the scheduler-managed device-local descriptor.
void ggml_backend_cuda_kv_tier_bind_scores(const ggml_tensor * scores, const ggml_tensor * body,
        uint32_t score_unit_cells, uint32_t sink_cells, bool paged);
// R6-M1: Multi-user QSA score binding with pool_idxs coordinate mapping (pool_idxs_node->src[pool_idxs_src] resolves GPU copy).
void ggml_backend_cuda_kv_tier_bind_qsa_scores(const ggml_tensor * scores, const ggml_tensor * body,
        uint32_t score_unit_cells, uint32_t sink_cells, bool paged,
        const ggml_tensor * pool_idxs, const ggml_tensor * pool_idxs_node, int pool_idxs_src,
        uint32_t n_kv_sentinel);
void ggml_backend_cuda_kv_tier_unbind_scores(const ggml_tensor * scores);
void ggml_cuda_kv_tier_ingest_scores(ggml_backend_cuda_context & ctx, const ggml_tensor * scores);
// True while `scores` is bound as an importance score sink (its values must then be materialized).
bool ggml_cuda_kv_tier_has_score(const ggml_tensor * scores);

// Host-side 3-stage lifecycle control (called from llama_kv_tier_runtime / unit tests).
bool ggml_backend_cuda_kv_tier_get_stats(ggml_backend_buffer_t buf, ggml_kv_tier_stats * out);
bool ggml_backend_cuda_kv_tier_set_hard_reserve(ggml_backend_buffer_t buf, size_t reserve_bytes);
// Grow the Stage 2/3 per-record metadata to cover need_records (the physical record high-water); no-op in Stage 1.
bool ggml_backend_cuda_kv_tier_ensure_meta(ggml_backend_buffer_t buf, uint32_t need_records);
bool ggml_backend_cuda_kv_tier_estimate_bytes(ggml_backend_buffer_t buf,
        uint32_t target_hot_units, uint32_t stage_units, uint32_t grow_to_groups,
        ggml_kv_tier_budget_est * out);
bool ggml_backend_cuda_kv_tier_map_groups(ggml_backend_buffer_t buf, uint32_t n_groups,
        ggml_backend_t owning_be = nullptr);
bool ggml_backend_cuda_kv_tier_extend_stage2_vmm(ggml_backend_buffer_t buf, uint32_t n_groups,
        ggml_backend_t owning_be = nullptr);
bool ggml_backend_cuda_kv_tier_begin_cutover(ggml_backend_buffer_t buf, const ggml_kv_tier_cutover_params * params);
bool ggml_backend_cuda_kv_tier_step_cutover(ggml_backend_buffer_t buf, size_t quantum_bytes,
        uint32_t n_sealed_records, bool urgent, ggml_backend_t owning_be = nullptr);
bool ggml_backend_cuda_kv_tier_update_policy(ggml_backend_buffer_t buf, uint32_t protect,
        bool admit_2hit, uint32_t sink_units);
bool ggml_backend_cuda_kv_tier_shrink_slots(ggml_backend_buffer_t buf, uint32_t new_hot_units,
        ggml_backend_t owning_be = nullptr);
bool ggml_backend_cuda_kv_tier_reset_to_stage1(ggml_backend_buffer_t buf, uint32_t initial_groups,
        ggml_backend_t owning_be = nullptr);

// Direct unit-test helpers:
// 1. Resolve an explicit list of unit IDs (+ optional float importance scores) and return table entries + bytes.
bool ggml_backend_cuda_kv_tier_test_resolve(ggml_backend_buffer_t buf, const ggml_tensor * tensor,
        const int32_t * unit_ids_host, const float * unit_scores_host, uint32_t n_units,
        int32_t * out_table_entries, void * out_unit_bytes, size_t out_unit_stride);
// 2. Capture a real CUDA graph of the resolve pipeline, mutate policy without recapturing, and replay it.
bool ggml_backend_cuda_kv_tier_test_capture_replay(ggml_backend_buffer_t buf, const ggml_tensor * tensor,
        const int32_t * unit_ids_host, uint32_t n_units,
        uint32_t new_protect, bool new_admit_2hit, uint32_t new_sink_units,
        int32_t * out_table_before, int32_t * out_table_after);
// 3. Simulate a real seal write + ggml_cuda_kv_tier_refresh on a specific record (tests Stage 2 reseal & Stage 3 refresh).
bool ggml_backend_cuda_kv_tier_test_seal_refresh(ggml_backend_buffer_t buf, const ggml_tensor * tensor,
        uint32_t record_id, const void * record_bytes);
// 4. Exercise real async stage_stream copy + event join + immediate compute-stream consumer verification (R2-B1).
bool ggml_backend_cuda_kv_tier_test_async_stage(ggml_backend_buffer_t buf, const ggml_tensor * tensor,
        const int32_t * unit_ids_host, uint32_t n_units,
        int32_t * out_table_entries, void * out_unit_bytes, size_t out_unit_stride);
// 5. Exercise real paged score ingestion using a device-allocated descriptor table (R2-B4).
bool ggml_backend_cuda_kv_tier_test_paged_scores(ggml_backend_buffer_t buf, const ggml_tensor * tensor,
        const int32_t * logical_to_phys, uint32_t n_groups, const float * scores_host,
        uint32_t n_score_units, uint32_t score_unit_cells, uint32_t sink_cells,
        uint16_t * out_unit_imp, uint32_t n_out_units);
// 6. Two-context concurrent join isolation regression test (R4-B1).
bool ggml_backend_cuda_kv_tier_test_two_ctx_join(ggml_backend_buffer_t buf, const ggml_tensor * tensor,
        const int32_t * unit_ids_host, uint32_t n_units,
        int32_t * out_table_entries, void * out_unit_bytes, size_t out_unit_stride);
// 7. DMA stage-ahead reseal invalidation regression test (R4-H1 + R5-M2).
bool ggml_backend_cuda_kv_tier_test_ahead_reseal(ggml_backend_buffer_t buf,
        const ggml_tensor * tensor_l0, const ggml_tensor * tensor_l1,
        uint32_t target_unit, const void * expected_old_record_bytes, const void * new_record_bytes,
        int32_t * out_table_entry, void * out_unit_bytes, size_t out_unit_stride);
// 8. Back-to-back async submission ahead-handshake ordering & non-monopolizing staging test (R5-B2 + R5-H4 + R6-M3).
bool ggml_backend_cuda_kv_tier_test_async_ahead_order(ggml_backend_buffer_t buf,
        const ggml_tensor * tensor_l0, const ggml_tensor * tensor_l1,
        uint32_t unit_a, uint32_t unit_b, uint32_t unit_c);
// 9. Exact graph capture + chunked/unchunked replay launch accounting handshake regression test (R6-B1).
bool ggml_backend_cuda_kv_tier_test_graph_handshake(ggml_backend_buffer_t buf,
        const ggml_tensor * tensor_l0, const ggml_tensor * tensor_l1,
        uint32_t unit_a);
// 10. Production QSA prepare_qsa regression test for BOTH src[7] union_ids AND Split-K kv_rows + counts + mask (R6-H1).
bool ggml_backend_cuda_kv_tier_test_qsa_prepare(ggml_backend_buffer_t buf,
        const ggml_tensor * tensor, bool use_kv_rows,
        const int32_t * cell_positions_host, uint32_t n_positions,
        uint32_t * out_ctl3, int32_t * out_table_entries,
        void * out_unit_bytes, size_t out_unit_stride);
// 11. Multi-user QSA concatenated pool-score ingestion & per-stream physical scatter regression test (R6-M1).
bool ggml_backend_cuda_kv_tier_test_qsa_multi_stream_scores(ggml_backend_buffer_t buf,
        const ggml_tensor * tensor,
        const int32_t * seq0_rec_table, const int32_t * seq1_rec_table, uint32_t n_groups_each,
        uint32_t sink_cells, uint16_t * out_seq0_imp, uint16_t * out_seq1_imp, uint32_t n_units_each);
// 12. Direct device-VMM record read helper to independently verify Stage 2 H2D mirroring (R8-M3).
bool ggml_backend_cuda_kv_tier_test_read_vmm_record(ggml_backend_buffer_t buf,
        const ggml_tensor * tensor, uint32_t record_id, void * out_bytes, size_t size);
// 13. Exercise real Stage 3 GGML_OP_LSA_PREFETCH (16-cell strips & 128-cell pages), PROTECT_PREV, and pf_hits!
bool ggml_backend_cuda_kv_tier_test_lsa_prefetch(ggml_backend_buffer_t buf,
        const ggml_tensor * tensor,
        const int32_t * prev_unit_ids, uint32_t n_prev_units,
        const float * pred_units_host, uint32_t n_pred_units, int pred_unit_cells,
        int flags,
        const int32_t * verify_unit_ids, uint32_t n_verify_units,
        int32_t * out_table_after_pf, int32_t * out_table_after_own,
        ggml_kv_tier_stats * out_stats);
