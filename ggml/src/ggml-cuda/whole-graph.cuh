#pragma once

#include "ggml-backend.h"

#include <cstddef>
#include <cstdint>

struct ggml_cgraph;
struct ggml_cuda_ar_pipeline;

// Whole-window per-card CUDA graph capture (GGML_CUDA_WHOLE_GRAPH=1, default OFF).
//
// On 2-card -sm tensor, collapses all per-subgraph launches and intermediate
// AllReduce boundaries of a single forward pass into ONE captured CUDA graph
// executable per card, replayed with 1 cudaGraphLaunch per card and 0 host syncs.
// On 1-card (Replica), keeps each forward pass in a single unchunked CUDA graph
// with O(1) UID replay.

bool ggml_cuda_whole_graph_enabled();
int  ggml_cuda_whole_graph_max_rows();
int  ggml_cuda_whole_graph_max_entries();
bool ggml_cuda_whole_graph_log_enabled();

// Per-host-thread guard set while whole-graph capture is active on `device`.
// Checked by ggml_backend_cuda_graph_compute so subgraph calls emit kernels
// directly into the capturing stream without nested capture or child graphs.
bool ggml_cuda_whole_graph_is_capturing(int device);

// Device-level lifetime hooks called by ggml_backend_cuda_graph_reset(_stream),
// ggml_backend_cuda_reset_scratch, pool_trim(_stream), and legacy pool eviction so
// whole-graph executables never survive a scratch/pool reset or eviction and pool trim
// never unmaps live captured memory.
void ggml_cuda_whole_graph_reset_device(int device);
void ggml_cuda_whole_graph_note_device_pool_evict(int device);
bool ggml_cuda_whole_graph_has_active_graphs(int device);

// Evaluation callback invoked by ggml_backend_cuda_whole_graph_try_compute
// during capture (in_capture=true) or fallback warmup (in_capture=false).
typedef enum ggml_status (*ggml_cuda_whole_graph_eval_fn_t)(
    void * user_data,
    bool   allow_fuse_norm,
    bool   in_capture);

// Proc-address entry points registered by ggml-cuda for ggml-backend-meta.
void * ggml_backend_cuda_whole_graph_init(
    ggml_backend_t * backends,
    size_t           n_backends,
    void           * comm_ctx);

void ggml_backend_cuda_whole_graph_free(void * wg_ctx);

void ggml_backend_cuda_whole_graph_invalidate(void * wg_ctx);

// Returns:
//   1  -> whole-graph handled this call (replayed, captured + launched, or ran fallback warmup)
//   0  -> declined or warming up (caller should run normal subgraph dispatch)
//  -1  -> evaluation error (caller should return GGML_STATUS_FAILED)
int ggml_backend_cuda_whole_graph_try_compute(
    void                             * wg_ctx,
    const struct ggml_cgraph         * logical_cgraph,
    struct ggml_cgraph * const * const * subgraphs_per_dev,
    const uint8_t                    * post_allreduce,
    const uint8_t                    * pre_gather,
    const int                        * fuse_skip,
    size_t                             n_subgraphs,
    uint64_t                           plan_reset_gen,
    uint64_t                           plan_epoch,
    uint64_t                           plan_build_gen,
    ggml_cuda_whole_graph_eval_fn_t    eval_fn,
    void                             * eval_user_data);

// Test/diagnostic counters (process-wide, relaxed atomics).
uint64_t ggml_cuda_whole_graph_replay_count();
uint64_t ggml_cuda_whole_graph_capture_count();
uint64_t ggml_cuda_whole_graph_exec_update_count();
int      ggml_cuda_whole_graph_active_graph_count(int device);
void     ggml_cuda_whole_graph_reset_counts();
// Test-only one-shot fault injection for donor update/instantiate error paths (0=off).
void     ggml_cuda_whole_graph_test_inject_fail(int mode);

// Bridge helpers implemented in ggml-cuda.cu (avoids touching common.cuh).
void                    ggml_cuda_whole_graph_capture_lock_begin();
void                    ggml_cuda_whole_graph_capture_lock_end();
bool                    ggml_cuda_whole_graph_check_compat(struct ggml_cgraph * cgraph);
void                    ggml_cuda_whole_graph_upload_flush(ggml_backend_t backend);
ggml_cuda_ar_pipeline * ggml_cuda_whole_graph_get_ar_pipeline(void * comm_ctx);
uint64_t                ggml_cuda_whole_graph_q8p_gen();
bool                    ggml_cuda_whole_graph_kv_stream_active();
bool                    ggml_cuda_whole_graph_aux_disallowed();
int64_t                 ggml_cuda_whole_graph_batch_rows(const struct ggml_cgraph * cgraph);
bool                    ggml_cuda_whole_graph_has_shared_blas(ggml_backend_t backend);
