#pragma once

// Host-only multi-lane encoder scheduler (S4).
//
// Features:
//   - Worker thread pool where each lane owns its own opaque context slot
//     (e.g., CUDA stream + cuBLAS handle + encoder arena). create_slot and
//     destroy_slot always execute on the lane's own worker thread.
//   - Declared VRAM budget gating with a 1.5 GiB default reserve and optional
//     live free-VRAM probe (conservatively subtracting in-flight bytes).
//   - Bounded live-VRAM stall handling so a job larger than live free VRAM
//     never hangs run() forever (runs alone with oversized_alone=true or fails
//     when allow_oversized_alone=false).
//   - Largest-first dispatch with shared-Hessian co-scheduling so tensors
//     sharing an input Hessian key run concurrently while keeping the plan hot.
//     In single-lane mode (effective_lanes == 1), jobs execute strictly in
//     original index order (0..N-1) so AMP_ENC_LANES=1 is a clean rollback.
//   - Strictly serialized commit in original tensor order (0..N-1) executed on
//     the caller thread of LaneScheduler::run(), so workers never stall on slow
//     commits and the commit sink needs no internal locking.
//   - Sliding commit-window backpressure (deadlock-free and keeps multiple
//     lanes busy even when early indices finish slowly).
//   - OOM requeue alone: if a job returns LaneStatus::Oom while it could
//     overlap with other lanes, it is requeued with exclusive-execution mode
//     so it runs with no other job in flight (up to max_oom_retries).
//   - Kill switch: AMP_ENC_LANES=1 forces single-lane serial execution.
//     AMP_ENC_LANES=<N> (N >= 1) overrides Config::max_lanes.
//   - Pre-init helper for CUDA_DEVICE_MAX_CONNECTIONS=32.
//
// Zero CUDA or ggml header dependencies.

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace amp {
namespace enc_lanes {

constexpr uint64_t kDefaultVramReserveBytes       = 1536ULL * 1024ULL * 1024ULL; // 1.5 GiB
constexpr uint32_t kRecommendedCudaMaxConnections = 32U;
constexpr uint32_t kMaxDocumentedCudaConnections  = 32U;
constexpr size_t   kDefaultMaxLanesCap            = 64U;
constexpr uint32_t kDefaultMaxOomRetries          = 1U;
constexpr size_t   kDefaultMaxHeadSkips           = 4U;
constexpr uint32_t kDefaultLiveVramStallTimeoutMs = 200U;

enum class LaneStatus {
    Ok = 0,
    Oom,
    Failed,
};

struct LaneSlot {
    size_t lane_id  = 0;
    void * user_ctx = nullptr;
};

struct LaneJobResult {
    LaneStatus            status = LaneStatus::Ok;
    // Note: payload may outlive the worker's destroy_slot() call; do not store
    // raw pointers/references into LaneSlot::user_ctx inside payload.
    std::shared_ptr<void> payload;
    std::string           error_message;
};

struct LaneJob {
    // Original tensor/item index. Overwritten by run() to match vector position
    // 0..N-1 so commit order is always strictly identical to input order.
    size_t index = 0;

    // Optional label for diagnostics and error messages.
    std::string name;

    // Declared device memory requirement in bytes (additive against budget).
    uint64_t vram_bytes = 0;

    // Input-Hessian group identifier. 0 means ungrouped / independent.
    // Non-zero matching keys are co-scheduled together on available lanes.
    uint64_t hessian_key = 0;

    // Optional secondary priority for largest-first ordering when vram_bytes tie.
    uint64_t work_estimate = 0;

    // Execution callback invoked concurrently across worker threads, each
    // owning its own `slot`.
    // `ran_alone` is true iff the scheduler guarantees zero overlap with any
    // other job during the entire lifetime of this call.
    // `attempt` is 0 on initial execution, 1 on first OOM retry, etc.
    std::function<LaneJobResult(const LaneSlot & slot, bool ran_alone, uint32_t attempt)> execute;
};

struct LaneCommit {
    size_t                index           = 0;
    std::string           name;
    LaneStatus            status          = LaneStatus::Ok;
    size_t                lane_id         = 0;
    uint32_t              attempts        = 0;
    uint32_t              oom_retries     = 0;
    bool                  ran_alone       = false;
    bool                  oversized_alone = false;
    uint64_t              vram_bytes      = 0;
    uint64_t              hessian_key     = 0;
    uint64_t              elapsed_ns      = 0;
    std::string           error_message;
    std::shared_ptr<void> payload;
};

struct LaneConfig {
    // Desired maximum concurrent worker lanes (may be overridden by AMP_ENC_LANES).
    size_t max_lanes = 1;

    // Hard upper bound applied after AMP_ENC_LANES override (0 => kDefaultMaxLanesCap).
    size_t max_lanes_cap = kDefaultMaxLanesCap;

    // If true, do not consult std::getenv("AMP_ENC_LANES").
    bool ignore_env = false;

    // Total device VRAM in bytes. If 0 and query_free_vram_bytes reports a
    // non-zero total, the first reported total is latched as the static cap.
    uint64_t vram_total_bytes = 0;

    // Safety reserve kept free below vram_total_bytes (and live free VRAM).
    // Defaults to 1.5 GiB.
    uint64_t vram_reserve_bytes = kDefaultVramReserveBytes;

    // Maximum times a job that OOM'd while overlapping with other jobs may be
    // requeued to run exclusively alone.
    uint32_t max_oom_retries = kDefaultMaxOomRetries;

    // If true and a job cannot fit even with nothing in flight (either static
    // vram_bytes > usable_budget, or live free VRAM stays below requirement
    // past live_vram_stall_timeout_ms), run it exclusively alone and mark
    // oversized_alone=true. If false, fail such a job without running.
    bool allow_oversized_alone = true;

    // If true, a job that OOM'd while already running alone may still be retried
    // up to max_oom_retries. Defaults to false to avoid pointless retry loops.
    bool allow_retry_when_alone = false;

    // Maximum times the largest ready job may be bypassed by smaller backfill
    // jobs or active-Hessian group jobs before it stops being bypassed.
    // 0 disables bypassing the largest ready job.
    size_t max_head_skips = kDefaultMaxHeadSkips;

    // Sliding commit index window size: only jobs with
    //   index - next_commit < max(max_pending_commits, effective_lanes)
    // are eligible to dispatch, bounding out-of-order buffered payloads while
    // keeping multiple lanes busy. 0 selects max(16 * effective_lanes, 64).
    size_t max_pending_commits = 0;

    // If true, a permanent failure at index k stops dispatching indices > k
    // while draining indices <= k so the prefix 0..k commits deterministically.
    // If false, all jobs run and commit in order 0..N-1.
    bool stop_on_failure = true;

    // Bounded wait (ms) when nothing is in flight and the head job fails only
    // the live-VRAM check. After this duration, the job runs alone with
    // oversized_alone=true (if allow_oversized_alone) or fails cleanly.
    uint32_t live_vram_stall_timeout_ms = kDefaultLiveVramStallTimeoutMs;

    // Optional live device VRAM probe. May be called concurrently from multiple
    // worker threads without holding internal scheduler mutexes.
    //
    // Should return true and populate *out_free_bytes (and optionally
    // *out_total_bytes if non-null). Because the probe runs outside the lock
    // and newly dispatched jobs may not have allocated yet, the scheduler
    // conservatively enforces:
    //   in_flight_vram_bytes + job_bytes <= max(0, live_free - reserve)
    // (in addition to the static budget when known). Callers whose lanes keep
    // reusable grow-only arenas should add back arena bytes already held for
    // reuse so a job does not deadlock against its own lane's arena.
    //
    // If the probe fails/throws and no static total is known, the scheduler
    // logs a warning and falls back to executing strictly one job at a time.
    std::function<bool(uint64_t * out_free_bytes, uint64_t * out_total_bytes)> query_free_vram_bytes;
};

struct LaneCallbacks {
    // Optional per-lane context constructor, always invoked on that lane's
    // worker thread before any job runs on it. May execute concurrently across
    // different lane threads.
    // Return true on success (setting *out_ctx). Return false (optionally
    // setting *out_err) if slot creation failed.
    std::function<bool(size_t lane_id, void ** out_ctx, std::string * out_err)> create_slot;

    // Optional per-lane context destructor, always invoked on the same worker
    // thread that ran create_slot (only called if create_slot returned true).
    // May execute concurrently across different lane threads.
    std::function<void(size_t lane_id, void * user_ctx)> destroy_slot;

    // Required commit callback, invoked strictly sequentially on the calling
    // thread of run() in original index order 0, 1, 2, ...
    std::function<void(const LaneCommit & result)> commit;
};

struct EnvLaneResolution {
    size_t      effective_lanes  = 1;
    bool        override_applied = false;
    bool        override_invalid = false;
    bool        clamped_to_cap   = false;
    std::string warning;
};

struct CudaConnectionsStatus {
    bool        was_set         = false;
    bool        value_valid     = false;
    uint32_t    previous_value  = 0;
    uint32_t    effective_value = 0;
    bool        changed         = false;
    bool        meets_minimum   = false;
    std::string warning;
};

struct RunSummary {
    size_t      effective_lanes          = 0;
    size_t      slots_created            = 0;
    size_t      slots_failed             = 0;
    size_t      total_jobs               = 0;
    size_t      committed_jobs           = 0;
    size_t      succeeded_jobs           = 0;
    size_t      failed_jobs              = 0;
    size_t      oom_requeues             = 0;
    size_t      oversized_dispatches     = 0;
    size_t      max_in_flight_observed   = 0;
    uint64_t    peak_vram_reserved_bytes = 0;
    uint64_t    usable_vram_budget_bytes = 0;
    bool        has_static_vram_budget   = false;
    bool        aborted                  = false;
    bool        has_first_error          = false;
    size_t      first_error_index        = 0;
    std::string first_error_message;
    bool        env_override_applied     = false;
    bool        env_override_invalid     = false;
    std::string warning;
};

// Pure parser for AMP_ENC_LANES.
// `env_val == nullptr` or empty string leaves `default_lanes` unchanged.
// Valid positive base-10 integers override `default_lanes` (e.g., "1" forces
// single-lane serial mode as the kill switch). Result is clamped to [1, max_cap].
EnvLaneResolution parse_env_lane_count(
    const char * env_val,
    size_t       default_lanes,
    size_t       max_cap = kDefaultMaxLanesCap);

// Resolves effective lane count from config (and std::getenv("AMP_ENC_LANES")
// unless config.ignore_env is true).
EnvLaneResolution resolve_lane_count(const LaneConfig & config);

// Pure evaluator for CUDA_DEVICE_MAX_CONNECTIONS value string.
CudaConnectionsStatus evaluate_cuda_max_connections(
    const char * env_val,
    uint32_t     min_connections = kRecommendedCudaMaxConnections);

// Pre-init helper for CUDA_DEVICE_MAX_CONNECTIONS.
//
// IMPORTANT: Must be called on the main thread BEFORE any CUDA driver/runtime
// initialization (before cudaFree, cuInit, cudaStreamCreate, etc.) and before
// spawning worker threads. CUDA caches CUDA_DEVICE_MAX_CONNECTIONS on first
// init; the default of 8 falsely serializes >8 concurrent streams (documented
// range is 1..32).
//
// Behavior:
//   - If unset or empty: sets CUDA_DEVICE_MAX_CONNECTIONS=<min_connections>.
//   - If already set to valid integer >= min_connections: no-op (warns if >32).
//   - If already set below min_connections (or invalid):
//       * force == false: leaves it unchanged, sets meets_minimum=false + warning.
//       * force == true:  overwrites to <min_connections>.
CudaConnectionsStatus ensure_cuda_max_connections(
    uint32_t min_connections = kRecommendedCudaMaxConnections,
    bool     force           = false);

// Executes `jobs` across up to resolve_lane_count(config) worker lanes and
// invokes callbacks.commit strictly in original index order (0..N-1).
//
// Thread safety: do not call run() concurrently on the same LaneScheduler.
// Exception safety: exceptions thrown from execute/create_slot/destroy_slot/
// query_free_vram_bytes/worker bookkeeping are caught and converted to
// LaneStatus::Failed or abort errors so worker threads never invoke
// std::terminate. Exceptions thrown from callbacks.commit or thread creation
// abort dispatch, cleanly join all started worker threads, and rethrow.
class LaneScheduler {
public:
    LaneScheduler() = default;
    ~LaneScheduler() = default;

    LaneScheduler(const LaneScheduler &) = delete;
    LaneScheduler & operator=(const LaneScheduler &) = delete;

    RunSummary run(
        std::vector<LaneJob>  jobs,
        const LaneConfig &    config,
        const LaneCallbacks & callbacks);
};

} // namespace enc_lanes
} // namespace amp
